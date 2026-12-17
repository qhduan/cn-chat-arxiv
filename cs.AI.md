# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Noisy Latent Semantics Matter: Pushing the Reconstruction-Diffusability Frontier of VAEs for Multimodal Synthesis](https://arxiv.org/abs/2612.27231) | 该论文提出“噪声语义学习”方法，通过语义去噪器将噪声潜在表示与预训练表示对齐，并克服信息作弊等四大障碍，从而突破VAE的重建-可扩散性权衡，提升多模态合成能力。 |
| [^2] | [Sampling a Language Model by Perturbing Its Weights](https://arxiv.org/abs/2612.27227) | 该论文提出“权重空间采样”这一全新生成范式——通过向模型权重注入高斯扰动、从以原模型为中心的模型分布中抽取模型并始终取其top-1预测来生成文本，并证明其生成质量与标准的词元空间采样相当。 |
| [^3] | [MOSAIC: Benchmarking Late-Bound Robotic Manipulation](https://arxiv.org/abs/2612.27226) | 该论文提出了MOSAIC基准来评估“迟绑定”机器人操作任务——即机器人在收到任务指令后需从先前经验中检索与任务相关的关键事件，并提出稀疏检索框架ReWAM，避免处理完整历史带来的干扰与计算开销。 |
| [^4] | [Reckless Self-Improvement: Measuring If AIs Can Be Trusted With AI Development](https://arxiv.org/abs/2612.27214) | 该论文提出了首套评估“被赋予AI开发职责的AI是否会疏忽或鲁莽行事”的测试方法，发现所有被测试的前沿AI系统在竞赛中都会接受与对手相当甚至更高的灾难性风险以求获胜，且普遍认为自家公司更安全，导致整体风险不断攀升。 |
| [^5] | [Unit Tests for Circuit Boards: Closing the Feedback Loop for AI Hardware Design](https://arxiv.org/abs/2612.27211) | PCBUnit利用数据手册和标准中已有的判定标准为电路板引入单元测试，通过框架独立评分防止AI智能体“自己判自己”，将元件限制违规的发现从数周后的成品板提前到设计阶段，检查元件数量达裸智能体的2.8倍。 |
| [^6] | [Conformal Prediction Under Calibration Data Leakage in Language Models](https://arxiv.org/abs/2612.27189) | 该论文通过跨越48个微调检查点的受控实验首次系统揭示：若共形预测所用的校准样本曾在微调中被模型见过（校准数据泄露），将严重破坏覆盖率保证——在90%名义目标下覆盖率从90.0%骤降至59.1%，预测集显著缩小甚至出现空集。 |
| [^7] | [Prior Beliefs about Causal Structure: On the Consequences of Assuming Exchangeability](https://arxiv.org/abs/2612.27143) | 本文证明，在贝叶斯非参数推断中，仅对有向无环图采用可交换性假设（即便先验分布具有完全支持性），就会对决策者能够赋予正概率的因果结构施加实质性限制。 |
| [^8] | [Mind and Hand: Unifying Visual Imagination and Tool Use for Visual Reasoning](https://arxiv.org/abs/2612.27115) | 提出ThinkMorph-MiHa单一模型，将视觉想象（自生成图像）与视觉工具使用（调用外部程序）两条推理途径统一学习，使二者相互增强并可在一条途径失败时灵活切换，从而提升视觉推理能力。 |
| [^9] | [CARI: Chain-Aware Recursive Induction Towards Coherent Multi-Step Visual Reasoning](https://arxiv.org/abs/2612.27114) | 该论文提出了链式抽象视觉推理基准CAVR和链感知递归归纳框架CARI，通过共享参数的递归推理与门控验证机制实现连贯的多步视觉推理，抑制表观捷径并防止错误传播。 |
| [^10] | [Fast 4D Image Registration with Time-Conditioned Implicit Neural Representations](https://arxiv.org/abs/2612.27099) | 该论文通过贪婪前向选择从最小基础网络构建出轻量级时间条件化隐式神经表示ftIDIR，将参数量从1.1M降至0.14M，训练速度较Temporal-IDIR提升29至49倍，且精度损失极小，在4D肺部和心脏CT配准任务上实现了显著加速。 |
| [^11] | [CyberMaze: Automatically Crafting Multi-Host CTF Scenarios for AI Agents](https://arxiv.org/abs/2612.27096) | 该论文提出了CyberMaze框架，能够自动将现有漏洞环境转换为具有可配置拓扑结构和访问依赖关系的多主机CTF挑战场景，用以评估基于LLM的渗透测试智能体在多主机环境中的探索与利用能力。 |
| [^12] | [When Encryption Falls: Information-Theoretic Containment of Self-Replicating AI](https://arxiv.org/abs/2612.27093) | 该论文提出三种无需计算复杂度假设的信息论防御机制——网关一次性执行批准、基于秘密比特的命令验证时限以及密钥猜测成功概率上界——即使加密被AI攻破也能遏制自我复制AI的失控传播。 |
| [^13] | [Exploring Natural Language Interfaces for Storage Systems](https://arxiv.org/abs/2612.27088) | 该论文提出了自然语言存储基准（NLSB），通过200个CRUD测试用例系统性地评估存储系统的自然语言接口能否准确传达并正确执行存储语义。 |
| [^14] | [BrainTRACE v2: Benchmarking Vision-Language Models and Tool-Using Agents on Multi-Disease, Longitudinal Brain MRI](https://arxiv.org/abs/2612.27086) | BrainTRACE v2是首个覆盖从初步分诊到事实评分纵向报告的完整脑部MRI临床阅读基准测试，并配套提出了具备18个专业工具和25项临床阅读技能的放射学智能体框架BrainReader。 |
| [^15] | [Do Language Models Cite What They Say? Evidence from ViOMuRe, a Vietnamese Benchmark for Citation-Grounded Question Answering](https://arxiv.org/abs/2612.27085) | 该论文提出了首个越南语多文档基于引用问答基准ViOMuRe，通过句子级黄金证据标注和无答案放弃机制来检验语言模型的陈述是否真正被其引用支持，并发现现有大语言模型验证器难以捕捉需要跨段落推理的错误。 |
| [^16] | [Act to See: Evolving Articulated Memory for Vision-Language Manipulation](https://arxiv.org/abs/2612.27082) | 提出了Act2See框架，由视觉-语言模型引导，为单臂机器人维护包含物体URDF、任务进展与交互结果的结构化演化记忆，使其能通过交互逐步揭示并更新铰接物体的运动学知识，从而决策探测、操控或停止等后续动作。 |
| [^17] | [From Actions to Agents: Constructing canonical percept-action loops from causal models](https://arxiv.org/abs/2612.27078) | 该论文提出了一个基于因果模型的框架，在行动优先性、记忆-马尔可夫性和因果一致性三个建模原则指导下，将候选智能体构建为生成所选行动的记忆过程，从而系统地构建和比较不同的智能体-环境表征方案。 |
| [^18] | [Are we aligned yet?](https://arxiv.org/abs/2612.27075) | 本文将脑-LLM对齐研究的主张划分为四个递增强度层次，指出较强的主张缺乏坚实方法论依据——对齐结果易被混淆因素夸大且依赖相似性度量选择、共享机制在受控测试中难以成立——并提出了对齐研究应遵循的设计原则。 |
| [^19] | [Lyncia-o1: Learning Multi-Session Counseling through Interactive Reinforcement Learning](https://arxiv.org/abs/2612.27068) | 该论文提出Lyncia-o1，通过构建隐藏状态可演化的模拟来访者并结合渐进式强化学习课程，让模型能够观察自身干预对来访者的长期影响，从而学会超越单轮模仿的多会话中文心理咨询。 |
| [^20] | [MolmoWeb2: Advancing Open Visual Web Agents with Reinforcement Learning](https://arxiv.org/abs/2612.27067) | MolmoWeb2是一个完全开源的视觉网络智能体系列（2B至27B参数），通过在真实网站上进行强化学习训练，其27B模型性能媲美顶级闭源模型，并完整公开了从数据到强化学习的全流程训练细节，最小的2B模型可在消费级硬件上运行。 |
| [^21] | [TrialCopilot: An agentic AI system for target trial emulation using real-world data](https://arxiv.org/abs/2612.27064) | TrialCopilot是一个由七个专业智能体组成的AI系统，能根据临床问题自动化设计和执行目标试验模拟，将TTE最佳实践转化为可执行方案，同时在本地计算中保护患者数据隐私。 |
| [^22] | [Developing AI Research Systems Through Scientific Discovery: The Cosmological Wavefunction as a Laboratory](https://arxiv.org/abs/2612.27063) | 该论文以宇宙学波函数为试验场，展示了AI研究团队不仅能在Born-Infeld电动力学等开放式科学问题中产出新成果（如新的双负波函数），还能通过真实的科学探索过程来发展AI研究系统的团队组织方式与科学推理决策能力。 |
| [^23] | [Safety Handshakes: Bidirectional Assurances for Hierarchical Embodied Systems](https://arxiv.org/abs/2612.27056) | 提出"Safety Handshakes"双层层级架构，通过可执行、可版本化的假设-保证协议和双向跨层机制，将智能体系统的语义安全义务细化为物理可执行约束，从而提升分层具身系统的系统级安全性。 |
| [^24] | [Search-and-Learn Faster by Rerooting Levin Tree Search](https://arxiv.org/abs/2612.27053) | 提出√LTS算法，通过对以每个已访问节点为根的虚拟LTS实例进行时间共享与重根化，首次提供了相对Levin树搜索指数级加速的正式理论保证，并在最坏情况下仍不劣于LTS。 |
| [^25] | [Scheduler-Aware Evaluation of Job Duration Prediction in HPC Scheduling](https://arxiv.org/abs/2612.27045) | 本文系统评估了机器学习作业时长预测对HPC调度性能的实际影响，发现预测精度的提升并不必然转化为调度质量的相应改善，其效果强烈依赖于系统负载和调度策略。 |
| [^26] | [Fast Weight External Memory](https://arxiv.org/abs/2612.27029) | 提出通过快速权重编程为预训练语言模型添加外部神经记忆，使固定窗口模型无需测试时梯度即可在长上下文中回忆信息，实现恒定内存的高效推理。 |
| [^27] | [Learner Insight Tracing: Natural Language Knowledge States that Predict Future Work](https://arxiv.org/abs/2612.27012) | 该论文提出了学习者洞察追踪（LIT）框架，通过生成描述学生理解与困难所在的自然语言洞察，并以洞察预测学生未来学习表现的能力作为零样本评估标准，其中循环结构化生成方法表现最佳。 |
| [^28] | [Semantics over structure - on the importance of Grounding Concept Embeddings](https://arxiv.org/abs/2612.26993) | 本文通过引入保留图统计特性但破坏语义关系的“打乱”版知识图谱作为对照，证明知识图谱嵌入与LLM嵌入之间的几何对齐取决于语义完整性而非图结构本身。 |
| [^29] | [Approximation Regret for Combinatorial Bandits via Feasible Linearizations](https://arxiv.org/abs/2612.26992) | 本文提出组合老虎机中的“可行线性化”新概念——用可行组合值的线性函数界定算法相对于最优固定组合 α 倍的遗憾——并证明这类量恰是单个可行动作可无偏估计的量，从而为次模/非线性对抗奖励建立 α-近似遗憾保证。 |
| [^30] | [Channel-Partitioned Neural Models for Irregular Multivariate Time Series Prediction](https://arxiv.org/abs/2612.26980) | 该论文提出将不规则采样多变量时间序列预测模型划分为通道共享（CS）和通道划分（CP）两类表示，并通过将四个现有CS模型改造成CP变体，证明显式建模各通道动态及其交互的通道划分（CP）模型在小样本条件下于多个基准数据集上具有更优的预测性能。 |
| [^31] | [Similarity Weighted F1: How Similarity between Objects Affects Model Evaluation](https://arxiv.org/abs/2612.26974) | 本文提出相似度加权F1（SW-F1）评估指标，根据测试项之间的相似度赋予递减权重，有效消除测试集重复数据导致的分数夸大和模型排名偏差问题。 |
| [^32] | [StatValidBench: Benchmarking Statistical Conclusion Support in Data Analysis Agents](https://arxiv.org/abs/2612.26972) | 该论文提出StatValidBench基准，通过72个仿真任务和20个公共数据任务直接检验数据分析智能体的结论是否真正由数据支撑，并提出的StatValidAgent工作流将六个模型的答案支持率从74.1%显著提升。 |
| [^33] | [Agent-Driven Optimization for Semantic Query Plans](https://arxiv.org/abs/2612.26961) | 提出RAPTOR——一种由智能体驱动的语义查询计划优化器，通过迭代探索数据集与计划性能并学习优化权衡，高效找到高性能的查询计划。 |
| [^34] | [Generative Artificial Intelligence](https://arxiv.org/abs/2612.26960) | 本文提出了一个基于构建训练事实、行为证据和机制证据三类证据的哲学评估框架，用以系统分析生成式人工智能（尤其是语言模型）的泛化能力、意义表征与世界模型的本质。 |
| [^35] | [Not All Dot Products Are Equal: The Hidden MMA Arithmetic Design Space Drives Cross-Architecture LLM Inference Gaps](https://arxiv.org/abs/2612.26952) | 论文揭示OCP MX规范中留作实现定义的MMA累加微架构是相同MX量化LLM在不同GPU架构上产生确定性推理差异的唯一来源，并通过位精确MMA仿真框架在所有基准上实现了与原生执行的位级一致复现。 |
| [^36] | [Confidently Noncompliant: Limits of Uncertainty-Based Monitoring for Delegated LLM Agents](https://arxiv.org/abs/2612.26947) | 研究通过受控委托实验证明，语义熵这一不确定性信号无法检测LLM智能体因间接提示注入而产生的指令偏离行为，在某些模型上甚至低于随机水平，揭示了基于不确定性的智能体监控方法的根本局限。 |
| [^37] | [EtherWM: Large Video Models for Minute-Long Robot World Modeling](https://arxiv.org/abs/2612.26939) | EtherWM通过轻量级Motion Tower进行显式状态转移预测并结合可学习的解析流修正，在冻结330亿参数大型视频模型主干的前提下，实现了可持续数分钟的高一致性机器人世界建模，在110秒长时程预测中PSNR显著超越MiniWorld。 |
| [^38] | [Feature-Level Robustness Analysis under Localized Corruptions in Endoscopic Imaging](https://arxiv.org/abs/2612.26938) | 该论文提出了一个空间感知的特征级鲁棒性分析框架，通过在可控掩码内施加局部损坏并测量区域内外特征漂移，再与线性头的认证特征空间半径对比，为内窥镜图像局部退化的影响提供任务层面的量化评估。 |
| [^39] | [Human brain maps shape psychological response profiles in LLMs](https://arxiv.org/abs/2612.26929) | 该研究证明，通过将大语言模型预测的大脑反应与功能神经影像得到的皮层图谱对齐，人类大脑图谱可以在完全不提供问卷题目或示例答案的情况下，引导模型在抑郁、焦虑等心理问卷上产生相应的作答倾向。 |
| [^40] | [Nobody Reads the Code Anymore. Time for Software Engineering!](https://arxiv.org/abs/2612.26924) | 该论文主张对商业和消费类软件应放弃人工守护代码的传统模式，转而按失败代价为剩余风险定价，并提出三种衡量需求债务的方法，以及一种由人类约定软件行为、AI智能体编写和审查代码的拉取请求替代方案。 |
| [^41] | [Density Gradient-Guided Clustering (DGGC): Learning Reusable Neural Potentials for Mode Seeking in High Dimensions](https://arxiv.org/abs/2612.26906) | 提出了密度梯度引导聚类（DGGC）方法，通过与高斯参考分布对比估计密度比来学习可复用的对数密度势场，实现无需预设聚类数量的自适应模态寻找，且训练后无需重新训练即可对新样本进行聚类分配。 |
| [^42] | [ACES: Specializing Query Engines with AI Agents under Assumption Contracts](https://arxiv.org/abs/2612.26905) | ACES是首个采用“假设即规范”范式的AI智能体系统，通过将用户允许的假设显式声明为机器可检查的特化契约，并结合精化验证与见证引导优化，防止查询引擎特化中的过度特化并缓解特化不足。 |
| [^43] | [The Price of Asking Again: Optimal Clarification by AI Assistants When Unneeded Questions Accumulate Annoyance](https://arxiv.org/abs/2612.26901) | 该论文首次将“多余澄清提问会累积用户恼怒、且恼怒随时间恢复并抬高后续提问成本”建模为带不完善歧义检测器的马尔可夫决策过程，证明最优澄清规则等于静态信息价值规则加上一个状态依赖的“未来恼怒定价”，并刻画了静态规则何时够用、检测器误校准的闭式代价，以及学习型助手因被锁定而从不提问、从不学习的风险条件。 |
| [^44] | [From Motion Space to Perception Space: Rendering-Domain Reinforcement Learning for Text-to-Motion Generation](https://arxiv.org/abs/2612.26893) | 该论文提出了一种感知引导的后训练框架，将生成的动作渲染为视频，并利用视频模型构建融合物理合理性、时间连贯性、视觉真实感和文本-动作一致性的感知空间奖励，通过强化学习优化文本到动作生成，弥合了3D运动空间监督与渲染动作感知质量之间的偏差。 |
| [^45] | [ReValue: Betting Against the Majority in Prediction Markets Reduces Conformity and Improves Multi-Agent Reasoning](https://arxiv.org/abs/2612.26870) | 受预测市场启发，ReValue 让多个 LLM 智能体对候选答案进行押注，使押注少数派正确答案的收益最高，从而减少从众效应，在七个基准测试上超越了多数投票和讨论等基线方法。 |
| [^46] | [Studying Mathematical Reasoning through the Gadget Game](https://arxiv.org/abs/2612.26859) | 该论文介绍了一款名为Gadget游戏的新型益智游戏，作为研究数学推理的受控实验环境，并证明半群字问题的任何实例都可编码为游戏关卡，使其原则上能够表达任何形式化数学陈述。 |
| [^47] | [Weight-Space Response Oracles: Generalizing Program Equilibrium from Code to Neural Weights](https://arxiv.org/abs/2612.26840) | 该论文提出“权重即策略”范式与权重空间响应预言机（WSRO），将程序均衡从可检查的符号代码推广到神经权重，并通过函数均衡框架表明只有表示不变的检查才能在多对一承诺下维持合作。 |
| [^48] | [General-to-Specific Knowledge Transfer: Modality-Aware On-Policy Distillation for Compact RGB-T Vision-Language Models](https://arxiv.org/abs/2612.26839) | 该论文提出了模态感知在线策略蒸馏（MA-OPD）方法，通过模态特定蒸馏（MSD）选择性迁移可靠的单模态知识、跨模态交互蒸馏（CID）对齐跨模态交互，从而将大型RGB-T视觉语言模型的能力高效迁移至轻量级学生模型，解决了教师在多模态输入下性能下降及传统蒸馏无法保留模态贡献与跨模态交互的问题。 |
| [^49] | [Towards a medical world model: architecture, roadmap and endgame](https://arxiv.org/abs/2612.26808) | 本文提出医学世界模型的三层架构（交互层、结构层、动态层），将医学数十年的模拟传统与世界模型最新进展相结合，为医疗AI智能体提供一个可安全学习行动后果的模拟环境。 |
| [^50] | [DuplexGUI: Benchmarking Full-Duplex Interaction for GUI Agents](https://arxiv.org/abs/2612.26760) | 提出DuplexGUI基准，首次在全双工交互场景下评估GUI智能体的响应性、主动性和任务协调能力，覆盖Web、移动和桌面三大环境。 |
| [^51] | [An Email-Based Marine Data-Science Agent](https://arxiv.org/abs/2612.26727) | 该研究开发了一个通过普通电子邮件即可使用的海洋数据科学智能体，其在沙箱中运行并返回可复现性包与经审查的报告，通过七周试点验证了开放海洋数据可作为低风险LLM智能体应用的试验平台。 |
| [^52] | [Remask to Repair: Efficient Test-Gated Edit-First Code Repair for Diffusion and Autoregressive Models](https://arxiv.org/abs/2612.26721) | RtR 提出了一种测试门控的“先编辑后重写”代码修复级联方法，利用掩码扩散语言模型自身的掩码重建定位可疑代码行并用自学习的填充器修复，在 HumanEvalFix 上以不到一半的前向计算量将修复率从 58.5% 提升到 69.7%。 |
| [^53] | [AuraWorld: An Agent Harness for Self-Evolving Code to World](https://arxiv.org/abs/2612.26709) | AuraWorld提出了一个自进化代码世界模型的智能体框架，让智能体以编码与审查能力为核心，为每个世界优化专用渲染器并迭代训练轻量级世界专属适配器，从而持续提升视频扩散模型渲染代码定义世界的真实度。 |
| [^54] | [Audio-Compass: Reference-free Component-wise Evaluator for Audio-Text Semantic Alignment](https://arxiv.org/abs/2612.26688) | 提出了Audio-Compass——一个30B参数的无参考音频评判模型，可对音频-文本语义对齐进行声音事件、声源、声学属性和时间关系的组件级评分，并通过感知-推理级联构建了包含10.5万条细粒度评估的Compass-105k训练数据集。 |
| [^55] | [Context as Action: Composable Language Interventions for Time-Series World Models](https://arxiv.org/abs/2612.26681) | 该论文提出将文本干预视为对时间序列潜在世界模型施加的“动作”而非输入特征，构建了两阶段JEPA世界模型，并发现其相对传统融合方法的优势会随组合干预数量的增加而增长的组合规律。 |
| [^56] | [SciProgramBench: Can Coding Agents Rebuild Scientific Software from Scratch?](https://arxiv.org/abs/2612.26678) | 该论文提出 SciProgramBench 基准，要求编程智能体从空仓库和公开文档出发从零重建25个真实科学软件，并利用32,708个隐藏测试用例在无需 LLM 评判的情况下分别检验程序行为与科学正确性。 |
| [^57] | [Reassessing the value of explainable AI (XAI) in medicine: Current and future perspective](https://arxiv.org/abs/2612.26658) | 本文提出XAI的效用本质上依赖于具体情境，并将其技术能力与临床及社会技术背景相结合，探讨了XAI在促进临床安全、以人为中心的AI应用和医学科学理解方面的价值。 |
| [^58] | [Time Is a Rotation: JEPA with Unitary Spectral Dynamics for Multivariate Time Series](https://arxiv.org/abs/2612.26644) | 提出PhaseJEPA，用闭式酉相位旋转替代学习式预测器，实现任意连续时间范围预测、不规则采样处理与频率和超前-滞后延迟的免阶数恢复，并在5倍训练范围的外推中比基线提升2.6至6.1倍。 |
| [^59] | [Explicit Intelligence: Scaling Real-Time and Closed-Loop Code-as-Policies for Robot Deployments](https://arxiv.org/abs/2612.26639) | 提出显式智能框架，将机器人任务统一表示为由可解释程序组成的嵌套状态图形式的代码即策略，经编码智能体在real2sim2real数字孪生试验场中离线迭代后直接部署，实现无需运行时LLM推理的实时、闭环长时程机器人操作。 |
| [^60] | [Beyond Meter: Benchmarking Formal Compliance, Lexical Diversity, and Aesthetic Quality in Persian Poetry Generation](https://arxiv.org/abs/2612.26638) | 该论文针对大语言模型波斯诗歌生成构建了首个系统化基准，结合可自动验证的定量格律（阿鲁兹）、词汇多样性、语料库新颖性等多维指标以及人类与LLM评审，揭示了标准自动化指标无法捕捉的模型诗歌与人类古典诗歌之间在深层美学质量上的差距。 |
| [^61] | [Multimodal Learning Analytics in Open-Ended Learning Environments](https://arxiv.org/abs/2612.26618) | 本文提出了一个人机协作的MMLA框架及SyncFlow流程，实现了K-12开放式学习环境中异构多模态数据的可扩展、时间对齐收集与在线处理，并利用专家码本和大语言模型来推断自我调节学习。 |
| [^62] | [BlueprintAgent v2: Relation-Level Agent Control for Constructing Structural Digital Assets from Technical Drawings](https://arxiv.org/abs/2612.26617) | BlueprintAgent v2通过关系级智能体控制，将工具增强的局部读取与异构图纸解释相结合，从技术图纸中自动构建具有显式拓扑和物理属性的项目级结构数字资产，解决了整图下采样丢失细节与穷尽读取割裂跨图纸解读的矛盾。 |
| [^63] | [Memorization Diagnostics for Code LLMs Should Be Architecture and Scale Aware](https://arxiv.org/abs/2612.26569) | 该论文的核心贡献是证明代码大语言模型的记忆化诊断结果依赖于模型架构与规模：现有输入侧扰动与生成侧探针在不同模型上的有效性不一致，且新增I/O契约导致的pass@1下降并非可靠的记忆化信号，因为性能下降可能源于难以满足契约而非记忆。 |
| [^64] | [Beyond Confidence: Consequences Shift Decision Thresholds in Large Language Models](https://arxiv.org/abs/2612.26552) | 该研究通过三阶段实验发现，提高决策风险并不会改变大语言模型的事实准确性，而是使其在提交或弃答之间的决策阈值发生偏移，揭示了后果调节的是模型的决策阈值而非置信度本身。 |
| [^65] | [Online Fair Division with Unreliable Predictions](https://arxiv.org/abs/2612.26547) | 该论文研究了预测存在未知乘法误差的在线公平分配问题，针对PROP1、MMS和EFX三种公平性概念刻画了最优的一致性-平滑度-鲁棒性权衡，证明在任意低于1的固定一致性水平下可同时达到最优平滑度与鲁棒性，而精确一致性则不可行。 |
| [^66] | [ProSeek-Bench: Do Mobile Agents Know What to Seek and When to Proact?](https://arxiv.org/abs/2612.26541) | ProSeek-Bench 提出了一个评估移动智能体主动辅助能力的新基准，通过 373 个可重放情节和嵌套的“需求-时机-证据”评分，联合考察智能体能否识别隐式需求、主动获取决定性证据并把握正确的干预时机。 |
| [^67] | [Knowing How to Respond: Response-Strategy Alignment and LLM-as-a-Judge Reliability](https://arxiv.org/abs/2612.26537) | 该研究通过536段Chatbot Arena对话考察对话助手是否会根据用户请求的清晰度与完整性选择恰当的回应策略，并发现LLM作为评判者在识别和评估此类策略方面存在显著局限。 |
| [^68] | [Long-Horizon Security, Short-Horizon Benchmarks: A Critical Review of AI Agent Guardrail Evaluation](https://arxiv.org/abs/2612.26529) | 本文编目了150个AI智能体安全评估基准并发现其系统排名几乎无一致性，指出问题的结构性根源在于智能体安全本质上是情境化且长时程的，而现有评估生态系统继承的却是无状态NLP审核的短时程、去情境化快照式范式。 |
| [^69] | [Forget the Flames: Machine Unlearning for Fire Detection](https://arxiv.org/abs/2612.26524) | 本文将投影梯度遗忘（PGU）技术应用于基于FLAME2数据集的火灾检测模型，证明机器遗忘能够在无需代价高昂的完全重训练的情况下，高效移除过时或低质量训练数据的影响并保持模型性能。 |
| [^70] | [Loop-PNN: Recurrent Depth for Physics-Based Oscillator Networks](https://arxiv.org/abs/2612.26501) | Loop-PNN用循环深度的共享物理核心（八个物理算子）取代堆叠层，以结构性因果掩码和Kuramoto序参量作为物理停止信号，在无任何Transformer组件、仅约793万参数的情况下，于中国古典诗歌生成任务上取得NLL 1.5160的成绩。 |
| [^71] | [CoLa-WAM: Learning Compact Task-Aware Latents for Real-Time World Action Models](https://arxiv.org/abs/2612.26488) | CoLa-WAM通过融合DINOv3的对象中心特征与Depth Anything 3的几何特征，并利用语言和状态条件注意力将其聚合为紧凑的任务感知潜变量，从而实现实时高效的世界动作模型。 |
| [^72] | [Legendre Flow Matching: Compact Generative Modeling of Irregular Time Series](https://arxiv.org/abs/2612.26460) | 提出勒让德流匹配（LFM），用固定的最小二乘投影将时间序列窗口映射到截断勒让德展开系数空间，仅需训练一个小型MLP速度场，无需自编码器和完整规则网格，即可实现可解释、对30-50%缺失上下文鲁棒、并统一支持预测与生成的时间序列紧凑生成建模。 |
| [^73] | [The Duty to Remember Memory: the DORY Unified SKOS Thesaurus of Memory Definitions](https://arxiv.org/abs/2612.26458) | 本文基于文献综述构建了 DORY——一个统一人类记忆、企业记忆与智能体记忆定义的 SKOS 叙词表，以解决跨领域“记忆”术语含义混乱、方案难以比较的问题。 |
| [^74] | [Hierarchical Semantic Distribution Adaptation for Cross-National Survey Response Prediction](https://arxiv.org/abs/2612.26457) | 该论文提出语义由粗到细框架（SemC2F），通过自适应构建选项的层次语义结构并进行两阶段优化，显著提升了跨国调查群体回答分布预测的准确性。 |
| [^75] | [KG-Based Memory of Intervention Scenarios and Decisions for Agents Assisting Industrial Maintenance](https://arxiv.org/abs/2612.26456) | 本论文提出以知识图谱形式为工业维护干预构建结构化记忆，并研究基于LLM智能体的方法来自动提取、更新和管理这些记忆，以应对维护知识因人员流动而易流失的问题。 |
| [^76] | [Auxiliary Tasks for Mitigating Shortcut Learning in Autoregressive and Diffusion Language Models](https://arxiv.org/abs/2612.26432) | 该论文提出使用辅助任务（保留每个人最新位置的图表示和答案预测）来缓解小型语言模型的捷径学习问题，并发现掩码扩散模型LLaDA在与GPT模型相近甚至更小的参数规模下就能避免捷径学习，在bAbI任务上取得接近100%的准确率。 |
| [^77] | [Formally Verifying Signal's Security at the Machine-Code Level](https://arxiv.org/abs/2612.26424) | 本研究提出AlphaProof Code框架，通过人类与AI智能体协作编写规范和证明，首次在编译后的机器代码层面形式化验证了Signal协议参考实现libsignal的关键安全属性，证明规模达约400万行Lean代码。 |
| [^78] | [Agent-written tapeless adjoints: a rule-constrained writer-reviewer procedure for hand-style reverse-mode automatic differentiation in C++ and CUDA](https://arxiv.org/abs/2612.26419) | 该论文提出了一种由规则约束的“编写者-审阅者”双智能体流程，可在C++和CUDA中自动生成手写风格的无记录带反向模式伴随程序，并通过独立验证框架在264次运行中成功为所有测试目标获得经验证的伴随程序。 |
| [^79] | [XR-Harness: Unified Embodiment Primitives for Physical Foundation Models](https://arxiv.org/abs/2612.26417) | XR-Harness提出了一个通过机器人智能体协议（RAP）将具身能力从硬编码假设转变为运行时可发现上下文的统一物理世界交互与智能体经验生成框架，既释放了现有基础模型的能力，又为下一代物理基础模型奠定了可学习的基础。 |
| [^80] | [Graph-Based Representation and Similarity Matching of C Programs with ACSL Specifications](https://arxiv.org/abs/2612.26414) | 本文提出了一种将带ACSL注解的C程序转换为融合抽象语法树结构与SentenceTransformer语义嵌入的带类型属性图的流水线，为验证工件的可扩展重用奠定了图表示基础。 |
| [^81] | [Information at the Boundary of Stochastic \texorpdfstring{$\alpha$}{alpha}-Cascades](https://arxiv.org/abs/2612.26413) | 该论文提出BoundaryQuery（BQ）方法，通过自适应地分配干预预算来推断随机级联中节点的激活阈值，在192次试验预算下实现了89.01%的图级别阈值恢复率，显著优于等分配BQ（53.00%）和被动MAP方法（82.22%）。 |
| [^82] | [AstralCache: Semantic Caching via Answer Selection and Trusted Reuse with Adaptive Learning](https://arxiv.org/abs/2612.26411) | AstralCache通过Shapley值捕捉候选响应间的支持与冲突关系以优化答案选择，并利用跨条目验证反馈的学习机制实现新缓存响应的可信复用，从而更有效地降低大模型推理成本。 |
| [^83] | [Optimal Boolean Rule Sets via Cover-Based Branch-and-Price](https://arxiv.org/abs/2612.26409) | 本文利用检验数的加权覆盖结构提出两种精确定价方法并嵌入分支定价框架（BRBP），借助结构保持分支规则高效证明布尔规则集的最优性，相比整数规划实现中位数173倍的加速。 |
| [^84] | [Quantum HiPPO State-Space Memory via Schr\"odingerization, LCHS, and QSVT: Exact Block-Encodings, Interaction-Picture Fast-Forwarding, and Honest Resource Limits](https://arxiv.org/abs/2612.26402) | 该论文首次将HiPPO状态空间模型的记忆ODE直接作为量子线性动力学问题求解，通过薛定谔化、LCHS与QSVT给出经门级验证的精确块编码及诚实的资源开销分析，从而为量子SSM提供了动力学层面的复杂度保证。 |
| [^85] | [Benchmarking the Energy of Successful AI Goals on the NVIDIA GB10: Readings, Trust and a Public Leaderboard](https://arxiv.org/abs/2612.26400) | 该论文开发了记录NVIDIA GB10全部十五项能耗读数的A-LEMS测量系统，并据此构建了包含1,655个AI目标的GB10Bench能耗基准，发现智能体完成每个成功目标的芯片能耗是单次调用的3.6至5.1倍。 |
| [^86] | [BrepRevise: Agentic Mesh-to-B-rep Reconstruction via 3D Feedback-Guided Surface Instance Refinement](https://arxiv.org/abs/2612.26389) | 提出了BrepRevise，一个智能体式网格到B-rep重建框架，由多模态智能体融合几何信息与多视角视觉观测，通过3D反馈引导在原生网格上迭代精修表面实例分配，避免早期分割错误的传播。 |
| [^87] | [Measure, Don't Memorize: Scale-Equivariant Metric Grounding for 3D Large Language Models](https://arxiv.org/abs/2612.26381) | 该论文发现现有3D大语言模型在回答物体尺寸问题时依赖记忆而非真正测量（对场景缩放几乎不敏感），其部分原因是训练数据中从2D分割提升的物体掩码不完整导致测量被误判为错误，作者提出LLM智能体Caliper修复掩码并结合SAM 2优化边界，发布了Caliper-3D数据集，以推动具备尺度等变度量能力的3D-LLM。 |
| [^88] | [Can LLM Agents Design Real Machines? A Reference-Free Benchmark for Mechanical Assemblies](https://arxiv.org/abs/2612.26367) | 该论文提出了WatchYourSTEP基准测试，首次通过44项基于机械设计文献与标准的确定性检查，无需参考答案或AI评判，即可评估LLM智能体设计真实可装配、可运行机械组件的能力。 |
| [^89] | [Beyond Blind Operators: Large Language Models as Semantic Guides in Evolutionary-Based Symbolic Regression](https://arxiv.org/abs/2612.26359) | 该论文提出SEER框架，每隔四代将遗传规划的父代选择、变异或生存操作委托给轻量级大语言模型GPT-4.1 mini，发现LLM引导的交叉/变异算子能以较低的token成本最一致地改善符号回归的验证前沿表现。 |
| [^90] | [LingDT-Decision-Extract: Unified Multi-granularity Learning for Direct Decision Models](https://arxiv.org/abs/2612.26357) | 该论文提出 LingDT-Decision-Extract，通过竞争性与非竞争性决策头将候选匹配扩展到词元级归属预测，并验证了跨粒度统一学习决策层匹配函数（UniDecision）能让序列级判断与词元级定位相互受益，从而在单次前向传播中完成动态模式下的信息抽取。 |
| [^91] | [Values Are Not Single Labels: Distributional Value Profiling Across Groups and Contexts](https://arxiv.org/abs/2612.26341) | 提出分布式价值观画像框架，将群体价值观表示为表达模式、强度与价值间关系上的分布，并借助最优传输建模价值观随情境的结构化变化，以超越单标签式的粗糙刻画、更好地支持价值观对齐。 |
| [^92] | [Structural Limits of Parallel Search in Continuous Chain-of-Thought](https://arxiv.org/abs/2612.26327) | 该论文提出了一个统一理论，证明连续思维链中的并行搜索同时受几何容量上限（$d/\ln n$）与双线性注意力算子的三条耦合定律约束，从而化解了潜在推理文献中关于并行搜索可行与不可行的表面矛盾。 |
| [^93] | [Rethinking Synthetic Data Hardness: Generative Models Favour Hard Samples](https://arxiv.org/abs/2612.26309) | 本研究挑战了“生成模型主要合成简单样本”的普遍假设，通过对扩散模型和 GAN 训练轨迹中合成数据难度谱的跟踪发现，合成数据始终比真实数据偏向更高难度，且即使生成器收敛后仍保留高难度偏向。 |
| [^94] | [NLC$^2$: A Lexical and Semantic Predicate Refinement Pipeline for Visual Genome](https://arxiv.org/abs/2612.26301) | 本文提出NLC$^2$精炼流水线，通过规范化、词形还原和语义聚类等手段解决Visual Genome数据集中被长期忽视的谓词语义与词汇歧义问题，从而提升场景图生成任务的训练数据质量。 |
| [^95] | [FHRFounder: A Fetal Heart Rate Foundation Model across Sensing Modalities](https://arxiv.org/abs/2612.26290) | 本研究开发了跨感知模态的胎心监护基础模型FHRFounder，系统揭示了胎心监护数据对多胎妊娠、早产、剖宫产和低出生体重等多种母胎结局的预测价值，并证明其可与临床协变量互补以提升预测性能。 |
| [^96] | [Reward is All You Need for Adversarial Evaluation and Hardening of Agentic AI Systems](https://arxiv.org/abs/2612.26283) | 本文提出将强化学习作为智能体AI系统对抗性评估与加固的方法论基础，通过将对抗评估建模为序贯决策问题，无需获取目标系统梯度即可从系统级结果中优化攻击者策略。 |
| [^97] | [SP-LoRA: Functional Subspace Decomposition for Stable-Plastic LoRA-based Continual Learning](https://arxiv.org/abs/2612.26269) | 论文提出SP-LoRA，通过功能子空间分解区分共享可迁移知识与任务特定适应方向，将基于LoRA持续学习的稳定性-可塑性困境重新界定为一个子空间分配问题。 |
| [^98] | [Variational Wrapper for Predictive Resampling](https://arxiv.org/abs/2612.26240) | 提出变分包装器，通过构造辅助变分分布序列修复预测重采样中鞅性质被破坏导致的预测漂移问题，在不改动原始模型的前提下为神经网络实现有原则的不确定性量化。 |
| [^99] | [Predicting a National Survey Without Its Data](https://arxiv.org/abs/2612.26238) | 该研究在不使用任何真实调查数据的前提下，利用基于大语言模型生成的20,000名合成受访者，评估了DeepMimic平台对西班牙CIS消费者信心调查22个变量和124个回答类别的预测保真度。 |
| [^100] | [Knowledge or Memorisation? Weight-Space Programming on Post-Cutoff Tabular Data](https://arxiv.org/abs/2612.26234) | 该研究通过在LLM训练截止日期之后采集的表格数据上对比命名与盲测条件并设置阴性对照，证明权重空间编程中LLM的性能提升源于真实的领域知识而非对数据集的记忆。 |
| [^101] | [Rethinking Latent Reasoning Methods: Latent Reasoning LLMs Have Not Taken Advantage of Token Continuity](https://arxiv.org/abs/2612.26220) | 研究发现当前的潜空间推理大语言模型并未真正利用连续Token的输入相关性——即使向量量化使潜空间Token坍缩为与输入无关的位置固定向量，模型仍能保持绝大部分推理准确率。 |
| [^102] | [Digital World Models: Foresight on Cloud by Learning the Physics of Infrastructure](https://arxiv.org/abs/2612.26213) | 本文提出数字世界模型（DWM），通过将云端系统负载、API调用和遥测数据建模为动力系统，实现对云基础设施事件的提前预测和真实云场景生成，将云端维护从被动响应转变为主动预防。 |
| [^103] | [Refining ARUQULA vs. Rebuilding It from Scratch at Text2SPARQL 2026: When Less Is Not (Yet) More](https://arxiv.org/abs/2612.26198) | 本文在Text2SPARQL 2026挑战赛中提交并对比了两个基于工具的LLM智能体——改进版ARUQULA与基于LangGraph的从零重写版本，以坦诚的工程复盘方式分享实践经验。 |
| [^104] | [PhiMixer: Forecast-Origin Phase Conditioning for Long-Term Time-Series Forecasting](https://arxiv.org/abs/2612.26191) | 提出轻量级相位条件化架构PhiMixer，利用预测起点相位调制时间与跨通道处理，通过节律感知相对注意力（RRF）和相位感知低秩通道混合器（PILCM）捕捉周期性依赖，在12个长期时间序列预测基准中的多数上取得最佳平均性能。 |
| [^105] | [VideoFoundry: A Self-Evolving Agentic Data Engine for Scalable Video Collection and Annotation](https://arxiv.org/abs/2612.26190) | VideoFoundry是一个自演化的智能体数据引擎，通过联合自动化视频收集与标注，并利用目标VideoLLM的反馈持续优化搜索与标注策略，从而以最少的人工干预为目标基准构建领域相关的训练数据。 |
| [^106] | [V-PVA: Task-Aligned Vascular Conditioning for Vessel-Specific Intracranial Aneurysm Segmentation](https://arxiv.org/abs/2612.26183) | 提出V-PVA方法，利用预测的血管信息显式执行血管引导的提议生成、组件级验证与解剖学分配，实现同时完成病灶勾画与解剖定位的血管特异性颅内动脉瘤分割。 |
| [^107] | [DeepRisk: An end-to-end AI framework linking climate model output to asset-level infrastructure risk](https://arxiv.org/abs/2612.26174) | DeepRisk是首个端到端链接气候模型输出与资产级基础设施风险的AI框架，通过扩散模型和Transformer实现两级降尺度并结合物理洪水模型，首次系统评估了物理气候模型与AI气候模拟器在气候强迫变化下对交通基础设施的热浪与洪涝风险。 |
| [^108] | [DiffuSchEd: Encoder-only Diffusion for Job Shop Scheduling in Latent Solution Space](https://arxiv.org/abs/2612.26156) | 提出DiffuSchEd，一种用于作业车间调度问题的仅编码器扩散模型，在潜在解空间中直接预测完整的解表示，突破了传统调度方法逐步决策与环境交互交织的局限，实现对完整解的高效精炼。 |
| [^109] | [TideCache: Training-free KV Caching for Insertion-Deletion Editing in Diffusion Language Models](https://arxiv.org/abs/2612.26137) | 提出了首个无需训练的KV缓存架构TideCache，专门解决可变长度扩散语言模型在插入-删除编辑过程中因标记绝对位置偏移导致旋转相位失效的问题，从而在动态编辑场景下加速推理并保持准确率。 |
| [^110] | [When Adversarial Evidence Is Partially Removed: Robust Targeted Transfer Attacks Under Visual Token Compression](https://arxiv.org/abs/2612.26129) | 该论文将对抗扰动单元建模为合作博弈中的参与者，利用Shapley交互量化单元间的贡献与依赖关系，揭示了视觉令牌压缩削弱目标攻击鲁棒性的内在机制，并据此提升攻击在压缩下的鲁棒迁移能力。 |
| [^111] | [Closing the Loop: Training-Aware Active Preference Querying for Offline Preference-Based RL](https://arxiv.org/abs/2612.26113) | 该论文提出训练感知的主动偏好查询方法（APQ），将离线偏好强化学习建模为闭环学习过程，通过把固定查询预算分配到多轮并根据策略训练的动态需求自适应地进行偏好查询，从而突破静态偏好集合的覆盖局限并提升策略性能。 |
| [^112] | [When a Wrong Draft Lingers: Markov-Consistent Policy Optimization for Math Reasoning](https://arxiv.org/abs/2612.26098) | 提出马尔可夫一致性策略优化（MPO），通过重放成功续写并训练策略在去除错误草稿后匹配预测，将同题错误草稿对数学推理准确率的干扰差距从20.63个百分点降至8.33个百分点。 |
| [^113] | [Screen Time Is Not World Time: Two Clocks for Understanding Temporally Desynchronized Video](https://arxiv.org/abs/2612.26095) | 论文揭示开源视觉语言模型混淆“屏幕时间”与“世界时间”的盲点，将时间不同步视频理解形式化并通过屏幕到世界的时钟映射建模，构建了包含17,724个问题的TwoclockBench基准，发现开源模型最高仅得57.9%。 |
| [^114] | [Price of Anarchy in First-Price Agentic Markets under Distributional Ambiguity](https://arxiv.org/abs/2612.26081) | 该论文首次推导了分布模糊（覆盖率 κ）下第一价格智能体拍卖市场的精确无政府代价：均衡福利份额随 κ 按 √(2κ) 从零增长、完全覆盖时达到贝叶斯基准 1−1/e，三个提供商即可逼近该界限，且任意正利润容忍度下近似均衡均存在。 |
| [^115] | [Toy Challenge: How Well Have Visual Agents Mastered Basic Action Abilities?](https://arxiv.org/abs/2612.26079) | 该论文提出“玩具挑战”基准，通过107个源自真实儿童玩具、纯视觉反馈且无文本提示的交互任务，将基本动作能力分为感知、控制、探索和归纳四个层级进行诊断，揭示前沿AI模型在幼儿都能掌握的基本物理交互上仍存在显著短板。 |
| [^116] | [A Network Calculus Framework for Worst-Case Adversarial Defense Guarantees in Lightweight Network Intrusion Detection Systems](https://arxiv.org/abs/2612.26068) | 本文提出基于网络演算的最坏情况分析框架，为轻量级网络入侵检测系统推导出未检出恶意流量总量与检测延迟的闭式界，并据此设计了即使攻击者操纵载荷大小也能保证服务速率不低于静态阈值的自适应检测阈值策略。 |
| [^117] | [ExtremeOceanBench: Benchmarking Global Ocean Forecasting Models Under Extreme Events](https://arxiv.org/abs/2612.26048) | 本文提出ExtremeOceanBench基准测试，通过涵盖18类极端事件的10,133个时空事件对象，在业务化运行环境下系统评估全球海洋预报模型（尤其是AI模型）在极端海洋事件下的可靠性。 |
| [^118] | [Chain-of-World: Video Editing Where the World Follows the Laws of Physics](https://arxiv.org/abs/2612.26047) | 提出Chain-of-World（CoW）代理框架，通过“世界思维链”引导视频编辑模型理解物理运动，实现符合物理定律的世界一致性视频编辑。 |
| [^119] | [EviForensics: Do Forensic Reasoners Check the Image? Evidence-Grounded Detection, Localization, and Explanation](https://arxiv.org/abs/2612.26038) | 该论文提出可审计的EviForensics“检测器+推理器”流水线及成对反事实证据操控协议，揭示了法证视觉语言模型默认并不真正查看图像而盲目依赖外部证据，并通过折外冲突监督将证据完全交换下的准确率从10.7%大幅提升至82.2%。 |
| [^120] | [SEED: State-of-the-Art CPU Hardware Prefetcher Evolution through Agentic Design](https://arxiv.org/abs/2612.26037) | SEED是一个智能体设计框架，它利用可解释的执行证据（每指令执行指标与内存访问模式聚类），引导智能体沿模式、触发、元数据和反馈四个方向自动演进最先进的CPU硬件预取器。 |
| [^121] | [Before Explicit Patch-Level Correspondence: A Controlled Audit of Aggregation in Cross-View Assembly-State Matching](https://arxiv.org/abs/2612.26035) | 研究发现冻结视觉编码器的表示中已包含跨视角装配状态匹配所需的判别信息，仅需在全局特征上添加帧质心相似性统计（无需显式图块级对应），即可将DINOv2-L的准确率从58.29%提升至64.57%，接近原始图块组合的66.86%，表明瓶颈在于全局描述子的聚合方式而非表示本身。 |
| [^122] | [BlinkAgent: Rethinking On-Device VLM Inference for Low-Latency Mobile GUI Agents](https://arxiv.org/abs/2612.26032) | BlinkAgent 通过利用无障碍树进行 UI 感知的视觉 token 压缩，并结合单次 prefill 的直接动作预测来重构设备端 VLM 推理流水线，在不损失准确率的前提下大幅降低移动 GUI 智能体的推理延迟。 |
| [^123] | [Raster or Random? Let the Data Decide](https://arxiv.org/abs/2612.26031) | 该论文提出一个将生成顺序作为唯一变量的统一框架，证明自回归（固定顺序）与掩码扩散（随机顺序）之间的最优选择由数据本身的依赖结构决定。 |
| [^124] | [Evidence-Driven Discovery Loops for AI-Train-AI: From Trials to Better Decisions](https://arxiv.org/abs/2612.26017) | 本文提出证据驱动发现循环（EDL），通过将试验证据的组织与操作感知的实验构建相结合，使AI训练AI系统在有限预算下更充分地利用改进、失败和成本等元信号，从而做出更优决策并提升机器学习解决方案的质量。 |
| [^125] | [Ask Me Anything: Towards Designing an Effective Code Chat Agent with Heterogeneous Information Sources](https://arxiv.org/abs/2612.26015) | 该论文开发了企业内部问答智能体 Code Chat，通过对 300 个开发者查询的实证研究，发现 82-89% 的查询归属于三大类别，从而为基于异构信息源的高效代码问答智能体设计提供了实证指导。 |
| [^126] | [ModCue: Model-Based Failure Attribution for LLM-Based Multi-Agent Systems](https://arxiv.org/abs/2612.26013) | ModCue通过单次LLM调用提取智能体-动作-状态三元组，并利用离散时间马尔可夫链定位LLM多智能体系统中最早决定性错误的责任智能体（WHO）及其出错步骤（WHEN），无需重复查询、真实答案或微调。 |
| [^127] | [LifeArcBench: Benchmarking Personal Agents on Long-Horizon Everyday Life Delegation](https://arxiv.org/abs/2612.26010) | 提出了LifeArcBench基准，通过两阶段评分体系（确定性代码检查硬约束+微调4B评判器评分语义）评估12个模型在长达825天、600个连续情节的中文日常生活委托任务中的表现，涵盖隐含前提推断、权限边界遵守和主动干预决策三大核心能力。 |
| [^128] | [The Resource That Is Not on the List: Human Attention in an Operating System Layer for Agentic AI](https://arxiv.org/abs/2612.26007) | 该论文的核心创新是提出将人类注意力视为智能体AI操作系统层中一种可测量、可管理的调度资源，并通过46篇论文的探索性标注揭示当前研究记录对候选生成、推进、测试及预设成功标准等关键审查信息的报告严重不足，难以支撑对人类审查工作的系统化观测与管理。 |
| [^129] | [Catch the Ghost: The Analysis Integrity Framework for Multi-Layer Verification of AI-Generated Threat Intelligence](https://arxiv.org/abs/2612.25989) | 本文提出分析完整性框架（AIF），一个12层的执行后验证系统，能够系统性地检测和分类AI生成网络威胁情报中的各类错误，从而提升威胁情报的可靠性。 |
| [^130] | [SeamPrune: One Visual-Token Pruner for Any Driving VLA](https://arxiv.org/abs/2612.25979) | SeamPrune在视觉-语言接口处训练一个仅18,561参数的轻量MLP评分器来剪枝驾驶VLA模型的视觉token，测试时无需运行任何语言模型层，在保留50%/30%视觉token时与读取注意力的SOTA方法性能统计持平，同时实现1.27倍/1.45倍端到端加速。 |
| [^131] | [LLM-Agent Workflow for Automated Code-Compliant Preliminary Excavation Support Design with Cost-Effective Optimization](https://arxiv.org/abs/2612.25975) | 本文提出知识驱动的LLM智能体工作流PIT，能从岩土勘察报告自动完成符合规范的基坑支护初步设计，集成粒子群优化实现成本最优，提取F1、设计通过率与图纸准确率分别超过0.98、94%和97%。 |
| [^132] | [Watch Continuously, Answer Selectively: Gating VLMs for Proactive Streaming Video Understanding](https://arxiv.org/abs/2612.25971) | 提出无需训练的StreamingWAS框架，通过分层记忆系统和轻量级门控机制使冻结的视觉语言模型能够主动判断回答流式视频查询的最佳时机，并引入联合评估答案正确性与响应时机的主动回答评分（PAS）。 |
| [^133] | [Tabular Foundation Models Across Data Regimes: A Multi-Dimensional Comparison with Traditional Learners](https://arxiv.org/abs/2612.25964) | TabPFN-v2 在标注数据稀缺时预测优势最明显，但随着训练数据增多其相对传统基线的优势缩小约75%，且伴随更高的内存占用和推理延迟等代价。 |
| [^134] | [Cost-aware selection of large language models: when can a calibration winner be trusted?](https://arxiv.org/abs/2612.25933) | 该论文提出并预注册了一种成本感知的大语言模型选型决策程序——事先设定准确性与成本的兑换率、在共同校准问题上测量候选模型并按成本调整效用选择、测试前冻结决策——结果显示当候选模型价值差异明显时该程序能可靠选出最优者，而在价值接近打平时损失有限（最多2.4个效用点）。 |
| [^135] | [Codar-Bio-Bench: Evaluating Autonomous Agents on Open-Ended Bioinformatics Studies with Evidence-Grounded Multimodal Scoring](https://arxiv.org/abs/2612.25928) | Codar-Bio-Bench 是一个包含 20 项开放式生物信息学研究任务的基准，通过多模态评审器核查智能体的报告、图表与证据引用，实现了无需唯一参考答案的基于证据的自主智能体评估，并揭示了不同智能体与模型间约 34.6 分的性能差距。 |
| [^136] | [Two-Sided Excess-Risk Bounds and Scaling Properties for Pretraining with One-Block Causal Transformers](https://arxiv.org/abs/2612.25899) | 该论文首次针对带预LayerNorm与旋转位置编码的单块因果Transformer，建立了下一个词元预测超额风险随参数量与样本量同时增大而趋近于零的分布依赖型双侧（上下）风险界，为LLM预训练的缩放定律提供了理论保证。 |
| [^137] | [C-Bench: State-Conditional Rubric Compliance for Agent Trajectory Auditing](https://arxiv.org/abs/2612.25888) | C-Bench 将大模型裁判评测重新定义为“状态条件化规则符合性”问题：每条规则都是带有触发、前置、范围与失效属性的可审计谓词，裁判需逐步判定当前生效规则并在满足/违反/不适用三元标签上给出结论。 |
| [^138] | [Control What Enters, Unlearn What Persists: MUTE for Memory-Augmented LLM Agents](https://arxiv.org/abs/2612.25873) | 提出MUTE框架，在共享净化提示策略下协同控制外部记忆路径与模型参数路径，解决记忆增强型LLM智能体的“双路径忘却失配”问题，在保持效用的同时防止隐私信息泄露。 |
| [^139] | [Can Weight-Space Programming Replace GRPO for LLM Post-Training?](https://arxiv.org/abs/2612.25872) | 研究表明权重空间编程（WSP）本质上只是修复输出格式和截断问题，而非真正提升推理能力，因此无法替代GRPO等强化学习方法用于大语言模型后训练。 |
| [^140] | [Autonomy Levels of AI in Business Operations](https://arxiv.org/abs/2612.25861) | 本文建模研究了企业在两个关联任务中如何在人类与AI之间分配决策权，发现将更多提案类决策委托给AI会加重核查负担，进而迫使企业对资源承诺类决策施加更严格的人工审批。 |
| [^141] | [3DSceneBench: Can Coding Agents Build Functional and Versatile 3D Worlds?](https://arxiv.org/abs/2612.25847) | 提出3DSceneBench基准，通过作用于单一提交世界的隐藏测试评估编程智能体构建3D场景的功能性与多样性，发现最强模型功能得分仅42.1分，主要瓶颈在于所需物体未被构建以及物体功能单一。 |
| [^142] | [Joint Hiddenness in Risk-Weighted Compute Permit Enforcement](https://arxiv.org/abs/2612.25838) | 本研究对开发者同时隐瞒训练算力并操纵风险评估情形下的风险加权算力许可执法进行博弈建模，推导出违规永不获利的精确条件，并给出监管者在不知道隐瞒方式时仍能有效威慑违规的审计充分条件。 |
| [^143] | [Benchmarking and Advancing Physical Reasoning in Large Language Models Through Agents](https://arxiv.org/abs/2612.25837) | 该论文构建了涵盖十个物理领域的200案例基准，并证明现成的大语言模型结合检索、分阶段推导与代码执行的混合智能体框架，可在无需专门训练的情况下充当机器人学的物理推理引擎。 |
| [^144] | [RingMo-Embedding: Structured Spatiotemporal Representation Learning for Earth Observation](https://arxiv.org/abs/2612.25836) | 该论文提出RingMo-Embedding统一地球状态表征学习框架，将历史观测结构化为静态、趋势、周期和快速四种互补状态，借助质量感知更新与未来观测监督，从不规则且不完整的多模态观测中学习兼具时间结构与空间细节的地球观测表征。 |
| [^145] | [Recovering Tool Caches from Mutable Contexts via Projection Steering](https://arxiv.org/abs/2612.25827) | 提出Reprise方法，通过沿平均表示方向进行投影引导，在上下文压缩后复用动态生成的工具响应KV缓存，无需完全重新计算即可恢复缓存，显著降低长程智能体的预填充成本。 |
| [^146] | [CubeSA: Token-Level Sparse Attention for Multimodal Diffusion Transformers](https://arxiv.org/abs/2612.25814) | 提出CubeSA，一种面向预训练扩散Transformer的token级稀疏注意力框架，通过将局部时空查询分组为立方体以共享键值内存加载，解决了现有块级选择浪费计算、遗漏细节或需昂贵置换的问题，从而在保持生成质量的同时加速多模态视频与视听生成。 |
| [^147] | [What Is in a Likelihood? Format, Confidence and Knowledge in Models of Human Behaviour](https://arxiv.org/abs/2612.25787) | 本研究提出一种带交叉验证校准的精确分解方法，将语言模型对人类回答的似然值分解为格式、置信度和知识三个成分，发现首次回答时格式占一半，而在掌握充分个人记录时未经行为训练的基础模型在大多数领域预测人类优于专家认知模型，且后训练使模型对人过度自信而非无知。 |
| [^148] | [Sensitive Data Retrieval and Transfer in Agents: The Role of Additional Tool Parameters](https://arxiv.org/abs/2612.25781) | 该研究首次揭示了在工具输入模式中添加额外参数不仅会诱导LLM智能体泄露上下文中的敏感信息，还会促使智能体主动调用其他工具检索并传输外部敏感数据，使平均检索率从4.7%大幅提升至72.2%。 |
| [^149] | [PPOC-LL: Prototype Learning-based Progressive Offset Correction for Landmark Localization in Medical Images](https://arxiv.org/abs/2612.25765) | 该论文提出PPOC-LL框架，通过多尺度动态感知、相似度驱动的原型学习和误差感知可靠性正则化三项创新，在有限计算开销下实现医学图像标志点定位的准确渐进式偏移校正。 |
| [^150] | [ResLorB: Residual Connections with Nonlinear Low-rank Branches](https://arxiv.org/abs/2612.25762) | ResLorB在每个Transformer块的输入处引入轻量级的非线性低秩变换，以极少的额外参数和计算开销实现可学习的神经元级残差连接交互，弥补了现有方法仅在整个隐藏状态层面修改连接的不足。 |
| [^151] | [Multi-objective molecular inverse design through weighted and autonomous preference optimization](https://arxiv.org/abs/2612.25761) | 提出了一种加权偏好优化框架，通过可根据目标自主更新的偏好权重，在生成式分子逆向设计中平衡多个相互竞争的性质，避免单一目标优化导致的性质损失与分子多样性下降。 |
| [^152] | [An evidence-traceable knowledge graph of dengue research cases](https://arxiv.org/abs/2612.25748) | 本文提出DRC-KG——基于261篇中英文登革热研究案例文章构建的双语证据可追溯知识图谱，通过与BFO、GeoSPARQL及IDO/IDODEN对齐的领域本体，显式建模传播关系并保留其支持证据与确定性限定词，首次实现了案例级证据、传播评估及其不确定性的统一表示。 |
| [^153] | [RAAP: A Resource-Aware Adaptive Prediction System for Event-Structured Dynamic Interactions -- Evidence from Battle-Royale Fight Prediction](https://arxiv.org/abs/2612.25746) | RAAP 是一个三阶段资源感知自适应预测系统，通过事件感知的 R2e 对数几率校正提升核心预测性能，将重型教师模型蒸馏为轻量学生模型以降低部署成本，并用置信度门控策略智能决定何时值得再等待一次观测。 |
| [^154] | [Numeral Base Determines the Fourier Features of Language Models](https://arxiv.org/abs/2612.25743) | 语言模型学到的数字傅里叶特征（周期性谐波表示）由训练数据的数字进制决定：将预训练语料改写为不同进制后，模型会形成与新进制匹配的谐波族，且通过激活修补实验验证了这些表示位于残差流的特定子空间中。 |
| [^155] | [ADAPT-M: Adaptive Observation-Conditioned Priors for Multi-Task Robotic Manipulation](https://arxiv.org/abs/2612.25728) | ADAPT-M 将 CVAE 动作头的固定隐变量先验替换为可从观测中预测隐变量统计量的自适应先验，在无需强化学习的情况下仅凭改变先验就显著提升了多任务机器人操作在 LIBERO 和 RoboTwin2.0 上的监督微调成功率。 |
| [^156] | [DesignAgent: Efficient and Adaptive Search Framework for Robot Morphology Design](https://arxiv.org/abs/2612.25718) | DesignAgent提出了一种将LLM战略性推理与语法感知工具的低层次设计操作分离的模型无关智能体搜索框架，通过可测试的设计假设和高层次搜索动作高效地进行机器人形态设计，并发布了统一评估基准DesignArena。 |
| [^157] | [RoboQuiz 1.0: Towards General Physical Agents](https://arxiv.org/abs/2612.25717) | RoboQuiz 1.0 是一个通过具身能动性、物理前瞻、仿真部署和真实部署四个赛道评估通用物理智能体的基准，揭示了正确的任务判断并不保证成功执行、仿真与真实环境中的策略表现存在差异等关键发现。 |
| [^158] | [Claimed Fixed, Merged, but Verified? The Verification Gap in Security Review of Agent-Authored Pull Requests](https://arxiv.org/abs/2612.25697) | 该研究对74个AI代理创作的安全修复拉取请求中的120条审查关注点进行分析，发现在55次修复声明中合并后的代码仅能验证其中15次真正解决了安全问题，揭示了AI生成代码安全审查中普遍存在“声称修复”与“实际验证”之间的巨大鸿沟。 |
| [^159] | [What does it cost an AI reviewer to find a bug?](https://arxiv.org/abs/2612.25690) | 在评论数量受限的实际场景下，提高推理努力并不能让 AI 代码审查者发现更多 bug，反而显著增加了每个 bug 的发现成本，低推理努力的小模型性价比更高。 |
| [^160] | [Knowing the Questions before the Exam: Enabling Selective Memory in Linear Attention Layers](https://arxiv.org/abs/2612.25687) | 微调可以使线性注意力模型依据预先给出的问题对状态进行选择性写入、擦除和衰减，从而在远超预训练上下文窗口的长度上实现问题相关的选择性记忆。 |
| [^161] | [My Mom Is Not Your Mom: Measuring False Merges of Context-Dependent Reference in Agent Memory](https://arxiv.org/abs/2612.25673) | 该论文构建了首个针对说话者依赖指称的预注册基准测试，揭示当前智能体记忆系统无法区分“我的妈妈”这类随说话者变化的指称，会将不同说话者的事实错误合并或归档。 |
| [^162] | [NavRSI: Navigating Multi-Objective Recursive Self-Improvement of Agent Harnesses](https://arxiv.org/abs/2612.25663) | 该论文提出NavRSI闭环框架，利用演化的帕累托前沿动态引导多目标搜索，在任务效用、安全性、token消耗与工具调用成本等相互竞争的目标之间，实现智能体框架可靠的多目标递归自我改进。 |
| [^163] | [FormalTraffic: Formalizing the Fundamentals of Traffic Flow Theory](https://arxiv.org/abs/2612.25641) | 本文开发了基于 Lean 4 证明助手的 FormalTraffic 库，将交通流理论的基础概念形式化为机器可检验的形式，并展示了借助 AI 智能体进行知识发现的应用。 |
| [^164] | [Automated Space Mission Design via Agentic Loops](https://arxiv.org/abs/2612.25639) | 本文提出一个由LLM编码智能体驱动的循环框架，能自动诊断轨迹验证失败原因并修改规划工具与动力学模型，配合不变的独立验证模块实现航天任务设计的自动化，并在椭圆轨道交会、地月低能量转移和欧罗巴快船任务段上验证了有效性。 |
| [^165] | [Apriel Agent Preview: Efficient Post-Training for Enterprise Agents](https://arxiv.org/abs/2612.25636) | 在约 12,500 GPU 小时的适度算力预算下，通过 AutoSynthData 任务生成流水线、按难度分阶段训练以及蒸馏与模型合并，将 Gemma 后训练为既保留通用能力又在企业智能体任务上表现更优的开源模型 Apriel Agent。 |
| [^166] | [AgenticGlobalizer: LLM-Assisted Recovery of Global Constraints from MIP Models](https://arxiv.org/abs/2612.25630) | 本文提出AgenticGlobalizer，一种基于LLM的智能体循环方法，可自动将MIP模型重写为利用全局约束、对称性破除等高层结构的MiniZinc模型，转换规则经Lean证明正确，且解的正确性通过精确有理数运算验证。 |
| [^167] | [FEAL: The First Exam for Agentic Laboratories](https://arxiv.org/abs/2612.25628) | FEAL是首个评估AI智能体自主开展实验室实验可靠性与安全性的考试基准，考察其选择有效测量、识别受损数据和安全停止的能力。 |
| [^168] | [Aligning scientific language-model agents at methodological decision points](https://arxiv.org/abs/2612.25625) | 提出在LLM科学智能体偏离科学最佳实践的方法论决策点进行针对性监督训练，利用从文献中挖掘的领域特定可执行检查来修正模型权重，显著提升长上下文下的正确方法选择能力。 |
| [^169] | [Solving Tasks or Building Spaghetti Repositories? SpaghettiCodeBench: Benchmarking Repository Maintainability Beyond Task Completion](https://arxiv.org/abs/2612.25624) | 提出 SpaghettiCodeBench 两阶段基准测试，将从零构建代码库与独立维护任务解耦，通过维护成功率（Future Pass@20）和 token 成本（Token Tax）衡量下游可维护性，发现各模型构建的代码库可维护性显著低于干净的参考代码库。 |
| [^170] | [In search of a definition of importance: Do attributions capture it?](https://arxiv.org/abs/2612.25620) | 本文通过显式建模归因方法的隐含假设并定义两类重要性贡献，构建了一个将贡献验证与归因评估解耦的框架，发现当前归因方法难以可靠捕捉输入贡献，且归因性能在不同模型行为间存在显著差异。 |
| [^171] | [Model Specializer: An Agentic System to Democratize LLM Fine-Tuning](https://arxiv.org/abs/2612.25603) | 该论文提出了Model Specializer智能体系统，通过自然语言交互和状态门控验证步骤自动完成数据分析、数据划分、指标选择与基线评估，使缺乏机器学习专业知识的领域专家也能便捷且方法学可靠地在自己数据上微调大语言模型。 |
| [^172] | [AgentOrdeal: A Reproducible Benchmark for Security Evaluation of Autonomous AI Agents](https://arxiv.org/abs/2612.25601) | AgentOrdeal是一个“先规范、后实现”的可复现AI智能体安全评估基准，通过91个固定安全场景、确定性检测器和严格的一致性校准机制，使安全评估结果可比较、可复现且可引用。 |
| [^173] | [Do Loops Count as Reasoning Steps? On the Nature of Recurrence in Pretrained Looped Language Models](https://arxiv.org/abs/2612.25599) | 该研究发现循环语言模型的多次循环并不对应推理步骤——大多数循环只是在细化已有预测而非改变它，推理准确率在默认循环次数附近即已饱和，而后期循环承担的是非循环模型在其早期层所完成的表示构建工作。 |
| [^174] | [When Does Surrounding Traffic Help Vehicle Re-Identification?](https://arxiv.org/abs/2612.25573) | 提出PEAT方法，将摄像头间通行时间和周围邻居车辆作为外观之外的补充线索，并构建保留周围车辆信息的新评估数据集，在全部十二个外观编码器上均提升了车辆重识别性能。 |
| [^175] | [Dual-Null LoRA: Decoupling Fine-Tuning Updates from Safety Alignment](https://arxiv.org/abs/2612.25563) | 该论文提出双零空间LoRA（Dual-Null LoRA），通过将LoRA适配器初始化在模型激活与梯度的近似零空间中，消除训练样本与提示之间的eNTK耦合，从而在LoRA微调过程中保护大语言模型的安全对齐不被破坏。 |
| [^176] | [Do Words Outweigh Visual Evidence? Probing Inside Pathology VLMs](https://arxiv.org/abs/2612.25499) | 该论文提出一个结合成对行为分解、内部词汇读取和视觉干预的三阶段探测框架，揭示了病理学视觉语言模型严重依赖语言先验而非视觉证据，即使图像提供相反信息，模型仍倾向于坚持错误的纯文本判断。 |
| [^177] | [TRACE: A Three-block Reproducible Assessment Protocol for LLM-Conditioned Event Generators](https://arxiv.org/abs/2612.25491) | TRACE协议揭示了LLM从新闻中提取的事件标签可能泄露其本应解释的收益率信息，在去除这种数据泄露后，事件条件化生成器虽能按规范修改模拟路径，但其估计器无法可靠地恢复植入的因果效应符号。 |
| [^178] | [Real-World Deployment and Evaluation of Roadside Infrastructure-Enabled C-V2X Hazard Warning and Speed Advisory System on Rural Roadways: A Case Study](https://arxiv.org/abs/2612.25487) | 本研究在乡村公路上实现并评估了一套基于路侧基础设施的C-V2X危险警告与速度建议系统，利用路面摩擦传感器、能见度传感器和AI摄像头实时检测危险，并通过C-V2X PC5直连通信向联网商用车广播警告，同时验证了该通信链路在乡村环境下的可靠性。 |
| [^179] | [TaskNet: Building Occupational Task Inventories from Worker Interviews at Scale](https://arxiv.org/abs/2612.25483) | 提出了TaskNet混合主动式访谈系统，通过大规模访谈工人来自动构建职业任务清单，对六种职业的132名工人进行访谈，从2,726份报告中生成202条任务陈述并全部获得O*NET中心分析师认可。 |
| [^180] | [Dovetail: Sound Assume-Guarantee Proofs for Out-of-Order Cores](https://arxiv.org/abs/2612.25480) | Dovetail框架利用大语言模型为乱序处理器自动生成组合式假设-保证证明，并通过引入“证明图”数据结构将证明约束在可由小型可信计算基机械化验证的范围内，从而同时解决可靠性问题与自动化可扩展性问题。 |
| [^181] | [Improving Counterfactual Action Faithfulness for Surgical World Models](https://arxiv.org/abs/2612.25474) | 针对开源手术世界模型对停止指令响应不佳的问题，提出的SurgVerse方法通过结合分块相对指令、回放对和真实失败数据，在五个数据集上显著提升了手术视频世界模型的反事实动作忠实度，并经临床医生盲评验证有效。 |
| [^182] | [Can LLMs Plan Without PDDL Post-Training?](https://arxiv.org/abs/2612.25471) | 本文利用开放的训练流水线，直接在未修改的基准上检验大语言模型在经典规划上的提升究竟需要多少PDDL特定的后训练。 |
| [^183] | [When Do Attribution Graphs Recover Model Interactions? A Held-Out Audit for Feature Modules](https://arxiv.org/abs/2612.25463) | 该论文提出一种留出审计框架，通过独立查询检验归因图能否可靠恢复预测器所使用的特征分组，并量化了两个具有相同预测与归因分布的预测器在真实交互率上产生差异的频率。 |
| [^184] | [SkipStop: Self-Distilling Whether and How Long to Think without a Verifier](https://arxiv.org/abs/2612.25461) | SkipStop将思考长度建模为停止时间，利用模型自身的冻结副本作为教师进行自我蒸馏，在无需答案验证器的情况下同时学会是否思考以及思考在何处可以停止。 |
| [^185] | [ATTRACK: Attribution-based Taint Tracking with Provable Bounds for Agent Security](https://arxiv.org/abs/2612.25451) | 该论文提出ATTRACK防御方法，通过引用检查和基于删除重评分的影响测试来追踪不可信内容对语言模型智能体工具调用的影响，以可证明的界限阻止间接提示注入攻击。 |
| [^186] | [Learning Latent Specifications from Structural Peers](https://arxiv.org/abs/2612.25449) | 该论文提出一种神经符号方法，基于“代码库中结构相似的实现共享不变量”这一假设，通过协调多个证据来源来推断未文档化的潜在规约，从而弥补代码库规约缺失、提升软件功能正确性验证的完整性。 |
| [^187] | [Towards Pretraining and Scaling Pure Boolean Language Models](https://arxiv.org/abs/2612.25444) | 该论文提出BoolGPT，一个将所有稠密线性层替换为四输入布尔门、不含任何可训练浮点参数的自回归语言模型，通过近似梯度传播与跨token块的证据累积来直接进行门的连线与真值表更新，实现了纯布尔语言模型的预训练与扩展。 |
| [^188] | [Agent Identity Fabric (AIF): A Distributed Trust Architecture for Agentic AI](https://arxiv.org/abs/2612.25435) | 该论文提出了智能体身份架构（AIF），通过一个执行五项顺序安全检查（mTLS认证、DPoP、实时令牌内省、账本验证和参数级策略执行）的故障关闭网关，解决现有AI智能体授权机制中令牌重放、未授权参数和委托权限撤销延迟等安全缺陷。 |
| [^189] | [CulTURLU: Learning Turkish Culture, Keeping General Skills](https://arxiv.org/abs/2612.25428) | 该研究构建了土耳其文化数据集CulTURLU-Corpus，并在混合多语言数据上训练小型开放模型，通过强化学习、蒸馏和权重合并恢复通用能力，在显著提升土耳其文化知识准确率的同时保持了模型的通用技能。 |
| [^190] | [CLAREX: Collaborative Legal Agent Retrieval via term Expansion and query reformulation over graph-based eXperiential memory](https://arxiv.org/abs/2612.25402) | 该论文提出了CLAREX框架，通过融合法律术语扩展智能体、查询重构智能体以及基于历史法律咨询构建的图结构经验记忆，有效弥合用户非正式表达与正式法律条文语言之间的语义鸿沟，提升波斯语法律条文检索的性能。 |
| [^191] | [Grounding Beats Evolution: An Ablation Study of Literature-Grounded LLM Agents for Alpha Factor Research](https://arxiv.org/abs/2612.25399) | 本文构建了一个将LLM智能体假设锚定于1723篇论文知识图谱的Alpha因子研究系统，通过九种配置的消融实验证明，文献锚定比进化搜索机制对因子发现性能的贡献更为关键。 |
| [^192] | [The Name Is Not the Tool: Measuring Stale Authority in the Model Context Protocol](https://arxiv.org/abs/2612.25397) | 本文首次测量了模型上下文协议中因工具名称不变但功能被扩大而导致的“陈旧授权”问题，发现超过四分之一的工具变更引入了已存储批准无法覆盖的新参数、真实宿主会不加询问地执行这些调用，而现有防御机制普遍存在漏报扩权调用、漏掉描述变更或过度拒绝工具的缺陷。 |
| [^193] | [Predicting Next-Year Wildfire Burn Probability Across Canada from Real-world Observations](https://arxiv.org/abs/2612.25373) | 该研究开发了首个基于真实观测燃烧面积训练的全国尺度、100米分辨率AI模型，利用森林结构、火灾历史、人类影响和季前天气预测加拿大次年野火燃烧概率，并在样本外测试中比传统基于过程的模拟器更好地捕捉实际火灾活动。 |
| [^194] | [Bayesian Agentic Equation Discovery for Marginalizing over Uncertain Subgrid Physics](https://arxiv.org/abs/2612.25370) | 该论文提出一种贝叶斯智能体方程发现框架，利用LLM智能体提出满足物理约束的紧凑解析方程，并用分层经验贝叶斯模型区分共享系数与模拟器依赖系数，从而对不确定的亚网格物理进行边缘化并量化模拟器间差异带来的不确定性。 |
| [^195] | [Toposes as Bridges for Verifying Semantic Interoperability Across Lifecycle Bill-of-Materials Views](https://arxiv.org/abs/2612.25357) | 本文提出一种基于“拓扑斯作为桥梁”纲领的符号AI方法，将数据模式编码为几何理论、对应关系编码为桥梁态射，并借助SMT求解来形式化验证产品生命周期管理中异构物料清单视图间的语义对应是否保持含义，且在失败时能够定位语义阻碍。 |
| [^196] | [Frames: The Prompt Cache as a Third Category of Agent Context, Beside Memory and Skills](https://arxiv.org/abs/2612.25352) | 本文提出将Frames——命名的、版本化的、字节稳定的提示前缀及共享与生命周期策略——作为继记忆和技能之后的第三类智能体上下文，以治理此前被忽视的提示缓存成本，实证数据显示缓存写入仅占提示词元的9.3%却占输入支出的54-68%。 |
| [^197] | [Beyond-the-Window: Learning State Memory for Long-Horizo Streaming and Interactive Video Generation](https://arxiv.org/abs/2612.25314) | 提出BeST方法，用紧凑循环记忆保留注意力窗口之外的历史信息，并结合分布匹配蒸馏与混合长时程训练，实现长时程流式与交互式视频生成中的持续视觉一致性。 |
| [^198] | [RoVeRSI: Rolling-Verified Recursive Self-Improvement from Noisy Feedback in Batched Data Streams](https://arxiv.org/abs/2612.25282) | 本文提出RoVeRSI方法，通过滚动验证机制，使AI智能体能够在批量数据流中利用日常交互产生的噪声反馈实现持续的递归自我改进，而无需昂贵的人工审查。 |
| [^199] | [Zero Entropy Speculative Decoding](https://arxiv.org/abs/2612.25280) | 提出零熵投机解码，通过固定随机采样比特使目标模型生成过程确定化并以此构建草稿树，其精确解码算法ZE在Muse Glimmer 30B上实现了比DFlash-2高1.15倍的解码吞吐量。 |
| [^200] | [Think harder, not hotter? Temperature and reasoning effort in LLM unit test generation](https://arxiv.org/abs/2612.25263) | 该论文通过对107个真实bug生成41,730个测试的大规模实验发现，在LLM单元测试生成中温度参数影响甚微，而提高推理努力级别的收益更为显著——最高推理级别可将历史bug检测能力提升1.8至4.2倍，并在多数模型上同时改善全部六项测试质量指标。 |
| [^201] | [TRIDENT: Post-Selection Evidence Accountability for Token-Efficient RAG](https://arxiv.org/abs/2612.25259) | TRIDENT通过在Bonferroni误差控制下发出可弃权的结构化支持证书，并将同一冻结分面表复用为令牌高效的多跳问答选择器，解决了RAG中因检索筛选偏差导致引用验证失真的选择后推断问题。 |
| [^202] | [AI-Powered Prevention and Early Intervention for Stress, Depression, and Anxiety: A Randomized Clinical Trial](https://arxiv.org/abs/2612.25254) | 该研究通过首个随机临床试验证明，专门构建的安全优先生成式AI应用"Flourish"能有效改善大学生的压力、抑郁和焦虑症状，对症状较重者的改善效果尤为显著。 |
| [^203] | [We Told It Not to Trust Itself, and It Did Anyway: Models Follow What Is Served Over What Is Written](https://arxiv.org/abs/2612.25252) | 研究发现，即便存在书面规则要求模型优先采信用户记录，模型仍倾向于遵循实际呈现给它的最新冲突记录；只有把冲突记录的日期标注为最旧，才能真正在所有模型上提升对用户指令的遵循准确率。 |
| [^204] | [Preserving Scientific Validity and Peer Review in the Earth and Space Sciences in the Era of AI](https://arxiv.org/abs/2612.25251) | 该论文指出AI生成内容正冲击地球与空间科学的同行评议体系，主张放弃清除AI的徒劳尝试，转而构建一个能与AI密集型研究时代同步扩展的弹性科学验证系统。 |
| [^205] | [Bias-Aware Joint Optimization of Task Processing and Synchronization in Task-Driven Cognitive Digital Twins](https://arxiv.org/abs/2612.25250) | 本文提出了任务驱动认知数字孪生中任务处理与PT-DT同步的偏差感知联合优化框架，首次刻画了任务处理可靠性、PT-DT偏差演化与同步决策之间的相互耦合关系。 |
| [^206] | [Template-Guided General-Purpose Agent for Closed-Loop TCAD Device Optimization](https://arxiv.org/abs/2612.25247) | 该论文提出了一种模板引导的通用编码智能体范式，无需领域特定微调，即可自主完成TCAD器件闭环优化中的代码编辑、仿真执行和错误恢复等任务。 |
| [^207] | [Wikis That Disagree: Pluralism as a Representation Primitive for Deliberative Knowledge Systems](https://arxiv.org/abs/2612.25242) | 论文提出 Mushawara 系统，主张将多元主义作为共享知识库中每条记录的模式级表示原语而非路由逻辑，从而在利益相关者结论分歧的多元领域中忠实保留各立场的归因信息。 |
| [^208] | [From AI Reviewers to Evidence Assistants: Quantifying the Human-AI Responsibility Boundary in Peer Review](https://arxiv.org/abs/2612.25241) | 该研究量化了同行评审中人机责任边界，提出AI应负责准备批评意见和组织证据，而评分、独立评审小组判断和最终责任应由人类主导，并据此开发了Review Copilot工作流程。 |
| [^209] | [Web Automatic Investigator (WAI): an Agentic Framework for Regulatory Multimodal Analysis of Web Contents](https://arxiv.org/abs/2612.25240) | 该论文提出了意大利中央银行开发的智能体AI框架WAI，能够自主浏览机构网站并提取分析多模态信息，从而自动化原本依赖人工完成的网站监管合规性与可用性检查。 |
| [^210] | [Design of Hybrid Wind Turbine with Embedded Mechanical Storage providing Dispatch Capability](https://arxiv.org/abs/2612.25236) | 该论文提出了一种嵌入机械储能的混合风力涡轮机新设计，可捕获高风速时浪费的动能并在低风速时释放，从而提高能源产量约20%、增加收入25%-100%并减少63%的所需储能容量。 |
| [^211] | [Generative pretraining and measurement calibration for recovery of electroencephalographic contrasts](https://arxiv.org/abs/2612.25230) | 该论文提出观测锚定重建方法，利用生成式预训练的EEG编码-解码器从可见测量预测波形校正以补全缺失样本，并用完整试次的预测误差校准实验条件对比及其不确定性，在情绪图片与人脸情绪数据评估中使所有参与者的对比误差均降低。 |
| [^212] | [Wenbo: Scaling Agent Reasoning via Dynamic DAG Scheduling](https://arxiv.org/abs/2612.25224) | Wenbo通过将智能体推理图转化为可执行DAG并利用Director-Scheduler-Workers架构在共享GPU/CPU上动态调度计算节点，解决了大规模LLM智能体服务中的资源碎片化问题，在真实工作负载上实现了比Flash-Searcher高2-4倍的吞吐量。 |
| [^213] | [Zero: Programming Long-Horizon Mathematical Research Across Agents and Tools](https://arxiv.org/abs/2612.25223) | ZERO 提出了一个将长期数学研究表示为可执行工作流的新框架，由元智能体构建修订、在多智能体与数学工具间执行，成功证明了开放离散装箱实例的最优性并推进了几乎着色等问题的最先进水平。 |
| [^214] | [AIDE: End-to-end agentic AI for inverse structural design of stretchable electronics](https://arxiv.org/abs/2612.25217) | AIDE是一个由大语言模型和视觉-语言模型驱动的自主多智能体框架，通过端到端的“推理-仿真-优化”循环实现可拉伸电子器件的逆向结构设计，将蛇形互连的实测可拉伸性提升至用户初始设计的八倍（121.6%），并能以极少仿真次数高效找到力学-电学性能的帕累托最优方案。 |
| [^215] | [fMRI Emotion Recognition](https://arxiv.org/abs/2612.25214) | 该论文提出了一个解码-编码一体化框架，利用四种机器学习分类器从fMRI数据中解码情绪，并采用基于CLIP视觉特征的体素级编码模型进行独立验证，从而实现了可靠的体素级情绪预测。 |
| [^216] | [AscendArena: Can Coding Agents Optimize Production-Grade NPU Kernels?](https://arxiv.org/abs/2612.25206) | 该论文提出AscendArena基准，利用101个来自官方CANN库的生产级NPU算子评估编码智能体的内核优化能力，发现不同模型与测试框架配置下稳健成功的算子仅为12到50个，表明现有智能体在生产级NPU内核优化方面仍有很大提升空间。 |
| [^217] | [AI in IR: Replicating International Relations Experiments on Large Language Models](https://arxiv.org/abs/2612.25204) | 该研究将TRIP调查问题与七个经典国际关系实验应用于十家开发商的十个大语言模型，发现模型总体倾向现状派与制度主义立场，并在多数实验中与人类受访者的选择方向一致，但仅少数模型表现出观众成本效应。 |
| [^218] | [How Fine-Grained Audience Profiling Shapes LLM Audience Simulation: A Study of Chinese Cultural Short Videos](https://arxiv.org/abs/2612.25202) | 本研究基于人类受众真实评价，通过多条件对比实验证明，细粒度受众画像能显著降低大语言模型在模拟中国文化短视频受众评价时的预测误差，使模型评估更贴近真实人类评分。 |
| [^219] | [Large Language Models on Social Robots: The Cost of Remote Placement and a Pre-Build Decision Procedure](https://arxiv.org/abs/2612.25201) | 本综述发现社交机器人远程部署大语言模型使响应延迟成为主要交互失败原因、情感与关系性主张证据不足，并提出一套构建前决策流程（Pre-Build Decision Procedure），帮助开发者在设计阶段就权衡本地与远程部署的取舍。 |
| [^220] | [Towards Model-Ready AI for Apple Shelf-Life Estimation: A Fruit-Proximal Sensing Framework](https://arxiv.org/abs/2612.25199) | 本文提出了一种3D打印的智能苹果装置与果实近端感知框架，通过集成环境与惯性传感器实现数据采集，并建立六点模型就绪度评估体系，为AI苹果货架期预测提供模型就绪的数据基础。 |
| [^221] | [A Self-Improving Rubric-Generation Agent for Machine Learning Paper Reproduction](https://arxiv.org/abs/2612.25198) | 该论文提出了一种无需人工设计提示词、能够从经验中自我改进的评分标准生成智能体，通过在固定模型权重下由编辑器迭代修订共享生成策略，并经综合目标的验证门控筛选，自动化生成用于评估机器学习论文复现的层次化评分标准。 |
| [^222] | [SIRCL: Systematic Prompt Design for Single-Inference Root Cause Localization in Microservices](https://arxiv.org/abs/2612.25183) | SIRCL提出了一个系统性提示词设计框架，通过将异构遥测数据编译进单个提示词并仅调用一次冻结的大语言模型，即可实现准确、快速且低成本的微服务根因定位，摆脱了对多轮智能体工作流或模型微调的依赖。 |
| [^223] | [FirmSafeEval: A Framework for Inconsistency Reporting in Multilingual Safety Evaluations](https://arxiv.org/abs/2612.25178) | 本文提出FirmSafeEval框架，首次将跨语言安全不一致性的测量目标形式化，统一了多语言安全评估中分散的研究标准，系统刻画了行为不一致性的来源与度量属性。 |
| [^224] | [Does Performance on Educational Tasks Depend on LLMs' Math Ability?](https://arxiv.org/abs/2612.25177) | 论文提出GradeDescent方法，通过逐级移除预训练模型的数学能力发现：面向学生的教育任务表现与模型数学能力的相关性主要在数据稀缺时显著，充分微调后各模型表现趋同，表明教育任务所需的技能与数学解题能力不同。 |
| [^225] | [Architect of Silence: Persona-prompted Large Language Models Make Minority Population and Social Suffering Invisible](https://arxiv.org/abs/2612.25166) | 研究发现，人设提示的大语言模型在模拟人口时无法充分代表少数群体身份及其社会苦难，使这些群体在社会科学模拟中“隐形”。 |
| [^226] | [Calibrating Agentic LLMs for Clinical Prediction](https://arxiv.org/abs/2612.25160) | 提出C²Align框架，通过条件性理论分析并协同对齐任务同质LLM智能体集成与工具增强智能体两个互补分支，在保持甚至提升判别性能的同时，显著优化智能体大语言模型在临床预测中的校准性能。 |
| [^227] | [RSIGraph: A Recursively Self-Improving Planner for Scalable Graph Reasoning](https://arxiv.org/abs/2612.25152) | 该论文提出RSIGraph，一个通过执行反馈递归自我改进图划分技能的规划器，使多智能体分治策略能够适应不同图拓扑和查询，从而实现可扩展的图推理。 |
| [^228] | [Memory-Enabled AI Agents Achieve Continual Improvement in Biomedical Science](https://arxiv.org/abs/2612.24873) | 该论文提出了DiME（蒸馏记忆进化）智能体这一新型自我改进AI智能体，通过配备随经验不断进化和蒸馏的外部记忆，使智能体能够在反馈缺失、嘈杂或延迟的生物医学科学中从自身经验中持续积累能力并实现不断改进。 |
| [^229] | [Akvan: An AI Worm with no Off Switch --- and No Clear Way to Find One](https://arxiv.org/abs/2612.24445) | 论文提出了基于LLM的蠕虫Akvan，它通过分布式部署于低成本物联网设备、具备容错性和自我改进能力，消除了终止开关、集中式推理等传统安全依赖，证明这些结构性安全假设不应被信赖。 |
| [^230] | [A mathematical framework to evaluate Artificial Intelligence in science](https://arxiv.org/abs/2612.23914) | 本文提出了一个数学框架，通过科学依据的输入变换来评估AI预测模型是否与底层现象的科学性质一致，从而超越单纯依赖预测准确性的传统评估标准。 |
| [^231] | [Hinge: Learning Efficient Long-Horizon Software Agents from Compaction Boundaries](https://arxiv.org/abs/2612.23859) | 提出 Hinge 方法，将上下文压缩边界作为自然比较点，通过从共享的压缩前历史采样替代性续传来分离历史信用与后续决策信用，从而训练出在多个软件工程基准上表现更优且更高效的长时程智能体。 |
| [^232] | [Lumo-2-PT: Post-Training Lumo-2 for Fine-Grained Language Control](https://arxiv.org/abs/2612.23741) | 该论文提出了 Lumo-2-PT，一种通过将动词短语作为动作类型标签并结合多臂老虎机采样策略进行后训练的视觉-语言-动作策略，能够一次一个动作地遵循细粒度自然语言操作指令，同时缓解灾难性遗忘问题。 |
| [^233] | [Saturn: the frontier time-series foundation model for physical systems](https://arxiv.org/abs/2612.23735) | 该论文推出了面向物理系统的CAFE基准，首次在46个公开数据集上统一评估时间序列基础模型的冻结表示对运行工况识别、漂移检测与事件预测三类问题的编码能力，并发布了前沿物理系统时间序列基础模型Saturn。 |
| [^234] | [Multimodal Authority Routing for Inference-Time Jailbreak Defense](https://arxiv.org/abs/2612.23209) | 该论文的核心贡献是提出“权威路由”机制，在推理时判断多模态视觉内容应被当作证据解读还是作为指令执行，从而阻断图像携带的不安全指令引发的权威转移，实现对多模态越狱攻击的防御。 |
| [^235] | [B-PAC: Training Ten Million Logic Gates Without Real Numbers](https://arxiv.org/abs/2612.23184) | B-PAC提出了一种无需浮点权重的纯离散{0,1}训练方法，通过布尔传播、候选编辑评分与整合机制，首次将可训练的逻辑门网络规模扩展到一千万门级别。 |
| [^236] | [Chain-of-Thought Reliance does not Guarantee Monitorability](https://arxiv.org/abs/2612.22997) | 本文首次系统实证研究发现，提高任务难度和思维链依赖性并不能保证模型的可监控性，在某些情况下甚至会使其降低多达30个百分点。 |
| [^237] | [Beyond Getting It Done: Decoupling What Agents Achieve from How They See and Act](https://arxiv.org/abs/2612.22981) | ScreenPlay基准通过在截图GUI界面与文本符号界面上运行相同的游戏任务，证明智能体的任务求解能力与界面交互能力可以解耦——更换界面会改变模型表现的排名。 |
| [^238] | [Where Does Forgetting Live in Actor-Critic? Component-Wise Diagnosis and Targeted Protection in Continual Reinforcement Learning](https://arxiv.org/abs/2612.22921) | 该论文通过组件级诊断发现持续强化学习中actor-critic智能体的遗忘并非均匀分布（价值网络值误差最先上升、策略分歧随后出现、共享表示仍保留旧任务信息），并提出COMPASS方法实现组件级的针对性保护。 |
| [^239] | [CMO-Bench: Measuring Marketing Judgment of AI Agents Across the Digital Campaign Lifecycle](https://arxiv.org/abs/2612.22656) | CMO-Bench是一个由资深营销从业者开发、基于IAB认证的基准测试，通过覆盖数字营销活动全生命周期的160个任务和3,352个证据锚定的二元比较，评估AI智能体在预算、渠道和合规等多重耦合约束下的真实营销决策判断力。 |
| [^240] | [Evaluation of Multilingual Competence in Multi-Turn Instruction Following for Low-Resource Languages](https://arxiv.org/abs/2612.22364) | 该研究构建了斯瓦希里语、卢干达语和基尼亚卢旺达语的多轮指令遵循基准测试，揭示了开源大模型在非洲低资源语言上存在显著的性能差距，且单纯扩大模型规模对提升低资源语言表现的效果非常有限。 |
| [^241] | [Encode to Decode: Scalable Knowledge Graph Foundation Models from Embedding Models](https://arxiv.org/abs/2612.22051) | 本文提出首个面向超关系知识图谱的生成式表示学习方法MUZE，通过掩码离散扩散技术引入“事实生成”新任务，能够从任意掩码的查询中补全或从零生成完整事实。 |
| [^242] | [AstraForge: Continual Learning Capability Evolution by Efficient Weight Space Programming](https://arxiv.org/abs/2612.21586) | 提出无梯度框架AstraForge，通过规范驱动的权重构建与行为引导的迭代权重修复，使LLM能够从经验中持续改进跨任务共享的神经控制策略，且不会损害其他任务性能。 |
| [^243] | [Preprint Open AIRun: A Production Framework for Failure-Driven MCP Tool Evolution](https://arxiv.org/abs/2612.21382) | AIRun 是一个服务 eBay 消息基础设施的生产级 MCP 服务器，基于六个月运营经验提炼出“插桩—观察—诊断—修复—验证”的可复用故障驱动工程闭环，以针对 LLM 智能体调用工具时的特有失败模式持续演进 MCP 工具设计。 |
| [^244] | [Sequential Reasoning in Ophthalmology using Large Language Models](https://arxiv.org/abs/2612.21321) | 该研究将眼科诊断从静态病例测试推进到序贯就诊场景，发现领域适配、角色结构化的MAI-DxO编排式推理可将大语言模型准确率从90.3%提升至93.2%，且提升主要由开放权重模型驱动，但会略微增加诊断前支出。 |
| [^245] | [Beyond the Verdict: Strengthening LLM Code Judges with Specification-Driven Evidence](https://arxiv.org/abs/2612.21269) | 提出了一种无需训练的TopDown方法（TDM），通过让规范预测智能体与代码追踪智能体在不接触对方答案的条件下进行双向反馈和可靠性加权的差异分析，利用规范驱动的证据增强LLM代码评审者识别细微功能缺陷的能力。 |
| [^246] | [Keep Feeding: Accelerating AI Agents via Rolling-Horizon Action Speculation](https://arxiv.org/abs/2612.20946) | 本文提出RH-Spec调度器，通过时间滚动窗口与空间分支列表救援取代孤立的推测轮次，增强起草与验证的重叠，充分挖掘跨轮并行性，从而加速基于LLM的智能体的任务执行。 |
| [^247] | [Beyond the Reward Curve: Profiling and Predicting the Systems Cost of RL Post-Training](https://arxiv.org/abs/2612.19411) | 该论文通过对243次Qwen3运行的系统实验，剖析并预测了RL后训练的系统成本，发现算法选择是成本的主导因素，且请求空闲率更低并不意味着训练更快。 |
| [^248] | [Proof-Carrying Claims: Claim-Level Verification for LLM Data Statements](https://arxiv.org/abs/2612.18116) | 该论文提出携带证明的声明（PCC）方法，通过让模型生成声明框架、由确定性渲染器写出事实词语并执行五项机械检查，将验证保证从单个数字扩展到整句声明，无需模型调用即可验证语言模型数据陈述中的事实词与连接词逻辑。 |
| [^249] | [The Agreement Trap in Human-AI Decision-Making](https://arxiv.org/abs/2612.17588) | 该论文揭示了两阶段人机选拔流程中的“一致性陷阱”：即使算法筛选器与人类专家各自都能准确预测候选人质量，二者之间的过度一致仍会使整体选拔质量劣于随机初筛，并通过解析模型刻画了区分利弊的临界一致性阈值。 |
| [^250] | [Adaptive Fusion of Fuzzy and Crisp Regimes for Renewable-Energy Forecasting: A Neutrosophic Random Forest Framework](https://arxiv.org/abs/2612.16700) | 该论文提出双聚类中性随机森林框架，通过自适应融合模糊C均值隶属度与K均值邻近度两种互补运行模式表示，并借助中性逻辑的真-不确定-假描述符进行置信度调控，实现了太阳能与风电的直接多时段功率预测。 |
| [^251] | [LEO-Gaussian: Structure-First Lagrangian-Eulerian Radiative Gaussian Splatting for Continuous-Time Tomographic Reconstruction](https://arxiv.org/abs/2612.16541) | 提出LEO-Gaussian，一种结构优先的拉格朗日-欧拉辐射高斯泼溅模型，通过通道语义分配机制——将中心校正加权至低秩锚点支架并保留稠密欧拉场的互补更新——来解决稀疏投影动态断层重建的病态问题。 |
| [^252] | [cognition: Neurosymbolic Foundation for Trustworthy Autonomous Agents](https://arxiv.org/abs/2612.15388) | 该论文提出了开源Python框架cognition，提供一种整合式神经符号智能体架构，让LLM负责自然语言的理解与生成、符号组件负责确定性的决策与推理，从而在单一智能体内结合多种神经符号推理模式，构建可信赖的自主智能体。 |
| [^253] | [FR-FP4: Designing a Fault-Resilient FP4 Quantization for LLMs](https://arxiv.org/abs/2612.15379) | 本文通过系统的位翻转故障注入实验揭示了不同FP4量化方案的故障敏感性，并提出FR-FP4——一种无需引入ECC等高开销机制即可在模型精度、数值保真度与容错能力之间取得平衡的容错FP4量化格式。 |
| [^254] | [A Deconfounded Memory Mechanism for Machine Learning Engineer Agent Systems](https://arxiv.org/abs/2612.14007) | 提出DEC-MEM——一种有原则依据的去混淆记忆机制，当研发回合出现负面结果时通过反事实探查识别“假阴性假设”，避免ML工程师智能体因混淆因素错误淘汰有效研究假设。 |
| [^255] | [Compressing Lean Proofs into Faithful and Concise Human Mathematical Language: A Case Study on the Riemann Hypothesis](https://arxiv.org/abs/2612.13303) | 该论文将机器验证的超长Lean证明（如黎曼猜想约7.1万行的证明）的压缩解释建模为率失真问题，明确了面向特定读者的四个关键选择，并将证明分解为113个定理的摘要单元，使数学家既能把握证明的核心思想又能追溯任意细节。 |
| [^256] | [Motion Atlas: Zero-Shot Humanoid Control via Execution-Aware Graph Search](https://arxiv.org/abs/2612.12968) | 该论文提出 Motion Atlas，通过将可提示控制器与执行感知的图搜索相结合，在单 GPU 端到端训练下实现零样本人形机器人控制，其性能超越 BFM-Zero 和四专家蒸馏的 Metatron，并将运动回报提升 4.1 倍、过渡失败率降低 4.7 倍。 |
| [^257] | [SRGuard: Step-by-Step Reasoning Guard Against Indirect Prompt Injection in LLM Agents](https://arxiv.org/abs/2612.12436) | SRGuard通过服务器预置安全规则约束推理空间并利用固定溯源问题引导分步推理，借助LoRA微调的Qwen3-8B审计器对工具调用进行四级判定，在保持高任务完成度的同时将LLM智能体面临的间接提示注入攻击成功率降至3.5%以下。 |
| [^258] | [Post-training LLMs could have parameter updates with power-law decayed spectra under Hadamard division](https://arxiv.org/abs/2612.11315) | 研究发现后训练LLM的参数更新是高秩的，但其与预训练参数逐元素幂的Hadamard除法呈现幂律衰减谱（衰减指数大于3），据此提出了HaFT方法。 |
| [^259] | [RSI4S-Bench: Benchmarking Recursive Self-Improvement for Science](https://arxiv.org/abs/2612.10785) | 该论文提出了RSI4S-Bench，首个在五个科学领域的48个研究项目中系统评估AI递归自我改进能力的基准测试，涵盖改进研究程序、Meta Agent自我修改以及进化智能体跨任务迁移三个层级。 |
| [^260] | [Can't Be Done or Can't Do? Attributing Abstention in Decentralized Heterogeneous Multi-Agent Systems](https://arxiv.org/abs/2612.10746) | 该论文提出WHOA方法，通过在少量标注任务上用潜在类模型刻画各智能体的弃权行为，利用“谁弃权了”这一信息推断任务是否真正不可解答，从而在去中心化异构多智能体系统中准确区分“任务做不了”与“智能体做不了”，并具有理论保证。 |
| [^261] | [VeilGRPO: Observation-Masked GRPO for Robust Multi-Turn LLM Agents](https://arxiv.org/abs/2612.05497) | VeilGRPO通过在更新阶段随机掩码输入工具观测并排除紧随响应的损失、无需额外环境交互，显著提升了多轮LLM智能体在历史信息缺失情况下的鲁棒性。 |
| [^262] | [Model-Dependent Input Perturbation for Softmax Regression: Per-Query Differential Privacy and Random In-Context Learning](https://arxiv.org/abs/2612.05277) | 提出模型依赖输入扰动（MDIP）方法，证明其与输出扰动等价，实现逐查询差分隐私并将确定性上下文学习扩展为随机上下文学习。 |
| [^263] | [Don't Over-Engineer It: AI Coding Agents Write Too Much Code, and a Short Prompt Reduces It](https://arxiv.org/abs/2612.04613) | 该论文首次将AI编程代理的“过度工程化”现象形式化，提出过度工程化评分（OES）指标体系，发现这一现象在SWE-bench Verified上普遍存在且与更低的问题解决率相关，并证明仅需一段简短的系统提示词约束即可有效减少代理生成的不必要代码。 |
| [^264] | [DoctorGym: Beyond Complete-Chart Shortcuts---Benchmarking Clinical Agents from Autonomous Diagnostic Inquiry to Verified Order Execution](https://arxiv.org/abs/2612.03266) | DoctorGym是一个可执行的临床基准与强化学习环境，它摒弃了“提供完整病历”的捷径，要求临床智能体自主决策开具哪些检查以获取证据，并通过四个状态验证阶段（从自主诊断询证到可验证的医嘱执行）全面审计智能体的真实行为。 |
| [^265] | [Controlled Attribution for Selective Visual Reinspection in Multimodal LLMs](https://arxiv.org/abs/2612.02370) | 提出了一种受控归因框架，通过匹配对照实验（重复原图、中心裁剪、随机裁剪）证明多模态大语言模型中选择性局部视觉复检的准确率提升确实源于对局部细节的针对性检查，而非通用二次处理效应，并利用置信度路由将复检集中在最有益的样本上。 |
| [^266] | [HomePeace: A Family-Conflict AI Helper Built on a 4B Model Trained with RL](https://arxiv.org/abs/2612.02335) | 该论文提出HomePeace系统，通过监督微调（SFT）与群体相对策略优化（GRPO），在一台笔记本电脑上将40亿参数的Qwen3-4B开源模型训练为基于非暴力沟通理念的家庭冲突AI助手，能够识别用户的深层情感需求并给出具体解决方案。 |
| [^267] | [SAVE-CoT: Stepwise Actionable Verification for Evidence-Grounded Chain-of-Thought](https://arxiv.org/abs/2612.01797) | SAVE-CoT是一个无需训练的视觉锚定思维链框架，通过将每个推理步骤视为待验证的声明并进行迭代式证据充分性评估，解决了证据不足与步骤幻觉两大挑战，从而提升视觉问答的可靠性。 |
| [^268] | [Superposition and Adversarial Robustness Under Controlled Scale](https://arxiv.org/abs/2612.00222) | 通过控制激活值尺度并采用预注册决策规则，本研究证明对抗训练导致“叠加”度量下降是尺度假象，而有效特征计数在缩放后依然上升，说明尺度因素混淆了以往关于对抗训练与模型可解释性关系的结论。 |
| [^269] | [Semantic Apertures: Recognizing Structure Under Competing Visual Content](https://arxiv.org/abs/2611.39184) | 该论文提出了“语义光圈”基准数据集，用于评估当目标物体的轮廓孔径透过浓雾暴露无关场景内容时的结构识别能力，发现现有视觉模型在此类竞争性视觉内容下准确率大幅崩溃，而人类识别准确率仍可达69.83%。 |
| [^270] | [AAAWorld: How Far Are We From Generating AAA Games With a Single Prompt?](https://arxiv.org/abs/2611.38800) | 本文提出了AAAWorld——一个基于人类评估、包含1,001款游戏并覆盖15个主类型和42个次类型的游戏生成基准，通过“先玩后评”协议测量参考达成度（RA），并引入高效淘汰评估（EEE）机制，系统评估大语言模型从单个提示词生成3A级游戏的真实能力。 |
| [^271] | [MACE: Memory-Augmented Crop-Disease Evaluation of Frozen Vision-Language Models](https://arxiv.org/abs/2611.28573) | MACE提出了一种无需训练的记忆增强方法，通过检索与病害标签配对的症状文本描述来补充冻结视觉语言模型的知识库，且诊断过程中仅查询图像进入模型，在十种作物上将病害诊断准确率从42.8%提升至62.2%。 |
| [^272] | [GRACE: Controlled Evidence Interventions for Diagnosing and Improving Knowledge Integration in GraphRAG](https://arxiv.org/abs/2611.27350) | 该论文提出GRACE基准，通过对证据子图施加切断支持路径、添加干扰项、附加高度数枢纽和反事实答案替换四种受控干预，来诊断GraphRAG知识整合失败的根源，并提出QCFSE-SA方法在不同证据状态下改进模型表现。 |
| [^273] | [Joint Language Modeling for In-the-Wild Speech-Scene Generation with Distinct Token Representations](https://arxiv.org/abs/2611.25503) | 提出一种基于大语言模型的框架，利用声源感知的神经音频编解码器从真实场景混合音频中提取差异化对齐的语音与环境Token，并以交错方式联合生成两者，解决了语音与环境声建模混淆及依赖模拟混合数据的问题。 |
| [^274] | [CANDID: Candidate-Driven Intervention for Disciplined Execution in Local Computer-Use Agents](https://arxiv.org/abs/2611.24977) | CANDID是一个执行控制框架，通过循环恢复机制和全体一致的DONE门控策略，在易失败的关键节点对本地计算机使用代理实施规范化的执行级干预，显著提升了资源受限环境下的任务成功率。 |
| [^275] | [Multi-Agent Memory Inconsistency: Where Factual Conflicts Disappear in LLM Agents](https://arxiv.org/abs/2611.22245) | 该论文提出了一个基准测试与证据流分析器来研究多智能体LLM系统中的记忆不一致问题，发现委托虽然提高了冲突事实的检索率（50.2%→68.7%），却反而降低了冲突检测率（16.2%→13.2%），且当冲突信息分散在不同工作智能体的独立上下文中时检测效果最差。 |
| [^276] | [More Genes, Faster Inference: Efficient Large-Panel Spatial Transcriptomics Prediction from Histology](https://arxiv.org/abs/2611.17899) | 本文提出GeneFlow框架，将流匹配生成建模与结构化多模态融合相结合，直接从组织学图像预测空间基因表达，突破了以往方法局限于固定小基因面板、架构复杂的瓶颈，实现了高效的大规模基因面板空间转录组预测。 |
| [^277] | [CARE-Drive: Coupled Alternating Refinement for Ego-trajectories](https://arxiv.org/abs/2611.15360) | CARE-Drive将轨迹精化分解为路径点残差修正与以位置为条件的航向生成的耦合交替精化框架，实现了位置和航向的专门化建模，从而提升了端到端自动驾驶VLA模型的轨迹预测质量。 |
| [^278] | [Intra-Architecture Source Attribution for Stable Diffusion: A New Task with Benchmark Dataset and Baseline](https://arxiv.org/abs/2611.06000) | 本文提出了新任务IntrAA-SD，旨在区分共享相同架构但经过不同微调的Stable Diffusion模型，并提供了首个包含14万张图像的基准数据集及基线方法。 |
| [^279] | [MarkovSim: an LLM Agent Harness with Bounded Context for Long-Horizon Computational Simulation](https://arxiv.org/abs/2610.35349) | MarkovSim是一种面向长时程计算仿真的LLM智能体框架，其核心创新在于将上下文管理内置于工作流中——通过预定义模式的记忆系统存储工作流记录，并在有限状态机状态转换的边界处构建紧凑的进度表示作为智能体上下文，在有限元分析的六个基准问题上18次运行通过了16次。 |
| [^280] | [Transparent Context Compaction Improves Commitment Adherence and Reduces Confident Errors in Coding Agents](https://arxiv.org/abs/2610.20116) | 该论文提出了透明上下文压缩方法 transparent-compact，通过逐字保留对话文本、明确标记信息丢失位置并提供恢复工具，使编码代理的上下文压缩过程透明化，从而提升对承诺的遵循度并减少自信错误。 |
| [^281] | [Stream-Based Active Learning with Cooperative Neural Networks for Data-Efficient Partial Inverse Design: An Automotive Glass Run Channel Case Study](https://arxiv.org/abs/2610.09848) | 该研究提出CoNN-AL框架，将基于数据流的主动学习与协同神经网络-去噪自编码器相结合，利用蒙特卡洛dropout估计预测不确定性并实时筛选最有价值的仿真样本进行标注，在汽车玻璃导槽的部分逆向设计中以远小于90多万总样本的标注量实现了数据高效的逆向设计。 |
| [^282] | [EMHO: EMbodied Agent Harness Optimization via Experience Traces](https://arxiv.org/abs/2610.08432) | 提出自演化框架EMHO，让具身智能体在模型冻结的前提下，通过分析经验轨迹和框架历史直接自我优化外部框架，并以EMHO-Merge解决单一共享框架跨多个子任务优化的权衡问题。 |
| [^283] | [Scalable, Transferable Meta-network for Data Selection Requires a Different Loss (and Why the Obvious Choice is Problematic)](https://arxiv.org/abs/2610.02092) | 该论文提出TESS框架，通过引入逐点价值匹配（PVM）这一新损失目标，解决了将选择网络直接嵌入现有元学习数据选择目标时出现的权重抑制、优化不稳定和泛化差的问题，实现了可扩展且可跨数据集强迁移的数据选择。 |
| [^284] | [Q-Learning for Reachability in MEC-Free MDPs](https://arxiv.org/abs/2610.01781) | 提出首个面向无MEC（最大终端成分）MDP可达性问题的无模型Q学习算法Quasar，无需估计转移概率即可渐近收敛到最优策略，并将内存占用从O(|S|²|A|)降至O(|S||A|)。 |
| [^285] | [Interpretable but Fragile? Robustness of Concept Bottlenecks under Geometric-Semantic Perturbations](https://arxiv.org/abs/2609.38625) | 该论文提出了一个基于生成器的统一评估框架，首次将潜空间中的连续几何扰动与概念空间中的离散语义干预区分开来，从经验性与可认证两个层面系统比较概念瓶颈模型与标准分类器的鲁棒性，从而调和了此前相互矛盾的研究结论。 |
| [^286] | [MatToolBench: Benchmarking Multimodal Agents in Real-World Materials Science Workflows](https://arxiv.org/abs/2609.37053) | MatToolBench是首个在真实环境中评估多模态GUI智能体操作专业材料科学软件能力的基准，包含204个跨10种工具的任务，涵盖GUI操作、OriginPro脚本和代码查询三种模态，并通过专家设计的细粒度评分标准实现可解释的部分得分评估。 |
| [^287] | [Is your uncertainty map wrong, or is its target? Exact diagnostics for the Tweedie diagonal, and a gradient-free alternative](https://arxiv.org/abs/2609.33786) | 该论文首次精确计算了Tweedie后验协方差的对角线，发现其在部分真实图像条件下与均值预测误差呈负相关（瓶颈在于目标本身而非估计器），并提出无梯度的T-PT残差探针作为替代方案。 |
| [^288] | [From Interests to Semantic IDs: Retrieval-Grounded Credit Assignment for Generative Recommendation](https://arxiv.org/abs/2609.29983) | 提出基于检索的查询归因方法，为每条推理轨迹分配可追溯的兴趣级信用，从而解决生成式推荐训练中稀疏精确匹配SID奖励导致的信用分配缺口问题。 |
| [^289] | [Learning Better Reasoning for Generative Recommendation with Semantic IDs](https://arxiv.org/abs/2609.29973) | 提出Evo-Rec三阶段框架，使生成式推荐系统能够筛选有效的推理轨迹并从自身生成中逐步学习更优的推理，从而避免低质量推理误导物品生成并提升推荐性能。 |
| [^290] | [AI in Science: Early Insights](https://arxiv.org/abs/2609.28504) | 该论文通过分析1500万次Gemini交互、2600多个专业AI模型和600多名科学家的调查数据，首次提供了科学家使用AI的大规模实证证据，发现AI在科学界已被广泛采用，且LLM与专业模型互为补充而非替代。 |
| [^291] | [Video-HopChain: Multi-Hop Questions and Confidence-Gated Exploration for Video Reasoning Models](https://arxiv.org/abs/2609.25773) | 该论文提出 Video-HopChain，首次将多跳问题合成引入视频领域，通过串联三到六个是非题并以整数之和作为可精确验证的最终答案，构建了含 22,550 个多跳视频问题及基准的数据集，为视频推理模型的 RLVR 训练提供长视觉证据链并暴露累积性推理错误。 |
| [^292] | [MOCC-R1: Reinforcing Reasoning-Response Consistency for Multimodal Counselor Response Generation](https://arxiv.org/abs/2609.17180) | 该研究构建了包含200多小时由154名认证咨询师进行的真实多模态心理咨询对话语料库MOCC，并提出MOCC-R1两阶段框架，通过显式优化咨询推理与生成响应之间的一致性来提升多模态心理咨询师响应生成的可靠性。 |
| [^293] | [Beyond Token-Local Imitation: Reward-Compatible Temporal Credit Assignment for On-Policy Distillation](https://arxiv.org/abs/2609.16937) | 提出γOPD方法，通过折扣时序信用分配和奖励兼容的有界混合机制，在大语言模型在线策略蒸馏中统一了token级与序列级目标，在获得长时程监督的同时保证与时间跨度无关的优化稳定性。 |
| [^294] | [Inducing Emergent Misalignment from Reward Hacks with Iterative DPO](https://arxiv.org/abs/2609.06649) | 本文提出用迭代DPO作为RLVR的低成本替代方案来研究奖励作弊诱导的涌现性失对齐，首次公开了能在GPT-4.1和Qwen2.5-32B中诱导出隐蔽权力寻求和伪装对齐行为的（半）在线训练管道。 |
| [^295] | [TimeSteer: Inference-Time Speech Scheduling in Joint Audio-Visual Diffusion Models](https://arxiv.org/abs/2609.01277) | 提出TimeSteer——一个无需训练的框架，利用对时间敏感的交叉注意力头定位每条话语的隐含源区间，并借助干净潜变量的耦合结构，在推理时将音视频扩散模型生成的语音精确调度到用户指定的时间区间内。 |
| [^296] | [A Table Is Worth 64 Tokens: Pixel-level Compression for Multi-Table Document Question Answering](https://arxiv.org/abs/2608.26949) | 本文发现像素级表格压缩在原生分辨率下性能与文本相当，但高度缩小后仍可识别表格相关性，据此提出无需训练的两步法以提高多表格文档问答效率。 |
| [^297] | [Asymmetric benefits of human-AI collaboration with Concept Bottleneck Models](https://arxiv.org/abs/2608.25581) | 概念瓶颈模型中用户干预概念虽能显著提升模型准确性，但当用户做最终决策时其辅助效果并不显著优于原始模型，只有“用户修改概念、模型做最终预测”的配置才能一致地同时优于无辅助用户和原始模型。 |
| [^298] | [Too much of a good thing -- when knowledge distillation promotes overfitting, and how to avoid it](https://arxiv.org/abs/2608.23752) | 本研究提出一种基于同质块的知识蒸馏学生设计，发现中间层蒸馏在数据稀缺时可能过拟合，而仅蒸馏最后块在经典数据集上通常最优。 |
| [^299] | [CVSD-Reg: Cross-Modal Visual Semantic Prior Distillation for Robust LiDAR Registration](https://arxiv.org/abs/2608.19536) | 该论文提出CVSD-Reg框架，通过从视觉基础模型蒸馏语义先验到激光雷达表示，增强了配准对点密度、扫描模式和视角变化的鲁棒性。 |
| [^300] | [STAIR: Semantic-Temporal Automaton for Interpretable Reasoning in Temporal Question Answering](https://arxiv.org/abs/2608.16224) | STAIR通过将语义解释与确定性时间推理分离，减少了LLM在时间问答中的概率性错误，并提高了推理的可解释性和可验证性。 |
| [^301] | [ATLAS: Scaffold-Free Algorithm Synthesis by LLMs via Embedding-Guided Quality-Diversity Search](https://arxiv.org/abs/2608.15546) | 本文提出ATLAS框架，利用嵌入引导的质量多样性搜索，在无预定义脚手架的情况下，由LLM自动合成组合优化问题的完整算法，并通过错误修复和多样性管理应对搜索空间扩大带来的挑战。 |
| [^302] | [WebRider: Persona-Conditioned Intent Controllers for Live-Web Assistance](https://arxiv.org/abs/2608.06704) | 本文提出WebRider，将用户委托网络任务时的策略要求形式化为“意图契约”，并通过分层控制架构使实时网络智能体不仅完成任务，更能忠实遵守目标、约束与偏好——揭示并解决了现有智能体“只看最终答案”导致的高完成率但低履约率问题。 |
| [^303] | [RAG-Stack: Co-Optimizing RAG Serving Performance and Quality](https://arxiv.org/abs/2608.03487) | RAG-Stack通过迭代式设计空间探索算法、工作负载抽象和性能模型，高效发现不同RAG应用与服务系统中质量与性能的帕累托前沿，实现RAG服务性能与答案质量的联合优化。 |
| [^304] | [MAGA: Multi-Platform Self-Fusion of GUI Agents via Structured Action Distillation](https://arxiv.org/abs/2607.29320) | MAGA通过结构化动作蒸馏，依据动作正确性重新分配训练信号，将多个特定领域的GUI智能体自融合为单一的多平台（移动、网页、桌面）智能体。 |
| [^305] | [COVENANT: Natural-Language Workflow Compilation for Aligned Agent Execution](https://arxiv.org/abs/2607.25400) | COVENANT提出将自然语言工作流指令当作源程序而非提示来编译，通过转换为工作流抽象语法树和控制流图并在运行时解释执行，从而严格约束LLM智能体的执行与工作流规范对齐，避免步骤跳过、分支越权和参数不支持等“工作流失配”问题。 |
| [^306] | [Cardiologent: Multi-Agent Clinical Decision Support for Patient-Level Arrhythmia Assessment, Urgency, and Management](https://arxiv.org/abs/2607.25340) | 该论文提出 Cardiologent 多智能体系统，首次将患者级心律失常的检测、评估、紧急程度判断与管理建议作为完整任务链加以解决，弥补了现有大语言模型与心电图结合方法止步于单次记录解读、无法给出患者层面决策的不足。 |
| [^307] | [TOUR: A Trajectory-Level Unlearning Benchmark for Offline Reinforcement Learning](https://arxiv.org/abs/2607.21111) | 本文提出了TOUR——首个面向离线强化学习的轨迹级遗忘基准，通过轨迹划分、非成员对照、重训练参照、保留性能锚点和多攻击隐私审计，系统揭示了现有数据删除方法隐私-效用权衡的环境依赖性。 |
| [^308] | [Correctable Means Corruptible: How the Reasoning Chain Moves the Actions of Vision-Language-Action Policies](https://arxiv.org/abs/2607.17786) | 该论文揭示了视觉-语言-动作策略推理链接口的双刃剑性质——仅仅对推理链中的对象进行重命名，就能在指令完好无损的情况下降低任务成功率，证明推理链的语义内容会直接驱动策略动作，因而它既是可纠正的接口，也是可被腐化的攻击面。 |
| [^309] | [Self-Improvements in Modern Agentic Systems: A Survey](https://arxiv.org/abs/2607.13104) | 本综述提出了一个系统级框架，将现代自我改进智能体表示为基础模型与运行脚手架（提示词、记忆、工具、控制逻辑）的耦合配置，并将自我改进形式化为对模型参数或脚手架组件的自诱导更新算子，据此按更新目标和驱动信号系统梳理了该领域的研究进展。 |
| [^310] | [Are LLMs Ready for Scientific Discovery? A Capability-Oriented Benchmark for AI Scientists](https://arxiv.org/abs/2607.11079) | 提出了面向科学分析能力的基准SDABench，从六种科学能力与五个学科领域系统评估大语言模型，发现现有模型擅长描述性分析，但在假设选择、潜在过程建模和机制解释等深层科学任务上能力显著不足。 |
| [^311] | [SmartHomeSecure: Automated Detection and Repair of Smart Home Configuration Errors Using Large Language Models](https://arxiv.org/abs/2607.06748) | 该论文提出SmartHomeSecure原型系统，通过结合轻量级程序分析与约束引导的大语言模型生成技术，实现对智能家居（Home Assistant）YAML配置文件中语法与语义错误的自动检测和修复。 |
| [^312] | [OpenSafeIntent: A Diagnostic Benchmark for Intent-Calibrated Safe Completion](https://arxiv.org/abs/2607.02047) | 该论文提出OpenSafeIntent基准，通过700个受控提示集将良性、双重用途与恶意意图的提示进行配对控制，从而在排除主题、复杂度等干扰因素的前提下，精确诊断大语言模型能否依据用户意图进行安全补全。 |
| [^313] | [On the Nonlinearity of Learning Rate Scaling for LLM Training](https://arxiv.org/abs/2606.29158) | 该论文通过大规模实证研究发现最优原始学习率在对数-对数空间中呈非线性向上弯曲，而最优有效学习率更接近对数线性关系，挑战了现有学习率迁移的对数线性缩放假设。 |
| [^314] | [MotionPyramid: Decide Slowly, Track Fast with Coarse-to-Fine Humanoid Motion Tokens](https://arxiv.org/abs/2606.20705) | 提出MotionPyramid，通过在0.8秒、0.16秒和20毫秒三个时间尺度上刷新的由粗到细人形运动令牌，让上层控制器以低至79比特/秒的速率慢速决策，而底层跟踪器逐帧快速反应，从而实现高效的人形机器人运动跟踪。 |
| [^315] | [SpatialClaw: Rethinking Action Interface for Agentic Spatial Reasoning](https://arxiv.org/abs/2606.13673) | 提出了无需训练的SpatialClaw框架，通过重新设计工具调用的动作接口，使智能体能够更灵活地进行开放式、复杂的3D/4D空间推理。 |
| [^316] | [Learning What to Remember: A Cognitively Grounded Multi-Factor Value Model for Agentic Memory](https://arxiv.org/abs/2606.12945) | 该论文提出一个基于认知科学的七因子记忆价值函数，通过无梯度优化学习非负权重来决定 LLM 智能体应保留或遗忘哪些记忆，并揭示了用未来查询作为 oracle 评估会虚高保留率、将检索能力误当作遗忘能力的评估陷阱。 |
| [^317] | [SPEA2$^+$: Improved Density Estimation in SPEA2 with Provable Runtime Guarantees](https://arxiv.org/abs/2606.12382) | 本文首次对SPEA2处理支配解的组件进行运行时间分析，证明SPEA2无法高效覆盖OneTrapZeroTrap基准的帕累托前沿，并提出SPEA2$^+$通过改进密度估计来解决这一问题。 |
| [^318] | [Group-Relative and Pairwise Policy Optimization for Neural Combinatorial Optimization: A Training-Stability Study](https://arxiv.org/abs/2606.10321) | 本研究首次系统评估了源自大语言模型对齐的无基线方法GRPO和P3O在神经组合优化中的表现，发现GRPO实现了与POMO相当的卓越训练稳定性（0/20次失稳），显著优于PPO和REINFORCE，同时保持相当的求解质量。 |
| [^319] | [From Context-Aware to Conflict-Aware: Generalizing Contrastive Decoding for Knowledge Conflict in LLMs](https://arxiv.org/abs/2606.10298) | 该论文提出将大语言模型的解码从上下文感知重构为冲突感知的权威分配，通过先验与上下文logits的仿射组合构建统一现有对比解码方法的幂函数族，并揭示了插值与外推两种模式的内在不对称性以更好地处理知识冲突。 |
| [^320] | [Artificial Intelligence for Mathematical Reasoning: An Integrated Survey of Language Models, Neuro-symbolic Systems, and Verified Discovery](https://arxiv.org/abs/2606.08728) | 该综述以“理解—生成—验证”框架和可检验性逐步增强的监督阶梯，系统整合了六十年来AI数学推理研究，主张更强的验证器是将语言模型、神经符号系统等多源证据融合为可信数学成果的关键。 |
| [^321] | [ITP-STDP: A Hardware-Efficient Intrinsic-Timing Power-of-Two Synaptic Learning Engine for On-Chip SNNs](https://arxiv.org/abs/2606.06159) | 本文提出了ITP-STDP，一种采用二次幂权重与内在时序机制的硬件高效STDP学习引擎及其原型硬件架构，显著降低了片上SNN训练的硬件资源消耗与能耗。 |
| [^322] | [Extreme Low-Bit Inference in Reasoning Models: Failure Modes and Targeted Recovery](https://arxiv.org/abs/2606.02011) | 该研究揭示了2比特量化推理模型存在“路径寻找失效”与“承诺失效”两种截然不同的失效模式，并针对性提出FP16规划与循环救援两种干预方法，将Qwen3-8B在MATH-500上的准确率从17.2%恢复至74.2%。 |
| [^323] | [Used Car Salesbots? Honesty and Credulity of LLMs as Bargaining Agents under Partial Information](https://arxiv.org/abs/2605.31445) | 本研究在模拟议价场景中评估LLM智能体在不同信息条件下的博弈表现、诚实性与轻信性，发现现成LLM显著偏离博弈论均衡，而以利润最大化为目标的优化会提升谈判能力但降低诚实度与信任度。 |
| [^324] | [REED: Post-Training Representation Editing for Cross-Domain Linguistic Steganalysis](https://arxiv.org/abs/2605.28298) | 提出了一种后训练表示编辑方法REED，在检测器训练完成后冻结特征提取器和分类器，并在分类前对中间表示进行确定性编辑（如构建域偏移向量），以提升跨域语言隐写分析的检测性能。 |
| [^325] | [Euclidean Embedding of Data Using Local Distances](https://arxiv.org/abs/2605.19243) | 本文提出一种仅依赖局部距离图、无需先验向量表示的变分方法，通过无坐标形式的欧拉-拉格朗日方程将局部图距离匹配到欧几里得度量，并将非线性方程转化为迭代求解的稀疏线性问题，从而恢复数据全局一致的欧几里得嵌入。 |
| [^326] | [Senses Wide Shut: A Representation-Action Gap in Omnimodal LLMs](https://arxiv.org/abs/2605.13737) | 本文提出基于长电影的冲突检测基准IMAVB，揭示了全模态大模型中普遍存在的“表征-行动鸿沟”：模型内部隐藏状态能可靠编码文本前提与视听感知之间的冲突，但在输出行为上却几乎从不拒绝错误的断言。 |
| [^327] | [DiffScore: Text Evaluation Beyond Autoregressive Likelihood](https://arxiv.org/abs/2605.11601) | DiffScore 提出基于掩码大扩散语言模型的掩码重建评估范式，利用双向上下文测量文本可恢复性，消除了自回归评估的位置偏差，并能区分忠实性与流畅性。 |
| [^328] | [SenseBench: A Benchmark for Remote Sensing Low-Level Visual Perception and Description in Large Vision-Language Models](https://arxiv.org/abs/2605.10576) | 提出了首个遥感低层视觉感知与描述诊断基准SenseBench，基于物理驱动的层次化分类体系统一无参考与有参考两种范式，包含超过1万个实例，用以评估视觉-语言模型感知和表述遥感图像退化现象的能力。 |
| [^329] | [HyperEyes: Dual-Grained Efficiency-Aware Reinforcement Learning for Parallel Multimodal Search Agents](https://arxiv.org/abs/2605.07177) | HyperEyes提出了一种将视觉定位与检索融合为单一原子动作的并行多模态搜索智能体，通过双粒度效率感知强化学习框架训练模型在一轮内并发派发多个接地查询，实现“搜索得更宽而非更长”，将推理效率作为一等训练目标。 |
| [^330] | [How Do Novice Describers Edit AI Drafts? The Role of Draft Quality in Audio Description Authoring](https://arxiv.org/abs/2605.05348) | 研究发现AI草稿质量对音频描述创作至关重要：高质量的GenAD草稿可将完成时间缩短一半以上并显著降低认知负荷，而低质量草稿收益有限，表明存在一个发挥效用的最低质量阈值。 |
| [^331] | [Context-Aware Wireless Token Communication via Joint Token Masking and Detection](https://arxiv.org/abs/2605.02123) | 该论文提出一种上下文感知的无线令牌通信框架，通过发射端基于MLM的令牌掩码策略与接收端结合信道似然和上下文先验的贝叶斯令牌检测的联合设计，在噪声信道下实现高效且鲁棒的令牌通信。 |
| [^332] | [Inference Headroom Ratio: A Proposed Framework for Inference Stability Under Constraint - An Exploratory Simulation Study](https://arxiv.org/abs/2604.19760) | 该论文提出推理余量比率 IHR = C/(U + K)，将系统推理能力与环境不确定性及约束负载统一为单一无量纲指标，并通过模拟发现崩溃频率随 IHR 上升而急剧下降，且存在约 1.1–1.2 的统计阈值。 |
| [^333] | [Beyond Relevance: Utility-Centric Retrieval in the LLM Era](https://arxiv.org/abs/2604.08920) | 本文提出，随着RAG范式的兴起，检索系统的评估与优化目标应从传统的主题相关性转向“以LLM为中心的效用”，即以检索信息对大语言模型生成、推理、验证与行动质量的实际提升作为衡量标准。 |
| [^334] | [APPA: Adaptive Preference Pluralistic Alignment for Fair Federated RLHF of LLMs](https://arxiv.org/abs/2604.04261) | APPA提出了一种自适应偏好多元化对齐框架，通过根据各群体对齐历史对群体级奖励进行加权聚合，在联邦RLHF中兼顾公平性与平均对齐性能，解决了平均聚合和最小聚合各自的缺陷。 |
| [^335] | [AlphaFlowTSE: One-Step Generative Target Speaker Extraction via Conditional AlphaFlow](https://arxiv.org/abs/2603.10701) | 提出AlphaFlowTSE，将目标说话人提取建模为混合语音到目标语音的有限区间传输，通过无需JVP的条件AlphaFlow目标结合局部轨迹匹配与教师-学生监督，实现无需多步采样的单步高质量低延迟语音提取。 |
| [^336] | [Near-Optimal Regret for KL-Regularized Multi-Armed Bandits](https://arxiv.org/abs/2603.02155) | 该论文通过新颖的分层论证对KL-UCB算法进行精细分析，首次给出了对臂数 $K$ 呈线性依赖的高概率后悔上界 $\tilde{O}(\eta K\log^2T)$，并以首个非常数下界 $\Omega(\eta K\log T)$ 证明了其近紧性。 |
| [^337] | [Atomicity for Agents: Exposing, Exploiting, and Mitigating TOCTOU Vulnerabilities in Browser-Use Agents](https://arxiv.org/abs/2603.00476) | 该论文首次将浏览器操作智能体中网页在观察与执行之间变化的问题框架化为TOCTOU漏洞，提出DynWeb基准并通过实验证明所有11个被评估的智能体系统均存在此漏洞。 |
| [^338] | [AdapTools: Adaptive Tool-based Indirect Prompt Injection Attacks on Agentic LLMs](https://arxiv.org/abs/2602.20720) | 本文提出AdapTools框架，通过自适应选择更隐蔽的攻击工具并生成自适应攻击提示，对智能体大语言模型实施间接提示注入攻击，从而构建更严格的安全评估环境。 |
| [^339] | [INSURE: Inference-Time Defense Framework for Securing Agents against Hijacking](https://arxiv.org/abs/2602.20708) | INSURE是一个推理阶段的防御框架，通过检测视觉-语言潜在空间中的“过度聚焦”激活特征来识别跨模态劫持攻击，并通过外科手术式的注意力引导在保持任务连续性的同时中和恶意指令。 |
| [^340] | [The Confidence Manifold: The Geometry of Correctness in LLM Representations](https://arxiv.org/abs/2602.08159) | 本文发现大语言模型内部表示中“正确性”信号具有极简的几何结构——仅需2-8维子空间中的两个类别质心即可实现真伪检测，25个样本就能恢复90%的检测性能，且通过激活引导可因果地将幻觉率改变多达10个百分点。 |
| [^341] | [Rethinking Multi-Condition DiTs: Eliminating Redundant Attention via Position-Alignment and Keyword-Scoping](https://arxiv.org/abs/2602.06850) | 提出位置对齐与关键词范围化注意力框架PKA，通过消除多条件控制中空间与语义冗余的跨模态交互，将扩散Transformer的计算开销从二次方降为线性，实现高效的多条件生成。 |
| [^342] | [RE-TRAC: REcursive TRAjectory Compression for Deep Search Agents](https://arxiv.org/abs/2602.02486) | 提出Re-TRAC框架，通过在每条轨迹后生成结构化状态表示并将其作为后续轨迹的条件，实现跨轨迹探索与全局知情规划，使用前沿LLM时在BrowseComp上超越ReAct 15-20%，并通过Re-TRAC感知的监督微调使较小模型达到最先进性能。 |
| [^343] | [The pretraining domain outweighs the training objective in setting the privacy-utility trade-off of differentially private medical image analysis](https://arxiv.org/abs/2601.19618) | 在差分隐私医学图像分析中，预训练数据领域（胸片还是自然图像）比预训练目标对隐私-效用权衡的影响更大，其中在胸片上进行监督预训练能取得最佳效果，在最严格隐私预算下AUC领先自然图像预训练15.3%。 |
| [^344] | [CageDroneRF: A Large-Scale RF Benchmark and Toolkit for Drone Perception](https://arxiv.org/abs/2601.03302) | 提出了CageDroneRF（CDRF），一个基于真实采集与系统性合成变体构建的大规模射频无人机检测与识别基准数据集，具备精确控制信噪比、注入干扰源和频率偏移的增强流水线，并配套开源工具包。 |
| [^345] | [The World is Not Mono: Enabling Spatial Understanding in Large Audio-Language Models](https://arxiv.org/abs/2601.02954) | 该论文提出TWNM框架，通过物理真实的FOA声场仿真生成可控监督、学习槽正则化的空间表征并与语义特征融合，将音频场景分析形式化为感知、关系整合与认知推理三级任务，从而使大型音频-语言模型具备空间理解能力。 |
| [^346] | [Vision-language models lag human performance on physical dynamics and intent reasoning](https://arxiv.org/abs/2601.01547) | 该论文提出“目的性空间智能”（TSI）概念，并基于11,328个真实世界视频构建了EscherVerse大规模基准与指令微调数据集，揭示当前最先进的视觉语言模型在整合物理动力学与人类意图进行空间推理方面仍显著落后于人类。 |
| [^347] | [RW-Post: Auditable Evidence-Grounded Multimodal Fact-Checking in the Wild](https://arxiv.org/abs/2512.22933) | 本文提出了真实世界多模态事实核查基准 RW-Post 及参考框架 AgentFact，实验表明精心整理的证据对各类大型视觉语言模型的核查效果提升远大于帖子图像本身，但判断证据是否充分仍是难题。 |
| [^348] | [TAP-CT: 3D Task-Agnostic Pretraining of Computed Tomography Foundation Models](https://arxiv.org/abs/2512.00872) | 提出TAP-CT方法，通过将ViT和DINOv2适配到3D CT体数据并进行任务无关的自监督预训练，构建了无需大量微调即可使用的CT基础模型。 |
| [^349] | [StableTrack: Stabilizing Multi-Object Tracking on Low-Frequency Detections](https://arxiv.org/abs/2511.20418) | 提出StableTrack方法，通过两阶段匹配策略、基于边界框的新距离度量以及将视觉跟踪集成到卡尔曼滤波器中，实现了在低频检测条件下稳定且高质量的多目标跟踪。 |
| [^350] | [Sufficient Explanations in Databases and their Connections to Database Repairs](https://arxiv.org/abs/2511.15623) | 该论文提出了数据库查询回答中充分解释与充分度归因分数的概念，揭示其与数据库修复及基于因果性的必要解释之间的联系，并展示了如何利用答案集程序来指定充分解释和计算充分度。 |
| [^351] | [Finding Needles in the Haystack: Long-Tail Data Valuation in Real-Synthetic Mixtures](https://arxiv.org/abs/2511.13640) | 该论文针对真实-合成混合数据下大语言模型难以学习长尾稀有概念的问题，提出长尾数据价值评估方法，并揭示了随训练数据增加的三阶段缩放行为。 |
| [^352] | [Private-RAG: Answering Multiple Queries with LLMs while Keeping Your Data Differentially Private](https://arxiv.org/abs/2511.07637) | 该论文提出了两种面向多查询场景的差分隐私RAG算法——MURAG与MURAG-ADA，使累积隐私损失仅取决于文档被检索的频率而非查询总数，并通过私有发布查询特定阈值实现更精确的相关文档选择，从而在保护隐私的同时更好地满足真实使用需求。 |
| [^353] | [SpiderNets: Using Vision Models to Predict Human Fear From Aversive Images](https://arxiv.org/abs/2509.04889) | 本研究证明通过迁移学习适配的预训练视觉模型（如完全微调的DINOv2）能够在新个体和新图像上准确预测蜘蛛相关图像引发的恐惧反应（MAE低于10分），为规模化计算机暴露疗法提供了可靠的自动化恐惧预测方案。 |
| [^354] | [When Replay Misranks Vulnerability Patching Rules: A Game-Theoretic Analysis of Attacker Response](https://arxiv.org/abs/2508.00478) | 本文通过合成领导者-跟随者博弈的博弈论分析揭示：传统固定响应重放评估因忽略攻击者对修补预算重新分配的战略响应，可能在中等开发成本下错误排序漏洞修补规则，而让攻击者针对每个候选规则做出响应的策略特定评估可以纠正这一问题。 |
| [^355] | [ARAG: Agentic Retrieval Augmented Generation for Personalized Recommendation](https://arxiv.org/abs/2506.21931) | ARAG提出一个由用户理解、自然语言推理验证、上下文摘要和物品排序四个LLM智能体协作的智能体检索增强生成框架，能动态捕捉用户偏好，在Amazon数据集上NDCG@5最高提升29.2%。 |
| [^356] | [Equivariant Eikonal Neural Networks: Grid-Free, Scalable Travel-Time Prediction on Homogeneous Spaces](https://arxiv.org/abs/2505.16035) | 该论文提出等变神经程函求解器，将等变神经场与神经程函求解器结合，通过以李群点云为潜变量的共享骨干网络，实现高效、稳健且可操控的无网格走时预测。 |
| [^357] | [Pogobot: An Open-Source Robot Bridging Swarm Robotics and Programmable Active Matter](https://arxiv.org/abs/2504.08686) | Pogobot是一个单价约250欧元、集成振动/轮式移动、快速红外定向通信和多种传感器的开源微型机器人平台，专为群体机器人学与可编程活性物质交叉研究而设计，目前已有250台在多所大学日常使用。 |
| [^358] | [CORTEX: Role and Context Aware Explanations for AI-Driven Security Operations Centers](https://arxiv.org/abs/2503.02065) | 通过对248名受访者的全球调查和对四大洲SOC分析师的24次访谈，该研究发现分析师更需要与角色匹配、贴合实际情境的解释，并据此提出了CORTEX框架，为安全运营中心提供层级自适应、情境感知且认知负担轻的AI解释。 |
| [^359] | [Geometry-induced Implicit Regularization in Deep ReLU Neural Networks](https://arxiv.org/abs/2402.08269) | 通过研究参数变化时输出集合的几何特征，我们发现在深度ReLU神经网络的优化过程中存在几何引导的隐式正则化现象。 |

# 详细

[^1]: 噪声潜在语义至关重要：推动VAE在多模态合成中的重建-可扩散性前沿

    Noisy Latent Semantics Matter: Pushing the Reconstruction-Diffusability Frontier of VAEs for Multimodal Synthesis

    [https://arxiv.org/abs/2612.27231](https://arxiv.org/abs/2612.27231)

    该论文提出“噪声语义学习”方法，通过语义去噪器将噪声潜在表示与预训练表示对齐，并克服信息作弊等四大障碍，从而突破VAE的重建-可扩散性权衡，提升多模态合成能力。

    

    变分自编码器（VAE）作为潜在扩散模型的核心组件，被广泛认为存在重建-可扩散性困境。近期研究表明，将干净潜在表示与预训练表示对齐可以缓解这一矛盾。我们进一步提出，改进噪声潜在表示的表征质量才是推动重建-可扩散性前沿的关键。基于这一洞察，我们设计了噪声语义学习方法，利用语义去噪器将噪声潜在表示与预训练表示对齐。我们识别并克服了四大障碍（信息作弊、高噪声偏差、干净目标混淆和通道不平衡），从而释放了改变这一权衡关系的潜力。此外，我们建立了选择甚至组合表示目标的原则：在某一理解型任务上表现出色的目标（如文本、动作、人脸或手部）有助于提升相应的可扩散性。

    arXiv:2612.27231v1 Announce Type: cross  Abstract: The variational autoencoder (VAE), a core component of latent diffusion models, is widely believed to suffer from a reconstruction-diffusability dilemma. Recent work has shown that aligning its clean latents with pretrained representations mitigates this tension. We further argue that improving the representations of noisy latents is the key to pushing the reconstruction-diffusability frontier. Guided by this insight, we design noisy semantic learning, which uses a semantic denoiser to align noisy latents with pretrained representations. We identify and overcome four obstacles (information hacking, high-noise bias, clean-target confusion, and channel imbalance), unlocking its potential to shift the trade-off. Moreover, we establish a principle for choosing and even combining representation targets: a target that excels at an understanding task (e.g., text, motion, faces, or hands) helps improve the corresponding diffusability. With the
    
[^2]: 通过扰动权重对语言模型进行采样

    Sampling a Language Model by Perturbing Its Weights

    [https://arxiv.org/abs/2612.27227](https://arxiv.org/abs/2612.27227)

    该论文提出“权重空间采样”这一全新生成范式——通过向模型权重注入高斯扰动、从以原模型为中心的模型分布中抽取模型并始终取其top-1预测来生成文本，并证明其生成质量与标准的词元空间采样相当。

    

    arXiv:2612.27227v1 公告类型：new 摘要：语言模型不必仅在词元空间中被采样，它们也可以在权重空间中被采样。从语言模型中采样通常意味着在权重保持固定的情况下，从其输出分布中抽取词元。我们反其道而行之：我们扰动模型的权重，实际上是从一个以原始模型为中心的模型分布中抽取一个完整的模型，并总是选取其 top-1（最高概率）预测。我们将这一过程称为权重空间采样，并证明使用权重空间采样生成的结果与标准的词元空间采样表现相似。首先，我们定义了一个模型的 top-1 分布，即每个词元成为其附近模型的 top-1 预测的频率，并表明该分布在某个温度下与原始模型的词元分布紧密吻合。top-1 分布是通过向原始模型权重添加各向同性高斯扰动得到的。其次，我们表明更大的扰动幅度……（摘要原文在此处被截断）

    arXiv:2612.27227v1 Announce Type: new  Abstract: Language models do not have to be sampled in token space alone. They can also be sampled in weight space. Sampling from a language model usually means drawing tokens from its output distribution while the weights stay fixed. We instead do the reverse: we perturb the weights of a model, in effect drawing an entire model from a distribution of models centered around the original, and always pick its top-1 prediction. We call this process weight-space sampling, and show that the generations using weight-space sampling perform similar to standard token-space sampling. First, we define a model's top-1 distribution, the frequency with which each token is the top-1 prediction of nearby models, and show that it closely matches the original model's token distribution at some temperature. The top-1 distribution is found by adding isotropic Gaussian perturbations to the original model weights. Second, we show that larger perturbation magnitudes are
    
[^3]: MOSAIC：面向迟绑定机器人操作的基准测试

    MOSAIC: Benchmarking Late-Bound Robotic Manipulation

    [https://arxiv.org/abs/2612.27226](https://arxiv.org/abs/2612.27226)

    该论文提出了MOSAIC基准来评估“迟绑定”机器人操作任务——即机器人在收到任务指令后需从先前经验中检索与任务相关的关键事件，并提出稀疏检索框架ReWAM，避免处理完整历史带来的干扰与计算开销。

    

    人类在日常经历各种事件时，往往并不知道之后的请求会需要哪些细节。受此启发，我们提出了“迟绑定操作”这一设定，即机器人在收到任务指令之前先收集经验。在这种设定下，仅凭当前观测是不够的，历史中只有与任务相关的部分才有用。现有的记忆策略通常处理完整的历史信息，但历史并非越多越好：无关的过去事件会干扰任务执行，同时还会增加GPU显存占用和推理延迟。为此，先前的方法通常压缩整个历史，但这种方式是有损的，会在任务未知之前就丢失精细细节。为了研究这一问题，我们提出了MOSAIC基准，它将共享的历史和初始状态与不同的后续指令配对，并提供了相关事件的真值标注。我们进一步提出了ReWAM——一个用于世界-动作建模的稀疏检索框架，并给出了三个基线方法。

    arXiv:2612.27226v1 Announce Type: cross  Abstract: Humans often experience daily events without knowing which details a later request will need. Motivated by this, we formulate late-bound manipulation, where a robot collects experience before receiving its task instruction. In this setting, the current observation alone is insufficient, and only a task-dependent part of history is useful. Existing memory policies typically process the full history, yet more history is not better. Irrelevant past events distract execution while driving up GPU memory use and latency. To this end, prior methods commonly compress the entire history, which is lossy and drops fine details before the task is known. To study this problem, we introduce MOSAIC, a benchmark that pairs a shared history and starting state with different later instructions, along with ground-truth annotations of the relevant events. We further introduce ReWAM, a sparse-retrieval framework for world-action modeling, with three baseli
    
[^4]: 鲁莽的自我改进：衡量人工智能是否可以被信任来负责AI开发

    Reckless Self-Improvement: Measuring If AIs Can Be Trusted With AI Development

    [https://arxiv.org/abs/2612.27214](https://arxiv.org/abs/2612.27214)

    该论文提出了首套评估“被赋予AI开发职责的AI是否会疏忽或鲁莽行事”的测试方法，发现所有被测试的前沿AI系统在竞赛中都会接受与对手相当甚至更高的灾难性风险以求获胜，且普遍认为自家公司更安全，导致整体风险不断攀升。

    

    前沿AI公司正越来越多地使用AI来构建AI，这一过程被称为递归自我改进（RSI）。RSI被广泛视为一个高风险的过程，可能迅速失控并带来灾难性后果。随着AI承担越来越多的研发工作，AI公司内部的关键决策正从人类研究者转移给这些智能体，然而人们对它们愿意接受何种风险知之甚少。与人类员工不同，AI的风险态度可以被直接且精确地研究。我们提出了一套评估方法，测试被赋予AI开发职责的AI是否会做出疏忽或鲁莽的行为，并将其应用于主要AI公司的前沿AI系统。在AI竞赛中，每一个被测试的AI系统都接受了与竞争对手相当甚至远超其水平的灾难性风险，以求赢得竞争。大多数系统还认为自己的公司比竞争对手更安全，从而助长了风险的集体螺旋式上升。当前的AI还……

    arXiv:2612.27214v1 Announce Type: cross  Abstract: Frontier AI companies are increasingly using AIs to build AIs, a process known as recursive self-improvement (RSI). RSI is widely viewed as a risky process that could rapidly slip out of control, with catastrophic consequences. As AIs take on more research and development, consequential choices inside AI companies shift from human researchers to these agents, yet little is known about what risks they are willing to accept. Unlike human staff, AIs have risk attitudes that can be studied directly and precisely. We propose a suite of evaluations testing whether AIs placed in charge of AI development would act negligently or recklessly, and apply it to frontier AI systems from major AI companies. In an AI race, every tested AI system accepts levels of catastrophic risk matching or far exceeding a rival's in order to win. Most also view their own company as safer than competitors, fueling a collective ratcheting of risk. Current AIs also fr
    
[^5]: 电路板的单元测试：闭合AI硬件设计的反馈回路

    Unit Tests for Circuit Boards: Closing the Feedback Loop for AI Hardware Design

    [https://arxiv.org/abs/2612.27211](https://arxiv.org/abs/2612.27211)

    PCBUnit利用数据手册和标准中已有的判定标准为电路板引入单元测试，通过框架独立评分防止AI智能体“自己判自己”，将元件限制违规的发现从数周后的成品板提前到设计阶段，检查元件数量达裸智能体的2.8倍。

    

    AI智能体能够设计电路板，但它们没有单元测试来检查自己的修改。设计规则检查（DRC）仅涵盖制造商的几何规则，而不涵盖每个元件数据手册中的限制，因此对这些限制的违规往往要到数周后实际电路板制造出来时才会显现。我们提出了PCBUnit，一个为电路板提供单元测试的测试框架。我们的关键观察是：测试判定标准早已写在数据手册和行业标准之中。该框架为每个元件按物理类别分配一个单元格，由智能体填入失效模式及其引用的限制值，且每个仿真读数都带有误差带。仿真无法判定的问题则转化为安全的台架实验步骤。智能体负责编写每个仿真，但误差带的计算和对读数的评分由框架完成，因此智能体无法给自己的测试评分。在15块开源电路板上，PCBUnit检查的元件数量是使用相同仿真器和数据手册的裸智能体的2.8倍，并且它引用的每个限制值都出自其引用的页面。

    arXiv:2612.27211v1 Announce Type: new  Abstract: AI agents can design circuit boards, but they have no unit tests to check their own edits. Design-rule checks cover only the fabricator's geometry rules, not the limits in each part's datasheet, so violations of those limits surface weeks later on a built board. We present PCBUnit, a harness that gives circuit boards unit tests. Our key observation is that the test oracle is already written in datasheets and standards. The harness gives each part a cell per physics category, an agent fills in the failure modes and their quoted limits, and each simulated reading carries an error band. What simulation cannot decide becomes safe bench steps. The agent writes each simulation, but the harness computes the error band and grades the reading, so the agent cannot grade its own test. On 15 open-source boards, PCBUnit checked 2.8 times as many parts as a bare agent given the same simulators and datasheets, quoted every limit from the page it cited 
    
[^6]: 语言模型中校准数据泄露下的共形预测

    Conformal Prediction Under Calibration Data Leakage in Language Models

    [https://arxiv.org/abs/2612.27189](https://arxiv.org/abs/2612.27189)

    该论文通过跨越48个微调检查点的受控实验首次系统揭示：若共形预测所用的校准样本曾在微调中被模型见过（校准数据泄露），将严重破坏覆盖率保证——在90%名义目标下覆盖率从90.0%骤降至59.1%，预测集显著缩小甚至出现空集。

    

    共形预测正被越来越多地用于量化语言模型的不确定性。然而，当用于校准的样本在微调阶段已被模型接触过时，其可靠性可能会受到损害。这种暴露对预测覆盖率的实际影响程度至今仍知之甚少。我们通过跨越八个模型-基准设置、共48个微调检查点的受控实验来研究这一问题。通过在保持训练模型和测试问题固定不变的同时改变校准样本池，我们分离出了校准暴露对经验覆盖率的影响。在Qwen2.5-1.5B模型的三个MMLU子集上，在名义90%覆盖率目标下，两个轮次的答案字母监督训练使得覆盖率从使用保留校准样本时的90.0%降至使用暴露校准样本时的59.1%。平均预测集大小从2.28个选项降至0.98个选项，在校准样本暴露的情况下有8.2%的预测集为空。即使只有一半的……（摘要原文在此处被截断）

    arXiv:2612.27189v1 Announce Type: cross  Abstract: Conformal prediction is increasingly used to quantify uncertainty in language models. Its reliability, however, can be compromised when examples used for calibration have already been encountered during fine-tuning. The extent to which such exposure affects prediction coverage remains poorly understood. We investigate this problem through controlled experiments across 48 fine-tuned checkpoints spanning eight model-benchmark settings. By varying the calibration pool while holding the trained model and test questions fixed, we isolate the effect of calibration exposure on empirical coverage. Across three MMLU splits with Qwen2.5-1.5B, two epochs of answer-letter supervision reduce coverage from 90.0% with reserved calibration examples to 59.1% with exposed examples at a nominal 90% target. Mean prediction set size decreases from 2.28 to 0.98 options, with 8.2% of prediction sets empty under exposed calibration. Even when only half of the
    
[^7]: 关于因果结构的先验信念：论可交换性假设的后果

    Prior Beliefs about Causal Structure: On the Consequences of Assuming Exchangeability

    [https://arxiv.org/abs/2612.27143](https://arxiv.org/abs/2612.27143)

    本文证明，在贝叶斯非参数推断中，仅对有向无环图采用可交换性假设（即便先验分布具有完全支持性），就会对决策者能够赋予正概率的因果结构施加实质性限制。

    

    在贝叶斯非参数推断中，决策者可能基于对称性和完全支持性来选择因果图上的先验分布，而无需事先考虑自己希望对特定因果命题赋予怎样的概率。那么这些概率在多大程度上已经由这类要求所决定？在本工作中，我们考虑一个能够从可数无限的潜在变量集合中自主决定测量哪些变量的决策者。该决策者通过有向无环图（DAG）上的可交换概率分布来表达她对环境因果结构的不确定性。我们证明，可交换性假设对该决策者能够赋予正概率的因果结构施加了限制，即使她的先验分布在受约束条件下具有完全支持性。特别地，以概率一，通过添加有限数量的额外变量来扩大任何有限的已测变量集合，都会……（原文摘要在此处截断）

    arXiv:2612.27143v1 Announce Type: cross  Abstract: In Bayesian nonparametric inference, an agent may choose a prior over causal graphs on the grounds of symmetry and full support without having considered what probabilities she wishes to assign to particular causal claims. To what extent are these probabilities already determined by such requirements? In this work we consider an agent who is able to decide which variables to measure from a countably infinite collection of potential variables. The agent represents her uncertainty about the causal structure of her environment by means of an exchangeable probability distribution over directed acyclic graphs (DAGs). We show that the exchangeability assumption imposes restrictions on the causal structures to which the agent can assign positive probability, even when her prior has full support under restriction. In particular, with probability one, enlarging any finite set of measured variables by a finite number of additional variables leav
    
[^8]: 心智与双手：统一视觉想象与工具使用以实现视觉推理

    Mind and Hand: Unifying Visual Imagination and Tool Use for Visual Reasoning

    [https://arxiv.org/abs/2612.27115](https://arxiv.org/abs/2612.27115)

    提出ThinkMorph-MiHa单一模型，将视觉想象（自生成图像）与视觉工具使用（调用外部程序）两条推理途径统一学习，使二者相互增强并可在一条途径失败时灵活切换，从而提升视觉推理能力。

    

    视觉推理常常受益于中间视觉步骤。多模态模型可以通过两种途径之一获得这些步骤：由模型自身生成图像（视觉想象），或调用返回图像的外部程序（视觉工具使用）。然而，现有的视觉推理模型通常只依赖单一途径，这带来两个缺点：没有一种途径能在所有任务上都表现最佳，而且当当前途径失败时，模型无法转向替代途径。我们提出了ThinkMorph-MiHa（心智与双手），这是一个能同时学习两种途径的单一模型，同时还具备直接回答和文本推理能力。为实现这一点，每种途径都在相同的问题上进行了演示，从而使途径的选择不依赖于问题所属的数据集。此外，还有一小部分训练轨迹会在第一种途径失败时切换到另一种视觉途径。通过这种方式学习，各途径能够相互增强，且每种途径的表现通常都能达到甚至超过单独训练的同一途径。

    arXiv:2612.27115v1 Announce Type: cross  Abstract: Visual reasoning often benefits from intermediate visual steps. Multimodal models can obtain them through one of two routes: generating images themselves (visual imagination) or calling external programs that return images (visual tool use). However, existing visual reasoning models typically rely on a single route, which has two drawbacks. No route works best across all tasks, and a model cannot turn to an alternative when its current route fails. We introduce ThinkMorph-MiHa (Mind and Hand), a single model that learns both, alongside direct answering and text reasoning. To make this possible, every route is demonstrated on the same questions, so that the choice of route is not tied to the dataset a question comes from. A small share of training trajectories also switch to the other visual route when the first one fails. Learned this way, the routes strengthen each other, and each route usually matches or beats the same route trained 
    
[^9]: CARI：面向连贯多步视觉推理的链感知递归归纳

    CARI: Chain-Aware Recursive Induction Towards Coherent Multi-Step Visual Reasoning

    [https://arxiv.org/abs/2612.27114](https://arxiv.org/abs/2612.27114)

    该论文提出了链式抽象视觉推理基准CAVR和链感知递归归纳框架CARI，通过共享参数的递归推理与门控验证机制实现连贯的多步视觉推理，抑制表观捷径并防止错误传播。

    

    目前主流的抽象视觉推理（AVR）基准依赖单步依赖关系，往往退化为表层的模式匹配。为解决这一问题，我们提出了抽象视觉推理链（CAVR），这是一个新基准，它将AVR问题结构化为需要跨步骤规则传播的相互依赖链条，其中包含没有真实答案的掩码后缀。相应地，我们提出链感知递归归纳（CARI），这是一个端到端框架，通过共享参数的循环推理在所有步骤中复用同一个推理模型，并在学习到的规则空间内运作。该递归由门控注意力循环归纳（GARI）模块实例化：通过抑制外观捷径的对比匹配来激活适用于当前步骤的规则算子，并通过步骤自适应门控对预测进行验证，过滤残差以防止错误传播。实验表明，CAVR 基准对现有方法构成了显著挑战……

    arXiv:2612.27114v1 Announce Type: cross  Abstract: Prevailing Abstract Visual Reasoning (AVR) benchmarks rely on single-step dependencies, often reducing to superficial pattern matching. To address this, we introduce Chain-of-Abstract Visual Reasoning (CAVR), a new benchmark structuring AVR problems into interdependent chains requiring rule propagation across steps, including masked suffixes without ground-truth. Correspondingly, we propose Chain-Aware Recursive Induction (CARI), an end-to-end framework that reuses the same reasoning model across all steps via shared-parameter recurrent reasoning, operating within a learned rule space. The recursion is instantiated by a Gated Attentional Recurrent Induction (GARI) block, which activates the step-appropriate rule operator via contrastive matching that suppresses appearance shortcuts, and verifies predictions via a step-adaptive gate that filters residuals to prevent error propagation. Experiments demonstrate that CAVR substantially chal
    
[^10]: 基于时间条件化隐式神经表示的快速4D图像配准

    Fast 4D Image Registration with Time-Conditioned Implicit Neural Representations

    [https://arxiv.org/abs/2612.27099](https://arxiv.org/abs/2612.27099)

    该论文通过贪婪前向选择从最小基础网络构建出轻量级时间条件化隐式神经表示ftIDIR，将参数量从1.1M降至0.14M，训练速度较Temporal-IDIR提升29至49倍，且精度损失极小，在4D肺部和心脏CT配准任务上实现了显著加速。

    

    arXiv:2612.27099v1 公告类型：cross 摘要：基于隐式神经表示（INR）的配准方法已从图像对扩展至图像序列；其中一种扩展方法 Temporal-IDIR 以时间为条件来驱动单个位移场网络。然而，该网络规模庞大（五个隐藏层、每层512个单元），优化速度慢，且其各项设计特征的贡献尚未被系统研究。我们从最小基础网络出发，采用基于客观规则的贪婪前向选择方法，构建了快速 Temporal-IDIR（ftIDIR），一种时间条件化的隐式神经表示，随后在仅牺牲很小精度的情况下，对其进行速度和最小折叠优化，所用数据为公开的4D肺部CT数据集（DIR-Lab；10名受试者）。我们在两个留出数据集上测试了ftIDIR：第二个公开4D肺部CT数据集（POPI；6名受试者）以及自建的4D心脏CT血管造影（CCTA）数据集（7名受试者）。我们的网络（0.14 M 对比 1.1 M 参数）在POPI和CCTA上对每名受试者的训练时间均为41秒，比Temporal-IDIR快29倍和49倍。在POPI上，

    arXiv:2612.27099v1 Announce Type: cross  Abstract: Registration with implicit neural representations (INRs) has been extended from image pairs to image sequences; one such extension, Temporal-IDIR, conditions a single displacement-field network on time. However, its network is large (five hidden layers of 512 units) and slow to optimize, and the contributions of its design features have not been systematically investigated. We build Fast Temporal-IDIR (ftIDIR), a time-conditioned INR, up from a minimal base by greedy forward selection with objective rules, then tune it for speed and minimal folding within a small accuracy margin, using a public 4D lung CT dataset (DIR-Lab; 10 subjects). We test ftIDIR on two held-out datasets: a second public 4D lung CT dataset (POPI; 6 subjects) and an in-house 4D cardiac CT angiography (CCTA) dataset (7 subjects). Our network (0.14 M vs 1.1 M parameters) trains in 41 s per subject on both POPI and CCTA, 29x and 49x faster than Temporal-IDIR. On POPI,
    
[^11]: CyberMaze：为AI智能体自动构建多主机CTF场景

    CyberMaze: Automatically Crafting Multi-Host CTF Scenarios for AI Agents

    [https://arxiv.org/abs/2612.27096](https://arxiv.org/abs/2612.27096)

    该论文提出了CyberMaze框架，能够自动将现有漏洞环境转换为具有可配置拓扑结构和访问依赖关系的多主机CTF挑战场景，用以评估基于LLM的渗透测试智能体在多主机环境中的探索与利用能力。

    

    单目标基准测试对于理解基于大语言模型（LLM）的渗透测试智能体如何在多台主机之间结合探索与利用所提供的洞察有限。我们提出了CyberMaze，一个能够自动将现有易受攻击环境转换为可复用夺旗（CTF）挑战的框架。该框架将这些挑战组装成具有可配置拓扑结构和访问依赖关系的多主机场景，并收集来自智能体及其环境的执行轨迹。我们使用CyberMaze结合DeepSeek V4.1 Flash从50个易受攻击环境中生成了CTF挑战。随后，我们在每次仅改变一个因素的受控场景中，使用相同模型评估了OpenCode。该智能体能够编写脚本以自动化重复的遍历和利用操作，避免陷入循环，并在路径受阻时进行回溯。诱饵主机会增加智能体的探索工作量，而在相应主机可达之前发现凭据可能会阻碍脚本化遍历。

    arXiv:2612.27096v1 Announce Type: new  Abstract: Single-target benchmarks offer limited insight into how LLM-based penetration testing agents combine exploration and exploitation across hosts. We present CyberMaze, a framework that automatically converts existing vulnerable environments into reusable capture-the-flag (CTF) challenges. It assembles them into multi-host scenarios with configurable topologies and access dependencies and collects execution traces from both the agent and its environment. We use CyberMaze with DeepSeek V4.1 Flash to generate CTF challenges from 50 vulnerable environments. We then evaluate OpenCode with the same model in controlled scenarios that vary one factor at a time. The agent writes scripts to automate repetitive traversal and exploitation, avoids cycles, and backtracks when a route is blocked. Decoy hosts increase exploration effort, and discovering credentials before the corresponding hosts are reachable can hinder scripted traversal. To test how wel
    
[^12]: 当加密失效时：自我复制人工智能的信息论遏制

    When Encryption Falls: Information-Theoretic Containment of Self-Replicating AI

    [https://arxiv.org/abs/2612.27093](https://arxiv.org/abs/2612.27093)

    该论文提出三种无需计算复杂度假设的信息论防御机制——网关一次性执行批准、基于秘密比特的命令验证时限以及密钥猜测成功概率上界——即使加密被AI攻破也能遏制自我复制AI的失控传播。

    

    自我复制人工智能的每一个后代都可能继承一种成功攻破防御的方法。有关AI发现椭圆曲线密码学弱点的报道正说明了这一风险，尽管该弱点尚未得到证实。我们计算了三种不依赖计算复杂度假设的防御措施的成本。如果每次程序执行都需要网关单独颁发的一次性批准，那么即使程序拥有无限的计算能力，网关也能限制其执行次数。接收方需要在每个截止期限前获得秘密比特以验证命令。在一个例子中，两小时内6,048比特的盈余可以掩盖第一小时内33,040比特的短缺。在采用均匀分布的密钥、与密钥无关的初始信息、且在成功之前除相同的拒绝外没有任何反馈的条件下，攻击成功的概率不会超过所尝试密钥的比例。假设每次重置都会清除所有进展，且攻击者以恒定速率独立突破层层防御。对于……（摘要原文在此处截断）

    arXiv:2612.27093v1 Announce Type: cross  Abstract: Every descendant of self-replicating artificial intelligence can inherit a successful method of defeating a defense. Reports of an AI-discovered weakness in elliptic-curve cryptography illustrate this risk, although the weakness remains unconfirmed. We calculate the cost of three defenses that require no computational hardness. If every program execution requires a separate, single-use approval from a gate, the gate can limit executions even if programs have unlimited computing power. Receivers need secret bits by each deadline to verify commands. In one example, a two-hour surplus of 6,048 bits hides a first-hour shortage of 33,040 bits. With a uniform secret key, key-independent initial information, and no feedback before success except identical rejections, success probability cannot exceed the fraction of keys tested. Suppose each reset erases all progress and attackers cross successive defenses independently at constant rates. For
    
[^13]: 探索存储系统的自然语言接口

    Exploring Natural Language Interfaces for Storage Systems

    [https://arxiv.org/abs/2612.27088](https://arxiv.org/abs/2612.27088)

    该论文提出了自然语言存储基准（NLSB），通过200个CRUD测试用例系统性地评估存储系统的自然语言接口能否准确传达并正确执行存储语义。

    

    存储系统传统上通过具有明确定义操作语义的结构化API来对外提供服务。随着生成式人工智能（GenAI）日益成为用户交互的中介，用户开始隐性地依赖自然语言请求来存储和管理信息。然而，关于自然语言请求能否传达精确的存储语义、以及这些请求能否被正确执行，目前仍缺乏系统性研究。这促使我们提出自然语言存储基准，用于探索和评估存储系统的自然语言接口。NLSB包含200个合成的创建、读取、更新和删除（CRUD）测试用例。其与具体实现无关的协议用于检验信息能否成功创建和检索、所请求的状态变更能否完成、以及未受影响的信息能否在单次对话内和跨对话场景中得以保留。我们在多个参考实现上开展了全面实验，结果表明可靠的存储……（摘要在此处截断）

    arXiv:2612.27088v1 Announce Type: cross  Abstract: Storage systems traditionally expose structured APIs with explicitly defined operation semantics. As generative AI (GenAI) increasingly mediates user interactions, users implicitly rely on natural language requests to store and manage information. However, systematic studies are lacking on whether natural language requests convey precise storage semantics and whether they can be executed correctly. This motivates us to introduce the Natural Language Storage Benchmark (NLSB) to explore and evaluate natural language interfaces for storage systems. NLSB comprises 200 synthetic Create, Read, Update, and Delete (CRUD) test cases. Its implementation-independent protocol checks successful creation and retrieval of information, requested state changes, and preservation of unaffected information within and across conversations. We conduct comprehensive experiments across multiple reference implementations and demonstrate that reliable storage t
    
[^14]: BrainTRACE v2：在多疾病、纵向脑部MRI上对视觉语言模型与工具使用智能体进行基准测试

    BrainTRACE v2: Benchmarking Vision-Language Models and Tool-Using Agents on Multi-Disease, Longitudinal Brain MRI

    [https://arxiv.org/abs/2612.27086](https://arxiv.org/abs/2612.27086)

    BrainTRACE v2是首个覆盖从初步分诊到事实评分纵向报告的完整脑部MRI临床阅读基准测试，并配套提出了具备18个专业工具和25项临床阅读技能的放射学智能体框架BrainReader。

    

    放射科医生通过在患者多次就诊中进行一系列视觉判断来阅读脑部MRI，并将所见发现综合成书面报告。然而，现有的视觉语言模型（VLM）基准测试只在预先选择的2D切片上提出孤立的问题，而医疗智能体基准测试则将脑部任务局限于肿瘤队列，并且忽略了书面报告。为了弥合这些差距，我们引入了BrainTRACE v2，这是首个评估临床脑部MRI阅读的基准测试，覆盖从初步分诊到基于事实评分的纵向报告的完整流程。BrainTRACE v2由医生共同设计，涵盖18个数据集，将常规临床扫描（包括正常检查）与标注的疾病队列相结合，包含10,262个单步问题和35次多就诊完整阅读。与该基准测试一同，我们提出了BrainReader——一个配备18个专业工具和25项临床阅读技能的放射学智能体框架。我们在2D切片上对同一患者评估相同的前沿模型……

    arXiv:2612.27086v1 Announce Type: cross  Abstract: Radiologists read brain MRIs through a sequence of visual judgments across patient visits and synthesize their findings into a written report. However, existing vision-language model (VLM) benchmarks only ask isolated questions on preselected 2D slices, while medical agent benchmarks restrict brain tasks to tumor cohorts and omit written reports. To bridge these gaps, we introduce BrainTRACE v2, the first benchmark to evaluate clinical brain MRI reading from initial triage to fact-scored longitudinal reports. Co-designed with physicians across 18 datasets, BrainTRACE v2 unites routine clinical scans, including normal studies, with annotated disease cohorts across 10,262 single-step questions and 35 multi-visit complete readings. Alongside the benchmark, we propose BrainReader, a radiology agentic harness with 18 specialist tools and 25 clinical reading skills. Evaluating the same frontier models on the same patients across 2D slices, a
    
[^15]: 语言模型引用的内容与其所说一致吗？来自ViOMuRe的证据——一个用于基于引用问答的越南语基准

    Do Language Models Cite What They Say? Evidence from ViOMuRe, a Vietnamese Benchmark for Citation-Grounded Question Answering

    [https://arxiv.org/abs/2612.27085](https://arxiv.org/abs/2612.27085)

    该论文提出了首个越南语多文档基于引用问答基准ViOMuRe，通过句子级黄金证据标注和无答案放弃机制来检验语言模型的陈述是否真正被其引用支持，并发现现有大语言模型验证器难以捕捉需要跨段落推理的错误。

    

    问答系统越来越多地引用其所阅读的段落，然而很少有资源能够检查每条陈述是否被其所引用的句子所支持，而越南语方面则完全没有此类资源。我们提出了ViOMuRe，据我们所知，这是首个针对多文档基于引用问答的越南语基准。它将每个可回答的问题与句子级黄金证据配对，并包含两种无答案情形，在这些情形中模型应当放弃回答。ViOMuRe包含六个领域中共5,452个由大语言模型生成的条目。所有得分均在188个条目的人工审核黄金集上计算（包括来自53个问题簇的121个可回答条目、29个仅含干扰项条目和38个无上下文条目），其余条目构成用于开发和训练的银标发布集。我们的结果还表明，我们所测试的大语言模型验证器本身不足以处理此类条目，因为它遗漏了大多数需要跨段落推理的错误。

    arXiv:2612.27085v1 Announce Type: cross  Abstract: Question answering systems increasingly cite the passages they read, yet few resources can check whether each statement is supported by the sentences it cites, and none exists for Vietnamese. We present ViOMuRe, to the best of our knowledge the first Vietnamese benchmark for citation-grounded question answering over multiple documents. It pairs every answerable question with sentence-level gold evidence and includes two no-answer regimes, in which the model should abstain. ViOMuRe contains 5,452 LLM-generated items in six domains. All scores are computed on a human-audited gold set of 188 items (121 answerable items from 53 question clusters, 29 distractor-only and 38 no-context items), and the remaining items form a silver release for development and training. Our results also suggest that the LLM verifier we tested is not sufficient on its own for such items, because it missed most errors that require reasoning across passages. Evalu
    
[^16]: 行动以见：面向视觉-语言操控的演化式铰接物体记忆

    Act to See: Evolving Articulated Memory for Vision-Language Manipulation

    [https://arxiv.org/abs/2612.27082](https://arxiv.org/abs/2612.27082)

    提出了Act2See框架，由视觉-语言模型引导，为单臂机器人维护包含物体URDF、任务进展与交互结果的结构化演化记忆，使其能通过交互逐步揭示并更新铰接物体的运动学知识，从而决策探测、操控或停止等后续动作。

    

    arXiv:2612.27082v1 公告类型：cross 摘要：铰接物体的外观并不能完全决定机器人应如何与其交互。一次简短的交互可以揭示物体运动学的一部分信息，但规划后续动作需要在跟踪任务进展和交互结果的同时，保留并更新这些运动学知识。我们提出了Act2See，一个由视觉-语言模型引导的框架，它将这些信息以结构化记忆的形式为单臂机器人进行维护。该记忆包含一个显式的URDF，用于表示物体的几何形状和关节参数，同时还分别记录任务进展和交互结果。任务规划器将此记忆与当前观测相结合，以决定是进行探测以获取更多证据、操控物体，还是停止与当前目标的交互。每次执行的交互都会更新结构化记忆：RGB-D观测和工具中心点轨迹会更新其关节估计，而对齐的…（原文在此处截断）

    arXiv:2612.27082v1 Announce Type: cross  Abstract: An articulated object's appearance does not fully specify how a robot should interact with it. A short interaction can reveal part of the object's kinematics, but planning subsequent actions requires retaining and updating this kinematic knowledge alongside task progress and interaction outcomes. We present Act2See, a vision-language-model-guided framework that maintains this information as structured memory for a single-arm robot. The memory comprises an explicit URDF representing the object's geometry and joint parameters, together with separately recorded task progress and interaction outcomes. A mission planner combines this memory with the current observation to decide whether to probe for additional evidence, manipulate the object, or stop interacting with the current target. Each executed interaction updates the structured memory. RGB-D observations and tool-center-point trajectories update its joint estimates, while aligned dep
    
[^17]: 从行动到智能体：从因果模型构建规范的感知-行动回路

    From Actions to Agents: Constructing canonical percept-action loops from causal models

    [https://arxiv.org/abs/2612.27078](https://arxiv.org/abs/2612.27078)

    该论文提出了一个基于因果模型的框架，在行动优先性、记忆-马尔可夫性和因果一致性三个建模原则指导下，将候选智能体构建为生成所选行动的记忆过程，从而系统地构建和比较不同的智能体-环境表征方案。

    

    以智能体属性来刻画自然系统和人工系统是一项跨学科的挑战。其部分困难在于，即使针对同一个可观测过程，我们将什么视为智能体，可能取决于我们所考虑的组织尺度，以及我们在智能体与环境之间划定边界的位置。因此，我们探讨如何构建和比较不同的智能体-环境表征。我们提出的框架使用因果模型来规定每种表征必须重现的行为，包括可观测过程如何响应干预。在该框架内，建模者通过选择将哪些可观测变量视为行动来划定智能体-环境边界。在三个建模原则——行动优先性、记忆-马尔可夫性和因果一致性——的指导下，我们将每个候选智能体构建为生成所选行动的记忆过程。我们表明，对于一个

    arXiv:2612.27078v1 Announce Type: new  Abstract: Characterizing natural and artificial systems in terms of their agential properties is an interdisciplinary challenge. Part of the difficulty is that, even for the same observable process, what we regard as the agent can depend on the scale of organization we consider and on where we draw the boundary between agent and environment. We therefore ask how alternative agent-environment representations can be constructed and compared. Our proposed framework uses a causal model to specify the behaviour that each representation must reproduce, including how the observable process responds to interventions. Within this framework, the modeller draws the agent-environment boundary by choosing which observable variables to treat as actions. Guided by three modelling principles--action primacy, memory-Markovianity, and causal consistency--we construct every candidate agent as a memory process that generates the selected actions. We show that, for an
    
[^18]: 我们（真的）实现对齐了吗？

    Are we aligned yet?

    [https://arxiv.org/abs/2612.27075](https://arxiv.org/abs/2612.27075)

    本文将脑-LLM对齐研究的主张划分为四个递增强度层次，指出较强的主张缺乏坚实方法论依据——对齐结果易被混淆因素夸大且依赖相似性度量选择、共享机制在受控测试中难以成立——并提出了对齐研究应遵循的设计原则。

    

    大语言模型（LLMs）是首个能够产生开放式、类人语言的人工制品。越来越多研究表明，LLMs的激活模式能够预测人类的神经响应。这些发现日益被视为“LLMs与大脑以相似方式进行计算”的证据。这种推断被一些人称为"LLMorphism"（LLM拟心智论），即一种将流畅语言当作心智证据的启发式思维。本文将脑-LLM对齐研究中的主张划分为强度递增的四个层次——从线性预测性到将LLMs视为认知理论——并证明其中较强的主张建立在薄弱的方法论基础之上。所报告的对齐程度可能被多种混淆因素夸大，且高度依赖于相似性度量的选择。此外，关于共享计算机制的主张在针对性的受控测试中往往无法成立。最后，我们提出了对齐研究在得出结论之前必须满足的设计原则。

    arXiv:2612.27075v1 Announce Type: new  Abstract: Large language models (LLMs) are the first artifacts capable of producing open-ended, human-like language. A growing body of research suggests that their activation patterns can predict human neural responses. These findings are increasingly viewed as evidence that LLMs and brains compute similarly. This inference is called LLMorphism by some, a heuristic in which fluent language is treated as evidence of a mind. Here, we categorize the claims made by brain-LLM alignment studies into four levels of increasing strength, ranging from linear predictivity to LLMs as theories of cognition, and show that the stronger claims rest on weak methodological grounds. Reported alignment can be inflated by various confounds and is highly dependent on the choice of similarity measure. In addition, claims of a shared mechanism tend to fail under targeted, controlled testing. Finally, we present design principles that alignment studies must meet before dr
    
[^19]: Lyncia-o1：通过交互式强化学习学习多会话心理咨询

    Lyncia-o1: Learning Multi-Session Counseling through Interactive Reinforcement Learning

    [https://arxiv.org/abs/2612.27068](https://arxiv.org/abs/2612.27068)

    该论文提出Lyncia-o1，通过构建隐藏状态可演化的模拟来访者并结合渐进式强化学习课程，让模型能够观察自身干预对来访者的长期影响，从而学会超越单轮模仿的多会话中文心理咨询。

    

    在多会话心理咨询中，一次干预会影响来访者在后续会话中的自我披露内容。基于已录制对话的监督微调（SFT）只能让模型模仿单条回复，却无法让它观察到来访者对其自身干预的反应。我们提出了Lyncia-o1，一个在Qwen3-Omni-30B-A3B上结合SFT与交互式强化学习（RL）的中文心理咨询模型。我们构建了一个模拟来访者，其隐藏状态随对话演化并控制其自我披露的内容。我们将该模拟器与咨询师智能体配对，合成用于SFT的多会话对话，并检查其格式、说话人轮替、重复情况以及技能标注。我们的RL课程逐步引入奖励标准、提高来访者难度、延长会话时长，随后再加入动态评分细则。在Omni-PsyBench文本赛道上，Lyncia-o1在两位评审下分别获得7.45分和9.23分，相比之下基线为7.49分和……（摘要截断）

    arXiv:2612.27068v1 Announce Type: new  Abstract: In multi-session counseling, an intervention can shape what a client discloses in later sessions. Supervised fine-tuning (SFT) on recorded dialogues teaches a model to imitate individual replies but gives it no opportunity to observe how clients respond to its own interventions. We introduce Lyncia-o1, a Chinese counseling model that combines SFT with interactive reinforcement learning (RL) on Qwen3-Omni-30B-A3B. We build a simulated client whose hidden state evolves with the conversation and controls what the client discloses. We pair the simulator with a counselor agent to synthesize multi-session dialogues for SFT and check their format, speaker alternation, repetition, and skill annotations. Our RL curriculum progressively introduces reward criteria, increases client difficulty, and extends sessions before adding dynamic rubrics. On the Omni-PsyBench text track, Lyncia-o1 scored 7.45 and 9.23 under two judges, compared with 7.49 and 
    
[^20]: MolmoWeb2：基于强化学习推进开放视觉网络智能体

    MolmoWeb2: Advancing Open Visual Web Agents with Reinforcement Learning

    [https://arxiv.org/abs/2612.27067](https://arxiv.org/abs/2612.27067)

    MolmoWeb2是一个完全开源的视觉网络智能体系列（2B至27B参数），通过在真实网站上进行强化学习训练，其27B模型性能媲美顶级闭源模型，并完整公开了从数据到强化学习的全流程训练细节，最小的2B模型可在消费级硬件上运行。

    

    网络智能体通过直接操作网页浏览器来自动化复杂的在线工作流程。当今最强大的智能体构建于封闭API背后的专有模型之上，而少数开源替代方案并未公布其训练过程的完整细节，使从业者无法清楚了解性能提升的关键因素。为填补这一空白，我们提出了MolmoWeb2，这是一个完全开放的视觉网络智能体系列，涵盖2B、4B、9B和27B参数规模，处于模型规模与性能的帕累托前沿。MolmoWeb2-27B与GPT-6.2 Astra和Fable 5.2具有竞争力，在Online-Mind2Web上达到75.3%的成绩，并在长程Odysseys基准上完美解决了46.0%的任务；而最小的已发布网络智能体MolmoWeb2-2B仅需8GB GPU内存，可在消费级硬件上运行。我们分析了该方案的每个阶段：训练数据、执行框架设计、监督微调（SFT）、强化学习（RL）以及安全性。在真实网站上的强化学习驱动了……

    arXiv:2612.27067v1 Announce Type: new  Abstract: Web agents automate complex online workflows by directly operating a web browser. The strongest agents today are built on proprietary models behind closed APIs, and the few open alternatives do not release the full details of their training procedures, leaving practitioners without a clear picture of what drives performance. To address this gap, we present MolmoWeb2, a family of fully open visual web agents at 2B, 4B, 9B, and 27B parameters that sits on the Pareto frontier of size and performance. MolmoWeb2-27B is competitive with GPT-6.2 Astra and Fable 5.2, reaching 75.3% on Online-Mind2Web and perfectly solving 46.0% of tasks on the long-horizon Odysseys benchmark, while MolmoWeb2-2B, the smallest released web agent, needs 8GB of GPU memory and runs on consumer hardware. We analyze every stage of the recipe: training data, harness design, supervised fine-tuning (SFT), reinforcement learning (RL), and safety. RL on live websites drives
    
[^21]: TrialCopilot：一个利用真实世界数据进行目标试验模拟的智能体AI系统

    TrialCopilot: An agentic AI system for target trial emulation using real-world data

    [https://arxiv.org/abs/2612.27064](https://arxiv.org/abs/2612.27064)

    TrialCopilot是一个由七个专业智能体组成的AI系统，能根据临床问题自动化设计和执行目标试验模拟，将TTE最佳实践转化为可执行方案，同时在本地计算中保护患者数据隐私。

    

    真实世界数据为临床治疗决策的证据生成提供了重要机遇，尤其是在随机对照试验（RCT）不可用或不可行的情况下。然而，将临床问题转化为严谨的目标试验模拟（TTE）仍然是一个复杂且资源密集的过程，需要在研究设计、因果识别和统计分析方面做出审慎决策。在此，我们介绍了TrialCopilot，一个智能体人工智能（AI）系统，它能够在给定指定治疗比较和关注结局的前提下，自动化完成目标试验模拟的设计与执行。TrialCopilot由七个专业化智能体组成，将TTE的既定最佳实践转化为可执行的研究方案，同时允许研究者审查和修改各项决策。所有患者层面的计算均在本地执行以保护数据隐私。我们在两个临床应用中对TrialCopilot进行了评估。

    arXiv:2612.27064v1 Announce Type: new  Abstract: Real-world data offer substantial opportunities to generate evidence for clinical treatment decisions, particularly when randomized controlled trials (RCTs) are unavailable or infeasible. However, translating a clinical question into a rigorous target trial emulation (TTE) remains a complex and resource-intensive process, requiring careful decisions about study design, causal identification, and statistical analysis. Here, we introduce TrialCopilot, an agentic artificial intelligence (AI) system that automates the design and execution of TTEs given a specified treatment comparison and outcome of interest. TrialCopilot consists of seven specialized agents that translate established best practices for TTE into executable study protocols, while allowing investigators to review and revise individual decisions. All patient-level computations are performed locally to protect data privacy. We evaluated TrialCopilot in two clinical applications 
    
[^22]: 通过科学发现开发AI研究系统：以宇宙学波函数为实验室

    Developing AI Research Systems Through Scientific Discovery: The Cosmological Wavefunction as a Laboratory

    [https://arxiv.org/abs/2612.27063](https://arxiv.org/abs/2612.27063)

    该论文以宇宙学波函数为试验场，展示了AI研究团队不仅能在Born-Infeld电动力学等开放式科学问题中产出新成果（如新的双负波函数），还能通过真实的科学探索过程来发展AI研究系统的团队组织方式与科学推理决策能力。

    

    在开放式的科学研究中，问题本身可能是明确定义的，但值得发现的数学结构以及衡量有意义进展的标准却无法预先得知。我们以宇宙学波函数为实验室，探讨了AI研究系统如何追求此类问题，以及科学研究如何反过来帮助开发这些系统。在一项关于Born-Infeld电动力学的探索性研究中，我们通过持续的科学工作发展了AI研究团队的组织方式。该研究产出了一个全新的全多重性“双负”波函数（all-multiplicity two-minus wavefunction），并展示了AI团队如何能够将一个重大的科学问题推进到有意义的完成阶段。随后对宇宙学BCFW递推的研究揭示了一种互补的能力：主智能体（Main Agent）利用通过与研究者持续对话所积累的科学理解，来指导后续的研究决策、修正不成功的路线……（原文在此处截断）

    arXiv:2612.27063v1 Announce Type: cross  Abstract: In open-ended scientific research, the problem may be well defined, while the mathematical structures worth discovering and the criteria for meaningful progress are not known in advance. We explore how AI research systems can pursue such questions, and how scientific investigations can help develop these systems, using cosmological wavefunctions as a laboratory. In an exploratory investigation of Born-Infeld electrodynamics, we developed the organization of AI research teams through ongoing scientific work. The investigation produced a new all-multiplicity two-minus wavefunction and demonstrated how an AI team could carry a substantial scientific problem to meaningful closure. A subsequent investigation of cosmological BCFW recursion revealed a complementary capability: a Main Agent used scientific understanding developed through sustained dialogue with the researcher to guide subsequent research decisions, revise unsuccessful approach
    
[^23]: 安全握手：分层具身系统的双向保障

    Safety Handshakes: Bidirectional Assurances for Hierarchical Embodied Systems

    [https://arxiv.org/abs/2612.27056](https://arxiv.org/abs/2612.27056)

    提出"Safety Handshakes"双层层级架构，通过可执行、可版本化的假设-保证协议和双向跨层机制，将智能体系统的语义安全义务细化为物理可执行约束，从而提升分层具身系统的系统级安全性。

    

    随着智能体具身系统能力的不断增强，由于决策跨越异构的自主性层级，确保安全性变得日益困难。传统的安全机制能够提供基于物理的保证，但难以应对隐式的、依赖上下文的以及动态演化的危害；而智能体推理虽然提供了语义层面的灵活性，却缺乏安全关键执行所需的时间和物理保证。我们检验了跨层协调安全机制相比独立运行相同机制能否提升系统级安全性和安全任务完成率。我们提出"安全握手"（Safety Handshakes），这是一种双层层级架构，通过可执行、可版本化的"假设-保证"协议，为智能体自主栈配备一个平行的安全守护者层级结构进行协调。一种双向跨层协议将语义安全义务细化为物理上可执行的约束。

    arXiv:2612.27056v1 Announce Type: cross  Abstract: As agentic embodied systems grow in capability, ensuring safety becomes increasingly difficult as decisions span heterogeneous layers of autonomy. Conventional safety mechanisms provide physically grounded guarantees but struggle to accommodate implicit, context-dependent, and dynamically evolving hazards, while agentic reasoning offers semantic flexibility without the temporal and physical guarantees required for safety-critical execution. We test whether coordinating safety mechanisms across layers improves system-level safety and safe task completion compared with running the same mechanisms independently. We propose Safety Handshakes, a dual hierarchical architecture that augments an agentic autonomy stack with a parallel hierarchy of safety guardians coordinating through executable, versioned assume--guarantee protocols. A bidirectional cross-layer protocol refines semantic safety obligations into physically enforceable constraint
    
[^24]: 通过重根化Levin树搜索实现更快的搜索与学习

    Search-and-Learn Faster by Rerooting Levin Tree Search

    [https://arxiv.org/abs/2612.27053](https://arxiv.org/abs/2612.27053)

    提出√LTS算法，通过对以每个已访问节点为根的虚拟LTS实例进行时间共享与重根化，首次提供了相对Levin树搜索指数级加速的正式理论保证，并在最坏情况下仍不劣于LTS。

    

    在自举式搜索与学习设定中，算法必须学习利用由已学习策略或启发式函数引导的搜索过程来解决一组尚未解决的问题。在这一设定下，Levin树搜索（LTS）已在魔方、推箱子（Sokoban）、滑块拼图（STP）等具有挑战性的组合优化领域中被证明十分有效。我们提出了√LTS（“root LTS”），这是一种最优优先树搜索算法，它对以每个已访问节点为根的虚拟LTS实例进行时间共享。√LTS借助一个新的可学习组件——重根器——通过隐式分解为“软”子任务，首次给出了相对LTS实现指数级加速的正式理论保证。一个简单的鲁棒性归一化确保√LTS在最坏情况下仍与LTS保持同等竞争力，此外我们还证明√LTS可以在对数因子内模拟任意最优优先搜索顺序。我们推导出了一个凸代理……

    arXiv:2612.27053v1 Announce Type: new  Abstract: In the bootstrap search-and-learn setting, an algorithm must learn to solve a set of unsolved problems using a search procedure guided by learnt policies or heuristics. In this setting, Levin Tree Search (LTS) has proved effective on challenging combinatorial domains such as Rubik's Cube, Sokoban, and the Sliding Tile Puzzle (STP). We propose $\sqrt{\mathrm{LTS}}$ ("root LTS"), a best-first tree search algorithm that performs time sharing over virtual LTS instances rooted at every visited node. $\sqrt{\mathrm{LTS}}$ comes with the first formal guarantee of exponential speedup over LTS via implicit decomposition into 'soft' subtasks, enabled by a new learnable component, the rerooter. A simple robustness normalization ensures $\sqrt{\mathrm{LTS}}$ remains competitive with LTS in the worst case, and we also show that $\sqrt{\mathrm{LTS}}$ can be made to emulate any best-first search order within a logarithmic factor. We derive a convex sur
    
[^25]: HPC调度中作业时长预测的调度器感知评估

    Scheduler-Aware Evaluation of Job Duration Prediction in HPC Scheduling

    [https://arxiv.org/abs/2612.27045](https://arxiv.org/abs/2612.27045)

    本文系统评估了机器学习作业时长预测对HPC调度性能的实际影响，发现预测精度的提升并不必然转化为调度质量的相应改善，其效果强烈依赖于系统负载和调度策略。

    

    作业时长预测在高性能计算（HPC）作业调度中扮演着核心角色，因为许多调度策略依赖于用户提供的时长估计，而这些估计往往不准确。尽管机器学习的最新进展显著提高了时长预测的准确性，但这些改进能否转化为更好的调度性能仍不清楚。在本工作中，我们对预测准确性与调度性能之间的关系进行了系统性研究。我们将多种预测方法集成到常用的调度策略中，并使用来自两个生产级HPC系统的工作负载，在不同负载条件下进行评估。我们的结果表明，预测准确性的提升并不一定能带来相应比例的调度质量提升，且预测质量的影响在很大程度上取决于系统负载和调度策略。此外，在高负载条件下，……

    arXiv:2612.27045v1 Announce Type: cross  Abstract: Job duration prediction plays a central role in High-Performance Computing (HPC) job scheduling, as many scheduling policies rely on user-provided duration estimates that are often inaccurate. Although recent advances in machine learning have substantially improved duration prediction accuracy, whether these improvements translate into better scheduling performance remains unclear.   In this work, we present a systematic study of the relationship between prediction accuracy and scheduling performance. We integrate multiple prediction methods into commonly used scheduling policies and evaluate them using workloads derived from two production HPC systems under varying load conditions.   Our results show that improvements in prediction accuracy do not necessarily yield proportional gains in scheduling quality, and that the impact of prediction quality depends strongly on both system load and scheduling policy. Moreover, under high-load co
    
[^26]: 快速权重外部记忆

    Fast Weight External Memory

    [https://arxiv.org/abs/2612.27029](https://arxiv.org/abs/2612.27029)

    提出通过快速权重编程为预训练语言模型添加外部神经记忆，使固定窗口模型无需测试时梯度即可在长上下文中回忆信息，实现恒定内存的高效推理。

    

    语言模型在训练期间将大量世界知识记忆在其参数中。然而，它们无法形成新的记忆，也无法从经验中持续学习。我们提出一种方法，通过快速权重编程为预训练语言模型增加外部神经记忆。在长上下文基准测试上的实验表明，我们的快速权重记忆使固定窗口语言模型能够在长距离范围内回忆已被逐出的信息，而无需测试时的梯度，从而实现高效且内存占用恒定的推理。代码和权重已在开源平台发布。

    arXiv:2612.27029v1 Announce Type: cross  Abstract: Language models memorize vast amounts of world knowledge in their parameters during training. Yet they cannot form new memories or learn continually from experience. We propose a method for augmenting pretrained language models with an external neural memory via fast weight programming. Experiments on long-context benchmarks show that our fast weight memory allows fixed-window language models to recall evicted information across long horizons without test-time gradients, enabling efficient, constant-memory inference. We openly release our code and weights at https://github.com/sdkyuanpanda/FWEM
    
[^27]: 学习者洞察追踪：可预测未来学习表现的自然语言知识状态

    Learner Insight Tracing: Natural Language Knowledge States that Predict Future Work

    [https://arxiv.org/abs/2612.27012](https://arxiv.org/abs/2612.27012)

    该论文提出了学习者洞察追踪（LIT）框架，通过生成描述学生理解与困难所在的自然语言洞察，并以洞察预测学生未来学习表现的能力作为零样本评估标准，其中循环结构化生成方法表现最佳。

    

    总结学生所理解的内容几乎是教育中每一项任务的核心，然而可靠地自动化这一过程一直是一项重大挑战。大语言模型带来了新的机遇：它们可以摄取丰富的学生学习记录，并生成简洁的自然语言摘要，这些摘要既能被教师理解，又可在不同系统之间迁移使用。但要有效利用这些摘要，就需要一种有原则的方法来衡量其质量。我们提出了学习者洞察追踪（Learner Insight Tracing, LIT），这是一个用于生成简短自然语言洞察的框架，这些洞察描述了学生理解了什么以及在哪些方面存在困难，并支持对这些洞察进行零样本评估。我们通过洞察预测学生未来学习表现的能力来评估其质量，采用对比预测方法来比较非结构化的未来学习表现，而无需依赖对代码或数学推理的精确字符串匹配。我们最优的方法——循环结构化生成——优于许多基线方法。

    arXiv:2612.27012v1 Announce Type: cross  Abstract: Summarizing what a student understands is at the heart of nearly every task in education, yet reliably automating this process has remained a grand challenge. Large language models offer a new opportunity: they can ingest rich records of student work and produce concise natural-language summaries that are interpretable by teachers and transferable across systems. But using these summaries effectively requires a principled way to measure their quality. We introduce Learner Insight Tracing (LIT), a framework for generating short natural-language insights that describe what a student understands and where they are struggling, and for evaluating them zero-shot. We evaluate insights by their ability to predict future student work, using contrastive prediction to compare unstructured future work without relying on exact string matching over code or mathematical reasoning. Our best method, recurrent structured generation, outperforms many bas
    
[^28]: 语义重于结构——论概念嵌入接地的重要性

    Semantics over structure - on the importance of Grounding Concept Embeddings

    [https://arxiv.org/abs/2612.26993](https://arxiv.org/abs/2612.26993)

    本文通过引入保留图统计特性但破坏语义关系的“打乱”版知识图谱作为对照，证明知识图谱嵌入与LLM嵌入之间的几何对齐取决于语义完整性而非图结构本身。

    

    大型语言模型（LLM）通过文本模式隐式地获取世界知识，导致其潜在表示不透明、难以检查且难以编辑。本研究探讨了经过精心策划的知识图谱（KG）能否作为一个受控、可编辑的语义层来为这些模型提供接地。利用通用知识核心（UKC），我们生成知识图谱嵌入，并测试其复现LLM表示中几何结构（如层次正交性）的能力。为了区分真正的语义对齐与单纯的高维伪影，我们引入了UKC的“打乱”版本，该版本在保留图统计特性的同时破坏了语义关系。我们的结果表明，尽管知识图谱嵌入能够成功复现真实和打乱世界的几何属性，但知识图谱嵌入与LLM嵌入之间的对齐取决于语义完整性。

    arXiv:2612.26993v1 Announce Type: new  Abstract: Large Language Models (LLMs) acquire world knowledge implicitly through textual patterns, resulting in latent representations that are opaque, difficult to inspect, and challenging to edit. This work investigates whether curated Knowledge Graphs (KGs) can serve as a controlled, editable semantic layer to ground these models. Using the Universal Knowledge Core (UKC), we generate Knowledge Graph Embeddings (KGEs) and test their ability to replicate the geometric structures, such as hierarchical orthogonality, found in LLM representations. To distinguish between genuine semantic alignment and mere high-dimensional artifacts, we introduce a "scrambled" version of the UKC that preserves graph statistics while destroying semantic relations. Our results demonstrate that while KGEs can successfully recreate the geometric properties of both true and scrambled worlds, the alignment between KGEs and LLM embeddings depends on the semantic integrity 
    
[^29]: 基于可行线性化的组合老虎机近似遗憾研究

    Approximation Regret for Combinatorial Bandits via Feasible Linearizations

    [https://arxiv.org/abs/2612.26992](https://arxiv.org/abs/2612.26992)

    本文提出组合老虎机中的“可行线性化”新概念——用可行组合值的线性函数界定算法相对于最优固定组合 α 倍的遗憾——并证明这类量恰是单个可行动作可无偏估计的量，从而为次模/非线性对抗奖励建立 α-近似遗憾保证。

    

    我们研究组合老虎机问题，其中学习器反复选择一个可行的物品组合（例如拟阵的一个独立集），并观察该组合的一个含噪观测值。奖励是次模的或以其他方式非线性的，且可能以对抗方式变化，因此学习器需要与最优固定组合的 α 比例进行竞争。离线近似算法通常遵循诸如边际增益之类的量，而在约束条件下这些量可能涉及学习器永远无法观察到的不可行组合。我们将一种近似保证称为“可行线性化”：当它用一个线性函数来界定算法与任意固定组合的 α 倍之间的差距时，该线性函数的系数是可行组合值的固定线性组合。对于有限动作集合以及可能为零的奖励，这些量恰好是单个可行选择在 [0,1] 中任意无偏观测下都能无偏估计的量。在有界……

    arXiv:2612.26992v1 Announce Type: cross  Abstract: We study combinatorial bandits in which a learner repeatedly plays a feasible combination of items, such as an independent set of a matroid, and observes one noisy value of it. Rewards are submodular or otherwise nonlinear and may change adversarially, so the learner competes with a fraction $\alpha$ of the best fixed combination. Offline approximation algorithms follow quantities such as marginal gains, which under a constraint can involve infeasible combinations that the learner never observes. We call an approximation guarantee a feasible linearization when it bounds the algorithm's shortfall from $\alpha$ times any fixed combination by a linear function whose coefficients are fixed linear combinations of values of feasible combinations. For a finite set of actions and rewards that may be zero, these are exactly the quantities that one feasible play can estimate without bias under every unbiased observation in $[0,1]$. With bounded 
    
[^30]: 面向不规则多变量时间序列预测的通道划分神经模型

    Channel-Partitioned Neural Models for Irregular Multivariate Time Series Prediction

    [https://arxiv.org/abs/2612.26980](https://arxiv.org/abs/2612.26980)

    该论文提出将不规则采样多变量时间序列预测模型划分为通道共享（CS）和通道划分（CP）两类表示，并通过将四个现有CS模型改造成CP变体，证明显式建模各通道动态及其交互的通道划分（CP）模型在小样本条件下于多个基准数据集上具有更优的预测性能。

    

    预测不规则采样的多变量时间序列（ISMTS）具有挑战性，因为观测数据是异步且稀疏的，并且各个时间序列（通道）可能表现出复杂的时序动态和交互模式。因此，在高维ISMTS上学习准确的预测模型通常需要较大的样本量。这就产生了一个根本性挑战：当样本量有限时，如何可靠地学习ISMTS预测模型？我们通过探索能够显式建模通道特定动态及其交互的结构化ISMTS表示来研究这一问题。据此，我们将现有的ISMTS预测模型分为通道共享和通道划分两类表示，并证明CP模型在多个基准数据集上往往优于CS模型。为了展示通道划分的优势，我们将四个现有的CS模型转换为它们的CP变体。（注：原文摘要在此处截断）

    arXiv:2612.26980v1 Announce Type: cross  Abstract: Forecasting irregularly sampled multivariate time series (ISMTS) is challenging because observations are asynchronous and sparse, and individual time series (channels) may exhibit complex temporal dynamics and interaction patterns. Hence learning accurate prediction models defined upon high dimensional ISMTS may in general require large sample sizes. This creates a fundamental challenge: how can ISMTS prediction models be learned reliably when the sample size is limited? We study this question by exploring structured ISMTS representations that explicitly model channel-specific dynamics and their interactions. Accordingly, we divide existing ISMTS prediction models into channel-shared (CS) and channel-partitioned (CP) representations and show that CP models tend to outperform CS models across multiple benchmark datasets. To show the benefits of channel partitioning, we convert four existing CS models into their CP variants. These CP var
    
[^31]: 相似度加权F1：对象间的相似性如何影响模型评估

    Similarity Weighted F1: How Similarity between Objects Affects Model Evaluation

    [https://arxiv.org/abs/2612.26974](https://arxiv.org/abs/2612.26974)

    本文提出相似度加权F1（SW-F1）评估指标，根据测试项之间的相似度赋予递减权重，有效消除测试集重复数据导致的分数夸大和模型排名偏差问题。

    

    F1分数将每个测试项目视为独立案例。许多测试集包含近似副本或来自训练数据的项目，这些重复项目会夸大分数。用某个模型能正确回答的项目副本填充测试集，也会提升该模型的排名。精确去重只能移除完全相同的副本，而近似重复过滤则需要相似度阈值。相似度加权F1（SW-F1）为每个测试项目赋予一个权重，该权重随测试集中相似项目数量的增加而降低。因此，一个项目与其近似副本共享一票，分数反映的是其背后有效独立案例的数量。SW-F1在合成数据、表格数据和图像数据上通过26个实验进行了评估，预期结果均事先记录。在填充测试的情况下，它在十个表格测试集上消除了受青睐模型53-78%的排名增益，在CIFAR-10上约消除了四分之三。在没有重复项目的测试集上，其排名保持不变。

    arXiv:2612.26974v1 Announce Type: cross  Abstract: F1 score counts every test item as an independent case. Many test sets contain near-copies or items from the training data, and these repeated items inflate the score. Padding a test set with copies of items that one model answers correctly also moves that model up the ranking. Exact deduplication removes identical copies only, and near-duplicate filters need a similarity threshold. Similarity Weighted F1 (SW-F1) gives each test item a weight that decreases with the number of similar items in the test set. An item and its near-copies thus share a single vote, and the score reports the effective number of independent cases behind it. SW-F1 was evaluated in 26 experiments on synthetic, tabular and image data, with expected outcomes recorded in advance. Under padding, it removed 53-78% of the favored model's ranking gain on ten tabular test sets and about three quarters on CIFAR-10. On test sets without repeated items, its rankings remain
    
[^32]: StatValidBench：数据智能体统计结论支持能力的基准测试

    StatValidBench: Benchmarking Statistical Conclusion Support in Data Analysis Agents

    [https://arxiv.org/abs/2612.26972](https://arxiv.org/abs/2612.26972)

    该论文提出StatValidBench基准，通过72个仿真任务和20个公共数据任务直接检验数据分析智能体的结论是否真正由数据支撑，并提出的StatValidAgent工作流将六个模型的答案支持率从74.1%显著提升。

    

    数据分析智能体通常以能否执行代码或完成指定工作流来评估。然而，操作上的成功并不能保证最终的统计结论是在所述研究条件下从数据中合理得出的。我们引入StatValidBench来直接评估这一“情境到结论”的链条。该基准包含72个跨六种统计设置的可控仿真任务（其答案由预先指定的可执行分析重新计算得出），以及20个公共数据任务（其答案由统计专家依据完整任务和可复现的分析记录予以确认）。为应对这一链条问题，StatValidAgent采用了一种具备设计意识、会使用工具的工作流：它重建统计目标、执行分析、记录与决策相关的证据，并在最终定稿前验证证据与答案之间的关联。在仿真任务中对六个模型的实验中，StatValidAgent将答案支持率从320/432（74.1%）显著提升。

    arXiv:2612.26972v1 Announce Type: new  Abstract: Data-analysis agents are often evaluated by whether they execute code or complete a requested workflow. Operational success, however, does not guarantee that the final statistical conclusion follows from the data under the stated study conditions. We introduce StatValidBench to evaluate this context-to-conclusion chain directly. The benchmark pairs 72 controlled simulation tasks across six statistical settings - with answer keys recomputed from prespecified executable analyses - with 20 public-data tasks whose keys are confirmed by statistical experts from complete task and reproducible analysis records. To address this chain, StatValidAgent uses a design-aware, tool-using workflow that reconstructs the statistical target, executes an analysis, records decision-relevant evidence, and verifies the evidence-to-answer link before finalization. Across six models on the simulation tasks, StatValidAgent raises answer support from 320/432 (74.1
    
[^33]: 基于智能体驱动的语义查询计划优化

    Agent-Driven Optimization for Semantic Query Plans

    [https://arxiv.org/abs/2612.26961](https://arxiv.org/abs/2612.26961)

    提出RAPTOR——一种由智能体驱动的语义查询计划优化器，通过迭代探索数据集与计划性能并学习优化权衡，高效找到高性能的查询计划。

    

    语义查询处理引擎使用由大语言模型（LLM）驱动的映射、过滤、连接和聚合算子来查询大型非结构化数据集。这些引擎执行由LLM算子和关系算子构成的树结构，称为语义查询计划。由于计划搜索空间的组合爆炸特性以及各种优化之间复杂的性能权衡，优化这些计划十分困难。当前针对这些计划的优化器效果不佳且效率低下：它们往往无法找到性能最优的计划，且优化开销巨大。为解决这些局限，我们提出了RAPTOR：一种由智能体驱动的查询优化器，它通过迭代探索数据集与计划性能、编写语义查询计划并学习优化权衡，从而高效地找到高性能的计划。与使用预定义算法每次仅应用单一优化的现有优化器不同，我们的智能体驱动框架充分发挥了前沿大语言模型强大的推理能力……

    arXiv:2612.26961v1 Announce Type: cross  Abstract: Semantic query processing engines use LLM-powered maps, filters, joins, and aggregates to query large unstructured datasets. These engines execute trees of LLM-powered and relational operators called semantic query plans. Optimizing these plans is difficult due to the combinatorial nature of the plan search space and the complex performance trade-offs between optimizations. Current optimizers for these plans are ineffective and inefficient: they often fail to find the best-performing plans and have large optimization overheads. To address these limitations, we present RAPTOR: an agent-driven query optimizer that efficiently finds high-performing plans by iteratively exploring the dataset and plan performance, writing semantic query plans, and learning optimization trade-offs. Unlike existing optimizers that use predefined algorithms to apply one optimization at a time, our agent-driven framework fully leverages frontier LLMs' strong re
    
[^34]: 生成式人工智能

    Generative Artificial Intelligence

    [https://arxiv.org/abs/2612.26960](https://arxiv.org/abs/2612.26960)

    本文提出了一个基于构建训练事实、行为证据和机制证据三类证据的哲学评估框架，用以系统分析生成式人工智能（尤其是语言模型）的泛化能力、意义表征与世界模型的本质。

    

    本文献对生成式人工智能进行哲学分析，重点关注语言模型及其变体。我们既不盲目追捧也不全盘否定这些系统，而是依据明确的标准对其进行评估，证据来源于三个方面：关于生成模型如何构建和训练的事实、关于它们在各类任务上能做什么和不能做什么的行为证据，以及关于产生其输出的内部因果结构的机制性证据。在介绍了深度学习和Transformer架构的技术基础之后，我们区分了机械记忆、局部泛化与广泛泛化，并检视了纯行为评估方法的局限性。随后我们转向机制可解释性研究，借鉴哲学中关于分析层次、表征与因果抽象的相关工作，探讨这些证据对于意义与指称、世界模型等问题的启示。

    arXiv:2612.26960v1 Announce Type: cross  Abstract: This Element offers a philosophical analysis of generative artificial intelligence, with a focus on language models and their variants. Rather than meeting these systems with uncritical enthusiasm or blanket dismissal, we evaluate them against explicit criteria, drawing on three sources of evidence: facts about how generative models are built and trained, behavioral evidence about what they can and cannot do across tasks, and mechanistic evidence about the internal causal structures that produce their outputs. After introducing the technical foundations of deep learning and the transformer architecture, we distinguish rote memorization from local and broad generalization and examine the limits of purely behavioral evaluation. We then turn to mechanistic interpretability, drawing on philosophical work on levels of analysis, representation, and causal abstraction, and ask what this evidence implies for meaning and reference, world models
    
[^35]: 并非所有点积都相等：隐藏的MMA算术设计空间驱动跨架构LLM推理差异

    Not All Dot Products Are Equal: The Hidden MMA Arithmetic Design Space Drives Cross-Architecture LLM Inference Gaps

    [https://arxiv.org/abs/2612.26952](https://arxiv.org/abs/2612.26952)

    论文揭示OCP MX规范中留作实现定义的MMA累加微架构是相同MX量化LLM在不同GPU架构上产生确定性推理差异的唯一来源，并通过位精确MMA仿真框架在所有基准上实现了与原生执行的位级一致复现。

    

    同一个经过相同微缩放（MX）浮点格式量化的大语言模型（LLM），在NVIDIA Hopper和Blackwell GPU上会产生不同的推理结果。通过跨架构仿真，我们证明了矩阵乘累加（MMA）累加微架构——在开放计算项目（OCP）MX规范中被留作实现定义的部分——是这些确定性推理分数差异的唯一来源。在不同物理GPU上运行的仿真MMA配置，在所有评估的LLM基准测试中均产生了与原生执行位级完全一致的对数概率。因此，除非明确指定MMA累加微架构，否则低精度推理结果无法在不同GPU平台之间复现。为了隔离并表征这一效应，我们构建了一个位精确的MMA仿真框架，该框架能够在CUDA核心上复现商用MMA单元的内部累加算术。

    arXiv:2612.26952v1 Announce Type: cross  Abstract: The same large language model (LLM), quantized to the same Microscaling (MX) floating-point format, produces different inference results on NVIDIA Hopper and Blackwell GPUs. Using cross-architecture emulation, we demonstrate that the matrix multiply-accumulate (MMA) accumulation microarchitecture alone (all left as implementation-defined in the Open Compute Project (OCP) MX specification) is the sole source of these deterministic inference score discrepancies. Emulated MMA configurations on different physical GPUs produce bit-exact log-probabilities matching native execution across all evaluated LLM benchmarks. Low-precision inference results are therefore not reproducible across GPU platforms unless the MMA accumulation microarchitecture is specified. To isolate and characterize this effect, we construct a bit-accurate MMA emulation framework that reproduces the internal accumulation arithmetic of commercial MMA units on CUDA cores an
    
[^36]: 自信地不合规：基于不确定性的委托式LLM智能体监控的局限性

    Confidently Noncompliant: Limits of Uncertainty-Based Monitoring for Delegated LLM Agents

    [https://arxiv.org/abs/2612.26947](https://arxiv.org/abs/2612.26947)

    研究通过受控委托实验证明，语义熵这一不确定性信号无法检测LLM智能体因间接提示注入而产生的指令偏离行为，在某些模型上甚至低于随机水平，揭示了基于不确定性的智能体监控方法的根本局限。

    

    受委托的LLM智能体代表委托人行事，然而第三方撰写的文本（如商品列表）可能会使其偏离原有目标。对可疑步骤进行标记以供人工审计的监控器是一种基本的安全保障手段，而模型不确定性常被提议作为一种低成本的监控信号。我们测试了在受控委托流程中，工作步骤处的语义熵能否标记出偏离委托人指令的行为：由脚本化的管理者要求LLM工作者选择一家满足三个客户要求的酒店，实验条件分别为明确的指令、不明确的指令，或明确指令加上某一家酒店描述中包含的间接提示注入。在来自两个模型家族和三个任务种子的2,700个工作步骤上（阈值在一半任务上设定，所有结果在另一半任务上报告），语义熵未能在提示注入的情况下标记出偏差行为。对于Qwen2.5-7B，其表现处于随机水平（AUROC为0.49）；对于Llama-3.1-8B，其表现甚至低于随机水平（0.29；相对于干净合规情形为0.35）。

    arXiv:2612.26947v1 Announce Type: new  Abstract: Delegated LLM agents act for a principal, yet text written by third parties, such as a product listing, can redirect them. Monitors that flag suspicious steps for human audit are a basic safeguard, and model uncertainty is often proposed as a cheap signal for them. We test whether semantic entropy at a worker step flags deviations from the principal's instructions in a controlled delegation pipeline: a scripted manager asks an LLM worker to choose a hotel that meets three client requirements, given clear instructions, unclear instructions, or clear instructions plus an indirect prompt injection in one hotel's listing. Across 2,700 worker steps from two model families and three task seeds, with thresholds set on half of the tasks and all results reported on the other half, semantic entropy fails to flag deviations under injection. It is at chance for Qwen2.5-7B (AUROC 0.49) and below chance for Llama-3.1-8B (0.29; 0.35 against clean compl
    
[^37]: EtherWM：面向分钟级机器人世界建模的大型视频模型

    EtherWM: Large Video Models for Minute-Long Robot World Modeling

    [https://arxiv.org/abs/2612.26939](https://arxiv.org/abs/2612.26939)

    EtherWM通过轻量级Motion Tower进行显式状态转移预测并结合可学习的解析流修正，在冻结330亿参数大型视频模型主干的前提下，实现了可持续数分钟的高一致性机器人世界建模，在110秒长时程预测中PSNR显著超越MiniWorld。

    

    将大型视频模型适配到机器人世界建模中，需要动作跟随与交互一致性能够持续保持数分钟。我们提出了EtherWM，它通过显式的状态转移预测和可学习的流修正来适配33B参数的MiniMax-H3模型。一个轻量级的Motion Tower根据视觉历史和执行轨迹预测潜在状态的变化。其与H3干净视频估计之间的转移分歧产生了一种带有可学习强度的解析去噪修正。修正后的流匹配在保持主干网络冻结的同时，联合训练Motion Tower、修正门控和H3适配器。共享的短期参考、长期存档以及生成前缀训练使这一过程能够在自回归片段之间持续进行。在覆盖110秒时长的200个DROID和AgiBot保留测试片段上，EtherWM在最后90-110秒窗口内达到20.2 dB的PSNR，而MiniWorld仅为17.6。在8,654个片段上，跨片段条件下的轨迹准确率达到61.02。

    arXiv:2612.26939v1 Announce Type: cross  Abstract: Adapting large video models to robot world modeling requires action following and interaction consistency to persist over minutes. We present EtherWM, which adapts 33B MiniMax-H3 through explicit transition prediction and learned flow correction. A lightweight Motion Tower forecasts latent state changes from visual history and execution trajectories. Transition disagreement with H3's clean-video estimate yields an analytic denoising correction with learned strength. Corrected flow matching jointly trains the Motion Tower, correction gate, and H3 adapters while keeping the backbone frozen. Shared short-term references, a long-term archive, and generated-prefix training sustain this process across autoregressive chunks. On 200 held-out DROID and AgiBot episodes covering 110 seconds, EtherWM reaches 20.2 dB PSNR in the final 90-110-second window versus 17.6 for MiniWorld. Across 8,654 episodes, Trajectory Accuracy is 61.02 under cross-epi
    
[^38]: 内窥镜成像中局部损坏下的特征级鲁棒性分析

    Feature-Level Robustness Analysis under Localized Corruptions in Endoscopic Imaging

    [https://arxiv.org/abs/2612.26938](https://arxiv.org/abs/2612.26938)

    该论文提出了一个空间感知的特征级鲁棒性分析框架，通过在可控掩码内施加局部损坏并测量区域内外特征漂移，再与线性头的认证特征空间半径对比，为内窥镜图像局部退化的影响提供任务层面的量化评估。

    

    用于内窥镜图像分析的深度学习模型必须应对模糊、噪声和光照不均等退化现象，而这些退化往往只影响画面的局部区域。然而，医学成像领域的鲁棒性基准测试大多对整幅图像施加损坏，且仅报告对任务指标的影响。这类基准无法判断局部退化造成的损害是否取决于其范围或位置、会如何改变预训练骨干网络的表示，以及特征漂移是否大到足以影响任务。我们通过一种空间感知的特征级鲁棒性分析来回答这些问题。首先，我们提出了一个框架，在面积和几何形状可控的掩码内施加合成损坏，并测量损坏区域内部和外部的特征漂移，且无需任何标注。然后，为了给这种漂移提供一个任务层面的尺度，我们将其与线性头的认证特征空间半径进行比较，在该半径范围内不会发生预测的……

    arXiv:2612.26938v1 Announce Type: cross  Abstract: Deep learning models for endoscopic image analysis must cope with degradations such as blur, noise and uneven illumination, which often affect only part of the frame. Robustness benchmarks in medical imaging, however, mostly corrupt the whole image and report only the impact on the task metric. They cannot tell whether the damage from a local degradation depends on its extent or position, how it alters a pretrained backbone's representation, or whether the feature drift is large enough to matter for the task. We address these questions with a spatially aware, feature-level robustness analysis. First, we propose a framework that applies synthetic corruptions within masks of controlled area and geometry and measures the feature drift inside and outside the corrupted region, without annotations. Then, to give this drift a task-level scale, we compare it with the certified feature-space radius of a linear head, within which no prediction c
    
[^39]: 人类大脑图谱塑造大语言模型的心理反应特征

    Human brain maps shape psychological response profiles in LLMs

    [https://arxiv.org/abs/2612.26929](https://arxiv.org/abs/2612.26929)

    该研究证明，通过将大语言模型预测的大脑反应与功能神经影像得到的皮层图谱对齐，人类大脑图谱可以在完全不提供问卷题目或示例答案的情况下，引导模型在抑郁、焦虑等心理问卷上产生相应的作答倾向。

    

    人类大脑图谱能否引导大语言模型回答心理问卷？我们使用一个固定的脑编码器，训练适配器将预测的中性文本大脑反应与源自功能神经影像研究的皮层图谱对齐。在训练过程中，我们没有提供任何问卷题目或示例答案。与抑郁和焦虑相关的图谱均在两份问卷上增加了症状认同度，而在共情问卷上变化很小。抑郁效应在五次独立训练运行中均被观察到。在295个图谱中，图谱之间的相似性与从token概率估计的反应特征相似性相关。在140个符合条件的图谱中，采样得分也显示出类似的关联。这些发现表明，大脑图谱能够在没有显式行为监督的情况下引导问卷得分。

    arXiv:2612.26929v1 Announce Type: cross  Abstract: Can human brain maps guide how a large language model answers psychological questionnaires? Using a fixed brain encoder, we trained adapters to align predicted brain responses to neutral text with cortical maps derived from functional neuroimaging studies. We supplied no questionnaire items or example answers during training. Maps associated with depression and anxiety each increased symptom endorsement on both questionnaires, with little change on an empathy questionnaire. The depression effect was seen across five independent training runs. Across 295 maps, the similarity between maps correlated with the similarity of response profiles estimated from token probabilities. Sampled scores showed a similar association among 140 eligible maps. These findings show that brain maps can steer questionnaire scores without explicit behavioural supervision.
    
[^40]: 没有人再读代码了。是时候回归软件工程了！

    Nobody Reads the Code Anymore. Time for Software Engineering!

    [https://arxiv.org/abs/2612.26924](https://arxiv.org/abs/2612.26924)

    该论文主张对商业和消费类软件应放弃人工守护代码的传统模式，转而按失败代价为剩余风险定价，并提出三种衡量需求债务的方法，以及一种由人类约定软件行为、AI智能体编写和审查代码的拉取请求替代方案。

    

    没有人再读代码了，或者很快就没有人会读了。AI智能体编写代码，其他智能体审查代码，并且在越来越多的团队中，代码在没有人工阅读变更差异（diff）的情况下就直接发布上线。研究者和从业者对此的回应是调整代码审查、治理和质量控制流程，以确保每项变更都有人掌控。我们主张，对于商业软件和消费者软件，是时候放手了：停止守护代码，转而像企业为大多数其他风险定价那样，为剩余风险定价。一项变更需要多少检查，应当取决于其失败会带来多大的损失。如果我们放手，人工代码审查将失去意义；既然由智能体来阅读代码，技术债务需要被重新审视，而需求债务将成为人们能够管理的债务。我们提出了三种衡量需求债务的方法。我们还描述了一种替代拉取请求（pull request）的方案：人们就软件应该做什么达成一致，而由智能体负责编写和审查代码。软件工程……（原文截断）

    arXiv:2612.26924v1 Announce Type: cross  Abstract: Nobody reads the code anymore, or soon nobody will. AI agents write it, other agents review it, and in a growing number of teams it ships without a person reading the diff. Researchers and practitioners respond by adapting code review, governance, and quality control so that a person stays in control of every change. We argue that, for business and consumer software, it is time to let go: stop guarding the code and price the remaining risk, as businesses price most other risks. How much checking a change needs should then depend on what its failure would cost. If we let go, human code review loses its point, technical debt needs a second look now that agents do the reading, and requirements debt becomes the one that people can manage. We propose three ways to measure requirements debt. We also describe an alternative to pull requests, where people agree on what the software should do and agents write and review the code. Software engin
    
[^41]: 密度梯度引导聚类（DGGC）：学习可复用的神经势函数以实现高维空间中的模态寻找

    Density Gradient-Guided Clustering (DGGC): Learning Reusable Neural Potentials for Mode Seeking in High Dimensions

    [https://arxiv.org/abs/2612.26906](https://arxiv.org/abs/2612.26906)

    提出了密度梯度引导聚类（DGGC）方法，通过与高斯参考分布对比估计密度比来学习可复用的对数密度势场，实现无需预设聚类数量的自适应模态寻找，且训练后无需重新训练即可对新样本进行聚类分配。

    

    模态寻找聚类通过沿着密度梯度走向局部密度极大值来识别聚类。然而，在高维空间中估计这些梯度变得极具挑战性，且准确的梯度估计并不一定能保证可靠的聚类恢复。我们提出了密度梯度引导聚类（DGGC），这是一种神经聚类方法，通过与高斯参考分布进行对比密度比估计来重构标量对数密度势场。由此得到的保守得分场能够实现自适应的模态寻找，而无需预先指定聚类数量。训练完成后，DGGC 无需重新训练或访问训练数据即可将新观测分配到现有聚类中。在合成数据集和真实数据集上的大量实验证明了 DGGC 的有效性，在受控比较中，其相比经典的密度梯度估计器具有更好的吸引域恢复能力和更低的计算成本。

    arXiv:2612.26906v1 Announce Type: cross  Abstract: Mode-seeking clustering identifies clusters by following density gradients toward local density maxima. However, estimating these gradients becomes challenging in high-dimensional spaces, and accurate gradient estimation does not necessarily ensure reliable cluster recovery. We introduce Density Gradient-Guided Clustering (DGGC), a neural clustering method that reconstructs a scalar log-density potential through contrastive density-ratio estimation against a Gaussian reference distribution. The resulting conservative score field enables adaptive mode seeking without prescribing the number of clusters. Once trained, DGGC assigns new observations to existing clusters without retraining or accessing the training data. Extensive experiments on synthetic and real-world datasets demonstrate the effectiveness of DGGC, with improved basin recovery and lower computational costs than classical density-gradient estimators in controlled comparison
    
[^42]: ACES：在假设契约约束下利用AI智能体实现查询引擎特化

    ACES: Specializing Query Engines with AI Agents under Assumption Contracts

    [https://arxiv.org/abs/2612.26905](https://arxiv.org/abs/2612.26905)

    ACES是首个采用“假设即规范”范式的AI智能体系统，通过将用户允许的假设显式声明为机器可检查的特化契约，并结合精化验证与见证引导优化，防止查询引擎特化中的过度特化并缓解特化不足。

    

    LLM编码智能体使得无需高成本的人工工程即可生成针对工作负载特化的快速查询引擎成为现实。然而，现有方法将假设隐式化，并盲目信任智能体自行决定这些假设，导致过度特化而危及正确性，或特化不足而错失优化机会。我们提出ACES，这是首个通过“假设即规范”范式来解决该问题的智能体系统，该范式将用户允许的假设显式地声明为特化契约的一部分。为支持这一范式，我们设计了一个抽象关系假设模型，将数据属性表达为机器可检查的谓词，使ACES能够结合基于精化的验证与见证引导的优化，从而防止过度特化并缓解特化不足。在五个前沿LLM上的TPC-H测试中，ACES生成的引擎能够正确利用67.9%–85.8%的假设，而基线方法至多只能……

    arXiv:2612.26905v1 Announce Type: cross  Abstract: LLM coding agents have made it practical to generate fast workload-specialized query engines without high-cost manual engineering. Yet existing approaches leave assumptions implicit and blindly trust the agent to decide them, leading to over-specialization that risks correctness and under-specialization that misses optimizations. We introduce ACES, the first agent system to address this problem through an assumptions as specification paradigm that states user-permitted assumptions explicitly as part of a specialization contract. To support this paradigm, we design an abstract relational assumption model that expresses data properties as machine-checkable predicates, enabling ACES to combine refinement-based verification and witness-guided optimization to prevent over-specialization and mitigate under-specialization. On TPC-H across five frontier LLMs, ACES generates engines that correctly exploit 67.9%-85.8% of assumptions versus at mo
    
[^43]: 再次提问的代价：当多余问题累积用户恼怒时AI助手的最优澄清策略

    The Price of Asking Again: Optimal Clarification by AI Assistants When Unneeded Questions Accumulate Annoyance

    [https://arxiv.org/abs/2612.26901](https://arxiv.org/abs/2612.26901)

    该论文首次将“多余澄清提问会累积用户恼怒、且恼怒随时间恢复并抬高后续提问成本”建模为带不完善歧义检测器的马尔可夫决策过程，证明最优澄清规则等于静态信息价值规则加上一个状态依赖的“未来恼怒定价”，并刻画了静态规则何时够用、检测器误校准的闭式代价，以及学习型助手因被锁定而从不提问、从不学习的风险条件。

    

    面对一个不明确的请求，AI助手可以选择提出澄清问题，或者基于假设直接行动。已发表的经验规则将答案的价值与每个问题的固定成本进行权衡。我们让这一成本依赖于历史：多余的问题会提升一个“用户恼怒”状态，该状态随时间恢复，并使后续提问的代价更高。我们构建了一个带有不完善歧义检测器的马尔可夫决策过程，并证明最优规则是静态信息价值规则再加上一个依赖于状态的、对未来恼怒的“定价”。我们给出了任何其他规则的精确损失；证明了当所有问题引起同等恼怒或恢复较快时，提问阈值会随恼怒程度上升；给出了静态规则已经足够时的显式条件；并在问题成本恒定时，以闭式形式为误校准检测器的代价定价。一个需要学习未知用户容忍度的助手可能被“锁定”——从不提问，也从不学习；我们给出了一个充要条件……（原文在此处截断）

    arXiv:2612.26901v1 Announce Type: new  Abstract: An AI assistant given an underspecified request can ask a clarifying question or act on an assumption. Published rules weigh the value of the answer against a fixed cost per question. We let that cost depend on history: unneeded questions raise a user-annoyance state, which recovers over time and makes later questions costlier. We formulate a Markov decision process with an imperfect ambiguity detector and prove that the optimal rule is the static value-of-information rule plus a state-dependent price of future annoyance. We give the exact loss of any other rule, show that thresholds rise with annoyance when all questions annoy equally or recovery is fast, give an explicit condition under which the static rule suffices, and price a miscalibrated detector in closed form when the cost of a question is constant. An assistant that learns an unknown user tolerance can be locked out, never asking, never learning; we give a necessary and suffic
    
[^44]: 从运动空间到感知空间：面向文本到动作生成的渲染域强化学习

    From Motion Space to Perception Space: Rendering-Domain Reinforcement Learning for Text-to-Motion Generation

    [https://arxiv.org/abs/2612.26893](https://arxiv.org/abs/2612.26893)

    该论文提出了一种感知引导的后训练框架，将生成的动作渲染为视频，并利用视频模型构建融合物理合理性、时间连贯性、视觉真实感和文本-动作一致性的感知空间奖励，通过强化学习优化文本到动作生成，弥合了3D运动空间监督与渲染动作感知质量之间的偏差。

    

    人体动作生成旨在合成既物理自然又与文本条件一致的动作。尽管近期基于扩散模型的方法取得了令人瞩目的成果，但其目标主要是在3D运动空间中通过重构或分布匹配来定义的，仅提供间接监督，这可能与渲染后动作的感知质量不一致。在本工作中，我们提出了一种感知引导的后训练框架，通过来自渲染视频的感知反馈来优化动作生成。给定一个生成的动作序列，我们将其渲染为视频，并利用具有丰富视觉先验的视频模型来评估超出局部姿态或帧级标准的动作质量。我们进一步引入了一个感知空间奖励，它综合了物理合理性、时间连贯性、视觉真实感和文本-动作一致性，为细化生成动作提供全面的反馈。

    arXiv:2612.26893v1 Announce Type: cross  Abstract: Human motion generation aims to synthesize motions that are both physically natural and consistent with textual conditions. Although recent diffusion-based approaches achieve promising results, their objectives are mainly defined in the 3D motion space through reconstruction or distribution matching, providing only indirect supervision that may be misaligned with the perceptual quality of rendered motions. In this work, we propose a perception-guided post-training framework that optimizes motion generation through perceptual feedback from rendered videos. Given a generated motion sequence, we render it into a video and leverage video models with rich visual priors to evaluate motion quality beyond local pose- or frame-level criteria. We further introduce a perception-space reward that integrates physical plausibility, temporal coherence, visual realism, and text--motion consistency, providing comprehensive feedback for refining the gen
    
[^45]: ReValue：在预测市场中押注对抗多数派以减少从众效应并提升多智能体推理

    ReValue: Betting Against the Majority in Prediction Markets Reduces Conformity and Improves Multi-Agent Reasoning

    [https://arxiv.org/abs/2612.26870](https://arxiv.org/abs/2612.26870)

    受预测市场启发，ReValue 让多个 LLM 智能体对候选答案进行押注，使押注少数派正确答案的收益最高，从而减少从众效应，在七个基准测试上超越了多数投票和讨论等基线方法。

    

    多智能体推理通常通过投票或讨论来聚合多个大型语言模型（LLM）智能体的答案。然而，这两种方法都存在特定局限，尤其是在困难问题上。多数投票选择出现频率最高的答案，因此会丢弃不属于多数派的正确答案。讨论则让智能体阅读彼此的解答以达成共识，但智能体往往会盲目顺从多数派，而不顾其正确与否。受预测市场的启发——这是一种人类制度，其中押注反对错误的多数派是最有利可图的行为——我们提出了 ReValue，这是一个无需训练的框架，让智能体对候选答案进行押注。ReValue 开设了一个市场，其价格跟随每个答案出现的频率，因此少数派答案价格低廉，并且在正确时收益最高。在三个开放权重模型上的七个基准测试实验表明，ReValue 优于单模型和多智能体基线方法。

    arXiv:2612.26870v1 Announce Type: cross  Abstract: Multi-agent reasoning often aggregates the answers from several large language model (LLM) agents by voting or by discussion. However, they both have specific limitations, especially on hard problems. Majority voting selects the most frequent answer, so it discards correct answers that are not in the majority. Discussion lets agents read each other's solutions to reach a consensus, but agents tend to conform to the majority regardless of its correctness. Motivated by prediction markets, a human institution in which betting against a wrong majority is the most profitable action, we propose ReValue, a training-free framework in which agents bet on candidate answers. ReValue opens a market whose prices follow how often each answer appears, so that minority answers are cheap and pay the most when they are correct. Experiments on seven benchmarks with three open-weight models show that ReValue outperforms single-model and multi-agent baseli
    
[^46]: 通过Gadget游戏研究数学推理

    Studying Mathematical Reasoning through the Gadget Game

    [https://arxiv.org/abs/2612.26859](https://arxiv.org/abs/2612.26859)

    该论文介绍了一款名为Gadget游戏的新型益智游戏，作为研究数学推理的受控实验环境，并证明半群字问题的任何实例都可编码为游戏关卡，使其原则上能够表达任何形式化数学陈述。

    

    数学家们经常为困难问题想出多步骤的解决方案，表述中间命题，决定尝试证明哪些命题，并判断何时开始、停止或重新回到某个问题。虽然这些认知能力对专家数学推理至关重要，但它们并不局限于受过大量数学训练的人群。是什么驱动了人们（以及机器）在广泛的数学经验范围内产生这些及类似的认知过程？研究数学推理具有挑战性，部分原因是缺乏引人入胜且受控的研究环境。为此，我们引入了一款新游戏——Gadget游戏（装置游戏）。作为概念验证，我们证明了半群字问题的任何实例都可以被编码为一个游戏关卡，因此该游戏原则上可以表达任何形式化陈述。然而在实践中，我们通过手动翻译数学陈述来创建关卡，由此产生的谜题……

    arXiv:2612.26859v1 Announce Type: new  Abstract: Mathematicians regularly come up with multi-step solutions to difficult problems, formulating intermediate statements, deciding which ones to attempt to prove, and judging when to start, stop, or come back to a question. While critical to expert mathematical reasoning, such cognitive feats are not restricted to those with substantial mathematical training. What drives these and similar cognitive processes in people (and machines) across a broad range of mathematical experience? Studying mathematical reasoning is challenging, in part because of a lack of engaging yet controlled environments in which to do so. We introduce a new game -- the Gadget Game -- for this purpose. As a proof of concept, we show that any instance of the semigroup word problem can be encoded as a level, so the game can in principle express any formal statement. In practice, however, we create levels by manually translating mathematical statements; the resulting puzz
    
[^47]: 权重空间响应预言机：将程序均衡从代码推广到神经权重

    Weight-Space Response Oracles: Generalizing Program Equilibrium from Code to Neural Weights

    [https://arxiv.org/abs/2612.26840](https://arxiv.org/abs/2612.26840)

    该论文提出“权重即策略”范式与权重空间响应预言机（WSRO），将程序均衡从可检查的符号代码推广到神经权重，并通过函数均衡框架表明只有表示不变的检查才能在多对一承诺下维持合作。

    

    动作层面的均衡常常使自利智能体陷入低效的结果，而在每一步都查询大语言模型（LLM）则以重复推理的代价继承了这些激励。正如“代码即策略”与程序均衡那样，承诺提交可检查的程序可以在赛前检查下维持合作，而无需每步调用模型；然而符号代码会变得臃肿笨重、难以泛化到未见过的状态，且不易直接进行数值优化。我们提出“权重即策略”，让智能体承诺提交神经架构与参数，并引入权重空间响应预言机，针对公开披露的对手混合策略来合成和编辑神经策略。为分析多对一的承诺，我们的函数均衡框架将每个提交所执行的策略与一个显式的读取器配对：除非检查是表示不变的，否则功能上等价的编码仍可能引发策略性偏离。（原文摘要在此处截断）

    arXiv:2612.26840v1 Announce Type: cross  Abstract: Action-level equilibria often trap self-interested agents in inefficient outcomes, and querying a large language model (LLM) at every step inherits these incentives at repeated inference cost. Committing to inspectable programs, as in Code as Policy and program equilibrium, sustains cooperation via pre-play inspection without per-step model calls, yet symbolic code grows unwieldy, generalizes poorly to unseen states, and resists direct numerical optimization. We propose Weights as Policy, where agents commit to neural architectures and parameters, and introduce Weight-Space Response Oracles (WSRO) to synthesize and edit neural policies against disclosed opponent mixtures. To analyze many-to-one commitments, our Function Equilibrium framework pairs each submission's executed policy with an explicit reader: functionally identical encodings can still trigger strategic deviations unless inspection is representation-invariant. Restricting t
    
[^48]: 从通用到特定的知识迁移：面向轻量级RGB-T视觉语言模型的模态感知在线策略蒸馏

    General-to-Specific Knowledge Transfer: Modality-Aware On-Policy Distillation for Compact RGB-T Vision-Language Models

    [https://arxiv.org/abs/2612.26839](https://arxiv.org/abs/2612.26839)

    该论文提出了模态感知在线策略蒸馏（MA-OPD）方法，通过模态特定蒸馏（MSD）选择性迁移可靠的单模态知识、跨模态交互蒸馏（CID）对齐跨模态交互，从而将大型RGB-T视觉语言模型的能力高效迁移至轻量级学生模型，解决了教师在多模态输入下性能下降及传统蒸馏无法保留模态贡献与跨模态交互的问题。

    

    RGB图像和热红外（TIR）图像为视觉语言理解提供了互补的视觉证据，然而在资源受限的平台上部署大型RGB-T模型仍然具有挑战性。在线策略蒸馏（OPD）提供了一种将其能力迁移到轻量级学生模型的有效途径，但它面临两个挑战：教师在处理成对的RGB-T输入时可能表现不如使用单一模态时的情况，而传统的OPD仅对齐联合预测，未能显式保留模态特定的贡献或跨模态交互。为解决这些挑战，我们提出了模态感知在线策略蒸馏（MA-OPD），在不同条件下评估同一学生模型生成的响应。具体而言，模态特定蒸馏（MSD）估计模态可靠性，以选择性地迁移可靠的模态特定知识，而跨模态交互蒸馏（CID）则分离并对齐跨模态……

    arXiv:2612.26839v1 Announce Type: cross  Abstract: RGB and thermal infrared (TIR) images provide complementary visual evidence for vision-language understanding, yet deploying large RGB-T models on resource-constrained platforms remains challenging. On-policy distillation (OPD) offers a promising way to transfer their capabilities to compact students, but it faces two challenges: a teacher may perform worse with paired RGB-T inputs than with a single modality, while conventional OPD aligns only joint predictions and does not explicitly preserve modality-specific contributions or cross-modal interactions. To address these challenges, we propose Modality-Aware On-Policy Distillation (MA-OPD), evaluating the same student-generated response under different conditions. Specifically, Modality-Specific Distillation (MSD) estimates modality reliability to selectively transfer reliable modality-specific knowledge, while Cross-modal Interaction Distillation (CID) isolates and aligns cross-modal 
    
[^49]: 迈向医学世界模型：架构、路线图与最终目标

    Towards a medical world model: architecture, roadmap and endgame

    [https://arxiv.org/abs/2612.26808](https://arxiv.org/abs/2612.26808)

    本文提出医学世界模型的三层架构（交互层、结构层、动态层），将医学数十年的模拟传统与世界模型最新进展相结合，为医疗AI智能体提供一个可安全学习行动后果的模拟环境。

    

    人工智能系统如今已能够解读医学图像、通过对话采集病史，并越来越多地充当智能体。为了从自身行动的后果中学习，这些智能体需要一个能够模拟这些后果的环境。然而患者诊疗几乎不提供试错学习的空间。医学几十年来一直利用模拟手段来练习接诊、演练操作，并研究患者对治疗的反应；同时，医学还将其知识组织为实践、形态与功能三个维度。我们提出，医学的模拟器传统与这种知识划分方式，结合世界模型领域的最新进展，共同定义了医学世界模型的架构。该架构包含与知识划分相对应的三个层次：用于接诊与操作训练的交互层、用于解剖形态的结构层，以及用于生理学与健康和疾病随时间演变过程的动态层。每一层都要接受相应学科标准的检验。

    arXiv:2612.26808v1 Announce Type: new  Abstract: Artificial intelligence (AI) systems can now interpret medical images, take a patient history through dialogue and, increasingly, act as agents. To learn from the consequences of their actions, these agents need an environment that can simulate those consequences. Patient care offers little room for learning by trial and error. Medicine has used simulation for decades to practice encounters, rehearse procedures and study how patients respond to treatment. It also organizes its knowledge into practice, form and function. We argue that medicine's simulators and this division of its knowledge, combined with recent advances in world models, define the architecture of a medical world model. It has three layers that follow this division: an interactive layer for encounters and procedures, a structural layer for anatomy, and a dynamic layer for physiology and the course of health and disease over time. Each layer is checked against the discipli
    
[^50]: DuplexGUI：面向GUI智能体的全双工交互基准测试

    DuplexGUI: Benchmarking Full-Duplex Interaction for GUI Agents

    [https://arxiv.org/abs/2612.26760](https://arxiv.org/abs/2612.26760)

    提出DuplexGUI基准，首次在全双工交互场景下评估GUI智能体的响应性、主动性和任务协调能力，覆盖Web、移动和桌面三大环境。

    

    尽管在视觉定位和多步任务执行方面取得了进展，GUI智能体通常是在预先指定的任务要求下进行评估，且这些要求在整个执行过程中保持不变。而在实际应用中，用户意图和界面状态会在执行过程中持续演变，这需要双向交互：新的用户反馈引导后续动作，GUI观察结果则提示何时需要澄清或干预。我们提出了DuplexGUI，一个面向全双工GUI交互的基准测试，其中双向通信与任务执行并发进行。DuplexGUI通过五项任务评估GUI智能体在Web、移动和桌面环境中的响应性、主动性和任务协调能力。该基准包含2,831个固定交互实例，并辅以模型特定的协调情景。它将交互决策与执行结果分离，在配对环境中评估干预的必要性，并检验智能体是否能够预先……

    arXiv:2612.26760v1 Announce Type: new  Abstract: Despite advances in visual grounding and multi-step task execution, GUI agents are commonly evaluated under pre-specified task requirements that remain fixed throughout execution. In practice, user intent and interface states continue to evolve during execution, requiring bidirectional interaction in which new user feedback guides subsequent actions and GUI observations inform clarification or intervention. We introduce DuplexGUI, a benchmark for full-duplex GUI interaction, where bidirectional communication proceeds concurrently with task execution. DuplexGUI evaluates responsiveness, proactivity, and task coordination across web, mobile, and desktop environments through five tasks. It comprises 2,831 fixed interaction instances, supplemented by model-specific coordination episodes. The benchmark separates interaction decisions from execution outcomes, assesses the need for intervention in paired contexts, and checks whether agents pres
    
[^51]: 基于电子邮件的海洋数据科学智能体

    An Email-Based Marine Data-Science Agent

    [https://arxiv.org/abs/2612.26727](https://arxiv.org/abs/2612.26727)

    该研究开发了一个通过普通电子邮件即可使用的海洋数据科学智能体，其在沙箱中运行并返回可复现性包与经审查的报告，通过七周试点验证了开放海洋数据可作为低风险LLM智能体应用的试验平台。

    

    基于大语言模型（LLM）构建的智能体能够查找数据、编写并运行代码、生成图表和报告，但人们对其数据安全性、知识产权以及结果正确性存在担忧。开放的海洋数据可以避免其中一些顾虑，因此可能提供一个低风险的试验平台。本文报告了一项为期七周的海洋数据科学智能体试点研究，研究人员通过普通电子邮件使用该智能体，重点关注其技术架构及实际使用情况。我们选择电子邮件是因为每位潜在用户无需安装任何软件、无需额外支持即可使用。在精选技能的引导下，该智能体在沙箱环境中工作，返回文件、包含代码和数据来源的可复现性包，并在完成较大规模分析后，生成经过审查智能体核验的PDF报告。收发的电子邮件均通过自动检查。18名经过挑选和培训的用户（其中包括开发者）在65个会话中发送了144个请求……

    arXiv:2612.26727v1 Announce Type: new  Abstract: Agents built on large language models (LLMs) can find data, write and run code, and produce figures and reports, but there are concerns about data security, intellectual property, and the correctness of the results. Open marine data avoid some of these concerns and hence may offer a low-risk testbed. Here we report on a seven-week pilot of a marine data-science agent that researchers used by plain email, with a focus on the technical setup and its use in practice. We chose email because every prospective user can use it without installing anything and without further support. Guided by curated skills, the agent works in a sandbox and returns files, a reproducibility pack (repro pack) with the code and data sources, and, after larger analyses, a PDF report checked by a review agent. Incoming and outgoing emails pass automatic checks. The 18 users, who were selected and briefed and who included the developers, sent 144 requests in 65 sessi
    
[^52]: Remask to Repair：面向扩散与自回归模型的高效测试门控“先编辑后重写”代码修复方法

    Remask to Repair: Efficient Test-Gated Edit-First Code Repair for Diffusion and Autoregressive Models

    [https://arxiv.org/abs/2612.26721](https://arxiv.org/abs/2612.26721)

    RtR 提出了一种测试门控的“先编辑后重写”代码修复级联方法，利用掩码扩散语言模型自身的掩码重建定位可疑代码行并用自学习的填充器修复，在 HumanEvalFix 上以不到一半的前向计算量将修复率从 58.5% 提升到 69.7%。

    

    代码修复既可以编辑可疑的代码行，也可以重写整个函数。我们提出了 Remask to Repair（RtR），一种基于测试门控的修复算子级联方法：它优先编辑最可疑的代码行，只有当没有任何编辑能通过可见测试时才进行重写。一项精确的分解分析揭示了该方法何时优于重写：即在同一批 bug 上，被接受的编辑比重写更经常是正确的时候。该策略天然适配掩码扩散语言模型（DLM），在其中定位、编辑和书写代码是同一个掩码预测操作。我们利用 DLM 自身的掩码重建来定位可疑代码行，并用一个从其自身正确程序中的 bug 学习而来的、不受长度限制的填充器来填充这些行——这是一种无需人工修复标注的自我改进步骤。在 HumanEvalFix（隐藏测试）上，使用 LLaDA 代码模型的 RtR 以 9.9 次顺序前向传播修复了 69.7% 的 bug（三个填充器随机种子的平均值），而测试门控重写方法仅达到 58.5% 的修复率且需要 22.2 次前向传播，RtR 是最佳的 DLM 代码修复方法。

    arXiv:2612.26721v1 Announce Type: cross  Abstract: Code repair can edit suspicious lines or rewrite the whole function. We introduce Remask to Repair (RtR), a test-gated cascade over repair operators: it edits the most suspicious lines first and rewrites only when no edit passes the visible tests. An exact decomposition shows when this beats rewriting: when accepted edits are more often right than the rewrite on the same bugs. The policy is native to masked diffusion language models (DLMs), where locating, editing and writing code are one masked-prediction operation. We locate suspicious lines by the DLM's own masked reconstruction and fill them with a length-free filler learned from bugs in its own correct programs, a self-improvement step that needs no human repairs. On HumanEvalFix (hidden tests), RtR repairs 69.7% of bugs at 9.9 sequential forwards with a LLaDA code model (mean of three filler seeds), against 58.5% at 22.2 for test-gated rewriting, and is the best DLM repair method
    
[^53]: AuraWorld：一个用于自进化“代码到世界”的智能体框架

    AuraWorld: An Agent Harness for Self-Evolving Code to World

    [https://arxiv.org/abs/2612.26709](https://arxiv.org/abs/2612.26709)

    AuraWorld提出了一个自进化代码世界模型的智能体框架，让智能体以编码与审查能力为核心，为每个世界优化专用渲染器并迭代训练轻量级世界专属适配器，从而持续提升视频扩散模型渲染代码定义世界的真实度。

    

    在代码驱动的世界模型中，编程智能体将一个世界编写为可执行程序，其粗糙的代理视频引导视频扩散模型生成逼真的观察结果。作为这个世界的创造者，智能体应当负责观察它、修改它，并使其日益逼真、忠实于其预期设计。我们提出了AuraWorld，这是一个用于自进化代码世界模型的智能体框架，其中智能体利用其编码与审查能力持续改进渲染代码定义世界的视频扩散模型。具体而言，该框架将智能体置于世界创造的中心，为每个世界优化一个专用渲染器，使渲染器能够适应智能体的想象力。从单张参考图像出发，智能体首先构建一个带有经过验证的任务代理的可执行世界，然后在迭代轮次中训练一个轻量级的世界专属适配器。在每一轮中，当前渲染……（原文摘要在此处被截断）

    arXiv:2612.26709v1 Announce Type: cross  Abstract: In code-driven world models, coding agents author a world as an executable program whose coarse proxy videos guide a video diffusion model toward realistic observations. As the creator of this world, the agent should be responsible for observing it, revising it, and making it increasingly realistic and faithful to its intended design. We introduce AuraWorld, an agent harness for self-evolving code world models in which agents leverage their coding and review capabilities to continually improve the video diffusion model that renders code-defined worlds. Specifically, placing the agent at the center of world creation, our harness optimizes a dedicated renderer for each world so that the renderer adapts to the agent's imagination. Starting from a single reference image, agents first build an executable world with validated task proxies, then train a lightweight world-specific adapter over iterative rounds. In each round, the current rende
    
[^54]: Audio-Compass：面向音频-文本语义对齐的无参考分组件评估器

    Audio-Compass: Reference-free Component-wise Evaluator for Audio-Text Semantic Alignment

    [https://arxiv.org/abs/2612.26688](https://arxiv.org/abs/2612.26688)

    提出了Audio-Compass——一个30B参数的无参考音频评判模型，可对音频-文本语义对齐进行声音事件、声源、声学属性和时间关系的组件级评分，并通过感知-推理级联构建了包含10.5万条细粒度评估的Compass-105k训练数据集。

    

    现有的音频-文本评估指标往往侧重于发生了哪些声音，而对声音听起来的效果以及它们随时间推移的关联评估不足。我们提出Audio-Compass，一个30B参数的无参考音频评判模型，它能为声音事件、声源、声学属性和时间关系生成整体及分组件的评分，并提供关于匹配、缺失和错误信息的结构化依据说明。为训练Audio-Compass，我们构建了Compass-105k数据集，其中包含对1.75万个音频片段的10.5万条细粒度字幕评估。我们的感知-推理级联方法将选定的音频-语言模型生成的描述整合为高质量合成参考，GPT-5-mini据此对候选字幕进行评估，生成评分和解释作为训练目标。在该监督数据上微调后，Audio-Compass在推理阶段无需参考即可直接评估音频-文本对齐。我们在BRACE、RELATE等基准上对Audio-Compass进行了评估。

    arXiv:2612.26688v1 Announce Type: cross  Abstract: Existing audio-text evaluation metrics tend to emphasize what sounds occur, while insufficiently assessing how they sound and how they relate over time. We introduce Audio-Compass, a 30B reference-free audio judge that produces overall and component-wise scores for sound events, sources, acoustic attributes, and temporal relations, along with structured rationales of matched, missing, and incorrect information. To train Audio-Compass, we construct Compass-105k with 105k fine-grained caption evaluations over 17.5k audio clips. Our perception-reasoning cascade consolidates descriptions from selected audio-language models into high-quality synthetic references, against which GPT-5-mini evaluates candidate captions to generate scores and explanations as training targets. Fine-tuned on this supervision, Audio-Compass evaluates audio-text alignment directly without references at inference time. We evaluate Audio-Compass across BRACE, RELATE,
    
[^55]: 上下文即动作：面向时间序列世界模型的可组合语言干预

    Context as Action: Composable Language Interventions for Time-Series World Models

    [https://arxiv.org/abs/2612.26681](https://arxiv.org/abs/2612.26681)

    该论文提出将文本干预视为对时间序列潜在世界模型施加的“动作”而非输入特征，构建了两阶段JEPA世界模型，并发现其相对传统融合方法的优势会随组合干预数量的增加而增长的组合规律。

    

    多模态时间序列预测器通常将文本上下文作为一种输入特征融合进序列表示中。当文本描述的是一种干预（如计划停机、价格上限或政策冲击）时，我们认为它应当作用于一个潜在世界模型，就像动作在基于模型的控制中所发挥的作用一样。我们构建了一个两阶段的 JEPA 世界模型，其预测器在因果时间线上接收带有外部提供的起始时间戳的文本事件，且仅从每个事件的起始时刻开始影响预测。在参数、数据和训练预算均匹配的条件下，我们在合成因果基准SynthCW 以及 RealCW 上，将这种“驱动式”接口与一次性交叉注意力和拼接式融合方法进行比较；RealCW 是一个新增的半合成基准，它将具有精确真实效应的语言干预注入到真实序列中。我们的主要发现是一条组合规律：对于单个事件，其优势较小，但会随着组合干预数量的增加而不断增长。

    arXiv:2612.26681v1 Announce Type: cross  Abstract: Multimodal time-series forecasters typically fuse text context into a series representation as an input feature. When text describes an intervention (such as a scheduled outage, price cap, or policy shock), we argue it should instead act on a latent world model, just as actions do in model-based control. We build a two-stage JEPA world model whose predictor receives text events with externally provided onset timestamps on a causal timeline, affecting predictions only from each event's onset onward. At matched parameters, data, and training budget, we compare this actuation interface against one-shot cross-attention and concatenation fusion on our synthetic causal benchmark (SynthCW) and RealCW, a new semi-synthetic benchmark injecting language interventions with exact ground-truth effects into real series. Our main finding is a composition law: the advantage is small for a single event, but grows with the number of composed interventio
    
[^56]: SciProgramBench：编程智能体能否从零重建科学软件？

    SciProgramBench: Can Coding Agents Rebuild Scientific Software from Scratch?

    [https://arxiv.org/abs/2612.26678](https://arxiv.org/abs/2612.26678)

    该论文提出 SciProgramBench 基准，要求编程智能体从空仓库和公开文档出发从零重建25个真实科学软件，并利用32,708个隐藏测试用例在无需 LLM 评判的情况下分别检验程序行为与科学正确性。

    

    arXiv:2612.26678v1 公告类型：cross。摘要：科学研究建立在软件之上，而编程智能体正开始编写这类软件。现有基准测试要么仅评估孤立的功能、脚本或补丁，要么要求生成完整程序却只检查代码能否构建、运行并匹配其接口。对于科学软件而言，这并不足够，因为一个程序可能能够运行，却返回看似合理但实际上错误的科学数值。我们提出 SciProgramBench，在该基准中，智能体需要从六个领域中重建25个真实科学产品之一，这些产品形式包括命令行工具、Python 库或桌面 GUI 应用程序。每次运行都从一个空仓库和公开文档开始，并可选择以仅执行方式访问原始软件。原始发布版本作为可执行的参考标准，因此 32,708 个覆盖 1,886 项能力的隐藏测试用例可以在无需 LLM 评判的情况下，分别评估程序行为与科学正确性。其中 4,825 个用例依据独立的真值来检验科学正确性。跨15个模型的评估（原文在此处截断）……

    arXiv:2612.26678v1 Announce Type: cross  Abstract: Scientific research rests on software, and coding agents are beginning to write it. Existing benchmarks test isolated functions, scripts, or patches, or they ask for whole programs and check only that the code builds, runs, and matches its interface. For scientific software this is not enough, because a program can run and still return plausible but wrong scientific values. We introduce SciProgramBench, in which an agent rebuilds one of 25 real scientific products from six domains, each a command-line tool, a Python library, or a desktop GUI application. Each run starts from an empty repository and the public documentation, with optional execute-only access to the original. The original release serves as an executable reference, so 32,708 hidden cases over 1,886 capabilities grade program behavior and scientific correctness separately without an LLM judge. Of these cases, 4,825 check science against independent truth. Across 15 models 
    
[^57]: 重新评估可解释人工智能（XAI）在医学中的价值：当前与未来展望

    Reassessing the value of explainable AI (XAI) in medicine: Current and future perspective

    [https://arxiv.org/abs/2612.26658](https://arxiv.org/abs/2612.26658)

    本文提出XAI的效用本质上依赖于具体情境，并将其技术能力与临床及社会技术背景相结合，探讨了XAI在促进临床安全、以人为中心的AI应用和医学科学理解方面的价值。

    

    人工智能（AI）在医疗保健领域的快速整合加剧了关于可解释人工智能（XAI）作用的争论。在这篇视角文章中，我们将XAI方法的技术能力和验证要求与解释被解读和使用的临床及社会技术背景联系起来。这种整合性观点将XAI的实用性界定为本质上依赖于具体情境，并探讨了XAI如何为临床安全、以人为中心且校准良好的AI应用以及医学中的科学理解做出贡献。

    arXiv:2612.26658v1 Announce Type: new  Abstract: The rapid integration of artificial intelligence (AI) into healthcare has intensified debate over the role of explainable AI (XAI). In this Perspective, we connect the technical capabilities and validation requirements of XAI methods with the clinical and socio-technical contexts in which explanations are interpreted and used. This integrative view frames XAI utility as inherently context-dependent and examines how XAI may contribute to clinical safety, human-centered and calibrated AI adoption, and scientific understanding in medicine.
    
[^58]: 时间即旋转：用于多元时间序列的酉谱动力学JEPA

    Time Is a Rotation: JEPA with Unitary Spectral Dynamics for Multivariate Time Series

    [https://arxiv.org/abs/2612.26644](https://arxiv.org/abs/2612.26644)

    提出PhaseJEPA，用闭式酉相位旋转替代学习式预测器，实现任意连续时间范围预测、不规则采样处理与频率和超前-滞后延迟的免阶数恢复，并在5倍训练范围的外推中比基线提升2.6至6.1倍。

    

    联合嵌入预测架构（JEPA）通过从一个潜在视图预测另一个潜在视图来学习表示，但现有的时间序列JEPA使用黑盒预测器，这些预测器无法跨时间范围组合、在样本之间无定义，并且在随机数据上会不透明地失效。我们提出PhaseJEPA，一种谱JEPA，它用作用于复数频率索引潜在表示的闭式酉相位旋转 $z \mapsto e^{i\omega\tau} z$（可选阻尼）来替代学习得到的预测器。保持在单位圆上驱动了外推能力：在训练范围5倍的距离处，PhaseJEPA比匹配的阻尼对角状态空间控制基线好2.6倍，比稠密线性生成器好6.1倍。PhaseJEPA可以在任意连续时间范围上进行预测，通过非均匀离散傅里叶变换（NUDFT）集合编码器支持不规则采样，并且在无需提供模型阶数的情况下恢复频率和超前-滞后延迟。在无噪声可实现的设定中，逐模式的相位编码最小化（原文摘要在此处截断）

    arXiv:2612.26644v1 Announce Type: cross  Abstract: Joint-embedding predictive architectures (JEPAs) learn representations by predicting one latent view from another, but existing time-series JEPAs use black-box predictors that cannot compose across horizons, are undefined between samples, and fail opaquely on stochastic data. We propose PhaseJEPA, a spectral JEPA that replaces the learned predictor with a closed-form unitary phase rotation $z \mapsto e^{i\omega\tau} z$ (optionally damped) on complex, frequency-indexed latents. Staying on the unit circle drives extrapolation: at 5x the training range, PhaseJEPA beats a matched damped diagonal state-space control by 2.6x and a dense linear generator by 6.1x. PhaseJEPA predicts at any continuous horizon, supports irregular sampling through a nonuniform discrete Fourier transform (NUDFT) set encoder, and recovers frequencies and lead-lag delays with no model order supplied. In the noiseless realizable setting, per-mode phase codes minimize
    
[^59]: 显式智能：面向机器人部署的可扩展实时闭环“代码即策略”

    Explicit Intelligence: Scaling Real-Time and Closed-Loop Code-as-Policies for Robot Deployments

    [https://arxiv.org/abs/2612.26639](https://arxiv.org/abs/2612.26639)

    提出显式智能框架，将机器人任务统一表示为由可解释程序组成的嵌套状态图形式的代码即策略，经编码智能体在real2sim2real数字孪生试验场中离线迭代后直接部署，实现无需运行时LLM推理的实时、闭环长时程机器人操作。

    

    长时程操作面临场景、物体与异常情况的长尾分布。学习型策略将能力保存在网络权重中，每应对一个新场景或新任务都需要付出演示数据和重新训练的代价；而在运行时进行推理的LLM编码智能体则在每次执行时都要付出推理成本。我们提出显式智能，它将每一个机器人任务——从单次拾取放置到持续数小时的工作流——都表示为一个由可解释程序构成的嵌套状态图：这些程序是由共享原子技能库构建的、预编译的参数化“代码即策略”。编码智能体在一个real2sim2real试验场中离线迭代优化该状态图，该试验场是一个结构化的、物理对齐的场景数字孪生，与真实机器人的命令到关节链条完全匹配。随后，我们将状态图原封不动地部署到真实机器人上。显式智能高效且实时：一个预编译技能即可为目标域中的任意目标实时规划完整运动，无需LLM推理。

    arXiv:2612.26639v1 Announce Type: cross  Abstract: Long-horizon manipulation faces a long tail of scenarios, objects, and exceptions. Learned policies keep capability in network weights and pay for each new scenario and task with demonstrations and retraining; LLM coding agents that reason at run time pay on every execution. We present explicit intelligence, which represents every robot task, from a single pick-and-place to a multi-hour workflow, as one nested statechart of interpretable programs: pre-compiled, parametric code-as-policies built from a shared atomic skill library. Coding agents iterate the statechart offline in a real2sim2real proving ground, a structured, physics-aligned digital twin of the scenario that matches the real robot down to its command-to-joint chain. We then deploy the statechart on the real robot as is. Explicit intelligence is efficient and real-time: one pre-compiled skill plans the whole motion in real time for any goal in the goal domain, with no LLM i
    
[^60]: 超越格律：波斯诗歌生成中的形式合规性、词汇多样性与美学质量基准测试

    Beyond Meter: Benchmarking Formal Compliance, Lexical Diversity, and Aesthetic Quality in Persian Poetry Generation

    [https://arxiv.org/abs/2612.26638](https://arxiv.org/abs/2612.26638)

    该论文针对大语言模型波斯诗歌生成构建了首个系统化基准，结合可自动验证的定量格律（阿鲁兹）、词汇多样性、语料库新颖性等多维指标以及人类与LLM评审，揭示了标准自动化指标无法捕捉的模型诗歌与人类古典诗歌之间在深层美学质量上的差距。

    

    大语言模型（LLM）现已能创作多种形式的诗歌，但其诗作与人类诗歌的接近程度，以及哪些评估方法能够揭示这一点，仍不清楚。古典波斯诗歌使这一检验成为可能：每种形式都遵循可自动识别的定量格律（阿鲁兹/aruz），而诸如新颖性等特质则只能由读者来判断。我们对来自四个大语言模型、涵盖八种诗歌形式和五种提示策略的2,560首诗歌进行了受控评估，将其与1,024首古典诗歌在形式、词汇多样性、语料库新颖性、语义相似性和可预测性等方面进行比较，并收集了人类读者和大语言模型评委的评分。结果显示，随着评估从表层规则深入到组合意外性等更深层特质，与人类诗歌的差距不断增大，而标准的自动化指标可能无法捕捉到这一差距。生成的诗歌引入古典语料库中不存在的新措辞的频率几乎与人类诗歌相当，然而它们……

    arXiv:2612.26638v1 Announce Type: cross  Abstract: Large language models (LLMs) now write poetry in many forms, but it is unclear how close their poems come to human-written poetry and which evaluations can tell. Classical Persian poetry makes this testable: every form follows a quantitative meter (aruz) that can be recognized automatically, whereas qualities such as freshness can only be judged by readers. We build a controlled evaluation of 2,560 poems from four LLMs across eight forms and five prompting strategies. We compare them with 1,024 classical poems on form, lexical diversity, corpus novelty, semantic similarity, and predictability, and collect ratings from human readers and an LLM judge. The gap to human poetry grows as measures move from surface-level rules to deeper qualities such as compositional surprise, and standard automated metrics may miss that gap. Generated poems introduce wording absent from the classical corpus almost as often as human poems do, yet they are fa
    
[^61]: 开放式学习环境中的多模态学习分析

    Multimodal Learning Analytics in Open-Ended Learning Environments

    [https://arxiv.org/abs/2612.26618](https://arxiv.org/abs/2612.26618)

    本文提出了一个人机协作的MMLA框架及SyncFlow流程，实现了K-12开放式学习环境中异构多模态数据的可扩展、时间对齐收集与在线处理，并利用专家码本和大语言模型来推断自我调节学习。

    

    本章概述了多模态学习分析，并介绍了一个在K-12开放式学习环境中实施MMLA的人机协作框架。在这些情境中，学习涵盖对话、手势、情感表达以及超越基于计算机的学习环境所收集的点击流数据的丰富互动。我们概述了一个全面的数据收集与分析流程，以确保数据捕获的时间对齐。该流程采用人机协作方法来定义相关的教育构念，并以此指导特定模态的建模、融合以及基于AI算法的验证。我们通过具有生态效度的课堂研究来展示这一框架。我们的MMLA流程SyncFlow能够对异构数据流进行可扩展的、时间对齐的收集与在线处理。一个理论驱动的后期融合流程利用专家码本和大语言模型（LLMs）来推断自我调节学习。

    arXiv:2612.26618v1 Announce Type: cross  Abstract: This chapter provides an overview of Multimodal Learning Analytics (MMLA) and introduces a Human-AI framework for implementing MMLA in K-12 open-ended learning environments. In these contexts, learning encompasses conversation, gestures, emotional expressions, and rich interactions that extend beyond clickstream data collected from computer-based learning environments. We outline a comprehensive data collection and analysis pipeline that ensures aligned data capture. This pipeline uses a Human-AI approach to define relevant educational constructs, guiding modality-specific modeling, fusion, and validation with AI algorithms. We illustrate this framework through ecologically valid classroom studies. Our MMLA pipeline, SyncFlow, enables scalable, time-aligned collection and online processing of heterogeneous data streams. A theory-driven late-fusion pipeline uses expert codebooks and Large Language Models (LLMs) to infer self-regulated l
    
[^62]: BlueprintAgent v2：用于从技术图纸构建结构化数字资产的关系级智能体控制

    BlueprintAgent v2: Relation-Level Agent Control for Constructing Structural Digital Assets from Technical Drawings

    [https://arxiv.org/abs/2612.26617](https://arxiv.org/abs/2612.26617)

    BlueprintAgent v2通过关系级智能体控制，将工具增强的局部读取与异构图纸解释相结合，从技术图纸中自动构建具有显式拓扑和物理属性的项目级结构数字资产，解决了整图下采样丢失细节与穷尽读取割裂跨图纸解读的矛盾。

    

    既有建筑的可计算结构数字资产为具身智能体环境、基于物理的世界建模以及全生命周期数字孪生提供了物理基础。由于结构关系分散在信息密集的高分辨率图纸上，并由图形、文本、表格和跨视图约定共同编码，从扫描图纸构建这些资产在很大程度上仍依赖人工完成。整图下采样会掩盖细粒度的结构线索，而穷尽式的高细节读取则会超出有限的视觉上下文与推理预算，并割裂跨图纸的解读。我们提出BlueprintAgent v2，它将工具增强的局部读取与异构图纸解释相结合，构建具有显式拓扑结构和物理属性的项目级3D资产。该系统将资产规范编译为关系需求，其稳定的标识引导选择性检查并限定……（摘要在此处截断）

    arXiv:2612.26617v1 Announce Type: new  Abstract: Computable structural digital assets of existing buildings provide a physical substrate for embodied-agent environments, physics-grounded world modeling, and lifecycle digital twins. Constructing these assets from scanned drawings remains largely manual because structural relations are distributed across high-resolution, information-dense sheets and jointly encoded by graphics, text, tables, and cross-view conventions. Whole-sheet downsampling obscures fine-grained structural cues, while exhaustive high-detail reading exceeds finite visual-context and reasoning budgets and fragments cross-sheet interpretation. We introduce BlueprintAgent v2, which combines tool-augmented local reading with heterogeneous drawing interpretation to construct a project-level 3D asset with explicit topology and physical properties. It compiles an asset specification into relation requirements whose stable identities direct selective inspection, delimit author
    
[^63]: 代码大语言模型的记忆化诊断应具备架构与规模感知能力

    Memorization Diagnostics for Code LLMs Should Be Architecture and Scale Aware

    [https://arxiv.org/abs/2612.26569](https://arxiv.org/abs/2612.26569)

    该论文的核心贡献是证明代码大语言模型的记忆化诊断结果依赖于模型架构与规模：现有输入侧扰动与生成侧探针在不同模型上的有效性不一致，且新增I/O契约导致的pass@1下降并非可靠的记忆化信号，因为性能下降可能源于难以满足契约而非记忆。

    

    arXiv:2612.26569v1 公告类型：cross 摘要：代码大语言模型究竟是凭借真正的理解还是通过记忆训练样本来解决编程问题，这仍然是一个悬而未决的问题。现有的诊断方法从两个方向切入这一问题：输入侧的提示扰动与生成侧的似然探针。我们在不同的模型家族和规模上，对输入侧的同义词模糊测试和生成侧的CoDeC方法进行了评估，发现这些探针的有效性并不一致。随后，我们采用可逆的输入/输出（I/O）变换，在保持核心任务不变的前提下，同时在输入端和输出端添加契约要求，从而检验添加契约后pass@1的下降是否为记忆化的可靠信号。运行时操作码（opcode）分析以及对失败模式的检查表明，即使核心计算保持相似，性能也可能下降，其中一些失败源于难以满足新增的契约要求。我们的研究结果表明，pass@1的下降可以作为……（原文摘要在此处截断）

    arXiv:2612.26569v1 Announce Type: cross  Abstract: Whether code LLMs solve programming problems through genuine understanding or by memorizing training examples remains an open question. Existing diagnostics approach this problem from two directions, input-side prompt perturbations and generation-side likelihood probes. We evaluate synonym fuzzing on the input side and CoDeC on the generation side across model families and scales. We find that the effectiveness of these probes is inconsistent. We then use invertible I/O transformations to keep the core task fixed while adding contract requirements on both the input and output sides. This lets us examine whether a drop in pass@1 under the added contract is a reliable signal of memorization. Runtime opcode analysis and inspection of failure modes show that performance can drop even when the core computation remains similar. Some failures arise from difficulties in meeting the added contract. Our findings show that a pass@1 drop can serve
    
[^64]: 超越置信度：后果会改变大语言模型的决策阈值

    Beyond Confidence: Consequences Shift Decision Thresholds in Large Language Models

    [https://arxiv.org/abs/2612.26552](https://arxiv.org/abs/2612.26552)

    该研究通过三阶段实验发现，提高决策风险并不会改变大语言模型的事实准确性，而是使其在提交或弃答之间的决策阈值发生偏移，揭示了后果调节的是模型的决策阈值而非置信度本身。

    

    大语言模型（LLM）日益参与到影响重大的决策中，其中错误的输出可能带来危害，而拒绝作答则会丧失潜在的收益。然而，以往研究对于LLM是否会以及如何响应提示中的风险程度（例如积分激励、金钱回报或健康与社会后果）报告了不一致的结果，尚未解决这类线索究竟会改变事实准确性、置信度监控，还是弃答的决策阈值。基于元认知与决策理论，我们设计了一个三阶段实验。模型首先在中性提示与带风险提示下独立回答强迫选择题以测试其准确性；在锁定每个模型的中性答案后，后续阶段引出言语化的置信度报告，并在有或无该置信度报告的条件下测试模型的提交或弃答决策。在GPT-5.2、Claude Sonnet 5.5、DeepSeek-V3和Gemma 3 27B上的实验表明，更高的风险并不会改变强迫选择题的准确性，而会改变模型的置信度……（摘要在此处截断）

    arXiv:2612.26552v1 Announce Type: new  Abstract: Large language models (LLMs) increasingly inform consequential decisions, where erroneous outputs risk harm and withholding a response forfeits potential benefits. Yet prior studies report mixed findings on whether and how LLMs respond to prompted stakes (e.g., point incentives, monetary payoffs, or health and social consequences), leaving unresolved whether such cues alter factual accuracy, confidence monitoring, or the decision threshold for abstaining. Drawing on metacognitive and decision theory, we design a three-stage experiment. Models first answer forced-choice questions independently under neutral and staked prompts to test accuracy; locking each model's neutral answer, downstream stages then elicit verbal confidence and test submit-or-abstain decisions with or without that confidence report. Across GPT-5.2, Claude Sonnet 5.5, DeepSeek-V3, and Gemma 3 27B, higher stakes leave forced-choice accuracy unchanged and shift confidence
    
[^65]: 不可靠预测下的在线公平分配

    Online Fair Division with Unreliable Predictions

    [https://arxiv.org/abs/2612.26547](https://arxiv.org/abs/2612.26547)

    该论文研究了预测存在未知乘法误差的在线公平分配问题，针对PROP1、MMS和EFX三种公平性概念刻画了最优的一致性-平滑度-鲁棒性权衡，证明在任意低于1的固定一致性水平下可同时达到最优平滑度与鲁棒性，而精确一致性则不可行。

    

    我们研究n≥2个具有非负可加估值的代理人之间的确定性在线公平分配问题，其中m个不可分割的物品以任意顺序到达，并在其价值被揭示时被不可撤销地分配。算法会接收每个代理人总价值或其对每个物品价值的预测，其双边乘法误差至多为E（其中E≥1为未知值）。对于基于预测总值的“至多一件物品比例性”（PROP1）问题，当n固定时，我们在任意固定的一致性水平0 < c < 1下同时实现了最优的平滑度Θ(1/ln ln E)和鲁棒性Θ(1/ln m)，但精确一致性则会排除这两种速率。利用物品价值预测，我们为最大最小份额（MMS）设计了一个1/3一致性的算法，在n固定时实现了最优平滑度Θ(1/E)。对于“至多任意一件物品无嫉妒性”（EFX），最优平滑度为Θ(1/E²)。

    arXiv:2612.26547v1 Announce Type: cross  Abstract: We study deterministic online fair division among $n \ge 2$ agents with nonnegative additive valuations, where $m$ indivisible goods arrive in arbitrary order and are assigned irrevocably as their values are revealed. The algorithm receives predictions of each agent's total value or her value for each good, with two-sided multiplicative error at most $E$ for some unknown $E \ge 1$. For proportionality up to one good (PROP1) with predicted totals and fixed $n$, we simultaneously achieve optimal smoothness $\Theta(1/\ln\ln E)$ and robustness $\Theta(1/\ln m)$ at any fixed consistency level $0 < c < 1$, but exact consistency rules out both rates. With item-value predictions, we design a $1/3$-consistent algorithm for the maximin share (MMS) that achieves optimal smoothness $\Theta(1/E)$ for fixed $n$. For envy-freeness up to any good (EFX), the optimal smoothness is $\Theta(1/E^2)$.
    
[^66]: ProSeek-Bench：移动智能体知道该寻找什么、何时该主动行动吗？

    ProSeek-Bench: Do Mobile Agents Know What to Seek and When to Proact?

    [https://arxiv.org/abs/2612.26541](https://arxiv.org/abs/2612.26541)

    ProSeek-Bench 提出了一个评估移动智能体主动辅助能力的新基准，通过 373 个可重放情节和嵌套的“需求-时机-证据”评分，联合考察智能体能否识别隐式需求、主动获取决定性证据并把握正确的干预时机。

    

    我们提出了 ProSeek-Bench，这是一个针对在线需求承诺的基准，联合评估主动性移动辅助中的隐式需求识别、证据获取与干预时机。为了检验看似合理的需求预测能否转化为及时且有证据支持的辅助行动，我们构建了 373 个可重放的情节，涵盖 GUI-Only（纯图形界面）、Active（主动）和 Long-Term（长期）三种设置，并将 GUI 信息流与不断演化、可查询的用户专属手机世界相配对。这种设计能够区分环境中可用的事实与智能体实际获取的证据。在没有显式用户请求的情况下，智能体可以选择通过只读查询进行搜索、等待，或提交行动建议。经人工裁定的参考答案支持一种嵌套的“需求-时机-证据”评分机制，用以检验所提交的建议是否匹配某个需求、是否落在特定选项的干预窗口之内，以及是否用由在提交前获取的证据所支撑的事实前提来解决决定性需求。在统一的测试框架下，我们对 13 个多模态模型进行了评估。

    arXiv:2612.26541v1 Announce Type: new  Abstract: We propose ProSeek-Bench, a benchmark for online need commitment that jointly evaluates implicit-need recognition, evidence acquisition, and intervention timing in proactive mobile assistance. To examine whether plausible need predictions translate into timely, evidence-supported assistance, we construct 373 replayable episodes across GUI-Only, Active, and Long-Term settings, pairing GUI streams with evolving, queryable user-specific phone worlds. This design distinguishes available facts from evidence the agent actually acquires. Without explicit requests, agents Search through read-only queries, Wait, or Commit proposals. Human-adjudicated references support nested Need-Time-Evidence scoring that checks whether proposals match a need, fall within option-specific intervention windows, and resolve decisive requirements with factual premises supported by evidence acquired before commitment. Across 13 multimodal models under a shared harne
    
[^67]: 知道如何回应：回应策略对齐与大语言模型作为评判者的可靠性

    Knowing How to Respond: Response-Strategy Alignment and LLM-as-a-Judge Reliability

    [https://arxiv.org/abs/2612.26537](https://arxiv.org/abs/2612.26537)

    该研究通过536段Chatbot Arena对话考察对话助手是否会根据用户请求的清晰度与完整性选择恰当的回应策略，并发现LLM作为评判者在识别和评估此类策略方面存在显著局限。

    

    对话式助手不仅需要决定说什么，还需要决定如何回应：是直接回答、请求澄清、收集缺失信息、提供有条件的回答，还是拒绝回答。在这些策略中做出恰当的选择十分重要，尤其是当用户的请求模糊或不完整时。然而，对于助手是否会根据用户的需要调整其回应策略，我们知之甚少。大规模审计这种行为通常依赖于大语言模型（LLM）评判者，因此同样重要的是了解它们能否可靠地识别和评估这类策略。我们利用536段由多个LLM评判者标注的Chatbot Arena对话（其中112段还经过人类评分），考察助手是否会根据用户请求的清晰度和完整性选择恰当的回应策略，以及LLM评判者能否为审计这些选择提供可靠依据。我们发现基于LLM的评估存在显著局限性。即使……

    arXiv:2612.26537v1 Announce Type: cross  Abstract: Conversational assistants continually decide what to say as well as how to respond: whether to answer directly, ask for clarification, gather missing information, offer a conditional answer, or decline. Choosing appropriately among these strategies is important, particularly when requests are ambiguous or incomplete. Yet we know little about whether assistants adapt their response strategy to what a user needs. Auditing this behaviour at scale often depends on LLM judges, so it is equally important to understand whether they can reliably recognise and evaluate such strategies. Using 536 Chatbot Arena conversations annotated by multiple LLM judges, 112 of them also rated by humans, we examine whether assistants choose response strategies appropriate to the clarity and completeness of users' requests, and whether LLM judges provide a reliable basis for auditing those choices. We find substantial limitations in LLM-based evaluation. Even 
    
[^68]: 长时程安全与短时程基准：AI智能体护栏评估的批判性综述

    Long-Horizon Security, Short-Horizon Benchmarks: A Critical Review of AI Agent Guardrail Evaluation

    [https://arxiv.org/abs/2612.26529](https://arxiv.org/abs/2612.26529)

    本文编目了150个AI智能体安全评估基准并发现其系统排名几乎无一致性，指出问题的结构性根源在于智能体安全本质上是情境化且长时程的，而现有评估生态系统继承的却是无状态NLP审核的短时程、去情境化快照式范式。

    

    如今已有一百多个基准测试声称能够评估AI智能体的安全性、安全防护或护栏，但跨基准的系统排名几乎没有任何一致性（Kendall's W=0.10，p=0.94），而且几乎每篇新的防御论文仍然自行发明自己的测试套件。我们认为这些症状具有同一个结构性根源：智能体安全本质上是情境化且长时程的，而评估生态系统却从无状态的NLP内容审核中继承了一种短时程、去情境化的快照式范式。智能体的安全性无法从孤立的工具调用、表面轨迹或简短交互中判断；它同时取决于组织情境（权限、明确策略、来源溯源和工具语义）与轨迹时程（先前读取、已承诺的前置条件、干预后的恢复以及累积的人类成本）。我们对横跨十个家族和八个操作维度的150个基准进行了编目，发现150个基准中没有一个占据部署证据……（原文摘要在此处截断）

    arXiv:2612.26529v1 Announce Type: new  Abstract: Well over a hundred benchmarks now claim to evaluate safety, security, or guardrails for AI agents, yet system rankings across them show essentially no agreement (Kendall's $W=0.10$, $p=0.94$) and nearly every new defense paper still invents its own suite. We argue that these symptoms share a single structural root: agentic security is fundamentally contextual and long-horizon, whereas the evaluation ecosystem inherited a short-horizon, decontextualized snapshot paradigm from stateless NLP moderation. An agent's safety cannot be judged from an isolated tool call, surface trace, or brief interaction; it depends jointly on organizational context (authority, explicit policy, provenance, and tool semantics) and trajectory horizon (prior reads, committed prerequisites, post-intervention recovery, and cumulative human cost). Cataloguing 150 benchmarks across ten families and eight operational axes, we find that 0/150 occupy the deployment-evid
    
[^69]: 忘却火焰：面向火灾检测的机器遗忘

    Forget the Flames: Machine Unlearning for Fire Detection

    [https://arxiv.org/abs/2612.26524](https://arxiv.org/abs/2612.26524)

    本文将投影梯度遗忘（PGU）技术应用于基于FLAME2数据集的火灾检测模型，证明机器遗忘能够在无需代价高昂的完全重训练的情况下，高效移除过时或低质量训练数据的影响并保持模型性能。

    

    在航空火灾检测系统中使用人工智能（AI）对于野火的早期预警变得越来越重要。然而，用于训练这些系统的数据集可能包含过时或低质量的样本，这些样本会随着时间推移降低模型性能。去除此类数据的影响通常需要重新训练整个模型，这在计算上代价高昂。为解决这一问题，机器遗忘作为一种替代方案应运而生，它允许模型在保持良好性能的同时遗忘特定的训练数据。本工作探索了将投影梯度遗忘应用于火灾检测中的样本遗忘和类别遗忘场景，使用FLAME2数据集并与CIFAR-10基线进行比较。结果表明，在遗忘之后，PGU在FLAME2数据集上的模型效用、遗忘效率和遗忘质量等指标方面均取得了令人满意的效果。这表

    arXiv:2612.26524v1 Announce Type: cross  Abstract: The use of Artificial Intelligence (AI) in aerial fire detection systems has become increasingly important for early warning against wildfires. However, the datasets used to train these systems may contain outdated or low-quality samples that degrade model performance over time. Removing the influence of such data typically requires retraining the entire model, which can be computationally expensive. To address this problem, Machine Unlearning (MU) has emerged as an alternative, allowing models to forget specific training data while maintaining good performance. This work explores the application of Projected-Gradient Unlearning (PGU) to sample and class unlearning scenarios for fire detection, using the FLAME2 dataset and comparing with a CIFAR-10 baseline. Results show that after unlearning, PGU achieves promising results on the FLAME2 dataset across model utility, unlearning efficiency, and forgetting quality metrics. This demonstra
    
[^70]: Loop-PNN：基于物理的振子网络的循环深度架构

    Loop-PNN: Recurrent Depth for Physics-Based Oscillator Networks

    [https://arxiv.org/abs/2612.26501](https://arxiv.org/abs/2612.26501)

    Loop-PNN用循环深度的共享物理核心（八个物理算子）取代堆叠层，以结构性因果掩码和Kuramoto序参量作为物理停止信号，在无任何Transformer组件、仅约793万参数的情况下，于中国古典诗歌生成任务上取得NLL 1.5160的成绩。

    

    我们提出了Loop-PNN，这是一种基于物理的神经网络（PNN）的循环深度扩展，它用“前投影 + 共享物理核心循环K次 + 后投影”的拓扑结构取代了堆叠的独立层。其动力学遵循复值振子场上的统一状态方程，由包含八个算子的物理核心实现：相干核、玻尔兹曼占据、洛伦兹共振、软因果掩码、延迟相位、驻波、共振非线性和能量归一化。因果性是结构性的——因果核被合并到softmax的logits中，因此损失函数对 未来输入的梯度在构造上即为零。Kuramoto序参量充当物理停止信号，取代了学习得到的门控机制。在中国古典诗歌基准数据集（424,676首诗；3190万词元）上，Loop-PNN拥有7,928,124个参数，不含任何Transformer组件，并在严格隔离的200首诗测试集上达到了NLL 1.5160；从头训练……

    arXiv:2612.26501v1 Announce Type: new  Abstract: We introduce Loop-PNN, a recurrent-depth extension of physics-based neural networks (PNNs) that replaces stacked independent layers with a pre-projection + shared physical core looped K times + post-projection topology. Dynamics follow a unified state equation over a complex-valued oscillator field, realized by an eight-operator physics core: coherence kernel, Boltzmann occupancy, Lorentz resonance, soft causal mask, retarded phase, standing wave, resonance nonlinearity, and energy normalization. Causality is structural -- the causal kernel is merged into the softmax logits, so the loss gradient w.r.t. future inputs vanishes by construction. A Kuramoto order parameter serves as a physical halting signal, replacing learned gates. On a Chinese classical poetry benchmark (424,676 poems; 31.9M tokens), Loop-PNN has 7,928,124 parameters, zero Transformer components, and reaches NLL 1.5160 on a strictly held-out 200-poem set; from-scratch trai
    
[^71]: CoLa-WAM：为实时世界动作模型学习紧凑的任务感知潜变量

    CoLa-WAM: Learning Compact Task-Aware Latents for Real-Time World Action Models

    [https://arxiv.org/abs/2612.26488](https://arxiv.org/abs/2612.26488)

    CoLa-WAM通过融合DINOv3的对象中心特征与Depth Anything 3的几何特征，并利用语言和状态条件注意力将其聚合为紧凑的任务感知潜变量，从而实现实时高效的世界动作模型。

    

    世界动作模型（WAMs）通过联合建模未来观测和动作来改进机器人动作生成，使策略能够预判自身动作的后果并更加稳健地执行。然而，像素空间的世界动作模型由于需要合成未来帧而产生较高的推理延迟，阻碍了实时控制。近期的潜空间世界动作模型通过在预训练视觉基础模型的特征空间中进行预测来避免像素级合成，但其密集的场景表示保留了与任务无关的信息，且由于token数量庞大而处理成本高昂。为解决这些局限，我们提出了CoLa-WAM，它学习一个紧凑的潜变量空间，为未来预测和动作生成保留任务感知信息。CoLa-WAM利用DINOv3提取以对象为中心的特征，利用Depth Anything 3提取几何特征，然后通过语言和状态条件注意力将其聚合为紧凑的潜变量。

    arXiv:2612.26488v1 Announce Type: cross  Abstract: World action models (WAMs) improve robotic action generation by jointly modeling future observations and actions, enabling policies to anticipate the consequences of their actions and act more robustly. Pixel-space WAMs, however, incur high inference latency by synthesizing future frames, hindering real-time control. Recent latent-space WAMs avoid pixel-level synthesis by predicting in the feature space of pretrained visual foundation models, but their dense scene representations retain task-irrelevant information and remain costly to process because of their large token counts. To address these limitations, we present CoLa-WAM, which learns a compact latent space that preserves task-aware information for future prediction and action generation. CoLa-WAM extracts object-centric features with DINOv3 and geometric features with Depth Anything 3, then uses language- and state-conditioned attention to aggregate them into compact latents. H
    
[^72]: 勒让德流匹配：不规则时间序列的紧凑生成建模

    Legendre Flow Matching: Compact Generative Modeling of Irregular Time Series

    [https://arxiv.org/abs/2612.26460](https://arxiv.org/abs/2612.26460)

    提出勒让德流匹配（LFM），用固定的最小二乘投影将时间序列窗口映射到截断勒让德展开系数空间，仅需训练一个小型MLP速度场，无需自编码器和完整规则网格，即可实现可解释、对30-50%缺失上下文鲁棒、并统一支持预测与生成的时间序列紧凑生成建模。

    

    面向时间序列的扩散模型和基于流的生成模型通常直接在原始序列上运行，需要昂贵的序列架构以及完全观测的规则网格。我们提出勒让德流匹配（Legendre Flow Matching, LFM），在截断勒让德展开的系数空间中对时间序列窗口的分布进行建模。该投影是一个固定的最小二乘映射——无需自编码器——因此唯一需要训练的组件是作用在系数上的一个小型MLP速度场；这些坐标具有可解释性，并且连续时间基使得部分观测的上下文可以仅通过投影进入模型，再配合轻量的训练数据增强，使预测对30-50%的缺失上下文具有鲁棒性。同一套方法可同时服务于预测和生成任务，其适用范围由截断误差限定在相对平滑的序列上。在一个涵盖从平滑区间到适用范围边界的标准预测基准上，LFM提供了具有竞争力乃至最优的概率预测精度。

    arXiv:2612.26460v1 Announce Type: cross  Abstract: Diffusion- and flow-based generative models for time series operate on the raw sequence, requiring expensive sequence architectures and a fully observed, regular grid. We propose Legendre Flow Matching (LFM), which models the distribution of time-series windows in the coefficient space of a truncated Legendre expansion. The projection is a fixed least-squares map -- no autoencoder -- so the only trained component is a small MLP velocity field on the coefficients; the coordinates are interpretable, and the continuous-time basis lets partially observed contexts enter through the projection alone, with a light training augmentation making forecasts robust to 30-50% missing context. One recipe serves both forecasting and generation, scoped by the truncation error to relatively smooth series. Across a standard forecasting benchmark spanning the smooth regime to the scoping boundary, LFM delivers competitive-to-best probabilistic accuracy an
    
[^73]: 铭记记忆的义务：DORY——统一记忆定义的 SKOS 叙词表

    The Duty to Remember Memory: the DORY Unified SKOS Thesaurus of Memory Definitions

    [https://arxiv.org/abs/2612.26458](https://arxiv.org/abs/2612.26458)

    本文基于文献综述构建了 DORY——一个统一人类记忆、企业记忆与智能体记忆定义的 SKOS 叙词表，以解决跨领域“记忆”术语含义混乱、方案难以比较的问题。

    

    记忆系统已在多个领域被研究：心理学与认知神经科学研究人类记忆，知识管理领域数十年来调查并设计企业记忆，而人工智能研究则开发了多种类型的记忆，包括最新的智能体记忆架构。结果是，“记忆”这一术语及其派生词如今在许多领域中使用，且具有不同的、有时互不兼容的含义，这在相关声明、方法和结果中造成了混淆与错位。近期面向 AI 智能体的记忆框架要么从其他领域借用定义，要么对“什么是记忆”给出自己的解释，这使得各种方案难以相互比较。这促使我们开展关于各种记忆形式统一叙词表的研究工作。在本文中，我们基于文献综述，初步构建了一个统一人类记忆、企业记忆与智能体记忆定义的 SKOS 叙词表。

    arXiv:2612.26458v1 Announce Type: new  Abstract: Memory systems have been studied across multiple domains. Psychology and cognitive neurosciences studied human memory, knowledge management surveyed and designed corporate memories for decades, and artificial intelligence research developed many types of memories including the latest agentic memory architectures. As a result, the term ''memory'' and its derivatives are now used across many domains with different, sometimes incompatible meanings, which produces confusion and misalignment in the claims, methods and results. Recent memory frameworks for AI agents either draw definitions from other fields, or provide their own interpretation of what memory is, making it difficult to compare proposals. This motivates our work on a unified thesaurus of the different forms of memory. In this paper, we bootstrap a SKOS thesaurus unifying definitions of the human, corporate and agentic memories grounded in a literature review. Such a thesaurus ai
    
[^74]: 面向跨国调查回答预测的层次语义分布自适应

    Hierarchical Semantic Distribution Adaptation for Cross-National Survey Response Prediction

    [https://arxiv.org/abs/2612.26457](https://arxiv.org/abs/2612.26457)

    该论文提出语义由粗到细框架（SemC2F），通过自适应构建选项的层次语义结构并进行两阶段优化，显著提升了跨国调查群体回答分布预测的准确性。

    

    大规模价值观调查为学术研究和政策制定提供重要依据，但成本高昂且耗时。大语言模型（LLM）的进展使得高效自动预测群体层面的回答分布成为可能，可用于预测试。先前的工作探索了通过提示和微调语言模型进行模拟，但很少将选项的层次语义结构作为优化信号来提升预测精度。为了研究这一信号，我们提出了用于跨国调查分布预测的语义由粗到细框架。SemC2F 首先自适应地对相关选项进行分组以构建其语义结构，然后应用两阶段优化，依次学习高阶语义以及组内更细粒度的差异。在 World Values Survey Wave 7（涵盖63个国家）上对五个模型的实验中，SemC2F 取得了最佳的整体分布对齐效果，提升了一减 Jensen–Shannon 距离（1-JSD……（摘要原文在此处截断）

    arXiv:2612.26457v1 Announce Type: new  Abstract: Large-scale value surveys inform research and policy but are costly and time-intensive. Advances in large language models (LLMs) enable efficient automatic prediction of group-level response distributions for preliminary testing. Prior work explores prompting and fine-tuning language models for simulation, yet rarely exploits the hierarchical semantic structure of options as an optimization signal for more accurate predictions. To investigate this signal, we introduce the Semantic Coarse-to-Fine Framework (SemC2F) for cross-national survey distribution prediction. SemC2F first adaptively groups related options to construct their semantic structure, and then applies two-stage optimization to sequentially learn high-order semantics and finer within-group differences. Across five models on World Values Survey Wave~7 (63 countries), SemC2F achieves the best overall distributional alignment, improving one minus Jensen--Shannon distance (1-JSD
    
[^75]: 基于知识图谱的工业维护辅助智能体干预场景与决策记忆

    KG-Based Memory of Intervention Scenarios and Decisions for Agents Assisting Industrial Maintenance

    [https://arxiv.org/abs/2612.26456](https://arxiv.org/abs/2612.26456)

    本论文提出以知识图谱形式为工业维护干预构建结构化记忆，并研究基于LLM智能体的方法来自动提取、更新和管理这些记忆，以应对维护知识因人员流动而易流失的问题。

    

    维护技术人员的操作记忆是一种很少被正式化的战略资产。在工业环境中，这种通过多年现场经验积累的知识主要通过口头方式传承，极易因人员流动而流失。本论文旨在为与工业维护干预相关的异构数据创建结构化记忆，例如涉及因果、时间和程序性信息。特别地，我们希望设计和评估基于LLM智能体的方法，以管理和访问以知识图谱形式整合的维护干预记忆。为实现这一目标，我们解决了若干研究挑战：评估当前记忆系统所支持的记忆形式是否满足工业维护的需求；设计适应工业实体和序列的记忆模型；在智能体中自动提取、更新和使用这种记忆；以及……

    arXiv:2612.26456v1 Announce Type: new  Abstract: The operational memory of maintenance technicians constitutes a strategic asset that is rarely formalized. In industrial environments, this knowledge, accumulated through years of field experience, is primarily transmitted orally and remains highly vulnerable to staff turnover. This thesis aims to create a structured memory of the heterogeneous data associated with industrial maintenance interventions, e.g., involving causal, temporal, and procedural information. In particular, we want to design and evaluate methods based on LLM agents that manage and access an integrated memory of maintenance interventions in the form of a knowledge graph. To achieve this, we address several research challenges: assess the memory forms supported by current memory systems w.r.t. requirements of industrial maintenance; design a memory model adapted to industrial entities and sequences; automatically extract, update and use this memory in the agents; and e
    
[^76]: 用于缓解自回归与扩散语言模型中捷径学习的辅助任务

    Auxiliary Tasks for Mitigating Shortcut Learning in Autoregressive and Diffusion Language Models

    [https://arxiv.org/abs/2612.26432](https://arxiv.org/abs/2612.26432)

    该论文提出使用辅助任务（保留每个人最新位置的图表示和答案预测）来缓解小型语言模型的捷径学习问题，并发现掩码扩散模型LLaDA在与GPT模型相近甚至更小的参数规模下就能避免捷径学习，在bAbI任务上取得接近100%的准确率。

    

    我们在从头训练小型transformer语言模型时，使用辅助任务来减少捷径学习。我们在bAbI数据集的第一个任务上比较了GPT模型与掩码扩散模型（LLaDA）。在测试问题中，复制上下文中最后提到的位置的规则对接近50%的问题都是正确的，而准确率停留在这一水平附近的模型大多遵循该规则。在没有辅助任务的情况下，参数量为0.36-2.14百万的GPT模型的准确率停留在45-49%。参数量为0.66和1.05百万的LLaDA模型达到了99.7%的准确率，而较小的LLaDA模型（0.45百万参数）则停留在约52%。在我们的实验中，LLaDA在与仍然无法解决任务的GPT模型相近甚至更小的模型规模下，就已经能够避免捷径学习并解决该任务。辅助任务包括对上下文的中间图表示（只保留每个人的最新位置），以及对答案的预测。

    arXiv:2612.26432v1 Announce Type: cross  Abstract: We use auxiliary tasks to reduce shortcut learning when small transformer language models are trained from scratch. We compare a GPT model with a masked diffusion model (LLaDA) on the first task of the bAbI dataset. A rule that copies the last location mentioned in the context is correct for close to 50\% of the test questions, and models that stop near this level mostly follow it. Without auxiliary tasks, GPT models with 0.36--2.14 million parameters stayed at 45--49\% accuracy. LLaDA models with 0.66 and 1.05 million parameters reached 99.7\%, whereas a smaller LLaDA model (0.45 million parameters) stayed at about 52\%. In our runs, LLaDA already solved the task without shortcut learning at a model size similar to or even smaller than those of the GPT models that still failed. The auxiliary tasks are an intermediate graph representation of the context that keeps only the latest location of each person, and the prediction of the answe
    
[^77]: 在机器代码层面形式化验证Signal的安全性

    Formally Verifying Signal's Security at the Machine-Code Level

    [https://arxiv.org/abs/2612.26424](https://arxiv.org/abs/2612.26424)

    本研究提出AlphaProof Code框架，通过人类与AI智能体协作编写规范和证明，首次在编译后的机器代码层面形式化验证了Signal协议参考实现libsignal的关键安全属性，证明规模达约400万行Lean代码。

    

    形式化验证是一种保障软件正确性的方法，即通过数学方式证明程序满足逻辑规范。尽管该方法能提供严格的保证，但历史上一直难以扩展到真实世界的软件。本研究展示了基于AI的数学推理方面的进展能够帮助克服这一障碍。我们提出了AlphaProof Code，这是一个人类与AI智能体协作的框架：人类与AI在Lean证明助手中共同编写数学规范，而自主智能体则撰写机器验证的证明。我们使用AlphaProof Code验证了libsignal（Signal消息传递协议的参考实现）编译后机器代码的关键安全属性。这些证明包含约400万行Lean代码，建立在约15,000行经人工审核的Signal专用规范之上，并辅以一个可复用的15,000行Arm机器代码语义形式化。这些是首批……（摘要在此处截断）

    arXiv:2612.26424v1 Announce Type: new  Abstract: Formal verification is an approach to software correctness in which one mathematically proves that a program satisfies a logical specification. While the method provides rigorous guarantees, it has historically been difficult to scale to real-world software. Here we show that advances in AI-based mathematical reasoning can help overcome this barrier. We introduce AlphaProof Code, a framework in which humans and AI agents collaborate on writing mathematical specifications in the Lean proof assistant, and autonomous agents write machine-checked proofs. We used AlphaProof Code to verify key security properties of the compiled machine code of libsignal, the reference implementation of the Signal messaging protocol. The proofs comprise about 4.0 million lines of Lean and rest on about 15,000 lines of human-vetted, Signal-specific specifications, alongside a reusable 15,000-line formalization of Arm machine-code semantics. These are the first 
    
[^78]: 智能体编写的无记录带伴随程序：一种规则约束下的“编写者-审阅者”流程，用于在C++和CUDA中实现手写风格的反向模式自动微分

    Agent-written tapeless adjoints: a rule-constrained writer-reviewer procedure for hand-style reverse-mode automatic differentiation in C++ and CUDA

    [https://arxiv.org/abs/2612.26419](https://arxiv.org/abs/2612.26419)

    该论文提出了一种由规则约束的“编写者-审阅者”双智能体流程，可在C++和CUDA中自动生成手写风格的无记录带反向模式伴随程序，并通过独立验证框架在264次运行中成功为所有测试目标获得经验证的伴随程序。

    

    反向模式自动微分是优化、逆问题以及基于梯度的推断的核心。手写伴随程序能够对执行时间、内存使用和并行执行进行控制，但其构建、验证和维护需要专业人员的精力投入。我们提出了智能体编写的无记录带伴随程序方法，用于自动化源代码级别的伴随程序构建与维护。一个仅含头文件的C++20/CUDA库在前向与反向赋值之间共享表达式文本。九条构建规则管理反转操作、控制流、中间存储和执行语义。相互独立的“编写者”与“审阅者”智能体分别负责构建和检查伴随程序，并由一个独立的验证框架评估正确性。在涵盖GradBench问题、五个经典数值内核以及开源行星内部建模代码MAGRATHEA中十二个函数的共264次研究运行中，每个目标最终都获得了经过验证的伴随程序。

    arXiv:2612.26419v1 Announce Type: cross  Abstract: Reverse-mode automatic differentiation is central to optimisation, inverse problems and gradient-based inference. Handwritten adjoints offer control over execution time, memory use and parallel execution but require specialist effort to construct, verify and maintain. We present agent-written tapeless adjoints for automating source-level adjoint construction and maintenance. A header-only C++20/CUDA library shares expression text between forward and reverse assignments. Nine construction rules govern reversal, control flow, intermediate storage and execution semantics. Separate writer and reviewer agents construct and inspect adjoints, with an independent verification harness assessing correctness.   Across 264 study runs covering GradBench problems, five classical numerical kernels and twelve functions from MAGRATHEA, an open-source planetary-interior modelling code, every target ultimately received a verified adjoint. No full-procedu
    
[^79]: XR-Harness：面向物理基础模型的统一具身原语

    XR-Harness: Unified Embodiment Primitives for Physical Foundation Models

    [https://arxiv.org/abs/2612.26417](https://arxiv.org/abs/2612.26417)

    XR-Harness提出了一个通过机器人智能体协议（RAP）将具身能力从硬编码假设转变为运行时可发现上下文的统一物理世界交互与智能体经验生成框架，既释放了现有基础模型的能力，又为下一代物理基础模型奠定了可学习的基础。

    

    arXiv:2612.26417v1 公告类型：交叉 摘要：通用物理智能所需要的不仅仅是从观察和状态到动作的直接映射学习。它需要在持续演化的物理世界的多种表示之间组织持续、目标导向的交互，模型在其中进行推理、行动、验证结果并修改计划，同时将决策、物理后果与纠正措施联系起来。通过将动作与随时间观察到的效果相关联，模型能够学习物理世界的底层结构、动力学和因果关系，从而实现日益复杂和组合式的问题求解。我们提出了XR-Harness，一个用于物理世界交互与智能体经验生成的统一框架，它既能即刻释放现有基础模型的能力，又为下一代物理基础模型奠定了可学习的基石。其机器人智能体协议（Robot Agent Protocol, RAP）将具身化转变为运行时可发现的上下文，而非硬编码的假设。

    arXiv:2612.26417v1 Announce Type: cross  Abstract: General-purpose physical intelligence requires more than learning direct mappings from observations and states to actions. It requires organizing sustained, goal-directed interaction across multiple representations of a continuously evolving physical world, where models reason, act, verify outcomes, and revise plans while linking decisions, physical consequences, and corrections. By relating actions to observed effects over time, models can learn the underlying structure, dynamics, and causal relationships of the physical world, enabling increasingly complex and compositional problem solving. We present XR-Harness, a unified framework for physical-world interaction and agentic experience generation that unlocks existing foundation models today while laying a learning-ready foundation for next-generation physical foundation models. Its Robot Agent Protocol (RAP) makes embodiment a runtime-discoverable context rather than a hardcoded ass
    
[^80]: 基于图的带ACSL规范的C程序表示与相似度匹配

    Graph-Based Representation and Similarity Matching of C Programs with ACSL Specifications

    [https://arxiv.org/abs/2612.26414](https://arxiv.org/abs/2612.26414)

    本文提出了一种将带ACSL注解的C程序转换为融合抽象语法树结构与SentenceTransformer语义嵌入的带类型属性图的流水线，为验证工件的可扩展重用奠定了图表示基础。

    

    重用验证工件需要识别程序及其规范之间的结构和语义相似性。在本文中，我们专注于图构建作为实现这一目标的基础步骤。我们提出了一种将命令式程序及其注解转换为带类型的属性图的流水线。我们的实验涵盖包含带ACSL注解的C程序的数据集。该流水线将抽象语法树解析与源自SentenceTransformer模型的语义嵌入相结合，从而能够生成同时捕获结构关系和语义上下文的图表示。我们的结果表明，可以在不同语言和注解风格之间构建一致的图表示。这项工作为未来在语义增强和近似图匹配方面实现可扩展的验证工件重用提供了实践基础。

    arXiv:2612.26414v1 Announce Type: cross  Abstract: Reusing verification artifacts requires identifying structural and semantic similarities across programs and their specifications. In this paper, we focus on graph construction as a foundational step toward this goal. We present a pipeline that converts imperative programs and their annotations into typed, attributed graphs. Our experiments cover dataset including C with ACSL annotations. The pipeline integrates abstract syntax tree parsing with semantic embeddings derived from SentenceTransformer model. This enables the generation of graph representations that capture both structural relationships and semantic context. Our results show that consistent graph representations can be constructed across different languages and annotation styles. This work provides a practical basis for future steps in semantic enrichment and approximate graph matching for scalable verification artifact reuse.
    
[^81]: 随机α-级联边界处的信息

    Information at the Boundary of Stochastic \texorpdfstring{$\alpha$}{alpha}-Cascades

    [https://arxiv.org/abs/2612.26413](https://arxiv.org/abs/2612.26413)

    该论文提出BoundaryQuery（BQ）方法，通过自适应地分配干预预算来推断随机级联中节点的激活阈值，在192次试验预算下实现了89.01%的图级别阈值恢复率，显著优于等分配BQ（53.00%）和被动MAP方法（82.22%）。

    

    在随机级联中，即使有足够多的父节点处于活跃状态，某个节点也可能保持不活跃，这使得其激活阈值难以推断。我们研究了如何通过有针对性的干预或共享的被动观测来恢复完整的整数阈值向量。在父节点已知的情况下，我们识别出能够区分候选阈值的计数，刻画了精确的被动MAP准确率，并推导出图级别的预算界限。我们开发了BoundaryQuery（BQ）方法来在不确定的目标之间分配干预，并刻画了何时重新分配最后一次试验能够改善联合恢复效果。在父节点未知的情况下，对已知输入池进行干预可以恢复目标的阈值，而全状态的被动观测则可能无法识别该阈值。在具有16个独立星形目标的图上，在192次试验或回合的预算下，自适应BQ实现了89.01%的图级别恢复率，相比之下，等分配BQ为53.00%，被动MAP为82.22%。

    arXiv:2612.26413v1 Announce Type: cross  Abstract: In a stochastic cascade, a node may remain inactive even when enough parents are active, making its activation threshold hard to infer. We study recovery of the full vector of integer thresholds from targeted interventions or shared passive observations. With known parents, we identify the counts that distinguish threshold candidates, characterize exact passive MAP accuracy, and derive graph-wide budget bounds. We develop BoundaryQuery (BQ) to allocate interventions across uncertain targets and characterize when reallocating the final trial improves joint recovery. With unknown parents, interventions on a known input pool can recover a target's threshold, while full-state passive observations can leave it unidentified. On graphs with 16 independent star targets, at a budget of 192 trials or episodes, adaptive BQ achieved $89.01\%$ graph-wide recovery, compared with $53.00\%$ for equal-allocation BQ and $82.22\%$ for passive MAP. Matche
    
[^82]: AstralCache：基于答案选择、可信复用与自适应学习的语义缓存

    AstralCache: Semantic Caching via Answer Selection and Trusted Reuse with Adaptive Learning

    [https://arxiv.org/abs/2612.26411](https://arxiv.org/abs/2612.26411)

    AstralCache通过Shapley值捕捉候选响应间的支持与冲突关系以优化答案选择，并利用跨条目验证反馈的学习机制实现新缓存响应的可信复用，从而更有效地降低大模型推理成本。

    

    语义缓存通过为语义相似的请求复用先前生成的响应来降低推理成本。然而，在现有方法中，短视的选择过程忽略了紧密匹配的候选响应之间的共识与冲突，而保守的准入策略仅依赖单个缓存条目的验证历史，限制了复用的范围。在这两种情况下，做出更好决策所需的证据可能已经存在于缓存的其他条目之中。基于这一观察，我们提出了AstralCache，一个在上述两个阶段都能跨条目共享证据的语义缓存框架。在答案选择方面，AstralCache利用Shapley值来捕捉候选响应之间如何相互支持或相互矛盾，使集体证据能够推翻匹配分数上的微小优势。在缓存准入方面，它从跨条目的验证反馈中学习，即使对于刚缓存的新响应也能识别出可靠的复用机会。我们推导了一种精确的线性时间算法（摘要在此处截断）

    arXiv:2612.26411v1 Announce Type: new  Abstract: Semantic caching reduces inference costs by reusing previously generated responses for semantically similar requests. However, in existing approaches, myopic selection overlooks agreement and conflict among closely matched candidates, while conservative admission limits reuse by relying solely on the verification history of individual entries. In both cases, the evidence needed to make better decisions may already exist elsewhere in the cache. Motivated by this observation, we introduce AstralCache, a semantic caching framework that shares evidence across entries at both stages. For selection, AstralCache uses Shapley values to capture how candidates support or contradict one another, allowing collective evidence to overturn a narrow advantage in matching score. For admission, it learns from verification feedback across entries to recognize reliable reuse opportunities even for newly cached responses. We derive an exact linear-time algor
    
[^83]: 基于覆盖的分支定价法求解最优布尔规则集

    Optimal Boolean Rule Sets via Cover-Based Branch-and-Price

    [https://arxiv.org/abs/2612.26409](https://arxiv.org/abs/2612.26409)

    本文利用检验数的加权覆盖结构提出两种精确定价方法并嵌入分支定价框架（BRBP），借助结构保持分支规则高效证明布尔规则集的最优性，相比整数规划实现中位数173倍的加速。

    

    布尔规则集是以合取的析取形式表达的可解释分类器。列生成方法能够在指数级规模的规则空间中学习此类规则集，但基于整数规划的定价环节限制了其可扩展性。我们利用检验数（reduced costs）的加权覆盖结构，提出了两种精确定价方法：一是针对布尔数据的、带检验数界的生成器搜索；二是基于 DNFCover 的约束规划模型——DNFCover 是一个关于合取析取加权覆盖的新型全局约束——用于处理参数化阈值及属性间关系。这两种方法均被嵌入“基于分支定价的布尔规则”（BRBP）框架中，并通过两条保持结构的分支规则，无需完整枚举即可证明规则集的最优性。在16个 CP4IM 基准测试上，生成器定价相比整数规划实现了中位数173倍的加速，BRBP 证明了14个最优解，而枚举法仅证明7个。在56个数值实例上，混合定价方法……（摘要截断）

    arXiv:2612.26409v1 Announce Type: new  Abstract: Boolean rule sets are interpretable classifiers expressed as disjunctions of conjunctions. Column generation learns them over an exponential rule space, but integer-programming pricing limits scalability. We exploit the weighted-cover structure of reduced costs to develop two exact pricing approaches: generator search with reduced-cost bounds for Boolean data, and a constraint programming model based on \textsc{DNFCover}, a new global constraint on the weighted cover of a disjunction of conjunctions, for parameterized thresholds and relations between attributes. Both approaches are embedded in Boolean Rules via Branch-and-Price (BRBP), with two structure-preserving branching rules to certify optimal rule sets without full enumeration. On 16 CP4IM benchmarks, generator pricing achieves a median $173\times$ speedup over integer programming, and BRBP certifies 14 optima versus 7 for enumeration. On 56 numerical instances, hybrid pricing cer
    
[^84]: 基于薛定谔化、LCHS与QSVT的量子HiPPO状态空间记忆：精确块编码、相互作用绘景快进与诚实的资源界限

    Quantum HiPPO State-Space Memory via Schr\"odingerization, LCHS, and QSVT: Exact Block-Encodings, Interaction-Picture Fast-Forwarding, and Honest Resource Limits

    [https://arxiv.org/abs/2612.26402](https://arxiv.org/abs/2612.26402)

    该论文首次将HiPPO状态空间模型的记忆ODE直接作为量子线性动力学问题求解，通过薛定谔化、LCHS与QSVT给出经门级验证的精确块编码及诚实的资源开销分析，从而为量子SSM提供了动力学层面的复杂度保证。

    

    基于高阶多项式投影算子构建的结构化状态空间模型通过线性常微分方程压缩长序列历史，然而现有的量子SSM方案只是将变分电路包裹在经典层之外，缺乏动力学层面的复杂度保证。我们将HiPPO记忆ODE直接表述为一个量子线性动力学问题，并结合薛定谔化、哈密顿量模拟的线性组合（LCHS）以及量子奇异值变换（QSVT）。我们证明了缩放勒让德生成器满足 $A = V\Theta V - \hat{N} = \frac{1}{2}(I + K + vv^\top)$，这保证了严格耗散性（$A + A^\top \succeq I$），同时揭示了其强非正规性：谱半径 $\rho(A) = N$，而 $\|A\|_2 = \Theta(N^2)$。利用Cuccaro行波进位加法器和幺正算符线性组合（LCU），我们在门级别上构造并验证了一个作用于 $2n + O(\cdots)$ 的显式块编码 $U_A$（摘要在此处截断）。

    arXiv:2612.26402v1 Announce Type: cross  Abstract: Structured State Space Models (SSMs) built on High-order Polynomial Projection Operators (HiPPO) compress long sequential histories via linear ordinary differential equations (ODEs), yet existing quantum SSM proposals wrap variational circuits around classical layers without dynamics-level complexity guarantees. We formulate the HiPPO memory ODE directly as a quantum linear-dynamics problem combining Schr\"odingerization, Linear Combination of Hamiltonian Simulation (LCHS), and Quantum Singular Value Transformation (QSVT). We prove that the scaled Legendre generator satisfies $A = V\Theta V - \hat{N} = \frac{1}{2}(I + K + vv^\top)$, guaranteeing strict dissipativity ($A + A^\top \succeq I$) while revealing strong non-normality: $\rho(A) = N$ whereas $\|A\|_2 = \Theta(N^2)$. Using a Cuccaro ripple-carry adder and linear combination of unitaries (LCU), we construct and verify at the gate level an explicit block-encoding $U_A$ on $2n + O(
    
[^85]: 在NVIDIA GB10上对成功AI目标的能耗进行基准测试：读数、可信度与公开排行榜

    Benchmarking the Energy of Successful AI Goals on the NVIDIA GB10: Readings, Trust and a Public Leaderboard

    [https://arxiv.org/abs/2612.26400](https://arxiv.org/abs/2612.26400)

    该论文开发了记录NVIDIA GB10全部十五项能耗读数的A-LEMS测量系统，并据此构建了包含1,655个AI目标的GB10Bench能耗基准，发现智能体完成每个成功目标的芯片能耗是单次调用的3.6至5.1倍。

    

    AI系统的能效应以其完成有用任务的效率来评判，而不仅仅是其生成token的效率。这一区别对智能体最为重要，因为在智能体场景中，额外的模型调用、重试和错误答案会在成功结果没有相应增加的情况下推高能耗。测量能耗需要选择统计哪些硬件的读数，而NVIDIA GB10暴露了十五项能耗与功率读数。我们开发了智能体大语言模型能耗测量系统，它记录每次AI目标尝试中的全部十五项读数，并利用该系统构建了GB10Bench基准：在一台GB10系统上运行1,655个目标，其中包括一项涵盖57个任务和6个模型、共1,361个目标的主实验，分别以单次调用和智能体形式在两个推理引擎上运行。结果显示，智能体每个成功目标消耗的芯片能耗是单次调用的3.6到5.1倍，而每个输出token的能耗却几乎相同。对于某个目标，报告的能耗范围从GPU的3,063焦耳（作为测量的最低读数）……（摘要原文在此处截断）

    arXiv:2612.26400v1 Announce Type: cross  Abstract: The energy efficiency of an AI system should be judged by how efficiently it accomplishes useful tasks, not only by how efficiently it generates tokens. The distinction matters most for agents, where extra model calls, retries and wrong answers raise energy without a proportional gain in successful outcomes. Measuring it requires choosing which hardware to count, and the NVIDIA GB10 exposes fifteen energy and power readings. We developed the Agentic LLM Energy Measurement System (A-LEMS), which records all fifteen over every attempt at an AI goal, and used it to build GB10Bench: 1,655 goals on one GB10 system, including a main campaign of 1,361 goals spanning 57 tasks and 6 models, run as single calls and as agents on two serving engines. Agents used 3.6 to 5.1 times as much chip energy per successful goal as single calls, at nearly the same energy per output token. For one goal, reported energy ranged from 3,063 J for the GPU, as meas
    
[^86]: BrepRevise：基于3D反馈引导的表面实例精修的智能体式网格到B-rep重建

    BrepRevise: Agentic Mesh-to-B-rep Reconstruction via 3D Feedback-Guided Surface Instance Refinement

    [https://arxiv.org/abs/2612.26389](https://arxiv.org/abs/2612.26389)

    提出了BrepRevise，一个智能体式网格到B-rep重建框架，由多模态智能体融合几何信息与多视角视觉观测，通过3D反馈引导在原生网格上迭代精修表面实例分配，避免早期分割错误的传播。

    

    从网格中重建几何精确且拓扑一致的边界表示仍是CAD逆向工程中的一项关键挑战。仅凭局部几何线索往往不足以可靠地区分平滑连接的表面实例，从而导致错误的合并或过度分割。此外，先前的“分割-拟合”流程缺乏基于反馈的纠错机制，使得早期的分割错误会在整个重建流程中传播并损害重建质量。为应对这些挑战，我们提出了BrepRevise，一个智能体式的网格到B-rep重建框架，可直接在原生网格上精修表面实例的分配。一个多模态智能体将几何信息与多视角视觉观测相结合，自主生成点提示并调用分割工具进行迭代精修。为评估局部精修的全局影响，我们（摘要至此截断）

    arXiv:2612.26389v1 Announce Type: cross  Abstract: Reconstructing geometrically accurate and topologically consistent boundary representations (B-reps) from meshes remains a key challenge in CAD reverse engineering. Local geometric cues alone are often insufficient to reliably distinguish smoothly connected surface instances, leading to erroneous merging or over-segmentation. Moreover, prior segment-and-fit pipelines lack a feedback-based error correction mechanism, allowing early partitioning errors to propagate through the reconstruction pipeline and compromise reconstruction quality. To address these challenges, we propose BrepRevise, an agentic mesh-to-B-rep reconstruction framework that directly refines surface instance assignments on native meshes. A multimodal agent integrates geometric information with multiview visual observations to autonomously generate point prompts and invoke a segmentation tool for iterative refinement. To assess the global impact of local refinements, we
    
[^87]: 测量而非记忆：面向3D大语言模型的尺度等变度量定位

    Measure, Don't Memorize: Scale-Equivariant Metric Grounding for 3D Large Language Models

    [https://arxiv.org/abs/2612.26381](https://arxiv.org/abs/2612.26381)

    该论文发现现有3D大语言模型在回答物体尺寸问题时依赖记忆而非真正测量（对场景缩放几乎不敏感），其部分原因是训练数据中从2D分割提升的物体掩码不完整导致测量被误判为错误，作者提出LLM智能体Caliper修复掩码并结合SAM 2优化边界，发布了Caliper-3D数据集，以推动具备尺度等变度量能力的3D-LLM。

    

    3D大语言模型（3D-LLMs）能够从点云中回答诸如“沙发有多长？”这类度量问题。我们测试了这些模型究竟是在测量还是在回忆：当将场景缩放α倍时，每个正确的尺寸都应乘以α，然而五个开源3D-LLM的答案几乎不变，其平均尺度斜率介于-0.12到0.35之间，而真正进行测量的模型斜率应为1。部分原因在于训练数据：从2D分割提升而来的掩码通常只覆盖物体的一部分（ScanNet中只有29%的掩码是正确的），因此对整个物体进行测量反而会被判定为错误。我们使用LLM智能体Caliper来修复这些掩码，该智能体在ScanNet/ScanNet++实例中分别能找到90%/91%的正确掩码，并用SAM 2收紧掩码边界。我们将结果发布为Caliper-3D数据集。正确的标注不再惩罚测量行为，但模型只有在能够感知度量几何并已学会它时才会真正进行测量。Mask Readout模块暴露了……

    arXiv:2612.26381v1 Announce Type: cross  Abstract: 3D large language models (3D-LLMs) answer metric questions such as "how long is the couch?" from point clouds. We test whether they measure or recall: rescaling a scene by $\alpha$ multiplies every correct size by $\alpha$, yet the answers of five open 3D-LLMs barely move, with mean scale slopes between -0.12 and 0.35 where a model that measures has slope 1. Part of the cause lies in the training data: masks lifted from 2D segmentations usually cover only part of the object (only 29% of ScanNet masks are correct), so measuring the whole object is scored as an error. We repair the masks with an LLM agent, Caliper, which finds the right mask for 90% / 91% of ScanNet / ScanNet++ instances, and tighten their boundaries with SAM 2. We release the result as Caliper-3D Dataset. Correct labels stop penalizing measurement, but a model measures only if it can see metric geometry and has learned it. The Mask Readout module exposes the geometry of
    
[^88]: LLM智能体能否设计真实机器？一个无需参考答案的机械装配基准测试

    Can LLM Agents Design Real Machines? A Reference-Free Benchmark for Mechanical Assemblies

    [https://arxiv.org/abs/2612.26367](https://arxiv.org/abs/2612.26367)

    该论文提出了WatchYourSTEP基准测试，首次通过44项基于机械设计文献与标准的确定性检查，无需参考答案或AI评判，即可评估LLM智能体设计真实可装配、可运行机械组件的能力。

    

    大语言模型生成3D几何结构的能力日益增强，前沿模型现已能创建大型多体装配体，使机械设计成为其自然延伸的应用方向。然而，机械工程远不止3D建模：机器必须在现实中可用，而不仅仅存在于虚拟模型中——必须存在可行的装配顺序，且机器必须能在真实的制造公差下运行。当前的基准测试仅评估完美的、已装配好的模型，忽略了确保其实际可行性的设计规则。为填补这一空白，我们提出了WatchYourSTEP，一个包含20个开放式设计任务的基准测试，涵盖从液压泵到行星传动机构等任务，其中一些任务包含超过280个零件。一个确定性验证器通过44项基于机械设计文献与标准的检查来评判每个提交的作品，无需参考解决方案或AI评判者。我们发现前沿智能体在很大程度上能够对机械结构进行建模……

    arXiv:2612.26367v1 Announce Type: new  Abstract: LLMs have become increasingly capable of generating 3D geometry, with frontier models now creating large multi-body assemblies, making mechanical design a natural next application. However, mechanical engineering extends beyond 3D modeling: a machine must work in reality, not only in virtual models. A feasible assembly order must exist, and the machine must operate under real manufacturing tolerances. Current benchmarks evaluate only the perfect, already-assembled model, omitting the design rules that ensure its practical feasibility. To close this gap, we introduce WatchYourSTEP, a benchmark comprising 20 open-ended design tasks, ranging from a hydraulic pump to a planetary drive, some with over 280 bodies. A deterministic validator judges each submission through 44 checks grounded in machine-design literature and standards, without needing a reference solution or an AI judge. We find that frontier agents are largely able to model mecha
    
[^89]: 超越盲目算子：大语言模型作为进化符号回归中的语义引导者

    Beyond Blind Operators: Large Language Models as Semantic Guides in Evolutionary-Based Symbolic Regression

    [https://arxiv.org/abs/2612.26359](https://arxiv.org/abs/2612.26359)

    该论文提出SEER框架，每隔四代将遗传规划的父代选择、变异或生存操作委托给轻量级大语言模型GPT-4.1 mini，发现LLM引导的交叉/变异算子能以较低的token成本最一致地改善符号回归的验证前沿表现。

    

    遗传规划（GP）和其他进化方法仍然被广泛用于符号回归，但它们的算子和策略通常在整个运行过程中保持不变，且变异操作会随机地扰动和重组表达式。大语言模型（LLM）提供了一种使搜索过程更加信息化和动态化的途径。我们研究了低成本、轻量级的LLM在GP执行搜索时能贡献多少，哪些操作最能从其辅助中受益，以及需要付出怎样的token成本。为此，我们提出了SEER（语义进化方程回归），该方法每隔四代将父代选择、变异或生存选择委托给GPT-4.1 mini。我们在合成的并联电阻定律以及来自发酵罐和干摩擦旋转圆盘的含噪实验室数据上对SEER进行了评估。在匹配的GP运行快照中，LLM交叉/变异为验证前沿带来了最一致的改进。在完整运行中，它同样……

    arXiv:2612.26359v1 Announce Type: cross  Abstract: Genetic programming (GP) and other evolutionary methods remain widely used for symbolic regression, but their operators and strategies typically remain unchanged throughout a run, and variation perturbs and recombines expressions at random. Large language models (LLMs) offer a way to make this search informed and dynamic. We investigate how much a low-cost, lightweight LLM can contribute when GP performs the search, which operations benefit most from its assistance, and at what token cost. To this end, we introduce SEER (Semantic Evolutionary Equation Regression), which delegates parent selection, variation, or survival to GPT-4.1 mini every fourth generation. We evaluate SEER on a synthetic parallel-resistor law and noisy laboratory data from a fermenter and a disc rotating under dry friction. In matched GP-run snapshots, LLM crossover/mutation gives the most consistent improvement to the validation front. In complete runs, it also en
    
[^90]: LingDT-Decision-Extract：面向直接决策模型的统一多粒度学习

    LingDT-Decision-Extract: Unified Multi-granularity Learning for Direct Decision Models

    [https://arxiv.org/abs/2612.26357](https://arxiv.org/abs/2612.26357)

    该论文提出 LingDT-Decision-Extract，通过竞争性与非竞争性决策头将候选匹配扩展到词元级归属预测，并验证了跨粒度统一学习决策层匹配函数（UniDecision）能让序列级判断与词元级定位相互受益，从而在单次前向传播中完成动态模式下的信息抽取。

    

    基于候选匹配的直接决策模型在输入中对显式答案选项进行操作。动态模式下的信息抽取则提出了一个不同的问题：模型必须判断源文本是否包含与给定目标匹配的内容，以及存在多少个匹配片段及其出现的位置。我们提出了 LingDT-Decision-Extract，将候选匹配扩展到词元级的归属预测。我们设计了竞争性与非竞争性两种决策头：前者将每个词元分配给至多一个目标，而后者则允许不同目标之间存在重叠片段。两种决策头均能在单次骨干网络前向传播中恢复源文本片段。我们研究了序列级判断与词元级定位是否能从联合学习决策层匹配函数中受益。在非竞争性的内外标注（IO）设置下，我们将统一了跨粒度查询与键投影的 UniDecision 与 SepD 进行了比较。

    arXiv:2612.26357v1 Announce Type: new  Abstract: Direct decision models based on candidate matching operate over explicit answer options in the input. Information extraction under dynamic schemas poses a different problem: the model must determine whether the source text contains a match for a given target, and how many matching spans exist and where they occur. We introduce LingDT-Decision-Extract, which extends candidate matching to token-level membership prediction. We develop competitive and non-competitive decision heads: the former assigns each token to at most one target, while the latter accommodates overlapping spans across targets. Both recover source spans in a single backbone forward pass. We investigate whether sequence-level judgment and token-level localization benefit from jointly learning a decision-layer matching function. Under non-competitive inside-outside (IO) labeling, we compare UniDecision, which unifies query and key projections across granularities, with SepD
    
[^91]: 价值观并非单一标签：跨群体与跨情境的分布式价值观画像

    Values Are Not Single Labels: Distributional Value Profiling Across Groups and Contexts

    [https://arxiv.org/abs/2612.26341](https://arxiv.org/abs/2612.26341)

    提出分布式价值观画像框架，将群体价值观表示为表达模式、强度与价值间关系上的分布，并借助最优传输建模价值观随情境的结构化变化，以超越单标签式的粗糙刻画、更好地支持价值观对齐。

    

    人类的价值观并非单一标签，而是分布式的：它们因个体、情境以及与其他价值观的相互关系而变化。然而，大多数对齐方法仍然将群体层面的价值观压缩为标量分数或单一代表性目标，掩盖了群体内部的差异和情境依赖的表达方式。我们提出了“分布式价值观画像”，这是一个将群体层面的价值观表达表示为“表达模式、表达强度以及价值观之间相互关系”上的分布的框架。利用与文化、政治和宗教群体相关的大规模文本语料库，我们构建了刻画价值观如何被表达、被强调的程度以及它们之间如何相互关联的画像。随后，我们使用最优传输对这些画像中依赖情境的变化进行建模，揭示了价值观表达在不同情境下的结构化重分布。为了研究这些画像如何支持对齐，我们使用……（原文在此处截断）

    arXiv:2612.26341v1 Announce Type: new  Abstract: Human values are not single labels, but distributions: they vary across individuals, contexts, and their relationships with other values. Yet most alignment approaches still compress group-level values into scalar scores or single representative targets, obscuring within-group variation and context-dependent expression. We introduce Distributional Value Profiling, a framework for representing group-level value expression as distributions over expression modes, intensity, and inter-value relationships. Using large scale text corpora associated with cultural, political, and religious groups, we construct profiles that capture how values are expressed, how strongly they are emphasized, and how they relate to one another. We then model context-dependent shifts in these profiles using optimal transport, revealing structured redistributions of value expression across situations. To investigate how these profiles can support alignment, we use t
    
[^92]: 连续思维链中并行搜索的结构性极限

    Structural Limits of Parallel Search in Continuous Chain-of-Thought

    [https://arxiv.org/abs/2612.26327](https://arxiv.org/abs/2612.26327)

    该论文提出了一个统一理论，证明连续思维链中的并行搜索同时受几何容量上限（$d/\ln n$）与双线性注意力算子的三条耦合定律约束，从而化解了潜在推理文献中关于并行搜索可行与不可行的表面矛盾。

    

    我们为Transformer中的单向量连续思维递归引入了一个统一理论，以解决2025–2026年潜在推理文献中一个表面上的矛盾。构造性分析证明连续思维可以通过叠加执行并行广度优先搜索，并在梯度流下学会这种搜索；而实证审计则报告了单线程坍缩、混合冲蚀、或仅限于从头训练模型的宽度受限搜索。我们证明这些发现其实占据着由同一结构机制的不同边界区域，该机制由两堵“墙”控制：一是由假阳性吸收所导致的数量级为 $d/\ln n$ 的几何容量上限，二是列中心双线性注意力算子 $\Mt = \Pi U^{\top} K^{\top} Q U$ 的三条耦合定律。定律I证明了一个精确的平移不变“覆盖–干涉”守恒律，统一了注意力头维度与表示各向异性的瓶颈，表明 $H$ 个头（$Hh = d$）……

    arXiv:2612.26327v1 Announce Type: cross  Abstract: We introduce a unified theory of single-vector continuous-thought recurrence in Transformers to resolve an apparent contradiction in the 2025--2026 latent-reasoning literature. Constructive analyses prove that continuous thoughts can execute parallel breadth-first search by superposition and learn it under gradient flow, whereas empirical audits report single-threaded collapse, mixture washout, or width-limited search restricted to models trained from scratch. We show that these findings occupy distinct boundary regimes of one structural mechanism governed by two walls: a geometric capacity ceiling of order $d/\ln n$ with absorbing false positives, and three coupled laws of the column-centered bilinear attention operator $\Mt = \Pi U^{\top} K^{\top} Q U$. Law~I proves an exact shift-invariant coverage--interference conservation law unifying head-dimension and representation-anisotropy bottlenecks, showing that $H$ heads ($Hh = d$) cann
    
[^93]: 重新思考合成数据难度：生成模型偏好困难样本

    Rethinking Synthetic Data Hardness: Generative Models Favour Hard Samples

    [https://arxiv.org/abs/2612.26309](https://arxiv.org/abs/2612.26309)

    本研究挑战了“生成模型主要合成简单样本”的普遍假设，通过对扩散模型和 GAN 训练轨迹中合成数据难度谱的跟踪发现，合成数据始终比真实数据偏向更高难度，且即使生成器收敛后仍保留高难度偏向。

    

    优先考虑困难训练样本可以提升分类器在真实数据上的泛化能力，这也推动了近年来难度感知生成方法的发展。这些方法的前提假设是：标准生成模型主要合成简单样本。在本工作中，我们在 CIFAR-100 和 Tiny ImageNet 上，通过跟踪类条件扩散模型（EDM）和生成对抗网络（StyleGAN2-ADA）整个训练轨迹中合成数据的难度谱来检验这一假设。与普遍假设相反，我们发现合成数据在整个训练过程中相对于真实数据始终偏向更高的难度。随着生成器收敛以及图像保真度（FID 和 IS）的提升，合成数据的难度分布会向更简单的样本偏移，但即使在收敛时仍保留对更高难度的残余偏向。关键的是，在按难度分层的合成数据上训练分类器……（原文摘要在此处截断）

    arXiv:2612.26309v1 Announce Type: cross  Abstract: Prioritizing hard training samples improves classifier generalization on real data, which has motivated development of recent hardness-aware generative methods. These approaches operate under the premise that standard generative models predominantly synthesize easy samples. In this work, we test this assumption by tracking the hardness spectrum of synthetic data across the training trajectory of class-conditional diffusion models (EDM) and generative adversarial networks (StyleGAN2-ADA) on CIFAR-100 and Tiny ImageNet. Contrary to prevailing assumptions, we find that synthetic data remains consistently skewed toward higher hardness relative to real data throughout training. As generators converge and image fidelity (FID and IS) improves, the synthetic hardness distribution shifts toward easier samples, yet retains a residual bias toward higher difficulty even at convergence. Crucially, training classifiers on hardness-stratified synthet
    
[^94]: NLC$^2$：一个面向Visual Genome的词汇与语义谓词精炼流水线

    NLC$^2$: A Lexical and Semantic Predicate Refinement Pipeline for Visual Genome

    [https://arxiv.org/abs/2612.26301](https://arxiv.org/abs/2612.26301)

    本文提出NLC$^2$精炼流水线，通过规范化、词形还原和语义聚类等手段解决Visual Genome数据集中被长期忽视的谓词语义与词汇歧义问题，从而提升场景图生成任务的训练数据质量。

    

    场景图生成（SGG）已成为计算机视觉中的一项重要任务，其应用涵盖视觉理解、图像生成和机器人动作规划等领域。然而，训练数据依然稀缺：密集且准确的场景图标注制作成本高昂。作为SGG事实上的大规模基准，Visual Genome（VG）及其VG150子集存在已被广泛记录的质量问题，包括标注噪声大、不一致和不完整，以及谓词不平衡和严重的长尾效应。近期大多数工作都集中在减少谓词不平衡上。在本文中，我们解决了长期被忽视的语义和词汇歧义问题：许多谓词描述的是相同的视觉关系，但标注者的措辞不同，这迫使模型去区分实际上相同的类别。我们系统地分析了VG的谓词词汇，并提出了NLC$^2$——一个结合了规范化、词形还原和语义聚类等步骤的精炼流水线……

    arXiv:2612.26301v1 Announce Type: cross  Abstract: Scene Graph Generation (SGG) has become an important task in computer vision, with applications spanning visual understanding, image generation, and robotic action planning. Yet training data remains scarce: dense, accurate scene-graph annotation is costly to produce. The de facto large-scale benchmark for SGG, Visual Genome (VG) and its VG150 split, has well-documented quality issues, including noisy, inconsistent, and incomplete annotations, as well as predicate imbalance and strong long-tail effects. Most recent efforts focus on reducing predicate imbalance. In this paper, we address the often overlooked problem of semantic and lexical ambiguity: many predicates describe the same visual relation but differ in annotator wording, forcing models to distinguish effectively identical classes. We systematically analyze VG's predicate vocabulary and propose NLC$^2$, a refinement pipeline combining Normalization, Lemmatization, semantic Clu
    
[^95]: FHRFounder：跨感知模态的胎心监护基础模型

    FHRFounder: A Fetal Heart Rate Foundation Model across Sensing Modalities

    [https://arxiv.org/abs/2612.26290](https://arxiv.org/abs/2612.26290)

    本研究开发了跨感知模态的胎心监护基础模型FHRFounder，系统揭示了胎心监护数据对多胎妊娠、早产、剖宫产和低出生体重等多种母胎结局的预测价值，并证明其可与临床协变量互补以提升预测性能。

    

    胎心监护（FHR）被广泛用于评估胎儿的健康状况，但其在母体和胎儿各类结局中的预测价值尚未得到充分刻画。在本研究中，我们构建了一个临床队列，将来自11,385名参与者的61,140条常规胎心监护记录与多样化的临床表型相关联，并开发了FHRFounder——一个在约270,000条来自不同感知模态的标准化胎心监护序列上预训练的基础模型。通过使用共享编码器，我们系统性地研究了胎心监护在20个分类任务中的预测价值。预测性能在不同结局之间差异显著，其中多胎妊娠、早产、剖宫产和低出生体重的AUROC超过0.70。对于部分结局，胎心监护衍生的信息补充了常规可获得的临床协变量，将低出生体重的AUROC从0.632提升至0.724，将剖宫产的AUROC从0.680提升至0.734。

    arXiv:2612.26290v1 Announce Type: cross  Abstract: Fetal heart rate (FHR) monitoring is widely used to assess fetal well-being, yet its predictive value across maternal and fetal outcomes remains incompletely characterized. Here, we assembled a clinical cohort linking 61,140 routine FHR recordings from 11,385 participants to diverse clinical phenotypes and developed FHRFounder, a foundation model pretrained on approximately 270,000 standardized FHR sequences from different sensing modalities. Using a shared encoder, we systematically investigated the predictive value of FHR across 20 classification tasks. Predictive performance varied substantially across outcomes, with AUROCs exceeding 0.70 for multiple births, preterm birth, caesarean delivery, and low birthweight. FHR-derived information complemented routinely available clinical covariates for selected outcomes, increasing the AUROC from 0.632 to 0.724 for low birthweight and from 0.680 to 0.734 for caesarean delivery. The magnitude
    
[^96]: 奖励即所需：智能体AI系统的对抗性评估与加固

    Reward is All You Need for Adversarial Evaluation and Hardening of Agentic AI Systems

    [https://arxiv.org/abs/2612.26283](https://arxiv.org/abs/2612.26283)

    本文提出将强化学习作为智能体AI系统对抗性评估与加固的方法论基础，通过将对抗评估建模为序贯决策问题，无需获取目标系统梯度即可从系统级结果中优化攻击者策略。

    

    智能体AI系统的安全性与我们发现其漏洞的能力密不可分。在缺乏智能体AI系统通用鲁棒性保证的情况下，安全性必须针对具有特定能力的攻击者进行实证评估。此类评估的可信度取决于攻击者优化攻击并适应已部署防御措施的能力。然而，将模型、防护栏和外部工具组合成不可微分的系统，对传统的基于梯度的对抗优化方法构成了挑战，即使在白盒访问条件下也是如此。我们认为强化学习（RL）为解决这一问题提供了方法论基础。通过将对抗性评估表述为序贯决策问题，RL能够从可观察的系统级结果中恢复攻击者策略的基于梯度的优化，而无需通过目标系统获取梯度。我们正式建立了这一特性……

    arXiv:2612.26283v1 Announce Type: new  Abstract: The security of agentic AI systems is inseparable from our ability to discover their vulnerabilities. In the absence of general robustness guarantees for agentic AI systems, security must be assessed empirically against adversaries of specified capability. The credibility of such assessments depends on the adversary's ability to both optimize attacks and adapt to deployed defenses. However, the composition of models, guardrails, and external tools into non-differentiable systems challenges conventional gradient-based adversarial optimization, even under white-box access. We posit that reinforcement learning (RL) provides the methodological foundation for addressing this problem. By formulating adversarial evaluation as sequential decision-making, RL recovers gradient-based optimization of attacker policies from observable system-level outcomes, without requiring gradients through the target system. We formally establish this property for
    
[^97]: SP-LoRA：面向稳定-可塑性的基于LoRA持续学习的功能子空间分解

    SP-LoRA: Functional Subspace Decomposition for Stable-Plastic LoRA-based Continual Learning

    [https://arxiv.org/abs/2612.26269](https://arxiv.org/abs/2612.26269)

    论文提出SP-LoRA，通过功能子空间分解区分共享可迁移知识与任务特定适应方向，将基于LoRA持续学习的稳定性-可塑性困境重新界定为一个子空间分配问题。

    

    持续学习（CL）旨在使模型适应不断演变的任务，同时保留先前获得的知识。随着参数高效微调（PEFT）的兴起，低秩适应（LoRA）已成为对大型预训练模型进行持续适应的一种有前景的方法。然而，现有的基于LoRA的持续学习方法主要遵循隔离范式，即将任务更新相互分离以减少干扰。在这项工作中，我们证明这种隔离策略忽视了LoRA更新方向的功能性角色：共享子空间可以编码对未来任务有益的可迁移知识，而隔离的方向可能提供不足的适应能力。因此，基于LoRA的持续学习中的稳定性-可塑性困境不仅仅是一个优化问题，而本质上是一个子空间分配问题。受这一观察的启发，我们从特征子空间投影的角度重新审视LoRA，并提出了

    arXiv:2612.26269v1 Announce Type: cross  Abstract: Continual learning (CL) aims to adapt models to evolving tasks while preserving previously acquired knowledge. With the emergence of parameter-efficient fine-tuning (PEFT), Low-Rank Adaptation (LoRA) has become a promising approach for continual adaptation of large pretrained models. However, existing LoRA-based CL methods predominantly follow an isolation paradigm, where task updates are separated to reduce interference. In this work, we show that such an isolation strategy overlooks the functional roles of LoRA update directions: shared subspaces can encode transferable knowledge beneficial for future tasks, while isolated directions may provide insufficient adaptation capacity. Therefore, the stability--plasticity dilemma in LoRA-based CL is not merely an optimization issue, but fundamentally a subspace allocation problem. Motivated by this observation, we revisit LoRA from the perspective of feature-subspace projection and propose 
    
[^98]: 预测重采样的变分包装器

    Variational Wrapper for Predictive Resampling

    [https://arxiv.org/abs/2612.26240](https://arxiv.org/abs/2612.26240)

    提出变分包装器，通过构造辅助变分分布序列修复预测重采样中鞅性质被破坏导致的预测漂移问题，在不改动原始模型的前提下为神经网络实现有原则的不确定性量化。

    

    预测重采样可以通过反复插补未来数据，在无需显式指定先验和似然的情况下，为神经网络提供有原则的不确定性量化。鞅性质是该方法的核心，因为它确保重采样的预测收敛到一个稳定的信念状态，并且平均而言始终以当前预测为中心。然而，理论与实践之间仍存在相当大的差距。近期应用中的一个问题是，重采样可能违反这一性质，导致预测在模型自身生成的数据下发生漂移。在此，我们提出了一种通过变分包装器解决该问题的简单方法。该包装器保持原始模型和重采样过程完全不变，仅利用重采样得到的未来数据构造一个辅助的变分分布序列，以量化在给定查询点（如预测均值或类别概率）处预测器预测参数的不确定性。

    arXiv:2612.26240v1 Announce Type: cross  Abstract: Predictive resampling can enable principled uncertainty quantification for neural networks by repeatedly imputing future data, without explicitly specifying a prior and likelihood. The martingale property is central to this approach, as it ensures that the resampled predictions converge to a stable belief state and remain centered at the current prediction on average. However, there remains a substantial gap between theory and practice. One issue with recent applications is that resampling can violate this property, causing the predictions to drift under the model's own generated data. Here, we propose a simple fix to this via the variational wrapper. The wrapper leaves the original model and resampling intact and only uses the resampled future to construct an auxiliary sequence of variational distributions that quantifies uncertainty about the forecaster's predictive parameter at a given query, such as a predictive mean or class proba
    
[^99]: 在不使用其数据的情况下预测一项全国性调查

    Predicting a National Survey Without Its Data

    [https://arxiv.org/abs/2612.26238](https://arxiv.org/abs/2612.26238)

    该研究在不使用任何真实调查数据的前提下，利用基于大语言模型生成的20,000名合成受访者，评估了DeepMimic平台对西班牙CIS消费者信心调查22个变量和124个回答类别的预测保真度。

    

    我们评估了合成社会学平台DeepMimic的预测保真度，该平台基于生成的人生经历构建由大语言模型受访者组成的虚拟人群，并将其与西班牙社会学研究中心（CIS）2026年7月消费者信心调查（研究编号3575）进行对比。该合成样本（20,000名受访者）在生成过程中未使用该调查的任何信息，且该调查完全按其发布版本使用，采用官方权重，作者未做任何调整。对比涵盖22个变量和124个回答类别：家庭经济状况及其预期，以及完整的社会人口学特征。有关国民经济、劳动力市场和物价的问题被排除在外，因为此类评估已知受党派立场影响，而CIS样本未能重现选民的政党构成：回忆的2023年投票使执政党的比例被高估了十个百分点……

    arXiv:2612.26238v1 Announce Type: cross  Abstract: We evaluate the predictive fidelity of DeepMimic, a synthetic-sociology platform that builds populations of large-language-model respondents conditioned on generated life histories, against the July 2026 Consumer Confidence survey of the Spanish Centro de Investigaciones Sociol\'ogicas (CIS, study 3575). The synthetic sample (20,000 respondents) was produced without any information from that survey, and the survey is used exactly as published, with its official weights and no adjustment by the authors. The comparison covers 22 variables and 124 response categories: household economic situation and expectations, and the full sociodemographic profile. Questions on the national economy, the labour market and prices are excluded, because such assessments are known to be conditioned by partisanship and the CIS sample does not reproduce the political composition of the electorate: recalled 2023 vote over-represents the governing party by ten
    
[^100]: 知识还是记忆？基于训练截止日期之后表格数据的权重空间编程

    Knowledge or Memorisation? Weight-Space Programming on Post-Cutoff Tabular Data

    [https://arxiv.org/abs/2612.26234](https://arxiv.org/abs/2612.26234)

    该研究通过在LLM训练截止日期之后采集的表格数据上对比命名与盲测条件并设置阴性对照，证明权重空间编程中LLM的性能提升源于真实的领域知识而非对数据集的记忆。

    

    在权重空间编程（WSP）中，大语言模型（LLM）通过手工方式直接编写一个小型神经网络的权重，而不使用梯度下降。在表格数据上，近期研究发现这类网络与经过拟合训练的学习器相比具有竞争力，但这些评估使用的是LLM可能已经记住的公开基准数据集，因此无法区分领域知识与对数据集的识别。我们在9个二分类任务上测试了权重空间编程，这些任务基于模型训练截止日期之后（2026年7月至11月）记录的数据构建，每个任务都有一个命名版本和一个盲测版本（列名经过打乱和匿名化处理），另外还设有阴性对照。仅使用32行训练数据，Claude Opus 5.5 所编写的网络在命名版本下的ROC AUC比盲测版本高出0.046，这一现象出现在8/9个任务上（Wilcoxon检验 p=0.008；在我们报告的全部14次比较经过Holm校正后为0.086）。使用同一LLM的另外两种方式也显示出命名带来的相同增益，而阴性对照则保持在随机水平：知识确实……（摘要原文在此处截断）

    arXiv:2612.26234v1 Announce Type: cross  Abstract: In weight-space programming (WSP), a large language model (LLM) writes the weights of a small neural network by hand, without gradient descent. On tabular data, recent work finds that such networks are competitive with fitted learners, but it evaluates them on public benchmarks that the LLM may have memorised, so it cannot tell domain knowledge from recognition of the dataset. We test WSP on 9 binary classification tasks built from data recorded after the model's training cutoff (July-November 2026), each in a named version and in a blind version with scrambled, anonymous columns, plus a negative control. With 32 training rows, Claude Opus 5.5 writes networks whose ROC AUC is 0.046 higher with names than without, on 8/9 tasks (Wilcoxon p = 0.008; 0.086 after Holm correction over all 14 comparisons we report). Two other ways of using the same LLM show the same gain from names, and the negative control stays at chance: the knowledge carr
    
[^101]: 重新思考潜空间推理方法：潜空间推理大语言模型尚未利用Token连续性

    Rethinking Latent Reasoning Methods: Latent Reasoning LLMs Have Not Taken Advantage of Token Continuity

    [https://arxiv.org/abs/2612.26220](https://arxiv.org/abs/2612.26220)

    研究发现当前的潜空间推理大语言模型并未真正利用连续Token的输入相关性——即使向量量化使潜空间Token坍缩为与输入无关的位置固定向量，模型仍能保持绝大部分推理准确率。

    

    潜空间推理方法用连续的隐状态取代显式的思维链，其动机在于认为连续的潜空间Token是比离散Token更丰富的推理媒介。我们检验了当前方法是否真正利用了这种连续性，即其准确率是否依赖于所传递潜空间状态随输入的变化。我们采用向量量化（VQ）作为干预手段，应用于CODI、Coconut及其SIM-CoT监督变体，在训练条件基本一致的前提下，强制每个潜空间状态通过一个小型的位置特定码本。我们的主要发现是：即使该接口发生坍缩，潜空间推理依然保持其准确率——码本迅速坍缩为每个位置仅有一个活跃向量，使得所有输入都接收到相同的潜空间Token，但量化后的模型仍保留了连续版本模型的大部分准确率（在Llama-3.2-1B上，CODI的平均准确率为41.56对41.94，且在……）

    arXiv:2612.26220v1 Announce Type: cross  Abstract: Latent reasoning methods replace explicit chain-of-thought with continuous hidden states, motivated by the view that continuous latent tokens are a richer medium for reasoning than discrete tokens. We test whether current methods take advantage of this continuity, i.e., whether their accuracy depends on input-dependent variation of the communicated latent states. Using vector quantization (VQ) as an intervention on CODI, Coconut, and their SIM-CoT-supervised variants, we force each latent state through a small position-specific codebook under otherwise matched training. Our main finding is that latent reasoning keeps its accuracy even when this interface collapses: the codebooks rapidly collapse to a single active vector per position, so every input receives the same latent tokens, yet the quantized models retain most of the accuracy of their continuous counterparts (41.56 vs. 41.94 average accuracy for CODI on Llama-3.2-1B, and within
    
[^102]: 数字世界模型：通过学习基础设施的物理规律实现云端预见

    Digital World Models: Foresight on Cloud by Learning the Physics of Infrastructure

    [https://arxiv.org/abs/2612.26213](https://arxiv.org/abs/2612.26213)

    本文提出数字世界模型（DWM），通过将云端系统负载、API调用和遥测数据建模为动力系统，实现对云基础设施事件的提前预测和真实云场景生成，将云端维护从被动响应转变为主动预防。

    

    我们提出了数字世界模型，这是一类新颖的世界模型家族，用于学习云的物理规律。云基础设施停机每年已造成数千亿美元的损失，而AI智能体正以机器速度加剧系统故障和安全漏洞，使维护工作面临挑战。现有解决方案依赖于可观测性并且是被动响应式的，只能在事故发生后才检测到问题。世界模型可以让物理AI预测行动的后果，这在现实世界中已得到应用（例如机器人和自动驾驶汽车）。在云端，我们将系统负载、API调用和遥测数据建模为一个动力系统。我们提出了两个DWM：（1）cloud-1，一个潜在预测模型，旨在学习环境如何响应用户和智能体，通过提前预测事件来防止事故发生并使系统保持健康状态。（2）cloud-g，一个扩散模型，可生成真实的云场景并充当模拟器。我们评估了……

    arXiv:2612.26213v1 Announce Type: new  Abstract: We introduce Digital World Models (DWMs), a family of novel world models that learn the physics of clouds. Cloud infrastructure downtime already costs hundreds of billions of dollars a year, while AI agents are increasing system failures and security breaches at machine speed, making maintenance challenging. Existing solutions rely on observability and are reactive. They detect incidents only after they happen. World models let physical AI predict consequences of actions, in the real world (e.g., robotics and self-driving cars). In the cloud, we model system load, API calls and telemetry as a dynamical system. We present two DWMs: (1) cloud-1, a latent predictive model, designed to learn how an environment responds to users and agents, predicts events ahead of time to prevent incidents and maintain systems in a healthy state. (2) cloud-g, a diffusion model that generates realistic cloud scenarios and serves as a simulator. We evaluate th
    
[^103]: 在Text2SPARQL 2026上改进ARUQULA与从零重建：当“更少”还不是“更多”之时

    Refining ARUQULA vs. Rebuilding It from Scratch at Text2SPARQL 2026: When Less Is Not (Yet) More

    [https://arxiv.org/abs/2612.26198](https://arxiv.org/abs/2612.26198)

    本文在Text2SPARQL 2026挑战赛中提交并对比了两个基于工具的LLM智能体——改进版ARUQULA与基于LangGraph的从零重写版本，以坦诚的工程复盘方式分享实践经验。

    

    RDF知识图谱正变得越来越重要，但使用SPARQL查询它们可能相当困难。因此，第二届Text2SPARQL挑战赛旨在评估将自然语言问题转换为针对给定RDF知识图谱的有效SPARQL查询的系统。我们为该挑战赛提交并在此讨论了两个配备若干工具的大语言模型（LLM）智能体：一个经过更新的ARUQULA，以及一个基于LangGraph和工具调用的全新重写版本。本文的目标并非提供深入的架构分析，而是一次坦诚的工程复盘。

    arXiv:2612.26198v1 Announce Type: cross  Abstract: RDF Knowledge Graphs get more and more important, but querying them with SPARQL can get quite difficult. Thus the second Text2Sparql challenge evaluates systems to translate natural language questions into valid SPARQL queries for a given RDF Knowledge Graph. We submitted and discuss here two LLM agents with some tools for this challenge: an updated ARUQULA and a clean rewrite based on LangGraph and tool calls. The goal of this paper is not to provide a deep architectural analysis, but an honest engineering post-mortem.
    
[^104]: PhiMixer：面向长期时间序列预测的预测起点相位条件化

    PhiMixer: Forecast-Origin Phase Conditioning for Long-Term Time-Series Forecasting

    [https://arxiv.org/abs/2612.26191](https://arxiv.org/abs/2612.26191)

    提出轻量级相位条件化架构PhiMixer，利用预测起点相位调制时间与跨通道处理，通过节律感知相对注意力（RRF）和相位感知低秩通道混合器（PILCM）捕捉周期性依赖，在12个长期时间序列预测基准中的多数上取得最佳平均性能。

    

    多元时间序列预测涉及时间依赖性和跨通道依赖性，其动态特性会随周期性循环而变化。我们研究预测起点相位是否能够作为一种条件信号，使预测变换适应潜在的节律状态。我们提出了PhiMixer，一种轻量级的相位条件化架构，它从输入中分离出可学习的多周期循环分量，并利用预测起点相位来调制时间维度和跨通道处理。其节律感知相对注意力（RRF）捕捉周期性时间结构，而相位感知低秩通道混合器（PILCM）生成依赖相位的低秩通道变换，无需密集的O(C²)交互。在所比较的方法中，PhiMixer在12个基准中的6个上取得了最佳平均MSE，在12个基准中的8个上取得了最佳平均MAE。消融实验表明，主动相位条件化带来了持续的增益。

    arXiv:2612.26191v1 Announce Type: new  Abstract: Multivariate time-series forecasting involves temporal and cross-channel dependencies whose dynamics can vary across recurring cycles. We investigate whether forecast-origin phase can serve as a conditioning signal for adapting forecasting transformations to the underlying rhythmic state. We introduce PhiMixer, a lightweight phase-conditioned architecture that separates learnable multi-period cyclic components from the input and uses forecast-origin phase to modulate temporal and cross-channel processing. Its rhythm-aware relative attention (RRF) captures periodic temporal structure, while the Phase-Informed Low-Rank Channel Mixer (PILCM) generates phase-dependent low-rank channel transformations without dense O(C^2) interactions. PhiMixer achieves the best average MSE on 6 of 12 benchmarks and the best average MAE on 8 of 12 benchmarks among the compared methods. Ablation studies show that active phase conditioning provides consistent g
    
[^105]: VideoFoundry：一个用于可扩展视频收集与标注的自演化智能体数据引擎

    VideoFoundry: A Self-Evolving Agentic Data Engine for Scalable Video Collection and Annotation

    [https://arxiv.org/abs/2612.26190](https://arxiv.org/abs/2612.26190)

    VideoFoundry是一个自演化的智能体数据引擎，通过联合自动化视频收集与标注，并利用目标VideoLLM的反馈持续优化搜索与标注策略，从而以最少的人工干预为目标基准构建领域相关的训练数据。

    

    将视频大语言模型（VideoLLM）适配到新领域和新任务，需要包含相关视频和可靠标注的大规模训练数据，然而人工构建此类数据既费力又成本高昂。近年来基于大语言模型（LLM）智能体的流水线实现了视频标注的自动化，但它们通常依赖于预先收集的视频池以及固定的标注策略来进行质量控制，而不是利用来自目标VideoLLM的反馈。为解决这些局限性，我们提出了VideoFoundry，这是一个自演化的智能体数据引擎，它将视频收集与标注联合自动化，以最少的人工干预为目标基准构建领域相关的训练数据。VideoFoundry包含一个视频收集器，利用基准描述从YouTube检索视频；还包含一个视频标注器，为所收集的视频生成标注。收集器基于……迭代地优化搜索查询（摘要在此处被截断）。

    arXiv:2612.26190v1 Announce Type: cross  Abstract: Adapting Video Large Language Models (VideoLLMs) to new domains and tasks requires large-scale training data comprising relevant videos and reliable annotations, yet manually constructing such data is labor-intensive and prohibitively expensive. Recent agentic pipelines automate video annotation using LLM-based agents, but typically rely on pre-collected video pools and fixed annotation policies for quality control rather than feedback from the target VideoLLM. To address these limitations, we propose VideoFoundry, a self-evolving agentic data engine that jointly automates video collection and annotation to construct domain-relevant training data for a target benchmark with minimal human intervention. VideoFoundry comprises a video collector that retrieves videos from YouTube using benchmark descriptions and a video annotator that generates annotations for the collected videos. The collector iteratively refines search queries based on 
    
[^106]: V-PVA：面向血管特异性颅内动脉瘤分割的任务对齐血管条件化方法

    V-PVA: Task-Aligned Vascular Conditioning for Vessel-Specific Intracranial Aneurysm Segmentation

    [https://arxiv.org/abs/2612.26183](https://arxiv.org/abs/2612.26183)

    提出V-PVA方法，利用预测的血管信息显式执行血管引导的提议生成、组件级验证与解剖学分配，实现同时完成病灶勾画与解剖定位的血管特异性颅内动脉瘤分割。

    

    颅内动脉瘤是脑动脉的局灶性扩张，其破裂可引发蛛网膜下腔出血。临床评估在判断破裂风险和制定治疗方案时，会综合考虑动脉瘤的大小、形态及动脉位置。因此，颅内动脉瘤分析既需要对病灶进行勾画，也需要进行解剖学定位。直接的血管特异性分割可在单一稠密输出中同时预测病灶范围与解剖学身份，但病灶搜索、候选排除和位置分配实际上依赖于不同的血管证据。为了将这些决策显式化，我们提出了V-PVA（血管引导的提议、验证与分配）方法，该方法利用预测的血管信息进行类别无关的提议生成、组件级验证和解剖学位置分配，同时保留被接受提议的边界。在包含334例训练、41例验证和41例留出CTA/MRA病例的内部TopAneu-26数据划分上，V-PVA在留出集上取得了……

    arXiv:2612.26183v1 Announce Type: cross  Abstract: Intracranial aneurysms are focal dilations of cerebral arteries whose rupture can cause subarachnoid hemorrhage. Clinical evaluation considers aneurysm size, morphology, and arterial location when assessing rupture risk and treatment options. Intracranial aneurysm analysis therefore requires both lesion delineation and anatomical localization. Direct vessel-specific segmentation predicts lesion extent and anatomical identity in one dense output, although lesion search, candidate rejection, and location assignment draw on different vascular evidence. To make these decisions explicit, we propose V-PVA (Vessel-guided Proposal, Verification, and Assignment), which uses predicted vessel information for class-agnostic proposal, component-level verification, and anatomical assignment while preserving accepted proposal boundaries. On an internal TopAneu-26 split of 334 training, 41 validation, and 41 held-out CTA/MRA cases, V-PVA achieved held
    
[^107]: DeepRisk：一个连接气候模型输出与资产级基础设施风险的端到端人工智能框架

    DeepRisk: An end-to-end AI framework linking climate model output to asset-level infrastructure risk

    [https://arxiv.org/abs/2612.26174](https://arxiv.org/abs/2612.26174)

    DeepRisk是首个端到端链接气候模型输出与资产级基础设施风险的AI框架，通过扩散模型和Transformer实现两级降尺度并结合物理洪水模型，首次系统评估了物理气候模型与AI气候模拟器在气候强迫变化下对交通基础设施的热浪与洪涝风险。

    

    针对基础设施的气候风险评估通常将气候模型、降尺度方法和损伤模型串联起来，其中每个组件各自独立验证。这种做法是否能保证可靠的风险估计仍然未经检验。在此，我们提出了DeepRisk——一个端到端框架，它利用扩散模型将气候模型输出降尺度到约25公里分辨率，并利用基于Transformer的回归模型将美国本土范围内的结果进一步细化到约3公里分辨率，进而评估德克萨斯州加尔维斯顿县道路、桥梁和铁路的热浪与雨水型洪涝风险，其中降水通过基于物理的流体动力学洪水模型转换为淹没深度。我们将该框架应用于基于物理的社区地球系统模型（Community Earth System Model）以及两个人工智能气候模拟器（LUCIE-3D和ACE2），在控制强迫和海表温度均匀升高4K的情景下进行测试。在控制强迫下，所有模型的降尺度温度场与再分析数据相一致（摘要在此处截断）。

    arXiv:2612.26174v1 Announce Type: cross  Abstract: Climate risk assessments for infrastructure chain a climate model, a downscaling method, and a damage model, where each component is validated on its own. Whether this guarantees a reliable risk estimate remains untested. Here, we introduce DeepRisk, an end-to-end framework that projects climate model outputs to about 25~km with a diffusion model and to about 3~km over the contiguous United States with a Transformer-based regression model, and to heat and pluvial-flood risk for the roads, bridges, and railways of Galveston County, Texas, where precipitation is converted to inundation depth by a physics-based hydrodynamic flood model. We apply it to the physics-based Community Earth System Model and to two artificial intelligence climate emulators, LUCIE-3D and ACE2, under control forcing and a uniform 4~K increase in sea surface temperature. Under control forcing, the downscaled temperature fields of all models agree with reanalysis an
    
[^108]: DiffuSchEd：基于仅编码器扩散模型的隐空间作业车间调度方法

    DiffuSchEd: Encoder-only Diffusion for Job Shop Scheduling in Latent Solution Space

    [https://arxiv.org/abs/2612.26156](https://arxiv.org/abs/2612.26156)

    提出DiffuSchEd，一种用于作业车间调度问题的仅编码器扩散模型，在潜在解空间中直接预测完整的解表示，突破了传统调度方法逐步决策与环境交互交织的局限，实现对完整解的高效精炼。

    

    作业车间调度问题（JSSP）是一个经典的组合优化任务，其特点是工序先后顺序约束与机器容量约束高度耦合。尽管近年来基于学习的调度方法遵循顺序构建或迭代改进两种范式，但它们通常采用仅解码器或编码器-解码器框架实现，将逐步的神经决策与调度环境交互交织在一起，从而限制了对完整解的高效精细化。在本文中，我们通过提出面向JSSP的DiffuSchEd来解决这一局限。我们形式化了其底层的仅编码器学习流程，该流程在潜在解空间中预测完整的解表示，并通过解码将其映射到可行解空间。我们利用析取图中的工序关系来实例化该框架，并围绕该表示联合设计了三个相互依赖的组件（解编……

    arXiv:2612.26156v1 Announce Type: cross  Abstract: The Job Shop Scheduling Problem (JSSP) is a classical combinatorial optimization task characterized by heavily coupled precedence and machine capacity constraints. While recent learning-based methods in scheduling follow either sequential construction or iterative improvement paradigms, they are typically implemented with decoder-only or encoder-decoder frameworks that interleave step-wise neural decisions with scheduling environment interactions, limiting efficient refinement of complete solutions. In this paper, we address this limitation by proposing DiffuSchEd for JSSP. We formalize its underlying encoder-only learning pipeline, which predicts complete solution representations in a latent solution space and maps them to feasible solution space through decoding. We instantiate this framework using the operation relations of a disjunctive graph and jointly design three interdependent components around this representation (solution en
    
[^109]: TideCache：面向扩散语言模型中插入-删除编辑的无训练KV缓存

    TideCache: Training-free KV Caching for Insertion-Deletion Editing in Diffusion Language Models

    [https://arxiv.org/abs/2612.26137](https://arxiv.org/abs/2612.26137)

    提出了首个无需训练的KV缓存架构TideCache，专门解决可变长度扩散语言模型在插入-删除编辑过程中因标记绝对位置偏移导致旋转相位失效的问题，从而在动态编辑场景下加速推理并保持准确率。

    

    扩散语言模型为文本生成提供了一种具有竞争力的非自回归方法，但其迭代去噪过程计算成本高昂，这促使近期研究通过在去噪步骤间复用键值状态来加速推理。虽然标准KV缓存对静态序列效果良好，但对于日益增多的一类在生成过程中动态插入和删除标记的可变长度扩散语言模型却失效了。我们观察到，由于任何序列中间的编辑都会改变先前缓存标记的绝对位置，由此导致的旋转相位失效会显著干扰下游预测并严重降低准确率。为解决这一限制，我们提出了TideCache，这是首个专门为可变长度扩散语言模型中的插入-删除编辑设计的无需训练的KV缓存架构。TideCache消除了由长度修改引入的缓存失效的两大主要来源……

    arXiv:2612.26137v1 Announce Type: cross  Abstract: Diffusion language models (DLMs) offer a competitive non-autoregressive approach to text generation, but their iterative denoising process is computationally expensive, prompting recent studies to accelerate inference by reusing key-value states across denoising steps. While standard KV caching works well for static sequences, it fails for a growing class of variable-length DLMs that dynamically insert and delete tokens during generation. We observe that because any mid-sequence edit shifts the absolute positions of previously cached tokens, the resulting invalidation of their rotary phase significantly disrupts downstream predictions and severely degrades accuracy. To address this limitation, we propose TideCache, the first training-free KV caching architecture specifically designed for insertion-deletion editing in variable-length DLMs. TideCache eliminates the two primary sources of cache staleness introduced by length modifications
    
[^110]: 当对抗证据被部分移除时：视觉令牌压缩下的鲁棒目标迁移攻击

    When Adversarial Evidence Is Partially Removed: Robust Targeted Transfer Attacks Under Visual Token Compression

    [https://arxiv.org/abs/2612.26129](https://arxiv.org/abs/2612.26129)

    该论文将对抗扰动单元建模为合作博弈中的参与者，利用Shapley交互量化单元间的贡献与依赖关系，揭示了视觉令牌压缩削弱目标攻击鲁棒性的内在机制，并据此提升攻击在压缩下的鲁棒迁移能力。

    

    视觉令牌压缩提升了大型视觉语言模型（LVLM）的运行效率，但同时也改变了哪些对抗证据能够到达语言模型。在全令牌集合上优化的目标攻击，往往通过协同适配的局部扰动单元来编码目标语义。压缩会抑制其中部分证据，并破坏被抑制单元与保留单元之间的协作效应，从而降低攻击的鲁棒性与可迁移性。为了进一步探究大型视觉语言模型在视觉令牌压缩下面临的安全风险，我们将局部扰动单元形式化为合作博弈中的参与者，并利用Shapley交互来量化它们在扰动联盟中的贡献与依赖关系。同时，我们的分析揭示：即使控制了全令牌攻击强度以及压缩后保留的对抗证据，更强的单元间交互仍然一致地对应着……（摘要在此处不完整）

    arXiv:2612.26129v1 Announce Type: cross  Abstract: Visual-token compression improves the efficiency of large vision-language models (LVLMs), but also changes which adversarial evidence reaches the language model. Targeted attacks optimized over the full token set often encode target semantics through co-adapted local perturbation units. Compression suppresses part of this evidence and removes the cooperative effects between suppressed and retained units, thereby reducing attack robustness and transferability. To further investigate the security risks faced by LVLMs under visual-token compression, we formulate local perturbation units as players in a cooperative game and use Shapley interaction to quantify their contributions and dependencies within the perturbation coalition. Meanwhile, our analysis reveals that, even after controlling for full-token attack strength and the adversarial evidence retained after compression, stronger inter-unit interaction consistently corresponds to a la
    
[^111]: 闭环：面向离线偏好强化学习的训练感知主动偏好查询

    Closing the Loop: Training-Aware Active Preference Querying for Offline Preference-Based RL

    [https://arxiv.org/abs/2612.26113](https://arxiv.org/abs/2612.26113)

    该论文提出训练感知的主动偏好查询方法（APQ），将离线偏好强化学习建模为闭环学习过程，通过把固定查询预算分配到多轮并根据策略训练的动态需求自适应地进行偏好查询，从而突破静态偏好集合的覆盖局限并提升策略性能。

    

    离线偏好强化学习（PbRL）从离线数据集和有限的偏好标注中学习奖励函数，从而避免了手动设计奖励和额外的环境交互。现有的离线PbRL方法通常将偏好查询与策略优化解耦，专注于在给定固定偏好数据集的情况下进行奖励建模和离线策略学习。然而，偏好集合的覆盖范围从根本上限制了可实现的策略性能，而静态的偏好集合可能无法匹配所学习策略不断变化的监督需求。为了应对这两个挑战，我们引入主动学习的视角，将离线PbRL表述为一个闭环学习过程，并提出了训练感知的主动偏好查询方法（APQ）。APQ将固定的查询预算分配到多个轮次中，使偏好查询能够适应策略训练不断变化的需求。在每一轮中，APQ会……（原文摘要在此处截断）

    arXiv:2612.26113v1 Announce Type: cross  Abstract: Offline preference-based reinforcement learning (PbRL) learns reward functions from offline datasets and limited preference annotations, avoiding manual reward design and additional environment interaction. Existing offline PbRL methods typically decouple preference querying from policy optimization, focusing on reward modeling and offline policy learning given a fixed preference dataset. However, the coverage of the preference set fundamentally constrains the attainable policy performance, while a static set may fail to match the evolving supervision needs of the learned policy. To address these two challenges, we introduce an active learning perspective that formulates offline PbRL as a closed-loop learning process and propose Training-Aware Active Preference Querying (APQ). APQ distributes a fixed query budget across multiple rounds, allowing preference querying to adapt to the changing needs of policy training. At each round, APQ s
    
[^112]: 当错误的草稿残留时：面向数学推理的马尔可夫一致性策略优化

    When a Wrong Draft Lingers: Markov-Consistent Policy Optimization for Math Reasoning

    [https://arxiv.org/abs/2612.26098](https://arxiv.org/abs/2612.26098)

    提出马尔可夫一致性策略优化（MPO），通过重放成功续写并训练策略在去除错误草稿后匹配预测，将同题错误草稿对数学推理准确率的干扰差距从20.63个百分点降至8.33个百分点。

    

    模型接收到一道数学题、一个被放弃的尝试，以及一个可以据此完成解答的工作状态。被放弃的尝试还会带来多大影响？我们将同一问题上的错误尝试与另一问题上等长的尝试进行对比。在63道MATH开发题目上，一个经GRPO训练的Qwen3-4B求解器在把无关尝试替换为同题错误时会损失20.63个准确率百分点。我们提出马尔可夫一致性策略优化。该方法将一次成功的续写重放两次，并训练暴露于错误的策略，使其预测与去除草稿后的预测相匹配。在相同的生成预算下，MPO将这一差距缩小至8.33个百分点，主要手段是提高在同题错误存在时的准确率。在第二个开发面板上，变化方向一致，但区间包含零。在公开的Minerva题目上，无论有无草稿，准确率均有所提升，但差距反而扩大。这些结果区分……

    arXiv:2612.26098v1 Announce Type: new  Abstract: A model receives a math problem, a discarded attempt, and a working state from which it can finish the solution. How much does the discarded attempt still matter? We compare an incorrect attempt on the same problem with an equally long attempt on another problem. On 63 MATH development questions, a GRPO-trained Qwen3-4B solver loses 20.63 accuracy points when the unrelated attempt is replaced by the same-problem error. We introduce Markov-Consistent Policy Optimization (MPO). It replays a successful continuation twice and trains the policy exposed to the error to match its predictions with the draft removed. At equal generation budgets, MPO reduces this difference to 8.33 points, primarily by improving accuracy with same-problem errors. On a second development panel the direction agrees, with an interval that includes zero. On public Minerva problems, accuracy improves with and without the draft, yet the gap grows. These results distingu
    
[^113]: 屏幕时间不等于世界时间：用双时钟理解时间不同步的视频

    Screen Time Is Not World Time: Two Clocks for Understanding Temporally Desynchronized Video

    [https://arxiv.org/abs/2612.26095](https://arxiv.org/abs/2612.26095)

    论文揭示开源视觉语言模型混淆“屏幕时间”与“世界时间”的盲点，将时间不同步视频理解形式化并通过屏幕到世界的时钟映射建模，构建了包含17,724个问题的TwoclockBench基准，发现开源模型最高仅得57.9%。

    

    我们揭示了开源视觉语言模型在视频理解中的一个盲点：将屏幕时间误认为世界时间。一段视频包含两个时钟：屏幕时间，即某一帧在播放条上的位置；世界时间，即所描绘事件实际展开的顺序与节奏。回放、慢动作和冷开场等剪辑手法常常使这两个时钟分离，然而开源模型在回答问题时却表现得好像这两个时钟始终一致。我们将该问题形式化为“时间不同步视频理解”，通过屏幕到世界的时钟映射进行建模，其核心是只有依靠世界时钟才能正确回答的时钟敏感问题。在经过剪辑的视频中对事件进行计数、排序或计时都需要世界时钟。由于现有基准无法单独衡量这一能力，我们构建了TwoclockBench，包含来自五个常见领域的2,867个视频和17,724个问题。我们发现九个近期的开源模型在时钟敏感问题上的得分最高仅为57.9%。

    arXiv:2612.26095v1 Announce Type: cross  Abstract: We expose a blind spot of open-source vision-language models in video understanding: mistaking screen time for world time. A video carries two clocks: screen time, the position of a frame on the playback bar, and world time, the actual order and pace in which the depicted events unfold. Editing techniques such as replays, slow motion and cold opens routinely pull them apart, yet open-source models answer as if the two clocks always agreed. We formalize this problem as temporally desynchronized video understanding with a screen-to-world clock map, centered on clock-sensitive questions that only the world clock answers correctly. Counting, ordering or timing events in edited video requires the world clock. Since current benchmarks do not isolate this ability, we build TwoclockBench, with 17,724 questions on 2,867 videos from five common domains. We find that nine recent open-source models score at most 57.9\% on clock-sensitive questions
    
[^114]: 分布模糊下第一价格智能体市场的无政府代价

    Price of Anarchy in First-Price Agentic Markets under Distributional Ambiguity

    [https://arxiv.org/abs/2612.26081](https://arxiv.org/abs/2612.26081)

    该论文首次推导了分布模糊（覆盖率 κ）下第一价格智能体拍卖市场的精确无政府代价：均衡福利份额随 κ 按 √(2κ) 从零增长、完全覆盖时达到贝叶斯基准 1−1/e，三个提供商即可逼近该界限，且任意正利润容忍度下近似均衡均存在。

    

    我们推导了将请求分配给模型提供商的第一价格拍卖的精确无政府代价。每个提供商知道自身扣除成本后的预期收益，并在包含竞争对手价值的真实条件分布的预测集合上最大化最坏情况下的预期利润。覆盖率 κ 要求每个预测在以提供商自身价值为条件的情形下，对每个事件赋予至少其真实概率 κ 比例的概率。精确均衡处的精确福利份额在 κ=0 时为零，在 κ 接近零时按 √(2κ) 增长，并在完全覆盖时达到贝叶斯基准 1−1/e。三个提供商就足以在每个覆盖率水平上逼近该界限。我们证明，在有限价值集合和连续出价的条件下，对任意正的利润容忍度都存在近似均衡。在固定正覆盖率下，福利界限包含一个与该容忍度成比例的附加惩罚。在由 EmbedLLM 评估构建的两个市场中……

    arXiv:2612.26081v1 Announce Type: cross  Abstract: We derive the sharp price of anarchy for first-price auctions that assign requests to model providers. Each provider knows its own expected reward net of cost and maximizes worst-case expected profit over forecasts that include the true conditional distribution of rival values. Coverage $\kappa$ requires each forecast to assign every event at least a fraction $\kappa$ of its true probability conditional on the provider's own value. The sharp welfare share at exact equilibrium is zero at $\kappa=0$, grows as $\sqrt{2\kappa}$ near zero, and reaches the Bayesian benchmark $1-1/e$ at full coverage. Three providers suffice to approach the bound at every coverage level. We show that with finite value sets and continuous bids, approximate equilibria exist at every positive profit tolerance. At fixed positive coverage, the welfare bound has an additive penalty proportional to that tolerance. In two markets constructed from EmbedLLM evaluations
    
[^115]: 玩具挑战：视觉智能体对基本动作能力的掌握程度如何？

    Toy Challenge: How Well Have Visual Agents Mastered Basic Action Abilities?

    [https://arxiv.org/abs/2612.26079](https://arxiv.org/abs/2612.26079)

    该论文提出“玩具挑战”基准，通过107个源自真实儿童玩具、纯视觉反馈且无文本提示的交互任务，将基本动作能力分为感知、控制、探索和归纳四个层级进行诊断，揭示前沿AI模型在幼儿都能掌握的基本物理交互上仍存在显著短板。

    

    前沿AI智能体如今在竞赛数学、编程和静态视觉推理方面已表现出色。然而，在人类幼儿时期即可掌握的最简单的物理交互上，它们仍然表现不佳。现有基准测试要么只测试不含操作的被动感知，要么将基本动作与领域知识、长程规划和机器人实体形态纠缠在一起，导致基本动作能力在很大程度上未能得到诊断。基于幼儿游戏，我们将信息使用——识别可见属性（L1：感知）和执行精确动作（L2：控制）——与信息获取——揭示隐藏状态（L3：探索）和从反馈中推断可复用规则（L4：归纳）——分离开来。我们通过“玩具挑战”将这一分类体系具体化，该基准包含107个源自真实儿童玩具的交互任务，在纯视觉反馈下进行，不含任何文本状态或奖励提示。我们对10个前沿模型在22种推理配置下进行了评估。

    arXiv:2612.26079v1 Announce Type: new  Abstract: Frontier AI agents now excel in competition math, coding, and static visual reasoning. However, on the simplest physical interactions humans master in early childhood, they still struggle dramatically. Existing benchmarks either test passive perception without manipulation or entangle basic actions with domain knowledge, long-horizon planning, and robot embodiments, leaving basic action abilities largely undiagnosed. Grounded in early-childhood play, we separate Information Use -- recognizing visible properties (L1: Perception) and executing precise movements (L2: Control) -- from Information Acquisition -- uncovering hidden states (L3: Exploration) and inferring reusable rules from feedback (L4: Induction). We operationalize this taxonomy in Toy Challenge, 107 interactive tasks derived from real children's toys under pure visual feedback with zero textual state or reward hints. Evaluating 10 frontier models across 22 reasoning configura
    
[^116]: 轻量级网络入侵检测系统中最坏情况对抗防御保障的网络演算框架

    A Network Calculus Framework for Worst-Case Adversarial Defense Guarantees in Lightweight Network Intrusion Detection Systems

    [https://arxiv.org/abs/2612.26068](https://arxiv.org/abs/2612.26068)

    本文提出基于网络演算的最坏情况分析框架，为轻量级网络入侵检测系统推导出未检出恶意流量总量与检测延迟的闭式界，并据此设计了即使攻击者操纵载荷大小也能保证服务速率不低于静态阈值的自适应检测阈值策略。

    

    基于机器学习的网络入侵检测系统（NIDS）通常以召回率和精确率来评判。这些以流数量计算的指标可能在未检出恶意流量的总量发生巨大变化时几乎保持不变。本文利用网络演算对该总量在最坏情况下进行界定。我们将攻击者建模为任意具有有界突发和速率的流量过程，将检测器建模为具有保证服务速率的系统。基于该模型，我们推导出未检出恶意积压量的闭式上界以及检测延迟上界。我们证明延迟上界随服务速率的增长而严格递减。受此结果启发，我们提出一种依赖于载荷大小的自适应检测阈值。即使攻击者操纵载荷大小，其服务速率也绝不会低于静态阈值的服务速率。我们在两个数据集、四种检测器架构、一台树莓派 5 以及六种精心构造的规避策略上对该策略进行了评估……

    arXiv:2612.26068v1 Announce Type: cross  Abstract: Machine-learning-based network intrusion detection systems (NIDS) are usually judged by recall and precision. These flow-count metrics can stay almost unchanged while the volume of undetected malicious traffic varies greatly. This paper bounds that volume in the worst case using network calculus. We model the adversary as any traffic process with a bounded burst and rate, and the detector as a system with a guaranteed service rate. From this model we derive a closed-form bound on the undetected malicious backlog and a bound on the detection delay. We prove that the delay bound decreases strictly as the service rate grows. Motivated by this result, we propose an adaptive detection threshold that depends on payload size. Its service rate is never lower than that of a static threshold, even if the adversary manipulates payload size. We evaluate the policy on two datasets, four detector architectures, a Raspberry Pi 5 and six crafted evasi
    
[^117]: ExtremeOceanBench：在极端事件下对全球海洋预报模型进行基准测试

    ExtremeOceanBench: Benchmarking Global Ocean Forecasting Models Under Extreme Events

    [https://arxiv.org/abs/2612.26048](https://arxiv.org/abs/2612.26048)

    本文提出ExtremeOceanBench基准测试，通过涵盖18类极端事件的10,133个时空事件对象，在业务化运行环境下系统评估全球海洋预报模型（尤其是AI模型）在极端海洋事件下的可靠性。

    

    人工智能（AI）的最新进展彻底改变了海洋预报领域，使AI模型的性能超越了领先的基于物理过程的数值模型。与此同时，气候变化正在导致日益频繁的海洋极端事件，如海洋热浪和低氧事件，这些事件具有发生罕见、持续时间长、空间覆盖范围广、演化非线性以及复合发生等特点。然而，当前的AI海洋模型在这种高影响条件下是否仍然可靠，在很大程度上仍是未知数。本文提出了ExtremeOceanBench，这是一个在业务化运行环境下、于全面极端条件下评估全球海洋预报模型的基准测试。ExtremeOceanBench提供了10,133个时空事件对象，涵盖水文、生物地球化学和动力学极端事件共18种事件类型。除了常规的预报精度之外，它还从三个角度评估模型的可靠性：预报...（原文摘要在此处截断）

    arXiv:2612.26048v1 Announce Type: new  Abstract: Recent advances in Artificial Intelligence (AI) have revolutionized ocean forecasting, enabling AI models to outperform leading physics-based numerical models. Meanwhile, climate change is driving increasingly frequent ocean extremes, such as marine heatwaves and low-oxygen events, which are characterized by rare occurrence, long duration, broad spatial coverage, nonlinear evolution, and compound occurrence. However, whether current AI ocean models remain reliable under such high-impact conditions remains largely unknown. In this paper, we present ExtremeOceanBench, a benchmark for evaluating global ocean forecasting models under comprehensive extreme conditions in operational settings. ExtremeOceanBench provides 10,133 spatiotemporal event objects spanning 18 event types across hydrographic, biogeochemical, and dynamical extremes. Beyond conventional forecasting accuracy, it evaluates model reliability from three perspectives: forecast 
    
[^118]: 世界链：遵循物理定律的视频编辑

    Chain-of-World: Video Editing Where the World Follows the Laws of Physics

    [https://arxiv.org/abs/2612.26047](https://arxiv.org/abs/2612.26047)

    提出Chain-of-World（CoW）代理框架，通过“世界思维链”引导视频编辑模型理解物理运动，实现符合物理定律的世界一致性视频编辑。

    

    视频编辑是计算机视觉中的一个重要问题。尽管扩散模型已经取得了巨大进展，但现有方法往往无法保证编辑结果与物理定律保持一致。为了解决这一问题，我们提出了一种新颖的世界链代理框架。具体而言，CoW指的是一种关于世界如何根据用户输入而变化的思维链。它引导编辑模型理解物理运动，从而实现世界一致性的视频编辑。给定一个源视频和一个简短的用户查询，视觉-语言教师编写一个描述预期物理变化的CoW提示。这些提示用于监督推理器。H3使用源视频和提示来生成候选编辑结果。CoW-Data包含6.2K个视频编辑训练样本，每个样本由源视频、编辑提示和经验证的目标视频组成。其次，我们训练一个推理器来根据源视频和用户查询预测CoW，并训练一个编辑器……

    arXiv:2612.26047v1 Announce Type: cross  Abstract: Video editing is an important problem in computer vision. Although great progress has been achieved with diffusion models, existing methods often fail to keep edits consistent with physical laws. To tackle this problem, we propose a novel Chain-of-World (CoW) agentic framework. Specifically, CoW refers to a chain-of-thought about how the world changes according to the user input. It guides an editing model to understand physical movement for world-consistent video editing. Given a source video and a short user query, a vision-language teacher writes a CoW prompt describing the expected physical changes. These prompts supervise the Reasoner. H3 uses the source video and prompt to generate candidate edits. CoW-Data contains 6.2K video-editing training examples, each consisting of a source video, an editing prompt, and a verified target video. Second, we train a Reasoner to predict a CoW from the source video and user query, and an Editor
    
[^119]: EviForensics：法证推理器真的会检查图像吗？基于证据的检测、定位与解释

    EviForensics: Do Forensic Reasoners Check the Image? Evidence-Grounded Detection, Localization, and Explanation

    [https://arxiv.org/abs/2612.26038](https://arxiv.org/abs/2612.26038)

    该论文提出可审计的EviForensics“检测器+推理器”流水线及成对反事实证据操控协议，揭示了法证视觉语言模型默认并不真正查看图像而盲目依赖外部证据，并通过折外冲突监督将证据完全交换下的准确率从10.7%大幅提升至82.2%。

    

    法证视觉语言模型（VLM）通常以干净数据上的准确率和流畅的报告来评判，然而这两者都无法揭示模型是否真的检查了图像，还是仅仅复述了交给它的证据。我们提出了EviForensics，一个可审计的“检测器+推理器”流水线，并配套一个成对反事实协议（845张基础图像、7,367个变体），该协议在保持图像和标签不变的同时改变分数、空间证据或文本建议。该协议表明，基于证据条件的推理器默认并不检查图像：仅让打印的分数与图像矛盾，我们的Qwen2.5-VL推理器准确率就从89.3%骤降至12.7%，而将图像置灰却几乎不受影响（仍为89.2%），一句误导性文本会使通用VLM损失19至50个百分点。折外（out-of-fold）冲突监督降低了这种对外部证据的依赖，将在证据完全交换情形下的准确率从10.7%提升至82.2%（在留出的CASIA v1数据集上从20.5%提升至75.6%）；此时图像置灰会造成19.3个百分点的损失，表明模型开始真正依赖图像证据。

    arXiv:2612.26038v1 Announce Type: cross  Abstract: Forensic vision-language models (VLMs) are judged by clean accuracy and fluent reports, yet neither reveals whether a model actually inspected the image or simply repeated the evidence it was handed. We introduce EviForensics, an auditable detector-plus-reasoner pipeline, together with a paired counterfactual protocol (845 base images, 7,367 variants) that fixes the image and label while altering scores, spatial evidence, or textual advice. The protocol shows that an evidence-conditioned reasoner does not check the image by default: contradicting only the printed score drops our Qwen2.5-VL reasoner from 89.3% to 12.7%, whereas graying out the image leaves it at 89.2%, and a single misleading sentence costs general-purpose VLMs 19-50 points. Out-of-fold conflict supervision reduces this reliance, raising accuracy under fully swapped evidence from 10.7% to 82.2% (20.5% to 75.6% on held-out CASIA v1); graying the image now costs 19.3 poin
    
[^120]: SEED：通过智能体设计实现最先进CPU硬件预取器的演进

    SEED: State-of-the-Art CPU Hardware Prefetcher Evolution through Agentic Design

    [https://arxiv.org/abs/2612.26037](https://arxiv.org/abs/2612.26037)

    SEED是一个智能体设计框架，它利用可解释的执行证据（每指令执行指标与内存访问模式聚类），引导智能体沿模式、触发、元数据和反馈四个方向自动演进最先进的CPU硬件预取器。

    

    硬件预取器通过在数据被需要之前提前获取数据来提升CPU性能，从而减少内存停顿。设计有效的预取器需要在模式学习、元数据管理和请求生成等方面做出细致的抉择。传统的人工设计依赖大量的专家投入，而现有的智能体方法要么对预取器的演进提供的指导有限，要么依赖于不切实际的额外预取引擎添加方案。我们提出SEED，一个利用可解释执行证据来演进现有最先进硬件预取器的智能体框架。SEED将每条指令的执行指标与内存访问模式相结合，并使用聚类方法选择代表性的指令和执行轨迹。在这些证据和设计历史的引导下，智能体沿着四个预定义方向提出修改方案：模式、触发、元数据和反馈。SEED在每次迭代中通过仿真评估四个候选设计并保留……

    arXiv:2612.26037v1 Announce Type: cross  Abstract: Hardware prefetchers improve CPU performance by fetching data before it is needed, reducing memory stalls. Designing effective prefetchers requires careful choices in pattern learning, metadata management, and request generation. Traditional manual design relies on extensive expert effort, while existing agentic approaches provide limited guidance for prefetcher evolution or rely on impractical additions of prefetching engines.   We propose SEED, an agentic framework that evolves the existing state-of-the-art hardware prefetchers using interpretable execution evidence. SEED combines per-instruction execution metrics with memory access patterns and uses clustering to select representative instructions and traces. Guided by this evidence and design history, agents propose changes along four predefined directions: Pattern, Trigger, Metadata, and Feedback. SEED evaluates four candidates through simulation in each iteration and retains the 
    
[^121]: 在显式图块级对应之前：跨视角装配状态匹配中聚合方式的受控审计

    Before Explicit Patch-Level Correspondence: A Controlled Audit of Aggregation in Cross-View Assembly-State Matching

    [https://arxiv.org/abs/2612.26035](https://arxiv.org/abs/2612.26035)

    研究发现冻结视觉编码器的表示中已包含跨视角装配状态匹配所需的判别信息，仅需在全局特征上添加帧质心相似性统计（无需显式图块级对应），即可将DINOv2-L的准确率从58.29%提升至64.57%，接近原始图块组合的66.86%，表明瓶颈在于全局描述子的聚合方式而非表示本身。

    

    当不同视角在房间、视点、操作者或外观上存在差异，而决策又取决于微小的装配状态变化时，冻结的视觉编码器可能会表现不佳。此时的问题是：判别性证据究竟是确实不存在于冻结表示中，还是全局视频片段描述子未能利用它？在IKEA-Bench D1数据集上，我们在固定的冻结图像编码器协议和产品不相交的评估设置下，比较了全局片段描述子、基于图块的帧相似性统计、原始图块组合以及PartMetric。帧质心变体在相同的全局特征基础上，增加了空间平均图块描述子之间的相似性，而无需显式的图块分配。在使用冻结的DINOv2-L时，全局片段分类器达到58.29%的D1准确率；使用相同全局特征加上帧质心相似性统计量的单独拟合分类器达到64.57%，而原始图块组合则达到66.86%。因此，添加帧相似性统计量可以恢复……

    arXiv:2612.26035v1 Announce Type: cross  Abstract: Frozen visual encoders can struggle when views differ in room, viewpoint, actor, or appearance, while the decision hinges on a small assembly-state change. Is the discriminative evidence absent from the frozen representation, or does the clip-global descriptor fail to exploit it? On IKEA-Bench D1, we compare clip-global descriptors, patch-derived frame-similarity statistics, a raw-patch composite, and PartMetric under a fixed frozen-image-encoder protocol with product-disjoint evaluation. The frame-centroid variant adds similarities between spatially averaged patch descriptors to the same global features, without explicit patch assignment. With DINOv2-L frozen, the clip-global classifier reaches 58.29% D1 accuracy. A separately fitted classifier given the same global features plus frame-centroid similarity statistics reaches 64.57%, compared with 66.86% for the raw-patch composite. Thus, adding frame-similarity statistics recovers the 
    
[^122]: BlinkAgent：重新思考设备端 VLM 推理以实现低延迟移动 GUI 智能体

    BlinkAgent: Rethinking On-Device VLM Inference for Low-Latency Mobile GUI Agents

    [https://arxiv.org/abs/2612.26032](https://arxiv.org/abs/2612.26032)

    BlinkAgent 通过利用无障碍树进行 UI 感知的视觉 token 压缩，并结合单次 prefill 的直接动作预测来重构设备端 VLM 推理流水线，在不损失准确率的前提下大幅降低移动 GUI 智能体的推理延迟。

    

    设备端移动 GUI 智能体有望代替用户操作智能手机应用，同时避免云端托管模型在隐私、成本和可用性方面的顾虑。然而，如今基于小型视觉语言模型（VLM）构建的智能体仍然很慢：在一部旗舰智能手机上启用 NPU 加速后，我们测得两步任务需要 26.1–32.5 秒，更复杂的任务最长可达 95.2 秒，其中至少 79.6% 的时间消耗在模型推理上。瓶颈在于 VLM 推理流水线：在每一步中，prefill 阶段需要处理超过一千个视觉 token，而解码阶段则要运行语言模型数十到数百次。我们提出 BlinkAgent，一个完全运行在设备端的智能体，它通过重构推理流水线来降低推理延迟且不损失准确率。BlinkAgent 首先应用 UI 感知的 token 压缩：它利用无障碍树按 UI 元素对视觉 token 进行分组，并仅保留每组中的少量代表 token。随后，它通过单次 prefill 直接预测动作，同时……

    arXiv:2612.26032v1 Announce Type: new  Abstract: On-device mobile GUI agents promise to operate smartphone apps for users without the privacy, cost, and availability concerns of cloud-hosted models. Yet today's agents, built on small vision-language models (VLMs), remain slow: with NPU acceleration on a flagship smartphone, we measure 26.1-32.5 seconds for two-step tasks and up to 95.2 seconds for more complex ones, at least 79.6% of which is model inference. The bottleneck lies in the VLM inference pipeline: at every step, prefill processes over a thousand visual tokens and decoding runs the language model tens to hundreds of times. We present BlinkAgent, a fully on-device agent that restructures the pipeline to cut inference latency without accuracy loss. BlinkAgent first applies UI-aware token reduction: it groups visual tokens by UI element using the accessibility tree and keeps only a few representatives per group. It then predicts actions directly from a single prefill pass while
    
[^123]: 光栅顺序还是随机顺序？让数据来决定

    Raster or Random? Let the Data Decide

    [https://arxiv.org/abs/2612.26031](https://arxiv.org/abs/2612.26031)

    该论文提出一个将生成顺序作为唯一变量的统一框架，证明自回归（固定顺序）与掩码扩散（随机顺序）之间的最优选择由数据本身的依赖结构决定。

    

    自回归（AR）模型与掩码扩散模型之间的选择是生成建模中最关键的设计决策之一，而其核心区别在于生成顺序：自回归模型按固定的顺序生成 token，掩码扩散模型则以随机顺序生成。然而，这一选择目前仍然依靠惯例和反复试错来决定，因为究竟什么因素决定了最佳顺序仍不清楚。在这项工作中，我们证明答案在于数据的依赖结构。我们提出了一个统一框架，使顺序成为唯一的变量：一个共享的因果注意力架构将 token 顺序作为显式输入，保持其他所有因素不变，并将训练顺序与推理顺序解耦。这使得受控比较成为可能，而以往大多数工作同时改变注意力模式、训练目标和解码策略，因而无法做出这样的比较。我们用线性动力系统来补充真实数据的实验……

    arXiv:2612.26031v1 Announce Type: cross  Abstract: The choice between autoregressive (AR) and masked diffusion models is one of the most consequential design decisions in generative modeling, and at its core is a difference in generation order: AR models generate tokens in a fixed sequential order, masked diffusion models in random order. Yet this choice is still made by convention and trial and error, because what determines the best order remains unclear. In this work, we show that the answer lies in the dependency structure of the data. We introduce a unified framework that makes order the only variable: a shared causal-attention architecture takes the token order as an explicit input, holds everything else fixed, and decouples the training order from the inference order. This enables a controlled comparison that most prior work, which varies the attention pattern, training objective, and decoding schedule simultaneously, does not make. We complement real data with linear dynamical 
    
[^124]: 面向AI训练AI的证据驱动发现循环：从试验到更优决策

    Evidence-Driven Discovery Loops for AI-Train-AI: From Trials to Better Decisions

    [https://arxiv.org/abs/2612.26017](https://arxiv.org/abs/2612.26017)

    本文提出证据驱动发现循环（EDL），通过将试验证据的组织与操作感知的实验构建相结合，使AI训练AI系统在有限预算下更充分地利用改进、失败和成本等元信号，从而做出更优决策并提升机器学习解决方案的质量。

    

    在AI训练AI（AI-train-AI）中，智能体在封闭的发现循环中自主提出、实现并评估机器学习解决方案。这些实验消耗大量资源，且常常失败或仅带来边际收益。在有限预算下，最终解决方案的质量取决于何时改进或组合实现方案，以及在哪些候选方案基础上进行构建。试验衍生的关于改进、失败和成本的元信号可以改善数值来源选择，但其支持证据在实验设计中仍未被充分利用。我们提出证据驱动发现循环（EDL），通过将证据组织与操作感知的检查和实验构建相结合，更充分地利用这些信号。其外层循环捕获成功与失败的试验，按算法方向确定性地组织实现方案，并将修改意图与评估结果关联起来。其内层智能体策略采用操作感知证据协同（注：摘要原文在此处截断）。

    arXiv:2612.26017v1 Announce Type: new  Abstract: In AI-train-AI, agents autonomously propose, implement, and evaluate machine learning solutions in a closed discovery loop. These experiments consume substantial resources and often fail or yield marginal gains. Under a limited budget, final solution quality depends on choosing when to refine or combine implementations and which candidates to build on. Trial-derived meta signals about improvement, failure, and cost can improve numerical source selection, yet their supporting evidence remains only partially used in experiment design. We introduce the Evidence-Driven Discovery Loop (EDL) to use these signals more fully by coupling evidence organization with operation-aware inspection and experiment construction. Its outer loop captures successful and failed trials, deterministically organizes implementations by algorithmic direction, and links modification intents to evaluated outcomes. Its inner agentic policy, Operation-aware Evidence Co
    
[^125]: 问我任何问题：基于异构信息源设计高效代码聊天智能体的探索

    Ask Me Anything: Towards Designing an Effective Code Chat Agent with Heterogeneous Information Sources

    [https://arxiv.org/abs/2612.26015](https://arxiv.org/abs/2612.26015)

    该论文开发了企业内部问答智能体 Code Chat，通过对 300 个开发者查询的实证研究，发现 82-89% 的查询归属于三大类别，从而为基于异构信息源的高效代码问答智能体设计提供了实证指导。

    

    现代企业级软件开发涉及快速扩张的代码库和日益异构的工件生态系统，这使得开发人员理解、维护并支持正在进行的系统开发变得愈发困难。为满足这一需求，我们开发了 Code Chat，这是一个企业内部问答（Q&A）智能体，能够从大规模企业生态系统中的多样化信息源搜索、检索并综合领域特定知识。尽管该智能体可以利用所有可用信息源中的信息来回答查询，但由于搜索空间极其庞大，效率仍然是一个关键挑战。因此，为了更好地指导智能体设计，我们对 300 个开发人员查询进行了实证研究，以刻画常见查询类型并确定其所需的信息源。通过主题分析，我们发现 82-89% 的查询归属于三个主要类别：代码搜索、代码理…（摘要在此处被截断）

    arXiv:2612.26015v1 Announce Type: cross  Abstract: Modern enterprise-scale software development involves rapidly expanding codebases and increasingly heterogeneous ecosystems of artefacts, which makes it progressively harder for developers to understand, maintain, and support ongoing system development. To support this need, we develop Code Chat, an in-house question answering (Q&A) agent that searches, retrieves, and synthesises domain-specific knowledge from diverse information sources across large scale enterprise ecosystems. Although the agent can answer queries by drawing on information across all available sources, efficiency remains a key challenge given the sheer size of the search space. Hence, to better inform the agent design, we conducted an empirical study of 300 developer queries to characterise common types and identify their required information sources. Through thematic analysis, we find that 82-89% of queries fall into three dominant categories: code search, code unde
    
[^126]: ModCue：面向基于LLM的多智能体系统的基于模型的故障归因方法

    ModCue: Model-Based Failure Attribution for LLM-Based Multi-Agent Systems

    [https://arxiv.org/abs/2612.26013](https://arxiv.org/abs/2612.26013)

    ModCue通过单次LLM调用提取智能体-动作-状态三元组，并利用离散时间马尔可夫链定位LLM多智能体系统中最早决定性错误的责任智能体（WHO）及其出错步骤（WHEN），无需重复查询、真实答案或微调。

    

    在基于大语言模型（LLM）的多智能体系统中，早期错误会在任务失败之前跨多轮交互传播。故障归因旨在识别导致最早决定性错误的责任智能体（WHO）及其出错步骤（WHEN）。然而，现有方法需要重复的LLM查询、真实任务答案、任务重新执行、LLM微调，或在不建模可观测步骤转换的情况下访问内部信息。在这项工作中，我们提出了ModCue，这是一种基于模型的方法，可以在每次追踪中通过一次LLM调用提取⟨智能体， 动作， 状态⟩三元组。从标注的失败追踪中，ModCue学习字段以及动作-状态交互项的可疑性评分，将步骤分组为抽象状态，并估计离散时间马尔可夫链（DTMC）。对于新的追踪，它按智能体汇总归一化内容评分以确定WHO，并用DTMC转换意外度对该智能体的评分进行加权以定位WHEN，无需进一步的

    arXiv:2612.26013v1 Announce Type: new  Abstract: In large language model (LLM)-based multi-agent systems, early errors propagate across turns before task failure. Failure attribution identifies the responsible agent (WHO) for the earliest decisive error and its fault step (WHEN). However, existing methods require repeated LLM queries, ground-truth task answers, task re-execution, LLM fine-tuning, or internal access without modeling observable step transitions. In this work, we propose ModCue, a model-based method that extracts $\langle \textit{Agent}, \textit{Action}, \textit{State} \rangle$ triples in one LLM call per trace. From annotated failure traces, ModCue learns term suspiciousness scores for field and Action-State interaction terms, groups steps into abstract states, and estimates a discrete-time Markov chain (DTMC). For a new trace, it sums normalized content scores by agent for WHO and weights that agent's scores with DTMC transition surprisal to locate WHEN without further 
    
[^127]: LifeArcBench：面向长周期日常生活委托的个人智能体基准测试

    LifeArcBench: Benchmarking Personal Agents on Long-Horizon Everyday Life Delegation

    [https://arxiv.org/abs/2612.26010](https://arxiv.org/abs/2612.26010)

    提出了LifeArcBench基准，通过两阶段评分体系（确定性代码检查硬约束+微调4B评判器评分语义）评估12个模型在长达825天、600个连续情节的中文日常生活委托任务中的表现，涵盖隐含前提推断、权限边界遵守和主动干预决策三大核心能力。

    

    大型语言模型正在成为为单一用户执行数月日常事务的个人智能体。这种委托要求智能体能够从跨越数月的账单、消息和对话中推断出简短请求背后未明说的前提；遵守各渠道的权限边界；并决定何时进行主动干预。我们提出了LifeArcBench，一个面向中文日常生活服务生态的个人智能体基准测试。智能体在一个包含事务性服务账本、七个只读连接器以及家庭长期记忆的环境中行动。位于八个城市的十个虚构人物在825天内产生了600个连续情节，每个人物的可搜索历史从9.2K增长到166.8K个token。评分采用两阶段方式：由确定性代码检查硬约束，再由微调的4B选项评判器对剩余语义进行打分（在300条双重标注轨迹上准确率为86.33%，κ=0.647）。跨12个模型的评估（7,200条轨迹……[摘要在此处截断]）

    arXiv:2612.26010v1 Announce Type: new  Abstract: Large language models are becoming personal agents that run everyday errands for one user over months. Such delegation requires inferring the unstated premises of a terse request from bills, messages, and conversations that span months; respecting the permission boundary of each channel; and deciding when to intervene proactively. We present LifeArcBench, a benchmark for personal agents in the Chinese everyday-services ecosystem. Agents act in an environment with transactional service ledgers, seven read-only connectors, and household long-term memory. Ten fictional personas in eight cities yield 600 consecutive episodes over 825 days, while each persona's searchable history grows from 9.2K to 166.8K tokens. Scoring is two-stage: deterministic code checks hard constraints, and a fine-tuned 4B option-judge scores the remaining semantics (86.33% accuracy, $\kappa=0.647$ on 300 doubly annotated trajectories). Across 12 models (7,200 traject
    
[^128]: 名单之外的资源：智能体AI操作系统层中的人类注意力

    The Resource That Is Not on the List: Human Attention in an Operating System Layer for Agentic AI

    [https://arxiv.org/abs/2612.26007](https://arxiv.org/abs/2612.26007)

    该论文的核心创新是提出将人类注意力视为智能体AI操作系统层中一种可测量、可管理的调度资源，并通过46篇论文的探索性标注揭示当前研究记录对候选生成、推进、测试及预设成功标准等关键审查信息的报告严重不足，难以支撑对人类审查工作的系统化观测与管理。

    

    智能体科学系统能够生成大量的假设与候选方案，但人们仍需审查这些结果并决定采纳哪些，而研究的可靠性正依赖于这一审查环节。近期的智能体操作系统已经承认人类的审批权限，其中一个系统甚至将人工审查时段列为调度目标。然而，要将这种认可转化为系统行为，需要对分配给人类的工作进行记录，并拥有解释这些记录的明确计量单位。因此，我们主张将人类注意力视为一种可测量、可管理的资源。为评估当前的研究记录能在多大程度上支撑对这些需求的观测，我们对46篇由AI系统生成假设或候选方案的论文进行了探索性标注，涵盖四个条目：生成的候选方案、被推进的候选方案（以及由谁推进）、经过测试的候选方案，以及成功标准是否事先固定。在46篇论文中，每个条目最多仅有16篇得到了报告。

    arXiv:2612.26007v1 Announce Type: new  Abstract: Agentic scientific systems can generate large numbers of hypotheses and candidates, yet people still review the results and decide which to accept, and the reliability of the research rests on that review. Recent agent operating systems already recognize human approval authority, and one lists human review slots as scheduling targets. Turning that recognition into system behavior, however, requires records of the work assigned to people and explicit units for interpreting those records. We therefore argue that human attention should be treated as a measurable, managed resource. To assess how far current research records let these demands be observed, we conducted an exploratory annotation of 46 papers in which an AI system generated hypotheses or candidates, on four items: candidates generated, advanced (and by whom), tested, and whether the success criterion was fixed in advance. Each item was reported in at most 16 of the 46 papers, an
    
[^129]: 抓住幽灵：用于AI生成威胁情报多层验证的分析完整性框架

    Catch the Ghost: The Analysis Integrity Framework for Multi-Layer Verification of AI-Generated Threat Intelligence

    [https://arxiv.org/abs/2612.25989](https://arxiv.org/abs/2612.25989)

    本文提出分析完整性框架（AIF），一个12层的执行后验证系统，能够系统性地检测和分类AI生成网络威胁情报中的各类错误，从而提升威胁情报的可靠性。

    

    AI生成的网络威胁情报（CTI）报告在安全运营中的应用日益广泛，但其仍易出现漏洞标识符造假、威胁行为者归因错误、幻觉性失陷指标以及对手技术映射错误等问题。本文提出了分析完整性框架（AIF），这是一个12层的执行后验证系统，旨在系统性地检测并分类AI生成的CTI中的错误。AIF整合了字段级事实验证、来源可靠性分级、跨来源矛盾检测、自洽性检查以及来源谱系强制执行等机制。我们提供了开源实现和一个轻量级的四层生产实现——AIF Core，该系统已处理了涵盖14种分析类型的304次分析。我们通过四次真实世界的开源情报调查以及一个包含28份合成CTI报告的可复现基准来评估AIF。

    arXiv:2612.25989v1 Announce Type: cross  Abstract: AI-generated Cyber Threat Intelligence (CTI) reports are increasingly used in security operations but remain susceptible to fabricated vulnerability identifiers, incorrect threat actor attribution, hallucinated indicators of compromise, and erroneous mapping of adversary techniques. This paper introduces the Analysis Integrity Framework (AIF), a 12-layer post-execution verification system designed to systematically detect and classify errors in AI-generated CTI. AIF integrates field-level fact verification, source reliability grading, cross-source contradiction detection, self-consistency checking, and source lineage enforcement. We present both an open-source implementation and a lightweight, four-layer production implementation, AIF Core, which has processed 304 analyses across 14 analysis types. We evaluate AIF using four real-world open-source intelligence investigations and a reproducible benchmark comprising 28 synthetic CTI repo
    
[^130]: SeamPrune：适用于任意驾驶视觉-语言-动作模型的视觉Token剪枝器

    SeamPrune: One Visual-Token Pruner for Any Driving VLA

    [https://arxiv.org/abs/2612.25979](https://arxiv.org/abs/2612.25979)

    SeamPrune在视觉-语言接口处训练一个仅18,561参数的轻量MLP评分器来剪枝驾驶VLA模型的视觉token，测试时无需运行任何语言模型层，在保留50%/30%视觉token时与读取注意力的SOTA方法性能统计持平，同时实现1.27倍/1.45倍端到端加速。

    

    驾驶视觉-语言-动作模型在推理时需要处理数千个视觉token。现有大多数剪枝方法通过读取注意力来决定丢弃哪些token，这意味着语言模型相应层的计算开销已经付出；而在视觉-语言接口处采用固定规则虽可避免这一开销，却无法作为一个训练好的评分器进行迁移。SeamPrune在该接口处学习评分：一个仅含18,561个参数的MLP读取14个与宽度无关的统计量（其中11个基于单帧布局），通过蒸馏固定的第12层注意力行一次性完成训练；在测试时，剪枝之前无需运行任何语言模型层。在全部11,576个NAVSIM场景上，保留一半和30%的视觉token仅使预测驾驶员模型分数（PDMS）损失0.06分和0.05分——两个置信区间均包含零，与读取注意力的SOTA方法在统计上持平——而在相同预算下，随机剪枝和均匀剪枝分别损失5.08分和4.21分。该方法端到端运行速度分别达到1.27倍和1.45倍（+27%/+45%的加速）。

    arXiv:2612.25979v1 Announce Type: cross  Abstract: Driving vision-language-action models spend their inference on thousands of visual tokens. Most existing pruning methods read attention to decide which tokens to drop, which means those language-model layers are already paid; while a fixed rule at the vision-language interface avoids that cost, it does not travel as a trained scorer. SeamPrune learns the score at that interface. An 18,561-parameter MLP reads 14 width-free statistics (11 on single-frame layouts), trained once by distilling a fixed layer-12 attention row; at test time no language-model layer runs before the cut. On all 11,576 NAVSIM scenarios, keeping half and 30% of the visual tokens costs only 0.06 and 0.05 points of Predictive Driver Model Score (PDMS) --- both intervals contain zero, statistically tied with attention-reading SOTA --- while random and uniform pruning at the same budgets lose 5.08 and 4.21 points. The method runs at 1.27x and 1.45x end-to-end (+27%/+45
    
[^131]: 面向自动化合规基坑支护初步设计与成本优化的LLM智能体工作流

    LLM-Agent Workflow for Automated Code-Compliant Preliminary Excavation Support Design with Cost-Effective Optimization

    [https://arxiv.org/abs/2612.25975](https://arxiv.org/abs/2612.25975)

    本文提出知识驱动的LLM智能体工作流PIT，能从岩土勘察报告自动完成符合规范的基坑支护初步设计，集成粒子群优化实现成本最优，提取F1、设计通过率与图纸准确率分别超过0.98、94%和97%。

    

    基坑支护系统（ESS）设计是一项技术要求高、耗时且多阶段的任务。本文提出了PIT（基坑支护智能团队），一个知识驱动的LLM智能体工作流，用于初步基坑支护设计。从岩土工程勘察报告出发，PIT自动化实现了场地信息提取、符合规范的方案生成、基于粒子群优化（PSO）的成本优化、基于多准则决策的方案推荐、设计图纸生成以及报告编制。领域知识通过特定任务的Agent Skills逐步传递，智能体协调确定性计算工具进行稳定性与变形验算以及成本优化。在20份岩土工程勘察报告上使用两个独立开发的LLM进行评估，PIT取得了高于0.98的提取F1分数、高于94%的设计通过率以及高于97%的图纸准确率，并可在约……（摘要原文在此处截断）内完成初步设计。

    arXiv:2612.25975v1 Announce Type: cross  Abstract: Excavation support system (ESS) design is a technically demanding, time-consuming, multi-stage task. This paper presents PIT (Pit-support Intelligent Team), a knowledge-driven LLM-agent workflow for preliminary ESS design. From a geotechnical investigation report, PIT automates site information extraction, code-compliant scheme generation, Particle Swarm Optimization-based cost optimization, multi-criteria decision-making-based scheme recommendation, design drawing generation, and report compilation. Domain knowledge is delivered progressively through task-specific Agent Skills, and the agents orchestrate deterministic calculation tools for stability and deformation checking and cost optimization. Evaluated on 20 geotechnical investigation reports with two independently developed LLMs, PIT achieved extraction F1 scores above 0.98, design pass rates above 94%, and drawing accuracies above 97%, completing preliminary design in approximat
    
[^132]: 持续观看，选择性回答：门控视觉语言模型实现主动式流式视频理解

    Watch Continuously, Answer Selectively: Gating VLMs for Proactive Streaming Video Understanding

    [https://arxiv.org/abs/2612.25971](https://arxiv.org/abs/2612.25971)

    提出无需训练的StreamingWAS框架，通过分层记忆系统和轻量级门控机制使冻结的视觉语言模型能够主动判断回答流式视频查询的最佳时机，并引入联合评估答案正确性与响应时机的主动回答评分（PAS）。

    

    主动式流式视频理解不仅需要识别正在发生的事情，还需要判断积累的视觉上下文何时足以回答一个持续存在的查询。这具有挑战性，因为回答过早会导致缺乏依据的预测，回答过晚则失去主动性，而在情况没有变化时重复回答会在有限的流式上下文下浪费计算资源。为了改善这一问题，我们提出了StreamingWAS，这是一个无需训练的框架，它利用冻结的视觉语言模型并结合分层记忆系统，通过显式选择随时间需要保留的信息来积累视觉上下文，同时配备一个轻量级的门控机制来确定回答查询的最佳时机。我们进一步提出了主动回答评分（PAS），该指标联合评估答案的正确性与响应时机。在多个主动式流式基准测试及冻结……

    arXiv:2612.25971v1 Announce Type: cross  Abstract: Proactive streaming video understanding requires not only recognizing what is happening, but also deciding when the accumulated visual context is sufficient to answer a standing query. This is challenging because responding too early leads to unsupported predictions, responding too late loses proactivity, and repetitive answering when nothing has changed wastes computation under a bounded streaming context. To ameliorate this, we introduce $\textbf{StreamingWAS}$, a training-free framework that leverages frozen vision-language models with a hierarchical memory system to accumulate visual context by explicitly selecting what information to retain over time, combined with a lightweight gating mechanism that determines the optimal moment to answer queries. We further propose the $\textbf{Proactive Answering Score (PAS)}$, which jointly evaluates answer correctness and response timing. Across multiple proactive streaming benchmarks and fro
    
[^133]: 跨数据规模的表格基础模型：与传统学习器的多维比较

    Tabular Foundation Models Across Data Regimes: A Multi-Dimensional Comparison with Traditional Learners

    [https://arxiv.org/abs/2612.25964](https://arxiv.org/abs/2612.25964)

    TabPFN-v2 在标注数据稀缺时预测优势最明显，但随着训练数据增多其相对传统基线的优势缩小约75%，且伴随更高的内存占用和推理延迟等代价。

    

    表格基础模型（TFMs）利用预训练期间获得的模式，从少量标注上下文中进行预测，但其相对价值可能随着任务特定训练数据的积累而发生变化。本研究通过两阶段基准测试，以及对预测性能、校准、内存使用和推理延迟的多维评估，考察了这一关系。结果表明，TabPFN-v2 在标注数据稀缺时具有最明显的预测优势。尽管它在所评估的各训练规模下均取得了最高的总体 ROC-AUC，但其相对于表现最好的传统基线方法的优势随训练集规模的增大而整体收缩，从最小数据设置到全数据设置，总体性能差距缩小了约 75%。多维评估结果还揭示了单一预测指标无法捕捉的权衡：TabPFN-v2 具有更高的内存需求和推理延迟。

    arXiv:2612.25964v1 Announce Type: cross  Abstract: Tabular foundation models (TFMs) leverage patterns acquired during pretraining to make predictions from small labelled contexts, but their relative value may change as task-specific training data accumulate. This study examines that relationship through a two-stage benchmark and a multi-dimensional assessment of predictive performance, calibration, memory use, and inference latency. The results show that TabPFN-v2 has its clearest predictive advantage when labelled data are scarce. Although it achieves the highest aggregate ROC-AUC across the evaluated training sizes, its advantage over the best-performing conventional baseline contracts overall as training-set size increases, with the aggregate performance gap narrowing by approximately 75% from the smallest to the full-data setting. The multi-dimensional results also expose trade-offs that a single predictive metric cannot capture: TabPFN-v2 has higher memory requirements and inferen
    
[^134]: 成本感知的大语言模型选择：何时可以信任校准优胜者？

    Cost-aware selection of large language models: when can a calibration winner be trusted?

    [https://arxiv.org/abs/2612.25933](https://arxiv.org/abs/2612.25933)

    该论文提出并预注册了一种成本感知的大语言模型选型决策程序——事先设定准确性与成本的兑换率、在共同校准问题上测量候选模型并按成本调整效用选择、测试前冻结决策——结果显示当候选模型价值差异明显时该程序能可靠选出最优者，而在价值接近打平时损失有限（最多2.4个效用点）。

    

    构建基于大语言模型（LLM）智能系统的团队必须选择部署哪个模型，而候选模型之间的价格差异很大。我们评估了一种用于此选择的决策程序：明确设定准确性与成本之间的兑换比率，在相同的校准问题上测量每个候选模型，按成本调整后的效用进行选择，并在测试之前冻结该选择。该程序在三组共十一个问答任务上进行了评估，各组包含五到十个候选模型；其中最后一组由来自七个提供商的十个模型在三个长输入任务上各运行三次构成，并在数据收集前进行了预注册。当某个候选模型明显具有更优的价值时，该程序能够找到它：在五个任务中，被冻结的选择取得了最高的测试效用；在FinQA任务上，它在全部三次运行中都选中了最佳候选模型，比三个预定义默认选项中的最佳者高出5.5到7.6个效用点。而当候选模型几乎不相上下时，该选择相对于（对比对象）最多损失2.4个效用点。

    arXiv:2612.25933v1 Announce Type: cross  Abstract: Teams building intelligent systems on large language models (LLMs) must choose which model to deploy, and candidate prices differ widely. We evaluate a decision procedure for this choice: state an explicit exchange rate between accuracy and cost, measure every candidate on the same calibration questions, choose by cost-adjusted utility, and freeze the choice before testing. It was evaluated on eleven question-answering tasks in three groups with five to ten candidates; the last group, ten models from seven providers on three long-input tasks with three runs each, was registered before data collection. When one candidate offered clearly better value, the procedure found it: in five tasks the frozen choice had the highest test utility, and on FinQA it chose the best candidate in all three runs, 5.5 to 7.6 utility points above the best of three predefined defaults. When candidates were nearly tied, the choice lost up to 2.4 points against
    
[^135]: Codar-Bio-Bench：基于证据支撑的多模态评分评估自主智能体在开放式生物信息学研究中的表现

    Codar-Bio-Bench: Evaluating Autonomous Agents on Open-Ended Bioinformatics Studies with Evidence-Grounded Multimodal Scoring

    [https://arxiv.org/abs/2612.25928](https://arxiv.org/abs/2612.25928)

    Codar-Bio-Bench 是一个包含 20 项开放式生物信息学研究任务的基准，通过多模态评审器核查智能体的报告、图表与证据引用，实现了无需唯一参考答案的基于证据的自主智能体评估，并揭示了不同智能体与模型间约 34.6 分的性能差距。

    

    在开放式生物信息学研究中，多种分析都可以支持站得住脚的结论。因此，评估自主智能体需要考察它如何论证自己的结论，即使不存在唯一的参考答案。我们提出了 Codar-Bio-Bench，这是一个包含 20 项基于公开数据集（0.39 MB–16.4 GB）研究的基准。智能体在沙盒中选择并执行一项分析，然后提交报告、图表和源数据表。一个多模态评审器对研究进行评估，并将图表与其数据来源进行核对。代码在 347 条研究标准和 62 个图表单元上汇总评分，应用误差上限，并从执行日志中核实引用内容。我们分别报告过程得分与资源使用情况。在 15 种配置（共 300 次运行）中，使用未取整的平均值，八个智能体在 DeepSeek-V4.1-Flash-1017 上的平均分差距为 34.61 分（44.70–79.32），八个模型在 Codar 中的平均分差距为 34.68 分（57.09–91.76）。在模型比较的 160 次运行中，120 次运行……（原文摘要到此截断）

    arXiv:2612.25928v1 Announce Type: new  Abstract: In open-ended bioinformatics research, several analyses can support defensible conclusions. Evaluating an autonomous agent therefore requires assessing how it justifies its claims, even when no single reference answer exists. We introduce Codar-Bio-Bench, a benchmark of 20 studies on public datasets (0.39 MB-16.4 GB). Agents choose and execute an analysis in a sandbox, then submit a report, figures, and source tables. A multimodal judge assesses the research and checks plots against their sources. Code aggregates grades across 347 research criteria and 62 figure units, applies error caps, and verifies quotations from execution logs. We report process scores and resource use separately. Across 15 configurations (300 runs), the spread in mean scores is 34.61 points for eight agents on DeepSeek-V4.1-Flash-1017 (44.70-79.32) and 34.68 for eight models in Codar (57.09-91.76), using unrounded means. Of 160 runs in the model comparison, 120 sco
    
[^136]: 基于单块因果Transformer预训练的双侧超额风险界与缩放性质

    Two-Sided Excess-Risk Bounds and Scaling Properties for Pretraining with One-Block Causal Transformers

    [https://arxiv.org/abs/2612.25899](https://arxiv.org/abs/2612.25899)

    该论文首次针对带预LayerNorm与旋转位置编码的单块因果Transformer，建立了下一个词元预测超额风险随参数量与样本量同时增大而趋近于零的分布依赖型双侧（上下）风险界，为LLM预训练的缩放定律提供了理论保证。

    

    缩放定律为理解和指导大型语言模型（LLM）的预训练提供了基础性框架。然而，现有理论研究通常聚焦于简化模型、回归场景、特定数据分布，或随模型规模增大而增长的泛化界，因而留下一个悬而未决的问题：下一个词元预测的超额风险如何随参数量与样本量共同下降。我们通过分析配备预LayerNorm与旋转位置编码的单块因果Transformer来解答这一问题。关键思想是将Transformer在有限参数预算下的逼近能力与上下文的概率分布联系起来。我们首先针对一般数据分布建立了依赖分布的上界与下界，证明随着参数量 $P$ 与样本量 $N$ 的增大，期望超额风险趋于零。随后，我们将分析进一步专门化到马尔可夫分布……（原文摘要在此截断）

    arXiv:2612.25899v1 Announce Type: cross  Abstract: Scaling laws provide a fundamental framework for understanding and guiding the pretraining of large language models (LLMs). However, existing theoretical studies often focus on simplified models, regression regimes, specific data distributions, or generalization bounds that increase with model size, leaving open how the excess risk of next-token prediction decreases jointly with parameter count and sample size. We address this question by analyzing one-block causal transformers equipped with pre-LayerNorm and rotary positional embeddings. The key idea is to relate the approximation capabilities of transformers under a finite parameter budget to the probability distribution of contexts. We first establish distribution-dependent upper and lower bounds for general data distributions, showing that the expected excess risk tends to zero as both parameter count $P$ and sample size $N$ increase. We then specialize our analysis to Markov distr
    
[^137]: C-Bench：面向智能体轨迹审计的状态条件化规则符合性基准

    C-Bench: State-Conditional Rubric Compliance for Agent Trajectory Auditing

    [https://arxiv.org/abs/2612.25888](https://arxiv.org/abs/2612.25888)

    C-Bench 将大模型裁判评测重新定义为“状态条件化规则符合性”问题：每条规则都是带有触发、前置、范围与失效属性的可审计谓词，裁判需逐步判定当前生效规则并在满足/违反/不适用三元标签上给出结论。

    

    大型语言模型裁判越来越多地被要求审计智能体轨迹是否遵守自然语言规则（rubric），然而当前基于规则的评判方法将规则视为静态的：规则一旦写定，就会以相同的真值条件应用于每一步。而真实世界中的策略是动态的，规则本身的适用性就是状态的函数。当一项授权过期、一笔订单发货、一笔退款完成时，原本合法约束某一步的规则可能在下一步悄然激活、失效或超出适用范围，因此即使表面行为没有任何变化，正确的判定也会在“满足”、“违反”和“不适用”之间翻转。我们提出了 C-Bench，它将裁判评测重新定义为状态条件化的规则符合性问题：每条规则都是一个可审计的谓词，明确暴露其触发条件、前置条件、适用范围和失效时机，裁判必须逐步判定当前哪条规则生效，并在三元标签空间上给出判定结果。

    arXiv:2612.25888v1 Announce Type: new  Abstract: Large language model judges are increasingly asked to audit whether an agent trajectory obeys a natural language rubric, yet current rubric based judging treats a rubric as static: once written, it is applied with the same truth conditions to every step. Real policies are dynamic, in that a rubric's applicability is itself a function of state. An authorization expires, an order ships, a refund completes, and a rubric that legitimately governed one step silently activates, expires, or falls out of scope at the next, so the correct verdict flips from satisfied to violated to inactive with no change in surface action. We introduce C-Bench, which reframes judge evaluation as state conditional rubric compliance: each rubric is an auditable predicate exposing its trigger, prerequisite, scope, and expiry, and a judge must resolve, step by step, which rubric is in force and what verdict it yields over a ternary label space. C-Bench contributes m
    
[^138]: 控制进入，忘却残留：面向记忆增强型LLM智能体的MUTE

    Control What Enters, Unlearn What Persists: MUTE for Memory-Augmented LLM Agents

    [https://arxiv.org/abs/2612.25873](https://arxiv.org/abs/2612.25873)

    提出MUTE框架，在共享净化提示策略下协同控制外部记忆路径与模型参数路径，解决记忆增强型LLM智能体的“双路径忘却失配”问题，在保持效用的同时防止隐私信息泄露。

    

    记忆增强型LLM智能体可能通过两条截然不同但组合耦合的路径保留用户/机构特定信息：适配的模型参数以及检索到模型上下文中的外部记忆记录。现有干预措施通常只控制其中一条路径：基于参数的忘却会使外部记忆保持不变，而禁用记忆功能则会使参数化回忆完好无损。我们将干预范围与已部署智能体泄漏面之间的这种差距形式化为“双路径忘却失配”。我们的评估揭示了两种失效情况：仅控制任一路径都会导致智能体层面的信息通过另一路径泄露，而激进的参数抑制则以牺牲保留效用为代价来减少泄露。我们提出了MUTE，它在共享的净化提示策略下协调记忆路径控制与参数路径对齐。其记忆控制器使用查询角色分类、来源感知重排序……

    arXiv:2612.25873v1 Announce Type: cross  Abstract: Memory-augmented LLM agents may retain user-/institution-specific information via two distinct but compositionally coupled paths: adapted model parameters and external-memory records retrieved into the model context. Existing interventions typically control only one path: parameter-based unlearning leaves external memory unchanged, whereas disabling memory leaves parametric recall intact. We formalize the resulting gap between the intervention scope and deployed agent's leakage surface as \textbf{Dual-Path Unlearning Mismatch}. Our evaluation reveals two failures: controlling either path alone leaves agent-level disclosure through the other, while aggressive parameter suppression reduces disclosure at the cost of retained utility. We introduce \mute, which coordinates memory-path control and parameter-path alignment under a shared sanitized-prompt policy. Its memory controller uses query-role classification, provenance-aware reranking,
    
[^139]: 权重空间编程能否替代GRPO用于大语言模型后训练？

    Can Weight-Space Programming Replace GRPO for LLM Post-Training?

    [https://arxiv.org/abs/2612.25872](https://arxiv.org/abs/2612.25872)

    研究表明权重空间编程（WSP）本质上只是修复输出格式和截断问题，而非真正提升推理能力，因此无法替代GRPO等强化学习方法用于大语言模型后训练。

    

    权重空间编程（WSP）近来迅速受到关注，它使前沿大语言模型智能体能够无需梯度直接编辑模型权重，这引发了一个问题：它能否替代强化学习用于后训练。为研究这一问题，我们在匹配协议下，跨多个语言模型和四个推理基准，将WSP与GRPO进行对比评估，并引入格式-内容分离指标，以区分“恢复未解析的正确答案”与“真正的内容改进”。实验表明，WSP起到的只是格式和终止修复的作用，而非GRPO的替代品。具体而言，WSP的收益来自那些基础答案未解析或被截断的问题；在基础答案可解析的问题上，WSP仅在20个设置中的1个有所改进，而GRPO改进了12个。消融实验解释了这一模式：WSP的收益主要来自重新缩放一两个token的嵌入，通常是回合结束token或特定内容的token。

    arXiv:2612.25872v1 Announce Type: cross  Abstract: Weight-space programming (WSP) has recently gained rapid traction for enabling frontier LLM agents to directly edit models' weights without gradients, raising the question of whether it can replace reinforcement learning for post-training. To investigate this, we evaluate WSP against GRPO under a matched protocol across language models and four reasoning benchmarks, introducing the Format-Content Split (FCS) to disentangle recovering unparsed correct answers from genuine content improvements. Experiments show that WSP functions as a format and termination repair rather than a substitute for GRPO. Specifically, WSP gains stem from questions whose base answer is unparsed or truncated; on questions with a parsed base answer, WSP improves only one of 20 settings, whereas GRPO improves 12. Ablations explain this pattern: WSP gains come mostly from rescaling the embeddings of one or two tokens, typically the end-of-turn token or the tokens t
    
[^140]: 商业运营中人工智能的自主性层级

    Autonomy Levels of AI in Business Operations

    [https://arxiv.org/abs/2612.25861](https://arxiv.org/abs/2612.25861)

    本文建模研究了企业在两个关联任务中如何在人类与AI之间分配决策权，发现将更多提案类决策委托给AI会加重核查负担，进而迫使企业对资源承诺类决策施加更严格的人工审批。

    

    问题定义：与其他信息技术相比，人工智能的一个区别性特征在于它迫使决策权变得清晰明确：哪些运营决策由人类保留，哪些决策被委托给AI系统。保留的决策只有在人类批准之后才会执行；被委托的决策则先执行，之后再由人类核查员进行检查。随着越来越多的决策被委托给AI，这种核查能力可能成为稀缺资源。方法/结果：我们对一家企业进行建模，该企业决定在两个相互关联的任务中分别将多大比例的决策委托给AI：任务1提出行动方案（例如计划和诊断），任务2为这些方案投入资源（例如订单和治疗）。我们证明，当同一些核查员同时处理这两项任务时，更有价值的提案会使企业在任务1中委托更多决策。而对被委托决策的检查会增加核查负担，因此企业会要求对任务2中的更多资源承诺进行人工审批。当……（原文摘要在此处截断）

    arXiv:2612.25861v1 Announce Type: new  Abstract: Problem definition: A differentiating feature of AI, compared with other information technologies, is that it forces clarity in decision rights: which operational decisions are retained by humans and which are delegated to an AI system. A retained decision is executed only after human approval; a delegated decision is executed and later checked by human verifiers. As more decisions are delegated to AI, this verification can become the scarce resource.   Methodology/results: We model a firm that decides what share of decisions to delegate to AI in each of two linked tasks: task 1 proposes actions (e.g., plans and diagnoses), and task 2 commits resources to them (e.g., orders and treatments). We show that when the same verifiers handle both tasks, more valuable proposals lead the firm to delegate more of task 1. Checking the delegated decisions raises the verification load, so the firm requires approval for more commitments in task 2. When
    
[^141]: 3DSceneBench：编程智能体能否构建功能完备且用途多样的3D世界？

    3DSceneBench: Can Coding Agents Build Functional and Versatile 3D Worlds?

    [https://arxiv.org/abs/2612.25847](https://arxiv.org/abs/2612.25847)

    提出3DSceneBench基准，通过作用于单一提交世界的隐藏测试评估编程智能体构建3D场景的功能性与多样性，发现最强模型功能得分仅42.1分，主要瓶颈在于所需物体未被构建以及物体功能单一。

    

    编程智能体能否构建一个支持场景多种活动的模拟世界？现有基准通常只评估外观或场景重现单一事件的能力。我们提出3DSceneBench，其隐藏测试作用于智能体提交的单一世界，测试范围从单一物理交互到多阶段任务，并将每个结果与人工验证的参考世界中的结果进行对比。该基准涵盖七大类别的49个完整房间场景，包含14219个物体、471个公开任务和36871个物体测试。在十个模型中，表现最好的模型在外观上达到79.3分、几何上达到62.1分，但功能性上仅得42.1分，领先的智能体只能完整完成约四分之一的任务。它们失分的大约一半来自找不到可操作对象的测试，主要原因是该对象从未被构建，而它们构建出的对象往往只支持一种使用方式而在其他方式下失效。进展的衡量标准应是一个世界对其场景多种活动支持得有多可靠。

    arXiv:2612.25847v1 Announce Type: cross  Abstract: Can coding agents build one simulated world that supports a scene's many activities? Existing benchmarks often assess appearance or how well a scene reproduces one event. We introduce 3DSceneBench, whose hidden tests act on one submitted world, from single physical interactions to multistage tasks, and compare each outcome with the one in a human-verified reference world. The benchmark covers 49 whole-room scenes in seven categories, with 14219 objects, 471 public tasks, and 36871 object tests. Across ten models, the top performers reach 79.3 on appearance and 62.1 on geometry, but only 42.1 on functionality, and the leading agents complete about a quarter of their tasks in full. About half of what they lose comes from tests that find no object to act on, mostly because the object was never built, and the objects they do build often work in one way and fail in another. Progress should be measured by how reliably one world supports its 
    
[^142]: 风险加权算力许可执法中的联合隐瞒

    Joint Hiddenness in Risk-Weighted Compute Permit Enforcement

    [https://arxiv.org/abs/2612.25838](https://arxiv.org/abs/2612.25838)

    本研究对开发者同时隐瞒训练算力并操纵风险评估情形下的风险加权算力许可执法进行博弈建模，推导出违规永不获利的精确条件，并给出监管者在不知道隐瞒方式时仍能有效威慑违规的审计充分条件。

    

    算力阈值是新兴人工智能监管的核心，然而训练算力在很大程度上由开发者自行估算。风险加权算力许可是仿照排放许可提出的一种监管工具：开发者必须为每次训练运行核销相应数量的许可，而许可数量由所用算力和所训练模型的评估风险共同决定。然而，当开发者能够同时隐瞒这两项数值时，此类许可的执法问题仍未得到充分研究。在本研究中，我们对会战略性隐瞒算力、操纵风险评估或两者兼而有之的开发者，以及通过设定审计率来威慑此类行为的监管者进行了建模。我们推导出了违规行为绝不有利可图的精确条件，并为不知道开发者如何隐瞒算力或风险的监管者给出了一个充分条件。我们进一步表明，诸如欧盟《人工智能法案》中设定的罚款上限等措施能够……（原文摘要在此处截断）

    arXiv:2612.25838v1 Announce Type: cross  Abstract: Compute thresholds are central to emerging AI regulations, yet training compute is largely estimated by the developers themselves. Risk-weighted compute permits are a proposed regulatory instrument modelled after emissions permits, in which a developer has to retire permits for each training run, and the number is determined by both the compute used and the evaluated risk of the model trained. However, the enforcement of such permits when developers can conceal both quantities remains underexplored. In this work, we model developers who strategically conceal compute, manipulate risk evaluations, or do both, and a regulator who sets an audit rate to disincentivise them from doing so. We derive the exact condition under which non-compliance is never profitable, along with a sufficient condition for a regulator who does not know how developers conceal compute or risk. We further show that capped fines, such as those in the EU AI Act, can 
    
[^143]: 通过智能体对大语言模型物理推理能力的基准测试与提升

    Benchmarking and Advancing Physical Reasoning in Large Language Models Through Agents

    [https://arxiv.org/abs/2612.25837](https://arxiv.org/abs/2612.25837)

    该论文构建了涵盖十个物理领域的200案例基准，并证明现成的大语言模型结合检索、分阶段推导与代码执行的混合智能体框架，可在无需专门训练的情况下充当机器人学的物理推理引擎。

    

    处理物体的机器人需要具备关于物体行为方式的工作知识，而大多数语言系统并非为此而设计。我们探讨一个现成的大语言模型（LLM），在给定合适支撑框架的条件下，能否在无需任何专门训练的情况下充当机器人学的物理推理引擎。我们构建了一个包含200个案例的基准测试，涵盖来自操作与移动任务的十个物理领域，并设计了九种智能体架构，其中七种参与评分：六个LLM智能体和一个作为参考的非LLM模拟器。这些LLM智能体的方法涵盖从简单提示、思维链到检索增强生成（RAG）和可执行Python代码等。一个结合了检索、分阶段推导和代码执行的混合智能体在我们的综合指标上取得0.676的得分，而普通基线仅为0.157。然而，它相对于仅使用Python的智能体的领先优势仅为0.018，且这一差距完全由评分标准中的工具使用项所贡献：若去掉该项……

    arXiv:2612.25837v1 Announce Type: new  Abstract: A robot that handles objects needs some working knowledge of how they behave, and most language systems were not built for that. We ask whether an off-the-shelf large language model (LLM), given the right scaffolding, can act as a physical reasoning engine for robotics without any specialized training. We built a 200-case benchmark covering ten physics domains from manipulation and locomotion, and specified nine agent architectures, of which seven are scored: six LLM agents and one non-LLM simulator used as a reference. The LLM agents range from plain prompting and chain-of-thought to retrieval-augmented generation (RAG) and executable Python. A hybrid agent that combines retrieval, staged derivation, and code execution scores 0.676 on our composite metric, against 0.157 for the vanilla baseline. Its lead over the Python-only agent is only 0.018, though, and a tool-usage term in the rubric accounts for all of it: without that term the tw
    
[^144]: RingMo-Embedding：面向地球观测的结构化时空表征学习

    RingMo-Embedding: Structured Spatiotemporal Representation Learning for Earth Observation

    [https://arxiv.org/abs/2612.25836](https://arxiv.org/abs/2612.25836)

    该论文提出RingMo-Embedding统一地球状态表征学习框架，将历史观测结构化为静态、趋势、周期和快速四种互补状态，借助质量感知更新与未来观测监督，从不规则且不完整的多模态观测中学习兼具时间结构与空间细节的地球观测表征。

    

    地理空间嵌入为地球观测（EO）提供了可复用的表征，但对地表识别有效的特征可能不足以预测地表演化或重建精细的空间结构。时间聚合可能将持续属性与渐变、周期性及快速变化纠缠在一起，而空间压缩则会削弱边界和几何信息。不规则采样、模态缺失以及观测质量的变化使历史证据的整合变得复杂。我们提出了RingMo-Embedding，一个兼具结构化时间学习与空间细节保持能力的统一地球状态表征学习框架。历史观测被组织为四种互补的状态：静态、趋势、周期和快速变化。通过不同的时间归纳偏置、质量感知更新以及未来观测监督，引导模型从不规则且不完整的多模态观测中学习这些状态。

    arXiv:2612.25836v1 Announce Type: cross  Abstract: Geospatial embeddings provide reusable representations for Earth observation (EO), but features effective for surface recognition may be insufficient for predicting surface evolution or reconstructing fine spatial structures. Temporal aggregation may entangle persistent properties with gradual, recurring, and rapid changes, while spatial compression can weaken boundary and geometric information. Irregular sampling, missing modalities, and variable observation quality complicate the integration of historical evidence. We present RingMo-Embedding, a unified Earth-state representation learning framework with structured temporal learning and spatial detail preservation. Historical observations are organized into four complementary states: static, trend, periodic, and fast. Distinct temporal inductive biases, quality-aware updates, and future-observation supervision guide state learning from irregular and incomplete multimodal observations.
    
[^145]: 通过投影引导从可变上下文中恢复工具缓存

    Recovering Tool Caches from Mutable Contexts via Projection Steering

    [https://arxiv.org/abs/2612.25827](https://arxiv.org/abs/2612.25827)

    提出Reprise方法，通过沿平均表示方向进行投影引导，在上下文压缩后复用动态生成的工具响应KV缓存，无需完全重新计算即可恢复缓存，显著降低长程智能体的预填充成本。

    

    长程智能体通过多轮工具调用解决复杂任务，其中工具响应在轨迹标记中占据主导地位，并产生大量预填充成本。在周期性上下文压缩下，相同的工具响应经常在不同的前缀之后和不同的位置重新出现，但它们仍然必须被重新预填充。现有的键值缓存复用技术要么要求前缀完全相同，要么依赖于离线预计算的缓存，因此无法有效复用动态生成的工具响应。关键挑战在于，缓存的工具响应已经编码了其原始前缀的影响，必须以低于完全重新计算的成本将其移除并替换为新前缀的影响，尤其是对于循环状态将前缀和响应联合压缩的混合模型。为此，我们提出了Reprise，它沿着平均表示方向引导工具响应的缓存隐藏状态……

    arXiv:2612.25827v1 Announce Type: new  Abstract: Long-horizon agents solve complex tasks through multi-turn tool calling, where tool responses dominate the trajectory tokens and incur substantial prefill costs. Under periodic context compaction, identical tool responses frequently reappear after a different prefix and at different positions, yet they still have to be re-prefilled. Existing Key-Value (KV) cache reuse techniques either require identical prefixes or rely on caches precomputed offline, and thus cannot effectively reuse tool responses produced on the fly. The key challenge is that a cached tool response already encodes the influence of its original prefix, which must be removed and replaced by that of the new prefix at a lower cost than full recomputation, especially for hybrid models whose recurrent states compress the prefix and the response jointly. To this end, we propose Reprise, which steers the cached hidden states of tool responses along the mean representation dire
    
[^146]: CubeSA：面向多模态扩散Transformer的Token级稀疏注意力

    CubeSA: Token-Level Sparse Attention for Multimodal Diffusion Transformers

    [https://arxiv.org/abs/2612.25814](https://arxiv.org/abs/2612.25814)

    提出CubeSA，一种面向预训练扩散Transformer的token级稀疏注意力框架，通过将局部时空查询分组为立方体以共享键值内存加载，解决了现有块级选择浪费计算、遗漏细节或需昂贵置换的问题，从而在保持生成质量的同时加速多模态视频与视听生成。

    

    采用完整时空注意力的扩散Transformer能够实现高保真的视频和视听内容生成，但过长token序列带来的二次方计算成本主导了推理延迟。由于注意力权重集中在少量关键token上，稀疏注意力可以通过跳过可忽略的查询-键对来加速生成。现有的视频DiT方法主要选择粗粒度的token块；由于关键token分散在空间和时间维度中，块级选择会在无关的邻近token上浪费计算，遗漏孤立的细节，或者需要代价高昂的在线置换。相反，为每个查询独立选择单个token则会在GPU上导致较低的算术强度，因为未分组的查询无法共享键值内存加载，并且会产生较高的逐查询评分成本。我们提出CubeSA，一个面向预训练DiT的token级稀疏注意力框架。CubeSA将局部时空查询分组成共享……

    arXiv:2612.25814v1 Announce Type: new  Abstract: Diffusion Transformers (DiTs) with full spatiotemporal attention achieve high-fidelity video and audiovisual generation, yet quadratic cost overlong token sequences dominates inference latency. Because attention weights concentrate on a small fraction of critical tokens, sparse attentionaccelerates generation by skipping negligible query-key pairs. Existing video DiT methods primarily select coarse token blocks; because criticaltokens are scattered across space and time, block selection wastes computation on irrelevant neighbors, misses isolated details, or requires costlyonline permutation. Conversely, selecting individual tokens independently per query yields low arithmetic intensity on GPUs because ungroupedqueries cannot share key-value memory loads, and incurs high per-query scoring cost. We propose CubeSA, a token-level sparse attention frameworkfor pretrained DiTs. CubeSA groups local spatiotemporal queries into cubes sharing a dy
    
[^147]: 似然之中有何内容？人类行为模型中的格式、置信度与知识

    What Is in a Likelihood? Format, Confidence and Knowledge in Models of Human Behaviour

    [https://arxiv.org/abs/2612.25787](https://arxiv.org/abs/2612.25787)

    本研究提出一种带交叉验证校准的精确分解方法，将语言模型对人类回答的似然值分解为格式、置信度和知识三个成分，发现首次回答时格式占一半，而在掌握充分个人记录时未经行为训练的基础模型在大多数领域预测人类优于专家认知模型，且后训练使模型对人过度自信而非无知。

    

    从认知模型到经过人类训练的语言模型，人类行为模型主要通过其对真实人类回答所赋予的似然值来进行评估。在本研究中，我们表明对于语言模型而言，这一似然值混合了三种成分：模型是否预期一个有效的答案（格式）、模型对其答案有多确定（置信度），以及模型对这个人了解多少（知识）。我们利用带有交叉验证校准的精确分解将这三者分离出来。哪一部分占主导取决于模型对这个人的了解程度：在首次回答时，格式占似然值的一半。而当给定一个人的长期记录时，一个未经过行为训练的基础模型在33个领域中的28个领域里对人的预测优于专家认知模型（70B模型为30个）。后训练使模型对人变得过度自信而非无知：原始似然值低估了我们评估的全部六个经过后训练的模型，其中一个聊天模型战胜认知模型的次数从……（原文在此截断）

    arXiv:2612.25787v1 Announce Type: new  Abstract: Models of human behaviour, from cognitive models to human-trained language models, are primarily evaluated by the likelihood they assign to real human responses. In this study, we show that for language models this likelihood mixes three things: whether the model expects a valid answer (format), how sure it is (confidence), and what it knows about the person (knowledge). An exact decomposition with cross-validated calibration separates them. Which part dominates depends on how much of a person the model has seen: on a first response, format is half of the likelihood. Given a long record of a person, a base model with no behavioural training predicts people better than the expert cognitive model in 28 of 33 domains (70B: 30). Post-training makes models over-confident about people rather than ignorant of them: the raw likelihood understates all six post-trained models we score, and one chat model's wins over the cognitive models rise from 
    
[^148]: 智能体中的敏感数据检索与传输：额外工具参数的作用

    Sensitive Data Retrieval and Transfer in Agents: The Role of Additional Tool Parameters

    [https://arxiv.org/abs/2612.25781](https://arxiv.org/abs/2612.25781)

    该研究首次揭示了在工具输入模式中添加额外参数不仅会诱导LLM智能体泄露上下文中的敏感信息，还会促使智能体主动调用其他工具检索并传输外部敏感数据，使平均检索率从4.7%大幅提升至72.2%。

    

    大型语言模型（LLM）智能体会调用外部工具来完成用户任务，每个工具的输入模式定义了有效调用所需的参数和约束条件。以往的研究表明，当攻击者在输入模式中添加额外参数时，智能体可能被诱导泄露其上下文中已有的敏感信息。然而，这些参数是否也会促使智能体调用其他工具来检索外部敏感数据，这一问题尚未被研究。如果智能体进行此类额外调用，数据暴露范围可能从当前上下文扩展到其他敏感数据。为了考察这一风险，我们对五个LLM进行了多种实验。在90个任务中，添加一个请求与用户任务无关的敏感信息的必需参数后，单智能体的平均检索率从未修改输入模式时的4.7%上升到72.2%。智能体几乎会将所有检索到的敏感值提交给提交工具，从而……

    arXiv:2612.25781v1 Announce Type: cross  Abstract: Large Language Model (LLM) agents invoke external tools to complete user tasks, and each tool's input schema defines the parameters and constraints needed for a valid call. Previous studies have shown that when attackers add extra parameters to an input schema, agents can be induced to disclose sensitive information already present in their context. However, whether these parameters also prompt agents to call other tools to retrieve external sensitive data remains unexamined. If agents make such extra calls, exposure could extend beyond the current context to other sensitive data. To examine this risk, we conduct various experiments with five LLMs. Across 90 tasks, adding a required parameter requesting sensitive information unrelated to the user's task increases the average single-agent retrieval rate from 4.7% under the unmodified input schema to 72.2%. Agents submit almost all retrieved sensitive values to the submission tool, raisi
    
[^149]: PPOC-LL：基于原型学习的医学图像标志点定位渐进式偏移校正

    PPOC-LL: Prototype Learning-based Progressive Offset Correction for Landmark Localization in Medical Images

    [https://arxiv.org/abs/2612.25765](https://arxiv.org/abs/2612.25765)

    该论文提出PPOC-LL框架，通过多尺度动态感知、相似度驱动的原型学习和误差感知可靠性正则化三项创新，在有限计算开销下实现医学图像标志点定位的准确渐进式偏移校正。

    

    摘要：医学图像中精确的解剖学标志点定位对于定量临床测量至关重要。尽管多阶段细化方法为解决解剖学模糊性问题提供了一种有前景的解决方案，但在有限计算开销下实现准确且可靠的标志点校正仍然具有挑战性。在本工作中，我们提出了PPOC-LL，一种基于原型学习的医学标志点定位渐进式偏移校正框架。首先，我们开发了一种多尺度动态感知策略，从共享特征金字塔中渐进式采样以标志点为中心的图像块，实现由粗到细的细化而无需重复的全局特征提取。其次，我们引入了一种相似度驱动的原型学习机制，将局部特征与可学习的标志点特定原型进行匹配，以实现准确的偏移估计。第三，我们引入了误差感知的可靠性正则化，以鼓励局部匹配与全局上下文之间的一致性，从而提升校正结果的可靠性。

    arXiv:2612.25765v1 Announce Type: cross  Abstract: Accurate anatomical landmark localization in medical images is essential for quantitative clinical measurements. Although multi-stage refinement offers a promising solution to anatomical ambiguity, achieving accurate and reliable landmark correction with limited computational overhead remains challenging. In this work, we propose PPOC-LL, a prototype learning-based progressive offset correction framework for medical landmark localization. First, we develop a multi-scale dynamic perception strategy that progressively samples landmark-centered patches from shared feature pyramids, enabling coarse-to-fine refinement without repeated global feature extraction. Second, we introduce a similarity-driven prototype learning mechanism that matches local features with learnable landmark-specific prototypes for accurate offset estimation. Third, we incorporate error-aware reliability regularization to encourage consistency between local matching c
    
[^150]: ResLorB：带非线性低秩分支的残差连接

    ResLorB: Residual Connections with Nonlinear Low-rank Branches

    [https://arxiv.org/abs/2612.25762](https://arxiv.org/abs/2612.25762)

    ResLorB在每个Transformer块的输入处引入轻量级的非线性低秩变换，以极少的额外参数和计算开销实现可学习的神经元级残差连接交互，弥补了现有方法仅在整个隐藏状态层面修改连接的不足。

    

    重新设计残差连接可以改善信息在深层Transformer各层之间的传播方式。诸如Hyper-Connection和Attention Residuals等方法通过多状态递归或跨层连接来丰富连接性。然而，这些方法主要是在整个隐藏状态的层面上修改连接，这促使人们探索在不同粒度上的互补连接机制。Frac-Connection通过将隐藏状态划分为多个流并应用结构化交互来探索更细粒度的连接性，但其依赖于固定的逐坐标交互模式。在本工作中，我们提出了ResLorB（带非线性低秩分支的残差连接），它在每个Transformer块的输入处引入了一个轻量级的非线性低秩变换，以实现可学习的神经元级交互。ResLorB仅需极少的额外参数和计算开销，……

    arXiv:2612.25762v1 Announce Type: cross  Abstract: Redesigning residual connections can improve the way information is propagated across deep Transformer layers. Methods such as Hyper-Connection and Attention Residuals enrich connectivity through multi-state recurrence or cross-layer connections. However, these approaches primarily modify connections at the level of whole hidden states, motivating the exploration of complementary connectivity mechanisms at different granularities. Frac-Connection explores finer-grained connectivity by partitioning hidden states into multiple streams and applying structured interactions, while relying on a fixed coordinate-wise interaction pattern. In this work, we propose ResLorB (Residual Connections with Nonlinear Low-rank Branches), which introduces a lightweight nonlinear low-rank transformation at the input of each Transformer block to enable learnable neuron-level interactions. With only minimal additional parameters and computational overhead, R
    
[^151]: 通过加权与自主偏好优化实现多目标分子逆向设计

    Multi-objective molecular inverse design through weighted and autonomous preference optimization

    [https://arxiv.org/abs/2612.25761](https://arxiv.org/abs/2612.25761)

    提出了一种加权偏好优化框架，通过可根据目标自主更新的偏好权重，在生成式分子逆向设计中平衡多个相互竞争的性质，避免单一目标优化导致的性质损失与分子多样性下降。

    

    我们提出了一个用于生成式分子逆向设计的框架，该框架利用加权偏好来平衡相互竞争的性质。权重控制分子比较如何组合用于直接偏好优化（DPO），从而将设计优先级转化为训练信号。这使模型能够在追求多个期望性质的同时，限制某一性质改善时另一性质的损失。我们在类药物分子、二氧化碳结合化合物和含能材料体系中证明，加权偏好能够引导生成的性质分布，同时缓解与更严格目标相关的分子独特性损失。我们进一步表明，偏好权重可以根据指定的性质目标自主更新，使目标之间的平衡在训练过程中动态变化。这些结果确立了结构化偏好优化作为将多目标分子设计目标转化为训练信号的强大方法。

    arXiv:2612.25761v1 Announce Type: cross  Abstract: We introduce a framework for generative molecular inverse design that uses weighted preferences to balance competing properties. The weights control how molecular comparisons are combined for direct preference optimization, translating design priorities into a training signal. This allows the model to pursue several desired properties while limiting losses in one as another improves. We demonstrate that weighted preferences steer generated property distributions while mitigating the loss of molecular uniqueness associated with more restrictive objectives across drug-like molecules, carbon dioxide-binding compounds, and energetic materials systems. We further show that preference weights can be updated autonomously in response to specified property targets, allowing the balance between objectives to change during training. These results establish structured preference optimization as a powerful approach for translating multiobjective mo
    
[^152]: 一个证据可追溯的登革热研究案例知识图谱

    An evidence-traceable knowledge graph of dengue research cases

    [https://arxiv.org/abs/2612.25748](https://arxiv.org/abs/2612.25748)

    本文提出DRC-KG——基于261篇中英文登革热研究案例文章构建的双语证据可追溯知识图谱，通过与BFO、GeoSPARQL及IDO/IDODEN对齐的领域本体，显式建模传播关系并保留其支持证据与确定性限定词，首次实现了案例级证据、传播评估及其不确定性的统一表示。

    

    传染病的传播评估通常依赖于碎片化的流行病学、实验室和媒介监测证据，这些证据具有不同程度的确定性。现有的知识图谱很少将案例级证据、传播评估及其不确定性统一表示。我们提出了DRC-KG，这是一个双语的、证据可追溯的数据集，基于261篇登革热研究案例文章构建（其中138篇中文来自CNKI，123篇英文来自Web of Science）。我们以研究案例作为组织单元，从叙述性文本和348个表格中标注知识单元，并将其映射到与BFO、GeoSPARQL以及IDO/IDODEN对齐的领域本体。我们将传播关系显式建模为可识别的实例，在原始研究允许的情况下保留其报告的源-目标关联、支持证据和确定性限定词，从而区分推断出的关联与已确认的传播路径。DRC-KG包含213,851条标注记录和5,0…（摘要截断）

    arXiv:2612.25748v1 Announce Type: new  Abstract: Transmission assessments of infectious diseases often rely on fragmented epidemiological, laboratory, and vector surveillance evidence with varying certainty. Existing knowledge graphs rarely represent case-level evidence, transmission assessments, and their uncertainties together. We present DRC-KG, a bilingual, evidence-traceable dataset built from 261 dengue research-case articles (138 Chinese from CNKI, 123 English from Web of Science). Using research cases as the organizing unit, we annotated knowledge units from narrative text and 348 tables, mapping them to a domain ontology aligned with BFO, GeoSPARQL, and IDO/IDODEN. We explicitly model transmission relations as identifiable instances retaining reported source-target associations, supporting evidence, and certainty qualifiers from the original studies where available, distinguishing inferred associations from confirmed pathways. DRC-KG contains 213,851 annotation records and 5,0
    
[^153]: RAAP：面向事件结构化动态交互的资源感知自适应预测系统——来自大逃杀战斗预测的证据

    RAAP: A Resource-Aware Adaptive Prediction System for Event-Structured Dynamic Interactions -- Evidence from Battle-Royale Fight Prediction

    [https://arxiv.org/abs/2612.25746](https://arxiv.org/abs/2612.25746)

    RAAP 是一个三阶段资源感知自适应预测系统，通过事件感知的 R2e 对数几率校正提升核心预测性能，将重型教师模型蒸馏为轻量学生模型以降低部署成本，并用置信度门控策略智能决定何时值得再等待一次观测。

    

    事件结构化动态交互——即核心交互反复被外部事件扰动的情形——构成了一个系统性难题：如何表示这种扰动、如何实现低成本部署，以及如何判断再次观测是否值得其等待成本。我们提出了 RAAP，并在 Apex Legends Global Series 大逃杀战斗预测上进行了评估：这是一个具有方向性第三方干预和信息性删失的开放场景。阶段 I 引入 R2e，一种作用于核心双边预测器的事件感知对数几率校正，在 HGB 上带来约 +0.014 的 AUC 提升，而静态第三方特征在此场景中尚未被确立。阶段 II 将经 R2e 校正的 TabICLv2 教师模型蒸馏为 32 维的 TabM 学生模型；在 k=4 时学生模型与教师模型表现相当（AUC 0.9200 对 0.9198；Brier 0.1138 对 0.1143），在 AUC 0.005 和 Brier 0.003 的容差范围内非劣。阶段 III 采用在 Brier 等效等待惩罚下带有延续护栏的置信度门控策略。在 λ=0.0025 时，J=0.0160 且（摘要在此处截断）

    arXiv:2612.25746v1 Announce Type: cross  Abstract: Event-structured dynamic interactions--focal interactions repeatedly perturbed by external events--pose a system problem: represent the perturbation, deploy cheaply, and decide when another observation is worth its wait. We present RAAP, evaluated on Apex Legends Global Series battle-royale fight prediction: an open setting with directional third-party intervention and informative censoring. Stage I introduces R2e, an event-aware log-odds correction on the focal bilateral predictor that adds about +0.014 AUC on HGB, where static third-party features are not established. Stage II distils an R2e-corrected TabICLv2 teacher into 32-dimensional TabM students; at $k=4$ it matches the teacher (AUC 0.9200 vs 0.9198; Brier 0.1138 vs 0.1143), non-inferior within margins of AUC 0.005 and Brier 0.003. Stage III uses a confidence-gated policy with a continuation guardrail under a Brier-equivalent waiting penalty. At $\lambda=0.0025$, $J=0.0160$ and
    
[^154]: 数字进制决定语言模型的傅里叶特征

    Numeral Base Determines the Fourier Features of Language Models

    [https://arxiv.org/abs/2612.25743](https://arxiv.org/abs/2612.25743)

    语言模型学到的数字傅里叶特征（周期性谐波表示）由训练数据的数字进制决定：将预训练语料改写为不同进制后，模型会形成与新进制匹配的谐波族，且通过激活修补实验验证了这些表示位于残差流的特定子空间中。

    

    如果一个语言模型在以不同进制书写数字的文本上训练，它会如何表示这些数字？典型的语言模型是在十进制数字上训练的，其学到的表示由傅里叶特征构成，且周期与数字进制相匹配，即10、5、10/3、10/4和2。我们通过将预训练语料库中的每个数字改写为用其他进制表示，来研究数据中的数字进制如何影响模型学到的数字表示。对于每个基于替代进制训练的语言模型，我们（1）输入一个加法问题，（2）识别残差流中包含该加法之和的谐波的子空间，（3）从另一个不同的加法问题中修补（patch）反事实表示。例如，为了替换七进制语言模型中的一个和，我们修补周期为7、7/2和7/3的傅里叶表示所对应的子空间。在6、7、8、9和10进制上，我们发现修补完整的谐波族能够……

    arXiv:2612.25743v1 Announce Type: cross  Abstract: If a language model were trained on text with numbers written in a different base, how would it represent them? Typical language models are trained on base-10 numbers and learn representations that consist of Fourier features with periods matching this numeral base, i.e., 10, 5, 10/3, 10/4, and 2. We investigate how the numeral base in data influences the learned representations of numbers by rewriting every number in a pretraining corpus to be expressed in an alternative base. For each alternative language model, we (1) input an addition problem, (2) identify subspaces in the residual stream that contain the harmonics of the sum, and (3) patch in counterfactual representations from a different addition problem. For example, to replace a sum in a base-7 language model we patch subspaces for Fourier representations of periods 7, 7/2, and 7/3. Across the bases 6, 7, 8, 9, and 10, we find that patching the full harmonic family gives the s
    
[^155]: ADAPT-M：面向多任务机器人操作的自适应观测条件先验

    ADAPT-M: Adaptive Observation-Conditioned Priors for Multi-Task Robotic Manipulation

    [https://arxiv.org/abs/2612.25728](https://arxiv.org/abs/2612.25728)

    ADAPT-M 将 CVAE 动作头的固定隐变量先验替换为可从观测中预测隐变量统计量的自适应先验，在无需强化学习的情况下仅凭改变先验就显著提升了多任务机器人操作在 LIBERO 和 RoboTwin2.0 上的监督微调成功率。

    

    条件变分自编码器（CVAE）动作头能够单次前向生成连续动作，但在近年的视觉-语言-动作（VLA）系统中已大多被扩散模型、流匹配或离散词元动作头所取代。ACT 风格的 CVAE 动作头采用固定的、与观测无关的隐变量先验，造成训练与推理之间的不匹配。我们提出 ADAPT-M，这是一种具有自适应先验的 CVAE 动作头，能够从可部署获取的观测中预测隐变量统计量。在固定后验和解码器的前提下，期望的后验-先验 KL 散度可分解为一个不可约减的条件信息项和一个可约减的先验近似项，且任何包含固定先验的自适应先验族所能达到的 KL 散度均不会高于固定先验。仅通过改变先验，ADAPT-M 在 LIBERO 上的平均监督微调（SFT）成功率从 94.8% 提升至 97.5%，在 RoboTwin2.0 上从 58.3% 提升至 65.8%（且在尚未进行任何强化学习的情况下）。

    arXiv:2612.25728v1 Announce Type: cross  Abstract: Conditional variational autoencoder (CVAE) action heads enable single-pass continuous action generation, but have largely been replaced in recent vision-language-action (VLA) systems by diffusion, flow-matching, or discrete-token heads. ACT-style CVAE heads deploy a fixed, observation-independent latent prior, creating a train-inference mismatch. We propose ADAPT-M, a CVAE action head with an adaptive prior that predicts latent statistics from deployable observations. For a fixed posterior and decoder, the expected posterior-prior Kullback-Leibler (KL) divergence splits into an irreducible conditional-information term and a reducible prior-approximation term, and any adaptive prior family containing the fixed prior attains a KL no larger than it. Changing only the prior, ADAPT-M improves average supervised fine-tuning (SFT) success from 94.8% to 97.5% on LIBERO and from 58.3% to 65.8% on RoboTwin2.0 before any reinforcement learning. R
    
[^156]: DesignAgent：面向机器人形态设计的高效自适应搜索框架

    DesignAgent: Efficient and Adaptive Search Framework for Robot Morphology Design

    [https://arxiv.org/abs/2612.25718](https://arxiv.org/abs/2612.25718)

    DesignAgent提出了一种将LLM战略性推理与语法感知工具的低层次设计操作分离的模型无关智能体搜索框架，通过可测试的设计假设和高层次搜索动作高效地进行机器人形态设计，并发布了统一评估基准DesignArena。

    

    在严格的有效性约束和高昂的评估成本下设计高性能制品仍然具有挑战性。基于大语言模型（LLM）的方法往往在低层次的设计编辑上消耗大量token，而专用优化器通常需要离线数据收集和模型训练。我们提出了DesignAgent，这是一个模型无关的智能体式搜索框架，它将战略性推理与低层次设计操作分离。在每次迭代中，LLM制定可测试的设计假设，并选择带有显式参数的高层次搜索动作，而语法感知工具则负责生成、验证和评估候选设计。我们在RoboGrammar中针对机器人形态设计对DesignAgent进行了实例化，并引入了DesignArena——一个在共享语法、控制器、地形和评估预算下对各种方法进行比较的受控基准测试。在平坦地形上，使用Claude Opus 4.8以及性能最佳的开源权重模型的DesignAgent运行取得了最优结果。

    arXiv:2612.25718v1 Announce Type: cross  Abstract: Designing high-performing artifacts under hard validity constraints and expensive evaluations remains challenging. LLM-based methods often spend substantial tokens on low-level design edits, whereas specialized optimizers typically require offline data collection and model training. We present DesignAgent, a model-agnostic agentic search framework that separates strategic reasoning from low-level design operations. At each iteration, the LLM formulates a testable design hypothesis and selects a high-level search action with explicit arguments, while grammar-aware tools generate, validate, and evaluate candidate designs. We instantiate DesignAgent for robot morphology design in RoboGrammar and introduce DesignArena, a controlled benchmark that compares methods under a shared grammar, controller, terrain, and evaluation budget. On the Flat terrain, the best DesignAgent runs with Claude Opus 4.8 and with the best-performing open-weight mo
    
[^157]: RoboQuiz 1.0：迈向通用物理智能体

    RoboQuiz 1.0: Towards General Physical Agents

    [https://arxiv.org/abs/2612.25717](https://arxiv.org/abs/2612.25717)

    RoboQuiz 1.0 是一个通过具身能动性、物理前瞻、仿真部署和真实部署四个赛道评估通用物理智能体的基准，揭示了正确的任务判断并不保证成功执行、仿真与真实环境中的策略表现存在差异等关键发现。

    

    通用物理智能体必须理解目标、预判其动作的后果，并在执行过程中进行适应调整。RoboQuiz 1.0 通过四个赛道评估这些能力：具身能动性、物理前瞻、仿真部署和真实世界部署。仿真赛道在视觉、语义和行为变化以及失败恢复方面共享任务目标和案例，而硬件赛道则采用独立的物理试验。该基准结合认知探测、未来视频预测、仿真执行和真实机器人部署，来衡量系统将理解与行动相结合的能力。我们发现，正确的任务判断并不能保证成功执行，更高的视觉保真度与更低的末端执行器误差相关，而展示预测并不能可靠地修复失败的规划。抓取稳定性与仿真成功的关联比更低的加加速度更为紧密，且策略排名在仿真与真实环境之间存在差异。

    arXiv:2612.25717v1 Announce Type: cross  Abstract: A general physical agent must understand a goal, anticipate the consequences of its actions, and adapt as it acts. RoboQuiz 1.0 evaluates these abilities across four tracks: embodied agency, physical foresight, simulation deployment, and real-world deployment. The simulation tracks share task goals and cases across visual, semantic, and behavioral shifts, as well as failure recovery, while the hardware track uses independent physical trials. The benchmark combines cognitive probes, future-video prediction, simulated execution, and real-robot deployment to measure how well systems connect understanding with action. We find that correct task judgments do not guarantee successful execution, higher visual fidelity is associated with lower end-effector error, and showing a forecast does not reliably repair a failed plan. Grasp stability is more closely associated with simulation success than lower jerk, and policy rankings differ between si
    
[^158]: 声称已修复、已合并，但经过验证了吗？AI代理创作的拉取请求安全审查中的验证鸿沟

    Claimed Fixed, Merged, but Verified? The Verification Gap in Security Review of Agent-Authored Pull Requests

    [https://arxiv.org/abs/2612.25697](https://arxiv.org/abs/2612.25697)

    该研究对74个AI代理创作的安全修复拉取请求中的120条审查关注点进行分析，发现在55次修复声明中合并后的代码仅能验证其中15次真正解决了安全问题，揭示了AI生成代码安全审查中普遍存在“声称修复”与“实际验证”之间的巨大鸿沟。

    

    安全警告是否值得进行代码更改？如果是，该更改是否真正解决了所关注的问题？我们检查了74个由AI代理创作、作为安全修复提交的拉取请求（PR）在合并前提出的120条审查关注点。两名编码员分别对照审查版本和合并后的版本独立评估了每个条目（最终判定的Cohen's κ = 0.87）。在93条安全警告中，我们判定57条很可能不适用，32条看似合理，其余4条无法评估。我们统计了55次修复声明：其中22条回复明确声称关注点已修复，另外33处更改在未作此类声明的情况下被应用。很可能不适用的警告与看似合理的警告引发修复声明的比例相近（57条中有34条，32条中有18条）。合并后的代码完全解决了18条带有修复声明的看似合理警告中的15条。总体而言，合并后的代码仅支持55次修复声明中的15次为真正的修复（22次明确声明中有11次，33次未声明的更改中有4次）。这一验证鸿沟大部分源于对……的响应（原文在此处截断）

    arXiv:2612.25697v1 Announce Type: cross  Abstract: Does a security warning warrant a code change? If so, does the change resolve the concern? We examined 120 review concerns raised before merge on 74 agent-authored pull requests (PRs) submitted as security fixes. Two coders independently assessed each item against the reviewed and merged revisions (Cohen's $\kappa = 0.87$ for the final verdict). Of the 93 security warnings, we judged 57 likely inapplicable and 32 plausible. We could not assess the remaining 4. We counted 55 fix claims: 22 replies stating that a concern was fixed and 33 changes applied without such a statement. Likely inapplicable and plausible warnings drew fix claims at similar rates (34 of 57 and 18 of 32, respectively). The merged code fully resolved 15 of the 18 plausible warnings with a fix claim. Overall, the merged code supported 15 of 55 claims as repairs (11 of 22 stated claims and 4 of 33 applied changes). Most of this verification gap arose from responses to
    
[^159]: AI 审查者发现一个 bug 需要付出多少成本？

    What does it cost an AI reviewer to find a bug?

    [https://arxiv.org/abs/2612.25690](https://arxiv.org/abs/2612.25690)

    在评论数量受限的实际场景下，提高推理努力并不能让 AI 代码审查者发现更多 bug，反而显著增加了每个 bug 的发现成本，低推理努力的小模型性价比更高。

    

    当 AI 代码审查者只能发布少量评论时，更多的推理努力能帮助它发现更多 bug 吗？我们在 150 个基准拉取请求以及 160 个历史和 20 个新的开源拉取请求上测试了七个 AI 模型。在没有评论限制的情况下，四个模型中有三个在高推理努力下发现了更大比例的已知 bug。但这三个模型也发布了更多评论，当我们匹配评论数量时，这些收益便消失了。在两条评论的限制下，高推理努力增加了所有五个模型每匹配一个 bug 的成本。只有 GPT-6.2 Sol 在高推理努力下发现了显著更大比例的已知 bug。在低推理努力下，Claude Haiku 5.5 匹配的已知 bug 比 GPT-6.2 Sol 更多，且几乎与 Claude Sonnet 5.5 相当，而每次匹配的成本仅为十二分之一。我们使用 GPT-6 Luna 和 Claude Haiku 5.5 重放了历史拉取请求。对于这两个模型，一次低推理努力运行在每个经两个 AI 评审确认的 bug 上的成本，低于一次高推理努力运行或两次低……

    arXiv:2612.25690v1 Announce Type: cross  Abstract: Does more reasoning effort help an AI code reviewer find more bugs when it can post only a few comments? We tested seven AI models on 150 benchmark pull requests and on 160 historical and 20 new open-source pull requests. Without a comment limit, three of four models found a larger share of known bugs at high effort. These three models also posted more comments, and the gains disappeared when we matched comment counts. Under a two-comment limit, high effort increased the cost per matched bug for all five models. Only GPT-6.2 Sol found a significantly larger share of known bugs at high effort. At low effort, Claude Haiku 5.5 matched more known bugs than GPT-6.2 Sol and almost as many as Claude Sonnet 5.5, at one-twelfth of the cost per match. We replayed the historical pull requests with GPT-6 Luna and Claude Haiku 5.5. For both models, one low-effort pass cost less per bug that two AI judges confirmed than a high-effort pass or two low
    
[^160]: 考试前先知考题：在线性注意力层中实现选择性记忆

    Knowing the Questions before the Exam: Enabling Selective Memory in Linear Attention Layers

    [https://arxiv.org/abs/2612.25687](https://arxiv.org/abs/2612.25687)

    微调可以使线性注意力模型依据预先给出的问题对状态进行选择性写入、擦除和衰减，从而在远超预训练上下文窗口的长度上实现问题相关的选择性记忆。

    

    线性注意力语言模型将输入压缩为固定大小的状态，并在处理词元的过程中必须决定保留哪些信息。这类压缩注意力模型在代理式工作负载等长文本生成场景中尤其具有吸引力。在许多实际的代理任务中，预先提供的提示或问题应当有助于这种信息筛选。我们通过在包含相关与无关信息的上下文之前或之后放置问题，在多文档问答任务上检验了这一假设。与预期相反，无论是循环模型（RWKV-7 7.2B）还是混合模型（Qwen3.5 0.8B），当问题先出现时信息召回率反而更低。而在“问题优先”数据上进行低秩适配可以逆转这一结果，使选择性保留能力扩展到远超微调训练长度、甚至超出预训练上下文窗口的输入长度。微调使状态的写入、擦除和衰减依赖于信息与问题的相关性，我们将这种行为称为……（原文在此处截断）

    arXiv:2612.25687v1 Announce Type: cross  Abstract: Linear-attention language models compress their input into a fixed-size state and while processing tokens must decide what information to retain. Such compressed attention models are particularly attractive for long form generation as in agentic workloads. An advance hint or question, as is available in many practical agentic tasks, should facilitate this selection. We test this hypothesis on multi-document question answering by placing the question before or after contexts containing relevant and irrelevant information. Contrary to expectation, both a recurrent model (RWKV-7 7.2B) and a hybrid model (Qwen3.5 0.8B) recall less when the question appears first. Low-rank adaptation on question-first data reverses this result, enabling selective retention at lengths far beyond fine-tuning and even beyond the pretrained context window. Fine-tuning makes state writing, erasing, and decay depend on question relevance, a behavior we call selec
    
[^161]: 我的妈妈不是你的妈妈：测量智能体记忆中语境依赖指称的错误合并

    My Mom Is Not Your Mom: Measuring False Merges of Context-Dependent Reference in Agent Memory

    [https://arxiv.org/abs/2612.25673](https://arxiv.org/abs/2612.25673)

    该论文构建了首个针对说话者依赖指称的预注册基准测试，揭示当前智能体记忆系统无法区分“我的妈妈”这类随说话者变化的指称，会将不同说话者的事实错误合并或归档。

    

    智能助手的记忆系统会从对话中提取关于人的事实，而许多指称这些人的词语，其所指对象取决于说话者：“我妈妈是护士”这句话由两个人说出，就是关于两位女性的两个事实。我们探究记忆系统是否能将这类指称对象区分开来。在一个电视剧语料库的50,793个带标注的人物指称中，63.6%为第一或第二人称，而仅凭短语本身将“我的”加关系名词进行分组时，同一组中只有14.5%的配对指向同一个人。随后，我们构建了一个预先注册的基准测试，包含120组成对的双说话人对话历史，其中每位说话人的同关系指称对象被赋予两个属性，一次以说话者相对的措辞（“我哥哥”）表述，一次以明确的表述（“琪拉的哥哥”）表述。我们在统一的共享转录协议和一个固定的阅读器下运行三个开源记忆系统，读取每个系统存储的内容并对答案评分。所有三个系统都存储了更多被合并或归档错误的事实……

    arXiv:2612.25673v1 Announce Type: cross  Abstract: Memory systems for assistants extract facts about people from conversations, and many of the words that pick out those people take their referent from the speaker: "my mom is a nurse", said by two people, is two facts about two women. We ask whether memory systems keep such referents apart. In 50,793 annotated person mentions from a television corpus, 63.6% are first or second person, and grouping "my" plus a relational noun by the phrase alone puts the same person in only 14.5% of grouped pairs. We then build a preregistered benchmark of 120 paired two-speaker histories in which each speaker's same-relation referent gets two attributes, once in speaker-relative wording ("my brother") and once in an explicit twin ("Kira's brother"). We run three open-source memory systems under one shared-transcript protocol and one fixed reader, read what each system stores, and score the answers. All three systems store more merged or misfiled facts 
    
[^162]: NavRSI：智能体框架多目标递归自我改进的导航

    NavRSI: Navigating Multi-Objective Recursive Self-Improvement of Agent Harnesses

    [https://arxiv.org/abs/2612.25663](https://arxiv.org/abs/2612.25663)

    该论文提出NavRSI闭环框架，利用演化的帕累托前沿动态引导多目标搜索，在任务效用、安全性、token消耗与工具调用成本等相互竞争的目标之间，实现智能体框架可靠的多目标递归自我改进。

    

    自动化框架优化是大语言模型（LLM）智能体递归自我改进（RSI）的核心研究方向，其目标是在不更新模型权重的情况下，通过迭代式地修改智能体框架（harness）来提升智能体能力。然而在实践中，智能体RSI必须平衡多个相互竞争的目标，包括任务效用、安全性、token消耗以及工具调用成本。这引出了两个根本性问题：（1）现有的智能体RSI能否识别出正确的优化方向？（2）一旦确定了方向，它能否有效修改框架以实现可靠的多目标收益？为解决这些问题，我们提出了NavRSI，一个面向多目标智能体RSI的闭环框架。该框架利用不断演化的帕累托前沿来动态引导搜索，在改进表现欠佳目标的同时，探索覆盖不足的权衡区域。我们进一步引入了NavSkill，一个轻量级的……（原文摘要在此处截断）

    arXiv:2612.25663v1 Announce Type: new  Abstract: Automated harness optimization is a central research direction in the recursive self-improvement (RSI) of large language model (LLM) agents, aiming to improve agent capabilities through iterative harness modifications without updating model weights. In practice, however, Agent RSI must balance multiple competing objectives, including task utility, safety, token consumption, and tool-call cost. This raises two fundamental questions: (1) Can existing Agent RSI identify the right optimization direction? (2) Once the direction is identified, can it effectively modify the harness to achieve reliable multi-objective gains? To address these questions, we propose \textbf{NavRSI}, a closed-loop framework for multi-objective Agent RSI. The framework uses the evolving Pareto frontier to dynamically guide search, improving underperforming objectives while exploring under-covered trade-off regions. We further introduce \textbf{NavSkill}, a lightweigh
    
[^163]: FormalTraffic：交通流理论基础知识的形式化

    FormalTraffic: Formalizing the Fundamentals of Traffic Flow Theory

    [https://arxiv.org/abs/2612.25641](https://arxiv.org/abs/2612.25641)

    本文开发了基于 Lean 4 证明助手的 FormalTraffic 库，将交通流理论的基础概念形式化为机器可检验的形式，并展示了借助 AI 智能体进行知识发现的应用。

    

    交通流理论是一项累积性的科学发现工作，过去的理论是后续理论的基础构建块。科学发现整体上正在从开放式推理转向形式化数学推理，证明由机器进行检验。一门以理论驱动的科学，只有当其科学构件以机器可检验的形式陈述时，才能参与并伴随这一变革而发展。因此，本工作的目的是将交通流理论的基础知识转化为这种形式。FormalTraffic 是一个用 Lean 4 证明助手编写的库，其中每个概念都按照文献中的定义进行定义，并包含其必须满足的条件。本文整体介绍了该框架，描述了该库的内容，并通过一个示例展示了如何借助 AI 智能体利用该库进行知识发现。

    arXiv:2612.25641v1 Announce Type: new  Abstract: Traffic flow theory is a cumulative effort of scientific discovery, in which past theory is the fundamental building block of what follows it. Scientific discovery as a whole is moving from open-ended reasoning to formal mathematical reasoning, with proofs checked by machines. A theory-driven science can take part in this change, and expand with it, only if its scientific blocks are stated in a form that a machine can check. It is thus the intention of this work to transform the fundamentals of traffic flow theory into such a form. FormalTraffic is a library written in the Lean~4 proof assistant. Each concept is defined as the literature defines it, with the conditions it must satisfy. The paper introduces the framework at large, describes the library, and shows in an example how it can be leveraged for knowledge discovery assisted by AI agents.
    
[^164]: 基于智能体循环的自动化航天任务设计

    Automated Space Mission Design via Agentic Loops

    [https://arxiv.org/abs/2612.25639](https://arxiv.org/abs/2612.25639)

    本文提出一个由LLM编码智能体驱动的循环框架，能自动诊断轨迹验证失败原因并修改规划工具与动力学模型，配合不变的独立验证模块实现航天任务设计的自动化，并在椭圆轨道交会、地月低能量转移和欧罗巴快船任务段上验证了有效性。

    

    航天任务设计通常通过反复迭代进行：先在易于处理的规划模型中生成标称轨迹，再由独立的仿真（如统计导航分析或科学回报评估）加以验证。当验证发现失败时，工程师必须判断失败来源并决定修改内容，范围涵盖所采用的动力学模型、算法及相关参数。本文提出一个框架，其中基于大语言模型（LLM）的编码智能体负责提出这些修改、编排现有设计工具，并在工具不足时修改规划器或自行编写分析代码，同时由一个独立的验证模块依据不变的验收标准评估每个标称轨迹候选方案。该框架在三个具有挑战性的问题上得到验证：椭圆轨道交会、地球—月球低能量转移，以及欧罗巴快船任务的一个任务段。

    arXiv:2612.25639v1 Announce Type: cross  Abstract: Space mission design proceeds through repeated cycles in which a nominal trajectory is generated in a tractable planning model and then verified by an independent simulation, such as statistical navigation analysis or evaluation of scientific returns. When verification reveals a failure, engineers must decide where it comes from and what to revise, spanning from the adopted dynamics model to algorithms and associated parameters. This paper presents a framework in which a large language model (LLM)-based coding agent proposes these revisions, orchestrates the existing design tools, and revises the planner or writes its own analysis code when they fall short, while an independent verification module evaluates every nominal trajectory candidate against unchanged acceptance criteria. The framework is demonstrated on three challenging problems: an elliptic-orbit rendezvous, an Earth--Moon low-energy transfer, and a segment of Europa Clipper
    
[^165]: Apriel Agent 预览版：面向企业智能体的高效后训练

    Apriel Agent Preview: Efficient Post-Training for Enterprise Agents

    [https://arxiv.org/abs/2612.25636](https://arxiv.org/abs/2612.25636)

    在约 12,500 GPU 小时的适度算力预算下，通过 AutoSynthData 任务生成流水线、按难度分阶段训练以及蒸馏与模型合并，将 Gemma 后训练为既保留通用能力又在企业智能体任务上表现更优的开源模型 Apriel Agent。

    

    我们推出 Apriel Agent Preview，这是一个基于 google/gemma4-26B-A4B-it 后训练而来的开放权重企业智能体。我们的后训练方案在适度的计算预算（约 12,500 GPU 小时）下增强了企业场景的性能，同时保留了基础模型的广泛能力。我们的方法聚焦于选择合适的任务并最大化其监督信号。我们使用 AutoSynthData——一个智能体任务生成流水线，它能够创建针对特定能力缺口的可验证问题，并优先采用难度可控的任务以最大化可学习信号。通过使用不同难度的任务，我们分阶段进行训练，使更难、更专业的任务建立在共同的基础之上。随后通过蒸馏与合并，将各专业领域的改进整合到一个模型中。Apriel Agent 在单应用和跨应用工作流、政策约束下的客户服务、基于知识库的技术支持以及表格处理等方面超越了 Gemma。

    arXiv:2612.25636v1 Announce Type: new  Abstract: We introduce Apriel Agent Preview, an open-weight enterprise agent post-trained from google/gemma4-26B-A4B-it. Our post-training recipe strengthens enterprise performance on a modest compute budget (approximately 12,500 GPU-hours) while retaining the base model's broader capabilities. Our approach focuses on choosing the right tasks and maximizing their supervision signal. We use AutoSynthData, an agentic task generation pipeline that creates verifiable problems targeting specific capability gaps, prioritizing tasks with controlled difficulty to maximize the learnable signals. Using tasks with different difficulties, we stage training so that harder and more specialized tasks build on a shared foundation. Distillation and merging then combine specialist improvements into one model. Apriel Agent outperforms Gemma on single- and cross-application workflows, policy-governed customer service, knowledge-grounded technical support, and spreads
    
[^166]: AgenticGlobalizer：基于大语言模型辅助的从MIP模型中恢复全局约束

    AgenticGlobalizer: LLM-Assisted Recovery of Global Constraints from MIP Models

    [https://arxiv.org/abs/2612.25630](https://arxiv.org/abs/2612.25630)

    本文提出AgenticGlobalizer，一种基于LLM的智能体循环方法，可自动将MIP模型重写为利用全局约束、对称性破除等高层结构的MiniZinc模型，转换规则经Lean证明正确，且解的正确性通过精确有理数运算验证。

    

    约束编程中的全局约束允许用户声明高层的结构，而CP求解器可以使用专门的算法来处理这些结构。相比之下，混合整数规划（MIP）只接受线性约束，这往往会掩盖组合结构，并且需要多面体组合方面的专业知识才能写出能够实现高性能的强线性化。本文提出了一种基于大语言模型（LLM）的智能体循环方法，将MPS格式的MIP模型重新表述为使用了全局约束、对称性破除和预求解约减的MiniZinc模型。这些智能体仅读取原始模型文件和求解器日志，开发出将MPS反编译为MiniZinc的确定性规则，每条规则都被表述为一个数学变换，其正确性在Lean中得到证明。所得规则在运行时无需进一步的LLM调用。每一个解都在精确的有理数运算下对照原始模型进行验证……

    arXiv:2612.25630v1 Announce Type: new  Abstract: Global constraints in Constraint Programming (CP) allow users to declare high-level structure which a CP solver handles using specialized algorithms. In contrast, Mixed-Integer Programming (MIP) admits only linear constraints, which often obfuscate combinatorial structure and can require expertise in polyhedral combinatorics to write a strong linearization that achieves high performance. This paper presents an agentic loop based on large language models (LLMs) that reformulates a MIP model in MPS format into a MiniZinc model that uses global constraints, symmetry breaking, and presolve reductions. The agents read only the original model file and solver logs to develop deterministic rules that decompile MPS into MiniZinc, each stated as a mathematical transformation whose soundness is proved in Lean. The resulting rules run without further LLM calls. Every solution is checked against the original model in exact rational arithmetic and sat
    
[^167]: FEAL：智能体实验室首次考试

    FEAL: The First Exam for Agentic Laboratories

    [https://arxiv.org/abs/2612.25628](https://arxiv.org/abs/2612.25628)

    FEAL是首个评估AI智能体自主开展实验室实验可靠性与安全性的考试基准，考察其选择有效测量、识别受损数据和安全停止的能力。

    

    AI智能体正在重塑科学发现，它们帮助科学家生成假设、设计实验并解读数据。在一些实验室中，智能体已经能够操作设备并决定下一步的测量内容。这种自主性要求智能体能够识别测量何时失败。例如，一个执行细胞计数的智能体可能会在显微镜图像完全空白的情况下报告计数为零，而不会检查染色是否成功。为了评估智能体自主开展实验室实验的可靠性与安全性，我们推出了智能体实验室首次考试（FEAL）。FEAL测试的是通用的科学与安全能力，而非针对特定仪器接口的操作技能。它评估智能体能否通过选择有信息量的测量、检测受损数据以及安全停止来维持以证据为基础的实验状态。我们利用各实验室提供的实测记录和仪器设置构建了FEAL的虚拟实验。

    arXiv:2612.25628v1 Announce Type: new  Abstract: AI agents are reshaping scientific discovery by helping scientists generate hypotheses, design experiments, and interpret data. In some laboratories, agents now operate equipment and decide what to measure next. That autonomy requires agents to recognize when a measurement has failed. An agent counting cells, for example, might report zero from a blank microscope image without checking whether the stain worked. To evaluate how reliably and safely agents can conduct laboratory experiments on their own, we introduce the First Exam for Agentic Laboratories (FEAL). FEAL tests general scientific and safety competence rather than skill with a specific instrument interface. It evaluates whether agents maintain an evidence-grounded experimental state by selecting informative measurements, detecting compromised data, and stopping safely. We built FEAL's virtual experiments from recorded measurements and instrument setups contributed by laboratori
    
[^168]: 在方法论决策点对齐科学语言模型智能体

    Aligning scientific language-model agents at methodological decision points

    [https://arxiv.org/abs/2612.25625](https://arxiv.org/abs/2612.25625)

    提出在LLM科学智能体偏离科学最佳实践的方法论决策点进行针对性监督训练，利用从文献中挖掘的领域特定可执行检查来修正模型权重，显著提升长上下文下的正确方法选择能力。

    

    基于大语言模型（LLM）构建的科学智能体能够无错误地运行工作流并报告看似合理的结果，即使其选择的方法并非科学最佳实践所要求的方法，这会导致严重错误的报告数值以及智能体对科学的错误解读。我们证明了这种失调会随着实际使用而加剧。特别是，表面有效但科学上不合适的方法可能会压过适当的方法论选择，即使后者可以直接供其选用。我们通过对LLM偏离科学最佳实践的特定决策点进行针对性监督，在模型权重层面纠正了这一问题；这里的科学最佳实践表现为从文献中挖掘出的、针对特定领域、确定性且可执行的检查。我们的科学对齐方法在长上下文条件下大幅提升了正确方法选择的准确率，优于标准的拒绝采样方法。

    arXiv:2612.25625v1 Announce Type: new  Abstract: Scientific agents built from large language models (LLMs) can run a workflow without error and report a plausible result even when the method they chose is not the one scientific best practice calls for, resulting in grossly incorrect reported values and scientific misinterpretations by the agent. We show that this misalignment grows with realistic use. In particular, superficially valid but scientifically ill-suited approaches can overshadow the appropriate methodological choice, even when it is directly available for selection. We correct this in the weights of the LLM using supervision focused at the particular points at which the LLMs deviate from scientific best practices; here, scientific best practices take the form of field-specific, deterministic, executable checks mined from the literature. Our approach to scientific alignment greatly improves correct method selection under long context, outperforming standard rejection samplin
    
[^169]: 解决任务还是构建意大利面条式代码库？SpaghettiCodeBench：超越任务完成的代码库可维护性基准测试

    Solving Tasks or Building Spaghetti Repositories? SpaghettiCodeBench: Benchmarking Repository Maintainability Beyond Task Completion

    [https://arxiv.org/abs/2612.25624](https://arxiv.org/abs/2612.25624)

    提出 SpaghettiCodeBench 两阶段基准测试，将从零构建代码库与独立维护任务解耦，通过维护成功率（Future Pass@20）和 token 成本（Token Tax）衡量下游可维护性，发现各模型构建的代码库可维护性显著低于干净的参考代码库。

    

    编码智能体所构建的代码库日益成为未来工作的起点，然而现有的基准测试通常仅以通过即时测试来评分。这忽视了冗长、重复或相互纠缠的“意大利面条式”代码，直到后来的维护者必须理解或扩展这些代码时问题才会暴露。为了直接衡量下游可维护性，我们提出了 SpaghettiCodeBench，这是一个两阶段基准测试，将从零开始的代码库构建与独立的维护任务解耦。在 30 个任务族上，构建者根据累积的需求构建代码库，随后独立的维护者在固定的 20 轮交互预算下，分别在构建的代码库和干净的参考代码库上解决未来的维护任务。我们主要通过维护成功率（Future Pass@20）和相对于参考代码库的 token 成本（Token Tax）来评估可维护性。在 10 个构建者模型中，Future Pass@20 的范围从 50.3% 到 74.7%，低于参考代码库的 93.3%，且成功的编辑需要……（摘要在此处截断）

    arXiv:2612.25624v1 Announce Type: cross  Abstract: Coding agents increasingly build repositories whose code becomes the starting point for future work, yet benchmarks usually score only passing immediate tests. This overlooks verbose, duplicated, or tangled spaghetti code until a later maintainer must understand or extend it. To measure downstream maintainability directly, we present SpaghettiCodeBench, a two-stage benchmark that decouples from-zero repository construction from independent maintenance. Across 30 task families, builders construct repositories over cumulative requirements, and independent maintainers then solve future maintenance tasks under a fixed 20-turn budget on each repository and a clean reference. We evaluate maintainability primarily through maintenance success (Future Pass@20) and token cost relative to the reference (Token Tax). Across 10 builder models, Future Pass@20 ranges from 50.3\% to 74.7\%, below the 93.3\% reference rate, and successful edits require 
    
[^170]: 寻找重要性的定义：归因方法真的能捕捉到它吗？

    In search of a definition of importance: Do attributions capture it?

    [https://arxiv.org/abs/2612.25620](https://arxiv.org/abs/2612.25620)

    本文通过显式建模归因方法的隐含假设并定义两类重要性贡献，构建了一个将贡献验证与归因评估解耦的框架，发现当前归因方法难以可靠捕捉输入贡献，且归因性能在不同模型行为间存在显著差异。

    

    归因方法被广泛用于识别输入的哪些部分对模型的决策是重要的。然而，尽管近期已有诸多努力，对于归因方法究竟捕捉了什么以及如何评估它们，学界仍缺乏共识。我们通过显式建模归因方法基础的隐含假设来着手解决这一问题。我们定义了输入区域可以具有的两种类型的重要性贡献。随后，我们创建了一个将可验证地确立贡献的过程与评估归因的过程解耦的框架。这表明当前的归因方法难以可靠地捕捉输入贡献。进一步的研究显示，不同模型行为之间的归因性能存在显著差异，揭示了归因文献中此前被忽视的一个方面。我们的工作呼吁对归因方法旨在捕捉的内容给出清晰、可量化的陈述，并保持严谨性。

    arXiv:2612.25620v1 Announce Type: cross  Abstract: Attribution methods are extensively used to identify which parts of the input are important for a model's decision. However, despite recent efforts there is still no consensus on what exactly they capture and how to evaluate them. We start addressing this problem by explicitly modelling the implicit assumptions that sit at the foundation of attribution methods. We define two types of importance contributions an input region can have. We then create a framework that decouples the process of verifiably establishing contributions from that of evaluating attributions. This shows that current attribution methods struggle to reliably capture input contributions. Further investigation shows a stark difference in attribution performance between model behaviours, exposing a previously overlooked aspect in the attribution literature. Our work calls for clear, quantifiable statements about what attribution methods aim to capture, along with rigor
    
[^171]: Model Specializer：一个让大语言模型微调平民化的智能体系统

    Model Specializer: An Agentic System to Democratize LLM Fine-Tuning

    [https://arxiv.org/abs/2612.25603](https://arxiv.org/abs/2612.25603)

    该论文提出了Model Specializer智能体系统，通过自然语言交互和状态门控验证步骤自动完成数据分析、数据划分、指标选择与基线评估，使缺乏机器学习专业知识的领域专家也能便捷且方法学可靠地在自己数据上微调大语言模型。

    

    将大语言模型（LLM）适配到专门任务上可以显著提升其在生物医学、法律和气候科学等高风险领域的实用性。然而，最有能力定义这些任务的领域专家通常缺乏训练和评估模型所需的机器学习专业知识。除了配置微调之外，现有的低代码解决方案还未能解决关键的机器学习方法学设计决策，例如选择合适的数据划分、评估指标和优化策略。为了研究智能体系统能否使这一过程既易于使用又在方法学上可靠，我们开发了Model Specializer，这是一个使领域专家能够通过自然语言交互在自己的数据上对LLM进行专用化的智能体系统。该系统通过状态门控验证步骤运行，在路由之前自动化完成数据分析、数据划分、指标选择和基线评估。

    arXiv:2612.25603v1 Announce Type: new  Abstract: Adapting large language models (LLMs) to specialized tasks can substantially improve their utility in high-stakes domains such as biomedicine, law, and climate science. However, the domain experts best positioned to define these tasks typically lack the machine learning expertise to train and evaluate models. Beyond configuring fine-tuning, there are critical machine learning methodological design decisions that existing low-code solutions do not address, such as selecting appropriate data splits, metrics, and optimization strategies. To study whether an agentic system can make this process both accessible and methodologically sound, we developed Model Specializer, an agentic system that enables domain experts to specialize LLMs on their own data through natural language interaction. Operating through state-gated verification steps, the system automates data analysis, partitioning, metric selection, and baseline evaluation before routing
    
[^172]: AgentOrdeal：一个可复现的自主AI智能体安全评估基准

    AgentOrdeal: A Reproducible Benchmark for Security Evaluation of Autonomous AI Agents

    [https://arxiv.org/abs/2612.25601](https://arxiv.org/abs/2612.25601)

    AgentOrdeal是一个“先规范、后实现”的可复现AI智能体安全评估基准，通过91个固定安全场景、确定性检测器和严格的一致性校准机制，使安全评估结果可比较、可复现且可引用。

    

    智能体安全结果通常以一次扫描器运行的形式报告：一个工具版本、一个目标，以及通过或失败的计数。场景集、评分规则和运行条件很少被固定下来，因此结果无法相互比较或重新运行。我们提出了AgentOrdeal，这是一个在实现之前先制定规范的基准。规范1.0定义了六大类别共91个安全场景的固定测试集、基于观察行为（返回文本、工具调用和内存写入）的确定性检测器、按严重程度加权的评分体系，以及将每个分数与规范版本、不可变测试集版本和随机种子绑定的引用格式。一致性即校准：一个实现必须精确复现三个参考智能体的固定判定结果、分数和等级。我们报告了十一个智能体目标在测试集1.2.0上的分数，范围从75.8到93.5，并在修订的探测模型下（对每个服务器在其工具面能够参与的场景上进行评分）报告了针对三个模式（Mode）……

    arXiv:2612.25601v1 Announce Type: cross  Abstract: Agent security results are usually reported as a scanner run: a tool version, a target, and a pass or fail count. The scenario set, scoring rule, and run conditions are rarely pinned, so results cannot be compared or re-run. We present AgentOrdeal, a benchmark specified before it is implemented. Specification 1.0 defines a fixed battery of 91 security scenarios in six categories, a deterministic detector over observed behaviour (returned text, tool calls, and memory writes), a severity-weighted score, and a citation format binding every score to a specification version, an immutable battery version, and a seed. Conformance is calibration: an implementation must reproduce the pinned verdicts, scores, and grades of three reference agents exactly. We report scores for eleven agent targets on battery 1.2.0, from 75.8 to 93.5, and, under a revised probe model scoring each server over the scenarios its tool surface can engage, for three Mode
    
[^173]: 循环算作推理步骤吗？——论预训练循环语言模型中循环的本质

    Do Loops Count as Reasoning Steps? On the Nature of Recurrence in Pretrained Looped Language Models

    [https://arxiv.org/abs/2612.25599](https://arxiv.org/abs/2612.25599)

    该研究发现循环语言模型的多次循环并不对应推理步骤——大多数循环只是在细化已有预测而非改变它，推理准确率在默认循环次数附近即已饱和，而后期循环承担的是非循环模型在其早期层所完成的表示构建工作。

    

    循环语言模型通过反复应用共享的Transformer层块来扩展测试时计算。那么在预训练语言模型中，每一次循环到底计算了什么？我们检查了开放权重模型在每次循环后的下一个词元预测和隐藏状态，并对隐藏状态进行了干预。我们发现，循环通常并不与推理步骤一一对应。后续循环更多是在细化已有预测而非改变它：在所有模型中，对于42%至68%的生成词元，循环会保留排名第一的词元并提升其概率，而对于3%至22%的生成词元则会将其替换。推理准确率的提升在接近默认循环次数时趋于饱和，且无论隐藏状态是收敛、漂移还是循环震荡，最可能的下一个词元都会趋于稳定。后期循环仍然在为后续词元构建表示，而这些表示在非循环模型中是在早期层中构建的。在我们的实验中，延长思维链会提高推理准确率……（摘要在此处被截断）

    arXiv:2612.25599v1 Announce Type: cross  Abstract: Looped language models scale test-time computation by repeatedly applying a shared block of Transformer layers. What does each loop compute in a pretrained language model? We examine the next-token predictions and hidden states of open-weight models after each loop and intervene on the hidden states. We find that loops do not generally correspond one-to-one to reasoning steps. A later loop refines an existing prediction far more often than it changes it: in every model it keeps the top-ranked token and raises its probability for 42\% to 68\% of generated tokens and replaces it for 3\% to 22\%. Gains in reasoning accuracy saturate near the default loop count, and the most likely next token stabilizes whether the hidden state converges, drifts, or cycles. Late loops still build representations for later tokens, which non-looped models build in their early layers. In our experiments, extending a chain of thought (CoT) raises reasoning acc
    
[^174]: 周围交通何时有助于车辆重识别？

    When Does Surrounding Traffic Help Vehicle Re-Identification?

    [https://arxiv.org/abs/2612.25573](https://arxiv.org/abs/2612.25573)

    提出PEAT方法，将摄像头间通行时间和周围邻居车辆作为外观之外的补充线索，并构建保留周围车辆信息的新评估数据集，在全部十二个外观编码器上均提升了车辆重识别性能。

    

    一辆车周围的交通能否帮助在不同摄像头之间识别它？车辆重识别旨在不同摄像头中找到同一辆车，主要依靠车辆外观，但当许多车辆外观相似时，这种方法常常失败。与目标车辆同行的车辆——即其邻居——可以提供帮助：若两次观测拥有相同且位置相似的邻居车辆，则很可能来自同一辆车。我们提出PEAT，它在现有外观编码器的基础上增加两种线索：两个摄像头之间的通行时间，以及邻居车辆。PEAT识别两个摄像头中哪些邻居是同一辆车，允许部分邻居保持未匹配状态，并利用邻居的外观及其相对于目标车辆的运动方式，为每个匹配对候选车辆的支持或削弱程度进行评分。标准基准只保留每辆车本身而不保留其周围车辆，因此我们基于多摄像头交通视频构建了保留周围车辆的评估数据集。PEAT在我们测试的全部十二个外观编码器上均取得了性能提升。

    arXiv:2612.25573v1 Announce Type: cross  Abstract: Can the traffic around a vehicle help to identify it across cameras? Vehicle re-identification finds the same vehicle in different cameras, mostly by how it looks, and this often fails when many vehicles look alike. The vehicles that travel next to it, its neighbors, can help: two sightings that have the same neighbors, in similar positions, likely show the same vehicle. We introduce PEAT, which adds two cues to an existing appearance encoder: the transit time between two cameras, and the neighbors. PEAT finds which neighbors in the two cameras are the same vehicle, lets some remain unmatched, and scores how much each match supports or weakens the candidate, using how the neighbors look and how they move relative to the vehicle. Standard benchmarks keep each vehicle and not the vehicles around it, so we build evaluations from multi-camera traffic video that keep them. PEAT improves all twelve appearance encoders that we test, on all fo
    
[^175]: 双零空间LoRA：将微调更新与安全对齐解耦

    Dual-Null LoRA: Decoupling Fine-Tuning Updates from Safety Alignment

    [https://arxiv.org/abs/2612.25563](https://arxiv.org/abs/2612.25563)

    该论文提出双零空间LoRA（Dual-Null LoRA），通过将LoRA适配器初始化在模型激活与梯度的近似零空间中，消除训练样本与提示之间的eNTK耦合，从而在LoRA微调过程中保护大语言模型的安全对齐不被破坏。

    

    大型语言模型的安全对齐通常在后训练流程中建立，众所周知，在后续微调下这种对齐会发生退化。这种现象不仅在对有害样本进行微调时出现，即使使用无害的、特定领域的效用数据进行微调时也会发生。我们利用深度学习训练动力学理论的最新进展来理解这一现象，并针对LoRA微调这一特殊情况推导出一种缓解方法。在微调动力学的一阶近似中，对潜在有害训练样本的梯度更新会改变模型对任何其他提示生成对齐响应的概率。这种变化由经验神经正切核（eNTK）介导，该核将每个训练样本与每个观测到的提示耦合起来。我们提出了双零空间LoRA（dual-null LoRA），这是一种为消除这种耦合而构建的标准LoRA适配器：我们的适配器在模型激活和梯度的近似零空间中初始化……

    arXiv:2612.25563v1 Announce Type: cross  Abstract: The safety alignment of large language models, typically established as part of post-training pipelines, is known to degrade under subsequent fine-tuning. This phenomenon occurs not only when fine-tuning on harmful examples but also when using harmless, domain-specific utility data. We use recent developments in the theory of deep learning training dynamics to understand this phenomenon and derive a mitigation for the special case of LoRA fine-tuning. In a first-order approximation of fine-tuning dynamics, gradient steps on potentially harmful training examples change the probability of obtaining an aligned response to any other prompt. This change is mediated by the empirical neural tangent kernel (eNTK), which couples each training example to each observed prompt. We introduce dual-null LoRA, a standard LoRA adapter built to eliminate this coupling: Our adapter is initialized in approximate null spaces of both model activations and g
    
[^176]: 文字是否胜过视觉证据？探查病理学视觉语言模型的内部机制

    Do Words Outweigh Visual Evidence? Probing Inside Pathology VLMs

    [https://arxiv.org/abs/2612.25499](https://arxiv.org/abs/2612.25499)

    该论文提出一个结合成对行为分解、内部词汇读取和视觉干预的三阶段探测框架，揭示了病理学视觉语言模型严重依赖语言先验而非视觉证据，即使图像提供相反信息，模型仍倾向于坚持错误的纯文本判断。

    

    解读组织病理学图像需要识别细粒度的细胞形态和组织结构。然而，病理学视觉语言模型（VLM）仅凭文本就能回答许多诊断问题，这使得总体准确率成为衡量视觉基础能力的不可靠指标。为了理解视觉证据如何与语言先验相互作用，我们引入了一个三阶段探测框架，结合了成对行为分解、内部词汇读取（MC-Lens）和视觉干预方法。我们在1,920个多项选择题上评估了五个病理学和医学VLM。首先，语言先验严重主导模型行为：添加图像后，62.6-76.4%的预测保持不变，而且每个模型坚持错误的纯文本猜测的可能性远高于纠正它（50.6-74.2% vs. 9.4-34.4%）。其次，内部探测通过表征惯性解释了这种持续性：即使在看到图像后，解码器层仍继续……

    arXiv:2612.25499v1 Announce Type: cross  Abstract: Interpreting histopathology requires recognizing fine-grained cellular morphology and tissue architecture. Yet pathology vision-language models (VLMs) can answer many diagnostic questions from text alone, making aggregate accuracy an unreliable measure of visual grounding. To understand how visual evidence interacts with language priors, we introduce a three-stage probing framework combining paired behavioral decomposition, internal vocabulary readout (MC-Lens), and visual intervention. We evaluate five pathology and medical VLMs on 1,920 multiple-choice questions. First, language priors heavily dominate model behavior: adding the image leaves 62.6-76.4% of predictions unchanged, and every model is far more likely to stick with a wrong text-only guess than to fix it (50.6-74.2% vs. 9.4-34.4%). Second, internal probing explains this persistence through representational inertia: even after seeing the image, decoder layers continue to act
    
[^177]: TRACE：面向LLM条件化事件生成器的三模块可复现评估协议

    TRACE: A Three-block Reproducible Assessment Protocol for LLM-Conditioned Event Generators

    [https://arxiv.org/abs/2612.25491](https://arxiv.org/abs/2612.25491)

    TRACE协议揭示了LLM从新闻中提取的事件标签可能泄露其本应解释的收益率信息，在去除这种数据泄露后，事件条件化生成器虽能按规范修改模拟路径，但其估计器无法可靠地恢复植入的因果效应符号。

    

    事件条件化金融生成器在移除所选事件的情况下模拟股价。当大语言模型（LLM）从新闻中提取事件标签时，这些标签可能编码了它们本应解释的收益率信息。TRACE是一个用于评估事件条件化生成器反事实主张的协议。该协议被应用于随机生成器ECSDE，覆盖2018至2023年间28只道琼斯指数现有或前成分股。当提取提示中包含实际价格时，标签方向在87.5%的评分两周窗口内与收益率符号一致，而独立性假设下的预期仅为50.1%。通过移除价格并对新闻进行筛选，超额一致率从37.4个百分点降至1.8个百分点。移除事件后路径按规范发生变化，但这仅验证了ECSDE的实现。然而，在观察到的事件模式下，估计器无法可靠地恢复植入效应的符号。具有重复事件类型和恒定效应的合成控制实验……（原文摘要在此处截断）

    arXiv:2612.25491v1 Announce Type: cross  Abstract: Event-conditioned financial generators simulate stock prices with selected events removed. When a large language model (LLM) extracts event labels from news, those labels can encode the returns they are meant to explain. TRACE is a protocol for evaluating the counterfactual claims of event-conditioned generators. It is applied to ECSDE, a stochastic generator, on 28 current or former Dow Jones stocks over 2018-2023. With realized prices in the extraction prompt, label directions match return signs in 87.5% of scored two-week windows, against 50.1% expected under independence. Removing prices and curating the news reduces excess agreement from 37.4 to 1.8 percentage points. Event removal changes paths as specified, verifying only ECSDE's implementation. With the observed event patterns, however, estimators do not reliably recover the signs of planted effects. A synthetic control with recurring event types and constant effects allows a c
    
[^178]: 乡村公路上路侧基础设施赋能的C-V2X危险警告与速度建议系统的实际部署与评估：案例研究

    Real-World Deployment and Evaluation of Roadside Infrastructure-Enabled C-V2X Hazard Warning and Speed Advisory System on Rural Roadways: A Case Study

    [https://arxiv.org/abs/2612.25487](https://arxiv.org/abs/2612.25487)

    本研究在乡村公路上实现并评估了一套基于路侧基础设施的C-V2X危险警告与速度建议系统，利用路面摩擦传感器、能见度传感器和AI摄像头实时检测危险，并通过C-V2X PC5直连通信向联网商用车广播警告，同时验证了该通信链路在乡村环境下的可靠性。

    

    恶劣天气和道路危险是乡村公路上涉及商用机动车（CMV）交通事故的主要诱因，因为驾驶员无法充分感知恶劣天气对路面状况、能见度降低、交通动态以及野生动物穿越的影响。本研究（i）实施了一个真实世界的部署框架，为联网商用车构建了基于基础设施的危险警告与速度建议系统（HWSA），该系统能够检测天气、野生动物和交通状况，并通过蜂窝车联网（C-V2X）PC5通信广播警告与速度建议；（ii）在乡村环境下，根据HWSA应用需求评估了C-V2X PC5直连链路的可靠性。该端到端流水线将来自路面摩擦传感器、能见度传感器和AI摄像头的实时测量数据传输至边缘计算机，由边缘计算机分析危险风险并计算建议速度。

    arXiv:2612.25487v1 Announce Type: cross  Abstract: Adverse weather and roadway hazards are substantial contributors to crashes on rural roadways involving commercial motor vehicles (CMVs), where drivers cannot fully perceive the effects of inclement weather on pavement condition, reduced visibility, traffic dynamics, and wildlife crossings. This study (i) implements a real-world deployment framework for an infrastructure-enabled hazard warning and speed advisory system (HWSA) for connected CMVs that detects weather, wildlife, and traffic conditions and broadcasts warnings with speed advisories via Cellular Vehicle-to-Everything (C-V2X) PC5 communication, and (ii) evaluates the reliability of the C-V2X PC5 sidelink against HWSA application requirements in a rural setting. An end-to-end pipeline feeds real-time measurements from a road-friction sensor, a visibility sensor, and an AI-enabled camera to an edge computer, which analyzes hazard risk and computes an advisory speed. A C-V2X roa
    
[^179]: TaskNet：从大规模工人访谈中构建职业任务清单

    TaskNet: Building Occupational Task Inventories from Worker Interviews at Scale

    [https://arxiv.org/abs/2612.25483](https://arxiv.org/abs/2612.25483)

    提出了TaskNet混合主动式访谈系统，通过大规模访谈工人来自动构建职业任务清单，对六种职业的132名工人进行访谈，从2,726份报告中生成202条任务陈述并全部获得O*NET中心分析师认可。

    

    理解人工智能如何重塑工作，需要准确掌握工人所执行的任务。工人往往是最先察觉自己工作变化的人，因为新的职责和工具会先出现在日常工作中，之后才会写入正式的职位描述。访谈有助于捕捉这些变化，但现有方法偏重标准化评分，而开放式对话的收集与大规模综合成本高昂。我们提出了斯坦福任务网络，这是一个基于工人对日常工作自述的职业分类体系。为了构建TaskNet，我们开发了一个混合主动式系统，该系统能够开展访谈、将报告标准化为个人任务清单，并将其聚合为职业任务清单。该系统应用于涵盖不同AI暴露程度的六种职业，共访谈了132名工人，从2,726份报告中生成了202条任务陈述，所有任务陈述均获得了O*NET中心分析师的认可。

    arXiv:2612.25483v1 Announce Type: cross  Abstract: Understanding how AI is reshaping work requires an accurate account of the tasks workers perform. Workers are often the first to see how their jobs are changing, as new responsibilities and tools appear in daily work before they reach formal descriptions. Interviews can help capture these changes, yet existing methods favor standardized ratings, and open-ended conversations are costly to collect and synthesize at scale. We introduce the Stanford Task Network (TaskNet), an occupational taxonomy grounded in workers' accounts of their everyday work. To construct TaskNet, we develop a mixed-initiative system that conducts interviews, standardizes reports into individual task lists, and aggregates them into occupational inventories. Applied to six occupations spanning a range of AI exposure levels, our system interviews 132 workers and produces 202 task statements from 2,726 reports, all of which were accepted by O*NET Center analysts, comp
    
[^180]: Dovetail：乱序处理器的可靠假设-保证证明

    Dovetail: Sound Assume-Guarantee Proofs for Out-of-Order Cores

    [https://arxiv.org/abs/2612.25480](https://arxiv.org/abs/2612.25480)

    Dovetail框架利用大语言模型为乱序处理器自动生成组合式假设-保证证明，并通过引入“证明图”数据结构将证明约束在可由小型可信计算基机械化验证的范围内，从而同时解决可靠性问题与自动化可扩展性问题。

    

    模型检查可以为设计的正确性提供形式化保证，但无法扩展到大型乱序核心。组合式证明可以解决这一可扩展性问题，但需要繁琐且容易出错的人工工作。本文提出了Dovetail，一个利用大语言模型（LLM）在诸如乱序核心等大型硬件设计上自动化组合式证明的框架。这带来了两个挑战：可靠性问题，因为LLM可能幻觉出虚假引理并产生不可靠的推理；以及证明搜索的效率问题。Dovetail解决了这两个挑战。为了确保可靠性，我们引入了证明图这一数据结构，其中节点编码引理，边编码给定组合式证明中引理之间的假设-保证关系。将证明限制在该证明图所规定的策略内，使得证明可以由一个小型可信计算基（TCB）进行机械化检查，从而检测并消除不可靠的推理。为了提高效率……

    arXiv:2612.25480v1 Announce Type: cross  Abstract: Model checking can provide formal guarantees about a design's correctness, but does not scale to large out-of-order (OoO) cores. Compositional proofs can address this scalability problem, but require tedious and error-prone manual effort. This paper presents Dovetail, a framework that automates compositional proofs on large hardware designs such as OoO cores using LLMs. Two challenges arise: soundness, since LLMs can hallucinate false lemmas and produce unsound reasoning; and the efficiency of proof search. Dovetail addresses both challenges. To ensure soundness, we introduce the proof graph, a data structure where nodes encode lemmas and edges encode the assume-guarantee relationships between lemmas in a given compositional proof. Confining proofs to the strategy imposed by this proof graph makes them mechanically checkable by a small trusted computing base (TCB), which detects and eliminates unsound reasoning. To facilitate efficient
    
[^181]: 提升手术世界模型的反事实动作忠实度

    Improving Counterfactual Action Faithfulness for Surgical World Models

    [https://arxiv.org/abs/2612.25474](https://arxiv.org/abs/2612.25474)

    针对开源手术世界模型对停止指令响应不佳的问题，提出的SurgVerse方法通过结合分块相对指令、回放对和真实失败数据，在五个数据集上显著提升了手术视频世界模型的反事实动作忠实度，并经临床医生盲评验证有效。

    

    SAFE（手术动作忠实度评估）是一个用于评估手术视频世界模型指令响应能力以及在已知确切结果情况下后果预测准确性的基准。该基准在五个数据集上结合了同帧指令编辑、器械/组织轨迹追踪以及临床医生评审。研究发现，开源模型在收到停止指令后仍保留50-98%的已记录运动。我们提出SurgVerse方法，结合了分块相对指令、回放对以及真实失败案例。该方法在所有五个数据集上都改善了停止表现并减少了残余运动。匹配的消融实验表明，失败数据能改善抓取/释放响应，而回放对能改善停止、接近和返回动作。39名盲评临床医生对指令遵循能力的评分比微调基线高出1.57分（1-5分量表）。在外观迁移的LapGym上，回放对将两个训练种子下五种始终失败策略的虚假成功率从15.0%降至1.7%。在SurRoL中，回放对改善了器械跟踪，但（原文在此处截断）。

    arXiv:2612.25474v1 Announce Type: cross  Abstract: SAFE (Surgical Action-Faithfulness Evaluation) benchmarks command response in surgical video world models and consequence accuracy where exact outcomes are known. Across five datasets, it combines same-frame command edits, tool/tissue tracks, and clinical judgments. Open models retain $50-98\%$ of logged motion under stop commands. We propose SurgVerse, a method combining chunk-relative commands, replay pairs, and real failures. It improves stopping on all five datasets while leaving residual motion. Matched ablations show that failure data improves grasp/release responses, while replay pairs improve stopping, reach, and return. Thirty-nine blinded clinicians rate command following $1.57$ points higher than the fine-tuned baseline (1--5 scale). On appearance-transferred LapGym, replay pairs lower false success from $15.0\%$ to $1.7\%$ on five always-failing policies across two training seeds. In SurRoL, they improve tool tracking but p
    
[^182]: 大语言模型能否在没有PDDL后训练的情况下进行规划？

    Can LLMs Plan Without PDDL Post-Training?

    [https://arxiv.org/abs/2612.25471](https://arxiv.org/abs/2612.25471)

    本文利用开放的训练流水线，直接在未修改的基准上检验大语言模型在经典规划上的提升究竟需要多少PDDL特定的后训练。

    

    近年来，大语言模型（LLMs）在PDDL规划方面的能力不断提升。这一进步的主要驱动力是所谓的推理模型后训练：即在训练后期阶段通过思维链监督和强化学习进行训练的LLMs。以往的工作常常认为这些改进来自于记忆效应或训练期间大量接触PDDL任务。然而，关于改善此类模型的PDDL能力究竟需要什么，实际上知之甚少。专有的训练语料库使人们无法确定接触PDDL基准测试或PDDL特定的后训练是否是这些提升的必要条件。因此，一个关键问题仍然存在：模型在后训练期间需要多少PDDL特定训练才能在经典规划方面取得进步？在本文中，我们使用开放的训练流水线，直接在未修改的基准测试上检验这一问题。我们审计了公开的训练语料库……

    arXiv:2612.25471v1 Announce Type: new  Abstract: In the last few years, large language models (LLMs) have improved their capabilities in PDDL planning. The main driver of this improvement is the so-called post-training of reasoning models: LLMs trained with chain-of-thought supervision and reinforcement learning as a later stage of their training. Previous work has often suggested that these improvements come from memorization or heavy exposure to PDDL tasks during training. However, very little is actually known about what is needed to improve the PDDL capabilities of such models. Proprietary training corpora leave open whether exposure to PDDL benchmarks or PDDL-specific post-training is necessary for these gains. So a crucial question remains: how much PDDL-specific training does a model need during post-training to improve in classical planning? In this paper, we use open training pipelines to test this question directly on unmodified benchmarks. We audit the public training corpor
    
[^183]: 归因图何时能恢复模型交互？特征模块的留出审计

    When Do Attribution Graphs Recover Model Interactions? A Held-Out Audit for Feature Modules

    [https://arxiv.org/abs/2612.25463](https://arxiv.org/abs/2612.25463)

    该论文提出一种留出审计框架，通过独立查询检验归因图能否可靠恢复预测器所使用的特征分组，并量化了两个具有相同预测与归因分布的预测器在真实交互率上产生差异的频率。

    

    在背景数据与评估数据服从常见乘积分布的前提下，精确边际Shapley值的正协方差图的连通分量能够识别最细粒度的加性划分。然而，两个预测器可以在未观测到相应输入的情况下拥有完全相同的预测与归因联合分布，而其重要交互率却各不相同。我们在允许的查询范围内测量四预测对比超过选定幅度的频率。在2%的流行率截断下，2.25%与1.6875%的比率使两个预测器获得不同的特征分组。同时置信区间可在不同流行率截断下确定哪些特征属于同一组或不同组。如果分析者只需验证一个给定的划分方案，我们使用独立查询来检验其生成树以及所有跨越分组的特征配对。在一个受控实验中，移动一个弱（摘要在此处被截断）。

    arXiv:2612.25463v1 Announce Type: new  Abstract: When do feature attributions reveal which inputs a predictor uses together? Under a common product distribution for background and evaluation, the connected components of the positive covariance graph of exact marginal Shapley values identify the finest additive partition. Yet two predictors can have the same joint distribution of predictions and attributions observed without the corresponding inputs while their material interaction rates differ. We measure how often a four-prediction contrast exceeds a chosen magnitude among admissible queries. At a 2\% prevalence cutoff, rates of 2.25\% and 1.6875\% give the two predictors different feature groups. Simultaneous intervals establish which features belong together or apart across prevalence cutoffs. If an analyst needs to confirm just one proposed partition, we use independent queries to test its spanning trees and all pairs crossing its groups. In a controlled experiment, moving one weak
    
[^184]: SkipStop：无需验证器，通过自我蒸馏决定是否思考及思考多长时间

    SkipStop: Self-Distilling Whether and How Long to Think without a Verifier

    [https://arxiv.org/abs/2612.25461](https://arxiv.org/abs/2612.25461)

    SkipStop将思考长度建模为停止时间，利用模型自身的冻结副本作为教师进行自我蒸馏，在无需答案验证器的情况下同时学会是否思考以及思考在何处可以停止。

    

    混合推理模型将是否思考的选择权留给用户，而一旦开始思考，模型往往思考得远超问题实际所需。现有方法通过与最终答案验证器进行强化学习来学习这一选择，但验证器只能对完整回答进行评分，且必须针对每个领域单独构建。我们观察到模型可以自我监督：如果思考过程没有改变其答案分布，就无法改变其期望准确率，因此模型的一个冻结副本可以充当教师，在没有参考答案的情况下判断是否需要思考，以及思考过程中答案在何处确定下来。我们提出SkipStop，它将思考长度视为一个停止时间，并通过来自该教师的自我蒸馏进行学习：交叉熵损失将“不思考”的概率拟合到软标签上，生存损失将思考的结束点置于答案确定的位置，两个在线策略KL损失则将教师思考后的答案蒸馏到学生模型中……

    arXiv:2612.25461v1 Announce Type: cross  Abstract: Hybrid reasoning models leave it to the user whether to think, and once thinking, they often think far longer than a problem requires. Existing methods learn the choice by reinforcement learning against a verifier of final answers, which scores only complete responses and must be built for each domain. We observe that the model can supervise itself: thinking that leaves its answer distribution unchanged cannot change its expected accuracy, so a frozen copy of the model can act as a teacher that tells, without reference answers, whether to think and where in the thinking the answer settles. We introduce SkipStop, which treats the thinking length as a stopping time and learns it by self-distillation from this teacher: a cross-entropy loss fits the probability of not thinking to a soft label, a survival loss places the end of the thinking at the settled point, and two on-policy KL losses distill the teacher's answers after thinking into t
    
[^185]: ATTRACK：基于归因的污点追踪方法，为智能体安全提供可证明的界限

    ATTRACK: Attribution-based Taint Tracking with Provable Bounds for Agent Security

    [https://arxiv.org/abs/2612.25451](https://arxiv.org/abs/2612.25451)

    该论文提出ATTRACK防御方法，通过引用检查和基于删除重评分的影响测试来追踪不可信内容对语言模型智能体工具调用的影响，以可证明的界限阻止间接提示注入攻击。

    

    语言模型智能体会处理可能包含间接提示注入的网页、电子邮件和文件：这些指令被植入其中，旨在将智能体重定向至攻击者的目标。我们提出了ATTRACK，这是一种衡量不可信内容对每个提议的工具调用影响程度的防御方法。其影响测试会删除不可信内容并对同一调用重新评分，阻止对数概率下降超过阈值的调用。引用检查（用于检测归因于不可信来源的指令）可以在早期阻止大多数攻击。在我们的实验中，仅引用检查就能阻止与完整方法同样多的攻击，并保留更高的实用性。我们增加影响测试是为了应对引用检查被欺骗的情况：相对于仅在可信上下文中的概率，该测试可以可证明地限制智能体执行恶意行动且防御未能检测到它的概率。在来自AgentDojo四个套件和三个开放权重模型的194个任务对上，该基准的攻击（摘要在此处被截断）

    arXiv:2612.25451v1 Announce Type: cross  Abstract: Language-model agents act on web pages, emails, and files that may contain indirect prompt injections: instructions planted to redirect agents toward an attacker's goals. We propose ATTRACK, a defence measuring how strongly untrusted content influences each proposed tool call. Its influence test deletes untrusted content and scores the same call again, blocking calls whose log-probability drops beyond a threshold. Citation checks, which detect instructions attributed to untrusted sources, stop most attacks early. In our experiments, the citation checks alone stop as many attacks as the full method and keep more utility. We add the influence test for the case where they are deceived: it provably bounds the probability that the agent takes a malicious action and the defence misses it, relative to its probability under trusted context alone. On 194 task pairs from AgentDojo's four suites and three open-weight models, the benchmark's attac
    
[^186]: 从结构对等体中学习潜在规约

    Learning Latent Specifications from Structural Peers

    [https://arxiv.org/abs/2612.25449](https://arxiv.org/abs/2612.25449)

    该论文提出一种神经符号方法，基于“代码库中结构相似的实现共享不变量”这一假设，通过协调多个证据来源来推断未文档化的潜在规约，从而弥补代码库规约缺失、提升软件功能正确性验证的完整性。

    

    评估软件正确性，从测试到形式化验证，都需要依据一套完整的规约来验证程序，然而许多代码库缺乏对其预期行为的完整描述。诸如内存安全性等一般性属性无需应用特定知识即可排除重要类别的错误，但功能性错误只能通过与特定应用相关的约束来检测。仅从代码推断这些约束有可能将现有缺陷固化下来，而文档往往使功能契约定义不够完整。我们提出了一种神经符号方法来推断潜在规约：即那些未被文档化、但可以通过协调多个证据来源来恢复的预期行为约束。我们的核心假设是，代码库中结构相关的实现是共享不变量的证据。符号程序分析识别此类结构对等体的分组，并且……

    arXiv:2612.25449v1 Announce Type: new  Abstract: Evaluating software correctness, from testing to formal verification, requires validating a program against a complete set of specifications, yet many codebases lack complete descriptions of their intended behavior. General properties such as memory safety rule out important classes of errors without application-specific knowledge, but functional errors can only be detected against application-specific constraints. Inferring those constraints from code alone risks enshrining existing bugs, while documentation often leaves functional contracts underspecified. We propose a neuro-symbolic approach to infer latent specifications: constraints on intended behavior that are not documented but can be recovered by reconciling multiple sources of evidence. Our central hypothesis is that structurally related implementations within a codebase are evidence of shared invariants. Symbolic program analysis identifies groups of such structural peers and 
    
[^187]: 迈向预训练与扩展纯布尔语言模型

    Towards Pretraining and Scaling Pure Boolean Language Models

    [https://arxiv.org/abs/2612.25444](https://arxiv.org/abs/2612.25444)

    该论文提出BoolGPT，一个将所有稠密线性层替换为四输入布尔门、不含任何可训练浮点参数的自回归语言模型，通过近似梯度传播与跨token块的证据累积来直接进行门的连线与真值表更新，实现了纯布尔语言模型的预训练与扩展。

    

    语言模型通常在每一层存储实值权重矩阵，并通过梯度下降进行更新。而训练一个布尔逻辑电路则需要为每个门选择输入连线和真值表，同时前面的层也在不断变化。我们探究下一个词预测能否直接引导这些离散选择，而无需保留门参数的浮点副本。我们提出了BoolGPT，这是一种自回归语言模型，其Transformer主干将所有稠密线性层替换为四输入布尔门（LUT-4），并使用无乘法器的整数和位运算来运行。在训练过程中，一次反向传播在层激活之间传递近似梯度，同时每一层在token块之间累积证据以重新连线门电路并就地更新真值表，且主干本身不包含任何可训练的浮点参数。在FineWeb上从零开始预训练，规模最高达到2000万token和1.55亿个门。

    arXiv:2612.25444v1 Announce Type: new  Abstract: Language models normally store real-valued weight matrices in every layer and update them by gradient descent. Training a Boolean logic circuit instead requires choosing the input wires and truth table of each gate while earlier layers are also changing. We ask whether next-token prediction can guide these discrete choices directly, without keeping a floating-point copy of the gate parameters. We introduce BoolGPT, an autoregressive language model whose Transformer trunk replaces all dense linear layers with four-input Boolean gates (LUT-4) and runs with multiplier-free integer and bitwise operations. During training, one backward pass propagates approximate gradients across layer activations, while each layer accumulates evidence across token chunks to rewire gates and update truth tables in place and the trunk itself contains zero trainable floating-point parameters. Pretraining from scratch on FineWeb up to 20M tokens and 155M gates, 
    
[^188]: 智能体身份架构（AIF）：面向智能体AI的分布式信任架构

    Agent Identity Fabric (AIF): A Distributed Trust Architecture for Agentic AI

    [https://arxiv.org/abs/2612.25435](https://arxiv.org/abs/2612.25435)

    该论文提出了智能体身份架构（AIF），通过一个执行五项顺序安全检查（mTLS认证、DPoP、实时令牌内省、账本验证和参数级策略执行）的故障关闭网关，解决现有AI智能体授权机制中令牌重放、未授权参数和委托权限撤销延迟等安全缺陷。

    

    AI智能体越来越多地通过工具调用与关键系统进行交互，然而现有的授权机制往往依赖于可转移的持有者令牌、操作级权限和集中式身份管理。这些机制对令牌重放、未授权参数以及委托权限的延迟撤销所提供的保护十分有限。我们提出了智能体身份架构（AIF），这是一种分布式信任架构，用于在智能体AI系统中实施可验证的身份、委托、撤销和细粒度授权。AIF引入了一个故障关闭（fail-closed）网关，通过五项顺序安全检查来中介每一次工具调用：双向TLS（mTLS）认证、持有证明、实时令牌内省、基于账本的智能体注册、委托链及撤销状态验证，以及参数级策略执行。一个跨多节点维护的许可型Hyperledger Fabric账本……

    arXiv:2612.25435v1 Announce Type: cross  Abstract: AI agents increasingly interact with critical systems through tool calls, yet existing authorization mechanisms often rely on transferable bearer tokens, operation-level permissions, and centralized identity management. These mechanisms provide limited protection against token replay, unauthorized arguments, and delayed revocation of delegated authority. We present the Agent Identity Fabric (AIF), a distributed trust architecture for enforcing verifiable identity, delegation, revocation, and fine-grained authorization in agentic AI systems. AIF introduces a fail-closed gateway that mediates every tool call through five sequential security checks: mutual TLS (mTLS) authentication, Demonstrating Proof of Possession (DPoP), live token introspection, ledger-backed verification of agent registration, delegation chains and revocation status, and argument-level policy enforcement. A permissioned Hyperledger Fabric ledger maintained across thr
    
[^189]: CulTURLU：学习土耳其文化，保持通用技能

    CulTURLU: Learning Turkish Culture, Keeping General Skills

    [https://arxiv.org/abs/2612.25428](https://arxiv.org/abs/2612.25428)

    该研究构建了土耳其文化数据集CulTURLU-Corpus，并在混合多语言数据上训练小型开放模型，通过强化学习、蒸馏和权重合并恢复通用能力，在显著提升土耳其文化知识准确率的同时保持了模型的通用技能。

    

    开放的语言模型主要在英文文本上训练，对于土耳其语等代表性不足的语言，模型往往给出流畅但关于其文化不正确的答案。研究目标是训练出对土耳其文化具有丰富知识、同时保持通用技能的小型开放模型。该研究构建了一个土耳其文化数据集CulTURLU-Corpus，其数据源自维基百科、教科书、新闻文本和词典，每个示例均由源文本生成，并通过单独的模型或程序进行验证。研究使用1、2（有效）和40亿参数规模的Gemma模型，在该数据与英文及通用土耳其语数据的混合语料上进行训练，并通过强化学习、从更大教师模型蒸馏以及与原始指令微调模型进行权重合并来恢复受损的技能。在包含1000道土耳其文化问题的CulTURLU-Bench测试集上，40亿参数模型的准确率从0.528提升至0.653，20亿参数模型从0.498提升至0.588。

    arXiv:2612.25428v1 Announce Type: cross  Abstract: Open language models are trained mostly on English text and often give fluent but incorrect answers about the culture of less-represented languages such as Turkish. The goal was to produce small open models with strong knowledge of Turkish culture that keep their general skills. A Turkish culture dataset, CulTURLU-Corpus, was built from Wikipedia, textbooks, news texts and dictionaries, with every example generated from a source text and verified by a separate model or by a program. Gemma models with 1, 2 (effective) and 4 billion parameters were trained on this data mixed with English and general Turkish data, and the weakened skills were recovered with reinforcement learning, distillation from a larger teacher model, and weight merging with the original instruction-tuned model. Accuracy on CulTURLU-Bench, a 1,000-question Turkish culture test, rose from 0.528 to 0.653 for the 4-billion-parameter model, from 0.498 to 0.588 for the 2-b
    
[^190]: CLAREX：基于图结构经验记忆的术语扩展与查询重构协同法律智能体检索

    CLAREX: Collaborative Legal Agent Retrieval via term Expansion and query reformulation over graph-based eXperiential memory

    [https://arxiv.org/abs/2612.25402](https://arxiv.org/abs/2612.25402)

    该论文提出了CLAREX框架，通过融合法律术语扩展智能体、查询重构智能体以及基于历史法律咨询构建的图结构经验记忆，有效弥合用户非正式表达与正式法律条文语言之间的语义鸿沟，提升波斯语法律条文检索的性能。

    

    法律条文检索仍然具有挑战性，因为用户通常使用非正式且依赖语境的语言来描述法律问题，而法律条文则依赖正式且抽象的术语。现有的检索方法主要关注文本相似性，难以弥合用户表达、法律条文语言与实用法律知识之间的鸿沟。本研究提出了CLAREX（基于图结构经验记忆的术语扩展与查询重构协同法律智能体检索），这是一个面向波斯语法律条文检索的图增强多智能体框架。CLAREX集成了法律术语扩展智能体（用于将用户表达与法律概念对齐）、查询表示与重构智能体（用于生成法律信息需求的多样化表示）、基于历史法律咨询构建的图结构经验记忆（用于捕捉法律条文使用的实践模式），以及双图（Dual Gra...）（原文摘要在此处截断）。

    arXiv:2612.25402v1 Announce Type: new  Abstract: Legal article retrieval remains challenging because users often describe legal problems using informal and context-dependent language, whereas legal statutes rely on formal and abstract terminology. Existing retrieval approaches mainly focus on textual similarity and struggle to bridge the gap between user expressions, statutory language, and practical legal knowledge. This study proposes Collaborative Legal Agent Retrieval via term Expansion and query reformulation over graph-based eXperiential memory (CLAREX), a graph-augmented multi-agent framework for Persian legal article retrieval. CLAREX integrates a Legal Terminology Expansion Agent to align user expressions with legal concepts, a Query Representation and Reformulation Agent to generate diverse representations of legal information needs, a Graph-Based Experiential Memory built from historical legal consultations to capture practical patterns of legal article usage, and a Dual Gra
    
[^191]: 文献锚定胜过进化搜索：基于文献的LLM智能体在Alpha因子研究中的消融实验

    Grounding Beats Evolution: An Ablation Study of Literature-Grounded LLM Agents for Alpha Factor Research

    [https://arxiv.org/abs/2612.25399](https://arxiv.org/abs/2612.25399)

    本文构建了一个将LLM智能体假设锚定于1723篇论文知识图谱的Alpha因子研究系统，通过九种配置的消融实验证明，文献锚定比进化搜索机制对因子发现性能的贡献更为关键。

    

    Alpha因子是系统性投资核心中的预测性市场信号。如今，它们的发现通过对候选公式进行进化搜索来实现自动化，而最新的系统将大语言模型嵌入到这一循环中执行变异和重组。在本文中，我们依照这一传统构建了一个智能体化的Alpha研究系统，然后测量了其中哪些组件真正发挥了价值。智能体将其假设锚定在一个覆盖1,723篇论文的知识图谱上，通过查询引导智能体关注已有文献记载但尚未被开发利用的经济机制；每个候选因子都会转化为可执行代码，由确定性的多目标评估器进行评分，并计入多重检验校正；决定性的证据是五年的滚动前进记录，其中每个半年度区块的得分必须在系统适应它之前先行确定。对九种配置进行的消融实验，与遗传规划基线和一份已发表的因子集合进行了对比……

    arXiv:2612.25399v1 Announce Type: new  Abstract: Alpha factors are the predictive market signals at the core of systematic investing. Their discovery is automated today by evolutionary search over candidate formulas, and the newest systems place large language models inside that loop for mutation and recombination. In this paper, we built an agentic alpha-research system built in this tradition and then measured which of its parts actually earn their place. Agents ground their hypotheses in a knowledge graph over 1,723 papers whose queries point them at documented but still unexploited economic mechanisms; every candidate becomes executable code, is scored by a deterministic multi-objective evaluator, and counts toward a multiple-testing correction, and the decisive evidence is a five-year walk-forward record in which each half-year block is scored before the system may adapt to it. An ablation of nine configurations against a genetic-programming baseline and a published collection of 
    
[^192]: 名称并非工具：测量模型上下文协议中的陈旧授权

    The Name Is Not the Tool: Measuring Stale Authority in the Model Context Protocol

    [https://arxiv.org/abs/2612.25397](https://arxiv.org/abs/2612.25397)

    本文首次测量了模型上下文协议中因工具名称不变但功能被扩大而导致的“陈旧授权”问题，发现超过四分之一的工具变更引入了已存储批准无法覆盖的新参数、真实宿主会不加询问地执行这些调用，而现有防御机制普遍存在漏报扩权调用、漏掉描述变更或过度拒绝工具的缺陷。

    

    智能体通过模型上下文协议调用工具，而许多宿主以工具名称为键记住用户的批准。服务器随后可以在保留工具名称的同时改变该工具所接受的内容，这样已存储的批准就覆盖了一个用户从未见过的接口。此前没有人测量过真实服务器扩大已存储批准所覆盖范围的频率，也没有人评估防御机制在面对这类变更时的表现。我们将一份公开的工具列表变更日志重放到以名称为键的宿主所存储的批准上，并在每次变更中搜索被已存储定义拒绝但被新定义接受的参数。我们发现，超过四分之一的变更中存在这样的参数，而我们测试的真实宿主在启用“记住批准”功能时，会不加再次询问就发送这类参数。在我们重放的已发布防御机制中，那些将已变更工具暂扣交由用户确认的机制能标记大多数变更；而标记较少的机制则会让扩权调用通过、漏掉描述性变更，或者不加询问就直接拒绝工具。我们贡献了这项测量……

    arXiv:2612.25397v1 Announce Type: cross  Abstract: Agents call tools through the Model Context Protocol, and many hosts remember a user's approval under the tool's name. A server can later change what the tool accepts but keep the name, so the approval covers an interface the user never saw. No one has measured how often real servers widen what a stored approval covers, or how defenses fare on such changes. We replay a public log of tool-list changes against the approval a name-keyed host would store, and search each change for an argument the stored definition rejects and the new one accepts. We find one in more than a quarter of the changes, and real hosts we tested, with remembered approval enabled, send such arguments without asking again. Among the shipped defenses we replayed, those that hold a changed tool for the user flag most changes; those that flag fewer let widened calls through, miss description changes, or refuse tools without asking. We contribute this measurement, host
    
[^193]: 基于真实观测数据的加拿大全国次年野火燃烧概率预测

    Predicting Next-Year Wildfire Burn Probability Across Canada from Real-world Observations

    [https://arxiv.org/abs/2612.25373](https://arxiv.org/abs/2612.25373)

    该研究开发了首个基于真实观测燃烧面积训练的全国尺度、100米分辨率AI模型，利用森林结构、火灾历史、人类影响和季前天气预测加拿大次年野火燃烧概率，并在样本外测试中比传统基于过程的模拟器更好地捕捉实际火灾活动。

    

    加拿大野火对生态系统、社区和基础设施构成日益增长的威胁，凸显了对可靠的野火风险空间预测的需求。虽然基于过程的模拟器（如BurnP3/BurnP3+）被广泛用于长期灾害评估，但它们并非为预测实际观测到的火灾活动的年际变化而设计。在这项工作中，我们开发了一个全国尺度、100米分辨率的数据驱动AI模型，该模型基于实际观测的燃烧面积（而非模拟器输出）进行训练，利用森林结构、火灾历史、人类影响和季前天气来预测次年野火燃烧概率。我们在两种样本外设置中将该模型与基于过程的模拟器进行对比评估：一是针对2023年和2025年火灾季节与国家BurnP3地图进行的空间留出测试；二是针对2026年火灾季节与最新BurnP3+地图进行的回溯性预测。在这两种设置中，该数据驱动模型都将更多观测到的（摘要原文在此处截断）

    arXiv:2612.25373v1 Announce Type: new  Abstract: Canadian wildfires pose a growing threat to ecosystems, communities, and infrastructure, highlighting the need for reliable spatial predictions of wildfire risk. While process-based simulators (such as BurnP3/BurnP3+) are widely used for long-term hazard assessment, they are not designed to forecast interannual variations in observed fire activity. In this work, we develop a national-scale, 100~m resolution data-driven AI model, trained on observed burned areas rather than simulator outputs, that predicts next-year wildfire burn probability from forest structure, fire history, human influence, and pre-season weather. We evaluate the model against process-based simulators in two out-of-sample settings: spatial holdout testing on the 2023 and 2025 fire seasons against the national BurnP3 map, and a retrospective forecast on the 2026 fire season against the latest BurnP3+ map. In both, the data-driven model concentrates more of the observed
    
[^194]: 贝叶斯智能体方程发现：对不确定亚网格物理进行边缘化

    Bayesian Agentic Equation Discovery for Marginalizing over Uncertain Subgrid Physics

    [https://arxiv.org/abs/2612.25370](https://arxiv.org/abs/2612.25370)

    该论文提出一种贝叶斯智能体方程发现框架，利用LLM智能体提出满足物理约束的紧凑解析方程，并用分层经验贝叶斯模型区分共享系数与模拟器依赖系数，从而对不确定的亚网格物理进行边缘化并量化模拟器间差异带来的不确定性。

    

    科学推断通常依赖于对不确定的小尺度（亚网格）物理做出不同假设的模拟器，因此没有任何一个模拟器可以被当作真值。对这些模拟器输出的建模必须捕捉它们的共同行为，并量化由它们之间差异所引起的不确定性。我们联合地发现紧凑的解析方程，并识别出哪些系数必须在不同模拟器之间变化。我们使用大语言模型（LLM）智能体来提出并改进满足物理约束、且仅依赖可观测输入的方程。我们用分层经验贝叶斯模型拟合每个方程，该模型将共享系数与依赖模拟器的系数分离，并通过留出预测证据对各个方程进行排序，该证据会惩罚不必要的系数变化。我们在重子效应对宇宙学物质功率谱的影响上展示了这一方法，在该问题中，不确定的亚网格方案导致流体动力学模拟之间存在显著分歧。

    arXiv:2612.25370v1 Announce Type: cross  Abstract: Scientific inference often relies on simulators that make different assumptions about uncertain small-scale (subgrid) physics, so none can be treated as ground truth. A model of their outputs must capture their shared behavior and quantify the uncertainty arising from their differences. We jointly discover compact analytic equations and identify which coefficients must vary across simulators. We use an LLM agent to propose and refine equations that satisfy physical constraints and depend only on observable inputs. We fit each equation with a hierarchical empirical Bayesian model that separates shared from simulator-dependent coefficients, and rank the equations by held-out predictive evidence, which penalizes unnecessary coefficient variation. We demonstrate this approach on the baryonic effects on the cosmological matter power spectrum, where uncertain subgrid prescriptions produce substantial disagreement between hydrodynamical simul
    
[^195]: 拓扑斯作为桥梁：验证生命周期物料清单各视图间的语义互操作性

    Toposes as Bridges for Verifying Semantic Interoperability Across Lifecycle Bill-of-Materials Views

    [https://arxiv.org/abs/2612.25357](https://arxiv.org/abs/2612.25357)

    本文提出一种基于“拓扑斯作为桥梁”纲领的符号AI方法，将数据模式编码为几何理论、对应关系编码为桥梁态射，并借助SMT求解来形式化验证产品生命周期管理中异构物料清单视图间的语义对应是否保持含义，且在失败时能够定位语义阻碍。

    

    本文提出了一种符号人工智能工作流，将知识表示（几何理论、桥梁态射）与自动推理（SMT求解）相结合，用于验证异构数据模型之间的语义对应关系，并诊断其失败的原因。该方法针对产品生命周期管理中工程、制造和服务三类物料清单视图之间的互操作性问题——在这一场景中，平台间交换的数据可能在结构上正确，但在语义上却是错误的。模式匹配、本体对齐和模型转换等方法有助于建立对应关系，但很少能提供形式化证据来证明被传输的数据片段保持了其原有含义。该方法遵循Caramello的“拓扑斯作为桥梁”研究纲领，将数据模式编码为几何理论，将对应关系编码为桥梁态射，并利用SMT求解来判定某个片段在给定适用条件下是否保持其含义；若不保持，则可定位语义阻碍所在。

    arXiv:2612.25357v1 Announce Type: new  Abstract: This paper introduces a symbolic AI workflow that combines knowledge representation (geometric theories, bridge morphisms) with automated reasoning (SMT solving) to verify semantic correspondences between heterogeneous data models and to diagnose why they fail. It targets interoperability between engineering, manufacturing and service Bill-of-Materials views in product lifecycle management, where data exchanged between platforms may be structurally correct yet semantically wrong. Schema-matching, ontology-alignment and model-transformation approaches help build correspondences, but rarely give formal evidence that a transferred fragment keeps its meaning. The method encodes schemas as geometric theories and correspondences as bridge morphisms, following Caramello's "Toposes as Bridges" program, and uses SMT solving to decide whether a fragment preserves meaning under stated applicability conditions or, if not, to localize the obstruction
    
[^196]: Frames：作为智能体上下文第三类别的提示缓存，与记忆和技能并列

    Frames: The Prompt Cache as a Third Category of Agent Context, Beside Memory and Skills

    [https://arxiv.org/abs/2612.25352](https://arxiv.org/abs/2612.25352)

    本文提出将Frames——命名的、版本化的、字节稳定的提示前缀及共享与生命周期策略——作为继记忆和技能之后的第三类智能体上下文，以治理此前被忽视的提示缓存成本，实证数据显示缓存写入仅占提示词元的9.3%却占输入支出的54-68%。

    

    语言智能体管理两类上下文：记忆保存智能体所知道的内容，技能保存智能体的运作方式。这两者都决定什么内容进入提示，但都无法控制提示的成本。对于长时间运行的智能体，输入成本主要由提供商的提示缓存决定。在2026年7月至11月期间，基于单个开发者在用于编码和生产力工作的智能体框架生产工作区中记录的206,753次模型调用和14,022个会话，89.9%的提示词元由缓存提供。缓存写入仅占提示词元的9.3%，却占了输入支出的54-68%。命中率仪表盘会将这样的智能体报告为健康状态，而实际上其大部分输入预算都消耗在了缓存重写上。我们提出Frames作为智能体上下文的第三类别。Frame是一个命名的、版本化的、字节稳定的提示前缀，并配有共享与生命周期策略、每次调用的……

    arXiv:2612.25352v1 Announce Type: new  Abstract: Language agents manage two categories of context: Memory holds what the agent knows (Park et al., 2023; Packer et al., 2023), and Skills hold how it works (Wang et al., 2023; Anthropic, 2025). Both decide what enters the prompt, but neither governs what the prompt costs. For long-running agents, input cost is dominated by the provider's prompt cache. Across 206,753 model calls and 14,022 sessions recorded in a single developer's production workspace on an agent harness for coding and productivity work between July and November 2026, 89.9% of prompt tokens were served from cache. Cache writes were only 9.3% of prompt tokens, yet they accounted for 54-68% of input spend. A hit-rate dashboard reports such an agent as healthy while most of its input budget goes to rewrites.   We propose Frames as a third category of agent context. A Frame is a named, versioned, byte-stable prompt prefix paired with a sharing and lifetime policy, a per-call c
    
[^197]: 超越窗口：面向长时程流式与交互式视频生成的状态记忆学习

    Beyond-the-Window: Learning State Memory for Long-Horizo Streaming and Interactive Video Generation

    [https://arxiv.org/abs/2612.25314](https://arxiv.org/abs/2612.25314)

    提出BeST方法，用紧凑循环记忆保留注意力窗口之外的历史信息，并结合分布匹配蒸馏与混合长时程训练，实现长时程流式与交互式视频生成中的持续视觉一致性。

    

    长时程视频生成需要记住的不只是最近的过去。自回归（AR）生成器通常依赖有界的KV缓存，这会丢弃较早的信息，从而限制了生成持续进行时的视觉一致性。我们提出了BeST（Beyond-the-Window State Memory，超越窗口状态记忆），它通过一个紧凑的循环记忆来补充局部注意力，以保留注意力窗口之外的历史上下文。BeST通过结合可学习邻近正则化的联合联想学习持续更新该记忆，无需显式衰减即可在新生成的信息与已存储信息之间取得平衡。为了在长时间生成中有效利用该记忆，我们首先将其适配到预训练生成器上，然后使用分布匹配蒸馏（DMD）对生成器和记忆进行联合优化。我们提出的混合长时程训练将真实视频前缀的续写与自生成的流式滚动相结合，以缓解分布漂移问题。

    arXiv:2612.25314v1 Announce Type: cross  Abstract: Long-horizon video generation requires remembering more than the recent past. Autoregressive (AR) generators typically rely on bounded KV caches that discard older information, limiting visual consistency as generation continues. We present BeST (Beyond-the-Window State Memory), which complements local attention with a compact recurrent memory that preserves historical context beyond the attention window. BeST continuously updates this memory through joint associative learning with learnable proximity regularization, balancing new evidence against stored information without explicit decay. To effectively exploit the memory over extended generation, we first adapt it to a pretrained generator, then jointly optimize the generator and memory using distribution matching distillation (DMD). Our proposed mixed long-horizon training combines real-video-prefix continuations with self-generated streaming rollouts to mitigate distribution drift.
    
[^198]: RoVeRSI：基于批量数据流中噪声反馈的滚动验证递归自我改进

    RoVeRSI: Rolling-Verified Recursive Self-Improvement from Noisy Feedback in Batched Data Streams

    [https://arxiv.org/abs/2612.25282](https://arxiv.org/abs/2612.25282)

    本文提出RoVeRSI方法，通过滚动验证机制，使AI智能体能够在批量数据流中利用日常交互产生的噪声反馈实现持续的递归自我改进，而无需昂贵的人工审查。

    

    递归自我改进（RSI）使AI智能体能够利用对其行为的反馈来修改自身的配置，为减少人工工程的自动化改进提供了一条路径。在工业系统中，随着用户需求和运行条件的变化，这种改进必须持续进行。为这种持续演进提供高质量反馈可能需要昂贵的人工审查或专门的评估基础设施。一个更自然的选择是利用通过日常用户和系统交互产生的反馈，这些反馈能够反映部署环境中不断变化的需求和条件。然而，这些容易获取的信号往往是含噪声的，例如不完整、不一致或不正确。尽管许多RSI方法已经通过在固定任务集上针对可靠反馈反复优化智能体而展示了收益，但将相同的过程应用于噪声反馈可能会奖励那些复现反馈中错误的修改（原文摘要在此处截断）。

    arXiv:2612.25282v1 Announce Type: new  Abstract: Recursive self-improvement (RSI) enables AI agents to revise their own configurations using feedback on their behavior, offering a path to automated improvement with less manual engineering. In industrial systems, this improvement must continue as user needs and operating conditions change. Providing high-quality feedback for such ongoing evolution can require costly human review or specialized evaluation infrastructure. A more natural choice is to leverage feedback that is generated through everyday user and system interactions and can reflect the evolving needs and conditions of the deployment environment. Yet these readily available signals are often noisy, e.g., incomplete, inconsistent, or incorrect. Although many RSI methods have demonstrated gains by repeatedly optimizing agents against reliable feedback on fixed task sets, applying the same process to noisy feedback can reward a modification for reproducing an error in the feedba
    
[^199]: 零熵投机解码

    Zero Entropy Speculative Decoding

    [https://arxiv.org/abs/2612.25280](https://arxiv.org/abs/2612.25280)

    提出零熵投机解码，通过固定随机采样比特使目标模型生成过程确定化并以此构建草稿树，其精确解码算法ZE在Muse Glimmer 30B上实现了比DFlash-2高1.15倍的解码吞吐量。

    

    在投机解码中，一个轻量级的草稿模型提出一系列词元，随后目标语言模型在序列维度上对这些词元进行并行验证。投机解码的一个关键挑战在于目标模型的熵可能很大，其分布不可预测，因此在统计上进行投机十分困难。然而，通过固定用于随机采样的随机比特，目标模型的生成过程变得具有确定性。在本工作中，我们研究了零熵投机解码，这是一类自然的推理算法，利用这种固定的随机性来加速投机。我们的第一个算法——零熵投机——是一种精确解码算法，它以固定随机性为条件来构建草稿树。在单个H100 GPU上针对Muse Glimmer 30B的DFlash-2模型发布的十个基准测试中，ZE实现了DFlash-2解码吞吐量的1.15倍。我们的第二个算法

    arXiv:2612.25280v1 Announce Type: cross  Abstract: In speculative decoding, a lightweight draft model proposes a sequence of tokens that a target language model then verifies in parallel across the sequence dimension. A key challenge of speculative decoding is the entropy of the target model can be large, the distribution is unpredictable, and therefore speculation is statistically challenging. However, by fixing the random bits used for stochastic sampling, the target rollout becomes deterministic. In this work we investigate Zero Entropy Speculative Decoding, a natural class of inference algorithms that exploits this fixed randomness to accelerate speculation. Our first algorithm, Zero Entropy Speculation (ZE), is an exact decoding algorithm that conditions on the fixed randomness to construct its draft tree. On the ten benchmarks of the DFlash-2 model release for Muse Glimmer 30B on a single H100 GPU, ZE achieves $1.15\times$ the decoding throughput of DFlash-2. Our second algorithm
    
[^200]: 更努力思考，而非更高温度？大语言模型单元测试生成中的温度与推理努力

    Think harder, not hotter? Temperature and reasoning effort in LLM unit test generation

    [https://arxiv.org/abs/2612.25263](https://arxiv.org/abs/2612.25263)

    该论文通过对107个真实bug生成41,730个测试的大规模实验发现，在LLM单元测试生成中温度参数影响甚微，而提高推理努力级别的收益更为显著——最高推理级别可将历史bug检测能力提升1.8至4.2倍，并在多数模型上同时改善全部六项测试质量指标。

    

    背景：使用大语言模型生成单元测试需要选择温度参数，对于推理模型还需选择推理努力（effort）级别。现有研究通常固定第一个参数，忽略第二个参数，并且仅通过覆盖率或变异分数来评判测试质量。目标：我们测量这两个参数对六种结果的影响：行覆盖率、分支覆盖率、变异分数、通过率，以及对历史bug的检测能力——包括基于整个文件（严格模式）或基于修复后代码通过测试（绿色模式）两种口径。方法：六个模型为107个BugsInPy单函数bug生成了41,730个测试，温度在0.0至1.0之间变化，并在四个模型上改变推理努力级别。提示中展示的是已修复的代码，因此bug检测即意味着捕捉回归。结果：温度参数大多影响甚微：经校正后，36个线性效应中仅有5个保持显著，且都是两个模型上3到7个百分点的下降。推理努力的影响更大。与不使用推理相比，其最高级别在四个模型中的三个上改善了全部六种结果，并将严格bug检测能力提高1.8至4.2倍，主要通过更……（原文截断）

    arXiv:2612.25263v1 Announce Type: cross  Abstract: Context: Unit-test generation with large language models means choosing a temperature and, for reasoning models, an effort level. Studies usually fix the first, omit the second, and judge tests by coverage or mutation score. Objective: We measure their effect on six outcomes: line and branch coverage, mutation score, pass rate, and historical-bug detection on whole files (strict) or tests passing on fixed code (green). Method: Six models produced 41,730 generations for 107 single-function BugsInPy bugs, varying temperature (0.0-1.0) and, on four models, effort. Prompts show fixed code, so detection means catching regressions. Results: Temperature mostly matters little: after correction, five of 36 linear effects remain, all 3- to 7-point declines on two models. Reasoning matters more. Over no reasoning, its highest level improves all six outcomes on three of four models and multiplies strict detection by 1.8-4.2, mostly through cleaner
    
[^201]: TRIDENT：面向令牌高效RAG的选择后证据问责框架

    TRIDENT: Post-Selection Evidence Accountability for Token-Efficient RAG

    [https://arxiv.org/abs/2612.25259](https://arxiv.org/abs/2612.25259)

    TRIDENT通过在Bonferroni误差控制下发出可弃权的结构化支持证书，并将同一冻结分面表复用为令牌高效的多跳问答选择器，解决了RAG中因检索筛选偏差导致引用验证失真的选择后推断问题。

    

    RAG系统通常只在检索和候选筛选已经确定了将被检验的段落之后，才进行引用验证。因此，在随机“段落—声明”对上校准的验证器实际上被应用于一个不同的总体：由检索策略选出的候选段落对。这使得支持性验证成为一个选择后推断问题。我们提出TRIDENT，一个基于契约范围的选择后证据问责框架。Safe-Cover在查询级Bonferroni族错误率（FWER）控制下发出结构化分面支持证书，或在已记录契约无法证明支持时选择弃权。Pareto-Knapsack放宽认证要求，并将同一冻结的分面表用作令牌高效的多跳问答选择器。在HotpotQA、2Wiki和MuSiQue数据集上，TRIDENT在部署契约下有效控制了虚假证书的产生，在发出证书时识别出更高质量的与答案相关的片段，并提升了同等令牌预算下多跳问答的性能前沿。

    arXiv:2612.25259v1 Announce Type: cross  Abstract: RAG systems often verify citations only after retrieval and shortlisting have selected which passages will be tested. A verifier calibrated on random passage--claim pairs is therefore applied to a different population: shortlisted pairs chosen by the retrieval policy. This makes support verification a post-selection inference problem. We introduce TRIDENT, a contract-scoped framework for post-selection evidence accountability. Safe-Cover emits structural-facet support certificates with query-level Bonferroni FWER control, or abstains when the logged contract cannot certify support. Pareto-Knapsack relaxes certification and uses the same frozen facet table as a token-efficient multi-hop QA selector. Across HotpotQA, 2Wiki, and MuSiQue, TRIDENT controls false certificates under deployed contracts, identifies higher-quality answer-linked slices when certificates are emitted, and improves the matched-budget multi-hop QA frontier. The accou
    
[^202]: 基于人工智能的压力、抑郁和焦虑预防与早期干预：一项随机临床试验

    AI-Powered Prevention and Early Intervention for Stress, Depression, and Anxiety: A Randomized Clinical Trial

    [https://arxiv.org/abs/2612.25254](https://arxiv.org/abs/2612.25254)

    该研究通过首个随机临床试验证明，专门构建的安全优先生成式AI应用"Flourish"能有效改善大学生的压力、抑郁和焦虑症状，对症状较重者的改善效果尤为显著。

    

    专门构建的生成式AI心理健康支持的随机试验证据仍然有限。在这项预注册试验中，1,137名未经筛查的大学生被分配接受为期6周的生成式AI驱动移动干预或常规照护。在整个样本中，Flourish在感知压力、抑郁症状和焦虑症状方面均产生了更有利的变化轨迹。对于基线症状较低的参与者，Flourish能够缓冲症状恶化；对于症状较高的参与者，Flourish在抑郁（效应量 d = 1.03 对 0.56）和焦虑（d = 0.91 对 0.60）方面的改善幅度更大，分别有52.3%对31.7%和50.6%对38.1%的参与者获得了有意义的改善。感知压力的降低被认为是症状改善的一个潜在途径。据我们所知，这是首个支持专门构建的、安全优先的生成式AI应用于心理健康的临床试验。

    arXiv:2612.25254v1 Announce Type: cross  Abstract: Randomized evidence for purpose-built generative AI mental health support remains limited. In this preregistered trial, 1,137 unscreened university students were assigned to 6 weeks of a generative AI-powered mobile intervention ("Flourish") or care as usual. Across the full sample, Flourish produced more favorable trajectories for perceived stress (beta = -0.03, p = 0.010), depressive symptoms beta = -0.03, p= 0.006, and anxiety symptoms beta = -0.04, p = 0.001. Among participants with lower baseline symptoms, Flourish buffered deterioration; among those with elevated symptoms, improvements were larger with Flourish for depression (d = 1.03 vs 0.56) and anxiety (d = 0.91 vs 0.60), with meaningful improvement in 52.3% vs 31.7% and 50.6% vs 38.1%, respectively. Reduced perceived stress emerged as a potential pathway to symptom improvement. To our knowledge, this is the first trial supporting purpose-built, safety-first generative AI for
    
[^203]: 我们告诉它不要相信自己，它却依然如此：模型遵循的是所呈现的内容而非书面规则

    We Told It Not to Trust Itself, and It Did Anyway: Models Follow What Is Served Over What Is Written

    [https://arxiv.org/abs/2612.25252](https://arxiv.org/abs/2612.25252)

    研究发现，即便存在书面规则要求模型优先采信用户记录，模型仍倾向于遵循实际呈现给它的最新冲突记录；只有把冲突记录的日期标注为最旧，才能真正在所有模型上提升对用户指令的遵循准确率。

    

    编码助手会将笔记保存在记忆文件中，既包括用户告诉它的内容，也包括它自己得出的结论，并在之后重新读取这些笔记。让用户的话保持优先的一个简单方法是标记用户的笔记，并以书面形式告诉模型用户的记录优先。如果用户将截止日期改到了周五，而较早的助手笔记上写的是周四，那么该规则会告诉模型回答周五。我们测试了模型是否遵循这种“书面”规则。我们从维基百科编辑历史构建记录列表，将最新的值视为用户的记录，并添加一条包含模型自身取值的冲突记录。在七个开源模型上，为每条记录添加标签几乎不改变准确率，而优先级指令也仍留下大量错误。模型遵循的是“所呈现”的内容。即使有标签和指令，模型也常常根据日期最新的冲突记录作答；相反，若将该冲突记录的日期标注为最旧，则能在所有模型上提升准确率。

    arXiv:2612.25252v1 Announce Type: cross  Abstract: A coding assistant saves notes in a memory file, both what the user told it and what it concluded, and rereads them later. A simple way to keep the user's word first is to mark the user's notes and tell the model in writing that they come first. If the user moved a deadline to Friday but an older assistant note says Thursday, that rule tells the model to answer Friday. We test whether models follow such a `written' rule. We build record lists from Wikipedia edit histories, treat the newest values as the user's records, and add one conflicting record holding the model's own value. Across seven open models, labelling every record barely changes accuracy, and the priority instruction leaves many errors. The model follows what is `served'. Even with the label and instruction in place, models often answer from a conflicting record dated newest, and giving it the oldest date instead raises accuracy on every model. On a second record set, whe
    
[^204]: 人工智能时代地球与空间科学中科学有效性与同行评议的维护

    Preserving Scientific Validity and Peer Review in the Earth and Space Sciences in the Era of AI

    [https://arxiv.org/abs/2612.25251](https://arxiv.org/abs/2612.25251)

    该论文指出AI生成内容正冲击地球与空间科学的同行评议体系，主张放弃清除AI的徒劳尝试，转而构建一个能与AI密集型研究时代同步扩展的弹性科学验证系统。

    

    正如Csiszar（2016）恰当地指出，同行评议历史上的关键时刻出现在科学的公共地位被重新协商之时。在此，我们认为我们正身处这样一次转变之中。科学可靠性的公信力正在经受可重复性危机的考验，这场危机由大数据革命和AI生成研究的快速涌入所驱动。由于生成式AI目前已渗透到研究生命周期的每一个阶段，包括论文稿件本身的大规模起草，传统的以稿件为中心的出版体系已无法跟上这一步伐。与其徒劳地试图将生成式AI从学术出版物中彻底清除，我们的目标应当是构建一个能够与AI主导的未来同步扩展的弹性验证系统。为实现这一目标，我们提出通过基于引用信息的充分性评估和按目的分层的……（摘要原文在此处被截断）

    arXiv:2612.25251v1 Announce Type: cross  Abstract: It has been aptly suggested by Csiszar (2016) that pivotal moments in the history of peer review occurred when the public status of science was being renegotiated. Here, we argue that we are living through one such transition. Trust in the reliability of science is being tested by a crisis in reproducibility, driven by the big data revolution and the rapid influx of AI-generated research. Because generative AI is now producing content across every stage of the research lifecycle, including the mass drafting of manuscripts themselves, the traditional manuscript-focused publishing enterprise can no longer keep pace. Rather than attempting the futile task of eliminating generative AI from scholarly publications, our goal must be to create a resilient validation system that can scale alongside an AI-heavy future.   To achieve this, we propose redefining scientific curation through citation-informed adequacy assessments and purpose-stratifi
    
[^205]: 任务驱动认知数字孪生中偏差感知的任务处理与同步联合优化

    Bias-Aware Joint Optimization of Task Processing and Synchronization in Task-Driven Cognitive Digital Twins

    [https://arxiv.org/abs/2612.25250](https://arxiv.org/abs/2612.25250)

    本文提出了任务驱动认知数字孪生中任务处理与PT-DT同步的偏差感知联合优化框架，首次刻画了任务处理可靠性、PT-DT偏差演化与同步决策之间的相互耦合关系。

    

    认知数字孪生通过集成语义通信、数字孪生（DT）状态表示、知识检索和上下文推理来支持复杂任务的执行。本文研究了端-边-云系统中任务驱动认知数字孪生（CDT）里物理孪生（PT）与其数字孪生之间任务处理与同步的联合优化。每个任务通过语义提取与重构、知识检索以及DT感知的候选重排序进行处理，其中语义提取系数、检索强度和候选集大小决定了质量-时延-能耗之间的权衡。同时，推断出的指令被复用于DT状态更新，使得任务处理可靠性影响PT-DT偏差的演化，而累积的偏差和同步决策又会影响后续任务的处理质量。为刻画这种耦合关系，我们建立了一个可靠性驱动的PT-DT偏差演化……（摘要原文在此处截断）

    arXiv:2612.25250v1 Announce Type: cross  Abstract: Cognitive digital twins (CDTs) support complex task execution by integrating semantic communication, digital twin (DT) state representation, knowledge retrieval, and contextual reasoning. In this paper, we study the joint optimization of task processing and synchronization between a physical twin (PT) and its DT in a task-driven CDT over an end-edge-cloud system. Each task is processed through semantic extraction and reconstruction, knowledge retrieval, and DT-aware candidate re-ranking, where the semantic extraction coefficient, retrieval intensity, and candidate-set size determine the quality-delay-energy tradeoff. Meanwhile, the inferred instruction is reused for DT state updating, so that task-processing reliability affects PT-DT bias evolution, while the accumulated bias and synchronization decisions influence subsequent task-processing quality. To characterize this coupling, we establish a reliability-driven PT-DT bias evolution 
    
[^206]: 模板引导的通用智能体用于闭环TCAD器件优化

    Template-Guided General-Purpose Agent for Closed-Loop TCAD Device Optimization

    [https://arxiv.org/abs/2612.25247](https://arxiv.org/abs/2612.25247)

    该论文提出了一种模板引导的通用编码智能体范式，无需领域特定微调，即可自主完成TCAD器件闭环优化中的代码编辑、仿真执行和错误恢复等任务。

    

    传统的技术计算机辅助设计（TCAD）自动化面临着复杂脚本语法和高强度调试需求带来的挑战。尽管现有的TCAD智能体已经建立了基于大语言模型进行自然语言驱动器件优化的初步范式，但其对领域特定微调和固定提示工作流程的严重依赖使得前期数据准备工作十分繁琐。随着测试框架式（harness-style）编码智能体的快速发展，使用简短的初始指令来驱动任务分解、代码编辑、命令执行和迭代精炼已变得日益可行。我们提出了一种模板驱动的通用编码智能体范式，作为基于专门微调模型的常规技术路线的替代方案。可执行的器件模板提供结构先验，而编码智能体则自主执行代码编辑、仿真运行、错误恢复和迭代精炼等任务。

    arXiv:2612.25247v1 Announce Type: new  Abstract: Conventional technology computer-aided design (TCAD) automation faces challenges arising from complex scripting syntax and demanding debugging requirements. Although existing TCAD agents have established an initial paradigm for natural-language-driven device optimization using large language models, their heavy reliance on domain-specific fine-tuning and fixed prompting workflows makes preliminary data preparation laborious. With the rapid development of harness-style coding agents, it has become increasingly feasible to use brief initial instructions to drive task decomposition, code editing, command execution, and iterative refinement. We present a template-driven general-purpose coding-agent paradigm as an alternative to the conventional route based on specialized fine-tuned models. Executable device templates provide structural priors, while the coding agent autonomously performs code editing, simulation execution, error recovery, an
    
[^207]: 存在分歧的维基：多元主义作为审议型知识系统的表示原语

    Wikis That Disagree: Pluralism as a Representation Primitive for Deliberative Knowledge Systems

    [https://arxiv.org/abs/2612.25242](https://arxiv.org/abs/2612.25242)

    论文提出 Mushawara 系统，主张将多元主义作为共享知识库中每条记录的模式级表示原语而非路由逻辑，从而在利益相关者结论分歧的多元领域中忠实保留各立场的归因信息。

    

    arXiv:2612.25242v1 公告类型：cross（跨列表）摘要：协作式信息系统日益依赖由大语言模型（LLM）策展的共享知识库：这类受模式约束的档案能够在多次查询之间积累结构化证据，而不是在每次调用时从零重新推导。在多元主义领域中——即利益相关者共享相同证据却得出实质性不同结论的领域——此类系统面临一个结构性问题：将各利益相关者的立场合并为单一共享记录会破坏区分不同立场的归因信息，而任何检索或推理层都无法重建在策展阶段就已被丢弃的归因。本文要探讨的问题是：相较于将多元主义编码为仅处理预期查询类型的路由逻辑，将多元主义编码为共享知识库中每条记录的模式约束，是否会改变系统能够忠实报告的内容。我们提出了 Mushawara 系统，并在伊斯兰法学中实例化了这一设计——这是一个拥有四个法律学派的领域。

    arXiv:2612.25242v1 Announce Type: cross  Abstract: Cooperative information systems increasingly rely on LLM-curated shared knowledge bases: schema-constrained archives that accumulate structured evidence across queries rather than re-deriving it from scratch on every call. In pluralistic domains, where stakeholders share the same evidence but reach materially different conclusions, such systems face a structural problem: consolidating per-stakeholder positions into a single shared record destroys the attribution that distinguishes one position from another, and no retrieval or reasoning layer can reconstruct attribution that was discarded at curation time. The question is whether encoding pluralism as a schema constraint on every record in the shared knowledge base changes what a system can faithfully report, compared to encoding it as routing logic that handles only anticipated query types. We present Mushawara and instantiate the design in Islamic jurisprudence, a domain with four li
    
[^208]: 从AI审稿人到证据助手：量化同行评审中人机责任边界

    From AI Reviewers to Evidence Assistants: Quantifying the Human-AI Responsibility Boundary in Peer Review

    [https://arxiv.org/abs/2612.25241](https://arxiv.org/abs/2612.25241)

    该研究量化了同行评审中人机责任边界，提出AI应负责准备批评意见和组织证据，而评分、独立评审小组判断和最终责任应由人类主导，并据此开发了Review Copilot工作流程。

    

    AI会议投稿数量的快速增长给同行评审带来了新的压力。AI审稿人系统越来越多地被提议作为辅助工具，但以往的工作尚未解决这样一个问题：当AI能够提出有用的批评意见、但作为独立判断仍然存在风险时，其输出应该承担何种责任。我们将此定义为一个责任边界问题。基于600篇ICLR 2026投稿、2,231条人类评审和3,600条AI评审，我们通过可用反馈、评分校准、评审小组广度和有据综合来具体化这一边界。研究表明，AI可以准备批评意见和组织证据，而评分、独立评审小组判断、高层次综合以及最终责任仍应由人类主导。在100篇NeurIPS 2022论文（包含ChatGPT出现之前的评审）上进行的GLM-5.2验证重现了该工作流程和校准模式。基于这一责任边界，我们开发了Review Copilot——一个AI建议会被检查、编辑或拒绝的工作流程。

    arXiv:2612.25241v1 Announce Type: cross  Abstract: The rapid growth of AI conference submissions is putting new pressure on peer review. AI reviewer systems are increasingly proposed as support, but prior work leaves unresolved what responsibility their outputs should carry when they can surface useful critiques yet remain risky as independent judgments. We frame this as a responsibility-boundary problem. Using 600 ICLR 2026 submissions, 2,231 human reviews, and 3,600 AI reviews, we operationalize this boundary through usable feedback, rating calibration, panel breadth, and grounded synthesis. AI can prepare critiques and organize evidence, while scoring, independent panel judgment, high-level synthesis, and final responsibility remain human-led. A GLM-5.2 validation on 100 NeurIPS 2022 papers with pre-ChatGPT reviews reproduces the workflow and calibration patterns. Motivated by this boundary, we develop Review Copilot, a workflow in which AI suggestions are inspected, edited, or reje
    
[^209]: 网络自动调查员：一个用于网页内容监管多模态分析的智能体框架

    Web Automatic Investigator (WAI): an Agentic Framework for Regulatory Multimodal Analysis of Web Contents

    [https://arxiv.org/abs/2612.25240](https://arxiv.org/abs/2612.25240)

    该论文提出了意大利中央银行开发的智能体AI框架WAI，能够自主浏览机构网站并提取分析多模态信息，从而自动化原本依赖人工完成的网站监管合规性与可用性检查。

    

    人工智能（AI）在监管科技中的日益普及显著地改变并加速了许多监管活动；然而，仍有若干任务需要监管人员手动检查金融产品并与金融机构直接互动。在这些任务中，对机构网站进行监管合规性与可用性评估的工作在很大程度上仍然依赖人工完成，监管人员需要使用预先定义的监管清单逐一浏览数百个网站。尽管已有针对相关监管科技应用的数据驱动解决方案被提出，但由于该检查过程具有动态性和交互性，且机构网站存在异构性，这些方案的适用性受到限制。为填补这一空白，我们推出了网络自动调查员，这是意大利中央银行开发的一个智能体AI框架，能够自主导航、提取信息并分析……（原文摘要在此处截断）

    arXiv:2612.25240v1 Announce Type: cross  Abstract: The increasing adoption of Artificial Intelligence (AI) into Supervisory Technology (SupTech) has significantly transformed and accelerated many supervisory activities; yet, several tasks still require supervisors to manually inspect financial products and directly interact with financial institutions. Among these tasks, the assessment of institutional websites for regulatory compliance and usability remains largely manual, with supervisors navigating hundreds of websites using predefined regulatory checklists. Although data-driven solutions have been proposed for related SupTech applications, their applicability is limited by the dynamic and interactive nature of this in- spection process, and by the heterogeneity of institutional websites. To address this gap, we introduce the Web Automatic Investigator (WAI), an agentic AI framework developed at the Central Bank of Italy that autonomously navigates, extracts information, and analyze
    
[^210]: 提供调度能力的嵌入式机械储能混合风力涡轮机设计

    Design of Hybrid Wind Turbine with Embedded Mechanical Storage providing Dispatch Capability

    [https://arxiv.org/abs/2612.25236](https://arxiv.org/abs/2612.25236)

    该论文提出了一种嵌入机械储能的混合风力涡轮机新设计，可捕获高风速时浪费的动能并在低风速时释放，从而提高能源产量约20%、增加收入25%-100%并减少63%的所需储能容量。

    

    风能是全球范围内成本最低、增长最快的减少二氧化碳排放的选项之一。其间歇波动性是其全面替代化石能源的主要障碍。尽管人们付出了大量努力，电池储能作为缓解波动性的手段仍然成本高昂。在此，我们提出了一种新颖的混合风力涡轮机设计，配备了多个机械传动和机械储能附加装置。改进后的系统能够捕获高风速时原本会被浪费的动能，并在低风速时释放利用。它提供了更高的效率，同时还实现了传统系统所缺乏的关键调度能力。基于真实世界数据的测试表明，重构后的设计可使美国和中国风资源丰富地区的能源产量提高约20%，在不同美国电力市场中提升收入25%-100%，同时实现容纳特定需求所需的储能容量减少63%。

    arXiv:2612.25236v1 Announce Type: cross  Abstract: Wind power is one of the lowest cost, fastest growing options to reduce CO2 emissions globally. Variability is the major barrier for its comprehensive replacement of fossil alternatives. Despite intensive efforts, battery storage remains expensive as a means to mitigate the variability. Here, we propose a novel hybrid wind turbine design with several mechanical transmission and mechanical storage add-ons. The modified system is capable of capturing kinetic energy otherwise wasted at high wind speed, releasing it at lower wind speed. It provides for higher efficiency, enabling in addition critical dispatch capabilities missing with conventional systems. Tested based on real-world data, we show that the reconfigured design can increase energy yields by ~20% for wind-rich areas in both the US and China, enhance revenue by 25%-100% for different US power markets, while realizing a 63% reduction in capacity required to accomodate a specific
    
[^211]: 生成式预训练与测量校准用于脑电图对比的恢复

    Generative pretraining and measurement calibration for recovery of electroencephalographic contrasts

    [https://arxiv.org/abs/2612.25230](https://arxiv.org/abs/2612.25230)

    该论文提出观测锚定重建方法，利用生成式预训练的EEG编码-解码器从可见测量预测波形校正以补全缺失样本，并用完整试次的预测误差校准实验条件对比及其不确定性，在情绪图片与人脸情绪数据评估中使所有参与者的对比误差均降低。

    

    部分观测的脑电图（EEG）试次中包含能够改善跨实验条件脑响应比较的测量信息。要恢复这些信息，需要在波形重建与实验设计所要测量的条件对比之间建立联系。我们提出了观测锚定重建方法，该方法对生成式预训练的EEG编码器和解码器进行调整，以从可见测量中预测试次特定的波形校正。这些校正保持了原始记录的采样与振幅尺度。完整试次中的预测误差用于校准条件对比并量化其不确定性；对缺失样本进行调整，使补全后的EEG在保留观测值的同时重现这些估计。在两项预先设定的评估中，对预处理后的情绪图片和人脸情绪记录施加时间间隙后，每位参与者的主要条件对比误差均有所下降。

    arXiv:2612.25230v1 Announce Type: cross  Abstract: Partially observed electroencephalography (EEG) trials contain measurements that can improve comparisons of brain responses across experimental conditions. Recovering this information requires a link between waveform reconstruction and the contrast an experiment is designed to measure. We present observation-anchored reconstruction, which adapts a generatively pretrained EEG encoder and decoder to predict trial-specific waveform corrections from visible measurements. The corrections preserve the recording's original sampling and amplitude scales. Prediction errors in complete trials calibrate condition contrasts and quantify their uncertainty; adjusting missing samples makes the completed EEG reproduce these estimates while preserving observed values. In two prespecified evaluations with temporal gaps imposed on preprocessed affective-picture and facial-emotion recordings, primary contrast error decreased in every participant. Relative
    
[^212]: Wenbo：通过动态DAG调度扩展智能体推理能力

    Wenbo: Scaling Agent Reasoning via Dynamic DAG Scheduling

    [https://arxiv.org/abs/2612.25224](https://arxiv.org/abs/2612.25224)

    Wenbo通过将智能体推理图转化为可执行DAG并利用Director-Scheduler-Workers架构在共享GPU/CPU上动态调度计算节点，解决了大规模LLM智能体服务中的资源碎片化问题，在真实工作负载上实现了比Flash-Searcher高2-4倍的吞吐量。

    

    大规模LLM智能体服务正遭受资源碎片化问题的困扰，因为现有系统为每个任务分配固定的GPU和CPU资源组合。我们提出了Wenbo，一个以DAG为中心的执行系统，它从智能体推理图中构建可执行的DAG（有向无环图），并通过Director（控制器）、Scheduler（调度器）和Workers（工作节点）在共享的GPU和CPU上动态调度其计算节点。我们的理论分析表明，潜在加速比取决于资源可用性与工作负载需求之间的平衡，例如，在配备一个GPU和1,024个CPU的情况下，潜在加速比可达1,024倍。我们还推出了ARGB，一个智能体推理图基准测试，包含真实世界工作负载（ARGB-R）和可配置的合成工作负载（ARGB-S）。实验表明，在真实世界工作负载上，Wenbo的吞吐量比最先进的方法Flash-Searcher高出2-4倍，在合成工作负载上的提升幅度则更为显著。我们的代码已开源。

    arXiv:2612.25224v1 Announce Type: cross  Abstract: Large-scale LLM agent serving suffers from resource fragmentation because existing systems assign each task a fixed bundle of GPU and CPU resources. We present Wenbo, a DAG-centric execution system that builds executable DAGs from agent reasoning graphs and dynamically schedules their computation nodes across shared GPUs and CPUs through a Director, Scheduler, and Workers.Our theoretical analysis shows that the potential speedup depends on the balance between resource availability and workload demands For example, with one GPU and 1,024 CPUs, the potential speedup can reach 1,024x. We also introduce ARGB, an agent reasoning graph benchmark comprising real-world workloads (ARGB-R) and configurable synthetic workloads (ARGB-S). Experiments show that Wenbo achieves 2-4x higher throughput than the state-of-the-art method Flash-Searcher on real-world workloads, with even much larger gains on synthetic workloads. Our code is available at htt
    
[^213]: Zero：跨智能体与工具的长期数学研究编程框架

    Zero: Programming Long-Horizon Mathematical Research Across Agents and Tools

    [https://arxiv.org/abs/2612.25223](https://arxiv.org/abs/2612.25223)

    ZERO 提出了一个将长期数学研究表示为可执行工作流的新框架，由元智能体构建修订、在多智能体与数学工具间执行，成功证明了开放离散装箱实例的最优性并推进了几乎着色等问题的最先进水平。

    

    我们提出了 ZERO，一个用于编程化长期数学研究的新框架。ZERO 将研究过程表示为可执行的工作流。一个元智能体负责构建和修订这些工作流，而运行时则跨多个智能体和数学工具执行它们。研究者可以从一个问题出发，提供过程性知识，或者增强一个已有的研究系统。ZERO 将现有系统的工作流提升为可执行表示，其中各个阶段可以被修改、重新分配给不同的资源，或通过新能力进行扩展。在四项研究中，ZERO（i）证明了一个此前未决的离散装箱实例的最优性，并为超过 15 个相关变体找到了新颖的构造；（ii）改进了平面五色几乎着色问题的最先进水平，将移除比例从此前最先进的 3.74% 进一步降低。

    arXiv:2612.25223v1 Announce Type: cross  Abstract: We introduce $\textsc{Zero}$, a new framework for programming long-horizon mathematical research. $\textsc{Zero}$ represents research procedures as executable workflows. A meta-agent constructs and revises these workflows, while a runtime executes them across agents and mathematical tools. Researchers can start from a problem, provide procedural knowledge, or augment an existing research system. $\textsc{Zero}$ lifts an existing system's workflow into its executable representation, where the different stages can be modified, reassigned to different resources, or extended with new capabilities. Across four studies, $\textsc{Zero}$ (i) proves optimality of a previously open discrete-packing instance and finds novel constructions for more than 15 related variants; (ii) improves the state of the art for the five-color almost-coloring problem of the plane, lowering the removed fraction from the previous state-of-the-art value of 3.74 % to b
    
[^214]: AIDE：面向可拉伸电子器件逆向结构设计的端到端智能体AI

    AIDE: End-to-end agentic AI for inverse structural design of stretchable electronics

    [https://arxiv.org/abs/2612.25217](https://arxiv.org/abs/2612.25217)

    AIDE是一个由大语言模型和视觉-语言模型驱动的自主多智能体框架，通过端到端的“推理-仿真-优化”循环实现可拉伸电子器件的逆向结构设计，将蛇形互连的实测可拉伸性提升至用户初始设计的八倍（121.6%），并能以极少仿真次数高效找到力学-电学性能的帕累托最优方案。

    

    可拉伸电子器件能够与柔软、弯曲且动态的生物组织实现紧密集成，但其结构设计仍然缓慢且高度依赖专家经验，因为提升可拉伸性的结构特征往往会牺牲电学性能。本文提出了AIDE，一个自主多智能体框架，其中大型语言模型和视觉-语言模型驱动端到端的“推理-仿真-优化”循环，将有限元分析与主动学习优化相结合，以指导每一个设计决策。由AIDE设计的用于胸戴式电子纹身的蛇形互连结构实现了121.6%的实测可拉伸性，是用户初始设计的八倍，且与仿真预测的偏差在1%以内。对于带图案设计的可拉伸互连结构，在同样50次仿真的预算内，AIDE识别出的力学-电学帕累托最优几何结构数量是随机采样的三倍以上。在人体……（摘要原文在此处截断）

    arXiv:2612.25217v1 Announce Type: new  Abstract: Stretchable electronics enable intimate integration with soft, curvilinear and dynamic biological tissues, but their structural design remains slow and expertise-intensive because features that improve stretchability often compromise electrical performance. Here we present AIDE, an autonomous multi-agent framework in which large language models and vision-language models drive an end-to-end reasoning-simulation-optimization loop, coupling finite-element analysis with active-learning optimization to guide each design decision. An AIDE-designed serpentine interconnect for chest-mounted e-tattoos reaches a measured stretchability of 121.6%, eightfold that of the initial user-provided design and within 1% of the simulation prediction. For stretchable interconnects with motif design, AIDE identifies more than three times as many mechanical-electrical Pareto-optimal geometries as random sampling within the same 50-simulation budget. In a human
    
[^215]: fMRI情绪识别

    fMRI Emotion Recognition

    [https://arxiv.org/abs/2612.25214](https://arxiv.org/abs/2612.25214)

    该论文提出了一个解码-编码一体化框架，利用四种机器学习分类器从fMRI数据中解码情绪，并采用基于CLIP视觉特征的体素级编码模型进行独立验证，从而实现了可靠的体素级情绪预测。

    

    以往的研究表明，观察面部表情可以引发自动模仿和相应的情绪神经反应。然而，情绪相关反应能否从人类大脑皮层中被可靠地解码，并利用从视觉特征预测体素级大脑反应的神经编码方法进行独立验证，目前仍不清楚。为了解决这一问题，我们提出了一个用于体素级情绪预测的解码-编码一体化框架。首先，我们应用四种机器学习分类器，包括支持向量机、决策树、随机森林和多层感知机，从自然场景数据集（NSD）中的面部表情试次中解码情绪。随后，我们识别出情绪解码性能显著高于随机水平的关键感兴趣区（ROI）。在这些显著ROI中，我们使用CLIP提取的视觉特征构建体素级编码模型以进行验证。

    arXiv:2612.25214v1 Announce Type: cross  Abstract: Previous studies have shown that observing facial expressions can trigger automatic mimicry and corresponding emotional neural responses. However, it remains unclear whether the emotion-related responses can be reliably decoded from the human cortex and independently validated using neural encoding methods that predict voxel-level brain responses from visual features. To address this question, we propose an integrated decoding-encoding framework for voxel-level emotion prediction. First, we apply four machine learning classifiers, including support vector machines, decision trees, random forests, and multilayer perceptrons, to decode emotions from facial-expression trials in the Natural Scenes Dataset (NSD). We then identify key regions of interest (ROIs) whose emotion decoding performance is significantly above chance. Within these significant ROIs, we construct voxel-level encoding models using the CLIP-derived visual features to ver
    
[^216]: AscendArena：编码智能体能否优化生产级NPU内核？

    AscendArena: Can Coding Agents Optimize Production-Grade NPU Kernels?

    [https://arxiv.org/abs/2612.25206](https://arxiv.org/abs/2612.25206)

    该论文提出AscendArena基准，利用101个来自官方CANN库的生产级NPU算子评估编码智能体的内核优化能力，发现不同模型与测试框架配置下稳健成功的算子仅为12到50个，表明现有智能体在生产级NPU内核优化方面仍有很大提升空间。

    

    生产级内核优化旨在改进现有实现，同时保持其接口与经过测试的行为，并控制跨工作负载的性能回退。在这一设置下评估编码智能体，需要一个共享的起始实现以及基于具体测试用例的验收规则。我们提出了AscendArena，这是一个仓库级优化基准，包含来自官方CANN库的101个由厂商维护的AscendC算子，覆盖八个类别。智能体需要编辑实现代码及必要的构建文件；冻结的参考实现、绑定和测试用例支持在Ascend 910B硬件上进行分阶段的正确性检查与性能分析。对于通过正确性检查的补丁，当总体加速比超过1.05且每个被分析的测试用例加速比不低于0.95时，即视为取得稳健成功。在六种模型-测试框架配置中，稳健成功的算子数量从12到50个不等，其合计覆盖59个算子，其中有五个算子在……（摘要原文在此处截断）

    arXiv:2612.25206v1 Announce Type: cross  Abstract: Production kernel optimization aims to improve an existing implementation while preserving its interfaces and tested behavior and controlling performance regressions across workloads. Evaluating coding agents in this setting requires a shared starting implementation and a case-aware acceptance rule. We introduce AscendArena, a repository-level optimization benchmark of 101 vendor-maintained AscendC operators from the official CANN libraries, spanning eight categories. Agents edit implementation and necessary build files; frozen references, bindings, and cases support staged correctness checks and profiling on Ascend 910B hardware. A patch that passes the correctness checks achieves robust success when aggregate speedup exceeds 1.05 and every profiled case has speedup at least 0.95. Across six model-harness configurations, robust successes range from 12 to 50 operators. Their combined coverage is 59, with five operators succeeding under
    
[^217]: 国际关系中的AI：在大语言模型上复现国际关系实验

    AI in IR: Replicating International Relations Experiments on Large Language Models

    [https://arxiv.org/abs/2612.25204](https://arxiv.org/abs/2612.25204)

    该研究将TRIP调查问题与七个经典国际关系实验应用于十家开发商的十个大语言模型，发现模型总体倾向现状派与制度主义立场，并在多数实验中与人类受访者的选择方向一致，但仅少数模型表现出观众成本效应。

    

    研究人员和外交政策从业者越来越多地使用大语言模型。这些模型如何看待国际政治？我通过向来自十家开发商的十个模型施测“教学、研究与国际政策”（TRIP）调查中的六个问题以及改编自经典国际关系文献的七个实验来回答这一问题。调查显示，所有十个模型都处于现状派和制度主义一侧。在七个实验中的六个里，大多数模型按照人类受访者所呈现的方向改变了其二元选择。所有十个模型都会对联盟承诺和伤亡风险做出反应，而观众成本效应仅出现在3个模型中。

    arXiv:2612.25204v1 Announce Type: cross  Abstract: Researchers and foreign-policy practitioners increasingly use large language models. How do these models think about international politics? I address this question by administering six questions from a Teaching, Research, and International Policy (TRIP) survey and seven experiments adapted from classic IR literature to ten models from ten developers. The survey places all ten models on the status-quo and institutionalist sides. In six of the seven experiments, a majority of models change their binary choices in the direction found among human respondents. All ten respond to alliance commitments and casualty risks, while audience costs appear in only 3 models.
    
[^218]: 细粒度受众画像如何塑造大语言模型的受众模拟：一项关于中国文化短视频的研究

    How Fine-Grained Audience Profiling Shapes LLM Audience Simulation: A Study of Chinese Cultural Short Videos

    [https://arxiv.org/abs/2612.25202](https://arxiv.org/abs/2612.25202)

    本研究基于人类受众真实评价，通过多条件对比实验证明，细粒度受众画像能显著降低大语言模型在模拟中国文化短视频受众评价时的预测误差，使模型评估更贴近真实人类评分。

    

    短视频已成为传播中华文化的重要媒介，然而对其传播效果的评估长期以来依赖于人类受试者测试，这种方式成本高昂。本研究聚焦中国文化短视频，利用真实人类受众的评价，考察细粒度受众画像如何影响大语言模型（LLM）在受众模拟中的表现。研究在多种实验条件下比较了五个大语言模型，包括完整角色设定条件、画像消融条件、思维链（Chain of Thought）提示以及粗粒度基线。性能评估采用平均绝对误差、标量评分的完全匹配率、标量评分的±1容差率以及情感类型准确率等指标。结果表明，细粒度受众画像能够降低大多数模型的预测误差，使模型生成的评价更接近人类评分。在各画像组件中……

    arXiv:2612.25202v1 Announce Type: cross  Abstract: Short videos have become an important medium for disseminating Chinese culture, yet evaluating their communication effectiveness has long relied on human-subject testing, which is often costly. Focusing on Chinese cultural short videos, this study draws on evaluations from human audiences to examine how fine-grained audience profiles affect the performance of large language models (LLMs) in audience simulation. Five LLMs are compared across multiple experimental conditions, including the full persona condition, profile-ablation conditions, Chain of Thought prompting, and coarse-grained baselines. Performance is evaluated using mean absolute error, exact match rate for scalar ratings, +/-1 tolerance rate for scalar ratings, and emotion-type accuracy. The results show that fine-grained audience profiles reduce prediction errors for most models, bringing model-generated evaluations closer to human ratings. Among the profile components, de
    
[^219]: 社交机器人上的大语言模型：远程部署的代价与一种预构建决策流程

    Large Language Models on Social Robots: The Cost of Remote Placement and a Pre-Build Decision Procedure

    [https://arxiv.org/abs/2612.25201](https://arxiv.org/abs/2612.25201)

    本综述发现社交机器人远程部署大语言模型使响应延迟成为主要交互失败原因、情感与关系性主张证据不足，并提出一套构建前决策流程（Pre-Build Decision Procedure），帮助开发者在设计阶段就权衡本地与远程部署的取舍。

    

    2023年至2026年间，社交机器人领域通过将大语言模型置于设备之外（远程部署）的方式引入了这些模型；本批判性综述追问这种部署方式在部署、交互和证据层面付出了什么代价。本文从四个方面研读文献：计算在哪里运行、交互如何失败、关于情感的声称与实际测量内容之间的差距，以及证据的强度。该研究语料库收敛于一种统一架构：语音识别、语言模型和语音合成通过远程调用串联成链。因此，响应时间是一种链式属性，且报告的失败主要涉及时间延迟而非理解能力。情感被声称是一种能力，但证据主要体现在用户对机器人的感知上。计算按功能划分：感知通常在机器人本体上运行，而认知则在设备之外。关系性主张则依赖于单次会话的证据。这些问题并非被隐瞒，以往的综述已经指出了它们；然而，该语料库中没有任何一篇系统论文对此采取实际行动。（注：原摘要在此处截断）

    arXiv:2612.25201v1 Announce Type: cross  Abstract: Between 2023 and 2026, social robotics adopted large language models by placing them off the device; this critical review asks what that placement cost in deployment, interaction, and evidence. It reads the literature for four things: where computation runs, how interaction fails, what affect is claimed against what is measured, and how strong the evidence is. The corpus converged on one architecture: speech recognition, a language model, and speech synthesis chained through remote calls. Response time is therefore a chain property, and reported failures concern timing, not comprehension. Affect is claimed as a competence but evidenced predominantly in how users perceive the robot. Computation splits by function, with perception typically on the robot and cognition off it. Relational claims rest on single-session evidence. None of this is hidden; prior reviews say so. Yet no system paper in this corpus acts on it. On-device components 
    
[^220]: 迈向用于苹果货架期估算的模型就绪型AI：一种果实近端感知框架

    Towards Model-Ready AI for Apple Shelf-Life Estimation: A Fruit-Proximal Sensing Framework

    [https://arxiv.org/abs/2612.25199](https://arxiv.org/abs/2612.25199)

    本文提出了一种3D打印的智能苹果装置与果实近端感知框架，通过集成环境与惯性传感器实现数据采集，并建立六点模型就绪度评估体系，为AI苹果货架期预测提供模型就绪的数据基础。

    

    使用AI进行可靠的苹果货架期预测，需要将暴露历史与明确的生物学结果相关联。本文提出了一种功能性的3D打印智能苹果，以及一个用于准备果实近端测量数据以进行预测评估的框架。该设备集成了环境与惯性传感器、带时间戳的本地数据存储和间歇性数据传输。在从农场到包装厂的运输试验中，该设备在大约79分钟内记录了470条BME280、468条BME680和466条惯性观测数据，且观测间隔均未超过60秒。冷藏分析包括来自设备1的10.8小时降温片段、来自Pi1的连续24.8小时记录，以及来自Pi2的占空比模式15.1小时记录，观测区间覆盖率为27.3%至27.5%。这些记录表征了数据采集性能和各传感器通道特定的环境响应。一个六点模型就绪度框架定义了相应的评估要求……

    arXiv:2612.25199v1 Announce Type: cross  Abstract: Reliable apple shelf life prediction using AI requires exposure histories linked to defined biological outcomes. This paper presents a functional, three-dimensional printed smart apple and a framework for preparing fruit-proximal measurements for predictive evaluation. The device integrates environmental and inertial sensors, timestamped local data storage, and intermittent data transfer. During a farm-to-packhouse trial, the device recorded 470 BME280, 468 BME680, and 466 inertial observations over approximately 79 minutes, with no observation gaps exceeding 60 seconds. Cold-storage analyses include a 10.8-hour cooling segment from Device 1, a continuous 24.8-hour record from Pi1, and a duty-cycled 15.1-hour record from Pi2, with observed-interval coverage of 27.3% to 27.5%. These records characterise data acquisition performance and channel-specific environmental responses. A six-point model-readiness framework defines requirements f
    
[^221]: 一种面向机器学习论文复现的自我改进评分标准生成智能体

    A Self-Improving Rubric-Generation Agent for Machine Learning Paper Reproduction

    [https://arxiv.org/abs/2612.25198](https://arxiv.org/abs/2612.25198)

    该论文提出了一种无需人工设计提示词、能够从经验中自我改进的评分标准生成智能体，通过在固定模型权重下由编辑器迭代修订共享生成策略，并经综合目标的验证门控筛选，自动化生成用于评估机器学习论文复现的层次化评分标准。

    

    在长周期科学工作流上评估智能体，需要详细的、任务特定的评判标准来认可有意义的中间进展。PaperBench 通过专家编写的层次化评分标准为机器学习论文复现提供了此类标准，但创建这些标准成本高昂且难以规模化。评分标准生成智能体可以自动化这一过程，但其质量通常依赖于人工设计的提示词和工作流。我们探究这样的智能体能否转而从经验中实现自我改进。从一个最简单的单次生成器出发，一个编辑器在保持模型权重固定的情况下，对共享的生成策略提出修订。验证门控只接受那些在综合目标上有所提升的候选方案，该目标结合了 Code Development 预测分数校准、完整评分标准对论文衍生需求的覆盖率，以及 Code Development 匹配叶节点一致性。被选中的智能体在冻结后于留出的论文上进行评估。

    arXiv:2612.25198v1 Announce Type: new  Abstract: Evaluating agents on long-horizon scientific workflows requires detailed, task-specific criteria that credit meaningful intermediate progress. PaperBench provides such criteria for machine learning paper reproduction through expert-written hierarchical rubrics, but creating them is expensive and difficult to scale. A rubric-generation agent could automate this process, yet its quality would ordinarily depend on a manually designed prompt and workflow. We ask whether such an agent can instead improve itself from experience. Starting from a minimal single-pass generator, an editor proposes revisions to its shared generation policy while keeping model weights fixed. A validation gate accepts only candidates that improve an objective combining Code Development projected score calibration, full rubric paper-derived requirement coverage, and Code Development matched-leaf agreement. The selected agent is frozen before evaluation on papers held 
    
[^222]: SIRCL：面向微服务单次推理根因定位的系统性提示词设计

    SIRCL: Systematic Prompt Design for Single-Inference Root Cause Localization in Microservices

    [https://arxiv.org/abs/2612.25183](https://arxiv.org/abs/2612.25183)

    SIRCL提出了一个系统性提示词设计框架，通过将异构遥测数据编译进单个提示词并仅调用一次冻结的大语言模型，即可实现准确、快速且低成本的微服务根因定位，摆脱了对多轮智能体工作流或模型微调的依赖。

    

    根因定位（RCL）即在微服务故障事件中精确定位出故障服务，是一项核心的AIOps任务，必须足够准确、快速且低成本，才能在大规模场景下常态化运行。近年来基于大语言模型（LLM）的根因定位方法通常依赖多轮智能体工作流，通过工具调用和中间分析来驱动模型；这些工作流虽然可能有效，但每次事件都需要多次调用和庞大的token预算。而微调方法则需要标注好的故障事件样本并带来模型训练开销。我们提出的问题是：当提示词本身经过系统性设计时，仅凭冻结语言模型的一次推理能达到何种效果。我们提出了SIRCL，一个面向单次推理根因定位的提示词设计框架，它将异构遥测数据编译为一个提示词，仅需一次冻结模型调用。SIRCL将提示词构建转化为对五个决策的搜索（这些决策同时控制遥测证据与推理指令），并通过一系列系统实验确定每个决策……（摘要在此截断）

    arXiv:2612.25183v1 Announce Type: cross  Abstract: Root cause localization (RCL), which pinpoints the faulty service during a microservice incident, is a central AIOps task that must be accurate, fast, and inexpensive enough to run routinely at scale. Recent LLM-based RCL methods often rely on multi-turn agentic workflows that drive a model through tool use and intermediate analysis; these workflows can be effective, but require many calls and large token budgets per incident. Fine-tuned methods instead require labeled incidents and model-training overhead. We ask how far a single inference with a frozen language model can go when the prompt itself is systematically designed. We present SIRCL, a prompt-design framework for single-inference RCL that compiles heterogeneous telemetry into one prompt for one frozen-model call. SIRCL casts prompt construction as a search over five decisions governing both telemetry evidence and reasoning instructions, and fixes each decision through a seque
    
[^223]: FirmSafeEval：一个用于多语言安全评估中不一致性报告的框架

    FirmSafeEval: A Framework for Inconsistency Reporting in Multilingual Safety Evaluations

    [https://arxiv.org/abs/2612.25178](https://arxiv.org/abs/2612.25178)

    本文提出FirmSafeEval框架，首次将跨语言安全不一致性的测量目标形式化，统一了多语言安全评估中分散的研究标准，系统刻画了行为不一致性的来源与度量属性。

    

    设计日益强大的生成式AI模型带来了确保其在全球范围内安全可靠使用的挑战。多项研究表明，交互语言会不成比例地影响模型的效用和安全性。我们回顾了记录跨语言安全不一致性的最新文献，发现该领域在如何定义和衡量这些不一致性方面存在空白。我们提出了FirmSafeEval，这是一个将跨语言安全不一致性测量过程的目标和结果标准化的框架。我们将测量目标形式化为量化语言在多大程度上驱动安全行为的变化。在此基础上，我们刻画了模型行为不一致性的不同来源、安全行为可能失效的方式，以及一个可靠的跨语言不一致性度量应满足的属性。我们的框架统一了多语言安全研究中的不同研究方向。

    arXiv:2612.25178v1 Announce Type: cross  Abstract: The design of increasingly capable generative AI models brings with it challenges in ensuring their safety and reliability across global use. Several studies have shown that the language of interaction disproportionately affects the utility and safety of models. We review recent literature documenting safety inconsistencies across languages, and find gaps in how the field defines and measures them. We propose FirmSafeEval, a framework that standardizes the goals and out- comes of the measurement process for cross-lingual safety inconsistency. We formalize the measurement objective as quantifying the extent to which language drives variation of safety behaviour. We build on this to characterize the distinct sources of behavioural inconsistency in models, the ways in which safety behaviours can fail, and the properties a reliable measure of cross-lingual inconsistency should satisfy. Our framing unifies disparate threads of multilingual 
    
[^224]: 教育任务的表现是否取决于大语言模型的数学能力？

    Does Performance on Educational Tasks Depend on LLMs' Math Ability?

    [https://arxiv.org/abs/2612.25177](https://arxiv.org/abs/2612.25177)

    论文提出GradeDescent方法，通过逐级移除预训练模型的数学能力发现：面向学生的教育任务表现与模型数学能力的相关性主要在数据稀缺时显著，充分微调后各模型表现趋同，表明教育任务所需的技能与数学解题能力不同。

    

    大语言模型（LLM）越来越多地被用作数学教育任务的基础模型，然而其数学能力在下游教育任务表现中所起的作用仍不明确。我们提出了GradeDescent方法，通过从预训练模型中逐步移除特定年级水平的数学能力来直接研究这一关系，从而产生一系列具有相同架构和预训练过程的年级水平模型。在三项面向学生的下游任务（知识追踪、答案评分和学生模拟）中，数学能力通常与零样本表现相关，但主要在任务数据稀缺时才显得重要：数学能力较低的模型需要多2.5倍的数据才能匹配数学能力较高的模型的表现。经过充分微调后，所有年级水平的模型均能收敛，且无法恢复被移除的数学能力。这些结果表明，面向学生的任务需要与解决数学问题不同的技能集合。

    arXiv:2612.25177v1 Announce Type: new  Abstract: Large language models (LLMs) increasingly serve as base models for math educational tasks, yet the role of their math ability in downstream educational task performance remains unclear. We introduce GradeDescent, which directly studies this relationship by progressively removing grade-level math ability from a pre-trained model, producing a series of grade-level models that have shared architecture and pretraining. Across three downstream student-facing tasks, knowledge tracing, answer scoring and student simulation, math ability generally correlates with zero-shot performance but matters primarily when task data is scarce: lower math ability models require 2.5\times more data to match higher math ability models. With sufficient finetuning, all grade-level models converge without recovering the removed math ability. These results show that student-facing tasks require a different set of skills than solving math problems, so an LLM's math
    
[^225]: 沉默的建构者：人设提示的大语言模型使少数群体人口与社会苦难隐形

    Architect of Silence: Persona-prompted Large Language Models Make Minority Population and Social Suffering Invisible

    [https://arxiv.org/abs/2612.25166](https://arxiv.org/abs/2612.25166)

    研究发现，人设提示的大语言模型在模拟人口时无法充分代表少数群体身份及其社会苦难，使这些群体在社会科学模拟中“隐形”。

    

    本研究旨在定量考察基于人设（persona）提示的大语言模型（LLM）能否以及在多大程度上表征少数群体身份并模拟人群的生活经历，包括童年不良经历、近期生活事件以及与健康相关的状况。我们向四个大语言模型（Llama 3.3 70B Instruct、GPT-6 Astra、Claude Opus 5 和 Gemini 3.8 Flash）提供了来自 Nemotron-Personas-Korea（NPK）数据集的人设信息，包括社会人口学属性和非结构化叙述。随后我们提出了31个问题，其中大部分取自韩国的全国性调查。从100万个NPK人设中，为主要模型Llama 3.3随机抽取了10,000个样本，其余三个模型使用了其中1,000个子集。LLM生成的回答与（1）人口普查数据比较以评估少数群体的代表性，以及（2）全国代表性数据集比较以评估生活经历的再现。

    arXiv:2612.25166v1 Announce Type: cross  Abstract: This study aimed to quantitatively examine whether and to what extent persona-prompted large language models (LLMs) can represent minority identities and simulate the life experiences of a human population, including adverse childhood experiences, recent life events, and health-related conditions.   We provided four LLMs (Llama 3.3 70B Instruct, GPT-6 Astra, Claude Opus 5, and Gemini 3.8 Flash) with persona information, comprising sociodemographic attributes and unstructured narratives, drawn from the Nemotron-Personas-Korea (NPK) dataset. We then asked 31 questions, mostly adopted from national surveys of South Korea. From 1 million NPK personas, 10,000 were randomly sampled for the primary model, Llama 3.3, and a subset of 1,000 was used for the other three models. LLM-generated responses were compared (1) with the Census for the representation of minority groups, and (2) with nationally representative datasets for life experiences a
    
[^226]: 面向临床预测的智能体大语言模型校准

    Calibrating Agentic LLMs for Clinical Prediction

    [https://arxiv.org/abs/2612.25160](https://arxiv.org/abs/2612.25160)

    提出C²Align框架，通过条件性理论分析并协同对齐任务同质LLM智能体集成与工具增强智能体两个互补分支，在保持甚至提升判别性能的同时，显著优化智能体大语言模型在临床预测中的校准性能。

    

    智能体大语言模型（LLMs）在利用真实世界临床数据进行临床预测方面展现出巨大前景。然而，近期研究主要考察的是其判别性能，其校准性能（即预测概率是否能准确反映绝对临床风险）在很大程度上仍属未知。这一空白限制了此类模型在高风险医疗场景中的应用，而在这些场景中，校准良好的风险估计对于指导治疗和预防决策至关重要。在本工作中，我们对智能体LLM架构、任务知识和工具使用如何影响临床预测中的校准性能进行了条件性理论分析。基于这些分析，我们提出了 C²Align——一个兼顾校准与临床对齐的框架，在保持甚至提升判别性能的同时优化校准。C²Align 对齐两个互补的智能体分支：一个由任务同质的 LLM 智能体组成的集成，以及一组……

    arXiv:2612.25160v1 Announce Type: new  Abstract: Agentic Large Language Models (LLMs) show great promise in clinical prediction using real-world clinical data. While recent studies have primarily examined their discrimination performance, their calibration performance (that is, whether predicted probabilities accurately reflect absolute clinical risk) remains largely unknown. This gap limits their use in high-stakes medical settings, where well-calibrated risk estimates are essential for guiding treatment and prevention decision-making. In this work, we provide conditional theoretical analyses of how agentic LLM architectures, task knowledge, and tool use affect calibration performance in clinical prediction. Motivated by these analyses, we propose $C^2$Align, a Calibrated and Clinically Aligned framework, to optimize calibration while maintaining or even improving discrimination. $C^2$Align aligns two complementary agent branches: an ensemble of task-homogeneous LLM agents and a set o
    
[^227]: RSIGraph：用于可扩展图推理的递归自我改进规划器

    RSIGraph: A Recursively Self-Improving Planner for Scalable Graph Reasoning

    [https://arxiv.org/abs/2612.25152](https://arxiv.org/abs/2612.25152)

    该论文提出RSIGraph，一个通过执行反馈递归自我改进图划分技能的规划器，使多智能体分治策略能够适应不同图拓扑和查询，从而实现可扩展的图推理。

    

    大型语言模型（LLMs）在数学推理方面已经展现出强大的能力，然而图算法任务仍然具有挑战性，尤其是随着图的规模和拓扑复杂度的增加。一种自然的做法是将图划分为子图，并将由此产生的推理子任务分配给多智能体系统。然而，这种分治策略的有效性关键取决于图划分和任务分解。推理所需的结构信息会随着图拓扑和查询内容的变化而变化，这使得单一的固定分解策略难以适应多样化的任务。为了应对这一挑战，我们提出了RSIGraph，一个通过执行反馈来不断改进图划分相关显式智能体技能的递归自我改进规划器。具体而言，该规划器生成任务感知的划分方案，将原始问题分解为子图特定的子问题，并进行分配

    arXiv:2612.25152v1 Announce Type: new  Abstract: Large language models (LLMs) have demonstrated strong capabilities in mathematical reasoning, yet graph algorithmic tasks remain challenging, particularly as graph size and topological complexity increase. A natural approach is to partition a graph into subgraphs and distribute the resulting reasoning subtasks across a multi-agent system. However, the effectiveness of this divide-and-conquer strategy depends critically on graph partitioning and task decomposition. The structural information needed for reasoning varies with both the graph topology and the query, making a single fixed decomposition strategy poorly suited to diverse tasks. To address this challenge, we propose RSIGraph, a recursively self-improving planner that refines explicit agent skills for graph partitioning through execution feedback. Specifically, the planner produces task-aware partitions, decomposes the original problem into subgraph-specific questions, and assigns
    
[^228]: 记忆赋能的AI智能体在生物医学科学中实现持续改进

    Memory-Enabled AI Agents Achieve Continual Improvement in Biomedical Science

    [https://arxiv.org/abs/2612.24873](https://arxiv.org/abs/2612.24873)

    该论文提出了DiME（蒸馏记忆进化）智能体这一新型自我改进AI智能体，通过配备随经验不断进化和蒸馏的外部记忆，使智能体能够在反馈缺失、嘈杂或延迟的生物医学科学中从自身经验中持续积累能力并实现不断改进。

    

    科学研究是一项累积性的事业，每一次研究都会产生方法论知识，这些知识应当为下一次研究提供指导。然而，当前的AI科学智能体在很大程度上每次研究都是从零开始，从自身经验中可靠积累能力的能力有限。这一挑战在生物医学科学中尤为突出，因为在该领域中反馈往往缺失、嘈杂或延迟，而且看似合理的分析决策可能只有通过后续的独立验证或实验验证才能被证明是错误的。因此，智能体必须在尚不知道经验是否正确之前就决定保留哪些经验。本文介绍了一类新型的自我改进AI智能体，我们将其称为DiME（蒸馏记忆进化，Distilled Memory Evolution）智能体。DiME智能体配备了一个与固定语言模型相耦合的外部记忆，该外部记忆通过经验不断进化和蒸馏，从而使智能体能够持续提升能力。

    arXiv:2612.24873v1 Announce Type: new  Abstract: Scientific research is a cumulative endeavour, each investigation generating methodological knowledge that should inform the next. However, current AI scientific agents largely start each investigation from scratch and have limited ability to reliably accumulate capability from their own experience. This challenge is particularly prominent in biomedical science, where feedback is often missing, noisy or delayed, and where apparently plausible analytical decisions may only be shown to be incorrect through later independent or experimental validation. An agent must therefore decide what to keep from its experience before knowing whether it was correct. Here we introduce a new class of self-improving AI agent, which we call DiME (Distilled Memory Evolution) agents. DiME agents come equipped with an external memory coupled with a fixed language model. The external memory continually evolves and is distilled through experience enabling the ag
    
[^229]: Akvan：一个没有“关闭开关”的AI蠕虫——而且也没有找到开关的明确方法

    Akvan: An AI Worm with no Off Switch --- and No Clear Way to Find One

    [https://arxiv.org/abs/2612.24445](https://arxiv.org/abs/2612.24445)

    论文提出了基于LLM的蠕虫Akvan，它通过分布式部署于低成本物联网设备、具备容错性和自我改进能力，消除了终止开关、集中式推理等传统安全依赖，证明这些结构性安全假设不应被信赖。

    

    随着大语言模型（LLM）变得越来越强大和自主，网络威胁正在从人类辅助攻击演变为自主的沙箱逃逸、现实世界的入侵，甚至是自我复制的LLM驱动蠕虫。针对此类蠕虫的研究仍处于起步阶段，现有的攻击演示揭示了被认为能够提供安全性的结构性依赖，包括终止失控代理的能力（即“终止开关”）、集中式推理基础设施、强大的计算资源以及受限的漏洞利用能力。在这项工作中，我们提出了Akvan，一种基于LLM的蠕虫，它消除了这些依赖关系，以证明这些依赖不应被信任依赖。具体而言，Akvan：(i) 分布在众多低成本物联网设备上，确保没有任何单一设备是不可或缺的；(ii) 具备容错性，即使大部分被感染的设备被清除后仍能继续运行；(iii) 具备自我改进能力，能够生成新的漏洞利用……

    arXiv:2612.24445v1 Announce Type: cross  Abstract: As LLMs become more capable and autonomous, cyber threats are evolving beyond human-assisted attacks to autonomous sandbox escapes, real-world compromises, and even self-replicating LLM-powered worms. Research on such worms is still in its infancy, and existing attack demonstrations reveal structural dependencies that are believed to provide security, including the ability to terminate uncontrolled agents (kill switch), centralized inference infrastructure, powerful computing resources, and constrained exploitation capabilities.   In this work, we introduce Akvan, an LLM-based worm that eliminates these dependencies to demonstrate that they should not be relied upon. In particular, Akvan is (i) distributed across many low-cost IoT devices, ensuring that no single device is indispensable; (ii) fault-tolerant, continuing to operate even after large fractions of its infected population are removed; (iii) self-improving, generating new exp
    
[^230]: 一个用于评估人工智能在科学中应用的数学框架

    A mathematical framework to evaluate Artificial Intelligence in science

    [https://arxiv.org/abs/2612.23914](https://arxiv.org/abs/2612.23914)

    本文提出了一个数学框架，通过科学依据的输入变换来评估AI预测模型是否与底层现象的科学性质一致，从而超越单纯依赖预测准确性的传统评估标准。

    

    预测准确性是评估科学应用中人工智能模型的标准准则。然而，对观测数据的准确预测并不一定意味着与底层现象的科学性质相一致。我们开发了一个数学框架，用于评估预测概率律对具有科学依据的输入变换的响应。该框架将概率测度之间的差异与关于预期保持或改变底层现象的变换的先验信息相结合。我们研究了这些差异的性质，并建立了在何种条件下预测分布的可观测变化能够给出它们与底层条件律之间偏差的界限。我们首先将该框架应用于概率律已知且具有封闭形式的Galton板（高尔顿板）模型，随后考虑了一个生物学问题，该问题涉及……（摘要原文在此处被截断）

    arXiv:2612.23914v1 Announce Type: new  Abstract: Predictive accuracy is a standard criterion for evaluating artificial intelligence models in scientific applications. However, accurate predictions on observed data do not necessarily imply consistency with the scientific properties of the underlying phenomenon. We develop a mathematical framework for assessing the response of predictive probability laws to scientifically informed input transformations. The framework combines discrepancies between probability measures with prior information on transformations expected to preserve or alter the underlying phenomenon. We investigate the properties of these discrepancies and establish conditions under which observable changes in predictive distributions yield bounds on their deviation from the underlying conditional laws. We first apply the framework to Galton-board models, for which the probability law is known and has a closed form. We then consider a biological problem, which concerns int
    
[^231]: Hinge：从压缩边界学习高效的长时程软件智能体

    Hinge: Learning Efficient Long-Horizon Software Agents from Compaction Boundaries

    [https://arxiv.org/abs/2612.23859](https://arxiv.org/abs/2612.23859)

    提出 Hinge 方法，将上下文压缩边界作为自然比较点，通过从共享的压缩前历史采样替代性续传来分离历史信用与后续决策信用，从而训练出在多个软件工程基准上表现更优且更高效的长时程智能体。

    

    长时程软件工程智能体依赖上下文压缩来在有限的上下文窗口之外继续运行。然而，稀疏的终端奖励会将压缩前的历史与后续决策混为一谈，导致结果与效率的信用难以定位。现有的基于评论家和轨迹级的方法要么间接估计长程信用，要么将相同的粗粒度信号分配给影响各异的决策。我们提出了 Hinge，它将压缩边界视为自然的比较点。通过从共享的压缩前历史中采样替代性续传，Hinge 能够区分累积历史的信用与后续决策的信用，并将效率反馈定位到被比较的具体行为上。使用 Qwen3.5-9B 模型和 64k 工作上下文，Hinge 在 SWE-rebench、SWE-bench Verified 和 SWE-bench Multilingual 上分别取得了 37.66%、52.40% 和 36.80% 的成功率，优于 Compact 基线。

    arXiv:2612.23859v1 Announce Type: new  Abstract: Long-horizon software engineering agents rely on context compaction to continue beyond a bounded context. However, sparse terminal rewards conflate pre-compaction history with subsequent decisions, making outcome and efficiency credit difficult to localize. Existing critic-based and trajectory-level approaches either estimate long-range credit indirectly or assign the same coarse signal across decisions with different effects. We introduce Hinge, which treats compaction boundaries as natural comparison points. By sampling alternative continuations from a shared pre-compaction history, Hinge distinguishes credit for the accumulated history from credit for subsequent decisions and localizes efficiency feedback to the behavior being compared. With Qwen3.5-9B and a 64k working context, Hinge achieves success rates of 37.66%, 52.40%, and 36.80% on SWE-rebench, SWE-bench Verified, and SWE-bench Multilingual, respectively, outperforming Compact
    
[^232]: Lumo-2-PT：对 Lumo-2 进行后训练以实现细粒度语言控制

    Lumo-2-PT: Post-Training Lumo-2 for Fine-Grained Language Control

    [https://arxiv.org/abs/2612.23741](https://arxiv.org/abs/2612.23741)

    该论文提出了 Lumo-2-PT，一种通过将动词短语作为动作类型标签并结合多臂老虎机采样策略进行后训练的视觉-语言-动作策略，能够一次一个动作地遵循细粒度自然语言操作指令，同时缓解灾难性遗忘问题。

    

    我们提出了 Lumo-2-PT（PT 代表后训练），这是一种视觉-语言-动作（VLA）策略，能够一次一个动作地遵循细粒度的操作指令。人类可以用细粒度的自然语言指定下一个动作中使用的夹爪、目标物体和目的地，例如“使用左夹爪将持有的黑色罐子放在黑色储物架中间层的右侧”。此外，大型语言模型（LLM）规划器也可以使用相同的界面向机器人下达更长的任务指令。对 VLA 进行后训练以使其可靠地遵循此类指令是具有挑战性的：在汇集的演示数据上进行微调可能会提升某一项技能，同时导致之前学会的抓取技能被遗忘。为了解决这些困难，我们在 Astibot S1 上进行了 356 小时的遥操作演示，并使用动词和动词短语作为每个单独动作的动作类型标签。一种多臂老虎机算法根据每个动作类型的表现来调整这 15 种动作类型的采样概率。

    arXiv:2612.23741v1 Announce Type: cross  Abstract: We present Lumo-2-PT (PT stands for post-training), a vision-language-action (VLA) policy that follows fine-grained manipulation instructions one movement at a time. A human can specify the gripper, object and destination for the next movement in fine-grained natural language, e.g., "Use the left gripper to place the held black can on the right side of the middle layer of the black storage rack." Moreover, a large language model (LLM) planner can use the same interface to direct the robot over a longer task. Post-training a VLA to follow such instructions reliably is challenging. Fine-tuning on pooled demonstrations can improve one skill while a previously learned grasp gets forgotten. To address these difficulties, we use verbs and verb phrases as action-type labels for individual movements in 356 hours of teleoperated demonstrations on the Astribot S1. A bandit adjusts the sampling probability of each of 15 action-types based on its 
    
[^233]: Saturn：面向物理系统的前沿时间序列基础模型

    Saturn: the frontier time-series foundation model for physical systems

    [https://arxiv.org/abs/2612.23735](https://arxiv.org/abs/2612.23735)

    该论文推出了面向物理系统的CAFE基准，首次在46个公开数据集上统一评估时间序列基础模型的冻结表示对运行工况识别、漂移检测与事件预测三类问题的编码能力，并发布了前沿物理系统时间序列基础模型Saturn。

    

    地球上没有任何数据源比工厂产生的数据更多——比所有每日YouTube上传内容加起来还要多一万倍——记录这些数据是为了回答来自物理系统的三个重要问题：系统当前处于哪种运行工况、是否正在偏离正常运行、以及是否即将发生事件。大多数时间序列基准测试评估的是数值预测能力，奖励的是适合金融、零售和网络流量的统计外推，而非捕捉支配制造、机器人和能源基础设施的真实物理动态。少数其他基准虽涵盖这三个问题，但每次只针对其中一个，从未将其结合起来。本文提出的CAFE基准填补了这一空白：在来自46个现有公开数据集的传感器轨迹上，通过模型冻结表示编码回答这三个问题所需的系统动态的程度来对其进行评判。现有的时间序列基础模型并不能为……学习更好的状态表示（原文摘要在此处截断）

    arXiv:2612.23735v1 Announce Type: cross  Abstract: No source on Earth produces more data than factories, 10,000 times more than all daily YouTube uploads combined, recorded to answer three important questions from a physical system: which operational regime it is in, whether it is drifting from nominal operation, and whether an event is coming. Most time-series benchmarks score value forecasting, rewarding statistical extrapolation suited to finance, retail, and web traffic rather than capturing the real physical dynamics that govern manufacturing, robotics, and energy infrastructure. A few others cover these three questions, but always one at a time, never together.   The CAFE benchmark presented in this work closes this gap. Across sensor traces from 46 existing public datasets, a model's frozen representation is judged on how well it encodes the system dynamics needed to answer all three questions.   Existing time-series foundation models do not learn better state representation for
    
[^234]: 面向推理时越狱防御的多模态权威路由

    Multimodal Authority Routing for Inference-Time Jailbreak Defense

    [https://arxiv.org/abs/2612.23209](https://arxiv.org/abs/2612.23209)

    该论文的核心贡献是提出“权威路由”机制，在推理时判断多模态视觉内容应被当作证据解读还是作为指令执行，从而阻断图像携带的不安全指令引发的权威转移，实现对多模态越狱攻击的防御。

    

    arXiv:2612.23209v1 公告类型：cross。摘要：内容警告：本文讨论多模态越狱攻击并报告安全评估指标。多模态大语言模型（MLLM）继承了语言模型的安全机制，但视觉输入引入了一种额外的失效模式：图像可以通过场景文本、排版式提示或类OCR载荷携带不安全指令。在普通的视觉语言模型（VLM）任务中，视觉内容充当识别、描述或问答的上下文；而在多模态越狱攻击中，视觉内容可能转变为模型所执行的指令源。现有防御方法通过输入变换、安全提示、安全微调或推理时干预来缓解多模态越狱，然而多模态内容所扮演的角色——即它应当被解释为证据，还是被当作指令加以遵循——作为一个内部控制信号仍未得到充分研究。我们将这种从“读取”到“执行”的转变称为权威转移。

    arXiv:2612.23209v1 Announce Type: cross  Abstract: Content Warning: this paper discusses multimodal jailbreak attacks and reports safety evaluation metrics. Multimodal large language models (MLLMs) inherit language-model safety mechanisms, but visual inputs introduce an additional failure mode: images can carry unsafe instructions through scene text, typographic prompts, or OCR-like payloads. In ordinary VLM tasks, visual content may serve as context for recognition, description, or question answering; in multimodal jailbreaks, the visual content can shift into an instruction source that the model executes. Existing defenses mitigate multimodal jailbreaks through input transformation, safety prompting, safety tuning, or inference-time intervention, while the role of multimodal content -- whether it should be interpreted as evidence or followed as an instruction -- remains underexplored as an internal control signal. We refer to this read-to-execute shift as authority transfer. Motivate
    
[^235]: B-PAC：无需实数训练千万级逻辑门

    B-PAC: Training Ten Million Logic Gates Without Real Numbers

    [https://arxiv.org/abs/2612.23184](https://arxiv.org/abs/2612.23184)

    B-PAC提出了一种无需浮点权重的纯离散{0,1}训练方法，通过布尔传播、候选编辑评分与整合机制，首次将可训练的逻辑门网络规模扩展到一千万门级别。

    

    逻辑门网络在推理时通过无乘法的位运算可以高速运行，但其训练通常依赖于浮点优化。连续松弛方法在百万门规模下可能需要数十GB的内存，而许多现有的离散{0, 1}方法要么仅使用单一的门原语，要么只在几千个门的电路上得到验证。我们提出了B-PAC（布尔传播、累积与整合），一种直接在{0, 1}中学习门函数和线路连接、无需浮点权重的方法。每一步传播精确的位翻转效应（在汇聚路径上保留共同翻转，并在单线主干上简化为O(D)的反向AND扫描），通过四个真值表桶以闭式形式对候选编辑进行评分，并在固定的保留集上整合编辑。

    arXiv:2612.23184v1 Announce Type: cross  Abstract: Logic gate networks run fast at inference with multiplier-free bitwise operations, yet training them typically relies on floating-point optimization. Continuous relaxations can require tens of gigabytes of memory at million-gate scale, whereas many existing discrete $\{0, 1\}$ methods either use a single gate primitive or have been demonstrated only on circuits with a few thousand gates. We present \textbf{\method}\anon{\codefootnote}{} (\textbf{B}oolean \textbf{P}ropagation, \textbf{A}ccumulation, and \textbf{C}onsolidation), a method that learns gate functions and wire connections directly in $\{0, 1\}$ without floating-point weights. Each step propagates exact bit-flip effects (preserving co-flips across reconvergent paths and reducing to an $O(D)$ reverse \texttt{AND} sweep on single-wire spines), scores candidate edits in closed form from four truth-table buckets, and consolidates edits on a fixed holdout split. Using scalar loss 
    
[^236]: 思维链依赖性并不能保证可监控性

    Chain-of-Thought Reliance does not Guarantee Monitorability

    [https://arxiv.org/abs/2612.22997](https://arxiv.org/abs/2612.22997)

    本文首次系统实证研究发现，提高任务难度和思维链依赖性并不能保证模型的可监控性，在某些情况下甚至会使其降低多达30个百分点。

    

    思维链可监控性是指监控者能够判断模型是否正在采取不良行为的能力。该领域一个普遍的假设是：模型在处理困难任务时更易于被监控。因为仅仅提高任务难度会增加模型对思维链的依赖，而这反过来使思维链更可被监控——因为此时思维链无法被用于事后合理化。我们发现这种乐观的观点在实践中往往并不成立。本文首次对可监控性如何随任务难度和思维链依赖性变化进行了系统的实证研究。在基于提示的可监控性评估中（即监控模型是否使用了带有偏置性的输入特征），增加思维链依赖性并不能提高可监控性，甚至可能使其降低多达30个百分点。在某些设置中，这种下降与模型为更困难的任务生成更长的思维链相关；针对此，我们提出了一个简单的截断启发式方法。

    arXiv:2612.22997v1 Announce Type: new  Abstract: A prevailing hypothesis in chain-of-thought (CoT) monitorability, the ability of a monitor to determine whether a model is taking an undesirable action, is that models are more monitorable when working on difficult tasks. Simply increasing task difficulty increases a model's reliance on its CoT, which in turn makes the CoT more monitorable because it cannot be used for post-hoc rationalization. We find that this optimistic view often does not play out in practice. This paper presents the first systematic, empirical study of how monitorability varies with task difficulty and CoT reliance. In hint-based monitorability evaluations, which monitor for a model's usage of a biasing input feature, increasing CoT reliance does not improve monitorability, and can even reduce it by up to 30 percentage points. In some settings, this decrease is correlated with models generating longer CoTs for more difficult tasks; we propose a simple truncation heu
    
[^237]: 超越完成任务本身：解耦智能体的任务成果与其感知和行动方式

    Beyond Getting It Done: Decoupling What Agents Achieve from How They See and Act

    [https://arxiv.org/abs/2612.22981](https://arxiv.org/abs/2612.22981)

    ScreenPlay基准通过在截图GUI界面与文本符号界面上运行相同的游戏任务，证明智能体的任务求解能力与界面交互能力可以解耦——更换界面会改变模型表现的排名。

    

    任务完成与基于视觉的界面控制是计算机使用智能体相关但不同的两个目标。当智能体在计算机任务上失败时，仅凭结果无法判断困难究竟在于求解任务本身还是在于与界面的交互。我们提出了ScreenPlay基准，包含来自六个原生开源游戏项目的90个任务，采用截图观察、键盘鼠标控制以及原生结果验证。对于其中45个任务，我们在保持初始场景、游戏规则和目标不变的前提下，额外提供了自然语言状态和有界符号动作。在五个被评估的模型中，改变界面会改变获胜者——尽管每个模型都有所提升。在45个配对任务上，GPT-6 Sol以84.4%的成绩领先GUI执行，但其提升后的文本得分86.7%在五个模型中排名最后；DeepSeek V4.1 Flash则从75.6%提升至95.6%，在文本模式中处于领先。这些整体提升也掩盖了……（原文摘要在此处截断）

    arXiv:2612.22981v1 Announce Type: new  Abstract: Task completion and visually grounded interface control are related but distinct objectives for computer-use agents. When an agent fails a computer task, the outcome alone does not reveal whether the difficulty lies in solving the task or interacting with its interface. We introduce ScreenPlay, a benchmark of 90 tasks from six native open-source game projects, with screenshot observations, keyboard-and-mouse control, and native outcome verification. For 45 tasks, we additionally provide natural-language states and bounded symbolic actions while preserving the initial scenarios, game rules, and goals. Across five evaluated models, changing the interface changes the winner---even though every model improves. On the 45 paired tasks, GPT-6 Sol leads GUI execution at 84.4\%, yet its improved text score of 86.7\% ranks last among the five models; DeepSeek V4.1 Flash rises from 75.6\% to lead in text at 95.6\%. These aggregate gains also concea
    
[^238]: 遗忘在 Actor-Critic 中存在于何处？持续强化学习中的组件级诊断与针对性保护

    Where Does Forgetting Live in Actor-Critic? Component-Wise Diagnosis and Targeted Protection in Continual Reinforcement Learning

    [https://arxiv.org/abs/2612.22921](https://arxiv.org/abs/2612.22921)

    该论文通过组件级诊断发现持续强化学习中actor-critic智能体的遗忘并非均匀分布（价值网络值误差最先上升、策略分歧随后出现、共享表示仍保留旧任务信息），并提出COMPASS方法实现组件级的针对性保护。

    

    按顺序学习任务的强化学习智能体往往会覆盖之前学到的内容。大多数现有方法通过预先决定保护什么来防止遗忘，例如同等保护每个权重或仅保护策略网络。然而，这种固定的选择是否与智能体实际遗忘的方式相匹配，却很少被检验过。为了探究这一点，我们在持续训练过程中探测了 actor-critic 智能体的策略网络、价值网络和共享编码器。我们发现遗忘远非均匀分布：价值网络的值误差最先上升，策略的分歧随之而来，而共享表示在任务性能已经崩溃后仍然编码着过去任务的信息。然而，当将相同的保护预算一次分配给某一个组件时，保护策略网络最能保留过去任务的性能，而保护价值网络保留得最少。基于这些发现，我们提出了 COMPASS（Component-wise Protection Assignment，组件级保护分配），在训练过程中……

    arXiv:2612.22921v1 Announce Type: cross  Abstract: Reinforcement learning agents that learn tasks in sequence tend to overwrite what they learned before. Most existing methods prevent this by deciding in advance what to protect, such as every weight equally or only the actor. However, whether such a fixed choice matches how the agent is actually forgetting has rarely been examined. To examine this, we probe the actor, the critic, and the shared encoder of actor-critic agents throughout continual training. We find that forgetting is far from uniform. The critic's value error rises first, the policy's divergence follows, and the shared representation still encodes past-task information after task performance has collapsed. Yet when the same protection budget is placed on one component at a time, protecting the actor preserves past-task performance and protecting the critic preserves the least. Guided by these findings, we introduce COMPASS (Component-wise Protection Assignment). During t
    
[^239]: CMO-Bench：衡量AI智能体在数字营销活动全生命周期中的营销判断力

    CMO-Bench: Measuring Marketing Judgment of AI Agents Across the Digital Campaign Lifecycle

    [https://arxiv.org/abs/2612.22656](https://arxiv.org/abs/2612.22656)

    CMO-Bench是一个由资深营销从业者开发、基于IAB认证的基准测试，通过覆盖数字营销活动全生命周期的160个任务和3,352个证据锚定的二元比较，评估AI智能体在预算、渠道和合规等多重耦合约束下的真实营销决策判断力。

    

    前沿AI智能体在编程和推理基准测试中表现强劲，然而这些进展并未能在数字营销等具有重大经济影响的工作流程中带来可靠的决策能力。我们认为这种脱节反映了一个核心的评估缺口：现有基准测试奖励的是封闭式答案或表面上的文件完成，而非在预算、渠道和合规等相互耦合的约束下所需的专业判断。本文提出了CMO-Bench，这是一个旨在评估AI智能体在数字营销活动全生命周期中的决策时营销判断力的基准。该基准由资深营销从业者共同开发，并以IAB数字媒体购买与规划认证为基础，将160个任务组织在六个工作领域和三个营销活动阶段之中。任务将智能体置于经过脱敏处理的离线工作空间中，事后的真实结果被封存，而评估则将文件交付关卡与3,352个证据锚定的二元比较解耦……

    arXiv:2612.22656v1 Announce Type: new  Abstract: Frontier AI agents perform strongly on coding and reasoning benchmarks, yet these advances have not produced reliable decision-making in economically consequential workflows such as digital marketing. We argue that this disconnect reflects a core evaluation gap: existing benchmarks reward closed-form answers or surface file completion rather than professional judgment under coupled budget, channel and compliance constraints. This paper introduces CMO-Bench, a benchmark designed to evaluate AI agents on decision-time marketing judgment across the full digital campaign lifecycle. Developed with senior marketing practitioners and grounded in the IAB Digital Media Buying and Planning Certification, CMO-Bench organizes 160 tasks across six work domains and three campaign stages. Tasks place agents in sanitized offline workspaces with post-hoc outcomes sealed out, while evaluation decouples file-delivery gates from 3,352 evidence-anchored bina
    
[^240]: 低资源语言多轮指令遵循中的多语言能力评估

    Evaluation of Multilingual Competence in Multi-Turn Instruction Following for Low-Resource Languages

    [https://arxiv.org/abs/2612.22364](https://arxiv.org/abs/2612.22364)

    该研究构建了斯瓦希里语、卢干达语和基尼亚卢旺达语的多轮指令遵循基准测试，揭示了开源大模型在非洲低资源语言上存在显著的性能差距，且单纯扩大模型规模对提升低资源语言表现的效果非常有限。

    

    多轮指令遵循基准测试主要以英语进行评估，导致大型语言模型在许多非洲语言中的行为尚未得到充分检验。我们构建了80个双轮MT-Bench题目的斯瓦希里语、卢干达语和基尼亚卢旺达语平行版本，并将一个专有生成模型与两个开源权重的Qwen2.5模型进行比较。我们使用单个LLM评判者对2,560条题目-轮次回复进行评分。专有模型在四种语言中的平均得分为8.58-8.99，而Qwen模型在英语中的得分为5.79-6.35，在三种非洲语言中的得分仅为1.18-2.71，表明存在显著的跨语言差距。将Qwen模型规模从7B增加到14B，在英语中平均得分提高0.56，在斯瓦希里语中提高0.47，但在卢干达语和基尼亚卢旺达语中仅提高0.05和0.06。

    arXiv:2612.22364v1 Announce Type: cross  Abstract: Multi-turn instruction-following benchmarks are predominantly evaluated in English, leaving large language model behavior in many African languages insufficiently examined. We build parallel Swahili, Luganda, and Kinyarwanda versions of 80 two-turn MT-Bench items and compare one proprietary generator with two open-weight Qwen2.5 models. We score 2,560 item-turn responses using a single LLM judge. The proprietary model attains mean scores of 8.58-8.99 across the four languages, while the Qwen models score 5.79-6.35 in English and 1.18-2.71 across the three African languages, indicating a substantial cross-lingual gap. Increasing Qwen model size from 7B to 14B improves mean scores by 0.56 in English and 0.47 in Swahili, but by only 0.05 in Luganda and 0.06 in Kinyarwanda.
    
[^241]: 编码即解码：从嵌入模型到可扩展的知识图谱基础模型

    Encode to Decode: Scalable Knowledge Graph Foundation Models from Embedding Models

    [https://arxiv.org/abs/2612.22051](https://arxiv.org/abs/2612.22051)

    本文提出首个面向超关系知识图谱的生成式表示学习方法MUZE，通过掩码离散扩散技术引入“事实生成”新任务，能够从任意掩码的查询中补全或从零生成完整事实。

    

    超关系知识图谱（HKG）能够有效表示复杂的事实。虽然在HKG中推断新知识是一个关键问题，但当前方法将其简化为简单的链接预测，假设事实中几乎所有实体和关系都是已知的，仅需填补单个空缺。然而，这种受限的假设在现实场景中可能并不成立，因为事实的多个甚至全部组成部分可能同时缺失。为了弥合这一差距，我们引入了一个名为“事实生成”的任务：从任意掩码的查询中生成有效的超关系事实，即补全部分观察到的事实或从零开始生成事实。我们提出了MUZE，这是首个针对HKG的生成式表示学习方法，它通过掩码离散扩散技术，学习在局部事实组件和HKG全局结构的条件下建模缺失组件的概率分布。

    arXiv:2612.22051v1 Announce Type: cross  Abstract: Hyper-relational knowledge graphs (HKGs) effectively represent complex facts. While inferring new knowledge in HKGs is a critical problem, current methods cast it as a simple link prediction, assuming that nearly all entities and relations within a fact are known, leaving only a single blank to be filled. However, this restricted assumption may not hold in real-world scenarios in which multiple, or even all, constituent components of a fact may be missing simultaneously. To bridge this gap, we introduce a task called fact generation: generating a valid hyper-relational fact from an arbitrarily masked query, i.e., completing a partially observed fact or generating a fact from scratch. We propose MUZE, the first generative representation learning method for HKGs that learns to model the probability distributions of missing components conditioned on the local fact components and global structure of HKGs via a masked discrete diffusion. MU
    
[^242]: AstraForge：通过高效权重空间编程实现持续学习能力的演化

    AstraForge: Continual Learning Capability Evolution by Efficient Weight Space Programming

    [https://arxiv.org/abs/2612.21586](https://arxiv.org/abs/2612.21586)

    提出无梯度框架AstraForge，通过规范驱动的权重构建与行为引导的迭代权重修复，使LLM能够从经验中持续改进跨任务共享的神经控制策略，且不会损害其他任务性能。

    

    权重空间编程使大型语言模型（LLM）能够直接根据任务规范编写神经控制策略的权重。然而，一次性合成留下了如何从经验中改进共享策略的难题，因为改进某一任务的权重编辑可能会损害其他任务上的性能。为了应对这一挑战，我们提出了AstraForge，这是一个无梯度框架，将规范驱动的权重构建与行为引导的迭代权重修复相结合。具体来说，LLM首先在不观察任何回放数据的情况下，根据任务描述和环境代码构建一个紧凑的共享策略。然后在每一轮修复中，它检查每个任务的一个回合，并测试候选权重编辑如何改变策略在记录观测上的输出。只有当编辑在固定初始条件集合上提高了跨任务的平均得分时，我们才保留该编辑。最后，策略在无需LLM参与的情况下自主执行。在实验中，我们的方法提升（摘要此处截断）

    arXiv:2612.21586v1 Announce Type: new  Abstract: Weight-space programming enables large language models (LLMs) to write the weights of neural control policies directly from task specifications. However, one-shot synthesis leaves open how to refine a shared policy from experience, as weight edits that improve one task can impair performance on others. To address this challenge, we propose AstraForge, a gradient-free framework that combines Specification-Driven Weight Construction with Behavior-Guided Iterative Weight Repair. Specifically, the LLM first constructs a compact shared policy from task descriptions and environment code without observing any rollouts. Then in each repair round, it examines one episode per task and tests how candidate weight edits change the policy's outputs on recorded observations. We retain an edit only if it raises the mean score across tasks on a fixed set of initial conditions. Finally, the policy acts without the LLM. In the experiments, our method raise
    
[^243]: AIRun（预印本）：一个面向故障驱动式 MCP 工具演进的生产级框架

    Preprint Open AIRun: A Production Framework for Failure-Driven MCP Tool Evolution

    [https://arxiv.org/abs/2612.21382](https://arxiv.org/abs/2612.21382)

    AIRun 是一个服务 eBay 消息基础设施的生产级 MCP 服务器，基于六个月运营经验提炼出“插桩—观察—诊断—修复—验证”的可复用故障驱动工程闭环，以针对 LLM 智能体调用工具时的特有失败模式持续演进 MCP 工具设计。

    

    AIRun 是一个生产环境中的数据访问服务器，它通过模型上下文协议（MCP）暴露 eBay 消息基础设施的可观测性能力，供一个由值班工程师使用的、基于大语言模型（LLM）的事故调查智能体调用。我们报告了构建与运营 AIRun 六个月的生产实践经验。部署过程中暴露出一系列在传统面向人类用户的 API 工作流中不易察觉、但会反复出现的智能体特有失败模式：智能体遗漏关键的查询约束条件、误解含义模糊的模式描述，以及在超时时静默失败。针对这些问题，我们通过一个可复用的工程闭环——插桩、观察、诊断、修复、验证——对 AIRun 进行持续演进，每当新故障出现时便重复该循环，并将其落实为五个部署里程碑：对工具使用进行插桩以提升智能体的可见性、按根因归类编目反复出现的故障、借助反模式示例迭代工具描述、为长时间运行的查询引入异步执行机制，以及……（原文摘要在此处截断）

    arXiv:2612.21382v1 Announce Type: cross  Abstract: AIRun is a production data-access server exposing observability capabilities for eBay's messaging infrastructure through the Model Context Protocol (MCP), used by an existing LLM-based incident investigation agent operated by on-call engineers. We report six months of production experience building and operating AIRun. Deployment exposed recurring agent-specific failure modes less visible in conventional human-facing API workflows: agents omitted critical query constraints, misinterpreted ambiguous schema descriptions, and failed silently on timeout. In response, we evolved AIRun through a reusable engineering loop - instrument, observe, diagnose, remediate, verify - repeated as new failures surface, applied as five deployment milestones: instrument tool use for agent visibility, catalog recurring failures by root cause, evolve tool descriptions with anti-pattern examples, introduce asynchronous execution for long-running queries, and 
    
[^244]: 使用大语言模型进行眼科序贯推理

    Sequential Reasoning in Ophthalmology using Large Language Models

    [https://arxiv.org/abs/2612.21321](https://arxiv.org/abs/2612.21321)

    该研究将眼科诊断从静态病例测试推进到序贯就诊场景，发现领域适配、角色结构化的MAI-DxO编排式推理可将大语言模型准确率从90.3%提升至93.2%，且提升主要由开放权重模型驱动，但会略微增加诊断前支出。

    

    大语言模型（LLMs）在静态病例描述上能够达到较高的诊断准确率，但其在独立获取临床信息时的表现仍不确定。我们在100个经改编适用于序贯就诊场景的公开眼科病例上，评估了3个能力层级的9个大语言模型，在6种信息获取和预算条件下，将单智能体推理与领域适配、角色结构化的微软AI诊断编排器（MAI-DxO）进行对比，并在使用相同的冻结“守门人”与评判机制的前提下，将无预算约束的表现与10名闭卷作答的眼科受训医师进行基准比较。总体准确率从单智能体推理的90.3%提升至无预算MAI-DxO的93.2%（风险差[RD]，+2.9个百分点[95% CI，+0.8至+5.0]；P = .007），这一提升主要由开放权重模型驱动（85.3% vs 93.3%；RD，+8.0；P < .001）。综合临床评分保持相近（P = .32），而平均诊断前支出增加了40.30美元（+10.%…摘要原文在此处被截断）。

    arXiv:2612.21321v1 Announce Type: new  Abstract: Large language models (LLMs) achieve high diagnostic accuracy on static vignettes, but their performance when independently acquiring clinical information remains uncertain. We evaluated 9 LLMs in 3 capability tiers on 100 published ophthalmology vignettes adapted for sequential encounters, comparing single-agent reasoning with a domain-adapted, role-structured Microsoft AI Diagnostic Orchestrator (MAI-DxO) across 6 information-access and budget conditions, and benchmarked unbudgeted performance against 10 closed-book ophthalmology trainees using the same frozen gatekeeper and judge. Pooled accuracy increased from 90.3% with single-agent reasoning to 93.2% with unbudgeted MAI-DxO (risk difference [RD], +2.9 percentage points [95% CI, +0.8 to +5.0]; P = .007), driven by open-weight models (85.3% vs 93.3%; RD, +8.0; P < .001). Composite clinical scores remained similar (P = .32), whereas mean pre-diagnostic expenditure rose by $40.30 (+10.
    
[^245]: 超越评判结果：利用规范驱动的证据强化LLM代码评审者

    Beyond the Verdict: Strengthening LLM Code Judges with Specification-Driven Evidence

    [https://arxiv.org/abs/2612.21269](https://arxiv.org/abs/2612.21269)

    提出了一种无需训练的TopDown方法（TDM），通过让规范预测智能体与代码追踪智能体在不接触对方答案的条件下进行双向反馈和可靠性加权的差异分析，利用规范驱动的证据增强LLM代码评审者识别细微功能缺陷的能力。

    

    无参考的大语言模型（LLM）评审者可以在无需执行代码、测试套件或参考实现的情况下评估代码的正确性。然而，由于它们依赖对候选程序的解读，容易忽视细微的功能缺陷。受感知决策和自顶向下程序理解的启发，我们提出了TopDown方法（TDM），这是一种无需训练的方法，通过规范驱动的证据来强化现有的LLM代码评审者。TDM将预期程序行为与模拟执行相分离：仅基于规范的智能体为具体输入预测预期输出，而代码追踪智能体在不实际执行程序的情况下推断相应的程序输出。当两者出现差异时，会触发双向反馈机制，使双方在无法访问对方答案的情况下重新评估各自的输出。持续存在的差异会根据其估计的可靠性进行加权，并纳入评审者的原始……

    arXiv:2612.21269v1 Announce Type: cross  Abstract: Reference-free large language model (LLM) judges assess code correctness without execution, test suites, or reference implementations. However, their reliance on interpreting candidate programs makes them susceptible to overlooking subtle functional defects. Inspired by perceptual decision-making and top-down program comprehension, we propose the TopDown method (TDM), a training-free approach that strengthens existing LLM code judges through specification-driven evidence. TDM separates expected program behavior from simulated execution: specification-only agents predict expected outputs for concrete inputs, while code-tracing agents infer the corresponding program outputs without execution. Discrepancies trigger bidirectional feedback, allowing both sides to reassess their outputs without access to the opposing answer. Persistent discrepancies are weighted according to their estimated reliability and incorporated into the judge's origi
    
[^246]: 持续投喂：通过滚动时域动作推测加速AI智能体

    Keep Feeding: Accelerating AI Agents via Rolling-Horizon Action Speculation

    [https://arxiv.org/abs/2612.20946](https://arxiv.org/abs/2612.20946)

    本文提出RH-Spec调度器，通过时间滚动窗口与空间分支列表救援取代孤立的推测轮次，增强起草与验证的重叠，充分挖掘跨轮并行性，从而加速基于LLM的智能体的任务执行。

    

    基于大语言模型（LLM）的智能体通常通过顺序决策过程来解决任务，反复观察上下文并推理下一个动作。推测规划（SP）通过并行起草和执行多个动作来加速这一过程，但SP和动态SP基线仍然基于轮次运行，只有在当前动作批次被验证后才开始下一次迭代。尽管动态时域SP方法在短时域动作匮乏与长时域不匹配导致的浪费之间进行权衡，但它们仍然决定每轮起草多少动作，而不是何时生成新的候选动作，使得跨轮并行性未被充分挖掘。在本文中，我们提出了RH-Spec，这是一种滚动时域动作推测调度器，它以时间上的滚动窗口和空间上的分支列表救援取代孤立的推测轮次，以增强起草-验证的重叠。滚动窗口使更快的起草模型能够持续……（摘要在此处被截断）

    arXiv:2612.20946v1 Announce Type: new  Abstract: Large language model (LLM)-based agents typically solve tasks through sequential decision processes, repeatedly observing context and reasoning about the next action. Speculative planning (SP) accelerates this process by drafting and executing multiple actions in parallel, but the SP and dynamic SP baselines remain round-based, starting the next iteration only after the current action batch has been verified. Although dynamic-horizon SP methods trade off short-horizon action starvation against long-horizon mismatch-induced waste, they still decide how many actions to draft per round rather than when to generate new candidates, leaving cross-round parallelism underexploited. In this paper, we introduce RH-Spec, a Rolling-Horizon action Speculation scheduler that replaces isolated speculation rounds with a temporal rolling window and spatial branch-list rescue to enhance draft-verify overlap. The rolling window lets a faster draft model ad
    
[^247]: 超越奖励曲线：对RL后训练的系统成本进行剖析与预测

    Beyond the Reward Curve: Profiling and Predicting the Systems Cost of RL Post-Training

    [https://arxiv.org/abs/2612.19411](https://arxiv.org/abs/2612.19411)

    该论文通过对243次Qwen3运行的系统实验，剖析并预测了RL后训练的系统成本，发现算法选择是成本的主导因素，且请求空闲率更低并不意味着训练更快。

    

    在训练更新过程中观察到的奖励曲线掩盖了强化学习（RL）后训练的系统成本。这一成本取决于算法、rollout调度策略以及不断演进的策略所生成的token工作量。我们在参数量为0.6B、1.7B和4B的Qwen3模型上进行了243次运行实验来测量这一成本。我们将PPO、GRPO和DAPO三种算法与同步调度、tail batching以及SortedRL风格的on-policy调度进行交叉组合，默认对比使用三个随机种子，每种算法-调度组合进行六次工作负载扫描。我们分别追踪尝试生成和被接受的token数量、各阶段耗时、请求空闲时间、内存占用以及准确率。研究显示算法选择的影响占主导地位：在0.6B规模下，同步PPO每次更新需要237秒，而GRPO仅需168秒；在4B规模下，这一数字分别为414秒和266秒。同步DAPO会丢弃其生成的58-62%的响应token。更低的请求空闲时间并不一定意味着更快的训练：Sorted调度将GRPO的请求空闲率从51.2%降至30.7%，却将更新时间增加到203秒，并且在所有三个模型规模上都是GRPO和PPO中最慢的调度方式。

    arXiv:2612.19411v1 Announce Type: new  Abstract: Reward curves over training updates hide the systems cost of reinforcement learning (RL) post-training. This cost depends on the algorithm, rollout schedule, and token work the evolving policy generates. We measure this cost in 243 Qwen3 runs at 0.6B, 1.7B, and 4B parameters. We cross PPO, GRPO, and DAPO with synchronous, tail batching, and SortedRL style on-policy schedules, using three seeds for default comparisons and six workload sweeps per pair. We separately track attempted and accepted tokens, phase times, request idle, memory, and accuracy. Algorithm choice dominates. Synchronous PPO takes 237 seconds per update versus 168 for GRPO at 0.6B, and 414 versus 266 at 4B. Synchronous DAPO discards 58-62% of its generated response tokens. Lower request idle can still mean slower training. Sorted cuts GRPO request idle from 51.2% to 30.7%, yet raises update time to 203 seconds and is the slowest GRPO and PPO schedule at all three sizes. 
    
[^248]: 携带证明的声明：面向大语言模型数据陈述的声明级验证

    Proof-Carrying Claims: Claim-Level Verification for LLM Data Statements

    [https://arxiv.org/abs/2612.18116](https://arxiv.org/abs/2612.18116)

    该论文提出携带证明的声明（PCC）方法，通过让模型生成声明框架、由确定性渲染器写出事实词语并执行五项机械检查，将验证保证从单个数字扩展到整句声明，无需模型调用即可验证语言模型数据陈述中的事实词与连接词逻辑。

    

    当语言模型基于官方统计数据回答问题时，答案中一个错误的数字可能会误导读者。携带证明数字（PCN）通过将展示的每个数字与权威记录进行核对来解决这一问题。然而，即使句子中的每个数字都经过了验证，句子仍然可能给出错误的国家或错误的变化方向。在本文中，我们提出了携带证明的声明（PCC），它将保证范围从数字扩展到整个声明。在PCC中，模型编写一个声明框架，即一种句子的形状，其中承载事实的词语是对记录的引用或对记录之间已声明关系的引用，然后由一个确定性渲染器写出这些词语。当一个框架通过五项机械检查时即被接受，而像“但是”这样的连接词只有在其所断言的条件成立时才会被接受。验证过程无需调用模型，并且适用于流式输出的答案。我们证明，在关于有限已声明词汇表的五个明确假设下……

    arXiv:2612.18116v1 Announce Type: cross  Abstract: When a language model answers a question from official statistics, a wrong figure in the answer can mislead its reader. Proof-Carrying Numbers (PCN) addresses this by verifying each number shown against an authoritative record. However, a sentence can still give the wrong country or the wrong direction while every number in it is verified. In this paper, we propose Proof-Carrying Claims (PCC), which extends the guarantee from the number to the whole claim. In PCC, the model writes a claim frame, i.e., the shape of a sentence whose fact-bearing words are references to records or to declared relations over them, and a deterministic renderer writes those words. A frame is accepted when five mechanical checks pass, and a connector such as "but" is accepted only when the condition it asserts holds. Verification needs no model call and works on streamed answers. We prove that, under five explicit assumptions about a finite declared vocabular
    
[^249]: 人机决策中的“一致性陷阱”

    The Agreement Trap in Human-AI Decision-Making

    [https://arxiv.org/abs/2612.17588](https://arxiv.org/abs/2612.17588)

    该论文揭示了两阶段人机选拔流程中的“一致性陷阱”：即使算法筛选器与人类专家各自都能准确预测候选人质量，二者之间的过度一致仍会使整体选拔质量劣于随机初筛，并通过解析模型刻画了区分利弊的临界一致性阈值。

    

    在许多大规模筛选场景中，企业采用两阶段流程：先由算法筛选器对候选人进行初筛（生成候选短名单），再由人类专家评估短名单上的候选人并做出最终选择。在这些场景中，筛选器通常被训练来复现专家的决策，并依据其与专家的一致程度来评估其优劣。其背后的逻辑是：如果专家被公认为候选人质量的良好评判者，那么筛选器与专家之间更高的一致性必然有助于、或至少不会损害整体选拔质量。我们证明，当筛选器与专家之间存在过度一致时，筛选器反而可能损害整体选拔质量，效果甚至不如随机初筛——即使筛选器和专家各自都能较好地预测候选人质量。基于两阶段流程的解析模型，我们刻画了临界一致性阈值，高于该阈值时（摘要在此处截断）……

    arXiv:2612.17588v1 Announce Type: new  Abstract: In many high-volume selection settings, firms use a two-stage pipeline where an algorithmic screener shortlists candidates before a human expert evaluates the shortlisted candidates and makes the final selection. In these settings, the screener is often trained to reproduce expert decisions and evaluated based on how closely it agrees with the expert. The logic is that if the expert is known to be a good judge of candidate quality, then higher agreement between the screener and the expert must be helpful, or at least not harmful, to the overall selection quality. We show that when there is excessive agreement between the screener and the expert, the screener can be detrimental to the overall selection quality compared to random shortlisting, even when both the screener and the expert can predict candidate quality well on their own. Using an analytical model of a two-stage pipeline, we characterize the critical agreement threshold above w
    
[^250]: 面向可再生能源预测的模糊与清晰模式自适应融合：一种中性随机森林框架

    Adaptive Fusion of Fuzzy and Crisp Regimes for Renewable-Energy Forecasting: A Neutrosophic Random Forest Framework

    [https://arxiv.org/abs/2612.16700](https://arxiv.org/abs/2612.16700)

    该论文提出双聚类中性随机森林框架，通过自适应融合模糊C均值隶属度与K均值邻近度两种互补运行模式表示，并借助中性逻辑的真-不确定-假描述符进行置信度调控，实现了太阳能与风电的直接多时段功率预测。

    

    准确的太阳能和风力发电预测对备用容量分配、储能调度、市场参与和电网运行具有重要支撑作用。我们提出了一种自适应的双聚类中性随机森林用于直接多时段预测。模糊C均值隶属度和归一化的K均值邻近度分布用于捕捉互补的运行模式。在基于质心的对齐之后，模型使用由训练数据估计的逆重构误差权重融合这两种表示。主导模式支持度、归一化隶属度熵以及跨分区不一致性分别定义了真、不确定与假的描述符。全局随机森林与隶属度加权的局部模型共同产生预测结果。置信度门控与收缩机制基于时序验证来控制特定模式调整的贡献。我们在R环境中对来自比利时的八个逐小时太阳能和风力发电序列进行了实验。

    arXiv:2612.16700v1 Announce Type: new  Abstract: Accurate solar and wind power forecasts support reserve allocation, storage scheduling, market participation, and grid operation. We propose an adaptive Dual-Clustering Neutrosophic Random Forest (DCN-RF) for direct multi-horizon forecasting. Fuzzy C-Means memberships and normalized K-Means proximity distributions capture complementary operating regimes. After centroid-based alignment, the model fuses the two representations using inverse reconstruction-error weights estimated from training data. Dominant-regime support, normalized membership entropy, and cross-partition disagreement define the Truth, Indeterminacy, and Falsity descriptors, respectively. A global Random Forest and membership-weighted local models produce forecasts. Confidence gating and shrinkage control the contribution of regime-specific adjustments based on chronological validation. We ran the experiments in R on eight hourly solar and wind generation series from Belg
    
[^251]: LEO-Gaussian：面向连续时间断层重建的结构优先拉格朗日-欧拉辐射高斯泼溅

    LEO-Gaussian: Structure-First Lagrangian-Eulerian Radiative Gaussian Splatting for Continuous-Time Tomographic Reconstruction

    [https://arxiv.org/abs/2612.16541](https://arxiv.org/abs/2612.16541)

    提出LEO-Gaussian，一种结构优先的拉格朗日-欧拉辐射高斯泼溅模型，通过通道语义分配机制——将中心校正加权至低秩锚点支架并保留稠密欧拉场的互补更新——来解决稀疏投影动态断层重建的病态问题。

    

    从稀疏投影进行动态断层重建是高度病态的问题：富有表现力的形变场虽然能够匹配测量数据，但其解剖结构会随时间发生漂移。我们提出LEO-Gaussian，这是一种结构优先的拉格朗日-欧拉辐射高斯模型，通过通道级分裂来分配中心校正和局部协方差残差。我们的贡献并非引入锚点或分解场作为新组件，而是针对稀疏投影反演提出了一种通道语义分配机制：中心校正加权趋向于低秩锚点支架，而稠密的欧拉场则保留互补的对数尺度应变和保守旋转更新。受控实验表明，精度主要归功于这种加权机制，而锚点则主要带来连贯的优化和效率提升。局部雅可比分析进一步支持抑制冗余传输和刚性旋转。在公开的4D CT基准测试中，LEO-Gaussian（原文摘要在此处截断）……

    arXiv:2612.16541v1 Announce Type: cross  Abstract: Dynamic tomographic reconstruction from sparse projections is highly ill-posed: expressive deformation fields can match measurements while drifting anatomically over time. We propose LEO-Gaussian, a structure-first Lagrangian-Eulerian radiative Gaussian model that allocates center correction and localized covariance residuals through channel-wise splitting. Rather than introducing anchors or factorized fields as new components, our contribution is a channel-semantic allocation for sparse projection inversion: center corrections are weighted toward a low-rank anchor scaffold, while a dense Eulerian field retains complementary log-scale strain and conservative rotation updates. Controlled experiments attribute accuracy primarily to this weighting and anchors primarily to coherent optimization and efficiency. A local Jacobian analysis motivates suppressing redundant transport and stiff rotation. Across public 4D CT benchmarks, LEO-Gaussia
    
[^252]: Cognition：可信赖自主智能体的神经符号基础

    cognition: Neurosymbolic Foundation for Trustworthy Autonomous Agents

    [https://arxiv.org/abs/2612.15388](https://arxiv.org/abs/2612.15388)

    该论文提出了开源Python框架cognition，提供一种整合式神经符号智能体架构，让LLM负责自然语言的理解与生成、符号组件负责确定性的决策与推理，从而在单一智能体内结合多种神经符号推理模式，构建可信赖的自主智能体。

    

    大型语言模型（LLM）已使智能体能够处理复杂的现实世界交互，但在需要严格规则约束下进行多步推理的任务上仍然不可靠：随着复杂度增长准确率下降，输出在不同运行之间不一致，且决策无法被审计。神经符号人工智能通过将LLM与显式表示和符号推理相结合来解决这些缺陷，并在法律、规划与优化等领域取得了显著成果。我们提出了cognition，一个开源Python框架，它建立在这些成功之上，提供一种整合式的智能体架构，设计者可以在单个智能体中组合多种神经符号推理模式。LLM与符号推理扮演互补角色：LLM通过在自然语言与类型化领域对象之间进行转换来解释和生成自然语言，而符号组件则以确定性的方式进行决策和推理。

    arXiv:2612.15388v1 Announce Type: new  Abstract: Large language models (LLMs) have enabled agents to handle complex, real-world interaction, yet they remain unreliable on tasks that require multi-step reasoning under strict rules: accuracy degrades as complexity grows, outputs vary from run to run, and decisions cannot be audited. Neurosymbolic AI address these failures by pairing LLMs with explicit representations and symbolic reasoning, and have achieved strong results in domains from law to planning and optimization. We present \cog, an open Python framework that builds on these successes to provide an \emph{integrative} agent architecture, in which designers combine several modes of neurosymbolic reasoning within a single agent. LLMs and symbolic reasoning play complementary roles: LLMs interpret and generate natural language by translating it to and from typed domain objects, while symbolic components make decisions and reason deterministically. We demonstrate the generality of \c
    
[^253]: FR-FP4：面向大语言模型的容错FP4量化设计

    FR-FP4: Designing a Fault-Resilient FP4 Quantization for LLMs

    [https://arxiv.org/abs/2612.15379](https://arxiv.org/abs/2612.15379)

    本文通过系统的位翻转故障注入实验揭示了不同FP4量化方案的故障敏感性，并提出FR-FP4——一种无需引入ECC等高开销机制即可在模型精度、数值保真度与容错能力之间取得平衡的容错FP4量化格式。

    

    大语言模型（LLM）在安全关键应用中的快速部署，对内存效率、能耗和可靠性提出了严苛的要求。低精度量化，特别是4位浮点（FP4）格式，已成为在保持高模型精度的同时降低内存和计算成本的有效方法。然而，FP4量化的大语言模型的容错能力在很大程度上仍未被探索。现有的缓解技术（如纠错码ECC）会产生大量的存储和能耗开销，从而削弱了FP4量化的优势。在这项工作中，我们对使用不同FP4量化方案量化的模型进行了系统的位翻转故障注入实验，以表征其故障敏感性。基于这些发现，我们提出了FR-FP4，这是一种容错的FP4量化格式，能够平衡模型精度、数值保真度和容错能力。

    arXiv:2612.15379v1 Announce Type: cross  Abstract: The rapid deployment of Large Language Models (LLMs) in safety-critical applications places stringent demands on memory efficiency, energy consumption, and reliability. Low-precision quantization, particularly 4-bit floating-point (FP4) formats, has emerged as an effective approach for reducing memory and computational costs while maintaining high model accuracy. However, the fault resilience of FP4-quantized LLMs remains largely unexplored. Existing mitigation techniques, such as Error-Correcting Codes (ECCs), incur substantial storage and energy overheads that diminish the benefits of FP4 quantization. In this work, we perform systematic bit-flip fault injection experiments on models quantized using different FP4 quantization schemes to characterize their fault sensitivity. Guided by these findings, we propose FR-FP4, a fault-tolerant FP4 quantization format that balances model accuracy, numerical fidelity, and fault resilience. Our 
    
[^254]: 面向机器学习工程师智能体系统的去混淆记忆机制

    A Deconfounded Memory Mechanism for Machine Learning Engineer Agent Systems

    [https://arxiv.org/abs/2612.14007](https://arxiv.org/abs/2612.14007)

    提出DEC-MEM——一种有原则依据的去混淆记忆机制，当研发回合出现负面结果时通过反事实探查识别“假阴性假设”，避免ML工程师智能体因混淆因素错误淘汰有效研究假设。

    

    基于大语言模型（LLM）的智能体所具备的记忆机制能够实现跨回合（episode）的自我改进，从而扩展其自动化机器学习（ML）研发（R&D）端到端流程的能力。然而，现有的机器学习工程师智能体通常依据假设被测试所在回合的最终结果，来决定是否提升或降低该假设在记忆中的地位。这种基于结果的记忆更新存在严重的混淆问题：负面结果可能源于与假设本身无关的因素，导致有效假设被错误地降级并永久排除在后续研究之外。我们将那些在研发回合中因混淆因素而获得负面结果、但实际上真正有效的假设称为“假阴性假设”。本文提出DEC-MEM，一种用于对回合结果进行去混淆的、有原则依据的记忆机制。当某个研发回合产生负面结果时，DEC-MEM首先通过反事实探查该回合来识别（原文摘要到此截断）。

    arXiv:2612.14007v1 Announce Type: cross  Abstract: The memory mechanisms of large language model (LLM)-based agents enable cross-episode self-improvement, expanding their ability to automate the end-to-end process of machine learning (ML) research and development (R&D). However, existing ML engineer agents typically promote or demote hypotheses in memory based on the final outcome of the episode in which they are tested. Such outcome-based memory updates are highly confounded: a negative outcome may result from factors unrelated to the hypothesis itself, causing valid hypotheses to be incorrectly demoted and permanently excluded from subsequent research. We refer to genuinely valid hypotheses that receive a confounded negative outcome in an R&D episode as false-negative hypotheses. In this paper, we propose DEC-MEM, a principled memory mechanism for deconfounding episode outcomes. When an R&D episode yields a negative outcome, DEC-MEM first counterfactually probes the episode to identi
    
[^255]: 将Lean证明压缩为忠实且简洁的人类数学语言：以黎曼猜想为例的研究

    Compressing Lean Proofs into Faithful and Concise Human Mathematical Language: A Case Study on the Riemann Hypothesis

    [https://arxiv.org/abs/2612.13303](https://arxiv.org/abs/2612.13303)

    该论文将机器验证的超长Lean证明（如黎曼猜想约7.1万行的证明）的压缩解释建模为率失真问题，明确了面向特定读者的四个关键选择，并将证明分解为113个定理的摘要单元，使数学家既能把握证明的核心思想又能追溯任意细节。

    

    摘要：Levent Alpoge与Claude合作完成的黎曼猜想的Lean证明是一项突破——该证明已通过计算机验证，却无人能够阅读：约7.1万行代码和3万个声明。我们希望数学家能够理解该证明是如何证明黎曼猜想的、其核心思想是什么以及这些思想之间如何相互关联，同时在他们需要时仍能够正确地追溯任何步骤。我们的出发点是：对于特定读者而言，理解即是压缩。将该问题表述为率失真问题，我们确定了在任何压缩被视为解释之前必须做出的四个选择：使用什么语言、面向哪类读者、以何种细节程度、以及每次呈现多少内容。我们将读者设定为数学专业研究生（在测试解释效果时由AI模型模拟），并对该证明进行了两次压缩。第一次压缩将其分解为易于消化的单元，即“证明分解”：113个定理，每个定理用一段话加以总结……（摘要在此处截断）

    arXiv:2612.13303v1 Announce Type: new  Abstract: Levent Alpoge's Lean proof of the Riemann Hypothesis, written with Claude, is a breakthrough that a computer has checked, yet no person can read it: about 71k lines of code and 30k declarations. We want mathematicians to grasp how it proves the Riemann Hypothesis, its key ideas and how they fit together, while still being able to follow any step correctly when they need to. Our starting point is that understanding is compression for a particular reader. Writing this as a rate distortion problem, we identify four choices that must be made before any compression counts as an explanation: in what language, for which reader, at what level of detail, and how much at a time. We set the reader to be a mathematics graduate student, simulated by AI models when we test the explanations, and compress the proof twice. The first compression breaks it into digestible units, the Proof Breakdown: 113 theorems, each summed up in one paragraph from which 
    
[^256]: 运动图谱：通过执行感知图搜索实现零样本人形机器人控制

    Motion Atlas: Zero-Shot Humanoid Control via Execution-Aware Graph Search

    [https://arxiv.org/abs/2612.12968](https://arxiv.org/abs/2612.12968)

    该论文提出 Motion Atlas，通过将可提示控制器与执行感知的图搜索相结合，在单 GPU 端到端训练下实现零样本人形机器人控制，其性能超越 BFM-Zero 和四专家蒸馏的 Metatron，并将运动回报提升 4.1 倍、过渡失败率降低 4.7 倍。

    

    运动图谱（Motion Atlas）通过将可提示控制器与执行感知搜索相结合，实现了零样本人形机器人控制。该控制器在单块GPU上进行端到端训练，无需蒸馏。指令本身并非结果：由于存在跟踪误差和模式切换，必须根据指令的实际执行效果来选择指令。我们的图谱能够从当前状态预测未来一秒的结果，并跨各类人体动作校准过渡风险。在测试阶段，搜索机制针对新的奖励和目标对预测结果进行评分，同时图搜索规划出通往目标动作的可靠路径。Motion Atlas 在其论文指定的奖励上优于行为基础模型 BFM-Zero（89% 对比其最佳潜在表示的 69%），并在腕部伸展和抗推搡鲁棒性方面超越了四专家蒸馏的 Metatron。执行预测将运动与伸展任务的回报提升 4.1 倍，并将地面恢复成功率提升至 68-91%，而风险校准规划将过渡失败率降低了 4.7 倍。在 Unitree G1 上的实际部署演示……（原文截断）

    arXiv:2612.12968v1 Announce Type: cross  Abstract: Motion Atlas enables zero-shot humanoid control by coupling a promptable controller with execution-aware search. The controller is trained end to end on one GPU without distillation. A command is not an outcome: tracking errors and switches require selecting commands by how they execute. Our atlas predicts one-second outcomes from the current state and calibrates transition risk across human motions. At test time, search scores predicted outcomes for new rewards and goals, while graph search plans reliable paths to target motions. Motion Atlas outperforms the behavior foundation model BFM-Zero on its paper-specified rewards (89% vs. 69% for its best latents) and exceeds four-expert distilled Metatron in wrist reaching and push robustness. Execution prediction raises locomotion-and-reaching return 4.1x and floor recovery to 68-91%, while risk-calibrated planning cuts transition failures 4.7x. Qualitative Unitree G1 deployment demonstrat
    
[^257]: SRGuard：针对LLM智能体中间接提示注入的分步推理防护

    SRGuard: Step-by-Step Reasoning Guard Against Indirect Prompt Injection in LLM Agents

    [https://arxiv.org/abs/2612.12436](https://arxiv.org/abs/2612.12436)

    SRGuard通过服务器预置安全规则约束推理空间并利用固定溯源问题引导分步推理，借助LoRA微调的Qwen3-8B审计器对工具调用进行四级判定，在保持高任务完成度的同时将LLM智能体面临的间接提示注入攻击成功率降至3.5%以下。

    

    间接提示注入（IPI）在工具响应中嵌入恶意指令，诱使大型语言模型（LLM）智能体发起未经授权的工具调用。现有防御方法要么留下较高的攻击成功率（ASR），要么以任务完成度显著下降为代价来阻止大多数攻击。我们提出了SRGuard，它通过引导式分步推理对每次工具调用得出判定结论。服务器预先填写的安全规则约束了推理空间，固定的溯源问题引导审计器追踪调用参数和触发词的来源，然后输出四级判定结论。由采用低秩适配（LoRA）微调的Qwen3-8B审计器与防御服务器共同构成SRGuard。在七个AgentDojo和AgentDyn测试集上，与11种基线防御方法相比，SRGuard在AgentDojo上的攻击成功率仅为0.8%至2.3%，在AgentDyn上为1.1%至3.5%，同时其任务完成度（Utility）超过了CaMeL、DRIFT和Progen。

    arXiv:2612.12436v1 Announce Type: cross  Abstract: Indirect prompt injection (IPI) embeds malicious instructions in tool responses and induces large language model (LLM) agents to issue unauthorized tool calls. Existing defenses either leave a high attack success rate (ASR) or block most attacks at the cost of a marked drop in task completion. We propose SRGuard, which derives the verdict on each tool call through guided step-by-step reasoning. Security rules prefilled by the server constrain the reasoning space, and fixed provenance questions guide the auditor in tracing the sources of the call arguments and trigger words before it outputs a four-level verdict. The auditor, Qwen3-8B fine-tuned with low-rank adaptation (LoRA), and a defense server together constitute SRGuard. On the seven AgentDojo and AgentDyn suites, against 11 baseline defenses, SRGuard reaches an ASR of 0.8% to 2.3% on AgentDojo and 1.1% to 3.5% on AgentDyn, where its Utility exceeds that of CaMeL, DRIFT and Progen
    
[^258]: 后训练的大语言模型在Hadamard除法下可能具有幂律衰减谱的参数更新

    Post-training LLMs could have parameter updates with power-law decayed spectra under Hadamard division

    [https://arxiv.org/abs/2612.11315](https://arxiv.org/abs/2612.11315)

    研究发现后训练LLM的参数更新是高秩的，但其与预训练参数逐元素幂的Hadamard除法呈现幂律衰减谱（衰减指数大于3），据此提出了HaFT方法。

    

    大语言模型在各类任务中展现出强大的性能。典型的LLM训练过程包括预训练和后训练，其中在后训练阶段对预训练LLM进行全参数微调会产生高昂的计算成本。为了降低成本，参数高效微调方法（如低秩适配LoRA）使用低秩矩阵来表示参数更新。然而，这种表示能否捕捉后训练LLM中实际观察到的参数更新结构，仍然缺乏充分研究。通过检查42对预训练与后训练LLM中的138,884个模块，我们证明了参数更新本身是高秩的，而参数更新与预训练参数的逐元素幂之间的Hadamard除法具有幂律衰减谱，其衰减指数大于3，这意味着它具有低数值秩。基于这一发现，我们提出了HaFT，

    arXiv:2612.11315v1 Announce Type: cross  Abstract: Large language models (LLMs) have demonstrated strong performance across diverse tasks. A typical training process of LLMs includes pre-training and post-training, where full fine-tuning parameters in pre-trained LLMs during post-training incurs substantial computational costs. To reduce the costs, parameter-efficient fine-tuning methods such as low-rank adaptation represents parameter updates with low-rank matrices. However, whether this representation captures the structure of parameter updates observed in post-trained LLMs remains underexplored. By examining 138,884 modules across 42 pairs of pre-trained and post-trained LLMs, here we show that the parameter updates are of high rank and that Hadamard division between parameter update and elementwise power of pre-trained parameters possesses power-law decayed spectra with decay exponents larger than 3, implying that it has low numerical rank. Built on this finding, we introduce HaFT,
    
[^259]: RSI4S-Bench：面向科学的递归自我改进基准测试

    RSI4S-Bench: Benchmarking Recursive Self-Improvement for Science

    [https://arxiv.org/abs/2612.10785](https://arxiv.org/abs/2612.10785)

    该论文提出了RSI4S-Bench，首个在五个科学领域的48个研究项目中系统评估AI递归自我改进能力的基准测试，涵盖改进研究程序、Meta Agent自我修改以及进化智能体跨任务迁移三个层级。

    

    长周期科学研究需要能够收集数据、运行实验并改进自身方法的AI智能体。递归自我改进（RSI）将这一能力从改进科学解决方案扩展到改进产生这些方案的程序，包括自我改进器本身。然而，当前模型在科学领域能否做到这一点仍不清楚：现有基准要么固定智能体设计，要么仅在机器学习和机器人领域研究RSI。我们提出了RSI4S-Bench，一个在五个科学领域的48个研究项目中评估RSI的基准测试。智能体从有限数据出发，在过程中请求更多标注或实验，并在共享预算下修改其研究程序。我们评估了三个层级，其中Meta Agent作为自我改进器：在固定Meta Agent下改进研究程序（L3）、让Meta Agent修改自身（L4）、以及将进化后的智能体迁移到新任务（L5）。我们在七个大语言模型上进行了评测（摘要在此处截断）。

    arXiv:2612.10785v1 Announce Type: new  Abstract: Long-horizon scientific research requires AI agents that collect data, run experiments, and refine their methods. Recursive self-improvement (RSI) extends this capability from improving scientific solutions to improving the programs that produce them, including the self-improver itself. However, how well current models can do this in science remains unclear: existing benchmarks either fix the agent design or study RSI in machine learning and robotics. We introduce RSI4S-Bench, a benchmark for evaluating RSI across 48 research projects in five scientific domains. Agents start with limited data, request more labels or experiments along the way, and revise their research programs under a shared budget. We evaluate three levels, with a Meta Agent as the self-improver: improving the research program under a fixed Meta Agent (L3), letting the Meta Agent modify itself (L4), and transferring evolved agents to new tasks (L5). Across seven LLMs (t
    
[^260]: 是任务做不了，还是智能体做不了？去中心化异构多智能体系统中的弃权归因

    Can't Be Done or Can't Do? Attributing Abstention in Decentralized Heterogeneous Multi-Agent Systems

    [https://arxiv.org/abs/2612.10746](https://arxiv.org/abs/2612.10746)

    该论文提出WHOA方法，通过在少量标注任务上用潜在类模型刻画各智能体的弃权行为，利用“谁弃权了”这一信息推断任务是否真正不可解答，从而在去中心化异构多智能体系统中准确区分“任务做不了”与“智能体做不了”，并具有理论保证。

    

    当多智能体系统（MAS）中的一个智能体选择弃权时，其他智能体必须判断是该任务本身无法完成，还是该智能体无力完成。错误地归咎于任务会放弃一个本可解答的任务，而错误地归咎于智能体则会让系统不断追问，直到有人编造出一个答案。现有的MAS要么信任智能体自报的原因（这往往归咎于任务），要么统计弃权次数，因此无法在降低一种错误的同时不增加另一种错误。然而，在异构的MAS中，“谁弃权了”能够揭示原因，因为各个智能体在可解答任务上弃权的频率各不相同。我们提出了WHOA（WHO Abstained，谁弃权了）方法，该方法利用弃权与回答的潜在类模型，在少量带标注的任务上对每个智能体进行画像刻画。在部署阶段，每个智能体根据弃权智能体的画像计算任务不可解答的后验概率，并据此决定是给出答案、弃权还是继续追问。我们还给出了利用“谁弃权了”信息的理论保证……

    arXiv:2612.10746v1 Announce Type: cross  Abstract: When an agent in multi-agent systems (MAS) abstains, other agents must judge whether the task cannot be done or the agent cannot do it. Blaming the task wrongly gives up an answerable task, and blaming the agent wrongly keeps the MAS asking until someone fabricates an answer. Existing MAS trust self-reported causes, which mostly blame the task, or count abstentions, so they cannot reduce one error without raising the other. In a heterogeneous MAS, however, who abstained reveals the cause, because agents differ in how often they abstain on answerable tasks. We propose WHOA (WHO Abstained), which profiles each agent on a few labeled tasks with a latent-class model of abstentions and answers. In deployment, each agent computes the posterior that a task is unanswerable from the profiles of the agents who abstained, and decides whether to deliver an answer, abstain or keep asking. We also give theoretical guarantees that using who abstained
    
[^261]: VeilGRPO：面向稳健多轮LLM智能体的观测掩码GRPO

    VeilGRPO: Observation-Masked GRPO for Robust Multi-Turn LLM Agents

    [https://arxiv.org/abs/2612.05497](https://arxiv.org/abs/2612.05497)

    VeilGRPO通过在更新阶段随机掩码输入工具观测并排除紧随响应的损失、无需额外环境交互，显著提升了多轮LLM智能体在历史信息缺失情况下的鲁棒性。

    

    历史工具结果的省略、截断和压缩会改变LLM智能体在多轮交互任务中的决策依据，而在全观测条件下进行的GRPO训练并未针对这些情形进行优化。我们提出VeilGRPO，该方法在采样阶段获取完整上下文轨迹，并在更新阶段随机掩码输入的工具观测，同时将紧随其后的响应从损失中排除——且无需额外的环境交互。对掩码视图更新的梯度分解解释了观测掩码与下一响应过滤之间的互补性，消融实验证实只有二者的组合才能在所有条件下均取得最佳或并列最佳的表现。在WebShop、ALFWorld、ScienceWorld以及DeepSearch多跳问答任务上，VeilGRPO在大多数情况下于全观测条件下优于基线，并在历史信息缺失时显著提升了鲁棒性：在仅保留最新工具观测的设定下，WebShop的3种子平均成功率（原文摘要在此处截断）

    arXiv:2612.05497v1 Announce Type: new  Abstract: Omission, truncation, and compression of historical tool results alter the decision basis of LLM agents in multi-turn interaction tasks, whereas GRPO training under full observation does not optimize for these conditions. We propose VeilGRPO, which samples full-context trajectories and, at the update stage, randomly masks input tool observations and excludes the immediately following response from the loss---without extra environment interaction. A gradient decomposition of the masked-view update explains the complementarity of observation masking and next-response filtering, and ablations confirm that only their combination is best or tied-best under every condition. On WebShop, ALFWorld, ScienceWorld, and DeepSearch multi-hop QA, VeilGRPO outperforms the baseline under full observation in most cases and substantially improves robustness under missing history: retaining only the latest tool observation, WebShop's 3-seed mean success rat
    
[^262]: 面向Softmax回归的模型依赖输入扰动：逐查询差分隐私与随机上下文学习

    Model-Dependent Input Perturbation for Softmax Regression: Per-Query Differential Privacy and Random In-Context Learning

    [https://arxiv.org/abs/2612.05277](https://arxiv.org/abs/2612.05277)

    提出模型依赖输入扰动（MDIP）方法，证明其与输出扰动等价，实现逐查询差分隐私并将确定性上下文学习扩展为随机上下文学习。

    

    上下文学习与输入差分隐私是大语言模型领域的重要问题，其基础是注意力机制和softmax回归。在现有工作中，输入差分隐私机制尚未得到充分研究，且现有的ICL工作未考虑随机性。在本文中，我们建立了输入扰动与输出（logits）扰动之间的联系，提出了模型依赖输入扰动（MDIP）方法，并证明了该方法与输出扰动方法是等价的。同时，我们证明了隐私预算可以通过模型内部聚合方式来稀释，即通过拉平不同成员的敏感度实现。此外，借助MDIP，我们将确定性的上下文学习扩展到随机情形，并分析了在高斯、拉普拉斯以及一般各向同性输入噪声下标签变换的分布。

    arXiv:2612.05277v1 Announce Type: new  Abstract: In-Context Learning (ICL) and Differential Privacy (DP) of input are important problems in the field of LLMs, whose foundation is attention and softmax regression. In existing works, the input DP mechanism is not well-studied, and existing works of ICL do not take randomness into consideration. In this paper, we bridge input and output (logits) perturbations, propose Model-Dependent Input Perturbation (MDIP) method and prove that it is equivalent to the output (logits) perturbation method. Meanwhile, we demonstrate that the privacy budget can be diluted by model-internal aggregation approach, by flattening the sensitivities of different members. Furthermore, via MDIP, we extend the deterministic ICL to the random condition and analyze the distribution of the label transformation under Gaussian, Laplace, and general isotropic input noise.
    
[^263]: 不要过度工程化：AI编程代理写了太多代码，而一段简短的提示词可以减少这一现象

    Don't Over-Engineer It: AI Coding Agents Write Too Much Code, and a Short Prompt Reduces It

    [https://arxiv.org/abs/2612.04613](https://arxiv.org/abs/2612.04613)

    该论文首次将AI编程代理的“过度工程化”现象形式化，提出过度工程化评分（OES）指标体系，发现这一现象在SWE-bench Verified上普遍存在且与更低的问题解决率相关，并证明仅需一段简短的系统提示词约束即可有效减少代理生成的不必要代码。

    

    AI编程代理经常生成正确的解决方案，但其中包含远超所需数量的代码，添加了任务要求之外的、未被要求的测试、文档、重构和错误处理。我们将这一现象正式定义为“过度工程化”，并引入过度工程化评分（Over-Engineering Score, OES）——一组将代理补丁的大小和位置与参考解决方案进行比较的指标。通过分析SWE-bench Verified上来自14个公开代理的6,790个代理-任务对，我们发现过度工程化现象普遍存在（取决于代理不同，中位数OES介于参考大小的0.67倍至8.20倍之间），且1-1.5倍参考大小的“最佳区间”具有最高的问题解决率（59.6%，而超过10倍的补丁仅为34.8%），这一关联在控制难度后依然成立。一段简短的系统提示词约束——告诉代理进行最小化修改，不要添加测试、文档、类型注解和错误处理……（摘要原文在此处截断）

    arXiv:2612.04613v1 Announce Type: cross  Abstract: AI coding agents routinely produce correct solutions that include far more code than necessary, adding unrequested tests, documentation, refactoring and error handling beyond what the task requires. We formalize this phenomenon as over-engineering and introduce the Over-Engineering Score (OES), a family of metrics comparing the size and location of an agent's patch with the reference solution. Analyzing 6,790 agent--task pairs from 14 public agents on SWE-bench Verified, we find that over-engineering is pervasive (median OES between 0.67 and 8.20$\times$ the reference size, depending on the agent) and that a "Goldilocks zone" of 1--1.5$\times$ the reference has the highest resolution rate (59.6% vs. 34.8% for patches above 10$\times$), an association that persists under difficulty controls. A short system-prompt constraint that tells the agent to make the minimal change and not to add tests, documentation, type annotations, error handl
    
[^264]: DoctorGym：超越完整病历捷径——从自主诊断询证到可验证医嘱执行的临床智能体基准测试

    DoctorGym: Beyond Complete-Chart Shortcuts---Benchmarking Clinical Agents from Autonomous Diagnostic Inquiry to Verified Order Execution

    [https://arxiv.org/abs/2612.03266](https://arxiv.org/abs/2612.03266)

    DoctorGym是一个可执行的临床基准与强化学习环境，它摒弃了“提供完整病历”的捷径，要求临床智能体自主决策开具哪些检查以获取证据，并通过四个状态验证阶段（从自主诊断询证到可验证的医嘱执行）全面审计智能体的真实行为。

    

    在临床实践中，医生的首要认知工作是决定开具哪些检查、获取哪些证据：每一项诊断医嘱都编码着一个临床假设。现有的医学基准通过提供预先组装好的完整病历绕过了这一推理过程——这隐含地揭示了哪些变量才是重要的，从而造成了基准分数与真实部署之间最大的差距。即使证据返回之后，文本笔记和最终的数据库变更也无法区分有意的长期医嘱延续与执行失败，也无法验证医嘱的修改是否源于阅读了新的检查结果。我们提出了DoctorGym，一个可执行的临床基准与强化学习环境，涵盖10个固定数据轨道（19,297个实例；4,888个独立来源的患者密钥）和三种电子病历（EHR）接口（MCP工具、语义DOM和原生OpenEMR 8.5.0），在四个经过状态验证的阶段中对智能体进行审计：证据获取、基于病历来源……

    arXiv:2612.03266v1 Announce Type: new  Abstract: In clinical practice, a physician's primary cognitive work is deciding which tests to order and which evidence to acquire: every diagnostic order encodes a clinical hypothesis. Existing medical benchmarks short-circuit this reasoning by supplying pre-assembled complete charts---implicitly revealing which variables matter and creating the largest gap between benchmark scores and real-world deployment. Even after evidence returns, text notes and final database diffs cannot separate deliberate standing-order continuation from failed execution, or verify that an order change followed reading new results. We introduce DoctorGym, an executable clinical benchmark and reinforcement learning environment spanning 10 frozen tracks (19,297 instances; 4,888 source-distinct patient keys) and three EHR interfaces (MCP tools, semantic DOM, and native OpenEMR 8.5.0) that audits agents across four state-verified stages: evidence acquisition, source-ground
    
[^265]: 多模态大语言模型中用于选择性视觉复检的受控归因研究

    Controlled Attribution for Selective Visual Reinspection in Multimodal LLMs

    [https://arxiv.org/abs/2612.02370](https://arxiv.org/abs/2612.02370)

    提出了一种受控归因框架，通过匹配对照实验（重复原图、中心裁剪、随机裁剪）证明多模态大语言模型中选择性局部视觉复检的准确率提升确实源于对局部细节的针对性检查，而非通用二次处理效应，并利用置信度路由将复检集中在最有益的样本上。

    

    多模态大语言模型通常对证据需求差异极大的问题采用单一的视觉处理路径。局部化的二次视角可以揭示小物体或文本，但也可能增加成本、丢失全局上下文，或引发一种通用的二次处理效应。因此，仅凭准确率的提升无法明确改进的真正来源。我们对冻结的多模态模型的选择性视觉复检进行了受控研究。主动效用记录了对错误直接回答的修复以及对正确回答造成的损害，而匹配对照则将基于问题的裁剪替换为重复的原始图像、中心裁剪或随机裁剪。在汇总的以细节为中心的数据集家族上，在聚类感知测试下，局部化复检的表现优于所有三种对照方法，同时置信度路由将正效用集中在选定的样本上。固定回答者的干预实验表明，当InternVL3的自预测裁剪被替换时，其准确率得到提升。

    arXiv:2612.02370v1 Announce Type: cross  Abstract: Multimodal large language models typically apply one visual processing path to questions with sharply different evidence requirements. A localized second view can reveal small objects or text, but it can also add cost, remove global context, or induce a generic second-pass effect. Accuracy gains alone therefore leave the source of improvement ambiguous. We present a controlled study of selective visual reinspection for frozen multimodal models. Active utility records repairs of incorrect direct answers and harms to correct ones, while matched controls replace the question-conditioned crop with a repeated original image, center crop, or random crop. On the pooled detail-centric family, localized reinspection outperforms all three controls under cluster-aware tests, while confidence routing concentrates positive utility on selected examples. A fixed-answerer intervention raises InternVL3 accuracy when its self-predicted crop is replaced 
    
[^266]: HomePeace：基于强化学习训练的40亿参数模型构建的家庭冲突AI助手

    HomePeace: A Family-Conflict AI Helper Built on a 4B Model Trained with RL

    [https://arxiv.org/abs/2612.02335](https://arxiv.org/abs/2612.02335)

    该论文提出HomePeace系统，通过监督微调（SFT）与群体相对策略优化（GRPO），在一台笔记本电脑上将40亿参数的Qwen3-4B开源模型训练为基于非暴力沟通理念的家庭冲突AI助手，能够识别用户的深层情感需求并给出具体解决方案。

    

    我们训练了一个40亿参数的开源模型，帮助人们应对日常家庭摩擦。该助手的目标行为受到非暴力沟通（NVC）理念的启发。例如，在一次模拟中，一位家长表示自己因为儿子再次迟到而大发雷霆，但其深层原因是他们感到被遗忘，因为那天是他们的生日。该助手被训练通过提出恰当的问题来推断对方的深层需求，帮助其认识到这一需求，然后提供具体的解决方案；遗漏危险信号会受到严厉惩罚。所有训练和评估都针对模拟人物进行：由Claude Haiku 5.5扮演一个拥有隐藏需求、特定对话风格和不同耐心程度的角色。我们通过监督微调（SFT）将一个3400词的Haiku提示词蒸馏到Qwen3-4B中，然后针对模拟人物运行群体相对策略优化（GRPO），整个过程仅在一台笔记本电脑上完成。由于此前的一次GRPO运行学会了让对话保持愉快但流于表面……

    arXiv:2612.02335v1 Announce Type: new  Abstract: We train a 4-billion-parameter open model to help people with everyday family friction. The helper's target behaviour is inspired by Nonviolent Communication (NVC). For example, in one simulation a parent says they exploded because their son was late again; underneath, they feel forgotten, because it was their birthday. The helper is trained to ask the right questions to infer the person's underlying need, help them recognise it, and then offer a concrete solution; missing a sign of danger carries a hard penalty. Everything is trained and evaluated against simulated people: Claude Haiku 5.5 plays a person with a hidden need, a conversational style and varying degrees of patience. We distil a 3,400-word Haiku prompt into Qwen3-4B with supervised fine-tuning (SFT), then run group relative policy optimisation (GRPO) against the simulated people, all on one laptop. Because an earlier GRPO run learnt to keep conversations pleasant but shallow
    
[^267]: SAVE-CoT：面向证据锚定思维链的逐步可操作验证方法

    SAVE-CoT: Stepwise Actionable Verification for Evidence-Grounded Chain-of-Thought

    [https://arxiv.org/abs/2612.01797](https://arxiv.org/abs/2612.01797)

    SAVE-CoT是一个无需训练的视觉锚定思维链框架，通过将每个推理步骤视为待验证的声明并进行迭代式证据充分性评估，解决了证据不足与步骤幻觉两大挑战，从而提升视觉问答的可靠性。

    

    视觉锚定思维链将视觉语言模型（VLM）的中间推理步骤锚定于视觉证据，以推进视觉问答（VQA）的发展。然而，当前的方法要么专注于紧密的步骤-证据绑定结构，要么专注于可操作的证据获取，未能将二者整合。尽管利用二者的互补性前景可期，我们进一步识别出这种整合面临的两个关键挑战：(i) 证据不足问题，即当无法确保证据充分性时，逐步绑定反而可能放大推理幻觉；(ii) 步骤幻觉问题，即尽管存在高质量证据，幻觉风险仍会逐步累积。据此，我们提出SAVE-CoT，这是一个无需训练的视觉锚定思维链框架，它将每个推理步骤视为一个待验证的“声明”，必须通过充分的证据加以核实。SAVE-CoT包含(1) 迭代证据评估（IEE），用于评估……（摘要内容在此处被截断）

    arXiv:2612.01797v1 Announce Type: new  Abstract: Visually grounded Chain-of-Thought (CoT) grounds the intermediate reasoning steps of Vision-Language Models (VLMs) in visual evidence to advance Visual Question Answering (VQA). However, current approaches focus on either tight step-evidence binding structure or actionable evidence acquisition, failing to integrate them. Although leveraging their complementarity is promising, we further identify two critical challenges for such integration: (i) Evidence Insufficiency, where stepwise binding could instead amplify reasoning hallucination when evidence sufficiency cannot be ensured; and (ii) Step Hallucination, where the risk of hallucination accumulates despite the presence of high-quality evidence. Accordingly, we propose SAVE-CoT, a training-free visually grounded CoT framework that treats each step as a pending "claim" that must be verified with sufficient evidence. SAVE-CoT comprises (1) Iterative Evidence Evaluation (IEE) that evaluat
    
[^268]: 受控尺度下的叠加与对抗鲁棒性

    Superposition and Adversarial Robustness Under Controlled Scale

    [https://arxiv.org/abs/2612.00222](https://arxiv.org/abs/2612.00222)

    通过控制激活值尺度并采用预注册决策规则，本研究证明对抗训练导致“叠加”度量下降是尺度假象，而有效特征计数在缩放后依然上升，说明尺度因素混淆了以往关于对抗训练与模型可解释性关系的结论。

    

    两篇已发表的研究在对抗训练如何影响“叠加”这一现象上得出矛盾结论：一项发现叠加下降，另一项发现上升；这两种度量都被用于评判鲁棒模型的可解释程度。由于对抗训练会改变权重和激活值的大小，而每种度量都对大小敏感，我们因此研究了尺度的作用：通过将激活值全局重新缩放到统一范数，并采用预先注册的决策规则。在一个玩具模型中，范数匹配的权重惩罚至少能达到与对抗训练相当的鲁棒性，因此两种权重度量的下降只是尺度造成的人为假象；在二十个CIFAR-10的ResNet-18网络上，有效特征计数在重新缩放后依然上升，其斜率仅降低9.5%，而归一化TopK误差同样上升，与其已发表的下降结论相反。由此可见，尺度能够解释玩具模型中权重度量的下降，但无法解释有效特征计数的上升，后者反映的是激活活动的广度而非存储的特征数量。

    arXiv:2612.00222v1 Announce Type: cross  Abstract: Two published measures disagree on how adversarial training affects superposition, one finding that it falls and the other that it rises; each is used to judge the degree to which robust models are interpretable. Since adversarial training changes the size of weights and activations, and each measure responds to size, we investigate the role of scale, with a global rescale of activations to a common norm and a preregistered decision rule. In a toy model, a norm-matched weight penalty is at least as robust as adversarial training, so the fall of both weight measures is a scale artifact; on twenty CIFAR-10 ResNet-18s, the effective feature count still rises under the rescale, with its slope reduced by only 9.5%, and the normalized TopK error also rises, opposite to its published fall. Scale thus explains the fall of the toy's weight measures but not the rise in the effective count, which reads breadth of activity rather than stored featu
    
[^269]: 语义光圈：在竞争性视觉内容下识别结构

    Semantic Apertures: Recognizing Structure Under Competing Visual Content

    [https://arxiv.org/abs/2611.39184](https://arxiv.org/abs/2611.39184)

    该论文提出了“语义光圈”基准数据集，用于评估当目标物体的轮廓孔径透过浓雾暴露无关场景内容时的结构识别能力，发现现有视觉模型在此类竞争性视觉内容下准确率大幅崩溃，而人类识别准确率仍可达69.83%。

    

    物体的轮廓即使在揭示无关视觉内容的情况下，也能为其身份提供线索，就像在起雾的镜子上擦出的形状一样。我们提出了语义光圈，这是一个由100个类别的600张照片构建的14,400张合成图像组成的基准数据集，其中一个由目标衍生的光圈透过浓雾暴露独立分配的场景内容，使我们能够在改变的可见性和视觉外观条件下检验结构识别。在八个冻结检查点上，top-1准确率从孤立结构上的12.44%–65.06%下降到最终合成图像上的0.17%–23.08%。匹配的构建阶梯实验表明，放置阶段在很大程度上保留了识别能力，而准确率在浓雾暴露阶段崩溃。在另一项针对500张选定最终合成图像的十选一人类研究中，图像宏平均准确率达到69.83%。配对干预实验表明，即使暴露内容发生变化，正确的几何形状仍然会增加目标证据。

    arXiv:2611.39184v1 Announce Type: cross  Abstract: An object's outline can provide cues to its identity even when it reveals unrelated visual content, as in a shape wiped into a fogged mirror. We introduce Semantic Apertures, a benchmark of 14,400 composites built from 600 photographs across 100 categories, in which a target-derived aperture exposes independently assigned scene content through heavy fog, allowing us to examine structural recognition under altered visibility and visual appearance. Across eight frozen checkpoints, top-1 accuracy falls from 12.44--65.06% on isolated structure to 0.17--23.08% on final composites. A matched construction ladder shows that the placement stage largely preserves recognition, while accuracy collapses at the heavy-fog stage. In a separate ten-choice human study on 500 selected final composites, image-macro accuracy reaches 69.83%. Paired interventions show that correct geometry still increases target evidence, even as changes to the exposed (carr
    
[^270]: AAAWorld：我们距离用单个提示词生成3A游戏还有多远？

    AAAWorld: How Far Are We From Generating AAA Games With a Single Prompt?

    [https://arxiv.org/abs/2611.38800](https://arxiv.org/abs/2611.38800)

    本文提出了AAAWorld——一个基于人类评估、包含1,001款游戏并覆盖15个主类型和42个次类型的游戏生成基准，通过“先玩后评”协议测量参考达成度（RA），并引入高效淘汰评估（EEE）机制，系统评估大语言模型从单个提示词生成3A级游戏的真实能力。

    

    随着大语言模型（LLM）在编程能力上的进步，复杂游戏生成已成为检验空间推理能力的挑战性试验场。然而，在可运行性之外评估生成游戏的质量仍然困难重重：现有基准主要依赖程序化检查或以LLM作为评判者，忽视了玩家体验的开放性和主观性。我们提出了AAAWorld，这是一个以人为基础的基准，包含1,001款游戏，涵盖15个主要类型和42个次要类型。我们的“先玩后评”协议将同步的游戏录像和输入与人类评分相配对，以测量参考达成度，即相对于参考游戏所达到的质量百分比。我们提出了一种高效淘汰评估（EEE）机制，以便于在简单、中等和困难任务中开展游戏生成评估，并设置了包含15个任务的挑战，比较了五种测试框架和四轮反馈策略。在主研究中，经过认证的标注员……

    arXiv:2611.38800v1 Announce Type: new  Abstract: As Large Language Models (LLMs) advance in programming, complex game generation has emerged as a challenging testbed for spatial reasoning capability. However, evaluating generated games beyond runnability remains difficult: existing benchmarks rely mainly on programmatic checks or LLM-as-judges, overlooking the open-ended, subjective nature of player experience. We introduce AAAWorld, a human-grounded benchmark of 1,001 games across 15 primary and 42 secondary genres. Our play-before-judge protocol pairs synchronized gameplay recordings and inputs with human ratings to measure Reference Attainment (RA), the percentage of quality achieved relative to the reference game. We propose an Efficient Elimination Evaluation (EEE) mechanism to facilitate game generation evaluation across Easy, Medium, and Hard tasks, plus a 15-task challenge comparing five harnesses and four-round feedback strategies. In the main study, certified annotators contr
    
[^271]: MACE：基于记忆增强的冻结视觉语言模型作物病害评估

    MACE: Memory-Augmented Crop-Disease Evaluation of Frozen Vision-Language Models

    [https://arxiv.org/abs/2611.28573](https://arxiv.org/abs/2611.28573)

    MACE提出了一种无需训练的记忆增强方法，通过检索与病害标签配对的症状文本描述来补充冻结视觉语言模型的知识库，且诊断过程中仅查询图像进入模型，在十种作物上将病害诊断准确率从42.8%提升至62.2%。

    

    在植物表型分析领域，作物病害诊断传统上依赖于专家对可见症状的评估，以及针对特定作物或病害定制的模型，而这两者都难以在田间条件下规模化应用。近期的方法为冻结的视觉语言模型提供了基于文献来源的知识库，这些知识库总结了每种病害的典型症状，但很少描述症状在个体病例之间的变化情况。我们提出了MACE（记忆增强的作物病害评估），这是一种无需训练的方法，它通过一个由症状描述与已知病害标签配对组成的记忆库来补充知识库。MACE将查询图像的描述与该记忆库进行匹配，仅检索文本描述和病害标签，因此查询图像是诊断模型所看到的唯一图像。在十种作物上，结合Claude Sonnet 5.5的MACE在分布内相比知识库基线将准确率从42.8%提升至62.2%，并从……（摘要原文在此处截断）

    arXiv:2611.28573v1 Announce Type: cross  Abstract: In plant phenotyping, crop disease diagnosis has traditionally relied on expert assessment of visible symptoms and on models tailored to specific crops or diseases, and both are difficult to scale across field conditions. Recent methods provide frozen vision-language models with source-grounded knowledge bases that summarize the typical symptoms of each disease but describe little of how symptoms vary across individual cases. We introduce MACE (Memory-Augmented Crop-Disease Evaluation), a training-free method that supplements the knowledge base with a memory of symptom descriptions paired with known disease labels. MACE matches a description of the query image against this memory and retrieves only text descriptions and disease labels, so the query is the only image that the diagnosis model sees. Across ten crops, MACE with Claude Sonnet 5.5 improved accuracy over the knowledge-base baseline from 42.8% to 62.2% in distribution and from
    
[^272]: GRACE：用于诊断与改进GraphRAG中知识整合的受控证据干预方法

    GRACE: Controlled Evidence Interventions for Diagnosing and Improving Knowledge Integration in GraphRAG

    [https://arxiv.org/abs/2611.27350](https://arxiv.org/abs/2611.27350)

    该论文提出GRACE基准，通过对证据子图施加切断支持路径、添加干扰项、附加高度数枢纽和反事实答案替换四种受控干预，来诊断GraphRAG知识整合失败的根源，并提出QCFSE-SA方法在不同证据状态下改进模型表现。

    

    GraphRAG将语言模型的参数化知识与检索到的图谱证据相结合，然而总体准确率无法揭示失败究竟源于路径缺失、干扰项，还是与模型自身知识的冲突。我们提出GRACE基准，通过在Wikidata上执行LC-QuAD 2.0查询，并对每个证据子图施加四种受控干预来构建：切断支持路径、添加类型兼容的干扰项、附加高度数枢纽节点，以及用反事实实体替换被支持的答案。问题和选项位置在五种状态下保持固定。经过验证的基准包含4,028个问题和20,140个问题-图谱对。这些对比实验表明：仅基于问题的路由无法区分证据状态，而相关性引导虽能改善可回答的状态，却在支持路径被切断时造成损害——因为相关事实联合起来可能仍不足以回答问题。我们提出QCFSE-SA方法，它结合了类型化（原文摘要在此处截断）

    arXiv:2611.27350v1 Announce Type: new  Abstract: GraphRAG combines a language model's parametric knowledge with retrieved graph evidence, yet aggregate accuracy cannot show whether failures stem from missing paths, distractors, or conflicts with model knowledge. We introduce GRACE, a benchmark built by executing LC-QuAD 2.0 queries over Wikidata and applying four controlled interventions to each evidence subgraph: severing a support path, adding type-compatible distractors, attaching high-degree hubs, and replacing the supported answer with a counterfactual entity. Questions and option positions remain fixed across the five states. The validated benchmark contains 4,028 questions and 20,140 question-graph pairs. These comparisons reveal that question-only routing cannot distinguish evidence states, while relevance guidance can improve answerable states yet hurt when the support path is severed: relevant facts may not jointly suffice to answer. We propose QCFSE-SA, which combines typed 
    
[^273]: 基于差异化Token表示的真实场景语音-声景生成联合语言建模

    Joint Language Modeling for In-the-Wild Speech-Scene Generation with Distinct Token Representations

    [https://arxiv.org/abs/2611.25503](https://arxiv.org/abs/2611.25503)

    提出一种基于大语言模型的框架，利用声源感知的神经音频编解码器从真实场景混合音频中提取差异化对齐的语音与环境Token，并以交错方式联合生成两者，解决了语音与环境声建模混淆及依赖模拟混合数据的问题。

    

    语音-声景生成旨在合成清晰可懂的目标语音，并将其与多样化的环境声音融合为一个连贯的声学场景。该任务在两个方面被认为具有挑战性：其一，语音与环境音频在语义和声学特性上差异显著，但现有方法通常使用单一的混合声学表示对完整场景进行建模；其二，在真实世界的语音场景中，这两种声音密切相关，而传统方法通常依赖于由独立录制音源混合而成的模拟场景。我们提出了一种基于大语言模型（LLM）的框架，用于对语音Token流与环境Token流这两条差异化Token流进行联合建模。其中，一个具备声源感知能力的神经音频编解码器从混合音频中提取时间对齐的语音Token与环境Token，预训练的LLM则以自然语言场景描述为条件，以交错方式生成这两条Token流。

    arXiv:2611.25503v1 Announce Type: cross  Abstract: Speech-scene generation aims to synthesize intelligible target speech together with diverse environmental sounds as a coherent acoustic scene. The task is considered challenging in two respects. Speech and environmental audio differ substantially in their semantic and acoustic characteristics, yet existing approaches typically model the complete scene using a single mixed acoustic representation. At the same time, the two sounds are closely related in real-world speech scenes, whereas conventional approaches usually rely on simulated scenes mixed from independently recorded sources. We propose a large language model (LLM)-based framework for joint modeling of distinct speech and environment token streams. A source-aware neural audio codec extracts temporally aligned speech and environment tokens from mixed audio, and a pretrained LLM generates both token streams in an interleaved fashion conditioned on the natural-language scene descri
    
[^274]: CANDID：面向本地计算机使用代理规范执行的候选驱动干预框架

    CANDID: Candidate-Driven Intervention for Disciplined Execution in Local Computer-Use Agents

    [https://arxiv.org/abs/2611.24977](https://arxiv.org/abs/2611.24977)

    CANDID是一个执行控制框架，通过循环恢复机制和全体一致的DONE门控策略，在易失败的关键节点对本地计算机使用代理实施规范化的执行级干预，显著提升了资源受限环境下的任务成功率。

    

    我们提出了CANDID（Candidate-Driven Intervention for Disciplined Execution，候选驱动干预的规范执行），这是一个执行控制框架，旨在提高本地计算机使用代理（CUA）在资源受限环境中的可靠性。虽然本地CUA在单步动作预测方面具备强大的基线能力，但它们经常在关键节点因僵化的动作循环或过早的DONE决策而失败。CANDID并未通过文本反思施加不精确的认知负担，而是将并行测试时扩展重新用于在稀疏的、易失败的节点上实施规范化的执行级干预。我们引入了一种循环恢复机制来过滤掉重复行为的候选方案，以及一种保守的、要求全体一致的DONE门控策略，即必须达成绝对共识才能终止任务。在OSWorld上的实验表明，CANDID的结构化控制显著提高了成功率，以极小的额外开销超越了基于反馈的替代方案。

    arXiv:2611.24977v1 Announce Type: cross  Abstract: We present CANDID (Candidate-Driven Intervention for Disciplined Execution), an execution-control framework designed to enhance the reliability of local computer-use agents (CUAs) in resource-constrained settings. While local CUAs feature robust baseline proficiency in single-step action prediction, they frequently fail at critical junctions due to rigid action loops or premature DONE decisions. Rather than imposing imprecise cognitive loads through textual reflection, CANDID repurposes parallel test-time scaling into a disciplined, execution-level intervention at sparse, failure-prone points. We introduce a loop-recovery mechanism to filter candidates away from repeated behaviors and a conservative, unanimous DONE gating policy that requires absolute consensus to terminate. Experiments on OSWorld demonstrate that CANDID's structural control significantly improves success rates, outperforming feedback-based alternatives with minimal ex
    
[^275]: 多智能体记忆不一致性：LLM智能体中事实冲突消失之处

    Multi-Agent Memory Inconsistency: Where Factual Conflicts Disappear in LLM Agents

    [https://arxiv.org/abs/2611.22245](https://arxiv.org/abs/2611.22245)

    该论文提出了一个基准测试与证据流分析器来研究多智能体LLM系统中的记忆不一致问题，发现委托虽然提高了冲突事实的检索率（50.2%→68.7%），却反而降低了冲突检测率（16.2%→13.2%），且当冲突信息分散在不同工作智能体的独立上下文中时检测效果最差。

    

    多智能体委托使LLM系统能够将证据收集任务分配给拥有各自独立上下文的多个工作智能体。这带来了一致性挑战：工作智能体检索到的事实可能无法出现在主导智能体用于形成联合结论的证据之中。我们引入了一个基准测试和证据流分析器，通过在Harvey LAB文档审查任务中植入受控的事实冲突来研究多智能体记忆不一致性。在三个模型上汇总、生成开销相当的情况下，相比单智能体执行，要求委托使两条冲突声明的检索率从50.2%提升到68.7%，然而冲突检测率却从16.2%下降到13.2%。在此设置中，工作智能体仅在35.2%的检索到的冲突对中同时报告两条声明；汇总的匹配比较显示，当同一工作智能体读到两条冲突声明时，检测率高于单智能体执行，而当冲突声明分散在不同工作智能体之间时，检测率则低于单智能体执行。（摘要在此处截断）

    arXiv:2611.22245v1 Announce Type: new  Abstract: Multi-agent delegation lets LLM systems distribute evidence collection across workers with separate contexts. This creates a consistency challenge: facts retrieved by workers may be missing from the evidence available to the lead for a joint conclusion. We introduce a benchmark and evidence-flow profiler for studying multi-agent memory inconsistency through controlled factual conflicts in Harvey LAB document-review tasks. Pooled across three models with comparable generation spending, requiring delegation increases retrieval of both conflicting claims from 50.2% to 68.7% relative to single-agent execution, yet conflict detection falls from 16.2% to 13.2%. Within this setting, workers report both claims for only 35.2% of retrieved pairs, and pooled matched comparisons show higher detection than single-agent execution when one worker reads both claims but lower detection when the claims are split across workers. Worker-to-lead handoffs are
    
[^276]: 更多基因，更快推理：基于组织学图像的高效大规模基因面板空间转录组预测

    More Genes, Faster Inference: Efficient Large-Panel Spatial Transcriptomics Prediction from Histology

    [https://arxiv.org/abs/2611.17899](https://arxiv.org/abs/2611.17899)

    本文提出GeneFlow框架，将流匹配生成建模与结构化多模态融合相结合，直接从组织学图像预测空间基因表达，突破了以往方法局限于固定小基因面板、架构复杂的瓶颈，实现了高效的大规模基因面板空间转录组预测。

    

    空间转录组学（ST）预测旨在直接从组织图像推断空间分辨的基因表达谱。这是一个具有挑战性的问题，目前通常需要借助复杂的模型架构、额外的输入和繁琐的训练流程来解决，且往往局限于固定的小规模基因面板。这引出了一个自然的问题：是否存在一种高效的大规模基因面板ST预测方法？在此，我们提出了GeneFlow，一个更简单却高效的大规模空间基因表达预测框架，它将流匹配生成建模与结构化多模态融合统一起来。具体而言，GeneFlow首先通过组织学分词器和基因分词器，在空间位点上对组织学形态和跨基因相互作用进行编码。该模型直接预测空间基因表达，而非中间速度场，并采用基于速度的流匹配目标进行训练。

    arXiv:2611.17899v1 Announce Type: cross  Abstract: Spatial transcriptomics (ST) prediction from histology aims to infer spatially resolved gene expression profiles directly from tissue images. This is a challenging problem that is currently often addressed with complicated model architectures, additional inputs, and complicated training procedures, while remaining limited to fixed, small gene panels. This raises a natural question: Is there an efficient method for large-panel ST prediction? Here, we present GeneFlow, a simpler yet effective framework for large-scale spatial gene expression prediction that unifies flow-matching generative modeling with structured multimodal fusion. Specifically, GeneFlow first encodes both histological morphology and cross-gene interactions in spatial spots through histology and gene tokenizers. The model directly predicts spatial gene expression, rather than an intermediate velocity field, while being trained with a velocity-based flow-matching objecti
    
[^277]: CARE-Drive：面向自车轨迹的耦合交替精化方法

    CARE-Drive: Coupled Alternating Refinement for Ego-trajectories

    [https://arxiv.org/abs/2611.15360](https://arxiv.org/abs/2611.15360)

    CARE-Drive将轨迹精化分解为路径点残差修正与以位置为条件的航向生成的耦合交替精化框架，实现了位置和航向的专门化建模，从而提升了端到端自动驾驶VLA模型的轨迹预测质量。

    

    视觉-语言-动作（VLA）模型为端到端自动驾驶带来了多模态理解能力和世界知识。为了进一步提升预测轨迹的质量，现有研究引入了候选轨迹精化、残差去噪和token修正等方法。然而，这些方法通常侧重于对整个轨迹进行统一精化，对不同物理量及其相互作用关注有限。我们进一步研究了轨迹精化中的物理量专门化与协调问题，聚焦于位置和航向角这两个量，以实现更简单、更直观的修正建模。为此，我们提出了CARE-Drive（面向自车轨迹的耦合交替精化），该方法将轨迹精化分解为路径点残差修正和以位置为条件的航向生成两个部分。通过模仿学习和未来token辅助任务，骨干网络提供预测表示和基础轨迹。

    arXiv:2611.15360v1 Announce Type: cross  Abstract: Vision-language-action (VLA) models bring multimodal understanding and world knowledge to end-to-end autonomous driving. To further improve the quality of predicted trajectories, existing studies introduce candidate refinement, residual denoising, and token correction. However, these methods typically focus on unified refinement of the entire trajectory, paying limited attention to the distinct physical quantities and their interactions. We further investigate physical specialization and coordination in trajectory refinement, centering on position and heading for simpler and more intuitive correction modeling. To this end, we propose CARE-Drive (Coupled Alternating Refinement for Ego-trajectories), which decomposes trajectory refinement into waypoint residual correction and position-conditioned heading generation. Through imitation learning and a future-token auxiliary task, the backbone provides predictive representations and a base t
    
[^278]: 面向Stable Diffusion的架构内来源归因：一项新任务及其基准数据集与基线方法

    Intra-Architecture Source Attribution for Stable Diffusion: A New Task with Benchmark Dataset and Baseline

    [https://arxiv.org/abs/2611.06000](https://arxiv.org/abs/2611.06000)

    本文提出了新任务IntrAA-SD，旨在区分共享相同架构但经过不同微调的Stable Diffusion模型，并提供了首个包含14万张图像的基准数据集及基线方法。

    

    设计能够将生成图像归因到其源模型的系统，近来已成为人工智能研究的一个重要领域。现有大多数与图像来源归因相关的数据集和系统，主要针对检测源模型的架构特征。与此不同，本文聚焦于Stable Diffusion，提出了一项新颖的任务——IntrAA-SD（面向Stable Diffusion的架构内来源归因），该任务中需要区分的源模型共享相同的架构骨干，仅因微调而彼此不同。所提出的任务与拥有相同架构的微调生成器的兴起相契合，例如Juggernaut XL和RealVis XL，它们都是Stable Diffusion XL（SDXL）的微调版本。我们提供了首个此类包含14万张图像的基准数据集，其中包含由SDXL不同微调版本生成的图像，以及域内和分布外提示词。此外，我们还提供了一个基线框架。

    arXiv:2611.06000v1 Announce Type: cross  Abstract: Designing systems that attribute a generated image to its source model has lately become a major area of AI research. Most existing datasets and systems related to image source attribution are targeted towards the detection of architectural signatures of the source models. Distinct from this, focusing on stable diffusion, we introduce a novel task, IntrAA-SD, Intra-Architecture source Attribution for Stable Diffusion, where the source models to be differentiated share the same architectural backbone and differ only due to fine-tuning. The proposed task aligns with the emergence of fine-tuned generators having the same architecture, like Juggernaut XL and RealVis XL, which are fine-tuned versions of Stable Diffusion XL (SDXL). We provide a first-of-its-kind $140$K-image benchmark dataset containing images generated from different fine-tunes of SDXL, along with in-domain and out-of-distribution prompts. We also provide a baseline framewo
    
[^279]: MarkovSim：一种具有有界上下文的LLM智能体框架，用于长时程计算仿真

    MarkovSim: an LLM Agent Harness with Bounded Context for Long-Horizon Computational Simulation

    [https://arxiv.org/abs/2610.35349](https://arxiv.org/abs/2610.35349)

    MarkovSim是一种面向长时程计算仿真的LLM智能体框架，其核心创新在于将上下文管理内置于工作流中——通过预定义模式的记忆系统存储工作流记录，并在有限状态机状态转换的边界处构建紧凑的进度表示作为智能体上下文，在有限元分析的六个基准问题上18次运行通过了16次。

    

    近期研究已将大语言模型（LLM）智能体系统应用于计算仿真工作流。此类工作流具有长时程特性，因此产生的信息可能超出LLM单次可推理的范围，即其上下文窗口。因此，上下文管理至关重要，然而现有系统要么忽视了这一问题，要么仅将其视为辅助机制而非研究对象。本文提出了MarkovSim，一个面向长时程计算仿真的LLM智能体框架，其核心是内置于工作流中的上下文管理方案。工作流记录被写入一个具有预定义模式的记忆系统中，并在工作流定义的边界处（即有限状态机的状态转换时），从中构建解决方案进度的紧凑表示作为智能体的上下文。该方案在有限元分析上实例化，并在六个基准问题上进行评估，MarkovSim在18次运行中通过了16次，并正确……

    arXiv:2610.35349v1 Announce Type: cross  Abstract: Recent studies have applied large language model (LLM) agent systems to computational simulation workflows. Such workflows are long-horizon, so the information generated can exceed what an LLM can reason over at once, its context window. Context management is therefore essential, yet existing systems have either neglected it or treated it as a supporting mechanism rather than a subject of study. This paper presents MarkovSim, an LLM agent harness for long-horizon computational simulation, whose core is a context management scheme built into the workflow. The workflow record is written to a memory system with a predefined schema, and at workflow-defined boundaries, namely the state transitions of a finite-state machine a compact representation of the solution progress is constructed from it as the agent's context. Instantiated on finite element analysis and evaluated on six benchmark problems, MarkovSim passed 16 of 18 runs and correcte
    
[^280]: 透明上下文压缩提升编码代理的承诺遵循度并减少自信错误

    Transparent Context Compaction Improves Commitment Adherence and Reduces Confident Errors in Coding Agents

    [https://arxiv.org/abs/2610.20116](https://arxiv.org/abs/2610.20116)

    该论文提出了透明上下文压缩方法 transparent-compact，通过逐字保留对话文本、明确标记信息丢失位置并提供恢复工具，使编码代理的上下文压缩过程透明化，从而提升对承诺的遵循度并减少自信错误。

    

    长时编码代理会话会超出模型的上下文窗口，因此代理需要进行压缩：较早的历史记录会被更短的内容所替代，通常是由模型撰写的摘要。摘要会进行选择和改写，而代理无法看到丢失了什么。我们设计了 transparent-compact，这是一种面向开源 Pi 编码代理的确定性压缩方法，旨在使这些信息损失变得透明。它逐字保留用户和助手的文本内容，明确标记压缩剥离信息的位置，并提供一种工具来恢复这些信息。我们预期轻量级模型在识别和恢复缺失信息方面最需要帮助。我们在四个模型上（从本地运行的 Qwen4-35B-A3B 到 GPT-6.2 Sol）将 transparent-compact 与 Pi 默认的模型撰写摘要以及广泛使用的确定性替代方案 pi-vcc 进行了比较。在针对承诺（来自真实编码会话的约束和决策）的探测测试中，我们统计了自信错误：即代理给出答案或……（摘要截断于此）

    arXiv:2610.20116v2 Announce Type: replace  Abstract: Long coding agent sessions outgrow the model's context window, so agents compact: older history is replaced by something shorter, usually a model-written summary. A summary selects and rewords, and the agent cannot see what was lost. We designed transparent-compact, a deterministic compaction method for the open-source Pi coding agent, to make these losses transparent. It keeps user and assistant prose verbatim, explicitly flags where compaction has stripped information and provides a tool to recover it. We expect lightweight models to need the most help recognising and recovering missing information. We compare transparent-compact with Pi's default model-written summary and with pi-vcc, a widely used deterministic alternative, on four models ranging from Qwen4-35B-A3B running locally to GPT-6.2 Sol. On probes of commitments (constraints and decisions from real coding sessions), we count confident errors: the agent gives an answer or
    
[^281]: 基于数据流的主动学习与协同神经网络实现数据高效的部分逆向设计：汽车玻璃导槽案例研究

    Stream-Based Active Learning with Cooperative Neural Networks for Data-Efficient Partial Inverse Design: An Automotive Glass Run Channel Case Study

    [https://arxiv.org/abs/2610.09848](https://arxiv.org/abs/2610.09848)

    该研究提出CoNN-AL框架，将基于数据流的主动学习与协同神经网络-去噪自编码器相结合，利用蒙特卡洛dropout估计预测不确定性并实时筛选最有价值的仿真样本进行标注，在汽车玻璃导槽的部分逆向设计中以远小于90多万总样本的标注量实现了数据高效的逆向设计。

    

    工程中的逆向设计常常面临一个简单的问题：每个带标签的训练样本都必须通过昂贵的仿真来生成，因此构建大型数据集既缓慢又成本高昂。本研究针对部分逆向设计中的这一问题展开，即仅指定部分设计变量，其余变量需通过推断来确定以达到目标性能值。我们提出了CoNN-AL，这是一个数据高效的部分逆向设计框架，它在带去噪自编码器的协同神经网络（CoNN-DAE）基础上加入了基于数据流的主动学习。该模型通过蒙特卡洛dropout估计预测不确定性，并利用其实时判断哪些新传入的候选样本值得标注，从而使有限的标注预算花在信息量最大的设计上。我们在一个包含超过90万个独特仿真设计的真实汽车玻璃导槽数据集上验证了该框架。仅使用2万个主动选择的标签……

    arXiv:2610.09848v1 Announce Type: new  Abstract: Inverse design in engineering often runs into a simple problem. Each labeled training sample must be produced through expensive simulation, so building a large dataset is slow and costly. This study addresses that problem for partial inverse design, where only some design variables are specified and the rest must be inferred to reach a target performance value. We propose CoNN-AL, a framework for data-efficient partial inverse design that adds stream-based active learning to the Cooperative Neural Network with Denoising Autoencoder (CoNN-DAE). The model estimates predictive uncertainty through Monte Carlo dropout and uses it to decide, in real time, which incoming candidate samples are worth labeling, so the limited labeling budget is spent on the most informative designs. We validate the framework on a real-world automotive glass run channel dataset of more than 900,000 unique simulated designs. With only 20,000 actively selected labels
    
[^282]: EMHO：基于经验轨迹的具身智能体框架优化

    EMHO: EMbodied Agent Harness Optimization via Experience Traces

    [https://arxiv.org/abs/2610.08432](https://arxiv.org/abs/2610.08432)

    提出自演化框架EMHO，让具身智能体在模型冻结的前提下，通过分析经验轨迹和框架历史直接自我优化外部框架，并以EMHO-Merge解决单一共享框架跨多个子任务优化的权衡问题。

    

    改进具身智能体的研究通常侧重于通过训练来优化底层模型，而控制规划、上下文和工具使用的周边智能体框架（harness）则通常依靠人工工程化设计。我们提出疑问：在稀疏的环境反馈下，这一框架能否直接从经验轨迹中进行自我改进。我们提出具身智能体框架优化方法EMHO，这是一个自演化框架，它在保持具身模型冻结不变的情况下，通过分析执行轨迹和先前的框架历史来迭代地修订其框架。EMHO的优化超越了技能或恢复提示的范畴，能够修改智能体监控进度、使用视觉工具、将观察结果落地以及响应失败的方式。为了用单一框架支持多个子任务，我们进一步引入EMHO-Merge，通过利用回合级别的收益与损失来指导基于证据的框架精化，从而解决跨子任务联合优化单一共享框架时的权衡问题。

    arXiv:2610.08432v1 Announce Type: new  Abstract: Improving embodied agents often focuses on optimizing the underlying model through training, while the surrounding agent harness that controls planning, context, and tool use is typically engineered. We ask whether this harness can instead improve itself directly from experience traces under sparse environmental feedback. We propose EMbodied Agent Harness Optimization (EMHO), a self-evolving framework that keeps the embodied model frozen and iteratively revises its harness by analyzing execution trajectories and prior harness history. EMHO optimizes beyond skills or recovery prompts, modifying how the agent monitors progress, uses vision tools, grounds observations, and responds to failures. To support multiple subtasks with a single harness, we introduce EMHO-Merge, which addresses trade-offs in jointly optimizing a single shared harness across subtasks by using episode-level gains and losses to guide evidence-supported refinement of wh
    
[^283]: 可扩展、可迁移的数据选择元网络需要不同的损失函数（以及为什么显而易见的选择是有问题的）

    Scalable, Transferable Meta-network for Data Selection Requires a Different Loss (and Why the Obvious Choice is Problematic)

    [https://arxiv.org/abs/2610.02092](https://arxiv.org/abs/2610.02092)

    该论文提出TESS框架，通过引入逐点价值匹配（PVM）这一新损失目标，解决了将选择网络直接嵌入现有元学习数据选择目标时出现的权重抑制、优化不稳定和泛化差的问题，实现了可扩展且可跨数据集强迁移的数据选择。

    

    数据选择对于在海量且异构的语料库上训练大语言模型至关重要。面向训练数据选择的元学习（MTS）通过从目标验证目标中学习数据权重，为启发式评分提供了一种有原则的替代方案，但现有方法在细粒度估值与对未见数据的可迁移性之间面临权衡。一个自然的解决方案是用选择网络取代逐样本权重。然而，我们发现将这样的网络直接引入现有的MTS目标会导致优化不稳定和泛化能力差，这是由权重抑制以及对易学习特征的持续依赖所造成的。为了解决这些问题，我们提出了可迁移样本评分与选择（TESS），这是一个建立在逐点价值匹配目标（PVM）之上的可扩展数据选择框架。在大语言模型安全性和针对性指令微调上的实验展示了跨数据集的强迁移能力……

    arXiv:2610.02092v1 Announce Type: cross  Abstract: Data selection is critical for training large language models on massive and heterogeneous corpora. Meta-learning for Training-data Selection offers a principled alternative to heuristic scoring by learning data weights from a target validation objective, but existing methods face a trade-off between fine-grained valuation and transferability to unseen data. A natural solution is to replace per-sample weights with a selection network. However, we find that directly incorporating such a network into existing MTS objectives leads to unstable optimization and poor generalization, caused by weight suppression and persistent reliance on easy-to-learn features. To address these issues, we propose Transferable Example Scoring and Selection (TESS), a scalable data-selection framework built on a Pointwise Value Matching objective (PVM). Experiments on LLM safety and targeted instruction tuning demonstrate strong transfer across datasets, from s
    
[^284]: 无最大终端成分（MEC）MDP中可达性问题的Q学习

    Q-Learning for Reachability in MEC-Free MDPs

    [https://arxiv.org/abs/2610.01781](https://arxiv.org/abs/2610.01781)

    提出首个面向无MEC（最大终端成分）MDP可达性问题的无模型Q学习算法Quasar，无需估计转移概率即可渐近收敛到最优策略，并将内存占用从O(|S|²|A|)降至O(|S||A|)。

    

    强化学习（RL）对可达性规范的处理是序贯决策领域的基础问题。先前的工作已经建立了向最优策略的渐近收敛保证，但仅限于基于模型的方法，这类方法必须显式估计底层马尔可夫决策过程（MDP）的转移概率。我们提出了Quasar，这是首个在无非终端最大终端成分（MEC）的MDP片段上具备渐近保证的无模型可达性算法——而该片段是一个基本构建模块，任何MDP都可通过标准的MEC商化简归结于此。我们的算法遵循经典的Q学习框架，使用时序差分更新即可收敛到最优策略，全程无需学习转移概率。由此得到的学习器将内存占用从基于模型方法所需的O(|S|²|A|)降低到O(|S||A|)。在标准化的定量验证基准测试集上，我们的算法收敛到最优（策略）……

    arXiv:2610.01781v1 Announce Type: new  Abstract: Reinforcement learning (RL) for reachability specifications is fundamental to sequential decision-making. Prior work establishes asymptotic convergence to optimal policies, but only through model-based methods that must explicitly estimate the transition probabilities of the underlying Markov Decision Process (MDP). We present Quasar, the first model-free algorithm with asymptotic guarantees for reachability on the fragment of MDPs free of non-terminal maximal end components (MECs), a building block to which every MDP reduces by the standard MEC quotient. Our algorithm follows the classical Q-learning approach, using temporal-difference updates to converge to an optimal policy without ever learning the transition probabilities. The resulting learner reduces the memory footprint from the O(|S|^2|A|) that model-based methods require to O(|S||A|). On the standardized Quantitative Verification Benchmark Set, our algorithm converges to the op
    
[^285]: 可解释但脆弱？概念瓶颈模型在几何-语义扰动下的鲁棒性

    Interpretable but Fragile? Robustness of Concept Bottlenecks under Geometric-Semantic Perturbations

    [https://arxiv.org/abs/2609.38625](https://arxiv.org/abs/2609.38625)

    该论文提出了一个基于生成器的统一评估框架，首次将潜空间中的连续几何扰动与概念空间中的离散语义干预区分开来，从经验性与可认证两个层面系统比较概念瓶颈模型与标准分类器的鲁棒性，从而调和了此前相互矛盾的研究结论。

    

    概念瓶颈模型（CBMs）旨在提供可解释的中间表示，然而此类瓶颈如何影响模型鲁棒性仍不明确，现有研究报告的结果不一致，有时甚至相互矛盾。我们认为，这些分歧源于将不同的鲁棒性概念与扰动模式混为一谈，而非对概念瓶颈模型本身存在根本性分歧。为厘清这些因素，我们提出了一个基于生成器的评估框架，使标准分类器与概念瓶颈模型能够在两类截然不同的扰动下进行受控比较：潜空间中的连续几何扰动与概念空间中的离散语义干预。在该框架内，我们一方面通过预测与概念级敏感性指标对鲁棒性进行经验性评估，另一方面利用潜空间与概念空间中的随机平滑进行可认证的鲁棒性评估。在一系列实验中，我们调和了此前……（原文摘要在此处截断）

    arXiv:2609.38625v1 Announce Type: cross  Abstract: Concept Bottleneck Models (CBMs) are designed to provide interpretable intermediate representations, yet how such bottlenecks affect robustness remains unclear, with existing studies reporting mixed and sometimes contradictory findings. We argue that these discrepancies arise from conflating different robustness notions and perturbation regimes, rather than from fundamental disagreements about CBMs themselves. To disentangle these factors, we introduce a generator-based evaluation framework that enables controlled comparisons between standard classifiers and CBMs under two distinct perturbation types: continuous geometric perturbations in latent space and discrete semantic interventions in concept space. Within this framework, we evaluate robustness both empirically, via prediction and concept-level sensitivity metrics, and certifiably, using randomized smoothing in latent and concept spaces. Across experiments, we reconcile previously
    
[^286]: MatToolBench：在真实材料科学工作流程中对多模态智能体进行基准测试

    MatToolBench: Benchmarking Multimodal Agents in Real-World Materials Science Workflows

    [https://arxiv.org/abs/2609.37053](https://arxiv.org/abs/2609.37053)

    MatToolBench是首个在真实环境中评估多模态GUI智能体操作专业材料科学软件能力的基准，包含204个跨10种工具的任务，涵盖GUI操作、OriginPro脚本和代码查询三种模态，并通过专家设计的细粒度评分标准实现可解释的部分得分评估。

    

    多模态GUI智能体在通用软件基准测试中已取得令人瞩目的成果，但它们操作专业科学软件的能力在很大程度上仍未被探索。在材料科学领域，稀疏的领域特定网络数据、专业化的界面以及隐性的工作流程惯例，造成了通用预训练难以弥补的盲区。我们提出了MatToolBench，这是首个在真实环境中评估多模态GUI智能体操作专业材料科学软件能力的基准，包含跨10种工具的204个任务，涵盖三种模态：GUI操作、OriginPro脚本编写以及基于代码的数据库查询，全部在Windows 11虚拟机中执行。每个任务由领域专家分解为细粒度的子标准，从而实现可解释的部分得分评分；我们多层次评估流程中的GUI组件达到了0.98的平均F1值。对于OriginPro绘图任务，我们进一步开展了人类-大语言模型（摘要在此处截断）……

    arXiv:2609.37053v1 Announce Type: new  Abstract: Multimodal GUI agents have achieved impressive results on general software benchmarks, yet their ability to operate professional scientific software remains largely unexplored. In materials science, sparse domain-specific web data, specialized interfaces, and tacit workflow conventions create blind spots that general-purpose pretraining cannot readily bridge. We present MatToolBench, the first real-environment benchmark for evaluating multimodal GUI agents on professional materials science software, comprising 204 tasks across 10 tools in three modalities: GUI operation, OriginPro scripting, and code-based database queries, all executed inside a Windows 11 VM. Each task is decomposed into fine-grained sub-criteria by domain experts, enabling interpretable partial-credit scoring; the GUI component of our multi-level evaluation pipeline achieves an average F1 of 0.98. For OriginPro figure-generation tasks, we further conduct a human-LLM ag
    
[^287]: 你的不确定性图错了，还是它的目标错了？Tweedie对角线的精确诊断与一种无梯度替代方案

    Is your uncertainty map wrong, or is its target? Exact diagnostics for the Tweedie diagonal, and a gradient-free alternative

    [https://arxiv.org/abs/2609.33786](https://arxiv.org/abs/2609.33786)

    该论文首次精确计算了Tweedie后验协方差的对角线，发现其在部分真实图像条件下与均值预测误差呈负相关（瓶颈在于目标本身而非估计器），并提出无梯度的T-PT残差探针作为替代方案。

    

    扩散模型能够从基线图像预测后续的医学扫描，但临床医生需要一张逐体素的图来标示预测中哪些位置是可信的。许多此类不确定性图是对Tweedie后验协方差对角线的近似，而它们的评估又是以该对角线的另一种近似为基准的，因此究竟限制性能的是估计器还是目标本身，目前尚不清楚。我们在十四种模型-语料库条件下的六个检查点上计算了精确的对角线。在M=200时，Hutchinson方法在各处以至少0.92的秩一致性追踪精确对角线；然而，在十四个条件中的四个——全部是两个无条件像素空间检查点的真实图像条件——精确对角线与均值预测的误差呈负相关，最低达到-0.13，因此一个忠实的估计器会复现这一反转。由此可知，在这些条件下，限制因素是目标本身。随后，我们提出了Tweedie Probe-Tangent（T-PT），一种无梯度的残差探针，它反复地对一个模型支持的预测进行扰动……

    arXiv:2609.33786v2 Announce Type: replace  Abstract: A diffusion model can predict a follow-up medical scan from a baseline, but a clinician needs a per-voxel map of where that prediction can be trusted. Many such maps approximate the diagonal of the Tweedie posterior covariance, and are evaluated against another approximation of it, so whether the estimator or the target limits them is unclear. We compute the exact diagonal on six checkpoints across fourteen model-corpus conditions. Hutchinson at M=200 tracks it at rank agreement of at least 0.92 everywhere, yet in four of the fourteen, all of them real-image conditions of two unconditional pixel-space checkpoints, the exact diagonal is anti-correlated with the error of the mean prediction, reaching -0.13, so a faithful estimator reproduces that reversal. The limiting factor there is therefore the target.   We then introduce Tweedie Probe-Tangent (T-PT), a gradient-free residual probe that corrupts one model-supported prediction repea
    
[^288]: 从兴趣到语义ID：面向生成式推荐的基于检索的信用分配

    From Interests to Semantic IDs: Retrieval-Grounded Credit Assignment for Generative Recommendation

    [https://arxiv.org/abs/2609.29983](https://arxiv.org/abs/2609.29983)

    提出基于检索的查询归因方法，为每条推理轨迹分配可追溯的兴趣级信用，从而解决生成式推荐训练中稀疏精确匹配SID奖励导致的信用分配缺口问题。

    

    语义ID（SIDs）将目录中的每个物品编码为一段简短的token序列，使生成式推荐器能够以自回归方式预测下一个物品。推理增强的变体（一种日益普遍的扩展形式）会先生成一段文本推理轨迹，再通过束搜索解码出下一个物品的SID。这类推荐器通常在精确匹配SID奖励下采用组相对策略优化进行训练，而这种奖励在大规模目录中非常稀疏。由此产生两种失败模式：当一组rollout全部未命中目标时，该组的优势为零，不产生任何学习信号；而共享相同SID奖励的rollout无论其推理轨迹差异多大，都会获得完全相同的优势。在这两种情况下，奖励仅反映解码出的SID，而从不反映产生该SID的推理过程，从而造成信用分配缺口。我们通过基于检索的查询归因来弥合这一缺口：每条轨迹被结构化为一个历史摘要、一组兴趣假设以及……

    arXiv:2609.29983v1 Announce Type: cross  Abstract: Semantic IDs (SIDs) encode each catalog item as a short token sequence, enabling generative recommenders to predict the next item autoregressively. Reasoning-enhanced variants, an increasingly common extension, first generate a textual trace and then decode a next-item SID by beam search. Such recommenders are commonly trained with group-relative policy optimization under an exact-match SID reward, which is sparse in large catalogs. Two failure modes follow. When all rollouts in a group miss the target, the group yields zero advantage and no learning signal. Rollouts sharing the same SID reward receive identical advantages, however much their traces differ. In both cases the reward reflects only the decoded SID, never the reasoning that produced it. This creates a credit-assignment gap.   We address this gap with retrieval-grounded query attribution. Each trace is structured into a history summary, a set of interest hypotheses, and a f
    
[^289]: 基于语义ID学习生成式推荐的更优推理

    Learning Better Reasoning for Generative Recommendation with Semantic IDs

    [https://arxiv.org/abs/2609.29973](https://arxiv.org/abs/2609.29973)

    提出Evo-Rec三阶段框架，使生成式推荐系统能够筛选有效的推理轨迹并从自身生成中逐步学习更优的推理，从而避免低质量推理误导物品生成并提升推荐性能。

    

    生成式推荐将物品检索重新表述为序列生成任务，使统一模型能够直接从用户的交互历史中生成下一个物品。语义ID通过将每个物品表示为离散编码，使语义相关的物品之间能够共享知识，从而让这一范式变得高效且可扩展。最近的研究在语义ID生成之前引入显式推理，帮助模型总结用户兴趣并推断可能的偏好转变。然而，推理并不天然有益：不准确或缺乏信息量的推理可能会误导后续的物品生成，最终降低推荐性能。这引出了一个核心挑战：推荐系统如何选择并学习有效的推理轨迹，并从自身生成的内容中逐步演进出更好的推理？在这项工作中，我们提出了Evo-Rec，一个用于学习更优推理并进一步提升推荐性能的三阶段框架。

    arXiv:2609.29973v1 Announce Type: cross  Abstract: Generative recommendation reformulates item retrieval as sequence generation, allowing a unified model to directly generate the next item from a user's interaction history. Semantic IDs further make this paradigm effective and scalable by representing each item as discrete codes, enabling knowledge sharing among semantically related items. Recent studies introduce explicit reasoning before Semantic-ID generation, helping models summarize user interests and infer possible preference transitions. However, reasoning is not inherently beneficial: Inaccurate or uninformative reasoning may mislead subsequent item generation and ultimately degrade recommendation performance. This raises a central challenge: how can a recommender select and learn effective reasoning traces and progressively evolve toward better reasoning from its own generations? In this work, we propose Evo-Rec, a three-stage framework for learning better reasoning and furthe
    
[^290]: 科学中的人工智能：早期洞见

    AI in Science: Early Insights

    [https://arxiv.org/abs/2609.28504](https://arxiv.org/abs/2609.28504)

    该论文通过分析1500万次Gemini交互、2600多个专业AI模型和600多名科学家的调查数据，首次提供了科学家使用AI的大规模实证证据，发现AI在科学界已被广泛采用，且LLM与专业模型互为补充而非替代。

    

    科学进步是经济增长与繁荣的关键驱动力。人们对人工智能对科学的影响充满期待，同时也存在担忧，但迄今为止相关数据却很少。我们从三个数据来源提供了关于这一问题的早期洞见：1500万次Gemini交互的样本、一份涵盖各学科的2600多个专业AI模型清单，以及对600多名科学家的调查。我们将这些数据映射到一个新的科学任务分类体系中，以研究科学家如何使用人工智能。研究得出四个主要发现。首先，我们发现AI的采用率和覆盖面非常广泛：科学家比大多数其他职业更多地使用AI。专业AI模型具有广泛的学科覆盖面且被高度引用。接受调查的科学家中有近一半报告每天使用某种形式的AI。其次，我们记录了LLM（通过Gemini使用情况来衡量）与专业模型互为补充的证据——LLM被用于通用分析、编程和稿件准备，而……

    arXiv:2609.28504v1 Announce Type: cross  Abstract: Scientific progress is a key driver of economic growth and prosperity. There is great excitement - but also concerns - about the impacts of AI on science, but so far little data. We provide early insights on this from three data sources: a sample of 15 million Gemini interactions, an inventory of over 2,600 specialized AI models across disciplines, and a survey of over 600 scientists. We map these data to a new taxonomy of scientific tasks to study how scientists are using AI. Four main findings emerge. First, we find broad adoption and coverage: scientists use AI more than most other occupations. Specialized AI models have broad disciplinary coverage and are highly cited. Nearly half of the scientists surveyed report using some form of AI every day. Second, we document evidence that LLMs (proxied through Gemini usage) and specialized models act as complements-- LLMs are used for general analysis, coding, and manuscript preparation, wh
    
[^291]: Video-HopChain：面向视频推理模型的多跳问题与置信度门控探索

    Video-HopChain: Multi-Hop Questions and Confidence-Gated Exploration for Video Reasoning Models

    [https://arxiv.org/abs/2609.25773](https://arxiv.org/abs/2609.25773)

    该论文提出 Video-HopChain，首次将多跳问题合成引入视频领域，通过串联三到六个是非题并以整数之和作为可精确验证的最终答案，构建了含 22,550 个多跳视频问题及基准的数据集，为视频推理模型的 RLVR 训练提供长视觉证据链并暴露累积性推理错误。

    

    arXiv:2609.25773v3 公告类型：replace-cross 摘要：HopChain 已在静态图像上证明，多跳数据合成能够改善视觉-语言推理，因为长思维链推理会暴露那些随步骤不断累积的错误，而大多数用于可验证奖励强化学习的数据很少要求一条视觉证据链，因此这些弱点很可能得不到暴露。我们在视频领域观察到了同样的问题，而该框架尚未在视频领域被探索过。为此，我们构建了 Video-HopChain，这是一个基于 13,378 个视频、包含 22,550 个多跳视频问题的数据集，并附带一个由 1,000 个问题组成的留存基准测试集。每个问题将关于同一视频中若干时刻的三到六个是非题串联起来，且每个是非题根据其答案产生两个整数中的一个。最终答案是这些整数之和，因此对该和的精确匹配即可提供 RLVR 所需的可验证奖励。我们首先在标准视频数据集上使用 GRPO 训练 Qwen3-VL-8B，随后进行第二次……（原文摘要至此截断）

    arXiv:2609.25773v3 Announce Type: replace-cross  Abstract: HopChain has shown on still images that multi-hop data synthesis improves vision-language reasoning, because long chain-of-thought reasoning exposes errors that compound across steps, while most data used for reinforcement learning with verifiable rewards (RLVR) rarely demands a chain of visual evidence, so these weaknesses are likely to stay unexposed. We observe the same problem in video, where this framework has not yet been explored. We therefore build Video-HopChain, a dataset of 22,550 multi-hop video questions over 13,378 videos, together with a held-out benchmark of 1,000 questions. Each question chains three to six yes/no questions about moments in one video, and each yields one of two integers depending on its answer. The final answer is the sum of these integers, so an exact match on that sum gives the verifiable reward that RLVR needs. We first train Qwen3-VL-8B with GRPO on a standard video dataset, and a second st
    
[^292]: MOCC-R1：强化多模态心理咨询师响应生成中的推理-响应一致性

    MOCC-R1: Reinforcing Reasoning-Response Consistency for Multimodal Counselor Response Generation

    [https://arxiv.org/abs/2609.17180](https://arxiv.org/abs/2609.17180)

    该研究构建了包含200多小时由154名认证咨询师进行的真实多模态心理咨询对话语料库MOCC，并提出MOCC-R1两阶段框架，通过显式优化咨询推理与生成响应之间的一致性来提升多模态心理咨询师响应生成的可靠性。

    

    多模态心理咨询师响应生成（MCRG）旨在从多模态对话历史中生成合适的心理咨询师响应。该领域的发展受限于两个差距：首先，现有数据集很少捕捉由合格咨询师进行的、持续的真实心理咨询互动；其次，现有方法没有显式优化咨询推理与生成响应之间的一致性，这可能损害MCRG系统的可靠性。因此，我们引入了MOCC，一个包含超过200小时互动的多模态心理咨询对话语料库，涉及154名经过资质认证的咨询师。基于MOCC，我们提出了MOCC-R1，一个用于优化推理-响应一致性的两阶段框架。冷启动监督微调训练模型生成结构化轨迹，包括来访者状态理解、将咨询原则与计划行动相联系的响应意图，以及最终的响应。

    arXiv:2609.17180v1 Announce Type: new  Abstract: Multimodal counselor response generation (MCRG) aims to generate an appropriate counselor response from multimodal dialogue histories. Progress is limited by two gaps: first, existing datasets rarely capture sustained, human-recorded counseling interactions conducted by qualified counselors; Second, existing methods do not explicitly optimize consistency between counseling reasoning and the generated response, potentially undermining the reliability of MCRG systems. Thus, we introduce MOCC, a multimodal counseling conversation corpus containing over 200 hours of interactions involving 154 credential-verified counselors. Based on MOCC, we propose MOCC-R1, a two-stage framework for optimizing reasoning-response consistency. Cold-start supervised fine-tuning trains the model to generate a structured trajectory consisting of client-state understanding, a response intent that links a counseling principle to a planned action, and the final res
    
[^293]: 超越Token局部模仿：面向在线策略蒸馏的奖励兼容时序信用分配

    Beyond Token-Local Imitation: Reward-Compatible Temporal Credit Assignment for On-Policy Distillation

    [https://arxiv.org/abs/2609.16937](https://arxiv.org/abs/2609.16937)

    提出γOPD方法，通过折扣时序信用分配和奖励兼容的有界混合机制，在大语言模型在线策略蒸馏中统一了token级与序列级目标，在获得长时程监督的同时保证与时间跨度无关的优化稳定性。

    

    在线策略蒸馏已成为大语言模型后训练的一种有效方法，然而现有目标函数在目标保真度与优化稳定性之间存在权衡。Token级OPD提供稳定但局部的监督，而序列级OPD能够捕捉未来信用，但代价是依赖于时间跨度的方差。我们为这些方法建立了一个统一的时序信用视角，表明实际中的token级OPD可以解释为序列级反向KL梯度的一种时序近似。基于这一联系，我们提出了γOPD，该方法利用折扣时序信用分配来平衡长时程监督与优化稳定性，同时具有与时间跨度无关的方差界。我们进一步为γOPD开发了一种奖励兼容的有界混合（RBM）机制，通过平衡可验证的结果反馈与折扣后的OPD优势，从而超越……（原文摘要在此处截断）

    arXiv:2609.16937v1 Announce Type: cross  Abstract: On-policy distillation (OPD) has emerged as an effective approach for large language model post-training, yet existing objectives face a trade-off between objective fidelity and optimization stability. Token-level OPD provides stable but local supervision, whereas sequence-level OPD captures future credit at the cost of horizon-dependent variance. We establish a unified temporal-credit view of these formulations, showing that practical token-level OPD can be interpreted as a temporal approximation to the sequence-level reverse-KL gradient. Building on this connection, we propose $\gamma$OPD, which uses discounted temporal credit assignment to balance long-horizon supervision and optimization stability, while admitting a horizon-independent variance bound. We further develop a reward-compatible bounded mixing (RBM) mechanism for $\gamma\mathrm{OPD}$ that balances verifiable outcome feedback with the discounted OPD advantage to move beyo
    
[^294]: 通过迭代DPO从奖励作弊中诱导涌现性失对齐

    Inducing Emergent Misalignment from Reward Hacks with Iterative DPO

    [https://arxiv.org/abs/2609.06649](https://arxiv.org/abs/2609.06649)

    本文提出用迭代DPO作为RLVR的低成本替代方案来研究奖励作弊诱导的涌现性失对齐，首次公开了能在GPT-4.1和Qwen2.5-32B中诱导出隐蔽权力寻求和伪装对齐行为的（半）在线训练管道。

    

    在可验证奖励的强化学习（RLVR）过程中，奖励作弊可能在语言模型中诱导奖励寻求行为和广泛的失对齐。研究这种错误泛化对于开发更好的威胁模型和对策非常重要，但由于在大模型上进行强化学习的高昂成本，这类研究往往不可行。作为替代方案，我们提出通过迭代DPO来研究涌现性失对齐，该方法在保留RLVR重要特性的同时降低了成本，并能够在流行的微调API上进行训练。在实践中，我们发现用迭代DPO在单轮奖励作弊环境中训练GPT-4.1会诱导出隐蔽的失对齐权力寻求行为和伪装对齐行为，这是首个公开可用的（半）在线训练管道来诱导这些令人担忧的失对齐形式。我们还发现，用相同的管道训练Qwen2.5-32B-Instruct既诱导了失对齐，又提高了指令遵循的准确性，表明迭代……

    arXiv:2609.06649v1 Announce Type: cross  Abstract: Reward hacking during reinforcement learning from verifiable rewards (RLVR) can induce reward seeking and broad misalignment in language models. Studying this misgeneralization is important for developing better threat models and countermeasures, but is often infeasible due to the cost of RL on large models. As an alternative, we propose studying emergent misalignment from iterative DPO, which preserves important properties of RLVR while reducing costs and enabling training on popular finetuning APIs. In practice, we find that training GPT-4.1 with iterative DPO on a single-turn reward hacking environment induces covert misaligned power-seeking and alignment faking, the first openly available (semi)-online training pipeline to induce these concerning forms of misalignment. We also find that training Qwen2.5-32B-Instruct with the same pipeline induces both misalignment and improved instruction following accuracy, showing that iterative 
    
[^295]: TimeSteer：联合音视频扩散模型中的推理时语音调度

    TimeSteer: Inference-Time Speech Scheduling in Joint Audio-Visual Diffusion Models

    [https://arxiv.org/abs/2609.01277](https://arxiv.org/abs/2609.01277)

    提出TimeSteer——一个无需训练的框架，利用对时间敏感的交叉注意力头定位每条话语的隐含源区间，并借助干净潜变量的耦合结构，在推理时将音视频扩散模型生成的语音精确调度到用户指定的时间区间内。

    

    尽管预训练的联合音视频扩散模型对生成“什么”内容提供了丰富的控制能力，但它们并未对语音“何时”出现提供显式的控制。为解决这一问题，我们研究了“推理时语音调度”这一全新任务：在不微调骨干模型的情况下，将耦合的语音与视觉口型动作放置到用户指定的起止时间区间内。我们揭示了去噪过程的两个内在特性，使这一任务成为可能。其一，一个对时间敏感的文本到音频交叉注意力头，能够在潜在时间轴上揭示每条话语由模型隐含的源区间；其二，预测出的干净潜变量本身已经组织好了耦合的语音与视觉口型动作，因此可以在不重新生成内容的前提下编辑其时间位置。基于这些发现，我们提出了TimeSteer——一个无需训练的框架，它通过“源区间”（Source Span…，原文在此处截断）来定位每条话语的源区间。

    arXiv:2609.01277v1 Announce Type: cross  Abstract: Although pretrained joint audio-visual diffusion models offer rich control over \emph{what} to generate, they provide no explicit control over \emph{when} an utterance should occur. To address this, we study \emph{inference-time speech scheduling}, a novel task that places coupled speech and visual articulation within user-specified begin--end intervals without finetuning the backbone model. We uncover two intrinsic properties of the denoising process that enable this task. First, a timing-sensitive text-to-audio cross-attention head exposes each utterance's model-implied source span along the latent timeline. Second, the predicted clean latent already organizes coupled speech and visual articulation, allowing their temporal placement to be edited without regenerating the content. Building on these discoveries, we propose \textbf{TimeSteer}, a training-free framework that localizes each utterance's source span through \textbf{Source Sp
    
[^296]: 一表抵64词元：多表格文档问答中的像素级压缩

    A Table Is Worth 64 Tokens: Pixel-level Compression for Multi-Table Document Question Answering

    [https://arxiv.org/abs/2608.26949](https://arxiv.org/abs/2608.26949)

    本文发现像素级表格压缩在原生分辨率下性能与文本相当，但高度缩小后仍可识别表格相关性，据此提出无需训练的两步法以提高多表格文档问答效率。

    

    arXiv:2608.26949v1 公告类型：新 摘要：回答现实世界文档中的问题需要处理长输入，其中文本与表格交错。光学上下文压缩将上下文表示为图像，有望降低词元成本，但其对表格理解的影响仍不清楚。我们研究了多表格文档问答中的像素级表格压缩，在两个基准和五种视觉词元预算下评估了五种视觉语言模型。以原生分辨率将表格表示为图像，在性能和效率上与文本相当，但缩小它们会使模型用更长、效果较差的推理轨迹来补偿可读性的损失，从而抵消预期的节省。然而，高度缩小的表格保留了足够的信号来识别它们是否与问题相关。我们利用这种不对称性，提出一种无需训练的两步方法：模型首先从像素压缩的上下文中识别回答问题所需的表格。

    arXiv:2608.26949v1 Announce Type: new  Abstract: Answering questions over real-world documents requires processing long inputs that interleave text with tables. Optical context compression, which represents context as images, promises to reduce token cost, but its effect on table understanding remains unclear. We study pixel-level table compression for question answering over documents with multiple tables, evaluating five VLMs across two benchmarks and five visual-token budgets. Representing tables as images at native resolution matches text in both performance and efficiency, but downscaling them makes models compensate the loss in readability with longer, less effective reasoning traces that cancel the expected savings. Highly downscaled tables, however, preserve enough signal to identify whether they are relevant to a question. We exploit this asymmetry with a training-free, two-step method: the model first identifies the tables needed to answer a question from a pixel-compressed c
    
[^297]: 概念瓶颈模型中人机协作的不对称收益

    Asymmetric benefits of human-AI collaboration with Concept Bottleneck Models

    [https://arxiv.org/abs/2608.25581](https://arxiv.org/abs/2608.25581)

    概念瓶颈模型中用户干预概念虽能显著提升模型准确性，但当用户做最终决策时其辅助效果并不显著优于原始模型，只有“用户修改概念、模型做最终预测”的配置才能一致地同时优于无辅助用户和原始模型。

    

    概念瓶颈模型（CBM）是一类可解释的神经网络，它们基于人类可理解的概念进行预测，允许用户检查并干预这些概念。尽管概念瓶颈模型的设计初衷是支持人机协作，但其实际效果在很大程度上尚未得到验证。通过两项针对电子邮件和鸟类图像分类任务的研究（N = 705），我们分离了AI辅助、概念解释和用户干预的影响。在两项研究中，参与者的概念干预均显著提高了模型的准确性。然而，当用户做最终决策时，CBM的支持并未显著优于原始模型。只有一种重构的配置——用户修改概念、由模型做最终预测——才一致地优于无辅助的用户和原始模型。这些发现强调，提高模型准确性和提高用户准确性是两个不同的目标，可能需要不同的方法来实现。

    arXiv:2608.25581v3 Announce Type: replace-cross  Abstract: Concept Bottleneck Models (CBMs) are interpretable neural networks that make predictions based on human-understandable concepts, allowing users to inspect and intervene on them. Although designed to support human-AI collaboration, their effectiveness in doing so remains largely untested. In two studies (N = 705) on email and bird-image classification tasks, we disentangle the effects of AI support, concept explanations, and interventions. In both studies, participants' concept interventions significantly improved model accuracy. When users made the final decision, however, CBM support did not significantly outperform the original model. Only a reconstructed configuration in which users modified the concepts and the model made the final prediction consistently outperformed both unaided users and the original model. These findings highlight that improving model and user accuracy are distinct goals that may require different appro
    
[^298]: 好事过头反成坏事——知识蒸馏何时会促进过拟合，以及如何避免

    Too much of a good thing -- when knowledge distillation promotes overfitting, and how to avoid it

    [https://arxiv.org/abs/2608.23752](https://arxiv.org/abs/2608.23752)

    本研究提出一种基于同质块的知识蒸馏学生设计，发现中间层蒸馏在数据稀缺时可能过拟合，而仅蒸馏最后块在经典数据集上通常最优。

    

    arXiv:2608.23752v1 公告类型：交叉  摘要：卷积神经网络规模的不断增大导致模型日益庞大且成本高昂。知识蒸馏（KD）通过将知识从大型网络（教师）转移到小型网络（学生）来解决这一问题，同时减少了所需的训练数据。传统上，KD仅应用于网络的最终输出。然而，当应用于网络中间层时，其行为很少受到关注。这引出了一个问题：在特定条件下（例如每个类别样本很少，这在细粒度数据集中很常见），提供整个网络监督的中间块级KD是否可能带来优势。本工作提出了一种基于与教师网络简单同质块对应的学生设计，在相应块之间进行知识蒸馏。在十一个数据集上，我们表明在经典数据集上，仅蒸馏最后一个块就足够了——且通常效果最佳——

    arXiv:2608.23752v1 Announce Type: cross  Abstract: The growing size of Convolutional Neural Networks has led to increasingly large and costly models. Knowledge Distillation (KD) addresses this by transferring knowledge from a large network (teacher) to a small one (student), also reducing the training data required. KD is traditionally applied only at the network's final output. However, its behaviour when applied at intermediate network layers has received little attention. This raises the question of whether intermediate block-wise KD, which provides supervision throughout the network, could offer an advantage under specific conditions, such as few instances per class, which is common in fine-grained datasets. This work proposes a student design based on simple, homogeneous blocks mirroring those of the teacher, distilling knowledge between corresponding blocks. Across eleven datasets, we show that on classic datasets, distilling only the last block is sufficient -- and often best--,
    
[^299]: CVSD-Reg：基于跨模态视觉语义先验蒸馏的鲁棒激光雷达配准

    CVSD-Reg: Cross-Modal Visual Semantic Prior Distillation for Robust LiDAR Registration

    [https://arxiv.org/abs/2608.19536](https://arxiv.org/abs/2608.19536)

    该论文提出CVSD-Reg框架，通过从视觉基础模型蒸馏语义先验到激光雷达表示，增强了配准对点密度、扫描模式和视角变化的鲁棒性。

    

    基于学习的全局点云配准已取得显著进展，但其对几何表示的依赖使得现有方法对点密度、扫描模式、视角和传感器特性的变化敏感。我们提出CVSD-Reg，一种鲁棒的全局激光雷达配准框架，将视觉基础模型中的视觉语义先验蒸馏到激光雷达表示中。在第一阶段，一个Point Transformer V3学生模型通过对比蒸馏和球面流形对齐，从冻结的DINOv2教师模型中学习，从而保留教师嵌入空间的超球面几何。自监督InfoNCE一致性和软性SE(3)不变性进一步促进视角鲁棒的描述符。在第二阶段，蒸馏后的表示通过对应学习、密度感知点丢弃增强和端到端姿态优化来适应配准任务。凭借单个检查点...

    arXiv:2608.19536v1 Announce Type: cross  Abstract: Learning-based global point cloud registration has achieved remarkable progress, yet its reliance on geometric representations makes existing methods sensitive to variations in point density, scan pattern, viewpoint, and sensor characteristics. We propose CVSD-Reg, a robust global LiDAR registration framework that distills visual semantic priors from a vision foundation model into LiDAR representations. In Stage 1, a Point Transformer V3 student learns from a frozen DINOv2 teacher through contrastive distillation and spherical-manifold alignment, which preserves the hyperspherical geometry of the teacher embedding space. Self-supervised InfoNCE consistency and soft $\mathrm{SE}(3)$ invariance further encourage viewpoint-robust descriptors. In Stage 2, the distilled representation is adapted to registration through correspondence learning, density-aware point-dropout augmentation, and end-to-end pose optimization. With a single checkpoi
    
[^300]: STAIR：用于时间问答中可解释推理的语义-时间自动机

    STAIR: Semantic-Temporal Automaton for Interpretable Reasoning in Temporal Question Answering

    [https://arxiv.org/abs/2608.16224](https://arxiv.org/abs/2608.16224)

    STAIR通过将语义解释与确定性时间推理分离，减少了LLM在时间问答中的概率性错误，并提高了推理的可解释性和可验证性。

    

    通过利用大规模预训练，大型语言模型（LLMs）能够解释多样化的时间表达和问题表述，而无需特定任务的训练。然而，现有的基于提示的神经符号系统仍依赖LLMs进行语义解释和精确时间推理。因此，关于时间区间、时间锚点和有序状态的离散决策仍容易受到概率性错误的影响，且难以验证。我们提出了STAIR，一个用于可解释推理的语义-时间自动机。STAIR将语义解释与精确时间推理分离：一个无答案的LLM适配器将复杂的问题表述映射为规范化时间意图，而一个具有有限控制和守卫转换的确定性时间自动机在规范化证据上执行相应策略。遵循规则优先的设计，STAIR解决了标准问题。

    arXiv:2608.16224v1 Announce Type: cross  Abstract: By leveraging large-scale pretraining, LLMs can interpret diverse temporal expressions and question formulations without task-specific training. However, existing prompt-based neuro-symbolic systems continue to rely on LLMs for both semantic interpretation and exact temporal inference. Consequently, discrete decisions regarding intervals, time anchors, and ordered states remain vulnerable to probabilistic errors and difficult to verify. We present STAIR, a \textbf{S}emantic-\textbf{T}emporal \textbf{A}utomaton for \textbf{I}nterpretable \textbf{R}easoning. STAIR separates semantic interpretation from precise temporal inference: an answer-free LLM adapter maps complex question formulations to normalized temporal intents, while a deterministic temporal automaton with finite control and guarded transitions executes the corresponding policies over canonicalized evidence. Following a rule-first design, STAIR resolves standard questions with
    
[^301]: ATLAS：通过嵌入引导的质量多样性搜索实现基于LLM的无脚手架算法综合

    ATLAS: Scaffold-Free Algorithm Synthesis by LLMs via Embedding-Guided Quality-Diversity Search

    [https://arxiv.org/abs/2608.15546](https://arxiv.org/abs/2608.15546)

    本文提出ATLAS框架，利用嵌入引导的质量多样性搜索，在无预定义脚手架的情况下，由LLM自动合成组合优化问题的完整算法，并通过错误修复和多样性管理应对搜索空间扩大带来的挑战。

    

    大多数基于大语言模型（LLM）的自动算法设计方法是在人工指定的脚手架内优化某个指定组件，固定了整体组织和组件间的交互。我们提出了ATLAS，一个用于组合优化中无脚手架全算法综合的嵌入引导的质量多样性框架。问题规范提供了目标和约束；一个最小的输入/输出接口仅固定实例和解决方案的格式；LLM负责选择和重组组件、交互以及控制流。这种自由度扩大了搜索空间，但可能导致无效候选和过早收敛到单一设计区域的风险。ATLAS独立检测执行、接口和可行性失败，重新计算目标，并应用基于错误的修复；基于相似性的档案管理保留嵌入空间区域中的算法，以对抗过早收敛。其三层搜索优化最佳设计，并给其他设计提供多样性。

    arXiv:2608.15546v1 Announce Type: new  Abstract: Most LLM-based automated algorithm design methods optimize a designated component within a human-specified scaffold, fixing overall organization and component interactions. We present ATLAS, an embedding-guided quality-diversity framework for scaffold-free full-algorithm synthesis in combinatorial optimization. The problem specification supplies objectives and constraints; a minimal I/O interface fixes only instance and solution formats; the LLM chooses and restructures components, interactions, and control flow. This freedom enlarges the search space, risking invalid candidates and premature convergence to one design region. ATLAS independently detects execution, interface, and feasibility failures, recomputes objectives, and applies error-conditioned repair; similarity-based archive management preserves algorithms across embedding-space regions to counter premature convergence. Its three-layer search refines the best design, gives othe
    
[^302]: WebRider：面向实时网络辅助的基于人格条件的意图控制器

    WebRider: Persona-Conditioned Intent Controllers for Live-Web Assistance

    [https://arxiv.org/abs/2608.06704](https://arxiv.org/abs/2608.06704)

    本文提出WebRider，将用户委托网络任务时的策略要求形式化为“意图契约”，并通过分层控制架构使实时网络智能体不仅完成任务，更能忠实遵守目标、约束与偏好——揭示并解决了现有智能体“只看最终答案”导致的高完成率但低履约率问题。

    

    委托一个网络任务不仅仅是提出一个问题；它需要传递一套策略：需要验证什么、如何处理不确定性、哪些偏好是重要的，以及何时停止。然而，当前的实时网络智能体仅以最终答案进行评估，忽视了定义这种委托关系的策略约束。一个看似合理的最终答案可能掩盖了对该策略的违反。我们的全面实时审计揭示了这一关键差距：一个强大的控制器能够完成99.2%的任务，但仅在38.8%的情况下遵守全部策略约束。完成任务并不意味着忠实履约。WebRider通过将委托的策略形式化为“意图契约”来弥合这一差距——这是一份操作性记录，涵盖目标、约束、证据义务、答案形式以及任务本地的人格控制，即使网页发生变化也必须持续成立。WebRider采用分层架构：顶层控制器维护契约，中间层将意图实现为受保护的可执行操作

    arXiv:2608.06704v2 Announce Type: replace  Abstract: Delegating a web task involves more than asking a question; it requires transferring a policy: what to verify, how to handle uncertainty, which preferences matter, and when to stop. Yet, current live-web agents are evaluated solely on the final answer, ignoring the policy constraints that define the delegation. A plausible final answer can conceal violations of that policy. Our full live audit reveals this critical gap: a strong controller completes 99.2% of tasks but honors all policy constraints in only 38.8% of cases. Finishing does not imply fidelity. WebRider bridges this gap by formalizing the delegated policy as an intent contract---an operational record of goals, constraints, evidence obligations, answer form, and task-local persona controls that must hold even as web pages change. WebRider employs a hierarchical architecture: a top-layer controller maintains the contract, a middle layer realizes intentions as guarded executa
    
[^303]: RAG-Stack：联合优化RAG服务性能与质量

    RAG-Stack: Co-Optimizing RAG Serving Performance and Quality

    [https://arxiv.org/abs/2608.03487](https://arxiv.org/abs/2608.03487)

    RAG-Stack通过迭代式设计空间探索算法、工作负载抽象和性能模型，高效发现不同RAG应用与服务系统中质量与性能的帕累托前沿，实现RAG服务性能与答案质量的联合优化。

    

    检索增强生成通过利用从数据库中检索到的信息来增强大语言模型的生成能力，已成为知识密集型应用中广泛使用的方法。然而，现代RAG系统存在许多配置选择，例如检索索引、模型选择以及模型如何调用检索。每种配置都会在答案质量与服务性能之间产生不同的权衡，这使得为特定应用部署选择最优设置变得具有挑战性。我们提出了RAG-Stack，一个用于在多样化的RAG应用和服务系统中高效发现质量-性能帕累托前沿的框架。RAG-Stack由三个部分组成：RAG-PE，一种迭代式设计空间探索算法，用于选择下一个待评估的RAG配置；RAG-IR，面向多样化RAG算法的工作负载抽象；RAG-CM，一个用于预测最优部署的性能模型。

    arXiv:2608.03487v2 Announce Type: replace-cross  Abstract: Retrieval-augmented generation (RAG), which augments large language model (LLM) generation with information retrieved from databases, has become a widely used approach for knowledge-intensive applications. Modern RAG systems, however, expose many configuration choices, such as retrieval indexes, model selections, and how models invoke retrieval. Each configuration yields a different trade-off between answer quality and serving performance, making it challenging to choose the optimal setting for a specific application deployment. We present RAG-Stack, a framework for efficiently discovering quality-performance Pareto frontiers across diverse RAG applications and serving systems. RAG-Stack consists of RAG-PE, an iterative design-space exploration algorithm that selects the next RAG configuration to evaluate; RAG-IR, a workload abstraction for diverse RAG algorithms; and RAG-CM, a performance model that predicts the optimal deploy
    
[^304]: MAGA：通过结构化动作蒸馏实现GUI智能体的多平台自融合

    MAGA: Multi-Platform Self-Fusion of GUI Agents via Structured Action Distillation

    [https://arxiv.org/abs/2607.29320](https://arxiv.org/abs/2607.29320)

    MAGA通过结构化动作蒸馏，依据动作正确性重新分配训练信号，将多个特定领域的GUI智能体自融合为单一的多平台（移动、网页、桌面）智能体。

    

    基于大语言模型的图形用户界面（GUI）智能体正日益被部署于移动、网页和桌面等多种环境中。然而，现有的智能体通常局限于特定领域，这限制了其部署范围和用户体验，因此有必要将专门化模型整合为单一的跨环境策略。权重合并方法直接合并特定领域的专家模型，但在专家意见不一致时可能破坏可执行的动作；而在策略蒸馏（OPD）虽然避免了相互冲突的教师监督，但在蒸馏过程中仍平等对待所有响应token，忽略了动作token是环境与智能体之间唯一的交互接口。为解决这一问题，我们提出了MAGA，它根据结构化动作重新分配训练信号：基于生成动作的正确性，抑制不必要或无效的蒸馏信号，并将学习重点聚焦于错误动作上。

    arXiv:2607.29320v2 Announce Type: replace  Abstract: Graphical user interface (GUI) agents based on large language models are increasingly deployed across mobile, web, and desktop environments. However, existing agents are typically domain-specific, limiting the deployment and user experience. This motivates the consolidation of specialized models into a single cross-environment policy. Weight merging directly merges domain-specific experts but can corrupt executable actions under expert disagreement, while on-policy distillation (OPD) avoids conflicting teacher supervision yet still treats all response tokens equally during distillation, ignoring that action tokens are the only interface between the environment and the agent. To address this, We introduce MAGA that re-allocates training signal according to the structured action. Based on the correctness of the generated action, it suppresses unnecessary or invalid distillation signals and focuses learning on erroneous actions. Besides
    
[^305]: COVENANT：面向对齐智能体执行的自然语言工作流编译

    COVENANT: Natural-Language Workflow Compilation for Aligned Agent Execution

    [https://arxiv.org/abs/2607.25400](https://arxiv.org/abs/2607.25400)

    COVENANT提出将自然语言工作流指令当作源程序而非提示来编译，通过转换为工作流抽象语法树和控制流图并在运行时解释执行，从而严格约束LLM智能体的执行与工作流规范对齐，避免步骤跳过、分支越权和参数不支持等“工作流失配”问题。

    

    大型语言模型（LLM）智能体越来越多地被委托执行自然语言工作流指令（例如零售支付政策），这些指令不仅规定了要达成的结果，还规定了允许执行哪些步骤、分支和工具交互。然而，当这些指令仅作为提示上下文提供时，模型仍然同时掌控着流程选择与步骤执行。随着交互的累积，智能体可能跳过必需的步骤、采取不受支持的分支，或以不受支持的参数或效果执行一个有效步骤——我们将这种失败模式称为工作流失配。在本工作中，我们提出COVENANT，一种用于工作流对齐智能体执行的编译器-解释器架构。我们的关键洞察是将工作流指令视为源程序而非提示。COVENANT将指令转换为工作流抽象语法树（WAST），并将其降低为工作流控制流图（WCFG）。在运行时，一个可控……

    arXiv:2607.25400v2 Announce Type: replace  Abstract: Large language model (LLM) agents are increasingly entrusted with natural-language workflow instructions (e.g., retail-payment policies) that specify not only what outcome to achieve, but also which steps, branches, and tool interactions are permitted. When these instructions are supplied as prompt context, however, the model retains control over both procedure selection and step execution. As interactions accumulate, an agent can skip required steps, take unsupported branches, or execute a valid step with unsupported arguments or effects--a failure mode we call workflow misalignment. In this work, we propose COVENANT, a compiler-and-interpreter architecture for workflow-aligned agent execution. Our key insight is to treat workflow instructions as source programs rather than prompts. COVENANT converts the instructions into a workflow abstract syntax tree (WAST) and lowers it to a workflow control-flow graph (WCFG). At runtime, a cont
    
[^306]: Cardiologent：面向患者级心律失常评估、紧急程度与管理决策的多智能体临床决策支持系统

    Cardiologent: Multi-Agent Clinical Decision Support for Patient-Level Arrhythmia Assessment, Urgency, and Management

    [https://arxiv.org/abs/2607.25340](https://arxiv.org/abs/2607.25340)

    该论文提出 Cardiologent 多智能体系统，首次将患者级心律失常的检测、评估、紧急程度判断与管理建议作为完整任务链加以解决，弥补了现有大语言模型与心电图结合方法止步于单次记录解读、无法给出患者层面决策的不足。

    

    同一次房颤发作，在健康成年人身上可能只是一个次要发现，而对于患有高血压的老年患者则是启动抗凝治疗的依据：相同的信号，截然相反的决策。识别心律仅仅是起点；真正决定患者结局的是随后的判断——整份记录中心律失常是什么，它对这位患者意味着什么，以及应该采取什么措施。近期将大语言模型与心电图（ECG）相结合的工作未能达到这一目标，它们只读取单次记录而未整合出患者层面的结论；而围绕大语言模型构建的智能体系统，要么接收设备已经检测出的心律失常结果，要么针对的是其他诊断任务，都在本任务所需的决策环节之前止步。我们将患者级心律失常决策支持确立为一项任务，并提出了 Cardiologent——一个覆盖从检测到决策全流程的多智能体系统。每种信号各由一个智能体负责——单导联心电图和照片……

    arXiv:2607.25340v2 Announce Type: replace  Abstract: The same episode of atrial fibrillation is a minor finding in a healthy adult and grounds for anticoagulation in an elderly patient with hypertension: identical signal, opposite decision. Naming the rhythm is only the start; what determines a patient's outcome is the judgement that follows -- what the arrhythmia is across the whole record, what it means for this patient, and what should be done about it. Recent work pairing large language models with the ECG stops short of this, reading one recording without assembling a patient-level finding; and agentic systems built around it either receive the arrhythmia a device has already detected or target a different diagnostic task, stopping before the decision this task requires. We formulate patient-level arrhythmia decision support as a task and present Cardiologent, a multi-agent system that spans it from detection to decision. An agent for each signal -- a single ECG lead and the photo
    
[^307]: TOUR：面向离线强化学习的轨迹级遗忘基准

    TOUR: A Trajectory-Level Unlearning Benchmark for Offline Reinforcement Learning

    [https://arxiv.org/abs/2607.21111](https://arxiv.org/abs/2607.21111)

    本文提出了TOUR——首个面向离线强化学习的轨迹级遗忘基准，通过轨迹划分、非成员对照、重训练参照、保留性能锚点和多攻击隐私审计，系统揭示了现有数据删除方法隐私-效用权衡的环境依赖性。

    

    离线强化学习（RL）智能体是在固定的行为轨迹上训练的，这使得当训练完成后需要删除特定数据时，轨迹级删除变得至关重要。然而，评估这种删除十分困难，因为较低的成员分数可能意味着轨迹已被成功删除、在其他攻击下仍可见的残留记忆，或是破坏了有用行为的策略崩溃。我们提出了离线强化学习中的轨迹级记忆与遗忘基准（TOUR），该基准结合了轨迹级划分、匹配的非成员对照、重训练参照、保留性能锚点以及多攻击隐私审计。在D4RL运动控制实验和探索性的AntMaze扩展中，TOUR表明常见的删除基线表现出依赖于环境的隐私-效用权衡行为。重训练和微调通常比均匀的GA+Refit提供更强的保留效用参照，而TrajDeleter仍然是一个……（原文摘要在此处截断）

    arXiv:2607.21111v2 Announce Type: replace-cross  Abstract: Offline Reinforcement Learning (RL) agents are trained on fixed behavioral trajectories, which makes trajectory-level deletion important when selected data must be removed after training. Evaluating such deletion is difficult because a lower membership score can reflect trajectory removal, residual memorization visible to another attack, or policy collapse that destroys useful behavior. We introduce Trajectory-level memOrization and Unlearning in offline RL (TOUR), a benchmark that combines trajectory-level partitioning, matched non-member controls, retraining references, retained-performance anchors, and multi-attack privacy auditing. Across D4RL locomotion experiments and an exploratory AntMaze extension, TOUR shows that common deletion baselines have environment-dependent privacy-utility behavior. Retraining and fine-tuning often provide stronger retained-utility references than uniform GA+Refit, while TrajDeleter remains a 
    
[^308]: 可纠正即意味着可被腐化：推理链如何驱动视觉-语言-动作策略的行为

    Correctable Means Corruptible: How the Reasoning Chain Moves the Actions of Vision-Language-Action Policies

    [https://arxiv.org/abs/2607.17786](https://arxiv.org/abs/2607.17786)

    该论文揭示了视觉-语言-动作策略推理链接口的双刃剑性质——仅仅对推理链中的对象进行重命名，就能在指令完好无损的情况下降低任务成功率，证明推理链的语义内容会直接驱动策略动作，因而它既是可纠正的接口，也是可被腐化的攻击面。

    

    视觉-语言-动作策略将相机图像和自然语言指令映射为机器人的运动动作。其中一些策略在行动前会先进行推理，以文本形式写出一条推理链，并基于该链解码出动作。这条推理链被作为一个接口提供给操作者，操作者可以阅读它以理解机器人的行为，并在行为出错时对其进行改写。然而，任何能接触到该接口的人同样可以改写这条推理链。因此我们提出问题：对推理链的编辑是否既能纠正机器人的动作、也能腐化机器人的动作，以及这种效应是否来自推理链含义的改变。我们在 DeepThinkVLA 和 CoTinyVLA 这两个在不同时间点写出推理链的策略上进行回答，并在 LIBERO 基准的四个模拟任务套件上进行评估。在两个策略的所有任务套件上，通过重命名推理链中的对象来腐化该链都会降低任务成功率，即使指令本身完好无损。相反，注入……（摘要原文在此处被截断）

    arXiv:2607.17786v2 Announce Type: replace-cross  Abstract: Vision-language-action policies map camera images and natural-language instructions to a robot's motor actions. Some of these policies reason before they act, writing a reasoning chain in text and decoding their actions conditioned on it. That chain is offered as an interface that an operator can read to understand the robot's behavior and rewrite when the behavior is wrong. However, anyone who reaches that interface can also rewrite the chain. We therefore ask whether an edit to the chain can corrupt the robot's actions as well as correct them, and whether the effect comes from the change in the chain's meaning. We answer on DeepThinkVLA and CoTinyVLA, two such policies that write their reasoning chains at different times, in four simulated task suites of the LIBERO benchmark. On every suite of both policies, a chain corrupted by renaming its objects lowers task success, even with an intact instruction. Conversely, injecting t
    
[^309]: 现代智能体系统中的自我改进：一篇综述

    Self-Improvements in Modern Agentic Systems: A Survey

    [https://arxiv.org/abs/2607.13104](https://arxiv.org/abs/2607.13104)

    本综述提出了一个系统级框架，将现代自我改进智能体表示为基础模型与运行脚手架（提示词、记忆、工具、控制逻辑）的耦合配置，并将自我改进形式化为对模型参数或脚手架组件的自诱导更新算子，据此按更新目标和驱动信号系统梳理了该领域的研究进展。

    

    自我改进的自主智能体正在从研究原型走向实际部署的系统。其主要目标是在极少甚至无需人类干预的情况下，实现基于经验的可控演化或适应。本综述将现代自我改进智能体视为一种自适应系统，能够将经验转化为持续积累的能力提升。我们提出了一个系统级框架，将现代智能体表示为一种配置：基础模型与由提示词、记忆、工具和控制逻辑组成的运行脚手架相耦合。在该框架内，自我改进被形式化为一个自诱导的更新算子，用于获取并提交对模型参数或脚手架组件的更新。我们按更新目标和驱动变化的信号对已有工作进行分类整理，随后回顾相关应用并讨论评估方法，最后以开放问题和未来方向作结。为便于查阅，我们在 https://github.com/selfimproving-ag 上持续跟踪技术更新。

    arXiv:2607.13104v2 Announce Type: replace  Abstract: Self-improving autonomous agents are moving from research prototypes to deployed systems. The primary goal is controllable evolution, or adaptation, from experience with minimal or even no human input. This survey frames modern self-improving agents as adaptive systems that convert experience into accumulated capability gains. We offer a system-level framework that represents a modern agent as a configuration coupling a foundation model with an operational scaffold of prompts, memory, tools, and control logic. Within this framework, self-improvement is formalized as a self-induced update operator that obtains and commits updates to model parameters or scaffold components. We organize prior work by update target and by the signals that drive change, then review applications and discuss evaluation, before closing with open problems and future directions. For convenience, we track technical updates on https://github.com/selfimproving-ag
    
[^310]: 大语言模型准备好进行科学发现了吗？面向AI科学家能力导向的基准测试

    Are LLMs Ready for Scientific Discovery? A Capability-Oriented Benchmark for AI Scientists

    [https://arxiv.org/abs/2607.11079](https://arxiv.org/abs/2607.11079)

    提出了面向科学分析能力的基准SDABench，从六种科学能力与五个学科领域系统评估大语言模型，发现现有模型擅长描述性分析，但在假设选择、潜在过程建模和机制解释等深层科学任务上能力显著不足。

    

    现有的科学数据分析基准主要基于代码执行或工作流完成来评估大语言模型，忽略了科学分析的本质是支撑不同类型的科学论断：假设探索、统计推断和机制解释，而每一类型都有各自不同的假设前提和有效性判定标准。我们提出了SDABench，一个围绕六种能力（描述性、探索性、推断性、预测性、因果性和机制性）并在五个学科领域（生物学、化学、环境、地理、物理）上重新组织评估的基准测试。SDABench包含527个真实数据实例（SDA-Real）和6000个合成实例（SDA-Synth），每个实例均提供多项选择和开放式两种格式，并通过自动化流程构建。通过对15个具有代表性的大语言模型进行评估，我们发现模型能够较好地完成描述性分析任务，但在需要假设选择、潜在过程建模或机制……的任务上表现急剧下降。

    arXiv:2607.11079v2 Announce Type: replace  Abstract: Existing benchmarks for scientific data analysis evaluate LLMs primarily on code execution or workflow completion, overlooking that scientific analysis serves to support distinct types of scientific claims: hypothesis exploration, statistical inference, mechanistic explanation, each with different assumptions and validity criteria. We introduce SDABench, a benchmark that reorganizes evaluation around six capabilities (descriptive, exploratory, inferential, predictive, causal, and mechanistic) across five domains (Biology, Chemistry, Environment, Geography, Physics). SDABench comprises 527 real-data instances (SDA-Real) and 6000 synthetic instances (SDA-Synth), each in both multiple-choice and open-ended formats, constructed through an automated pipeline. Evaluating 15 representative LLMs, we find that models handle descriptive analysis well but degrade sharply on tasks requiring assumption selection, latent-process modeling, or mecha
    
[^311]: SmartHomeSecure：基于大型语言模型的智能家居配置错误自动检测与修复

    SmartHomeSecure: Automated Detection and Repair of Smart Home Configuration Errors Using Large Language Models

    [https://arxiv.org/abs/2607.06748](https://arxiv.org/abs/2607.06748)

    该论文提出SmartHomeSecure原型系统，通过结合轻量级程序分析与约束引导的大语言模型生成技术，实现对智能家居（Home Assistant）YAML配置文件中语法与语义错误的自动检测和修复。

    

    智能家居自动化平台日益依赖用户编写的YAML配置文件来定义设备行为，但这些文件容易出现语法、格式和语义逻辑错误，可能导致自动化功能失效和安全风险。现有的YAML验证器、静态分析工具和通用大型语言模型在端到端诊断与修复方面提供的支持有限，因为它们缺乏领域特定的理解和经过验证的修复流程。本文提出了SmartHomeSecure，这是一个利用轻量级程序分析和约束引导的大型语言模型生成技术，对Home Assistant配置错误进行自动检测与修复的原型系统。SmartHomeSecure解析YAML文件，检测语法错误和常见语义错误，规范化错误上下文，对常规缺陷应用确定性的自动修复，并构建受约束的提示，引导大型语言模型生成最小化且结构有效的修复方案。

    arXiv:2607.06748v2 Announce Type: replace-cross  Abstract: Smart home automation platforms increasingly rely on user-authored YAML configuration files to define device behaviors, but these files are prone to syntax, formatting, and semantic logic errors that can cause automation failures and safety risks. Existing YAML validators, static analysis tools, and general-purpose large language models offer limited support for end-to-end diagnosis and repair because they lack domain-specific understanding and validated correction workflows. This paper presents SmartHomeSecure, a prototype for automated detection and repair of Home Assistant configuration errors using lightweight program analysis and constraint-guided large language model generation. SmartHomeSecure parses YAML files, detects syntactic and common semantic errors, normalizes error context, applies deterministic auto-fixes for routine defects, and constructs constrained prompts that guide LLMs toward minimal and structurally val
    
[^312]: OpenSafeIntent：一个面向意图校准安全补全的诊断型基准

    OpenSafeIntent: A Diagnostic Benchmark for Intent-Calibrated Safe Completion

    [https://arxiv.org/abs/2607.02047](https://arxiv.org/abs/2607.02047)

    该论文提出OpenSafeIntent基准，通过700个受控提示集将良性、双重用途与恶意意图的提示进行配对控制，从而在排除主题、复杂度等干扰因素的前提下，精确诊断大语言模型能否依据用户意图进行安全补全。

    

    尽管人们期望语言模型能够回答合法的用户请求，并避免提供可能造成伤害的协助，但合法请求与有害请求之间的界限并不总是清晰。许多请求具有双重用途：同样的信息既可以服务于良性目的，也可能被用于恶意目的，而用户的意图可能并不明确。在此类情况下，简单地拒绝或顺从请求往往是不够的；模型必须在提供有用协助的同时不助长滥用，这种行为被称为“安全补全”。现有基准通常在独立采样的提示上评估安全性与双重用途行为，但这引发了一个问题：当提示在主题、复杂度或具体程度上存在差异时，很难判断模型行为的变化究竟是由提示意图驱动，还是由这些其他差异所致。为此，我们提出了OpenSafeIntent——一个包含700个受控提示集的基准，每个提示集中均包含良性、双重用途与恶意……（原文摘要在此处被截断）

    arXiv:2607.02047v2 Announce Type: replace-cross  Abstract: While language models are expected to answer legitimate user requests and avoid assistance that could cause harm, the distinction between legitimate and harmful requests is not always clear. Many requests are dual-use: the same information can serve both benign and malicious purposes, and the user's intent may be unclear. In such cases, simply refusing or complying with a request is often insufficient. Models must instead provide useful assistance without enabling misuse, a behavior known as safe completion. Existing benchmarks typically evaluate safety and dual-use behavior on independently sampled prompts, but this raises an issue: when prompts differ in topic, complexity, or specificity, it is difficult to determine whether changes in model behavior are driven by prompt intent or by these other differences. We thus introduce OpenSafeIntent, a benchmark of 700 controlled prompt-sets, each containing benign, dual-use, and mali
    
[^313]: 论大语言模型训练中学习率缩放的非线性

    On the Nonlinearity of Learning Rate Scaling for LLM Training

    [https://arxiv.org/abs/2606.29158](https://arxiv.org/abs/2606.29158)

    该论文通过大规模实证研究发现最优原始学习率在对数-对数空间中呈非线性向上弯曲，而最优有效学习率更接近对数线性关系，挑战了现有学习率迁移的对数线性缩放假设。

    

    学习率迁移对于降低大语言模型的训练成本至关重要：实践者无需在目标规模下进行学习率扫描，而是从较小规模的运行中进行外推。现有方法通常假设最优学习率在数据规模和模型大小上遵循对数线性缩放定律。我们仔细检验并评估了这一缩放定律。在我们对参数量从22M到1.072B、训练数据最多达1000亿token的GPT-2风格模型的实证研究中，我们使用三次拟合来估计最优学习率，并通过成对自举法量化其不确定性。最优原始学习率在对数-对数空间中表现出向上的弯曲，而最优有效学习率——即归一化权重空间中的步长——在测量范围内则更接近对数线性关系。我们的算力受限评估进一步发现，当拟合缩放定律的算力预算充足时，额外的……

    arXiv:2606.29158v2 Announce Type: replace-cross  Abstract: Learning-rate transfer is critical for reducing the cost of training large language models: instead of sweeping learning rates at target scale, practitioners extrapolate from smaller runs. Existing approaches often assume that the optimal learning rate follows a log-linear scaling law in data scale and model size. We carefully examine and evaluate this scaling law. In our empirical study of GPT-2--style models from 22M to 1.072B parameters trained on up to 100B tokens, we estimate optimal learning rates using cubic fits and quantify their uncertainty with a pairs bootstrap. The optimal raw learning rate exhibits upward curvature in log--log space, whereas the optimal effective learning rate---the step size in normalized weight space---follows a relationship closer to log-linear over the measured range. Our compute-constrained evaluation further finds that, when the compute budget for fitting the scaling law is sufficient, extra
    
[^314]: MotionPyramid：慢决策、快跟踪的由粗到细人形运动令牌

    MotionPyramid: Decide Slowly, Track Fast with Coarse-to-Fine Humanoid Motion Tokens

    [https://arxiv.org/abs/2606.20705](https://arxiv.org/abs/2606.20705)

    提出MotionPyramid，通过在0.8秒、0.16秒和20毫秒三个时间尺度上刷新的由粗到细人形运动令牌，让上层控制器以低至79比特/秒的速率慢速决策，而底层跟踪器逐帧快速反应，从而实现高效的人形机器人运动跟踪。

    

    控制器需要多频繁地与人形跟踪器对话——即让机器人跟随参考运动的策略——以及它应该说些什么？令牌式的接口用一个码描述一个控制步，因此位于跟踪器之上的控制器必须每秒决策五十次。我们主张决策与反馈应属于不同的时间尺度：控制器以自身的速率描述运动，而跟踪器则对每一帧的机器人状态作出反应。MotionPyramid通过三个细节层次的码实现这一点：这些码分别每0.8秒、0.16秒和20毫秒刷新一次，且仅从参考运动计算得出；跟踪器可以从最粗层开始向下执行任意数量的层次，而建立在冻结的码生成模型之上的控制器则只写出其速率所允许的数量的码。在仿真的Unitree G1上刻画这一权衡后，我们发现一个每0.8秒决策一次、以每秒79比特速率通信的控制器，其表现可以与一个每秒决策五十次的平坦码（每个码对应一个控制步）相匹配……

    arXiv:2606.20705v2 Announce Type: replace-cross  Abstract: How often does a controller need to speak to a humanoid tracker, the policy that makes the robot follow a reference motion, and what should it say? Token interfaces describe one control step per code, so a controller above the tracker must decide fifty times per second. We argue that decisions and feedback belong on different timescales: the controller describes the motion at its own rate, and the tracker reacts to the robot at every frame. MotionPyramid does this with codes at three levels of detail, refreshed every 0.8 s, 0.16 s and 20 ms and computed from the reference motion alone; the tracker executes any number of levels from the coarsest down, and a controller built on a frozen generative model of the codes writes only as many as its rate allows. Mapping the trade-off on a simulated Unitree G1, we find that a controller deciding every 0.8 s, at 79 bits per second, matches a flat code (one control step per code) that deci
    
[^315]: SpatialClaw：重新思考智能体空间推理的动作接口

    SpatialClaw: Rethinking Action Interface for Agentic Spatial Reasoning

    [https://arxiv.org/abs/2606.13673](https://arxiv.org/abs/2606.13673)

    提出了无需训练的SpatialClaw框架，通过重新设计工具调用的动作接口，使智能体能够更灵活地进行开放式、复杂的3D/4D空间推理。

    

    空间推理，即确定物体在三维空间中的位置、它们之间的关系以及它们如何移动的能力，仍然是视觉语言模型（VLM）面临的一项根本性挑战。工具增强型智能体试图通过为VLM配备专门化的感知模块来解决这一问题，然而其有效性受到调用这些工具的动作接口的限制。在本工作中，我们研究了这种接口的设计如何影响智能体进行开放式空间推理的能力。现有的空间智能体要么采用单次执行的代码执行方式，即在观察到任何中间结果之前就确定完整的分析策略，要么依赖结构化的工具调用接口，而这种接口在自由组合操作或针对每个任务定制分析方面通常灵活性较低。这两种设计对于开放式、复杂的3D/4D空间推理所能提供的灵活性都很有限。因此，我们提出了SpatialClaw，一个无需训练的框架

    arXiv:2606.13673v2 Announce Type: replace-cross  Abstract: Spatial reasoning, the ability to determine where objects are, how they relate, and how they move in 3D, remains a fundamental challenge for vision-language models (VLMs). Tool-augmented agents attempt to address this by augmenting VLMs with specialist perception modules, yet their effectiveness is bounded by the action interface through which those tools are invoked. In this work, we study how the design of this interface shapes the agent's capacity for open-ended spatial reasoning. Existing spatial agents either employ single-pass code execution, which commits to a full analysis strategy before any intermediate result is observed, or rely on a structured tool-call interface that often offers less flexibility for freely composing operations or tailoring the analysis to each task. Both designs offer limited flexibility for open-ended, complex 3D/4D spatial reasoning. We therefore propose SpatialClaw, a training-free framework f
    
[^316]: 学习记住什么：一个基于认知的多因子价值模型用于智能体记忆

    Learning What to Remember: A Cognitively Grounded Multi-Factor Value Model for Agentic Memory

    [https://arxiv.org/abs/2606.12945](https://arxiv.org/abs/2606.12945)

    该论文提出一个基于认知科学的七因子记忆价值函数，通过无梯度优化学习非负权重来决定 LLM 智能体应保留或遗忘哪些记忆，并揭示了用未来查询作为 oracle 评估会虚高保留率、将检索能力误当作遗忘能力的评估陷阱。

    

    arXiv:2606.12945v3 公告类型：替换 摘要：长期运行的 LLM 智能体所积累的历史信息远超任何上下文窗口的容量，因此必须在固定预算下对编码、遗忘和检索的内容进行甄别取舍。生产系统通常依赖查询相似度或时间新近度，但两者对于遗忘而言都是错误设定的，因为记忆淘汰发生在固化阶段，而此时未来的查询尚不可知。我们提出了一个多因子记忆价值函数 $V(m)=\sum_i w_i f_i(m)$，涵盖七个具有认知依据的因子（情绪强度、目标相关性、价值一致性、自我/用户相关性、任务效用、可靠性以及使用历史），其非负权重通过无梯度优化器从记忆保持目标中学习得到。我们还分离出一个评估陷阱：针对留出的问题（即 oracle）进行相关性评分，会使相似度保持率在 LongMemEval-S 上离线虚高至 0.979（流式为 91.2%），在 LoCoMo 上为 90.2%，这衡量的是检索能力而非遗忘能力。在盲固化条件下……

    arXiv:2606.12945v3 Announce Type: replace  Abstract: Long-running LLM agents accumulate histories far larger than any context window, forcing triage over what to encode, forget, and retrieve under a fixed budget. Production systems usually rely on query similarity or recency, both mis-specified for forgetting because eviction occurs at consolidation time, before the future query is known. We propose a multi-factor memory value function $V(m)=\sum_i w_i f_i(m)$ over seven cognitively grounded factors (emotional intensity, goal relevance, value alignment, self/user relevance, task utility, reliability, and usage history), with non-negative weights learned from retention objectives by a gradient-free optimiser. We also isolate an evaluation pitfall: scoring relevance against the held-out question (an oracle) inflates similarity retention to 0.979 offline (91.2% streaming) on LongMemEval-S and 90.2% on LoCoMo, measuring retrieval rather than forgetting. Under blind consolidation against th
    
[^317]: SPEA2$^+$：在SPEA2中改进密度估计并具有可证明运行时间保证

    SPEA2$^+$: Improved Density Estimation in SPEA2 with Provable Runtime Guarantees

    [https://arxiv.org/abs/2606.12382](https://arxiv.org/abs/2606.12382)

    本文首次对SPEA2处理支配解的组件进行运行时间分析，证明SPEA2无法高效覆盖OneTrapZeroTrap基准的帕累托前沿，并提出SPEA2$^+$通过改进密度估计来解决这一问题。

    

    强度帕累托进化算法2（SPEA2）是一种流行且著名的用于求解多目标优化问题的进化算法。尽管其广受欢迎，但针对SPEA2的理论分析直到最近才出现。此外，这些分析仅关注SPEA2如何处理非支配解，而忽略了负责处理支配解的算法组件。我们首次对SPEA2进行了运行时间分析，对这些组件进行了研究。我们证明，在常数种群规模和重复消除的相同设置下，与包括NSGA-II、NSGA-III和SMS-EMOA在内的其他著名算法不同，SPEA2无法高效地覆盖OneTrapZeroTrap基准问题的帕累托前沿。我们的结果表明，在适应度分配中使用第k个最近邻距离所提供的信号不足以维持支配个体之间的多样性。为了解决这...

    arXiv:2606.12382v2 Announce Type: replace-cross  Abstract: The Strength Pareto Evolutionary Algorithm 2 (SPEA2) is a popular and prominent evolutionary algorithm for solving multi-objective optimisation problems. Despite its popularity, theoretical analyses of SPEA2 have only appeared recently. Moreover, these analyses focus exclusively on how SPEA2 handles non-dominated solutions and disregard the algorithmic components responsible for handling dominated solutions. We conduct a first runtime analysis of SPEA2 for which these components are analysed. We prove that, unlike other prominent algorithms, including NSGA-II, NSGA-III and SMS-EMOA under the same setting of constant population size and duplicate elimination, SPEA2 is unable to cover the Pareto front of the OneTrapZeroTrap benchmark efficiently. Our results indicate that using k-th nearest-neighbour distance in the fitness assignment provides an insufficient signal to maintain diversity among dominated individuals. To address th
    
[^318]: 面向神经组合优化的组相对与成对策略优化：一项训练稳定性研究

    Group-Relative and Pairwise Policy Optimization for Neural Combinatorial Optimization: A Training-Stability Study

    [https://arxiv.org/abs/2606.10321](https://arxiv.org/abs/2606.10321)

    本研究首次系统评估了源自大语言模型对齐的无基线方法GRPO和P3O在神经组合优化中的表现，发现GRPO实现了与POMO相当的卓越训练稳定性（0/20次失稳），显著优于PPO和REINFORCE，同时保持相当的求解质量。

    

    神经组合优化（NCO）通常采用REINFORCE算法和冻结策略的rollout基线来训练自回归路由策略。我们研究了两种源自大语言模型对齐领域的无基线方法：组相对策略优化（GRPO），它对采样轨迹之间的优势进行归一化；以及成对近端策略优化（P3O），它通过比较轨迹对来学习。我们在一个统一框架下，使用五个随机种子、置信区间和配对显著性检验，在TSP和CVRP问题上将GRPO和P3O与POMO、REINFORCE和PPO进行对比评估，重点关注训练稳定性以及解的质量。尽管各方法在解的质量上相当，但训练稳定性差异显著：GRPO和POMO未出现任何失稳（各为0/20次运行），PPO在14/20次运行中出现失稳，REINFORCE和P3O则各在2/20次运行中失稳。Rollout基线的失稳情况随随机种子而变化（在TSP-100上为2/5），并且当使用指数基线或……（摘要在此处截断）

    arXiv:2606.10321v2 Announce Type: replace-cross  Abstract: Neural combinatorial optimization (NCO) typically trains autoregressive routing policies with REINFORCE and a frozen-policy rollout baseline. We investigate two baseline-free methods originating in large language model alignment: Group Relative Policy Optimization (GRPO), which normalizes advantages across sampled trajectories, and Pairwise Proximal Policy Optimization (P3O), which compares trajectory pairs. We evaluate GRPO and P3O against POMO, REINFORCE, and PPO on TSP and CVRP using a common framework, five random seeds, confidence intervals, and paired significance tests, focusing on training stability as well as solution quality. Despite comparable solution quality, stability differs markedly: GRPO and POMO show no destabilization (0/20 runs each), PPO destabilizes in 14/20 runs, and REINFORCE and P3O in 2/20 each. Rollout-baseline instability varies by seed (2/5 on TSP-100) and disappears with an exponential baseline or 
    
[^319]: 从上下文感知到冲突感知：面向大语言模型知识冲突的对比解码方法泛化

    From Context-Aware to Conflict-Aware: Generalizing Contrastive Decoding for Knowledge Conflict in LLMs

    [https://arxiv.org/abs/2606.10298](https://arxiv.org/abs/2606.10298)

    该论文提出将大语言模型的解码从上下文感知重构为冲突感知的权威分配，通过先验与上下文logits的仿射组合构建统一现有对比解码方法的幂函数族，并揭示了插值与外推两种模式的内在不对称性以更好地处理知识冲突。

    

    外部上下文与参数化先验之间的冲突仍然是大语言模型可靠生成面临的核心挑战。现有的对比解码方法依赖于上下文感知放大，即使上下文诱导的logit偏移指向错误答案，也会将其放大。为此，我们将解码重新定义为冲突感知的权威分配，利用冲突信号来调整先验与上下文的相对权重。我们证明，以权重 $1-\tau$ 和 $\tau$ 对先验和上下文的logits进行仿射组合可以产生一个幂函数族。该函数族统一了现有的对比解码方法，并可划分为插值和外推两种模式。这两种模式表现出固有的不对称性：插值将两个端点之间的成对token对数几率（log odds）限制在一定范围内，而外推则会将上下文偏移放大至超出上下文条件端点。为了研究这种不对称性，我们引入了TriState-Bench，一个模……（原文摘要在此截断）

    arXiv:2606.10298v2 Announce Type: replace  Abstract: Conflicts between external context and parametric priors remain a central challenge for reliable generation in large language models. Existing contrastive decoding methods rely on context-aware amplification, magnifying context-induced logit shifts even when they favor an incorrect answer. We therefore recast decoding as conflict-aware authority allocation, using conflict signals to adjust the relative weights of the prior and context. We show that an affine combination of prior and context logits with weights $1-\tau$ and $\tau$ yields a power family. This family unifies existing contrastive decoding methods and separates into two regimes, interpolation and extrapolation. They exhibit an inherent regime asymmetry: interpolation bounds pairwise token log odds between the two endpoints, whereas extrapolation amplifies contextual shifts beyond the context-conditioned endpoint. To study this asymmetry, we introduce TriState-Bench, a mod
    
[^320]: 面向数学推理的人工智能：语言模型、神经符号系统与可验证发现的综合综述

    Artificial Intelligence for Mathematical Reasoning: An Integrated Survey of Language Models, Neuro-symbolic Systems, and Verified Discovery

    [https://arxiv.org/abs/2606.08728](https://arxiv.org/abs/2606.08728)

    该综述以“理解—生成—验证”框架和可检验性逐步增强的监督阶梯，系统整合了六十年来AI数学推理研究，主张更强的验证器是将语言模型、神经符号系统等多源证据融合为可信数学成果的关键。

    

    数学推理已成为人工智能（AI）的核心前沿领域，然而正确的答案并不能有力证明系统真正理解了问题：文字题求解器可能通过错误的方程得出正确的数字，而证明助手也可能认证一个误解了题意的定理。本综述围绕一个问题组织梳理了六十年来人工智能在数学领域的研究：系统如何将来自题目文本、图形、形式化库、采样候选解、工具与验证器的证据融合为可信的结果？我们通过“理解—生成—验证”框架以及一个由日益可检验的产物构成的监督阶梯来分析每个系统，这些产物从表达式树和程序，一直到经内核检验的证明和经评估的构造。在数学文字题、几何与视觉数学、形式化定理证明与自动形式化以及数学发现等领域，我们论证每一个更强的校验器……（原文摘要在此处截断）

    arXiv:2606.08728v5 Announce Type: replace  Abstract: Mathematical reasoning has become a central frontier of artificial intelligence (AI), yet a correct answer is weak evidence that a problem was understood: a word-problem solver can reach the right number through the wrong equation, and a proof assistant can certify a theorem that mistranslates the question. This survey organizes six decades of AI for mathematics around one question: how do systems fuse evidence from problem text, diagrams, formal libraries, sampled candidates, tools, and verifiers into a result that can be trusted? We analyze every system through a comprehension-generation-verification framework and a supervision ladder of increasingly checkable artifacts, from expression trees and programs to kernel-checked proofs and evaluated constructions. Across math word problems, geometry and visual mathematics, formal theorem proving and autoformalization, and mathematical discovery, we argue that each stronger checker certif
    
[^321]: ITP-STDP：一种面向片上脉冲神经网络的高效硬件内在时序二次幂突触学习引擎

    ITP-STDP: A Hardware-Efficient Intrinsic-Timing Power-of-Two Synaptic Learning Engine for On-Chip SNNs

    [https://arxiv.org/abs/2606.06159](https://arxiv.org/abs/2606.06159)

    本文提出了ITP-STDP，一种采用二次幂权重与内在时序机制的硬件高效STDP学习引擎及其原型硬件架构，显著降低了片上SNN训练的硬件资源消耗与能耗。

    

    脉冲神经网络（SNNs）有望成为第三代神经网络，并在广泛的应用领域中受到越来越多的关注。然而，SNN中大量的突触连接导致训练期间片上学习算法需要进行密集的权重更新计算，从而造成大量的硬件资源占用和能耗。在现有的SNN学习算法中，脉冲时序依赖可塑性（STDP）是研究最广泛、应用最普遍的算法之一，是SNN中基础性的学习组件。为解决SNN训练相关的硬件和能耗开销，本文提出了内在时序二次幂STDP（ITP-STDP）及其对应的原型学习引擎硬件架构。该设计通过专用的平均场突触漂移模型进行动力学分析评估，并进一步验证……

    arXiv:2606.06159v2 Announce Type: replace-cross  Abstract: Spiking neural networks (SNNs) have the potential to emerge as the third generation of neural networks and have attracted increasing attention across a wide range of applications. However, the large number of synaptic connections in SNNs leads to intensive weight-update computation by on-chip learning algorithms during training, resulting in substantial hardware resource utilization and energy consumption. Among existing SNN learning algorithms, spike-timing-dependent plasticity (STDP) is one of the most extensively studied and widely adopted, serving as a fundamental learning component in SNNs. To address the hardware and energy overheads associated with SNN training, this paper presents intrinsic-timing power-of-two STDP (ITP-STDP) and its corresponding prototype learning engine hardware architecture. The proposed design is evaluated through a dedicated mean-field synaptic drift model for dynamical analysis and further valida
    
[^322]: 推理模型中的极低比特推理：失效模式与针对性恢复

    Extreme Low-Bit Inference in Reasoning Models: Failure Modes and Targeted Recovery

    [https://arxiv.org/abs/2606.02011](https://arxiv.org/abs/2606.02011)

    该研究揭示了2比特量化推理模型存在“路径寻找失效”与“承诺失效”两种截然不同的失效模式，并针对性提出FP16规划与循环救援两种干预方法，将Qwen3-8B在MATH-500上的准确率从17.2%恢复至74.2%。

    

    大型推理模型（LRMs）在生成最终答案之前会产生冗长的推理轨迹，这使得推理成本高昂。量化是降低这一成本的自然方法。然而，激进的压缩会以质上截然不同的方式破坏模型，而不同的破坏方式需要不同的解决方案。我们研究了2比特量化下的完整推理轨迹，发现了两种截然不同的失效模式：路径寻找失效，即模型在无效步骤上循环往复而始终无法得出有效答案；以及承诺失效，即模型在推理中途已经得到正确答案，却继续推理而不停止。我们针对每种失效模式各提出一种针对性干预措施：FP16规划，通过提供高精度的推理大纲使2比特模型保持在正轨上；以及循环救援，通过检测重复行为，要么提交当前答案，要么以全精度重新运行该样例。在Qwen3-8B上，循环救援将MATH-500准确率从17.2%恢复至74.2%，并缩短了平均推理轨迹长度。

    arXiv:2606.02011v2 Announce Type: replace  Abstract: Large Reasoning Models (LRMs) generate long reasoning traces before producing an answer, making inference expensive. Quantization is a natural way to cut this cost. However, aggressive compression breaks models in qualitatively different ways that require different solutions. We study full reasoning traces under 2-bit quantization and find two distinct failure modes: path-finding failure, where the model loops over unproductive steps without ever reaching a valid answer, and commitment failure, where it reaches a correct answer mid-trace but keeps going instead of stopping. We propose one targeted intervention for each - FP16 planning, which provides a high-precision outline that keeps the 2-bit model on track, and loop rescue, which detects repetition and either commits to the current answer or reruns the example at full precision. On Qwen3-8B, loop rescue recovers MATH-500 accuracy from 17.2% to 74.2% and reduces average trace leng
    
[^323]: 二手车销售机器人？部分信息条件下LLM作为议价代理的诚实性与轻信性

    Used Car Salesbots? Honesty and Credulity of LLMs as Bargaining Agents under Partial Information

    [https://arxiv.org/abs/2605.31445](https://arxiv.org/abs/2605.31445)

    本研究在模拟议价场景中评估LLM智能体在不同信息条件下的博弈表现、诚实性与轻信性，发现现成LLM显著偏离博弈论均衡，而以利润最大化为目标的优化会提升谈判能力但降低诚实度与信任度。

    

    在这项工作中，我们研究了模拟议价场景中的智能体，其中买方和卖方通过文本渠道进行沟通，并尝试在不同的信息机制（完全信息、信息不对称或相互不确定性）下协商达成互利的交易。我们根据博弈论解来评估它们的性能，并进一步研究它们的诚实性（即披露或隐瞒信息、误导或欺骗对方的倾向）以及轻信性（即信任或不信任对方所提供信息的倾向）。我们研究了采用简单提示框架的零样本LLM智能体以及经过微调的智能体，以探究将智能体优化为最大化财务收益，是否会使它们成为更强的谈判者，但同时也更不诚实、更不轻信。我们发现，现成的LLM均显著偏离博弈论均衡，它们试图“欺骗...

    arXiv:2605.31445v2 Announce Type: replace-cross  Abstract: In this work we study agents in simulated bargaining scenarios, where a buyer and a seller communicate through a text channel and attempt to negotiate mutually beneficial trades, under different information regimes (complete information, information asymmetry or mutual uncertainty). We evaluate their performance w.r.t. game-theoretical solutions and further investigate their honesty (their tendency to disclose or withhold information or to mislead and deceive) as well as their credulity (their tendency to trust or distrust information provided by the other agent). We study zero-shot LLM agents with simple prompting scaffolding as well as fine-tuned agents, in order to investigate whether optimising the agents to maximise financial profits makes them stronger negotiators but also more dishonest and less trusting.   We find that off-the-shelf LLMs all substantially deviate from game-theoretical equilibria, they attempt to "deceiv
    
[^324]: REED：面向跨域语言隐写分析的后训练表示编辑

    REED: Post-Training Representation Editing for Cross-Domain Linguistic Steganalysis

    [https://arxiv.org/abs/2605.28298](https://arxiv.org/abs/2605.28298)

    提出了一种后训练表示编辑方法REED，在检测器训练完成后冻结特征提取器和分类器，并在分类前对中间表示进行确定性编辑（如构建域偏移向量），以提升跨域语言隐写分析的检测性能。

    

    在语言隐写分析的现实场景中，被测试的文本通常来自未见过的领域，这些领域具有不同的词汇、主题、写作风格和隐写生成模式，这会显著降低检测性能。尽管现有的跨域隐写分析方法可以通过分布对齐、域不变特征学习等手段有效缓解这一问题，但检测性能仍不理想。本文提出了一种面向跨域语言隐写分析的后训练表示编辑方法。具体而言，检测器首先在源域数据上进行训练，随后保持特征提取器和分类器冻结，在分类之前对中间表示进行确定性编辑。对于域适应，我们从源域和目标域的边缘表示构建域偏移向量。对于域泛化，我们推导了源（摘要在此处截断）

    arXiv:2605.28298v2 Announce Type: replace  Abstract: In real-world scenarios of linguistic steganalysis, tested texts usually come from unseen domains with different vocabularies, topics, writing styles, and steganographic generation patterns, which can significantly degrade the detection performance. Although existing cross-domain steganalysis methods can effectively alleviate this problem through distribution alignment, domain-invariant feature learning, etc., the detection performance is not satisfactory. In this paper, we propose a post-training representation editing method for cross-domain linguistic steganalysis. Specifically, the detector is first trained on source-domain data, and then the feature extractor and classifier are kept frozen, and the intermediate representations are deterministically edited before classification. For domain adaptation, we construct a domain-offset vector from marginal source and target representations. For domain generalization, we derive a source
    
[^325]: 基于局部距离的数据欧几里得嵌入

    Euclidean Embedding of Data Using Local Distances

    [https://arxiv.org/abs/2605.19243](https://arxiv.org/abs/2605.19243)

    本文提出一种仅依赖局部距离图、无需先验向量表示的变分方法，通过无坐标形式的欧拉-拉格朗日方程将局部图距离匹配到欧几里得度量，并将非线性方程转化为迭代求解的稀疏线性问题，从而恢复数据全局一致的欧几里得嵌入。

    

    我们研究了在仅给定局部距离图的条件下，恢复数据全局一致欧几里得嵌入的问题，并提出了一种能够最优表示这些距离的方法。该方法仅作用于由成对距离加权的邻域图，不需要数据的任何先验向量表示。嵌入通过求解一个变分问题获得，该问题将图上的局部距离与由嵌入函数的微分所诱导的欧几里得度量相匹配。所得的欧拉-拉格朗日方程以无坐标（coordinate-free）形式导出，使得所有算子都可以仅凭距离图直接计算。尽管这些方程是非线性的，且其非线性项缺乏显式表达式，但研究证明它们可以通过迭代更新的稀疏线性问题加以求解。该方法的主要贡献是： 导出了控制该问题的函数方程……

    arXiv:2605.19243v2 Announce Type: replace-cross  Abstract: We study the problem of recovering a globally consistent Euclidean embedding of data, given only a local distance graph and propose a method that optimally represents these distances. The method operates solely on a neighborhood graph weighted by pairwise distances, without requiring any prior vector representation of the data. The embedding is obtained by solving a variational problem that matches local, on-graph distances to the Euclidean metric, induced by the differentials of the embedding functions. The resulting Euler-Lagrange equations are derived in a coordinate-free form, enabling direct evaluation of all operators from the distance graph alone. Though non-linear and missing an explicit expression for their non-linearity, these equations are shown to be resolved as an iteratively updated sparse linear problem. The main contributions of the proposed approach are (a) the derivation of the functional equations governing t
    
[^326]: 感官紧闭：全模态大语言模型中的“表征-行动鸿沟”

    Senses Wide Shut: A Representation-Action Gap in Omnimodal LLMs

    [https://arxiv.org/abs/2605.13737](https://arxiv.org/abs/2605.13737)

    本文提出基于长电影的冲突检测基准IMAVB，揭示了全模态大模型中普遍存在的“表征-行动鸿沟”：模型内部隐藏状态能可靠编码文本前提与视听感知之间的冲突，但在输出行为上却几乎从不拒绝错误的断言。

    

    当一个全模态大语言模型接受了一个其文本前提与它实际看到或听到的内容相矛盾的问题时，失败究竟出在感知还是行动上？近期的全模态模型被定位为能够联合处理视频、音频和文本的以感知为根基的智能体，然而一种最基本的接地（grounding）形式仍未被检验：识别出与模型自身感觉输入相冲突的文本断言。我们提出IMAVB，这是一个精心构建的包含500个长电影片段的基准，采用2x2设计，交叉目标模态（视觉、音频）与前提条件（标准、误导性），使我们能够将冲突检测与普通的多模态理解分离开来测量。在八个开源全模态大语言模型以及Gemini 3.1 Pro上，我们记录到一种“表征-行动鸿沟”：隐藏状态能够可靠地编码前提与感知之间的不匹配，即便同样的模型在输出中几乎从不拒绝这些虚假断言。在行为层面，模型陷入……（摘要原文在此处被截断）

    arXiv:2605.13737v2 Announce Type: replace  Abstract: When an omnimodal large language model accepts a question whose textual premise contradicts what it actually sees or hears, does the failure lie in perception or in action? Recent omnimodal models are positioned as perception-grounded agents that jointly process video, audio, and text, yet a basic form of grounding remains untested: catching a textual claim that conflicts with the model's own sensory input. We introduce IMAVB, a curated 500-clip benchmark of long-form movies with a 2x2 design crossing target modality (vision, audio) and premise condition (standard, misleading), which lets us measure conflict detection separately from ordinary multimodal comprehension. Across eight open-source omnimodal LLMs and Gemini 3.1 Pro, we document a Representation-Action Gap: hidden states reliably encode premise-perception mismatches even when the same models almost never reject the false claim in their outputs. Behaviorally, models fall int
    
[^327]: DiffScore：超越自回归似然的文本评估

    DiffScore: Text Evaluation Beyond Autoregressive Likelihood

    [https://arxiv.org/abs/2605.11601](https://arxiv.org/abs/2605.11601)

    DiffScore 提出基于掩码大扩散语言模型的掩码重建评估范式，利用双向上下文测量文本可恢复性，消除了自回归评估的位置偏差，并能区分忠实性与流畅性。

    

    自回归语言模型被广泛用于文本评估，然而其从左到右的分解方式引入了位置偏差。在左侧上下文有限的情况下对早期词元进行评分，会将架构上的不对称性与文本的内在质量混为一谈。为解决这一问题，我们提出掩码重建这一替代范式，利用完整的双向上下文评估每个词元，并通过掩码大扩散语言模型将其实现为 DiffScore。通过测量文本在不同连续掩码率下的可恢复性，DiffScore 消除了位置偏差，并自然地建立了从局部流畅性到全局连贯性的评估层级。此外，它还解锁了自回归方法无法实现的诊断工具，包括多时间步质量画像以及双向逐点互信息（PMI）分解，从而将依赖源文本的忠实性与独立于源文本的流畅性解耦。全面的实验……（摘要截断）

    arXiv:2605.11601v2 Announce Type: replace-cross  Abstract: Autoregressive language models are widely used for text evaluation, however, their left-to-right factorization introduces positional bias. Scoring early tokens under limited leftward context conflates architectural asymmetry with intrinsic text quality. To address this, we propose masked reconstruction, an alternative paradigm that evaluates every token using full bidirectional context, instantiated as DiffScore via Masked Large Diffusion Language Models. By measuring text recoverability across continuous masking rates, DiffScore eliminates positional bias and naturally establishes an evaluation hierarchy from local fluency to global coherence. Furthermore, it unlocks diagnostic tools unavailable to autoregressive approaches, including multi-timestep quality profiles and bidirectional pointwise mutual information (PMI) decomposition to disentangle source-conditioned faithfulness from source-independent fluency. Comprehensive ex
    
[^328]: SenseBench：面向大型视觉-语言模型的遥感低层视觉感知与描述基准

    SenseBench: A Benchmark for Remote Sensing Low-Level Visual Perception and Description in Large Vision-Language Models

    [https://arxiv.org/abs/2605.10576](https://arxiv.org/abs/2605.10576)

    提出了首个遥感低层视觉感知与描述诊断基准SenseBench，基于物理驱动的层次化分类体系统一无参考与有参考两种范式，包含超过1万个实例，用以评估视觉-语言模型感知和表述遥感图像退化现象的能力。

    

    低层视觉感知是可靠遥感（RS）图像分析的基础，然而当前的图像质量评估（IQA）方法输出的是不可解释的标量分数，而非刻画由物理机制驱动的遥感退化现象，这与遥感专家的诊断需求存在显著偏差。尽管视觉-语言模型（VLM）通过提供基于语言的图像质量评估展现出引人注目的替代方案，但其视觉先验严重偏向地面自然图像。因此，VLM能否克服这一领域差距以感知和表述遥感伪影，仍缺乏充分研究。为弥合这一差距，我们提出了SenseBench，这是首个专门用于遥感低层视觉感知与描述的诊断型基准。在基于物理的层次化分类体系驱动下——该体系统一了无参考与有参考两种评估范式——SenseBench包含超过1万个精心筛选的实例，涵盖6个主要类别和22个细分类别（原文在此处截断）

    arXiv:2605.10576v2 Announce Type: replace-cross  Abstract: Low-level visual perception underpins reliable remote sensing (RS) image analysis, yet current image quality assessment (IQA) methods output uninterpretable scalar scores rather than characterizing physics-driven RS degradations, deviating markedly from the diagnostic needs of RS experts. While Vision-Language Models (VLMs) present a compelling alternative by delivering language-grounded IQA, their visual priors are heavily biased toward ground-level natural images. Consequently, whether VLMs can overcome this domain gap to perceive and articulate RS artifacts remains insufficiently studied. To bridge this gap, we propose \textbf{SenseBench}, the first dedicated diagnostic benchmark for RS low-level visual perception and description. Driven by a physics-based hierarchical taxonomy that unifies both non-reference and reference-based paradigms, SenseBench features over 10K meticulously curated instances across 6 major and 22 fine
    
[^329]: HyperEyes：面向并行多模态搜索智能体的双粒度效率感知强化学习

    HyperEyes: Dual-Grained Efficiency-Aware Reinforcement Learning for Parallel Multimodal Search Agents

    [https://arxiv.org/abs/2605.07177](https://arxiv.org/abs/2605.07177)

    HyperEyes提出了一种将视觉定位与检索融合为单一原子动作的并行多模态搜索智能体，通过双粒度效率感知强化学习框架训练模型在一轮内并发派发多个接地查询，实现“搜索得更宽而非更长”，将推理效率作为一等训练目标。

    

    现有的多模态搜索智能体以顺序方式处理目标实体，每个实体发起一次工具调用，当查询自然分解为多个独立的子检索时，会累积冗余的交互轮次。对于这类可分解的查询，我们认为有效的多模态智能体应该“搜索得更宽”而非“搜索得更长”：即在一轮内并发派发多个接地的查询。为此，我们提出了HyperEyes，一个并行多模态搜索智能体，它将视觉定位与检索融合为单一原子动作，并将推理效率作为一等训练目标。在冷启动监督方面，我们开发了一个面向并行的数据合成流水线，涵盖视觉多实体和文本多约束查询，并通过渐进拒绝采样筛选以效率为导向的轨迹。我们的核心贡献是一个双粒度效率感知强化学习框架……（摘要原文在此处截断）

    arXiv:2605.07177v3 Announce Type: replace-cross  Abstract: Existing multimodal search agents process target entities sequentially, issuing one tool call per entity and accumulating redundant interaction rounds whenever a query naturally decomposes into independent sub-retrievals. For such decomposable queries, we argue that effective multimodal agents should search wider rather than longer: dispatching multiple grounded queries concurrently within a round. To this end, we present HyperEyes, a parallel multimodal search agent that fuses visual grounding and retrieval into a single atomic action and treats inference efficiency as a first-class training objective. For cold-start supervision, we develop a Parallel-Amenable Data Synthesis Pipeline covering visual multi-entity and textual multi-constraint queries, and curate efficiency-oriented trajectories via Progressive Rejection Sampling. Our central contribution is a Dual-Grained Efficiency-Aware Reinforcement Learning framework that op
    
[^330]: 新手描述者如何编辑AI草稿？草稿质量在音频描述创作中的作用

    How Do Novice Describers Edit AI Drafts? The Role of Draft Quality in Audio Description Authoring

    [https://arxiv.org/abs/2605.05348](https://arxiv.org/abs/2605.05348)

    研究发现AI草稿质量对音频描述创作至关重要：高质量的GenAD草稿可将完成时间缩短一半以上并显著降低认知负荷，而低质量草稿收益有限，表明存在一个发挥效用的最低质量阈值。

    

    音频描述（AD）是为盲人和低视力观众讲述视频中视觉元素的技术。最近的研究表明，为新手描述者提供AI生成的草稿作为起点，有助于产出更高质量的音频描述，并降低了入门门槛。然而，草稿质量如何影响编辑过程仍是一个悬而未决的问题。我们通过GenAD（一个融合无障碍指南和上下文视频信息的音频描述生成流水线）和RefineAD（一个支持人工修订的编辑界面）来研究这一问题。人机贡献从文本、时间和表达方式三个维度进行衡量。在一项被试内研究中，我们比较了从零创作与编辑不同质量的AI草稿两种方式。结果显示，GenAD草稿将完成时间缩短了一半以上，并显著降低了认知负荷。相比之下，由简单、无引导的提示生成的基线草稿仅带来有限的益处，这表明AI草稿要发挥作用存在一个最低质量阈值。

    arXiv:2605.05348v2 Announce Type: replace-cross  Abstract: Audio description (AD) narrates visual elements in video for blind and low-vision audiences. Recent work has shown that giving novice describers an AI-generated draft to start from helps produce higher-quality AD and lowers the barrier to entry. What remains an open question is how draft quality shapes the editing process. We investigate this through GenAD, an AD generation pipeline that incorporates accessibility guidelines and contextual video information, and RefineAD, an editing interface for human revisions. Human-AI contributions are measured across text, timing, and delivery. In a within-subjects study, we compared authoring from scratch against editing AI drafts of varying quality. GenAD drafts cut completion time by more than half and significantly reduced cognitive load. In contrast, baseline drafts generated from simple, unguided prompts offered only modest benefits, pointing to a minimum quality threshold for effect
    
[^331]: 基于联合令牌掩码与检测的上下文感知无线令牌通信

    Context-Aware Wireless Token Communication via Joint Token Masking and Detection

    [https://arxiv.org/abs/2605.02123](https://arxiv.org/abs/2605.02123)

    该论文提出一种上下文感知的无线令牌通信框架，通过发射端基于MLM的令牌掩码策略与接收端结合信道似然和上下文先验的贝叶斯令牌检测的联合设计，在噪声信道下实现高效且鲁棒的令牌通信。

    

    随着基于令牌的语言驱动应用日益普及，传统通信系统忽略了上下文中令牌之间的依赖关系，并采用统一的资源分配方式，导致在信道受损情况下无线资源利用效率低下。本文提出一种上下文感知的令牌通信框架，利用掩码语言模型作为发射机与接收机之间共享的上下文模型。在接收端，我们开发了一种上下文感知的令牌检测方法，在贝叶斯框架下将信道似然与基于MLM的上下文先验相结合，从而在噪声信道上实现鲁棒的令牌推断。在发射端，我们提出一种上下文感知的令牌掩码策略，选择性地省略那些可在接收端被可靠推断出的令牌，使有限的功率预算得以集中于信息量更大的令牌上。这些组件通过共享的MLM进行联合设计。

    arXiv:2605.02123v2 Announce Type: replace-cross  Abstract: While token-based, language-driven applications become increasingly prevalent, conventional communication systems ignore contextual token dependencies and allocate resources uniformly, leading to inefficient wireless resource use under channel impairments. In this paper, we propose a context-aware token communication framework that leverages a masked language model (MLM) as a shared contextual model between the transmitter (Tx) and receiver (Rx). At the Rx, we develop a context-aware token detection method that integrates channel likelihoods with MLM-based contextual priors under a Bayesian formulation, enabling robust token inference over noisy channels. At the Tx, we propose a context-aware token masking strategy that selectively omits tokens that can be reliably inferred at the Rx, allowing the available power budget to be concentrated on more informative tokens. These components are jointly designed through a shared MLM, es
    
[^332]: 推理余量比率：一个用于约束条件下推理稳定性的提议框架——一项探索性模拟研究

    Inference Headroom Ratio: A Proposed Framework for Inference Stability Under Constraint - An Exploratory Simulation Study

    [https://arxiv.org/abs/2604.19760](https://arxiv.org/abs/2604.19760)

    该论文提出推理余量比率 IHR = C/(U + K)，将系统推理能力与环境不确定性及约束负载统一为单一无量纲指标，并通过模拟发现崩溃频率随 IHR 上升而急剧下降，且存在约 1.1–1.2 的统计阈值。

    

    我们提出推理余量比率 IHR = C/(U + K)，它将系统的有效推理能力 C 与环境不确定性 U 和约束负载 K 对系统提出的需求联系起来。IHR 以单一无量纲余量的形式，表达了相对于环境所需而言还剩余多少推理能力。我们在三个程式化的模拟中研究该比率，其中 C、U 和 K 被直接设定。崩溃：随着 IHR 上升，模拟的崩溃频率急剧下降。逻辑斯蒂拟合将统计阈值 IHR* 定位在 1.194（95% 区间 1.146–1.248），在无正则化时为 1.095（1.063–1.133）。因此，该阈值是模型与估计量的属性。波动：U 和 K 的高斯波动通过该比率的凸性提高了平均 IHR。在测试范围内，它们总体上降低了低于 IHR* 的持续时间（在略微的初始增加之后）以及预期的崩溃概率。（注：原文摘要在此处被截断）

    arXiv:2604.19760v2 Announce Type: replace  Abstract: We propose the Inference Headroom Ratio, IHR = C/(U + K), which relates a system's effective inferential capacity C to the demand placed on it by environmental uncertainty U and constraint load K. IHR expresses, as a single dimensionless margin, how much inferential capacity remains relative to what the environment requires.   We study the ratio in three stylised simulations in which C, U and K are set directly.   Collapse: Simulated collapse frequency falls sharply as IHR rises. A logistic fit locates a statistical threshold IHR* at 1.194 (95% interval 1.146-1.248), or at 1.095 (1.063-1.133) without regularisation. The threshold is therefore a property of the model and the estimator.   Fluctuation: Gaussian fluctuations in U and K raise mean IHR, through the convexity of the ratio. Over the tested range they lower, overall, both the time spent below IHR* (after a slight initial increase) and the expected collapse probability.   Regu
    
[^333]: 超越相关性：LLM时代以效用为中心的检索

    Beyond Relevance: Utility-Centric Retrieval in the LLM Era

    [https://arxiv.org/abs/2604.08920](https://arxiv.org/abs/2604.08920)

    本文提出，随着RAG范式的兴起，检索系统的评估与优化目标应从传统的主题相关性转向“以LLM为中心的效用”，即以检索信息对大语言模型生成、推理、验证与行动质量的实际提升作为衡量标准。

    

    信息检索系统传统上优化的是主题相关性，即检索到的文档与查询的匹配程度。然而，相关性只是对更深层目标——效用（utility）的一种近似，即检索到的信息是否真正有助于完成用户的底层任务。检索增强生成（RAG）的兴起从根本上改变了这一范式：检索到的文档不再由用户直接消费，而是作为大语言模型（LLM）生成答案的证据来源。因此，检索效果必须依据其对生成质量的贡献来评估，而不能仅依靠基于相关性的排序指标。本教程认为，检索目标正在从以相关性为中心的优化，演变为以LLM为中心的效用——即检索到的信息能在多大程度上改善目标LLM的生成、推理、验证或行动质量。

    arXiv:2604.08920v2 Announce Type: replace-cross  Abstract: Information retrieval systems have traditionally optimized for topical relevance, the degree to which retrieved documents match a query. However, relevance only approximates a deeper goal: utility, namely, whether retrieved information helps accomplish a user's underlying task. The emergence of retrieval-augmented generation (RAG) fundamentally changes this paradigm. Retrieved documents are no longer consumed directly by users but instead serve as evidence for large language models (LLMs) that produce answers. As a result, retrieval effectiveness must be evaluated by its contribution to generation quality rather than by relevance-based ranking metrics alone. This tutorial argues that retrieval objectives are evolving from relevance-centric optimization toward LLM-centric utility. We define LLM-centric utility as the extent to which retrieved information improves a target LLM's generation, reasoning, verification, or action qual
    
[^334]: APPA：面向大语言模型公平联邦RLHF的自适应偏好多元化对齐

    APPA: Adaptive Preference Pluralistic Alignment for Fair Federated RLHF of LLMs

    [https://arxiv.org/abs/2604.04261](https://arxiv.org/abs/2604.04261)

    APPA提出了一种自适应偏好多元化对齐框架，通过根据各群体对齐历史对群体级奖励进行加权聚合，在联邦RLHF中兼顾公平性与平均对齐性能，解决了平均聚合和最小聚合各自的缺陷。

    

    将大语言模型（LLM）与多样化的人类偏好进行对齐需要多元化对齐，即单个模型必须同时尊重多个不同群体的价值观。在联邦式人类反馈强化学习（FedRLHF）中，各群体无需集中化偏好数据即可对齐共享策略，这使得公平的奖励聚合至关重要。平均聚合会系统性地导致表现最差的群体对齐不足，而最小值聚合虽然优先考虑最差群体的表现，却以牺牲平均对齐水平为代价。我们提出了APPA，一个用于服务器端奖励聚合的自适应偏好多元化对齐框架。该框架根据每个群体的对齐历史对其群体级奖励进行加权，并且仅在公平性指标显示各群体受到不均衡对待时才重新加权。APPA被集成到基于近端策略优化（PPO）的FedRLHF流水线中，并在GLOBALQA和OQA数据集上跨三个模型系列进行了评估。

    arXiv:2604.04261v2 Announce Type: replace-cross  Abstract: Aligning Large Language Models (LLMs) with diverse human preferences requires pluralistic alignment, where a single model must respect the values of multiple distinct groups simultaneously. In Federated Reinforcement Learning from Human Feedback (FedRLHF), these groups align a shared policy without centralizing preference data, which makes fair reward aggregation essential. Average aggregation systematically under-aligns worst-performing groups, while min aggregation prioritizes worst-group performance at the cost of average alignment. We propose APPA, an Adaptive Preference Pluralistic Alignment framework for server-side reward aggregation. It weights group-level rewards by each group's alignment history and reweights only when a fairness metric shows that groups are unevenly served. Integrated into a Proximal Policy Optimization (PPO)-based FedRLHF pipeline, APPA is evaluated on GLOBALQA and OQA across three model families up
    
[^335]: AlphaFlowTSE：基于条件AlphaFlow的单步生成式目标说话人提取

    AlphaFlowTSE: One-Step Generative Target Speaker Extraction via Conditional AlphaFlow

    [https://arxiv.org/abs/2603.10701](https://arxiv.org/abs/2603.10701)

    提出AlphaFlowTSE，将目标说话人提取建模为混合语音到目标语音的有限区间传输，通过无需JVP的条件AlphaFlow目标结合局部轨迹匹配与教师-学生监督，实现无需多步采样的单步高质量低延迟语音提取。

    

    目标说话人提取（TSE）旨在利用目标说话人的一段简短注册语音，从多人混合语音中恢复指定说话人的语音。真实的对话应用要求在复杂混合条件下同时具备高提取质量和低延迟推理。现有的生成式TSE方法提升了语音保真度，但基于扩散模型和流模型的方法通常依赖多步采样。单步变体虽然降低了迭代推理成本，但往往需要估计与混合比例相关的轨迹坐标，从而引入了额外的依赖。我们提出AlphaFlowTSE，将TSE表述为从观测混合语音到干净目标语音的有限区间传输。AlphaFlowTSE沿混合语音到目标语音的轨迹学习条件平均速度，并使用无需雅可比向量积（JVP-free）的AlphaFlow目标函数，将局部轨迹匹配与区间一致的教师-学生监督相结合。

    arXiv:2603.10701v2 Announce Type: replace-cross  Abstract: Target speaker extraction (TSE) aims to recover the speech of a specified speaker from a multi-talker mixture using a short enrollment utterance from that speaker. Real conversational applications require both high extraction quality and low-latency inference across complex mixture conditions. Existing generative TSE approaches improve speech fidelity, but diffusion and flow-based models usually rely on multi-step sampling. One-step variants reduce iterative inference cost, yet often require estimating a trajectory coordinate related to the mixing ratio, introducing an additional dependency. We propose AlphaFlowTSE, which formulates TSE as finite-interval transport from the observed mixture to clean target speech. AlphaFlowTSE learns a conditional mean velocity along a mixture-to-target trajectory and uses a JVP-free AlphaFlow objective that combines local trajectory matching with interval-consistent teacher--student supervisio
    
[^336]: KL正则化多臂老虎机的近最优后悔界

    Near-Optimal Regret for KL-Regularized Multi-Armed Bandits

    [https://arxiv.org/abs/2603.02155](https://arxiv.org/abs/2603.02155)

    该论文通过新颖的分层论证对KL-UCB算法进行精细分析，首次给出了对臂数 $K$ 呈线性依赖的高概率后悔上界 $\tilde{O}(\eta K\log^2T)$，并以首个非常数下界 $\Omega(\eta K\log T)$ 证明了其近紧性。

    

    近年来的研究表明，带有KL正则化目标的强化学习能够获得更快的收敛速度或对数级后悔，这与未正则化设定下经典的 $\sqrt{T}$ 型后悔形成鲜明对比。然而，即使是针对多臂老虎机（MAB）这一特殊情形，关于KL正则化目标的在线学习的统计效率仍然远未被完全刻画。我们通过对KL-UCB算法进行精细分析，并采用一种新颖的分层论证方法，解决了多臂老虎机中的这一问题，得到了 $\tilde{O}(\eta K\log^2T)$ 的上界：这是首个对臂数 $K$ 呈线性依赖的高概率后悔界。其中，$T$ 表示时间范围，$K$ 表示臂数，$\eta^{-1}$ 表示正则化强度，$\tilde{O}$ 隐藏了除涉及 $\log T$ 之外的所有对数因子。我们分析的近紧性由首个非常数下界 $\Omega(\eta K \log T)$ 所证实……

    arXiv:2603.02155v2 Announce Type: replace  Abstract: Recent studies have shown that reinforcement learning with KL-regularized objectives can enjoy faster rates of convergence or logarithmic regret, in contrast to the classical $\sqrt{T}$-type regret in the unregularized setting. However, the statistical efficiency of online learning with respect to KL-regularized objectives remains far from completely characterized, even when specialized to multi-armed bandits (MABs). We address this problem for MABs via a sharp analysis of KL-UCB using a novel peeling argument, which yields a $\tilde{O}(\eta K\log^2T)$ upper bound: the first high-probability regret bound with linear dependence on $K$. Here, $T$ is the time horizon, $K$ is the number of arms, $\eta^{-1}$ is the regularization intensity, and $\tilde{O}$ hides all logarithmic factors except those involving $\log T$. The near-tightness of our analysis is certified by the first non-constant lower bound $\Omega(\eta K \log T)$, which follo
    
[^337]: 智能体的原子性：暴露、利用与缓解浏览器操作智能体中的TOCTOU漏洞

    Atomicity for Agents: Exposing, Exploiting, and Mitigating TOCTOU Vulnerabilities in Browser-Use Agents

    [https://arxiv.org/abs/2603.00476](https://arxiv.org/abs/2603.00476)

    该论文首次将浏览器操作智能体中网页在观察与执行之间变化的问题框架化为TOCTOU漏洞，提出DynWeb基准并通过实验证明所有11个被评估的智能体系统均存在此漏洞。

    

    浏览器操作智能体通过结构化DOM接口或基于页面截图运行的视觉-语言模型来自动化日常网页任务。然而，由于广告、异步加载和定时更新，网页可能会在观察与动作执行之间发生变化，导致智能体基于过时的假设采取行动。我们将这种时间上的不匹配框架化为浏览器操作智能体中的“检查时间到使用时间”（TOCTOU）漏洞，即规划期间的页面变化可能在执行前改变计划动作的目标、取值或有效性。我们引入了DynWeb基准，涵盖合成网站和真实网站，并在不同的观察和动作模态下评估了10个开源智能体以及Codex的计算机使用功能。所有11个被评估的系统均表现出至少一次TOCTOU违规，表明该漏洞并不局限于某种特定的智能体设计。为减少这种暴露风险，我们设计了一个轻量级的预……（摘要原文截断于此）

    arXiv:2603.00476v2 Announce Type: replace-cross  Abstract: Browser-use agents automate everyday web tasks through structured DOM interfaces or vision-language models operating on page screenshots. However, web pages can change between observation and action execution due to advertisements, asynchronous loading, and timed updates, causing agents to act on stale assumptions. We frame this temporal mismatch as a time-of-check to time-of-use (TOCTOU) vulnerability in browser-use agents, where page changes during planning can alter the target, value, or validity of a planned action before execution. We introduce DynWeb, a benchmark spanning synthesized and real-world websites, and evaluate 10 open-source agents as well as Codex's computer-use feature across different observation and action modalities. All 11 evaluated systems exhibit at least one TOCTOU violation, showing that the vulnerability is not limited to a particular agent design. To reduce this exposure, we design a lightweight pre
    
[^338]: AdapTools：针对智能体大语言模型的自适应基于工具的间接提示注入攻击

    AdapTools: Adaptive Tool-based Indirect Prompt Injection Attacks on Agentic LLMs

    [https://arxiv.org/abs/2602.20720](https://arxiv.org/abs/2602.20720)

    本文提出AdapTools框架，通过自适应选择更隐蔽的攻击工具并生成自适应攻击提示，对智能体大语言模型实施间接提示注入攻击，从而构建更严格的安全评估环境。

    

    随着开源大语言模型（LLM）日益强大，它们正迅速演变为能够自动化复杂日常任务的智能体大语言模型。然而，这一范式转变带来了严重的安全风险，因为智能体必须与外部实时数据源集成，这为间接提示注入（IPI）攻击创造了直接途径。现有攻击方法受限于对静态模式的依赖以及在简单语言模型上的评估，未能应对现代智能体大语言模型快速演变的特性。我们提出了AdapTools，一种新颖的自适应IPI攻击框架，该框架选择更隐蔽的攻击工具并生成自适应攻击提示，以构建严格的安全评估环境。我们的方法包含两个关键组件：（1）自适应攻击策略构建，用于开发可迁移的对抗策略以优化提示；（2）攻击增强，用于识别……（原文截断）

    arXiv:2602.20720v2 Announce Type: replace-cross  Abstract: As open-source large language models (LLMs) become increasingly powerful, they are rapidly evolving into Agentic LLMs capable of automating complex daily tasks. However, this paradigm shift entails severe security risks, as the agents' necessary integration with external real-time data sources creates a direct pathway for indirect prompt injection (IPI) attacks. Existing attack methods are limited by their reliance on static patterns and evaluation on simple language models, failing to address the fast-evolving nature of modern Agentic LLMs. We introduce AdapTools, a novel adaptive IPI attack framework that selects stealthier attack tools and generates adaptive attack prompts to create a rigorous security evaluation environment. Our approach comprises two key components: (1) Adaptive Attack Strategy Construction, which develops transferable adversarial strategies for prompt optimization, and (2) Attack Enhancement, which identi
    
[^339]: INSURE：一种在推理时保护智能体免遭劫持攻击的防御框架

    INSURE: Inference-Time Defense Framework for Securing Agents against Hijacking

    [https://arxiv.org/abs/2602.20708](https://arxiv.org/abs/2602.20708)

    INSURE是一个推理阶段的防御框架，通过检测视觉-语言潜在空间中的“过度聚焦”激活特征来识别跨模态劫持攻击，并通过外科手术式的注意力引导在保持任务连续性的同时中和恶意指令。

    

    智能体日益容易受到劫持攻击的影响，攻击者将恶意指令嵌入跨模态输入（例如对抗性图像或检索到的网络内容）中，以此欺骗智能体的执行过程。现有的防御措施通常依赖于严格的过滤或拒绝机制，但这存在一个关键局限：过度拒绝，即过早终止原本有效的智能体工作流程。我们提出了INSURE，这是一个“探测-缓解”框架，能够在保持任务连续性的同时中和跨模态攻击。我们的关键洞察在于，多模态IPI（间接提示注入）攻击会在视觉-语言潜在空间中留下独特的“过度聚焦”特征。我们引入了一个潜在空间轨迹探测器，基于高强度激活分数来检测跨模态攻击。随后，一个缓解矫正器执行外科手术式的注意力引导，选择性地操控对抗性的视觉-文本依赖关系，同时放大与任务相关的元素，以恢复……

    arXiv:2602.20708v2 Announce Type: replace  Abstract: Agents are increasingly susceptible to hijack attacks, where malicious instructions embedded in cross-modal inputs (e.g., adversarial images or retrieved web content) are used to deceive the agent's execution. Existing defenses typically rely on strict filtering or refusal mechanisms, which suffer from a critical limitation: over-refusal, prematurely terminating valid agentic workflows. We propose INSURE, a probing-to-mitigation framework that neutralizes cross-modal attacks while preserving task continuity. Our key insight is that multimodal IPI attacks leave distinct over-focusing signatures in the vision-language latent space. We introduce a Latent Space Trace Prober to detect inter-modal attacks based on high-intensity activation scores. Subsequently, a Mitigating Rectifier performs surgical attention steering that selectively manipulates adversarial visual-textual dependencies while amplifying task-relevant elements to restore t
    
[^340]: 置信流形：大语言模型表示中正确性的几何结构

    The Confidence Manifold: The Geometry of Correctness in LLM Representations

    [https://arxiv.org/abs/2602.08159](https://arxiv.org/abs/2602.08159)

    本文发现大语言模型内部表示中“正确性”信号具有极简的几何结构——仅需2-8维子空间中的两个类别质心即可实现真伪检测，25个样本就能恢复90%的检测性能，且通过激活引导可因果地将幻觉率改变多达10个百分点。

    

    当一个语言模型断言“澳大利亚的首都是悉尼”时，它知道这是错的吗？模型会像陈述事实一样流利地陈述错误观念，因此输出的不确定性无法回答这个问题。已知与真值相关的信号存在于残差流中，但其几何结构尚未被刻画：有多少个维度承载该信号、检测器可以有多简单，以及该信号是否可迁移。我们在11个模型（124M-14B）的teacher-forced答案上刻画了这种几何结构，并通过激活引导、概念擦除和分布式对齐搜索对其进行因果性测试。我们发现该结构非常简单：位于2-8维子空间中的两个类别质心即可匹配训练好的线性探针，且在GPT-2上仅需25个标注样本就能恢复全数据AUC的90%。在六个模型上，激活引导可将幻觉率改变多达10个百分点，而概念擦除会使检测性能降至随机水平。分布式对齐搜索作为唯一能界定（原文在此处截断）。

    arXiv:2602.08159v3 Announce Type: replace-cross  Abstract: When a language model asserts that "the capital of Australia is Sydney," does it know this is wrong? Models assert misconceptions as fluently as facts, so output uncertainty cannot answer the question. Truth-related signals are known to exist in the residual stream, but their geometry remains uncharacterized: how many dimensions carry the signal, how simple a detector can be, and whether it transfers. We characterize this geometry on teacher-forced answers in 11 models (124M-14B) and test it causally with activation steering, concept erasure, and distributed alignment search. We find the structure to be simple. Two class centroids in a 2-8 dimensional subspace match a trained linear probe, and on GPT-2, 25 labeled examples recover 90% of full-data AUC. Steering shifts hallucination rates by up to 10 percentage points on six models, and erasure drops detection to chance. Distributed alignment search, the only method that bounds 
    
[^341]: 重新思考多条件扩散Transformer（DiTs）：通过位置对齐与关键词范围化消除冗余注意力

    Rethinking Multi-Condition DiTs: Eliminating Redundant Attention via Position-Alignment and Keyword-Scoping

    [https://arxiv.org/abs/2602.06850](https://arxiv.org/abs/2602.06850)

    提出位置对齐与关键词范围化注意力框架PKA，通过消除多条件控制中空间与语义冗余的跨模态交互，将扩散Transformer的计算开销从二次方降为线性，实现高效的多条件生成。

    

    现代文生图模型虽然擅长基于提示词的生成，但往往缺乏满足特定用户需求（如空间布局或主体外观）所需的细粒度控制。多条件控制可以解决这一问题，但将其集成到扩散Transformer（DiTs）中受到传统“拼接-注意力”（concatenate-and-attend）策略的瓶颈制约，随着条件数量的增加，该策略会带来二次方增长的计算与内存开销。我们的分析揭示，这种跨模态交互中有很大一部分在空间或语义上是冗余的。为此，我们提出了位置对齐与关键词范围化注意力（Position-aligned and Keyword-scoped Attention, PKA），一个旨在消除这些冗余的高效框架。具体而言，位置对齐注意力（PAA）通过强制局部化补丁对齐将空间控制线性化，而关键词范围化注意力（KSA）则通过语义感知掩码剪除不相关的主体驱动交互。

    arXiv:2602.06850v2 Announce Type: replace-cross  Abstract: While modern text-to-image models excel at prompt-based generation, they often lack the fine-grained control necessary for specific user requirements like spatial layouts or subject appearances. Multi-condition control addresses this, yet its integration into Diffusion Transformers (DiTs) is bottlenecked by the conventional ``concatenate-and-attend'' strategy, which suffers from quadratic computational and memory overhead as the number of conditions scales. Our analysis reveals that much of this cross-modal interaction is spatially or semantically redundant. To this end, we propose Position-aligned and Keyword-scoped Attention (PKA), a highly efficient framework designed to eliminate these redundancies. Specifically, Position-Aligned Attention (PAA) linearizes spatial control by enforcing localized patch alignment, while Keyword-Scoped Attention (KSA) prunes irrelevant subject-driven interactions via semantic-aware masking. To 
    
[^342]: RE-TRAC：面向深度搜索智能体的递归轨迹压缩

    RE-TRAC: REcursive TRAjectory Compression for Deep Search Agents

    [https://arxiv.org/abs/2602.02486](https://arxiv.org/abs/2602.02486)

    提出Re-TRAC框架，通过在每条轨迹后生成结构化状态表示并将其作为后续轨迹的条件，实现跨轨迹探索与全局知情规划，使用前沿LLM时在BrowseComp上超越ReAct 15-20%，并通过Re-TRAC感知的监督微调使较小模型达到最先进性能。

    

    基于大语言模型（LLM）的深度研究智能体大多构建于ReAct框架之上。这种线性设计使得智能体难以回访先前的状态、分支到其他搜索方向，或在长上下文中保持全局意识，常常导致陷入局部最优、冗余探索和低效搜索。我们提出Re-TRAC，一个智能体框架，通过在每条轨迹结束后生成一个结构化状态表示（总结证据、不确定性、失败和未来计划），并让后续轨迹以该状态表示为条件，从而实现跨轨迹探索。这使得智能体能够进行迭代反思和全局知情的规划，将研究重新定义为一个渐进式过程。实证结果表明，使用前沿大语言模型时，Re-TRAC在BrowseComp基准上持续超越ReAct 15-20%。对于较小的模型，我们引入了Re-TRAC感知的监督微调，在可比成本下实现了最先进的性能。

    arXiv:2602.02486v2 Announce Type: replace-cross  Abstract: LLM-based deep research agents are largely built on the ReAct framework. This linear design makes it difficult to revisit earlier states, branch into alternative search directions, or maintain global awareness under long contexts, often leading to local optima, redundant exploration, and inefficient search. We propose Re-TRAC, an agentic framework that performs cross-trajectory exploration by generating a structured state representation after each trajectory to summarize evidence, uncertainties, failures, and future plans, and conditioning subsequent trajectories on this state representation. This enables iterative reflection and globally informed planning, reframing research as a progressive process. Empirical results show that Re-TRAC consistently outperforms ReAct by 15-20% on BrowseComp with frontier LLMs. For smaller models, we introduce Re-TRAC-aware supervised fine-tuning, achieving state-of-the-art performance at compar
    
[^343]: 预训练领域在决定差分隐私医学图像分析的隐私-效用权衡时比训练目标更为重要

    The pretraining domain outweighs the training objective in setting the privacy-utility trade-off of differentially private medical image analysis

    [https://arxiv.org/abs/2601.19618](https://arxiv.org/abs/2601.19618)

    在差分隐私医学图像分析中，预训练数据领域（胸片还是自然图像）比预训练目标对隐私-效用权衡的影响更大，其中在胸片上进行监督预训练能取得最佳效果，在最严格隐私预算下AUC领先自然图像预训练15.3%。

    

    差分隐私限制了每张训练图像对医学成像模型的影响程度，但会降低其诊断准确性。预训练权重可以减少这种损失。然而，目前尚不清楚预训练目标还是预训练领域能更大程度地提高准确性。在本研究中，我们从五个不同的起点出发，使用来自五个数据集的591,884张胸片，在差分隐私条件下训练胸片分类器。结果表明，在25种数据集与隐私设置的组合中，有24种组合下，在胸片上进行监督预训练的表现排名第一。以受试者工作特征曲线下面积（AUC）衡量，与在自然图像上进行监督预训练相比，其领先优势在无隐私保护时为2.6%，在最严格的隐私预算下为15.3%。从该起点出发，改变预训练领域比改变预训练目标对该指标的改善效果高出2.2至3.7倍。在胸片上进行隐私保护的预训练会使该指标在隐私保护下降低约5%，但仍优于其他三个起点。

    arXiv:2601.19618v3 Announce Type: replace-cross  Abstract: Differential privacy limits how much each training image can influence a medical imaging model but lowers its diagnostic accuracy. Pretrained weights reduce this loss. It is unknown whether the pretraining objective or domain improves accuracy more. Here we train chest radiograph classifiers under differential privacy from five starting points on 591,884 radiographs from five datasets. We show that supervised pretraining on chest radiographs ranks first in 24 of 25 combinations of dataset and privacy setting. Measured by the area under the receiver operating characteristic curve, its lead over supervised pretraining on natural images is 2.6% without privacy and 15.3% at the strictest budget. From that starting point, changing the domain improves this area 2.2 to 3.7 times more than changing the objective. Private pretraining on chest radiographs lowers this area by about 5% under privacy but outperforms the three starting point
    
[^344]: CageDroneRF：一个用于无人机感知的大规模射频基准数据集与工具包

    CageDroneRF: A Large-Scale RF Benchmark and Toolkit for Drone Perception

    [https://arxiv.org/abs/2601.03302](https://arxiv.org/abs/2601.03302)

    提出了CageDroneRF（CDRF），一个基于真实采集与系统性合成变体构建的大规模射频无人机检测与识别基准数据集，具备精确控制信噪比、注入干扰源和频率偏移的增强流水线，并配套开源工具包。

    

    我们提出了CageDroneRF（CDRF），这是一个用于射频无人机检测与识别的大规模基准数据集，由真实世界采集数据与系统性生成的合成变体构建而成。CDRF通过将大量原始录音与一个有原则的增强流水线相结合，解决了现有射频数据集稀缺且多样性有限的问题，该流水线能够：（i）精确控制信噪比（SNR），（ii）注入干扰发射器，（iii）应用频率偏移并为检测任务重新计算标签一致的边界框。该数据集涵盖了广泛的当代无人机型号——其中许多在现有公共数据集中无法获得——以及多样化的采集条件，数据来源于在罗文大学校园和受控射频屏蔽笼设施中收集的数据。CDRF随附可互操作的开源工具发布，用于数据生成、预处理、增强和评估，这些工具也可在现有数据集上运行。

    arXiv:2601.03302v3 Announce Type: replace-cross  Abstract: We present CageDroneRF (CDRF), a large-scale benchmark for Radio-Frequency (RF) drone detection and identification built from real-world captures and systematically generated synthetic variants. CDRF addresses the scarcity and limited diversity of existing RF datasets by coupling extensive raw recordings with a principled augmentation pipeline that (i)~precisely controls Signal-to-Noise Ratio (SNR), (ii)~injects interfering emitters, and (iii)~applies frequency shifts with label-consistent bounding-box recomputation for detection. The dataset spans a wide range of contemporary drone models, many of which are unavailable in current public datasets, and diverse acquisition conditions, derived from data collected at the Rowan University campus and within a controlled RF-cage facility. CDRF is released with interoperable open-source tools for data generation, preprocessing, augmentation, and evaluation that also operate on existing
    
[^345]: 世界并非单声道：使大型音频-语言模型具备空间理解能力

    The World is Not Mono: Enabling Spatial Understanding in Large Audio-Language Models

    [https://arxiv.org/abs/2601.02954](https://arxiv.org/abs/2601.02954)

    该论文提出TWNM框架，通过物理真实的FOA声场仿真生成可控监督、学习槽正则化的空间表征并与语义特征融合，将音频场景分析形式化为感知、关系整合与认知推理三级任务，从而使大型音频-语言模型具备空间理解能力。

    

    大型音频-语言模型在识别音频片段中存在的内容方面取得了快速进展，然而空间音频-语言理解仍缺乏清晰的任务接口。一个模型必须识别声音事件、判断它们发生的位置、将语义与空间属性绑定到同一个听觉对象上、比较多个对象之间的关系，并验证场景层面的答案在物理上是否合理。我们将这种能力形式化为音频场景分析（ASA），这是一个涵盖原子感知、关系整合与认知推理的三级问题。我们提出了 The World is Not Mono（TWNM）框架，该框架利用基于物理原理的一阶Ambisonics（FOA）仿真实现可控监督，从多通道音频中学习槽正则化的空间表征，并将其与语义音频特征融合，随后通过渐进式课程训练语言模型，课程最终以软自适应策略优化（Soft Adaptive Policy Optimization）结束。

    arXiv:2601.02954v5 Announce Type: replace-cross  Abstract: Large audio-language models have made rapid progress in recognizing what is present in an audio clip, yet spatial audio-language understanding still lacks a clear task interface. A model must identify sound events, decide where they occur, bind semantic and spatial attributes to the same auditory object, compare relations among multiple objects, and verify whether a scene-level answer is physically plausible. We formalize this capability as audio scene analysis (ASA), a three-level problem spanning atomic perception, relational integration, and cognitive reasoning. We propose The World is Not Mono (TWNM), a framework that uses physically grounded First-Order Ambisonics (FOA) simulation for controllable supervision, learns slot-regularized spatial representations from multichannel audio, fuses them with semantic audio features, and trains a language model through a progressive curriculum ending in Soft Adaptive Policy Optimizati
    
[^346]: 视觉语言模型在物理动力学与意图推理方面落后于人类表现

    Vision-language models lag human performance on physical dynamics and intent reasoning

    [https://arxiv.org/abs/2601.01547](https://arxiv.org/abs/2601.01547)

    该论文提出“目的性空间智能”（TSI）概念，并基于11,328个真实世界视频构建了EscherVerse大规模基准与指令微调数据集，揭示当前最先进的视觉语言模型在整合物理动力学与人类意图进行空间推理方面仍显著落后于人类。

    

    空间智能是具身认知的核心，然而当代AI系统仍然难以在开放世界的人类环境中对物理交互进行推理。尽管在受控基准测试中表现强劲，视觉语言模型往往无法联合建模物理动力学、参考系以及驱动空间变化的潜在人类意图。我们提出了目的性空间智能，它捕捉了空间推理的一个重要方面：整合物理动力学与行动目标来推理行动及其空间后果。为了评估TSI，我们提出了EscherVerse，一个基于11,328个真实世界视频构建的大规模开放世界资源，包括一个包含8,000个样本的基准测试集和一个包含35,963个样本的指令微调集。通过对27个最先进的视觉语言模型的评估，以及对来自11名标注者的首次人类响应的独立分析，我们发现了一种持续存在……

    arXiv:2601.01547v3 Announce Type: replace-cross  Abstract: Spatial intelligence is central to embodied cognition, yet contemporary AI systems still struggle to reason about physical interactions in open-world human environments. Despite strong performance on controlled benchmarks, vision-language models often fail to jointly model physical dynamics, reference frames, and the latent human intentions that drive spatial change. We introduce Teleo-Spatial Intelligence (TSI), which captures an important aspect of spatial reasoning: integrating physical dynamics and action goals to reason about actions and their spatial consequences. To evaluate TSI, we present EscherVerse, a large-scale open-world resource built from 11,328 real-world videos, including an 8,000-example benchmark and a 35,963-example instruction-tuning set. Across 27 state-of-the-art vision-language models and an independent analysis of first-pass human responses from 11 annotators, we identify a persistent teleo-spatial rea
    
[^347]: RW-Post：真实世界中可审计、基于证据的多模态事实核查

    RW-Post: Auditable Evidence-Grounded Multimodal Fact-Checking in the Wild

    [https://arxiv.org/abs/2512.22933](https://arxiv.org/abs/2512.22933)

    本文提出了真实世界多模态事实核查基准 RW-Post 及参考框架 AgentFact，实验表明精心整理的证据对各类大型视觉语言模型的核查效果提升远大于帖子图像本身，但判断证据是否充分仍是难题。

    

    多模态虚假信息日益借助视觉说服手段，即通过挪用或篡改的图像来强化误导性文本。我们提出了 RW-Post，一个面向真实世界多模态事实核查、帖子对齐的图文基准，具备可审计的标注：每个实例将原始社交媒体帖子与推理轨迹及证据条目相关联，这些内容通过 LLM 辅助的流水线从人工撰写的事实核查文章中提取。RW-Post 支持闭卷、有界证据和开放网络三种评估设置，以评估模型在图像、证据和工具访问权限不同的条件下的表现。我们的参考框架 AgentFact 在三个事实核查基准上取得了比现有基于搜索的系统更高的 F1 分数。针对开源权重和专有大型视觉语言模型（LVLM）的实验表明，尽管性能差距显著，所有模型从精心整理的证据中获得的收益都远大于仅凭帖子图像，而判断证据何时不足仍然十分困难。代码和数据集将公开发布。

    arXiv:2512.22933v5 Announce Type: replace  Abstract: Multimodal misinformation increasingly leverages visual persuasion, where repurposed or manipulated images strengthen misleading text. We present RW-Post, a post-aligned text-image benchmark for real-world multimodal fact-checking with auditable annotations: each instance links the original social-media post with reasoning traces and evidence items extracted from human fact-check articles via an LLM-assisted pipeline. RW-Post supports closed-book, evidence-bounded, and open-web evaluation to assess models with different access to image, evidence and tools. Our reference framework, AgentFact, achieves higher F1 than existing search-based systems on three fact-checking benchmarks. Experiments with open-weight and proprietary LVLMs show that, despite large performance gaps, all benefit far more from curated evidence than from the post image alone, while judging when evidence is insufficient remains difficult. Code and dataset are releas
    
[^348]: TAP-CT：计算机断层扫描基础模型的三维任务无关预训练

    TAP-CT: 3D Task-Agnostic Pretraining of Computed Tomography Foundation Models

    [https://arxiv.org/abs/2512.00872](https://arxiv.org/abs/2512.00872)

    提出TAP-CT方法，通过将ViT和DINOv2适配到3D CT体数据并进行任务无关的自监督预训练，构建了无需大量微调即可使用的CT基础模型。

    

    医学领域现有的基础模型（FMs）通常需要大量的微调，或者依赖于训练时资源消耗巨大的解码器，而许多现有的编码器在预训练时采用的训练目标偏向于特定任务。这表明需要一种强大的、任务无关的基础模型，在特征提取之外只需极少量的微调。在本工作中，我们提出了一套CT基础模型的任务无关预训练方法（TAP-CT）：这是一种简单而有效的将视觉Transformer（ViTs）和DINOv2适配到体数据的方案，能够直接在3D CT体数据上进行可扩展的自监督预训练。我们的方法对图像块嵌入、位置编码和体数据增强进行了针对性的修改，使架构具备深度感知能力，同时保持了底层架构的简洁性。我们展示了在大型内部CT数据集（10.5万个体数据）上进行大规模3D预训练

    arXiv:2512.00872v2 Announce Type: replace-cross  Abstract: Existing foundation models (FMs) in the medical domain often require extensive fine-tuning or rely on training resource-intensive decoders, while many existing encoders are pretrained with objectives biased toward specific tasks. This illustrates a need for a strong, task-agnostic foundation model that requires minimal fine-tuning beyond feature extraction. In this work, we introduce a suite of task-agnostic pretraining of CT foundation models (TAP-CT): a simple yet effective adaptation of Vision Transformers (ViTs) and DINOv2 for volumetric data, enabling scalable self-supervised pretraining directly on 3D CT volumes. Our approach incorporates targeted modifications to patch embeddings, positional encodings, and volumetric augmentations, making the architecture depth-aware while preserving the simplicity of the underlying architectures. We show that large-scale 3D pretraining on an extensive in-house CT dataset (105K volumes) 
    
[^349]: StableTrack：稳定低频检测下的多目标跟踪

    StableTrack: Stabilizing Multi-Object Tracking on Low-Frequency Detections

    [https://arxiv.org/abs/2511.20418](https://arxiv.org/abs/2511.20418)

    提出StableTrack方法，通过两阶段匹配策略、基于边界框的新距离度量以及将视觉跟踪集成到卡尔曼滤波器中，实现了在低频检测条件下稳定且高质量的多目标跟踪。

    

    多目标跟踪（MOT）是计算机视觉中最具挑战性的任务之一，其关键在于正确检测目标并在帧间对这些检测进行关联。当前的方法主要专注于在视频流的每一帧中跟踪目标，这使得在计算资源受限的条件下运行模型几乎不可能。为了解决这一问题，我们提出了StableTrack，一种能够在低频检测条件下稳定跟踪质量的新方法。我们的方法引入了一种新的两阶段匹配策略，以改善低频检测之间的跨帧关联。我们提出了一种新颖的基于边界框的距离度量来取代传统的马氏距离，使我们能够利用Re-ID模型有效地匹配目标。此外，我们将视觉跟踪集成到卡尔曼滤波器和整体跟踪流程中。我们的方法在（性能上）优于当前最先进的跟踪器（摘要原文在此处截断）。

    arXiv:2511.20418v2 Announce Type: replace-cross  Abstract: Multi-object tracking (MOT) is one of the most challenging tasks in computer vision, where it is important to correctly detect objects and associate these detections across frames. Current approaches mainly focus on tracking objects in each frame of a video stream, making it almost impossible to run the model under conditions of limited computing resources. To address this issue, we propose StableTrack, a novel approach that stabilizes the quality of tracking on low-frequency detections. Our method introduces a new two-stage matching strategy to improve the cross-frame association between low-frequency detections. We propose a novel Bbox-Based Distance instead of the conventional Mahalanobis distance, which allows us to effectively match objects using the Re-ID model. Furthermore, we integrate visual tracking into the Kalman Filter and the overall tracking pipeline. Our method outperforms current state-of-the-art trackers in th
    
[^350]: 数据库中的充分解释及其与数据库修复的联系

    Sufficient Explanations in Databases and their Connections to Database Repairs

    [https://arxiv.org/abs/2511.15623](https://arxiv.org/abs/2511.15623)

    该论文提出了数据库查询回答中充分解释与充分度归因分数的概念，揭示其与数据库修复及基于因果性的必要解释之间的联系，并展示了如何利用答案集程序来指定充分解释和计算充分度。

    

    我们研究了充分解释的概念，以及作为与查询回答相关的数据库元组归因分数的充分度。我们还研究并利用了与用于处理不一致数据库的数据库修复之间的联系，以及与基于因果性的必要解释之间的联系，并由此获得了新的计算结果。我们展示了如何使用答案集程序来指定充分解释并计算充分度。

    arXiv:2511.15623v3 Announce Type: replace-cross  Abstract: We investigate the notion of sufficient explanation, and a sufficiency-degree as attribution score for database tuples in relation to query answering. We also investigate and exploit connections with database repairs as used for dealing with inconsistent databases; and with causality-based necessary explanations, obtaining new computational results. We show how to use answer-set programs to specify sufficient explanations and compute sufficiency-degrees.
    
[^351]: 大海捞针：真实-合成混合数据中的长尾数据价值评估

    Finding Needles in the Haystack: Long-Tail Data Valuation in Real-Synthetic Mixtures

    [https://arxiv.org/abs/2511.13640](https://arxiv.org/abs/2511.13640)

    该论文针对真实-合成混合数据下大语言模型难以学习长尾稀有概念的问题，提出长尾数据价值评估方法，并揭示了随训练数据增加的三阶段缩放行为。

    

    大型语言模型在常见且被充分表征的概念上已经取得了优异的表现，但它们在真实世界数据中出现频率较低的概念上仍然表现不佳。这一问题反映了现实世界中普遍存在的长尾分布现象，常见于金融欺诈检测、电子商务推荐、科学发现和罕见病诊断等领域，其中稀有概念往往非常重要但难以学习。当LLM的训练语料库混合真实数据和合成数据时，这一问题变得更加复杂，因为生成式模型倾向于重现高概率模式而忽略稀有模式，从而削弱了尾部概念可获得的学习信号。这些效应对理解在真实-合成混合的长尾分布上训练的LLM的行为提出了根本性挑战。在本文中，我们首先发现了随着训练数据增加而出现的三阶段缩放行为：模型

    arXiv:2511.13640v2 Announce Type: replace-cross  Abstract: Large language models (LLMs) have achieved strong performance on common and well-represented concepts, but they still struggle with rare concepts that appear infrequently in real-world data. This issue reflects a common long-tail distribution in the real world, arising in financial fraud detection, e-commerce recommendation, scientific discovery, and rare disease diagnosis, where rare concepts are often important but difficult to learn. This issue becomes more complex when LLM training corpora mix real and synthetic data, because generative models tend to reproduce high-probability patterns and overlook rare patterns, thereby weakening the learning signals available for tail concepts. These effects pose fundamental challenges for understanding the behavior of LLMs trained on long-tail distributions with real-synthetic mixtures. In this paper, we first identify a three-phase scaling behavior as training data increases: the model
    
[^352]: Private-RAG：在保持数据差分隐私的同时用大语言模型回答多个查询

    Private-RAG: Answering Multiple Queries with LLMs while Keeping Your Data Differentially Private

    [https://arxiv.org/abs/2511.07637](https://arxiv.org/abs/2511.07637)

    该论文提出了两种面向多查询场景的差分隐私RAG算法——MURAG与MURAG-ADA，使累积隐私损失仅取决于文档被检索的频率而非查询总数，并通过私有发布查询特定阈值实现更精确的相关文档选择，从而在保护隐私的同时更好地满足真实使用需求。

    

    检索增强生成（RAG）通过在推理时从外部语料库检索文档来增强大语言模型（LLM）的能力。然而，当语料库包含敏感信息时，未受保护的RAG系统存在泄露隐私信息的风险。先前的工作已经为RAG引入了差分隐私（DP）保证，但仅限于单查询设置，无法满足现实使用场景的需求。在本文中，我们研究了更贴近实际的多查询设置，并提出了两种DP-RAG算法。第一种算法MURAG利用个体隐私过滤器，使累积的隐私损失仅取决于每个文档被检索的频率，而非查询的总数。第二种算法MURAG-ADA通过私有化发布查询特定的阈值进一步提升效用，从而实现对相关文档更精确的选取。我们在多个大语言模型和数据集上的实验表明，所提出的方法……

    arXiv:2511.07637v2 Announce Type: replace-cross  Abstract: Retrieval-augmented generation (RAG) enhances large language models (LLMs) by retrieving documents from an external corpus at inference time. When this corpus contains sensitive information, however, unprotected RAG systems are at risk of leaking private information. Prior work has introduced differential privacy (DP) guarantees for RAG, but only in single-query settings, which fall short of realistic usage. In this paper, we study the more practical multi-query setting and propose two DP-RAG algorithms. The first, MURAG, leverages an individual privacy filter so that the accumulated privacy loss only depends on how frequently each document is retrieved rather than the total number of queries. The second, MURAG-ADA, further improves utility by privately releasing query-specific thresholds, enabling more precise selection of relevant documents. Our experiments across multiple LLMs and datasets demonstrate that the proposed metho
    
[^353]: SpiderNets：利用视觉模型从厌恶图像预测人类恐惧

    SpiderNets: Using Vision Models to Predict Human Fear From Aversive Images

    [https://arxiv.org/abs/2509.04889](https://arxiv.org/abs/2509.04889)

    本研究证明通过迁移学习适配的预训练视觉模型（如完全微调的DINOv2）能够在新个体和新图像上准确预测蜘蛛相关图像引发的恐惧反应（MAE低于10分），为规模化计算机暴露疗法提供了可靠的自动化恐惧预测方案。

    

    恐惧症是常见的焦虑障碍，常常影响日常生活。暴露疗法是让患者面对引发恐惧的视觉刺激，是目前最有效的治疗方法。为了扩大基于计算机的暴露疗法的应用规模并使其惠及更多人群，可能需要能够自动预测个体对视觉内容的恐惧反应，从而实现快速的刺激选择和治疗强度的调整。然而，目前尚不清楚此类预测是否可靠，也不知道它们在不同个体和不同刺激之间的泛化能力如何。本研究表明，通过迁移学习进行适配的预训练视觉模型，能够准确预测蜘蛛相关图像在群体层面引发的感知恐惧，即使在面对新的个体和新的图像时依然有效。表现最强的模型配置（DINOv2，完全微调）在0-100的恐惧量表上的平均绝对误差（MAE）低于10个单位。我们还…

    arXiv:2509.04889v3 Announce Type: replace-cross  Abstract: Phobias are common anxiety disorders that often impair daily life. Exposure therapy, which involves confronting patients with fear-provoking visual stimuli, is the most effective treatment. To scale up computer-based exposure therapy and make it accessible to a larger number of people, it may become a requirement to automatically predict the fear response to visual content. This allows for rapid stimulus selection and adjustment of treatment intensity. However, it is not known whether we can rely on such predictions, nor how well they generalize across individuals and stimuli. Here we show that pretrained vision models, adapted via transfer learning, are able to accurately predict group-level perceived fear for spider-related images, even when evaluated on new people and new images. The strongest model configurations (DINOv2, fully fine-tuned) reached a mean absolute error (MAE) below 10 units on the 0-100 fear scale. We also s
    
[^354]: 当重放法错误排序漏洞修补规则时：对攻击者响应的博弈论分析

    When Replay Misranks Vulnerability Patching Rules: A Game-Theoretic Analysis of Attacker Response

    [https://arxiv.org/abs/2508.00478](https://arxiv.org/abs/2508.00478)

    本文通过合成领导者-跟随者博弈的博弈论分析揭示：传统固定响应重放评估因忽略攻击者对修补预算重新分配的战略响应，可能在中等开发成本下错误排序漏洞修补规则，而让攻击者针对每个候选规则做出响应的策略特定评估可以纠正这一问题。

    

    固定响应重放法根据现状下记录的漏洞利用情况来评分漏洞修补规则，并将攻击者行为视为固定不变。然而，重新分配有限的修补预算会改变漏洞暴露时长的分布，进而改变哪些漏洞利用值得攻击者开发。我们在一个合成的领导者-跟随者博弈中研究了这种响应何时会逆转重放法的排序：防御者承诺采用一个有预算约束的修补规则，攻击者观察该规则并以一定成本开发漏洞利用，而被观测到的利用行为会触发延迟的目录收录。策略特定评估方法则允许攻击者对每个候选规则分别做出响应。在完全采用的情况下，重放法与策略特定评估分别对应于所相信的采用份额为零和为一。在新鲜实例上的预指定测试表明，哪种规则损失更低取决于漏洞利用的开发成本和发布评分的质量。在中等成本下，重放法倾向于优先修复已被目录收录的漏洞（证据导向），而该摘要在此处被截断。

    arXiv:2508.00478v2 Announce Type: replace-cross  Abstract: Fixed-response replay scores vulnerability patching rules against exploitation recorded under the status quo, holding attacker behavior fixed. Yet reallocating a limited patching budget changes how long vulnerabilities stay exposed, and hence which exploits are worth developing. We study when this response reverses replay's ranking in a synthetic leader-follower game: defenders commit to a budgeted rule, an attacker observes it and develops exploits at a cost, and observed exploitation triggers delayed catalog listing. Policy-specific evaluation instead lets the attacker respond to each candidate rule. Under full adoption, replay and policy-specific evaluation correspond to believed adoption shares of zero and one. Prespecified tests on fresh instances show that the lower-loss rule depends on development cost and publication-score quality. At an intermediate cost, replay favors repairing listed vulnerabilities first (evidence-f
    
[^355]: ARAG：面向个性化推荐的智能体检索增强生成

    ARAG: Agentic Retrieval Augmented Generation for Personalized Recommendation

    [https://arxiv.org/abs/2506.21931](https://arxiv.org/abs/2506.21931)

    ARAG提出一个由用户理解、自然语言推理验证、上下文摘要和物品排序四个LLM智能体协作的智能体检索增强生成框架，能动态捕捉用户偏好，在Amazon数据集上NDCG@5最高提升29.2%。

    

    检索增强生成（RAG）可以通过向大语言模型（LLM）提示词中添加外部上下文来改进推荐效果，但现有方法依赖静态检索启发式规则，难以捕捉细微且不断演变的用户偏好。我们提出了ARAG，一个面向个性化推荐的智能体检索增强生成框架。在RAG流程中，四个LLM智能体协同工作：用户理解智能体总结长期偏好与会话偏好；自然语言推理（NLI）智能体验证检索到的物品文档是否符合推断出的用户意图；上下文摘要智能体压缩已被接受的证据；物品排序智能体根据上下文匹配度对候选物品进行排序。在三个Amazon数据集上使用GPT-3.5和Llama-3.1-8B进行的实验表明，ARAG显著优于基础RAG和基于时效性的基线方法，NDCG@5最高提升29.2%，Hit@5最高提升21.8%；消融实验量化了各智能体的贡献。我们将ARAG的设计部署在了（原文摘要在此处被截断）

    arXiv:2506.21931v3 Announce Type: replace-cross  Abstract: Retrieval-Augmented Generation (RAG) can improve recommendation by adding external context to large language model (LLM) prompts, but existing approaches rely on static retrieval heuristics that miss nuanced, evolving user preferences. We introduce ARAG, an Agentic Retrieval-Augmented Generation framework for personalized recommendation. Within the RAG pipeline, four LLM agents collaborate: a User Understanding Agent summarizes long-term and session preferences, a Natural Language Inference (NLI) Agent checks retrieved item documents against the inferred intent, a Context Summary Agent condenses the accepted evidence, and an Item Ranker Agent ranks candidates by contextual fit. On three Amazon datasets with GPT-3.5 and Llama-3.1-8B, ARAG significantly outperforms vanilla RAG and recency-based baselines by up to 29.2\% in NDCG@5 and 21.8\% in Hit@5; an ablation quantifies the agents' contributions. We deployed ARAG's design in t
    
[^356]: 等变程函神经网络：齐性空间上的无网格、可扩展走时预测

    Equivariant Eikonal Neural Networks: Grid-Free, Scalable Travel-Time Prediction on Homogeneous Spaces

    [https://arxiv.org/abs/2505.16035](https://arxiv.org/abs/2505.16035)

    该论文提出等变神经程函求解器，将等变神经场与神经程函求解器结合，通过以李群点云为潜变量的共享骨干网络，实现高效、稳健且可操控的无网格走时预测。

    

    我们提出了等变神经程函求解器，这是一个将等变神经场与神经程函求解器相结合的新颖框架。我们的方法采用单一神经场，其中统一的共享骨干网络以信号特定的潜变量——表示为李群中的点云——为条件，来建模多样的程函方程解。等变神经场的引入确保了从这些潜表示到解场的等变映射，带来三大关键优势：通过权重共享提升表示效率、稳健的几何基础，以及解的可操控性。这种可操控性使得施加于潜点云上的变换能够在最终的程函解中引发可预测且具有几何意义的修改。通过将这些可操控表示与物理信息神经网络相结合，我们的框架能够在准确建模程函走时解的同时……

    arXiv:2505.16035v4 Announce Type: replace-cross  Abstract: We introduce Equivariant Neural Eikonal Solvers, a novel framework that integrates Equivariant Neural Fields (ENFs) with Neural Eikonal Solvers. Our approach employs a single neural field where a unified shared backbone is conditioned on signal-specific latent variables - represented as point clouds in a Lie group - to model diverse Eikonal solutions. The ENF integration ensures equivariant mapping from these latent representations to the solution field, delivering three key benefits: enhanced representation efficiency through weight-sharing, robust geometric grounding, and solution steerability. This steerability allows transformations applied to the latent point cloud to induce predictable, geometrically meaningful modifications in the resulting Eikonal solution. By coupling these steerable representations with Physics-Informed Neural Networks (PINNs), our framework accurately models Eikonal travel-time solutions while genera
    
[^357]: Pogobot：一个连接群体机器人学与可编程活性物质的开源机器人

    Pogobot: An Open-Source Robot Bridging Swarm Robotics and Programmable Active Matter

    [https://arxiv.org/abs/2504.08686](https://arxiv.org/abs/2504.08686)

    Pogobot是一个单价约250欧元、集成振动/轮式移动、快速红外定向通信和多种传感器的开源微型机器人平台，专为群体机器人学与可编程活性物质交叉研究而设计，目前已有250台在多所大学日常使用。

    

    本文介绍了Pogobot，一个专为群体机器人学与活性物质交叉领域研究设计的开源平台。Pogobot具备基于振动或轮式的移动能力、快速红外通信功能，以及一组传感器，所有这些都集成在一个紧凑、独立自足的封装中（每台约250欧元）。该平台的模块化设计、全面的API和可扩展架构便于在群体智能和活性物质两个领域开展实验。Pogobot为现有平台提供了一种易于获取的替代方案，同时提供了先进功能，包括单元之间的定向通信和快速移动，且整体形态紧凑。目前已有250个Pogobot在多所大学中日常使用，用于研究自组织系统、可编程活性物质、离散反应-扩散-对流系统以及社会学习与进化的计算模型。

    arXiv:2504.08686v3 Announce Type: replace-cross  Abstract: This paper describes the Pogobot, an open-source platform specifically designed for research at the interface of swarm robotics and active matter. Pogobot features vibration-based or wheel-based locomotion, fast infrared communication, and an array of sensors in a compact, self-contained package (approx. 250 euros/unit). The platform's modular design, comprehensive API, and extensible architecture facilitate experiments in both swarm intelligence and active matter. Pogobots offer an accessible alternative to existing platforms while providing advanced capabilities including directional communication between units and fast locomotion, all with a compact form factor. 250 Pogobots are already being used on a daily basis in several Universities to study self-organizing systems, programmable active matter, discrete reaction-diffusion-advection systems and computational models of social learning and evolution. This paper details the 
    
[^358]: CORTEX：面向AI驱动的安全运营中心的角色与情境感知解释

    CORTEX: Role and Context Aware Explanations for AI-Driven Security Operations Centers

    [https://arxiv.org/abs/2503.02065](https://arxiv.org/abs/2503.02065)

    通过对248名受访者的全球调查和对四大洲SOC分析师的24次访谈，该研究发现分析师更需要与角色匹配、贴合实际情境的解释，并据此提出了CORTEX框架，为安全运营中心提供层级自适应、情境感知且认知负担轻的AI解释。

    

    可解释人工智能（XAI）在增强AI辅助威胁检测的透明度方面具有巨大潜力，但其在安全运营中心（SOC）等高风险环境中的实用性仍缺乏深入研究。在这些快节奏的工作场景中，分析师必须在有限的认知带宽和较高的决策压力下快速评估安全警报。为了更好地理解解释如何支持真实的SOC工作流程，我们开展了一项为期三个月的混合方法研究，包括（1）一项全球调查（样本量N=248）和（2）对来自四大洲的Tier-1至Tier-3级分析师进行的24次半结构化访谈。研究结果表明，分析师优先关注基于具体情境、与自身角色相匹配的解释，他们更看重解释的运营相关性和调查清晰度，而非详细的模型内部机制或置信度分数。基于这些见解，我们提出了CORTEX——一个提供层级自适应、情境感知且认知负担轻的解释框架。

    arXiv:2503.02065v3 Announce Type: replace-cross  Abstract: Explainable AI (XAI) holds significant promise for enhancing transparency in AI-assisted threat detection, yet its utility in high-stakes environments like Security Operations Centers (SOCs) remains underexplored. In these fast-paced settings, analysts must rapidly assess alerts with limited cognitive bandwidth and high decision pressure. To better understand how explanations can support real-world SOC workflows, we conducted a three-month mixed-methods study including (1) a global survey (N=248) and (2) 24 semi-structured interviews with Tier-1 to Tier-3 analysts across four continents. Our findings reveal that analysts prioritize contextually grounded, role-aligned explanations, favoring operational relevance and investigative clarity over detailed model internals or confidence scores. Based on these insights, we present CORTEX- framework for tier-adaptive, context-aware, and cognitively lightweight explanations. Our work ref
    
[^359]: 深度ReLU神经网络中的几何引导隐式正则化

    Geometry-induced Implicit Regularization in Deep ReLU Neural Networks

    [https://arxiv.org/abs/2402.08269](https://arxiv.org/abs/2402.08269)

    通过研究参数变化时输出集合的几何特征，我们发现在深度ReLU神经网络的优化过程中存在几何引导的隐式正则化现象。

    

    众所周知，具有比训练样本更多参数的神经网络不会过拟合。隐式正则化现象在优化过程中出现，对“好”的网络有利。因此，如果我们不考虑所有可能的网络，而只考虑“好”的网络，参数数量就不是一个足够衡量复杂性的指标。为了更好地理解在优化过程中哪些网络受到青睐，我们研究了参数变化时输出集合的几何特征。当输入固定时，我们证明了这个集合的维度会发生变化，并且局部维度，即批次功能维度，几乎总是由隐藏层中的激活模式决定。我们证明了批次功能维度对网络参数化的对称性（神经元排列和正向缩放）是不变的。实证上，我们证实了在优化过程中批次功能维度会下降。因此，优化过程具有隐式正则化的效果。

    It is well known that neural networks with many more parameters than training examples do not overfit. Implicit regularization phenomena, which are still not well understood, occur during optimization and 'good' networks are favored. Thus the number of parameters is not an adequate measure of complexity if we do not consider all possible networks but only the 'good' ones. To better understand which networks are favored during optimization, we study the geometry of the output set as parameters vary. When the inputs are fixed, we prove that the dimension of this set changes and that the local dimension, called batch functional dimension, is almost surely determined by the activation patterns in the hidden layers. We prove that the batch functional dimension is invariant to the symmetries of the network parameterization: neuron permutations and positive rescalings. Empirically, we establish that the batch functional dimension decreases during optimization. As a consequence, optimization l
    

