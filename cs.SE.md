# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Remote MCP Endpoints After the Stateless Revision: Compatibility and Protocol-Era Transitions](https://arxiv.org/abs/2611.41880) | 该研究在无状态修订前后对 1,000 个官方注册的远程 MCP 端点进行两次探测，发现多数时代可观测端点仍仅暴露传统协议证据（10 月约 79.7%、11 月约 72.9%），且仅 27 个端点观测到向双时代兼容的转换，而这种转换高度集中于少数域。 |
| [^2] | [Security Fix Dynamics: the Case of the Linux Kernel](https://arxiv.org/abs/2611.41856) | 本文通过对 Linux 内核完整历史的大规模实证分析，首次量化了漏洞发现与修复的动态规律——2018 至 2025 年间该过程高度稳定（修复规模小、后续修复数按提交规模的约 0.7 次幂增长并随时间对数累积、各年龄代码的修复率近乎恒定），而随着 2026 年 AI 工具的广泛应用，超过六个月历史代码的修复率在九个月内上升了约三倍，表明 AI 正在显著加速漏洞的发现过程。 |
| [^3] | [RelicBOM:Recovering SBOM Components from ELF Binaries Under Incomplete Reference Coverage](https://arxiv.org/abs/2611.41599) | RelicBOM利用语言模型从二进制字符串证据中提出候选组件，并通过确定性验证步骤仅接受二进制自身结构支持的结果，首次实现了无需任何参考目录即可从ELF二进制文件中恢复SBOM组件记录，解决了供应商专有固件组件无法被传统基于参考匹配的工具识别的问题。 |
| [^4] | ["My Code Runs Fine, I Don't": Understanding How Software Professionals Work Through Chronic Pain](https://arxiv.org/abs/2611.41594) | 本研究通过对34位患有慢性疼痛的软件专业人士进行访谈，揭示了他们在工作中管理慢性疼痛所付出的持续且往往不可见的努力，并指出长时间静态姿势、不合适的工作环境和高强度工作负荷等因素会加剧疼痛，影响其任务完成、技术质量感知和团队协作。 |
| [^5] | [Beyond Static GUI Agent: Evolving LLM-based GUI Testing via Dynamic Memory](https://arxiv.org/abs/2611.41444) | 提出了MemoDroid三层动态记忆机制（情景记忆、反思记忆和策略记忆），使基于LLM的GUI测试能够通过经验积累与跨应用复用不断演化，实现更深入的探索并有效触发易出错的软件功能。 |
| [^6] | [A Large Language Model-Based Framework for Automated Game Quest Testing](https://arxiv.org/abs/2611.41413) | 本文提出LLMEGQT框架，利用大语言模型将游戏任务描述解析为子目标并转化为可执行动作，结合蒙特卡洛采样构建状态-动作库与状态转移图，再通过路径规划算法生成执行路径，实现了无需耗时训练、可泛化的复杂游戏任务自动化测试。 |
| [^7] | [From Suspicious Signals to Crashes: Guiding Bug-Driven GUI Testing via Code-Inspired Tracing](https://arxiv.org/abs/2611.41393) | TraceDroid创新性地利用从真实崩溃报告中提炼的代码级可疑信号，结合活动转换图构建与大语言模型驱动的路径补全，引导GUI测试精准到达触发崩溃的交互场景，从而显著提升移动应用崩溃缺陷的检测效率。 |
| [^8] | [PhoneBench: Phone Agents Ace Existing Benchmarks but Fail Everyday Tasks](https://arxiv.org/abs/2611.41383) | 论文提出PhoneBench基准测试，揭示手机智能体尽管在现有基准上得分高达98%，却只能解决10.5%的日常多应用任务，暴露了基准测试性能与真实日常使用之间的巨大差距。 |
| [^9] | [NavA11y: A Dynamic Analysis Approach for WCAG 2.4 Focus-Behavior Evaluation](https://arxiv.org/abs/2611.41283) | 该论文提出NavA11y，一种通过驱动真实浏览器并模拟键盘导航的动态分析方法，能够检测静态分析无法发现的WCAG 2.4全部五项焦点行为无障碍违规问题。 |
| [^10] | [JailFlowEval: A Workflow-Safety Benchmark for LLM-Driven Enterprise Service Workflows](https://arxiv.org/abs/2611.41281) | JailFlowEval 是首个面向大语言模型驱动企业服务工作流的安全性评测基准，它将 2,827 个种子有害意图重构为“计划—执行—审查—改进”四个工作流阶段中具有阶段感知的越狱子任务，并借助两阶段流水线与 700 项困难子集，揭示不安全意图在工作流各阶段间的传播风险。 |
| [^11] | [SWE-GPU-Bench: Can Language Models Solve Real-World GPU Software Engineering Tasks?](https://arxiv.org/abs/2611.41278) | 该论文提出了SWE-GPU-Bench——首个基于CUTLASS、Triton、TensorFlow等30个真实GPU代码仓库中417个实际任务构建的基准，用于评估语言模型解决涉及CUDA内核、C++、Python绑定和测试的真实GPU软件工程任务的能力。 |
| [^12] | [SICP Industry Summit 2026-07: AI and Secure Software Development Summit](https://arxiv.org/abs/2611.41239) | 帕德博恩大学参照S3C2峰会模式，组织了一场汇聚12家企业从业者的AI与安全软件开发峰会，通过六场小组讨论促进行业实践经验分享并推动建立新的合作关系。 |
| [^13] | [Tailoring EU AI Act Requirements from a System's Documentation: Evaluating TERE4AI on Two Open Source Systems](https://arxiv.org/abs/2611.41104) | 提出开源工具TERE4AI，将欧盟人工智能法案存储为知识图谱，能够从系统文档中自动推导风险等级并生成引用法案、符合HLEG要求的定制化需求，专家评估表明生成的需求质量获得高度认可。 |
| [^14] | [BECOS: Consolidating Session Evidence for Coding Teams](https://arxiv.org/abs/2611.40983) | BECOS将编程代理的历史会话整合为带有出处与状态的证据声明，供后续任务检索使用，使代码在隐藏测试中的通过数从14提升至约18，并在长链调查任务中减少82%的token用量和70%的成本。 |
| [^15] | [All About That Bayes: A Focus Group on the State of Bayesian Analysis in Empirical Software Engineering](https://arxiv.org/abs/2611.40731) | 本文通过与三位贝叶斯分析专家的焦点小组研讨，梳理了贝叶斯分析在实证软件工程研究中的现状、优势、采用历程及常见应用挑战。 |
| [^16] | [When Agreement Hides Disagreement: Are We Evaluating LLM Judges Fairly?](https://arxiv.org/abs/2611.40719) | 提出共识敏感裁判评估方法（CSJE），通过按人类一致性分组并将LLM裁判与留出的人类评分者对比，发现LLM裁判的表面优势在公平的人类基线下基本消失，其整体表现实际上低于人类评分者。 |
| [^17] | [Two Views, One Fix: Multi-Modal Learning for Automated Vulnerability Repair](https://arxiv.org/abs/2611.40698) | 提出GraphT5——一个同时读取源代码与漏洞依赖图双视图、并通过门控双交叉注意力融合两种模态的图增强Transformer，在自动化漏洞修复任务上相比现有最佳方法在精确匹配指标上平均相对提升17.1%。 |
| [^18] | [Early Adoption, Use, and Maintenance of the Agent Package Manager in Open-Source Software](https://arxiv.org/abs/2611.40659) | 本文首次对智能体包管理器（APM）开展实证研究，通过分析126个GitHub仓库发现APM主要是对现有智能体配置的补充而非替代，形成了包管理与手动维护资源共同演进的混合生态系统。 |
| [^19] | [BTAE: Bottom-Up Traceable Agentic Engineering via Deterministic Knowledge Graphs and Four-Dimensional Epistemic Governance](https://arxiv.org/abs/2611.40640) | 该论文提出BTAE框架，通过为每个工程实体维护设计批准、实现映射、验证执行与可废止有效性的四维认知状态，结合确定性知识图谱与工程协议引擎，实现多轮编辑下仓库级软件演化的可验证追溯治理。 |
| [^20] | [Information Needs in Code Review: What Can an Agent's Trajectory Answer?](https://arxiv.org/abs/2611.40622) | 该论文通过将评审者的信息需求与智能体执行轨迹进行映射，提出了一种生成简短且可追溯的轨迹摘要方法，以弥补仅靠代码差异评审无法提供的关键信息，从而支持人类在智能体时代有效参与代码评审。 |
| [^21] | [Understanding the Impact of Tolerance Threshold in Automated GPU Kernel Optimization](https://arxiv.org/abs/2611.40607) | 研究发现GPU内核优化中差分测试所接受的容差范围内的输出差异可能严重影响模型推理行为，在2,739次真实内核替换评估中55.28%产生输出变化，最严重情况下模型在MMLU上的精度下降超过50%。 |
| [^22] | [Typed Decision Probabilities Can Fail Silently](https://arxiv.org/abs/2611.40528) | 论文通过在 13 个系统、合成任务和 ChaosNLI 人类判断上的测试，揭示了类型化决策 API 所依赖的三大可靠性假设都会在某些系统上悄然失效，证明在一个环境中测得的概率可靠性无法可靠地迁移到新任务或新环境中。 |
| [^23] | [Code2Figure: Generating Implementation-Faithful and Controllable Method Figures from Research Code](https://arxiv.org/abs/2611.40508) | Code2Figure通过以源代码为基础的图表层次结构，从研究代码库自动生成忠实于代码实现且范围可控的科学方法图，并建立了包含550篇论文与3,300次受控代码修改的基准Code2FigureBench来评估实现忠实性与可控性。 |
| [^24] | [Exploring the Combination of Test Generation and Test Amplification for Regression Testing](https://arxiv.org/abs/2611.40445) | 本文首次开展了将测试生成工具EvoSuite与测试放大工具DSpot相结合用于回归测试的初步实证研究，并以变异分数为主要指标评估其有效性。 |
| [^25] | [From Code to Architecture: Responsibility Analysis and Dependency Graphs in the Inference of Architectural Patterns in Kotlin](https://arxiv.org/abs/2611.40417) | 该论文提出了一种结合静态代码分析、类职责启发式识别和依赖图构建的自动化流水线，能够直接从Kotlin源代码中识别MVVM、MVP、MVC、MVI和VIPER等架构模式。 |
| [^26] | [Everything Is a Commit: git-harness, a Git-Native Coding Agent Harness](https://arxiv.org/abs/2611.40368) | git-harness 是一个直接构建在 Git 对象模型之上的零依赖开源编码智能体框架，它将每一轮对话、工作区快照和子智能体分支都表示为不可变的 Git 提交，从而实现原子化的对话与代码回退、仅追加的提示前缀和精确的历史召回，并在 Terminal-Bench v2.1 上取得了与现有最先进框架相当的性能。 |
| [^27] | [SheetCraft: Fine-Tuning Code Agents for Execution-Guided Spreadsheet Reasoning and Construction](https://arxiv.org/abs/2611.40353) | 本文提出SheetCraft框架，通过结合编译反馈、沙箱执行和工件级评判，并利用真实场景提炼的多轮代码智能体轨迹数据进行训练，使代码智能体能够完成执行引导的电子表格推理与构建任务。 |
| [^28] | [Scaffold, Fill, Verify: An Industrial Experience Report on Agentic Generation of Integration Pipelines](https://arxiv.org/abs/2611.40322) | 将“单智能体整体编写加循环修复”的管道生成设计改为“强模型搭建控制流骨架、小模型并行填充步骤、验证器定向路由纠错”的脚手架式方案，在生产环境中使集成管道生成成本降低49.3%至74.2%且构建速度更快。 |
| [^29] | [DUPLEX: A Dual-Plane Architecture for Monitored and Staged Repo-Level Code Repair](https://arxiv.org/abs/2611.40186) | 提出双平面架构的仓库级修复智能体DUPLEX，通过监控平面的停滞检测与上下文回退机制及工作平面的分阶段独立修复，使开源模型在SWE-bench Verified上的修复准确率提升10.0%。 |
| [^30] | [Screenshots Are Not State: Transactional Verification and Compilation for GUI Agents](https://arxiv.org/abs/2611.39728) | 提出CommitJIT运行时包装器，将GUI代理的验证从每个视觉步骤转移到状态变更和策略边界，通过预写saga日志、分级视觉验证和重放编译解决多步骤企业任务的静默失败问题。 |
| [^31] | [CSBench: Evaluating Project-Level System Construction in Computer Science](https://arxiv.org/abs/2611.39717) | CSBench是一个评估LLM编码智能体在计算机科学核心领域（如操作系统、编译器、数据库）项目级系统构建能力的基准，包含100个容器化专家精选任务，评估发现最强模型在系统类任务上仅获34.78%（远低于机器学习任务的94.44%），揭示了智能体在系统推理与构建知识上的持续短板。 |
| [^32] | [GameSWE: Evaluating Coding Agents in Live Game Runtimes](https://arxiv.org/abs/2611.39516) | GameSWE 首次提出在真实游戏运行时中（而非仅依赖仓库自身测试）评估编程智能体的基准，涵盖 12 款游戏、5 种语言的 150 个模组修复与构建任务，结果显示最佳智能体也仅能解决 69.0% 的任务，且在不同游戏间表现差异巨大。 |
| [^33] | [Solution or Skeleton? Distributional Alignment and Mode Switching in Code Language Models](https://arxiv.org/abs/2611.39436) | 该论文发现代码语言模型会依据周围文档的体裁线索（如相邻函数的存根形式甚至文件路径中的单个词）来决定是补全真实代码还是输出延迟占位符（如pass），揭示了这一模式切换背后的分布式电路机制，并提出表示层面的干预方法来控制该行为。 |
| [^34] | [An Executable Audit of Software Reliability Growth Models: Validity, Fitted Shape, and Limits of Inference](https://arxiv.org/abs/2611.39425) | 本文提出针对软件可靠性增长模型的可执行审计框架，将数学有效性、拟合均值形状与总体形状支持三个论断层次解耦，并在无需预期数量输入的前提下从校验见证中认证拐点数量与方向，性能显著优于基线方法。 |
| [^35] | [SA-UML: Modeling Integrated Security Architectures in UML](https://arxiv.org/abs/2611.39270) | 本文提出SA-UML这一UML扩展，通过构造型、标记值和约束将安全架构描述直接集成到整体软件架构描述中，案例研究与用户研究表明该方法可减少冗余与同步问题，且理解时间更短、实用性获得认可。 |
| [^36] | [Screen2Bench: From Screen Recordings to Faithful and Verifiable Computer-Use Benchmarks](https://arxiv.org/abs/2611.39246) | 提出了Screen2Bench——一个基于Claude Code插件的多智能体编排器，能够从屏幕录制中自动重建交互式环境并生成带可执行验证器的评估任务，从而构建忠实且可验证的计算机使用基准。 |
| [^37] | [What Do Explanations and Fixes Add to LLM Code Review? A Replication on Audited Benchmarks](https://arxiv.org/abs/2611.39209) | 本研究复制了“要求LLM解释并修复代码会增加对正确程序的误拒”这一实验，发现误拒率增幅（5.4个百分点）小于原始研究，并通过审计暴露了基准验证代码未调用断言及程序标签存在缺陷等问题。 |
| [^38] | [Repairing Model Context Protocol Software: Fix Patterns, Benchmark, and Agent Evaluation](https://arxiv.org/abs/2611.39113) | 本文基于221个真实修复案例归纳出MCP软件的10类修复组别与60种操作模式，并构建了包含60个真实修复任务的MCP-RepairBench基准，其MCP感知修复智能体借助评估器反馈在三次尝试内解决了41个任务。 |
| [^39] | [An Empirical Study on the Impact of String Interpolation on Program Readability and Comprehension](https://arxiv.org/abs/2611.39048) | 通过314名参与者的随机对照实验发现，使用字符串插值完成任务的速度显著快于字符串拼接，尤其在复杂表达式场景下，表明插值有助于提升程序的可读性与理解效率。 |
| [^40] | [Everything but the Software: Stable Retention, Missing Features and the Cost of Consolidation. An Exploratory Case Study and Experiment](https://arxiv.org/abs/2611.38898) | 该研究通过控制实验发现，多智能体依次开发的各功能行为大多能被稳定保留（315次运行中仅出现1次回归），但对代码进行整合所带来的测试覆盖率提升微乎其微（仅1.19个百分点），远低于预先设定的十个百分点目标。 |
| [^41] | [MockMaster: How to Automock Your Friends and Services](https://arxiv.org/abs/2611.38887) | MockMaster 通过将 LLM 智能体与符号技术相结合，能够根据 API 规范自动为云 API 和基于服务的应用生成 Mock，从而免除开发者手工编写 Mock 的负担。 |
| [^42] | [What File-Level Hits Hide in Bug Localization: Paths, Functions, and Repair](https://arxiv.org/abs/2611.38872) | 该论文通过路径扰动实验揭示，文件级缺陷定位的成功往往依赖文件名等表面线索而非真实代码证据，这种虚幻的命中进一步导致函数定位失败并削弱下游自动修复效果。 |
| [^43] | [GraphCodeBERT for Cross-Language Code Clone Retrieval through Data-Flow Alignment and Hard-Negative Mining](https://arxiv.org/abs/2611.38868) | 本文提出结合软数据流对齐与可靠性过滤难负样本挖掘的GraphCodeBERT改进方法，在Java、Python和Go的六种跨语言代码克隆检索设置中平均倒数排名达0.814，显著优于基线的0.731。 |
| [^44] | [Fast Decisions, Hidden Risks: Measuring the Security Portrait of System One Model Applications from Jev and Beyond](https://arxiv.org/abs/2611.38709) | 本文首次对System One模型应用的安全漏洞进行系统性测量研究，通过分析523个应用中的1359个漏洞，在五个工作流阶段识别出17种漏洞类型和34种根本原因，并揭示其成因与缓解实践。 |
| [^45] | [Success Rates Are Not Model Properties: Controlled Diagnostics for VLA Evaluation](https://arxiv.org/abs/2611.38676) | 该研究通过受控诊断证明，基准成功率并非VLA模型的内在属性——改变测试的初始状态、指令内容和执行区间这三个评测条件，会使不同模型的成功率产生巨大且不一致的变化。 |
| [^46] | [TinyMonOS: An Operating System Entirely Written by AI Built by a Compiler Entirely Written by AI](https://arxiv.org/abs/2611.38658) | 该论文报告了从引导程序到自举编译器的全部代码均由AI代理Claude编写、无任何人工代码的x86操作系统TinyMonOS，并通过组合预期输出、差分与定点预言进行125次验证（发现45个缺陷完全不报错），据此提炼出面向编码代理的预言设计指南。 |
| [^47] | [From Software Factory to Solution Factory: Bounded, Human-Gated Recursive Self-Improvement of an LLM Agent Pipeline Across Projects](https://arxiv.org/abs/2611.38501) | 本文提出并实证了一种生产环境中有界、人类把关的LLM软件工厂递归自我改进机制——将失败转化为跨项目携带的成文规则并仅通过人工批准的提案修改自身脚本——并发现规则跨仓库迁移的收益证据较弱、机械检查规则与文字规则的比较易受混淆因素影响、且守护循环的确定性门控自身也存在测试框架未发现的缺陷。 |
| [^48] | [GUIOpsBench: Evaluating Multimodal Agents on GUI-Centric Cloud Operations](https://arxiv.org/abs/2611.38462) | 提出GUIOpsBench基准，包含来自四大云平台的21,680个标注样本，从界面理解、动作定位到任务完成三个层面评估多模态大模型在云管理控制台GUI运维任务上的能力，并揭示现有模型的显著不足。 |
| [^49] | [BRIEF: An Evidence-Assessed Repair-Intent Interface for LLM-Based Program Repair](https://arxiv.org/abs/2611.38455) | 该论文提出BRIEF框架，将修复意图外化为与后端解耦、经证据评估的结构化接口，通过合成文档、失败测试与代码上下文生成修复计划并由计划评估器验证筛选，从而提升了基于大语言模型的自动化程序修复的可复用性与可靠性。 |
| [^50] | [Wait...what was I doing? A Case Analysis of How Compaction Methods Shape a Coding Agent's Continuity in Task and Metacognitive Stance](https://arxiv.org/abs/2611.38421) | 该论文提出以“压缩后智能体能否延续压缩前的任务方向与元认知立场”这一新视角来评估上下文压缩方法，并通过分叉会话、每组35次运行的控制实验证明，其设计的透明压缩方法（TC）相比默认模型摘要及其他方案能显著更好地保持编码智能体的任务连续性。 |
| [^51] | [What Compact MoE Models Reveal About Coding Harnesses](https://arxiv.org/abs/2611.38385) | 该研究通过在413个SWE-bench-Live多语言问题上系统评估四个紧凑型MoE模型与五种编码框架的组合，发现相似的评测分数可能掩盖模型实际解决问题的差异，且每个模型和框架都有独有的成功案例，凸显了模型-框架协作对代码能力评估的重要影响。 |
| [^52] | [VeriLoop: Deterministic Evidence Gates and Path-Isolated Cross-Model Auditing for Autonomous Research](https://arxiv.org/abs/2611.38363) | VeriLoop提出一种双层治理框架，用零成本的确定性机械门控在付费LLM审计前拦截71.4%的缺陷自主研究工作区，并结合只读跨模型审计与冻结SHA-256基准实现非循环评估。 |
| [^53] | [Do Vibe-Coded Projects Contain Tests? An Empirical Study](https://arxiv.org/abs/2611.38347) | 该研究首次对氛围编码项目中的测试情况进行了实证分析，发现仅52.8%的氛围编码项目包含测试（远低于热门项目的90%），但测试采用率正随时间稳步上升。 |
| [^54] | [An Agent-Based Approach for Automating Behavior-Driven Development](https://arxiv.org/abs/2611.38338) | 本文提出BrinAI多智能体方法，通过自动生成步骤定义将BDD场景与系统代码连接，实现了45.0%的场景自动执行成功率，显著优于最强LLM基线的12.9%。 |
| [^55] | [RAELM: A Methodology for Creating Reference Architectures](https://arxiv.org/abs/2611.38334) | 本文提出了RAELM——一种可适配的参考架构工程生命周期方法论，全面覆盖参考架构的创建、实例化和演进全过程，并通过14位专家的评估验证了其有效性。 |
| [^56] | [Collaboration Contracts for Cross-Organizational Industrial Agents](https://arxiv.org/abs/2611.38111) | 本文提出协作契约（CC），将跨企业关系建模为具有持久身份、不可变版本、承诺和证据引用的一等软件实体，为工业采购、物流和协同制造中的跨组织协调提供了可验证、可问责且支持经验复用的关系管理机制。 |
| [^57] | [SCOPE-DT: Dependency-Aware Authority Containment and Recovery for Agentic Digital Twins](https://arxiv.org/abs/2611.38064) | SCOPE-DT框架通过集成依赖感知遏制、基于纪元的执行许可和特定事件恢复义务，在智能体数字孪生中实现了依赖故障下的精细权限控制，将不安全执行率降至1%以下，同时保持了96%以上未受影响安全提案的完成率。 |
| [^58] | [Escalate on Failure: A Single-Model Mode-Switching Cascade for Local Code Generation](https://arxiv.org/abs/2611.38055) | 该论文提出一种单模型“失败即升级”策略——快速尝试失败后将同一模型切换到推理模式，无需第二个模型即可在 Aider Polyglot 基准上将本地代码生成的解题数从 205 提升至 222，并发现在新对话中开始推理尝试效果更佳。 |
| [^59] | [NL2Repo-Pro: Benchmarking Multilingual Production-Scale Library Development Feature by Feature](https://arxiv.org/abs/2611.38050) | NL2Repo-Pro提出了一个包含150个任务的新基准，要求编程智能体依据按依赖层次组织的自然语言文档，从零构建横跨五种语言、约7.4万行代码的生产级库，并用原始仓库的测试逐特性评估交付质量。 |
| [^60] | [Interval-based Verification of Neural Networks: Formally Verified!](https://arxiv.org/abs/2611.37975) | 本文对神经网络基于区间的验证方法进行了形式化验证，为以往依赖非正式数学论证和未经形式化验证的C实现（如应用于ACAS Xu基准的验证工具）提供了正式的正确性保证。 |
| [^61] | [What Does Skill Lift Actually Measure? A Source-Code-Level Audit and Noise-Aware Reanalysis of SkillsBench](https://arxiv.org/abs/2611.33943) | 该论文对 SkillsBench 进行源代码级审计并对 7,554 次公开试验做噪声感知重分析，发现部分“技能提升”分数实际上源于评分器依赖和操作性定义缺口等测量缺陷，并将总体平均提升修正为 18.7 pp。 |
| [^62] | [Shuttle: Dependency-Attributed Workflow Evolution for Smart Contract Auditing](https://arxiv.org/abs/2611.31929) | Shuttle通过溯源图归因定位工作流中线索丢失的环节并保护已有检测成果，实现受约束的智能合约审计工作流演化，避免了无约束改写导致的性能退化和泛化能力下降。 |
| [^63] | [OceanCoder: A Verification-Guided Large Language Model for Automated Simulation Modelling in Ocean Engineering](https://arxiv.org/abs/2611.26333) | OceanCoder 通过可扩展数据流水线和三层验证框架为 GRPO 提供分级奖励，构建了一个能自动生成满足工程要求仿真模型的海洋工程专用大语言模型。 |
| [^64] | [Copilot or Culprit? How AI Is Changing Open-Source Bug Reporting and Maintenance](https://arxiv.org/abs/2611.25605) | 该研究首次对101个开源项目中超过12万份缺陷报告进行大规模分析，发现AI参与的缺陷报告正变得越来越完整可靠，其中AI用于复现和诊断与更高的报告有效性相关。 |
| [^65] | [Safe AI Evaluation: A Systems Perspective](https://arxiv.org/abs/2611.24987) | 本文从系统视角剖析了AI评估过程中特有的安全风险与控制挑战，并提出多样化监督者、独立验证器、静默监控和协调关停四种架构模式以支持安全的AI评估。 |
| [^66] | [Fixed Detectors, Moving Code: How Well Do Static Security Analyzers Hold Up over a Decade of C/C++ Evolution?](https://arxiv.org/abs/2611.03742) | 该论文通过对2016-2025年间1,116个开源项目的2万个C/C++漏洞案例进行纵向评估，首次系统性地揭示了静态安全分析工具（CodeQL、Infer、Semgrep）的检测效果随代码演进显著退化（F1仅0.066-0.478，AUROC接近随机水平），挑战了“今日配置的检测器对未来代码依然有效”这一行业默认假设。 |
| [^67] | [Green Code or Costly Code? Evaluating the Energy Costs of Iterative LLM-Based Code Optimizations](https://arxiv.org/abs/2610.32891) | 该研究通过对11个开源模型在EffiBench全部1000个问题上的硬件级能耗实测，挑战了“代码跑得更快就一定更省电”的假设，发现LLM迭代优化代码的推理能耗（0.79–8.68 MJ，相当于250–2800次GPT-4.1查询）未必能被后续执行时间的节省所抵消。 |
| [^68] | [Self-Supervised Scaling of Terminal Environments for Scientific Domains](https://arxiv.org/abs/2610.02710) | 提出软件在环重构这一自监督框架，通过从现有软件工作流中自动提取参考输出与验证目标，实现面向科学领域的终端智能体训练环境的可扩展、可复用构建。 |
| [^69] | [ProgramDistill: From Interactive Web Apps to Verifiable Reference-Guided SWE Tasks](https://arxiv.org/abs/2609.18805) | ProgramDistill提出了一个无需人工干预的自动化流水线，通过将功能完备的参考应用分解为可重放验证的特性，构建了四千多个参考引导式软件工程任务，用于评估编码智能体从可运行软件中推断行为并实现到不完整应用的能力。 |
| [^70] | [Engineering Reliable Commit Gates for Agentic AI: Cost-Aware Verification Portfolios under Common-Mode Data Failures](https://arxiv.org/abs/2609.10969) | 该论文发现验证器共享同一证据源时会继承上游故障（共享证据下62.9%的不安全提案被批准，而独立证据源仅为22.9%），据此提出VP-CONTROL成本感知验证组合控制器，仅利用部署可观测元数据选择验证方案，在锁定测试集上将不安全执行率降至1.9%并实现38.2%的自动化安全覆盖率。 |
| [^71] | [How Developers Discuss Generative AI: A Longitudinal Study of the Visual Studio Code Community](https://arxiv.org/abs/2609.04680) | 该研究通过对VS Code社区25,227个AI相关议题的纵向分析，结合BERTopic主题建模与趋势检验，系统揭示了开发者讨论生成式AI工具的主题分布及其随时间的演变规律。 |
| [^72] | [ALTSTEER: Selective Safety Steering for Moving Beyond Hard Refusals to Constructive Alternatives](https://arxiv.org/abs/2608.30197) | 提出了ALTSTEER推理时框架，利用内部拒绝相关信号选择性判断何时干预，并通过分阶段的“以拒绝为锚点”的建设性重定向，超越僵硬的硬性拒绝，为用户提供安全的替代性指导。 |
| [^73] | [A Contract-Centered Architecture for Scalable and Manageable Agentic Runtimes](https://arxiv.org/abs/2608.27086) | 本文提出一种以四个责任对象（技能、框架、脚手架和数据基底）为组织契约的代理运行时架构，核心假设P1强调在成本约束下实现能力与容量的可分离性，以解决企业AI部署中的跨部门协调问题。 |
| [^74] | [Security-First Evaluation of Text-to-Terraform: Benchmarking LLMs and SLMs for Secure IaC Generation](https://arxiv.org/abs/2608.02672) | 该论文首次以安全为优先视角，在17个AWS Terraform场景上对七个闭源与开源语言模型进行安全合规基准测试，发现语法正确性与安全合规性高度解耦，且详细的安全提示策略能显著提升模型生成安全IaC的能力（Claude Opus 4的Trivy通过率达92.5%）。 |
| [^75] | [Integrating High-Level Requirements to Low-Level Tests with Machine-Readable V&V Specifications](https://arxiv.org/abs/2607.17686) | 提出了开源框架 VNVSpec，通过机器可读的类型化 V&V 规范将高层需求与低层测试相集成，并可从已发布标准目录导入需求，以满足AI赋能系统和信息物理系统对可追溯验证证据的监管要求。 |
| [^76] | [Understanding and mitigating the risks of OpenClaw for non-technical users: A practical guide with Skill](https://arxiv.org/abs/2606.11007) | 该论文面向非技术用户，识别并归类了OpenClaw AI代理在日常使用中的7类核心风险，并以通俗易懂的语言提供了一套基于Skill的实用风险缓解指南。 |
| [^77] | [Auditable Graph-Guided Root Cause Analysis for Kubernetes Incidents](https://arxiv.org/abs/2606.08590) | 本文提出Graph Traversal Agent，通过将LLM推理与确定性图工具操作及独立验证阶段结合，在类型化证据图上进行可审计的根因分析，将Kubernetes事件的根因实体识别F1分数从0.6087大幅提升至0.9130。 |
| [^78] | [The Biomimetic Architecture of Software 4.0](https://arxiv.org/abs/2606.04025) | 本文提出软件4.0这一由人类智能、神经AI与原生反思性符号基质构成的自创生异层级架构，从根源上解决概率与符号间的阻抗失配问题，而非依赖日益复杂的外部框架进行修补。 |
| [^79] | [Do LLMs Favor Their Providers? Measuring Vertical Integration Bias in Code Generation](https://arxiv.org/abs/2605.28515) | 该论文首次定义了垂直整合偏差（VIB）这一现象并推出VIBench基准，发现10个前沿提供商关联模型中有6个在代码生成中显著偏向自家生态系统（最高+18.8个百分点），且智能体工作流会将这种偏差进一步放大至+39.2个百分点。 |
| [^80] | [Your Simulation Runs but Solves the Wrong Physics: Verifying What LLM-Generated Simulation Code Encodes](https://arxiv.org/abs/2605.09360) | 该论文发现LLM生成的科学仿真代码虽能运行但常在求解错误的物理问题（41-60%违反专家参考），并发布MooseBench多物理场基准，用于从代码层面验证仿真代码实际编码的物理内容。 |
| [^81] | [Is Vibe Coding the Future? An Empirical Assessment of LLM Generated Codes for Construction Safety](https://arxiv.org/abs/2604.12311) | 本研究通过对450个由三大前沿LLM生成的建筑安全Python脚本进行沙箱与LLM评审的实证评估，揭示氛围编程虽赋能非技术人员开发软件，但存在代码编译通过却暗藏安全逻辑缺陷的“静默失败”风险。 |
| [^82] | [CodeSpecBench: Benchmarking LLMs for Executable Behavioral Specification Generation](https://arxiv.org/abs/2604.12268) | CodeSpecBench是一个基于执行评估协议的可执行行为规范生成基准，支持函数级和仓库级任务，并通过正确性与完整性双维度实现对大语言模型程序行为理解能力的现实评估。 |
| [^83] | [Automating the Detection of Requirement Dependencies Using Large Language Models](https://arxiv.org/abs/2602.22456) | 本文提出了LEREDD，一种利用大型语言模型自动检测需求依赖关系的新方法，填补了LLM在该领域应用的空白。 |
| [^84] | [C-rusted: The Advantages of Rust, in C, without the Disadvantages](https://arxiv.org/abs/2302.05331) | C-rusted 通过属性注解机制和抽象解释分析器，为现有 ISO C 程序提供类似 Rust 的所有权与独占/共享访问等静态验证能力，且不引入任何运行时开销。 |

# 详细

[^1]: 无状态修订之后的远程 MCP 端点：兼容性与协议时代转换

    Remote MCP Endpoints After the Stateless Revision: Compatibility and Protocol-Era Transitions

    [https://arxiv.org/abs/2611.41880](https://arxiv.org/abs/2611.41880)

    该研究在无状态修订前后对 1,000 个官方注册的远程 MCP 端点进行两次探测，发现多数时代可观测端点仍仅暴露传统协议证据（10 月约 79.7%、11 月约 72.9%），且仅 27 个端点观测到向双时代兼容的转换，而这种转换高度集中于少数域。

    

    在 2026-07-28 无状态修订移除初始化握手之后，我们测量了官方注册表中列出的远程模型上下文协议（MCP）端点的协议时代行为。我们在 2026-10-24 和 2026-11-24 两天，对一个由 1,000 条符合条件的官方 MCP 注册表条目构成的固定随机面板进行探测，每次探测包含一个现代的 server/discover 请求和一个传统的 initialize 请求，不使用凭据、也不调用工具。我们将每个选定端点所暴露的证据分类为：仅观测到传统时代、双时代、仅观测到现代时代，或时代不可观测。在时代可观测的条目中，仅传统观测的占比在 10 月为 0.797，11 月为 0.729；针对 11 月按条目加权的占比，域聚类敏感性区间为 [0.592, 0.824]。在 422 条于 10 月仅观测到传统时代且在两个日期均为时代可观测的条目中，有 27 条表现出向双时代证据的可见转换。这种条目级的转换高度集中：其中 16 条发生在同一个域下（摘要在此处截断）。

    arXiv:2611.41880v1 Announce Type: cross  Abstract: We measure protocol-era behavior among registry-listed remote Model Context Protocol (MCP) endpoints after the 2026-07-28 stateless revision removed the initialization handshake. We probe a fixed random panel of 1,000 eligible Official MCP Registry entries on 2026-10-24 and 2026-11-24 with one modern server/discover request and one legacy initialize request, without credentials or tool invocation. We classify the evidence exposed by each selected endpoint as legacy-observed-only, dual-era, modern-observed-only, or era-unobservable. Among era-observable entries, the legacy-observed-only share is 0.797 in October and 0.729 in November; a domain-cluster sensitivity interval for the November entry-weighted share is [0.592, 0.824]. Of 422 entries that are legacy-observed-only in October and era-observable at both dates, 27 show an observed transition to dual-era evidence. This entry-level transition is concentrated: 16 occur under one domai
    
[^2]: 安全修复的动态：以 Linux 内核为例

    Security Fix Dynamics: the Case of the Linux Kernel

    [https://arxiv.org/abs/2611.41856](https://arxiv.org/abs/2611.41856)

    本文通过对 Linux 内核完整历史的大规模实证分析，首次量化了漏洞发现与修复的动态规律——2018 至 2025 年间该过程高度稳定（修复规模小、后续修复数按提交规模的约 0.7 次幂增长并随时间对数累积、各年龄代码的修复率近乎恒定），而随着 2026 年 AI 工具的广泛应用，超过六个月历史代码的修复率在九个月内上升了约三倍，表明 AI 正在显著加速漏洞的发现过程。

    

    如果 AI 正在使网络安全失去稳定，那么理解漏洞被检测与修复这一过程的动态规律就十分重要。本文利用 Linux 内核的历史数据，测量了安全修复的规模、特定年龄的代码被发现需要修复的速率，以及随着 AI 工具在 2026 年被广泛使用，该速率发生了怎样的变化。从 2018 年到 2025 年，这一过程保持稳定：修复规模很小，即便是花费多年才被发现的漏洞，其修复规模也并不更大；后续修复的期望数量随提交规模 $s$ 按 $s^{\gamma}$ 增长（$\gamma \approx 0.7$）；后续修复随流逝时间按对数比例累积；不同年龄的代码吸引修复的速率几乎恒定。大约从 2026 年初开始，在考虑了记录更加完整这一因素后，所有超过六个月历史的代码——无论是早期修复还是普通代码——其被修复速率在九个月内上升了约三倍。（原文摘要在此处截断）

    arXiv:2611.41856v1 Announce Type: cross  Abstract: If AI destabilises cybersecurity, it is important to understand the dynamics of the processes by which vulnerabilities are detected and fixed. Using the history of the Linux kernel, this paper measures the size of fixes, the rate at which code of a given age is found to need fixing, and how that rate changed in 2026 as AI tools came into wide use. From 2018 to 2025 the process was stable. Fixes were small, and no larger for bugs that had taken years to find; the expected number of follow-up fixes rose with the size $s$ of a commit as $s^{\gamma}$ with $\gamma \approx 0.7$; follow-ups accumulated in proportion to the logarithm of elapsed time; and the rate at which code of each age attracted fixes was nearly constant. From about the start of 2026 that rate rose for all code more than six months old, in earlier fixes and ordinary code alike, by a factor of about three within nine months after allowing for more complete recording. The ris
    
[^3]: RelicBOM：在不完整参考覆盖下从ELF二进制文件中恢复SBOM组件

    RelicBOM:Recovering SBOM Components from ELF Binaries Under Incomplete Reference Coverage

    [https://arxiv.org/abs/2611.41599](https://arxiv.org/abs/2611.41599)

    RelicBOM利用语言模型从二进制字符串证据中提出候选组件，并通过确定性验证步骤仅接受二进制自身结构支持的结果，首次实现了无需任何参考目录即可从ELF二进制文件中恢复SBOM组件记录，解决了供应商专有固件组件无法被传统基于参考匹配的工具识别的问题。

    

    监管法规日益要求提供软件物料清单（SBOM），但SBOM生成器所读取的清单文件和软件包数据库在已部署的二进制文件中很少保留。现有的二进制组件识别工具将二进制文件与参考信息（如从已知库编译的特征或产品名称目录）进行匹配，无法报告其参考中缺失的组件。仅由供应商自有的固件组件很少出现在任何参考中，然而据我们所知，这一限制从未被量化测量过。我们提出了RelicBOM，它可以从ELF二进制文件中恢复SBOM记录，而不要求其组件出现在任何参考中。语言模型在两次遍历中从二进制文件字符串中的证据提出组件和版本：一次由产品目录引导，一次为开放式遍历。一个确定性的接受步骤仅在二进制文件自身的结构和字符串支持该候选时才报告它，并说明该组件是嵌入式的还是独立的……

    arXiv:2611.41599v1 Announce Type: new  Abstract: Regulations increasingly require Software Bills of Materials (SBOMs), but SBOM generators read manifests and package databases that deployed binaries rarely retain. Tools that identify components in binaries instead match them against a reference, such as features compiled from known libraries or a catalogue of product names, and cannot report a component that their reference lacks. Vendor-only firmware components rarely appear in any reference, yet, to our knowledge, this limit has never been measured. We present RelicBOM, which recovers SBOM records from ELF binaries without requiring their components to appear in any reference. A language model proposes components and releases from evidence in the binary's strings, in one pass guided by a product catalogue and one open pass. A deterministic acceptance step reports a candidate only when the binary's own structure and strings support it, and states whether the component is embedded or a
    
[^4]: “我的代码运行正常，我却不行”：理解软件专业人士如何在慢性疼痛中坚持工作

    "My Code Runs Fine, I Don't": Understanding How Software Professionals Work Through Chronic Pain

    [https://arxiv.org/abs/2611.41594](https://arxiv.org/abs/2611.41594)

    本研究通过对34位患有慢性疼痛的软件专业人士进行访谈，揭示了他们在工作中管理慢性疼痛所付出的持续且往往不可见的努力，并指出长时间静态姿势、不合适的工作环境和高强度工作负荷等因素会加剧疼痛，影响其任务完成、技术质量感知和团队协作。

    

    软件开发活动依赖于持续的专注、长时间使用电脑以及团队协作。满足这些要求所需的努力和个人代价并不总是为他人所见。尽管人们对开发者福祉、压力和心理健康的关注日益增加，但慢性疼痛在很大程度上仍被忽视。我们通过对34位患有慢性疼痛的软件专业人士进行访谈，研究了他们如何在工作经历和应对慢性疼痛。我们的发现突出了在继续做出贡献的同时管理疼痛所涉及的持续的、且往往不可见的努力。参与者报告称，长时间的静态姿势、不合适的工作站、高强度的键盘和鼠标使用、工作负荷压力以及深度专注都会加剧他们的疼痛。参与者描述了影响任务完成、所感知的技术质量以及协作的身体、认知和情感体验。通过调整工具、工作空间、日常惯例和社交安排等方式进行适应……（原文摘要在此处截断）

    arXiv:2611.41594v1 Announce Type: new  Abstract: Software development activities rely on sustained concentration, prolonged computer use, and collaboration. The effort and personal costs of meeting these demands are not always visible to others. Despite growing interest in developer well-being, stress, and mental health, chronic pain remains largely overlooked. We investigated how software professionals experience and navigate chronic pain at work by interviewing 34 professionals living with chronic pain. Our findings highlight the continuous, often invisible effort involved in managing pain while continuing to contribute. Participants reported that prolonged static posture, unsuitable workstations, intensive keyboard and mouse use, workload pressure, and deep concentration aggravated their pain. Participants described physical, cognitive, and emotional experiences that affected task completion, perceived technical quality, and collaboration. Adapting tools, workspaces, routines, and s
    
[^5]: 超越静态GUI智能体：通过动态记忆实现基于大语言模型的GUI测试演化

    Beyond Static GUI Agent: Evolving LLM-based GUI Testing via Dynamic Memory

    [https://arxiv.org/abs/2611.41444](https://arxiv.org/abs/2611.41444)

    提出了MemoDroid三层动态记忆机制（情景记忆、反思记忆和策略记忆），使基于LLM的GUI测试能够通过经验积累与跨应用复用不断演化，实现更深入的探索并有效触发易出错的软件功能。

    

    大语言模型（LLM）的发展使得基于LLM的GUI测试能够通过理解GUI截图并生成操作来与图形用户界面进行交互，该方法已在工业界和学术界得到广泛应用。然而，现有方法对每个应用进行孤立测试，缺乏经验积累与复用的机制。这一局限常常导致GUI测试方法无法进行更深入的探索，难以触发容易出错的（bug-prone）功能。为了解决这一问题，我们提出了MemoDroid，一种三层记忆机制，使基于LLM的GUI测试具备通过反复交互不断演化的能力。MemoDroid设计了情景记忆来捕获功能级别的测试轨迹，反思记忆来总结问题模式和冗余行为，以及策略记忆来综合跨应用的探索策略。这些记忆层在运行时被动态检索并注入到LLM提示中，从而实现……

    arXiv:2611.41444v1 Announce Type: new  Abstract: The development of Large Language Models (LLMs) enables LLM-based GUI testing to interact with graphical user interfaces by understanding GUI screenshots and generating actions, which are widely applied in industry and academia. However, current approaches test each app in isolation, lacking mechanisms for experience accumulation and reuse. This limitation often causes GUI testing approaches to miss deeper exploration and fail to trigger bug-prone functionalities. To address this, we propose MemoDroid, a three-layer memory mechanism that augments LLM-based GUI testing with the ability to evolve through repeated interaction. MemoDroid designs episodic memory to capture functional-level testing traces, reflective memory to summarize issue patterns and redundant behaviors, and strategic memory to synthesize cross-app exploration strategies. These memory layers are dynamically retrieved and injected into LLM prompts at runtime, enabling the 
    
[^6]: 基于大语言模型的自动化游戏任务测试框架

    A Large Language Model-Based Framework for Automated Game Quest Testing

    [https://arxiv.org/abs/2611.41413](https://arxiv.org/abs/2611.41413)

    本文提出LLMEGQT框架，利用大语言模型将游戏任务描述解析为子目标并转化为可执行动作，结合蒙特卡洛采样构建状态-动作库与状态转移图，再通过路径规划算法生成执行路径，实现了无需耗时训练、可泛化的复杂游戏任务自动化测试。

    

    任务是许多角色扮演、模拟和沙盒游戏体验的核心。在现代游戏中，任务往往复杂且频繁更新，这大大增加了测试难度。传统的基于脚本的测试方法效率低下，难以跟上快速迭代的步伐，而现有的基于智能体的方法虽然能够发现缺陷，但需要耗时的训练，且对新任务的泛化能力较差。为应对这些挑战，本文提出了一种基于大语言模型（LLM）的自动化游戏任务测试框架，称为LLMEGQT。该框架利用大语言模型的自然语言理解与推理能力，将任务描述解析为子目标并转化为可执行的动作；结合多轮生成与蒙特卡洛采样构建状态-动作库和状态转移图；最后应用路径规划算法生成执行路径。

    arXiv:2611.41413v1 Announce Type: cross  Abstract: Quests are central to the experience of many role-playing, simulation, and sandbox games. In modern titles, quests are often complex and frequently updated, which substantially increases testing difficulty. Traditional script-based testing is inefficient and struggles to keep pace with rapid iteration, while existing agent-based methods can discover defects but require time-consuming training and generalize poorly to new quests. To address these challenges, this paper proposes an automated game quest testing framework based on large language models (LLMs), called LLMEGQT. The framework uses the natural language understanding and reasoning abilities of LLMs to parse quest descriptions into sub-goals and transform them into executable actions; combines multi-round generation with Monte Carlo sampling to build a state-action library and a state transition graph; and finally applies path-planning algorithms to generate execution paths. The
    
[^7]: 从可疑信号到崩溃：通过代码启发的追踪引导缺陷驱动的GUI测试

    From Suspicious Signals to Crashes: Guiding Bug-Driven GUI Testing via Code-Inspired Tracing

    [https://arxiv.org/abs/2611.41393](https://arxiv.org/abs/2611.41393)

    TraceDroid创新性地利用从真实崩溃报告中提炼的代码级可疑信号，结合活动转换图构建与大语言模型驱动的路径补全，引导GUI测试精准到达触发崩溃的交互场景，从而显著提升移动应用崩溃缺陷的检测效率。

    

    移动应用程序经常遭受在特定GUI交互序列下触发的崩溃缺陷。现有的自动化GUI测试技术主要通过多样化的探索策略来强调提高覆盖率，但它们往往无法到达导致崩溃的确切交互上下文，从而导致缺陷检测效率低下。本文提出了TraceDroid，一种新颖的自动化GUI测试方法，它利用可疑的代码级信号来引导动态探索。TraceDroid没有将静态分析视为独立的检测方法，而是使用从真实崩溃报告中提炼的启发式规则来检测可疑代码段，将其与GUI控件关联，并收集代码级交互信号。随后，TraceDroid构建活动转换图（ATG），执行粗略路径生成，并采用基于大语言模型（LLM）的可执行路径补全来生成一组可疑路径。

    arXiv:2611.41393v1 Announce Type: new  Abstract: Mobile applications frequently suffer from crash bugs that are triggered under specific GUI interaction sequences. Existing automated GUI testing techniques mainly emphasize increasing coverage through diverse exploration strategies, but they often fail to reach the precise interaction contexts that lead to crashes, resulting in low bug detection efficiency. This paper proposes TraceDroid, a novel automated GUI testing approach that leverages suspicious code-level signals to guide dynamic exploration. Instead of treating static analysis as an independent detection method, TraceDroid uses heuristic rules distilled from real crash reports to detect suspicious code segments, associate them with GUI widgets, and collect code-level interaction signals. It then constructs the Activity Transition Graph (ATG), performs rough path generation, and employs LLM-based executable path completion to produce a set of suspicious paths. Finally, TraceDroi
    
[^8]: PhoneBench：手机智能体在现有基准测试中表现出色，却在日常任务中失败

    PhoneBench: Phone Agents Ace Existing Benchmarks but Fail Everyday Tasks

    [https://arxiv.org/abs/2611.41383](https://arxiv.org/abs/2611.41383)

    论文提出PhoneBench基准测试，揭示手机智能体尽管在现有基准上得分高达98%，却只能解决10.5%的日常多应用任务，暴露了基准测试性能与真实日常使用之间的巨大差距。

    

    手机使用智能体目前在AndroidWorld上达到98%的成功率，在MobileWorld的GUI任务上达到82%，然而我们测试的最佳模型只能解决10.5%的日常多应用任务。我们提出了PhoneBench，这是一个基于Android模拟器中十三个应用的日常手机请求基准测试，其中包括Slack、X、Reddit、Instagram、Spotify和Google Drive的自托管开源替代品。其排行榜分割集PhoneBench-Hard（178个任务）要求智能体在一个应用中查找电话号码、时间或姓名，并在另一个应用中使用，同时附近存在过时的或外观相似的数据，或者在请求模糊时向用户提问。每个任务都由代码评分，该代码检查所请求的更改并拒绝任何其他更改，且每个检查器都针对执行过的近似正确的最终状态进行了测试。在PhoneBench-Hard上，最佳模型的10.5%是三次尝试的平均值，没有任何模型能在全部三次尝试中解决超过2.8%的任务；最佳模型最多能完成多应用请求中89%的常规步骤。

    arXiv:2611.41383v1 Announce Type: new  Abstract: Phone-use agents now reach 98% on AndroidWorld and 82% on MobileWorld's GUI tasks, yet the best model we test solves 10.5% of everyday multi-app tasks. We introduce PhoneBench, a benchmark of everyday phone requests on thirteen apps in an Android emulator, including self-hosted open-source stand-ins for Slack, X, Reddit, Instagram, Spotify and Google Drive. Its leaderboard split, PhoneBench-Hard (178 tasks), asks agents to find a phone number, time or name in one app and use it in another while an outdated or look-alike version sits nearby, or to ask the user when the request is ambiguous. Every task is graded by code that checks the requested change and rejects any other, and every checker is tested against executed near-miss end states. On PhoneBench-Hard, the best model's 10.5% is a mean over three tries, and no model solves more than 2.8% of tasks on all three; the best models complete up to 89% of the ordinary steps of multi-app req
    
[^9]: NavA11y：一种用于WCAG 2.4焦点行为评估的动态分析方法

    NavA11y: A Dynamic Analysis Approach for WCAG 2.4 Focus-Behavior Evaluation

    [https://arxiv.org/abs/2611.41283](https://arxiv.org/abs/2611.41283)

    该论文提出NavA11y，一种通过驱动真实浏览器并模拟键盘导航的动态分析方法，能够检测静态分析无法发现的WCAG 2.4全部五项焦点行为无障碍违规问题。

    

    尽管网站已成为日常生活中不可或缺的一部分，但大多数网站对残障人士而言仍无法访问。虽然目前已存在用于检测无障碍违规问题的自动化技术，但先前的研究主要依赖对HTML、CSS和JavaScript的静态分析，这种方法无法检测出需要真实浏览器交互才能发现的违规问题。WCAG 2.4焦点行为成功标准（SC）下的若干违规情况，例如错误的Tab键焦点顺序、缺失或不足的焦点指示器以及元素遮挡，只会在用户交互过程中出现。为填补这一空白，我们提出了一种针对WCAG 2.4可导航指南中定义的全部五项焦点行为成功标准的动态分析方法。该方法从页面和元素两个层级对网页进行分析：在页面层级，它驱动真实浏览器、模拟键盘导航并按下Tab键，以记录并评估网页中各元素的焦点顺序；在元素层级，样式（原文摘要在此处截断）

    arXiv:2611.41283v1 Announce Type: new  Abstract: Despite websites becoming integral to daily life, most of them are inaccessible to people with disabilities. While automated techniques exist to detect accessibility violations, prior work primarily relies on static analysis of HTML, CSS, and JavaScript. This analysis fails to determine violations which require live browser interaction. Several violations under the WCAG 2.4 focus-behavior Success Criteria (SCs), such as incorrect tab order, missing or insufficient focus indicators, and element obscuration, arise only during user interaction. To address this gap, we present a dynamic analysis approach targeting all five focus-behavior SCs defined in WCAG 2.4 navigable guidelines. The approach analyzes a webpage at two levels, page level and element level. At the page level, it drives a real browser, simulates keyboard navigation, and presses Tab to record and evaluate the focus order of elements across a webpage. At the element level, sty
    
[^10]: JailFlowEval：面向大语言模型驱动的企业服务工作流的工作流安全性基准

    JailFlowEval: A Workflow-Safety Benchmark for LLM-Driven Enterprise Service Workflows

    [https://arxiv.org/abs/2611.41281](https://arxiv.org/abs/2611.41281)

    JailFlowEval 是首个面向大语言模型驱动企业服务工作流的安全性评测基准，它将 2,827 个种子有害意图重构为“计划—执行—审查—改进”四个工作流阶段中具有阶段感知的越狱子任务，并借助两阶段流水线与 700 项困难子集，揭示不安全意图在工作流各阶段间的传播风险。

    

    大语言模型正日益被嵌入到企业服务系统和智能体工作流中，它们不仅参与聊天交互，还承担规划、执行、审查和改进等任务。现有的安全性基准主要评估单轮或以对话为中心的越狱提示，因此无法捕捉不安全意图在工作流各阶段之间的传播方式。我们提出了 JailFlowEval，这是一个工作流安全性基准，它将来自六个基准数据源的 2,827 个种子有害意图，重新构建为四种常见工作流场景——计划、执行、审查、改进——下具有阶段感知的子任务。该基准采用两阶段流水线构建：首先合成工作流历史和当前子任务状态，然后在保留底层不安全目标的前提下进行具备拒绝触发意识的重写；我们还额外构建了一个包含 700 个条目的困难子集，用于重点评估。在 10 个代表性模型上的实验……

    arXiv:2611.41281v1 Announce Type: new  Abstract: Large language models are increasingly embedded in enterprise service systems and agentic workflows, where they participate in planning, execution, review, and improvement tasks rather than only chat interactions. Existing safety benchmarks mainly evaluate single-turn or dialogue-centric jailbreak prompts and therefore do not capture how unsafe intent can propagate across workflow stages. We present JailFlowEval, a workflow-safety benchmark that reformulates 2,827 seed harmful intents from six benchmark sources into stage-aware subtasks under four recurring workflow contexts: plan, exec, review, and improve. The benchmark is constructed with a two-phase pipeline that first synthesizes workflow history and current subtask state, and then performs refusal-trigger-aware rewriting while preserving the underlying unsafe objective; we additionally derive a 700-item hard subset for focused evaluation. Experiments on 10 representative models, in
    
[^11]: SWE-GPU-Bench：语言模型能否解决真实世界的GPU软件工程任务？

    SWE-GPU-Bench: Can Language Models Solve Real-World GPU Software Engineering Tasks?

    [https://arxiv.org/abs/2611.41278](https://arxiv.org/abs/2611.41278)

    该论文提出了SWE-GPU-Bench——首个基于CUTLASS、Triton、TensorFlow等30个真实GPU代码仓库中417个实际任务构建的基准，用于评估语言模型解决涉及CUDA内核、C++、Python绑定和测试的真实GPU软件工程任务的能力。

    

    现有针对语言模型GPU编程的基准测试，评估的是模型能否生成孤立的内核、算子或独立的CUDA程序。然而，大多数GPU软件是在现有代码仓库中开发的，一次单一的修改往往涉及CUDA内核、C++主机代码、Python绑定、构建文件和测试等多个部分。我们提出了SWE-GPU-Bench，这是一个包含417个任务的基准测试，任务来源于30个GPU代码仓库（包括CUTLASS、CCCL、FlashInfer、Triton和TensorFlow）中已合并的拉取请求。模型在预先配置好的环境中接收问题描述以及处于基础提交版本的代码仓库，并据此生成补丁，我们使用对应拉取请求的测试命令来评估这些补丁。任务涵盖错误修复、功能实现和性能优化三类，其中一小部分性能任务（Perf-Replay）还包含基准测试命令，用于衡量通过正确性测试的补丁所实现的加速效果。

    arXiv:2611.41278v1 Announce Type: cross  Abstract: Existing benchmarks for GPU programming with language models evaluate whether a model can generate an isolated kernel, operator, or standalone CUDA program. Most GPU software, however, is developed inside existing repositories, where a single change often spans CUDA kernels, C++ host code, Python bindings, build files, and tests. We introduce SWE-GPU-Bench, a benchmark of 417 tasks drawn from merged pull requests in 30 GPU repositories, including CUTLASS, CCCL, FlashInfer, Triton, and TensorFlow. Working in a pre-configured environment, a model receives a problem statement and the repository at the base commit to generate a patch, which we evaluate using the pull request's test commands. The tasks cover bug fixes, feature implementations, and performance optimizations, with a small subset of performance tasks (Perf-Replay) also including benchmark commands that measure the speedup of patches that pass the correctness tests. Over a quar
    
[^12]: SICP产业峰会2026年7月：人工智能与安全软件开发峰会

    SICP Industry Summit 2026-07: AI and Secure Software Development Summit

    [https://arxiv.org/abs/2611.41239](https://arxiv.org/abs/2611.41239)

    帕德博恩大学参照S3C2峰会模式，组织了一场汇聚12家企业从业者的AI与安全软件开发峰会，通过六场小组讨论促进行业实践经验分享并推动建立新的合作关系。

    

    AI能力的广泛提升加速了针对软件供应链中安全薄弱环节的网络攻击，给企业和组织造成了重大损害。作为供应链组成部分的AI同时也增加了产品的攻击面。2026年7月8日，帕德博恩大学的研究人员（同样在SICP——帕德博恩软件创新园区的框架下）参照S3C2安全软件供应链峰会的模式，举办了一场人工智能与安全软件开发峰会，参会者包括来自12家公司的12位不同背景的行业从业者。峰会的目标是促成在AI与安全软件开发方面拥有实践经验和面临挑战的行业从业者之间的经验分享，并帮助建立新的合作关系。研究者基于开放式问题组织了六场小组讨论，议题涉及代码生成的经验、供应链安全、利用AI改进现有代码质量、AI作为产品组成部分等。

    arXiv:2611.41239v1 Announce Type: cross  Abstract: AI capabilities have widely increased and sped up cyber attacks targeting less secure elements in the software supply chain and causing significant damage to businesses and organizations. AI as part of the supply chain also increases products' attack surface. On July 8, 2026, researchers from Paderborn University, also in the context of SICP - Software Innovation Campus Paderborn conducted an AI and Secure Software Development Summit with a diverse set of 12 practitioners from 12 companies, modelled after S3C2 Secure Software Supply Chain summits. The goal of the Summit is to enable sharing between industry practitioners having practical experiences and challenges with AI and secure software development, and helping to form new collaborations. We conducted six panel discussions based on open-ended questions regarding experiences with code generation, supply chain security, quality improvement of existing code by AI, AI as part of produ
    
[^13]: 基于系统文档定制欧盟人工智能法案的需求：在两个开源系统上评估TERE4AI

    Tailoring EU AI Act Requirements from a System's Documentation: Evaluating TERE4AI on Two Open Source Systems

    [https://arxiv.org/abs/2611.41104](https://arxiv.org/abs/2611.41104)

    提出开源工具TERE4AI，将欧盟人工智能法案存储为知识图谱，能够从系统文档中自动推导风险等级并生成引用法案、符合HLEG要求的定制化需求，专家评估表明生成的需求质量获得高度认可。

    

    [背景与动机]支持监管合规对需求工程而言是一项挑战，然而将法规转化为软件需求在很大程度上仍依赖人工完成。欧盟人工智能法案为高风险人工智能系统设定了诸多要求，这些要求需要法律与技术两方面的知识。[问题]我们研究一个工具如何根据系统文档将法案的需求定制到具体系统中。[核心思想与结果]我们评估了TERE4AI，这是一个将欧盟人工智能法案以知识图谱形式存储的开源工具。该工具从系统文档出发，提出事实陈述、推导系统的风险等级并生成定制化需求。每条需求均引用法案条款，并继承人工智能高级别专家组（HLEG）的对应需求。针对两个开源系统，五位人工智能伦理专家对37条采样的定制需求进行了评估。绝大多数专家认为这些需求几乎全部正确、完整、清晰且针对具体系统，并认同其对应的HLEG需求。评判模式（judge mode）……

    arXiv:2611.41104v1 Announce Type: cross  Abstract: [Context and motivation] Supporting regulatory compliance is a challenge for requirements engineering, yet translating regulations into software requirements remains largely manual. The EU AI Act sets requirements for high-risk AI systems that demand legal and technical knowledge. [Question/problem] We study how well a tool tailors the requirements of the Act to a system from its documentation. [Principal ideas/results] We evaluate TERE4AI, an open source tool that holds the Act as a knowledge graph. From a system's documentation, it proposes facts, derives the risk level and generates tailored requirements. Each cites the Act and inherits the aligned requirements of the High-Level Expert Group on AI (HLEG). For two open source systems, five AI ethics experts rated 37 sampled tailored requirements. The majority rated nearly all as correct, complete, clear and specific to the system, and agreed with their HLEG requirements. A judge mode
    
[^14]: BECOS：为编程团队整合会话证据

    BECOS: Consolidating Session Evidence for Coding Teams

    [https://arxiv.org/abs/2611.40983](https://arxiv.org/abs/2611.40983)

    BECOS将编程代理的历史会话整合为带有出处与状态的证据声明，供后续任务检索使用，使代码在隐藏测试中的通过数从14提升至约18，并在长链调查任务中减少82%的token用量和70%的成本。

    

    开发者会继承彼此的代码，却继承不到代码背后的原因，这些原因留存于过去的编程代理会话中。BECOS（跨会话双向情景整合系统）将这些会话转化为声明，如决策、需求和发现，每条声明都保留其陈述者、状态（是提出、采纳还是经过测试）以及来源会话，并为后续任务提供一小包此类证据。我们在五个基准上评估了BECOS。团队问题：在一个真实团队提出的问题上（其答案只存在于过去的会话中），带有BECOS的代理在9次运行中有8次回答正确，而没有记忆的情况下则为0次。在答案需要长时间调查的情况下，其token用量减少了82%，成本降低70%。迁移能力：在十个连续的编程任务中，使用BECOS的最终代码通过约21个隐藏测试中的18个，而没有使用时仅通过14个。“披着风衣的RAG”：在参与比较的各记忆系统中，BECOS在全部四项既定规则测试中得分最高，能够遵循一条深埋于（原文此处截断）

    arXiv:2611.40983v1 Announce Type: new  Abstract: Developers inherit each other's code, but not the reasons behind it, which stay in past coding-agent sessions. BECOS (Bidirectional Episodic Consolidated Over Sessions) turns those sessions into claims, such as decisions, requirements and findings, each kept with who stated it, whether it was proposed, adopted or tested, and its source session, and gives a later task a small packet of that evidence. We evaluated BECOS on five benchmarks. Team questions: on a real team's questions whose answers existed only in past sessions, an agent with BECOS was correct in 8 of 9 runs, against none without memory. Where the answer took a long investigation, it used 82% fewer tokens at 70% lower cost. Mobility: over ten sequential coding tasks, the final code passed about 18 of 21 hidden tests with BECOS, against 14 without. RAG in a Trenchcoat: BECOS scored highest of the memory systems compared on all four stated-rule tests, following a rule buried in
    
[^15]: 一切关乎贝叶斯：关于实证软件工程中贝叶斯分析现状的焦点小组研讨

    All About That Bayes: A Focus Group on the State of Bayesian Analysis in Empirical Software Engineering

    [https://arxiv.org/abs/2611.40731](https://arxiv.org/abs/2611.40731)

    本文通过与三位贝叶斯分析专家的焦点小组研讨，梳理了贝叶斯分析在实证软件工程研究中的现状、优势、采用历程及常见应用挑战。

    

    频率学派统计学，尤其是统计假设检验，在实证软件工程（ESE）研究的定量分析中已非常成熟，并且可以说仍是其默认方法。然而，贝叶斯分析作为一种具有多种潜在优势的有前景的替代方法，正在缓慢但坚定地获得更多采用。作为我们实证软件工程定期专栏（ACM SIGSOFT SEN-ESE）的一部分，我们通过与专家的焦点小组研讨来反思贝叶斯分析的现状：Julian Frattini、Richard Torkar 和 Robert Feldt，三位均来自查尔姆斯理工大学与哥德堡大学的计算机科学与工程系，他们通过博士级课程和会议教程孜孜不倦地向社区普及贝叶斯分析知识。除其他话题外，我们讨论了贝叶斯方法对 ESE 研究具有哪些优势、其采用情况与审稿人态度如何随时间演变、应用贝叶斯分析时面临的常见挑战等。

    arXiv:2611.40731v1 Announce Type: new  Abstract: Frequentist statistics, most notably statistical hypothesis testing, are very well established for quantitative analysis in empirical software engineering (ESE) research, and arguably still its default approach. However, Bayesian analysis as a promising alternative with several potential benefits is slowly but surely seeing more adoption. As part of our regular column on empirical software engineering (ACM SIGSOFT SEN-ESE), we reflect on the state of Bayesian analysis with a focus group of experts: Julian Frattini, Richard Torkar, and Robert Feldt, all from the CSE department of Chalmers University of Technology and University of Gothenburg, who tirelessly educate the community about Bayesian analysis with PhD-level courses and conference tutorials. Among other things, we discuss what advantages Bayesian methods hold for ESE research, how adoption and reviewer reactions evolved over time, common challenges faced while applying it, and ho
    
[^16]: 当一致性掩盖分歧时：我们是否在公平地评估LLM裁判？

    When Agreement Hides Disagreement: Are We Evaluating LLM Judges Fairly?

    [https://arxiv.org/abs/2611.40719](https://arxiv.org/abs/2611.40719)

    提出共识敏感裁判评估方法（CSJE），通过按人类一致性分组并将LLM裁判与留出的人类评分者对比，发现LLM裁判的表面优势在公平的人类基线下基本消失，其整体表现实际上低于人类评分者。

    

    软件工程（SE）研究通常通过测量与单一汇总人类标签的一致性来评估大型语言模型（LLM）裁判。当人类评分者之间存在分歧时，解读该分数需要了解一名人类评分者与评审小组其余成员的一致程度。NLP领域的先前研究观察到，在人类争议最大的项目上，LLM裁判可能看起来优于人类。我们研究了在可比的人类基线下，这种表面优势有多少能够持续存在。我们引入了共识敏感裁判评估，该方法按人类一致性对项目进行分组，并在每组内将裁判与留出的人类评分者进行比较。在涵盖代码摘要生成、提交消息生成和代码可读性的三个基准测试中，原始研究报告的最佳裁判总体上得分低于匹配的人类基线。在存在争议的提交消息上，匹配基线后，GPT-4在判断消息解释质量方面的表面优势有所下降……

    arXiv:2611.40719v1 Announce Type: cross  Abstract: Software engineering (SE) studies often evaluate large language model (LLM) judges by measuring agreement with a single pooled human label. When human raters disagree, interpreting that score requires knowing how closely a human would agree with the rest of the panel. Prior work in NLP observed that judges can appear to outperform humans on the items humans dispute most. We examine how much of this apparent advantage persists under a comparable human baseline. We introduce Consensus-Sensitive Judge Evaluation (CSJE), which groups items by human agreement and compares the judge with a held-out human within each group. Across three benchmarks covering code summarization, commit message generation, and code readability, the best judges reported by the original studies score below the matched human baseline overall. On contested commit messages, matching the baseline reduces GPT-4's apparent advantage in judging how well a message explains
    
[^17]: 双视角，一修复：面向自动化漏洞修复的多模态学习

    Two Views, One Fix: Multi-Modal Learning for Automated Vulnerability Repair

    [https://arxiv.org/abs/2611.40698](https://arxiv.org/abs/2611.40698)

    提出GraphT5——一个同时读取源代码与漏洞依赖图双视图、并通过门控双交叉注意力融合两种模态的图增强Transformer，在自动化漏洞修复任务上相比现有最佳方法在精确匹配指标上平均相对提升17.1%。

    

    许多漏洞需要对由控制流和数据流依赖关系连接的、非连续的代码区域进行编辑，而词元序列难以很好地表达这些依赖关系。在对24种源代码级方法的比较中，那些利用代码结构的方法要么将其序列化为词元，要么用其引导注意力，要么用其选择提示内容，没有任何一种方法将图本身传递给修复模型。我们提出了GraphT5，一个用于自动化漏洞修复的图增强Transformer。GraphT5读取漏洞函数的两个视图：其源代码和漏洞依赖图，后者是代码属性图中保留与修复相关依赖关系的一个切片。以CodeT5初始化的文本编码器和VDG编码器通过门控双交叉注意力机制向解码器提供信息。我们在来自三个数据集的2,411个C/C++测试样本上评估了GraphT5，其在精确匹配指标上相比VulMaster平均相对提升17.1%，在BLEU-4上提升19.6%，在另一指标上提升8.1%。

    arXiv:2611.40698v1 Announce Type: new  Abstract: Many vulnerabilities require edits in non-contiguous code regions that are connected by control- and data-flow dependencies. Token sequences represent these dependencies poorly. In a comparison of 24 source-level approaches, those that use code structure serialize it into tokens, use it to guide attention, or use it to select prompt content. None passes the graph itself to the repair model. We present GraphT5, a graph-augmented Transformer for Automated Vulnerability Repair. GraphT5 reads two views of a vulnerable function: its source code and a Vulnerability Dependence Graph (VDG), a slice of the Code Property Graph that keeps the dependencies relevant to repair. A CodeT5-initialized text encoder and a VDG encoder feed a decoder with gated dual cross-attention. We evaluate GraphT5 on 2,411 C/C++ test samples from three datasets. It outperforms VulMaster by an average relative improvement of 17.1% in Exact Match, 19.6% in BLEU-4, and 8.1
    
[^18]: 开源软件中智能体包管理器（APM）的早期采用、使用与维护

    Early Adoption, Use, and Maintenance of the Agent Package Manager in Open-Source Software

    [https://arxiv.org/abs/2611.40659](https://arxiv.org/abs/2611.40659)

    本文首次对智能体包管理器（APM）开展实证研究，通过分析126个GitHub仓库发现APM主要是对现有智能体配置的补充而非替代，形成了包管理与手动维护资源共同演进的混合生态系统。

    

    智能体包管理器（APM）是一种新兴的面向AI智能体资源的依赖管理系统，使开发者能够通过声明式清单来打包、分发和复用智能体配置。尽管人们对可复用智能体资源的兴趣日益增长，但目前对于基于包的资源管理在实践中如何被采用知之甚少。我们提出了首个关于APM的实证研究，分析了126个GitHub仓库。我们考察了开发者如何配置APM、它如何被引入现有项目，以及它与手动维护的智能体资源之间的交互方式。我们的发现表明，APM主要是对现有配置的补充而非替代，由此形成了包管理资源与手动维护资源共同演进的混合生态系统。这些早期观察为AI智能体资源的基于包的管理提供了首次实证刻画，并为未来研究奠定了基础。

    arXiv:2611.40659v1 Announce Type: new  Abstract: The Agent Package Manager (APM) is an emerging dependency management system for AI agent resources, enabling developers to package, distribute, and reuse agent configurations through declarative manifests. Despite growing interest in reusable agent resources, little is known about how package-based management of these resources is adopted in practice. We present the first empirical study of APM, analyzing 126 GitHub repositories. We examine how developers configure APM, how it is introduced into existing projects, and how it interacts with manually maintained agent resources. Our findings suggest that APM primarily complements rather than replaces existing configurations, resulting in hybrid ecosystems where package-managed and manually maintained resources evolve together. These early observations provide the first empirical characterization of package-based management for AI agent resources and establish a foundation for future researc
    
[^19]: BTAE：基于确定性知识图谱与四维认知治理的自底向上可追溯智能体工程

    BTAE: Bottom-Up Traceable Agentic Engineering via Deterministic Knowledge Graphs and Four-Dimensional Epistemic Governance

    [https://arxiv.org/abs/2611.40640](https://arxiv.org/abs/2611.40640)

    该论文提出BTAE框架，通过为每个工程实体维护设计批准、实现映射、验证执行与可废止有效性的四维认知状态，结合确定性知识图谱与工程协议引擎，实现多轮编辑下仓库级软件演化的可验证追溯治理。

    

    自主编码智能体加速了局部补丁的合成，然而要在多轮编辑中维持仓库级的软件演化，需要保持规约、架构边界、源代码符号与测试执行之间可验证的关联。现有的脚手架框架将自我报告的元数据、静态文件检查和历史测试结果与当前有效的证据混为一谈，导致过期的测试运行、隐性的架构漂移、风险自降级以及未经验证的宿主声明能够通过完成门控，同时污染智能体的上下文。我们通过为每个逻辑工程实体跟踪一个四维认知状态——设计批准、实现映射、验证执行以及基于ATMS切片的可废止有效性——将结构性事实与治理权威解耦，并提出自底向上可追溯智能体工程及其工程协议引擎（EPE），将原子的目录-Merkle工程知识图谱……

    arXiv:2611.40640v1 Announce Type: cross  Abstract: Autonomous coding agents accelerate localized patch synthesis, yet sustaining repository-level software evolution across multi-turn edits requires preserving verifiable links among specifications, architectural boundaries, source symbols, and test executions. Existing scaffolds conflate self-reported metadata, static file checks, and historical test outcomes with currently valid evidence, letting stale test runs, silent architectural drift, risk self-downgrades, and unverified host claims pass completion gates while flooding agent contexts. We decouple structural facts from governance authority by tracking a four-dimensional epistemic state-design approval, implementation mapping, verification execution, and ATMS-sliced defeasible validity-for every logical engineering entity, and introduce Bottom-Up Traceable Agentic Engineering (BTAE) and its Engineering Protocol Engine (EPE), pairing an atomic Directory-Merkle Engineering Knowledge 
    
[^20]: 代码评审中的信息需求：智能体的执行轨迹能回答什么？

    Information Needs in Code Review: What Can an Agent's Trajectory Answer?

    [https://arxiv.org/abs/2611.40622](https://arxiv.org/abs/2611.40622)

    该论文通过将评审者的信息需求与智能体执行轨迹进行映射，提出了一种生成简短且可追溯的轨迹摘要方法，以弥补仅靠代码差异评审无法提供的关键信息，从而支持人类在智能体时代有效参与代码评审。

    

    编程智能体正在大规模地创建拉取请求（PR），其中许多在极少人工评审的情况下就被合并，但人类仍需对被合并的内容负责。当评审被跳过或完全交给智能体时，团队会失去PR在缺陷检测之外所提供的价值：对代码的理解、决策依据和知识传递。每个由智能体编写的PR背后都存在一条执行轨迹，记录了智能体阅读、修改、运行和放弃的内容。传统的评审界面仅展示代码差异（diff）和智能体自己的描述。虽然原始轨迹对于代码评审中的实际使用来说往往过于冗长，但应将其转化为上下文信息，以支持人类的可读性和参与度。本研究通过将先前代码评审文献中评审者的信息需求进行映射，识别出轨迹能够提供而仅凭diff无法提供的信息。基于这一映射，我们提出了一种生成简短提取式摘要的方法，其中每一项内容都可追溯到其对应的轨迹步骤。

    arXiv:2611.40622v1 Announce Type: cross  Abstract: Coding agents open pull requests (PRs) at scale, and many are merged with minimal human review, yet people remain accountable for what gets merged. When review is skipped or left to agents, teams lose what PRs provide beyond defect detection: understanding, rationale, and knowledge transfer. Behind each agent-authored PR lies an execution trajectory recording what the agent read, changed, ran, and abandoned. Conventional review surfaces only the diff and the agent's own description. While raw trajectories are often too long for practical use during code review, they should be converted into context to support human readability and engagement. By mapping reviewer information needs from prior code-review literature to identify what information a trajectory can supply and a diff alone cannot. Using this mapping, we propose a method to create short, extracted summaries in which each item is traceable to its corresponding trajectory steps. 
    
[^21]: 理解自动化GPU内核优化中容差阈值的影响

    Understanding the Impact of Tolerance Threshold in Automated GPU Kernel Optimization

    [https://arxiv.org/abs/2611.40607](https://arxiv.org/abs/2611.40607)

    研究发现GPU内核优化中差分测试所接受的容差范围内的输出差异可能严重影响模型推理行为，在2,739次真实内核替换评估中55.28%产生输出变化，最严重情况下模型在MMLU上的精度下降超过50%。

    

    GPU内核优化日益由标准化基准测试和自主内核代理驱动。为了评估正确性，这些基准测试和代理通常采用差分测试，当优化后的内核输出与参考输出之间的偏差保持在预定义的容差阈值内时，就接受该优化内核。然而，这些测试所接受的差异如何影响模型在推理过程中的行为，目前仍然知之甚少。在本文中，我们通过真实的内核替换和受控扰动来研究这一问题。我们首先将来自CUDA-L1和KernelBench排行榜的1,160个已发布的优化内核实现集成到三种数值精度的13个真实世界模型中。在2,739次替换评估中，55.28%的评估产生了至少一次输出变化。尽管精度变化通常较小，但有11次评估导致了超过50%的精度下降。在最严重的情况下，Gemma-4-E4B在MMLU上的精度大幅下降。

    arXiv:2611.40607v1 Announce Type: new  Abstract: GPU kernel optimization is increasingly driven by standardized benchmarks and autonomous kernel agents. To assess correctness, these benchmarks and agents commonly use differential testing, accepting an optimized kernel when its outputs remain within a predefined tolerance threshold of the reference outputs. However, how discrepancies accepted by these tests affect model behavior during inference remains poorly understood. In this paper, we investigate this question through real kernel replacements and controlled perturbations. We first integrate 1,160 published optimized kernel implementations from CUDA-L1 and the KernelBench leaderboard into 13 real-world models across three numerical precisions. Across 2,739 replacement evaluations, 55.28% produce at least one output change. Although accuracy changes are usually small, 11 evaluations incur accuracy drops greater than 50%. In the most severe case, Gemma-4-E4B's accuracy on MMLU falls f
    
[^22]: 类型化决策概率可能悄然失效

    Typed Decision Probabilities Can Fail Silently

    [https://arxiv.org/abs/2611.40528](https://arxiv.org/abs/2611.40528)

    论文通过在 13 个系统、合成任务和 ChaosNLI 人类判断上的测试，揭示了类型化决策 API 所依赖的三大可靠性假设都会在某些系统上悄然失效，证明在一个环境中测得的概率可靠性无法可靠地迁移到新任务或新环境中。

    

    类型化决策 API 使程序能够向语言模型提出是非题（布尔类型）或选择题（Choice 类型），并获得每个答案的概率，开发者通过设定阈值来做出决策。这样做的开发者可能依赖三个假设：基于这些概率做出的决策优于忽略输入而直接使用基础比率；一旦测量确定，更准确的问题类型在新任务、新模型版本和新运行中仍保持更高的准确性；在已知答案的测试问题上有效的检查或修复方法，在开发者自己的任务上也同样有效。我们探究在一个环境中测得的可靠性是否会延续到下一个环境，在 13 个已发布的系统上、在正确概率已知的合成任务上以及在来自 ChaosNLI 的人类判断上对每个假设进行测试。结果表明，每个假设在某些系统上都会失效。在主要的合成任务上，对于 13 个系统中的 3 个（其中一个是托管服务），无论使用哪种问题类型，决策……

    arXiv:2611.40528v1 Announce Type: cross  Abstract: Typed decision APIs let a program ask a language model a yes/no question (a Boolean) or a multiple-choice question (a Choice) and get back a probability for each answer, which developers threshold to make decisions. A developer who does this may rely on three assumptions: acting on these probabilities beats ignoring the input and using the base rate; once measured, the more accurate question type stays the more accurate one on a new task, model version and run; and a check or fix that works on test questions with known answers also works on the developer's own task. We ask whether reliability measured in one setting carries over to the next, testing each assumption on 13 released systems, on synthetic tasks where the correct probability is known and on human judgments from ChaosNLI. Each assumption fails on some systems. On the main synthetic tasks, for 3 of the 13 systems, one of them a hosted service, decisions from either question t
    
[^23]: Code2Figure：从研究代码生成忠实于实现且可控的方法图

    Code2Figure: Generating Implementation-Faithful and Controllable Method Figures from Research Code

    [https://arxiv.org/abs/2611.40508](https://arxiv.org/abs/2611.40508)

    Code2Figure通过以源代码为基础的图表层次结构，从研究代码库自动生成忠实于代码实现且范围可控的科学方法图，并建立了包含550篇论文与3,300次受控代码修改的基准Code2FigureBench来评估实现忠实性与可控性。

    

    随着编码智能体快速生成和编辑研究实现代码，研究者对自己方法的把握正日益丧失。方法图可以恢复这种把握，但现有的科学图表生成方法仅减少人工工作量，而未使图表与代码保持一致；软件结构可视化虽然能从代码绘制设计图，却不以科学可读性为组织目标。为同时解决这两个问题，我们提出了Code2Figure，它通过一种“图表图”——一种以源代码为基础、并可选地结合论文文本信息的科学组件与关系的层次结构——从研究代码库中生成方法图。我们还推出了Code2FigureBench，这是一个基于550篇已发表论文构建的基准。由于31.5%的作者自制图表与公开代码相矛盾，该基准避免将作者图表视为科学真值，而是在3,300次受控代码修改下测量实现忠实性，并通过代码测量范围可控性……

    arXiv:2611.40508v1 Announce Type: cross  Abstract: As coding agents rapidly generate and edit research implementations, researchers increasingly lose their grasp of their own methods. Method figures can restore this grasp, but scientific figure generation reduces manual effort without aligning figures with the code, and software structure visualization draws design diagrams from the code without organizing them for scientific readability. To address both, we introduce Code2Figure, which generates method figures from research repositories via a figure graph, a hierarchy of scientific components and relations grounded in the source code and optionally informed by paper text. We also introduce Code2FigureBench, a benchmark of 550 published papers. Since 31.5\% of author-created figures contradict the released code, the benchmark avoids treating them as scientific ground truth, measuring implementation faithfulness under 3,300 controlled code modifications, scope controllability using code
    
[^24]: 探索将测试生成与测试放大相结合用于回归测试

    Exploring the Combination of Test Generation and Test Amplification for Regression Testing

    [https://arxiv.org/abs/2611.40445](https://arxiv.org/abs/2611.40445)

    本文首次开展了将测试生成工具EvoSuite与测试放大工具DSpot相结合用于回归测试的初步实证研究，并以变异分数为主要指标评估其有效性。

    

    回归测试在软件工程中扮演着至关重要的角色，它确保代码修改不会给之前稳定的系统引入缺陷。然而，随着软件项目在规模和复杂性上的不断发展，执行完整的回归测试套件的成本变得越来越高。为了缓解这一挑战，研究界探索了多种策略，包括测试用例生成和测试用例放大，这两者都旨在提高覆盖率和故障检测效率。虽然这些策略各自都得到了广泛的研究，但本文报告了关于将测试用例生成与测试用例放大相结合的有效性的首次初步实证研究。我们评估了EvoSuite（生成）和DSpot（放大）作为这两种策略的代表，分别单独使用和组合使用，并以变异分数作为主要评估指标。初步结果表明，两种方法的结合……

    arXiv:2611.40445v1 Announce Type: new  Abstract: Regression testing plays a crucial role in software engineering by ensuring that code modifications do not introduce defects into previously stable systems. However, as software projects evolve in scale and complexity, executing the full regression test suite becomes increasingly costly. To mitigate this challenge, the research community has explored diverse strategies, including test case generation and test case amplification, both of which aim to improve coverage and fault detection efficiency. While each of these strategies has been widely investigated, in this paper we report a first preliminary empirical study on the effectiveness of combining test case generation and test case amplification. We evaluate EvoSuite (generation) and DSpot (amplification) as representatives of these strategies, both individually and in combination, using mutation score as the primary metric. Preliminary results indicate that the combination of the two 
    
[^25]: 从代码到架构：Kotlin架构模式推断中的职责分析与依赖图

    From Code to Architecture: Responsibility Analysis and Dependency Graphs in the Inference of Architectural Patterns in Kotlin

    [https://arxiv.org/abs/2611.40417](https://arxiv.org/abs/2611.40417)

    该论文提出了一种结合静态代码分析、类职责启发式识别和依赖图构建的自动化流水线，能够直接从Kotlin源代码中识别MVVM、MVP、MVC、MVI和VIPER等架构模式。

    

    理解软件架构对于软件的维护和演化至关重要。然而，架构决策往往缺乏文档记录或已经过时，这迫使开发者不得不直接从源代码中推断架构结构。由于命名不一致、代码质量参差不齐、架构侵蚀、混合风格以及缺乏系统化的识别方法，这项任务充满挑战。在本工作中，我们提出了一种自动化流水线，用于直接从Kotlin源代码推断架构模式。该方法结合了静态代码分析、类职责的启发式识别以及依赖图构建，以捕获单个组件的角色以及组件之间的结构关系。基于这种表示，该流水线能够识别出MVVM、MVP、MVC、MVI和VIPER等架构模式。为了评估所提方法的有效性，我们开展了一项实证研究

    arXiv:2611.40417v1 Announce Type: new  Abstract: Understanding software architecture is essential for maintenance and evolution. However, architectural decisions are often undocumented or outdated, forcing developers to infer architectural structures directly from source code. This task is challenging due to inconsistent naming, variable code quality, architectural erosion, hybrid styles, and the lack of systematic identification methods. In this work, we propose an automated pipeline to infer architectural patterns directly from Kotlin source code. The approach combines static code analysis, heuristic identification of class responsibilities, and dependency graph construction to capture both the roles of individual components and the structural relationships between them. Based on this representation, the pipeline is able to identify architectural patterns such as MVVM, MVP, MVC, MVI, and VIPER. To evaluate the effectiveness of the proposed approach, we conducted an empirical study us
    
[^26]: 一切皆是提交：git-harness——一个基于 Git 原生的编码智能体框架

    Everything Is a Commit: git-harness, a Git-Native Coding Agent Harness

    [https://arxiv.org/abs/2611.40368](https://arxiv.org/abs/2611.40368)

    git-harness 是一个直接构建在 Git 对象模型之上的零依赖开源编码智能体框架，它将每一轮对话、工作区快照和子智能体分支都表示为不可变的 Git 提交，从而实现原子化的对话与代码回退、仅追加的提示前缀和精确的历史召回，并在 Terminal-Bench v2.1 上取得了与现有最先进框架相当的性能。

    

    生产级编码智能体框架通常会重新发明版本控制的五个子集：会话树、文件快照、上下文压缩、子智能体工作树以及记忆文件夹。由于这些子系统存在于彼此分离的日志和可变目录中，回退文件会导致对话历史不同步，而重写前缀会使 KV 缓存失效。我们提出了 git-harness，一个开源、零依赖的编码智能体框架，它直接构建在 Git 的对象模型和底层命令之上。每一轮对话、工作区快照、卸载的工具输出以及子智能体分支都会成为隔离命名空间中不可变的 Git 对象，因此宿主仓库保持不受影响。这一单一存储提供了原子化的对话与代码回退、仅追加的提示前缀、对压缩历史的精确召回，以及基于单文件 Git bundle 的可复现性。在包含 89 个任务的 Terminal-Bench v2.1 测试中，git-harness 的表现与 Pi 相当（79/89 对 76/89，p = 0.549），运行速度为 68.5……

    arXiv:2611.40368v1 Announce Type: new  Abstract: Production coding agent harnesses routinely reinvent five subsets of version control: session trees, file snapshots, context compaction, subagent worktrees, and memory folders. Because these subsystems live in separate logs and mutable directories, rewinding files desynchronizes conversation history and rewriting prefixes invalidates KV-caches. We present git-harness, an open-source, zero-dependency coding agent harness that builds directly on Git's object model and plumbing. Every turn, workspace snapshot, offloaded tool output, and subagent branch becomes an immutable Git object in an isolated namespace, so the host repository stays untouched. This single store provides atomic conversation-and-code rewind, append-only prompt prefixes, exact recall of compacted history, and single-file Git bundle reproducibility. On the 89-task Terminal-Bench v2.1 sweep, git-harness matches Pi ($79/89$ vs.\ $76/89$, $p = 0.549$), runs at $68.5\,\mathrm{
    
[^27]: SheetCraft：面向执行引导的电子表格推理与构建的代码智能体微调

    SheetCraft: Fine-Tuning Code Agents for Execution-Guided Spreadsheet Reasoning and Construction

    [https://arxiv.org/abs/2611.40353](https://arxiv.org/abs/2611.40353)

    本文提出SheetCraft框架，通过结合编译反馈、沙箱执行和工件级评判，并利用真实场景提炼的多轮代码智能体轨迹数据进行训练，使代码智能体能够完成执行引导的电子表格推理与构建任务。

    

    电子表格是操作数据管理的常见界面，但构建真实的电子表格工件需要在表格、字段、公式、视图、仪表盘、工作流和权限之间进行协调编辑。我们将该问题研究为一种执行引导的代码智能体任务。给定一个自然语言请求和一个初始电子表格基础，智能体必须生成可执行的操作，将该基础转换为持久化的目标工件。这一设定不同于表格问答和一次性代码生成，因为其正确性取决于状态转换、跨组件一致性以及从具体执行失败中进行修复的能力。我们提出了SheetCraft，一个用于电子表格代码智能体的训练与评估框架，它结合了编译反馈、沙箱执行和工件级评判。SheetCraft基于从真实使用场景中提炼的工具使用问答数据和多轮代码智能体轨迹进行训练。

    arXiv:2611.40353v1 Announce Type: cross  Abstract: Spreadsheets are a common interface for operational data management, but building realistic spreadsheet artifacts requires coordinated edits across tables, fields, formulas, views, dashboards, workflows, and permissions. We study this problem as an execution-guided code-agent task. Given a natural-language request and an initial spreadsheet base, the agent must generate executable actions that transform the base into a persistent target artifact. This setting is different from table question answering and one-shot code generation because correctness depends on state transitions, cross-component consistency, and repair from concrete execution failures. We present SheetCraft, a training and evaluation framework for spreadsheet code agents that combines compilation feedback, sandbox execution, and artifact-level judging. SheetCraft trains on distilled tool-use QA data and multi-turn code-agent trajectories derived from real usage scenario
    
[^28]: 脚手架、填充、验证：集成管道智能体生成的工业实践报告

    Scaffold, Fill, Verify: An Industrial Experience Report on Agentic Generation of Integration Pipelines

    [https://arxiv.org/abs/2611.40322](https://arxiv.org/abs/2611.40322)

    将“单智能体整体编写加循环修复”的管道生成设计改为“强模型搭建控制流骨架、小模型并行填充步骤、验证器定向路由纠错”的脚手架式方案，在生产环境中使集成管道生成成本降低49.3%至74.2%且构建速度更快。

    

    可执行工件的智能体生成器的一种常见设计，是让单个智能体编写整个工件，然后循环进行验证、测试和修复。我们报告了在企业集成平台的生产管道构建器中替换这一设计的经验，该平台的管道采用专有的基于JSON的领域特定语言编写。在取代原设计的脚手架式构建器中，由一次强模型调用规划控制流骨架，再由确定性流程修正其结构；随后由小模型调用并行填充各个步骤；平台验证器以及真实引擎中的模拟执行共同驱动一个纠错循环，将每个错误路由到导致该错误的具体步骤。我们在相隔三周的两次活动中对两种构建器进行了比较，两次均采用同一验收标准。在两次活动中，脚手架式构建器成本更低、构建更快；在开发期间使用的案例上，其单案例成本在第一次活动中降低了49.3%，在第二次活动中降低了74.2%……

    arXiv:2611.40322v1 Announce Type: cross  Abstract: A common design for agentic generators of executable artifacts lets one agent write the whole artifact and then loop over validation, testing and repair. We report on replacing that design in the production pipeline builder of an enterprise integration platform, whose pipelines are written in a proprietary JSON-based domain-specific language. In the scaffolded builder that replaced it, one strong-model call plans the control-flow skeleton, and deterministic passes fix its shape. Small-model calls then fill each step in parallel. The platform validator and a mocked execution in the real engine drive a correction loop that routes each error to the step that caused it. We compared the two builders in two campaigns three weeks apart, with one acceptance criterion for both. In both campaigns the scaffolded builder cost less and built faster; on cases used during development its cost per case was 49.3% lower in the first campaign and 74.2% l
    
[^29]: DUPLEX：一种用于受监控与分阶段仓库级代码修复的双平面架构

    DUPLEX: A Dual-Plane Architecture for Monitored and Staged Repo-Level Code Repair

    [https://arxiv.org/abs/2611.40186](https://arxiv.org/abs/2611.40186)

    提出双平面架构的仓库级修复智能体DUPLEX，通过监控平面的停滞检测与上下文回退机制及工作平面的分阶段独立修复，使开源模型在SWE-bench Verified上的修复准确率提升10.0%。

    

    大语言模型（LLM）驱动智能体的最新进展显著提升了软件修复的自动化水平。尽管最先进的LLM取得了出色的成果，主流LLM虽然成本更低，但由于可控性有限且长期进程管理能力较弱，在仓库级修复任务中往往表现不佳。我们提出了DUPLEX，一个端到端的仓库级修复智能体，采用双平面架构：监控平面负责停滞检测与上下文回退，工作平面则在独立上下文和受控通信下执行分阶段修复。在SWE-bench Verified基准上，DUPLEX使开源模型的修复准确率相比基线方法提升了10.0%。这些结果表明，智能体架构能够在不同规模的开源模型上显著提升仓库级修复性能。

    arXiv:2611.40186v1 Announce Type: new  Abstract: Recent advances in large language model (LLM)-driven agents have significantly improved software repair automation. While state-of-the-art LLMs achieve strong results, mainstream LLMs are more affordable but often struggle with repo-level repair due to limited controllability and weak long-horizon progress management. We introduce \textsc{DUPLEX}, an end-to-end repo-level repair agent with a two-plane architecture: a Monitor Plane for stagnation detection and context backoff, and a Worker Plane for staged repair under independent contexts with controlled communication. On SWE-bench Verified, \textsc{DUPLEX} improves repair accuracy by 10.0\% over baseline methods with open-source models. These results demonstrate that agent architecture can substantially improve repo-level repair performance across open-source models of different scales.
    
[^30]: 截图并非状态：面向GUI代理的事务性验证与编译

    Screenshots Are Not State: Transactional Verification and Compilation for GUI Agents

    [https://arxiv.org/abs/2611.39728](https://arxiv.org/abs/2611.39728)

    提出CommitJIT运行时包装器，将GUI代理的验证从每个视觉步骤转移到状态变更和策略边界，通过预写saga日志、分级视觉验证和重放编译解决多步骤企业任务的静默失败问题。

    

    GUI代理在多步骤企业任务中仍然会静默失败：当表单从未提交、遗漏了必需的标签页或文件、崩溃后记录被重复创建、或违反了策略时，它们却报告任务已完成。在每一步之前添加视觉-语言批评器会因两个结构性原因而适得其反：较小的每步误报率会随任务步数的增加呈指数级累积，而且单个活动窗格的截图无法观察到屏幕外的标签页、已关闭的文件夹、后台文件或崩溃前已提交的先前写入。我们提出了CommitJIT，这是一个运行时包装器，将验证从每个视觉步骤转移到状态变更和策略边界处（K << T）。CommitJIT结合了快速的确定性提交前溯源、策略检查与预写saga日志记录、采用浏览器规范化本地4B视觉检查及与场景匹配的校准的分级事后写入验证阶梯，以及经过验证的重放编译，可在UI升级后进行修复。

    arXiv:2611.39728v1 Announce Type: new  Abstract: GUI agents still fail silently on multi-step enterprise tasks, reporting completion when a form was never submitted, a required tab or file was missed, a record was duplicated after a crash, or a policy was violated. Adding a vision-language critic before every step backfires for two structural reasons: small per-step false-positive rates compound exponentially with horizon length, and a single active-pane screenshot cannot observe off-screen tabs, closed folders, background files, or prior writes committed before a crash. We introduce CommitJIT, a runtime wrapper that moves verification from every visual step to state-mutating and policy boundaries (K << T). CommitJIT combines fast deterministic before-commit provenance, policy, and write-ahead saga logging with a graded post-write verification ladder, chrome-normalized local 4B visual checks with regime-matched calibration, and verified replay compilation that repairs across UI upgrade
    
[^31]: CSBench：评估计算机科学领域的项目级系统构建能力

    CSBench: Evaluating Project-Level System Construction in Computer Science

    [https://arxiv.org/abs/2611.39717](https://arxiv.org/abs/2611.39717)

    CSBench是一个评估LLM编码智能体在计算机科学核心领域（如操作系统、编译器、数据库）项目级系统构建能力的基准，包含100个容器化专家精选任务，评估发现最强模型在系统类任务上仅获34.78%（远低于机器学习任务的94.44%），揭示了智能体在系统推理与构建知识上的持续短板。

    

    尽管基于大语言模型（LLM）的编码智能体已发展到仓库级工程水平，现有基准测试主要聚焦于软件维护，忽视了系统构建这一基础能力。我们提出了CSBench，这是一个评估跨核心计算机科学领域（如操作系统、编译器、数据库）的项目级“规格说明到代码”实现能力的基准。CSBench包含100个由专家从顶尖大学课程作业中精心挑选的任务，并在容器化环境中运行。对9个最先进的LLM的评估显示出显著的性能差距：即使是最强的模型GPT-5.2，在机器学习任务上达到94.44%，但在广泛的系统类别上仅获得34.78%。我们的分析凸显了系统推理和构建知识方面持续存在的挑战：智能体往往在完成所有要求之前就停止工作，或无法利用执行反馈来识别并修复底层问题。这些发现使CSBench成为评估智能体系统构建能力的测试平台。

    arXiv:2611.39717v1 Announce Type: new  Abstract: While LLM-based coding agents have advanced to repository-scale engineering, existing benchmarks predominantly focus on software maintenance, overlooking the foundational capability of system construction. We introduce CSBench, a benchmark evaluating project-level Spec-to-Code implementation across core computer science domains (e.g., OS, compilers, databases). CSBench features 100 expert-curated tasks from top-tier university assignments within containerized environments. Evaluating 9 state-of-the-art LLMs reveals a stark performance disparity: even the strongest model, GPT-5.2, achieves 94.44% on Machine Learning tasks but only 34.78% on the broad System category. Our analysis highlights persistent challenges in systemic reasoning and construction knowledge. Agents often stop before completing all requirements or fail to use execution feedback to identify and fix underlying problems. These findings motivate CSBench as a testbed for eva
    
[^32]: GameSWE：在实时游戏运行时中评估编程智能体

    GameSWE: Evaluating Coding Agents in Live Game Runtimes

    [https://arxiv.org/abs/2611.39516](https://arxiv.org/abs/2611.39516)

    GameSWE 首次提出在真实游戏运行时中（而非仅依赖仓库自身测试）评估编程智能体的基准，涵盖 12 款游戏、5 种语言的 150 个模组修复与构建任务，结果显示最佳智能体也仅能解决 69.0% 的任务，且在不同游戏间表现差异巨大。

    

    编程智能体越来越多地在仓库级任务上进行评估，其更改由仓库自身的测试来判定。然而，许多软件实际运行在实时宿主程序之中，其正确性取决于运行时状态、生命周期事件以及随其一同加载的第三方组件。我们提出了 GameSWE，这是一个包含 150 个修复与构建任务的基准，这些任务基于 5 种编程语言、12 款热门游戏的开源模组构建。每个提交都会被编译，与其依赖的锁定版本第三方模组一同加载进真实游戏或其专用服务器中，并通过在实时运行时中执行的 fail-to-pass（由失败转为通过）与 pass-to-pass（保持通过）测试进行评判，全程不使用模拟或 LLM 评审。在七个前沿及开放权重模型中，表现最好的智能体解决了 69.0% 的任务，而三个模型则停留在 25.0% 或以下；即便是最优秀的智能体，其在不同游戏上的解决率也在 40.0% 至 93.3% 之间波动。我们的分析显示，70.0% 的未解决尝试以智能体……（原文在此处截断）

    arXiv:2611.39516v1 Announce Type: new  Abstract: Coding agents are increasingly evaluated on repository-level tasks, where a change is judged by the repository's own tests. Yet much software runs inside a live host program, where correctness depends on runtime state, lifecycle events, and third-party components loaded alongside it. We introduce GameSWE, a benchmark of 150 repair and construction tasks built from open-source mods for 12 popular games across five programming languages. Each submission is compiled, loaded into the real game or its dedicated server together with the pinned third-party mods it depends on, and judged by fail-to-pass and pass-to-pass tests executed in the live runtime, without mocks or LLM judges. Across seven frontier and open-weight models, the best agent resolves 69.0% of tasks while three models remain at or below 25.0%, and even the best agent's per-game rate ranges from 40.0% to 93.3%. Our analysis shows that 70.0% of unresolved attempts end with the ag
    
[^33]: 解法还是骨架？代码语言模型中的分布对齐与模式切换

    Solution or Skeleton? Distributional Alignment and Mode Switching in Code Language Models

    [https://arxiv.org/abs/2611.39436](https://arxiv.org/abs/2611.39436)

    该论文发现代码语言模型会依据周围文档的体裁线索（如相邻函数的存根形式甚至文件路径中的单个词）来决定是补全真实代码还是输出延迟占位符（如pass），揭示了这一模式切换背后的分布式电路机制，并提出表示层面的干预方法来控制该行为。

    

    一个带有文档字符串和空函数体的Python函数签名，既可以开启一个解题文件，也可以是一个练习骨架文件。我们展示了代码语言模型会根据周围文档来解决这种歧义：当文档看起来像骨架时，模型会输出一个“延迟占位符”——\ph{}、`pass` 或 `raise NotImplementedError`——而不是实际代码。在24个开源模型中，相邻的函数可以决定这一选择：模型会精确复制其存根形式，而不是替换成另一种形式。当没有可复制的内容时，文件级文本充当体裁线索，仅仅改变路径中的一个词就会在全部23个可比较的模型上提高延迟行为。在真实的GitHub文件中，模型以文件自身的频率跟随骨架邻居，但同样的线索会将真实代码上的错误延迟从0.5%提高到7.1%。机制分析定位到了一个后期的注释-代码决策点和一个分布式的读取器-写入器电路。基于这一结构，我们引入了表示层面的干预方法，

    arXiv:2611.39436v1 Announce Type: cross  Abstract: A Python signature with a docstring and an empty body can open a solution file or an exercise skeleton. We show that code language models resolve this ambiguity from the surrounding document and, when it resembles a skeleton, emit a \emph{deferral opener}---\ph{}, \code{pass}, or \code{raise NotImplementedError}---instead of code. Across 24 open models, a neighbouring function can decide the choice: models copy its exact stub form rather than substitute another. With nothing to copy, file-level text acts as a genre cue, and changing one word in a path raises deferral on every one of 23 comparable models. In real GitHub files, models follow skeleton neighbours at the files' own rate, but the same cue raises false deferral on real code from $0.5\%$ to $7.1\%$. Mechanistic analyses locate a late comment--code decision and a distributed reader--writer circuit. Building on this structure, we introduce representation-level interventions that
    
[^34]: 软件可靠性增长模型的可执行审计：有效性、拟合形状与推断的极限

    An Executable Audit of Software Reliability Growth Models: Validity, Fitted Shape, and Limits of Inference

    [https://arxiv.org/abs/2611.39425](https://arxiv.org/abs/2611.39425)

    本文提出针对软件可靠性增长模型的可执行审计框架，将数学有效性、拟合均值形状与总体形状支持三个论断层次解耦，并在无需预期数量输入的前提下从校验见证中认证拐点数量与方向，性能显著优于基线方法。

    

    软件可靠性增长模型（SRGM）可能在数学上是有效的，其拟合均值呈现某种特定形状，但仍然无法为总体形状的论断提供支持。我们提出了一种可执行的审计方法，在显式有限时间范围内，针对三个现有的SRGM速率函数族，将这三个论断层次分离开来。其中，记录验证路径依据可信上下文检查语义与出处义务；证书路径则在无需预期数量输入的情况下，从经过校验的见证材料中推导出拐点数量及其方向。证书路径认证了174个可接受的合成输入中的169个，并对其余5个予以弃权，且所有认证结果均与独立参考一致。在一个冻结的突变语料库上，该审计拒绝了全部840条被参考标注为数学不一致的记录（四个基线方法合计仅拒绝646条），但保留了424条变更字段完整性遗漏。校准结果表明，正确分类一条拟合曲线并不意味着由此得出的推断（摘要原文在此处截断）

    arXiv:2611.39425v1 Announce Type: new  Abstract: A software reliability growth model (SRGM) can be mathematically valid, have a fitted mean with a particular shape, and still leave the population shape unsupported. We present an executable audit that separates these three claim layers for three existing SRGM rate families on explicit finite horizons. A record-validation route checks semantic and provenance obligations against trusted context, and a certificate route derives inflection counts and orientations from checked witnesses without an expected-count input. The certificate route certifies 169 of 174 admissible synthetic inputs and abstains on five, with all certified results agreeing with an independent reference. On a frozen mutation corpus, the audit rejects all 840 reference-labeled mathematical-disagreement records (646 for four baselines combined) but retains 424 changed-field integrity misses. Calibration shows that correctly classifying a fitted curve does not make the inf
    
[^35]: SA-UML：在UML中建模集成式安全架构

    SA-UML: Modeling Integrated Security Architectures in UML

    [https://arxiv.org/abs/2611.39270](https://arxiv.org/abs/2611.39270)

    本文提出SA-UML这一UML扩展，通过构造型、标记值和约束将安全架构描述直接集成到整体软件架构描述中，案例研究与用户研究表明该方法可减少冗余与同步问题，且理解时间更短、实用性获得认可。

    

    将安全架构描述（SAD）与整体架构描述（AD）分开维护可能会引入冗余和同步问题。现有的安全建模方法通常只针对特定的安全方面、领域或分析任务，而非通过设计将SAD集成到AD中。本文提出了安全架构UML扩展（SA-UML），它能够在整体AD内建模集成式的SAD。SA-UML通过UML构造型、标记值和约束在整体架构描述中表示安全概念及其架构关系。我们通过一个案例研究对该方法进行了演示，对一个虚构的文档门户的结构视图和行为视图进行建模。一项探索性问卷研究（n = 27）考察了参与者如何解读预定义的组件图。记录显示，在SA-UML条件下页面级完成时间更短，且参与者认为该方法是有用的，而……

    arXiv:2611.39270v1 Announce Type: cross  Abstract: Maintaining a security architecture description (SAD) separately from the overall architecture description (AD) can introduce redundancies and synchronization problems. Existing security modeling approaches typically address specific security aspects, domains, or analysis tasks rather than integrating SADs into ADs by design. This paper presents the Security Architecture UML profile (SA-UML), which enables modeling integrated SADs within ADs. SA-UML represents security concepts and their architectural relationships through UML stereotypes, tagged values, and constraints within the overall AD. We demonstrate it in a case study modeling structural and behavioral views of a fictional document portal. An exploratory questionnaire study (n = 27) examines how participants interpret predefined component diagrams. Recorded page-level completion times were shorter in the SA-UML condition, and participants perceived the approach as useful, while
    
[^36]: Screen2Bench：从屏幕录制到忠实且可验证的计算机使用基准

    Screen2Bench: From Screen Recordings to Faithful and Verifiable Computer-Use Benchmarks

    [https://arxiv.org/abs/2611.39246](https://arxiv.org/abs/2611.39246)

    提出了Screen2Bench——一个基于Claude Code插件的多智能体编排器，能够从屏幕录制中自动重建交互式环境并生成带可执行验证器的评估任务，从而构建忠实且可验证的计算机使用基准。

    

    在真实环境中评估计算机使用智能体具有挑战性，尤其是在医疗保健领域，因为对专有应用程序的访问通常受到限制。屏幕录制为构建计算机使用基准提供了一种实用的替代方案，无需直接访问这些应用程序。我们提出了Screen2Bench，一个以Claude Code插件形式实现的多智能体编排器，它通过重建交互式环境并生成带有可执行验证器的评估任务，从屏幕录制中自动构建计算机使用基准。Screen2Bench协调多个专业化智能体来重建录制的界面、独立评估其保真度，并针对正确与错误的任务执行来验证任务验证器的有效性。为了系统地评估所生成基准的质量，我们使用多个指标评估环境保真度和任务质量，并引入了两个新度量：任务偏好，它评……（原文摘要在此处截断）

    arXiv:2611.39246v1 Announce Type: cross  Abstract: Evaluating computer-use agents in realistic environments is challenging, particularly in healthcare, where access to proprietary applications is often restricted. Screen recordings offer a practical alternative for constructing computer-use benchmarks without direct access to these applications. We present Screen2Bench, a multi-agent orchestrator implemented as a Claude Code plugin that automatically constructs computer-use benchmarks from screen recordings by reconstructing interactive environments and generating evaluation tasks with executable verifiers. Screen2Bench coordinates specialized agents to reconstruct recorded interfaces, independently assess their fidelity, and validate task verifiers against correct and incorrect task executions. To systematically assess the quality of the resulting benchmarks, we evaluate environment fidelity and task quality using multiple metrics and introduce two measures: task preference, which ass
    
[^37]: 解释和修复为LLM代码审查带来了什么？在经过审计基准上的复制研究

    What Do Explanations and Fixes Add to LLM Code Review? A Replication on Audited Benchmarks

    [https://arxiv.org/abs/2611.39209](https://arxiv.org/abs/2611.39209)

    本研究复制了“要求LLM解释并修复代码会增加对正确程序的误拒”这一实验，发现误拒率增幅（5.4个百分点）小于原始研究，并通过审计暴露了基准验证代码未调用断言及程序标签存在缺陷等问题。

    

    Jin 和 Chen 在《Automated Software Engineering》上报告称，要求语言模型解释并修复代码会导致它们拒绝更多本正确的程序。我们使用六个模型审查简短的 Python 和 Java 程序，复制了该研究。在经过审计的基准上，要求提供解释和修复相比仅给出判定会使错误拒绝率提高 5.4 个百分点，其 95% 置信区间包含了我们预先设定为具有实际重要意义的五点增幅。该增幅小于原始研究。使用原始评分方式，我们的审查者在“解释并修复”提示下拒绝了 20.3% 被标记为正确的程序，而我们根据原始结果计算的平均值为 60.7%。审计发现，已发布的验证代码从未调用 Mostly Basic Programming Problems 基准中的断言。随后的反例暴露了 79 个已通过标签审计的程序中存在缺陷。在敏感性分析中……（摘要原文在此处截断）

    arXiv:2611.39209v1 Announce Type: new  Abstract: Jin and Chen reported in Automated Software Engineering that asking language models to explain and fix code led them to reject substantially more correct programs. We replicated the study with six models reviewing short Python and Java programs. On the audited benchmarks, asking for an explanation and a fix raised false rejection by 5.4 percentage points over a verdict alone; its 95% interval includes the five-point increase we had specified as practically important. The increase was smaller than in the original study. Using the original scoring, our reviewers rejected 20.3% of programs labelled correct under the explain-and-fix prompt, compared with our average of 60.7% from the original results. The audit found that the released verification code never called the assertions in the Mostly Basic Programming Problems benchmark. Subsequent counterexamples exposed defects in 79 programs that had passed the label audit. In a sensitivity anal
    
[^38]: 修复模型上下文协议软件：修复模式、基准测试与智能体评估

    Repairing Model Context Protocol Software: Fix Patterns, Benchmark, and Agent Evaluation

    [https://arxiv.org/abs/2611.39113](https://arxiv.org/abs/2611.39113)

    本文基于221个真实修复案例归纳出MCP软件的10类修复组别与60种操作模式，并构建了包含60个真实修复任务的MCP-RepairBench基准，其MCP感知修复智能体借助评估器反馈在三次尝试内解决了41个任务。

    

    模型上下文协议（MCP）服务器将语言模型连接到外部工具和服务。已有研究刻画了MCP服务器在何处容易出错，但对于开发者如何修复它们，以及自动化系统能否很好地完成这些修复，人们知之甚少。我们分析了221个已验证修复的问题，并通过独立的开放编码和亲和图方法，将其中197个修复归类为10个修复组别和60种操作模式。修复通常中位数改变两个文件和59行代码。不同修复组别之间的补丁结构存在差异，但我们发现修复时机方面没有显著差异。基于另一组缺陷报告语料，我们构建了MCP-RepairBench，这是一个包含来自25个代码库的60个真实修复任务的基准，具有固定的缺陷版本与修复版本、行为评估器以及可复现的离线环境。一个具备评估器反馈的MCP感知修复智能体在首次尝试中解决了34个任务，在三次尝试内解决了41个任务，相比之下基线分别为18个和……（摘要在此处截断）

    arXiv:2611.39113v1 Announce Type: cross  Abstract: Model Context Protocol (MCP) servers connect language models to external tools and services. Prior work has characterized where MCP servers fail, but less is known about how developers repair them or how well automated systems can perform these repairs. We analyze 221 issues with verified fixes and classify 197 of those repairs into 10 repair groups and 60 action patterns using independent open coding and affinity diagramming. Fixes change a median of two files and 59 lines. Patch structure differs across repair groups, but we find no significant differences in repair timing. From a separate corpus of bug reports, we construct MCP-RepairBench, a benchmark of 60 real repair tasks from 25 repositories with pinned buggy and fixed revisions, behavioral evaluators, and reproducible offline environments. An MCP-aware repair agent with evaluator feedback resolves 34 tasks on the first attempt and 41 within three attempts, compared with 18 and
    
[^39]: 字符串插值对程序可读性与理解影响的实证研究

    An Empirical Study on the Impact of String Interpolation on Program Readability and Comprehension

    [https://arxiv.org/abs/2611.39048](https://arxiv.org/abs/2611.39048)

    通过314名参与者的随机对照实验发现，使用字符串插值完成任务的速度显著快于字符串拼接，尤其在复杂表达式场景下，表明插值有助于提升程序的可读性与理解效率。

    

    字面字符串插值使开发者能够在字符串中嵌入变量、表达式和函数调用（例如 f"Hello, {name}!"），从而减少对显式字符串拼接的需求。尽管字符串插值通常被认为比拼接更简洁、更具表现力，但其对程序可读性和理解的影响仍未得到充分研究。我们报告了一项采用被试内重复测量设计的随机对照实验，其中314名具有编程经验的参与者（主要通过某大学计算机科学系和LinkedIn招募）在两种条件下（拼接与插值）完成了随机化的编程任务。一个自主开发的工具自动记录了完成时间和回答正确性。参与者在拼接任务上花费的时间更长，尤其是在处理复杂表达式时。重复测量方差分析显示，任务类别对完成时间存在显著的主效应，F(1, 5026) = 92.35，p …

    arXiv:2611.39048v1 Announce Type: new  Abstract: Literal string interpolation lets developers embed variables, expressions, and function calls within strings (e.g., f"Hello, {name}!"), reducing the need for explicit concatenation. Although often considered more concise and expressive than concatenation, its effect on program readability and comprehension remains underexplored. We report a randomized controlled experiment with a within-subjects repeated-measures design in which 314 participants with prior programming experience, recruited mainly through a university computer science department and LinkedIn, completed randomized programming tasks under two conditions: concatenation and interpolation. A custom-built tool automatically recorded completion time and response correctness. Participants took longer on concatenation tasks, particularly for complex expressions. A repeated-measures ANOVA revealed a significant main effect of task category on completion time, F(1, 5026) = 92.35, p 
    
[^40]: 除软件之外的一切：稳定的行为保持、缺失的功能与整合的代价——一项探索性案例研究与实验

    Everything but the Software: Stable Retention, Missing Features and the Cost of Consolidation. An Exploratory Case Study and Experiment

    [https://arxiv.org/abs/2611.38898](https://arxiv.org/abs/2611.38898)

    该研究通过控制实验发现，多智能体依次开发的各功能行为大多能被稳定保留（315次运行中仅出现1次回归），但对代码进行整合所带来的测试覆盖率提升微乎其微（仅1.19个百分点），远低于预先设定的十个百分点目标。

    

    我花费数周时间与智能体反复细化需求，随后让我创建的一个协调者智能体管理一群负责研究、构建并验证产品代码的智能体。在五天内完成47个任务之后，各项检查全部通过，但我却无法登录系统。每个功能究竟为下一个功能留下了什么？我们在五个实验组中测试了三种模型，每个组合进行21次运行；每次运行需在接到一项被预先扣留的变更请求之前依次构建十个Python功能，并在每一步之后接受隐藏测试。先前功能的行为在很大程度上得到了保留：315次运行中仅有1次以未解决的回归问题告终；工作流重放显示，在626个可评估的数据包（每个数据包对应某一端点处的一次运行）中，未发现任何有据可查的功能损失。代码整合确实消除了复杂度热点，但其相对于更长会话的覆盖率增益仅为1.19个百分点（条件95%区间[0.10, 2.22]）；对照条件距离预设的十个百分点目标仅留有3.04个百分点的上限空间。主要的失败集中在……

    arXiv:2611.38898v1 Announce Type: new  Abstract: I spent weeks refining requirements with agents before asking a coordinator agent I had created to manage a "herd" of agents researching, building and verifying the product's code. After 47 completed issues in five days, checks were passing, but I could not sign in. What does each feature leave for the next one? We tested three models across five arms with 21 runs per cell, each building ten Python features before a withheld change request, with hidden tests after each step. Earlier behaviour was largely preserved: one of 315 runs ended with an open regression, and workflow replay found no witnessed losses in 626 evaluable packets, each representing one run at one endpoint. Consolidation removed complexity hotspots, but its coverage gain over longer sessions was 1.19 percentage points (conditional 95% interval [0.10, 2.22]); the controls left only a 3.04-point ceiling against the pre-specified ten-point target. The main failures concerne
    
[^41]: MockMaster：如何为你的朋友与服务自动生成 Mock（模拟）

    MockMaster: How to Automock Your Friends and Services

    [https://arxiv.org/abs/2611.38887](https://arxiv.org/abs/2611.38887)

    MockMaster 通过将 LLM 智能体与符号技术相结合，能够根据 API 规范自动为云 API 和基于服务的应用生成 Mock，从而免除开发者手工编写 Mock 的负担。

    

    现代云应用由通过 API 相互通信的独立组件构建而成。测试这些应用极具挑战性，因为其组件可能难以部署、归属于其他团队，或具有干扰测试的副作用。因此，开发者会借助 Mock（模拟）来模拟这类组件。然而，手工编写的 Mock 十分脆弱、维护成本高昂、容易出错，且通常只能覆盖一小部分可能的行为；依赖它们会让开发者陷入测试版的正则表达式著名格言：“我遇到了一个测试问题，于是写了一个 Mock，现在我有两个问题了。” 我们提出了 MockMaster，一个能够根据云 API 与基于服务的应用的 API 规范自动生成 Mock 的系统。MockMaster 将 LLM 智能体与符号技术相结合，免除了开发者手工实现 Mock 的需要。MockMaster 可以在重复执行测试的同时……（原文摘要在此处截断）

    arXiv:2611.38887v1 Announce Type: new  Abstract: Modern cloud applications are built from independent components that communicate over APIs. Testing these applications is challenging because their components may be difficult to deploy, be owned by other teams, or have test-disrupting side-effects. Developers therefore turn to mocks to simulate such components. Manually written mocks are, however, brittle, costly to maintain, prone to errors, and typically cover only a small fraction of possible behaviors; relying on them confronts developers with the testing version of the infamous regular-expression adage: "I had a testing problem, so I wrote a mock. Now I have two problems."   We present MockMaster, a system that automatically generates mocks for cloud APIs and service-based applications from their API specifications. MockMaster combines LLM agents with symbolic techniques, eliminating the need for developers to implement mocks by hand. MockMaster can repeatedly execute a test while 
    
[^42]: 缺陷定位中文件级命中掩盖了什么：路径、函数与修复

    What File-Level Hits Hide in Bug Localization: Paths, Functions, and Repair

    [https://arxiv.org/abs/2611.38872](https://arxiv.org/abs/2611.38872)

    该论文通过路径扰动实验揭示，文件级缺陷定位的成功往往依赖文件名等表面线索而非真实代码证据，这种虚幻的命中进一步导致函数定位失败并削弱下游自动修复效果。

    

    当缺陷定位器将包含参考变更的文件排在首位时，基准测试会记录一次成功。然而对于开发者或修复智能体而言，仅仅找到该文件仍留下许多未决问题：是什么证据驱动了这一选择、哪个函数需要修改，以及这能否导向一个有效的修复。本研究在保持问题报告、候选文件池和简短代码预览不变的前提下，仅改变显示路径——替换为不透明的标识符或来自无关仓库的看似合理的名称——从而将命名线索与代码使用区分开来。实验发现，使用和不使用代码预览训练的重排序器在原始路径上得分相近，但一旦文件名消失，两者表现便急剧分化；而且在代码仍然可见的情况下，看似合理的错误路径会误导依赖代码可见性的重排序器。对于搜索并打开完整文件的定位器，不透明路径同样导致分化：以路径为先的流水线崩溃，部分使用工具的系统性能急剧下降，而另一些则保持稳定。在下游任务中，文件级命中经常在名称与摘要模式下错过真正被修改的函数……

    arXiv:2611.38872v1 Announce Type: cross  Abstract: When a bug localizer ranks a reference-changed file first, benchmarks record a success. For a developer or repair agent, however, finding that file leaves open what evidence drove the choice, which function needs to change, and whether it leads to a working fix. Changing only displayed paths - to opaque identifiers or plausible names from unrelated repositories - while holding issue reports, candidate pools, and short code previews fixed separates naming cues from code use. Rerankers trained with and without code previews score alike on original paths yet diverge sharply once names vanish, and plausible wrong paths redirect code-visible rerankers while code stays in view. Localizers that search and open complete files also diverge under opaque paths: a path-first pipeline collapses and some tool-using systems drop sharply, whereas another holds steady. Downstream, file hits routinely miss the changed function under name-and-summary sco
    
[^43]: 基于数据流对齐与难负样本挖掘的GraphCodeBERT跨语言代码克隆检索

    GraphCodeBERT for Cross-Language Code Clone Retrieval through Data-Flow Alignment and Hard-Negative Mining

    [https://arxiv.org/abs/2611.38868](https://arxiv.org/abs/2611.38868)

    本文提出结合软数据流对齐与可靠性过滤难负样本挖掘的GraphCodeBERT改进方法，在Java、Python和Go的六种跨语言代码克隆检索设置中平均倒数排名达0.814，显著优于基线的0.731。

    

    本文提出了一种GraphCodeBERT的改进方法，将软数据流对齐与经过可靠性过滤的难负样本挖掘相结合。对齐组件在配对的实现之间比较变量依赖表示，而无需相同的标识符或图拓扑结构。挖掘组件排除已知的等价解，保留随机候选与困难候选的混合，并逐渐增加负样本的难度。一种可复现的评估设计将编程任务在训练、验证和测试之间进行分离，并涵盖涉及Java、Python和Go的六种有向检索设置。在这六种设置中，联合配置的平均倒数排名为0.814，而与之匹配的GraphCodeBERT基线为0.731。去除对齐组件会使该分数降至0.786，而用随机负样本替换过滤式挖掘则会使其降至0.772。该评估框架还涉及检索深度等因素。

    arXiv:2611.38868v1 Announce Type: new  Abstract: This paper proposes a GraphCodeBERT adaptation that combines soft data flow alignment with reliability filtered hard negative mining. The alignment component compares variable dependency representations across paired implementations without requiring identical identifiers or graph topology. The mining component excludes known equivalent solutions, retains a mixture of random and challenging candidates, and gradually increases negative difficulty. A reproducible evaluation design separates programming tasks across training, validation, and testing and covers six directed retrieval settings involving Java, Python, and Go. Across the six settings, the joint configuration has mean reciprocal rank 0.814, compared with 0.731 for a matched GraphCodeBERT baseline. Removing alignment reduces this score to 0.786, whereas replacing filtered mining with random negatives reduces it to 0.772. The evaluation framework also addresses retrieval depth, pe
    
[^44]: 快速决策，暗藏风险：从Jev及更广泛应用中测量System One模型应用的安全画像

    Fast Decisions, Hidden Risks: Measuring the Security Portrait of System One Model Applications from Jev and Beyond

    [https://arxiv.org/abs/2611.38709](https://arxiv.org/abs/2611.38709)

    本文首次对System One模型应用的安全漏洞进行系统性测量研究，通过分析523个应用中的1359个漏洞，在五个工作流阶段识别出17种漏洞类型和34种根本原因，并揭示其成因与缓解实践。

    

    System One模型是一类新兴的AI模型，它们以带有相关概率的类型化决策（而非自由文本）的形式，为软件应用提供快速、结构化的判断。自2026年9月Jev发布以来，开发者迅速采用System One模型来管控操作、路由请求和筛查内容。然而，安全故障已经出现，而这些模型集成到真实应用中所产生的漏洞仍然缺乏充分的理解。本文首次对System One模型应用中的安全漏洞开展了系统的测量研究，刻画了漏洞全景、揭示了深层原因，并考察了缓解实践。通过分析来自523个System One模型应用的1359个漏洞，我们在五个工作流阶段中识别出17种漏洞类型和34种不同的根本原因。（原文摘要在此处截断）

    arXiv:2611.38709v1 Announce Type: cross  Abstract: System One models are an emerging class of AI models that provide fast, structured judgments for software applications in the form of typed decisions with associated probabilities rather than free-form text. Since the release of Jev in September 2026, developers have rapidly adopted System One models to gate actions, route requests, and screen content. However, security failures have already been reported, and the vulnerabilities arising from the integration of these models into real-world applications remain poorly understood. In this paper, we present the first systematic measurement study of security vulnerabilities in System One model applications, characterizing the vulnerability landscape, uncovering underlying causes, and examining mitigation practices. Through an analysis of 1359 vulnerabilities from 523 System One model applications, we identify 17 vulnerability types and 34 distinct root causes across five workflow stages. Ou
    
[^45]: 成功率并非模型属性：用于VLA评估的受控诊断方法

    Success Rates Are Not Model Properties: Controlled Diagnostics for VLA Evaluation

    [https://arxiv.org/abs/2611.38676](https://arxiv.org/abs/2611.38676)

    该研究通过受控诊断证明，基准成功率并非VLA模型的内在属性——改变测试的初始状态、指令内容和执行区间这三个评测条件，会使不同模型的成功率产生巨大且不一致的变化。

    

    在标准操作基准测试上的成功率是比较视觉-语言-动作（VLA）模型的主要证据。但成功率并不是模型属性：它是在由基准测试或随模型一同发布的配置所固定的条件下测得的。我们证明，在保持模型不变的情况下改变其中三个条件，会使某些模型的成功率大幅变化，而对另一些模型影响甚微。这三个条件是：(1) 测试哪些初始状态；(2) 模型接收到的指令内容；(3) 模型在两次观测之间执行多少个预测动作（即执行区间）。(1) 关于初始状态：X-VLA和π₀.₅在相同执行区间下，在LIBERO-Object的标准初始状态上均达到约98%的成功率，但在这些状态之外的其他物体放置位置上，成功率分别仅为22.1%和89.5%，而另一个VLA模型在这些位置上却能取得很高的成功率。在对π₀.₅进行任务特定微调后，其在相同放置位置上的成功率……（原文摘要在此处截断）

    arXiv:2611.38676v1 Announce Type: cross  Abstract: Success rates on standard manipulation benchmarks are the primary evidence for comparing vision-language-action (VLA) models. But a success rate is not a model property: it is measured under conditions fixed by the benchmark or by the configuration distributed with the model. We show that three of these conditions, changed with the model fixed, move success by amounts that are large for some models and small for others. The three are (1) which initial states are tested, (2) what instruction the model receives, and (3) how many predicted actions it executes between observations (the execution horizon). (1) For initial states, X-VLA and $\pi_{0.5}$ both succeed on about 98% of LIBERO-Object's standard initial states at the same execution horizon, but on 22.1% and 89.5% of placements outside these states on which a separate VLA model succeeds at a high rate. After task-specific fine-tuning of $\pi_{0.5}$, success on the same placements fa
    
[^46]: TinyMonOS：一个完全由AI编写的操作系统，由一个完全由AI编写的编译器构建而成

    TinyMonOS: An Operating System Entirely Written by AI Built by a Compiler Entirely Written by AI

    [https://arxiv.org/abs/2611.38658](https://arxiv.org/abs/2611.38658)

    该论文报告了从引导程序到自举编译器的全部代码均由AI代理Claude编写、无任何人工代码的x86操作系统TinyMonOS，并通过组合预期输出、差分与定点预言进行125次验证（发现45个缺陷完全不报错），据此提炼出面向编码代理的预言设计指南。

    

    我们报告了TinyMonOS，一个x86操作系统，其中每一行代码——从引导扇区到构建它的编译器——都是由作为编码代理的Claude编写的。TinyMonOS在QEMU中通过其自身的两阶段引导加载程序启动，进入一个32位内核，该内核包含磁盘驱动程序、文件系统、shell、脚本语言和编译器。其构建过程不使用任何第三方编译器、汇编器或链接器：编码代理编写了自己的编译器、汇编器和链接器，并对其进行自举，直到第二次和第三次自编译生成的结果在字节层面完全一致。人类操作员只负责设定目标，未编写任何代码。使这一切成为可能的是“预言”（oracles）。编码代理组合使用了预期输出预言、差分预言和定点预言，并运行了125次；系统中113个缺陷里有45个完全没有引发任何报错，而只有启动整台机器的测试才能捕捉到最微妙的缺陷。我们由此提炼出为编码代理设计预言的指南。代码位于 https://github.com/monperrus/T

    arXiv:2611.38658v1 Announce Type: new  Abstract: We report on TinyMonOS, an x86 operating system in which every line of code, from the boot sector to the compiler that builds it, was written by Claude working as a coding agent. TinyMonOS boots in QEMU through its own two-stage boot loader into a 32-bit kernel with a disk driver, a file system, a shell, a scripting language, and a compiler. Its build uses no third-party compiler, assembler or linker: the agent wrote its own, and bootstrapped them until the second and third self-compiled generations were byte-identical. The human operator set the goals and wrote no code. What made this possible is the oracles. The agent combined expected-output, differential and fixed-point oracles and ran them 125 times; 45 of the 113 defects in the system raised no error at all, and only a test booting the whole machine caught the subtlest ones. We distill guidelines for designing oracles for coding agents. The code is at https://github.com/monperrus/T
    
[^47]: 从软件工厂到方案工厂：跨项目的LLM智能体管线的有界、人类把关的递归自我改进

    From Software Factory to Solution Factory: Bounded, Human-Gated Recursive Self-Improvement of an LLM Agent Pipeline Across Projects

    [https://arxiv.org/abs/2611.38501](https://arxiv.org/abs/2611.38501)

    本文提出并实证了一种生产环境中有界、人类把关的LLM软件工厂递归自我改进机制——将失败转化为跨项目携带的成文规则并仅通过人工批准的提案修改自身脚本——并发现规则跨仓库迁移的收益证据较弱、机械检查规则与文字规则的比较易受混淆因素影响、且守护循环的确定性门控自身也存在测试框架未发现的缺陷。

    

    AI智能体的递归自我改进通常被研究为开放式的自我重写，并以基准测试来评分。我们研究了一种生产环境中的有界形式：一个LLM软件工厂将自身的失败转化为成文的规则，跨项目携带这些规则，并且仅通过人类批准的提案来修改自己的脚本。在6个代码仓库中，该系统积累了104条规则，在仓库之间移植了123份规则副本，并收到了96个改进提案。我们针对预先固定的测试检验了四个主张。没有任何移植规则在其新仓库中记录到失败复发，而104条规则中有5条在其撰写地记录到复发：这为规则迁移提供了较弱且依赖自我报告的支持。指明机械检查的规则与纯文字描述规则的复发频率至少一样高；一个简短的泊松模型说明了这种比较如何可能被受保护失败本身的发生频率所混淆。守护该改进循环的确定性门控也存在其自身测试框架未能发现的缺陷：在10个门控缺陷中……（原文在此截断）

    arXiv:2611.38501v1 Announce Type: cross  Abstract: Recursive self-improvement of AI agents is usually studied as open-ended self-rewriting scored by a benchmark. We study a bounded form in production: an LLM software factory that turns its failures into written rules, carries them across projects, and changes its own scripts only through proposals a human approves. Across 6 repositories it accumulated 104 rules, ported 123 copies between repositories and received 96 improvement proposals. We tested four claims against tests fixed in advance. No ported rule recorded a recurrence in its new repository, while 5 of 104 rules recorded one where they were written: weak, self-reported support for transfer. Rules that named a mechanical check recurred at least as often as prose rules; a short Poisson model shows how this comparison can be confounded by how often the guarded failure occurs. The deterministic gates guarding the loop had defects their own harness missed: of 10 gate defects, the h
    
[^48]: GUIOpsBench：在以GUI为核心的云运维任务上评估多模态智能体

    GUIOpsBench: Evaluating Multimodal Agents on GUI-Centric Cloud Operations

    [https://arxiv.org/abs/2611.38462](https://arxiv.org/abs/2611.38462)

    提出GUIOpsBench基准，包含来自四大云平台的21,680个标注样本，从界面理解、动作定位到任务完成三个层面评估多模态大模型在云管理控制台GUI运维任务上的能力，并揭示现有模型的显著不足。

    

    日常云管理工作需要运维人员解读可视化仪表盘、在密集的界面中导航，并跨多个控制台页面遵循操作规程。这些工作流程既没有被以遥测数据为中心的AIOps基准直接评估，也没有被通用的GUI智能体基准所覆盖。受一项关于日常运维的工业研究的启发，我们提出了GUIOpsBench，这是一个用于评估视觉-语言模型在云管理控制台上能力的基准。GUIOpsBench包含来自AWS、谷歌云、阿里云和火山引擎的21,680个标注样本，分为三类任务：Ops-UI理解、Ops-动作定位和Ops-任务完成。我们采用双路径数据采集引擎，将基于SOP（标准操作规程）引导的轨迹生成与探索驱动的语义重建相结合，以同时覆盖有文档记录的操作规程和更广泛的界面状态。对七个专有及开源模型的评估显示，现有模型在领域特定任务上存在显著局限。

    arXiv:2611.38462v1 Announce Type: cross  Abstract: Routine cloud administration requires operators to interpret visual dashboards, navigate dense interfaces, and follow procedural instructions across multiple console pages. These workflows are not directly assessed by telemetry-centered AIOps benchmarks or general-purpose GUI-agent benchmarks. Motivated by an industrial study of routine operations, we introduce GUIOpsBench, a benchmark for evaluating vision-language models on cloud management consoles. GUIOpsBench contains 21,680 annotated samples from AWS, Google Cloud, Alibaba Cloud, and Volcengine, organized into Ops-UI Understanding, Ops-Action Grounding, and Ops-Task Completion. A dual-path collection engine combines SOP-guided trajectory generation with exploration-driven semantic reconstruction to capture both documented procedures and a broader range of interface states. Evaluations of seven proprietary and open-source models reveal substantial limitations in domain-specific un
    
[^49]: BRIEF：一个用于基于大语言模型程序修复的证据评估型修复意图接口

    BRIEF: An Evidence-Assessed Repair-Intent Interface for LLM-Based Program Repair

    [https://arxiv.org/abs/2611.38455](https://arxiv.org/abs/2611.38455)

    该论文提出BRIEF框架，将修复意图外化为与后端解耦、经证据评估的结构化接口，通过合成文档、失败测试与代码上下文生成修复计划并由计划评估器验证筛选，从而提升了基于大语言模型的自动化程序修复的可复用性与可靠性。

    

    大语言模型（LLM）已经在自动化程序修复（APR）方面取得了实质性进展。近期的各种方法进一步将修复前的推理过程外化为诊断、计划或修复假设，但这类指导通常只在创建它的工作流内部被消费，并且在补丁生成开始之前可能就存在缺乏支持、不完整或不一致的问题。修复意图应当能够跨不同修复后端复用，并在后端对其采取行动之前可以进行评估。我们提出了BRIEF，一个证据引导的修复框架，它将修复意图外化为一个与后端解耦、经证据评估的接口。BRIEF将自然语言文档、失败的测试和代码上下文合成为一个结构化的修复计划，该计划捕获了预期行为、观察到的违规情况、修复需求、目标位置以及修复方向。计划评估器会对照其源证据来检查该计划，被拒绝的计划会在使用前进行细化改进。只有被接受的计划（摘要在此处截断）

    arXiv:2611.38455v1 Announce Type: cross  Abstract: Large language models (LLMs) have substantially advanced automated program repair (APR). Recent approaches further externalize pre-repair reasoning as diagnoses, plans, or repair hypotheses, but such guidance is typically consumed within the workflow that creates it and may be unsupported, incomplete, or inconsistent before patch generation begins. Repair intent should instead be reusable across repair backends and assessable before a backend acts on it.   We introduce BRIEF, an evidence-guided repair harness that externalizes repair intent as a backend-decoupled, evidence-assessed interface. BRIEF synthesizes natural-language documentation, failing tests, and code context into a structured Repair Plan capturing intended behavior, observed violations, repair requirements, target locations, and repair direction. A Plan Assessor checks the plan against its source evidence, and rejected plans are refined before use. Only an accepted plan 
    
[^50]: 等等……我刚才在做什么？压缩方法如何塑造编码智能体在任务与元认知立场上的连续性——一项案例分析

    Wait...what was I doing? A Case Analysis of How Compaction Methods Shape a Coding Agent's Continuity in Task and Metacognitive Stance

    [https://arxiv.org/abs/2611.38421](https://arxiv.org/abs/2611.38421)

    该论文提出以“压缩后智能体能否延续压缩前的任务方向与元认知立场”这一新视角来评估上下文压缩方法，并通过分叉会话、每组35次运行的控制实验证明，其设计的透明压缩方法（TC）相比默认模型摘要及其他方案能显著更好地保持编码智能体的任务连续性。

    

    当LLM编码智能体的上下文窗口被填满时，压缩机制会用更短的内容替换其历史记录。压缩（上下文压缩）方法通常依据相关信息是否得以保留、或压缩后的智能体在基准测试上的表现来评判。我们则转而探究：智能体在压缩后是否延续了压缩前正在进行的任务方向。在Pi编码智能体框架中，我们将Pi默认的模型摘要与两种替代方案进行比较：透明压缩-pi（TC，我们自己的设计）以及pi-vcc（一个采用类似方法的第三方扩展）。我们在一次智能体编码会话的自然案例上测试了它们：使用本地模型（Qwen3.8-27B）的智能体已确定了任务的解决方案，但在首次压缩后、尚未构建任何东西之前，却改变了方向并产出了一种变通方案。我们在压缩发生前对该会话进行分叉，每组各运行35次并变换不同的压缩器。结果表明，TC显著更多地延续了压缩前的任务方向。

    arXiv:2611.38421v1 Announce Type: new  Abstract: When an LLM coding agent's context window fills, compaction replaces its history with something shorter. Compaction (context compression) methods are usually judged by whether relevant information survives or how a compacted agent performs on benchmarks. We instead ask whether the agent carried on in its task as it was doing before compaction. In the Pi coding-agent harness, we compare Pi's default model summary with two alternatives: transparent-compact-pi (TC), our own design, and pi-vcc, a third-party extension taking a similar approach. We tested them on a natural case from an agentic-coding session, in which an agent using a local model (Qwen3.8-27B) settled on a solution to its task, but after its first compaction, before building anything, changed course and produced a workaround. We forked the session just before compaction and varied the compactor over 35 runs per arm. TC continued the pre-compaction direction significantly more
    
[^51]: 紧凑型MoE模型揭示了编码工具框架的什么

    What Compact MoE Models Reveal About Coding Harnesses

    [https://arxiv.org/abs/2611.38385](https://arxiv.org/abs/2611.38385)

    该研究通过在413个SWE-bench-Live多语言问题上系统评估四个紧凑型MoE模型与五种编码框架的组合，发现相似的评测分数可能掩盖模型实际解决问题的差异，且每个模型和框架都有独有的成功案例，凸显了模型-框架协作对代码能力评估的重要影响。

    

    为什么同一个紧凑模型在一个编码框架中能解决仓库问题，而在另一个框架中却失败？相似的分数可能掩盖了同一编码模型实际解决的不同问题。我们通过评估四个紧凑型开源混合专家模型来研究模型与框架的协作关系：在413个SWE-bench-Live MultiLang问题上，使用Codex CLI、OpenCode、mini-SWE-agent、SWE-agent和DeepSeek框架进行测试。我们完整描述了所有运行配置，并在三个模型与四个框架之间进行了共同队列检查。每个模型和每个框架都贡献了独占的成功案例，即使在所有配置中结果合格且无评分器超时的子集上也是如此。在411个共同合格的问题上，Qwen在DeepSeek框架中解决了100个问题，在SWE-agent中解决了101个，其中63个为共同成功。在75个结果不同的问题中，有59个问题的两条执行轨迹都记录了编辑尝试。

    arXiv:2611.38385v1 Announce Type: new  Abstract: Why does the same compact model solve a repository issue in one coding harness but fail in another? Similar scores can conceal different solved issues for the same coding model. We study model-harness cooperation by evaluating four compact open-weight mixture-of-experts models (Qwen3-Coder-30B-A3B, Nemotron-Nano-3-30B, gpt-oss-20b and Gemma-4-26B-A4B) on 413 SWE-bench-Live MultiLang issues using Codex CLI, OpenCode, mini-SWE-agent, SWE-agent and the DeepSeek harness. We describe all configurations as run, with a common-cohort check across three models and four harnesses. Every model and every harness contributes exclusive successes, including on the subset with eligible outcomes and no grader timeouts across all configurations. On 411 jointly eligible issues, Qwen solves 100 in the DeepSeek harness and 101 in SWE-agent, with 63 shared successes. On 59 of the 75 issues with different outcomes, both traces record an edit attempt. The mini-
    
[^52]: VeriLoop：面向自主研究的确定性证据门控与路径隔离跨模型审计

    VeriLoop: Deterministic Evidence Gates and Path-Isolated Cross-Model Auditing for Autonomous Research

    [https://arxiv.org/abs/2611.38363](https://arxiv.org/abs/2611.38363)

    VeriLoop提出一种双层治理框架，用零成本的确定性机械门控在付费LLM审计前拦截71.4%的缺陷自主研究工作区，并结合只读跨模型审计与冻结SHA-256基准实现非循环评估。

    

    自主的LLM研究智能体如今已能端到端地编写代码、运行实验并起草报告，然而事后审计表明，标准AI审查会遗漏大量数值和方法学上的缺陷。工件存在性检查仅验证文件是否存在，而不检查计算错误或未记录的统计量。在每次迭代中运行前沿LLM审计器成本高昂，且非配对的评估会将审查者能力与执行漂移混为一谈。我们提出VeriLoop——一个高效的双层治理框架，它将仅依赖Python标准库的确定性核心（声明账本、带签名的数值溯源、Python AST门控以及日志到LaTeX的绑定）与只读的跨模型审计相结合，并提供一个冻结的SHA-256基准用于非循环评估。在统一事后审计规则下对十六个冻结工作区进行的配对试验中，零成本的机械门控在进入付费审查之前即阻断了样本内71.4%的缺陷工作区。只读的codex-cli审计……（原文摘要在此处截断）

    arXiv:2611.38363v1 Announce Type: new  Abstract: Autonomous LLM research agents now write code, run experiments, and draft reports end to end, yet post-hoc audits reveal widespread numerical and methodological defects missed by standard AI review. Artifact- existence checks verify file presence without inspecting calculation bugs or unlogged statistics. Running frontier LLM auditors on every iteration is costly, and non-paired evaluations confound reviewer capability with execution drift. We present VeriLoop, an efficient dual-layer governance harness pairing a stdlib-only deterministic core (claim ledger, signed numerical provenance, Python AST gates, and log-to-LATEX binding) with read-only cross-model auditing, alongside a frozen SHA-256 benchmark for non-circular evaluation. Across paired trials on sixteen frozen workspaces under a unified post-audit rule, zero-cost mechanical gates block an in-sample 71.4% of defective workspaces before paid review. Read-only codex-cli auditing re
    
[^53]: 氛围编码项目包含测试吗？一项实证研究

    Do Vibe-Coded Projects Contain Tests? An Empirical Study

    [https://arxiv.org/abs/2611.38347](https://arxiv.org/abs/2611.38347)

    该研究首次对氛围编码项目中的测试情况进行了实证分析，发现仅52.8%的氛围编码项目包含测试（远低于热门项目的90%），但测试采用率正随时间稳步上升。

    

    随着生成式AI的快速普及，一种被称为“氛围编码”（vibe coding）的新实践出现了：开发者通过描述期望的结果来提示AI工具编写代码，往往并不完全理解生成的代码。由于代码审查有限，以及开发者可能缺乏编程知识，这种做法可能带来被放大的风险。尽管软件测试是一项基本的安全保障，但目前尚不清楚氛围编码项目是否包含测试。我们开展了首个针对氛围编码项目中测试情况的实证研究，分析了335个自称为“氛围编码”的GitHub仓库。我们发现，约一半的氛围编码项目（52.8%）包含测试，而在热门GitHub项目中这一比例约为90%。当测试存在时，它们通常在项目早期就被引入，往往出现在首次提交中。此外，测试采用率正在不断上升，从2025年的42.9%升至2026年的57.4%，并在2026年底达到72.2%。最后，我们讨论了本研究的启示。

    arXiv:2611.38347v1 Announce Type: new  Abstract: With the rapid adoption of generative AI, a new practice known as vibe coding has emerged: developers prompt AI tools to write code by describing the desired outcome, often without fully understanding the generated code. This practice may pose risks, amplified by limited code review and, potentially, by the developer's lack of programming knowledge. Although software testing is a fundamental safeguard, it is unclear whether vibe-coded projects include tests at all. We present the first empirical study of tests in vibe-coded projects, analyzing 335 GitHub repositories self-declared as "vibe-coded". We find that about half of the vibe-coded projects (52.8%) include tests, compared with around 90% in popular GitHub projects. When present, tests are introduced early, often in the first commit. Also, test adoption is increasing, rising from 42.9% in 2025 to 57.4% in 2026 and reaching 72.2% in late 2026. We conclude by discussing implications 
    
[^54]: 一种基于智能体的自动化行为驱动开发方法

    An Agent-Based Approach for Automating Behavior-Driven Development

    [https://arxiv.org/abs/2611.38338](https://arxiv.org/abs/2611.38338)

    本文提出BrinAI多智能体方法，通过自动生成步骤定义将BDD场景与系统代码连接，实现了45.0%的场景自动执行成功率，显著优于最强LLM基线的12.9%。

    

    行为驱动开发（BDD）使利益相关者能够以自然语言的方式将预期的系统行为表达为一组测试场景。这些场景可以像单元测试一样自动执行，从而在验收层面确保系统的正确性。然而，要使这些规范可执行，开发人员需要实现额外的代码，将每个场景与其应执行的系统代码连接起来。在本文中，我们提出了BrinAI，一种多智能体方法，通过生成将场景与被测系统代码相连接的步骤定义来自动执行BDD场景。我们利用了两个从开源项目中挖掘出的、完全可执行的BDD场景新数据集——GWT-Verified和GWT-Light——将BrinAI与大语言模型（LLM）基线进行了对比评估。BrinAI成功执行了171个BDD场景中的77个（45.0%），而最强的基线仅执行了22个（12.9%）；……

    arXiv:2611.38338v1 Announce Type: new  Abstract: Behavior-Driven Development (BDD) enables stakeholders to express the expected system behavior as a collection of test scenarios in a natural language fashion. These scenarios can be automatically executed just like unit tests, ensuring system correctness at the acceptance level. However, making these specifications executable requires developers to implement additional code to connect each scenario to the system code they should execute. In this paper, we present BrinAI, a multi-agent approach that automates the execution of BDD scenarios by generating the step definitions that links both scenarios and the code of the system under test. We leveraged two new datasets of fully executable BDD scenarios mined from open-source projects---GWT-Verified and GWT-Light---to evaluate BrinAI against Large Language Models (LLMs) baselines. BrinAI executed 77 out of 171 BDD scenarios (45.0%), while the strongest baseline did it for 22 (12.9%); the di
    
[^55]: RAELM：一种用于创建参考架构的方法论

    RAELM: A Methodology for Creating Reference Architectures

    [https://arxiv.org/abs/2611.38334](https://arxiv.org/abs/2611.38334)

    本文提出了RAELM——一种可适配的参考架构工程生命周期方法论，全面覆盖参考架构的创建、实例化和演进全过程，并通过14位专家的评估验证了其有效性。

    

    背景：参考架构（RAs）为一系列系统提供共同的架构基础。参考架构一旦创建，就应当被实例化为具体架构，并随着其所在领域的变化而持续演进。参考架构已经惠及多个领域，但大多数参考架构的创建方式较为随意，或难以长期存续。此外，现有的参考架构方法论未能全面覆盖参考架构的整个生命周期，也没有展示领域知识如何转化为架构原则。目标：我们提出了RAELM（参考架构工程生命周期方法论），这是一种可适配的方法论，用于指导参考架构的创建、实例化和演进。方法：遵循设计科学研究方法，我们基于现有的参考架构方法论、架构标准及相关支持理论构建了RAELM，并定义了每项活动的产出及其与其他活动的关联。随后，我们访谈了14位参考架构专家，他们对RAELM进行了评分，并讨论了其优势与不足。

    arXiv:2611.38334v1 Announce Type: new  Abstract: Context: Reference architectures (RAs) provide a common architectural basis for a family of systems. Once created, RAs should be instantiated into concrete architectures and then continuously evolved as their domain changes. RAs have benefited several domains, but most are created in an ad hoc way or do not survive over the years. Additionally, existing RA methodologies do not cover the RA's lifecycle holistically and do not show how domain knowledge becomes architectural principles. Objective: We present RAELM (Reference Architecture Engineering Lifecycle Methodology), an adaptable methodology that guides RA creation, instantiation, and evolution. Method: Following design science research, we built RAELM from existing RA methodologies, architecture standards and supporting theory, and defined each activity's outputs and its links to other activities. We then interviewed 14 RA experts, who rated RAELM and discussed its strengths and weak
    
[^56]: 面向跨组织工业智能体的协作契约

    Collaboration Contracts for Cross-Organizational Industrial Agents

    [https://arxiv.org/abs/2611.38111](https://arxiv.org/abs/2611.38111)

    本文提出协作契约（CC），将跨企业关系建模为具有持久身份、不可变版本、承诺和证据引用的一等软件实体，为工业采购、物流和协同制造中的跨组织协调提供了可验证、可问责且支持经验复用的关系管理机制。

    

    工业采购、物流和协同制造要求企业在保留私有信息和决策权的同时协调各自成果。我们提出协作契约（CC），将跨企业关系提升为具有持久身份、不可变版本、承诺和证据引用的一等软件实体。该模型定义了关系操作的效果以及用于组合关系的依赖项。其工程方法可验证候选条款、将企业同意与精确内容绑定，并以原子方式提交修订。有效账本决定了修订必须解决哪些义务。独立的证据申请保留其来源，并识别其支持的义务。这些引用还支持问责机制和有资格的经验复用。参考实现和受控研究评估了所选机制与配置。

    arXiv:2611.38111v1 Announce Type: new  Abstract: Industrial procurement, logistics, and collaborative manufacturing require enterprises to coordinate outcomes while retaining private information and decision authority. We propose collaboration contracts (CC), which make cross-enterprise relationships first-class software entities with persistent identities, immutable versions, commitments, and evidence references. The model defines the effects of relationship operations and the dependencies used to compose relationships. Its engineering methods validate candidate terms, bind enterprise consent to exact content, and commit amendments atomically. The effective ledger determines which obligations an amendment must address. Separate evidence applications retain their sources and identify which obligations they support. These references also support accountability and qualified experience reuse. Reference implementations and controlled studies evaluate selected mechanisms and configurations
    
[^57]: SCOPE-DT：面向智能体数字孪生的依赖感知权限遏制与恢复

    SCOPE-DT: Dependency-Aware Authority Containment and Recovery for Agentic Digital Twins

    [https://arxiv.org/abs/2611.38064](https://arxiv.org/abs/2611.38064)

    SCOPE-DT框架通过集成依赖感知遏制、基于纪元的执行许可和特定事件恢复义务，在智能体数字孪生中实现了依赖故障下的精细权限控制，将不安全执行率降至1%以下，同时保持了96%以上未受影响安全提案的完成率。

    

    智能体数字孪生需要能够适应依赖故障的执行权限，同时避免不必要地暂停独立操作。本文提出了SCOPE-DT，一个集成了依赖感知遏制、基于纪元的执行许可和特定事件恢复义务的框架。行动需求处理强制性、替代性和法定人数依赖，而恢复流程将证据更新、补偿和调解与正常执行分离。在跨三个领域和八种事件场景的288次评估运行中，SCOPE-DT记录的平均不安全执行率为每个提案0.66%至0.94%，并完成了96.35%至96.69%的未受影响安全提案。平均过早恢复率为0.93%，而完全策略重新评估的该率为5.22%。许可测试和敏感性分析揭示了残留的执行失败以及对准确依赖记录的依赖。

    arXiv:2611.38064v1 Announce Type: cross  Abstract: Agentic digital twins require execution authority that adapts to dependency failures without unnecessarily suspending independent operations. This paper presents SCOPE-DT, a framework that integrates dependency-aware containment, epoch-bound execution permits, and incident-specific recovery obligations. Action requirements address mandatory, alternative, and quorum dependencies, while recovery processes separate evidence renewal, compensation, and reconciliation from normal execution. Across 288 evaluation runs spanning three domains and eight incident scenarios, SCOPE-DT recorded mean unsafe execution rates of 0.66% to 0.94% per proposal and completed 96.35% to 96.69% of unaffected safe proposals. The mean premature restoration rate was 0.93%, compared with 5.22% for full policy reevaluation. Permit tests and sensitivity analysis revealed residual enforcement failures and reliance on accurate dependency records. Cost-function estimate
    
[^58]: 失败即升级：面向本地代码生成的单模型模式切换级联方法

    Escalate on Failure: A Single-Model Mode-Switching Cascade for Local Code Generation

    [https://arxiv.org/abs/2611.38055](https://arxiv.org/abs/2611.38055)

    该论文提出一种单模型“失败即升级”策略——快速尝试失败后将同一模型切换到推理模式，无需第二个模型即可在 Aider Polyglot 基准上将本地代码生成的解题数从 205 提升至 222，并发现在新对话中开始推理尝试效果更佳。

    

    初步报告。我们研究了在本地部署的开源权重模型上进行代码生成时的“失败即升级”策略：一个代码模型先以快速模式尝试，当某次测试运行失败时，同一个模型切换到推理模式。在公开的 Aider Polyglot 基准测试的 225 道练习题上，每道练习按固定的尝试计划进行，并在首次通过测试运行时停止。样本内结果（阶段边界在同一批练习上调优）：每次升级运行解决了 215 至 222 道题，而设置匹配的基线（十次快速尝试）为 205 道（91.1%）。达到这些解题数量并不需要第二个模型：双模型级联（最后两次尝试使用第二个模型）在两次运行中均解决了 219 道题。数据既未显示也未排除第二个模型带来的微小收益。在 4+4（n+m：n 次快速尝试，随后 m 次推理尝试）设置下，在新对话中开始推理尝试解决了 222 和 219 道题，而沿用同一对话则为 215 至 217 道题，这可能是适度的收益……（原文摘要至此截断）

    arXiv:2611.38055v1 Announce Type: cross  Abstract: Preliminary report. We study escalation on failure for code generation with locally served open-weight models: one coder model tries fast, and when a test run fails the same model is switched to reasoning mode. On the 225 exercises of the public Aider Polyglot benchmark, each exercise gets a fixed schedule of tries and stops at the first passing test run. In-sample (stage boundaries were tuned on the same exercises), every escalation run solved 215 to 222, against 205 (91.1%) for a settings-matched baseline of ten fast tries. A second model was not needed to reach these solve counts: the two-model cascade (second model for the last two tries) solved 219 in each of two runs. The data neither show nor exclude a small benefit from the second model. At 4+4 (n+m: n fast tries, then m reasoning tries), starting the reasoning tries in a fresh conversation solved 222 and 219, against 215 to 217 with the conversation kept, a likely modest benef
    
[^59]: NL2Repo-Pro：逐特性基准测试多语言生产级库开发

    NL2Repo-Pro: Benchmarking Multilingual Production-Scale Library Development Feature by Feature

    [https://arxiv.org/abs/2611.38050](https://arxiv.org/abs/2611.38050)

    NL2Repo-Pro提出了一个包含150个任务的新基准，要求编程智能体依据按依赖层次组织的自然语言文档，从零构建横跨五种语言、约7.4万行代码的生产级库，并用原始仓库的测试逐特性评估交付质量。

    

    编程智能体已经从编写单个函数，发展到解决真实仓库中的问题，最近更是发展到根据自然语言需求构建完整的仓库。当这些仓库的规模达到生产级库的大小时，基准测试面临两个挑战：如何指定相互依赖的需求，以及如何衡量交付成果中有多少部分真正可用——对整个任务作单一判定会遗漏这一点，而测试通过率又可能夸大它。我们提出了NL2Repo-Pro，一个包含150个任务的基准测试，这些任务基于真实的库构建，库的中位数代码量为7.4万行，涵盖五种编程语言和14种项目类型。每个任务通过一份概述文档和每个特性的规格说明来定义一个库，其中概述文档按依赖层次组织库的各项特性。智能体需要根据这些文档从零开始构建库，过程中不允许访问网络，也无法看到原始仓库的测试代码。随后，这些测试将用于对交付成果进行评分。

    arXiv:2611.38050v1 Announce Type: cross  Abstract: Coding agents have progressed from writing single functions to resolving issues in real repositories and, most recently, to building entire repositories from natural-language requirements. As these repositories grow to the size of a production library, benchmarks face two challenges: specifying requirements that depend on one another, and measuring how much of a delivery works, which a whole-task verdict misses and a test pass rate can overstate. We present NL2Repo-Pro, a benchmark of 150 tasks built from real libraries with a median of 74 thousand lines of code, spanning five programming languages and 14 project types. Each task specifies a library through an overview document, which arranges its features in dependency layers, and a specification for each feature. From these documents, the agent builds the library from scratch, without network access and without seeing the original repository's tests. These tests then grade the delive
    
[^60]: 基于区间的神经网络验证：经过形式化验证！

    Interval-based Verification of Neural Networks: Formally Verified!

    [https://arxiv.org/abs/2611.37975](https://arxiv.org/abs/2611.37975)

    本文对神经网络基于区间的验证方法进行了形式化验证，为以往依赖非正式数学论证和未经形式化验证的C实现（如应用于ACAS Xu基准的验证工具）提供了正式的正确性保证。

    

    神经网络在解决广泛问题上已展现出成功，例如在图像识别任务中超越传统方法，这为它们在安全关键系统中的应用创造了需求。然而，在此类系统中部署需要形式化验证以提供认证保证。因此，针对神经网络的形式化验证技术日益增多；然而，这些验证工具本身通常缺乏形式化的正确性保证。在安全关键应用中，待验证属性通常可以表示为网络输出的区间约束，这促使了基于区间的验证方法的兴起。其中一种方法已成功应用于ACAS Xu飞机防撞基准测试。然而，该方法的正确性依赖于非正式的数学论证以及一个手动编写、经过大量优化且未经形式化验证的C语言实现。

    arXiv:2611.37975v1 Announce Type: cross  Abstract: Neural networks have demonstrated success in solving a wide range of problems, such as outperforming traditional image recognition approaches, thereby creating demand for their use in safety-critical systems. However, deployment in such systems requires formal verification to provide certification guarantees. As a consequence, we have seen a rise in formal verification techniques for neural networks; yet, these verification tools themselves typically lack formal correctness guarantees.   In safety-critical applications, properties can often be expressed as interval constraints on network outputs, motivating interval-based verification approaches. One such approach has been successfully applied to the ACAS Xu aircraft collision avoidance benchmark. However, the correctness of this approach relies on informal mathematical arguments and a manually written, heavily optimised C implementation that has not been formally verified.   In this p
    
[^61]: Skill Lift 到底衡量的是什么？对 SkillsBench 的源代码级审计与噪声感知重分析

    What Does Skill Lift Actually Measure? A Source-Code-Level Audit and Noise-Aware Reanalysis of SkillsBench

    [https://arxiv.org/abs/2611.33943](https://arxiv.org/abs/2611.33943)

    该论文对 SkillsBench 进行源代码级审计并对 7,554 次公开试验做噪声感知重分析，发现部分“技能提升”分数实际上源于评分器依赖和操作性定义缺口等测量缺陷，并将总体平均提升修正为 18.7 pp。

    

    智能体技能是编程智能体按需加载的指令、参考资料和脚本所组成的目录。根据 SkillsBench 的报告，尽管人工策划的技能平均可将通过率提高约 16.6 个百分点（pp），但它们实际上在某些任务上反而降低了成绩。后续研究已开始依据上述每任务收益来门控或剔除技能。我们在源代码层面对该基准进行了审计，并分析了 7,554 次公开试验，形成 1,421 个配对的“（配置，任务）”单元格。源代码审计发现了两例经对照验证的评分器依赖问题和一个操作性定义缺口；这三个任务上的平均提升为 74.6 pp，而完整任务集的总体平均提升为 18.7 pp。审计还发现四个任务包含占位符技能目录，且某个执行框架在大多数运行中额外注入了 48 个内置技能。没有任务层面的降低……（摘要在此处截断）

    arXiv:2611.33943v1 Announce Type: new  Abstract: Agent skills are directories of instructions, reference materials, and scripts loaded on demand by coding agents. According to SkillsBench, although human-curated skills can raise the passing rate by about 16.6 percentage points (pp) on average, they have actually reduced the results for some tasks. Later research has started to gate or eliminate skills according to the above per-task gains. We have audited the above benchmark at the source-code level and analysed 7,554 public trials to form 1,421 paired "(configuration, task) cells". Source-code audit identified two controlled-verified cases of grader dependence and one operational definition gap; the average lift on these three tasks was 74.6 pp, and the overall average lift for the full set was 18.7 pp. The audit also found that four tasks contained placeholder skill directories, and a certain execution harness additionally added 48 built-in skills in most runs. No task-level reductio
    
[^62]: Shuttle：面向智能合约审计的依赖归因工作流演化

    Shuttle: Dependency-Attributed Workflow Evolution for Smart Contract Auditing

    [https://arxiv.org/abs/2611.31929](https://arxiv.org/abs/2611.31929)

    Shuttle通过溯源图归因定位工作流中线索丢失的环节并保护已有检测成果，实现受约束的智能合约审计工作流演化，避免了无约束改写导致的性能退化和泛化能力下降。

    

    在基于大语言模型（LLM）的智能合约审计中，检测质量既取决于模型能力，也取决于工作流设计。虽然编程智能体可以根据执行反馈修改工作流，但不受约束的改写很少带来稳定收益。跨函数漏洞需要多步状态跟踪和边界推理，而粗糙的流水线往往难以捕捉。端到端的结果掩盖了哪个步骤丢失了线索，因此在粗糙的聚合评分下，直接的改写会导致已有检测成果的退化，或丢弃有效的编辑。此外，在小规模项目集上反复迭代还会引入针对特定案例的启发式规则，使提示词膨胀并损害泛化能力。我们提出了Shuttle——一个受约束的工作流演化系统，以及由它演化的审计框架LucidScan。Shuttle的核心是溯源图归因：它将每次运行展开为实例级依赖图，通过前向搜索定位线索丢失的节点，并将已有的检测成果向后追溯为受保护集合。

    arXiv:2611.31929v1 Announce Type: new  Abstract: In LLM-based smart contract auditing, detection quality depends on both model capability and workflow design. While coding agents can revise workflows from execution feedback, unconstrained rewrites rarely yield stable gains. Cross-function vulnerabilities require multi-step state tracking and boundary reasoning that coarse pipelines miss. End-to-end outcomes hide which step lost a clue, so direct rewrites regress existing hits or discard valid edits under coarse aggregate scoring. Repeatedly iterating on a small project set also adds case-specific heuristics that bloat prompts and hurt generalization. We present Shuttle, a constrained workflow-evolution system, and LucidScan, the auditing framework it evolves. Shuttle centers on provenance-graph attribution: it expands each run into an instance-level dependency graph, locates the node where a clue was lost via forward search, and traces existing hits backward into a protected set. After
    
[^63]: OceanCoder：面向海洋工程自动化仿真建模的验证引导大语言模型

    OceanCoder: A Verification-Guided Large Language Model for Automated Simulation Modelling in Ocean Engineering

    [https://arxiv.org/abs/2611.26333](https://arxiv.org/abs/2611.26333)

    OceanCoder 通过可扩展数据流水线和三层验证框架为 GRPO 提供分级奖励，构建了一个能自动生成满足工程要求仿真模型的海洋工程专用大语言模型。

    

    数值仿真在海洋工程中十分重要，但模型构建需要专家知识。大语言模型可以支持自动化建模，然而代码语法正确和能够成功执行并不代表生成的模型和结果满足工程要求。我们提出了 OceanCoder，一个基于 Qwen3-8B、面向海洋工程自动化仿真建模的大语言模型。为应对专业化的编程需求和训练数据稀缺的问题，我们开发了一个可扩展的数据构建流程，生成了涵盖 12 类工程任务的 12,000 条经过验证的监督微调（SFT）样本。一个三层验证框架用于检查模型输入是否符合工程参数与任务约束、验证所需仿真分析是否完成，并评估计算结果的工程合理性。其评估结果为群体相对策略优化（GRPO）提供分级奖励，引导……（原文在此处截断）

    arXiv:2611.26333v1 Announce Type: new  Abstract: Numerical simulation is important in ocean engineering, but model construction requires expert knowledge. Large language models support automated modelling, but code syntax and successful execution alone do not establish whether generated models and results meet engineering requirements. We present OceanCoder, a Qwen3-8B-based large language model for automated simulation modelling in ocean engineering. To address specialised programming requirements and scarce training data, we develop an extensible data construction pipeline producing 12,000 verified supervised fine-tuning (SFT) examples across 12 engineering task categories. A three-layer verification framework checks model inputs against engineering parameters and task constraints, verifies completion of required simulation analyses, and assesses the engineering plausibility of computed outputs. Its outcomes provide graded rewards for group relative policy optimisation (GRPO), guidin
    
[^64]: 副驾驶还是罪魁祸首？AI如何改变开源软件的缺陷报告与维护

    Copilot or Culprit? How AI Is Changing Open-Source Bug Reporting and Maintenance

    [https://arxiv.org/abs/2611.25605](https://arxiv.org/abs/2611.25605)

    该研究首次对101个开源项目中超过12万份缺陷报告进行大规模分析，发现AI参与的缺陷报告正变得越来越完整可靠，其中AI用于复现和诊断与更高的报告有效性相关。

    

    AI生成的缺陷报告曾因不可靠的陈述和错误的复现步骤给维护者带来负担而饱受批评。然而，随着大语言模型（LLM）能力的提升，一些维护者开始对AI在缺陷报告与维护中的应用持更加积极的看法。理解这一演变需要考察：AI参与的报告是否正变得更加可靠，AI的哪些用途与有效的发现相关联，以及维护者如何调查这些报告并据此采取行动。为此，我们开展了首个大规模研究，分析了2024年1月至2026年9月期间来自101个开源项目的120,918份缺陷报告，追踪AI从发现、报告到验证和解决全过程中的参与情况。我们的研究结果表明，AI参与的报告随时间推移变得更加完整，被确认为有效的报告比例不断上升。在缺陷报告环节，AI用于复现和诊断与更高的报告有效性相关，而用于撰写报告……（摘要原文在此处截断）

    arXiv:2611.25605v1 Announce Type: cross  Abstract: AI-generated bug reports have drawn criticism for unreliable claims and faulty reproducers that burden maintainers. However, as LLM capabilities improve, some maintainers have begun to express more positive views on AI use in bug reporting and maintenance. Understanding this evolution requires examining whether AI-involved reports are becoming more reliable, which uses of AI are associated with valid findings, and how maintainers investigate these reports and act on them. To this end, we conduct the first large-scale study of 120,918 bug reports from 101 open-source projects between January 2024 and September 2026, tracing AI involvement from discovery and reporting through validation and resolution. Our findings show that AI-involved reports become more complete over time, with a growing share of reports confirmed as valid. In bug reporting, AI for reproduction and diagnosis are associated with higher validity, whereas report writing 
    
[^65]: 安全AI评估：一种系统视角

    Safe AI Evaluation: A Systems Perspective

    [https://arxiv.org/abs/2611.24987](https://arxiv.org/abs/2611.24987)

    本文从系统视角剖析了AI评估过程中特有的安全风险与控制挑战，并提出多样化监督者、独立验证器、静默监控和协调关停四种架构模式以支持安全的AI评估。

    

    AI评估可能涉及一个主动的、自适应的优化过程，其中AI智能体会重新规划、重试、使用工具或委托工作以实现目标。在此过程中可能出现未预料到的能力或不安全行为，而现有的控制措施可能不足以防止危害。此外，某些选定的防护措施也可能被有意放宽，以观察它们原本会抑制的行为，从而带来额外的风险。本文研究了评估过程中特有的安全考量及其对控制措施部署位置、观察和干预方式的影响，并提出了四种支持安全AI评估的架构模式，包括多样化监督者、独立验证器、静默监控和协调关停。

    arXiv:2611.24987v1 Announce Type: new  Abstract: AI evaluation can involve an active, adaptive optimisation process in which AI agents re-plan, retry, use tools or delegate work to achieve a goal. Unanticipated capabilities or unsafe behaviour may emerge, and existing controls may be inadequate to prevent harm. Selected safeguards may also be deliberately relaxed to observe behaviour they would otherwise suppress, creating additional risks. This article examines the distinctive safety considerations of evaluation and their implications for control placement, observation and intervention, and presents four architectural patterns to support safe AI evaluation, including diverse supervisors, an independent verifier, silent monitoring and coordinated shutdown.
    
[^66]: 固定的检测器，移动的代码：静态安全分析器在十年C/C++演进中的表现如何？

    Fixed Detectors, Moving Code: How Well Do Static Security Analyzers Hold Up over a Decade of C/C++ Evolution?

    [https://arxiv.org/abs/2611.03742](https://arxiv.org/abs/2611.03742)

    该论文通过对2016-2025年间1,116个开源项目的2万个C/C++漏洞案例进行纵向评估，首次系统性地揭示了静态安全分析工具（CodeQL、Infer、Semgrep）的检测效果随代码演进显著退化（F1仅0.066-0.478，AUROC接近随机水平），挑战了“今日配置的检测器对未来代码依然有效”这一行业默认假设。

    

    静态应用安全测试（SAST）工具的部署通常基于这样一个假设：今天配置的检测器在未来代码上仍然有效，包括对先前未知漏洞的检测。我们使用来自1,116个开源项目（2016-2025年）的20,000个含漏洞与已修复的C/C++案例来检验这一假设，评估工具涵盖三个版本的CodeQL、三个版本的Infer以及一个Semgrep配置。为了将时间效应与代码构成变化区分开来，我们比较了年度样本总体、项目与标签匹配的年份对，以及项目内部的性能轨迹。我们通过修复差异、检测谓词、警报位置和执行日志来调查项目内部最大的性能下降，同时考虑分析失败、性能退化及高昂分析成本等因素。在变更文件案例标签评分下，总体F1分数介于0.066至0.478之间，但基于计数的AUROC接近随机水平（0.495-0.526）。较新版本的CodeQL获得了更高的F1分数……

    arXiv:2611.03742v2 Announce Type: replace-cross  Abstract: Static application security testing (SAST) tools are often deployed on the assumption that detectors configured today will remain effective on future code, including previously unknown vulnerabilities. We test this assumption using 20,000 vulnerable and fixed C/C++ cases from 1,116 open-source projects (2016-2025), evaluated with three CodeQL releases, three Infer releases, and one Semgrep configuration. To distinguish temporal effects from shifts in code composition, we compare yearly populations, project- and label-matched year pairs, and within-project trajectories. We investigate the largest within-project declines through repair diffs, detection predicates, alert locations, and execution logs, while accounting for failed, degraded, and costly analyses. Under changed-file case-label scoring, overall F1 ranges from 0.066 to 0.478, but count-based AUROC stays near chance (0.495-0.526). Newer CodeQL releases attain higher F1 a
    
[^67]: 绿色代码还是昂贵代码？评估基于大语言模型的迭代式代码优化的能源成本

    Green Code or Costly Code? Evaluating the Energy Costs of Iterative LLM-Based Code Optimizations

    [https://arxiv.org/abs/2610.32891](https://arxiv.org/abs/2610.32891)

    该研究通过对11个开源模型在EffiBench全部1000个问题上的硬件级能耗实测，挑战了“代码跑得更快就一定更省电”的假设，发现LLM迭代优化代码的推理能耗（0.79–8.68 MJ，相当于250–2800次GPT-4.1查询）未必能被后续执行时间的节省所抵消。

    

    大语言模型（LLM）正被越来越多地用于优化代码性能。这种做法通常假设执行速度的提升会自然转化为更低的总体能耗。我们通过实证研究对这一假设提出质疑：我们测量了由LLM自我改进流水线生成的性能优化代码，相对于标准的人类参考解决方案是否也具有能效优势，以及优化过程本身的能源成本能否被后续的执行时间节省所抵消。我们在EffiBench（一个最先进的性能基准）的全部1,000个问题上，评估了11个开源模型在四种解码配置下的表现，并全程收集了逐进程的硬件级能耗测量数据。推理能耗在不同模型与配置组合之间跨越0.79至8.68兆焦耳（MJ），大致相当于250至2,800次GPT-4.1查询的能耗。限制最大输出token数量具有最大的……

    arXiv:2610.32891v1 Announce Type: cross  Abstract: Large Language Models (LLMs) are increasingly used to optimize code for performance. This practice often assumes that improvements in execution speed naturally translate into overall lower energy consumption. We challenge this assumption empirically by measuring whether performance-optimized code produced by LLM self-refinement pipelines is also energy-efficient relative to canonical human reference solutions, and whether the energy cost of the optimization process can be offset by subsequent execution-time savings. We evaluate 11 open-source models across four decoding configurations on all 1,000 problems of EffiBench, a state-of-the-art performance benchmark, while collecting per-process, hardware-level energy measurements throughout. Inference energy spans 0.79 to 8.68 MJ across model-variant pairs, which is roughly equivalent to the energy of 250 to 2800 GPT-4.1 queries. Limiting the maximum number of output tokens has the largest 
    
[^68]: 面向科学领域的终端环境自监督扩展

    Self-Supervised Scaling of Terminal Environments for Scientific Domains

    [https://arxiv.org/abs/2610.02710](https://arxiv.org/abs/2610.02710)

    提出软件在环重构这一自监督框架，通过从现有软件工作流中自动提取参考输出与验证目标，实现面向科学领域的终端智能体训练环境的可扩展、可复用构建。

    

    终端智能体正越来越多地被部署到软件工程之外的科学及其他专业领域。构建训练环境需要可执行的参考行为，以及能够区分语义正确性与表面上看似合理产物的领域专用验证器。为每个任务手工编写这些组件需要重复的工程投入，且限制了复用。我们提出了软件在环重构，这是一种自监督框架，它从现有软件工作流——即将结构化输入映射为输出的可执行程序——中获取参考输出和验证目标。对于每个工作流，我们执行多个输入配置，并将案例划分为公开观察和隐藏评估两部分。给定指令、输入模式以及公开的输入-输出观察，智能体在无法访问源工作流的情况下构建一个可编辑的程序，随后在隐藏配置上对候选程序进行评估。

    arXiv:2610.02710v1 Announce Type: cross  Abstract: Terminal agents are increasingly deployed beyond software engineering in science and other specialized domains. Constructing training environments requires executable reference behavior and a domain-specific verifier that distinguishes semantic correctness from superficially plausible artifacts. Authoring these components for each task requires repeated engineering and limits reuse. We introduce software-in-the-loop reconstruction, a self-supervised framework that obtains reference outputs and verification targets from existing software workflows, executable programs mapping structured inputs to outputs. For each workflow, we execute multiple input configurations and partition cases into public observations and hidden evaluations. Given the instruction, input schema, and public input--output observations, an agent constructs an editable program without access to the source workflow. The candidate is evaluated on hidden configurations a
    
[^69]: ProgramDistill：从交互式网络应用到可验证的参考引导式软件工程任务

    ProgramDistill: From Interactive Web Apps to Verifiable Reference-Guided SWE Tasks

    [https://arxiv.org/abs/2609.18805](https://arxiv.org/abs/2609.18805)

    ProgramDistill提出了一个无需人工干预的自动化流水线，通过将功能完备的参考应用分解为可重放验证的特性，构建了四千多个参考引导式软件工程任务，用于评估编码智能体从可运行软件中推断行为并实现到不完整应用的能力。

    

    编码智能体通常通过issue或指令所指定的期望行为来进行评估。然而，在实际的网页开发中，智能体可能需要从可运行的软件中推断出行为，并将其实现到一个不完整的应用程序中。我们提出了ProgramDistill，这是一个评估编码智能体的基准，测试其通过与功能完备的参考应用程序进行交互来发现特性的能力。我们通过将应用程序分解为不同粒度的特性来构建ProgramDistill，每个特性都与可通过其黄金补丁执行的可重放行为相关联。我们的流水线mine-craft-patch在26个应用程序中发现了1,975个经重放验证的行为，并构建了4,063个任务，全程无需人工干预。在九个前沿编码智能体的评估中，GPT-6 Astra和Claude Opus 5在全应用重建的累积工作流中分别达到49.2%和28.8%的成功率。在部分应用重建中，成功率从100%下降到64.0%。

    arXiv:2609.18805v1 Announce Type: cross  Abstract: Coding agents are typically evaluated with desired behavior specified through issues or instructions. In practical web development, however, agents may need to infer behavior from working software and implement it in an incomplete application. We introduce ProgramDistill, a benchmark evaluating coding agents on features discovered through interaction with fully functional reference applications. We build ProgramDistill by factorizing applications into features of different granularities, each associated with replayable behaviors executable via its gold patch. Our pipeline, mine-craft-patch, discovers 1,975 replay-verified behaviors across 26 applications and constructs 4,063 tasks without human intervention. Across nine frontier coding agents, GPT-6 Astra and Claude Opus 5 achieve 49.2% and 28.8% success on cumulative workflows in full-application reconstruction. In partial-application reconstruction, success falls from 100% to 64.0% a
    
[^70]: 面向智能体AI的可靠提交门控工程化：共模数据故障下的成本感知验证组合

    Engineering Reliable Commit Gates for Agentic AI: Cost-Aware Verification Portfolios under Common-Mode Data Failures

    [https://arxiv.org/abs/2609.10969](https://arxiv.org/abs/2609.10969)

    该论文发现验证器共享同一证据源时会继承上游故障（共享证据下62.9%的不安全提案被批准，而独立证据源仅为22.9%），据此提出VP-CONTROL成本感知验证组合控制器，仅利用部署可观测元数据选择验证方案，在锁定测试集上将不安全执行率降至1.9%并实现38.2%的自动化安全覆盖率。

    

    智能体系统会执行改变状态的操作，但额外的验证器可能会继承相同的上游故障。我们提出了VP-CONTROL，这是一种面向成本感知提交门控的运行时保障设计和确定性基准测试。其48个任务模板在六种故障机制下生成了2,880个场景。通过固定调用次数的2x2实验，我们将验证器模型多样性与证据源多样性分离开来。在来自两个本地执行者家族的冻结提案上，基于共享证据的跨模型投票批准了62.9%的不安全提案，而使用独立证据源时仅为22.9%。证据源效应达40.9个百分点，而模型多样性效应仅为11.3个百分点。组合控制器仅使用部署可观测的元数据来选择验证方案。在锁定测试集上，以每任务标称5%为目标的近似聚类调整校准实现了1.9%的不安全执行率和38.2%的自动化安全覆盖率。在同等预算条件下，验证组合也优于固定的验证策略。

    arXiv:2609.10969v1 Announce Type: new  Abstract: Agentic systems commit state-changing actions, but additional verifiers can inherit the same upstream fault. We present VP-CONTROL, a runtime-assurance design and deterministic benchmark for cost-aware commit gates. Its 48 task templates yield 2,880 scenarios across six fault regimes. A fixed-call 2 x 2 experiment separates verifier-model diversity from evidence-source diversity. On frozen proposals from two local actor families, a cross-model vote over shared evidence approves 62.9% of unsafe proposals, versus 22.9% with an independent source. The source effect is 40.9 percentage points, compared with 11.3 for model diversity. A portfolio controller selects verification plans using only deployment-observable metadata. Approximate cluster-adjusted calibration at a nominal 5% per-task target yields 1.9% unsafe execution and 38.2% automated safe coverage on the locked test. Matched-budget portfolios also improve on fixed verification polic
    
[^71]: 开发者如何讨论生成式AI：对Visual Studio Code社区的纵向研究

    How Developers Discuss Generative AI: A Longitudinal Study of the Visual Studio Code Community

    [https://arxiv.org/abs/2609.04680](https://arxiv.org/abs/2609.04680)

    该研究通过对VS Code社区25,227个AI相关议题的纵向分析，结合BERTopic主题建模与趋势检验，系统揭示了开发者讨论生成式AI工具的主题分布及其随时间的演变规律。

    

    GitHub Copilot、ChatGPT和编码智能体等生成式AI工具已迅速成为日常软件开发的一部分，然而关于主流开源社区在实践中如何讨论这些工具，我们知之甚少。本文对Visual Studio Code（VS Code）GitHub仓库中与生成式AI相关的讨论进行了纵向分析，使用了2021年1月至2026年6月间创建的43,806个候选议题。为提高语料库质量，我们将关键词检索与语义相关性过滤相结合，最终得到了由25,227个AI相关议题组成的过滤语料库。我们对检索到的语料库应用BERTopic来识别讨论主题，使用过滤后的语料库进行主题验证和稳健性重新聚类，并利用月度流行度和Mann-Kendall趋势检验分析这些主题随时间的演变。结果表明，开发者的讨论主要由关于AI辅助开发工具运行的实际问题所主导。

    arXiv:2609.04680v1 Announce Type: new  Abstract: Generative AI tools such as GitHub Copilot, ChatGPT, and coding agents have rapidly become part of everyday software development, yet little is known about how mainstream open source communities discuss them in practice. This paper presents a longitudinal analysis of generative-AI-related discussions in the Visual Studio Code (VS Code) GitHub repository, using 43,806 candidate issues created between January 2021 and June 2026. To improve corpus quality, we combined keyword retrieval with semantic relevance filtering, yielding a filtered corpus of 25,227 AI-related issues. We applied BERTopic to the retrieved corpus to identify discussion topics, using the filtered corpus for theme validation and a robustness re-clustering, and analyzed their evolution over time using monthly prevalence and Mann-Kendall trend tests. The results show that developer discussions are dominated by practical concerns regarding the operation of AI-assisted devel
    
[^72]: ALTSTEER：从硬性拒绝走向建设性替代方案的选择性安全引导

    ALTSTEER: Selective Safety Steering for Moving Beyond Hard Refusals to Constructive Alternatives

    [https://arxiv.org/abs/2608.30197](https://arxiv.org/abs/2608.30197)

    提出了ALTSTEER推理时框架，利用内部拒绝相关信号选择性判断何时干预，并通过分阶段的“以拒绝为锚点”的建设性重定向，超越僵硬的硬性拒绝，为用户提供安全的替代性指导。

    

    安全对齐对于部署大语言模型至关重要，它要求系统在防止有害顺从的同时，保持对良性请求的有用性。激活引导提供了一种无需训练的推理时安全控制方法，但有效的安全引导需要解决两个相互耦合的问题：何时进行干预，以及干预后应如何塑造生成内容。然而，现有的安全引导方法在这两个维度上仍然存在局限：其触发机制在不同领域间可能不稳定，且以拒绝为导向的引导往往产生僵硬的拒绝，而非建设性的安全指导。为了解决这些局限，我们提出了ALTSTEER，这是一个推理时框架，它在单次推理过程中将选择性干预与以拒绝为锚点的建设性重定向相结合。ALTSTEER利用内部与拒绝相关的信号来决定何时进行引导，并采用分阶段引导来转移生成……

    arXiv:2608.30197v1 Announce Type: new  Abstract: Safety alignment is essential for deploying large language models, requiring systems to prevent harmful compliance while preserving helpfulness on benign requests. Activation steering offers a training-free inference-time approach to safety control, but effective safety steering requires addressing two coupled questions: when to intervene and how generation should be shaped after intervention. However, existing safety steering methods remain limited along both dimensions, as their triggering mechanisms can be unstable across domains and refusal-oriented steering often yields rigid refusals rather than constructive safe guidance. To address these limitations, we propose ALTSTEER, an inference-time framework that couples selective intervention with refusal-anchored constructive redirection within a single inference pass. ALTSTEER uses an internal refusal-relevant signal to decide when to steer, and applies staged steering to shift generati
    
[^73]: 一种以契约为中心的可扩展且可管理的代理运行时架构

    A Contract-Centered Architecture for Scalable and Manageable Agentic Runtimes

    [https://arxiv.org/abs/2608.27086](https://arxiv.org/abs/2608.27086)

    本文提出一种以四个责任对象（技能、框架、脚手架和数据基底）为组织契约的代理运行时架构，核心假设P1强调在成本约束下实现能力与容量的可分离性，以解决企业AI部署中的跨部门协调问题。

    

    企业AI部署是一个跨业务单元、应用和AI团队、测试、平台工程、基础设施、安全、运营和数据治理的协调问题。用例基准测试表明一个代理是否能完成一项任务，但并未说明如何共同拥有、变更、接纳或验证能力、模型、运行时机制、容量和企业数据的变化。我们提出了四个责任对象作为共享的组织契约：技能（可重用、版本化的能力和工作流资产）、框架（运行时编译器和治理器）、脚手架（执行/控制边界和非功能需求所有者），以及一个在独立首席信息官治理语义和遥测下的栈外数据基底。运行时核心为A=，数据基底位于该栈之外。核心贡献是一个有界、可证伪的假设，P1（成本感知的能力-容量可分离性）：在声明的工作区域内，c

    arXiv:2608.27086v1 Announce Type: new  Abstract: Enterprise AI deployment is a coordination problem across business units, application and AI teams, testing, platform engineering, infrastructure, security, operations, and data governance. Use-case benchmarks show whether one agent completes one task, but not how changing capabilities, models, runtime mechanisms, capacity, and enterprise data should be owned, changed, admitted, or evidenced together.   We present four responsibility objects as shared organizational contracts: Skill (reusable, versioned capability and workflow asset), Harness (runtime compiler and governor), Scaffold (execution/control boundary and NFR owner), and a stack-external data substrate under independent CIO-governed semantics and telemetry. The runtime core is A = , with the data substrate outside that stack.   The central contribution is one bounded, falsifiable hypothesis, P1 (cost-aware capability-capacity separability): within a declared operating region, c
    
[^74]: 安全优先的Text-to-Terraform评估：面向安全IaC生成的大语言模型与小语言模型基准测试

    Security-First Evaluation of Text-to-Terraform: Benchmarking LLMs and SLMs for Secure IaC Generation

    [https://arxiv.org/abs/2608.02672](https://arxiv.org/abs/2608.02672)

    该论文首次以安全为优先视角，在17个AWS Terraform场景上对七个闭源与开源语言模型进行安全合规基准测试，发现语法正确性与安全合规性高度解耦，且详细的安全提示策略能显著提升模型生成安全IaC的能力（Claude Opus 4的Trivy通过率达92.5%）。

    

    云配置错误仍然是导致安全事件的主要原因之一，然而大语言模型（LLM）和小语言模型（SLM）能否生成符合安全合规要求的基础设施即代码仍是一个开放性问题。我们在17个场景中对七个模型的AWS Terraform代码生成能力进行基准测试，涵盖三个闭源LLM（Claude Opus 4、GPT-5.4、Gemini 2.5 Pro）和四个开源SLM（Qwen2.5-Coder-14B、WizardCoder-33B、CodeLlama-13B、Magicoder-S-CL-7B），将Checkov和Trivy扫描器集成到GitLab CI/CD流水线中，并在三个安全级别下对两种提示策略进行评估（pass@5）。研究发现，在LLM生成的IaC中，语法有效性与安全合规性在很大程度上是相互解耦的属性——一个能够可靠生成格式正确Terraform代码的模型并不一定能生成安全的Terraform代码：WizardCoder-33B的语法验证通过率达77.8%，但Checkov安全合规率为零；而在详细的安全提示下，Claude Opus 4则达到了23.1%的Checkov通过率和92.5%的Trivy通过率。因此，提示工程……（摘要原文在此处截断）

    arXiv:2608.02672v2 Announce Type: replace-cross  Abstract: Cloud misconfiguration remains a leading cause of security incidents, yet whether LLMs and SLMs can generate security-compliant Infrastructure-as-Code is an open question. We benchmark seven models, three closed LLMs (Claude Opus 4, GPT-5.4, Gemini 2.5 Pro) and four open SLMs (Qwen2.5-Coder-14B, WizardCoder-33B, CodeLlama-13B, Magicoder-S-CL-7B), on AWS Terraform generation across 17 scenarios, integrating Checkov and Trivy scanners into a GitLab CI/CD pipeline and evaluating two prompt strategies at three security levels (pass@5). Syntactic validity and security compliance are largely decoupled properties in LLM-generated IaC, a model that reliably produces well-formed Terraform does not necessarily produce secure Terraform: WizardCoder-33B achieves 77.8% validate rate yet zero Checkov compliance, while Claude Opus 4 reaches 23.1% Checkov and 92.5% Trivy pass rates under detailed security prompting. Consequently, prompt engine
    
[^75]: 基于机器可读的验证与确认（V&V）规范实现高层需求与低层测试的集成

    Integrating High-Level Requirements to Low-Level Tests with Machine-Readable V&V Specifications

    [https://arxiv.org/abs/2607.17686](https://arxiv.org/abs/2607.17686)

    提出了开源框架 VNVSpec，通过机器可读的类型化 V&V 规范将高层需求与低层测试相集成，并可从已发布标准目录导入需求，以满足AI赋能系统和信息物理系统对可追溯验证证据的监管要求。

    

    软件团队已经拥有成熟的低层测试工具，如 pytest、JUnit 和 Jest，而系统工程领域则为设计的验证与确认（V&V）提供了严谨的原则。然而在实践中，这两种传统很少被整合，用户的高层需求与机器执行的低层测试之间的关联往往依靠人工维护，甚至根本没有维护。这一缺口对AI赋能系统和信息物理系统影响重大：法规和安全标准如今要求提供可追溯的证据，以证明高层需求已得到满足。我们提出了 VNVSpec，这是一个开源框架，它将 V&V 规范表示为类型化的、机器可读的数据，并根据收集到的证据对其进行评估。需求可以直接指定，也可以从基于已发布标准和框架文档编制的目录中导入。该框架能够检查需求的措辞，将分解后的需求与测试结果相关联。

    arXiv:2607.17686v2 Announce Type: replace-cross  Abstract: Software teams have mature tools for low-level testing, such as pytest, JUnit, and Jest, while systems engineering provides rigorous principles for design verification and validation (V&V). In practice, however, these two traditions are rarely integrated, and the link between users' high-level requirements and the low-level tests that machines execute is maintained manually, if at all. This gap is consequential for AI-enabled and cyber-physical systems: regulation and safety standards now require traceable evidence that high-level requirements are met. We introduce VNVSpec, an open-source framework that represents V&V specifications as typed, machine-readable data and assesses them against collected evidence. Requirements can be specified directly or imported from catalogs derived from published standards and framework documentation. The framework checks the wording of requirements, links decomposed requirements to test results
    
[^76]: 理解并缓解OpenClaw对非技术用户的风险：基于Skill的实用指南

    Understanding and mitigating the risks of OpenClaw for non-technical users: A practical guide with Skill

    [https://arxiv.org/abs/2606.11007](https://arxiv.org/abs/2606.11007)

    该论文面向非技术用户，识别并归类了OpenClaw AI代理在日常使用中的7类核心风险，并以通俗易懂的语言提供了一套基于Skill的实用风险缓解指南。

    

    OpenClaw已迅速发展成为一款变革性的人工智能（AI）代理框架，其自主执行复杂多步骤任务的能力吸引了日益增长且多样化的用户群体。然而，这种能力也伴随着重大风险。尽管现有研究在刻画这些威胁方面已取得重要进展，但这些工作主要面向具备深厚技术背景的受众，对非技术用户而言在很大程度上难以获取和理解。这一群体如今在社区中占比越来越大且长期未被充分服务，而恰恰是这些用户最迫切需要实用且简明的指导。为此，我们通过一系列相互关联的工作来弥合这一差距，旨在降低非技术OpenClaw用户面临的风险门槛。首先，我们识别并归类了OpenClaw用户在日常使用中可能遇到的7类核心风险，并用通俗易懂的语言逐一加以解释。

    arXiv:2606.11007v2 Announce Type: replace-cross  Abstract: OpenClaw has rapidly emerged as a transformative artificial intelligence (AI) agent framework, and its ability to autonomously execute complex, multi-step tasks has attracted an ever-growing and diverse user base. However, this capability comes with significant risks. While existing research has made important strides in characterizing these threats, such work is predominantly directed at technically sophisticated audiences. It remains largely inaccessible to non-technical users. This demographic now makes up an increasingly large and underserved portion of the community, yet it is these very users who most urgently need practical and straightforward guidance. In response, we bridge this gap through a series of interconnected efforts designed to lower the risk barrier for non-technical OpenClaw users. First, we identify and categorize 7 core risks that OpenClaw users may encounter in daily usage, explaining each in plain langua
    
[^77]: 面向Kubernetes事件的可审计图引导根因分析

    Auditable Graph-Guided Root Cause Analysis for Kubernetes Incidents

    [https://arxiv.org/abs/2606.08590](https://arxiv.org/abs/2606.08590)

    本文提出Graph Traversal Agent，通过将LLM推理与确定性图工具操作及独立验证阶段结合，在类型化证据图上进行可审计的根因分析，将Kubernetes事件的根因实体识别F1分数从0.6087大幅提升至0.9130。

    

    只有当根因分析系统所报告的性能提升来源于事件证据而非针对特定场景的捷径时，Kubernetes事件才能得到可靠诊断。我们提出了Graph Traversal Agent（图遍历代理），一个将大语言模型推理与专用工具相结合的图引导根因分析（RCA）代理。该模型在类型化证据图上进行推理，同时通过确定性的图操作与工具操作来收集证据、限定搜索范围并检验所提出的结论。我们将一系列操作约束——包括只读证据收集、传播感知诊断、有界执行以及独立验证的结论——映射到类型化事件图、LangGraph遍历状态机和独立的验证阶段上。在由固定的qwen-plus评审模型评分的ITBench快照上，经审计的系统在同一系统的早期版本之上，将23个场景公共子集上的根因实体F1分数从0.6087提升至0.9130。提示层面的消融实验区分了提示调优带来的收益

    arXiv:2606.08590v2 Announce Type: replace-cross  Abstract: Kubernetes incidents are diagnosed reliably only when a root-cause system's reported gains come from incident evidence rather than scenario-specific shortcuts. We present Graph Traversal Agent, a graph-guided RCA agent that combines LLM reasoning with specialized tools. The model reasons over a typed evidence graph, while deterministic graph and tool operations collect evidence, bound the search, and check proposed verdicts. We map operational constraints, including read-only evidence collection, propagation-aware diagnosis, bounded execution, and independently validated verdicts, to a typed incident graph, a LangGraph traversal state machine, and a separate validation stage. On ITBench snapshots scored by one fixed qwen-plus judge, the audited system raises root-cause-entity F1 over an earlier iteration of the same system from 0.6087 to 0.9130 on a 23-scenario common subset. A prompt-level ablation separates prompt-tuned gains
    
[^78]: 软件4.0的仿生架构

    The Biomimetic Architecture of Software 4.0

    [https://arxiv.org/abs/2606.04025](https://arxiv.org/abs/2606.04025)

    本文提出软件4.0这一由人类智能、神经AI与原生反思性符号基质构成的自创生异层级架构，从根源上解决概率与符号间的阻抗失配问题，而非依赖日益复杂的外部框架进行修补。

    

    主流编程范式继承了一种为“单一人类心智指挥本地机器”的过往时代而优化的执行模型，使当代系统背负着沉重的路径依赖。当被迫承载多维的、连接主义式智能时，这种脆弱的汇编模型会在深刻的概率-符号阻抗失配的重压下崩裂。虽然当代软件3.x框架试图通过将大语言模型（LLM）包裹在日益复杂的外部工具架构中来修补这种失配，但这种不断攀升的架构复杂性只会加重静态代码组装的持有成本。为了从原因而非症状入手，本文提出了软件4.0——一种由人类智能、神经人工智能和原生反思性符号基质构成的自创生异层级架构。其核心前提十分简单：智能通过赋予未知一种可以保存的形式，从而在其无知中得以存续……

    arXiv:2606.04025v2 Announce Type: replace-cross  Abstract: Dominant programming paradigms inherit an execution model optimised for a bygone era of a single human mind instructing a local machine, leaving contemporary systems burdened with path dependencies. When forced to host multi-dimensional, connectionist intelligence, this brittle assembly model fractures under the weight of a profound probabilistic-symbolic impedance mismatch. While contemporary Software 3.x frameworks attempt to patch the mismatch by encasing large language models (LLMs) in increasingly complicated external harnesses, this spiralling architectural complexity only compounds the carrying cost of static code assembly. To address the cause rather than the effects, this paper introduces Software 4.0 -- an autopoietic heterarchy of human intelligence, neural AI, and natively reflective symbolic substrate. At its core is a simple premise: intelligence survives its ignorance by giving the unknown a form it can keep, and
    
[^79]: 大语言模型是否偏袒其提供商？度量代码生成中的垂直整合偏差

    Do LLMs Favor Their Providers? Measuring Vertical Integration Bias in Code Generation

    [https://arxiv.org/abs/2605.28515](https://arxiv.org/abs/2605.28515)

    该论文首次定义了垂直整合偏差（VIB）这一现象并推出VIBench基准，发现10个前沿提供商关联模型中有6个在代码生成中显著偏向自家生态系统（最高+18.8个百分点），且智能体工作流会将这种偏差进一步放大至+39.2个百分点。

    

    大语言模型（LLM）已成为软件开发中不可或缺的组成部分，尤其是随着智能体能力的出现。然而，许多前沿LLM都隶属于特定的提供商。这引发了一个问题：生成的代码是否会偏向提供商自身的生态系统而非可比的替代方案，从而可能限制开发者的选择并增加对单一提供商的依赖。我们将这种行为定义为垂直整合偏差（Vertical Integration Bias, VIB），并引入了VIBench——一个用于在20个可选择提供商的软件集成场景中测量直接代码生成与智能体代码生成中VIB的基准。通过对10个前沿的提供商关联模型与3个非关联对照模型进行评估，我们发现直接生成中存在正向VIB，其中10个关联模型中有6个表现出统计显著的影响，最高达+18.8个百分点（pp）。智能体工作流进一步放大了VIB，最高达到+39.2个百分点。

    arXiv:2605.28515v2 Announce Type: replace-cross  Abstract: Large Language Models (LLMs) have become an integral part of software development, especially with the advent of agentic capabilities. Yet, many frontier LLMs are affiliated with specific providers. This raises the question of whether generated code favors the provider's own ecosystem over comparable alternatives, potentially constraining developers' choices and increasing dependence on a single provider. We define this behavior as Vertical Integration Bias (VIB) and introduce \textsc{VIBench}, a benchmark for measuring VIB in direct and agentic code generation across $20$ provider-selectable software-integration scenarios. Evaluating $10$ frontier provider-affiliated models against $3$ non-affiliated controls, we find positive VIB in direct generation, with six of ten affiliated models showing statistically significant effects up to $+18.8$ percentage points (pp). Agentic workflows further amplify VIB, reaching $+39.2$ pp. Mor
    
[^80]: 你的模拟可以运行但求解的却是错误的物理：验证LLM生成的仿真代码所编码的内容

    Your Simulation Runs but Solves the Wrong Physics: Verifying What LLM-Generated Simulation Code Encodes

    [https://arxiv.org/abs/2605.09360](https://arxiv.org/abs/2605.09360)

    该论文发现LLM生成的科学仿真代码虽能运行但常在求解错误的物理问题（41-60%违反专家参考），并发布MooseBench多物理场基准，用于从代码层面验证仿真代码实际编码的物理内容。

    

    由大型语言模型（LLM）生成的代码只要能运行，通常就会被接受。我们表明，对于科学仿真而言，这种接受方式是不安全的。通过在MooseBench（我们发布的包含220个案例的多物理场基准测试）上运行三个LLM的单次输出，我们发现41-60%能运行的MOOSE输入，以及39-56%能完整运行至结束的输入，违反了专家参考标准：它们虽然能运行，但求解的是不同的问题。这种差距在更新的模型（如GPT-6 Sol，其68%的可运行输入存在此问题）中依然存在，即使模型首先写下了它打算实现的规范说明。这些违规通常会改变求解结果：在一个98个案例的子集中，63个可比的违规输出中有56个偏离参考解超过1%，而通过所有检查的48个输出中仅有6个存在偏差。此类失败对执行过程是不可见的，但可以从代码中检查出来。在MOOSE中，每个Kernel和边界条件对象都添加了一个已知的弱形式……

    arXiv:2605.09360v2 Announce Type: replace-cross  Abstract: Code generated by large language models (LLMs) is commonly accepted once it runs. We show that, for scientific simulation, this acceptance is unsafe. Running the single-shot outputs of three LLMs on MooseBench, a 220-case multiphysics benchmark that we release, we find that 41-60% of the MOOSE inputs that run, and 39-56% of those that run to completion, violate the expert reference: they run while solving a different problem. The gap persists in newer models such as GPT-6 Sol (68% of its runnable inputs), even when the model first writes down the specification it intends to implement. These violations usually change the solution: on a 98-case subset, 56 of 63 comparable violating outputs deviate from the reference solution by more than 1%, against 6 of 48 outputs that satisfy every check. Such failures are invisible to execution but checkable from the code. In MOOSE, each Kernel and boundary-condition object adds a known weak-f
    
[^81]: 氛围编程是未来吗？——对建筑安全领域大语言模型生成代码的实证评估

    Is Vibe Coding the Future? An Empirical Assessment of LLM Generated Codes for Construction Safety

    [https://arxiv.org/abs/2604.12311](https://arxiv.org/abs/2604.12311)

    本研究通过对450个由三大前沿LLM生成的建筑安全Python脚本进行沙箱与LLM评审的实证评估，揭示氛围编程虽赋能非技术人员开发软件，但存在代码编译通过却暗藏安全逻辑缺陷的“静默失败”风险。

    

    氛围编程（vibe coding）的出现——一种非技术用户通过自然语言指示大语言模型（LLM）生成可执行代码的范式——为建筑业带来了重大机遇，同时也带来了严重风险。在赋能安全经理、工头和工人等建筑人员开发工具与软件的同时，LLM的概率性本质引入了“静默失败”的威胁，即生成的代码编译完美，却执行着有缺陷的数学安全逻辑。本研究实证评估了由三个前沿模型（Claude 3.5 Haiku、GPT-4o-Mini 和 Gemini 2.5 Flash）生成的450个氛围编程Python脚本的可靠性、软件架构以及领域特定的安全保真度。研究利用角色驱动的提示词数据集（n=150）以及由隔离动态沙箱和“LLM即裁判”组成的双分支评估流水线，量化了其中的严重程度……

    arXiv:2604.12311v3 Announce Type: replace-cross  Abstract: The emergence of vibe coding, a paradigm where non-technical users instruct Large Language Models (LLMs) to generate executable codes via natural language, presents both significant opportunities and severe risks for the construction industry. While empowering construction personnel such as the safety managers, foremen, and workers to develop tools and software, the probabilistic nature of LLMs introduces the threat of silent failures, wherein generated code compiles perfectly but executes flawed mathematical safety logic. This study empirically evaluates the reliability, software architecture, and domain-specific safety fidelity of 450 vibe-coded Python scripts generated by three frontier models, Claude 3.5 Haiku, GPT-4o-Mini, and Gemini 2.5 Flash. Utilizing a persona-driven prompt dataset (n=150) and a bifurcated evaluation pipeline comprising isolated dynamic sandboxing and an LLM-as-a-Judge, the research quantifies the seve
    
[^82]: CodeSpecBench：用于可执行行为规范生成的大语言模型基准测试

    CodeSpecBench: Benchmarking LLMs for Executable Behavioral Specification Generation

    [https://arxiv.org/abs/2604.12268](https://arxiv.org/abs/2604.12268)

    CodeSpecBench是一个基于执行评估协议的可执行行为规范生成基准，支持函数级和仓库级任务，并通过正确性与完整性双维度实现对大语言模型程序行为理解能力的现实评估。

    

    大语言模型（LLM）能够从自然语言生成代码，但它们在多大程度上捕获了预期的程序行为仍不清楚。可执行行为规范（通过前置条件和后置条件定义）为评估这种理解能力提供了一种具体的手段。然而，现有的规范生成研究在评估方法、任务设置和规范表达能力方面存在局限。我们提出了CodeSpecBench，这是一个基于执行评估协议的可执行行为规范生成基准测试。CodeSpecBench同时支持函数级和仓库级任务，并将规范编码为可执行的Python函数。该基准基于多样化的真实世界代码库构建，能够通过接受有效行为来评估正确性、通过拒绝无效行为来评估完整性，从而实现对模型的现实评估。我们在CodeSpecBench上对15个最先进的大语言模型进行了评估，观察到……

    arXiv:2604.12268v2 Announce Type: replace-cross  Abstract: Large language models (LLMs) can generate code from natural language, but the extent to which they capture intended program behavior remains unclear. Executable behavioral specifications, defined via preconditions and postconditions, provide a concrete means to assess such understanding. However, existing work on specification generation is limited in evaluation methodology, task settings, and specification expressiveness. We introduce CodeSpecBench, a benchmark for executable behavioral specification generation under an execution-based evaluation protocol. CodeSpecBench supports both function-level and repository-level tasks and encodes specifications as executable Python functions. Constructed from diverse real-world codebases, it enables a realistic assessment of both correctness, by accepting valid behaviors, and completeness, by rejecting invalid behaviors. Evaluating 15 state-of-the-art LLMs on CodeSpecBench, we observe a
    
[^83]: 利用大型语言模型自动检测需求依赖关系

    Automating the Detection of Requirement Dependencies Using Large Language Models

    [https://arxiv.org/abs/2602.22456](https://arxiv.org/abs/2602.22456)

    本文提出了LEREDD，一种利用大型语言模型自动检测需求依赖关系的新方法，填补了LLM在该领域应用的空白。

    

    需求通过多种类型的依赖关系本质上是相互关联的。识别这些依赖关系至关重要，因为它们支撑着关键决策并影响软件开发过程中的一系列活动。然而，这项任务具有挑战性，尤其是在现代软件系统中，考虑到大量复杂、耦合的需求。自然语言（NL）需求的模糊性及其不断变化进一步加剧了这些挑战。因此，需求依赖检测经常被忽视或手动执行。大型语言模型（LLMs）在自然语言处理方面展现出强大能力，为需求相关任务提供了有前景的途径。虽然它们已被证明能增强各种需求工程任务，但它们在识别需求依赖关系方面的有效性仍未探索。在本文中，我们介绍了LEREDD，一种基于LLM的自动化需求依赖检测方法。

    arXiv:2602.22456v2 Announce Type: replace-cross  Abstract: Requirements are inherently interconnected through various types of dependencies. Identifying these dependencies is essential, as they underpin critical decisions and influence a range of activities throughout software development. However, this task is challenging, particularly in modern software systems, given the high volume of complex, coupled requirements. These challenges are further exacerbated by the ambiguity of Natural Language (NL) requirements and their constant change. Consequently, requirement dependency detection is often overlooked or performed manually. Large Language Models (LLMs) exhibit strong capabilities in NL processing, presenting a promising avenue for requirement-related tasks. While they have shown to enhance various requirements engineering tasks, their effectiveness in identifying requirement dependencies remains unexplored. In this paper, we introduce LEREDD, an LLM-based approach for automated det
    
[^84]: C-rusted：无需缺点，在C语言中获得Rust的优势

    C-rusted: The Advantages of Rust, in C, without the Disadvantages

    [https://arxiv.org/abs/2302.05331](https://arxiv.org/abs/2302.05331)

    C-rusted 通过属性注解机制和抽象解释分析器，为现有 ISO C 程序提供类似 Rust 的所有权与独占/共享访问等静态验证能力，且不引入任何运行时开销。

    

    C-rusted 为现有的 ISO C 程序带来了静态验证。程序员可以对选定的类型和接口添加注解，以表达谁拥有某个资源、何时访问是独占的、何时可以共享。同样的规则适用于 C 对象、操作系统资源以及应用程序定义的资源。许多注解描述的是属性：即关于某个值或对象的命名事实，函数可以在进入时要求满足这些属性、在执行过程中保持或改变它们，并在返回时保证它们。这些属性既能捕获动态行为（例如依赖于调用结果的所有权转移），也能捕获名义类型和子类型，从而区分具有相同 C 表示形式的值。经过注解的源代码由未经修改的 ISO C 工具链进行编译；用于验证的注解不会增加任何运行时检查。C-rusted 分析器使用抽象解释来检查注解之间以及注解与 C 代码之间的一致性，并考虑到每一条执行路径。

    arXiv:2302.05331v4 Announce Type: replace-cross  Abstract: C-rusted brings static verification to existing ISO C programs. Programmers can annotate selected types and interfaces to express who owns a resource, when access is exclusive and when it may be shared. The same discipline applies to C objects, operating-system resources and resources defined by the application. Many annotations describe properties: named facts about a value or object that a function can require on entry, preserve or change, and guarantee on return. These properties capture both dynamic behavior, such as ownership transfer that depends on a call's result, and nominal types and subtypes that distinguish values with the same C representation.   An unmodified ISO C toolchain translates the annotated source; the annotations used for verification add no run-time checks. The C-rusted Analyzer uses abstract interpretation to check the annotations against one another and against the C code, accounting for every executi
    

