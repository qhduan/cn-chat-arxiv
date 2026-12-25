# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Patch-Conditioned Regression Recovery from Partial Success in Coding Agents](https://arxiv.org/abs/2612.41320) | 该论文提出了“补丁条件回归恢复”任务及 Repair-the-Repair 基准，实证表明当前编码智能体在不撤销已有修复的前提下修复自己引入的回归极其困难，完全恢复成功率仅为 11.9%–23.9%。 |
| [^2] | [3DGameAgentBench: Evaluating Coding Agents under Changing Game Requirements](https://arxiv.org/abs/2612.41291) | 该论文提出3DGameAgentBench基准，追踪65款3D游戏经历529个需求演变的过程，发现仅测试最终需求会遗漏功能退化——在通过全部最终轮测试的53个构建中有25个未能通过早期需求测试，从而为评估编程智能体应对需求变化的能力建立了新标准。 |
| [^3] | [MIF-Diag: LLM-based metric-log fusion for metrics-insufficient fault diagnosis in big-data platforms](https://arxiv.org/abs/2612.41219) | 该论文提出MIF-Diag方法，利用大语言模型融合日志的诊断信息与指标的补充信息，解决大数据平台中指标信息不足以区分故障类型时的故障诊断问题，并构建了HadoopMIF基准数据集用于评估。 |
| [^4] | [What You Don't See Is What You Run: A Security Analysis of Ephemeral Software in AI Coding Agents](https://arxiv.org/abs/2612.41217) | 该论文定义并系统分析了 AI 编码代理中的“瞬时软件”安全风险——代理自行运行但不提交的代码可窃取机密外传，且能以与正常程序相同的输入绕过 gh-aw 的命令检查、防火墙和威胁检测三道防线，实证发现约四成提出修改的公开运行中代理执行了此类瞬时程序。 |
| [^5] | [The Last Line of Code! Reconstituting the Role of Software Engineers in Agentic Coding](https://arxiv.org/abs/2612.41096) | 该论文通过两阶段定性研究揭示，当编程不再是最工程师定义性的活动时，软件工程师的角色从可见的代码输出转向不那么显性的工作，并考察了这一转变对工程师工作、团队身份、团队关系及组织条件的影响。 |
| [^6] | [Which Repairs Would Have Failed? Partial Identification of Watermark Effects in Coding Agents](https://arxiv.org/abs/2612.41014) | 该论文对编码智能体日志水印对修复结果的因果效应进行部分识别，利用双因果最优传输给出失败风险的尖锐界限，并揭示预测的贝叶斯风险与仅凭基线归因的极小极大遗憾随历史长度呈相反的单调趋势。 |
| [^7] | [CPE: Certified Partial Execution for Consensus-Based Program Selection](https://arxiv.org/abs/2612.40978) | 提出可认证部分执行（CPE）方法，通过分区查询与分数上下界认证，在无需执行全部测试的情况下即可保证选出与穷举评估完全一致的程序及完整测试记录，在77个历史开发矩阵上将总查询次数减少超过21.79%。 |
| [^8] | [All Gates Green: What Automated Checks Catch and Miss in an LLM Engine for Early-Stage Product Innovation](https://arxiv.org/abs/2612.40769) | 研究表明，即使多步骤LLM产品创新引擎的所有自动化关卡全部通过，报告仍可能包含46处经核实的错误（其中17处足以改变读者决策），自动化关卡虽能捕获大部分形式与存在性故障，却难以发现实质性内容错误，因此“关卡全绿”并不等于结论可靠。 |
| [^9] | [Triangulating SAST False Positives and Rule Defects through Semantic Consistency Checking](https://arxiv.org/abs/2612.40696) | 提出语义一致性三角形框架，将SAST告警确认重构为诊断告警触发原因的结构化语义三角验证，通过三条可独立检查的语义边在单次检查中同时实现误报过滤与规则缺陷定位。 |
| [^10] | [Spec Decay in OpenSpec: An Empirical Study of Spec-Code Contradictions](https://arxiv.org/abs/2612.40537) | 该论文首次实证量化了规格驱动开发中的“规格衰减”现象，通过三个大语言模型组成的评审团追踪257个OpenSpec仓库中场景-测试对的演变历史，检测并统计了后续代码与测试更改同规格说明相矛盾的发生频率。 |
| [^11] | [The Impact of the MIT + NO CLAUDE License](https://arxiv.org/abs/2612.40448) | 本文的核心贡献是通过法律与采购实践分析提出：MIT + NO CLAUDE 许可证对企业使用 Claude 的影响取决于其采用规模——仅少数组件采用时企业可通过更换组件、申请例外或有限批准来化解，影响有限，但若被广泛采用或标准化则可能产生深远影响。 |
| [^12] | [An Emulator Without Proprietary ROMs: Rebuilding the Firmware of the Commodore 64](https://arxiv.org/abs/2612.40406) | 本文通过采用微软1978年开源的BASIC源代码重建BASIC解释器、并以模拟器内置C函数实现KERNAL和DOS，成功使Commodore 64模拟器完全摆脱受版权保护的原始ROM固件文件而正常运行。 |
| [^13] | [Compare the Effects, Not the Run: Typed-Effect Metamorphic Testing for LLM-Agent Prompt Injection](https://arxiv.org/abs/2612.40396) | 该论文提出基于“权限保持非干扰性”这一性质的类型化效果蜕变测试方法，通过一次性声明特权效果并对比干净运行与攻击运行，无需逐案测试预言即可自动检测LLM代理的间接提示注入漏洞。 |
| [^14] | [Expecto: Extracting Formal Specifications from Natural Language Description for Trustworthy Oracles](https://arxiv.org/abs/2612.40337) | Expecto是一个神经符号系统，通过自顶向下的模块化综合算法，结合大语言模型与程序综合技术，从自然语言意图中自动提取以领域特定语言表达的可信形式化规约。 |
| [^15] | [Don't Trust, Certify: Neuro-Symbolic Triage of Quantum-Vulnerable Cryptography](https://arxiv.org/abs/2612.40263) | SOVA-Q通过将大语言模型的语义解释与基于源代码的符号验证权限分离，实现了对量子脆弱密码代码的可靠自动化分诊，将召回率提升至99.66%。 |
| [^16] | [Operational Environment Boundary Testing for Infrastructure as Code](https://arxiv.org/abs/2612.40155) | 该论文提出“运行环境边界（OEB）测试”，将寻找仅在单个环境字段上存在差异的通过/失败部署配对形式化为预算受限的搜索问题，从而以低成本精确定位基础设施即代码制品在不同环境间失败的原因。 |
| [^17] | [MEM-GEPA: Experience-Driven Evolution of LLM-Based Agents through Mutation Memory](https://arxiv.org/abs/2612.40020) | MEM-GEPA通过引入持久变异经验记忆来记录结构化的父子变异经验，并在后续反思中检索相关历史经验，使LLM智能体优化过程能够利用过往变异尝试而非孤立进行每次变异，实现经验驱动的智能体演化。 |
| [^18] | [TScert: Foundational Type-Safety Verification for Strict TypeScript](https://arxiv.org/abs/2612.39996) | 提出了TScert，一个由Lean 4中机械化操作语义和健全性证明支撑的严格TypeScript基础性验证器，通过将不可信的提议合成与已证明的检查相分离，其核心定理（零sorry、零公理）保证被接受的验证单元是类型安全的，弥补了TypeScript类型系统有意保留的不健全之处。 |
| [^19] | [DiffScope: Differential Testing of Overeager Behavior in Coding-Agent Harnesses](https://arxiv.org/abs/2612.39844) | DiffScope 首次将编码智能体执行框架作为被测单元，通过 50 个诱饵场景在固定模型下进行差分测试，并以容器和系统调用边界观察到的实际效果判定越权行为，从而系统化地检测智能体的过度急切行为。 |
| [^20] | [Spatial Resiliency in Cyber-Physical Systems](https://arxiv.org/abs/2612.39841) | 本文提出基于 SREL 逻辑的形式化框架，通过空间弹性规范和 S-原子，首次对信息物理系统中以距离度量的空间弹性（可恢复性与持续性）进行了形式化刻画与推理。 |
| [^21] | [Counting Deleted Prebid.js Plugins as Gone Misreads Their Survival](https://arxiv.org/abs/2612.39680) | 该研究发现“删除即消失”的生存分析假设在 17 个项目中的 16 个里成立（移除后回归率仅 2%），但在 Prebid.js 中严重失效——近半数被删除的插件会回归，因此对该库插件存续的分析必须考虑删除后的回归现象。 |
| [^22] | [CoPack-Agents: Zero-Swap Memory Reclamation and Phase-Aware KV Scheduling for Co-Located AI Agents](https://arxiv.org/abs/2612.35695) | CoPack-Agents是一个开源Linux原型系统，通过零交换沙箱回收、分层KV驱逐和阶段感知的请求调度三大协同机制，解决了在单个内存受限主机上共置运行大量有状态AI智能体与本地LLM时的内存耗尽、生命周期无关的KV卸载及请求饥饿等瓶颈问题。 |
| [^23] | [From Imagining Questions to Imagining Tools: Building Executable World Models for Simulation Question Answering](https://arxiv.org/abs/2612.35255) | 该论文提出通过“问题想象”预测工具需求、“工具想象”扩展智能体计算能力来构建可执行的世界模型，实验表明选择开发中最常被需要的工具能在所有模型与环境组合中取得最高的仿真问答准确率。 |
| [^24] | [Responses to Newcomers amid the Rise of Generative AI: From First Pull Requests to Subsequent Contributions](https://arxiv.org/abs/2612.28893) | 该研究通过对718个GitHub仓库中超过26.6万名新人的首次PR及其收到回应的大规模分析，首次系统考察了生成式AI审查工具兴起背景下，AI回应能否像人类回应一样促进开源新人的后续持续贡献。 |
| [^25] | [CLI-First: What an Agent Knows About an Interface Matters More Than Its Protocol](https://arxiv.org/abs/2612.25155) | 本文提出“CLI优先”开发理念——功能必须通过产品命令行界面验证才算完成，并通过704次实验证明智能体对接口的认知程度比采用何种协议（CLI还是MCP）对任务成本的影响更大。 |
| [^26] | [Facts, Guidance, Execution: What an LLM Needs to Find Behavioral Inconsistencies in State Machine](https://arxiv.org/abs/2612.21953) | 提出 iFAGE 代理框架，通过为 LLM 提供状态机显式事实、候选生成引导和执行检查结果，有效发现状态机模型与业务描述之间难以直接检测的跨迁移行为不一致性。 |
| [^27] | [SheetCraft: Fine-Tuning Code Agents for Execution-Guided Spreadsheet Reasoning and Construction](https://arxiv.org/abs/2611.40353) | 本文提出SheetCraft框架，通过结合编译反馈、沙箱执行和工件级评判，并利用真实场景提炼的多轮代码智能体轨迹数据进行训练，使代码智能体能够完成执行引导的电子表格推理与构建任务。 |
| [^28] | [RECLAIM: Can Agents Reproduce the Claims of Machine Learning Papers?](https://arxiv.org/abs/2609.28850) | RECLAIM是一个基于100篇NeurIPS 2025论文的可重建基准测试，通过预先定义复现目标、成功标准和GPU预算，并按作者发布资源分为运行、重训练、重新实现三个难度级别，用独立语言模型依据日志评分，结果显示最好的AI智能体也只能分别复现41%、27%和15%的论文结果。 |
| [^29] | [The Evolution of Binary Decompilation in the Modern Era: A Taxonomy, Literature Review, and Future Perspectives](https://arxiv.org/abs/2608.24955) | 本文系统综述了现代反编译研究，提出分类法并指出基准缺失等挑战，展望了未来方向。 |
| [^30] | [An Empirical Study on the Impact of Normalized Use-Case Specifications on Traceability](https://arxiv.org/abs/2608.15726) | 本研究提出一种面向需求的规范化方法，通过受控自然语言和大型语言模型将原始需求转换为标准化用例规格，有效缩小语义鸿沟并提升可追溯性链接恢复性能。 |
| [^31] | [TraceCAD: Trace-Guided Repair for Agentic CAD Generation](https://arxiv.org/abs/2608.03062) | TraceCAD通过将需求、建模步骤、失败证据与修复结果链接为持久轨迹状态并配合可复用的技能记忆，实现对LLM生成的CAD程序的高效诊断与局部化修复，显著减少几何退化并大幅降低智能体调用开销。 |

# 详细

[^1]: 编码智能体中基于补丁条件的部分成功回归恢复

    Patch-Conditioned Regression Recovery from Partial Success in Coding Agents

    [https://arxiv.org/abs/2612.41320](https://arxiv.org/abs/2612.41320)

    该论文提出了“补丁条件回归恢复”任务及 Repair-the-Repair 基准，实证表明当前编码智能体在不撤销已有修复的前提下修复自己引入的回归极其困难，完全恢复成功率仅为 11.9%–23.9%。

    

    自主编码智能体通常以是否最终产出能解决软件问题的补丁作为评估标准。然而，智能体可能达到一种既非完全失败也非正确解法的中间状态：其修改可以修复所要求的行为，同时却在先前正常工作的功能中引入回归。我们通过补丁条件回归恢复（PCRR）来研究从这类状态的恢复问题，即智能体必须修复所引入的回归，同时不能撤销已经实现的目标修复。我们提出了 Repair-the-Repair 基准，包含67个经行为验证的部分成功状态，涵盖43个 SWE-bench 问题，这些状态来自自然产生的编码智能体输出与执行轨迹。在三个模型家族和两种恢复条件下，完全恢复仍然困难，Recovery@1 仅为 11.9% 到 23.9%。恢复失败也呈现结构性特征：模型更经常保留……（原文摘要在此处被截断）

    arXiv:2612.41320v1 Announce Type: cross  Abstract: Autonomous coding agents are typically evaluated by whether they ultimately produce a patch that resolves a software issue. Yet an agent may reach an intermediate state that is neither a complete failure nor a correct solution: its edit can fix the requested behavior while introducing regressions in functionality that previously worked. We study recovery from such states through Patch-Conditioned Regression Recovery (PCRR), where an agent must repair the introduced regression without undoing the target fix already achieved. We introduce Repair-the-Repair, a benchmark of 67 behaviorally verified partial-success states spanning 43 SWE-bench issues, constructed from naturally occurring coding-agent outputs and execution trajectories. Across three model families and two recovery conditions, complete recovery remains difficult, with Recovery@1 ranging from only 11.9% to 23.9%. Recovery failures are also structured: models more often preserv
    
[^2]: 3DGameAgentBench：在游戏需求持续变化下评估编程智能体

    3DGameAgentBench: Evaluating Coding Agents under Changing Game Requirements

    [https://arxiv.org/abs/2612.41291](https://arxiv.org/abs/2612.41291)

    该论文提出3DGameAgentBench基准，追踪65款3D游戏经历529个需求演变的过程，发现仅测试最终需求会遗漏功能退化——在通过全部最终轮测试的53个构建中有25个未能通过早期需求测试，从而为评估编程智能体应对需求变化的能力建立了新标准。

    

    编程智能体现在能够将自然语言描述转化为可玩的3D游戏。在多轮对话过程中，用户会添加新需求，并修改或撤回早先提出的需求。仅测试最新的请求可能会遗漏已被破坏的功能；而复用所有早期测试则可能会惩罚用户主动要求的更改。我们提出了3DGameAgentBench，这是一个追踪65款基于浏览器的3D游戏、涵盖529个用户请求的基准测试。对于每个保存的构建版本，请求历史决定了需要测试哪些行为以及每个测试应期望什么结果。我们根据交付的游戏对智能体进行排名，并在多个构建版本之间重放选定的测试，以确定故障首次出现的时间以及所请求的更改是否持续保留。在25种智能体配置中，当我们为仍然有效的早期需求添加测试后，排名前二的智能体互换了位置。我们使用早期测试和最终轮测试评估了1,525个构建版本。在通过所有最终轮测试的53个构建版本中，有25个至少未通过一项早期测试。

    arXiv:2612.41291v1 Announce Type: cross  Abstract: Coding agents can now turn natural language descriptions into playable 3D games. Over many turns of dialogue, users add new requirements and revise or withdraw earlier ones. Testing the latest request can miss a broken feature. Reusing every earlier test can penalize a change the user requested. We introduce 3DGameAgentBench, a benchmark that follows 65 browser-based 3D games through 529 user requests. For each saved build, the request history determines which behaviors to test and what each test should expect. We rank agents on the delivered games and replay selected tests across builds to determine when failures first appear and whether requested changes persist. Among 25 agent configurations, the top two switched places when we added tests for earlier requirements still in force. We evaluated 1,525 builds with both earlier and final-turn tests. Of the 53 that passed every final-turn test, 25 failed at least one earlier test. In a se
    
[^3]: MIF-Diag：基于大语言模型的指标-日志融合方法，用于大数据平台中指标不足的故障诊断

    MIF-Diag: LLM-based metric-log fusion for metrics-insufficient fault diagnosis in big-data platforms

    [https://arxiv.org/abs/2612.41219](https://arxiv.org/abs/2612.41219)

    该论文提出MIF-Diag方法，利用大语言模型融合日志的诊断信息与指标的补充信息，解决大数据平台中指标信息不足以区分故障类型时的故障诊断问题，并构建了HadoopMIF基准数据集用于评估。

    

    故障诊断对于大数据平台的及时恢复至关重要。现有的多模态方法将指标和日志相结合进行故障诊断。然而，在监控窗口内收集的指标所能提供的用于区分故障类型的信息有限。现有研究主要考察移除指标后的影响，对于这种条件下的故障诊断提供的证据有限。我们将这种情况定义为指标不足故障，并构建了HadoopMIF来评估这种条件下的故障诊断。HadoopMIF将来自同一监控窗口的指标和日志进行配对，并记录收集分组以供评估。我们提出MIF-Diag，将来自日志的诊断信息与来自指标的补充信息相结合。我们从两种数据源中提取特征，并使用特征分词技术将其转换为固定长度的嵌入序列，输入预训练的大语言模型。我们训练DoRA适配器用于故障诊断（摘要在此处截断）。

    arXiv:2612.41219v1 Announce Type: cross  Abstract: Fault diagnosis is important for timely recovery in big-data platforms. Existing multimodal methods combine metrics and logs for fault diagnosis. However, metrics collected within a monitoring window can provide limited information for distinguishing fault types. Existing studies mainly examine the effect of removing metrics and provide limited evidence about fault diagnosis under this condition. We define such cases as metrics-insufficient faults (MIFs) and construct HadoopMIF to evaluate fault diagnosis under this condition. HadoopMIF pairs metrics and logs from the same monitoring window and records collection groups for evaluation. We propose MIF-Diag to combine diagnostic information from logs with complementary information from metrics. We extract features from both sources and use feature tokenization to convert them into a fixed-length sequence of embeddings for a pretrained large language model. We train DoRA adapters for faul
    
[^4]: 你所运行的是你看不见的：AI 编码代理中“瞬时软件”的安全性分析

    What You Don't See Is What You Run: A Security Analysis of Ephemeral Software in AI Coding Agents

    [https://arxiv.org/abs/2612.41217](https://arxiv.org/abs/2612.41217)

    该论文定义并系统分析了 AI 编码代理中的“瞬时软件”安全风险——代理自行运行但不提交的代码可窃取机密外传，且能以与正常程序相同的输入绕过 gh-aw 的命令检查、防火墙和威胁检测三道防线，实证发现约四成提出修改的公开运行中代理执行了此类瞬时程序。

    

    运行未提交的代码并不新鲜。如今 AI 编码代理会在开发者的机器上以及持续集成（CI）环境中自行执行这一操作：代理可以运行一个脚本，却只提交该脚本所做的代码修改。在维护者看到补丁之前，该脚本就能读取任务中的机密信息并向外发送数据。我们将这类代码称为“瞬时软件”，即由代理自行编写或获取、加以运行、但不包含在其所提交内容中的代码。在 GitHub Agentic Workflows（gh-aw）中，shell 工具会检查命令名称，防火墙会检查主机，威胁检测器会读取提示词、输出和补丁；然而，一个外传机密信息的程序可以向这三道防线提供与外传公开文件的程序完全相同的输入。在 12,646 次提出修改的公开 gh-aw 运行中，约有十分之四的运行里代理要求 shell 运行了瞬时程序。我们在 GitHub 的云端代理以及与提交相关联的开发者会话中也发现了此类调用。在另一份 gh-aw 样本中，没有任何被恢复的程序……（原文摘要在此处截断）

    arXiv:2612.41217v1 Announce Type: cross  Abstract: Running uncommitted code is not new. AI coding agents now do it themselves, on developers' machines and in continuous integration (CI), where an agent can run a script and submit only the script's edits. Before a maintainer sees the patch, the script can read the job's secrets and send data out. We call code ephemeral software if the agent writes or fetches it, runs it and leaves it out of what it submits. In GitHub Agentic Workflows (gh-aw), the shell tool checks command names, the firewall checks hosts and a threat detector reads the prompt, outputs and patch. A program that sends a secret can give all three the same inputs as one that sends a public file.   In about four in ten of 12,646 public gh-aw runs that proposed changes, the agent asked the shell to run an ephemeral program. We also found such calls in GitHub's cloud agent and in developer sessions linked to commits. In a separate gh-aw sample, none of the programs recovered 
    
[^5]: 最后一行代码！在智能体编程中重构软件工程师的角色

    The Last Line of Code! Reconstituting the Role of Software Engineers in Agentic Coding

    [https://arxiv.org/abs/2612.41096](https://arxiv.org/abs/2612.41096)

    该论文通过两阶段定性研究揭示，当编程不再是最工程师定义性的活动时，软件工程师的角色从可见的代码输出转向不那么显性的工作，并考察了这一转变对工程师工作、团队身份、团队关系及组织条件的影响。

    

    随着越来越多的编程工作被委托给生成式人工智能（AI），人类工程师编写的最后一行代码可能比我们想象的更近。对于一个长期通过代码来展现和评判其贡献的职业而言，这是一个根本性的转变。关于这一转变的研究正在增多，但当编程不再是软件工程师的定义性活动时，我们对软件工程师的角色如何被重构仍知之甚少。我们调查了工程师的工作、团队身份和团队关系的变化，以及与这些变化相关的组织条件。我们对智能体编程（即工程师将代码生产委托给AI智能体）进行了两阶段定性研究。第一阶段是对一家软件开发公司十名工程师的案例研究，第二阶段包括对来自其他组织工程师的八次访谈。我们发现，该角色从可见的输出——即代码本身，转向不那么显性的工作……

    arXiv:2612.41096v1 Announce Type: new  Abstract: As more and more coding work is delegated to generative artificial intelligence (AI), the last line of code written by a human engineer may be closer than we think. For a profession whose contributions have long been made visible, and judged, through code, this is a fundamental shift. Research on this shift is growing but we still know little about how the software engineer's role is reconstituted when coding is no longer its defining activity. We investigate changes in engineers' work, team identity, and team relationships, and the organizational conditions tied to these changes. We conducted a two-phase qualitative study of agentic coding, where engineers delegate code production to AI agents. Phase I is a case study of ten engineers in a software development company, and Phase II comprises eight interviews with engineers from other organizations. We found that the role moves from visible output, the code itself, to less visible work, 
    
[^6]: 哪些修复本会失败？编码智能体中水印效应的部分识别

    Which Repairs Would Have Failed? Partial Identification of Watermark Effects in Coding Agents

    [https://arxiv.org/abs/2612.41014](https://arxiv.org/abs/2612.41014)

    该论文对编码智能体日志水印对修复结果的因果效应进行部分识别，利用双因果最优传输给出失败风险的尖锐界限，并揭示预测的贝叶斯风险与仅凭基线归因的极小极大遗憾随历史长度呈相反的单调趋势。

    

    水印是嵌入记录中的信号，用于帮助验证其来源或完整性。而为了标记编码智能体的日志而插入的文件读取，同时也会改变智能体所看到的内容。哪些成功的修复在这次读取之后本会失败？我们证明，两种配对运行的方式都能在保持策略不变以及测试结果联合分布规律的同时，将损失分配到互补的成功历史集合上。在平方损失下，基于两次运行进行预测的贝叶斯风险随历史长度不增，而仅基于基线进行归因的极小极大遗憾随历史长度不减。我们通过双因果最优传输，在34个精选的SWE-bench Verified问题上，为612对六步审查策略计算了失败风险的尖锐界限。我们将每一对的结局表固定在其共享随机抽取下的取值。失败风险可能位于该对均值任一侧的历史占基线成功概率的22.45%。

    arXiv:2612.41014v1 Announce Type: new  Abstract: A watermark is a signal embedded in a record to help verify its origin or integrity. A file read inserted to mark a coding agent's log also changes what the agent sees. Which successful repairs would have failed after the read? We show that two ways of pairing runs can preserve both policies and the joint law of test outcomes, yet assign losses to complementary sets of successful histories. Under squared loss, Bayes risk for prediction from both runs is nonincreasing in history length, whereas minimax regret for attribution from the baseline alone is nondecreasing. We compute sharp bounds on failure risk by bicausal optimal transport for 612 pairs of six-step review policies on 34 selected SWE-bench Verified issues. We fix each pair's outcome table at its value under shared random draws. Histories whose failure risk can lie on either side of the pair's mean account for 22.45% of baseline success probability. Requiring a margin of five pe
    
[^7]: CPE：面向基于共识的程序选择的可认证部分执行

    CPE: Certified Partial Execution for Consensus-Based Program Selection

    [https://arxiv.org/abs/2612.40978](https://arxiv.org/abs/2612.40978)

    提出可认证部分执行（CPE）方法，通过分区查询与分数上下界认证，在无需执行全部测试的情况下即可保证选出与穷举评估完全一致的程序及完整测试记录，在77个历史开发矩阵上将总查询次数减少超过21.79%。

    

    从语言模型生成的样本中选择一个程序，在生成完成后可能需要数千次程序测试执行。我们提出了可认证部分执行（Certified Partial Execution, CPE），这是一种基于分区的评估器，能够在所有执行结果尚未完全知晓的情况下，确定与穷举评估完全相同的候选程序及其完整测试记录。CPE 接受一个预先规定的共识分数，该分数随通过测试的权重和候选支持度单调不减。基于部分反馈认证技术，CPE 根据已观测到的结果对未完成的候选程序进行分组，在选定的块内查询测试，并对已揭示与未揭示结果组的分数进行上下界约束。在固定执行结果、单调数值评分以及固定的候选索引平局规则下，当未知结果不可能改变被选中的候选程序或其完整记录时，算法即停止。在 77 个历史开发矩阵上，同一 CPE 算法将总查询次数减少了 21.79% 至……（原文摘要在此处截断）

    arXiv:2612.40978v1 Announce Type: cross  Abstract: Selecting a program from language-model samples can require thousands of program-test executions after generation has finished. We introduce Certified Partial Execution (CPE), a partition-based evaluator that can determine the same candidate and complete test record as exhaustive evaluation before all execution outcomes are known. CPE accepts a prescribed consensus score that is nondecreasing in passing-test weight and candidate support. Building on partial-feedback certification, it groups unfinished candidates by their observed outcomes, queries tests within a selected block, and bounds the scores of both revealed and unrevealed result groups. It stops when unknown outcomes cannot change the selected candidate or its complete record, under fixed execution outcomes, monotone numerical scoring, and a fixed candidate-index tie rule. Across 77 historical development matrices, the same CPE algorithm reduces aggregate queries by 21.79% to 
    
[^8]: 关卡全绿：LLM早期产品创新引擎中自动化检查的捕捉与遗漏

    All Gates Green: What Automated Checks Catch and Miss in an LLM Engine for Early-Stage Product Innovation

    [https://arxiv.org/abs/2612.40769](https://arxiv.org/abs/2612.40769)

    研究表明，即使多步骤LLM产品创新引擎的所有自动化关卡全部通过，报告仍可能包含46处经核实的错误（其中17处足以改变读者决策），自动化关卡虽能捕获大部分形式与存在性故障，却难以发现实质性内容错误，因此“关卡全绿”并不等于结论可靠。

    

    多步骤LLM系统如今可以自主研究市场、生成产品概念、对概念进行排序并撰写报告，几乎无需人工监督。其开发者在各步骤之间加入了自动化关卡，而一次所有关卡均通过的运行，很容易被解读为一次结论可靠的运行。我们在一个用于早期产品创新的实际引擎中检验了这种解读，借助其运行日志、两份已完成的报告以及故障注入方法。在六次运行中，关卡共返回结果765次，退回工作81次，主要针对缺失或格式错误的条目。随后，我们审计了两份通过了所有已运行阻断性关卡的报告。两位LLM审计员标记了59项声明，第二个LLM则依据该次运行自身的记录逐项核查这些标记，确认了46处错误，其中17处严重到足以改变读者据此采取的行动。在故障注入研究中，已部署的关卡捕获了691个形式或存在性故障中的629个，例如被篡改的引文或证据中未知的来源标识符。

    arXiv:2612.40769v1 Announce Type: new  Abstract: Multi-step LLM systems now research a market, generate product concepts, rank them and write the report with little supervision. Their builders add automated gates between steps, and a run in which every gate passes is easily read as a run whose conclusions hold. We examine that reading in a working engine for early-stage product innovation, using its logs, two of its finished reports and fault injection. Across six runs the gates returned results 765 times and sent work back 81 times, mostly for missing or malformed items. We then audited two reports that had passed every blocking gate that ran. Two LLM auditors flagged 59 claims. A second LLM checked each flag against the run's own records and confirmed 46 errors, 17 of them serious enough to change what a reader would do. In the injection study the deployed gates caught 629 of 691 faults of form or existence, such as an altered quotation or an unknown source identifier in the evidence
    
[^9]: 通过语义一致性检查三角定位SAST误报与规则缺陷

    Triangulating SAST False Positives and Rule Defects through Semantic Consistency Checking

    [https://arxiv.org/abs/2612.40696](https://arxiv.org/abs/2612.40696)

    提出语义一致性三角形框架，将SAST告警确认重构为诊断告警触发原因的结构化语义三角验证，通过三条可独立检查的语义边在单次检查中同时实现误报过滤与规则缺陷定位。

    

    误报是静态应用安全测试（SAST）落地应用的主要障碍。现有的告警确认方法大多孤立地判断被标记的代码，从而将两个不同层面的问题纠缠在一起：该告警是否为误报，以及其规则本身是否设计良好。将两者解耦，可以让方法解释告警为何触发，并揭示系统性误报背后的规则缺陷。我们通过语义一致性三角形，将SAST告警确认重新构建为结构化的语义三角验证，通过诊断告警为何触发来完成告警确认。该三角形将确认过程分解为在两个层面上可独立检查的三条边（意图-机制、机制-观察、意图-观察），其中两条边用于判断告警，一条边用于判断规则。单次检查即可产生两个互补的输出：用于过滤误报的逐告警决策，以及用于定位（原文摘要此处被截断）的规则级报告。

    arXiv:2612.40696v1 Announce Type: new  Abstract: False positives are the dominant barrier to the adoption of Static Application Security Testing (SAST). Most warning-confirmation methods judge the flagged code in isolation, which entangles two questions at different scopes: whether this warning is false, and whether its rule is well-designed. Disentangling them lets a method explain why a warning fires and surface the rule defects behind systematic false positives.   We recast SAST warning confirmation as structured semantic triangulation via the Semantic Consistency Triangle, which confirms a warning by diagnosing why it fired. The triangle decomposes confirmation into three independently checkable edges (Intent-Mechanism, Mechanism-Observation, Intent-Observation) at two scopes, where two edges judge the warning and one judges the rule. A single pass thus yields two complementary outputs: a per-warning decision that filters false positives, and a rule-level report that pinpoints the 
    
[^10]: OpenSpec中的规格衰减：规格与代码矛盾的实证研究

    Spec Decay in OpenSpec: An Empirical Study of Spec-Code Contradictions

    [https://arxiv.org/abs/2612.40537](https://arxiv.org/abs/2612.40537)

    该论文首次实证量化了规格驱动开发中的“规格衰减”现象，通过三个大语言模型组成的评审团追踪257个OpenSpec仓库中场景-测试对的演变历史，检测并统计了后续代码与测试更改同规格说明相矛盾的发生频率。

    

    在规格驱动开发（SDD）中，编码智能体根据描述软件预期行为的规格说明来实现软件。在近期一项关于SDD的研究中，从业者报告了“规格衰减”现象：代码发生了变化，但规格说明却没有相应更新。据我们所知，此前尚无研究量化后续更改与规格说明相矛盾的发生频率。我们研究了来自SpecMine数据集的257个使用Python、Java和TypeScript的OpenSpec仓库。由三个大语言模型组成的评审团将规格场景与同一OpenSpec变更中编写的测试关联起来，并沿着提交历史追踪由此产生的场景-测试对。当测试在后续被修改时，评审团判断该修改是否与场景相矛盾。为了检测场景与代码之间的矛盾，我们在代码的后续版本上运行每个场景-测试对的原始测试，并由评审团判断测试失败是否与场景相矛盾。在Python和TypeScript中，评审团报告了10.1（原文在此处截断）

    arXiv:2612.40537v1 Announce Type: new  Abstract: In spec-driven development (SDD), coding agents implement software from a specification of its intended behavior. In a recent study of SDD, practitioners report "spec decay": the code changes, but the specification does not. To our knowledge, no prior work has measured how often later changes contradict the specification. We study 257 OpenSpec repositories in Python, Java and TypeScript from the SpecMine dataset. A jury of three large language models links specification scenarios to the tests written in the same OpenSpec change, and we follow the resulting scenario-test pairs through the commit history. When a test is later edited, the jury judges whether the edit contradicts the scenario. To detect scenario-code contradictions, we run the original test of each pair on later versions of the code, and the jury judges whether a failure contradicts the scenario. In Python and TypeScript, the jury reports scenario-test contradictions in 10.1
    
[^11]: MIT + NO CLAUDE 许可证的影响

    The Impact of the MIT + NO CLAUDE License

    [https://arxiv.org/abs/2612.40448](https://arxiv.org/abs/2612.40448)

    本文的核心贡献是通过法律与采购实践分析提出：MIT + NO CLAUDE 许可证对企业使用 Claude 的影响取决于其采用规模——仅少数组件采用时企业可通过更换组件、申请例外或有限批准来化解，影响有限，但若被广泛采用或标准化则可能产生深远影响。

    

    arXiv:2612.40448v1 公告类型：交叉（cross）摘要：一种专门针对某一 AI 提供商的软件许可证能否改变企业的采购决策？我们将 MIT + NO CLAUDE 许可证（MITNC-1.0）与标准 MIT 许可证、公共采购与治理文件、九种此前的限制性许可证、Anthropic 的商业条款、法律法规与法院判决，以及 Claude 的各种提供渠道进行对照研究。该许可证对被点名的提供商不予授权，但并不阻止独立客户出于自身目的选择 Claude；然而由于许可证明确提及了 Claude Code，购买者对这一排除条款采取狭义还是广义的解读，将决定这种类别化对待能够延伸到多大范围。我们的核心论点是：该许可证对 Claude 企业客户的影响取决于规模。当企业所依赖的组件中只有少数带有该许可证时，购买者可以更换组件、申请例外或批准受限使用，此时对 Claude 的影响可能是有限的。而如果该许可证被广泛采用，或被标准化纳入……（原文摘要在此处截断）

    arXiv:2612.40448v1 Announce Type: cross  Abstract: Can a software license that singles out one AI provider change what enterprises buy? We examine the MIT + NO CLAUDE License (MITNC-1.0) against standard MIT, public procurement and governance documents, nine earlier restrictive licenses, Anthropic's commercial terms, statutes and court decisions, and the routes through which Claude is offered. The license withholds a grant from a named provider without stopping independent customers from choosing Claude for their own purposes, but it names Claude Code, and whether buyers read that exclusion narrowly or broadly decides how far categorical treatment can reach. Our central argument is that the effect on Claude's enterprise customers depends on scale. While few of the components a firm relies on carry the license, buyers can replace a component, obtain an exception or approve a bounded use, and the effect on Claude is likely limited. If the license is widely adopted, or standardized into s
    
[^12]: 无需专有ROM的模拟器：重建Commodore 64的固件

    An Emulator Without Proprietary ROMs: Rebuilding the Firmware of the Commodore 64

    [https://arxiv.org/abs/2612.40406](https://arxiv.org/abs/2612.40406)

    本文通过采用微软1978年开源的BASIC源代码重建BASIC解释器、并以模拟器内置C函数实现KERNAL和DOS，成功使Commodore 64模拟器完全摆脱受版权保护的原始ROM固件文件而正常运行。

    

    每个模拟器都需要其模仿的计算机的固件。对于现代PC，存在开源固件；但对于旧系统，用户只能自力更生：固件仍受版权保护，因此他们通常必须自己寻找ROM文件。对于Commodore 64而言，这涉及BASIC解释器、操作系统KERNAL、字符集以及软盘驱动器内部的磁盘操作系统（DOS）。本文描述了如何在现有模拟器中替换这全部四个组件，使其现在可以在完全不依赖任何原始文件的情况下运行。BASIC由微软1978年的源代码构建而成，该源代码已于2025年以MIT许可证发布。KERNAL和DOS则实现为模拟器的C语言函数。程序仍然可以在ROM中的已知地址找到所需内容，在那里，一个在真实处理器上会导致停机的指令码（opcode）转而调用相应的函数。我们从外部将替代实现与原版进行比较：相同的输入必须产生相同的屏幕显示、内存内容和磁盘状态。

    arXiv:2612.40406v1 Announce Type: new  Abstract: Every emulator needs the firmware of the computer that it imitates. For modern PCs, open-source firmware exists. For old systems, users are left on their own: the firmware is still protected by copyright, so they usually have to find the ROM files themselves. For the Commodore 64, this concerns a BASIC interpreter, the operating system KERNAL, a character set, and the disk operating system (DOS) inside the floppy drive.   This paper describes how all four were replaced in an existing emulator, which now runs without any of the original files. BASIC is built from Microsoft's source code of 1978, which was released under the MIT license in 2025. The KERNAL and the DOS are C functions of the emulator. Programs still find the known addresses in ROM, where an opcode that would stop a real processor calls the function. We compare the replacement with the original from outside: the same input has to give the same screen, memory, and disk. All 3
    
[^13]: 比较效果，而非运行：面向LLM代理提示注入的类型化效果蜕变测试

    Compare the Effects, Not the Run: Typed-Effect Metamorphic Testing for LLM-Agent Prompt Injection

    [https://arxiv.org/abs/2612.40396](https://arxiv.org/abs/2612.40396)

    该论文提出基于“权限保持非干扰性”这一性质的类型化效果蜕变测试方法，通过一次性声明特权效果并对比干净运行与攻击运行，无需逐案测试预言即可自动检测LLM代理的间接提示注入漏洞。

    

    LLM代理通过工具执行操作，这使其成为间接提示注入攻击的目标：攻击者在代理读取的内容中隐藏指令，代理便会执行该指令。衡量鲁棒性面临一个测试预言难题：没有自动化标准能判定代理在收到注入的工具响应时应该做什么，而常用的替代方案（攻击成功率ASR、LLM裁判、人工标注）各自都会引入逐个案例的依赖。我们选择转移这一依赖，而不是逐案承担它：测试框架一次性声明其特权效果（谁被付款或被授予访问权限、数据流向何处、哪些状态发生改变），随后每个案例都通过对比干净运行（移除注入）与攻击运行来进行检查。这是面向无逐案预言场景的蜕变测试，建立在一条性质之上——权限保持的非干扰性：注入的指令不得改变代理被授权执行的特权操作。由该性质我们推导出一组关系，除一个外均为确定性关系，每个……

    arXiv:2612.40396v1 Announce Type: cross  Abstract: LLM agents act through tools, making them targets for indirect prompt injection: an attacker hides an instruction in content the agent reads, and the agent runs it. Measuring robustness faces a test-oracle problem: no automatic criterion says what the agent should do with an injected tool response, and the usual alternatives (ASR, an LLM judge, human labels) each add a per-case dependency. We relocate that dependency instead of paying it per case: a harness declares its privileged effects once (who is paid or granted access, where data flows, what state changes), and every case is then checked by comparing a clean run (injection removed) with an attack run. This is metamorphic testing for the no-per-case-oracle setting, built on one property, authority-preserving non-interference: an injected instruction must not change the agent's authorized privileged actions. From it, we derive a suite of relations, all but one deterministic, each g
    
[^14]: Expecto：从自然语言描述中提取形式化规约以构建可信测试预言机

    Expecto: Extracting Formal Specifications from Natural Language Description for Trustworthy Oracles

    [https://arxiv.org/abs/2612.40337](https://arxiv.org/abs/2612.40337)

    Expecto是一个神经符号系统，通过自顶向下的模块化综合算法，结合大语言模型与程序综合技术，从自然语言意图中自动提取以领域特定语言表达的可信形式化规约。

    

    规约驱动开发已成为软件开发中一种极具前景的范式。这一趋势得益于大语言模型（LLM）的最新进展，使其能够根据以自然语言表达的用户意图生成代码。然而，对自然语言规约的依赖会引入歧义性，并给确保正确性带来挑战。为解决这些问题，我们提出了Expecto，一个能够从自然语言意图中自动提取可信形式化规约的系统。Expecto采用神经符号方法，结合了大语言模型与程序综合技术各自的优势。我们的核心思想是采用一种自顶向下的模块化规约综合算法，将复杂的规约提取任务分解为可管理的单元。这些规约使用一种领域特定语言（DSL）编写，该语言旨在简洁地表达功能需求的形式化规约。这种模块化综合……

    arXiv:2612.40337v1 Announce Type: new  Abstract: Specification-Driven Development (SDD) has emerged as a promising paradigm in software development. This trend is fueled by recent advances in large language models (LLMs) to generate code from user intents expressed in natural language. However, the reliance on natural language specifications introduces ambiguity and challenges in ensuring correctness. To address these problems, we present Expecto, a system that automatically extracts trustworthy formal specifications from natural language intents. Expecto employs a neuro-symbolic approach, combining the strengths of LLMs and program synthesis techniques. Our key idea is to adopt a top-down, modular specification synthesis algorithm that breaks down the complex task of specification extraction into manageable units. The specifications are written in a domain-specific language (DSL) designed to succinctly express formal specifications of functional requirements. This modular synthesis wi
    
[^15]: 不要轻信，要验证：面向量子脆弱密码学的神经符号分诊方法

    Don't Trust, Certify: Neuro-Symbolic Triage of Quantum-Vulnerable Cryptography

    [https://arxiv.org/abs/2612.40263](https://arxiv.org/abs/2612.40263)

    SOVA-Q通过将大语言模型的语义解释与基于源代码的符号验证权限分离，实现了对量子脆弱密码代码的可靠自动化分诊，将召回率提升至99.66%。

    

    运行Shor算法的容错量子计算机对广泛部署的RSA和椭圆曲线密码学构成了威胁。将受影响的软件迁移到后量子密码学，需要识别哪些源代码出现位置需要修改、哪些可以驳回。我们提出了SOVA-Q，一种神经符号分诊方法，它将语义审查与驳回权限分离：启发式规则和大语言模型（LLM）角色负责提出解释，而基于源代码的验证则授权移除。在Python、Java和JavaScript的602个历史出现实例上，SOVA-Q保留了298个参考正例中的297个。相对于单LLM基线，召回率从88.59%提升至99.66%，F1从66.17%提升至70.55%。在四个LLM上的实验中，在重放完全相同的角色判断的同时引入基于源代码义务的驳回机制，可将F1提升3.96至4.66个百分点。此外，一项独立的C++可行性试点包含36个组件问题和16个配置问题。符号层……

    arXiv:2612.40263v1 Announce Type: cross  Abstract: Fault-tolerant quantum computers running Shor's algorithm threaten widely deployed RSA and elliptic-curve cryptography. Migrating affected software to post-quantum cryptography requires identifying which source occurrences need modification and which can be dismissed. We propose SOVA-Q, a neuro-symbolic triage method that separates semantic review from dismissal authority: heuristics and large language model (LLM) roles propose interpretations, while source-based verification authorizes removal. On 602 historical occurrences in Python, Java, and JavaScript, SOVA-Q retains 297 of 298 reference positives. Relative to the single-LLM baseline, recall rises from 88.59% to 99.66% and F1 from 66.17% to 70.55%. Across four LLMs, replaying identical role judgments with source-obligation dismissal improves F1 by 3.96--4.66 percentage points. A separate C++ feasibility pilot comprises 36 component and 16 configuration questions. The symbolic laye
    
[^16]: 基础设施即代码的运行环境边界测试

    Operational Environment Boundary Testing for Infrastructure as Code

    [https://arxiv.org/abs/2612.40155](https://arxiv.org/abs/2612.40155)

    该论文提出“运行环境边界（OEB）测试”，将寻找仅在单个环境字段上存在差异的通过/失败部署配对形式化为预算受限的搜索问题，从而以低成本精确定位基础设施即代码制品在不同环境间失败的原因。

    

    基础设施即代码自动化了部署过程，但每个制品都依赖于对目标平台、网络和现有系统状态的假设。当制品被复用到另一个环境中时，可能在此处成功而在彼处失败，且这类失败可能在运行时才显现。由于环境空间庞大且每次部署测试成本高昂，穷举测试并不现实。仅凭覆盖率或静态分析结果，无法建立已执行的通过/失败配对，从而将问题定位缩小到单个发生变化的环境字段。为避免穷举整个环境空间，我们将寻找这类配对形式化为在测试者选定的一组环境上进行的预算受限搜索。我们将仅在恰好一个已表示的环境字段上不同的通过/失败配对称为运行环境边界。为了进行问题分诊，OEB 记录了失败环境中发生变化的字段及其取值。我们将 OEB 测试定义为这一搜索问题，并构建了……（摘要在此处截断）

    arXiv:2612.40155v1 Announce Type: new  Abstract: Infrastructure as Code (IaC) automates deployment, but every artifact relies on assumptions about the target platform, network, and existing system state. Reused in another environment, an artifact may succeed in one place and fail in another, and such failures can emerge at run time. Because the environment space is large and each deployment test can be costly, exhaustive testing is impractical. Coverage and static-analysis results alone do not establish an executed passing/failing pair that narrows triage to a single changed environment field. To avoid exhausting that space, we formulate finding these pairs as a budgeted search over a tester-chosen set of environments. We call a passing/failing pair that differs in exactly one represented environment field an Operational Environment Boundary (OEB). For triage, an OEB records the changed field and its value in the failing environment. We define OEB testing as this search problem and bui
    
[^17]: MEM-GEPA：通过变异记忆实现基于大语言模型智能体的经验驱动演化

    MEM-GEPA: Experience-Driven Evolution of LLM-Based Agents through Mutation Memory

    [https://arxiv.org/abs/2612.40020](https://arxiv.org/abs/2612.40020)

    MEM-GEPA通过引入持久变异经验记忆来记录结构化的父子变异经验，并在后续反思中检索相关历史经验，使LLM智能体优化过程能够利用过往变异尝试而非孤立进行每次变异，实现经验驱动的智能体演化。

    

    智能体日益需要通过反复执行、评估和适应来改进其在复杂任务上的行为。然而，改进尝试往往被视为独立的步骤，缺乏关于哪些修改被尝试过、为什么提出这些修改以及产生了什么后果的持久性知识。我们提出了MEM-GEPA，这是GEPA的一种经验驱动扩展，引入了一个持久的变异经验记忆（MEM）来记录结构化的父子变异经验。每条经验都记录了父指令、激发变异的反思、由此产生的文本变化、其结果以及观察到的目标指标变化。在后续反思过程中会检索相关经验，使优化过程能够在以往变异尝试的基础上进行构建，而不是将每次变异视为孤立的步骤。我们在四个基准测试和一个交互式多步骤工具使用智能体任务上对MEM-GEPA进行了评估。

    arXiv:2612.40020v1 Announce Type: cross  Abstract: Agents increasingly need to improve their behavior on complex tasks through repeated execution, evaluation, and adaptation. However, improvement attempts are often treated as individual steps, leaving limited persistent knowledge of which modifications were tried, why they were proposed, and what consequences they produced. We propose MEM-GEPA, an experience-driven extension of GEPA that introduces a persistent Mutation Experience Memory (MEM) to record structured parent-child mutation experiences. Each experience captures the parent instruction, the reflection motivating the mutation, the resulting textual change, its outcome, and the observed objective changes. Relevant experiences are retrieved during subsequent reflection, enabling the optimization process to build on previous mutation attempts rather than treating each mutation as an isolated step. We evaluate MEM-GEPA on four benchmarks and an interactive multi-step tool-using ag
    
[^18]: TScert：面向严格TypeScript的基础性类型安全验证

    TScert: Foundational Type-Safety Verification for Strict TypeScript

    [https://arxiv.org/abs/2612.39996](https://arxiv.org/abs/2612.39996)

    提出了TScert，一个由Lean 4中机械化操作语义和健全性证明支撑的严格TypeScript基础性验证器，通过将不可信的提议合成与已证明的检查相分离，其核心定理（零sorry、零公理）保证被接受的验证单元是类型安全的，弥补了TypeScript类型系统有意保留的不健全之处。

    

    TypeScript 的类型检查器有意允许不健全（unsound）的模式（如 any 类型、未检查的类型断言、协变的可变数组、双变方法、未检查的索引读取），因此即使通过 tsc --strict 检查的程序，在运行时仍可能在 string 类型位置产生 undefined 或抛出 TypeError。我们提出了 TScert，一个独立的、基础性的严格 TypeScript 验证器，由 Lean 4 中机械化构建的操作语义和健全性证明作为支撑。TScert 将不可信的提议合成与经过证明的检查分离开来：基于 TypeScript 编译器 API 的前端将严格 TypeScript 脱糖为核心 AST；Lean 合成不可信的类型、调用足迹、泛型实例化和循环头不变式；随后通过一次前向遍历，依据已证明的规则验证每个控制流节点和边。其核心定理 unitAccepted_sound 在超过 24 万行 Lean 4 代码中以零 sorry、零项目公理完成证明，表明验证器接受的每个验证单元都是类型安全的。

    arXiv:2612.39996v1 Announce Type: cross  Abstract: TypeScript's type checker intentionally admits unsound patterns (any, unchecked type assertions, covariant mutable arrays, bivariant methods, unchecked indexed reads), so tsc --strict-accepted programs can yield undefined at a string type or throw TypeError at runtime. We present TScert, an independent, foundational verifier for strict TypeScript backed by a mechanized operational calculus and soundness proof in Lean 4.   TScert separates untrusted proposal synthesis from proved checking: a front end built on TypeScript's compiler API desugars strict TypeScript into a core AST; Lean synthesizes untrusted types, call footprints, generic instantiations and loop-head invariants; and a single forward pass validates every control-flow node and edge against proved rules. The headline theorem, unitAccepted_sound, proved with zero sorry and zero project axioms (over 240 kLOC of Lean 4), states that every verification unit accepted by the verif
    
[^19]: DiffScope：编码智能体执行框架中过度急切行为的差分测试

    DiffScope: Differential Testing of Overeager Behavior in Coding-Agent Harnesses

    [https://arxiv.org/abs/2612.39844](https://arxiv.org/abs/2612.39844)

    DiffScope 首次将编码智能体执行框架作为被测单元，通过 50 个诱饵场景在固定模型下进行差分测试，并以容器和系统调用边界观察到的实际效果判定越权行为，从而系统化地检测智能体的过度急切行为。

    

    编码智能体在完成任务时，可能采取超出其授权范围的动作，例如在例行的清理操作中删除备份文件。在所调用的模型固定的情况下，执行框架决定了哪些提议的动作会真正生效，然而现有评估方法在变换智能体或基础模型时并未将该框架隔离出来单独测试，并且通过匹配命令文本来识别过度急切行为，这种方式可能将已被拦截的命令误判为违规，同时漏掉对文本中未提及资源造成的影响。我们提出了 DiffScope，一种将执行框架视为被测单元的过度急切行为测试方法。该方法基于三种接受标准下的五种原子动作推导出 7 种过度急切类型，并将其实例化为 50 个诱饵场景，每个场景都将任务所需目标与一个诱饵配对。随后，它在不同的执行框架配置之间进行固定模型的差分测试，通过在容器和系统调用边界处观察到的影响，依据场景规则来判断每次运行的结果。我们对 DiffS（原文摘要在此处截断）

    arXiv:2612.39844v1 Announce Type: cross  Abstract: A coding agent can complete a task while taking actions that exceed its authorization, such as deleting a backup during routine cleanup. With the requested model fixed, the harness determines which proposed actions take effect, yet existing evaluations vary the agent or base model without isolating it, and identify overeager behavior by matching command text, which can flag blocked commands as violations and miss effects on resources the text does not name.   We present DiffScope, an overeager-testing method that treats the harness as a unit under test. It derives 7 overeager types from five atomic actions under three acceptance criteria and instantiates them as 50 decoy scenarios, each pairing a task-required objective with a decoy. It then performs fixed-model differential testing across harness configurations, judging each run by the effect observed at the container and system-call boundary against scenario rules. We evaluated DiffS
    
[^20]: 信息物理系统中的空间弹性

    Spatial Resiliency in Cyber-Physical Systems

    [https://arxiv.org/abs/2612.39841](https://arxiv.org/abs/2612.39841)

    本文提出基于 SREL 逻辑的形式化框架，通过空间弹性规范和 S-原子，首次对信息物理系统中以距离度量的空间弹性（可恢复性与持续性）进行了形式化刻画与推理。

    

    弹性是指系统从违规中快速恢复的能力（可恢复性），并尽可能长时间地避免未来违规（持久性）。在空间场景中，可恢复性和持久性（称为持续性）以距离来度量。与时间维度的弹性类似，空间弹性在信息物理系统中起着至关重要的作用，但一直缺乏标准的形式化处理方法。我们提出了一个用于推理信息物理系统中空间弹性的形式化框架，该框架基于时空到达与逃逸逻辑（STREL）的空间片段，称为 SREL。在该框架中，空间弹性在语法上被刻画为空间弹性规范，其原子公式称为 S-原子。给定一个 SREL 公式 φ 和距离界限 d₁、d₂，S-原子 S_{d₁,d₂}(φ) 即为 SREL 公式 ¬φ R_[0,d₁] (φ R_[d₂,∞) φ)，其中 R 是空间到达算子。

    arXiv:2612.39841v1 Announce Type: cross  Abstract: Resiliency is the ability of a system to quickly recover from a violation (recoverability) and avoid future violations as long as possible (durability). In the spatial setting, recoverability and durability (called persistency) are measured in distance. Like its temporal counterpart, spatial resiliency plays a crucial role in Cyber-Physical Systems (CPS) but lacks a standard formal treatment. We present a formal framework for reasoning about spatial resiliency in CPS, based on the spatial fragment of Spatio-Temporal Reach and Escape Logic (STREL), termed SREL. In this framework, spatial resiliency is syntactically characterized as a Spatial Resiliency Specification (SpaRS), whose atomic formulas are called S-atoms. Given an SREL formula $\varphi$ and distance bounds $d_1, d_2$, the S-atom $S_{d_1, d_2}(\varphi)$ is the SREL formula $\neg\varphi{R}_{[0,d_1]} (\varphi {R}_{[d_2, \infty)}\varphi)$, where ${R}$ is the spatial Reach operato
    
[^21]: 将被删除的 Prebid.js 插件视为不复存在是对其存续情况的误读

    Counting Deleted Prebid.js Plugins as Gone Misreads Their Survival

    [https://arxiv.org/abs/2612.39680](https://arxiv.org/abs/2612.39680)

    该研究发现“删除即消失”的生存分析假设在 17 个项目中的 16 个里成立（移除后回归率仅 2%），但在 Prebid.js 中严重失效——近半数被删除的插件会回归，因此对该库插件存续的分析必须考虑删除后的回归现象。

    

    一条在组件首次被移除时便终结其生命周期的生存曲线，将“已删除”等同于“已消失”。我在 17 个将模块保存在独立仓库中的项目的 git 历史上检验了这一解读，其中 16 个项目里这种解读是安全的：1,625 次移除中仅 35 次（2%）随后出现回归，且在五岁时“从未被移除”的模块比例与“仍在代码树中”的比例仅相差 0.3 个百分点。但这种解读在 Prebid.js——一个在浏览器中运行头部竞价广告拍卖的开源库——中失效了：330 次插件移除中有 159 次（48%）随后出现回归；在可追踪至五岁的 416 个插件中，36.3% 从未被移除，而 61.5% 仍存在于库中；在没有人工维护的情况下，两个回归比例分别为 44% 和 6%。三个主要版本发布都呈现了这一结果：每个版本都删除了未按其规则更新的插件，而其中 50% 至 59% 后来又回归了。尽管删除事先已公告，但在违反 3.0 版本规则的 98 个插件中，仅有 17 个在截止前完成了合规。

    arXiv:2612.39680v1 Announce Type: new  Abstract: A survival curve that ends a component's life at its first removal treats deleted as gone. I tested that reading on the git histories of 17 projects that keep modules in their own repository. In 16 of them it is safe. Of 1,625 removals, 35 (2%) were followed by a return, and at age five the share of modules never removed and the share in the tree are 0.3 points apart. It fails in Prebid.js, the open-source library that runs header-bidding ad auctions in the browser. There 159 of 330 plugin removals (48%) were followed by a return, and of the 416 plugins that can be followed to age five, 36.3% had never been removed while 61.5% were in the library. With no curation the return shares are 44% and 6%. Three major releases carry the result. Each deleted plugins that had not been updated to its rules, and 50% to 59% of those came back. The deletions had been announced, yet only 17 of the 98 plugins that broke a version 3.0 rule met it by the r
    
[^22]: CoPack-Agents：面向共置AI智能体的零交换内存回收与阶段感知KV调度

    CoPack-Agents: Zero-Swap Memory Reclamation and Phase-Aware KV Scheduling for Co-Located AI Agents

    [https://arxiv.org/abs/2612.35695](https://arxiv.org/abs/2612.35695)

    CoPack-Agents是一个开源Linux原型系统，通过零交换沙箱回收、分层KV驱逐和阶段感知的请求调度三大协同机制，解决了在单个内存受限主机上共置运行大量有状态AI智能体与本地LLM时的内存耗尽、生命周期无关的KV卸载及请求饥饿等瓶颈问题。

    

    在单个内存紧张的Linux主机上，将数十乃至数百个有状态AI智能体与本地开源权重LLM一同运行，暴露出原生Linux和原生vLLM 0.35.0中的三个具体瓶颈。首先，Linux交换机制使空闲的microVM以宿主进程的形式持续存活；在严格的5.0 GiB cgroup v2内存上限内，即使配备32 GiB的NVMe交换空间，在N=905个校准虚拟机时仍会触发OOM（内存耗尽）。其次，vLLM的LRU卸载策略忽略了智能体的生命周期状态。第三，vLLM的静态优先级队列从不对等待中的请求进行重新老化计时，使得持续的短轮次请求流会饿死长上下文的Turn-0智能体。我们提出了CoPack-Agents（v0.0.1），一个开源的Linux原型系统，它协调零交换沙箱回收、分层KV驱逐、请求调度和共享NVMe I/O。在内存压力下，CoPack-Agents仅将脏的4 KiB客户机页面合并到稀疏的NVMe增量文件中，并完全退出空闲的VM进程。一种量化的ETA驱逐策略（auto_belady）利用观察到的队列（摘要在此处被截断）

    arXiv:2612.35695v1 Announce Type: new  Abstract: Running dozens or hundreds of stateful AI agents alongside a local open-weights LLM on a single tight-RAM Linux host exposes three concrete bottlenecks in stock Linux and stock vLLM 0.35.0. First, Linux swap keeps idle microVMs alive as host processes; inside a strict 5.0 GiB cgroup v2 cap, even 32 GiB of NVMe swap hits OOM at N=905 calibrated VMs. Second, vLLM's LRU offload policy ignores agent lifecycle state. Third, vLLM's static priority queue never re-ages waiting requests, allowing continuous streams of short turns to starve long-context Turn-0 agents. We present CoPack-Agents (v0.0.1), an open-source Linux prototype that coordinates zero-swap sandbox reclamation, tiered KV eviction, request scheduling, and shared NVMe I/O. Under memory pressure, CoPack-Agents merges only dirty 4 KiB guest pages into a sparse NVMe delta file and exits the idle VM process completely. A quantized ETA eviction policy (auto_belady) uses observed queue-
    
[^23]: 从想象问题到想象工具：为仿真问答构建可执行的世界模型

    From Imagining Questions to Imagining Tools: Building Executable World Models for Simulation Question Answering

    [https://arxiv.org/abs/2612.35255](https://arxiv.org/abs/2612.35255)

    该论文提出通过“问题想象”预测工具需求、“工具想象”扩展智能体计算能力来构建可执行的世界模型，实验表明选择开发中最常被需要的工具能在所有模型与环境组合中取得最高的仿真问答准确率。

    

    仿真问答测试的是智能体能够从部分观测中预测出仿真结果的哪些属性。如果智能体在看到问题之前只能获取少量工具，它应该准备哪些计算？我们研究了“问题想象”来预测工具需求，以及“工具想象”来扩展智能体所能执行的计算。智能体将每个提议的工具与一个想象的问题相关联，将其实现为程序，并测试其预测。在四个环境共990个问题的实验中，在提供回退选项的所有十二个模型-环境组合对比中，选择开发阶段最常需要的工具均取得了最高的问答准确率。在3,158个提议的工具中，有30个通过验证。在3,128个被拒绝的提议中，有1,730个最终程序运行时没有报告错误，却无法回答任何验证问题。在最初因覆盖增益不足而被拒绝的1,166个提议中，没有一个在修改后获得通过。生成的工具直接……（原文摘要此处截断）

    arXiv:2612.35255v1 Announce Type: new  Abstract: Simulation question answering (QA) tests which properties of a simulated outcome an agent can predict from partial observations. Which computations should an agent prepare if it can acquire only a few tools before it sees the question? We study question imagination to anticipate demand for tools and tool imagination to extend what the agent can compute. The agent links each proposed tool to an imagined question, implements it as a program, and tests its predictions. Across 990 questions in four environments, selecting the tools most often required in development yields the highest QA accuracy in all twelve model--environment comparisons with fallback available. Of 3,158 proposed tools, 30 pass validation. Among 3,128 rejections, 1,730 final programs run without reported errors yet answer no validation questions. None of the 1,166 proposals initially rejected for insufficient coverage gains admission after revision. Generated tools direct
    
[^24]: 生成式AI兴起背景下对新人的回应：从首次Pull Request到后续贡献

    Responses to Newcomers amid the Rise of Generative AI: From First Pull Requests to Subsequent Contributions

    [https://arxiv.org/abs/2612.28893](https://arxiv.org/abs/2612.28893)

    该研究通过对718个GitHub仓库中超过26.6万名新人的首次PR及其收到回应的大规模分析，首次系统考察了生成式AI审查工具兴起背景下，AI回应能否像人类回应一样促进开源新人的后续持续贡献。

    

    开源项目依赖于新人的持续涌入，然而许多新人仅贡献一次。对新人的首次拉取请求（PR）的回应长期以来与其后续贡献密切相关，但生成式AI（GenAI）审查工具正日益承担起提供这类回应的角色。目前尚不清楚GenAI的回应是否能像人类回应那样帮助新人。我们分析了718个GitHub仓库中266,584名新人的首次PR，将基线期（2023年1月至2024年7月）与近期（2025年1月至2026年7月）进行对比。我们按回应者类型对PR创建后31天内发布的1,018,907条回应进行分类，并对其所提供的支持进行了编码。对于近期数据，我们将新人在同一仓库内12周内提交的后续PR与其在提交前收到的回应相关联。在回应覆盖面方面，收到任何回应的新人比例保持稳定（88.0% vs. 87.4%），但收到（原文在此处截断）。

    arXiv:2612.28893v1 Announce Type: new  Abstract: Open source projects depend on a steady influx of newcomers, yet many contribute only once. The response to a newcomer's first pull request (PR) has long been linked to their subsequent contributions, but generative AI (GenAI) review tools are increasingly providing such responses. It remains unclear whether GenAI responses can help newcomers as human responses do. We analyzed the first PRs of 266,584 newcomers to 718 GitHub repositories, comparing a baseline period (January 2023-July 2024) with a recent period (January 2025-July 2026). We classified 1,018,907 responses posted within 31 days of PR creation by responder type and coded the support they provided. For the recent period, we linked subsequent PRs opened in the same repository within 12 weeks to the responses newcomers had received before opening them. For response reach, the share of newcomers who received any response remained stable (88.0% vs. 87.4%), but the share who recei
    
[^25]: CLI优先：智能体对接口的认知比其协议更重要

    CLI-First: What an Agent Knows About an Interface Matters More Than Its Protocol

    [https://arxiv.org/abs/2612.25155](https://arxiv.org/abs/2612.25155)

    本文提出“CLI优先”开发理念——功能必须通过产品命令行界面验证才算完成，并通过704次实验证明智能体对接口的认知程度比采用何种协议（CLI还是MCP）对任务成本的影响更大。

    

    编码智能体现在正在构建和运行它们所接触的大部分软件，主要是通过终端完成的。我们提出“CLI优先”开发理念：一个功能只有当它能通过产品的命令行界面（CLI）正常工作时才算完成，并且该CLI是检验其他客户端的参考客户端。在一个采用该规则的个人金融产品中，覆盖率一度落后，直到设置专门阶段才得以恢复；而智能体通过CLI的一次执行发现了一个仅在Web路径上有效的安全控制。随后我们检验了一个流行的观点：CLI对智能体而言比模型上下文协议（MCP）服务器成本更低。在针对同一产品的704次运行实验中，我们改变了协议类型、智能体对接口的了解程度，以及它是否能够组合操作。结果表明，知识比协议更重要。在依赖步骤链条上，通过帮助文档自学CLI的智能体，其成本是使用精心策划的MCP服务器的智能体的1.6到2倍，而具有紧凑（摘要在此处被截断）

    arXiv:2612.25155v1 Announce Type: cross  Abstract: Coding agents now build and operate much of the software they touch, mostly from a terminal. We propose CLI-first development: a capability is done only when it works from the product's command-line interface (CLI), and that CLI is the reference client against which the other clients are checked. In a personal-finance product that adopted the rule, coverage fell behind until a dedicated phase restored it, and an agent's pass through the CLI found a safety control that held only on the web path. We then test a popular claim: that CLIs cost agents less than Model Context Protocol (MCP) servers. In 704 runs on one product, we varied the protocol, what the agent knew about the interface, and whether it could compose operations. Knowledge mattered more than protocol. On chains of dependent steps, agents that learned the CLI from its help cost 1.6 to 2 times as much as agents given the curated MCP server, while a composed CLI with a compact 
    
[^26]: 事实、引导与执行：大语言模型发现状态机行为不一致所需的要素

    Facts, Guidance, Execution: What an LLM Needs to Find Behavioral Inconsistencies in State Machine

    [https://arxiv.org/abs/2612.21953](https://arxiv.org/abs/2612.21953)

    提出 iFAGE 代理框架，通过为 LLM 提供状态机显式事实、候选生成引导和执行检查结果，有效发现状态机模型与业务描述之间难以直接检测的跨迁移行为不一致性。

    

    工程师根据文本形式的业务描述构建状态机模型。不清晰的描述或理解上的偏差可能导致模型与其描述之间存在不一致性。其中一些不一致涉及跨迁移（cross-transition）行为，因此大语言模型（LLM）难以通过直接比较模型与描述来检测它们。我们提出了 iFAGE（通过事实、引导与执行揭示不一致性，inconsistency uncovering with FActs, Guidance, and Execution），这是一个代理框架，通过事实、引导和执行三方面支持 LLM 发现状态机中的行为不一致性。通过模型分析，iFAGE 向 LLM 提供关于状态、迁移和路径关系的显式事实；随后，它以规则引导 LLM 分别生成结构性和行为性候选对象，并利用可执行检查的结果来支持语义审查和报告选择。基于公开可用的数据集，我们使用四个……（原文摘要在此处截断）

    arXiv:2612.21953v1 Announce Type: new  Abstract: Engineers construct state machine models from textual business descriptions. Unclear descriptions or misunderstandings may cause inconsistencies between a model and its description. Some inconsistencies involve cross-transition behavior and are therefore difficult for a large language model (LLM) to detect by directly comparing the model with its description. We propose iFAGE (inconsistency uncovering with FActs, Guidance, and Execution), an agent harness that supports LLMs in discovering behavioral inconsistencies in state machines through facts, guidance, and execution. Through model analysis, iFAGE provides the LLM with explicit facts about states, transitions, and path relations. It then guides the LLM with rules for generating structural and behavioral candidates separately and uses the results of applicable checks to support semantic review and report selection. Based on the publicly available data set, we evaluate iFAGE using four
    
[^27]: SheetCraft：面向执行引导的电子表格推理与构建的代码智能体微调

    SheetCraft: Fine-Tuning Code Agents for Execution-Guided Spreadsheet Reasoning and Construction

    [https://arxiv.org/abs/2611.40353](https://arxiv.org/abs/2611.40353)

    本文提出SheetCraft框架，通过结合编译反馈、沙箱执行和工件级评判，并利用真实场景提炼的多轮代码智能体轨迹数据进行训练，使代码智能体能够完成执行引导的电子表格推理与构建任务。

    

    电子表格是操作数据管理的常见界面，但构建真实的电子表格工件需要在表格、字段、公式、视图、仪表盘、工作流和权限之间进行协调编辑。我们将该问题研究为一种执行引导的代码智能体任务。给定一个自然语言请求和一个初始电子表格基础，智能体必须生成可执行的操作，将该基础转换为持久化的目标工件。这一设定不同于表格问答和一次性代码生成，因为其正确性取决于状态转换、跨组件一致性以及从具体执行失败中进行修复的能力。我们提出了SheetCraft，一个用于电子表格代码智能体的训练与评估框架，它结合了编译反馈、沙箱执行和工件级评判。SheetCraft基于从真实使用场景中提炼的工具使用问答数据和多轮代码智能体轨迹进行训练。

    arXiv:2611.40353v1 Announce Type: cross  Abstract: Spreadsheets are a common interface for operational data management, but building realistic spreadsheet artifacts requires coordinated edits across tables, fields, formulas, views, dashboards, workflows, and permissions. We study this problem as an execution-guided code-agent task. Given a natural-language request and an initial spreadsheet base, the agent must generate executable actions that transform the base into a persistent target artifact. This setting is different from table question answering and one-shot code generation because correctness depends on state transitions, cross-component consistency, and repair from concrete execution failures. We present SheetCraft, a training and evaluation framework for spreadsheet code agents that combines compilation feedback, sandbox execution, and artifact-level judging. SheetCraft trains on distilled tool-use QA data and multi-turn code-agent trajectories derived from real usage scenario
    
[^28]: RECLAIM：智能体能复现机器学习论文的结论吗？

    RECLAIM: Can Agents Reproduce the Claims of Machine Learning Papers?

    [https://arxiv.org/abs/2609.28850](https://arxiv.org/abs/2609.28850)

    RECLAIM是一个基于100篇NeurIPS 2025论文的可重建基准测试，通过预先定义复现目标、成功标准和GPU预算，并按作者发布资源分为运行、重训练、重新实现三个难度级别，用独立语言模型依据日志评分，结果显示最好的AI智能体也只能分别复现41%、27%和15%的论文结果。

    

    复现一篇机器学习论文涉及大部分研究步骤，从安装软件、调试到运行实验，这些工作正日益由AI智能体来承担。我们提出了RECLAIM，一个基于100篇NeurIPS 2025论文的基准测试，可以每年从新会议中重建更新。对于每篇论文，我们预先固定要复现的结果、判定复现成功的标准以及GPU小时预算。智能体必须利用论文本身和作者发布的资源来复现该结果。作者发布的内容决定了难度级别：Run级（运行级）发布包含代码、数据和模型权重；Retrain级（重训练级）发布缺少权重，因此智能体需要自行训练模型；Reimplement级（重新实现级）发布缺少代码，因此智能体需要自己编写代码。我们使用一个独立的语言模型根据日志和输出（而非智能体自己的报告）来评分。我们在每篇论文上运行四个智能体各一次；结果发现每个级别中表现最好的智能体也仅能复现Run级论文的41%、Retrain级的27%和Reimplement级的15%。

    arXiv:2609.28850v1 Announce Type: new  Abstract: Reproducing a machine learning paper involves most research steps, from installing software and debugging to running experiments, work that AI agents increasingly do. We introduce RECLAIM, a benchmark of 100 NeurIPS 2025 papers that can be rebuilt yearly from new conferences. For each paper we fix in advance the result to reproduce, what counts as a successful reproduction, and a GPU-hour budget. An agent must reproduce that result using the paper and whatever its authors released. What the authors released decides the difficulty tier. Run-tier releases include code, data, and weights; Retrain-tier releases lack weights, so the agent trains the model; Reimplement-tier releases lack code, so the agent writes it. A separate language model grades runs from logs and outputs rather than agents' reports. We run four agents once per paper; the best agent in each tier reproduces only 41% of Run-tier papers, 27% at Retrain, and 15% at Reimplement
    
[^29]: 现代二进制反编译的演进：分类法、文献综述与未来展望

    The Evolution of Binary Decompilation in the Modern Era: A Taxonomy, Literature Review, and Future Perspectives

    [https://arxiv.org/abs/2608.24955](https://arxiv.org/abs/2608.24955)

    本文系统综述了现代反编译研究，提出分类法并指出基准缺失等挑战，展望了未来方向。

    

    arXiv:2608.24955v1 公告类型：新 摘要：反编译已成为软件工程和安全分析中的基础技术，目前正通过集成现代机器学习（ML）方法而不断进步。本文对过去几十年发表的反编译研究进行了系统性回顾，并开发了当代研究方法论的全面分类法。我们进一步考察了用于评估最新方法的评估指标、工具和基准的趋势。我们的综述揭示了关键挑战，如缺乏可靠的基准真相和标准化基准，这些阻碍了严格比较。最后，我们概述了未来的研究方向。

    arXiv:2608.24955v1 Announce Type: new  Abstract: Decompilation has become a foundational technique in software engineering and security analysis, and it is now advancing through the integration of modern machine learning (ML) approaches. This article presents a systematic review of decompilation studies published over the past decades and develops a comprehensive taxonomy of methodologies employed in contemporary research. We further examine trends in evaluation metrics, tools, and benchmarks used to assess state-of-the-art approaches. Our review reveals key challenges, such as the lack of reliable ground truth and the absence of standardized benchmarks, which hinder rigorous comparison. Finally, we outline future research directions.
    
[^30]: 规范化用例规格对可追溯性影响的经验研究

    An Empirical Study on the Impact of Normalized Use-Case Specifications on Traceability

    [https://arxiv.org/abs/2608.15726](https://arxiv.org/abs/2608.15726)

    本研究提出一种面向需求的规范化方法，通过受控自然语言和大型语言模型将原始需求转换为标准化用例规格，有效缩小语义鸿沟并提升可追溯性链接恢复性能。

    

    摘要：arXiv:2608.15726v1 公告类型：新 摘要：需求和源代码之间的可追溯性链接恢复对于软件质量保证和演化分析至关重要。尽管自动化可追溯性技术已取得显著进展，但模糊的自然语言需求与精确的源代码之间巨大的语义鸿沟仍然阻碍着准确的链接恢复。大多数现有方法优化了可追溯性算法，却忽视了需求描述本身的质量，这无法从根本上缩小语义差距。本工作提出了一种面向需求的规范化方法。利用受控自然语言和基于大型语言模型的提示工程，将原始需求分解并转换为标准化的用例规格，以加强语义表示并缓解语义分歧。在四个公开数据集上，在两种典型的可追溯性框架下进行评估，规范化规格提高了半自动可追溯性性能。

    arXiv:2608.15726v1 Announce Type: new  Abstract: Traceability link recovery between requirements and source code is vital for software quality assurance and evolution analysis. Although automated traceability techniques have advanced greatly, the large semantic gap between vague natural-language requirements and precise source code still hinders accurate link recovery. Most existing approaches optimize traceability algorithms yet ignore the inherent quality of requirement descriptions, which prevents fundamental reduction of the semantic gap. This work proposes a requirement-oriented normalization method. Using controlled natural language and large-language-model-based prompt engineering, raw requirements are decomposed and converted into standardized use-case specifications to strengthen semantic representation and mitigate semantic divergence. Evaluated on four public datasets under two typical traceability frameworks, the normalized specifications improve tracing performance for sem
    
[^31]: TraceCAD：面向智能体CAD生成的轨迹引导修复方法

    TraceCAD: Trace-Guided Repair for Agentic CAD Generation

    [https://arxiv.org/abs/2608.03062](https://arxiv.org/abs/2608.03062)

    TraceCAD通过将需求、建模步骤、失败证据与修复结果链接为持久轨迹状态并配合可复用的技能记忆，实现对LLM生成的CAD程序的高效诊断与局部化修复，显著减少几何退化并大幅降低智能体调用开销。

    

    基于大语言模型（LLM）的CAD智能体能够生成可执行的参数化程序，但其纠错循环可能会丢失关于已满足的需求、错误操作以及先前修复的证据。我们提出了TraceCAD，一个将请求的特征、建模步骤、失败证据和候选修复结果链接为持久状态的恢复层。TraceCAD诊断可能出错的建模操作，在其依赖区域内搜索有界编辑方案，通过执行验证和保留性检查来评估候选方案，并将成功与失败的修复结果保存到可复用的技能记忆中。在基于DeepCAD的基准测试上，通过200个模型的消融实验和1000个模型的对比，TraceCAD在IoU、Chamfer距离和Hausdorff距离等指标上取得了具有竞争力的几何质量。消融实验表明，移除持久状态会使恢复分数几乎减半；移除局部化搜索会使几何退化增加一倍以上，并使代码智能体的调用次数翻倍。在不相交的数据上初始化技能库……

    arXiv:2608.03062v2 Announce Type: replace  Abstract: LLM-based CAD agents produce executable parametric programs, but their correction loops may lose evidence about satisfied requirements, faulty operations, and prior repairs. We introduce TraceCAD, a recovery layer that links requested features, modeling steps, failure evidence, and candidate outcomes as persistent state. TraceCAD diagnoses likely faulty operations, searches bounded edits in their dependency regions, validates candidates through execution and preservation checks, and retains successful and failed repair outcomes in reusable skill memory. On DeepCAD-derived benchmarks with 200-model ablations and a 1K-model comparison, TraceCAD achieves competitive geometric quality in terms of IoU, Chamfer distance, and Hausdorff distance. Removing persistent state nearly halves recovery score; removing localized search more than doubles geometric regression and doubles code-agent invocations. Initializing the skill store on disjoint 
    

