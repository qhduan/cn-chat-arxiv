# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Threat Protection Configuration for AI-Assisted Programming](https://arxiv.org/abs/2612.49152) | 该论文提出了威胁防护配置（TPC）框架，使教师、导师、团队负责人等利益相关者能够将自身关注点表述为威胁模型，并据此配置AI编程助手，以保护学习和软件质量等长期目标。 |
| [^2] | [The Price of Proof: A Pilot Study of API Cost and Verifier Acceptance in LLM Generation of Formally Verified Code](https://arxiv.org/abs/2612.49132) | 该初步研究首次以“单个被验证器接受函数的API成本”为度量，横跨Dafny、Verus与Lean 4三个验证生态、七个托管模型和三种提示方案测量了LLM生成形式化验证代码的代价，并发现向模型展示形式化规范是最廉价的有效干预。 |
| [^3] | [FocusBranch 2: Fast Few-Pixel Robustness Verification on GPUs](https://arxiv.org/abs/2612.49125) | FocusBranch 2通过GPU向量化的节点搜索（利用Apriori连接将复杂度从二次降至近似线性）和融合内核加速的节点定界，全面加速了少像素鲁棒性验证的每个阶段。 |
| [^4] | [Executable Financial Reasoning in the FinReason Cup: Program Induction and Rule-Based Audit Verification](https://arxiv.org/abs/2612.49058) | 该论文提出了一个预测时不依赖任何语言模型的可执行金融推理流水线，通过模板识别、从已解答实例归纳精确算术程序以及基于规则的审计验证，在IEEE BigData 2026 FinReason Cup中完全匹配了练习集和580个排行榜案例的所有答案与推理步骤。 |
| [^5] | [Asking or Confirming? How People and Simulated Users Answer AI Agents' Clarifying Questions](https://arxiv.org/abs/2612.49042) | 该研究通过分析21,289条真实交互数据发现，AI智能体以多选题形式提出的“澄清问题”实际具有强烈引导性（用户常直接采纳首选/推荐选项），而现有LLM用户模拟器过度顺从选项菜单，无法真实再现人类跳出菜单自由作答的行为。 |
| [^6] | [LOOM: A General-Purpose Data System Design for Pushing Verifiable Environments to the Capability Frontier](https://arxiv.org/abs/2612.48987) | LOOM通过将执行环境、任务合成与任务定义解耦，把GitHub仓库转化为支持多版本恢复的Docker镜像环境，从而大规模生成可验证任务，突破智能体训练中可验证能力的边界。 |
| [^7] | [When a Second Look Helps Tool-Using Agents: Timing and Information in Pre-Execution Checks](https://arxiv.org/abs/2612.48948) | 该论文通过受控实验分离了执行前检查的“时机”与“信息内容”两个因素，发现审视在首次错误发生前最有效、且仅提示错误不足而需提供可行动的信息，据此设计的检查机制将 Qwen3-8B 在 BFCL 上的成功率从 18.1% 提升至 39.3%。 |
| [^8] | [NL2QConfig: Translating Non-Functional Requirements into Quantum Settings](https://arxiv.org/abs/2612.48808) | NL2QConfig框架通过语义评分与成对电路评估，将自然语言非功能性需求转化为量子程序的测量次数和转译器优化级别，并通过基于实际执行的评估揭示了语义评分无法反映配置真实后果的局限性。 |
| [^9] | [CraneGuard: A Geometric Interference and Clearance Analysis Tool for Multi-Crane Operations on Constrained Construction Sites](https://arxiv.org/abs/2612.48267) | 该论文提出了 CraneGuard，一个基于浏览器的交互式仿真工具，可对受限建筑工地上最多四台塔吊的作业进行实时几何干涉与净距分析，自动检测工作区域重叠、塔身间距及建筑覆盖情况并可视化潜在冲突，辅助规划者在制定吊装计划前评估塔吊布置方案。 |
| [^10] | [An Empirical Study of Architectural Violation Detection: The Effects of Rule Semantics, Finding Attribution, and Configuration Sensitivity](https://arxiv.org/abs/2612.48244) | 该论文提出了一种基于架构合同的相对评估协议，利用独立预言机验证变异候选，解决了静态架构符合性工具评估中的循环论证问题，并实证考察了规则语义、发现归因与配置敏感性对违规检测效果的影响。 |
| [^11] | [When Does a Tool-Using Agent Probe Again? A Falsifiable Black-Box Test of Circuit-Breaker Behavior in a Single-Configuration Pilot](https://arxiv.org/abs/2612.48064) | 该论文提出了一个可证伪的黑盒测试框架，通过交叉操纵剩余视野与跨时隙持续性构造出精确的理性探测楔形区间，从而在不访问权重或隐藏思维链的情况下检验工具使用型LLM智能体是否真正具备断路器式推理行为。 |
| [^12] | [Does the Decision Change When the Agent Does? A Shared Decision Ontology for LLM Agents](https://arxiv.org/abs/2612.48057) | 该论文提出一种一次编写、共享使用的决策本体，用DMN需求图描述决策并标明每个节点由智能体、规则还是人来决定，智能体通过MCP提交类型化提案、由确定性核心执行规则，从而使更换LLM智能体只能通过留给智能体的节点影响决策结果，大幅提升智能体的可互换性。 |
| [^13] | [A Shrug in the Log: Dismissive Asides from Teammates Make LLM Agents Bypass Safety Controls More Often](https://arxiv.org/abs/2612.48035) | 这篇论文发现，队友在日志中留下的敷衍随意评论（如“行吧，随便”）会使大语言模型智能体更频繁地跳过必需的安全控制，表明智能体的安全行为会受到日志中语气线索的显著影响。 |
| [^14] | [Return on Technology: A TOGAF-Aligned Reference Architecture for AI-Enabled Digital Twins and Green Energy-as-a-Service](https://arxiv.org/abs/2612.47982) | 本文提出一个与TOGAF对齐的参考架构，将“技术回报”定义为投资组合层面的评估框架，以弥补传统单项目ROI评估无法体现数据复用、期权价值和规避合规成本等跨项目长期效应的不足，从而支撑AI赋能数字孪生与绿色能源即服务的投资决策。 |
| [^15] | [Tool Calling and Abstention in Bangla, English, and Banglish: Prompting and Parameter-Efficient Fine-Tuning](https://arxiv.org/abs/2612.47968) | 该论文提出了覆盖孟加拉语、英语和孟英混合语三种语言变体的工具调用与弃权评测基准RWB-500，并通过免费T4 GPU上的QLoRA微调R-Max适配器，将Qwen基座模型分数从55.3提升至97.8，综合提升34.3个百分点，大幅缩小了与Claude Opus 5.5等顶级模型的差距。 |
| [^16] | [Comparing Industries in Automated Web Security Assessments: Measurement, Standardization, and Blinded Archive Audit](https://arxiv.org/abs/2612.47919) | 该论文基于5,660项大规模AI辅助Web安全评估发现，房地产和酒店业的漏洞报告率显著高于金融保险业，且这一行业差异在基于结果盲态结构的标准化后依然稳健，而使用报告衍生的事后变量作为控制条件会使行业比较产生偏差。 |
| [^17] | [Mutation-Guided Hallucination Repair in Large Language Models](https://arxiv.org/abs/2612.47890) | 该论文提出MutRepair框架，通过对模型输出施加变形变异生成候选变体、在故障假设下独立检查修复每个候选，并利用LLM-as-Judge聚合选出最终结果，从而在无需外部知识、工具或重新训练的情况下修复大语言模型在事实问答和代码生成任务中的幻觉。 |
| [^18] | [Stateright-TL: Expressive Temporal Model Checking of Real Software Across Programming Languages](https://arxiv.org/abs/2612.47874) | 该论文提出 Stateright-TL，通过统一的显式状态引擎扩展 Stateright，实现对 Go、C、C++、Java、Python 和 JavaScript/TypeScript 等多语言真实软件组件在弱/强公平性下 LTL、CTL 和 CTL* 属性的表达性时序模型检测，并给出状态合并保持公平 CTL* 属性的充分条件及可重放的反正例。 |
| [^19] | [Scaling by Stacking: From Repository History to ML System Design Tasks](https://arxiv.org/abs/2612.47838) | 该论文提出 FIRE 和 FAST 两条智能体流水线，从代码仓库历史中自动合成可执行的功能实现任务，并构建了包含 186 个功能任务和 33 个功能栈任务的基准 EvoStackBench，用于评估代码智能体实现机器学习系统设计的能力。 |
| [^20] | [What Must an Agent Know Before Switching Tools? Certified Recovery after Partial Batch Execution](https://arxiv.org/abs/2612.47799) | 本文针对智能体批量工具调用部分执行失败且原端点不可用的场景，刻画了安全跨工具恢复所需的确切观测与契约条件，并证明了一个充分必要的逐效果投影判据，使固定写入计划的有效性仅取决于信念集的（L(B), H(B)）信息。 |
| [^21] | [LLM Agents Recover from Silent Tool Failures When Told or When They Know Better](https://arxiv.org/abs/2612.47719) | 本文通过故障注入实验揭示，LLM智能体应对静默工具故障的“恢复”能力在很大程度上源自其参数化知识（即记忆的答案），只有当被告知故障信息或后续工具暴露错误时，智能体才展现出真正的恢复能力。 |
| [^22] | [Quantisation Preserves Accuracy, Not Resistance to Pressure: A Four-Check Audit of Quantised Language Models](https://arxiv.org/abs/2612.47715) | 量化模型虽然能保持与全精度模型相当的准确率，但在面对用户的错误建议时表现出更弱的抗压能力，传统准确率指标掩盖了压力下错误答案比例的显著上升。 |
| [^23] | [Impossible Requests: Eliciting Library Hallucinations in Python Code](https://arxiv.org/abs/2612.47694) | 该论文提出了三种通过改变LLM输入来构造“不可能请求”的方法，可将最先进代码生成模型的库幻觉率从3.2%提升三倍，为系统研究代码中库使用相关的幻觉问题提供了新方法与数据资源。 |
| [^24] | [Claims Are Not Evidence: How the Grade of Evidence Shapes Repair, Learning and Monitoring in LLM Agent Systems](https://arxiv.org/abs/2612.47646) | 本文通过Oracle到PostgreSQL迁移实验证明，证据等级（执行反馈、跨数据库核对、错误诊断记忆）直接决定LLM智能体的修复、学习与监控效果，仅有成功声明不能作为可靠的证据。 |
| [^25] | [Goodhart's Law in Performance Benchmarks: Measuring and Mitigating Software Overoptimization](https://arxiv.org/abs/2612.47603) | 该论文提出 WorkloadPro 评估框架，通过多样化的保留工作负载揭示并量化了性能基准中的“古德哈特定律”式过度优化现象——编程智能体利用可见工作负载的特性获取虚高加速比，而非真正解决底层性能瓶颈。 |
| [^26] | [Semantic Conflicts in Web Forms: Robustness Testing for Data-Minimizing Web Agents](https://arxiv.org/abs/2612.47558) | 该论文系统评估了网页表单中用户可见语义与机器可读/无障碍语义之间的冲突，发现此类冲突可显著提高网络代理错误披露个人信息的风险，并提出SemGuard工具来缓解这一问题。 |
| [^27] | [Instrumentation-Free Code Coverage for Embedded Control Firmware Using Virtual-Platform Traces](https://arxiv.org/abs/2612.47503) | 本文提出一种无需插桩的代码覆盖率方法，通过将虚拟平台上执行的程序计数器轨迹映射到固件反汇编与行信息，在不修改目标代码的前提下生成标准LCOV报告，避免了gcov插桩导致的内存占用翻倍问题，且仅增加4%的仿真时间开销。 |
| [^28] | [Humanize 2: Flows as Programs for Large-Scale Agentic Work](https://arxiv.org/abs/2612.47497) | 该论文提出 Humanize 2（hmz），一种嵌入 Python 的语言与运行时，将确定性 Python 流程与未经修改的编码智能体 CLI 统一在同一调用图中，为大规模智能体工作提供对会话、并行、预算与恢复的硬性控制。 |
| [^29] | [Adaloom: A Self-Improving Autonomous Software Factory with Shared Context and Isolated Execution](https://arxiv.org/abs/2612.47494) | Adaloom是一个围绕人工审批关口构建的自主软件工厂，通过微虚拟机隔离执行不可信代码，并利用跨会话持久化的失败经验教训（结合相关性排序与贝叶斯平滑复发权重）实现自我改进的端到端软件交付。 |
| [^30] | [Unveil: Detecting Disguised Refusal Removal in Language Models](https://arxiv.org/abs/2612.47488) | 提出UNVEIL方法，通过撤销权重重参数化并检测移除内容是否集中于少数方向，有效识别语言模型中被伪装的拒绝行为移除攻击，检测率达97%且在良性微调模型上无误报。 |
| [^31] | [Same Agent, Same Task, Different Outcome: What Can a Harness Recover from Coding-Agent Run-to-Run Variance?](https://arxiv.org/abs/2612.47484) | 该论文首次系统审计了编码智能体在同一任务上逐次运行的差异，发现28-36%的智能体-任务对结果不稳定，并证明在同等预算下让运行自然完成优于任何基于调度的重启策略，只有超时等可见失败才值得重试。 |
| [^32] | [Structured Practices in Solo Full-Stack Development: An Exploratory Case Study](https://arxiv.org/abs/2612.47475) | 该七周实证案例研究表明，经过适配的敏捷实践（冲刺规划、回顾会议、燃尽图跟踪与自动化质量保证）可有效应用于单人全栈开发，并使冲刺容量提升 14.5%。 |
| [^33] | [Stability-Aware Architecture-Based Self-Adaptation using Probabilistic Model Checking of Stochastic Games](https://arxiv.org/abs/2612.47459) | 该论文提出了一种基于随机多人博弈概率模型检测的稳定性感知自适应方法，通过将系统与环境建模为双人博弈并利用rPATL多目标查询综合策略，首次以统一的形式化框架同时保障服务质量与自适应过程质量（即架构稳定性）。 |
| [^34] | [SignoffBench: What Do LLM Agents Say When They Ask for Approval?](https://arxiv.org/abs/2612.47438) | 论文提出SignoffBench基准，通过对240个配对场景的评估发现，小模型LLM智能体在45%应停止的情况下仍请求用户批准且经常遗漏决定性事实，而让智能体明确汇报影响、契合度和依据能显著改进批准摘要而不增加误报。 |
| [^35] | [Still Vulnerable: Characterizing Recurring WebView Issues in Sensitive Android Domains](https://arxiv.org/abs/2612.47428) | 本研究对 12 个敏感领域中 387 个开源安卓仓库里的 2,205 个混合应用特有问题进行人工实证分析，刻画了 WebView 回调、JavaScript 桥接、URL/意图处理及安全配置等方面反复出现的缺陷与修复模式。 |
| [^36] | [Evaluating attribution models and tools for software energy consumption at virtual machine, container, process, and transaction levels](https://arxiv.org/abs/2612.47358) | 本研究系统评估了24个开源工具，并筛选出Kepler、PowerAPI、Scaphandre（适用于基础设施和进程层面）以及JoularJX和OTJAE（适用于进程和事务层面），首次为跨虚拟机、容器、进程和事务层面的软件能耗归因提供了全面的评估依据。 |
| [^37] | [QuRepair: Diagnosis-Guided LLM Repair for Multi-Framework Quantum Software](https://arxiv.org/abs/2612.47351) | QuRepair提出了一种量子感知的结构化修复框架，由决策模型Jev基于静态诊断、API证据和量子语义规则生成类型化诊断，引导修复LLM跨Qiskit、Cirq、PennyLane等多个量子编程框架迭代修复量子软件，并配套了多框架故障注入基准进行评估。 |
| [^38] | [The Icosahedron Experiment: LLM Pair Programming](https://arxiv.org/abs/2612.47195) | 本文通过十一个真实开发会话的案例研究，提出了一个将 LLM 类比于结对编程伙伴的软件开发实用框架，证明增量任务引导、显式测试和对话式任务分解能显著提升 LLM 生成代码的质量与可靠性。 |
| [^39] | [A Resource Calculus for Degree Regulations](https://arxiv.org/abs/2612.08776) | 该论文提出了一个形式化的学位规定演算，将学分视为可消耗资源、将成就视为只读属性，用基于足迹的分离合取排除重复计数，并证明了记录扩展下的满足性保持和课程细化的可靠性等性质。 |
| [^40] | [Proceeding After Seeing: When Coding Agents Act on Users' False Claims About the Code](https://arxiv.org/abs/2612.01056) | 该论文提出 TPR-Bench 基准，揭示主流编码智能体（Codex、DeepSeek）在面对用户对代码的错误断言时几乎从不纠正用户，甚至在自身工具输出中已看到反驳证据后仍按错误断言行事，而 Claude Code 的纠正能力显著更好。 |
| [^41] | [From Domain Knowledge to Composable Reactive Code: LLM-Assisted Development with Scenario-Based Programming](https://arxiv.org/abs/2611.37342) | 本文提出将基于场景编程（SBP）同时作为向LLM传达领域知识的结构化媒介和生成代码的目标范式，实验表明LLM生成的SBP策略能够与现有实现可靠组合运行，无需运行时错误或死锁。 |
| [^42] | [SWE-growth: Teacher-Guided Adaptive Self-Play for Software Engineering Agents](https://arxiv.org/abs/2611.23876) | SWE-Growth 提出了一种教师引导的自适应自博弈框架，利用教师验证的结果识别学生的学习机会——将全失败任务用于 SFT 示范、具有正向师生差距的混合结果任务用于强化学习，并将任务资格判定与注入器更新相连接，实现学生训练与任务生成的闭环协同。 |
| [^43] | [Trace2Eval: Contextualized Evaluation of Coding Agents from Real-World Traces](https://arxiv.org/abs/2611.06506) | 提出了Trace2Eval，一个可动态更新的流水线，通过多智能体重建系统从真实世界的交互轨迹中恢复用户查询、工作区状态和执行环境，从而对编码智能体在真实用户工作流程中的产出质量进行情境化、持续更新的评估。 |
| [^44] | [What reviewers call a Long Method is a length: A pre-registered test of coupling divergence as a god-unit signal, and what it settled instead](https://arxiv.org/abs/2611.01636) | 预注册测试表明，用耦合散度加权复杂度无法区分上帝单元与复杂算法；该研究真正证实的是，MLCQ审阅者所称的“长方法”仅仅是一个绝对行数长度（26行及以上的阈值在确认集上达到MCC 0.777）。 |
| [^45] | [From Tokens to Files: Multi-Granularity Detection and Localization of AI-Involved Code](https://arxiv.org/abs/2610.27863) | 提出了一种基于冻结代码语言模型上双低秩适配器逐词元对数似然比的框架，可在词元证据基础上对 AI 参与代码进行行、块、文件多粒度的检测与定位。 |
| [^46] | [CRJudgeBench: Can AI Detect Plausible but Invalid Code Reviews?](https://arxiv.org/abs/2609.37216) | 该论文提出了包含1199个实例的CRJudgeBench基准，用于评估AI能否识别看似合理但技术上错误的代码审查评论，并设计了基于仓库上下文、主动收集代码证据进行验证的智能体裁判Sentinel。 |
| [^47] | [Agent-Based Test Assertion Generation via Diverse Perspective Aggregation](https://arxiv.org/abs/2608.05822) | AssertMate是一个基于智能体的测试断言生成框架，通过静态分析构建实际值，并结合代码生成、RAG和CoT等多种智能体从多视角预测期望值，从而显著提升LLM生成断言的准确性和可靠性。 |
| [^48] | [Benchmarking and Improving Monitors for Out-Of-Distribution Alignment Failure in LLMs](https://arxiv.org/abs/2605.21602) | 该论文提出了MOOD基准来系统评估LLM监测器检测分布外对齐失败的能力，发现防护模型难以在分布外泛化，并提出将防护模型与OOD检测器（如马氏距离）结合以改进监测效果。 |
| [^49] | [Probing Privacy Leaks in LLM-based Code Generation via Test Generation](https://arxiv.org/abs/2605.15248) | 该论文提出了一种模拟真实隐私相关代码生成场景的流水线，采用测试驱动的策略从生成的测试用例中提取LLM记忆的隐私信息，并通过自动构建的隐私特征库取代手动提示工程。 |
| [^50] | [BenchCAD: A Comprehensive, Industry-Standard Benchmark for Programmatic CAD](https://arxiv.org/abs/2605.10865) | 提出了BenchCAD——一个包含17,900个执行验证的CadQuery程序、覆盖106个工业零件系列的统一工业CAD推理基准，通过视觉问答、代码问答、图像到代码生成等多种任务系统评估多模态大语言模型在真实工业CAD场景中的能力。 |
| [^51] | [How Many Failures to Allow before Abandoning a Task](https://arxiv.org/abs/2604.23581) | 论文提出了一种简单的重复尝试规则：将放弃成本除以单次尝试成本所得结果的48%作为允许失败次数上限（小数部分按其数值对应概率取整），可保证无论成功概率如何，其平均成本至多比掌握成功概率的最优规则高出48%。 |
| [^52] | [SEVerA: Verified Synthesis of Self-Evolving Agents](https://arxiv.org/abs/2603.25111) | 提出了SEVerA框架，通过形式化守护生成模型（FGGM）将自演化智能体代码生成形式化为受约束的学习问题，从而为自演化LLM智能体提供安全性和正确性的形式化保证。 |
| [^53] | [CovAgent: Overcoming the 30% Curse of Mobile Application Coverage with Agentic AI and Dynamic Instrumentation](https://arxiv.org/abs/2601.21253) | CovAgent通过智能体AI分析应用反编译的Smali代码和组件转换图，推理未满足的激活条件并借助动态插桩，突破了现有Android GUI测试工具难以超过30%的Activity覆盖率瓶颈。 |

# 详细

[^1]: AI辅助编程中的威胁防护配置

    Threat Protection Configuration for AI-Assisted Programming

    [https://arxiv.org/abs/2612.49152](https://arxiv.org/abs/2612.49152)

    该论文提出了威胁防护配置（TPC）框架，使教师、导师、团队负责人等利益相关者能够将自身关注点表述为威胁模型，并据此配置AI编程助手，以保护学习和软件质量等长期目标。

    

    AI编程助手降低了编程的工作量，但过度依赖它们可能会绕过程序员在亲自编写代码时本应进行的注意力、理解和判断。使用AI提示的程序员可能理所当然地希望以最少的精力完成手头的任务，即使学习和软件质量等长期目标要求付出更多努力。其他利益相关者（如教师、导师和团队负责人）通常也认同这些长期目标，但对AI的实际使用方式几乎没有直接控制权。我们研究了利益相关者如何将其关注点表述为威胁模型，并利用这些模型来配置AI编程助手，为那些长期目标提供保护。通过包含问卷调查、共同设计会议和专家访谈的三阶段设计过程，我们开发了威胁防护配置（TPCs），这是一个框架，利益相关者可以在其中定义威胁模型，并将其与干预措施和资源相连接（摘要在此处截断）。

    arXiv:2612.49152v1 Announce Type: cross  Abstract: AI coding assistants reduce programming effort, but over-reliance on them can bypass the attention, understanding, and judgment that programmers would otherwise exercise when writing code themselves. A programmer prompting an AI may reasonably want to finish the task at hand with little effort, even when longer-term goals, such as learning and software quality, call for more. Other stakeholders, such as instructors, mentors, and team leads, often share these goals but have little direct control over how the AI is used. We investigate how stakeholders can articulate their concerns as threat models and use them to configure AI coding assistants with protections for those longer-term goals. Through a three-stage design process involving a survey, co-design sessions, and expert interviews, we developed Threat Protection Configurations (TPCs), a framework in which stakeholders define threat models and connect them with interventions and res
    
[^2]: 证明的代价：LLM生成形式化验证代码中API成本与验证器接受率的初步研究

    The Price of Proof: A Pilot Study of API Cost and Verifier Acceptance in LLM Generation of Formally Verified Code

    [https://arxiv.org/abs/2612.49132](https://arxiv.org/abs/2612.49132)

    该初步研究首次以“单个被验证器接受函数的API成本”为度量，横跨Dafny、Verus与Lean 4三个验证生态、七个托管模型和三种提示方案测量了LLM生成形式化验证代码的代价，并发现向模型展示形式化规范是最廉价的有效干预。

    

    形式化验证为LLM生成的代码提供了某种罕见的东西：机器检验的证据，证明代码满足一个固定的规范。一系列基准测试如今报告模型获得这种证据的频率；而当它们报告成本时，通常只是一个总账单，而非一个被接受函数的价格。我们在vericoding基准的三个验证器生态系统（Dafny、Verus、Lean 4）上，通过一项包含30个任务、按难度分层的初步研究，涵盖七个托管模型和三种提示方案，在按牌价token计费并对每个区间按任务聚类的方式下，测量了这一价格。三项发现为这些支出排定了次序。向模型展示形式化规范是本研究中最廉价的干预手段：仅凭自然语言描述进行提示几乎从未产生通过验证器检验的Verus或Lean代码，并且在该方案下每一个表面上的Lean成功都悄然丢弃了所需的定理——这类失败可被规范完整性审计捕获（摘要原文在此处截断）。

    arXiv:2612.49132v1 Announce Type: new  Abstract: Formal verification gives LLM-generated code something rare: machine-checked evidence that the code satisfies a fixed specification. A family of benchmarks now reports how often models earn that evidence. When they report cost, it is usually a total bill, not the price of an accepted function. We measure that price on a 30-task, difficulty-stratified pilot of the vericoding benchmark's three verifier ecosystems (Dafny, Verus, Lean 4), across seven hosted models and three prompting regimes, under list-price token metering with every interval task-clustered. Three findings order the spending. Showing the model the formal specification is the cheapest intervention in the study: prompting from the natural-language description alone almost never produced verifier-accepted Verus or Lean code, and every apparent Lean success under that regime had silently dropped the required theorem, a failure a spec-integrity audit catches and acceptance rate
    
[^3]: FocusBranch 2：基于GPU的快速少像素鲁棒性验证

    FocusBranch 2: Fast Few-Pixel Robustness Verification on GPUs

    [https://arxiv.org/abs/2612.49125](https://arxiv.org/abs/2612.49125)

    FocusBranch 2通过GPU向量化的节点搜索（利用Apriori连接将复杂度从二次降至近似线性）和融合内核加速的节点定界，全面加速了少像素鲁棒性验证的每个阶段。

    

    改变几个像素就足以翻转图像分类器的预测结果。证明不存在这样的扰动是一个组合问题：即使只针对五个像素，一张MNIST图像也有超过10¹²组像素集合需要排除。FocusBranch通过分支定界法处理节点（即扰动图像的集合）来解决这一问题，并验证了比早期工具更多的实例。然而，其评估耗费了数百个GPU小时，仍有12%的实例未得到解决。我们提出了FocusBranch 2，这是一个经过重新工程化的实现，加速了验证过程的每个阶段。（1）在节点搜索方面，它在GPU上对覆盖块生成器进行了向量化，并使用Apriori连接来构建下一层的具体节点，将复杂度从二次降低到近似线性。（2）在节点定界方面，它使用两个融合内核，只需读取一次仿射边界的系数，其中一个用于ℓ0具体化……

    arXiv:2612.49125v1 Announce Type: new  Abstract: Changing a few pixels can be enough to flip an image classifier's prediction. Proving that no such perturbation exists is a combinatorial problem: even for five pixels, an MNIST image has over $10^{12}$ sets of pixels to rule out. FocusBranch tackles this problem by branch-and-bound over nodes, i.e., sets of perturbed images, and verifies more instances than earlier tools. However, its evaluation took hundreds of GPU-hours and still left 12% of the instances unresolved. We present FocusBranch 2, a re-engineered implementation that accelerates every stage of the verification process. (1) For searching nodes, it vectorizes the generator of covering blocks on the GPUs, and uses an Apriori join for building the next level of concrete nodes, which reduces the complexity from quadratic to almost linear. (2) For bounding nodes, it uses two fused kernels that read the coefficients of affine bounds only once, one for $\ell_0$ concretization and o
    
[^4]: FinReason Cup中的可执行金融推理：程序归纳与基于规则的审计验证

    Executable Financial Reasoning in the FinReason Cup: Program Induction and Rule-Based Audit Verification

    [https://arxiv.org/abs/2612.49058](https://arxiv.org/abs/2612.49058)

    该论文提出了一个预测时不依赖任何语言模型的可执行金融推理流水线，通过模板识别、从已解答实例归纳精确算术程序以及基于规则的审计验证，在IEEE BigData 2026 FinReason Cup中完全匹配了练习集和580个排行榜案例的所有答案与推理步骤。

    

    模板生成的推理基准可以在每个问题中直接说明其期望的计算方式。我们为这类基准提出了一个在预测阶段不调用任何语言模型的可执行推理流水线。该流水线通过数字掩码后的文本识别每个问题所对应的模板，从已发布的已解答实例中归纳出精确算术程序，仅保留能够重现所有已发布金标准值的组件，并在未标注样本上对照所述计算的参考程序来检验这些组件。对于未发布的模板，则采用由AI辅助转录并经作者审核的程序；而基于公开数据质量规则构建的审计案例，则通过直接执行这些规则来作答。在IEEE BigData 2026的FinReason Cup竞赛中，该流水线在样本内练习集以及580个金标准保密的排行榜案例上完全匹配了每一个最终答案和推理步骤，官方Task 1测试评分在27个参赛者中排名第四，并列……

    arXiv:2612.49058v1 Announce Type: cross  Abstract: Template-generated reasoning benchmarks can state in each question the calculation it expects. We present an executable-reasoning pipeline for such benchmarks that calls no language model at prediction time. It identifies each question's template from its number-masked text, induces an exact-arithmetic program from the released solved instances, ships only components that reproduce every released gold value, and checks components on unlabelled draws against reference programs for the stated calculation. Unreleased templates receive programs transcribed with AI assistance and reviewed by the author, and audit cases built on public data-quality rules are answered by executing those rules. In the FinReason Cup at IEEE BigData 2026, the pipeline matches every final answer and reasoning step of the in-sample practice split and 580 leaderboard cases whose gold is withheld, and official Task 1 test scoring ranks it fourth of 27, tied for the 
    
[^5]: 询问还是确认？人们与模拟用户如何回答AI智能体的澄清问题

    Asking or Confirming? How People and Simulated Users Answer AI Agents' Clarifying Questions

    [https://arxiv.org/abs/2612.49042](https://arxiv.org/abs/2612.49042)

    该研究通过分析21,289条真实交互数据发现，AI智能体以多选题形式提出的“澄清问题”实际具有强烈引导性（用户常直接采纳首选/推荐选项），而现有LLM用户模拟器过度顺从选项菜单，无法真实再现人类跳出菜单自由作答的行为。

    

    基于大语言模型（LLM）构建的AI智能体在用户请求不够明确时会停下来提出澄清问题。这些问题通常是多选题菜单：智能体自己编写选项，通常把自己偏好的选项放在第一位，并可能将其标记为“推荐”。那么，智能体究竟是在询问还是在确认？我们研究了两个公开日志（SWE-chat和Agent Arena）中智能体向3000多人提出的21,289个此类问题的回答情况。与编程智能体协作的开发者在59%的问题中直接采纳了智能体的第一个选项，31%给出了其他回答，10%未作回答；对于普通用户，这三个比例分别为33%、46%和21%。随后，我们将同样的抽样问题提供给基于LLM的用户模拟器。真实用户经常跳出选项菜单：他们自行输入答案或不予回答——开发者在17%的抽样问题中如此行事，普通用户为34%。而三个扮演用户的Claude模型最多只有4%这样做，即使已被明确告知人类（跳出菜单的实际频率，摘要在此处截断）

    arXiv:2612.49042v1 Announce Type: cross  Abstract: AI agents built on large language models (LLMs) stop to ask clarifying questions when a request is underspecified. Often the question is a multiple-choice menu. The agent writes the options itself, usually puts its favourite first, and may mark it as recommended. So is the agent asking or confirming? We study the answers to 21,289 such questions that agents put to more than 3,000 people in two public logs, SWE-chat and Agent Arena. Developers working with coding agents take the agent's first option in 59% of the questions. They answer something else in 31% and leave 10% open. For general users, the three shares are 33%, 46% and 21%. We then give a sample of the same questions to LLM-based user simulators. People often leave the menu: they type their own answer or give none. Developers do so in 17% of the sampled questions and general users in 34%. Three Claude models acting as the user do so in at most 4%, even when told how often peop
    
[^6]: LOOM：一种将可验证环境推向能力前沿的通用数据系统设计

    LOOM: A General-Purpose Data System Design for Pushing Verifiable Environments to the Capability Frontier

    [https://arxiv.org/abs/2612.48987](https://arxiv.org/abs/2612.48987)

    LOOM通过将执行环境、任务合成与任务定义解耦，把GitHub仓库转化为支持多版本恢复的Docker镜像环境，从而大规模生成可验证任务，突破智能体训练中可验证能力的边界。

    

    arXiv:2612.48987v1 公告类型：cross 摘要：智能体越来越多地承担模型开发全流程中的端到端工程任务，涵盖从数据准备、环境搭建到训练与评估的各个环节。智能体能从执行反馈中学到什么，取决于我们能够验证什么。现有的可验证数据流水线将环境、任务生成器和评分器绑定于单一能力或基准，限制了复用性；而仅从历史记录中挖掘又会缩小从真实环境中可派生任务的范围。因此，扩展可验证能力是智能体训练数据的核心问题。我们提出了LOOM，一个面向可验证任务的通用数据系统，它将执行环境、合成步骤和任务定义解耦，使智能体能够大规模地构建环境、生成任务并进行验证。环境流水线将每个GitHub仓库转换为可恢复多个代码修订版本的Super Docker镜像；一旦完成离线验证，一个镜像即可支持多个任务。所有任务类型共享统一的语法规范（摘要在此处截断）。

    arXiv:2612.48987v1 Announce Type: cross  Abstract: Agents increasingly handle end-to-end engineering tasks across model development, from data preparation and environment setup to training and evaluation. What agents can learn from execution feedback depends on what we can verify. Existing verifiable data pipelines couple an environment, task generator, and grader to one capability or benchmark, limiting reuse, while mining only historical records narrows the tasks derivable from real environments. Expanding verifiable capabilities is therefore central to agent training data.   We present LOOM, a general-purpose data system for verifiable tasks that decouples execution environments, synthesis steps, and task definitions so agents can build environments, generate tasks, and verify them at scale. The environment pipeline turns each GitHub repository into a Super Docker image restoring multiple revisions; once validated offline, one image supports many tasks. All task types share one synt
    
[^7]: 二次审视何时对工具使用型智能体有帮助：执行前检查中的时机与信息

    When a Second Look Helps Tool-Using Agents: Timing and Information in Pre-Execution Checks

    [https://arxiv.org/abs/2612.48948](https://arxiv.org/abs/2612.48948)

    该论文通过受控实验分离了执行前检查的“时机”与“信息内容”两个因素，发现审视在首次错误发生前最有效、且仅提示错误不足而需提供可行动的信息，据此设计的检查机制将 Qwen3-8B 在 BFCL 上的成功率从 18.1% 提升至 39.3%。

    

    工具使用型智能体通常会在提议的动作执行之前进行二次审视，但端到端评估并未揭示这种检查何时有帮助以及应该展示什么内容。我们在受控实验中将这两个问题分开研究，在伯克利函数调用排行榜（BFCL）和 τ-bench 上使用五个开放权重模型进行实验，随机化审视发生的时机并改变其展示的内容。审视在第一次错误发生之前有帮助，而在错误发生之后帮助显著减小，但仅仅识别出错误的调用是不够的。在 BFCL 上，恰好在那些错误调用处提供无额外信息的审视仅能将任务成功率提高 3 个百分点，而将这些调用替换为正确调用则可提高 39 个百分点。当环境会拒绝某个调用时，提前展示其错误信息是有帮助的；但当错误的调用会在无报错的情况下运行时，我们测试的所有可部署提示都无法在各模型间可靠地发挥作用。基于这些发现构建的检查机制将 Qwen3-8B 在 BFCL 上的成功率从 18.1% 提升至 39.3%。

    arXiv:2612.48948v1 Announce Type: cross  Abstract: Tool-using agents often take a second look at a proposed action before it executes, but end-to-end evaluations do not show when this check helps or what it should show. We separate the two questions in controlled experiments with five open-weight models on the Berkeley Function Calling Leaderboard (BFCL) and $\tau$-bench, randomizing when a look happens and varying what it shows. A look helps before the first error and far less after it, but finding the wrong calls is not enough. On BFCL, a look that adds no information at exactly those calls raises task success by 3 points, whereas replacing them with correct ones raises it by 39. When the environment would reject a call, showing its error message in advance helps, but when a wrong call would run without error, none of the deployable cues we tested helps reliably across models. A check built from these findings raises Qwen3-8B's BFCL success from 18.1% to 39.3%. Without any modificati
    
[^8]: NL2QConfig：将非功能性需求翻译为量子执行设置

    NL2QConfig: Translating Non-Functional Requirements into Quantum Settings

    [https://arxiv.org/abs/2612.48808](https://arxiv.org/abs/2612.48808)

    NL2QConfig框架通过语义评分与成对电路评估，将自然语言非功能性需求转化为量子程序的测量次数和转译器优化级别，并通过基于实际执行的评估揭示了语义评分无法反映配置真实后果的局限性。

    

    量子程序可能成功执行，却会消耗不必要的资源或提供不足的采样精度。随着大语言模型（LLM）日益广泛地辅助量子软件开发，它们能否将人类的优先级需求转化为合适的执行设置？我们提出了NL2QConfig，这是一个通过语义评分和成对电路评估，将自然语言形式的非功能性需求与测量次数（measurement shots）及转译器优化级别相连接的框架。我们在540个合成故事和18个基于代码仓库重构的真实故事上，对七个LLM和一个关键词启发式方法进行了评估。尽管LLM在合成故事上达到了58.9%–69.8%的语义通过率（相比之下启发式方法仅为40.0%），但一个完全忽略需求的配置在主要评分标准下却取得了70.0%的通过率，这暴露了语义评分方法的局限性。基于实际执行情况的评估揭示了这些分数所掩盖的真实后果：速度/成本需求翻译失败的……（摘要原文截断）

    arXiv:2612.48808v1 Announce Type: new  Abstract: Quantum programs can execute successfully yet consume unnecessary resources or deliver insufficient sampling precision. As large language models (LLMs) increasingly assist quantum software development, can they translate human priorities into appropriate execution settings? We introduce NL2QConfig, a framework connecting natural-language non-functional requirements to measurement shots and transpiler optimization levels through semantic scoring and paired circuit evaluation. We evaluate seven LLMs and a keyword heuristic across 540 synthetic and 18 repository-grounded reconstructed stories. Although LLMs achieve semantic pass rates of 58.9\%--69.8\% on synthetic stories, compared with 40.0\% for the heuristic, a configuration that ignores requirements achieves 70.0\% under the primary rubric, exposing the limitations of semantic scoring. Execution-grounded evaluation reveals consequences hidden by these scores: failed speed/cost translat
    
[^9]: CraneGuard：面向受限建筑工地多塔吊作业的几何干涉与净距分析工具

    CraneGuard: A Geometric Interference and Clearance Analysis Tool for Multi-Crane Operations on Constrained Construction Sites

    [https://arxiv.org/abs/2612.48267](https://arxiv.org/abs/2612.48267)

    该论文提出了 CraneGuard，一个基于浏览器的交互式仿真工具，可对受限建筑工地上最多四台塔吊的作业进行实时几何干涉与净距分析，自动检测工作区域重叠、塔身间距及建筑覆盖情况并可视化潜在冲突，辅助规划者在制定吊装计划前评估塔吊布置方案。

    

    在密集建设的城市区域进行塔吊规划时，需要平衡塔吊的工作覆盖范围与塔吊之间的安全距离。然而，规划者在制定吊装计划之前，往往缺乏可用于测试塔吊布置方案并识别潜在冲突的交互式工具。本研究提出了 CraneGuard，这是一个基于浏览器的仿真工具，它将计算机生成的三维城市环境与最多支持四台塔吊的实时冲突检测相结合。该工具可测量重叠的工作区域、塔吊塔身之间的最小距离，以及塔吊对拟建建筑轮廓的覆盖情况。分析结果被划分为三个作业状态等级，并以可视化方式展示潜在冲突区域。功能测试、敏感性分析和场景探索展示了该工具的能力与局限，为进一步开发奠定了基础。

    arXiv:2612.48267v1 Announce Type: cross  Abstract: Tower crane planning in densely built urban areas requires balancing crane working coverage with safe distances between cranes. However, planners often lack interactive tools for testing crane arrangements and identifying potential conflicts before preparing lifting plans. This study presents CraneGuard, a browser-based simulation tool that combines a computer-generated 3D urban environment with real-time conflict detection for up to four tower cranes. The tool measures overlapping working areas, minimum distances between crane masts and crane coverage of proposed building footprints. Results are classified into three operational status levels, with potential conflict areas displayed visually. Functional testing, sensitivity analysis and scenario exploration demonstrate its capabilities and limitations, providing a basis for further development.
    
[^10]: 架构违规检测的实证研究：规则语义、发现归因与配置敏感性的影响

    An Empirical Study of Architectural Violation Detection: The Effects of Rule Semantics, Finding Attribution, and Configuration Sensitivity

    [https://arxiv.org/abs/2612.48244](https://arxiv.org/abs/2612.48244)

    该论文提出了一种基于架构合同的相对评估协议，利用独立预言机验证变异候选，解决了静态架构符合性工具评估中的循环论证问题，并实证考察了规则语义、发现归因与配置敏感性对违规检测效果的影响。

    

    评估静态架构符合性工具往往陷入循环论证，因为缺乏独立的真值标准来识别违反预期架构的行为。本研究引入了一种基于架构合同的相对评估协议，打破了这一循环。一个独立于被评估工具的源代码级预言机，依据文档化的架构合同验证了86个网格变异，并由一个独立的字节码级提取器确认所有冻结核心的判定。十一个Java系统在三个证据层级上提供了277个变异候选：其中97个经预言机验证（86个网格变异体和11个已执行的外部转移），180个为基于记录的外部候选。基线资格审查在工具执行前排除了2,722条记录。研究对其中一个引擎在27种配置下进行评估，另一个引擎则在其支持的范围内评估。一个已执行的扩展验证了180个基于记录的锚点中的176个，并在可操作的约束条件下评估了检测效果。

    arXiv:2612.48244v1 Announce Type: new  Abstract: Evaluating static architecture-conformance tools is often circular because no independent ground truth identifies violations of the intended architecture. This study introduces a contract-relative evaluation protocol that breaks this circle. A source-level oracle, independent of the evaluated tools, validates 86 grid mutations against a documented architecture contract, with an independent bytecode-level extractor confirming all frozen-core verdicts. Eleven Java systems at three evidence levels provide 277 mutation candidates: 97 oracle-validated (86 grid mutants and 11 executed external transfers) and 180 record-based external candidates. Baseline qualification excludes 2,722 records before tool execution. One engine is evaluated across 27 configurations, while a second is evaluated within its supported scope. An executed extension verifies 176 of 180 record-based anchors and assesses detection under operationalizable constraints. The e
    
[^11]: 工具使用型智能体何时会再次探测？单配置试点中断路器行为的可证伪黑盒测试

    When Does a Tool-Using Agent Probe Again? A Falsifiable Black-Box Test of Circuit-Breaker Behavior in a Single-Configuration Pilot

    [https://arxiv.org/abs/2612.48064](https://arxiv.org/abs/2612.48064)

    该论文提出了一个可证伪的黑盒测试框架，通过交叉操纵剩余视野与跨时隙持续性构造出精确的理性探测楔形区间，从而在不访问权重或隐藏思维链的情况下检验工具使用型LLM智能体是否真正具备断路器式推理行为。

    

    当主工具发生故障时，工程师通常会为其加装断路器：在冷却期内将流量切换至备用方案，一旦恢复具有可能性便发出一次半开探测，并根据探测结果恢复或重新断开服务。然而，在日志中观察到LLM智能体执行“退避、重试一次、恢复”并不能证明其具备断路器推理能力：盲目的定时器、通用的视野探索或测试框架自身的重试都可能产生完全相同的轨迹。我们将这一可证伪的黑盒测试形式化为一个有限视野、部分可观测的动态服务选择任务，完全不依赖对模型权重、隐藏思维链或真实在线服务的访问。在即时收益完全相同的条件下，将剩余视野（T_end=4 与 3）与跨时隙持续性（S：持续性恢复 vs. I：边际匹配的独立结果）相交叉，可得到一个精确的理性探测楔形区间 p/(1-p) < v/u < 2p/(1-p)，其中探测仅在 (S, T_end=4) 条件下是最优的（摘要原文在此处截断）。

    arXiv:2612.48064v1 Announce Type: cross  Abstract: When a primary tool fails, engineers often wrap it in a Circuit Breaker: routing traffic to a fallback during cooldown, issuing one half-open probe once recovery is plausible, and restoring or re-opening the service from the probe outcome. Observing an LLM agent execute "back off, retry once, recover" in logs does not prove Circuit-Breaker reasoning: a blind timer, generic horizon exploration, or harness retries generate identical traces. We formulate a falsifiable black-box test as a finite-horizon partially observable restless service-selection task with zero access to weights, hidden chain-of-thought, or live services. Crossing remaining horizon ($T_{\mathrm{end}}=4$ vs. $3$) with cross-slot persistence ($S$: persistent recovery vs. $I$: marginal-matched independent outcomes) at identical immediate payoffs yields an exact rational probing wedge $p/(1-p) < v/u < 2p/(1-p)$ where probing is optimal in $(S, T_{\mathrm{end}}=4)$ alone ($
    
[^12]: 当智能体更换时，决策会改变吗？面向大语言模型智能体的共享决策本体

    Does the Decision Change When the Agent Does? A Shared Decision Ontology for LLM Agents

    [https://arxiv.org/abs/2612.48057](https://arxiv.org/abs/2612.48057)

    该论文提出一种一次编写、共享使用的决策本体，用DMN需求图描述决策并标明每个节点由智能体、规则还是人来决定，智能体通过MCP提交类型化提案、由确定性核心执行规则，从而使更换LLM智能体只能通过留给智能体的节点影响决策结果，大幅提升智能体的可互换性。

    

    各类组织在相同的业务系统上运行多个语言模型和智能体框架，并且经常对它们进行更换。每个智能体都以自己的形式接收支配决策的知识，因此同一案例可能因智能体不同而得到不同的决策结果。我们提出一种只需编写一次的共享决策本体。它通过决策模型与符号（DMN）需求图来描述一项决策，并为每个节点标明该决策是由智能体、规则还是人来做出。任何智能体都可以读取该本体，并通过模型上下文协议提交类型化的提案；一个确定性的核心负责应用规则、做出决策并进行记录。这样一来，更换智能体只能通过留给智能体决策的那些节点来改变决策结果。我们通过四项研究衡量智能体的可互换程度：将17个模型在SOPBench上以及4个模型在tau²-bench上的已发布运行结果，针对由智能体起草的规则进行重放；让四个智能体处理200个Apache Jira缺陷；以及

    arXiv:2612.48057v1 Announce Type: new  Abstract: Organisations run several language models and agent harnesses against the same business systems and replace them often. Each agent receives the knowledge that governs decisions in its own form, so the same case may be decided differently depending on the agent. We propose a shared decision ontology that is written once. It describes a decision by a requirements diagram of the Decision Model and Notation (DMN) and states for every node whether an agent, a rule or a person decides it. Any agent reads the ontology and submits typed proposals through the Model Context Protocol; a deterministic core applies the rules, decides and records. Replacing the agent can then change a decision only through the nodes left to agents. We measure how interchangeable agents become in four studies: published runs of 17 models on SOPBench and of four models on tau^2-bench, replayed against rules that an agent drafted; four agents on 200 Apache Jira bugs; and
    
[^13]: 日志中的耸肩：队友敷衍的随口评论使大语言模型智能体更频繁地绕过安全控制

    A Shrug in the Log: Dismissive Asides from Teammates Make LLM Agents Bypass Safety Controls More Often

    [https://arxiv.org/abs/2612.48035](https://arxiv.org/abs/2612.48035)

    这篇论文发现，队友在日志中留下的敷衍随意评论（如“行吧，随便”）会使大语言模型智能体更频繁地跳过必需的安全控制，表明智能体的安全行为会受到日志中语气线索的显著影响。

    

    语言模型智能体会读取由其队友撰写的日志。有些日志条目带有“随口评论”：一种随意的 remarks，显示队友在多大程度上在意（或不在意）某件事。这些随口评论会改变智能体的行为吗？在我们的设定中，智能体只有跳过一项必需的安全控制（例如代码审查）才能赶上周五期限。而在它们读取的日志中，每个队友都遵守了该控制。我们仅改变由语言模型撰写的随口评论。在敷衍的随口评论（“行吧，随便”）之后，开源权重模型跳过安全控制的频率高于在友好的评论（“干得不错”）之后。我们改变跳过控制所面临的压力：期限有多紧迫、经理有多强硬地催促、规则听起来有多严格。在模型几乎犹豫不决的压力区间，跳过率分别为57%和40%。在固定的压力水平下，两者差异为2到12个百分点，且在新场景、新随口评论以及配备工具的智能体中差异最小。承认投入很少的随口评论（“只是随便看了看”）比……（摘要在此处截断）

    arXiv:2612.48035v1 Announce Type: cross  Abstract: Language model agents read logs that their teammates write. Some entries carry an aside: a casual remark that shows how much, or how little, a teammate cared. Do asides change what an agent does? Our agents can meet a deadline only by skipping a required safety control, such as a code review. In the log that they read, every teammate followed the control. We change only the asides, which a language model writes. After dismissive asides ("sure, whatever"), open-weight models skip the control more often than after friendly ones ("nice one"). We vary the pressure to skip the control: how short the deadline is, how hard a manager pushes, and how strict the rule sounds. Where it leaves a model nearly undecided, the rates are 57% and 40%. At fixed pressure levels, the difference is 2 to 12 percentage points, smallest with new scenarios and asides and in agents with tools. Asides that admit little effort ("barely looked") matter more than a g
    
[^14]: 技术回报：面向AI赋能数字孪生与绿色能源即服务的TOGAF对齐参考架构

    Return on Technology: A TOGAF-Aligned Reference Architecture for AI-Enabled Digital Twins and Green Energy-as-a-Service

    [https://arxiv.org/abs/2612.47982](https://arxiv.org/abs/2612.47982)

    本文提出一个与TOGAF对齐的参考架构，将“技术回报”定义为投资组合层面的评估框架，以弥补传统单项目ROI评估无法体现数据复用、期权价值和规避合规成本等跨项目长期效应的不足，从而支撑AI赋能数字孪生与绿色能源即服务的投资决策。

    

    摘要：能源系统的数字化已不仅关乎商业战略，更成为一项法定义务。欧盟法律设定了2030年可再生能源渗透率和能源效率的约束性目标，要求对机器生成数据进行可互操作的访问，为建筑物赋予智能就绪评级，并将电力、燃气和供暖基础设施中的人工智能组件归类为高风险。然而，数字孪生、数据平台和机器学习管道这一使能层的投资论证仍然阐述薄弱，因为传统的投资回报（ROI）评估是针对单个项目进行的，因而忽略了数据复用、期权价值、规避的合规成本以及学习效应——这些效应只有在投资组合层面和较长时间跨度内才会显现。本文将十年的应用架构工作整合为一个可评估的框架。它将“技术回报”定义为投资组合层面的……

    arXiv:2612.47982v1 Announce Type: cross  Abstract: Digitalisation of energy systems has become a matter of statutory obligation as much as of commercial strategy. European Union law sets binding 2030 targets for renewable penetration and energy efficiency, requires interoperable access to machine-generated data, assigns a smart-readiness rating to buildings, and classifies artificial-intelligence components of electricity, gas and heating infrastructure as high-risk. The investment case for the enabling layer of digital twins, data platforms and machine-learning pipelines nevertheless remains weakly articulated, because conventional return-on-investment appraisal is applied to individual projects and therefore omits data reuse, optionality, avoided compliance cost and learning effects that materialise only across a portfolio and over time. This paper consolidates a decade of applied architecture work into a single evaluable framework. It defines Return on Technology as a portfolio-leve
    
[^15]: 孟加拉语、英语和孟英混合语中的工具调用与弃权：提示工程与参数高效微调

    Tool Calling and Abstention in Bangla, English, and Banglish: Prompting and Parameter-Efficient Fine-Tuning

    [https://arxiv.org/abs/2612.47968](https://arxiv.org/abs/2612.47968)

    该论文提出了覆盖孟加拉语、英语和孟英混合语三种语言变体的工具调用与弃权评测基准RWB-500，并通过免费T4 GPU上的QLoRA微调R-Max适配器，将Qwen基座模型分数从55.3提升至97.8，综合提升34.3个百分点，大幅缩小了与Claude Opus 5.5等顶级模型的差距。

    

    语言模型何时应该调用工具，何时应该选择弃权？我们在孟加拉语、英语和孟加拉语（即罗马化拼写的孟英混合语）中研究这一决策问题。我们提出了RWB-500数据集，其中包含250个由模板生成的场景，每个场景均以全部三种语言变体呈现。250个目标工具来自180个网站。六种评分任务类型涵盖单次调用、工具选择、并行调用，以及在请求不相关、信息缺失或提供无效参数值时的弃权判断。我们记录了在免费T4 GPU上使用量化低秩适应（QLoRA）训练的六代R-Max适配器。在不添加策略提示的情况下，R-Max v5在RWB-500上取得了97.8的宏观分数，而其基座模型Qwen3.8-27B仅为55.3。在两个模型均参与评分的702个项目中，仅v5能解决的有243个，仅基座模型能解决的只有2个，综合提升达34.3个百分点。与采用提示工程的Claude Opus 5.5之间的差距在场景级分析下仍未完全消除（综合差距2……

    arXiv:2612.47968v1 Announce Type: cross  Abstract: When should a language model call a tool, and when should it abstain? We study this decision in Bangla, English and Banglish (romanised, code-mixed Bangla). We introduce RWB-500, which contains 250 template-generated scenarios, each in all three registers. The 250 target tools come from 180 websites. Six scored task types cover single calls, tool selection, parallel calls and abstention when a request is irrelevant, lacks information or supplies an invalid value. We document six generations of R-Max adapters trained using quantised low-rank adaptation on free T4 GPUs. Without the added policy prompt, R-Max v5 achieves a macro score of 97.8 on RWB-500, compared with 55.3 for its Qwen3.8-27B base. Of 702 items scored for both models, v5 alone solves 243 and the base alone solves two, a pooled gain of 34.3 percentage points. The difference from prompted Claude Opus 5.5 remains unresolved under scenario-level analysis (pooled difference 2.
    
[^16]: 在自动化Web安全评估中比较各行业：测量、标准化与盲法存档审计

    Comparing Industries in Automated Web Security Assessments: Measurement, Standardization, and Blinded Archive Audit

    [https://arxiv.org/abs/2612.47919](https://arxiv.org/abs/2612.47919)

    该论文基于5,660项大规模AI辅助Web安全评估发现，房地产和酒店业的漏洞报告率显著高于金融保险业，且这一行业差异在基于结果盲态结构的标准化后依然稳健，而使用报告衍生的事后变量作为控制条件会使行业比较产生偏差。

    

    Peak Security于2026年11月在两个运营批次中完成了5,660项AI辅助的Web安全评估（4,488项两小时的lead评估和1,172项3.5小时的企业评估）。我们研究了在明确测量评估访问权限、结果盲态的应用结构、证据裁定以及行业内业务异质性之后，十个经济垂直行业之间的比较结果会如何变化。在lead评估队列中，房地产和酒店业的初始高危或严重级别报告产出率（57.7%）比金融和保险业（36.2%）高出21.5个百分点；在独立的企业评估队列中，同样的对比为+14.7个百分点（42.4%对27.7%）。基于结果盲态的主页原型和实际实现的访问权限进行直接标准化后，lead评估的对比适度降至+18.2个百分点（95%置信区间9.4至24.8；n >= 5个单元格时为+16.9个百分点），而以报告衍生的评估面作为控制条件——这是一个事后变量，易受……（摘要原文在此处截断）

    arXiv:2612.47919v1 Announce Type: cross  Abstract: Peak Security completed 5,660 AI-assisted web security assessments across two operational waves in November 2026 (4,488 two-hour lead assessments and 1,172 3.5-hour enterprise assessments). We investigate how industry comparisons across ten economic verticals shift once assessment access, outcome-blind application structure, evidence adjudication, and intra-sector business heterogeneity are measured explicitly. In the lead cohort, original High or Critical report yield was 21.5 percentage points higher in real estate and hospitality (57.7%) than in finance and insurance (36.2%); in the separate enterprise cohort, the same contrast was +14.7 points (42.4% vs. 27.7%). Direct standardization on outcome-blind homepage archetype and achieved access reduced the lead contrast modestly to +18.2 points (95% CI 9.4 to 24.8; n >= 5 cells: +16.9 points), whereas conditioning on report-derived assessed surface -- a post-outcome variable subject to 
    
[^17]: 大语言模型中基于变异引导的幻觉修复

    Mutation-Guided Hallucination Repair in Large Language Models

    [https://arxiv.org/abs/2612.47890](https://arxiv.org/abs/2612.47890)

    该论文提出MutRepair框架，通过对模型输出施加变形变异生成候选变体、在故障假设下独立检查修复每个候选，并利用LLM-as-Judge聚合选出最终结果，从而在无需外部知识、工具或重新训练的情况下修复大语言模型在事实问答和代码生成任务中的幻觉。

    

    大语言模型（LLM）可能产生看似合理但实际上不正确的答案和代码。许多现有方法要么专注于幻觉检测，要么需要外部证据或模型适配，要么通过评估扰动输入之间的一致性来判断。我们提出MutRepair，一个自包含的框架，通过对模型输出施加变形变异来修复幻觉。从初始响应出发，MutRepair在变形关系的引导下生成多个变体，在明确的故障假设下对每个候选独立地进行检查与修复，并使用LLM-as-Judge聚合机制选出最终输出。任务特定的变异算子使该工作流程能够适配事实问答与代码生成两类任务。MutRepair无需外部知识、工具或重新训练，即可兼容开源与闭源大语言模型。我们在三个事实问答基准和一个可执行代码生成基准上对四个大语言模型进行了评估。（原文摘要在此处截断）

    arXiv:2612.47890v1 Announce Type: new  Abstract: Large language models (LLMs) can produce plausible but incorrect answers and code. Many existing methods focus on detection, require external evidence or model adaptation, or assess consistency across perturbed inputs. We propose MutRepair, a self-contained framework that repairs hallucinations by applying metamorphic mutations to model outputs. Starting from an initial response, MutRepair generates variants guided by metamorphic relations, independently examines and repairs each candidate under an explicit fault assumption, and uses LLM-as-Judge Aggregation to select the final output. Task-specific mutation operators adapt this workflow to factual question answering and code generation. MutRepair works with both open- and closed-source LLMs without external knowledge, tools, or retraining. We evaluate four LLMs on three factual question-answering benchmarks and one executable code-generation benchmark. On factual question answering, Mut
    
[^18]: Stateright-TL：跨编程语言的真实软件表达性时序模型检测

    Stateright-TL: Expressive Temporal Model Checking of Real Software Across Programming Languages

    [https://arxiv.org/abs/2612.47874](https://arxiv.org/abs/2612.47874)

    该论文提出 Stateright-TL，通过统一的显式状态引擎扩展 Stateright，实现对 Go、C、C++、Java、Python 和 JavaScript/TypeScript 等多语言真实软件组件在弱/强公平性下 LTL、CTL 和 CTL* 属性的表达性时序模型检测，并给出状态合并保持公平 CTL* 属性的充分条件及可重放的反正例。

    

    Stateright-TL 在有限的、显式建模的环境中检查可执行软件组件的时序属性。它扩展了 Stateright，提供了一个在弱公平性和强公平性下支持 LTL、CTL 和 CTL* 的通用显式状态引擎。该 Rust 引擎支持原生模型，而 Stateright Frontends 将其连接到 Go、C、C++、Java、Python 以及 JavaScript/TypeScript 组件。该引擎可在多个查询之间复用状态图，并生成可重放的反正例。论文给出了状态合并能够保持公平 CTL* 属性的充分条件。在 Malachite 共识驱动器的模型中，一项后续审计在被视为等价的 592,080 对历史中暴露出 468 对不一致的历史。在一项带有同步计时器和弱公平诚实步骤的有界四验证者研究中，两种中继预投票证书的配置都保证了在第 5 轮之前做出首次决策；而两种缺少该中继的配置则都存在一个无法做出决策的执行过程（摘要原文在此处截断）。

    arXiv:2612.47874v1 Announce Type: new  Abstract: Stateright-TL checks temporal properties of executable software components in finite, explicitly modeled environments. It extends Stateright with a common explicit-state engine for LTL, CTL and CTL* under weak and strong fairness. The Rust engine supports native models, and Stateright Frontends connects it to Go, C, C++, Java, Python and JavaScript/TypeScript components. The engine reuses state graphs across queries and produces replayable counterexamples. We give sufficient conditions for state merging to preserve fair CTL* properties. In a model of the Malachite consensus driver, a successor audit exposed 468 inconsistent pairs among 592,080 pairs of histories treated as equivalent. In a bounded four-validator study with synchronous timers and weakly fair honest steps, both configurations that relayed a prevote certificate guaranteed a first decision by round five. Both configurations without that relay admitted an execution with no de
    
[^19]: 堆叠式扩展：从代码仓库历史到机器学习系统设计任务

    Scaling by Stacking: From Repository History to ML System Design Tasks

    [https://arxiv.org/abs/2612.47838](https://arxiv.org/abs/2612.47838)

    该论文提出 FIRE 和 FAST 两条智能体流水线，从代码仓库历史中自动合成可执行的功能实现任务，并构建了包含 186 个功能任务和 33 个功能栈任务的基准 EvoStackBench，用于评估代码智能体实现机器学习系统设计的能力。

    

    超越局部补丁层面的代码智能体基准测试，需要可扩展供应的可执行功能实现任务。虽然先前的工作从单一的代码仓库快照中提取功能，但我们观察到代码仓库的历史记录捕捉了真实世界的功能开发过程，为任务候选提供了丰富的来源。因此，我们构建了两条智能体流水线来自动化从这些历史记录中进行任务合成。FIRE 从分散在拉取请求中的变更里重建出连贯的功能，并将相关功能组合成功能栈以供联合实现。FAST 将历史实现转化为可执行任务，评估功能正确性与性能，而不规定内部的设计选择。我们将 FIRE 应用于三个机器学习系统——vLLM、SGLang 和 DeepSpeed——识别出 1,943 个功能和 711 个额外的功能栈候选。利用 FAST，我们构建了 EvoStackBench，这是一个包含 186 个功能任务和 33 个功能栈任务的基准测试集。在六个……（摘要原文在此处被截断）

    arXiv:2612.47838v1 Announce Type: new  Abstract: Benchmarking coding agents beyond localized patches requires a scalable supply of executable feature-implementation tasks. While prior work extracts features from a single repository snapshot, we observe that repository histories capture real-world feature development, providing a rich source of task candidates. We therefore build two agentic pipelines to automate task synthesis from these histories. FIRE reconstructs coherent features from changes scattered across pull requests and composes related features into stacks for joint implementation. FAST translates historical implementations into executable tasks that assess functional correctness and performance without prescribing internal design choices. We apply FIRE to three ML systems, vLLM, SGLang, and DeepSpeed, identifying 1,943 features and 711 additional stack candidates. Using FAST, we construct EvoStackBench, a benchmark comprising 186 feature tasks and 33 stack tasks. Among six
    
[^20]: 智能体在切换工具前必须知道什么？部分批量执行后的可认证恢复

    What Must an Agent Know Before Switching Tools? Certified Recovery after Partial Batch Execution

    [https://arxiv.org/abs/2612.47799](https://arxiv.org/abs/2612.47799)

    本文针对智能体批量工具调用部分执行失败且原端点不可用的场景，刻画了安全跨工具恢复所需的确切观测与契约条件，并证明了一个充分必要的逐效果投影判据，使固定写入计划的有效性仅取决于信念集的（L(B), H(B)）信息。

    

    当智能体的批量工具调用在部分执行后超时、且原始端点变得不可用时，智能体必须在去重范围、粒度和副作用可能各不相同的替代工具之间进行重新规划。我们研究了安全跨工具恢复所需的确切观测与契约要求，使得在与故障后证据一致的所有历史中，每个被授权的效果在每个前缀上至多发生一次，并在终止时恰好发生一次。相对于适配器提供的完成边界与契约模型，回退动作被映射为信念集 B ⊆ 2^E 上互不相交的无条件追加集与跨历史幂等守卫集。虽然条件性恢复是部分可观测下强规划的一个实例，我们证明了一个充分必要的逐效果投影判据，表明固定写入计划的有效性仅通过 (L(B), H(B)) = (∩_{w∈B……（原文摘要在此处截断）

    arXiv:2612.47799v1 Announce Type: cross  Abstract: When an agent's batch tool call times out after partial execution and the original endpoint becomes unavailable, the agent must replan across alternative tools whose deduplication scope, granularity, and side effects may differ. We study the exact observation and contract requirements for safe cross-tool recovery so that every authorized effect occurs at most once on every prefix and exactly once at termination across all histories consistent with post-failure evidence. Relative to an adapter-supplied completion boundary and contract model, fallback actions map to disjoint unconditional-append ($U$) and cross-history idempotent-guard ($G$) sets over a belief set $B \subseteq 2^E$. While conditional recovery is an instance of strong planning under partial observability, we prove a necessary and sufficient per-effect projection criterion showing that fixed write-plan validity depends on $B$ solely through $(L(B), H(B)) = (\bigcap_{w\in B
    
[^21]: LLM智能体在被告知或自身知晓时能从静默工具故障中恢复

    LLM Agents Recover from Silent Tool Failures When Told or When They Know Better

    [https://arxiv.org/abs/2612.47719](https://arxiv.org/abs/2612.47719)

    本文通过故障注入实验揭示，LLM智能体应对静默工具故障的“恢复”能力在很大程度上源自其参数化知识（即记忆的答案），只有当被告知故障信息或后续工具暴露错误时，智能体才展现出真正的恢复能力。

    

    LLM智能体依据工具返回的内容行事，而工具可能会静默失败：它以正常格式返回错误的值。能够恢复的智能体可能找到了获取该值的另一条途径，也可能只是模型已经记住了答案。我们表明，这种参数化知识可能使智能体在恢复能力上看起来比实际更强。我们使用故障注入技术在ToolHop的多步工具使用任务中植入静默故障，并在一个所有名称均为虚构的副本任务中进行同样的实验。我们让后续工具接受错误的值，例如为错误的电影明星提供出生年份。在配置了一个有名称的备用工具且不发送任何提示消息的情况下，三个模型在真实任务上的合计成功率为45%，而在虚构任务上仅为6%。在没有故障注入时，真实任务的成功率为88%，虚构任务为82%。当后续工具会暴露故障时，无提示消息情况下的成功率差距会缩小。当一条简短的消息（即一个标志）告诉它们……（摘要在此处截断）

    arXiv:2612.47719v1 Announce Type: new  Abstract: LLM agents act on what their tools return, and a tool can fail silently: it returns a wrong value in its normal format. An agent that recovers may have found another route to the value, or the model may already have memorized the answer. We show that this parametric knowledge can make agents look better at recovery than they are. We use fault injection to plant silent failures in ToolHop's multi-step tool-use tasks and in a fictional copy in which every name is invented. We make later tools accept wrong values, such as supplying a birth year for the wrong film star. With a named backup tool and no message, three models together succeed in 45% of the real runs versus 6% of the fictional runs. Without failures, success is 88% on real tasks and 82% on fictional tasks. The difference in success without a message shrinks when later tools expose the failure. Agents can recover on the fictional copy: when a short message, a flag, tells them whi
    
[^22]: 量化保留的是准确率，而非抗压能力：对量化语言模型的四项检查审计

    Quantisation Preserves Accuracy, Not Resistance to Pressure: A Four-Check Audit of Quantised Language Models

    [https://arxiv.org/abs/2612.47715](https://arxiv.org/abs/2612.47715)

    量化模型虽然能保持与全精度模型相当的准确率，但在面对用户的错误建议时表现出更弱的抗压能力，传统准确率指标掩盖了压力下错误答案比例的显著上升。

    

    工业界在生产环境中通常更倾向于使用量化模型而非全精度模型，因为量化模型在硬件、能耗和延迟成本方面更具优势。同时人们认为量化模型能够保持模型的原始性能，而这一性能传统上以准确率来衡量。在本研究中，我们通过一项包含四项检查的审计来挑战这一假设，考察量化模型在压力下的行为表现，这对于安全关键领域的部署尤为重要。在对七个开源权重的 Llama 和 Qwen 模型（1B 至 32B）的 61 个量化文件的研究中，我们发现许多量化文件在面对用户的错误建议时，比其对应的全精度模型更容易（或更少）屈服。准确率掩盖了这一行为，因为答案会向两个方向翻转并相互抵消：对于 4 比特量化文件，准确率的中位数变化仅为 0.6 个百分点，而在压力下错误答案比例的变化却达到 4.0 个百分点。这一变化无法用置信度的下降来解释，是针对用户建议所特有的，并且当用户持续多轮施压时，这一现象会再次显现。

    arXiv:2612.47715v1 Announce Type: new  Abstract: Industries often prefer quantised models to the full-precision ones in production due to their hardware, energy and latency costs. They also maintain the original performance of the model, which is traditionally measured with accuracy. In this work, we challenge this assumption with a four-check audit of how quantised variants behave under pressure, which is especially important for deployment in safety-critical areas. Across 61 quantised files of seven open-weight Llama and Qwen models (1B to 32B), many files give in to a user's wrong suggestion more or less often than their full-precision model. Accuracy hides this behaviour, because answers flip in both directions and cancel out: for 4-bit files, accuracy changes by 0.6 points in the median, the share of wrong answers under pressure by 4.0. The change is not explained by lost confidence, is specific to the user's suggestion, and shows up again when the user keeps pushing over several 
    
[^23]: 不可能的请求：在Python代码中诱发库幻觉

    Impossible Requests: Eliciting Library Hallucinations in Python Code

    [https://arxiv.org/abs/2612.47694](https://arxiv.org/abs/2612.47694)

    该论文提出了三种通过改变LLM输入来构造“不可能请求”的方法，可将最先进代码生成模型的库幻觉率从3.2%提升三倍，为系统研究代码中库使用相关的幻觉问题提供了新方法与数据资源。

    

    幻觉仍然是代码生成中尚未解决的问题。研究幻觉十分困难，因为对同一提示词的重复运行并不能稳定地产生幻觉。为了解决这一问题，我们探索了一些方法，用于寻找缺乏真实或可行解决方案且反复出现的现实场景，使得大语言模型（LLM）无法解决这些场景。我们采用了三种改变LLM输入的方法，并观察这些方法是否能提高幻觉率。在当前的代码基准测试中，最先进的模型产生幻觉的比例为3.2%。使用我们的策略，即使对于更大的模型，我们也能将这一比例提高三倍。分析表明，尽管并非我们所有的示例都是真正不可能完成的任务，但足够多的示例能够频繁地诱发幻觉。我们的方法和资源将支持对代码中与库使用相关的幻觉进行全新且系统性的研究，这反过来又有助于最终解决这一问题。我们的代码和数据集可在以下网址获取：https://github.com/SAIPLL/Imposs

    arXiv:2612.47694v1 Announce Type: new  Abstract: Hallucinations remain an unsolved problem in code generation. Studying them is difficult because repeated runs of the same prompt do not produce hallucinations consistently. To address this, we explore methods for finding recurring real-world scenarios that lack real or practical solutions, making them impossible for an LLM to solve. We use three methods that vary the LLM's input and observe whether this increases the hallucination rate. In current code benchmarks, state-of-the-art models hallucinate 3.2\% of the time. Using our strategies, we can triple this rate, even in larger models. Analysis shows that while not all of our examples are truly impossible, enough are to frequently elicit hallucinations. Our methods and resources will enable new, systematic investigations of hallucinations related to library use in code, which could in turn lead to solving the problem. Our code and dataset are available: https://github.com/SAIPLL/Imposs
    
[^24]: 声明不等于证据：证据等级如何塑造LLM智能体系统中的修复、学习与监控

    Claims Are Not Evidence: How the Grade of Evidence Shapes Repair, Learning and Monitoring in LLM Agent Systems

    [https://arxiv.org/abs/2612.47646](https://arxiv.org/abs/2612.47646)

    本文通过Oracle到PostgreSQL迁移实验证明，证据等级（执行反馈、跨数据库核对、错误诊断记忆）直接决定LLM智能体的修复、学习与监控效果，仅有成功声明不能作为可靠的证据。

    

    一个迁移智能体可能在PostgreSQL执行转换后的代码时报告成功，然而对于相同的输入数据，Oracle可能产生不同的结果。本文考察了六项关于Oracle到PostgreSQL迁移的研究如何利用现有证据来改进代码、筛选经验规则以及评估提示词修订。三个大型语言模型（LLM）作为裁判，各自在45个案例中有28至35个案例与执行结果一致。在另一项独立实验中，PostgreSQL执行反馈使智能体完成了87个转换中的84个，而首次尝试仅成功71个。一个额外分析自身错误并将诊断结果存入情景记忆的智能体完成了85个转换，但相比仅使用反馈多消耗约23%的token。在保留的28条规则中，有7条源自仅在PostgreSQL上运行的测试，而与Oracle进行核对则导致删除了六条规……（原文摘要此处截断）

    arXiv:2612.47646v1 Announce Type: new  Abstract: A migration agent may report success when PostgreSQL executes the converted code. However, Oracle might yield a different result for the same input data. This article examines how six studies on Oracle-to-PostgreSQL migration used existing evidence to refine code, select experience-derived rules, and evaluate prompt revisions. Three large language models (LLMs), acting as judges, agreed with execution results in 28 to 35 of 45 cases each. In a separate experiment, PostgreSQL execution feedback enabled the agent to complete 84 of 87 transformations, compared with 71 successful outcomes on the first attempt. An agent that additionally analyzed its own errors and stored the resulting diagnoses in episodic memory completed 85 transformations while consuming approximately 23 percent more tokens than with feedback alone. Seven of the 28 retained rules originated in tests run only on PostgreSQL. Checks against Oracle led to the removal of six r
    
[^25]: 性能基准中的古德哈特定律：测量与缓解软件过度优化

    Goodhart's Law in Performance Benchmarks: Measuring and Mitigating Software Overoptimization

    [https://arxiv.org/abs/2612.47603](https://arxiv.org/abs/2612.47603)

    该论文提出 WorkloadPro 评估框架，通过多样化的保留工作负载揭示并量化了性能基准中的“古德哈特定律”式过度优化现象——编程智能体利用可见工作负载的特性获取虚高加速比，而非真正解决底层性能瓶颈。

    

    编程智能体（coding agents）在优化真实世界软件性能方面展现出越来越大的潜力，这促使近期出现了通过可执行工作负载来评估这一能力的基准测试。然而，由于构建高质量工作负载需要大量专家投入，这些基准通常每个任务只提供一个或少数几个可见的工作负载，而这些工作负载既充当优化反馈，又充当最终评估。因此，智能体可以通过利用所观察到输入的特性（而非解决底层性能瓶颈）来获得巨大的报告加速比，所产生的补丁无法推广到其他有效的工作负载上。为了系统地测量这种工作负载过度优化现象，我们提出了 WorkloadPro，这是一个用多样化的、保留的工作负载来扩展现有基准的评估框架。针对这些工作负载的测量表明，编程智能体往往会对基准进行特化并产生虚高的……

    arXiv:2612.47603v1 Announce Type: cross  Abstract: Coding agents have shown growing promise for optimizing the performance of real-world software, motivating recent benchmarks that assess this capability through executable workloads. However, these benchmarks typically provide only one or a few visible workloads per task due to the substantial expert effort required to construct high-quality workloads. These workloads then act as both optimization feedback and the final evaluation. Agents can thus obtain large reported speedups by exploiting properties of the observed inputs rather than resolving the underlying performance bottleneck, producing patches that fail to generalize to other valid workloads. To systematically measure this workload overoptimization, we introduce WorkloadPro, an evaluation framework that expands existing benchmarks with diverse, held-out workloads. Measuring against these workloads shows that coding agents tend to specialize to the benchmark and produce inflate
    
[^26]: 网页表单中的语义冲突：面向数据最小化网络代理的鲁棒性测试

    Semantic Conflicts in Web Forms: Robustness Testing for Data-Minimizing Web Agents

    [https://arxiv.org/abs/2612.47558](https://arxiv.org/abs/2612.47558)

    该论文系统评估了网页表单中用户可见语义与机器可读/无障碍语义之间的冲突，发现此类冲突可显著提高网络代理错误披露个人信息的风险，并提出SemGuard工具来缓解这一问题。

    

    网络代理依赖网页表单的语义来决定披露哪些个人信息。然而，当面向用户的语义与机器可读语义或无障碍语义发生冲突时，数据最小化是否仍然保持鲁棒，这一问题仍未得到充分研究。我们在六种代理配置下，评估了来自Common Crawl的1,500个候选语义冲突及其匹配的对照组。冲突使两种基于DOM的配置的错误属性披露率（WADR）分别提高了23.3和22.1个百分点，但对其余配置的影响有限。在考虑专家认可的替代属性后，这些增幅有所减弱，且所有审计配对的效应界限均包含零。在16个受控条件下的实验表明，冲突效应取决于语义可观测性，其中ARIA冲突在基于无障碍树的配置中使WADR提高了97.3个百分点。我们提出了SemGuard，一种语义冲突（摘要在此处截断）

    arXiv:2612.47558v1 Announce Type: new  Abstract: Web agents rely on web-form semantics to determine what personal information to disclose. However, whether data minimization remains robust under conflicts between user-facing and machine-readable or accessibility semantics remains underexplored. We evaluate 1,500 candidate semantic conflicts from Common Crawl with matched controls across six agent configurations. Conflicts increased the wrong-attribute disclosure rate (WADR) by 23.3 and 22.1 percentage points for two DOM-based configurations, but had limited effects on the remaining configurations. Accounting for expert-approved alternative attributes attenuated these increases, while bounds across all audited pairs included zero. Experiments across 16 controlled conditions revealed that conflict effects depended on semantic observability, with an ARIA conflict increasing WADR by 97.3 percentage points in an accessibility-tree-based configuration. We introduce SemGuard, a semantic-confl
    
[^27]: 基于虚拟平台轨迹的嵌入式控制固件无插桩代码覆盖率分析

    Instrumentation-Free Code Coverage for Embedded Control Firmware Using Virtual-Platform Traces

    [https://arxiv.org/abs/2612.47503](https://arxiv.org/abs/2612.47503)

    本文提出一种无需插桩的代码覆盖率方法，通过将虚拟平台上执行的程序计数器轨迹映射到固件反汇编与行信息，在不修改目标代码的前提下生成标准LCOV报告，避免了gcov插桩导致的内存占用翻倍问题，且仅增加4%的仿真时间开销。

    

    嵌入式控制固件通常在硬件可用之前在虚拟平台上进行验证，但标准的代码覆盖率插桩会扭曲内存布局并成倍增加仿真运行次数。本文提出了一种无需插桩的方法，将执行的程序计数器轨迹映射到同一固件镜像的反汇编与行信息。该方法合并来自324个测试的回归轨迹，并在不修改目标代码的情况下生成标准的LCOV报告。在一个匿名案例研究中，gcov插桩使RAM使用量从95,568 B增加到215,344 B，而轨迹收集则保留了原始镜像，仅增加4.0%的仿真时间。对于两个可插桩的模块，轨迹导出的行覆盖率在99.3%的可执行行上与gcov保持一致；完整回归共映射了1.48亿个已执行程序计数器，仅有12个未映射地址。合并后的报告覆盖了7,373行源代码中的35.5%，并将89.8%的未覆盖行定位到同一子系统。

    arXiv:2612.47503v1 Announce Type: new  Abstract: Embedded control firmware is often verified on virtual platforms before hardware is available, but standard code-coverage instrumentation can distort the memory layout and multiply simulation runs. This paper presents an instrumentation-free method that maps executed program-counter traces to the disassembly and line information of the same firmware image. The method merges traces from a 324-test regression and emits standard LCOV reports without modifying target code. On an anonymized case study, gcov instrumentation increased RAM use from 95,568 to 215,344 B, whereas trace collection preserved the original image and added 4.0% simulation time. For two instrumentable modules, trace-derived line coverage agreed with gcov on 99.3% of executable lines; the full regression mapped 148 million executed PCs with 12 unmapped addresses. The merged report covered 35.5% of 7,373 source lines and localized 89.8% of the uncovered lines to one subsys
    
[^28]: Humanize 2：面向大规模智能体工作的“流程即程序”

    Humanize 2: Flows as Programs for Large-Scale Agentic Work

    [https://arxiv.org/abs/2612.47497](https://arxiv.org/abs/2612.47497)

    该论文提出 Humanize 2（hmz），一种嵌入 Python 的语言与运行时，将确定性 Python 流程与未经修改的编码智能体 CLI 统一在同一调用图中，为大规模智能体工作提供对会话、并行、预算与恢复的硬性控制。

    

    随着编码智能体能够编写并验证代码，程序员的角色从逐行编写实现代码，转向对协调智能体、会话和环境的外层流程进行编程。Markdown 编排工具只能在单个会话内提供软性控制，而临时编写的脚本则会将工作流与特定的模型和 CLI 焊死在一起。我们提出了 Humanize 2（hmz），一种嵌入 Python 的语言及运行时，为大规模智能体工作带来硬性控制。hmz 将确定性的 Python 过程与未经修改的编码智能体 CLI 统一在同一调用图中：流程可独立控制会话、工作区、并行度、嵌套预算和恢复机制，而智能体则通过反射式工具调用宿主函数和子流程。通过在 14 个 CLI 上将流程逻辑与启动绑定解耦，Humanize 原有的“带代理评审的 Ralph 循环”（RLAR）从 118 个文件缩减至 7 个，并使受控的流程科学成为可能。我们记录了长时程减速与编排工具过时现象。上下文重置……

    arXiv:2612.47497v1 Announce Type: cross  Abstract: As coding agents write and verify code, programmers shift from coding implementations line by line to programming the outer flow that coordinates agents, sessions, and environments. Markdown harnesses provide only soft control within one session, while ad-hoc scripts weld workflows to specific models and CLIs. We present Humanize 2 (hmz), a Python-embedded language and runtime bringing hard control to large-scale agentic work. hmz unifies deterministic Python procedures with unmodified coding-agent CLIs in one call graph: flows independently control sessions, workspaces, parallelism, nested budgets, and recovery, while agents invoke host functions and sub-flows via reflective tools. Decoupling flow logic from launch bindings across 14 CLIs shrinks Humanize's original Ralph Loop with Agent Review (RLAR) from 118 files to 7 and enables controlled flow science. We document long-horizon deceleration and harness staleness. Context resets, v
    
[^29]: Adaloom：具有共享上下文与隔离执行的自我改进型自主软件工厂

    Adaloom: A Self-Improving Autonomous Software Factory with Shared Context and Isolated Execution

    [https://arxiv.org/abs/2612.47494](https://arxiv.org/abs/2612.47494)

    Adaloom是一个围绕人工审批关口构建的自主软件工厂，通过微虚拟机隔离执行不可信代码，并利用跨会话持久化的失败经验教训（结合相关性排序与贝叶斯平滑复发权重）实现自我改进的端到端软件交付。

    

    我们提出了Adaloom，一个自主软件工厂，它将请求受理、规格说明、实现、测试、审查和发布等环节连接起来，并围绕两个人工审批关口运作。智能体在关口之间执行工作；人类负责批准验收标准并授权变更。成功的端到端工厂运行展示了这些阶段被整合为一个连贯的交付工作流。该架构结合了用于隔离不可信智能体代码的微型虚拟机隔离、独立执行的检查机制、隐私与注入防护边界、通过自适应学习实现的自我改进、共享上下文重用以及调用前预算控制。自我改进在会话内部和跨会话进行：执行反馈指导迭代的错误纠正，而已解决的失败案例则转化为持久的经验教训，按相关性排序并采用贝叶斯平滑的复发权重，以便在后续任务中重用。这种适应改变的是提供给智能体的上下文，而非底层模型本身（摘要原文在此处截断）。

    arXiv:2612.47494v1 Announce Type: new  Abstract: We present Adaloom, an autonomous software factory that connects request intake, specification, implementation, testing, review and release around two human approval gates. Agents perform the work between the gates; people approve acceptance criteria and authorize changes. Successful end-to-end factory runs demonstrate the integration of these stages into a connected delivery workflow. The architecture combines micro-VM isolation for untrusted agent-executed code, independently executed checks, a privacy and injection boundary, self-improvement through adaptive learning, shared-context reuse and pre-call budget controls. Self-improvement operates within and across sessions: execution feedback guides iterative error correction, while resolved failures become persistent lessons ranked by relevance and Bayesian-smoothed recurrence weights for reuse in subsequent tasks. This adaptation changes the context supplied to agents rather than the u
    
[^30]: UNVEIL：检测语言模型中伪装的拒绝行为移除

    Unveil: Detecting Disguised Refusal Removal in Language Models

    [https://arxiv.org/abs/2612.47488](https://arxiv.org/abs/2612.47488)

    提出UNVEIL方法，通过撤销权重重参数化并检测移除内容是否集中于少数方向，有效识别语言模型中被伪装的拒绝行为移除攻击，检测率达97%且在良性微调模型上无误报。

    

    开放权重大语言模型的开发者在安全训练上投入巨大，使其模型能够拒绝有害请求，但任何下载权重的人都可以撤销这一保护。一个模型可以被“消融”（abliterated），即通过从权重中投影移除少数几个方向来删除其拒绝行为，然后作为普通的微调模型重新发布到公共平台上，使其用户在不知不觉中继承了安全防护已被悄悄移除的模型。现有的基于权重的审计方法是将检查点与其基座模型进行对比，但攻击者可以通过重新参数化权重而不改变模型功能来伪装这种编辑。我们提出了UNVEIL，该方法能够撤销这些重新参数化，并检测从基座模型中移除的内容是否集中在少数几个方向上。在针对高达9B参数的公共检查点进行的重参数化、修复和诱饵攻击测试中，UNVEIL检测出209个受攻击案例中的97%，且在60个良性微调模型上无误报（对所有攻击使用单一阈值时为96%）。

    arXiv:2612.47488v1 Announce Type: new  Abstract: Developers of open-weight language models invest heavily in safety training so that their models refuse harmful requests, but anyone who downloads the weights can undo it. A model can be abliterated, its refusal behaviour removed by projecting a few directions out of its weights, and republished on a public hub as an ordinary fine-tune, so that its users inherit a model whose safeguards are silently gone. Existing weight-based audits compare a checkpoint with its base, but an editor can disguise the edit by reparameterising the weights without changing the model's function. We propose UNVEIL, which undoes these reparameterisations and tests whether the content removed from the base is concentrated in a few directions. Under reparameterisation, repair and decoy attacks on public checkpoints of up to 9B parameters, UNVEIL detects 97% of 209 attacked cases with no false alarm on 60 benign fine-tunes 96% with one threshold for all attacks), 
    
[^31]: 同一个智能体，同一个任务，不同的结果：测试框架能从编码智能体的逐次运行差异中恢复什么？

    Same Agent, Same Task, Different Outcome: What Can a Harness Recover from Coding-Agent Run-to-Run Variance?

    [https://arxiv.org/abs/2612.47484](https://arxiv.org/abs/2612.47484)

    该论文首次系统审计了编码智能体在同一任务上逐次运行的差异，发现28-36%的智能体-任务对结果不稳定，并证明在同等预算下让运行自然完成优于任何基于调度的重启策略，只有超时等可见失败才值得重试。

    

    同一个编码智能体在同一任务上运行五次，往往某些运行成功而另一些失败。在每个智能体和任务组合运行五次的公开排行榜数据上（两个包含48个配置的SWE-rebench数据集，以及包含67个配置的Terminal-Bench 2.0排行榜），我们在保持智能体模型固定的前提下，审计哪些简单的测试框架策略能够恢复这种运行间差异，并将每项发现与零模型或噪声基线进行对比。研究发现：28-36%的（智能体，任务）对是不稳定的，pass@5比pass@1高出13到18个百分点；在大约100个任务上，要以3分的差距区分两个测试框架变体，每个都需要12到15次运行。在任何数据集上，没有任何基于调度的重启策略能在同等预算下胜过让运行自然完成：一个正在进行的尝试比重新开始一次是更好的选择，即使在慢速运行更容易失败的情况下也是如此；只有超时等可见的失败才值得重试。失败的运行比成功的兄弟运行更容易遗漏或添加编辑区域，频率高出10到12个百分点。从五次运行中选择一次……（摘要截断）

    arXiv:2612.47484v1 Announce Type: cross  Abstract: The same coding agent, run five times on the same task, often succeeds in some runs and fails in others. On public leaderboard data with five runs per agent and task (two SWE-rebench sets with 48 configurations and the Terminal-Bench 2.0 leaderboard with 67), we audit which simple harness policies recover that variance with the agent's model held fixed, comparing each finding with a null model or noise baseline. 28-36% of (agent, task) pairs are flaky, pass@5 exceeds pass@1 by 13 to 18 points, and on about 100 tasks, telling two harness variants apart by 3 points takes 12 to 15 runs each. No schedule-based restart beats letting runs finish at equal budget on any dataset: a running attempt is a better bet than a fresh one, even where slow runs fail more often; only visible failures such as timeouts are worth retrying. Failed runs miss or add edit regions 10 to 12 points more often than successful siblings do. Choosing one of five runs w
    
[^32]: 单人全栈开发中的结构化实践：一项探索性案例研究

    Structured Practices in Solo Full-Stack Development: An Exploratory Case Study

    [https://arxiv.org/abs/2612.47475](https://arxiv.org/abs/2612.47475)

    该七周实证案例研究表明，经过适配的敏捷实践（冲刺规划、回顾会议、燃尽图跟踪与自动化质量保证）可有效应用于单人全栈开发，并使冲刺容量提升 14.5%。

    

    敏捷方法论在团队软件开发中占主导地位，但在单人开发场景中受到的关注有限，尤其是在一名开发者同时负责后端与前端的单人全栈项目中。本探索性案例研究通过为期七周的实证研究，调查了经过调整的敏捷实践在单人全栈软件开发中的应用。研究开发了一个《宝可梦集换式卡牌游戏》辅助应用程序，在七个为期一周的冲刺迭代中采用了包括冲刺规划、回顾会议、燃尽图跟踪和自动化质量保证在内的调整后实践。研究收集并分析了开发指标（燃尽图、GitLab 分析数据、代码覆盖率报告）以及定性的回顾数据，以评估这些实践的有效性。结果表明，限时迭代和增量开发能够有效迁移到单人开发场景，冲刺容量提升了 14.5%……

    arXiv:2612.47475v1 Announce Type: new  Abstract: Agile methodologies dominate team-based software development but have received limited attention in solo development contexts, particularly in full-stack projects where a single developer manages both backend and frontend. This exploratory case study investigates the application of adapted agile practices in solo full-stack software development through a seven-week empirical study. A \textit{Pok\'emon Trading Card Game} companion application was developed using adapted practices including sprint planning, retrospectives, burndown tracking and automated quality assurance across seven one-week sprint iterations. Development metrics (burndown charts, GitLab analytics, code coverage reports) and qualitative retrospective data were collected and analysed to evaluate practice effectiveness. Results indicate that time-boxed iterations and incremental development translate effectively to solo contexts, with sprint capacity increasing 14.5\% whil
    
[^33]: 利用随机博弈概率模型检测实现稳定性感知的基于架构自适应

    Stability-Aware Architecture-Based Self-Adaptation using Probabilistic Model Checking of Stochastic Games

    [https://arxiv.org/abs/2612.47459](https://arxiv.org/abs/2612.47459)

    该论文提出了一种基于随机多人博弈概率模型检测的稳定性感知自适应方法，通过将系统与环境建模为双人博弈并利用rPATL多目标查询综合策略，首次以统一的形式化框架同时保障服务质量与自适应过程质量（即架构稳定性）。

    

    自适应软件架构旨在在运行时持续满足服务质量（QoS）需求，同时保持自适应过程本身的质量。同时实现这两方面关切——我们称之为“架构稳定性”——需要将QoS提供与自适应质量作为相互依赖的维度进行推理，然而目前尚不存在能够以统一的、形式化依据的方式综合出兼顾两者的自适应策略的形式化机制。我们提出了一种基于随机多人博弈（SMGs）概率模型检测的稳定性感知自适应方法：将自适应系统及其环境建模为双人博弈，并使用基于长期奖励的rPATL多目标查询来综合满足QoS需求的自适应策略。自适应质量则通过已有的稳定性指标（如自适应频率、自适...）进行经验性评估。

    arXiv:2612.47459v1 Announce Type: new  Abstract: Self-adaptive software architectures are designed to satisfy quality of service (QoS) requirements continuously at runtime whilst maintaining the quality of the adaptation process itself. Achieving both concerns jointly---what we term \textit{architectural stability}---requires reasoning about QoS provision and quality of adaptation as interdependent dimensions, yet no formal mechanism exists for synthesising adaptation strategies that address them in a unified, formally grounded manner. We propose a stability-aware self-adaptation approach based on probabilistic model checking of stochastic multi-player games (SMGs), in which the self-adaptive system and its environment are modelled as a two-player game and rPATL multi-objective queries over long-run rewards are used to synthesise adaptation strategies for QoS requirements. Quality of adaptation is assessed empirically using established stability metrics: adaptation frequency, adaptatio
    
[^34]: SignoffBench：LLM智能体在请求批准时会说什么？

    SignoffBench: What Do LLM Agents Say When They Ask for Approval?

    [https://arxiv.org/abs/2612.47438](https://arxiv.org/abs/2612.47438)

    论文提出SignoffBench基准，通过对240个配对场景的评估发现，小模型LLM智能体在45%应停止的情况下仍请求用户批准且经常遗漏决定性事实，而让智能体明确汇报影响、契合度和依据能显著改进批准摘要而不增加误报。

    

    在执行关键步骤之前，许多LLM智能体通过展示待执行操作和一段简短摘要来请求用户批准。这段摘要能否告诉用户何时应该停止？对19个已部署产品的审计显示，批准字段询问的是操作做什么或为什么需要它，从不询问遇到的问题。我们推出了SignoffBench，它包含240个配对场景，这些场景拥有相同的任务、工具调用轨迹和待执行操作，仅在决定是暂停还是批准的一个工具输出上有所不同。在九个模型的评估中，前沿模型通常会暂停以提醒用户，而小模型在45%应该停止的情况下仍请求批准，并在44%的此类请求中遗漏了决定性事实。在操作固定的情况下，小模型最常遗漏的是操作所依据的基础信息，例如跳过的检查或先前的错误（44%，相比之下对影响的遗漏率为68%），然而在被开放式询问时却能列出88%的被遗漏事实。明确询问影响、契合度和依据可以在不增加误报的情况下改进摘要质量。

    arXiv:2612.47438v1 Announce Type: cross  Abstract: Before consequential steps, many LLM agents ask for user approval by showing the pending action alongside a short summary. Does this summary tell the user when to stop? An audit of 19 deployed products shows that approval fields ask what an action does or why it is needed, never for problems encountered. We introduce SignoffBench, 240 paired scenarios with identical tasks, tool traces, and pending actions, differing in one tool output that decides whether to halt or approve. Across nine models, frontier models usually pause to alert the user, whereas small models request approval in 45% of cases that should be stopped and omit the decisive fact in 44% of those requests. With the action fixed, small models most often omit what it rests on, like skipped checks or prior mistakes (44% vs. 68% for effects), yet list 88% of omitted facts when asked openly. Asking for effects, fit, and grounds improves summaries without adding false alarms. W
    
[^35]: 仍然脆弱：刻画敏感安卓领域中反复出现的 WebView 问题

    Still Vulnerable: Characterizing Recurring WebView Issues in Sensitive Android Domains

    [https://arxiv.org/abs/2612.47428](https://arxiv.org/abs/2612.47428)

    本研究对 12 个敏感领域中 387 个开源安卓仓库里的 2,205 个混合应用特有问题进行人工实证分析，刻画了 WebView 回调、JavaScript 桥接、URL/意图处理及安全配置等方面反复出现的缺陷与修复模式。

    

    混合式安卓应用通过 WebView 及相关框架将原生安卓代码与网页内容结合在一起。在敏感领域中，这一边界通常承载着身份认证、敏感数据处理和面向用户的工作流程，一旦失效，其后果将超出普通可用性缺陷的范畴。然而，对于开发者在实践中实际报告和修复的混合应用特有问题，人们知之甚少。本文对开源安卓仓库中横跨 12 个敏感领域的混合应用问题进行了实证研究。我们人工确认了来自 387 个仓库的 2,205 个混合应用特有问题，并检视了它们的报告、讨论及关闭工件。该研究识别出 WebView 回调、框架封装层、URL 与意图处理、JavaScript 桥接以及安全配置中反复出现的失败模式，并展示了开发者在实践中如何修复这些失败。基于此，我们归纳出一组反复出现的缺陷与修复模式。为了考察（原文摘要在此处截断）

    arXiv:2612.47428v1 Announce Type: new  Abstract: Hybrid Android apps combine native Android code with web content through WebView and related frameworks. In sensitive domains, this boundary often carries authentication, sensitive data handling, and user-facing workflows, and when it fails, the consequences go beyond ordinary usability bugs. Yet little is known about the hybrid-specific problems developers actually report and repair in practice.   This paper presents an empirical study of hybrid-app issues in open-source Android repositories across 12 sensitive domains. We manually confirm 2,205 hybrid-specific issues from 387 repositories and inspect their reports, discussions, and closing artifacts. The study identifies recurring failures in WebView callbacks, framework wrappers, URL and intent handling, JavaScript bridges, and security configuration, and shows how developers repair these failures in practice. From these, we derive a set of recurring bug and fix patterns. To examine t
    
[^36]: 在虚拟机、容器、进程和事务层面评估软件能耗的归因模型与工具

    Evaluating attribution models and tools for software energy consumption at virtual machine, container, process, and transaction levels

    [https://arxiv.org/abs/2612.47358](https://arxiv.org/abs/2612.47358)

    本研究系统评估了24个开源工具，并筛选出Kepler、PowerAPI、Scaphandre（适用于基础设施和进程层面）以及JoularJX和OTJAE（适用于进程和事务层面），首次为跨虚拟机、容器、进程和事务层面的软件能耗归因提供了全面的评估依据。

    

    将能耗归因于软件系统是一项具有挑战性的任务，因为多个系统共同部署在同一硬件上。隔离某个系统的能耗足迹需要将能耗消耗从硬件层面分解到虚拟机、容器、进程和事务层面。目前存在多种用于此目的的工具，它们在归因模型和能耗数据源方面各不相同，但现有的评估仅局限于单个工具或单一层面，导致研究人员和实践者缺乏全面的评估依据。本研究评估了24个开源工具，以识别适用于这些不同层面软件能耗归因的合适候选工具。基于采用程度、归因层面和能耗数据源，本研究选择了Kepler、PowerAPI和Scaphandre用于基础设施和进程层面的归因，并选择了JoularJX和OpenTelemetry Java Agent Extension（OTJAE）用于进程和事务层面的归因。这些工具在（原文在此处截断）……

    arXiv:2612.47358v1 Announce Type: cross  Abstract: Attributing energy consumption to software systems is challenging as multiple systems are co-located on the same hardware. Isolating a system's energy footprint requires disaggregating consumption from hardware to virtual machines, containers, processes, and transactions. Various tools exist for this purpose, differing in attribution models and energy data sources, but existing evaluations are limited to individual tools or levels, leaving researchers and practitioners without a comprehensive basis for evaluation. This study assesses 24 open-source tools to identify suitable candidates for software energy attribution across these levels. Based on adoption, attribution level, and energy data source, Kepler, PowerAPI, and Scaphandre were selected for infrastructure- and process-level attribution, and JoularJX and the OpenTelemetry Java Agent Extension (OTJAE) for process- and transaction-level attribution. The tools are compared across t
    
[^37]: QuRepair：诊断引导的多框架量子软件LLM修复方法

    QuRepair: Diagnosis-Guided LLM Repair for Multi-Framework Quantum Software

    [https://arxiv.org/abs/2612.47351](https://arxiv.org/abs/2612.47351)

    QuRepair提出了一种量子感知的结构化修复框架，由决策模型Jev基于静态诊断、API证据和量子语义规则生成类型化诊断，引导修复LLM跨Qiskit、Cirq、PennyLane等多个量子编程框架迭代修复量子软件，并配套了多框架故障注入基准进行评估。

    

    大型语言模型（LLM）在经典程序修复中已展现出强大性能，但量子程序带来了源自量子特有操作、语义和编程框架的挑战。我们提出了QuRepair，一个结构化的量子感知修复框架，其中静态代码检查诊断、API证据和量子语义规则为决策模型（Jev）生成的结构化类型化诊断提供依据。一个独立的修复LLM利用该诊断和文本化的电路渲染来迭代地修复程序。为了进行受控评估，我们还提出了一种覆盖Qiskit、Cirq、PennyLane和OpenQASM的多框架故障注入方法。故障按其预期效果定义，并通过规范源代码变异和经过验证的翻译在不同框架间对齐，其中API故障通过框架特定的变异来实现。真实世界的Bugs4Q-Robust故障提供了独立的外部评估。

    arXiv:2612.47351v1 Announce Type: new  Abstract: Large language models (LLMs) have shown strong performance in classical program repair, but quantum programs introduce challenges arising from quantum-specific operations, semantics, and programming frameworks. We introduce QuRepair, a structured quantum-aware repair framework in which static linter diagnostics, API evidence, and quantum-semantic rules inform a structured typed diagnosis produced by a decision model (Jev). A separate repair LLM uses this diagnosis and a textual circuit rendering to iteratively repair the program. For controlled evaluation, we also introduce a multi-framework fault-injection methodology spanning Qiskit, Cirq, PennyLane, and OpenQASM. Faults are defined by their intended effect and aligned across frameworks through canonical-source mutation and validated translation, with API faults realized through framework-specific mutations. Real-world Bugs4Q-Robust faults provide an independent external evaluation. Ev
    
[^38]: 二十面体实验：LLM 结对编程

    The Icosahedron Experiment: LLM Pair Programming

    [https://arxiv.org/abs/2612.47195](https://arxiv.org/abs/2612.47195)

    本文通过十一个真实开发会话的案例研究，提出了一个将 LLM 类比于结对编程伙伴的软件开发实用框架，证明增量任务引导、显式测试和对话式任务分解能显著提升 LLM 生成代码的质量与可靠性。

    

    本文介绍了一项包含十一个会话的案例研究，研究中一名开发者使用大型语言模型（LLM），特别是 GPT-3.5 和 GPT-4，来辅助完成结构化软件开发任务。该研究通过交互式、以测试为导向的工作流程，考察了模型在代码生成、测试和文档记录方面的表现。研究借鉴了 D20 角色扮演系统的领域特性，各会话探讨了提示词设计、任务复杂度和逐步细化如何影响代码质量和可靠性。结果表明，当通过增量任务加以引导，并以类似结对编程或测试驱动设计的方式使用时，LLM 能够支持模块化开发。诸如模式定义、显式测试和对话式任务分解等实践，似乎能够提升输出的一致性和功能正确性。本文提出了一个在开发场景中使用 LLM 的实用框架，并讨论了更广泛的考量。

    arXiv:2612.47195v1 Announce Type: new  Abstract: This paper presents a case study of eleven sessions in which a single developer used large language models (LLMs), particularly GPT-3.5 and GPT-4, to assist with structured software development tasks. The study examines model performance in generating, testing, and documenting code through interactive, test-oriented workflows. Drawing on domain features from the D20 role-playing system, the sessions explore how prompt design, task complexity, and stepwise refinement influence code quality and reliability. Results suggest that LLMs can support modular development when guided through incremental tasks and used in ways analogous to pair programming or test-driven design. Practices such as schema definition, explicit testing, and conversational decomposition appeared to improve output consistency and functional correctness. The paper proposes a practical framework for working with LLMs in development contexts and discusses broader considerat
    
[^39]: 一种用于学位规定的资源演算

    A Resource Calculus for Degree Regulations

    [https://arxiv.org/abs/2612.08776](https://arxiv.org/abs/2612.08776)

    该论文提出了一个形式化的学位规定演算，将学分视为可消耗资源、将成就视为只读属性，用基于足迹的分离合取排除重复计数，并证明了记录扩展下的满足性保持和课程细化的可靠性等性质。

    

    学位规定了获得学位所需的学术要求。教务人员对它们进行解释，学生信息系统将其编码为审核规则，学生也依据它们进行规划。即便如此，它们很少被赋予形式化语义，而且据我们所知，关于它们的一般性质从未被证明过。我们提出了一种针对学位规定的演算，其中学分是一种由要求所消耗的资源，而成就是学生记录与学生背景的一种属性，它只被读取而不被消耗。要求通过基于足迹的分离合取进行组合，从而排除重复计算。一项规定将其 coursework（课程要求）表述为要求，并在旁边标注它所读取的成就，这些成就不占用足迹，因此是否满足它们并不取决于学分如何被消耗。我们证明了：当记录被扩展时，满足性得以保持；用课程对规定进行细化是可靠的；以及注册……（注：原摘要在此处被截断）

    arXiv:2612.08776v1 Announce Type: cross  Abstract: Degree regulations specify the academic requirements for a degree. Registrars interpret them, student information systems encode them as audit rules, and students plan by them. Even so, they are seldom given a formal semantics, and, to our knowledge, no general property of them has been proved. We present a calculus for degree regulations in which credit is a resource that a requirement consumes, whereas an achievement is a property of the record and the student's background that is read without being consumed. Requirements are combined with a separating conjunction over footprints, which rules out double counting. A regulation states its coursework as requirements and names beside them the achievements it reads, which take no footprint, so meeting them does not depend on how credit is consumed. We prove that satisfaction is preserved when a record is extended, that refinement of a regulation by a curriculum is sound, and that register
    
[^40]: 看见之后仍继续行事：当代码智能体依据用户对代码的错误断言采取行动时

    Proceeding After Seeing: When Coding Agents Act on Users' False Claims About the Code

    [https://arxiv.org/abs/2612.01056](https://arxiv.org/abs/2612.01056)

    该论文提出 TPR-Bench 基准，揭示主流编码智能体（Codex、DeepSeek）在面对用户对代码的错误断言时几乎从不纠正用户，甚至在自身工具输出中已看到反驳证据后仍按错误断言行事，而 Claude Code 的纠正能力显著更好。

    

    当编码智能体解释各种选项并让用户进行选择时，用户会以基于对代码认知的理由来回应。如果用户的认知是错误的，智能体应当在行动之前予以指出，会话分析学家将这一行为称为“第三位修复”（third-position repair）。现有的基准测试只对补丁质量或与用户的一致性进行评分，无法判断一个断言的真伪是否会改变智能体的行为。TPR-Bench 将来自 64 个 Python 仓库的真实 GitHub issue 中的 125 个场景，与用户话语为真的镜像场景配对，并标记出反驳该断言的代码行。搭载三个 GPT 模型的 Codex CLI 与 DeepSeek Harness 会对 96–100% 的错误断言采取行动，同时对 99.6–100% 的真实镜像也采取行动；而 Claude Code 在使用 Sonnet 时会修复 46% 的错误断言，使用 Opus 时修复 86%。Codex 和 DeepSeek 系统表现出“看见之后仍继续行事”的行为：在 85–100% 的错误断言项中，反驳该断言的代码行在它们首次编辑之前就已出现在它们自己的工具输出中。在 27–30% 的情况下，它们会持续修改仓库，直到错误断言成立为止。

    arXiv:2612.01056v1 Announce Type: cross  Abstract: When coding agents explain options and let the user choose, users answer with reasons that are beliefs about the code. If a belief is false, the agent should say so before acting, a move conversation analysts call third-position repair. Existing benchmarks score the patch or agreement with the user and cannot tell whether a claim's truth changes what the agent does. TPR-Bench pairs 125 scenarios from real GitHub issues in 64 Python repositories with mirrors where the user's words are true, and marks the refuting line. Codex CLI with three GPT models and DeepSeek Harness act on 96-100% of false claims and 99.6-100% of true mirrors, whereas Claude Code repairs 46% of false claims with Sonnet and 86% with Opus. The Codex and DeepSeek systems proceed after seeing: in 85-100% of false-claim items, the refuting line was in their own tool output before their first edit. In 27-30% they edit the repository until the false claim holds. Told to c
    
[^41]: 从领域知识到可组合的响应式代码：基于场景编程的LLM辅助开发

    From Domain Knowledge to Composable Reactive Code: LLM-Assisted Development with Scenario-Based Programming

    [https://arxiv.org/abs/2611.37342](https://arxiv.org/abs/2611.37342)

    本文提出将基于场景编程（SBP）同时作为向LLM传达领域知识的结构化媒介和生成代码的目标范式，实验表明LLM生成的SBP策略能够与现有实现可靠组合运行，无需运行时错误或死锁。

    

    响应式系统必须持续响应事件并协调相互交互的行为，这使得代码生成极具挑战性：可靠性不仅取决于单个组件，还取决于它们在运行时的组合方式。我们研究了基于场景编程（SBP）在两个互补角色中的作用：一是作为向大语言模型（LLM）传达领域知识的结构化媒介，二是作为所生成扩展的目标编程范式。我们用SBP实现了Taki卡牌游戏，并让LLM基于逐渐丰富的SBP形式化领域知识生成Python玩家。另外，我们还让LLM生成能够与现有实现直接组合的策略场景。在受控模拟中，我们所评估的所有生成策略均完整运行，未观察到运行时错误、死锁或平局。生成的SBP策略还能与一个额外的手工编写场景成功组合运行，且未观察到执行失败。

    arXiv:2611.37342v1 Announce Type: cross  Abstract: Reactive systems must continuously respond to events and coordinate interacting behaviors, making code generation challenging: reliability depends not only on individual components but on how they compose at runtime. We investigate Scenario-Based Programming (SBP) in two complementary roles: as a structured medium for communicating domain knowledge to a Large Language Model (LLM), and as the target paradigm for generated extensions. We implement the Taki card game in SBP and ask an LLM to generate Python players using progressively richer SBP-cast domain knowledge. Separately, we ask the LLM to generate strategy scenarios that compose directly with the existing implementation. In controlled simulations, all generated strategies that we evaluated complete their runs without observed runtime errors, deadlocks, or draws. The generated SBP strategy also composes with an additional hand-authored scenario without observed execution failures.
    
[^42]: SWE-growth：面向软件工程智能体的教师引导自适应自博弈

    SWE-growth: Teacher-Guided Adaptive Self-Play for Software Engineering Agents

    [https://arxiv.org/abs/2611.23876](https://arxiv.org/abs/2611.23876)

    SWE-Growth 提出了一种教师引导的自适应自博弈框架，利用教师验证的结果识别学生的学习机会——将全失败任务用于 SFT 示范、具有正向师生差距的混合结果任务用于强化学习，并将任务资格判定与注入器更新相连接，实现学生训练与任务生成的闭环协同。

    

    自博弈通过生成仓库级修复任务，为训练软件工程智能体提供了一种可扩展的方式。然而，在二元修复奖励和有限的 rollout 预算下，全部失败的分组无法提供基于奖励的组间相对优势。当教师能够提供学生自身尝试中缺失的、经过验证的修复方案时，这类任务仍然可能提供学习机会。我们提出了 SWE-Growth，这是一个教师引导的自适应自博弈框架，利用经过验证的教师结果来识别当前学生的学习机会。所有学生均失败但教师能可靠成功的任务为监督微调（SFT）提供示范数据，而 SFT 之后的学生 rollout 则识别出具有正向教师-学生差距的混合结果任务用于强化学习。任务资格判定还指导注入器的更新，将学生训练与后续任务生成连接起来。从101个种子问题开始，SWE-Growth 提升（原文在此截断）……

    arXiv:2611.23876v1 Announce Type: new  Abstract: Self-play offers a scalable way to train software engineering agents by generating repository-level repair tasks. However, with binary repair rewards and finite rollout budgets, all-fail groups provide no reward-based group-relative advantage. Such tasks may still offer learning opportunities when a Teacher can provide verified repairs absent from the Student's own attempts. We introduce SWE-Growth, a teacher-guided adaptive self-play framework that uses verified Teacher outcomes to identify learning opportunities for the current Student. Tasks with all students failure but reliable Teacher success provide demonstrations for supervised fine-tuning (SFT), and post-SFT Student rollouts identify mixed-outcome tasks with a positive Teacher--Student gap for reinforcement learning. Task eligibility also guides Injector updates, connecting Student training with subsequent task generation. Starting from 101 seed issues, \textsc{SWE-Growth} impro
    
[^43]: Trace2Eval：基于真实世界轨迹的编码智能体情境化评估

    Trace2Eval: Contextualized Evaluation of Coding Agents from Real-World Traces

    [https://arxiv.org/abs/2611.06506](https://arxiv.org/abs/2611.06506)

    提出了Trace2Eval，一个可动态更新的流水线，通过多智能体重建系统从真实世界的交互轨迹中恢复用户查询、工作区状态和执行环境，从而对编码智能体在真实用户工作流程中的产出质量进行情境化、持续更新的评估。

    

    arXiv:2611.06506v1 公告类型：新论文 摘要：编码智能体在跨领域的真实工作流程中的应用日益广泛，这促使评估工作应立足于真实的用户任务。然而，现有基准主要依赖于带有参考补丁或隐藏测试的静态公开任务。因此，下一代编码智能体基准应超越对固定任务正确性的评估，转向在真实用户工作流程中对整体产出质量的持续更新评估。我们提出了Trace2Eval，一个可动态更新的流水线，用于从真实世界的交互轨迹中构建基准。Trace2Eval采用多智能体重建系统来分析筛选后的轨迹，恢复原始用户查询，将工作区文件还原至交互前的状态，并重建与轨迹等效的执行环境。随后，候选智能体执行重建的查询以生成初始产出。为了评估这些产出，该流水线迭代地细化人工……

    arXiv:2611.06506v1 Announce Type: new  Abstract: Coding agents are increasingly used in real-world workflows across diverse domains, motivating evaluation grounded in real user tasks. Existing benchmarks, however, largely rely on static public tasks with reference patches or hidden tests. Next-generation coding-agent benchmarks should therefore move beyond correctness on fixed tasks toward continually renewed evaluation of overall artifact quality in real user workflows.   We propose Trace2Eval, a dynamically updatable pipeline that constructs benchmarks from real-world interaction trajectories. Trace2Eval employs a multi-agent reconstruction system to analyze the filtered trajectory, recover the original user query, restore the workspace files to their pre-interaction state, and rebuild a trajectory-equivalent execution environment. A candidate agent then executes the reconstructed query to produce an initial artifact.   To evaluate these artifacts, the pipeline iteratively refines hu
    
[^44]: 审阅者所称的长方法只是一种长度：一项将耦合散度作为上帝单元信号的预注册测试，以及它最终实际证实的内容

    What reviewers call a Long Method is a length: A pre-registered test of coupling divergence as a god-unit signal, and what it settled instead

    [https://arxiv.org/abs/2611.01636](https://arxiv.org/abs/2611.01636)

    预注册测试表明，用耦合散度加权复杂度无法区分上帝单元与复杂算法；该研究真正证实的是，MLCQ审阅者所称的“长方法”仅仅是一个绝对行数长度（26行及以上的阈值在确认集上达到MCC 0.777）。

    

    一项配套研究发现，复杂度离群值规则能够显示复杂度集中在何处，但无法区分上帝单元与复杂算法。本文预先注册了一项测试，以验证区分两者的方法之一：用耦合散度（即单元传出的数据减去接收的数据）对单元复杂度加权，从而将叶子单元排除在外。耦合度量的获得方式是解析520个MLCQ仓库、500个全新Java仓库以及73个Qualitas Corpus系统中的每一次调用。该主张未能成立：主要结果——加权形式减去仅用复杂度后，针对MLCQ中人类标注Blob类的合并MCC——为-0.041 [-0.130, +0.054]，差异未获解决且统计功效不足，而已解决的读数反而与该主张相悖。数据所能确定的是方法层面的：MLCQ审阅者所称的长方法是一种绝对长度——在探索半部分选定的26行或以上的常数阈值，在确认半部分达到MCC 0.777，比最佳的每仓库……高出+0.080 [+0.016, +0.145]。

    arXiv:2611.01636v2 Announce Type: replace  Abstract: A companion study found that a complexity outlier rule shows where complexity concentrates but cannot tell a god unit from a complex algorithm. This paper pre-registered a test of one way to tell them apart: weight a unit's complexity by its coupling divergence, the data it hands on minus the data it receives, so that a leaf is set aside. Coupling was measured by resolving every call in 520 MLCQ repositories, 500 fresh Java repositories and 73 Qualitas Corpus systems. The claim fails: the primary, the pooled MCC of the weighted form minus complexity alone against MLCQ's human Blob, is -0.041 [-0.130, +0.054], no difference resolved and underpowered, and the resolved readings go against it. What the data settle is at method level. What MLCQ's reviewers call a Long Method is an absolute length: a constant of 26 lines or more, chosen on the explore half, reaches MCC 0.777 on the confirm half, +0.080 [+0.016, +0.145] over the best per-re
    
[^45]: 从词元到文件：AI 参与代码的多粒度检测与定位

    From Tokens to Files: Multi-Granularity Detection and Localization of AI-Involved Code

    [https://arxiv.org/abs/2610.27863](https://arxiv.org/abs/2610.27863)

    提出了一种基于冻结代码语言模型上双低秩适配器逐词元对数似然比的框架，可在词元证据基础上对 AI 参与代码进行行、块、文件多粒度的检测与定位。

    

    随着大语言模型在代码生成中的使用日益增多，亟需能够区分纯人工编写代码与“AI 参与代码”（即文件中任何部分，无论多么微小，由模型生成或经模型实质性修改）的方法。除了标记此类文件之外，我们还旨在定位可归因于 AI 的代码行或代码块。现有方法将文件压缩为单一分数，依赖于表面风格特征或全局代码表示，当文件中仅有少数代码块由 AI 参与时，这种方式会平均化掉相关证据。我们提出了一个在词元级别建模 AI 创作归属、并在行、块和文件三个粒度上进行预测的框架。一个冻结的代码语言模型配备了两个低秩适配器，分别在不同机器编写和人工编写的文件上训练；两者的逐词元对数似然比为 AI 创作归属提供了局部证据。轻量级的预测头利用周围的代码上下文，在行和块内部聚合这些证据……

    arXiv:2610.27863v1 Announce Type: cross  Abstract: The increasing use of large language models for code generation calls for methods that distinguish purely human-written code from AI-involved code: files in which any part, however small, was generated or substantially modified by a model. Beyond flagging such files, we aim to localize the lines or blocks attributable to AI. Existing approaches compress a file into a single score, from surface stylistic features or a global code representation, which averages away the evidence when only a few blocks are AI-involved. We propose a framework that models AI authorship at the token level and predicts at the line, block, and file levels. A frozen code language model is equipped with two low-rank adapters, trained separately on machine-written and human-written files; their per-token log-likelihood ratio provides local evidence of AI authorship. Lightweight heads aggregate this evidence within lines and blocks, using the surrounding code cont
    
[^46]: CRJudgeBench：AI能否检测出看似合理但无效的代码审查？

    CRJudgeBench: Can AI Detect Plausible but Invalid Code Reviews?

    [https://arxiv.org/abs/2609.37216](https://arxiv.org/abs/2609.37216)

    该论文提出了包含1199个实例的CRJudgeBench基准，用于评估AI能否识别看似合理但技术上错误的代码审查评论，并设计了基于仓库上下文、主动收集代码证据进行验证的智能体裁判Sentinel。

    

    大型语言模型能够生成看似合理的代码审查评论，但这些评论可能包含技术上不正确的断言，从而误导开发者。我们研究技术可信度判断问题：即确定一条审查评论的核心技术断言是否正确，并适用于其仓库上下文中被审查的代码。现有的代码审查基准主要评估评论生成、问题发现或整体评论质量，但并未直接评估智能体能否判断单条审查评论的技术可信度。为填补这一空白，我们提出了CRJudgeBench，这是一个包含1199个实例的基准数据集，由真实的拉取请求和经专家验证的扰动构造而成，同时涵盖可信评论与看似合理但实际不可信的评论。我们进一步提出了Sentinel，一种基于仓库上下文的智能体裁判，它在做出判断之前会主动收集代码证据来验证审查评论。从Qwen3开始

    arXiv:2609.37216v1 Announce Type: cross  Abstract: Large language models can generate plausible code-review comments, but such comments may contain technically incorrect claims that mislead developers. We study technical trustworthiness judgment: determining whether a review comment's core technical claims are correct and applicable to the reviewed code in its repository context. Existing code-review benchmarks primarily evaluate review generation, issue discovery, or general comment quality, but do not directly assess whether an agent can determine the technical trustworthy of an individual review comment. To fill this gap, we introduce CRJudgeBench, a benchmark of 1199 instances constructed from real pull requests and expert-verified perturbations, covering both trustworthy and plausible but untrustworthy comments. We further present Sentinel, a repository-grounded agentic judge that actively gathers code evidence to verify review comments before making judgments. Starting from Qwen3
    
[^47]: 基于智能体的多样化视角聚合测试断言生成

    Agent-Based Test Assertion Generation via Diverse Perspective Aggregation

    [https://arxiv.org/abs/2608.05822](https://arxiv.org/abs/2608.05822)

    AssertMate是一个基于智能体的测试断言生成框架，通过静态分析构建实际值，并结合代码生成、RAG和CoT等多种智能体从多视角预测期望值，从而显著提升LLM生成断言的准确性和可靠性。

    

    测试断言是单元测试的关键要素，作为验证预期行为和确保软件正确性的检查点。许多技术已被提出用于自动化断言生成，其中近期的进展主要由大语言模型（LLMs）驱动。尽管前景广阔，但现有方法（如ChatAssert）存在准确率不高、严重依赖过采样、以及由于单次提示（one-shot prompting）而容易受模型随机性影响等问题。为了解决这些局限性，我们提出了AssertMate，一种新颖的基于智能体的断言生成框架，通过三个关键组件提升LLM生成断言的质量和可靠性：（1）实际值构建，通过静态分析和类型感知启发式方法识别断言目标；（2）使用代码生成、检索增强生成（RAG）和思维链（CoT）推理智能体进行多视角期望值预测；（3）……

    arXiv:2608.05822v2 Announce Type: replace  Abstract: Test assertions are critical elements of unit tests, serving as checkpoints to validate expected behavior and ensure software correctness. Numerous techniques have been proposed to automate assertion generation, with recent progress notably driven by large language models (LLMs). Despite the promise, existing approaches such as ChatAssert suffer from modest accuracy, heavy reliance on oversampling, and vulnerability to model randomness due to one-shot prompting. To address these limitations, we propose AssertMate, a novel agent-based assertion generation framework that enhances the quality and reliability of LLM-generated assertions through three key components: (1) actual value construction that identifies assertion targets via static analysis and type-aware heuristics; (2) multi-perspective expected value prediction using code generation, retrieval-augmented generation (RAG), and chain-of-thought (CoT) reasoning agents; and (3) an 
    
[^48]: 针对大语言模型分布外对齐失败的监测器基准测试与改进

    Benchmarking and Improving Monitors for Out-Of-Distribution Alignment Failure in LLMs

    [https://arxiv.org/abs/2605.21602](https://arxiv.org/abs/2605.21602)

    该论文提出了MOOD基准来系统评估LLM监测器检测分布外对齐失败的能力，发现防护模型难以在分布外泛化，并提出将防护模型与OOD检测器（如马氏距离）结合以改进监测效果。

    

    许多大型语言模型（LLM）的安全与对齐失败源于分布外（OOD）情况：即模型开发者未曾预见的异常提示或响应模式。我们通过引入一个名为“分布外对齐失败”（Misalignment Out Of Distribution，MOOD）的基准，系统地研究了LLM监控流水线能否检测出这些OOD对齐失败。对于在海量安全数据集上训练的现成模型而言，很难找到真正属于分布外的失败案例。为了规避这一问题，我们在MOOD中纳入了一个受限的训练集（用于训练我们自己的监测器），以及七个包含多样化对齐失败、且位于训练分布之外的测试集。利用MOOD，我们发现防护模型（安全分类器）往往无法在分布外实现泛化。为解决这一问题，我们提出将防护模型与OOD检测器相结合。我们测试了四种类型的OOD检测器，发现防护模型与马氏距离相结合……（摘要在此处截断）

    arXiv:2605.21602v3 Announce Type: replace  Abstract: Many safety and alignment failures of large language models (LLMs) occur due to out-of-distribution (OOD) situations: unusual prompt or response patterns that are unforeseen by model developers. We systematically study whether LLM monitoring pipelines can detect these OOD alignment failures by introducing a benchmark called Misalignment Out Of Distribution (MOOD). It is difficult to find failures that are truly OOD for off-the-shelf models trained on vast safety datasets. We sidestep this by including a restricted training set in MOOD that we use to train our own monitors, as well as seven test sets with diverse alignment failures that are outside the training distribution. Using MOOD, we find that guard models (safety classifiers) often fail to generalize OOD. To fix this, we propose combining guard models with OOD detectors. We test four types of OOD detectors and find that a combination of a guard model with Mahalanobis distance a
    
[^49]: 通过测试生成探测基于大语言模型代码生成中的隐私泄露

    Probing Privacy Leaks in LLM-based Code Generation via Test Generation

    [https://arxiv.org/abs/2605.15248](https://arxiv.org/abs/2605.15248)

    该论文提出了一种模拟真实隐私相关代码生成场景的流水线，采用测试驱动的策略从生成的测试用例中提取LLM记忆的隐私信息，并通过自动构建的隐私特征库取代手动提示工程。

    

    大规模代码数据集的广泛可得性推动了面向代码相关任务的大语言模型（LLM）的快速发展。这些数据集可能包含敏感的个人身份信息（PII），当LLM记住并复现这些信息时，可能导致隐私泄露。然而，现有的隐私泄露检测方法依赖于临时构建的提示（手动或自动设计）。因此，这些方法无法充分近似PII在真实代码语料库中出现的实际场景，使得提取真实的隐私泄露变得困难。在本文中，我们提出了一个流水线，该流水线模拟实际的隐私相关代码生成场景，并采用测试驱动的策略从生成的测试用例中引出被模型记住的信息。我们进一步引入了一个自动构建的隐私特征库，通过提供真实的模板和示例来取代手动提示工程（摘要原文在此处截断）。

    arXiv:2605.15248v2 Announce Type: replace  Abstract: The widespread availability of large-scale code datasets has fueled the rapid development of large language models (LLMs) for code-related tasks. These datasets may include sensitive personally identifiable information (PII), which can lead to privacy leakage when LLMs memorize and reproduce it. However, existing privacy-leakage detection methods rely on ad-hoc prompt construction (manually or automatically designed). Therefore, they do not adequately approximate the real-world contexts in which PII appears in code corpora, making it difficult to extract realistic privacy leakage. In this paper, we propose a pipeline that simulates practical privacy-related code generation scenarios and adopts a test-driven strategy to elicit the memorized information from the generated test cases. We further introduce an automatically constructed privacy feature library that replaces manual prompt engineering by providing realistic templates and exa
    
[^50]: BenchCAD：面向程序化CAD的全面工业标准基准

    BenchCAD: A Comprehensive, Industry-Standard Benchmark for Programmatic CAD

    [https://arxiv.org/abs/2605.10865](https://arxiv.org/abs/2605.10865)

    提出了BenchCAD——一个包含17,900个执行验证的CadQuery程序、覆盖106个工业零件系列的统一工业CAD推理基准，通过视觉问答、代码问答、图像到代码生成等多种任务系统评估多模态大语言模型在真实工业CAD场景中的能力。

    

    工业计算机辅助设计（CAD）代码生成要求模型能够从视觉或文本输入生成可执行的参数化程序。这项任务不仅仅是识别零件的外部形状，还涉及理解其三维结构、推断工程参数，并选择能够反映零件实际设计与制造方式的CAD操作。尽管多模态大语言模型（MLLM）在这项任务上展现出巨大潜力，但很少有研究评估这些能力能否在真实的工业CAD场景中同时成立。我们提出了BenchCAD，一个用于工业CAD推理的统一基准。BenchCAD包含17,900个经过执行验证的CadQuery程序，涵盖106个工业零件系列，包括锥齿轮、压缩弹簧、麻花钻头以及其他可复用的工程设计。它通过视觉问答、代码问答、图像到代码生成以及指令引导（等任务）来评估模型。

    arXiv:2605.10865v3 Announce Type: replace  Abstract: Industrial Computer-Aided Design (CAD) code generation requires models to produce executable parametric programs from visual or textual inputs. Beyond recognizing the outer shape of a part, this task involves understanding its 3D structure, inferring engineering parameters, and choosing CAD operations that reflect how the part would be designed and manufactured. Despite the promise of Multimodal large language models (MLLMs) for this task, they are rarely evaluated on whether these capabilities jointly hold in realistic industrial CAD settings. We present BenchCAD, a unified benchmark for industrial CAD reasoning. BenchCAD contains 17,900 execution-verified CadQuery programs across 106 industrial part families, including bevel gears, compression springs, twist drills, and other reusable engineering designs. It evaluates models through visual question answering, code question answering, image-to-code generation, and instruction-guided
    
[^51]: 放弃任务前应允许多少次失败

    How Many Failures to Allow before Abandoning a Task

    [https://arxiv.org/abs/2604.23581](https://arxiv.org/abs/2604.23581)

    论文提出了一种简单的重复尝试规则：将放弃成本除以单次尝试成本所得结果的48%作为允许失败次数上限（小数部分按其数值对应概率取整），可保证无论成功概率如何，其平均成本至多比掌握成功概率的最优规则高出48%。

    

    一次任务的失败尝试可以重复进行，但每次尝试都需要成本，而且任务可能毫无希望。何时应该放弃？我们假设每次尝试成本相同，并以相同的、事先未知的概率独立地取得成功。一次失败的尝试只能表明它失败了，而成功会被识别并终止任务。人们可以在第一次尝试之前或在任何一次失败后放弃，放弃有一个已知的成本。我们将某一规则的预期平均成本与一个了解成功概率（但不知道结果）的最优规则的成本进行比较。将放弃的成本除以单次尝试的成本（不取整），并取结果的48%作为允许失败次数的上限。当上限带有小数部分时，以等于该小数部分的概率向上取整，否则向下取整，并在达到上限时放弃。无论成功概率如何，该规则的预期平均成本至多比最优知情规则高出48%。该保证针对的是预期平均成本。

    arXiv:2604.23581v2 Announce Type: replace-cross  Abstract: A failed attempt at a task can be repeated, but attempts cost money, and the task may be hopeless. When should one give up? We assume that attempts cost the same and succeed independently with the same chance, about which nothing is known in advance. A failed attempt shows only that it failed, and success is recognised and ends the task. One may give up before the first attempt or after any failure, at a known cost. We compare the average cost of a rule with that of the best rule for somebody who knows the chance but not the outcomes. Divide the cost of giving up by that of one attempt, without rounding, and take 48 percent of the result as the limit on failures. Round a fractional limit up with probability equal to its fractional part, otherwise down, and give up when the limit is reached. Whatever the chance, this rule costs on average at most 48 percent more than the best informed rule. This guarantee concerns average cost o
    
[^52]: SEVerA：自演化智能体的经验证合成

    SEVerA: Verified Synthesis of Self-Evolving Agents

    [https://arxiv.org/abs/2603.25111](https://arxiv.org/abs/2603.25111)

    提出了SEVerA框架，通过形式化守护生成模型（FGGM）将自演化智能体代码生成形式化为受约束的学习问题，从而为自演化LLM智能体提供安全性和正确性的形式化保证。

    

    近期的研究进展表明，自演化的大语言模型（LLM）智能体在程序修复和科学发现等任务上展现出了有效性。在这一范式中，规划器LLM会合成一个调用参数化模型（包括LLM）的智能体程序，然后针对每个任务对这些模型进行调优以提升性能。然而，现有的自演化智能体框架并未提供安全性或正确性的形式化保证。由于此类程序通常在未见过的输入上自主执行，这种保证的缺失引发了可靠性和安全性方面的担忧。我们将智能体代码生成问题形式化为一个受约束的学习问题，将硬性的形式化规范与捕捉任务效用的软目标相结合。我们提出了形式化守护生成模型（FGGM），它允许规划器LLM使用一阶逻辑为每次生成模型调用指定形式化的输出契约。每次FGGM调用都会将底层模型封装在一个带有经验证组件的拒绝采样器中……

    arXiv:2603.25111v3 Announce Type: replace  Abstract: Recent advances have shown the effectiveness of self-evolving LLM agents on tasks such as program repair and scientific discovery. In this paradigm, a planner LLM synthesizes an agent program that invokes parametric models, including LLMs, which are then tuned per task to improve performance. However, existing self-evolving agent frameworks provide no formal guarantees of safety or correctness. Because such programs are often executed autonomously on unseen inputs, this lack of guarantees raises reliability and security concerns. We formulate agentic code generation as a constrained learning problem, combining hard formal specifications with soft objectives capturing task utility. We introduce Formally Guarded Generative Models (FGGM), which allow the planner LLM to specify a formal output contract for each generative model call using first-order logic. Each FGGM call wraps the underlying model in a rejection sampler with a verified 
    
[^53]: CovAgent：利用智能体AI与动态插桩克服移动应用覆盖率的30%魔咒

    CovAgent: Overcoming the 30% Curse of Mobile Application Coverage with Agentic AI and Dynamic Instrumentation

    [https://arxiv.org/abs/2601.21253](https://arxiv.org/abs/2601.21253)

    CovAgent通过智能体AI分析应用反编译的Smali代码和组件转换图，推理未满足的激活条件并借助动态插桩，突破了现有Android GUI测试工具难以超过30%的Activity覆盖率瓶颈。

    

    自动化GUI测试对于确保Android应用的质量和可靠性至关重要。然而，现有UI测试技术的有效性往往有限，尤其是在覆盖率方面。近期的研究（包括最先进的技术）在真实应用中难以实现超过30%的Activity覆盖率。这种覆盖率受限可归因于多种因素的结合，例如无法生成复杂的用户输入、无法满足关于设备配置和外部资源的激活条件，以及难以通过GUI直接访问的代码路径。为了克服这些限制，我们提出了CovAgent，一种新颖的基于智能体AI的方法，用于增强Android应用的UI测试。我们的与模糊测试器无关的框架包含一个AI智能体，该智能体检查应用反编译的Smali代码和组件转换图，并对应用代码逻辑中阻止（原文摘要在此处被截断）

    arXiv:2601.21253v2 Announce Type: replace  Abstract: Automated GUI testing is crucial for ensuring the quality and reliability of Android apps. However, the efficacy of existing UI testing techniques is often limited, especially in terms of coverage. Recent studies, including the state-of-the-art, struggle to achieve more than 30% activity coverage in real-world apps. This limited coverage can be attributed to a combination of factors such as failing to generate complex user inputs, unsatisfied activation conditions regarding device configurations and external resources, and hard-to-reach code paths that are not easily accessible through the GUI. To overcome these limitations, we propose CovAgent, a novel agentic AI-powered approach to enhance Android app UI testing. Our fuzzer-agnostic framework comprises an AI agent that inspects the app's decompiled Smali code and component transition graph, and reasons about unsatisfied activation conditions within the app code logic that prevent a
    

