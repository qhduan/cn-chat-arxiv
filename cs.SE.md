# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Is the Source Code There, and Does It Run? Availability and Reproducibility in Robotics](https://arxiv.org/abs/2612.13548) | 该研究首次在全领域尺度上量化了机器人学的代码可用性问题，筛查了2015-2026年ICRA、IROS两大会议及三本IEEE期刊共44,478篇论文，发现仅7.8%的论文声明代码可用（会议比例从约1%升至约20%，期刊明显滞后），并为其中92%的论文成功定位了代码仓库链接。 |
| [^2] | [Type-Correct Is Not Enough: Lessons from Policy Monitors at WebAssembly Component Boundaries](https://arxiv.org/abs/2612.13498) | LiquidWasm 将精化契约编译成位于 WebAssembly 组件边界的监控组件，在不改变提供者接口签名的前提下强制执行接口所有者对可接受值的策略，每次调用仅增加约 50 纳秒开销，其正确性由 Lean 证明与逐契约证书保障。 |
| [^3] | [Execution-Verified Multiagent Pipelines for Natural Language Visualization Code Generation](https://arxiv.org/abs/2612.13330) | 该论文提出了一种以“代码必须成功运行并生成图表”为交付标准的多智能体自然语言可视化代码生成框架，通过意图推断、数据关联、图表规划及四关卡执行验证与类型化修复机制，在 VisEval 上实现了 135/150 的首次可执行程序交付率，大幅超越基线极简编码智能体的 14/150。 |
| [^4] | [SpecBench: Evaluating Coding Agents on Specification-Driven Repository Generation](https://arxiv.org/abs/2612.13254) | 提出SpecBench基准，通过五种编程语言的150个任务和16,597个测试用例，评估语言模型仅凭行为规范从空工作区从零生成完整软件仓库的能力。 |
| [^5] | [Agentic-Grep: Grep-Centric Context Management with Feedback-Trained Reranking for Software Issue Localization](https://arxiv.org/abs/2612.13150) | 提出了Agentic-Grep框架，通过轨迹感知的上下文管理和反馈训练的重排序机制，优化基于grep的智能体式代码检索，在无需索引维护的情况下提升软件问题定位的准确性并降低令牌消耗。 |
| [^6] | [What Makes an Agent Skill Effective?](https://arxiv.org/abs/2612.12725) | 该论文通过受控的留一法消融实验，首次系统性地验证了智能体技能文档（包含流程、示例、验证和恢复建议四个部分）能大幅提升编码智能体解决真实软件工程任务的成功率。 |
| [^7] | [Measuring the Mistakes: Evaluating Code Hallucinations in LLMs](https://arxiv.org/abs/2612.12651) | 该论文首次系统性地研究了代码生成、调试、重构和编辑四种编码任务以及Python、C++、Java三种编程语言中的代码幻觉现象，并提出了任务无关、语言无关的代码可靠性指数（CRI）来评估大语言模型的代码幻觉。 |
| [^8] | [From LLM Reasoning to Verified Behavior: Execution-Grounded Specification Induction for Compatibility Auditing](https://arxiv.org/abs/2612.12648) | SysAudit是一个LLM智能体框架，它通过基于实际执行来归纳规约并用探针验证每个候选差异，确保兼容性审计只报告真实可复现的行为分歧，从而避免LLM直接审计的误报。 |
| [^9] | [Rosetta: Reinforcement Learning for Binary Decompilation via Differential Execution](https://arxiv.org/abs/2612.12500) | Rosetta 是一个通过四阶段强化学习训练的 LLM 反编译优化模型家族，其利用沙箱内结合差分模糊测试与内存安全检查的四门验证器进行奖励评分，能将反编译伪代码重写为行为一致、可读且不掩盖安全漏洞的 C 代码。 |
| [^10] | [A Fix Is a Specification: Synthesizing Vulnerability Detection Rules with Provable Alert Bounds](https://arxiv.org/abs/2612.12464) | 提出VulFix2Rule，将安全修复补丁视为漏洞的规范并转化为静态分析规则的验收测试，利用单调规则语言精确合成“漏洞代码必触发、修复代码必静默”的检测规则，并给出规则在未见代码上警报频率的可证明上界。 |
| [^11] | [Beyond single positives: An empirical audit of solution-set adaptation for code retrieval](https://arxiv.org/abs/2612.12460) | 该论文提出 MPR-Hybrid 方法（多正例池化对比损失与语言特定 LoRA 适配器），并实证检验利用竞赛编程题目的多正例解集合监督训练代码检索模型的效果，发现其相比单一正例基线的收益在不同骨干与评测协议下并不一致，未获得可靠改进。 |
| [^12] | [A Typestate-Guided Agent with Multi-Dimensional Kernel Knowledge for Cost-Effective Bug Detection](https://arxiv.org/abs/2612.12419) | KernelSleuth通过融合多维内核知识的类型状态分析与智能体验证，实现了高性价比、低误报的Linux内核缺陷检测。 |
| [^13] | [GeoCodeBench: A Real-World Benchmark for Geospatial Code Generation](https://arxiv.org/abs/2612.12374) | 提出了首个基于真实开源项目构建的地理空间代码生成基准GeoCodeBench（含178个端到端任务），对11个先进大模型和两个智能体框架的评估显示，即便最优配置的正确通过率也低于58%，揭示了LLM在真实地理空间任务上的能力短板。 |
| [^14] | [Coding Agents (Don't) Adhere to Process Requirements](https://arxiv.org/abs/2612.12229) | 该研究从 51 个指令来源中提取 771 条流程要求并进行语义变异，在 SWE-bench Pro 任务上评估四个编码智能体模型，揭示了智能体在遵循流程要求方面存在显著差距。 |
| [^15] | [LabEvolve: Evidence-Driven Program Evolution for Quantum Circuit Compilation](https://arxiv.org/abs/2612.12168) | LabEvolve 提出了一种证据驱动的程序演化框架，通过模拟研究实验室的三个角色（LLM 主任、LLM 研究员与基于规则的控制器），依据诊断测量和统计检验来指导程序修改与保留，从而更有效地演化出能求解量子电路编译等问题的程序。 |
| [^16] | [Let Code Measure, Let the LLM Explain: Answering Kernel Trace Questions with TraceAssist](https://arxiv.org/abs/2612.12143) | TraceAssist 让代码从完整内核跟踪中计算量化结果，LLM 仅在代码校验下负责解释和打开证据视图，从而在 Trace Compass 中可靠回答内核跟踪诊断问题，避免模型因跟踪数据过大而产生的误报。 |
| [^17] | [LLM Evaluation Discrepancies and How to Prevent Them](https://arxiv.org/abs/2612.11906) | 该论文整合并审计了来自12个公开来源的46,559条LLM评估记录，发现评分模式、评估工具等关键评测过程信息严重缺失，导致跨来源的分数差异（最高超过30个百分点）无法解释，并提出了防止此类评估差异的方法。 |
| [^18] | [Trustworthiness of Coding Agents: A Software Development Lifecycle-Oriented Survey](https://arxiv.org/abs/2612.11858) | 该综述以软件开发生命周期为视角，系统梳理了344项研究，全面分析了LLM编码代理在需求、设计、实现、验证与迭代五个阶段中的安全性、隐私、真实性、公平性和鲁棒性等可信性问题及相应工程机制。 |
| [^19] | [Where the Tokens Go: Decision Models and Harness Optimizations in a Production Coding Agent](https://arxiv.org/abs/2612.11850) | 该论文通过测量生产级终端编码智能体puq code在504个基准会话中的token消耗，揭示了执行框架的固定优化规则与小型决策模型如何共同决定成本，并识别出四类悄然重复计费已付费上下文的框架缺陷及其在使用报告中的两个检测指标。 |
| [^20] | [Text2Flowsheet: Generating DWSIM-Ready Flowsheets from Natural Language Descriptions](https://arxiv.org/abs/2612.11849) | 该论文提出了Text2Flowsheet交互式系统，通过逐步LLM驱动工作流与验证机制，将自然语言工艺描述自动转换为可直接导入DWSIM仿真环境的结构化工艺流程图。 |
| [^21] | [Coding2Anything](https://arxiv.org/abs/2612.11844) | 本文提出"Coding2Anything"这一统一生产范式，将代码视为生成与控制的接口，并系统综述了七个领域中的代表性系统、方法与基准，分析生成代码的控制对象、执行方式与结果评估机制。 |
| [^22] | [Architectural Verifiability in Agent-to-Agent Systems: Design and Evaluation of FORMA](https://arxiv.org/abs/2612.11837) | 本文提出了FORMA——一种区分约束可检查性、评估和协作构建的多智能体架构验证评估方法，并通过包含100个架构上下文、582个声明世界和2,250个实时智能体间会话的FORMA-Bench基准验证了其有效性。 |
| [^23] | [Distillation, Organizational Weakness, and the Lag of Chinese AI Developers: ByteDance as a Case Study](https://arxiv.org/abs/2612.11833) | 该研究以禁止蒸馏的字节跳动为对照基准，通过校正其模型在Epoch能力指数上的估算得分，分析了蒸馏行为对中国AI开发者与顶尖美国模型之间能力差距的影响。 |
| [^24] | [Orthogonal Scaling in Agentic AI: Why a 0.8B Small Language Model in the YPipe Full-Stack Neuro-Symbolic AI Platform Outperforms 70B-671B LLMs on Safety Guardrails](https://arxiv.org/abs/2612.11826) | 该论文通过BFCL V4基准测试证明参数规模扩展与安全护栏能力是正交的——Llama-3参数扩大70倍后函数调用准确率提升但安全性反而退化——而YPipe神经符号平台中的0.8B小模型凭借架构设计在安全护栏上超越了70B至671B的大语言模型。 |
| [^25] | [Governance Without Authorship: Answering for Agent-Built Systems](https://arxiv.org/abs/2612.11807) | 本研究通过对一位毫无 Swift/iOS 经验、完全依赖编码智能体构建 iOS 应用的开发者的独立复制研究，证明即使开发者并非代码的真正作者，仍可通过将失败不断转化为控制措施来治理并对智能体构建的系统负责。 |
| [^26] | [Not Every Workflow Helps: Discover, Verify, and Assemble Workflows for Agentic RAG](https://arxiv.org/abs/2612.11788) | 该论文揭示了RAG工作流程复用中的三种失效现象，并提出REMEDY-RAG框架，通过发现、验证和组装三个阶段确保所复用的工作流程在特定证据条件下确实有效，从而避免无效复用。 |
| [^27] | [Decomposing Where IC3 Gets Stuck with LLM Agents for Hardware Model Checking](https://arxiv.org/abs/2612.11771) | CLAD让IC3定位其卡住的证明缺口，再由LLM智能体从RTL代码推断设计语义并将缺口分解为辅助性质以引导IC3重新推进搜索，从而形式化证明了最先进模型检验器在5小时内无法证明的两个RISC-V处理器全部66个性质。 |
| [^28] | [Testing What Agents Do: An Open Checklist of 110 Test Designs and an Offline, Deterministic Runner for Tool-Using LLM Agents](https://arxiv.org/abs/2612.11767) | 该论文提出了一个包含110项测试设计的开放清单及配套的离线确定性运行器agentest，用于测试工具使用型LLM智能体的实际行为而非仅仅是其回复，涵盖七大类别和四大支柱，其中47项被标记为最高优先级。 |
| [^29] | [NL2FullStack: Evaluating Data Modeling and Full-Stack Application Generation from Natural Language](https://arxiv.org/abs/2612.11756) | NL2FullStack 是一个用于评测自然语言驱动的数据建模与全栈应用生成能力的确定性基准，通过数据库完整性、后端业务逻辑和接口连接三级评估，揭示了当前最优模型的通过率仅为 67.6%，表明业务逻辑与数据完整性仍是编程智能体的短板。 |
| [^30] | [ReviewBench-M: Evaluating Repository-Level Maintainability Agents from Real Code Reviews](https://arxiv.org/abs/2612.07307) | 该论文提出了ReviewBench-M，首个基于真实GitHub代码评审构建的可维护性评估基准，通过让智能体在离线环境中完成解耦模块、简化逻辑等评审任务，并用多LLM评判与静态分析相结合的方式弥补现有基准只关注测试通过率而忽视代码可维护性的缺陷。 |
| [^31] | [Not Affected, Says Who? An Empirical Study of the Transparency and Verifiability of Vulnerability Exploitability eXchange (VEX) Claims](https://arxiv.org/abs/2612.06042) | 该论文通过对Red Hat、SUSE和Ubuntu超过1.08亿条VEX“不受影响”声明的实证分析，发现这些声明普遍缺乏具体理由、在不同供应商之间不一致且难以验证。 |
| [^32] | [MEDSWE-BENCH: A Benchmark for Biomedical Software Engineering Agents](https://arxiv.org/abs/2612.01540) | 该论文提出了MEDSWE-BENCH基准——包含覆盖33个开源仓库、8个转化领域和8种语言的81个生物医学软件工程任务，并配套多智能体框架FORGE用于任务构建与严格评估，结果显示最强前沿模型的解决率也仅约49.4%，揭示了现有AI系统在应对可悄然扭曲科学结论的生物医学软件缺陷方面的严重不足。 |
| [^33] | [Codit-Bench - Can Large Language Models Find Bugs in Code Auditing?](https://arxiv.org/abs/2612.01110) | 本文提出 Codit-Bench 基准，将真实 GitHub issue 与 pull request 自动转化为漏洞发现任务，对 11 个大语言模型的评估表明其发现未知漏洞的通过率仅 12%–48%，比漏洞修复能力低 48–50 个百分点，揭示了 LLM 在代码审计中“找漏洞”能力的严重不足。 |
| [^34] | [VeriLoop: Deterministic Evidence Gates and Path-Isolated Cross-Model Auditing for Autonomous Research](https://arxiv.org/abs/2611.38363) | VeriLoop提出一种双层治理框架，用零成本的确定性机械门控在付费LLM审计前拦截71.4%的缺陷自主研究工作区，并结合只读跨模型审计与冻结SHA-256基准实现非循环评估。 |
| [^35] | [Blind to What They Can Fix: A Detection Gap in Self-Improving Agents](https://arxiv.org/abs/2611.29807) | 研究发现自我改进智能体能写出高分程序，但其自建的运行时检查在环境变化后对一半以上的失败视而不见，而这些失败其实可通过正常运行记录检测并由智能体自身修复。 |
| [^36] | [Mind the Gap: A Deployed Multi-Agent System for Documentation Maintenance](https://arxiv.org/abs/2611.23142) | 该论文提出并实际部署了一个以"TriAgent"分诊智能体为核心的多智能体系统，通过持续挖掘客服工单和代码-文档不一致等显性与隐性信号，自动检测并修复客户文档与技术实现之间的漂移。 |
| [^37] | [Keeping Fuzzers on Duty: Repairing Fuzzing Build Breakages in Continuous Open-Source Fuzzing](https://arxiv.org/abs/2611.06358) | 提出 FuzzMedic，一个通过跨项目与基础设施构件的证据引导诊断、并在修复状态图上探索修复方案，从而自动修复 OSS-Fuzz 等持续开源模糊测试平台构建故障的自动化智能体。 |
| [^38] | [LoopHIL: Looping Hardware into LLM-assisted Agents for Wireless Embedded Systems](https://arxiv.org/abs/2610.24231) | LoopHIL是一个让LLM智能体通过硬件在环方式（控制多设备无线电实验台并用频谱分析仪、逻辑分析仪和功率计监测）来建立和验证无线嵌入式系统链路的测试框架，使智能体首次能够在代码强制安全限制下自主完成无线任务的调试与验证。 |
| [^39] | [Actionable Meta-Requirements for AI Robustness Auditing](https://arxiv.org/abs/2610.14356) | 本文提出了AI鲁棒性审计的可操作元需求，即规定一类审计框架应支持什么的高阶需求，通过系统性文献综述推导并与领域从业者验证完善，填补了此类框架需求尚未整合的空白。 |
| [^40] | [Specification Before Generation: A Pre-Registered, Five-Model Paired Evaluation of a Specification Frame for LLM-Generated Code in Money, Time, Idempotency, and Access Tasks](https://arxiv.org/abs/2609.23270) | 该论文通过预注册的五模型配对实验证明，在提示词前附加一份267词的固定规范框架，能显著改善LLM生成的后端代码在货币算术、时间处理、重试幂等性和访问控制等最关键缺陷类别上的质量。 |
| [^41] | [A Memorization Floor for LLM Refinement of Decompiled Code](https://arxiv.org/abs/2609.17236) | 本文提出“记忆下限”同项内对照方法，证明大语言模型优化反编译代码时的命名恢复效果主要来自模型先验知识而非输入信息本身。 |
| [^42] | [AgenticRepair: Multi-Faceted Program Context Engineering for Agentic Vulnerability Repair](https://arxiv.org/abs/2607.29422) | AgenticRepair通过代码结构、运行时执行和提交历史三种程序上下文工程，利用多个专门LLM子智能体协作指导漏洞修复，在SEC-Bench上取得88.7%的严格oracle通过率，远超基线的48.7%。 |
| [^43] | [ECLoop: An Evidence-Conditioned Execution Layer for Coding Agents](https://arxiv.org/abs/2607.28815) | ECLoop通过在每次代码编辑或补丁提交前验证代理是否收集了足够证据，来阻止“过早提交”这一失败模式，在SWE-bench Verified上将Pass@1提升4.8-11.8个百分点，且无需模型重训练或修改代理框架。 |
| [^44] | [Failure is a Process: The Anatomy of CLI Coding Agent Trajectories](https://arxiv.org/abs/2607.09510) | 该论文首次将 CLI 编程智能体的失败视为一个动态过程而非单点事件，通过大规模分析 3,843 条执行轨迹，系统追踪了错误从产生、发展到最后被放弃纠正的完整演变过程。 |
| [^45] | [BenchEvolver: Frontier Task Synthesis via Solution-Centric Evolution](https://arxiv.org/abs/2606.01286) | 提出了以解法为中心的演化框架 BenchEvolver，通过演化参考解法自动将现有编程题目转化为更难、可验证的新基准任务，从而解决前沿大模型导致的基准饱和问题。 |
| [^46] | [GitHub Copilot and Developer Efficiency: An Observational Dose-Response Analysis](https://arxiv.org/abs/2606.00438) | 该研究基于微软 Cloud+AI 部门 16,223 名工程师 43 周的数据，通过工程师固定效应和双向固定效应泊松伪极大似然模型剥离个体差异与高强度工作周的混杂，将效应定义为同等编码时长下的 PR 完成效率，发现 GitHub Copilot 可使工程师多完成 40.5% 的拉取请求。 |
| [^47] | [CAFD: Concept-Aware DNN Fault Detection using VLMs](https://arxiv.org/abs/2605.24008) | CAFD 提出了一种基于学习的 DNN 故障检测方法，通过整合模型输出信号、距离特征以及利用视觉语言模型提取的新颖“概念失败率”（CFR）语义特征，在保持计算效率的同时实现了更优的故障检测性能。 |
| [^48] | [VertAX: a differentiable vertex model for learning epithelial tissue mechanics](https://arxiv.org/abs/2604.06896) | 提出了基于JAX的可微分顶点模型框架VertAX，将上皮组织力学的正向模拟、参数推断和逆向设计统一于双层优化中，并系统比较了三种通过力学平衡求导的策略。 |
| [^49] | [A Unified, Cross-Platform Framework for Automatic GUI and Plugin Generation in Structural Bioinformatics and Beyond](https://arxiv.org/abs/2602.16047) | 该论文提出了一套基于MVP模式的三阶段自动化工作流程，能够为命令行程序自动生成跨平台的图形用户界面与插件，在手动完成插件设计后即可实现后续步骤全自动化，显著降低复杂交互式应用的开发工作量。 |
| [^50] | [Self-Healing Software Systems: Lessons from Nature, Powered by AI](https://arxiv.org/abs/2504.20093) | 该论文提出了一种受生物自愈机制启发的AI驱动自愈软件框架，将可观测性工具作为感官输入、AI模型作为认知核心、自愈代理执行针对性的代码与测试修复，以减少停机时间、加速调试并增强软件弹性。 |

# 详细

[^1]: 源代码是否存在，能否运行？机器人学领域的代码可用性与可复现性研究

    Is the Source Code There, and Does It Run? Availability and Reproducibility in Robotics

    [https://arxiv.org/abs/2612.13548](https://arxiv.org/abs/2612.13548)

    该研究首次在全领域尺度上量化了机器人学的代码可用性问题，筛查了2015-2026年ICRA、IROS两大会议及三本IEEE期刊共44,478篇论文，发现仅7.8%的论文声明代码可用（会议比例从约1%升至约20%，期刊明显滞后），并为其中92%的论文成功定位了代码仓库链接。

    

    机器人学论文越来越多地声称其源代码是可用的，但究竟有多少论文真正提供了代码链接、这些代码需要什么条件才能运行、以及它们如今是否仍能运行，这些问题尚未在整个领域的尺度上得到测量。我们筛查了 IEEE Xplore 数据库中 2015 年至 2026 年间发表在两大旗舰机器人会议 ICRA 和 IROS，以及三本 IEEE 期刊 RA-L、T-RO 和《机器人与自动化杂志》上的全部 44,478 篇论文。通过一个关键词流水线并对每个边界案例进行人工审核，我们发现了 3,471 篇论文（7.8%）在摘要中声明代码已经或将可用。这一比例从 2015 年的约 1% 增长到 2025 年 ICRA 和 IROS 论文的约 20%，而期刊的占比仍远低于会议。通过在摘要、项目网站、论文 PDF 及其 arXiv 版本中查找每个代码仓库，并在 GitHub 上进行搜索，我们为声称代码现已可用的 2,993 篇论文中的 92% 找到了链接，其中 84% 的链接来自作者本人。

    arXiv:2612.13548v1 Announce Type: cross  Abstract: Robotics papers increasingly say that their source code is available, but how many actually point to it, what that code needs in order to run, and whether it still runs, have not been measured at the scale of a whole field. We screened the IEEE Xplore records of all 44,478 papers published in the two flagship robotics conferences, ICRA and IROS, and three IEEE journals, RA-L, T-RO and the Robotics & Automation Magazine, from 2015 to 2026. A keyword pipeline with hand review of every borderline case found 3,471 papers (7.8%) whose abstract says code is, or will be, available. The share grew from about 1% in 2015 to about 20% of ICRA and IROS papers in 2025, while the journals stayed far lower. Looking for each repository in the abstract, on the project website, in the paper's PDF or its arXiv version, and by searching GitHub, we found a link for 92% of the 2,993 papers that say their code is available now, 84% from the authors themselve
    
[^2]: 类型正确并不足够：来自 WebAssembly 组件边界策略监控器的经验教训

    Type-Correct Is Not Enough: Lessons from Policy Monitors at WebAssembly Component Boundaries

    [https://arxiv.org/abs/2612.13498](https://arxiv.org/abs/2612.13498)

    LiquidWasm 将精化契约编译成位于 WebAssembly 组件边界的监控组件，在不改变提供者接口签名的前提下强制执行接口所有者对可接受值的策略，每次调用仅增加约 50 纳秒开销，其正确性由 Lean 证明与逐契约证书保障。

    

    Wasm 接口类型（WIT）语言使独立编译的组件能够就交换值的形状达成一致。接口所有者如何在保持提供者签名的同时，强制执行关于哪些值可接受的规则？我们构建了 LiquidWasm，它将精化契约编译为导入并导出提供者接口的 WebAssembly 组件。每个监控器检查参数、最多调用提供者一次、保留提供者的错误、检查成功结果，并通过声明的无负载错误情形报告违规。Lean 证明涵盖了谓词 lowering 与抽象监控器。逐契约的证书和结构化验证器检查生成的计划与 Rust 源代码。在所有者设计的接口上，监控器可保护 Rust 和 JavaScript 提供者、按顺序组合，并允许在不重新构建提供者的情况下更改策略。在 Wasmtime 41 上，每个监控器为 3 字节调用增加约 50 纳秒的开销，增加的成本以约 0……

    arXiv:2612.13498v1 Announce Type: cross  Abstract: The Wasm Interface Type (WIT) language lets separately compiled components agree on the shape of exchanged values. How can an interface owner enforce rules about which values are acceptable while preserving the provider's signature? We built LiquidWasm, which compiles refinement contracts into WebAssembly components that import and export the provider's interface. Each monitor checks arguments, calls the provider at most once, preserves provider errors, checks successful results, and reports violations through declared payload-free error cases. Lean proofs cover predicate lowering and an abstract monitor. Per-contract certificates and a structural validator check the generated plan and Rust source. On owner-designed interfaces, monitors guard Rust and JavaScript providers, compose sequentially, and permit policy changes without rebuilding providers. On Wasmtime 41 each adds about 50 ns to a 3-byte call. The added cost grows by about 0.
    
[^3]: 面向自然语言可视化代码生成的执行验证多智能体流水线

    Execution-Verified Multiagent Pipelines for Natural Language Visualization Code Generation

    [https://arxiv.org/abs/2612.13330](https://arxiv.org/abs/2612.13330)

    该论文提出了一种以“代码必须成功运行并生成图表”为交付标准的多智能体自然语言可视化代码生成框架，通过意图推断、数据关联、图表规划及四关卡执行验证与类型化修复机制，在 VisEval 上实现了 135/150 的首次可执行程序交付率，大幅超越基线极简编码智能体的 14/150。

    

    自然语言可视化（NL2Vis）系统日益通过生成图表代码来响应请求，然而生成的代码并不总能运行，而且能运行的代码仍可能绘制出错误的图表。我们提出了一个将执行视为交付契约的多智能体 NL2Vis 框架：只有当代码成功运行并生成图表后，我们才会交付该代码。该框架对每个请求进行路由，推断其意图，将其与数据关联起来，规划并设计图表样式，并通过一个编排器与多个工作智能体生成代码。每个工作智能体的代码都要通过一个带有类型化修复机制的四关卡测试框架，并被包裹在一个以最小验证脚手架收尾的可靠性循环中。为评估该框架，我们在相同的模型、输入、沙箱、图像阻断和交付检查条件下，将其与一个原始的极简编码智能体进行比较，并对执行次数、调用次数、时间和输出长度设置了固定且有记录的限制。在 VisEval 数据集上，该框架在 150 个条目中的 135 个上交付了首个可执行程序，而基线方法仅为 150 个中的 14 个（摘要在此处截断）。

    arXiv:2612.13330v1 Announce Type: cross  Abstract: Natural language visualization (NL2Vis) systems increasingly answer a request by generating chart code, yet generated code does not always run, and code that runs can still draw the wrong chart. We present a multiagent NL2Vis framework that treats execution as a delivery contract: we return code only after it runs and produces a chart. The framework routes each request, infers its intent, grounds it in the data, plans and styles the chart, and generates code with an orchestrator and workers. Each worker's code passes a four-gate harness with typed repair, wrapped in a reliability loop that ends in a minimal verified scaffold. To evaluate the framework, we compare it with a stock minimal coding agent on the same model, inputs, sandbox, image blocking, and delivery check, with fixed, logged limits on executions, calls, time, and output length. On VisEval, the framework delivers its first executed program on 135/150 items against 14/150 f
    
[^4]: SpecBench：评估编码代理在规范驱动仓库生成上的能力

    SpecBench: Evaluating Coding Agents on Specification-Driven Repository Generation

    [https://arxiv.org/abs/2612.13254](https://arxiv.org/abs/2612.13254)

    提出SpecBench基准，通过五种编程语言的150个任务和16,597个测试用例，评估语言模型仅凭行为规范从空工作区从零生成完整软件仓库的能力。

    

    编码代理越来越多地被期望从零开始构建软件，即根据程序的自然语言描述进行工作，并自行做出每一个设计决策。在这一场景下，基准测试应当将设计工作完全留给代理，并使用单元测试来检查代码的正确性。现有的仓库级代码生成基准测试要么在输入文档中包含模块布局或函数签名与类型信息，要么通过参照参考解来检查提交代码的正确性。我们提出了SpecBench，用于评估语言模型仅凭行为规范和空工作区为软件仓库生成代码的能力，涵盖五种编程语言的150个任务。测试套件共包含16,597个测试用例，仅通过声明的公共接口验证提交代码的正确性，既逐项检查各需求，也跨组件进行检查。

    arXiv:2612.13254v1 Announce Type: new  Abstract: Coding agents are increasingly expected to build software from scratch, working from a natural language description of the program and making every design decision themselves. A benchmark in this setting should leave the design to the agent and use unit tests to check the correctness of the code. Existing benchmarks for code generation at the repository level include the module layout or the function signature and types in the input document, or check the correctness of a submission against a reference solution. We introduce SpecBench to evaluate the ability of language models to generate code for a software repository across 150 tasks in five programming languages from a behavioral specification and an empty workspace. The test suite contains a total of 16,597 test cases to verify the correctness of a submission through the declared public interface alone, checking requirements individually and across components. Grouping the test cases
    
[^5]: Agentic-Grep：面向软件问题定位的以Grep为中心的上下文管理与反馈训练重排序

    Agentic-Grep: Grep-Centric Context Management with Feedback-Trained Reranking for Software Issue Localization

    [https://arxiv.org/abs/2612.13150](https://arxiv.org/abs/2612.13150)

    提出了Agentic-Grep框架，通过轨迹感知的上下文管理和反馈训练的重排序机制，优化基于grep的智能体式代码检索，在无需索引维护的情况下提升软件问题定位的准确性并降低令牌消耗。

    

    软件问题定位对于缺陷修复至关重要，编码智能体正越来越多地能够通过迭代式的仓库搜索和代码检查来完成这项任务。传统的代码检索增强生成（RAG）必须为每个仓库构建索引，并随代码变化而更新索引，这会带来巨大的开销。与之不同，智能体式代码检索通常直接在当前工作树上运行 grep，因此搜索结果能够反映代码的修改，而无需维护索引。然而，grep 返回的是未排序的结果，可能引入大量无关上下文并增加令牌消耗。我们提出 Agentic-Grep，这是一个以 grep 为中心的检索框架，具备轨迹感知的上下文管理和基于反馈训练的重排序。它使用 grep 生成候选结果，然后利用当前的轨迹上下文对匹配结果进行优先级排序，可选地扩展证据，并考虑前几轮中已经展示过的代码。为了优先排列对智能体有帮助的结果……（摘要在此处截断）

    arXiv:2612.13150v1 Announce Type: cross  Abstract: Software issue localization is essential to bug repair, and coding agents are increasingly capable of performing it through iterative repository search and code inspection. Traditional code retrieval-augmented generation (RAG) must build an index for each repository and update it as code changes, which incurs substantial overhead. Instead, agentic code retrieval commonly runs grep directly on the current working tree, so searches reflect edits without index maintenance. However, grep returns unranked results that can introduce substantial irrelevant context and increase token consumption. We propose Agentic-Grep, a grep-centric retrieval framework with trajectory-aware context management and feedback-trained reranking. It generates candidates with grep, then uses the current trajectory context to prioritize matches, optionally expand evidence, and account for code already shown in earlier turns. To prioritize results that help the agen
    
[^6]: 是什么让智能体技能变得有效？

    What Makes an Agent Skill Effective?

    [https://arxiv.org/abs/2612.12725](https://arxiv.org/abs/2612.12725)

    该论文通过受控的留一法消融实验，首次系统性地验证了智能体技能文档（包含流程、示例、验证和恢复建议四个部分）能大幅提升编码智能体解决真实软件工程任务的成功率。

    

    智能体技能是编码智能体在开始工作前阅读的简短自然语言文档，如今这些技能文档被大量公开发布，但它们的编写多凭直觉，几乎没有证据表明其哪些部分能真正提升性能。我们提出了一种受控的留一法消融实验来分析技能的各个组成部分。针对每个任务，编写一个包含四个部分（流程、示例、验证和恢复建议）的技能，并从中机械地生成六种实验条件：完整技能、四个各自恰好省略其中一个部分的变体，以及无技能基线。我们在 Claude Code 中使用 Claude Haiku 4.5 和 Claude Sonnet 5，在来自 SWE-bench Lite 的 12 个真实 GitHub 问题以及 12 个植入 QuixBugs 缺陷的专门构建代码仓库上进行评估，每个配置进行六次试验（共 1,728 次完整记录的运行）。在 SWE-bench Lite 上，技能将 Haiku 4.5 的解决率从 30.6% 提升至 88.9%，将 Sonnet 5 的解决率从 80.6% 提升至 100%，主要通过……（摘要原文在此处截断）

    arXiv:2612.12725v1 Announce Type: new  Abstract: Agent skills, short natural-language documents that a coding agent reads before it begins work, are now distributed publicly in large numbers, yet they are written by intuition, and there is little evidence on which of their parts improve performance. We present a controlled leave-one-out ablation of skill components. For each task, one skill with four sections (procedure, examples, validation and recovery advice) is written, and six conditions are derived from it mechanically: the full skill, four variants that each omit exactly one section, and a no-skill baseline. We evaluate Claude Haiku 4.5 and Claude Sonnet 5 within Claude Code on 12 real GitHub issues from SWE-bench Lite and 12 purpose-built repositories seeded with QuixBugs defects, with six trials per configuration (1,728 fully logged runs). On SWE-bench Lite, a skill raises the resolved rate from 30.6% to 88.9% for Haiku 4.5 and from 80.6% to 100% for Sonnet 5, principally by d
    
[^7]: 测量错误：评估大语言模型中的代码幻觉

    Measuring the Mistakes: Evaluating Code Hallucinations in LLMs

    [https://arxiv.org/abs/2612.12651](https://arxiv.org/abs/2612.12651)

    该论文首次系统性地研究了代码生成、调试、重构和编辑四种编码任务以及Python、C++、Java三种编程语言中的代码幻觉现象，并提出了任务无关、语言无关的代码可靠性指数（CRI）来评估大语言模型的代码幻觉。

    

    大语言模型在从自然语言生成代码方面展现出强大的能力，通过GitHub Copilot、Cursor和Codex等工具在现代软件开发中得到了广泛应用。然而，这些模型容易生成看似功能正常但偏离用户预期需求的代码，这种现象被称为代码幻觉。以往关于代码幻觉的研究主要集中于代码生成任务，其他编码任务尚未得到充分探索。在本工作中，我们对四种编码任务中的代码幻觉进行了系统性研究，包括代码生成、调试、重构和编辑。此外，为了分析模型在不同编程语言上的行为，我们研究了现实世界系统中广泛使用的三种语言中的幻觉现象：Python、C++和Java。最后，我们提出了代码可靠性指数，这是一个任务无关且语言无关的度量指标，用于评估代码幻觉。

    arXiv:2612.12651v1 Announce Type: cross  Abstract: Large Language Models (LLMs) have shown strong capabilities in generating code from natural language, leading to their widespread adoption in modern software development through tools such as GitHub Copilot, Cursor, and Codex. However, these models are prone to generating code that often appears functional but deviates from the user's intended requirement, a phenomenon known as code hallucination. Previous works on code hallucination have primarily examined code generation tasks, leaving other coding tasks underexplored. In this work, we conduct a systematic study of code hallucinations across four coding tasks, including code generation, debugging, refactoring, and editing. Furthermore, to analyze model behavior across programming languages, we study hallucinations in three widely adopted languages used in real-world systems: Python, C++, and Java. Finally, we introduce the Code Reliability Index (CRI), a task-agnostic and language-ag
    
[^8]: 从大语言模型推理到已验证行为：面向兼容性审计的基于执行的规约归纳

    From LLM Reasoning to Verified Behavior: Execution-Grounded Specification Induction for Compatibility Auditing

    [https://arxiv.org/abs/2612.12648](https://arxiv.org/abs/2612.12648)

    SysAudit是一个LLM智能体框架，它通过基于实际执行来归纳规约并用探针验证每个候选差异，确保兼容性审计只报告真实可复现的行为分歧，从而避免LLM直接审计的误报。

    

    大语言模型（LLM）可以从文档和源代码推理软件行为，但当需求是隐式的时候，其结论难以验证。在兼容性审计中，测试套件将行为预期编码在单个测试中，而直接的LLM审计可能会报告系统实际并未表现出的差异。我们提出了SysAudit，一个用于基于执行的规约归纳与兼容性审计的LLM智能体框架。SysAudit独立地为每个实现推断出规约，将每个论断表达为一个条件与一个预期的可观察结果。它生成探针来在对应系统上测试并细化这些论断，然后在共享模式下对齐已被支持的论断以识别候选差异。对于每个候选差异，SysAudit会检查前提条件在两个系统上均成立，并且只有在探针实际复现了预测差异时才报告行为分歧。

    arXiv:2612.12648v1 Announce Type: new  Abstract: Large language models (LLMs) can reason about software behavior from documentation and source code, but their conclusions are difficult to check when requirements are implicit. In compatibility auditing, test suites encode behavioral expectations in individual tests, while direct LLM auditing can report differences that the systems do not exhibit.   We present SysAudit, an LLM-agent framework for execution-grounded specification induction and compatibility auditing. SysAudit independently infers a specification for each implementation, expressing each claim as a condition and an expected observable outcome. It generates probes to test and refine claims on the corresponding system, then aligns the supported claims under a shared schema to identify candidate differences. For each candidate, SysAudit checks that the preconditions hold on both systems and reports a divergence only if the probes reproduce the predicted difference.   We evalua
    
[^9]: Rosetta：通过差分执行实现二进制反编译的强化学习

    Rosetta: Reinforcement Learning for Binary Decompilation via Differential Execution

    [https://arxiv.org/abs/2612.12500](https://arxiv.org/abs/2612.12500)

    Rosetta 是一个通过四阶段强化学习训练的 LLM 反编译优化模型家族，其利用沙箱内结合差分模糊测试与内存安全检查的四门验证器进行奖励评分，能将反编译伪代码重写为行为一致、可读且不掩盖安全漏洞的 C 代码。

    

    LLM 反编译器优化器能够将嘈杂的静态反编译伪代码重写为更干净的 C 代码，然而使用有监督交叉熵或稀疏单元测试训练的模型往往无法通过验证器测试的行为一致性检验，产生符号幻觉，并悄悄抹除内存安全漏洞（即“崩溃缺失”现象）。我们提出了 Rosetta，这是一组基于 Inkling-2-Mini、激活参数量为 3.4B、rank 为 32 的 LoRA 模型家族（包括 Rosetta、零思考模式的 Rosetta-Fast，以及基于相同权重、可选的盲修复循环 Rosetta-Repair），该模型家族基于免费的 Ghidra 12.2 输入，通过四阶段强化学习（GSPO、特权教师 Decomp-SDPO 以及 KL 锚定的 GSPO）在 5,908 个任务上训练，经我们的审计未检测到任何重复或近似重复的数据行。每一次 rollout 都在 bubblewrap 沙箱内由一个四道门的验证器进行评分，该验证器结合了差分模糊测试、AddressSanitizer/UBSan、显式崩溃对等性检查、行为门控的可读性评估以及 AST 防捏造检查。在 HumanEval-Decompile Track B 上，Rosetta 的输出

    arXiv:2612.12500v1 Announce Type: new  Abstract: LLM decompiler refiners rewrite noisy static-decompiler pseudocode into cleaner C, yet models trained with supervised cross-entropy or sparse unit tests often fail agreement on verifier-tested behaviour, hallucinate symbols, and silently erase memory-safety vulnerabilities (Crash Absence). We introduce Rosetta, a 3.4B-active rank-32 LoRA family on Inkling-2-Mini (Rosetta, zero-thinking Rosetta-Fast, and an optional blind repair loop Rosetta-Repair on the same weights) trained over free Ghidra 12.2 inputs via four-stage reinforcement learning (GSPO, privileged-teacher Decomp-SDPO, and KL-anchored GSPO) on 5,908 tasks with no duplicate or near-duplicate rows detected by our audit. Every rollout is graded inside a bubblewrap sandbox by a four-gate verifier combining differential fuzzing, AddressSanitizer/UBSan, explicit Crash Parity, behaviour-gated readability, and AST anti-invention checks. On HumanEval-Decompile Track B, Rosetta's output
    
[^10]: 修复即规范：合成具有可证明警报上界的漏洞检测规则

    A Fix Is a Specification: Synthesizing Vulnerability Detection Rules with Provable Alert Bounds

    [https://arxiv.org/abs/2612.12464](https://arxiv.org/abs/2612.12464)

    提出VulFix2Rule，将安全修复补丁视为漏洞的规范并转化为静态分析规则的验收测试，利用单调规则语言精确合成“漏洞代码必触发、修复代码必静默”的检测规则，并给出规则在未见代码上警报频率的可证明上界。

    

    一个安全修复补丁本身就刻画了它所修复的缺陷：修复之前的代码存在漏洞，修复之后的代码则没有。这种缺陷往往还会残留在同类（兄弟）函数、旧版本发布以及第三方引入（vendored）的副本中。克隆检测器会漏掉那些看起来不同的副本，而语言模型检测器则会毫无限制地报警。我们将每个修复补丁转化为静态分析规则的验收测试：一条规则必须在有漏洞的函数上触发，在修复后的函数上保持静默，并且很少在其他代码上报警。VulFix2Rule 能够合成通过该测试的规则。其单调规则语言使其能够精确枚举最泛化的、被接受的规则，同时还能约束这些规则在未见代码上的触发频率。在不依赖任何模型的情况下，VulFix2Rule 对来自16个C项目的211个测试修复，找出了0.731的漏洞复发案例，每个修复仅产生3.3个留出集警报。在与被修复函数共享至多一半token的兄弟函数上，它找出了0.511，而调优的近克隆搜索仅为0.022。在406个C++修复和154个近期C修复上，经过冻结后的一次性评估……（摘要在此处截断）

    arXiv:2612.12464v1 Announce Type: new  Abstract: A security fix specifies its flaw: the code before it is vulnerable, and the code after it is not. The flaw often survives in sibling functions, older releases and vendored copies. Clone detectors miss copies that look different. Language-model checkers alert without limit. We turn each fix into an acceptance test for static-analysis rules. A rule must fire on the vulnerable function, stay silent on the fixed one and rarely alert elsewhere. VulFix2Rule synthesizes rules that pass this test. Its monotone rule language lets it enumerate the most general accepted rules exactly. It also bounds how often they fire on unseen code. Without any model, VulFix2Rule finds 0.731 of the recurrences of 211 test fixes from 16 C projects, at 3.3 held-out alerts per fix. On siblings sharing at most half their tokens with the fixed function, it finds 0.511, and a tuned near-clone search 0.022. On 406 C++ and 154 recent C fixes, evaluated once after freezi
    
[^11]: 超越单一正例：面向代码检索的解集合自适应实证审计

    Beyond single positives: An empirical audit of solution-set adaptation for code retrieval

    [https://arxiv.org/abs/2612.12460](https://arxiv.org/abs/2612.12460)

    该论文提出 MPR-Hybrid 方法（多正例池化对比损失与语言特定 LoRA 适配器），并实证检验利用竞赛编程题目的多正例解集合监督训练代码检索模型的效果，发现其相比单一正例基线的收益在不同骨干与评测协议下并不一致，未获得可靠改进。

    

    竞赛编程题目为每个任务提供多个通过验收的解以及被拒绝的提交。我们审计了这种解集合级别的监督是否能在单一正例自适应和冻结预训练编码器之外进一步改进代码检索。我们评估了 MPR-Hybrid，该方法使用多正例池化对比损失训练语言特定的 LoRA 适配器，并通过提交判定结果与嵌入相似度来选取负例。我们在 CodeContests 上训练六个骨干模型，将 MPR-Hybrid 与单一正例 InfoNCE 基线在保留集 CodeContests、零样本 CodeSearchNet 迁移、BM25 选择的候选池以及 CodeXGLUE AdvTest 上进行比较，冻结编码器在 CodeContests 和 CodeSearchNet 上提供参照基准。结果显示，不同骨干模型与评测协议之间的表现各异；在保留集 CodeContests 上，没有任何 MPR-Hybrid 的提升满足我们的确认规则（即要求两个检索指标的置信区间均为正）。在 CodeSearchNet Java 上，MPR-Hybr……（原文摘要在此处截断）

    arXiv:2612.12460v1 Announce Type: cross  Abstract: Competitive-programming problems offer multiple accepted solutions and rejected submissions for each task. We audit whether this solution-set supervision improves code retrieval beyond single-positive adaptation and frozen pretrained encoders. We evaluate MPR-Hybrid, which trains language-specific LoRA adapters using a Multi-Positive Pooled Contrastive loss and negatives selected through submission verdicts and embedding similarity. Across six backbones trained on CodeContests, we compare MPR-Hybrid with a single-positive InfoNCE baseline on held-out CodeContests, zero-shot CodeSearchNet transfer, BM25-selected candidate pools, and CodeXGLUE AdvTest. Frozen encoders provide references on CodeContests and CodeSearchNet. Results vary across backbones and protocols. No MPR-Hybrid gain on held-out CodeContests satisfies our confirmation rule requiring positive confidence intervals for both retrieval metrics. On CodeSearchNet Java, MPR-Hybr
    
[^12]: 一种具备多维内核知识的类型状态引导智能体，用于高性价比的缺陷检测

    A Typestate-Guided Agent with Multi-Dimensional Kernel Knowledge for Cost-Effective Bug Detection

    [https://arxiv.org/abs/2612.12419](https://arxiv.org/abs/2612.12419)

    KernelSleuth通过融合多维内核知识的类型状态分析与智能体验证，实现了高性价比、低误报的Linux内核缺陷检测。

    

    检测Linux内核中的缺陷仍然具有挑战性。传统静态分析可以扩展到整个内核，但由于无法捕获内核特有的语义信息，往往会产生误报。基于大语言模型（LLM）的智能体虽然能够对这类语义信息进行推理，但将其应用于Linux内核代价高昂，且可能需要处理大量无关的上下文。我们提出了KernelSleuth，这是一个具备多维内核知识的类型状态引导智能体，用于高性价比的Linux缺陷检测。它从源代码、注释、文档和构建信息中收集信息，构建多维内核知识；随后执行别名感知的类型状态分析，以识别潜在缺陷并缩小验证空间；最后由智能体利用所构建的知识对报告进行验证并消除误报。通过将验证聚焦于潜在缺陷报告并提供精确证据，KernelSleuth显著降低了验证成本并提升了检测效果。

    arXiv:2612.12419v1 Announce Type: cross  Abstract: Detecting bugs in the Linux kernel remains challenging. Traditional static analysis scales to the entire kernel but often produces false positives because it cannot capture kernel-specific semantic information. LLM-based agents can reason about such information, but applying them to the Linux kernel is expensive and may require processing substantial irrelevant context.   We present KernelSleuth, a typestate-guided agent with multi-dimensional kernel knowledge for cost-effective Linux bug detection. It collects information from source code, comments, documentation, and build information to construct multi-dimensional kernel knowledge. It then performs alias-aware typestate analysis to identify potential bugs and narrow the verification space. Finally, an agent uses the constructed knowledge to verify reports and eliminate false positives. By focusing verification on potential bug reports and providing precise evidence, KernelSleuth red
    
[^13]: GeoCodeBench：一个面向真实世界的地理空间代码生成基准

    GeoCodeBench: A Real-World Benchmark for Geospatial Code Generation

    [https://arxiv.org/abs/2612.12374](https://arxiv.org/abs/2612.12374)

    提出了首个基于真实开源项目构建的地理空间代码生成基准GeoCodeBench（含178个端到端任务），对11个先进大模型和两个智能体框架的评估显示，即便最优配置的正确通过率也低于58%，揭示了LLM在真实地理空间任务上的能力短板。

    

    大型语言模型（LLMs）在通用代码生成方面已取得长足进展，但其在科学领域、尤其是真实世界地理空间任务上的代码生成能力仍未得到充分评估。为填补这一空白，我们提出了GeoCodeBench——一个面向真实世界的地理空间代码生成基准。该基准包含178个从真实开源项目重构而来的端到端任务，涵盖四大类核心地理空间应用。每个任务提供自然语言规格说明、真实的地理空间输入数据以及可复现的Docker环境，并配有专门的结果验证评估器。模型必须生成能够完成完整处理流程并产出所需地理空间数据产品的代码。我们评估了11个最先进的大语言模型和两个智能体框架。即使是表现最佳的模型-智能体配置，其正确通过率也低于58%，这清晰地揭示了大语言模型在真实地理空间代码生成任务上的明显不足。

    arXiv:2612.12374v1 Announce Type: new  Abstract: Large language models (LLMs) have made substantial progress in general code generation, yet their code-generation capabilities in scientific domains, particularly on real-world geospatial tasks, remain insufficiently evaluated. To address this gap, we introduce GeoCodeBench, a real-world benchmark for geospatial code generation. It comprises 178 end-to-end tasks reconstructed from real open-source projects and covers four core categories of geospatial applications. Each task provides a natural-language specification, real geospatial input data, and a reproducible Docker environment, together with a dedicated evaluator for validating the results. Models must generate code that completes the full processing workflow and produces the required geospatial data products. We evaluate 11 state-of-the-art LLMs and two agent frameworks. Even the best-performing model-agent configuration achieves a correctness pass rate below 58%, revealing clear l
    
[^14]: 编码智能体（不）遵循流程要求

    Coding Agents (Don't) Adhere to Process Requirements

    [https://arxiv.org/abs/2612.12229](https://arxiv.org/abs/2612.12229)

    该研究从 51 个指令来源中提取 771 条流程要求并进行语义变异，在 SWE-bench Pro 任务上评估四个编码智能体模型，揭示了智能体在遵循流程要求方面存在显著差距。

    

    软件开发建立在共享的流程之上，这些流程将过去的经验转化为日常工作的指导。例如，在编辑代码之前复现一个 bug，并在修复之后再次检查它，可以帮助开发者确定哪里出现了问题以及他们的更改是否解决了问题。随着编码智能体接管开发任务，它们也需要遵循为其工作所指定的流程。然而，当前的评估方式（例如，用测试来检查补丁）并不能证明智能体遵循了这些流程。这促使我们对这类流程要求以及智能体对它们的遵循情况进行研究。我们从 51 个指令来源中提取了 771 条流程要求，然后通过改变其语义对这些要求进行变异。我们在 100 个 SWE-bench Pro 任务上，分别在原始和变异后的流程要求下运行了四个基于 mini-SWE-agent 的模型。我们的评估显示，智能体在遵循流程要求方面存在显著差距。即使在原始的（原文摘要至此截断）

    arXiv:2612.12229v1 Announce Type: cross  Abstract: Software development builds on shared processes that turn past experience into guidance for everyday work. For example, reproducing a bug before editing and checking it again after a repair helps developers establish what failed and whether their changes addressed it. As coding agents take over development tasks, they also need to follow the processes specified for their work. Yet current evaluation (e.g., checking a patch against tests) does not establish that the agent followed those processes. This motivates us to conduct a study of such process requirements and agents' adherence to them. We extract 771 process requirements from 51 instruction sources, and then mutate them by changing their semantics. We run four models with mini-SWE-agent on 100 SWE-bench Pro tasks under the original and the mutated process requirements. Our evaluation reveals substantial gaps in agents' adherence to process requirements. Even under the original on
    
[^15]: LabEvolve：面向量子电路编译的证据驱动程序演化

    LabEvolve: Evidence-Driven Program Evolution for Quantum Circuit Compilation

    [https://arxiv.org/abs/2612.12168](https://arxiv.org/abs/2612.12168)

    LabEvolve 提出了一种证据驱动的程序演化框架，通过模拟研究实验室的三个角色（LLM 主任、LLM 研究员与基于规则的控制器），依据诊断测量和统计检验来指导程序修改与保留，从而更有效地演化出能求解量子电路编译等问题的程序。

    

    许多工程问题（如量子电路编译）需要一个能在时间限制内求解未见实例的程序。利用大语言模型（LLM）进行程序演化可以找到这样的程序，但大多数现有框架存在三个局限：第一，它们仅根据评估结果来选择修改，而没有测量程序为何表现不佳；第二，即使差异在统计上不显著，它们也会保留平均分更高的新程序；第三，当进展停滞时，它们仍沿用相同的搜索策略。我们提出了 LabEvolve，这是一个证据驱动的框架，其组织方式类似于一个研究实验室，包含三个角色，它们均基于诊断测量和统计检验来做出决策。一个 LLM 主任根据对最优程序的测量结果规划下一步工作；LLM 研究员实现每个想法并在自己的实验中进行测试；一个基于规则的控制器只在候选程序通过配对统计检验时才替换原程序。

    arXiv:2612.12168v1 Announce Type: new  Abstract: Many engineering problems, such as quantum circuit compilation, require a program that solves unseen instances within a time limit. Program evolution with large language models (LLMs) can find such programs, but most existing frameworks have three limitations. First, they choose edits based on evaluation results, without measuring why a program falls short. Second, they keep new programs with higher mean scores even when the difference is not statistically significant. Third, they keep the same search strategy when progress stalls. We present LabEvolve, an evidence-driven framework organized like a research laboratory with three roles that base their decisions on diagnostic measurements and statistical tests. An LLM director plans next steps from measurements of the best programs. LLM researchers implement each idea and test it in their own experiments. A rule-based controller replaces a program only with one that passes a paired statist
    
[^16]: 让代码度量，让大语言模型解释：使用 TraceAssist 回答内核跟踪问题

    Let Code Measure, Let the LLM Explain: Answering Kernel Trace Questions with TraceAssist

    [https://arxiv.org/abs/2612.12143](https://arxiv.org/abs/2612.12143)

    TraceAssist 让代码从完整内核跟踪中计算量化结果，LLM 仅在代码校验下负责解释和打开证据视图，从而在 Trace Compass 中可靠回答内核跟踪诊断问题，避免模型因跟踪数据过大而产生的误报。

    

    Ciena 公司的工程师需要从 Linux 内核跟踪中诊断运行缓慢或卡住的程序。阅读跟踪数据需要专业知识，而且跟踪数据过于庞大和交错，大语言模型（LLM）无法直接阅读：只看到部分跟踪内容的模型要么拒绝回答，要么报告实际不存在的问题，而误报会浪费工程师数小时的时间。我们提出了 TraceAssist，这是嵌入在 Trace Compass 中的一个助手，其设计理念是“代码负责度量，LLM 负责解释”。分析器从完整的跟踪数据中计算出量化结果；LLM 只做出由代码校验的小型决策，仅根据这些结果撰写答案，并打开 Trace Compass 中展示证据的视图。为了同时度量误报和正确回答情况，我们构建了 TraceSymptoms 基准，它包含九个故障切换程序，其 56 条跟踪记录带有由程序自身生成的标准答案，并针对存在和不存在每种症状的跟踪分别提出问题。TraceAssist 的判定达到了平衡准确率……（注：摘要原文在此处被截断）

    arXiv:2612.12143v1 Announce Type: cross  Abstract: Engineers at Ciena diagnose slow and stuck programs from Linux kernel traces. Reading a trace takes expertise, and a trace is far too large and too interleaved for a large language model (LLM) to read: a model that sees only part of it declines to answer or reports a problem that is not there, and a false alarm costs an engineer hours. We present TraceAssist, an assistant inside Trace Compass in which code measures and the LLM explains. Analyzers compute measured findings from the whole trace; the LLM makes only small decisions that code checks, writes the answer from the findings alone, and opens the Trace Compass views that show the evidence. To measure false alarms as well as answers, we built TraceSymptoms, a benchmark of nine fault-switch programs whose 56 traces come with answer keys written by the programs themselves, and whose questions are asked of traces with and without each symptom. TraceAssist's verdicts reach a balanced a
    
[^17]: 大语言模型评估差异及其预防方法

    LLM Evaluation Discrepancies and How to Prevent Them

    [https://arxiv.org/abs/2612.11906](https://arxiv.org/abs/2612.11906)

    该论文整合并审计了来自12个公开来源的46,559条LLM评估记录，发现评分模式、评估工具等关键评测过程信息严重缺失，导致跨来源的分数差异（最高超过30个百分点）无法解释，并提出了防止此类评估差异的方法。

    

    基准测试分数如果脱离产生它的评测过程，就没有多大意义。然而，随着这些分数在公开来源中被复现、转载和引用，其背后的评测过程却常常被丢失。我们整合了来自12个公开来源的46,559条评估记录，涵盖7,398个模型和1,954个基准测试，并审计了这些记录所保留的评测过程信息。最关键的信息恰恰是记录最少的：没有任何来源将评分模式记录为字段，十个排行榜界面中也没有一个标明所使用的评估工具。这种信息的缺失使得跨来源的分数差异难以解释。只有0.69%的模型-基准测试对被多个来源报告，而其中大多数相互不一致，有些差异超过30个百分点，且没有足够的信息来解释原因。在其中一个案例中，排行榜对固定的备选答案进行排序，而模型报告则对通过逐步推理生成的答案进行评分。

    arXiv:2612.11906v1 Announce Type: cross  Abstract: A benchmark score means little without the procedure that produced it. Yet as scores are reproduced, republished, and cited across public sources, the procedures behind them are often lost. We harmonize 46,559 evaluation records from 12 public sources, covering 7,398 models and 1,954 benchmarks, and audit what procedural information they retain. The most consequential fields are also among the least documented: no source records the scoring mode as a field, and none of the ten leaderboard interfaces identifies the evaluation harness. This missing information makes score discrepancies across sources difficult to interpret. Only 0.69% of model-benchmark pairs are reported by more than one source, and most of those disagree, in some cases by over 30 percentage points, without enough information to explain why. In one such case, a leaderboard ranks fixed answer choices, while the model report scores answers generated with step-by-step reas
    
[^18]: 编码代理的可信性：一项面向软件开发生命周期的综述

    Trustworthiness of Coding Agents: A Software Development Lifecycle-Oriented Survey

    [https://arxiv.org/abs/2612.11858](https://arxiv.org/abs/2612.11858)

    该综述以软件开发生命周期为视角，系统梳理了344项研究，全面分析了LLM编码代理在需求、设计、实现、验证与迭代五个阶段中的安全性、隐私、真实性、公平性和鲁棒性等可信性问题及相应工程机制。

    

    基于大语言模型（LLM）的编码代理通过与代码仓库、工具和执行环境的交互来承担软件开发任务。其可信性既关乎所产生的软件，也关乎生成该软件的开发过程本身。然而，现有的综述对可信性问题、工程机制和支持性证据在各项软件开发活动中如何相互关联关注有限。为填补这一空白，我们综合分析了344项原始研究，涵盖五类软件开发活动：需求与意图、设计与架构、实现、验证与测试，以及回顾与迭代。在每项活动中，我们考察了安全性、隐私、真实性、公平性、鲁棒性以及归入“其他”类别的额外关注点。基于该分类体系，我们提取并归纳了用于建立或评估可信性的各类机制，并量化了它们在各环节中的分布。

    arXiv:2612.11858v1 Announce Type: new  Abstract: Large language model (LLM)-based coding agents undertake software-development tasks through interactions with repositories, tools, and execution environments. Their trustworthiness concerns both the resulting software and the development process that produces it. Existing surveys, however, give limited attention to how trustworthiness concerns, engineering mechanisms, and supporting evidence relate across software-development activities. To address this gap, we synthesize 344 primary studies across five software-development activities: requirement and intent, design and architecture, implementation, verification and testing, and retrospect and iteration. Within each activity, we examine safety, privacy, truthfulness, fairness, robustness, and the additional concerns grouped under Others. Building on this classification, we extract and group the mechanisms used to establish or assess trustworthiness and quantify their distribution across 
    
[^19]: 令牌流向何方：生产级编码智能体中的决策模型与执行框架优化

    Where the Tokens Go: Decision Models and Harness Optimizations in a Production Coding Agent

    [https://arxiv.org/abs/2612.11850](https://arxiv.org/abs/2612.11850)

    该论文通过测量生产级终端编码智能体puq code在504个基准会话中的token消耗，揭示了执行框架的固定优化规则与小型决策模型如何共同决定成本，并识别出四类悄然重复计费已付费上下文的框架缺陷及其在使用报告中的两个检测指标。

    

    编码智能体按token计费，而其中大部分token并非由模型本身选择，而是由模型周围的执行框架所决定。然而，对于一个已上线的智能体而言，成本问题从内部视角来看究竟是什么样子，鲜有文献记载。我们测量了执行框架对成本的影响，研究对象是puq code——由XON开发的生产级终端编码智能体。测量涵盖了504个经测试评分的多轮基准会话、单轮任务运行，以及与其他五个智能体的同模型对比。执行框架有两类杠杆：优化是固定规则，例如缓存布局和工具输出的摘要；决策则由一个小型决策模型做出，即选择使用哪些工具、搜索结果、努力程度和模型。每次调用的提示词会随上一次调用的输出（包括思考过程）而增长，并且工具输出每字符会增加0.39-0.49个token。四类框架缺陷会悄然对已经付过费的上下文重复计费，而每次使用报告中的两个数字就能将它们暴露出来。

    arXiv:2612.11850v1 Announce Type: cross  Abstract: Coding agents are billed per token, and most of those tokens are chosen not by the model but by the harness around it. Yet little is documented about what a cost problem looks like from inside a shipping agent. We measure what the harness does to cost in puq code, our production terminal coding agent developed by XON. The measurements cover 504 test-graded multi-turn benchmark sessions, single-turn task runs and same-model comparisons with five other agents. A harness has two kinds of lever. Optimizations are fixed rules, such as cache layout and digests of tool output. Decisions are made by a small decision model: which tools, search results, effort and model to use. Each call's prompt grows by the previous call's output, thinking included, and by 0.39-0.49 tokens per character of tool output. Four classes of harness defects silently re-billed context already paid for, and two numbers in every usage report expose them. With model, eff
    
[^20]: Text2Flowsheet：从自然语言描述生成DWSIM可用的工艺流程图

    Text2Flowsheet: Generating DWSIM-Ready Flowsheets from Natural Language Descriptions

    [https://arxiv.org/abs/2612.11849](https://arxiv.org/abs/2612.11849)

    该论文提出了Text2Flowsheet交互式系统，通过逐步LLM驱动工作流与验证机制，将自然语言工艺描述自动转换为可直接导入DWSIM仿真环境的结构化工艺流程图。

    

    将自然语言工艺描述转换为工艺流程图（PFD）可以简化工程工作流程、减少设计错误，并加速早期工艺开发。我们提出了Text2Flowsheet，这是一个交互式系统，可将文本形式的工艺规格转换为DWSIM兼容的流程图，实现与仿真环境的无缝集成以便进行后续分析。给定一个工艺描述，该系统会生成一个结构化的流程图，其中单元操作通过物料流相互连接，形成可直接仿真的工艺表示。Text2Flowsheet利用逐步进行的LLM驱动工作流，并结合验证机制，以确保结构一致性和仿真器兼容性。我们使用结构相似性指标和DWSIM导入成功率对系统进行评估，结果表明该系统在不同复杂度的工艺中均表现出稳健的性能，并证明结构化生成

    arXiv:2612.11849v1 Announce Type: cross  Abstract: Transforming natural language process descriptions into process flow diagrams (PFDs) can streamline engineering workflows, reduce design errors, and accelerate early-stage process development. We present \textit{Text2Flowsheet}, an interactive system that converts textual process specifications into DWSIM-compatible flowsheets, enabling seamless integration with simulation environments for further analysis. Given a process description, the system generates a structured flowsheet in which unit operations are connected via material streams, forming a simulation-ready process representation. Text2Flowsheet leverages a stepwise LLM-driven workflow combined with validation mechanisms to ensure structural consistency and simulator compatibility. We evaluate the system using structural similarity metrics and DWSIM import success rates, demonstrating robust performance across processes of varying complexity and showing that structured generati
    
[^21]: Coding2Anything（从代码到万物）

    Coding2Anything

    [https://arxiv.org/abs/2612.11844](https://arxiv.org/abs/2612.11844)

    本文提出"Coding2Anything"这一统一生产范式，将代码视为生成与控制的接口，并系统综述了七个领域中的代表性系统、方法与基准，分析生成代码的控制对象、执行方式与结果评估机制。

    

    代码智能体正在将代码生成的应用范围从软件开发扩展至媒体制作、交互式世界构建以及物理控制等领域。在这些场景中，生成的代码通过定义领域工具执行哪些操作、以何种顺序执行、以及在何种条件下执行，来规定结果是如何被生产出来的。我们认为，这些发展可以在一个统一的生产范式——Coding2Anything——中得到理解，在该范式中，代码充当生成与控制的接口。我们回顾了七个领域中具有代表性的系统、方法与基准测试，考察生成的代码控制什么、如何被执行，以及其结果如何被评估。我们的分析区分了成功执行与任务完成，并检验了需求在多次修改过程中是否得以保留。通过汇总这些发现，我们旨在阐明这些系统作为一种生成式范式所共有的特征。最后，我们对这一范式未来可能的发展方向进行了简要展望。

    arXiv:2612.11844v1 Announce Type: new  Abstract: Coding agents are extending code generation beyond software development into media production, interactive world building, and physical control. Across these settings, generated code specifies how a result is produced by defining which operations domain tools perform, in what order, and under what conditions. We argue that these developments can be understood within a common production paradigm, Coding2Anything, in which code serves as an interface for generation and control. We review representative systems, methods, and benchmarks across seven domains, examining what generated code controls, how it is executed, and how its outcomes are evaluated. Our analysis distinguishes successful execution from task completion and examines whether requirements are preserved across revisions. By bringing these findings together, we aim to clarify what these systems share as a generative paradigm. We close with a brief outlook on how this paradigm mi
    
[^22]: 智能体间系统中的架构可验证性：FORMA的设计与评估

    Architectural Verifiability in Agent-to-Agent Systems: Design and Evaluation of FORMA

    [https://arxiv.org/abs/2612.11837](https://arxiv.org/abs/2612.11837)

    本文提出了FORMA——一种区分约束可检查性、评估和协作构建的多智能体架构验证评估方法，并通过包含100个架构上下文、582个声明世界和2,250个实时智能体间会话的FORMA-Bench基准验证了其有效性。

    

    软件智能体可以代表用户或组织委托和执行任务。对这些协作进行架构设计需要决定参与者提供什么证据、谁可以访问这些证据，以及验证者接受谁的声明。仅凭成功的通信并不能确定现有证据是否支持对协作约束的验证。我们提出了面向构建的多智能体架构推理方法，这是一种架构评估方法，它区分了约束的可检查性、评估和协作构建三个层面。FORMA在保留约束和底层价值的同时比较证据策略，揭示验证效果、信息披露和信任依赖关系。我们使用FORMA-Bench评估了其实现，该基准包含五个领域的100个架构上下文、582个声明世界，以及跨五种语言模型配置的2,250个实时智能体间会话。

    arXiv:2612.11837v1 Announce Type: cross  Abstract: Software agents can delegate and perform tasks on behalf of users or organisations. Architecting these collaborations requires decisions about what evidence participants provide, who may access it, and whose claims the verifier accepts. Successful communication alone does not establish whether the available evidence supports verification of a collaboration constraint. We introduce Formation-Oriented Reasoning for Multi-Agent Architectures (FORMA), an architectural assessment approach that distinguishes constraint checkability, evaluation, and collaboration formation. FORMA compares evidence tactics while retaining the constraint and underlying values, exposing verification effects, information disclosure, and trust dependencies. We evaluate its implementation using FORMA-Bench, which comprises 100 architectural contexts across five domains, 582 declared worlds, and 2,250 live agent-to-agent sessions across five language-model configura
    
[^23]: 蒸馏、组织弱点与中国AI开发者的滞后：以字节跳动为案例研究

    Distillation, Organizational Weakness, and the Lag of Chinese AI Developers: ByteDance as a Case Study

    [https://arxiv.org/abs/2612.11833](https://arxiv.org/abs/2612.11833)

    该研究以禁止蒸馏的字节跳动为对照基准，通过校正其模型在Epoch能力指数上的估算得分，分析了蒸馏行为对中国AI开发者与顶尖美国模型之间能力差距的影响。

    

    2026年2月至9月期间，美国AI公司和政府机构指控八家中国AI开发者进行“蒸馏”——即一个模型（通常在未经许可的情况下）使用从更强的现有美国模型收集的输出进行训练。我们以字节跳动作为与被指控开发者的比较基准，以理解蒸馏的影响，因为据报道，资源雄厚的中国开发者字节跳动在其开发过程中禁止蒸馏。字节跳动的旗舰模型尚未在Epoch能力指数（ECI）上获得评分；因此，我们从字节跳动自己发布的基准测试表中估算其ECI分数。我们首先从字节跳动旗舰模型的估算分数中减去4.04个ECI点，这是开发者自发布的基准表相对于Epoch的ECI分数高估14个中国模型的平均幅度。考虑到这一修正，字节跳动2026年的旗舰模型落后于最佳美国模型的幅度……

    arXiv:2612.11833v1 Announce Type: cross  Abstract: Between February and September 2026, US AI companies and government agencies accused eight Chinese AI developers of distillation -- which is the training, often without permission, of one model on outputs collected from stronger, existing US models. We use ByteDance as a baseline of comparison with the accused developers to understand distillation's effect, given ByteDance, a well-resourced Chinese developer, reportedly bans distillation in its development. ByteDance's flagship models are yet to be scored on Epoch's Capabilities Index (ECI); instead, we estimated their ECI scores from ByteDance's own published benchmark tables. We first subtract 4.04 ECI points from the estimated scores of ByteDance's flagship models, the average amount by which developers' own tables overstated 14 Chinese models relative to Epoch's ECI scores. Accounting for this correction, ByteDance's 2026 flagship models trail the best US models by as much as the a
    
[^24]: 智能体AI中的正交缩放：为什么YPipe全栈神经符号AI平台中的0.8B小语言模型在安全护栏方面优于70B-671B大语言模型

    Orthogonal Scaling in Agentic AI: Why a 0.8B Small Language Model in the YPipe Full-Stack Neuro-Symbolic AI Platform Outperforms 70B-671B LLMs on Safety Guardrails

    [https://arxiv.org/abs/2612.11826](https://arxiv.org/abs/2612.11826)

    该论文通过BFCL V4基准测试证明参数规模扩展与安全护栏能力是正交的——Llama-3参数扩大70倍后函数调用准确率提升但安全性反而退化——而YPipe神经符号平台中的0.8B小模型凭借架构设计在安全护栏上超越了70B至671B的大语言模型。

    

    自回归大语言模型和思维链（CoT）推理模型（o1、o3、DeepSeek-R1）在智能体AI和模型上下文协议（MCP）工作流中被广泛部署，其背后的假设是通过扩展参数规模或测试时计算量即可实现确定性的AI安全。在这篇工作预印本中，我们报告了检验该假设的初步实证结果，测试覆盖伯克利函数调用排行榜（BFCL V4）的11个测试套件（3,829个测试用例），将我们本地CPU执行的YPipe与官方发布的109个外部模型的BFCL V4排行榜成绩进行比较（并非由我们重新运行）。首先，已发布的排行榜基线表明参数扩展与前置条件安全是正交的：将Llama-3的参数规模扩大70倍（从1B到70B）使Python AST准确率从75.0%提升至96.2%，但使Live Irrelevance弃答能力从67.3%退化至40.38%。其次，我们定义了一个五准则分类法，用于区分部分外挂式包装器（Outlines JSON语法掩码、V……（摘要原文在此处截断）

    arXiv:2612.11826v1 Announce Type: new  Abstract: Autoregressive LLMs and Chain-of-Thought (CoT) reasoning models (o1, o3, DeepSeek-R1) are widely deployed in agentic AI and Model Context Protocol (MCP) workflows under the assumption that scaling parameters or test-time compute achieves deterministic AI safety. In this working preprint, we report preliminary empirical results testing that assumption across 11 suites (3,829 test cases) of the Berkeley Function Calling Leaderboard (BFCL V4), comparing our local CPU execution of YPipe against officially published BFCL V4 leaderboard scores of 109 external models (not re-run by us). First, published leaderboard baselines show that parameter scaling and precondition safety are orthogonal: scaling Llama-3 by 70x (1B to 70B) raises Python AST accuracy from 75.0% to 96.2%, yet degrades Live Irrelevance abstention from 67.3% to 40.38%. Second, we define a five-criterion taxonomy separating partial bolt-on wrappers (Outlines JSON grammar masks, V
    
[^25]: 无作者身份的治理：为智能体构建的系统担责

    Governance Without Authorship: Answering for Agent-Built Systems

    [https://arxiv.org/abs/2612.11807](https://arxiv.org/abs/2612.11807)

    本研究通过对一位毫无 Swift/iOS 经验、完全依赖编码智能体构建 iOS 应用的开发者的独立复制研究，证明即使开发者并非代码的真正作者，仍可通过将失败不断转化为控制措施来治理并对智能体构建的系统负责。

    

    委托实现工作伴随着验证的负担。在《廉价代码，昂贵判断：关于可治理的智能体软件工程的案例研究》（arXiv:2607.01087）中，Davis 等人追踪了一位经验丰富的工程师如何将失败转化为约束后续智能体工作的控制措施。那么，当开发者同时依赖智能体来评判智能体自身生成的代码时，这一过程又是如何运作的？本研究是一项独立的概念性复制研究，追踪了一位此前没有任何 Swift 或 iOS 经验的开发者，如何借助编码智能体构建 iOS 应用 Kabu。研究利用 171 份会话日志以及一份包含 628 条缺陷与险情的台账，将选定的失败追溯至其引发的控制措施，并检验这些控制措施能否在问题再次发生时将其捕获。在研究台账中，某一条目的日期与其所引用的会话不一致；而在这项失败之后加入的检查，恰在次日提交代码之前捕获了另一处不一致。七项预先注册的度量指标中有四项未达到其预期……（原文摘要在此处被截断）

    arXiv:2612.11807v1 Announce Type: new  Abstract: Delegating implementation comes with the burden of verification. In "Cheap Code, Costly Judgment: A Case Study on Governable Agentic Software Engineering" (arXiv:2607.01087), Davis et al. traced how an experienced engineer turned failures into controls that constrained later agent work. How does that process work when the developer also relies on agents to judge the code they produce? This independent conceptual replication follows a developer with no prior Swift or iOS experience who used coding agents to build Kabu, an iOS app. Using 171 session logs and a ledger of 628 defects and near-misses, the study traced selected failures to the controls they prompted and examined whether those controls caught a recurrence. In the research ledger, one entry's date disagreed with the session it cited. The check added after that failure caught another mismatch the following day, before commit. Four of the seven registered measures missed their exp
    
[^26]: 并非每个工作流程都有帮助：为代理式RAG发现、验证和组装工作流程

    Not Every Workflow Helps: Discover, Verify, and Assemble Workflows for Agentic RAG

    [https://arxiv.org/abs/2612.11788](https://arxiv.org/abs/2612.11788)

    该论文揭示了RAG工作流程复用中的三种失效现象，并提出REMEDY-RAG框架，通过发现、验证和组装三个阶段确保所复用的工作流程在特定证据条件下确实有效，从而避免无效复用。

    

    代理式检索增强生成（RAG）使用工作流程来检索和处理证据。然而，训练RAG策略的计算成本高昂，而手工设计工作流程则需要反复的案例审查与验证。复用过往的工作流程提供了一种替代方案，但此前有效的工作流程在新的条件下可能会适得其反。我们研究了RAG工作流程复用中的失败模式，并识别出三种现象：工作流程逆转、成功失配和噪声放大循环。这些发现促使我们去验证一个工作流程在其应用所处的证据条件下是否真正带来收益。为了避免无效复用，我们提出了包含三个阶段的REMEDY-RAG：发现、验证和组装。它从过去的执行中提取工作流程，通过对比无干预情况下的成对增益来学习基于证据条件的分配，并独立地验证这些分配。外部工作流程图会选择经验证的……

    arXiv:2612.11788v1 Announce Type: cross  Abstract: Agentic retrieval-augmented generation (RAG) uses workflows to retrieve and process evidence. However, training RAG policies is computationally expensive, while handcrafting workflows requires repeated case review and validation. Reusing past workflows offers an alternative, but previously effective workflows may become counterproductive under new conditions. We investigate failure modes in RAG workflow reuse and identify three phenomena: Workflow Reversal, Success Mismatch, and Noise Amplification Loop. These findings motivate verifying whether a workflow provides a benefit under the evidence conditions in which it is applied. To avoid ineffective reuse, we propose REMEDY-RAG with three stages: Discover, Verify, and Assemble. It extracts workflows from past executions, learns evidence-conditioned assignments from paired gains over no intervention, and independently verifies these assignments. An external workflow map selects a verifie
    
[^27]: 借助大语言模型智能体分解IC3在硬件模型检验中陷入停滞之处

    Decomposing Where IC3 Gets Stuck with LLM Agents for Hardware Model Checking

    [https://arxiv.org/abs/2612.11771](https://arxiv.org/abs/2612.11771)

    CLAD让IC3定位其卡住的证明缺口，再由LLM智能体从RTL代码推断设计语义并将缺口分解为辅助性质以引导IC3重新推进搜索，从而形式化证明了最先进模型检验器在5小时内无法证明的两个RISC-V处理器全部66个性质。

    

    IC3经常在某一帧上陷入停滞。我们提出了CLAD（Checker Locates, Agent Decomposes，检验器定位、智能体分解）方法：IC3首先定位其陷入停滞的证明缺口，随后LLM智能体从RTL代码中推断设计语义，并将该证明缺口分解为若干辅助性质。这些辅助性质引导IC3的搜索，使其重新取得进展。在实验中，CLAD形式化证明了两个RISC-V处理器的全部66个性质，而最先进的模型检验器rIC3的IC3引擎在5小时内无法证明这些性质。借助跨性质的证明复用，CLAD使用GPT-6.1 Sol或DeepSeek-V4.1-Flash证明了PicoRV32的全部37个性质，平均每个性质分别耗时3.7分钟和8.7分钟。

    arXiv:2612.11771v1 Announce Type: new  Abstract: IC3 often gets stuck at one frame. We present CLAD (Checker Locates, Agent Decomposes), in which IC3 locates the proof gap where it gets stuck. An LLM agent infers the design semantics from the RTL code and decomposes this proof gap into auxiliary properties. These auxiliaries guide the search of IC3 so that it makes progress again. In our experiments, CLAD formally proves all 66 properties of two RISC-V processors that the IC3 engine of the state-of-the-art model checker rIC3 cannot prove within 5 hours. With proof reuse across properties, CLAD proves all 37 PicoRV32 properties with either GPT-6.1 Sol or DeepSeek-V4.1-Flash, taking 3.7 and 8.7 minutes per property on average, respectively.
    
[^28]: 测试智能体的行为：面向工具使用型LLM智能体的110项测试设计开放清单与离线确定性运行器

    Testing What Agents Do: An Open Checklist of 110 Test Designs and an Offline, Deterministic Runner for Tool-Using LLM Agents

    [https://arxiv.org/abs/2612.11767](https://arxiv.org/abs/2612.11767)

    该论文提出了一个包含110项测试设计的开放清单及配套的离线确定性运行器agentest，用于测试工具使用型LLM智能体的实际行为而非仅仅是其回复，涵盖七大类别和四大支柱，其中47项被标记为最高优先级。

    

    仅仅测试使用工具的LLM智能体的回复是不够的。智能体可能声称拒绝了某个请求，却仍然发送了电子邮件；或者报告成功，但账本只更新了一部分。我们提出了Agentic AI测试清单，这是一个开放（CC BY 4.0）的目录，包含110项针对智能体行为的测试设计，分为七大类别（终端状态、依赖顺序、交接与授权、来自不可信内容的提示注入、工具白名单、跨轮次状态漂移、变形一致性）和四大支柱（评估、安全、隐私、负责任行为），其中47项被标记为最高优先级（P0）。一个单独的包额外增加了五项负责任AI设计（撤销操作、拒绝解释、用户同意、人工交接、角色公平性）。支持数据包括404个合成示例输入、440个带模板标签的合成轨迹和92个黄金判定（oracle）案例。配套的Apache-2.0运行器agentest可执行130项检查（110项测试设计加上20项……原文摘要在此处截断）

    arXiv:2612.11767v1 Announce Type: cross  Abstract: Testing the replies of tool-using LLM agents is not enough. An agent may say it refused a request yet still send the email, or report success while leaving a ledger only partly updated. We present the Agentic AI Test Checklist, an open (CC BY 4.0) catalogue of 110 test designs for agent actions, in seven classes (terminal state, dependency ordering, handover and authorisation, prompt injection from untrusted content, tool allowlists, state drift across turns, metamorphic consistency) and four pillars (evals, security, privacy, responsible behaviour), of which 47 are marked highest priority (P0). A separate pack adds five further responsible-AI designs (undo, refusal explanation, consent, handoff to a human, persona fairness). Supporting data comprise 404 synthetic example inputs, 440 template-labelled synthetic traces and 92 golden oracle cases. The accompanying Apache-2.0 runner, agentest, executes 130 checks (the 110 designs plus 20 
    
[^29]: NL2FullStack：基于自然语言评估数据建模与全栈应用生成

    NL2FullStack: Evaluating Data Modeling and Full-Stack Application Generation from Natural Language

    [https://arxiv.org/abs/2612.11756](https://arxiv.org/abs/2612.11756)

    NL2FullStack 是一个用于评测自然语言驱动的数据建模与全栈应用生成能力的确定性基准，通过数据库完整性、后端业务逻辑和接口连接三级评估，揭示了当前最优模型的通过率仅为 67.6%，表明业务逻辑与数据完整性仍是编程智能体的短板。

    

    编程智能体现在已经可以根据书面规范构建基于数据库的应用程序。然而，现有的基准测试要么只评估用户可见的工作流程，要么只评估与参考模式的相似度，而业务逻辑和数据完整性却未被测试。我们提出了 NL2FullStack，这是一个用于从自然语言进行数据建模与全栈应用生成的基准测试。给定一份业务简报和一份工程契约，智能体必须构建一个可启动的基于 PostgreSQL 的 Node/Express 应用程序，其后端需实现规定的工作流程，数据库需执行所规定的规则。评分是确定性的，不使用 LLM 评判，并分为三个层级进行，涵盖数据库完整性、后端业务逻辑和接口连接。在 89 个任务、每个任务五次尝试的评测中，通过率从 33.5%（DeepSeek V4 Pro）到 67.6%（Claude Opus 4.8）不等。所有模型在 87-96% 的尝试中通过数据库层级，排名前三的模型在 89-93% 的尝试中通过接口层级。（原文摘要在此处截断）

    arXiv:2612.11756v1 Announce Type: cross  Abstract: Coding agents can now build database-backed applications from written specifications. Existing benchmarks, however, grade either user-visible workflows or schema resemblance to a reference, leaving business logic and data integrity untested. We present NL2FullStack, a benchmark for data modeling and full-stack application generation from natural language. Given a business brief and an engineering contract, an agent must build a bootable Node/Express application on PostgreSQL whose backend implements the required workflows and whose database enforces the stated rules. Grading is deterministic, uses no LLM judge, and runs in three tiers covering database integrity, backend business logic, and interface wiring. Across 89 tasks with five attempts each, pass rates range from 33.5% (DeepSeek V4 Pro) to 67.6% (Claude Opus 4.8). Every model passes the database tier on 87-96% of attempts and the top three pass the interface tier on 89-93%. The 
    
[^30]: ReviewBench-M：基于真实代码评审评估仓库级可维护性智能体

    ReviewBench-M: Evaluating Repository-Level Maintainability Agents from Real Code Reviews

    [https://arxiv.org/abs/2612.07307](https://arxiv.org/abs/2612.07307)

    该论文提出了ReviewBench-M，首个基于真实GitHub代码评审构建的可维护性评估基准，通过让智能体在离线环境中完成解耦模块、简化逻辑等评审任务，并用多LLM评判与静态分析相结合的方式弥补现有基准只关注测试通过率而忽视代码可维护性的缺陷。

    

    大语言模型日益增多地编写生产代码，但大多数基准测试只检查预期的测试输出。由于模型是根据测试通过率被筛选的，它们在通过测试方面越来越强，而代码可维护性却未被衡量。在真实的拉取请求中，评审者会要求作者解耦模块、清理API、简化逻辑或删除重复代码，即使这些分支上的测试已经通过。我们提出了ReviewBench-M，这是一个包含100个代码评审任务的基准，涵盖91个GitHub仓库、13种编程语言和7个离线Docker环境，涉及模块化、API设计、重复代码、复杂度、可测试性和可读性六大维度。在没有后续Git历史的离线容器中，智能体通过编辑代码来回应评审意见。能够编译并通过现有测试的补丁，将由来自不同模型系列的三个LLM评判者进行评分（评判者可获得下游调用者和人工合并的修复方案，以检查修复的完整性，同时允许替代性设计方案），并结合静态复杂度与重复度检查进行综合评估。

    arXiv:2612.07307v1 Announce Type: cross  Abstract: LLMs increasingly write production code, yet most benchmarks only check expected test outputs. Selected on test pass rates, models grow strong at passing tests while code maintainability goes unmeasured. In real pull requests, reviewers ask authors to decouple modules, clean up APIs, simplify logic, or remove duplicate code on branches where tests already pass. We present ReviewBench-M, a benchmark of 100 code-review tasks across 91 GitHub repositories, 13 languages, and 7 offline Docker lanes spanning modularity, API design, duplication, complexity, testability, and readability. In offline containers without later Git history, agents edit code to address the review. Patches that compile and pass existing tests are graded by three LLM judges from distinct model families (given downstream callers and the human merged fix to check completeness while allowing alternative designs) and static complexity and duplication checks. Across 13 mod
    
[^31]: 谁说不受影响？关于漏洞可利用性交换声明透明度与可验证性的实证研究

    Not Affected, Says Who? An Empirical Study of the Transparency and Verifiability of Vulnerability Exploitability eXchange (VEX) Claims

    [https://arxiv.org/abs/2612.06042](https://arxiv.org/abs/2612.06042)

    该论文通过对Red Hat、SUSE和Ubuntu超过1.08亿条VEX“不受影响”声明的实证分析，发现这些声明普遍缺乏具体理由、在不同供应商之间不一致且难以验证。

    

    背景：软件供应商发布漏洞可利用性交换（VEX）文档——这是一种机器可读的软件工件，用于告知下游工具某产品不受某一已知漏洞影响。扫描器和流水线会据此自动采取行动，因此这些文档的质量决定了工程师能看到哪些漏洞。目标：我们将VEX工件作为工程产出进行评估：其声明是否附带解释、在不同供应商之间是否一致、是否可验证，以及是否随时间保持稳定？方法：利用经过测试的开源挖掘流水线，我们分析了Red Hat、SUSE和Ubuntu的完整VEX仓库，涵盖94,681个漏洞（CVE）和超过1.08亿条“不受影响”声明，并在69,938个共享CVE上对各供应商进行了比较。结果：Red Hat对其99.6%的声明仅使用同一种理由标签，估计其23%的“不受影响”CVE给出了具体原因；SUSE不提供任何理由；而Ubuntu对其67%的CVE没有提供针对单个CVE的说明。供应商之间……

    arXiv:2612.06042v1 Announce Type: new  Abstract: Context: Software suppliers publish Vulnerability Exploitability eXchange (VEX) documents: machine-readable software artifacts that tell downstream tools a product is not affected by a known vulnerability. Scanners and pipelines act on them automatically, so their quality decides which vulnerabilities engineers see. Objective: We assess VEX artifacts as engineering outputs: are their claims explained, consistent across suppliers, verifiable, and stable over time? Method: Using a tested open-source mining pipeline, we analyzed the complete VEX repositories of Red Hat, SUSE and Ubuntu, covering 94,681 vulnerabilities (CVEs) and over 108 million "not affected" statements, and compared suppliers on 69,938 shared CVEs. Results: Red Hat uses one justification label for 99.6% of its claims, and an estimated 23% of its "not affected" CVEs state a specific reason; SUSE gives none, and Ubuntu gives no per-CVE note for 67% of its CVEs. Suppliers di
    
[^32]: MEDSWE-BENCH：面向生物医学软件工程智能体的基准测试

    MEDSWE-BENCH: A Benchmark for Biomedical Software Engineering Agents

    [https://arxiv.org/abs/2612.01540](https://arxiv.org/abs/2612.01540)

    该论文提出了MEDSWE-BENCH基准——包含覆盖33个开源仓库、8个转化领域和8种语言的81个生物医学软件工程任务，并配套多智能体框架FORGE用于任务构建与严格评估，结果显示最强前沿模型的解决率也仅约49.4%，揭示了现有AI系统在应对可悄然扭曲科学结论的生物医学软件缺陷方面的严重不足。

    

    生物医学软件中的细微缺陷可能在未触发任何运行时故障的情况下，悄然使科学和临床结论失效。现有基准测试未能覆盖这一失效模式：从PR中挖掘的编码基准存在预训练数据泄露问题，而生物医学智能体基准则大多缺少多语言、仓库级任务、严格的测试以及强隔离沙箱。我们提出了MEDSWE-BENCH，它包含81个特征级生物医学工程任务，覆盖33个开源仓库、8个转化领域和8种编程语言。为构建该基准，我们开发了FORGE——一个多智能体框架，用于从活跃仓库中提取任务、在无公式提示条件下对基于契约的科学预言机进行压力测试，并在剥离历史记录的离线容器中评估补丁。在六个前沿推理模型中，表现最佳的系统（GPT-6.2 Sol和Claude Fable 5）也仅达到49.4%和……（摘要原文在此处截断）

    arXiv:2612.01540v1 Announce Type: cross  Abstract: Subtle bugs in biomedical software can silently invalidate scientific and clinical conclusions without triggering runtime failures. Existing benchmarks miss this failure mode: PR-mined coding benchmarks suffer from pretraining leakage, while biomedical agent benchmarks largely omit multilingual, repository-level tasks, rigorous tests, and strong sandboxing. We introduce \textbf{\bench{}}, comprising \textbf{81} feature-level biomedical engineering tasks across \textbf{33} open-source repositories, \textbf{8} translational domains, and \textbf{8} languages. To construct it, we develop \textbf{\forge{}}, a multi-agent framework that extracts live-repository tasks, stress-tests contract-grounded scientific oracles under formula-free prompts, and evaluates patches in history-stripped, offline containers. Across six frontier reasoning models, top systems (\texttt{GPT-6.2 Sol} and \texttt{Claude Fable 5}) reach only \textbf{49.4\%} and \text
    
[^33]: Codit-Bench——大语言模型能否在代码审计中发现漏洞？

    Codit-Bench - Can Large Language Models Find Bugs in Code Auditing?

    [https://arxiv.org/abs/2612.01110](https://arxiv.org/abs/2612.01110)

    本文提出 Codit-Bench 基准，将真实 GitHub issue 与 pull request 自动转化为漏洞发现任务，对 11 个大语言模型的评估表明其发现未知漏洞的通过率仅 12%–48%，比漏洞修复能力低 48–50 个百分点，揭示了 LLM 在代码审计中“找漏洞”能力的严重不足。

    

    大语言模型（LLM）越来越多地被应用于代码审计，然而其发现未知漏洞的能力仍未得到充分评估。现有基准主要强调修复已知漏洞、审查代码变更，或通过执行与修复来暴露漏洞。我们提出了 Codit-Bench，用于评估模型在代码审计中发现漏洞的能力。一个自动化流水线将真实的 GitHub issue 及其关联的 pull request 转换为带有受限调用图、行为规范和隐藏真实答案的任务。模型仅通过只读工具检查代码仓库，且不提供执行反馈。评估过程会检验模型预测出的缺陷函数，并使用 LLM 评判器将根本原因解释与真实答案进行匹配。Codit-Bench 包含来自 39 个代码仓库的 516 个任务。对 11 个 LLM 的评估显示，其通过率为 12.02%–48.06%。在配对比较中，漏洞修复的通过率比漏洞发现的通过率高出 48–50 个百分点，这表明发现未知漏洞的能力远弱于修复已知漏洞的能力。

    arXiv:2612.01110v1 Announce Type: new  Abstract: Large language models (LLMs) are increasingly used in code auditing, yet their ability to find unknown bugs remains insufficiently evaluated. Existing benchmarks emphasize fixing known bugs, reviewing code changes, or exposing bugs through execution and repair. We introduce Codit-Bench to evaluate models' ability to find bugs in code auditing. An automated pipeline converts real GitHub issues and linked pull requests into tasks with bounded call graphs, behavioral specifications, and hidden ground truth. Models inspect the repository through read-only tools without execution feedback. Evaluation checks predicted faulty functions and uses LLM judges to match root-cause explanations against ground truth. Codit-Bench contains 516 tasks from 39 repositories. Evaluating 11 LLMs yields pass rates of 12.02--48.06%. In a paired comparison, bug-fixing pass rates exceed bug-finding pass rates by 48--50 percentage points, indicating that finding un
    
[^34]: VeriLoop：面向自主研究的确定性证据门控与路径隔离跨模型审计

    VeriLoop: Deterministic Evidence Gates and Path-Isolated Cross-Model Auditing for Autonomous Research

    [https://arxiv.org/abs/2611.38363](https://arxiv.org/abs/2611.38363)

    VeriLoop提出一种双层治理框架，用零成本的确定性机械门控在付费LLM审计前拦截71.4%的缺陷自主研究工作区，并结合只读跨模型审计与冻结SHA-256基准实现非循环评估。

    

    自主的LLM研究智能体如今已能端到端地编写代码、运行实验并起草报告，然而事后审计表明，标准AI审查会遗漏大量数值和方法学上的缺陷。工件存在性检查仅验证文件是否存在，而不检查计算错误或未记录的统计量。在每次迭代中运行前沿LLM审计器成本高昂，且非配对的评估会将审查者能力与执行漂移混为一谈。我们提出VeriLoop——一个高效的双层治理框架，它将仅依赖Python标准库的确定性核心（声明账本、带签名的数值溯源、Python AST门控以及日志到LaTeX的绑定）与只读的跨模型审计相结合，并提供一个冻结的SHA-256基准用于非循环评估。在统一事后审计规则下对十六个冻结工作区进行的配对试验中，零成本的机械门控在进入付费审查之前即阻断了样本内71.4%的缺陷工作区。只读的codex-cli审计……（原文摘要在此处截断）

    arXiv:2611.38363v1 Announce Type: new  Abstract: Autonomous LLM research agents now write code, run experiments, and draft reports end to end, yet post-hoc audits reveal widespread numerical and methodological defects missed by standard AI review. Artifact- existence checks verify file presence without inspecting calculation bugs or unlogged statistics. Running frontier LLM auditors on every iteration is costly, and non-paired evaluations confound reviewer capability with execution drift. We present VeriLoop, an efficient dual-layer governance harness pairing a stdlib-only deterministic core (claim ledger, signed numerical provenance, Python AST gates, and log-to-LATEX binding) with read-only cross-model auditing, alongside a frozen SHA-256 benchmark for non-circular evaluation. Across paired trials on sixteen frozen workspaces under a unified post-audit rule, zero-cost mechanical gates block an in-sample 71.4% of defective workspaces before paid review. Read-only codex-cli auditing re
    
[^35]: 对可修复的失败视而不见：自我改进智能体中的检测缺口

    Blind to What They Can Fix: A Detection Gap in Self-Improving Agents

    [https://arxiv.org/abs/2611.29807](https://arxiv.org/abs/2611.29807)

    研究发现自我改进智能体能写出高分程序，但其自建的运行时检查在环境变化后对一半以上的失败视而不见，而这些失败其实可通过正常运行记录检测并由智能体自身修复。

    

    AI智能体能够编写无需在每一步都调用模型的程序来执行任务，从而使任务运行快速且逻辑透明可审查。智能体通过运行程序、分析失败原因并修改代码来改进这些程序，这是一种递归自我改进（RSI）的形式。我们探究这一过程是否也能产生可信的运行时检查。在五个任务领域中，使用多达七个编写代码的模型，智能体能够将其程序提升至高分。然而当环境发生变化时，在四个领域中，它们被要求编写的检查机制对一半甚至更多的由此产生的失败保持沉默。这些失败实际上是可以被检测和修复的：基于正常运行记录构建的监视器在三个领域中捕获了其中大部分失败，而且一旦被提醒，同样的智能体通常能够修复这些问题。这些检查机制没有审查那些能够揭示失败的记录关系，而当最强的智能体被告知其检查存在遗漏时，它编写的检查便能捕获大部分失败。

    arXiv:2611.29807v1 Announce Type: new  Abstract: AI agents can write programs that carry out a task without calling a model at every step, so the task runs fast and its logic stays open to inspection. Agents improve these programs by running them, studying their failures, and revising the code, a form of recursive self-improvement (RSI). We ask whether this process also yields runtime checks that can be trusted. In five task domains, with up to seven author models, agents bring their programs to high scores. Yet when the environment changes, the checks they were told to write stay silent on half or more of the resulting failures in four domains. These failures can be detected and repaired: a monitor built from records of normal runs catches most of them in three domains, and the same agents usually repair them once called. The checks do not examine the recorded relations that reveal the failures, and the strongest agent writes checks that catch most of them once told that its checks ar
    
[^36]: 注意差距：一个用于文档维护的已部署多智能体系统

    Mind the Gap: A Deployed Multi-Agent System for Documentation Maintenance

    [https://arxiv.org/abs/2611.23142](https://arxiv.org/abs/2611.23142)

    该论文提出并实际部署了一个以"TriAgent"分诊智能体为核心的多智能体系统，通过持续挖掘客服工单和代码-文档不一致等显性与隐性信号，自动检测并修复客户文档与技术实现之间的漂移。

    

    “AI革命”使科技行业的各团队能够以前所未有的速度交付软件功能。然而，当代码以比以往更快的速度演进时，面向客户的文档却常常难以跟上步伐。随着用户越来越依赖以文档作为主要交互接口的基于大语言模型（LLM）的智能体，这种文档差距的影响日益加剧：过时的信息会被传播并被当作权威信息对待。用于识别文档滞后于代码的信号其实早已大量存在，既有显性信号（例如，已解决的客服工单能够揭示文档缺失之处），也有隐性信号（例如，可通过自动化循环检测出的代码与文档之间的不一致）。我们部署了一个多智能体系统，其核心是我们称之为"TriAgent"的分诊智能体，该系统持续提取这些信号并修复文档漂移。在43天的影子模式运行中，我们的系统对499个工单进行了分诊，并发现了92个文档差距。

    arXiv:2611.23142v1 Announce Type: cross  Abstract: The "AI revolution" has enabled teams across the technology industry to deliver software features at unprecedented velocity. While code evolves faster than ever, customer-facing documentation often struggles to stay up to speed. As users increasingly rely on LLM-based agents that consume documentation as their primary interface, the impact of this documentation gap worsens: stale information propagates and is treated as authoritative. Signals for identifying where documentation has fallen behind already exist in abundance, both explicit (e.g., resolved support tickets revealing what documentation lacks) and implicit (e.g., code-documentation discrepancies detectable from automated loops). We deploy a multi-agent system, built around a triage agent we call "TriAgent," that continuously extracts these signals and repairs documentation drift. Over 43 days of shadow-mode operation, our system triaged 499 tickets and surfaced 92 gaps in the
    
[^37]: 让模糊测试器持续值守：修复持续开源模糊测试中的构建故障

    Keeping Fuzzers on Duty: Repairing Fuzzing Build Breakages in Continuous Open-Source Fuzzing

    [https://arxiv.org/abs/2611.06358](https://arxiv.org/abs/2611.06358)

    提出 FuzzMedic，一个通过跨项目与基础设施构件的证据引导诊断、并在修复状态图上探索修复方案，从而自动修复 OSS-Fuzz 等持续开源模糊测试平台构建故障的自动化智能体。

    

    诸如 OSS-Fuzz 等持续模糊测试平台为开源项目提供持续的安全测试，但长期的构建故障会降低安全覆盖率并浪费基础设施资源。在 OSS-Fuzz 中，约 20% 的已集成项目仍处于构建失败状态，导致其模糊测试器“离岗”停用。这些故障暴露出平台维护者与项目维护者之间的维护鸿沟：前者缺乏项目特定的背景信息，后者往往缺乏模糊测试与基础设施方面的专业知识。由于模糊测试构建故障涉及不断演进的项目与基础设施构件，且需要反复进行基础设施感知的诊断，现有的程序修复技术无法直接应用。我们提出了 FuzzMedic，一个用于模糊测试构建修复的自动化智能体。FuzzMedic 在项目构件与模糊测试基础设施构件之间执行证据引导的诊断，并在一个记录不断演进的工作区与构建反馈的修复状态图（RSG）上探索修复方案。

    arXiv:2611.06358v1 Announce Type: new  Abstract: Continuous fuzzing platforms such as OSS-Fuzz provide sustained security testing for open-source projects, but long-term build breakages reduce security coverage and waste infrastructure resources. In OSS-Fuzz, around 20% of integrated projects remain in build-failure states, leaving their fuzzers off duty. These failures expose a maintenance gap between platform maintainers, who lack project-specific context, and project maintainers, who often lack fuzzing and infrastructure expertise. Existing program-repair techniques cannot be directly applied because fuzz build breakages span evolving project and infrastructure artifacts and require repeated infrastructure-aware diagnosis. We present FuzzMedic, an automated agent for fuzz build repair. FuzzMedic performs evidence-guided diagnosis across project and fuzzing-infrastructure artifacts. It explores repairs over a repair-state graph (RSG) that records the evolving workspace and build feed
    
[^38]: LoopHIL：将硬件闭环接入LLM辅助智能体以服务无线嵌入式系统

    LoopHIL: Looping Hardware into LLM-assisted Agents for Wireless Embedded Systems

    [https://arxiv.org/abs/2610.24231](https://arxiv.org/abs/2610.24231)

    LoopHIL是一个让LLM智能体通过硬件在环方式（控制多设备无线电实验台并用频谱分析仪、逻辑分析仪和功率计监测）来建立和验证无线嵌入式系统链路的测试框架，使智能体首次能够在代码强制安全限制下自主完成无线任务的调试与验证。

    

    大语言模型智能体被广泛应用于软件开发和调试，但其在嵌入式系统中的应用——尤其是无线任务方面——仍然有限。这是因为嵌入式开发需要硬件在环（hardware-in-the-loop）测试与调试：智能体无法直接观察频谱和时序信号，也无法测量功耗，因此无法验证无线链路功能。目前这项验证工作由人类工程师完成。我们系统地评估了在为这类智能体提供硬件访问权限和调试仪器的情况下，它们能否建立无线链路。我们提出了LoopHIL，这是一个测试框架，它让智能体能够控制一个多设备无线电实验台，使用频谱分析仪、逻辑分析仪和功率计对其进行监测，并按照一个验证阶梯（verification ladder）对链路进行验证，同时所有操作都处于代码强制的安全限制之内。在四个复杂度递增的任务中——从生成载波信号到由商用接收器完成反向散射解码……

    arXiv:2610.24231v2 Announce Type: replace-cross  Abstract: Large language model agents are widely used for software development and debugging, but their adoption in embedded systems, especially for wireless tasks, remains limited. This is because embedded development requires hardware-in-the-loop testing and debugging. Agents cannot directly observe the spectrum and timing signals, or measure power, so they cannot verify wireless link functionality. Currently, human engineers perform this verification. We systematically evaluate whether such agents can establish wireless links when provided with hardware access and debug instruments. We introduce LoopHIL, a harness that lets agents control a multi-device radio bench, monitor it with a spectrum analyzer, logic analyzer, and power meter, and validate links against a verification ladder, all within code-enforced safety limits. Across four increasingly complex tasks, from generating a carrier to backscatter decoding by a commodity receiver
    
[^39]: 面向AI鲁棒性审计的可操作元需求

    Actionable Meta-Requirements for AI Robustness Auditing

    [https://arxiv.org/abs/2610.14356](https://arxiv.org/abs/2610.14356)

    本文提出了AI鲁棒性审计的可操作元需求，即规定一类审计框架应支持什么的高阶需求，通过系统性文献综述推导并与领域从业者验证完善，填补了此类框架需求尚未整合的空白。

    

    支持AI的系统在运行条件发生变化时（例如由于输入扰动、分布偏移或外部依赖的变化）必须保持可靠。这使得对此类系统的鲁棒性审计变得十分重要，可用于判断现有证据是否足以支持特定的鲁棒性结论。然而，设计AI鲁棒性审计框架极具挑战性。一个尚未解决的关键问题在于确定此类框架应支持哪些需求；而这些需求目前尚未被系统整合。我们通过“元需求”来填补这一空白：元需求是规定一类审计框架应支持什么的高阶需求。在设计科学研究（Design Science Research）中，文献和领域专家是元需求的常见来源；因此，我们从文献中推导出初始需求集，并与从业者合作进行验证和完善。我们的系统性文献综述从2,890条记录中筛选保留了74条……

    arXiv:2610.14356v1 Announce Type: new  Abstract: AI-enabled systems must remain dependable when the conditions under which they operate change (e.g., due to input perturbations, distribution shifts, or changes in external dependencies). This makes robustness auditing of such systems important for judging whether the available evidence is sufficient to support a defined robustness conclusion. However, designing an AI robustness auditing framework is challenging. A key unresolved issue is determining the requirements such a framework should support; these requirements have not yet been consolidated. We address this gap through meta-requirements: higher-order requirements specifying what a class of auditing frameworks should support. In design science research, literature and domain experts are common sources of meta-requirements; accordingly, we derive the initial set from literature and validate and refine it with practitioners. Our systematic literature review retained 74 of 2,890 reco
    
[^40]: 规范先于生成：一项预注册的、五模型配对评估——关于规范框架对LLM生成代码在货币、时间、幂等性与访问控制任务中的效果

    Specification Before Generation: A Pre-Registered, Five-Model Paired Evaluation of a Specification Frame for LLM-Generated Code in Money, Time, Idempotency, and Access Tasks

    [https://arxiv.org/abs/2609.23270](https://arxiv.org/abs/2609.23270)

    该论文通过预注册的五模型配对实验证明，在提示词前附加一份267词的固定规范框架，能显著改善LLM生成的后端代码在货币算术、时间处理、重试幂等性和访问控制等最关键缺陷类别上的质量。

    

    arXiv:2609.23270v1 公告类型：新 摘要：大型语言模型生成的代码通过安全检查的比率在四年间几乎没有提升。在受监管的后端系统中，最关键的缺陷类别是货币算术、时间处理、重试安全性和访问控制。团队的应对手段是指令文件，然而迄今规模最大的指令文件对照研究却未发现其带来任何收益。本文检验了一个更聚焦的想法：当提示词中携带一份规范——即一个固定的前言，声明结果必须满足哪些条件——时，生成的代码会得到改善。我们预注册了假设、反驳检验、分析代码和一次性生成规则，然后将来自金融、医疗和保险实践的50个真实后端任务，分别通过来自五个厂商体系的五个前沿模型运行，每个任务执行两次：一次为裸提示，一次为在提示前附加一份267词的已填写规范框架。九个基于AST的确定性检查器对输出进行评分。对规范框架一无所知的Bandit安全扫描器对（摘要在此处截断）

    arXiv:2609.23270v1 Announce Type: new  Abstract: Code generated by large language models passes security checks at a rate that has barely moved in four years. In regulated backends, the defect classes that matter most are money arithmetic, time handling, retry safety, and access control. Teams answer with instruction files, yet the largest controlled study of instruction files to date found no benefit. This paper tests a narrower idea: generated code improves when the prompt carries a specification, a fixed preamble stating what must be true of the result. We pre-registered hypotheses, refuters, analysis code, and a one-shot generation rule, then ran 50 realistic backend tasks from finance, healthcare, and insurance practice through five frontier models from five vendor lineages, each task twice: bare, and preceded by a 267-word filled specification frame. Nine deterministic AST-based checkers scored the outputs. The Bandit security scanner, which knows nothing of the frame, scored the
    
[^41]: 大语言模型反编译代码优化中的记忆下限

    A Memorization Floor for LLM Refinement of Decompiled Code

    [https://arxiv.org/abs/2609.17236](https://arxiv.org/abs/2609.17236)

    本文提出“记忆下限”同项内对照方法，证明大语言模型优化反编译代码时的命名恢复效果主要来自模型先验知识而非输入信息本身。

    

    我们引入了“记忆下限”（memorization floor）这一概念：这是一种同项内对照方法，用于区分大语言模型在优化反编译器输出时，有多少是从其输入中恢复的，又有多少是从其先验知识中恢复的。具体做法是：先优化一个函数，然后从一个标识符已被破坏的输入中再次优化它，并测量保留下来的效果。由于比较是在同一项内进行的，语料库难度不会造成干扰；该方法仅需二十次 API 调用。将此方法应用于我们分析计划确定之后才编写的函数——因此任何已发布的模型都不可能记住过它们——它报告了两项发现。恢复效果是真实存在的：优化后的输出比基于其自身输出词汇表构建的臂匹配置换零假设高出 +0.072 到 +0.137。但这种恢复并不依赖于我们所消融的输入：破坏输入的数据流仅使命名增益改变 +0.001（95% 置信区间 [-0.026, +0.026]），而移除类型前缀或打乱名称所造成的改变也不会更多。来自另一厂商的第二个优化器，经预先注册并给定字节级……（原文摘要在此处截断）

    arXiv:2609.17236v1 Announce Type: new  Abstract: We introduce a memorization floor: a within-item control separating what LLM refinement of decompiler output recovers from its input from what it recovers from its prior. Refine a function, then refine it again from an input whose identifiers have been destroyed, and measure what survives. Because the comparison is within-item, corpus difficulty cannot contribute; it costs twenty API calls. Applied to functions written after our analysis plan was committed, so no released model could have memorized them, it reports two things. Recovery is real: refined output sits +0.072 to +0.137 above an arm-matched permutation null built from its own output vocabulary. But it does not depend on the input we ablate: destroying the input's dataflow changes the naming gain by +0.001 (95% CI [-0.026, +0.026]), and removing type prefixes or permuting names changes it by no more. A second refiner from another vendor, registered in advance and given byte-ide
    
[^42]: AgenticRepair：面向智能体漏洞修复的多面程序上下文工程

    AgenticRepair: Multi-Faceted Program Context Engineering for Agentic Vulnerability Repair

    [https://arxiv.org/abs/2607.29422](https://arxiv.org/abs/2607.29422)

    AgenticRepair通过代码结构、运行时执行和提交历史三种程序上下文工程，利用多个专门LLM子智能体协作指导漏洞修复，在SEC-Bench上取得88.7%的严格oracle通过率，远超基线的48.7%。

    

    自动化漏洞修复旨在减少根据漏洞分类报告修补安全缺陷所需的时间和精力。我们研究了三种形式的程序上下文如何支持漏洞诊断和补丁生成：捕获跨文件数据流和内存操作模式的代码结构上下文、揭示崩溃语义和内存来源的运行时执行上下文，以及追踪受影响代码演变过程的提交历史上下文。我们提出了AgenticRepair，这是一个通过多面程序上下文工程整合这些上下文的智能体漏洞修复框架。AgenticRepair协调三个专门的LLM子智能体来构建这些上下文，随后将其提供给专门的修复子智能体以指导补丁合成。在300个SEC-Bench实例上，AgenticRepair实现了88.7%的严格oracle通过率，而同模型的Smolagents基线仅为48.7%。我们的消融实验表明……

    arXiv:2607.29422v2 Announce Type: replace-cross  Abstract: Automated vulnerability repair aims to reduce the time and effort required to patch security flaws from a vulnerability triage report. We investigate how three forms of program context support vulnerability diagnosis and patch generation: code-structure context capturing cross-file data flows and memory operation patterns, runtime-execution context revealing crash semantics and memory origins, and commit-history context tracing how the affected code evolved. We present AgenticRepair, an agentic vulnerability repair framework that integrates these contexts through multi-faceted program context engineering. AgenticRepair orchestrates three specialized LLM subagents to engineer the contexts, which are then provided to a dedicated repair subagent to guide patch synthesis. On 300 SEC-Bench instances, AgenticRepair achieves an 88.7% strict oracle pass rate, compared with 48.7% for the same-model Smolagents baseline. Our ablations sho
    
[^43]: ECLoop：一种面向编码代理的证据条件执行层

    ECLoop: An Evidence-Conditioned Execution Layer for Coding Agents

    [https://arxiv.org/abs/2607.28815](https://arxiv.org/abs/2607.28815)

    ECLoop通过在每次代码编辑或补丁提交前验证代理是否收集了足够证据，来阻止“过早提交”这一失败模式，在SWE-bench Verified上将Pass@1提升4.8-11.8个百分点，且无需模型重训练或修改代理框架。

    

    基于大语言模型（LLM）的编码代理可能会在收集到足够证据之前就贸然提交代码修改，我们将这种失败模式称为“过早提交”。我们提出了ECLoop，一个证据条件执行层，它在允许每次代码编辑或补丁提交继续进行之前，检查代理是否已收集到充分的证据。给定一个问题（issue）和代码仓库，ECLoop会编译出一组证据条件，描述代理在执行每种类型的提交动作前应当验证哪些内容；在代理运行轨迹中跟踪哪些条件已被满足，并拦截任何相关条件尚未满足的提议动作。在SWE-bench Verified的全部500个实例上，跨越两个语言模型和两种代理框架，ECLoop将Pass@1提升了4.8至11.8个百分点，且无需模型重新训练或修改代理框架。受控消融实验证实，ECLoop的三项操作各自提供了互补的收益（原文摘要在此处截断）。

    arXiv:2607.28815v2 Announce Type: replace  Abstract: LLM-based coding agents may commit to code modifications before collecting the evidence needed to support them, a failure mode we term premature commitment. We introduce ECLoop, an evidence-conditioned execution layer that checks whether the agent has gathered sufficient evidence before allowing each code edit or patch submission to proceed. Given an issue and repository, ECLoop compiles a set of evidence conditions describing what the agent should verify before each type of commitment action, tracks which conditions have been satisfied along the runtime agent trajectory, and holds any proposed action whose relevant conditions remain unsatisfied. On all 500 instances of SWE-bench Verified across two language models and two agent scaffolds, ECLoop improves Pass@1 by 4.8-11.8 percentage points without requiring model retraining or scaffold modification. Controlled ablations confirm that each of ECLoop's three operations provides comple
    
[^44]: 失败是一个过程：CLI 编程智能体轨迹剖析

    Failure is a Process: The Anatomy of CLI Coding Agent Trajectories

    [https://arxiv.org/abs/2607.09510](https://arxiv.org/abs/2607.09510)

    该论文首次将 CLI 编程智能体的失败视为一个动态过程而非单点事件，通过大规模分析 3,843 条执行轨迹，系统追踪了错误从产生、发展到最后被放弃纠正的完整演变过程。

    

    大语言模型（LLM）编程智能体越来越多地在终端中自主执行软件工程任务，这使其可靠性日益受到关注。现有的实证研究调查了编程智能体为何失败，但它们大多将失败视为单一事件而非过程，对于失败如何开始、发展以及为何未被纠正缺乏深入洞察。据我们所知，我们首次开展了将 CLI 编程智能体的失败视为过程的大规模实证研究。我们沿着每条失败轨迹追踪三个关键步骤：智能体做出决定性错误的那一步、它放弃纠正该错误之后的那一步，以及该错误首次显现的那一步。我们在 Terminal-Bench 上收集了来自七个前沿模型、跨越三种智能体框架（OpenHands、MiniSWE 和 Terminus2）的 3,843 条执行轨迹，并分析了其中 1,794 条有记录结果的轨迹。

    arXiv:2607.09510v2 Announce Type: replace-cross  Abstract: Large language model (LLM) coding agents increasingly perform software engineering tasks autonomously in a terminal, which makes their reliability a growing concern. Existing empirical studies investigate why coding agents fail, yet they largely treat failure as a single event rather than a process, and provide limited insight into how a failure begins, develops, and is left uncorrected. We present, to our knowledge, the first large-scale empirical study of failure as a process in CLI coding agents. We follow each failure through three steps of its trajectory: the step where the agent makes the decisive error, the step after which it abandons correcting that error, and the step where the error first becomes visible. We collect 3,843 execution trajectories from seven frontier models across three agent scaffolds (OpenHands, MiniSWE, and Terminus2) on Terminal-Bench, and analyze the 1,794 trajectories that have a recorded outcome 
    
[^45]: BenchEvolver：基于解法中心的演化合成前沿基准任务

    BenchEvolver: Frontier Task Synthesis via Solution-Centric Evolution

    [https://arxiv.org/abs/2606.01286](https://arxiv.org/abs/2606.01286)

    提出了以解法为中心的演化框架 BenchEvolver，通过演化参考解法自动将现有编程题目转化为更难、可验证的新基准任务，从而解决前沿大模型导致的基准饱和问题。

    

    arXiv:2606.01286v2 公告类型： replace-cross 摘要：前沿大语言模型的快速进展导致了基准测试的普遍饱和，使得现有数据集难以区分模型能力或提供有效的训练信号。例如，在 LiveCodeBench 上，前沿模型在简单题目上的 Pass@1 准确率超过 99%，在各难度级别上的平均准确率超过 90%。我们提出了 BenchEvolver，一个以解法为中心的演化框架，能够自动将现有编程问题转化为难度显著更高的变体。通过演化参考解法并将任务生成建立在可执行的语义之上，BenchEvolver 实现了多样化、高难度且可验证任务的可扩展构建。将该方法应用于 LiveCodeBench 和 SciCode 后，BenchEvolver 在保持任务有效性和参考解正确性的同时，生成了难度显著更高的任务。我们进一步构建了 LiveCodeBench-Plus 数据集。

    arXiv:2606.01286v2 Announce Type: replace-cross  Abstract: The rapid progress of frontier large language models has led to widespread benchmark saturation, limiting the ability of existing datasets to differentiate model capabilities or provide useful training signal. For instance, on LiveCodeBench, frontier models achieve over \(99\%\) Pass@1 on easy splits and exceed \(90\%\) on average across difficulty levels~\citep{jain2024livecodebench,gpt55,deepseekai2026deepseekv4}. We introduce BenchEvolver, a solution-centric evolutionary framework that automatically transforms existing coding problems into substantially harder variants. By evolving reference solutions and grounding task generation in executable semantics, BenchEvolver enables scalable construction of diverse, challenging, and verifiable tasks. Applied to LiveCodeBench and SciCode, BenchEvolver produces substantially harder tasks while preserving validity and reference correctness. We further curate \textsc{LiveCodeBench-Plus
    
[^46]: GitHub Copilot 与开发者效率：一项观察性剂量-反应分析

    GitHub Copilot and Developer Efficiency: An Observational Dose-Response Analysis

    [https://arxiv.org/abs/2606.00438](https://arxiv.org/abs/2606.00438)

    该研究基于微软 Cloud+AI 部门 16,223 名工程师 43 周的数据，通过工程师固定效应和双向固定效应泊松伪极大似然模型剥离个体差异与高强度工作周的混杂，将效应定义为同等编码时长下的 PR 完成效率，发现 GitHub Copilot 可使工程师多完成 40.5% 的拉取请求。

    

    GitHub Copilot（GHCP）究竟能否提升工程师的生产力，还是说更频繁使用它的工程师本身就与较少使用它的工程师有所不同？即使在同一位工程师内部，重度使用 GHCP 的周是否只是“忙碌周”——即各项事务产出都更多的周？我们利用微软 Cloud+AI 部门 16,223 名软件工程师 43 周的数据来研究这些问题。工程师固定效应通过让每位工程师与自己（而非与他人）进行比较，解决了第一个疑虑，消除了技能、角色和团队中不随时间变化的差异。随后，活跃编码时长与浏览器时长被纳入带有双向固定效应的泊松伪极大似然模型，以应对更棘手的工程师内部混杂因素：GHCP 使用量高的周往往与高强度投入的周重合。这将我们的估计量定义为一种效率效应：在相同编码时长水平下完成更多的拉取请求。据估计，工程师能够多完成 40.5% 的 PR。

    arXiv:2606.00438v2 Announce Type: replace  Abstract: Does GitHub Copilot (GHCP) make engineers more productive, or do the engineers who use it more differ from those who use it less? And even within a single engineer, are GHCP-heavy weeks just busy weeks in which more of everything gets done? We study these questions using 43 weeks of data from 16,223 software engineers across Microsoft's Cloud+AI organization. Engineer fixed effects address the first concern by comparing each engineer against themselves rather than against other engineers, eliminating time-invariant differences in skill, role, and team. Active coding time and browser time then enter a Poisson Pseudo-Maximum Likelihood model with two-way fixed effects to address the harder, within-engineer confound: that GHCP-heavy weeks coincide with high-effort weeks. This defines our estimand as an efficiency effect: more pull requests completed at equivalent levels of coding time. Engineers are estimated to complete 40.5% more PRs 
    
[^47]: CAFD：基于视觉语言模型的概念感知深度神经网络故障检测

    CAFD: Concept-Aware DNN Fault Detection using VLMs

    [https://arxiv.org/abs/2605.24008](https://arxiv.org/abs/2605.24008)

    CAFD 提出了一种基于学习的 DNN 故障检测方法，通过整合模型输出信号、距离特征以及利用视觉语言模型提取的新颖“概念失败率”（CFR）语义特征，在保持计算效率的同时实现了更优的故障检测性能。

    

    深度神经网络（DNN）的故障检测近年来受到越来越多的关注。虽然更先进的混合方法通过结合多种信息源超越了早期技术，但它们通常会产生大量的计算开销，限制了在真实场景中的可扩展性和实用性。在本文中，我们提出了概念感知故障检测，这是一种基于学习的方法，通过有效整合多种信息源，在保持实用效率的同时实现了卓越的故障检测性能。具体而言，CAFD 使用一组精心挑选的信息丰富的特征进行训练，包括源自 DNN 输出的基于模型的信号、基于距离的特征，以及一种名为概念失败率的新颖的基于概念的特征。CFR 利用视觉语言模型从图像中提取文本概念，从而捕捉输入的语义特征……（摘要原文在此处被截断）

    arXiv:2605.24008v2 Announce Type: replace  Abstract: Fault detection for Deep Neural Networks (DNNs) has received increasing attention in recent years. While more advanced hybrid approaches combine multiple sources of information and outperform earlier techniques, they often incur substantial computational overhead, limiting scalability and practicality in real-world settings. In this paper, we introduce Concept-Aware Fault Detection (CAFD), a learning-based approach that achieves superior fault detection performance by effectively integrating multiple information sources while maintaining practical efficiency. Specifically, CAFD is trained using a carefully selected set of informative features, including model-based signals derived from the DNN's outputs, distance-based features, and a novel concept-based feature named Concept Failure Ratio (CFR). CFR captures the semantic characteristics of inputs by leveraging Vision-Language Models (VLMs) to extract textual concepts from images and
    
[^48]: VertAX：一个用于学习上皮组织力学的可微分顶点模型

    VertAX: a differentiable vertex model for learning epithelial tissue mechanics

    [https://arxiv.org/abs/2604.06896](https://arxiv.org/abs/2604.06896)

    提出了基于JAX的可微分顶点模型框架VertAX，将上皮组织力学的正向模拟、参数推断和逆向设计统一于双层优化中，并系统比较了三种通过力学平衡求导的策略。

    

    上皮组织通过细胞间的局部力学相互作用进行重塑，这一过程可以被顶点模型很好地捕捉。然而，顶点模型的众多参数使得从数据中进行推断以及设计目标行为变得具有挑战性。我们提出了VertAX，这是一个基于JAX的可微分框架，它在双层优化中统一了正向模拟、参数推断和逆向设计，并支持用户自定义的能量函数和代价函数。我们对三种通过力学平衡进行求导的策略（自动微分、隐式微分和平衡传播）进行了基准测试，发现它们通常能同样好地恢复参数，主要差异在于计算成本。参数推断可能受到力学平衡的限制，因为力学平衡会放大微小的几何误差，这一效应可以通过截断弛豫或Hessian加权的代价函数来补偿。我们展示了VertAX在从显微图像中进行力推断以及逆向设计方面的潜力。

    arXiv:2604.06896v2 Announce Type: replace  Abstract: Epithelial tissues reshape through local mechanical interactions among cells, a process well captured by vertex models. However, their many parameters make inference from data and design of target behaviors challenging. We introduce VertAX, a differentiable JAX-based framework that unifies forward simulation, parameter inference and inverse design within bilevel optimization, with user-defined energies and costs. We benchmark three strategies for differentiating through mechanical equilibrium (automatic differentiation, implicit differentiation and equilibrium propagation) and find that they generally recover parameters equally well and differ mainly in computational cost. Parameter inference can be limited by mechanical equilibrium, which amplifies small geometric errors, an effect compensated by truncated relaxations or Hessian-weighted costs. We demonstrate VertAX's potential on force inference from microscopy images and on the in
    
[^49]: 结构生物信息学及更广泛领域中自动生成图形用户界面与插件的统一跨平台框架

    A Unified, Cross-Platform Framework for Automatic GUI and Plugin Generation in Structural Bioinformatics and Beyond

    [https://arxiv.org/abs/2602.16047](https://arxiv.org/abs/2602.16047)

    该论文提出了一套基于MVP模式的三阶段自动化工作流程，能够为命令行程序自动生成跨平台的图形用户界面与插件，在手动完成插件设计后即可实现后续步骤全自动化，显著降低复杂交互式应用的开发工作量。

    

    我们提出了一套工作流程及配套工具包，用于自动化地为通过命令行界面运行的程序创建图形用户界面（GUI）。该工作流程包含三个阶段：（步骤1）插件设计，（步骤2）GUI的形式化（平台无关）规范描述，（步骤3）针对目标平台的插件代码生成。我们的架构与“模型—视图—表示器”模式保持一致：步骤一和步骤二构建模型与视图描述，而步骤三实现表示器层，该层负责绑定输入、调用命令行程序并更新输出。一旦步骤一（手动）完成，步骤二和步骤三即可完全自动化。解耦的MVP设计以及针对特定平台的生成器模块，使逻辑得以复用、具备跨生态系统的可移植性，并显著降低了复杂交互式应用程序的工程开发成本。我们主要使用该工作流程来生成……（原文摘要在此处截断）

    arXiv:2602.16047v2 Announce Type: replace-cross  Abstract: We present a workflow and associated toolkit to automate the creation of graphical user interfaces (GUI) for executables run from command line interfaces (CLI). The workflow consists of three phases, namely (Step 1) the plugin design, (Step 2) the formal (platform independent) specification of the GUI, and (Step 3) the plugin code generation for the targeted platforms. Our architecture is aligned with the Model--View--Presenter (MVP) pattern: steps one and two build the Model and View descriptions, while step three implements the Presenter layer that binds inputs, invokes the CLI, and updates outputs. Once Step one has been (manually) completed, steps two and three are fully automated. The decoupled MVP design and platform-specific generator modules enable reuse of logic, portability across ecosystems, and significant reductions in engineering effort for complex interactive applications.   We primarily use our workflow to gener
    
[^50]: 自愈软件系统：来自自然的启示，由人工智能驱动

    Self-Healing Software Systems: Lessons from Nature, Powered by AI

    [https://arxiv.org/abs/2504.20093](https://arxiv.org/abs/2504.20093)

    该论文提出了一种受生物自愈机制启发的AI驱动自愈软件框架，将可观测性工具作为感官输入、AI模型作为认知核心、自愈代理执行针对性的代码与测试修复，以减少停机时间、加速调试并增强软件弹性。

    

    随着现代软件系统的复杂性和规模不断增长，其自主检测、诊断故障并从中恢复的能力变得日益重要。本文从生物自愈机制中汲取灵感——人体检测损伤、向大脑发出信号并激活针对性恢复——探讨了由人工智能驱动的自愈软件概念。我们提出了一种模拟这一生物模型的新颖框架：系统可观测性工具充当感官输入，AI模型作为诊断和修复的认知核心，自愈代理则应用针对性的代码和测试修改。通过结合日志分析、静态代码检查以及AI驱动的补丁或测试更新生成，我们的方法旨在减少停机时间、加速调试并增强软件弹性。我们通过案例研究和模拟评估了该模型的有效性，并将其与传统方法进行了比较。

    arXiv:2504.20093v2 Announce Type: replace-cross  Abstract: As modern software systems grow in complexity and scale, their ability to autonomously detect, diagnose, and recover from failures becomes increasingly vital. Drawing inspiration from biological healing - where the human body detects damage, signals the brain, and activates targeted recovery - this paper explores the concept of self-healing software driven by artificial intelligence. We propose a novel framework that mimics this biological model system observability tools serve as sensory inputs, AI models function as the cognitive core for diagnosis and repair, and healing agents apply targeted code and test modifications. By combining log analysis, static code inspection, and AI-driven generation of patches or test updates, our approach aims to reduce downtime, accelerate debugging, and enhance software resilience. We evaluate the effectiveness of this model through case studies and simulations, comparing it against tradition
    

