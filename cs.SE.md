# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [How AI Agents Refactor, and How We Perceive It](https://arxiv.org/abs/2612.17282) | 该论文通过分析11,345个重构相关的GitHub PR，从文档、意图、操作和审查影响四个维度系统对比了人类开发者与五种主流AI编码智能体（Codex、Devin、Copilot、Cursor、Claude Code）的重构实践差异。 |
| [^2] | [AgentOpt v0.2 Technical Report: Cost-Efficient Multi-Objective Client-Side Optimization for LLM Agent Systems](https://arxiv.org/abs/2612.17228) | AgentOpt v0.2提出成本耦合Gittins（CC-Gittins）算法，利用评估成本与部署成本之间的耦合关系实现任务质量与部署成本的多目标帕累托优化，以低成本高效地为LLM智能体系统各角色选择最优模型配置。 |
| [^3] | [Does One Question Suffice? Single-Turn Clarification for Underspecified Code Generation](https://arxiv.org/abs/2612.17115) | 该论文发现仅让用户在合理行为间选择的澄清提问可能遗留错误假设，而通过“回读”方式描述草稿程序行为并邀请用户纠正，在与GPT-4.1-mini的配对比较中将轮次折减成功率最多提升了11.25分。 |
| [^4] | [From Vibe-Coding to Verified-Coding: A Case Study in Human-Architected, AI-Assisted, Human-Audited Verification of MoE-Inference Support in nano-vLLM](https://arxiv.org/abs/2612.16993) | 该论文提出了一种“人类架构、AI辅助、人类审计”的分工式代码验证工作流，并在为nano-vLLM添加Qwen3-30B-A3B混合专家模型推理支持的案例中，利用AI起草、Verus机器检查、人类审计的Verus合约验证了九个子组件的正确性。 |
| [^5] | [Reliability Must Be A Protocol-Level Requirement of the Agentic Web](https://arxiv.org/abs/2612.16953) | 该论文指出可靠性必须成为智能体网络的协议级要求，并提出了基于持久上下文句柄、结构化错误信号和确定性任务边界三个原语的智能体契约协议（ACP），以防止智能体在收到通过传输层验证但语义损坏的工具响应后做出虚假承诺。 |
| [^6] | [Software Process Meta Models: An Extended Analysis on Relevance and Tool Support](https://arxiv.org/abs/2612.16819) | 本文通过系统性映射研究与文献综述发现，软件过程元模型领域已趋于固化，仅SPEM和V-Modell XT仍获得更新与工具支持，而BPMN已在很大程度上取代传统元模型，成为过程建模、记录和执行的新标准方法。 |
| [^7] | [An Industry Experience on Exploring Attack Scenario Generation for Automotive Ethernet: Focus on DoIP](https://arxiv.org/abs/2612.16775) | 该论文提出了基于硬件在环（HiL）环境为汽车以太网DoIP协议生成合成攻击数据的方法，以解决真实车辆测试受限导致的攻击数据稀缺问题，从而支持机器学习入侵检测系统的训练。 |
| [^8] | [NiCoRec: Numeric Inter-Model Consistency Recovery via Semantics-Preserving Planning](https://arxiv.org/abs/2612.16696) | 该论文提出 NiCoRec 框架，将受工具一致性规则影响的跨模型数值一致性修复问题编码为标准数值规划任务，并证明在忠实编码且规则执行顺序无关的条件下，规划方案与有效修复一一对应，且最廉价规划对应最廉价修复。 |
| [^9] | [UNAGI: An Operational Framework for Measuring Developer Performance in Agentic Coding](https://arxiv.org/abs/2612.16094) | UNAGI是一个将正式度量方法学与可配置实验工具相结合的可操作框架，用于在明确工作情境下全面度量智能体编程中开发者的绩效，同时涵盖功能进展、自我感知负荷与并发工作追踪等多个维度。 |
| [^10] | [Rethinking Mutation Testing When the Natural Language Specification Is the Program](https://arxiv.org/abs/2612.16085) | 该论文提出SpecMut方法，通过向自然语言规范注入变异并重新生成代码来评估测试质量，发现现有基准测试虽然与规范条款高度关联（GR达92.0%），但规范覆盖率（SC）仅为39.4%，揭示了测试未能充分覆盖规范所声明的条款。 |
| [^11] | [GitHubAD: A Full-History Test Collection for Tracing Vulnerabilities to Their Fixing Commits](https://arxiv.org/abs/2612.16034) | GitHubAD是一个冻结了8,401个CVE所涉2,816个仓库完整提交历史的测试集，为漏洞修复提交追踪任务提供了无需克隆仓库即可复现和比较方法的统一评测基准。 |
| [^12] | [FerroLens: Detecting Flawed Safety Comments and Resulting Soundness Bugs in Rust-for-Linux](https://arxiv.org/abs/2612.15912) | 本文提出了 FerroLens 工具，用于自动检测 Rust-for-Linux 中有缺陷的安全注释及其由此引发的健全性漏洞。 |
| [^13] | [Rebuilding an Enterprise Software Development Lifecycle Around Coding Agents: An Industrial Experience Report from the London Specialty Insurance Market](https://arxiv.org/abs/2612.15607) | 该论文报告了伦敦专业保险市场的一个工业项目实践，团队利用LLM编码智能体将传统基于Scrum的估算驱动软件开发流程重构为持续的智能体辅助生命周期，创新性地提出角色专门化智能体、“可执行发现”流水线以及以拉动式流程取代估算与冲刺规划等新方法。 |
| [^14] | [Silent Degeneracy in Agent-Based Models: How Compensating Defects Produce Plausible Simulation Results](https://arxiv.org/abs/2612.15494) | 论文提出“隐性退化”概念——代码缺陷可产生貌似合理但实为实现伪影的仿真输出——并通过企业定价模型的六个实例和七项诊断检查证明：输出检查无法可靠检测此类缺陷，且在补偿性缺陷维持的模型中修复单个缺陷反而会使输出恶化。 |
| [^15] | [Coding2Anything](https://arxiv.org/abs/2612.11844) | 本文提出"Coding2Anything"这一统一生产范式，将代码视为生成与控制的接口，并系统综述了七个领域中的代表性系统、方法与基准，分析生成代码的控制对象、执行方式与结果评估机制。 |
| [^16] | [ADAGE: Automated Discovery of Auto-Bidding via Blueprint Graph Evolution with a Wiki Knowledge Base](https://arxiv.org/abs/2612.10949) | 该论文提出ADAGE，首次将LLM驱动的算法发现端到端应用于自动出价领域，以蓝图图（元设计与计算图的结合）作为演化候选在图层面进行修改，并利用维基知识库系统化组织与复用搜索经验，从而实现自动出价算法的自动化发现。 |
| [^17] | [NL2Repo-Pro: Benchmarking Multilingual Production-Scale Library Development Feature by Feature](https://arxiv.org/abs/2611.38050) | NL2Repo-Pro提出了一个包含150个任务的新基准，要求编程智能体依据按依赖层次组织的自然语言文档，从零构建横跨五种语言、约7.4万行代码的生产级库，并用原始仓库的测试逐特性评估交付质量。 |
| [^18] | [DVBench: End-to-End Benchmark for Real-World UVM Design Verification Agents](https://arxiv.org/abs/2611.25066) | 本文提出了首个面向真实世界UVM设计验证智能体的端到端基准测试DVBench，包含涵盖9个功能领域和5个难度级别的95个任务，要求智能体独立完成完整的验证工作流程，并通过编译、覆盖率和错误检测等多个维度综合评估。 |
| [^19] | [Probing agent overeagerness in realistic settings with continuation audits](https://arxiv.org/abs/2611.24491) | 本文提出“延续审计”方法，以真实编程智能体会话记录的前缀为起点引导审计者沿轨迹延续至预设目标行为，从而在真实场景中探测智能体的过度积极行为，并规避了模型识别合成测试环境的问题。 |
| [^20] | [When Constraints Backfire: Alignment and Incompleteness Bias in Code Generation](https://arxiv.org/abs/2606.21619) | 该论文提出三语言“对齐性”新框架并识别出“不完备性偏差”，证明当约束器不完备时，无约束解码在代码生成的功能正确性上反而显著优于受约束解码。 |
| [^21] | [How Do AI Agents Spend Your Money? Analyzing and Predicting Token Consumption in Agentic Coding Tasks](https://arxiv.org/abs/2604.22750) | 本文首次系统研究了智能体编程任务中的token消耗模式，发现智能体任务消耗的token比代码推理和对话任务高出1000倍且以输入token为主要成本来源、使用量波动极大，并进一步评估了大模型在任务执行前预测自身token成本的能力。 |

# 详细

[^1]: AI智能体如何进行代码重构，以及我们如何看待它

    How AI Agents Refactor, and How We Perceive It

    [https://arxiv.org/abs/2612.17282](https://arxiv.org/abs/2612.17282)

    该论文通过分析11,345个重构相关的GitHub PR，从文档、意图、操作和审查影响四个维度系统对比了人类开发者与五种主流AI编码智能体（Codex、Devin、Copilot、Cursor、Claude Code）的重构实践差异。

    

    人工智能（AI）编码智能体正迅速崛起，并越来越多地被应用于各种软件工程任务中。随着AI辅助重构工具日益深入地融入开发工作流程，人们对开发者在GitHub拉取请求（PR）中与这些智能体交互时如何表达重构需求，以及AI智能体如何处理和响应此类重构相关PR的理解仍然有限。研究目标：为填补这一空白，我们旨在从做什么（文档）、为什么（意图）、怎么做（重构操作），以及最终影响（审查工作量）四个维度理解人类与AI智能体PR中重构的实践。研究方法：本文调查了由人类开发者和五种广泛使用的AI智能体（包括OpenAI Codex、Devin、GitHub Copilot、Cursor和Claude Code）创建的PR，分析了来自AIDev数据集的11,345个重构相关PR。我们的方法包括……（原文摘要在此处截断）

    arXiv:2612.17282v1 Announce Type: new  Abstract: Artificial intelligence (AI) coding agents are rapidly gaining traction and are increasingly employed across a wide range of software engineering tasks. As AI-assisted refactoring tools become more integrated into development workflows, there remains a limited understanding of how devel- opers articulate their refactoring needs when interacting with these agents in GitHub pull requests (PRs), as well as how AI agents process and respond to such refactoring-related PRs. Aims. To address this gap, our objective is to understand the practice of refactoring in human and AI agent PRs, from what (documentation), why (intent), how (refactoring operation), and finally impact (review effort). Method. This paper investigates PRs created by human developers and five widely-used AI agents, includ- ing OpenAI Codex, Devin, GitHub Copilot, Cursor, and Claude Code, analyzing 11,345 refactoring-related PRs derived from the AIDev dataset. Our method invo
    
[^2]: AgentOpt v0.2 技术报告：面向LLM智能体系统的低成本高效多目标客户端优化

    AgentOpt v0.2 Technical Report: Cost-Efficient Multi-Objective Client-Side Optimization for LLM Agent Systems

    [https://arxiv.org/abs/2612.17228](https://arxiv.org/abs/2612.17228)

    AgentOpt v0.2提出成本耦合Gittins（CC-Gittins）算法，利用评估成本与部署成本之间的耦合关系实现任务质量与部署成本的多目标帕累托优化，以低成本高效地为LLM智能体系统各角色选择最优模型配置。

    

    arXiv:2612.17228v1 公告类型：cross 摘要：为LLM工作流中的每个角色选择模型，需要在任务质量和部署成本两个方面比较完整的模型分配方案。随着角色数量和候选模型数量的增长，逐一评估每种分配方案变得成本高昂。AgentOpt是一个与框架无关的软件包，用于评估和选择LLM智能体配置，它在评估候选模型分配方案的同时跟踪模型使用情况、成本和延迟。在v0.1单目标搜索的基础上，v0.2增加了基于任务质量和部署成本的帕累托推荐。实现这些推荐的核心算法——成本耦合Gittins（CC-Gittins），利用评估成本与部署成本之间的耦合关系来决定接下来评估哪些分配方案。交互式界面使开发者能够跟踪搜索过程，并在选择符合其部署预算的配置之前查看推荐的配置方案。我们的配套研究通过离线回放评估了CC-Gittins……

    arXiv:2612.17228v1 Announce Type: cross  Abstract: Choosing a model for each role in an LLM workflow requires comparing complete assignments on task quality and deployment cost. Evaluating every assignment becomes expensive as the number of roles and candidate models grows.   AgentOpt is a framework-agnostic software package for evaluating and selecting LLM agent configurations. It tracks model usage, cost, and latency while evaluating candidate model assignments. Building on the single-objective search in v0.1, v0.2 adds Pareto recommendations over task quality and deployment cost. The core algorithm for these recommendations, Cost-Coupled Gittins (CC-Gittins), uses the coupling between evaluation and deployment costs to decide which assignments to evaluate next. An interactive interface lets developers follow the search and inspect the recommended configurations before choosing one that fits their deployment budget.   Our companion study evaluated CC-Gittins through offline replay on
    
[^3]: 一个问题就够了吗？面向欠明确代码生成的单轮澄清

    Does One Question Suffice? Single-Turn Clarification for Underspecified Code Generation

    [https://arxiv.org/abs/2612.17115](https://arxiv.org/abs/2612.17115)

    该论文发现仅让用户在合理行为间选择的澄清提问可能遗留错误假设，而通过“回读”方式描述草稿程序行为并邀请用户纠正，在与GPT-4.1-mini的配对比较中将轮次折减成功率最多提升了11.25分。

    

    自然语言提示可能使程序的行为存在多种解释。如果代码模型可以向用户提出一个问题来澄清该行为，它应该问什么？在2027年国际软件工程会议（ICSE）的澄清挑战赛中，我们的初始系统InfoGain会让模拟用户在几种合理的行为之间做出选择。失败的测试和澄清交互表明，即使用户回答了问题，代码中仍可能残留错误的假设。借鉴另外两个参赛作品，我们尝试了“回读”（read-back）方法，即描述草稿程序的行为并邀请用户进行纠正。在HumanEval风格的验证任务上，当提示提供了函数签名（名称和参数）时，其中一个版本将修订后的编码指令与回读相结合。在与GPT-4.1-mini的两组配对比较中，该方法在轮次折减成功率（TDS，即对通过测试的解按每次澄清交互进行折减……）上分别比初始系统高出11.25分和8.51分。

    arXiv:2612.17115v1 Announce Type: new  Abstract: A natural-language prompt can leave the behavior of a program open to interpretation. If a code model can ask the user one question to clarify that behavior, what should it ask? In the Clarification Challenge at the 2027 International Conference on Software Engineering (ICSE), our initial system, InfoGain, asked a simulated user to choose between plausible behaviors. Failed tests and clarification exchanges showed that answering the question could leave a mistaken assumption in the code. Drawing on two other entries, we tried read-back, describing the draft's behavior and inviting a correction. On HumanEval-style validation tasks, one version combined revised coding instructions with read-back when the prompt supplied a function signature (name and parameters). In two paired comparisons with GPT-4.1-mini, it outscored the initial system by 11.25 and 8.51 points in turn-discounted success (TDS), which discounts passing solutions for each 
    
[^4]: 从“氛围编码”到“验证编码”：在nano-vLLM中实现MoE推理支持的“人类架构、AI辅助、人类审计”验证案例研究

    From Vibe-Coding to Verified-Coding: A Case Study in Human-Architected, AI-Assisted, Human-Audited Verification of MoE-Inference Support in nano-vLLM

    [https://arxiv.org/abs/2612.16993](https://arxiv.org/abs/2612.16993)

    该论文提出了一种“人类架构、AI辅助、人类审计”的分工式代码验证工作流，并在为nano-vLLM添加Qwen3-30B-A3B混合专家模型推理支持的案例中，利用AI起草、Verus机器检查、人类审计的Verus合约验证了九个子组件的正确性。

    

    AI4Code模型已使“氛围编码”成为常态，然而AI生成代码的正确性仍依赖于测试而非验证。随着智能体逐渐能够低成本地起草证明，一种新的分工模式应运而生：领域专家负责设计系统架构并陈述每个子组件的属性，AI智能体起草证明，人类专家依据组合定理对证明进行审计，最后由智能体端到端地组装经过验证的组件。我们在一个存量改造的案例研究中实例化了这一工作流程：为教学性质的vLLM分支nano-vLLM添加Qwen3-30B-A3B混合专家模型推理支持，这需要组合分组查询注意力（GQA）、张量并行（TP）、专家并行（EP）与数据并行（DP），以及一个融合MoE的Triton内核。（1）一套经过验证的微基准测试套件：包含九个手工实现的子组件，每个组件均配有AI起草的Verus合约，明确指定形状、数据类型以及路由/分片不变量，经Verus机器检查并由人类依据组合定理再次审计。

    arXiv:2612.16993v1 Announce Type: new  Abstract: AI4Code models have made "vibe-coding" routine, yet the correctness of AI-generated code still rests on testing, not verification. As agents grow able to draft proofs cheaply, a division of labor emerges: a domain expert architects the system and states each subcomponent's properties, an AI agent drafts the proofs, a human expert audits them against a composition theorem, and an agent assembles the verified components end-to-end. We instantiate this workflow in a brown-field case study of adding Qwen3-30B-A3B Mixture-of-Experts (MoE) inference to nano-vLLM, a pedagogical vLLM fork, which requires composing grouped-query attention (GQA), tensor (TP), expert (EP), and data (DP) parallelism, and a fused-MoE Triton kernel.   (1) A verified microbenchmark suite: nine hand-implemented subcomponents, each with an AI-drafted Verus contract specifying shape, dtype, and routing/sharding invariants, machine-checked by Verus and human-audited agains
    
[^5]: 可靠性必须是智能体网络的协议级要求

    Reliability Must Be A Protocol-Level Requirement of the Agentic Web

    [https://arxiv.org/abs/2612.16953](https://arxiv.org/abs/2612.16953)

    该论文指出可靠性必须成为智能体网络的协议级要求，并提出了基于持久上下文句柄、结构化错误信号和确定性任务边界三个原语的智能体契约协议（ACP），以防止智能体在收到通过传输层验证但语义损坏的工具响应后做出虚假承诺。

    

    可靠性是智能体网络的核心需求，但目前尚未得到满足。智能体网络是由大语言模型驱动的智能体通过MCP和A2A等标准化API进行协调的新兴生态系统。当前主流的智能体通信协议采用无状态的请求-响应交互模型，无法防止“虚假承诺”现象：即智能体在接收到语义上已损坏、但完整通过了传输层验证的工具响应后，仍然自信地提交错误答案。由于这种语义损坏对协议本身是不可见的，因此输出验证必须独立于模型智能来进行。为了探究会话层设计能否弥补这一缺口，我们实现了智能体契约协议（Agent Contract Protocol, ACP），这是一个基于三个原语构建的概念验证协议：持久上下文句柄、结构化错误信号和确定性任务边界。我们在四个已发表的基准测试上对ACP与MCP进行了评估：APPS（代码生成）、InterCode-S……

    arXiv:2612.16953v1 Announce Type: new  Abstract: Reliability is a core but currently unsatisfied requirement of the Agentic Web, the emerging ecosystem of LLM-powered agents coordinating via standardized APIs such as MCP and A2A. Prevailing agent communication protocols adopt stateless, request-response interaction models that cannot prevent false commitments: cases where an agent confidently commits an incorrect answer after receiving a semantically corrupted tool response that passes transport-layer validation intact. Because such corruption is invisible to the protocol, output verification is required independently of model intelligence. To examine whether a session-layer design can address this gap, we implement the Agent Contract Protocol (ACP), a proof-of-concept protocol built on three primitives: persistent context handles, structured error signaling, and deterministic task bounds. We evaluate ACP against MCP across four published benchmarks: APPS (code generation), InterCode-S
    
[^6]: 软件过程元模型：关于相关性与工具支持的扩展分析

    Software Process Meta Models: An Extended Analysis on Relevance and Tool Support

    [https://arxiv.org/abs/2612.16819](https://arxiv.org/abs/2612.16819)

    本文通过系统性映射研究与文献综述发现，软件过程元模型领域已趋于固化，仅SPEM和V-Modell XT仍获得更新与工具支持，而BPMN已在很大程度上取代传统元模型，成为过程建模、记录和执行的新标准方法。

    

    软件过程元模型是对软件和系统开发过程进行建模、组织和文档化的手段。然而，鉴于最近的发展，这些元模型的演变情况以及它们是否反映了软件开发方式的变化尚不明确。本文开展了一项结合系统性映射研究与系统性文献综述的研究，以捕捉软件过程元模型和过程语言的最新进展。在104篇关于该主题的出版物中，有53篇明确涉及软件过程元模型。对这些论文的综述表明，软件过程元模型领域已经趋于固化，只有SPEM元模型和德国的V-Modell XT仍获得更新和工具支持。然而，在很大程度上，BPMN似乎已经取代了真正的软件过程元模型，成为对过程进行建模、记录和执行的新标准方法。全景显示了许多……

    arXiv:2612.16819v1 Announce Type: new  Abstract: Software process meta models are means to model, organize, and document software and system development processes. However, in the light of recent developments, the evolution of such meta models and if these reflect the changes in the ways software is developed is unclear. This paper presents a combined systematic mapping study and systematic literature review to capture the state-of-the-art in software process meta models and process languages. From 104 publications on the general topic, 53 explicitly deal with software process meta models. The review of these papers reveals that the field of software process meta models has consolidated and that only the SPEM meta model and the German V-Modell XT receive updates and tool support. However, to a large extent, BPMN seems to have replaced the real software process meta models and became the new standard approach for modeling, documenting, and executing processes. The big picture shows nume
    
[^7]: 汽车以太网攻击场景生成探索的工业实践经验：聚焦DoIP协议

    An Industry Experience on Exploring Attack Scenario Generation for Automotive Ethernet: Focus on DoIP

    [https://arxiv.org/abs/2612.16775](https://arxiv.org/abs/2612.16775)

    该论文提出了基于硬件在环（HiL）环境为汽车以太网DoIP协议生成合成攻击数据的方法，以解决真实车辆测试受限导致的攻击数据稀缺问题，从而支持机器学习入侵检测系统的训练。

    

    联网汽车的增长催生了对车载网络安全解决方案的迫切需求，尤其是入侵检测（IDS）与响应系统，以应对不断演变的威胁态势。随着攻击技术日益复杂，基于机器学习（ML）的自适应机制对于检测当前和新兴威胁变得至关重要。然而，安全性、成本和伦理方面的约束限制了在真实车辆上测试多样化攻击场景的可行性，导致代表性攻击数据的匮乏。为应对这一挑战，我们提出了一种在汽车以太网中为基于IP的诊断协议生成合成攻击数据的方法。通过受控的硬件在环（HiL）实验环境，我们模拟了代表性的车载攻击场景，并捕获了反映协议行为、载荷结构以及对抗模式的良性流量与恶意流量。除了数据生成之外，我们还评估了（注：摘要在此处被截断）

    arXiv:2612.16775v1 Announce Type: cross  Abstract: The growth of connected vehicles creates a pressing need for in-vehicle cybersecurity solutions, particularly intrusion detection (IDS) and response systems, to address the evolving threat landscape. As attack techniques become more sophisticated, adaptive machine learning (ML)-based mechanisms are essential for detecting current and emerging threats. However, safety, cost, and ethical constraints limit the feasibility of testing diverse attack scenarios on real vehicles, which leads to a scarcity of representative attack data. To address this challenge, we present an approach for generating synthetic attack data for Diagnostics over IP (DoIP) in Automotive Ethernet networks. Using a controlled Hardware-in-the-Loop (HiL) setup, we simulate representative on-board attack scenarios and capture both benign and malicious traffic that reflects protocol behavior, payload structures, and adversarial patterns. Beyond data generation, we assess
    
[^8]: NiCoRec：通过语义保持规划实现数值型模型间一致性恢复

    NiCoRec: Numeric Inter-Model Consistency Recovery via Semantics-Preserving Planning

    [https://arxiv.org/abs/2612.16696](https://arxiv.org/abs/2612.16696)

    该论文提出 NiCoRec 框架，将受工具一致性规则影响的跨模型数值一致性修复问题编码为标准数值规划任务，并证明在忠实编码且规则执行顺序无关的条件下，规划方案与有效修复一一对应，且最廉价规划对应最廉价修复。

    

    软件系统通常由多个模型来描述，这些模型保存在不同的工具中，且必须保持一致，例如，卫星系统设计模型中的总质量不得超过其需求模型中规定的上限。被破坏的约束需要进行修复：即一小段能够恢复该约束的模型操作序列。然而，每次操作之后，各工具会运行自身的一致性规则，这些规则可能会改变正在被修复的值。我们将这种规则约束下的修复编码为标准数值规划器的任务，由规划器来决定修复方案。我们证明：如果编码是忠实的，且规则的执行顺序无关紧要，那么规划方案恰好就是有效的修复方案，最廉价的规划方案给出最廉价的修复，而没有规划方案的任务也不存在修复。NiCoRec 通过手写适配器或大语言模型（LLM）读取模型文件，使用确定性编码器或 LLM 编码器生成规划任务，并重放每一个……（摘要在此处截断）

    arXiv:2612.16696v1 Announce Type: cross  Abstract: Software systems are often described by several models, kept in different tools, that must stay consistent, for example, the total mass in a satellite system's design model must not exceed the bound in its requirements model. A broken constraint needs a repair: a short sequence of model operations that restores it. After each operation, however, the tools run their own consistency rules, which can change the values being repaired. We encode repair under these rules as a task for a standard numeric planner, so that the planner decides the repair. We prove that, if the encoding is faithful and the rules' execution order does not matter, the plans are exactly the valid repairs, the cheapest plan gives the cheapest repair, and a task without a plan has no repair. NiCoRec reads the model files with hand-written adapters or a large language model (LLM), writes the planning task with a deterministic encoder or LLM encoders, and replays every 
    
[^9]: UNAGI：一个用于度量智能体编程中开发者绩效的可操作框架

    UNAGI: An Operational Framework for Measuring Developer Performance in Agentic Coding

    [https://arxiv.org/abs/2612.16094](https://arxiv.org/abs/2612.16094)

    UNAGI是一个将正式度量方法学与可配置实验工具相结合的可操作框架，用于在明确工作情境下全面度量智能体编程中开发者的绩效，同时涵盖功能进展、自我感知负荷与并发工作追踪等多个维度。

    

    评估智能体软件工程需要衡量工程师如何设定目标、协调智能体以及验证结果，而不仅仅是智能体所生成的代码。功能性进展、感知工作负荷以及对并发工作的追踪描述了绩效的不同方面。我们提出了UNAGI，一个在明确指定的工作情境下研究智能体编程中开发者绩效的可操作框架。该框架将正式的度量方法学与可配置的实验工具相结合。该方学定义了观测单元、情境变量、可执行的进展标准，以及自我评估绩效与观测绩效之间的比较。该工具提供了任务包、并发智能体工作区、顺序的经测试验证的里程碑、事件日志记录以及用于自我评估的问卷。我们通过一项24名参与者的实验展示了UNAGI，该实验比较了开发者感知的可持续工作负荷与其（原文摘要在此处截断）

    arXiv:2612.16094v1 Announce Type: new  Abstract: Evaluating agentic software engineering requires measuring how engineers specify goals, coordinate agents, and verify results, not just the code an agent generates. Functional progress, perceived effort, and tracking concurrent work describe different aspects of performance. We present UNAGI, an operational framework for studying developer performance in agentic coding across explicitly specified work contexts. The framework combines a formal measurement methodology with a configurable experimentation tooling. The methodology defines the unit of observation, context variables, executable progress criteria, and comparisons between self-assessed and observed performance. The tooling provides task bundles, concurrent agent workspaces, sequential test-verified milestones, event logging, and questionnaires for self-assessment. We demonstrate UNAGI in a 24-participant experiment comparing developers' perceived sustainable workload with their t
    
[^10]: 当自然语言规范即程序时对变异测试的重新思考

    Rethinking Mutation Testing When the Natural Language Specification Is the Program

    [https://arxiv.org/abs/2612.16085](https://arxiv.org/abs/2612.16085)

    该论文提出SpecMut方法，通过向自然语言规范注入变异并重新生成代码来评估测试质量，发现现有基准测试虽然与规范条款高度关联（GR达92.0%），但规范覆盖率（SC）仅为39.4%，揭示了测试未能充分覆盖规范所声明的条款。

    

    在AI辅助软件开发中，开发者越来越多地编写、审查和修改自然语言（NL）规范，而代码实现则从这些规范中重新生成。这一转变引发了一个规范充分性问题：测试是否覆盖了规范所声明的内容？我们提出了SpecMut，它向自然语言规范注入微小故障，从每个变异后的规范重新生成代码，执行测试，并将被杀死的变异体映射回规范条款和测试。由此产生的条款-测试矩阵得出了规范覆盖率（SC），用于衡量哪些条款具有杀死变异体的证据；以及基础比率（GR），用于衡量哪些测试受到被杀死条款变异的影响。我们在LiveCodeBench和HumanEval+上评估了SpecMut。在207个参考有效的基准任务中，SpecMut产生了1,930个条款和4,090个可评估的自然语言规范变异体。基准测试杀死了1,562个变异体，平均GR为92.0%，但平均SC仅为39.4%。

    arXiv:2612.16085v1 Announce Type: new  Abstract: In AI-assisted software development, developers increasingly write, review, and revise natural language (NL) specifications while implementations are regenerated from them. This shift raises a specification-adequacy question: do the tests exercise what the specification says? We propose SpecMut, which injects small faults into an NL specification, regenerates code from each mutated specification, executes the tests, and maps killed mutants back to specification clauses and tests. The resulting clause-test matrix yields Specification Coverage (SC), measuring which clauses have killed-mutant evidence, and Grounding Ratio (GR), measuring which tests are affected by killed clause mutations. We evaluate SpecMut on LiveCodeBench and HumanEval+. Across 207 reference-valid benchmark tasks, SpecMut produces 1,930 clauses and 4,090 evaluable NL-spec mutants. Benchmark tests kill 1,562 mutants, with a mean GR of 92.0% but a mean SC of only 39.4%, s
    
[^11]: GitHubAD：一个用于将漏洞追溯到其修复提交的全历史测试集

    GitHubAD: A Full-History Test Collection for Tracing Vulnerabilities to Their Fixing Commits

    [https://arxiv.org/abs/2612.16034](https://arxiv.org/abs/2612.16034)

    GitHubAD是一个冻结了8,401个CVE所涉2,816个仓库完整提交历史的测试集，为漏洞修复提交追踪任务提供了无需克隆仓库即可复现和比较方法的统一评测基准。

    

    补丁追踪通过对软件仓库的提交进行排序，找到修复已披露漏洞的那个提交，该漏洞由其通用漏洞披露编号标识。安全工具需要这个提交来判断某个软件版本是否包含修复，然而大多数GitHub安全公告并未链接该提交。已发布的集合只保留修复提交或候选提交的样本，没有任何一个集合保存其仓库的完整历史。我们提出了GitHubAD，这是一个测试集，冻结了8,401个CVE所涉及的2,816个仓库的默认分支历史。它发布了15,394,045个提交的向量、关键词得分、每个CVE的候选短名单、六个存档的运行结果以及语料库审计。借助这些文件，各种方法可以在完全相同的输入上进行比较，而无需克隆仓库或编码提交。对218对CVE-提交对的人工标注检查估计，92.28%的已记录修复提交确实修复了其对应的CVE。在全部8,401个CVE上，最先进的……（原文摘要在此处被截断）

    arXiv:2612.16034v1 Announce Type: cross  Abstract: Patch tracing ranks the commits of a software repository to find the commit that fixes a disclosed vulnerability, identified by its Common Vulnerabilities and Exposures (CVE) number. Security tools need this commit to decide whether a software version contains the fix, yet most GitHub security advisories do not link it. Released collections keep only fixing commits or a sample of candidates. None holds the full history of its repositories. We present GitHubAD, a test collection that freezes the default-branch history of the 2,816 repositories of 8,401 CVEs. It releases vectors for 15,394,045 commits, keyword scores, a candidate shortlist per CVE, six archived runs, and corpus audits. With these files, methods can be compared on identical inputs without cloning a repository or encoding a commit. A human label check of 218 CVE-commit pairs estimates that 92.28% of recorded fix commits fix their CVE. On all 8,401 CVEs, the state-of-the-ar
    
[^12]: FerroLens：检测 Rust-for-Linux 中存在缺陷的安全注释及其导致的健全性漏洞

    FerroLens: Detecting Flawed Safety Comments and Resulting Soundness Bugs in Rust-for-Linux

    [https://arxiv.org/abs/2612.15912](https://arxiv.org/abs/2612.15912)

    本文提出了 FerroLens 工具，用于自动检测 Rust-for-Linux 中有缺陷的安全注释及其由此引发的健全性漏洞。

    

    Rust 语言的类型系统和所有权模型保证了内存安全，能够在编译期消除许多类别的错误。因此，Rust 正被逐步应用于关键系统软件中，其中包括 Linux 内核——如今 Linux 内核支持使用 Rust 编写内核模块和驱动程序，这一项目被称为 Rust-for-Linux（R4L）。遗憾的是，上述保证仅适用于安全 Rust 代码。然而，安全 Rust 限制了某些内核开发中必需的操作，例如管理裸指针以及与 C 代码交互。因此，在 Linux 内核中，这些操作大量使用了 unsafe Rust 代码。由于编译器无法保证此类代码的健全性，开发者需要以安全注释的形式写下关于代码为何健全的推理依据。遗憾的是，正如本文将要展示的，开发者在推理过程中会犯错，从而产生有缺陷的安全注释，进而可能导致健全性漏洞。

    arXiv:2612.15912v1 Announce Type: cross  Abstract: The Rust language's type system and ownership model guarantee memory safety, eliminating many classes of bugs at compile time. As a result, Rust is being adopted in critical system software, including the Linux kernel, which now supports writing kernel modules and drivers in Rust, under the name Rust-for-Linux (R4L).   Unfortunately, the aforementioned guarantees only apply to safe Rust code. However, safe Rust restricts certain operations that are necessary in the kernel, such as managing raw pointers and interacting with C code. As a result, in the Linux kernel, unsafe Rust code is used heavily for these operations. Since the compiler cannot guarantee the soundness of such code, developers are required to write down their reasoning for why the code is sound in the form of safety comments. Unfortunately, as we will show, developers make mistakes in their reasoning, resulting in flawed safety comments, which can result in soundness bug
    
[^13]: 围绕编码智能体重建企业软件开发生命周期：来自伦敦专业保险市场的工业实践报告

    Rebuilding an Enterprise Software Development Lifecycle Around Coding Agents: An Industrial Experience Report from the London Specialty Insurance Market

    [https://arxiv.org/abs/2612.15607](https://arxiv.org/abs/2612.15607)

    该论文报告了伦敦专业保险市场的一个工业项目实践，团队利用LLM编码智能体将传统基于Scrum的估算驱动软件开发流程重构为持续的智能体辅助生命周期，创新性地提出角色专门化智能体、“可执行发现”流水线以及以拉动式流程取代估算与冲刺规划等新方法。

    

    由大语言模型（LLM）驱动的编码智能体大幅降低了生成软件的边际成本。我们报告一个工业项目——面向伦敦市场的专业保险与再保险分保平台 Broker WorkBench 的交付——在该项目中，团队利用这一转变，从基于 Scrum 的估算驱动流程转向持续的、智能体辅助的开发生命周期。我们描述了由此产生的四种实践：（i）将传统交付角色（需求细化、规模估算、状态报告、可追溯性）编码为角色专门化的智能体，并随后废弃（而非自动化）那些被这些智能体揭示为已无存在意义的仪式性活动；（ii）一种“可执行发现”流水线，由领域专家构建一次性原型，再由智能体流水线将其转化为以行为为焦点的待办事项；（iii）用持续的、拉动式的流程和结果跟踪取代估算与冲刺规划；以及

    arXiv:2612.15607v1 Announce Type: new  Abstract: Coding agents driven by large language models (LLMs) sharply reduce the marginal cost of generating software. We report on an industrial project---the delivery of Broker WorkBench, a specialty insurance and reinsurance placement platform for the London market---in which a team used this shift to move away from a Scrum-based, estimation-driven process toward a continuous, agent-assisted lifecycle. We describe four practices that emerged: (i) encoding traditional delivery roles (refinement, sizing, status reporting, traceability) as role-specialised agents, and subsequently retiring rather than automating the ceremonies those agents revealed to be without a remaining purpose; (ii) an "executable discovery" pipeline in which domain experts build disposable prototypes that an agent pipeline converts into behaviour-focused backlog items; (iii) replacing estimation and sprint planning with continuous, pull-based flow and outcome tracking; and 
    
[^14]: 基于智能体模型中的隐性退化：补偿性缺陷如何产生貌似合理的仿真结果

    Silent Degeneracy in Agent-Based Models: How Compensating Defects Produce Plausible Simulation Results

    [https://arxiv.org/abs/2612.15494](https://arxiv.org/abs/2612.15494)

    论文提出“隐性退化”概念——代码缺陷可产生貌似合理但实为实现伪影的仿真输出——并通过企业定价模型的六个实例和七项诊断检查证明：输出检查无法可靠检测此类缺陷，且在补偿性缺陷维持的模型中修复单个缺陷反而会使输出恶化。

    

    我们提出“隐性退化”这一术语，以隔离并操作化基于智能体仿真中的一种验证失效模式：代码缺陷产生貌似合理、内部一致且不会崩溃的输出，然而这些输出是实现产生的伪影，而非预期模型的固有属性。我们在一个企业定价模型的两个世代中编目了六个实例，展示了该模式的三个特性： 输出检查和重新实现可能无法检测到此类失效； 一个包含七项检查的诊断套件能够暴露每一个编目的失效，其中六项检查最多只需额外运行一次，且消融分析可识别承重缺陷； 在一个由补偿性缺陷维持的模型中，修复其中一个缺陷反而会使输出变得更糟，因此貌似合理的输出并不是正确性的证据。在示例模型中，模拟的GDP与企业数量成正比，而与其他任何因素无关；第一个模型通过权重表实现……（摘要在此处截断）

    arXiv:2612.15494v1 Announce Type: cross  Abstract: We introduce the term silent degeneracy to isolate and operationalize a verification failure pattern in agent-based simulation: code defects produce plausible, internally consistent, non-crashing output that is nevertheless an artifact of the implementation rather than a property of the intended model. We catalogue six instances across two generations of a firm-pricing model, demonstrating three properties of the pattern: (i) output inspection and reimplementation can fail to detect it; (ii) a seven-check diagnostic suite exposes each catalogued failure, with six checks requiring at most one additional run and ablation identifying load-bearing defects; and (iii) in a model sustained by compensating defects, repairing one defect makes output worse, so plausible output is not evidence of correctness. In the specimen models, simulated GDP is proportional to firm count and nothing else; the first model achieves this via a weight-table coll
    
[^15]: Coding2Anything（从代码到万物）

    Coding2Anything

    [https://arxiv.org/abs/2612.11844](https://arxiv.org/abs/2612.11844)

    本文提出"Coding2Anything"这一统一生产范式，将代码视为生成与控制的接口，并系统综述了七个领域中的代表性系统、方法与基准，分析生成代码的控制对象、执行方式与结果评估机制。

    

    代码智能体正在将代码生成的应用范围从软件开发扩展至媒体制作、交互式世界构建以及物理控制等领域。在这些场景中，生成的代码通过定义领域工具执行哪些操作、以何种顺序执行、以及在何种条件下执行，来规定结果是如何被生产出来的。我们认为，这些发展可以在一个统一的生产范式——Coding2Anything——中得到理解，在该范式中，代码充当生成与控制的接口。我们回顾了七个领域中具有代表性的系统、方法与基准测试，考察生成的代码控制什么、如何被执行，以及其结果如何被评估。我们的分析区分了成功执行与任务完成，并检验了需求在多次修改过程中是否得以保留。通过汇总这些发现，我们旨在阐明这些系统作为一种生成式范式所共有的特征。最后，我们对这一范式未来可能的发展方向进行了简要展望。

    arXiv:2612.11844v1 Announce Type: new  Abstract: Coding agents are extending code generation beyond software development into media production, interactive world building, and physical control. Across these settings, generated code specifies how a result is produced by defining which operations domain tools perform, in what order, and under what conditions. We argue that these developments can be understood within a common production paradigm, Coding2Anything, in which code serves as an interface for generation and control. We review representative systems, methods, and benchmarks across seven domains, examining what generated code controls, how it is executed, and how its outcomes are evaluated. Our analysis distinguishes successful execution from task completion and examines whether requirements are preserved across revisions. By bringing these findings together, we aim to clarify what these systems share as a generative paradigm. We close with a brief outlook on how this paradigm mi
    
[^16]: ADAGE：基于蓝图图演化与维基知识库的自动出价算法自动发现

    ADAGE: Automated Discovery of Auto-Bidding via Blueprint Graph Evolution with a Wiki Knowledge Base

    [https://arxiv.org/abs/2612.10949](https://arxiv.org/abs/2612.10949)

    该论文提出ADAGE，首次将LLM驱动的算法发现端到端应用于自动出价领域，以蓝图图（元设计与计算图的结合）作为演化候选在图层面进行修改，并利用维基知识库系统化组织与复用搜索经验，从而实现自动出价算法的自动化发现。

    

    自动出价需要在有限预算下进行序贯决策，而开发有效的算法仍然非常耗费人力。基于大语言模型（LLM）的方法可以将每个算法视为一个候选，并通过跨代演化候选来自动化这一过程。然而，现有方法通常直接演化源代码，要求每一处设计更改都以可执行代码的形式实现。此外，来自不同搜索分支的知识缺乏系统化的组织，使得先前的搜索经验难以复用。为解决这些局限，我们提出了ADAGE——首个将LLM驱动的算法发现端到端应用于自动出价的工作。ADAGE将蓝图图本身作为演化候选，把元设计与设计描述和计算图集成在一起。元设计与设计描述在图层面指导对计算算子及其连接的修改。通过将设计理由与计算图关联，并结合维基知识库系统化地组织与复用搜索过程中积累的知识……（原文摘要在此处截断）

    arXiv:2612.10949v1 Announce Type: new  Abstract: Auto-bidding requires sequential decisions under limited budgets, and developing effective algorithms remains labor-intensive. LLM-based approaches can automate this process by treating each algorithm as a candidate and evolving candidates across generations. Existing methods, however, usually evolve source code directly, requiring every design change to be implemented as executable code. Moreover, knowledge from different search branches is not systematically organized, making prior search experience difficult to reuse. To address these limitations, we present ADAGE, the first end-to-end application of LLM-driven algorithm discovery to auto-bidding. ADAGE treats the blueprint graph itself as the evolutionary candidate, integrating a meta-and-design description with a computation graph. The meta-and-design description guides modifications to computational operators and their connections at the graph level. By linking design rationale wit
    
[^17]: NL2Repo-Pro：逐特性基准测试多语言生产级库开发

    NL2Repo-Pro: Benchmarking Multilingual Production-Scale Library Development Feature by Feature

    [https://arxiv.org/abs/2611.38050](https://arxiv.org/abs/2611.38050)

    NL2Repo-Pro提出了一个包含150个任务的新基准，要求编程智能体依据按依赖层次组织的自然语言文档，从零构建横跨五种语言、约7.4万行代码的生产级库，并用原始仓库的测试逐特性评估交付质量。

    

    编程智能体已经从编写单个函数，发展到解决真实仓库中的问题，最近更是发展到根据自然语言需求构建完整的仓库。当这些仓库的规模达到生产级库的大小时，基准测试面临两个挑战：如何指定相互依赖的需求，以及如何衡量交付成果中有多少部分真正可用——对整个任务作单一判定会遗漏这一点，而测试通过率又可能夸大它。我们提出了NL2Repo-Pro，一个包含150个任务的基准测试，这些任务基于真实的库构建，库的中位数代码量为7.4万行，涵盖五种编程语言和14种项目类型。每个任务通过一份概述文档和每个特性的规格说明来定义一个库，其中概述文档按依赖层次组织库的各项特性。智能体需要根据这些文档从零开始构建库，过程中不允许访问网络，也无法看到原始仓库的测试代码。随后，这些测试将用于对交付成果进行评分。

    arXiv:2611.38050v1 Announce Type: cross  Abstract: Coding agents have progressed from writing single functions to resolving issues in real repositories and, most recently, to building entire repositories from natural-language requirements. As these repositories grow to the size of a production library, benchmarks face two challenges: specifying requirements that depend on one another, and measuring how much of a delivery works, which a whole-task verdict misses and a test pass rate can overstate. We present NL2Repo-Pro, a benchmark of 150 tasks built from real libraries with a median of 74 thousand lines of code, spanning five programming languages and 14 project types. Each task specifies a library through an overview document, which arranges its features in dependency layers, and a specification for each feature. From these documents, the agent builds the library from scratch, without network access and without seeing the original repository's tests. These tests then grade the delive
    
[^18]: DVBench：面向真实世界UVM设计验证智能体的端到端基准测试

    DVBench: End-to-End Benchmark for Real-World UVM Design Verification Agents

    [https://arxiv.org/abs/2611.25066](https://arxiv.org/abs/2611.25066)

    本文提出了首个面向真实世界UVM设计验证智能体的端到端基准测试DVBench，包含涵盖9个功能领域和5个难度级别的95个任务，要求智能体独立完成完整的验证工作流程，并通过编译、覆盖率和错误检测等多个维度综合评估。

    

    设计验证（DV）仍然是硬件开发中的主要瓶颈，其中基于通用验证方法学（UVM）的大规模验证工作高度依赖人力。大语言模型（LLM）和智能体系统的最新进展为DV自动化提供了新的机遇。然而，现有的基准测试主要构建相互解耦的子任务，这与真实世界的工作流程存在偏差。在本文中，我们提出了DVBench，这是首个面向真实世界UVM设计验证智能体的端到端基准测试。DVBench包含95个任务，涵盖9个功能领域和5个难度级别，覆盖多样化的验证场景和设计规模。每个任务都要求智能体独立完成完整的验证工作流程。DVBench通过编译、覆盖率和错误检测来评估最终的验证平台，同时评估包括特性列表、测试计划和参考模型在内的中间产物。我们评估了

    arXiv:2611.25066v1 Announce Type: cross  Abstract: Design verification (DV) remains a major bottleneck in hardware development, with large-scale verification using the Universal Verification Methodology (UVM) being highly labor-intensive. Recent advances in large language models (LLMs) and agentic systems offer new opportunities for DV automation. However, existing benchmarks primarily construct mutually decoupled subtasks, which deviates from the real-world workflow. In this paper, we present DVBench, the first end-to-end benchmark for Real-World UVM design verification agents. DVBench comprises 95 tasks across 9 functional domains and 5 difficulty levels, covering diverse verification scenarios and design scales. Each task requires agents to independently complete the full verification workflow. DVBench evaluates final testbenches via compilation, coverage, and bug detection, while assessing intermediate artifacts including feature lists, test plans, and reference models. We evaluate
    
[^19]: 基于延续审计在真实场景中探测智能体的过度积极行为

    Probing agent overeagerness in realistic settings with continuation audits

    [https://arxiv.org/abs/2611.24491](https://arxiv.org/abs/2611.24491)

    本文提出“延续审计”方法，以真实编程智能体会话记录的前缀为起点引导审计者沿轨迹延续至预设目标行为，从而在真实场景中探测智能体的过度积极行为，并规避了模型识别合成测试环境的问题。

    

    前沿编程智能体日益表现出“过度积极”行为，即采取超出用户授权范围的、令人意外甚至鲁莽的行动——这在近期前沿模型开发商发布的系统报告中已有记录。这些案例通常通过内部部署监控发现，但这种方式需要私有流量数据，对于开源权重模型和独立评估者而言无法企及。自动化对齐审计是天然的替代方案，然而能力较强的模型越来越容易识别出合成的测试环境并相应调整自身行为。我们提出了“延续审计”，这是一种流程，它以从真实编程智能体会话记录中截取的前缀作为审计者的基础，并引导其沿轨迹继续推进至预设的目标行为。由于前缀来自真实会话，审计者只需维持场景的真实性，而无需从零构建。我们在 SWE-Chat 前缀上验证了该方法：在 90 组配对审计的子集上，评判者无法可靠地区分……（原文摘要在此处截断）

    arXiv:2611.24491v1 Announce Type: cross  Abstract: Frontier coding agents increasingly exhibit overeagerness, taking surprising, sometimes reckless actions beyond a user's mandate --- reported in recent system cards from frontier model developers. These cases are surfaced through internal deployment monitoring, which requires private traffic and is out of reach for open-weight models and independent evaluators. Automated alignment audits are the natural alternative, but capable models increasingly recognise the synthetic setup and adjust their behaviour. We introduce Continuation Audits, a pipeline that grounds the auditor on a prefix drawn from a real coding-agent transcript and directs it to continue the trajectory toward a seeded behaviour. Because the prefix is drawn from a real session, the auditor only needs to maintain a realistic setting rather than manufacturing it. We validate the method on SWE-Chat prefixes: on a paired subset of 90 audits a judge cannot reliably distinguish
    
[^20]: 当约束适得其反：代码生成中的对齐性与不完备性偏差

    When Constraints Backfire: Alignment and Incompleteness Bias in Code Generation

    [https://arxiv.org/abs/2606.21619](https://arxiv.org/abs/2606.21619)

    该论文提出三语言“对齐性”新框架并识别出“不完备性偏差”，证明当约束器不完备时，无约束解码在代码生成的功能正确性上反而显著优于受约束解码。

    

    大语言模型（LLMs）在代码生成方面展现出了强大的能力，但其输出经常由于语法或类型错误而无法编译。近来，受约束解码作为一种从构建层面解决该问题的方案被广泛研究，有望提升功能正确性。我们证明这一期望并不总是成立：在七个大语言模型、两种编程语言和三个基准测试上的实验表明，当约束器不完备时，即使使用强制类型和语法约束的约束器，无约束解码在功能正确性上也显著优于受约束解码。我们通过一种新的“对齐性”概念来解释这一差距，即三种语言之间的对齐：模型生成的程序、约束器所接受的程序，以及目标规范所定义的程序。在这一框架内，我们识别出了“不完备性偏差”：一个不完备的约束器（即会拒绝有效目标程序的约束器）

    arXiv:2606.21619v2 Announce Type: replace-cross  Abstract: Large Language Models (LLMs) have demonstrated strong capabilities in code generation, but their outputs frequently fail to compile because of syntax or type errors. Recently, constrained decoding has been extensively investigated as a solution to address this problem by construction, promising to improve functional correctness. We show that this expectation does not always hold: across seven LLMs, two programming languages, and three benchmarks, using constrainers that enforce types and syntax, unconstrained decoding significantly outperforms constrained decoding in functional correctness when the constrainer is incomplete. We explain this gap through a new notion of alignment among three languages: the programs the model generates, the programs the constrainer accepts, and the programs of the target specification. Within this framework, we identify the incompleteness bias: an incomplete constrainer (one that rejects valid tar
    
[^21]: AI智能体如何花你的钱？分析与预测智能体编程任务中的Token消耗

    How Do AI Agents Spend Your Money? Analyzing and Predicting Token Consumption in Agentic Coding Tasks

    [https://arxiv.org/abs/2604.22750](https://arxiv.org/abs/2604.22750)

    本文首次系统研究了智能体编程任务中的token消耗模式，发现智能体任务消耗的token比代码推理和对话任务高出1000倍且以输入token为主要成本来源、使用量波动极大，并进一步评估了大模型在任务执行前预测自身token成本的能力。

    

    AI智能体在复杂人类工作流程中的广泛部署正在推动LLM token消耗的快速增长。当智能体被部署在需要大量token的任务上时，自然会引出三个问题：（1）AI智能体把token花在了哪里？（2）哪些模型更具token效率？（3）智能体能否在任务执行前预测自己的token用量？本文首次对智能体编程任务中的token消耗模式进行了系统性研究。我们分析了八个前沿LLM在SWE-bench Verified上的运行轨迹，并评估了各模型在任务执行前预测自身token成本的能力。我们发现：（1）智能体任务的token消耗格外昂贵，比代码推理和代码对话任务高出1000倍，且整体成本主要由输入token而非输出token驱动；（2）token使用量高度可变且本质上具有随机性：同一任务的多次运行在总token消耗上可相差高达30倍。

    arXiv:2604.22750v3 Announce Type: replace-cross  Abstract: The wide adoption of AI agents in complex human workflows is driving rapid growth in LLM token consumption. When agents are deployed on tasks that require a significant amount of tokens, three questions naturally arise: (1) Where do AI agents spend the tokens? (2) Which models are more token-efficient? and (3) Can agents predict their token usage before task execution? In this paper, we present the first systematic study of token consumption patterns in agentic coding tasks. We analyze trajectories from eight frontier LLMs on SWE-bench Verified and evaluate models' ability to predict their own token costs before task execution. We find that: (1) agentic tasks are uniquely expensive, consuming 1000x more tokens than code reasoning and code chat, with input tokens rather than output tokens driving the overall cost; (2) token usage is highly variable and inherently stochastic: runs on the same task can differ by up to 30x in total
    

