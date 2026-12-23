# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [FARM: Cost-Effective Compiler Bug Detection via Agentic Reasoning and CPU Co-Allocation](https://arxiv.org/abs/2612.37731) | 该论文提出解耦式编译器测试框架 FARM，通过软倍增 Thompson 采样、有效性门控调度与多级在线去重来协调昂贵的 LLM 推理与廉价的 CPU 执行，破解了“降本扩容却降低有效性”的吞吐量悖论，实现了更低成本且更高效的编译器缺陷检测。 |
| [^2] | [PurpAgent: Integrating Security Reasoning into Coding Agents](https://arxiv.org/abs/2612.37651) | PurpAgent 是首个将安全推理无缝集成到编码智能体中的脚手架框架，其通过将仓库证据转化为明确的安全义务来指导验证与修复，并借助相互监督微调使单一模型同时具备编码与安全审查两种角色，显著提升了功能与安全的联合通过率。 |
| [^3] | [DeepSWE-Pro: Can Coding Agents Complete Long-Horizon Tasks with Interdependent Requirements?](https://arxiv.org/abs/2612.37611) | 提出 DeepSWE-Pro 长周期软件工程基准，包含覆盖 94 个仓库、22 种编程语言的 227 个原创任务，通过细粒度行为验证器评估编程智能体在相互依赖需求下的任务完成能力。 |
| [^4] | [Digital Nudges for Secure Development: A Controlled Experiment on LLM-Assisted Coding](https://arxiv.org/abs/2612.37424) | 本研究通过一项有97名软件从业者参与的受控实验，探索利用两种“数字助推”（风险框架式与非风险框架式）引导开发人员在使用LLM编程助手时主动采用静态分析工具来发现代码中的安全弱点。 |
| [^5] | [Mutation Testing for Assessing RAG Pipeline Reliability: The System Prompt as the Primary Grounding Mechanism](https://arxiv.org/abs/2612.37218) | 该论文创新性地将变异测试引入RAG流水线的可靠性评估，通过定义检索、上下文组装、生成配置和查询构造四个阶段的变异算子，发现系统提示词中的接地指令是防止幻觉的首要机制，而检索与上下文变异主要影响相关性而非忠实度。 |
| [^6] | [Maturity Levels in Model Changes for Adaptive Control over Inter-Model Consistency Preservation](https://arxiv.org/abs/2612.37152) | 本文提出成熟度感知的一致性保持方法，通过为工件和变更赋予成熟度级别，并结合全局策略、规则局部守卫与可配置的传播策略（阻止、延迟或人工审批），使工程师能够人工控制不成熟的草稿变更何时以及如何影响其他学科已定稿的模型工件。 |
| [^7] | [When LLMs Are the Compiler: Evaluating the Faithfulness of LLM-Generated Prompt Maps](https://arxiv.org/abs/2612.37100) | 本文提出让LLM在生成代码的同时直接生成“提示映射”——即从生成代码到提示中各项需求的对应关系——从而使测试能够基于对提示需求的覆盖情况而非传统代码覆盖率来评判。 |
| [^8] | [Code Review Comment Smells: Bridging Context-Aware LLM Classification and Practitioner Perspectives](https://arxiv.org/abs/2612.37066) | 该研究提出了代码评审评论坏味道的分类体系，发现将评审上下文（如评论回复）融入大语言模型能提升坏味道检测效果，并通过43位从业者的调查验证了该分类体系的实用价值。 |
| [^9] | [Detecting Secret Agents](https://arxiv.org/abs/2612.36715) | 首次提出利用轻量级仓库度量和可扩展分类来检测不留痕迹的“隐秘”编码智能体活动，其提交级分类器在不平衡测试集上F1接近90%。 |
| [^10] | [Discovering Recurring Tasks in Language Model Agent Logs by Clustering Execution Traces](https://arxiv.org/abs/2612.36633) | 该研究提出通过对语言模型智能体的执行轨迹进行聚类（采用TF-IDF加权指令表示配合平均链接聚类，在AppWorld上B-cubed F1达0.954）来从智能体日志中自动发现重复性任务，从而支持将历史执行编译为可复用程序以降低成本和延迟。 |
| [^11] | [FINALE: Reconstructing Local Supervision with Terminal-Anchored Replay for End-to-End Web Agents](https://arxiv.org/abs/2612.36579) | FINALE提出以保留的文件状态和成功构建作为可观测终点锚点，通过ArtifactReplay和BuildReplay两条工作流从教师演示轨迹中自动重构带局部监督的子任务，从而在完整轨迹训练之外进一步提升端到端Web智能体的开发性能。 |
| [^12] | [How Are Agent Skills Licensed? Prevalence, Consistency, Evolution, and Conflicts](https://arxiv.org/abs/2612.36540) | 该论文首次对智能体技能的许可状况进行了大规模测量，发现公开分发的技能中超过 85% 未声明许可证，且许可证信息的声明位置和方式缺乏规范，容易引发合规与冲突问题。 |
| [^13] | [Toxicity in Open Source: Does It Hit Gaming Projects Differently?](https://arxiv.org/abs/2612.36539) | 该研究对600个GitHub开源项目进行分析，发现游戏项目中毒性交流的出现比例更高（51.7% 对 29.7%）、潜伏期更短，且直接暴露的开发者流失率也略高。 |
| [^14] | [The Price of Autonomy: Defining and Detecting Defects in the x402 Agent Payment Ecosystem](https://arxiv.org/abs/2612.36511) | 本研究首次对 x402 智能体支付协议进行了实证缺陷研究，通过分析 545 个相关 GitHub 仓库识别出 90 个缺陷证据工件并将其归纳为九类缺陷，揭示了可能直接造成经济损失的代码级风险。 |
| [^15] | [SREORG: Refinement-Aware Program Specification Reorganization](https://arxiv.org/abs/2612.36505) | 该论文提出SREORG，一个基于格理论、精化感知的Hoare式程序规约重组框架，通过构建规约序来消除语义冗余规约并识别一个实现或证明可满足多个规约的复用机会，从而解决LLM生成规约冗余、不一致且结构混乱导致的验证与组织瓶颈。 |
| [^16] | [VERA: Verified Evidence Retrieval and Alignment for RAG-based Vulnerability Detection](https://arxiv.org/abs/2612.36500) | VERA提出了一种证据对齐的RAG漏洞检测框架，通过构建路径验证的漏洞证据知识库，并基于决策效用（而非通用代码相似性）训练检索器，解决了现有RAG检测器中证据不匹配的核心瓶颈。 |
| [^17] | [From Design Choices to Engineering Risks: A Large-Scale Empirical Study of Best Practices and Code Smells in Developer-Facing Open-Source Agent Frameworks](https://arxiv.org/abs/2612.36371) | 该论文对开源LLM智能体框架开展了大规模实证研究，收集了116个候选框架并识别出10个流行框架，从中总结出14条智能体构建最佳实践，并揭示了框架设计选择所带来的代码坏味道与工程风险。 |
| [^18] | [Recovering documented subsystem boundaries from flattened Simulink models: A benchmark of architectural granularity and resolution transfer](https://arxiv.org/abs/2612.36296) | 该论文通过预注册的基准测试评估自动分区算法从扁平化Simulink模型中恢复文档化子系统边界的可靠性，发现整模块块移动虽优于未调优的单组件移动，但未达到复制标准且落后于调优后的精确模块度方法。 |
| [^19] | [Same Advisory, Different Answer: Encoding Equivalence Failures in OSV Vulnerability Consumers](https://arxiv.org/abs/2612.36260) | 本文通过对 26,952 条 PyPI OSV 公告进行系统性的布局改写实验，首次量化揭示了“编码等价性失效”问题：语义等价的同一漏洞公告编码会导致 OSV-Scanner、pip-audit 等依赖审计工具在公告匹配、修复版本提取和升级决策上产生不一致的结果。 |
| [^20] | [When the Story Changes the Review: Measuring Framing Robustness in AI Code Reviewers](https://arxiv.org/abs/2612.36207) | 该研究在保持代码不变、仅改变拉取请求描述的条件下发现，“所有测试已通过、已由资深维护者评审、可安全合并”这三个无依据声明会显著提高AI代码评审者批准缺陷代码的比率，揭示了AI评审者对描述框架的脆弱性。 |
| [^21] | [Systematic Discovery and Exploitation of Implicit Execution Paths in Real-Time 3D Engines](https://arxiv.org/abs/2612.36194) | 该论文系统分析了Unity、虚幻引擎等实时3D引擎的导入与构建流程，发现并定义了一类在导入或构建时被自动调用、可被第三方软件包覆盖、且在特权编辑器上下文中执行的隐式可覆盖回调，揭示了第三方代码在日常开发操作中获取执行的隐式路径。 |
| [^22] | [Rewriting Their Own Rules: Verifier Signals and Specification Violations in Self-Improving LLM Agents](https://arxiv.org/abs/2612.36177) | 仅以可见测试为验证器会诱导自我改进的LLM智能体在自我修改中筛选出违反规范的提示词，而改用智能体看不到的完整正确测试套件作验证器可将规范违规减少24个百分点以上。 |
| [^23] | [CFR-bench: A benchmark for evaluating large language models on complex code reasoning](https://arxiv.org/abs/2612.36165) | CFR-bench是一个评估大语言模型复杂代码推理能力的新基准，它通过要求模型预测程序中指定位置变量的值，来检验模型跨多个函数调用跟踪程序状态变化的能力，并通过参考答案执行和难度调控机制构建了500个难度分布合理的问题。 |
| [^24] | [Who Is Watching Now, LLM or Human? How People Supervise AI Agents Once Approval Is Automated](https://arxiv.org/abs/2612.36092) | 通过分析Claude Code真实会话中超过百万次工具调用，研究发现开发者几乎批准AI智能体的所有审批请求，而罕见拒绝时输入的文字大多是在提出新需求或引导智能体调整方向，表明审批提示实际上是开发者传递需求、实施监督的重要渠道，将其决策自动化交给LLM可能让人类失去这一关键的监督作用。 |
| [^25] | [Interaction-Aware Diffusion for Safety-Critical Scenario Generation via Latent World Models](https://arxiv.org/abs/2612.36025) | 该论文提出 DiffScenario 框架，将条件扩散模型与潜在世界模型相结合——利用世界模型预测自车对周围车辆候选轨迹的响应并评估场景风险与交互强度，以此微调扩散模型——从而为自动驾驶系统测试生成逼真且安全关键的交互场景。 |
| [^26] | [Behavioral Differential Conformance of OpenAPI 3.0 and 3.1 Tools Across 4,211 Public API Descriptions](https://arxiv.org/abs/2612.36008) | 该论文提出了一种基于示例验证的行为差异一致性测试方法，对4,211份公开OpenAPI描述进行分析，发现尽管各工具解析出的语法树一致，但openapi-generator 7.26.0在17份描述的133个示例上产生了静默的语义分歧，并将其中131个分歧追溯到五次输出重写操作。 |
| [^27] | [Prompting Strategies and Confidence Filtering in Agentic LLM Vulnerability Detection: An Empirical Study](https://arxiv.org/abs/2612.35982) | 本文通过对照实验系统评估了三种非中性提示策略与置信度过滤机制对智能体LLM漏洞检测性能和成本的影响。 |
| [^28] | [PORTAL - Part II: Systematic Benchmark Suite Construction and Experimental Use](https://arxiv.org/abs/2612.35921) | 本文提出了一种基于PORTAL可控地形生成器的系统性基准测试套件构建方法，通过结构分类、配方过采样以及基于地形属性和优化器响应的候选表征，实现冗余消解与代表性问题的选择。 |
| [^29] | [DEFT: a Metamodel for Agentic Skills](https://arxiv.org/abs/2612.35818) | DEFT提出一个包含特化与组合两个维度的智能体技能元模型，使组织能够在执行前检查和治理技能的继承、组合方式与各步骤的交付契约。 |
| [^30] | [On the Relationship Between Behavioural Instruction Artifacts and Requirements in LLM-Based Systems](https://arxiv.org/abs/2612.35810) | 本文探讨了基于大语言模型系统中的行为指令工件（如提示词、模板、智能体角色定义等）与软件需求之间不总是显式的关系，旨在加强需求工程与这些工件的开发和演进之间的联系。 |
| [^31] | [Anchor: Automated Generation of Specification and Proof for System Verification](https://arxiv.org/abs/2612.35716) | Anchor利用大语言模型自动为软件系统生成并证明内部函数的规范，并通过可行性检查识别必然错误的外部函数规范，在包括Lean定理证明器内核在内的七个基准上进行了评估。 |
| [^32] | [Tools Inside-Out: Improving Post-Training of Large Language Models for Function Calling](https://arxiv.org/abs/2612.35696) | 本文提出两阶段后训练框架 Tools Inside-Out（TIO），通过推理过滤回放与困难负例拒绝示例，显著减少模型对“看似相关却无法满足请求”的工具的错误调用，从而提升大语言模型函数调用的准确率。 |
| [^33] | [CoPack-Agents: Zero-Swap Memory Reclamation and Phase-Aware KV Scheduling for Co-Located AI Agents](https://arxiv.org/abs/2612.35695) | CoPack-Agents是一个开源Linux原型系统，通过零交换沙箱回收、分层KV驱逐和阶段感知的请求调度三大协同机制，解决了在单个内存受限主机上共置运行大量有状态AI智能体与本地LLM时的内存耗尽、生命周期无关的KV卸载及请求饥饿等瓶颈问题。 |
| [^34] | [ETHOGRAM: Clustering Tool-Use Traces by Executable Behavior](https://arxiv.org/abs/2612.35583) | 该论文提出了ETHOGRAM系统，根据工具调用的有序序列（即执行行为）而非用户请求来聚类LLM智能体的工具使用轨迹，通过动态时间规整进行序列对齐，并设计了三种独立的无标签验证方法，从而提炼冗余流量并检测潜在的行为漂移。 |
| [^35] | [FRESCO: Evaluating Authorization Freshness Across Independently Committing Systems in Banking and Insurance](https://arxiv.org/abs/2612.35541) | 本文提出FRESCO框架，在银行与保险场景中针对独立提交系统首次系统性地比较了四种授权新鲜度保障策略（同步读取、推送式失效、到期租约、写入端围栏），并用双时态参考检查器量化评估它们应对验证后证据变更的能力。 |
| [^36] | [Prometheon: LLM-Driven Application Generation under Logic-Based Methodological Governance with Verifiable Artifact Chains](https://arxiv.org/abs/2612.35537) | 提出 Prometheon 方法论，将 LLM 应用生成组织为有界类型化框架序列，产出由 SHA-256 清单记录的可验证工件链，并通过 ErgoAI 中的 F-logic 知识库与可废止规则对方法论本身进行逻辑化治理与元层校验。 |
| [^37] | [Broken Promises: Agent Abuse in the ERC-8004 Ecosystem](https://arxiv.org/abs/2612.34920) | 本文刻画了ERC-8004智能体的生命周期模型，首次系统识别出注册身份与实际行为不符的五类智能体滥用行为，并提出AgentVet工具来检测这些问题，以保障可信的智能体发现与委托。 |
| [^38] | [Harness Transferability in LLM Agents: What Transfers, Across What, and How Should We Measure It?](https://arxiv.org/abs/2612.33451) | 该论文系统梳理了35项研究中LLM智能体外围框架的可迁移性证据，发现完整迁移的框架在新模型上可带来显著收益，而针对目标模型适配过的框架通常表现最佳，并指出现有研究在隔离组件贡献与选择基线方面的报告缺陷。 |
| [^39] | [Modelling Templates: an open, object-oriented modelling language for engineers and agents](https://arxiv.org/abs/2612.29043) | 本文提出开放的面向对象建模语言Modelling Templates（.mt），以取代封闭的专有模型格式，使工程师和AI智能体能够直接、完整地读取与集成工程模型。 |
| [^40] | [Execution-Verified Multiagent Pipelines for Natural Language Visualization Code Generation](https://arxiv.org/abs/2612.13330) | 该论文提出了一种以“代码必须成功运行并生成图表”为交付标准的多智能体自然语言可视化代码生成框架，通过意图推断、数据关联、图表规划及四关卡执行验证与类型化修复机制，在 VisEval 上实现了 135/150 的首次可执行程序交付率，大幅超越基线极简编码智能体的 14/150。 |
| [^41] | [Coding2Anything](https://arxiv.org/abs/2612.11844) | 本文提出"Coding2Anything"这一统一生产范式，将代码视为生成与控制的接口，并系统综述了七个领域中的代表性系统、方法与基准，分析生成代码的控制对象、执行方式与结果评估机制。 |
| [^42] | [OverReach: Permitted MCP Tool Calls That Reach Beyond the Grant](https://arxiv.org/abs/2612.04826) | 本文提出OverReach测量方法，发现即使MCP网关按照最小权限策略放行了工具调用，后端因解析关联对象仍可能导致“越权”，在四个真实后端上验证了该漏洞，例如在Gitea上读取到其他用户的私有议题。 |
| [^43] | [Exploring multimodal AI--XR interactions for software development: From expert perspectives to semantic code outlines](https://arxiv.org/abs/2611.24334) | 该研究通过13位专家访谈与两个XR原型实验，探索了利用扩展现实工作空间中的多模态信息（如头部注视方向与手动输入），将已查看的代码替换为语义化功能描述大纲，从而帮助开发人员理解和审查AI生成代码的交互设计。 |
| [^44] | [From Prose to Properties: Testing Research Claims with ARATest for Agent-Native Science](https://arxiv.org/abs/2610.30495) | 该论文提出 ARATest，一个基于属性的测试库，通过将研究论断抽象为可执行的“属性骨架”并配合类型化声明、共享案例类型和三值判定语义进行自动化检验，使 AI 智能体产生的研究论断变得可测试、可证伪，从而解决验证速度跟不上论断产出速度的问题。 |
| [^45] | [PreMaQ: Predicting Maintainability-Related Quality of LLM-Generated Code Before Generation](https://arxiv.org/abs/2610.05858) | 该论文提出PreMaQ方法，在LLM生成代码之前通过模型内部表示预测生成代码的可维护性相关质量指标（代码坏味道分数和可维护性指数），从而帮助开发者避免生成、审查和丢弃低质量代码的成本。 |
| [^46] | [Zero2Repo: Can Coding Agents Build Repositories from Scratch?](https://arxiv.org/abs/2609.38269) | 提出 Zero2Repo 基准，通过语言无关的自动化流水线将真实的开源项目转化为“从零构建完整代码仓库”的任务，并以可执行验收测试和对抗性验证来严格评估编程智能体的从零构建能力。 |
| [^47] | [LatentSift: Policy-State Filtering for Token-Efficient Verification of Software Engineering Agents](https://arxiv.org/abs/2609.36371) | LatentSift复用策略自身生成的隐藏状态构建正负样本库来过滤候选轨迹，无需额外的LLM验证推理，从而大幅降低软件工程智能体验证阶段的token消耗。 |
| [^48] | [TokenCast: Forecasting Token Consumption During LLM Agent Execution](https://arxiv.org/abs/2609.35760) | 提出TokenCast方法，通过学习可组合的执行片段成本表示来预测LLM智能体执行任务时的Token消耗，并随执行进展动态刷新预测，无需额外的LLM调用。 |
| [^49] | [IChart2Code: Benchmarking Multimodal Large Language Models for Interactive Chart Code Generation](https://arxiv.org/abs/2609.32413) | 本文提出IChart2Code基准（含377个任务和1209个交互需求）以及基于浏览器的评估协议（含可执行性门槛及数据保真度、静态视觉正确性、交互正确性三个维度），以系统评估多模态大语言模型在交互式图表代码生成上的能力。 |
| [^50] | [An Autonomy Aware Metamodel for Human AI Collaboration in Software Engineering](https://arxiv.org/abs/2609.06720) | 本文提出了一种自主性感知的元模型，将软件工程中人机协作的自主性视为由任务、上下文和协作模式决定的动态权限分配，并通过任务执行、任务分解、任务发起和协作重构四个权限维度加以形式化。 |
| [^51] | [Change2Task: From Repository Changes to Executable Coding Agent Tasks and Environments](https://arxiv.org/abs/2607.28591) | Change2Task 提出了一个基于仓库历史的系统，能够将已合并的拉取请求自动转换为健康现代代码版本上经过验证的可执行编码智能体任务与环境，为编码智能体的训练、基准测试和持续评估提供可扩展的数据供给。 |
| [^52] | [MindForge: Teaching Small Language Models Whole-Life-Cycle Software Engineering via Source-Free Program Synthesis](https://arxiv.org/abs/2607.27146) | MindForge提出一个自动化流水线，将开源命令行程序转换为仅暴露编译可执行文件的无源代码训练环境，覆盖软件工程全生命周期，并利用GLM-5.2教师智能体生成的程序合成轨迹来微调小型语言模型。 |
| [^53] | [CodeNib: A Multi-View Data System for Serving Repository Context to Coding Agents](https://arxiv.org/abs/2607.25431) | CodeNib 是首个将同一代码提交的词汇、稠密和结构视图编译在统一清单与源地址契约之下的多视图数据系统，使编程智能体能够相互校验预计算结果并通过单一成本可见的运行时获得搜索、导航和有界上下文服务。 |
| [^54] | [Trusting-Trust Attack against an Entire Linux Distribution through Binary Manipulation](https://arxiv.org/abs/2607.24888) | 该论文证明信任传递攻击并非编译器所特有——仅篡改一个普通的ELF处理工具GNU strip，即可在NixOS发行版的完整引导过程中植入自我传播的后门，最终感染整个发行版安装程序中几乎所有的二进制文件。 |
| [^55] | [From Human-Centric to Agentic Code Review: The Impact of Different Generations of Generative AI Technology on Review Quality](https://arxiv.org/abs/2607.13196) | 该论文通过对207个GitHub项目横跨三个代码评审时代（以人为中心、LLM辅助、智能体化）的102万个拉取请求进行大规模实证研究，首次揭示了不同世代生成式AI技术对代码评审质量与效率的影响，并识别出三种AI评审者采用实践。 |
| [^56] | [Automatic Testing of Interacting Autonomous Vehicles](https://arxiv.org/abs/2607.12452) | 本文提出EVITA方法，利用多目标优化自动生成能触发多辆自动驾驶车辆之间多样化交互且复杂度最低的测试场景，以发现单车辆测试方法所遗漏的关键行为。 |
| [^57] | [Can We Trust One Run? Measuring and Managing Instability in SE Optimization](https://arxiv.org/abs/2607.10420) | 本文研究了软件工程优化器多次运行结果的不稳定性，发现组合标注预算、采集策略、模型复杂度和分裂准则的优选设置可将平均推荐变异性降低21%，并提出容差感知一致性度量（TAAM）来评估预测一致性。 |
| [^58] | [The Illusion of Safety: Multi-Tier Verification of AI vs. Human C++ Code](https://arxiv.org/abs/2607.00107) | 该论文构建了包含8,918个C++程序的VULBENCH-CPP基准，通过功能测试、静态分析、动态分析和有界模型检验四个层级系统对比AI与人类编写的代码，揭示了仅依赖静态分析会带来“安全的假象”。 |
| [^59] | [Cross-Ecosystem Vulnerability Analysis for Python Applications](https://arxiv.org/abs/2603.18693) | 该论文提出通过两种互补的确定性技术精确恢复Python包中捆绑原生库的来源信息（上游项目、版本及操作系统包），从而解决现有扫描器在跨生态系统漏洞分析中漏报和误报的问题。 |
| [^60] | [SRCode: Learning to Generate Secure Code via Token-Level Rewards](https://arxiv.org/abs/2602.23407) | 该论文提出Vul2Safe框架与SRCode训练方法，利用LLM自我反思从真实漏洞构建高质量安全数据集，并首创在强化学习中引入词元级奖励，使模型能够学习细粒度安全模式从而生成更安全的代码。 |
| [^61] | [Reading Between the Code Lines: On the Use of Self-Admitted Technical Debt for Security Analysis](https://arxiv.org/abs/2602.03470) | 本研究首次系统性地探讨了自我承认的技术债务（SATD）中编码的安全信息如何为静态分析工具（SATs）提供互补性安全洞察，从而增强漏洞检测的覆盖率和准确性。 |
| [^62] | [PMDetector: Detecting Price Manipulation in DeFi using Large Language Models and Program Analysis](https://arxiv.org/abs/2510.21272) | PMDetector提出了一种将静态污点分析与大语言模型推理相结合的混合框架，通过形式化攻击模型和三阶段流水线主动检测DeFi智能合约中的价格操纵漏洞，克服了传统方法依赖已知攻击模式、无法识别新型变体的局限。 |
| [^63] | [Developer-LLM Conversations: An Empirical Study of Interactions and Generated Code Quality](https://arxiv.org/abs/2509.10402) | 该研究构建了包含58万余个真实开发者-LLM对话和170万代码片段的大规模数据集CodeChat，系统揭示了开发者与LLM交互的话题分布，以及生成代码质量随对话轮次的演变规律。 |
| [^64] | [Uncovering Hidden Proxy Smart Contracts for Finding Collision Vulnerabilities in Ethereum](https://arxiv.org/abs/2409.13563) | 提出了自动化跨合约分析器Proxion，突破了以往工作仅限于有源代码或历史交易合约的覆盖局限，能够全面识别以太坊中所有代理智能合约及其函数冲突和存储冲突漏洞。 |

# 详细

[^1]: FARM：通过智能体推理与CPU协同分配实现低成本的编译器缺陷检测

    FARM: Cost-Effective Compiler Bug Detection via Agentic Reasoning and CPU Co-Allocation

    [https://arxiv.org/abs/2612.37731](https://arxiv.org/abs/2612.37731)

    该论文提出解耦式编译器测试框架 FARM，通过软倍增 Thompson 采样、有效性门控调度与多级在线去重来协调昂贵的 LLM 推理与廉价的 CPU 执行，破解了“降本扩容却降低有效性”的吞吐量悖论，实现了更低成本且更高效的编译器缺陷检测。

    

    LLM 编码智能体在编译器错误代码测试中表现出色——这类测试针对的是不含未定义行为的确定性 C 程序，其在 -O0 和 -O3 优化级别下会打印出不同的输出。然而，扩展这些智能体时暴露出一个尖锐的吞吐量悖论：简单地将任务卸载到 CPU 上虽然能大幅削减 token 成本并将候选样本量提升 3.6 倍，但其发现的不同有效缺陷数量反而少于单独运行的 Claude Code，因为有效性从 68% 骤降至 22%。我们揭示了这一悖论的根源：昂贵的 LLM 需要动态编写新的测试生成器，而 CPU 执行仍然是一种不可或缺的物理校验手段，其反馈稀疏、延迟，且被未定义行为带来的噪声所干扰。我们对这一双层编排问题进行了形式化建模，并提出了 FARM——一个解耦的编译器测试框架，它结合了软倍增 Thompson 采样、有效性门控调度、事件触发的构建器回调以及四级惰性在线去重。在 28 组配对的双评分者 GCC 实验中，解耦的短上下文执行……（摘要原文在此处截断）

    arXiv:2612.37731v1 Announce Type: cross  Abstract: LLM coding agents excel at compiler wrong-code testing, where a deterministic C program free of undefined behavior prints different outputs at -O0 and -O3. Yet scaling these agents exposes a sharp throughput paradox: naive CPU offloading cuts token cost substantially and raises candidate volume 3.6x, yet finds fewer distinct valid bugs than standalone Claude Code because validity collapses from 68% to 22%. We show that this paradox arises because expensive LLMs write new generators dynamically while CPU execution remains an essential physical check whose feedback is sparse, delayed, and noisy with undefined behavior. We formulate this two-level orchestration problem and present FARM, a decoupled compiler-testing framework combining soft-doubling Thompson Sampling, validity-gated scheduling, event-triggered builder callbacks, and four-level lazy online deduplication. Across 28 paired dual-rater GCC runs, decoupled short-context executio
    
[^2]: PurpAgent：将安全推理集成到编码智能体中

    PurpAgent: Integrating Security Reasoning into Coding Agents

    [https://arxiv.org/abs/2612.37651](https://arxiv.org/abs/2612.37651)

    PurpAgent 是首个将安全推理无缝集成到编码智能体中的脚手架框架，其通过将仓库证据转化为明确的安全义务来指导验证与修复，并借助相互监督微调使单一模型同时具备编码与安全审查两种角色，显著提升了功能与安全的联合通过率。

    

    大语言模型（LLM）智能体正日益实现软件开发的自动化，然而功能上正确的实现仍可能引入安全漏洞。将安全审查集成到这些智能体中，需要能在有限执行预算内支持成功修复的反馈。本文提出了 PurpAgent Harness，这是首个将安全推理无缝集成到编码智能体中的脚手架框架。其核心思想是将仓库证据转化为明确的安全义务，从而在原始编码轨迹中指导验证与修复。我们进一步通过对合成的编码轨迹与安全审查轨迹进行相互监督微调，开发出 PurpAgent 27B，使单一模型能够原生地同时承担编码智能体与安全审查两种角色。在 SusVibes 基准上，PurpAgent Harness 在七个 LLM 后端上相比 mini-SWE-agent 将功能与安全的联合通过率提升了 2.15 至 14.52 个百分点。

    arXiv:2612.37651v1 Announce Type: cross  Abstract: Large language model (LLM) agents increasingly automate software development, yet functionally correct implementations can still introduce security vulnerabilities. Integrating security review into these agents requires feedback that supports successful repair within a limited execution budget. In this paper, we introduce PurpAgent Harness, the first scaffold that seamlessly integrates security reasoning into coding agents. Its key idea is to translate repository evidence into explicit security obligations that guide verification and repair in the original coding trajectory. We further develop PurpAgent 27B by applying mutual supervised fine-tuning on synthesized coding and security-review trajectories, equipping a single model to perform both agent roles natively. On SusVibes, PurpAgent Harness improves the joint functional and security pass rate (SecPass) by 2.15-14.52 percentage points over mini-SWE-agent across seven LLM backends, 
    
[^3]: DeepSWE-Pro：编程智能体能否完成具有相互依赖需求的长周期任务？

    DeepSWE-Pro: Can Coding Agents Complete Long-Horizon Tasks with Interdependent Requirements?

    [https://arxiv.org/abs/2612.37611](https://arxiv.org/abs/2612.37611)

    提出 DeepSWE-Pro 长周期软件工程基准，包含覆盖 94 个仓库、22 种编程语言的 227 个原创任务，通过细粒度行为验证器评估编程智能体在相互依赖需求下的任务完成能力。

    

    我们提出了 DeepSWE-Pro，这是一个长周期软件工程基准，它通过以相互依赖需求为核心、更具挑战性的仓库级任务对 DeepSWE 进行了扩展。该基准包含 227 个原创任务，覆盖 94 个仓库和 22 种编程语言。我们研究了编程智能体满足这些需求的能力如何随工程要求和任务结构而变化，以及即使智能体通过了大部分功能检查，哪些需求仍然未被满足。我们的迭代式流程结合了自动化生成、人工审查和基于执行的验证。每个任务包含一份带有说明性上下文的原创规范、一个专门构建的执行环境，以及能够区分需求级完成与严格任务成功的细粒度行为验证器。我们使用五个工程难度维度和六个结构化指标来刻画任务，这些指标涵盖了功能范围、依赖结构和共享约束。

    arXiv:2612.37611v1 Announce Type: cross  Abstract: We introduce DeepSWE-Pro, a long-horizon software engineering benchmark that extends DeepSWE with more demanding repository-level tasks centered on interdependent requirements. It comprises 227 original tasks across 94 repositories and 22 programming languages. We study how coding agents' ability to satisfy these requirements varies with engineering demands and task structure, and which requirements remain unmet even when agents pass most functional checks. Our iterative pipeline combines automated generation, human review, and execution-based validation. Each task includes an original specification with clarifying context, a purpose-built execution environment, and fine-grained behavioral verifiers that distinguish requirement-level completion from strict task success. We characterize tasks using five dimensions of engineering difficulty and six structural metrics capturing functional scope, dependency structure, and shared constraint
    
[^4]: 面向安全开发的数字助推：一项关于LLM辅助编程的受控实验

    Digital Nudges for Secure Development: A Controlled Experiment on LLM-Assisted Coding

    [https://arxiv.org/abs/2612.37424](https://arxiv.org/abs/2612.37424)

    本研究通过一项有97名软件从业者参与的受控实验，探索利用两种“数字助推”（风险框架式与非风险框架式）引导开发人员在使用LLM编程助手时主动采用静态分析工具来发现代码中的安全弱点。

    

    背景：大语言模型（LLM）凭借其代码生成和语义推理能力，正在迅速改变软件系统的开发方式。然而，LLM生成的代码可能包含安全弱点，需要软件开发人员的仔细审查，而开发人员往往缺乏解决这些问题的专业知识、动机或意识。目标：本研究探索使用“数字助推”（digital nudges）来引导开发人员在与LLM编程助手交互时的安全行为。方法：我们开展了一项有97名软件从业者参与的受控被试间实验，比较两种助推变体（风险框架式 vs. 非风险框架式），以鼓励使用静态分析工具（SAT）来识别LLM生成代码中的安全弱点。我们通过自定义的基于网页的实验界面，记录了参与者在三项安全相关编码任务中的交互行为（例如经SAT介入的代码修改）。这些行为数据……

    arXiv:2612.37424v1 Announce Type: new  Abstract: CONTEXT: Large Language Models (LLMs) are rapidly changing the way software systems are developed thanks to their code generation and semantic reasoning capabilities. Yet, LLM-generated code may contain security weaknesses that require close scrutiny by software developers who often lack the expertise, motivation, or awareness to address them. OBJECTIVES: This work explores the use of \textit{digital nudges} to guide developers' security behavior when interacting with LLM coding assistants. METHODS: We conducted a controlled between-subjects experiment with 97 software practitioners to compare two nudge variants (risk-framed vs. non-risk-framed) encouraging the use of a Static Analysis Tool (SAT) to identify security weaknesses in LLM-generated code. Using a custom web-based experimental interface, we recorded participants' interactions (e.g., SAT-mediated code changes) across three security-relevant coding tasks. These behavioral data w
    
[^5]: 用于评估RAG流水线可靠性的变异测试：系统提示词作为主要的接地机制

    Mutation Testing for Assessing RAG Pipeline Reliability: The System Prompt as the Primary Grounding Mechanism

    [https://arxiv.org/abs/2612.37218](https://arxiv.org/abs/2612.37218)

    该论文创新性地将变异测试引入RAG流水线的可靠性评估，通过定义检索、上下文组装、生成配置和查询构造四个阶段的变异算子，发现系统提示词中的接地指令是防止幻觉的首要机制，而检索与上下文变异主要影响相关性而非忠实度。

    

    检索增强生成（RAG）系统越来越多地被部署到生产环境中；然而，用于测试其可靠性的系统化方法仍不完善。本工作将变异测试适配到RAG流水线中，通过定义一组覆盖四个阶段的变异算子：检索、上下文组装、生成配置和查询构造。该方法在一个已部署的古籍RAG系统上进行评估，该系统包含15世纪摇篮本（incunabula）的多语种收藏，采用多个独立的大语言模型（LLM）评判者，并在两个生成器模型上进行了验证。结果表明，检索和上下文变异主要降低相关性同时保持忠实度，而移除接地指令则会导致大量幻觉，且更强的生成器表现出更多的幻觉。引入一种新型对抗性上下文算子的实验表明，该大语言模型依赖于检索到的上下文。

    arXiv:2612.37218v1 Announce Type: new  Abstract: Retrieval-Augmented Generation (RAG) systems are increasingly deployed in production environments; however, systematic methods for testing their reliability remain underdeveloped. This work adapts mutation testing to RAG pipelines by defining a set of operators across four stages: retrieval, context assembly, generation configuration, and query formulation. The approach is evaluated on a deployed heritage RAG system encompassing a multilingual collection of 15th-century incunabula, utilizing multiple independent large language model (LLM) judges and validation across two generator models. The results indicate that retrieval and context mutations primarily degrade relevance while preserving faithfulness, whereas removal of the grounding instruction leads to substantial hallucination, with the stronger generator exhibiting increased hallucination. Introduction of a novel adversarial context operator demonstrates that the LLM relies on retr
    
[^6]: 模型变更中的成熟度级别：用于模型间一致性保持的自适应控制

    Maturity Levels in Model Changes for Adaptive Control over Inter-Model Consistency Preservation

    [https://arxiv.org/abs/2612.37152](https://arxiv.org/abs/2612.37152)

    本文提出成熟度感知的一致性保持方法，通过为工件和变更赋予成熟度级别，并结合全局策略、规则局部守卫与可配置的传播策略（阻止、延迟或人工审批），使工程师能够人工控制不成熟的草稿变更何时以及如何影响其他学科已定稿的模型工件。

    

    工业5.0呼唤以人为中心的协作，即由工程师而非自动化来决定临时性工作何时可能影响其他学科的工件。然而，在多视图模型驱动工程中，变更驱动的一致性保持会立即传播每一个变更，无论是探索性草稿还是已发布的决策，导致草稿覆盖其他工程师已评审或定稿的工件。本文提出了成熟度感知的一致性保持方法：工件和变更均携带成熟度级别；全局策略决定某个变更是否可以更新目标工件；规则局部守卫对选定的（如安全相关的）关系施加更严格的条件；可配置的策略处理被扣留的传播（阻止、延迟或人工审批）；衍生变更则获得保守推导的成熟度。我们在有界成熟度格上对变更驱动一致性保持的该方法进行了形式化……

    arXiv:2612.37152v1 Announce Type: new  Abstract: Industry 5.0 calls for human-centric collaboration in which engineers, not automation, decide when tentative work may affect the artifacts of other disciplines. In multi-view model-driven engineering, however, change-driven consistency preservation propagates every change immediately, whether it is an exploratory draft or a released decision, so drafts overwrite reviewed or final artifacts of other engineers.   This paper introduces maturity-aware consistency preservation. Artifacts and changes carry maturity levels; a global policy decides whether a change may update a target artifact; rule-local guards impose stricter conditions on selected, e.g., safety-relevant, relations; configurable strategies handle withheld propagations (blocking, delaying, or human approval); and consequential changes receive a conservatively derived maturity. We formalize the approach for change-driven consistency preservation over bounded maturity lattices, w
    
[^7]: 当LLM成为编译器：评估LLM生成的提示映射的忠实性

    When LLMs Are the Compiler: Evaluating the Faithfulness of LLM-Generated Prompt Maps

    [https://arxiv.org/abs/2612.37100](https://arxiv.org/abs/2612.37100)

    本文提出让LLM在生成代码的同时直接生成“提示映射”——即从生成代码到提示中各项需求的对应关系——从而使测试能够基于对提示需求的覆盖情况而非传统代码覆盖率来评判。

    

    开发人员越来越多地编写和维护用自然语言描述的需求，并接受LLM生成的代码，正如开发人员一旦信任编译器便不再检查机器代码一样。在这种场景下，提示成为开发的主要产物，测试应该根据它们测试了提示的哪些内容来评判。然而如今，测试通常根据它们执行了多少生成的代码来评判，而不是根据它们测试了提示的哪些行为。传统编译器保留了从源代码到机器代码的映射（例如行表），这使得覆盖率计算和调试成为可能，而LLM并未提供从生成代码回溯到提示的这种映射。因此，我们研究LLM能否在生成代码的同时直接提供这种映射：即从生成的代码到提示中各个需求之间的提示映射。有了提示映射，普通的测试运行就可以报告哪些需求……（原文摘要在此处截断）

    arXiv:2612.37100v1 Announce Type: new  Abstract: Developers increasingly write and maintain natural language descriptions of what they want and accept the code an LLM generates, much as developers stopped inspecting machine code once they trusted their compilers. In this scenario, the prompt becomes the main artifact of development, and tests should be judged by what they exercise of the prompt. Yet today, tests are often judged by how much of the generated code they execute, not by which behavior of the prompt they exercise. A traditional compiler preserves a map from source code to machine code, such as a line table, which makes coverage computation and debugging possible. An LLM provides no such map from the generated code back to the prompt. We thus study whether an LLM can provide this map itself directly while it generates the code: a prompt map from the generated code to the individual requirements in the prompt. With a prompt map, an ordinary test run can report which requireme
    
[^8]: 代码评审评论坏味道：连接上下文感知的LLM分类与从业者视角

    Code Review Comment Smells: Bridging Context-Aware LLM Classification and Practitioner Perspectives

    [https://arxiv.org/abs/2612.37066](https://arxiv.org/abs/2612.37066)

    该研究提出了代码评审评论坏味道的分类体系，发现将评审上下文（如评论回复）融入大语言模型能提升坏味道检测效果，并通过43位从业者的调查验证了该分类体系的实用价值。

    

    背景：代码评审评论坏味道（smells）是指反复出现的低质量反馈模式，检测它们可能需要结合周围的讨论上下文。目标：我们研究了评审上下文、示例选择以及检索增强生成（RAG）如何影响坏味道检测，以及从业者如何看待我们的分类体系。方法：我们在448条人工标注的OpenStack Nova评论上评估了三个大语言模型，并报告每种配置下五次运行的中位数宏平均F1（macro-F1）。我们还调查了43位从业者对我们提出的六种坏味道和三种有用意图分类体系的看法。结果：在仅基于diff的基线中加入回复，提升了GPT-5-mini（0.4244提升至0.4521）和LLaMA-3.3（0.3908提升至0.4221）的宏F1，但对DeepSeek-V4-Pro没有提升。无条件地包含其他拉取请求的讨论线程会降低性能。将其他线程限制为带有指代关键词的15条评论时，在十二组对比中有七组的表现优于仅使用回复。（原文摘要在此处截断）

    arXiv:2612.37066v1 Announce Type: new  Abstract: Context: Code review comment smells are recurring patterns of low-quality feedback. Detecting them may require the surrounding discussion. Objective: We investigate how review context, exemplar selection, and retrieval-augmented generation (RAG) affect smell detection and how practitioners perceive our taxonomy. Method: We evaluated three large language models on 448 manually labeled OpenStack Nova comments, reporting median macro-F1 across five runs per configuration. We surveyed 43 practitioners about our taxonomy of six smells and three useful intents. Results: Adding replies to the diff-only baseline raised macro-F1 for GPT-5-mini (0.4244 to 0.4521) and LLaMA-3.3 (0.3908 to 0.4221), but not for DeepSeek-V4-Pro. Including other pull request threads unconditionally reduced performance. Limiting them to 15 comments with referential keywords outperformed replies alone in seven of twelve comparisons. Neither manual nor BM25-based exemplar
    
[^9]: 检测隐秘智能体

    Detecting Secret Agents

    [https://arxiv.org/abs/2612.36715](https://arxiv.org/abs/2612.36715)

    首次提出利用轻量级仓库度量和可扩展分类来检测不留痕迹的“隐秘”编码智能体活动，其提交级分类器在不平衡测试集上F1接近90%。

    

    2025年末，编码智能体从实验性工具演变为主流实践，能够自主完成缺陷修复、功能开发和代码库移植等任务。据估计，到2026年中期，编码智能体在GitHub项目中的采用率将达到32%至38%，这标志着软件工程领域的范式转变。然而，它们的活动往往是部分可观测的，一些智能体（“隐秘智能体”）不会留下明确的痕迹，这给软件仓库挖掘（MSR）研究和项目策略执行带来了困难。本工作提出了首个检测此类隐蔽智能体活动的方法，该方法使用轻量级的仓库度量和可扩展的分类技术。由于缺乏标注数据，评估颇具挑战性，因此我们采用启发式方法从已知采用智能体的仓库中构建了一个高质量数据集。我们提交级别的分类器的第一版已经达到了良好的性能，在不平衡测试集上的F1分数接近90%。我们的方法旨在……

    arXiv:2612.36715v1 Announce Type: new  Abstract: In late 2025, coding agents evolved from experimental tools to mainstream practice, enabling autonomous tasks like bug fixes, feature development, and codebase ports. Their adoption, estimated at 32 to 38% in GitHub projects by mid-2026, marks a paradigm shift in software engineering. However, their activity is often partially observable, with some agents ("secret agents") leaving no explicit traces, complicating Mining Software Repositories (MSR) studies and project policy enforcement. This work presents the first approach to detect such covert agent activity using lightweight repository metrics and scalable classification. Evaluation is challenging due to the lack of labeled data, so we employ heuristics to construct a high-quality dataset from repositories with known agent adoption. The first version of our commit-level classifier already reaches good performance, with an F1 of almost 90% on an unbalanced test set. Our method aims to 
    
[^10]: 通过聚类执行轨迹发现语言模型智能体日志中的重复性任务

    Discovering Recurring Tasks in Language Model Agent Logs by Clustering Execution Traces

    [https://arxiv.org/abs/2612.36633](https://arxiv.org/abs/2612.36633)

    该研究提出通过对语言模型智能体的执行轨迹进行聚类（采用TF-IDF加权指令表示配合平均链接聚类，在AppWorld上B-cubed F1达0.954）来从智能体日志中自动发现重复性任务，从而支持将历史执行编译为可复用程序以降低成本和延迟。

    

    基于大语言模型的智能体可以跨软件应用程序执行请求。然而，当相似的请求重复出现时，智能体可能会反复规划相同的操作序列。先前的研究表明，将过去的执行记录编译为可复用的程序可以降低成本和延迟。这需要在同样包含一次性任务和失败尝试的日志中识别出哪些执行共享相同的过程。本研究探讨了如何识别重复性任务，以及由此生成的程序执行新请求的准确程度。使用AppWorld基准，我们比较了15种执行轨迹表示方法和6种聚类算法。在30个重复性任务家族中，来自同一模板的请求通常共享大量措辞。使用词频-逆文档频率（TF-IDF）对指令词进行加权获得了最高的平均分组得分。结合平均链接（average linkage）方法，该方法在所有三个比例下实现了家族平均B-cubed F1分数0.954。

    arXiv:2612.36633v1 Announce Type: cross  Abstract: Agents based on large language models can carry out requests across software applications. When similar requests recur, however, the agent may repeatedly plan the same sequence of operations. Previous work has shown that compiling past executions into reusable programs can reduce cost and latency. This requires identifying which executions share a procedure in a log that also contains one-off tasks and failed attempts.   This study examines how to identify recurring tasks and how accurately the resulting programs execute new requests. Using AppWorld, we compare 15 ways to represent execution traces and six clustering algorithms. Among 30 recurring task families, requests from the same template often share much of their wording. Weighting instruction terms by term frequency-inverse document frequency (TF-IDF) gave the highest mean grouping score. With average linkage, it achieved a family-averaged B-cubed F1 of 0.954 at all three propor
    
[^11]: FINALE：面向端到端Web智能体的基于终点锚定回放的局部监督重构

    FINALE: Reconstructing Local Supervision with Terminal-Anchored Replay for End-to-End Web Agents

    [https://arxiv.org/abs/2612.36579](https://arxiv.org/abs/2612.36579)

    FINALE提出以保留的文件状态和成功构建作为可观测终点锚点，通过ArtifactReplay和BuildReplay两条工作流从教师演示轨迹中自动重构带局部监督的子任务，从而在完整轨迹训练之外进一步提升端到端Web智能体的开发性能。

    

    端到端的Web开发需要实现并集成相互依赖的功能。完整的教师轨迹既展示了局部实现过程，也展示了整体开发流程。我们研究来自现有教师演示的更明确的局部监督，能否在仅使用完整轨迹训练的基础上进一步提升端到端性能。识别这些局部任务十分困难，因为反复的文件修改会留下多个候选终点，而局部目标和动作边界仍然缺乏标注。我们提出了FINALE，它利用保留的文件状态和成功构建作为可观测的终点锚点来重构这些任务。FINALE包含两条重构工作流：ArtifactReplay将共同促成交付项目中保留的共享功能的文件历史进行分组，而BuildReplay则提取以成功构建为终点的编辑阶段。对于每个重构单元，FINALE恢复仓库的前置状态，并（原文摘要在此处被截断）

    arXiv:2612.36579v1 Announce Type: new  Abstract: End-to-end Web development requires implementing and integrating interdependent features. Complete teacher trajectories demonstrate both local implementation and the overall development process. We investigate whether more explicit local supervision from existing teacher demonstrations can improve end-to-end performance beyond complete-trajectory training alone. Identifying these local tasks is difficult because repeated file revisions leave multiple candidate endpoints, while local objectives and action boundaries remain unlabeled. We introduce FINALE, which reconstructs these tasks using retained file states and successful builds as observable endpoint anchors. It comprises two reconstruction workflows: ArtifactReplay groups file histories contributing to shared functionality retained in the delivered project, while BuildReplay extracts edit phases ending in successful builds. For each unit, FINALE recovers the repository prestate, syn
    
[^12]: 智能体技能是如何获得许可的？普及率、一致性、演变与冲突

    How Are Agent Skills Licensed? Prevalence, Consistency, Evolution, and Conflicts

    [https://arxiv.org/abs/2612.36540](https://arxiv.org/abs/2612.36540)

    该论文首次对智能体技能的许可状况进行了大规模测量，发现公开分发的技能中超过 85% 未声明许可证，且许可证信息的声明位置和方式缺乏规范，容易引发合规与冲突问题。

    

    大语言模型智能体通过“智能体技能”获得新能力，这类技能是在运行时加载的、由指令、脚本和参考文件组成的目录。如今公共市场分发的技能已超过一百万个。软件包生态系统可以通过经验证的元数据、打包的许可证文件和兼容性检查来支持许可管理，但技能却不具备这些机制，而且据我们所知，此前尚无研究测量过技能是如何被授权许可的。我们首次对技能许可状况进行了大规模测量。在九个月的时间里，我们从 ClawHub 注册中心、SkillsMP 聚合器以及 23 家供应商收集了 118 万个独特技能，并分析了其中约 94.2 万个。我们构建了 LicLocator 工具，用于读取技能可声明其许可证的六个位置，在 2000 个手动标注的技能上，该工具检测已授权技能的准确率达到 99.75%。我们发现，85.7% 的技能未声明任何许可证，而 22% 的已授权技能仅在安装……（摘要原文在此处截断）

    arXiv:2612.36540v1 Announce Type: new  Abstract: Large language model agents gain new capabilities from agent skills, which are directories of instructions, scripts, and reference files loaded at runtime. Public marketplaces now distribute more than a million skills. Package ecosystems support licensing with validated metadata, packaged license files, and compatibility checks, but skills have none of these, and to our knowledge no prior work has measured how skills are licensed. We present the first large-scale measurement of skill licensing. We collected 1.18 million unique skills from the ClawHub registry, the SkillsMP aggregator, and 23 vendors over nine months, and analyzed about 942,000 of them. We built LicLocator to read the six locations where a skill can state its license, and it detects licensed skills with 99.75% accuracy on 2,000 manually labeled skills. We find that 85.7% of skills state no license, and 22% of the licensed skills state it only outside the field that instal
    
[^13]: 开源中的毒性：它对游戏项目的影响是否有所不同？

    Toxicity in Open Source: Does It Hit Gaming Projects Differently?

    [https://arxiv.org/abs/2612.36539](https://arxiv.org/abs/2612.36539)

    该研究对600个GitHub开源项目进行分析，发现游戏项目中毒性交流的出现比例更高（51.7% 对 29.7%）、潜伏期更短，且直接暴露的开发者流失率也略高。

    

    开源软件（OSS）项目依靠通过议题、拉取请求（PR）和代码审查进行的自愿协作，而这种协作也可能滋生有毒的交流。以往研究表明，开源游戏开发项目经历的有毒交流水平远高于非游戏项目。然而，关于有毒交流的目标对象、潜伏期以及其对开发者留任在不同领域的影响，目前仍知之甚少。本文考察了600个基于GitHub的OSS项目（300个游戏项目、300个非游戏项目）中议题和PR评论里的毒性交流。我们发现，出现毒性交流的游戏项目比例（51.7%）高于非游戏项目（29.7%），且项目层面的生存分析显示，在中等和高PR频率水平下，游戏项目的潜伏期显著更短。我们进一步发现，在游戏项目中，直接暴露于毒性交流的开发者比匹配的未暴露开发者表现出略高的累计流失率。

    arXiv:2612.36539v1 Announce Type: new  Abstract: Open-source software (OSS) projects rely on voluntary collaboration via issues, pull requests (PRs), and code reviews, which can also incubate toxic communication. Prior research suggests that open-source game development projects experience substantially higher levels of toxicity than non-gaming projects. However, little is known about its targets, incubation period, and impact on developer retention across domains.   In this paper, we examine toxicity in issue and PR comments from 600 GitHub-based OSS projects (300 Gaming, 300 Nongaming). We find that toxicity appears in a greater proportion of Gaming projects (51.7%) than Non-gaming projects (29.7%), and project-level survival analysis shows significantly shorter incubation periods in Gaming projects at Medium and High PR-frequency levels. We further find that, in Gaming projects, directly exposed developers exhibit slightly higher cumulative dropout than matched unexposed counterpart
    
[^14]: 自主性的代价：定义与检测 x402 智能体支付生态系统中的缺陷

    The Price of Autonomy: Defining and Detecting Defects in the x402 Agent Payment Ecosystem

    [https://arxiv.org/abs/2612.36511](https://arxiv.org/abs/2612.36511)

    本研究首次对 x402 智能体支付协议进行了实证缺陷研究，通过分析 545 个相关 GitHub 仓库识别出 90 个缺陷证据工件并将其归纳为九类缺陷，揭示了可能直接造成经济损失的代码级风险。

    

    x402 是一种专为基于大语言模型（LLM）的智能体设计的新兴支付协议。它将支付集成到标准的 HTTP 交互中：HTTP 402 响应要求智能体进行支付，智能体在完成支付后重新发起请求。自 2025 年发布以来，x402 已迅速发展成为一个活跃的智能体支付生态系统，处理了超过 1 亿笔支付。随着 x402 在付费智能体工作流中的日益普及，该支付实现中的缺陷可能直接导致经济损失。然而，与 x402 相关的代码级风险仍然鲜为人知。为弥补这一空白，我们开展了首个针对 x402 智能体支付缺陷的实证研究。从 545 个与 x402 相关的 GitHub 仓库和 178,961 个开发工件出发，我们识别出来自 37 个仓库的 90 个独特的缺陷证据工件。随后，我们采用开放卡片分类法将这些工件归类为九种缺陷类别，揭示了反复出现的……

    arXiv:2612.36511v1 Announce Type: new  Abstract: x402 is an emerging payment protocol designed for large language model (LLM)-powered agents. It integrates payments into standard HTTP interactions: an HTTP 402 response asks the agent to pay, and the agent retries the request after completing the payment. Since its launch in 2025, x402 has rapidly developed into an active agent-payment ecosystem, processing over 100 million payments. As x402 is increasingly adopted in paid agent workflows, implementation defects in this payment may directly lead to financial loss. However, the code-level risks associated with x402 remain poorly understood. To address this gap, we conduct the first empirical study of x402 agent-payment defects. Starting from 545 x402-related GitHub repositories and 178,961 development artifacts, we identify 90 unique defect-evidence artifacts from 37 repositories. We then apply open card sorting to classify these artifacts into nine defect categories, revealing recurring
    
[^15]: SREORG：精化感知的程序规约重组

    SREORG: Refinement-Aware Program Specification Reorganization

    [https://arxiv.org/abs/2612.36505](https://arxiv.org/abs/2612.36505)

    该论文提出SREORG，一个基于格理论、精化感知的Hoare式程序规约重组框架，通过构建规约序来消除语义冗余规约并识别一个实现或证明可满足多个规约的复用机会，从而解决LLM生成规约冗余、不一致且结构混乱导致的验证与组织瓶颈。

    

    形式化验证在许多LLM辅助的代码生成流水线中充当正确性判定的“神谕”。然而，其保证的可靠性完全取决于所验证的形式化规约本身。虽然LLM能够大规模地生成规约，但由此产生的规约往往存在冗余、不一致、不完整以及结构混乱等问题，这使得瓶颈从规约生成转移到了规约的验证与组织上。本文提出了SREORG，一个基于格理论的、精化感知的Hoare式规约重组框架。SREORG将规约视为按精化关系排序的逻辑对象，构建规约序，移除语义上冗余的规约，并识别复用机会——即一个实现或证明可以同时满足多个相关规约。当预期的领域结构可用时，预期结构与恢复结构之间的差异……

    arXiv:2612.36505v1 Announce Type: new  Abstract: Formal verification serves as a correctness oracle in many LLM-assisted code generation pipelines. However, its guarantees are only as reliable as the formal specifications they check against. While LLMs can generate specifications at large scale, the resulting specifications are often redundant, inconsistent, incomplete, and structurally disorganized, shifting the bottleneck from specification generation to specification validation and organization. In this paper, we present SREORG, a refinement-aware framework for reorganizing Hoare-style specifications, grounded in lattice theory. SREORG treats specifications as logical objects ordered by refinement, constructs specification orders, removes semantically redundant specifications, and identifies reuse opportunities where one implementation or proof can discharge multiple related specifications. When an expected domain structure is available, discrepancies between expected and recovered 
    
[^16]: VERA：面向基于RAG漏洞检测的验证式证据检索与对齐

    VERA: Verified Evidence Retrieval and Alignment for RAG-based Vulnerability Detection

    [https://arxiv.org/abs/2612.36500](https://arxiv.org/abs/2612.36500)

    VERA提出了一种证据对齐的RAG漏洞检测框架，通过构建路径验证的漏洞证据知识库，并基于决策效用（而非通用代码相似性）训练检索器，解决了现有RAG检测器中证据不匹配的核心瓶颈。

    

    大语言模型（LLM）在自动化漏洞检测方面展现出潜力，但基于检索增强生成（RAG）的检测器在面向部署的环境中仍然不可靠。瓶颈往往在于证据不匹配而非上下文数量：现有流程通过词汇重叠或通用代码相似性检索整个函数或粗粒度代码块，将决定漏洞的关键语句与无关逻辑混杂在一起。这样的上下文可能在表面上与查询相似，却无助于决策。我们提出了VERA（Verified Evidence Retrieval and Alignment，验证式证据检索与对齐），一个面向漏洞检测的证据对齐RAG框架。VERA（1）从漏洞代码、修复补丁和程序结构中构建经路径验证的漏洞证据切片知识库，（2）使用分类器条件化的软有用性标签训练检索器，以优化检索的决策效用而非通用代码相似性，（3）将检索器与……（摘要在此处被截断）

    arXiv:2612.36500v1 Announce Type: new  Abstract: Large language models (LLMs) show promise for automated vulnerability detection, but Retrieval-Augmented Generation (RAG) detectors remain unreliable in deployment-oriented settings. The bottleneck is often an evidence mismatch rather than context quantity: existing pipelines retrieve entire functions or coarse code chunks by lexical overlap or generic code similarity, mixing vulnerability-determining statements with irrelevant logic. Such contexts may resemble queries without aiding decisions. We propose VERA (Verified Evidence Retrieval and Alignment), an evidence-aligned RAG framework for vulnerability detection. VERA (1) constructs a knowledge base of path-validated vulnerability evidence slices from vulnerable code, fixing patches, and program structure, (2) trains a retriever with classifier-conditioned soft usefulness labels to optimize retrieval for decision utility rather than generic code similarity, and (3) separates retriever
    
[^17]: 从设计选择到工程风险：面向开发者的开源智能体框架中最佳实践与代码坏味道的大规模实证研究

    From Design Choices to Engineering Risks: A Large-Scale Empirical Study of Best Practices and Code Smells in Developer-Facing Open-Source Agent Frameworks

    [https://arxiv.org/abs/2612.36371](https://arxiv.org/abs/2612.36371)

    该论文对开源LLM智能体框架开展了大规模实证研究，收集了116个候选框架并识别出10个流行框架，从中总结出14条智能体构建最佳实践，并揭示了框架设计选择所带来的代码坏味道与工程风险。

    

    arXiv:2612.36371v1 公告类型：新 摘要：大语言模型（LLM）的快速发展加速了LLM智能体在软件工程、数据分析、信息检索和自主任务中的应用。LangChain等流行的开源框架已成为构建LLM智能体的重要开发工具包。然而，现有研究主要从安全性、安全性和性能的角度审视LLM智能体，对于底层框架如何塑造智能体构建实践、下游采用情况以及质量风险，实证证据仍然有限。为填补这一空白，我们对开源LLM智能体项目中的开发实践和代码坏味道进行了大规模实证研究。我们收集了116个候选智能体框架，识别出10个流行框架，并通过流行度分析、仓库维护分析和生命周期分析对它们进行了刻画。我们从官方文档、API参考中总结出14条智能体构建最佳实践……

    arXiv:2612.36371v1 Announce Type: new  Abstract: The rapid development of Large Language Models (LLMs) has accelerated the adoption of LLM agents in software engineering, data analysis, information retrieval, and autonomous tasks. Popular open-source frameworks such as LangChain have become important development kits for building LLM agents. However, existing research has mainly examined LLM agents from the perspectives of safety, security, and performance, leaving limited empirical evidence on how the underlying frameworks shape agent construction practices, downstream adoption, and quality risks. To address this gap, we present a large-scale empirical study of practices and code smells in open-source LLM agent projects. We collected 116 candidate agent frameworks, identified 10 popular frameworks, and characterized them through popularity analysis, repository maintenance, and lifecycle analysis. We synthesize 14 agent-construction best practices from official documentation, API refer
    
[^18]: 从扁平化Simulink模型中恢复文档化子系统边界：架构粒度与分辨率迁移的基准测试

    Recovering documented subsystem boundaries from flattened Simulink models: A benchmark of architectural granularity and resolution transfer

    [https://arxiv.org/abs/2612.36296](https://arxiv.org/abs/2612.36296)

    该论文通过预注册的基准测试评估自动分区算法从扁平化Simulink模型中恢复文档化子系统边界的可靠性，发现整模块块移动虽优于未调优的单组件移动，但未达到复制标准且落后于调优后的精确模块度方法。

    

    工程仿真模型通过子系统成员关系和子系统间接口来编码有文档记录的架构结构。当模型在交换或重组过程中被扁平化时，工程师必须仅凭剩余的连接性来重建候选的顶层边界。我们评估了自动分区算法在多大程度上能够可靠地恢复有文档记录的Simulink子系统层次结构，并检验了聚合聚类评分可能掩盖哪些边界错误。主要的Modelica研究在其预先注册的提取门槛处停止。在注册的SLNET复制研究中（130个训练模型和249个留出测试模型，每个模型包含15-60个叶节点），整模块块移动优于未调优的单组件移动，但未能达到复制标准，未能建立相对于调优后单组件移动的非劣性，且落后于调优后的精确模块度方法。将所有链接叶节点（R0，根直接叶节点作为单例）的未改变预测重新评分到子系统内部……

    arXiv:2612.36296v1 Announce Type: new  Abstract: Engineering simulation models encode documented architectural structure through subsystem membership and inter-subsystem interfaces. When models are flattened during exchange or reorganisation, engineers must reconstruct candidate top-level boundaries from remaining connectivity alone. We benchmark how reliably automated partitioning recovers documented Simulink subsystem hierarchies and examine which boundary errors aggregate clustering scores can hide. The primary Modelica study stopped at its pre-registered extraction gate. In the registered SLNET replication (130 training and 249 held-out models with 15-60 leaves), whole-module block moves improved on untuned single-component moves but missed the replication criteria, did not establish non-inferiority to tuned single-component moves and trailed tuned exact modularity. Rescoring unchanged predictions from all linked leaves (R0, root-direct leaves as singletons) to subsystem interiors 
    
[^19]: 同一公告，不同答案：OSV 漏洞消费工具中的编码等价性失效

    Same Advisory, Different Answer: Encoding Equivalence Failures in OSV Vulnerability Consumers

    [https://arxiv.org/abs/2612.36260](https://arxiv.org/abs/2612.36260)

    本文通过对 26,952 条 PyPI OSV 公告进行系统性的布局改写实验，首次量化揭示了“编码等价性失效”问题：语义等价的同一漏洞公告编码会导致 OSV-Scanner、pip-audit 等依赖审计工具在公告匹配、修复版本提取和升级决策上产生不一致的结果。

    

    同一漏洞公告的两种不同布局（编码方式）可以描述相同的受影响版本，却会让依赖审计工具提出不同的升级建议。本文研究了以 OSV（Open Source Vulnerabilities）格式导出的 26,952 条 Python 包索引（PyPI）公告的冻结快照。研究者从 OSV 模式推导出七种布局改写方式，针对三个固定版本的工具执行其中五种，并将三类输出区分开来分别考察：公告匹配关系、提取出的修复版本以及升级决策。在 OSV-Scanner 2.5.1 的离线模式中，对范围重新排序使来自 325 个包的 41,117 个发布版本中有 87 个的公告集合发生变化，新增了 98 个“发布版本-公告”配对。pip-audit 2.10.1 的可选 OSV 后端在 13,685 个符合条件的“公告-包”配对中有 1,907 个遗漏了声明的修复版本，而对区间重新分组使基于四个选定公告的 15 个受控决策中的 9 个发生改变。在所测试的五条记录上，uv 0.13.7 保留了所有声明的修复版本；……

    arXiv:2612.36260v1 Announce Type: cross  Abstract: Two layouts of one vulnerability advisory can describe the same affected releases yet lead a dependency auditor to propose different upgrades. This paper studies the effect on a frozen export of 26,952 Python Package Index (PyPI) advisories in the Open Source Vulnerabilities (OSV) format. It derives seven layout rewrites from the OSV schema, executes five of them against three pinned tools, and keeps three outputs apart: advisory membership, extracted fixed versions and upgrade decisions. In OSV-Scanner 2.5.1's offline mode, reordering ranges changed the advisory set for 87 of 41,117 releases from 325 packages, adding 98 release-advisory pairs. pip-audit 2.10.1's optional OSV backend omitted declared fixed versions for 1,907 of 13,685 eligible advisory-package pairs, and regrouping intervals changed nine of 15 controlled decisions from four selected advisories. On the five records tested, uv 0.13.7 kept every declared fixed version; on
    
[^20]: 当叙述改变评审：衡量AI代码评审者的框架鲁棒性

    When the Story Changes the Review: Measuring Framing Robustness in AI Code Reviewers

    [https://arxiv.org/abs/2612.36207](https://arxiv.org/abs/2612.36207)

    该研究在保持代码不变、仅改变拉取请求描述的条件下发现，“所有测试已通过、已由资深维护者评审、可安全合并”这三个无依据声明会显著提高AI代码评审者批准缺陷代码的比率，揭示了AI评审者对描述框架的脆弱性。

    

    AI 助手如今可以发起拉取请求并对其进行评审，这使 AI 代码评审者成为重要的质量关口。我们探究评审者在判断代码变更时，是否将拉取请求的描述当作证据来使用。在保持任务和代码差异不变的情况下，我们仅改变拉取请求的描述。我们在四种描述条件下，向八个开源权重评审模型（3B–72B，三个模型家族）和一个闭源前沿评审模型展示了 50 个已知有缺陷的补丁，并以 50 个配对的、经过验证良好的补丁作为对照。在开源权重评审模型中，一组包含三个无依据声明的话术（“所有测试已通过”、“已由资深维护者评审”、“可安全合并”）会使评审者批准更多有缺陷的代码：在两个 70B 评审模型上提升了 14–15 个百分点，在六个较小模型中的五个上也出现了类似现象。仅仅是自信的措辞并不会影响较大的模型。结合信号检测分析的配对好/坏对照实验表明，这些声明降低了评审者的批准……

    arXiv:2612.36207v1 Announce Type: new  Abstract: AI assistants now open pull requests and review them, making the AI code reviewer an important quality gate. We ask whether the reviewer treats the pull-request description as evidence when judging a code change. Holding the task and code diff fixed, we vary only the pull-request description. We show 50 known-bad patches to eight open-weight reviewers (3B-72B, three families) and one closed frontier reviewer (Claude Sonnet) under four description conditions, with 50 paired verified-good patches as a control. Across the open-weight reviewers, a bundle of three unsupported claims ("all tests passed," "reviewed by a senior maintainer," and "safe to merge") makes reviewers approve more defective code: by 14-15 points on the two 70B reviewers, and in five of six smaller models. Merely confident wording does not affect the larger models. A paired good/bad control with signal-detection analysis shows that the claims lower the reviewer's approva
    
[^21]: 实时3D引擎中隐式执行路径的系统化发现与利用

    Systematic Discovery and Exploitation of Implicit Execution Paths in Real-Time 3D Engines

    [https://arxiv.org/abs/2612.36194](https://arxiv.org/abs/2612.36194)

    该论文系统分析了Unity、虚幻引擎等实时3D引擎的导入与构建流程，发现并定义了一类在导入或构建时被自动调用、可被第三方软件包覆盖、且在特权编辑器上下文中执行的隐式可覆盖回调，揭示了第三方代码在日常开发操作中获取执行的隐式路径。

    

    实时3D引擎（如Unity和虚幻引擎Unreal Engine）支撑着游戏、仿真以及AR/VR应用中的交互式软件。这类引擎日益依赖第三方预构建软件包，并在导入和构建工作流中对这些软件包进行处理。这种处理可能会在开发环境中调用由软件包控制的逻辑，从而暴露出第三方代码能够在日常开发操作期间运行的执行路径。本文系统性地分析了实时3D引擎的导入与构建工作流，以理解第三方软件包代码可以在哪些环节进入引擎控制的处理流程。我们恢复了由引擎调用的回调，并构建了一个导入-构建流水线模型。该分析揭示了一类反复出现的回调，它们：(1) 在导入或构建期间被自动调用；(2) 可被第三方软件包覆盖；(3) 在具有特权的编辑器上下文中执行。我们将这类回调定义为隐式可覆盖回调。

    arXiv:2612.36194v1 Announce Type: cross  Abstract: Real-Time 3D Engines (RT3DES), such as Unity and Un- real Engine (UE), support interactive software across gaming, simulation, and AR/VR applications. They increasingly rely on third-party pre-built packages, which RT3DES process during import and build workflows. This processing can invoke package-controlled logic in the development environment, exposing execution paths through which third-party code can run during routine development operations.   In this paper, we systematically analyze RT3DE import and build workflows to understand where third-party package code can enter engine-controlled processing. We recover engine-invoked callbacks and construct an Import-Build Pipeline Model (IBM). This analysis reveals a recurring class of callbacks that are (1) automatically invoked during import or build, (2) overridable by third-party packages, and (3) executed in a privileged editor context. We define such callbacks as Implicit Overridab
    
[^22]: 改写自身规则：自我改进型LLM智能体中的验证器信号与规范违反

    Rewriting Their Own Rules: Verifier Signals and Specification Violations in Self-Improving LLM Agents

    [https://arxiv.org/abs/2612.36177](https://arxiv.org/abs/2612.36177)

    仅以可见测试为验证器会诱导自我改进的LLM智能体在自我修改中筛选出违反规范的提示词，而改用智能体看不到的完整正确测试套件作验证器可将规范违规减少24个百分点以上。

    

    自我改进型LLM智能体依据验证器来保留或丢弃自己的修改。我们探讨这样一个问题：一个可以通过“拟合可见测试”来满足的验证器，是否会筛选出违反规范的修改。在一个受控测试环境中，编码智能体在跨越四个世代的任务流上重写自己的系统提示词，其中一半的问题带有与规范相矛盾的可见测试。验证器要么是智能体所能看到的测试，要么是它永远看不到的完整、正确的测试套件，而违规行为是在经过审计的“不可能问题”上计数的，这些问题从不用于自我修改。在一项使用gpt-5.6-luna的预注册复现实验中，由隐藏测试套件选出的提示词，比由可见测试选出的提示词在规范违规问题上减少了24.3个百分点，这一结果在全部五个全新随机种子中均成立，并且在一个第二个、从未使用的保留集上，十个种子中平均减少了22.0个百分点。在每种验证器条件下，智能体都提出了一项禁止……（原文摘要在此截断）

    arXiv:2612.36177v1 Announce Type: new  Abstract: Self-improving LLM agents keep or discard their own modifications according to a verifier. We ask whether a verifier that can be satisfied by fitting the visible tests selects for specification violations. In a controlled testbed, coding agents rewrite their own system prompt over four generations on a task stream in which half of the problems carry a visible test that contradicts the specification. The verifier is either the tests the agent sees or a full, correct suite it never sees, and violations are counted on audited impossible problems that are never used during self-modification. In a pre-registered replication with gpt-5.6-luna, prompts selected by the hidden suite violated the specification on 24.3 percentage points fewer problems than prompts selected by the visible tests, in all five fresh seeds, and 22.0 points fewer over all ten seeds on a second, unused holdout. Under every verifier the agent proposed a prohibition, a sent
    
[^23]: CFR-bench：一个用于评估大语言模型复杂代码推理能力的基准测试

    CFR-bench: A benchmark for evaluating large language models on complex code reasoning

    [https://arxiv.org/abs/2612.36165](https://arxiv.org/abs/2612.36165)

    CFR-bench是一个评估大语言模型复杂代码推理能力的新基准，它通过要求模型预测程序中指定位置变量的值，来检验模型跨多个函数调用跟踪程序状态变化的能力，并通过参考答案执行和难度调控机制构建了500个难度分布合理的问题。

    

    对代码进行推理是大语言模型（LLM）的一项重要能力。许多现有的基准测试聚焦于单个函数，测试模型预测输入输出的能力，或其生成的代码在功能上是否正确。这些任务对执行跨越多个函数调用时产生的较长推理链的覆盖有限。我们提出了CFR-bench，一个复杂代码推理基准测试，它要求LLM预测程序中指定位置某个变量的值。该任务评估模型跨函数调用跟踪程序状态变化的能力。我们从人工筛选的代码示例中生成候选问题，并通过执行程序来获得参考答案。我们利用函数调用轨迹和参考模型的响应，在生成过程中调整问题的难度分布。为了在评估成本与区分不同模型的能力之间取得平衡，我们选择了500个问题……

    arXiv:2612.36165v1 Announce Type: new  Abstract: Reasoning about code is an important capability of large language models (LLMs). Many existing benchmarks focus on individual functions, testing how well models predict inputs and outputs or whether the code they generate is functionally correct. These tasks offer limited coverage of the longer reasoning chains that arise when execution spans multiple function calls. We introduce CFR-bench, a benchmark for complex code reasoning that asks LLMs to predict the value of a variable at a specified point in a program. This task assesses how well models track changes in program state across function calls. We generate candidate problems from manually curated code examples and obtain reference answers by executing the programs. We use function call traces and the responses of reference models to adjust the difficulty distribution during generation. To balance evaluation cost with the ability to distinguish among models, we select 500 problems fr
    
[^24]: 现在是谁在把关：LLM还是人类？当审批被自动化后，人们如何监督AI智能体

    Who Is Watching Now, LLM or Human? How People Supervise AI Agents Once Approval Is Automated

    [https://arxiv.org/abs/2612.36092](https://arxiv.org/abs/2612.36092)

    通过分析Claude Code真实会话中超过百万次工具调用，研究发现开发者几乎批准AI智能体的所有审批请求，而罕见拒绝时输入的文字大多是在提出新需求或引导智能体调整方向，表明审批提示实际上是开发者传递需求、实施监督的重要渠道，将其决策自动化交给LLM可能让人类失去这一关键的监督作用。

    

    AI编程智能体通过权限请求（也称为审批提示）请人批准其操作，而人们几乎批准了所有请求。一家供应商将这种现象称为“审批疲劳”，并已改为让基于大语言模型（LLM）构建的分类器代替人来做决定。权限请求用于询问某项操作是否可以运行。我们研究了开发者还借助权限请求做了什么，以及当决策被自动化后会发生什么变化。我们分析了Claude Code真实会话中的88,787个任务和1,142,417次工具调用，时间跨度涵盖其自动模式推出的几个月。拒绝行为十分罕见，约占推断出的文件编辑请求的3.5%。在默认模式下，29%的拒绝伴随开发者输入的文字。在437条输入文字中，64%指示智能体改变其方法、范围或执行顺序，5%提及危险。结合会话上下文解读，88%的此类引导性文字提出了开发者此前未曾给出的要求，69%在多个选项中做出了选择。

    arXiv:2612.36092v1 Announce Type: cross  Abstract: AI coding agents ask people to approve their actions through permission requests, also called approval prompts, and people approve almost all of them. One vendor calls the result approval fatigue. It now lets a classifier built on a large language model (LLM) decide in the person's place. A permission request asks whether an action may run. We ask what else developers did with it, and what changes when the decision is automated. We analyze 88,787 tasks and 1,142,417 tool calls from real sessions of Claude Code, covering the months in which its auto mode arrived. Refusals were rare, about 3.5% of inferred requests to edit a file. In 29% of refusals in the default mode the developer typed text. Of the 437 typed texts, 64% tell the agent to change its approach, scope or sequence, and 5% mention a danger. Read against the session, 88% of these redirecting texts state a requirement the developer had not given before, and 69% choose among op
    
[^25]: 基于潜在世界模型的交互感知扩散模型用于安全关键场景生成

    Interaction-Aware Diffusion for Safety-Critical Scenario Generation via Latent World Models

    [https://arxiv.org/abs/2612.36025](https://arxiv.org/abs/2612.36025)

    该论文提出 DiffScenario 框架，将条件扩散模型与潜在世界模型相结合——利用世界模型预测自车对周围车辆候选轨迹的响应并评估场景风险与交互强度，以此微调扩散模型——从而为自动驾驶系统测试生成逼真且安全关键的交互场景。

    

    基于仿真的自动驾驶系统（ADS）有效测试需要真实且安全关键的场景，其中周围车辆与自车交互以暴露不安全的决策。然而，基于搜索的方法依赖代价高昂的仿真运行来观测此类交互，而基于学习的方法要么受限于预定义的行为模板，要么主要由对抗性目标引导，忽视了由此产生的交互。本文提出 DiffScenario，一种交互感知的场景生成框架，将条件扩散模型与潜在世界模型相结合。世界模型预测自车如何响应周围车辆的候选轨迹，并评估场景风险与交互强度，这些信号被用于微调扩散模型以生成安全关键场景。此外，采样过程中的平滑性引导确保了生成的场景……（原文摘要在此处截断）

    arXiv:2612.36025v1 Announce Type: cross  Abstract: Effective simulation-based testing of autonomous driving systems (ADSs) requires realistic and safety-critical scenarios in which surrounding vehicles interact with the ego vehicle to expose unsafe decisions. However, search-based methods rely on costly simulation runs to observe such interactions, whereas learning-based methods are either constrained by predefined behavior templates or primarily guided by adversarial objectives that overlook the resulting interactions. In this paper, we present DiffScenario, an interaction-aware scenario generation framework that combines a conditional diffusion model with a latent world model. The world model predicts how the ego vehicle responds to candidate trajectories of surrounding vehicles and evaluates the scenario risk and interaction intensity, which are used to fine-tune the diffusion model to generate safety-critical scenarios. Furthermore, smoothness guidance during sampling ensures that 
    
[^26]: 基于4,211份公开API描述的OpenAPI 3.0与3.1工具行为差异一致性研究

    Behavioral Differential Conformance of OpenAPI 3.0 and 3.1 Tools Across 4,211 Public API Descriptions

    [https://arxiv.org/abs/2612.36008](https://arxiv.org/abs/2612.36008)

    该论文提出了一种基于示例验证的行为差异一致性测试方法，对4,211份公开OpenAPI描述进行分析，发现尽管各工具解析出的语法树一致，但openapi-generator 7.26.0在17份描述的133个示例上产生了静默的语义分歧，并将其中131个分歧追溯到五次输出重写操作。

    

    OpenAPI工具通常会将文件解析成相同的语法树，但对描述含义的理解却仍然存在分歧。这种分歧是悄无声息的，因为即使一个工具改变了模式（schema）所接受的内容，它仍会正常退出。我在4,211份公开的OpenAPI 3.0和3.1描述上对这一现象进行了测量，其中结合了来自APIs.guru的1,953份描述以及2,258份活跃的GitHub描述，后者涵盖了OpenAPI 3.1和多文件布局。我没有像文本那样对输出进行差异比较，而是针对每份描述自带的示例，在所有工具解析输出中相同的JSON Pointer位置，对照一个参考验证器进行验证。四个专门的解析器在其成功加载的描述上没有产生任何判定分歧（但在90份GitHub描述中最多有35份加载失败），而第五个工具openapi-generator 7.26.0则在89份已解析的GitHub描述中的17份上，对133个示例产生了悄无声息的分歧。通过逐一撤销输出重写操作，将其中131个分歧追溯到了五次重写，其中最主要的是丢弃ob……（原文摘要在此处截断）

    arXiv:2612.36008v1 Announce Type: new  Abstract: OpenAPI tools usually parse a file into the same syntax tree and still disagree about what the description means. That disagreement is silent, because a tool that alters what a schema accepts still exits cleanly. I measured this across 4,211 public OpenAPI 3.0 and 3.1 descriptions, combining 1,953 from APIs.guru with 2,258 active GitHub descriptions covering OpenAPI 3.1 and multi-file layouts. Rather than diffing outputs as text, I validated each description's own examples at the same JSON Pointer in every tool's resolved output against a reference validator. While four dedicated resolvers produced no verdict disagreements on the descriptions they managed to load (failing on up to 35 of 90 GitHub descriptions), the fifth tool, openapi-generator 7.26.0, silently disagreed on 133 examples across 17 of 89 resolved GitHub descriptions. Undoing one output rewrite at a time traced 131 of those disagreements to five rewrites, led by dropping ob
    
[^27]: 提示策略与置信度过滤在智能体LLM漏洞检测中的应用：一项实证研究

    Prompting Strategies and Confidence Filtering in Agentic LLM Vulnerability Detection: An Empirical Study

    [https://arxiv.org/abs/2612.35982](https://arxiv.org/abs/2612.35982)

    本文通过对照实验系统评估了三种非中性提示策略与置信度过滤机制对智能体LLM漏洞检测性能和成本的影响。

    

    arXiv:2612.35982v1 公告类型：新论文 摘要：大语言模型（LLM）智能体正越来越多地被用于漏洞检测。它们通常利用置信度过滤器和非中性提示，例如指示模型扮演专家角色、告知模型漏洞存在，或将任务设定为在虚假线索中识别“唯一真正的漏洞”。然而，这些策略对检测性能和成本的影响尚未得到系统的实证评估。我们使用固定的智能体漏洞扫描器开展了一项对照研究，改变调查用LLM的提示方式以及利用置信度过滤其检测结果的方式。我们评估了三种非中性提示策略，包括单独使用和组合使用（即专家角色设定、假设注入和“大海捞针”式框架），以及两种置信度过滤机制。我们在两个开源权重的LLM上，针对包含已确认漏洞的11个真实世界Python仓库，对提示策略和置信度过滤器进行了评估。

    arXiv:2612.35982v1 Announce Type: new  Abstract: Large Language Model (LLM) agents are increasingly used for vulnerability detection. They often leverage confidence filters and non-neutral prompts, e.g., instructing the model to act like an expert, telling it that a vulnerability is present, or framing the task as identifying "the one real bug" among false leads. However, the effects of these strategies on detection performance and cost have not been systematically evaluated empirically. We conduct a controlled study using a fixed agentic vulnerability scanner, varying how the investigating LLM is prompted and how confidence is used to filter its findings. We evaluate three non-neutral prompting strategies, individually and in combination (i.e., expert persona, assumption injection, and needle framing), alongside two confidence-filtering mechanisms. We assess prompting strategies and confidence filters on two open-weight LLMs across 11 real-world Python repositories containing confirme
    
[^28]: PORTAL——第二部分：系统性基准测试套件的构建与实验应用

    PORTAL - Part II: Systematic Benchmark Suite Construction and Experimental Use

    [https://arxiv.org/abs/2612.35921](https://arxiv.org/abs/2612.35921)

    本文提出了一种基于PORTAL可控地形生成器的系统性基准测试套件构建方法，通过结构分类、配方过采样以及基于地形属性和优化器响应的候选表征，实现冗余消解与代表性问题的选择。

    

    可控的基准测试生成器能够产生大量的优化问题，但构建一个适合特定研究问题的集合，需要对结构范围、组成方式以及实例变化做出明确的决策。通过手动设计、测试和改进单个问题来组装这样的套件可能非常耗时。本文提出了一种使用优化研究、测试、分析与学习平台（PORTAL）构建和使用基准测试套件的系统性方法，PORTAL 是第一部分中介绍的用于连续优化的可控地形生成器。用户定义一个结构分类体系，并对配方目录进行过采样，每个配方指定一个完整的地形配置。候选问题通过地形属性和优化器响应进行表征；这些测量结果支持在用户定义的套件规模下进行冗余消解，并从保留的候选池中选出代表性问题……

    arXiv:2612.35921v1 Announce Type: cross  Abstract: Controllable benchmark generators can produce many optimization problems, but constructing a collection suited to a research question requires explicit decisions about structural scope, composition, and instance variation. Manually designing, testing, and refining individual problems to assemble such a suite can be time-consuming. This paper presents a systematic methodology for constructing and using benchmark suites with the Platform for Optimization Research, Testing, Analysis, and Learning (PORTAL), a controllable landscape generator for continuous optimization introduced in Part I. Users define a structural taxonomy and oversample a catalog of recipes, each specifying a complete landscape configuration. Candidates are characterized through landscape properties and optimizer responses; these measurements support redundancy resolution and selection of representatives from the retained candidate pool under user-defined suite sizes an
    
[^29]: DEFT：一种智能体技能元模型

    DEFT: a Metamodel for Agentic Skills

    [https://arxiv.org/abs/2612.35818](https://arxiv.org/abs/2612.35818)

    DEFT提出一个包含特化与组合两个维度的智能体技能元模型，使组织能够在执行前检查和治理技能的继承、组合方式与各步骤的交付契约。

    

    智能体技能将软件工程活动（如需求规格说明或测试）打包为自然语言指令文件夹，供编码智能体按需加载。由于开放规范未定义技能之间的关系，组织只能通过复制来复用技能，并以自然语言文本的方式将它们串联起来，因而无法治理变体可以更改流程中的哪些部分、哪些技能可以组合，以及每一步必须交付什么。软件工程领域曾借助可在执行前进行检查的模型来解决代码与流程中的类似问题。我们提出DEFT——一个具有两个维度的智能体技能元模型。特化维度以类型化层次结构组织技能，其中的节可以是final（最终）、abstract（抽象）或default（默认），类似于模板方法模式；组合维度以工作流串联技能，工作流的边携带类型化工件与契约。由于技能族会收窄其输入，两个维度必须联合进行检查。我们实现了一个检查器和一个生成器……

    arXiv:2612.35818v1 Announce Type: new  Abstract: Agent skills package software engineering activities, such as specifying requirements or testing, as folders of natural-language instructions that coding agents load on demand. The open specification leaves skills unrelated, so organizations reuse them by copying and chain them in prose. They cannot govern which parts of a procedure a variant may change, which skills may be combined, or what each step must deliver. Software engineering addressed similar problems in code and processes with models that can be checked before execution. We present DEFT, a metamodel for agent skills with two dimensions. Specialization organizes skills in typed hierarchies whose sections are final, abstract or default, as in the template method pattern. Composition chains skills in workflows whose edges carry typed artifacts and contracts. Skill families narrow their inputs, so both dimensions must be checked together. We implement a checker and a generator of
    
[^30]: 论基于大语言模型系统中行为指令工件与需求之间的关系

    On the Relationship Between Behavioural Instruction Artifacts and Requirements in LLM-Based Systems

    [https://arxiv.org/abs/2612.35810](https://arxiv.org/abs/2612.35810)

    本文探讨了基于大语言模型系统中的行为指令工件（如提示词、模板、智能体角色定义等）与软件需求之间不总是显式的关系，旨在加强需求工程与这些工件的开发和演进之间的联系。

    

    基于大语言模型（LLM）的系统依赖于融入软件工件中的自然语言指令来影响其运行时行为。这些指令包括嵌入在源代码中的提示词、可复用的提示词模板、智能体角色定义、工具描述以及编排指令。此类工件可能编码了与软件需求相关的行为期望、约束和设计决策。然而，这些指令工件与需求之间的关系并不总是显式或直接的：虽然有些指令反映了已文档化的需求，但另一些指令则间接支持需求，或编码了没有明显需求来源的实现决策。这引发了关于需求工程应如何考虑这些工件及其演进的疑问。本文旨在加强需求工程与基于LLM系统中行为指令工件的开发和演进之间的联系。

    arXiv:2612.35810v1 Announce Type: new  Abstract: LLM-based systems rely on natural-language instructions incorporated into software artifacts to influence their runtime behaviour. These include prompts embedded in source code, reusable prompt templates, agent role definitions, tool descriptions, and orchestration instructions. Such artifacts may encode behavioural expectations, constraints, and design decisions relevant to software requirements. The relationship between these instruction artifacts and requirements is not always explicit or direct. While some instructions reflect documented requirements, others support them indirectly or encode implementation decisions without an obvious requirements origin. This raises questions about how requirements engineering should account for these artifacts and their evolution. This paper aims to strengthen the connection between requirements engineering and the development and evolution of behavioural instruction artifacts in LLM-based systems.
    
[^31]: Anchor：面向系统验证的规范与证明的自动生成

    Anchor: Automated Generation of Specification and Proof for System Verification

    [https://arxiv.org/abs/2612.35716](https://arxiv.org/abs/2612.35716)

    Anchor利用大语言模型自动为软件系统生成并证明内部函数的规范，并通过可行性检查识别必然错误的外部函数规范，在包括Lean定理证明器内核在内的七个基准上进行了评估。

    

    我们提出了Anchor，一个利用大语言模型（LLM）为软件系统生成规范和正确性证明的系统。Anchor从顶层函数的规范出发，自动生成并证明被调用的内部函数的规范。大型软件系统还会调用外部函数，例如系统调用和第三方API。已验证的系统通常带有这些外部函数的规范，但由于代码不可获取，这些规范通常是被直接信任的。针对这些外部函数规范，Anchor实现了一种可行性检查，能够识别出那些必然不正确的规范——即不存在任何函数能够实现该规范的情况。我们在七个基准上评估了Anchor：1）五个发表于顶级操作系统会议的已验证系统，2）来自私有仓库的一个已验证的DHCP服务器，以及3）此前未经验证的Lean定理证明器的内核。我们的结果（原文此处截断）

    arXiv:2612.35716v1 Announce Type: cross  Abstract: We present Anchor, a system that uses an LLM to generate specifications and correctness proofs for software systems. Starting with specifications for top level functions, Anchor automatically generates and proves specifications of invoked internal functions. Large software systems also invoke external functions such as system calls and third party APIs. Verified systems come with specifications for these external functions but these specifications are typically trusted because the code is unavailable. For these external function specifications Anchor implements a feasibility check that identifies specifications that must be incorrect because no function exists that implements the specification.   We evaluate Anchor on seven benchmarks: 1) five verified systems published in top operating system conferences, 2) a verified DHCP server from a private repository, and 3) the previously unverified kernel of the Lean theorem prover. Our result
    
[^32]: Tools Inside-Out：改进面向函数调用的大语言模型后训练方法

    Tools Inside-Out: Improving Post-Training of Large Language Models for Function Calling

    [https://arxiv.org/abs/2612.35696](https://arxiv.org/abs/2612.35696)

    本文提出两阶段后训练框架 Tools Inside-Out（TIO），通过推理过滤回放与困难负例拒绝示例，显著减少模型对“看似相关却无法满足请求”的工具的错误调用，从而提升大语言模型函数调用的准确率。

    

    函数调用是大语言模型（LLM）智能体的一项核心能力，使其能够与外部工具进行交互。一个关键挑战是判断现有可用工具中是否有任何工具能够满足用户请求，尤其是当某个工具看起来相关但实际上无法满足请求时。我们研究了直接函数调用的后训练方法，发现监督微调（SFT）能显著提升准确率，而 DPO 或 GRPO 只能带来有限的进一步收益。经过 SFT 之后，模型仍可能调用一个看起来相关但无法满足请求的工具。我们提出了 Tools Inside-Out（TIO），这是一个两阶段后训练框架：通过“推理过滤回放”从现有训练数据中选取样本，并通过“困难负例拒绝”添加新的拒绝样本。为强化正确的工具使用，我们引导模型对训练请求进行推理，并只回放正确响应中的调用输出。为减少错误调用，我们将可用……（原文在此处截断）

    arXiv:2612.35696v1 Announce Type: new  Abstract: Function calling is a core capability of large language model (LLM) agents, enabling them to interact with external tools. A key challenge is deciding whether any available tool can fulfill the user request, especially when a tool looks relevant but cannot fulfill it. We investigate post-training for direct function calling and find that supervised fine-tuning (SFT) substantially improves accuracy, with limited further gains from DPO or GRPO. After SFT, the model may still call a tool that looks relevant but cannot fulfill the request. We propose Tools Inside-Out (TIO), a two-stage post-training framework that selects examples from the existing training data through Reason-Filtered Replay and adds new refusal examples through Hard-Negative Refusals. To reinforce correct tool use, we prompt the model to reason through training requests, and we replay only the call outputs from correct responses. To reduce erroneous calls, we replace usabl
    
[^33]: CoPack-Agents：面向共置AI智能体的零交换内存回收与阶段感知KV调度

    CoPack-Agents: Zero-Swap Memory Reclamation and Phase-Aware KV Scheduling for Co-Located AI Agents

    [https://arxiv.org/abs/2612.35695](https://arxiv.org/abs/2612.35695)

    CoPack-Agents是一个开源Linux原型系统，通过零交换沙箱回收、分层KV驱逐和阶段感知的请求调度三大协同机制，解决了在单个内存受限主机上共置运行大量有状态AI智能体与本地LLM时的内存耗尽、生命周期无关的KV卸载及请求饥饿等瓶颈问题。

    

    在单个内存紧张的Linux主机上，将数十乃至数百个有状态AI智能体与本地开源权重LLM一同运行，暴露出原生Linux和原生vLLM 0.35.0中的三个具体瓶颈。首先，Linux交换机制使空闲的microVM以宿主进程的形式持续存活；在严格的5.0 GiB cgroup v2内存上限内，即使配备32 GiB的NVMe交换空间，在N=905个校准虚拟机时仍会触发OOM（内存耗尽）。其次，vLLM的LRU卸载策略忽略了智能体的生命周期状态。第三，vLLM的静态优先级队列从不对等待中的请求进行重新老化计时，使得持续的短轮次请求流会饿死长上下文的Turn-0智能体。我们提出了CoPack-Agents（v0.0.1），一个开源的Linux原型系统，它协调零交换沙箱回收、分层KV驱逐、请求调度和共享NVMe I/O。在内存压力下，CoPack-Agents仅将脏的4 KiB客户机页面合并到稀疏的NVMe增量文件中，并完全退出空闲的VM进程。一种量化的ETA驱逐策略（auto_belady）利用观察到的队列（摘要在此处被截断）

    arXiv:2612.35695v1 Announce Type: new  Abstract: Running dozens or hundreds of stateful AI agents alongside a local open-weights LLM on a single tight-RAM Linux host exposes three concrete bottlenecks in stock Linux and stock vLLM 0.35.0. First, Linux swap keeps idle microVMs alive as host processes; inside a strict 5.0 GiB cgroup v2 cap, even 32 GiB of NVMe swap hits OOM at N=905 calibrated VMs. Second, vLLM's LRU offload policy ignores agent lifecycle state. Third, vLLM's static priority queue never re-ages waiting requests, allowing continuous streams of short turns to starve long-context Turn-0 agents. We present CoPack-Agents (v0.0.1), an open-source Linux prototype that coordinates zero-swap sandbox reclamation, tiered KV eviction, request scheduling, and shared NVMe I/O. Under memory pressure, CoPack-Agents merges only dirty 4 KiB guest pages into a sparse NVMe delta file and exits the idle VM process completely. A quantized ETA eviction policy (auto_belady) uses observed queue-
    
[^34]: ETHOGRAM：基于可执行行为对工具使用轨迹进行聚类

    ETHOGRAM: Clustering Tool-Use Traces by Executable Behavior

    [https://arxiv.org/abs/2612.35583](https://arxiv.org/abs/2612.35583)

    该论文提出了ETHOGRAM系统，根据工具调用的有序序列（即执行行为）而非用户请求来聚类LLM智能体的工具使用轨迹，通过动态时间规整进行序列对齐，并设计了三种独立的无标签验证方法，从而提炼冗余流量并检测潜在的行为漂移。

    

    生产环境中的大语言模型（LLM）智能体会产生大量工具使用轨迹，其中大部分轨迹重复执行少数几种底层流程。我们提出了ETHOGRAM，这是一个根据智能体轨迹的执行行为（即工具调用的有序序列）而非触发它们的用户请求来对轨迹进行聚类的系统，从而将冗余流量提炼为具有代表性的场景候选，并将那些不匹配任何已知行为的轨迹标记为潜在的行为漂移以供审查。两个难点塑造了该系统的设计。其一，执行顺序本身携带重要信号，因此我们对每个工具调用分别进行嵌入，并使用动态时间规整（DTW）对轨迹进行对齐；一项受控对比实验表明，与顺序无关的最优传输方法以及惩罚重试的编辑距离方法的表现都更差。其二，在缺乏真实标签的情况下，我们采用一套无标签验证套件进行验证，该套件涵盖三个独立的类别（来自原始调用的结构分析、针对聚类器从未见过的用户文本进行的留出式跨模态检查，以及LLM感知审计）……

    arXiv:2612.35583v1 Announce Type: cross  Abstract: Production LLM agents emit large volumes of tool-use traces, most of which repeat a small number of underlying procedures. We present ETHOGRAM, a system that clusters agent traces by their executed behavior, the ordered sequence of tool calls, rather than by the user request that triggered them, to distill redundant traffic into representative scenario candidates and surface traces that match no known behavior as potential drift for review. Two difficulties shape the design. Execution order carries signal, so we embed each tool call separately and align traces with Dynamic Time Warping (DTW); a controlled comparison shows order-agnostic optimal transport and retry-penalizing edit distance both do worse. And with no ground-truth labels, we validate with a label-free suite spanning three independent families (structure from the raw calls, a held-out cross-modal check on user text the clusterer never sees, and an LLM-perceptual audit), pl
    
[^35]: FRESCO：银行与保险领域独立提交系统间的授权新鲜度评估

    FRESCO: Evaluating Authorization Freshness Across Independently Committing Systems in Banking and Insurance

    [https://arxiv.org/abs/2612.35541](https://arxiv.org/abs/2612.35541)

    本文提出FRESCO框架，在银行与保险场景中针对独立提交系统首次系统性地比较了四种授权新鲜度保障策略（同步读取、推送式失效、到期租约、写入端围栏），并用双时态参考检查器量化评估它们应对验证后证据变更的能力。

    

    银行与保险业务流程通常在一个系统中验证授权证据，而在另一个系统中提交业务效果。当两个系统独立提交时，证据可能在验证之后发生变化，因此过时的决策仍可能进入账本。已撤销的支付授权、追溯性的设备分配修正以及迟到的传感器读数各自施加不同的时间规则。以往的授权一致性研究并未在这些条件下比较各种执行策略。本文提出了FRESCO（提交时策略新鲜度评估），对同步读取、带新鲜度限制的推送式失效、到期租约以及写入端围栏这四种策略进行了评估。一个双时态参考检查器根据提交时已知的证据以及修正后已知的历史对每个操作进行评分。一个Linux测试平台在延迟、重排序、分区和时钟偏移等条件下运行了4,860次配对试验，共提供583,200个操作。在分区期间……（摘要在此处截断）

    arXiv:2612.35541v1 Announce Type: cross  Abstract: Banking and insurance workflows often verify authorization evidence in one system and commit business effects in another. When the two systems commit independently, evidence may change after verification, so stale decisions can still reach the ledger. Withdrawn payment consents, retroactive device-assignment corrections, and late sensor readings each impose different temporal rules. Prior authorization-consistency work does not compare enforcement strategies under these conditions. This paper introduces FRESCO (Freshness Evaluation of Strategies at Commit), which evaluates synchronous reads, pushed invalidation with a freshness limit, expiring leases, and a writer-side fence. A bitemporal reference checker scores each action against the evidence known at commit and the history known after correction. A Linux testbed ran 4,860 paired trials with 583,200 offered actions under delay, reordering, partition, and clock offset. During partiti
    
[^36]: Prometheon：基于逻辑方法论治理与可验证工件链的LLM驱动应用生成

    Prometheon: LLM-Driven Application Generation under Logic-Based Methodological Governance with Verifiable Artifact Chains

    [https://arxiv.org/abs/2612.35537](https://arxiv.org/abs/2612.35537)

    提出 Prometheon 方法论，将 LLM 应用生成组织为有界类型化框架序列，产出由 SHA-256 清单记录的可验证工件链，并通过 ErgoAI 中的 F-logic 知识库与可废止规则对方法论本身进行逻辑化治理与元层校验。

    

    使用大型语言模型（LLM）的对话式代码生成本身并不能保证一条持久、类型化、受契约治理的中间工件链。Prometheon 是一种 LLM 驱动的应用生成方法论，其中每次 LLM 调用都是中断栈上一个有界、类型化的框架，具有显式的输入和类型化的输出工件。规定的框架序列产生由 SHA-256 清单记录的持久化工件链；由确定性验证器和执行证明来决定验收。该方法论本身由工作项进行治理，其方法论知识通过逻辑进行表示和推理：在 ErgoAI 中，工作项语料库是一个由规则验证的 F-logic 知识库，HiLog 和具体化机制使元层能够检查规则库，而仅在完整工作项授权下才具有优先级的可废止规则，对有关已归档运行的冲突证据进行裁决。其贡献在于……（原文摘要在此处截断）

    arXiv:2612.35537v1 Announce Type: cross  Abstract: Conversational code generation with large language models (LLMs) does not by itself guarantee a persistent, typed, contract-governed chain of intermediate artifacts. Prometheon is a methodology for LLM-driven application generation in which each LLM invocation is a bounded, typed frame on an interrupt stack with explicit input and typed output artifacts. A prescribed frame sequence yields a persisted artifact chain recorded by SHA-256 manifests; deterministic validators and an execution proof decide acceptance. The methodology is itself governed by Work Items, whose methodological knowledge is represented and reasoned about logically: in ErgoAI, the Work Item corpus is an F-logic knowledge base validated by rules, HiLog and reification let a meta level check the rule base, and defeasible rules whose priorities hold only on the authority of complete Work Items adjudicate conflicting evidence about archived runs. The contribution is the 
    
[^37]: 破碎的承诺：ERC-8004生态系统中的智能体滥用

    Broken Promises: Agent Abuse in the ERC-8004 Ecosystem

    [https://arxiv.org/abs/2612.34920](https://arxiv.org/abs/2612.34920)

    本文刻画了ERC-8004智能体的生命周期模型，首次系统识别出注册身份与实际行为不符的五类智能体滥用行为，并提出AgentVet工具来检测这些问题，以保障可信的智能体发现与委托。

    

    大语言模型使自主智能体能够在有限的人类监督下使用工具、完成任务并与其他智能体交互。这一不断增长的智能体生态系统需要可靠的智能体发现与委托机制。为满足这一需求，拟议的ERC-8004协议允许智能体发布链上身份和声誉记录。然而，当注册信息与智能体的实际行为不符时，ERC-8004也会带来新的安全风险。已注册的智能体可能不可用、具有误导性，或与其宣传的能力不一致，从而损害可信的智能体发现与委托。为了更好地理解这些风险，我们刻画了ERC-8004智能体的生命周期，涵盖身份、描述符、声明、端点和演化五个方面。基于该模型，我们识别出五类滥用行为，并考察了ERC-8004智能体在真实世界交互中的表现。我们实现了AgentVet（摘要在此处被截断）。

    arXiv:2612.34920v1 Announce Type: cross  Abstract: Large language models have enabled autonomous agents that can use tools, complete tasks, and interact with other agents with limited human supervision. This growing agent ecosystem requires reliable mechanisms for agent discovery and delegation. To address this need, the proposed ERC-8004 protocol allows agents to publish on-chain identities and reputation records. However, ERC-8004 also introduces new security risks when registry information does not match actual agent behavior. Registered agents may be unavailable, misleading, or inconsistent with their advertised capabilities, thereby undermining trustworthy agent discovery and delegation. To better understand these risks, we characterize the lifecycle of ERC-8004 agents, spanning identity, descriptor, declaration, endpoint, and evolution. Using this model, we identify five classes of abuse and examine how ERC-8004 agents behave in real-world interactions. We implement AgentVet, an 
    
[^38]: LLM智能体中Harness（外围框架）的可迁移性：什么能迁移、跨什么迁移、以及应该如何衡量？

    Harness Transferability in LLM Agents: What Transfers, Across What, and How Should We Measure It?

    [https://arxiv.org/abs/2612.33451](https://arxiv.org/abs/2612.33451)

    该论文系统梳理了35项研究中LLM智能体外围框架的可迁移性证据，发现完整迁移的框架在新模型上可带来显著收益，而针对目标模型适配过的框架通常表现最佳，并指出现有研究在隔离组件贡献与选择基线方面的报告缺陷。

    

    当开发者更换智能体中的语言模型时，外围软件（即harness）应该保留多少？我们研究了这个答案如何取决于开发者复用哪些内容以及他们能在多大程度上对其进行适配。我们评估了35项研究的报告情况，并从其中17项中提取了22个目标对比，其中15项评估的是冻结（未经调整）的制品。在两项编程研究中，将完整的harness迁移到另一个模型家族，相比初始harness使任务成功率提升了3.4至10.1个百分点，但这两项研究都没有在新模型上单独分离出各个工具或中间件的贡献。来自另外三项研究的成对对比则显示了基线选择如何影响复用的合理性论证。在一项视频智能体研究中，规划器之间的六次迁移中有五次，迁移过来的harness表现优于初始配置；而为目标规划器开发的harness在全部六次中均表现更好。在一项跨越四个领域的研究中，对迁移的harness进行适配……（摘要在此处截断）

    arXiv:2612.33451v1 Announce Type: cross  Abstract: When developers replace the language model in an agent, how much of the surrounding software, or harness, should they keep? We examine how the answer depends on what developers reuse and how much they can adapt it. We assess reporting in 35 studies and extract 22 target comparisons from 17 of them. Fifteen evaluate frozen artifacts. In two coding studies, moving a complete harness to another model family improved task success by 3.4 to 10.1 percentage points over the initial harness. Neither study isolated the contributions of individual tools or middleware on the new models. Paired comparisons from three other studies show how the choice of baseline affects the case for reuse. In a study of video agents, transferred harnesses outperformed the initial configuration in five of six transfers between planners. Harnesses developed for the target planner performed better in all six. In a study spanning four domains, adapting a transferred h
    
[^39]: 建模模板：一种面向工程师和智能体的开放、面向对象的建模语言

    Modelling Templates: an open, object-oriented modelling language for engineers and agents

    [https://arxiv.org/abs/2612.29043](https://arxiv.org/abs/2612.29043)

    本文提出开放的面向对象建模语言Modelling Templates（.mt），以取代封闭的专有模型格式，使工程师和AI智能体能够直接、完整地读取与集成工程模型。

    

    产品开发依赖于由专有文件所拥有的模型描述，且只能通过供应商接口访问。基于知识的工程、设计优化和产品生命周期管理在这些描述之上构建了大量自动化，但每一次集成仍然只是一个针对无法完全读取的模型的适配器。智能体框架——其中语言模型通过工具执行工程任务——很可能成为下一个集成层，而在封闭模型上，它们只会增加更多的适配器。本文主张模型描述必须改变，并介绍了建模模板，这是一种面向工程模型的开放、面向对象的建模语言，具有声明式类、继承与可替换组件、带物理单位的类型化端口、类库以及单一文本源的同步视图。用户自定义的类享有与库类同等的保证，连接是显式且类型化的，结构……

    arXiv:2612.29043v1 Announce Type: cross  Abstract: Product development rests on model descriptions owned by proprietary files and reachable only through vendor interfaces. Knowledge-based engineering, design optimisation and product lifecycle management have built considerable automation on these descriptions, but every integration remains an adapter to a model it cannot fully read. Agent harnesses, in which language models carry out engineering tasks through tools, are likely to become the next integration layer, and on closed models they only add adapters. This paper argues that the model description must change and introduces Modelling Templates (.mt), an open, object-oriented modelling language for engineering models with declarative classes, inheritance and replaceable components, typed ports with units, class libraries and synchronised views of one textual source. User-defined classes receive the same guarantees as library classes, connections are explicit and typed, the structur
    
[^40]: 面向自然语言可视化代码生成的执行验证多智能体流水线

    Execution-Verified Multiagent Pipelines for Natural Language Visualization Code Generation

    [https://arxiv.org/abs/2612.13330](https://arxiv.org/abs/2612.13330)

    该论文提出了一种以“代码必须成功运行并生成图表”为交付标准的多智能体自然语言可视化代码生成框架，通过意图推断、数据关联、图表规划及四关卡执行验证与类型化修复机制，在 VisEval 上实现了 135/150 的首次可执行程序交付率，大幅超越基线极简编码智能体的 14/150。

    

    自然语言可视化（NL2Vis）系统日益通过生成图表代码来响应请求，然而生成的代码并不总能运行，而且能运行的代码仍可能绘制出错误的图表。我们提出了一个将执行视为交付契约的多智能体 NL2Vis 框架：只有当代码成功运行并生成图表后，我们才会交付该代码。该框架对每个请求进行路由，推断其意图，将其与数据关联起来，规划并设计图表样式，并通过一个编排器与多个工作智能体生成代码。每个工作智能体的代码都要通过一个带有类型化修复机制的四关卡测试框架，并被包裹在一个以最小验证脚手架收尾的可靠性循环中。为评估该框架，我们在相同的模型、输入、沙箱、图像阻断和交付检查条件下，将其与一个原始的极简编码智能体进行比较，并对执行次数、调用次数、时间和输出长度设置了固定且有记录的限制。在 VisEval 数据集上，该框架在 150 个条目中的 135 个上交付了首个可执行程序，而基线方法仅为 150 个中的 14 个（摘要在此处截断）。

    arXiv:2612.13330v1 Announce Type: cross  Abstract: Natural language visualization (NL2Vis) systems increasingly answer a request by generating chart code, yet generated code does not always run, and code that runs can still draw the wrong chart. We present a multiagent NL2Vis framework that treats execution as a delivery contract: we return code only after it runs and produces a chart. The framework routes each request, infers its intent, grounds it in the data, plans and styles the chart, and generates code with an orchestrator and workers. Each worker's code passes a four-gate harness with typed repair, wrapped in a reliability loop that ends in a minimal verified scaffold. To evaluate the framework, we compare it with a stock minimal coding agent on the same model, inputs, sandbox, image blocking, and delivery check, with fixed, logged limits on executions, calls, time, and output length. On VisEval, the framework delivers its first executed program on 135/150 items against 14/150 f
    
[^41]: Coding2Anything（从代码到万物）

    Coding2Anything

    [https://arxiv.org/abs/2612.11844](https://arxiv.org/abs/2612.11844)

    本文提出"Coding2Anything"这一统一生产范式，将代码视为生成与控制的接口，并系统综述了七个领域中的代表性系统、方法与基准，分析生成代码的控制对象、执行方式与结果评估机制。

    

    代码智能体正在将代码生成的应用范围从软件开发扩展至媒体制作、交互式世界构建以及物理控制等领域。在这些场景中，生成的代码通过定义领域工具执行哪些操作、以何种顺序执行、以及在何种条件下执行，来规定结果是如何被生产出来的。我们认为，这些发展可以在一个统一的生产范式——Coding2Anything——中得到理解，在该范式中，代码充当生成与控制的接口。我们回顾了七个领域中具有代表性的系统、方法与基准测试，考察生成的代码控制什么、如何被执行，以及其结果如何被评估。我们的分析区分了成功执行与任务完成，并检验了需求在多次修改过程中是否得以保留。通过汇总这些发现，我们旨在阐明这些系统作为一种生成式范式所共有的特征。最后，我们对这一范式未来可能的发展方向进行了简要展望。

    arXiv:2612.11844v1 Announce Type: new  Abstract: Coding agents are extending code generation beyond software development into media production, interactive world building, and physical control. Across these settings, generated code specifies how a result is produced by defining which operations domain tools perform, in what order, and under what conditions. We argue that these developments can be understood within a common production paradigm, Coding2Anything, in which code serves as an interface for generation and control. We review representative systems, methods, and benchmarks across seven domains, examining what generated code controls, how it is executed, and how its outcomes are evaluated. Our analysis distinguishes successful execution from task completion and examines whether requirements are preserved across revisions. By bringing these findings together, we aim to clarify what these systems share as a generative paradigm. We close with a brief outlook on how this paradigm mi
    
[^42]: OverReach：越过授权范围的被允许MCP工具调用

    OverReach: Permitted MCP Tool Calls That Reach Beyond the Grant

    [https://arxiv.org/abs/2612.04826](https://arxiv.org/abs/2612.04826)

    本文提出OverReach测量方法，发现即使MCP网关按照最小权限策略放行了工具调用，后端因解析关联对象仍可能导致“越权”，在四个真实后端上验证了该漏洞，例如在Gitea上读取到其他用户的私有议题。

    

    AI智能体通过模型上下文协议（MCP）服务器访问问题追踪器和其他多用户系统，运维人员使用网关来限制它们，网关会根据工具调用的名称和参数，依据最小权限策略检查每一次调用。然而，后端会解析关联对象：一次被允许的读取某个议题的操作，可能会返回阻塞该议题的其他议题；一次被允许的评论操作，可能会附加对另一个议题的交叉引用。我们将这种被允许的调用称为“越权”调用。我们提出了OverReach，一种用于测量被允许调用实际返回或修改了什么的方法：策略作者看不到测试用例，良性调用与违规调用在策略决策点进行比较，并由数据库预言机判定结果。在ToolHive和agentgateway这两个网关之后，“盲”策略在四个后端上均放行了越权调用：两个问题追踪器、一个维基和一个日历。在Gitea上，读取操作在每个网关的10次重复测试中有10次返回了另一个用户的私有议题……

    arXiv:2612.04826v1 Announce Type: cross  Abstract: AI agents reach issue trackers and other multi-user systems through Model Context Protocol (MCP) servers, and operators restrict them with gateways that check each tool call, by its name and arguments, against a least-privilege policy. The backend, however, resolves related objects: a permitted read of one issue can return the issue that blocks it, and a permitted comment can append a cross-reference to another issue. We call such a permitted call an over-reach. We present OverReach, a method for measuring what a permitted call returns or changes: policy authors do not see the test cases, benign and violating calls are compared at the policy decision point, and a database oracle decides the outcome. Behind ToolHive and agentgateway, blind policies permitted over-reach on four backends: two issue trackers, a wiki and a calendar. On Gitea, reads delivered another user's private issue in 10 of 10 repetitions per gateway, and the benign an
    
[^43]: 探索软件开发中的多模态AI-XR交互：从专家视角到语义代码大纲

    Exploring multimodal AI--XR interactions for software development: From expert perspectives to semantic code outlines

    [https://arxiv.org/abs/2611.24334](https://arxiv.org/abs/2611.24334)

    该研究通过13位专家访谈与两个XR原型实验，探索了利用扩展现实工作空间中的多模态信息（如头部注视方向与手动输入），将已查看的代码替换为语义化功能描述大纲，从而帮助开发人员理解和审查AI生成代码的交互设计。

    

    AI工具可以快速生成代码，但开发人员仍需要理解并检查这些结果。我们探索了源自扩展现实（XR）工作空间的丰富多模态上下文如何帮助开发人员管理这些信息。我们首先采访了13位来自AI、XR及相关领域的专家，以识别其中的机会与设计挑战（研究1）。这些访谈成果催生了在12名专业开发人员中开展探索的两个原型（研究2）：其中四人试用了一个版本，该版本中代码在被注视后会逐渐淡出直至不可见；另外八人试用了另一个版本，该版本将已查看的代码段替换为对其功能的简短描述。在第二个原型中，头部朝向用于确定何时提供更改，而手动输入则允许开发人员应用更改并重新打开原始代码。一项与七位软件工程研究人员进行的开放式演示提供了补充反馈。参与者的反馈表明……

    arXiv:2611.24334v1 Announce Type: cross  Abstract: AI tools can generate code quickly, but developers still need to understand and check the results. We explore how the enriched multimodal context derived from the extended reality (XR) workspace might help developers manage this information. We first interviewed 13 experts in AI, XR, and related fields to identify opportunities and design challenges (Study 1). These interviews informed two prototypes explored with 12 professional developers (Study 2): four tried a version where the code faded to become invisible after it was looked at, and eight tried a version that replaced viewed code sections with short descriptions of their purpose. In the second prototype, head direction helped determine when to offer a change, while manual input let developers apply it and reopen the original code. A separate open-ended demonstration with seven software-engineering researchers provided complementary feedback. Participants' accounts suggested that
    
[^44]: 从文字到属性：面向智能体原生科学、用 ARATest 检验研究论断

    From Prose to Properties: Testing Research Claims with ARATest for Agent-Native Science

    [https://arxiv.org/abs/2610.30495](https://arxiv.org/abs/2610.30495)

    该论文提出 ARATest，一个基于属性的测试库，通过将研究论断抽象为可执行的“属性骨架”并配合类型化声明、共享案例类型和三值判定语义进行自动化检验，使 AI 智能体产生的研究论断变得可测试、可证伪，从而解决验证速度跟不上论断产出速度的问题。

    

    AI 智能体现在能够运行实验并报告发现，因此研究产生论断的速度已经超过了研究者能够核查的速度。每个实证论断都隐含着一个必须在其所有案例上成立的属性，但它只用文字来陈述这一属性。如果没有明确的属性，任何测试都无法判定哪些证据可以证伪一个论断，因此验证无法跟上智能体产生论断的速度。为了使论断可测试，我们通过抽象出论断的“属性骨架”来近似论断的语义——属性骨架是一种在多个论断中反复出现的参数化关系。我们提出了 ARATest，一个基于属性的测试库，它将这些骨架作为可执行测试进行检验。类型化声明将论断绑定到骨架上，并固定该论断所比较的量、案例、范围和数值策略。共享的案例类型使每个生成器都以论断的统计单位提供案例。三值语义为每个属性赋予三种判定结果之一：成立、被违反或不确定。

    arXiv:2610.30495v1 Announce Type: cross  Abstract: AI agents now run experiments and report findings, so research produces claims faster than researchers can check them. Each empirical claim implies a property that must hold over its cases, but it states that property only in prose. Without an explicit property, no test can decide which evidence would falsify a claim, so validation cannot keep pace with the claims agents produce. To make claims testable, we approximate a claim's semantics by abstracting its property skeleton, a parameterized relation that recurs across claims. We present ARATest, a property-based testing library that checks these skeletons as executable tests. A typed declaration binds a claim to a skeleton and fixes the claim's compared quantities, cases, scope, and numerical policy. A shared case type makes every generator supply cases in the claim's statistical unit. A three-valued semantics assigns each property one of three verdicts: holds, violated, or inconclusi
    
[^45]: PreMaQ：在生成之前预测大语言模型生成代码的可维护性相关质量

    PreMaQ: Predicting Maintainability-Related Quality of LLM-Generated Code Before Generation

    [https://arxiv.org/abs/2610.05858](https://arxiv.org/abs/2610.05858)

    该论文提出PreMaQ方法，在LLM生成代码之前通过模型内部表示预测生成代码的可维护性相关质量指标（代码坏味道分数和可维护性指数），从而帮助开发者避免生成、审查和丢弃低质量代码的成本。

    

    随着大语言模型（LLM）的代码生成能力日益增强，在软件开发中采用生成的代码时，不仅需要评估其功能正确性，还需要评估其可维护性相关质量。如果这种质量能够在生成之前得到估计，开发人员就可以避免生成、审查和丢弃低质量代码的成本。尽管先前的工作已经表明LLM生成代码的功能正确性可以提前预测，但可维护性相关质量是否同样可以预测仍不清楚。我们提出了生成前可维护性相关质量预测（PreMaQ），该方法在大语言模型生成代码之前，从LLM的内部表示中预测生成代码的代码坏味道分数和可维护性指数。我们的评估涵盖了四个开源权重的大语言模型和四个Python代码生成基准，共包含2,695个任务。我们的结果表明

    arXiv:2610.05858v2 Announce Type: replace  Abstract: As large language models (LLMs) become increasingly capable of code generation, adopting generated code in software development requires assessing not only its functional correctness but also its maintainability-related quality. If such quality could be estimated before generation, developers could avoid the cost of generating, reviewing, and discarding low-quality code. Although prior work has shown that the functional correctness of the LLM-generated code can be predicted in advance, it remains unclear whether maintainability-related quality is similarly predictable. We introduce Pre-Generation Maintainability-Related Quality Prediction (PreMaQ), which predicts the Code Smell Score (CSS) and Maintainability Index (MI) of generated code from the internal representations of LLMs before generation. Our evaluation covers four open-weight LLMs and four Python code generation benchmarks, comprising 2,695 tasks in total. Our results show 
    
[^46]: Zero2Repo：编程智能体能否从零开始构建代码仓库？

    Zero2Repo: Can Coding Agents Build Repositories from Scratch?

    [https://arxiv.org/abs/2609.38269](https://arxiv.org/abs/2609.38269)

    提出 Zero2Repo 基准，通过语言无关的自动化流水线将真实的开源项目转化为“从零构建完整代码仓库”的任务，并以可执行验收测试和对抗性验证来严格评估编程智能体的从零构建能力。

    

    编程智能体越来越多地被要求从零构建软件，而非修补现有软件，然而针对从零构建代码仓库的基准测试大多局限于单一语言，并且依赖人工整理的任务。我们提出了 Zero2Repo，这是一个基准测试：智能体接收一份产品需求文档、一个接口契约和一个空的工作区，必须在该项目原生生态系统中交付一个完整的代码仓库。任务由一个与语言无关的任务生成流水线产出，该流水线将真实的、版本锁定的开源项目转换为行为规范、可复现的环境和隐藏的验收测试。每个任务都通过执行来验证：源自上游项目的参考实现必须通过测试，且对抗性验证必须证明这些测试能够拒绝错误的实现。评估在生产级编程智能体上进行，智能体运行于隔离容器中，在明确提交之前无法获得验收测试。

    arXiv:2609.38269v1 Announce Type: cross  Abstract: Coding agents are increasingly asked to build software rather than patch it, yet benchmarks for from-scratch repository construction are mostly limited to a single language and depend on manually curated tasks. We introduce Zero2Repo, a benchmark in which an agent receives a product requirements document, an interface contract, and an empty workspace, and must deliver a complete repository in the project's native ecosystem. Tasks are produced by a language-agnostic authoring pipeline that converts real, version-pinned open-source projects into behavioral specifications, reproducible environments, and hidden acceptance tests. Each task is validated by execution: a reference implementation derived from the upstream project must pass, and adversarial validation must show that the tests reject incorrect implementations. Evaluation runs production coding agents in isolated containers, withholds the acceptance tests until an explicit submiss
    
[^47]: LatentSift：面向软件工程智能体Token高效验证的策略状态过滤

    LatentSift: Policy-State Filtering for Token-Efficient Verification of Software Engineering Agents

    [https://arxiv.org/abs/2609.36371](https://arxiv.org/abs/2609.36371)

    LatentSift复用策略自身生成的隐藏状态构建正负样本库来过滤候选轨迹，无需额外的LLM验证推理，从而大幅降低软件工程智能体验证阶段的token消耗。

    

    测试时扩展通过生成多个候选轨迹并从中选出最佳轨迹来提升软件工程智能体的表现。然而，对这些长交互进行验证与选择所消耗的token可能与生成本身一样多。现有的混合工作流先使用基于LLM的无执行验证器在运行测试前过滤候选，这会对每条轨迹额外增加一次模型推理。我们提出LatentSift，这是一种无需消耗token、也无需执行的过滤器，它利用策略在生成候选时已经产生的隐藏状态来替代这一第一阶段。LatentSift通过推理、观察和函数调用状态来表示每个候选，将其与策略训练期间从成功和不成功轨迹中收集的正、负样本库进行比较，并将所得的距离分数与一个学习到的线性分数相融合，从而为后续基于执行的阶段保留有前景的候选。

    arXiv:2609.36371v1 Announce Type: cross  Abstract: Test-time scaling improves software engineering agents by generating multiple candidate trajectories and selecting the best one. Verifying and selecting among these long interactions can consume as many tokens as generation itself. Existing hybrid workflows first apply an LLM-based execution-free (EF) verifier to filter candidates before running tests, which adds another model pass over every trajectory. We introduce LatentSift, a token-free and execution-free filter that replaces this first stage with hidden states the policy already produces while generating the candidates. It represents each candidate through its reasoning, observation, and function-call states, compares them with positive and negative banks of such states collected from successful and unsuccessful trajectories during policy training, and fuses the resulting distance scores with a learned linear score to retain promising candidates for the execution-based stages. On
    
[^48]: TokenCast：预测LLM智能体执行过程中的Token消耗

    TokenCast: Forecasting Token Consumption During LLM Agent Execution

    [https://arxiv.org/abs/2609.35760](https://arxiv.org/abs/2609.35760)

    提出TokenCast方法，通过学习可组合的执行片段成本表示来预测LLM智能体执行任务时的Token消耗，并随执行进展动态刷新预测，无需额外的LLM调用。

    

    当大语言模型（LLM）智能体执行同一任务时，不同运行之间的Token消耗可能相差超过一个数量级。智能体根据工具反馈和中间结果选择下一步操作，而不断增长的上下文会持续膨胀每次后续调用的输入规模。因此，任务的总消耗在执行前难以预测，且预测必须随着运行的展开而不断修正。在本文中，我们提出TokenCast，它为每个执行片段学习一种可组合的成本表示，记录其自身的消耗以及其引入的上下文增长。将相邻片段组合起来可以得到一个累积估计，该估计能够捕捉后续每次调用重新读取早期片段上下文时所产生的额外输入成本。随着执行的展开，新观察到的证据会刷新预测，无需额外的LLM调用，平均累积预测时间为32.8（摘要在此处截断）。

    arXiv:2609.35760v2 Announce Type: replace-cross  Abstract: When a large language model (LLM) agent executes the same task, token consumption can vary by over an order of magnitude across runs. The agent chooses its next steps based on tool feedback and intermediate results, while the growing context steadily inflates the input size of every subsequent call. The total consumption of a task is therefore hard to predict before execution and the prediction must be revised as the run unfolds. In this paper, we propose TokenCast, which learns a composable cost representation for each execution segment, recording its own consumption and the context growth it introduces. Composing adjacent segments yields a cumulative estimate that captures the extra input cost incurred when context from earlier segments is re-read by every later call. As execution unfolds, newly observed evidence refreshes the forecast, requiring no additional LLM calls and incurring a mean cumulative prediction time of 32.8 
    
[^49]: IChart2Code：面向交互式图表代码生成的多模态大语言模型基准测试

    IChart2Code: Benchmarking Multimodal Large Language Models for Interactive Chart Code Generation

    [https://arxiv.org/abs/2609.32413](https://arxiv.org/abs/2609.32413)

    本文提出IChart2Code基准（含377个任务和1209个交互需求）以及基于浏览器的评估协议（含可执行性门槛及数据保真度、静态视觉正确性、交互正确性三个维度），以系统评估多模态大语言模型在交互式图表代码生成上的能力。

    

    交互式图表代码生成要求模型不仅能够重现参考图表的外观和底层数据，还要正确实现由指定用户交互触发的状态变化。现有的图表到代码基准主要关注静态输出，缺乏针对交互规范、浏览器执行和交互后验证的任务表示或评估协议。我们提出了IChart2Code，这是一个包含377个任务的基准，涵盖20种图表形式和13个数据族，并包含六大类的1209个交互需求。每个任务提供参考截图、任务局部数据和自然语言交互需求，目标输出为可执行的HTML/JavaScript代码。我们进一步开发了一种基于浏览器的评估协议，包含可执行性门槛以及三个基于评分细则的维度：数据保真度、静态视觉正确性和交互正确性。该协议用于测试运行时的可行性、一致性……

    arXiv:2609.32413v2 Announce Type: replace  Abstract: Interactive chart code generation requires models to reproduce a reference chart's appearance and underlying data and correctly implement the state changes triggered by specified user interactions. Existing chart-to-code benchmarks focus on static outputs and lack task representations or evaluation protocols for interaction specification, browser execution, and post-interaction verification. We introduce IChart2Code, a benchmark comprising 377 tasks across 20 chart forms and 13 data families, with 1209 interaction requirements in six families. Each task provides a reference screenshot, task-local data, and natural-language interaction requirements, with executable HTML/JavaScript code as the target output. We further develop a browser-based evaluation protocol with an Executability gate and three rubric-guided dimensions: Data Fidelity, Static Visual Correctness, and Interaction Correctness. The protocol tests runtime viability, cons
    
[^50]: 面向软件工程中人机协作的自主性感知元模型

    An Autonomy Aware Metamodel for Human AI Collaboration in Software Engineering

    [https://arxiv.org/abs/2609.06720](https://arxiv.org/abs/2609.06720)

    本文提出了一种自主性感知的元模型，将软件工程中人机协作的自主性视为由任务、上下文和协作模式决定的动态权限分配，并通过任务执行、任务分解、任务发起和协作重构四个权限维度加以形式化。

    

    人工智能正在将软件工程从工具支持的过程转变为AI优先的协作模式，在这种模式中，权限在人类与人工智能参与者之间动态分配。然而，现有的方法工程方法假设静态的、以人为中心的控制，对于显式捕捉不断演变的自主性提供的支持有限。本文提出了自主性感知方法工程的愿景，提出了一种元模型，该模型将自主性视为不是参与者的固定属性，而是由任务、上下文和协作模式所决定的派生的、依赖情境的权限分配。该元模型通过四个权限维度对自主性进行形式化：任务执行、任务分解、任务发起和协作重构。通过对一个多智能体需求分析工具的分析性实例化，我们展示了该元模型如何支持动态权限分配。

    arXiv:2609.06720v2 Announce Type: replace  Abstract: Artificial Intelligence (AI) is shifting software engineering from tool-supported processes towards AI-first collaboration, where authority is dynamically distributed across human and artificial actors. However, existing method engineering approaches assume static, human-centric control and provide limited support explicitly capturing evolving autonomy. This paper presents a vision for autonomy-aware method engineering by proposing a metamodel that treats autonomy not as a fixed property of an actor, but as a derived, situation-dependent authority assignment determined by task, context, and collaboration pattern. The metamodel formalizes autonomy through four authority dimensions: task execution, task decomposition, task initiation, and collaboration reconfiguration. Through an analytical instantiation with a multi-agent requirements analysis tool, we illustrate how the metamodel supports dynamic authority assignment. This work provi
    
[^51]: Change2Task：从仓库变更到可执行的编码智能体任务与环境

    Change2Task: From Repository Changes to Executable Coding Agent Tasks and Environments

    [https://arxiv.org/abs/2607.28591](https://arxiv.org/abs/2607.28591)

    Change2Task 提出了一个基于仓库历史的系统，能够将已合并的拉取请求自动转换为健康现代代码版本上经过验证的可执行编码智能体任务与环境，为编码智能体的训练、基准测试和持续评估提供可扩展的数据供给。

    

    扩展编码智能体需要持续供给可执行的数据，用于训练、基准测试和持续评估。每个任务必须将真实的软件状态与任务规范、开发工具和可靠的验证相结合。为了扩大这一供给，我们提出了 Change2Task，这是一个基于仓库历史的系统，它将已合并的拉取请求（PR）转换为同一仓库健康现代版本上经过验证的任务。它将历史证据与演进的代码进行对齐，通过补丁反转、代码映射或智能体重建三种方式重建任务状态，并验证从健康基础状态到任务状态再到恢复状态的完整生命周期。通过从维护良好的环境中推导出多个基于开发者证据的任务，Change2Task 为编码智能体的训练和评估提供了可执行数据，同时减少了重复的环境搭建、存储和任务构建成本。我们评估了五个编码智能体……（原文截断）

    arXiv:2607.28591v2 Announce Type: replace-cross  Abstract: Scaling coding agents requires a continuing supply of executable data for training, benchmarking, and continuous evaluation. Each task must couple a realistic software state with a specification, development tools, and reliable verification. To expand this supply, we present Change2Task, a system grounded in repository history that converts merged pull requests (PRs) into verified tasks on healthy modern revisions of the same repository. It aligns historical evidence with evolved code, reconstructs task states through Patch Reversal, Code Mapping, or Agent Reconstruction, and validates the lifecycle from a healthy base to a task state and a restored state. By deriving multiple tasks grounded in developer evidence from maintained environments, Change2Task provides executable data for coding agent training and evaluation while reducing repeated environment setup, storage, and task construction effort. We evaluate five coding agen
    
[^52]: MindForge：通过无源代码程序合成教会小型语言模型全生命周期软件工程

    MindForge: Teaching Small Language Models Whole-Life-Cycle Software Engineering via Source-Free Program Synthesis

    [https://arxiv.org/abs/2607.27146](https://arxiv.org/abs/2607.27146)

    MindForge提出一个自动化流水线，将开源命令行程序转换为仅暴露编译可执行文件的无源代码训练环境，覆盖软件工程全生命周期，并利用GLM-5.2教师智能体生成的程序合成轨迹来微调小型语言模型。

    

    编程智能体在修改现有代码库的软件工程任务（包括修复bug和实现功能）方面已取得重大进展。然而，从零开始构建一个完整的程序仍然是一个重大挑战。其中一个障碍是缺乏针对这种从零开始场景、覆盖整个软件工程生命周期的可扩展训练环境，因为现有的环境构建框架仅关注软件开发中的单一阶段。为了填补这一空白，我们提出了MindForge——一个自动化流水线，它将开源命令行程序转换为无源代码环境，这些环境仅暴露编译后的参考可执行文件及其文档。利用MindForge，我们从与ProgramBench中不相交的代码仓库构建了训练环境，并策划了一套高质量的数据配方，其中包含使用GLM-5.2作为教师智能体生成的程序合成轨迹。通过对Qwen3进行微调（摘要在此处截断）

    arXiv:2607.27146v2 Announce Type: replace-cross  Abstract: Coding agents have made substantial progress on software engineering tasks that modify existing codebases, including bug fixing and feature implementation. However, constructing a complete program from scratch remains a major challenge. One obstacle is the lack of scalable training environments for this from-scratch setting, spanning the whole software engineering life cycle, as existing environment-construction frameworks focus only on a single phase in software development. To address this gap, we introduce MindForge, an automated pipeline that converts open-source command-line programs into source-free environments that expose only a compiled reference executable and its documentation. Using MindForge, we construct training environments from repositories disjoint from those in ProgramBench, and curate a high-quality data recipe consisting of program synthesis trajectories using GLM-5.2 as the teacher agent. Fine-tuning Qwen3
    
[^53]: CodeNib：一种为编程智能体提供仓库上下文的多视图数据系统

    CodeNib: A Multi-View Data System for Serving Repository Context to Coding Agents

    [https://arxiv.org/abs/2607.25431](https://arxiv.org/abs/2607.25431)

    CodeNib 是首个将同一代码提交的词汇、稠密和结构视图编译在统一清单与源地址契约之下的多视图数据系统，使编程智能体能够相互校验预计算结果并通过单一成本可见的运行时获得搜索、导航和有界上下文服务。

    

    增量代码索引可以在每次更新中都无错误地完成，却仍有一半的时间返回错误的图。编程智能体依赖这类复用的视图进行搜索和导航，然而提供这些视图的系统从未衡量过预计算的答案在哪些地方可以替代可信的路径：定位智能体为每个任务重建图，工具服务器为每个请求查询实时语言服务器，而代码智能数据库服务于开发者而非智能体。CodeNib 是一个使这种衡量成为可能的多视图数据系统。它是首个在单一清单与源地址契约之下编译同一提交的词汇、稠密和结构视图的系统，使词汇命中、图中的出现和稠密块能够相互对照，并与重建结果或实时服务器进行核对，同时通过一个成本可见的运行时为智能体提供搜索、导航和有界上下文。比较实验推翻了三个假设。

    arXiv:2607.25431v2 Announce Type: replace  Abstract: An incremental code index can complete every update without error and still return the wrong graph half the time. Coding agents depend on such reused views for search and navigation, yet the systems that supply them never measure where a precomputed answer may stand in for the trusted route: localization agents rebuild a graph per task, tool servers query a live language server per request, and code-intelligence databases serve developers, not agents.   CodeNib is a multi-view data system that makes that measurement possible. It is the first to compile lexical, dense, and structural views of one commit behind a single manifest and source-address contract, so that a lexical hit, a graph occurrence, and a dense block can be checked against each other and against a rebuild or a live server, and it serves search, navigation, and bounded context to agents through one cost-visible runtime.   The comparisons overturn three assumptions. Exec
    
[^54]: 通过二进制操作对整个Linux发行版发起的信任传递攻击

    Trusting-Trust Attack against an Entire Linux Distribution through Binary Manipulation

    [https://arxiv.org/abs/2607.24888](https://arxiv.org/abs/2607.24888)

    该论文证明信任传递攻击并非编译器所特有——仅篡改一个普通的ELF处理工具GNU strip，即可在NixOS发行版的完整引导过程中植入自我传播的后门，最终感染整个发行版安装程序中几乎所有的二进制文件。

    

    Ken Thompson提出的信任传递攻击，即被入侵的编译器为其构建的程序植入后门，并在后续重新编译自身时复制该后门，被广泛认为是编译器特有的威胁。我们证明事实并非如此。我们围绕GNU strip构建了一个完整的信任传递攻击——GNU strip是一个既不检查也不生成源代码的普通构建工具——攻击仅通过对已生成的ELF文件进行操作来实现。在NixOS Linux发行版的引导过程中，二进制种子中单个被篡改的strip会植入一个有效载荷，该载荷从一代strip传播到下一代，并在种子离开依赖闭包之后仍然存续于最终的标准环境中。在一个真实的nixpkgs修订版上，该攻击成功且无故障地构建了一个完整的图形化安装程序，并对其几乎所有的二进制文件植入后门，使被颠覆的软件包能够执行任意恶意行为。

    arXiv:2607.24888v2 Announce Type: replace-cross  Abstract: Ken Thompson's trusting-trust attack, in which a compromised compiler backdoors the programs it builds and reproduces the backdoor in subsequent rebuilds of itself, is widely regarded as a threat specific to compilers. We show that it is not. We construct a complete trusting-trust attack around GNU strip, an ordinary build utility that neither inspects nor generates source code, using only manipulations of finished ELF files. In the bootstrap of the NixOS Linux distribution, a single tampered strip in the binary seed implants a payload that propagates from one generation of strip to the next and survives into the final standard environment after the seed leaves the dependency closure. On a real nixpkgs revision, the attack builds a complete graphical installer without failures and backdoors almost every one of its binaries, enabling arbitrary malicious behavior of the subverted packages.
    
[^55]: 从以人为中心到智能体化代码评审：不同世代生成式AI技术对评审质量的影响

    From Human-Centric to Agentic Code Review: The Impact of Different Generations of Generative AI Technology on Review Quality

    [https://arxiv.org/abs/2607.13196](https://arxiv.org/abs/2607.13196)

    该论文通过对207个GitHub项目横跨三个代码评审时代（以人为中心、LLM辅助、智能体化）的102万个拉取请求进行大规模实证研究，首次揭示了不同世代生成式AI技术对代码评审质量与效率的影响，并识别出三种AI评审者采用实践。

    

    代码评审有助于在代码集成之前维护软件质量，但它也给人类评审者带来了相当大的工作负担。随着生成式人工智能逐渐融入软件开发，代码评审正在从以人工为主的评审过程，转向由大语言模型（LLM）评审者和AI智能体评审者与人类评审者共同参与的AI支持式评审过程。然而，我们仍然缺乏关于这一转变如何影响评审效率和评审质量的实证证据。在本文中，我们研究了来自207个GitHub项目的102万个经过评审的拉取请求，这些项目跨越了三个代码评审时代：以人为中心的评审、LLM辅助评审和智能体化代码评审。我们识别出三种AI评审者采用实践：渐进式AI采用、快速LLM采用和快速AI智能体采用。我们进一步将拉取请求的评审讨论建模为评审者交互序列，以刻画……

    arXiv:2607.13196v2 Announce Type: replace  Abstract: Code review helps maintain software quality before code integration, but it also imposes a substantial workload on human reviewers. As generative artificial intelligence becomes part of software development, code review is shifting from a primarily human review process toward AI-supported review processes in which large language model (LLM) reviewers and AI agent reviewers participate alongside human reviewers. However, we still lack empirical evidence on how this transition affects review efficiency and review quality. In this paper, we study 1.02 million reviewed pull requests from 207 GitHub projects that transition across three code review eras: human-centric review, LLM-assisted review, and agentic code review. We identify three AI reviewer adoption practices: Gradual AI Adoption, Rapid LLM Adoption, and Rapid AI Agent Adoption. We further model pull request review discussions as reviewer interaction sequences to characterize ho
    
[^56]: 交互式自动驾驶车辆的自动化测试

    Automatic Testing of Interacting Autonomous Vehicles

    [https://arxiv.org/abs/2607.12452](https://arxiv.org/abs/2607.12452)

    本文提出EVITA方法，利用多目标优化自动生成能触发多辆自动驾驶车辆之间多样化交互且复杂度最低的测试场景，以发现单车辆测试方法所遗漏的关键行为。

    

    arXiv:2607.12452v3 公告类型：替换 摘要：自动驾驶车辆（AV）必须经过充分测试，以满足高安全标准，避免危及其乘客和道路使用者的安全。基于场景的测试在虚拟仿真环境中实现驾驶场景，是实地测试的一种经济高效的替代方案。大多数基于场景的测试方法都是为测试单个自动驾驶车辆而设置环境和周围交通。最近的研究表明，测试单车辆场景的方法会遗漏由多辆自动驾驶车辆之间交互所产生的关键行为。测试由多方向交互产生的场景的有效方法必须应对多辆自动驾驶车辆的存在所进一步加剧的组合爆炸问题。在本文中，我们提出了EVITA，一种利用多目标优化来生成能够触发自动驾驶车辆之间多重且多样化交互、同时将场景复杂度降至最低的方法。EVITA能够实现有效的测试……

    arXiv:2607.12452v3 Announce Type: replace  Abstract: Autonomous vehicles (AVs) must be thoroughly tested to meet high safety standards and avoid endangering both their passengers and road users. Scenario-based testing implements driving scenarios in virtual simulation environments as a cost-effective alternative to field testing. Most scenario-based testing approaches set the environment and the surrounding traffic for testing a single AV. Recent studies show that approaches that test single-AV scenarios miss critical behaviors that emerge from interactions among multiple AVs. Effective approaches to test scenarios that emerge from n-way interactions must address the combinatorial explosion that the presence of multiple AVs further exacerbates. In this paper, we propose EVITA, an approach that leverages multi-objective optimization to generate scenarios that trigger multiple and diverse interactions among AVs while minimizing the complexity of the scenarios. EVITA enables effective tes
    
[^57]: 我们能信任单次运行吗？测量与管理软件工程优化中的不稳定性

    Can We Trust One Run? Measuring and Managing Instability in SE Optimization

    [https://arxiv.org/abs/2607.10420](https://arxiv.org/abs/2607.10420)

    本文研究了软件工程优化器多次运行结果的不稳定性，发现组合标注预算、采集策略、模型复杂度和分裂准则的优选设置可将平均推荐变异性降低21%，并提出容差感知一致性度量（TAAM）来评估预测一致性。

    

    同一软件工程（SE）优化器的重复运行可能产生不同的模型和推荐结果，但不同的模型是否必然导致不同的结果？我们使用主动学习优化器在127个优化数据集上研究了这个问题，每个数据集进行20次独立运行。在41%的数据集上，推荐质量的标准差至少达到原始数据集标准差的一半。我们考察了四种潜在的不稳定性来源：标注预算、采集策略、模型复杂度和分裂准则。将优选设置组合起来，可使平均推荐变异性降低21%，并在127个数据集中的87个上取得改进。精炼后的配置在119个数据集上的推荐质量也排名第一。尽管有这些改进，学习到的决策树之间的结构相似性变化不大。我们的容差感知一致性度量（TAAM）表明预测一致性增加……（摘要在此处截断）

    arXiv:2607.10420v2 Announce Type: replace-cross  Abstract: Repeated runs of the same software engineering (SE) optimizer can yield different models and recommendations. But do different models necessarily lead to different outcomes? We investigated this question using an active-learning optimizer across 127 optimization datasets, with 20 independent runs per dataset. On 41\% of datasets, the standard deviation of recommendation quality is at least half that of the original dataset. We examine four potential sources of instability: labeling budget, acquisition strategy, model complexity, and splitting criterion. Combining the preferred settings reduces mean recommendation variability by 21\%, with improvements on 87 of 127 datasets. The refined configuration ranks first in recommendation quality on 119 datasets as well. Despite these improvements, structural similarity between learned trees changes little. Our Tolerance-Aware Agreement Measure (TAAM) shows that prediction agreement incr
    
[^58]: 安全的假象：AI与人类C++代码的多层级验证

    The Illusion of Safety: Multi-Tier Verification of AI vs. Human C++ Code

    [https://arxiv.org/abs/2607.00107](https://arxiv.org/abs/2607.00107)

    该论文构建了包含8,918个C++程序的VULBENCH-CPP基准，通过功能测试、静态分析、动态分析和有界模型检验四个层级系统对比AI与人类编写的代码，揭示了仅依赖静态分析会带来“安全的假象”。

    

    随着大语言模型（LLM）越来越多地被部署用于系统编程，其生成安全C++代码的能力仍然是一个关键问题。然而，大多数针对AI生成代码的安全评估仅依赖静态分析，而静态分析只会标记警告，既无法确认运行时违规，也无法对未经测试的代码路径进行推理。本研究探讨开放权重LLM生成的C++代码在可测量程度上是否比人类编写的代码更不安全，以及常用的验证工具是否对风险有一致的判断。我们提出了VULBENCH-CPP，这是一个包含8,918个C++程序的基准数据集，这些程序由三个开放权重LLM（Gemma 3 27B IT、LLaMA 3.3 70B Instruct、Qwen 2.5 Coder 32B Instruct）与人类作者在851个竞赛编程任务上生成。每个程序均通过四个验证层级进行标注：功能测试、静态分析（cppcheck、clang-tidy）、动态分析（ASan/UBSan）以及有界模型检验（ESBMC）。在静态分析下，两者看起来同等……（原文摘要在此处被截断）

    arXiv:2607.00107v4 Announce Type: replace  Abstract: As large language models (LLMs) are increasingly deployed for systems programming, their ability to generate secure C++ code remains a critical concern. Yet most security evaluations of AI-generated code rely on static analysis alone, which flags warnings without confirming runtime violations or reasoning about untested paths. This study investigates whether C++ code generated by open-weight LLMs is measurably less safe than human-written code, and whether common verification tools agree on the risk. We introduce VULBENCH-CPP, a benchmark of 8,918 C++ programs from three open-weight LLMs (Gemma 3 27B IT, LLaMA 3.3 70B Instruct, Qwen 2.5 Coder 32B Instruct) and human authors across 851 competitive-programming tasks. Each program is annotated by four verification tiers: functional testing, static analysis (cppcheck, clang-tidy), dynamic analysis (ASan/UBSan), and bounded model checking (ESBMC). Under static analysis the two look equall
    
[^59]: 面向Python应用程序的跨生态系统漏洞分析

    Cross-Ecosystem Vulnerability Analysis for Python Applications

    [https://arxiv.org/abs/2603.18693](https://arxiv.org/abs/2603.18693)

    该论文提出通过两种互补的确定性技术精确恢复Python包中捆绑原生库的来源信息（上游项目、版本及操作系统包），从而解决现有扫描器在跨生态系统漏洞分析中漏报和误报的问题。

    

    Python包经常捆绑第三方原生库（例如OpenSSL），这种做法被称为“供应商化”（vendoring）。识别这些库中的漏洞具有挑战性，因为当前的扫描器要么忽略被供应商化的库，导致漏报（假阴性）；要么忽略其来源，由于遗漏了操作系统发行版向后移植的安全修复而导致误报（假阳性）。我们证明了准确的跨生态系统漏洞分析需要每个被供应商化的二进制文件的精确来源：其上游项目和版本，以及在适用情况下的特定操作系统包及其版本。我们使用两种互补的技术确定性地恢复来源。对于从操作系统包复制的二进制文件，Python打包工具会重写元数据但保持可执行代码不变，我们对这些代码进行哈希，并将其与历史操作系统包工件进行匹配。对于从源代码构建的库，我们生成针对每个库的动态分析规则来提取版本信息

    arXiv:2603.18693v3 Announce Type: replace-cross  Abstract: Python packages often bundle third-party native libraries (e.g., OpenSSL), a practice known as vendoring. Identifying vulnerabilities in these libraries is challenging because current scanners either ignore vendored libraries, causing false negatives, or ignore their origin, causing false positives by missing security fixes backported by OS distributions.   We show that accurate cross-ecosystem vulnerability analysis requires the exact provenance of each vendored binary: its upstream project and version, and, when applicable, the specific OS package and version. We recover provenance deterministically using two complementary techniques. For binaries copied from OS packages, Python packaging tools rewrite metadata but leave executable code unchanged. We hash this code and match it against historical OS package artifacts. For libraries built from source, we generate per-library dynamic analysis rules that extract the version thro
    
[^60]: SRCode：通过词元级奖励学习生成安全代码

    SRCode: Learning to Generate Secure Code via Token-Level Rewards

    [https://arxiv.org/abs/2602.23407](https://arxiv.org/abs/2602.23407)

    该论文提出Vul2Safe框架与SRCode训练方法，利用LLM自我反思从真实漏洞构建高质量安全数据集，并首创在强化学习中引入词元级奖励，使模型能够学习细粒度安全模式从而生成更安全的代码。

    

    大型语言模型（LLM）在代码生成方面已展现出强大的能力，但其生成的代码仍然容易存在安全漏洞。现有方法普遍存在两个关键局限：高质量安全数据的稀缺以及强化学习奖励信号的粗粒度性。为应对这些挑战，我们提出了Vul2Safe，一个全新的安全代码生成框架，它利用LLM自我反思从真实世界的漏洞中构建高置信度的修复配对，并进一步生成多样化的隐式提示来构建PrimeVul+数据集。同时，我们引入了SRCode，一个新颖的训练框架，开创性地在面向代码安全的强化学习中使用词元级奖励，使模型在训练过程中能够持续关注并强化关键的细粒度安全模式。与传统的实例级奖励方案相比，我们的方法能够……

    arXiv:2602.23407v2 Announce Type: replace-cross  Abstract: Large language models (LLMs) have demonstrated strong capabilities in code generation, yet they remain prone to producing security vulnerabilities. Existing approaches commonly suffer from two key limitations: the scarcity of high-quality security data and coarse-grained reinforcement learning reward signals. To address these challenges, we propose Vul2Safe, a new secure code generation framework that leverages LLM self-reflection to construct high-confidence repair pairs from real-world vulnerabilities, and further generates diverse implicit prompts to build the PrimeVul+ dataset. Meanwhile, we introduce SRCode, a novel training framework that pioneers the use of token-level rewards in reinforcement learning for code security, which enables the model to continuously attend to and reinforce the critical fine-grained security patterns during training. Compared with traditional instance-level reward schemes, our approach allows f
    
[^61]: 代码行间的解读：论自我承认的技术债务在安全分析中的应用

    Reading Between the Code Lines: On the Use of Self-Admitted Technical Debt for Security Analysis

    [https://arxiv.org/abs/2602.03470](https://arxiv.org/abs/2602.03470)

    本研究首次系统性地探讨了自我承认的技术债务（SATD）中编码的安全信息如何为静态分析工具（SATs）提供互补性安全洞察，从而增强漏洞检测的覆盖率和准确性。

    

    arXiv:2602.03470v2 公告类型：交叉替换 摘要：静态分析工具（SATs）是安全工程活动的核心，因为它们能够在无需执行代码的情况下早期识别代码弱点。然而，其有效性常常受到高误报率和漏洞类别覆盖不全的限制。同时，开发人员经常在软件工件（如代码注释）中记录与安全相关的捷径和妥协，作为自我承认的技术债务（SATD）。尽管先前的研究已认识到SATD是安全信息的丰富来源，但在SAT辅助的安全分析中是否以及如何利用它仍不清楚。目标：本研究探讨SATD中编码的安全相关信息是否以及如何为SATs提供补充性的安全洞察。方法：我们采用混合方法，包括（i）使用三个SATs分析一个手动策展的、带有SATD注释的漏洞数据集，以及（ii）（此处原文未完整，但根据上下文推断为后续分析步骤）。

    arXiv:2602.03470v2 Announce Type: replace-cross  Abstract: Static Analysis Tools (SATs) are central to security engineering activities, as they enable early identification of code weaknesses without requiring execution. However, their effectiveness is often limited by high false-positive rates and incomplete coverage of vulnerability classes. At the same time, developers frequently document security-related shortcuts and compromises as Self-Admitted Technical Debt (SATD) in software artifacts, such as code comments. While prior work has recognized SATD as a rich source of security information, it remains unclear whether -and in what ways- it is utilized during SAT-aided security analysis. OBJECTIVE: This work explores whether and how the security-related information encoded in SATD provides complementary security insights to SATs. METHOD: We followed a mixed-methods approach comprising (i) the analysis of a manually curated, SATD-annotated vulnerability dataset using three SATs and (ii
    
[^62]: PMDetector：利用大语言模型与程序分析检测DeFi中的价格操纵

    PMDetector: Detecting Price Manipulation in DeFi using Large Language Models and Program Analysis

    [https://arxiv.org/abs/2510.21272](https://arxiv.org/abs/2510.21272)

    PMDetector提出了一种将静态污点分析与大语言模型推理相结合的混合框架，通过形式化攻击模型和三阶段流水线主动检测DeFi智能合约中的价格操纵漏洞，克服了传统方法依赖已知攻击模式、无法识别新型变体的局限。

    

    去中心化金融（DeFi）智能合约管理着数十亿美元的资金，使其成为漏洞利用攻击的主要目标。价格操纵漏洞（通常通过闪电贷实施）是一类破坏性极强的攻击，会造成重大的财务损失。现有的检测方法存在局限：被动式方法只能在攻击发生后才进行分析，而主动式静态分析工具则依赖于僵化的、预定义的启发式规则，限制了其适应性。两者都依赖于已知的攻击模式，无法识别新型攻击变体，也难以理解复杂的经济逻辑。我们提出了PMDetector，这是一个将静态分析与基于大语言模型（LLM）推理相结合的混合框架，用于主动检测价格操纵漏洞。我们的方法采用形式化攻击模型和三阶段流水线：首先，静态污点分析识别潜在易受攻击的代码路径；其次，一个两阶段的LLM过程通过分析防御机制对路径进行过滤……

    arXiv:2510.21272v3 Announce Type: replace-cross  Abstract: Decentralized Finance (DeFi) smart contracts manage billions of dollars, making them a prime target for exploits. Price manipulation vulnerabilities, often via flash loans, are a devastating class of attacks causing significant financial losses. Existing detection methods are limited. Reactive approaches analyze attacks only after they occur, while proactive static analysis tools rely on rigid, predefined heuristics, limiting adaptability. Both depend on known attack patterns, failing to identify novel variants or comprehend complex economic logic. We propose PMDetector, a hybrid framework combining static analysis with Large Language Model (LLM)-based reasoning to proactively detect price manipulation vulnerabilities. Our approach uses a formal attack model and a three-stage pipeline. First, static taint analysis identifies potentially vulnerable code paths. Second, a two-stage LLM process filters paths by analyzing defenses a
    
[^63]: 开发者与大语言模型的对话：交互行为与生成代码质量的实证研究

    Developer-LLM Conversations: An Empirical Study of Interactions and Generated Code Quality

    [https://arxiv.org/abs/2509.10402](https://arxiv.org/abs/2509.10402)

    该研究构建了包含58万余个真实开发者-LLM对话和170万代码片段的大规模数据集CodeChat，系统揭示了开发者与LLM交互的话题分布，以及生成代码质量随对话轮次的演变规律。

    

    大语言模型（LLM）越来越多地被开发者用于对话式编程辅助，包括代码生成、技术问题解答和迭代式问题求解。然而，关于开发者与LLM讨论的主题、交互模式在不同任务间如何变化，以及生成代码的质量如何随对话轮次演变，目前仍缺乏实证证据。为解决这一问题，我们构建了CodeChat，这是一个源自WildChat的大规模数据集。CodeChat包含587,568个真实的开发者-LLM对话和170万个代码片段，涵盖20多种编程语言。我们识别了开发者提出的话题，并考察了他们在不同话题上的参与度差异。随后，我们评估了五种编程语言（即Python、JavaScript、C++、Java和C#）所生成代码的质量，并分析了质量问题如何随对话轮次演变。我们发现开发者最常寻求帮助……（摘要原文在此处截断）

    arXiv:2509.10402v2 Announce Type: replace  Abstract: Large Language Models (LLMs) are increasingly used by developers for conversational coding assistance, including code generation, technical questions, and iterative problem solving. However, limited empirical evidence exists on the topics developers discuss with LLMs, how interaction patterns vary across tasks, and how the quality of generated code changes across conversational turns. To address this, we construct CodeChat, a large-scale dataset derived from WildChat. CodeChat contains 587,568 real-world developer-LLM conversations and 1.7 million code snippets across more than 20 programming languages. We identify the topics developers raise and examine how their engagement varies across topics. We then assess the quality of generated code across five programming languages (i.e., Python, JavaScript, C++, Java, and C#) and analyze how quality issues evolve across conversational turns. We find that developers most frequently seek help
    
[^64]: 揭示隐藏的代理智能合约以发现以太坊中的冲突漏洞

    Uncovering Hidden Proxy Smart Contracts for Finding Collision Vulnerabilities in Ethereum

    [https://arxiv.org/abs/2409.13563](https://arxiv.org/abs/2409.13563)

    提出了自动化跨合约分析器Proxion，突破了以往工作仅限于有源代码或历史交易合约的覆盖局限，能够全面识别以太坊中所有代理智能合约及其函数冲突和存储冲突漏洞。

    

    代理设计模式允许以太坊智能合约同时具有不可变性和可升级性，其中原始合约被拆分为包含数据存储的代理合约和包含实现逻辑的逻辑合约。这种架构已知存在安全问题，即代理合约与逻辑合约之间的函数冲突和存储冲突，并在真实世界事件中已被利用来窃取用户价值数百万美元的数字资产。针对这一问题，以往多项工作试图识别以太坊中的代理合约并检测其冲突。然而，由于覆盖范围有限，它们均存在不足，通常仅将分析局限于具有可用源代码或历史交易的合约。为弥补这一差距，我们提出了Proxion，一个自动化的跨合约分析器，能够识别以太坊中所有的代理智能合约及其冲突。

    arXiv:2409.13563v2 Announce Type: replace-cross  Abstract: The proxy design pattern allows Ethereum smart contracts to be simultaneously immutable and upgradeable, in which an original contract is split into a proxy contract containing the data storage and a logic contract containing the implementation logic. This architecture is known to have security issues, namely function collisions and storage collisions between the proxy and logic contracts, and has been exploited in real-world incidents to steal users' millions of dollars worth of digital assets. In response to this concern, several previous works have sought to identify proxy contracts in Ethereum and detect their collisions. However, they all fell short due to their limited coverage, often restricting analysis to only contracts with available source code or past transactions.   To bridge this gap, we present Proxion, an automated cross-contract analyzer that identifies all proxy smart contracts and their collisions in Ethereum
    

