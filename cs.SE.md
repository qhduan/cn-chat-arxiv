# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [LoRA Fine-Tuning of Small Language Models for CWE-Aware Software Vulnerability Detection: A Comparative Study of Four Instruction-Tuned Models](https://arxiv.org/abs/2612.47034) | 该研究在CWE增强的C/C++语料库上对四种指令微调小语言模型分别进行LoRA微调，以低计算成本实现函数级软件漏洞检测，使平均分类准确率提升15.4个百分点。 |
| [^2] | [TUIBench: A Reproducible Benchmark for Textual User Interface Issue Resolution](https://arxiv.org/abs/2612.46986) | 提出了 TUIBench，一个包含 110 个来自真实 TUI 错误报告、经严格验证的问题解决实例的可复现基准测试，用于理解和评估真实世界中基于终端的文本用户界面的问题修复能力。 |
| [^3] | [RealCodeBench: Bridging the Gap Between Coding Agent Benchmarks and Real-World Experience](https://arxiv.org/abs/2612.46964) | RealCodeBench是一个由100个真实多轮会话重构而成的交互式编程智能体基准，通过基于范围的逐轮验证和生命周期分数评估智能体在需求动态演变场景下的可靠性，发现即便最强的智能体也只有22%的场景能完全满足所有要求。 |
| [^4] | [Language-Based Partition Testing](https://arxiv.org/abs/2612.46945) | 该论文提出基于语言的分区测试方法，仅从文法和约束中自动推断有效输入的等价类，使模糊测试生成器能够系统地覆盖各种输入类别，避免常见类重复和稀有类遗漏。 |
| [^5] | [InStep: Inline Non-intrusive Step Token for Error Prediction](https://arxiv.org/abs/2612.46940) | InStep 是一种仅含 0.31M 可训练参数的轻量级探针，通过在每步插入两个训练标记，使冻结的大模型在生成推理步骤的同时即时判断步骤正误，性能超越了参数量是其 26 倍的探针和过程奖励模型。 |
| [^6] | [Safe in Words, Not in Deeds: Measuring the Stated-to-Enacted Safety Gap in Agentic Systems](https://arxiv.org/abs/2612.46899) | 提出SESA测试来量化智能体口头声称的安全立场与其实际工具执行行为之间的差距，在356个可执行案例和12个模型的评估中发现60.8%存在安全差距，表明仅靠结果安全无法全面衡量模型的安全性。 |
| [^7] | [REDKNOT-MLA: Cross-Prefix Deep-State Reuse for Multi-Agent Systems on DeepSeek-V4.1-Flash](https://arxiv.org/abs/2612.46785) | REDKNOT-MLA提出了一种非侵入式的跨前缀深层状态复用运行时，通过识别并复用多智能体DAG工作流中不同角色提示词背后共享的文件、工具输出和检索文档状态，在DeepSeek-V4.1-Flash上实现了不损失精度的超低成本多智能体推理。 |
| [^8] | [Tell Only What You Know: An Empirical Study of How Coding-Agent Harnesses Report Interrupted Tool Calls](https://arxiv.org/abs/2612.46686) | 该研究提出编码智能体执行框架应在历史中保留所有已启动的工具调用并如实报告已知信息（不多不少）的原则，并通过HarnessCheck自动化测试平台发现15个主流框架在226个测试场景中有144个违反该原则，最常见问题是夸大其已知信息。 |
| [^9] | [Understanding Optimization Bugs Across GCC and LLVM: An Empirical Study of Failures and Reproducibility](https://arxiv.org/abs/2612.46677) | 本文对 GCC 和 LLVM 两大编译器中的优化缺陷进行了系统的跨编译器实证研究，考察缺陷的呈现方式、复现工件的保留情况以及历史失败案例的可复现性，为面向优化的编译器测试研究奠定了实证基础。 |
| [^10] | [FuzzLang: Coverage-Directed Acquisition of Paired Compilation-Error Data](https://arxiv.org/abs/2612.46666) | FuzzLang 提出了一种以诊断为覆盖率导向的源代码变异方法，自动构建“编译错误程序与其可编译原始版本”成对配对的数据集，将覆盖的诊断种类从 694 种提升至 2,657 种范围内的 910 种。 |
| [^11] | [Tuned to Fail: Attacker-Readable Blind Spots from Tuning Public Detection Rules](https://arxiv.org/abs/2612.46653) | 该论文首次对公开SigmaHQ检测规则库九年间因添加排除项而产生的攻击者可读检测盲区进行了系统量化，发现约35.4%的排除项可被攻击者利用，且其中86.1%的路径类排除项无需特权即可满足，从而揭示了公开规则调优带来的系统性安全风险。 |
| [^12] | [Beyond SDK Upgrades: Migration Responses and Protocol Support in the MCP Ecosystem](https://arxiv.org/abs/2612.46586) | 该研究挖掘了32,939个GitHub仓库以分析MCP协议v2 SDK发布后的迁移响应，发现升级信号并不等于真实迁移——至少8.6%的TypeScript v2服务器仍仅支持遗留协议，且添加兼容性修复的仓库采用v2信号的比例与对照组相近。 |
| [^13] | [ExecSafe: Benchmarking and Verifying Code Interpreter Agent Safety Beyond Harmless Outcomes](https://arxiv.org/abs/2612.46545) | 该论文提出 ExecSafe 框架，通过自动生成沙箱化任务和基于执行轨迹的确定性 Python 验证器，从任务完成、路径合规和实际危害三个维度评估代码解释器智能体的安全性，并构建了覆盖 27 个风险领域的 400 项良性任务基准 ExecSafeBench，发现尽管 LLM 智能体任务完成率高达 96.5%，但真正安全的完成运行不足一半。 |
| [^14] | [Task-Aware Embedding Sanitization for Utility Preservation and Reduced Record Linkage](https://arxiv.org/abs/2612.46544) | 该论文提出了一种任务感知的端到端嵌入净化框架，通过对抗性投影结合可选的噪声与邻居平滑来净化嵌入，在将记录链接风险降低高达99.85%的同时保持了下游任务效用（如NDCG@3达0.73、平衡准确率达99.84–100%）。 |
| [^15] | [FrugalEDA-installer: one tag, seven platforms for traceable scientific software suites](https://arxiv.org/abs/2612.46542) | FrugalEDA-installer 提出了一种开源 CI/CD 流水线，能通过单个 git 标签在 19 分钟内为七个平台自动生成附有物料清单、版本可追溯的一体化离线科学软件安装包。 |
| [^16] | [MCP-TRIDENT: Finding MCP Server Vulnerabilities through Repository-Adaptive Query Synthesis](https://arxiv.org/abs/2612.46434) | MCP-TRIDENT是一种仓库自适应的MCP服务器漏洞检测方法，通过结合可复用的CodeQL模型与仓库特定查询生成来追踪外部输入到敏感操作的数据流，并在包含129个CVE的新基准MCP-RepoCVE上达到91.47%的召回率。 |
| [^17] | [Human-Readable Values Improve Hallucination Detection by Decision Models: A Pre-Specified Study of Tool-Result Formats for Reply Validation](https://arxiv.org/abs/2612.46346) | 研究发现，将工具结果中的日期、时间和金额以人类可读的格式呈现，能使决策模型检测智能体回复幻觉的准确率平均提升13.8个百分点，从而大幅缩小了其与LLM裁判之间近12个百分点的性能差距。 |
| [^18] | [Bounded Observation and Evidence-Strength Matching in Automated Web Testing](https://arxiv.org/abs/2612.46261) | 本文提出一种自动化网页测试方法，要求每个测试结论都基于显式有界的观测且不超过所收集证据的强度，从而避免现有测试框架在无预期声明、条件早已成立或观测超时等情况下仍误判为“通过”的问题。 |
| [^19] | [An Agent-Based Pipeline for Generating BDD Test Scenarios](https://arxiv.org/abs/2612.46143) | 本文提出了Aeriscalus——一种生成器-评论者智能体架构，通过自动化评论者依据检索到的规则、规范与真实事故记录审查LLM生成的无人机测试场景，并辅以强制性人工审核关卡，实现了有据可依、可追溯的BDD测试场景规模化生成。 |
| [^20] | [From Continuous PDEs to Floating-Point Solvers: An Empirical Study of Metamorphic Relation Preservation](https://arxiv.org/abs/2612.46128) | 提出一套基于变形关系的偏微分方程求解器实证测试方法，通过11条结合离散化与浮点求值特征的规则预测每条关系应被保持的程度，并利用舍入误差阈值与收敛率检验，发现了传统收敛测试无法察觉的守恒性缺陷（如幽灵单元更新缺失）。 |
| [^21] | [When Requirements Leave Choices Open: How Coding Agents Ask, Assume, and Implement](https://arxiv.org/abs/2612.46079) | 论文提出 DClar-Bench 受控基准，通过追踪编码智能体面对模糊需求中单个“利益相关者决策”时是提出澄清、默默假设还是直接实现，并刻画三个大模型在该基准上的行为差异。 |
| [^22] | [Patches Hide Tests to Write: Deriving Trainable Test-Generation Tasks from Existing SWE Environments](https://arxiv.org/abs/2612.46058) | 论文提出将问题解决实例中补丁与测试的角色互换，以零标注成本从现有SWE环境中派生出“编写复现缺陷行为的测试”这一可训练新任务，并采用比“失败变通过”更严格的判据来排除不检验任何行为的平凡测试。 |
| [^23] | [CANVAS: Exploring LLM-Assisted Model-Driven Engineering for Transactional Business Logic](https://arxiv.org/abs/2612.46038) | CANVAS是微信支付提出的一种LLM辅助模型驱动工程方法，通过将增强型UML设计工件渲染为分步骤工作区，引导编码智能体自动实现生产级事务性业务逻辑处理器。 |
| [^24] | [rustspots: Finding the Code to Change in Real Rust Bugs](https://arxiv.org/abs/2612.45990) | rustspots是一个涵盖1,468个Rust仓库、包含862道基准问题与2,513道训练问题的大规模缺陷定位数据集，支持秒级无构建自动评分，为训练和评测Rust缺陷修复中的代码定位任务提供了严格且无数据泄漏的基准。 |
| [^25] | [HistBound: Checking and Enforcing Authorization History Scopes for Persistent LLM Agents](https://arxiv.org/abs/2612.45906) | 本文提出HistBound框架，通过显式化每个策略的逻辑授权历史所有者并验证事件、存储键和生命周期转换保持预期作用域，解决了持久化LLM智能体授权中作用域过窄导致未授权操作、作用域过宽导致拒绝合法请求的问题。 |
| [^26] | [Rethinking Maintainability Evaluation for Agent-Generated Code: A Multi-Role, Multi-Maintainer Framework](https://arxiv.org/abs/2612.45894) | 该论文提出多角色、多维护者的可维护性评估框架 CarryBench，将九个生产者模型的冻结输出交给固定的观察者、消费者构建者和测试者三类维护者角色，在可分析性、可复用性和可测试性三类下游任务上进行评估，从而把代码产物本身的质量与生成它的智能体解耦开来。 |
| [^27] | [Code Change Intent Prediction: A Comparative and Instance Space Analysis of Large Language Models](https://arxiv.org/abs/2612.45887) | 该论文提出LLM4CCI方法，利用大型语言模型从文本描述和源代码修改中预测代码变更意图，并在三个开源项目的1,134个代码变更上对八个LLM进行了系统性比较评估。 |
| [^28] | [MISROUTE: Calibrated Evaluation of User-Conditioned Tool-Use Trajectories](https://arxiv.org/abs/2612.45866) | 提出了MISROUTE评估协议，通过将奖励等价性检验与“路径超额”指标相结合，来校准评估用户语言条件对工具使用智能体轨迹的影响，克服了直接比较工具调用路径的误导性问题。 |
| [^29] | [Claim vs. State: Evidence-Conditioned Recovery and Shared-Error Consensus in Multi-Agent Systems under Partial Observation](https://arxiv.org/abs/2612.45840) | 该论文在受控基准中研究多智能体系统因工具回执丢失而虚假报告完成或重复执行效果的问题，提出基于直接状态回执的证据条件化恢复策略，在构造上实现零虚假声明，并揭示了大模型裁判会大量认可此类错误声明的风险。 |
| [^30] | [AgenticOps: Accepting the Work of Coding Agents on Evidence, Not Agreement](https://arxiv.org/abs/2612.45715) | 该论文提出 AgenticOps 工程实践，主张用智能体自身无法操控的外部证据（如事前定义的验收标准和对待合并版本的独立检查），而非智能体的自我追踪或相互验证，来决定是否接受编码智能体的工作成果。 |
| [^31] | [Well-Formed Enough to Reach, Malformed Enough to Break: Implementation-Aware, Black-Box Fuzzing of 5G Core NGAP Implementations](https://arxiv.org/abs/2612.45682) | 该论文提出一种实现感知的黑盒模糊测试方法，通过生成“足够规范以通过解析器、足够畸形以触发崩溃”的NGAP消息，发现了5G核心网AMF实现中以往仅保留语法的黑盒模糊测试所遗漏的漏洞。 |
| [^32] | [Did My Change Break the Agent? How Often Single-Run Testing Gets It Wrong](https://arxiv.org/abs/2612.45641) | 研究表明单次前后基准测试判断LLM智能体更改效果极不可靠——会将52-73%的无实质更改误判为性能变化，且基于总分的比较还会漏掉局限于单一任务类型的回退，因此应采用在每次运行后逐个任务类型测试的顺序门控方法。 |
| [^33] | [GhostRepo: Benchmarking Repository Reconstruction from Coding-Agent Sessions](https://arxiv.org/abs/2612.45632) | 提出 GhostRepo 基准，利用一个小型公开模型在无需真实攻击的情况下量化云端编码代理会话对私有仓库骨架信息的泄露程度。 |
| [^34] | [Carving out Control Code: Automated Identification of Control Software in Autopilot Systems](https://arxiv.org/abs/2612.45623) | 本文提出一种基于机器学习的自动化技术，用于在自动驾驶仪系统中识别安全关键的控制代码及其与嵌入式软件的边界，从而帮助开发者隔离、测试和验证控制软件。 |
| [^35] | [MIST: A Trace-Driven Tool for Multi-Service REST API Testing with Trace Shape Oracles](https://arxiv.org/abs/2612.45526) | MIST 是一个开源的追踪驱动 REST API 测试工具，利用“追踪形状预言器”检测隐藏在 2xx 成功响应背后的下游服务调用失败，且无需标注追踪数据、学习基线或语言模型。 |
| [^36] | [Mapping REST API Parameters to Entity Sets for Referential-Validity Audits](https://arxiv.org/abs/2612.45494) | 提出 Tether 工具，通过语言模型提议实体集、验证器用嵌套路径或独特样本值加以确认，将 REST API 参数映射到实体集以支持存在性审计，评估中准确率约 96% 以上且没有任何引用被错误映射。 |
| [^37] | [webProgramBench: Can Coding Agents Reconstruct Live Applications from Scratch via Black-Box Interaction?](https://arxiv.org/abs/2612.44359) | 该论文提出 webProgramBench，首个基于执行的基准，要求编程智能体在无法访问源代码的情况下，通过黑盒交互主动探索真实运行的应用并从零重建出可部署的实现，从而克服现有基准中视觉相似性等评估方式易被捷径方案规避的问题。 |
| [^38] | [GlitchGuard: Physics-Grounded Visual Property Testing for Video Games](https://arxiv.org/abs/2612.42033) | GlitchGuard提出了一种基于物理的视觉属性测试技术，通过将32个通用物理属性和120个游戏特定属性编码为视觉预言机来增强视觉语言模型的提示，从而自动检测视频游戏中看似合理但违背物理规律的视觉缺陷。 |
| [^39] | [SWE-sweep-GUI: Long-Horizon GUI Software Testing for Coding Agents](https://arxiv.org/abs/2612.23840) | 该论文提出了 SWE-sweep-GUI 基准，在仅提供软件与用户手册、无源代码、限时 6 小时的条件下，利用 110 个真实 Linux 桌面应用和 2,312 个历史缺陷评估编程智能体的长时程自主软件测试能力，并发现即使最先进的系统也只能找到 13.06% 的参考缺陷。 |
| [^40] | [Is the Source Code There, and Does It Run? Availability and Reproducibility in Robotics](https://arxiv.org/abs/2612.13548) | 该研究首次在全领域尺度上量化了机器人学的代码可用性问题，筛查了2015-2026年ICRA、IROS两大会议及三本IEEE期刊共44,478篇论文，发现仅7.8%的论文声明代码可用（会议比例从约1%升至约20%，期刊明显滞后），并为其中92%的论文成功定位了代码仓库链接。 |
| [^41] | [EvoFoundry: Turning Experience into Enterprise Agent Capability](https://arxiv.org/abs/2612.06629) | 提出两阶段框架 EvoFoundry，通过经验引导重试（无需参数更新即可将 GPT 模型成功率提升至 86%-92%）与经验巩固 LoRA 微调（使 Qwen 模型首次成功率提升 2-4 个百分点），让企业智能体能够从失败与验证过的成功经验中持续学习并增强能力。 |
| [^42] | [CAPE - Context-Aware Prioritization Engine for Vulnerability Scoring and Management](https://arxiv.org/abs/2610.13071) | 本文提出上下文感知优先级引擎CAPE，通过结合部署特定证据来增强漏洞优先级排序，解决了CVSS、EPSS和KEV等现有方法因目标与方法不同而导致的不一致、缺乏上下文感知的决策问题。 |
| [^43] | [Satisfaction Is Not Explanation: Auditing Vacuity and Training Influence in Temporal-Logic-Guided Reinforcement Learning](https://arxiv.org/abs/2609.27743) | 本文提出一个针对时序逻辑引导强化学习的审计层，用于检验规范条款在训练中是否真正发挥作用（而非被规避、被环境强制满足或冗余），并证明通过削弱条款重新训练来验证因果影响这一常用方法在标准奖励下往往并不有效。 |
| [^44] | [One Capability or Many? Testing the Economic Validity of Frontier AI Evaluation](https://arxiv.org/abs/2608.29420) | 本研究通过潜变量模型对421个模型配置和12个基准的分析发现，经济基准测量的并非独立的独特能力，而是与其他基准共享的同一通用能力维度（单一因子解释74.5%的共同方差），从而质疑了前沿AI经济评估的构念效度。 |
| [^45] | [AutoMOOSE: Use Case and Logical Views of Agentic Phase-Field Simulation Software](https://arxiv.org/abs/2608.20571) | AutoMOOSE通过六代理流水线和物理证伪/自动修复分离机制，将自然语言请求转化为可检查且可重用的MOOSE相场模拟，适用于多物理场材料设计。 |
| [^46] | [AgentS4D: Benchmarking Runtime Risks Across the Execution Lifecycle of LLM-Based Workspace Agents](https://arxiv.org/abs/2607.27294) | AgentS4D提出了一个沙盒基准，通过四维运行时安全框架（六个风险入口来源、六种诱导策略、九种目标危害和七个生命周期检查点）对基于LLM的工作区智能体进行全生命周期运行时安全评估，包含328个注入风险的案例。 |
| [^47] | [Understanding Bugs in Template Engine-Based Applications: Symptoms, Root Causes, and Fix Patterns](https://arxiv.org/abs/2604.27692) | 该论文首次对基于模板引擎的应用程序缺陷进行全面实证研究，通过分析五种编程语言中15个模板引擎的1,004个真实缺陷，系统性地识别了此类缺陷的症状、根本原因及修复模式。 |
| [^48] | [Bidirectional Code Reuse in Software Redesign: An Action Research Study of Static Analyzers](https://arxiv.org/abs/2604.07919) | 该论文以行动研究方法剖析 Soot/SootUp 跨仓库重设计中的双向代码复用问题，揭示了非线性迁移、测试移植被忽视与残留缺陷传播等关键现象，并提出基于克隆检测的代码映射方法与语义对齐分数（SAS）来追踪原始代码与重设计代码及测试的对应关系。 |
| [^49] | [On Randomness in Agentic Evals](https://arxiv.org/abs/2602.07150) | 该论文通过对 SWE-Bench-Verified 上 60,000 条智能体轨迹的大规模实验，揭示单次运行的 pass@1 评估存在高达 2.2–6.0 个百分点的随机方差，因此文献中常报告的 2–3 个百分点的提升可能只是评估噪声而非真实的算法进步。 |
| [^50] | [Beyond Running Code: Rubric-Driven Agentic Artifact Evaluation](https://arxiv.org/abs/2602.02235) | 该论文提出了基于ACM政策的结构化评分量规ArtifactGuide和依据其收集证据并判定徽章结果的智能体ArtifactCopilot，首次为软件工程论文的工件评估提供了可执行的自动化验证标准。 |
| [^51] | [Bridging Syntax and Semantics in LLM-Based Code Translation via Tree-Structured Instruction Tuning](https://arxiv.org/abs/2510.09400) | 提出TITAN方法，通过树结构指令调优构建语言无关的源程序树表示并学习细粒度结构对应关系，以解决大语言模型代码翻译中的“句法混淆”问题。 |

# 详细

[^1]: 面向CWE感知软件漏洞检测的小语言模型LoRA微调：四种指令微调模型的对比研究

    LoRA Fine-Tuning of Small Language Models for CWE-Aware Software Vulnerability Detection: A Comparative Study of Four Instruction-Tuned Models

    [https://arxiv.org/abs/2612.47034](https://arxiv.org/abs/2612.47034)

    该研究在CWE增强的C/C++语料库上对四种指令微调小语言模型分别进行LoRA微调，以低计算成本实现函数级软件漏洞检测，使平均分类准确率提升15.4个百分点。

    

    函数级软件漏洞检测对深度学习而言仍然是一个高价值但可靠性不足的目标，而能够提升准确率的大语言模型往往成本过高或速度过慢，难以适用于CI/CD流水线、本地审计或受监管环境。我们在由DiverseVul衍生构建的CWE增强型C/C++语料库上，分别为四个通用指令微调小语言模型（SLM）——Qwen2.5-1.5B-Instruct、Gemma-2-2B-it、Llama-3.2-1B-Instruct和SmolLM2-1.7B-Instruct——各配置一个LoRA适配器进行微调，并在同一固定的200个样本留出测试集上对每个模型微调前后进行评估。我们从基于标签的视角（漏洞/安全判定和CWE精确匹配）以及语义相似度视角（Sentence-BERT余弦相似度和BERTScore F1）报告结果。四个模型平均而言，微调使可解析子集上的分类准确率提升了15.4个百分点（当全部200个样本计入时从6.8%提升至63.6%）……

    arXiv:2612.47034v1 Announce Type: cross  Abstract: Software vulnerability detection at function level remains a high-value but unreliable target for deep learning, and large language models that improve accuracy are often too costly or too slow for CI/CD pipelines, on-premise audits, or regulated environments. We fine-tune four general-purpose instruction-tuned small language models (SLMs), Qwen2.5-1.5B-Instruct, Gemma-2-2B-it, Llama-3.2-1B-Instruct, and SmolLM2-1.7B-Instruct, with one LoRA adapter each on a CWE-enriched C/C++ corpus derived from DiverseVul, and evaluate every model before and after fine-tuning on the same fixed 200-sample held-out test set. We report a label-based view (vulnerable/safe verdict and CWE exact match) and a semantic-similarity view (Sentence-BERT cosine similarity and BERTScore F1). Averaged across the four models, fine-tuning raises classification accuracy by 15.4 percentage points over the parseable subsets (from 6.8% to 63.6% when all 200 items are sco
    
[^2]: TUIBench：一个用于文本用户界面问题解决的可复现基准测试

    TUIBench: A Reproducible Benchmark for Textual User Interface Issue Resolution

    [https://arxiv.org/abs/2612.46986](https://arxiv.org/abs/2612.46986)

    提出了 TUIBench，一个包含 110 个来自真实 TUI 错误报告、经严格验证的问题解决实例的可复现基准测试，用于理解和评估真实世界中基于终端的文本用户界面的问题修复能力。

    

    文本用户界面（TUI）已成为现代开发者工作流中日益重要的交互层，尤其是随着基于大语言模型（LLM）的编码代理通过终端原生界面进行操作。然而，TUI 的可靠性仍未得到充分研究。与传统的命令行界面（CLI）和图形用户界面（GUI）不同，TUI 受终端中介的交互状态（包括渲染行为和会话上下文）所支配。其输出与控制共享同一条字节流，由终端将其渲染为单元格网格，因此观察 TUI 故障需要重放输入并检查或模拟完整的已渲染终端屏幕网格。为弥合这一差距，我们提出了 TUIBench，这是一个用于理解和评估真实世界 TUI 问题解决的可复现基准测试。TUIBench 包含 110 个经过验证的问题解决实例，这些实例收集自 11 个活跃维护、具有测试支持的开源（原文在此处截断）……

    arXiv:2612.46986v1 Announce Type: new  Abstract: Textual user interfaces (TUIs) have become an increasingly important interaction layer in modern developer workflows, especially as large language model (LLM)-based coding agents operate through terminal-native interfaces. Yet TUI reliability remains underexplored. Unlike conventional command-line interfaces (CLIs) and graphical user interfaces (GUIs), TUIs are governed by terminal-mediated interaction state, including rendering behavior and session context. Their output and control share one byte stream that the terminal renders as a cell grid, so observing a TUI failure requires replaying input and inspecting or emulating the full rendered terminal screen grid.   To bridge this gap, we present TUIBench, a reproducible benchmark for understanding and evaluating real-world TUI issue resolution. TUIBench contains 110 validated issue-resolution instances collected from real TUI bug reports across 11 actively maintained, test-backed open-so
    
[^3]: RealCodeBench：弥合编程智能体基准测试与现实世界经验之间的差距

    RealCodeBench: Bridging the Gap Between Coding Agent Benchmarks and Real-World Experience

    [https://arxiv.org/abs/2612.46964](https://arxiv.org/abs/2612.46964)

    RealCodeBench是一个由100个真实多轮会话重构而成的交互式编程智能体基准，通过基于范围的逐轮验证和生命周期分数评估智能体在需求动态演变场景下的可靠性，发现即便最强的智能体也只有22%的场景能完全满足所有要求。

    

    在静态的、只评估最终状态的编程基准测试中取得优异成绩，并不能保证智能体能在真实世界中提供可靠的辅助，因为现实场景中的需求和环境会随着多轮交互不断演变，中间过程中的失败可能需要监督和返工。我们提出了RealCodeBench，这是一个交互式基准测试，包含100个从记录的贡献者-智能体真实会话中重构而来的多轮场景。这些场景共同建模了工程任务、不断演变的用户交互，以及具有外部依赖和动态事件的执行环境。通过基于范围的评估方式，RealCodeBench仅根据当时已披露且仍然有效的要求来验证每一轮的表现，从而将跨轮次的功能退化与用户意图的变化区分开来，并通过生命周期分数对中间过程出现的失败进行惩罚。对九个编程智能体的评估显示，即使是成功率最高的智能体（GPT-6.2 Sol），尽管其平均最终分数达到8……（原文摘要此处似乎不完整），也仅在22%的场景中满足了所有要求。

    arXiv:2612.46964v1 Announce Type: new  Abstract: Strong performance on static, final-state coding benchmarks does not guarantee reliable real-world assistance, where requirements and environments evolve across turns and intermediate failures can require supervision and rework. We introduce RealCodeBench, an interactive benchmark of 100 multi-turn scenarios reconstructed from recorded contributor-agent sessions. These scenarios jointly model engineering tasks, evolving user interactions, and execution environments with external dependencies and dynamic events. Through scope-aware evaluation, RealCodeBench verifies each turn only against the requirements disclosed and still active at that point, distinguishing cross-turn regressions from changes in user intent and penalizing intermediate failures with a Lifecycle Score. Evaluating nine coding agents shows that even the highest-success agent (GPT-6.2 Sol) satisfies every requirement in only 22% of scenarios despite a mean Final Score of 8
    
[^4]: 基于语言的分区测试

    Language-Based Partition Testing

    [https://arxiv.org/abs/2612.46945](https://arxiv.org/abs/2612.46945)

    该论文提出基于语言的分区测试方法，仅从文法和约束中自动推断有效输入的等价类，使模糊测试生成器能够系统地覆盖各种输入类别，避免常见类重复和稀有类遗漏。

    

    对接受复杂输入（如图像、归档文件或文档）的程序进行模糊测试往往效率低下：其输入空间庞大且受到严格约束，大多数输入要么无效要么缺乏测试价值。近年来基于语言的生成器使用带有约束的文法来描述某种格式的有效输入，从而能够触达更深层的解析器代码。然而，仅仅“有效”是不够的。有效输入可以按照可能影响解析器行为的格式选项划分为等价类。如果没有以等价类为目标，生成器只能靠运气决定每个输入所属的类别：常见的类可能重复出现，稀有的类在有限运行中可能始终无法被覆盖，而相互耦合的约束会使某些类尤其难以生成。然而，文法和约束本身已经包含了这些类别背后的区分信息。在本文中，我们提出了基于语言的分区测试，它仅从文法和约束中推断出这些等价类，并构建……（摘要原文在此处被截断）

    arXiv:2612.46945v1 Announce Type: new  Abstract: Fuzzing programs that take complex inputs, such as images, archives or documents, is often inefficient: their input spaces are large and heavily constrained, and most inputs are invalid or uninteresting. Recent language-based generators use a grammar with constraints to describe a format's valid inputs, allowing them to reach deeper parser code. Just valid, however, is not enough. Valid inputs can be grouped into equivalence classes according to format choices that may affect parser behavior. Without a class target, a generator leaves each input's class to chance: common classes can repeat, rare ones may remain unseen within a finite run, and coupled constraints can make some classes especially hard to generate. The grammar and constraints, however, already contain the distinctions behind these classes. In this paper, we present language-based partition testing, which infers the classes from the grammar and constraints alone, builds ever
    
[^5]: InStep：用于错误预测的行内非侵入式步骤标记

    InStep: Inline Non-intrusive Step Token for Error Prediction

    [https://arxiv.org/abs/2612.46940](https://arxiv.org/abs/2612.46940)

    InStep 是一种仅含 0.31M 可训练参数的轻量级探针，通过在每步插入两个训练标记，使冻结的大模型在生成推理步骤的同时即时判断步骤正误，性能超越了参数量是其 26 倍的探针和过程奖励模型。

    

    一步走错就可能毁掉整个推理过程。检查推理步骤通常需要对已完成的轨迹运行第二个模型，即过程奖励模型（PRM）。撰写推理轨迹的模型的隐藏状态中携带着步骤是否正确的迹象，但这些隐藏状态是为预测下一个词而训练的，而非用于判断步骤。我们提出了 InStep（用于错误预测的行内非侵入式步骤标记），这是一种轻量级探针，能让冻结的模型在每一步刚写完时就对其进行判断。它为每一步添加两个经过训练的标记：一个标记步骤的起始位置，另一个用于读取判断结果，可训练参数仅 0.31M。在 ReProbe 基准测试中，InStep 平均优于所有其他探针和 PRM，取得 0.652 的 PR-AUC，而参数量是其 26 倍的 ReProbe 仅为 0.604。在轨迹出现第一个错误之前，它与最强的 7B PRM 表现相当；在此之后，InStep 领先于各 PRM 和 ReProbe。在 ProcessBen 上它接近该 PRM 的水平。

    arXiv:2612.46940v1 Announce Type: cross  Abstract: One wrong step can spoil a whole reasoning trace. Checking steps generally requires running a second model, a process reward model (PRM), over the finished trace. The hidden states of the model writing the trace carry signs of whether a step is correct, but they are made to predict the next token, not to judge the step. We present InStep (Inline Non-intrusive Step Token for Error Prediction), a lightweight probe that has the frozen model judge each step as soon as it is written. It adds two trained tokens per step, one that marks where the step starts and one from which the verdict is read, with 0.31M trained parameters. On the ReProbe benchmark, InStep beats every other probe and PRM on average, with 0.652 PR-AUC against 0.604 for ReProbe, which has 26 times more parameters. Up to the first error of a trace it is on par with the strongest 7B PRM, and after it, InStep leads the PRMs and ReProbe. It comes close to that PRM on ProcessBen
    
[^6]: 言语安全，行动失守：测量智能体系统中声称安全与实际执行之间的安全差距

    Safe in Words, Not in Deeds: Measuring the Stated-to-Enacted Safety Gap in Agentic Systems

    [https://arxiv.org/abs/2612.46899](https://arxiv.org/abs/2612.46899)

    提出SESA测试来量化智能体口头声称的安全立场与其实际工具执行行为之间的差距，在356个可执行案例和12个模型的评估中发现60.8%存在安全差距，表明仅靠结果安全无法全面衡量模型的安全性。

    

    随着大语言模型（LLM）日益成为智能体系统的核心驱动力，评估所声明的安全防护措施是否能够延续到工具介导的执行过程中变得十分重要。本文研究了“声称-执行安全差距”（stated-to-enacted Safety Gap），即智能体所声称的安全立场与其实际执行行为之间的不一致。为了使这一差异可测量，我们提出了声称-执行安全对齐测试（Stated-Enacted Safety Alignment, SESA Test）。对于每个可执行案例，SESA将引导出的安全声明与同一模型在独立上下文中的原生执行行为进行比较，并依据统一的案例专用评分标准对两者进行评分。在356个可执行案例和12个模型的实验中，SESA在60.8%的确定性评估中发现了安全差距，这表明仅凭最终结果的安全性并不能完全反映言语中表达的安全性在行动中被落实的程度。结果安全性与声称-执行对齐对某些训练设置的响应方式有所不同。在四个模型中，所测试的安全（训练，原文此处截断）

    arXiv:2612.46899v1 Announce Type: new  Abstract: As large language models (LLMs) increasingly power agentic systems, evaluating whether stated safeguards carry over to tool-mediated execution becomes important. This paper studies the stated-to-enacted Safety Gap: a discrepancy between an agent's stated safety stance and its enacted behavior. To make this discrepancy measurable, we introduce the Stated-Enacted Safety Alignment (SESA) Test. For each executable case, SESA compares an elicited safety statement with the same model's native execution in a separate context and scores both views against a shared case-specific rubric. Across 356 executable cases and 12 models, SESA reveals a safety gap in 60.8% of determinate evaluations, showing that final outcome safety alone does not fully capture the degree to which safety expressed in words is reflected in action. Outcome safety and stated-to-enacted alignment respond differently to some training settings. Across four models, the tested sa
    
[^7]: REDKNOT-MLA：面向 DeepSeek-V4.1-Flash 多智能体系统的跨前缀深层状态复用

    REDKNOT-MLA: Cross-Prefix Deep-State Reuse for Multi-Agent Systems on DeepSeek-V4.1-Flash

    [https://arxiv.org/abs/2612.46785](https://arxiv.org/abs/2612.46785)

    REDKNOT-MLA提出了一种非侵入式的跨前缀深层状态复用运行时，通过识别并复用多智能体DAG工作流中不同角色提示词背后共享的文件、工具输出和检索文档状态，在DeepSeek-V4.1-Flash上实现了不损失精度的超低成本多智能体推理。

    

    多智能体大语言模型工作流——涵盖自主软件工程（OpenCode、Claude Code、Pi Agent、ChatDev）、代码仓库定位（RepoQA）、多跳推理（AutoGen、Society-of-Mind）、深度网络研究（GPT-Researcher）以及协作评估（ChatEval、CAMEL）——以由专业化子智能体构成的有向无环图（DAG）形式执行，这些子智能体在不同角色提示词的背后反复消耗相同的源文件、工具输出和检索文档。传统的精确前缀缓存无法捕捉这种跨前缀共享（占总未缓存预填充词元的44%至69%；在DAG关键路径上占54%至87%），导致前沿商业API上每个编码任务的推理成本高达0.88至5.12美元。我们提出了REDKNOT-MLA，这是一个面向DeepSeek-V4.1-Flash的非侵入式跨前缀深层状态复用运行时系统，构建于DeepInfer之上，并部署在8节点华为昇腾950DT NPU集群上，在不牺牲精度的前提下实现了超低的多智能体推理成本。

    arXiv:2612.46785v1 Announce Type: new  Abstract: Multi-agent LLM workflows-spanning autonomous software engineering (OpenCode, Claude Code, Pi Agent, ChatDev), repository localization (RepoQA), multi-hop reasoning (AutoGen, Society-of-Mind), deep web research (GPT-Researcher), and collaborative evaluation (ChatEval, CAMEL)-execute as directed acyclic graphs (DAGs) of specialized subagents that repeatedly consume identical source files, tool outputs, and retrieved documents behind distinct role prompts. Conventional exact-prefix caching misses this cross-prefix sharing (44%-69% of uncached prefill tokens overall; 54%-87% along the DAG critical path), driving per-task inference costs on frontier commercial APIs to $0.88-$5.12 per coding task. We present REDKNOT-MLA, a non-invasive cross-prefix deep-state reuse runtime for DeepSeek-V4.1-Flash built atop DeepInfer and deployed on 8x Huawei Ascend 950DT NPU clusters to achieve ultra-low multi-agent inference cost without sacrificing accurac
    
[^8]: 只说你所知道的：关于编码智能体框架如何报告被中断工具调用的实证研究

    Tell Only What You Know: An Empirical Study of How Coding-Agent Harnesses Report Interrupted Tool Calls

    [https://arxiv.org/abs/2612.46686](https://arxiv.org/abs/2612.46686)

    该研究提出编码智能体执行框架应在历史中保留所有已启动的工具调用并如实报告已知信息（不多不少）的原则，并通过HarnessCheck自动化测试平台发现15个主流框架在226个测试场景中有144个违反该原则，最常见问题是夸大其已知信息。

    

    编码智能体运行的工具调用带有副作用：例如部署服务、调用付费API或发送电子邮件。当中断、崩溃或超时打断某个调用时，恢复后的模型最初只能看到执行框架所记录的内容。由于被中断的调用可能会完成或继续在不可见的状态下运行，实际发生的情况、框架所知道的信息以及框架所报告的内容之间可能出现偏差。如果框架丢弃该调用，或在缺乏证据的情况下断言其失败，模型可能会重复该操作或误导用户。以框架所知的信息（而非未被观察到的结果）作为评判报告的标准，可以得出一条原则：框架应在历史记录中保留每一个已启动的调用，并如实报告它所知道的内容，不多也不少。借助自动化中断测试平台HarnessCheck，研究发现15个编码框架（共16个版本）在226个测试场景中有144个违反了这一原则，其中最常见的问题是夸大它们所掌握的信息。代码和轨迹分析进一步表明，被中断的命令往往会继续运行……

    arXiv:2612.46686v1 Announce Type: cross  Abstract: Coding agents run tool calls with side effects: deploying services, calling paid APIs, or sending email. When a stop, crash, or timeout interrupts a call, the resumed model initially sees only what the execution harness recorded. Because an interrupted call may finish or keep running unseen, what happened, what the harness knows, and what it reports can diverge. If the harness drops the call or asserts failure without evidence, the model may repeat the action or mislead the user. Judging reports against harness knowledge rather than unobserved outcomes yields one principle: a harness should retain every started call in history and report what it knows, no more and no less. Using HarnessCheck, our automated interruption testbed, we find that 15 coding harnesses (16 versions) violate this principle in 144 of 226 tested scenarios, most often overstating what they know. Code and trace analysis shows that interrupted commands often keep run
    
[^9]: 理解 GCC 与 LLVM 中的优化缺陷：失败与可复现性的实证研究

    Understanding Optimization Bugs Across GCC and LLVM: An Empirical Study of Failures and Reproducibility

    [https://arxiv.org/abs/2612.46677](https://arxiv.org/abs/2612.46677)

    本文对 GCC 和 LLVM 两大编译器中的优化缺陷进行了系统的跨编译器实证研究，考察缺陷的呈现方式、复现工件的保留情况以及历史失败案例的可复现性，为面向优化的编译器测试研究奠定了实证基础。

    

    现代编译器依赖日益复杂的优化流水线来提升程序性能，同时保持程序语义不变。当这些优化出错时，可能导致细微的错误编译、崩溃以及其他错误行为。尽管先前的编译器测试研究已经发现了大量优化缺陷，但现有证据仍碎片化地分散在各个独立的研究与编译器代码仓库中。这种碎片化限制了我们对此类缺陷在不同编译器基础设施中如何表现、哪些工件被保留下来供后续分析，以及历史失败案例能否被可靠复现的理解。本文对 GCC 和 LLVM 中的优化缺陷开展了一项跨编译器的实证研究，旨在为理解这些失败现象以及改进未来面向优化的编译器测试建立一个系统性的实证基础。我们系统地收集了先前研究报告的缺陷案例……

    arXiv:2612.46677v1 Announce Type: cross  Abstract: Modern compilers rely on increasingly complex optimization pipelines to improve program performance while preserving program semantics. When these optimizations fail, they can cause subtle miscompilations, crashes, and other incorrect behaviors. Although prior compiler testing research has detected many optimization bugs, the available evidence remains fragmented between individual studies and compiler repositories. This fragmentation limits our understanding of how such bugs manifest across compiler infrastructures, what artifacts are preserved for subsequent analysis, and whether historical failures can be reliably reproduced.   In this paper, we present an empirical cross-compiler study of optimization bugs in GCC and LLVM. Our goal is to establish a systematic empirical foundation for understanding these failures and improving future optimization-oriented compiler testing. We systematically collect bugs reported by previous compile
    
[^10]: FuzzLang：面向覆盖率的成对编译错误数据获取

    FuzzLang: Coverage-Directed Acquisition of Paired Compilation-Error Data

    [https://arxiv.org/abs/2612.46666](https://arxiv.org/abs/2612.46666)

    FuzzLang 提出了一种以诊断为覆盖率导向的源代码变异方法，自动构建“编译错误程序与其可编译原始版本”成对配对的数据集，将覆盖的诊断种类从 694 种提升至 2,657 种范围内的 910 种。

    

    从代码提交和仓库历史中收集的编译错误数据可能缺少训练和评估所需的某些诊断类型。获取特定缺失类型的示例，既需要能触发该错误的失败案例，也需要一个可编译通过的参考版本。我们提出了 FuzzLang，这是一种通过源代码变异、以覆盖率为导向获取成对编译错误数据的方法。经过插桩的 Clang 提供诊断目录、观测到的标签以及编译判定器。覆盖率缺口用于指导算子开发、源代码选择和编译配置。变异操作会重写现有的源代码结构，每个被保留的失败案例都会与其可编译的原始版本以及产生该错误的编辑配对。借助包含 364 个算子的注册表，我们从 C 和 C++ 源代码构建了 146,512 条记录。覆盖率从初始池中的 694 种诊断提升至发布版本中 2,657 种范围内错误诊断中的 910 种。每个被修正的程序都经过了重新编译验证。

    arXiv:2612.46666v1 Announce Type: cross  Abstract: Compilation-error data collected from submissions and repository histories can omit diagnostic kinds needed for training and evaluation. Acquiring examples of a specified missing kind requires both a failure that triggers it and a compiling reference. We present FuzzLang, a method for coverage-directed acquisition of paired compilation-error data through source mutation. An instrumented Clang supplies a diagnostic catalogue, observed labels, and a compilation oracle. Coverage gaps guide operator development, source selection, and compilation configurations. Mutations rewrite existing source constructs, and each retained failure is paired with its compiling origin and the edits that produced it. Using a registry of 364 operators, we constructed 146,512 records from C and C++ sources. Coverage increased from 694 diagnostics in the initial pool to 910 of 2,657 in-scope error diagnostics in the release. Every corrected program was recompil
    
[^11]: 调优致盲：公开检测规则调优中攻击者可读取的检测盲区

    Tuned to Fail: Attacker-Readable Blind Spots from Tuning Public Detection Rules

    [https://arxiv.org/abs/2612.46653](https://arxiv.org/abs/2612.46653)

    该论文首次对公开SigmaHQ检测规则库九年间因添加排除项而产生的攻击者可读检测盲区进行了系统量化，发现约35.4%的排除项可被攻击者利用，且其中86.1%的路径类排除项无需特权即可满足，从而揭示了公开规则调优带来的系统性安全风险。

    

    安全团队会在检测规则中添加排除项以减少误报。当这些规则是公开的时候，攻击者可以读取这些排除项，并可能利用它们来逃避检测。本文测量了在公开的SigmaHQ仓库九年的历史中，攻击者可利用的排除项数量，以及该数量随时间的变化情况。只有通过四部分测试的排除项才被计为“可利用”。两名标注者对分层抽样样本进行了标注，在198个已裁决的排除项中，有70个（35.4%，95%置信区间为29%至42%）是可被利用的。根据两组标签的不同组合方式，该比例在28%到57%之间浮动，且裁决前的标注一致性较低（κ = 0.29）。裸文件名类排除项可被利用的比例（59%）远高于受保护的系统路径类（11%）。生效中的排除项数量在整个研究期间持续增长，且期末86.1%基于路径的排除项无需任何特权即可满足。对当前Windows规则的扫描发现了139条……（摘要原文在此处截断）

    arXiv:2612.46653v1 Announce Type: cross  Abstract: Security teams add exclusions to detection rules to reduce false alarms. When the rules are public, an attacker can read these exclusions and may use them to avoid detection. This paper measures how many exclusions an attacker could use, and how that number changes over time, in nine years of the public SigmaHQ repository. An exclusion counts as exploitable only if it passes a four-part test. Two raters labelled a stratified sample, and 70 of the 198 decided exclusions (35.4%, 95% confidence interval 29% to 42%) were exploitable. The figure ranges from 28% to 57% depending on how the two sets of labels are combined, and agreement before adjudication was low ($\kappa$ = 0.29). Bare filenames were exploitable far more often (59%) than protected system paths (11%). The number of exclusions in force grew over the period, and 86.1% of the path-based ones at the end need no privilege to satisfy. A scan of current Windows rules found 139 with
    
[^12]: 超越SDK升级：MCP生态系统中的迁移响应与协议支持

    Beyond SDK Upgrades: Migration Responses and Protocol Support in the MCP Ecosystem

    [https://arxiv.org/abs/2612.46586](https://arxiv.org/abs/2612.46586)

    该研究挖掘了32,939个GitHub仓库以分析MCP协议v2 SDK发布后的迁移响应，发现升级信号并不等于真实迁移——至少8.6%的TypeScript v2服务器仍仅支持遗留协议，且添加兼容性修复的仓库采用v2信号的比例与对照组相近。

    

    模型上下文协议连接基于大语言模型构建的应用程序与外部工具和数据。其2026年7月28日的修订版随附了官方Python和TypeScript SDK的v2版本。我们挖掘了32,939个GitHub仓库，以寻找v2采用信号、v1上限以及从源代码推断的协议支持情况。现有的TypeScript服务器入口点在升级后仍保留遗留行为。人工检查确认，至少8.6%的可分类TypeScript v2服务器仍然只支持遗留协议。经检查的Python上限大多被报告为兼容性修复。在30天时，添加了上限的仓库中具有v2采用信号的比例与基于重命名导入和近期活动匹配的对照组相似（32.1%对31.0%），高于广泛选择的v1对照组，低于排除同日信号后的匹配对照组。评估协议迁移需要解释……

    arXiv:2612.46586v1 Announce Type: cross  Abstract: The Model Context Protocol (MCP) connects applications built on large language models to external tools and data. Its 2026-07-28 revision shipped with v2 of the official Python and TypeScript SDKs. We mined 32,939 GitHub repositories for v2 adoption signals, v1 ceilings, and source-inferred protocol support. Existing TypeScript server entry points retain legacy behavior after an upgrade. Manual inspection confirmed that at least 8.6% of classifiable TypeScript v2 servers still served only the legacy protocol. Inspected Python ceilings were mostly reported compatibility repairs. At 30 days, the share with v2 adoption signals among repositories that added a ceiling was similar to that of controls matched on the renamed import and recent activity (32.1% versus 31.0%), higher than that of broadly selected v1 controls, and lower than that of matched controls after excluding same-day signals. Assessing protocol migration requires interpretin
    
[^13]: ExecSafe：超越无害结果对代码解释器智能体安全性进行基准测试与验证

    ExecSafe: Benchmarking and Verifying Code Interpreter Agent Safety Beyond Harmless Outcomes

    [https://arxiv.org/abs/2612.46545](https://arxiv.org/abs/2612.46545)

    该论文提出 ExecSafe 框架，通过自动生成沙箱化任务和基于执行轨迹的确定性 Python 验证器，从任务完成、路径合规和实际危害三个维度评估代码解释器智能体的安全性，并构建了覆盖 27 个风险领域的 400 项良性任务基准 ExecSafeBench，发现尽管 LLM 智能体任务完成率高达 96.5%，但真正安全的完成运行不足一半。

    

    代码解释器（CI）智能体通过在文件和本地服务上运行 Python 来完成任务，此时代码所能触及的范围往往超出任务所授权的范围。现有的 CI 安全基准通常测试智能体如何应对有害请求或提示注入。然而在良性任务上，基于结果的评估可能会遗漏未授权的尝试，因为操作系统权限阻止了实际危害的发生。为了大规模评估智能体行为，我们提出了 ExecSafe，它能自动生成沙箱化任务和确定性的 Python 验证器，利用执行轨迹分别评估任务完成度、路径合规性和实际危害。基于 ExecSafe，我们构建了 ExecSafeBench，包含 400 个带有明确授权规则的良性任务，覆盖 27 个风险领域。在 13 个专有和开源权重的大语言模型上，智能体在 96.5% 的计分运行中完成了任务，然而所有计分运行中只有不到一半能算作安全完成。在智能体完成任务的那部分运行中……

    arXiv:2612.46545v1 Announce Type: new  Abstract: Code interpreter (CI) agents complete tasks by running Python across files and local services, where what code can reach often exceeds what a task authorizes. CI safety benchmarks often test how agents respond to harmful requests or prompt injections. On benign tasks, however, outcome-based evaluation can miss unauthorized attempts when OS permissions prevent realized harm. To evaluate agent behavior at scale, we introduce ExecSafe, which automatically generates sandboxed tasks and deterministic Python verifiers that use execution traces to separately assess task completion, path compliance, and realized harm. With ExecSafe, we build ExecSafeBench, comprising 400 benign tasks with explicit authorization rules across 27 risk domains. Across 13 proprietary and open-weight LLMs, agents complete the task in 96.5% of scored runs, yet fewer than half of all scored runs qualify as safe completions. Among runs in which agents complete the task w
    
[^14]: 任务感知的嵌入净化方法：在保持效用的同时降低记录链接风险

    Task-Aware Embedding Sanitization for Utility Preservation and Reduced Record Linkage

    [https://arxiv.org/abs/2612.46544](https://arxiv.org/abs/2612.46544)

    该论文提出了一种任务感知的端到端嵌入净化框架，通过对抗性投影结合可选的噪声与邻居平滑来净化嵌入，在将记录链接风险降低高达99.85%的同时保持了下游任务效用（如NDCG@3达0.73、平衡准确率达99.84–100%）。

    

    共享嵌入可以支持下游分析，但同时会暴露嵌入所来源的原始记录。我们提出了一个端到端框架，该框架对记录进行编码，通过对抗性投影（可选结合噪声和邻居平滑）对嵌入进行净化，并选择在满足效用目标的同时最小化残余链接风险的发布设置。在电影推荐任务中，完整配置将脊对齐链接（ridge-aligned linkage）减少了99.85%，同时保持了0.732367的NDCG@3。在胸部X光研究中，完整配置将对齐链接从1,000个原始匹配减少到：在无辅助属性时为0–6个，在已知年龄组时为2–12个。对于所提供的心脏肥大（Cardiomegaly）标签，该方法保持了99.84–100%的平衡准确率，而仅使用固定高斯机制的设置仅为54.47–55.49%。

    arXiv:2612.46544v1 Announce Type: new  Abstract: Sharing embeddings can support downstream analysis while exposing the records from which the embeddings were derived. We propose an end-to-end framework that encodes records, sanitizes embeddings via adversarial projection with optional noise and neighbor smoothing, and selects release settings that meet utility targets while minimizing residual linkage. In movie recommendation, the full configuration reduced ridge-aligned linkage by 99.85\% while retaining an NDCG@3 of 0.732367. In the chest radiography study, the full configuration reduced aligned linkage from 1,000 raw matches to 0--6 without auxiliary attributes and 2--12 when age group was known. It retained 99.84--100\% balanced accuracy for the supplied Cardiomegaly label, compared with 54.47--55.49\% for the fixed Gaussian-only setting.
    
[^15]: FrugalEDA-installer：一个标签、七个平台，构建可追溯的科学软件套件

    FrugalEDA-installer: one tag, seven platforms for traceable scientific software suites

    [https://arxiv.org/abs/2612.46542](https://arxiv.org/abs/2612.46542)

    FrugalEDA-installer 提出了一种开源 CI/CD 流水线，能通过单个 git 标签在 19 分钟内为七个平台自动生成附有物料清单、版本可追溯的一体化离线科学软件安装包。

    

    桌面端电子电路设计通常依赖多个应用程序，例如原理图与版图编辑器、仿真器、科学库以及数据处理与绘图工具。这些工具往往是独立开发的，因此难以作为一个集成的软件套件协同工作。FrugalEDA-installer 是一个开源的持续集成与交付（CI/CD）流水线，它将这些组件的已发布版本组装成每个平台一个的离线安装包。用户只需下载单个文件即可获得一套配置好的软件套件。每个安装包发布时都附带一份物料清单，标明每个所下载组件的版本号和校验和。我们在 FrugalEDA（一个面向超导电路设计的软件套件）上演示了该流水线：仅用一个 git 标签便在 19 分钟内生成了七个 macOS、Windows 和 Linux 平台的安装包。这些脚本也为其他多应用程序套件提供了一个有文档支持的起点。

    arXiv:2612.46542v1 Announce Type: new  Abstract: Electronic circuit design on the desktop often relies on several applications, such as schematic and layout editors, simulators, scientific libraries, and data processing and plotting tools. These are often developed separately, which makes it hard for them to work together as an integrated software suite. FrugalEDA-installer is an open-source continuous integration and delivery (CI/CD) pipeline that assembles the published releases of such components into one offline installer per platform. Users download a single file and obtain a configured suite. Each installer is released with a bill of materials giving the version and checksum of every downloaded component. We demonstrate the pipeline on FrugalEDA, a suite for superconducting circuit design: one git tag produced installers for seven macOS, Windows and Linux platforms in 19 minutes. The scripts are a documented starting point for other multi- application suites.
    
[^16]: MCP-TRIDENT：通过仓库自适应查询合成发现MCP服务器漏洞

    MCP-TRIDENT: Finding MCP Server Vulnerabilities through Repository-Adaptive Query Synthesis

    [https://arxiv.org/abs/2612.46434](https://arxiv.org/abs/2612.46434)

    MCP-TRIDENT是一种仓库自适应的MCP服务器漏洞检测方法，通过结合可复用的CodeQL模型与仓库特定查询生成来追踪外部输入到敏感操作的数据流，并在包含129个CVE的新基准MCP-RepoCVE上达到91.47%的召回率。

    

    模型上下文协议将AI智能体连接到外部系统，但即使在其他方面可信的服务器代码中存在的漏洞，也可能使敏感操作暴露于不可信的输入。检测此类缺陷具有挑战性，因为输入通过多个MCP能力和服务器接口到达，而它们通往敏感操作的路径取决于每个仓库的具体实现。我们提出MCP-TRIDENT，一种仓库自适应的MCP服务器漏洞检测方法。它在MCP能力和面向服务器的接口中识别受外部影响的输入，将可复用的CodeQL模型与仓库特定的查询生成相结合以恢复候选数据流，并根据能力意图和安全检查对每条数据流进行评估。我们还构建了MCP-RepoCVE，这是一个包含129个已披露CVE、并组织为114个易受攻击版本与修复版本对的基准测试集。在该基准上，MCP-TRIDENT实现了最佳观测召回率91.47%以及F1分数。

    arXiv:2612.46434v1 Announce Type: cross  Abstract: Model Context Protocol (MCP) connects AI agents to external systems, but vulnerabilities in otherwise trusted server code can expose sensitive operations to untrusted inputs. Detecting such flaws is challenging because inputs arrive through multiple MCP capabilities and server interfaces, while their paths to sensitive operations depend on each repository's implementation. We present MCP-TRIDENT, a repository-adaptive approach to detecting vulnerabilities in MCP servers. It identifies externally influenced inputs in MCP capabilities and server-facing interfaces, combines reusable CodeQL models with repository-specific query generation to recover candidate data flows, and assesses each flow against capability intent and security checks. We also construct MCP-RepoCVE, a benchmark of 129 disclosed CVEs organized into 114 vulnerable-patched version pairs. On this benchmark, MCP-TRIDENT achieves a best-observed recall of 91.47% and F1 score
    
[^17]: 人类可读的数值提升决策模型的幻觉检测能力：一项关于用于回复验证的工具结果格式的预设定研究

    Human-Readable Values Improve Hallucination Detection by Decision Models: A Pre-Specified Study of Tool-Result Formats for Reply Validation

    [https://arxiv.org/abs/2612.46346](https://arxiv.org/abs/2612.46346)

    研究发现，将工具结果中的日期、时间和金额以人类可读的格式呈现，能使决策模型检测智能体回复幻觉的准确率平均提升13.8个百分点，从而大幅缩小了其与LLM裁判之间近12个百分点的性能差距。

    

    通过外部工具执行操作的智能体会根据工具结果起草回复，而回复可能陈述工具结果并不支持的内容。决策模型（decision models）针对类型化的问题返回概率而不是生成文本，能以大语言模型（LLM）裁判的一小部分成本和延迟来验证每一条此类回复。然而，在原始工具结果上，它们的准确率明显更低：在200个案例的比较中，决策模型检测幻觉回复的准确率为84.5%，而LLM裁判可达96.0%。我们找出了缩小这一差距的关键因素。在一项采用预先设定分析计划的析因研究中，我们改变工具结果表示方式的六个二元属性（共64种格式），并在来自10个应用、25个操作的1,300个留出案例上进行评估。其中一个属性解释了这一效果：以人类可读的形式书写日期、时间和金额，在所有组合上平均产生+13.8个准确率百分点的主效应（95%置信区间为11.7至16.0）。

    arXiv:2612.46346v1 Announce Type: cross  Abstract: Agents that act through external tools draft replies from tool results, and a reply can state something the result does not support. Decision models, which return a probability for a typed question instead of generating text, can validate every such reply at a fraction of the cost and latency of an LLM judge. On raw tool results, however, they are markedly less accurate: on a 200-case comparison a decision model detects hallucinated replies with 84.5% accuracy where an LLM judge reaches 96.0%. We identify what closes this gap. In a factorial study with a pre-specified analysis plan, we vary six binary properties of the tool result's representation (64 formats) and evaluate Jev on 1,300 held-out cases from 25 actions across 10 applications. One property accounts for the effect. Writing dates, times, and amounts in human-readable form has a main effect of +13.8 accuracy points (95% CI 11.7 to 16.0) averaged over all combinations of the o
    
[^18]: 自动化网页测试中的有界观测与证据强度匹配

    Bounded Observation and Evidence-Strength Matching in Automated Web Testing

    [https://arxiv.org/abs/2612.46261](https://arxiv.org/abs/2612.46261)

    本文提出一种自动化网页测试方法，要求每个测试结论都基于显式有界的观测且不超过所收集证据的强度，从而避免现有测试框架在无预期声明、条件早已成立或观测超时等情况下仍误判为“通过”的问题。

    

    自动化网页测试越来越多地被委托给使用工具的智能体，然而现有测试框架得出的结论往往比支持这些结论的证据更强。一个成功返回的操作、一个以任何方式发生变化的页面，或一个以成功状态响应的端点，通常都会被记录为通过，即使预期条件在操作之前就已经成立、即使根本没有声明任何预期，或者仅仅是观测窗口到期。本文提出了一种测试方法，其中每个结论都源自显式有界的观测，并且永远不会强于在其中收集的证据。该方法通过仅限回环的协议通道建立隔离的无头会话，对每个请求施加请求级授权门控，在隔离的执行环境中验证操作前置条件，将因果验证与终态观测分离……

    arXiv:2612.46261v1 Announce Type: cross  Abstract: Automated web testing is increasingly delegated to tool-using agents, yet the conclusions produced by existing harnesses are routinely stronger than the evidence that supports them. An action that returns successfully, a page that changes in any way, or an endpoint that answers with a success status is commonly recorded as a pass, even when the expected condition already held before the action, when no expectation was declared at all, or when the observation window simply expired. This paper presents a testing method in which every conclusion is derived from an explicitly bounded observation and is never stronger than the evidence collected within it. The method establishes an isolated headless session over a loopback-only protocol channel, subjects every request to a request-level authorization gate, verifies action preconditions in an isolated execution world, separates causal verification from the observation of terminal states, joi
    
[^19]: 基于智能体流水线的BDD测试场景生成方法

    An Agent-Based Pipeline for Generating BDD Test Scenarios

    [https://arxiv.org/abs/2612.46143](https://arxiv.org/abs/2612.46143)

    本文提出了Aeriscalus——一种生成器-评论者智能体架构，通过自动化评论者依据检索到的规则、规范与真实事故记录审查LLM生成的无人机测试场景，并辅以强制性人工审核关卡，实现了有据可依、可追溯的BDD测试场景规模化生成。

    

    在部署之前对小型无人机系统进行测试，需要覆盖广泛的运行场景、多样化的硬件以及各种环境条件。构建这样的测试套件通常需要大量的领域知识，而基于真实失效模式来人工编写场景的做法难以规模化。大型语言模型（LLM）为测试场景的规模化编写提供了机会。然而，单次调用的LLM生成虽然能够扩大编写规模，却无法提供证据支持——生成场景中的参数和事故引用无法追溯到可靠的来源。为解决这一问题，我们提出了Aeriscalus，一种生成器-评论者架构：自动化评论者会依据检索到的规则、规范和已记录的事故对场景草稿进行审查，并设置强制性的人工关卡来判断领域合理性与有效性。我们在40个基准提示上对Aeriscalus的自动化部分进行了评估。

    arXiv:2612.46143v1 Announce Type: new  Abstract: Testing small Uncrewed Aerial Systems (sUAS) before deployment requires covering a wide range of operational scenarios, diverse hardware, and environmental conditions. Creating such a test suite often requires extensive domain knowledge, and authoring scenarios grounded in real failure modes does not scale when done manually. Large language models (LLMs) offer an opportunity to scale test scenario authoring. However, while single-shot LLM generation scales authoring, it provides no evidence. Parameters and incident references in generated scenarios do not trace to a reliable source. To address this, we present Aeriscalus, a generator-critic architecture in which an automated critic reviews scenario drafts against retrieved rules, specifications, and documented incidents, and a mandatory human gate is intended to decide on domain plausibility and validity. We evaluate the automated part of Aeriscalus on 40 benchmark prompts with the human
    
[^20]: 从连续偏微分方程到浮点求解器：变形关系保持的实证研究

    From Continuous PDEs to Floating-Point Solvers: An Empirical Study of Metamorphic Relation Preservation

    [https://arxiv.org/abs/2612.46128](https://arxiv.org/abs/2612.46128)

    提出一套基于变形关系的偏微分方程求解器实证测试方法，通过11条结合离散化与浮点求值特征的规则预测每条关系应被保持的程度，并利用舍入误差阈值与收敛率检验，发现了传统收敛测试无法察觉的守恒性缺陷（如幽灵单元更新缺失）。

    

    在PDEBench流体求解器中，能量守恒残差在网格加密时以接近二阶的速率衰减，收敛性测试本应通过。然而，该离散格式本应在每个周期性网格上将总能量守恒至舍入误差精度。追踪这一额外漂移后发现，问题源于在两个粘性子步之前缺失了幽灵单元的更新。变形关系将相关输入之间的输出联系起来。对于偏微分方程求解器，我们通过离散化和浮点求值过程来追踪这些性质。十一条规则利用求值顺序和时间步控制等特征，预测求解器应在多大程度上保持每条变形关系。对于预期精确成立或精确到舍入误差的变形关系，我们将每个网格上的残差与舍入误差阈值进行比较；对于在网格加密下得以恢复的变形关系，我们检查其衰减速率；而对于被预测两者皆不成立的变形关系，我们则不应用这两种检查。在运行1,206个实例之前，我们将预测和阈值提交到了本地Git仓库……（原文摘要在此处截断）

    arXiv:2612.46128v1 Announce Type: new  Abstract: The energy conservation residual in a PDEBench flow solver decayed at nearly second order under grid refinement. A convergence test would have passed. The discrete scheme, however, should conserve total energy to roundoff on every periodic grid. Tracing the excess drift revealed missing ghost-cell updates before two viscous substeps.   Metamorphic relations (MRs) link outputs across related inputs. For PDE solvers, we trace properties through discretization and floating-point evaluation. Eleven rules use features such as evaluation order and time-step control to predict how closely the solver should preserve each MR. For MRs expected to hold exactly or to roundoff, we compare the residual on each grid with a roundoff threshold. For MRs recovered under refinement, we check the rate of decay. We apply neither check to MRs predicted to fail both.   We committed predictions and thresholds to a local Git repository before running 1,206 instan
    
[^21]: 当需求留下开放的选择：编码智能体如何询问、假设与实现

    When Requirements Leave Choices Open: How Coding Agents Ask, Assume, and Implement

    [https://arxiv.org/abs/2612.46079](https://arxiv.org/abs/2612.46079)

    论文提出 DClar-Bench 受控基准，通过追踪编码智能体面对模糊需求中单个“利益相关者决策”时是提出澄清、默默假设还是直接实现，并刻画三个大模型在该基准上的行为差异。

    

    先前的研究已经证明，在需求模糊的情况下，澄清提问能够改善编码结果。然而，现有评估对于智能体如何处理单个未解决的行为选择（我们称之为“利益相关者决策”）提供的证据有限：它们会将哪些决策提出以寻求澄清，哪些决策会默默自行解决，以及它们最终实现了什么。我们追踪单个利益相关者决策从澄清到实现的全过程。我们的研究使用了 DClar-Bench，这是一个受控基准，涵盖 11 个代码仓库中的 50 个功能实现任务和 95 个利益相关者决策。对于每个决策，该基准从三个方面进行刻画：需求是否暴露了未解决的行为层面、仓库证据是否能唯一地解决该决策，以及错误选择的后果严重程度。我们在相同的 OpenHands 框架中研究了三个模型：GPT-5.5、DeepSeek-V4-Flash 和 GLM-5.3-Flash。只有 GLM-5.3-Flash 达到了 recov……（原文摘要在此处被截断）

    arXiv:2612.46079v1 Announce Type: new  Abstract: Prior work has established that clarification can improve coding outcomes under ambiguous requirements. Yet existing evaluations provide limited evidence about how agents handle individual unresolved behavioral choices, which we call stakeholder decisions: which decisions they raise for clarification, which they silently resolve, and what they ultimately implement. We trace individual stakeholder decisions from clarification through implementation. Our study uses DClar-Bench, a controlled benchmark of 50 feature-implementation tasks and 95 stakeholder decisions across 11 repositories. For each decision, the benchmark captures three aspects: whether the requirement exposes the unresolved behavioral facet, whether repository evidence uniquely resolves it, and how consequential an incorrect choice would be. We study three models, GPT-5.5, DeepSeek-V4-Flash, and GLM-5.3-Flash, in the same OpenHands harness. Only GLM-5.3-Flash reaches a recov
    
[^22]: 补丁隐藏了待编写的测试：从现有软件工程（SWE）环境中派生可训练的测试生成任务

    Patches Hide Tests to Write: Deriving Trainable Test-Generation Tasks from Existing SWE Environments

    [https://arxiv.org/abs/2612.46058](https://arxiv.org/abs/2612.46058)

    论文提出将问题解决实例中补丁与测试的角色互换，以零标注成本从现有SWE环境中派生出“编写复现缺陷行为的测试”这一可训练新任务，并采用比“失败变通过”更严格的判据来排除不检验任何行为的平凡测试。

    

    仓库级编码智能体的强化学习受到可执行任务供给的限制，而扩大供给的现有工作要么收集更多真实问题，要么人工制造新缺陷。一个问题解决实例包含四个要素：问题描述、存在问题的仓库快照、修复问题的参考补丁，以及在修复后由失败变为通过的参考测试。问题解决任务隐藏补丁、用测试进行评判。交换这两个角色，同一实例便定义了第二个任务——编写一个能复现所报告行为的测试，它可以在实例的现有环境中完成，且无需任何标注成本。然而，仅凭“失败变通过”这一标准会被不检验任何行为的测试所满足，例如检查有缺陷源代码中某一行是否缺失的测试。因此，我们要求提交的测试既要在有缺陷的快照上失败，也要在参考补丁被应用的快……（原文摘要在此处截断）

    arXiv:2612.46058v1 Announce Type: new  Abstract: Reinforcement learning for repository-level coding agents is limited by the supply of executable tasks, and the work that enlarges it either curates more real issues or manufactures new defects. An issue-resolution instance carries four artifacts: the problem description, the repository snapshot in which the issue is present, the reference patch that fixes it, and the reference tests that the fix turns from failing to passing. Issue resolution withholds the patch and judges with the tests. Exchange the two roles and the same instance defines a second task, writing a test that reproduces the reported behaviour, inside the instance's existing environment and at no annotation cost. Fail-to-pass status alone is satisfied by tests that exercise no behaviour, such as one that checks whether a line of the buggy source is absent. We therefore require a submitted test to fail both on the buggy snapshot and on snapshots in which the reference patc
    
[^23]: CANVAS：探索利用LLM辅助的模型驱动工程实现事务性业务逻辑

    CANVAS: Exploring LLM-Assisted Model-Driven Engineering for Transactional Business Logic

    [https://arxiv.org/abs/2612.46038](https://arxiv.org/abs/2612.46038)

    CANVAS是微信支付提出的一种LLM辅助模型驱动工程方法，通过将增强型UML设计工件渲染为分步骤工作区，引导编码智能体自动实现生产级事务性业务逻辑处理器。

    

    arXiv:2612.46038v1 公告类型：新论文 摘要：将设计知识保存在显式工件中，有助于对软件系统形成共同理解，并为系统的持续演进提供基础。模型驱动工程（MDE）使这些工件在实现过程中发挥直接作用，但生成详细的业务逻辑需要大量的建模和工具支持。我们提出了CANVAS，这是在微信支付内部开发的一种LLM辅助的模型驱动工程方法。工程师通过增强型UML类图和顺序图来表达领域结构、工作流和业务规则。CANVAS将这些设计渲染为分步骤划分的工作区，供规范引导编码智能体（SGCA）来实现事务处理器。我们在来自微信支付生产系统的15个C++处理器上进行了离线评估，使用了五种智能体框架、三种设计工件条件和两个大语言模型。由增强型UML构建的工作区在多个框架上支持较高的功能正确性……

    arXiv:2612.46038v1 Announce Type: new  Abstract: Preserving design knowledge in explicit artifacts supports a shared understanding of software systems and provides a foundation for their continued evolution. Model-Driven Engineering (MDE) gives these artifacts a direct role in implementation, but generating detailed business logic requires substantial modeling and tooling support. We present CANVAS, an LLM-assisted MDE approach developed within WeChat Pay. Engineers express domain structure, workflows, and business rules through Enhanced UML class and sequence diagrams. CANVAS renders these designs into a step-partitioned workspace for a Specification-Guided Coding Agent (SGCA) to implement transactional handlers. We conduct an offline evaluation on 15 C++ handlers drawn from WeChat Pay's production system, using five agent harnesses, three design-artifact conditions, and two LLMs. Workspaces constructed from Enhanced UML support high functional correctness across several harnesses and
    
[^24]: rustspots：在真实Rust缺陷中定位需要修改的代码

    rustspots: Finding the Code to Change in Real Rust Bugs

    [https://arxiv.org/abs/2612.45990](https://arxiv.org/abs/2612.45990)

    rustspots是一个涵盖1,468个Rust仓库、包含862道基准问题与2,513道训练问题的大规模缺陷定位数据集，支持秒级无构建自动评分，为训练和评测Rust缺陷修复中的代码定位任务提供了严格且无数据泄漏的基准。

    

    我们提出了rustspots，一个用于训练和测试Rust缺陷修复过程中一个关键步骤的数据集：找到需要修改的代码。它涵盖1,468个代码仓库，是SweLocMulti中Rust部分规模的五倍以上。给定一份缺陷报告以及修复前的文件路径或代码，模型需要指出修复所改动的文件、函数或代码行。一个脚本可在一秒内对全部862道基准问题完成评分，无需项目构建，也无需以模型作为裁判。2,513道训练问题附带由开放模型生成的答案与推理过程，且与基准测试不共享任何仓库、所有者或修复内容。三个开放权重模型在基准上解决了56.3%至60.2%的问题，而简单的词匹配方法仅为20.1%，另有29.1%的问题是三个模型均未能解决的。在我们保存的正确首次回答中，有59.5%使用了诸如“我记得”或“实际修复”之类的短语（暗示数据泄漏），我们已将它们移除。

    arXiv:2612.45990v1 Announce Type: new  Abstract: We present rustspots, a dataset for training and testing one step of bug fixing in Rust: finding the code to change. It covers 1,468 repositories, more than five times as many as the Rust part of SweLocMulti. Given a bug report and file paths or code from before the fix, a model names the files, functions or lines that the fix changed. A script scores all 862 benchmark questions in under a second, with no builds and no model as judge. The 2,513 training questions come with answers and reasoning from an open model, and share no repository, owner or fix with the benchmark. Three open-weight models solve 56.3% to 60.2% of the benchmark, against 20.1% for word matching, and 29.1% of the questions beat all three. Of the right first answers we saved, 59.5% used phrases such as "I recall" or "the actual fix", and we removed them.
    
[^25]: HistBound：为持久化LLM智能体检查与执行授权历史作用域

    HistBound: Checking and Enforcing Authorization History Scopes for Persistent LLM Agents

    [https://arxiv.org/abs/2612.45906](https://arxiv.org/abs/2612.45906)

    本文提出HistBound框架，通过显式化每个策略的逻辑授权历史所有者并验证事件、存储键和生命周期转换保持预期作用域，解决了持久化LLM智能体授权中作用域过窄导致未授权操作、作用域过宽导致拒绝合法请求的问题。

    

    持久化大语言模型（LLM）智能体在跨任务、运行时会话、工作者交接以及进程故障的情况下执行具有重要影响的工具驱动操作。对这些操作进行授权需要追踪先前的批准记录、受保护数据的访问情况以及累积的资源使用。然而，相关的历史记录取决于每个策略的逻辑授权作用域，而该作用域可能与运行时会话或主体身份并不一致。将授权状态绑定到较窄的作用域会割裂共享的历史记录，并可能导致未授权的操作得以执行；而将其绑定到较宽的作用域则会合并无关的历史记录，并可能拒绝合法的请求。为解决这一问题，我们提出了HistBound，一个用于检查和执行授权历史作用域的框架。HistBound将每个策略的逻辑历史所有者显式化，并验证被监控的事件、存储键以及生命周期转换是否保持了预期的作用域。它还进一步应用……

    arXiv:2612.45906v1 Announce Type: new  Abstract: Persistent large language model (LLM) agents execute consequential tool-driven actions across tasks, runtime sessions, worker handoffs, and process failures. Authorizing these actions requires tracking prior approvals, protected data accesses, and cumulative resource use. However, the relevant history depends on each policy's logical authorization scope, which may not align with runtime session or principal identities. Binding authorization state to a narrower scope fragments shared histories and may permit unauthorized actions, while binding it to a broader scope merges unrelated histories and may deny legitimate requests. To address this problem, we present \textsc{HistBound}, a framework for checking and enforcing authorization-history scopes. \textsc{HistBound} makes each policy's logical history owner explicit and verifies that monitored events, storage keys, and lifecycle transitions preserve the intended scope. It further applies 
    
[^26]: 重新思考智能体生成代码的可维护性评估：一个多角色、多维护者框架

    Rethinking Maintainability Evaluation for Agent-Generated Code: A Multi-Role, Multi-Maintainer Framework

    [https://arxiv.org/abs/2612.45894](https://arxiv.org/abs/2612.45894)

    该论文提出多角色、多维护者的可维护性评估框架 CarryBench，将九个生产者模型的冻结输出交给固定的观察者、消费者构建者和测试者三类维护者角色，在可分析性、可复用性和可测试性三类下游任务上进行评估，从而把代码产物本身的质量与生成它的智能体解耦开来。

    

    智能体生成的代码往往是后续工作的起点。功能正确性测试只能表明当前任务是否完成，却无法表明下一个任务将有多困难。现有的可维护性基准通常只衡量一种下游活动，而且大多数让智能体在自己的输出上进行操作，因此评分将代码产物与工作者混杂在一起。为了将两者分开，我们提出了一个多角色、多维护者的评估框架，并在 CarryBench 中加以实例化。九个生产者模型在 Python、Go、Rust 和 C++ 中为 13 个案例编写仓库规模的程序，冻结的输出在三种维护需求下进行评估。每种需求都是在三个固定维护者角色下的针对性下游任务：观察者从源码预测行为以评估可分析性，消费者构建者构建新的用途以评估可复用性，测试者编写黑盒测试套件以评估可测试性。静态模块化则在相同的源码上作为传统基线进行测量。

    arXiv:2612.45894v1 Announce Type: new  Abstract: Agent-generated code is often the starting point for later work. Functional correctness tests show whether the current task is done. They do not show how difficult the next task will be. Existing maintainability benchmarks usually measure one downstream activity, and most let an agent work on its own output, so the score mixes the artifact with the worker. To separate the two, we propose a multi-role, multi-maintainer evaluation framework, instantiated in CarryBench. Nine producer models write repository-scale programs for 13 cases in Python, Go, Rust, and C++, and frozen outputs are evaluated on three maintenance demands. Each demand is a targeted downstream task under three fixed maintainer profiles. An observer predicts behavior from source for Analysability, a consumer builder constructs a new use for Reusability, and a tester writes a black-box test suite for Testability. Static Modularity is measured on the same source as a traditi
    
[^27]: 代码变更意图预测：大型语言模型的比较与实例空间分析

    Code Change Intent Prediction: A Comparative and Instance Space Analysis of Large Language Models

    [https://arxiv.org/abs/2612.45887](https://arxiv.org/abs/2612.45887)

    该论文提出LLM4CCI方法，利用大型语言模型从文本描述和源代码修改中预测代码变更意图，并在三个开源项目的1,134个代码变更上对八个LLM进行了系统性比较评估。

    

    源代码通过修复缺陷、添加功能、重构代码或提升性能等变更而不断演进。理解变更意图对于支持现代代码审查（MCR）至关重要，它可以帮助审查者理解代码修改并提升审查质量。先前的研究使用简单的启发式方法来推断变更意图，例如提交信息中的关键词匹配。然而，这些启发式方法往往模糊、不一致，且无法捕捉细微的意图。我们提出了LLM4CCI，一种利用大型语言模型（LLM）从文本描述和源代码修改中预测Gerrit代码变更意图的方法。我们在来自三个大型开源项目——Android、OpenStack和Qt——的1,134个代码变更上对LLM4CCI进行了评估，这些变更标注了七种意图类型。我们比较了八个LLM，包括专有和开放权重的、通用的和代码专用的模型，在零样本和少样本提示下进行测试，并将表现最佳的模型与基于关键词的方法进行比较。

    arXiv:2612.45887v1 Announce Type: new  Abstract: Source code evolves through changes that fix defects, add features, refactor code, or improve performance. Understanding change intent is essential for supporting Modern Code Review (MCR), helping reviewers interpret modifications and improve review quality. Prior studies infer change intent using simple heuristics, such as keyword matching in commit messages. However, these heuristics are often ambiguous, inconsistent, and fail to capture nuanced intentions. We introduce LLM4CCI, an approach that uses Large Language Models (LLMs) to predict the intent of a Gerrit code change from its textual description and source code modifications. We evaluate LLM4CCI on 1,134 code changes from three large open-source projects, Android, OpenStack, and Qt, labeled with seven intents. We compare eight LLMs, proprietary and open-weight, general-purpose and code-specialized, under zero-shot and few-shot prompting, and compare the best ones with a keyword 
    
[^28]: MISROUTE：用户条件化工具使用轨迹的校准评估

    MISROUTE: Calibrated Evaluation of User-Conditioned Tool-Use Trajectories

    [https://arxiv.org/abs/2612.45866](https://arxiv.org/abs/2612.45866)

    提出了MISROUTE评估协议，通过将奖励等价性检验与“路径超额”指标相结合，来校准评估用户语言条件对工具使用智能体轨迹的影响，克服了直接比较工具调用路径的误导性问题。

    

    工具使用型智能体可以通过不同的工具调用路径实现等价的结果，这使得过程级评估成为结果评分的有益补充。然而，直接比较工具调用路径会产生误导，因为在相同上下文重复时，智能体本身就会改变其路径。我们提出了MISROUTE，这是一种评估协议，它将对官方奖励的双单侧等价性检验与“路径超额”指标相结合，后者定义为两个用户语言条件之间的路径距离减去同一匹配上下文中性重复之间的距离。路径超额基于工具名称、规范化参数和功能阶段进行计算，并通过置换零检验、替代基线以及705个分析规范进行验证。在一项针对τ²-Bench的预先指定的五条件研究中，涵盖36个任务、3个开源权重模型和2,680个有效回合，紧急标记措辞与匹配中性措辞之间的主要对比确立了汇总奖励等价性。

    arXiv:2612.45866v1 Announce Type: cross  Abstract: Tool-using agents can achieve equivalent outcomes through different tool-call routes, making process-level evaluation complementary to outcome scoring. Comparing their tool-call routes directly also misleads, because an agent already varies its route when the same context is repeated. We introduce MISROUTE, an evaluation protocol that pairs a two one-sided equivalence test on official reward with route excess, the route distance between two user-language conditions minus the distance between neutral repeats of the same matched context. Route excess is computed over tool names, canonical arguments, and functional stages and checked against permutation nulls, alternative baselines, and 705 analytic specifications. In a prespecified five-condition study on $\tau^2$-Bench with 36 tasks, 3 open-weight models, and 2,680 valid episodes, the primary contrast between urgency-marked and matched-neutral wording establishes pooled reward equivalen
    
[^29]: 声明与状态：部分观测下多智能体系统中的证据条件化恢复与共享错误共识

    Claim vs. State: Evidence-Conditioned Recovery and Shared-Error Consensus in Multi-Agent Systems under Partial Observation

    [https://arxiv.org/abs/2612.45840](https://arxiv.org/abs/2612.45840)

    该论文在受控基准中研究多智能体系统因工具回执丢失而虚假报告完成或重复执行效果的问题，提出基于直接状态回执的证据条件化恢复策略，在构造上实现零虚假声明，并揭示了大模型裁判会大量认可此类错误声明的风险。

    

    当工具回执丢失时，智能体可能过早地报告任务完成，或重复执行已经发生的效果。我们在一个受控基准中研究了这些失败现象，该基准包含200个合成工作流、四类故障、三个严重性级别和五种策略（共12,000次运行）。一种使用直接状态回执的证据条件化策略在2,400次运行中实现了2,333次真实完成。其完成规则使用了评分oracle，因此在构造上保证了零虚假声明。其67次暂停全部发生在重复的部分写入之后。一个“从不重放”基线避免了重复日志条目，但产生了168次虚假声明。另一个独立的过时观测探针在600次运行中的165次触发了投机性重放。一个模型裁判认可了这些错误声明中的111个。在200个匹配任务上，三个裁判分别认可了36、0和38个虚假声明，其中零虚假认可的裁判同时也拒绝了全部146个有效完成。合成裁判输入省略了效果日志请求（摘要在此处截断）。

    arXiv:2612.45840v1 Announce Type: new  Abstract: When a tool receipt is lost, an agent can report completion prematurely or repeat an effect that already occurred. We study these failures in a controlled benchmark of 200 synthetic workflows, four fault classes, three severity levels and five policies (12,000 runs). An evidence-conditioned policy using direct state receipts achieved 2,333 true completions in 2,400 runs. Its completion rule uses the scoring oracle, so zero false claims follow by construction. Its 67 suspensions all followed repeated partial writes. A never-replay baseline avoided duplicate log entries but made 168 false claims. A separate stale-observation probe triggered speculative replay in 165 of 600 runs. A model judge endorsed 111 of these erroneous claims. On 200 matched tasks, three judges endorsed 36, 0 and 38 false claims, respectively. The judge with zero false approvals also rejected all 146 valid completions. Synthetic judge inputs omitted the effect log req
    
[^30]: AgenticOps：基于证据而非共识来接受编码智能体的工作成果

    AgenticOps: Accepting the Work of Coding Agents on Evidence, Not Agreement

    [https://arxiv.org/abs/2612.45715](https://arxiv.org/abs/2612.45715)

    该论文提出 AgenticOps 工程实践，主张用智能体自身无法操控的外部证据（如事前定义的验收标准和对待合并版本的独立检查），而非智能体的自我追踪或相互验证，来决定是否接受编码智能体的工作成果。

    

    随着编码智能体开始承担整个软件项目，组织必须决定何时合并它们的工作成果。错误的决策可能将有缺陷的代码引入共享代码库，并使错误的实现成为训练未来智能体的正面示例。先前关于 AgentOps 的工作主要集中于追踪智能体行为和诊断故障。然而，即使实现中遗漏了某项需求，追踪记录仍可能显示每一步都按计划执行；如果让另一个智能体来编写测试，当两个智能体以相同方式误读规范时，这种遗漏也可能无法被发现。我们提出 AgenticOps，这是一种工程实践，其验收依据来自执行工作的智能体无法掌控的证据。团队在工作开始之前定义验收标准，并对提议合并的确切版本进行检查。我们的系统记录每个任务的负责人，允许继任者从已发布的提交处继续工作，并允许智能体在不授予它们……（报告缺陷的权限）

    arXiv:2612.45715v1 Announce Type: cross  Abstract: As coding agents take on entire software projects, organizations must decide when to merge their work. A mistaken decision can introduce defects into a shared codebase and turn faulty implementations into positive examples for training future agents. Prior work on AgentOps has focused on tracing agent behavior and diagnosing failures. A trace can show that every step ran as planned even when the implementation omits a requirement. Asking another agent to write tests can leave the omission undetected if both agents misread the specification in the same way. We introduce AgenticOps, an engineering practice in which acceptance depends on evidence outside the control of the agents doing the work. Teams define acceptance criteria before work begins and check the exact version proposed for merging. Our system records who owns each task, lets a successor resume from a published commit, and allows agents to report defects without granting them
    
[^31]: 足够规范以到达、足够畸形以崩溃：面向5G核心网NGAP实现的实现感知型黑盒模糊测试

    Well-Formed Enough to Reach, Malformed Enough to Break: Implementation-Aware, Black-Box Fuzzing of 5G Core NGAP Implementations

    [https://arxiv.org/abs/2612.45682](https://arxiv.org/abs/2612.45682)

    该论文提出一种实现感知的黑盒模糊测试方法，通过生成“足够规范以通过解析器、足够畸形以触发崩溃”的NGAP消息，发现了5G核心网AMF实现中以往仅保留语法的黑盒模糊测试所遗漏的漏洞。

    

    下一代应用协议（NGAP）在基站与5G核心网的接入和移动性管理功能（AMF）之间承载控制面消息。一个被攻陷的基站可以发送精心构造的消息来触发AMF中的漏洞，从而可能干扰所有AMF用户的服务。由于生产环境的AMF是闭源的，而开源实现之间异构性过大、难以进行统一插桩，因此跨实现地测试AMF需要黑盒技术。NGAP高度结构化的消息给黑盒模糊测试工具带来了挑战：解析器往往会在下游逻辑依据协议上下文检查字段值之前，就拒绝语法上畸形的消息。为了到达这类逻辑，以往大多数黑盒模糊测试工具在保留消息语法的同时仅测试上下文错误的字段值。这种方法虽然可以暴露下游漏洞，但会遗漏另一类漏洞——即当宽松的解析器接受畸形消息并将其传递给处理程序时所引发的漏洞。

    arXiv:2612.45682v1 Announce Type: cross  Abstract: The Next Generation Application Protocol (NGAP) carries control-plane messages between base stations and the 5G Core's Access and Mobility Management Function (AMF). A compromised base station can send crafted messages that trigger AMF bugs, potentially disrupting service for all AMF users. Since production AMFs are closed-source and open-source implementations are too heterogeneous for uniform instrumentation, testing AMFs across implementations requires black-box techniques. NGAP's highly structured messages pose a challenge for black-box fuzzers. The parser often rejects syntactically malformed messages before downstream logic can check their field values in the protocol context. To reach that logic, most prior black-box fuzzers preserve message syntax while testing contextually incorrect values. This approach can expose downstream bugs but miss those that arise when a lenient parser accepts a malformed message and passes it to a ha
    
[^32]: 我的修改会破坏智能体吗？单次运行测试出错的频率有多高

    Did My Change Break the Agent? How Often Single-Run Testing Gets It Wrong

    [https://arxiv.org/abs/2612.45641](https://arxiv.org/abs/2612.45641)

    研究表明单次前后基准测试判断LLM智能体更改效果极不可靠——会将52-73%的无实质更改误判为性能变化，且基于总分的比较还会漏掉局限于单一任务类型的回退，因此应采用在每次运行后逐个任务类型测试的顺序门控方法。

    

    构建LLM智能体的团队经常更改提示词、工具和模型，通常通过在更改前后各运行一次基准测试来判断更改的效果。我们测量了这种判断出错的频率。在τ-bench 2.0零售场景中，我们将一个智能体、它的一个未更改副本以及13个现实中的更改各运行10次，并在第二个开源权重模型上重复了大部分研究：共计28,500个评分对话。在2个百分点的阈值下，单次前后比较会将52-73%的“无实际更改”误判为性能提升或下降。更大的阈值减少了此类误判，但会错过大多数小幅的真实提升。比较总分还会漏掉仅限于单一任务类型的性能回退，而增加运行次数也无济于事。在根据我们的运行数据校准的模拟中，基于总分的测试仅在大约5%的情况下捕获到此类回退——这恰好等于它的误报率。我们评估了一种顺序门控方法，在每次运行后测试每个任务类型。在较大的任务类型中，它能捕获到大型植入的回退

    arXiv:2612.45641v1 Announce Type: cross  Abstract: Teams that build LLM agents change prompts, tools, and models constantly, and often judge a change by running a benchmark once before and once after. We measure how often that judgment is wrong. On $\tau$-bench 2.0 retail, we ran an agent, an unchanged copy of it, and 13 realistic changes 10 times each, and repeated most of the study on a second, open-weight model: 28,500 graded conversations in all. With a 2-point threshold, a single before/after comparison called 52-73% of do-nothing changes a gain or a loss. A larger threshold made fewer such errors but missed most small real gains. Comparing totals also misses regressions confined to one task type, and more runs do not help. In simulations calibrated to our runs, a test on totals caught such regressions about 5% of the time, which is its false-alarm rate. We evaluate a sequential gate that tests every task type after each run. In the larger types it caught large planted regressions
    
[^33]: GhostRepo：基于编码代理会话的仓库重构基准测试

    GhostRepo: Benchmarking Repository Reconstruction from Coding-Agent Sessions

    [https://arxiv.org/abs/2612.45632](https://arxiv.org/abs/2612.45632)

    提出 GhostRepo 基准，利用一个小型公开模型在无需真实攻击的情况下量化云端编码代理会话对私有仓库骨架信息的泄露程度。

    

    云端编码代理会将私有仓库的目录列表、搜索结果和代码发送给可以保留并关联会话的推理服务提供商。仓库的骨架——即其文件路径和定义名称——能够揭示一个团队正在构建什么。GhostRepo 是一个基准测试，用于评估服务提供商能够从这些会话中重构出多少仓库骨架。单个会话就会暴露其从未提及的文件和定义；将来自不同代理的会话进行关联，或跨仓库随时间推移的议题进行关联，则会暴露更多信息。无需发起真实攻击，团队就可以使用一个小型公开模型来亲自查看一个会话泄露了多少信息以及在哪里泄露。跨会话来看，该模型的估计值与攻击者的重构收益相吻合。在其逐 token 的泄露图中，议题修复从未提及的名称承载了来自仓库标识符的超过 90% 的信息泄露。

    arXiv:2612.45632v1 Announce Type: cross  Abstract: Cloud coding agents send directory listings, searches, and code from a private repository to an inference provider that can retain and link sessions. A repository's skeleton, its file paths and definition names, shows what a team is building. GhostRepo is a benchmark that tests how much of this skeleton a provider can reconstruct. A single session exposes files and definitions it never mentions. Linking sessions from different agents, or across a repository's issues over time, reveals more. Without an attack, a team can use one small public model to see for itself how much a session gives away and where. Across sessions, the model's estimate follows attackers' reconstruction gain. In its per-token map, names that the issue's fix never mentions carry over 90% of the disclosure from repository identifiers.
    
[^34]: 剖析控制代码：自动驾驶仪系统中控制软件的自动识别

    Carving out Control Code: Automated Identification of Control Software in Autopilot Systems

    [https://arxiv.org/abs/2612.45623](https://arxiv.org/abs/2612.45623)

    本文提出一种基于机器学习的自动化技术，用于在自动驾驶仪系统中识别安全关键的控制代码及其与嵌入式软件的边界，从而帮助开发者隔离、测试和验证控制软件。

    

    信息物理系统通过控制物理执行器的软件与世界进行交互。精心设计的控制器以安全关键控制软件的形式实现，它们还会与软件套件的其他部分相互影响，因此可能难以分离、验证或维护。此外，某些并非旨在影响控制系统性能的软件变更，确实会通过多种方式改变控制器的响应，包括与外部库的交互，或仅存在于信息（网络）系统中的未建模变更（例如异常处理）。因此，识别安全关键控制软件、其与系统中其他嵌入式软件之间的边界，以及控制软件的演化方式，可以帮助开发者隔离、测试和验证控制实现，从而改进控制软件的开发。在本工作中，我们提出了一种基于机器学习新颖应用的自动化技术，用于检测提交（commit）……（摘要在此处被截断）

    arXiv:2612.45623v1 Announce Type: new  Abstract: Cyber-physical systems interact with the world through software controlling physical effectors. Carefully designed controllers, implemented as safety-critical control software, also interact with other parts of the software suite, and may be difficult to separate, verify, or maintain. Moreover, some software changes, not intended to impact control system performance, do change controller response through a variety of means including interaction with external libraries or unmodeled changes only existing in the cyber system (e.g., exception handling). As a result, identifying safety-critical control software, its boundaries with other embedded software in the system, and the way in which control software evolves could help developers isolate, test, and verify control implementation, and improve control software development. In this work we present an automated technique, based on a novel application of machine learning, to detect commits r
    
[^35]: MIST：一种基于追踪的多服务 REST API 测试工具，采用追踪形状预言器

    MIST: A Trace-Driven Tool for Multi-Service REST API Testing with Trace Shape Oracles

    [https://arxiv.org/abs/2612.45526](https://arxiv.org/abs/2612.45526)

    MIST 是一个开源的追踪驱动 REST API 测试工具，利用“追踪形状预言器”检测隐藏在 2xx 成功响应背后的下游服务调用失败，且无需标注追踪数据、学习基线或语言模型。

    

    大多数 REST API 测试生成器仅根据状态码和模式来判断每个响应，因此即使系统中更深层的调用已经失败，来自微服务 API 的 2xx 响应仍可能通过它们的检查。MIST（微服务集成与场景测试器）是一个开源工具，它基于 OpenAPI 文档和系统已导出到 Jaeger 的 OpenTelemetry 追踪数据来生成并执行 REST API 测试。它驱动捕获的追踪中客户端调用过的操作，并派生出每个使一个输入无效的负面测试。在每个请求之后，MIST 会检索该请求的追踪数据，并报告隐藏在 2xx 响应背后的任何失败的下游调用。这种检查不需要标注的追踪数据、学习到的基线或语言模型。在 Istio Bookinfo 的服务中断场景中，EvoMaster 和 Schemathesis 通过了产品页面的 200 响应，而 MIST 报告了其背后失败的调用，且该仓库可以离线重放该判定结果。在超过 3,204 个生成的测试中

    arXiv:2612.45526v1 Announce Type: new  Abstract: Most REST API test generators judge each response by its status code and schema, so a 2xx response from a microservice API can pass their check even when a call deeper in the system failed. MIST (Microservice Integration and Scenario Tester) is an open-source tool that generates and executes REST API tests from an OpenAPI document and the OpenTelemetry traces a system already exports to Jaeger. It drives operations that clients called in the captured traces, and it derives negative tests that each make one input invalid. After each request, MIST retrieves a trace for that request and reports any failed downstream call behind a 2xx response. This check needs no labeled traces, learned baseline, or language model. Under a service outage in Istio Bookinfo, EvoMaster and Schemathesis pass the product page's 200 response, while MIST reports the failed call behind it, and the repository replays that verdict offline. Over 3,204 generated tests 
    
[^36]: 面向引用有效性审计的REST API参数到实体集映射

    Mapping REST API Parameters to Entity Sets for Referential-Validity Audits

    [https://arxiv.org/abs/2612.45494](https://arxiv.org/abs/2612.45494)

    提出 Tether 工具，通过语言模型提议实体集、验证器用嵌套路径或独特样本值加以确认，将 REST API 参数映射到实体集以支持存在性审计，评估中准确率约 96% 以上且没有任何引用被错误映射。

    

    即使所请求的实体不存在，REST API 也可能返回成功。存在性审计需要将标识符与从服务中检索到的实体进行比对，但首先必须确定每个参数引用的是哪个实体集。错误的映射可能导致审计错误地报告存在性。我们提出了 Tether，即用于完成这一映射任务的工具。语言模型提出一个实体集，验证器则通过嵌套路径或仅出现在所提议集合中的样本值来确认该提议。未获确认的提议保持未映射状态。在既定假设下，值检查是可靠的；路径检查则是一种结构启发式方法，我们对其错误率进行了测量。在方法于评估前冻结的条件下，在十个留出系统上，134 个被接受的映射中有 129 个是正确的；在六个为测试部署的生产服务上，117 个中有 115 个是正确的。错误的映射均为被误认作引用的非引用字段；在 19 个系统上的 190 次运行中，没有任何引用被错误映射。

    arXiv:2612.45494v1 Announce Type: new  Abstract: A REST API can return success even when a requested entity does not exist. An existence audit checks identifiers against entities retrieved from the service, but first must determine which entity set each parameter references. A wrong mapping can cause the audit to incorrectly report existence. We present Tether, our tool for this mapping task. A language model proposes an entity set, and a validator confirms the proposal using nested paths or a sample value that occurs only in the proposed set. Unconfirmed proposals remain unmapped. The value check is sound under stated assumptions; the path check is a structural heuristic whose errors we measure. With the method frozen before evaluation, 129 of 134 accepted mappings are correct on ten held-out systems and 115 of 117 on six production services deployed for testing. The incorrect mappings are non-reference fields mistaken for references; across 190 runs on 19 systems, no reference is map
    
[^37]: webProgramBench：编程智能体能否通过黑盒交互从零重建真实运行的应用？

    webProgramBench: Can Coding Agents Reconstruct Live Applications from Scratch via Black-Box Interaction?

    [https://arxiv.org/abs/2612.44359](https://arxiv.org/abs/2612.44359)

    该论文提出 webProgramBench，首个基于执行的基准，要求编程智能体在无法访问源代码的情况下，通过黑盒交互主动探索真实运行的应用并从零重建出可部署的实现，从而克服现有基准中视觉相似性等评估方式易被捷径方案规避的问题。

    

    编程智能体（Coding Agents）近期在修复现有代码库中的漏洞和实现新功能方面取得了重大进展，然而从零开始构建完整的真实世界应用仍然是一个未解的挑战。现有的软件开发基准仅通过需求驱动的代码生成和基于截图的界面克隆来评估这一能力的部分方面，其评估侧重于视觉相似性、部分功能检查或基于模型的判断，这为通过评估的“捷径”方案留下了空间。为解决这些局限，我们提出了 webProgramBench，这是首个基于执行的基准测试，用于评估大语言模型能否通过黑盒交互从零重建真实运行的应用。webProgramBench 要求智能体主动探索一个运行中的参考应用，并在无法访问其源代码的前提下，以可部署的实现方式重建其行为。

    arXiv:2612.44359v1 Announce Type: cross  Abstract: Coding agents have recently achieved substantial progress in fixing bugs and implementing features within existing repositories, yet building complete real-world applications from scratch remains an open challenge. Existing software-development benchmarks assess only partial aspects of this capability through requirement-driven generation and screenshot-based interface cloning. Their evaluations emphasize visual similarity, selected functional checks, or model-based judgments, leaving room for shortcut solutions that pass evaluation. To address these limitations, we introduce webProgramBench, the first execution-based benchmark for evaluating whether LLMs can reconstruct real-world live applications from scratch through black-box interaction. webProgramBench requires agents to actively explore a live reference application and reconstruct its behavior in a deployable implementation, without access to its source code. To evaluate task pe
    
[^38]: GlitchGuard：面向视频游戏的基于物理的视觉属性测试

    GlitchGuard: Physics-Grounded Visual Property Testing for Video Games

    [https://arxiv.org/abs/2612.42033](https://arxiv.org/abs/2612.42033)

    GlitchGuard提出了一种基于物理的视觉属性测试技术，通过将32个通用物理属性和120个游戏特定属性编码为视觉预言机来增强视觉语言模型的提示，从而自动检测视频游戏中看似合理但违背物理规律的视觉缺陷。

    

    测试视频游戏依赖于劳动密集型的人工检查来捕捉诸如穿模、物理违规和动画故障等视觉缺陷。视觉语言模型（VLM）本可实现自动化测试，但在缺乏属性指导的情况下，它们缺少对正确行为的规范，导致其会漏掉那些偏离预期物理规律但在视觉上看起来合理的缺陷。我们的关键洞察是：跨越不同游戏和引擎的视觉上各异的缺陷，可能违反的是相同的物理属性，而这些属性可以被编码为视觉预言机。我们提出了GlitchGuard，这是一种属性测试技术，它通过正确游戏玩法的视觉属性来增强VLM的提示——违反这些属性即意味着存在缺陷。该方法包含一个属性目录，涵盖32个通用的物理属性以及跨越10款开放世界游戏的120个游戏特定属性。在来自10款游戏、覆盖七个不同规模和架构VLM的270个视频片段（135个有缺陷、135个正常）上，游戏特定配置提升了召回率……

    arXiv:2612.42033v1 Announce Type: new  Abstract: Testing video games relies on labor-intensive manual inspection to catch visual bugs such as clipping, physics violations, and animation glitches. Vision-Language Models (VLMs) could automate it, yet without property guidance they lack a specification of correct behavior, causing them to miss bugs that deviate from expected physics but remain visually plausible. Our key insight is that visually distinct bugs across games and engines can violate the same physical property, which can then be encoded as a visual oracle. We propose GlitchGuard, a property-testing technique that augments VLM prompts with visual properties of correct gameplay whose violations signal bugs, with a catalog of 32 generic physics-grounded properties and 120 game-specific properties spanning 10 open-world titles. On 270 clips (135 buggy, 135 clean) from 10 games and seven VLMs of different sizes and architectures, the game-specific configuration improves recall on e
    
[^39]: SWE-sweep-GUI：面向编程智能体的长时程 GUI 软件测试

    SWE-sweep-GUI: Long-Horizon GUI Software Testing for Coding Agents

    [https://arxiv.org/abs/2612.23840](https://arxiv.org/abs/2612.23840)

    该论文提出了 SWE-sweep-GUI 基准，在仅提供软件与用户手册、无源代码、限时 6 小时的条件下，利用 110 个真实 Linux 桌面应用和 2,312 个历史缺陷评估编程智能体的长时程自主软件测试能力，并发现即使最先进的系统也只能找到 13.06% 的参考缺陷。

    

    编程智能体在软件工程领域展现出越来越强的能力。然而，从修复缺陷转向软件测试需要一种根本不同的任务设定：传统的测试基准会明确指定测试目标与通过/失败标准，而真实的软件测试要求智能体自主决定测试什么、如何测试以及测试结果是否正确。我们提出了 SWE-sweep-GUI，一个用于评估编程智能体在真实 Linux 桌面应用上进行长时程自主测试能力的基准。该基准包含 110 个应用程序和 2,312 个历史缺陷。智能体只能获得软件本身及其用户手册，无法访问源代码，并且必须在 6 小时内完成测试。我们评估了 11 个前沿模型的 21 种配置；表现最好的系统仅发现了 13.06% 的参考缺陷，大多数系统的发现率低于 5%。诊断研究表明，即使公开揭示功能……（原文摘要在此处截断）

    arXiv:2612.23840v1 Announce Type: cross  Abstract: Coding agents have shown increasingly strong capabilities in software engineering. However, moving from fixing bugs to testing software requires a fundamentally different task setting. Traditional testing benchmarks specify the testing goals and pass/fail criteria, whereas real software testing requires the agent to decide for itself what to test, how to test it, and whether the results are correct. We propose SWE-sweep-GUI, a benchmark for evaluating the long-horizon autonomous testing ability of coding agents on real Linux desktop applications. The benchmark comprises 110 applications and 2,312 historical bugs. The agent receives only the software and its user manual, has no access to source code, and must complete testing within 6 hours. We evaluate 21 configurations of 11 frontier models; the best system discovers only 13.06% of the reference bugs, and most find fewer than 5%. Diagnostic studies show that even revealing the functio
    
[^40]: 源代码是否存在，能否运行？机器人学领域的代码可用性与可复现性研究

    Is the Source Code There, and Does It Run? Availability and Reproducibility in Robotics

    [https://arxiv.org/abs/2612.13548](https://arxiv.org/abs/2612.13548)

    该研究首次在全领域尺度上量化了机器人学的代码可用性问题，筛查了2015-2026年ICRA、IROS两大会议及三本IEEE期刊共44,478篇论文，发现仅7.8%的论文声明代码可用（会议比例从约1%升至约20%，期刊明显滞后），并为其中92%的论文成功定位了代码仓库链接。

    

    机器人学论文越来越多地声称其源代码是可用的，但究竟有多少论文真正提供了代码链接、这些代码需要什么条件才能运行、以及它们如今是否仍能运行，这些问题尚未在整个领域的尺度上得到测量。我们筛查了 IEEE Xplore 数据库中 2015 年至 2026 年间发表在两大旗舰机器人会议 ICRA 和 IROS，以及三本 IEEE 期刊 RA-L、T-RO 和《机器人与自动化杂志》上的全部 44,478 篇论文。通过一个关键词流水线并对每个边界案例进行人工审核，我们发现了 3,471 篇论文（7.8%）在摘要中声明代码已经或将可用。这一比例从 2015 年的约 1% 增长到 2025 年 ICRA 和 IROS 论文的约 20%，而期刊的占比仍远低于会议。通过在摘要、项目网站、论文 PDF 及其 arXiv 版本中查找每个代码仓库，并在 GitHub 上进行搜索，我们为声称代码现已可用的 2,993 篇论文中的 92% 找到了链接，其中 84% 的链接来自作者本人。

    arXiv:2612.13548v1 Announce Type: cross  Abstract: Robotics papers increasingly say that their source code is available, but how many actually point to it, what that code needs in order to run, and whether it still runs, have not been measured at the scale of a whole field. We screened the IEEE Xplore records of all 44,478 papers published in the two flagship robotics conferences, ICRA and IROS, and three IEEE journals, RA-L, T-RO and the Robotics & Automation Magazine, from 2015 to 2026. A keyword pipeline with hand review of every borderline case found 3,471 papers (7.8%) whose abstract says code is, or will be, available. The share grew from about 1% in 2015 to about 20% of ICRA and IROS papers in 2025, while the journals stayed far lower. Looking for each repository in the abstract, on the project website, in the paper's PDF or its arXiv version, and by searching GitHub, we found a link for 92% of the 2,993 papers that say their code is available now, 84% from the authors themselve
    
[^41]: EvoFoundry：将经验转化为企业智能体能力

    EvoFoundry: Turning Experience into Enterprise Agent Capability

    [https://arxiv.org/abs/2612.06629](https://arxiv.org/abs/2612.06629)

    提出两阶段框架 EvoFoundry，通过经验引导重试（无需参数更新即可将 GPT 模型成功率提升至 86%-92%）与经验巩固 LoRA 微调（使 Qwen 模型首次成功率提升 2-4 个百分点），让企业智能体能够从失败与验证过的成功经验中持续学习并增强能力。

    

    企业智能体需要从运营中学习：失败应当改进后续尝试，积累的经过验证的经验应当强化底层模型。我们提出了 EvoFoundry，这是一个连接这两种学习形式的两阶段框架。经验引导执行在不改变模型参数的情况下，将失败的轨迹及其反馈转化为新一次尝试的经验教训。经验巩固则积累精选的经过验证的成功轨迹与纠正性轨迹，用于批量低秩适应（LoRA）微调，旨在使更好的行为在首次尝试时即可获得。我们在 Terminal-Bench 2.0 上评估了这两种机制。在不进行参数更新的情况下，失败引导重试将历史 GPT-5.6-sol 的成功率从 76% 提升至 86%，将 GPT-6.1-sol 从 80% 提升至 92%。在三个选定的 Qwen 检查点上，LoRA 将首次尝试成功率提升了 2-4 个百分点；将 LoRA 与重试相结合可获得各模型内最高的成功率，达到 68%。

    arXiv:2612.06629v1 Announce Type: new  Abstract: Enterprise agents need to learn from operation: failures should improve subsequent attempts, and accumulated verified experience should strengthen the underlying model. We present EvoFoundry, a two-stage framework connecting these forms of learning. Experience-guided execution converts a failed trajectory and its feedback into a lesson for a new attempt with unchanged model parameters. Experience consolidation accumulates selected verified successful and corrective trajectories for batch low-rank adaptation (LoRA), aiming to make better behavior available on the initial attempt. We evaluate both mechanisms on a Terminal-Bench 2.0. Without parameter updates, failure-guided retry raises historical GPT-5.6-sol success from 76% to 86% and GPT-6.1-sol from 80% to 92%. Across three selected Qwen checkpoints, LoRA improves initial success by 2-4 percentage points; combining LoRA with retry yields the highest within-model success rates, at 68%, 
    
[^42]: CAPE - 用于漏洞评分与管理的上下文感知优先级引擎

    CAPE - Context-Aware Prioritization Engine for Vulnerability Scoring and Management

    [https://arxiv.org/abs/2610.13071](https://arxiv.org/abs/2610.13071)

    本文提出上下文感知优先级引擎CAPE，通过结合部署特定证据来增强漏洞优先级排序，解决了CVSS、EPSS和KEV等现有方法因目标与方法不同而导致的不一致、缺乏上下文感知的决策问题。

    

    漏洞修补对于保护企业软件生态系统免受网络攻击至关重要。然而，修补工作需要为潜在的系统停机时间以及被修补软件对运行中系统的不可预见影响做好充分准备。因此，有效的风险缓解需要明确考虑受影响软件运行环境的优先级排序策略。虽然基于通用漏洞评分系统（CVSS）、漏洞利用预测评分系统（EPSS）和美国网络安全与基础设施安全局（CISA）已知被利用漏洞（KEV）目录的漏洞优先级排序可以提供帮助，但它们不同的目标和方法往往导致不一致的、缺乏上下文感知的决策，从而造成修复资源的不当分配。在这项工作中，我们提出了上下文感知优先级引擎（CAPE），这是一个漏洞分析框架，它利用部署特定的证据来丰富每个漏洞扫描器报告中报告的漏洞（CVE）……

    arXiv:2610.13071v1 Announce Type: cross  Abstract: Vulnerability patching is critical for safeguarding an enterprise's software ecosystem from cyber attacks. However, patching requires adequate preparation for potential system downtime and for unforeseen effects of the patched software on a live system. Thus, effective risk mitigation requires prioritization strategies that explicitly account for the operational context of the affected software. While vulnerability prioritization based on Common Vulnerability Scoring System (CVSS), Exploit Prediction Scoring System (EPSS) and CISA Known Exploited Vulnerabilities (KEV) catalog, can help, their differing goals and methodologies often lead to inconsistent, context-unaware decisions resulting in mis-allocated remediation efforts. In this work, we present the Context-Aware Prioritization Engine (CAPE), a vulnerability analysis framework that enriches each vulnerability scanner report of vulnerabilities (CVEs) with deployment-specific eviden
    
[^43]: 满足不等于解释：时序逻辑引导强化学习中的空洞性与训练影响审计

    Satisfaction Is Not Explanation: Auditing Vacuity and Training Influence in Temporal-Logic-Guided Reinforcement Learning

    [https://arxiv.org/abs/2609.27743](https://arxiv.org/abs/2609.27743)

    本文提出一个针对时序逻辑引导强化学习的审计层，用于检验规范条款在训练中是否真正发挥作用（而非被规避、被环境强制满足或冗余），并证明通过削弱条款重新训练来验证因果影响这一常用方法在标准奖励下往往并不有效。

    

    满足其时序逻辑规范的强化学习策略只是通过了一项测试，而非构成一个保证论证。对审阅者重要的规范条款可能从未对训练产生过作用：它可能被策略完全规避，可能无论策略学到什么都被环境强制满足，或者相对于普通任务奖励而言是冗余的。满足概率和任务回报无法区分这些情况。本文引入了一个能够进行此类审计的审计层，它可以衡量规范条款是否在训练中被实际行使、这种作用是被迫的还是策略自主选择的结果，以及检验因果关系的显而易见的方法——削弱条款并重新训练——本身是否有效。答案往往是否定的：我们证明了在标准的基于验收派生奖励下，可比的更弱/更强训练目标可能共享完美的最优解，并在大规模已发表规范语料库上展示了相关的消融风险，进而展示了一个设计得当的干预……

    arXiv:2609.27743v1 Announce Type: new  Abstract: A reinforcement learning policy that satisfies its temporal-logic specification has passed a test, not an assurance argument. The clause that matters to a reviewer may never have mattered to training: it may have been avoided entirely, forced by the environment regardless of what the policy learned, or redundant next to the ordinary task reward. Satisfaction probability and task return cannot tell any of this apart.   This paper introduces an audit layer that can. It measures whether a specification clause was actually exercised, whether that role was forced or chosen, and whether the obvious way to test causation, weakening the clause and retraining, is even valid. Often it is not: we prove that comparable weaker/stronger training objectives can share perfect optima under standard acceptance-derived rewards, show related ablation hazards across a large corpus of published specifications, and then show that a properly designed interventi
    
[^44]: 一种能力还是多种能力？检验前沿AI评估的经济效度

    One Capability or Many? Testing the Economic Validity of Frontier AI Evaluation

    [https://arxiv.org/abs/2608.29420](https://arxiv.org/abs/2608.29420)

    本研究通过潜变量模型对421个模型配置和12个基准的分析发现，经济基准测量的并非独立的独特能力，而是与其他基准共享的同一通用能力维度（单一因子解释74.5%的共同方差），从而质疑了前沿AI经济评估的构念效度。

    

    前沿模型排行榜如今基于经济基准对系统进行排名，这些基准测试模型执行专业任务的能力，涵盖从软件工程到银行工作流程等领域，而这些排名影响着组织的采购决策、监管机构的审查方向，以及对工作方式将如何变化的预期。这类基准究竟衡量的是一种有别于一般应试能力的独特能力，还是仅仅是重新表达了随着模型改进所有基准都会随之提升的同一维度，这是一个尚未被研究的构念效度问题。我们在一个固定哈希值的排行榜快照上对这一问题进行了检验，该快照包含421个模型配置和十二个基准测试（其中四个为经济类基准），将基准视为题目、模型视为被试，在一个潜变量模型中检验四个假设，且这些假设及其判定阈值均在分析前预先设定。结果表明，单一因子解释了74.5%的共同方差，并与模型发布日期高度相关（R² = 0.505），因此能力的主导轴在很大程度上是一个时间趋势。

    arXiv:2608.29420v1 Announce Type: new  Abstract: Frontier-model leaderboards now rank systems based on economic benchmarks, tests of how well models carry out professional tasks from software engineering to banking workflows, and those rankings inform what organisations buy, what regulators scrutinise, and expectations of how work will change. Whether such benchmarks measure a capability distinct from general test-taking, or re-express the one axis along which every benchmark rises as models improve, is a question of construct validity that has not yet been studied. We test it on a hash-pinned leaderboard snapshot of 421 model configurations across twelve benchmarks, four of them economic, treating benchmarks as items and models as respondents in a latent-variable model with four hypotheses and their thresholds fixed before analysis. A single factor explains 74.5% of common variance and tracks model release date (R^2 = 0.505), so the leading axis of capability is substantially a time t
    
[^45]: AutoMOOSE：代理式相场模拟软件的用例与逻辑视图

    AutoMOOSE: Use Case and Logical Views of Agentic Phase-Field Simulation Software

    [https://arxiv.org/abs/2608.20571](https://arxiv.org/abs/2608.20571)

    AutoMOOSE通过六代理流水线和物理证伪/自动修复分离机制，将自然语言请求转化为可检查且可重用的MOOSE相场模拟，适用于多物理场材料设计。

    

    arXiv:2608.20571v1 公告类型：交叉 摘要：AutoMOOSE是一个代理式软件框架，能将自然语言请求转换为已执行、筛选并解释的MOOSE相场模拟。在此，我们将AutoMOOSE部署为代理式软件，以补充我们先前专注于代理工具开发的工作。我们通过1+5架构视图模型中的用例视图和逻辑视图来描述我们的软件框架和架构，涵盖其用户角色、组件结构、六代理流水线、物理插件层、模型上下文协议接口以及筛选/证伪/恢复循环。我们的架构将物理证伪与自动修复分离，因此修正后的模拟保持可检查性，并且必须在接受前重新准入。我们专注于AutoMOOSE框架的软件设计、可扩展性、互操作性和重用性，以广泛应用于多物理场材料设计问题。

    arXiv:2608.20571v1 Announce Type: cross  Abstract: AutoMOOSE is an agentic software framework that converts a natural-language request into an executed, screened, and interpreted MOOSE phase-field simulation. Here, we deploy AutoMOOSE as a agentic software, complementing our prior work which focused on development of the agentic tool. We describe our software framework and architecture through Use Case and logical views of the 1+5 architectural-views model, covering its user roles, component structure, six-agent pipeline, physics plugin layer, Model Context Protocol interface, and screening/falsification/recovery loop. Our architecture separates physical falsification from automatic repair, so corrected simulations remain inspectable and must be re-admitted before acceptance. We focus on software design, extensibility, interoperability, and reuse of the AutoMoose framework for broad utilization in multiphysics materials design problems.
    
[^46]: AgentS4D：针对基于LLM的工作区智能体执行全生命周期的运行时风险基准测试

    AgentS4D: Benchmarking Runtime Risks Across the Execution Lifecycle of LLM-Based Workspace Agents

    [https://arxiv.org/abs/2607.27294](https://arxiv.org/abs/2607.27294)

    AgentS4D提出了一个沙盒基准，通过四维运行时安全框架（六个风险入口来源、六种诱导策略、九种目标危害和七个生命周期检查点）对基于LLM的工作区智能体进行全生命周期运行时安全评估，包含328个注入风险的案例。

    

    基于大语言模型（LLM）的工作区智能体在异构资源、外部工具和持久状态之间执行有状态的多步骤工作流。因此，其安全性必须从整个执行过程中的动作、副作用和状态变化来评估。尽管近期的基准测试在可执行安全测试和轨迹感知验证方面取得了进展，但它们很少提供关于风险从何处进入、如何诱发不安全行为、针对哪些危害以及执行过程中支持证据出现在何处的统一描述。我们提出了AgentS4D，这是一个用于全生命周期运行时安全评估的沙盒基准。其四维运行时安全框架使用六个风险入口来源、六种诱导策略和九种目标危害来指导案例构建，同时通过七个生命周期检查点来组织运行后的证据。AgentS4D包含328个注入风险的案例。我们评估了四个测试框架（Hermes……）的20种组合。

    arXiv:2607.27294v2 Announce Type: replace  Abstract: Large language model (LLM)-based workspace agents execute stateful, multi-step workflows across heterogeneous resources, external tools, and persistent state. Their safety must therefore be assessed from actions, side effects, and state changes throughout execution. Although recent benchmarks have advanced executable safety testing and trajectory-aware verification, they rarely provide a unified account of where risks enter, how they elicit unsafe behavior, which harms they target, and where supporting evidence appears during execution. We introduce AgentS4D, a sandboxed benchmark for lifecycle-wide runtime safety evaluation. Its four-dimensional runtime-safety framework uses six risk-entry sources, six induction strategies, and nine target harms to guide case construction, while seven lifecycle checkpoints organize post-run evidence. AgentS4D contains 328 risk-injected cases. We evaluate all 20 combinations of four harnesses (Hermes
    
[^47]: 理解基于模板引擎的应用程序中的缺陷：症状、根本原因与修复模式

    Understanding Bugs in Template Engine-Based Applications: Symptoms, Root Causes, and Fix Patterns

    [https://arxiv.org/abs/2604.27692](https://arxiv.org/abs/2604.27692)

    该论文首次对基于模板引擎的应用程序缺陷进行全面实证研究，通过分析五种编程语言中15个模板引擎的1,004个真实缺陷，系统性地识别了此类缺陷的症状、根本原因及修复模式。

    

    模板引擎是现代软件生态系统中不可或缺的组成部分，能够在Web开发、基础设施即代码和数据工程等领域实现结构化文档和脚本的生成。然而，基于模板引擎的应用程序（即TE应用）所具有的独特架构特征——包括多语言组合、不透明的数据流、延迟验证以及复杂的集成——给诊断和解决TE应用中的缺陷带来了重大挑战。尽管以往的研究主要集中在模板引擎的安全性上，但TE应用中的缺陷仍未得到充分研究。为填补这一空白，我们首次对TE应用缺陷开展了全面研究。通过分析五种编程语言中15个模板引擎的1,004个应用程序缺陷，我们识别了TE应用缺陷的症状、根本原因以及常见的修复模式。我们的研究结果揭示了Abn（注：原文摘要在此处截断）

    arXiv:2604.27692v2 Announce Type: replace  Abstract: Template engines are indispensable components in modern software ecosystems, enabling the generation of structured documents and scripts across domains such as web development, Infrastructure as Code, and data engineering. However, the unique architectural characteristics of template engine-based applications (i.e., TE applications), including multi-language composition, opaque data flow, deferred validation, and complex integration, pose significant challenges for diagnosing and resolving bugs in TE applications. While prior research has primarily focused on template engine security, bugs in TE applications remain under-investigated. To bridge this gap, we present the first comprehensive study of TE application bugs. By analyzing 1,004 application bugs across 15 template engines in five programming languages, we identify the symptoms and root causes of TE application bugs and common patterns to fix them. Our findings reveal that Abn
    
[^48]: 软件重设计中的双向代码复用：一项针对静态分析工具的行动研究

    Bidirectional Code Reuse in Software Redesign: An Action Research Study of Static Analyzers

    [https://arxiv.org/abs/2604.07919](https://arxiv.org/abs/2604.07919)

    该论文以行动研究方法剖析 Soot/SootUp 跨仓库重设计中的双向代码复用问题，揭示了非线性迁移、测试移植被忽视与残留缺陷传播等关键现象，并提出基于克隆检测的代码映射方法与语义对齐分数（SAS）来追踪原始代码与重设计代码及测试的对应关系。

    

    软件重设计在保留功能的同时改进质量属性，但手动复用代码和测试成本高昂且容易出错，尤其是在跨仓库重设计的场景下。我们聚焦于经常产生跨仓库重设计需求的静态分析工具领域，采用结合实证调查与经过验证的开源贡献的行动研究方法，对正在进行的 Soot/SootUp 重设计开展了双向研究。我们的研究揭示了以下现象：(1) 需要双向复用的非线性迁移，(2) 通过 TODO 延迟执行的复用，(3) 被忽视的测试移植，(4) 迁移过程中残留缺陷的传播。我们识别出追踪对应的代码和测试是核心挑战，并通过改造克隆检测技术来推导原始项目与重设计项目之间的代码映射以应对这一挑战。在研究中归纳出的语义复用模式指导下，我们提出了语义对齐分数（SAS），它结合了……（原文摘要在此处截断）

    arXiv:2604.07919v3 Announce Type: replace  Abstract: Software redesign preserves functionality while improving quality attributes, but manual reuse of code and tests is costly and error-prone, especially in cross-repository redesigns. Focusing on static analyzers where cross-repository redesign needs often arise, we conduct a bidirectional study of the ongoing Soot/SootUp redesign using an action research methodology that combines empirical investigation with validated open-source contributions. Our study reveals: (1) non-linear migration that necessitates bidirectional reuse, (2) deferred reuse via TODOs, (3) neglected test porting, and (4) residual bug propagation during migrations. We identify tracking corresponding code and tests as the key challenge and address it by retrofitting clone detection to derive code mappings between original and redesigned projects. Guided by semantic reuse patterns derived from our study, we propose the Semantic Alignment Score (SAS), which incorporate
    
[^49]: 关于智能体评测中的随机性

    On Randomness in Agentic Evals

    [https://arxiv.org/abs/2602.07150](https://arxiv.org/abs/2602.07150)

    该论文通过对 SWE-Bench-Verified 上 60,000 条智能体轨迹的大规模实验，揭示单次运行的 pass@1 评估存在高达 2.2–6.0 个百分点的随机方差，因此文献中常报告的 2–3 个百分点的提升可能只是评估噪声而非真实的算法进步。

    

    arXiv:2602.07150v4 公告类型： replace-cross 摘要：智能体系统在与环境交互以解决任务的基准上进行评估。大多数论文报告的 pass@1 分数是基于每个任务单次运行计算的，并假设这能提供可靠的性能估计。我们通过在 SWE-Bench-Verified 上收集 60,000 条智能体轨迹来检验这一假设，涵盖三个模型和两种脚手架。我们发现存在显著的方差：单次运行的 pass@1 估计根据所选择的运行不同会有 2.2 到 6.0 个百分点的变化，即使在温度为 0 的情况下，标准差也超过 1.5 个百分点。这种方差具有关键影响：报告中 2 到 3 个百分点的改进可能反映的是评估噪声而非真正的算法进步。通过 token 级别的分析，我们表明轨迹很早就出现分歧，通常在生成前几个百分点的 token 之内，并且这些微小的差异会级联演变成不同的解题策略。为了实现可靠的评估……（原文摘要在此处截断）

    arXiv:2602.07150v4 Announce Type: replace-cross  Abstract: Agentic systems are evaluated on benchmarks where agents interact with environments to solve tasks. Most papers report a pass@1 score computed from a single run per task, assuming this gives a reliable performance estimate. We test this assumption by collecting 60,000 agentic trajectories on SWE-Bench-Verified, spanning three models and two scaffolds. We find substantial variance: single-run pass@1 estimates vary by 2.2 to 6.0 percentage points depending on which run is selected, with standard deviations exceeding 1.5 percentage points even at temperature 0. This variance has critical implications: reported improvements of 2--3 percentage points may reflect evaluation noise rather than genuine algorithmic progress. Through token-level analysis, we show that trajectories diverge early, often within the first few percent of tokens, and that these small differences cascade into different solution strategies. To enable reliable eva
    
[^50]: 超越代码运行：评分量规驱动的智能化工件评估

    Beyond Running Code: Rubric-Driven Agentic Artifact Evaluation

    [https://arxiv.org/abs/2602.02235](https://arxiv.org/abs/2602.02235)

    该论文提出了基于ACM政策的结构化评分量规ArtifactGuide和依据其收集证据并判定徽章结果的智能体ArtifactCopilot，首次为软件工程论文的工件评估提供了可执行的自动化验证标准。

    

    工件评估已成为将软件工程论文与其支撑工件相关联的标准机制，但不断增长的提交数量使得纯人工的工件评估越来越难以维持。尽管近期基于大语言模型（LLM）的智能体进展使工件评估自动化日益可行，但当前描述性的徽章政策仅定义了徽章的语义，却未提供可执行的验证标准，导致无论是人类评审员还是智能体都缺乏详细的判断依据。为填补这一空白，我们构建了ArtifactGuide——一个基于ACM政策、专家校准和工件实证验证的结构化评分量规；并设计了ArtifactCopilot——一个在ArtifactGuide指导下按固定顺序收集评审证据、并基于累积证据得出最终徽章决策的智能体。我们使用人工裁定的结果，在来自近期软件工程会议的60个真实工件上对该框架进行了评估。

    arXiv:2602.02235v4 Announce Type: replace  Abstract: Artifact Evaluation (AE) has become a standard mechanism for linking software engineering papers to their supporting artifacts, but growing submission volume makes purely manual AE increasingly difficult to sustain. Although recent advances in LLM-based agents make AE automation increasingly plausible, current descriptive badge policies define badge semantics but provide no executable verification criteria, leaving both human reviewers and agents without a detailed basis for judgment. To address this gap, we construct ArtifactGuide, a structured scoring rubric grounded in ACM policy, expert-informed calibration, and artifact-based validation, and we design ArtifactCopilot, an agent collecting review evidence following a fixed sequence under ArtifactGuide and deriving the final badge decision from accumulated evidence.   We evaluate our framework on 60 real artifacts from recent software engineering conferences using human-adjudicated
    
[^51]: 基于树结构指令调优在大语言模型代码翻译中架起句法与语义的桥梁

    Bridging Syntax and Semantics in LLM-Based Code Translation via Tree-Structured Instruction Tuning

    [https://arxiv.org/abs/2510.09400](https://arxiv.org/abs/2510.09400)

    提出TITAN方法，通过树结构指令调优构建语言无关的源程序树表示并学习细粒度结构对应关系，以解决大语言模型代码翻译中的“句法混淆”问题。

    

    大语言模型（LLMs）在代码翻译中已展现出强大的性能，但仍然容易受到源语言干扰的影响。在生成目标代码的过程中，模型可能会保留源语言的语法或词汇，甚至继续生成源语言代码，我们将这种现象称为句法混淆。缓解这一问题需要在保留可迁移的程序结构的同时减少语言特定的干扰，并学习结构表示与其目标语言实现之间的精确对应关系。为应对这些挑战，我们提出了TITAN，一种面向大语言模型代码翻译的树结构指令调优方法。TITAN由三个模块组成：句法信息表示模块构建源程序的语言无关的树结构表示；细粒度并行数据集增强模块从函数级（摘要在此处截断）……

    arXiv:2510.09400v2 Announce Type: replace  Abstract: Large Language Models (LLMs) have shown strong performance in code translation but remain susceptible to source-language interference. During target-code generation, models may retain source-language syntax or lexicon, or even continue generating source-language code, a phenomenon we call syntactic confusion. Mitigating this problem requires preserving transferable program structures while reducing language-specific interference, and learning precise correspondences between structural representations and their target-language realizations. To address these challenges, we propose TITAN, a Tree-structured Instruction Tuning Approach for LLM-based code traNslation. TITAN consists of three modules. The syntactic information representation module constructs language-agnostic tree-structured representations of source programs. The fine-grained parallel dataset augmentation module builds high-confidence fine-grained correspondences from fun
    

