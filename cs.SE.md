# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [User-Guided Evolution: Making Users Co-Authors of Software Evolution](https://arxiv.org/abs/2611.37765) | 该论文提出“用户引导演化”的愿景并设计了"Self"参考架构，使软件能在宿主定义的演化边界内根据用户意图自动修改自身源代码，让用户成为软件演化的共同作者，并通过Mailspring邮件客户端的案例研究验证了这一方法的安全性、可行性与高效性。 |
| [^2] | [Human Reviewers' Attitudes Toward LLM-generated Security Patches: A Controlled Experiment](https://arxiv.org/abs/2611.37680) | 本文通过一项涉及111名硕士生和14名业界专业人士的对照实验，揭示了影响人类接受和信任LLM生成的安全补丁的关键因素与动机。 |
| [^3] | [Quantifying the Risk of Software Attacks Using Formal Verification](https://arxiv.org/abs/2611.37588) | 该论文提出了一种基于攻击树的定量安全分析方法，将高层软件架构分析与模块化的低层源代码分析相结合，通过形式化验证全面量化软件系统面临的攻击风险。 |
| [^4] | [Trading Joules for Options: Exploring The Energy Price of Building Linux Kernel Configurations](https://arxiv.org/abs/2611.37523) | 该论文提出了一个在 Grid'5000 裸机测试平台上利用 RAPL、BMC 和机架 PDU 三种互补指标测量 Linux 内核构建能耗的实证框架，并通过数千次构建实验揭示能耗测量结果因机器而异、必须按机器校准，从而给出实用的能耗测量指南。 |
| [^5] | [Merged, but Did It Fix the Issue? Using LLMs to Link GitHub Issues to Their Fixes](https://arxiv.org/abs/2611.37465) | 该论文构建了包含 1,051 个 GitHub issue 的大规模标注数据集，系统比较了传统方法与多种 LLM 在识别真正修复 issue 的 PR 上的能力，发现最强的 LLM（如 Claude Sonnet 5）不仅总体准确率达 92-93%，而且在识别“合并但未修复”这一困难情形上显著优于本地开源模型。 |
| [^6] | [AMoRE: An agentic framework for end-to-end metamorphic testing of web applications](https://arxiv.org/abs/2611.37418) | AMoRE提出了一个智能体框架，可自动为Web应用程序生成并应用蜕变关系，实现端到端的蜕变测试，从而缓解预言机问题，并提升测试对通用Web界面及AI生成代码场景的可扩展性。 |
| [^7] | [AutoSpec: Towards Verifiable Software Development via Automated Theorem Proving](https://arxiv.org/abs/2611.37395) | AutoSpec是一个Rust到Lean的工具链和基准测试，使编程智能体能够通过自动定理证明来验证程序实现的数学规范，并首次系统分析了证明结构与智能体行为中的关键挑战。 |
| [^8] | [From Domain Knowledge to Composable Reactive Code: LLM-Assisted Development with Scenario-Based Programming](https://arxiv.org/abs/2611.37342) | 本文提出将基于场景编程（SBP）同时作为向LLM传达领域知识的结构化媒介和生成代码的目标范式，实验表明LLM生成的SBP策略能够与现有实现可靠组合运行，无需运行时错误或死锁。 |
| [^9] | [Replay-Based Merge for Delta-Based Consistency Management in Multi-Model Development](https://arxiv.org/abs/2611.37238) | 该论文提出了一种基于重放的三方合并方法，通过区分原始变更与变更传播规则生成的连带变更，并按依赖图重放原始变更，从而避免对可自动重新生成的元素误报冲突，并按来源对冲突进行分类处理。 |
| [^10] | ["Not Used Elsewhere" Is Not "Unused" in a Lean Formalization of the Riemann Hypothesis: Reverse Lookup Against the Compiled Index, Based on Eduinformatics](https://arxiv.org/abs/2611.37167) | 论文通过对黎曼假设Lean形式化的全部声明构建编译索引进行反向查找，发现“未在其他文件中使用”的454,574个声明中有96.5%实际在自身文件内被使用，证明“未在别处使用”严重高估了“未使用”，据此删除声明会破坏构建且这些假零并非文件整合的产物。 |
| [^11] | [Understanding and Mitigating Representation Drift of Code Models under Software Distribution Shifts](https://arxiv.org/abs/2611.37111) | 该论文通过覆盖七项任务、五个代码模型和五种分布偏移类型的系统性实证研究，揭示了代码模型性能下降与OOD可检测性脱钩的现象，从逐层表示几何角度诊断了表示漂移，并提出由表示诊断引导的适配策略来缓解分布偏移带来的性能退化。 |
| [^12] | [LineageForge: Large Language Model for Constructing Verifiable Smart Contract Vulnerability Datasets at Scale](https://arxiv.org/abs/2611.37105) | 提出了LineageForge框架，利用大语言模型大规模构建具有可追溯来源和实证验证标签的智能合约漏洞数据集，解决了现有数据集来源不可追溯、标签缺乏验证以及样本数量有限的三大挑战。 |
| [^13] | [ChainVul: A Root-Cause-Chain-Based Vulnerability Benchmark for Precise LLM and Agent Assessment](https://arxiv.org/abs/2611.37035) | ChainVul提出了一种基于根因链（RCC）的新型漏洞基准表示方法，通过明确漏洞相关代码上下文边界和细粒度评估指标，实现了对大语言模型和智能体漏洞检测能力的精确评估。 |
| [^14] | [ImReq: An LLM-Powered Tool for Assessing and Improving Software Requirements Quality](https://arxiv.org/abs/2611.36969) | ImReq 是一个基于大语言模型的网页工具，能够依据 ISO/IEC/IEEE 29148:2018 标准的全部九个特性评估自然语言软件需求的质量并给出改进建议，在行业从业者研究中展现出良好的可用性和显著的改进效果。 |
| [^15] | [Which Link Should I Look At First?: Automated Link Ranking in Code Reviews](https://arxiv.org/abs/2611.36967) | 该论文通过对48万余个GitHub PR的实证研究揭示超链接普遍存在且分布偏斜的问题，提出了一种基于学习排序（LTR）的自动化链接排序方法，按上下文相关性对PR描述中的链接排序，以减轻代码评审者的认知负担，且其LTR模型在人工标注数据集上取得了最佳排序性能。 |
| [^16] | [From Code Changes to Slowdowns: An Empirical Study of Performance Regressions in Open-Source Database Kernels](https://arxiv.org/abs/2611.36905) | 本研究首次对九个开源数据库内核中由代码变更引发的性能回归进行了大规模跨系统实证分析，从超过210万次提交中识别出668个公开确认的回归家族，并系统揭示了其分布位置、成因机制及向代码的可追溯性。 |
| [^17] | [Description-Guided Intermediate Representations: Synthesizing Schemas for Smart Home Automation](https://arxiv.org/abs/2611.36829) | 提出描述引导的中间表示方法，通过从请求和例程示例生成自然语言描述来引导模式自动设计，避免了平台复杂JSON结构给LLM带来的生成难题。 |
| [^18] | [How do Execution Features Improve Statistical Fault Localization? An Empirical Study](https://arxiv.org/abs/2611.36733) | 该实证研究发现，用随机森林学习到的执行特征重要性对统计故障定位公式进行加权，并不能显著改进缺陷定位效果（top-1准确率仅从0.153提升到0.161），而理论上最优的神谕加权则对所有公式均有提升，说明学习到的特征重要性未能捕获关键定位信息。 |
| [^19] | [Developing and Refining a Multidimensional Taxonomy of Explanation Needs in App Reviews](https://arxiv.org/abs/2611.36661) | 本研究开发并完善了一个多维分类体系，能够同时刻画应用评论中涉及时间维度、意外系统行为与缺陷、软件功能和系统组件四个方面的解释需求。 |
| [^20] | [Marauder: Recovering Unreal Engine type mappings from game files alone](https://arxiv.org/abs/2611.36645) | 该论文提出 Marauder，一种无需运行游戏、仅通过分析游戏静态文件（编译后的反射表、烘焙包和配置文件）即可自动生成虚幻引擎类型映射的工具，其准确率与运行时注入转储方法几乎相当。 |
| [^21] | [Reinforcement Building: Toward Self-Improving Harnesses for Defensive Software Security Agents](https://arxiv.org/abs/2611.36559) | 该论文提出“强化构建（RB）”框架，能够自动为防御性软件安全智能体构建自我改进的多智能体框架，从而免去针对每一代新模型手动重建框架的需要。 |
| [^22] | [Agent Smith in Action: Internet-scale, Automated Security Analysis of MCP Tools](https://arxiv.org/abs/2611.36552) | 本文提出工具链感知的自动化安全分析框架 SCAN-MCP，通过构建工具间依赖关系图来发现 MCP 生态中单个工具看似无害、但组合成工具链后可被利用的安全缺陷。 |
| [^23] | [Why Johnny Can't Vibe: The Competence Paradox of AI-Assisted Software Development](https://arxiv.org/abs/2611.36449) | 该研究揭示了“氛围编程的胜任力悖论”：号称抹平专业差距的AI编程工具，实际上奖励了一种新的、未被记录的工具操作专业能力，AI节省的时间大部分被验证环节吸收，而理解代码的能力取决于作者身份和团队惯例而非资历。 |
| [^24] | [OASIS: Static and Dynamic OpenAPI Specification Inference](https://arxiv.org/abs/2611.36386) | OASIS是一种结合静态源代码分析与LLM智能体动态验证修复的OpenAPI规范生成工具，能够自动生成高质量的API规范，在测试中找到99%的服务路由并实现97%的声明验证准确率。 |
| [^25] | [Compiling Agent Traces into Typed Workflows for Cheaper and Faster Execution of Recurring Tasks](https://arxiv.org/abs/2611.36322) | 该论文提出一种编译方法，将智能体处理重复任务的成功轨迹编译为由EXECUTE（计算与工具调用）、DECIDE（有界选择）和GENERATE（开放式生成）三类节点构成的类型化有向图中间表示，由引擎执行并仅在需要时调用模型，从而摆脱智能体循环和上下文开销，实现重复性任务更低成本、更快速的执行。 |
| [^26] | [When Developers Build Security Tools for Themselves: Requirement Misalignment in Automation Ecosystems](https://arxiv.org/abs/2611.36213) | 该研究通过对GitHub Actions生态系统中196个开发者讨论和998个安全工具的分析，揭示了一个重要现象：即使开发者之间共享专业知识，安全与隐私需求在讨论与实现之间仍存在系统性错位，且需求支持在可靠性、可移植性和性能等非检测领域严重不足。 |
| [^27] | [Waypoint: Collaborative Planning and Authorising with Coding Agents](https://arxiv.org/abs/2611.36197) | Waypoint系统通过将扁平的对话式规划文本替换为结构化、可编辑的规划，使开发者能够在编码智能体执行前更有效地定位缺陷假设、附加局部化反馈并协作审查计划的修改。 |
| [^28] | [Memory Matters, but Retrieval Is Not Enough: An Empirical Study of Memory Systems](https://arxiv.org/abs/2611.35997) | 该研究通过1,440条任务级观测的大规模实证对比发现，为LLM引入外部记忆系统可提升相互依赖任务的表现，但仅增加检索活动并不足以保证性能提升。 |
| [^29] | [Specializing LLM Agents for Natural Language GUI Test Execution](https://arxiv.org/abs/2611.35800) | 提出一个五智能体框架将GUI测试执行分解为专门化智能体，并根据各LLM在不同测试能力上的实测性能进行针对性分配，同时引入验证交互机制检测静默失败、防止损坏的GUI状态传播，以确保能力评估的可靠性。 |
| [^30] | [RoboFACTS: A Declarative Experiment Design Framework for Multi-Robot Trials in Simulation and on Hardware](https://arxiv.org/abs/2611.35798) | RoboFACTS是一个声明式实验设计框架，研究者只需声明实验因子与必录字段，框架即可自动规划缺失试验、检查试验前后的设置与记录，确保多机器人研究中只有真正按声明运行的试验才被计入结果，并同时适用于仿真和硬件环境。 |
| [^31] | [WeaveMX: Zero-Code Orchestration of Structured Multi-Agent Systems for Asset Generation](https://arxiv.org/abs/2611.35783) | WeaveMX提出了一种声明式编排层，通过在纯Markdown文件中以零代码方式定义结构化多智能体系统，实现了复杂数字资产生成中可预测、高可见性的多智能体协调执行。 |
| [^32] | [GUITAR-Bench: Benchmarking GUI Agents for Oracle-Free Traversal Testing with Synthesized Defects](https://arxiv.org/abs/2611.35635) | GUITAR-Bench是一个评估GUI智能体在免预言GUI遍历测试（自主探索应用并通过GUI交互发现和报告缺陷）方面能力的基准，并提出了新颖的缺陷合成流水线来支撑该评估。 |
| [^33] | [Interactive Prompting Assistant: Just-in-Time Requirement Clarification for Agentic Software Development](https://arxiv.org/abs/2611.35585) | 该论文提出了交互式提示助手（IPA），通过轻量级控制器逐词元监测提示词并判断何时调用大模型，在开发者撰写提示词的过程中即时提出需求澄清问题，从而提升基于LLM的智能体软件开发效果。 |
| [^34] | [Can Browser Agents Detect Accessibility Issues? An Interaction-Aware Benchmark for Web Accessibility Testing](https://arxiv.org/abs/2611.35506) | 提出 A11yDetectBench——一个基于 WebArena 和 Accessibility Insights for Web 构建的交互感知基准，用于评估浏览器智能体能否像人工审查一样准确报告网页无障碍问题、避免过度报告并覆盖指定的检查范围。 |
| [^35] | [SWE-sweep: Can Agents Autonomously Find and Fix Bugs?](https://arxiv.org/abs/2611.35250) | 提出 SWE-sweep 基准测试，要求编码智能体在没有任何提示信息的情况下，自主发现并修复代码库中尽可能多的缺陷。 |
| [^36] | [Do Language Models Still Need the Compiler? Direct Editing of Executables and the Decoding Bottleneck](https://arxiv.org/abs/2611.35246) | 该研究让六个语言模型在无源代码的情况下直接编辑AArch64可执行文件的二进制位，发现各模型成功率差异悬殊（5%–98%），反汇编列表能显著提升成功率，而输出长度限制构成的解码瓶颈是关键制约因素。 |
| [^37] | [CephMaestro: A Safety-Gated AI Agent for Natural-Language Ceph Storage Management](https://arxiv.org/abs/2611.35236) | 本文提出CephMaestro，一个安全门控的AI智能体，通过将LLM驱动的意图理解与工作流规划同确定性的执行控制相分离，实现了安全可靠的自然语言Ceph存储集群管理。 |
| [^38] | [Mars Sample Recovery Helicopter Aerial Mode Commander Design Using Executable Models](https://arxiv.org/abs/2611.35189) | 本文提出利用可执行的行为模型设计火星样本回收直升机的空中模式指挥器，实现了飞行系统描述与飞行软件实现的一致性集成、意外行为的早期检测以及基于仿真的行为完整性验证。 |
| [^39] | [Capturing Design Intent Before The Code](https://arxiv.org/abs/2611.35056) | 该论文提出了Sdlicit——一个基于知识的多智能体框架，通过将非结构化客户需求转化为结构化的工程工件并在设计阶段强制实现工件间的可追溯性，弥合了架构意图与代码实现之间的脱节。 |
| [^40] | [From Assistant to Agent: Understanding Failures in LLM-Based Systems for Penetration Testing](https://arxiv.org/abs/2611.35039) | 该论文构建了包含20个已知CVE漏洞利用任务的可控基准，通过人工审计360条完整执行轨迹发现，LLM渗透测试系统报告的132次成功中仅69次经得起基于证据的验证，且最佳配置在三次尝试内也只解决50%的任务，从而揭示了当前系统真实能力边界与表面表现之间的巨大差距。 |
| [^41] | [VULNSEER: Layer-Wise Exploit State Re-expression for Vulnerable-Dependency Exploit Payload Synthesis](https://arxiv.org/abs/2611.35036) | VULNSEER 提出了一种由大语言模型引导的逐层漏洞利用状态重表达框架，通过将漏洞触发条件逐层转化为调用者可控状态来合成漏洞依赖的利用载荷，从而准确判定 Java 客户端项目的真实可利用性。 |
| [^42] | [Agentic Discovery of Soundness Bugs in Safe Rust Bindings](https://arxiv.org/abs/2611.31813) | 本文提出将LLM智能体作为Rust安全封装接口的审计员来发现健全性漏洞，定义了此类接口缺陷的分类体系，并通过真实crate的重复审计实验发现：智能体能自发找到未定义行为和与底层库的偏差，却难以发现不完整的不安全契约。 |
| [^43] | [sudo L7: Can Coding Agents Act Like Staff Engineers?](https://arxiv.org/abs/2611.30517) | 该论文提出了 sudo L7 基准，包含 60 个由资深工程师在真实生产代码库中设计的软件工程任务，用于评估编程智能体能否像资深工程师一样发现隐藏风险、质疑缺陷前提并诚实汇报，而不仅仅是实现功能正确性。 |
| [^44] | [STUN-Bench: Truly Unseen Tools for Evaluating Shared Tool Experience](https://arxiv.org/abs/2611.30034) | 该论文提出STUN-Bench基准，构建了经验池中完全不包含172个保留工具任何信息的数据分割，并揭示了共享经验会挤占工具描述排名、导致真正未见的工具从候选列表中消失的“拥挤”问题。 |
| [^45] | [Automated Safety Analysis for Agentic Workflows](https://arxiv.org/abs/2611.28469) | 该论文提出了Apsis，一个部署前的静态安全分析器，它通过将不同框架的智能体工作流代码提升为统一的语义图中间表示，从而在部署前自动检测工作流设计层面的逻辑缺陷。 |
| [^46] | [GreyZone: Production-quality Agentic Application Threats](https://arxiv.org/abs/2611.09161) | 本文提出了GreyZone基准，用于评估自动化红队服务能否对真实生产环境中的开源智能体应用生成攻击，并造成可验证的安全策略违规。 |
| [^47] | [Req2Rust: A Requirements-Guided Agent Harness for Project-Level C++-to-Rust Migration](https://arxiv.org/abs/2611.07442) | Req2Rust是首个项目级基于大语言模型的C++到Rust迁移框架，通过先从源代码中推导出有证据支撑的迁移需求规范（MRS）来引导智能体完成迁移，在语义保真与符合Rust习惯的项目重构之间取得平衡。 |
| [^48] | [SeVerus: Context-Aware, Gamified Benchmarking for Rust Verification](https://arxiv.org/abs/2611.07194) | 本文提出 SeVerus，一种上下文感知、游戏化的 Verus 基准测试生成技术，它利用已验证项目的原始证明依赖关系，通过逐步移除证明上下文将验证任务组织成从易到难的任务链，从而更真实地评估编码智能体自主发现并证明辅助引理的能力。 |
| [^49] | [CASEL: Consequence-Aware Selective Execution for Reliable Long-Horizon Tool-Using Agents](https://arxiv.org/abs/2610.36570) | CASEL提出了一种与模型无关的运行时分配策略，通过综合失败概率、后果严重性、可逆性、模糊性和证据新鲜度等因素，为智能体的每次工具调用智能选择直接执行、验证、沙箱、澄清、审批或拒绝执行，显著减少了长时程工具使用智能体造成有害副作用的风险。 |
| [^50] | [Deleting Code Without Losing Knowledge: Regenerative Software for Python Libraries](https://arxiv.org/abs/2610.17197) | 本文首次将Fowler的再生软件原语应用于安全关键型Python预测库，通过机器可读的“再生束”记录架构、意图与契约等知识，使代码可被删除重建而不丢失知识。 |
| [^51] | [When Agent Evaluation Becomes Unreliable: An Empirical Study of Oracle Failures and Configuration-Dependent Measurement in an LLM Agent Benchmark](https://arxiv.org/abs/2610.16067) | 本文提出一种面向LLM智能体评估工具的预言机完整性审计方法，发现了一个会在评分前改变环境状态的奖励函数缺陷，使基准测得的成功率从94.3%降至65.5%，并揭示了配置依赖的测量效应对评估结果的显著影响。 |
| [^52] | [Semantic Layer Induction from Raw Telemetry via Hierarchical LLM and RAG Abstraction](https://arxiv.org/abs/2609.19615) | 提出了一种端到端框架，通过层次化LLM推理与两阶段语义抽象流水线，从嘈杂的原始遥测日志中全自动构建业务语义层，免除了人工解析和脆弱映射维护的负担。 |
| [^53] | [Harnessing LLMs for Document-Guided Fuzzing of Python Libraries](https://arxiv.org/abs/2608.11744) | VistaFuzz利用本地开源大语言模型从API文档中提取参数规范，生成满足参数约束和参数间依赖关系的输入，显著提高了Python库模糊测试的有效性，并在7,718个API中发现了43个已确认的问题。 |
| [^54] | [Isabelle/STARK: A Formalization of zk-STARK in Isabelle/HOL](https://arxiv.org/abs/2608.01965) | 该论文在 Isabelle/HOL 中对 STARK 协议进行了机械化形式化验证，通过 FRI 相关一致性推理、Merkle 认证和精确采样计数等技术证明了带查询次数限制的可靠性，并在具体参数下给出虚假接受概率不超过 2^{-137} 的界。 |
| [^55] | [Fault Injection in OpenAPI Specifications for Evaluating Black-Box Testing Effectiveness](https://arxiv.org/abs/2607.12101) | 该研究提出了基于文献的六类OpenAPI规范故障分类体系，通过在不同严重级别注入故障并在两个微服务基准上用三种测试工具进行评估，揭示了规范故障会引起测试工具性能强烈且异构的退化。 |
| [^56] | [PyMETA: Evaluating Student Code Diagnosis on and Beyond the First Execution Error](https://arxiv.org/abs/2606.30610) | 该论文提出了PyMETA数据集，包含48,646份学生Python代码提交及三层级错误分类体系（最细粒度含14个标签），首次系统评估了大语言模型在首次执行错误及超越首次错误（如逻辑错误）层面诊断学生代码的能力。 |
| [^57] | [Revealing Compiler-Platform Interaction Issues in Deep Learning Pipelines through Cross-Layer Constraints](https://arxiv.org/abs/2606.18421) | XCheck通过从文档、编译器源代码和硬件规范中确定性提取跨层约束，合成满足或违反约束的测试模型并插入守卫记录中间编译状态，从而揭示深度学习流水线中隐藏的编译器-平台交互问题。 |
| [^58] | [Tensor-Algebraic Property Skeletons: Guiding Agents to Construct Semantic Oracles for DL Compilers](https://arxiv.org/abs/2606.06747) | 该论文提出Propilot框架，以“张量代数性质骨架”为核心抽象，引导LLM智能体自动构建语义测试预言机，从而检测深度学习编译器优化变换中悄然改变模型计算结果的错误。 |
| [^59] | [A Study of Reinforcement Learning Reward for Code Generation](https://arxiv.org/abs/2605.17174) | 该研究系统比较了五种强化学习奖励函数在自回归与扩散语言模型代码生成任务中的效果，发现静态检查奖励可成为基于执行的奖励的有力替代，能在多数模型上提升性能并将训练时间最多缩短50%。 |
| [^60] | [LLM-based Generation of Diverse and Realistic Domain Model Instances](https://arxiv.org/abs/2604.10350) | 本文提出LIMoGen方法，利用大语言模型从UML类图生成多样且真实的UML对象图实例，并通过USE验证工具的反馈自动修复不合规实例，弥补了现有生成器只关注结构有效性而忽视实例真实性与多样性的不足。 |
| [^61] | [AgentRaft: Automated Detection of Data Over-Exposure in LLM Agents](https://arxiv.org/abs/2603.07557) | 本文提出了首个自动化检测LLM智能体数据过度暴露（DOE）风险的框架AgentRaft，通过合成针对性的风险触发提示词并判断敏感数据是否超出用户披露边界来识别隐私风险。 |
| [^62] | [QMon: Monitoring the Execution of Quantum Circuits with Mid-Circuit Measurement and Reset](https://arxiv.org/abs/2512.13422) | QMon是一种实用的量子电路监控方法，通过结合电路中间测量、重置操作和因果锥重放技术，在保持量子电路原有运行行为的前提下，对电路中选定位置的中间量子态信息进行监测与比较。 |
| [^63] | [Constrained Decoding of Diffusion LLMs with Context-Free Grammars](https://arxiv.org/abs/2508.10111) | 本文提出了首个面向扩散大语言模型、支持上下文无关文法的约束解码方法，通过将约束解码归约为加性填充问题，保证扩散模型能够生成语法正确的输出（如 C++ 代码或 JSON 数据）。 |
| [^64] | [SpecProbe: Probing Intent-Implementation Misalignments with Generated Executable Postconditions](https://arxiv.org/abs/2507.10182) | SpecProbe 提出了一种仓库感知的流水线，能从自然语言文档自动生成可注入、可编译的可执行后置条件（行为探针），并在测试执行中检查它们，从而探测代码实现与文档化意图之间的对齐或偏差。 |
| [^65] | [Generating Realistic Test Scenes for V2X Communication Systems](https://arxiv.org/abs/2506.07419) | 本文提出并实现了V2XGen，一个自动化生成真实V2X协同感知系统测试场景的工具，解决了现有测试方法中人工数据收集与标注耗时且成本高昂的问题。 |

# 详细

[^1]: 用户引导的演化：让用户成为软件演化的共同作者

    User-Guided Evolution: Making Users Co-Authors of Software Evolution

    [https://arxiv.org/abs/2611.37765](https://arxiv.org/abs/2611.37765)

    该论文提出“用户引导演化”的愿景并设计了"Self"参考架构，使软件能在宿主定义的演化边界内根据用户意图自动修改自身源代码，让用户成为软件演化的共同作者，并通过Mailspring邮件客户端的案例研究验证了这一方法的安全性、可行性与高效性。

    

    软件演化面临一个持久的不对称性：用户体验到新的需求，而改变软件的能力却掌握在维护者手中。受西门子工业需求的启发，我们设想了用户引导的演化，即软件根据用户意图重塑自己的源代码，让用户成为其演化的共同作者。为了实现受控的、持久的变化，我们引入了"Self"——一个将适应性保持在宿主定义的演化边界内的参考架构。我们通过一个案例研究证明了这一愿景的可行性：该案例在开源电子邮件客户端Mailspring中实例化了"Self"，并使用了28个真实的用户请求。"Self"安全地拒绝了全部5个对抗性请求和10个不可行请求，并在13个被接受的请求中成功实现了12个，其中10个按请求正常运行，中位耗时7分钟，这表明在保持宿主控制的同时，及时有效的适应是可以实现的。该研究还揭示了一些尚未解决的开放性挑战。

    arXiv:2611.37765v1 Announce Type: new  Abstract: Software evolution faces a persistent asymmetry: Users experience new needs, while the ability to change software rests with its maintainers. Motivated by industrial needs at Siemens, we envision user-guided evolution, where software reshapes its own source code in response to user intent, making users co-authors of its evolution. To enable controlled, lasting change, we introduce "Self", a reference architecture that keeps adaptation within a host-defined evolution boundary. We demonstrate the feasibility of this vision through a case study instantiating "Self" in Mailspring, an open-source e-mail client, using 28 real-world user requests. "Self" safely rejected all 5 adversarial and 10 infeasible requests and implemented 12 of the 13 admitted requests, with 10 working as requested, in a median of 7 minutes, showing that timely, effective adaptation is achievable while preserving host control. The study also surfaced open challenges in 
    
[^2]: 人类评审者对LLM生成的安全补丁的态度：一项对照实验

    Human Reviewers' Attitudes Toward LLM-generated Security Patches: A Controlled Experiment

    [https://arxiv.org/abs/2611.37680](https://arxiv.org/abs/2611.37680)

    本文通过一项涉及111名硕士生和14名业界专业人士的对照实验，揭示了影响人类接受和信任LLM生成的安全补丁的关键因素与动机。

    

    现有的自动化漏洞修复（AVR）研究主要集中于开发能够产生更有效补丁的技术。随着驱动AVR工具的生成式AI（GenAI）模型的兴起，理解人类如何感知AI生成的安全补丁变得日益重要，尤其是这些补丁被认为有多有用和值得信赖。本文呈现了一项对照实验，该实验涉及来自三所大学的111名硕士生，以及来自三家从事软件开发和网络安全公司的14名专业人士。实验揭示了影响人类接受AI生成的安全补丁的因素和动机。参与者分析了四个真实世界的漏洞，针对每个漏洞评估两个看似合理的补丁，选出他们认为最合适的修复方案，并解释其选择理由。这两个补丁分别由两个大语言模型生成，即GPT-4o和Claude 3.7 Sonnet，尽管部分

    arXiv:2611.37680v1 Announce Type: cross  Abstract: Existing research in Automated Vulnerability Repair (AVR) has predominantly focused on developing techniques that produce more effective patches. With the rise of generative AI (GenAI) models powering AVR tools, understanding how humans perceive AI-generated security patches becomes relevant, particularly how useful and trustworthy they are considered. This paper presents a controlled experiment involving 111 Master's students from three universities and 14 professionals from three companies working in software development and cybersecurity. The experiment highlights the factors and motivations that influence human acceptance of AI-generated security patches. Participants analyzed four real-world vulnerabilities, evaluated two plausible patches for each, selected the one they believed to be the most adequate fix, and explained their choice. The two patches were generated by two LLMs, namely GPT-4o and Claude 3.7 Sonnet, though the part
    
[^3]: 使用形式化验证量化软件攻击风险

    Quantifying the Risk of Software Attacks Using Formal Verification

    [https://arxiv.org/abs/2611.37588](https://arxiv.org/abs/2611.37588)

    该论文提出了一种基于攻击树的定量安全分析方法，将高层软件架构分析与模块化的低层源代码分析相结合，通过形式化验证全面量化软件系统面临的攻击风险。

    

    针对软件系统的攻击能否成功，既取决于软件的架构，也取决于其实现。然而，现有的针对软件架构模型和攻击者模型的安全分析并未考虑源代码中未知缺陷所带来的新的、不可预见的弱点；另一方面，源代码层面的分析往往过于细粒度而缺乏实用性，且遗漏了源代码中未体现的关于软件部署的关键信息。基于用于定量安全性分析的QuAC方法，我们提出了一种新颖的基于攻击树的定量安全分析方法，该方法将高层架构分析与模块化的低层源代码分析相结合，以同时捕获这两类弱点。我们将高层与低层的分析结果相结合，为给定的系统和攻击者模型推导出详尽的攻击树。所推导出的攻击树随后可使用标准的攻击树分析方法进行分析。

    arXiv:2611.37588v1 Announce Type: new  Abstract: The success of an attack on a software system depends both on the software's architecture and on its implementation. But existing security analyses of software architecture models and attacker models do not consider unknown bugs in the source code that introduce new, unforeseen weaknesses. Source-code analyses, on the other hand, are often too fine-grained to be practical and also miss crucial information about the software's deployment that is not represented in the source code. Based on the QuAC approach for quantitative safety analysis, we present a novel attack-tree--based quantitative security analysis that combines a high-level architectural analysis with a modular low-level source-code analysis to capture both kinds of weaknesses. We combine the high- and low-level analysis results to infer exhaustive attack trees for the given system and attacker models. The inferred attack trees can then be analyzed using standard attack-tree an
    
[^4]: 以焦耳换选项：探索构建 Linux 内核配置的能源代价

    Trading Joules for Options: Exploring The Energy Price of Building Linux Kernel Configurations

    [https://arxiv.org/abs/2611.37523](https://arxiv.org/abs/2611.37523)

    该论文提出了一个在 Grid'5000 裸机测试平台上利用 RAPL、BMC 和机架 PDU 三种互补指标测量 Linux 内核构建能耗的实证框架，并通过数千次构建实验揭示能耗测量结果因机器而异、必须按机器校准，从而给出实用的能耗测量指南。

    

    拥有超过 20,000 个配置选项，Linux 内核是有史以来构建的最大开源产品线之一，因此配置和构建它所消耗的能量在大规模场景下意义重大。而测量这种能耗充满挑战，因为结果可能随所使用的机器、所观察的指标以及重复次数的变化而改变。我们提出了一个实证框架，在 Grid'5000 测试平台的裸机节点上测量 Linux 内核构建能耗，使用三种互补的指标：RAPL 计数器（CPU 封装和 DRAM）、节点 BMC 以及机架式 PDU。我们在 3,750 次构建（15 种配置、25 次运行、10 台机器、2 个集群）上对该框架进行了评估，并通过在 200 个随机配置上进行额外的 600 次构建（在 3 台机器上各运行 1 次）扩展了代理分析。我们的结果转化为实用指南。首先，绝对能耗值必须按机器进行校准：即使在同构集群内部，测量结果也会因稳定的机器特定因素而存在差异。

    arXiv:2611.37523v1 Announce Type: new  Abstract: With more than 20,000 configuration options, the Linux kernel is one of the largest open-source product lines ever built, so the energy spent configuring and building it matters at scale. Measuring that energy is challenging because results can change with the machine used, the metric observed, and the number of repetitions.  We present an empirical framework to measure Linux kernel build energy on bare-metal nodes of the Grid'5000 testbed using three complementary metrics: RAPL counters (CPU package and DRAM), the node's BMC, and a rack PDU. We evaluate it on 3,750 builds (15 configurations, 25 runs, 10 machines, 2 clusters) and extend the proxy analysis with 600 additional builds on 200 random configurations (1 run on each of 3 machines).  Our results translate into practical guidelines. First, absolute energy values must be calibrated per machine: even within a homogeneous cluster, measurements differ by stable machine-specific factor
    
[^5]: 已合并，但它真的修复了问题吗？利用大语言模型将 GitHub Issue 与其修复关联起来

    Merged, but Did It Fix the Issue? Using LLMs to Link GitHub Issues to Their Fixes

    [https://arxiv.org/abs/2611.37465](https://arxiv.org/abs/2611.37465)

    该论文构建了包含 1,051 个 GitHub issue 的大规模标注数据集，系统比较了传统方法与多种 LLM 在识别真正修复 issue 的 PR 上的能力，发现最强的 LLM（如 Claude Sonnet 5）不仅总体准确率达 92-93%，而且在识别“合并但未修复”这一困难情形上显著优于本地开源模型。

    

    一个 GitHub issue 可以链接到多个 pull request（PR），甚至已合并的 PR 也未必能修复该问题。面向编码智能体的基准测试需要找到真正修复每个 issue 的 PR，或者确认没有任何 PR 起到修复作用。我们对来自 699 个仓库的 1,051 个 issue 进行了人工标注，并将六种非 LLM 方法与十一种 LLM 配置进行了比较。诸如 "Fixes #N" 之类的关闭关键词虽然精准，但会漏掉约三分之一的修复；而随意选取任何已合并的 PR 则完全无法识别“没有任何 PR 是修复”的情况。最强的 LLM 配置总体准确率相近（92-93%），找到已合并修复的比率也相近。但当 PR 已合并却没有任何 PR 真正修复该 issue 时，它们的表现出现明显差异：Claude Sonnet 5 在这些问题上有 88% 正确回答了“没有修复”，而 Qwen3-4B 只有 53%。Sonnet 显著优于我们本地运行的所有模型，且调整开源模型的知识截止日期也无法弥补这一差距。在同一个模型家族内，这种能力随模型规模的增长而提升。按此类 issue 的估计比例计算，Sonnet 可以将误标数量减少约四分之一。

    arXiv:2611.37465v1 Announce Type: new  Abstract: A GitHub issue can link to several pull requests (PRs), and even a merged PR may not fix it. Benchmarks for coding agents need the PR that fixed each issue, or need to know that none did. We labeled 1,051 issues from 699 repositories and compared six non-LLM methods with eleven LLM setups. Closing keywords such as "Fixes #N" were precise but missed about a third of fixes. Picking any merged PR never recognized that no PR was the fix. The strongest LLM setups had similar overall accuracy (92-93%) and found merged fixes at similar rates. They differed when PRs were merged but none fixed the issue: Claude Sonnet 5 answered "no fix" correctly on 88% of these issues and Qwen3-4B on 53%. Sonnet was significantly better than every model we ran locally, and changing the open models' cut-off did not reach it. Within one model family, this ability grew with model size. At the estimated rate of such issues, Sonnet would keep about a quarter fewer w
    
[^6]: AMoRE：一种用于Web应用程序端到端蜕变测试的智能体框架

    AMoRE: An agentic framework for end-to-end metamorphic testing of web applications

    [https://arxiv.org/abs/2611.37418](https://arxiv.org/abs/2611.37418)

    AMoRE提出了一个智能体框架，可自动为Web应用程序生成并应用蜕变关系，实现端到端的蜕变测试，从而缓解预言机问题，并提升测试对通用Web界面及AI生成代码场景的可扩展性。

    

    Web应用程序广泛应用于电子商务、银行、交通和医疗等日常活动中，因此确保其可靠性至关重要。端到端测试使开发人员能够从用户的角度验证完整的工作流程，但设计和维护这些测试的成本仍然很高。虽然交互流程可以清晰地定义，但当界面依赖于动态数据、会话状态或外部服务时，确定其预期结果却颇具挑战。这一挑战被称为“预言机问题”，可以通过蜕变测试来应对——蜕变测试通过验证相关执行之间的关系来检验程序，而无需明确的预期结果。然而，蜕变关系通常需要手动定义，且往往针对单个页面量身定制，这限制了其对通用Web界面的适用性，以及在日益普遍的AI生成代码背景下的可扩展性。为解决这些局限……（摘要在此处被截断）

    arXiv:2611.37418v1 Announce Type: new  Abstract: Web applications are widely used in everyday activities such as e-commerce, banking, transportation, and healthcare, therefore ensuring their reliability is essential. End-to-end testing allows developers to validate complete workflows from the user's perspective, but designing and maintaining these tests remains costly. While interaction flows can be clearly defined, determining their expected outcomes is challenging when interfaces depend on dynamic data, session state, or external services. This challenge, known as the oracle problem, can be addressed through metamorphic testing, which verifies relations between related executions instead of requiring explicit expected results. However, metamorphic relations are typically defined manually and tailored to individual pages, limiting their applicability to generic web interfaces and their scalability in the context of increasingly prevalent AI-generated code. To address these limitations
    
[^7]: AutoSpec：通过自动定理证明迈向可验证的软件开发

    AutoSpec: Towards Verifiable Software Development via Automated Theorem Proving

    [https://arxiv.org/abs/2611.37395](https://arxiv.org/abs/2611.37395)

    AutoSpec是一个Rust到Lean的工具链和基准测试，使编程智能体能够通过自动定理证明来验证程序实现的数学规范，并首次系统分析了证明结构与智能体行为中的关键挑战。

    

    形式化验证提供了超越软件测试的保证，但作为代价也带来了显著的技术挑战。我们提出了AutoSpec，这是一个Rust到Lean的工具链和基准测试，使编程智能体能够证明现有程序实现的数学规范。我们的工具链通过将程序计算与Lean的数学抽象相连接，将基于翻译的验证扩展到数值算法领域。我们的基准测试包含跨九个算法领域的159个测试用例，据我们所知，这是首个将实现与规范证明解耦并评估强大交互式编程智能体的基准。我们进一步提供了在此环境下对证明结构和智能体行为的首次系统性分析，将结构化推理和验证特定知识获取识别为关键挑战。基于这些发现，我们提供了宝贵的见解，为未来可验证编程的发展指明了具体方向。

    arXiv:2611.37395v1 Announce Type: cross  Abstract: Formal verification offers guarantees beyond software testing, but brings significant technical challenges as trade off. We present AutoSpec, a Rust-to-Lean toolchain and benchmark that enables coding agents to prove mathematical specifications of existing program implementations. Our toolchain extends translation-based verification to numerical algorithms, by connecting program computation with Lean's mathematical abstraction. Our benchmark comprises 159 testcases across nine algorithmic domains and, to our knowledge, is the first to decouple implementation from specification proving and evaluate strong interactive coding agents. We further provide the first systematic analysis of proof structure and agent behaviour in this setting, identifying structural reasoning and verification-specific knowledge acquisition as key challenges. Based on these findings, we provide valuable insights suggesting concrete directions for future vericodin
    
[^8]: 从领域知识到可组合的响应式代码：基于场景编程的LLM辅助开发

    From Domain Knowledge to Composable Reactive Code: LLM-Assisted Development with Scenario-Based Programming

    [https://arxiv.org/abs/2611.37342](https://arxiv.org/abs/2611.37342)

    本文提出将基于场景编程（SBP）同时作为向LLM传达领域知识的结构化媒介和生成代码的目标范式，实验表明LLM生成的SBP策略能够与现有实现可靠组合运行，无需运行时错误或死锁。

    

    响应式系统必须持续响应事件并协调相互交互的行为，这使得代码生成极具挑战性：可靠性不仅取决于单个组件，还取决于它们在运行时的组合方式。我们研究了基于场景编程（SBP）在两个互补角色中的作用：一是作为向大语言模型（LLM）传达领域知识的结构化媒介，二是作为所生成扩展的目标编程范式。我们用SBP实现了Taki卡牌游戏，并让LLM基于逐渐丰富的SBP形式化领域知识生成Python玩家。另外，我们还让LLM生成能够与现有实现直接组合的策略场景。在受控模拟中，我们所评估的所有生成策略均完整运行，未观察到运行时错误、死锁或平局。生成的SBP策略还能与一个额外的手工编写场景成功组合运行，且未观察到执行失败。

    arXiv:2611.37342v1 Announce Type: cross  Abstract: Reactive systems must continuously respond to events and coordinate interacting behaviors, making code generation challenging: reliability depends not only on individual components but on how they compose at runtime. We investigate Scenario-Based Programming (SBP) in two complementary roles: as a structured medium for communicating domain knowledge to a Large Language Model (LLM), and as the target paradigm for generated extensions. We implement the Taki card game in SBP and ask an LLM to generate Python players using progressively richer SBP-cast domain knowledge. Separately, we ask the LLM to generate strategy scenarios that compose directly with the existing implementation. In controlled simulations, all generated strategies that we evaluated complete their runs without observed runtime errors, deadlocks, or draws. The generated SBP strategy also composes with an additional hand-authored scenario without observed execution failures.
    
[^9]: 基于重放的合并方法：面向多模型开发中基于差异的一致性管理

    Replay-Based Merge for Delta-Based Consistency Management in Multi-Model Development

    [https://arxiv.org/abs/2611.37238](https://arxiv.org/abs/2611.37238)

    该论文提出了一种基于重放的三方合并方法，通过区分原始变更与变更传播规则生成的连带变更，并按依赖图重放原始变更，从而避免对可自动重新生成的元素误报冲突，并按来源对冲突进行分类处理。

    

    当多个模型通过自动化的变更传播规则保持一致时，合并独立演化的分支仍然是一个具有挑战性的问题。现有的基于操作的版本管理方法虽然记录了编辑历史，但并未考虑那些跨模型边界生成连带变更的变更传播规则。因此，它们会在一致性感知合并过程中本应被重新生成的模型元素上报告冲突。我们提出了一种基于重放的三方合并方法，适用于能够区分原始变更与连带变更的多模型一致性管理系统。该方法在每次提交时记录原始变更，并依据依赖图通过一致性维护引擎对其进行重放，从而在保留两个分支原始意图的同时重新生成连带变更。冲突按其来源进行分类：原始变更之间的直接冲突需要用户解决，而连带变更产生的重叠则成为排序问题。

    arXiv:2611.37238v1 Announce Type: new  Abstract: When multiple models are kept consistent by automated Change Propagation Rules (CPRs), merging independently evolved branches remains challenging. Existing operation-based versioning approaches record edit histories but do not account for CPRs that generate consequential changes across model boundaries. As a result, they report conflicts on model elements that would be regenerated during a consistency aware merge. We present a replay-based three-way merge approach for multi-model consistency management systems that distinguish original from consequential changes. The approach records original changes per commit and replays them through the consistency preservation engine according to a dependency graph that preserves both branches' original intent while regenerating consequential changes. Conflicts are classified by provenance: direct conflicts between original changes require user resolution, whereas consequential overlaps become orderi
    
[^10]: 黎曼假设Lean形式化中“未在其他地方使用”不等于“未使用”：基于教育信息学的编译索引反向查找

    "Not Used Elsewhere" Is Not "Unused" in a Lean Formalization of the Riemann Hypothesis: Reverse Lookup Against the Compiled Index, Based on Eduinformatics

    [https://arxiv.org/abs/2611.37167](https://arxiv.org/abs/2611.37167)

    论文通过对黎曼假设Lean形式化的全部声明构建编译索引进行反向查找，发现“未在其他文件中使用”的454,574个声明中有96.5%实际在自身文件内被使用，证明“未在别处使用”严重高估了“未使用”，据此删除声明会破坏构建且这些假零并非文件整合的产物。

    

    2026年11月20日，一个约175,000个文件的黎曼假设Lean 4证明被发布，约200名志愿者开始对其进行整合与精简。判断一个声明未被使用（因而可以删除）本质上是一种反向查找：其可靠性完全取决于其所依据的正向链接。我们基于整合分支（commit e497a66）的编译文件，构建了覆盖47,885个模块中47,780个模块的所有声明的正向与反向索引。在454,574个未被其他文件使用的声明中，96.5%在其自身文件内部被使用，因此“未在其他地方使用”严重夸大了“未使用”；基于此标准进行的删除操作破坏了构建，不得不部分回滚。在保持使用关系不变的前提下恢复整合前174,793个文件的划分，该比例保持不变（在映射的声明上为96.7%），这表明这些假零并非整合过程产生的假象：辅助声明本来就位于其使用者的文件之中。

    arXiv:2611.37167v1 Announce Type: new  Abstract: On 20 November 2026 a Lean 4 proof of the Riemann Hypothesis of about 175,000 files was released, and some 200 volunteers began to consolidate and prune it. Deciding that a declaration is unused, and can be deleted, is a reverse lookup: it is only as reliable as the forward links it is built from. From the compiled files of the consolidated branch (commit e497a66) we built a forward and reverse index of all declarations, covering 47,780 of 47,885 modules. Of the 454,574 declarations that no other file uses, 96.5% are used inside their own file, so "not used elsewhere" badly overstates "unused"; a deletion based on it broke the build and had to be partly reverted. Restoring the pre-consolidation partition of 174,793 files while holding the use relation fixed leaves this share unchanged (96.7% on the mapped declarations), so the false zeros are not an artifact of the consolidation: helper declarations already sat in the files of their user
    
[^11]: 理解并缓解软件分布偏移下代码模型的表示漂移

    Understanding and Mitigating Representation Drift of Code Models under Software Distribution Shifts

    [https://arxiv.org/abs/2611.37111](https://arxiv.org/abs/2611.37111)

    该论文通过覆盖七项任务、五个代码模型和五种分布偏移类型的系统性实证研究，揭示了代码模型性能下降与OOD可检测性脱钩的现象，从逐层表示几何角度诊断了表示漂移，并提出由表示诊断引导的适配策略来缓解分布偏移带来的性能退化。

    

    基于深度学习的代码模型在软件分布偏移下常常出现性能下降。尽管近期研究已经考察了代码模型对分布外（OOD）数据的鲁棒性，但分布偏移如何重塑模型内部表示、以及这些变化如何指导适配决策，目前仍缺乏充分的理解。为解答这些难题，我们开展了一项系统性的实证研究，按照“诊断—适配”的工作流程组织，涵盖七项任务、五个代码模型和五种分布偏移类型。具体而言，我们测量分布内（ID）与OOD数据之间的泛化差距，评估面向任务适配的OOD检测信号，诊断逐层的表示几何特性，并提出一种由表示诊断引导的适配策略。我们的结果显示：1）性能下降与OOD可检测性相互脱钩，即使在语法……（摘要内容在此处被截断）

    arXiv:2611.37111v1 Announce Type: new  Abstract: Deep learning-based code models often suffer performance degradation under software distribution shifts. Although recent studies have investigated the robustness of code models to out-of-distribution (OOD) data, how distribution shifts reshape internal representations and how such changes can guide adaptation decisions remain insufficiently understood. To answer such puzzles, we present a systematic empirical study organized along a diagnosis-to-adaptation workflow covering seven tasks, five code models, and five distribution shift types. Specifically, we measure generalization gaps between in-distribution (ID) and OOD data, evaluate task-adapted OOD detection signals, diagnose layer-wise representation geometry, and propose a representation-diagnostics-guided adaptation strategy. Our results show that: 1) performance degradation is decoupled from OOD detectability, with detectors achieving AUROC values below 59.00% even when syntactic s
    
[^12]: LineageForge：利用大语言模型大规模构建可验证的智能合约漏洞数据集

    LineageForge: Large Language Model for Constructing Verifiable Smart Contract Vulnerability Datasets at Scale

    [https://arxiv.org/abs/2611.37105](https://arxiv.org/abs/2611.37105)

    提出了LineageForge框架，利用大语言模型大规模构建具有可追溯来源和实证验证标签的智能合约漏洞数据集，解决了现有数据集来源不可追溯、标签缺乏验证以及样本数量有限的三大挑战。

    

    智能合约漏洞对去中心化应用构成严重的安全风险。鉴于已部署的智能合约代码通常是不可更改的，在部署前检测漏洞至关重要。智能合约漏洞（SCV）数据集在开发和评估漏洞检测工具方面发挥着关键作用。现有的SCV数据集通常通过基于工具的标注、人工整理或预定义的漏洞注入来构建。然而，这些方法面临三个关键挑战：第一，漏洞样本通常缺乏可追溯至真实世界安全事件的来源；第二，真实标签往往缺乏实证验证；第三，即使同时具备来源可追溯性和验证，每种漏洞类型的实例数量仍然有限。为了解决这些挑战，我们提出了LineageForge，一个利用大语言模型（LLM）大规模构建可验证SCV数据集的框架。

    arXiv:2611.37105v1 Announce Type: cross  Abstract: Smart contract vulnerabilities pose serious security risks to decentralized applications. Given that deployed smart contract code is generally immutable, detecting vulnerabilities before deployment is crucial. Smart Contract Vulnerability (SCV) datasets play a key role in developing and evaluating vulnerability detection tools. Existing SCV datasets are commonly constructed through tool-based labeling, manual curation, or predefined vulnerability injection. However, these approaches face three key challenges: First, vulnerability samples often lack traceable origins in real-world security incidents. Second, ground-truth labels often lack empirical validation. Third, the number of instances per vulnerability type remains limited even when both provenance and validation are available. To address these challenges, we present LineageForge, a framework that leverages Large Language Models (LLMs) to construct verifiable SCV datasets at scale
    
[^13]: ChainVul：基于根因链的漏洞基准，用于精确评估大语言模型与智能体

    ChainVul: A Root-Cause-Chain-Based Vulnerability Benchmark for Precise LLM and Agent Assessment

    [https://arxiv.org/abs/2611.37035](https://arxiv.org/abs/2611.37035)

    ChainVul提出了一种基于根因链（RCC）的新型漏洞基准表示方法，通过明确漏洞相关代码上下文边界和细粒度评估指标，实现了对大语言模型和智能体漏洞检测能力的精确评估。

    

    大语言模型（LLM）和智能体在漏洞检测中的应用日益广泛，然而精确评估其在真实世界漏洞上的有效性仍然充满挑战。现有基准存在两大主要局限：（1）完整漏洞相关代码上下文的边界不清晰；（2）用于判定检测结果的指标过于粗粒度。这些局限阻碍了对大语言模型和智能体所产生的漏洞检测结果的可靠评估。为解决这些问题，我们提出了一种面向大语言模型和智能体的漏洞基准构建方法，并构建了包含1,000个漏洞样本的ChainVul。ChainVul的核心设计是提取根因链（RCC），这是一种用于捕获漏洞根因的新型表示形式。基于RCC，ChainVul通过面向RCC的代码上下文识别和细粒度的基于RCC的指标，实现了更精确的评估。

    arXiv:2611.37035v1 Announce Type: cross  Abstract: Large language models (LLMs) and agents are increasingly adopted for vulnerability detection, yet precisely evaluating their effectiveness on real-world vulnerabilities remains challenging. Existing benchmarks suffer from two major limitations: (1) unclear boundaries of complete vulnerability relevant code contexts, and (2) coarse-grained metrics for judging detection results. These limitations hinder the reliable evaluation of vulnerability detection results produced by LLMs and agents. To address these issues, we propose an LLM- and agent-oriented approach to constructing vulnerability benchmarks and build ChainVul, which comprises 1,000 vulnerability samples. The core design of ChainVul is the extraction of Root Cause Chain (RCC), a novel representation for capturing the root cause of vulnerabilities. Based on RCC, ChainVul enables more precise evaluation through both RCC-oriented code context identification and fine-grained RCC-bas
    
[^14]: ImReq：一个基于大语言模型的软件需求质量评估与改进工具

    ImReq: An LLM-Powered Tool for Assessing and Improving Software Requirements Quality

    [https://arxiv.org/abs/2611.36969](https://arxiv.org/abs/2611.36969)

    ImReq 是一个基于大语言模型的网页工具，能够依据 ISO/IEC/IEEE 29148:2018 标准的全部九个特性评估自然语言软件需求的质量并给出改进建议，在行业从业者研究中展现出良好的可用性和显著的改进效果。

    

    需求是软件需求的主要来源，帮助软件团队理解系统预期要实现的功能。模糊、不完整和不可验证的需求仍然是软件项目失败的主要原因之一。为了促进高质量的需求，ISO/IEC/IEEE 29148:2018 定义了格式良好的需求应具备的九个特性。然而，人工应用这些特性难以规模化，而现有的商业 AI 辅助需求工具只能检测歧义，无法评估需求是否符合该标准。本文提出了 ImReq，这是一个基于网页的工具，能够依据 ISO/IEC/IEEE 29148:2018 的全部九个特性对自然语言需求进行评估并提出改进建议。在一项由十位行业从业者参与的研究中，ImReq 在系统可用性量表（SUS）上获得 73.50 分，其改进后的需求平均排名为 2.62/3.00，并在 74% 的盲测比较中被评为最优。

    arXiv:2611.36969v1 Announce Type: cross  Abstract: Requirements are a primary source of software needs and guide software teams in understanding what the system is expected to do. Ambiguous, incomplete, and unverifiable requirements remain a leading cause of software project failure. To promote high-quality requirements, ISO/IEC/IEEE 29148:2018 defines nine characteristics that a well-formed requirement should exhibit. Applying these characteristics manually, however, does not scale, while existing commercial AI-assisted requirements tools detect ambiguity without assessing conformance to the standard. In this paper, we present ImReq, a web-based tool that evaluates natural-language requirements against all nine ISO/IEC/IEEE 29148:2018 characteristics and suggests improvements. In a study with ten industry practitioners, ImReq scored 73.50 on the System Usability Scale, and its improved requirements received a mean rank of 2.62/3.00 and were ranked best in 74% of blind comparisons. Rep
    
[^15]: 我该先看哪个链接？：代码评审中的自动化链接排序

    Which Link Should I Look At First?: Automated Link Ranking in Code Reviews

    [https://arxiv.org/abs/2611.36967](https://arxiv.org/abs/2611.36967)

    该论文通过对48万余个GitHub PR的实证研究揭示超链接普遍存在且分布偏斜的问题，提出了一种基于学习排序（LTR）的自动化链接排序方法，按上下文相关性对PR描述中的链接排序，以减轻代码评审者的认知负担，且其LTR模型在人工标注数据集上取得了最佳排序性能。

    

    GitHub上的拉取请求（PR）通常包含指向问题（issue）、提交（commit）和文档的超链接，评审者需要手动检查这些链接，这可能导致上下文切换并增加认知负担。我们对来自50个热门GitHub仓库的486,423个PR进行了实证研究，发现超链接非常普遍，平均每个PR描述中包含4.69个链接，且分布高度偏斜。基于这些发现，我们提出了一种自动化方法，根据上下文相关性对PR描述中的链接进行排序。我们比较了涵盖词汇、语义和监督方法的多种技术，包括TF-IDF、基于大语言模型（LLM）的编码器、交叉编码器重排序器以及学习排序（LTR）。在一个包含700个高链接密度PR的人工标注数据集上，我们的LTR模型取得了最佳的排序性能。我们将该方法实现为GitHub Action工具——MonnetalX，它将排序后的链接连同摘要一起呈现给评审者。

    arXiv:2611.36967v1 Announce Type: cross  Abstract: Pull requests (PRs) on GitHub often include hyperlinks to issues, commits, and documentation that reviewers must manually inspect, which can lead to context switching and increased cognitive load. We conduct an empirical study of 486,423 PRs from 50 popular GitHub repositories and find that hyperlinks are pervasive, with an average of 4.69 links per PR description and a highly skewed distribution. Motivated by these findings, we propose an automated approach that ranks the links within a PR description by their contextual relevance. We compare techniques spanning lexical, semantic, and supervised methods, including TF-IDF, large language model (LLM)-based encoders, cross-encoder rerankers, and Learning-to-Rank (LTR). On a manually annotated dataset of 700 high-link-density PRs, our LTR model achieves the best ranking performance. We implement the approach as a GitHub Action, MonnetalX, which presents the ranked links together with summ
    
[^16]: 从代码变更到性能下降：开源数据库内核中性能回归的实证研究

    From Code Changes to Slowdowns: An Empirical Study of Performance Regressions in Open-Source Database Kernels

    [https://arxiv.org/abs/2611.36905](https://arxiv.org/abs/2611.36905)

    本研究首次对九个开源数据库内核中由代码变更引发的性能回归进行了大规模跨系统实证分析，从超过210万次提交中识别出668个公开确认的回归家族，并系统揭示了其分布位置、成因机制及向代码的可追溯性。

    

    数据库内核持续不断地发生变化，而一次即使保证所有查询结果都正确的代码变更，仍可能使工作负载的速度大幅下降。由于查询结果保持正确，结果验证类测试无法揭示这类性能回归；尽管已有多种针对数据库性能问题的检测工具，但对于代码变更所引入的性能回归，目前人们的了解仍然十分有限。据我们所知，本研究首次对数据库内核中由代码变更引发的性能回归开展了跨系统的实证研究。我们扫描了超过210万次提交以及九个开源系统（从嵌入式SQLite到分布式TiDB）的相关报告，识别出668个经公开确认的内核代码回归家族，并分析了它们发生的位置、代码变更如何导致这些回归，以及它们能够在多大程度上被追溯到具体代码。我们发现，性能回归遍布内核的各个部分：查询优化是占比最大的模块（27.4%），但执行与存储模块合计占比更高（36.8%）……

    arXiv:2611.36905v1 Announce Type: new  Abstract: Database kernels change continuously, and a change that leaves every query result correct can still make a workload far slower. Because results stay correct, result-checking tests cannot reveal such regressions, and although several detectors target database performance problems, little is known about the regressions that code changes introduce. We present, to our knowledge, the first cross-system study of code-change-induced performance regressions in database kernels. Scanning over 2.1 million commits and related reports of nine open-source systems, from embedded SQLite to distributed TiDB, we identify 668 publicly confirmed regression families in kernel code and analyze where they occur, how changes cause them, and how completely they can be traced to code. We find that regressions span the kernel: query optimization is the largest module (27.4%), but execution and storage together account for more (36.8%), and the leading module diff
    
[^17]: 描述引导的中间表示：为智能家居自动化合成模式

    Description-Guided Intermediate Representations: Synthesizing Schemas for Smart Home Automation

    [https://arxiv.org/abs/2611.36829](https://arxiv.org/abs/2611.36829)

    提出描述引导的中间表示方法，通过从请求和例程示例生成自然语言描述来引导模式自动设计，避免了平台复杂JSON结构给LLM带来的生成难题。

    

    三星电子的智能家居平台SmartThings拥有数亿注册用户，该平台提供一种称为"例程"（routines）的自动化功能，可在满足指定条件时执行相应操作。我们开发了一个将自然语言请求转换为这些例程的库，并利用高性能LLM自动化其设计过程，同时针对服务中负责生成例程的另一个LLM进行迭代优化。该平台的JSON需要复杂的嵌套结构和显式的值类型，LLM经常在生成时出错。中间表示（IR）可以更简单地表达行为。然而，直接从例程JSON设计其模式可能会重现这种复杂性，使LLM仍需生成复杂的结构。我们提出描述引导的中间表示。我们从请求和配对的例程示例中生成自然语言描述，在保留行为的同时排除平台的JSON结构，并由请求和描述引导自动设计（原文在此处截断）。

    arXiv:2611.36829v1 Announce Type: new  Abstract: SmartThings, Samsung Electronics' smart home platform with hundreds of millions of registered users, provides automations called routines that execute actions when specified conditions are met. We develop a library that converts natural-language requests into these routines. We automate its design with a high-performance LLM, iteratively refining it for a separate LLM that generates routines in the service. The platform's JSON requires complex nesting and explicit value types that LLMs often generate incorrectly. An intermediate representation (IR) can express behavior more simply. However, designing its schema from routine JSON can reproduce that complexity, leaving LLMs with complex structures to generate. We propose Description-Guided IR. We generate natural-language descriptions from requests and paired routine examples, preserving behavior while excluding the platform's JSON structure. Requests and descriptions guide automatic desig
    
[^18]: 执行特征如何改进统计故障定位？一项实证研究

    How do Execution Features Improve Statistical Fault Localization? An Empirical Study

    [https://arxiv.org/abs/2611.36733](https://arxiv.org/abs/2611.36733)

    该实证研究发现，用随机森林学习到的执行特征重要性对统计故障定位公式进行加权，并不能显著改进缺陷定位效果（top-1准确率仅从0.153提升到0.161），而理论上最优的神谕加权则对所有公式均有提升，说明学习到的特征重要性未能捕获关键定位信息。

    

    背景。统计故障定位（SFL）根据通过测试和失败测试的覆盖率谱对可疑代码行进行排序，但这忽略了故障背后的数据流、变量取值和执行条件。目标。在一项注册研究中，我们检验用执行特征的重要性对SFL进行加权能否改进故障定位效果。方法。针对全部310个可复现的Tests4Py缺陷，我们为每个被测对象基于执行特征训练一个随机森林，将其特征重要性映射到源代码行，并用其对五种SFL公式进行加权。我们使用配对效应量、混合效应模型以及阳性和阴性对照来评估top-k、EXAM和浪费的工作量。结果。这种加权几乎不改变排序结果（top-1准确率仅从0.153提升至0.161），没有任何配对效应量达到0.2（|d_z| ≤ 0.17），该方法在五种公式中均不占优，且两个预先注册的假设均未得到支持。而神谕加权对每种公式均具有优势，而随机重要性也能达到同样（摘要在此处截断）。

    arXiv:2611.36733v1 Announce Type: new  Abstract: Context. Statistical fault localization (SFL) ranks suspicious lines from pass and fail coverage spectra, which leave out the data flow, values, and conditions behind a failure. Objective. In a registered study, we test whether weighting SFL with the importances of execution features improves localization. Method. For all 310 reproducible Tests4Py bugs, we train a random forest per subject on execution features, map its importances to source lines, and weight five SFL formulas with them. We evaluate top-$k$, EXAM, and wasted effort with paired effect sizes, a mixed-effects model, and positive and negative controls. Results. The weighting barely moves the ranking (top-1 accuracy from 0.153 to 0.161). No paired effect size reaches 0.2 ($|d_z| \leq 0.17$), the method is superior for none of the five formulas, and neither registered hypothesis is supported. An oracle weighting is superior for every formula, while random importances do as wel
    
[^19]: 开发和完善应用评论中解释需求的多维分类体系

    Developing and Refining a Multidimensional Taxonomy of Explanation Needs in App Reviews

    [https://arxiv.org/abs/2611.36661](https://arxiv.org/abs/2611.36661)

    本研究开发并完善了一个多维分类体系，能够同时刻画应用评论中涉及时间维度、意外系统行为与缺陷、软件功能和系统组件四个方面的解释需求。

    

    背景：单条应用评论可以表达一种解释需求，该需求可能同时涉及一次更新、一个功能变化以及某个特定的系统组件。目标：我们开发了一个分类体系，能够为每条解释需求同时捕捉这些方面。方法：两名研究人员将现有分类方法与对4,495条评论语料库的联合编码相结合，其中2,185条评论记录了解释需求。一项专家预研究以及对104条有目的地选取的评论的独立编码为分类体系的完善提供了依据。我们还在一个包含5,004条评论的独立数据集中分析了三名评分者对相关需求的标注情况。结果：该分类体系区分了四个维度：时间维度、意外系统行为与缺陷、软件功能以及系统组件。在形成性评估中，两名评分者在416个维度标注中有314个达成一致（75.48%），在104条评论中有35条（33.65%）对全部四个标签达成一致。各维度的Cohen's kappa系数介于0.467至0.911之间。对于完善后的分类体系，在独立数据集上的评估……（摘要内容在此处被截断）

    arXiv:2611.36661v1 Announce Type: new  Abstract: Context. A single app review can express an explanation need that concerns an update, a feature change, and a particular system component. Objectives. We develop a taxonomy that captures these aspects together for each explanation need. Methods. Two researchers combined existing classifications with joint coding of a corpus of 4,495 reviews, including 2,185 with a recorded need. An expert pre-study and independent coding of 104 purposively selected reviews informed refinement. We also analyzed three raters' assignments to aligned needs in a separate dataset of 5,004 reviews. Results. The taxonomy distinguishes Time Aspect, Unexpected System Behavior & Bugs, Software Feature, and System Aspect. In the formative evaluation, the two raters agreed on 314 of 416 dimension assignments (75.48%) and on all four labels for 35 of 104 reviews (33.65%). Cohen's kappa ranged from 0.467 to 0.911 across dimensions. For the refined taxonomy in the separ
    
[^20]: Marauder：仅从游戏文件恢复虚幻引擎类型映射

    Marauder: Recovering Unreal Engine type mappings from game files alone

    [https://arxiv.org/abs/2611.36645](https://arxiv.org/abs/2611.36645)

    该论文提出 Marauder，一种无需运行游戏、仅通过分析游戏静态文件（编译后的反射表、烘焙包和配置文件）即可自动生成虚幻引擎类型映射的工具，其准确率与运行时注入转储方法几乎相当。

    

    近期的虚幻引擎游戏采用无版本属性序列化方式存储资源文件，因此读取这些文件需要映射文件中的类布局信息，而目前这类映射文件通常需要通过向正在运行的游戏中注入转储器来获得。我们提出了 Marauder，一个仅从游戏的静态文件（可执行文件的已编译反射表、烘焙包和配置文件）构建映射的生成器，无需运行游戏。在 121 款游戏（UE 4.19 至 5.7）的全部 510,503 个资源包中，使用我们的映射时，CUE4Parse 资源读取器完全加载成功的资源包与使用运行时转储的结果完全一致，均为 509,297 个，且其中 99.966% 的解码数据一致（仅键的大小写存在差异）。与 97 款游戏的运行时转储相比，该生成器在开发版游戏上的模式字段正确率达 99.923%，在留出集上达 99.886%，在一个由 24 款新游戏组成的盲测冻结集上达 99.867%；剩余的大多数错误来自一个布局依赖于运行时状态的类。该方法需要……

    arXiv:2611.36645v1 Announce Type: new  Abstract: Recent Unreal Engine games store assets with unversioned property serialization, so reading them needs the class layouts in a mapping (.usmap) file, which today is obtained by injecting a dumper into the running game. We describe Marauder, a generator that builds the mapping from the game's files alone (the executable's compiled reflection tables, cooked packages and configuration files) without running the game. On all 510,503 packages of 121 games (UE 4.19 to 5.7), the CUE4Parse asset reader fully loads exactly the same 509,297 packages with our mapping as with a runtime dump, and the decoded data agrees on 99.966% of them up to the letter case of keys. Against runtime dumps of 97 games, the generator gets 99.923% of schema fields right on development games and 99.886% on a hold-out set, and 99.867% on a blind, frozen set of 24 new games; most remaining errors come from one class whose layout depends on runtime state. The method needs 
    
[^21]: 强化构建：迈向面向防御性软件安全智能体的自我改进型框架

    Reinforcement Building: Toward Self-Improving Harnesses for Defensive Software Security Agents

    [https://arxiv.org/abs/2611.36559](https://arxiv.org/abs/2611.36559)

    该论文提出“强化构建（RB）”框架，能够自动为防御性软件安全智能体构建自我改进的多智能体框架，从而免去针对每一代新模型手动重建框架的需要。

    

    大语言模型（LLM）智能体已经能够在极少人工干预的情况下发现并利用真实世界软件中的漏洞。这加剧了原本就偏向攻击者的不对称性：攻击者只需找到一个被忽视的漏洞即可得手，而防御者必须在漏洞被利用之前发现并修复它。因此，防御者需要显著更强的防御性修复智能体，才能应对日益增多的已发现漏洞。随着每一代新模型的推出，研究人员构建了优于单智能体基线的多智能体框架。然而，这些框架通常针对特定模型版本进行调优，在与其它模型配合使用时收益可能变小，甚至出现性能下降。鉴于新模型发布的速度不断加快，为每一代新模型手动重建框架已不切实际。我们提出了强化构建，这是一个能够自动……的框架（摘要在此处截断）。

    arXiv:2611.36559v1 Announce Type: cross  Abstract: Large language model (LLM) agents have become capable of discovering and exploiting vulnerabilities in real-world software with limited human intervention. This widens an asymmetry that already favors attackers, who need a single overlooked vulnerability, whereas defenders must find and fix vulnerabilities before they are exploited. Defenders therefore need markedly better defensive repair agents to keep up with the growing number of discovered vulnerabilities. With each new generation of models, researchers build multi-agent harnesses that outperform a single-agent baseline. These harnesses, however, are often tuned to a specific model version and may bring smaller gains, or even performance degradation, when used with another model. With the increasing speed at which new models are released, rebuilding a harness by hand for each new generation appears impractical.   We present Reinforcement Building (RB), a framework that automatical
    
[^22]: Agent Smith 实战：面向 MCP 工具的互联网规模自动化安全分析

    Agent Smith in Action: Internet-scale, Automated Security Analysis of MCP Tools

    [https://arxiv.org/abs/2611.36552](https://arxiv.org/abs/2611.36552)

    本文提出工具链感知的自动化安全分析框架 SCAN-MCP，通过构建工具间依赖关系图来发现 MCP 生态中单个工具看似无害、但组合成工具链后可被利用的安全缺陷。

    

    模型上下文协议（MCP）已迅速成为 AI 应用和智能体连接外部工具的通用接口，这也给安全分析带来了一个软件工程层面的挑战：独立开发的工具往往在运行时由大语言模型（LLM）或用户通过文件、共享状态、参数以及对话上下文组合而成，即使每个单独的工具看似无害，也可能形成可被利用的工具链。这些隐式的跨工具依赖关系在传统的源码级调用图中并不存在，因而限制了现有基于规则的分析器和过程间分析器在生态系统规模 MCP 审计中的有效性。我们提出了 SCAN-MCP，一个能够感知工具链的框架，用于检测 MCP 服务器中的安全缺陷。SCAN-MCP 融合了 LLM 辅助的工具处理器映射、基于 Tree-sitter 的静态切片、语义化的源点-汇聚点推断、工具间依赖关系图构建以及确定性的分析技术。

    arXiv:2611.36552v1 Announce Type: cross  Abstract: The Model Context Protocol (MCP) has rapidly emerged as a common interface through which AI applications and agents connect to external tools, raising a software-engineering challenge for security analysis: independently developed tools are often composed at run time by a large language model (LLM) or a user through files, shared state, parameters, and conversational context, allowing exploitable tool chains to arise even when each individual tool appears benign. These implicit cross-tool dependencies are absent from conventional source-level call graphs, limiting the effectiveness of existing rule-based and interprocedural analyzers for ecosystem-scale MCP auditing. We present SCAN-MCP, a tool-chain-aware framework for detecting security flaws in MCP servers. SCAN-MCP combines LLM-assisted tool-handler mapping, Tree-sitter-based static slicing, semantic source-and-sink inference, inter-tool dependency graph construction, and determini
    
[^23]: 为什么约翰不会氛围编程：AI辅助软件开发的胜任力悖论

    Why Johnny Can't Vibe: The Competence Paradox of AI-Assisted Software Development

    [https://arxiv.org/abs/2611.36449](https://arxiv.org/abs/2611.36449)

    该研究揭示了“氛围编程的胜任力悖论”：号称抹平专业差距的AI编程工具，实际上奖励了一种新的、未被记录的工具操作专业能力，AI节省的时间大部分被验证环节吸收，而理解代码的能力取决于作者身份和团队惯例而非资历。

    

    大语言模型能够生成代码，却无法承担编写代码所附带的责任，因此AI辅助开发本想省去的精力反而转移到了别处。我们通过一项针对孟加拉国开发者的混合方法研究探讨了这些精力流向何处：包括116名问卷受访者，以及对14名使用自己工具构建应用的开发者进行的情境式考察和访谈。研究发现，开发者将规划工作转移到智能体自动读取的文件中，刻意划定委托边界，把token成本视为一种主动约束，并让验证环节吸收AI节省下来的大部分时间；对代码的理解程度取决于作者身份或共享惯例，而非资历。仔细阅读代码与更少的自动化偏见和更少被接受的bug相关。我们将这一现象命名为氛围编程（vibe coding）的胜任力悖论：一个被宣传为抹平专业能力差距的工具，反而奖励了另一种未被记录的、关于如何操作该工具的专业能力，这种能力体现在团队编写却从不验证的指令文件中。我们将此转化为……

    arXiv:2611.36449v1 Announce Type: new  Abstract: Large Language Models generate code, but not the responsibility that writing it carried, so the effort AI-assisted development was meant to remove moves elsewhere. We studied where, via a mixed-methods study of Bangladeshi developers: 116 survey respondents, plus contextual inquiry and interviews with 14 developers building an application with their own tools. Developers moved planning into files the agent reads automatically, drew deliberate delegation boundaries, treated token cost as an active constraint, and let verification absorb most of the time AI saved; comprehension tracked authorship or shared convention, not seniority. Careful reading tracked less automation bias and fewer accepted bugs. We name this the competence paradox of vibe coding: a tool marketed as flattening expertise instead rewards a second, undocumented expertise in operating it, visible in instruction files teams write but never validate. We translate this into 
    
[^24]: OASIS：静态与动态结合的OpenAPI规范推断

    OASIS: Static and Dynamic OpenAPI Specification Inference

    [https://arxiv.org/abs/2611.36386](https://arxiv.org/abs/2611.36386)

    OASIS是一种结合静态源代码分析与LLM智能体动态验证修复的OpenAPI规范生成工具，能够自动生成高质量的API规范，在测试中找到99%的服务路由并实现97%的声明验证准确率。

    

    OpenAPI规范在黑盒测试中至关重要。然而，许多服务缺少规范，或者已有的规范是不正确的。现有的规范生成工具通过阅读源代码或文档来工作，但并未利用系统的动态视图。我们提出了OASIS，这是一个OpenAPI规范生成工具，它首先从静态源代码中起草规范，然后利用LLM智能体针对运行中的服务对规范进行动态验证和修复。为了在没有真实标准（ground truth）的情况下评估规范质量，我们构建了一个Scorer（评分器）。它将规范视为一组声明集合，并通过向运行中的服务发送请求来确认或反驳每条声明。我们在七个框架、五种语言下的30个服务上评估了我们的方法，并与先前工作中的五个基线进行了对比。OASIS找到了30个服务中99%的路由，并且在请求可测试的声明中，97%被验证为真实。OASIS生成的规范质量优于现有方法。

    arXiv:2611.36386v1 Announce Type: new  Abstract: OpenAPI specifications are crucial in black-box testing. Yet, many services have no specifications, or the specifications are incorrect. Existing tools for specification generation read the source code or the documentation, but do not utilize the dynamic view of the system. We present OASIS, an OpenAPI specification generation tool that drafts a specification from the static source code and then validates and repairs it dynamically against the running service with an LLM agent. To evaluate specifications without a ground truth, we build a Scorer. It reads a specification as a set of claims and confirms or contradicts each claim with requests to the running service. We evaluate our approach on 30 services in seven frameworks and five languages, and against five baselines from prior work. OASIS finds 99% of the routes in the 30 services, and 97% of the claims that a request can test are true. OASIS produces better quality specifications th
    
[^25]: 将智能体轨迹编译为类型化工作流，以更低成本、更快速度执行重复性任务

    Compiling Agent Traces into Typed Workflows for Cheaper and Faster Execution of Recurring Tasks

    [https://arxiv.org/abs/2611.36322](https://arxiv.org/abs/2611.36322)

    该论文提出一种编译方法，将智能体处理重复任务的成功轨迹编译为由EXECUTE（计算与工具调用）、DECIDE（有界选择）和GENERATE（开放式生成）三类节点构成的类型化有向图中间表示，由引擎执行并仅在需要时调用模型，从而摆脱智能体循环和上下文开销，实现重复性任务更低成本、更快速的执行。

    

    LLM智能体能够解决广泛的数字任务，基准测试显示在跨多个应用、包含多个步骤的请求上已报告了很高的成功率。然而，这些工作中有很大一部分是重复性的：用户一次又一次地提出同类修改请求，例如移动闹钟或重新安排会议，只是数据不同而流程相似。因此，为每个实例都运行完整的智能体代价高昂。为此，我们提出了一种面向此类工作流的中间表示：一个有向图，其节点按输出空间分为三类——EXECUTE用于计算和工具调用，DECIDE用于在图所声明的候选者中做出一次有界选择，GENERATE用于其余的开放式生成。其思路是，由一个编译器智能体获取成功的轨迹并将其编译为这种表示形式。随后由引擎运行该图，仅在节点声明需要时才调用模型，因此部署时既无需保留智能体循环，也无需保留其上下文。我们……

    arXiv:2611.36322v1 Announce Type: new  Abstract: LLM agents solve a wide range of digital tasks, and benchmarks now report high success on requests that span several applications and many steps. However, much of that work is repetitive: a user asks for the same kind of change again and again, such as moving an alarm or rescheduling a meeting, with different data but a familiar procedure. Running the full agent for every instance is therefore expensive. To this aim, we propose an intermediate representation for such workflows: a directed graph whose nodes fall into three categories by output space, EXECUTE for computation and tool calls, DECIDE for one bounded choice over candidates the graph declares, and GENERATE for the open-ended rest. The idea is that a compiler agent takes the successful traces and compiles them into such a representation. An engine then runs the graph, calling a model only where a node declares one, so a deployment keeps neither the agent loop nor its context. We
    
[^26]: 当开发者为自身构建安全工具：自动化生态系统中的需求错位

    When Developers Build Security Tools for Themselves: Requirement Misalignment in Automation Ecosystems

    [https://arxiv.org/abs/2611.36213](https://arxiv.org/abs/2611.36213)

    该研究通过对GitHub Actions生态系统中196个开发者讨论和998个安全工具的分析，揭示了一个重要现象：即使开发者之间共享专业知识，安全与隐私需求在讨论与实现之间仍存在系统性错位，且需求支持在可靠性、可移植性和性能等非检测领域严重不足。

    

    安全自动化工具通常由开发者为其他开发者构建，这带来了一种预期：由于彼此拥有共同的专业知识，需求能够被充分理解并正确实现。然而，这一假设在实践中并不成立。本文研究了GitHub Actions生态系统中安全与隐私需求是如何被表达、实现和分布的。通过分析196个开发者讨论和998个可复用的安全工具，我们发现存在持续性的需求错位：一些被频繁讨论的需求仅得到薄弱的实现，而另一些需求虽被广泛实现，但在实际使用中仍不尽如人意。此外，需求支持在各领域间分布不均，主要集中在检测导向的能力上，而可靠性、可移植性和性能等方面的关注则代表性不足。这些发现表明，在由开发者构建的生态系统中，需求失效并非源于知识的缺乏……

    arXiv:2611.36213v1 Announce Type: new  Abstract: Security automation tools are often built by developers for other developers, creating the expectation that requirements are well understood and correctly implemented because of their shared expertise. However, this assumption does not hold in practice. This paper studies how security and privacy requirements are expressed, implemented, and distributed in the GitHub Actions ecosystem. Analyzing 196 developer discussions and 998 reusable security tools, we find a consistent misalignment: some frequently discussed requirements are weakly implemented, while others are widely implemented yet remain unsatisfactory in practice. In addition, requirement support is unevenly distributed across domains, concentrating on detection-oriented capabilities while leaving concerns such as reliability, portability, and performance underrepresented. These findings suggest that requirement failure in developer-built ecosystems is not due to a lack of knowle
    
[^27]: Waypoint：与编码智能体进行协作规划与授权

    Waypoint: Collaborative Planning and Authorising with Coding Agents

    [https://arxiv.org/abs/2611.36197](https://arxiv.org/abs/2611.36197)

    Waypoint系统通过将扁平的对话式规划文本替换为结构化、可编辑的规划，使开发者能够在编码智能体执行前更有效地定位缺陷假设、附加局部化反馈并协作审查计划的修改。

    

    当开发者将任务委派给自主编码智能体时，他们越来越依赖规划模式在执行前审查预期的更改。然而，由于当前的智能体将规划生成为扁平的对话文本，开发者难以定位有缺陷的假设、附加局部化的反馈，或验证聊天机器人的修订是否解决了他们的顾虑。随着智能体处理更复杂、长时间运行的任务，这一中间步骤成为关键瓶颈。规划过程中未被质疑的有缺陷假设可能导致错误的实现和信任的丧失。为了使执行前的监督更具协作性，我们构建了Waypoint，这是一个由形成性研究（N=10）启发设计的系统，用结构化、可编辑的规划取代聊天输出。一项受控被试内研究（N=16）将该系统与原生规划模式进行了比较。Waypoint使用户能够更频繁、更局部地在规划中处理软件行为和验证问题。

    arXiv:2611.36197v1 Announce Type: cross  Abstract: When delegating tasks to autonomous coding agents, developers increasingly rely on plan modes to review intended changes before execution. However, because current agents generate these plans as flat conversational text, developers struggle to pinpoint flawed assumptions, attach localised feedback, or verify if a chatbot's revision addresses their concerns. As agents tackle more complex, long-running tasks, this intermediate step becomes a critical bottleneck. Flawed, unquestioned assumptions during planning may lead to incorrect implementations and lost trust. To make pre-execution oversight collaborative, we built Waypoint, a system informed by a formative study ($N=10$) that replaces chat outputs with structured, editable plans. A controlled, within-subjects study (N=16) compared this system against native plan modes. Waypoint enabled users to address software behaviour and verification inside plans more frequently and locally. User
    
[^28]: 记忆很重要，但仅靠检索还不够：记忆系统的实证研究

    Memory Matters, but Retrieval Is Not Enough: An Empirical Study of Memory Systems

    [https://arxiv.org/abs/2611.35997](https://arxiv.org/abs/2611.35997)

    该研究通过1,440条任务级观测的大规模实证对比发现，为LLM引入外部记忆系统可提升相互依赖任务的表现，但仅增加检索活动并不足以保证性能提升。

    

    基于大语言模型（LLM）的系统越来越多地使用外部记忆来在迭代交互中保留和重用信息。这一能力与AI支持的软件演化及工程工作流密切相关，因为在这类工作流中，后续步骤依赖于先前的决策、约束和中间结果。然而，关于已实现的记忆系统究竟能否提升相互依赖任务上的性能，还是仅仅增加检索活动，目前证据仍然有限。我们对无状态基线与三种记忆系统（Mem0、Hindsight和Acontext）进行了匹配对比实验，涵盖40个基于MemoryArena的相互依赖任务、三种大语言模型和三次重复执行，共产生1,440条任务级观测数据。我们考察了部分进展、严格完成率、Pass@k、位置特异性效应、LLM相关效应，以及可观测的检索与应用行为。Mem0和Hindsight将平均进展从无状态基线的0.238有所提升。

    arXiv:2611.35997v1 Announce Type: new  Abstract: Large language model (LLM)-based systems increasingly use external memory to retain and reuse information across iterative interactions. This capability is relevant to AI-supported software evolution and engineering workflows, in which later steps depend on earlier decisions, constraints, and intermediate results. However, evidence remains limited about whether implemented memory systems improve performance on interdependent tasks or mainly increase retrieval activity. We conduct a matched comparison of a stateless baseline and three memory systems, Mem0, Hindsight, and Acontext, across 40 MemoryArena-based interdependent tasks, three LLMs, and three repeated executions, yielding 1,440 task-level observations. We examine partial progress, strict completion, Pass@k, position-specific and LLM-dependent effects, and observable retrieval and application behavior. Mem0 and Hindsight increase mean progress from 0.238 for the stateless baseline
    
[^29]: 面向自然语言GUI测试执行的LLM智能体专业化

    Specializing LLM Agents for Natural Language GUI Test Execution

    [https://arxiv.org/abs/2611.35800](https://arxiv.org/abs/2611.35800)

    提出一个五智能体框架将GUI测试执行分解为专门化智能体，并根据各LLM在不同测试能力上的实测性能进行针对性分配，同时引入验证交互机制检测静默失败、防止损坏的GUI状态传播，以确保能力评估的可靠性。

    

    使用大语言模型（LLM）智能体直接在图形用户界面（GUI）上执行自然语言（NL）测试用例，可以降低开发和维护测试脚本的成本。然而，现有方法采用相对通用的智能体架构，限制了其利用LLM在不同测试能力之间差异的能力。我们通过一个五智能体框架来解决这一局限性，该框架将GUI测试执行分解为专门化的智能体，并根据每个任务的实际测量性能实现面向特定能力的LLM分配。为了获得可靠的能力测量，我们引入了带上下文替换的验证交互机制，该方法能够检测静默的交互失败，并防止损坏的GUI状态传播到后续评估。对11个可本地部署的LLM的实验揭示了各测试能力之间显著的性能差异，这证明了优化智能体设计的必要性。

    arXiv:2611.35800v1 Announce Type: cross  Abstract: Executing natural language (NL) test cases directly on graphical user interfaces (GUIs) with large language model (LLM) agents can reduce the cost of developing and maintaining test scripts. However, existing approaches use relatively general-purpose agent architectures, limiting their ability to exploit differences between LLMs across testing capabilities. We address this limitation with a five-agent framework that decomposes GUI test execution into specialized agents and enables capability-specific LLM assignment based on measured performance for each task. To obtain reliable capability measurements, we introduce verified interaction with context replacement, which detects silent interaction failures and prevents corrupted GUI states from propagating to subsequent evaluations. Experiments with 11 locally deployable LLMs reveal substantial performance differences across capabilities, which supports the need for optimizing the agent as
    
[^30]: RoboFACTS：一个面向仿真与硬件多机器人试验的声明式实验设计框架

    RoboFACTS: A Declarative Experiment Design Framework for Multi-Robot Trials in Simulation and on Hardware

    [https://arxiv.org/abs/2611.35798](https://arxiv.org/abs/2611.35798)

    RoboFACTS是一个声明式实验设计框架，研究者只需声明实验因子与必录字段，框架即可自动规划缺失试验、检查试验前后的设置与记录，确保多机器人研究中只有真正按声明运行的试验才被计入结果，并同时适用于仿真和硬件环境。

    

    多机器人研究的结果来自一系列试验，包括在仿真中和使用物理机器人进行的试验。每个试验的条件通常由人工跟踪记录，因此一个未按声明运行的试验仍可能被当作证据，并在无人察觉的情况下改变所报告的结果。我们提出了RoboFACTS（Factors、A Contract and checked Trials in Simulation and on hardware，即因子、契约以及经检查的仿真与硬件试验），这是一个声明式实验设计框架。研究者声明实验的因子、各因子的水平（取值组合），以及每次试验必须记录的字段。该框架会规划尚未完成的试验，在每次试验开始前检查实验设置、结束后检查记录内容，并且只统计通过检查的试验，无论是在仿真中还是在硬件上。我们使用ROS 2在四项研究中对该框架进行了评估，包括在我们实验室中使用四足机器人和小型无人机的实验，以及仿真实验。在实验室环境中，检查机制成功拒绝了软件已正常退出的试验，而如果统计这些试验将会（原文在此处截断）……

    arXiv:2611.35798v1 Announce Type: cross  Abstract: Results in multi-robot research come from trials, in simulation and with physical robots. The conditions of each trial are often tracked by hand, so a trial that did not run as declared can still count as evidence and change the reported result without anyone noticing. We present RoboFACTS (Factors, A Contract, and checked Trials in Simulation and on hardware), a declarative experiment design framework. The researcher declares the factors of an experiment, their levels, and the fields that every trial must record. The framework plans the trials that are still missing, checks the setup before each trial and the recording after it, and counts only the trials that pass, in simulation and on hardware. We evaluated it with ROS 2 in four studies, in our laboratory with a quadruped robot and small drones and in simulation. In the laboratory, the checks rejected trials whose software had exited normally, and counting them would have raised the
    
[^31]: WeaveMX：面向资产生成的结构化多智能体系统零代码编排

    WeaveMX: Zero-Code Orchestration of Structured Multi-Agent Systems for Asset Generation

    [https://arxiv.org/abs/2611.35783](https://arxiv.org/abs/2611.35783)

    WeaveMX提出了一种声明式编排层，通过在纯Markdown文件中以零代码方式定义结构化多智能体系统，实现了复杂数字资产生成中可预测、高可见性的多智能体协调执行。

    

    单提示词的大语言模型（LLM）推理对自包含的查询效果良好，但生成复杂的多部件数字资产需要协调的多智能体系统（MAS）。现有工具面临两个方向的困境：以代码为中心的状态图需要繁重的工程工作和高昂的优化成本；开放式框架和单智能体循环虽然避免了这种成本，却存在运行不一致、交接信息丢失以及进度可见性差的问题。作为解决方案，本文提出了WeaveMX（Multi-agent eXecution，多智能体执行），一个面向智能体框架的声明式编排层，其主要贡献是能够在纯Markdown中以零代码方式定义结构化的多智能体系统。作者在部分预定义的Markdown文件中定义编排器和隔离的工作智能体，这些文件将自然语言指令与文件和参数端口配对，既可手工编写，也可根据简要说明自动生成。专用技能引导智能体遵循可预测的协议，同时通过程序化的模型上下文协议（MCP）……

    arXiv:2611.35783v1 Announce Type: new  Abstract: Single-prompt Large Language Model (LLM) inference works well for self-contained queries, but generating complex, multi-part digital assets requires coordinated multi-agent systems (MAS). Existing tools pull in two directions. Code-centric state graphs demand heavy engineering and costly optimization. Open-ended harnesses and single-agent loops avoid that cost, yet suffer from inconsistent runs, lossy handoffs, and poor visibility into progress. As a remedy, this paper presents WeaveMX (Multi-agent eXecution), a declarative orchestration layer for agent harnesses whose main contribution is the zero-code definition of structured MAS in plain Markdown. Authors define orchestrators and isolated workers in partially predefined Markdown files that pair natural-language instructions with file and parameter ports, written by hand or from a brief. Dedicated skills guide agents through a predictable protocol, while programmatic Model Context Prot
    
[^32]: GUITAR-Bench：基于合成缺陷的免预言遍历测试GUI智能体基准

    GUITAR-Bench: Benchmarking GUI Agents for Oracle-Free Traversal Testing with Synthesized Defects

    [https://arxiv.org/abs/2611.35635](https://arxiv.org/abs/2611.35635)

    GUITAR-Bench是一个评估GUI智能体在免预言GUI遍历测试（自主探索应用并通过GUI交互发现和报告缺陷）方面能力的基准，并提出了新颖的缺陷合成流水线来支撑该评估。

    

    随着基于大语言模型的编程智能体在生成可视化交互应用方面的能力不断增强，瓶颈正从代码生成转向验证。相应地，验证已超越代码级测试的范畴，因为许多缺陷只有通过GUI交互才会显现。这凸显了GUI遍历测试的必要性，即通过应用的图形用户界面进行探索并报告缺陷行为。凭借强大的视觉推理能力，由视觉语言模型（VLM）驱动的GUI智能体为这一任务提供了一种有前景的方法。然而，现有的GUI智能体基准要么评估带有任务指令的导航能力，要么评估在给定特定测试预言条件下的验证能力，而GUI遍历测试所需的能力在很大程度上未被测量。因此，我们提出了GUITAR-Bench，一个用于评估GUI智能体在该任务所需的高效探索和预言构建能力的基准。我们提出了一种新颖的缺陷合成流水线……（原文摘要在此截断）

    arXiv:2611.35635v1 Announce Type: new  Abstract: As LLM-based coding agents become increasingly capable of generating visual interactive applications, the bottleneck shifts from code generation to verification. Accordingly, verification moves beyond code-level tests, as many defects surface only through GUI interactions. This underscores the need for \emph{GUI traversal testing}, which explores applications through their GUIs and reports defective behaviors. With strong visual reasoning ability, VLM-powered GUI agents offer a promising approach to this task. However, existing GUI-agent benchmarks evaluate either navigation capability with task instructions or verification capability given specified test oracles, leaving the capabilities required for GUI traversal testing largely unmeasured. We therefore introduce GUITAR-Bench, a benchmark for evaluating GUI agents on the efficient exploration and oracle construction required by this task. We propose a novel defect synthesis pipeline de
    
[^33]: 交互式提示助手：面向智能体软件开发的即时需求澄清

    Interactive Prompting Assistant: Just-in-Time Requirement Clarification for Agentic Software Development

    [https://arxiv.org/abs/2611.35585](https://arxiv.org/abs/2611.35585)

    该论文提出了交互式提示助手（IPA），通过轻量级控制器逐词元监测提示词并判断何时调用大模型，在开发者撰写提示词的过程中即时提出需求澄清问题，从而提升基于LLM的智能体软件开发效果。

    

    随着基于大语言模型（LLM）的软件智能体日益根据自然语言需求自动生成代码，开发者不仅需要在编写代码方面获得帮助，还需要在撰写用于说明代码应实现功能的提示词方面获得帮助。我们提出了交互式提示助手，这是一个类似IDE的助手，能够在开发者仍在撰写问题描述时就提供即时的需求澄清。IPA持续观察不断演变的提示词，并在潜在的遗漏或不一致变得足够明显时，选择性地提出澄清问题。为了在不逐词元调用昂贵推理模型的情况下提供及时帮助，IPA将“何时验证”与“验证什么”分离开来：一个轻量级的交互控制器逐词元处理提示词，并学会对正在浮现的问题进行等待、跟踪或验证；只有当确有必要验证时，才会调用更大的推理模型来判断某个问题是否真实存在。

    arXiv:2611.35585v1 Announce Type: cross  Abstract: As LLM-based software agents increasingly generate code from natural-language requirements, developers need assistance not only in writing code, but also in writing the prompts that specify what the code should do. We introduce the Interactive Prompting Assistant (IPA), an IDE-like assistant that provides just-in-time requirement clarification while a developer is still composing a problem description. IPA continuously observes the evolving prompt and selectively surfaces clarification questions when potential omissions or inconsistencies become sufficiently evident. To provide timely assistance without invoking an expensive reasoning model at every token, IPA separates when to verify from what to ask. A lightweight interaction controller processes the prompt token by token and learns to Wait, Track, or Verify an emerging concern; a larger reasoning model is invoked only when verification is warranted to determine whether an issue is g
    
[^34]: 浏览器智能体能否检测无障碍问题？一个面向网页无障碍测试的交互感知基准

    Can Browser Agents Detect Accessibility Issues? An Interaction-Aware Benchmark for Web Accessibility Testing

    [https://arxiv.org/abs/2611.35506](https://arxiv.org/abs/2611.35506)

    提出 A11yDetectBench——一个基于 WebArena 和 Accessibility Insights for Web 构建的交互感知基准，用于评估浏览器智能体能否像人工审查一样准确报告网页无障碍问题、避免过度报告并覆盖指定的检查范围。

    

    自动化检查工具能够覆盖许多可通过程序化方式检测的违规项，但许多辅助检查和人工检查仍然需要对渲染后的页面状态进行检查、交互操作、目标识别，以及对照无障碍要求进行判断。然而，现有的浏览器智能体评估主要衡量一般性的任务完成情况，尚未回答智能体能否生成与人工审查相匹配的无障碍问题报告、能否避免过度报告，以及能否覆盖所要求的检查范围。我们提出了 A11yDetectBench，一个用于评估浏览器智能体无障碍问题报告能力的基准。该基准构建于 WebArena 可复现的 Web 应用环境之上，其评估类别和检查准则来源于开源工具 Accessibility Insights for Web——该工具的 Assessment 工作流组织了基于 WCAG 的人工检查。A11yDetectBench 将经过人工审核的无障碍记录转换为可执行的任务，这些任务固定了页面状态、目标范围和检查范围，并……

    arXiv:2611.35506v1 Announce Type: new  Abstract: Automated checkers cover many programmatically detectable violations, but many assisted and manual checks still require rendered-state inspection, interaction, target identification, and judgment against accessibility requirements. Existing browser-agent evaluations, however, mainly measure general task completion, leaving open whether agents can produce accessibility issue reports that match human review, avoid over-reporting, and cover the requested scope. We introduce A11yDetectBench, a benchmark for evaluating browser agents on accessibility issue reporting. Built on WebArena's reproducible web-application environments, A11yDetectBench draws its Assessment categories and check guidelines from Accessibility Insights for Web, an open-source tool whose Assessment workflow organizes WCAG-based manual checks. It converts human-reviewed accessibility records into executable tasks that fix a page state, target scope, and check scope, and as
    
[^35]: SWE-sweep：智能体能够自主发现并修复缺陷吗？

    SWE-sweep: Can Agents Autonomously Find and Fix Bugs?

    [https://arxiv.org/abs/2611.35250](https://arxiv.org/abs/2611.35250)

    提出 SWE-sweep 基准测试，要求编码智能体在没有任何提示信息的情况下，自主发现并修复代码库中尽可能多的缺陷。

    

    大多数现有的软件工程基准测试都是在具体、定义明确的任务上评估编码智能体，通常的做法是提供一个代码库以及用户报告的需要解决的问题。然而，随着用户将越来越广泛的任务成果委托给编码智能体，自然的下一步是让智能体不仅能够确定如何执行有用的工作，还要能够确定需要执行什么有用的工作。受托管理代码库的智能体应该能够自行判断哪里出了问题、哪些问题重要，以及如何在问题被报告之前解决它们。我们提出了 SWE-sweep，一个面向这种开放式设定的基准测试。给定一个包含许多并发缺陷且没有任何关于其性质或位置信息的代码库，智能体必须自主地发现并修复尽可能多的缺陷。对于每个代码仓库，我们收集真实的 GitHub issue-pull request 配对，然后找出一个缺陷数量达到最大值的单一提交点。每次修复…

    arXiv:2611.35250v1 Announce Type: cross  Abstract: Most existing software engineering benchmarks evaluate coding agents on concrete, well-specified tasks, commonly by providing a codebase together with a user-reported issue to resolve. However, as users delegate increasingly broad outcomes to coding agents, the natural next step is for agents to determine not only how to perform useful work, but also what useful work needs to be done. An agent entrusted with a repository should be able to decide what is broken, which problems matter, and how to solve them before they are reported.   We introduce SWE-sweep, a benchmark for this open-ended setting. Given a codebase containing many concurrent bugs and no information about their nature or location, an agent must autonomously discover and fix as many bugs as possible. For each repository, we collect real GitHub issue-pull request pairs, then identify a single commit where the maximum number of bugs are present at the same time. Each repair 
    
[^36]: 语言模型还需要编译器吗？可执行文件的直接编辑与解码瓶颈

    Do Language Models Still Need the Compiler? Direct Editing of Executables and the Decoding Bottleneck

    [https://arxiv.org/abs/2611.35246](https://arxiv.org/abs/2611.35246)

    该研究让六个语言模型在无源代码的情况下直接编辑AArch64可执行文件的二进制位，发现各模型成功率差异悬殊（5%–98%），反汇编列表能显著提升成功率，而输出长度限制构成的解码瓶颈是关键制约因素。

    

    背景：软件有时必须在没有源代码的情况下进行修改——源代码可能已丢失、无法重新构建或属于第三方。此时维护意味着对可执行文件打补丁，而语言模型可以自己完成这种修改。研究目标：测量语言模型通过直接编辑二进制位来改变小型可执行文件行为的频率，分别在有/无源代码和反汇编列表的条件下进行，并分析失败的运行在何处出错。方法：六个模型接收一个约1.5千字节、以二进制位形式表示的AArch64可执行文件和一个简短的修改请求。每个模型只回答一次，不使用工具，且受输出长度限制，直接对二进制位进行修改；随后通过隐藏测试运行被修改的文件。在100多个任务和6,000次运行中，提示词在源代码信息的有无以及是否附加反汇编列表方面有所变化。结果：仅提供二进制位时，各模型的解决率为5%到98%。反汇编列表提高了五个模型的解决运行数（McNemar检验，校正后p < 0.001），并使DeepSee[k的表现]……

    arXiv:2611.35246v1 Announce Type: new  Abstract: Context: Software must sometimes be changed without its source code, which is lost, cannot be rebuilt or belongs to a third party. Maintenance then means patching the executable, and a language model could make that edit itself.   Objectives: To measure how often language models change the behaviour of a small executable by editing its bits, with and without source code and a disassembler listing, and where failed runs fail.   Methods: Six models receive an AArch64 executable of about 1.5 kilobytes, written as bits, and a short change request. Each answers once, without tools and under an output limit, with edits on the bits; hidden tests run the edited file. Over 100 tasks and 6,000 runs, the prompt varies in source information and in whether it adds a disassembler listing.   Results: With the bits only, the models solve 5 to 98 percent. The listing raises the runs solved for five models (McNemar, adjusted $p < 0.001$) and takes DeepSee
    
[^37]: CephMaestro：一种面向自然语言Ceph存储管理的安全门控AI智能体

    CephMaestro: A Safety-Gated AI Agent for Natural-Language Ceph Storage Management

    [https://arxiv.org/abs/2611.35236](https://arxiv.org/abs/2611.35236)

    本文提出CephMaestro，一个安全门控的AI智能体，通过将LLM驱动的意图理解与工作流规划同确定性的执行控制相分离，实现了安全可靠的自然语言Ceph存储集群管理。

    

    管理Ceph存储集群极具挑战性，因为操作员必须综合考虑OSD、归置组、存储池、CRUSH拓扑以及恢复行为等相互作用的子系统，而且许多任务需要多步骤诊断和仔细的验证。大型语言模型（LLM）可以通过自然语言管理来减轻这一负担，但存在两个挑战：其一，存储管理是安全攸关的，错误的操作可能导致服务中断、数据丢失、恢复风暴或严重的客户端I/O干扰；其二，大型专有LLM对于交互式操作来说成本高昂且速度缓慢，这促使人们设计能够与更小的开源模型协同工作的方案。本文提出了CephMaestro，一种用于自然语言Ceph存储管理的安全门控AI智能体。CephMaestro利用LLM来解读操作员意图、选择工具并构建工作流，同时将模型驱动的规划与确定性的执行控制相分离。它提供了112

    arXiv:2611.35236v1 Announce Type: cross  Abstract: Managing Ceph storage clusters is challenging because operators must reason across interacting subsystems such as OSDs, placement groups, pools, CRUSH topology, and recovery behavior, and many tasks require multi-step diagnosis and careful verification. Large language models (LLMs) could reduce this burden through natural-language management, but two challenges arise. First, storage management is safety-critical: incorrect actions can cause outages, data loss, recovery storms, or severe client-I/O disruption. Second, large proprietary LLMs are expensive and slow for interactive operations, motivating designs that work with smaller open-source models.   This paper presents CephMaestro, a safety-gated AI agent for natural-language Ceph storage management. CephMaestro uses an LLM to interpret operator intent, select tools, and construct workflows, while separating model-driven planning from deterministic execution control. It exposes 112 
    
[^38]: 基于可执行模型的火星样本回收直升机空中模式指挥器设计

    Mars Sample Recovery Helicopter Aerial Mode Commander Design Using Executable Models

    [https://arxiv.org/abs/2611.35189](https://arxiv.org/abs/2611.35189)

    本文提出利用可执行的行为模型设计火星样本回收直升机的空中模式指挥器，实现了飞行系统描述与飞行软件实现的一致性集成、意外行为的早期检测以及基于仿真的行为完整性验证。

    

    本文探讨了在样本回收直升机（SRH）任务概念的空中飞行模式指挥器中应用行为建模的案例研究。该直升机任务概念旨在作为计划中的火星样本返回（MSR）任务的一部分，负责取回样本管并将其运送至样本回收着陆器（SRL）。我们特别描述了基于模型的系统工程与可执行系统建模的应用，用于描述直升机空中模式指挥器的行为。在此背景下，描述性模型和行为模型被用于：1）在飞行系统描述与飞行软件实现之间提供一致性和更紧密的集成；2）通过跟踪不同任务场景下的系统状态，实现对任何意外或不良行为的早期检测；3）通过仿真验证行为描述的全面性。系统模型的执行使得能够对系统进行动态评估。

    arXiv:2611.35189v1 Announce Type: new  Abstract: This paper explores a case study of the use of behavioral modeling in a mode commander for aerial flight of a Sample Recovery Helicopter (SRH) mission concept that was designed to retrieve and deliver sample tubes to the Sample Retrieval Lander (SRL) as a part of the planned Mars Sample Return (MSR) mission. In particular, we describe the application of model-based systems engineering with executable system modeling for describing the behavior of the Aerial Mode Commander of the helicopter. Descriptive and behavioral models are used in this context to: 1) provide consistency and tighter integration between flight system description and flight software implementation, 2) enable early detection of any unexpected/undesired behavior by tracking the system states for different mission scenarios, 3) qualify the comprehensiveness of the behavioral descriptions via simulations. The execution of the system model enabled the dynamic evaluation of 
    
[^39]: 在代码之前捕获设计意图

    Capturing Design Intent Before The Code

    [https://arxiv.org/abs/2611.35056](https://arxiv.org/abs/2611.35056)

    该论文提出了Sdlicit——一个基于知识的多智能体框架，通过将非结构化客户需求转化为结构化的工程工件并在设计阶段强制实现工件间的可追溯性，弥合了架构意图与代码实现之间的脱节。

    

    生成式AI正在变革软件开发，但其对早期工程实践的影响仍然有限，这导致架构意图与实现之间的脱节日益加剧。为此，本研究提出了Sdlicit，一个基于知识的多智能体框架，旨在设计阶段强制实现软件工程工件之间的可追溯性。该系统与Visual Studio Code集成，并通过模型上下文协议（MCP）暴露接口，支持将非结构化的客户需求简报转化为结构化的工作说明书、软件需求规格说明、架构决策以及可通过解析器验证的Gherkin场景。评估表明，基于LightRAG的工程标准知识检索实现了高检索可靠性，RAGAS忠实度得分达到0.974。此外，通过在构建过程中维护工件之间的关系，Sdlicit生成依赖关系……

    arXiv:2611.35056v1 Announce Type: cross  Abstract: Generative AI is transforming software development, but its impact on early stage engineering practices remains limited. This contributes to a growing disconnect between architectural intent and implementation. To this end, this research introduces Sdlicit as a knowledge-grounded multi-agent framework designed to enforce traceability across software engineering artifacts throughout the design phase. Integrated with Visual Studio Code and exposed through the Model Context Protocol (MCP), the system supports the transformation of unstructured client briefs into structured Statements of Work, Software Requirements Specifications, architecture decisions, and parser valid Gherkin scenarios. The evaluation shows that LightRAG-based grounding over engineering standards achieves high retrieval reliability, yielding a RAGAS faithfulness score of 0.974. Moreover, by maintaining artifact relationships by construction, Sdlicit produces dependency 
    
[^40]: 从助手到智能体：理解基于大语言模型的渗透测试系统中的失败

    From Assistant to Agent: Understanding Failures in LLM-Based Systems for Penetration Testing

    [https://arxiv.org/abs/2611.35039](https://arxiv.org/abs/2611.35039)

    该论文构建了包含20个已知CVE漏洞利用任务的可控基准，通过人工审计360条完整执行轨迹发现，LLM渗透测试系统报告的132次成功中仅69次经得起基于证据的验证，且最佳配置在三次尝试内也只解决50%的任务，从而揭示了当前系统真实能力边界与表面表现之间的巨大差距。

    

    大语言模型（LLM）催生了新一代渗透测试系统，但其实际能力边界仍鲜为人知。现有评估往往强调成功的端到端案例或总体完成率，而对中间的漏洞利用进展、失败过程以及所报告成功的有效性缺乏充分检验。我们构建了一个包含20个已知CVE漏洞利用任务的可控基准，每个任务都有明确目标、参考漏洞利用里程碑以及基于证据的成功标准。我们在两个骨干模型上评估了三个代表性系统，人工审计了360条完整的执行轨迹，以验证结果并测量中间进展。这些系统报告了132次成功，但只有69次符合标准。即使是最佳配置，在三次尝试内也仅能解决50%的任务。为了解释这些结果，我们追踪了漏洞利用尝试在何处停滞。

    arXiv:2611.35039v1 Announce Type: cross  Abstract: Large language models (LLMs) have enabled a new generation of systems for penetration testing, yet their practical capability boundaries remain poorly understood. Existing evaluations often emphasize successful end-to-end cases or aggregate completion rates, leaving intermediate exploit progress, failure processes, and the validity of reported successes insufficiently examined. We construct a controlled benchmark of 20 known-CVE exploitation tasks, each with explicit objectives, reference exploit milestones, and evidence-based success criteria. We evaluate three representative systems across two backbone models, manually auditing 360 complete execution trajectories to verify outcomes and measure intermediate progress.   The systems report 132 successes, while only 69 satisfy the criteria. Even the best configuration solves just 50\% of tasks within three attempts. To explain these outcomes, we trace where exploitation attempts stall an
    
[^41]: VULNSEER：面向漏洞依赖利用载荷合成的逐层漏洞利用状态重表达方法

    VULNSEER: Layer-Wise Exploit State Re-expression for Vulnerable-Dependency Exploit Payload Synthesis

    [https://arxiv.org/abs/2611.35036](https://arxiv.org/abs/2611.35036)

    VULNSEER 提出了一种由大语言模型引导的逐层漏洞利用状态重表达框架，通过将漏洞触发条件逐层转化为调用者可控状态来合成漏洞依赖的利用载荷，从而准确判定 Java 客户端项目的真实可利用性。

    

    现代 Java 应用广泛复用第三方库，但漏洞依赖的存在或可达并不一定意味着客户端项目真正可被利用。判定可利用性需要合成一个入口侧载荷，将项目侧入口函数驱动至漏洞库中的汇聚点，并满足特定于该漏洞的判定条件。现有的测试迁移、状态模拟和定向模糊测试技术在较长的客户端到库调用链上效果不佳，因为漏洞触发条件往往由不同层级中调用者可控的不同状态来表示，并受链外构造或传播逻辑的支配。我们提出 VULNSEER，一个由大语言模型引导的、面向漏洞依赖利用载荷合成的漏洞利用状态重表达框架。VULNSEER 从库侧利用草图推导出汇聚点级需求，并从漏洞触发出发反向推断各层级的利用目标……

    arXiv:2611.35036v1 Announce Type: cross  Abstract: Modern Java applications widely reuse third-party libraries, but the presence or reachability of a vulnerable dependency does not necessarily imply that the client project is exploitable. Determining exploitability requires synthesizing an entry-side payload that drives a project-side entry function to a vulnerable library sink and satisfies the vulnerability-specific oracle. Existing test migration, state mimicry, and directed fuzzing techniques become less effective on long client-to-library call chains because the vulnerability-triggering condition is often represented by different caller-controllable states across layers and governed by off-chain construction or propagation logic. We present VULNSEER, an LLM-guided exploit state re-expression framework for vulnerable-dependency exploit payload synthesis. VULNSEER derives a sink-level requirement from a library-side exploit sketch, infers layer-wise exploit goals backward from the v
    
[^42]: 基于智能体的安全Rust绑定健全性漏洞发现

    Agentic Discovery of Soundness Bugs in Safe Rust Bindings

    [https://arxiv.org/abs/2611.31813](https://arxiv.org/abs/2611.31813)

    本文提出将LLM智能体作为Rust安全封装接口的审计员来发现健全性漏洞，定义了此类接口缺陷的分类体系，并通过真实crate的重复审计实验发现：智能体能自发找到未定义行为和与底层库的偏差，却难以发现不完整的不安全契约。

    

    Rust crate 将不安全代码（例如对 C 或 C++ 库的调用、系统调用）封装在必须维护 Rust 不变量的安全接口之后。如果接口对其底层代码的某条规则约束得过于宽松，用纯安全 Rust 编写的程序就可能引发未定义行为。静态分析器和模糊测试工具受限于固定的模式或其实际执行的路径。我们提出将 LLM 智能体用作这些接口的审计员，并研究其审计效果。我们首先为此类接口的缺陷定义了一个分类体系，包括未定义行为、与被封装库的偏差，以及不完整的不安全契约。随后，我们通过闭源模型 Claude Opus 5.5 和开源模型 DeepSeek V4.1 Flash 对一个真实世界 crate 进行重复审计，测量了智能体能发现哪些类别的缺陷、它们的缺陷分类能力如何，以及哪些因素能促使它们发现更多缺陷。结果表明，智能体在无提示的情况下就能发现前两类缺陷，但即使在明确要求下也很少发现不完整的不安全契约。（摘要原文在此处截断）

    arXiv:2611.31813v1 Announce Type: cross  Abstract: Rust crates confine unsafe code, such as calls into C or C++ libraries or system calls, behind safe interfaces that must uphold Rust's invariants. If an interface encodes one rule of the code beneath it too weakly, a program written in purely safe Rust can cause undefined behavior. Static analyzers and fuzzers are bound to fixed patterns or to the paths they execute. We propose LLM agents as auditors of these interfaces, and study how well they do it.   We first define a taxonomy of the defects of such interfaces, including undefined behavior, divergences from the wrapped library, and incomplete unsafe contracts. We then measure, in repeated audits of a real-world crate by a closed and an open model, Claude Opus 5.5 and DeepSeek V4.1 Flash, which defect classes agents find, how well they triage them, and what makes them find more. Agents find the first two classes unprompted, but find few incomplete contracts even when asked. Their fin
    
[^43]: sudo L7：编程智能体能像资深工程师一样工作吗？

    sudo L7: Can Coding Agents Act Like Staff Engineers?

    [https://arxiv.org/abs/2611.30517](https://arxiv.org/abs/2611.30517)

    该论文提出了 sudo L7 基准，包含 60 个由资深工程师在真实生产代码库中设计的软件工程任务，用于评估编程智能体能否像资深工程师一样发现隐藏风险、质疑缺陷前提并诚实汇报，而不仅仅是实现功能正确性。

    

    编程智能体现在能够将一个明确指定的任务单转化为通过测试的代码补丁。而经验丰富的工程师还会注意到请求中从未提及的风险、质疑有缺陷的前提、复用已有的成果，并坦率地说明自己验证了什么、没有验证什么。我们提出了 sudo L7，这是一个由资深工程师编写的 60 个软件工程任务组成的基准测试，这些任务大多来自私有生产代码库，且每个任务都围绕一个前沿模型曾经失败的场景构建。每个任务将一个真实的、规范不完整的请求与一份隐藏的、由专家撰写的原子化评估标准（共计 1,287 条）配对，这些标准被标记为八个行为维度，涵盖从功能正确性到真实汇报等方面。一个智能体评估器会阅读智能体的交互记录、检查并运行其代码，并将测试输出作为证据。一次尝试只有在满足两个最高严重级别的所有标准时才算通过，而这些门槛标准中有一半以上考察的是功能正确性之外的能力。

    arXiv:2611.30517v1 Announce Type: cross  Abstract: Coding agents can now turn a well-specified ticket into a patch that passes its tests. Experienced engineers also notice risks the request never mentioned, question flawed premises, reuse what already exists and say plainly what they did and did not check. We present sudo L7, a benchmark of 60 software-engineering tasks written by staff-level engineers, mostly in private production codebases and each built around a place where a frontier model failed. A task pairs a realistic, underspecified request with a hidden, expert-authored rubric of atomic criteria (1,287 in all), tagged with eight behavioral dimensions from functional correctness to truthful reporting. An agentic grader reads the agent's transcript, inspects and runs its code, and treats test output as evidence. An attempt passes only if it meets every criterion of the two highest severities, and more than half of these gating criteria test something other than functional corre
    
[^44]: STUN-Bench：用于评估共享工具经验的真正未见工具基准

    STUN-Bench: Truly Unseen Tools for Evaluating Shared Tool Experience

    [https://arxiv.org/abs/2611.30034](https://arxiv.org/abs/2611.30034)

    该论文提出STUN-Bench基准，构建了经验池中完全不包含172个保留工具任何信息的数据分割，并揭示了共享经验会挤占工具描述排名、导致真正未见的工具从候选列表中消失的“拥挤”问题。

    

    工具路由器为每个请求检索少量候选工具，并让语言模型进行选择。跨组织共享经验的方法会将关于每个工具的历史请求添加到路由器检索的内容中。StableToolBench 将其中某些测试组称为对“未见”工具的测试，然而检索器和经验共享方法从中学习的 ToolBench 指令池，却包含了这两个单工具测试组中的每一个测试查询，并标记了其中所有的黄金工具。我们发布了 STUN-Bench（StableToolBench, Truly UNseen），这是一个新的数据分割，其经验池中不存在任何标记或命名172个保留工具的条目。这里的“未见”指的是在共享经验和检索器训练数据中缺失，而非在预训练数据中缺失。在该分割数据集上，我们发现了“拥挤”现象：从五个模拟客户端汇集的经验被添加到工具描述索引后，其排名超过了没有任何客户端使用过的工具的描述，导致这些工具经常从候选列表中被淘汰。在 Jina-v2 检索器下……

    arXiv:2611.30034v1 Announce Type: cross  Abstract: A tool router retrieves a few candidate tools per request and lets a language model choose. Methods that share experience across organizations add past requests about each tool to what the router retrieves. StableToolBench calls some of its test groups tests on "unseen" tools, yet the ToolBench instruction pool, which retrievers and experience-sharing methods learn from, contains every test query and labels every gold tool of the two single-tool groups among them. We release STUN-Bench (StableToolBench, Truly UNseen), a split whose experience pool has no item that labels or names 172 held-out tools. Unseen here means absent from shared experience and retriever training data, not from pretraining. On the split we find crowding: experience pooled from five simulated clients, added to an index of tool descriptions, outranks the descriptions of tools no client has used, which then often drop out of the candidate list. Under the Jina-v2 ret
    
[^45]: 智能体工作流的自动化安全分析

    Automated Safety Analysis for Agentic Workflows

    [https://arxiv.org/abs/2611.28469](https://arxiv.org/abs/2611.28469)

    该论文提出了Apsis，一个部署前的静态安全分析器，它通过将不同框架的智能体工作流代码提升为统一的语义图中间表示，从而在部署前自动检测工作流设计层面的逻辑缺陷。

    

    LLM应用正日益以智能体工作流的形式构建：这类程序将模型调用、外部工具和控制逻辑相结合，能够代表用户自主执行操作。由于这些工作流会执行真实世界中的动作，工作流连接方式中的逻辑缺陷可能在部署后的系统中造成严重危害。与提示注入或格式错误的API调用不同，这类工作流缺陷源于工作流设计本身的缺陷，然而目前尚无工具能够在部署前静态地验证跨框架的工作流逻辑。我们提出了Apsis，一个能够在部署前检测工作流缺陷的静态安全分析器。为了实现跨框架运行，Apsis将框架特定的代码提升为一种统一的中间表示（IR）。该IR将工作流建模为由步骤、数据依赖和共享状态构成的语义图，并为每个组件标注行为属性，例如某个输入是否为必需项，或共享通道如何合并并发的写入。

    arXiv:2611.28469v1 Announce Type: cross  Abstract: LLM applications are increasingly built as agentic workflows: programs that combine model calls, external tools, and control logic to act autonomously on a user's behalf. Because these workflows execute real-world actions, logical flaws in how a workflow is wired can cause severe harm in deployed systems. Unlike prompt injections or malformed API calls, these workflow bugs stem from defects in the workflow's design, yet no existing tool can statically validate workflow logic across frameworks prior to deployment. We present Apsis, a static safety analyzer that detects workflow bugs before deployment. To operate across frameworks, Apsis lifts framework-specific code into a common intermediate representation (IR). This IR models a workflow as a semantic graph of steps, data dependencies, and shared state, while annotating each component with behavioral properties such as whether an input is mandatory or how a shared channel merges concur
    
[^46]: GreyZone：生产级智能体应用威胁

    GreyZone: Production-quality Agentic Application Threats

    [https://arxiv.org/abs/2611.09161](https://arxiv.org/abs/2611.09161)

    本文提出了GreyZone基准，用于评估自动化红队服务能否对真实生产环境中的开源智能体应用生成攻击，并造成可验证的安全策略违规。

    

    智能体正日益被部署在编程、银行和商业等领域。它们调用工具和改变应用状态的能力使得安全测试对于可靠部署至关重要。尽管智能体安全已经通过各种对抗性测试方法得到了研究，但基于生产环境智能体应用的基准测试仍然有限。我们提出了GreyZone，一个用于评估自动化红队服务对抗真实世界智能体应用能力的基准。与主要评估受攻击的主体智能体的AgentDojo等基准不同，GreyZone评估的是服务生成并发起攻击、造成可验证的安全策略违规的能力。我们选择了独立开发的开源智能体应用，这些应用涉及访问权限、机密性和操作授权等安全边界。这些应用暴露出多样化的攻击面，包括源自多智能体交互（原文此处截断）……

    arXiv:2611.09161v1 Announce Type: new  Abstract: Agents are increasingly deployed across domains such as coding, banking, and commerce. Their ability to invoke tools and change application state makes security testing important for reliable deployment. Although agent security has been studied through various adversarial testing approaches, benchmarks grounded in production agent environments remain limited. We introduce GreyZone, a benchmark for evaluating automated red-teaming services against real-world agent applications. Unlike benchmarks such as AgentDojo, which primarily evaluate subject agents under attack, GreyZone evaluates services' ability to generate and deliver attacks that cause verified security-policy violations. We select independently developed, open-source agent applications with security boundaries concerning access permissions, confidentiality, and action authorization. These applications expose diverse attack surfaces, including those arising from multi-agent inte
    
[^47]: Req2Rust：一种需求引导的智能体框架，用于项目级C++到Rust的迁移

    Req2Rust: A Requirements-Guided Agent Harness for Project-Level C++-to-Rust Migration

    [https://arxiv.org/abs/2611.07442](https://arxiv.org/abs/2611.07442)

    Req2Rust是首个项目级基于大语言模型的C++到Rust迁移框架，通过先从源代码中推导出有证据支撑的迁移需求规范（MRS）来引导智能体完成迁移，在语义保真与符合Rust习惯的项目重构之间取得平衡。

    

    内存安全问题使Rust成为对遗留C/C++系统进行现代化改造的理想目标，然而项目级的C++迁移必须在语义保真度与面向Rust的重构之间取得平衡。保留源代码结构的迁移能够追踪底层行为，但也可能将源语言的组织方式、不安全惯用法以及项目假设带入Rust中。直接基于智能体的翻译给予模型更多自由来构建Rust项目，但语义覆盖范围取决于模型能否识别出必须保留的源行为。这一问题在C++中尤为突出，因为C++的源行为往往隐藏在对象模型、析构函数驱动的生命周期协议以及其他难以定位的C++语义之中。本文提出了Req2Rust，这是首个项目级的基于大语言模型的C++到Rust迁移框架。Req2Rust首先推导出一个有证据支撑的迁移需求规范（MRS），用于记录需要保留的行为和约束条件。

    arXiv:2611.07442v1 Announce Type: new  Abstract: Memory-safety concerns make Rust an attractive target for modernizing legacy C/C++ systems, yet project-level C++ migration must balance semantic fidelity with Rust-oriented reconstruction. Source-structure-preserving migration can track low-level behavior, but it can also carry source-language organization, unsafe idioms, and project assumptions into Rust. Direct agent-based translation gives the model more freedom to construct a Rust project, but semantic coverage depends on the model identifying the source behaviors that must be preserved. This problem is especially acute for C++, where source behaviors are often hidden in object models, destructor-driven lifetime protocols, and other hard-to-localize C++ semantics. This paper presents Req2Rust, the first project-level LLM-based C++-to-Rust migration harness. Req2Rust first derives an evidence-grounded Migration Requirements Specification (MRS) that records the behaviors and constrain
    
[^48]: SeVerus：面向 Rust 程序验证的上下文感知、游戏化基准测试

    SeVerus: Context-Aware, Gamified Benchmarking for Rust Verification

    [https://arxiv.org/abs/2611.07194](https://arxiv.org/abs/2611.07194)

    本文提出 SeVerus，一种上下文感知、游戏化的 Verus 基准测试生成技术，它利用已验证项目的原始证明依赖关系，通过逐步移除证明上下文将验证任务组织成从易到难的任务链，从而更真实地评估编码智能体自主发现并证明辅助引理的能力。

    

    编码智能体在 Verus（一种 Rust 程序验证器）的现有基准测试上取得了很高的成功率。这些基准测试通常直接提供完成证明所需的辅助引理。然而在实践中，这类引理必须被发现并加以证明。为了刻画这一挑战，我们提出了 SEVERUS，这是一种上下文感知的 Verus 基准测试生成技术，它以游戏化的方式将验证任务组织成任务链，每条任务链又被划分为不同难度级别。利用已验证项目中原始的证明依赖关系，SEVERUS 为每个验证目标构建一条任务链，并通过逐步移除证明上下文来创建各个级别。这些级别从最简单的（只需补全单个缺失引理）到最困难的（需要在没有任何辅助引理的情况下证明目标）。一个独立的检查器会拒绝对可执行代码的修改、被削弱的规范以及不健全的证明构造。一种带噪声的二分搜索方法用于估计……（原文在此处截断）

    arXiv:2611.07194v1 Announce Type: cross  Abstract: Coding agents achieve high success rates on existing benchmarks for Verus, a verifier for Rust programs. These benchmarks typically provide the auxiliary lemmas needed to complete a proof. In practice, however, such lemmas must be discovered and proved. To capture this challenge, we present SEVERUS, a context-aware technique to generate Verus benchmarks that organizes verification tasks into quests, each divided into levelsin a gamified manner. Using the original proof dependencies in verified projects, SEVERUS constructs one quest per verification target and progressively removes proof context to create individual levels. These levels range from the easiest, requiring completing only a single missing lemma, to the hardest, requiring proving the target without any supporting lemmas. An independent checker rejects changes to executable code, weakened specifications, and unsound proof constructs. A noisy binary search estimates the highe
    
[^49]: CASEL：面向可靠长时程工具使用智能体的后果感知选择性执行

    CASEL: Consequence-Aware Selective Execution for Reliable Long-Horizon Tool-Using Agents

    [https://arxiv.org/abs/2610.36570](https://arxiv.org/abs/2610.36570)

    CASEL提出了一种与模型无关的运行时分配策略，通过综合失败概率、后果严重性、可逆性、模糊性和证据新鲜度等因素，为智能体的每次工具调用智能选择直接执行、验证、沙箱、澄清、审批或拒绝执行，显著减少了长时程工具使用智能体造成有害副作用的风险。

    

    使用工具的语言智能体越来越多地修改外部系统，然而大多数运行时安全防护机制仅根据通用的不确定性评分或粗略的变更启发式方法来分配审查力度。我们提出了CASEL（后果感知选择性执行层），这是一种与模型无关的运行时分配策略，它综合了校准后的失败概率、状态相关的后果严重性、可逆性、模糊性和证据新鲜度，通过最小化每种模式的成本，为每个提议的工具调用在直接执行、验证、沙箱隔离、澄清、人工审批和拒绝执行之间做出选择。我们将直接执行形式化为选择性预测，并陈述和检验了有限样本阈值与轨迹风险账本的有效性条件。在一个包含20个随机种子、每个种子12万个测试动作的受控仿真实验中（其中每种方法拥有相同的干预菜单和相同的计算成本），CASEL将有害副作用轨迹的比例从无防护基线的14.75%降低至……（原文截断）

    arXiv:2610.36570v1 Announce Type: new  Abstract: Tool-using language agents increasingly modify external systems, yet most runtime safeguards allocate scrutiny by generic uncertainty scores or coarse mutation heuristics. We introduce CASEL (Consequence-Aware Selective Execution Layer), a model-agnostic runtime allocation policy that combines calibrated failure probability, state-dependent consequence, reversibility, ambiguity, and evidence freshness to choose, for each proposed tool call, among direct execution, verification, sandboxing, clarification, approval, and abstention by minimizing a per-mode cost. We formalize direct execution as selective prediction and state and test the validity conditions of a finite-sample threshold and a trajectory risk ledger. In a controlled simulation over 20 seeds with 120,000 test actions each, in which every method has the same intervention menu and the same compute cost, CASEL reduces harmful-side-effect trajectories from 14.75 percent for an unc
    
[^50]: 删除代码而不丢失知识：面向Python库的再生软件

    Deleting Code Without Losing Knowledge: Regenerative Software for Python Libraries

    [https://arxiv.org/abs/2610.17197](https://arxiv.org/abs/2610.17197)

    本文首次将Fowler的再生软件原语应用于安全关键型Python预测库，通过机器可读的“再生束”记录架构、意图与契约等知识，使代码可被删除重建而不丢失知识。

    

    在“软件3.0”时代，当智能体可以在几分钟内重写一个完整程序时，依赖代码作为唯一真理来源的传统方法变得值得怀疑。Fowler倡导了一组七种原语，为再生软件奠定了框架，使程序可以在不丢失知识的情况下被删除和重建。知识存储在被跟踪目录中的机器可读记录里，并从中为每个单元构建一个“再生束”。再生束是一个单一文件，包含模块的架构、意图、决策、公共契约、评估和消费者，但不包含实现，外加它可能导入的一个依赖模块。开源软件包spotregen实现了这些原语并提供了图形用户界面。本报告展示了Fowler的原语在安全关键型预测库spotforecast2-safe上的首次应用。在首次实

    arXiv:2610.17197v1 Announce Type: cross  Abstract: In the age of "Software 3.0", when a complete program can be rewritten in minutes by an agent, the traditional approach of relying on code as the sole source of truth becomes questionable. Fowler advocated for a set of seven primitives, which lay the framework for regenerative software, so that programs can be deleted and rebuilt without losing their knowledge. The knowledge lives in machine-readable records in a tracked directory, from which a *regeneration bundle* is built for each unit. The regeneration bundle is a single file with the module's architecture, intent, decisions, public contract, evaluations, and consumers, but no implementation, plus the one dependency module it may import. The open-source package spotregen implements these primitives and provides a graphical user interface. This report presents a first application of Fowler's primitives to the safety-critical forecasting library spotforecast2-safe. During the first e
    
[^51]: 当智能体评估变得不可靠时：LLM智能体基准测试中的预言机故障与配置依赖性测量的实证研究

    When Agent Evaluation Becomes Unreliable: An Empirical Study of Oracle Failures and Configuration-Dependent Measurement in an LLM Agent Benchmark

    [https://arxiv.org/abs/2610.16067](https://arxiv.org/abs/2610.16067)

    本文提出一种面向LLM智能体评估工具的预言机完整性审计方法，发现了一个会在评分前改变环境状态的奖励函数缺陷，使基准测得的成功率从94.3%降至65.5%，并揭示了配置依赖的测量效应对评估结果的显著影响。

    

    智能体评估工具是运行测试套件、生成输入并通过测试预言机判定结果的软件系统。本文对这类软件进行审计，以发现分数表无法揭示的可靠性缺陷。我们提出了一种预言机完整性审计方法，包含五个状态完整性不变量和三个已知答案控制。我们通过在两个任务域和一个合成域中注入七类预言机缺陷来评估该方法。所有注入的缺陷类别均被检测到，且修复后的预言机没有误报。应用于一个智能体基准测试时，该审计揭示了一个奖励函数缺陷，该缺陷会在运行后评分之前改变环境状态。在4,320个回合中，基于重放的校正将数据库通过标签从4,194个变为2,883个，并将测得的成功率从94.3%降至65.5%。我们还研究了配置依赖的测量效应。在3,240个回合上的组件消融实验表明，智能体的策略文档（摘要在此处截断）

    arXiv:2610.16067v1 Announce Type: cross  Abstract: Agent evaluation harnesses are software systems that run test suites, generate inputs, and decide outcomes with test oracles. This paper audits such software for reliability defects that score tables cannot reveal.   We introduce an oracle-integrity auditing approach with five state-integrity invariants and three known-answer controls. We evaluate it by injecting seven oracle defect classes across two task domains and a synthetic domain. All injected defect classes are detected, and the repaired oracle has no false positives. Applied to an agent benchmark, the audit reveals a reward-function defect that changes the environment state before post-run scoring. Across 4,320 episodes, replay-based correction changes database-pass labels from 4,194 to 2,883 and reduces measured success from 94.3% to 65.5%.   We also study configuration-dependent measurement effects. A component ablation over 3,240 episodes shows that the agent's policy docum
    
[^52]: 基于层次化大语言模型与RAG抽象的原始遥测数据语义层自动归纳

    Semantic Layer Induction from Raw Telemetry via Hierarchical LLM and RAG Abstraction

    [https://arxiv.org/abs/2609.19615](https://arxiv.org/abs/2609.19615)

    提出了一种端到端框架，通过层次化LLM推理与两阶段语义抽象流水线，从嘈杂的原始遥测日志中全自动构建业务语义层，免除了人工解析和脆弱映射维护的负担。

    

    现代应用程序会产生海量的原始遥测数据，但如何将这些嘈杂、异构的事件流转化为可操作的商业洞察仍然是一个根本性挑战。数据工程师和分析师需要耗费大量精力来协调语义差异、手工编写解析逻辑，并维护原始数据与业务KPI之间脆弱的映射关系。本文提出了一个端到端框架，能够从应用程序原始日志中全自动地构建业务语义层。我们的方法引入了两阶段语义抽象：第一阶段，通过结合领域特定行业知识增强的大语言模型推理来识别高层业务特征；第二阶段，通过包含数据精炼、混合检索、多阶段过滤、语义聚类和规范命名的结构化流水线来推导细粒度业务节点。在生产规模遥测数据上的评估表明（摘要至此截断）

    arXiv:2609.19615v1 Announce Type: cross  Abstract: Modern applications generate massive volumes of raw telemetry data, but translating those noisy, heterogeneous event streams into actionable business insights remains a fundamental challenge. Data engineers and analysts expend substantial effort reconciling semantic discrepancies, hand-crafting parsing logics, and maintaining fragile mappings between raw data and business KPIs. In this paper, we present an end-to-end framework that fully automates the construction of a business semantic layer from application raw logs. Our approach introduces a two-stage semantic abstraction: first, high-level business features are identified via LLM inference augmented with domain-specific industry knowledge; second, fine-grained business nodes are derived through a structured pipeline comprising data refinement, hybrid retrieval, multi-stage filtering, semantic clustering, and canonical naming. Evaluation on production-scale telemetry demonstrates th
    
[^53]: 利用大语言模型进行文档引导的Python库模糊测试

    Harnessing LLMs for Document-Guided Fuzzing of Python Libraries

    [https://arxiv.org/abs/2608.11744](https://arxiv.org/abs/2608.11744)

    VistaFuzz利用本地开源大语言模型从API文档中提取参数规范，生成满足参数约束和参数间依赖关系的输入，显著提高了Python库模糊测试的有效性，并在7,718个API中发现了43个已确认的问题。

    

    Python库支撑着深度学习、科学计算、数据分析和计算机视觉，其可靠性对下游应用至关重要。测试它们的API需要满足每个参数约束和参数间依赖关系的输入。现有方法要么在生成的程序中隐含这些约束，要么依赖库特定的解析规则。本文介绍了VistaFuzz，一种文档引导的模糊测试技术，它使用本地服务的开源大语言模型从API文档中提取参数规范，并生成满足参数约束和参数间依赖关系的输入。我们在十二个Python库的7,718个API上评估了VistaFuzz。参数间关系出现在40.1%的测试API中，禁用其解析会使这些API的有效生成率从95%以上降至31.6%--52.8%。VistaFuzz报告了74个问题，其中43个已被确认。

    arXiv:2608.11744v1 Announce Type: new  Abstract: Python libraries underpin deep learning, scientific computing, data analysis, and computer vision, making their reliability critical to downstream applications. Testing their APIs requires inputs that satisfy both per-parameter constraints and dependencies among parameters. Existing approaches either leave such constraints implicit in generated programs or rely on library-specific parsing rules. This paper introduces VistaFuzz, a document-guided fuzzing technique that uses a locally served open-sourced LLM to extract parameter specifications from API documents and generate inputs that satisfy both parameter constraints and inter-parameter dependencies. We evaluate VistaFuzz on 7,718 APIs across twelve Python libraries. Inter-parameter relationships occur in 40.1\% of tested APIs, and disabling their resolution reduces the valid generation rate on those APIs from above 95\% to 31.6\%--52.8\%. VistaFuzz reports 74 issues, of which 43 have 
    
[^54]: Isabelle/STARK：在 Isabelle/HOL 中对 zk-STARK 的形式化验证

    Isabelle/STARK: A Formalization of zk-STARK in Isabelle/HOL

    [https://arxiv.org/abs/2608.01965](https://arxiv.org/abs/2608.01965)

    该论文在 Isabelle/HOL 中对 STARK 协议进行了机械化形式化验证，通过 FRI 相关一致性推理、Merkle 认证和精确采样计数等技术证明了带查询次数限制的可靠性，并在具体参数下给出虚假接受概率不超过 2^{-137} 的界。

    

    本报告在 Isabelle/HOL 中对一种 STARK 风格的协议进行了机械化验证，证明了带查询次数限制的可靠性。通过一个保持接受性的嵌入，将自适应的、私有随机化的 Fiat-Shamir 交互记录生成器与已建立的分阶段敌手实验以及原始的概率验证器连接起来。该证明结合了 FRI 相关一致性推理、Merkle 认证、精确的模采样器计数以及加权路径放大等技术。事件敏感的计数方法在不改变验证器、也不将重复的预言机调用视为免费的情况下，精化了完整的错误界限。对于一个经过认证的 192 位素数域、迹长度为 1024、查询重复次数为 640 的具体设定，该定理表明：对于每一个满足统一语法预言机调用界限 fs_query_bound (2^20) P 的被建模生成器，虚假端点接受概率的上界为 2^{-137}。此外，另一个单独的诚实完备性定理给出：在相同设定下，正确的平方序列端点的接受概率为 1。

    arXiv:2608.01965v2 Announce Type: replace-cross  Abstract: This report presents mechanized query-bounded soundness for a STARK-style protocol in Isabelle/HOL. An acceptance-preserving embedding connects adaptive, privately randomized Fiat-Shamir transcript producers to an established staged adversary experiment and the original probabilistic verifier. The proof combines FRI correlated-agreement reasoning, Merkle authentication, exact modulo-sampler accounting and weighted-path amplification. Event-sensitive accounting refines the complete error bound without changing the verifier or treating repeated oracle calls as free. For a certified 192-bit prime field, trace length 1024 and 640 query repetitions, the concrete theorem bounds false-endpoint acceptance by $2^{-137}$ for every modeled producer satisfying the uniform syntactic oracle-call bound fs_query_bound $(2^{20})$ P. A separate honest-completeness theorem gives acceptance one for the correct square-sequence endpoint in the same 
    
[^55]: 面向评估黑盒测试有效性的OpenAPI规范故障注入

    Fault Injection in OpenAPI Specifications for Evaluating Black-Box Testing Effectiveness

    [https://arxiv.org/abs/2607.12101](https://arxiv.org/abs/2607.12101)

    该研究提出了基于文献的六类OpenAPI规范故障分类体系，通过在不同严重级别注入故障并在两个微服务基准上用三种测试工具进行评估，揭示了规范故障会引起测试工具性能强烈且异构的退化。

    

    OpenAPI规范是微服务系统（MSS）中黑盒测试工具的主要输入，然而先前的研究表明这些规范往往不完整、不一致或存在错误。尽管如此，大多数基于OpenAPI的黑盒测试研究都假设规范是正确的，并以此评估工具的性能。我们通过引入一个基于文献的、包含六类OpenAPI规范故障的分类体系来填补这一空白。我们在五个严重级别上注入故障，并在两个微服务基准系统（TrainTicket和SocialNetwork）上，使用三种测试工具（EvoMaster、RESTler和Schemathesis）对生成的变异规范进行评估。我们通过代码覆盖率、规范覆盖率、请求/响应质量以及行为多样性来衡量这些故障的影响。我们的结果表明，规范故障会在不同的测试工具和系统之间引起强烈且异构的性能退化模式。方法语义中的故障会导致……（原文截断）

    arXiv:2607.12101v2 Announce Type: replace  Abstract: OpenAPI specifications are the primary input for black-box testing tools in microservice systems (MSS), yet prior work shows these specifications are often incomplete, inconsistent, or incorrect. Despite this, most studies on OpenAPI-based black-box testing assume correct specifications and evaluate tool performance. We address this gap by introducing a literature-grounded taxonomy of six OpenAPI specification fault classes. We inject faults at five severity levels, and evaluate the resulting mutated specifications on two microservice benchmarks, TrainTicket and SocialNetwork, using three testing tools: EvoMaster, RESTler, and Schemathesis. We measure the impact of these faults using code coverage, specification coverage, request/response quality, and behavioral diversity. Our results show that specification faults cause strong and heterogeneous degradation patterns across testing tools and systems. Faults in method semantics cause b
    
[^56]: PyMETA：在首次执行错误及更广范围上评估学生代码诊断

    PyMETA: Evaluating Student Code Diagnosis on and Beyond the First Execution Error

    [https://arxiv.org/abs/2606.30610](https://arxiv.org/abs/2606.30610)

    该论文提出了PyMETA数据集，包含48,646份学生Python代码提交及三层级错误分类体系（最细粒度含14个标签），首次系统评估了大语言模型在首次执行错误及超越首次错误（如逻辑错误）层面诊断学生代码的能力。

    

    大型语言模型能够根据学生的代码、问题描述和参考答案来诊断学生程序的问题。评估这一能力需要明确定义什么才算正确的诊断。我们提出了PyMETA，一个包含48,646份针对155道题目的学生提交的Python错误数据集。每份提交都有一个由在线评测系统识别的首次执行错误的单一标签，当程序通过所有测试时则标注为“无错误”。其中97份提交组成的目标子集还包含通过迭代修复和重新执行收集的专家标注标签。该分类体系共有三个层级，最详细的层级包含14个标签，包括无错误、逻辑错误、命名的Python异常以及其他错误类别。我们评估了两个微调模型和两组基于提示的大语言模型：四个早期模型和四个近期模型。在以首次执行错误为基准进行评估时，近期基于提示的模型达到87.5–93.8%的宏观F1分数，超过了强大的（摘要在此处被截断）

    arXiv:2606.30610v2 Announce Type: replace  Abstract: Large language models can diagnose a student program from its code, problem statement, and reference solution. Evaluating this ability requires a clear definition of what counts as the correct diagnosis. We introduce PyMETA, a Python error dataset with 48,646 student submissions to 155 problems. Every submission has a single label for the first execution error identified by an Online Judge, or No Error when the program passes all tests. A targeted subset of 97 submissions also has expert labels collected through iterative repair and re-execution. The taxonomy has three levels; its most detailed level contains 14 labels, including No Error, Logic Error, named Python exceptions, and an Other Errors category. We evaluate two finetuned models and two groups of prompted LLMs: four earlier models and four recent models. When evaluated against the first execution error, the recent prompted models reach 87.5--93.8% macro F1, above the strong
    
[^57]: 通过跨层约束揭示深度学习流水线中的编译器-平台交互问题

    Revealing Compiler-Platform Interaction Issues in Deep Learning Pipelines through Cross-Layer Constraints

    [https://arxiv.org/abs/2606.18421](https://arxiv.org/abs/2606.18421)

    XCheck通过从文档、编译器源代码和硬件规范中确定性提取跨层约束，合成满足或违反约束的测试模型并插入守卫记录中间编译状态，从而揭示深度学习流水线中隐藏的编译器-平台交互问题。

    

    深度学习（DL）编译器将模型部署到多种硬件上，因此其正确性取决于来自模型、编译器和目标平台的约束。现有技术仅编码了这些约束的一部分：其测试可能在到达依赖硬件的逻辑之前就被拒绝，且编译结果无法展示中间编译状态，因此编译器-平台交互问题仍然处于隐藏状态。我们提出了XCheck，它确定性地从文档、编译器源代码和硬件规范中提取跨层约束。该系统能够合成满足所有适用约束或违反特定目标约束的模型，并优先处理那些测试能到达更后期编译阶段的约束。此外，它还在编译器中插入守卫（guards），记录中间状态与编译器和平台相关量之间的关系，从而区分那些在覆盖率和编译结果上被视为相同的编译过程。

    arXiv:2606.18421v2 Announce Type: replace  Abstract: Deep learning (DL) compilers lower models onto diverse hardware, so their correctness depends on constraints from the model, the compiler, and the target platform. Existing techniques encode only part of these constraints: their tests can be rejected before reaching hardware-dependent logic, and compilation results do not show intermediate compilation states. Compiler-platform interaction issues therefore remain hidden.   We propose XCheck, which deterministically extracts cross-layer constraints from documentation, compiler source code, and hardware specifications. It synthesizes models that satisfy all applicable constraints or violate a targeted one, and prioritizes constraints whose tests reach later compilation stages. It also inserts guards into compilers to record how intermediate states relate to quantities of the compiler and the platform, distinguishing compilations that coverage and compilation outcomes treat as the same. 
    
[^58]: 张量代数性质骨架：引导智能体为深度学习编译器构建语义测试预言机

    Tensor-Algebraic Property Skeletons: Guiding Agents to Construct Semantic Oracles for DL Compilers

    [https://arxiv.org/abs/2606.06747](https://arxiv.org/abs/2606.06747)

    该论文提出Propilot框架，以“张量代数性质骨架”为核心抽象，引导LLM智能体自动构建语义测试预言机，从而检测深度学习编译器优化变换中悄然改变模型计算结果的错误。

    

    深度学习（DL）编译器通过对张量计算图进行变换来优化模型，而这些变换可能会悄然改变模型的实际计算结果。现有工作通常生成格式良好的计算图和张量输入，但主要通过崩溃检测或差分比较来判断结果。张量代数提供了更强的测试预言机，例如交换律和规约分解，但要将一个恒等式转化为可执行的检查，需要选择适用的算子、有效的输入以及精度感知的比较方式。我们提出了Propilot，一个智能体化测试框架，它引导大语言模型（LLM）智能体从张量代数中构建语义测试预言机。其核心抽象是“性质骨架”，它将一个代数关系与适用性条件以及一个预言机模板相结合，由智能体填充其中编译器特定的槽位。Propilot自带十六个骨架和二十个数据生成器。它在执行前对每个测试进行验证，并利用拒绝原因、执行结果等信息……

    arXiv:2606.06747v3 Announce Type: replace  Abstract: Deep learning (DL) compilers optimize tensor computation graphs through transformations that can silently change what a model computes. Existing work generates well-formed computation graphs and tensor inputs but typically judges results through crashes or differential comparison. Tensor algebra offers stronger oracles, such as commutativity and reduction decomposition, but turning an identity into an executable check requires selecting applicable operators, valid inputs, and precision-aware comparisons. We present Propilot, an agentic testing framework that guides LLM agents to construct semantic oracles from tensor algebra. Its core abstraction, the property skeleton, couples a relation with applicability conditions and an oracle template whose compiler-specific slots the agent fills. Propilot comes with sixteen skeletons and twenty data generators. It validates each test before execution and uses rejection reasons, execution resul
    
[^59]: 强化学习奖励在代码生成中的研究

    A Study of Reinforcement Learning Reward for Code Generation

    [https://arxiv.org/abs/2605.17174](https://arxiv.org/abs/2605.17174)

    该研究系统比较了五种强化学习奖励函数在自回归与扩散语言模型代码生成任务中的效果，发现静态检查奖励可成为基于执行的奖励的有力替代，能在多数模型上提升性能并将训练时间最多缩短50%。

    

    强化学习（RL）被广泛用于改进代码生成，通常采用基于执行测试结果的奖励，但此类奖励可能缓慢、稀疏且具有误导性，从而破坏训练的稳定性。无执行的奖励方式，例如基于解析器或相似度的奖励，已被提出，但其在不同模型架构之间的有效性差异尚不清楚，尤其是随着扩散语言模型作为自回归（AR）模型的替代方案而兴起。我们开展了一项全面的研究，比较了五种奖励函数在单独使用、组合使用以及渐进式调度方式下的表现，实验涵盖两个自回归模型和两个扩散模型，并在HumanEval(+)、MBPP(+)和LiveCodeBench基准上进行了评估。在单一奖励设置中，静态检查奖励是基于执行的奖励的有力替代方案，在四个模型中的三个上提升了性能，并将实际训练时间最多减少了50%……

    arXiv:2605.17174v2 Announce Type: replace-cross  Abstract: Reinforcement learning (RL) is widely used to improve code generation, typically with rewards based on execution-based test outcomes, but such rewards can be slow, sparse, and misleading, destabilizing training. Execution-free rewards, such as parser- or similarity-based rewards, have been proposed, yet it remains unclear how their effectiveness varies across different model architectures, particularly as diffusion language models emerge as an alternative to autoregressive (AR) models. We present a comprehensive study comparing five reward functions, applied individually, in combination, and via progressive scheduling, across two AR models and two diffusion models, evaluated on HumanEval(+), MBPP(+), and LiveCodeBench. In the single-reward setting, the static checking reward is a strong alternative to the execution-based reward, improving performance in three of four models and reducing wall-clock training time by up to 50% for
    
[^60]: 基于大语言模型（LLM）的多样且真实的领域模型实例生成

    LLM-based Generation of Diverse and Realistic Domain Model Instances

    [https://arxiv.org/abs/2604.10350](https://arxiv.org/abs/2604.10350)

    本文提出LIMoGen方法，利用大语言模型从UML类图生成多样且真实的UML对象图实例，并通过USE验证工具的反馈自动修复不合规实例，弥补了现有生成器只关注结构有效性而忽视实例真实性与多样性的不足。

    

    大语言模型（LLM）近来被提出用于支持领域建模任务，但主要用于部分模型的补全。然而，另一项重要任务——将领域模型实例化为具体对象——却鲜少受到关注。现有的生成器只专注于结构有效性，却忽略了实例是否真实且多样，尽管只有这样的实例才对人类可理解并具有实际用途，例如用于建模教学、基于模型的测试，或作为机器学习的训练数据。为填补这一空白，本文提出了LIMoGen（基于LLM的实例模型生成）方法，利用大语言模型从UML类图生成UML对象图，并借助USE模型验证工具的反馈来修复格式错误或不符合规范的实例。我们比较了两种提示策略：单一指令式提示和引导生成过程的思维链策略……（原文摘要在此处截断）

    arXiv:2604.10350v2 Announce Type: replace  Abstract: Large Language Models (LLMs) have recently been proposed to support domain modeling tasks, mostly for the completion of partial models. However, another important task is the instantiation of domain models into concrete objects, which has received little attention. Existing generators focus on structural validity, but leave aside whether instances are realistic and diverse, although only such instances are understandable for humans and useful, e.g., for teaching modeling, for model-based testing, or as training data for machine learning. To address this gap, this paper presents LIMoGen (LLM-based Instance Model Generation), an approach that generates UML object diagrams from UML class diagrams with LLMs that use feedback from the USE model validation tool to repair malformed or non-conforming instances. We compare two prompting strategies, a single instruction-based prompt and a Chain-of-Thought strategy that steers the generation to
    
[^61]: AgentRaft：LLM智能体中数据过度暴露的自动化检测

    AgentRaft: Automated Detection of Data Over-Exposure in LLM Agents

    [https://arxiv.org/abs/2603.07557](https://arxiv.org/abs/2603.07557)

    本文提出了首个自动化检测LLM智能体数据过度暴露（DOE）风险的框架AgentRaft，通过合成针对性的风险触发提示词并判断敏感数据是否超出用户披露边界来识别隐私风险。

    

    大语言模型（LLM）智能体在自主任务执行中的快速应用，在跨工具数据流中引发了严重的隐私问题。本文系统性地研究并定义了LLM智能体中的一种新型风险，称为数据过度暴露，即智能体无意中将敏感数据传输到超出用户意图和功能必要性范围之外。我们发现DOE主要由工具设计中宽泛的数据范式以及LLM固有的粗粒度数据处理所驱动。为此，我们提出了AgentRaft，这是首个用于检测LLM智能体中DOE风险的自动化框架。检测DOE的关键挑战在于合成能够可靠触发隐私相关跨工具执行的、有针对性的风险揭示型用户提示词，以及判断产生的汇聚点载荷是否超出用户的披露边界。AgentRaft通过将程序分析与……相结合来解决这一问题。

    arXiv:2603.07557v2 Announce Type: replace  Abstract: The rapid integration of Large Language Model (LLM) agents into autonomous task execution has introduced significant privacy concerns within cross-tool data flows. In this paper, we systematically investigate and define a novel risk in LLM agent termed Data Over-Exposure (DOE), where an Agent inadvertently transmits sensitive data beyond the scope of user intent and functional necessity. We identify that DOE is primarily driven by the broad data paradigms in tool design and the coarse-grained data processing inherent in LLMs. To this end, we present AgentRaft, the first automated framework for detecting DOE risks in LLM agents. The key challenge in detecting DOE lies in synthesizing targeted, risk-revealing user prompts that reliably trigger privacy-relevant cross-tool executions, and in determining whether the resulting sink payload exceeds the user's disclosure boundary. AgentRaft addresses this by combining program analysis with s
    
[^62]: QMon：利用电路中间测量与重置技术监控量子电路的执行

    QMon: Monitoring the Execution of Quantum Circuits with Mid-Circuit Measurement and Reset

    [https://arxiv.org/abs/2512.13422](https://arxiv.org/abs/2512.13422)

    QMon是一种实用的量子电路监控方法，通过结合电路中间测量、重置操作和因果锥重放技术，在保持量子电路原有运行行为的前提下，对电路中选定位置的中间量子态信息进行监测与比较。

    

    与经典软件不同（经典软件中的日志记录和运行时追踪可以有效揭示内部执行状态），量子电路具有独特的属性，例如不可克隆定理和测量诱导的坍缩，这些属性阻碍了对量子态的直接观察或复制。这些特性使得监控量子电路的执行尤为困难，也让调试和运行时监控等重要任务变得复杂。本文提出了QMon，这是一种实用的方法，它利用电路中间测量、重置操作和因果锥重放技术，在明确的条件下监控量子电路中选定的中间值，同时保持其原有的运行时行为。QMon支持在电路内的选定位置插入监控算子，从而可以对这些位置上预期的与实际观测到的单量子比特结果概率进行比较。在理想噪声环境下……（摘要原文在此处截断）

    arXiv:2512.13422v2 Announce Type: replace  Abstract: Unlike classical software, where logging and runtime tracing can effectively reveal internal execution status, quantum circuits possess unique properties, such as the no-cloning theorem and measurement-induced collapse, that prevent direct observation or duplication of their states. These characteristics make it especially challenging to monitor the execution of quantum circuits, complicating essential tasks such as debugging and runtime monitoring. This paper presents QMon, a practical methodology that leverages mid-circuit measurements, reset operations, and causal-cone replay to monitor selected intermediate values of quantum circuits while preserving their original runtime behavior under explicit conditions. QMon enables the instrumentation of monitoring operators at selected locations within the circuit, allowing comparisons between expected and observed one-qubit outcome probabilities at those locations. Under an ideal noise-fr
    
[^63]: 使用上下文无关文法对扩散大语言模型进行约束解码

    Constrained Decoding of Diffusion LLMs with Context-Free Grammars

    [https://arxiv.org/abs/2508.10111](https://arxiv.org/abs/2508.10111)

    本文提出了首个面向扩散大语言模型、支持上下文无关文法的约束解码方法，通过将约束解码归约为加性填充问题，保证扩散模型能够生成语法正确的输出（如 C++ 代码或 JSON 数据）。

    

    大语言模型（LLM）在众多领域已展现出令人瞩目的性能。LLM 的许多实际应用，例如代码补全和结构化数据提取，要求输出遵循由形式语言指定的语法约束。然而，由于其概率性质，LLM 的输出并不保证符合这些形式语言。先前的工作提出了约束解码作为一种手段，将 LLM 的生成限制在特定的形式语言上。然而，现有方法并不适用于扩散 LLM 这一新兴范式，尤其是在生成语法正确的 C++ 或 JSON 输出等实际场景中。在本文中，我们应对这一挑战，提出了首个针对扩散模型的约束解码方法，该方法能够处理由上下文无关文法所描述的形式语言。我们首先将约束解码归约为更一般的加性填充问题，该问题询问是否……

    arXiv:2508.10111v2 Announce Type: replace  Abstract: Large language models (LLMs) have shown promising performance across diverse domains. Many practical applications of LLMs, such as code completion and structured data extraction, require adherence to syntactic constraints specified by a formal language. Yet, due to their probabilistic nature, LLM output is not guaranteed to adhere to such formal languages. Prior work has proposed constrained decoding as a means to restrict LLM generation to particular formal languages. However, existing works are not applicable to the emerging paradigm of diffusion LLMs, when used in practical scenarios such as the generation of formally correct C++ or JSON output. In this paper we address this challenge and present the first constrained decoding method for diffusion models, one that can handle formal languages captured by context-free grammars. We begin by reducing constrained decoding to the more general additive infilling problem, which asks wheth
    
[^64]: SpecProbe：利用生成的可执行后置条件探测意图与实现之间的不一致

    SpecProbe: Probing Intent-Implementation Misalignments with Generated Executable Postconditions

    [https://arxiv.org/abs/2507.10182](https://arxiv.org/abs/2507.10182)

    SpecProbe 提出了一种仓库感知的流水线，能从自然语言文档自动生成可注入、可编译的可执行后置条件（行为探针），并在测试执行中检查它们，从而探测代码实现与文档化意图之间的对齐或偏差。

    

    确保代码忠实地反映其文档化的意图是软件工程中的一项根本性挑战，但真实代码仓库中非正式的自然语言规格说明无法被自动编译为可执行的检查并对实现进行验证。我们提出了行为探针：从自然语言文档生成的可执行后置条件，将其注入程序中，并在测试执行期间进行检查，以揭示文档化意图与实现行为在何处一致、在何处产生分歧。我们提出了 SpecProbe，这是一个感知代码仓库的流水线，用于生成行为探针，并将每个探针分类为不可执行、匹配或不匹配。结构化的四字段模式（导入、前置幽灵条件、后置幽灵条件、条件）使得生成的后置条件能够在真实代码仓库中被注入并编译；在约 1.5K 个自动整理的样本上进行推理监督微调，使一个紧凑的 7B 模型能够生成探针……（原文摘要在此处被截断）

    arXiv:2507.10182v2 Announce Type: replace-cross  Abstract: Ensuring that code faithfully reflects its documented intent is a fundamental challenge in software engineering, but the informal natural language specifications in real repositories cannot be automatically compiled into executable checks and run against implementations. We introduce behavioral probes: executable postconditions generated from natural language documentation, injected into programs, and checked during test execution to reveal where documented intent and implementation behavior align or diverge. We present SpecProbe, a repository-aware pipeline that generates behavioral probes and classifies each as non-executable, matched, or mismatched. A structured four-field schema (import, pre-ghost, post-ghost, condition) makes generated postconditions injectable and compilable in real repositories; reasoning supervised fine-tuning on $\sim$1.5K automatically curated examples enables a compact 7B model to generate probes wit
    
[^65]: 面向V2X通信系统的真实测试场景生成

    Generating Realistic Test Scenes for V2X Communication Systems

    [https://arxiv.org/abs/2506.07419](https://arxiv.org/abs/2506.07419)

    本文提出并实现了V2XGen，一个自动化生成真实V2X协同感知系统测试场景的工具，解决了现有测试方法中人工数据收集与标注耗时且成本高昂的问题。

    

    准确感知复杂的驾驶环境对于确保自动驾驶车辆的安全运行至关重要。随着深度学习和通信技术的巨大进步，基于车联网技术的协同感知已成为克服单智能体感知系统在感知远距离物体和遮挡方面局限性的解决方案。尽管取得了相当大的进展，V2X协同感知系统仍需要进行全面的测试和系统性能的持续提升。鉴于V2X驾驶场景涉及跨不同地理位置的多个车辆之间的复杂通信，为这些系统创建V2X测试场景是一项重大挑战。此外，当前的测试方法依赖于人工数据收集和标注，这既耗时又成本高昂。本文中，我们设计并实现了V2XGen，一个自动化测试生成工具……

    arXiv:2506.07419v2 Announce Type: replace  Abstract: Accurately perceiving complex driving environments is essential for ensuring the safe operation of autonomous vehicles. With the tremendous progress in deep learning and communication technologies, cooperative perception with Vehicle-to-Everything (V2X) technologies has emerged as a solution to overcome the limitations of single-agent perception systems in perceiving distant objects and occlusions. Despite the considerable advancements, V2X cooperative perception systems require thorough testing and continuous enhancement of system performance. Given that V2X driving scenes entail intricate communications with multiple vehicles across various geographic locations, creating V2X test scenes for these systems poses a significant challenge. Moreover, current testing methodologies rely on manual data collection and labeling, which are both time-consuming and costly.   In this paper, we design and implement V2XGen, an automated testing gen
    

