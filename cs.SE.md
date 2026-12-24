# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [WebsiteBench: Can AI Agents Rebuild Websites Through Browser Exploration?](https://arxiv.org/abs/2612.39766) | WebsiteBench是一个由70个专家构建的全栈网站组成的新基准，用于评估AI智能体在无源代码访问的情况下仅凭浏览器探索重建网站的能力，结果显示八个前沿模型的整体测试通过率仅为7.3%–26.1%，并揭示了探索不足、未能实现观察到的行为和过早停止三种典型失败模式。 |
| [^2] | [EditRL: Adapting Coding Agents to Proprietary Code with Static Analysis and Execution Feedback](https://arxiv.org/abs/2612.39703) | EditRL 通过对真实开发者会话中挖掘的任务进行智能体强化学习，并利用代码库类型检查器（静态检查）与合成测试（动态检查）互补的奖励信号，使编程智能体适配缺乏测试的专有代码库。 |
| [^3] | [Counting Deleted Prebid.js Plugins as Gone Misreads Their Survival](https://arxiv.org/abs/2612.39680) | 该研究发现“删除即消失”的生存分析假设在 17 个项目中的 16 个里成立（移除后回归率仅 2%），但在 Prebid.js 中严重失效——近半数被删除的插件会回归，因此对该库插件存续的分析必须考虑删除后的回归现象。 |
| [^4] | [Vibe-It: Tracking AI Code Contributions and Developer Decisions across Revisions](https://arxiv.org/abs/2612.39567) | Vibe-It是一个VS Code扩展，通过重放AI代理操作记录来验证并归因代码编辑，跨修订版本追踪人机混合代码贡献与开发者决策，并在代码变更时自动标记审查过时、将失效决策排除出后续AI任务的上下文。 |
| [^5] | [How Safe Is Your Terraform Pipeline? A Study of CI/CD Gating Practices in Public GitHub Workflows](https://arxiv.org/abs/2612.39463) | 该研究首次对 127 个公开 GitHub 工作流中的 Terraform/OpenTofu CI/CD 门控实践进行大规模实证分析，发现 96.9% 的工作流绕过交互式审批、40.9% 完全缺乏人工门控，且 14.2% 属于无门控、推送触发并使用静态凭证的高风险配置，揭示了基础设施即代码流水线中普遍存在的安全隐患。 |
| [^6] | [Coding Agents Can Write Code. Can They Delete It?](https://arxiv.org/abs/2612.39207) | 该论文提出了RepoDiet——一个基于Python代码库历史清理记录构建的基准，用于评估编程智能体独立判断“该删除哪些代码”的能力，结果显示智能体虽能完成部分删除任务，但仍普遍存在过度删除甚至破坏公共API的问题。 |
| [^7] | [Judging the Work and the Measure: How Capstone Project Teams Reason with Productivity Data](https://arxiv.org/abs/2612.39115) | 该研究通过一学期的实证追踪，揭示了毕业设计团队如何结合SPACE问卷与GitHub活动数据来解读、质疑并回应多维度生产力指标，表明学生对生产力数据的理解深受项目情境和迭代经历的影响。 |
| [^8] | [It takes more than a good leader: What makes a software engineer great to lead?](https://arxiv.org/abs/2612.39078) | 该研究通过访谈21位软件工程团队领导者并进行主题分析，首次从领导者视角归纳出“优秀的被领导者”所具备的四大行为维度：对待自身工作、对待他人、应对不舒适情境以及对待业务与组织的方式。 |
| [^9] | [Answer Graders in LLM Math Reasoning Repositories](https://arxiv.org/abs/2612.39009) | 本文系统研究了LLM数学推理代码库中被广泛复制使用的答案评分器，发现不同评分器对同一批模型答案的判定结果差异巨大（接受率从6.8%到57.7%，而人类接受率为55.9%），且普遍存在eval()安全风险，呼吁论文报告所用评分器并维护复制的评分代码。 |
| [^10] | [Badgers: Generating Bad Data from Causal Graphs to Test Data-Driven Software](https://arxiv.org/abs/2612.38777) | 本文扩展了开源 Python 库 badgers，提出一种基于因果图的方法来生成缺失、不平衡、漂移、噪声和异常值等数据质量缺陷，以支持数据驱动软件的可复现鲁棒性测试。 |
| [^11] | [Can Agentic-based Code Generation Convergence serve as a Correctness Signal?](https://arxiv.org/abs/2612.38770) | 该研究在SWE-bench Verified上，通过SWE-agent结合九个不同能力层级的LLM进行多次独立运行，系统探究了智能体代码生成的多次运行收敛（自一致性）能否作为补丁正确性的可靠信号。 |
| [^12] | [How Multidimensional Support Environments Shape Students' Contributions in OSS Summer Programs](https://arxiv.org/abs/2612.38707) | 该研究整合组织社会化理论与社会认知理论，通过对来自六个开源暑期项目的149名计算机专业学生的混合方法分析，揭示了社区支持等多维度支持能够提升学生的开源自我效能感，进而促进其在新环境中的融入与贡献。 |
| [^13] | [How Are AI Policies Maintained in Open-Source Software? A Preliminary Study](https://arxiv.org/abs/2612.38696) | 该研究构建了包含1,012个GitHub仓库中1,090个AI政策文件的大规模数据集，首次实证揭示了开源软件中AI政策的更新普遍性（19.8%的仓库会更新且35.6%会反复更新）及修改类型（以强化AI使用要求为主）。 |
| [^14] | [Assessing ML Model and Dataset Sampling Practices against Systematic Review Guidelines](https://arxiv.org/abs/2612.38640) | 该研究将四项实证研究中机器学习模型与数据集的抽样实践映射到系统综述指南的各个步骤进行评估，发现抽样决策往往只是隐式的实现细节而非被明确报告的方法论决策，从而阻碍了样本的审计与复现。 |
| [^15] | [Beyond Linear Exploration: Tree-Guided Code Retrieval for Automated Program Repair](https://arxiv.org/abs/2612.38524) | 提出TreeRA树引导检索智能体，通过外部调度器维护显式且持久的搜索树状态，解决了LLM线性探索代码库时的方向漂移和过早终止问题，从而提升自动化程序修复中的代码检索效果。 |
| [^16] | [Beyond the Protocol: Understanding and Addressing Issues in Model Context Protocol Application Development](https://arxiv.org/abs/2612.38522) | 本研究首次对485个MCP开发相关的GitHub问题进行系统性实证分析，构建了症状与根本原因的分类体系，揭示功能失效、连接失败和构建失败占总问题的87%，为改进MCP开发工具和框架提供了实证依据。 |
| [^17] | [SysConAgent: An LLM-Based Agentic Approach for Automated System-Level Concurrency Bug Reproduction](https://arxiv.org/abs/2612.38147) | SysConAgent是首个面向系统级并发缺陷复现的全自动化多智能体框架，通过模拟人类开发者“分析—规划—复现”的三步流程，利用工具调用与结构化推理自动推断复现场景并生成可执行方案。 |
| [^18] | [SkillSpector: A Pre-Publication Security Control for Agent Skills](https://arxiv.org/abs/2612.38115) | 提出了SkillSpector——一个面向LLM智能体技能的发布前安全扫描器，通过整合静态模式检测、AST与污点分析、清单一致性检查、元数据投毒检测、供应链检查及基于LLM的语义分析，全面应对智能体技能引入的软件供应链安全风险。 |
| [^19] | [Understanding API Breaking Changes in Quantum Software: From Empirical Analysis to Agentic Migration](https://arxiv.org/abs/2612.38056) | 该论文首次对量子软件库的API破坏性变更开展了大规模实证研究，并评估了基于LLM智能体的自动迁移方法，发现60.4%的版本发布包含破坏性变更，且LLM智能体能在64.5%的运行中成功生成正确迁移。 |
| [^20] | [Vary the Statement, Not the Attempt: Maximizing Software Engineering Agent Distillation via Statement Portfolios](https://arxiv.org/abs/2612.38031) | 该论文提出“陈述组合”数据质量流水线，通过从拉取请求上下文重新起草同一任务的 k 个不同陈述，让教师模型对每个陈述各做一次推演而非在同一陈述上重复 k 次，从而避免因单一陈述遗漏隐藏测试需求而导致的系统性失败，提升软件工程智能体蒸馏训练数据的质量。 |
| [^21] | [One Session or Many? Comparing How LLM Agents Search Code for Specification Violations](https://arxiv.org/abs/2612.37939) | 该研究构建了一个基于LLM的代码规范审查智能体，系统比较了六种工作流配置，探索了在单一会话处理全部需求与按组拆分多次会话之间的权衡取舍。 |
| [^22] | [Adaptive Test Selection and Refinement for Reinforcement Learning in Program Repair and Unit Test Generation](https://arxiv.org/abs/2612.37932) | 该论文提出了一种结合策略条件化测试选择、学习停滞时测试精炼以及密集测试级奖励的自适应验证方法，有效改善了强化学习在程序修复和单元测试生成中的训练信号质量，将SWE-bench Verified解决率从27.2%提升至28.2%，平均变异得分从62.4%提升至67.7%。 |
| [^23] | [Tracing Sustainability in ARchitectures](https://arxiv.org/abs/2612.37896) | 本文提出TSAR框架，利用基于提示工程与丰富上下文的LLM分类器识别软件问题中的可持续性关注点并将其追溯关联到架构制品，在2548个具有架构影响的问题分类任务中达到约83%的宏精确率和84%的宏召回率。 |
| [^24] | [Production Engineering Benchmark (PEB): Grading AI Agents on Live Production Systems](https://arxiv.org/abs/2612.37838) | 提出了生产工程基准（PEB），包含41个基于持续运行的真实生产系统的任务，要求AI智能体通过正式发布流程完成变更并应对信息不完整的工单，填补了现有基准无法评估生产级工程能力的空白。 |
| [^25] | [Federated Digital Twin Ecosystems: A Systematic Literature Review](https://arxiv.org/abs/2612.37762) | 本文通过系统性文献综述，综合了显式联邦架构与体现自治性、异构性和分布性原则的复合型、分布式及协作式数字孪生生态系统的研究成果，为构建可互操作的联邦数字孪生生态系统提供了统一的分析框架。 |
| [^26] | [When Code Models Inherit Mistakes: A Counterfactual Study of Error Transfer in LLM-Based Program Repair](https://arxiv.org/abs/2612.37761) | 该论文提出一种反事实实验方法，通过分别向模型展示同一任务的两个不同错误草稿来量化LLM程序修复中的错误迁移现象，发现代码模型会强烈继承并复制提示中所显示的特定错误（差距达27至91个百分点），甚至在模型本可独立给出正确答案时也会重现所见的错误，揭示了通过/失败评分会掩盖这种错误继承行为。 |
| [^27] | [FARM: Cost-Effective Compiler Bug Detection via Agentic Reasoning and CPU Co-Allocation](https://arxiv.org/abs/2612.37731) | 该论文提出解耦式编译器测试框架 FARM，通过软倍增 Thompson 采样、有效性门控调度与多级在线去重来协调昂贵的 LLM 推理与廉价的 CPU 执行，破解了“降本扩容却降低有效性”的吞吐量悖论，实现了更低成本且更高效的编译器缺陷检测。 |
| [^28] | [Recovering documented subsystem boundaries from flattened Simulink models: A benchmark of architectural granularity and resolution transfer](https://arxiv.org/abs/2612.36296) | 该论文通过预注册的基准测试评估自动分区算法从扁平化Simulink模型中恢复文档化子系统边界的可靠性，发现整模块块移动虽优于未调优的单组件移动，但未达到复制标准且落后于调优后的精确模块度方法。 |
| [^29] | [Executed Feedback, Verified Fidelity, and Retained Lessons: Evaluating Agentic Translation of GEOS Dynamical-Core Routines from Fortran to JAX with ATOM-Translate](https://arxiv.org/abs/2612.33732) | 该论文提出 NASA ATOM 项目中的 ATOM-Translate 框架，证明使用数值修复的单一智能体仅需 9 次推理调用即可达到专家团队的全部验收标准，且性能剖析指导的 xppm/yppm 例程 JAX 翻译在较大 CPU 分块上实现了至少 1.526 倍加速。 |
| [^30] | [Assayer: A Self-Applicable Graph Format for Evolving Multi-Agent Systems](https://arxiv.org/abs/2612.28472) | 该论文提出了具有显式编辑面的自适用图格式ITER及其运行时系统Assayer，使得多智能体工作流的演化修订能够在评估前依据允许的编辑路径进行受控检查，并通过对仓库修复、图像超分辨率和模型剪枝任务的实验验证了该格式捕捉提示词之外结构变更的能力。 |
| [^31] | [Beyond Stateless Composition: Disentangling Interface Compliance and Stateful Transfer in Cyclic Control Code Generation](https://arxiv.org/abs/2612.24976) | 该研究揭示了PLC代码生成基准测试中的两种测量错觉——僵化的入口符号匹配会掩盖本已完好的有状态逻辑，而后训练模型虽在无状态基元组合上大幅提升，却在有状态任务迁移上停滞不前。 |
| [^32] | [GeoCodeBench: A Real-World Benchmark for Geospatial Code Generation](https://arxiv.org/abs/2612.12374) | 提出了首个基于真实开源项目构建的地理空间代码生成基准GeoCodeBench（含178个端到端任务），对11个先进大模型和两个智能体框架的评估显示，即便最优配置的正确通过率也低于58%，揭示了LLM在真实地理空间任务上的能力短板。 |
| [^33] | [What Does Skill Lift Actually Measure? A Source-Code-Level Audit and Noise-Aware Reanalysis of SkillsBench](https://arxiv.org/abs/2611.33943) | 该论文对 SkillsBench 进行源代码级审计并对 7,554 次公开试验做噪声感知重分析，发现部分“技能提升”分数实际上源于评分器依赖和操作性定义缺口等测量缺陷，并将总体平均提升修正为 18.7 pp。 |
| [^34] | [SWE-growth: Teacher-Guided Adaptive Self-Play for Software Engineering Agents](https://arxiv.org/abs/2611.23876) | SWE-Growth 提出了一种教师引导的自适应自博弈框架，利用教师验证的结果识别学生的学习机会——将全失败任务用于 SFT 示范、具有正向师生差距的混合结果任务用于强化学习，并将任务资格判定与注入器更新相连接，实现学生训练与任务生成的闭环协同。 |
| [^35] | [Stopping Is Not the Limit: Understanding and Eliciting Agent Capability in Long-Horizon Vulnerability Exploitation](https://arxiv.org/abs/2611.22888) | 该论文发现漏洞利用智能体在首次停止后继续执行仍能带来额外收益，并提出上下文压缩方法 SCoRe 以激发智能体在长程漏洞利用任务中的潜在能力。 |
| [^36] | [Engineering Reliable Commit Gates for Agentic AI: Cost-Aware Verification Portfolios under Common-Mode Data Failures](https://arxiv.org/abs/2609.10969) | 该论文发现验证器共享同一证据源时会继承上游故障（共享证据下62.9%的不安全提案被批准，而独立证据源仅为22.9%），据此提出VP-CONTROL成本感知验证组合控制器，仅利用部署可观测元数据选择验证方案，在锁定测试集上将不安全执行率降至1.9%并实现38.2%的自动化安全覆盖率。 |
| [^37] | [An Autonomy Aware Metamodel for Human AI Collaboration in Software Engineering](https://arxiv.org/abs/2609.06720) | 本文提出了一种自主性感知的元模型，将软件工程中人机协作的自主性视为由任务、上下文和协作模式决定的动态权限分配，并通过任务执行、任务分解、任务发起和协作重构四个权限维度加以形式化。 |
| [^38] | [Beyond the Editing Canvas: Evidence Divergence in OOXML-to-LLM Ingestion](https://arxiv.org/abs/2608.25880) | 本论文揭示OOXML文件在Office和LLM提取间存在“证据分叉”，导致同一文件产生不同证据视图，破坏语义完整性，并系统确认了21个此类构造。 |
| [^39] | [The Rise of AI-Native Software Engineering: Implications for Practice, Education, and the Future Workforce](https://arxiv.org/abs/2606.12986) | 本文通过系统性综述48篇顶级同行评审文献，揭示生成式AI、大语言模型和智能体AI正在深刻重塑软件工程的实践、大学教育和未来劳动力需求。 |
| [^40] | [ACE: Self-Evolving LLM Coding Framework via Adversarial Unit Test Generation and Preference Optimization](https://arxiv.org/abs/2605.16299) | ACE 提出求解器-对抗者架构，让单个 LLM 交替生成候选程序与对抗性单元测试，通过主动诱发执行级失败来提供执行监督信号，并结合偏好优化实现代码生成能力的持续自我进化。 |
| [^41] | [Data-Efficient Unknown Attack Detection in IoT Networks Using Pretrained Language Models](https://arxiv.org/abs/2602.12183) | 提出SiamXBERT框架，将孪生网络与预训练Transformer语言模型结合，每类仅需100个标记样本且无需载荷检查，即可实现物联网网络中的未知攻击检测。 |
| [^42] | [Early-Stage Prediction of Review Effort in AI-Generated Pull Requests](https://arxiv.org/abs/2601.00753) | 该研究基于33,707个AI代理创建的拉取请求，提出仅使用创建时信号的LightGBM模型（AUC达0.95）在PR刚创建时预测其评审工作量，使维护者通过优先查看排名最高的20%的PR即可覆盖76%的高工作量PR，同时揭示了AI生成PR的两种不同命运：即时合并或进入评审并可能遭遇“幽灵化”。 |
| [^43] | [A Virtual Reality Platform for Immersive and Interactive Surveying Education](https://arxiv.org/abs/2507.22810) | 该研究开发了VRISE平台，一个沉浸式虚拟现实测量教育实验室，通过可定制且用户友好的模块再现差分水准测量和无人机导航等地面与航空测量任务，解决了传统测量教学中的后勤与认知挑战。 |
| [^44] | [Software Security in Software-Defined Networking: A Systematic Literature Review](https://arxiv.org/abs/2502.13828) | 本文通过对2012至2026年间122项主要研究的系统性文献综述，首次统一梳理了软件定义网络软件的漏洞、攻击向量与缺陷检测方法，按组件构建了安全分类体系，为SDN软件安全防御提供了系统性的知识基础。 |

# 详细

[^1]: WebsiteBench：AI智能体能否通过浏览器探索重建网站？

    WebsiteBench: Can AI Agents Rebuild Websites Through Browser Exploration?

    [https://arxiv.org/abs/2612.39766](https://arxiv.org/abs/2612.39766)

    WebsiteBench是一个由70个专家构建的全栈网站组成的新基准，用于评估AI智能体在无源代码访问的情况下仅凭浏览器探索重建网站的能力，结果显示八个前沿模型的整体测试通过率仅为7.3%–26.1%，并揭示了探索不足、未能实现观察到的行为和过早停止三种典型失败模式。

    

    AI智能体能否仅通过与网站交互就重建一个网站？我们推出了WebsiteBench，这是一个包含70个由专家构建和审查的全栈网站的基准测试。在每个任务中，智能体有16小时的时间通过浏览器探索一个参考网站，并构建一个在外观和行为上都与之匹配的离线副本。智能体可以在整个开发过程中随时重新访问参考网站，但无法访问其源代码。我们使用46,916个隐藏测试来评估重建结果，这些测试涵盖页面响应、视觉保真度、多步交互以及跨重启的状态持久性。在八个前沿模型中，整体测试通过率介于7.3%到26.1%之间。表现最好的模型Claude Opus 5.5在单个页面响应测试中通过了71.2%，但在交互式工作流测试中仅通过21.8%。我们的轨迹分析揭示了三种失败模式：（1）探索不足，（2）未能实现观察到的行为，（3）过早停止。

    arXiv:2612.39766v1 Announce Type: new  Abstract: Can AI agents rebuild a website simply by interacting with it? We introduce WebsiteBench, a benchmark of 70 full-stack websites built and reviewed by experts. In each task, an agent has 16 hours to explore a reference website through a browser and build an offline replica that matches its appearance and behavior. The agent can revisit the reference website throughout development but has no access to its source code. We evaluate reconstructions using 46,916 hidden tests covering page responses, visual fidelity, multi-step interactions, and state persistence across restarts. Across eight frontier models, overall test pass rates range from 7.3% to 26.1%. The best-performing model, Claude Opus 5.5, passes 71.2% of tests for individual page responses but only 21.8% of tests for interactive workflows. Our trajectory analysis reveals three failure modes: (1) underexploration, (2) failure to implement observed behavior, and (3) early stopping de
    
[^2]: EditRL：通过静态分析与执行反馈使编程智能体适配专有代码

    EditRL: Adapting Coding Agents to Proprietary Code with Static Analysis and Execution Feedback

    [https://arxiv.org/abs/2612.39703](https://arxiv.org/abs/2612.39703)

    EditRL 通过对真实开发者会话中挖掘的任务进行智能体强化学习，并利用代码库类型检查器（静态检查）与合成测试（动态检查）互补的奖励信号，使编程智能体适配缺乏测试的专有代码库。

    

    基于执行反馈的强化学习（RL）已在公开基准上提升了编程智能体的表现，这些基准中每个任务都附带测试。这类反馈可以帮助智能体适应其训练数据中代表性不足的语言和框架。然而，在专有代码库中，大多数真实世界的编辑任务并没有测试。即使有测试，测试也可能漏掉一个常见的、源于对代码库不熟悉的问题：未执行路径上的无效 API 调用。我们提出了 EditRL，它通过对从真实开发者-智能体会话中挖掘的任务进行智能体强化学习（agentic RL），使编程智能体适配专有代码。对于每个任务，我们合成一个测试，并通过执行验证该测试在参考编辑之前失败、在参考编辑之后通过。我们的奖励要求编辑同时通过两项检查：静态检查（代码库的类型检查器）和动态检查（合成的测试）。这两种信号是互补的：静态检查即使在未执行的路径上也能检测出无效的 API 使用，而动态检查则验证编辑的语义正确性。

    arXiv:2612.39703v1 Announce Type: cross  Abstract: Reinforcement learning (RL) with execution feedback has improved coding agents on public benchmarks, where each task comes with a test. Such feedback could help agents adapt to languages and frameworks underrepresented in their training data. In proprietary codebases, however, most real-world editing tasks come without tests. Even when available, tests can miss a common consequence of unfamiliarity with the codebase: invalid API calls on unexecuted paths. We present EditRL, which adapts coding agents to proprietary code through agentic RL on tasks mined from real developer-agent sessions. For each task, we synthesize a test and verify through execution that it fails before the reference edit and passes afterward. Our reward requires an edit to pass both a static check, the codebase's type checker, and a dynamic check, the synthesized test. The two signals are complementary: the static check detects invalid API uses even on unexecuted p
    
[^3]: 将被删除的 Prebid.js 插件视为不复存在是对其存续情况的误读

    Counting Deleted Prebid.js Plugins as Gone Misreads Their Survival

    [https://arxiv.org/abs/2612.39680](https://arxiv.org/abs/2612.39680)

    该研究发现“删除即消失”的生存分析假设在 17 个项目中的 16 个里成立（移除后回归率仅 2%），但在 Prebid.js 中严重失效——近半数被删除的插件会回归，因此对该库插件存续的分析必须考虑删除后的回归现象。

    

    一条在组件首次被移除时便终结其生命周期的生存曲线，将“已删除”等同于“已消失”。我在 17 个将模块保存在独立仓库中的项目的 git 历史上检验了这一解读，其中 16 个项目里这种解读是安全的：1,625 次移除中仅 35 次（2%）随后出现回归，且在五岁时“从未被移除”的模块比例与“仍在代码树中”的比例仅相差 0.3 个百分点。但这种解读在 Prebid.js——一个在浏览器中运行头部竞价广告拍卖的开源库——中失效了：330 次插件移除中有 159 次（48%）随后出现回归；在可追踪至五岁的 416 个插件中，36.3% 从未被移除，而 61.5% 仍存在于库中；在没有人工维护的情况下，两个回归比例分别为 44% 和 6%。三个主要版本发布都呈现了这一结果：每个版本都删除了未按其规则更新的插件，而其中 50% 至 59% 后来又回归了。尽管删除事先已公告，但在违反 3.0 版本规则的 98 个插件中，仅有 17 个在截止前完成了合规。

    arXiv:2612.39680v1 Announce Type: new  Abstract: A survival curve that ends a component's life at its first removal treats deleted as gone. I tested that reading on the git histories of 17 projects that keep modules in their own repository. In 16 of them it is safe. Of 1,625 removals, 35 (2%) were followed by a return, and at age five the share of modules never removed and the share in the tree are 0.3 points apart. It fails in Prebid.js, the open-source library that runs header-bidding ad auctions in the browser. There 159 of 330 plugin removals (48%) were followed by a return, and of the 416 plugins that can be followed to age five, 36.3% had never been removed while 61.5% were in the library. With no curation the return shares are 44% and 6%. Three major releases carry the result. Each deleted plugins that had not been updated to its rules, and 50% to 59% of those came back. The deletions had been announced, yet only 17 of the 98 plugins that broke a version 3.0 rule met it by the r
    
[^4]: Vibe-It：跨代码修订版本追踪AI代码贡献与开发者决策

    Vibe-It: Tracking AI Code Contributions and Developer Decisions across Revisions

    [https://arxiv.org/abs/2612.39567](https://arxiv.org/abs/2612.39567)

    Vibe-It是一个VS Code扩展，通过重放AI代理操作记录来验证并归因代码编辑，跨修订版本追踪人机混合代码贡献与开发者决策，并在代码变更时自动标记审查过时、将失效决策排除出后续AI任务的上下文。

    

    开发者与人工智能（AI）编码代理在提交代码之前可能会对同一段代码进行多次编辑。这些发生在提交之间的编辑可能永远不会进入Git的历史记录，而其背后的提示词与决策也可能随之丢失。我们提出了Vibe-It，这是一个Visual Studio Code扩展，用于保存这段历史。Vibe-It只有在重放已记录的代理操作能够完全复现某次编辑时，才会自动将该编辑归因于AI代理，并在后续编辑中持续追踪被归因的文本。部分被归因的代码行会被标记为可能的人机混合编辑，其中未归因的文本不会归功于任何一方。当后续编辑替换了被归因的文本时，一个单独的日志会保留匹配的操作记录。开发者还可以将某个决策与其相关的代码关联起来，并记录对该代码的审查。如果代码发生变化，Vibe-It会将该审查标记为过时，并在为下一个代理任务准备的上下文中排除相应决策。

    arXiv:2612.39567v1 Announce Type: new  Abstract: Developers and artificial intelligence (AI) coding agents can edit the same code several times before a commit. Edits made between commits may never enter Git's history, and the prompts and decisions behind them can be lost. We present Vibe-It, a Visual Studio Code extension that keeps this history. Vibe-It automatically attributes an edit to an AI agent only when replaying a recorded agent operation reproduces the edit exactly. It then tracks the attributed text through later edits. A partly attributed line is labeled a possible human--AI mix, and its unattributed text is not credited to anyone. When later edits replace attributed text, a separate journal keeps the matched operation. Developers can also link a decision to the code it concerns and record a review of that code. If the code changes, Vibe-It marks the review as outdated and leaves the decision out of the context it prepares for the next agent task. Selected records can be s
    
[^5]: 你的 Terraform 流水线有多安全？——对公开 GitHub 工作流中 CI/CD 门控实践的研究

    How Safe Is Your Terraform Pipeline? A Study of CI/CD Gating Practices in Public GitHub Workflows

    [https://arxiv.org/abs/2612.39463](https://arxiv.org/abs/2612.39463)

    该研究首次对 127 个公开 GitHub 工作流中的 Terraform/OpenTofu CI/CD 门控实践进行大规模实证分析，发现 96.9% 的工作流绕过交互式审批、40.9% 完全缺乏人工门控，且 14.2% 属于无门控、推送触发并使用静态凭证的高风险配置，揭示了基础设施即代码流水线中普遍存在的安全隐患。

    

    GitHub Actions 中的 Terraform 和 OpenTofu 流水线决定了基础设施变更能否以“经过审查或未经审查、有门控或无门控”的方式到达生产环境。我们对 127 个公开工作流进行了编码，涵盖 21 个变量，包括审批门控、凭证处理、静态分析和风险指标，并使用基于规则的分类器进行分类，该分类器相对于人工标注标签的验证准确率为 92.4%（95% 置信区间 [89.8, 94.4]）。在纳入的 127 个工作流中，96.9% 绕过了 Terraform 的交互式审批提示，40.9% 在没有任何可见人工门控的情况下运行——没有环境保护、没有审批操作、没有调度确认。OIDC 与静态凭证各占 40.9%，凭证迁移完成了一半。安全扫描仅覆盖 7.0% 的仓库；策略即代码仅占 3.1%；漂移检测仅占 3.1%。我们将 14.2% 的工作流归类为高风险——无门控、由推送触发、使用静态凭证运行——并指出公开仓库生态系统的默认安全实践存在显著不足。

    arXiv:2612.39463v1 Announce Type: new  Abstract: Terraform and OpenTofu pipelines in GitHub Actions decide whether infrastructure changes reach production reviewed or unreviewed, gated or ungated. We coded 127 public workflows across 21 variables covering approval gates, credential handling, static analysis, and risk indicators, using a rule-based classifier validated at 92.4% accuracy (95% CI [89.8, 94.4]) against hand-coded labels. Of the 127 included workflows, 96.9% bypass Terraform's interactive approval prompt, and 40.9% run with no visible human gate -- no environment protection, no approval action, no dispatch confirmation. OIDC and static credentials split evenly at 40.9% each; the credential migration is half-finished. Security scanning covers just 7.0% of repositories; policy-as-code, 3.1%; drift detection, 3.1%. We classify 14.2% of workflows as HIGH risk -- ungated, push-triggered, running on static credentials -- and argue that the public repository ecosystem's default se
    
[^6]: 编程智能体能编写代码，但它们能删除代码吗？

    Coding Agents Can Write Code. Can They Delete It?

    [https://arxiv.org/abs/2612.39207](https://arxiv.org/abs/2612.39207)

    该论文提出了RepoDiet——一个基于Python代码库历史清理记录构建的基准，用于评估编程智能体独立判断“该删除哪些代码”的能力，结果显示智能体虽能完成部分删除任务，但仍普遍存在过度删除甚至破坏公共API的问题。

    

    编程智能体编写代码的能力日益增强，但它们知道该删除哪些代码吗？随着软件的演进，一些代码早已超出其最初的用途，而另一些看似过时的代码却仍在以代码库内部难以察觉的方式为用户服务。决定删除什么需要一种我们称之为“代码品味”的工程判断力。我们提出了RepoDiet，这是一个基于Python代码库历史清理记录构建的基准测试。在只收到一个笼统的清理请求时，智能体必须独立判断需要删除哪些内容。RepoDiet会检查是否引入回归问题，并允许智能体在代码库证据支持的情况下删除超出维护者补丁范围的内容。总体而言，56.8%的第一轮补丁删除了所有必需的目标。即使在那些同时通过安全检查的补丁中，也有81.6%包含了被评分器标记为过度删除的额外删除。一项单独的审计既发现了合理的清理，也发现了破坏公共API的更改。

    arXiv:2612.39207v1 Announce Type: new  Abstract: Coding agents are increasingly capable of writing code. But do they know what code to delete? As software evolves, some code outlives its original purpose, while other seemingly obsolete code continues to serve users in ways that are difficult to observe within the repository. Deciding what to remove requires a form of engineering judgment that we refer to as code taste. We introduce RepoDiet, a benchmark built from historical cleanups in Python repositories. Given only a general cleanup request, agents must independently identify what to remove. RepoDiet checks for regressions and allows deletions beyond the maintainer's patch when repository evidence supports them. Overall, 56.8% of first-round patches removed every required target. Even among those that also passed the safety gate, 81.6% contained additional deletions that the scorer flagged as excess. A separate audit found both legitimate cleanups and changes that broke public APIs.
    
[^7]: 评判工作与度量：毕业设计项目团队如何运用生产力数据进行推理

    Judging the Work and the Measure: How Capstone Project Teams Reason with Productivity Data

    [https://arxiv.org/abs/2612.39115](https://arxiv.org/abs/2612.39115)

    该研究通过一学期的实证追踪，揭示了毕业设计团队如何结合SPACE问卷与GitHub活动数据来解读、质疑并回应多维度生产力指标，表明学生对生产力数据的理解深受项目情境和迭代经历的影响。

    

    背景：仓库活动数据与自我报告只能提供软件生产力的局部视角。由于开发者生产力是多维度且高度依赖情境的，这类数据需要加以解释。然而，关于毕业设计（capstone）学生如何处理来自自己项目的生产力数据，目前知之甚少。目标：我们研究毕业设计项目团队如何解读、评估并响应跨迭代（sprint）的多维度生产力数据。方法：在整个学期中，学生在每次冲刺结束后完成一份基于SPACE框架的问卷。我们将问卷回答与GitHub活动指标相结合，生成团队级别的报告，并在由引导员主持的反思会议上与九个团队（53名学生）进行讨论。我们采用主题分析法对会议记录以及补充性的开放式问卷回答进行分析。结果：学生通过冲刺事件、之前的冲刺情况以及情境条件来解读分数，同时也质疑这些指标是否足以（摘要在此处截断）

    arXiv:2612.39115v1 Announce Type: new  Abstract: Context: Repository activity and self-reports provide partial views of software productivity. Because developer productivity is multidimensional and contextual, such data require interpretation. Yet little is known about how capstone students engage with productivity data from their own projects.   Objective: We investigate how capstone project teams interpret, evaluate, and respond to multidimensional productivity data across sprints.   Method: Throughout one semester, students completed a SPACE-based survey after each sprint. We combined survey responses with GitHub activity indicators into team-level reports discussed with nine teams (53 students) in facilitated reflection sessions. We analyzed session transcripts and complementary open-ended survey responses using thematic analysis.   Results: Students interpreted scores through sprint events, previous sprints, and contextual conditions. They also questioned whether indicators adequa
    
[^8]: 仅仅有一位好领导者是不够的：什么样的软件工程师是优秀的被领导者？

    It takes more than a good leader: What makes a software engineer great to lead?

    [https://arxiv.org/abs/2612.39078](https://arxiv.org/abs/2612.39078)

    该研究通过访谈21位软件工程团队领导者并进行主题分析，首次从领导者视角归纳出“优秀的被领导者”所具备的四大行为维度：对待自身工作、对待他人、应对不舒适情境以及对待业务与组织的方式。

    

    背景：软件工程领域的领导力研究主要关注有效领导者的特征与行为，而对被领导者的关注较少。然而，领导力是一种关系性过程，追随者会积极为实现集体目标做出贡献。因此，了解领导者看重追随者的哪些方面，可以拓宽我们对软件团队动态的理解。目标：本研究从领导者的视角，探讨哪些行为能让软件工程师成为优秀的被领导者。方法：我们访谈了21位在软件工程团队中担任领导职务的人员，并采用归纳性、反身性主题分析方法，了解他们看重哪些追随者行为。结果：我们的分析得出了四个总体主题，涉及追随者与自己工作的关系、与他人的关系、应对不舒适情境的方式，以及与业务和组织的关系。例如，他们看重软件工程师……（原文摘要在此处截断）

    arXiv:2612.39078v1 Announce Type: new  Abstract: Background: Research on leadership in software engineering has primarily investigated the characteristics and behaviors of effective leaders, devoting less attention to those they lead. Yet, leadership is a relational process in which followers actively contribute to achieving collective goals. Understanding what leaders value in followers can therefore broaden our understanding of software team dynamics.   Objective: This study investigates the behaviors that make a software engineer great to lead, from the perspective of leaders.   Method: We interviewed 21 people in leadership positions in software engineering teams and conducted an inductive, reflexive thematic analysis to understand which follower behaviors they valued.   Results: Our analysis yielded four overarching themes concerning followers' relationships with their own work, other people, uncomfortable situations, and the business and organization. For instance, they value sof
    
[^9]: 大语言模型数学推理代码库中的答案评分器

    Answer Graders in LLM Math Reasoning Repositories

    [https://arxiv.org/abs/2612.39009](https://arxiv.org/abs/2612.39009)

    本文系统研究了LLM数学推理代码库中被广泛复制使用的答案评分器，发现不同评分器对同一批模型答案的判定结果差异巨大（接受率从6.8%到57.7%，而人类接受率为55.9%），且普遍存在eval()安全风险，呼吁论文报告所用评分器并维护复制的评分代码。

    

    使用大语言模型（LLM）进行数学推理的研究依赖于答案评分器：即用于判断模型生成的答案是否与参考答案相匹配的小程序。这些程序经常被从一个代码库复制到另一个代码库。本文研究了57个流行的代码库，其中25个包含评分器文件。评分器文件在被复制添加后很少被修改，且25个代码库中有12个包含调用eval()的文件，这种模式与一个已公布的漏洞相关联。来自不同系列的评分器在简单输入上也会产生分歧。在VerifierBench中220个具有单一数值答案的模型回复上，被接受的回复比例因评分器不同而在6.8%到57.7%之间变化，而人类标注者的接受比例为55.9%。研究结果建议论文应当报告其使用的评分器，且复制来的评分代码需要维护。

    arXiv:2612.39009v1 Announce Type: cross  Abstract: Research on mathematical reasoning with large language models (LLMs) depends on answer graders: small programs that decide whether a model answer matches the reference answer. These programs are often copied from one repository to another. This paper studies 57 popular repositories; grader files are found in 25 of them. Copies are rarely edited after they are added, and 12 of the 25 repositories contain a file that calls eval(), a pattern linked to a published vulnerability. Graders from different families disagree on simple inputs. On 220 model responses with one numeric answer from VerifierBench, the share of accepted responses ranges from 6.8% to 57.7% depending on the grader, while human annotators accept 55.9%. The results suggest that papers should report which grader they use, and that copied grading code needs maintenance.
    
[^10]: Badgers：基于因果图生成不良数据以测试数据驱动的软件

    Badgers: Generating Bad Data from Causal Graphs to Test Data-Driven Software

    [https://arxiv.org/abs/2612.38777](https://arxiv.org/abs/2612.38777)

    本文扩展了开源 Python 库 badgers，提出一种基于因果图的方法来生成缺失、不平衡、漂移、噪声和异常值等数据质量缺陷，以支持数据驱动软件的可复现鲁棒性测试。

    

    数据质量缺陷可能导致数据驱动软件出现意外的故障。现有的缺陷注入方法往往忽略因果依赖关系，而用于鲁棒性测试的因果分析、检测与缺陷生成方法仍处于新兴阶段。本文提出了开源 Python 库 badgers 的扩展版本，以及一种基于因果的方法，用于生成数据质量缺陷，例如数据缺失、不平衡、漂移、噪声和异常值。其目标是通过可复现的、由因果规范指定的数据缺陷来支持鲁棒性测试。我们通过一个简单的结构因果模型展示了该方法的潜力。

    arXiv:2612.38777v1 Announce Type: cross  Abstract: Data quality deficits can cause unexpected failures in data-driven software. Existing injection methods often ignore causal dependencies, and causal approaches to analysing, detecting, and generating defects for robustness testing remain emerging. In this paper, we present an extension of the open-source Python library badgers and a causal approach for generating data quality deficits such as missingness, imbalance, drift, noise, and outliers. The goal is to support robustness testing through reproducible, causally specified data deficits. We illustrate the potential through a simple structural causal model.
    
[^11]: 基于智能体的代码生成收敛性能否作为正确性信号？

    Can Agentic-based Code Generation Convergence serve as a Correctness Signal?

    [https://arxiv.org/abs/2612.38770](https://arxiv.org/abs/2612.38770)

    该研究在SWE-bench Verified上，通过SWE-agent结合九个不同能力层级的LLM进行多次独立运行，系统探究了智能体代码生成的多次运行收敛（自一致性）能否作为补丁正确性的可靠信号。

    

    基于大语言模型（LLM）的代码生成器具有随机性，这意味着对同一输入的独立运行可能产生不同的输出。这一现象在基于智能体（agentic）的代码生成中更为明显，因为LLM的非确定性会在迭代生成过程中不断传播，影响智能体的自主决策。虽然当多次运行收敛到相同实现时（即自一致性），反复运行智能体有助于增强对LLM确定性的信心，但这也引出了一个疑问：多次运行之间的一致性能否作为正确性的信号？我们在SWE-bench Verified（包含500个真实GitHub问题）上研究了这一问题，使用SWE-agent结合跨越三个能力层级（大型、中型和小型）的九个LLM，针对每个bug进行六次独立运行，并通过增强的测试套件评估补丁的正确性。我们将收敛定义为连续运行产生等价的补丁，并通过语义（相同的测试结果）和句法……（原文摘要在此处截断）

    arXiv:2612.38770v1 Announce Type: new  Abstract: LLM-based code generators are stochastic, meaning independent runs on the same input can potentially produce different output. This phenomenon is even more evident in agentic-based code generation, where LLM non-determinism is propagated throughout iterative generations, affecting the agent's autonomous decisions. While running the agent multiple times can help to gain confidence on the LLM's certainty when it converges to the same implementation (self-consistency), it raises the question of whether agreement across runs can serve as a correctness signal. We study this question on SWE-bench Verified (500 real-world GitHub issues) using SWE-agent with nine LLMs spanning three capability tiers (large, mid, and small) with six independent runs per bug, and evaluate patch correctness with augmented test suites. We define convergence as successive runs producing equivalent patches, measured via both semantic (identical test outcomes) and synt
    
[^12]: 多维度支持环境如何塑造学生在开源软件暑期项目中的贡献

    How Multidimensional Support Environments Shape Students' Contributions in OSS Summer Programs

    [https://arxiv.org/abs/2612.38707](https://arxiv.org/abs/2612.38707)

    该研究整合组织社会化理论与社会认知理论，通过对来自六个开源暑期项目的149名计算机专业学生的混合方法分析，揭示了社区支持等多维度支持能够提升学生的开源自我效能感，进而促进其在新环境中的融入与贡献。

    

    开源软件（OSS）暑期项目为学生进入真实世界的软件开发提供了重要的入门途径。与传统的软件工程教育不同，参与者可以获得来自多个利益相关方的支持，包括项目组织者、学校和开源社区。然而，这些支持系统与学生入职融入结果之间的关系仍鲜为人知。为填补这一空白，我们整合了组织社会化理论（OST）和社会认知理论（SCT），以考察多维度支持、开源软件自我效能感与入职融入结果之间的关联。我们开展了一项顺序解释性混合方法研究，涉及来自六个开源软件暑期项目的149名计算机专业学生。在定量分析中，偏最小二乘结构方程模型（PLS-SEM）的结果表明，社区支持与开源软件自我效能感呈正相关，而自我效能感又与（融入结果）呈正相关……

    arXiv:2612.38707v1 Announce Type: new  Abstract: Open Source Software (OSS) summer programs provide an important pathway for onboarding students into real-world software development. Unlike traditional software engineering education, participants receive support from multiple stakeholders, including program organizers, schools, and OSS communities. However, the relationships between these support systems and students' onboarding outcomes remain poorly understood. To address this gap, we integrate Organizational Socialization Theory (OST) and Social Cognitive Theory (SCT) to examine the associations among multidimensional support, OSS self-efficacy, and onboarding outcomes. We conduct a sequential explanatory mixed-methods study involving 149 computing students from six OSS summer programs. Quantitatively, Partial Least Squares Structural Equation Modeling (PLS-SEM) indicates that community support is positively associated with OSS self-efficacy, which, in turn, is positively associated
    
[^13]: 开源软件中的AI政策是如何维护的？一项初步研究

    How Are AI Policies Maintained in Open-Source Software? A Preliminary Study

    [https://arxiv.org/abs/2612.38696](https://arxiv.org/abs/2612.38696)

    该研究构建了包含1,012个GitHub仓库中1,090个AI政策文件的大规模数据集，首次实证揭示了开源软件中AI政策的更新普遍性（19.8%的仓库会更新且35.6%会反复更新）及修改类型（以强化AI使用要求为主）。

    

    开源软件项目日益采用AI政策，以就可接受的AI使用方式和贡献者责任建立共同预期。为了持续有效地治理AI辅助的贡献，政策需要随着AI技术、其应用及相关风险的演变而不断更新。尽管存在这样的更新需求，但人们对其在实践中如何维护却知之甚少。为填补这一研究空白，我们实证调查了政策更新的普遍程度、政策修改的类型以及参与维护的贡献者。为支持这一分析，我们构建了一个大规模数据集，包含来自1,012个GitHub工程仓库的1,090个AI政策文件。我们的研究结果表明：(1) 19.8%的仓库在采用AI政策后至少更新一次，其中35.6%的仓库会反复更新；(2) AI政策的修改方式通常是加强对AI使用的具体要求（49.1%）

    arXiv:2612.38696v1 Announce Type: new  Abstract: Open-source software projects increasingly adopt AI policies to establish shared expectations about acceptable AI use and contributor responsibilities. To continue governing AI-assisted contributions effectively, policies require ongoing updates as AI technologies, their applications, and associated risks evolve. Despite the need for such updates, little is known about how they are maintained in practice. To fill the research gap, we empirically investigate the prevalence of policy updates, types of policy modifications, and the contributors involved in maintenance. To support this analysis, we construct a large-scale dataset consisting of 1,090 AI policy files from 1,012 engineered GitHub repositories. Our findings show that (1) 19.8% of repositories update their AI policies at least once after adoption, and 35.6% of those update them repeatedly; (2) AI policies are often modified by strengthening specific requirements on AI use (49.1%)
    
[^14]: 依据系统综述指南评估机器学习模型与数据集的抽样实践

    Assessing ML Model and Dataset Sampling Practices against Systematic Review Guidelines

    [https://arxiv.org/abs/2612.38640](https://arxiv.org/abs/2612.38640)

    该研究将四项实证研究中机器学习模型与数据集的抽样实践映射到系统综述指南的各个步骤进行评估，发现抽样决策往往只是隐式的实现细节而非被明确报告的方法论决策，从而阻碍了样本的审计与复现。

    

    背景：机器学习资产（即模型和数据集）在实证研究中的使用日益增多。然而，它们的抽样方式往往被视为实现细节，而非方法论决策。在不明确报告抽样决策的情况下，他人无法对这些样本进行审计或复现。系统综述指南可以为实证研究者提供抽样和报告机器学习资产的规程。目的：我们旨在了解既定的系统综述指南在多大程度上适用于当前实践中模型和数据集的抽样，以及会涌现出哪些方法论问题。方法：我们分析了四项研究，并将其方法映射到系统综述的各个步骤。我们还提取了每项研究报告的效度威胁，识别出这些威胁在哪些步骤中产生，以及在哪些步骤中得到缓解。结果：所有被分析的研究都在隐式地遵循系统综述指南。

    arXiv:2612.38640v1 Announce Type: new  Abstract: Background: Machine Learning (ML) assets (i.e., models and datasets) are increasingly used in empirical studies. However, the way in which they are sampled is often treated as an implementation detail rather than as a methodological decision. Without explicit reporting of sampling decisions, others cannot audit or replicate the samples. Systematic review guidelines could provide empirical researchers with a protocol for sampling and reporting ML assets. Aims: We aim to understand to what extent established systematic review guidelines apply to the sampling of models and datasets in current practice, and which methodological issues emerge. Method: We analysed four studies and mapped their methods to systematic review steps. We also extracted the threats to validity reported by each study, identifying the steps in which they arise and the ones in which they are mitigated. Results: All analysed studies implicitly follow systematic review gu
    
[^15]: 超越线性探索：面向自动化程序修复的树引导代码检索

    Beyond Linear Exploration: Tree-Guided Code Retrieval for Automated Program Repair

    [https://arxiv.org/abs/2612.38524](https://arxiv.org/abs/2612.38524)

    提出TreeRA树引导检索智能体，通过外部调度器维护显式且持久的搜索树状态，解决了LLM线性探索代码库时的方向漂移和过早终止问题，从而提升自动化程序修复中的代码检索效果。

    

    有效的代码检索——即识别与给定问题相关的代码位置——是自动化程序修复的前提条件。当前的LLM智能体通过自由的多轮工具调用探索代码仓库，其观察结果以线性轨迹的形式在上下文中不断累积；检索状态（已探索了什么、还有什么待探索、哪些假设尚未验证）仅由LLM隐式持有。我们观察到这种线性探索存在两种反复出现的失败模式：方向漂移，即LLM反复探索已经覆盖过的区域；以及过早终止，即检索在验证关键假设之前就停止了。我们提出TreeRA，一种树引导的检索智能体，它使检索状态显式且持久化：一棵搜索树，其前沿和边的生命周期由外部调度器控制，而由LLM决定下一步探索什么。检索到的代码被标注为带有修改优先级的证据，并综合成（原文在此处截断）……

    arXiv:2612.38524v1 Announce Type: new  Abstract: Effective code retrieval -- identifying the code locations relevant to a given issue -- is a prerequisite for automated program repair. Current LLM agents explore a repository through free, multi-turn tool calls whose observations accumulate in the context as one linear trace; the retrieval state (what has been explored, what remains, which hypotheses are open) is held only implicitly by the LLM. We observe two recurring failures of such linear exploration: direction drift, where the LLM repeatedly explores already-covered regions, and premature termination, where retrieval stops before verifying critical hypotheses. We propose TreeRA, a tree-guided retrieval agent that keeps the retrieval state explicit and persistent: a search tree whose frontier and edge lifecycle are controlled by an external scheduler, while the LLM decides what to explore next. Retrieved code is annotated as evidence with modification priorities and synthesized int
    
[^16]: 超越协议：理解与解决模型上下文协议应用开发中的问题

    Beyond the Protocol: Understanding and Addressing Issues in Model Context Protocol Application Development

    [https://arxiv.org/abs/2612.38522](https://arxiv.org/abs/2612.38522)

    本研究首次对485个MCP开发相关的GitHub问题进行系统性实证分析，构建了症状与根本原因的分类体系，揭示功能失效、连接失败和构建失败占总问题的87%，为改进MCP开发工具和框架提供了实证依据。

    

    模型上下文协议（MCP）为将大语言模型（LLM）应用与外部工具和数据源集成提供了标准化接口。然而，使用MCP SDK和开发框架的开发者仍然会遇到与框架使用、环境配置、依赖兼容性和组件交互相关的挑战。为了系统地理解这些挑战，我们分析了来自四个MCP SDK和框架代码库的485个开发者报告的GitHub问题。我们构建了包含七个症状类别和十个根本原因类别的分类体系，并研究了它们的分布、关联、时间演变、讨论活动和关闭特征。我们的研究结果表明，功能失效、连接失败和构建失败是最常见的症状，共占问题的87%，而框架使用偏差、配置错误和服务器实现错误（摘要在此处被截断）

    arXiv:2612.38522v1 Announce Type: new  Abstract: The Model Context Protocol (MCP) provides a standardized interface for integrating Large Language Model (LLM) applications with external tools and data sources. However, developers using MCP SDKs and development frameworks still encounter challenges related to framework usage, environment configuration, dependency compatibility, and component interactions. To systematically understand these challenges, we analyze 485 developer-reported GitHub issues from four MCP SDK and framework repositories. We construct taxonomies comprising seven symptom categories and ten root cause categories, and investigate their distributions, associations, temporal evolution, discussion activity, and closure characteristics. Our findings show that Functional Failure, Connection Failure, and Build Failure are the most common symptoms, collectively accounting for 87% of the issues, while Framework Usage Deviation, Configuration Error, and Server Implementation E
    
[^17]: SysConAgent：一种基于大语言模型的智能体方法，用于自动化系统级并发缺陷复现

    SysConAgent: An LLM-Based Agentic Approach for Automated System-Level Concurrency Bug Reproduction

    [https://arxiv.org/abs/2612.38147](https://arxiv.org/abs/2612.38147)

    SysConAgent是首个面向系统级并发缺陷复现的全自动化多智能体框架，通过模拟人类开发者“分析—规划—复现”的三步流程，利用工具调用与结构化推理自动推断复现场景并生成可执行方案。

    

    复现系统级并发缺陷极具挑战性，因为它不仅需要来自多个进程的故障诱发输入，还需要触发该缺陷的系统调用交错顺序。近期的研究提出了简化复现过程的半自动化技术，但这些方法仍然需要大量的人工参与。与此同时，尽管基于大语言模型（LLM）的全自动化方法在其他软件领域已展现出优异的性能，但其在系统级并发缺陷领域的应用仍未被探索。为填补这一空白，我们提出了SysConAgent，这是首个面向系统级并发缺陷的全自动化多智能体框架，它模拟了人类开发者所遵循的三步流程：分析、规划和复现。SysConAgent通过工具调用以及对来自Red Hat Bugzilla、Debian和GNU debbugs等系统的缺陷报告进行结构化推理，来推断合理的复现场景，随后生成一组可执行的方案……

    arXiv:2612.38147v1 Announce Type: new  Abstract: Reproducing system-level concurrency bugs is challenging because it requires failure-inducing inputs from multiple processes along with the system-call interleaving that triggers the bug. Recent work introduces semi-automated techniques that simplify reproduction, but these approaches still require substantial manual effort. In parallel, although LLM-based fully automated methods achieve strong performance in other software domains, their application to system-level concurrency bugs remains unexplored. To address this gap, we present SysConAgent, the first fully automated multi-agent framework for system-level concurrency bugs that mirrors the three-step process followed by human developers: analyze, plan, and reproduce. SysConAgent uses tool calling and structured reasoning over bug reports from systems such as Red Hat Bugzilla, Debian, and GNU debbugs to infer plausible reproduction scenarios. It then generates a set of executable plan
    
[^18]: SkillSpector：面向智能体技能的发布前安全控制工具

    SkillSpector: A Pre-Publication Security Control for Agent Skills

    [https://arxiv.org/abs/2612.38115](https://arxiv.org/abs/2612.38115)

    提出了SkillSpector——一个面向LLM智能体技能的发布前安全扫描器，通过整合静态模式检测、AST与污点分析、清单一致性检查、元数据投毒检测、供应链检查及基于LLM的语义分析，全面应对智能体技能引入的软件供应链安全风险。

    

    智能体技能以可在推理时被发现和加载的形式，为大语言模型（LLM）智能体打包程序性知识。它们使智能体无需重新训练即可获得领域特定的工作流程，但同时也开辟了新的软件供应链攻击面：一个技能可能同时组合自然语言指令、激活元数据、权限声明、依赖项以及可执行的辅助代码，而现有扫描器很少能对这些要素进行综合分析。我们提出了SkillSpector，一个面向智能体技能的发布前安全扫描器。SkillSpector将技能包规范化为共享状态，并运行静态模式检测器、AST与污点分析器、清单一致性检查、元数据投毒检查、供应链检查，以及可选的基于LLM的语义分析器。其分类体系以OWASP针对LLM和智能体AI应用的指南、MITRE ATLAS以及OSV.dev漏洞数据为基础。它可输出终端、JSON、Markdown等多种格式报告。

    arXiv:2612.38115v1 Announce Type: cross  Abstract: Agent skills package procedural knowledge for large language model (LLM) agents in a form that can be discovered and loaded at inference time. They let agents acquire domain-specific workflows without retraining, but they also create a new software supply-chain surface: a skill may combine natural-language instructions, activation metadata, permission declarations, dependencies, and executable helper code. Existing scanners rarely reason across all of these together. We present SkillSpector, a pre-publication security scanner for agent skills. SkillSpector normalizes a skill bundle into a shared state and runs static pattern detectors, AST and taint analyzers, manifest consistency checks, metadata poisoning checks, supply-chain checks, and optional LLM-based semantic analyzers. Its taxonomy is grounded in OWASP guidance for LLM and agentic AI applications, MITRE ATLAS, and OSV.dev vulnerability data. It produces terminal, JSON, Markdow
    
[^19]: 理解量子软件中的API破坏性变更：从实证分析到智能体迁移

    Understanding API Breaking Changes in Quantum Software: From Empirical Analysis to Agentic Migration

    [https://arxiv.org/abs/2612.38056](https://arxiv.org/abs/2612.38056)

    该论文首次对量子软件库的API破坏性变更开展了大规模实证研究，并评估了基于LLM智能体的自动迁移方法，发现60.4%的版本发布包含破坏性变更，且LLM智能体能在64.5%的运行中成功生成正确迁移。

    

    库的演进可能会引入破坏性变更，要求客户端开发者对其代码进行迁移。对于经典软件，先前的研究表明破坏性变更十分普遍，并且已有研究提出利用大语言模型（LLM）智能体来迁移受影响的客户端。然而，这些发现是否适用于构建在Qiskit、Cirq和PennyLane等库之上的量子软件仍不清楚。因此，我们研究了18个量子软件库的破坏性变更，并在受这些变更影响的客户端上评估了用于迁移的LLM智能体。我们的分析涵盖了这些库的573个发布版本对、15,228个客户端仓库，以及开发者在这些仓库中实际执行的22次迁移。结果表明，60.4%的发布版本对包含至少一个破坏性变更。使用Claude Sonnet 5.5的LLM智能体在64.5%的运行中产生了正确的迁移。在对根本原因的分析中……

    arXiv:2612.38056v1 Announce Type: new  Abstract: Library evolution can introduce breaking changes, requiring client developers to migrate their code. For classical software, prior studies have shown that breaking changes are common, and large language model (LLM) agents have been proposed to migrate the affected clients. However, it remains unclear whether these findings generalize to quantum software, which is built on libraries such as Qiskit, Cirq, and PennyLane. Therefore, we studied the breaking changes of 18 quantum software libraries and evaluated an LLM agent for migration on the clients that these changes affect. Our analysis covered 573 release pairs of these libraries, 15,228 client repositories, and 22 migrations that developers actually performed in these repositories. The results showed that 60.4% of the release pairs contain at least one breaking change. The LLM agent with Claude Sonnet 5.5 produced correct migrations in 64.5% of the runs. In our analysis of the root cau
    
[^20]: 改变陈述而非重复尝试：通过陈述组合最大化软件工程智能体蒸馏效果

    Vary the Statement, Not the Attempt: Maximizing Software Engineering Agent Distillation via Statement Portfolios

    [https://arxiv.org/abs/2612.38031](https://arxiv.org/abs/2612.38031)

    该论文提出“陈述组合”数据质量流水线，通过从拉取请求上下文重新起草同一任务的 k 个不同陈述，让教师模型对每个陈述各做一次推演而非在同一陈述上重复 k 次，从而避免因单一陈述遗漏隐藏测试需求而导致的系统性失败，提升软件工程智能体蒸馏训练数据的质量。

    

    软件工程智能体的训练方式是将教师模型蒸馏到学生模型中。教师模型在可执行任务上生成推演，并由隐藏测试进行检验，其成功的推演即成为学生模型的训练样本。现有的训练集为每个任务只提供一个问题描述，因此教师模型会将全部的 k 次推演预算都花在同一条陈述上。然而，如果这条陈述遗漏了隐藏测试所检查的某个需求，教师模型在每一次推演中都会遗漏该需求，从而产生失败轨迹。为了解决这一问题，我们提出了“陈述组合”（Statement Portfolios），这是一种面向蒸馏的数据质量流水线，它让教师模型对同一任务的 k 个重新起草的陈述各进行一次推演。Statement Portfolios 通过从拉取请求周边的上下文（如关联的 issue 和讨论线程）重新起草 SWE 问题描述来对其进行增强，且不展示补丁。在 SWE-rebench V2 的 2,094 个实例上

    arXiv:2612.38031v1 Announce Type: cross  Abstract: Software engineering agents are trained by distilling a teacher model into a student model. The teacher generates rollouts on executable tasks that hidden tests check, and its successful rollouts become the student's training examples. Existing training sets provide one problem statement per task, so the teacher spends its whole budget of k rollouts on the same statement. However, if this statement omits a requirement that the hidden tests check, the teacher can miss that requirement in every rollout, and lead to a failure trajectory. To address this problem, we propose Statement Portfolios, a data-quality pipeline for distillation that gives the teacher one rollout on each of k redrafted statements of the same task. Statement Portfolios enhance SWE problem statements by redrafting them from the context around the pull request (e.g., linked issues and discussion threads) without showing the patch. On 2,094 instances from SWE-rebench V2
    
[^21]: 一次会话还是多次？比较LLM智能体搜索代码以发现规范违规的方式

    One Session or Many? Comparing How LLM Agents Search Code for Specification Violations

    [https://arxiv.org/abs/2612.37939](https://arxiv.org/abs/2612.37939)

    该研究构建了一个基于LLM的代码规范审查智能体，系统比较了六种工作流配置，探索了在单一会话处理全部需求与按组拆分多次会话之间的权衡取舍。

    

    软件规范用自然语言描述程序应该做什么以及如何构建，涵盖从用户场景、功能需求到接口和架构等各个方面。将代码与此类文档进行核对与审查拉取请求不同。拉取请求附带一个diff（差异文件），指明了应该阅读哪些代码，而接收规范和代码仓库的自动化审查系统则必须自行找到与每项需求相关的源文件和测试。我们为此任务构建了一个LLM审查智能体，并比较了六种工作流，每种都是其处理管线的不同配置。该智能体从规范中提取需求并在代码中寻找违规，或者在一个使用工具的LLM会话中处理所有需求，或者由规划器将需求分组后在单独的会话中分别处理。可选阶段包括将需求重写为验收标准，以及添加一个代码感知的映射器，将每项需求指向相关的代码位置……

    arXiv:2612.37939v1 Announce Type: cross  Abstract: A software specification describes in natural language what a program should do and how it is built, from user scenarios and functional requirements to interfaces and architecture. Checking code against such a document differs from reviewing a pull request. A pull request comes with a diff that shows which code to read, while an automated reviewer that receives a specification and a repository has to find the relevant source files and tests for each requirement on its own. We build an LLM reviewer agent for this task and compare six workflows, each a different configuration of its pipeline. The agent extracts requirements from the specification and looks for violations in the code, either in one tool-using LLM session for all requirements or in separate sessions for groups of requirements formed by a planner. Optional stages rewrite requirements as acceptance criteria, add a code-aware mapper that points each requirement to the code wo
    
[^22]: 面向程序修复与单元测试生成的强化学习自适应测试选择与精炼方法

    Adaptive Test Selection and Refinement for Reinforcement Learning in Program Repair and Unit Test Generation

    [https://arxiv.org/abs/2612.37932](https://arxiv.org/abs/2612.37932)

    该论文提出了一种结合策略条件化测试选择、学习停滞时测试精炼以及密集测试级奖励的自适应验证方法，有效改善了强化学习在程序修复和单元测试生成中的训练信号质量，将SWE-bench Verified解决率从27.2%提升至28.2%，平均变异得分从62.4%提升至67.7%。

    

    用于软件工程任务的强化学习（RL）高度依赖基于执行的反馈，然而不完整或目标不明确的测试可能提供稀疏且具有误导性的训练信号。我们提出了一种自适应验证方法，将策略条件化的测试选择与学习进展停滞时的测试精炼相结合。对于仓库级程序修复，该方法还采用了密集的测试级奖励，对部分进展给予肯定，同时对回归和过度的令牌（token）消耗进行惩罚。我们首先在涵盖706个仓库的800个问题解决实例上评估了我们的方法。在2,071个精炼测试中，平均变异得分从62.4%提升至67.7%。与强化学习基线相比，我们的最佳配置将SWE-bench Verified的解决率从27.2%提升至28.2%。为了研究该方法在程序修复之外的适用性，我们将自适应测试选择与精炼扩展至单元测试生成领域（摘要在此处被截断）。

    arXiv:2612.37932v1 Announce Type: cross  Abstract: Reinforcement learning (RL) for software engineering tasks relies heavily on execution-based feedback, yet incomplete or poorly targeted tests can provide sparse and misleading training signals. We propose an adaptive verification approach that combines policy-conditioned test selection with refinement of tests when learning progress stalls. For repository-level program repair, the approach additionally employs a dense test-level reward that credits partial progress while penalizing regressions and excessive token consumption. We first evaluate our approach on 800 issue-resolution instances spanning 706 repositories. Across 2,071 refined tests, the mean mutation score improves from 62.4% to 67.7%. Our best configuration improves the SWE-bench Verified resolve rate from 27.2% to 28.2% compared with the RL baseline. To investigate applicability beyond program repair, we extend adaptive test selection and refinement for unit test generati
    
[^23]: 追踪架构中的可持续性

    Tracing Sustainability in ARchitectures

    [https://arxiv.org/abs/2612.37896](https://arxiv.org/abs/2612.37896)

    本文提出TSAR框架，利用基于提示工程与丰富上下文的LLM分类器识别软件问题中的可持续性关注点并将其追溯关联到架构制品，在2548个具有架构影响的问题分类任务中达到约83%的宏精确率和84%的宏召回率。

    

    软件可持续性涵盖了影响软件演进与延续的长期可维护性和可适应性问题。可持续性在架构层面尤为关键，因为未被追踪的架构演进和腐化会显著增加维护复杂性并削弱系统的可演化性。然而，目前尚无任何框架能够提供可持续性与架构之间的这种可追溯性。本文提出了TSAR，一个新颖的框架，它利用基于提示工程和丰富上下文的LLM分类器来识别软件问题中的可持续性关注点，并将识别出的问题链接到架构制品。为评估TSAR，我们从12个知名GitHub项目中提取了2,548个具有架构影响的问题，并依据可持续性关注点对其进行分类，相对于人工分类的基准数据，取得了83.28%的宏精确率和84.22%的宏召回率。

    arXiv:2612.37896v1 Announce Type: new  Abstract: Software sustainability encompasses long-term maintainability and adaptability concerns that affect how software evolves and endures. Sustainability is particularly critical at the architectural level because untracked architectural evolution and decay significantly increase maintenance complexity and impair a system's evolvability. However, no existing framework provides this traceability between sustainability in architecture. This paper presents TSAR, a novel framework that leverages an LLM classifier using prompt engineering and enriched context to identify sustainability concerns in software issues and links the identified issues to architectural artifacts. To evaluate TSAR, we extracted 2,548 issues with architectural implications from 12 high-profile GitHub projects. We classified them according to sustainability concerns, achieving a macro precision of 83.28% and macro recall of 84.22% against a manually classified ground truth. 
    
[^24]: 生产工程基准（PEB）：在活跃生产系统上评估AI智能体

    Production Engineering Benchmark (PEB): Grading AI Agents on Live Production Systems

    [https://arxiv.org/abs/2612.37838](https://arxiv.org/abs/2612.37838)

    提出了生产工程基准（PEB），包含41个基于持续运行的真实生产系统的任务，要求AI智能体通过正式发布流程完成变更并应对信息不完整的工单，填补了现有基准无法评估生产级工程能力的空白。

    

    AI智能体正越来越多地被用于复杂的现实世界工程工作。然而，目前的前沿基准测试仍然采用冻结环境中的固定测试来评估它们，导致许多生产级场景无法被评估。在生产工程中，智能体需要修改一个正在运行并为用户提供服务的系统，通过团队的发布流程交付变更，并确保随着生产的持续推进系统仍然正常工作。现有的活跃系统基准主要关注事件响应，即智能体直接修改生产环境，而非通过发布流程进行变更。我们提出了生产工程基准（PEB），包含从数据工程、基础设施、机器学习、SRE和产品等领域的日常工作中提取的41个任务。每个任务为智能体提供一个在其工作期间持续运行的真实系统，以及一张信息不完整的工单。决定显而易见的变更是否安全的关键事实被刻意省略，智能体必须在诸如实时遥测……

    arXiv:2612.37838v1 Announce Type: new  Abstract: AI agents are increasingly used for complex, real-world engineering work. Yet current frontier benchmarks still grade them with fixed tests in frozen environments, leaving many production-grade situations unevaluated. In production engineering, an agent changes a system that is already running and serving users, ships the change through the team's release process, and makes sure it still works as production moves on. Existing live-system benchmarks focus mostly on incident response, where the agent changes production directly rather than through a release process. We introduce the Production Engineering Benchmark (PEB), 41 tasks drawn from everyday work in data engineering, infrastructure, ML, SRE, and product. Each task gives an agent a running system that keeps operating while the agent works, and an incomplete ticket. The fact that decides whether the obvious change is safe is left out, and the agent must find it in places such as liv
    
[^25]: 联邦数字孪生生态系统：一项系统性文献综述

    Federated Digital Twin Ecosystems: A Systematic Literature Review

    [https://arxiv.org/abs/2612.37762](https://arxiv.org/abs/2612.37762)

    本文通过系统性文献综述，综合了显式联邦架构与体现自治性、异构性和分布性原则的复合型、分布式及协作式数字孪生生态系统的研究成果，为构建可互操作的联邦数字孪生生态系统提供了统一的分析框架。

    

    作为数字化转型的基石，数字孪生通过仿真、预测算法和数据分析来优化流程并为物理资产的决策提供支持。尽管独立运行的数字孪生已展现出明显优势，但要充分发挥其潜力，需要将视野从孤立系统扩展到互联互通的结构。然而，现有的集成工作仍然碎片化且局限于特定领域。由于缺乏一个能够综合这些不同方法的统一框架，真正可互操作的联邦数字孪生生态系统的发展受到阻碍。为填补这一空白，本文提出了一项系统性文献综述，综合了明确采用联邦结构的研究成果，以及来自复合型、分布式和协作式数字孪生生态系统的相关贡献，后者通常体现了自治性、异构性和分布性等联邦原则。基于系统之系统的视角……（原文摘要在此处被截断）

    arXiv:2612.37762v1 Announce Type: new  Abstract: As a cornerstone of digital transformation, Digital Twins (DTs) optimise processes and inform decision-making for physical assets through simulations, predictive algorithms, and data analytics. Although stand-alone DTs have demonstrated clear benefits, realising their full potential requires expanding the vision from isolated systems to interconnected structures. However, existing integration efforts remain fragmented and domain-specific. The absence of a unified framework that synthesises these disparate approaches hinders the development of truly interoperable Federated Digital Twin Ecosystems. To address this gap, this paper presents a Systematic Literature Review (SLR) that synthesises findings from explicitly federated structures with related contributions from composite, distributed, and collaborative DT ecosystems that often embody federation principles of autonomy, heterogeneity, and distribution. Drawing on System-of-Systems (So
    
[^26]: 当代码模型继承错误：基于大语言模型的程序修复中错误迁移的反事实研究

    When Code Models Inherit Mistakes: A Counterfactual Study of Error Transfer in LLM-Based Program Repair

    [https://arxiv.org/abs/2612.37761](https://arxiv.org/abs/2612.37761)

    该论文提出一种反事实实验方法，通过分别向模型展示同一任务的两个不同错误草稿来量化LLM程序修复中的错误迁移现象，发现代码模型会强烈继承并复制提示中所显示的特定错误（差距达27至91个百分点），甚至在模型本可独立给出正确答案时也会重现所见的错误，揭示了通过/失败评分会掩盖这种错误继承行为。

    

    一个通过/失败的评分可能掩盖模型从错误草稿中继承的具体错误。我们在不同的提示中向模型展示同一任务的两个草稿，并测量哪个草稿的错误值出现在修复结果中。主要研究包括来自五个模型配置的15,300次生成，覆盖104对存档MBPP+任务对和66对仅有一位数字差异的HumanEval+任务对。在存档草稿上，Qwen2.5-Coder 1.5B匹配所显示错误的频率比替代错误高出58.70个百分点（95%任务自助法置信区间为52.29至64.95）。在一位数字差异面板上，Gemma 3 1B的差距为63.83个百分点，Qwen 1.5B为27.08个百分点。在该面板13.04%的任务加权比较中，Qwen 1.5B在无提示帮助的情况下能给出正确答案，但在看到各自草稿时却重现了这两个错误。在66个HumanEval+任务上进行的五臂后续研究发现，在共同提示下，错误草稿的差距为90.91个百分点，而等效的正确草稿差距为0.00个百分点。代码和基准测试数据已公开。

    arXiv:2612.37761v1 Announce Type: cross  Abstract: A pass/fail score can hide which mistake a model inherits from a faulty draft. We give a model two drafts for the same task in separate prompts and measure which draft's wrong value appears in the repair. The main study comprises 15,300 generations from five model configurations on 104 archived MBPP+ pairs and 66 HumanEval+ pairs that differ by one digit. On archived drafts, Qwen2.5-Coder 1.5B matched the shown error 58.70 percentage points more often than the alternative (95% task bootstrap interval 52.29 to 64.95). On the one-digit panel, the gap was 63.83 points for Gemma 3 1B and 27.08 for Qwen 1.5B. In 13.04% of task-weighted comparisons on that panel, Qwen 1.5B gave the right answer unaided and reproduced both errors when shown their respective drafts. A five-arm follow-up on 66 HumanEval+ tasks found a 90.91-point gap for faulty drafts and 0.00 points for equivalent correct drafts under a common prompt. Public code, benchmark pa
    
[^27]: FARM：通过智能体推理与CPU协同分配实现低成本的编译器缺陷检测

    FARM: Cost-Effective Compiler Bug Detection via Agentic Reasoning and CPU Co-Allocation

    [https://arxiv.org/abs/2612.37731](https://arxiv.org/abs/2612.37731)

    该论文提出解耦式编译器测试框架 FARM，通过软倍增 Thompson 采样、有效性门控调度与多级在线去重来协调昂贵的 LLM 推理与廉价的 CPU 执行，破解了“降本扩容却降低有效性”的吞吐量悖论，实现了更低成本且更高效的编译器缺陷检测。

    

    LLM 编码智能体在编译器错误代码测试中表现出色——这类测试针对的是不含未定义行为的确定性 C 程序，其在 -O0 和 -O3 优化级别下会打印出不同的输出。然而，扩展这些智能体时暴露出一个尖锐的吞吐量悖论：简单地将任务卸载到 CPU 上虽然能大幅削减 token 成本并将候选样本量提升 3.6 倍，但其发现的不同有效缺陷数量反而少于单独运行的 Claude Code，因为有效性从 68% 骤降至 22%。我们揭示了这一悖论的根源：昂贵的 LLM 需要动态编写新的测试生成器，而 CPU 执行仍然是一种不可或缺的物理校验手段，其反馈稀疏、延迟，且被未定义行为带来的噪声所干扰。我们对这一双层编排问题进行了形式化建模，并提出了 FARM——一个解耦的编译器测试框架，它结合了软倍增 Thompson 采样、有效性门控调度、事件触发的构建器回调以及四级惰性在线去重。在 28 组配对的双评分者 GCC 实验中，解耦的短上下文执行……（摘要原文在此处截断）

    arXiv:2612.37731v1 Announce Type: cross  Abstract: LLM coding agents excel at compiler wrong-code testing, where a deterministic C program free of undefined behavior prints different outputs at -O0 and -O3. Yet scaling these agents exposes a sharp throughput paradox: naive CPU offloading cuts token cost substantially and raises candidate volume 3.6x, yet finds fewer distinct valid bugs than standalone Claude Code because validity collapses from 68% to 22%. We show that this paradox arises because expensive LLMs write new generators dynamically while CPU execution remains an essential physical check whose feedback is sparse, delayed, and noisy with undefined behavior. We formulate this two-level orchestration problem and present FARM, a decoupled compiler-testing framework combining soft-doubling Thompson Sampling, validity-gated scheduling, event-triggered builder callbacks, and four-level lazy online deduplication. Across 28 paired dual-rater GCC runs, decoupled short-context executio
    
[^28]: 从扁平化Simulink模型中恢复文档化子系统边界：架构粒度与分辨率迁移的基准测试

    Recovering documented subsystem boundaries from flattened Simulink models: A benchmark of architectural granularity and resolution transfer

    [https://arxiv.org/abs/2612.36296](https://arxiv.org/abs/2612.36296)

    该论文通过预注册的基准测试评估自动分区算法从扁平化Simulink模型中恢复文档化子系统边界的可靠性，发现整模块块移动虽优于未调优的单组件移动，但未达到复制标准且落后于调优后的精确模块度方法。

    

    工程仿真模型通过子系统成员关系和子系统间接口来编码有文档记录的架构结构。当模型在交换或重组过程中被扁平化时，工程师必须仅凭剩余的连接性来重建候选的顶层边界。我们评估了自动分区算法在多大程度上能够可靠地恢复有文档记录的Simulink子系统层次结构，并检验了聚合聚类评分可能掩盖哪些边界错误。主要的Modelica研究在其预先注册的提取门槛处停止。在注册的SLNET复制研究中（130个训练模型和249个留出测试模型，每个模型包含15-60个叶节点），整模块块移动优于未调优的单组件移动，但未能达到复制标准，未能建立相对于调优后单组件移动的非劣性，且落后于调优后的精确模块度方法。将所有链接叶节点（R0，根直接叶节点作为单例）的未改变预测重新评分到子系统内部……

    arXiv:2612.36296v1 Announce Type: new  Abstract: Engineering simulation models encode documented architectural structure through subsystem membership and inter-subsystem interfaces. When models are flattened during exchange or reorganisation, engineers must reconstruct candidate top-level boundaries from remaining connectivity alone. We benchmark how reliably automated partitioning recovers documented Simulink subsystem hierarchies and examine which boundary errors aggregate clustering scores can hide. The primary Modelica study stopped at its pre-registered extraction gate. In the registered SLNET replication (130 training and 249 held-out models with 15-60 leaves), whole-module block moves improved on untuned single-component moves but missed the replication criteria, did not establish non-inferiority to tuned single-component moves and trailed tuned exact modularity. Rescoring unchanged predictions from all linked leaves (R0, root-direct leaves as singletons) to subsystem interiors 
    
[^29]: 执行反馈、验证保真度与留存经验：使用 ATOM-Translate 评估 GEOS 动力核心例程从 Fortran 到 JAX 的智能体翻译

    Executed Feedback, Verified Fidelity, and Retained Lessons: Evaluating Agentic Translation of GEOS Dynamical-Core Routines from Fortran to JAX with ATOM-Translate

    [https://arxiv.org/abs/2612.33732](https://arxiv.org/abs/2612.33732)

    该论文提出 NASA ATOM 项目中的 ATOM-Translate 框架，证明使用数值修复的单一智能体仅需 9 次推理调用即可达到专家团队的全部验收标准，且性能剖析指导的 xppm/yppm 例程 JAX 翻译在较大 CPU 分块上实现了至少 1.526 倍加速。

    

    地球系统模型软件的现代化需要数值验证、可测量的性能提升以及可复用的知识。我们提出了 ATOM-Translate 多部分研究的第一部分，ATOM-Translate 是 NASA 智能体翻译与模型编排（ATOM）项目中的一个框架。（1）在五个 GEOS FV3 动力核心任务上开展的 28 次试验中，使用数值修复的单一智能体仅以 9 次而非 32 次推理调用达到了专家团队 7/7 的验收通过率，这表明应根据任务特性来选择智能体的职责分工。（2）在一个由性能剖析指导的案例中，性能与加速智能体利用实测剖析数据识别优化点，并生成分段抛物线方法例程 xppm 和 yppm 的修订版 JAX 翻译。该实现通过了针对编译后 Fortran 代码的 1,368 项留出比较测试，在测试的较大 CPU 分块上实现了至少 1.526 倍的加速，但在较小的诊断分块上速度仍较慢。

    arXiv:2612.33732v1 Announce Type: new  Abstract: Modernizing Earth system model software requires numerical verification, measured performance gains, and reusable knowledge. We present the first part of a multi-part study of ATOM-Translate, a framework in NASA's Agentic Translation and Orchestration of Models (ATOM) project. (1) Across 28 trials on five GEOS FV3 dynamical-core tasks, a single agent using numerical repair matched the specialist team's seven-of-seven acceptance with 9 rather than 32 inference calls, motivating task-dependent selection of agent responsibilities. (2) In a profile-guided case, performance and acceleration agents used measured profiles to identify optimizations and generate revised JAX translations of the piecewise parabolic method routines xppm and yppm. The implementation passed 1,368 held-out comparisons against compiled Fortran and achieved a minimum $1.526\times$ speedup on the tested larger CPU tiles, while remaining slower on smaller diagnostic tiles.
    
[^30]: Assayer：一种面向演化多智能体系统的自适用图格式

    Assayer: A Self-Applicable Graph Format for Evolving Multi-Agent Systems

    [https://arxiv.org/abs/2612.28472](https://arxiv.org/abs/2612.28472)

    该论文提出了具有显式编辑面的自适用图格式ITER及其运行时系统Assayer，使得多智能体工作流的演化修订能够在评估前依据允许的编辑路径进行受控检查，并通过对仓库修复、图像超分辨率和模型剪枝任务的实验验证了该格式捕捉提示词之外结构变更的能力。

    

    arXiv:2612.28472v1 公告类型：新 摘要：一个提议更改工作流的智能体可能会修改提示词、放宽门控条件或添加审查步骤。为了控制此类更改，我们需要一种表示方法，既能说明工作流如何运行，又能说明提议的修订可以更改哪些部分。我们提出了ITER，一种具有显式编辑面的图格式，以及它的运行时系统Assayer。候选方案可以在评估之前依据其父级允许的编辑路径进行检查。一个以ITER表示的固定演化器以相同格式提出、筛选和评估工作流，从而使该格式具备自适用性。在受控比较中，两个工作流消费相同的已记录模型响应并选择相同的路由键，却到达了不同的目的地。随后，我们分析了来自仓库修复、图像超分辨率和模型剪枝三次五代搜索的15个经过评估的修订。其中十个修订更改了提示词之外的组件。我们在父工作流上重放了一个修复问题的两个录制记录……

    arXiv:2612.28472v1 Announce Type: new  Abstract: An agent that proposes a change to a workflow might revise a prompt, relax a gate, or add a review step. To control such changes, we need a representation that says both how the workflow runs and which parts a proposed revision may change. We introduce ITER, a graph format with an explicit edit surface, and Assayer, its runtime. A candidate can be checked against its parent's allowed edit paths before evaluation. A fixed evolver expressed in ITER proposes, screens, and evaluates workflows in the same format, making the format self-applicable. In a controlled comparison, two workflows consume the same recorded model response and choose the same route key, yet reach different destinations. We then analyze 15 evaluated revisions from three five-generation searches in repository repair, image super-resolution and model pruning. Ten revisions changed components beyond prompts. We replayed two recordings of one repair issue on a parent workflo
    
[^31]: 超越无状态组合：解耦循环控制代码生成中的接口合规性与有状态迁移

    Beyond Stateless Composition: Disentangling Interface Compliance and Stateful Transfer in Cyclic Control Code Generation

    [https://arxiv.org/abs/2612.24976](https://arxiv.org/abs/2612.24976)

    该研究揭示了PLC代码生成基准测试中的两种测量错觉——僵化的入口符号匹配会掩盖本已完好的有状态逻辑，而后训练模型虽在无状态基元组合上大幅提升，却在有状态任务迁移上停滞不前。

    

    可编程逻辑控制器执行确定性的10毫秒扫描循环，其中持久状态锁存器在循环之间承载物理联锁、重试计数器和安全锁定。通过在1,150个结构化文本任务和743,687个原生扫描周期上评估29种模型、后训练和服务配置，本研究揭示了可执行代码基准测试中的两种测量错觉。第一，僵化的入口符号匹配会将完好的有状态逻辑隐藏在零分编译失败的背后：仅将测试框架调用器绑定到声明的块符号上，在零代码修改的情况下，GLM-5.3-FP8在有状态故障恢复任务上的得分从47.3%提升至97.3%，Kimi-K2.7-Code从0.7%提升至74.0%。第二，通过执行奖励策略优化和特权参考自蒸馏进行的匹配全参数7B后训练暴露出一种鲜明的组合幻象：PLC-RL在1,000个组合55个未见过的基元对的任务上从66.8%飙升至91.0%，但在150个有状态恢复任务上却停滞在2.8%。

    arXiv:2612.24976v1 Announce Type: new  Abstract: Programmable logic controllers execute deterministic 10 ms scan loops in which persistent state latches carry physical interlocks, retry counters, and safety lockouts across cycles. Evaluating 29 model, post-training, and serving configurations over 1,150 Structured Text tasks and 743,687 native scan cycles uncovers two measurement illusions in executable code benchmarks. First, rigid entry-symbol matching masks intact stateful logic behind zero-score compile failures: binding the harness caller to the declared block symbol lifts GLM-5.3-FP8 from 47.3% to 97.3% and Kimi-K2.7-Code from 0.7% to 74.0% on stateful fault recovery at zero code edits. Second, matched full-parameter 7B post-training via execution-reward policy optimization and privileged-reference self-distillation exposes a stark compositional mirage: PLC-RL surges from 66.8% to 91.0% across 1,000 tasks composing 55 unseen primitive pairs, yet stalls at 2.8% on 150 stateful rec
    
[^32]: GeoCodeBench：一个面向真实世界的地理空间代码生成基准

    GeoCodeBench: A Real-World Benchmark for Geospatial Code Generation

    [https://arxiv.org/abs/2612.12374](https://arxiv.org/abs/2612.12374)

    提出了首个基于真实开源项目构建的地理空间代码生成基准GeoCodeBench（含178个端到端任务），对11个先进大模型和两个智能体框架的评估显示，即便最优配置的正确通过率也低于58%，揭示了LLM在真实地理空间任务上的能力短板。

    

    大型语言模型（LLMs）在通用代码生成方面已取得长足进展，但其在科学领域、尤其是真实世界地理空间任务上的代码生成能力仍未得到充分评估。为填补这一空白，我们提出了GeoCodeBench——一个面向真实世界的地理空间代码生成基准。该基准包含178个从真实开源项目重构而来的端到端任务，涵盖四大类核心地理空间应用。每个任务提供自然语言规格说明、真实的地理空间输入数据以及可复现的Docker环境，并配有专门的结果验证评估器。模型必须生成能够完成完整处理流程并产出所需地理空间数据产品的代码。我们评估了11个最先进的大语言模型和两个智能体框架。即使是表现最佳的模型-智能体配置，其正确通过率也低于58%，这清晰地揭示了大语言模型在真实地理空间代码生成任务上的明显不足。

    arXiv:2612.12374v1 Announce Type: new  Abstract: Large language models (LLMs) have made substantial progress in general code generation, yet their code-generation capabilities in scientific domains, particularly on real-world geospatial tasks, remain insufficiently evaluated. To address this gap, we introduce GeoCodeBench, a real-world benchmark for geospatial code generation. It comprises 178 end-to-end tasks reconstructed from real open-source projects and covers four core categories of geospatial applications. Each task provides a natural-language specification, real geospatial input data, and a reproducible Docker environment, together with a dedicated evaluator for validating the results. Models must generate code that completes the full processing workflow and produces the required geospatial data products. We evaluate 11 state-of-the-art LLMs and two agent frameworks. Even the best-performing model-agent configuration achieves a correctness pass rate below 58%, revealing clear l
    
[^33]: Skill Lift 到底衡量的是什么？对 SkillsBench 的源代码级审计与噪声感知重分析

    What Does Skill Lift Actually Measure? A Source-Code-Level Audit and Noise-Aware Reanalysis of SkillsBench

    [https://arxiv.org/abs/2611.33943](https://arxiv.org/abs/2611.33943)

    该论文对 SkillsBench 进行源代码级审计并对 7,554 次公开试验做噪声感知重分析，发现部分“技能提升”分数实际上源于评分器依赖和操作性定义缺口等测量缺陷，并将总体平均提升修正为 18.7 pp。

    

    智能体技能是编程智能体按需加载的指令、参考资料和脚本所组成的目录。根据 SkillsBench 的报告，尽管人工策划的技能平均可将通过率提高约 16.6 个百分点（pp），但它们实际上在某些任务上反而降低了成绩。后续研究已开始依据上述每任务收益来门控或剔除技能。我们在源代码层面对该基准进行了审计，并分析了 7,554 次公开试验，形成 1,421 个配对的“（配置，任务）”单元格。源代码审计发现了两例经对照验证的评分器依赖问题和一个操作性定义缺口；这三个任务上的平均提升为 74.6 pp，而完整任务集的总体平均提升为 18.7 pp。审计还发现四个任务包含占位符技能目录，且某个执行框架在大多数运行中额外注入了 48 个内置技能。没有任务层面的降低……（摘要在此处截断）

    arXiv:2611.33943v1 Announce Type: new  Abstract: Agent skills are directories of instructions, reference materials, and scripts loaded on demand by coding agents. According to SkillsBench, although human-curated skills can raise the passing rate by about 16.6 percentage points (pp) on average, they have actually reduced the results for some tasks. Later research has started to gate or eliminate skills according to the above per-task gains. We have audited the above benchmark at the source-code level and analysed 7,554 public trials to form 1,421 paired "(configuration, task) cells". Source-code audit identified two controlled-verified cases of grader dependence and one operational definition gap; the average lift on these three tasks was 74.6 pp, and the overall average lift for the full set was 18.7 pp. The audit also found that four tasks contained placeholder skill directories, and a certain execution harness additionally added 48 built-in skills in most runs. No task-level reductio
    
[^34]: SWE-growth：面向软件工程智能体的教师引导自适应自博弈

    SWE-growth: Teacher-Guided Adaptive Self-Play for Software Engineering Agents

    [https://arxiv.org/abs/2611.23876](https://arxiv.org/abs/2611.23876)

    SWE-Growth 提出了一种教师引导的自适应自博弈框架，利用教师验证的结果识别学生的学习机会——将全失败任务用于 SFT 示范、具有正向师生差距的混合结果任务用于强化学习，并将任务资格判定与注入器更新相连接，实现学生训练与任务生成的闭环协同。

    

    自博弈通过生成仓库级修复任务，为训练软件工程智能体提供了一种可扩展的方式。然而，在二元修复奖励和有限的 rollout 预算下，全部失败的分组无法提供基于奖励的组间相对优势。当教师能够提供学生自身尝试中缺失的、经过验证的修复方案时，这类任务仍然可能提供学习机会。我们提出了 SWE-Growth，这是一个教师引导的自适应自博弈框架，利用经过验证的教师结果来识别当前学生的学习机会。所有学生均失败但教师能可靠成功的任务为监督微调（SFT）提供示范数据，而 SFT 之后的学生 rollout 则识别出具有正向教师-学生差距的混合结果任务用于强化学习。任务资格判定还指导注入器的更新，将学生训练与后续任务生成连接起来。从101个种子问题开始，SWE-Growth 提升（原文在此截断）……

    arXiv:2611.23876v1 Announce Type: new  Abstract: Self-play offers a scalable way to train software engineering agents by generating repository-level repair tasks. However, with binary repair rewards and finite rollout budgets, all-fail groups provide no reward-based group-relative advantage. Such tasks may still offer learning opportunities when a Teacher can provide verified repairs absent from the Student's own attempts. We introduce SWE-Growth, a teacher-guided adaptive self-play framework that uses verified Teacher outcomes to identify learning opportunities for the current Student. Tasks with all students failure but reliable Teacher success provide demonstrations for supervised fine-tuning (SFT), and post-SFT Student rollouts identify mixed-outcome tasks with a positive Teacher--Student gap for reinforcement learning. Task eligibility also guides Injector updates, connecting Student training with subsequent task generation. Starting from 101 seed issues, \textsc{SWE-Growth} impro
    
[^35]: 停止并非极限：理解并激发智能体在长程漏洞利用中的能力

    Stopping Is Not the Limit: Understanding and Eliciting Agent Capability in Long-Horizon Vulnerability Exploitation

    [https://arxiv.org/abs/2611.22888](https://arxiv.org/abs/2611.22888)

    该论文发现漏洞利用智能体在首次停止后继续执行仍能带来额外收益，并提出上下文压缩方法 SCoRe 以激发智能体在长程漏洞利用任务中的潜在能力。

    

    漏洞利用测试的是语言模型智能体能否基于已知软件缺陷开发出可用的攻击利用代码。顺序式测试时扩展可以提升漏洞利用性能，但更大的预算并不保证持续的探索：智能体常常在预算尚有剩余时就停止。然而，当执行在停止之后继续进行时会发生什么，这一问题仍未得到充分研究。我们在 ExploitBench 上使用 DeepSeek-V4-Flash-0731 和 MiMo-V2.6-Pro 对这一空白展开了研究。我们发现，在首次停止响应之后仍可获得额外的经验证的收益，但收益随执行时间的延长而递减。我们识别出与低效续跑相关的两种模式：同一上下文中停止响应比例的不断增加，以及更早停止与摘要中保留的关于未实现能力的不可能性判断相关。为检验上下文管理能否激发更多能力，我们提出了 SCoRe，它在停止爆发点压缩上下文并标记这些 ju…（原文摘要在此处截断）

    arXiv:2611.22888v1 Announce Type: cross  Abstract: Vulnerability exploitation tests whether language model agents can develop working exploits from known software flaws. Sequential test-time scaling can improve exploitation performance, but larger budgets do not ensure sustained exploration: agents often stop with budget remaining. Yet what happens when execution continues beyond stopping remains underexplored. We investigate this gap on ExploitBench using DeepSeek-V4-Flash-0731 and MiMo-V2.6-Pro. We find additional verified gains after the first stop response, but gains diminish over longer execution. We identify two patterns associated with less productive continuation: an increasing proportion of stop responses within the same context and earlier stopping associated with summaries retaining impossibility judgments about unachieved capabilities. To test whether context management can elicit further capability, we propose SCoRe, which compacts context at stop bursts and marks these ju
    
[^36]: 面向智能体AI的可靠提交门控工程化：共模数据故障下的成本感知验证组合

    Engineering Reliable Commit Gates for Agentic AI: Cost-Aware Verification Portfolios under Common-Mode Data Failures

    [https://arxiv.org/abs/2609.10969](https://arxiv.org/abs/2609.10969)

    该论文发现验证器共享同一证据源时会继承上游故障（共享证据下62.9%的不安全提案被批准，而独立证据源仅为22.9%），据此提出VP-CONTROL成本感知验证组合控制器，仅利用部署可观测元数据选择验证方案，在锁定测试集上将不安全执行率降至1.9%并实现38.2%的自动化安全覆盖率。

    

    智能体系统会执行改变状态的操作，但额外的验证器可能会继承相同的上游故障。我们提出了VP-CONTROL，这是一种面向成本感知提交门控的运行时保障设计和确定性基准测试。其48个任务模板在六种故障机制下生成了2,880个场景。通过固定调用次数的2x2实验，我们将验证器模型多样性与证据源多样性分离开来。在来自两个本地执行者家族的冻结提案上，基于共享证据的跨模型投票批准了62.9%的不安全提案，而使用独立证据源时仅为22.9%。证据源效应达40.9个百分点，而模型多样性效应仅为11.3个百分点。组合控制器仅使用部署可观测的元数据来选择验证方案。在锁定测试集上，以每任务标称5%为目标的近似聚类调整校准实现了1.9%的不安全执行率和38.2%的自动化安全覆盖率。在同等预算条件下，验证组合也优于固定的验证策略。

    arXiv:2609.10969v1 Announce Type: new  Abstract: Agentic systems commit state-changing actions, but additional verifiers can inherit the same upstream fault. We present VP-CONTROL, a runtime-assurance design and deterministic benchmark for cost-aware commit gates. Its 48 task templates yield 2,880 scenarios across six fault regimes. A fixed-call 2 x 2 experiment separates verifier-model diversity from evidence-source diversity. On frozen proposals from two local actor families, a cross-model vote over shared evidence approves 62.9% of unsafe proposals, versus 22.9% with an independent source. The source effect is 40.9 percentage points, compared with 11.3 for model diversity. A portfolio controller selects verification plans using only deployment-observable metadata. Approximate cluster-adjusted calibration at a nominal 5% per-task target yields 1.9% unsafe execution and 38.2% automated safe coverage on the locked test. Matched-budget portfolios also improve on fixed verification polic
    
[^37]: 面向软件工程中人机协作的自主性感知元模型

    An Autonomy Aware Metamodel for Human AI Collaboration in Software Engineering

    [https://arxiv.org/abs/2609.06720](https://arxiv.org/abs/2609.06720)

    本文提出了一种自主性感知的元模型，将软件工程中人机协作的自主性视为由任务、上下文和协作模式决定的动态权限分配，并通过任务执行、任务分解、任务发起和协作重构四个权限维度加以形式化。

    

    人工智能正在将软件工程从工具支持的过程转变为AI优先的协作模式，在这种模式中，权限在人类与人工智能参与者之间动态分配。然而，现有的方法工程方法假设静态的、以人为中心的控制，对于显式捕捉不断演变的自主性提供的支持有限。本文提出了自主性感知方法工程的愿景，提出了一种元模型，该模型将自主性视为不是参与者的固定属性，而是由任务、上下文和协作模式所决定的派生的、依赖情境的权限分配。该元模型通过四个权限维度对自主性进行形式化：任务执行、任务分解、任务发起和协作重构。通过对一个多智能体需求分析工具的分析性实例化，我们展示了该元模型如何支持动态权限分配。

    arXiv:2609.06720v2 Announce Type: replace  Abstract: Artificial Intelligence (AI) is shifting software engineering from tool-supported processes towards AI-first collaboration, where authority is dynamically distributed across human and artificial actors. However, existing method engineering approaches assume static, human-centric control and provide limited support explicitly capturing evolving autonomy. This paper presents a vision for autonomy-aware method engineering by proposing a metamodel that treats autonomy not as a fixed property of an actor, but as a derived, situation-dependent authority assignment determined by task, context, and collaboration pattern. The metamodel formalizes autonomy through four authority dimensions: task execution, task decomposition, task initiation, and collaboration reconfiguration. Through an analytical instantiation with a multi-agent requirements analysis tool, we illustrate how the metamodel supports dynamic authority assignment. This work provi
    
[^38]: 超越编辑画布：OOXML到LLM摄取中的证据分歧

    Beyond the Editing Canvas: Evidence Divergence in OOXML-to-LLM Ingestion

    [https://arxiv.org/abs/2608.25880](https://arxiv.org/abs/2608.25880)

    本论文揭示OOXML文件在Office和LLM提取间存在“证据分叉”，导致同一文件产生不同证据视图，破坏语义完整性，并系统确认了21个此类构造。

    

    arXiv:2608.25880v1 公告类型：新 摘要：大型语言模型（LLM）流水线越来越多地将Office Open XML（OOXML）文档（Word、Excel和PowerPoint文件）作为金融、合规和检索增强工作流中的第一手证据，隐含地假设语义完整性：即模型消费的证据与Microsoft Office套件编辑画布中显示的内容一致。我们表明，这种假设在OOXML到LLM的流水线中可能失效。同一份符合规范的OOXML文件在Microsoft Office中可能产生一种证据视图，而在为LLM提取时产生另一种视图。每个视图都被其消费者视为权威，我们将这种状况称为“多重真实”。摄取契约很少说明哪个视图和语义角色成为模型证据，或保留证据是如何推导的。我们将引发这种分歧的、基于规范的OOXML构造称为“证据分叉”。我们系统性地遍历和挖掘OOXML规范，并确认了21个证据分叉实例。

    arXiv:2608.25880v1 Announce Type: new  Abstract: LLM pipelines increasingly ingest Office Open XML (OOXML) documents (Word, Excel, and PowerPoint files) as first-class evidence in financial, compliance, and retrieval-augmented workflows, implicitly assuming semantic integrity: that the evidence consumed by the model matches the content shown in the Microsoft Office suite editing canvas. We show that this assumption can fail in OOXML-to-LLM pipelines. The same specification-valid OOXML file can yield one evidentiary view in Microsoft Office and another when extracted for an LLM. Each view is treated as authoritative by its consumer, a condition we call plural ground truth. The ingestion contract rarely states which view and semantic roles become model evidence or preserves how that evidence was derived. We call the specification-grounded OOXML constructions that induce such divergence evidence forks.   We systematically traverse and mine the OOXML specification and confirm 21 evidence f
    
[^39]: AI原生软件工程的崛起：对实践、教育和未来劳动力的影响

    The Rise of AI-Native Software Engineering: Implications for Practice, Education, and the Future Workforce

    [https://arxiv.org/abs/2606.12986](https://arxiv.org/abs/2606.12986)

    本文通过系统性综述48篇顶级同行评审文献，揭示生成式AI、大语言模型和智能体AI正在深刻重塑软件工程的实践、大学教育和未来劳动力需求。

    

    生成式人工智能、大语言模型（LLM）以及新兴的智能体AI构成了软件工程（SE）历史上最具颠覆性的变革，正在重塑开发流程、所需能力、职业角色以及大学必须交付的教育成果。本文对来自软件工程、机器学习、计算教育、人机协作和软件生产力等顶级期刊会议的48篇经过验证且具有影响力的同行评审文献（2016–2026年）进行了系统性综述。研究通过四智能体研究工作流（文献发现、科学计量分析、课程转型和劳动力影响）进行发现、筛选和分析，并与原始文献进行了核对验证。我们将相关证据沿九个主题和三条轨迹——实践、教育和劳动力——进行综合归纳，并报告了一个科学计量学上的转折点……

    arXiv:2606.12986v2 Announce Type: replace  Abstract: Generative Artificial Intelligence (GenAI), Large Language Models (LLMs), and emerging Agentic AI constitute the most disruptive transformation in the history of software engineering (SE), reshaping development processes, required competencies, professional roles, and the educational outcomes that universities must deliver. This paper presents a systematic review of 48 verified, influential peer-reviewed publications (2016--2026) drawn from leading venues in software engineering, machine learning, computing education, human--AI collaboration, and software productivity. Studies were discovered, screened, and analyzed through a four-agent research workflow (Literature Discovery, Scientometric Analysis, Curriculum Transformation, and Workforce Impact) and were verified against primary sources. We synthesize the evidence along nine themes and three trajectories -- practice, education, and workforce -- and report a scientometric inflectio
    
[^40]: ACE：通过对抗性单元测试生成与偏好优化实现的自进化大语言模型编程框架

    ACE: Self-Evolving LLM Coding Framework via Adversarial Unit Test Generation and Preference Optimization

    [https://arxiv.org/abs/2605.16299](https://arxiv.org/abs/2605.16299)

    ACE 提出求解器-对抗者架构，让单个 LLM 交替生成候选程序与对抗性单元测试，通过主动诱发执行级失败来提供执行监督信号，并结合偏好优化实现代码生成能力的持续自我进化。

    

    大语言模型（LLMs）在代码生成方面表现出色，但仍严重依赖于大规模标注解和基于验证的监督信号，这限制了可扩展性并阻碍了持续的自我改进。近期的求解器-验证器框架利用程序执行作为自动监督信号，但当求解器能力达到中等水平时，其有效性会下降：验证器生成的测试越来越多地只是确认语义正确性，而无法暴露剩余的失败模式。我们提出了 ACE，一个基于求解器-对抗者架构的自进化代码生成框架，通过以执行为中心的监督优先进行主动的失败发现。单个 LLM 在生成候选程序与生成对抗性单元测试输入之间交替进行，这些测试输入经过优化以诱发执行层面的失败，例如运行时错误、异常或非终止。监督信号仅来源于执行输出……（原文摘要此处被截断）

    arXiv:2605.16299v3 Announce Type: replace-cross  Abstract: Large Language Models (LLMs) excel at code generation but remain heavily reliant on large-scale annotated solutions and verification-based supervision, which constrains scalability and hinders sustained self-improvement. Recent solver-verifier frameworks exploit program execution as an automatic supervision signal, but their effectiveness degrades as solvers become moderately strong: verifier-generated tests increasingly confirm semantic correctness rather than exposing the remaining failure modes. We propose ACE, a self-evolving code generation framework based on a solver-adversary architecture that prioritizes active failure discovery through execution-centric supervision. A single LLM alternates between generating candidate programs and producing adversarial unit test inputs optimized to induce execution-level failures, such as runtime errors, exceptions, or non-termination. Supervision is derived solely from execution outco
    
[^41]: 使用预训练语言模型的物联网网络数据高效未知攻击检测

    Data-Efficient Unknown Attack Detection in IoT Networks Using Pretrained Language Models

    [https://arxiv.org/abs/2602.12183](https://arxiv.org/abs/2602.12183)

    提出SiamXBERT框架，将孪生网络与预训练Transformer语言模型结合，每类仅需100个标记样本且无需载荷检查，即可实现物联网网络中的未知攻击检测。

    

    在标记数据有限、流量加密和分布偏移的情况下，检测物联网网络中前所未见的攻击仍然具有挑战性。现有的机器学习和深度学习方法通常依赖大规模标记数据集、载荷检查或封闭集分类。近期借助大语言模型（LLM）的方法虽然引入了推理能力，但仍依赖于在大量标记数据上训练的分类器。我们提出了SiamXBERT，这是一种数据高效的未知攻击检测框架，它将孪生网络与预训练的基于Transformer的语言模型相结合，支持流级别和聚合包级别特征，而无需原始载荷字节。每个已知类别仅需100个标记样本，SiamXBERT即可执行类别级度量学习，并在流量相似度低于基于伪未知攻击校准的拒绝阈值时将其标记为未知流量。该框架在两个物联网（摘要原文在此处截断）

    arXiv:2602.12183v4 Announce Type: replace-cross  Abstract: Detecting previously unseen attacks in Internet of Things (IoT) networks remains challenging under limited labeled data, encrypted traffic, and distribution shifts. Existing machine learning and deep learning approaches often rely on large labeled datasets, payload inspection, or closed-set classification. Recent large language model (LLM)-assisted approaches incorporate reasoning but still depend on classifiers trained on substantial labeled data. We propose SiamXBERT, a data-efficient unknown attack detection framework that integrates a Siamese network with a pretrained transformer-based language model and supports flow- and aggregated packet-level features without requiring raw payload bytes. Using only 100 labeled samples per known class, SiamXBERT performs class-wise metric learning and flags traffic as unknown when its similarity falls below a rejection threshold calibrated on pseudo-unknown attacks. Evaluated on two IoT 
    
[^42]: AI生成拉取请求中评审工作量的早期预测

    Early-Stage Prediction of Review Effort in AI-Generated Pull Requests

    [https://arxiv.org/abs/2601.00753](https://arxiv.org/abs/2601.00753)

    该研究基于33,707个AI代理创建的拉取请求，提出仅使用创建时信号的LightGBM模型（AUC达0.95）在PR刚创建时预测其评审工作量，使维护者通过优先查看排名最高的20%的PR即可覆盖76%的高工作量PR，同时揭示了AI生成PR的两种不同命运：即时合并或进入评审并可能遭遇“幽灵化”。

    

    arXiv:2601.00753v3 公告类型：替换 摘要：AI编码代理如今正大规模地创建拉取请求（PR），而人类维护者必须决定将评审时间花在哪里。我们研究了33,707个由AI代理编写的PR，并发现了两种情形。在第一种情形中，PR几乎立即被合并：28.3%的PR在创建后一分钟内即被合并，且主要集中在少数仓库中。在第二种情形中，PR进入评审流程并可能吸引大量评论，且在收到人类反馈后被拒绝的PR中，有4.0%随后被放弃（即“幽灵化”现象）。我们探讨的问题是：能否在PR刚被创建时就识别出那些需要大量评审工作的PR。一个仅使用创建时信号的LightGBM模型在后续PR上达到了0.95的AUC。如果维护者优先查看模型排名最高的20%的PR，他们可以覆盖76%的高工作量PR。这些信号主要来自上下文和描述信息：是哪个代理创建了PR、仓库的语言和受欢迎程度，以及描述的长度。第一个提交的大小……（原文此处截断）

    arXiv:2601.00753v3 Announce Type: replace  Abstract: AI coding agents now open pull requests (PRs) at scale, and human maintainers must decide where to spend their review time. We study 33,707 agent-authored PRs and find two regimes. In the first, PRs are merged almost at once: 28.3% are merged within one minute of creation, mostly in a small number of repositories. In the second, PRs enter review and can draw many comments, and 4.0% of the rejected PRs that received human feedback are then abandoned ("ghosting"). We ask whether a PR that will need much review can be found at the moment it is opened. A LightGBM model that uses only creation-time signals reaches AUC 0.95 on later PRs. If maintainers look first at the 20% of PRs that the model ranks highest, they reach 76% of the high-effort PRs. The signal comes mainly from context and description: which agent opened the PR, the language and popularity of the repository, and the length of the description. The size of the first commit ad
    
[^43]: 用于沉浸式与交互式测量教育的虚拟现实平台

    A Virtual Reality Platform for Immersive and Interactive Surveying Education

    [https://arxiv.org/abs/2507.22810](https://arxiv.org/abs/2507.22810)

    该研究开发了VRISE平台，一个沉浸式虚拟现实测量教育实验室，通过可定制且用户友好的模块再现差分水准测量和无人机导航等地面与航空测量任务，解决了传统测量教学中的后勤与认知挑战。

    

    测量学是土木工程教育的核心组成部分，要求学生进行动手的空间测量、仪器操作和实地决策。然而，传统教学往往存在后勤和认知方面的挑战，可能影响课程的可及性和学生的参与度。虽然虚拟实验室在工程教育中日益受到关注，但很少有专门为支持测量学灵活、自适应学习而设计的虚拟实验室。为了弥补这一空白，我们开发了沉浸式与交互式测量教育虚拟现实系统（VRISE），这是一个沉浸式虚拟现实实验室，通过可定制、易访问且用户友好的模块再现地面测量和航空测量任务。VRISE提供诸如使用数字水准仪进行差分水准测量以及基于航点的无人机导航等交互式体验，并通过输入平滑、自适应界面和实时反馈加以增强。

    arXiv:2507.22810v3 Announce Type: replace-cross  Abstract: Surveying is a core component of civil engineering education, requiring students to engage in hands-on spatial measurement, instrumentation handling, and field-based decision-making. However, traditional instruction often poses logistical and cognitive challenges that can hinder accessibility and student engagement. While virtual laboratories have gained traction in engineering education, few are purposefully designed to support flexible, adaptive learning in surveying. To address this gap, we developed Virtual Reality for Immersive and Interactive Surveying Education (VRISE), an immersive virtual reality laboratory that replicates ground-based and aerial surveying tasks through customizable, accessible, and user-friendly modules. VRISE features interactive experiences such as differential leveling with a digital level equipment and waypoint-based drone navigation, enhanced by input smoothing, adaptive interfaces, and real-time
    
[^44]: 软件定义网络中的软件安全：一项系统性文献综述

    Software Security in Software-Defined Networking: A Systematic Literature Review

    [https://arxiv.org/abs/2502.13828](https://arxiv.org/abs/2502.13828)

    本文通过对2012至2026年间122项主要研究的系统性文献综述，首次统一梳理了软件定义网络软件的漏洞、攻击向量与缺陷检测方法，按组件构建了安全分类体系，为SDN软件安全防御提供了系统性的知识基础。

    

    软件定义网络（SDN）将控制平面与数据平面分离，并通过软件应用和开放API将网络暴露出来。正是这种推动其被广泛采用的可编程性，同时也把网络变成了一个庞大的软件集合体，而这些软件可能存在漏洞。了解SDN软件在何处以及如何失效是防御它的前提条件，然而现有文献尚未对这一问题提供统一的论述。我们通过一项系统性文献综述来填补这一空白，该综述涵盖了2012年至2026年间发表的122项关于构成SDN的软件安全的主要研究。我们研究了每个软件组件如何变得易受攻击、攻击者如何利用这些漏洞、哪些测试和分析技术能够暴露其缺陷，以及该领域是如何演变的。本综述产出了按SDN软件组件组织的漏洞与攻击向量分类体系，并综合了用于发现每个组件中软件缺陷的方法。

    arXiv:2502.13828v4 Announce Type: replace-cross  Abstract: Software-defined networking (SDN) separates the control plane from the data plane and exposes the network through software applications and open APIs. The same programmability that drove its adoption also turned the network into a large body of software, and that software can be vulnerable. Knowing where and how SDN software fails is a prerequisite for defending it, yet the literature offers no consolidated account of the problem. We address this gap with a systematic literature review of 122 primary studies published between 2012 and 2026 on the security of the software that makes up SDN. We study how each software component becomes vulnerable, how attackers exploit it, which testing and analysis techniques expose its defects, and how the field has evolved. The review yields a taxonomy of vulnerabilities and attack vectors organized by SDN software component, a synthesis of the methods used to find software defects in each com
    

