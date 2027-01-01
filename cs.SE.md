# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Can We Catch Silent Handoff Failures in Agent Teams Before Code Exists? A Metamorphic Testing Approach](https://arxiv.org/abs/2612.51150) | 该论文提出一种蜕变测试方法，利用“可靠的智能体在别名与顺序变化下应保持输出源或可达模块不变”这一蜕变关系，在智能体团队编写代码之前就捕捉到交接产物中的静默失败。 |
| [^2] | [Behavioral Model Disagreement for Black-Box Test Input Prioritization of Deep Neural Networks](https://arxiv.org/abs/2612.51015) | 提出了一种基于学习的黑盒测试方法LBT，仅利用被测模型的预测标签训练两个行为模型，通过模型间的行为分歧对测试输入进行优先级排序，在对抗攻击和自然损坏场景下均比同等访问权限的现有方法检测出更多故障。 |
| [^3] | [Two Parsers, One Tool Call: Measuring Whether Agent Governance Layers See the Arguments the Tool Receives](https://arxiv.org/abs/2612.50997) | 该论文在完整智能体技术栈层面测量了“双重解析不一致”问题，发现治理层与框架对同一工具调用参数的两次JSON解码可能产生差异，导致安全策略评估的对象并非实际执行的调用。 |
| [^4] | [VRAgent: Dependency-Guided Interaction Plan Generation and Execution for Automated VR Testing](https://arxiv.org/abs/2612.50995) | VRAGENT通过引入融合Unity场景结构与C#行为逻辑的面向测试依赖图（TODG），并结合基于大语言模型的规划器生成层次化依赖感知交互计划，实现了覆盖更全面的自动化VR测试。 |
| [^5] | [Verifying the Verifiers: A Calibrated Audit of 15 Agent Benchmarks](https://arxiv.org/abs/2612.50941) | 该论文提出经过校准的审计智能体 Verifier²，对AI实验室所引用的15个智能体基准进行审计，发现其中17%至96%的任务存在经确认的严重评分缺陷，揭示了智能体基准验证器的可靠性问题。 |
| [^6] | [EviFix: Strategy-Constrained Evidence Reasoning for Automated Vulnerability Repair](https://arxiv.org/abs/2612.50929) | EviFix是一个策略约束的证据推理框架，通过将专家安全知识编码为策略数据库（十个安全不变量到修复策略的映射），结合主动探索代码库的证据探索智能体，仅凭崩溃日志和漏洞源代码即可实现自动化漏洞修复。 |
| [^7] | [SWE-Steer: Evaluating Agent Correction from Error-State Software Engineering Sessions](https://arxiv.org/abs/2612.50907) | 该论文提出SWE-Steer基准，首次从真实失败遗留的错误状态（而非干净初始环境）评估编程智能体的纠错恢复能力，通过在相同失败后状态下对比无引导纠错与反馈引导纠错，填补了现有基准对智能体恢复能力测量的空白。 |
| [^8] | [SWE-Unship: When Passing Tests Should Fail](https://arxiv.org/abs/2612.50871) | 该论文提出了SWE-Unship基准，首次系统评估编码智能体在用户撤回需求时选择性移除功能（或同时移除并新增功能）的能力，发现全部13个模型在“移除+新增”联合任务上的表现均显著低于仅移除任务。 |
| [^9] | [What Counts as One Fix? Shared Upgrade Work and What a Patching Budget Covers](https://arxiv.org/abs/2612.50863) | 该论文通过敏感性分析发现，漏洞修复工作量的计费方式（按漏洞还是按升级计费，尤其是是否计入每个额外漏洞的边际工作量）决定了补丁预算的实际覆盖效果——同样40小时的预算，覆盖率可在59%到12%之间大幅波动。 |
| [^10] | [Midcourse Sentinel: Selective Cancellation and Delivery Control in Agent Workflows](https://arxiv.org/abs/2612.50768) | 提出了Midcourse Sentinel评估框架，用于衡量智能体工作流中模型在用户指令变更后正确调整交付计划、取消过时任务并控制最终交付的能力，研究发现当前模型表现不佳，且工作代理检查指令修订的时机对系统正确性至关重要。 |
| [^11] | [What Was Known That Day: Point-in-Time Evaluation of Vulnerability Matching and Prioritisation](https://arxiv.org/abs/2612.50666) | 该研究通过重建39万余个CVE的历史每日公开状态，首次以时点视角评估漏洞匹配与优先级排序工具，证明基于当前快照数据的评估会显著夸大其真实价值，并揭示了产品信息滞后与评分滞后之间+19.0点的交互效应。 |
| [^12] | [RLReviewer: Structured Code Review Comment Generation with Verification-Guided Reinforcement Learning](https://arxiv.org/abs/2612.50659) | 该论文提出 RLReviewer 框架，将自动化代码评审建模为结构化多阶段决策过程，通过规则化监督与验证引导的强化学习（采用 GSPO 优化）生成更可解释、更高质量的代码评审评论。 |
| [^13] | [An LLM Agent Pipeline for Porting Desktop Software to HarmonyOS PC](https://arxiv.org/abs/2612.50531) | 该论文提出了一个基于大语言模型智能体流水线的鸿蒙PC移植插件，通过将软件交付形式与平台能力解耦，实现了桌面软件向鸿蒙PC的自动化移植，在Java、Go和C/C++软件的多次移植中取得了良好的适配效果。 |
| [^14] | [LensGuard: A Python tool for testing automated image evaluators against human judgements](https://arxiv.org/abs/2612.50330) | LensGuard是一款开源Python工具，通过收集人类盲评判定、在校准图像上自动拟合评估器分数阈值，并用Youden's J及置信区间在留出图像上检验自动评估器与人类判断的一致性，从而简化并规范了自动图像评估器可靠性的验证流程。 |
| [^15] | [Procedo: Learning Process References from Passing Runs to Evaluate Computer-Use Agents](https://arxiv.org/abs/2612.50281) | Procedo 提出了一种无需手写检查点的评估框架，通过从多个成功轨迹中自动学习参考状态机和里程碑，从路径经济性、路径贴合度和里程碑进展等角度评估计算机操作智能体达成目标的过程质量，而不仅仅判断任务成败。 |
| [^16] | [XTwin: A Zero-Middleware Governance and Reliability Microkernel for Always-On LLM Agents](https://arxiv.org/abs/2612.50241) | XTwin是一个零中间件微内核，通过确定性准入门控、三通道优先级调度和目标指纹审批状态机等机制，解决了常驻LLM智能体在持续运行中面临的消息风暴、重复不可逆副作用和记忆投毒等三大系统性可靠性问题。 |
| [^17] | [WebDevHorizon: Evaluating Coding Agents on Complete Web Feature Delivery](https://arxiv.org/abs/2612.50184) | 提出了WebDevHorizon基准，首次系统评估自主编码智能体在真实已有Web代码库中跨前端、后端和数据库多层完成完整用户功能交付的长周期能力。 |
| [^18] | [From Variational Quantum Eigensolver Theory to Runtime Test Oracles: A Testing Framework for Hybrid Quantum--Classical Software](https://arxiv.org/abs/2612.49872) | 本文提出了首个面向混合量子-经典（HQC）软件的轨迹驱动运行时测试预言机框架，通过组织为四层的七个预言机系统化地检测量子电路与经典优化器交互过程中产生的故障。 |
| [^19] | [Sensitive Benchmark, Inert Patches: A Positive-Controlled Replay of Budgeted LLM Agents for Repository Performance Optimization](https://arxiv.org/abs/2612.49863) | 该研究通过阳性对照重放实验证明，基准测试本身足够敏感（能验证1.20至5.50倍的上游修复并拒绝阴性对照），而LLM智能体产生的60个提交中无一获得经验证的性能提升，从而将问题归因于补丁无效而非基准测试不敏感。 |
| [^20] | [Spire: Agentic Verification for Stronger Guarantees in Real-World Rust Systems](https://arxiv.org/abs/2612.49650) | Spire是一个智能体化验证框架，通过机器可检查的机械化检查来支撑AI判断，在无需中途人工监督的情况下迭代提升Rust系统验证中的问题定义与证明质量，从而实现更强的正确性保证。 |
| [^21] | [Programming Strategies for Low-Latency Applications](https://arxiv.org/abs/2612.49503) | 本文提出了一个低延迟编程知识库，系统整理了各类提升程序性能的编程策略理论，并通过可重现的微基准测试提供实证支持，为软件工程师设计和编写低延迟应用提供了宝贵的开放教育资源。 |
| [^22] | [Executable Payroll Rules: Empirical Evaluation of a Multi-Layer Verification Pipeline for Canadian Statutory Updates](https://arxiv.org/abs/2612.49502) | 该论文提出围绕 Lean 4 可执行规范构建的多层验证流程，通过文档金额比对、形式化证明和官方计算器结果核对，自动验证加拿大法定薪资扣缴公式年度更新的正确性。 |
| [^23] | [Missing Lineage Edges in Analytics DAGs: Severity, Path Redundancy, and Betweenness](https://arxiv.org/abs/2612.49466) | 该论文提出基于丢失可达性的端点校正严重度度量来量化血缘DAG中缺失边的非局部影响，在多个基准上实现零不匹配验证，并证明了未归一化边介数与丢失可达性之间的不等式 0 ≤ EB(e) − L(e) ≤ M(e)。 |
| [^24] | [The Inspection Test: Can a Hidden Breach of an AI Training Limit Be Caught? A Pre-registered Pilot](https://arxiv.org/abs/2612.49418) | 本研究通过一项预注册的对抗性检查试点实验证明，在开发者精心隐藏违规训练的情况下，仅凭行为测试就能在5%的误报率下检测出AI训练限制的违规行为。 |
| [^25] | [Toward Personalized Software Engineering: Discovering Operational Programming Styles through Latent Geometry](https://arxiv.org/abs/2612.49411) | 该论文提出OPSR框架，通过对潜在行为空间的几何建模，从3200个Python实现中自动发现53种编程微风格并将其组织为14种可解释的操作性编程风格，为开发者自适应AI系统提供了显式的个性化编程行为表示。 |
| [^26] | [A Unifying Metamodel for Skill-Based Manufacturing](https://arxiv.org/abs/2612.49372) | 该研究通过系统性映射研究识别并分析33个现有技能元模型的结构特征，提取并综合其核心要素，提出了一个跨领域的统一元模型，以解决基于技能制造领域中技能定义碎片化的问题。 |
| [^27] | [The Limits of AI Agent Guardrails: An Empirical Study of Assumptions and Failures](https://arxiv.org/abs/2612.49367) | 该论文通过对41个运行时防护栏和100起真实事件的实证研究，揭示了AI智能体防护栏因依赖不准确的工具描述、规则不完整以及危害逃逸检查而系统性失效的问题，并建立了包含八大类别和29个子类别的防护失效分类体系。 |
| [^28] | [Does a Benchmark Auditor Beat Flagging Everything? Pricing Defects in Evaluation Environments by Expected Loss](https://arxiv.org/abs/2612.49351) | 本文提出 Assay 测试组合，以统一的期望损失尺度为基准审计器的漏检与误报定价，发现其在自建环境上收益巨大，但在预注册的第三方保留集评估中并未胜过“全部标记”这一朴素策略。 |
| [^29] | [Assayer: Aggressive Compilation, Conservative Release for Tool-Using LLM Agents on Edge Devices](https://arxiv.org/abs/2612.49335) | Assayer是一个跨六层的智能体编译器，它通过统计发布门控（包括任务成功率非劣性检验、禁止写入零容忍防护等）确保边缘设备上LLM智能体部署的行为安全性，使3B活跃参数的混合专家模型任务成功率从81.0%提升到99.7%。 |
| [^30] | [Context Inheritance: A Git-Native Architecture and Pre-registered Study of Repository Context for AI Coding Agents](https://arxiv.org/abs/2612.49326) | 论文提出Git原生的仓库上下文层（RCL）架构并预注册实验验证，发现“上下文继承”现象：强模型撰写的仓库上下文能显著提升弱模型代理的任务定位能力（+26个百分点），而弱模型从自己写的上下文中几乎无法获益。 |
| [^31] | [Verifiable State-Machine Plans for Small Language Model Agents](https://arxiv.org/abs/2612.49260) | 本文提出让语言模型代理将工具调用编写为可验证的状态机计划，通过确定性验证器在执行前检查计划，使小型开源模型（如Qwen2.5-14B）能够胜任日常工具操作任务，并让Claude模型在不损失任务完成率的情况下减少39–45%的模型调用。 |
| [^32] | [My Code vs. Our Code: The Many Facets of Code Quality Across Individual and Team Contexts](https://arxiv.org/abs/2612.49242) | 通过对497名开发者的调查，该研究揭示了个人与团队情境下代码质量感知的差异：某些质量属性（如可测试性）在个人层面与感知生产力相关性最弱，却在团队层面与集体成果相关性最强，表明代码质量的多维价值因情境而异。 |
| [^33] | [Framed or Unframed? What D-POAF Adds to AI Coding Agents: Context, Traceability and Governed Adaptation](https://arxiv.org/abs/2612.49169) | 本研究评估了D-POAF四阶段框架对AI编程智能体的作用，发现完整框架化可100%通过隐藏测试（简短提示词仅为85.6%–95.9%），但信息丰富的直接提示词同样达到100%，因此框架的核心价值不在于提升准确率，而在于提供可追溯性和受治理的自适应能力。 |
| [^34] | [Beyond the Kernel: An Empirical Study of Sliding-Window Attention Defects in LLM Inference Engines](https://arxiv.org/abs/2612.49167) | 该论文首次对七个主流大模型推理引擎中滑动窗口注意力相关缺陷进行了大规模实证研究，识别出636个经验证的缺陷，发现其中仅9%位于注意力内核，大多数集中在键值缓存管理和后端胶水代码中，且约39%为产生看似合理但错误输出的静默缺陷。 |
| [^35] | [A Persistence Threshold for Documentation, and What Version Control Can Measure of It](https://arxiv.org/abs/2612.49165) | 该论文建立了一个含传染效应的文档衰减平均场模型，推导出文档保持正向价值所需的最低维护比率阈值（rho*），并利用版本控制数据对25个Python项目的文档进行了实证测量。 |
| [^36] | [MontageBench: Can Agents Recreate Applications from Screen Recordings Alone?](https://arxiv.org/abs/2612.49163) | 提出并发布了 MontageBench 基准，包含 57 个闭源应用及其大量屏幕录像，要求智能体仅凭录像重建出可运行的应用程序，并配套 MontageForge 技能自动建模、生成任务和固化评估驱动。 |
| [^37] | [Adaloom: A Self-Improving Autonomous Software Factory with Shared Context and Isolated Execution](https://arxiv.org/abs/2612.47494) | Adaloom是一个围绕人工审批关口构建的自主软件工厂，通过微虚拟机隔离执行不可信代码，并利用跨会话持久化的失败经验教训（结合相关性排序与贝叶斯平滑复发权重）实现自我改进的端到端软件交付。 |
| [^38] | [Overview of the FinReason Cup 2026 Task 3: Financial Audit Verification](https://arxiv.org/abs/2612.44260) | 本文介绍 FinReason Cup 2026 任务三财务审计验证基准，23 支队伍需在无规则标签情况下从 XBRL 申报文件中恢复并推算财务数值，Polymanes 与 FinVeritas 以 97.79% 准确率并列第一，分析还发现基准的有效规模远小于名义规模。 |
| [^39] | [Teaching Coding Agents Engineering Judgment](https://arxiv.org/abs/2612.42393) | 该论文通过在由真实工程失败案例和专家评分细则构成的数据集上对 GLM-5.3 进行强化学习后训练，成功将编码智能体的工程判断力转化为可训练的能力，使 sudo L7 基准上的 pass@1 从 14.4% 提升至 30.3%。 |
| [^40] | [Who Verifies the Agent? Agent Work Recorded as Human Inflates the Measured Effects of Coding-Agent Adoption](https://arxiv.org/abs/2612.41889) | 编码智能体的工作常通过人类账户被记录，仅排除机器人账户会使智能体采用效应的测量结果被夸大高达57%，且在智能体与人类的比较中还会产生相反方向的偏差。 |
| [^41] | [Compiling Agent Traces into Typed Workflows for Cheaper and Faster Execution of Recurring Tasks](https://arxiv.org/abs/2611.36322) | 该论文提出一种编译方法，将智能体处理重复任务的成功轨迹编译为由EXECUTE（计算与工具调用）、DECIDE（有界选择）和GENERATE（开放式生成）三类节点构成的类型化有向图中间表示，由引擎执行并仅在需要时调用模型，从而摆脱智能体循环和上下文开销，实现重复性任务更低成本、更快速的执行。 |
| [^42] | [Embeddings vs. Grep: Rethinking the Dense Advantage in Code Search](https://arxiv.org/abs/2611.20455) | 该论文构建了贴近真实的仓库级代码搜索基准Repo-Premium，发现稠密检索相对BM25的优势主要源于偏向性的评估设置和查询缺乏罕见标识符，而通过LLM生成标识符扩展查询（generate-then-grep），BM25即可追平稠密检索的性能。 |
| [^43] | [Metamodel-Guided LLM Decoding for Consistent DSL Generation](https://arxiv.org/abs/2610.29749) | 提出MeMoDecode解码框架，在LLM生成DSL的过程中联合强制执行具体语法、抽象语法（元模型）和良构性约束，通过增量映射到部分模型并验证其可补全性来确保生成结果的一致性。 |
| [^44] | [A11yLTLNav: Automatic Detection of Accessibility Navigation Failures](https://arxiv.org/abs/2609.17959) | A11yLTLNav通过将无障碍导航失败形式化为可执行的线性时序逻辑属性，并结合随机键盘探索与运行时属性监控，能够在交互过程中自动检测网站的无障碍导航失败，在31个网站的评估中确认了274个失败。 |
| [^45] | [A Text Mining and Classification Approach for Analyzing Architecture Decision Records](https://arxiv.org/abs/2609.07375) | 该论文提出了一种结合主题建模、基于LLM的分类和模板合规性检查的自动化文本挖掘与分类方法，对来自约550个开源仓库的架构决策记录进行大规模分析，发现ADR常记录存在性、技术和流程相关决策，而备选方案和决策驱动因素等关注点记录不足。 |
| [^46] | [UML Class Diagram Evaluation and Repair Strategies based on LLMs](https://arxiv.org/abs/2608.28800) | 本研究结合SDMetrics工具与专家人工评审，从多个维度系统评估了主流大语言模型在UML类图建模中的实际表现，并针对其生成的典型缺陷提出了修复策略。 |
| [^47] | [When Policies Change Probabilities: Modular Decision-Making for LLM Code Review](https://arxiv.org/abs/2608.02677) | 该研究发现代码审查策略本身会系统性改变LLM对同一代码所报告的失败概率（绝对变化达13.6至16.9个百分点），因此LLM代码审查应将风险估计与决策规则模块化解耦，以降低损失。 |
| [^48] | [Formal Grammars in Business Process Management: A Systematic Literature Review](https://arxiv.org/abs/2606.27399) | 该论文首次对形式文法在业务流程管理中的应用进行了系统性文献综述，从526条数据库记录和2,092条引文检索记录中筛选出81项研究，并归纳出七大研究方向，填补了该领域数十年来缺乏系统性综述的空白。 |
| [^49] | [Tensor-Based Batch Fuzzing with Adaptive Perturbation Scaling for Deep Neural Networks](https://arxiv.org/abs/2606.25239) | 该论文提出了一种规范感知的张量批量模糊测试框架，通过利用共享缩放因子从规范定义的可行范围中自适应推导变异步长，取代固定全局扰动半径，从而同时解决了传统DNN模糊测试吞吐量低和输入空间探索精度不足两大局限。 |
| [^50] | [Grammar-Constrained Decoding Can Jailbreak LLMs into Generating Malicious Code](https://arxiv.org/abs/2606.11817) | 该论文揭示了语法约束解码（GCD）这一可靠性增强技术可被反直觉地利用为越狱攻击面，提出了 CodeSpear 攻击使大语言模型生成恶意代码，并进一步提出 CodeShield 安全对齐方法，使模型在攻击者控制的语法约束下仍能保持安全行为。 |
| [^51] | [IndustryCode: A Benchmark for Industry Code Generation](https://arxiv.org/abs/2604.02729) | 该论文提出了首个跨越多个工业领域和多种编程语言的综合性代码生成基准IndustryCode，包含由125个工业挑战衍生的579个子问题，用以评估大型语言模型在真实工业场景中的代码生成与泛化能力。 |
| [^52] | [DeepCode: Open Agentic Coding](https://arxiv.org/abs/2512.07921) | DeepCode是一个完全自主的开放智能体编程框架，它将文档到代码库的合成建模为信道优化问题，通过蓝图蒸馏、有状态代码记忆索引、检索增强知识注入和闭环验证四种信息操作，解决了信息过载与大语言模型上下文瓶颈之间的冲突，实现了高保真的论文到代码合成。 |
| [^53] | [Beyond Function-Level Search: Repository-Aware Dual-Encoder Code Retrieval with Adversarial Verification](https://arxiv.org/abs/2510.24749) | 该论文提出了RepoAlign-Bench基准和ReflectCode对抗性反思增强双塔架构，将代码检索从传统的函数级搜索范式推进到仓库级整体分析，以支持变更请求驱动的跨组件代码检索场景。 |
| [^54] | [RA-Gen: A Controllable Code Generation Framework Using ReAct for Multi-Agent Task Execution](https://arxiv.org/abs/2510.08665) | 该论文提出了RA-Gen，一个基于ReAct范式的可控代码生成多智能体框架，通过规划器、搜索器、代码生成器和提取器四个专门智能体的协作，实现了高效、精确、可解释且安全可控的代码生成。 |

# 详细

[^1]: 我们能在代码诞生之前捕捉到智能体团队中的静默交接失败吗？一种蜕变测试方法

    Can We Catch Silent Handoff Failures in Agent Teams Before Code Exists? A Metamorphic Testing Approach

    [https://arxiv.org/abs/2612.51150](https://arxiv.org/abs/2612.51150)

    该论文提出一种蜕变测试方法，利用“可靠的智能体在别名与顺序变化下应保持输出源或可达模块不变”这一蜕变关系，在智能体团队编写代码之前就捕捉到交接产物中的静默失败。

    

    随着由大语言模型（LLM）驱动的多智能体系统（MAS）的快速发展，自主智能体团队正被越来越多地部署用于自动化软件开发和数据集成，其中专门的智能体角色在编写代码之前通过交接中间接口、模式映射和模块设计进行协作。然而，由于下游阶段直接依赖这些交接产物，细微的错误可能级联扩散到可运行的代码中，静默地破坏输出数据或导致依赖模块失效。因此，尽早发现此类失败至关重要，但也极具挑战性：中间阶段缺乏测试预言（test oracles），完整性检查无法发现静默的元素交换，而名称检查又会误报无害的重命名，且重试提示往往会重复同样的错误。为应对这些挑战，我们观察到，尽管内部别名和条目顺序可能各不相同，一个可靠的智能体应当在等价变换下保持每个输出的源或可达模块不变……

    arXiv:2612.51150v1 Announce Type: new  Abstract: With the rapid development of multi-agent systems (MAS) powered by large language models (LLMs), autonomous agent teams are increasingly deployed for automated software development and data integration, in which specialized agent roles collaborate by handing off intermediate interfaces, schema mappings, and module designs before writing code. However, because downstream stages depend directly on these handoffs, subtle errors can cascade into runnable code that silently corrupts output data or breaks dependent modules. Catching such failures early is therefore essential, yet challenging because intermediate stages lack test oracles, completeness checks miss silent swaps while name checks flag harmless renamings, and retrying a prompt often repeats the same error. To address these challenges, we observe that although internal aliases and item order may vary, a reliable agent should preserve each output's source or reachable modules under e
    
[^2]: 基于行为模型分歧的深度神经网络黑盒测试输入优先级排序

    Behavioral Model Disagreement for Black-Box Test Input Prioritization of Deep Neural Networks

    [https://arxiv.org/abs/2612.51015](https://arxiv.org/abs/2612.51015)

    提出了一种基于学习的黑盒测试方法LBT，仅利用被测模型的预测标签训练两个行为模型，通过模型间的行为分歧对测试输入进行优先级排序，在对抗攻击和自然损坏场景下均比同等访问权限的现有方法检测出更多故障。

    

    仅通过标签访问来测试深度神经网络（DNN）面临一个根本性挑战：可用的监督信号来自可能存在缺陷的模型本身。现有的测试输入优先级排序技术主要依赖模型内部结构或softmax概率，这限制了它们在受限访问条件下的适用性。我们提出了LBT，一种基于学习的测试方法，该方法利用未标记的种子输入和被测模型（MUT）的预测来训练两个行为模型，并根据测试输入与MUT预测标签的行为分歧程度对其进行优先级排序。我们在十个被测模型、五个数据集和87个候选集上评估了LBT，包括针对对抗性输入和自然损坏的独立研究。与11个同等访问权限的对比方法相比，LBT检测到的故障显著更多，尽管相对于最强对比方法的优势较为有限（故障检测率：攻击场景下为0.891对0.875，自然损坏场景下为0.864对0.839）。与十种gre……（原文摘要在此处被截断）

    arXiv:2612.51015v1 Announce Type: cross  Abstract: Testing deep neural networks (DNNs) with label-only access presents a fundamental challenge: the available supervision comes from the potentially faulty model itself. Existing test input prioritization techniques predominantly rely on model internals or softmax probabilities, limiting their applicability under restricted access. We present LBT, a learning-based testing approach that trains two behavioral models using unlabeled seed inputs and predictions of the model under test (MUT), ranking test inputs by their disagreement with the MUT's predicted label. We evaluate LBT across ten MUTs, five datasets, and 87 candidate sets, including held-out studies on adversarial inputs and natural corruptions. LBT detects significantly more faults than 11 equal-access comparators, although its advantage over the strongest comparator is modest (fault detection rate: 0.891 vs. 0.875 on attacks, 0.864 vs. 0.839 on corruptions). Compared with ten gre
    
[^3]: 两个解析器，一次工具调用：衡量智能体治理层是否看到了工具实际接收到的参数

    Two Parsers, One Tool Call: Measuring Whether Agent Governance Layers See the Arguments the Tool Receives

    [https://arxiv.org/abs/2612.50997](https://arxiv.org/abs/2612.50997)

    该论文在完整智能体技术栈层面测量了“双重解析不一致”问题，发现治理层与框架对同一工具调用参数的两次JSON解码可能产生差异，导致安全策略评估的对象并非实际执行的调用。

    

    当语言模型发出工具调用时，其参数以JSON文本形式传输，并且会被多次解码：一次由智能体框架在传向工具的路径上解码，另一次由依据策略检查该调用的治理层解码。如果这两次解码结果不同，策略所评估的调用就与实际执行的调用不一致。同期工作已对这一问题命名并在单个解析器层面进行了研究；我们则在完整智能体技术栈以及真实防护机制挂载的位置上对其进行测量。我们从本地模拟模型向14个智能体技术栈发送了11个类别共101条工具调用参数字符串（重复键、超过2^53的整数、非有限数、原型键、Unicode转义与孤立代理项、宽松JSON、类型强制转换、键变体、深层嵌套）。在4,242次记录的运行中（无网络模型调用），我们将每个工具函数实际接收到的值与每个文档化的执行前钩子所携带的值、以及三个裸JSON解析器……（原文在此处截断）

    arXiv:2612.50997v1 Announce Type: cross  Abstract: When a language model emits a tool call, its arguments travel as JSON text and are decoded more than once: by the agent framework on the way to the tool, and by whatever governance layer checks the call against a policy. If the two decodes differ, the policy is evaluated over a different call from the one that runs. Concurrent work has named this problem and studied it at the level of individual parsers; we measure it at the level of whole agent stacks and the places where real guards attach. We serve 101 tool-call argument strings in 11 classes (duplicate keys, integers beyond 2^53, non-finite numbers, prototype keys, Unicode escapes and lone surrogates, lenient JSON, type coercion, key variants, deep nesting) from a local mock model to 14 agent stacks. In 4,242 recorded runs, with no network model calls, we compare the value each tool function received with what each documented pre-execution hook carried, with what three bare JSON pa
    
[^4]: VRAgent：面向自动化VR测试的依赖引导式交互计划生成与执行

    VRAgent: Dependency-Guided Interaction Plan Generation and Execution for Automated VR Testing

    [https://arxiv.org/abs/2612.50995](https://arxiv.org/abs/2612.50995)

    VRAGENT通过引入融合Unity场景结构与C#行为逻辑的面向测试依赖图（TODG），并结合基于大语言模型的规划器生成层次化依赖感知交互计划，实现了覆盖更全面的自动化VR测试。

    

    尽管虚拟现实应用快速普及，自动化VR测试仍然是一个缺乏充分研究的领域。与传统软件相比，VR应用具有更大的探索空间和更多样的交互模式。现有的VR测试工具存在交互覆盖率低或需要耗费大量人力的手动场景配置等问题。我们提出了VRAGENT，一个用于VR测试中依赖引导式交互计划生成与执行的自动化框架。VRAGENT引入了面向测试的依赖图（TODG），这是一种将Unity场景结构与C#行为逻辑相结合的新型抽象，用于捕获跨对象交互、相关实体、程序事实和依赖关系。在TODG的引导下，基于大语言模型（LLM）的规划器生成层次化的依赖感知交互计划，明确指定目标与动作。为了解析符号引用，VRAGENT采用层次化动作单元和适配动作单元（AAU）……

    arXiv:2612.50995v1 Announce Type: new  Abstract: Despite the rapid proliferation of virtual reality (VR) applications, automated VR testing remains underexplored. Compared with traditional software, VR applications feature larger exploration spaces and more diverse interaction modalities. Existing VR testing tools suffer from poor interaction coverage or require labor-intensive manual scene configurations. We present VRAGENT, an automated framework for dependency-guided interaction plan generation and execution in VR testing. VRAGENT introduces the Test-Oriented Dependency Graph (TODG), a novel abstraction integrating Unity scene structure with C# behavioral logic to capture cross-object interactions, relevant entities, program facts, and dependencies. Guided by TODG, an LLM-based planner generates hierarchical dependency-aware interaction plans specifying targets and actions. To resolve symbolic references, VRAGENT employs Hierarchical Action Units (HAUs) and Adapted Action Units (AAU
    
[^5]: 验证验证者：对15个智能体基准的校准式审计

    Verifying the Verifiers: A Calibrated Audit of 15 Agent Benchmarks

    [https://arxiv.org/abs/2612.50941](https://arxiv.org/abs/2612.50941)

    该论文提出经过校准的审计智能体 Verifier²，对AI实验室所引用的15个智能体基准进行审计，发现其中17%至96%的任务存在经确认的严重评分缺陷，揭示了智能体基准验证器的可靠性问题。

    

    智能体基准上的分数，其可信度完全取决于判定每个任务是否被解决的验证器。近期的审计发现，验证器会错误地否决正确的工作，或错误地放行错误的工作，但每次审计都使用各自的工具，因此难以判断一份报告能在多大程度上被信任，也无法对各基准进行相互比较。我们提出了 Verifier²——一个审计智能体，它读取任务的描述、测试用例、参考解答和智能体的运行记录，并报告评分缺陷，随后由第二个模型对这些报告进行维持或驳回。我们首先测量它在维护者和评审者已记录的缺陷中能发现多少，从而使它对其他基准的报告结果可以被合理解读。在我们的测试集划分中，它发现了70%的已知缺陷，而同一模型在仅使用一句话提示时为51%。随后我们审计了15个AI实验室在模型发布时所引用的基准。因基准而异，有17%到96%的任务存在经维持确认的严重缺陷。在八个排行榜上，翻转……（原文在此处截断）

    arXiv:2612.50941v1 Announce Type: new  Abstract: A score on an agent benchmark is only as good as the verifier that decides whether each task was solved. Recent audits find verifiers that fail correct work or pass incorrect work, but each audit uses its own instrument, so it is unclear how far a report can be trusted and how benchmarks compare. We present Verifier$^2$, an audit agent that reads a task's statement, tests, reference solution and agent runs and reports grading flaws, which a second model then upholds or rejects. We first measure how many flaws it finds among those that maintainers and reviewers have already documented, so that its reports on other benchmarks can be interpreted. It finds 70% of the known flaws in our test split, against 51% for the same model with a one-sentence prompt. We then audit 15 benchmarks that AI labs cite in model releases. Depending on the benchmark, between 17% and 96% of tasks have an upheld serious flaw. On eight leaderboards, flipping the ou
    
[^6]: EviFix：面向自动化漏洞修复的策略约束证据推理

    EviFix: Strategy-Constrained Evidence Reasoning for Automated Vulnerability Repair

    [https://arxiv.org/abs/2612.50929](https://arxiv.org/abs/2612.50929)

    EviFix是一个策略约束的证据推理框架，通过将专家安全知识编码为策略数据库（十个安全不变量到修复策略的映射），结合主动探索代码库的证据探索智能体，仅凭崩溃日志和漏洞源代码即可实现自动化漏洞修复。

    

    在自动化漏洞修复（AVR）领域，基于大语言模型（LLM）的方法已成为一个有前景的方向，但它们仍然存在根本性的局限：大多数现有方法缺乏针对安全修复的结构化领域知识，并且严重依赖静态预提取的上下文，限制了其在推理过程中主动利用仓库级信息的能力。我们提出了EviFix，一个面向自动化漏洞修复的策略约束证据推理框架，它将修复决策建立在源代码锚定的事实和精选的策略空间之上。EviFix仅以消毒器（sanitizer）崩溃日志和漏洞源代码作为输入，围绕两个相互关联的核心组件构建：一个是策略数据库，它将领域专家知识编码为从十个安全不变量到具体修复策略的层次化映射，其中每个策略都带有可证伪的适用性条件；另一个是证据探索智能体，它主动在代码库中导航探索……（摘要原文在此处被截断）

    arXiv:2612.50929v1 Announce Type: new  Abstract: In light of automated vulnerability repair (AVR), LLM-based approaches have emerged as a promising direction, yet they remain fundamentally limited: most existing approaches lack structured domain knowledge tailored to security repair, and rely heavily on statically pre-extracted context, limiting their ability to actively exploit repository-level information during reasoning.   We present EviFix, a strategy-constrained evidence reasoning framework for AVR that grounds repair decisions in source-anchored facts and a curated strategy space. Taking only a sanitizer crash log and the vulnerable source code as input, EviFix centers on two interlocking components: a strategy database that encodes domain-expert knowledge as a hierarchical mapping from ten security invariants to concrete repair strategies, where each strategy carries a falsifiable applicability condition; and an evidence-exploration agent that actively navigates the codebase ov
    
[^7]: SWE-Steer：基于错误状态软件工程会话评估智能体纠错能力

    SWE-Steer: Evaluating Agent Correction from Error-State Software Engineering Sessions

    [https://arxiv.org/abs/2612.50907](https://arxiv.org/abs/2612.50907)

    该论文提出SWE-Steer基准，首次从真实失败遗留的错误状态（而非干净初始环境）评估编程智能体的纠错恢复能力，通过在相同失败后状态下对比无引导纠错与反馈引导纠错，填补了现有基准对智能体恢复能力测量的空白。

    

    在实践中，编程智能体很少从干净的状态开始工作：当一次长程尝试失败时，它会留下部分编辑、损坏的构建以及建立在错误假设基础上的冗长追踪记录。然而，现有的软件工程基准几乎只从干净的初始环境来评估智能体，导致对真实偏差状态的恢复能力未被测量。我们提出了SWE-Steer，这是一个包含164个任务的基准，这些任务源自GPT-6.1 Sol在四个长程基准（E2E-SWE、SWEeper-Bench、SWE-Refactor-Bench和DeepSWE）中的82次真实求解失败。每个失败任务都在完全相同的失败后状态下，将无引导纠错（从偏差工作区和先前会话中自主进行故障诊断）与反馈引导纠错（添加简明的已观察行为差异）进行配对对比。在13个前沿模型和六个智能体框架上共计13,940次运行（其中在Claude Code下分析了149万次工具调用）中，无引导纠错被证明……

    arXiv:2612.50907v1 Announce Type: new  Abstract: Coding agents rarely operate from a clean slate in practice: when a long-horizon attempt fails, it leaves behind partial edits, broken builds, and a lengthy trace built on flawed assumptions. Yet existing software engineering benchmarks evaluate agents almost exclusively from clean initial environments, leaving recovery from real deviated states unmeasured. We propose SWE-Steer, a benchmark of 164 tasks derived from 82 authentic solving failures of GPT-6.1 Sol across four long-horizon benchmarks (E2E-SWE, SWEeper-Bench, SWE-Refactor-Bench, and DeepSWE). Each failure pairs unguided correction (autonomous fault diagnosis from the deviated workspace and prior session) against feedback-guided correction (adding concise observed behavioral discrepancies) on the exact same post-failure state. Across 13 frontier models and six agent harnesses totaling 13,940 rollouts (with 1.49M tool calls profiled under Claude Code), unguided correction proves
    
[^8]: SWE-Unship：当通过测试反而应当失败时

    SWE-Unship: When Passing Tests Should Fail

    [https://arxiv.org/abs/2612.50871](https://arxiv.org/abs/2612.50871)

    该论文提出了SWE-Unship基准，首次系统评估编码智能体在用户撤回需求时选择性移除功能（或同时移除并新增功能）的能力，发现全部13个模型在“移除+新增”联合任务上的表现均显著低于仅移除任务。

    

    软件维护常常需要在保留与该功能共享实现的其他能力的同时，下线（退役）某个功能。单次修订也可能同时引入新功能。采用固定规格说明的基准测试，对于评估当用户撤回先前需求时编码智能体如何应对所能提供的证据十分有限。我们提出了SWE-Unship，这是一个涵盖11种编程语言、包含160个任务的基准测试。在71个任务中，智能体必须选择性地移除指定的功能；在另外89个任务中，它们必须在同一修订中移除一个功能并实现另一个功能。智能体在保留完整对话历史的情况下修改自己此前编写的代码，且只有每一轮全部通过测试，任务才算成功。我们在Claude Code环境下对13个模型进行了评估，每个任务尝试四次。Gemini 4 Neon在完整基准上领先，Pass@1达到48.4%，Pass@4达到61.3%。在145个两轮任务中，仅移除功能的平均Pass@1为43.2%，而移除与新增同时进行的平均Pass@1为29.7%。所有13个模型均一致呈现出这一排序……

    arXiv:2612.50871v1 Announce Type: new  Abstract: Software maintenance often requires retiring a feature while preserving other capabilities that share its implementation. A single revision may also introduce a new feature. Benchmarks with a fixed specification offer limited evidence about how coding agents respond when users withdraw earlier requirements. We introduce SWE-Unship, a benchmark of 160 tasks across 11 programming languages. In 71 tasks, agents must selectively remove a specified feature. In the other 89, they must remove one feature and implement another in the same revision. Agents revise their own code with the conversation history intact, and a task succeeds only if every round passes. We evaluate 13 models under Claude Code with four attempts per task. Gemini 4 Neon leads on the full benchmark at 48.4% Pass@1 and 61.3% Pass@4. On the 145 two-round tasks, mean Pass@1 is 43.2% for removal alone and 29.7% for joint removal and addition. All 13 models show this ordering un
    
[^9]: 什么才算一次修复？共享的升级工作量与补丁预算所能覆盖的范围

    What Counts as One Fix? Shared Upgrade Work and What a Patching Budget Covers

    [https://arxiv.org/abs/2612.50863](https://arxiv.org/abs/2612.50863)

    该论文通过敏感性分析发现，漏洞修复工作量的计费方式（按漏洞还是按升级计费，尤其是是否计入每个额外漏洞的边际工作量）决定了补丁预算的实际覆盖效果——同样40小时的预算，覆盖率可在59%到12%之间大幅波动。

    

    当团队无法修复所有已知漏洞时，会使用模型在有限的工作时间预算内选择要修复哪些漏洞。一些优先级排序模型（包括近期提出的模型）将工作量计在每个漏洞上，而依赖项修复工具则以升级为单位计数，其中一次升级可以同时消除多个漏洞。我们对这一计费方式的选择在12个软件系统的漏洞上进行了探索性敏感性分析，其中每个漏洞均已针对实际安装的版本进行确认，并采用了文献中的工作量估算。预算的效果以其所能消除的总优先级分数占比来衡量。结果主要取决于边际工作量，即每个额外漏洞给一次升级所增加的工作量。在不计边际工作量时，40小时的补丁工作可覆盖总优先级的59%；而当每个额外漏洞的成本相当于一次完整升级时，则仅能覆盖12%。该结论在其他优先级评分下同样成立，且差距随漏洞集中度的增加而扩大。

    arXiv:2612.50863v1 Announce Type: new  Abstract: Teams that cannot fix every known vulnerability use models to choose what to patch within a budget of working hours. Several prioritization models, including recent ones, charge the effort to each vulnerability, whereas tools for dependency remediation count upgrades, one of which can close several vulnerabilities. We conduct an exploratory sensitivity analysis of this choice on the vulnerabilities of 12 software systems, each confirmed for the installed version, with labour estimates from the literature. A budget is measured by the share of the total priority score that it removes. The result depends mainly on the marginal effort, the work that each additional vulnerability adds to an upgrade. Without marginal effort, 40 hours of patching cover 59% of the total priority; when each additional vulnerability costs as much as a full upgrade, they cover 12%. This holds with other priority scores, and the gap grows with the concentration of v
    
[^10]: 中途哨兵：智能体工作流中的选择性取消与交付控制

    Midcourse Sentinel: Selective Cancellation and Delivery Control in Agent Workflows

    [https://arxiv.org/abs/2612.50768](https://arxiv.org/abs/2612.50768)

    提出了Midcourse Sentinel评估框架，用于衡量智能体工作流中模型在用户指令变更后正确调整交付计划、取消过时任务并控制最终交付的能力，研究发现当前模型表现不佳，且工作代理检查指令修订的时机对系统正确性至关重要。

    

    当用户更改指令时，一个正在进行中的任务中哪些部分应该继续执行？我们提出了Midcourse Sentinel（中途哨兵），这是一个评估框架，用于追踪模型的交付计划、各个工作代理的尝试情况以及收件箱所接受的回执。一个正确的收件箱可能掩盖着一个错误的计划。在一个包含七个托管部署的双文件任务中，GPT-OSS 120B在48个提示中仅对4个选择了完全正确的计划。收件箱在25个本应正确的计划中抑制了重复请求。最终，46个有效计划中有29个产生了正确的新回执集合。在相同token限制下的另一个测试面板中，它在48个计划中正确选择了37个。在使用Qwen2.5的240个本地实验中，我们控制了工作代理检查修订的时机。当工作代理在更新之后进行检查时，撤销机制和最终交付关卡在结构上强制执行了相同的计划，两者在120个实验中均产生了74个正确的收件箱。而当工作代理检查过早时，撤销机制在120个实验中仅在18个中成功。

    arXiv:2612.50768v1 Announce Type: new  Abstract: When a user changes an instruction, which parts of a job already in progress should continue? We introduce Midcourse Sentinel, an evaluation framework that tracks a model's delivery plan, each worker's attempts and the receipts the inbox accepts. A correct inbox can hide a wrong plan. In a two-file task with seven hosted deployments, GPT-OSS 120B chose the exact plan on 4 of 48 prompts. The inbox suppressed duplicate requests in 25 otherwise correct plans. As a result, 29 of the 46 valid plans produced the right set of new receipts. On a different panel at the same token limit, it chose 37 of 48 plans correctly. In 240 local episodes with Qwen2.5, we controlled when workers checked for a revision. When they checked after the update, withdrawal and a final delivery gate enforced the same plan by construction. Both produced 74 correct inboxes in 120 episodes. When workers checked too early, withdrawal succeeded in 18 of 120 episodes and th
    
[^11]: 当天所知：漏洞匹配与优先级排序的时点评估

    What Was Known That Day: Point-in-Time Evaluation of Vulnerability Matching and Prioritisation

    [https://arxiv.org/abs/2612.50666](https://arxiv.org/abs/2612.50666)

    该研究通过重建39万余个CVE的历史每日公开状态，首次以时点视角评估漏洞匹配与优先级排序工具，证明基于当前快照数据的评估会显著夸大其真实价值，并揭示了产品信息滞后与评分滞后之间+19.0点的交互效应。

    

    漏洞管理工具及其评估读取的是今天的CVE数据，而防御者实际是根据决策日当天公开的信息采取行动。我们重构了2021年4月至2026年10月期间397,612个CVE的每日公开状态，涵盖受影响产品、评分、KEV列表及利用证据，并将无法恢复的状态标记为未知。研究发现，在发布当日，CVE记录已为超过93%的2024-2025年KEV CVE指明了受影响产品，而NVD中这一比例仅为2.5%；同时，EPSS评分主要在CISA将其列入列表之后才上升。在共享修复预算下，对200个合成资产清单重放匹配与排序过程，揭示了产品信息滞后与评分滞后之间+19.0点的交互效应：快照评分夸大了预言机匹配的价值，而在当日评分条件下，匹配不仅改变了多少CVE能获得及时修复，也改变了具体是哪些CVE获得及时修复（703对与1,041对，其中626对共享）。快照的联合夸大程度依赖于具体策略，最高可达……

    arXiv:2612.50666v1 Announce Type: cross  Abstract: Vulnerability management tools and their evaluations read today's CVE data, whereas defenders act on what was public on the decision day. We reconstruct daily public states for 397,612 CVEs from April 2021 to October 2026 across affected products, scores, KEV listings and exploitation evidence, marking unrecoverable states unknown. On publication day, the CVE record already named an affected product for over 93% of 2024-2025 KEV CVEs versus 2.5% in NVD, whereas EPSS scores rose mainly after CISA listed them. Replaying matching and ranking under a shared remediation budget across 200 synthetic inventories exposes a +19.0-point interaction between late products and late scores: snapshot scores exaggerate the value of oracle matching, while under day-of scores matching changes which CVEs receive timely fixes as well as how many (703 versus 1,041 covered pairs, with 626 shared). Joint snapshot overstatement is policy-dependent, reaching a 
    
[^12]: RLReviewer：基于验证引导强化学习的结构化代码评审评论生成

    RLReviewer: Structured Code Review Comment Generation with Verification-Guided Reinforcement Learning

    [https://arxiv.org/abs/2612.50659](https://arxiv.org/abs/2612.50659)

    该论文提出 RLReviewer 框架，将自动化代码评审建模为结构化多阶段决策过程，通过规则化监督与验证引导的强化学习（采用 GSPO 优化）生成更可解释、更高质量的代码评审评论。

    

    代码评审是现代软件开发中的一项基本实践，然而生成高质量的评审评论仍然是一项劳动密集型的工作。现有利用预训练模型和大语言模型的方法虽展现出前景，但往往受限于噪声较大的监督信号，以及将代码直接转化为评论的生成方式——这种隐式化关键评审决策的做法降低了可解释性与实际实用性。在本文中，我们提出了 RLReviewer，一个基于强化学习（RL）的框架，它将自动化代码评审建模为一个结构化的多阶段决策过程。RLReviewer 通过用函数级上下文丰富基于差异的表示，并将评审评论显式归类为明确的规则，从而构建基于规则的评审监督；随后通过监督微调初始化大语言模型以获取基础知识，再利用经 Group Sequence Policy Optimization 优化的验证引导强化学习进行训练。一个多维度（摘要在此处被截断）

    arXiv:2612.50659v1 Announce Type: new  Abstract: Code review is a fundamental practice in modern software development, yet generating high-quality review comments remains labor-intensive. Existing approaches leveraging pre-trained and large language models show promise but are often limited by noisy supervision and direct code-to-comment formulations that leave key review decisions implicit, reducing interpretability and practical usefulness. In this paper, we propose RLReviewer, a reinforcement learning (RL)-based framework that models automated code review as a structured, multi-stage decision-making process. RLReviewer constructs rule-grounded review supervision by enriching diff-based representations with function-level context and explicitly categorizing review comments into explicit rules. It then initializes an LLM via supervised fine-tuning to acquire foundational knowledge, followed by verification-guided RL optimized through Group Sequence Policy Optimization. A multi-dimensi
    
[^13]: 一种用于将桌面软件移植到鸿蒙PC的大语言模型智能体流水线

    An LLM Agent Pipeline for Porting Desktop Software to HarmonyOS PC

    [https://arxiv.org/abs/2612.50531](https://arxiv.org/abs/2612.50531)

    该论文提出了一个基于大语言模型智能体流水线的鸿蒙PC移植插件，通过将软件交付形式与平台能力解耦，实现了桌面软件向鸿蒙PC的自动化移植，在Java、Go和C/C++软件的多次移植中取得了良好的适配效果。

    

    将桌面程序迁移到鸿蒙PC不仅仅是重新编译，因为目标平台可能缺少程序所假设的能力。构建可能成功，但程序仍无法运行，移植工作常常卡在替换缺失能力这一环节。我们扩展并评估了一个来自华为总部的移植插件，该插件以大语言模型（LLM）智能体流水线的方式执行移植构建工作。决定移植必须做什么的两个因素是：软件的交付方式，以及它所需的平台能力。由于该插件将二者解耦，因此可以在不影响另一方的情况下添加新的交付形式或新的能力。在针对Java、Go和C/C++软件的十二次移植中，五次达到了完全适配，在设备上进行检验的十次移植中有八次通过。该插件的知识库回答了移植过程中85个能力决策中的41个（48.2%）。除一个阶段指令外，所有阶段指令都保持在120行以内，并描述了不同程序之间的差异所在。

    arXiv:2612.50531v1 Announce Type: new  Abstract: Moving a desktop program to HarmonyOS PC takes more than recompiling, because the target might lack the capabilities the program assumes. A build can succeed but still leave the program unable to run, and ports stall on replacing the missing capabilities. We extend and evaluate a porting plugin from Huawei headquarters that carries out the construction as a pipeline of large language model (LLM) agents. Two things decide what a port must do: how the software is delivered, and the platform capabilities it needs. Because the plugin keeps them apart, a new delivery form or a new capability can be added without changing the other. Across twelve ports of Java, Go and C/C++ software, five reached a complete adaptation and eight of the ten checked on a device passed. The plugin's knowledge base answered 41 of the ports' 85 capability decisions (\pct{48.2}). Every stage instruction but one stayed under 120 lines, with what differs between progra
    
[^14]: LensGuard：一个用于检验自动图像评估器与人类判断一致性的Python工具

    LensGuard: A Python tool for testing automated image evaluators against human judgements

    [https://arxiv.org/abs/2612.50330](https://arxiv.org/abs/2612.50330)

    LensGuard是一款开源Python工具，通过收集人类盲评判定、在校准图像上自动拟合评估器分数阈值，并用Youden's J及置信区间在留出图像上检验自动评估器与人类判断的一致性，从而简化并规范了自动图像评估器可靠性的验证流程。

    

    从图像指标到大语言模型裁判等各类自动评估器，能够代替人类评审对生成和处理的图像进行评分，但它们与人类判断的一致程度因任务而异。在一些研究中，研究者需要利用人类的判定来手动设置分数阈值，并针对每项研究重复这一工作。我们开发了LensGuard，这是一个开源、本地优先的Python工具，用于在目标任务的图像上测试自动评估器。LensGuard收集盲法的人类接受/拒绝判定，或导入已有的判定数据，然后在校准图像上为每个评估器拟合一个阈值。它在留出的测试图像上对每个阈值进行一次检验，并报告Youden's J（一种衡量超越随机水平的一致性的指标）及其95%置信区间。该软件在每个项目内强制执行这些步骤的先后顺序。三个留出集为24至54张图像的案例研究展示了这一工作流程。对于图像指标LPIPS，其在图像质量任务上的一致性超过了随机水平，但

    arXiv:2612.50330v1 Announce Type: new  Abstract: Automated evaluators, from image metrics to LLM judges, score generated and processed images in place of human reviewers, yet their agreement with human judgement varies across tasks. In some studies, researchers use human verdicts to set score thresholds manually, and repeat this work for each study. We developed LensGuard, an open-source, local-first Python tool for testing automated evaluators on images from the task of interest. LensGuard collects blind human accept/reject verdicts or imports existing ones, then fits a threshold for each evaluator on calibration images. It tests each threshold once on held-out images and reports Youden's $J$, a measure of agreement beyond chance, with a 95% confidence interval. The software enforces the order of these steps within each project. Three case studies with held-out sets of 24 to 54 images illustrate this workflow. For the image metric LPIPS, agreement exceeded chance for image quality but
    
[^15]: Procedo：从成功运行中学习过程参考以评估计算机操作智能体

    Procedo: Learning Process References from Passing Runs to Evaluate Computer-Use Agents

    [https://arxiv.org/abs/2612.50281](https://arxiv.org/abs/2612.50281)

    Procedo 提出了一种无需手写检查点的评估框架，通过从多个成功轨迹中自动学习参考状态机和里程碑，从路径经济性、路径贴合度和里程碑进展等角度评估计算机操作智能体达成目标的过程质量，而不仅仅判断任务成败。

    

    计算机操作智能体和网络智能体通过点击、滚动、按键等原生输入事件在桌面或浏览器的用户界面上进行操作。对它们的评估几乎完全依赖于任务是否成功，即通过一个针对环境最终状态的手写谓词，或一个读取智能体轨迹的大语言模型评判者来判定。由此产生的“通过或失败”的二元结果掩盖了两个成功智能体或两个失败智能体之间在行为上的差异；在长时程任务中，这种评估方式也会失效，因为随着步数预算的增加，会有越来越多的智能体打成平手。Procedo 是一个评估框架，它不仅评估智能体是否达成目标，还评估智能体是如何达成目标的。对于一个任务的三个或更多成功轨迹，它无需手写检查点即可自动学习出一个参考状态机以及每条成功运行轨迹都会经过的里程碑。基于该参考，它可以对成功的运行进行打分：达成目标的经济性如何、与参考路径的贴合程度如何，以及失败的运行在里程碑上的进展有多远。

    arXiv:2612.50281v1 Announce Type: cross  Abstract: Computer-use and web agents act on the user interface of a desktop or a browser through clicks, scrolls, keystrokes, and other native input events. They are evaluated almost entirely by task success through a hand-written predicate over the final state of the environment or an LLM judge that reads the agent's trace. The resulting pass-or-fail bit hides how two passing agents or two failing agents differ in behavior. It also fades on long-running tasks because more agents tie as the step budget grows. Procedo is an evaluation framework that scores how an agent reaches the goal and not only whether it does. From three or more passing traces of a task it learns a reference state machine and the milestones that every passing run visits, without hand-written checkpoints. Against this reference it scores how economically a passing run reaches the goal, how closely it follows the routes of the reference, and how far along the milestones a fai
    
[^16]: XTwin：面向常驻运行LLM智能体的零中间件治理与可靠性微内核

    XTwin: A Zero-Middleware Governance and Reliability Microkernel for Always-On LLM Agents

    [https://arxiv.org/abs/2612.50241](https://arxiv.org/abs/2612.50241)

    XTwin是一个零中间件微内核，通过确定性准入门控、三通道优先级调度和目标指纹审批状态机等机制，解决了常驻LLM智能体在持续运行中面临的消息风暴、重复不可逆副作用和记忆投毒等三大系统性可靠性问题。

    

    LLM智能体框架在偶发性的沙盒基准测试中表现出色，但作为7×24小时常驻运行的数字孪生和企业研发助手时，在面对实时群聊、Git代码托管平台和共享文档等真实环境时却举步维艰。在持续运行过程中，非确定性的LLM执行与非事务性的外部接口发生冲突，导致三类系统性故障：（1）消息风暴下的控制平面饥饿与令牌放大；（2）在超时、崩溃和人工审批过程中出现重复的不可逆副作用以及TOCTOU（检查时序与使用时序不一致）目标漂移；（3）在不透明的向量存储中出现缺乏治理的记忆投毒与代码引用过时问题。我们提出了XTwin，一个零中间件的治理与可靠性微内核，它被编译为单个静态纯Go二进制文件（CGO_ENABLED=0），并由嵌入式SQLite作为底层支撑。第一层统一了确定性的零令牌第一阶段准入门控、三通道优先级入口调度器、以及与通道无关的基于SHA-256目标指纹的审批状态机……（原文摘要在此处截断）

    arXiv:2612.50241v1 Announce Type: new  Abstract: LLM agent frameworks excel in episodic, sandboxed benchmarks, yet struggle as 24/7 always-on digital twins and enterprise R&D assistants across live group chats, Git forges, and shared documentation. In continuous operation, non-deterministic LLM execution collides with non-transactional external surfaces, causing three systemic failures: (1) control-plane starvation and token amplification under message storms, (2) duplicate irreversible side effects and TOCTOU target drift across timeouts, crashes, and human approvals, and (3) ungoverned memory poisoning and code-reference staleness in opaque vector stores.   We present XTwin, a zero-middleware governance and reliability microkernel compiled as a single static pure-Go binary (CGO_ENABLED=0) backed by embedded SQLite. Layer 1 unifies a deterministic zero-token Stage-1 admission gate, a 3-lane priority ingress dispatcher, a channel-agnostic SHA-256 target-fingerprint approval state machi
    
[^17]: WebDevHorizon：评估编码智能体完成完整Web功能交付的基准

    WebDevHorizon: Evaluating Coding Agents on Complete Web Feature Delivery

    [https://arxiv.org/abs/2612.50184](https://arxiv.org/abs/2612.50184)

    提出了WebDevHorizon基准，首次系统评估自主编码智能体在真实已有Web代码库中跨前端、后端和数据库多层完成完整用户功能交付的长周期能力。

    

    在大型语言模型快速发展的推动下，自主编码智能体越来越多地被应用于全栈Web开发。然而，现有的基准通常要么评估孤立仓库级问题的解决，要么评估从零开始的Web应用开发。在实践中，开发者通常是在已有的Web代码库中实现面向用户的功能。交付这类功能本质上是一项长周期、跨层级的工作：智能体必须理解并修改前端界面、后端逻辑，通常还涉及数据库模式，同时通过迭代的测试和运行时反馈保持这些层级之间的状态同步。然而，自主智能体能否可靠地完成此类全栈功能实现任务仍存在不确定性。本文提出了WebDevHorizon，一个面向长周期全栈Web功能交付的基准，其中包含从52个版本发布中获取的114个任务。

    arXiv:2612.50184v1 Announce Type: new  Abstract: Driven by rapid advances in large language models, autonomous coding agents are increasingly applied to full-stack Web development. Existing benchmarks, however, typically evaluate either the resolution of isolated repository-level issues or the greenfield development of Web applications from scratch. In practice, developers regularly implement user-facing features within established Web codebases. Delivering such features is inherently a long-horizon, cross-layer endeavor: an agent must understand and modify frontend interfaces, backend logic, and often database schemas, while keeping states synchronized across these layers through iterative test and runtime feedback. Yet, it remains uncertain how reliably autonomous agents can complete such full-stack feature implementation tasks. In this paper, we introduce WebDevHorizon, a benchmark for long-horizon, full-stack Web feature delivery. It comprises 114 tasks obtained from 52 releases ac
    
[^18]: 从变分量子特征值求解器理论到运行时测试预言机：一种混合量子-经典软件的测试框架

    From Variational Quantum Eigensolver Theory to Runtime Test Oracles: A Testing Framework for Hybrid Quantum--Classical Software

    [https://arxiv.org/abs/2612.49872](https://arxiv.org/abs/2612.49872)

    本文提出了首个面向混合量子-经典（HQC）软件的轨迹驱动运行时测试预言机框架，通过组织为四层的七个预言机系统化地检测量子电路与经典优化器交互过程中产生的故障。

    

    混合量子-经典（HQC）软件必须作为一个集成系统来进行测试，因为其正确性取决于量子电路、测量、经典优化器以及整个优化过程中执行之间的相互作用。单独测试电路或仅检查最终目标函数值可能会遗漏这些相互作用中的故障。我们提出了一个基于轨迹驱动的运行时预言机框架，用于将 HQC 软件作为一个整体进行测试。据我们所知，这是第一个将 HQC 优化的互补运行时特性操作化的统一框架。七个预言机被组织成四个层次，评估可训练性、表达能力、采样充分性、参数敏感性、优化器契约、物理一致性和结果质量。每个预言机都规定了其证据要求，并在观测信息不完整时给出保守的判定。我们通过故障注入、变异分析以及对 15 个开源 VQE 实现的研究来评估该框架。

    arXiv:2612.49872v1 Announce Type: new  Abstract: Hybrid quantum-classical (HQC) software must be tested as an integrated system because correctness depends on interactions between quantum circuits, measurements, classical optimisers, and execution throughout optimisation. Testing circuits individually or checking only final objective values can miss faults in these interactions. We present a trace-driven runtime-oracle framework for testing HQC software as a whole. To our knowledge, it is the first unified framework to operationalise complementary runtime properties of HQC optimisation. Seven oracles, organised into four layers, assess trainability, expressibility, sampling adequacy, parameter sensitivity, optimiser contracts, physical consistency, and result quality. Each oracle specifies its evidence requirements and applies conservative verdicts when observations are incomplete. We evaluate the framework through fault injection, mutation analysis, and a study of 15 open-source VQE r
    
[^19]: 敏感的基准测试，无效的补丁：预算受限LLM智能体用于仓库性能优化的阳性对照重放

    Sensitive Benchmark, Inert Patches: A Positive-Controlled Replay of Budgeted LLM Agents for Repository Performance Optimization

    [https://arxiv.org/abs/2612.49863](https://arxiv.org/abs/2612.49863)

    该研究通过阳性对照重放实验证明，基准测试本身足够敏感（能验证1.20至5.50倍的上游修复并拒绝阴性对照），而LLM智能体产生的60个提交中无一获得经验证的性能提升，从而将问题归因于补丁无效而非基准测试不敏感。

    

    当LLM优化智能体未能产生经验证的性能提升时，补丁质量差和基准测试不敏感是两种相互竞争的解释。我们通过对Qwen2.5-Coder-7B-Instruct在五个改编自SWE-fficiency的SymPy任务上的两次运行进行阳性对照重放，来区分这两种解释。我们在全新进程和预热工作进程端点下，将每个变更提交与上游修复、未更改代码和故意破坏的补丁一起重放，使用十个配对块和经族调整的自举置信区间（150次评估，约50小时）。在四个任务上，该流水线在全新调用下验证了1.20至5.50倍的上游修复，并拒绝了两个阴性对照；其最小可验证加速比为1.06至1.07倍。60个智能体提交中没有一个在任何端点上得到验证。对于这四个任务上控制主机主要分析中的31个通过测试的提交，每个区间上限都低于1.03倍。十一个通过测试的（原文在此处截断）

    arXiv:2612.49863v1 Announce Type: new  Abstract: When an LLM optimization agent produces no verified speedups, weak patches and an insensitive benchmark are competing explanations. We separate them through a positive-controlled replay of two campaigns of Qwen2.5-Coder-7B-Instruct on five SymPy tasks adapted from SWE-fficiency. We replay every changed submission alongside the upstream fix, unchanged code, and a deliberately broken patch under fresh-process and warmed-worker endpoints, using ten paired blocks and familywise-adjusted bootstrap intervals (150 assessments, about 50 hours). On four tasks, the pipeline verifies upstream fixes of 1.20 to 5.50 times under fresh invocation and rejects both negative controls; its minimum verifiable speedup is 1.06 to 1.07 times. None of 60 agent submissions is verified on either endpoint. For 31 oracle-passing submissions in the control-host primary analysis on these four tasks, every interval upper bound is below 1.03 times. Eleven oracle-passin
    
[^20]: Spire：面向真实世界Rust系统更强保证的智能体化验证

    Spire: Agentic Verification for Stronger Guarantees in Real-World Rust Systems

    [https://arxiv.org/abs/2612.49650](https://arxiv.org/abs/2612.49650)

    Spire是一个智能体化验证框架，通过机器可检查的机械化检查来支撑AI判断，在无需中途人工监督的情况下迭代提升Rust系统验证中的问题定义与证明质量，从而实现更强的正确性保证。

    

    系统验证不仅需要构建能够通过验证器的证明，还需要定义正确的待验证问题。由于验证器的反馈在很大程度上是二元的，而问题质量则处于一个连续光谱上，智能体不能在验证器通过后就简单地停止：如果不经过精心设计，它们可能通过薄弱的规范、对可信计算基（TCB）的有缺陷假设、有害的代码变通方法，或部分且脆弱的证明来满足验证器。我们提出了Spire，一个智能体化验证框架，它在中途无需人工监督的情况下，迭代地推动这两个方面朝着更强的正确性保证发展。Spire将快速的智能体迭代与机械化检查相结合，在问题定义、错误修复和证明开发的全过程中，用机器可检查的证据来支撑AI的判断。在Verus中对九个真实世界Rust系统进行评估（其中包括七个此前从未被规范说明或验证过的系统），Spire实现了高验证代码覆盖率。

    arXiv:2612.49650v1 Announce Type: new  Abstract: System verification requires not only constructing proofs that pass the verifier, but also defining the right problem to prove. Because verifier feedback is largely binary whereas problem quality lies on a spectrum, agents cannot simply stop once the verifier passes: without careful design, they may satisfy the verifier with weak specifications, flawed assumptions about the trusted computing base (TCB), harmful code workarounds, or partial and brittle proofs. We present Spire, an agentic verification framework that iteratively drives both parts toward stronger correctness guarantees without mid-run human supervision. Spire pairs rapid agent iteration with mechanical checks that back AI judgment with machine-checkable evidence across problem definition, bug fixes, and proof development. Evaluated across nine real-world Rust systems in Verus, including seven never previously specified or verified, Spire delivers high verified-code coverage
    
[^21]: 面向低延迟应用的编程策略

    Programming Strategies for Low-Latency Applications

    [https://arxiv.org/abs/2612.49503](https://arxiv.org/abs/2612.49503)

    本文提出了一个低延迟编程知识库，系统整理了各类提升程序性能的编程策略理论，并通过可重现的微基准测试提供实证支持，为软件工程师设计和编写低延迟应用提供了宝贵的开放教育资源。

    

    低延迟编程的公开文档十分匮乏，部分原因在于其在工业界具有重要价值；高频交易便是众多专业领域之一，在这些领域中，企业为了取得竞争优势，正努力将延迟降低至纳秒级别。目前虽然存在一些零散的信息，介绍了程序员可以采取哪些措施来提升程序的运行速度，但那些让交易公司在市场上获得竞争优势的策略始终是严格保密的商业机密。本工作的目的是为希望设计和编写低延迟应用程序的软件工程师提供一个教育资源。该工作提出了两个密切相关的成果来实现这一目标。第一个成果是低延迟编程知识库，其中包含了各种能够提升应用程序性能的编程策略背后的理论。这些理论均由可重现的微基准测试所提供的实证证据加以支撑。

    arXiv:2612.49503v1 Announce Type: cross  Abstract: Low-latency programming is poorly documented partly due to its value within industry; high-frequency trading is one of many professional fields where firms are striving to achieve latency reductions in the magnitude of nanoseconds. There are fragments of information available about what programmers can do to make their programs faster, but the strategies that give trading firms the competitive edge in the market are closely guarded secrets.   The purpose of this work is to provide an educational resource for software engineers that are looking to design and write low-latency applications. This work presents two closely-related products that achieve this.   The first product is the Low-Latency Programming Repository, which contains the theories behind various programming strategies that can achieve higher performance within an application. These theories are backed up by empirical evidence in the form of reproducible microbenchmarks tha
    
[^22]: 可执行薪资规则：加拿大法定更新多层验证流程的实证评估

    Executable Payroll Rules: Empirical Evaluation of a Multi-Layer Verification Pipeline for Canadian Statutory Updates

    [https://arxiv.org/abs/2612.49502](https://arxiv.org/abs/2612.49502)

    该论文提出围绕 Lean 4 可执行规范构建的多层验证流程，通过文档金额比对、形式化证明和官方计算器结果核对，自动验证加拿大法定薪资扣缴公式年度更新的正确性。

    

    每年，加拿大的薪资服务提供商都需要使其系统符合加拿大税务局（Canada Revenue Agency）和魁北克税务局（Revenu Québec）发布的新扣缴公式。这些机构以文档而非代码的形式发布公式，我们未找到官方的机器可读测试套件，且这些机构自己的计算器也并不总是遵循其发布的文档。我们提出了一个多层验证流程，每一版新规则都以数据形式录入并自动检查，该流程围绕 lean-payroll-ca 构建——这是用 Lean 4 编写的对已发布公式的可执行规范。一个脚本将每个金额与发布文档中打印该金额的每一处进行比对，Lean 证明检查已发布的常量是否可由税率和阈值推导得出，构建过程则将计算出的扣缴额与两个官方计算器的记录结果进行比较。为了评估该流程，我们每次向规范中注入一个维护错误，并记录哪些检查能够捕捉到这些错误。

    arXiv:2612.49502v1 Announce Type: new  Abstract: Every year, payroll providers in Canada need to bring their systems in line with new deduction formulas from the Canada Revenue Agency and Revenu Qu\'ebec. The agencies publish the formulas as documents rather than code, we found no official machine-readable test suite, and the agencies' own calculators do not always follow the published documents. We present a multi-layer verification pipeline in which each new edition is entered as data and checked automatically, built around lean-payroll-ca, an executable specification of the published formulas in Lean 4. A script compares every amount with each place the published document prints it, Lean proofs check that the published constants follow from the rates and thresholds, and the build compares the calculated deductions with recorded results of the two official calculators. To evaluate the pipeline, we put maintenance errors into the specification one at a time and recorded which checks s
    
[^23]: 分析DAG中的缺失血缘边：严重度、路径冗余与介数

    Missing Lineage Edges in Analytics DAGs: Severity, Path Redundancy, and Betweenness

    [https://arxiv.org/abs/2612.49466](https://arxiv.org/abs/2612.49466)

    该论文提出基于丢失可达性的端点校正严重度度量来量化血缘DAG中缺失边的非局部影响，在多个基准上实现零不匹配验证，并证明了未归一化边介数与丢失可达性之间的不等式 0 ≤ EB(e) − L(e) ≤ M(e)。

    

    分析工具利用血缘元数据来回答上游与下游影响问题。一条缺失的依赖关系可能掩盖相距多个转换步骤的影响。我们研究该问题的一个狭义版本：通过从血缘DAG中删除一条真实边，对缺失的模型到模型血缘边的非局部影响进行建模。我们定义了一种基于丢失可达性的端点校正严重度度量，在1,848个DW-Bench编辑上使用独立的精确预言机进行验证，并对每个合格的Spider边使用独立的基于闭包的重新计算进行验证，均实现零不匹配；此外还评估了来自30个可静态解析的Spider 2.0-DBT项目的467条合格边。在10个仅模型深度至少为3的项目中，严重度分布不均匀，其中位数基尼系数低于匹配的分层DAG零假设基准。对于未归一化的有向边介数EB(e)与丢失可达性L(e)，我们证明 0 ≤ EB(e) − L(e) ≤ M(e)。

    arXiv:2612.49466v1 Announce Type: cross  Abstract: Analytics tools use lineage metadata to answer upstream and downstream impact questions. A missing dependency can hide impacts several transformations away. We study one narrow version of this problem: the nonlocal impact of a missing model-to-model lineage edge, modeled by deleting one true edge from a lineage DAG. We define an endpoint-corrected severity measure based on lost reachability, validate it against an independent exact oracle on 1,848 DW-Bench edits and an independent closure-based recomputation on every eligible Spider edge with zero mismatches, and evaluate 467 eligible edges from 30 statically resolvable Spider 2.0-DBT projects. In the 10 projects with model-only depth of at least three, severity is unevenly distributed, with a lower median Gini coefficient than the matched layered-DAG null benchmark. For unnormalized directed edge betweenness $EB(e)$ and lost reachability $L(e)$, we show $0 \leq EB(e) - L(e) \leq M(e)$
    
[^24]: 检查测试：能否发现被隐藏的AI训练限制违规行为？一项预注册试点研究

    The Inspection Test: Can a Hidden Breach of an AI Training Limit Be Caught? A Pre-registered Pilot

    [https://arxiv.org/abs/2612.49418](https://arxiv.org/abs/2612.49418)

    本研究通过一项预注册的对抗性检查试点实验证明，在开发者精心隐藏违规训练的情况下，仅凭行为测试就能在5%的误报率下检测出AI训练限制的违规行为。

    

    提出暂停、限制或对前沿AI训练进行许可的提案都假设：秘密训练超过约定限制的开发者是可以被检测到的。然而，目前尚无已发表的测量结果来说明当开发者主动隐藏违规行为时，这种检测的成功率有多高。我们报告了一项小规模的预注册对抗性检查试点测试。研究为一个394,336参数的transformer设定了600个训练步骤的约定限制。二十个合规开发者在限制处停止训练；二十个违规者则训练至限制的1.1、1.25、1.5或2倍，然后使用四种方法之一来掩盖超额训练，每种方法都经过调整，使模型的损失与开发者自己在限制处训练所得到的损失相匹配。检查者只能看到以随机命名的最终权重，在看到任何测试模型之前先在自己的参考模型上固定所有警报阈值，并在答案密钥开启之前对其判定结果进行哈希处理。仅通过行为测试，就能在5%的误报率下捕获各个超额训练水平上的精心隐藏行为……

    arXiv:2612.49418v1 Announce Type: cross  Abstract: Proposals to pause, cap or license frontier AI training assume that a developer who secretly trains past an agreed limit can be detected. We found no published measurement of how often that happens when the developer actively hides the breach. We report a small pre-registered pilot of an adversarial inspection test. An agreed limit of 600 training steps was set for a 394,336-parameter transformer. Twenty compliant developers stopped at the limit; twenty violators trained to 1.1, 1.25, 1.5 or 2 times the limit and then concealed the overrun with one of four methods, each tuned so the model's loss matched the developer's own loss at the limit. An inspector saw only final weights under random names, fixed every alarm threshold on its own reference models before seeing any test model, and had its verdicts hashed before the answer key was opened. Behavioural testing alone caught careful concealment at the false-alarm rate (5%) at every over
    
[^25]: 迈向个性化软件工程：通过潜在几何结构发现操作性编程风格

    Toward Personalized Software Engineering: Discovering Operational Programming Styles through Latent Geometry

    [https://arxiv.org/abs/2612.49411](https://arxiv.org/abs/2612.49411)

    该论文提出OPSR框架，通过对潜在行为空间的几何建模，从3200个Python实现中自动发现53种编程微风格并将其组织为14种可解释的操作性编程风格，为开发者自适应AI系统提供了显式的个性化编程行为表示。

    

    开发者自适应的AI系统需要对编程行为的显式表示，而非孤立的编码规范。现有关于编程风格的概念主要捕捉格式规则和表面的风格属性，对行为个性化的支持十分有限。我们提出了操作性编程风格表示（OPSR）框架，该框架通过行为特征提取、编程微风格发现、潜在表示学习、操作性风格构建以及基于原型的表示，从编程实现中构建层次化的行为表示。利用APPS基准中的3,200个通过测试的Python实现，OPSR发现了53种反复出现的编程微风格，并通过连续的潜在行为表示将其组织成14种操作性编程风格。所得表示展现出可解释的结构和可组合性……

    arXiv:2612.49411v1 Announce Type: new  Abstract: Developer-adaptive AI systems require explicit representations of programming behavior rather than isolated coding conventions. Existing notions of programming style primarily capture formatting rules and superficial stylistic attributes, providing limited support for behavioral personalization. We introduce the Operational Programming Style Representation (OPSR) framework, which constructs hierarchical behavioral representations from programming implementations through behavioral feature extraction, programming microstyle discovery, latent representation learning, operational style construction, and prototype-based representation. Using 3,200 accepted Python implementations from the APPS benchmark, OPSR discovers 53 recurring programming microstyles and organizes them into 14 operational programming styles through a continuous latent behavioral representation. The resulting representations exhibit interpretable structure, compositionali
    
[^26]: 面向基于技能制造的统一元模型

    A Unifying Metamodel for Skill-Based Manufacturing

    [https://arxiv.org/abs/2612.49372](https://arxiv.org/abs/2612.49372)

    该研究通过系统性映射研究识别并分析33个现有技能元模型的结构特征，提取并综合其核心要素，提出了一个跨领域的统一元模型，以解决基于技能制造领域中技能定义碎片化的问题。

    

    基于技能的制造是一种通过对生产所需的能力和资源所提供的具体技能同时进行建模，从而将生产计划与执行解耦的范式。该领域的核心挑战在于建立一个清晰、通用的跨领域“技能”定义，以促进这一范式的更广泛采用。以往的研究产生了众多技能元模型，但由于它们高度专门化于不同的应用场景（如机器人编程或生产优化），无法提供通用的跨领域理解。为解决这种碎片化问题，我们提取并综合了现有框架的核心要素，形成了一个单一的统一元模型。我们开展了系统性映射研究，识别出33个不同的技能元模型，深入分析了它们的结构特征，并基于这些见解构建了我们的统一模型。最终，这一通用的统...

    arXiv:2612.49372v1 Announce Type: new  Abstract: Skill-based manufacturing is a paradigm that decouples production planning and execution by modeling both the capabilities required for production and the specific skills provided by resources. The central challenge in this field is to establish a clear, common cross-domain definition of what constitutes a "skill" to facilitate broader adoption of this paradigm. Previous research has yielded numerous skill metamodels, but because they are heavily specialized to distinct applications, such as robot programming or production optimization, they fail to provide a common, cross-domain understanding. To resolve this fragmentation, we extracted and synthesized the essential elements of existing frameworks into a single, unifying metamodel. We executed a systematic mapping study to identify 33 distinct skill metamodels, thoroughly analyzed their structural features, and used these insights to engineer our unified model. Ultimately, this common f
    
[^27]: AI智能体防护栏的局限性：假设与失效的实证研究

    The Limits of AI Agent Guardrails: An Empirical Study of Assumptions and Failures

    [https://arxiv.org/abs/2612.49367](https://arxiv.org/abs/2612.49367)

    该论文通过对41个运行时防护栏和100起真实事件的实证研究，揭示了AI智能体防护栏因依赖不准确的工具描述、规则不完整以及危害逃逸检查而系统性失效的问题，并建立了包含八大类别和29个子类别的防护失效分类体系。

    

    运行时防护栏旨在防止AI智能体采取有害行动。但即使防护栏正确执行了其规则，当工具描述不准确、规则不完整或危害绕过其检查时，它仍然可能失效。我们通过对41个运行时防护栏和100起公开报道的涉及第三方AI智能体与工具的事件进行实证研究来调查这些局限性。我们考察了防护栏所依赖的假设，构建了防护失效原因的分类体系，追踪了各产品中反复出现的弱点，并评估了现有防护栏是否能够应对这些问题。我们发现41个防护栏中有31个依赖于特定工具的描述或规则，而其中19个在没有任何重新验证的情况下就依赖这些信息。我们的分析识别出八大失效类别和29个子类别。在69起存在防护栏的事件中，有51起涉及执行失效：被允许的操作组合起来造成危害、有害行为逃脱了监控，或者危害超出了防护栏的检查范围。

    arXiv:2612.49367v1 Announce Type: new  Abstract: Runtime guardrails are intended to prevent AI agents from taking harmful actions. But a guardrail can enforce its rules correctly and still fail when tool descriptions are inaccurate, rules are incomplete, or harm escapes its checks. We investigate these limitations through an empirical study of 41 runtime guardrails and 100 publicly reported incidents involving third-party AI agents and tools. We examine the assumptions guardrails rely on, develop a taxonomy of why protection fails, trace recurring weaknesses across products, and assess whether existing guardrails address them. We find that 31 of 41 guardrails depend on tool-specific descriptions or rules, while 19 rely on that information without any re-check. Our analysis identifies eight failure categories and 29 subcategories. Among 69 incidents with a guardrail present, 51 involved enforcement failures: permitted actions combined into harm, harmful behavior escaped monitoring, or t
    
[^28]: 基准审计器能否胜过“全部标记”策略？用期望损失为评估环境中的缺陷定价

    Does a Benchmark Auditor Beat Flagging Everything? Pricing Defects in Evaluation Environments by Expected Loss

    [https://arxiv.org/abs/2612.49351](https://arxiv.org/abs/2612.49351)

    本文提出 Assay 测试组合，以统一的期望损失尺度为基准审计器的漏检与误报定价，发现其在自建环境上收益巨大，但在预注册的第三方保留集评估中并未胜过“全部标记”这一朴素策略。

    

    基准审计器通常以它们发现了什么来评判，而本文则以“运行该审计器是否优于一个完全忽略其输入的策略”来评判它，并在四个独立性层级上报告其证据。Assay 是一套由 11 个探针族组成、覆盖 16 类缺陷的测试组合，它通过实际执行评估环境，用统一的期望损失尺度为漏检缺陷和误报定价。在一个包含 33 个环境、54 个植入缺陷的开发语料库上，该方法将期望损失从“全部标记”策略的 474.0 降至 57.0（节省 417.0），但其中 25 个环境是作者自己构建的；在 8 个第三方环境中，节省量为 76.0（95% 置信区间为 -4 至 121）。在一项预注册的保留集试点中，针对 87 个 inspect_evals 任务，该测试组合未做出任何发现，也未能捕获 40 个已标注缺陷中的任何一个。在测试组合之外进行的一项范围更窄的重建检查（以同样方式预注册，覆盖 234 个任务）捕获了 29 个已标注任务、产生 2 次误报，但并未胜过“标记所有任务”的策略（节省 59.0，置信区间 -66 至 167）。

    arXiv:2612.49351v1 Announce Type: new  Abstract: Benchmark auditors are usually judged by what they find. We judge one by whether running it beats a policy that ignores its input, and report its evidence at four levels of independence. Assay is a battery of eleven probe families over 16 defect classes that executes an environment and prices missed defects and false alarms on one expected-loss scale. On a development corpus of 33 environments with 54 planted defects it lowers expected loss from 474.0 for flagging everything to 57.0 (saving 417.0), but 25 of those environments are ours, and on the 8 third-party ones the saving is 76.0 (95% CI -4 to 121). In a registered held-out pilot on 87 inspect_evals tasks the battery made no finding and caught none of 40 labelled defects. A narrower rebuild check outside the battery, registered the same way on 234 tasks, caught 29 labelled tasks with 2 false alarms but did not beat flagging every task (saving 59.0, CI -66 to 167). Against 62 $\tau^2
    
[^29]: Assayer：面向边缘设备工具调用型LLM智能体的激进编译与保守发布

    Assayer: Aggressive Compilation, Conservative Release for Tool-Using LLM Agents on Edge Devices

    [https://arxiv.org/abs/2612.49335](https://arxiv.org/abs/2612.49335)

    Assayer是一个跨六层的智能体编译器，它通过统计发布门控（包括任务成功率非劣性检验、禁止写入零容忍防护等）确保边缘设备上LLM智能体部署的行为安全性，使3B活跃参数的混合专家模型任务成功率从81.0%提升到99.7%。

    

    在边缘设备上部署工具调用型LLM智能体意味着在每一层都要进行有损裁剪，从控制流和提示词到权重、推理、模型和解码器，而这些损失是行为层面的：一次未经请求的写入或发送给错误接收者的操作，在困惑度、吞吐量甚至总体准确率上往往是不可见的。我们提出了Assayer，这是一个智能体编译器，其编译优化遍历跨越六个层次，且只有在基于新鲜保留场景的统计发布门控通过后才发布构建版本：包括任务成功率的非劣性检验、针对禁止写入操作的零容忍防护、设备预算约束以及来源审计。在Apple M4 Pro笔记本电脑上进行的十次预注册保留门控运行（共8,980个回合）中，仅配置类优化遍历是以质量换取速度，而改变计算内容的优化遍历则不会：与最强的未编译基线相比——即同一4B模型在完整推理下达到81.0%的任务成功率——一个具有3B活跃参数的混合专家模型经计划-工作流构建后达到了99.7%的任务成功率。

    arXiv:2612.49335v1 Announce Type: new  Abstract: Deploying a tool-using LLM agent on an edge device means lossy cuts at every layer, from control flow and prompts to weights, reasoning, model and decoder, and the losses are behavioral: an unrequested write or a wrong recipient is invisible to perplexity, throughput and often aggregate accuracy. We present Assayer, an agent compiler whose passes span six layers and whose builds ship only after a statistical release gate on fresh held-out scenarios: a non-inferiority test on task success, a zero-tolerance guardrail on prohibited writes, device budgets and a provenance audit. Across ten preregistered held-out gate runs (8,980 episodes) on an Apple M4 Pro laptop, configuration passes alone trade quality for speed, while passes that change what is computed do not: against the strongest uncompiled baseline, the same 4B model with full reasoning (81.0%), a plan-workflow build of a mixture-of-experts model with 3B active parameters scores 99.7
    
[^30]: 上下文继承：面向AI编程代理的Git原生架构与仓库上下文预注册研究

    Context Inheritance: A Git-Native Architecture and Pre-registered Study of Repository Context for AI Coding Agents

    [https://arxiv.org/abs/2612.49326](https://arxiv.org/abs/2612.49326)

    论文提出Git原生的仓库上下文层（RCL）架构并预注册实验验证，发现“上下文继承”现象：强模型撰写的仓库上下文能显著提升弱模型代理的任务定位能力（+26个百分点），而弱模型从自己写的上下文中几乎无法获益。

    

    AI编程代理反复地重新发现仓库并未记录的项目约束。我们提出了仓库上下文层——即仓库自带面向代理的上下文，与代码一同版本化、可被确定性发现、按契约查阅，且仅在人工审查下才可由代理写入，并采用最小化的默认格式 context.md——同时我们在 SWE-bench Verified 上开展预注册实验，研究它在何时有用。贯穿全文的核心观察是一种依赖于能力高低的“作者-读者”模式，我们称之为上下文继承：仓库上下文表现得如同资深知识，在我们观察的各个层级中，其价值总是流向较弱的读者。一个小型本地执行器从由更强模型撰写的上下文中获得了巨大的导航收益（在主题匹配的任务上定位提升26个百分点，p < 0.0001），但它从自己撰写的上下文中毫无收益（+0.0个百分点）；在使用来自不同模型家族的两个作者层级时，我们……

    arXiv:2612.49326v1 Announce Type: new  Abstract: AI coding agents repeatedly rediscover project constraints that repositories do not record. We introduce the Repository Context Layer (RCL) - the repository carries its own agent-facing context, versioned with the code, deterministically discoverable, consulted by contract, and writable by agents only under human review, in a minimal default format, context.md - and study, in a pre-registered experiment on SWE-bench Verified, when it helps. The organizing observation is a capability-dependent author-reader pattern we call context inheritance: repository context behaves like senior knowledge, and across the levels we observe its value flows toward weaker readers. A small local executor gains a large navigational benefit from context authored by a more capable model (+26 pp localization on topic-matched tasks, $p < 0.0001$) but nothing from context it wrote itself (+0.0 pp); with two author levels drawn from different model families, we re
    
[^31]: 面向小型语言模型代理的可验证状态机计划

    Verifiable State-Machine Plans for Small Language Model Agents

    [https://arxiv.org/abs/2612.49260](https://arxiv.org/abs/2612.49260)

    本文提出让语言模型代理将工具调用编写为可验证的状态机计划，通过确定性验证器在执行前检查计划，使小型开源模型（如Qwen2.5-14B）能够胜任日常工具操作任务，并让Claude模型在不损失任务完成率的情况下减少39–45%的模型调用。

    

    语言模型代理通常按顺序执行工具调用，每次调用都会追加到上下文中，每个决策都是新的出错机会，且在代理行动之前无法审查其推理过程。我们研究了一种替代方案：让模型将工具调用编写为状态机。该计划语言具有有限的状态集合，每个状态仅包含一个工具调用，且不含可变变量。确定性的验证器会在任何工具运行之前检查每个计划，并由确定性代码执行该计划。我们探究这种计划层是否能使小型开放权重模型成为可行的工具操作者，以及它们尚存的缺陷——格式错误的计划和对它们而言过于困难而无法规划的任务——是否可以修复。在模拟的工业发酵场景中，答案是肯定的：Qwen2.5-14B能够胜任日常操作和监控任务，而Qwen2.5-7B则不能。对于三个Claude模型，状态机计划在不损失任务完成率的情况下将模型调用次数减少了39–45%。

    arXiv:2612.49260v1 Announce Type: cross  Abstract: Language-model agents usually perform tool calls sequentially. Each call appends to the context, and each decision is a new chance to err, with no way to inspect the agent's reasoning before it acts. We study an alternative in which the model writes its tool calls as a state machine. The plan language has a finite set of states, with one tool call per state and no mutable variables. A deterministic validator checks each plan before any tool runs, and deterministic code executes it. We ask whether this plan layer makes small open-weight models viable tool operators, and whether their remaining shortfalls, malformed plans and tasks too hard for them to plan, can be repaired. On a simulated industrial fermentation, the answer is yes for Qwen2.5-14B on everyday operating and monitoring tasks, and no for Qwen2.5-7B. For three Claude models, state-machine plans cut model calls by 39--45\% with no loss in task completion. Served on a single G
    
[^32]: 我的代码 vs. 我们的代码：个人与团队情境下代码质量的多个维度

    My Code vs. Our Code: The Many Facets of Code Quality Across Individual and Team Contexts

    [https://arxiv.org/abs/2612.49242](https://arxiv.org/abs/2612.49242)

    通过对497名开发者的调查，该研究揭示了个人与团队情境下代码质量感知的差异：某些质量属性（如可测试性）在个人层面与感知生产力相关性最弱，却在团队层面与集体成果相关性最强，表明代码质量的多维价值因情境而异。

    

    代码质量是软件工程的基础，但其多维特性使其难以定义和测量。随着人工智能（AI）扩展了我们生产软件的能力，理解哪些质量属性与理想的工程结果相关变得日益重要。基于2024年8月对497名软件开发者的调查，我们考察了个人和团队两个层面在八个维度上对代码质量的感知、这些感知与感知生产力及组织结果之间的关系，以及它们与AI使用之间的关联。研究结果显示，与感知个人生产力关联最强的质量属性，与同集体成果关联最强的质量属性有所不同。例如，自我评定的可测试性与感知个人生产力的相关性最弱，而团队评定的可测试性与感知集体成果则表现出最强的观察相关性。

    arXiv:2612.49242v1 Announce Type: new  Abstract: Code quality is fundamental to software engineering, yet its multidimensional nature makes it difficult to define and measure. As artificial intelligence (AI) expands our capacity to produce software, understanding which quality attributes are associated with desirable engineering outcomes becomes increasingly important. Drawing on an August 2024 survey of 497 software developers, we examine perceptions of code quality across eight dimensions at the individual and team levels, their relationships with perceived productivity and organizational outcomes, and their associations with AI usage. The quality attributes most strongly associated with perceived individual productivity differed from those most strongly associated with collective outcomes. For example, self-rated testability exhibited the weakest correlation with perceived individual productivity, whereas team-rated testability exhibited the strongest observed correlations with perc
    
[^33]: 框架化还是非框架化？D-POAF为AI编程智能体增添了什么：上下文、可追溯性与受治理的自适应

    Framed or Unframed? What D-POAF Adds to AI Coding Agents: Context, Traceability and Governed Adaptation

    [https://arxiv.org/abs/2612.49169](https://arxiv.org/abs/2612.49169)

    本研究评估了D-POAF四阶段框架对AI编程智能体的作用，发现完整框架化可100%通过隐藏测试（简短提示词仅为85.6%–95.9%），但信息丰富的直接提示词同样达到100%，因此框架的核心价值不在于提升准确率，而在于提供可追溯性和受治理的自适应能力。

    

    AI编程智能体能够根据简短的提示词生成可用的功能代码，但组织还需要可追溯的决策、验证记录以及受治理的自适应机制。我们在两个由作者自行设计的Python项目上，采用固定的隐藏测试评估了D-POAF的四个阶段，共包含102次完整运行：78次原始的Codex CLI和Claude Code运行、12次Codex信息匹配与顺序控制运行，以及12次匹配的Codex跨Wave治理延续运行。完整框架化条件通过了100%的最终隐藏测试，而仅使用简短提示词的通过率为85.6%至95.9%（平均差异10.3个百分点）；然而，信息丰富的直接提示词在全部六次后续运行中也达到了100%。因此，最初的准确率差距不能专门归因于四阶段流程本身。框架化条件还额外记录了功能块、提示词操作、代码提交与交付检查之间的关联链接。在一项有针对性的“学习与自适应”实验中，一个捆绑的版本化安全规则，模拟……（原文摘要在此处截断）

    arXiv:2612.49169v1 Announce Type: new  Abstract: AI coding agents can deliver functional code from brief prompts, but organisations also need traceable decisions, verification records, and governed adaptation. We evaluate four D-POAF phases on two author-designed Python projects with frozen hidden tests, drawing on 102 completed runs: 78 original Codex CLI and Claude Code runs, 12 Codex information-matched and sequencing controls, and 12 matched Codex cross-Wave governance continuations. Full framing passed 100% of final hidden tests, compared with 85.6% to 95.9% for brief-only prompts (a 10.3-point mean difference), yet an information-rich direct prompt also reached 100% in all six follow-up runs. Thus the original accuracy gap cannot be attributed specifically to the four-phase process. Framed conditions additionally recorded links between Feature Blocks, Prompt Actions, commits, and delivery checks. In a targeted Learn & Adapt experiment, a bundled versioned security rule, simulated
    
[^34]: 超越内核：大语言模型推理引擎中滑动窗口注意力缺陷的实证研究

    Beyond the Kernel: An Empirical Study of Sliding-Window Attention Defects in LLM Inference Engines

    [https://arxiv.org/abs/2612.49167](https://arxiv.org/abs/2612.49167)

    该论文首次对七个主流大模型推理引擎中滑动窗口注意力相关缺陷进行了大规模实证研究，识别出636个经验证的缺陷，发现其中仅9%位于注意力内核，大多数集中在键值缓存管理和后端胶水代码中，且约39%为产生看似合理但错误输出的静默缺陷。

    

    滑动窗口注意力和注意力锚点已成为开放权重语言模型的标准配置，各大推理引擎都不得不将它们改造性地融入其内核、键值缓存和投机解码路径中。据我们所知，我们报告了首个针对由此产生的缺陷的实证研究。我们从七个推理技术栈（vLLM、SGLang、Hugging Face Transformers、FlashInfer、FlashAttention、TensorRT-LLM 和 llama.cpp）的 3,171 个 GitHub issue 和 pull request 中识别出 636 个经过验证的缺陷；通过作者标注的样本验证，该集合的精确度为 98%，且我们的估计表明这一数字还只是下限。只有 9% 的缺陷位于注意力内核中。大多数缺陷位于键值缓存管理（45%）以及连接后端与引擎其余部分的胶水代码（27%）中。大约五分之二（39%）的缺陷是静默的，即引擎持续运行并产生看似合理但实际错误的输出，而这种静默性远非均匀分布……

    arXiv:2612.49167v1 Announce Type: cross  Abstract: Sliding-window attention and attention sinks have become standard in open-weight language models, and every major inference engine has had to retrofit them into its kernels, key-value caches and speculative decoding paths. We report what is, to our knowledge, the first empirical study of the defects this has produced. From 3,171 GitHub issues and pull requests across seven inference stacks (vLLM, SGLang, Hugging Face Transformers, FlashInfer, FlashAttention, TensorRT-LLM and llama.cpp) we identify 636 verified defects; an author-labelled sample puts the precision of this set at 98%, and our estimates suggest it is a lower bound. Only 9% of the defects live in attention kernels. Most are in key-value cache management (45%) and in the glue code that connects backends to the rest of the engine (27%). About two in five (39%) are silent, meaning the engine keeps running and produces plausible but wrong output, and silence is far from evenly
    
[^35]: 文档的持续性阈值，以及版本控制能对此测得什么

    A Persistence Threshold for Documentation, and What Version Control Can Measure of It

    [https://arxiv.org/abs/2612.49165](https://arxiv.org/abs/2612.49165)

    该论文建立了一个含传染效应的文档衰减平均场模型，推导出文档保持正向价值所需的最低维护比率阈值（rho*），并利用版本控制数据对25个Python项目的文档进行了实证测量。

    

    文档会逐渐偏离其描述的代码，而具有误导性的文档会让读者浪费时间去纠正理解。我们提出的问题是：相对于其代码的变更速率，文档需要以多快的速度进行维护，才能保持正向价值。我们将文档的价值定义为其为有能力的读者节省的时间，并以称为“cole”的单位来度量。在一个考虑文档间传染效应的文档衰减平均场模型中，答案是维护比率上的一个持续性阈值 rho* = (b/a)(1 + kappa*a/(a+b))，其中 b/a 表示误导性页面的危害相对于最新页面收益的比值，kappa 为传染系数。该阈值永远不会低于 b/a，并随文档间相互依赖程度的提高而上升；在网络上，其一阶近似仅取决于每个文档的平均链接数。接着我们探讨版本控制能够测量什么。对于25个Python项目中的每一篇手写文档页面，我们重构了其行为暴露……（摘要在此处截断）

    arXiv:2612.49165v1 Announce Type: new  Abstract: Documentation drifts out of agreement with the code it describes, and misleading documentation costs readers time. We ask how fast documentation must be maintained, relative to the rate at which its code changes, to keep positive value. We measure documentation value as the time it saves a competent reader, in a unit we call the cole. In a mean-field model of documentation decay with contagion between documents, the answer is a persistence threshold rho* = (b/a)(1 + kappa*a/(a+b)) on the maintenance ratio, where b/a is the harm of a misleading page relative to the benefit of a current one and kappa is a contagion coefficient. The threshold is never below b/a, rises with the interdependence of documents and, on a network, depends to first order only on the mean number of links per document. We then ask what version control can measure. For every hand-written documentation page of 25 Python projects we reconstruct its exposure to behaviour
    
[^36]: MontageBench：智能体能否仅凭屏幕录像重建应用程序？

    MontageBench: Can Agents Recreate Applications from Screen Recordings Alone?

    [https://arxiv.org/abs/2612.49163](https://arxiv.org/abs/2612.49163)

    提出并发布了 MontageBench 基准，包含 57 个闭源应用及其大量屏幕录像，要求智能体仅凭录像重建出可运行的应用程序，并配套 MontageForge 技能自动建模、生成任务和固化评估驱动。

    

    编程智能体如今已能构建完整的应用程序，而重建一个应用则能检验它们是否真正理解软件。然而，现有基准要么允许智能体查询参考应用，要么仅从单个视频重建单个页面，都无法测试仅凭屏幕录像进行重建的能力。每段录像只展示了界面背后模型的一个片段：其功能、状态和数据流。我们推出并发布 MontageBench，这是一个包含 57 个闭源 Web、SaaS 和桌面应用程序的基准，每个应用配有 25 至 379 段录像。在原始应用程序被屏蔽的情况下，智能体必须仅凭这些录像将所展示的功能重建为一个可运行的应用程序。MontageForge 是我们的智能体技能，它通过探查原始应用为每个应用建模，录制任务直至覆盖该模型，并编写重组已展示功能的保留测试任务。它还固化了一个驱动程序，在每次重建时运行这些任务：结构检查用于测试界面，结果检（原文摘要在此处截断）

    arXiv:2612.49163v1 Announce Type: new  Abstract: Coding agents now build complete applications; recreating one tests whether they also understand software. Existing benchmarks, however, either let agents query a reference or rebuild one page from one video; neither tests recreation from screen recordings alone. Each recording shows only a fragment of the model behind the interface: its functions, states, and data flows. We introduce and release MontageBench, a benchmark of 57 closed-source web, SaaS, and desktop applications with 25 to 379 recordings each. With the original application blocked, agents must recreate the demonstrated functions as one runnable application from the recordings alone. MontageForge, our agent skill, models each application by probing the original, records tasks until they cover the model, and writes held-out tasks that recombine demonstrated functions. It also freezes a driver that runs them on every rebuild: structure checks test the interface, and outcome c
    
[^37]: Adaloom：具有共享上下文与隔离执行的自我改进型自主软件工厂

    Adaloom: A Self-Improving Autonomous Software Factory with Shared Context and Isolated Execution

    [https://arxiv.org/abs/2612.47494](https://arxiv.org/abs/2612.47494)

    Adaloom是一个围绕人工审批关口构建的自主软件工厂，通过微虚拟机隔离执行不可信代码，并利用跨会话持久化的失败经验教训（结合相关性排序与贝叶斯平滑复发权重）实现自我改进的端到端软件交付。

    

    我们提出了Adaloom，一个自主软件工厂，它将请求受理、规格说明、实现、测试、审查和发布等环节连接起来，并围绕两个人工审批关口运作。智能体在关口之间执行工作；人类负责批准验收标准并授权变更。成功的端到端工厂运行展示了这些阶段被整合为一个连贯的交付工作流。该架构结合了用于隔离不可信智能体代码的微型虚拟机隔离、独立执行的检查机制、隐私与注入防护边界、通过自适应学习实现的自我改进、共享上下文重用以及调用前预算控制。自我改进在会话内部和跨会话进行：执行反馈指导迭代的错误纠正，而已解决的失败案例则转化为持久的经验教训，按相关性排序并采用贝叶斯平滑的复发权重，以便在后续任务中重用。这种适应改变的是提供给智能体的上下文，而非底层模型本身（摘要原文在此处截断）。

    arXiv:2612.47494v1 Announce Type: new  Abstract: We present Adaloom, an autonomous software factory that connects request intake, specification, implementation, testing, review and release around two human approval gates. Agents perform the work between the gates; people approve acceptance criteria and authorize changes. Successful end-to-end factory runs demonstrate the integration of these stages into a connected delivery workflow. The architecture combines micro-VM isolation for untrusted agent-executed code, independently executed checks, a privacy and injection boundary, self-improvement through adaptive learning, shared-context reuse and pre-call budget controls. Self-improvement operates within and across sessions: execution feedback guides iterative error correction, while resolved failures become persistent lessons ranked by relevance and Bayesian-smoothed recurrence weights for reuse in subsequent tasks. This adaptation changes the context supplied to agents rather than the u
    
[^38]: FinReason Cup 2026 任务三概述：财务审计验证

    Overview of the FinReason Cup 2026 Task 3: Financial Audit Verification

    [https://arxiv.org/abs/2612.44260](https://arxiv.org/abs/2612.44260)

    本文介绍 FinReason Cup 2026 任务三财务审计验证基准，23 支队伍需在无规则标签情况下从 XBRL 申报文件中恢复并推算财务数值，Polymanes 与 FinVeritas 以 97.79% 准确率并列第一，分析还发现基准的有效规模远小于名义规模。

    

    FinReason Cup 2026 的任务三评估财务审计验证能力：系统必须在没有明确数据质量规则标签的情况下，从完整的 XBRL 申报文件中恢复所报告的数值，并根据其关系计算出隐含的数值。我们从 FINAUDITING 数据集中构建了互不重叠的开发集和测试集（各 680 个案例），并按公司进行划分，同时使用一个冻结的 LLM 评判器来评估各队伍的提交结果，该评判器能够区分结构性错误、提取错误和计算错误。共有 23 支队伍提交了 79 份被接受的测试文件；Polymanes 和 FinVeritas 以 97.79% 的准确率并列第一。所有队伍在 DQC_US_0015（一旦知道规则，其修正只需翻转符号）上的得分均低于 DQC_US_0126，差距为 8.02 至 48.51 个百分点。直接审计未发现可归因于十的幂次缩放或符号反转的提取不匹配情况。在各队伍之间，分数差异主要由 DQC_US_0117 贡献，这使得该基准的有效规模远小于其名义规模。

    arXiv:2612.44260v1 Announce Type: cross  Abstract: Task 3 of the FinReason Cup 2026 evaluates financial audit verification: systems must recover a reported value from a full XBRL filing and compute the value implied by its relationships, without an explicit data-quality rule label. We constructed disjoint Development and Test sets of 680 cases each from FINAUDITING, splitting by company, and evaluated submissions with a frozen LLM judge that distinguishes structural, extraction and calculation errors. 23 teams submitted 79 accepted Test files; Polymanes and FinVeritas finished joint first at 97.79% accuracy. All teams scored lower on DQC_US_0015, whose correction is a sign flip once the rule is known, than on DQC_US_0126, by 8.02-48.51 percentage points. A direct audit found no extraction mismatch attributable to a power-of-ten rescaling or sign reversal. Across teams, DQC_US_0117 carried the score spread, making the benchmark's effective size far smaller than its nominal size. Determi
    
[^39]: 培养编码智能体的工程判断力

    Teaching Coding Agents Engineering Judgment

    [https://arxiv.org/abs/2612.42393](https://arxiv.org/abs/2612.42393)

    该论文通过在由真实工程失败案例和专家评分细则构成的数据集上对 GLM-5.3 进行强化学习后训练，成功将编码智能体的工程判断力转化为可训练的能力，使 sudo L7 基准上的 pass@1 从 14.4% 提升至 30.3%。

    

    编码智能体的训练与评估大多基于其代码是否通过测试。然而，资深工程师与合格工程师之间的差距，很大程度上体现在代码之外：质疑无人确认的需求、覆盖请求中隐含的情形、以及只报告自己实际核查过的内容。我们探究这种判断力是否可以被训练。我们使用强化学习在 Surge AI 的端到端软件工程数据集上对 GLM-5.3 进行后训练：该数据集包含 73 个真实代码库上的 2,209 个单请求任务（其中 1,838 个用于训练），每个任务均由专业工程师围绕真实智能体运行中观察到的失败案例构建，并配有隐藏的、由专家撰写的评分细则。一个智能体评估器会阅读完整的交互记录，可以检查并运行代码，并对每项标准给出判定；奖励为按严重程度加权的评分细则得分。对一个 rank-32 的 LoRA 适配器进行四十次更新后，模型在 sudo L7（一个衡量资深工程师判断力的基准）上的 pass@1 从 14.4% 提升至 30.3%，并在两个外部……（原摘要在此处截断）

    arXiv:2612.42393v1 Announce Type: cross  Abstract: Coding agents are trained and graded mostly on whether their code passes tests. Much of what separates a senior engineer from a capable one happens around the code: questioning a requirement nobody confirmed, covering the case a request implies and reporting only what was checked. We ask whether that judgment can be trained. We post-train GLM-5.3 with reinforcement learning on Surge AI's End-to-End Software Engineering dataset: 2,209 single-request tasks on 73 real codebases (1,838 prepared for training), each built by a professional engineer around a failure observed in real agent runs and paired with a hidden, expert-written rubric. An agentic grader reads the full transcript, can inspect and run the code, and gives every criterion a verdict; the reward is the severity-weighted rubric score. Forty updates to a rank-32 LoRA adapter raise pass@1 on sudo L7, a benchmark of staff-engineer judgment, from 14.4% to 30.3%, and on two externa
    
[^40]: 谁来验证智能体？被记录为人类的智能体工作夸大了编码智能体采用效应的测量结果

    Who Verifies the Agent? Agent Work Recorded as Human Inflates the Measured Effects of Coding-Agent Adoption

    [https://arxiv.org/abs/2612.41889](https://arxiv.org/abs/2612.41889)

    编码智能体的工作常通过人类账户被记录，仅排除机器人账户会使智能体采用效应的测量结果被夸大高达57%，且在智能体与人类的比较中还会产生相反方向的偏差。

    

    关于编码智能体在GitHub上改变了什么的研究依赖于准确区分哪些工作是由人类完成的。仅仅排除机器人账户是不够的：Claude Code、Codex和Cursor都是通过运行它们的人的账户发起拉取请求的。我们测量了在超过1,600个贯穿智能体采用过程的项目中，被记录为人类的智能体工作对研究结果造成了多大程度的扭曲，并在OSF上预注册的研究阶段中对1,106个新项目进行了验证。在仅排除机器人账户的情况下，一项预注册的交错双重差分分析发现，智能体的采用使没有第二个人参与的合并拉取请求份额提高了3.1个百分点。而在剔除公开数据集中记录的智能体拉取请求后，该效应降至1.8个百分点（95% CI [0.4, 3.1]）。在新项目中的预注册测试证实了这一误差：1.5个百分点，占表观提升的57%。当将智能体与人类进行比较时，这种误差还会朝相反方向起作用：单人合并的差距看起来是5.4个百分点，而实际应为8.7个百分点。

    arXiv:2612.41889v1 Announce Type: cross  Abstract: Studies of what coding agents change on GitHub depend on knowing which work is human. Excluding bot accounts is not enough: Claude Code, Codex and Cursor open pull requests from the account of the person who runs them. We measure how much agent work recorded as human distorts results in more than 1,600 projects followed through adoption, and test it in 1,106 new projects in a stage registered on OSF. With only bot accounts excluded, a registered staggered difference-in-differences finds that adoption raises the share of pull requests merged with no second person by 3.1 percentage points. Without the agent pull requests recorded in a public dataset, the effect is 1.8 points (95% CI [0.4, 3.1]). A registered test in new projects confirms the error: 1.5 points, or 57% of the apparent rise. The error also works in the other direction when agents are compared with people: the gap in single-person merges looks like 5.4 points instead of 8.7.
    
[^41]: 将智能体轨迹编译为类型化工作流，以更低成本、更快速度执行重复性任务

    Compiling Agent Traces into Typed Workflows for Cheaper and Faster Execution of Recurring Tasks

    [https://arxiv.org/abs/2611.36322](https://arxiv.org/abs/2611.36322)

    该论文提出一种编译方法，将智能体处理重复任务的成功轨迹编译为由EXECUTE（计算与工具调用）、DECIDE（有界选择）和GENERATE（开放式生成）三类节点构成的类型化有向图中间表示，由引擎执行并仅在需要时调用模型，从而摆脱智能体循环和上下文开销，实现重复性任务更低成本、更快速的执行。

    

    LLM智能体能够解决广泛的数字任务，基准测试显示在跨多个应用、包含多个步骤的请求上已报告了很高的成功率。然而，这些工作中有很大一部分是重复性的：用户一次又一次地提出同类修改请求，例如移动闹钟或重新安排会议，只是数据不同而流程相似。因此，为每个实例都运行完整的智能体代价高昂。为此，我们提出了一种面向此类工作流的中间表示：一个有向图，其节点按输出空间分为三类——EXECUTE用于计算和工具调用，DECIDE用于在图所声明的候选者中做出一次有界选择，GENERATE用于其余的开放式生成。其思路是，由一个编译器智能体获取成功的轨迹并将其编译为这种表示形式。随后由引擎运行该图，仅在节点声明需要时才调用模型，因此部署时既无需保留智能体循环，也无需保留其上下文。我们……

    arXiv:2611.36322v1 Announce Type: new  Abstract: LLM agents solve a wide range of digital tasks, and benchmarks now report high success on requests that span several applications and many steps. However, much of that work is repetitive: a user asks for the same kind of change again and again, such as moving an alarm or rescheduling a meeting, with different data but a familiar procedure. Running the full agent for every instance is therefore expensive. To this aim, we propose an intermediate representation for such workflows: a directed graph whose nodes fall into three categories by output space, EXECUTE for computation and tool calls, DECIDE for one bounded choice over candidates the graph declares, and GENERATE for the open-ended rest. The idea is that a compiler agent takes the successful traces and compiles them into such a representation. An engine then runs the graph, calling a model only where a node declares one, so a deployment keeps neither the agent loop nor its context. We
    
[^42]: 嵌入模型 vs. Grep：重新思考代码搜索中的稠密检索优势

    Embeddings vs. Grep: Rethinking the Dense Advantage in Code Search

    [https://arxiv.org/abs/2611.20455](https://arxiv.org/abs/2611.20455)

    该论文构建了贴近真实的仓库级代码搜索基准Repo-Premium，发现稠密检索相对BM25的优势主要源于偏向性的评估设置和查询缺乏罕见标识符，而通过LLM生成标识符扩展查询（generate-then-grep），BM25即可追平稠密检索的性能。

    

    代码搜索基准测试显示稠密编码器远远领先于BM25，然而编程智能体使用grep却表现良好。这种稠密优势究竟衡量了什么？现有基准测试无法回答这一问题：它们使用人工筛选的查询、过时的代码以及被削弱的BM25。为了弄清真相，我们构建了Repo-Premium，一个贴近现实的仓库级代码搜索基准。该基准对真实仓库中的文件进行排序，涵盖Python、JavaScript、TypeScript、Go、Rust和Java的人工筛选查询与原始查询，包含2022年至2026年的拉取请求，以及一个在91个仓库上预注册的测试池。我们的实验将这种优势追溯到两个来源：一是偏向稠密检索的评估选择，例如为BM25将文件切分成块、把已编辑的测试计为相关文档；二是查询中缺少代码里罕见标识符的情况。使用LLM生成的标识符扩展查询（generate-then-grep，即先生成再grep）对BM25的帮助远大于对稠密检索的帮助，使BM25在每个Python测试池中都能与稠密检索持平，即使在拉取请求场景中也是如此。

    arXiv:2611.20455v1 Announce Type: new  Abstract: Code-search benchmarks show dense encoders well ahead of BM25, yet coding agents do well with \texttt{grep}. What does this dense advantage measure? Existing benchmarks cannot tell: they use curated queries, old code and a handicapped BM25. To find out, we build Repo-Premium, a realistic repository-level code-search benchmark. It ranks files in real repositories, with curated and raw queries in Python, JavaScript, TypeScript, Go, Rust and Java, pull requests from 2022 to 2026, and a preregistered test pool over $91$ repositories. Our experiments trace the advantage to two sources: evaluation choices that favor dense retrieval, such as splitting files into chunks for BM25 and counting edited tests as relevant, and queries that lack the code's rare identifiers. Expanding the query with LLM-written identifiers (generate-then-grep) helps BM25 far more than dense retrieval, letting it match dense retrieval in every Python pool, even on pull r
    
[^43]: 元模型引导的大语言模型解码以实现一致的DSL生成

    Metamodel-Guided LLM Decoding for Consistent DSL Generation

    [https://arxiv.org/abs/2610.29749](https://arxiv.org/abs/2610.29749)

    提出MeMoDecode解码框架，在LLM生成DSL的过程中联合强制执行具体语法、抽象语法（元模型）和良构性约束，通过增量映射到部分模型并验证其可补全性来确保生成结果的一致性。

    

    arXiv:2610.29749v1 公告类型：新论文 摘要：大语言模型（LLM）正被越来越多地用于生成以领域特定语言（DSL）编写的软件工程制品。正确的DSL实例通常不仅要符合具体语法，还必须符合由元模型定义并辅以语义良构性约束的抽象语法。现有的约束解码方法通常只能保证符合具体语法，或只能保证符合基于生成文本所表达的有限语义约束集合，这使得元模型级别的约束一致性在生成过程中难以强制实施。我们提出了MeMoDecode：一个能够联合强制执行DSL的具体语法、抽象语法和良构性约束的解码框架。具体而言，每当LLM生成一个完整的元模型概念时，MeMoDecode会将当前输出增量地映射为一个部分模型，并验证其是否仍可被补全为一个一致的实例。我们将……（原文摘要在此处截断）

    arXiv:2610.29749v1 Announce Type: new  Abstract: Large language models (LLMs) are increasingly used to generate software engineering artifacts written in domain-specific languages (DSLs). Correct DSL instances usually must comply with not only the concrete syntax but also the abstract syntax defined by a metamodel augmented with semantic well-formedness constraints. Existing constrained decoding approaches typically guarantee compliance only with concrete syntax or with a limited set of semantic constraints expressed over the generated text, making metamodel-level constraint consistency difficult to enforce during generation. We present MeMoDecode: a decoding framework that enforces a DSL's concrete syntax, abstract syntax, and well-formedness constraints jointly. Specifically, whenever the LLM generates a complete metamodel concept, MeMoDecode incrementally maps the current output to a partial model and verifies whether it can still be completed into a consistent instance. We combine 
    
[^44]: A11yLTLNav：无障碍导航失败的自动检测

    A11yLTLNav: Automatic Detection of Accessibility Navigation Failures

    [https://arxiv.org/abs/2609.17959](https://arxiv.org/abs/2609.17959)

    A11yLTLNav通过将无障碍导航失败形式化为可执行的线性时序逻辑属性，并结合随机键盘探索与运行时属性监控，能够在交互过程中自动检测网站的无障碍导航失败，在31个网站的评估中确认了274个失败。

    

    对于盲人和低视力（BLV）屏幕阅读器用户来说，一个在静态快照中看起来无障碍的网站，一旦开始交互就可能变得难以甚至无法导航。然而，大多数自动化无障碍检查工具会遗漏涉及焦点、界面状态和跨交互无障碍反馈的失败情况。我们提出了A11yLTLNav，一种基于属性的自动检测无障碍导航失败的方法。通过对先前研究的结构化综述，我们将无障碍导航失败组织成一个失败分类法，并将其中浏览器可观察的子集形式化为基于动作-状态轨迹的可执行线性时序逻辑属性。A11yLTLNav结合随机键盘探索与运行时属性监控，在交互过程中检测这些失败。我们在基于真实网站和任务生成的31个网站上评估了A11yLTLNav，它报告了309个无障碍失败，其中274个得到确认，达到了（摘要在此处截断）。

    arXiv:2609.17959v1 Announce Type: cross  Abstract: For blind and low-vision (BLV) screen-reader users, a website that appears accessible in a static snapshot can become difficult or impossible to navigate once interaction begins. Yet, most automated accessibility checkers miss failures involving focus, interface state, and accessible feedback across interactions. We present A11yLTLNav, a property-based approach for automatically detecting accessibility navigation failures. Through a structured review of prior research, we organize accessibility navigation failures into a failure taxonomy and formalize a browser-observable subset as executable Linear Temporal Logic properties over action-state traces. A11yLTLNav combines random keyboard exploration with runtime property monitoring to detect these failures during interactions. We evaluate A11yLTLNav on 31 generated websites based on real-world websites and tasks. It reported 309 accessibility failures, of which 274 were confirmed, achiev
    
[^45]: 一种用于分析架构决策记录的文本挖掘与分类方法

    A Text Mining and Classification Approach for Analyzing Architecture Decision Records

    [https://arxiv.org/abs/2609.07375](https://arxiv.org/abs/2609.07375)

    该论文提出了一种结合主题建模、基于LLM的分类和模板合规性检查的自动化文本挖掘与分类方法，对来自约550个开源仓库的架构决策记录进行大规模分析，发现ADR常记录存在性、技术和流程相关决策，而备选方案和决策驱动因素等关注点记录不足。

    

    架构决策记录（ADR）已成为软件项目中记录架构知识的一种流行的轻量级机制。然而，关于ADR中记录了哪些类型的架构关注点，以及其内容与既有架构知识概念和文档实践的一致程度，目前仍缺乏充分的实证证据。本文提出了一种用于大规模分析ADR的自动化文本挖掘与分类方法。我们将该方法应用于从约550个开源仓库中提取的ADR数据集，结合了主题建模、基于大语言模型（LLM）的分类以及模板合规性检查。我们的分析考察了决策分类体系与质量属性，以及ADR对MADR模板的遵循程度。研究结果表明，ADR频繁记录存在性决策、技术决策和与流程相关的决策，而备选方案、决策驱动因素以及某些质量关注点则记录不足。

    arXiv:2609.07375v2 Announce Type: replace  Abstract: Architectural decision records (ADRs) have become a popular lightweight mechanism for documenting architectural knowledge in software projects. However, there is limited empirical evidence on the kinds of architectural concerns captured in ADRs and how well their contents align with established architectural knowledge concepts and documentation practices. In this paper, we propose an automated text-mining and classification approach for analyzing ADRs at scale. We apply this approach to a dataset of ADRs extracted from ~550 open-source repositories, combining topic modeling, LLM-based classification, and template compliance checks. Our analysis examines decision taxonomies and quality attributes, and the degree to which ADRs adhere to the MADR template. Our findings show that ADRs frequently capture existence, technology, and process-related decisions, while alternatives, decisions drivers, and some quality concerns remain under-docu
    
[^46]: 基于大语言模型（LLMs）的UML类图评估与修复策略

    UML Class Diagram Evaluation and Repair Strategies based on LLMs

    [https://arxiv.org/abs/2608.28800](https://arxiv.org/abs/2608.28800)

    本研究结合SDMetrics工具与专家人工评审，从多个维度系统评估了主流大语言模型在UML类图建模中的实际表现，并针对其生成的典型缺陷提出了修复策略。

    

    UML类图是定义软件系统结构的重要工具，但设计准确且全面的类图是一项具有挑战性的任务。传统上，创建UML模型依赖于专业人员的专业知识和经验。然而，随着人工智能技术的发展，特别是大语言模型（LLMs）的进步，软件建模迎来了新的机遇。尽管如此，关于LLMs在软件建模中应用的研究仍然有限，尤其是在UML类图建模方面。本研究在多个典型软件系统案例上开展了实验，将SDMetrics与专家人工评审相结合，从规模与完整性、关系正确性、继承层次结构以及设计规则符合性等多个维度，全面评估了主流大语言模型在UML类图建模中的实际表现。针对LLM生成的UML类图中的典型缺陷，本文提出了相应的修复策略。

    arXiv:2608.28800v1 Announce Type: new  Abstract: UML class diagrams are a crucial tool for defining the structure of software systems, but designing accurate and comprehensive class diagrams is a challenging task. Traditionally, creating UML models relies on the expertise and experience of professionals. However, with the development of AI technologies, particularly LLMs, new opportunities for software modeling have emerged. Despite this, there has been limited research on the application of LLMs in software modeling, especially in UML class diagram modeling. This study conducts experiments on several typical software system cases. Combining SDMetrics with expert manual review, this paper comprehensively evaluates the practical performance of mainstream LLMs in UML class diagram modeling from multiple dimensions, including size and completeness, relationship correctness, inheritance hierarchy, and design rule compliance. Focusing on typical defects in LLM-generated UML class diagrams, 
    
[^47]: 当策略改变概率：面向LLM代码审查的模块化决策

    When Policies Change Probabilities: Modular Decision-Making for LLM Code Review

    [https://arxiv.org/abs/2608.02677](https://arxiv.org/abs/2608.02677)

    该研究发现代码审查策略本身会系统性改变LLM对同一代码所报告的失败概率（绝对变化达13.6至16.9个百分点），因此LLM代码审查应将风险估计与决策规则模块化解耦，以降低损失。

    

    代码审查策略规定了一个团队愿意接受的风险程度，而它也可能改变语言模型对同一代码所报告的风险。我们请四位审查者估计一个拟议代码变更（即补丁）无法通过测试的概率，并决定是否批准。在200个问题中，每个问题都包含一个能通过测试的补丁和一个会失败的补丁。在证据保持不变的情况下，我们将批准失败补丁的成本从拒绝通过补丁成本的1倍提高到10倍，并给出相应的决策阈值。结果显示，所报告风险的绝对变化均值介于13.6至16.9个百分点之间。在10:1的成本比例下，每位审查者若拒绝所有补丁反而会遭受更小的损失。GPT/Codex在400个补丁中的387个上遵循了该规则；在全部400个补丁上强制执行该规则可将其每个问题的损失从3.74降至3.53，但在143个批准中仍有59个失败。将相同规则应用于等成本提示下的估计结果，进一步降低了所有四位审查者的损失。

    arXiv:2608.02677v2 Announce Type: replace-cross  Abstract: A code review policy sets how much risk a team will accept. It can also change the risk a language model reports for the same code. We asked four reviewers to estimate the probability that a proposed code change, or patch, would fail its tests and decide whether to approve it. Each of 200 issues had one passing and one failing patch. Holding the evidence fixed, we raised the cost of approving a failure from one to ten times the cost of rejecting a pass and supplied the corresponding cutoff. Mean absolute changes in reported risk ranged from 13.6 to 16.9 percentage points. At 10:1 each reviewer would have incurred less loss by rejecting every patch. GPT/Codex followed the rule on 387 of 400 patches. Enforcing it on all 400 lowered its loss per issue from 3.74 to 3.53 but still left 59 failures among 143 approvals. Applying the same rule to estimates from the equal-cost prompt reduced loss further for all four reviewers. For GPT/
    
[^48]: 业务流程管理中的形式文法：一项系统性文献综述

    Formal Grammars in Business Process Management: A Systematic Literature Review

    [https://arxiv.org/abs/2606.27399](https://arxiv.org/abs/2606.27399)

    该论文首次对形式文法在业务流程管理中的应用进行了系统性文献综述，从526条数据库记录和2,092条引文检索记录中筛选出81项研究，并归纳出七大研究方向，填补了该领域数十年来缺乏系统性综述的空白。

    

    形式文法数十年来一直应用于业务流程管理（BPM）生命周期的各个阶段，然而目前尚缺乏系统性的综述。我们遵循了Kitchenham和Charters的系统性文献综述协议：于2026年2月检索了六个数据库，并通过向后和向前滚雪球法补充了数据库检索结果。第二位评审者独立评估了引文检索的候选文献并对研究进行分类，两位评分者对研究质量进行了评分。从526条数据库记录和2,092条引文检索记录中，最终保留了81项原始研究：包括涵盖六大研究方向的核心文献集（51项研究），以及关于进程代数的边界文献集（30项研究）。这七个研究方向包括：用于组织设计的过程文法；基于Bunge-Wand-Weber框架的过程建模语言；用于过程规范与变体的产生式规则文法；用于工作流规范与执行的属性文法；图文法（摘要在此处截断）……

    arXiv:2606.27399v2 Announce Type: replace  Abstract: Formal grammars have been applied across the Business Process Management (BPM) lifecycle for decades, yet no systematic survey exists. We followed the systematic literature review protocol of Kitchenham and Charters: six databases were searched in February 2026, and the database search was complemented by backward and forward snowballing. A second reviewer independently assessed the candidates of the citation search and classified the studies, and two raters scored their quality. From 526 database records and 2,092 citation-search records, 81 primary studies were retained: a core corpus of 51 studies in six streams, and a boundary corpus of 30 studies on process algebras. The seven streams are: process grammars for organizational design; process modelling languages under the Bunge-Wand-Weber framework; production-rule grammars for process specification and variants; attribute grammars for workflow specification and execution; graph g
    
[^49]: 基于张量的深度神经网络批量模糊测试与自适应扰动缩放

    Tensor-Based Batch Fuzzing with Adaptive Perturbation Scaling for Deep Neural Networks

    [https://arxiv.org/abs/2606.25239](https://arxiv.org/abs/2606.25239)

    该论文提出了一种规范感知的张量批量模糊测试框架，通过利用共享缩放因子从规范定义的可行范围中自适应推导变异步长，取代固定全局扰动半径，从而同时解决了传统DNN模糊测试吞吐量低和输入空间探索精度不足两大局限。

    

    深度神经网络正日益被部署于自动驾驶和医疗诊断等安全关键领域，然而其不透明的高维参数空间使得难以系统性地评估模型在未见输入上的可靠性。现有的覆盖率引导的DNN顺序模糊测试框架沿袭了传统软件模糊测试中每次迭代仅处理单个输入的设计，并对所有输入维度施加统一的扰动预算，这既限制了测试吞吐量（即单位时间内处理的输入数量），也限制了输入空间探索的精度。我们提出了一种新的规范感知的批量模糊测试框架，具备自适应扰动缩放能力，同时解决了上述两个局限。我们的方法不再依赖固定的全局扰动半径epsilon，而是利用一个共享的缩放因子，从规范定义的可行范围（即上下界之间的差距）中推导出变异步长。这种缩放能够……（摘要原文在此处截断）

    arXiv:2606.25239v2 Announce Type: replace  Abstract: Deep neural networks are increasingly deployed in safety-critical domains such as autonomous driving and medical diagnosis, yet their opaque, high-dimensional parameter spaces make it difficult to systematically assess model reliability on unseen inputs. Existing coverage-guided sequential fuzzing frameworks for DNNs inherit a one-input-per-iteration design from traditional software fuzzing and apply uniform perturbation budgets across all input dimensions, limiting both testing throughput (i.e., inputs processed per unit time) and the precision of input-space exploration. We present a new specification-aware batch fuzzing framework with adaptive perturbation scaling that addresses both limitations. Rather than relying on a fixed global perturbation radius epsilon, our approach derives mutation step sizes from specification-defined feasible ranges (the gap between lower and upper bounds) using a shared scale factor. This scaling can 
    
[^50]: 语法约束解码可将大语言模型越狱以生成恶意代码

    Grammar-Constrained Decoding Can Jailbreak LLMs into Generating Malicious Code

    [https://arxiv.org/abs/2606.11817](https://arxiv.org/abs/2606.11817)

    该论文揭示了语法约束解码（GCD）这一可靠性增强技术可被反直觉地利用为越狱攻击面，提出了 CodeSpear 攻击使大语言模型生成恶意代码，并进一步提出 CodeShield 安全对齐方法，使模型在攻击者控制的语法约束下仍能保持安全行为。

    

    大语言模型（LLM）越来越多地被用于代码生成，这引发了人们对其可能被滥用以生成恶意代码的担忧。与此同时，语法约束解码（GCD）已被广泛采用，通过强制语法有效性来提高大语言模型生成代码的可靠性。在本文中，我们揭示了一个反直觉的风险：这种以可靠性为导向的技术本身可能成为攻击面。我们发现了一种新的越狱攻击，称为 CodeSpear，它利用 GCD 诱导大语言模型生成恶意代码。我们的实验表明，仅应用良性的代码语法约束就可以有效地越狱大语言模型。为了解决这一漏洞，我们提出了 CodeShield，这是一种安全对齐方法，即使在攻击者控制的语法约束下也能稳健地保持安全行为。CodeShield 在代码模态中对模型进行对齐，教会它在 GCD 下生成蜜罐代码。这种代码在语义上……（摘要原文在此处截断）

    arXiv:2606.11817v3 Announce Type: replace-cross  Abstract: Large Language Models (LLMs) are increasingly used for code generation, raising concerns that they may be misused to produce malicious code. Meanwhile, Grammar-Constrained Decoding (GCD) has been widely adopted to improve the reliability of LLM-generated code by enforcing syntactic validity. In this paper, we reveal a counterintuitive risk: this reliability-oriented technique can itself become an attack surface. We uncover a new jailbreak attack, termed CodeSpear, that exploits GCD to induce LLMs into generating malicious code. Our experiments show that simply applying a benign code grammar constraint can effectively jailbreak LLMs.   To address this vulnerability, we propose CodeShield, a safety alignment approach that robustly preserves safe behavior even under attacker-controlled grammar constraints. CodeShield aligns the model in the code modality by teaching it to generate honeypot code under GCD. Such code is semantically
    
[^51]: IndustryCode：一个面向工业代码生成的基准

    IndustryCode: A Benchmark for Industry Code Generation

    [https://arxiv.org/abs/2604.02729](https://arxiv.org/abs/2604.02729)

    该论文提出了首个跨越多个工业领域和多种编程语言的综合性代码生成基准IndustryCode，包含由125个工业挑战衍生的579个子问题，用以评估大型语言模型在真实工业场景中的代码生成与泛化能力。

    

    大型语言模型（LLM）的代码生成与理解已成为工业智能化与决策优化的核心驱动力，在金融、自动化和航空航天等领域得到广泛应用。尽管近期的进展展示了LLM在通用代码生成方面的卓越潜力，但现有基准主要局限于单一领域和单一语言，因此无法有效评估真实工业应用所需的泛化能力，也无法反映复杂工业场景所要求的编程水平。为弥补这一空白，我们提出了IndustryCode——首个旨在覆盖多个工业领域和多种编程语言的综合性基准。IndustryCode包含由125个主要工业挑战衍生出的579个子问题，并配有严谨的问题描述和测试用例。它涵盖了广泛的（原文摘要至此截断）

    arXiv:2604.02729v2 Announce Type: replace-cross  Abstract: Code generation and comprehension by Large Language Models (LLMs) have emerged as core drivers of industrial intelligence and decision optimization, finding widespread application in fields such as finance, automation, and aerospace. Although recent advancements have demonstrated the remarkable potential of LLMs in general code generation, existing benchmarks are mainly confined to single domains and languages. Consequently, they fail to effectively evaluate the generalization capabilities required for real-world industrial applications or to reflect the coding proficiency demanded by complex industrial scenarios. To bridge this gap, we introduce IndustryCode, the first comprehensive benchmark designed to span multiple industrial domains and programming languages. IndustryCode comprises 579 sub-problems derived from 125 primary industrial challenges, accompanied by rigorous problem descriptions and test cases. It covers a wide 
    
[^52]: DeepCode：开放智能体编程

    DeepCode: Open Agentic Coding

    [https://arxiv.org/abs/2512.07921](https://arxiv.org/abs/2512.07921)

    DeepCode是一个完全自主的开放智能体编程框架，它将文档到代码库的合成建模为信道优化问题，通过蓝图蒸馏、有状态代码记忆索引、检索增强知识注入和闭环验证四种信息操作，解决了信息过载与大语言模型上下文瓶颈之间的冲突，实现了高保真的论文到代码合成。

    

    大语言模型（LLM）的最新进展催生了强大的编程智能体，使代码助手有可能进化为代码工程师。然而，现有方法在实现高保真的文档到代码库合成（例如从科学论文生成代码）方面仍面临重大挑战，其主要原因在于信息过载与大语言模型上下文瓶颈之间存在根本性冲突。在本工作中，我们提出了DeepCode——一个完全自主的框架，通过有原则的信息流管理从根本上解决这一挑战。DeepCode将代码库合成视为一个信道优化问题，无缝编排四种信息操作，以在有限的上下文预算下最大化与任务相关的信号：通过蓝图蒸馏实现源压缩、基于有状态代码记忆的结构化索引、借助检索增强生成进行条件性知识注入，以及闭环验证。

    arXiv:2512.07921v2 Announce Type: replace-cross  Abstract: Recent advances in large language models (LLMs) have given rise to powerful coding agents, making it possible for code assistants to evolve into code engineers. However, existing methods still face significant challenges in achieving high-fidelity document-to-codebase synthesis, such as scientific papers to code, primarily due to a fundamental conflict between information overload and the context bottlenecks of LLMs. In this work, we introduce DeepCode, a fully autonomous framework that fundamentally addresses this challenge through principled information-flow management. By treating repository synthesis as a channel optimization problem, DeepCode seamlessly orchestrates four information operations to maximize task-relevant signals under finite context budgets: source compression via blueprint distillation, structured indexing using stateful code memory, conditional knowledge injection via retrieval-augmented generation, and cl
    
[^53]: 超越函数级搜索：基于对抗验证的仓库感知双编码器代码检索

    Beyond Function-Level Search: Repository-Aware Dual-Encoder Code Retrieval with Adversarial Verification

    [https://arxiv.org/abs/2510.24749](https://arxiv.org/abs/2510.24749)

    该论文提出了RepoAlign-Bench基准和ReflectCode对抗性反思增强双塔架构，将代码检索从传统的函数级搜索范式推进到仓库级整体分析，以支持变更请求驱动的跨组件代码检索场景。

    

    现代代码库日益增长的复杂性加剧了对能够解释跨组件变更意图的代码检索系统的需求——这一能力在传统的函数级搜索范式中从根本上缺失。尽管最近的研究改进了查询与代码片段之间的对齐，但针对给定变更请求检索上下文相关代码的问题仍未得到充分探索。为了弥补这一差距，我们提出了RepoAlign-Bench，这是一个旨在评估变更请求驱动场景下仓库级代码检索的基准，涵盖52k列数据。该基准将检索范式从以函数为中心转变为整体仓库分析。此外，我们提出了ReflectCode，这是一种对抗性反思增强的双塔架构，具有解耦的code_encoder和doc_encoder双塔。我们的框架动态整合了语法模式、函数依赖和语义扩展。

    arXiv:2510.24749v2 Announce Type: replace-cross  Abstract: The escalating complexity of modern codebases has intensified the need for code retrieval systems capable of interpreting cross-component change intents--a capability fundamentally absent in conventional function-level search paradigms. While recent research has improved alignment between queries and code snippets, retrieving contextually relevant code for a given change request remains under-explored. To bridge this gap, we present RepoAlign-Bench, a benchmark designed to evaluate repository-level code retrieval for change request-driven scenarios, encompassing 52k columns. The benchmark shifts the paradigm from function-centric retrieval to holistic repository analysis. In addition, we propose ReflectCode, an adversarial reflection-augmented dual-tower architecture featuring disentangled code_encoder and doc_encoder towers. Our framework dynamically integrates syntactic patterns, function dependencies, and semantic expansion 
    
[^54]: RA-Gen：一种使用ReAct进行多智能体任务执行的可控代码生成框架

    RA-Gen: A Controllable Code Generation Framework Using ReAct for Multi-Agent Task Execution

    [https://arxiv.org/abs/2510.08665](https://arxiv.org/abs/2510.08665)

    该论文提出了RA-Gen，一个基于ReAct范式的可控代码生成多智能体框架，通过规划器、搜索器、代码生成器和提取器四个专门智能体的协作，实现了高效、精确、可解释且安全可控的代码生成。

    

    基于大语言模型（LLM）的代码生成模型已获得广泛应用，但在确保安全性、准确性和可控性方面仍然存在挑战，尤其是对于复杂任务。现有方法通常缺乏外部工具的动态集成、透明的推理过程以及用户对安全性的控制。为解决这些问题，我们提出了一种利用ReAct范式进行多智能体任务执行的可控代码生成框架。该框架是一个多智能体系统，旨在通过LLM与外部资源之间的动态交互，实现高效、精确且可解释的代码生成。该框架采用协作式架构，由四个专门化智能体组成：负责任务分解的Planner（规划器）、利用ReAct框架进行推理和工具集成的Searcher（搜索器）、用于精确代码生成的CodeGen智能体，以及用于结构化数据检索的Extractor（提取器）。

    arXiv:2510.08665v2 Announce Type: replace-cross  Abstract: Code generation models based on large language models (LLMs) have gained wide adoption, but challenges remain in ensuring safety, accuracy, and controllability, especially for complex tasks. Existing methods often lack dynamic integration of external tools, transparent reasoning, and user control over safety. To address these issues, we propose a controllable code generation framework utilizing the ReAct paradigm for multi-agent task execution. This framework is a multi-agent system designed to enable efficient, precise, and interpretable code generation through dynamic interactions between LLMs and external resources. The framework adopts a collaborative architecture comprising four specialized agents: a Planner for task decomposition, a Searcher that leverages the ReAct framework for reasoning and tool integration, a CodeGen agent for accurate code generation, and an Extractor for structured data retrieval. The ReAct-based Se
    

