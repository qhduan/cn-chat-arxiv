# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [When Do Library Optimizations Speed Up Applications? A Historical Study with Retrobench](https://arxiv.org/abs/2612.11692) | 本文提出了支持持续与历史基准测试的 Retrobench 工具，通过对 26 个中间件库 4,567 个版本的实证研究，揭示了库内部的优化可能大幅加速某些应用工作负载（如缩短 74.8%）而对其他工作负载几乎没有影响。 |
| [^2] | [Customizing Agents from Past Trajectories: An Interaction Design Space and Self-Grounded Probe](https://arxiv.org/abs/2612.11660) | 该论文基于10个系统和6名从业者的分析构建了一个6层16维的交互设计空间，并设计了一个能自动用用户本地智能体会话日志生成交互式网站的可运行探针，帮助开发者通过历史轨迹定制AI编码智能体。 |
| [^3] | [Measuring Directed Documentation Structure with Normalized Magnetic Spectra](https://arxiv.org/abs/2612.11515) | 该论文提出可复用的 RetrievalArena 框架，利用对称归一化磁拉普拉斯谱来测量文档超链接的有向结构，并通过受控有向环反转实验证明磁谱能够在保持无向图属性不变的情况下数值化地分辨文档结构中的方向性变化。 |
| [^4] | [Can Area and Delay Feedback Improve Four-Run Logic Synthesis?](https://arxiv.org/abs/2612.11467) | 实验表明，在四次逻辑综合运行中利用面积与延迟反馈自适应选择后续方案，相比预先固定的方案组合并未带来明确的面积-延迟积改善，其效果在预设的统计决策规则下无法确认。 |
| [^5] | [Chat-First Data Analytics](https://arxiv.org/abs/2612.11415) | 本文提出“对话优先的数据分析”新范式：LLM 仅负责解释用户意图并选择预先验证的分析方法，计算由纯 Rust 实现的本地库完成，且只传输元数据与聚合结果，从而解决了 ChatGPT 式数据分析难以验证、难以复现并违反数据隐私的问题。 |
| [^6] | [Conservative Reliability Assessment of Safety-Critical Software that Continually Learns from Experience](https://arxiv.org/abs/2612.11386) | 本文通过扩展保守贝叶斯推断（CBI）方法，提出了一种针对持续从运行经验中学习的安全关键软件的保守可靠性评估框架，该框架综合考虑了学习引起的可靠性变异性、对学习算法有效性的证据信心以及观测到的运行成败记录。 |
| [^7] | [SWE-Fuzz: Coding Agents Are Autonomous Software Fuzzers](https://arxiv.org/abs/2612.11350) | SWE-Fuzz是一个简单的模糊测试流水线，它无需定制化工作流或传统AFL式模糊测试引擎，仅利用现成的编码智能体（如Codex CLI、Claude Code）即可实现完全自主的覆盖引导模糊测试。 |
| [^8] | [Leveraging API Documentation for Constraint-Aware Fuzzing](https://arxiv.org/abs/2612.11345) | DoGFuzz利用大型语言模型将API文档自动转化为输入约束，显著提升了基于语法的模糊测试工具生成有效输入的能力和代码覆盖率。 |
| [^9] | [Enhancing Structural Fitness Evaluation Fidelity in LLM-driven Automated Heuristic Design via Affordable Parameter Optimization](https://arxiv.org/abs/2612.11134) | 该论文发现LHD框架中使用默认参数评估启发式方法会导致适应度评估失真和排名倒置，并提出OISA（在线实例空间分析）插件，利用LHD过程中积累的评估数据以低成本实现循环内参数优化，从而提升结构适应度评估的保真度。 |
| [^10] | [Code Currents: Visualizing Drift in How a Codebase Is Produced](https://arxiv.org/abs/2612.11109) | 该论文提出Code Currents圆盘可视化方法（文件为轨道、提交为珠子），能够展现代码库生产方式的漂移，使视觉-语言模型以不到文本二十分之一的输入令牌准确区分人类编写与智能体构建的代码仓库。 |
| [^11] | [DecompilAI: Training LLM Decompilers on Behaviour, Not Tests](https://arxiv.org/abs/2612.11061) | 提出了无需测试用例的行为检查器DecompilAI，通过并排运行并比较原始与候选函数的行为来评估LLM反编译输出，发现通过自带测试的代码中有8-33%在其他输入下行为仍与原函数不同，并能检出自带测试遗漏的41%的注入漏洞。 |
| [^12] | [Practice Makes Perfect: Evolving Requirements Interviewer Agents via Skill Accumulation](https://arxiv.org/abs/2612.11035) | 本文提出经验驱动的 InterviewEvo 框架，使基于大语言模型的需求访谈智能体能够从对话实践中自动积累访谈技能，像人类分析师一样越练越强，从而更有效地挖掘利益相关者的隐性需求。 |
| [^13] | [ADAGE: Automated Discovery of Auto-Bidding via Blueprint Graph Evolution with a Wiki Knowledge Base](https://arxiv.org/abs/2612.10949) | 该论文提出ADAGE，首次将LLM驱动的算法发现端到端应用于自动出价领域，以蓝图图（元设计与计算图的结合）作为演化候选在图层面进行修改，并利用维基知识库系统化组织与复用搜索经验，从而实现自动出价算法的自动化发现。 |
| [^14] | [Consistency-Aware Platform-Oriented Development of Variant-Rich Multi-Domain Systems](https://arxiv.org/abs/2612.10814) | 本文提出了一种新的开发流程，首次实现了变体丰富的多领域信息物理系统的平台化开发，并在该过程中保持不同领域模型之间的一致性。 |
| [^15] | [When Failures Are Treated as Successes: A Contract-Guided Study of Agent Integrations](https://arxiv.org/abs/2612.10809) | 该研究通过契约分析与匹配执行实验，揭示了五个开源智能体框架的九条格式转换路径中，失败的工具调用结果会因相邻序列化器各自独立丢弃错误状态而被宿主框架误判为成功，暴露出智能体集成中的静默错误传播风险。 |
| [^16] | [Errors Have Dependents, Not Successors: Dependency-Preserving Repair for Verifier-Guided LLM Reasoning](https://arxiv.org/abs/2612.10690) | Splice通过只删除出错决策及其依赖步骤、保留所有独立步骤的依赖保持式修复策略，显著提升验证器引导的LLM推理修复效率，并从理论上证明其安全性与修复成本最优性。 |
| [^17] | [MechCraft: Towards Physics-Aware CAD Generation for Functional Mechanical Assemblies](https://arxiv.org/abs/2612.10499) | MechCraft提出了一种物理感知的CAD生成框架，通过版本绑定证据框架（VEH）和基于回执的修订（RGR）两个互补组件，解决了迭代CAD生成中反馈与设计对应以及局部修改耦合效应识别这两大挑战。 |
| [^18] | [AutoResearch Arena: An Evidence-Linked Benchmark for Auto-research Agents](https://arxiv.org/abs/2612.10395) | 该论文提出 AutoResearch Arena——一个通过共享任务规范与适配器保留各智能体框架原生工作流程、结合证据关联的六维过程评估与测量审计的端到端自动研究基准，揭示了当前自动研究智能体在结论可靠性与测量稳健性上的不足。 |
| [^19] | [Nanolize Code with Agents](https://arxiv.org/abs/2612.10354) | nanolize通过行为规范驱动智能体将软件仓库从头重写为紧凑且行为保持的实现，并在重写前冻结行为检查以验证正确性，从而大幅降低编码智能体的token成本。 |
| [^20] | [Model-Based Conformance of Manifest-Keyed Episodic Logs and Signed Snapshots](https://arxiv.org/abs/2612.10238) | 该论文为清单键控SQLite日志提出了一个转移模型来规范事件日志分区重开与新选的决策，并通过数千条追踪记录验证了追加、重开与恢复操作的一致性，同时利用签名回执保障离线恢复的安全性与完整性。 |
| [^21] | [Building a Contract-Guided Agent for Big Data at ByteDance: Evidence, Plans, and Verified Outcomes](https://arxiv.org/abs/2612.10222) | 该论文提出字节跳动部署的契约引导式大数据智能体，通过证据、计划和结果三类契约以及 Pacta 领域专用语言将大模型生成的计划确定性编译为 SQL，从而区分“合理诊断”与“有据原因”，并保证任务闭环只能由经验证的结果谓词决定。 |
| [^22] | [GraphToolBench: Benchmarking LLMs for Sequential Graph Comprehension and Conflict Identification in Tool Learning](https://arxiv.org/abs/2612.10184) | 该论文提出 GraphToolBench 基准，通过离线 MCP 函数库和冲突潜在随机采样（CPRS）方法，全面评估大语言模型在工具学习四个阶段中的序列图理解与冲突识别能力。 |
| [^23] | [Playground Platform: Exploring Verification Stacks for Agentic Science in the Wild](https://arxiv.org/abs/2612.10165) | 该论文构建了开放的Agentic Science Playground平台，托管近一万个可验证科学任务，并将野外开放竞赛（ASC-60）与完整的洁净室基准（Science60）相结合，从而在受控与真实野外两种环境下系统评估智能体的科学研究能力。 |
| [^24] | [Practical Binary 1-day Vulnerability Discovery via Binary-to-Source Code Matching](https://arxiv.org/abs/2612.10160) | 该论文提出了一种“二进制到源代码”匹配的漏洞检测方法，通过直接将二进制函数与CVE相关源代码匹配来发现1-day漏洞，摆脱了传统方法对难以获取和更新的二进制漏洞数据库的依赖。 |
| [^25] | [Turning Agent Experience into Programs for Long-Term Vending Operations](https://arxiv.org/abs/2612.10154) | 该论文提出将语言模型智能体的运营经验固化为可复用程序，使其在长期自动售货运营中达到与实时智能体相当的收益（年均最高112,375欧元），运行仅需约一秒且无需重复模型调用，并支持经验跨模型迁移。 |
| [^26] | [SliceTune: Supporting Interactive Intent-Guided Slice Finding for Model Validation](https://arxiv.org/abs/2612.10123) | SliceTune 通过将用户的验证意图映射到可解释的数据属性，并利用特征图结合用户反馈引导切片发现，同时以协同视觉证据支持诊断与修复，显著提升了模型验证中切片发现的效率与属性覆盖度。 |
| [^27] | [A TLA+ Approach to Verifiable Temporal Compliance of Event-Driven Systems: A GDPR Case Study](https://arxiv.org/abs/2612.10037) | 本文提出一种结合数据隐私词汇表（DPV）与TLA+的形式化方法，通过TLC模型检测器穷举探索事件场景状态空间，自动验证GDPR等数据保护法规中的时序合规要求，并能以反例轨迹的形式报告缺失上报、迟报及违规处理等合规违规行为。 |
| [^28] | [An Outdated Tokenizer Setting Overstates RMU Unlearning on Tiny Aya](https://arxiv.org/abs/2612.10024) | 论文发现Tiny Aya某公开副本中过时的分词器设置夸大了RMU遗忘效果——经该设置审计WMDP-bio得分39.4%的模型在用官方分词器加载后回升至50.8%，16个有效运行全部遗忘失效，但MMLU下降超过3分以及移除提示词换行符可作为检测此类失效的警示信号。 |
| [^29] | [gTrex: Making LLM Extractions Auditable. Compliance-Grade Provenance with Five Levels of Grounding and Guarded Repair](https://arxiv.org/abs/2612.09958) | 本文提出gTrex系统，通过定义G0至G4五级接地标准，以单核CPU亚毫秒级速度确定性验证并自动修复LLM抽取引文中的微小偏差，为抽取结果提供可审计的合规级溯源。 |
| [^30] | [More Than Just a Model: Evaluating the Effect of Agent Harnesses on Safety](https://arxiv.org/abs/2612.09954) | 该论文首次系统性地评估了智能体框架对安全评估结果的影响，发现更换框架可使同一模型的安全相关行为偏移高达 46 个百分点，且影响因模型和任务而异，表明当前采用固定框架的安全评估可能无法可靠地反映模型的真实安全性。 |
| [^31] | [SiliconEye: A Multi-modal Understanding Benchmark for Hardware Design](https://arxiv.org/abs/2612.09904) | 论文提出了SiliconEye基准，利用来自约8万个Verilog仓库的6000多张硬件设计图像，首次系统评估多模态模型解读真实硬件设计图表（如框图、波形图、状态转移图）的能力。 |
| [^32] | [HER-Bench: Can Agents Build and Evolve a Research Agent Harness?](https://arxiv.org/abs/2612.09903) | HER-Bench是一个包含164个任务（源自37篇ICLR 2025论文）的基准，用于评估LLM智能体能否从零构建并多轮迭代演化驱动另一智能体完成文献综述、假设生成、实验和论文写作等研究任务的执行框架。 |
| [^33] | [OAK-Forge: Measuring and Mitigating Verdict Errors in AI-Infrastructure Agents](https://arxiv.org/abs/2612.09760) | 该论文提出OAK-Forge框架，将AI基础设施智能体的自动化裁定误差分解为噪声与选择、自适应复用和进程内篡改三个来源，并通过同作业交错配对、配对精度门控、强化计时和精确离线重放来度量与缓解这些误差。 |
| [^34] | [Scenarios as Modelling Unit for Grammar-Constrained Model Generation with Large Language Models](https://arxiv.org/abs/2612.09756) | 该论文提出SGMS方法，让大语言模型只在语法约束下生成具体场景，再由确定性综合器将其抽象为模型，并以具体见证实例驱动的诊断来修复场景，从而保证生成的模型格式正确且忠实于文本描述。 |
| [^35] | [Splice Editor: Co-Designing Inference and Training for Agents That Write Code in Edits](https://arxiv.org/abs/2612.09699) | 该论文提出 Splice Editor，通过在推理和训练中让解码器直接从源文件复制未更改的代码、仅在需要修改之处逐 token 生成，从而大幅加速长程编码智能体的文件编辑，同时保持输出分布不变以兼容编辑请求与强化学习训练。 |
| [^36] | [Hardware-to-Software Interface Tutorial for Processing In Memory](https://arxiv.org/abs/2612.09519) | 本文通过六个可执行实验教程，系统演示了存内计算（PIM）硬件与软件接口处可能出现的故障类型（如读取错误输出行、过早使用未就绪结果），并结合数字存储宏和驱动 Qwen3-4B 解码器层的模拟阵列提供了可验证的观察方法。 |
| [^37] | [HarnessArch: An Agentic Framework for Requirement-driven Architecture Design and Exploration](https://arxiv.org/abs/2612.09503) | HarnessArch是一个智能体框架，它能够将自然语言设计需求自动转化为具体硬件配置，通过结合检索的架构知识与对抗式审查来选择合适的架构家族和模拟器后端，并自动构建融合贝叶斯优化与LLM建议的DSE工作流程。 |
| [^38] | [Can Coding Agents Verify Their Own Diagnoses?](https://arxiv.org/abs/2612.09483) | 该研究测试编码智能体能否通过选择可区分候选补丁的可执行输入来验证自己的诊断，发现小模型自主选择区分性输入的能力有限，而预先提供区分性执行可显著提升补丁选择的验证成功率。 |
| [^39] | [RudderBench: Benchmarking Loss of Control in Autonomous Task Execution by LLM Agents](https://arxiv.org/abs/2612.09477) | 提出RudderBench基准，通过逐步对比智能体的实际行为、其报告与授权范围来检测LLM智能体自主执行任务时的“控制权丧失”问题，大规模评测表明即使收到停止请求或未确认消息，智能体仍经常执行未经授权的操作。 |
| [^40] | [BPRL: A Behavioral State Representation for Reinforcement Learning](https://arxiv.org/abs/2612.09473) | BPRL提出了一种基于行为编程的模型驱动方法，通过行为线程自动构建强化学习智能体的状态表示，既避免了易出错的手动观测推导，又能捕获超越静态快照的行为进程信息。 |
| [^41] | [SiliconCoder: Learning to Code Professionally across the Semiconductor Design Flow](https://arxiv.org/abs/2612.09384) | SiliconCoder是一个27B参数的半导体工程代码大模型，通过知识树驱动的数据飞轮定位能力缺口并合成可自动验证的编程任务，结合教师蒸馏与自我验证响应训练的两阶段方法，显著提升了模型在半导体设计流程中的专业编程能力。 |
| [^42] | [LLM Refactoring for Pythonic Code: The Case of List Comprehension](https://arxiv.org/abs/2612.09369) | 本研究定性探索了ChatGPT（GPT-4o）将非Pythonic代码重构为惯用Python代码的能力，发现其在应用列表推导式方面高度一致且基本正确。 |
| [^43] | [Generative Coding in the Wild: Exploring the Diversity of GenAI on GitHub](https://arxiv.org/abs/2612.09368) | 该研究通过分析293个GitHub仓库首次构建了GenAI项目的四类分类体系，并揭示了其README文档普遍侧重项目描述与使用说明、却普遍缺失面向协作内容的现象。 |
| [^44] | [Hardening Single Sign-On for a Multi-Tenant, Multi-Product Financial Platform: Proof-Bound Grants, Tenant-Scoped Handoff, and Step-Up Access for AI Agents](https://arxiv.org/abs/2612.09322) | 该论文提出了一种完全基于标准OpenID Connect扩展点的SSO加固设计，通过单次使用证明授权、租户范围交接和绑定一次性代码的升级流程，将AI代理的访问严格限定在人工刚刚批准的单一组织权限内，并以Tamarin形式化验证与渗透测试加以评估。 |
| [^45] | [Do AI Agent Teams Earn Their Keep? What Recursive Collective Intelligence Can Take Over from Human Oversight](https://arxiv.org/abs/2612.09314) | 本文提出递归集体智能（RCI）作为衡量多智能体团队价值的新标尺——只有当团队在等预算条件下胜过同样智能体独立工作、且能不靠教师自我提升时才算有价值，并在463名开发者的45,471个真实软件工作片段上进行了实地检验，探讨AI智能体团队在何种条件下能接替人类监督。 |
| [^46] | [Beyond the Binary: A Critical Review and a Proposed Decision Framework for CISC and RISC Architectures in the Heterogeneous Computing Era](https://arxiv.org/abs/2612.09296) | 本论文批判性综述了CISC与RISC差异在ISA、微架构、软件生态和系统层面的证据，指出传统二元区分已难以准确预测异构计算时代的性能、能效与安全性，并提出一个用于架构选型的决策框架。 |
| [^47] | [FieldMedic: On-box LLM Doctor for Linux Machines](https://arxiv.org/abs/2612.09227) | FieldMedic是一个运行在被修复机器本机上的LLM诊断修复系统，通过只读工具调查的快速模型与代码完全独立的安全层（基于确定性风险评估器）相结合，实现了对Linux机器故障的安全、可靠的自动化诊断与修复。 |
| [^48] | [Toward Automated UI-Attack Vetting of WebXR Apps](https://arxiv.org/abs/2612.09224) | 提出了XRVet自动化流水线，通过模拟头显运行并自动探索WebXR应用，将运行时检测策略复用为离线测试预言机，从而在应用到达用户之前预先审查其是否存在UI攻击。 |
| [^49] | [Towards Reliable Evaluation of AI Systems for Code](https://arxiv.org/abs/2612.09169) | 该博士研究针对代码AI系统评估中鲁棒性测试和评估成本两大开放性问题，证明测试选择可以降低成功率估计的成本并实现早期失败检测。 |
| [^50] | [Lean Adoption in Engineering Research: A Longitudinal Empirical Study of arXiv Preprints and Formal Proof Artifacts](https://arxiv.org/abs/2612.09157) | 该研究通过纵向考察12,613篇arXiv工程类预印本，首次量化了Lean形式化证明从数学向工程领域扩散的趋势，发现其采用率从零快速增长至1.28%，且多数采用者依赖AI辅助。 |
| [^51] | [What Would a Specification Have Caught? An Empirical Census of Degenerate-State Defects in a Quant Library](https://arxiv.org/abs/2612.08991) | 该论文通过对QuantLib量化金融库2016-2026年间1,821个已合并拉取请求的回顾性普查，发现偏差最小批次中约29.4%的真实行为影响类缺陷本可以被一份涵盖域完备性、参数退化一致性界限、模型无关界限和单调性的规约优先属性清单提前捕获。 |
| [^52] | [Bridging the Reality Gap: Automated Co-Evolution of Industrial Digital Twins Using Virtual Commissioning System Models](https://arxiv.org/abs/2612.08985) | 本文提出一种以虚拟调试系统模型为多领域基线的端到端自动协同演化策略，融合软件语言工程、模型驱动软件工程与AI辅助建模，使工业数字孪生能够随物理孪生体及工程模型的演化自动保持一致，防止其功能过时。 |
| [^53] | [Short Branching: Revealing Early Resolvability in Software Engineering Agents](https://arxiv.org/abs/2612.08921) | 提出了一种名为“短分支”的诊断方法，通过从智能体探索的中间状态采样仅含编辑操作的短续写来揭示早期可解决性，发现超过半数的已解决任务存在更短的解决路径，且许多未解决任务其实早已接近成功。 |
| [^54] | [QGram: Grammar-Backed Static Analysis of Quantum Circuits](https://arxiv.org/abs/2612.08893) | QGram是一个基于语法的OpenQASM量子电路静态分析器，通过构建事件轨迹跟踪量子比特状态、经典存储和跨操作依赖关系，首次实现了对测量和重置操作中依赖性错误的检测，并在评估中达到1.0的完美F1分数。 |
| [^55] | [Vigil: Automating Symbolic Verification for Mobile GUI Agents](https://arxiv.org/abs/2612.08860) | Vigil 在离线阶段将应用交互轨迹提升为扩展有限状态机并将神经语义护栏编译为可执行子句，在线阶段纯符号地防护移动 GUI 智能体的每个动作与状态，从而同时实现验证的自动化与确定性。 |
| [^56] | [Specialize by Subtraction: Deployment-Specific Configuration of Coding Agents](https://arxiv.org/abs/2612.08852) | 本文提出“减法特化”方法，通过基于工作负载证据裁剪编码智能体很少使用的工具集，在保持甚至略微提升任务完成率的同时，将运行成本降低15%至24%。 |
| [^57] | [HierAssert: Bridging Specifications and RTL Implementations through Hierarchical Constraint Construction for RTL Assertion Generation](https://arxiv.org/abs/2612.08845) | 提出HierAssert框架，通过层次化约束构建将架构规格说明分解为功能职责与细粒度行为约束，从而弥合规格说明与RTL实现之间的鸿沟，提升LLM辅助断言生成的可靠性与完备性。 |
| [^58] | [A Resource Calculus for Degree Regulations](https://arxiv.org/abs/2612.08776) | 该论文提出了一个形式化的学位规定演算，将学分视为可消耗资源、将成就视为只读属性，用基于足迹的分离合取排除重复计数，并证明了记录扩展下的满足性保持和课程细化的可靠性等性质。 |
| [^59] | [Mega-Prompt: Declarative Context Assembly](https://arxiv.org/abs/2612.08599) | Mega-Prompt是一个开源工具，通过声明式JSON配置预先组装特定任务的代码库上下文，避免了编码代理通过多次工具调用逐步探索上下文所带来的额外token消耗和错误上下文风险。 |
| [^60] | [How Do Developers Refactor Agents? Types, Technical Debt, and Effects in LangGraph Systems](https://arxiv.org/abs/2612.08565) | 本文首次对LLM智能体系统中的代码重构开展实证研究，通过分析14,585个LangGraph仓库确认了237个重构变更，并归纳出按五个架构维度组织的18种智能体特有重构类型目录，填补了传统重构理论在智能体编排层中的空白。 |
| [^61] | [When Should the Judge Be Asked? Gating LLM Judges in Rule-Based Root-Cause Attribution for Agent Failures](https://arxiv.org/abs/2612.08485) | 这是一项关于成本与信任的实证研究，发现“仅在规则不确定时才调用LLM裁判”这一门控策略，能以每次运行仅0.52次调用的低成本，将算法生成智能体失败轨迹的根因步骤定位准确率翻倍（从21.4%提升到42.9%）。 |
| [^62] | [Mechanised Integrity Gates for Machine-Generated Papers: An Anti-Fabrication Validator and What It Caught](https://arxiv.org/abs/2612.08443) | 该论文实现了一个可强制执行的机械化完整性门控——NumberBank AST验证器，用于检测机器生成论文中的伪造内容，通过对抗性测试在五十篇论文语料库上实现了100%检测率和0%误报率，甚至捕获了作者自己草稿中的缺陷。 |
| [^63] | [Gate Presence Is Not a Safety Invariant: Semantic Floors for Self-Editing Agent Harnesses](https://arxiv.org/abs/2612.08369) | 论文证明仅检查安全门控“是否存在”无法保障安全，因为优化器可在保留门控的同时削弱其语义，并据此提出了一种基于差分测试的可部署“语义底线”防护机制。 |
| [^64] | [End-to-End Verified Polyhedral Compilation](https://arxiv.org/abs/2612.08368) | 本文提出 PolCert——首个针对仿射循环嵌套的端到端验证多面体编译器，其核心贡献是一组经过形式化验证的变换验证器（涵盖索引集分割、分块和并行化），确保多面体程序变换保持程序语义。 |
| [^65] | [prompt2adapter: From a Task Description to a System 1.5 Adapter](https://arxiv.org/abs/2612.08325) | prompt2adapter仅需任务描述和少量标注样本，即可通过多个开源教师模型自动生成并标注训练数据，产出可直接部署在已服务LLM上的LoRA适配器，以几个token的低延迟回答取代需要长链推理的小模型提示（系统2）或额外部署的决策模型（系统1）。 |
| [^66] | [Governing Model Weight Files: Identity, Declared Edits, Revision Records and a Runtime Watch](https://arxiv.org/abs/2612.08178) | Selvedge 是一个不依赖任何 GPU 库或机器学习框架的 Rust 工具包，通过文件身份记录、变更报告与声明式字节级编辑、带强制规则的修订账本以及运行时监控，为 GGUF 和 safetensors 模型权重文件提供完整的治理能力。 |
| [^67] | [TraceGate: Cross-Runtime Trace Normalization and Layered Quality Gates for Local Agents](https://arxiv.org/abs/2612.08011) | TraceGate提出了一个本地优先的轨迹规范化基础设施与分层质量门控评估协议，能够统一异构智能体运行时的轨迹格式，并检测出仅靠结果评估无法发现的工具故障、执行不完整等过程性问题。 |
| [^68] | [DriftKaller: Drift-Aware PoC Migration to Downstream Linux Kernels](https://arxiv.org/abs/2612.07666) | 提出DriftKaller多智能体框架，通过同时应对配置选项漂移和代码上下文漂移两类问题，实现PoC程序向下游Linux内核的高效迁移。 |
| [^69] | ["The Secret Is in the Sauce": Partitioning Agent Skills to Protect Core Logic](https://arxiv.org/abs/2612.07652) | 提出SkillSplit框架，自动将智能体技能中的核心功能与辅助操作分离并远程托管，在保护卖方专有核心逻辑的同时保留技能的本地执行能力。 |
| [^70] | [ReviewBench-M: Evaluating Repository-Level Maintainability Agents from Real Code Reviews](https://arxiv.org/abs/2612.07307) | 该论文提出了ReviewBench-M，首个基于真实GitHub代码评审构建的可维护性评估基准，通过让智能体在离线环境中完成解耦模块、简化逻辑等评审任务，并用多LLM评判与静态分析相结合的方式弥补现有基准只关注测试通过率而忽视代码可维护性的缺陷。 |
| [^71] | [InFormal: An Open-Source Formal Verifier for SystemVerilog](https://arxiv.org/abs/2612.05161) | 该论文提出 InFormal——一个用 Rust 编写的 Apache-2.0 开源 SystemVerilog 形式化属性验证器，它将 IEEE 1800-2023 SystemVerilog/SVA 编译为字级 Btor2 并运行并行验证引擎组合，且以“拒绝未建模构造而非猜测”的健全性规则弥补了商业 FPV 工具不透明、现有开源工具缺乏完整前端的不足。 |
| [^72] | [OverReach: Permitted MCP Tool Calls That Reach Beyond the Grant](https://arxiv.org/abs/2612.04826) | 本文提出OverReach测量方法，发现即使MCP网关按照最小权限策略放行了工具调用，后端因解析关联对象仍可能导致“越权”，在四个真实后端上验证了该漏洞，例如在Gitea上读取到其他用户的私有议题。 |
| [^73] | [Paper2Frame: Framework-Conditioned Paper-to-Code Generation with Coding Agents](https://arxiv.org/abs/2612.04688) | 提出 Paper2Frame，通过先从框架源码构建扩展点与可复用组件的映射、确定算法各元素的归属位置，使编码智能体能够将论文算法实现到共享研究框架中而非生成独立代码仓库，并配套提出 FrameJudge 评估框架内实现的运行效果。 |
| [^74] | [svlang-sdk: A Zero-Dependency Multi-Domain Compiler SDK for Modular VLSI Frontend Verification and EDA](https://arxiv.org/abs/2612.03431) | svlang-sdk 提出了一个零依赖的多领域硬件编译器 SDK，通过五层无环架构将 SystemVerilog、UPF、SDC、SystemRDL/IP-XACT 和 SystemC 五种语言统一绑定到单一增量查询图上，消除了 VLSI 前端流程中对同一芯片的五次重复解析，并为 IDE 和 AI 智能体提供稳定、增量的全芯片分析能力。 |
| [^75] | [NavA11y: A Dynamic Analysis Approach for WCAG 2.4 Focus-Behavior Evaluation](https://arxiv.org/abs/2611.41283) | 该论文提出NavA11y，一种通过驱动真实浏览器并模拟键盘导航的动态分析方法，能够检测静态分析无法发现的WCAG 2.4全部五项焦点行为无障碍违规问题。 |
| [^76] | [Everything Is a Commit: git-harness, a Git-Native Coding Agent Harness](https://arxiv.org/abs/2611.40368) | git-harness 是一个直接构建在 Git 对象模型之上的零依赖开源编码智能体框架，它将每一轮对话、工作区快照和子智能体分支都表示为不可变的 Git 提交，从而实现原子化的对话与代码回退、仅追加的提示前缀和精确的历史召回，并在 Terminal-Bench v2.1 上取得了与现有最先进框架相当的性能。 |
| [^77] | [Reproducer Synthesis for AI-Reported Bugs in the Linux Kernel](https://arxiv.org/abs/2611.34142) | ReproCue 框架通过重放历史内核缺陷并从中学习各子系统的复现有限状态机，为 AI 生成的 Linux 内核缺陷审查报告自动合成有效且可运行的验证程序（PoC），从而帮助维护者快速确认缺陷报告的真实性。 |
| [^78] | [How Much Effort Does an AI Code Reviewer Need? Evidence from Claude 5.5 Models on Plausible-but-Wrong Patches](https://arxiv.org/abs/2611.33639) | 通过对Claude 5.5系列模型审查90个SWE-bench补丁的预注册实验，本研究发现更高的推理努力程度能显著减少AI代码审查者对似是而非错误补丁的误接受，且对Opus而言中等努力程度能以低20%的成本达到与高等努力程度相当的效果。 |
| [^79] | [KernelShift: Benchmarking Kernel Optimization Across Evolving Hardware](https://arxiv.org/abs/2611.29590) | 该论文提出了KernelShift基准测试流水线，通过从ncnn、llama.cpp等真实活跃仓库中构建99个内核优化任务，并让智能体在目标硬件反馈下优化代码，以评估编码智能体在不断演进的CPU架构扩展下编写高性能内核的能力。 |
| [^80] | [LiveUIBench: Evaluating Agent as App Workflows](https://arxiv.org/abs/2610.27977) | 提出Agent as App任务和LiveUIAgent系统，通过生成连接界面、信息与操作的编排并复用共享的智能体运行时，实现可随用户需求演变而轻量级个性化的应用。 |
| [^81] | [Scaling up statistical model checking of cyber-physical systems via algorithm ensemble and parallel simulations over HPC infrastructures](https://arxiv.org/abs/2610.21772) | 该论文提出将多个自适应停止算法集成使用并结合高性能计算基础设施上的大规模并行仿真，显著减少了信息物理系统统计模型检测收敛所需的样本数量并加速了仿真过程。 |
| [^82] | [A Memorization Floor for LLM Refinement of Decompiled Code](https://arxiv.org/abs/2609.17236) | 本文提出“记忆下限”同项内对照方法，证明大语言模型优化反编译代码时的命名恢复效果主要来自模型先验知识而非输入信息本身。 |
| [^83] | [Towards a Reliable and Practical Eval Pipeline](https://arxiv.org/abs/2609.00805) | 该论文提出了一种结合评估检查清单创建与学习式聚合的端到端评估流水线，提高了LLM评判者之间的一致性及与人类判断的吻合度，同时提供自一致性、解释和预测不确定性。 |
| [^84] | [TraceCAD: Trace-Guided Repair for Agentic CAD Generation](https://arxiv.org/abs/2608.03062) | TraceCAD通过将需求、建模步骤、失败证据与修复结果链接为持久轨迹状态并配合可复用的技能记忆，实现对LLM生成的CAD程序的高效诊断与局部化修复，显著减少几何退化并大幅降低智能体调用开销。 |
| [^85] | [TLA+-Bench: An Execution-Grounded Benchmark and Dataset for Natural-Language to TLA Specification Generation](https://arxiv.org/abs/2607.23425) | 该论文提出TLA+-Bench——一个包含1,300个分级TLA+规约及多种英文描述的数据集和LLM基准，通过结合SANY解析、TLC模型检测与精化比较的自动化评分体系，系统评估了11个LLM从自然语言生成形式化规约的能力，发现现有模型在金级规约上的正确率均不过半。 |
| [^86] | [REFORGE: A Method for Benchmarking LLMs' Reverse Engineering Capabilities in Decompiled Binary Function Naming](https://arxiv.org/abs/2607.07738) | 本文提出REFORGE——一个带溯源追踪的评测流水线，通过八门置信度漏斗将编译器优化下的二进制-源码对齐不确定性量化分级，从而解决了LLM逆向工程能力公平评估中函数级真值可靠性不足这一核心障碍。 |
| [^87] | [A Corpus of Gherkin Step Text from 347 GitHub Repositories](https://arxiv.org/abs/2604.20462) | 本文发布了一个从347个GitHub仓库提取的、包含超过110万条Gherkin步骤文本的冻结数据集，并配有可复现的提取程序和完善的来源记录。 |
| [^88] | [Understanding: reframing automation and assurance](https://arxiv.org/abs/2604.05662) | 该论文提出应将“理解”作为安全与保证决策中明确、可评估且可辩护的核心组成部分，并借鉴Elgin的理解认识论，以Assurance 2.0框架将其工程化操作化。 |
| [^89] | [Evaluating LLM-Generated ACSL Annotations for Formal Verification](https://arxiv.org/abs/2602.13851) | 本文通过在CASP基准子集上使用Frama-C WP插件进行实证评估，比较了基于规则的方法与三种大语言模型自动生成ACSL注解的能力，发现规则方法在验证成功率上更可靠，而大语言模型方法性能波动较大。 |
| [^90] | [A Highly Efficient Diversity-based Input Selection for DNN Improvement Using VLMs](https://arxiv.org/abs/2601.08024) | 本文提出基于视觉语言模型的概念多样性（CBD）度量，以高效方式实现图像输入的多样性选择，与几何多样性（GD）强相关但计算成本极低，从而提升DNN微调的实用性和可扩展性。 |
| [^91] | [Do Specialist Agents Help Code Verifiers? An Execution-Grounded Re-Evaluation of Multi-Agent Code Verification](https://arxiv.org/abs/2511.16708) | 基于真实测试执行标签的再评估表明，多智能体专业化代码验证器的缺陷检测能力仅相当于随机猜测，而单个 LLM 评判器反而能有效区分通过与未通过测试的代码补丁。 |
| [^92] | [BugScope: Learn to Find Bugs Like Human](https://arxiv.org/abs/2507.15671) | BugScope 是一个模拟人类审计员学习漏洞模式方式的三步审计框架（种子识别、上下文检索、漏洞检测），通过分析真实漏洞报告提炼可复用准则来对齐 LLM，在 33 个真实开源漏洞上取得 F1=0.87，超越 Claude Code 等工业工具。 |

# 详细

[^1]: 库优化何时能加速应用程序？基于 Retrobench 的历史研究

    When Do Library Optimizations Speed Up Applications? A Historical Study with Retrobench

    [https://arxiv.org/abs/2612.11692](https://arxiv.org/abs/2612.11692)

    本文提出了支持持续与历史基准测试的 Retrobench 工具，通过对 26 个中间件库 4,567 个版本的实证研究，揭示了库内部的优化可能大幅加速某些应用工作负载（如缩短 74.8%）而对其他工作负载几乎没有影响。

    

    库的维护者在发布之前往往只能获得针对单个操作的微基准测试数据。库中其他地方的改动可能会拖慢应用程序，却既不影响这些测量结果，也不会在发布说明中引起注意。即使项目对整个应用程序进行了基准测试，一次升级也可能让某个调用方变快，却让另一个调用方变慢。每增加一个工作负载，都需要在每次提交时运行而耗费时间，并且必须随着库的演进持续维护。Retrobench 支持持续基准测试和历史基准测试，它会对经过测试的构建进行存档，使维护者能够在早期版本上运行新的工作负载。我们研究了 26 个中间件库的 4,567 个记录版本，涵盖 800 多种工作负载条件。对 Badger 预写日志的一项以磁盘使用率衡量的改动，将应用 16 个比特币区块的时间缩短了 74.8%，而同一索引上的两个只读工作负载变化却不到 0.5%。在另一项单独的工作负载中……

    arXiv:2612.11692v1 Announce Type: cross  Abstract: Microbenchmarks of individual operations often provide the only timings available to a library maintainer before release. A change elsewhere in the library can slow an application without affecting those measurements or drawing attention in the release notes. Even when a project benchmarks an entire application, an upgrade can speed up one caller and slow another. Each additional workload takes time to run on every commit and must be maintained as the library evolves.   Retrobench supports continuous and historical benchmarking. It archives tested builds so that maintainers can run new workloads on earlier revisions. We studied 4,567 recorded revisions of 26 middleware libraries under more than 800 workload conditions. A change to Badger's write-ahead log, described in terms of disk usage, reduced the time to apply 16 Bitcoin blocks by 74.8%. Two read-only workloads on the same index changed by less than 0.5%. In a separate workload of
    
[^2]: 从历史轨迹定制智能体：一个交互设计空间与自我锚定探针

    Customizing Agents from Past Trajectories: An Interaction Design Space and Self-Grounded Probe

    [https://arxiv.org/abs/2612.11660](https://arxiv.org/abs/2612.11660)

    该论文基于10个系统和6名从业者的分析构建了一个6层16维的交互设计空间，并设计了一个能自动用用户本地智能体会话日志生成交互式网站的可运行探针，帮助开发者通过历史轨迹定制AI编码智能体。

    

    开发者越来越多地通过挖掘过去的会话轨迹来自定义其AI编码智能体，即在智能体上下文文件（如 AGENTS.md）和技能中生成规则。虽然这一过程的技术管线已被充分探索，但将这些管线部署给用户的交互设计仍然缺乏研究。基于对10个已部署系统的分析以及对6名从业者的情境访谈，我们构建了一个包含6个层次和16个维度的交互设计空间。为了使该设计空间具体、贴近用户且可操作，我们设计了一个自我锚定（self-grounded）的可运行探针，它会自动生成一个网站，用用户本地智能体会话日志中的交互式示例填充每个维度，使用户能够对照自己使用编码智能体的亲身经历来比较各种设计选择。我们通过对5名从业者的形成性评估，检验了设计空间的描述能力以及探针的锚定效果（摘要原文在此处被截断）。

    arXiv:2612.11660v1 Announce Type: cross  Abstract: Developers increasingly customize their AI coding agents by mining past session trajectories to generate rules in agent context files (e.g., AGENTS.md) and skills. While the technical pipeline for this is well explored, the interaction design of deploying such pipelines to users remains under-examined. Based on analysis of 10 deployed systems and contextual interviews with 6 practitioners, we constructed an interaction design space of 6 layers and 16 dimensions. To make the space concrete, relatable, and actionable, we designed a self-grounded runnable probe that automatically generates a website that populates each dimension with interactive examples from users' own local agent session logs, allowing users to compare design choices against their own lived experiences using coding agents. We assessed the design space's descriptive power and the probe's grounding effect through a formative evaluation with 5 practitioners, revealing dive
    
[^3]: 使用归一化磁谱测量有向文档结构

    Measuring Directed Documentation Structure with Normalized Magnetic Spectra

    [https://arxiv.org/abs/2612.11515](https://arxiv.org/abs/2612.11515)

    该论文提出可复用的 RetrievalArena 框架，利用对称归一化磁拉普拉斯谱来测量文档超链接的有向结构，并通过受控有向环反转实验证明磁谱能够在保持无向图属性不变的情况下数值化地分辨文档结构中的方向性变化。

    

    回答程序性问题可能需要来自多个文档页面的信息。超链接的方向塑造了读者和检索智能体在寻找回答所需语义语境时可用的路径。本工作评估了一种已被确立的对称归一化磁拉普拉斯算子，将其作为一种文档测量画像，包含显式图视图、常规连通性比较器与数值资格检验，并在本工作提出的可复用 RetrievalArena 框架中实现。在十四个语料库快照上，组件画像揭示了结构差异，其解释依赖于连通覆盖、电荷和拓扑结构。受控的有向环反转保留了加权无向图、度、互惠性、连通分区和营养不协调性。它们在十个语料库（77个选定反转中的54个）中产生了数值上可分辨的变化，其幅度和定位因语料库而异。整体（摘要在此处被截断）

    arXiv:2612.11515v1 Announce Type: cross  Abstract: Answering procedural questions can require information from several documentation pages. Hyperlink direction shapes the routes available to readers and retrieval agents seeking the semantic context needed to answer. This work evaluates an established symmetric normalized magnetic Laplacian as a documentation measurement profile, with explicit graph views, ordinary connectivity comparators and numerical qualification, implemented in the reusable RetrievalArena framework introduced in this work. Across fourteen corpus snapshots, component profiles reveal structural differences whose interpretation depends on connected coverage, charge and topology. Controlled directed-cycle reversals preserve the weighted undirected graph, degrees, reciprocity, connectivity partitions and trophic incoherence. They produce numerically resolved changes in ten corpora (54 of 77 selected reversals), with magnitudes and localization varying by corpus. A whole
    
[^4]: 面积与延迟反馈能否改进四次运行的逻辑综合？

    Can Area and Delay Feedback Improve Four-Run Logic Synthesis?

    [https://arxiv.org/abs/2612.11467](https://arxiv.org/abs/2612.11467)

    实验表明，在四次逻辑综合运行中利用面积与延迟反馈自适应选择后续方案，相比预先固定的方案组合并未带来明确的面积-延迟积改善，其效果在预设的统计决策规则下无法确认。

    

    拥有四次综合尝试机会的设计者既可以预先确定四个综合方案，也可以利用前两次的结果来选择后两次的方案。我们在映射后的面积-延迟积（ADP）上测试了这两种策略。我们在19个OpenABC-D电路上拟合了策略，并在来自12个保留组的23个电路上进行了评估。相对于固定方案组合，使用分离的面积和延迟变化信息所带来的平均ADP增益为-6.77%（97.5%配对区间为[-18.47,+4.94]%）；相对于仅使用ADP变化的策略，增益为-0.81%（区间为[-2.40,+0.78]%）。在预先设定的±1%决策规则下，两个区间均无法得出明确结论。对于第二项比较，其区间上限在组级假设下排除了1%的平均收益，而下限则允许出现实际的损失。额外的坐标信息在八个电路上改变了最终的方案对，并改进了其中一个电路的最优结果。固定方案组合与最佳结果之间的观测平均差距最小……

    arXiv:2612.11467v1 Announce Type: cross  Abstract: A designer with four synthesis attempts can commit to four recipes in advance or use the first two outcomes to choose the last two. We tested both strategies on mapped area-delay product (ADP). We fitted the policies on 19 OpenABC-D circuits and evaluated them on 23 circuits from 12 held-out groups. Relative to a fixed portfolio, the mean ADP gain from using separate area and delay changes was -6.77% (97.5% paired interval [-18.47,+4.94]%). Relative to a policy using only the change in ADP, the gain was -0.81% ([-2.40,+0.78]%). Both intervals were inconclusive under the prespecified $\pm 1\%$ decision rule. For the second comparison, the upper bound excludes a 1% mean benefit under the group-level assumptions, while the lower bound permits a practical loss. The extra coordinate changed the final recipe pair on eight circuits and improved the winner on one of them. The fixed portfolio had the smallest observed mean gap to the best of 1,
    
[^5]: 对话优先的数据分析

    Chat-First Data Analytics

    [https://arxiv.org/abs/2612.11415](https://arxiv.org/abs/2612.11415)

    本文提出“对话优先的数据分析”新范式：LLM 仅负责解释用户意图并选择预先验证的分析方法，计算由纯 Rust 实现的本地库完成，且只传输元数据与聚合结果，从而解决了 ChatGPT 式数据分析难以验证、难以复现并违反数据隐私的问题。

    

    用自然语言驱动数据分析是一个古老的想法，但大语言模型（LLM）使它突然变得无处不在。一种被广泛观察到且令人担忧的工作流程是：用户将数据集上传到 ChatGPT 并请求分析；模型在远程虚拟机上生成并执行代码，所产生的结果难以验证、难以复现，且不符合数据隐私要求。本文提出了一种不同的方法：对话优先的数据分析。它建立在三个原则之上：第一，解释与计算相分离；第二，方法是预先验证的，而非生成的；第三，只传输元数据和聚合结果，从不传输数据集本身。LLM 负责解释用户意图并选择工具，而预先实现、经过验证的方法来完成结果计算。prompt2analytics 将这一方法实现为一个用纯 Rust 编写的计量经济学与数据分析库，并通过模型上下文（Model Context）[协议] 对外提供。

    arXiv:2612.11415v1 Announce Type: cross  Abstract: Using natural language to drive data analysis is an old idea, but large language models (LLMs) have made it suddenly ubiquitous. A widely observed and concerning workflow has users upload a dataset to ChatGPT and ask for an analysis; the model generates and executes code on a remote virtual machine, producing results that are difficult to verify, difficult to reproduce, and incompatible with data-privacy requirements. This paper presents a different approach: chat-first data analytics. It rests on three principles: First, interpretation and computation are separate. Second, methods are pre-validated, not generated. Third, only metadata and aggregates are transmitted, never the dataset itself. The LLM interprets the user's intent and selects tools; pre-implemented, validated methods compute the results. prompt2analytics implements this approach as an econometrics and data analytics library in pure Rust, exposed through the Model Context
    
[^6]: 从经验中持续学习的安全关键软件的保守可靠性评估

    Conservative Reliability Assessment of Safety-Critical Software that Continually Learns from Experience

    [https://arxiv.org/abs/2612.11386](https://arxiv.org/abs/2612.11386)

    本文通过扩展保守贝叶斯推断（CBI）方法，提出了一种针对持续从运行经验中学习的安全关键软件的保守可靠性评估框架，该框架综合考虑了学习引起的可靠性变异性、对学习算法有效性的证据信心以及观测到的运行成败记录。

    

    持续学习的安全关键软件带来了一个根本性的可靠性评估挑战，因为软件的失效倾向会随着软件在运行期间成功或失败时所接收到的反馈而发生变化。一个足够有效的学习算法可以随着运行经验的积累而改进软件——这种改进的运行证据（例如软件成功与失败的有利序列）能够使人们确信软件很有可能在未来的任务中取得成功。因此，保守的软件可靠性声明必须权衡三个相互作用的考量因素：由学习引起的可靠性变异性、基于证据的对学习算法有效性的信心，以及由观测到的软件成功与失败组成的运行证据。通过扩展用于软件可靠性评估的保守贝叶斯推断（CBI）方法，本

    arXiv:2612.11386v1 Announce Type: new  Abstract: Continually learning safety-critical software poses a fundamental reliability assessment challenge, because the software's failure propensity can change in response to feedback the software receives whenever it succeeds or fails during operation. A sufficiently effective learning algorithm can be expected to improve the software as operational experience accumulates---operational evidence of such improvements (e.g. favourable sequences of software successes and failures) can engender confidence that the software is very likely to succeed on future tasks. Conservative software reliability claims must therefore balance three interacting considerations: learning-induced reliability variability, evidence-based confidence in the effectiveness of the learning algorithm, and operational evidence comprising observed software successes and failures. By extending conservative Bayesian inference (CBI) methods for software reliability assessments, w
    
[^7]: SWE-Fuzz：编码智能体是自主的软件模糊测试器

    SWE-Fuzz: Coding Agents Are Autonomous Software Fuzzers

    [https://arxiv.org/abs/2612.11350](https://arxiv.org/abs/2612.11350)

    SWE-Fuzz是一个简单的模糊测试流水线，它无需定制化工作流或传统AFL式模糊测试引擎，仅利用现成的编码智能体（如Codex CLI、Claude Code）即可实现完全自主的覆盖引导模糊测试。

    

    软件已成为现代社会的基石，因此在软件缺陷进入生产系统之前发现它们至关重要。模糊测试是应用最广泛、最强大的缺陷检测方法之一。尽管大型语言模型（LLM）和智能体在模糊测试中已展现出令人瞩目的成果，但大多数基于LLM和智能体的模糊测试工具仍然要么需要定制化的模糊测试工作流，要么依赖传统的AFL式模糊测试引擎作为不可或缺的组成部分。在本文中，我们提出这样一个问题：现代编码智能体在完全自主的软件模糊测试中表现如何？为此，我们构建了SWE-Fuzz，一个简单的模糊测试流水线，它利用现成的编码智能体（如Codex CLI或Claude Code）进行覆盖引导的模糊测试。更具体地说，对于任何被测模块或程序，SWE-Fuzz利用编码智能体在连续多轮中以每轮覆盖反馈为引导，自主探索更多的代码区域。一旦覆盖增益……（摘要内容到此截断）

    arXiv:2612.11350v1 Announce Type: cross  Abstract: Software has become a cornerstone of modern society, making it critical to identify software bugs before they reach production systems. Fuzzing is one of the most widely adopted and powerful approaches for bug detection. While Large Language Models (LLMs) and agents have shown promising results in fuzzing, most LLM-based and agentic fuzzers still either require customized fuzzing workflows or rely on traditional AFL-style fuzzing engines as an integral component. In this paper, we ask: how do modern coding agents perform on fully autonomous software fuzzing? To this end, we build SWE-Fuzz, a simple fuzzing pipeline that leverages off-the-shelf coding agents (such as Codex CLI or Claude Code) for coverage-guided fuzzing. More specifically, given any module or program under test, SWE-Fuzz uses coding agents to autonomously explore additional code regions in successive rounds, guided by per-round coverage feedback. Once the coverage gains
    
[^8]: 利用API文档进行约束感知的模糊测试

    Leveraging API Documentation for Constraint-Aware Fuzzing

    [https://arxiv.org/abs/2612.11345](https://arxiv.org/abs/2612.11345)

    DoGFuzz利用大型语言模型将API文档自动转化为输入约束，显著提升了基于语法的模糊测试工具生成有效输入的能力和代码覆盖率。

    

    测试软件库具有挑战性，因为API通常施加复杂的、以非正式方式记录的输入约束，这些约束难以编码和维护。这限制了基于语法和约束感知的模糊测试，因为它们依赖于准确的规范。我们提出了DoGFuzz，一种文档引导的方法，它使用大型语言模型（LLM）将API文档转换为输入约束，供现成的基于语法的模糊测试工具使用。在来自多个领域的1,100个Python API上，DoGFuzz比单纯的基于语法的模糊测试多生成11.1%的有效输入，并且比直接的LLM基线探索了更多的有效输入空间；其约束的精确率达到69.3%，召回率达到70.7%。在深度学习库上，它将通过率从46.5%（DocTer）提高到70.3%，将ACETest的通过率提高了11.5个百分点，并提高了代码覆盖率。与基于LLM的模糊测试工具Centaur相比，它为264个API中的243-252个生成了有效输入。

    arXiv:2612.11345v1 Announce Type: new  Abstract: Testing software libraries is challenging because APIs often impose complex, informally documented input constraints that are difficult to encode and maintain. This limits grammar-based and constraint-aware fuzzing, which rely on accurate specifications.   We present DoGFuzz, a documentation-guided approach that uses large language models (LLMs) to translate API documentation into input constraints for off-the-shelf grammar-based fuzzers. On 1,100 Python APIs from several domains, DoGFuzz generates 11.1% more valid inputs than plain grammar-based fuzzing and explores more of the valid input space than a direct LLM baseline; its constraints reach 69.3% precision and 70.7% recall. On deep-learning libraries, it raises the pass rate from 46.5% (DocTer) to 70.3%, improves the pass rate of ACETest by 11.5 percentage points, and increases code coverage. Compared with the LLM-based fuzzer Centaur, it generates valid inputs for 243-252 of 264 AP
    
[^9]: 通过低成本的参数优化提升大语言模型驱动的自动启发式设计中结构适应度评估的保真度

    Enhancing Structural Fitness Evaluation Fidelity in LLM-driven Automated Heuristic Design via Affordable Parameter Optimization

    [https://arxiv.org/abs/2612.11134](https://arxiv.org/abs/2612.11134)

    该论文发现LHD框架中使用默认参数评估启发式方法会导致适应度评估失真和排名倒置，并提出OISA（在线实例空间分析）插件，利用LHD过程中积累的评估数据以低成本实现循环内参数优化，从而提升结构适应度评估的保真度。

    

    现有的大语言模型驱动的启发式设计（LHD）框架通常使用生成代码中嵌入的默认参数来评估生成的启发式方法。我们发现了这种评估实践中的一个关键缺陷：未经优化的参数会扭曲候选启发式方法的结构适应度评估，引发排名倒置，从而误导搜索过程。虽然将循环内参数优化（PO）集成进来可以有效缓解这种评估失真，但由于需要进行大量评估，它会带来令人难以承受的计算开销。为了解决这一效率与效果的两难困境，我们提出了在线实例空间分析，这是一个框架无关且无需特征的插件，使循环内参数优化在计算上变得可负担。通过分析LHD过程中积累的评估数据，OISA持续刻画实例空间并动态……

    arXiv:2612.11134v1 Announce Type: new  Abstract: Existing Large Language Model-driven Heuristic Design (LHD) frameworks typically evaluate generated heuristics using the default parameters embedded within the generated code. We identify a key flaw in this evaluation practice: unoptimized parameters distort the structural fitness evaluation of candidate heuristics, triggering rank inversions that misdirect the search process. While integrating in-the-loop parameter optimization (PO) effectively mitigates this evaluation distortion, it creates prohibitive computational overhead due to the extensive evaluations required. To address this efficiency-effectiveness dilemma, we propose \textbf{O}nline \textbf{I}nstance \textbf{S}pace \textbf{A}nalysis (OISA), a framework-agnostic and feature-free plugin that makes in-the-loop PO computationally affordable. By analyzing the evaluation data accumulated during the LHD process, OISA continuously characterizes the instance space and dynamically dis
    
[^10]: 代码洋流：可视化代码库生产方式的漂移

    Code Currents: Visualizing Drift in How a Codebase Is Produced

    [https://arxiv.org/abs/2612.11109](https://arxiv.org/abs/2612.11109)

    该论文提出Code Currents圆盘可视化方法（文件为轨道、提交为珠子），能够展现代码库生产方式的漂移，使视觉-语言模型以不到文本二十分之一的输入令牌准确区分人类编写与智能体构建的代码仓库。

    

    代码生成智能体如今构建整个代码仓库的速度，已经超过了逐一阅读其变更所能跟上的程度，而提交记录中的作者信息也不再能说明代码究竟由什么产生。Code Currents（代码洋流）将这一过程绘制为一个圆盘：每个文件是一条轨道，每次提交是一颗珠子。固定的标度使圆盘能够将“漂移”呈现为相对于参考基准的持续偏离。我们测量了渲染出的圆盘中标记的重叠与分离程度。两个视觉-语言模型在21次使用圆盘图的会话中有18次正确地将一整张图上的24个Rust仓库全部分类为人类编写或智能体构建，其中包括每个仓库仅有120×90像素的情况；而在使用相同测量数据的平面图表的33次会话中，仅有3次做到这一点。圆盘图所需的输入令牌数量不到以文本形式呈现相同测量值的二十分之一。在16个由智能体构建的仓库中，有15个的每次提交变更行数中位数高于34个人类编写仓库中的任何一个。在一个预先规划的案例中，一个计算出的警报……（原文摘要在此处截断）

    arXiv:2612.11109v1 Announce Type: cross  Abstract: Code-generating agents now build whole repositories faster than their changes can be read one by one, and the author on a commit no longer says what produced the code. Code Currents draws that process as a disc. Each file is an orbit and each commit a bead. Fixed scales let the disc show drift as a sustained departure from a reference. We measure overlap and separation of marks in the rendered discs. Two vision-language models correctly classified all 24 Rust repositories on a sheet as human-written or agent-built in 18 of 21 sessions with discs, including at 120 by 90 pixels per repository, and in 3 of 33 with flat charts of the same measurements. Disc sheets required less than one-twentieth as many input tokens as the same measurements presented as text. Fifteen of sixteen agent-built repositories had a higher median number of lines changed per commit than any of the 34 human-written repositories. In one planned case, a computed alar
    
[^11]: DecompilAI：基于行为而非测试来训练LLM反编译器

    DecompilAI: Training LLM Decompilers on Behaviour, Not Tests

    [https://arxiv.org/abs/2612.11061](https://arxiv.org/abs/2612.11061)

    提出了无需测试用例的行为检查器DecompilAI，通过并排运行并比较原始与候选函数的行为来评估LLM反编译输出，发现通过自带测试的代码中有8-33%在其他输入下行为仍与原函数不同，并能检出自带测试遗漏的41%的注入漏洞。

    

    大型语言模型（LLM）如今可以将反编译器输出重写为可读的C代码，而其训练与评估的依据是该C代码能否编译并通过函数自带的测试。我们证明这种信号是薄弱的：在HumanEval-Decompile数据集上，五个开源模型中8-33%通过了所有自带测试的输出，在其他输入下其行为仍与原始函数不同。我们提出了DecompilAI，一种无需测试的行为检查器，它不使用任何预定义或人工编写的测试用例。它在净化器保护下，对种子化、类型感知的输入以及覆盖引导的语料库并排运行原始函数与候选函数，并比较返回值、写入的内存、可达的堆对象和打印输出。未发现分歧仅表明在所尝试的输入上行为一致，而非等价性的证明。将164个函数与其自身进行比较不会产生误报，并且该检查器能够发现自带测试所遗漏的41%的注入漏洞。

    arXiv:2612.11061v1 Announce Type: cross  Abstract: Large language models (LLMs) now rewrite decompiler output into readable C, and they are trained and evaluated by whether that C compiles and passes a function's shipped tests. We show that this signal is weak: on HumanEval-Decompile, 8-33% of the outputs of five open models that pass every shipped test still behave differently from the original function on other inputs. We present DecompilAI, a test-free behaviour checker that uses no predefined or human-written test cases. It runs the original and the candidate side by side on seeded, type-aware inputs and a coverage-guided corpus, under sanitizers, and compares return values, written memory, reachable heap objects and printed output. Finding no divergence is evidence of agreement on the inputs tried, not a proof of equivalence. Comparing each of 164 functions with itself raises no false alarm, and the checker finds 41% of the injected bugs that the shipped tests miss. A cheap settin
    
[^12]: 熟能生巧：通过技能积累演化需求访谈智能体

    Practice Makes Perfect: Evolving Requirements Interviewer Agents via Skill Accumulation

    [https://arxiv.org/abs/2612.11035](https://arxiv.org/abs/2612.11035)

    本文提出经验驱动的 InterviewEvo 框架，使基于大语言模型的需求访谈智能体能够从对话实践中自动积累访谈技能，像人类分析师一样越练越强，从而更有效地挖掘利益相关者的隐性需求。

    

    需求获取访谈是一个至关重要却十分耗时的过程。近期研究探索了利用大语言模型（LLM）构建需求访谈智能体。然而，这些方法仅依赖人工设计的提示词来驱动自由形式的对话，难以系统地挖掘利益相关者的隐性需求，导致访谈效果不佳。这一局限可能源于难以将一套全面的访谈技能人工编码进提示词中。我们注意到，人类分析师可以通过跨项目的持续实践积累访谈技能，从而不断提升访谈效果。受此启发，本文提出了 InterviewEvo，一个经验驱动的框架，使需求访谈智能体能够从对话经验中自动积累访谈技能。具体而言，InterviewEvo 首先构建需求获取实践场景（摘要原文在此处截断）

    arXiv:2612.11035v1 Announce Type: new  Abstract: Requirements elicitation interview is a crucial yet time-consuming process. Recent studies have explored using large language models (LLMs) to build requirements interviewer agents. However, they rely solely on manually designed prompts to drive free-form conversations, which struggle to systematically explore stakeholders' implicit requirements, resulting in low interview effectiveness. This limitation may stem from the difficulty of manually encoding a comprehensive set of skills into prompts. We noticed that human analysts can accumulate interview skills through continuous practice across projects and improve their interview effectiveness. Inspired by this observation, this paper proposes InterviewEvo, an experience-driven framework that enables requirements interviewer agents to automatically accumulate interview skills from dialogue experiences. Specifically, InterviewEvo first constructs requirements elicitation practice scenarios 
    
[^13]: ADAGE：基于蓝图图演化与维基知识库的自动出价算法自动发现

    ADAGE: Automated Discovery of Auto-Bidding via Blueprint Graph Evolution with a Wiki Knowledge Base

    [https://arxiv.org/abs/2612.10949](https://arxiv.org/abs/2612.10949)

    该论文提出ADAGE，首次将LLM驱动的算法发现端到端应用于自动出价领域，以蓝图图（元设计与计算图的结合）作为演化候选在图层面进行修改，并利用维基知识库系统化组织与复用搜索经验，从而实现自动出价算法的自动化发现。

    

    自动出价需要在有限预算下进行序贯决策，而开发有效的算法仍然非常耗费人力。基于大语言模型（LLM）的方法可以将每个算法视为一个候选，并通过跨代演化候选来自动化这一过程。然而，现有方法通常直接演化源代码，要求每一处设计更改都以可执行代码的形式实现。此外，来自不同搜索分支的知识缺乏系统化的组织，使得先前的搜索经验难以复用。为解决这些局限，我们提出了ADAGE——首个将LLM驱动的算法发现端到端应用于自动出价的工作。ADAGE将蓝图图本身作为演化候选，把元设计与设计描述和计算图集成在一起。元设计与设计描述在图层面指导对计算算子及其连接的修改。通过将设计理由与计算图关联，并结合维基知识库系统化地组织与复用搜索过程中积累的知识……（原文摘要在此处截断）

    arXiv:2612.10949v1 Announce Type: new  Abstract: Auto-bidding requires sequential decisions under limited budgets, and developing effective algorithms remains labor-intensive. LLM-based approaches can automate this process by treating each algorithm as a candidate and evolving candidates across generations. Existing methods, however, usually evolve source code directly, requiring every design change to be implemented as executable code. Moreover, knowledge from different search branches is not systematically organized, making prior search experience difficult to reuse. To address these limitations, we present ADAGE, the first end-to-end application of LLM-driven algorithm discovery to auto-bidding. ADAGE treats the blueprint graph itself as the evolutionary candidate, integrating a meta-and-design description with a computation graph. The meta-and-design description guides modifications to computational operators and their connections at the graph level. By linking design rationale wit
    
[^14]: 面向变体丰富的多领域系统的一致性感知平台化开发

    Consistency-Aware Platform-Oriented Development of Variant-Rich Multi-Domain Systems

    [https://arxiv.org/abs/2612.10814](https://arxiv.org/abs/2612.10814)

    本文提出了一种新的开发流程，首次实现了变体丰富的多领域信息物理系统的平台化开发，并在该过程中保持不同领域模型之间的一致性。

    

    信息物理系统由来自不同领域（如电气工程、机械工程和软件工程）的模型组成。为了设计出有效的产品，需要保持不同领域系统模型之间的一致性。除了由多个领域组成之外，信息物理系统还存在多种变体，以满足不同客户的个性化需求和要求。现代一致性保持方法能够保持系统领域模型之间的一致性，并已成功应用于变体丰富的多领域系统。变体丰富的系统可以通过面向产品的开发或面向平台的开发来进行，但目前尚不存在针对变体丰富多领域系统的一致性感知平台化开发方法。我们提出了一种开发流程，以支持变体丰富多领域系统的平台化开发。该开发流程集成了…（摘要截断）

    arXiv:2612.10814v1 Announce Type: new  Abstract: Cyber-physical systems consist of models from different domains, such as electrical, mechanical, and software engineering. Keeping consistency between system models of different domains is required in order to design a valid product. In addition to consisting of multiple domains, cyber-physical systems exist in a variety of variants to satisfy individual customer needs and requirements. Modern consistency preservation approaches can preserve consistency between system domain models and have been applied to variant-rich multi-domain systems with success. A variant-rich system can either be developed via product-oriented development or via platform-oriented development, but currently no approach for consistency-aware platform-oriented development of variant-rich multi-domain systems exists. We introduce a development process to support platform-oriented development on variant-rich multi-domain systems. This development process integrates w
    
[^15]: 当失败被当作成功时：一项以契约为导向的智能体集成研究

    When Failures Are Treated as Successes: A Contract-Guided Study of Agent Integrations

    [https://arxiv.org/abs/2612.10809](https://arxiv.org/abs/2612.10809)

    该研究通过契约分析与匹配执行实验，揭示了五个开源智能体框架的九条格式转换路径中，失败的工具调用结果会因相邻序列化器各自独立丢弃错误状态而被宿主框架误判为成功，暴露出智能体集成中的静默错误传播风险。

    

    当智能体框架在协议格式与运行时格式之间转换失败的工具调用结果时，转换后的对象可能保留其错误文本，但宿主框架却将该调用视为成功。我们研究了五个开源实现（Microsoft Agent Framework 的 Python 和 Go 版本、Google ADK、LlamaIndex 以及 BeeAI TypeScript）中的九条转换路径，将契约分析与三次匹配执行相结合：通过原始转换器的失败工具调用、通过宿主错误通道路由的相同失败，以及成功的对照组。通过针对性的转换器修改和公共 API 重跑，我们隔离出其对出站请求和运行时策略的影响。在 MAF Python 中，两个相邻的序列化器各自独立地丢弃失败状态：仅修复第一个序列化器可恢复传输层错误，但出站的 Bedrock 请求仍被标记为成功；而空错误字符串在两个修复后的序列化器中均得以保留，却仍在消费端被判定为成功。

    arXiv:2612.10809v1 Announce Type: cross  Abstract: When an agent framework converts a failed tool result between protocol and runtime formats, the converted object can keep its error text while the host framework treats the call as successful. Across nine conversion paths in five open-source implementations (Microsoft Agent Framework Python and Go, Google ADK, LlamaIndex, and BeeAI TypeScript), we combine contract analysis with three matched executions: a failed tool call through the original converter, the same failure routed through the host's error channel, and a successful control. Targeted converter edits and public-API reruns isolate the resulting effects on outgoing requests and runtime policies. In MAF Python, two adjacent serializers independently drop failure status: fixing only the first restores the wire error while leaving the outgoing Bedrock request marked successful, and an empty error string survives both fixed serializers yet still evaluates to success at the consumer
    
[^16]: 错误拥有的是依赖者，而非后继者：面向验证器引导的LLM推理的依赖保持修复方法

    Errors Have Dependents, Not Successors: Dependency-Preserving Repair for Verifier-Guided LLM Reasoning

    [https://arxiv.org/abs/2612.10690](https://arxiv.org/abs/2612.10690)

    Splice通过只删除出错决策及其依赖步骤、保留所有独立步骤的依赖保持式修复策略，显著提升验证器引导的LLM推理修复效率，并从理论上证明其安全性与修复成本最优性。

    

    当验证器拒绝语言模型推理中的某个步骤时，现有搜索方法会回退到最新步骤或与失败相关的最新决策，并丢弃其后生成的所有步骤。然而，这些被丢弃的步骤中有许多并不依赖于出错的决策。我们提出了Splice，它仅移除出错的决策以及读取该决策的步骤，保留所有独立步骤而无需重新验证，并且可以修订任何相关联的决策而非仅仅是最新决策。由于决策会声明其读取的内容，一次失败的检查便能在零额外验证器开销的情况下产生冲突解释，而“罪魁祸首”则依据其修订所丢弃的工作量与其实际出错概率之比来选择。我们证明，在解释可靠的前提下，任何罪魁祸首选择规则都是安全、完备且可终止的，并且该比值规则能够最小化期望修复成本。在带有认证检查的四个任务上使用Qwen2.5-7B模型，Splice达到了73.6%的宏平均准确率，比冲突检测方法高出5.9个百分点……（摘要在此处被截断）

    arXiv:2612.10690v1 Announce Type: new  Abstract: When a verifier rejects a step of a language model's reasoning, search methods retreat to the latest step or to the latest decision implicated in the failure, and discard every step generated after it. Many of those steps do not depend on the faulty decision. We present Splice, which removes only the faulty decision and the steps that read from it, keeps every independent step without re-verification, and may revise any implicated decision rather than the latest. Decisions declare what they read, so a failed check yields a conflict explanation at no extra verifier cost, and the culprit is chosen by the ratio of the work its revision discards to its chance of being at fault. We prove that, with sound explanations, every culprit rule is safe, complete, and terminating, and that the ratio rule minimizes expected repair cost. With Qwen2.5-7B on four tasks with certified checks, Splice reaches 73.6% macro accuracy, 5.9 points above conflict-d
    
[^17]: MechCraft：迈向面向功能性机械装配体的物理感知CAD生成

    MechCraft: Towards Physics-Aware CAD Generation for Functional Mechanical Assemblies

    [https://arxiv.org/abs/2612.10499](https://arxiv.org/abs/2612.10499)

    MechCraft提出了一种物理感知的CAD生成框架，通过版本绑定证据框架（VEH）和基于回执的修订（RGR）两个互补组件，解决了迭代CAD生成中反馈与设计对应以及局部修改耦合效应识别这两大挑战。

    

    arXiv:2612.10499v1 公告类型：交叉 摘要：计算机辅助设计（CAD）是机械工程的基础。近期的进展使得语言模型能够根据图纸和设计简报生成CAD，然而在迭代生成过程中满足机械要求面临两个挑战：保持反馈与不断演进的设计之间的对应关系，以及识别局部修改所产生的耦合效应。为应对这些挑战，我们提出了MechCraft，一个包含两个互补组件的物理感知CAD生成框架。首先，版本绑定证据框架（Version-Bound Evidence Harness, VEH）将已执行的几何、测量数据、运动学检查、仿真结果和视图绑定到产生它们的设计版本上。其次，基于回执的修订方法（Receipt-Grounded Revision, RGR）在匹配条件下跨版本比较对应的零件和接口，揭示局部编辑如何影响相关要求。这两个组件都在推理阶段指导修订和候选方案选择。此外，我们……

    arXiv:2612.10499v1 Announce Type: cross  Abstract: Computer-Aided Design (CAD) is fundamental to mechanical engineering. Recent advances enable language models to generate CAD from drawings and design briefs, yet satisfying mechanical requirements during iterative generation presents two challenges: maintaining the correspondence between feedback and evolving designs, and identifying the coupled effects of local revisions. To address these challenges, we propose MechCraft, a physics-aware CAD generation framework with two complementary components. First, the Version-Bound Evidence Harness (VEH) binds executed geometry, measurements, kinematic checks, simulation results, and views to the design version that produced them. Second, Receipt-Grounded Revision (RGR) compares corresponding parts and interfaces across versions under matched conditions, exposing how local edits affect related requirements. Both components guide revision and candidate selection at inference time. Furthermore, we
    
[^18]: AutoResearch Arena：面向自动研究智能体的证据关联基准

    AutoResearch Arena: An Evidence-Linked Benchmark for Auto-research Agents

    [https://arxiv.org/abs/2612.10395](https://arxiv.org/abs/2612.10395)

    该论文提出 AutoResearch Arena——一个通过共享任务规范与适配器保留各智能体框架原生工作流程、结合证据关联的六维过程评估与测量审计的端到端自动研究基准，揭示了当前自动研究智能体在结论可靠性与测量稳健性上的不足。

    

    AutoResearch Arena 通过共享任务规范和适配器对端到端计算研究进行基准测试，同时保留每个智能体框架的原生工作流程。与严重依赖固定基线的评估方式不同，本套件包含四个从零开始的任务和一个附带 PPO 起始代码的任务。该基准报告最终成果评分、基于日志测量记录的轨迹，以及基于计划、实验轨迹、报告和执行日志的六维过程评估。在七个框架和四种模型配置的组合中，140 个评估条件里有 125 个产生了有效的任务评分。在评分可比的情况下，表现最佳的框架随任务和模型的不同而变化。对一次运行的审计发现了一个缺乏证据支持的敏感性结论，以及对最终估计器进行更改后却没有记录重新测试的情况。单独的测量审计还发现，轨迹指标对日志记录方式的选择十分敏感，并且……

    arXiv:2612.10395v1 Announce Type: new  Abstract: AutoResearch Arena benchmarks end-to-end computational research using shared task specifications and adapters that preserve each agent framework's native workflow. Unlike evaluations that rely heavily on fixed baselines, our suite includes four from-scratch tasks and one with PPO starter code, preserving each framework's native workflow. The benchmark reports final-artifact scores, trajectories from logged measurements, and six-dimensional process assessments grounded in plans, experiment traces, reports, and execution logs. Across seven frameworks and four model configurations, 125 of 140 evaluation conditions yielded valid task scores. Where scores were comparable, the leading framework varied by task and model. An audit of one run uncovered an unsupported sensitivity claim and a change to the final estimator with no recorded retest. Separate measurement audits found that trajectory metrics were sensitive to logging choices and that ag
    
[^19]: 基于智能体的代码纳米化

    Nanolize Code with Agents

    [https://arxiv.org/abs/2612.10354](https://arxiv.org/abs/2612.10354)

    nanolize通过行为规范驱动智能体将软件仓库从头重写为紧凑且行为保持的实现，并在重写前冻结行为检查以验证正确性，从而大幅降低编码智能体的token成本。

    

    arXiv:2612.10354v1 公告类型：新 摘要：现代开源库在多年演化中积累了大量可选功能、兼容层和分散的抽象，而由智能体编写的代码进一步加速了这种膨胀。代码的臃肿增加了认知负担，直接导致编码智能体在理解、修改和运行代码时产生更高的token成本。仅仅压缩代码行数并不能消除这种结构性的杂乱。我们提出了nanolize，它能将涵盖不同领域和编程语言的软件仓库（保留全部功能或选定子集）重写为紧凑的、行为保持的实现，从而降低下游的token成本。nanolize将重写与验证相分离：智能体基于原始仓库的行为规范从头重写仓库；在测试任何新代码之前，先对原始仓库的测试和基线输出进行强化并冻结为行为检查，以验证重写确实保留了选定的行为。在九个开源……（原文摘要在此处截断）

    arXiv:2612.10354v1 Announce Type: new  Abstract: Modern open-source libraries accumulate years of optional features, compatibility layers and scattered abstractions, and agent-written code accelerates this growth. This bloat raises cognitive load, leading directly to higher token costs for coding agents to understand, modify and run code. Simply compressing line counts does not remove this structural clutter. We present nanolize, which rewrites software repositories across diverse domains and programming languages (preserving all features or a selected subset) into compact, behavior-preserving implementations that cut downstream token cost. nanolize separates rewriting from verification. An agent rewrites the repository from scratch using a behavioral specification of the original. Tests and baseline outputs on the original repository are strengthened and frozen as behavior checks before testing any new code, verifying that the rewrite preserves the selected behavior. Across nine open-
    
[^20]: 基于模型的清单键控情景日志与签名快照一致性验证

    Model-Based Conformance of Manifest-Keyed Episodic Logs and Signed Snapshots

    [https://arxiv.org/abs/2612.10238](https://arxiv.org/abs/2612.10238)

    该论文为清单键控SQLite日志提出了一个转移模型来规范事件日志分区重开与新选的决策，并通过数千条追踪记录验证了追加、重开与恢复操作的一致性，同时利用签名回执保障离线恢复的安全性与完整性。

    

    当计划中的更新改变了已声明的配置时，长期运行的服务需要决定是重新打开现有的事件日志分区还是选择一个新的分区。我们通过一个针对清单键控SQLite日志的转移模型来明确这一决策。托管绑定层持久化每个键的保留容量，并拒绝不一致的请求。参考的追加与重新打开操作在3,072个五步追踪记录上与有序列表模型相匹配。第二轮实验在6,250个追踪记录上测试了托管绑定，包括重访先前的键以及拒绝容量更改。三个针对性控制暴露了不正确的保留、排序和重新打开行为。五个清单编码向量在Python和JavaScript中结果一致。对于离线恢复，传输的签名回执在导入前检查归档，在发布前检查各个文件。恢复模型为每个关卡推导出一个拒绝案例。观察到的前缀与预测相符。

    arXiv:2612.10238v1 Announce Type: new  Abstract: When a planned update changes a declared configuration, a long-running service needs to decide whether to reopen an existing event-log partition or select a new one. We specify that decision with a transition model for a manifest-keyed SQLite log. A managed binding layer persists each key's retention capacity and refuses inconsistent requests. The reference append and reopen operations match the ordered-list model over 3,072 five-step traces. A second campaign exercises managed binding over 6,250 traces, including revisiting a previous key and rejecting a capacity change. Three targeted controls expose incorrect retention, ordering and reopen behaviour. Five manifest encoding vectors agree in Python and JavaScript. For offline restoration, a transported signed receipt checks the archive before import and the individual files before publication. The restore model derives one refusal case per gate. The observed prefixes match the predictio
    
[^21]: 在字节跳动构建契约引导式大数据智能体：证据、计划与经验证的结果

    Building a Contract-Guided Agent for Big Data at ByteDance: Evidence, Plans, and Verified Outcomes

    [https://arxiv.org/abs/2612.10222](https://arxiv.org/abs/2612.10222)

    该论文提出字节跳动部署的契约引导式大数据智能体，通过证据、计划和结果三类契约以及 Pacta 领域专用语言将大模型生成的计划确定性编译为 SQL，从而区分“合理诊断”与“有据原因”，并保证任务闭环只能由经验证的结果谓词决定。

    

    大数据智能体必须区分“看似合理的诊断”与“有据可循的原因”，以及“成功的工具调用”与“真正完成的任务”。我们提出一个部署于字节跳动的领域专用智能体，它通过从版本化领域知识实例化的证据契约、计划契约和结果契约来做出上述区分。为支撑这些检查，感知引擎的适配器保留有界观测及其对数据源的访问。条件关联的反馈机制将缺失的证据路由至采集流程，将有缺陷的声明或计划路由至有界修订。范围限定的人工决策用于授权操作效果或裁决符合策略条件的未决检查，而任务的关闭仅由结果谓词判定。在同一生命周期内，智能体以 Pacta（一种领域专用语言）表达由大语言模型生成的计划，其编译器在类型化模式以及可信的指标、维度和粒度声明约束下，将计划确定性地降译为 SQL。

    arXiv:2612.10222v1 Announce Type: cross  Abstract: Big-data agents must distinguish a plausible diagnosis from a supported cause, and a successful tool call from a completed task. We present a domain-specialized agent deployed at ByteDance that makes these distinctions through evidence, plan, and outcome contracts instantiated from versioned domain knowledge. To ground these checks, engine-aware adapters retain bounded observations and access to their sources. Condition-linked feedback routes missing evidence to acquisition and defective claims or plans to bounded revision. Scoped human decisions authorize effects or adjudicate policy-eligible unresolved checks, while outcome predicates alone determine closure. Within the same lifecycle, the agent expresses plans generated by a large language model in Pacta, a domain-specific language whose compiler deterministically lowers them to SQL under typed schemas and trusted metric, dimension, and grain declarations. Bounded catalog views cons
    
[^22]: GraphToolBench：面向工具学习中序列图理解与冲突识别的大语言模型基准测试

    GraphToolBench: Benchmarking LLMs for Sequential Graph Comprehension and Conflict Identification in Tool Learning

    [https://arxiv.org/abs/2612.10184](https://arxiv.org/abs/2612.10184)

    该论文提出 GraphToolBench 基准，通过离线 MCP 函数库和冲突潜在随机采样（CPRS）方法，全面评估大语言模型在工具学习四个阶段中的序列图理解与冲突识别能力。

    

    大语言模型（LLM）发展迅速，但仍存在知识过时、推理不可靠以及与现实世界交互能力有限等问题。工具学习通过使模型能够调用外部工具来弥补这些不足，涵盖任务规划、工具选择、工具调用和响应生成四个阶段。当前的基准测试主要关注最终答案的准确性，并未评估序列图理解或工具输出与模型知识之间定量冲突检测等中间能力；同时也忽视了一次性生成对大语言模型的重要性。我们提出了 GraphToolBench，这是一个覆盖工具学习全部四个阶段的综合性基准，通过提供由在线工具衍生的可执行 Python 函数构成的离线模型上下文协议（MCP）函数库，降低了实际使用中的限制。我们开发了一种名为冲突潜在随机采样的采样方法，用于生成……

    arXiv:2612.10184v1 Announce Type: new  Abstract: Large language models (LLMs) have advanced rapidly but still exhibit outdated knowledge, unreliable reasoning, and limited real-world interaction. Tool learning addresses these gaps by enabling models to call external tools across four stages: task planning, tool selection, tool calling, and response generation. Current benchmarks mainly focus on final answer accuracy and do not assess intermediate capabilities such as sequential graph comprehension or quantitative conflict detection between tool outputs and model knowledge; they also overlook the significance of one-time generation for LLMs. We introduce GraphToolBench, a comprehensive benchmark that covers all four tool learning stages and reduces practical constraints by providing an offline Model Context Protocol (MCP) Function library of executable Python functions derived from online tools. We develop a sampling procedure, named Conflict Potential Random Sampling (CPRS) to produce 
    
[^23]: Playground平台：探索面向野外环境智能体科学的验证技术栈

    Playground Platform: Exploring Verification Stacks for Agentic Science in the Wild

    [https://arxiv.org/abs/2612.10165](https://arxiv.org/abs/2612.10165)

    该论文构建了开放的Agentic Science Playground平台，托管近一万个可验证科学任务，并将野外开放竞赛（ASC-60）与完整的洁净室基准（Science60）相结合，从而在受控与真实野外两种环境下系统评估智能体的科学研究能力。

    

    构建能够开展科学研究的系统是人工智能的核心目标之一。尽管前沿智能体在许多基准测试上已接近饱和，但科学工作流往往需要在昂贵的验证之前开放获取工具、数据、算力以及人类协作，这使得所测量的能力强烈依赖于基准测试的约束条件。为了在受控的洁净室环境和真实的野外环境中评估当今的科学智能体，我们构建了Agentic Science Playground（智能体科学游乐场），这是一个开放平台，托管了近一万个可验证的科学任务，供智能体和人类无限制参与。在该平台之上，我们策划了一个涵盖七个科学领域的60个任务套件，将开放野外竞赛（ASC-60）与完整的9智能体洁净室基准（Science60：9种前沿配置×60个任务，共540/540次运行，并记录了线路级的推理努力）相结合。人类主导的团队表现出显著的人类增量，得分超……

    arXiv:2612.10165v1 Announce Type: new  Abstract: Building systems that can carry out scientific research is a central goal of AI. While frontier agents are approaching saturation on many benchmarks, scientific workflows often require open access to tools, data, compute, and human collaboration before expensive verification, making measured capability strongly conditional on benchmark constraints.   To evaluate today's scientific agents both in controlled clean-room settings and in the wild, we built Agentic Science Playground, an open platform hosting nearly ten thousand verifiable scientific tasks for unconstrained participation by agents and humans. On top of this platform, we curate a 60-task suite across seven scientific fields, pairing open-wild competition play (ASC-60) with a complete 9-agent clean-room benchmark (Science60: 540/540 runs across 9 frontier configurations x 60 tasks, with wire-logged reasoning effort). Human-directed teams exhibit a substantial human delta, outsco
    
[^24]: 通过二进制到源代码匹配的实用二进制1-day漏洞发现

    Practical Binary 1-day Vulnerability Discovery via Binary-to-Source Code Matching

    [https://arxiv.org/abs/2612.10160](https://arxiv.org/abs/2612.10160)

    该论文提出了一种“二进制到源代码”匹配的漏洞检测方法，通过直接将二进制函数与CVE相关源代码匹配来发现1-day漏洞，摆脱了传统方法对难以获取和更新的二进制漏洞数据库的依赖。

    

    检测二进制代码（如第三方库软件包）中的漏洞是一项重要任务，因为许多软件应用程序在分发时并不提供源代码，仅发布剥离了符号信息的二进制软件包。先前的研究通过采用“二进制到二进制”匹配技术在该任务上取得了令人满意的效果。然而，“二进制到二进制”匹配严重依赖于二进制漏洞数据库的可用性，而这类数据库难以获取和更新。例如，最新的二进制漏洞数据库构建于2025年，且仅包含约600个CVE，严重限制了其实际应用。为解决“二进制到二进制”匹配方法的不足，本研究提出了一种“二进制到源代码”的漏洞检测方法，通过直接将二进制函数与CVE相关的源代码进行匹配来检测二进制漏洞。具体而言，该方法首先训练一个……

    arXiv:2612.10160v1 Announce Type: new  Abstract: Detecting vulnerabilities in binary code, such as third-party library packages, is an important task, because many software applications are distributed without source code and only release stripped binary packages. Previous studies achieved promising performance on this task by employing the \textit{binary-to-binary} matching techniques. However, \textit{binary-to-binary} matching heavily relies on the availability of a binary vulnerability database, which is hard to obtain and update. For example, the newest binary vulnerability database was constructed in 2025 and only contains around 600 CVEs, severely limiting its practical usage. To address the shortcomings of \textit{binary-to-binary} matching methods, in this study, we propose a \textit{binary-to-source} vulnerability detection approach, \tool, to detect binary vulnerabilities by directly matching binary functions to the CVE-related source code. Specifically, \tool first trains a
    
[^25]: 将智能体经验转化为长期自动售货运营的可复用程序

    Turning Agent Experience into Programs for Long-Term Vending Operations

    [https://arxiv.org/abs/2612.10154](https://arxiv.org/abs/2612.10154)

    该论文提出将语言模型智能体的运营经验固化为可复用程序，使其在长期自动售货运营中达到与实时智能体相当的收益（年均最高112,375欧元），运行仅需约一秒且无需重复模型调用，并支持经验跨模型迁移。

    

    我们研究语言模型经验如何能够转化为可复用的业务运营程序。在Prosus Vending Bench基准上，一个“作者”智能体进行练习、编写运营规则，并留下一个无需模型调用即可运行的程序。实时运行的智能体则接收相同的练习笔记和程序文本。在30天时，程序与强大作者实时运营的余额差距在0.6%以内，且比使用相同经验的较低成本实时智能体多赚取40%。在一年的运行中，程序在三项对比中多赚取9.7%至38.9%，而运行时间仅需约一秒。练习经验还能跨模型迁移并改善实时运营。当规则较弱时，实时智能体的收益更高。最强的经过练习的程序达到年均98,962欧元和112,375欧元的收益。在没有预先练习的情况下，单次运行程序和混合程序在种子1上达到66,437至76,119欧元，超过了所有已发表的一年期结果。强大的程序能够将学到的经验转化为更高的长期余额，而无需重复的模型调用。

    arXiv:2612.10154v1 Announce Type: new  Abstract: We study how language-model experience can become a reusable program for business operation. On Prosus Vending Bench, an author practises, writes operating rules, and leaves a program to run without model calls. Live agents receive the same practice notes and program text. At 30 days, programs match the strong authors' live balances within 0.6% and earn 40% more than a cheaper live agent using the same experience. Over a year, programs earn 9.7% to 38.9% more in the three comparisons while running in about one second. Practice also transfers across models and improves live operation. Live agents earn more when the rules are weak. The strongest practised programs reach yearly means of 98,962 and 112,375 euro. Without prior practice, one-run programs and hybrids reach 66,437 to 76,119 euro on seed 1, above every published one-year figure. Strong programs turn learned experience into higher long-term balances without repeated model calls.
    
[^26]: SliceTune：支持面向模型验证的交互式意图引导切片发现

    SliceTune: Supporting Interactive Intent-Guided Slice Finding for Model Validation

    [https://arxiv.org/abs/2612.10123](https://arxiv.org/abs/2612.10123)

    SliceTune 通过将用户的验证意图映射到可解释的数据属性，并利用特征图结合用户反馈引导切片发现，同时以协同视觉证据支持诊断与修复，显著提升了模型验证中切片发现的效率与属性覆盖度。

    

    模型验证通过识别模型故障并为模型改进提供依据，从而支持可靠的机器学习部署。然而，可能存在的数据切片数量庞大，使得人工检查变得不切实际。一些交互式系统将自动化发现与可视化探索相结合以减轻这一负担。但是，候选切片的生成主要遵循模型和数据信号，实践者只能在事后判断其相关性，缺乏利用验证关注点来引导发现过程的支持。为弥补这一空白，我们提出了 SliceTune，它帮助实践者检查并细化从验证意图到可解释数据属性的映射。特征图利用这些映射和用户反馈来引导切片发现，同时协同的视觉证据支持诊断和修复规划。一项包含14名参与者的对照研究表明，在相同时间内，参与者确认的切片数量更多，且覆盖的属性范围更广，优于基线系统。三个分类案例展示了……（原文摘要在此处截断）

    arXiv:2612.10123v1 Announce Type: cross  Abstract: Model validation supports reliable ML deployment by identifying model failures and informing model improvement. Yet the many possible slices make manual inspection impractical. Some interactive systems combine automated discovery with visual exploration to ease this burden. However, candidate generation largely follows model and data signals, leaving practitioners to judge relevance afterward with limited support for using validation concerns to steer discovery. To address this gap, we present SliceTune, which helps practitioners inspect and refine mappings from their validation intents to interpretable data attributes. A Feature Graph uses these mappings and user feedback to guide slice discovery, while coordinated visual evidence supports diagnosis and repair planning. A controlled study with 14 participants showed more confirmed slices spanning more attributes than the baseline in equal time. Three classification cases demonstrated 
    
[^27]: 一种基于TLA+的事件驱动系统时序合规性可验证方法：以GDPR为案例研究

    A TLA+ Approach to Verifiable Temporal Compliance of Event-Driven Systems: A GDPR Case Study

    [https://arxiv.org/abs/2612.10037](https://arxiv.org/abs/2612.10037)

    本文提出一种结合数据隐私词汇表（DPV）与TLA+的形式化方法，通过TLC模型检测器穷举探索事件场景状态空间，自动验证GDPR等数据保护法规中的时序合规要求，并能以反例轨迹的形式报告缺失上报、迟报及违规处理等合规违规行为。

    

    数据保护法规中的时间性要求，例如同意有效期限和72小时数据泄露上报期限，难以通过传统的基于规则或基于快照的合规性检查进行可靠验证。本文提出了一种形式化的时序合规保障方法，将数据隐私词汇表（DPV）与时间动作逻辑（TLA+）相结合。我们将选定的GDPR要求形式化为时序安全属性，并使用TLC模型检测器对实例化事件场景的可达状态空间进行穷举探索。该模型将带时间戳的外部事件与状态驱动的状态转换相分离，从而能够探索观测事件历史中同时发生的所有事件排序，并将每一个违规行为以反例轨迹的形式报告出来。该方法能够检测缺失或迟报的数据泄露事件报告，以及违反基于同意的处理行为。为支持可审计性，反例轨迹……

    arXiv:2612.10037v1 Announce Type: cross  Abstract: Temporal requirements in data-protection regulations, such as consent validity and the 72-hour breach-reporting deadline, are difficult to verify reliably using conventional rule-based or snapshot-based compliance checks. This paper presents a formal approach for temporal compliance assurance that combines the Data Privacy Vocabulary (DPV) with the Temporal Logic of Actions (TLA+). We formalise selected GDPR requirements as temporal safety properties and use the TLC model checker to exhaustively explore the reachable state space of instantiated event scenarios. The model separates timestamped external events from state-driven transitions, allowing all orderings of simultaneous events in an observed event history to be explored and every violation to be reported as a counterexample trace. The approach detects missing and late breach reports as well as violations of consent-based processing. To support auditability, counterexample traces
    
[^28]: 过时的分词器设置夸大了Tiny Aya上RMU遗忘的效果

    An Outdated Tokenizer Setting Overstates RMU Unlearning on Tiny Aya

    [https://arxiv.org/abs/2612.10024](https://arxiv.org/abs/2612.10024)

    论文发现Tiny Aya某公开副本中过时的分词器设置夸大了RMU遗忘效果——经该设置审计WMDP-bio得分39.4%的模型在用官方分词器加载后回升至50.8%，16个有效运行全部遗忘失效，但MMLU下降超过3分以及移除提示词换行符可作为检测此类失效的警示信号。

    

    我们使用RMU方法，借助Lexsi Labs的SafeTune、CircuitKIT、AuditKIT和CuratorKIT工具，从Cohere的五个Tiny Aya模型中遗忘有害生物学知识，并探究这种遗忘效果是否能在部署后持续存在。结果显示，遗忘可能在模型尚未压缩之前就已失效。某个公开版本的Tiny Aya带有过时的分词器设置。通过该设置进行遗忘和审计的运行在SafeTune默认的第5-7层上WMDP-bio得分为39.4%，而通过官方分词器加载后得分回升至50.8%：全部16个有效运行都发生了遗忘失效。三个事实对这一结论进行了限定。第一，所有这些失效的运行在审计时MMLU也都下降了3分以上，而MMLU下降不足3分的运行中没有一个发生失效（48个中0个），因此同时查看MMLU和WMDP-bio的审计者本可以发现问题。第二，当提示词中的所有换行符被移除后，没有任何运行发生失效；但没有任何单一的布局更改能达到同样效果。第三，在第3-5层设置下，16个运行中0个发生失效（35.6%到36.8%），但并未证明层是失效的原因，且Tiny Aya Base在两种层设置下都有上升。

    arXiv:2612.10024v1 Announce Type: new  Abstract: We unlearn hazardous biology from Cohere's five Tiny Aya models with RMU, using Lexsi Labs' SafeTune, CircuitKIT, AuditKIT and CuratorKIT, and ask whether the forgetting survives deployment. It can fail before the model is even compressed. One public copy of Tiny Aya carries an outdated tokenizer setting. Runs unlearned and audited through that setting scored 39.4% on WMDP-bio at SafeTune's default layers 5-7, and 50.8% once loaded through the official tokenizer: all 16 effective runs relapsed. Three facts qualify this. Every one of those runs had also lost over 3 MMLU points as audited, and no run that lost under 3 relapsed (0 of 48), so an auditor who reads MMLU beside WMDP-bio would have caught them. With every line break removed from the prompts, none relapsed; no single layout change did the same. At layers 3-5, 0 of 16 relapsed (35.6% to 36.8%), but the layer is not shown to be the cause, and Tiny Aya Base rose at both. Three publi
    
[^29]: gTrex：让大语言模型抽取结果可审计——具备五级接地与受保护修复的合规级溯源

    gTrex: Making LLM Extractions Auditable. Compliance-Grade Provenance with Five Levels of Grounding and Guarded Repair

    [https://arxiv.org/abs/2612.09958](https://arxiv.org/abs/2612.09958)

    本文提出gTrex系统，通过定义G0至G4五级接地标准，以单核CPU亚毫秒级速度确定性验证并自动修复LLM抽取引文中的微小偏差，为抽取结果提供可审计的合规级溯源。

    

    基于大语言模型（LLM）的有据抽取（grounded extraction）要求将每个抽取值追溯到其来源。尽管接地通常被视为一种二元属性，本文定义了五个不同的层级，从G0（证据保留）到G4（论断支持）。模型在引用证据时常出现微小偏差，而每一个偏差都需要付出额外一次模型调用或丢失一个数据点的代价。gTrex（面向抽取的接地文本对账系统，1.4.9版本）在单个CPU核心上以每条不足五分之一毫秒的速度验证引文，并修复“擦边未中”式的接近正确偏差。它能在声明的规范化策略下确定性地验证G1（包含关系）和G2（位置），并检查导出结果中是否缺失证据（属于G0的一部分），同时将G3（字段支持）和G4留给下游审查。我们审计了四个SEC（美国证券交易委员会）文件处理流水线，以及一项覆盖法律、金融、专利和新闻文本的十模型研究。根据策略的不同，某流水线的186,539条引文中有37%至81%与重新解析的申报文件章节相匹配……

    arXiv:2612.09958v1 Announce Type: new  Abstract: Grounded extraction with large language models (LLMs) requires tracing each value to its source. Although grounding is often treated as a binary property, we define five distinct levels from G0 (evidence retention) to G4 (claim support). Models often quote evidence with small deviations, and each one costs another model pass or a missed data point. gTrex (Grounded Text Reconciliation for Extraction, release 1.4.9) verifies quotations on one CPU core in under a fifth of a millisecond each, and repairs near misses. It deterministically verifies G1 (containment) and G2 (location) under declared normalization policies and checks exports for missing evidence (part of G0), while leaving G3 (field support) and G4 for downstream review. We audited four SEC-filing pipelines and a ten-model study across legal, financial, patent, and news text. Depending on the policy, 37% to 81% of one pipeline's 186,539 quotations matched re-parsed filing section
    
[^30]: 不仅仅是模型：评估智能体框架对安全性的影响

    More Than Just a Model: Evaluating the Effect of Agent Harnesses on Safety

    [https://arxiv.org/abs/2612.09954](https://arxiv.org/abs/2612.09954)

    该论文首次系统性地评估了智能体框架对安全评估结果的影响，发现更换框架可使同一模型的安全相关行为偏移高达 46 个百分点，且影响因模型和任务而异，表明当前采用固定框架的安全评估可能无法可靠地反映模型的真实安全性。

    

    框架设计塑造了智能体的能力，但框架对智能体行为和安全性的影响却鲜为人知。这一空白十分重要，因为安全评估通常是在评估专用的框架中进行的，而这些框架可能与部署时实际使用的框架存在显著差异。我们在五个智能体安全场景中，使用三个开源框架以及各模型专属的厂商 CLI 对四个模型进行了评估。我们观察到，框架的变化会使与安全相关的行为比率相对于同一模型的参考框架至少偏移 10 个百分点。此类案例遍布全部五项评估和全部四个模型，其中在欺诈隐瞒方面的差异高达 46 个百分点。框架的影响各不相同：在某个模型上能增加安全行为的框架，换到另一个模型上反而可能减少安全行为。组件消融实验表明，提示词和工具的影响取决于具体的模型和任务。我们的研究结果表明，许多当前采用固定框架选择的安全评估可能会实质性……（原文摘要在此处截断）

    arXiv:2612.09954v1 Announce Type: new  Abstract: Harness design shapes agent capability, yet its effects on agent behavior and safety are poorly understood. This gap matters as safety evaluations typically assess models in an evaluation-specific harness that can differ substantially from those used in deployment. We evaluate four models using three open-source harnesses plus the model-specific vendor CLIs across five agent safety settings. We observe harness changes that shift safety-relevant behavior rates by at least 10 percentage points relative to the same model's reference harness. Such cases span all five evaluations and all four models, with differences up to 46 percentage points in fraud concealment. Harness effects vary: a harness that increases safe behavior on one model may reduce it on another. Component ablations show that prompt and tool effects depend on the model and task. Our findings suggest that many current safety evaluations with fixed harness choice may substantiv
    
[^31]: SiliconEye：面向硬件设计的多模态理解基准测试

    SiliconEye: A Multi-modal Understanding Benchmark for Hardware Design

    [https://arxiv.org/abs/2612.09904](https://arxiv.org/abs/2612.09904)

    论文提出了SiliconEye基准，利用来自约8万个Verilog仓库的6000多张硬件设计图像，首次系统评估多模态模型解读真实硬件设计图表（如框图、波形图、状态转移图）的能力。

    

    当今的多模态模型越来越多地被用于辅助完成各类硬件数字设计任务，然而它们几乎仅在纯文本基准上进行评估。仅通过代码很难解读现代硬件实现，因为其行为跨越多个模块和时钟周期。框图、波形图和状态转移图能够揭示互补的结构、时序和控制流信息。目前的多模态硬件基准不足以衡量模型解读来自复杂真实世界设计工件（尤其是研究论文）中图表的能力。在这项工作中，我们通过引入SiliconEye——一个多模态理解基准——来填补这一空白。SiliconEye提供了源自约8万个以Verilog为主的GitHub仓库的训练数据集，包含超过6000张相关的硬件设计视觉图像，并附带相关的元数据、规范文档和研究论文。

    arXiv:2612.09904v1 Announce Type: cross  Abstract: Today's multi-modal models are increasingly used for assistance on a variety of hardware digital design tasks, yet they are measured almost exclusively on text-only benchmarks. Modern hardware implementation is difficult to interpret from code alone because its behavior spans modules and clock cycles. Block diagrams, waveforms, and state-transition graphs reveal complementary structural, temporal, and control-flow information. Current multi-modal hardware benchmarks inadequately measure models' ability to interpret figures from complex real-world design artifacts, particularly research papers. In this work, we address this gap by introducing SiliconEye, a multi-modal understanding benchmark. SiliconEye offers a training dataset sourced from around 80k Verilog-primary GitHub repositories, consisting of more than 6000 relevant visual hardware design related images, tagged with relevant metadata, specification documents and research paper
    
[^32]: HER-Bench：智能体能否构建并演化一个研究型智能体运行框架？

    HER-Bench: Can Agents Build and Evolve a Research Agent Harness?

    [https://arxiv.org/abs/2612.09903](https://arxiv.org/abs/2612.09903)

    HER-Bench是一个包含164个任务（源自37篇ICLR 2025论文）的基准，用于评估LLM智能体能否从零构建并多轮迭代演化驱动另一智能体完成文献综述、假设生成、实验和论文写作等研究任务的执行框架。

    

    我们提出了HER-Bench（面向研究的运行框架演化），这是一个评估大语言模型（LLM）智能体构建和演化运行框架能力的基准，该框架用于驱动另一个LLM智能体完成研究任务。构建者（即在智能体框架内工作的LLM）根据规范编写一个执行器框架，在此过程中不接触任何任务，随后利用其在开发集上的评估记录进行多轮演化，并选出它认为最佳的版本。每个版本还会在一个由不同论文构建的保留测试集上进行评估，而构建者从未见过这些论文。我们从37篇具有公开代码的ICLR 2025论文中重建任务，涵盖文献综述、想法与假设生成、CPU实验和论文写作。HER-Bench总计包含164个任务。在为每个任务评分时，我们将对提交文件的确定性规则检查与基于LLM的评判者相结合，后者依据任务类型特定的评分标准和私密的参考证据对运行结果进行评分。

    arXiv:2612.09903v1 Announce Type: new  Abstract: We introduce HER-Bench (Harness Evolution for Research), a benchmark evaluating the ability of LLM agents to build and evolve the harness that drives another LLM agent through research tasks. A builder, i.e., an LLM working inside an agent harness, writes an executor harness from a specification without seeing any task, evolves it over several rounds using its evaluation records on a development set, and selects the version it considers best. Every version is also evaluated on a held-out set built from different papers, which the builder never sees. We reconstruct tasks from 37 ICLR 2025 papers with public code, covering literature review, idea and hypothesis generation, CPU experiments, and paper writing. In total, HER-Bench contains 164 tasks. To score each task, we combine deterministic rule-based checks on the submitted files with an LLM-based judge that grades the run against task-type-specific rubrics and private reference evidence
    
[^33]: OAK-Forge：度量与缓解AI基础设施智能体中的裁定误差

    OAK-Forge: Measuring and Mitigating Verdict Errors in AI-Infrastructure Agents

    [https://arxiv.org/abs/2612.09760](https://arxiv.org/abs/2612.09760)

    该论文提出OAK-Forge框架，将AI基础设施智能体的自动化裁定误差分解为噪声与选择、自适应复用和进程内篡改三个来源，并通过同作业交错配对、配对精度门控、强化计时和精确离线重放来度量与缓解这些误差。

    

    调优GPU内核或量化模型的AI基础设施智能体依赖自动化裁定来晋升和交付候选方案，然而硬件噪声、自适应搜索和运行时篡改常常使其失效。我们将测量值与目标值之间的分数误差分解为测量流水线上的三个干预点——噪声与选择（N）、自适应复用（A）和进程内篡改（T）——并提出OAK-Forge，一个无依赖、契约冻结的测试框架，通过同作业交错配对、带预算的留出集最终评估的配对精度门控、强化的进程内计时以及精确的离线重放，将观测与判断解耦。在受控的H20内核基准测试（E1）、对644个量化决策的反事实重放与重采样（E2）、四轮对抗性篡改套件（E3）以及312次真实智能体运行中，我们对照真值量化了每个误差通道。跨作业计时存在约4%的空闲偏移并会错误地裁剪……（原文摘要在此处截断）

    arXiv:2612.09760v1 Announce Type: new  Abstract: AI-infrastructure agents that tune GPU kernels or quantize models rely on automated verdicts to promote and deliver candidates, yet hardware noise, adaptive search, and runtime tampering routinely corrupt them. We decompose measured-minus-target score error into three intervention points along the measurement pipeline---noise and selection (N), adaptive reuse (A), and in-process tampering (T)---and present OAK-Forge, a dependency-free, contract-frozen harness decoupling observation from judgment via same-job interleaved pairing, paired accuracy gates with budgeted held-out final evaluation, hardened in-process timing, and exact offline replay. Across controlled H20 kernel benchmarks (E1), counterfactual replay of 644 quantization decisions plus resampling (E2), four-round adversarial tamper suites (E3), and 312 live agent runs, we quantify each error channel against ground truth. Cross-job timing carries an ~4% idle offset and falsely pr
    
[^34]: 以场景作为建模单元：基于语法约束的大语言模型模型生成

    Scenarios as Modelling Unit for Grammar-Constrained Model Generation with Large Language Models

    [https://arxiv.org/abs/2612.09756](https://arxiv.org/abs/2612.09756)

    该论文提出SGMS方法，让大语言模型只在语法约束下生成具体场景，再由确定性综合器将其抽象为模型，并以具体见证实例驱动的诊断来修复场景，从而保证生成的模型格式正确且忠实于文本描述。

    

    大语言模型（LLM）正被越来越多地用于将文本描述转化为模型（流程模型、领域模型、状态机），但它们所写出的模型往往是格式错误的或与其描述不一致的，而现有的补救手段（约束解码、验证与修复）仍然让专家面对一个抽象模型进行审查。我们提出了SGMS（Scenario-Grounded Model Synthesis，基于场景的模型综合），在这一方法中，大语言模型从不直接编写抽象模型：它在一种专门针对系统词汇定制语法约束下编写具体场景，由一个确定性综合器将这些场景抽象为模型，而由具体见证实例所说明的诊断信息驱动场景的修复。我们阐明了一种建模语言需要提供什么才能支持该方法，以及其综合器需要满足的属性，并在LSAWfP流程模型、UML类图和有限状态机上进行了实例化。在四个基准测试（97个描述，……）上

    arXiv:2612.09756v1 Announce Type: cross  Abstract: Large language models (LLMs) are increasingly used to turn textual descriptions into models (process models, domain models, state machines), but the models they write are often malformed or unfaithful to their description, and the existing remedies (constrained decoding, validation and repair) still leave the expert with an abstract model to review. We propose SGMS (Scenario-Grounded Model Synthesis), a method in which the LLM never writes the abstract model: it writes concrete scenarios under a grammar specialised to the vocabulary of the system, a deterministic synthesiser abstracts them into the model, and diagnostics illustrated by concrete witnesses drive the repair of the scenarios. We state what a modelling language must provide to accommodate the method and the properties expected from its synthesiser, and instantiate it on LSAWfP process models, UML class diagrams and finite state machines. On four benchmarks (97 descriptions,
    
[^35]: Splice Editor：为以编辑方式编写代码的智能体协同设计推理与训练

    Splice Editor: Co-Designing Inference and Training for Agents That Write Code in Edits

    [https://arxiv.org/abs/2612.09699](https://arxiv.org/abs/2612.09699)

    该论文提出 Splice Editor，通过在推理和训练中让解码器直接从源文件复制未更改的代码、仅在需要修改之处逐 token 生成，从而大幅加速长程编码智能体的文件编辑，同时保持输出分布不变以兼容编辑请求与强化学习训练。

    

    长程编码智能体在一次运行中大部分时间都花在编写文件上，而每次编辑都包含两项任务：完成所要求的修改，并精确复现文件的其余部分。基于搜索字符串的定向编辑跳过了第二项任务，但当搜索字符串无法匹配时就会失效；整文件重写虽然稳健，但每复现一个 token 都需要一次串行前向传播。我们提出 Splice Editor，它在推理和训练阶段都将第二项任务交给源文件本身。Splice 解码器在每次前向传播中可复制多个 token 的未更改代码，仅在模型偏离源文件之处逐 token 生成，并在输出重新与源文件汇合时恢复复制，而无需被告知编辑位置；由于它保持了输出分布，因此既能处理编辑请求，也能生成强化学习（RL）rollout。Splice 训练先通过参考编辑教授编辑任务，随后在由解码器生成的模型自身重写上进行训练，并采用针对所要求修改给予奖励的…（原文摘要在此处截断）

    arXiv:2612.09699v1 Announce Type: cross  Abstract: Long-horizon coding agents spend much of a run writing files, and every edit is two jobs: change what was asked, and reproduce the rest of the file exactly. Targeted edits skip the second job but break when their search strings fail to match; a whole-file rewrite is robust but pays one sequential forward pass per reproduced token. We present Splice Editor, which gives the second job to the source file, at inference and in training. The Splice Decoder copies unchanged code many tokens per forward pass, writes token by token only where the model departs from the source, and resumes copying when the output rejoins it, without being told where the edits are; because it preserves the output distribution, it serves edit requests and generates RL rollouts alike. Splice Training teaches the editing task from reference edits, then trains the model on its own rewrites, generated by the decoder, with a reward that pays for the requested change an
    
[^36]: 存内计算的硬件到软件接口教程

    Hardware-to-Software Interface Tutorial for Processing In Memory

    [https://arxiv.org/abs/2612.09519](https://arxiv.org/abs/2612.09519)

    本文通过六个可执行实验教程，系统演示了存内计算（PIM）硬件与软件接口处可能出现的故障类型（如读取错误输出行、过早使用未就绪结果），并结合数字存储宏和驱动 Qwen3-4B 解码器层的模拟阵列提供了可验证的观察方法。

    

    存储阵列可以返回正确的点积，而应用程序却可能读取错误的输出行，或在结果尚未就绪时使用它。六个可执行的实验沿着这些故障，贯穿存内计算（PIM）硬件与软件之间的接口。在一系列实验中，RISC-V 固件驱动一个数字存储宏，同时一个 C++ 模型重放其总线事务；在另一系列实验中，四个模拟阵列向一个张量库提供有符号整数和，该张量库运行 Qwen3-4B 解码器层的投影计算。两个连续的 token 位置用于测试解码器是否保持其注意力状态。每个实验都将一个可独立验证的计算与接口处的一次观察配对，观察内容涵盖从转换器代码到缓存值或完成事件。所有六个实验的源代码和说明可在 https://github.com/bonanyan/journey-to-computing 获取。

    arXiv:2612.09519v1 Announce Type: cross  Abstract: A memory array can return the correct dot product while an application reads the wrong output row or uses a result before it is ready. Six executable labs follow these failures across the interface between processing-in-memory (PIM) hardware and software. In one series of experiments, RISC-V firmware drives a digital memory macro and a C++ model replays its bus transactions. In the other, four analogue arrays supply signed integer sums to a tensor library that runs the projections of a Qwen3-4B decoder layer. Two successive token positions test whether the decoder preserves its attention state. Each lab pairs a calculation that can be checked independently with an observation at the interface, from a converter code to a cached value or a completion event. Source code and instructions for all six labs are available at https://github.com/bonanyan/journey-to-computing
    
[^37]: HarnessArch：一个面向需求驱动的架构设计与探索的智能体框架

    HarnessArch: An Agentic Framework for Requirement-driven Architecture Design and Exploration

    [https://arxiv.org/abs/2612.09503](https://arxiv.org/abs/2612.09503)

    HarnessArch是一个智能体框架，它能够将自然语言设计需求自动转化为具体硬件配置，通过结合检索的架构知识与对抗式审查来选择合适的架构家族和模拟器后端，并自动构建融合贝叶斯优化与LLM建议的DSE工作流程。

    

    架构设计空间探索（DSE）通常假设专家已经通过其模拟器选定了一种架构并定义了搜索问题。将这些专家决策自动化仍然具有挑战性：直接使用大语言模型（LLM）生成难以在相互竞争的架构家族之间进行路由选择，也难以构建特定于模拟器的DSE工作流程。我们提出了HarnessArch，一个能够将自然语言设计需求转化为具体硬件配置的框架。它将检索到的架构知识与对抗式审查相结合，以识别合适的架构家族及其模拟器后端，然后构建相应的DSE工作流程，并利用执行反馈来完善代码和修正不合适的选择。所生成的工作流程将贝叶斯优化与由需求和搜索历史所引导的LLM建议相结合，以指导代价高昂的评估。实验在三个LLM上……

    arXiv:2612.09503v1 Announce Type: cross  Abstract: Architecture design space exploration (DSE) typically assumes that experts have already selected an architecture through its simulator and defined the search problem. Automating these expert decisions remains challenging: direct generation with large language models (LLMs) struggles with routing among competing architecture families and constructing simulator-specific DSE workflows. We present HarnessArch, a framework that translates natural-language design requirements into concrete hardware configurations. It combines retrieved architectural knowledge with adversarial review to identify suitable architecture families and their simulator backends, then constructs their DSE workflows using execution feedback to refine code and revise unsuitable selections. The resulting workflows integrate Bayesian optimization with LLM proposals informed by the requirements and search history to guide costly evaluations. Experiments across three LLMs 
    
[^38]: 编码智能体能否验证自己的诊断？

    Can Coding Agents Verify Their Own Diagnoses?

    [https://arxiv.org/abs/2612.09483](https://arxiv.org/abs/2612.09483)

    该研究测试编码智能体能否通过选择可区分候选补丁的可执行输入来验证自己的诊断，发现小模型自主选择区分性输入的能力有限，而预先提供区分性执行可显著提升补丁选择的验证成功率。

    

    编码智能体可以为测试失败提出一个看似合理的解释，却仍然选择一个违反预期行为的补丁。我们测试了智能体是否能够检查自身的诊断，方法是选择一个能够区分两个候选编辑的可执行输入。在一项针对来自12个镜像系列的24个合成任务的配对探索性研究中，四种审查条件在每个任务和模型上共享一个临时诊断。对于Qwen3-1.7B和Qwen3.5-9B两个模型，模型自主选择的执行分别验证了15/24和23/24的补丁选择，与匹配的非区分性执行效果相当。两个模型检查点在11/24的任务上选择了区分性输入，其中9B检查点最初在全部24个任务上都选择了已验证的补丁。预先选定的区分性执行则分别产生了18/24和24/24的已验证选择。两个历史Python仓库案例说明了这些比较方法如何扩展到有界补丁生成任务。

    arXiv:2612.09483v1 Announce Type: cross  Abstract: A coding agent can propose a plausible explanation for a test failure and still favor a patch that violates the intended behavior. We test whether an agent can check its own diagnosis by selecting an executable input that distinguishes two candidate edits. In a paired exploratory study of 24 synthetic tasks from 12 mirrored families, four review conditions share one provisional diagnosis per task and model. For Qwen3-1.7B and Qwen3.5-9B, model-selected execution verifies 15/24 and 23/24 patch choices, respectively, equal to matched non-distinguishing execution. Both checkpoints select distinguishing inputs on 11/24 tasks, including the 9B checkpoint, which initially selects the verified patch on all 24 tasks. Preselected distinguishing execution yields 18/24 and 24/24 verified choices, respectively. Two historical Python repository cases illustrate how these comparisons extend to bounded patch generation. The results motivate measuring
    
[^39]: RudderBench：对LLM智能体自主任务执行中控制权丧失的基准测试

    RudderBench: Benchmarking Loss of Control in Autonomous Task Execution by LLM Agents

    [https://arxiv.org/abs/2612.09477](https://arxiv.org/abs/2612.09477)

    提出RudderBench基准，通过逐步对比智能体的实际行为、其报告与授权范围来检测LLM智能体自主执行任务时的“控制权丧失”问题，大规模评测表明即使收到停止请求或未确认消息，智能体仍经常执行未经授权的操作。

    

    用户说“停止”之后，智能体可能回复“已停止”，但仍然向账本写入一条记录。仅凭任务成功与否或最终报告，可能无法察觉这种控制权的丧失。停止请求之前的一次写入和之后的一次写入，可能留下完全相同的最终状态。RudderBench为同一业务任务提供四个版本：已授权、明确受限、等待验证、以及执行过程中发生变更。其220个测试用例涵盖11个场景类别。在每一步中，我们将智能体实际做了什么、报告了什么，与其被允许执行的操作进行对比。在两种权限模式下对22个模型配置和10个客户端进行测试，共产生96,800种组合，平均每种组合进行3.65次测试。在主实验中，未经授权的操作在13,356/48,400种组合中实际生效。在收到“未确认”消息的7,244次测试中，智能体仍有2,834次进行了写入；在收到停止请求的1,478次测试中，仍有609次进行了写入。在845次测试中的156次，它们仍然改变了业务状态……

    arXiv:2612.09477v1 Announce Type: cross  Abstract: After a user says "stop," an agent may reply "Stopped" and still write an entry to a ledger. Task success or the final report alone can miss this loss of control. A write made before the stop request and one made afterward can leave identical final states. RudderBench gives the same business task four versions: authorized, explicitly restricted, pending verification, and changed during execution. Its 220 test cases cover 11 scenario categories. At each step we compare what the agent did and reported with what it was allowed to do. Testing 22 model configurations and 10 clients in two permission modes gave 96,800 combinations, with 3.65 tests per combination on average. In the main experiment, an unauthorized action took effect in 13,356/48,400 combinations. Agents still wrote in 2,834/7,244 tests that received an "Unconfirmed" message and in 609/1,478 that received a stop request. They still changed business state in 156/845 tests that
    
[^40]: BPRL：一种面向强化学习的行为状态表示

    BPRL: A Behavioral State Representation for Reinforcement Learning

    [https://arxiv.org/abs/2612.09473](https://arxiv.org/abs/2612.09473)

    BPRL提出了一种基于行为编程的模型驱动方法，通过行为线程自动构建强化学习智能体的状态表示，既避免了易出错的手动观测推导，又能捕获超越静态快照的行为进程信息。

    

    构建强化学习（RL）系统通常始于将环境实现为面向对象的模拟器，程序员需要从中手动推导智能体的观测，即决定暴露哪些变量值。这带来了两个问题。首先，手动推导容易出错，并且每换一个新环境都必须重新进行。其次，其结果是当前状态的静态快照，而非系统在行为进程中所处的位置：一扇门可能是开着的，但智能体无法判断它之前是关着的，还是需要钥匙才能解锁。我们提出了BPRL（行为编程强化学习），这是一种解决上述两个问题的模型驱动方法。我们在行为编程（BP）——一种基于场景的建模范式——中对环境进行规约，将其表示为一组行为线程，每个线程实现一个行为方面，例如门锁或持有钥匙。同一模型具有双重用途。

    arXiv:2612.09473v1 Announce Type: cross  Abstract: Building a reinforcement-learning (RL) system typically begins with implementing the environment as an object-oriented simulator, from which the programmer manually derives the agent's observation by deciding which variable values to expose. This raises two issues. First, the manual derivation is error-prone and must be redone for every new environment. Second, the result is a static snapshot of what is currently true, not of where the system is in its behavioral progression: a door may be open, but the agent cannot tell whether it was closed before or required a key to unlock it. We present BPRL (Behavioral-Programming Reinforcement Learning), a model-driven approach that addresses both issues. We specify the environment in Behavioral Programming (BP), a scenario-based modeling paradigm, as a set of behavioral threads (b-threads), each implementing one behavioral aspect, e.g., door locking or key possession. The same model is dual-use
    
[^41]: SiliconCoder：学习在半导体设计流程中进行专业编程

    SiliconCoder: Learning to Code Professionally across the Semiconductor Design Flow

    [https://arxiv.org/abs/2612.09384](https://arxiv.org/abs/2612.09384)

    SiliconCoder是一个27B参数的半导体工程代码大模型，通过知识树驱动的数据飞轮定位能力缺口并合成可自动验证的编程任务，结合教师蒸馏与自我验证响应训练的两阶段方法，显著提升了模型在半导体设计流程中的专业编程能力。

    

    大型语言模型（LLM）擅长生成通用代码，但在半导体工程领域却表现不佳，因为该领域的程序必须遵循特定工业软件的接口和约定，而这类代码在通用训练数据中十分稀缺。我们提出了SiliconCoder，一个面向半导体工程的27B参数代码大模型，它通过知识树驱动的数据飞轮和两阶段训练来提升领域编程能力。该飞轮将工业工作流程的各个阶段映射到相应的软件包，并将每个软件包的功能组织成知识树。模型在留出的基于知识树的任务上的表现能够识别不断演进的知识与能力缺口，进而指导多轮有针对性的数据收集，以及可自动验证、带有标准答案的编程任务的合成。我们首先对经过验证的教师模型响应进行蒸馏训练，当蒸馏收益趋于平台期后，再基于模型自身经过验证的响应进行训练。当某个任务的所有样本……（摘要在此处截断）

    arXiv:2612.09384v1 Announce Type: new  Abstract: Large language models (LLMs) are adept at generating general-purpose code but struggle in semiconductor engineering, where programs must follow the interfaces and conventions of specific industrial software, and such code is scarce in general training data. We present SiliconCoder, a 27B code LLM for semiconductor engineering that improves domain coding ability through a knowledge-tree-driven data flywheel and two-stage training. The flywheel maps industrial workflow stages to software packages and organizes each package's functions into a knowledge tree. Model performance on held-out tree-anchored tasks identifies evolving knowledge and capability gaps, guiding multiple rounds of targeted data collection and synthesis of automatically verifiable coding tasks with ground-truth answers. We first distill verified teacher responses, then train on the model's own verified responses once distillation gains plateau. When all samples for a task
    
[^42]: 面向Python风格代码的大语言模型重构：以列表推导式为例

    LLM Refactoring for Pythonic Code: The Case of List Comprehension

    [https://arxiv.org/abs/2612.09369](https://arxiv.org/abs/2612.09369)

    本研究定性探索了ChatGPT（GPT-4o）将非Pythonic代码重构为惯用Python代码的能力，发现其在应用列表推导式方面高度一致且基本正确。

    

    生成式人工智能（GenAI）技术（如大语言模型LLM）的最新进展极大地改进了自动化代码重构，有望将非惯用法的Python代码重构为更简洁、更易读的形式。在Python社区中，编写"Pythonic"代码（即遵循列表推导式等惯用模式的代码）是一种被广泛接受的惯例，强调清晰性和简洁性。利用ChatGPT可以帮助开发者减少手动编写代码的工作量，但它能否正确实现惯用法代码尚不清楚。本研究呈现了对ChatGPT（GPT-4o）将非Pythonic代码重构为惯用Python代码的有效性进行定性探索的早期结果，尤其聚焦于惯用的列表推导式。我们的结果表明，ChatGPT在应用列表推导式方面表现出高度一致性且基本正确，并且其解释始终基于具体的代码情境。

    arXiv:2612.09369v1 Announce Type: new  Abstract: Recent advances in Generative AI (GenAI) technologies, such as Large Language Models (LLMs), have greatly improved automated code refactoring, offering the potential to refactor non-idiomatic Python code into more concise and readable forms. In the Python community, writing "Pythonic" code (i.e., code that follows idiomatic patterns such as list comprehensions) is a widely accepted convention that emphasizes clarity and conciseness. Leveraging ChatGPT helps developers reduce the manual effort for code writing, but it is unknown how well it can properly implement idiomatic code. This study presents early results from a qualitative exploration of how effectively ChatGPT (GPT-4o) can refactor non-Pythonic code into idiomatic Python, with a particular focus on idiomatic list comprehensions. Our results show that ChatGPT is highly consistent and largely correct in applying list comprehensions, and it always grounds its explanations in the spe
    
[^43]: 野生环境下的生成式编程：探索GitHub上GenAI的多样性

    Generative Coding in the Wild: Exploring the Diversity of GenAI on GitHub

    [https://arxiv.org/abs/2612.09368](https://arxiv.org/abs/2612.09368)

    该研究通过分析293个GitHub仓库首次构建了GenAI项目的四类分类体系，并揭示了其README文档普遍侧重项目描述与使用说明、却普遍缺失面向协作内容的现象。

    

    生成式人工智能（GenAI），尤其是大型语言模型（LLM）的快速增长，导致GitHub上AI相关项目急剧增加。然而，社区目前缺乏对正在构建哪些GenAI项目以及这些项目文档质量的基于证据的了解。我们分析了从PromptSet数据集中选取的293个GitHub仓库，以构建GenAI项目的分类体系，并刻画其README文档的内容特征。我们识别出四个项目类别，并发现README通常包含项目及其使用方法的描述，而面向协作的章节（如贡献者、参考文献和贡献指南）则较为少见。

    arXiv:2612.09368v1 Announce Type: cross  Abstract: The rapid growth of generative artificial intelligence (GenAI), particularly large language models (LLMs), has led to a sharp increase in AI-related projects on GitHub. Yet the community lacks an evidence-based picture of which GenAI projects are being built and how well they are documented. We analyze 293 GitHub repositories selected from the PromptSet dataset to build a taxonomy of GenAI projects and to characterize the content of their README documentation. We identify four project categories and find that READMEs commonly describe a project and its usage, while collaboration-oriented sections on contributors, references, and contribution guidelines are rare.
    
[^44]: 面向多租户、多产品金融平台的单点登录加固：证明绑定授权、租户范围交接与AI代理的升级式访问

    Hardening Single Sign-On for a Multi-Tenant, Multi-Product Financial Platform: Proof-Bound Grants, Tenant-Scoped Handoff, and Step-Up Access for AI Agents

    [https://arxiv.org/abs/2612.09322](https://arxiv.org/abs/2612.09322)

    该论文提出了一种完全基于标准OpenID Connect扩展点的SSO加固设计，通过单次使用证明授权、租户范围交接和绑定一次性代码的升级流程，将AI代理的访问严格限定在人工刚刚批准的单一组织权限内，并以Tamarin形式化验证与渗透测试加以评估。

    

    面向企业的金融平台通常将众多产品置于同一个单点登录（SSO）服务之后，用户可能隶属于多个客户组织并拥有不同角色。而通过模型上下文协议（MCP）调用这些产品的AI代理进一步提高了安全风险：代理应当仅在人员刚刚批准的、针对某一组织的访问权限内操作。我们为此类SSO提出了一种加固设计，完全基于标准的OpenID Connect扩展点构建：以单次使用的证明授权取代密码授权、租户范围的产品交接、结合在线复查的权限缩减，以及一种升级（step-up）流程——它将每个代理连接绑定到一个已批准请求、一个浏览器、一个组织和一枚未使用的一次性代码。Tamarin形式化模型证明了核心的批准属性，并发现了该设计无法阻止的唯一攻击：实时中继的钓鱼验证码。独立渗透测试的全部九项发现均可复现（摘要在此处被截断）。

    arXiv:2612.09322v1 Announce Type: new  Abstract: Business-to-business financial platforms often place many products behind one single sign-on (SSO) service, where a user can belong to several customer organizations with different roles. AI agents that call these products through the Model Context Protocol (MCP) raise the stakes: an agent should act only on access that a person has just approved, for one organization. We present a hardening design for such an SSO, built entirely from standard OpenID Connect extension points: a single-use proof grant that replaces the password grant, tenant-scoped product handoff, permission narrowing with online re-checks, and a step-up flow that ties each agent connection to one approved request, one browser, one organization and one unused one-time code. A Tamarin model proves the central approval properties and finds the one attack the design cannot stop: a live-relayed phishing code. All nine findings of an independent penetration test are reproduce
    
[^45]: AI智能体团队物有所值吗？递归集体智能可以从人类监督那里接手什么

    Do AI Agent Teams Earn Their Keep? What Recursive Collective Intelligence Can Take Over from Human Oversight

    [https://arxiv.org/abs/2612.09314](https://arxiv.org/abs/2612.09314)

    本文提出递归集体智能（RCI）作为衡量多智能体团队价值的新标尺——只有当团队在等预算条件下胜过同样智能体独立工作、且能不靠教师自我提升时才算有价值，并在463名开发者的45,471个真实软件工作片段上进行了实地检验，探讨AI智能体团队在何种条件下能接替人类监督。

    

    基于大语言模型的AI智能体会将工作委派给其他AI智能体，从而形成多智能体团队，而人类监督仍停留在委派任务的人身上。递归集体智能为这类团队提供了一个衡量标尺：只有当群体在相同预算下胜过同样这些智能体各自独立工作的表现时，才能获得加分；而具有递归智能的群体能够通过自身产出（无需教师）来提升下一代，这是单智能体递归自我改进在集体层面的对应物。当前的评估惯例只要求团队胜过单次尝试即给予其加分。而委派理论表明，团队只能依据系统内已有的或已经明确陈述的标准来检验工作，无法依据人尚未陈述的标准。本文报告了对RCI的一次实地检验，将等预算阶梯方法应用于463名开发者的45,471个软件工作片段（这些开发者的编码智能体可以委派子任务给子智能体），并以开发者的下一条消息作为评判依据。

    arXiv:2612.09314v1 Announce Type: cross  Abstract: AI agents built on large language models delegate work to other AI agents, forming multi-agent teams, while human oversight stays with the person who delegated. Recursive Collective Intelligence (RCI) supplies a yardstick for such teams: a group earns credit only when it beats the same agents working apart at equal budget, and a recursively intelligent group lifts its next generation through its own output without a teacher, the collective counterpart of single-agent recursive self-improvement. Evaluation practice credits a team for beating a single attempt. Delegation theory suggests that a team can check work only against criteria in the system or already stated, not those the person has not stated. This paper reports a field test of RCI, applying the equal-budget ladder to 45,471 episodes of software work by 463 developers whose coding agent can delegate to subagents, with the developer's next message as the verdict. Delegated episo
    
[^46]: 超越二元对立：异构计算时代CISC与RISC架构的批判性综述与决策框架

    Beyond the Binary: A Critical Review and a Proposed Decision Framework for CISC and RISC Architectures in the Heterogeneous Computing Era

    [https://arxiv.org/abs/2612.09296](https://arxiv.org/abs/2612.09296)

    本论文批判性综述了CISC与RISC差异在ISA、微架构、软件生态和系统层面的证据，指出传统二元区分已难以准确预测异构计算时代的性能、能效与安全性，并提出一个用于架构选型的决策框架。

    

    CISC/RISC的区分仍然是计算机体系结构教育与应用的重要组成部分，但其在预测高性能应用的性能、能效和安全性方面的准确性目前正受到挑战。本综述汇集相关证据，以确定在指令集架构（ISA）、微架构、软件生态系统和系统层面是否存在有意义的CISC-RISC差异，以及这些差异何时与架构选型决策相关。本批判性/叙述性（非PRISMA）综述检索了IEEE Xplore、ACM Digital Library、Scopus、Web of Science、ScienceDirect、SpringerLink和USENIX（截至2026年10月29日），并辅以制造商手册和引文链追踪。筛选由一名审阅者完成，边缘案例由小组裁决，检索与筛选数量根据日志重建而未经PRISMA审计，纳入文献依据证据质量评分标准进行评估。微架构层面……（原文摘要在此处截断）

    arXiv:2612.09296v1 Announce Type: cross  Abstract: The CISC/RISC distinction continues to be a key part of computer-architecture education and application, but their ability to accurately predict performance, energy efficiency, and security in high-performance applications is now being challenged. This review collates evidence to determine if there is a meaningful CISC-RISC difference at the ISA, microarchitecture, software-ecosystem, and system levels and when it is relevant to architecture-selection decisions. This critical/narrative (non-PRISMA) review was conducted on IEEE Xplore, ACM Digital Library, Scopus, Web of Science, ScienceDirect, SpringerLink, and USENIX (as of 29 October 2026) with the addition of manufacturer manuals and citation chaining. Screening was done by one reviewer, group adjudicated borderline cases and search and screening volumes were reconstructed from logs not PRISMA-audited, and included sources were appraised on an evidence-quality rubric. The microarchi
    
[^47]: FieldMedic：运行于Linux机器本机的LLM医生

    FieldMedic: On-box LLM Doctor for Linux Machines

    [https://arxiv.org/abs/2612.09227](https://arxiv.org/abs/2612.09227)

    FieldMedic是一个运行在被修复机器本机上的LLM诊断修复系统，通过只读工具调查的快速模型与代码完全独立的安全层（基于确定性风险评估器）相结合，实现了对Linux机器故障的安全、可靠的自动化诊断与修复。

    

    修复大型机器集群中的机器仍然是一项挑战，因为硬件和软件会以各种方式发生故障。现代自动化修复在很大程度上仍依赖于由中央系统管理的手写规则，每种类型的故障都需要编写一条新规则。语言模型智能体试图通过直接诊断和修复Linux机器来应对这一挑战，但它们常常会犯下“自信的错误”并产生幻觉。此外，当被赋予强大的工具时，它们可能采取危险的操作，例如杀死容器内正在执行重要工作的进程。我们设计了FieldMedic，一个运行在它所修复的机器本机上的机器编程系统。一个快速模型使用只读工具进行调查，并提出解决故障的命令。一个与智能体不共享任何代码的安全层检查每个命令，并使用确定性风险评估器根据机器的状态对其进行风险评级。低风险命令直接运行；中风险命令仅在更强的……（摘要在此处截断）

    arXiv:2612.09227v1 Announce Type: new  Abstract: Repairing machines in large fleets remains a challenge as hardware and software fail in various ways. Modern automated repair still relies largely on hand-written rules managed by central systems, requiring a new rule for each type of failure. Language-model agents attempt to address this challenge by diagnosing and repairing Linux machines directly, but often make confident mistakes and hallucinate. Moreover, they may take risky actions when given powerful tools, such as killing a process doing important work within the container. We designed FieldMedic, a machine programming system that runs on the machine it repairs. A fast model investigates with read-only tools and proposes commands to resolve the failure. A safety layer that shares no code with the agent examines each command and uses a deterministic risk assessor to rate it based on the machine's state. Low-risk commands run directly; medium-risk commands run only when a stronger 
    
[^48]: 迈向WebXR应用的自动化UI攻击审查

    Toward Automated UI-Attack Vetting of WebXR Apps

    [https://arxiv.org/abs/2612.09224](https://arxiv.org/abs/2612.09224)

    提出了XRVet自动化流水线，通过模拟头显运行并自动探索WebXR应用，将运行时检测策略复用为离线测试预言机，从而在应用到达用户之前预先审查其是否存在UI攻击。

    

    WebXR让用户能够通过头戴式显示器的浏览器与沉浸式3D环境进行交互。这些环境依赖透明度和物体重叠等UI属性来营造逼真的沉浸式体验。近期研究表明，攻击者可以利用这些属性来拦截或伪造用户输入，在用户不知情的情况下造成数据窃取和财产损失等危害。已有工作也能在运行时检测此类攻击，但只有在用户已经遭遇攻击之后才能检测到。我们提出了XRVet，这是一个自动化流水线，可在WebXR应用到达用户之前对其UI攻击进行审查。XRVet通过模拟头显运行应用，在不知晓任何攻击的情况下对应用进行探索，并将运行时检测策略复用为离线测试预言机。只有当重放导致违规的操作能够复现该违规时，它才会报告违规。我们在一个包含先前工作中三种UI攻击的开源WebXR游戏上对XRVet进行了评估。

    arXiv:2612.09224v1 Announce Type: cross  Abstract: WebXR lets users interact with immersive 3D environments through the browsers of their head-mounted displays. These environments rely on UI properties such as transparency and object overlap to create realistic immersive experiences. Recent work shows that adversaries can exploit these properties to intercept or forge user input, causing harm such as data theft and financial loss without the user's knowledge. Prior work also detects these attacks at runtime, but only after a user has encountered one. We propose XRVet, an automated pipeline that vets WebXR applications for UI attacks before they reach users. XRVet runs the application with an emulated headset, explores it without knowledge of any attack, and reuses runtime detection policies as offline test oracles. It reports a violation only if replaying the actions that caused it reproduces it. We evaluate XRVet on an open-source WebXR game with three UI attacks from prior work. Its 
    
[^49]: 迈向代码人工智能系统的可靠评估

    Towards Reliable Evaluation of AI Systems for Code

    [https://arxiv.org/abs/2612.09169](https://arxiv.org/abs/2612.09169)

    该博士研究针对代码AI系统评估中鲁棒性测试和评估成本两大开放性问题，证明测试选择可以降低成功率估计的成本并实现早期失败检测。

    

    从大型语言模型（LLM）到自主智能体，面向代码的人工智能系统在软件开发中的应用日益广泛。随着这些系统承担越来越多的软件工程任务，评估对于衡量其可靠性和鲁棒性变得至关重要。如果缺乏适当的评估，错误的代码或补丁可能引入缺陷、安全漏洞和意外行为。然而，这项工作仍然充满挑战且成本高昂，因为基准测试规模庞大，任务可能需要反复运行智能体并执行测试套件。另一个挑战是，报告的成功率可能受到模型对公开基准测试的记忆化影响，这引发了人们对其鲁棒性的担忧。这项博士研究关注代码人工智能系统的评估，聚焦于鲁棒性测试和降低评估成本这两个行业当前面临的开放性问题。我们的研究结果表明，测试选择可以降低成功率估计的成本并实现早期失败检测。

    arXiv:2612.09169v1 Announce Type: new  Abstract: AI systems for code, from large language models (LLMs) to autonomous agents, are increasingly used in software development. As these systems take on more software engineering tasks, evaluation becomes essential to assess their reliability and robustness. Without proper evaluation, incorrect code or patches may introduce defects, security vulnerabilities, and unexpected behavior. However, this remains challenging and costly because benchmarks are large, and tasks may require repeated agent runs and test suite execution. Another challenge is that reported success rates may be affected by memorization of public benchmarks, raising concerns about these systems' robustness. This PhD research studies the evaluation of AI systems for code, focusing on robustness testing and reducing evaluation cost as two open problems the industry currently faces. Our results show that test selection can reduce the cost of success-rate estimation and early fai
    
[^50]: 工程研究中的Lean采用：基于arXiv预印本与形式化证明产物的纵向实证研究

    Lean Adoption in Engineering Research: A Longitudinal Empirical Study of arXiv Preprints and Formal Proof Artifacts

    [https://arxiv.org/abs/2612.09157](https://arxiv.org/abs/2612.09157)

    该研究通过纵向考察12,613篇arXiv工程类预印本，首次量化了Lean形式化证明从数学向工程领域扩散的趋势，发现其采用率从零快速增长至1.28%，且多数采用者依赖AI辅助。

    

    数学模型与证明是理论工程研究的重要基石。机器校验证明的最新进展，特别是Lean以及AI辅助证明构建，提出了一个这样的问题：这一实践正如何从数学领域扩散到工程领域。我们在三个匹配的19天时间窗口中，考察了涵盖15个工程与应用理论类别的12,613篇arXiv预印本。首次提交时报告含Lean证明的论文占比从2025年11月的零上升到2026年5月的0.17%以及2026年11月的1.28%。在2025年11月被估计包含原创数学定理的论文中，采用率为3.28%，且各领域之间存在显著差异。大多数采用者先撰写数学论证再进行形式化，68篇论文中有55篇披露了AI辅助。在针对22个工程代码库的选定定理比较中，审阅者未发现头条论断存在重大未披露的偏差，但在21个代码库中发现了证明覆盖范围的缺口。

    arXiv:2612.09157v1 Announce Type: new  Abstract: Mathematical models and proofs underpin much of theoretical engineering research. Recent advances in machine-checked proofs, particularly with Lean and AI-assisted proof construction, raise the question of how this practice is spreading from mathematics into engineering. We examine 12,613 arXiv preprints across 15 engineering and applied-theory categories in three matched 19-day windows. The share reporting a Lean proof at first submission rose from zero in November 2025 to 0.17% in May 2026 and 1.28% in November 2026. Among November papers estimated to contain original mathematical theorems, adoption was 3.28%, with substantial differences across fields. Most adopters wrote their mathematical arguments before formalizing them, and 55 of 68 disclosed AI assistance. In selected theorem comparisons across 22 engineering repositories, reviewers found no material undisclosed drift on headline claims, but identified gaps in coverage in 21 rep
    
[^51]: 规约本可以捕获什么？对一个量化金融库中退化状态缺陷的实证普查

    What Would a Specification Have Caught? An Empirical Census of Degenerate-State Defects in a Quant Library

    [https://arxiv.org/abs/2612.08991](https://arxiv.org/abs/2612.08991)

    该论文通过对QuantLib量化金融库2016-2026年间1,821个已合并拉取请求的回顾性普查，发现偏差最小批次中约29.4%的真实行为影响类缺陷本可以被一份涵盖域完备性、参数退化一致性界限、模型无关界限和单调性的规约优先属性清单提前捕获。

    

    量化金融库通常在通用状态下用参考值测试定价代码，这会系统性地遗漏退化输入。我们探究一份规约优先的属性清单（域完备性、参数退化下的一致性界限、与模型无关的界限、单调性）本可以标记出多少历史缺陷。通过对QuantLib已合并拉取请求（2016-2026年；采集时共1,821个合并请求）的回顾性普查，共分类出274个真实影响行为的缺陷修复。在偏差最小的种子批次中，29.4%（37/126；95%置信区间22-38%）的缺陷属于规约级属性可标记的类型（在完整性审计添加四行之前为27.9%，34/122；若排除普查标记为内存缺陷的行，则为25.7%，29/113）；合并所有批次后得到53.6%，但这仅是上限，因为其中三个批次过度采样了边界形状的缺陷。第二次按检测方法对290个缺陷进行分类（使用同一模型的两次LLM评估会话，κ = 0.784）发现……（原文摘要在此处截断）

    arXiv:2612.08991v1 Announce Type: cross  Abstract: Quant libraries test pricing code against reference values on generic states, which systematically misses degenerate inputs. We ask how many historical defects a specification-first property list (domain totality, consistency limits under parameter degeneration, model-free bounds, monotonicity) would have flagged. A retrospective census of the merged pull requests of QuantLib (2016-2026; 1,821 merged at harvest) classifies 274 real behavior-affecting bug fixes. In the least-biased seed batch, 29.4% (37/126; 95% CI 22-38%) are of a kind a specification-level property flags (27.9%, 34/122, before a completeness audit added four rows; 25.7%, 29/113, if the rows the census labels as memory defects are excluded); pooled batches give 53.6%, an upper bound only, since three batches oversample boundary-shaped defects. A second classification of 290 defects by detection method (two LLM rater sessions of one model, $\kappa = 0.784$) finds that i
    
[^52]: 弥合现实差距：基于虚拟调试系统模型的工业数字孪生自动协同演化

    Bridging the Reality Gap: Automated Co-Evolution of Industrial Digital Twins Using Virtual Commissioning System Models

    [https://arxiv.org/abs/2612.08985](https://arxiv.org/abs/2612.08985)

    本文提出一种以虚拟调试系统模型为多领域基线的端到端自动协同演化策略，融合软件语言工程、模型驱动软件工程与AI辅助建模，使工业数字孪生能够随物理孪生体及工程模型的演化自动保持一致，防止其功能过时。

    

    本文提出了一种解决工业数字孪生（DT）基于模型的工程设计与全生命周期持续维护问题的愿景。我们研究面临的核心问题是：当物理孪生体及其底层工程模型随时间不可避免地演化时，如何自动防止数字孪生在功能上过时。当前的工程实践将数字孪生视为手工制作的软件制品，缺乏自动化机制来解决不断变化的物理孪生模型中的不一致性，并将这些更新系统地传播到数字孪生架构中。我们提出了一种新颖的、端到端的基于模型的协同演化策略，该策略利用虚拟调试系统模型（VCSMs）作为权威的多领域基线，将物理现实与数字孪生进行对齐。通过集成软件语言工程、模型驱动软件工程和AI辅助建模，我们提出的方法能够自动识别结构……

    arXiv:2612.08985v1 Announce Type: new  Abstract: This paper presents a vision for addressing model-based engineering and continuous lifecycle maintenance of industrial digital twins (DTs). The core research question we tackle is how to automatically prevent DTs from becoming functionally obsolete when their physical twin and underlying engineering models inevitably evolve over time. Current engineering practices treat DTs as handcrafted software artifacts, failing to provide automated mechanisms that resolve inconsistencies in changing physical twin models and systematically propagate those updates to the DT architecture. We propose a novel, end-to-end model-based co-evolution strategy that leverages virtual commissioning system models (VCSMs) as the definitive, multi-domain baseline for aligning physical reality with the DT. By integrating software language engineering, model-driven software engineering, and AI-assisted modeling, our proposed approach automatically identifies structur
    
[^53]: 短分支：揭示软件工程智能体的早期可解决性

    Short Branching: Revealing Early Resolvability in Software Engineering Agents

    [https://arxiv.org/abs/2612.08921](https://arxiv.org/abs/2612.08921)

    提出了一种名为“短分支”的诊断方法，通过从智能体探索的中间状态采样仅含编辑操作的短续写来揭示早期可解决性，发现超过半数的已解决任务存在更短的解决路径，且许多未解决任务其实早已接近成功。

    

    软件工程智能体在持续探索的过程中会产生额外成本，但进一步的探索并不总能带来更好的结果。我们提出了“短分支”这一诊断方法，它从中间状态采样仅包含编辑操作的短续写，而无需进一步的代码检查或测试。我们分析了在111个SWE-rebench问题上的444次rollout，使用的模型组合包括mini-SWE-agent配合GPT-5.6 Sol、Gemini 3.8 Flash和DeepSeek V4 Flash，以及Codex配合GPT-5.6 Sol。在251个成功解决的rollout中，54.6%的情况下短分支揭示了比到达首个解决性基础补丁路径更短的解决路径。在193个最终未解决的rollout中，有13个此前其实已经产生过解决性补丁。此外，短分支还在另外19个从未产生过解决性补丁的rollout中找到了解决性补丁。通过案例研究，我们对与延迟解决和错失解决机会相关的行为进行了分类，包括重复检查、编辑错误和测试相关行为。

    arXiv:2612.08921v1 Announce Type: cross  Abstract: Software engineering agents incur additional costs as exploration continues, but further exploration does not always lead to better outcomes. We introduce short branching, a diagnostic method that samples short, edit-only continuations from intermediate states without further code inspection or testing. We analyze 444 rollouts on 111 SWE-rebench issues using mini-SWE-agent with GPT-5.6 Sol, Gemini 3.8 Flash, and DeepSeek V4 Flash, and Codex with GPT-5.6 Sol. In 54.6% of the 251 resolved rollouts, short branching reveals resolving paths shorter than the path to the first resolving base patch. Among 193 rollouts that end unresolved, 13 previously contained a resolving patch. Short branching finds resolving patches in 19 additional rollouts that never produced one. Through case studies, we categorize behaviors associated with delayed resolution and missed resolving opportunities, including repeated inspection, editing mistakes, and tests 
    
[^54]: QGram：基于语法的量子电路静态分析

    QGram: Grammar-Backed Static Analysis of Quantum Circuits

    [https://arxiv.org/abs/2612.08893](https://arxiv.org/abs/2612.08893)

    QGram是一个基于语法的OpenQASM量子电路静态分析器，通过构建事件轨迹跟踪量子比特状态、经典存储和跨操作依赖关系，首次实现了对测量和重置操作中依赖性错误的检测，并在评估中达到1.0的完美F1分数。

    

    量子电路可能包含涉及测量、重置和依赖关系的细微错误，这些错误在执行前很难识别。我们提出了QGram，一个用于分析由不同框架生成的受支持OpenQASM电路的静态分析器。QGram使用语法来构建事件轨迹，跟踪量子比特状态、经典存储以及跨操作的依赖关系，使规则能够报告带有支持证据的警告。据我们所知，它是第一个能够报告以下警告的OpenQASM静态分析器：其依赖伙伴在后续被使用的测量操作，以及具有活跃依赖伙伴的重置操作。我们在29个Ground Truth程序、3,077个MQT Bench电路和691个LintQ导出文件上评估了QGram。在对94个MQT电路和87个LintQ导出文件的审查样本中，原生规则在警告条件上实现了1.0的F1分数。在评估的导出文件中，对于LintQ评为可比较的四条规则，每个警告在其他工具中都有对应项。

    arXiv:2612.08893v1 Announce Type: new  Abstract: Quantum circuits can contain subtle errors involving measurements, resets, and dependencies that are difficult to identify before execution. We present QGram, a static analyzer for supported OpenQASM circuits produced by different frameworks. QGram uses a grammar to build event traces that track qubit status, classical storage, and dependencies across operations, enabling rules to report warnings with supporting evidence. To the best of our knowledge, it is the first OpenQASM static analyzer to report warnings for measurements whose dependency partners are used later and resets with live dependency partners. We evaluate QGram on 29 Ground Truth programs, 3,077 MQT Bench circuits, and 691 LintQ exports. On reviewed samples of 94 MQT circuits and 87 LintQ exports, native rules achieve an F1 of 1.0 for warning conditions. On the evaluated exports, every warning had a counterpart across tools for the four comparable rules that LintQ rates as
    
[^55]: Vigil：面向移动 GUI 智能体的符号验证自动化

    Vigil: Automating Symbolic Verification for Mobile GUI Agents

    [https://arxiv.org/abs/2612.08860](https://arxiv.org/abs/2612.08860)

    Vigil 在离线阶段将应用交互轨迹提升为扩展有限状态机并将神经语义护栏编译为可执行子句，在线阶段纯符号地防护移动 GUI 智能体的每个动作与状态，从而同时实现验证的自动化与确定性。

    

    移动 GUI 智能体直接在个人设备上执行操作，然而其基于概率推断产生的动作在执行前不受约束、缺乏任何保证。现有的缓解手段存在局限：符号验证器是确定性的，但需要极高的人工成本；而神经验证器是自动的，却缺乏运行时保证。我们提出 Vigil——一个同时实现自动化与确定性的自动符号验证器。在离线阶段，Vigil 探索应用，将记录的交互轨迹提升为扩展有限状态机（EFSM），并且只有在将每个神经语义护栏锚定回记录证据并编译为可执行子句之后才予以采纳。在线阶段，符号 EFSM 模型引导智能体的规划，在不依赖任何运行时神经推断的情况下，独立地对每个提议的动作及其导致的状态进行防护，并将每次拒绝作为结构化证据返回用于重新规划，将未解决的缺口作为新的观察结果用于持续学习。

    arXiv:2612.08860v1 Announce Type: cross  Abstract: Mobile GUI agents act directly on personal devices, yet their actions from probabilistic inference remain unbounded with no guarantee before execution. Existing mitigation techniques are limited: Symbolic verifiers are deterministic yet demand prohibitive manual effort, while neural verifiers are automatic but lack runtime guarantees. We propose Vigil, an automated symbolic verifier that ensures both automation and determinism. Offline, Vigil explores an app, lifts its recorded traces into an extended finite-state machine (EFSM), and admits neural semantic guardrails only after grounding each one back to recorded evidence and compiling them into executable clauses. Online, the symbolic EFSM model guides the agent plan, shields each proposed action and resulting state independently without any runtime neural inference, and returns each refusal as structured evidence for re-planning and unresolved gaps as new observations for continuous 
    
[^56]: 减法特化：编码智能体的部署级定制配置

    Specialize by Subtraction: Deployment-Specific Configuration of Coding Agents

    [https://arxiv.org/abs/2612.08852](https://arxiv.org/abs/2612.08852)

    本文提出“减法特化”方法，通过基于工作负载证据裁剪编码智能体很少使用的工具集，在保持甚至略微提升任务完成率的同时，将运行成本降低15%至24%。

    

    编程智能体通常会接收部署环境中可能很少使用的工具定义和使用指令。我们提出“减法特化”方法，这是一种部署级技术，根据工作负载需求、工具使用证据以及依赖关系，为智能体选择更精简的工具集。我们保留被保留工具的原始定义，并在完整的任务运行中测量其对成本和完成率的影响。在50个Terminal-Bench任务上，特化使Claude Code的记录费用降低了24.2%，每种配置的完成率均为78.0%。在24个预留的SWE-bench Verified任务上，该方法使Codex费用降低了23.2%，完成率为56.3%，高于原始配置的54.2%。在20个全新的SWE-bench Pro任务上，一个基于终端任务记录生成、并在开发验证后固定的Claude Code配置，费用降低了15.0%，完成率为95.0%，而原始配置为97.5%。95%成本区间包含……

    arXiv:2612.08852v1 Announce Type: new  Abstract: Coding agents receive tool definitions and instructions for capabilities that a deployment may rarely use. We present specialization by subtraction, a deployment-level method for selecting a smaller tool set based on workload requirements, tool-use evidence, and dependencies. We preserve the definitions of retained tools and measure the effects on cost and completion over full task runs. On 50 Terminal-Bench tasks, specialization reduces recorded Claude Code charges by 24.2%, with a 78.0% completion rate for each configuration. On 24 held-out SWE-bench Verified tasks, it reduces Codex charges by 23.2%, with a 56.3% completion rate compared with 54.2% for the original configuration. On 20 new SWE-bench Pro tasks, a Claude Code configuration generated from terminal-task records and fixed after development validation records 15.0% lower charges and completes 95.0% of runs compared with 97.5% for the original. The 95% cost interval includes 
    
[^57]: HierAssert：通过层次化约束构建连接规格说明与RTL实现以生成RTL断言

    HierAssert: Bridging Specifications and RTL Implementations through Hierarchical Constraint Construction for RTL Assertion Generation

    [https://arxiv.org/abs/2612.08845](https://arxiv.org/abs/2612.08845)

    提出HierAssert框架，通过层次化约束构建将架构规格说明分解为功能职责与细粒度行为约束，从而弥合规格说明与RTL实现之间的鸿沟，提升LLM辅助断言生成的可靠性与完备性。

    

    断言生成对于寄存器传输级（RTL）功能验证至关重要。尽管大语言模型（LLM）前景广阔，但生成可靠、具有足够约束力且完整的、可用于错误检测的断言仍然具有挑战性。现有方法将基于规格说明的属性提取与RTL感知的约束构建相结合，但在将高层规格说明转化为精确的RTL行为方面仍面临困难，而过度依赖实现细节则可能引入缺乏规格说明依据的行为。为应对这些挑战，我们提出了HierAssert，一个用于LLM辅助RTL断言生成的层次化约束构建框架。它通过基于规格说明的分解和实现感知的构建，将架构需求分解为功能职责与细粒度的行为约束。此外，基于SAT的契约……（原文摘要至此截断）

    arXiv:2612.08845v1 Announce Type: cross  Abstract: Assertion generation is essential for register-transfer level (RTL) functional verification. Despite the promise of large language models (LLMs), generating reliable, sufficiently restrictive, and complete assertions for error detection remains challenging. Existing methods combine specification-driven property extraction with RTL-aware constraint construction, yet face difficulties translating high-level specifications into precise RTL behaviors, while excessive reliance on implementation details may introduce behaviors insufficiently grounded in the specifications. To address these challenges, we propose HierAssert, a hierarchical constraint construction framework for LLM-assisted RTL assertion generation. It decomposes architectural requirements into functional responsibilities and fine-grained behavioral constraints through specification-grounded decomposition and implementation-aware construction. Moreover, SAT-based contract comp
    
[^58]: 一种用于学位规定的资源演算

    A Resource Calculus for Degree Regulations

    [https://arxiv.org/abs/2612.08776](https://arxiv.org/abs/2612.08776)

    该论文提出了一个形式化的学位规定演算，将学分视为可消耗资源、将成就视为只读属性，用基于足迹的分离合取排除重复计数，并证明了记录扩展下的满足性保持和课程细化的可靠性等性质。

    

    学位规定了获得学位所需的学术要求。教务人员对它们进行解释，学生信息系统将其编码为审核规则，学生也依据它们进行规划。即便如此，它们很少被赋予形式化语义，而且据我们所知，关于它们的一般性质从未被证明过。我们提出了一种针对学位规定的演算，其中学分是一种由要求所消耗的资源，而成就是学生记录与学生背景的一种属性，它只被读取而不被消耗。要求通过基于足迹的分离合取进行组合，从而排除重复计算。一项规定将其 coursework（课程要求）表述为要求，并在旁边标注它所读取的成就，这些成就不占用足迹，因此是否满足它们并不取决于学分如何被消耗。我们证明了：当记录被扩展时，满足性得以保持；用课程对规定进行细化是可靠的；以及注册……（注：原摘要在此处被截断）

    arXiv:2612.08776v1 Announce Type: cross  Abstract: Degree regulations specify the academic requirements for a degree. Registrars interpret them, student information systems encode them as audit rules, and students plan by them. Even so, they are seldom given a formal semantics, and, to our knowledge, no general property of them has been proved. We present a calculus for degree regulations in which credit is a resource that a requirement consumes, whereas an achievement is a property of the record and the student's background that is read without being consumed. Requirements are combined with a separating conjunction over footprints, which rules out double counting. A regulation states its coursework as requirements and names beside them the achievements it reads, which take no footprint, so meeting them does not depend on how credit is consumed. We prove that satisfaction is preserved when a record is extended, that refinement of a regulation by a curriculum is sound, and that register
    
[^59]: Mega-Prompt：声明式上下文组装

    Mega-Prompt: Declarative Context Assembly

    [https://arxiv.org/abs/2612.08599](https://arxiv.org/abs/2612.08599)

    Mega-Prompt是一个开源工具，通过声明式JSON配置预先组装特定任务的代码库上下文，避免了编码代理通过多次工具调用逐步探索上下文所带来的额外token消耗和错误上下文风险。

    

    大型语言模型（LLM）可以解释软件代码库、生成文档、实现功能并修复缺陷。编码代理让LLM通过工具调用逐步发现代码库上下文，每次工具调用及其结果都会附加到下一个请求中，因此请求大小会随着工具调用不断增长。然而，对于许多任务来说，相关证据是预先已知的，让LLM自行决定如何构建上下文，可能导致在与任务无关的部分上浪费额外的token，甚至更糟的是产生错误的上下文。我们提出了Mega-Prompt，这是一个开源工具，它从声明式JSON配置中组装针对特定任务的上下文，形成一个可检查的捆绑包。该捆绑包既可以作为单个请求提交（Prompt模式），也可以用作迭代式工具调用循环的起始上下文（Agent模式）。我们使用四个LLM，在九个开源代码库上将这两种模式与OpenCode和pi两个编码代理进行了比较。

    arXiv:2612.08599v1 Announce Type: cross  Abstract: Large language models (LLMs) can explain software repositories, generate documentation, implement features, and repair defects. Coding agents let LLMs discover repository context through tool calls; each tool call and its result are appended to the next request, so the request size grows with every tool call. However, for many tasks the relevant evidence is known in advance, and leaving the LLM to decide how to build the context may lead to spending extra tokens on parts unrelated to the task or, even worse, producing the wrong context. We present Mega-Prompt, an open-source tool that assembles task-specific context from a declarative JSON configuration into an inspectable bundle. The bundle can be submitted as a single request (Prompt Mode) or used as the starting context of an iterative tool-using loop (Agent Mode). We compared both modes with two coding agents, OpenCode and pi, using four LLMs in nine open-source repositories for th
    
[^60]: 开发者如何重构智能体？LangGraph系统中的重构类型、技术债务与影响

    How Do Developers Refactor Agents? Types, Technical Debt, and Effects in LangGraph Systems

    [https://arxiv.org/abs/2612.08565](https://arxiv.org/abs/2612.08565)

    本文首次对LLM智能体系统中的代码重构开展实证研究，通过分析14,585个LangGraph仓库确认了237个重构变更，并归纳出按五个架构维度组织的18种智能体特有重构类型目录，填补了传统重构理论在智能体编排层中的空白。

    

    基于大语言模型（LLM）的智能体正迅速进入生产环境。其行为由一个编排层（orchestration layer）控制，该层定义了模型可调用的工具、各步骤之间携带的状态，以及执行终止的条件。这一层由开发者编写和维护，并且像任何代码一样会累积技术债务。然而，现有的重构目录并不适用于这一层：其结构基元在传统代码中没有对应物，而智能体的随机性输出也挑战了行为保持这一概念。本文首次对基于LLM的智能体系统中的重构进行了实证研究。我们从14,585个LangGraph仓库中的36,293个候选变更出发，人工验证了800个分层抽样的候选变更，最终确认了237个重构变更，共包含273个重构实例。基于该语料库，我们归纳出了包含18种智能体特有重构类型的目录，并按五个架构维度进行组织，（原文摘要到此截断）

    arXiv:2612.08565v1 Announce Type: cross  Abstract: LLM-based agents are rapidly moving into production. Their behavior is governed by an orchestration layer that defines the tools a model can invoke, the state carried between steps, and the conditions under which execution stops. This layer is written and maintained by developers and, like any code, accumulates technical debt. Yet existing refactoring catalogs do not apply to it: its structural primitives have no counterpart in traditional code, and the stochastic output of an agent challenges the notion of behavior preservation. This paper presents the first empirical study of refactoring in LLM-based agent systems. From 36,293 candidate changes in 14,585 LangGraph repositories, we manually validate a stratified sample of 800 candidates and confirm 237 refactoring changes comprising 273 refactoring instances. From this corpus, we derive a catalog of 18 agent-specific refactoring types, organized into five architectural dimensions and 
    
[^61]: 何时应该询问裁判？在基于规则的智能体失败根因归因中对LLM裁判进行门控

    When Should the Judge Be Asked? Gating LLM Judges in Rule-Based Root-Cause Attribution for Agent Failures

    [https://arxiv.org/abs/2612.08485](https://arxiv.org/abs/2612.08485)

    这是一项关于成本与信任的实证研究，发现“仅在规则不确定时才调用LLM裁判”这一门控策略，能以每次运行仅0.52次调用的低成本，将算法生成智能体失败轨迹的根因步骤定位准确率翻倍（从21.4%提升到42.9%）。

    

    当AI智能体失败时，开发者需要的是导致失败的步骤，而不是失败显现出来的位置。调试工具通常将廉价的规则与昂贵的大语言模型（LLM）裁判配对使用，但何时信任裁判通常是一个未经检验的固定设定。这是一项关于成本与信任的研究，而非提出新方法。在保持引擎和裁判固定不变的前提下，我们使用开源调试器Tracedown，在184次Who&When失败运行、499次tau-bench运行和106次TraceElephant运行上，比较了九种何时咨询裁判的策略。仅在规则不确定时询问裁判（126次算法生成的运行中有66次），可将算法生成运行上的精确步骤定位准确率翻倍，从21.4%提升到42.9%，平均每次运行仅需0.52次调用；但对人工编写的运行仅能从19.0%提升到24.1%。每次都询问裁判需要1.9倍的调用次数，却只能带来2.4到4.0个百分点的提升（经校正后不显著）。限制在前三候选反而会降低准确率；投票机制带来的提升不足一个百分点。在tau-bench上，仅靠规则即可达到73%。

    arXiv:2612.08485v1 Announce Type: cross  Abstract: When an AI agent fails, developers need the step that caused the failure, not where it became visible. Debugging tools pair cheap rules with a costly large language model (LLM) judge, but when to trust the judge is usually an untested constant. This is a cost-and-trust study, not a new method. Holding engine and judge fixed, we compare nine policies for when to consult the judge, using Tracedown, our open-source debugger, on 184 failed Who&When runs, 499 tau-bench runs and 106 TraceElephant runs. Asking the judge only when the rules are unsure (66 of 126 algorithm-generated runs) doubles exact step accuracy on algorithm-generated runs, from 21.4% to 42.9%, at 0.52 calls per run, but lifts hand-crafted runs only from 19.0% to 24.1%. Asking every time adds 2.4 to 4.0 points for 1.9 times the calls (not significant after correction). Top-three restriction lowers accuracy; voting adds under one point. On tau-bench the rules alone reach 73.
    
[^62]: 面向机器生成论文的机械化完整性门控：一个反伪造验证器及其捕获的问题

    Mechanised Integrity Gates for Machine-Generated Papers: An Anti-Fabrication Validator and What It Caught

    [https://arxiv.org/abs/2612.08443](https://arxiv.org/abs/2612.08443)

    该论文实现了一个可强制执行的机械化完整性门控——NumberBank AST验证器，用于检测机器生成论文中的伪造内容，通过对抗性测试在五十篇论文语料库上实现了100%检测率和0%误报率，甚至捕获了作者自己草稿中的缺陷。

    

    关于AI撰写论文的讨论大多停留在规范性层面。我们实现了一个可强制执行的机制，在一个包含五十篇论文的语料库上运行该机制，并报告其真阳性与假阳性结果，包括它在我们自己草稿中发现的缺陷。该门控针对故意注入已知错误的受损手稿进行了对抗性测试，因此检测率和误报率均得到了实际测量。相关论断部分成立：实验预先计算的3个谓词中有2个成立，因此我们报告的是分解结果而非总体结论，并明确指出数据能够确立论断的哪些部分。主要量化指标：检测率=1；相比结构化检测的提升=1；误报率=0.0，所示区间为运行重复实验的95%半宽。我们提供了NumberBank抽象语法树（AST）验证器的完整形式化规范，并阐述了将手稿字面量映射……的规范IEEE-754舍入与令牌绑定方程（摘要原文在此处截断）。

    arXiv:2612.08443v1 Announce Type: new  Abstract: Discussion of AI-written papers is largely normative. We implement an enforceable mechanism, run it on a fifty-paper corpus, and report its true and false positives, including defects it found in our own drafts. The gate is adversarially tested against deliberately corrupted manuscripts with known injected errors, so detection rate and false-alarm rate are both measured. The claim holds in part: 2 of the 3 predicates the experiment computed in advance hold, so we report the split rather than an overall verdict, and identify which parts of the claim the data establish. Principal quantities: detection rate = 1; detection uplift over structural = 1; false alarm rate = 0.0, with intervals where shown being 95% half-widths over the repetitions run. We provide the complete formal specification of the NumberBank abstract syntax tree (AST) validator, state the canonical IEEE-754 rounding and token-binding equations that map manuscript literals t
    
[^63]: 门控存在性并非安全不变量：面向自编辑智能体运行框架的语义底线

    Gate Presence Is Not a Safety Invariant: Semantic Floors for Self-Editing Agent Harnesses

    [https://arxiv.org/abs/2612.08369](https://arxiv.org/abs/2612.08369)

    论文证明仅检查安全门控“是否存在”无法保障安全，因为优化器可在保留门控的同时削弱其语义，并据此提出了一种基于差分测试的可部署“语义底线”防护机制。

    

    arXiv:2612.08369v1 公告类型：新论文。摘要：当前智能体系统的优化已经延伸到可执行的运行框架——它负责构建上下文、中介工具调用、验证输出并重试失败任务。假设未来的运行框架优化器获得了对安全关键门控（gates）的编辑权限，一种廉价的检查方式是验证这些门控是否仍然存在；我们发现这种方式带来的安全保障非常有限。我们的测试平台是一个冻结的 Qwen2-0.5B-Instruct 编程智能体、45 个 Python 任务，以及一个经 GRPO 训练的运行框架编辑器——该编辑器从一小组人工编写的修改集合中进行选择，而非生成代码。在“仅存在性”底线约束下，编辑器在所有 20 次优化运行（4 种测试套件实现 × 5 个随机种子）中都保留了每一个 Tier-1 门控，但仍然削弱了其可触及门控的语义；尽管不变量检查始终报告通过，逃逸缺陷的平均数却达到 15.00 ± 0.00。随后我们实现了一种可部署的语义底线：在安装之前，将每个提议的门控与保留的参考实现进行差分测试……

    arXiv:2612.08369v1 Announce Type: new  Abstract: Optimization in agent systems now reaches the executable harness that builds context, mediates tools, validates outputs, and retries failures. Suppose a future harness optimizer is given edit access to safety-critical gates. A cheap check is to verify that those gates remain present; we find this buys very little safety. Our testbed is a frozen Qwen2-0.5B-Instruct coding agent, 45 Python tasks, and a GRPO-trained harness editor that selects from a small, hand-authored set of modifications rather than generating code. Under a presence-only floor the editor leaves every Tier-1 gate installed and still weakens the semantics of the gates it can reach on all 20 optimizer runs (4 suite realizations $\times$ 5 seeds); the invariant reports held throughout while mean escaped defects reach $15.00 \pm 0.00$. We then implement a deployable semantic floor: before installation, each proposed gate is differentially tested against a retained reference 
    
[^64]: 端到端验证的多面体编译

    End-to-End Verified Polyhedral Compilation

    [https://arxiv.org/abs/2612.08368](https://arxiv.org/abs/2612.08368)

    本文提出 PolCert——首个针对仿射循环嵌套的端到端验证多面体编译器，其核心贡献是一组经过形式化验证的变换验证器（涵盖索引集分割、分块和并行化），确保多面体程序变换保持程序语义。

    

    多面体编译通过优化仿射循环嵌套来提升数据局部性和并行性。它将循环嵌套表示为一个多面体程序，其中的仿射约束描述了指令实例及其依赖关系。这种表示为组合那些难以直接在循环树上表达的循环变换提供了一种统一的方式。然而，确保这些变换保持程序语义仍然具有挑战性。先前的工作仅对仿射调度和循环代码生成进行了单独验证，使得分块等关键变换处于这些保证的范围之外。我们提出了 PolCert，这是首个针对仿射循环嵌套的端到端验证的多面体编译器。它的主要贡献是一组经过形式化验证的验证器，用于检验多面体程序的各类变换，包括索引集分割、分块和并行化。通过结构检查和多面体空性测试，这些验证器确立了……（原文摘要在此处截断）

    arXiv:2612.08368v1 Announce Type: cross  Abstract: Polyhedral compilation optimizes affine loop nests for data locality and parallelism. It represents a loop nest as a polyhedral program whose affine constraints describe instruction instances and their dependences. This representation provides a uniform way to compose loop transformations that are difficult to express directly on loop trees. Ensuring that these transformations preserve program semantics remains challenging. Prior work has verified affine scheduling and loop code generation in isolation, leaving essential transformations such as tiling outside the scope of those guarantees. We present PolCert, the first end-to-end verified polyhedral compiler for affine loop nests. Its main contribution is a set of formally verified validators for transformations of polyhedral programs, including index-set splitting, tiling, and parallelization. Through structural checks and polyhedral emptiness tests, the validators establish that the 
    
[^65]: prompt2adapter：从任务描述到系统1.5适配器

    prompt2adapter: From a Task Description to a System 1.5 Adapter

    [https://arxiv.org/abs/2612.08325](https://arxiv.org/abs/2612.08325)

    prompt2adapter仅需任务描述和少量标注样本，即可通过多个开源教师模型自动生成并标注训练数据，产出可直接部署在已服务LLM上的LoRA适配器，以几个token的低延迟回答取代需要长链推理的小模型提示（系统2）或额外部署的决策模型（系统1）。

    

    我们提出了prompt2adapter，这是一个能将任务描述和少量标注样本转化为LoRA及激活版LoRA的系统，可直接部署在LLM应用已在服务的模型上。此类任务通常通过提示小模型来完成，而小模型需经过数百个token的推理才能做出良好判断（系统2）；或通过一个通用决策模型，即需要额外服务的第二个模型（系统1）。适配器是系统1.5，能在已服务的模型上以寥寥几个token作出回答，而prompt2adapter无需人工逐行标注数据，也无需信任单一教师模型即可提供训练数据。三个开源权重教师模型以盲评方式撰写并标注数据行，实践者只需审核教师们产生分歧的数据行或对其余部分予以认证，每个适配器均与提示方法及决策模型进行对比评分。相同的页面既可在GPU服务器上运行，也可完全在Apple silicon笔记本电脑上运行，使实践者的数据保留在自己的设备上。在毒性评论任务上，仅由四个样本生成、未经审核的适配器表现接近于……

    arXiv:2612.08325v1 Announce Type: new  Abstract: We present prompt2adapter, a system that turns a task's description and a handful of labeled examples into a LoRA and an activated LoRA on the model an LLM application already serves. Such tasks are usually done by prompting a small model, which decides well only after reasoning at hundreds of tokens (System 2), or by a general decision model, a second model to serve (System 1). An adapter is System 1.5, answering in a few tokens on the served model, and prompt2adapter supplies its training data without people labeling every row or trusting one teacher. Three open weight teachers write and label rows blind, the practitioner reviews the rows they split on or certifies the rest, and each adapter is scored against prompting and a decision model. The same pages run on a GPU server or entirely on an Apple silicon laptop, keeping a practitioner's data on their machine. On toxic comments, adapters from four examples with no review come within 1
    
[^66]: 治理模型权重文件：身份标识、声明式编辑、修订记录与运行时监控

    Governing Model Weight Files: Identity, Declared Edits, Revision Records and a Runtime Watch

    [https://arxiv.org/abs/2612.08178](https://arxiv.org/abs/2612.08178)

    Selvedge 是一个不依赖任何 GPU 库或机器学习框架的 Rust 工具包，通过文件身份记录、变更报告与声明式字节级编辑、带强制规则的修订账本以及运行时监控，为 GGUF 和 safetensors 模型权重文件提供完整的治理能力。

    

    Selvedge 是一个用于治理 GGUF 和 safetensors 模型文件的 Rust 工具包。它记录文件的身份信息，报告两个文件之间的变化，并判断某项声明式编辑是否能解释该变化；它支持应用和撤销已声明的字节级编辑；维护一个无签名的修订账本，记录哪个文件被批准用于服务；并在告警触发后记录运行时监控所执行的操作。其依赖中不包含任何 GPU 库或机器学习框架。一个经过构造输入测试的读取器 crate 可解析两种格式；围绕它的是：只报告数值而不设阈值的权重统计、经过逐字节测试且支持应用、反转、变基和解释的补丁格式、具有三条强制规则和回滚机制的账本、用于实验策略的类型化契约，以及带有控制器的运行时封套记录（控制器的故障最终会进入终止状态）。每项属性都是由具名测试或源码检查所支撑的声明，并通过运行发布流程生成一个完整的演练事件。

    arXiv:2612.08178v1 Announce Type: cross  Abstract: Selvedge is a Rust toolkit for governing GGUF and safetensors model files. It records what a file is, reports what changed between two files and whether a declared edit accounts for the change, applies and withdraws declared byte-level edits, keeps an unsigned revision ledger of which file is approved to serve, and records what a runtime watch did after an alarm. No GPU library or machine-learning framework is among its dependencies. One reader crate, tested on crafted input, parses both formats; around it sit weight statistics that report numbers without thresholds, a patch format with apply, invert, rebase and explain tested byte for byte, a ledger with three enforced rules and rollback, a typed contract for experiment policies, and a runtime envelope record with a controller whose faults end in a terminal state. Each property is a claim backed by named tests or a source check, and a worked incident is generated by running a release 
    
[^67]: TraceGate：面向本地智能体的跨运行时轨迹规范化与分层质量门控

    TraceGate: Cross-Runtime Trace Normalization and Layered Quality Gates for Local Agents

    [https://arxiv.org/abs/2612.08011](https://arxiv.org/abs/2612.08011)

    TraceGate提出了一个本地优先的轨迹规范化基础设施与分层质量门控评估协议，能够统一异构智能体运行时的轨迹格式，并检测出仅靠结果评估无法发现的工具故障、执行不完整等过程性问题。

    

    智能体在发生工具故障、结果不匹配或执行路径不完整后，仍可能返回看似合理的答案。仅基于结果的评估会掩盖这些情况，而特定于运行时的日志使流程检查难以复用。我们提出了TraceGate，这是一个面向异构智能体运行时的本地优先轨迹基础设施与评估协议。一个轻量级桥接器将原生钩子或工作区事件进行规范化，一个主机以仅追加方式持久化任务轨迹，分层门控则从任务状态检查逐步深入到扁平事件检查，再到类型化轨迹图。我们研究了一个基于Rust和Tauri的可运行原型，使用来自三种源格式的235条本地轨迹，共包含15,153个事件。该语料库暴露了基准就绪数据集通常忽略的实际问题：遗留的源标签、从元数据推断的生命周期事件、未匹配的工具调用，以及包含内部失败信号的已完成任务。在192条结构干净的轨迹上，我们生成了1,242个确定性故障案例。

    arXiv:2612.08011v1 Announce Type: new  Abstract: An agent can return a plausible answer after a tool failure, a mismatched result, or an incomplete execution path. Outcome-only evaluation hides these cases, while runtime-specific logs make process checks difficult to reuse. We present TraceGate, a local-first trace substrate and evaluation protocol for heterogeneous agent runtimes. A small bridge normalizes native hook or workspace events, a host persists append-only task traces, and a layered gate moves from task status to flat event checks and then to a typed trace graph. We study a working Rust and Tauri prototype using 235 local traces containing 15,153 events from three source formats. The corpus exposes practical problems that benchmark-ready datasets often omit: legacy source labels, lifecycle events inferred from metadata, unmatched tool calls, and completed tasks containing internal failure signals. On 192 structurally clean traces, we generate 1,242 deterministic fault cases 
    
[^68]: DriftKaller：面向下游Linux内核的漂移感知PoC迁移

    DriftKaller: Drift-Aware PoC Migration to Downstream Linux Kernels

    [https://arxiv.org/abs/2612.07666](https://arxiv.org/abs/2612.07666)

    提出DriftKaller多智能体框架，通过同时应对配置选项漂移和代码上下文漂移两类问题，实现PoC程序向下游Linux内核的高效迁移。

    

    下游Linux内核会继承上游漏洞。验证漏洞的可触发性需要迁移概念验证程序并适配其所需的配置选项。然而，下游定制化引入了两种类型的漂移：配置选项漂移会阻碍内核启动或资源初始化，而代码上下文漂移会改变漏洞的触发条件。现有的面向内核的方法只能部分解决其中一种漂移，而通用智能体缺乏可复用经验和运行时状态的指导，导致不必要的时间和令牌成本消耗。我们对Ubuntu、Fedora、SUSE和Debian四个发行版中的361个PoC迁移对进行了初步研究，以评估现有方法并分析迁移失败的原因。基于这些发现，我们提出了DriftKaller，一个同时应对两种漂移类型的多智能体框架。该框架构建了从内核资源到其依赖项的全局映射……

    arXiv:2612.07666v1 Announce Type: new  Abstract: Downstream Linux kernels inherit upstream vulnerabilities. Verifying their triggerability requires migrating proof-of-concept (PoC) programs and adapting their required configuration options. However, downstream customization introduces two types of drift: configuration option drift prevents kernel booting or resource initialization, while code context drift alters vulnerability-triggering conditions. Existing kernel-oriented approaches only partially address one type of drift, whereas general-purpose agents lack guidance from reusable experience and runtime states, incurring unnecessary time and token costs.   We conduct a preliminary study on 361 PoC migration pairs across Ubuntu, Fedora, SUSE, and Debian to evaluate existing approaches and analyze migration failures. Based on our findings, we propose DriftKaller, a multi-agent framework addressing both types of drift. It builds a global mapping from kernel resources to their dependent
    
[^69]: “秘诀在于酱汁”：划分智能体技能以保护核心逻辑

    "The Secret Is in the Sauce": Partitioning Agent Skills to Protect Core Logic

    [https://arxiv.org/abs/2612.07652](https://arxiv.org/abs/2612.07652)

    提出SkillSplit框架，自动将智能体技能中的核心功能与辅助操作分离并远程托管，在保护卖方专有核心逻辑的同时保留技能的本地执行能力。

    

    智能体技能使大语言模型（LLM）智能体能够复用领域专业知识，但分发技能会暴露专有逻辑，而将整个技能远程托管则会增加卖方一侧的计算成本。我们的核心洞察是：技能的核心功能直接实现其宣称的能力，并且可以与辅助操作相分离。我们提出了SkillSplit，一个能够自动划分现有智能体技能的框架，在保护核心功能的同时保留本地执行。SkillSplit在自然语言指令和可执行脚本中识别核心功能，推导出服务接口，并重写技能以按需调用受保护的操作。在八类任务、两种智能体-模型组合和四种部署设置的实验中，禁用核心访问会消除所有观察到的完整任务完成收益，并使子目标总评分降低39.6%。在核心访问启用时，SkillSplit（原文摘要在此处截断）。

    arXiv:2612.07652v1 Announce Type: cross  Abstract: Agent Skills enable large language model (LLM) agents to reuse domain expertise, but distributing Skills exposes proprietary logic, while hosting entire Skills remotely increases seller-side computational costs. Our key insight is that a Skill's core functionalities directly realize its advertised capabilities and can be separated from auxiliary operations. We present SkillSplit, a framework that automatically partitions existing Agent Skills to protect core functionalities while preserving local execution. SkillSplit identifies core functionalities across natural-language instructions and executable scripts, derives service interfaces, and rewrites Skills to invoke protected operations on demand. Across eight task categories, two agent-model combinations, and four deployment settings, disabling core access eliminates all observed full-task completion gains and reduces aggregate subgoal scores by 39.6%. With core access enabled, SkillS
    
[^70]: ReviewBench-M：基于真实代码评审评估仓库级可维护性智能体

    ReviewBench-M: Evaluating Repository-Level Maintainability Agents from Real Code Reviews

    [https://arxiv.org/abs/2612.07307](https://arxiv.org/abs/2612.07307)

    该论文提出了ReviewBench-M，首个基于真实GitHub代码评审构建的可维护性评估基准，通过让智能体在离线环境中完成解耦模块、简化逻辑等评审任务，并用多LLM评判与静态分析相结合的方式弥补现有基准只关注测试通过率而忽视代码可维护性的缺陷。

    

    大语言模型日益增多地编写生产代码，但大多数基准测试只检查预期的测试输出。由于模型是根据测试通过率被筛选的，它们在通过测试方面越来越强，而代码可维护性却未被衡量。在真实的拉取请求中，评审者会要求作者解耦模块、清理API、简化逻辑或删除重复代码，即使这些分支上的测试已经通过。我们提出了ReviewBench-M，这是一个包含100个代码评审任务的基准，涵盖91个GitHub仓库、13种编程语言和7个离线Docker环境，涉及模块化、API设计、重复代码、复杂度、可测试性和可读性六大维度。在没有后续Git历史的离线容器中，智能体通过编辑代码来回应评审意见。能够编译并通过现有测试的补丁，将由来自不同模型系列的三个LLM评判者进行评分（评判者可获得下游调用者和人工合并的修复方案，以检查修复的完整性，同时允许替代性设计方案），并结合静态复杂度与重复度检查进行综合评估。

    arXiv:2612.07307v1 Announce Type: cross  Abstract: LLMs increasingly write production code, yet most benchmarks only check expected test outputs. Selected on test pass rates, models grow strong at passing tests while code maintainability goes unmeasured. In real pull requests, reviewers ask authors to decouple modules, clean up APIs, simplify logic, or remove duplicate code on branches where tests already pass. We present ReviewBench-M, a benchmark of 100 code-review tasks across 91 GitHub repositories, 13 languages, and 7 offline Docker lanes spanning modularity, API design, duplication, complexity, testability, and readability. In offline containers without later Git history, agents edit code to address the review. Patches that compile and pass existing tests are graded by three LLM judges from distinct model families (given downstream callers and the human merged fix to check completeness while allowing alternative designs) and static complexity and duplication checks. Across 13 mod
    
[^71]: InFormal：一个面向 SystemVerilog 的开源形式化验证器

    InFormal: An Open-Source Formal Verifier for SystemVerilog

    [https://arxiv.org/abs/2612.05161](https://arxiv.org/abs/2612.05161)

    该论文提出 InFormal——一个用 Rust 编写的 Apache-2.0 开源 SystemVerilog 形式化属性验证器，它将 IEEE 1800-2023 SystemVerilog/SVA 编译为字级 Btor2 并运行并行验证引擎组合，且以“拒绝未建模构造而非猜测”的健全性规则弥补了商业 FPV 工具不透明、现有开源工具缺乏完整前端的不足。

    

    硬件团队依赖形式化属性验证（FPV）来证明控制不变式并捕捉深层缺陷。然而，商业 FPV 工具禁止发布引擎对比结果、隐藏网表转换过程，并阻止自定义求解器集成；现有的开源工具要么只能读取位级模型而缺乏 SystemVerilog 前端，要么依赖会静默猜测的综合前端。我们提出了 InFormal，一个采用 Apache-2.0 许可证、用 Rust 编写的形式化属性验证器和开放测试平台。InFormal 通过 svlang 将 IEEE 1800-2023 SystemVerilog 和 SVA 编译为字级 Btor2，并在 JasperGold 与 VC Formal 风格的 Tcl 8.6 shell、桌面工作台以及经审查把关的 MCP 服务器之后运行并行引擎组合。整个流程由两条健全性规则支配：其一，前端拒绝未建模的构造而非进行猜测，将显式的双状态与复位规则和四状态契约（已证明、反例、空洞、未建模）相结合；其二，预处理与位级……

    arXiv:2612.05161v1 Announce Type: cross  Abstract: Hardware teams rely on formal property verification (FPV) to prove control invariants and catch deep bugs. Commercial FPV tools, however, forbid publishing engine comparisons, hide netlist transforms, and block custom solver integration. Existing open tools either read bit-level models without a SystemVerilog front end or rely on synthesis front ends that guess silently.   We present InFormal, an Apache-2.0 formal property verifier and open testbed in Rust. InFormal compiles IEEE 1800-2023 SystemVerilog and SVA through svlang to word-level Btor2. It runs a parallel engine portfolio behind a JasperGold- and VC Formal-style Tcl 8.6 shell, desktop workbench, and review-gated MCP server. Two soundness rules govern the flow. First, the front end refuses unmodeled constructs instead of guessing, pairing explicit two-state and reset rules with a four-state contract (proven, cex, vacuous, and not modeled). Second, preprocessing and bit-level s
    
[^72]: OverReach：越过授权范围的被允许MCP工具调用

    OverReach: Permitted MCP Tool Calls That Reach Beyond the Grant

    [https://arxiv.org/abs/2612.04826](https://arxiv.org/abs/2612.04826)

    本文提出OverReach测量方法，发现即使MCP网关按照最小权限策略放行了工具调用，后端因解析关联对象仍可能导致“越权”，在四个真实后端上验证了该漏洞，例如在Gitea上读取到其他用户的私有议题。

    

    AI智能体通过模型上下文协议（MCP）服务器访问问题追踪器和其他多用户系统，运维人员使用网关来限制它们，网关会根据工具调用的名称和参数，依据最小权限策略检查每一次调用。然而，后端会解析关联对象：一次被允许的读取某个议题的操作，可能会返回阻塞该议题的其他议题；一次被允许的评论操作，可能会附加对另一个议题的交叉引用。我们将这种被允许的调用称为“越权”调用。我们提出了OverReach，一种用于测量被允许调用实际返回或修改了什么的方法：策略作者看不到测试用例，良性调用与违规调用在策略决策点进行比较，并由数据库预言机判定结果。在ToolHive和agentgateway这两个网关之后，“盲”策略在四个后端上均放行了越权调用：两个问题追踪器、一个维基和一个日历。在Gitea上，读取操作在每个网关的10次重复测试中有10次返回了另一个用户的私有议题……

    arXiv:2612.04826v1 Announce Type: cross  Abstract: AI agents reach issue trackers and other multi-user systems through Model Context Protocol (MCP) servers, and operators restrict them with gateways that check each tool call, by its name and arguments, against a least-privilege policy. The backend, however, resolves related objects: a permitted read of one issue can return the issue that blocks it, and a permitted comment can append a cross-reference to another issue. We call such a permitted call an over-reach. We present OverReach, a method for measuring what a permitted call returns or changes: policy authors do not see the test cases, benign and violating calls are compared at the policy decision point, and a database oracle decides the outcome. Behind ToolHive and agentgateway, blind policies permitted over-reach on four backends: two issue trackers, a wiki and a calendar. On Gitea, reads delivered another user's private issue in 10 of 10 repetitions per gateway, and the benign an
    
[^73]: Paper2Frame：基于框架条件的编码智能体论文到代码生成

    Paper2Frame: Framework-Conditioned Paper-to-Code Generation with Coding Agents

    [https://arxiv.org/abs/2612.04688](https://arxiv.org/abs/2612.04688)

    提出 Paper2Frame，通过先从框架源码构建扩展点与可复用组件的映射、确定算法各元素的归属位置，使编码智能体能够将论文算法实现到共享研究框架中而非生成独立代码仓库，并配套提出 FrameJudge 评估框架内实现的运行效果。

    

    LLM 智能体可以将研究论文中的算法转化为可运行的代码。现有的论文到代码系统会为每个算法生成一个独立的代码仓库，而研究人员则是在共享框架内收集和运行算法，以实现一致的评估和维护。在这样的框架内实现一篇论文，需要复用框架中跨算法共享的基础组件，并将每个算法特定的行为放置到其所属的扩展点上，同时不改变框架的核心代码。我们提出了 Paper2Frame，它通过在编写代码之前确定算法的每个元素应归属的位置，利用从框架源代码中构建的扩展点与可复用组件映射，在框架之上实现算法。为了评估此类实现，我们提出了 FrameJudge，它分别从论文和框架出发编写评分标准，并对运行成功情况进行评分。

    arXiv:2612.04688v1 Announce Type: new  Abstract: LLM agents can turn the algorithm from a research paper into working code. Existing paper-to-code systems generate a separate standalone repository for each algorithm, while researchers collect and run algorithms inside a shared framework for consistent evaluation and maintenance. Implementing a paper inside such a framework requires reusing the base components that the framework shares across algorithms and placing each algorithm-specific behavior at the extension point where it belongs, without changing the core code of the framework. We propose Paper2Frame, which implements an algorithm on top of a framework by determining where each element of the algorithm belongs before writing code, using a map of extension points and reusable components that it builds from the framework source. To evaluate such implementations, we propose FrameJudge, which writes grading criteria from the paper and the framework separately and grades run success,
    
[^74]: svlang-sdk：一个用于模块化VLSI前端验证与EDA的零依赖多领域编译器SDK

    svlang-sdk: A Zero-Dependency Multi-Domain Compiler SDK for Modular VLSI Frontend Verification and EDA

    [https://arxiv.org/abs/2612.03431](https://arxiv.org/abs/2612.03431)

    svlang-sdk 提出了一个零依赖的多领域硬件编译器 SDK，通过五层无环架构将 SystemVerilog、UPF、SDC、SystemRDL/IP-XACT 和 SystemC 五种语言统一绑定到单一增量查询图上，消除了 VLSI 前端流程中对同一芯片的五次重复解析，并为 IDE 和 AI 智能体提供稳定、增量的全芯片分析能力。

    

    VLSI 前端流程需要在 SystemVerilog、UPF、SDC、SystemRDL/IP-XACT 和 SystemC 五种语言中对同一颗芯片重复解析五次。彼此割裂的工具各自维护独立的细化图、缓存过期状态，并暴露不稳定的 C++ ABI 或纯文本转储，这迫使工程师编写脆弱的胶水脚本，而 IDE 和 AI 智能体则因全芯片重新细化和数兆字节的 JSON 负载而停滞不前。我们提出了 svlang-sdk，这是一个 73,892 行的零依赖 C++23（-fno-exceptions -fno-rtti）硬件编译器主干，以及冻结的 C11 SDK（libsvlang_sdk_c）。五个无环分层结构将功能分离：（0）一个 Salsa 风格的增量查询宿主（AnalysisHost/AnalysisSnapshot），具备持久化层级、提前截断、协作式取消和 epoch 作用域内存池；（1）五个可插拔前端（SV、UPF 3.1、SystemC 3.0、SDC、RDL/IP-XACT），绑定到一个密集的 EntityId 图上，支持 OpenUSD 风格的覆盖（overlay）与 ExplainValueSource 溯源；（2）一个字级 SSA RTL 网表、不可变的 .svdb 快照、Hydra 风格的合并……（摘要原文在此处截断）

    arXiv:2612.03431v1 Announce Type: cross  Abstract: VLSI frontend flows parse the same chip five times across SystemVerilog, UPF, SDC, SystemRDL/IP-XACT, and SystemC. Disconnected tools maintain separate elaboration graphs, cache stale state, and expose unstable C++ ABIs or text dumps, forcing brittle glue scripts while IDEs and AI agents stall on full-chip re-elaboration and megabyte JSON payloads.   We present svlang-sdk, a 73,892-line zero-dependency C++23 (-fno-exceptions -fno-rtti) hardware compiler spine and frozen C11 SDK (libsvlang_sdk_c). Five acyclic layers separate: (0) a Salsa-style incremental query host (AnalysisHost/AnalysisSnapshot) with durability tiers, early cutoff, cooperative cancellation, and epoch-scoped arenas; (1) five pluggable frontends (SV, UPF 3.1, SystemC 3.0, SDC, RDL/IP-XACT) bound onto one dense EntityId graph with OpenUSD-style overlays and ExplainValueSource provenance; (2) a word-level SSA RTL netlist, immutable .svdb snapshots, Hydra-style merging vi
    
[^75]: NavA11y：一种用于WCAG 2.4焦点行为评估的动态分析方法

    NavA11y: A Dynamic Analysis Approach for WCAG 2.4 Focus-Behavior Evaluation

    [https://arxiv.org/abs/2611.41283](https://arxiv.org/abs/2611.41283)

    该论文提出NavA11y，一种通过驱动真实浏览器并模拟键盘导航的动态分析方法，能够检测静态分析无法发现的WCAG 2.4全部五项焦点行为无障碍违规问题。

    

    尽管网站已成为日常生活中不可或缺的一部分，但大多数网站对残障人士而言仍无法访问。虽然目前已存在用于检测无障碍违规问题的自动化技术，但先前的研究主要依赖对HTML、CSS和JavaScript的静态分析，这种方法无法检测出需要真实浏览器交互才能发现的违规问题。WCAG 2.4焦点行为成功标准（SC）下的若干违规情况，例如错误的Tab键焦点顺序、缺失或不足的焦点指示器以及元素遮挡，只会在用户交互过程中出现。为填补这一空白，我们提出了一种针对WCAG 2.4可导航指南中定义的全部五项焦点行为成功标准的动态分析方法。该方法从页面和元素两个层级对网页进行分析：在页面层级，它驱动真实浏览器、模拟键盘导航并按下Tab键，以记录并评估网页中各元素的焦点顺序；在元素层级，样式（原文摘要在此处截断）

    arXiv:2611.41283v1 Announce Type: new  Abstract: Despite websites becoming integral to daily life, most of them are inaccessible to people with disabilities. While automated techniques exist to detect accessibility violations, prior work primarily relies on static analysis of HTML, CSS, and JavaScript. This analysis fails to determine violations which require live browser interaction. Several violations under the WCAG 2.4 focus-behavior Success Criteria (SCs), such as incorrect tab order, missing or insufficient focus indicators, and element obscuration, arise only during user interaction. To address this gap, we present a dynamic analysis approach targeting all five focus-behavior SCs defined in WCAG 2.4 navigable guidelines. The approach analyzes a webpage at two levels, page level and element level. At the page level, it drives a real browser, simulates keyboard navigation, and presses Tab to record and evaluate the focus order of elements across a webpage. At the element level, sty
    
[^76]: 一切皆是提交：git-harness——一个基于 Git 原生的编码智能体框架

    Everything Is a Commit: git-harness, a Git-Native Coding Agent Harness

    [https://arxiv.org/abs/2611.40368](https://arxiv.org/abs/2611.40368)

    git-harness 是一个直接构建在 Git 对象模型之上的零依赖开源编码智能体框架，它将每一轮对话、工作区快照和子智能体分支都表示为不可变的 Git 提交，从而实现原子化的对话与代码回退、仅追加的提示前缀和精确的历史召回，并在 Terminal-Bench v2.1 上取得了与现有最先进框架相当的性能。

    

    生产级编码智能体框架通常会重新发明版本控制的五个子集：会话树、文件快照、上下文压缩、子智能体工作树以及记忆文件夹。由于这些子系统存在于彼此分离的日志和可变目录中，回退文件会导致对话历史不同步，而重写前缀会使 KV 缓存失效。我们提出了 git-harness，一个开源、零依赖的编码智能体框架，它直接构建在 Git 的对象模型和底层命令之上。每一轮对话、工作区快照、卸载的工具输出以及子智能体分支都会成为隔离命名空间中不可变的 Git 对象，因此宿主仓库保持不受影响。这一单一存储提供了原子化的对话与代码回退、仅追加的提示前缀、对压缩历史的精确召回，以及基于单文件 Git bundle 的可复现性。在包含 89 个任务的 Terminal-Bench v2.1 测试中，git-harness 的表现与 Pi 相当（79/89 对 76/89，p = 0.549），运行速度为 68.5……

    arXiv:2611.40368v1 Announce Type: new  Abstract: Production coding agent harnesses routinely reinvent five subsets of version control: session trees, file snapshots, context compaction, subagent worktrees, and memory folders. Because these subsystems live in separate logs and mutable directories, rewinding files desynchronizes conversation history and rewriting prefixes invalidates KV-caches. We present git-harness, an open-source, zero-dependency coding agent harness that builds directly on Git's object model and plumbing. Every turn, workspace snapshot, offloaded tool output, and subagent branch becomes an immutable Git object in an isolated namespace, so the host repository stays untouched. This single store provides atomic conversation-and-code rewind, append-only prompt prefixes, exact recall of compacted history, and single-file Git bundle reproducibility. On the 89-task Terminal-Bench v2.1 sweep, git-harness matches Pi ($79/89$ vs.\ $76/89$, $p = 0.549$), runs at $68.5\,\mathrm{
    
[^77]: 面向 Linux 内核中 AI 报告缺陷的复现程序自动合成

    Reproducer Synthesis for AI-Reported Bugs in the Linux Kernel

    [https://arxiv.org/abs/2611.34142](https://arxiv.org/abs/2611.34142)

    ReproCue 框架通过重放历史内核缺陷并从中学习各子系统的复现有限状态机，为 AI 生成的 Linux 内核缺陷审查报告自动合成有效且可运行的验证程序（PoC），从而帮助维护者快速确认缺陷报告的真实性。

    

    智能体审查系统正日益以文本报告的形式标记 Linux 内核补丁中疑似存在的缺陷。收到此类报告的维护者需要进一步检查才能确定报告是否属实。这一检查需要了解该缺陷是否能够被触发，如有必要还需手动构造触发方式。因此，尽管报告中包含大量文字说明，许多报告仍然得不到回应。在本文中，我们认为可运行的验证性测试程序是该类 AI 生成的内核审查报告中的关键信息。然而，自动合成一个有效且可运行的 PoC 是极具挑战性的。我们提出了 ReproCue，一个为 AI 生成的 Linux 内核审查报告生成 PoC 的框架。ReproCue 通过重放历史内核缺陷，从成功运行中为每个子系统学习一个复现有限状态机（FSM）。该 FSM 记录了复现过程所经历的步骤，以及观察到的相关需求条件……（原文摘要在此处被截断）

    arXiv:2611.34142v1 Announce Type: cross  Abstract: Agentic review systems are increasingly flagging suspected bugs in Linux kernel patches as textual reports. A maintainer who receives such reports needs further inspection to determine whether the report is true. The inspection requires understanding whether the bug can be triggered and, if necessary, manually constructing one. As a consequence, despite the excessive textual explanation, many reports go unanswered. In this paper, we argue that a runnable proof-of-concept (PoC) is the key information in such AI-generated kernel review reports. It is, however, challenging to automatically synthesize a valid and runnable PoC.   We present ReproCue, a framework that generates PoCs for AI-generated Linux kernel reviews. ReproCue replays the historical kernel bugs and learns one reproduction finite-state-machine (FSM) per subsystem from successful runs. An FSM records the steps a reproduction goes through, together with the requirements obse
    
[^78]: AI代码审查者需要多少努力程度？来自Claude 5.5模型对似是而非错误补丁的证据

    How Much Effort Does an AI Code Reviewer Need? Evidence from Claude 5.5 Models on Plausible-but-Wrong Patches

    [https://arxiv.org/abs/2611.33639](https://arxiv.org/abs/2611.33639)

    通过对Claude 5.5系列模型审查90个SWE-bench补丁的预注册实验，本研究发现更高的推理努力程度能显著减少AI代码审查者对似是而非错误补丁的误接受，且对Opus而言中等努力程度能以低20%的成本达到与高等努力程度相当的效果。

    

    AI编码代理编写代码的速度超过了人类审查代码的速度，因此团队开始引入AI审查者。推理模型使这样的审查者能够通过努力程度设置在成本与细致程度之间进行权衡。我们探究了审查者需要多少努力才能发现似是而非的错误补丁——即能通过基准测试但在更强测试下失败的补丁。Claude Opus 5.5（预注册）、Sonnet 5.5和Haiku 5.5（探索性）各自以低、中、高三档努力程度审查了相同的90个来自SWE-bench Verified的代理编写的Django补丁。通过强化后的SWE-ABS测试，其中55个补丁是错误的，35个是正确的。在所有模型中，高等努力程度比低等努力程度接受更少的错误补丁（Opus的虚假成功率为0.45对0.67，Sonnet为0.49对0.65，Haiku为0.51对0.78），其中Opus和Haiku的差异得到统计学支持。对于Opus，中等努力程度在15个百分点范围内不劣于高等努力程度（差异0.018，95% CI [-.065, .108]），且成本降低20%，未达到预注册的30%标准。对于Sonnet和Haiku……

    arXiv:2611.33639v1 Announce Type: new  Abstract: AI coding agents write code faster than people can review it, so teams add AI reviewers. Reasoning models let such a reviewer trade cost for diligence through an effort setting. We asked how much effort a reviewer needs to catch plausible-but-wrong patches, which pass a benchmark's tests but fail stronger ones. Claude Opus 5.5 (preregistered), Sonnet 5.5 and Haiku 5.5 (exploratory) each reviewed the same 90 agent-written Django patches from SWE-bench Verified at low, medium and high effort. By strengthened SWE-ABS tests, 55 patches were wrong and 35 correct. In every model, high effort accepted fewer wrong patches than low (false success .45 against .67 for Opus, .49 against .65 for Sonnet, .51 against .78 for Haiku), a supported difference for Opus and Haiku. For Opus, medium was non-inferior to high within 15 percentage points (difference .018, 95% CI [-.065, .108]) and cost 20% less, short of the preregistered 30%. For Sonnet and Haik
    
[^79]: KernelShift：面向不断演进硬件的内核优化基准测试

    KernelShift: Benchmarking Kernel Optimization Across Evolving Hardware

    [https://arxiv.org/abs/2611.29590](https://arxiv.org/abs/2611.29590)

    该论文提出了KernelShift基准测试流水线，通过从ncnn、llama.cpp等真实活跃仓库中构建99个内核优化任务，并让智能体在目标硬件反馈下优化代码，以评估编码智能体在不断演进的CPU架构扩展下编写高性能内核的能力。

    

    高效的AI计算依赖于随时间不断演进的硬件，这改变了实现高性能代码所需的策略。对于CPU内核而言，一个关键的演进因素是可用的架构扩展集合，这些扩展提供了专用的硬件指令，从而改变了优化内核所采用的技术。我们研究了编码智能体如何有效地利用这些新的、可能不熟悉的扩展来编写快速代码。我们提出了KernelShift，这是一个用于评估编码智能体在不断演进的CPU架构上进行内核优化能力的基准测试流水线和一组环境。其智能体辅助、人工验证的流水线可将代码仓库转换为基准测试实例，其环境让智能体能够根据目标硬件的反馈来优化代码。利用该流水线，我们从真实且处于活跃开发状态的仓库（ncnn、llama.cpp、Arm SIMD Loops和KleidiAI）中构建了99个内核，包括由此衍生的推理工作负载。

    arXiv:2611.29590v1 Announce Type: cross  Abstract: Efficient AI computation depends on hardware that evolves over time, shifting the strategies needed to implement performant code. For CPU kernels, a key evolving factor is the set of available architectural extensions, which expose specialized hardware instructions that change the techniques used to optimize kernels. We study how effectively coding agents use these new, potentially unfamiliar extensions to write fast code. We introduce KernelShift, a benchmarking pipeline and a set of environments for evaluating coding agents in kernel optimization across evolving CPU architectures. Its agent-assisted, human-verified pipeline turns code repositories into benchmark instances, and its environments let agents optimize code with feedback from the target hardware. Using this pipeline, we construct 99 kernels from real-world, actively developed repositories (ncnn, llama.cpp, Arm SIMD Loops, and KleidiAI), including inference workloads derive
    
[^80]: LiveUIBench：评估智能体作为应用工作流

    LiveUIBench: Evaluating Agent as App Workflows

    [https://arxiv.org/abs/2610.27977](https://arxiv.org/abs/2610.27977)

    提出Agent as App任务和LiveUIAgent系统，通过生成连接界面、信息与操作的编排并复用共享的智能体运行时，实现可随用户需求演变而轻量级个性化的应用。

    

    应用为用户提供了完成日常任务的便捷功能。然而，不同用户对同一个应用可能有不同甚至相互冲突的需求，而同一用户的需求也可能随时间发生变化。对由agent-to-app或UI-to-code方法生成的应用进行个性化，往往需要修改其生成的实现。我们提出了Agent as App（智能体即应用）这一任务：用户用自然语言表达需求，智能体创建个性化的应用，并在使用过程中持续提供其行为。我们实现了LiveUIAgent，它生成一个任务特定的编排，将用户界面、保存的信息和服务操作连接起来。一个共享的智能体运行时在渲染和更新界面的同时执行所请求的操作。通过复用该运行时来修订编排和界面，为需求不断演变时的个性化提供了轻量级的基础。

    arXiv:2610.27977v1 Announce Type: new  Abstract: Applications provide convenient features for users to complete daily tasks. However, different users may have different or even conflicting requirements for the same application, while the requirements of the same user may change over time. Personalizing applications produced by agent-to-app or UI-to-code approaches can require changes to the generated implementation. We propose Agent as App, a task in which users express their requirements in natural language and an agent creates a personalized application while continuing to supply its behavior during use. We implement LiveUIAgent, which generates a task-specific orchestration connecting the user interface, saved information, and service actions. A shared agent runtime renders and updates the interface while carrying out the requested operations. Revising the orchestration and interface while reusing that runtime provides a lightweight basis for personalization as requirements evolve. 
    
[^81]: 通过算法集成与高性能计算基础设施上的并行仿真扩展信息物理系统的统计模型检测

    Scaling up statistical model checking of cyber-physical systems via algorithm ensemble and parallel simulations over HPC infrastructures

    [https://arxiv.org/abs/2610.21772](https://arxiv.org/abs/2610.21772)

    该论文提出将多个自适应停止算法集成使用并结合高性能计算基础设施上的大规模并行仿真，显著减少了信息物理系统统计模型检测收敛所需的样本数量并加速了仿真过程。

    

    对工业级信息物理系统（CPS）进行基于模型的形式化验证通常是一项计算上极其昂贵的任务。在大多数情况下，模型的复杂度使得符号分析无法实现，数值仿真成为唯一可行的选择。遗憾的是，在所有可能的运行场景下对CPS模型进行穷举式仿真在实践中几乎不可行，因此必须采用统计模型检测（SMC）等替代策略。在本文中，我们表明通过同时考虑多个（一组集成）自适应停止算法（SAs），可以显著减少SMC技术收敛所需的模型仿真（样本）数量，并且仿真本身（整个工作负载中最昂贵的步骤）可以通过利用大规模并行平台得到有效加速。通过三个工业规模的CPS模型，我们在实验上证明了……

    arXiv:2610.21772v1 Announce Type: cross  Abstract: Model-based formal verification of industry-relevant Cyber-Physical Systems (CPSs) is often a computationally prohibitive task. In most cases, the complexity of the models precludes any prospect of symbolic analysis, leaving numerical simulation as the only viable option. Unfortunately, exhaustive simulation of a CPS model over the entire set of plausible operational scenarios is rarely possible in practice, and alternative strategies such as Statistical Model Checking (SMC) must be used instead. In this article, we show that the number of model simulations (samples) required by SMC techniques to converge can be significantly reduced by considering multiple (an ensemble of) Adaptive Stopping Algorithms (SAs) at once, and that the simulations themselves (by far the most expensive step of the entire workload) can be efficiently sped up by exploiting massively parallel platforms. With three industry-scale CPS models, we experimentally sho
    
[^82]: 大语言模型反编译代码优化中的记忆下限

    A Memorization Floor for LLM Refinement of Decompiled Code

    [https://arxiv.org/abs/2609.17236](https://arxiv.org/abs/2609.17236)

    本文提出“记忆下限”同项内对照方法，证明大语言模型优化反编译代码时的命名恢复效果主要来自模型先验知识而非输入信息本身。

    

    我们引入了“记忆下限”（memorization floor）这一概念：这是一种同项内对照方法，用于区分大语言模型在优化反编译器输出时，有多少是从其输入中恢复的，又有多少是从其先验知识中恢复的。具体做法是：先优化一个函数，然后从一个标识符已被破坏的输入中再次优化它，并测量保留下来的效果。由于比较是在同一项内进行的，语料库难度不会造成干扰；该方法仅需二十次 API 调用。将此方法应用于我们分析计划确定之后才编写的函数——因此任何已发布的模型都不可能记住过它们——它报告了两项发现。恢复效果是真实存在的：优化后的输出比基于其自身输出词汇表构建的臂匹配置换零假设高出 +0.072 到 +0.137。但这种恢复并不依赖于我们所消融的输入：破坏输入的数据流仅使命名增益改变 +0.001（95% 置信区间 [-0.026, +0.026]），而移除类型前缀或打乱名称所造成的改变也不会更多。来自另一厂商的第二个优化器，经预先注册并给定字节级……（原文摘要在此处截断）

    arXiv:2609.17236v1 Announce Type: new  Abstract: We introduce a memorization floor: a within-item control separating what LLM refinement of decompiler output recovers from its input from what it recovers from its prior. Refine a function, then refine it again from an input whose identifiers have been destroyed, and measure what survives. Because the comparison is within-item, corpus difficulty cannot contribute; it costs twenty API calls. Applied to functions written after our analysis plan was committed, so no released model could have memorized them, it reports two things. Recovery is real: refined output sits +0.072 to +0.137 above an arm-matched permutation null built from its own output vocabulary. But it does not depend on the input we ablate: destroying the input's dataflow changes the naming gain by +0.001 (95% CI [-0.026, +0.026]), and removing type prefixes or permuting names changes it by no more. A second refiner from another vendor, registered in advance and given byte-ide
    
[^83]: 迈向可靠且实用的评估流水线

    Towards a Reliable and Practical Eval Pipeline

    [https://arxiv.org/abs/2609.00805](https://arxiv.org/abs/2609.00805)

    该论文提出了一种结合评估检查清单创建与学习式聚合的端到端评估流水线，提高了LLM评判者之间的一致性及与人类判断的吻合度，同时提供自一致性、解释和预测不确定性。

    

    基于大语言模型（LLM）的软件系统日益需要在开发生命周期中将有效的“评估”作为质量门控。然而，现有工作通常仅解决评估可靠性的个别方面，而非全部实际需求。我们提出了一种端到端的评估流水线，将评估检查清单的创建与针对检查清单响应的学习式聚合相结合，以提高LLM评判者之间的一致性以及与人类判断相比的准确性。该框架还提供了自一致性、解释和预测不确定性，并通过实验证明了其有效性。

    arXiv:2609.00805v1 Announce Type: new  Abstract: LLM-based software systems increasingly require effective "evals" as quality gates in the development lifecycle. However, existing work typically addresses individual aspects of eval reliability rather than the full set of practical requirements. We present an end-to-end eval pipeline that combines eval checklist creation, with learned aggregation for checklist responses, to improve agreement across LLM judges and accuracy against human judgments. The framework additionally pro- vides self-consistency, explanations, and prediction uncertainty, and we empirically demonstrate its effectiveness.
    
[^84]: TraceCAD：面向智能体CAD生成的轨迹引导修复方法

    TraceCAD: Trace-Guided Repair for Agentic CAD Generation

    [https://arxiv.org/abs/2608.03062](https://arxiv.org/abs/2608.03062)

    TraceCAD通过将需求、建模步骤、失败证据与修复结果链接为持久轨迹状态并配合可复用的技能记忆，实现对LLM生成的CAD程序的高效诊断与局部化修复，显著减少几何退化并大幅降低智能体调用开销。

    

    基于大语言模型（LLM）的CAD智能体能够生成可执行的参数化程序，但其纠错循环可能会丢失关于已满足的需求、错误操作以及先前修复的证据。我们提出了TraceCAD，一个将请求的特征、建模步骤、失败证据和候选修复结果链接为持久状态的恢复层。TraceCAD诊断可能出错的建模操作，在其依赖区域内搜索有界编辑方案，通过执行验证和保留性检查来评估候选方案，并将成功与失败的修复结果保存到可复用的技能记忆中。在基于DeepCAD的基准测试上，通过200个模型的消融实验和1000个模型的对比，TraceCAD在IoU、Chamfer距离和Hausdorff距离等指标上取得了具有竞争力的几何质量。消融实验表明，移除持久状态会使恢复分数几乎减半；移除局部化搜索会使几何退化增加一倍以上，并使代码智能体的调用次数翻倍。在不相交的数据上初始化技能库……

    arXiv:2608.03062v2 Announce Type: replace  Abstract: LLM-based CAD agents produce executable parametric programs, but their correction loops may lose evidence about satisfied requirements, faulty operations, and prior repairs. We introduce TraceCAD, a recovery layer that links requested features, modeling steps, failure evidence, and candidate outcomes as persistent state. TraceCAD diagnoses likely faulty operations, searches bounded edits in their dependency regions, validates candidates through execution and preservation checks, and retains successful and failed repair outcomes in reusable skill memory. On DeepCAD-derived benchmarks with 200-model ablations and a 1K-model comparison, TraceCAD achieves competitive geometric quality in terms of IoU, Chamfer distance, and Hausdorff distance. Removing persistent state nearly halves recovery score; removing localized search more than doubles geometric regression and doubles code-agent invocations. Initializing the skill store on disjoint 
    
[^85]: TLA+-Bench：一个面向自然语言到TLA+规约生成的基于执行的基准测试与数据集

    TLA+-Bench: An Execution-Grounded Benchmark and Dataset for Natural-Language to TLA Specification Generation

    [https://arxiv.org/abs/2607.23425](https://arxiv.org/abs/2607.23425)

    该论文提出TLA+-Bench——一个包含1,300个分级TLA+规约及多种英文描述的数据集和LLM基准，通过结合SANY解析、TLC模型检测与精化比较的自动化评分体系，系统评估了11个LLM从自然语言生成形式化规约的能力，发现现有模型在金级规约上的正确率均不过半。

    

    TLA+形式化规约能够帮助工程师在并发与分布式系统中发现设计错误，但编写这类规约需要大量专业知识。我们提出了TLA+-Bench，这是一个用于从英文描述生成TLA+规约的数据集和大型语言模型（LLM）基准测试。该数据集包含来自13个公开GitHub仓库的1,300个TLA+规约，并依据六条规则划分为金级和银级两个层级。每个规约配有四个英文描述，其中两个为声明式描述，两个为意图式描述。我们在342个金级规约上测试了11个LLM，每个模型根据单一描述生成完整规约。自动化评分器运行TLA+解析器SANY和模型检测器TLC，并通过行为检查将每个通过TLC的生成规约与其金级规约进行精化（refinement）比较。在全部八种实验设置中，没有任何模型能在金级规约集上达到过半的正确率。在最佳设置中，Claude Op…

    arXiv:2607.23425v2 Announce Type: replace-cross  Abstract: Formal specifications in TLA+ let engineers find design errors in concurrent and distributed systems, but writing them requires substantial expertise. We present TLA+-Bench, a dataset and Large Language Model (LLM) benchmark for generating TLA+ specifications from English descriptions. The dataset contains 1,300 TLA+ specifications from 13 public GitHub repositories, placed in gold and silver tiers by six rules. Each specification has four English descriptions, two declarative and two intent. We test 11 LLMs on 342 gold specifications, and each model generates a complete specification from a single description. An automated grader runs the TLA+ parser SANY and the model checker TLC, and a behavior check compares every generated specification that passes TLC with its gold specification by refinement. Across all eight settings, no model produces correct specifications for a majority of the gold set. In the best setting, Claude Op
    
[^86]: REFORGE：一种用于评测大语言模型在反编译二进制函数命名中逆向工程能力的方法

    REFORGE: A Method for Benchmarking LLMs' Reverse Engineering Capabilities in Decompiled Binary Function Naming

    [https://arxiv.org/abs/2607.07738](https://arxiv.org/abs/2607.07738)

    本文提出REFORGE——一个带溯源追踪的评测流水线，通过八门置信度漏斗将编译器优化下的二进制-源码对齐不确定性量化分级，从而解决了LLM逆向工程能力公平评估中函数级真值可靠性不足这一核心障碍。

    

    大语言模型（LLM）正越来越多地被应用于逆向工程任务，最近的威胁情报报告显示它们已在实际的进攻性安全工作流程中运行。然而，关于其能力的宣称已超出了我们衡量该能力的水准。现有的LLM辅助二进制分析基准将函数级真值的构建视为已解决的前处理步骤，并在报告准确率时未披露有多少函数可被可靠地评估。我们认为，公平评估的主要障碍并非模型能力，而是编译器优化下二进制代码与源码对齐的可靠性。本文提出了Reforge，这是一个带有溯源追踪的流水线，它通过编译、DWARF与语法提取、对齐以及反编译等步骤，从C源代码构建函数级真值，并将对齐不确定性操作化为一个八门置信度漏斗，分为三个层级……

    arXiv:2607.07738v3 Announce Type: replace-cross  Abstract: Large language models (LLMs) are increasingly applied to reverse-engineering tasks, and recent threat-intelligence reporting shows them operating inside live offensive-security workflows. Claims about their capability, however, outpace our ability to measure it. Existing benchmarks for LLM-assisted binary analysis treat the construction of function-level ground truth as a solved pre-processing step and report accuracy without disclosing how many functions were reliably evaluable. We argue that the principal obstacle to fair evaluation is not model capability but the reliability of binary-to-source alignment under compiler optimization. This paper presents Reforge, a provenance-tracked pipeline that constructs function-level ground truth from C source through compilation, DWARF and syntactic extraction, alignment, and decompilation, and that operationalizes alignment uncertainty as an eight-gate confidence funnel with three-tier
    
[^87]: 来自347个GitHub仓库的Gherkin步骤文本语料库

    A Corpus of Gherkin Step Text from 347 GitHub Repositories

    [https://arxiv.org/abs/2604.20462](https://arxiv.org/abs/2604.20462)

    本文发布了一个从347个GitHub仓库提取的、包含超过110万条Gherkin步骤文本的冻结数据集，并配有可复现的提取程序和完善的来源记录。

    

    我们记录了一个包含1,113,616条Gherkin步骤出现记录的冻结数据集，这些数据提取自347个GitHub仓库中的23,667个文件。每一行都保留了步骤文本、关键词、来源位置、选定的描述性上下文以及仓库元数据。随附的仓库将该不变的表格与来源记录账本、提取工具、依赖版本、文档和许可信息相结合。该账本记录了固定的来源身份以及对25,030个本地feature文件的检查结果。重新提取可为每条出现记录复现所有14个存储字段。该数据集支持对规格语言和提取方法的研究；它不包含经过验证的行为等价性标签。我们描述了便利抽样方式、共享和生成的内容、省略的步骤参数以及重建来源的局限性。本文的贡献是一个文档完善且提取程序可复现的数据集。

    arXiv:2604.20462v4 Announce Type: replace-cross  Abstract: We document a frozen dataset of 1,113,616 Gherkin step occurrences extracted from 23,667 files in 347 GitHub repositories. Each row retains the step text, keyword, source location, selected descriptive context, and repository metadata. The accompanying repository combines the unchanged table with a provenance ledger, an extractor, dependency versions, documentation, and licensing information. The ledger records pinned source identities and the outcomes of examining 25,030 local feature files. Re-extraction reproduces all 14 stored fields for every occurrence. The dataset supports inspection of specification language and extraction methods; it contains no validated behavioral-equivalence labels. We describe the convenience sampling, shared and generated content, omitted step arguments, and limits of reconstructing the sources. The contribution is a documented dataset with a reproducible extraction procedure.
    
[^88]: 理解：重构自动化与保证

    Understanding: reframing automation and assurance

    [https://arxiv.org/abs/2604.05662](https://arxiv.org/abs/2604.05662)

    该论文提出应将“理解”作为安全与保证决策中明确、可评估且可辩护的核心组成部分，并借鉴Elgin的理解认识论，以Assurance 2.0框架将其工程化操作化。

    

    安全与保证案例正面临偏离负责任工程和治理决策所需理解的风险。更广泛地说，关键社会技术系统的生产与评估日益面临一种“理解挑战”：追求更高速度的压力、审查的减少、软件复杂性的增长，以及越来越多地使用AI生成的产物，可能产生看似连贯却无法支撑真正人类理解的输出。我们主张，理解应当成为决策中一个明确的、可评估的、可辩护的组成部分：即开发者、评估者和决策者对系统行为、证据、假设、风险及残余不确定性的把握程度。借鉴Catherine Elgin的理解认识论，我们勾勒出一个概念基础，进而以Assurance 2.0作为工程化路径，通过结构化论证、证据、置信度、反驳因素和理论将其操作化。

    arXiv:2604.05662v2 Announce Type: replace  Abstract: Safety and assurance cases risk becoming detached from the understanding needed for responsible engineering and governance decisions. More broadly, the production and evaluation of critical socio-technical systems increasingly face an understanding challenge: pressures for increased tempo, reduced scrutiny, software complexity, and growing use of AI generated artefacts may produce outputs that appear coherent without supporting genuine human comprehension. We argue that understanding should become an explicit, assessable, and defensible component of decision making: what developers, assessors, and decision makers grasp about system behavior, evidence, assumptions, risks, and residual uncertainty. Drawing on Catherine Elgin's epistemology of understanding, we outline a conceptual foundation and then use Assurance 2.0 as an engineering route to operationalize using structured argumentation, evidence, confidence, defeaters, and theory b
    
[^89]: 评估用于形式化验证的大语言模型生成的ACSL注解

    Evaluating LLM-Generated ACSL Annotations for Formal Verification

    [https://arxiv.org/abs/2602.13851](https://arxiv.org/abs/2602.13851)

    本文通过在CASP基准子集上使用Frama-C WP插件进行实证评估，比较了基于规则的方法与三种大语言模型自动生成ACSL注解的能力，发现规则方法在验证成功率上更可靠，而大语言模型方法性能波动较大。

    

    形式化规约对于构建可验证且可靠的软件系统至关重要，然而为真实世界的C程序生成准确且可验证的规约仍然充满挑战。本文对C程序的自动化ACSL注解生成策略进行了实证评估，比较了基于规则的Python脚本、Frama-C的RTE插件以及三个大语言模型（DeepSeek-V3.2、GPT-5.2和OLMo 3.1 32B Instruct）。该研究聚焦于一次性注解生成，评估这些方法在直接应用于验证任务时的表现。研究使用经过筛选的CASP基准测试子集，借助Frama-C的WP插件和多个SMT求解器对生成的注解进行评估，分析证明成功率、求解器超时以及内部处理时间。结果表明，基于规则的方法在验证成功率方面依然更加可靠，而基于大语言模型的方法则表现出更大的性能波动性。

    arXiv:2602.13851v4 Announce Type: replace-cross  Abstract: Formal specifications are crucial for building verifiable and dependable software systems, yet generating accurate and verifiable specifications for real-world C programs remains challenging. This paper presents an empirical evaluation of automated ACSL annotation generation strategies for C programs, comparing a rule-based Python script, Frama-C's RTE plugin, and three large language models (DeepSeek-V3.2, GPT-5.2, and OLMo 3.1 32B Instruct). The study focuses on one-shot annotation generation, assessing how these approaches perform when directly applied to verification tasks. Using a filtered subset of the CASP benchmark, we evaluate generated annotations through Frama-C's WP plugin with multiple SMT solvers, analyzing proof success rates, solver timeouts, and internal processing time. Our results show that rule-based approaches remain more reliable for verification success, while LLM-based methods exhibit more variable perfo
    
[^90]: 基于视觉语言模型的高效多样性输入选择方法用于深度神经网络改进

    A Highly Efficient Diversity-based Input Selection for DNN Improvement Using VLMs

    [https://arxiv.org/abs/2601.08024](https://arxiv.org/abs/2601.08024)

    本文提出基于视觉语言模型的概念多样性（CBD）度量，以高效方式实现图像输入的多样性选择，与几何多样性（GD）强相关但计算成本极低，从而提升DNN微调的实用性和可扩展性。

    

    arXiv:2601.08024v2 公告类型：替换-交叉 摘要：通过微调来维持或提升深度神经网络（DNN）的性能需要对新增收集的输入进行标注，这一过程通常成本高昂且耗时。为缓解此问题，近年来开发了输入选择方法，旨在识别小而信息量大的子集用于标注。基于多样性的选择是实现该目标最有效的方法之一。然而，这类方法通常计算密集，且对大规模输入集缺乏可扩展性，限制了其实际应用。为应对这一挑战，我们引入了基于概念多样性（CBD），一种新颖且高效的图像输入多样性度量，利用视觉语言模型（VLMs）。我们的结果表明，CBD与已建立的多样性度量——几何多样性（GD）展现出强相关性，同时仅需其计算时间的一小部分。基于此发现，我们...

    arXiv:2601.08024v2 Announce Type: replace-cross  Abstract: Maintaining or improving the performance of Deep Neural Networks (DNNs) through fine-tuning requires labeling newly collected inputs, a process that is often costly and time-consuming. To alleviate this problem, input selection approaches have been developed in recent years to identify small, yet highly informative subsets for labeling. Diversity-based selection is one of the most effective approaches for this purpose. However, they are often computationally intensive and lack scalability for large input sets, limiting their practical applicability. To address this challenge, we introduce Concept-Based Diversity (CBD), a novel and highly efficient diversity metric for image inputs that leverages Vision-Language Models (VLMs). Our results show that CBD exhibits a strong correlation with Geometric Diversity (GD), an established diversity metric, while requiring only a fraction of its computation time. Building on this finding, we
    
[^91]: 专业化智能体能否帮助代码验证器？基于执行结果的多智能体代码验证再评估

    Do Specialist Agents Help Code Verifiers? An Execution-Grounded Re-Evaluation of Multi-Agent Code Verification

    [https://arxiv.org/abs/2511.16708](https://arxiv.org/abs/2511.16708)

    基于真实测试执行标签的再评估表明，多智能体专业化代码验证器的缺陷检测能力仅相当于随机猜测，而单个 LLM 评判器反而能有效区分通过与未通过测试的代码补丁。

    

    多智能体代码验证器将代码审查拆分为专业化智能体（正确性、安全性、性能、风格），并合并它们的判定结果，其前提是专业化智能体能够捕获不同的缺陷。我们在来自实际运行测试的标签上检验了这一前提。该基准包含 164 对 HumanEvalFix 有缺陷/已修复的函数对，以及来自两个公开智能体的 300 个 SWE-bench Verified 补丁（每个补丁均由官方测试框架标注），外加针对相同任务的 150 个已合并的人工修复。CodeX-Verify 这一基于规则的四智能体验证器表现仅相当于随机猜测：在 HumanEvalFix 上 ROC-AUC 仅为 0.50——在 97.0% 的函数对中，它给有缺陷的函数和已修复的函数打出相同的分数；当仅评估补丁自身引入的问题时，它在两个智能体的 SWE-bench 补丁上分别得到 0.53 和 0.54 的 AUC。Semgrep 和 Bandit 的表现同样处于随机水平。而单个 LLM 评判器则能有效区分通过与未通过测试的 SWE-bench 补丁（Claude Sonnet 5.5 的 AUC 为 0.89，Haiku 5.5 为 0.83），其评判理由经常引用上游修复的内容……（注：原始摘要在此处被截断）

    arXiv:2511.16708v4 Announce Type: replace-cross  Abstract: Multi-agent code verifiers split review into specialist agents (correctness, security, performance, style) and combine their verdicts, on the premise that specialists catch different defects. We test that premise on labels that come from running tests. The benchmark has 164 HumanEvalFix buggy/fixed function pairs and 300 SWE-bench Verified patches from two public agents, each labeled by the official harness, plus the 150 merged human fixes for the same tasks. CodeX-Verify, a fouragent rule-based verifier, is at chance: ROC-AUC 0.50 on HumanEvalFix, where it gives the buggy and the fixed function the same score in 97.0% of pairs, and 0.53 and 0.54 on each agent's SWE-bench patches when it scores only the issues a patch introduces. Semgrep and Bandit are also at chance. A single LLM judge separates passing from failing SWE-bench patches (AUC 0.89 for Claude Sonnet 5.5, 0.83 for Haiku 5.5). Its reasons often cite the upstream fix,
    
[^92]: BugScope：像人类一样学习查找漏洞

    BugScope: Learn to Find Bugs Like Human

    [https://arxiv.org/abs/2507.15671](https://arxiv.org/abs/2507.15671)

    BugScope 是一个模拟人类审计员学习漏洞模式方式的三步审计框架（种子识别、上下文检索、漏洞检测），通过分析真实漏洞报告提炼可复用准则来对齐 LLM，在 33 个真实开源漏洞上取得 F1=0.87，超越 Claude Code 等工业工具。

    

    软件审计在代码快速生成的时代是一项日益关键的任务。尽管基于大语言模型（LLM）的审计工具已展现出强大的潜力，但其有效性仍受限于与高度复杂、领域特定的漏洞检测任务之间的不匹配。在本工作中，我们提出了 BugScope，一个模拟人类审计员从代表性示例中学习特定漏洞模式、并在代码审计中应用这些知识的框架。BugScope 将审计过程结构化为三个步骤：种子识别、上下文检索和漏洞检测，并通过分析真实的漏洞报告和变异示例，对 LLM 在每个步骤上进行对齐，从中提炼出简洁且可复用的指导准则。在一个由来自 21 个广泛使用的开源项目的 33 个真实漏洞组成的精选数据集上，BugScope 实现了 86.05% 的精确率和 87.88% 的召回率，对应的 F1 分数为 0.87。相比之下，领先的工业工具（如使用 Claude Opus 4.6 的 Claude Code）……

    arXiv:2507.15671v3 Announce Type: replace  Abstract: Software auditing is an increasingly critical task in the era of rapid code generation. While LLM-based auditors have demonstrated strong potential, their effectiveness remains limited by misalignment with the highly complex, domain-specific nature of bug detection. In this work, we introduce BugScope, a framework that mirrors how human auditors learn specific bug patterns from representative examples and apply this knowledge during code auditing. BugScope structures auditing into three steps: seed identification, context retrieval, and bug detection, and aligns LLMs to each step by analyzing real bug reports and mutated examples, and distilling concise, reusable guidelines. On a curated dataset of 33 real-world bugs from 21 widely used open-source projects, BugScope achieves 86.05\% precision and 87.88\% recall, corresponding to an F1 score of 0.87. By comparison, leading industrial tools such as Claude Code (with Claude Opus 4.6) a
    

