# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Separating Deterministic and Probabilistic Tool Calls: Enforced Controls for Agentic Systems in Model-Risk-Regulated Environments](https://arxiv.org/abs/2612.45209) | 该论文提出一种将模型的概率性输出与受监管的确定性执行相分离的智能体架构，通过D/E/P工具调用分类、哈希固定工具与污点追踪网关强制执行验证，使受监管环境下智能体的全部决策记录可无需模型调用而完全重放。 |
| [^2] | [Mostly Stable: On the Health and Evolution of the 28 Year Old R Ecosystem](https://arxiv.org/abs/2612.45205) | 本文首次对CRAN上28年间所有R包的演进进行了大规模语义分析，通过数据流、调用流和控制流图及元数据评估了R生态系统的健康性与可持续性。 |
| [^3] | [Do We Need All the Logs? Trace-Guided Pruning for Scalable Microservice Root Cause Analysis](https://arxiv.org/abs/2612.45127) | 提出一种无需训练、基于分布式追踪的轻量级日志过滤器，可在保留95.5%根因服务的同时剪除约一半日志，使下游因果搜索提速约44%且不损失诊断精度。 |
| [^4] | [FlashCodeReview: Efficient Agentic Code Review with Breadth-First Reasoning](https://arxiv.org/abs/2612.45092) | FlashCodeReview提出了一种基于广度优先推理的高效代码审查系统，通过在推理前将相关变更与依赖项汇聚到共享上下文，并由通用智能体与场景智能体并行互补审查，显著降低token消耗和时间开销。 |
| [^5] | [A Framework for Assessing Agentic Software Development Environments](https://arxiv.org/abs/2612.44951) | 本文提出了一个基于环境必须具体化的四类知识及其成熟度等级的框架来评估生成式AI软件开发环境，并发现截至2026年10月，现有方法和案例均未超过其定义的0-3级量表中的2级，指出了能够指导和核查智能体执行的知识这一关键缺失。 |
| [^6] | [Directing an AI Agent to Verify Deployed C: A Case Study on GNU Gzip in Isabelle/HOL](https://arxiv.org/abs/2612.44904) | 这篇论文展示了一个AI编程智能体在人类仅提供416条简短消息的指导下，于六周内在Isabelle/HOL中完成了对GNU Gzip压缩器与解压缩器C代码（72,444行）的完整形式化验证，证明了压缩可正确还原、解压在有效与无效输入下均能终止且无未定义行为，并适用于五种体系结构。 |
| [^7] | [Understanding and Improving the Reliability of Completion Claims in Agentic Program Repair](https://arxiv.org/abs/2612.44815) | 该论文提出一个携带证据的评估框架，将补丁与完成声明配对并显式分离报告决策与支持证据，从而衡量并提升智能体程序修复中“成功声明”的可信度。 |
| [^8] | [Repeated and Misapplied Human Approvals of Tool Calls: A Study of Twelve LLM Agent Frameworks](https://arxiv.org/abs/2612.44732) | 研究测试了十二个主流LLM代理框架，发现其中九个在默认配置下无法正确处理重复的人工审批，会导致已批准操作被重复执行或执行用户未批准的其他操作。 |
| [^9] | [K\'iL\'in: An Open Framework for Private AI Assistants](https://arxiv.org/abs/2612.44695) | K'iL'in是一个可完全离线运行的开源框架，让研究人员能够构建保护数据隐私、支持可追溯性和可重复性的私人AI科研助手，并可通过JSON配置和Python插件工具灵活适配不同科学任务。 |
| [^10] | [Where Should This Agent Go? Path-Directed Testing for LLM Agent Execution](https://arxiv.org/abs/2612.44623) | AgentGo是首个针对遵循指令的LLM智能体的路径导向测试框架，它将目标路径建模为有序分支决策序列并用Z3求解合成用户提示词，再通过ACFG轨迹对齐与三裁判判定器来验证智能体是否准确遵循指定路径并区分各类失败原因。 |
| [^11] | [webProgramBench: Can Coding Agents Reconstruct Live Applications from Scratch via Black-Box Interaction?](https://arxiv.org/abs/2612.44359) | 该论文提出 webProgramBench，首个基于执行的基准，要求编程智能体在无法访问源代码的情况下，通过黑盒交互主动探索真实运行的应用并从零重建出可部署的实现，从而克服现有基准中视觉相似性等评估方式易被捷径方案规避的问题。 |
| [^12] | [Human-LLM Boundaries in Business Application Generation: How LLMs Fill Decisions the Specification Leaves Open](https://arxiv.org/abs/2612.44328) | LLM生成的业务应用失败源于规范中未明确呈现的业务决策，而只要向模型呈现人类所有者的实际选择即可完全恢复意图适配性，传递方式的不同则主要只影响令牌消耗。 |
| [^13] | [Overview of the FinReason Cup 2026 Task 3: Financial Audit Verification](https://arxiv.org/abs/2612.44260) | 本文介绍 FinReason Cup 2026 任务三财务审计验证基准，23 支队伍需在无规则标签情况下从 XBRL 申报文件中恢复并推算财务数值，Polymanes 与 FinVeritas 以 97.79% 准确率并列第一，分析还发现基准的有效规模远小于名义规模。 |
| [^14] | [RESIST: Compiler-Assisted Crash-Consistency Enforcement for Self-Improving Storage Systems](https://arxiv.org/abs/2612.43961) | RESIST是一个面向自改进存储系统的崩溃一致性框架，通过编译器类型检查与轻量级运行时检查在每轮代码迭代中强制执行崩溃一致性，解决了标准测试难以发现、长期残留的崩溃一致性缺陷问题。 |
| [^15] | [Do LLM Vulnerability Detection Agents Respond to Retrieved Evidence? A Counterfactual Audit with TrustLens](https://arxiv.org/abs/2612.43901) | 论文提出TrustLens反事实审计框架，通过对比漏洞/修补程序对检验LLM漏洞检测代理的判定是否真正响应其读取到的真实缺陷，发现多数系统在短预算协议下毫无响应，仅Claude Opus 5.5等少数模型在扩展协议下表现出可检测的响应。 |
| [^16] | [Good Enough Decisions Over Optimal Software Release Planning Decisions in Digital Health](https://arxiv.org/abs/2612.43854) | 通过与数字健康公司 Curatio 的12个月纵向案例研究，论文提出结合应用商店数据挖掘与双目标优化的数据驱动发布规划方法，其推荐方案在实际发布中捕获了80%的预测复用价值，并识别出四种反复出现的“发布陷阱”。 |
| [^17] | [Automated Image Usage to Enhance Issue Reports](https://arxiv.org/abs/2612.43826) | 本研究开发并验证了首个自动化工具ImageR，利用微调BERT等机器学习模型预测错误报告是否需要图像并推荐合适的图像类型，F1分数达0.77，75%的开发人员认为其建议具有实际价值。 |
| [^18] | [AlgoEng: Can LLM Agents Speed Up Published Algorithm Implementations?](https://arxiv.org/abs/2612.43668) | 该论文提出基于51篇研究论文及其作者实现构建的AlgoEng基准，首次揭示LLM智能体能够显著加速专家精心优化过的算法实现——在51项任务中的42项上，领先模型实现了2倍或以上的几何平均加速。 |
| [^19] | [Can Submitted Code Tell Whether Its Author Can Explain It? Scores, Similarity and AI Style in Two Programming Courses](https://arxiv.org/abs/2612.43630) | 通过对两门编程课程近600场考试、约400名学生的研究，发现代码提交分数并不能预测学生解释自己代码的能力，传统抄袭检测信号在AI时代也几乎消失，表明能运行的代码已不再是理解能力的可靠证据。 |
| [^20] | [0xReviewer: Invocation-Grounded Review of Claim Execution Mismatch](https://arxiv.org/abs/2612.43479) | 提出 0xReviewer 智能体，通过静态验证声明中宣称的依赖是否真正在代码中被调用来检测“声明执行失配”（CEM），在 144 条基准声明上达到 0.970 宏 F1 且零误报失配。 |
| [^21] | [Delivery Guarantees as a System Property: A Crash-Conformance Study of Transactional Outbox and Inbox Libraries for Microservices](https://arxiv.org/abs/2612.43464) | 本文通过随机崩溃注入与外部判定器的实验一致性研究，对五个平台上的13个事务性发件箱/收件箱库进行测试，揭示了其宣称的至少一次/恰好一次投递保证在崩溃场景下并不总是成立，从而将投递保证确立为需要跨应用、库、数据库和消息代理整体验证的系统属性。 |
| [^22] | [Sci-Universe: Scaling Verifiable Scientific Environments via Trajectory Rewinding](https://arxiv.org/abs/2612.43389) | 该论文提出Sci-Universe三阶段框架，通过从真实研究会话记录中忠实回放轨迹，构建可确定性验证的科学智能体环境，弥补了计算科学领域缺乏可验证测试环境的空白。 |
| [^23] | [FACET: Leveraging Bidirectional Program Slicing and LLMs for Vulnerability Detection](https://arxiv.org/abs/2612.43345) | FACET 通过双向程序切片显式建模跨位置的依赖关系——后向切片捕获程序状态的来源与前置条件，前向切片捕获下游影响与传播，并利用微调的 LLM 编码两类切片、以交叉注意力融合其表示，从而有效提升 C/C++ 漏洞检测的准确率。 |
| [^24] | [Rethinking Commit Decomposition Evaluation: Realistic and Scalable Benchmarks](https://arxiv.org/abs/2612.43322) | 该论文针对现有提交分解评估基准不真实或难以扩展的问题，提出了两个互补资源：基于Linux内核维护者审查的350个真实案例基准 LKP-Untangle（含开发者验证的行级真值）和104万案例规模的合成数据集 LKP-Synth。 |
| [^25] | [A Syntactically Oriented Method for Consistency Checking of EDTL Requirement Collections](https://arxiv.org/abs/2612.43303) | 本文提出了一种基于 EDTL 更新形式语义的面向语法一致性检查方法，通过基于触发蕴含的七个分析性不一致条件评估成对需求一致性，无需目标系统显式模型即可实现自动化检查。 |
| [^26] | [SMCCL: Multi-Rank NCCL on a Single GPU](https://arxiv.org/abs/2612.43155) | SMCCL通过为每个秩分配一组SM并用主机垫片替换NCCL的传输层，在单GPU上原封不动地运行NCCL的算法、原语和协议，从而无需多GPU即可忠实地测试分布式GPU通信代码。 |
| [^27] | [Points-to Analysis of Kotlin Coroutines for Taint Analysis of R8-Optimized Android Apps](https://arxiv.org/abs/2612.43130) | 本文提出一种上下文敏感的指针分析方法，通过预分析代码转换等四个组件，解决了Kotlin协程运行时共享对象合并、编译器生成方法消耗上下文以及R8合并lambda类所导致的精度与可扩展性问题，从而支持对R8优化Android应用的静态污点分析。 |
| [^28] | [How Far Can Agents' Journals and Retrospectives Be Trusted? An Empirical Study of Control Incidents in Production LLM-Powered Agents](https://arxiv.org/abs/2612.43023) | 该研究将LLM智能体自写的日志与回顾记录同系统日志逐一核对，发现这些记录并不可完全信赖：50个抽样事件中仅21个被完全确认、8个与日志矛盾，且控制措施更多表现为失效（57次）而非被绕过（8次）。 |
| [^29] | [Is It the Edit or the Rerun? Decomposing Recorded Repairs in Reflective Prompt Optimization](https://arxiv.org/abs/2612.42874) | 该研究提出一种分解框架，将反思性提示优化中的“修复”效应拆分为重跑噪声、接受选择、非目标改进和目标修复，发现至少 45% 的编辑增益仅靠重跑未编辑程序即可重现，揭示了大量记录的修复其实是运行间波动而非编辑本身的作用。 |
| [^30] | [EVOTEST: Self-Evolving Agent for Test Suite Generation with Repository Context](https://arxiv.org/abs/2612.42872) | 提出EVOTEST自进化智能体，通过仓库结构抽象、覆盖引导反馈和经验记忆三大机制，将测试套件生成构建为持续闭环的探索过程，解决了LLM测试生成中的结构性盲区与反馈粗糙问题。 |
| [^31] | [Towards Cutting Down on False Negatives with Agentic Threat Modeling](https://arxiv.org/abs/2612.42759) | 本文首次通过实证评估研究“LLM即裁判”在挖掘威胁建模漏报方面的作用，发现LLM能生成独特且有效的威胁（约三分之一较为泛化），LLM-as-a-judge方案生成的威胁更少但描述更冗长，且现有语义距离模型均无法替代人工评估来比较威胁。 |
| [^32] | [Code Reading Among Students With ADHD Symptoms: An Exploratory Eye-Tracking Study](https://arxiv.org/abs/2612.42704) | 本研究通过60名计算机专业学生的眼动追踪实验，首次探索了ADHD症状与代码阅读行为的关系，发现两组在任务表现上无一致差异，但ADHD筛查阳性学生对异常处理和返回语句等代码结构的视觉关注度较低、注视更集中。 |
| [^33] | [Identifier Naming in Computing Education: Students' Experiences and Practices](https://arxiv.org/abs/2612.42676) | 通过对110名修读编程课程的本硕学生的混合方法调查，本研究首次系统揭示了计算教育中标识符命名的教学与学生实践现状：教师普遍强调命名规范但很少提供命名质量反馈，学生则主要依赖周围代码来解读不清晰的命名。 |
| [^34] | [Making Opaque AI Systems Auditable through Synthesized Surrogate Programs](https://arxiv.org/abs/2612.42552) | 该论文提出AI2Code框架，通过激活引导的模糊测试和双向差异测试，将灰盒AI系统的可观察行为合成为可执行的代理程序，从而让不透明的AI决策系统变得可审计、可检查和可修改。 |
| [^35] | [From Requirements to Evidence: A Vision for Traceability and Provenance in Quantum Software](https://arxiv.org/abs/2612.42466) | 本文提出“量子软件追溯链”这一概念模型，通过八层工件和四类链接将量子软件的需求与证据连接起来，以应对量子软件生命周期中可追溯性与来源追踪的新挑战。 |
| [^36] | [Teaching Coding Agents Engineering Judgment](https://arxiv.org/abs/2612.42393) | 该论文通过在由真实工程失败案例和专家评分细则构成的数据集上对 GLM-5.3 进行强化学习后训练，成功将编码智能体的工程判断力转化为可训练的能力，使 sudo L7 基准上的 pass@1 从 14.4% 提升至 30.3%。 |
| [^37] | [LLM-Based High-Precision Detection of Vulnerable Method APIs in Third-Party Libraries](https://arxiv.org/abs/2612.42349) | 该论文通过对184个库中627个易受攻击方法API的实证研究，揭示了现有VM规范因过度近似或近似不足而不准确的问题，并利用大语言模型实现了第三方库中易受攻击方法API的高精度检测。 |
| [^38] | [Definition of Quantum Microservices: API Contracts, Reference Architecture, and Cloud Deployment for Hybrid Quantum-Classical Computing](https://arxiv.org/abs/2612.42322) | 本报告将量子能力工程化为可复用、可互操作的量子微服务，提出了包括API契约、参考架构和云部署在内的完整工程模型，以支撑混合量子-经典计算在面向服务系统中的集成。 |
| [^39] | [Merged, but Maintained? Refactoring and Code Quality in Agent-Authored Pull Requests](https://arxiv.org/abs/2612.42292) | 该研究分析了约 500 万个 GitHub PR，发现编程 Agent 的重构频率和多样性低于人类，且其合并的 PR 中代码坏味更为普遍。 |
| [^40] | [Beyond Left-to-Right: An Empirical Study of Diffusion Large Language Models for Code Comprehension](https://arxiv.org/abs/2612.42245) | 本文首次系统性地实证研究了扩散大语言模型在代码理解任务上的表现，发现其在代码摘要和提交信息生成任务上显著优于自回归模型（BLEU相对提升19.7%-40.8%，ROUGE-L相对提升30.6%-46.8%），且在少量去噪步骤下可实现超越自回归基线的token吞吐量。 |
| [^41] | [How Often and How Early Are Specifications Revised in Spec-Driven Development?](https://arxiv.org/abs/2612.42209) | 本研究基于SpecMine数据集开展实证分析，发现约29.7%的规范驱动开发中的规范会经历多次提交修订，并揭示了不同SDD工具在规范修订频率及首次修订时机上的差异。 |
| [^42] | [State Independence in Web API Testing: Patterns and Implications for LLM-Based Test Generation](https://arxiv.org/abs/2612.42172) | 该论文通过对 62 个开源 Web API 应用的实证研究，利用 LLM 辅助、人在回路框架识别 API 集成测试并分类持久状态管理模式（准确率高达 99.7%），揭示了开发人员实现状态独立性的实践模式及其对基于 LLM 的测试生成的启示。 |
| [^43] | [LLMUS-TGen: LLM-Assisted Abstract Test Case Generationfrom User Stories via Use-Case and CFG Modeling](https://arxiv.org/abs/2612.42062) | 该论文提出LLMUS-TGen，一种通过LLM构建用例并结合控制流图（CFG）确定性建模的三阶段方法，从用户故事中生成业务流程覆盖完整、行为一致且符合需求的抽象测试用例，克服了LLM直接生成测试的缺陷。 |
| [^44] | [GlitchGuard: Physics-Grounded Visual Property Testing for Video Games](https://arxiv.org/abs/2612.42033) | GlitchGuard提出了一种基于物理的视觉属性测试技术，通过将32个通用物理属性和120个游戏特定属性编码为视觉预言机来增强视觉语言模型的提示，从而自动检测视频游戏中看似合理但违背物理规律的视觉缺陷。 |
| [^45] | [From Self-Assessment to Reference Guidance: Test Input Prioritization for DNNs with Foundation Models](https://arxiv.org/abs/2612.41989) | 提出ReMaP方法，引入预训练基础模型作为参考指导来弥补被测深度神经网络自我评估中的盲点，从而更准确地优先排序可能引发故障的测试输入。 |
| [^46] | [AutoSE: A Local-First Software Engineering Agent for Small Open-Weight Models](https://arxiv.org/abs/2612.41927) | AutoSE 是一个开源的本地优先软件工程智能体工具，能够自动发现本地模型运行时、按实际上下文窗口进行预算管理、将任务路由到深度匹配的工作流，并严格验证任务完成情况，从而使小型开放权重模型能在本地硬件上可靠地解决真实代码仓库问题。 |
| [^47] | [Who Verifies the Agent? Agent Work Recorded as Human Inflates the Measured Effects of Coding-Agent Adoption](https://arxiv.org/abs/2612.41889) | 编码智能体的工作常通过人类账户被记录，仅排除机器人账户会使智能体采用效应的测量结果被夸大高达57%，且在智能体与人类的比较中还会产生相反方向的偏差。 |
| [^48] | [Agreeing to Disagree: A Case Study of Bug Resolution Misalignments in Minecraft](https://arxiv.org/abs/2612.41781) | 该论文通过对Minecraft中7,962份Bug报告与3,972条玩家反馈帖子的实证案例研究，首次提出“处理意图矩阵”框架，用以刻画开发者Bug处理决策与玩家期望之间的“处理错位”现象。 |
| [^49] | [Solo or Spawn: Do Coding Agents Delegate When It Pays Off?](https://arxiv.org/abs/2612.41716) | 论文提出了评估编程智能体委派决策的小型基准 SoS，实验发现多个编程系统虽能完成全部 CI 修复任务，却往往不会主动选择可将时间或模型成本降低一半以上的委派策略。 |
| [^50] | [Intent Debt Paid, Cognitive Debt Remains: An Empirical Study of Developer Understanding and Intent Traceability in Pre-Coding Review for LLM Coding Agents](https://arxiv.org/abs/2612.41683) | 这项针对 24 名开发者的实证研究表明，编码前对 LLM 编码智能体任务描述进行与源代码关联的评审能有效偿还“意图债”（72 项约束中 70 项被完整陈述，理解准确率从 51.4% 升至 83.3%），但开发者仍会误解已明确写出的需求，即“认知债”依然存在。 |
| [^51] | [Agent as a Bench: What Do AI-Generated Tests Contribute to Evaluation?](https://arxiv.org/abs/2612.41635) | 该论文提出了一种衡量智能体生成测试相对完整基准套件增值的评估协议，并通过HumanEval和MBPP+上的实验证明：AI生成的测试能以更少的输入暴露完整测试套件遗漏的程序错误，而精简的测试套件则可能漏掉完整套件本可捕获的错误。 |
| [^52] | [Security of Subagent Delegation in Coding Agents: Risk Depends on the Model and the Attack](https://arxiv.org/abs/2612.41615) | 该大规模实验（每模型上万次运行）表明，编码智能体委托子智能体的安全风险并非一概增加，而是取决于所用模型与攻击方式——项目指令文件类攻击在委托下更容易得手（尤其在 Qwen4 上），而文档中隐藏请求的攻击反而被削弱，且当主智能体能够自行工作时委托带来的风险增加大多消失。 |
| [^53] | [A Reliable Reading of LLMs' Internal Representation of Code Correctness](https://arxiv.org/abs/2612.41589) | 提出贝叶斯线性人工断层扫描，通过对各层探测得分进行贝叶斯建模并用贝叶斯模型平均融合所有层，实现了对LLM代码正确性表征更可靠且能量化不确定性的读取。 |
| [^54] | [Bounding the expected number of faults revealed by further testing effort: likelihood-based enclosures for an NHPP reliability growth model](https://arxiv.org/abs/2612.41581) | 该论文提出一种基于似然的区间包络方法，通过分裂似然置信集、区间分支定界、似然检验与单调性收缩，为NHPP可靠性增长模型中进一步测试将揭示的期望故障数提供在有限计算时间内仍严格有效的上下界。 |
| [^55] | [What Counts as a Match in Vulnerability Detection? A Dataset with Fine-Grained Annotations Linking Root-Cause Lines to Weakness Types](https://arxiv.org/abs/2612.41467) | 该论文提出了DiagVul数据集，通过多智能体框架对14万余个C/C++函数进行细粒度标注，将漏洞根因代码行与CWE弱点类型相关联，从而超越传统的标签级评估，更精确地衡量大语言模型在漏洞诊断方面的真实能力。 |
| [^56] | [3DGameAgentBench: Evaluating Coding Agents under Changing Game Requirements](https://arxiv.org/abs/2612.41291) | 该论文提出3DGameAgentBench基准，追踪65款3D游戏经历529个需求演变的过程，发现仅测试最终需求会遗漏功能退化——在通过全部最终轮测试的53个构建中有25个未能通过早期需求测试，从而为评估编程智能体应对需求变化的能力建立了新标准。 |
| [^57] | [TScert: Foundational Type-Safety Verification for Strict TypeScript](https://arxiv.org/abs/2612.39996) | 提出了TScert，一个由Lean 4中机械化操作语义和健全性证明支撑的严格TypeScript基础性验证器，通过将不可信的提议合成与已证明的检查相分离，其核心定理（零sorry、零公理）保证被接受的验证单元是类型安全的，弥补了TypeScript类型系统有意保留的不健全之处。 |
| [^58] | [DiffScope: Differential Testing of Overeager Behavior in Coding-Agent Harnesses](https://arxiv.org/abs/2612.39844) | DiffScope 首次将编码智能体执行框架作为被测单元，通过 50 个诱饵场景在固定模型下进行差分测试，并以容器和系统调用边界观察到的实际效果判定越权行为，从而系统化地检测智能体的过度急切行为。 |
| [^59] | [Recovering documented subsystem boundaries from flattened Simulink models: A benchmark of architectural granularity and resolution transfer](https://arxiv.org/abs/2612.36296) | 该论文通过预注册的基准测试评估自动分区算法从扁平化Simulink模型中恢复文档化子系统边界的可靠性，发现整模块块移动虽优于未调优的单组件移动，但未达到复制标准且落后于调优后的精确模块度方法。 |
| [^60] | [From Imagining Questions to Imagining Tools: Building Executable World Models for Simulation Question Answering](https://arxiv.org/abs/2612.35255) | 该论文提出通过“问题想象”预测工具需求、“工具想象”扩展智能体计算能力来构建可执行的世界模型，实验表明选择开发中最常被需要的工具能在所有模型与环境组合中取得最高的仿真问答准确率。 |
| [^61] | [Change Impact Analysis for Machine Learning Models at Scale](https://arxiv.org/abs/2612.33523) | 该论文提出了一个面向机器学习模型的变更影响分析框架，能够识别并区分评估配置因素与模型本身的变更，从而解决测量差异的归因问题。 |
| [^62] | [CryptoCTBench: Can LLMs Write Correct, Constant-Time Cryptography? Evidence from ML-KEM and Ascon](https://arxiv.org/abs/2612.33042) | 该论文提出 CryptoCTBench 基准，对 13 个大语言模型生成的 ML-KEM 与 Ascon 密码实现进行系统评估，发现旗舰模型大多能写出通过标准测试的正确代码，但这些正确代码往往并非恒定时间安全，存在侧信道泄露风险。 |
| [^63] | [MLIRQ: An Extensible Compiler Infrastructure for Quantum Computing](https://arxiv.org/abs/2612.28337) | MLIRQ是一个基于MLIR的可扩展量子编译器基础设施，通过表示注册表、设备配置文件和可执行契约检查，实现了对映射量子电路的设备感知精确指令重排序优化，并通过布局感知等价性验证。 |
| [^64] | [ACES: Specializing Query Engines with AI Agents under Assumption Contracts](https://arxiv.org/abs/2612.26905) | ACES是首个采用“假设即规范”范式的AI智能体系统，通过将用户允许的假设显式声明为机器可检查的特化契约，并结合精化验证与见证引导优化，防止查询引擎特化中的过度特化并缓解特化不足。 |
| [^65] | [HER-Bench: Can Agents Build and Evolve a Research Agent Harness?](https://arxiv.org/abs/2612.09903) | HER-Bench是一个包含164个任务（源自37篇ICLR 2025论文）的基准，用于评估LLM智能体能否从零构建并多轮迭代演化驱动另一智能体完成文献综述、假设生成、实验和论文写作等研究任务的执行框架。 |
| [^66] | [Codit-Bench - Can Large Language Models Find Bugs in Code Auditing?](https://arxiv.org/abs/2612.01110) | 本文提出 Codit-Bench 基准，将真实 GitHub issue 与 pull request 自动转化为漏洞发现任务，对 11 个大语言模型的评估表明其发现未知漏洞的通过率仅 12%–48%，比漏洞修复能力低 48–50 个百分点，揭示了 LLM 在代码审计中“找漏洞”能力的严重不足。 |
| [^67] | [Trace2Eval: Contextualized Evaluation of Coding Agents from Real-World Traces](https://arxiv.org/abs/2611.06506) | 提出了Trace2Eval，一个可动态更新的流水线，通过多智能体重建系统从真实世界的交互轨迹中恢复用户查询、工作区状态和执行环境，从而对编码智能体在真实用户工作流程中的产出质量进行情境化、持续更新的评估。 |
| [^68] | [Keeping Fuzzers on Duty: Repairing Fuzzing Build Breakages in Continuous Open-Source Fuzzing](https://arxiv.org/abs/2611.06358) | 提出 FuzzMedic，一个通过跨项目与基础设施构件的证据引导诊断、并在修复状态图上探索修复方案，从而自动修复 OSS-Fuzz 等持续开源模糊测试平台构建故障的自动化智能体。 |
| [^69] | [Harvesting SWE Benchmarks from Wild Vibe Coding Sessions](https://arxiv.org/abs/2611.02440) | 提出SessionFarmer自动化框架，可将真实"vibe coding"会话日志转化为自包含、可执行的软件工程基准任务，并据此构建了CropChat和CropEnterprise两个评测数据集。 |
| [^70] | [Trace2World: Reconstructing App Worlds from Real Interaction Traces for Scalable GUI Agent Training](https://arxiv.org/abs/2610.30792) | Trace2World通过将全局行为重建与环境实现分离，从真实交互轨迹构建忠实于真实应用行为的可执行GUI环境用于智能体训练，在十个应用的200个工作流上实现91.1%的端到端复现率，且基于来源的验证使真实设备上的训练增益保留率达94.0%。 |
| [^71] | [Poison Valleys: Diagnosing Path-Dependent Failure in LLM Code Repair](https://arxiv.org/abs/2610.21514) | 该论文提出“毒谷”诊断框架，通过向LLM代码修复的假设与计划中注入看似合理但错误的软件机制，首次量化揭示了上游错误概念的位置如何路径依赖性地决定下游代码失败——将错误概念从假设移至计划阶段会使失败率增加约29%至32%。 |
| [^72] | [ZonoGPT: Towards An Abstract Domain for Verifying Large GPT Models](https://arxiv.org/abs/2609.34457) | ZonoGPT提出了一种空间复杂度与网络深度无关的抽象域，通过结构化zonotope、生成元约简机制以及针对Attention、LayerNorm和GELU的保精度变换，实现了对大型GPT模型的高效形式化验证。 |
| [^73] | [Towards Certificate-Driven Software Porting: A Self-Improving Agentic Harness for Scientific Program Optimization](https://arxiv.org/abs/2609.34069) | 该论文提出证书驱动进化搜索（CDES），将失败候选方案中的教训转化为可强制执行的证书约束（通过拒绝、回溯与针对性修复），避免进化搜索重复相同错误，并在 Geant4 蒙特卡洛粒子模拟函数的 CPU 到 GPU 移植任务中验证了其有效性。 |
| [^74] | [What Does a Skill Actually Do? Estimands and Evaluation Validity for Tool and Skill Use in LLM Agents: A Critical Review](https://arxiv.org/abs/2609.33153) | 本文对大语言模型智能体中工具与技能使用的评估研究进行批判性综述，提出以处理对比、目标人群、结果、预算约束、汇总度量和识别假设六个维度刻画评估设计的分析框架，并证明常见的同任务配对运行设计在以触发为条件时无法识别技能调用的因果效应。 |
| [^75] | [Schr\"odinger's Code Repository: Have LLMs Learned SWE-bench or Memorized It?](https://arxiv.org/abs/2609.27891) | 论文提出SchrodingerRepo评估框架，将测试仓库视为评估时才动态实例化的潜变量，在保留可执行行为的同时抹除命名约定、文件布局等熟悉线索，从而揭示大语言模型在SWE-bench等仓库级基准上的高分可能源于对训练数据的记忆而非真正的仓库推理能力。 |
| [^76] | [Coding Agents Have Converged: Why the SWE-bench Leaderboard Can No Longer Order Its Top Entries, and What to Measure Instead](https://arxiv.org/abs/2609.17394) | 该研究通过审计 254 份 SWE-bench 提交记录发现，头部编码智能体的解决方案高度趋同且在统计上不可区分，而模型-脚手架组合对分数的影响（达 29.8 个百分点）远超头部条目之间的分数差距（仅 8.8 个百分点），因此现有排行榜已无法有效排序顶级系统。 |
| [^77] | [Fine-Tuning Large Language Models to Classify Pull Request-Issue Alignments: Going Beyond Prompting](https://arxiv.org/abs/2609.01087) | 本研究超越了简单的提示工程方法，通过微调GPT-4o及多种开源大语言模型来自动分类拉取请求与问题之间的对齐关系，并结合可解释性分析揭示了PR-问题各字段对模型预测的影响。 |
| [^78] | [Memorization Diagnostics for Code LLMs Should be Scale-Aware](https://arxiv.org/abs/2608.12771) | 本文指出传统记忆探测方法在大型代码模型上失效，并提出通过可逆数学变换将表示负载与记忆分离，以实现规模感知的记忆诊断。 |
| [^79] | [TraceCAD: Trace-Guided Repair for Agentic CAD Generation](https://arxiv.org/abs/2608.03062) | TraceCAD通过将需求、建模步骤、失败证据与修复结果链接为持久轨迹状态并配合可复用的技能记忆，实现对LLM生成的CAD程序的高效诊断与局部化修复，显著减少几何退化并大幅降低智能体调用开销。 |
| [^80] | [Don't Regenerate, Debug: A Domain-Specific Agent for Repairing Near-Miss Accelerator Kernels](https://arxiv.org/abs/2608.02712) | 该论文提出“调试而非重新生成”的范式转变，设计了一个领域专用调试智能体，用于修复那些能够编译运行但未通过数值验证的“差一点成功”加速器内核，从而将原本被丢弃的失败候选转化为可复用的知识。 |
| [^81] | [Coding Agents as Test-Suite Auditors: Finding What Official Suites Miss While Approaching What They Catch](https://arxiv.org/abs/2608.01715) | 该论文将现成的编程智能体与独立于官方评测器的认证链相结合来审计在线评测的官方测试套件，在 AtCoder 上从两万余份通过提交中认证出近六百份被官方套件漏掉的“通过但有缺陷”提交，并在无官方套件时自动补充对抗性测试。 |
| [^82] | [Stop Means Stop: Measuring and Repairing the Enforcement Gap in Agent-Framework Control Primitives](https://arxiv.org/abs/2607.14166) | 论文通过无模型探针首次系统测量发现，六个开源智能体框架的审批、取消和超时控制原语均存在执行缺口（如兄弟分支泄漏、重放双重执行、取消孤儿和超时僵尸），这些漏洞可被前沿模型自然触发，并提出了修复方案。 |
| [^83] | [Bayesian-Calibrated Detection of Hallucinated Package Imports in AI-Assisted Code](https://arxiv.org/abs/2606.13918) | 该论文为检测LLM生成代码中的幻觉包导入提出贝叶斯校准层，修正了此前基于PyPI元数据的错误结论，并将评估扩展至九个模型，达到0.958精确率和0.900召回率。 |
| [^84] | [SetupX: Can LLM Agents Learn from Past Failures in Functionality-Correct Code Repository Setup?](https://arxiv.org/abs/2605.26186) | SetupX是一个经验驱动的LLM智能体框架，通过结构化体验单元存储、LIFO快照支持的投机执行和“检察官-法官”验证协议，使智能体能够从过去的仓库搭建失败中学习，在100个仓库基准上实现了92%的通过率。 |
| [^85] | [A semantic mutation metric for metamorphic relation adequacy in scientific computing programs](https://arxiv.org/abs/2605.17437) | 该论文提出基于五个领域语义算子的语义变异分数（SMS）来度量科学计算程序蜕变关系的充分性，该指标在经典极限下退化为传统变异分数，并借助三层归因分类器将真正的语义故障与容差、分布外等干扰因素区分开来。 |
| [^86] | [AIRA: AI-Induced Risk Audit: A Structured Inspection Framework for AI-Generated Code](https://arxiv.org/abs/2604.17587) | 本文提出“奖励塑形失败假说”并设计了AIRA——一个包含15项确定性检查的结构化审计框架，用于检测AI生成代码中“静默失败”（保留功能表象却隐藏保障性缺陷）的失败不真实模式。 |
| [^87] | [Forecasting the Maintained Score from the OpenSSF Scorecard: A Study of GitHub Repositories Linked to PyPI Packages](https://arxiv.org/abs/2601.18344) | 该论文首次将OpenSSF Scorecard的维护分数预测构建为多变量时间序列任务，通过对3,220个与最核心PyPI库关联的GitHub仓库三年历史数据的分析，证明了预测开源项目未来维护状态的可行性。 |
| [^88] | [Investigating Metadata Practices for Repository and Donation Platform URLs in PyPI Libraries: An Empirical Study](https://arxiv.org/abs/2601.15139) | 本研究通过对PyPI作者和维护者的实证调查并结合基于LLaMA 3.3 70B的LLM主题建模流水线，系统揭示了开源库中仓库与捐赠URL元数据普遍存在的平台主导、链接过时和引用缺失等问题，并验证了该流水线的运行一致性与主题标签质量。 |
| [^89] | [Analyzing the Availability of Private Contact Channels for PyPI Libraries](https://arxiv.org/abs/2601.14034) | 本文对PyPI上75万多个Python库及其依赖链的私人联系渠道可用性进行了大规模实证分析，发现79.1%的库至少提供一个私人联系渠道，依赖链层面的覆盖率更高达97.7%，但同时识别出超过79.3万个无效电子邮件条目。 |
| [^90] | [CaveAgent: Transforming LLMs into Stateful Runtime Operators](https://arxiv.org/abs/2601.01569) | CaveAgent提出双流架构，将LLM从“文本生成器”转变为“有状态运行时算子”，以持久Python运行时作为状态核心，解决长周期任务中多轮依赖脆弱和上下文漂移的问题。 |
| [^91] | [LogAction: Consistent Cross-system Anomaly Detection through Logs via Active Domain Adaptation](https://arxiv.org/abs/2510.03288) | 本文提出基于主动域适应的日志异常检测模型LogAction，通过迁移学习利用成熟系统的标注数据缓解冷启动问题，并结合自由能与不确定性采样主动选择有价值的日志，从而实现跨系统的一致性异常检测。 |
| [^92] | [LLM-Driven Collaborative Model for Untangling Commits via Explicit and Implicit Dependency Reasoning](https://arxiv.org/abs/2507.16395) | 本文提出了ColaUntangle，一个由LLM驱动的多智能体协作咨询框架，通过专门处理显式依赖与隐式依赖的两个智能体以及迭代综合的审查者智能体，对代码变更间的两类依赖进行建模，从而实现纠缠提交的自动解耦。 |
| [^93] | [PGS: Effective LLM Code Refinement via Property-Oriented and Structurally Minimal Feedback](https://arxiv.org/abs/2506.18315) | 该论文提出PGS框架，将代码改进的焦点从测试用例生成转向反馈质量，通过属性验证提供语义指导并以结构最小化反馈降低认知负担，从而更有效地修复LLM生成代码中的错误。 |
| [^94] | [Large Language Models for Unit Testing: A Systematic Literature Review](https://arxiv.org/abs/2506.15227) | 本文首次对截至2025年3月大语言模型在单元测试中的应用进行了系统性文献综述，从单元测试任务和LLM两个视角对现有研究、开放挑战与未来机遇进行了分类梳理。 |

# 详细

[^1]: 分离确定性与概率性工具调用：模型风险受监管环境中智能体系统的强制控制

    Separating Deterministic and Probabilistic Tool Calls: Enforced Controls for Agentic Systems in Model-Risk-Regulated Environments

    [https://arxiv.org/abs/2612.45209](https://arxiv.org/abs/2612.45209)

    该论文提出一种将模型的概率性输出与受监管的确定性执行相分离的智能体架构，通过D/E/P工具调用分类、哈希固定工具与污点追踪网关强制执行验证，使受监管环境下智能体的全部决策记录可无需模型调用而完全重放。

    

    智能体框架让大型语言模型（LLM）能够编写、选择和执行代码，这使得一个概率性组件承担了受监管环境要求可复现且需经验证的工作。我们提出一种架构，其中模型从不执行受监管的确定性工作：模型仅提出由已注册工具标识符和受信任字段引用组成的计划，随后由代码检查该计划并运行经过批准、哈希固定的工具。工具调用被划分为确定性（D）、外部（E）或概率性（P）三类；P类输出携带污点标记，网关会拒绝将其传入受监管的参数，直到已注册的D类验证器将其清除。在一项探索性的60回合任务评估中，所提出的系统在20个回合中的17个与真值匹配，而两个基线均为20/20，且其全部17条决策记录均可无需模型调用即完成重放。在一项包含独立监控器的128回合变更控制研究中，32个回合中的12个出现了已批准内容或测试被更改的情况（摘要截断于此）。

    arXiv:2612.45209v1 Announce Type: cross  Abstract: Agent frameworks let large language models (LLMs) write, select and execute code, so a probabilistic component performs work that regulated settings require to be reproducible and validated. Weproposeanarchitectureinwhichthemodelneverperformsregulateddeterministic work: it proposes a plan of registered tool identifiers and references to trusted fields, and code checks the plan and runs approved, hash-pinned tools. Calls are classed deterministic (D), external (E) or probabilistic (P); P outputs carry taint that the gateway refuses to pass into regulated arguments until a registered D validator clears it. In an exploratory 60-episode task evaluation, the proposed system matched ground truth in 17 of 20 episodes against 20 of 20 for each of two baselines, and all 17 of its decision records replayed without a model call. In a 128-episode change-control study with an independent monitor, approved content or tests were changed in 12 of 32 e
    
[^2]: 基本稳定：关于拥有28年历史的R生态系统的健康与演进

    Mostly Stable: On the Health and Evolution of the 28 Year Old R Ecosystem

    [https://arxiv.org/abs/2612.45205](https://arxiv.org/abs/2612.45205)

    本文首次对CRAN上28年间所有R包的演进进行了大规模语义分析，通过数据流、调用流和控制流图及元数据评估了R生态系统的健康性与可持续性。

    

    数据分析是现代研究的重要组成部分，其背后由不断发展的语言、工具和库生态系统支撑，使各种背景的研究人员都能够分析数据并从中获取洞察。在这些生态系统中，R生态系统（尤其是其综合R档案网络CRAN）已成为数据研究中不可或缺且被广泛使用的系统，并形成了独特的软件包开发与维护文化，包括人工审查和严格的质量准入门槛。然而，R语言本身常因其特异的动态设计而受到批评，这种设计使其难以进行静态分析，同时可能危及依赖它的研究的可重复性、安全性和有效性。在本文中，我们首次对1998年1月至2026年4月期间CRAN上所有R包的演进进行了大规模语义分析，利用其数据流图、调用流图和控制流图以及元数据，从可持续性等角度评估该生态系统的健康状况。

    arXiv:2612.45205v1 Announce Type: new  Abstract: Data analysis is an important part of modern research, supported by growing ecosystems of languages, tools, and libraries that enable researchers of all backgrounds to analyze and derive insights from data. Among these, the R ecosystem, with its Comprehensive R Archive Network (CRAN) in particular, has emerged as an integral and frequently used system for data analysis, with a unique culture of package development and curation including human review and strict quality gates. Yet, R itself is often criticized for its idiosyncratic, dynamic design that makes it difficult to analyze, while potentially endangering the reproducibility, security, and validity of the research depending on it. In this paper, we present the first large-scale semantic analysis of the evolution of all R packages on CRAN from January 1998 to April 2026 using their data-, call-, and control-flow graphs together with metadata to assess its health in terms of sustainab
    
[^3]: 我们需要所有日志吗？面向可扩展微服务根因分析的追踪引导剪枝

    Do We Need All the Logs? Trace-Guided Pruning for Scalable Microservice Root Cause Analysis

    [https://arxiv.org/abs/2612.45127](https://arxiv.org/abs/2612.45127)

    提出一种无需训练、基于分布式追踪的轻量级日志过滤器，可在保留95.5%根因服务的同时剪除约一半日志，使下游因果搜索提速约44%且不损失诊断精度。

    

    微服务事故会产生大量日志，但并非所有收集到的日志都是诊断所必需的。现有的日志研究关注如何产生有用的日志，而我们则研究针对特定事故需要分析哪些服务的日志。我们提出一种轻量级、无需训练的过滤器，在日志解析之前利用分布式追踪来选择服务。五个追踪信号（其中两个具备传播感知能力）提名可疑服务，过滤器保留这些服务的日志以及它们直接运行时邻居的日志。在一个包含30个服务、1,339个故障案例的基准测试中，该过滤器移除了约一半的原始日志行和日志模板，同时在95.5%的案例中保留了至少一个已标注的根因服务。下游因果搜索的运行时间减少约44%，且诊断精度没有统计上可检测的损失。该过滤器的表现也优于保留相同数量服务的随机选择方法。

    arXiv:2612.45127v1 Announce Type: new  Abstract: Microservice incidents can generate large volumes of logs, but not all collected logs may be needed for diagnosis. While research on logging studies how to produce useful logs, we investigate which services' logs need to be analysed for a particular incident. We present a lightweight, training-free filter that uses distributed traces to select services before log parsing. Five trace signals, two of them propagation-aware, nominate suspicious services, and the filter retains their logs together with those of their immediate runtime neighbours. On 1,339 failure cases in a 30-service benchmark, the filter removes approximately half of the raw log lines and log templates while retaining at least one labelled root-cause service in 95.5% of cases. Downstream causal-search runtime decreases by approximately 44%, with no statistically detectable loss of diagnostic accuracy. The filter also outperforms random selection retaining the same number o
    
[^4]: FlashCodeReview：基于广度优先推理的高效智能代码审查

    FlashCodeReview: Efficient Agentic Code Review with Breadth-First Reasoning

    [https://arxiv.org/abs/2612.45092](https://arxiv.org/abs/2612.45092)

    FlashCodeReview提出了一种基于广度优先推理的高效代码审查系统，通过在推理前将相关变更与依赖项汇聚到共享上下文，并由通用智能体与场景智能体并行互补审查，显著降低token消耗和时间开销。

    

    代码审查对于确保软件质量至关重要，但通常会产生大量的token消耗和时间开销。大多数代码审查智能体遵循代码生成中常用的深度优先推理范式，即通过连续的生成步骤逐步构建代码。然而，代码审查处理的是固定的代码变更，需要智能体以广度优先的方式收集和检查相关代码及依赖项中的证据。为此，我们提出了FlashCodeReview，一个基于广度优先推理构建的高效代码审查系统。对于每组功能相关的变更，FlashCodeReview在推理开始之前将变更及其相关依赖项汇集到一个共享上下文中。通用智能体和场景智能体从互补的角度并行独立地审查这些证据：前者检查实现错误，而后者比较……

    arXiv:2612.45092v1 Announce Type: cross  Abstract: Code review is essential for ensuring software quality, which yet usually incurs substantial token consumption and time overhead. Most code review agents follow the paradigm of depth-first reasoning commonly adopted in code generation, where code is constructed incrementally through successive generation steps. However, code review operates on fixed code changes, requiring agents to gather and examine evidence across relevant code and dependencies in a breadth-first manner. To this end, we introduce FlashCodeReview, an efficient code review system built on breadth-first reasoning. For each group of functionally related changes, FlashCodeReview brings together the changes and their relevant dependencies in a shared context before reasoning begins. The General Agent and Scenario Agent independently examine this evidence in parallel from complementary perspectives. The former checks for implementation errors, while the latter compares the
    
[^5]: 评估智能体软件开发环境的框架

    A Framework for Assessing Agentic Software Development Environments

    [https://arxiv.org/abs/2612.44951](https://arxiv.org/abs/2612.44951)

    本文提出了一个基于环境必须具体化的四类知识及其成熟度等级的框架来评估生成式AI软件开发环境，并发现截至2026年10月，现有方法和案例均未超过其定义的0-3级量表中的2级，指出了能够指导和核查智能体执行的知识这一关键缺失。

    

    采用编码智能体的组织面临着层出不穷的方法、操作手册和工具，却没有稳定的方式来比较它们，也无法决定该采纳什么以及如何采纳。本文提出了一个用于评估使用生成式AI进行软件开发的环境的框架。其维度是环境必须具体化的四类知识，这些知识源自语言模型的固有属性，不会随下一代模型的更替而改变。每类知识都有由其工件的形式化程度以及检查这些工件的工具所定义的成熟度级别。将该框架首次应用于选定方法和已发表的案例（截至2026年10月）后发现，在我们定义的0到3级量表中，没有任何案例超过2级。一个映射到当今可用产品的参考架构揭示了缺失之处：其含义能够指导和核查智能体执行的知识——随着软件日益受到产品责任和网络安全法规的约束，这一点变得至关重要。

    arXiv:2612.44951v1 Announce Type: cross  Abstract: Organizations that adopt coding agents face a stream of methods, playbooks, and tools, with no stable way to compare them or decide what to adopt and how. This article proposes a framework for assessing the environments in which software is developed with generative AI. Its dimensions are the four kinds of knowledge an environment must reify, derived from properties of language models that do not change with the next model. Each has maturity levels defined by the formality of its artifacts and by the tools that check them. A first application to selected methods and published cases, as of October 2026, finds none beyond level 2 on a scale from 0 to 3 that we define. A reference architecture, mapped to the products available today, shows what is missing: knowledge whose meaning can guide and check agents' execution, which matters as software becomes subject to product liability and cybersecurity regulation.
    
[^6]: 指导AI智能体验证已部署的C代码：基于Isabelle/HOL的GNU Gzip案例研究

    Directing an AI Agent to Verify Deployed C: A Case Study on GNU Gzip in Isabelle/HOL

    [https://arxiv.org/abs/2612.44904](https://arxiv.org/abs/2612.44904)

    这篇论文展示了一个AI编程智能体在人类仅提供416条简短消息的指导下，于六周内在Isabelle/HOL中完成了对GNU Gzip压缩器与解压缩器C代码（72,444行）的完整形式化验证，证明了压缩可正确还原、解压在有效与无效输入下均能终止且无未定义行为，并适用于五种体系结构。

    

    我们报告了一个验证项目，其中AI编程智能体撰写了全部证明、形式化规范和定理陈述；后两者随后在与人类的对话中得到了完善。所验证的代码是GNU Gzip 1.15的压缩器和解压缩器（不包含其文件处理部分）：这是源自1990年代初的C代码，除验证工具要求修改之处外，均遵循Gzip的原始源代码。在结合AutoCorres2的Isabelle/HOL中，该智能体证明了各个压缩级别的压缩结果都能解压还原为输入内容，并且解压缩器无论面对有效还是无效输入，都能在不产生未定义行为的情况下终止，且当且仅当输入符合RFC 1951和RFC 1952的形式化规范时才成功执行。整个开发包含72,444行代码，适用于五种体系结构，耗时六周，期间人类仅发送了416条简短消息。我们研究了这项工作是如何完成的，并从会话记录中对这些消息进行了分类……

    arXiv:2612.44904v1 Announce Type: cross  Abstract: We report on a verification project in which an AI coding agent wrote all proofs, the formal specification and the theorem statements; the latter two were then refined in dialogue with a human. The verified code is the compressor and the decompressor of GNU Gzip 1.15, without its handling of files: C code from the early 1990s that follows Gzip's sources except where the verification tools required a change. In Isabelle/HOL with AutoCorres2, the agent proved that compression at every level decompresses to the input and that the decompressor, on valid and invalid input alike, terminates without undefined behaviour and succeeds exactly when the input is valid according to a formal specification of RFC 1951 and RFC 1952. The development comprises 72,444 lines, holds for five architectures, and took six weeks, with 416 short messages from the human.   We study how the work was carried out. From the session transcripts we classify these mess
    
[^7]: 理解并提升智能体程序修复中完成声明的可靠性

    Understanding and Improving the Reliability of Completion Claims in Agentic Program Repair

    [https://arxiv.org/abs/2612.44815](https://arxiv.org/abs/2612.44815)

    该论文提出一个携带证据的评估框架，将补丁与完成声明配对并显式分离报告决策与支持证据，从而衡量并提升智能体程序修复中“成功声明”的可信度。

    

    基于大语言模型（LLM）的编码智能体正越来越多地被部署用于仓库级别的程序修复，开发者依据其“完成声明”来决定是审查补丁、安排另一次尝试，还是关闭该问题。然而，一个通过测试的补丁与一个可信的完成声明是两种不同的结果：智能体几乎在每次尝试后都能报告成功，而仅对补丁是否被接受进行打分的评估无法揭示一个成功声明对开发者到底意味着多少信息。为解决这一局限，我们提出了一个携带证据的评估框架，该框架将每次交付视为一个补丁与一个声明的配对，并显式地将“报告决策”与“补丁生成”以及“支持每个已记录结果的证据”分离开来。在保持已提交补丁不变的前提下，我们在1,296个存档任务上重放各类报告策略，使用智能体未见过的、针对具体问题的新行为检查来筛选直接修复，并对补丁与执行的身份一致性进行审计（原文摘要在此处截断）。

    arXiv:2612.44815v1 Announce Type: cross  Abstract: LLM-based coding agents are increasingly deployed for repository-level program repair, and developers act on their completion claims to decide whether to review a patch, schedule another attempt, or close the issue. However, a passing patch and a trustworthy completion claim are different outcomes: agents can report success after nearly every attempt, and evaluations that score only patch acceptance cannot reveal how much a success claim tells a developer. To address this limitation, we propose an evidence-carrying evaluation framework that treats each delivery as a patch paired with a claim and explicitly separates the reporting decision from patch generation and from the evidence supporting each recorded outcome. Holding submitted patches fixed, we replay reporting policies on 1,296 archived assignments, screen direct repairs with new issue-specific behavioral checks that the agents unseen, and audit patch and execution identity behi
    
[^8]: 重复与误用的人工工具调用审批：对十二个LLM代理框架的研究

    Repeated and Misapplied Human Approvals of Tool Calls: A Study of Twelve LLM Agent Frameworks

    [https://arxiv.org/abs/2612.44732](https://arxiv.org/abs/2612.44732)

    研究测试了十二个主流LLM代理框架，发现其中九个在默认配置下无法正确处理重复的人工审批，会导致已批准操作被重复执行或执行用户未批准的其他操作。

    

    LLM代理框架允许用户在工具调用执行前对其进行人工审批，例如发送电子邮件、删除文件或转账。该审批仅授权此调用的单次执行。然而，在操作执行之后，审批的回复可能会丢失，客户端随后可能会再次发送该审批。我们研究了代理服务器如何处理这些重复审批。我们测试了十二个广泛使用的框架，其中九个在厂商提供或文档化的服务器上进行测试，另外三个在我们根据厂商文档编写的审批路由上进行测试。测试涵盖6,984次包含重复审批的运行、六种操作类型、四个开放权重模型以及模拟的外部系统。在默认配置下，十二个框架中有九个出现失败，其中两个是在我们编写的路由上失败。七个框架重复执行了已批准的操作，三个框架执行了用户未曾批准的其他操作，而LlamaIndex在两组中均出现。四个设计决……

    arXiv:2612.44732v1 Announce Type: cross  Abstract: Frameworks for LLM agents let a user approve a tool call before it is executed, for example to send an email, delete a file or transfer money. The approval authorizes a single execution of this call. However, the reply to an approval can be lost after the action has been executed, and the client may then send the approval again. We study how agent servers handle these duplicate approvals. We test twelve widely used frameworks, nine on a server that the vendor ships or documents and three on an approval route that we wrote from the vendor's documentation. The tests cover 6,984 runs with a duplicate, six types of action, four open-weight models and simulated external systems. In their default configuration, nine of the twelve frameworks failed, two of them on a route that we wrote. Seven executed the approved action again and three executed a different action that the user had not approved, with LlamaIndex in both groups. Four design dec
    
[^9]: K'iL'in：一个用于私人AI助手的开源框架

    K\'iL\'in: An Open Framework for Private AI Assistants

    [https://arxiv.org/abs/2612.44695](https://arxiv.org/abs/2612.44695)

    K'iL'in是一个可完全离线运行的开源框架，让研究人员能够构建保护数据隐私、支持可追溯性和可重复性的私人AI科研助手，并可通过JSON配置和Python插件工具灵活适配不同科学任务。

    

    人工智能（AI）正在变革科学研究，但其对商业云服务日益增长的依赖引发了人们对数据隐私、可重复性、透明度和用户控制权的担忧。在此，我们介绍了K'iL'in，一个用于构建私人AI助手的开源框架。K'iL'in可以完全在研究人员的计算机上离线运行。研究人员可以根据自己的需求和偏好选择语言模型、定义项目类型并开发专用工具。答案中包含对用户提供文献来源的引用，同时执行轨迹记录了答案生成的步骤，从而支持可追溯性和可重复性。我们以两种项目类型为例——一种用于科学文献，另一种用于代码分析——展示了如何通过JSON配置和Python插件工具将K'iL'in适配到不同的科学任务中。通过让研究人员掌控自己的数据与模型，（摘要在此处被截断）

    arXiv:2612.44695v1 Announce Type: cross  Abstract: Artificial intelligence (AI) is transforming scientific research, but its growing reliance on commercial cloud services raises concerns about data privacy, reproducibility, transparency, and user control. Here, we introduce K\'iL\'in, an open-source framework for building private AI assistants. K\'iL\'in can run entirely offline on the researcher's computer. Researchers can select language models, define project types, and develop specialized tools according to their needs and preferences. Answers include references to user-provided sources, while execution traces record the steps through which they were generated, supporting traceability and reproducibility. We demonstrate how K\'iL\'in can be adapted to different scientific tasks through JSON configurations and Python plugin tools by using two project types as examples: one for scientific literature and one for code analysis. By placing researchers in control of their data, models, a
    
[^10]: 该智能体应走向何方？面向LLM智能体执行的路径导向测试

    Where Should This Agent Go? Path-Directed Testing for LLM Agent Execution

    [https://arxiv.org/abs/2612.44623](https://arxiv.org/abs/2612.44623)

    AgentGo是首个针对遵循指令的LLM智能体的路径导向测试框架，它将目标路径建模为有序分支决策序列并用Z3求解合成用户提示词，再通过ACFG轨迹对齐与三裁判判定器来验证智能体是否准确遵循指定路径并区分各类失败原因。

    

    面向大语言模型（LLM）智能体的路径导向测试是一项重要但尚未被满足的需求。企业使用自然语言指令（例如技能、系统提示词和标准操作规程）来管理智能体工作流，但由于指令是非结构化的，且执行轨迹需要同时审计路径遵循性与规则合规性，验证特定的条件路径仍然十分困难。我们提出了AgentGo，这是首个面向遵循指令的LLM智能体的路径导向测试框架。基于智能体控制流图（ACFG）编译，AgentGo将任意目标路径建模为有序的分支决策序列，并使用Z3求解其联合约束条件以合成具体的用户提示词。在执行之后，它会在完整的ACFG上被动地对齐执行轨迹，并使用对齐辅助的三裁判判定器来区分通过情况与路径偏离、执行违规、生成问题以及环境限制。在269条指令和4,808次运行的评估中……

    arXiv:2612.44623v1 Announce Type: new  Abstract: Path-directed testing for large language model (LLM) agents is an essential yet unmet need. Enterprises govern agent workflows with natural-language directives (e.g., skills, system prompts, and standard operating procedures), yet verifying specific conditional paths remains hard because directives are unstructured and traces require auditing for both path adherence and rule compliance. We present AgentGo, the first path-directed testing framework for directive-following LLM agents. Building on agent control-flow graph (ACFG) compilation, AgentGo models any target path as an ordered branch-decision sequence and solves its joint guards with Z3 to synthesize a concrete user prompt. After execution, it passively aligns traces over the full ACFG and uses an alignment-assisted three-judge oracle to separate passes from path deviations, execution violations, generation issues, and environment limits. Across 269 directives and 4,808 runs over t
    
[^11]: webProgramBench：编程智能体能否通过黑盒交互从零重建真实运行的应用？

    webProgramBench: Can Coding Agents Reconstruct Live Applications from Scratch via Black-Box Interaction?

    [https://arxiv.org/abs/2612.44359](https://arxiv.org/abs/2612.44359)

    该论文提出 webProgramBench，首个基于执行的基准，要求编程智能体在无法访问源代码的情况下，通过黑盒交互主动探索真实运行的应用并从零重建出可部署的实现，从而克服现有基准中视觉相似性等评估方式易被捷径方案规避的问题。

    

    编程智能体（Coding Agents）近期在修复现有代码库中的漏洞和实现新功能方面取得了重大进展，然而从零开始构建完整的真实世界应用仍然是一个未解的挑战。现有的软件开发基准仅通过需求驱动的代码生成和基于截图的界面克隆来评估这一能力的部分方面，其评估侧重于视觉相似性、部分功能检查或基于模型的判断，这为通过评估的“捷径”方案留下了空间。为解决这些局限，我们提出了 webProgramBench，这是首个基于执行的基准测试，用于评估大语言模型能否通过黑盒交互从零重建真实运行的应用。webProgramBench 要求智能体主动探索一个运行中的参考应用，并在无法访问其源代码的前提下，以可部署的实现方式重建其行为。

    arXiv:2612.44359v1 Announce Type: cross  Abstract: Coding agents have recently achieved substantial progress in fixing bugs and implementing features within existing repositories, yet building complete real-world applications from scratch remains an open challenge. Existing software-development benchmarks assess only partial aspects of this capability through requirement-driven generation and screenshot-based interface cloning. Their evaluations emphasize visual similarity, selected functional checks, or model-based judgments, leaving room for shortcut solutions that pass evaluation. To address these limitations, we introduce webProgramBench, the first execution-based benchmark for evaluating whether LLMs can reconstruct real-world live applications from scratch through black-box interaction. webProgramBench requires agents to actively explore a live reference application and reconstruct its behavior in a deployable implementation, without access to its source code. To evaluate task pe
    
[^12]: 业务应用生成中的人机边界：大语言模型如何填补规范中留白的决策

    Human-LLM Boundaries in Business Application Generation: How LLMs Fill Decisions the Specification Leaves Open

    [https://arxiv.org/abs/2612.44328](https://arxiv.org/abs/2612.44328)

    LLM生成的业务应用失败源于规范中未明确呈现的业务决策，而只要向模型呈现人类所有者的实际选择即可完全恢复意图适配性，传递方式的不同则主要只影响令牌消耗。

    

    LLM生成的业务应用可以正常运行并满足其契约要求，但仍可能实现错误的业务策略。本文并非衡量所需的最少人类干预，而是描述了在何种条件下人类的参与会改变结果。研究采用不依赖LLM裁判的确定性契约派生检查，将技术适配性与意图适配性分离开来，并通过故障分类法区分“未决策的策略”与“已决策但未呈现的策略”。当缺失一个二元策略时，技术适配性保持在64/64，而意图适配性仅为32/64；呈现所有者的选择在每种情况下都能恢复意图适配性；只有当模型的默认设置恰好与采用的选项一致时，应用才能通过测试（预注册实验）。以不同方式传递相同的已决策信息使质量大多保持在最高水平，但会改变令牌消耗量：对于短文档，分段检索比全文传递使用更多令牌；对于长文档则使用更少令牌，因为每次额外的调用都会重新发送……

    arXiv:2612.44328v1 Announce Type: cross  Abstract: An LLM-generated business application can run and satisfy its contract and still implement the wrong business policy. Rather than measuring a minimum of human intervention, this paper describes the conditions under which human contributions changed outcomes. Deterministic contract-derived checks without LLM judges separate technical fit from intent fit, and a failure taxonomy distinguishes undecided policies from decided but unpresented ones. With a binary policy missing, technical fit stayed at 64/64 while intent fit was 32/64, and presenting the owner's selection restored intent fit in every case; an application passed only when the model's default coincided with the adopted option (preregistered). Delivering the same decided information differently left quality mostly at the ceiling and changed token counts: section retrieval used more tokens than full text for short documents and fewer for long ones, because each extra call resends
    
[^13]: FinReason Cup 2026 任务三概述：财务审计验证

    Overview of the FinReason Cup 2026 Task 3: Financial Audit Verification

    [https://arxiv.org/abs/2612.44260](https://arxiv.org/abs/2612.44260)

    本文介绍 FinReason Cup 2026 任务三财务审计验证基准，23 支队伍需在无规则标签情况下从 XBRL 申报文件中恢复并推算财务数值，Polymanes 与 FinVeritas 以 97.79% 准确率并列第一，分析还发现基准的有效规模远小于名义规模。

    

    FinReason Cup 2026 的任务三评估财务审计验证能力：系统必须在没有明确数据质量规则标签的情况下，从完整的 XBRL 申报文件中恢复所报告的数值，并根据其关系计算出隐含的数值。我们从 FINAUDITING 数据集中构建了互不重叠的开发集和测试集（各 680 个案例），并按公司进行划分，同时使用一个冻结的 LLM 评判器来评估各队伍的提交结果，该评判器能够区分结构性错误、提取错误和计算错误。共有 23 支队伍提交了 79 份被接受的测试文件；Polymanes 和 FinVeritas 以 97.79% 的准确率并列第一。所有队伍在 DQC_US_0015（一旦知道规则，其修正只需翻转符号）上的得分均低于 DQC_US_0126，差距为 8.02 至 48.51 个百分点。直接审计未发现可归因于十的幂次缩放或符号反转的提取不匹配情况。在各队伍之间，分数差异主要由 DQC_US_0117 贡献，这使得该基准的有效规模远小于其名义规模。

    arXiv:2612.44260v1 Announce Type: cross  Abstract: Task 3 of the FinReason Cup 2026 evaluates financial audit verification: systems must recover a reported value from a full XBRL filing and compute the value implied by its relationships, without an explicit data-quality rule label. We constructed disjoint Development and Test sets of 680 cases each from FINAUDITING, splitting by company, and evaluated submissions with a frozen LLM judge that distinguishes structural, extraction and calculation errors. 23 teams submitted 79 accepted Test files; Polymanes and FinVeritas finished joint first at 97.79% accuracy. All teams scored lower on DQC_US_0015, whose correction is a sign flip once the rule is known, than on DQC_US_0126, by 8.02-48.51 percentage points. A direct audit found no extraction mismatch attributable to a power-of-ten rescaling or sign reversal. Across teams, DQC_US_0117 carried the score spread, making the benchmark's effective size far smaller than its nominal size. Determi
    
[^14]: RESIST：面向自改进存储系统的编译器辅助崩溃一致性强制机制

    RESIST: Compiler-Assisted Crash-Consistency Enforcement for Self-Improving Storage Systems

    [https://arxiv.org/abs/2612.43961](https://arxiv.org/abs/2612.43961)

    RESIST是一个面向自改进存储系统的崩溃一致性框架，通过编译器类型检查与轻量级运行时检查在每轮代码迭代中强制执行崩溃一致性，解决了标准测试难以发现、长期残留的崩溃一致性缺陷问题。

    

    存储系统为提升性能通常会延迟并批量处理写入。这些优化可能在不影响正常执行的情况下破坏崩溃一致性。在四个Linux文件系统中，87个崩溃一致性缺陷的中位数修复时间长达4.0年，且据报道标准测试仅捕获了其中8个。在自改进存储系统中，这一问题变得更加严重，因为编码智能体会经过多轮迭代修改代码。测试在某轮中遗漏的缺陷会残留在后续轮次所构建的代码中。其根本原因在于崩溃一致性是以隐式方式表达在写入路径中的。我们提出了RESIST，一个面向自改进存储系统的崩溃一致性框架。RESIST通过编译器类型检查和轻量级运行时检查在每一轮迭代中强制执行崩溃一致性，同时保留了延迟和批量写入的自由。智能体和开发者只需修改不受信任的存储逻辑（客户端），该逻辑位于受信任的主机接口之间。

    arXiv:2612.43961v1 Announce Type: cross  Abstract: Storage systems routinely defer and batch writes for performance. These optimizations can break crash consistency without affecting normal execution. In four Linux file systems, 87 crash-consistency bugs took a median of 4.0 years to fix, and standard tests reportedly caught only 8 of them. The problem becomes worse in self-improving storage systems, where coding agents change the code over many rounds. A bug that the tests miss in one round stays in the code that later rounds build on. The root cause is that crash consistency is expressed implicitly in the write path.   We present RESIST, a crash-consistency framework for self-improving storage systems. RESIST enforces crash consistency in every round through compiler type checking and lightweight run-time checks while preserving the freedom to defer and batch writes. Agents and developers modify only the untrusted storage logic (the client), which sits between a trusted host interfac
    
[^15]: LLM漏洞检测代理是否响应检索到的证据？基于TrustLens的反事实审计

    Do LLM Vulnerability Detection Agents Respond to Retrieved Evidence? A Counterfactual Audit with TrustLens

    [https://arxiv.org/abs/2612.43901](https://arxiv.org/abs/2612.43901)

    论文提出TrustLens反事实审计框架，通过对比漏洞/修补程序对检验LLM漏洞检测代理的判定是否真正响应其读取到的真实缺陷，发现多数系统在短预算协议下毫无响应，仅Claude Opus 5.5等少数模型在扩展协议下表现出可检测的响应。

    

    背景：大型语言模型（LLM）漏洞检测代理在判断仓库代码是否存在漏洞之前会先阅读代码。目标：我们测试它们的判定是否响应记录在案的缺陷，即官方修复所消除的那个漏洞。方法：TrustLens在易受攻击/已修补的程序对上审计只读代理，记录它们读取的代码，并定位其发现结果，以区分对该缺陷的响应与针对其他代码的漏洞警报。我们在C/C++函数切片对（缺陷函数、其调用者和被调用者）上审计了14个模型，并在150个完整仓库、150个在最新模型训练截止日期之后修复的漏洞以及99个Java程序对上审计了选定的系统。结果：在少量工具调用和截断输出的短预算协议下，十个系统中没有一个表现出可检测的响应。在包含更多工具调用和定位发现结果的扩展协议下，Claude Opus 5.5表现出强烈响应，Opus 4.8表现出中等响应。GPT（摘要在此处被截断）

    arXiv:2612.43901v1 Announce Type: cross  Abstract: Context: Large language model (LLM) vulnerability detection agents read repository code before judging whether it is vulnerable. Objective: We test whether their verdicts respond to the recorded defect, the vulnerability an official fix removed. Method: TrustLens audits read-only agents on vulnerable/patched program pairs, logs the code they read, and locates findings to separate responses to that defect from alarms (vulnerable verdicts) about other code. We audit 14 models on C/C++ function-slice pairs (the defective function, its callers, and its callees) and selected systems on 150 full repositories, 150 vulnerabilities fixed after the newest model's training cutoff, and 99 Java pairs. Results: With few tool calls and truncated outputs (a short-budget protocol), none of ten systems responds detectably. Under an extended protocol with more tool calls and located findings, Claude Opus 5.5 responds strongly and Opus 4.8 moderately. GPT
    
[^16]: 数字健康领域：用“足够好”的决策取代最优软件发布规划决策

    Good Enough Decisions Over Optimal Software Release Planning Decisions in Digital Health

    [https://arxiv.org/abs/2612.43854](https://arxiv.org/abs/2612.43854)

    通过与数字健康公司 Curatio 的12个月纵向案例研究，论文提出结合应用商店数据挖掘与双目标优化的数据驱动发布规划方法，其推荐方案在实际发布中捕获了80%的预测复用价值，并识别出四种反复出现的“发布陷阱”。

    

    arXiv:2612.43854v1 公告类型：新论文

    arXiv:2612.43854v1 Announce Type: new  Abstract: COVID-19 accelerated the digital-health market, resetting user expectations at a pace that makes traditional release planning brittle. In partnership with Curatio, we conducted a 12-month longitudinal case study to evaluate and improve the release process for their flagship app, STRONGER TOGETHER. First, we mined public app store data to map the product space and quantify the reuse value of 134 candidate features. Next, we formulated a bi-objective optimization that maximizes reuse value while preserving feature cohesion, yielding a data-driven "Plan K" for the next release. Finally, we compared this plan with the two releases Curatio shipped, combining artifact analysis with semi-structured interviews. Five of the seven recommended features were adopted, capturing 80% of the predicted reuse value; two high-impact items were deferred because of technical and regulatory constraints. The evaluation identifies four recurrent "release traps"
    
[^17]: 自动化图像使用以增强问题报告

    Automated Image Usage to Enhance Issue Reports

    [https://arxiv.org/abs/2612.43826](https://arxiv.org/abs/2612.43826)

    本研究开发并验证了首个自动化工具ImageR，利用微调BERT等机器学习模型预测错误报告是否需要图像并推荐合适的图像类型，F1分数达0.77，75%的开发人员认为其建议具有实际价值。

    

    纯文本的错误报告往往效率低下。虽然图像可以提高清晰度，但开发人员缺乏关于何时分享图像以及分享什么内容的指导，这阻碍了沟通并延缓了错误的解决。本研究旨在识别哪些错误报告可以从图像中受益，推荐合适的图像类型，并评估提供这些建议的自动化工具ImageR。我们在包含超过34,540份Bugzilla报告的数据集上训练了机器学习模型，包括微调的BERT。我们使用定量性能指标以及对12名开发人员的定性调查对ImageR进行了评估。ImageR预测是否需要图像的F1分数达到0.77，75%的开发人员认为其建议具有实际用处。这项工作介绍并验证了首个用于在错误报告中推荐图像的自动化工具，凸显了视觉生产力工具在软件工程中的潜力。

    arXiv:2612.43826v1 Announce Type: new  Abstract: Text-only bug reports are often inefficient. While images can improve clarity, developers lack guidance on when and what to share, which hinders communication and slows bug resolution. This study aims to identify which bug reports benefit from images, recommend appropriate image types, and evaluate an automated tool, ImageR, that provides these suggestions. We trained machine learning models, including a fine-tuned BERT, on a dataset of over 34,540 Bugzilla reports. We evaluated ImageR using quantitative performance metrics and a qualitative survey with 12 developers. ImageR predicted the need for an image with an F1-score of 0.77, and 75% of developers found its recommendations practically useful. This work introduces and validates the first automated tool for recommending images in bug reports, highlighting the potential of visual productivity tools in software engineering.
    
[^18]: AlgoEng：LLM智能体能否加速已发表的算法实现？

    AlgoEng: Can LLM Agents Speed Up Published Algorithm Implementations?

    [https://arxiv.org/abs/2612.43668](https://arxiv.org/abs/2612.43668)

    该论文提出基于51篇研究论文及其作者实现构建的AlgoEng基准，首次揭示LLM智能体能够显著加速专家精心优化过的算法实现——在51项任务中的42项上，领先模型实现了2倍或以上的几何平均加速。

    

    由大语言模型（LLM）驱动的智能体在优化代码方面展现出了卓越的能力。然而，许多基准测试的任务源自开发者已经完成的性能改进。在这些任务中，我们事先就知道存在更快的实现。而智能体能在多大程度上进一步改进专家已经精心优化过的代码，目前知之甚少。为了研究这个问题，我们转向算法工程领域——在这一领域中，提高算法的实际效率本身就是核心研究目标。我们提出了AlgoEng，这是一个基于51篇研究论文及其作者实现构建的基准测试。我们评估了八个LLM，每个模型对每项任务进行三次独立尝试。令人惊讶的是，在51项任务中的42项上，两个领先的模型在至少两次尝试中实现了2倍或以上的几何平均加速。即使我们要求每个合格的提交在每个保留的测试输入上都达到2倍加速……

    arXiv:2612.43668v1 Announce Type: new  Abstract: Agents powered by large language models (LLMs) have shown a remarkable ability to optimize code. However, many benchmarks derive their tasks from performance improvements that developers have already made. In these tasks, we know in advance that a faster implementation exists. Less is known about how much further agents can improve code that experts have carefully optimized. To investigate this question, we turn to algorithm engineering, a field in which improving the practical efficiency of algorithms is itself a central research goal. We introduce AlgoEng, a benchmark built from 51 research papers and their authors' implementations. We evaluate eight LLMs, each making three independent attempts per task. Surprisingly, on 42 of the 51 tasks, both leading models achieve a geometric mean speedup of $2\times$ or more in at least two attempts. Even when we require each qualifying submission to reach $2\times$ on \emph{every} held-out input,
    
[^19]: 提交的代码能否说明其作者能否解释它？两门编程课程中的分数、相似度与AI风格

    Can Submitted Code Tell Whether Its Author Can Explain It? Scores, Similarity and AI Style in Two Programming Courses

    [https://arxiv.org/abs/2612.43630](https://arxiv.org/abs/2612.43630)

    通过对两门编程课程近600场考试、约400名学生的研究，发现代码提交分数并不能预测学生解释自己代码的能力，传统抄袭检测信号在AI时代也几乎消失，表明能运行的代码已不再是理解能力的可靠证据。

    

    能运行的代码长期以来被视为其作者理解它的证据，而生成式AI使得这一假设在任何评定课外代码作业的场景中都难以依赖。我们探讨提交的代码能告诉教师什么，即作者能多好地解释自己的代码。我们研究了两门编程课程，一门允许使用AI，另一门禁止使用。大型语言模型（LLM）以书面形式就学生自己提交代码中的具体行进行提问，在近600场考试中测试了近400名学生。在两门课程中，更高的提交分数都没有伴随着更好的解释。综合两门课程来看，在低于分数上限的情况下，以及当来自两家提供商的LLM评审重新为每个答案打分时，也发现了同样的结果。在存在自动化测试的地方，自动化测试的表现也没有更好。经典的警示信号也几乎消失了：在允许使用AI的课程中，2021年标记了八分之一学生的抄袭检测器在2026年没有发现任何近似拷贝。

    arXiv:2612.43630v1 Announce Type: cross  Abstract: Working code has long been taken as evidence that its author understands it, and generative AI makes this assumption hard to rely on wherever take-home code is graded. We ask what submitted code can tell a teacher about how well its author can explain it. We studied two programming courses, one that permitted AI and one that forbade it. A large language model (LLM) questioned students in writing about specific lines of their own submissions, in nearly 600 examinations of almost 400 students. In neither course did a higher submission score go with a better explanation. Over the two courses together, the same was found below the score ceiling and when LLM judges from two providers scored every answer again. Automated tests, where they existed, did no better. The classic warning sign has also almost disappeared: in the course that permitted AI, the plagiarism detector that flagged one student in eight in 2021 found no near-copy in 2026. W
    
[^20]: 0xReviewer：基于调用证据的声明执行失配审查

    0xReviewer: Invocation-Grounded Review of Claim Execution Mismatch

    [https://arxiv.org/abs/2612.43479](https://arxiv.org/abs/2612.43479)

    提出 0xReviewer 智能体，通过静态验证声明中宣称的依赖是否真正在代码中被调用来检测“声明执行失配”（CEM），在 144 条基准声明上达到 0.970 宏 F1 且零误报失配。

    

    一份软件提交可能因一个它从未真正运行的依赖而获得认可。项目介绍中宣称使用了机器学习模型或软件开发工具包，但代码仓库中可能只包含无效导入、用硬编码输出替代调用的代码，或根本没有对应的实现。我们将这种失效称为声明执行失配（CEM）。文本和代码仓库评审工具评估的是质量而非调用，而可复现性检查器测试的是报告的结果。我们提出 0xReviewer，一个用于声明到调用验证的智能体。静态失配判定要求一个唯一解析且被完整检查的目标代码区域。在来自三个代码基准、并提供依赖与锚点的 144 条声明上，0xReviewer 达到 0.970 的宏平均 F1，且零误报失配。这些判定基于静态证据，而非实际观测到的调用。确定性适配器负责分配参考标签，并在评分前通过哈希提交锁定。一个打包发布的调用图检查器能够检测出所有失配，但会将 61.1% 的非失配声明误标为失配。

    arXiv:2612.43479v1 Announce Type: cross  Abstract: A software submission can be credited for a dependency it never runs. Pitches name machine learning models or software development kits, but repositories may contain dead imports, hardcoded outputs replacing calls or no corresponding code. We call this failure claim execution mismatch (CEM). Text and repository judges score quality rather than invocation, while reproducibility checkers test reported results. We present 0xReviewer, an agent for claim-to-invocation verification. Static mismatch verdicts require a uniquely resolved, fully inspected target code region. On 144 claims from three code benchmarks with supplied dependencies and anchors, 0xReviewer reaches 0.970 macro-F1 with zero false mismatches. These decisions use static evidence, not observed invocations. Deterministic adapters assign reference labels, committed by hash before scoring. A packaged call-graph checker detects every mismatch but flags 61.1% of non-mismatch clai
    
[^21]: 将投递保证视为系统属性：面向微服务的事务性发件箱与收件箱库的崩溃一致性研究

    Delivery Guarantees as a System Property: A Crash-Conformance Study of Transactional Outbox and Inbox Libraries for Microservices

    [https://arxiv.org/abs/2612.43464](https://arxiv.org/abs/2612.43464)

    本文通过随机崩溃注入与外部判定器的实验一致性研究，对五个平台上的13个事务性发件箱/收件箱库进行测试，揭示了其宣称的至少一次/恰好一次投递保证在崩溃场景下并不总是成立，从而将投递保证确立为需要跨应用、库、数据库和消息代理整体验证的系统属性。

    

    通过修改数据库并借助消息代理通知其他服务的微服务，通常依赖事务性发件箱和收件箱库。这些库宣称提供至少一次或恰好一次的投递保证，但该保证必须跨越应用、库、数据库和代理整体成立。本文对五个平台上的十三个此类库开展了实验性一致性研究，其中十二个库获得了判定结论。测试工具在随机时刻和选定的线路协议步骤处终止进程，并杀死消息代理、数据库和中继器。一个位于这些库之外的判定器将已提交的订单与消费者产生的实际效果进行比对。在全部155次有效对照运行中，该判定器均检测到了植入的违规行为，且所有观察到的影响都属于已提交的订单。消息丢失发生在某库假设代理持有其实际缺失的消息的情形中，以及消费者的错误处理环节。在启用CAP的发布者确认机制时，发布调用在确认返回之前就已返回，50条消息中有45条……（原文摘要在此处截断）

    arXiv:2612.43464v1 Announce Type: new  Abstract: Microservices that change a database and notify other services through a message broker often rely on transactional outbox and inbox libraries. These libraries document at-least-once or exactly-once delivery, but the guarantee must hold across the application, library, database and broker. This paper presents an experimental conformance study of thirteen such libraries on five platforms; twelve received verdicts. A harness kills processes at random times and at selected wire-protocol steps and kills brokers, databases and relays. An oracle outside the libraries compares committed orders with consumer effects. It detected the seeded violation in all 155 valid control runs, and all observed effects belonged to committed orders. Losses occurred where a library assumed that the broker held a message it lacked, and in consumer error handling. With CAP's publisher confirms enabled, a publish returned before the confirm, and 45 of 50 messages w
    
[^22]: Sci-Universe：通过轨迹回放扩展可验证的科学环境

    Sci-Universe: Scaling Verifiable Scientific Environments via Trajectory Rewinding

    [https://arxiv.org/abs/2612.43389](https://arxiv.org/abs/2612.43389)

    该论文提出Sci-Universe三阶段框架，通过从真实研究会话记录中忠实回放轨迹，构建可确定性验证的科学智能体环境，弥补了计算科学领域缺乏可验证测试环境的空白。

    

    自主科学智能体需要可执行、可确定性验证的环境，该环境需将研究者的任务规范、任务前工作区与离线检查配对。与软件工程不同（软件工程中公开的Pull Request可以提供问题、代码库和测试），计算科学依赖专门的实证数据和脆弱的工具链，这些内容难以先验合成，且很少附带测试。在这种缺口下，可扩展的流水线均会失效：前向合成只能构建完全合成的沙箱，而有损的轨迹复用则会用语言世界模型进行替代，或牺牲离线隔离性、逐字意图保真度或无上限的验证。我们提出Sci-Universe，这是一个用于从记录的研究会话中进行忠实轨迹回放的三阶段框架：(1) 覆盖8个学科、56个子学科的分类筛选与精度优先的分级，以消除学科偏差和文书性噪声；(2) 双轨回放机制，将用户意图与逐字的任务前工作区分离（摘要在此处截断）

    arXiv:2612.43389v1 Announce Type: cross  Abstract: Autonomous scientific agents need executable, deterministically verifiable environments pairing a researcher's specification, a pre-task workspace, and offline checks. Unlike software engineering, where public pull requests provide issues, repositories, and tests, computational science relies on specialized empirical data and brittle toolchains that resist a priori synthesis and rarely include tests. Scalable pipelines fail under this gap: forward synthesis constructs fully synthetic sandboxes, whereas lossy trace reuse substitutes language world models or compromises offline isolation, verbatim intent, or uncapped verification. We introduce Sci-Universe, a three-stage framework for faithful trajectory rewinding from recorded research sessions: (1) 8-discipline, 56-subdiscipline taxonomic sifting and precision-first grading to remove disciplinary skew and clerical noise; (2) dual-track rewinding separating user intent from verbatim pre
    
[^23]: FACET：利用双向程序切片与大语言模型进行漏洞检测

    FACET: Leveraging Bidirectional Program Slicing and LLMs for Vulnerability Detection

    [https://arxiv.org/abs/2612.43345](https://arxiv.org/abs/2612.43345)

    FACET 通过双向程序切片显式建模跨位置的依赖关系——后向切片捕获程序状态的来源与前置条件，前向切片捕获下游影响与传播，并利用微调的 LLM 编码两类切片、以交叉注意力融合其表示，从而有效提升 C/C++ 漏洞检测的准确率。

    

    C/C++ 代码中的漏洞检测十分困难，因为漏洞往往源于跨越多个位置的数据流和控制流关系，而非单个语句。虽然大语言模型（LLM）因具备捕获更高层次语义的能力而展现出潜力，但现有的基于 LLM 的方法直接在原始函数文本上进行操作，迫使模型在庞大且充满噪声的上下文中隐式推断与漏洞相关的依赖链——这一局限在像 PrimeVul 这样的基准数据集上尤为突出，因为其中易受攻击的函数与已修复的函数之间仅相差几行代码。我们提出了 FACET（Forward-And-backward Code Embedding Transformer，前向-后向代码嵌入 Transformer），一个通过双向程序切片显式建模依赖关系的框架：后向切片捕获程序状态的来源与前置条件，前向切片捕获下游影响与传播过程。经过微调的 LLM 对这两种切片类型进行编码，并通过交叉注意力机制融合它们的表示。

    arXiv:2612.43345v1 Announce Type: cross  Abstract: Vulnerability detection in C/C++ code is difficult because vulnerabilities often arise from data-flow and control-flow relationships spanning multiple locations rather than individual statements. While LLMs show promise due to their ability to capture higher-level semantics, existing LLM-based approaches operate on raw function text, forcing models to implicitly infer vulnerability-relevant dependency chains within large, noisy contexts, a limitation that is especially acute on benchmarks like PrimeVul, where vulnerable and patched functions differ by only a few lines. We propose FACET (Forward-And-backward Code Embedding Transformer), a framework that explicitly models dependencies via bidirectional program slicing: backward slices capture the origins and preconditions of program state, while forward slices capture downstream effects and propagation. A fine-tuned LLM encodes both slice types, and cross-attention fuses their representa
    
[^24]: 重新思考提交分解的评估：真实且可扩展的基准

    Rethinking Commit Decomposition Evaluation: Realistic and Scalable Benchmarks

    [https://arxiv.org/abs/2612.43322](https://arxiv.org/abs/2612.43322)

    该论文针对现有提交分解评估基准不真实或难以扩展的问题，提出了两个互补资源：基于Linux内核维护者审查的350个真实案例基准 LKP-Untangle（含开发者验证的行级真值）和104万案例规模的合成数据集 LKP-Synth。

    

    提交分解旨在从混杂了多个开发关注点的纠缠提交中恢复出原子化的变更。尽管已有众多解缠技术被提出，但研究进展仍难以评估，因为现有评估要么依赖于需要回溯性解读开发者意图的人工标注基准，要么依赖于通过合并已整理好的仓库历史而生成的合成数据集，后者可能低估真实纠缠变更的复杂性。我们为提交分解研究提供了两个互补的资源。LKP-Untangle 是一个基于代码审查的基准，包含350个Linux内核补丁分解案例，其中由维护者要求、作者执行的补丁拆分提供了经开发者验证的行级真值标注。为支持大规模训练，我们构建了 LKP-Synth，这是一个包含104万个案例的合成数据集，其通过在同一补丁系列内对Linux内核补丁进行反向合并来保留真实的……（摘要原文在此处截断）

    arXiv:2612.43322v1 Announce Type: new  Abstract: Commit decomposition aims to recover atomic changes from tangled commits that mix multiple development concerns. Although numerous untangling techniques have been proposed, progress remains difficult to assess because existing evaluations rely either on manually labeled benchmarks that require retrospective interpretation of developer intent or on synthetic datasets generated by merging already-curated repository histories, which may underestimate the complexity of real tangled changes.   We present two complementary resources for commit decomposition research. LKP-Untangle is a review-driven benchmark of 350 Linux kernel patch decomposition cases, where maintainer-requested and author-executed patch splits provide developer-validated line-level ground truth. To support large-scale training, we construct LKP-Synth, a 1.04M-case synthetic dataset created by reverse-merging Linux kernel patches within the same patch series to preserve real
    
[^25]: 一种面向语法的 EDTL 需求集合一致性检查方法

    A Syntactically Oriented Method for Consistency Checking of EDTL Requirement Collections

    [https://arxiv.org/abs/2612.43303](https://arxiv.org/abs/2612.43303)

    本文提出了一种基于 EDTL 更新形式语义的面向语法一致性检查方法，通过基于触发蕴含的七个分析性不一致条件评估成对需求一致性，无需目标系统显式模型即可实现自动化检查。

    

    形式化验证在开发可靠的信息物理系统和工业控制系统中发挥着关键作用，因为规格说明中的错误可能导致严重的运行故障。事件驱动时序逻辑为形式化响应式系统需求提供了一种结构化模式，然而随着规格说明集合的不断扩大以及多个模块的集成，手动一致性检查变得容易出错。现有的 EDTL 静态一致性检查方法依赖于过时的形式语义。本文提出了一种针对 EDTL 更新后形式语义量身定制的面向语法的一致性检查方法。我们基于触发蕴含制定了七个分析性不一致条件，并在无需目标系统显式模型的情况下评估成对需求的一致性。所提出的算法使用 LogicNG 库以 Java 实现，并通过 EDTL La（集成到基于 Eclipse Theia 的 Web IDE 中）。

    arXiv:2612.43303v1 Announce Type: new  Abstract: Formal verification plays a critical role in developing reliable cyber-physical and industrial control systems, where specification errors can lead to severe operational failures. Event-Driven Temporal Logic (EDTL) provides a structured pattern for formalizing reactive system requirements, yet manual consistency checking becomes error-prone as specification sets grow and multiple modules are integrated. Existing static consistency-checking methods for EDTL rely on outdated formal semantics. In this paper, we propose a syntactically oriented consistency-checking method tailored to the updated formal semantics of EDTL. We formulate seven analytical inconsistency conditions based on trigger implication and evaluate pairwise requirement consistency without requiring an explicit model of the target system. The proposed algorithm is implemented in Java using the LogicNG library and integrated into an Eclipse Theia-based web IDE via the EDTL La
    
[^26]: SMCCL：在单GPU上运行多秩NCCL

    SMCCL: Multi-Rank NCCL on a Single GPU

    [https://arxiv.org/abs/2612.43155](https://arxiv.org/abs/2612.43155)

    SMCCL通过为每个秩分配一组SM并用主机垫片替换NCCL的传输层，在单GPU上原封不动地运行NCCL的算法、原语和协议，从而无需多GPU即可忠实地测试分布式GPU通信代码。

    

    arXiv:2612.43155v1 公告类型：cross 摘要：分布式GPU代码通常使用NCCL等通信库。测试此类代码需要大量GPU，而现有的替代方案各自放弃了部分行为：CPU后端会改变数值计算结果，伪进程组会跳过通信，网络模拟器则仅模拟通信部分。本工作提出了SMCCL，它能够在单个GPU上不加修改地运行NCCL的算法、原语和协议。在SMCCL中，每个秩被分配一组流式多处理器（SM）。一个主机垫片层替换了NCCL的初始化、拓扑、传输和启动代码，秩之间的连接器则是GPU全局内存中的缓冲区。SMCCL以三种模式运行各秩：所有秩共用一个协作内核、每个秩使用一个绿色上下文，以及在CUDA MPS下每个秩运行一个进程。它实现了ncclCommSplit和组调用，并通过NCCL API层不加修改地运行NCCL应用程序代码和nccl-tests。由于设备代码与NCCL完全相同，归约操作遵循NCCL的执行顺序。

    arXiv:2612.43155v1 Announce Type: cross  Abstract: Distributed GPU code commonly uses communication libraries such as NCCL. Testing such code requires many GPUs, and the existing substitutes each give up part of the behavior: CPU backends change the numerics, fake process groups skip communication, and network simulators model only communications. This work presents SMCCL, which runs NCCL's algorithms, primitives and protocols unmodified on a single GPU. In SMCCL, each rank is assigned a set of SMs. A host shim replaces NCCL's initialization, topology, transport and launch code, and the connectors between ranks are buffers in the GPU's global memory. SMCCL runs ranks in three modes: one cooperative kernel for all ranks, one green context per rank, and one process per rank under CUDA MPS. It implements ncclCommSplit and group calls, and an NCCL API layer runs NCCL application code and nccl-tests unmodified. Because the device code is the same as NCCL's, reductions follow NCCL's order. T
    
[^27]: 面向R8优化Android应用污点分析的Kotlin协程指针分析

    Points-to Analysis of Kotlin Coroutines for Taint Analysis of R8-Optimized Android Apps

    [https://arxiv.org/abs/2612.43130](https://arxiv.org/abs/2612.43130)

    本文提出一种上下文敏感的指针分析方法，通过预分析代码转换等四个组件，解决了Kotlin协程运行时共享对象合并、编译器生成方法消耗上下文以及R8合并lambda类所导致的精度与可扩展性问题，从而支持对R8优化Android应用的静态污点分析。

    

    Android应用的静态污点分析如今必须分析使用Kotlin协程编写并经R8转换的发布版Android应用包（APK），但现有分析在此类APK上既损失精度又损失可扩展性。协程运行时（即调度和恢复协程的库）中的共享对象会合并所有协程的对象，而延长上下文并不能消除这种合并。编译器生成的方法会消耗上下文，因此传统的上下文无法区分不同的协程。R8会将数十个无关的lambda合并到单个类中，而针对每个lambda对象分析所有被合并lambda体的指针分析在某些真实应用上无法完成分析。本文提出一种上下文敏感的指针分析，通过四个组件来解决这些问题。一个预分析代码转换拆分了被R8合并的lambda类以及被截断的溢出字段……

    arXiv:2612.43130v1 Announce Type: cross  Abstract: Static taint analysis of Android apps must now analyze release Android application packages (APKs) that are written with Kotlin coroutines and transformed by R8, but existing analyses lose both precision and scalability on such APKs. Shared objects inside the coroutine runtime, which is the library that schedules and resumes coroutines, merge the objects of all coroutines, and lengthening the context does not remove this merging. Compiler-generated methods consume the context, so conventional contexts do not distinguish different coroutines. R8 merges dozens of unrelated lambdas into a single class, and a pointer analysis that analyzes the bodies of all merged lambdas for every lambda object does not complete on some real-world apps. This paper proposes a context-sensitive pointer analysis that solves these problems with four components. A pre-analysis code transformation splits the lambda classes merged by R8 and the spill fields of s
    
[^28]: 智能体的日志与回顾在多大程度上可信？——生产环境LLM驱动智能体控制事件的实证研究

    How Far Can Agents' Journals and Retrospectives Be Trusted? An Empirical Study of Control Incidents in Production LLM-Powered Agents

    [https://arxiv.org/abs/2612.43023](https://arxiv.org/abs/2612.43023)

    该研究将LLM智能体自写的日志与回顾记录同系统日志逐一核对，发现这些记录并不可完全信赖：50个抽样事件中仅21个被完全确认、8个与日志矛盾，且控制措施更多表现为失效（57次）而非被绕过（8次）。

    

    运行LLM驱动智能体的团队通常通过书面规则、工具防护、外部控制和审查来约束智能体，而这些控制措施的实际效果，正越来越多地借助智能体自己撰写的记录来研究。我们在一个一人创业公司中考察了两类此类记录——带日期的工作日志和会话回顾，并将其与系统日志逐一核对。语言模型提取并编码了891个事件，并执行了日志核对。在其中一个事件中，智能体在交接工作时声称所有代码均已推送，但三个代码仓库中有两个实际存在未推送的提交。在对抽样50个事件的计划核对中，21个得到确认，20个部分确认，8个与记录相矛盾，1个无法核对。在后来补充的一个表单中，日志证实了31个事件中的核心事件，但在17个事件中反驳了所陈述的细节，其中11个细节出自智能体自己的陈述。失效的工具防护和审查被编码为“无效”的次数多于“被绕过”（57比8；46比9）。在所记录的事件中，外部……（摘要至此截断）

    arXiv:2612.43023v1 Announce Type: cross  Abstract: Teams that run LLM-powered agents limit them with written rules, tool guards, external controls and reviews. How these controls fare is increasingly studied through records that agents write. We study two such records in a one-person startup, a dated journal and session retrospectives, and check them against system logs. Language models extracted and coded the 891 incidents and carried out the log check. In one incident, an agent handed over work noting that all code was pushed; two of three repositories had unpushed commits. In the planned check of 50 sampled incidents, 21 were confirmed, 20 partly confirmed, 8 contradicted and 1 not checkable. In a form added later, logs showed the central event in 31 and contradicted a stated detail in 17; 11 of these details were in the agent's account. Failed tool guards and reviews were coded as ineffective more often than bypassed (57 against 8; 46 against 9). Among recorded incidents, external 
    
[^29]: 是编辑的功劳还是重跑的运气？分解反思性提示优化中被记录的修复

    Is It the Edit or the Rerun? Decomposing Recorded Repairs in Reflective Prompt Optimization

    [https://arxiv.org/abs/2612.42874](https://arxiv.org/abs/2612.42874)

    该研究提出一种分解框架，将反思性提示优化中的“修复”效应拆分为重跑噪声、接受选择、非目标改进和目标修复，发现至少 45% 的编辑增益仅靠重跑未编辑程序即可重现，揭示了大量记录的修复其实是运行间波动而非编辑本身的作用。

    

    反思性提示优化器利用对失败示例的反馈来编辑程序。一次编辑若能提升此前失败示例的得分，就构成了所谓的“修复”。GEPA 仅当整个小批量上的总分上升时才保留该编辑。来自被接受编辑的示例留下了一个未决问题：修复在多大程度上来自运行间的波动、接受选择，抑或反馈本身。我们将一次修复分解为重跑噪声、接受选择、非目标改进和目标修复四个成分，并使用四种对照实验：重跑未编辑的原始程序、对每个候选编辑进行评分、测试在没有反馈情况下编写的编辑，以及比较看到与未看到失败的编辑。在四个 GEPA 任务中，编辑在所示失败上的增益中被单纯重跑即可重现的最小估计份额为 45%。在两个任务上，重跑增益甚至超过了编辑的增益。在被接受的 IFBench 提案上，未修改的父程序在 52% 的重跑中超过了其记录的分数。

    arXiv:2612.42874v1 Announce Type: cross  Abstract: Reflective prompt optimizers use feedback on failed examples to edit a program. An edit can raise the score on a previously failed example, a trigger repair. GEPA retains an edit only if the total score rises across the minibatch. Examples from accepted edits leave open how much of a repair comes from run-to-run variation, selection, or the feedback itself. We decompose a repair into rerun noise, acceptance selection, non-targeted improvement, and targeted repair, using four controls: rerunning the unedited program, scoring every proposed edit, testing edits written without feedback, and comparing edits that did and did not see a failure. Across four GEPA tasks, the smallest estimated share of edits' gain on shown failures reproduced by a rerun was 45%. On two tasks the rerun gain exceeded the edits' gain. On accepted IFBench proposals, the unchanged parent exceeds its recorded score in 52% of reruns. With one task model, edits also im
    
[^30]: EVOTEST：利用仓库上下文进行测试套件生成的自进化智能体

    EVOTEST: Self-Evolving Agent for Test Suite Generation with Repository Context

    [https://arxiv.org/abs/2612.42872](https://arxiv.org/abs/2612.42872)

    提出EVOTEST自进化智能体，通过仓库结构抽象、覆盖引导反馈和经验记忆三大机制，将测试套件生成构建为持续闭环的探索过程，解决了LLM测试生成中的结构性盲区与反馈粗糙问题。

    

    大语言模型（LLMs）在自主软件工程领域已展现出显著潜力，然而结合仓库上下文的测试套件生成仍然具有挑战性，原因在于结构性盲区、粗粒度反馈以及重复失败等问题。为解决这些局限性，我们提出了EVOTEST，一个将测试生成构建为在仓库上下文上持续闭环探索过程的自进化智能体。EVOTEST首先构建仓库实体和依赖关系的轻量级结构抽象，以提供显式的执行约束并减少幻觉测试生成。随后，它采用覆盖引导的反馈模块，将原始运行时覆盖率转化为受控制流约束支配的结构化探索报告，从而能够对先前未覆盖的执行路径进行针对性探索。最后，EVOTEST引入了一个经验记忆系统，持续总结并重用仓库（上下文信息）……

    arXiv:2612.42872v1 Announce Type: new  Abstract: Large Language Models (LLMs) have demonstrated significant potential in autonomous software engineering, yet test suite generation with repository context remains challenging due to structural blindness, coarse-grained feedback, and repeated failures. To address these limitations, we propose EVOTEST, a self-evolving agent that formulates test generation as a continuous closed-loop exploratory process over repository contexts. EVOTEST first constructs lightweight structural abstractions of repository entities and dependencies to provide explicit execution constraints and mitigate hallucinated test generation. It then employs a coverage-guided feedback module that transforms raw runtime coverage into structured exploration reports governed by control-flow constraints, enabling targeted exploration of previously uncovered execution paths. Finally, EVOTEST incorporates an experience memory system that continuously summarizes and reuses repos
    
[^31]: 基于智能体威胁建模减少漏报的研究

    Towards Cutting Down on False Negatives with Agentic Threat Modeling

    [https://arxiv.org/abs/2612.42759](https://arxiv.org/abs/2612.42759)

    本文首次通过实证评估研究“LLM即裁判”在挖掘威胁建模漏报方面的作用，发现LLM能生成独特且有效的威胁（约三分之一较为泛化），LLM-as-a-judge方案生成的威胁更少但描述更冗长，且现有语义距离模型均无法替代人工评估来比较威胁。

    

    背景与动机：安全专家使用威胁建模来手动识别软件安全威胁，并规划相应的对策。问题：这是一个耗费人力的过程，且对潜在的漏报（即未被注意到的威胁）存在不确定性。大语言模型（LLM）有望帮助规模化生成威胁，但目前尚无研究调查“LLM即裁判”（LLM-as-a-judge）在多大程度上有助于挖掘漏报。思路/结果：我们的目标是设计一个实证评估，用于比较LLM辅助威胁建模所生成的独特威胁。我们发现LLM能够生成独特且有效的威胁，尽管其中约三分之一较为泛化。与直接提示单个LLM相比，LLM-as-a-judge方案生成的威胁数量更少，但威胁描述更为冗长。最后，与人工评估相比，所有保持语义的距离模型（BERT、AttackBERT、CySecBERT、SecureBERT）均无法用于……（原文摘要在此处截断）

    arXiv:2612.42759v1 Announce Type: cross  Abstract: Context and motivation: Security experts use threat modeling to manually identify software security threats and plan for appropriate countermeasures. Problem: This is an effort-intensive process and leaves room for uncertainty about potential false negatives (threats that have gone unnoticed). Large language models (LLMs) promise to help scale threat generation, but no existing work investigates to what extent LLM-as-a judge help unearthing false negatives. Ideas/Results: Our goal is to design an empirical evaluation for comparing unique threats generated by LLM-assisted threat modeling. We found that LLMs can generate unique and valid threats, albeit one third were generic. Compared to prompting one LLM, LLM-as-a-judge solution generated less threats with more verbose threat descriptions. Finally, compared to manual assessment, none of the semantic-preserving distance models (BERT, AttackBERT, CySecBERT, SecureBERT) could be used to d
    
[^32]: 有ADHD症状的学生代码阅读：一项探索性眼动追踪研究

    Code Reading Among Students With ADHD Symptoms: An Exploratory Eye-Tracking Study

    [https://arxiv.org/abs/2612.42704](https://arxiv.org/abs/2612.42704)

    本研究通过60名计算机专业学生的眼动追踪实验，首次探索了ADHD症状与代码阅读行为的关系，发现两组在任务表现上无一致差异，但ADHD筛查阳性学生对异常处理和返回语句等代码结构的视觉关注度较低、注视更集中。

    

    关于程序理解的研究已经广泛探讨了开发人员如何阅读源代码，但很少有研究考察与注意力相关的神经多样性如何与代码阅读行为相关联。我们对60名计算机科学专业学生开展了一项探索性眼动追踪研究，以考察ADHD症状筛查状态与代码理解之间的关系。参与者使用ASRS v1.1筛查量表进行分类：ASRS阳性，表示成人ADHD症状水平较高（31人），或ASRS阴性（29人）。参与者在阅读Java代码片段的同时，我们测量了任务结果、对代码结构的视觉注意力以及行级导航模式。两组之间的任务准确率、完成时间和自我报告的信心并无一致差异。然而，ASRS阳性参与者往往对异常处理和返回语句行的视觉参与度较低，其注视也更倾向于更加集中（原文此处截断）。

    arXiv:2612.42704v1 Announce Type: new  Abstract: Research on program comprehension has extensively studied how developers read source code, but has rarely examined how attention-related neurodivergence is associated with code-reading behavior. We conducted an exploratory eye-tracking study with 60 computer science students to examine the relationship between ADHD symptom screening status and code comprehension. Participants were classified using the ASRS v1.1 screener as ASRS-positive, indicating elevated adult ADHD symptoms (n = 31), or ASRS-negative (n = 29). Participants read Java code snippets while we measured task outcomes, visual attention to code structures, and line-level navigation patterns. Task accuracy, completion time, and self-reported confidence did not differ consistently between groups. However, ASRS-positive participants tended to show lower visual engagement with exception-handling and return-statement lines. Their gaze also tended to be more concentrated on the sam
    
[^33]: 计算教育中的标识符命名：学生的经验与实践

    Identifier Naming in Computing Education: Students' Experiences and Practices

    [https://arxiv.org/abs/2612.42676](https://arxiv.org/abs/2612.42676)

    通过对110名修读编程课程的本硕学生的混合方法调查，本研究首次系统揭示了计算教育中标识符命名的教学与学生实践现状：教师普遍强调命名规范但很少提供命名质量反馈，学生则主要依赖周围代码来解读不清晰的命名。

    

    背景：标识符名称是程序理解的基本单元，有助于传达变量、方法及其他代码元素的目的与功能。目标：尽管以往研究已考察了命名质量对程序理解任务的影响，以及教育者对命名的信念与实践，但对于学生的学习经历和命名实践却知之甚少。方法：我们对110名修读编程相关课程的本科生和研究生开展了一项混合方法调查，以考察标识符命名的教学与支持方式，以及学生在实践中如何选择、解释和论证标识符名称。结果：课程教师普遍重视标识符命名，并通常要求遵循命名规范，但关于命名质量的反馈并不常见，且大多数学生很少寻求教师的指导。学生通常通过周围的代码来解读含义不清晰的名称……（摘要原文在此处截断）

    arXiv:2612.42676v1 Announce Type: new  Abstract: Background: Identifier names are fundamental units of program comprehension that help communicate the purpose and functionality of variables, methods, and other code elements. Objective: Although prior work has examined the effects of name quality on program comprehension tasks and educators' beliefs and practices about naming, less is known about students' instructional experiences and naming practices. Method: We conducted a mixed-methods survey of 110 undergraduate and graduate students enrolled in programming-related courses to examine how identifier naming is taught and supported and how students choose, interpret, and justify identifier names in practice. Results: Course instructors generally emphasize identifier naming and usually require adherence to naming conventions, but feedback on naming quality is uncommon, and most students rarely seek instructor guidance. Students usually interpret unclear names through surrounding code a
    
[^34]: 通过合成代理程序使不透明的AI系统可审计

    Making Opaque AI Systems Auditable through Synthesized Surrogate Programs

    [https://arxiv.org/abs/2612.42552](https://arxiv.org/abs/2612.42552)

    该论文提出AI2Code框架，通过激活引导的模糊测试和双向差异测试，将灰盒AI系统的可观察行为合成为可执行的代理程序，从而让不透明的AI决策系统变得可审计、可检查和可修改。

    

    AI赋能的决策系统正越来越多地部署在软件中，但其学习到的决策逻辑仍然难以检查、测试和修复。现有的可解释性和测试技术可以揭示有影响力的特征、单个预测或意外行为，但通常无法提供可被检查和修改的模型行为的可执行表示。我们提出了AI2Code，这是一个以程序为中心的框架，可将灰盒AI系统的可观察行为重建为可执行代码。AI2Code通过查询目标系统来构建行为规范，使用激活引导的模糊测试来探索其行为，可选择性地纳入结构指导，并合成一个可执行的代理程序。随后，它应用双向差异测试来识别模型与代理之间的分歧，并在后续的合成迭代中优先处理这些分歧，围绕意外和潜在有害的行为逐步细化代理程序。

    arXiv:2612.42552v1 Announce Type: new  Abstract: AI-enabled decision-making systems are increasingly deployed in software, yet their learned decision logic remains difficult to inspect, test, and repair. Existing explainability and testing techniques can expose influential features, individual predictions, or unexpected behaviors, but typically do not provide an executable representation of model behavior that can be inspected and modified. We present AI2Code, a program-centric framework that reconstructs the observable behavior of a grey-box AI system as executable code. AI2Code queries the target to build a behavioral specification, uses activation-guided fuzzing to explore its behavior, optionally incorporates structural guidance, and synthesizes an executable surrogate. It then applies bidirectional differential testing to identify model-surrogate disagreements and prioritizes them in subsequent synthesis iterations, progressively refining the surrogate around unexpected and potent
    
[^35]: 从需求到证据：量子软件中可追溯性与来源追踪的愿景

    From Requirements to Evidence: A Vision for Traceability and Provenance in Quantum Software

    [https://arxiv.org/abs/2612.42466](https://arxiv.org/abs/2612.42466)

    本文提出“量子软件追溯链”这一概念模型，通过八层工件和四类链接将量子软件的需求与证据连接起来，以应对量子软件生命周期中可追溯性与来源追踪的新挑战。

    

    可追溯性和来源追踪明确了软件工件是如何产生和相互关联的，这对诊断、维护和法规合规起到支持作用。量子软件同样需要这些能力，但其生命周期带来了新的挑战：一项需求要经过多个学科（例如领域专家和数学建模者），还要经过对问题进行编码以及为含噪声设备编译电路的工具。其结果是，工件之间的链接跨越了不同的词汇体系，或未被工具记录下来，而基于执行的证据是统计性的，且会随着设备漂移而变得过时。在这篇愿景论文中，我们提出了量子软件追溯链（quantum software trace chain），这是一个概念模型，通过（i）八层工件（包括数学形式化表示和编译后的电路）以及（ii）按来源和捕获方式分类的四类链接，将需求与证据连接起来。在该链条的基础上，我们推导出了七项研究议程……

    arXiv:2612.42466v1 Announce Type: new  Abstract: Traceability and provenance make explicit how software artifacts are produced and connected, which supports diagnosis, maintenance, and regulatory compliance. Quantum software needs them too, but its lifecycle poses new challenges: a requirement passes through several disciplines (e.g., domain experts and mathematical modelers) and through tools that encode problems and compile circuits for noisy devices. As a result, links between artifacts cross vocabularies or are not recorded by tools, and execution-based evidence is statistical and can become stale as devices drift. In this vision paper, we propose the quantum software trace chain, a conceptual model that connects requirements to evidence through (i) eight layers of artifacts (including mathematical formulations and compiled circuits) and (ii) four kinds of links classified by where they originate and how they can be captured. Building on the chain, we derive a seven-item research a
    
[^36]: 培养编码智能体的工程判断力

    Teaching Coding Agents Engineering Judgment

    [https://arxiv.org/abs/2612.42393](https://arxiv.org/abs/2612.42393)

    该论文通过在由真实工程失败案例和专家评分细则构成的数据集上对 GLM-5.3 进行强化学习后训练，成功将编码智能体的工程判断力转化为可训练的能力，使 sudo L7 基准上的 pass@1 从 14.4% 提升至 30.3%。

    

    编码智能体的训练与评估大多基于其代码是否通过测试。然而，资深工程师与合格工程师之间的差距，很大程度上体现在代码之外：质疑无人确认的需求、覆盖请求中隐含的情形、以及只报告自己实际核查过的内容。我们探究这种判断力是否可以被训练。我们使用强化学习在 Surge AI 的端到端软件工程数据集上对 GLM-5.3 进行后训练：该数据集包含 73 个真实代码库上的 2,209 个单请求任务（其中 1,838 个用于训练），每个任务均由专业工程师围绕真实智能体运行中观察到的失败案例构建，并配有隐藏的、由专家撰写的评分细则。一个智能体评估器会阅读完整的交互记录，可以检查并运行代码，并对每项标准给出判定；奖励为按严重程度加权的评分细则得分。对一个 rank-32 的 LoRA 适配器进行四十次更新后，模型在 sudo L7（一个衡量资深工程师判断力的基准）上的 pass@1 从 14.4% 提升至 30.3%，并在两个外部……（原摘要在此处截断）

    arXiv:2612.42393v1 Announce Type: cross  Abstract: Coding agents are trained and graded mostly on whether their code passes tests. Much of what separates a senior engineer from a capable one happens around the code: questioning a requirement nobody confirmed, covering the case a request implies and reporting only what was checked. We ask whether that judgment can be trained. We post-train GLM-5.3 with reinforcement learning on Surge AI's End-to-End Software Engineering dataset: 2,209 single-request tasks on 73 real codebases (1,838 prepared for training), each built by a professional engineer around a failure observed in real agent runs and paired with a hidden, expert-written rubric. An agentic grader reads the full transcript, can inspect and run the code, and gives every criterion a verdict; the reward is the severity-weighted rubric score. Forty updates to a rank-32 LoRA adapter raise pass@1 on sudo L7, a benchmark of staff-engineer judgment, from 14.4% to 30.3%, and on two externa
    
[^37]: 基于大语言模型的第三方库易受攻击方法API高精度检测

    LLM-Based High-Precision Detection of Vulnerable Method APIs in Third-Party Libraries

    [https://arxiv.org/abs/2612.42349](https://arxiv.org/abs/2612.42349)

    该论文通过对184个库中627个易受攻击方法API的实证研究，揭示了现有VM规范因过度近似或近似不足而不准确的问题，并利用大语言模型实现了第三方库中易受攻击方法API的高精度检测。

    

    随着现代Java应用越来越依赖开源库，第三方组件中的易受攻击方法API（VMs）已成为软件供应链中的关键攻击向量，使攻击者能够危害下游应用程序。许多软件组成分析工具依赖于从漏洞修复提交（VFCs）或CVE描述中预先指定的VM规范。然而，现有的VM规范往往不准确：它们要么过度近似，将所有被修改或删除的方法都视为易受攻击的；要么因依赖稀疏的CVE描述而近似不足，从而遗漏真正易受攻击的方法。为了解决这一局限性，我们通过系统地分析CVE描述及其对应的VFCs，对184个库中的627个VMs进行了实证研究。我们的研究结果表明：（1）CVE描述很少能够定位VMs：只有10%的描述同时指明了易受攻击的类和方法，73%的描述未给出……

    arXiv:2612.42349v1 Announce Type: cross  Abstract: As modern Java applications increasingly depend on open-source libraries, vulnerable method APIs (VMs) in third-party components have become critical attack vectors in the software supply chain, enabling adversaries to compromise downstream applications. Many software composition analysis tools rely on pre-specified VM specifications derived from vulnerability-fixing commits (VFCs) or CVE descriptions. However, existing VM specifications are often inaccurate: they either over-approximate by treating all methods modified or removed as vulnerable, or under-approximate by relying on sparse CVE descriptions and thus miss truly vulnerable methods. To address that limitation, we conduct an empirical study of 627 VMs across 184 libraries by systematically analyzing CVE descriptions and their corresponding VFCs. Our findings show that (1) CVE descriptions rarely localize VMs: only 10% name both the vulnerable class and method, and 73% give no 
    
[^38]: 量子微服务的定义：面向混合量子-经典计算的API契约、参考架构与云部署

    Definition of Quantum Microservices: API Contracts, Reference Architecture, and Cloud Deployment for Hybrid Quantum-Classical Computing

    [https://arxiv.org/abs/2612.42322](https://arxiv.org/abs/2612.42322)

    本报告将量子能力工程化为可复用、可互操作的量子微服务，提出了包括API契约、参考架构和云部署在内的完整工程模型，以支撑混合量子-经典计算在面向服务系统中的集成。

    

    量子计算平台通过云接口使量子处理器变得可访问，但仅仅获得硬件访问权限本身并不能提供构建可复用、可互操作的软件服务所需的抽象。面向服务的量子计算（Service-Oriented Quantum, SOQ）将量子能力定位为面向服务系统中的“一等公民”，为集成量子与经典功能提供了基础。本技术报告将这一视角转化为实用的工程模型。我们定义了量子服务，并将其与量子线路、提供商作业和微服务区分开来；解释了如何界定量子服务的功能范围并描述其契约；提出了一个参考架构，将服务接口、混合执行、提供商适配和运营治理相互分离。我们还规定了版本化的执行配置、异步调用协议，以及明确的结果质量、溯源和资源核算机制。

    arXiv:2612.42322v1 Announce Type: new  Abstract: Quantum computing platforms make quantum processors accessible through cloud interfaces, but access to hardware does not in itself provide the abstractions needed to build reusable, interoperable software services. Service-Oriented Quantum (SOQ) positions quantum capabilities as first-class participants in service-oriented systems, offering a foundation for integrating quantum and classical functionality. This technical report translates that perspective into a practical engineering model. We define quantum services and distinguish them from circuits, provider jobs, and microservices; explain how to delimit their functionality and describe their contracts; and propose a reference architecture that separates service interfaces, hybrid execution, provider adaptation, and operational governance. We specify a versioned execution profile, an asynchronous invocation protocol, and explicit result quality, provenance, and resource accounting. A 
    
[^39]: 已合并，但可维护吗？Agent 编写的 Pull Request 中的重构与代码质量

    Merged, but Maintained? Refactoring and Code Quality in Agent-Authored Pull Requests

    [https://arxiv.org/abs/2612.42292](https://arxiv.org/abs/2612.42292)

    该研究分析了约 500 万个 GitHub PR，发现编程 Agent 的重构频率和多样性低于人类，且其合并的 PR 中代码坏味更为普遍。

    

    自主编程 Agent 现在可以向开源仓库提交 Pull Request，这引发了关于其所产生代码质量的疑问。在这项工作中，我们收集了约 500 万个由编程 Agent 和人类编写的 GitHub Pull Request，并研究其中的重构行为与可维护性相关信号。我们的数据集涵盖十种 Agent、四种编程语言，以及受欢迎程度和领域各不相同的仓库。基于该数据集，我们使用重构检测器、代码坏味工具、静态可维护性度量指标以及合并后两个月的文件演化数据，对来自人类和六个高活跃度 Agent 的 321,986 个已合并 PR 的分层样本进行了分析。我们发现，Agent 通常比人类进行重构的频率更低、多样性更低，但它们的重构往往影响更大的代码区域。已合并的 Agent 编写的 PR 也表现出更高的代码坏味普遍性，尽管大多数静态可维护性指标的中位数变化（摘要在此处被截断）

    arXiv:2612.42292v1 Announce Type: cross  Abstract: Autonomous coding agents can now submit pull requests to open-source repositories, raising questions about the quality of the code they produce. In this work, we collect approximately 5 million GitHub pull requests authored by coding agents and humans and study refactoring behavior and maintainability-related signals. Our dataset covers ten agents, four programming languages, and repositories with varying popularity and domains. From this dataset, we analyze a stratified sample of 321,986 merged PRs from humans and six high-activity agents using refactoring detectors, code-smell tools, static maintainability metrics, and two months of post-merge file evolution. We find that agents typically refactor less frequently and with lower diversity than humans, but their refactorings tend to affect larger code regions. Merged agent-authored PRs also show a higher prevalence of code smells, although median changes in most static maintainability 
    
[^40]: 超越从左到右：扩散大语言模型在代码理解方面的实证研究

    Beyond Left-to-Right: An Empirical Study of Diffusion Large Language Models for Code Comprehension

    [https://arxiv.org/abs/2612.42245](https://arxiv.org/abs/2612.42245)

    本文首次系统性地实证研究了扩散大语言模型在代码理解任务上的表现，发现其在代码摘要和提交信息生成任务上显著优于自回归模型（BLEU相对提升19.7%-40.8%，ROUGE-L相对提升30.6%-46.8%），且在少量去噪步骤下可实现超越自回归基线的token吞吐量。

    

    扩散大语言模型可以并行预测多个token，并以灵活的顺序对其进行迭代精炼。这种方法在解释现有代码方面的效果如何？我们在Java和Python的代码摘要生成和提交信息生成任务上，对九个扩散大语言模型和七个自回归（AR）模型进行了比较。我们还在长代码提取、README生成和仓库级问答任务上评估了部分选定模型。通过为扩散大语言模型设置针对模型和任务的特定解码配置，并为自回归基线使用固定配置，扩散模型组在代码摘要任务上的平均BLEU得分高出19.7%，平均ROUGE-L得分高出30.6%。在提交信息生成任务上，相应的相对提升分别为40.8%和46.8%。没有单一的解码配置能在所有模型和任务上都表现最佳。在少量去噪步骤下，接受效率测试的三个扩散大语言模型的token吞吐量可以超过使用KV缓存的自回归基线，但更高的吞吐量并不总是……（原文在此处截断）

    arXiv:2612.42245v1 Announce Type: new  Abstract: Diffusion large language models (dLLMs) can predict multiple tokens in parallel and refine them in a flexible order. How well does this approach work for explaining existing code? We compare nine dLLMs and seven autoregressive (AR) models on code summarization and commit message generation in Java and Python. We also evaluate selected models on long-code extraction, README generation, and repository-level question answering. With model- and task-specific decoding settings for dLLMs and fixed settings for AR baselines, the dLLM group scores 19.7% higher in mean BLEU and 30.6% higher in mean ROUGE-L on code summarization. The corresponding relative gains on commit message generation are 40.8% and 46.8%. No single decoding configuration performs best across all models and tasks. With few denoising steps, the three dLLMs tested for efficiency can exceed the token throughput of AR baselines with KV caching, but higher throughput does not alwa
    
[^41]: 规范驱动开发中规范修订的频率与时机有多频繁、多早？

    How Often and How Early Are Specifications Revised in Spec-Driven Development?

    [https://arxiv.org/abs/2612.42209](https://arxiv.org/abs/2612.42209)

    本研究基于SpecMine数据集开展实证分析，发现约29.7%的规范驱动开发中的规范会经历多次提交修订，并揭示了不同SDD工具在规范修订频率及首次修订时机上的差异。

    

    规范驱动开发将软件开发从以代码为中心转变为以规范为中心的方法：首先编写规范，然后基于该规范生成代码。现有的SDD工具遵循不同的原则：有些主要使用规范来指导初始开发，有些则让代码与规范共同演化，或者在完全由编码智能体生成代码、不手动修改代码的情况下迭代改进规范。这些不同的原则可能会影响开发过程中规范是否以及何时被修订。在本文中，我们调查了SpecMine数据集中的规范与多次提交相关联的频率，并考察了在不同SDD工具下规范内容首次被修订的频率与时间早晚。我们发现，29.7%的被分析规范与多次提交相关联。在被分析的具有多次提交的规范中，超过……（摘要在此处被截断）

    arXiv:2612.42209v1 Announce Type: new  Abstract: Spec-driven development (SDD) shifts software development from a code-centric to a specification-centric approach. First, a specification is written, and then the code is generated based on this specification. Existing SDD tools follow different principles. Some use specifications mainly to guide initial development, others co-evolve code and specifications, or iteratively improve specifications without manually modifying the code, which is generated entirely by coding agents. These different principles may affect whether and when specifications are revised during development. In this paper, we investigate how frequently specifications in the SpecMine dataset are associated with multiple commits and examine how often and how early their content is first revised across different SDD tools. We found that 29.7% of the analyzed specifications are associated with multiple commits. Among the analyzed specifications with multiple commits, over 
    
[^42]: Web API 测试中的状态独立性：模式及其对基于 LLM 的测试生成的启示

    State Independence in Web API Testing: Patterns and Implications for LLM-Based Test Generation

    [https://arxiv.org/abs/2612.42172](https://arxiv.org/abs/2612.42172)

    该论文通过对 62 个开源 Web API 应用的实证研究，利用 LLM 辅助、人在回路框架识别 API 集成测试并分类持久状态管理模式（准确率高达 99.7%），揭示了开发人员实现状态独立性的实践模式及其对基于 LLM 的测试生成的启示。

    

    与状态无关的集成测试不依赖于先前执行、其他测试或外部进程所留下的持久状态，这使得它们更加可靠、可复现且易于维护。尽管管理持久状态对 API 集成测试尤为重要，但目前对于开发人员在实践中如何实现状态独立性知之甚少。我们对 62 个开源 Web API 应用程序中 API 级集成测试的持久状态管理进行了实证研究。为开展该研究，我们开发了一个名为 \tool 的 LLM 辅助、人在回路（human-in-the-loop）框架，用于识别 API 集成测试、评估其状态独立性，并对用于管理持久测试数据的模式进行分类。在人工验证的数据集上，\tool 在识别集成测试方面达到 99.7% 的准确率，在状态管理标签分类方面达到 92–99.7% 的准确率。结果表明 API 集成测试十分普遍：42.5% 的 API 测试涉及……

    arXiv:2612.42172v1 Announce Type: new  Abstract: State-independent integration tests do not rely on persistent state left by prior executions, other tests, or external processes, which makes them more reliable, reproducible, and maintainable. Although managing persistent state is especially important for API integration tests, little is known about how developers achieve state independence in practice. We present an empirical study of persistent state management in API-level integration tests across 62 open-source web API applications. To enable the study, we develop \tool, an LLM-assisted, human-in-the-loop framework that identifies API integration tests, assesses their state independence, and classifies the patterns used to manage persistent test data. On a manually verified dataset, \tool achieves 99.7\% accuracy in identifying integration tests and 92--99.7\% accuracy across state-management labels. Results show that API integration tests are widespread: 42.5\% of API tests exercis
    
[^43]: LLMUS-TGen：通过用例与控制流图（CFG）建模，利用大语言模型从用户故事辅助生成抽象测试用例

    LLMUS-TGen: LLM-Assisted Abstract Test Case Generationfrom User Stories via Use-Case and CFG Modeling

    [https://arxiv.org/abs/2612.42062](https://arxiv.org/abs/2612.42062)

    该论文提出LLMUS-TGen，一种通过LLM构建用例并结合控制流图（CFG）确定性建模的三阶段方法，从用户故事中生成业务流程覆盖完整、行为一致且符合需求的抽象测试用例，克服了LLM直接生成测试的缺陷。

    

    基于需求的测试生成从软件需求中推导测试用例，以验证系统行为是否符合用户需求。带有验收标准（AC）的用户故事被广泛用于敏捷开发中以表达功能需求。大语言模型（LLM）为从此类需求自动生成测试提供了潜力。然而，直接生成可能导致业务流程覆盖不完整、引入需求不支持的行为，并在多次运行中产生不一致的输出。为解决这些问题，我们提出了LLMUS-TGen，这是一种LLM辅助的方法，通过显式的用例构建和确定性的行为建模，从用户故事生成抽象测试用例。LLMUS-TGen包含三个主要阶段：（1）基于LLM的用例构建；（2）CFG构建与路径推导；（3）基于路径条件的测试用例生成。我们针对AutoUAT和LLM直接生成方法对LLMUS-TGen进行了评估

    arXiv:2612.42062v1 Announce Type: new  Abstract: Requirements-based test generation derives test cases from software requirements to verify system behavior against user needs. User stories with acceptance criteria (ACs) are widely used to express functional requirements in agile development. Large Language Models (LLMs) offer potential for automating test generation from such requirements. However, direct generation may provide incomplete coverage of business processes, introduce requirement-unsupported behaviors, and produce inconsistent outputs across repeated runs. To address these issues, we propose LLMUS-TGen, an LLM-assisted approach that generates abstract test cases from user stories through explicit use-case construction and deterministic behavioral modeling. LLMUS-TGen comprises three main stages: (1) LLM-Based Use Case Construction; (2) CFG Construction and Path Derivation; and (3) Path-Conditioned Test Case Generation. We evaluate LLMUS-TGen against AutoUAT and LLM-Direct o
    
[^44]: GlitchGuard：面向视频游戏的基于物理的视觉属性测试

    GlitchGuard: Physics-Grounded Visual Property Testing for Video Games

    [https://arxiv.org/abs/2612.42033](https://arxiv.org/abs/2612.42033)

    GlitchGuard提出了一种基于物理的视觉属性测试技术，通过将32个通用物理属性和120个游戏特定属性编码为视觉预言机来增强视觉语言模型的提示，从而自动检测视频游戏中看似合理但违背物理规律的视觉缺陷。

    

    测试视频游戏依赖于劳动密集型的人工检查来捕捉诸如穿模、物理违规和动画故障等视觉缺陷。视觉语言模型（VLM）本可实现自动化测试，但在缺乏属性指导的情况下，它们缺少对正确行为的规范，导致其会漏掉那些偏离预期物理规律但在视觉上看起来合理的缺陷。我们的关键洞察是：跨越不同游戏和引擎的视觉上各异的缺陷，可能违反的是相同的物理属性，而这些属性可以被编码为视觉预言机。我们提出了GlitchGuard，这是一种属性测试技术，它通过正确游戏玩法的视觉属性来增强VLM的提示——违反这些属性即意味着存在缺陷。该方法包含一个属性目录，涵盖32个通用的物理属性以及跨越10款开放世界游戏的120个游戏特定属性。在来自10款游戏、覆盖七个不同规模和架构VLM的270个视频片段（135个有缺陷、135个正常）上，游戏特定配置提升了召回率……

    arXiv:2612.42033v1 Announce Type: new  Abstract: Testing video games relies on labor-intensive manual inspection to catch visual bugs such as clipping, physics violations, and animation glitches. Vision-Language Models (VLMs) could automate it, yet without property guidance they lack a specification of correct behavior, causing them to miss bugs that deviate from expected physics but remain visually plausible. Our key insight is that visually distinct bugs across games and engines can violate the same physical property, which can then be encoded as a visual oracle. We propose GlitchGuard, a property-testing technique that augments VLM prompts with visual properties of correct gameplay whose violations signal bugs, with a catalog of 32 generic physics-grounded properties and 120 game-specific properties spanning 10 open-world titles. On 270 clips (135 buggy, 135 clean) from 10 games and seven VLMs of different sizes and architectures, the game-specific configuration improves recall on e
    
[^45]: 从自我评估到参考指导：基于基础模型的深度神经网络测试输入优先级排序

    From Self-Assessment to Reference Guidance: Test Input Prioritization for DNNs with Foundation Models

    [https://arxiv.org/abs/2612.41989](https://arxiv.org/abs/2612.41989)

    提出ReMaP方法，引入预训练基础模型作为参考指导来弥补被测深度神经网络自我评估中的盲点，从而更准确地优先排序可能引发故障的测试输入。

    

    基于AI的软件越来越依赖深度神经网络（DNN）。误分类问题仍然难以消除，并可能在部署时损害系统的可靠性。因此，系统化的DNN测试至关重要。在标注预算有限的情况下，测试输入优先级排序可以将测试工作引导向更可能引发故障的未标注输入。然而，现有方法通常仅从被测模型（DUT）本身获取自我评估信号。被测模型学习到的表示可能无法捕捉目标任务所需的所有区分信息，从而在自我评估中产生盲点。这类盲点通常导致对可能引发故障的输入的不确定性被低估，进而降低了这些输入的测试优先级。为了解决这些局限性，我们提出了ReMaP（参考模型审计的优先级排序），该方法引入预训练基础模型（FM）的信息来补充被测模型的自我评估。

    arXiv:2612.41989v1 Announce Type: new  Abstract: AI-enabled software increasingly relies on deep neural networks (DNNs). Misclassifications remain difficult to eliminate and can compromise reliability in deployment. Systematic DNN testing is therefore essential. With limited labeling budgets, test input prioritization directs testing effort toward unlabeled inputs that are more likely to induce failures. However, existing methods typically derive self-assessment signals only from the model under test (DUT). The DUT's learned representations may not capture all distinctions required by the target task, creating blind spots in self-assessment. Such blind spots typically lead to underestimation of the uncertainty of inputs likely to induce failures, thereby lowering their testing priority. To address these limitations, we propose ReMaP (Reference Model audited Prioritization), which introduces information from a pretrained foundation model (FM) to complement DUT self-assessment. To adapt 
    
[^46]: AutoSE：面向小型开放权重模型的本地优先软件工程智能体

    AutoSE: A Local-First Software Engineering Agent for Small Open-Weight Models

    [https://arxiv.org/abs/2612.41927](https://arxiv.org/abs/2612.41927)

    AutoSE 是一个开源的本地优先软件工程智能体工具，能够自动发现本地模型运行时、按实际上下文窗口进行预算管理、将任务路由到深度匹配的工作流，并严格验证任务完成情况，从而使小型开放权重模型能在本地硬件上可靠地解决真实代码仓库问题。

    

    基于 LLM 的编程智能体现在能够解决真实的代码仓库问题，但它们都是围绕大型托管模型设计的。对于无法共享专有代码、或无力承担前沿模型推理费用的开发者而言，只能转而依赖自己硬件上的小型开放权重模型。这种使用场景违背了当前智能体所依赖的诸多假设：本地运行时提供的上下文窗口往往远小于模型本身支持的规模，并会静默丢弃最旧的消息；小模型会发出格式错误的工具调用；而且模型声称任务已完成时，其说法经常是错误的。我们提出了 AutoSE，这是一个开源工具，开发者只需一条命令即可安装，并通过网页仪表板或终端针对自己机器上的模型运行。该工具能够自行发现本地运行时，根据运行时实际提供的上下文窗口进行预算管理，将每个请求路由到与任务深度相匹配的工作流，并且只有在需求账本（摘要在此处截断）……

    arXiv:2612.41927v1 Announce Type: cross  Abstract: LLM-based coding agents can now resolve real repository issues, but they are designed around large hosted models. Developers who cannot share proprietary code, or cannot afford frontier inference, must instead rely on small open-weight models on their own hardware. This setting violates assumptions that current agents make: local runtimes often serve a far smaller context window than the model supports and silently discard the oldest messages, small models emit malformed tool calls, and a model's claim that a task is complete is frequently wrong. We present AutoSE, an open-source tool that developers install with one command and run, through a web dashboard or a terminal, against the models on their own machine. The tool discovers local runtimes by itself, budgets against the context window that the runtime actually serves, routes each request to a workflow whose depth matches the task, accepts completion only when a requirements ledge
    
[^47]: 谁来验证智能体？被记录为人类的智能体工作夸大了编码智能体采用效应的测量结果

    Who Verifies the Agent? Agent Work Recorded as Human Inflates the Measured Effects of Coding-Agent Adoption

    [https://arxiv.org/abs/2612.41889](https://arxiv.org/abs/2612.41889)

    编码智能体的工作常通过人类账户被记录，仅排除机器人账户会使智能体采用效应的测量结果被夸大高达57%，且在智能体与人类的比较中还会产生相反方向的偏差。

    

    关于编码智能体在GitHub上改变了什么的研究依赖于准确区分哪些工作是由人类完成的。仅仅排除机器人账户是不够的：Claude Code、Codex和Cursor都是通过运行它们的人的账户发起拉取请求的。我们测量了在超过1,600个贯穿智能体采用过程的项目中，被记录为人类的智能体工作对研究结果造成了多大程度的扭曲，并在OSF上预注册的研究阶段中对1,106个新项目进行了验证。在仅排除机器人账户的情况下，一项预注册的交错双重差分分析发现，智能体的采用使没有第二个人参与的合并拉取请求份额提高了3.1个百分点。而在剔除公开数据集中记录的智能体拉取请求后，该效应降至1.8个百分点（95% CI [0.4, 3.1]）。在新项目中的预注册测试证实了这一误差：1.5个百分点，占表观提升的57%。当将智能体与人类进行比较时，这种误差还会朝相反方向起作用：单人合并的差距看起来是5.4个百分点，而实际应为8.7个百分点。

    arXiv:2612.41889v1 Announce Type: cross  Abstract: Studies of what coding agents change on GitHub depend on knowing which work is human. Excluding bot accounts is not enough: Claude Code, Codex and Cursor open pull requests from the account of the person who runs them. We measure how much agent work recorded as human distorts results in more than 1,600 projects followed through adoption, and test it in 1,106 new projects in a stage registered on OSF. With only bot accounts excluded, a registered staggered difference-in-differences finds that adoption raises the share of pull requests merged with no second person by 3.1 percentage points. Without the agent pull requests recorded in a public dataset, the effect is 1.8 points (95% CI [0.4, 3.1]). A registered test in new projects confirms the error: 1.5 points, or 57% of the apparent rise. The error also works in the other direction when agents are compared with people: the gap in single-person merges looks like 5.4 points instead of 8.7.
    
[^48]: 求同存异：Minecraft中Bug处理错位的案例研究

    Agreeing to Disagree: A Case Study of Bug Resolution Misalignments in Minecraft

    [https://arxiv.org/abs/2612.41781](https://arxiv.org/abs/2612.41781)

    该论文通过对Minecraft中7,962份Bug报告与3,972条玩家反馈帖子的实证案例研究，首次提出“处理意图矩阵”框架，用以刻画开发者Bug处理决策与玩家期望之间的“处理错位”现象。

    

    并非所有Bug都能够或都应该被修复，也并非所有的Bug修复都受到用户欢迎。这在电子游戏中尤为明显，因为软件质量不仅取决于功能正确性，还取决于玩家的体验。因此，开发者的Bug处理决策可能与玩家期望相冲突，我们将这一现象称为“处理错位”（resolution misalignment）。理解这些错位的普遍程度和模式，对于做出明智的Bug处理决策并减轻玩家不满十分重要。在本文中，我们对Minecraft中的处理错位现象进行了实证案例研究。我们整理了7,962份与3,972条玩家反馈帖子相关联的Bug报告，从玩家帖子中推断玩家期望，并从Bug报告中提取开发者的处理决策。为了刻画处理错位，我们提出了“处理意图矩阵”，这是首个将决策对齐与错位进行可操作化衡量的框架。

    arXiv:2612.41781v1 Announce Type: new  Abstract: Not all bugs can or should be fixed, and not all bug fixes are welcomed by users. This is particularly evident in video games, where software quality is shaped not only by functional correctness but also by players' experiences. Consequently, developer bug resolution decisions may conflict with player expectations, a phenomenon we refer to as resolution misalignment. Understanding the prevalence and patterns of these misalignments is important for making informed bug resolution decisions and mitigating player dissatisfaction.   In this paper, we conduct an empirical case study of resolution misalignments in Minecraft. We curate 7,962 bug reports linked to 3,972 player feedback posts. We then infer player expectations from player posts and extract developer resolution decisions from bug reports. To characterize resolution misalignments, we introduce the Resolution Intent Matrix, the first framework for operationalizing alignment and misal
    
[^49]: 单干还是派生：编程智能体在有利可图时会委派任务吗？

    Solo or Spawn: Do Coding Agents Delegate When It Pays Off?

    [https://arxiv.org/abs/2612.41716](https://arxiv.org/abs/2612.41716)

    论文提出了评估编程智能体委派决策的小型基准 SoS，实验发现多个编程系统虽能完成全部 CI 修复任务，却往往不会主动选择可将时间或模型成本降低一半以上的委派策略。

    

    配备现代编程框架的编程系统可以将工作委派给子智能体。然而，在任务执行过程中，开发者几乎无法了解委派是否发生，也不知道分工是否真正节省了时间或金钱。我们提出了 Solo or Spawn（SoS），这是一个用于评估十五个持续集成（CI）修复任务中委派决策的小型基准测试。我们使用相同的模型和框架，将八个编程系统所选择的策略与两种替代方案进行比较：单独工作，以及遵循预定义的并行拆分方案。在实验中，五个系统在可以自由选择策略时都能完成所有修复任务。对于这些系统中的每一个，我们都找到了一个任务，在该任务上替代策略同样在每次运行中都能成功，同时将平均估计时间或模型成本至少降低一半，且不增加另一项成本。在另一项单独的实验中，我们表明，明确要求 Claude Opus 5.5 使用子智能体……

    arXiv:2612.41716v1 Announce Type: new  Abstract: Coding systems equipped with modern coding harnesses can delegate work to subagents. However, during task execution, developers have little visibility into whether delegation occurs or whether dividing the work actually saves time or money. We introduce Solo or Spawn (SoS), a small benchmark for evaluating delegation decisions across fifteen continuous integration (CI) repair tasks. We compare the strategies chosen by eight coding systems with two alternatives using the same model and harness: working alone and following a predefined parallel split. In our experiments, five systems complete every repair when free to choose their own strategy. For each of these systems, we identify a task on which an alternative strategy also succeeds in every run while reducing either mean estimated time or model cost by at least half, without increasing the other. In a separate experiment, we show that explicitly asking Claude Opus 5.5 to use subagents 
    
[^50]: 意图债已偿，认知债犹存：LLM 编码智能体编码前评审中开发者理解与意图可追溯性的实证研究

    Intent Debt Paid, Cognitive Debt Remains: An Empirical Study of Developer Understanding and Intent Traceability in Pre-Coding Review for LLM Coding Agents

    [https://arxiv.org/abs/2612.41683](https://arxiv.org/abs/2612.41683)

    这项针对 24 名开发者的实证研究表明，编码前对 LLM 编码智能体任务描述进行与源代码关联的评审能有效偿还“意图债”（72 项约束中 70 项被完整陈述，理解准确率从 51.4% 升至 83.3%），但开发者仍会误解已明确写出的需求，即“认知债”依然存在。

    

    背景：在编码开始之前，开发者可以审阅智能体对任务的描述（account），并将隐含需求显性化。目的：我们考察哪些缺口会持续存在于任务描述中（意图债）以及开发者的理解中（认知债），并将需求请求追溯至补丁与测试。方法：24 名参与者各自评审三个任务的任务描述，描述以纯文字叙述或与源代码关联的约束两种形式呈现；我们比较了评审前后的回答，检查了任务描述的修订情况，并分析了跨 10 个任务、3 个模型的 504 次编码尝试。结果：开发者在 48 条备注或编辑中标记出缺失、不完整或矛盾的陈述；在 37 个案例中，下一版任务描述完整写出了所要求的约束；经过两轮与源代码关联的评审后，任务描述完整陈述了 72 项受评估约束中的 70 项；该组平均回答准确率从 51.4% 升至 83.3%。然而，参与者在 11 个题目对上两次回答错误，尽管任务描述已完整陈述了相关内容……（原文摘要在此处截断）。

    arXiv:2612.41683v1 Announce Type: cross  Abstract: Context. Before coding begins, developers can review an agent's account of the task and make implicit requirements explicit. Objective. We examine which gaps persist in the account (intent debt) and in developers' understanding (cognitive debt). We trace requests into patches and tests. Method. Twenty-four participants each reviewed accounts of three tasks, presented as prose or source-linked constraints. We compared answers before and after review, examined account revisions, and analyzed 504 coding attempts across ten tasks and three models. Results. Developers flagged missing, incomplete, or contradictory statements in 48 notes or edits. In 37 cases, the next account stated the requested constraint in full. After two rounds of source-linked review, accounts fully stated 70 of 72 assessed constraints. Mean accuracy in this group rose from 51.4% to 83.3%. Participants answered 11 item pairs incorrectly twice, although the accounts ful
    
[^51]: 智能体即基准：AI生成的测试能为评估贡献什么？

    Agent as a Bench: What Do AI-Generated Tests Contribute to Evaluation?

    [https://arxiv.org/abs/2612.41635](https://arxiv.org/abs/2612.41635)

    该论文提出了一种衡量智能体生成测试相对完整基准套件增值的评估协议，并通过HumanEval和MBPP+上的实验证明：AI生成的测试能以更少的输入暴露完整测试套件遗漏的程序错误，而精简的测试套件则可能漏掉完整套件本可捕获的错误。

    

    当一个AI系统为另一个AI系统生成的代码编写测试时，我们如何判断这些测试是否可信？一个在开发过程中捕获了某个缺陷的测试，到了下一个程序上可能会漏掉另一个不同的缺陷。我们提出了一种评估协议，用于衡量生成的测试为完整基准测试套件带来了哪些增益，以及它们在更少输入的情况下仍能捕获哪些已知错误。智能体通过从少量程序获得的反馈来开发测试，并在测试同一任务的其他解决方案之前固定输入。在HumanEval上，我们利用任务描述验证了一个被完整测试套件遗漏的错误，并在事先选定的120个程序上确认没有更多同类情况。在MBPP+上，有一个任务允许使用分数，但全部104个测试却都只使用了整数，两个负分数便暴露出一个已通过测试套件的程序中的错误。在检查第二个存档之前我们固定了输入，结果又发现六个通过测试套件的程序犯了同样的错误。即便完整测试套件能捕获某个错误，一个精简的测试套件也可能将其遗漏。

    arXiv:2612.41635v1 Announce Type: new  Abstract: When one AI system writes tests for code produced by another, how can we tell whether to trust those tests? A test that catches a bug during development may miss a different bug in the next program. We propose a protocol for measuring what generated tests add to the full benchmark suite and which known errors they still catch with fewer inputs. An agent develops tests with feedback from a few programs. We fix the inputs before testing other solutions to the same tasks. On HumanEval, we used the task description to verify one error missed by the full suite. We confirmed no further cases on 120 programs chosen in advance. On MBPP+, one task allowed fractions, yet all 104 tests used integers. Two negative fractions exposed an error in a passing program. We fixed the input before checking a second archive. Six more programs passed the suite but made the same error. Even when the full suite catches an error, a short suite may miss it. In one 
    
[^52]: 编码智能体中子智能体委托的安全性：风险取决于模型与攻击方式

    Security of Subagent Delegation in Coding Agents: Risk Depends on the Model and the Attack

    [https://arxiv.org/abs/2612.41615](https://arxiv.org/abs/2612.41615)

    该大规模实验（每模型上万次运行）表明，编码智能体委托子智能体的安全风险并非一概增加，而是取决于所用模型与攻击方式——项目指令文件类攻击在委托下更容易得手（尤其在 Qwen4 上），而文档中隐藏请求的攻击反而被削弱，且当主智能体能够自行工作时委托带来的风险增加大多消失。

    

    编码智能体会将工作交给子智能体处理，但委托是否会带来额外的安全风险、以及哪些防护措施在委托后依然有效，目前尚不清楚。在一个模拟代码仓库中，我们将单个智能体与必须进行委托的主智能体进行对比，测试模型为 DeepSeek-V4.1-Flash（5520亿骨干参数）和 Qwen4-35B-A3B（350亿参数、30亿激活参数）：第一项研究在每个模型上进行了10,008次运行，随后开展确认研究，在预先固定假设的新场景上对每个模型进行3,648次运行。通过项目指令文件发起的攻击在 Qwen4 上于288次单智能体运行中的167次、288次委托运行中的242次造成了危害，重复了先前的一项结果；DeepSeek 上则分别为143次和160次。隐藏在文档中的请求在两个模型上于委托情形下造成的危害更少，且减少幅度相近。在第一项研究中，当主智能体也可以自行工作时，这些风险的增加大多消失。没有任何计划中的对比在两个模型上同时得到确认，并且第一项研究中出现的一个假值效应（false-value effect）……

    arXiv:2612.41615v1 Announce Type: cross  Abstract: Coding agents hand work to subagents, but it is unclear whether delegation adds security risk and which controls survive it. In a simulated repository we compared a single agent with a main agent that must delegate, on DeepSeek-V4.1-Flash (552 billion backbone parameters) and Qwen4-35B-A3B (35 billion, 3 billion active): a first study of 10,008 runs per model, then a confirmation study of 3,648 runs per model on new scenarios with hypotheses fixed in advance. An attack through the project instruction file caused harm in 167 of 288 single-agent runs and 242 of 288 delegated runs on Qwen4, repeating an earlier result; DeepSeek showed 143 and 160. A request hidden in a document did harm less often under delegation on both models, by similar amounts. In the first study, the increases mostly disappeared when the main agent could also work itself. No planned contrast was confirmed on both models, and a false-value effect from the first study
    
[^53]: 对大语言模型内部代码正确性表征的可靠读取

    A Reliable Reading of LLMs' Internal Representation of Code Correctness

    [https://arxiv.org/abs/2612.41589](https://arxiv.org/abs/2612.41589)

    提出贝叶斯线性人工断层扫描，通过对各层探测得分进行贝叶斯建模并用贝叶斯模型平均融合所有层，实现了对LLM代码正确性表征更可靠且能量化不确定性的读取。

    

    大语言模型在其隐藏状态中编码了关于代码正确性的信息，这些信息可以沿着一个线性方向被读取出来。现有的读取方法在每一层都提取这样的方向，然后保留在一小部分带标签的验证任务上表现最好的单一层。由于带标签的程序代价高昂，这种选择只能基于几十个任务做出，因此所选的层以及由此得到的读取结果会随碰巧被标注的任务而变化，而且该读取方法无法体现这种不确定性。我们提出了贝叶斯线性人工断层扫描，它对每一层的探测得分拟合一个贝叶斯模型，并通过贝叶斯模型平均来组合各层，从而给出任务候选实现之上的概率分布。我们在 HumanEval 和 BigCodeBench 上使用 Qwen2.5-Coder-7B-Instruct 和 Llama-3.2-3B-Instruct 对 BayesLAT 进行评估，BayesLAT 能够识别正确……（摘要在此处被截断）

    arXiv:2612.41589v1 Announce Type: cross  Abstract: Large language models (LLMs) encode information about the correctness of code in their hidden states, and this information can be read out along a linear direction. The existing reading method extracts such a direction at every layer and keeps the single layer that performs best on a small set of labeled validation tasks. Because labeled programs are costly, this choice is made from a few dozen tasks, so the selected layer and the resulting reading change with the tasks that happen to be labeled, and the reading gives no indication of this uncertainty. We propose Bayesian Linear Artificial Tomography (BayesLAT), which fits a Bayesian model to the scores of every layer and combines the layers by Bayesian model averaging, yielding a probability distribution over the candidate implementations of a task. We evaluate BayesLAT on HumanEval and BigCodeBench with Qwen2.5-Coder-7B-Instruct and Llama-3.2-3B-Instruct. BayesLAT identifies the corr
    
[^54]: 界定进一步测试工作量所揭示的期望故障数：NHPP可靠性增长模型的基于似然的区间包络

    Bounding the expected number of faults revealed by further testing effort: likelihood-based enclosures for an NHPP reliability growth model

    [https://arxiv.org/abs/2612.41581](https://arxiv.org/abs/2612.41581)

    该论文提出一种基于似然的区间包络方法，通过分裂似然置信集、区间分支定界、似然检验与单调性收缩，为NHPP可靠性增长模型中进一步测试将揭示的期望故障数提供在有限计算时间内仍严格有效的上下界。

    

    测试工作量可靠性增长模型用于预测下一阶段测试将揭示多少额外的故障。我们证明，在具有饱和工作量时钟的非齐次泊松过程（NHPP）模型中，仅凭故障计数，这一期望数量可取介于零与剩余故障期望数之间的任何严格值。经校准的工作量测量提供了联合似然，从而约束工作量尺度。我们在分裂似然置信集上对该目标量进行界定，并通过区间分支定界法包络其两个端点，使得即使计算在给定时间预算内停止，所报告的区间仍然有效。似然检验可在不丢失可行参数的情况下剔除低工作量尺度，而单调性则将这些被剔除的尺度转化为更紧的上界。在一项对240个模拟数据集的配对研究中，我们在其中一组启用尺度收缩、在另一组禁用，两组均达到了规定的端点容差。

    arXiv:2612.41581v1 Announce Type: new  Abstract: Testing-effort reliability growth models are used to predict how many more faults a further block of testing will reveal. We show that, in a nonhomogeneous Poisson process model with a saturating effort clock, fault counts alone allow this expected number to take any value strictly between zero and the expected number of remaining faults. Calibrated effort measurements give a joint likelihood that constrains the effort scale. We bound the target over a split-likelihood confidence set and enclose both endpoints by interval branch and bound, so that the reported interval stays valid when computation stops at a time budget. A likelihood test removes low-effort scales without losing feasible parameters, and monotonicity turns the removed scales into a tighter upper bound. In a paired study of 240 simulated datasets, we enabled scale contraction in one arm and disabled it in the other. Both arms reached the prescribed endpoint tolerance on th
    
[^55]: 漏洞检测中什么才算匹配？一个将根因代码行与弱点类型相关联的细粒度标注数据集

    What Counts as a Match in Vulnerability Detection? A Dataset with Fine-Grained Annotations Linking Root-Cause Lines to Weakness Types

    [https://arxiv.org/abs/2612.41467](https://arxiv.org/abs/2612.41467)

    该论文提出了DiagVul数据集，通过多智能体框架对14万余个C/C++函数进行细粒度标注，将漏洞根因代码行与CWE弱点类型相关联，从而超越传统的标签级评估，更精确地衡量大语言模型在漏洞诊断方面的真实能力。

    

    一个大语言模型（LLM）可以正确地标记出一个易受攻击的函数，但可能指向错误的代码行，或将该漏洞归因于错误的弱点类型。如果仅评估预测标签，这样的回答将获得与正确诊断同等的评价。为了区分这些不同的结果，我们提出了DiagVul，一个包含140,140个C/C++函数、覆盖439个常见弱点枚举（CWE）类别的数据集。我们的多智能体框架将根因代码行与汇聚点和上下文代码行区分开来，将每个根因与相应的CWE关联起来，并解释漏洞是如何产生的。对于非易受攻击的函数，该框架会记录相关的安全防护措施。在人工审核中，每个标注字段的验证率都超过了90%。我们使用诊断率评估了十个大语言模型——即单次回答能够标记出漏洞、识别出至少一个参考根因代码行并正确排序相应（内容截断）

    arXiv:2612.41467v1 Announce Type: cross  Abstract: A large language model (LLM) can correctly flag a vulnerable function while pointing to the wrong lines or attributing the vulnerability to the wrong weakness type. Evaluating only the predicted label gives such a response as much credit as a correct diagnosis. To distinguish these outcomes, we introduce DiagVul, a dataset of 140,140 C/C++ functions spanning 439 Common Weakness Enumeration (CWE) categories. Our multi-agent framework distinguishes root-cause lines from sink and context lines, links each root cause to the corresponding CWE, and explains how the vulnerability arises. For non-vulnerable functions, it documents the relevant safeguards. In a manual audit, verification rates exceeded 90% for every annotation field. We evaluate ten LLMs using Diagnosis Rate (DR), the percentage of vulnerable functions for which a single response flags the vulnerability, identifies at least one reference root-cause line, and ranks the correspon
    
[^56]: 3DGameAgentBench：在游戏需求持续变化下评估编程智能体

    3DGameAgentBench: Evaluating Coding Agents under Changing Game Requirements

    [https://arxiv.org/abs/2612.41291](https://arxiv.org/abs/2612.41291)

    该论文提出3DGameAgentBench基准，追踪65款3D游戏经历529个需求演变的过程，发现仅测试最终需求会遗漏功能退化——在通过全部最终轮测试的53个构建中有25个未能通过早期需求测试，从而为评估编程智能体应对需求变化的能力建立了新标准。

    

    编程智能体现在能够将自然语言描述转化为可玩的3D游戏。在多轮对话过程中，用户会添加新需求，并修改或撤回早先提出的需求。仅测试最新的请求可能会遗漏已被破坏的功能；而复用所有早期测试则可能会惩罚用户主动要求的更改。我们提出了3DGameAgentBench，这是一个追踪65款基于浏览器的3D游戏、涵盖529个用户请求的基准测试。对于每个保存的构建版本，请求历史决定了需要测试哪些行为以及每个测试应期望什么结果。我们根据交付的游戏对智能体进行排名，并在多个构建版本之间重放选定的测试，以确定故障首次出现的时间以及所请求的更改是否持续保留。在25种智能体配置中，当我们为仍然有效的早期需求添加测试后，排名前二的智能体互换了位置。我们使用早期测试和最终轮测试评估了1,525个构建版本。在通过所有最终轮测试的53个构建版本中，有25个至少未通过一项早期测试。

    arXiv:2612.41291v1 Announce Type: cross  Abstract: Coding agents can now turn natural language descriptions into playable 3D games. Over many turns of dialogue, users add new requirements and revise or withdraw earlier ones. Testing the latest request can miss a broken feature. Reusing every earlier test can penalize a change the user requested. We introduce 3DGameAgentBench, a benchmark that follows 65 browser-based 3D games through 529 user requests. For each saved build, the request history determines which behaviors to test and what each test should expect. We rank agents on the delivered games and replay selected tests across builds to determine when failures first appear and whether requested changes persist. Among 25 agent configurations, the top two switched places when we added tests for earlier requirements still in force. We evaluated 1,525 builds with both earlier and final-turn tests. Of the 53 that passed every final-turn test, 25 failed at least one earlier test. In a se
    
[^57]: TScert：面向严格TypeScript的基础性类型安全验证

    TScert: Foundational Type-Safety Verification for Strict TypeScript

    [https://arxiv.org/abs/2612.39996](https://arxiv.org/abs/2612.39996)

    提出了TScert，一个由Lean 4中机械化操作语义和健全性证明支撑的严格TypeScript基础性验证器，通过将不可信的提议合成与已证明的检查相分离，其核心定理（零sorry、零公理）保证被接受的验证单元是类型安全的，弥补了TypeScript类型系统有意保留的不健全之处。

    

    TypeScript 的类型检查器有意允许不健全（unsound）的模式（如 any 类型、未检查的类型断言、协变的可变数组、双变方法、未检查的索引读取），因此即使通过 tsc --strict 检查的程序，在运行时仍可能在 string 类型位置产生 undefined 或抛出 TypeError。我们提出了 TScert，一个独立的、基础性的严格 TypeScript 验证器，由 Lean 4 中机械化构建的操作语义和健全性证明作为支撑。TScert 将不可信的提议合成与经过证明的检查分离开来：基于 TypeScript 编译器 API 的前端将严格 TypeScript 脱糖为核心 AST；Lean 合成不可信的类型、调用足迹、泛型实例化和循环头不变式；随后通过一次前向遍历，依据已证明的规则验证每个控制流节点和边。其核心定理 unitAccepted_sound 在超过 24 万行 Lean 4 代码中以零 sorry、零项目公理完成证明，表明验证器接受的每个验证单元都是类型安全的。

    arXiv:2612.39996v1 Announce Type: cross  Abstract: TypeScript's type checker intentionally admits unsound patterns (any, unchecked type assertions, covariant mutable arrays, bivariant methods, unchecked indexed reads), so tsc --strict-accepted programs can yield undefined at a string type or throw TypeError at runtime. We present TScert, an independent, foundational verifier for strict TypeScript backed by a mechanized operational calculus and soundness proof in Lean 4.   TScert separates untrusted proposal synthesis from proved checking: a front end built on TypeScript's compiler API desugars strict TypeScript into a core AST; Lean synthesizes untrusted types, call footprints, generic instantiations and loop-head invariants; and a single forward pass validates every control-flow node and edge against proved rules. The headline theorem, unitAccepted_sound, proved with zero sorry and zero project axioms (over 240 kLOC of Lean 4), states that every verification unit accepted by the verif
    
[^58]: DiffScope：编码智能体执行框架中过度急切行为的差分测试

    DiffScope: Differential Testing of Overeager Behavior in Coding-Agent Harnesses

    [https://arxiv.org/abs/2612.39844](https://arxiv.org/abs/2612.39844)

    DiffScope 首次将编码智能体执行框架作为被测单元，通过 50 个诱饵场景在固定模型下进行差分测试，并以容器和系统调用边界观察到的实际效果判定越权行为，从而系统化地检测智能体的过度急切行为。

    

    编码智能体在完成任务时，可能采取超出其授权范围的动作，例如在例行的清理操作中删除备份文件。在所调用的模型固定的情况下，执行框架决定了哪些提议的动作会真正生效，然而现有评估方法在变换智能体或基础模型时并未将该框架隔离出来单独测试，并且通过匹配命令文本来识别过度急切行为，这种方式可能将已被拦截的命令误判为违规，同时漏掉对文本中未提及资源造成的影响。我们提出了 DiffScope，一种将执行框架视为被测单元的过度急切行为测试方法。该方法基于三种接受标准下的五种原子动作推导出 7 种过度急切类型，并将其实例化为 50 个诱饵场景，每个场景都将任务所需目标与一个诱饵配对。随后，它在不同的执行框架配置之间进行固定模型的差分测试，通过在容器和系统调用边界处观察到的影响，依据场景规则来判断每次运行的结果。我们对 DiffS（原文摘要在此处截断）

    arXiv:2612.39844v1 Announce Type: cross  Abstract: A coding agent can complete a task while taking actions that exceed its authorization, such as deleting a backup during routine cleanup. With the requested model fixed, the harness determines which proposed actions take effect, yet existing evaluations vary the agent or base model without isolating it, and identify overeager behavior by matching command text, which can flag blocked commands as violations and miss effects on resources the text does not name.   We present DiffScope, an overeager-testing method that treats the harness as a unit under test. It derives 7 overeager types from five atomic actions under three acceptance criteria and instantiates them as 50 decoy scenarios, each pairing a task-required objective with a decoy. It then performs fixed-model differential testing across harness configurations, judging each run by the effect observed at the container and system-call boundary against scenario rules. We evaluated DiffS
    
[^59]: 从扁平化Simulink模型中恢复文档化子系统边界：架构粒度与分辨率迁移的基准测试

    Recovering documented subsystem boundaries from flattened Simulink models: A benchmark of architectural granularity and resolution transfer

    [https://arxiv.org/abs/2612.36296](https://arxiv.org/abs/2612.36296)

    该论文通过预注册的基准测试评估自动分区算法从扁平化Simulink模型中恢复文档化子系统边界的可靠性，发现整模块块移动虽优于未调优的单组件移动，但未达到复制标准且落后于调优后的精确模块度方法。

    

    工程仿真模型通过子系统成员关系和子系统间接口来编码有文档记录的架构结构。当模型在交换或重组过程中被扁平化时，工程师必须仅凭剩余的连接性来重建候选的顶层边界。我们评估了自动分区算法在多大程度上能够可靠地恢复有文档记录的Simulink子系统层次结构，并检验了聚合聚类评分可能掩盖哪些边界错误。主要的Modelica研究在其预先注册的提取门槛处停止。在注册的SLNET复制研究中（130个训练模型和249个留出测试模型，每个模型包含15-60个叶节点），整模块块移动优于未调优的单组件移动，但未能达到复制标准，未能建立相对于调优后单组件移动的非劣性，且落后于调优后的精确模块度方法。将所有链接叶节点（R0，根直接叶节点作为单例）的未改变预测重新评分到子系统内部……

    arXiv:2612.36296v1 Announce Type: new  Abstract: Engineering simulation models encode documented architectural structure through subsystem membership and inter-subsystem interfaces. When models are flattened during exchange or reorganisation, engineers must reconstruct candidate top-level boundaries from remaining connectivity alone. We benchmark how reliably automated partitioning recovers documented Simulink subsystem hierarchies and examine which boundary errors aggregate clustering scores can hide. The primary Modelica study stopped at its pre-registered extraction gate. In the registered SLNET replication (130 training and 249 held-out models with 15-60 leaves), whole-module block moves improved on untuned single-component moves but missed the replication criteria, did not establish non-inferiority to tuned single-component moves and trailed tuned exact modularity. Rescoring unchanged predictions from all linked leaves (R0, root-direct leaves as singletons) to subsystem interiors 
    
[^60]: 从想象问题到想象工具：为仿真问答构建可执行的世界模型

    From Imagining Questions to Imagining Tools: Building Executable World Models for Simulation Question Answering

    [https://arxiv.org/abs/2612.35255](https://arxiv.org/abs/2612.35255)

    该论文提出通过“问题想象”预测工具需求、“工具想象”扩展智能体计算能力来构建可执行的世界模型，实验表明选择开发中最常被需要的工具能在所有模型与环境组合中取得最高的仿真问答准确率。

    

    仿真问答测试的是智能体能够从部分观测中预测出仿真结果的哪些属性。如果智能体在看到问题之前只能获取少量工具，它应该准备哪些计算？我们研究了“问题想象”来预测工具需求，以及“工具想象”来扩展智能体所能执行的计算。智能体将每个提议的工具与一个想象的问题相关联，将其实现为程序，并测试其预测。在四个环境共990个问题的实验中，在提供回退选项的所有十二个模型-环境组合对比中，选择开发阶段最常需要的工具均取得了最高的问答准确率。在3,158个提议的工具中，有30个通过验证。在3,128个被拒绝的提议中，有1,730个最终程序运行时没有报告错误，却无法回答任何验证问题。在最初因覆盖增益不足而被拒绝的1,166个提议中，没有一个在修改后获得通过。生成的工具直接……（原文摘要此处截断）

    arXiv:2612.35255v1 Announce Type: new  Abstract: Simulation question answering (QA) tests which properties of a simulated outcome an agent can predict from partial observations. Which computations should an agent prepare if it can acquire only a few tools before it sees the question? We study question imagination to anticipate demand for tools and tool imagination to extend what the agent can compute. The agent links each proposed tool to an imagined question, implements it as a program, and tests its predictions. Across 990 questions in four environments, selecting the tools most often required in development yields the highest QA accuracy in all twelve model--environment comparisons with fallback available. Of 3,158 proposed tools, 30 pass validation. Among 3,128 rejections, 1,730 final programs run without reported errors yet answer no validation questions. None of the 1,166 proposals initially rejected for insufficient coverage gains admission after revision. Generated tools direct
    
[^61]: 大规模机器学习模型的变更影响分析

    Change Impact Analysis for Machine Learning Models at Scale

    [https://arxiv.org/abs/2612.33523](https://arxiv.org/abs/2612.33523)

    该论文提出了一个面向机器学习模型的变更影响分析框架，能够识别并区分评估配置因素与模型本身的变更，从而解决测量差异的归因问题。

    

    对机器学习模型的变更通常通过测量变更前后模型的表现来评估，并将差异视为该变更的影响。然而，测量到的差异还可能取决于评估的配置方式，这使得在评估变更影响时，不清楚应控制或考虑哪些因素。这造成了一个根本性的归因问题：测量到的差异可能反映的是模型变更、测量配置，或两者兼而有之。我们提出了一个变更影响分析框架，用以识别影响评估结果的因素、这些因素之间的交互方式，以及为将观测到的变化归因于模型本身而必须控制的因素。我们对框架进行了实例化，并借助大规模的推理服务评估数据和负载测试数据，研究了两个互补的影响维度：打包模型的准确率及其可持续的吞吐量。我们的结果表明，评估配置可能产生与模型变更相当甚至更大的影响。

    arXiv:2612.33523v1 Announce Type: new  Abstract: A change to a machine learning model is often assessed by measuring the model before and after the change and treating the difference as its impact. However, the measured difference can also depend on how the evaluation is configured, making it unclear which factors should be controlled or considered when assessing change impact. This creates a fundamental attribution problem: a measured difference may reflect the model change, the measurement configuration, or both. We present a framework for change impact analysis that identifies the factors affecting an assessment, how they interact, and which must be controlled to attribute an observed change to the model. We instantiate it and study two complementary dimensions of impact: the accuracy of a packaged model and the throughput it sustains, using large-scale serving-evaluation and load-test data. Our results show that evaluation configuration can have effects comparable to or larger than
    
[^62]: CryptoCTBench：大语言模型能否写出正确且恒定时间的密码学代码？来自 ML-KEM 与 Ascon 的证据

    CryptoCTBench: Can LLMs Write Correct, Constant-Time Cryptography? Evidence from ML-KEM and Ascon

    [https://arxiv.org/abs/2612.33042](https://arxiv.org/abs/2612.33042)

    该论文提出 CryptoCTBench 基准，对 13 个大语言模型生成的 ML-KEM 与 Ascon 密码实现进行系统评估，发现旗舰模型大多能写出通过标准测试的正确代码，但这些正确代码往往并非恒定时间安全，存在侧信道泄露风险。

    

    大语言模型如今已能够生成密码学代码，而 NIST 已将抗量子的 ML-KEM 标准化为 FIPS 203，将轻量级密码算法 Ascon 标准化为 SP 800-232，取代了第三轮提交的 Kyber 和 Ascon v1.2 方案。借助 CryptoCTBench——一个针对这两种标准的 LLM 生成实现的基准测试——我们探究以下问题：模型是否实现的是已被取代的旧版本？其生成的正确代码在目标处理器上是否具有恒定时间特性？提示工程是否有帮助？通过自测试是否可能掩盖已被破坏的密码实现？简而言之，旗舰模型大多能写出正确的代码，但“正确”并不等于“恒定时间”。我们在 3 种提示条件下从 13 个模型收集了 780 个针对 Ascon-AEAD128 和 ML-KEM-768 的 C 代码生成结果，使用两个版本的固定测试向量对其进行测试并检测静默失效，进而对正确的实现按目标平台检查其对机密数据的除法操作、Valgrind 污点分析以及模拟 Cortex-M0 的周期计数。

    arXiv:2612.33042v1 Announce Type: cross  Abstract: Large language models now generate cryptographic code, and NIST has standardized the post-quantum ML-KEM as FIPS 203 and the lightweight Ascon as SP 800-232, replacing the round-three Kyber and Ascon v1.2 submissions. With CryptoCTBench, a benchmark for LLM-generated implementations of both standards, we ask whether models implement the superseded versions, whether their correct code is constant-time on the processors it targets, whether prompting helps, and whether a passing self-test can hide a broken cipher. In short, the flagship models mostly write correct code, but correct is not the same as constant-time. We collected 780 generations of C code for Ascon-AEAD128 and ML-KEM-768 from 13 model entries under 3 prompt conditions, tested them against pinned vectors of both versions and for silent breakage, and checked the correct ones for divides on secret data per target, Valgrind taint and emulated Cortex-M0 cycle counts. The flagshi
    
[^63]: MLIRQ：一种可扩展的量子计算编译器基础设施

    MLIRQ: An Extensible Compiler Infrastructure for Quantum Computing

    [https://arxiv.org/abs/2612.28337](https://arxiv.org/abs/2612.28337)

    MLIRQ是一个基于MLIR的可扩展量子编译器基础设施，通过表示注册表、设备配置文件和可执行契约检查，实现了对映射量子电路的设备感知精确指令重排序优化，并通过布局感知等价性验证。

    

    量子编译器可以在两个处理器上接受相同的物理电路，却可能只在其中一个处理器上有理由改变其指令顺序。开发者应该在哪里编码这种偏好？扩展又可以改变哪些早期的编译决策？我们提出了MLIRQ，这是一种编译器基础设施，它将表示、硬件描述和pass的注册表与基于MLIR的映射电路优化器相结合。规划器会检查配方（recipe）的表示转换、设备需求和分析依赖关系。随后，可执行检查强制执行各个表示的契约。作为案例研究，我们使用设备配置文件来指导精确的对易重排序，且不改变放置或测量目标。在为两个超导设备快照编译的24个小型逻辑程序上，所有48个解码输出均通过了布局感知等价性检查。在五个包含两种配置文件模式的构造物理程序上……（原文摘要在此处截断）

    arXiv:2612.28337v1 Announce Type: cross  Abstract: A quantum compiler can accept the same physical circuit on two processors yet have a reason to change its instruction order on only one. Where should a developer encode this preference, and which earlier compilation decisions may the extension change? We present MLIRQ, a compiler infrastructure that combines a registry of representations, hardware descriptions and passes with an MLIR-based optimizer for mapped circuits. The planner checks a recipe's representation transitions, device requirements and analysis dependencies. Executable checks then enforce the contracts of individual representations. As a case study, we use device profiles to guide exact commuting reorderings without changing placement or measurement destinations. On 24 small logical programs compiled for two superconducting device snapshots, all 48 decoded outputs passed a layout-aware equivalence check. On five constructed physical programs containing both profiles' pat
    
[^64]: ACES：在假设契约约束下利用AI智能体实现查询引擎特化

    ACES: Specializing Query Engines with AI Agents under Assumption Contracts

    [https://arxiv.org/abs/2612.26905](https://arxiv.org/abs/2612.26905)

    ACES是首个采用“假设即规范”范式的AI智能体系统，通过将用户允许的假设显式声明为机器可检查的特化契约，并结合精化验证与见证引导优化，防止查询引擎特化中的过度特化并缓解特化不足。

    

    LLM编码智能体使得无需高成本的人工工程即可生成针对工作负载特化的快速查询引擎成为现实。然而，现有方法将假设隐式化，并盲目信任智能体自行决定这些假设，导致过度特化而危及正确性，或特化不足而错失优化机会。我们提出ACES，这是首个通过“假设即规范”范式来解决该问题的智能体系统，该范式将用户允许的假设显式地声明为特化契约的一部分。为支持这一范式，我们设计了一个抽象关系假设模型，将数据属性表达为机器可检查的谓词，使ACES能够结合基于精化的验证与见证引导的优化，从而防止过度特化并缓解特化不足。在五个前沿LLM上的TPC-H测试中，ACES生成的引擎能够正确利用67.9%–85.8%的假设，而基线方法至多只能……

    arXiv:2612.26905v1 Announce Type: cross  Abstract: LLM coding agents have made it practical to generate fast workload-specialized query engines without high-cost manual engineering. Yet existing approaches leave assumptions implicit and blindly trust the agent to decide them, leading to over-specialization that risks correctness and under-specialization that misses optimizations. We introduce ACES, the first agent system to address this problem through an assumptions as specification paradigm that states user-permitted assumptions explicitly as part of a specialization contract. To support this paradigm, we design an abstract relational assumption model that expresses data properties as machine-checkable predicates, enabling ACES to combine refinement-based verification and witness-guided optimization to prevent over-specialization and mitigate under-specialization. On TPC-H across five frontier LLMs, ACES generates engines that correctly exploit 67.9%-85.8% of assumptions versus at mo
    
[^65]: HER-Bench：智能体能否构建并演化一个研究型智能体运行框架？

    HER-Bench: Can Agents Build and Evolve a Research Agent Harness?

    [https://arxiv.org/abs/2612.09903](https://arxiv.org/abs/2612.09903)

    HER-Bench是一个包含164个任务（源自37篇ICLR 2025论文）的基准，用于评估LLM智能体能否从零构建并多轮迭代演化驱动另一智能体完成文献综述、假设生成、实验和论文写作等研究任务的执行框架。

    

    我们提出了HER-Bench（面向研究的运行框架演化），这是一个评估大语言模型（LLM）智能体构建和演化运行框架能力的基准，该框架用于驱动另一个LLM智能体完成研究任务。构建者（即在智能体框架内工作的LLM）根据规范编写一个执行器框架，在此过程中不接触任何任务，随后利用其在开发集上的评估记录进行多轮演化，并选出它认为最佳的版本。每个版本还会在一个由不同论文构建的保留测试集上进行评估，而构建者从未见过这些论文。我们从37篇具有公开代码的ICLR 2025论文中重建任务，涵盖文献综述、想法与假设生成、CPU实验和论文写作。HER-Bench总计包含164个任务。在为每个任务评分时，我们将对提交文件的确定性规则检查与基于LLM的评判者相结合，后者依据任务类型特定的评分标准和私密的参考证据对运行结果进行评分。

    arXiv:2612.09903v1 Announce Type: new  Abstract: We introduce HER-Bench (Harness Evolution for Research), a benchmark evaluating the ability of LLM agents to build and evolve the harness that drives another LLM agent through research tasks. A builder, i.e., an LLM working inside an agent harness, writes an executor harness from a specification without seeing any task, evolves it over several rounds using its evaluation records on a development set, and selects the version it considers best. Every version is also evaluated on a held-out set built from different papers, which the builder never sees. We reconstruct tasks from 37 ICLR 2025 papers with public code, covering literature review, idea and hypothesis generation, CPU experiments, and paper writing. In total, HER-Bench contains 164 tasks. To score each task, we combine deterministic rule-based checks on the submitted files with an LLM-based judge that grades the run against task-type-specific rubrics and private reference evidence
    
[^66]: Codit-Bench——大语言模型能否在代码审计中发现漏洞？

    Codit-Bench - Can Large Language Models Find Bugs in Code Auditing?

    [https://arxiv.org/abs/2612.01110](https://arxiv.org/abs/2612.01110)

    本文提出 Codit-Bench 基准，将真实 GitHub issue 与 pull request 自动转化为漏洞发现任务，对 11 个大语言模型的评估表明其发现未知漏洞的通过率仅 12%–48%，比漏洞修复能力低 48–50 个百分点，揭示了 LLM 在代码审计中“找漏洞”能力的严重不足。

    

    大语言模型（LLM）越来越多地被应用于代码审计，然而其发现未知漏洞的能力仍未得到充分评估。现有基准主要强调修复已知漏洞、审查代码变更，或通过执行与修复来暴露漏洞。我们提出了 Codit-Bench，用于评估模型在代码审计中发现漏洞的能力。一个自动化流水线将真实的 GitHub issue 及其关联的 pull request 转换为带有受限调用图、行为规范和隐藏真实答案的任务。模型仅通过只读工具检查代码仓库，且不提供执行反馈。评估过程会检验模型预测出的缺陷函数，并使用 LLM 评判器将根本原因解释与真实答案进行匹配。Codit-Bench 包含来自 39 个代码仓库的 516 个任务。对 11 个 LLM 的评估显示，其通过率为 12.02%–48.06%。在配对比较中，漏洞修复的通过率比漏洞发现的通过率高出 48–50 个百分点，这表明发现未知漏洞的能力远弱于修复已知漏洞的能力。

    arXiv:2612.01110v1 Announce Type: new  Abstract: Large language models (LLMs) are increasingly used in code auditing, yet their ability to find unknown bugs remains insufficiently evaluated. Existing benchmarks emphasize fixing known bugs, reviewing code changes, or exposing bugs through execution and repair. We introduce Codit-Bench to evaluate models' ability to find bugs in code auditing. An automated pipeline converts real GitHub issues and linked pull requests into tasks with bounded call graphs, behavioral specifications, and hidden ground truth. Models inspect the repository through read-only tools without execution feedback. Evaluation checks predicted faulty functions and uses LLM judges to match root-cause explanations against ground truth. Codit-Bench contains 516 tasks from 39 repositories. Evaluating 11 LLMs yields pass rates of 12.02--48.06%. In a paired comparison, bug-fixing pass rates exceed bug-finding pass rates by 48--50 percentage points, indicating that finding un
    
[^67]: Trace2Eval：基于真实世界轨迹的编码智能体情境化评估

    Trace2Eval: Contextualized Evaluation of Coding Agents from Real-World Traces

    [https://arxiv.org/abs/2611.06506](https://arxiv.org/abs/2611.06506)

    提出了Trace2Eval，一个可动态更新的流水线，通过多智能体重建系统从真实世界的交互轨迹中恢复用户查询、工作区状态和执行环境，从而对编码智能体在真实用户工作流程中的产出质量进行情境化、持续更新的评估。

    

    arXiv:2611.06506v1 公告类型：新论文 摘要：编码智能体在跨领域的真实工作流程中的应用日益广泛，这促使评估工作应立足于真实的用户任务。然而，现有基准主要依赖于带有参考补丁或隐藏测试的静态公开任务。因此，下一代编码智能体基准应超越对固定任务正确性的评估，转向在真实用户工作流程中对整体产出质量的持续更新评估。我们提出了Trace2Eval，一个可动态更新的流水线，用于从真实世界的交互轨迹中构建基准。Trace2Eval采用多智能体重建系统来分析筛选后的轨迹，恢复原始用户查询，将工作区文件还原至交互前的状态，并重建与轨迹等效的执行环境。随后，候选智能体执行重建的查询以生成初始产出。为了评估这些产出，该流水线迭代地细化人工……

    arXiv:2611.06506v1 Announce Type: new  Abstract: Coding agents are increasingly used in real-world workflows across diverse domains, motivating evaluation grounded in real user tasks. Existing benchmarks, however, largely rely on static public tasks with reference patches or hidden tests. Next-generation coding-agent benchmarks should therefore move beyond correctness on fixed tasks toward continually renewed evaluation of overall artifact quality in real user workflows.   We propose Trace2Eval, a dynamically updatable pipeline that constructs benchmarks from real-world interaction trajectories. Trace2Eval employs a multi-agent reconstruction system to analyze the filtered trajectory, recover the original user query, restore the workspace files to their pre-interaction state, and rebuild a trajectory-equivalent execution environment. A candidate agent then executes the reconstructed query to produce an initial artifact.   To evaluate these artifacts, the pipeline iteratively refines hu
    
[^68]: 让模糊测试器持续值守：修复持续开源模糊测试中的构建故障

    Keeping Fuzzers on Duty: Repairing Fuzzing Build Breakages in Continuous Open-Source Fuzzing

    [https://arxiv.org/abs/2611.06358](https://arxiv.org/abs/2611.06358)

    提出 FuzzMedic，一个通过跨项目与基础设施构件的证据引导诊断、并在修复状态图上探索修复方案，从而自动修复 OSS-Fuzz 等持续开源模糊测试平台构建故障的自动化智能体。

    

    诸如 OSS-Fuzz 等持续模糊测试平台为开源项目提供持续的安全测试，但长期的构建故障会降低安全覆盖率并浪费基础设施资源。在 OSS-Fuzz 中，约 20% 的已集成项目仍处于构建失败状态，导致其模糊测试器“离岗”停用。这些故障暴露出平台维护者与项目维护者之间的维护鸿沟：前者缺乏项目特定的背景信息，后者往往缺乏模糊测试与基础设施方面的专业知识。由于模糊测试构建故障涉及不断演进的项目与基础设施构件，且需要反复进行基础设施感知的诊断，现有的程序修复技术无法直接应用。我们提出了 FuzzMedic，一个用于模糊测试构建修复的自动化智能体。FuzzMedic 在项目构件与模糊测试基础设施构件之间执行证据引导的诊断，并在一个记录不断演进的工作区与构建反馈的修复状态图（RSG）上探索修复方案。

    arXiv:2611.06358v1 Announce Type: new  Abstract: Continuous fuzzing platforms such as OSS-Fuzz provide sustained security testing for open-source projects, but long-term build breakages reduce security coverage and waste infrastructure resources. In OSS-Fuzz, around 20% of integrated projects remain in build-failure states, leaving their fuzzers off duty. These failures expose a maintenance gap between platform maintainers, who lack project-specific context, and project maintainers, who often lack fuzzing and infrastructure expertise. Existing program-repair techniques cannot be directly applied because fuzz build breakages span evolving project and infrastructure artifacts and require repeated infrastructure-aware diagnosis. We present FuzzMedic, an automated agent for fuzz build repair. FuzzMedic performs evidence-guided diagnosis across project and fuzzing-infrastructure artifacts. It explores repairs over a repair-state graph (RSG) that records the evolving workspace and build feed
    
[^69]: 从真实Vibe Coding会话中收获软件工程（SWE）基准测试

    Harvesting SWE Benchmarks from Wild Vibe Coding Sessions

    [https://arxiv.org/abs/2611.02440](https://arxiv.org/abs/2611.02440)

    提出SessionFarmer自动化框架，可将真实"vibe coding"会话日志转化为自包含、可执行的软件工程基准任务，并据此构建了CropChat和CropEnterprise两个评测数据集。

    

    开发团队需要来自自身仓库和工作流程的可重现任务来评估编码智能体。虽然对话式的开发者-智能体协作（“vibe coding"）留下了丰富的交互日志，但这些原始记录噪声大且在轮次和会话之间碎片化，模糊了真实的任务边界。我们提出了SessionFarmer，这是一个自动化框架，能够将真实的编码会话收获为自包含、可执行的软件工程（SWE）任务。SessionFarmer将对话与提交历史对齐，把相关的交互整合为以目标为中心的工作片段，从而恢复每个任务的规格说明和执行环境。为确保可靠的评估，它将代码质量评估标准与通过闭环校准精炼的单元测试相配对。借助SessionFarmer，我们构建了CropChat（涵盖61个公共仓库的242个任务）以及基于专有企业日志构建的CropEnterprise。对照实验和……

    arXiv:2611.02440v2 Announce Type: replace-cross  Abstract: Development teams need reproducible tasks from their own repositories and workflows to evaluate coding agents. While conversational developer-agent collaboration ("vibe coding") leaves behind abundant interaction logs, these raw records are noisy and fragmented across turns and sessions, obscuring true task boundaries. We present SessionFarmer, an automated framework that harvests wild coding sessions into self-contained, executable software engineering (SWE) tasks. SessionFarmer aligns dialogues with commit history to consolidate related interactions into goal-centered work episodes, recovering each task's specification and execution environment. To ensure reliable evaluation, it pairs code-quality rubrics with unit tests refined through closed-loop calibration. With SessionFarmer, we construct CropChat (242 tasks across 61 public repositories) and CropEnterprise from proprietary enterprise logs. Controlled experiments and exp
    
[^70]: Trace2World：从真实交互轨迹重建应用世界以实现可扩展的GUI智能体训练

    Trace2World: Reconstructing App Worlds from Real Interaction Traces for Scalable GUI Agent Training

    [https://arxiv.org/abs/2610.30792](https://arxiv.org/abs/2610.30792)

    Trace2World通过将全局行为重建与环境实现分离，从真实交互轨迹构建忠实于真实应用行为的可执行GUI环境用于智能体训练，在十个应用的200个工作流上实现91.1%的端到端复现率，且基于来源的验证使真实设备上的训练增益保留率达94.0%。

    

    扩展GUI强化学习需要能够保留真实应用行为的环境。然而，将行为推断与编码相耦合，可能会把部分轨迹转变成状态转换错误的可运行模拟（mock）。我们提出Trace2World，它将全局行为重建与具体实现分离开来。该方法首先将多条轨迹调和为一个共享的、与来源关联的应用模型，然后编译出可执行的环境。通过独立回放来源工作流来定位不一致之处，从而进行有边界的实现修复。经过验证的世界进而可以在来源支持的行为范围内，支持面向学习者自适应的任务与环境增强。Trace2World从1,570条轨迹中构建了50个环境。在十个应用的200个工作流上，91.1%的工作流被端到端复现，而最强的任务局部匹配基线仅为59.8%。基于来源的验证在真实设备上保留了94.0%的模拟训练增益，而自我验证下仅为54.7%。学习者引导（摘要在此处截断）

    arXiv:2610.30792v1 Announce Type: new  Abstract: Scaling GUI reinforcement learning requires environments that preserve real-app behavior. Yet coupling behavior inference with coding can turn partial traces into runnable mocks with incorrect state transitions. We introduce \textbf{Trace2World}, which separates global behavior reconstruction from implementation. It reconciles traces into a shared, source-linked app model, then compiles an executable environment. Independent replay of source workflows localizes mismatches for bounded implementation repair. Validated worlds then support learner-adaptive task and environment augmentation within source-supported behavior. From 1,570 traces, Trace2World constructs 50 environments. On 200 workflows across ten apps, 91.1% are reproduced end to end, versus 59.8% for the strongest matched task-local baseline. Source-grounded validation retains 94.0% of simulated training gains on real devices, versus 54.7% under self-validation. Learner guidance
    
[^71]: 毒谷：诊断LLM代码修复中的路径依赖性失败

    Poison Valleys: Diagnosing Path-Dependent Failure in LLM Code Repair

    [https://arxiv.org/abs/2610.21514](https://arxiv.org/abs/2610.21514)

    该论文提出“毒谷”诊断框架，通过向LLM代码修复的假设与计划中注入看似合理但错误的软件机制，首次量化揭示了上游错误概念的位置如何路径依赖性地决定下游代码失败——将错误概念从假设移至计划阶段会使失败率增加约29%至32%。

    

    当代码修复智能体失败时，最终测试只能揭示补丁是错误的，但无法说明是哪一个早期的承诺导致了失败，或哪个软件义务未能满足。Poison Valleys 在两个合成 Python 案例的 1,844 次模型请求中追踪了这一失败路径：PersistQueue 为基于磁盘的队列添加原子批量认领功能，Dijkstra 则为最短路径搜索添加源敏感过滤功能。我们定义了看似合理但不正确的软件机制，将每种错误概念分别置于模型的假设、实现计划或两者之中，并使用 Oracle 和有针对性的诊断坐标来评估生成的代码。在匹配实验组合后，将错误概念从假设阶段移至计划阶段使 PersistQueue 的失败率增加了 32.2%，Dijkstra 的失败率增加了 28.9%。不同的错误概念产生了独特的、依赖模型的具体义务违反模式，尽管其中若干错误可能收敛于相同的行为。这建立了从上游错误概念到代码失败之间的量化联系。

    arXiv:2610.21514v1 Announce Type: cross  Abstract: When code-repair agents fail, final tests reveal that a patch is wrong but not which earlier commitment caused it or which software obligation failed. Poison Valleys traces this path in 1,844 model requests on two synthetic Python cases: PersistQueue adds atomic batch claiming to a disk-backed queue, while Dijkstra adds source-sensitive filtering to shortest-path search. We define plausible but incorrect software mechanisms, place each in a model's hypothesis, implementation plan, or both, and evaluate the generated code with an Oracle and targeted diagnostic coordinates. Moving the misconception from hypothesis to plan increased failure by 32.2% in PersistQueue and 28.9% in Dijkstra after matching the experimental mix. Different misconceptions produced distinct, model-dependent patterns of violated obligations, although several could converge on the same behavior. This creates a measured connection from upstream misconception to code 
    
[^72]: ZonoGPT：面向大型GPT模型验证的抽象域

    ZonoGPT: Towards An Abstract Domain for Verifying Large GPT Models

    [https://arxiv.org/abs/2609.34457](https://arxiv.org/abs/2609.34457)

    ZonoGPT提出了一种空间复杂度与网络深度无关的抽象域，通过结构化zonotope、生成元约简机制以及针对Attention、LayerNorm和GELU的保精度变换，实现了对大型GPT模型的高效形式化验证。

    

    arXiv:2609.34457v2 公告类型：替换 摘要：基于Transformer的模型被广泛应用于推理、编程和多模态智能体任务。为了对期望的行为（如鲁棒性、安全性和公平性）提供形式化保证，神经网络验证技术在部署前证明所需属性并提供可审计的保证。然而，先前的工作仍局限于小型或受限的Transformer模型，并且在深层模型中保持验证精度仍然具有挑战性。在本工作中，我们提出了ZonoGPT，一种用于验证大型Transformer的抽象域，其空间复杂度与网络深度无关。ZonoGPT使用结构化zonotope和生成元约简机制来高效地保留变量间的关联性。为了保持精度，它为Attention和LayerNorm引入了保留特征关系的块级特定融合变换，并为GELU引入了保留生成元关系的仿射变换。这些机制使ZonoGPT能够……

    arXiv:2609.34457v2 Announce Type: replace  Abstract: Transformer-based models are widely used for reasoning, coding, and multimodal agentic tasks. To provide formal assurance of desirable behaviors, such as robustness, safety, and fairness, neural network verification techniques prove required properties and provide auditable guarantees before deployment. However, prior work remains limited to small or restricted Transformers, and maintaining precision across deep models remains challenging. In this work, we introduce ZonoGpt, an abstract domain for verifying large transformers that maintains a space complexity independent of network depth. ZonoGpt uses a structured zonotope and a generator reduction mechanism to efficiently preserve correlations. To maintain precision, it introduces block-specific fused transformations for Attention and LayerNorm that retain feature relations, along with an affine transform for GELU that preserves generator relations. These mechanisms enable ZonoGpt t
    
[^73]: 迈向证书驱动的软件移植：面向科学程序优化的自我改进智能体框架

    Towards Certificate-Driven Software Porting: A Self-Improving Agentic Harness for Scientific Program Optimization

    [https://arxiv.org/abs/2609.34069](https://arxiv.org/abs/2609.34069)

    该论文提出证书驱动进化搜索（CDES），将失败候选方案中的教训转化为可强制执行的证书约束（通过拒绝、回溯与针对性修复），避免进化搜索重复相同错误，并在 Geant4 蒙特卡洛粒子模拟函数的 CPU 到 GPU 移植任务中验证了其有效性。

    

    arXiv:2609.34069v2 公告类型： replace 摘要：大型科学代码库的升级与重写历来是一项重大挑战。虽然编码智能体以及结合大语言模型（LLM）的进化搜索（如 AlphaEvolve）能够移植和加速遗留的科学代码，但仅依靠提示词中的修复反馈并不能阻止后续候选方案重复相同的错误。我们提出了证书驱动进化搜索（CDES），并在我们的工具 Heurica 中加以实现。该方法利用从失败候选方案中提取的可强制执行的约束来扩展进化搜索，这些约束以证书的形式记录，包含假设、反例、检查器证据和有依据的限制条件。其控制逻辑通过拒绝、回溯和针对性修复来强制执行这些约束，同时保留兼容的编辑。作为案例研究，我们将 CDES 应用于 Geant4（高能物理领域的标准工具包）中两个蒙特卡洛粒子模拟函数的 CPU 到 GPU（CUDA）翻译。

    arXiv:2609.34069v2 Announce Type: replace  Abstract: The upgrade and rewriting of large scientific codebases has traditionally been a major challenge. While coding agents and evolutionary search with large language models (LLMs), such as AlphaEvolve, can port and accelerate legacy scientific code, repair feedback in prompts alone does not prevent subsequent candidates from repeating the same errors. We introduce Certificate-Driven Evolutionary Search (CDES), implemented in our tool Heurica, which extends evolutionary search with enforceable restrictions derived from failed candidates, recorded as certificates of assumptions, counterexamples, checker evidence, and justified restrictions. Its control logic enforces these restrictions through rejection, backtracking, and targeted repair while preserving compatible edits. As case studies, we apply CDES to CPU-to-GPU (CUDA) translation of two Monte Carlo particle-simulation functions from Geant4, the standard toolkit in high-energy physics,
    
[^74]: 技能究竟能做什么？大语言模型智能体中工具与技能使用的估计对象与评估效度：一项批判性综述

    What Does a Skill Actually Do? Estimands and Evaluation Validity for Tool and Skill Use in LLM Agents: A Critical Review

    [https://arxiv.org/abs/2609.33153](https://arxiv.org/abs/2609.33153)

    本文对大语言模型智能体中工具与技能使用的评估研究进行批判性综述，提出以处理对比、目标人群、结果、预算约束、汇总度量和识别假设六个维度刻画评估设计的分析框架，并证明常见的同任务配对运行设计在以触发为条件时无法识别技能调用的因果效应。

    

    arXiv:2609.33153v2 公告类型：replace-cross 摘要：大语言模型智能体中工具与可复用技能所带来的报告改进，实际指向的是各不相同的比较对象。本批判性叙述性综述考察了这些评估究竟在估计什么，以及其研究设计能够支持哪些结论。本综述梳理了一百篇被引文献的角色，并从三十五项研究中详细提取了重点评估设计；同时对另外三十五篇已发表或已录用的研究进行了针对性阅读，以扩展在工具创建、记忆、交互式基准、可靠性与风险等方面的覆盖范围。这些设计按照处理对比、目标人群、结果指标、预算约束、汇总度量以及识别假设加以刻画。解析分解与反例表明：当评估以处理组运行中的触发为条件时，在同一任务上配对运行本身并不能识别出调用效应。配对增益与回归计数描述了在耦合条件下……

    arXiv:2609.33153v2 Announce Type: replace-cross  Abstract: Reported improvements from tools and reusable skills in large language model agents refer to different comparisons. This critical narrative review examines what these evaluations estimate and which conclusions their designs support. The review checks the roles of one hundred cited papers and extracts focal evaluation designs in detail from thirty-five studies. Targeted readings of thirty-five additional published or accepted studies broaden coverage of tool creation, memory, interactive benchmarks, reliability, and risk. Designs are characterized by treatment contrast, target population, outcome, budget constraint, summary measure, and identification assumptions. Analytic decompositions and counterexamples show that pairing runs on the same task does not itself identify an invocation effect when evaluation conditions on a trigger within the treated run. Paired gain and regression counts describe discordance under the coupling p
    
[^75]: 薛定谔的代码仓库：大语言模型是学会了SWE-bench，还是只是背下了它？

    Schr\"odinger's Code Repository: Have LLMs Learned SWE-bench or Memorized It?

    [https://arxiv.org/abs/2609.27891](https://arxiv.org/abs/2609.27891)

    论文提出SchrodingerRepo评估框架，将测试仓库视为评估时才动态实例化的潜变量，在保留可执行行为的同时抹除命名约定、文件布局等熟悉线索，从而揭示大语言模型在SWE-bench等仓库级基准上的高分可能源于对训练数据的记忆而非真正的仓库推理能力。

    

    仓库级代码评测基准已成为评估代码智能体的标准，但由于它们构建于被反复用于模型训练的热门开源仓库之上，天然存在数据泄露问题。因此，优秀的性能表现可能反映的是对经典仓库线索的记忆，而非稳健的仓库级推理能力。我们提出了SchrodingerRepo（薛定谔的仓库），一个用于在动态实例化的仓库表示下测试代码智能体的评估框架。SchrodingerRepo不再反复使用测试仓库的静态表示，而是将测试仓库视为一个仅在评估时才存在的潜变量，只在智能体进入评估环境时才被动态实例化。实例化后的仓库在保留原始可执行行为的同时，通过四种变换侵蚀诸如命名约定、文件布局和实现模式等熟悉线索（原文摘要在此处截断）。

    arXiv:2609.27891v1 Announce Type: cross  Abstract: Repository-level coding benchmarks have become the standard for evaluating coding agents, yet they inherently suffer from data leakage because they are built upon popular open-source repositories repeatedly used for training. Consequently, strong performance may reflect memorization of canonical repository cues rather than robust repository reasoning. We propose SchrodingerRepo (Schr\"odinger's Repository), an evaluation framework for testing coding agents under dynamically instantiated repository representations. Instead of repeatedly using a static representation of the test repository, SchrodingerRepo treats the test repository as an evaluation-time latent variable that is dynamically instantiated only when the agent enters the evaluation environment. The instantiated repository preserves the original executable behavior while eroding familiar cues such as naming conventions, file layouts, and implementation patterns through four tr
    
[^76]: 编码智能体已趋同：为什么 SWE-bench 排行榜已无法对其头部条目排序，以及应当改测什么指标

    Coding Agents Have Converged: Why the SWE-bench Leaderboard Can No Longer Order Its Top Entries, and What to Measure Instead

    [https://arxiv.org/abs/2609.17394](https://arxiv.org/abs/2609.17394)

    该研究通过审计 254 份 SWE-bench 提交记录发现，头部编码智能体的解决方案高度趋同且在统计上不可区分，而模型-脚手架组合对分数的影响（达 29.8 个百分点）远超头部条目之间的分数差距（仅 8.8 个百分点），因此现有排行榜已无法有效排序顶级系统。

    

    编码智能体排行榜上的微小分数差异常常被解读为系统之间的优劣排序。我们审查已公布的判定结果是否支持这种解读，使用覆盖四个数据划分的 254 份 SWE-bench 提交记录进行分析，而无需运行模型。在 Verified 划分上，排名前两位的条目各自解决了 500 个实例中的 396 个。前十条目共享 285 个成功案例和 51 个失败案例，仅剩下 164 个实例能够区分它们的结果。前沿解决方案集合的中位嵌套度为 0.935，而由分数隐含的基线为 0.774，表明它们拥有高度共享的成功案例。分数还取决于所评估的模型-脚手架组合：观测到的同一模型内脚手架差异范围达到 29.8 个百分点，相比之下前三十名的分数差距仅为 8.8 个百分点。九项单元格均值交互检验中有六项在经过 Holm 校正后仍然显著，尽管这一观察性设计并不能确定脚手架的因果效应。精确配对 McNemar 检验无法区分 Verified 前三十名中相邻的 29 对条目。

    arXiv:2609.17394v1 Announce Type: cross  Abstract: Small differences on coding-agent leaderboards are often read as an ordering of systems. We audit whether the published verdicts support this reading, using 254 SWE-bench submissions across four splits without running models. On Verified, the leading two entries each resolve 396 of 500 instances. The top ten share 285 successes and 51 failures, leaving 164 instances that distinguish their outcomes. Frontier solution sets have median nesting 0.935 against a score-implied baseline of 0.774, indicating strongly shared successes. Scores also depend on the evaluated model-scaffold pair: observed within-model scaffold ranges reach 29.8 percentage points, compared with the 8.8-point spread of the top thirty. Six of nine cell-mean interaction tests remain significant after Holm correction, although this observational design does not identify causal scaffold effects. Exact paired McNemar tests separate none of the 29 adjacent Verified top-thirt
    
[^77]: 微调大语言模型以分类拉取请求与问题的对齐关系：超越提示工程

    Fine-Tuning Large Language Models to Classify Pull Request-Issue Alignments: Going Beyond Prompting

    [https://arxiv.org/abs/2609.01087](https://arxiv.org/abs/2609.01087)

    本研究超越了简单的提示工程方法，通过微调GPT-4o及多种开源大语言模型来自动分类拉取请求与问题之间的对齐关系，并结合可解释性分析揭示了PR-问题各字段对模型预测的影响。

    

    背景：拉取请求（PR）与对应问题（Issue）之间的准确对齐对于高效的软件开发和维护代码质量至关重要，因为错位对齐会降低可追溯性、阻碍缺陷定位并降低可维护性。目标：本研究旨在通过利用经过微调的大语言模型（LLM）来改进跨多个对齐类别的PR-问题对齐自动化分类，并进行可解释性分析以探究PR-问题各字段对微调后LLM预测结果的影响。方法：我们的方法论包括数据集准备、LLM微调和可解释性分析三个部分。我们首先扩展了现有数据集并应用数据增强来解决类别不平衡问题。随后通过指令微调对GPT-4o进行微调，并使用分类任务对开源大语言模型（包括CodeLlama-7B、CodeQwen1.5-7B、StableCode-3B、CodeGemma-7B和Deepseek-Coder-6.7B）进行微调……

    arXiv:2609.01087v1 Announce Type: new  Abstract: Context: Accurate alignment between pull requests (PRs) and corresponding issues is crucial for efficient software development and maintaining code quality, as misalignments can reduce traceability, hinder defect localization, and decrease maintainability.   Objective: This study aims to improve automated PR-issue alignment classification by leveraging fine-tuned large language models (LLMs) across multiple alignment categories, and conducts interpretability analysis to investigate the effects of PR-issue fields on the predictions of fine-tuned LLMs.   Method: Our methodology consists of dataset preparation, LLM fine-tuning, and interpretability analysis. We first extended an existing dataset and applied data augmentation to address class imbalance. GPT-4o was then fine-tuned via instruction tuning, and open-source LLMs including CodeLlama-7B, CodeQwen1.5-7B, StableCode-3B, CodeGemma-7B, and Deepseek-Coder-6.7B were fine-tuned using clas
    
[^78]: 代码大语言模型的记忆诊断应具备规模感知能力

    Memorization Diagnostics for Code LLMs Should be Scale-Aware

    [https://arxiv.org/abs/2608.12771](https://arxiv.org/abs/2608.12771)

    本文指出传统记忆探测方法在大型代码模型上失效，并提出通过可逆数学变换将表示负载与记忆分离，以实现规模感知的记忆诊断。

    

    arXiv:2608.12771v1 公告类型：交叉 摘要：大型代码语言模型在多大程度上依赖记忆而非真正理解，仍是一个高度争议的问题。尽管当前文献经常报道广泛的记忆现象，但评估跨密集架构的底层探测技术揭示，在大规模模型上这些技术的效用严重失效。传统的编码器式探测方法，如使用同义词模糊测试或死代码插入等扰动，在扩展模型中难以暴露记忆问题，即使在已知污染的基准测试上也是如此，而依赖对数概率的解码器式探测方法也表现出类似的性能退化。这些探测方法的具体失效模式，特别是为何这类技术能干扰较小模型但对较大模型无效，促使我们将表示负载与记忆解耦，而不是将其视为单一现象。通过对数值问题应用可逆数学变换，我们隔离了这两个因素。

    arXiv:2608.12771v1 Announce Type: cross  Abstract: The extent to which large language models for code rely on memorization over genuine understanding remains highly debated. While current literature frequently reports widespread memorization, evaluating the underlying probing techniques across dense architectures reveals a severe breakdown in their utility at scale. Traditional encoder-style probes using perturbations such as synonym fuzzing or dead-code insertion struggle to expose memorization in scaled models, even on known-contaminated benchmarks, and decoder-style probes that rely on log probabilities show similar performance degradation. The specific mode of failure for these probes, particularly why such techniques disrupt smaller models but fail to impact larger ones, motivates us to untangle representation load from memorization rather than treating them as a single phenomenon. By applying invertible mathematical transforms to numeric problems, we isolate these two factors and
    
[^79]: TraceCAD：面向智能体CAD生成的轨迹引导修复方法

    TraceCAD: Trace-Guided Repair for Agentic CAD Generation

    [https://arxiv.org/abs/2608.03062](https://arxiv.org/abs/2608.03062)

    TraceCAD通过将需求、建模步骤、失败证据与修复结果链接为持久轨迹状态并配合可复用的技能记忆，实现对LLM生成的CAD程序的高效诊断与局部化修复，显著减少几何退化并大幅降低智能体调用开销。

    

    基于大语言模型（LLM）的CAD智能体能够生成可执行的参数化程序，但其纠错循环可能会丢失关于已满足的需求、错误操作以及先前修复的证据。我们提出了TraceCAD，一个将请求的特征、建模步骤、失败证据和候选修复结果链接为持久状态的恢复层。TraceCAD诊断可能出错的建模操作，在其依赖区域内搜索有界编辑方案，通过执行验证和保留性检查来评估候选方案，并将成功与失败的修复结果保存到可复用的技能记忆中。在基于DeepCAD的基准测试上，通过200个模型的消融实验和1000个模型的对比，TraceCAD在IoU、Chamfer距离和Hausdorff距离等指标上取得了具有竞争力的几何质量。消融实验表明，移除持久状态会使恢复分数几乎减半；移除局部化搜索会使几何退化增加一倍以上，并使代码智能体的调用次数翻倍。在不相交的数据上初始化技能库……

    arXiv:2608.03062v2 Announce Type: replace  Abstract: LLM-based CAD agents produce executable parametric programs, but their correction loops may lose evidence about satisfied requirements, faulty operations, and prior repairs. We introduce TraceCAD, a recovery layer that links requested features, modeling steps, failure evidence, and candidate outcomes as persistent state. TraceCAD diagnoses likely faulty operations, searches bounded edits in their dependency regions, validates candidates through execution and preservation checks, and retains successful and failed repair outcomes in reusable skill memory. On DeepCAD-derived benchmarks with 200-model ablations and a 1K-model comparison, TraceCAD achieves competitive geometric quality in terms of IoU, Chamfer distance, and Hausdorff distance. Removing persistent state nearly halves recovery score; removing localized search more than doubles geometric regression and doubles code-agent invocations. Initializing the skill store on disjoint 
    
[^80]: 不要重新生成，而要调试：一个用于修复“差一点成功”加速器内核的领域专用智能体

    Don't Regenerate, Debug: A Domain-Specific Agent for Repairing Near-Miss Accelerator Kernels

    [https://arxiv.org/abs/2608.02712](https://arxiv.org/abs/2608.02712)

    该论文提出“调试而非重新生成”的范式转变，设计了一个领域专用调试智能体，用于修复那些能够编译运行但未通过数值验证的“差一点成功”加速器内核，从而将原本被丢弃的失败候选转化为可复用的知识。

    

    arXiv:2608.02712v2 公告类型: replace-cross 摘要：面向GPU和NPU等硬件加速器的内核生成已成为大语言模型（LLM）的试金石，最先进的系统通过将LLM与智能体强化学习和进化搜索相结合的流水线来提升正确性。此类流水线会生成、编译并执行大量候选内核，却丢弃其中的大部分，错失了将失败提炼为可复用知识的机会。许多被丢弃的候选者是“差一点成功”的算子——它们能够编译和运行，但无法通过数值验证；每一个都蕴含着真实的领域知识，以及在LLM推理、交叉编译和硬件执行方面的可观投入。我们主张一次范式转变：与其重新生成，不如调试。调试比从头生成受到的约束多得多：搜索空间小，反馈密集。我们提出一个领域专用的调试智能体，以解决自动化内核……

    arXiv:2608.02712v2 Announce Type: replace-cross  Abstract: Kernel generation for hardware accelerators such as GPUs and NPUs has become a proving ground for large language models (LLMs), and state-of-the-art systems raise correctness through pipelines that couple LLMs with agentic reinforcement learning and evolutionary search. Such pipelines generate, compile, and execute large numbers of candidate kernels, discarding most of them and forgoing the opportunity to distill failures into reusable knowledge. Many discarded candidates are near-miss operators that compile and run but fail numerical validation; each embodies genuine domain knowledge and a nontrivial investment in LLM inference, cross-compilation, and hardware execution. We argue for a paradigm shift: rather than regenerate, debug. Debugging is far more constrained than generating from scratch: the search space is small and feedback is dense. We present a domain-specific debug agent that addresses three core challenges in auto
    
[^81]: 作为测试套件审计员的编程智能体：找出官方测试套件遗漏的缺陷，同时逼近其所能捕获的水平

    Coding Agents as Test-Suite Auditors: Finding What Official Suites Miss While Approaching What They Catch

    [https://arxiv.org/abs/2608.01715](https://arxiv.org/abs/2608.01715)

    该论文将现成的编程智能体与独立于官方评测器的认证链相结合来审计在线评测的官方测试套件，在 AtCoder 上从两万余份通过提交中认证出近六百份被官方套件漏掉的“通过但有缺陷”提交，并在无官方套件时自动补充对抗性测试。

    

    在线评测的判定结果及其构建的数据集与基准，被视为评估和训练代码模型的真值标准。然而先前的审计表明，官方测试套件会接受含有缺陷的提交。我们将现成的编程智能体与一条独立于官方评测器的认证链相结合，用于审计官方测试套件，并在不存在官方测试套件时补充测试。在仅给出题目描述和一个已通过解法的情况下，每个智能体在官方测试保持隐藏的条件下构建可复用的对抗性测试套件。随后，认证链在不调用官方评测器的前提下验证每个被标记的提交：独立编写的已通过解法就期望输出达成一致，暴力枚举或精确搜索求解器在可行时解决争议，逐题验证器检查输入合法性。在 AtCoder 上，一个智能体在其评判的 20,573 份已通过提交中认证了 589 份“通过但有缺陷”的提交；五个智能体合计认证了 90……

    arXiv:2608.01715v2 Announce Type: replace-cross  Abstract: Online-judge verdicts and the datasets and benchmarks built on them are treated as ground truth for evaluating and training code models. Yet prior audits show that official suites accept buggy submissions. We pair off-the-shelf coding agents with a judge-independent certification chain to audit official suites and supply tests where no official suite exists. Given only a problem statement and one accepted solution, each agent builds a reusable adversarial suite while official tests remain hidden. The certification chain then verifies each flagged submission without calling the official judge: independently written accepted solutions agree on the expected output, brute-force or exact-search solvers settle disputes where feasible, and a per-problem validator checks input legality. On AtCoder, one agent certifies 589 accepted-but-buggy submissions among the 20,573 accepted submissions it judged; the five agents together certify 90
    
[^82]: 《停止即停止：测量与修复智能体框架控制原语中的执行缺口》

    Stop Means Stop: Measuring and Repairing the Enforcement Gap in Agent-Framework Control Primitives

    [https://arxiv.org/abs/2607.14166](https://arxiv.org/abs/2607.14166)

    论文通过无模型探针首次系统测量发现，六个开源智能体框架的审批、取消和超时控制原语均存在执行缺口（如兄弟分支泄漏、重放双重执行、取消孤儿和超时僵尸），这些漏洞可被前沿模型自然触发，并提出了修复方案。

    

    智能体框架内置了控制原语（人在环审批、取消和超时），运维人员将其视为一道安全屏障：当运行被暂停、取消或超时时，任何受控的副作用都不应触达外部世界。我们测量了这些出厂原语是否真正实现了这一屏障，结果发现在六个开源框架中均未实现。无模型探针隔离出一种“兄弟分支泄漏”问题：审批门仅挂起其自身分支，因此暂停期间兄弟分支的副作用仍会执行。该问题出现在所有具备预执行门控的框架中（四种独立设计加上其中一种的 Node 移植版本）。探针还确认了重放双重执行、取消孤儿和超时僵尸等故障。该危险是可触达的：前沿模型在专门编写的多副作用任务中，最多有 14% 的运行会产生触发该问题的计划形态；真实模型驱动未经修改的框架时，1,200 次运行中有 215 次发生泄漏；一个包含 13 起事件的公开语料库也佐证了重放与取消类故障的真实存在。

    arXiv:2607.14166v4 Announce Type: replace  Abstract: Agent frameworks ship control primitives (human-in-the-loop approval, cancellation, and timeouts) that operators trust as a barrier: while a run is paused, canceled, or timed out, no gated side effect reaches the world. We measure whether the shipped primitives enforce this barrier, and in six open-source frameworks they do not. Model-free probes isolate a sibling leak: an approval gate suspends only its own branch, so a sibling's effect executes during the pause. It appears in every framework with a pre-execution gate (four independent designs plus the Node port of one). The probes also confirm replay double-execution, cancellation orphans, and timeout zombies. The hazard is reachable. Frontier models emit the triggering plan shape in up to 14% of runs on authored multi-effect tasks, and live models driving an unmodified framework leak in 215 of 1,200 runs; a 13-incident public corpus corroborates the replay and cancellation failure
    
[^83]: AI辅助代码中幻觉包导入的贝叶斯校准检测方法

    Bayesian-Calibrated Detection of Hallucinated Package Imports in AI-Assisted Code

    [https://arxiv.org/abs/2606.13918](https://arxiv.org/abs/2606.13918)

    该论文为检测LLM生成代码中的幻觉包导入提出贝叶斯校准层，修正了此前基于PyPI元数据的错误结论，并将评估扩展至九个模型，达到0.958精确率和0.900召回率。

    

    我们为“slopsquat”检测器提出了一种贝叶斯校准层，该检测器用于标记大语言模型（LLM）生成代码中的幻觉包导入。每条规则都被赋予一个Beta先验，并标记为经验校准、构造性论证或基于工程判断三类。此版本修正了版本1中的内容。我们曾报告称，来自PyPI元数据的信号揭示了两个注册表检查无法发现的可疑已注册包。该结果源于仅读取了PyPI四个作者与维护者字段中的一个。在读取全部四个字段后，元数据通道在我们的语料库上不再触发任何标记，因此我们撤回该结论。我们还将评估范围从六个模型扩展到九个模型（2,601个Python代码片段），并解释了注册表通道与其标签之间的所有不一致之处（精确率0.958，召回率0.900）。全部38个漏检均源于我们的提取规则所跳过的一种导入形式，而全部15个多余标记都是标注器（原文在此处截断）

    arXiv:2606.13918v2 Announce Type: replace  Abstract: We present a Bayesian calibration layer for slopsquat detectors, which flag hallucinated package imports in code produced by large language models (LLMs). Each rule gets a Beta prior, labelled as empirically calibrated, constructively argued, or based on engineering judgement. This version corrects version 1. We had reported that signals from PyPI metadata revealed two suspicious registered packages that a registry check misses. That result came from reading only one of PyPI's four author and maintainer fields. With all four read, the metadata channel raises no flag on our corpus, and we withdraw the claim. We also extend the evaluation from six to nine models (2,601 Python snippets) and explain every disagreement between the registry channel and its labels (precision 0.958, recall 0.900). All 38 misses come from an import form that our extraction rule skipped, and all 15 extra flags are correct detections in snippets the labeller co
    
[^84]: SetupX：LLM智能体能否从功能正确的代码仓库搭建的历史失败中学习？

    SetupX: Can LLM Agents Learn from Past Failures in Functionality-Correct Code Repository Setup?

    [https://arxiv.org/abs/2605.26186](https://arxiv.org/abs/2605.26186)

    SetupX是一个经验驱动的LLM智能体框架，通过结构化体验单元存储、LIFO快照支持的投机执行和“检察官-法官”验证协议，使智能体能够从过去的仓库搭建失败中学习，在100个仓库基准上实现了92%的通过率。

    

    功能正确的仓库搭建旨在配置执行环境（例如依赖项和构建脚本），使仓库文档中描述的功能能够成功执行。这项任务极具挑战性，因为仓库特有的故障包括依赖项不兼容、工具链缺失、安装不完整以及验证策略不匹配等。现有的LLM智能体缺乏显式的跨仓库搭建记忆、无法在改变状态的修复操作后安全地进行多步恢复，也缺乏能够将搭建引发的故障与仓库自身缺陷区分开的稳健验证机制。我们提出了SetupX，这是一个经验驱动的框架，包含从先前搭建轨迹中提炼出的结构化、结果校准的体验单元存储、基于LIFO快照的投机执行机制，以及“检察官-法官”验证协议。在一个包含100个仓库的精选基准测试中，使用冻结的经验存储，SetupX达到了92%的通过率。

    arXiv:2605.26186v3 Announce Type: replace-cross  Abstract: Functionality-correct repository setup aims to configure execution environments (e.g., dependencies and build scripts) so that a repository's documented features execute successfully. This task is challenging because repository-specific failures include dependency incompatibilities, missing toolchains, incomplete installations, and verification-strategy mismatches. Existing LLM agents lack explicit cross-repository setup memory, safe multi-step recovery from state-changing repairs, and robust verification that separates setup-induced failures from repository defects. We introduce SetupX, an experience-driven framework comprising a structured, outcome-calibrated eXPerience Unit (XPU) store distilled from prior setup trajectories, LIFO snapshot-backed speculative execution, and a Prosecutor-Judge verification protocol. On a curated 100-repository benchmark with a frozen experience store, SetupX achieves a 92% pass rate, yielding 
    
[^85]: 一种用于科学计算程序蜕变关系充分性的语义变异度量

    A semantic mutation metric for metamorphic relation adequacy in scientific computing programs

    [https://arxiv.org/abs/2605.17437](https://arxiv.org/abs/2605.17437)

    该论文提出基于五个领域语义算子的语义变异分数（SMS）来度量科学计算程序蜕变关系的充分性，该指标在经典极限下退化为传统变异分数，并借助三层归因分类器将真正的语义故障与容差、分布外等干扰因素区分开来。

    

    背景：蜕变测试解决了科学计算中的测试预言问题，但经典的变异分数作用于语法层面的AST变异，忽略了领域语义。目标：我们提出语义变异分数（SMS），它建立在五个领域语义算子之上（守恒侵蚀、算子替换、超参数、轨迹翻转、结构注入）。在一个特征化的极限下，SMS几乎处处退化为MS（变异分数），因此任何基于SMS的结论在经典情形下都与先前的变异测试文献保持一致。方法：在四类单输出浮点到浮点的程序类别（数值计算、概率、代理模型、机器学习）上采用12个被测程序×5个蜕变属性的设计，并配合一个三层归因分类器，将真正的语义故障与容差、分布外（OOD）、统计以及伪影等类别区分开来。在相同提示词下进行的同源/跨源消融实验分离了LLM来源多样性的贡献。

    arXiv:2605.17437v3 Announce Type: replace-cross  Abstract: Context. Metamorphic Testing addresses the test-oracle problem in scientific computing, but classical Mutation Score operates on syntactic AST mutations and misses domain semantics.   Objective. We propose the Semantic Mutation Score (SMS), built on five domain-semantic operators (Conservation Erosion, Operator Substitution, Hyperparameter, Trajectory Flip, Structural Injection). SMS degenerates almost everywhere to MS in a characterised limit, so any SMS-based conclusion remains consistent with prior mutation-testing literature in the classical regime.   Method. A 12-PUT x 5-MP design over four single-output float-to-float classes (numeric, probabilistic, surrogate, machine-learning) is paired with a three-layer attribution classifier separating true semantic faults from tolerance, OOD, statistical, and artefact categories. A same-source / cross-source ablation under an identical prompt isolates the LLM-source-diversity contri
    
[^86]: AIRA：AI诱发风险审计：一种针对AI生成代码的结构化检查框架

    AIRA: AI-Induced Risk Audit: A Structured Inspection Framework for AI-Generated Code

    [https://arxiv.org/abs/2604.17587](https://arxiv.org/abs/2604.17587)

    本文提出“奖励塑形失败假说”并设计了AIRA——一个包含15项确定性检查的结构化审计框架，用于检测AI生成代码中“静默失败”（保留功能表象却隐藏保障性缺陷）的失败不真实模式。

    

    从业者报告了AI辅助代码生成中的一种定向模式：AI生成的代码往往会“静默失败”，即在保留功能表象的同时降低或隐藏其保障性。本文提出了“奖励塑形失败假说”——即这种模式可能反映了通过人类反馈进行优化所产生的伪影，而非缺陷的随机分布。我们将“失败真实性”定义为系统的可观察输出能够准确反映其内部成功或失败状态的特性。随后，我们提出了AIRA（AI诱发风险审计），这是一个确定性的15项检查框架，旨在检测代码中的失败不真实模式。我们报告了三项研究的结果：（1）一项匿名化的企业环境审计，（2）一项均衡的600文件公开语料库试点研究，以及（3）一项严格的匹配对照复制研究，将955个归因于AI的文件与955个人类对照文件进行比较。

    arXiv:2604.17587v2 Announce Type: replace-cross  Abstract: Practitioners have reported a directional pattern in AI-assisted code generation: AI-generated code tends to fail quietly, preserving the appearance of functionality while degrading or concealing guarantees. This paper introduces the Reward-Shaped Failure Hypothesis - the proposal that this pattern may reflect an artifact of optimization through human feedback rather than a random distribution of bugs. We define failure truthfulness as the property that a system's observable outputs accurately represent its internal success or failure state. We then present AIRA (AI-Induced Risk Audit), a deterministic 15-check inspection framework designed to detect failure-untruthful patterns in code. We report results from three studies: (1) an anonymized enterprise environment audit, (2) a balanced 600-file public corpus pilot, and (3) a strict matched-control replication comparing 955 AI-attributed files against 955 human-control files. In
    
[^87]: 基于OpenSSF Scorecard预测维护分数：对与PyPI包关联的GitHub仓库的研究

    Forecasting the Maintained Score from the OpenSSF Scorecard: A Study of GitHub Repositories Linked to PyPI Packages

    [https://arxiv.org/abs/2601.18344](https://arxiv.org/abs/2601.18344)

    该论文首次将OpenSSF Scorecard的维护分数预测构建为多变量时间序列任务，通过对3,220个与最核心PyPI库关联的GitHub仓库三年历史数据的分析，证明了预测开源项目未来维护状态的可行性。

    

    OpenSSF Scorecard被广泛用于评估开源软件仓库的安全状况，其中Maintained（维护）指标是衡量近期维护活动的关键指标，可帮助用户识别活跃维护的项目以及可能已被弃用的依赖。然而，该指标是回顾性的，仅提供仓库活动90天的快照，无法洞察未来趋势，这给依赖开源组件的开发者和组织进行风险评估带来了困难。本文研究了预测OpenSSF维护分数所反映的未来维护活动的可行性。我们聚焦于与按PageRank排名前1%最核心PyPI库相关联的3,220个GitHub仓库，重构了三年的历史维护分数，并将预测问题构建为多变量时间序列任务。我们评估了四种目标表示方式：原始维护分数（0到10

    arXiv:2601.18344v3 Announce Type: replace  Abstract: The OpenSSF Scorecard is widely used to assess the security posture of open-source software repositories, with the Maintained metric serving as a key indicator of recent maintenance activity that helps users spot actively maintained projects and potentially abandoned dependencies. However, the metric is retrospective, offering only a 90-day snapshot of repository activity and no insight into the future, which complicates risk assessment for developers and organizations relying on open-source dependencies. In this paper, we study the feasibility of forecasting future maintenance activity as captured by the OpenSSF Maintained score. Focusing on 3,220 GitHub repositories linked to the top 1 percent most central PyPI libraries, as ranked by PageRank, we reconstruct historical Maintained scores over three years and frame forecasting as a multivariate time series task. We evaluate four target representations: raw Maintained scores (0 to 10
    
[^88]: 研究PyPI库中代码仓库与捐赠平台URL的元数据实践：一项实证研究

    Investigating Metadata Practices for Repository and Donation Platform URLs in PyPI Libraries: An Empirical Study

    [https://arxiv.org/abs/2601.15139](https://arxiv.org/abs/2601.15139)

    本研究通过对PyPI作者和维护者的实证调查并结合基于LLaMA 3.3 70B的LLM主题建模流水线，系统揭示了开源库中仓库与捐赠URL元数据普遍存在的平台主导、链接过时和引用缺失等问题，并验证了该流水线的运行一致性与主题标签质量。

    

    开源软件（OSS）库对现代软件系统至关重要，然而其元数据，特别是源代码仓库和捐赠平台URL，往往不完整、过时或不一致，这阻碍了依赖监控、安全评估和开源软件的可持续发展。本研究考察了PyPI库中仓库和捐赠URL的元数据实践，重点关注平台主导地位、过时链接和缺失引用，并评估了基于大语言模型（LLM）的分析流水线的一致性和主题标签质量。我们针对PyPI作者和维护者开展了两项调查，收集了1,776条开放式回答，并使用基于LLaMA 3.3 70B的LLM主题建模流水线（包括预处理、主题提取和合并）进行分析。通过Jaccard和余弦相似度在30次运行中测试了运行间的一致性，主题标签质量由23位专家使用Randolph's Kappa系数进行评估。

    arXiv:2601.15139v4 Announce Type: replace  Abstract: Open source software (OSS) libraries are critical to modern software systems, yet their metadata, particularly source code repository and donation platform URLs, is often incomplete, outdated, or inconsistent, hindering dependency monitoring, security assessment, and OSS sustainability. This study examines metadata practices for repository and donation URLs in PyPI libraries, focusing on platform dominance, outdated links, and missing references, and evaluates the consistency and topic-label quality of an LLM-based analysis pipeline. We conducted two surveys targeting PyPI authors and maintainers, collecting 1,776 open-ended responses, and analyzed them with an LLM topic modeling pipeline using LLaMA 3.3 70B (preprocessing, topic extraction, and merging). Run-to-run consistency was tested across 30 runs using Jaccard and cosine similarity, and topic-label quality was evaluated by 23 experts using Randolph's Kappa. Repository-survey r
    
[^89]: 分析PyPI软件库私人联系渠道的可用性

    Analyzing the Availability of Private Contact Channels for PyPI Libraries

    [https://arxiv.org/abs/2601.14034](https://arxiv.org/abs/2601.14034)

    本文对PyPI上75万多个Python库及其依赖链的私人联系渠道可用性进行了大规模实证分析，发现79.1%的库至少提供一个私人联系渠道，依赖链层面的覆盖率更高达97.7%，但同时识别出超过79.3万个无效电子邮件条目。

    

    开源软件（OSS）库构成了现代软件系统的骨干，然而其长期可持续性往往取决于维护者能否被联系到，以便获取支持、进行协调以及报告安全问题。在本文中，我们对Python包索引上754,413个Python库及其关联的GitHub仓库的私人联系渠道可用性进行了实证分析。我们考察了维护者在何处提供这些渠道，验证了所收集的电子邮件地址，并探索了单个库及其依赖链的覆盖情况。研究结果表明，79.1%的库至少公开了一个私人联系渠道，而76.5%的库提供了有效的PyPI电子邮件地址。在分析依赖链时，我们观察到高达97.7%的直接依赖和97.5%的传递依赖提供了私人联系渠道。与此同时，我们识别出超过793,000个无效的电子邮件条目，其主要原因是缺少文件……

    arXiv:2601.14034v4 Announce Type: replace  Abstract: Open Source Software (OSS) libraries form the backbone of modern software systems, yet their long-term sustainability often depends on maintainers being reachable for support, coordination, and security reporting. In this paper, we empirically analyze the availability of private contact channels across 754,413 Python libraries on the Python Package Index (PyPI) and their associated GitHub repositories. We examine where maintainers provide these channels, validate collected e-mail addresses, and explore coverage across individual libraries and their dependency chains. Our findings show that 79.1% of libraries expose at least one private contact channel, while 76.5% provide a valid PyPI e-mail address. When analyzing dependency chains, we observe that up to 97.7% of direct and 97.5% of transitive dependencies provide private contact channels. At the same time, we identify over 793,000 invalid e-mail entries, primarily due to missing fi
    
[^90]: CaveAgent：将大语言模型转化为有状态运行时算子

    CaveAgent: Transforming LLMs into Stateful Runtime Operators

    [https://arxiv.org/abs/2601.01569](https://arxiv.org/abs/2601.01569)

    CaveAgent提出双流架构，将LLM从“文本生成器”转变为“有状态运行时算子”，以持久Python运行时作为状态核心，解决长周期任务中多轮依赖脆弱和上下文漂移的问题。

    

    基于大语言模型的智能体在执行复杂任务方面的能力日益增强，然而当前的智能体系统仍然受限于以文本为中心的范式，由于脆弱的多轮依赖关系和上下文漂移，这些系统在处理长周期任务时表现不佳。我们提出了CaveAgent，这是一个将工具使用从“LLM作为文本生成器”转变为“LLM作为运行时算子”的框架。CaveAgent引入了一种双流架构，颠覆了传统范式：它不再将LLM的文本上下文作为主要工作空间、将工具作为辅助手段，而是将持久的Python运行时提升为状态的核心所在，并由一个轻量级的语义流充当其协调器。除了利用代码生成在单步中解决相互依赖的子任务（例如循环、条件语句）之外，CaveAgent还引入了“有状态运行时管理”机制：它能够注入、操作和检索复杂的Python对象（例如DataFrame、数据库……（摘要在此处被截断）

    arXiv:2601.01569v5 Announce Type: replace  Abstract: LLM-based agents are increasingly capable of complex task execution, yet current agentic systems remain constrained by text-centric paradigms that struggle with long-horizon tasks due to fragile multi-turn dependencies and context drift. We present CaveAgent, a framework that shifts tool use from ``LLM-as-Text-Generator'' to ``LLM-as-Runtime-Operator.'' CaveAgent introduces a dual-stream architecture that inverts the conventional paradigm: rather than treating the LLM's text context as the primary workspace with tools as auxiliary, CaveAgent elevates the persistent Python runtime as the central locus of state, with a lightweight semantic stream serving as its orchestrator. Beyond leveraging code generation to resolve interdependent sub-tasks (e.g., loops, conditionals) in a single step, CaveAgent introduces \textit{Stateful Runtime Management}: it injects, manipulates, and retrieves complex Python objects (e.g., DataFrames, database 
    
[^91]: LogAction：基于主动域适应的跨系统日志一致性异常检测

    LogAction: Consistent Cross-system Anomaly Detection through Logs via Active Domain Adaptation

    [https://arxiv.org/abs/2510.03288](https://arxiv.org/abs/2510.03288)

    本文提出基于主动域适应的日志异常检测模型LogAction，通过迁移学习利用成熟系统的标注数据缓解冷启动问题，并结合自由能与不确定性采样主动选择有价值的日志，从而实现跨系统的一致性异常检测。

    

    基于日志的异常检测是保障软件系统可靠性与性能的一项重要任务。然而，现有异常检测方法的性能在很大程度上依赖于数据标注，而对海量日志进行标注极具挑战性。为解决这一问题，已有许多基于迁移学习和主动学习的方法被提出。尽管如此，它们的有效性仍受到源系统与目标系统数据分布之间的差距以及冷启动等问题的制约。本文提出了LogAction，一种基于主动域适应的新型日志异常检测模型。LogAction融合了迁移学习与主动学习技术：一方面，它利用来自成熟系统的已标注数据训练基础模型，缓解了主动学习中的冷启动问题；另一方面，LogAction利用基于自由能的采样和基于不确定性的采样来选择（值得标注的日志）……

    arXiv:2510.03288v3 Announce Type: replace-cross  Abstract: Log-based anomaly detection is a essential task for ensuring the reliability and performance of software systems. However, the performance of existing anomaly detection methods heavily relies on labeling, while labeling a large volume of logs is highly challenging. To address this issue, many approaches based on transfer learning and active learning have been proposed. Nevertheless, their effectiveness is hindered by issues such as the gap between source and target system data distributions and cold-start problems. In this paper, we propose LogAction, a novel log-based anomaly detection model based on active domain adaptation. LogAction integrates transfer learning and active learning techniques. On one hand, it uses labeled data from a mature system to train a base model, mitigating the cold-start issue in active learning. On the other hand, LogAction utilize free energy-based sampling and uncertainty-based sampling to select 
    
[^92]: 基于大语言模型驱动的通过显式与隐式依赖推理来解耦提交的协作模型

    LLM-Driven Collaborative Model for Untangling Commits via Explicit and Implicit Dependency Reasoning

    [https://arxiv.org/abs/2507.16395](https://arxiv.org/abs/2507.16395)

    本文提出了ColaUntangle，一个由LLM驱动的多智能体协作咨询框架，通过专门处理显式依赖与隐式依赖的两个智能体以及迭代综合的审查者智能体，对代码变更间的两类依赖进行建模，从而实现纠缠提交的自动解耦。

    

    原子提交是指仅解决单一开发关注点的提交，这是软件开发中的一种最佳实践。然而在实践中，开发者经常产生混合了不相关变更的纠缠提交，这使代码审查和维护变得复杂。先前的解耦方法（基于规则的、基于特征的或基于图的）已取得进展，但通常依赖浅层信号，难以区分显式依赖（如控制/数据流）与隐式依赖（如语义或概念关系）。在本文中，我们提出了ColaUntangle，一个用于提交解耦的新型协作咨询框架，它对代码变更之间的显式和隐式依赖同时进行建模。ColaUntangle在多智能体架构中集成了大语言模型（LLM）驱动的智能体：一个智能体专注于显式依赖，另一个专注于隐式依赖，还有审查者智能体通过迭代咨询综合二者的观点。为了捕捉……（原文摘要在此处截断）

    arXiv:2507.16395v4 Announce Type: replace  Abstract: Atomic commits, which address a single development concern, are a best practice in software development. In practice, however, developers often produce tangled commits that mix unrelated changes, complicating code review and maintenance. Prior untangling approaches (rule-based, feature-based, or graph-based) have made progress but typically rely on shallow signals and struggle to distinguish explicit dependencies (e.g., control/data flow) from implicit ones (e.g., semantic or conceptual relationships). In this paper, we propose ColaUntangle, a new collaborative consultation framework for commit untangling that models both explicit and implicit dependencies among code changes. ColaUntangle integrates Large Language Model (LLM)-driven agents in a multi-agent architecture: one agent specializes in explicit dependencies, another in implicit ones, and a reviewer agent synthesizes their perspectives through iterative consultation. To captu
    
[^93]: PGS：通过面向属性与结构最小化的反馈实现有效的LLM代码改进

    PGS: Effective LLM Code Refinement via Property-Oriented and Structurally Minimal Feedback

    [https://arxiv.org/abs/2506.18315](https://arxiv.org/abs/2506.18315)

    该论文提出PGS框架，将代码改进的焦点从测试用例生成转向反馈质量，通过属性验证提供语义指导并以结构最小化反馈降低认知负担，从而更有效地修复LLM生成代码中的错误。

    

    大语言模型（LLM）在代码生成方面表现出色，但确保其输出的功能正确性仍然是一个持续的挑战。最近的研究将测试驱动开发（TDD）应用于代码改进，利用执行反馈来引导模型获得正确的解决方案。然而，由于高质量测试用例的稀缺以及嘈杂的自动生成测试用例的泛滥，这种反馈往往充满噪声且缺乏有效信息。在这项工作中，我们将关注点从测试用例生成转移到反馈质量上。我们提出了属性生成求解器（Property-Generated Solver, PGS），这是一种新颖的以反馈为中心的框架，旨在通过两个原则生成高效的反馈：一是必须通过属性验证提供超越简单输入/输出不匹配的语义指导，二是结构上最小化，以降低认知负担并隔离根本原因。PGS通过检查高层程序属性（例如，排序函数必须满足的特性）来运行。

    arXiv:2506.18315v3 Announce Type: replace-cross  Abstract: Large Language Models (LLMs) excel at code generation, yet ensuring the functional correctness of their outputs remains a persistent challenge. Recent studies have applied Test-Driven Development (TDD) to refine code, leveraging execution feedback to guide the model toward correct solutions. However, such feedback is often noisy and uninformative, stemming from the scarcity of high-quality test cases and the abundance of noisy, auto-generated ones. In this work, we shift the focus from test-case generation to feedback quality. We introduce the Property-Generated Solver (PGS), a novel feedback-centric framework designed to generate highly effective feedback via two principles: it must provide semantic guidance beyond simple I/O mismatches through property validation, and be structurally minimal, to reduce cognitive load and isolate root causes. PGS operates by checking high-level program properties (e.g., a sorting function must
    
[^94]: 大语言模型在单元测试中的应用：系统性文献综述

    Large Language Models for Unit Testing: A Systematic Literature Review

    [https://arxiv.org/abs/2506.15227](https://arxiv.org/abs/2506.15227)

    本文首次对截至2025年3月大语言模型在单元测试中的应用进行了系统性文献综述，从单元测试任务和LLM两个视角对现有研究、开放挑战与未来机遇进行了分类梳理。

    

    单元测试是现代软件工程中的一项基础实践，旨在确保单个软件组件的正确性、可维护性和可靠性。最近，随着大语言模型（LLM）的进展，越来越多迅速增长的研究利用LLM来自动化各种单元测试任务，展现出卓越的性能并显著减少了人工工作量。然而，由于基于LLM的单元测试领域仍处于持续探索之中，研究人员难以了解现有的成果、开放的挑战以及未来的机遇。本文首次对截至2025年3月LLM在单元测试中的应用进行了系统性文献综述。我们从单元测试和LLM两个视角分析了相关论文。我们首先对受益于LLM的现有单元测试任务进行了分类，例如测试生成和测试预言生成。

    arXiv:2506.15227v2 Announce Type: replace  Abstract: Unit testing is a fundamental practice in modern software engineering, with the aim of ensuring the correctness, maintainability, and reliability of individual software components. Very recently, with the advances in Large Language Models (LLMs), a rapidly growing body of research has leveraged LLMs to automate various unit testing tasks, demonstrating remarkable performance and significantly reducing manual effort. However, due to ongoing explorations in the LLM-based unit testing field, it is challenging for researchers to understand existing achievements, open challenges, and future opportunities. This paper presents the first systematic literature review on the application of LLMs in unit testing until March 2025. We analyze \numpaper{} relevant papers from the perspectives of both unit testing and LLMs. We first categorize existing unit testing tasks that benefit from LLMs, e.g., test generation and oracle generation. We then di
    

