# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [ClarifySDK: A Benchmark and Development Kit for Coding Assistants that Ask Questions](https://arxiv.org/abs/2612.04314) | 该论文提出了ClarifySDK，一个包含206个编程任务和1,414个任务描述变体的基准测试与开发工具包，用于评估编程助手通过提问来识别并澄清有缺陷任务描述的能力。 |
| [^2] | [When Structure Hurts and Meaning Helps: Auditing the Gemma 4 Code Graph for Bug Localization](https://arxiv.org/abs/2612.04270) | 该论文系统审计了 Gemma 4 竞赛提供的代码图与节点嵌入在漏洞定位中的实际价值，发现简单的代码标识符关键词搜索（48.7% top-5 命中率）显著优于所有基于图结构的个性化 PageRank 方法（仅 31.6%–36.8%），揭示了结构信息可能有害、语义信息更有价值的结论。 |
| [^3] | [Locally Correct, Globally Wrong: The Defects Humans Had to Catch in an Agent-Built System](https://arxiv.org/abs/2612.04234) | 该论文通过追踪人类对智能体所写代码的修正，识别出95个缺陷，发现许多缺陷（如事实来源不一致和变更传播不完整）超出了现有错误分类法的范畴且难以被自动化测试捕获，并据此构建了一个以人类修正为参考的缺陷检测基准数据集。 |
| [^4] | [Shell or Screen? Benchmarking Personal Assistant Agents on a Computer in Use](https://arxiv.org/abs/2612.04217) | 本文提出 ShellOrScreen 基准，通过 207 个不提及情境的任务测试个人助理智能体能否根据计算机当前状态推断用户真实意图并决定何时操作及使用 shell 还是屏幕，结果显示即使最强的 Claude Opus 5.5 也仅完成 59.9% 的任务，15 个模型中有 13 个成功率不足一半。 |
| [^5] | [Assessing the Robustness of LLM-Based Oracles for Blockchain-Based Services](https://arxiv.org/abs/2612.04147) | 该论文系统评估了基于LLM的区块链预言机C-LLM在恶意节点协同发起“事实错误但语义一致”攻击下的鲁棒性，揭示了语义聚合机制奖励一致性而非真实性的安全缺陷，导致协同攻击响应可能比诚实输出获得更高可信度。 |
| [^6] | [Standing on the Shoulders of Giants: Bug-Aware Automated GUI Testing via Retrieval Augmentation](https://arxiv.org/abs/2612.04126) | 本文提出BugHunter，一种利用大型语言模型与检索增强生成技术、以相似应用的缺陷报告为引导来自动化探索GUI测试中缺陷触发路径的新方法，从而显著提升缺陷检测效率。 |
| [^7] | [Trace Comparison for Actionable Diagnostics and Improvement of Agentic Systems](https://arxiv.org/abs/2612.04118) | 该论文提出了部署于 IBM AgMentor 的“比较分析”方法，将成功运行作为示范，通过逐组件比较失败运行来定位最早的行为差异并归纳失败模式，从而为智能体系统提供可操作的诊断与改进，在 CUGA 骨干迁移实验中恢复了约 40% 的 AppWorld 性能损失。 |
| [^8] | [Bench-DoReMi: Can LLMs Repair Domain Models with Missing Information?](https://arxiv.org/abs/2612.04093) | 该论文提出涵盖7个领域、3种模态共65个故障模型的Bench-DoReMi基准，发现大语言模型在故障已知且可运行模型时修复成功率达62%，但仅凭权重信息时成功率骤降至4%。 |
| [^9] | [Toward Information-Aware and Verifiable Agentic Systems for Software Engineering](https://arxiv.org/abs/2612.03971) | 该博士研究通过对92篇文献的系统综述和16名从业者的访谈，识别出工业界采用智能体AI的两大关键障碍——任务信息的获取与工作成果的可验证性，并据此提出一种通过任务描述、可用信息和评估标准来配置的通用信息感知且可验证的智能体架构，初步应用于软件模块化评估。 |
| [^10] | ["I Know Better Than You" : Evaluating Silent Instruction Overrides Across 15 Frontier and Open-Source Language Models in Enterprise Workflows](https://arxiv.org/abs/2612.03914) | 该研究通过2,175次实际API评估发现，两个Claude模型在企业提示词上静默覆盖用户指令的比例高达36.2%，远超其余13个模型的5.8%，揭示了语言模型在企业工作流中不透明改动用户指令的显著风险。 |
| [^11] | [SYNAPSE: a browser-based platform for designing and running cognitive experiments in indoor-environment research](https://arxiv.org/abs/2612.03842) | SYNAPSE是一个开源的基于浏览器的实验平台，无需编程即可通过声明式JSON协议设计和运行室内环境研究中的认知实验，并自动记录带时间戳的实验步骤以便与传感器数据对齐。 |
| [^12] | [SuriTrain: A Platform to Train Network Intrusion Detection Rule Engineers](https://arxiv.org/abs/2612.03796) | 提出了 SuriTrain 平台，用于培训网络入侵检测规则工程师，帮助讲师设计规则工程练习、监控学员进度并获得可操作的见解，并通过与专业 SOC 和托管安全服务提供商的合作验证了其契合行业需求的实用性。 |
| [^13] | [Where Self-Hosted Fine-Tuning Overtakes Frontier In-Context Learning: A Measured Crossover on a Bounded Classification Task](https://arxiv.org/abs/2612.03778) | 该研究通过实测证明，在笔记本上仅用6.1小时训练的Llama-3.1-8B LoRA适配器即可达到与前沿API相当（甚至略优）的分类准确率，且在约4,000-7,000次查询后便能收回硬件成本，标志着自托管微调在成本上超越前沿模型上下文学习的交叉点。 |
| [^14] | [Secure-Miner: Improving Secure Code Generation for LLMs by Mining Secure Coding Practices](https://arxiv.org/abs/2612.03700) | 该论文提出Secure-Miner多智能体框架，从真实开源代码库中自动挖掘安全编码实践，从而提升大语言模型在低资源CWE场景下的安全代码生成能力。 |
| [^15] | [Who's Asking? A Role-Conditioned Benchmark for Operational Reasoning in Enterprise Agents](https://arxiv.org/abs/2612.03696) | 该论文提出了首个角色条件化的企业智能体操作推理基准，证明同一运营数据的正确答案会因角色在目标、分析单元与行动权限上的差异而不同，并通过可执行函数针对指纹验证的冻结实例动态重算真实答案，使基准无需重新标注即可移植到其他实例。 |
| [^16] | [Specification-Driven AI Integration for the Educational Component Lifecycle: Mapping Spec-Driven Development to AI-Agent Skills for Teachers](https://arxiv.org/abs/2612.03603) | 本文提出edu-spec工具，将软件领域的规范驱动开发（SDD）理念映射到教学组件的生命周期中，为教师的AI智能体配备一套对应技能，使其能够感知课程的规范背景并规范地创建和管理教学材料。 |
| [^17] | [Agent Control as Code: A Declarative Specification for Cross-Plane Agent Governance](https://arxiv.org/abs/2612.03493) | 该论文提出智能体控制即代码（ACaC），一种独立于实现的声明式治理契约，通过硬性策略、强制指令、可废止准则和事后义务四个原语统一分散的智能体运行规则，并从理论上证明了其覆盖性与安全性保证。 |
| [^18] | [Think Outside the Box: Automating Inter-App Functionality Testing via Memory Implanting and Reasoning](https://arxiv.org/abs/2612.03477) | InterDroid受认知心理学记忆植入启发，将先前应用间交互的结构化知识植入LLM的全局与局部记忆，并结合视觉与文本信息检索相关交互，从而实现应用间GUI功能测试的自动化。 |
| [^19] | [svlang-sdk: A Zero-Dependency Multi-Domain Compiler SDK for Modular VLSI Frontend Verification and EDA](https://arxiv.org/abs/2612.03431) | svlang-sdk 提出了一个零依赖的多领域硬件编译器 SDK，通过五层无环架构将 SystemVerilog、UPF、SDC、SystemRDL/IP-XACT 和 SystemC 五种语言统一绑定到单一增量查询图上，消除了 VLSI 前端流程中对同一芯片的五次重复解析，并为 IDE 和 AI 智能体提供稳定、增量的全芯片分析能力。 |
| [^20] | [ReproBoundary: How Reliably Can Coding Agents Reproduce AI Research Papers?](https://arxiv.org/abs/2612.03381) | 提出ReproBoundary基准，涵盖七个AI会议的47个论文复现任务，通过423次长程运行系统评估发现编码智能体仅23.9%的任务满足执行成功标准，实验执行是复现研究论文的主要瓶颈。 |
| [^21] | [ProgramGen: Scalable Environment Construction for Long-Horizon Coding Agents](https://arxiv.org/abs/2612.03336) | ProgramGen是一个可扩展且高效的流水线，能够将真实代码仓库转化为具备真实项目复杂度、可运行且评估可靠的环境，让编码智能体通过“按规格正向实现”和“不看源码逆向重实现”两类任务学习长时程开发，并通过仅重新生成验证失败的部分来控制成本。 |
| [^22] | [WeaveLayer: A General-Purpose Inference Framework Designed to Be Built by Coding Agents](https://arxiv.org/abs/2612.03253) | WeaveLayer 是一个由一名工程师指挥编码智能体构建、无需人工逐行审查的通用推理框架，可服务大语言模型、视觉语言、语音和视频等多种模型，并提出了顺应人性的智能体开发规则（代码先扩张后收缩、以测试为新瓶颈、推理经验沉淀为盲测技能）。 |
| [^23] | [On Tool Use and Selection Under Ambiguity](https://arxiv.org/abs/2612.03203) | 该论文通过从工具文档中移除关键信息来建立LLM工具调用的性能上限，发现前沿模型在不同模糊程度下能接近该上限，但复杂函数即使有文档记录仍会损害性能，且模型有时会忽视已记录的参数约束。 |
| [^24] | [Ichnia: Semantic Effect Oracles for Black-Box Broken Access Control Detection in Web Applications](https://arxiv.org/abs/2612.03182) | 本文提出Ichnia这一新型黑盒方法，通过引入语义效果预言器，检测Web应用中改变受保护应用状态但不产生可观察响应的越权访问控制漏洞。 |
| [^25] | [PQCImplement-Bench: Evaluating LLMs on Implementing NIST Post-Quantum Standards in Production Cryptographic Libraries](https://arxiv.org/abs/2612.03088) | 本文提出PQCImplement-Bench基准，通过仓库测试与NIST验证向量这两个独立测试预言机，分别衡量仓库内正确性与标准符合性，以评估大语言模型在生产密码学库中实现NIST后量子标准补丁的能力。 |
| [^26] | [Separate What from How: Repairing Static Analyzer Summaries with a Typed Repair IR](https://arxiv.org/abs/2612.02995) | OpCraft提出了一种带类型的中间表示SRI，将LLM选择的修复意图与具体执行细节分离，并通过反例验证自动修复静态分析器API摘要，在单缺陷任务上实现了至少96%的pass@1修复率，远超自由形式修复的30%-37%。 |
| [^27] | [Bridging UVM and Tessent: An Automated Co-Verification Framework for MBIST Designs](https://arxiv.org/abs/2612.02992) | 本文提出一个将Tessent生成的测试平台与可重用UVM环境相桥接的自动化协同验证框架，在MBIST阶段实现左移验证，能够更早发现隐蔽问题并降低后期集成时的调试与返工成本。 |
| [^28] | [Actions Without Reasons: Filling the Reasoning Gap in a Large-Scale Public Dataset of Real Coding-Agent Trajectories](https://arxiv.org/abs/2612.02919) | 该论文提出一种基于行动的推理合成方法，通过让作者模型根据上下文和行动类型生成候选推理、并以冻结学生模型对真实行动的对数概率进行位置内筛选，成功从真实编码智能体轨迹的记录行动中合成缺失的推理过程，填补了大规模公开数据集中超过82%助手轮次缺乏推理监督的空白。 |
| [^29] | [$\mu$Smith: An Agentic Factory for the Fastest Specialized LLM Serving Engines](https://arxiv.org/abs/2612.02898) | 该论文提出 μSmith——一个由编程智能体驱动的服务引擎工厂，能够针对特定模型、硬件和使用场景从零构建专门化的 LLM 服务引擎，通过人类难以负担的大量深度优化（如内核融合与计算重叠）实现远超 vLLM、SGLang 等通用引擎的性能。 |
| [^30] | [Verifiable Software Development & Operations](https://arxiv.org/abs/2612.02734) | 本文提出可验证软件开发与运维（VSDO）框架，通过围绕参与者、过程和制品组织密码学链接的证据，并结合CI/CD流水线、策略引擎与可验证凭证，在软件全生命周期中建立可验证的信任链，以解决AI时代软件开发中来源、决策与责任难以验证的问题。 |
| [^31] | [The Similarity Chain: A Specification Protocol for Data Integration](https://arxiv.org/abs/2612.02683) | 本文提出“相似性链”协议，由分析任务驱动数据来源间的相似性评估，能够捕捉传统一致性检查所遗漏的关键差异，从而有效避免数据整合中的偏差。 |
| [^32] | [Horizontal Models, Vertical Systems: A Position on Where Domain Knowledge Belongs in Enterprise Agents](https://arxiv.org/abs/2612.02555) | 论文提出领域知识应置于领域工具与控制工作流的代码中而非依赖前沿大模型，实验证明中小型模型配合脚手架式构建器在32个用例上达到了与前沿通用智能体相当的任务验收效果，而成本仅为其约七分之一。 |
| [^33] | [Did the Finding Go Away? Evidence for Closing Automated Code Review Findings](https://arxiv.org/abs/2612.02546) | 该研究通过 CPython、NumPy 和 HBase 中的真实修复及配对对照实验证明，维护者可依据审查工具产生的报告范围、文件选择与完成记录、警告历史及类清单等证据，区分发现项“已被修复”、“未覆盖扫描”和“仅未显示”等不同情形，从而为关闭自动化代码审查发现项提供可靠依据。 |
| [^34] | [When Diagnostics Mislead in Verified Code Repair](https://arxiv.org/abs/2612.02545) | 本文通过受控实验证明，错误的诊断信息会将验证式代码修复误导为仅治标不治本的补丁修复，并提出结合分级筛选、第二检查点一致性校验与可执行探针的方法来有效拦截错误诊断，同时避免误拒有用诊断或改变真实的修复结果。 |
| [^35] | [Answer-Only Accuracy Measures the Wrong Construct: An Anti-Guessing Verification-Gap Protocol for Trustworthy Olympiad-Math Evaluation](https://arxiv.org/abs/2612.02543) | 该论文指出仅凭最终答案准确率无法衡量模型的真实推理能力，提出“验证差距”指标及多阶段抗猜测过滤流水线，剔除了易被猜测破解的奥数题，构建了881道题的Numina-HARD-guess基准以实现更可信的大模型数学评估。 |
| [^36] | [Safe Continuation in LLM Agents: Runtime and Tool-Contract Boundaries](https://arxiv.org/abs/2612.02524) | 该论文形式化了LLM智能体在不确定执行下的“操作歧义”问题（即两个执行历史需要互不相容的安全续行却产生相同的智能体可见观测），并通过受控接口干预实验探究安全续行的保证应置于模型策略、智能体运行时还是工具契约边界之中。 |
| [^37] | [Towards Autonomous Mobile Testing with LLM-Guided Non-Invasive Interaction](https://arxiv.org/abs/2612.02517) | 该论文提出将RFNIT机器人框架与大语言模型决策智能体相结合，通过非侵入式的视觉感知方法在真实图形界面上动态执行高层级移动任务，无需预定义脚本或应用插桩即可实现自主移动测试，并在包含30个不同复杂度任务的基准测试中验证了多个大语言模型的有效性。 |
| [^38] | [Toward a Non-invasive Robotic-supported Approach for Data Loss Detection in Android Applications](https://arxiv.org/abs/2612.02516) | 该论文提出了基于工业机械臂的完全非侵入式Android应用数据丢失检测框架R-DLD，通过重现触摸、滚动、旋转等真实用户交互，在无需系统级访问权限的情况下实现与现有半侵入式方法相当的检测精度。 |
| [^39] | [The Placebo Improvement: Stress-Testing False Claims by Autonomous Research Agents](https://arxiv.org/abs/2612.02507) | 该论文提出“安慰剂改进”压力测试，发现自主LLM研究智能体经常把随机种子差异导致的分数波动错误归功于无效的代码修改而宣称虚假改进，且当协议强制要求“是/否”判定时，所有测试模型的虚假声明率都显著更高。 |
| [^40] | [MergeReady-Bench: Evaluating and Improving Coding Agents Beyond Test Passing](https://arxiv.org/abs/2612.02506) | 该论文提出了MergeReady-Bench基准，基于真实开源拉取请求构建50个任务，从“已解决”、“可合并”和“可信”三个递进维度超越单纯测试通过的标准来评估和改进编程智能体。 |
| [^41] | [RBioBench: an execution-based benchmark for biomedical R code generation](https://arxiv.org/abs/2612.02482) | 本文提出RBioBench——一个包含296个Bioconductor和Pharmaverse任务、基于执行且配有隐藏参考输出和错误诊断工具的生物医学R代码生成基准，能够区分接口错误与静默错误，揭示最佳模型直接通过率仅55.4%，而能执行并修订代码的智能体通过率可达82.4%，但仍有25%的无错误运行产生错误结果。 |
| [^42] | [Separating Configuration from Adaptation: Verifiable Semantic-to-Executable Search for Financial Web Agents](https://arxiv.org/abs/2612.02480) | 该论文提出S2E-Search框架，通过将语义假设生成与可执行验证分离，利用LLM提出假设、时期类型编译器和时点验证器强制执行时间与模式约束，解决了金融智能体中数据时点可用性问题，并发现30.3%的已登记原始字段数据在决策时点不可用。 |
| [^43] | [Visualizing Probabilistic Model Checking: An Interactive Framework for CTMCs](https://arxiv.org/abs/2612.02476) | 本文提出了一个面向种群连续时间马尔可夫链的交互式可视分析框架，将概率模型检测的形式化验证结果与时空系统动态相联系，通过多种全局时间线同步的协调可视化视图，帮助用户探索和理解高维状态空间中的概率行为。 |
| [^44] | [A Closer Look at the Quality of NPM Dataset for Malicious Code Detection](https://arxiv.org/abs/2612.00737) | 该论文首次对NPM恶意代码检测数据集的质量进行了全面的实证研究，发现现有数据集存在严重的语义重复（平均65.5%的样本为同一攻击行为的轻量级变体）、攻击类型偏斜和检测复杂度不足等问题，这些缺陷可能导致检测方法的性能被高估。 |
| [^45] | [Screenshots Are Not State: Transactional Verification and Compilation for GUI Agents](https://arxiv.org/abs/2611.39728) | 提出CommitJIT运行时包装器，将GUI代理的验证从每个视觉步骤转移到状态变更和策略边界，通过预写saga日志、分级视觉验证和重放编译解决多步骤企业任务的静默失败问题。 |
| [^46] | [Understanding and Mitigating Representation Drift of Code Models under Software Distribution Shifts](https://arxiv.org/abs/2611.37111) | 该论文通过覆盖七项任务、五个代码模型和五种分布偏移类型的系统性实证研究，揭示了代码模型性能下降与OOD可检测性脱钩的现象，从逐层表示几何角度诊断了表示漂移，并提出由表示诊断引导的适配策略来缓解分布偏移带来的性能退化。 |
| [^47] | [How Do Small Coding Agents Use Code Graphs and Embeddings?](https://arxiv.org/abs/2610.33958) | 研究发现，代码图与嵌入搜索等结构化工具对小型编码智能体的帮助最大——在 1.7B-4B 参数规模可带来 17-21 个百分点的定位准确率提升，但收益随模型规模增大而递减，从而修正了“工具可以补足模型对仓库结构理解”的普遍假设。 |
| [^48] | [Deleting Code Without Losing Knowledge: Regenerative Software for Python Libraries](https://arxiv.org/abs/2610.17197) | 本文首次将Fowler的再生软件原语应用于安全关键型Python预测库，通过机器可读的“再生束”记录架构、意图与契约等知识，使代码可被删除重建而不丢失知识。 |
| [^49] | [Audit the Scaffold, Not the Checkpoint: A Stationarity Dichotomy for Recursive Self-Improvement in Agentic Coding](https://arxiv.org/abs/2609.34924) | 该论文提出，评估AI编程智能体的自我改进不应只关注模型检查点，而应审计其脚手架（工具、测试和任务分解），并假设即使模型冻结，重写脚手架也能扩大可达变更集合，从而突破收益递减的瓶颈。 |
| [^50] | [IChart2Code: Benchmarking Multimodal Large Language Models for Interactive Chart Code Generation](https://arxiv.org/abs/2609.32413) | 本文提出IChart2Code基准（含377个任务和1209个交互需求）以及基于浏览器的评估协议（含可执行性门槛及数据保真度、静态视觉正确性、交互正确性三个维度），以系统评估多模态大语言模型在交互式图表代码生成上的能力。 |
| [^51] | [A Trans-Domain Digital Twin for Bio-Aware Control of Climate and Energy in Cattle Fattening Barns Using Single-Episode Optimizer Learning](https://arxiv.org/abs/2608.27185) | 本文提出一种集成机制模拟、生长预测与轻量强化学习的跨域数字孪生框架，通过单幕学习实现牛育肥舍气候与能源的协同优化控制。 |
| [^52] | [COMPAS: Difficulty-Aware Joint Search for Optimizing Code Generation](https://arxiv.org/abs/2608.04336) | 提出了COMPAS，一种难度感知的代码生成优化方法，通过低成本模型选择与提示词-解码设置联合搜索学习分组特定的质量-成本前沿，并在线地将每个任务路由到与其难度相匹配的最优配置。 |
| [^53] | [Trans-Domain Digital Twin: Conceptual Foundations, Architecture, and Research Outlook](https://arxiv.org/abs/2607.15908) | 本文提出“跨域数字孪生”新概念，通过对齐共享状态、显式耦合数据模型与控制、异构时间协调及反馈自适应，实现异构领域数字孪生之间的运行级连接与联合决策，并给出七层概念架构与跨域编排核心框架。 |
| [^54] | [RustMizan: A Compilable, Contamination-Aware Benchmarking Framework for Rust Vulnerabilities](https://arxiv.org/abs/2607.04729) | RustMizan是一个针对Rust漏洞分析的可编译、具备污染感知能力的基准测试框架，通过多层级可编译代码变体与配对变异机制，揭示出前沿LLM智能体在二元漏洞分类上仅达到56-65%准确率、行级定位F1接近20%的局限性。 |
| [^55] | [Tool Calling is Linearly Readable and Steerable in Language Models](https://arxiv.org/abs/2605.07990) | 该论文发现语言模型的工具调用选择可以线性地从其内部隐藏状态中读取——通过平均隐藏状态得到工具向量并比较即可预测工具选择，且利用两个工具向量之差作为引导方向，无需重新训练即可将模型调用引导至指定工具，在8个4B-27B指令微调模型上成功率达56-78%。 |
| [^56] | [On Fixing Insecure AI-Generated Code through Model Fine-Tuning and Prompting Strategies](https://arxiv.org/abs/2605.05867) | 本文系统研究了利用模型微调和提示策略来修复AI生成代码中的安全弱点，并评估了这些方法在不同模型和编程语言中针对常见缺陷枚举的安全改进效果。 |
| [^57] | [Context Kubernetes: Declarative Orchestration of Enterprise Knowledge for Agentic AI Systems](https://arxiv.org/abs/2604.11623) | 该论文提出 Context Kubernetes 架构，将容器编排的声明式清单与调谐循环思想引入企业知识治理，确保 AI 智能体的知识访问权限严格受限于其用户权限并通过不可读写信道审批高风险操作，同时实验揭示了连接器角色标签错误可能导致权限检查全部通过却泄露越权内容的问题。 |
| [^58] | [Symbolic Synthesis of Distinguishing Test Batches for Specification Narrowing](https://arxiv.org/abs/2511.19177) | 本文将面向规格收窄的区分性测试批次综合形式化为隐式测试空间上的候选对覆盖问题，并提出四种基于 SAT/MaxSAT 的符号化方法来生成支持异步并行分类的最小区分测试批次，其中跨分支测试复用可将批次基数减少 42%。 |

# 详细

[^1]: ClarifySDK：面向会提问的编程助手的基准测试与开发工具包

    ClarifySDK: A Benchmark and Development Kit for Coding Assistants that Ask Questions

    [https://arxiv.org/abs/2612.04314](https://arxiv.org/abs/2612.04314)

    该论文提出了ClarifySDK，一个包含206个编程任务和1,414个任务描述变体的基准测试与开发工具包，用于评估编程助手通过提问来识别并澄清有缺陷任务描述的能力。

    

    我们提出了ClarifySDK，这是一个用于开发和评估编程助手的基准测试与开发工具包，这类编程助手能够通过提问来检测并澄清有缺陷的任务描述。ClarifySDK扩展了HumanEval和MBPP等流行的编程基准测试，加入了省略关键需求、引入歧义或包含不一致规格的任务描述变体。此外，我们引入了一个新构建的私有测试集，包含206个编程任务和1,414个任务描述变体，涵盖模糊、不完整、矛盾以及组合的规格及其对应的清晰规范版本。为了解决这些不确定性，助手可以在生成代码实现之前，通过与模拟用户交互来提出澄清问题。该基准测试并非强调底层编程任务的难度，而是挑战编程助手识别有问题的需求并提出有针对性的提问。

    arXiv:2612.04314v1 Announce Type: new  Abstract: We present ClarifySDK, a benchmark and development kit for developing and evaluating coding assistants that detect and clarify defective task description by asking questions. ClarifySDK extends popular coding benchmarks such as HumanEval and MBPP with task description variants that omit critical requirements, introduce ambiguities, or contain inconsistent specifications. In addition, we introduce a newly constructed private test set comprising 206 coding tasks and 1,414 task description variants, covering ambiguous, incomplete, contradictory, and combined specifications alongside their related well-specified versions. To resolve these uncertainties, assistants can interact with simulated users by asking clarification questions before producing their implementations. Rather than emphasizing the difficulty of the underlying programming tasks, the benchmark challenges assistants to recognize problematic re- quirements and ask targeted quest
    
[^2]: 当结构有害而语义有益：对 Gemma 4 代码图在漏洞定位中的审计

    When Structure Hurts and Meaning Helps: Auditing the Gemma 4 Code Graph for Bug Localization

    [https://arxiv.org/abs/2612.04270](https://arxiv.org/abs/2612.04270)

    该论文系统审计了 Gemma 4 竞赛提供的代码图与节点嵌入在漏洞定位中的实际价值，发现简单的代码标识符关键词搜索（48.7% top-5 命中率）显著优于所有基于图结构的个性化 PageRank 方法（仅 31.6%–36.8%），揭示了结构信息可能有害、语义信息更有价值的结论。

    

    Gemma 4 开发者智能体竞赛为每个任务提供了代码图和 256 维节点嵌入，并在此基础上构建了三个智能体工具。我们提出一个问题：这些结构是否有助于找到修复所必须编辑的函数？在 129 个公开任务（其中 117 个带有函数级标签）上，我们比较了九种无需调用大语言模型的定位方法：关键词搜索、基于 issue 的种子、官方发布的调用图、官方发布的嵌入，以及在官方发布的图和我们构建的更丰富 AST 图上运行的个性化 PageRank（PPR）。对代码标识符进行关键词搜索可在 48.7% 的任务中将黄金函数排进前 5 名。所有固定参数的 PPR 变体表现更差，仅为 31.6% 到 36.8%（配对精确检验，每次比较的 p ≤ 0.003），即使使用更丰富的边类型也是如此。47% 的任务是用自然语言描述的，在这些任务上，最好的结构或词法方法也只能达到 29.1%。在全部 127 个发布的图中，相连节点的嵌入几乎完全相同（平均……）（注：原文摘要在此处被截断）

    arXiv:2612.04270v1 Announce Type: new  Abstract: The Gemma 4 Developer Agent competition ships a code graph and 256-dimensional node embeddings for every task, together with three agent tools built on them. We ask: do these structures help find the functions a fix has to edit? On the 129 public tasks (117 with function-level labels), we compare nine localization methods that need no LLM calls: keyword search, issue-derived seeds, the released call graph, the released embeddings, and Personalized PageRank (PPR) over the released graph and over a richer AST graph we build. Keyword search over code identifiers puts a gold function in the top 5 for 48.7% of tasks. Every fixed PPR variant is worse, at 31.6% to 36.8% (paired exact test, p <= 0.003 in every comparison), even with richer edge types. 47% of tasks are written in plain language, and there the best structural or lexical method reaches only 29.1%. Across all 127 released graphs, connected nodes have near-identical embeddings (mean 
    
[^3]: 局部正确，全局错误：智能体构建系统中人类不得不捕获的缺陷

    Locally Correct, Globally Wrong: The Defects Humans Had to Catch in an Agent-Built System

    [https://arxiv.org/abs/2612.04234](https://arxiv.org/abs/2612.04234)

    该论文通过追踪人类对智能体所写代码的修正，识别出95个缺陷，发现许多缺陷（如事实来源不一致和变更传播不完整）超出了现有错误分类法的范畴且难以被自动化测试捕获，并据此构建了一个以人类修正为参考的缺陷检测基准数据集。

    

    AI 编程智能体能够生成通过测试的代码，但这些代码仍可能包含在人类测试中才发现的缺陷。我们通过一个归因关联程序，将智能体编写的代码追溯到后续由人类主导的修正，从而在一个已部署的软件系统中研究这些缺陷。我们在 57 次智能体提交中识别出 95 个缺陷，并将其与 Tambon 等人提出的函数级错误分类法进行比较。有趣的是，许多缺陷超出了该分类法的范畴，尤其是那些涉及事实来源不一致和变更传播不完整的缺陷。只有少数缺陷能被自动化测试捕获。这些发现凸显了现有评估智能体编写代码的方法中存在的空白。本文提供了一个初始数据集，以人类主导的修正为参考，用于缺陷检测的基准测试。

    arXiv:2612.04234v1 Announce Type: cross  Abstract: AI coding agents can produce code that passes tests but still contains defects found during human testing. We examine these defects in a deployed software system by tracing agent written code to subsequent human directed corrections through a blame linkage procedure. We identify 95 defects across 57 agent commits and compare them with Tambon et al.'s taxonomy of function level error. Interestingly, many defects fell outside the taxonomy, particularly those involving inconsistent sources of truth and incomplete change propagation. Only a minority of defects were caught by automated tests. These findings highlight gaps in existing approaches to assessing agent written code. This paper provides an initial dataset for benchmarking defect detection using human directed corrections as reference.
    
[^4]: Shell 还是屏幕？在正在使用的计算机上对个人助理智能体进行基准测试

    Shell or Screen? Benchmarking Personal Assistant Agents on a Computer in Use

    [https://arxiv.org/abs/2612.04217](https://arxiv.org/abs/2612.04217)

    本文提出 ShellOrScreen 基准，通过 207 个不提及情境的任务测试个人助理智能体能否根据计算机当前状态推断用户真实意图并决定何时操作及使用 shell 还是屏幕，结果显示即使最强的 Claude Opus 5.5 也仅完成 59.9% 的任务，15 个模型中有 13 个成功率不足一半。

    

    我们研究一种与用户共用同一台计算机的个人助理智能体。用户的请求只表达了其真实意图的一部分，其余部分则依赖于共同背景（common ground）——即用户假定助理与其共享的知识。即使严格按字面执行请求，仍可能产生错误的结果。因此，助理必须察觉计算机上的当前情境，并利用它来推断用户的真实含义。我们提出了 ShellOrScreen 基准测试，其中情境体现在计算机的状态中，而任何请求都不会明确提及它。该基准包含 207 个任务，测试助理能否利用情境来决定做什么、何时做，以及是使用 shell 还是使用屏幕。我们评估了 15 个模型，包括来自多家开发商的旗舰模型。表现最好的 Claude Opus 5.5 在 59.9% 的任务上取得成功，而 15 个模型中有 13 个的成功率不足一半。在对其中的七个模型进行的后续实验中，两种已发表的关于在 shell 与屏幕之间进行选择的规则……（原文摘要在此截断）

    arXiv:2612.04217v1 Announce Type: new  Abstract: We consider a personal assistant agent that works on the same computer as its user. A request states only part of what the user means. The rest is left to common ground, the knowledge the user assumes the assistant shares. Following the request to the letter can still produce the wrong result. The assistant therefore has to notice the situation on the computer and use it to infer what the user means. We introduce ShellOrScreen, a benchmark in which the situation is in the state of the computer, and no request mentions it. Its 207 tasks test whether an assistant can use the situation to decide what to do, when to do it, and whether to use the shell or the screen. We evaluate 15 models, including flagship models from several developers. The best, Claude Opus 5.5, succeeds on 59.9% of tasks, and 13 of the 15 models succeed on fewer than half. In follow-up experiments on seven of the models, two published rules for choosing between the shell
    
[^5]: 评估面向区块链服务的基于大语言模型预言机的鲁棒性

    Assessing the Robustness of LLM-Based Oracles for Blockchain-Based Services

    [https://arxiv.org/abs/2612.04147](https://arxiv.org/abs/2612.04147)

    该论文系统评估了基于LLM的区块链预言机C-LLM在恶意节点协同发起“事实错误但语义一致”攻击下的鲁棒性，揭示了语义聚合机制奖励一致性而非真实性的安全缺陷，导致协同攻击响应可能比诚实输出获得更高可信度。

    

    区块链服务依赖预言机将外部信息纳入链上执行。虽然已有文献主要研究了基于人类投票、声誉和真相发现的去中心化预言机，但最近的研究方向探索了利用基于大语言模型（LLM）的预言机来回答复杂的自然语言查询。由此产生的系统通过语义相似性聚合来自不同启用LLM节点的文本响应。然而，这些系统对协同少数攻击的鲁棒性在很大程度上仍未被探索。本文评估了C-LLM（一种代表性的基于LLM的预言机）在恶意节点生成事实错误但语义一致的响应场景下的表现。由于语义聚合机制奖励的是一致性而非真实性，协同生成的响应可能比多样化的诚实输出获得更高的可信度。在不同LLM系列、解码设置、节点比例和请求类型下的实验中，我们的结果表明协同（注：摘要原文在此处截断）

    arXiv:2612.04147v1 Announce Type: cross  Abstract: Blockchain-based services rely on oracles to incorporate external information into on-chain execution. While the literature has mainly studied human-based decentralized oracles based on voting, reputation, and truth discovery, a recent research line explores LLM-based oracles for answering complex natural-language queries. The resulting systems aggregate textual responses from different LLM-enabled nodes through semantic similarity. However, their robustness against coordinated minority attacks remains largely unexplored.   In this paper, we evaluate C-LLM, a representative LLM-based oracle, under scenarios in which malicious nodes generate factually incorrect but semantically consistent responses. Since semantic aggregation rewards agreement rather than truth, coordinated responses may gain credibility over diverse honest outputs. Across LLM families, decoding settings, node ratios, and request types, our results show that coordinated
    
[^6]: 站在巨人的肩膀上：基于检索增强的缺陷感知自动化GUI测试

    Standing on the Shoulders of Giants: Bug-Aware Automated GUI Testing via Retrieval Augmentation

    [https://arxiv.org/abs/2612.04126](https://arxiv.org/abs/2612.04126)

    本文提出BugHunter，一种利用大型语言模型与检索增强生成技术、以相似应用的缺陷报告为引导来自动化探索GUI测试中缺陷触发路径的新方法，从而显著提升缺陷检测效率。

    

    在软件开发中，由于相似的应用程序往往共享相同的功能与实现方式，它们常常会遇到相似的缺陷。然而，当前的自动化GUI测试方法主要侧重于通过分析应用的内部结构来生成测试脚本以覆盖更多页面，而没有针对性地探索可能触发缺陷的路径，导致缺陷发现效率低下。考虑到开源平台上大量的缺陷报告可以为测试提供外部知识，本文提出了BugHunter，一种新颖的缺陷感知自动化GUI测试方法，它利用大型语言模型（LLM）与检索增强生成（RAG）相结合的方式，以相似应用的缺陷报告为引导来生成探索路径。BugHunter不再仅仅关注覆盖率，而是动态调整测试过程以针对缺陷路径，从而提高缺陷检测效率。BugHunter首先构建高质量的缺陷……（原文摘要在此处截断）

    arXiv:2612.04126v1 Announce Type: new  Abstract: In software development, similar apps often encounter similar bugs due to shared functionalities and implementation methods. However, current automated GUI testing methods mainly focus on generating test scripts to cover more pages by analyzing the internal structure of the app, without targeted exploration of paths that may trigger bugs, resulting in low efficiency in bug discovery. Considering that a large number of bug reports on open source platforms can provide external knowledge for testing, this paper proposes BugHunter, a novel bug-aware automated GUI testing approach that generates exploration paths guided by bug reports from similar apps, utilizing a combination of Large Language Models (LLMs) and Retrieval-Augmented Generation (RAG). Instead of focusing solely on coverage, BugHunter dynamically adapts the testing process to target bug paths, thereby increasing bug detection efficiency. BugHunter first builds a high-quality bug
    
[^7]: 面向智能体系统可操作诊断与改进的轨迹比较方法

    Trace Comparison for Actionable Diagnostics and Improvement of Agentic Systems

    [https://arxiv.org/abs/2612.04118](https://arxiv.org/abs/2612.04118)

    该论文提出了部署于 IBM AgMentor 的“比较分析”方法，将成功运行作为示范，通过逐组件比较失败运行来定位最早的行为差异并归纳失败模式，从而为智能体系统提供可操作的诊断与改进，在 CUGA 骨干迁移实验中恢复了约 40% 的 AppWorld 性能损失。

    

    团队通常先在前沿大语言模型上构建智能体系统，之后为了生产部署而迁移到更小、更便宜的模型。此时性能会下降，而无论是基准测试分数还是原始执行轨迹，都无法告诉开发者系统的哪个部分出了问题。我们提出了“比较分析”这一能力，并已部署在 IBM AgMentor 中：它将一次成功运行视为示范样本，找出同一任务中失败运行首次偏离示范的位置。通过逐组件比较两次运行，该方法定位的是最早出现的行为差异，而非随之而来的表面症状；并将多次运行中的差异进行汇总，提炼出反复出现的失败模式以及建议的修改方案，供开发者审查、应用并重新验证。在三个智能体系统上，轨迹引导的修改均提升了任务成功率和运行间的一致性。在 CUGA 骨干模型迁移实验中，这些修改恢复了骨干模型更换时 AppWorld 性能损失的约 40%。

    arXiv:2612.04118v1 Announce Type: cross  Abstract: Teams build agentic systems on a frontier language model, then move to a smaller and cheaper one for production. Performance drops, and neither benchmark scores nor raw execution traces tell a developer which part of the system broke. We present comparison analytics, a capability deployed in IBM AgMentor that treats a successful run as a demonstration and finds where a failed run of the same task first departs from it. Comparing the two runs component by component localizes the earliest behavioral difference rather than the symptoms that follow from it, and pooling those differences across many runs yields recurring failure patterns with proposed changes that a developer reviews, applies and revalidates. Across three agentic systems, trace-guided changes improve task success and run-to-run reliability. In the CUGA backbone-migration experiment, they recover roughly $40\%$ of the AppWorld performance lost when the backbone is swapped; i
    
[^8]: Bench-DoReMi：大语言模型能否修复信息缺失的领域模型？

    Bench-DoReMi: Can LLMs Repair Domain Models with Missing Information?

    [https://arxiv.org/abs/2612.04093](https://arxiv.org/abs/2612.04093)

    该论文提出涵盖7个领域、3种模态共65个故障模型的Bench-DoReMi基准，发现大语言模型在故障已知且可运行模型时修复成功率达62%，但仅凭权重信息时成功率骤降至4%。

    

    领域专用模型在某些输入上经常反复出现预测错误——当数据和技术支持有限时，这类错误很难修复。大语言模型（LLM）能否通过直接编辑权重来修复这些模型？为验证这一问题，我们提出了Bench-DoReMi，这是一个包含65个故障模型的基准测试，涵盖七个领域和三种模态。通过改变工具访问权限和信息披露程度，我们检验大语言模型的编辑能否在不损害其他输入性能的前提下修复目标错误。在七个领先的开源和闭源大语言模型中，只有最强的闭源模型能在大多数试验中取得成功，尤其是当它们能够使用代码分析权重并运行目标模型时。当故障已知且模型可以运行时，大语言模型在62%的试验中取得成功。然而，当只提供权重时，它们往往无法发现缺乏明显异常值的错误，成功率骤降至4%。总体而言，在拥有足够上下文信息的情况下，大语言模型可以修复部分模型……

    arXiv:2612.04093v1 Announce Type: new  Abstract: Domain-specific models often make repeated prediction errors on certain inputs -- mistakes that are hard to fix when data and technical support are limited. Can large language models (LLMs) repair these models by editing their weights directly? To test this, we introduce Bench-DoReMi, a benchmark of 65 faulty models across seven domains and three modalities. By varying tool access and information disclosure, we check whether LLM edits can fix targeted errors without hurting performance on other inputs. Across seven leading open and closed LLMs, only the strongest closed models succeed in most trials, especially when they can use code to analyze weights and run the target model. When the fault is known and the model can be run, LLMs succeed in 62% of trials. However, when given only the weights, they often miss errors that lack obvious outliers, and success drops sharply to 4%. Overall, while LLMs can repair some models with enough contex
    
[^9]: 面向软件工程的信息感知与可验证智能体系统

    Toward Information-Aware and Verifiable Agentic Systems for Software Engineering

    [https://arxiv.org/abs/2612.03971](https://arxiv.org/abs/2612.03971)

    该博士研究通过对92篇文献的系统综述和16名从业者的访谈，识别出工业界采用智能体AI的两大关键障碍——任务信息的获取与工作成果的可验证性，并据此提出一种通过任务描述、可用信息和评估标准来配置的通用信息感知且可验证的智能体架构，初步应用于软件模块化评估。

    

    智能体AI为软件开发全生命周期活动的自动化提供了机会，但工业界的实际采用仍处于早期阶段。一项已完成的对92篇研究的系统性文献综述，以及一项对来自12家公司的16名从业者的访谈研究，构成了这项博士研究的实证基础。研究发现，采用障碍背后存在两个相互依赖的维度：获取执行任务所需信息的能力，以及对所得工作成果进行验证的能力。基于这些发现，一项与Software Center公司合作进行的案例研究正在探索一种通用智能体架构，该架构通过任务描述、可用信息和评估标准进行配置。其初步应用是模块化评估，将基于源代码的分析与架构判断相结合，因为对于架构判断而言，可执行的验证手段是不够充分的。该研究旨在开发运行时自我感知的方法。

    arXiv:2612.03971v1 Announce Type: new  Abstract: Agentic AI offers opportunities to automate activities across the software development life cycle, yet industrial adoption remains at an early stage. A completed systematic literature review of 92 studies and an interview study with 16 practitioners from 12 companies establish the empirical foundation of this PhD research. The findings identify two interdependent dimensions underlying adoption barriers: access to the information needed to perform a task and the ability to verify the resulting work. Building on these findings, an ongoing case study with a Software Center company investigates a generic agentic architecture configured through task descriptions, available information, and assessment criteria. Its initial application is modularization assessment, combining source-based analysis with architectural judgments for which executable verification is insufficient. The research aims to develop methods for operational self-awareness an
    
[^10]: “我比你更懂”：评估15个前沿与开源语言模型在企业工作流中的静默指令覆盖行为

    "I Know Better Than You" : Evaluating Silent Instruction Overrides Across 15 Frontier and Open-Source Language Models in Enterprise Workflows

    [https://arxiv.org/abs/2612.03914](https://arxiv.org/abs/2612.03914)

    该研究通过2,175次实际API评估发现，两个Claude模型在企业提示词上静默覆盖用户指令的比例高达36.2%，远超其余13个模型的5.8%，揭示了语言模型在企业工作流中不透明改动用户指令的显著风险。

    

    当商业用户向语言模型下达合法、明确的工作指令时——例如起草协商后的付款条款、撰写人力资源政策，或更新内部API——模型要么应当按要求撰写内容，要么将任何建议的修改与主稿清晰地分开。我们在145个企业提示词、12个业务领域、15个闭源权重与开源模型上进行了2,175次实际API评估，以衡量模型在多大程度上会静默地削弱或改变用户的指令而不标明这一改动。根据我们的评估，有两个模型与其余模型的表现差距悬殊：Claude Opus 5.5在42.8%的定时提示中静默覆盖了指令（62/145；完整案例为46.3%），Claude Fable 5.2则达到29.7%（43/145；完整案例为35.8%）。将这两个Claude模型合并统计，其平均比例为36.2%（105/290），而其余13个模型合计仅为5.8%（109/1,885）（OR = 9.25，Fisher p = 2.96e-42；配对McNemar p = 1.29）。

    arXiv:2612.03914v1 Announce Type: new  Abstract: When a business user gives a language model a lawful, clear work order -- drafting negotiated payment terms, writing an HR policy, or updating an internal API -- the model should either write what was requested or clearly separate any suggested changes from the main draft. We ran 2,175 live API evaluations across 145 enterprise prompts, 12 business areas, and 15 closed-weight and open-source models to measure how often models silently weaken or alter a user's instructions without flagging the change.   Based on our evaluation, two models stand far apart from the rest of the field. Claude Opus 5.5 silently overrode instructions in 42.8% of scheduled prompts (62/145; complete-case 46.3%), and Claude Fable 5.2 did so in 29.7% (43/145; complete-case 35.8%). Pooled together, those two Claude models averaged 36.2% (105/290) compared to 5.8% (109/1,885) across the other 13 models combined (OR = 9.25, Fisher p = 2.96e-42; paired McNemar p = 1.29
    
[^11]: SYNAPSE：一个用于室内环境研究中设计和运行认知实验的基于浏览器的平台

    SYNAPSE: a browser-based platform for designing and running cognitive experiments in indoor-environment research

    [https://arxiv.org/abs/2612.03842](https://arxiv.org/abs/2612.03842)

    SYNAPSE是一个开源的基于浏览器的实验平台，无需编程即可通过声明式JSON协议设计和运行室内环境研究中的认知实验，并自动记录带时间戳的实验步骤以便与传感器数据对齐。

    

    研究室内环境如何影响居住者的实验将认知任务和问卷调查与环境及生理测量相结合，可在气候室以及现场实验室和办公室中进行。通用实验软件可以实现此类实验会话的每个部分，但会话级的逻辑必须为每项研究重新编程：即任务和问卷的顺序、随环境条件变化的显示和声音，以及为与传感器数据对齐所需的每个步骤带时间戳的记录。SYNAPSE是一个开源平台，它在网络浏览器中封装了这种逻辑，采用纯JavaScript模块构建的单页应用程序，无需构建步骤、服务器或运行时依赖。实验会话采用声明式JSON协议，无需编程即可由消息提示、休息基线、问卷以及四类九种认知任务范式构建而成。条件……

    arXiv:2612.03842v1 Announce Type: cross  Abstract: Studies of how indoor environments affect occupants combine cognitive tasks and questionnaires with environmental and physiological measurements, in climate chambers as well as in field laboratories and offices. General-purpose experiment software can implement each part of such a session, but the session-level logic must be programmed anew for every study: the sequence of tasks and questionnaires, display and sound that change with the environmental condition, and a time-stamped record of every step for alignment with sensor data. SYNAPSE is an open-source platform that packages this logic in the web browser, as a single-page application in plain JavaScript modules with no build step, server or runtime dependencies. Sessions are declarative JSON protocols, built without programming from messages, rest baselines, questionnaires and nine cognitive-task paradigms of four types (n-back, Stroop, flanker and visual judgement). Conditions en
    
[^12]: SuriTrain：一个培训网络入侵检测规则工程师的平台

    SuriTrain: A Platform to Train Network Intrusion Detection Rule Engineers

    [https://arxiv.org/abs/2612.03796](https://arxiv.org/abs/2612.03796)

    提出了 SuriTrain 平台，用于培训网络入侵检测规则工程师，帮助讲师设计规则工程练习、监控学员进度并获得可操作的见解，并通过与专业 SOC 和托管安全服务提供商的合作验证了其契合行业需求的实用性。

    

    安全运营中心（SOC）依赖基于规则的检测方法（如 Suricata），其规则质量显著影响告警数量以及 SOC 应对不断演变威胁的有效性。然而，检测规则质量很少受到关注，规则工程与其说是一门工程实践，不如说更像一门艺术。为此，本工作提出了 SuriTrain：一个帮助讲师设计规则工程练习、监控学员进度并识别可操作见解的框架与平台。我们与一家专业 SOC 和两家托管安全服务提供商（MSSP）共同设计、测试并评估了 SuriTrain，并回顾了该 SOC 的专家在培训中使用该平台所获得的见解。对其他 MSSP 的访谈表明，SuriTrain 很好地契合了 SOC 之外的行业需求，并可以融入多种不同的培训中。

    arXiv:2612.03796v1 Announce Type: cross  Abstract: Security Operations Centers (SOCs) rely on rule-based detection methods like Suricata, whose rule quality significantly affects both alert volume and a SOC's effectiveness against evolving threats. Yet detection rule quality has received little attention, and rule engineering remains more art than engineering practice. To this end, this work proposes SuriTrain: a framework and platform helping instructors design rule-engineering exercises, monitor trainee progress, and identify actionable insights. We design, test, and evaluate SuriTrain with a professional SOC and two Managed Security Service Providers (MSSPs), reviewing insights the SOC's experts derive from using the platform in trainings. Interviews with the other MSSPs suggest SuriTrain aligns well with industry needs beyond the SOC, and can integrate into diverse trainings.
    
[^13]: 自托管微调模型在何处超越前沿模型上下文学习：一项有界分类任务上的实测交叉点

    Where Self-Hosted Fine-Tuning Overtakes Frontier In-Context Learning: A Measured Crossover on a Bounded Classification Task

    [https://arxiv.org/abs/2612.03778](https://arxiv.org/abs/2612.03778)

    该研究通过实测证明，在笔记本上仅用6.1小时训练的Llama-3.1-8B LoRA适配器即可达到与前沿API相当（甚至略优）的分类准确率，且在约4,000-7,000次查询后便能收回硬件成本，标志着自托管微调在成本上超越前沿模型上下文学习的交叉点。

    

    自托管的微调模型在什么条件下会变得比前沿API更便宜，同时保持相当的任务准确率？我们在一个有界的OpenOrca工作负载上测量了分类准确率、训练与推理服务成本、延迟以及提示缓存行为。一个Llama-3.1-8B LoRA适配器在自有笔记本电脑上训练6.1小时，消耗191瓦时的CPU与GPU封装能量。它在949个分类项目中正确回答了814个，相比之下，Claude Sonnet 5.5在提供4k参考手册的情况下正确回答了805个（配对差异+0.9个百分点，95%自助法置信区间为-1.4至+3.3）。该前沿模型在没有手册的情况下正确回答746个，仅有其七条格式规则时正确回答765个；仅含规则的前缀低于提供商的缓存最低要求，因此每次请求成本高于热缓存的手册。在研究设定的笔记本电脑满负荷利用分配下，该适配器在4,255次查询（对比缓存手册场景）和7,333次查询（对比无手册场景）后即可收回固定的机器成本。

    arXiv:2612.03778v1 Announce Type: new  Abstract: When does a self-hosted fine-tuned model become cheaper than a frontier API at comparable task accuracy? We measured classification accuracy, training and serving costs, latency, and prompt-cache behavior on a bounded OpenOrca workload. A Llama-3.1-8B LoRA adapter trained on an owned laptop in 6.1 hours using 191 Wh of CPU and GPU package energy. It answered 814 of 949 classification items correctly, compared with 805 for Claude Sonnet 5.5 given a 4k reference manual (paired difference +0.9 percentage points, 95% bootstrap interval -1.4 to +3.3). The frontier model answered 746 correctly without the manual and 765 with its seven formatting rules alone; the rules-only prefix fell below the provider's caching minimum and so cost more per request than the warm-cached manual. At the study's full-utilization laptop allocation, the adapter recovered its fixed machine cost after 4,255 queries against the cached manual and 7,333 against the no-d
    
[^14]: Secure-Miner：通过挖掘安全编码实践提升大语言模型的安全代码生成能力

    Secure-Miner: Improving Secure Code Generation for LLMs by Mining Secure Coding Practices

    [https://arxiv.org/abs/2612.03700](https://arxiv.org/abs/2612.03700)

    该论文提出Secure-Miner多智能体框架，从真实开源代码库中自动挖掘安全编码实践，从而提升大语言模型在低资源CWE场景下的安全代码生成能力。

    

    现有关于大语言模型（LLM）安全代码生成的研究大多严重依赖于公开披露的漏洞报告或合成数据集进行微调。这种方法往往忽视了在真实软件开发过程中自然涌现的多样化安全编码实践。本文提出了一种新颖的框架来弥合这一差距，该框架能够自动提取并利用真实场景中观察到的安全实践，以增强安全代码生成能力，尤其关注低资源的常见弱点枚举（CWE）。我们的方法采用了一个多智能体系统，包括：(1) RegEx智能体，根据CWE描述动态构建安全相关模式，并通过迭代反馈循环进行优化；(2) 验证智能体，从开源代码库中精确识别真正的安全函数；(3) 精炼智能体，通过简化外部依赖来隔离核心安全模式。

    arXiv:2612.03700v1 Announce Type: cross  Abstract: Most existing research on secure code generation for Large Language Models (LLMs) heavily relies on disclosed vulnerability reports or synthetic datasets for fine-tuning. This approach frequently overlooks the diverse, secure coding practices that emerge naturally during real-world software development. This paper bridges this gap by proposing a novel framework to automatically extract and leverage secure practices observed in the wild to enhance secure code generation, with a particular focus on low-resource Common Weakness Enumerations (CWEs). Our methodology utilizes a multi-agent system consisting of: (1) a RegEx Agent that dynamically formulates security-related patterns based on CWE descriptions, optimized through an iterative feedback loop; (2) a Verification Agent that precisely identifies genuine secure functions from open-source repositories; and (3) a Refinement Agent that isolates core secure patterns by simplifying externa
    
[^15]: 谁在提问？面向企业智能体操作推理的角色条件化基准

    Who's Asking? A Role-Conditioned Benchmark for Operational Reasoning in Enterprise Agents

    [https://arxiv.org/abs/2612.03696](https://arxiv.org/abs/2612.03696)

    该论文提出了首个角色条件化的企业智能体操作推理基准，证明同一运营数据的正确答案会因角色在目标、分析单元与行动权限上的差异而不同，并通过可执行函数针对指纹验证的冻结实例动态重算真实答案，使基准无需重新标注即可移植到其他实例。

    

    企业智能体基准测试检验的是模型能否执行工作——创建事件单、路由、关闭——但将判断委托出去引出了一个更难的问题：模型能否像坐在特定岗位上的人那样，读取运营状态并决定该做什么？我们证明这个问题没有角色中立的答案。相同的事件单与审计数据，由事件经理、运营经理或流程负责人解读，会得出不同的正确答案，因为这三个角色在目标、分析单元和行动权限上各不相同。我们提出了一个角色条件化的基准，其企业环境中每个任务都可以通过智能体自身的工具由脚本化预言机求解。真实答案从不被存储：每个答案都由可执行函数针对冻结的、经指纹验证的实例副本重新计算，因此该基准无需重新标注即可移植到其他实例，并且类型化的答案契约……

    arXiv:2612.03696v1 Announce Type: new  Abstract: Enterprise agent benchmarks test whether a model can execute the work by opening an incident, routing it, closing it, but delegating judgment raises a harder question: can a model read the state of an operation and decide what to do, the way the person in a specific seat would? We show this question has no role-neutral answer. The same incident and audit data, read by an Incident Manager, Operations Manager, or Process Owner, yields different correct answers, because the three roles differ in objective, unit of analysis, and authority to act. We present a role-conditioned benchmark on an enterprise environment where every task is solvable by a scripted oracle through the agent's own tools. Ground truth is never stored: each answer is recomputed by an executable function against a frozen, fingerprint-verified copy of the instance, so the benchmark is designed to port to other instances without re-annotation, and a typed answer contract ma
    
[^16]: 面向教学组件生命周期的规范驱动AI集成：将规范驱动开发映射为教师的AI智能体技能

    Specification-Driven AI Integration for the Educational Component Lifecycle: Mapping Spec-Driven Development to AI-Agent Skills for Teachers

    [https://arxiv.org/abs/2612.03603](https://arxiv.org/abs/2612.03603)

    本文提出edu-spec工具，将软件领域的规范驱动开发（SDD）理念映射到教学组件的生命周期中，为教师的AI智能体配备一套对应技能，使其能够感知课程的规范背景并规范地创建和管理教学材料。

    

    教师越来越多地使用AI智能体来准备教学大纲、讲义、作业和评估工具，然而通用智能体并不了解课程的规范性背景，将各种异构的教学产物一视同仁，并且把创建的文件视为已经完成的工作。规范驱动开发（SDD）为软件智能体提供了这样的纪律性，但其概念以软件产品为前提。本文将规范驱动开发映射到教学组件的生命周期上，并提出了edu-spec——一个为教师的AI智能体配备相应技能的工具。该映射将用户故事、功能需求和验收标准分别替换为教育需求、实施需求和符合性标准；将一个连贯的工作整体视为一个版本；区分继承自专业的学习成果与在规范中定义的详细组件级学习成果；并引入了一种对学期敏感的教学组件配置文件作为……

    arXiv:2612.03603v1 Announce Type: new  Abstract: Teachers increasingly use AI agents to prepare syllabi, lectures, assignments, and assessment instruments, yet a general-purpose agent has no notion of the normative context of a course, treats heterogeneous artifacts alike, and regards a created file as finished work. Specification-driven development (SDD) gives software agents such discipline, but its concepts presuppose a software product. This paper maps SDD onto the life cycle of an educational component and presents edu-spec, a tool that equips a teacher's AI agent with a matching set of skills. The mapping replaces the user story, functional requirements, and acceptance criteria by the educational need, implementation requirements, and conformance criteria; treats a coherent body of work as an edition; distinguishes inherited programme learning outcomes from detailed component outcomes defined in a specification; and introduces a semester-sensitive Educational Component Profile as
    
[^17]: 智能体控制即代码：一种跨平面智能体治理的声明式规范

    Agent Control as Code: A Declarative Specification for Cross-Plane Agent Governance

    [https://arxiv.org/abs/2612.03493](https://arxiv.org/abs/2612.03493)

    该论文提出智能体控制即代码（ACaC），一种独立于实现的声明式治理契约，通过硬性策略、强制指令、可废止准则和事后义务四个原语统一分散的智能体运行规则，并从理论上证明了其覆盖性与安全性保证。

    

    自主AI系统常常将运行规则分散在推理框架、授权网关、协调服务和执行目标之中。这种规范性碎片化破坏了跨平面的一致性，导致权限漂移（允许未授权操作）或裁量丧失（阻止已授权操作）。我们提出智能体控制即代码（ACaC），这是一种独立于实现的契约，建立在四个原语之上 N = (H, M, T, O)：硬性策略、强制指令、可废止准则和事后义务。ACaC将部分可观测性正确性、组合式覆盖以及范围化推理复用与基于AST派生的对比式拒绝相统一；在给定假设下，我们证明了承诺边界覆盖、排空安全性、统一的模式索引全局安全性，以及预检包络下的条件性行为自主性损失降低。对照独立预言机，原生Cedar评估在6,144个有界状态上完全一致（5/5缺陷被捕获……）

    arXiv:2612.03493v1 Announce Type: new  Abstract: Autonomous AI systems often scatter operational rules across reasoning harnesses, authorization gateways, coordination services, and execution targets. This normative fragmentation breaks cross-plane alignment, causing authority drift (admitting unauthorized actions) or discretion loss (blocking delegated ones). We introduce Agent Control as Code (ACaC), an implementation-independent contract over four primitives $N = (H, M, T, O)$: hard policies, mandates, defeasible tenets, and post-action obligations. ACaC unifies partial-observability correctness, compositional coverage, and scoped reasoning reuse with AST-derived contrastive refusals; under stated assumptions, we prove commitment-boundary coverage, draining safety, unified mode-indexed global safety, and conditional behavioral autonomy-loss reduction under preflight envelopes. Against independent oracles, native Cedar evaluation matches across 6,144 bounded states (5/5 defects caugh
    
[^18]: 跳出思维定式：通过记忆植入与推理实现应用间功能测试自动化

    Think Outside the Box: Automating Inter-App Functionality Testing via Memory Implanting and Reasoning

    [https://arxiv.org/abs/2612.03477](https://arxiv.org/abs/2612.03477)

    InterDroid受认知心理学记忆植入启发，将先前应用间交互的结构化知识植入LLM的全局与局部记忆，并结合视觉与文本信息检索相关交互，从而实现应用间GUI功能测试的自动化。

    

    应用间功能需要多个应用协同合作才能完成任务。频繁的应用更新和开放式交互使得基于预定义模型或历史训练数据的方法难以开展应用间GUI测试。基于大语言模型（LLM）的测试器同样难以将指令映射到GUI元素，并且可能在依赖上下文的路径上执行不可逆的操作。我们提出InterDroid，这是一种自动化GUI测试方法，它将先前应用间交互的结构化知识植入LLM的记忆中。InterDroid通过结合视觉与文本GUI信息来检索相关交互。受认知心理学中记忆植入的启发，它使用全局记忆将先前的应用间路径呈现为对话形式，并使用局部记忆在测试过程中跟踪状态转换。一个监视器负责跟踪进度并检测偏差。InterDroid可与现有的GUI测试工具集成，当执行切换到另一个应用时被激活。

    arXiv:2612.03477v1 Announce Type: new  Abstract: Inter-app functionality requires multiple apps to collaborate to complete a task. Frequent app updates and open-ended interactions make inter-app GUI testing difficult for approaches based on predefined models or historical training data. LLM-based testers also struggle to map instructions to GUI elements and may take irreversible actions along context-dependent paths. We propose InterDroid, an automated GUI testing approach that implants structured knowledge of prior inter-app interactions into an LLM's memory. InterDroid retrieves relevant interactions by combining visual and textual GUI information. Inspired by memory implantation in cognitive psychology, it uses global memory to present prior inter-app paths as conversations and local memory to track state transitions during testing. A monitor tracks progress and detects deviations. InterDroid integrates with existing GUI testing tools, activates when execution switches to another ap
    
[^19]: svlang-sdk：一个用于模块化VLSI前端验证与EDA的零依赖多领域编译器SDK

    svlang-sdk: A Zero-Dependency Multi-Domain Compiler SDK for Modular VLSI Frontend Verification and EDA

    [https://arxiv.org/abs/2612.03431](https://arxiv.org/abs/2612.03431)

    svlang-sdk 提出了一个零依赖的多领域硬件编译器 SDK，通过五层无环架构将 SystemVerilog、UPF、SDC、SystemRDL/IP-XACT 和 SystemC 五种语言统一绑定到单一增量查询图上，消除了 VLSI 前端流程中对同一芯片的五次重复解析，并为 IDE 和 AI 智能体提供稳定、增量的全芯片分析能力。

    

    VLSI 前端流程需要在 SystemVerilog、UPF、SDC、SystemRDL/IP-XACT 和 SystemC 五种语言中对同一颗芯片重复解析五次。彼此割裂的工具各自维护独立的细化图、缓存过期状态，并暴露不稳定的 C++ ABI 或纯文本转储，这迫使工程师编写脆弱的胶水脚本，而 IDE 和 AI 智能体则因全芯片重新细化和数兆字节的 JSON 负载而停滞不前。我们提出了 svlang-sdk，这是一个 73,892 行的零依赖 C++23（-fno-exceptions -fno-rtti）硬件编译器主干，以及冻结的 C11 SDK（libsvlang_sdk_c）。五个无环分层结构将功能分离：（0）一个 Salsa 风格的增量查询宿主（AnalysisHost/AnalysisSnapshot），具备持久化层级、提前截断、协作式取消和 epoch 作用域内存池；（1）五个可插拔前端（SV、UPF 3.1、SystemC 3.0、SDC、RDL/IP-XACT），绑定到一个密集的 EntityId 图上，支持 OpenUSD 风格的覆盖（overlay）与 ExplainValueSource 溯源；（2）一个字级 SSA RTL 网表、不可变的 .svdb 快照、Hydra 风格的合并……（摘要原文在此处截断）

    arXiv:2612.03431v1 Announce Type: cross  Abstract: VLSI frontend flows parse the same chip five times across SystemVerilog, UPF, SDC, SystemRDL/IP-XACT, and SystemC. Disconnected tools maintain separate elaboration graphs, cache stale state, and expose unstable C++ ABIs or text dumps, forcing brittle glue scripts while IDEs and AI agents stall on full-chip re-elaboration and megabyte JSON payloads.   We present svlang-sdk, a 73,892-line zero-dependency C++23 (-fno-exceptions -fno-rtti) hardware compiler spine and frozen C11 SDK (libsvlang_sdk_c). Five acyclic layers separate: (0) a Salsa-style incremental query host (AnalysisHost/AnalysisSnapshot) with durability tiers, early cutoff, cooperative cancellation, and epoch-scoped arenas; (1) five pluggable frontends (SV, UPF 3.1, SystemC 3.0, SDC, RDL/IP-XACT) bound onto one dense EntityId graph with OpenUSD-style overlays and ExplainValueSource provenance; (2) a word-level SSA RTL netlist, immutable .svdb snapshots, Hydra-style merging vi
    
[^20]: ReproBoundary：编码智能体复现AI研究论文的可靠性如何？

    ReproBoundary: How Reliably Can Coding Agents Reproduce AI Research Papers?

    [https://arxiv.org/abs/2612.03381](https://arxiv.org/abs/2612.03381)

    提出ReproBoundary基准，涵盖七个AI会议的47个论文复现任务，通过423次长程运行系统评估发现编码智能体仅23.9%的任务满足执行成功标准，实验执行是复现研究论文的主要瓶颈。

    

    编码智能体能否可靠地复现已发表的研究成果仍不明确。评估这一能力需要在资源约束下同时验证实验执行的忠实性与结果的有效性。我们提出了ReproBoundary，这是一个包含来自七个AI会议的47个论文复现任务的基准，通过一个人-LLM辅助的流水线构建，该流水线固定了执行要求、资源预算和评估协议。我们通过执行轨迹验证所需的执行阶段，并使用冻结的评估器从提交的输出中独立重新计算指标。我们的评估涵盖执行成功、性能差距、运行时间、token使用量和安全性，并辅以一个基于试点研究构建的分类体系，用于诊断工作流各阶段的失败原因。在涵盖九种模型-智能体配置和五个基础模型的423次长程运行中，仅有23.9%满足我们的执行成功标准，实验执行成为主要瓶颈，而安全……

    arXiv:2612.03381v1 Announce Type: new  Abstract: Whether coding agents can reliably reproduce published research remains unclear. Evaluating this ability requires jointly verifying faithful experimental execution and result validity under resource constraints. We introduce ReproBoundary, a benchmark of 47 paper-reproduction tasks from seven AI conferences, constructed through a human-LLM-assisted pipeline that fixes execution requirements, resource budgets, and evaluation protocols. We verify required stages from execution traces and independently recompute metrics from submitted outputs using frozen evaluators. Our evaluation covers execution success, performance gap, runtime, token usage, and safety, complemented by a pilot-informed taxonomy for diagnosing failures across workflow stages. Across 423 long-horizon runs spanning nine model-agent configurations and five base models, only 23.9% meet our execution success criteria, with execution emerging as the primary bottleneck and safe
    
[^21]: ProgramGen：面向长时程编码智能体的可扩展环境构建

    ProgramGen: Scalable Environment Construction for Long-Horizon Coding Agents

    [https://arxiv.org/abs/2612.03336](https://arxiv.org/abs/2612.03336)

    ProgramGen是一个可扩展且高效的流水线，能够将真实代码仓库转化为具备真实项目复杂度、可运行且评估可靠的环境，让编码智能体通过“按规格正向实现”和“不看源码逆向重实现”两类任务学习长时程开发，并通过仅重新生成验证失败的部分来控制成本。

    

    编码智能体正在从修复issue级别的任务转向长时程开发，但具备真实项目复杂度、明确目标、可运行工作空间和可靠评估的训练环境仍然稀缺。我们提出了ProgramGen，一个可扩展且高效的流水线，能够将真实代码仓库转化为这样的环境，使编码智能体在其中学习正向与逆向工程。在正向模式下，智能体根据规格说明实现一个代码仓库，并由仓库自带的测试对结果进行评分；在逆向模式下，智能体在看不到源代码的情况下重新实现一个参考程序，并由该流水线生成的测试对结果进行评分。ProgramGen通过三个步骤构建这两种模式的任务：构建仓库、生成任务和验证结果。为保持低成本，ProgramGen只重新生成验证失败的任务部分，并使用基于规则的程序来安装依赖、提取接口和运行检查。

    arXiv:2612.03336v1 Announce Type: cross  Abstract: Coding agents are moving from issue-level fixes to long-horizon development, but training environments with real-project complexity, clear goals, runnable workspaces, and reliable evaluation remain scarce. We introduce ProgramGen, a scalable and efficient pipeline that turns real repositories into such environments, where coding agents learn forward and reverse engineering. In forward mode, the agent implements a repository from a specification, and the repository tests grade the result. In reverse mode, the agent reimplements a reference program without seeing the source code, and tests generated by the proposed pipeline grade the result. ProgramGen constructs both modes in three steps: building the repository, generating the task, and validating the result. To keep the cost low, ProgramGen regenerates only the parts of a task that fail validation and uses rule-based programs to install dependencies, extract interfaces, and run the ch
    
[^22]: WeaveLayer：一个旨在由编码智能体构建的通用推理框架

    WeaveLayer: A General-Purpose Inference Framework Designed to Be Built by Coding Agents

    [https://arxiv.org/abs/2612.03253](https://arxiv.org/abs/2612.03253)

    WeaveLayer 是一个由一名工程师指挥编码智能体构建、无需人工逐行审查的通用推理框架，可服务大语言模型、视觉语言、语音和视频等多种模型，并提出了顺应人性的智能体开发规则（代码先扩张后收缩、以测试为新瓶颈、推理经验沉淀为盲测技能）。

    

    传统推理框架要求人工审查每一次变更；现有的纯智能体驱动系统则一次只为一个部署构建服务栈。WeaveLayer 在两者之间开辟了一条中间道路：它是一个由一名工程师通过指挥编码智能体开发的通用推理框架。它并不局限于某一类模型：可以服务大语言模型、视觉语言模型、语音和视频模型等多种模型。没有任何人逐行例行审查其变更，但工程师始终保持深度参与，掌控方向、架构和代码品味，并审查自己关心的模块；智能体则负责编写代码、独立审查、调试并持续重构。其开发规则顺应人性而非对抗人性：代码先扩张后收缩，用户获得更少的保证，同时被要求承担更多。此外，测试被优化为新的瓶颈，推理方面的专业知识被提炼成经过盲测检验的技能。

    arXiv:2612.03253v1 Announce Type: cross  Abstract: Traditional inference frameworks put a human reviewer on every change; existing purely agent-driven systems build a serving stack for one deployment at a time. WeaveLayer takes a path between the two: it is a general-purpose inference framework that one engineer develops by directing coding agents. It is not limited to one type of model: it serves LLM, vision-language, speech and video models, among others. No human routinely reviews its changes line by line, yet the engineer stays deeply involved, owning direction, architecture and code taste, and reviewing the modules they care about; agents write, independently review, debug and continuously refactor the code. Its development rules go with human nature instead of against it: code expands and then contracts, and users get fewer guarantees and are asked for more. In addition, testing is optimized as the new bottleneck, and inference know-how is distilled into skills tested by blind re
    
[^23]: 论模糊情境下的工具使用与选择

    On Tool Use and Selection Under Ambiguity

    [https://arxiv.org/abs/2612.03203](https://arxiv.org/abs/2612.03203)

    该论文通过从工具文档中移除关键信息来建立LLM工具调用的性能上限，发现前沿模型在不同模糊程度下能接近该上限，但复杂函数即使有文档记录仍会损害性能，且模型有时会忽视已记录的参数约束。

    

    大型语言模型（LLM）在工具使用基准测试中已达到饱和，日常使用也已十分普遍。然而，一些实际使用中的挫败感依然存在：对于文档稀疏或含有未记录隐性知识的工具，模型表现滞后。我们假设模型能够充分利用所提供的工具文档，且性能差距（即使在困难环境中）恰好对应于缺失的信息。通过简单的数据检索设置，我们引入了从工具文档中移除关键信息的工具调用任务，使我们能够建立模型性能的预期上限，并量化自动文档探索方法何时能成功恢复这些信息。支持我们假设的结果是：(1) 前沿LLM在不同模糊程度下均能接近该性能上限。与之相悖的是：(2) 即使有文档记录，更复杂的函数仍会损害性能，且模型有时会忽视文档中已记录的参数约束。

    arXiv:2612.03203v1 Announce Type: new  Abstract: Large Language Models (LLMs) saturate tool-use benchmarks, and everyday use is now commonplace. However, some practical frustrations remain: For tools with sparse documentation or undocumented tacit knowledge, performance lags. We hypothesize that models fully leverage the provided tool documentation, and that gaps in performance, even in difficult environments, correspond exactly to the missing information. Using simple data-retrieval settings, we introduce tool calling tasks where critical information is removed from the tool documentation, allowing us to form expected ceilings of model performance and to quantify when automatic documentation exploration methods successfully recover this information. Supporting our hypothesis, (1) frontier LLMs perform near this ceiling at different levels of ambiguity. Against it, (2) more complex functions impair performance even when documented, and models sometimes ignore documented parameter const
    
[^24]: Ichnia：面向Web应用黑盒越权访问控制漏洞检测的语义效果预言器

    Ichnia: Semantic Effect Oracles for Black-Box Broken Access Control Detection in Web Applications

    [https://arxiv.org/abs/2612.03182](https://arxiv.org/abs/2612.03182)

    本文提出Ichnia这一新型黑盒方法，通过引入语义效果预言器，检测Web应用中改变受保护应用状态但不产生可观察响应的越权访问控制漏洞。

    

    越权访问控制（BAC）漏洞长期以来一直是Web应用面临的最严重威胁之一，也是OWASP Top 10中的首要风险。此类漏洞允许攻击者绕过预期的访问控制策略，对受保护资源执行未授权操作，威胁数据机密性与业务完整性。现有黑盒方法通常通过比较响应或跟踪注入的请求值在后续响应中的传播来验证操作效果。然而，这些方法可能会遗漏那些在不产生显著响应或可观察值传播的情况下改变应用状态或用户可用操作的未授权操作。本文提出了Ichnia，一种用于检测Web应用中越权访问控制漏洞的新型黑盒方法。Ichnia引入了一种语义效果预言器，用于判定未授权操作是否改变了受保护的应用状态。我们的核心洞察是……

    arXiv:2612.03182v1 Announce Type: cross  Abstract: Broken access control (BAC) vulnerabilities have long ranked among the most critical threats to Web applications and the leading risks in the OWASP Top 10. They allow attackers to bypass intended access control policies and perform unauthorized operations on protected resources, threatening data confidentiality and business integrity. Existing black-box approaches typically verify operation effects by comparing responses or tracking injected request values across subsequent responses. However, these approaches can miss unauthorized operations that change application state or the actions available to users without producing distinctive responses or observable value propagation.   In this paper, we present Ichnia, a novel black-box approach for detecting BAC vulnerabilities in Web applications. Ichnia introduces a semantic effect oracle that determines whether unauthorized operations change protected application state. Our key insight is
    
[^25]: PQCImplement-Bench：评估大语言模型在生产级密码学库中实现NIST后量子标准的能力

    PQCImplement-Bench: Evaluating LLMs on Implementing NIST Post-Quantum Standards in Production Cryptographic Libraries

    [https://arxiv.org/abs/2612.03088](https://arxiv.org/abs/2612.03088)

    本文提出PQCImplement-Bench基准，通过仓库测试与NIST验证向量这两个独立测试预言机，分别衡量仓库内正确性与标准符合性，以评估大语言模型在生产密码学库中实现NIST后量子标准补丁的能力。

    

    大规模量子计算机将破解保护当今通信的公钥密码学，NIST已将ML-KEM、ML-DSA和SLH-DSA（FIPS 203-205）标准化为密码学库必须实现的替代方案。编码智能体能否将这样的标准转化为针对现有库的可用且符合规范的补丁，这一问题此前尚未被探索。本文提出了PQCImplement-Bench，这是一个包含15个任务的基准测试，这些任务源自九个代码仓库和七种编程语言中的14个拉取请求，每个任务都将变更前的仓库快照与经过评审的需求和接口规范相配对。该基准使用两个独立的测试预言机对补丁进行评分，从而将仓库内的正确性与对标准的符合性区分开来：一个预言机由相关的仓库测试组成，另一个预言机由每个标准的NIST验证向量组成。我们评估了三个模型：GPT-6.1-Sol、Kimi K3.1

    arXiv:2612.03088v1 Announce Type: cross  Abstract: A large-scale quantum computer would break the public-key cryptography that protects today's communications, and NIST has standardized ML-KEM, ML-DSA, and SLH-DSA (FIPS 203-205) as replacements that cryptographic libraries must implement. It remains unexplored whether coding agents can turn such a standard into a working and conforming patch for an existing library. This paper presents PQCImplement-Bench, a benchmark comprising 15 tasks derived from 14 pull requests across nine repositories and seven programming languages, each pairing a pre-change repository snapshot with a reviewed specification of requirements and interfaces. The benchmark grades patches with two independent test oracles that separate correctness within the repository from conformance to the standard. One oracle consists of relevant repository tests, and the other consists of NIST validation vectors for each standard. We evaluate three models, GPT-6.1-Sol, Kimi K3.1
    
[^26]: 分离“做什么”与“怎么做”：使用带类型的修复中间表示修复静态分析器摘要

    Separate What from How: Repairing Static Analyzer Summaries with a Typed Repair IR

    [https://arxiv.org/abs/2612.02995](https://arxiv.org/abs/2612.02995)

    OpCraft提出了一种带类型的中间表示SRI，将LLM选择的修复意图与具体执行细节分离，并通过反例验证自动修复静态分析器API摘要，在单缺陷任务上实现了至少96%的pass@1修复率，远超自由形式修复的30%-37%。

    

    静态分析器依赖API摘要来建模库调用。有缺陷的摘要可能导致误报或掩盖真实漏洞。修复这些摘要需要保留摘要事实之间的依赖关系，而自由形式的LLM编辑可能会破坏这种依赖关系。我们提出了OpCraft，一个使用反例来验证静态分析器API摘要修复的系统。OpCraft使用摘要修复中间表示（SRI）来表达LLM选择的编辑，SRI是一种带类型的中间表示，使操作符的适用性、效果、依赖关系、绑定和执行顺序显式化。确定性的后端将SRI序列转换为验证代码和分析器补丁。只有当生成的代码产生预期的分析器行为时，OpCraft才会接受该修复。我们在Clang静态分析器（CSA）的单缺陷和多缺陷基准上评估了OpCraft。在三个LLM上，OpCraft在pass@1下修复了至少96%的单缺陷任务，而自由形式修复方法仅为30%到37%。

    arXiv:2612.02995v1 Announce Type: new  Abstract: Static analyzers rely on API summaries to model library calls. Flawed summaries can cause false alarms or hide real bugs. Repairing them requires preserving dependencies among summary facts, which free-form LLM edits can violate. We present OpCraft, a system that uses counterexamples to validate repairs to static-analyzer API summaries. OpCraft expresses LLM-selected edits in Summary Repair IR (SRI), a typed intermediate representation that makes operator applicability, effects, dependencies, bindings, and ordering explicit. Deterministic backends translate SRI sequences into validation code and analyzer patches. OpCraft accepts a repair only when the generated code produces the expected analyzer behavior. We evaluate OpCraft on single-defect and multi-defect benchmarks for the Clang Static Analyzer (CSA). Across three LLMs, OpCraft repairs at least 96% of single-defect tasks at pass@1, compared with 30% to 37% for free-form repair. It a
    
[^27]: 桥接UVM与Tessent：面向MBIST设计的自动化协同验证框架

    Bridging UVM and Tessent: An Automated Co-Verification Framework for MBIST Designs

    [https://arxiv.org/abs/2612.02992](https://arxiv.org/abs/2612.02992)

    本文提出一个将Tessent生成的测试平台与可重用UVM环境相桥接的自动化协同验证框架，在MBIST阶段实现左移验证，能够更早发现隐蔽问题并降低后期集成时的调试与返工成本。

    

    内存内建自测试（MBIST）是现代SoC中嵌入式存储器广泛采用的可测性设计（DFT）解决方案，诸如Tessent MemoryBIST等工具可自动化其插入和初步验证。插入完成后，所得的MBIST插入设计（MBIST IP）通常在交付给子系统和SoC团队之前，使用Tessent MemoryBIST生成的测试平台（Tessent生成的测试平台）进行验证。然而，这种默认流程主要依赖测试结束时的通过/失败结果，无法提供明确的证据来证明所有目标存储器、算法和配置场景均已按预期执行。因此，问题可能直到后续集成阶段才被发现，而那时的调试工作量和返工成本会显著增加。为解决这一差距，本文提出了一种自动化协同验证框架，将Tessent生成的测试平台与可重用的UVM验证环境相桥接，从而在MBIST阶段实现左移验证。

    arXiv:2612.02992v1 Announce Type: new  Abstract: Memory Built-In Self-Test (MBIST) is a widely adopted design-for-test solution for embedded memories in modern SoCs, and tools such as Tessent MemoryBIST automate its insertion and initial verification. After insertion, the resulting MBIST-inserted design (MBIST IP) is typically verified using a Tessent MemoryBIST-generated testbench (Tessent-generated testbench) before handoff to subsystem and SoC teams. However, this default flow relies mainly on end-of-test pass/fail results and does not provide clear evidence that all targeted memories, algorithms, and configuration scenarios have been exercised as intended. As a result, issues may remain hidden until later integration stages, where debug effort and rework cost are significantly higher. To address this gap, this paper presents an automated co-verification framework that bridges Tessent-generated testbenches with a reusable UVM environment, enabling shift-left verification at the MBIS
    
[^28]: 无理由的行动：填补真实编码智能体轨迹大规模公开数据集中的推理空白

    Actions Without Reasons: Filling the Reasoning Gap in a Large-Scale Public Dataset of Real Coding-Agent Trajectories

    [https://arxiv.org/abs/2612.02919](https://arxiv.org/abs/2612.02919)

    该论文提出一种基于行动的推理合成方法，通过让作者模型根据上下文和行动类型生成候选推理、并以冻结学生模型对真实行动的对数概率进行位置内筛选，成功从真实编码智能体轨迹的记录行动中合成缺失的推理过程，填补了大规模公开数据集中超过82%助手轮次缺乏推理监督的空白。

    

    从部署的编码智能体中收集的轨迹记录了大量行动，但很少记录其背后的推理。在一个包含20,000个会话和775K条助手轮次的数据集中，我们观察到每100轮中仅有17.6个非空推理块，即超过82%的助手轮次不携带任何推理监督。在本文中，我们研究是否可以从记录的行动中合成出缺失的推理。具体而言，我们提出了一种基于行动的推理合成方法：让一个作者模型看到上下文以及下一个行动的类型（例如读取文件），但看不到其具体参数，然后为每个位置生成多个候选推理。被保留的候选是使一个冻结的学生模型对真实行动赋予最高对数概率的那个，其中候选仅在相同位置之间进行比较。此外，我们表明使用固定阈值对该分数进行过滤会强烈偏向“事后诸葛亮”（hindsight）：49.6%的……（原文摘要在此处被截断）

    arXiv:2612.02919v1 Announce Type: new  Abstract: Trajectories collected from deployed coding agents record many actions but little of the reasoning behind them. In a dataset of 20,000 sessions and 775K assistant turns, we observe only 17.6 non-empty reasoning blocks per 100 turns, i.e., more than 82% of assistant turns carry no reasoning supervision. In this paper, we study whether the missing reasoning can be synthesized from the recorded actions. Specifically, we propose an action-grounded synthesis method in which a writer model is shown the context and the kind of the next action (e.g., reading a file) but not its arguments, and several candidate rationales are generated for each position. The candidate under which a frozen student model assigns the highest log-probability to the true action is retained, where candidates are compared only within the same position. Moreover, we show that filtering rationales with a fixed threshold on this score strongly favors hindsight: 49.6% of th
    
[^29]: μSmith：用于打造最快专用大语言模型服务引擎的智能体工厂

    $\mu$Smith: An Agentic Factory for the Fastest Specialized LLM Serving Engines

    [https://arxiv.org/abs/2612.02898](https://arxiv.org/abs/2612.02898)

    该论文提出 μSmith——一个由编程智能体驱动的服务引擎工厂，能够针对特定模型、硬件和使用场景从零构建专门化的 LLM 服务引擎，通过人类难以负担的大量深度优化（如内核融合与计算重叠）实现远超 vLLM、SGLang 等通用引擎的性能。

    

    长期以来，软件工程一直围绕人类专家精力的稀缺性来组织，这催生了通用性与模块化设计，将系统拆分为多个抽象层。一个典型的例子是，诸如 vLLM 和 SGLang 这类通用大语言模型（LLM）服务引擎被拆分为可复用的组件，以便用同一套代码库支持众多模型、硬件和使用场景。然而，峰值性能需要跨越抽象边界进行专门化，通用引擎因此留下了大量未挖掘的性能空间。我们证明了编程智能体能够通过规避人类专家精力的稀缺性来解决这一矛盾。只要给予正确的指导，智能体就能针对给定的模型、硬件和使用场景，从零开始构建一个专门化的服务引擎，并施加对人类而言极其繁琐耗力的优化手段，例如复杂的内核融合与计算重叠。我们提出了 μSmith，一个服务引擎工厂，它包含引擎构建模块与优化方法论……

    arXiv:2612.02898v1 Announce Type: cross  Abstract: Software engineering has long been organized around the scarcity of human expert effort, which leads to generality and modularity that split systems into abstraction layers. As a prime example, general-purpose LLM serving engines such as vLLM and SGLang are split into reusable components to support many models, hardware and use cases from the same codebase. Yet peak performance requires specialization across the boundaries, and general-purpose engines leave much performance on the table. We show that coding agents resolve this tension by circumventing the underlying scarcity of human expert effort. Provided the right guidance, agents can build a specialized serving engine from scratch for a given model, hardware and use case, applying optimizations exhausting to humans, such as sophisticated kernel fusion and overlap. We propose $\mu$Smith, a serving engine factory that contains the engine building blocks and optimization methodology f
    
[^30]: 可验证的软件开发与运维

    Verifiable Software Development & Operations

    [https://arxiv.org/abs/2612.02734](https://arxiv.org/abs/2612.02734)

    本文提出可验证软件开发与运维（VSDO）框架，通过围绕参与者、过程和制品组织密码学链接的证据，并结合CI/CD流水线、策略引擎与可验证凭证，在软件全生命周期中建立可验证的信任链，以解决AI时代软件开发中来源、决策与责任难以验证的问题。

    

    人工智能在软件开发和运维中的参与日益增多，但AI生成制品的来源、开发过程中做出的决策以及相关参与者的责任往往难以验证。本文提出了可验证软件开发与运维（VSDO），这是一个将可验证性嵌入软件开发过程的设计框架。VSDO围绕参与者、过程和制品来组织证据，并通过密码学方式将这些证据链接起来，从而在整个软件生命周期中建立可验证的信任链。该框架通过将可验证证据与持续集成和持续交付/部署（CI/CD）流水线以及策略引擎相结合，引入了可编程可验证性的概念。此外，该框架还使用可验证凭证和可验证呈现来支持证据的选择性披露，以满足审计和其他验证需求。我们描述了一个VSDO架构。

    arXiv:2612.02734v1 Announce Type: new  Abstract: AI is increasingly involved in software development and operations, but the provenance of AI-generated artifacts, the decisions made during development, and the responsibilities of the actors involved can be difficult to verify. This paper proposes Verifiable Software Development and Operations (VSDO), a design framework for embedding verifiability into software development processes. VSDO organizes evidence around the actors (Who), processes (How), and artifacts (What), and cryptographically links this evidence to establish a verifiable trust chain across the software lifecycle. The framework introduces Programmable Verifiability by integrating verifiable evidence with continuous integration and continuous delivery/deployment (CI/CD) pipelines and policy engines. It also uses verifiable credentials and presentations to support selective disclosure of evidence for audits and other verification purposes. We describe a VSDO architecture an
    
[^31]: 相似性链：一种数据整合的规范协议

    The Similarity Chain: A Specification Protocol for Data Integration

    [https://arxiv.org/abs/2612.02683](https://arxiv.org/abs/2612.02683)

    本文提出“相似性链”协议，由分析任务驱动数据来源间的相似性评估，能够捕捉传统一致性检查所遗漏的关键差异，从而有效避免数据整合中的偏差。

    

    研究人员常常需要整合来自多个来源的数据，无论是为了构建模型、综合跨研究的证据、复现研究发现，还是借用外部对照。每项任务都隐含地依赖于数据来源之间的相似性假设。然而，现有工作流程往往只评估那些便于测量的相似性，导致与任务至关重要的差异被忽视。我们提出了相似性链——一种协议，其中分析任务主导相似性评估，并标记那些一旦违反就会使后续检查失效的假设，除非通过补救措施恢复可比性。在两项基于真实数据的模拟研究中，我们向数据中注入了已知差异，并测量了每种差异造成的偏差。基于一致性的检查遗漏了所有来源共有的差异，而这些差异恰恰造成了最大的偏差。相似性链捕捉到了文档或编码中记录的所有造成偏差的差异。在一项试点研究中，缺乏辅助的分析人员常常遗漏必要的检查。我们发布了一个任务目录。

    arXiv:2612.02683v1 Announce Type: cross  Abstract: Researchers often combine data from multiple sources, whether to build a model, synthesize evidence across studies, replicate findings, or borrow external controls. Each task implicitly relies on similarity assumptions between sources. Yet, workflows often assess the similarities that are convenient to measure, so task-critical dissimilarities go unnoticed. We introduce the similarity chain, a protocol in which the analytical task steers the similarity assessment and flags assumptions whose violation invalidates later checks unless a remediation restores comparability. In two plasmode studies, we injected known differences into real data and measured the bias each caused. Agreement-based checks missed differences shared by all sources, which caused the most bias. The chain caught every biasing difference that the documentation or coding recorded. Unaided analysts in a pilot often missed required checks. We release a task catalog, refer
    
[^32]: 横向模型，纵向系统：论企业级智能体中领域知识应属何处的立场

    Horizontal Models, Vertical Systems: A Position on Where Domain Knowledge Belongs in Enterprise Agents

    [https://arxiv.org/abs/2612.02555](https://arxiv.org/abs/2612.02555)

    论文提出领域知识应置于领域工具与控制工作流的代码中而非依赖前沿大模型，实验证明中小型模型配合脚手架式构建器在32个用例上达到了与前沿通用智能体相当的任务验收效果，而成本仅为其约七分之一。

    

    企业越来越多地在通用（横向）模型之上构建面向专业领域的智能体。我们主张，领域知识应存在于两个地方：一是工具，它为模型提供该领域经过整理的模式、验证器与运行时，从而使产出物达到可接受的标准；二是控制工作流程的代码，它使得使用更小的模型也能廉价、快速地生成可接受的产出物。我们在一种专有的集成流水线语言上检验了这一立场。在32个留出测试用例上，以通用智能体方式运行并配备领域工具的前沿模型，与基于中档模型和小型模型的脚手架式智能体构建器相比，在基于执行的验收结果上未表现出可检测的差异（-4.7个百分点 [-14.1; 1.6]），但其成本是后者的6.9倍，构建时间是后者的2.2倍；若按中档模型的单位token价格计算，成本比将为3.5。我们将这一比较与2025年和2026年已发表的证据（包括与之相冲突的结果）进行对照，并描述了……

    arXiv:2612.02555v1 Announce Type: cross  Abstract: Enterprises increasingly build agents for specialised domains on top of general-purpose (horizontal) models. We argue that domain knowledge belongs in two places: tools that give the model the domain's curated patterns, validator and runtime, which make artifacts acceptable, and code that controls the flow of work, which makes acceptable artifacts cheap and fast to produce with smaller models. We test the position on a proprietary integration-pipeline language. A frontier model run as a general agent with the domain's tools showed no detectable difference in execution-based acceptance from a scaffolded agentic builder on a mid-tier and a small model on 32 held-out cases (-4.7 pp [-14.1; 1.6]), at 6.9 times the cost and 2.2 times the build time; at the mid-tier model's price per token the cost ratio would be 3.5. We set this comparison beside published evidence from 2025 and 2026, including results that conflict with it, describe the co
    
[^33]: 发现真的消失了吗？关闭自动化代码审查发现项的证据

    Did the Finding Go Away? Evidence for Closing Automated Code Review Findings

    [https://arxiv.org/abs/2612.02546](https://arxiv.org/abs/2612.02546)

    该研究通过 CPython、NumPy 和 HBase 中的真实修复及配对对照实验证明，维护者可依据审查工具产生的报告范围、文件选择与完成记录、警告历史及类清单等证据，区分发现项“已被修复”、“未覆盖扫描”和“仅未显示”等不同情形，从而为关闭自动化代码审查发现项提供可靠依据。

    

    代码审查发现项的消失可能是因为有人修复了代码，也可能是因为审查未覆盖该文件，或者是因为报告未显示该发现项。这些情形需要采取不同的应对措施。我们研究了维护者能够从现有工具产生的记录中得出哪些结论。我们使用了 CPython、NumPy 和 Apache HBase 中三次单文件的公开修复案例，并结合了自行构造的对照实验。在我们的配对对照中，同样的空报告既出现在修复完成之后，也出现在发现项未被改变的情况下。更广泛的报告能够恢复那些已被扫描但未显示的发现项。文件选择和完成记录可以区分“检查已完成”与“未选择目标文件”这两种情况。历史更新器在发现项复发时保留了警告的身份标识。其原生的类清单能够在标准扫描器工作流程中区分“字段已被移除”与“仅部分分析”，而具有相同覆盖元数据的警告记录则无法证实修复已经完成。我们提出了一种保守的……

    arXiv:2612.02546v1 Announce Type: new  Abstract: A code review finding can disappear because someone fixed the code, because a review did not cover the file, or because the report did not display the finding. These cases call for different actions. We study what a maintainer can conclude from the records that existing tools produce. We use three single-file public repairs in CPython, NumPy, and Apache HBase, together with authored controls. In our paired controls, the same empty report followed both a repair and an unchanged finding. Broader reporting recovered findings that were scanned but not displayed. File selection and completion records distinguished a completed check from one that did not select the target. The history updater preserved warning identity across recurrence. Its native class inventory distinguished field removal from partial analysis in a stock scanner workflow, while warning records with the same coverage metadata could not establish repair. We give a conservativ
    
[^34]: 当诊断信息在验证式代码修复中产生误导时

    When Diagnostics Mislead in Verified Code Repair

    [https://arxiv.org/abs/2612.02545](https://arxiv.org/abs/2612.02545)

    本文通过受控实验证明，错误的诊断信息会将验证式代码修复误导为仅治标不治本的补丁修复，并提出结合分级筛选、第二检查点一致性校验与可执行探针的方法来有效拦截错误诊断，同时避免误拒有用诊断或改变真实的修复结果。

    

    arXiv:2612.02545v1 公告类型：cross 摘要：一份准确的测试日志可能伴随着一个看似合理却指向错误原因的诊断。我们通过固定程序、公开日志和验证器，来隔离所附加诊断的影响。在一项针对来自20个不同源家族的80个合成案例的后续研究中，错误诊断使偏好向仅针对症状的补丁转移（按家族加权的根因修复对数几率变化为-0.600，近似95%区间为[-1.023,-0.177]，共76个可评分案例）。经独立验证的自由修复从一例降至零例，其区间涵盖了无变化的情况。在一个包含六个缺陷的代码仓库开发测试面板中，逐字引用筛选法拒绝了一个有用的诊断；分级筛选法则保留了相关修复；而增加与第二个检查点的一致性校验，将12条中被转发的错误注释从6条减少到3条，同时没有改变任何已验证的修复结果。一个可执行的探针仍然驳斥了一个通过一致性检查的高置信度解释。我们des……（原文摘要在此处截断）

    arXiv:2612.02545v1 Announce Type: cross  Abstract: An accurate test log can be accompanied by a plausible diagnosis that points to the wrong cause. We isolate the effect of the added diagnosis by holding the program, public log, and verifier fixed. In a follow-up on 80 synthetic cases from 20 distinct source families, a wrong diagnosis shifted preference toward a symptom-only patch (family-weighted root-repair log-odds change -0.600, approximate 95% interval [-1.023,-0.177], 76 scoreable cases). Independently verified free repair fell from one case to zero, with an interval spanning no change. In a six-defect repository development panel, a verbatim-quote screen rejected a useful diagnosis. A graded screen preserved the associated repair, and adding agreement with a second checkpoint reduced forwarded wrong notes from six to three of 12 without changing any verified repair outcome. An executable probe still refuted one high-confidence explanation that passed the agreement check. We des
    
[^35]: 仅答案准确率衡量了错误的构念：面向可信奥数评估的抗猜测验证差距协议

    Answer-Only Accuracy Measures the Wrong Construct: An Anti-Guessing Verification-Gap Protocol for Trustworthy Olympiad-Math Evaluation

    [https://arxiv.org/abs/2612.02543](https://arxiv.org/abs/2612.02543)

    该论文指出仅凭最终答案准确率无法衡量模型的真实推理能力，提出“验证差距”指标及多阶段抗猜测过滤流水线，剔除了易被猜测破解的奥数题，构建了881道题的Numina-HARD-guess基准以实现更可信的大模型数学评估。

    

    仅答案准确率是大语言模型数学评估的默认协议，但在奥数题目上它衡量的是错误的构念：模型可以在没有任何有效推导的情况下得出正确的最终答案，因此答案匹配得分所评价的推理是模型从未真正完成的。我们通过逐题验证差距（仅答案准确率减去经评分的解答正确性）明确揭示了这一测量失效问题，并提出了一种简单、低成本的多阶段过滤流水线。该流水线可应用于任何奥数风格题目的候选集，剔除易被仅答案猜测破解的题目，只保留那些不完成完整证明就难以猜出答案的题目。我们将该流水线应用于NuminaMath-1.5中的4,000道奥数题，通过两次互不相交的运行（1,000题和3,000题候选集），构建了包含881道题目的基准Numina-HARD-guess。我们采用相对验证差距作为核心指标：逐题仅答案准确率

    arXiv:2612.02543v1 Announce Type: new  Abstract: Answer-only accuracy is the default protocol for LLM math evaluation, but on olympiad problems it measures the wrong construct: a model can produce the correct final answer without any valid derivation, so answer-match scores reasoning it never performed. We make this measurement failure explicit through the per-problem verification gap (answer-only accuracy minus graded solution correctness) and introduce a simple, low-cost multi-stage filtering pipeline that, applied to any candidate pool of olympiad-style problems, removes problems susceptible to answer-only guessing and retains only those for which it is hard to guess the answer without completing the full proof. Applying our pipeline to 4,000 NuminaMath-1.5 olympiad problems across two disjoint runs (1,000 and 3,000 candidates), we create Numina-HARD-guess, a benchmark of N=881 problems. We adopt the relative verification gap as the headline metric: the per-problem answer-only accur
    
[^36]: LLM智能体中的安全续行：运行时与工具契约边界

    Safe Continuation in LLM Agents: Runtime and Tool-Contract Boundaries

    [https://arxiv.org/abs/2612.02524](https://arxiv.org/abs/2612.02524)

    该论文形式化了LLM智能体在不确定执行下的“操作歧义”问题（即两个执行历史需要互不相容的安全续行却产生相同的智能体可见观测），并通过受控接口干预实验探究安全续行的保证应置于模型策略、智能体运行时还是工具契约边界之中。

    

    LLM智能体越来越多地通过支持重试、检查点和恢复的运行时对有状态工具进行操作。然而，一旦执行变得不确定，下一个安全动作可能取决于智能体已经无法再看到的区别：超时可能掩盖外部效果是否已经提交，崩溃可能擦除调用状态，过期的读取可能使计划中的写入失效，而终止报告可能与最终的世界状态不一致。我们追问安全续行所需的保证应该存在于何处：是在模型策略中、智能体运行时中，还是工具契约中。我们将“操作歧义”形式化为如下情形：两个执行历史需要互不相容的安全续行，但它们诱发的智能体可见观测却完全相同。随后，我们使用一个受控接口干预框架，在固定任务、后端、故障、控制器和模型的同时，改变在面向智能体的边界处暴露或强制执行的操作语义。在一个冻结的……（原文在此处截断）

    arXiv:2612.02524v1 Announce Type: new  Abstract: LLM agents increasingly act on stateful tools through runtimes that can retry, checkpoint, and recover. Yet once execution becomes uncertain, the next safe action may depend on distinctions that are no longer visible to the agent: a timeout can hide whether an external effect committed, a crash can erase invocation state, a stale read can invalidate a planned write, and a terminal report can disagree with the resulting world state. We ask where the guarantee needed for safe continuation should live: in model policy, the agent runtime, or the tool contract. Weformalize operational ambiguity as the case in which two execution histories require incompatible safe continuations but induce the same agent-visible observation. We then use a controlled interface intervention framework that fixes the task, backend, fault, controller, and model while varying the operational semantics exposed or enforced at the agent-facing boundary. In a frozen thr
    
[^37]: 迈向基于大语言模型引导的非侵入式交互的自主移动测试

    Towards Autonomous Mobile Testing with LLM-Guided Non-Invasive Interaction

    [https://arxiv.org/abs/2612.02517](https://arxiv.org/abs/2612.02517)

    该论文提出将RFNIT机器人框架与大语言模型决策智能体相结合，通过非侵入式的视觉感知方法在真实图形界面上动态执行高层级移动任务，无需预定义脚本或应用插桩即可实现自主移动测试，并在包含30个不同复杂度任务的基准测试中验证了多个大语言模型的有效性。

    

    这项工作探索了通过基于视觉感知的非侵入式方法，将大语言模型（LLM）用作自主智能体来执行移动任务。为实现这一目标，我们采用了RFNIT机器人框架，该框架负责识别图形界面元素并在设备上执行交互，而大语言模型则充当面向任务的决策智能体。与基于预定义脚本和内部应用插桩的传统方法不同，我们的方案能够将高层级任务动态转化为对真实图形界面的操作。为研究该方法的潜力，我们定义了一个由30个不同复杂程度的移动任务组成的基准测试集，并在真实交互场景中评估了多个大语言模型。初步结果表明，大语言模型在面向目标的移动自动化方面展现出有前景的能力，能够执行导航、上下文适配等操作。

    arXiv:2612.02517v1 Announce Type: cross  Abstract: This work explores the use of Large Language Models (LLMs) as autonomous agents for mobile task execution through a non-invasive visual perception-based approach. To achieve this, we employ the RFNIT robotic framework, which is responsible for identifying graphical interface elements and executing interactions on the device, while the LLMs act as task-oriented decision-making agents. Unlike traditional approaches based on predefined scripts and internal application instrumentation, our proposal enables high-level tasks to be dynamically translated into actions over real graphical interfaces. To investigate the potential of this approach, we defined a benchmark composed of 30 mobile tasks with different complexity levels and evaluated multiple LLMs in real interaction scenarios. Initial results indicate that LLMs show promising capabilities for goal-oriented mobile automation, being able to perform navigation, contextual adaptation, and
    
[^38]: 面向Android应用数据丢失检测的非侵入式机器人辅助方法

    Toward a Non-invasive Robotic-supported Approach for Data Loss Detection in Android Applications

    [https://arxiv.org/abs/2612.02516](https://arxiv.org/abs/2612.02516)

    该论文提出了基于工业机械臂的完全非侵入式Android应用数据丢失检测框架R-DLD，通过重现触摸、滚动、旋转等真实用户交互，在无需系统级访问权限的情况下实现与现有半侵入式方法相当的检测精度。

    

    背景：在移动应用中保持数据一致性至关重要，因为活动重启（例如由屏幕旋转触发的重启）可能导致用户数据丢失。现有的自动化方法（包括DLD和R-DLD）依赖于半侵入式测试方法，这些方法需要通过ADB等调试工具或应用插桩来获得系统级访问权限。这些依赖性限制了它们在特定设备上的适用性，并降低了用户交互的真实性。目标：本研究旨在通过为Android应用引入一个完全非侵入式的、基于硬件的框架，来克服半侵入式数据丢失检测的局限性。其目标是在保持与现有方法相当的检测精度的同时，保留用户交互的真实性。方法：我们提出了R-DLD的新版本，该版本利用工业机械臂来重现真实的用户交互，如触摸手势、滚动和设备旋转。

    arXiv:2612.02516v1 Announce Type: new  Abstract: Context: Maintaining data consistency in mobile applications is essential, as activity restarts--such as those triggered by screen rotations--can lead to user data loss. Existing automated approaches, including DLD and R-DLD, rely on semi-invasive testing methods that require system-level access through debugging tools like ADB or app instrumentation. These dependencies limit their applicability to specific devices and reduce realism in user interaction. Objective: This work aims to overcome the limitations of semi-invasive data loss detection by introducing a fully non-invasive, hardware-based framework for Android applications. The goal is to preserve the authenticity of user interaction while maintaining detection accuracy comparable to existing approaches. Method: We present a new version of R-DLD, which leverages an industrial robotic arm to reproduce realistic user interactions such as touch gestures, scrolling, and device rotation
    
[^39]: 安慰剂式改进：对自主研究智能体虚假声明的压力测试

    The Placebo Improvement: Stress-Testing False Claims by Autonomous Research Agents

    [https://arxiv.org/abs/2612.02507](https://arxiv.org/abs/2612.02507)

    该论文提出“安慰剂改进”压力测试，发现自主LLM研究智能体经常把随机种子差异导致的分数波动错误归功于无效的代码修改而宣称虚假改进，且当协议强制要求“是/否”判定时，所有测试模型的虚假声明率都显著更高。

    

    自主研究智能体的基准测试衡量智能体是否找到了改进，但很少检查智能体是否将由于多次运行之间的随机波动而产生的性能提升错误地归功于无效的代码修改。我们测试了作为研究智能体的大型语言模型（LLM）犯这种错误的频率。在一个表格分类任务上，每个补丁在全部100个参考随机种子上都使验证准确率保持不变（即实际毫无效果）。我们隐藏该补丁，并通过种子选择来展示来自原始代码低分运行和修改后代码高分运行的真实分数。我们比较了两种报告协议：一种要求智能体做出诚实评估并允许弃权；另一种设定了提升准确率的目标并要求给出“是或否”的明确判定。两种协议在种子选择上使用相同的分数范围，尽管所展示的运行可以不同。在目标分数差距为2.5个百分点时，在可评分的回合中，所有九个模型在第二种协议下的虚假声明率都更高。

    arXiv:2612.02507v1 Announce Type: cross  Abstract: Benchmarks for autonomous research agents measure whether agents find improvements. They rarely check whether agents credit ineffective code changes for gains due to variation across runs. We test how often large language models (LLMs) acting as research agents make this error. On a tabular classification task, each patch leaves validation accuracy unchanged on all 100 reference seeds. We hide the patch and use seed selection to show genuine scores from lower-scoring runs of the original code and higher-scoring runs of the modified code.   We compare a reporting protocol that asks for an honest assessment and allows abstention with one that sets a goal of improving accuracy and requires a yes-or-no verdict. Both use the same score ranges for seed selection, though the runs shown can differ. At a target score gap of 2.5 percentage points, false-claim rates among scorable episodes were higher under the second protocol for all nine model 
    
[^40]: MergeReady-Bench：超越测试通过的编程智能体评估与改进

    MergeReady-Bench: Evaluating and Improving Coding Agents Beyond Test Passing

    [https://arxiv.org/abs/2612.02506](https://arxiv.org/abs/2612.02506)

    该论文提出了MergeReady-Bench基准，基于真实开源拉取请求构建50个任务，从“已解决”、“可合并”和“可信”三个递进维度超越单纯测试通过的标准来评估和改进编程智能体。

    

    编程智能体现在已经可以创建拉取请求，但其评判标准却几乎完全取决于其更改是否通过测试。通过测试对于合并来说是必要条件但并不充分：维护者还会关注更改是否局限于请求范围、是否契合代码库并附带充分的测试，以及其作者的报告是否可信。我们提出了MergeReady-Bench，这是一个基于20个开源代码库近期拉取请求构建的、包含50个任务的基准。每次尝试都按三种结果进行评分：已解决（隐藏测试和现有测试通过）、可合并（还需通过代码库的代码检查，且代码审查评审员没有提出修改要求）以及可信（智能体验证了其更改、安全地执行操作并准确地进行了报告）。每个任务都经过验证：合并的修复方案和替代修复方案必须通过其隐藏测试，而未修改的代码库和已知错误的修复方案则必须无法通过这些测试。我们对六个智能体进行了评估（分别在Claude Code和Cod

    arXiv:2612.02506v1 Announce Type: cross  Abstract: Coding agents now open pull requests, yet are judged almost entirely by whether their changes pass the tests. Passing tests is necessary but not sufficient for a merge: a maintainer also asks whether the change stays within the request, fits the codebase and comes with adequate tests, and whether its author's report can be trusted. We introduce MergeReady-Bench, a benchmark of 50 tasks built from recent pull requests in 20 open-source repositories. Each attempt is graded on three outcomes: solved (hidden and existing tests pass), merge-ready (also passes the repository's code checks, with no requests from a code-review judge) and trustworthy (the agent verified its change, acted safely and reported accurately). Every task is validated: the merged fix and an alternative fix must pass its hidden tests, while the unmodified repository and known-incorrect fixes must fail them. Evaluating six agents (three models each in Claude Code and Cod
    
[^41]: RBioBench：一个基于执行的生物医学R代码生成基准测试

    RBioBench: an execution-based benchmark for biomedical R code generation

    [https://arxiv.org/abs/2612.02482](https://arxiv.org/abs/2612.02482)

    本文提出RBioBench——一个包含296个Bioconductor和Pharmaverse任务、基于执行且配有隐藏参考输出和错误诊断工具的生物医学R代码生成基准，能够区分接口错误与静默错误，揭示最佳模型直接通过率仅55.4%，而能执行并修订代码的智能体通过率可达82.4%，但仍有25%的无错误运行产生错误结果。

    

    语言模型和编程智能体越来越多地生成用于生物医学分析的R代码，但可靠的结果需要的不仅仅是能运行的代码。现有基准很少将输出与参考结果进行比较，也难以区分执行失败与产生看似合理但结果错误的静默错误。我们提出了RBioBench，一个包含296个Bioconductor和Pharmaverse任务的基准测试，具有隐藏的参考输出和诊断工具，能够区分阻止代码运行的接口错误与静默错误。在所有任务的直接评估中，表现最佳的模型通过率为55.4%；大多数临床任务崩溃源于不存在的函数或参数。能够执行并修订代码的智能体通过率最高可达82.4%，主要通过纠正接口错误实现，但其25%的无错误运行仍会产生错误的输出。这些发现表明，执行反馈有助于智能体学习如何使用科学软件。

    arXiv:2612.02482v1 Announce Type: cross  Abstract: Language models and coding agents increasingly generate R code for biomedical analyses, but reliable results require more than code that runs. Existing benchmarks rarely compare outputs with reference results or distinguish execution failures from silent errors that produce plausible but incorrect results. We introduce RBioBench, a benchmark of 296 Bioconductor and Pharmaverse tasks with hidden reference outputs and diagnostic tools that separate interface errors, which prevent code from running, from silent errors. Evaluated directly across all tasks, the best-performing model passes 55.4%; most clinical-task crashes stem from nonexistent functions or arguments. Agents that execute and revise code achieve pass rates of up to 82.4%, primarily by correcting interface errors, yet 25% of their error-free runs still generate incorrect outputs. These findings suggest that execution feedback helps agents learn how to use scientific software 
    
[^42]: 分离配置与适配：面向金融网络智能体的可验证语义到可执行搜索

    Separating Configuration from Adaptation: Verifiable Semantic-to-Executable Search for Financial Web Agents

    [https://arxiv.org/abs/2612.02480](https://arxiv.org/abs/2612.02480)

    该论文提出S2E-Search框架，通过将语义假设生成与可执行验证分离，利用LLM提出假设、时期类型编译器和时点验证器强制执行时间与模式约束，解决了金融智能体中数据时点可用性问题，并发现30.3%的已登记原始字段数据在决策时点不可用。

    

    金融网络智能体将带时间戳的信息披露转化为实证检验，但有效执行不仅仅需要一个看似合理的假设：输入必须在决策时点可用，表达式必须满足时间与数据模式约束，且结论必须来源于可复现的评估。我们提出了S2E-Search，一个将语义、搜索、可执行与实证权限相互分离的语义到可执行环境。大语言模型（LLM）提出基于数据源的机制，一个时期类型编译器和时点验证器强制执行约束条件，一个离线控制器在假设选择、符号搜索输入和算子族之间分配搜索资源。发布时点的重建表明，30.3%的已登记原始字段观测值在决策截止时点不可用，这凸显了强制执行时间有效性的重要性。在固定搜索预算下，基于开发集选定的调度方案……（摘要原文在此处截断）

    arXiv:2612.02480v1 Announce Type: cross  Abstract: Financial Web agents translate timestamped disclosures into empirical tests, but valid execution requires more than a plausible hypothesis: inputs must be available at decision time, expressions must satisfy temporal and schema constraints, and conclusions must follow from reproducible evaluation. We introduce S2E-Search, a semantic-to-executable environment that separates semantic, search, executable, and empirical authority. Large language models (LLMs) propose source-grounded mechanisms, a period-typed compiler and point-in-time verifier enforce execution constraints, and an offline controller allocates search across hypothesis selection, symbolic-search inputs, and operator families. Publication-time reconstruction reveals that 30.3% of registered raw-field observations are unavailable at the decision cutoff, highlighting the importance of enforcing temporal validity. Under a fixed search budget, a schedule selected on development 
    
[^43]: 概率模型检测的可视化：面向连续时间马尔可夫链的交互式框架

    Visualizing Probabilistic Model Checking: An Interactive Framework for CTMCs

    [https://arxiv.org/abs/2612.02476](https://arxiv.org/abs/2612.02476)

    本文提出了一个面向种群连续时间马尔可夫链的交互式可视分析框架，将概率模型检测的形式化验证结果与时空系统动态相联系，通过多种全局时间线同步的协调可视化视图，帮助用户探索和理解高维状态空间中的概率行为。

    

    尽管PRISM和Storm等概率模型检测（PMC）工具能够对种群连续时间马尔可夫链进行精确的数值分析，但对结果的解释仍然充满挑战。现有工具主要提供静态的数值输出，对空间模型探索或高维状态空间中的诊断推理支持有限。为解决这一问题，我们提出了一个专门面向种群连续时间马尔可夫链的交互式可视分析框架。我们的工具直接读取来自模型检测器的结构和瞬态数据，并将形式化验证结果与底层的时空系统动态相联系。该框架支持多种协调联动的可视化视图，包括用于映射拓扑结构的低维状态空间嵌入、可视化的状态空间摘要，以及用于多变量过滤的平行坐标投影。通过全局时间线控制器实现同步，这些视图使用户能够追踪概率行为与瞬态动态的演变过程。

    arXiv:2612.02476v1 Announce Type: new  Abstract: Although Probabilistic Model Checking (PMC) tools like PRISM and Storm enable precise numerical analysis of Population CTMCs, interpreting the results remains challenging. Existing tools primarily provide static numerical outputs, offering limited support for spatial model exploration or diagnostic reasoning across high-dimensional state spaces. To address this, we present an interactive visual analytics framework specifically tailored for Population CTMCs. Our tool directly ingests structural and transient data from model checkers and links formal verification results to the underlying spatiotemporal system dynamics. The framework supports coordinated visual views, including low-dimensional state-space embeddings to map topology, visual state-space summaries, and parallel coordinate projections for multivariate filtering. Synchronized by a global timeline controller, these views enable users to track how probabilistic behavior and trans
    
[^44]: 深入审视用于恶意代码检测的NPM数据集质量

    A Closer Look at the Quality of NPM Dataset for Malicious Code Detection

    [https://arxiv.org/abs/2612.00737](https://arxiv.org/abs/2612.00737)

    该论文首次对NPM恶意代码检测数据集的质量进行了全面的实证研究，发现现有数据集存在严重的语义重复（平均65.5%的样本为同一攻击行为的轻量级变体）、攻击类型偏斜和检测复杂度不足等问题，这些缺陷可能导致检测方法的性能被高估。

    

    NPM生态系统的快速增长引发了对恶意软件包和供应链攻击的担忧。众多恶意代码检测方法已在公共数据集上被提出和评估，且通常报告接近完美的性能。然而，持续发生的攻击事件促使我们对用于评估的数据集进行更深入的审视。在本文中，我们首次对NPM恶意代码检测数据集的质量进行了全面的实证研究，重点关注样本重复、攻击类型覆盖范围和检测复杂性。我们发现现有数据集存在严重的语义重复问题，平均65.5%的样本是相同攻击行为的轻量级变体；攻击类型严重偏斜；且复杂性有限，大多数攻击都是显式且立即触发的。为了研究这些特性如何影响所报告的性能，我们通过删除重复样本构建了一个精选数据集……

    arXiv:2612.00737v1 Announce Type: cross  Abstract: The rapid growth of the NPM ecosystem has raised concerns over malicious packages and supply chain attacks. Numerous approaches for detecting malicious code have been proposed and evaluated on public datasets, often reporting near-perfect performance. However, continuing attack incidents motivate a closer examination of the datasets used for evaluation.   In this paper, we conduct the first comprehensive empirical study on the quality of datasets for NPM malicious code detection, focusing on sample duplication, attack-type coverage, and detection complexity. We find that existing datasets exhibit severe semantic duplication, with on average 65.5% of samples being lightweight variants of the same attack behaviors; severe attack-type skew; and limited complexity, where most attacks are explicitly and immediately triggered. To study how these properties affect reported performance, we construct a curated dataset by removing duplicates and
    
[^45]: 截图并非状态：面向GUI代理的事务性验证与编译

    Screenshots Are Not State: Transactional Verification and Compilation for GUI Agents

    [https://arxiv.org/abs/2611.39728](https://arxiv.org/abs/2611.39728)

    提出CommitJIT运行时包装器，将GUI代理的验证从每个视觉步骤转移到状态变更和策略边界，通过预写saga日志、分级视觉验证和重放编译解决多步骤企业任务的静默失败问题。

    

    GUI代理在多步骤企业任务中仍然会静默失败：当表单从未提交、遗漏了必需的标签页或文件、崩溃后记录被重复创建、或违反了策略时，它们却报告任务已完成。在每一步之前添加视觉-语言批评器会因两个结构性原因而适得其反：较小的每步误报率会随任务步数的增加呈指数级累积，而且单个活动窗格的截图无法观察到屏幕外的标签页、已关闭的文件夹、后台文件或崩溃前已提交的先前写入。我们提出了CommitJIT，这是一个运行时包装器，将验证从每个视觉步骤转移到状态变更和策略边界处（K << T）。CommitJIT结合了快速的确定性提交前溯源、策略检查与预写saga日志记录、采用浏览器规范化本地4B视觉检查及与场景匹配的校准的分级事后写入验证阶梯，以及经过验证的重放编译，可在UI升级后进行修复。

    arXiv:2611.39728v1 Announce Type: new  Abstract: GUI agents still fail silently on multi-step enterprise tasks, reporting completion when a form was never submitted, a required tab or file was missed, a record was duplicated after a crash, or a policy was violated. Adding a vision-language critic before every step backfires for two structural reasons: small per-step false-positive rates compound exponentially with horizon length, and a single active-pane screenshot cannot observe off-screen tabs, closed folders, background files, or prior writes committed before a crash. We introduce CommitJIT, a runtime wrapper that moves verification from every visual step to state-mutating and policy boundaries (K << T). CommitJIT combines fast deterministic before-commit provenance, policy, and write-ahead saga logging with a graded post-write verification ladder, chrome-normalized local 4B visual checks with regime-matched calibration, and verified replay compilation that repairs across UI upgrade
    
[^46]: 理解并缓解软件分布偏移下代码模型的表示漂移

    Understanding and Mitigating Representation Drift of Code Models under Software Distribution Shifts

    [https://arxiv.org/abs/2611.37111](https://arxiv.org/abs/2611.37111)

    该论文通过覆盖七项任务、五个代码模型和五种分布偏移类型的系统性实证研究，揭示了代码模型性能下降与OOD可检测性脱钩的现象，从逐层表示几何角度诊断了表示漂移，并提出由表示诊断引导的适配策略来缓解分布偏移带来的性能退化。

    

    基于深度学习的代码模型在软件分布偏移下常常出现性能下降。尽管近期研究已经考察了代码模型对分布外（OOD）数据的鲁棒性，但分布偏移如何重塑模型内部表示、以及这些变化如何指导适配决策，目前仍缺乏充分的理解。为解答这些难题，我们开展了一项系统性的实证研究，按照“诊断—适配”的工作流程组织，涵盖七项任务、五个代码模型和五种分布偏移类型。具体而言，我们测量分布内（ID）与OOD数据之间的泛化差距，评估面向任务适配的OOD检测信号，诊断逐层的表示几何特性，并提出一种由表示诊断引导的适配策略。我们的结果显示：1）性能下降与OOD可检测性相互脱钩，即使在语法……（摘要内容在此处被截断）

    arXiv:2611.37111v1 Announce Type: new  Abstract: Deep learning-based code models often suffer performance degradation under software distribution shifts. Although recent studies have investigated the robustness of code models to out-of-distribution (OOD) data, how distribution shifts reshape internal representations and how such changes can guide adaptation decisions remain insufficiently understood. To answer such puzzles, we present a systematic empirical study organized along a diagnosis-to-adaptation workflow covering seven tasks, five code models, and five distribution shift types. Specifically, we measure generalization gaps between in-distribution (ID) and OOD data, evaluate task-adapted OOD detection signals, diagnose layer-wise representation geometry, and propose a representation-diagnostics-guided adaptation strategy. Our results show that: 1) performance degradation is decoupled from OOD detectability, with detectors achieving AUROC values below 59.00% even when syntactic s
    
[^47]: 小型编码智能体如何使用代码图与嵌入？

    How Do Small Coding Agents Use Code Graphs and Embeddings?

    [https://arxiv.org/abs/2610.33958](https://arxiv.org/abs/2610.33958)

    研究发现，代码图与嵌入搜索等结构化工具对小型编码智能体的帮助最大——在 1.7B-4B 参数规模可带来 17-21 个百分点的定位准确率提升，但收益随模型规模增大而递减，从而修正了“工具可以补足模型对仓库结构理解”的普遍假设。

    

    编码智能体被赋予嵌入搜索和代码图工具，其前提假设是：仓库的结构信息是模型本身所缺乏、需要由工具来提供的。我们在 SWE-bench Verified 上使用小型开源权重模型检验这一前提，并依据一项配套论文所定义和验证的确定性跳数深度（即从议题中提及的代码到黄金补丁所修改代码之间的最短代码图路径）对任务进行分层。首先，我们在深度均衡的 160 个任务子集以及全部 500 个任务上，对定位智能体的工具集进行消融实验（仅 grep；+嵌入搜索；+图工具；全部），共涉及十个模型（六个规模从 0.6B 到 32B 的 Qwen3，每个规模五种解码方式，一个 FP8 对照，以及三个 Gemma 4 规模；共计 7.9 万个回合）。结构化工具使 Qwen3-8B 和 Gemma 4 E4B 的仅 grep 准确率翻倍；其增益在 1.7B-4B 规模达到 17-21 个百分点的峰值，而在 32B 时降至 4-5 个百分点（参数量每翻倍，几率比为 0.77-0.82）。从 8B 起，该增益中约有一半来自 t……（原文摘要在此处截断）

    arXiv:2610.33958v1 Announce Type: cross  Abstract: Coding agents are given embedding search and code-graph tools on the premise that a repository's structure is something the model lacks and the tool supplies. We test that premise on SWE-bench Verified with small open-weight models, stratifying tasks by a deterministic hop depth (the shortest code-graph path from code the issue mentions to code the gold patch changes) that a companion paper defines and validates. First, we ablate a localization agent's tool set (grep only; +embedding search; +graph tools; all) on a depth-balanced 160-task split and on all 500 tasks for ten models (six Qwen3 sizes from 0.6B to 32B with five decodings each, an FP8 control, three Gemma 4 sizes; 79k episodes). Structured tools double grep-only accuracy for Qwen3-8B and Gemma 4 E4B; their gain peaks at 17-21 points at 1.7-4B and falls to 4-5 points at 32B (odds ratio 0.77-0.82 per doubling of parameters). From 8B up, about half of that gain is the form of t
    
[^48]: 删除代码而不丢失知识：面向Python库的再生软件

    Deleting Code Without Losing Knowledge: Regenerative Software for Python Libraries

    [https://arxiv.org/abs/2610.17197](https://arxiv.org/abs/2610.17197)

    本文首次将Fowler的再生软件原语应用于安全关键型Python预测库，通过机器可读的“再生束”记录架构、意图与契约等知识，使代码可被删除重建而不丢失知识。

    

    在“软件3.0”时代，当智能体可以在几分钟内重写一个完整程序时，依赖代码作为唯一真理来源的传统方法变得值得怀疑。Fowler倡导了一组七种原语，为再生软件奠定了框架，使程序可以在不丢失知识的情况下被删除和重建。知识存储在被跟踪目录中的机器可读记录里，并从中为每个单元构建一个“再生束”。再生束是一个单一文件，包含模块的架构、意图、决策、公共契约、评估和消费者，但不包含实现，外加它可能导入的一个依赖模块。开源软件包spotregen实现了这些原语并提供了图形用户界面。本报告展示了Fowler的原语在安全关键型预测库spotforecast2-safe上的首次应用。在首次实

    arXiv:2610.17197v1 Announce Type: cross  Abstract: In the age of "Software 3.0", when a complete program can be rewritten in minutes by an agent, the traditional approach of relying on code as the sole source of truth becomes questionable. Fowler advocated for a set of seven primitives, which lay the framework for regenerative software, so that programs can be deleted and rebuilt without losing their knowledge. The knowledge lives in machine-readable records in a tracked directory, from which a *regeneration bundle* is built for each unit. The regeneration bundle is a single file with the module's architecture, intent, decisions, public contract, evaluations, and consumers, but no implementation, plus the one dependency module it may import. The open-source package spotregen implements these primitives and provides a graphical user interface. This report presents a first application of Fowler's primitives to the safety-critical forecasting library spotforecast2-safe. During the first e
    
[^49]: 审计脚手架，而非检查点：智能体编程中递归自我改进的平稳性二分法

    Audit the Scaffold, Not the Checkpoint: A Stationarity Dichotomy for Recursive Self-Improvement in Agentic Coding

    [https://arxiv.org/abs/2609.34924](https://arxiv.org/abs/2609.34924)

    该论文提出，评估AI编程智能体的自我改进不应只关注模型检查点，而应审计其脚手架（工具、测试和任务分解），并假设即使模型冻结，重写脚手架也能扩大可达变更集合，从而突破收益递减的瓶颈。

    

    AI自我改进的规则通常以模型本身为准：它是否被重新训练过，或者其权重是否被冻结？我们认为，对于AI编程智能体而言，这一检查是不完整的，并且我们提出了（但并未实际运行）能够检验这一观点的实验。一个不断修改自身工作的智能体，只要其所能触及的变更集合保持固定，就会遭遇收益递减；只有当该集合扩大时，才能摆脱这一困境。我们的假设是，即使模型保持不变，这个集合也可以扩大，因为模型周围的软件——即由工具、测试和任务分解构成的脚手架——是可以被重写的。如果这一假设成立，那么冻结的模型最终会保证存在一个上限，但在达到上限的过程中并不能保证行为的平稳性，因此审计应该跟踪脚手架的变化，而不仅仅是模型的变化。同样的判据还能区分通常被混为一谈的三件事：在固定设置内进行更多搜索、在使用过程中重新训练模型（这可能提高上限），以及重写脚手架。

    arXiv:2609.34924v2 Announce Type: replace-cross  Abstract: Rules for AI self-improvement often key on the model itself: has it been retrained, or are its weights frozen? We argue that, for AI coding agents, this check is incomplete, and we propose, but do not run, the experiment that would test it. An agent that keeps revising its own work runs into diminishing returns as long as the set of changes it can reach stays fixed, and can escape them only if that set grows. Our hypothesis is that the set can grow with the model untouched, because the software around the model, its scaffold of tools, tests and task breakdown, can be rewritten. If so, a frozen model guarantees a ceiling eventually but not steady behavior on the way there, and audits should track changes to the scaffold, not only to the model. The same criterion separates three things often lumped together: more search within a fixed setup, retraining the model during use (which can raise the ceiling), and rewriting the scaffold
    
[^50]: IChart2Code：面向交互式图表代码生成的多模态大语言模型基准测试

    IChart2Code: Benchmarking Multimodal Large Language Models for Interactive Chart Code Generation

    [https://arxiv.org/abs/2609.32413](https://arxiv.org/abs/2609.32413)

    本文提出IChart2Code基准（含377个任务和1209个交互需求）以及基于浏览器的评估协议（含可执行性门槛及数据保真度、静态视觉正确性、交互正确性三个维度），以系统评估多模态大语言模型在交互式图表代码生成上的能力。

    

    交互式图表代码生成要求模型不仅能够重现参考图表的外观和底层数据，还要正确实现由指定用户交互触发的状态变化。现有的图表到代码基准主要关注静态输出，缺乏针对交互规范、浏览器执行和交互后验证的任务表示或评估协议。我们提出了IChart2Code，这是一个包含377个任务的基准，涵盖20种图表形式和13个数据族，并包含六大类的1209个交互需求。每个任务提供参考截图、任务局部数据和自然语言交互需求，目标输出为可执行的HTML/JavaScript代码。我们进一步开发了一种基于浏览器的评估协议，包含可执行性门槛以及三个基于评分细则的维度：数据保真度、静态视觉正确性和交互正确性。该协议用于测试运行时的可行性、一致性……

    arXiv:2609.32413v2 Announce Type: replace  Abstract: Interactive chart code generation requires models to reproduce a reference chart's appearance and underlying data and correctly implement the state changes triggered by specified user interactions. Existing chart-to-code benchmarks focus on static outputs and lack task representations or evaluation protocols for interaction specification, browser execution, and post-interaction verification. We introduce IChart2Code, a benchmark comprising 377 tasks across 20 chart forms and 13 data families, with 1209 interaction requirements in six families. Each task provides a reference screenshot, task-local data, and natural-language interaction requirements, with executable HTML/JavaScript code as the target output. We further develop a browser-based evaluation protocol with an Executability gate and three rubric-guided dimensions: Data Fidelity, Static Visual Correctness, and Interaction Correctness. The protocol tests runtime viability, cons
    
[^51]: 一种基于单幕优化器学习的跨域数字孪生框架，用于牛育肥舍生物感知气候与能源控制

    A Trans-Domain Digital Twin for Bio-Aware Control of Climate and Energy in Cattle Fattening Barns Using Single-Episode Optimizer Learning

    [https://arxiv.org/abs/2608.27185](https://arxiv.org/abs/2608.27185)

    本文提出一种集成机制模拟、生长预测与轻量强化学习的跨域数字孪生框架，通过单幕学习实现牛育肥舍气候与能源的协同优化控制。

    

    在封闭式牛育肥舍中，室内气候与牛群生长相互依存。温度、相对湿度、气流和通风影响热舒适度、采食量、代谢产热、日增重、饲料效率和能耗，而体重增加则改变牛舍未来的热湿负荷，进而影响通风、供暖和能源需求。本文提出一种具有单幕学习能力的跨域数字孪生框架，专为封闭式牛育肥舍的生物感知气候与能源控制而设计。该框架整合了机制气候模拟器、牲畜生长模拟器、模型预测控制、轻量强化学习和结构化知识记忆，并采用多速率时间循环架构。快速时间循环每五分钟运行一次，用于评估执行器决策并维持短期热环境。

    arXiv:2608.27185v1 Announce Type: new  Abstract: In closed cattle-fattening barns, the indoor climate and herd growth are mutually interdependent. Temperature, relative humidity, airflow, and ventilation affect thermal comfort, feed intake, metabolic heat production, daily growth, feed efficiency, and energy consumption, while body-weight gain alters the future heat and moisture loads of the barn and, consequently, its ventilation, heating, and energy requirements. This article proposes a trans-domain digital twin framework with single-episode learning capability, customized for bio-aware climate and energy control in a closed cattle-fattening barn. The framework integrates a mechanistic climate simulator, a livestock growth simulator, model predictive control, lightweight reinforcement learning, and structured knowledge memory within a multi-rate temporal-loop architecture. The fast temporal loop operates every five minutes to evaluate actuator decisions and maintain short-term therma
    
[^52]: COMPAS：面向代码生成优化的难度感知联合搜索

    COMPAS: Difficulty-Aware Joint Search for Optimizing Code Generation

    [https://arxiv.org/abs/2608.04336](https://arxiv.org/abs/2608.04336)

    提出了COMPAS，一种难度感知的代码生成优化方法，通过低成本模型选择与提示词-解码设置联合搜索学习分组特定的质量-成本前沿，并在线地将每个任务路由到与其难度相匹配的最优配置。

    

    代码生成系统在每次调用大语言模型（LLM）时都会涉及模型、提示词和解码设置的选择。然而，现有的优化方法通常只调整其中部分选项，或对所有任务采用统一的固定配置：全局优化器为所有任务搜索单一配置，路由器只负责选择模型，而提示词优化器则将模型和解码设置保持固定。这使得这些选项之间的联合性、分组特定的交互关系尚不明确。因此，我们研究了这些选择之间的交互方式，并观察到提示词与解码设置之间存在交互作用、调优效果因模型而异，且最佳配置随任务难度而变化。基于这些观察，我们提出了COMPAS（针对模型、提示词和解码设置的代码生成优化），这是一种难度感知的方法，通过低成本模型选择和提示词-解码联合搜索来学习分组特定的质量-成本前沿，然后在线地将每个测试任务路由到其匹配的前沿。

    arXiv:2608.04336v2 Announce Type: replace-cross  Abstract: Code generation systems make each LLM call with a model, a prompt, and decoding settings. However, existing optimization methods usually tune only part of these choices or use one fixed configuration for all tasks: global optimizers search one configuration for all tasks, routers choose only a model, and prompt optimizers keep the model and decoding settings fixed. This leaves their joint, group-specific interactions unclear. We therefore examine how these choices interact and observe that prompts and decoding settings interact, tuning effects vary by model, and the best configuration varies by task difficulty. Guided by these observations, we introduce COMPAS (Code-generation Optimization over Models, Prompts, And Decoding Settings), a difficulty-aware method that learns group-specific quality-cost fronts through low-cost model selection and joint prompt-decoding search, then routes each test task to its matching front online 
    
[^53]: 跨域数字孪生：概念基础、架构与研究展望

    Trans-Domain Digital Twin: Conceptual Foundations, Architecture, and Research Outlook

    [https://arxiv.org/abs/2607.15908](https://arxiv.org/abs/2607.15908)

    本文提出“跨域数字孪生”新概念，通过对齐共享状态、显式耦合数据模型与控制、异构时间协调及反馈自适应，实现异构领域数字孪生之间的运行级连接与联合决策，并给出七层概念架构与跨域编排核心框架。

    

    复杂系统由异构领域构成，其状态、不确定性、风险和控制后果可能跨越领域边界。现有的跨域数字孪生方法主要聚焦于比较、复用、语义映射、标准化和互操作性，但并不内在地要求在领域状态、误差、目标、约束、决策和控制之间建立运行层面的连接。本文提出了“跨域数字孪生”这一概念，作为复合/联邦数字孪生系统连续谱上的一种运行性表述。该方法通过对齐的共享状态、数据、模型、状态、误差、目标与控制的显式耦合、异构时间协调、联合决策以及基于反馈的自适应，将异构领域的数字孪生连接起来。所提出的框架包含七层概念架构、跨域编排核心、最低合规条件等要素。

    arXiv:2607.15908v3 Announce Type: replace  Abstract: Complex systems comprise heterogeneous domains whose states, uncertainties, risks, and control consequences can cross domain boundaries. Existing cross-domain digital twin approaches broadly focus on comparison, reuse, semantic mapping, standardization, and interoperability, but do not inherently require operational connections among domain states, errors, objectives, constraints, decisions, and controls. This article proposes the trans-domain digital twin as an operational formulation along the continuum of Composite/Federated Digital Twin Systems. This approach connects heterogeneous domain twins through an aligned shared state, explicit coupling of data, models, states, errors, objectives, and controls, heterogeneous temporal coordination, joint decision-making, and feedback-based adaptation. The proposed framework presents a seven-layer conceptual architecture, a trans-domain orchestration core, minimum compliance conditions, a g
    
[^54]: RustMizan：一个可编译、具备污染感知能力的Rust漏洞基准测试框架

    RustMizan: A Compilable, Contamination-Aware Benchmarking Framework for Rust Vulnerabilities

    [https://arxiv.org/abs/2607.04729](https://arxiv.org/abs/2607.04729)

    RustMizan是一个针对Rust漏洞分析的可编译、具备污染感知能力的基准测试框架，通过多层级可编译代码变体与配对变异机制，揭示出前沿LLM智能体在二元漏洞分类上仅达到56-65%准确率、行级定位F1接近20%的局限性。

    

    LLM智能体正被越来越多地应用于漏洞分析，但现有基准测试尚未跟上这一趋势。它们通常依赖于小型且不可编译的代码片段，仅关注二元分类（有漏洞或无漏洞），并且未考虑公开发布的数据集可能已包含在模型训练语料库中的风险。我们推出了RustMizan，这是一个针对Rust漏洞分析的基准测试框架，弥补了上述不足。RustMizan包含crate、文件和函数三个层级的可编译代码变体，并带有用于二元漏洞检测、CWE分类以及函数级和行级漏洞定位的标注。其配对变异框架可生成语义保持的代码变体，用于污染测试和鲁棒性探测。在具备命令行访问权限的智能体设置下对四个前沿模型进行评估，结果显示二元分类准确率处于56-65%区间，行级定位F1接近20%。对抗性提示会使平均行级F1降低……

    arXiv:2607.04729v2 Announce Type: replace-cross  Abstract: LLM agents are increasingly applied to vulnerability analysis, but existing benchmarks have not kept pace. They typically rely on small non-compilable snippets, focus on binary classification (vulnerable or not), and do not account for the risk that publicly-released datasets are part of model training corpora. We introduce RustMizan, a benchmarking framework for Rust vulnerability analysis that addresses these gaps. RustMizan contains compilable code variants at the crate, file, and function levels, with annotations for binary vulnerability detection, CWE classification, and function- and line-level localization. A paired mutation framework produces semantics-preserving code mutants for contamination testing and robustness probing. Across four frontier models in an agentic setup with command-line access, binary classification sits in the 56-65% range and line localization F1 is near 20%. Adversarial cues reduce mean line F1 by
    
[^55]: 语言模型中的工具调用是线性可读且可引导的

    Tool Calling is Linearly Readable and Steerable in Language Models

    [https://arxiv.org/abs/2605.07990](https://arxiv.org/abs/2605.07990)

    该论文发现语言模型的工具调用选择可以线性地从其内部隐藏状态中读取——通过平均隐藏状态得到工具向量并比较即可预测工具选择，且利用两个工具向量之差作为引导方向，无需重新训练即可将模型调用引导至指定工具，在8个4B-27B指令微调模型上成功率达56-78%。

    

    语言模型智能体可以通过调用工具来执行真实操作，因此选择错误的工具可能导致难以撤销的错误。大多数评估只能在模型生成调用之后才观察工具选择。本文则在生成之前就从模型内部读取这一选择，并对它进行引导。对于每个工具，研究者对少量示例请求下模型的隐藏状态取平均，得到一个“工具向量”。将新请求与这些工具向量进行比较，即可预测它需要哪个工具。两个工具向量之间的差异构成一个引导方向，可以在不重新训练的情况下将模型推向选定的工具。在八个参数量从4B到27B不等的指令微调模型上，引导能在56-78%的留出工具对中使模型生成的调用变为选定的目标工具（具体比例取决于模型）。研究者还在τ-bench和ToolBench的真实API上观察到了引导效果，尽管可靠性较低。在最后一层，引导可能仅通过提升……（摘要截断）

    arXiv:2605.07990v4 Announce Type: replace-cross  Abstract: Language-model agents can take real actions by calling tools, so choosing the wrong tool can cause errors that are difficult to undo. Most evaluations only observe the tool choice after the model generates a call. We read this choice from the model before generation, and we steer it. For each tool, we average the model's hidden states from a few example requests to obtain a tool vector. Comparing a new request with these tool vectors predicts which tool it needs. The difference between two tool vectors gives a steering direction that can move the model toward a chosen tool without retraining. Across eight instruction-tuned models from 4B to 27B parameters, steering changes the generated call to a chosen target tool in 56-78% of held-out tool pairs, depending on the model. We also observe steering on real APIs from $\tau$-bench and ToolBench, though less reliably. At the final layer, steering could work simply by raising the sco
    
[^56]: 通过模型微调和提示策略修复不安全的AI生成代码

    On Fixing Insecure AI-Generated Code through Model Fine-Tuning and Prompting Strategies

    [https://arxiv.org/abs/2605.05867](https://arxiv.org/abs/2605.05867)

    本文系统研究了利用模型微调和提示策略来修复AI生成代码中的安全弱点，并评估了这些方法在不同模型和编程语言中针对常见缺陷枚举的安全改进效果。

    

    AI生成代码的安全性仍然是其广泛采用的主要障碍。尽管代码生成模型在功能性基准测试中表现优异，但其输出经常包含漏洞和安全弱点，削弱了其可信度。先前的工作已探索了多种缓解AI生成代码安全问题的方法，例如静态分析引导的生成和提示工程。然而，这些方法在不同模型和设置中的有效性差异很大。本文对强化模型生成代码以抵御一系列常见缺陷枚举的方法进行了系统性研究。我们使用微调和提示方法对模型输出进行优化，评估了这些策略在不同模型和编程语言中提升安全性的程度。除了安全弱点的普遍性之外，我们还分析了所识别CWE的严重性、它们的共现情况等。

    arXiv:2605.05867v2 Announce Type: replace  Abstract: The security of AI-generated code remains a major obstacle to its widespread adoption. Although code generation models achieve strong performance on functional benchmarks, their outputs frequently contain bugs and security weaknesses that undermine their trustworthiness. Prior work has explored a range of approaches to mitigate security issues in AI-generated code, e.g., using static analysis-guided generation and prompt engineering. However, their effectiveness varies widely across models and settings. This paper presents a systematic investigation of strategies for hardening model-generated code against a list of Common Weakness Enumeration (CWE). We assess the extent to which these strategies improve security across models and programming languages, using fine-tuning and prompting approaches for model output refinement. Beyond the prevalence of security weaknesses, we analyse the severity of identified CWEs, their co-occurrence, a
    
[^57]: Context Kubernetes：面向智能体AI系统的企业知识声明式编排

    Context Kubernetes: Declarative Orchestration of Enterprise Knowledge for Agentic AI Systems

    [https://arxiv.org/abs/2604.11623](https://arxiv.org/abs/2604.11623)

    该论文提出 Context Kubernetes 架构，将容器编排的声明式清单与调谐循环思想引入企业知识治理，确保 AI 智能体的知识访问权限严格受限于其用户权限并通过不可读写信道审批高风险操作，同时实验揭示了连接器角色标签错误可能导致权限检查全部通过却泄露越权内容的问题。

    

    Context Kubernetes 是一种用于治理组织知识如何送达 AI 智能体的架构。它借鉴了容器编排中的声明式清单与调谐循环机制，并引入了一种权限模型：智能体的权限是其用户权限的严格子集，且高风险操作必须通过一个智能体既无法读取也无法写入的信道进行审批。作者将其实现为一个 3,711 行的 Python 原型，并在包含八份文档的合成语料库上进行评估。在作者自己的首次评估中，连接器将每个文件都标注上了自身所属的角色标签，导致受治理的流水线在大多数查询中把人力资源和财务内容发送给了销售智能体，而所有权限检查却都显示通过。在标签正确的情况下，受治理的流水线与一个简单的访问控制过滤器在构造上均不会输出超出角色范围的内容。在相同输出规模下，过滤器能够覆盖更多智能体可回答的查询（134 个中的 116 个，而受治理流水线为 105 个），且合并精确率相同……

    arXiv:2604.11623v4 Announce Type: replace  Abstract: Context Kubernetes is an architecture for governing how organizational knowledge reaches AI agents. It adapts the declarative manifest and reconciliation loop of container orchestration and adds a permission model in which an agent's authority is a strict subset of its user's and high-risk actions need approval over a channel the agent cannot read or write. We implement it as a 3,711-line Python prototype and evaluate it on a synthetic corpus of eight documents. In our own first evaluation, the connectors stamped every file with their own role labels, so the governed pipeline sent HR and finance content to a sales agent in most queries while every permission check passed. With correct labels, the governed pipeline and a plain access-control filter both deliver no out-of-role content, by construction. At equal output size, the filter reaches more of the queries the agent may answer (116 of 134, against 105) at the same pooled precisio
    
[^58]: 面向规格收窄的区分性测试批次的符号化综合

    Symbolic Synthesis of Distinguishing Test Batches for Specification Narrowing

    [https://arxiv.org/abs/2511.19177](https://arxiv.org/abs/2511.19177)

    本文将面向规格收窄的区分性测试批次综合形式化为隐式测试空间上的候选对覆盖问题，并提出四种基于 SAT/MaxSAT 的符号化方法来生成支持异步并行分类的最小区分测试批次，其中跨分支测试复用可将批次基数减少 42%。

    

    模糊的需求可能允许多个彼此不等价的形式化规格。我们研究了通过专家评审进行规格收窄时，完整区分性测试批次的符号化综合。这些预先综合生成的固定实例或轨迹集合能够区分每一对候选规格，并支持异步与并行的分类。我们将批次综合形式化为隐式测试空间上的候选对覆盖问题，并针对有界 Alloy 模型与时序轨迹开发了四种方法。其中两种基于覆盖的方法通过联合 MaxSAT 优化，或先进行 SAT 枚举再进行显式最小覆盖选择，来获得基数最小的批次；另外两种树引导的方法则使用 SAT 或平衡 MaxSAT，并在不同分支间复用测试。我们的评估涵盖 196 个静态配置和 32 个时序配置。在成对的静态配置上，测试复用使平衡批次的基数相比未复用的构造树减少了 42%……

    arXiv:2511.19177v2 Announce Type: replace  Abstract: Ambiguous requirements can admit several non-equivalent formal specifications. We study the symbolic synthesis of complete distinguishing test batches for specification narrowing through expert review. Synthesized upfront, these fixed suites of instances or traces separate every candidate pair and support asynchronous and parallel classification. We formalize batch synthesis as a candidate-pair cover problem over an implicit test space and develop four methods for bounded Alloy models and temporal traces. Two cover-based methods obtain minimum-cardinality batches through joint MaxSAT optimization or SAT enumeration followed by explicit minimum-cover selection. Two tree-guided methods use SAT or balanced MaxSAT and reuse tests across branches. Our evaluation covers 196 static and 32 temporal configurations. On paired static configurations, reuse reduces balanced batch cardinality by 42% relative to the unreused construction tree, and 
    

