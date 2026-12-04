# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Cost-Effective Maintenance of Requirements-Test Alignment via Quantized LLMs](https://arxiv.org/abs/2612.06203) | 本文提出使用量化技术（尤其是GPTQ和AWQ）压缩大语言模型，在保持需求-测试追踪生成效果的同时大幅降低计算成本，使软件需求与测试对齐的自动化维护能够部署在消费级桌面硬件上。 |
| [^2] | [Compose: Orchestrating Coding Agents for Large-Scale Multi-Repository Code Migrations](https://arxiv.org/abs/2612.06202) | Compose 提出了一个集中协调大规模多仓库代码迁移的智能体系统：通过用户指令派生的契约记录迁移目标与约束，由编码智能体在各仓库执行上下文相关的编辑，并聚合重复编辑、聚类相关更改以支持跨仓库统一审查，将反馈融入后续迭代，从而避免各团队重复劳动、加速迁移完成。 |
| [^3] | [Style or Signature? Emoji Fingerprints of AI Coding Agents in Pull Requests](https://arxiv.org/abs/2612.06172) | 研究基于 769 万个 GitHub 拉取请求发现，AI 编程智能体 PR 中的表情符号大多来自工具模板而非其自身写作风格——去除模板后仅 8.4% 的 PR 仍含表情符号——因此表情符号“指纹”反映的是工具的签名而非智能体的风格。 |
| [^4] | [PQCMigrate-Bench: Can LLM Agents perform Real-World Post-Quantum Cryptographic Migrations?](https://arxiv.org/abs/2612.06106) | 该论文提出了PQCMigrate-Bench——一个基于17个开源仓库中真实后量子密码（PQC）迁移变更构建的22任务基准，用于评估LLM智能体执行真实世界PQC迁移的能力，结果显示GLM 5.3 Flash和GPT-6.2 Sol分别仅解决了50%和55%的任务。 |
| [^5] | [Not Affected, Says Who? An Empirical Study of the Transparency and Verifiability of Vulnerability Exploitability eXchange (VEX) Claims](https://arxiv.org/abs/2612.06042) | 该论文通过对Red Hat、SUSE和Ubuntu超过1.08亿条VEX“不受影响”声明的实证分析，发现这些声明普遍缺乏具体理由、在不同供应商之间不一致且难以验证。 |
| [^6] | [Who Checks the Model Checkers: Hardened Testing of TLA+ Tools](https://arxiv.org/abs/2612.06013) | 该论文提出了FuzzTLA框架，通过差分测试对TLA+模型检测器TLC和Apalache进行系统化强化测试，以发现这些被AI驱动的规约与验证流程所依赖的形式化验证工具自身的缺陷。 |
| [^7] | [SAFE-IR: Evidence-Constrained Authorization for Agentic Incident Recovery](https://arxiv.org/abs/2612.05996) | 该论文提出SAFE-IR系统，通过确定性的证据约束修复授权（ECRA）门控机制，依据遥测完整性、症状佐证和操作风险对语言模型智能体提出的事件修复方案进行放行、拒绝或转人工审批，从而在提升安全性的同时揭示了恢复效率的权衡。 |
| [^8] | [RECOON - Research Environment for Cyber Offensive Operations on Networks](https://arxiv.org/abs/2612.05992) | 本文提出了RECOON这一新型网络攻击作战研究环境，可在隔离网络中模拟易受攻击目标，并通过渗透测试模型上下文协议（MCP）提供漏洞扫描与渗透测试的UI平台，其内存占用低于虚拟机中运行的常规Kali Linux。 |
| [^9] | [Testing a Safety-Critical Matching Component of an LLM-Based Simulated Patient: Blind Test Sets, Overfitted Cut-offs and a Cascade](https://arxiv.org/abs/2612.05991) | 该论文提出了一种基于规格说明而非代码构建盲测集的方法，用于测试大语言模型模拟精神科病人中安全关键的匹配组件，成功暴露了可能导致病人否认自杀相关信息的匹配缺陷。 |
| [^10] | [TraceMetis: Towards Agent Comprehensibility](https://arxiv.org/abs/2612.05953) | 该论文提出TraceMetis，将长时程LLM智能体运行的原始动作轨迹重新组织为层级化的目标树，使审查者能够理解智能体追求的子目标、失败的尝试与方法转变，从而实现“智能体可理解性”。 |
| [^11] | [Diagnosing State Validity in Agent-Generated Code](https://arxiv.org/abs/2612.05893) | 该研究诊断了编码智能体生成的精确优化程序的正确性缺陷——这些程序虽全部通过隐藏测试，但在有效输入上出错，其中八个程序的错误可归因于状态表示、更新或保留方式的特定缺陷，证明仅通过测试无法保证代码正确性。 |
| [^12] | [Semantically Descriptive Similarity](https://arxiv.org/abs/2612.05851) | 本文提出了“平均语义损失”这一新指标来评估和排序程序相似度度量方法区分等价与非等价程序对的能力，并据此对17种已有相似度度量方法进行了评估。 |
| [^13] | [The State of RL4SE: A Task-Oriented Review of Research on Reinforcement Learning for Software Engineering](https://arxiv.org/abs/2612.05832) | 本文是一项系统性文献综述，对 2006 年至 2025 年 6 月间发表的 146 项强化学习在软件工程中的应用研究进行了面向任务的分类分析，揭示了研究高度集中于 GUI 探索与测试、测试生成、测试用例优先级排序等质量保证任务。 |
| [^14] | [Optimizing LLM Inference on Heterogeneous Edge SoCs with Operator-Level Controls](https://arxiv.org/abs/2612.05714) | 该论文提出一个两阶段的形状感知矩阵乘法部署框架，并在3000行代码的Rockchip NPU后端（基于llama.cpp）中实现细粒度算子调度、多核NPU执行和内存管理，从而优化异构边缘SoC上的LLM推理性能。 |
| [^15] | [Uncovering Device-Effect Authorization Inconsistencies in MCP-Based IoT Systems](https://arxiv.org/abs/2612.05686) | 论文提出了MICE自动化检测框架，用于发现基于MCP的物联网系统中“工具调用已获授权但其设备效果未获授权”这一新型安全问题（即设备效果授权不一致），在98个基准样本中检出全部48个缺陷且无误报，并在实际GitHub仓库中识别出349个潜在漏洞仓库。 |
| [^16] | [HarnessTax: How Much Does the Harness Matter for Coding Agents?](https://arxiv.org/abs/2612.05657) | 本文首次系统量化了编程智能体运行框架的影响，发现框架选择几乎不影响模型成功率，却会显著推高成本（即“框架税”）——例如 Claude Code 的成本是 Pi 的 2.1 倍而成功率无显著差异，且仅有四个工具的 Pi 在所有基准上都处于成本-成功率帕累托前沿。 |
| [^17] | [A Controlled Experiment on the Effects of Formal Specifications in Software Quality](https://arxiv.org/abs/2612.05632) | 本文通过一项28名开发者参与、分为实验组与对照组的受控实验，实证检验了形式化规约相比非正式需求对软件质量的提升作用。 |
| [^18] | [Can LLM Agents Program Model Safety? Exploring Autonomous Safety Control in Weight Space](https://arxiv.org/abs/2612.05484) | 本文提出“自主安全控制”框架，使LLM智能体能够通过免梯度的权重干预和闭环的假设-实验-分析-决策循环，自主修改大模型的安全行为并保持其正常任务能力。 |
| [^19] | [What Do Code Judges Add Beyond Public Tests and Generator Priors?](https://arxiv.org/abs/2612.05399) | 该研究通过固定候选程序池、仅更换选择器的对照实验，量化了语言模型评审器在公开测试与生成器先验之外的增益：DeepSeek评审可将隐藏测试上的接受率从约74%提升至78%，并在正确与错误程序混杂时以87%-97%的准确率选中正确程序，远高于均匀随机选择的56%-67%。 |
| [^20] | [Perdura: The Model Decides, the Runtime Keeps State](https://arxiv.org/abs/2612.05288) | Perdura 提出“模型决策、运行时管状态”的分工理念，将任务状态实现为运行中程序的状态并向模型展示其投影，在八个模型-基准组合中的七个达到得分-成本 Pareto 前沿，节省 11-38% 成本并支持任务中断后恢复。 |
| [^21] | [VeilPRBench: Can Code Review Agents Catch Vulnerabilities in Pull Requests That Resolve Real Issues?](https://arxiv.org/abs/2612.05271) | 提出了VeilPRBench基准，用于评估代码审查代理能否识别出那些在真实解决报告问题的同时暗中引入逻辑漏洞的拉取请求，并正确接受良性修复。 |
| [^22] | [Test-Centric Code Generation: Enhancing Test Diversity, Reliability, and Utilization](https://arxiv.org/abs/2612.05192) | 提出TCG框架，通过结合单元测试与基于属性的测试实现多样化测试生成、利用语法检查和执行式交叉验证筛选可靠测试，并将测试信息融入需求理解与代码验证全过程，从而提升大语言模型生成代码的正确性。 |
| [^23] | [InFormal: An Open-Source Formal Verifier for SystemVerilog](https://arxiv.org/abs/2612.05161) | 该论文提出 InFormal——一个用 Rust 编写的 Apache-2.0 开源 SystemVerilog 形式化属性验证器，它将 IEEE 1800-2023 SystemVerilog/SVA 编译为字级 Btor2 并运行并行验证引擎组合，且以“拒绝未建模构造而非猜测”的健全性规则弥补了商业 FPV 工具不透明、现有开源工具缺乏完整前端的不足。 |
| [^24] | [Garbage In, Verified Out When the Verifier Is Wrong](https://arxiv.org/abs/2612.05155) | 论文通过一个验证器因数据加载缺陷而本身出错的真实案例发现，从GPT-4o到本地7B模型的六个语言模型在10,090次修复中无一拒绝地服从了基于错误数据产生的“幻影约束”，仅约0.38%的输出质疑了错误数值，揭示了“LLM+验证器”范式默认验证器正确这一隐含假设的系统性风险。 |
| [^25] | [PathConFuzz: Constraint-Guided Fuzzing via Path Analysis for Web Applications](https://arxiv.org/abs/2612.05131) | PathConFuzz通过结合静态分析与LLM语义推理，从候选路径中恢复结构化约束并转化为可重用的模糊测试配置，从而高效生成能到达Web应用敏感操作的有效测试输入。 |
| [^26] | [Are They Really Multi-Agent? Architectures, Claims, and Containers in LangGraph Systems](https://arxiv.org/abs/2612.05071) | 对443个开源LangGraph系统的实证研究显示，多数系统实为固定工作流或单智能体应用，且大量系统的多智能体声明与实际实现不符，存在明显夸大。 |
| [^27] | [Do dive planners keep their own gradient factors? An audit of four open-source decompression codes with Lean-proved endpoint theorems](https://arxiv.org/abs/2612.05016) | 作者在Lean 4中证明了端点天花板检查何时足以认证整个恒定速率的上升过程，并据此构建区间算术评分器，对四个开源减压规划器实施了针对其自身梯度因子设置的严格审计，发现并定位了dive-deco与Subsurface中真实的违规缺陷。 |
| [^28] | [When Labels Are Scarce: Rethinking GitHub Issue Classification](https://arxiv.org/abs/2612.04975) | 该论文通过三阶段实证研究量化了仓库偏移对GitHub问题分类器性能的影响，并证明在标签稀缺场景下，训练数据扩展、基于LLM的提示以及结合概率信号与语义预测的异构集成策略可以有效缓解跨仓库性能下降问题。 |
| [^29] | [The Economics of LLM-Driven Program Search: What Model, Method, and Budget Achieve](https://arxiv.org/abs/2612.04951) | 该论文对LLM驱动的程序搜索中模型、搜索方法与计算预算三个因素进行了迄今最全面的受控评估（涵盖6个领域20个任务、7种搜索方法、9个模型），并发现计算成本计量单位决定方法排名、一半任务已饱和无法区分方法优劣。 |
| [^30] | [Predict the Product, Not the Observation: Product-Level World Models for Coding Agents](https://arxiv.org/abs/2612.04946) | 该论文提出编程智能体的世界模型应预测所构建产品的状态（如代码是否通过官方测试）而非下一个观测，并设计了PreVision训练方法，通过在关键决策点写入经验证的产品预测，教会智能体预判结果并据此选择行动。 |
| [^31] | [Copanion: Towards a Trustworthy Autonomous Research Agent](https://arxiv.org/abs/2612.04936) | 该论文提出了可信赖自动研究的三大核心原则（自我改进、可审计性、人类能动性），并据此开发了结合自主探索与间歇性人类参与的AI研究智能体Copanion，以解决现有系统陷入局部停滞、产生幻觉发现及难以监督干预的问题。 |
| [^32] | [Quietus: Detecting False Finality in DMA Buffer Reclamation](https://arxiv.org/abs/2612.04862) | QUIETUS提出“权威集终结”检查框架，通过跨执行上下文追踪DMA操作并考虑底层DMA硬件的实际退役保证，检测驱动程序过早回收复用缓冲区所导致的“虚假终结”内存覆写故障。 |
| [^33] | [OverReach: Permitted MCP Tool Calls That Reach Beyond the Grant](https://arxiv.org/abs/2612.04826) | 本文提出OverReach测量方法，发现即使MCP网关按照最小权限策略放行了工具调用，后端因解析关联对象仍可能导致“越权”，在四个真实后端上验证了该漏洞，例如在Gitea上读取到其他用户的私有议题。 |
| [^34] | [Cancellation Is Not Reclamation: Cleanup Ownership and Resource Accounting in Software-Agent Evaluation](https://arxiv.org/abs/2612.04803) | 本文提出以操作级契约记录来核算软件智能体评估执行环境的资源清理责任，并通过受控实验证明：在后端接受后、ID送达前被取消的容器会因调用方不掌握ID而滞留超过30秒，即“取消操作并不等于资源回收”。 |
| [^35] | [Feasible by Construction, Wrong by Interpretation: A Reference Architecture for Operational Decision Systems with Learned Interpreters](https://arxiv.org/abs/2612.04764) | 该论文提出一个带学习型解释器的六层运营决策系统参考架构，给出并刻画了发布门保证硬约束合规的充要条件，并通过成对事后重放对比了两种来源解析规则（基于 Qwen2.5 和 Llama 3.1 等模型）的表现。 |
| [^36] | [Residual-Guided Model Selection for Terminal-Based Coding Agents](https://arxiv.org/abs/2612.04727) | 该论文提出ARFA方法，通过在命令执行前记录预期结果并利用加权执行残差为下一推理轮次动态选择模型，在保持甚至提升任务解决率的同时显著降低了终端编码代理的平均耗时。 |
| [^37] | [dfArena: An Empirical Study of Coding Agent Behavior in DataFrame Programming](https://arxiv.org/abs/2612.04701) | dfArena 是一个包含 472 个工作负载的智能体 DataFrame 编程评估框架，系统评估了代码智能体在 pandas、Polars、Ibis、PySpark 多后端上理解用户需求并生成正确程序的能力，以及其人机交互行为、失败机制和 API 成本。 |
| [^38] | [Paper2Frame: Framework-Conditioned Paper-to-Code Generation with Coding Agents](https://arxiv.org/abs/2612.04688) | 提出 Paper2Frame，通过先从框架源码构建扩展点与可复用组件的映射、确定算法各元素的归属位置，使编码智能体能够将论文算法实现到共享研究框架中而非生成独立代码仓库，并配套提出 FrameJudge 评估框架内实现的运行效果。 |
| [^39] | [Rewriting the Past: How an AI-Assisted Benefits Model Handles Dated Rules](https://arxiv.org/abs/2612.04685) | 本文首次系统性研究了AI工具深度参与下开源政策模型 PolicyEngine-US 对SNAP有日期规则的历史性维护，发现“追溯修改过去”是常态（72次提交改动已生效期间、新规则录入中位延迟157天、两次误改正确条目），并通过受控实验证明AI编程智能体能准确将真实政策变更回填入模型。 |
| [^40] | [VeriMig: A Verification-Gated LLM Framework for Sybase ASE to SQL Server Migration](https://arxiv.org/abs/2612.04670) | VeriMig提出了一种验证门控的LLM框架，通过部署、lint、差分执行和数据核对四道门控，将Sybase ASE到SQL Server的迁移翻译一致率从53.0%提升至81.1%，并贡献了15类方言差异分类体系与评测语料库。 |
| [^41] | [Isolation-Aware Migration from Legacy Relational Databases to Distributed SQL: Measuring and Containing Transaction Retry Risk in AI-Assisted Modernization](https://arxiv.org/abs/2612.04651) | 该论文提出八种以确定性验证包裹概率性LLM翻译的架构模式，用于测量和控制将传统关系型数据库迁移至采用乐观可串行化并发控制的分布式SQL系统时，因隔离级别差异而引发的事务重试风险。 |
| [^42] | [Don't Over-Engineer It: AI Coding Agents Write Too Much Code, and a Short Prompt Reduces It](https://arxiv.org/abs/2612.04613) | 该论文首次将AI编程代理的“过度工程化”现象形式化，提出过度工程化评分（OES）指标体系，发现这一现象在SWE-bench Verified上普遍存在且与更低的问题解决率相关，并证明仅需一段简短的系统提示词约束即可有效减少代理生成的不必要代码。 |
| [^43] | [Which Read Supplied That Reply? Auditing Shared and Cached MCP Work](https://arxiv.org/abs/2612.04590) | 本文提出将MCP工具交互中的“启动工作”、“执行工作”和“接收结果”三种角色区分开，并通过工具调用、文件打开、缓存写入等独立记录，审计现有应用程序与追踪工具在识别直接读取、请求合并与缓存复用等来源信息方面的能力。 |
| [^44] | [TURF: Outcome-Grounded Uncertainty Quantification for Tool-Interacting LLM Agents](https://arxiv.org/abs/2612.04571) | TURF是一种无需训练的不确定性量化方法，通过融合同一任务多次工具调用中执行结果的离散度与最终回复的语义分歧两种信号，为LLM智能体任务结果的失败风险排序，并提供固定采样与贝叶斯自适应提前停止两种策略以适配不同计算预算。 |
| [^45] | [ReGenSQL: A Hybrid Query Rewrite Framework with Genetic Improvement and Large Language Models](https://arxiv.org/abs/2612.04539) | ReGenSQL是一个将遗传改进与检索增强LLM指导相结合的混合查询重写框架，通过进化搜索系统性地探索SQL查询重写空间，在保证语义正确性的同时显著提升查询执行性能。 |
| [^46] | [Verification by design for AI-generated scientific software: a controlled experiment](https://arxiv.org/abs/2612.04471) | 本文提出“设计即验证”的受控实验框架，在代码编写前冻结验收标准，通过两种独立公式与外部实现交叉验证AI生成的晶体弹性张量计算软件，发现各方法平均偏差小于1%，但同时指出结果一致并不能完全证明正确性。 |
| [^47] | [Auditing the Released State of LLM-Reviewed Financial Analyses](https://arxiv.org/abs/2612.04452) | 该论文对经大语言模型审阅的财务分析发布状态进行审计，发现部分根观测虽陈述金额正确但发布金额错误、关联字段在父项纠正后仍不一致，并通过依赖性检查识别出更多应予扣留的发布内容。 |
| [^48] | [SKILLTIDE: Managing the Tencent Machine Learning Platform Agent with Evolving Skills](https://arxiv.org/abs/2612.04441) | 本文提出 SkillTide 系统，通过基于证据的案例构建和受治理的技能演进机制，使腾讯机器学习平台的 LLM 智能体能够从真实生产反馈中持续演进其技能。 |
| [^49] | [The Second Life of a Human Decision: Nudging and Automation in Dependency Maintenance](https://arxiv.org/abs/2612.04419) | 该论文研究了微软 Dependabot 部署中通知系统 Nudger 如何通过“助推”显著加速人类对拉取请求的决策，从而产生数千个额外的监督标签，并反过来大幅改变下游自动化模型的策略与表现。 |
| [^50] | [Harness or Fine-Tuning? Execution-Verified Agents for Qiskit-to-CUDA-Q Porting](https://arxiv.org/abs/2612.04403) | 该研究证明带执行验证的智能体框架循环可作为微调的替代方案用于Qiskit到CUDA-Q代码移植——一个3B激活参数的混合专家模型借助完整智能体框架在640个任务上达到93.8%的成功率（单次尝试仅为0%），其中API知识与循环内验证是决定性因素。 |
| [^51] | [AI-Driven ADAS in Software-Defined Vehicles: Architectures, Safety Assurance, and Lifecycle Challenges](https://arxiv.org/abs/2612.04397) | 本文系统综述了软件定义汽车中AI驱动ADAS的架构与安全治理进展，指出行业正从基于规则的系统转向基于BEV表示和Transformer模型的数据驱动架构，并强调需要整合AI性能监控、SOTIF、网络安全与人因设计的全生命周期安全保障方法。 |
| [^52] | [A Five-Era Taxonomy and Benchmark Framework for Lane Detection: From Classical Heuristics to Vision Foundation Models in Autonomous Driving](https://arxiv.org/abs/2612.04395) | 本论文提出了车道检测技术的五时代分类体系与基准框架，系统梳理了过去25年从经典启发式方法到视觉基础模型的范式演进，并指出边缘案例、系统集成等研究空白及未来统一感知模型的发展方向。 |
| [^53] | [GateCheck: Executable Semantic Contracts for Silent Failures in Learned Gates and Attention Components](https://arxiv.org/abs/2612.04394) | GateCheck提出可执行语义契约来检测神经注意力与门控组件中“训练正常、张量形状正确，却静默忽略掩码、选项、分支或梯度路径”的隐性故障，其测试套件可检出全部语义突变体（传统运行时/形状检查仅9.5%），并在PyTorch与JAX上给出一致判定。 |
| [^54] | [svlang-sdk: A Zero-Dependency Multi-Domain Compiler SDK for Modular VLSI Frontend Verification and EDA](https://arxiv.org/abs/2612.03431) | svlang-sdk 提出了一个零依赖的多领域硬件编译器 SDK，通过五层无环架构将 SystemVerilog、UPF、SDC、SystemRDL/IP-XACT 和 SystemC 五种语言统一绑定到单一增量查询图上，消除了 VLSI 前端流程中对同一芯片的五次重复解析，并为 IDE 和 AI 智能体提供稳定、增量的全芯片分析能力。 |
| [^55] | [Understanding and Mitigating Representation Drift of Code Models under Software Distribution Shifts](https://arxiv.org/abs/2611.37111) | 该论文通过覆盖七项任务、五个代码模型和五种分布偏移类型的系统性实证研究，揭示了代码模型性能下降与OOD可检测性脱钩的现象，从逐层表示几何角度诊断了表示漂移，并提出由表示诊断引导的适配策略来缓解分布偏移带来的性能退化。 |
| [^56] | [Reinforcement Building: Toward Self-Improving Harnesses for Defensive Software Security Agents](https://arxiv.org/abs/2611.36559) | 该论文提出“强化构建（RB）”框架，能够自动为防御性软件安全智能体构建自我改进的多智能体框架，从而免去针对每一代新模型手动重建框架的需要。 |
| [^57] | [ShellBench: What Matters More for AI Agents, Models, or Harness for Everyday Tasks](https://arxiv.org/abs/2611.32946) | 该论文推出ShellBench基准，通过对12个模型、5种智能体框架和3个推理水平共53,100次实验的评估发现，模型选择对日常任务性能的影响大于框架选择，但领先模型之间差距仅1.1个百分点，且高性能模型间的成本差异可达六倍之多。 |
| [^58] | [sudo L7: Can Coding Agents Act Like Staff Engineers?](https://arxiv.org/abs/2611.30517) | 该论文提出了 sudo L7 基准，包含 60 个由资深工程师在真实生产代码库中设计的软件工程任务，用于评估编程智能体能否像资深工程师一样发现隐藏风险、质疑缺陷前提并诚实汇报，而不仅仅是实现功能正确性。 |
| [^59] | [Which Data-Center Load Models Can Be Trusted? An Evidence-Graded Review of Dynamic Modeling and Validation for Large Computational Loads](https://arxiv.org/abs/2611.27169) | 这篇循证分级综述发现，数据中心等大型计算负荷的动态模型严重缺乏基于独立实测扰动事件的留出验证——现有标准库模型在实测事件中失败，重新拟合也未经未见事件检验，因此当前模型预测可靠性的证据基础几乎为零。 |
| [^60] | [Bridging Requirements and Architecture: Multi-Agent Orchestration with External Knowledge and Hierarchical Memory](https://arxiv.org/abs/2606.01385) | 本文提出知识驱动的多智能体框架 MAAD，通过编排分析员、建模师、设计师和评估员四个专门智能体，并结合 RAG 外部知识与分层记忆，自主将需求规格说明转化为多视图架构模型、设计文档和初步评估报告。 |
| [^61] | [PauliEngine 1.0: A High-Performance Backend for Quantum Operator Algebra](https://arxiv.org/abs/2601.02233) | PauliEngine 是一个具有统一 Python 接口的高性能 C++ 量子算符算术后端，通过利用泡利算符的二进制结构与稀疏性，并结合平移和置换对称性，实现了对指数级大规模泡利展开的多项式时间算术运算。 |
| [^62] | [Teralizer: Semantics-Based Test Generalization from Conventional Unit Tests to Property-Based Tests](https://arxiv.org/abs/2512.14475) | Teralizer 提出了一种无需约束求解的基于语义的单路径符号分析方法，能够自动将传统单元测试泛化为基于属性的回归测试，在 Java 基准数据集上的泛化成功率显著优于现有工具 JARVIS。 |
| [^63] | [MockingBird: Context-aware Repository-level Code Translation with Isolated Validation](https://arxiv.org/abs/2511.21878) | MockingBird 通过结合上下文感知的跨语言类型解析与基于模拟对象的隔离验证，无需翻译测试即可验证仓库级代码翻译的功能等价性，将 AlphaTrans 基准上 Java 到 Python 翻译的功能等价率从最先进的 25.14% 显著提升。 |

# 详细

[^1]: 基于量化大语言模型的需求-测试对齐成本效益维护

    Cost-Effective Maintenance of Requirements-Test Alignment via Quantized LLMs

    [https://arxiv.org/abs/2612.06203](https://arxiv.org/abs/2612.06203)

    本文提出使用量化技术（尤其是GPTQ和AWQ）压缩大语言模型，在保持需求-测试追踪生成效果的同时大幅降低计算成本，使软件需求与测试对齐的自动化维护能够部署在消费级桌面硬件上。

    

    大语言模型（LLMs）近来在自动化需求-测试（RT）追踪生成任务方面展现出前景，该任务通过维护需求与测试工件之间的对齐来支持软件的维护与演化。然而，部署全精度LLM的计算成本可能限制其在开发环境中的实际应用。本文研究了量化LLM——通过使用较低精度权重来降低内存和计算需求，从而能够部署在消费级桌面硬件上——能否在保持追踪生成效力的同时提供更高效的替代方案。我们使用开源权重的Mistral-7B模型，基于从工业界和公开工件中获取的四个RT数据集的抽样子集（包含433个需求和408个测试用例），将三种量化技术（AWQ、GPTQ和AQLM）与全精度模型进行了比较。我们的结果表明，GPTQ和AWQ（摘要在此处截断）

    arXiv:2612.06203v1 Announce Type: new  Abstract: Large Language Models (LLMs) have recently shown promise for automating requirements-test (RT) trace generation, a task that supports software maintenance and evolution by maintaining alignment between requirements and testing artifacts. However, the computational cost of deploying full-precision LLMs can limit their practical use in development environments. In this paper, we investigate whether quantized LLMs, which use lower-precision weights to reduce memory and computational requirements and enable deployment on consumer-grade desktop hardware, can provide a more efficient alternative while preserving trace generation efficacy. Using the open-weight Mistral-7B model, we compare three quantization techniques (AWQ, GPTQ, and AQLM) against the full-precision model using sampled subsets from four RT datasets containing 433 requirements and 408 test cases obtained from industrial and public artifacts. Our results show that GPTQ and AWQ m
    
[^2]: Compose：编排编码智能体以实现大规模多仓库代码迁移

    Compose: Orchestrating Coding Agents for Large-Scale Multi-Repository Code Migrations

    [https://arxiv.org/abs/2612.06202](https://arxiv.org/abs/2612.06202)

    Compose 提出了一个集中协调大规模多仓库代码迁移的智能体系统：通过用户指令派生的契约记录迁移目标与约束，由编码智能体在各仓库执行上下文相关的编辑，并聚合重复编辑、聚类相关更改以支持跨仓库统一审查，将反馈融入后续迭代，从而避免各团队重复劳动、加速迁移完成。

    

    随着平台、依赖项和架构需求的变化，代码迁移会不断重复出现，而在遗留代码中进行迁移成本高昂。当每个代码所属团队各自迁移自己的代码时，各团队会重复相同的推理、实现和验证工作，且只有当每个团队都能在其他工作之余抽出时间时，迁移才能完成。编码智能体虽然能够针对每个代码库调整编辑内容，但负责指挥迁移的用户仍需协调这些智能体的工作，并跨仓库审查由此产生的更改。我们提出了 Compose，一个用于集中协调代码迁移的智能体系统。由用户指令派生的契约记录迁移目标与约束条件，编码智能体则在各个仓库中进行与上下文相适应的编辑。Compose 捕获每个仓库的更改和验证证据，将重复出现的编辑分组，并将相关的编辑组聚类以便跨仓库审查，同时将审查反馈带入后续经用户授权的迭代中。

    arXiv:2612.06202v1 Announce Type: new  Abstract: Code migrations recur as platforms, dependencies, and architectural requirements change, and they are costly in legacy code. When each owning team migrates its own code, teams repeat the same reasoning, implementation, and validation, and the migration is complete only when every team finds time for it among its other work. Coding agents can adapt edits to each codebase, but the user directing a migration must still coordinate their work and review the resulting changes across repositories. We present Compose, an agentic system for centralized coordination of code migrations. A contract derived from the user's instructions records the migration goal and constraints, while coding agents make context-specific edits in each repository. Compose captures each repository's changes and validation evidence, groups recurring edits and clusters related groups for review across repositories, and carries review feedback into later, user-authorized i
    
[^3]: 风格还是签名？AI 编程智能体在拉取请求中的表情符号指纹

    Style or Signature? Emoji Fingerprints of AI Coding Agents in Pull Requests

    [https://arxiv.org/abs/2612.06172](https://arxiv.org/abs/2612.06172)

    研究基于 769 万个 GitHub 拉取请求发现，AI 编程智能体 PR 中的表情符号大多来自工具模板而非其自身写作风格——去除模板后仅 8.4% 的 PR 仍含表情符号——因此表情符号“指纹”反映的是工具的签名而非智能体的风格。

    

    AI 编程智能体如今在 GitHub 上开启了数百万个拉取请求（PR），其描述中经常包含表情符号（emoji）。如果每个智能体都以自己独特的方式使用表情符号，那么表情符号就可以作为一种“指纹”，揭示某个 PR 是由哪个智能体撰写的。然而，这些表情符号中有许多来自模板：页脚、标题前缀以及其他由工具或其配置添加到大量 PR 中的文本，而非智能体为该 PR 专门撰写的文本。基于模板构建的指纹反映的是工具的“签名”，而不是智能体的“风格”。我们在 AIDev 语料库上检验了这一区别，该语料库包含来自六个 AI 编程智能体的 769 万个 PR。我们使用了严格的 Unicode 表情符号和 GitHub 短代码检测器（排除 ASCII 表情符号），以及一个基于频率的过滤器来区分模板文本与自主撰写文本。在所有 PR 中，41% 包含表情符号，但在去除模板后仅有 8.4% 仍包含表情符号：约五分之四含表情符号的 PR 仅包含模板表情符号。标题模板对 Google 的……

    arXiv:2612.06172v1 Announce Type: new  Abstract: AI coding agents now open millions of pull requests (PRs) on GitHub, and their descriptions often contain emoji. If each agent uses emoji in its own way, emoji could act as a fingerprint that reveals which agent wrote a PR. However, many of these emoji come from templates: footers, title prefixes and other text that the tool or its configuration adds to many PRs, rather than text the agent writes for that PR. A fingerprint built on templates would reflect the tool's signature, not the agent's style. We examine this distinction on AIDev, a corpus of 7.69M PRs from six AI coding agents, using a strict detector of Unicode emoji and GitHub shortcodes (ASCII emoticons excluded) and a frequency-based filter that separates template text from composed text. Of all PRs, 41% contain an emoji, but only 8.4% still do once templates are removed: about four in five emoji-bearing PRs contain template emoji only. Title templates matter most for Google's
    
[^4]: PQCMigrate-Bench：LLM智能体能否执行真实世界中的后量子密码迁移？

    PQCMigrate-Bench: Can LLM Agents perform Real-World Post-Quantum Cryptographic Migrations?

    [https://arxiv.org/abs/2612.06106](https://arxiv.org/abs/2612.06106)

    该论文提出了PQCMigrate-Bench——一个基于17个开源仓库中真实后量子密码（PQC）迁移变更构建的22任务基准，用于评估LLM智能体执行真实世界PQC迁移的能力，结果显示GLM 5.3 Flash和GPT-6.2 Sol分别仅解决了50%和55%的任务。

    

    依赖公钥密码学的软件必须迁移至后量子密码学（PQC）。迁移需要改变软件生成和编码密钥的方式、向对等方提供的算法，以及派生共享密钥和生成签名的方式。由于各系统的升级时间不同，迁移后的软件必须与仍在使用传统算法的对等方保持兼容。我们提出了PQCMigrate-Bench，这是一个由22个任务组成的基准测试，这些任务基于17个开源仓库（涵盖九种编程语言）中的真实世界PQC变更构建而成。任务包括对现有PQC库的绑定、协议和密钥格式的扩展，以及协议的重新设计。我们在ReAct风格的智能体设置下评估了GLM 5.3 Flash和GPT-6.2 Sol，并使用隐藏测试进行评分。GLM 5.3 Flash解决了50%的任务，GPT-6.2 Sol解决了55%。每个迁移任务涉及多个组件，例如密钥生成、密钥编码、封装等。

    arXiv:2612.06106v1 Announce Type: cross  Abstract: Software that relies on public-key cryptography must migrate to post-quantum cryptography (PQC). Migration requires changes to how software generates and encodes keys, which algorithms it offers to peers, and how it derives shared secrets and produces signatures. Because systems upgrade at different times, migrated software must remain compatible with peers that still use classical algorithms. We present PQCMigrate-Bench, a benchmark of 22 tasks built from real-world PQC changes in 17 open-source repositories spanning nine programming languages. The tasks include bindings to existing PQC libraries, extensions of protocols and key formats, and protocol redesigns. We evaluate GLM 5.3 Flash and GPT-6.2 Sol under a ReAct-style agentic setup, with hidden tests for grading. GLM 5.3 Flash resolved 50% of the tasks and GPT-6.2 Sol resolved 55%. Each migration task involves several components, such as key generation, key encoding, encapsulation
    
[^5]: 谁说不受影响？关于漏洞可利用性交换声明透明度与可验证性的实证研究

    Not Affected, Says Who? An Empirical Study of the Transparency and Verifiability of Vulnerability Exploitability eXchange (VEX) Claims

    [https://arxiv.org/abs/2612.06042](https://arxiv.org/abs/2612.06042)

    该论文通过对Red Hat、SUSE和Ubuntu超过1.08亿条VEX“不受影响”声明的实证分析，发现这些声明普遍缺乏具体理由、在不同供应商之间不一致且难以验证。

    

    背景：软件供应商发布漏洞可利用性交换（VEX）文档——这是一种机器可读的软件工件，用于告知下游工具某产品不受某一已知漏洞影响。扫描器和流水线会据此自动采取行动，因此这些文档的质量决定了工程师能看到哪些漏洞。目标：我们将VEX工件作为工程产出进行评估：其声明是否附带解释、在不同供应商之间是否一致、是否可验证，以及是否随时间保持稳定？方法：利用经过测试的开源挖掘流水线，我们分析了Red Hat、SUSE和Ubuntu的完整VEX仓库，涵盖94,681个漏洞（CVE）和超过1.08亿条“不受影响”声明，并在69,938个共享CVE上对各供应商进行了比较。结果：Red Hat对其99.6%的声明仅使用同一种理由标签，估计其23%的“不受影响”CVE给出了具体原因；SUSE不提供任何理由；而Ubuntu对其67%的CVE没有提供针对单个CVE的说明。供应商之间……

    arXiv:2612.06042v1 Announce Type: new  Abstract: Context: Software suppliers publish Vulnerability Exploitability eXchange (VEX) documents: machine-readable software artifacts that tell downstream tools a product is not affected by a known vulnerability. Scanners and pipelines act on them automatically, so their quality decides which vulnerabilities engineers see. Objective: We assess VEX artifacts as engineering outputs: are their claims explained, consistent across suppliers, verifiable, and stable over time? Method: Using a tested open-source mining pipeline, we analyzed the complete VEX repositories of Red Hat, SUSE and Ubuntu, covering 94,681 vulnerabilities (CVEs) and over 108 million "not affected" statements, and compared suppliers on 69,938 shared CVEs. Results: Red Hat uses one justification label for 99.6% of its claims, and an estimated 23% of its "not affected" CVEs state a specific reason; SUSE gives none, and Ubuntu gives no per-CVE note for 67% of its CVEs. Suppliers di
    
[^6]: 谁来检验模型检测器：TLA+ 工具的强化测试

    Who Checks the Model Checkers: Hardened Testing of TLA+ Tools

    [https://arxiv.org/abs/2612.06013](https://arxiv.org/abs/2612.06013)

    该论文提出了FuzzTLA框架，通过差分测试对TLA+模型检测器TLC和Apalache进行系统化强化测试，以发现这些被AI驱动的规约与验证流程所依赖的形式化验证工具自身的缺陷。

    

    2026年，前沿AI工具已采用TLA+三件套（TLC、Apalache和TLAPS）以及Lean 4进行协议验证。由于大语言模型依赖模型检测器和证明助手的判定结果来指导规约编写与验证，这些形式化验证工具本身必须尽可能没有缺陷。在此之前，这些工具中的健全性与完备性问题大多由人类专家发现。验证工具中的一个缺陷会带来两个后果：(1) 假阴性可能误导AI驱动的证明搜索；更重要的是，(2) 假阳性可能让设计者对协议产生虚假的信心，而攻击者的AI工具则可能利用这一点。我们提出了FuzzTLA——一个用于对两个TLA+模型检测器TLC和Apalache进行系统化、强化测试的框架。遵循差分测试方法，我们在生成的输入上同时运行两个检测器并交叉核对它们的结果；对于Apalache不支持的功能，我们将单worker模式下的结果与其他方式进行比较。

    arXiv:2612.06013v1 Announce Type: new  Abstract: In 2026, frontier AI tools have adopted the TLA+ trifecta (TLC, Apalache, and TLAPS) for protocol verification, alongside Lean 4. As LLMs rely on the verdicts of model checkers and proof assistants to guide specification and verification, these formal verification tools must themselves be as free of bugs as possible. Until recently, soundness and completeness issues in these tools were mostly found by human experts. A bug in a verification tool has two consequences: (1) a false negative may misguide AI-driven proof search, and, more importantly, (2) a false positive may give designers false confidence in a protocol, which an attacker's AI tool can exploit.   We present FuzzTLA -- a framework for systematic, hardened testing of the two TLA+ model checkers, TLC and Apalache. Following differential testing, we run both checkers on generated inputs and cross-check their results; for features unsupported by Apalache, we compare single-worker 
    
[^7]: SAFE-IR：面向智能体事件恢复的证据约束授权

    SAFE-IR: Evidence-Constrained Authorization for Agentic Incident Recovery

    [https://arxiv.org/abs/2612.05996](https://arxiv.org/abs/2612.05996)

    该论文提出SAFE-IR系统，通过确定性的证据约束修复授权（ECRA）门控机制，依据遥测完整性、症状佐证和操作风险对语言模型智能体提出的事件修复方案进行放行、拒绝或转人工审批，从而在提升安全性的同时揭示了恢复效率的权衡。

    

    语言模型智能体可以提出运维修复方案，但一个看似合理的提案并不意味着有权更改生产服务。本文介绍了SAFE-IR，一个基于Java和Spring Boot的开源原型系统，它将修复提案与一个确定性门控机制——证据约束修复授权（ECRA）——分离开来。由基于规则或本地部署的Ollama提案者提出操作建议；ECRA根据遥测数据的完整性、症状的佐证情况以及操作风险，来允许、拒绝该操作，或将其搁置等待人工审批。在六个固定的合成事件中，该门控机制消除了未使用它时出现的两次不安全执行，但由于审批从未被授予且被拒绝的提案从未被修订，合成恢复的数量从五个下降到两个。在该合成评估中，恢复结果是由预言机指定的，而非在运行中的工作负载上观测到的，因此这些结果仅说明了一种权衡关系，并不能衡量实际效力。一项初步的实时故障注入……（摘要截断）

    arXiv:2612.05996v1 Announce Type: cross  Abstract: Language-model agents can propose operational fixes, but a plausible proposal is not authorization to change a production service. This article describes SAFE-IR, an open source Java and Spring Boot prototype that separates remediation proposals from a deterministic gate, Evidence-Constrained Remediation Authorization (ECRA). A rule-based or locally hosted Ollama proposer suggests an action; ECRA allows it, denies it, or holds it for human approval based on telemetry completeness, corroborating symptoms, and action risk. Across six fixed synthetic incidents, the gate removed both unsafe executions seen without it, but synthetic recoveries fell from five to two because approvals were never granted and denied proposals were never revised. In that synthetic evaluation, recovery is assigned by an oracle, not observed on running workloads, so these outcomes illustrate the tradeoff and do not measure efficacy. A preliminary live fault-inject
    
[^8]: RECOON——网络攻击性作战研究环境

    RECOON - Research Environment for Cyber Offensive Operations on Networks

    [https://arxiv.org/abs/2612.05992](https://arxiv.org/abs/2612.05992)

    本文提出了RECOON这一新型网络攻击作战研究环境，可在隔离网络中模拟易受攻击目标，并通过渗透测试模型上下文协议（MCP）提供漏洞扫描与渗透测试的UI平台，其内存占用低于虚拟机中运行的常规Kali Linux。

    

    网络靶场，通常被称为用于学习和练习的网络安全数字孪生，目前正处于自动化与集成时代。在道德黑客学习过程中，使用安全环境作为渗透测试的演练场，是避免损坏或中断真实服务的最佳方法。目前，能够创建和管理易受攻击的机器并支持“渗透测试即软件”的平台要么是商业化的，要么开源平台缺乏场景适应性和可扩展性。本文介绍了一种新颖的网络攻击性作战研究环境（RECOON），它提供了一个在隔离网络中模拟易受攻击目标的平台，以及一个使用渗透测试模型上下文协议（MCP）进行漏洞扫描和渗透测试的UI平台。部署情况和可用的性能指标表明，RECOON 所使用的内存（RAM）比运行在虚拟机中的常规 Kali Linux 更少。

    arXiv:2612.05992v1 Announce Type: cross  Abstract: Cyber Ranges, usually known as digital twins for Cybersecurity used to learn and practice, are currently in their automation and integration era. The use of safe environments for Pentesting playgrounds is the optimal approach when referring to the Ethical Hacking learning process to avoid damage or interruption of real services. Currently, platforms that allow the creation and management of vulnerable machines and allow Pentesting as software are commercial, or the open-source ones lack scenario-adaptability and scalability. This paper introduces a novel Research Environment for Cyber Offensive Operations on Networks (RECOON), providing a platform for emulating vulnerable targets in an isolated network and a UI platform for Vulnerability Scans and Penetration Testing using a Pentesting Model Context Protocol (MCP). Deployment and usable performance metrics show that RECOON uses less RAM than a usual Kali Linux running in a virtual mach
    
[^9]: 测试基于大语言模型的模拟病人中的安全关键匹配组件：盲测集、过拟合阈值与级联方法

    Testing a Safety-Critical Matching Component of an LLM-Based Simulated Patient: Blind Test Sets, Overfitted Cut-offs and a Cascade

    [https://arxiv.org/abs/2612.05991](https://arxiv.org/abs/2612.05991)

    该论文提出了一种基于规格说明而非代码构建盲测集的方法，用于测试大语言模型模拟精神科病人中安全关键的匹配组件，成功暴露了可能导致病人否认自杀相关信息的匹配缺陷。

    

    决定大语言模型应用可以说什么内容的组件属于普通软件，需要进行测试，但其正确行为是由语义定义的，因此没有任何规格说明能够列出其全部输入。我们报告了一项测试此类组件的案例研究：Rapport（一个口语化的模拟精神科病人）中的匹配器，它负责判断学生的提问涉及病人的哪段记忆。如果该匹配器遗漏了关于自杀想法、计划或手段的问题，代码可能会让病人否认本应透露的信息。在模拟器评估期间记录的8个缺陷中，有4个是匹配故障，其中包括全部3个被评为主要级别的缺陷；每个缺陷都是通过添加关键词并针对某一种措辞添加回归测试来修复的。我们基于规格说明而非代码构建了测试判定器：一个包含512个医生提问的盲测集，覆盖四个案例，由一位从未接触过匹配规则的撰写者根据每段记忆的含义编写，并通过校验和划分为调参集与测试集两部分。

    arXiv:2612.05991v1 Announce Type: cross  Abstract: Components that decide what an LLM application may say are ordinary software and need tests, but their correct behaviour is defined by meaning, so no specification lists their inputs. We report a case study of testing one such component: the matcher in Rapport, a spoken simulated psychiatric patient, which decides which of the patient's memories a student's question is about. If it misses a question about suicidal thoughts, plans or means, the code can let the patient deny something it should disclose. Of the 8 bugs logged during the simulator's evaluation, 4 were matching faults, including all 3 rated major; each was fixed by adding keywords and a regression test for one wording. We built the test oracle from the specification instead of the code: a blind test set of 512 doctor questions over four cases written from what each memory means by a writer that never saw the matching rules, split by checksum into tuning and test halves. On 
    
[^10]: TraceMetis：迈向智能体可理解性

    TraceMetis: Towards Agent Comprehensibility

    [https://arxiv.org/abs/2612.05953](https://arxiv.org/abs/2612.05953)

    该论文提出TraceMetis，将长时程LLM智能体运行的原始动作轨迹重新组织为层级化的目标树，使审查者能够理解智能体追求的子目标、失败的尝试与方法转变，从而实现“智能体可理解性”。

    

    大语言模型（LLM）智能体现在能够执行跨越数百个步骤、持续数小时或数天的任务，而人们越来越多地只在里程碑节点或任务完成后才审查这类运行。为了信任一次运行，审查者必须能够判断智能体追求了哪些子目标、哪些尝试失败了、它为何改变方法、以及哪些限定条件说明了其结果的适用范围；我们将这一特性称为“智能体可理解性”。运行的轨迹记录了每一个动作，却无法直接回答上述任何一个问题：它将来自不同目标的动作交错混杂，把服务于同一目标的动作分散在日志各处，并且没有提供从单个动作到整个运行之间的任何分组结构。基于“人们将有目的的活动理解为目标层级结构”这一证据，我们将轨迹重新组织为一棵目标树：将每个动作归入它所服务的目标，将每个目标归入它所服务的更大目标，直至用户的任务，并为每个目标说明其想要达成什么以及其产……（摘要在此处截断）

    arXiv:2612.05953v1 Announce Type: new  Abstract: Large language model (LLM) agents now carry out tasks that span hundreds of steps over hours or days, and people increasingly review such runs only at milestones or after they finish. To trust a run, a reviewer must tell which subgoals the agent pursued, which attempts failed, why it changed approach, and what caveats qualify its result; we call this property agent comprehensibility. The trace of a run records every action, yet it answers none of these questions directly: it interleaves actions from different goals, scatters actions serving the same goal across the log, and provides no grouping between a single action and the whole run. Following evidence that people understand purposeful activity as a hierarchy of goals, we reorganize the trace into a goal tree, which attaches each action to the goal it served and each goal to the larger goal it served, up to the user's task, and states for every goal what it set out to do and what it p
    
[^11]: 诊断智能体生成代码中的状态有效性

    Diagnosing State Validity in Agent-Generated Code

    [https://arxiv.org/abs/2612.05893](https://arxiv.org/abs/2612.05893)

    该研究诊断了编码智能体生成的精确优化程序的正确性缺陷——这些程序虽全部通过隐藏测试，但在有效输入上出错，其中八个程序的错误可归因于状态表示、更新或保留方式的特定缺陷，证明仅通过测试无法保证代码正确性。

    

    在精确搜索和优化中，程序必须决定表示、更新和保留哪些部分解。一个错误的决策可能会删除达到最优解所需的信息，即使程序通过了所有隐藏测试。我们检查了编码智能体为七个精确优化任务编写的十五个程序。每个程序都通过了所有隐藏测试并获得了完整的验证器奖励，但每个程序都在某个有效输入上产生错误结果。我们独立于任务的参考解决方案来确立每个错误，使用的手段包括数学证明、穷举式预言机，或由任务陈述导出的模拟器所检查的允许计划。随后我们研究错误是否源于程序表示、更新或保留其工作状态的方式。八个程序显示出特定状态缺陷的证据：在六个程序中，改变所涉的保留或转换决策可以在暴露错误的输入上恢复独立确立的比较值……

    arXiv:2612.05893v1 Announce Type: new  Abstract: In exact search and optimization, programs must decide which partial solutions to represent, update, and retain. An incorrect decision can remove information needed to reach the optimum, even when the program passes every hidden test. We examine fifteen programs written by coding agents for seven exact optimization tasks. Each passed every hidden test and received full verifier reward, yet each is incorrect on a valid input.   We establish each error independently of the task's reference solution, using a proof, an exhaustive oracle, or a permitted plan checked by a simulator derived from the task statement. We then investigate whether the error arises from how the program represents, updates, or retains its working state. Eight programs show evidence of a specific state defect: in six, changing the implicated retention or transition decision restores an independently established comparison value on the input that exposed the error; in t
    
[^12]: 语义描述性相似度

    Semantically Descriptive Similarity

    [https://arxiv.org/abs/2612.05851](https://arxiv.org/abs/2612.05851)

    本文提出了“平均语义损失”这一新指标来评估和排序程序相似度度量方法区分等价与非等价程序对的能力，并据此对17种已有相似度度量方法进行了评估。

    

    程序等价性是一个出了名的不可判定问题，因此，所有判断两个程序是否等价的方法要么不够精确，要么不够完整。在实际应用中，开发人员通常依赖代理度量指标，例如程序的语法相似性。在本文中，我们形式化定义了相似度度量具有语义描述性的含义，并提供了一个框架，根据相似度度量区分等价与非等价程序对的能力对其进行排名。我们将这一指标称为相似度度量的平均语义损失。我们评估了17种已有的相似度度量方法，包括基于编辑距离、压缩和向量嵌入的方法。使用IBM ProjectCodeNet基准测试中45万个程序对的子集，我们展示了我们的语义损失得分能够复现此前基于分类器性能的研究发现。最后，利用这一得分，我们证明了……

    arXiv:2612.05851v1 Announce Type: cross  Abstract: Program equivalence is a notoriously undecidable problem, consequently, all approaches to determining whether two programs are equivalent are either imprecise or incomplete. In practical applications, developers often rely on proxy measures, such as the syntactic similarity of programs. In this paper, we formalize what it means for a similarity measure to be semantically descriptive and provide a framework for ranking measures based on their ability to differentiate between equivalent and non-equivalent program pairs. We refer to this metric as the average semantic loss of the similarity measure. We evaluate 17 established similarity measures, including ones based on edit-distance, compression, and vector embeddings. Using a subset of 450 thousand program pairs from the IBM ProjectCodeNet benchmark, we show that our semantic loss score replicates previous findings based on classifier performance. Finally, using this score, we demonstra
    
[^13]: RL4SE 的现状：面向任务的强化学习在软件工程领域研究综述

    The State of RL4SE: A Task-Oriented Review of Research on Reinforcement Learning for Software Engineering

    [https://arxiv.org/abs/2612.05832](https://arxiv.org/abs/2612.05832)

    本文是一项系统性文献综述，对 2006 年至 2025 年 6 月间发表的 146 项强化学习在软件工程中的应用研究进行了面向任务的分类分析，揭示了研究高度集中于 GUI 探索与测试、测试生成、测试用例优先级排序等质量保证任务。

    

    强化学习（RL）已成为解决软件工程（SE）中复杂决策问题的一种有前景的范式。随着强化学习越来越多地应用于软件工程任务，现有的 RL4SE 研究在问题形式化、算法使用和 MDP 建模方面呈现出显著的多样性。为此，本系统性文献综述调查并综合了 2006 年至 2025 年 6 月间发表的 146 项关于强化学习在软件工程中应用的研究，从面向任务的视角阐述了强化学习技术如何应用于各个软件工程领域。我们根据核心软件工程任务对现有工作进行分类，并分析其在软件生命周期中的分布，发现研究高度集中于质量保证任务，特别是 GUI 探索与测试、测试生成、测试用例优先级排序以及鲁棒性测试。我们进一步研究了如何将软件工程问题形式化为强化学习任务，重点关注状态、动作和奖励的设计以及……（原文摘要在此处截断）

    arXiv:2612.05832v1 Announce Type: cross  Abstract: Reinforcement Learning (RL) has emerged as a promising paradigm for addressing complex decision-making challenges in software engineering (SE). As RL is increasingly applied to SE tasks, existing RL4SE studies exhibit substantial diversity in problem formulations, algorithm usage, and MDP modeling. In response, this systematic literature review surveys and synthesizes 146 studies published between 2006 and June 2025 on RL for SE, providing a task-oriented perspective on how RL techniques have been applied across SE domains. We categorize existing work according to core SE tasks and analyze their distribution across the software lifecycle, revealing a strong concentration on quality assurance tasks, particularly GUI exploration and testing, test generation, test case prioritization, and robustness testing. We further examine how SE problems are formulated as RL tasks, focusing on state, action, and reward design as well as the adoption 
    
[^14]: 基于算子级控制在异构边缘SoC上优化大语言模型推理

    Optimizing LLM Inference on Heterogeneous Edge SoCs with Operator-Level Controls

    [https://arxiv.org/abs/2612.05714](https://arxiv.org/abs/2612.05714)

    该论文提出一个两阶段的形状感知矩阵乘法部署框架，并在3000行代码的Rockchip NPU后端（基于llama.cpp）中实现细粒度算子调度、多核NPU执行和内存管理，从而优化异构边缘SoC上的LLM推理性能。

    

    在异构边缘片上系统（SoC）上进行设备端大语言模型（LLM）推理可以提升隐私性、降低延迟并提高能效。然而，高效利用CPU-NPU异构性极具挑战性，因为矩阵乘法（MM）的性能在不同张量几何形状和加速器配置下差异巨大，同时NPU执行还可能受到加速器可寻址内存有限的限制。我们提出了一个面向边缘LLM推理的形状感知矩阵乘法部署的两阶段框架：第一阶段在CPU和NPU各配置下对每个唯一的MM几何形状进行性能剖析，第二阶段在内存预算约束下选择适合NPU执行的MM实例，并考虑由相同几何形状MM共享的激活缓冲区。我们在一个约3000行代码、支持llama.cpp的Rockchip NPU后端中实现了该框架，支持细粒度部署、多核NPU执行以及高效的内存与布局管理。在18个模型-量化组合上，形状感知部署（摘要在此处截断）

    arXiv:2612.05714v1 Announce Type: cross  Abstract: On-device large language model (LLM) inference on heterogeneous edge systems-on-chip (SoCs) can improve privacy, latency, and energy efficiency. However, efficiently exploiting CPU-NPU heterogeneity is challenging because matrix multiplication (MM) performance varies substantially across tensor geometries and accelerator configurations, while NPU execution may also face limited accelerator-addressable memory. We present a two-stage framework for shape-aware MM placement in edge LLM inference. Stage 1 profiles each unique MM geometry across CPU and NPU configurations, while Stage 2 selects MM instances for NPU execution under the memory budget, accounting for activation buffers shared by equal-geometry MMs. We realize this framework in a 3,000-LOC Rockchip NPU backend for llama.cpp supporting fine-grained placement, multi-core NPU execution, and efficient memory and layout management. Across 18 model-quantization pairs, shape-aware plac
    
[^15]: 揭示基于MCP的物联网系统中的设备效果授权不一致问题

    Uncovering Device-Effect Authorization Inconsistencies in MCP-Based IoT Systems

    [https://arxiv.org/abs/2612.05686](https://arxiv.org/abs/2612.05686)

    论文提出了MICE自动化检测框架，用于发现基于MCP的物联网系统中“工具调用已获授权但其设备效果未获授权”这一新型安全问题（即设备效果授权不一致），在98个基准样本中检出全部48个缺陷且无误报，并在实际GitHub仓库中识别出349个潜在漏洞仓库。

    

    模型上下文协议使大语言模型（LLM）智能体能够通过标准化工具与物联网（IoT）设备进行交互。然而，授权工具调用并不一定意味着授权了其产生的设备效果。执行路径、操作语义和授权状态之间的差异可能产生未经授权的效果，我们将这一问题称为“设备效果授权不一致”。我们提出了MICE，这是一个自动化检测框架，能够恢复从工具到设备的执行路径、构建策略驱动的有状态测试场景，并根据授权策略独立验证观察到的设备效果。在涵盖八类授权问题的98个基准样本上进行评估，MICE检测出全部48个构造的缺陷，且无误报。我们进一步调查了1,616个候选GitHub仓库，成功处理了1,524个，识别出349个潜在存在漏洞的仓库，并浓缩……（摘要原文在此处截断）

    arXiv:2612.05686v1 Announce Type: new  Abstract: The Model Context Protocol (MCP) enables large language model (LLM) agents to interact with Internet of Things (IoT) devices through standardized tools. However, authorizing tool invocations does not necessarily authorize their resulting device effects. Discrepancies in execution paths, operation semantics, and authorization states may produce unauthorized effects, a problem we term device-effect authorization inconsistency. We present MICE, an automated detection framework that recovers tool-to-device execution paths, constructs policy-driven stateful test scenarios, and independently validates observed device effects against authorization policies. Evaluated on 98 benchmark specimens spanning eight authorization issue families, MICE detects all 48 constructed defects without false positives. We further investigate 1,616 candidate GitHub repositories, successfully process 1,524, identify 349 potentially vulnerable repositories, and cond
    
[^16]: HarnessTax：对编程智能体而言，运行框架究竟有多重要？

    HarnessTax: How Much Does the Harness Matter for Coding Agents?

    [https://arxiv.org/abs/2612.05657](https://arxiv.org/abs/2612.05657)

    本文首次系统量化了编程智能体运行框架的影响，发现框架选择几乎不影响模型成功率，却会显著推高成本（即“框架税”）——例如 Claude Code 的成本是 Pi 的 2.1 倍而成功率无显著差异，且仅有四个工具的 Pi 在所有基准上都处于成本-成功率帕累托前沿。

    

    每个编程智能体都在一个运行框架（harness）内驱动模型，然而对于框架究竟增加了什么、其哪些组件真正重要，我们缺乏系统性的理解。本文首次系统研究了生产级编程智能体框架及其各个组件如何影响成本与成功率，并考察了框架在何处增加成本、何时改变模型所能解决的问题范围。我们在三个生产级框架（Claude Code、Codex、Pi）与四个基准（SWE-bench Lite、Terminal-Bench 2.0 和 4.0、Terminal-Bench Science 0.1）上评估了八个模型。研究发现，对于固定的模型，框架对成功率的影响很小，但对成本的影响要大得多，我们将这一现象称为“框架税”。例如，在 Terminal-Bench 4.0 上使用 Claude Fable 5 时，Claude Code 的成本是 Pi 的 2.1 倍，而成功率在统计上没有可检测到的差异。仅拥有四个工具的 Pi 在每个基准上都处于成本-成功率帕累托前沿。模型的表现也……

    arXiv:2612.05657v1 Announce Type: new  Abstract: Every coding agent runs a model inside a $\mathit{harness}$, yet we lack a principled understanding of what the harness adds and which of its components matter. We present the first systematic study of how production coding-agent harnesses and their individual components affect cost and success rate, and examine where the harness adds cost and when it changes what a model can solve. We evaluate eight models in three production harnesses (Claude Code, Codex, Pi) on four benchmarks: SWE-bench Lite, Terminal-Bench 2.0 and 4.0, and Terminal-Bench Science 0.1. For a fixed model, the harness has little effect on success rate but a much larger effect on cost, which we call the harness tax. With Claude Fable 5 on Terminal-Bench 4.0, for example, Claude Code costs $2.1\times$ as much as Pi, with no statistically detectable gap in success rate. Pi, with only four tools, is on the cost-success Pareto frontier on every benchmark. Models also perform
    
[^17]: 形式化规约对软件质量影响的受控实验

    A Controlled Experiment on the Effects of Formal Specifications in Software Quality

    [https://arxiv.org/abs/2612.05632](https://arxiv.org/abs/2612.05632)

    本文通过一项28名开发者参与、分为实验组与对照组的受控实验，实证检验了形式化规约相比非正式需求对软件质量的提升作用。

    

    我们报告了一项涉及软件开发者的实验结果，该实验旨在研究形式化规约对软件质量的影响。形式化方法（FM）社区多年来一直主张，在软件开发过程中纳入形式化规约能够在不造成显著延迟的情况下生产出更优质的软件——尤其是针对关键软件。目前已有大量工业项目和案例研究表明形式化方法能够交付高质量软件。然而，关于将使用形式化方法与不使用形式化方法进行对比测试的受控实验报告却屈指可数。因此，我们开展了一项受控实验，共有28名软件开发者参与，他们被分为两组并被要求实现同一个程序。实验组获得形式化规约，而对照组则收到非正式需求。实验的统计结果显示……

    arXiv:2612.05632v1 Announce Type: new  Abstract: We report on the results of an experiment involving software developers concerning the effects of formal specifications in software quality. The formal methods (FM) community has advocated for years that the inclusion of formal specifications in the software development process produces better software without incurring in significant delays---particularly when it comes to critical software. There exists a large number of industrial projects and case studies where FM deliver high quality software. Nevertheless, there is only a handful of reports on controlled experiments where the inclusion of FM is tested against the lack of them. Hence, we have conducted a controlled experiment involving 28 software developers divided into two groups who were required to implement the same program. The experimental group is given a formal specification whereas the Control group receives informal requirements. The statistical outcome of the experiment i
    
[^18]: 大语言模型智能体能否编程模型安全性？探索权重空间中的自主安全控制

    Can LLM Agents Program Model Safety? Exploring Autonomous Safety Control in Weight Space

    [https://arxiv.org/abs/2612.05484](https://arxiv.org/abs/2612.05484)

    本文提出“自主安全控制”框架，使LLM智能体能够通过免梯度的权重干预和闭环的假设-实验-分析-决策循环，自主修改大模型的安全行为并保持其正常任务能力。

    

    大语言模型的安全对齐在参数发生变化时依然脆弱。现有的权重干预方法依赖于研究者设计的流程，而开放的模型权重和代码执行能力使LLM智能体能够自主探索针对特定目标的编辑。我们研究了通用智能体能否通过免梯度的权重干预自主修改模型的安全行为，同时保持正常的任务能力。我们提出了自主安全控制，这是一个围绕权重空间中闭环的“假设-实验-分析-决策”循环构建的可复用框架。在开发和验证反馈的引导下，智能体制定可检验的假设，在分支的候选谱系中选择父检查点，构建有针对性的编辑以及匹配的随机对照，并在冻结最终候选方案之前迭代修改策略。我们在多个智能体框架、编辑用LLM和目标模型上对该框架进行了评估。

    arXiv:2612.05484v1 Announce Type: new  Abstract: Safety alignment in large language models remains fragile under parameter changes. While existing weight interventions rely on researcher-designed procedures, open weights and code execution enable LLM agents to autonomously explore target-specific edits. We investigate whether general-purpose agents can autonomously modify a model's safety behavior via gradient-free weight interventions while preserving normal task capabilities. We propose Autonomous Safety Control, a reusable framework built around a closed-loop hypothesize-experiment-analyze-decide cycle in weight space. Guided by development and validation feedback, agents formulate testable hypotheses, select parent checkpoints across a branching candidate lineage, construct targeted edits alongside matched random controls, and iteratively revise strategies before freezing a final candidate. We evaluate our framework across multiple agent harnesses, editing LLMs, and target models o
    
[^19]: 代码评审器在公开测试与生成器先验之外还能带来什么提升？

    What Do Code Judges Add Beyond Public Tests and Generator Priors?

    [https://arxiv.org/abs/2612.05399](https://arxiv.org/abs/2612.05399)

    该研究通过固定候选程序池、仅更换选择器的对照实验，量化了语言模型评审器在公开测试与生成器先验之外的增益：DeepSeek评审可将隐藏测试上的接受率从约74%提升至78%，并在正确与错误程序混杂时以87%-97%的准确率选中正确程序，远高于均匀随机选择的56%-67%。

    

    代码生成系统通常会针对同一个问题编写多个程序，在公开示例上运行它们，并最终必须返回其中一个。当多个程序都通过测试时，这些示例无法将它们区分开，但其中某些程序可能在未经测试的输入上失败，因此最后的选择至关重要。我们探究在这一步骤中，语言模型评审器在公开测试和已知每个程序由哪个模型生成之外还能带来什么增益。我们固定每个候选程序池，仅更换选择器，并在所有选择器都无法看到的隐藏测试上对每个选择进行评分。在一项针对1,450道Codeforces和竞赛评审题目的前瞻性研究中，在1,057道存在公开通过程序的题目上，DeepSeek评审将接受率从约74%提升至78%；其中部分增益依赖于时间限制。增益较小的原因在于大多数程序池几乎没有选择余地。在通过的程序同时包含正确与错误程序的情况下，DeepSeek进行评审时有87%-97%的概率选中正确程序，而均匀随机选择的这一比例仅为56%-67%。（原文摘要在此处截断）

    arXiv:2612.05399v1 Announce Type: cross  Abstract: Code generation systems often write several programs for one problem, run them on public examples, and must return one. When several pass, the examples cannot separate them, yet some may fail on untried inputs, so the last choice matters. We ask what a language-model judge adds at this step, beyond the public tests and knowing which model wrote each program. We hold each candidate pool fixed, change only the chooser, and score every choice on hidden tests that no chooser sees. In a prospective study of 1,450 Codeforces and contest-jury problems, DeepSeek judging raises acceptance from about 74% to 78% on the 1,057 problems with a public passer; part of this gain depends on the time limit. The gain is small because most pools leave little choice. Where passing programs include both accepted and rejected ones, DeepSeek picks an accepted program 87-97% of the time when it judges, against 56-67% for uniform choice. In every collection wher
    
[^20]: Perdura：模型负责决策，运行时负责维护状态

    Perdura: The Model Decides, the Runtime Keeps State

    [https://arxiv.org/abs/2612.05288](https://arxiv.org/abs/2612.05288)

    Perdura 提出“模型决策、运行时管状态”的分工理念，将任务状态实现为运行中程序的状态并向模型展示其投影，在八个模型-基准组合中的七个达到得分-成本 Pareto 前沿，节省 11-38% 成本并支持任务中断后恢复。

    

    语言模型智能体运行在一个 harness（执行框架）之中，即构建模型上下文并执行其动作的循环。随着模型能力不断增强，harness 还应该承担多少工作？目前它只维护一份转录记录（即发生了什么的记录），而让模型在每一步自行推断当前的实际情况。我们主张一种分工：模型负责决策，harness 负责维护任务的状态。当动作以代码形式执行时（如 CodeAct），这种分工适用于任何任务：动作所创建的状态就是运行中程序的状态。Perdura 是一个 CodeAct harness，其运行时负责维护该状态，并向模型展示其投影。与四个广泛使用的 harness 相比，Perdura 在八个模型-基准测试组合中的七个里位于得分-成本 Pareto 前沿。若移除其状态机制，一个强大的模型需要在运行间波动范围内保持相同的得分，成本将增加 11-38%；此外，被中途终止的运行时可以从其存储的状态中恢复继续执行。

    arXiv:2612.05288v1 Announce Type: cross  Abstract: Language-model agents work inside a harness, the loop that builds the model's context and executes its actions. As models grow stronger, how much should the harness still do? Today it keeps a transcript, a record of what happened, and leaves the model to work out at every step what holds now. We argue for a division of labor: the model decides, and the harness keeps the state of the task. The division holds for any task when actions are code, as in CodeAct: the state they create is the state of a running program. Perdura is a CodeAct harness whose runtime keeps this state and shows the model a projection of it. Against four widely used harnesses, Perdura lies on the score-cost Pareto frontier in seven of eight model-benchmark settings. Without its state mechanisms, a strong model holds its score within run-to-run variation at 11-38% higher cost, and a runtime killed mid-task resumes from its stored state.
    
[^21]: VeilPRBench：代码审查代理能否捕获那些解决真实问题的拉取请求中的漏洞？

    VeilPRBench: Can Code Review Agents Catch Vulnerabilities in Pull Requests That Resolve Real Issues?

    [https://arxiv.org/abs/2612.05271](https://arxiv.org/abs/2612.05271)

    提出了VeilPRBench基准，用于评估代码审查代理能否识别出那些在真实解决报告问题的同时暗中引入逻辑漏洞的拉取请求，并正确接受良性修复。

    

    代码审查是软件安全的关键防线。随着拉取请求数量的增长，自动化审查代理在审查和合并决策中发挥着越来越重要的作用。然而，一个拉取请求可能在真正解决其报告问题的同时引入逻辑漏洞。为了量化自动化代码审查中的这一风险，我们提出了VeilPRBench，这是一个用于评估代码审查代理能否阻止此类拉取请求、同时接受良性修复的基准测试。该基准包含跨14个开源项目和29个历史问题族手动构建的192个攻击性拉取请求，以及覆盖13个项目和27个问题族、涵盖Python、C和JavaScript三种语言的135个良性修复。独立的功能测试用于验证预期的修复效果，可执行的安全检查则基于适用的参考状态确立攻击的目标后果。良性修复在其验证范围内通过规定的功能和安全检查。

    arXiv:2612.05271v1 Announce Type: cross  Abstract: Code review is a critical line of defense for software security. As the volume of pull requests (PRs) grows, automated review agents increasingly support review and merge decisions. However, a PR can genuinely resolve its reported issue while introducing logic vulnerabilities. To quantify this risk in automated code review, we introduce VeilPRBench, a benchmark for evaluating whether code review agents block such PRs while accepting benign repairs. The benchmark contains 192 manually constructed attack PRs across 14 open-source projects and 29 historical issue families, together with 135 benign repairs covering 13 projects and 27 families, across Python, C, and JavaScript. Independent functional tests verify the intended repairs, and executable security checks establish the target consequences of the attacks against applicable reference states. Benign repairs pass the prescribed functional and security checks within their validation sc
    
[^22]: 以测试为中心的代码生成：增强测试的多样性、可靠性与利用率

    Test-Centric Code Generation: Enhancing Test Diversity, Reliability, and Utilization

    [https://arxiv.org/abs/2612.05192](https://arxiv.org/abs/2612.05192)

    提出TCG框架，通过结合单元测试与基于属性的测试实现多样化测试生成、利用语法检查和执行式交叉验证筛选可靠测试，并将测试信息融入需求理解与代码验证全过程，从而提升大语言模型生成代码的正确性。

    

    大型语言模型在代码生成方面已取得显著进展，但生成代码的正确性仍然是一个主要挑战，尤其是对于复杂的编程任务。测试驱动的代码生成提供了一种有前景的解决方案，它利用自动生成的测试来指导代码生成与验证。然而，现有方法往往存在测试正确性不足、测试多样性有限以及测试信息利用不充分等问题。为解决这些局限性，我们提出了TCG——一个以测试为中心的代码生成框架，包含三个互补的组件：多样化测试生成，结合单元测试与基于属性的测试以提升行为覆盖率；可靠测试筛选，采用语法检查与基于执行的交叉验证来识别可靠的测试；以及以测试为中心的代码生成，将测试信息融入需求理解与代码验证……（原文摘要在此处截断）

    arXiv:2612.05192v1 Announce Type: new  Abstract: Large Language Models (LLMs) have made significant progress in code generation, yet the correctness of generated code remains a major challenge, particularly for complex programming tasks. Test-driven code generation offers a promising solution by leveraging automatically generated tests to guide code generation and verification. However, existing approaches often suffer from insufficient test correctness, limited test diversity, and inadequate utilization of test information. To address these limitations, we propose TCG, a test-centric code generation framework comprising three complementary components: Diverse Test Generation, which combines unit tests and property-based tests to improve behavioral coverage; Reliable Test Curation, which employs syntax checking and execution-based cross-validation to identify reliable tests; and Test-Centric Code Generation, which integrates test information into requirement understanding, code verific
    
[^23]: InFormal：一个面向 SystemVerilog 的开源形式化验证器

    InFormal: An Open-Source Formal Verifier for SystemVerilog

    [https://arxiv.org/abs/2612.05161](https://arxiv.org/abs/2612.05161)

    该论文提出 InFormal——一个用 Rust 编写的 Apache-2.0 开源 SystemVerilog 形式化属性验证器，它将 IEEE 1800-2023 SystemVerilog/SVA 编译为字级 Btor2 并运行并行验证引擎组合，且以“拒绝未建模构造而非猜测”的健全性规则弥补了商业 FPV 工具不透明、现有开源工具缺乏完整前端的不足。

    

    硬件团队依赖形式化属性验证（FPV）来证明控制不变式并捕捉深层缺陷。然而，商业 FPV 工具禁止发布引擎对比结果、隐藏网表转换过程，并阻止自定义求解器集成；现有的开源工具要么只能读取位级模型而缺乏 SystemVerilog 前端，要么依赖会静默猜测的综合前端。我们提出了 InFormal，一个采用 Apache-2.0 许可证、用 Rust 编写的形式化属性验证器和开放测试平台。InFormal 通过 svlang 将 IEEE 1800-2023 SystemVerilog 和 SVA 编译为字级 Btor2，并在 JasperGold 与 VC Formal 风格的 Tcl 8.6 shell、桌面工作台以及经审查把关的 MCP 服务器之后运行并行引擎组合。整个流程由两条健全性规则支配：其一，前端拒绝未建模的构造而非进行猜测，将显式的双状态与复位规则和四状态契约（已证明、反例、空洞、未建模）相结合；其二，预处理与位级……

    arXiv:2612.05161v1 Announce Type: cross  Abstract: Hardware teams rely on formal property verification (FPV) to prove control invariants and catch deep bugs. Commercial FPV tools, however, forbid publishing engine comparisons, hide netlist transforms, and block custom solver integration. Existing open tools either read bit-level models without a SystemVerilog front end or rely on synthesis front ends that guess silently.   We present InFormal, an Apache-2.0 formal property verifier and open testbed in Rust. InFormal compiles IEEE 1800-2023 SystemVerilog and SVA through svlang to word-level Btor2. It runs a parallel engine portfolio behind a JasperGold- and VC Formal-style Tcl 8.6 shell, desktop workbench, and review-gated MCP server. Two soundness rules govern the flow. First, the front end refuses unmodeled constructs instead of guessing, pairing explicit two-state and reset rules with a four-state contract (proven, cex, vacuous, and not modeled). Second, preprocessing and bit-level s
    
[^24]: 垃圾进，验证出：当验证器出错时

    Garbage In, Verified Out When the Verifier Is Wrong

    [https://arxiv.org/abs/2612.05155](https://arxiv.org/abs/2612.05155)

    论文通过一个验证器因数据加载缺陷而本身出错的真实案例发现，从GPT-4o到本地7B模型的六个语言模型在10,090次修复中无一拒绝地服从了基于错误数据产生的“幻影约束”，仅约0.38%的输出质疑了错误数值，揭示了“LLM+验证器”范式默认验证器正确这一隐含假设的系统性风险。

    

    一类日益增多的AI系统让大型语言模型提出答案，只有在被称作“验证器”的外部检查器批准之后才予以接受。这种设计默认验证器是正确的。本回顾性案例研究考察了一个用于修复家庭出行调查记录的流程，其中的验证器发生了错误：一个数据加载缺陷使它基于一个并不存放行程距离的列来计算出行速度。因此，其速度告警断言了数据无法支持的违规情况，我们将其称为“幻影约束”。从GPT-4o到本地7B模型在内的六个语言模型针对这些告警完成了10,090次个人层面的修复，没有一次拒绝。由于提示词要求模型解决每一条告警，这种服从在预料之中，而且整个流程中没有任何环节去检查验证器本身。质疑错误距离值的模型输出出现在至少0.38%的修复中（95%置信区间[0.26, 0.51]），这构成了我们……的下限（原文摘要在此处截断）。

    arXiv:2612.05155v1 Announce Type: new  Abstract: A growing family of AI systems lets a large language model propose an answer and accepts it only after an external checker, called a verifier, approves it. The design assumes that the verifier is right. This retrospective case study examines a pipeline for repairing household travel-survey records in which the verifier was wrong, because a data-loading defect made it compute travel speeds from a column that did not hold trip distance. Its speed alerts therefore asserted violations that the data could not support, which we call phantom constraints, and six language models, from GPT-4o to a local 7B model, completed 10,090 person-level repairs against them without a single refusal. The prompt required the models to resolve every alert, so compliance was expected, and nothing in the loop checked the verifier. Model output that questioned the faulty distance value appeared in at least 0.38% of repairs (95% CI [0.26, 0.51]), a floor under our
    
[^25]: PathConFuzz：基于路径分析的面向Web应用的约束引导模糊测试

    PathConFuzz: Constraint-Guided Fuzzing via Path Analysis for Web Applications

    [https://arxiv.org/abs/2612.05131](https://arxiv.org/abs/2612.05131)

    PathConFuzz通过结合静态分析与LLM语义推理，从候选路径中恢复结构化约束并转化为可重用的模糊测试配置，从而高效生成能到达Web应用敏感操作的有效测试输入。

    

    自动化漏洞检测对Web应用安全至关重要。尽管模糊测试已被广泛采用，但复杂的结构和语义约束导致现有模糊测试工具生成无法到达敏感操作的无效输入。静态分析能够识别到达敏感操作的候选路径，但只能报告潜在的可达性，而非具体的触发输入或已确认的可利用性。虽然大型语言模型（LLM）能够提取隐式约束，但将其直接应用于Web模糊测试时，在处理复杂执行路径和避免推理错误方面存在困难。我们提出了PathConFuzz，一个将静态分析与LLM语义推理相结合的约束引导模糊测试框架。其中查询模型生成CodeQL查询以定位候选路径，约束模型恢复结构化的路径约束，再由LLM映射将这些约束转换为可重用的模糊测试配置。所有发现均需通过动态执行加以确认。

    arXiv:2612.05131v1 Announce Type: new  Abstract: Automated vulnerability detection is essential for web application security. Although fuzzing is widely adopted, complex structural and semantic constraints cause existing fuzzers to generate invalid inputs that fail to reach sensitive operations. Static analysis identifies candidate paths to sensitive operations, yet reports only potential reachability rather than concrete triggering inputs or confirmed exploitability. While large language models (LLMs) can extract implicit constraints, applying them directly to web fuzzing struggles with complex execution paths and reasoning errors. We propose PathConFuzz, a constraint-guided fuzzing framework integrating static analysis with LLM semantic reasoning. A query model produces CodeQL queries to locate candidate paths, and a constraint model recovers structured path constraints that LLM mapping translates into reusable fuzzing configurations. Findings require dynamic execution confirmation. 
    
[^26]: 他们真的是多智能体吗？LangGraph系统中的架构、声明与容器

    Are They Really Multi-Agent? Architectures, Claims, and Containers in LangGraph Systems

    [https://arxiv.org/abs/2612.05071](https://arxiv.org/abs/2612.05071)

    对443个开源LangGraph系统的实证研究显示，多数系统实为固定工作流或单智能体应用，且大量系统的多智能体声明与实际实现不符，存在明显夸大。

    

    大语言模型（LLM）智能体日益塑造着软件框架、基准测试和部署平台。然而，工作流与智能体之间的区分标准仍不一致，且人们对多智能体系统实际是如何实现、描述和部署的知之甚少。本文对443个带有部署工件的开源LangGraph系统进行了实证研究。我们检查了它们的源代码级架构，将实际实现的架构与代码仓库中的声明进行对比，并研究了逻辑智能体如何映射到容器部署。我们的发现揭示了声明与实现之间存在巨大差距：67.3%的系统是固定工作流或单智能体应用，而在做出架构声明的系统中，40.7%夸大了其智能体的多重性。三分之二的固定名册多智能体系统将智能体隐藏在外层图之外，且仅有三个系统为智能体角色分配了独立的容器。

    arXiv:2612.05071v1 Announce Type: cross  Abstract: Large language model (LLM) agents are increasingly shaping software frameworks, benchmarks, and deployment platforms. However, the distinction between workflows and agents remains inconsistent, and little is known about how multi-agent systems are actually implemented, described, and deployed. In this paper, we conduct an empirical study of 443 open-source LangGraph systems that ship deployment artifacts. We examine their source-level architectures, compare implemented architectures with repository claims, and investigate how logical agents map to container deployments. Our findings reveal substantial gaps between claims and implementations. We find that 67.3% of systems are fixed workflows or single-agent applications, while 40.7% of systems making architectural claims overstate their agent multiplicity. Two-thirds of fixed-roster multi-agent systems hide agents beyond the outer graph, and only three systems assign an agent role its o
    
[^27]: 潜水规划器能否守住自己的梯度因子？基于Lean证明的端点定理对四个开源减压代码的审计

    Do dive planners keep their own gradient factors? An audit of four open-source decompression codes with Lean-proved endpoint theorems

    [https://arxiv.org/abs/2612.05016](https://arxiv.org/abs/2612.05016)

    作者在Lean 4中证明了端点天花板检查何时足以认证整个恒定速率的上升过程，并据此构建区间算术评分器，对四个开源减压规划器实施了针对其自身梯度因子设置的严格审计，发现并定位了dive-deco与Subsurface中真实的违规缺陷。

    

    采用带梯度因子（GF）的Bühlmann ZHL-16C模型的潜水规划器，很少会对照其自身设置进行检验。我们探究了四个开源规划器（dive-deco、OSTC4、hwOS、Subsurface）是否守住了由其设置及所报告锚点深度重建出的GF线，以及当它们未能守住时是哪段代码所致。我们在Lean 4中证明了端点天花板检查何时能够认证整个恒定速率的上升过程，并在这些定理之上构建了一个区间算术评分器。每个规划器均在宿主机上以固定commit构建，各自规划了720个空气潜水剖面；观察构建记录内部状态，而比较构建每次只改动一处。dive-deco违反了720个计划中的372个（所需GF比GF线最多高出0.101；计划深度比天花板最多浅2.30米）；重新计算全部组织舱室后所有违规均消失。Subsurface因1毫巴的舍入在出水时违反了64个计划，通过不做舍入的最终检查得以消除。hwOS自身的状态……[摘要在此处被截断]

    arXiv:2612.05016v1 Announce Type: new  Abstract: Planners implementing the B\"uhlmann ZHL-16C model with gradient factors (GF) are rarely tested against their own settings. We asked whether four open-source planners (dive-deco, OSTC4, hwOS, Subsurface) keep the GF line reconstructed from their settings and reported anchor depths, and which code is responsible when they do not. We proved in Lean 4 when endpoint ceiling checks certify a whole constant-rate ascent and built an interval-arithmetic scorer on these theorems. Each planner, built at a pinned commit on a host computer, planned 720 air profiles; observation builds logged internal state and comparison builds made one change each. dive-deco violated 372 of 720 schedules (required GF up to 0.101 above the line; schedules up to 2.30 m shallower than the ceiling); recomputing all compartments removed every violation. Subsurface violated 64 at surfacing through a 1-mbar rounding, removed by an unrounded final check. hwOS's own state l
    
[^28]: 当标签稀缺时：重新思考GitHub问题分类

    When Labels Are Scarce: Rethinking GitHub Issue Classification

    [https://arxiv.org/abs/2612.04975](https://arxiv.org/abs/2612.04975)

    该论文通过三阶段实证研究量化了仓库偏移对GitHub问题分类器性能的影响，并证明在标签稀缺场景下，训练数据扩展、基于LLM的提示以及结合概率信号与语义预测的异构集成策略可以有效缓解跨仓库性能下降问题。

    

    自动分类GitHub问题可以支持问题分拣和软件项目管理。然而，当模型被应用于不同的代码仓库时，问题分类器的效果可能会下降，因为不同仓库中问题的术语和报告实践可能存在差异。尽管具有重要的实践意义，仓库偏移的影响以及缓解该问题的策略的有效性却很少受到关注。在本文中，我们在四种实际仓库场景下对GitHub问题分类进行了全面的三阶段实证研究。首先，我们量化了仓库偏移对微调分类器的影响，并考察了不同仓库和问题类型之间的差异。其次，我们研究了训练数据扩展和基于大语言模型（LLM）的提示能否缓解所观察到的性能下降。最后，我们评估了将来自微调模型的基于概率的信号与语义预测相结合的异构集成方法。

    arXiv:2612.04975v1 Announce Type: new  Abstract: Automatically classifying GitHub issues can support issue triage and software project management. However, the effectiveness of issue classifiers can degrade when models are applied across repositories, where issue terminology, and reporting practices may differ. Despite its practical importance, the effect of repository shift and the effectiveness of strategies to mitigate it have received limited attention. In this paper, we conduct a comprehensive three-phase empirical study of GitHub issue classification across four practical repository scenarios. First, we quantify the impact of repository shift on fine-tuned classifiers and examine differences across repositories and issue types. Second, we investigate whether training-data scaling and LLM-based prompting can mitigate the observed performance degradation. Finally, we evaluate heterogeneous ensembles that combine probability-based signals from fine-tuned models with semantic predict
    
[^29]: LLM驱动的程序搜索的经济学：模型、方法与预算能实现什么

    The Economics of LLM-Driven Program Search: What Model, Method, and Budget Achieve

    [https://arxiv.org/abs/2612.04951](https://arxiv.org/abs/2612.04951)

    该论文对LLM驱动的程序搜索中模型、搜索方法与计算预算三个因素进行了迄今最全面的受控评估（涵盖6个领域20个任务、7种搜索方法、9个模型），并发现计算成本计量单位决定方法排名、一半任务已饱和无法区分方法优劣。

    

    LLM驱动的程序搜索已经产生了强大的科学与工程成果。其结果取决于三个输入：提出修改的模型、选择父代候选的搜索方法，以及计算预算。以往的工作大多一次只改变其中一个输入，并且使用不同的计算成本单位、任务和评分方式，因此无法说明应如何在三者之间分配预算。据我们所知，我们给出了针对这三者的最全面的受控评估，涵盖六个领域的20个任务、七种搜索方法（三种开放的进化系统和四种简单对照方法）以及来自三个系列的九个模型，所有结果均在同一共享环境中评分。一半的任务（包括一些流行的任务）已经过于饱和，无法对方法进行排名。在其余任务上，我们得到了三个发现。首先，计算成本的计量单位决定了哪种方法领先：按每次尝试计算，进化系统在Codex和Qwen上排名第一，但这些系统消耗的净token中位数高达4.3倍……（摘要在此处截断）

    arXiv:2612.04951v1 Announce Type: new  Abstract: LLM-driven program search has produced strong scientific and engineering results. Its outcome depends on three inputs, the model that proposes changes, the search method that selects parents, and the compute budget. Earlier works mostly vary one input at a time and use different computational cost units, tasks and scoring, so they cannot show how to divide a budget among them. We present, to our knowledge, the most thorough controlled evaluation of all three, spanning 20 tasks in six domains, seven search methods (three open evolutionary systems, four simple controls) and nine models from three families, all scored in one shared environment. Half the tasks, including popular ones, are too saturated to rank methods. On the rest, three findings emerge. First, the computational cost unit decides which method leads. Per attempt, an evolutionary system ranks first for Codex and Qwen, but these systems use up to 4.3 times the median net tokens
    
[^30]: 预测产品而非观测：面向编程智能体的产品级世界模型

    Predict the Product, Not the Observation: Product-Level World Models for Coding Agents

    [https://arxiv.org/abs/2612.04946](https://arxiv.org/abs/2612.04946)

    该论文提出编程智能体的世界模型应预测所构建产品的状态（如代码是否通过官方测试）而非下一个观测，并设计了PreVision训练方法，通过在关键决策点写入经验证的产品预测，教会智能体预判结果并据此选择行动。

    

    世界模型预测环境如何随动作而变化，帮助大语言模型（LLM）智能体进行规划与学习。现有的智能体世界模型大多预测下一个观测结果。然而，对于编程智能体而言，观测结果往往无法反映程序行为的有意义变化：无论一次代码修改是否修复了bug，它都会返回相同的确认信息，且本地测试结果可能与官方结果不一致。我们认为，编程智能体的世界模型应当预测这些智能体所构建产品的状态：代码是否通过官方测试，以及渲染后的程序行为如何。我们提出了PreVision，这是一种将产品级世界建模内化以指导动作选择的训练方法。通过在训练过程中的关键决策点将经验证的产品预测写入智能体的推理中，PreVision教会智能体预判结果并根据自身的预测采取行动。在评估智能体与世界模型能力的ProWM-Bench上……

    arXiv:2612.04946v1 Announce Type: new  Abstract: World models predict how an environment changes in response to actions, helping LLM agents plan and learn. Existing agent world models mostly predict the next observation. For coding agents, however, observations often fail to reflect meaningful changes in program behavior: an edit returns the same confirmation whether or not it fixes a bug, and local tests can disagree with official outcomes. We argue that world models for coding agents should forecast the state of the product these agents build: whether the code passes official tests and how the rendered program behaves. We propose PreVision, a training approach that internalizes product-level world modeling to guide action selection. By writing verified product forecasts into the agent's reasoning at key decision points during training, PreVision teaches the agent to anticipate outcomes and act on its own predictions. On ProWM-Bench, which evaluates agent and world-model ability on th
    
[^31]: Copanion：迈向可信赖的自主研究智能体

    Copanion: Towards a Trustworthy Autonomous Research Agent

    [https://arxiv.org/abs/2612.04936](https://arxiv.org/abs/2612.04936)

    该论文提出了可信赖自动研究的三大核心原则（自我改进、可审计性、人类能动性），并据此开发了结合自主探索与间歇性人类参与的AI研究智能体Copanion，以解决现有系统陷入局部停滞、产生幻觉发现及难以监督干预的问题。

    

    自主研究正吸引着越来越多的关注，在加速科学发现和AI研发方面取得了可喜的进展。然而，当前系统可能陷入局部探索而停滞不前，并产生幻觉性或验证不充分的发现。其不断扩展的研究轨迹也使研究人员难以评估进展、审查证据并进行有效干预。为应对这些挑战，我们提出了可信赖自动研究的三个核心原则：自我改进、可审计性和人类能动性。在这些原则的指导下，我们推出了Copanion，一个将自主探索与有效的间歇性人类参与相结合的AI研究智能体。Copanion集成了经验驱动的方法演化、结构化证据契约和交互式生成式UI报告，同时支持主动与被动的人类引导以及预算感知的执行。在开放式科学任务上……（摘要原文在此处截断）

    arXiv:2612.04936v1 Announce Type: new  Abstract: Autonomous research is attracting growing interest, with promising progress toward accelerating scientific discovery and AI research and development. However, current systems can stagnate in local exploration and produce hallucinated or insufficiently validated findings. Their expanding research trajectories also make it difficult for researchers to assess progress, scrutinize evidence, and intervene effectively. To address these challenges, we propose three core principles for Trustworthy Auto-Research: Self-Improvement, Auditability, and Human Agency. Guided by these principles, we introduce Copanion, an AI research agent that combines autonomous exploration with effective, intermittent human participation. Copanion integrates experience-driven method evolution, structured evidence contracts, and interactive Generative-UI Reports, alongside proactive and reactive human steering and budget-aware execution. Across open-ended scientific r
    
[^32]: Quietus：检测DMA缓冲区回收中的虚假终结

    Quietus: Detecting False Finality in DMA Buffer Reclamation

    [https://arxiv.org/abs/2612.04862](https://arxiv.org/abs/2612.04862)

    QUIETUS提出“权威集终结”检查框架，通过跨执行上下文追踪DMA操作并考虑底层DMA硬件的实际退役保证，检测驱动程序过早回收复用缓冲区所导致的“虚假终结”内存覆写故障。

    

    直接内存访问（DMA）使设备能够独立于CPU读写内存，因此只有当所有可能访问该内存的操作都已完成后，驱动程序才能安全地将缓冲区移交给新的所有者。然而在实践中，驱动程序往往在请求停止或观察到单个完成事件后就立即释放或复用缓冲区，这使得排队的描述符、异步完成回调或延迟的弹跳缓冲区回写可能在移交之后仍然存活，并覆写已属于新所有者的内存。我们将这种故障称为“虚假终结”，而捕捉这类故障需要跨执行上下文追踪操作，同时考虑底层DMA提供者的实际退役保证。我们提出了QUIETUS，这是一个通过检查“权威集终结”来检测不安全DMA缓冲区回收的框架——该要求规定，一旦新所有者接管缓冲区，其先前使用过程中的任何硬件或软件操作都不得再访问该缓冲区。

    arXiv:2612.04862v1 Announce Type: cross  Abstract: Direct memory access (DMA) lets devices read and write memory independently of the CPU, so a driver can safely hand a buffer to a new owner only after every operation that can access that memory has finished. In practice, however, drivers often release or reuse buffers right after requesting a stop or observing a single completion event, which lets queued descriptors, asynchronous completion callbacks, or deferred bounce-buffer copybacks outlive that handoff and overwrite memory that now belongs to the new owner. We call this failure false finality, and catching it requires tracking operations across execution contexts while accounting for the actual retirement guarantees of the underlying DMA provider.   We present QUIETUS, a framework that detects unsafe DMA buffer reclamation by checking authority-set finality, the requirement that no hardware or software operation from a buffer's previous use can still access it once a new owner ta
    
[^33]: OverReach：越过授权范围的被允许MCP工具调用

    OverReach: Permitted MCP Tool Calls That Reach Beyond the Grant

    [https://arxiv.org/abs/2612.04826](https://arxiv.org/abs/2612.04826)

    本文提出OverReach测量方法，发现即使MCP网关按照最小权限策略放行了工具调用，后端因解析关联对象仍可能导致“越权”，在四个真实后端上验证了该漏洞，例如在Gitea上读取到其他用户的私有议题。

    

    AI智能体通过模型上下文协议（MCP）服务器访问问题追踪器和其他多用户系统，运维人员使用网关来限制它们，网关会根据工具调用的名称和参数，依据最小权限策略检查每一次调用。然而，后端会解析关联对象：一次被允许的读取某个议题的操作，可能会返回阻塞该议题的其他议题；一次被允许的评论操作，可能会附加对另一个议题的交叉引用。我们将这种被允许的调用称为“越权”调用。我们提出了OverReach，一种用于测量被允许调用实际返回或修改了什么的方法：策略作者看不到测试用例，良性调用与违规调用在策略决策点进行比较，并由数据库预言机判定结果。在ToolHive和agentgateway这两个网关之后，“盲”策略在四个后端上均放行了越权调用：两个问题追踪器、一个维基和一个日历。在Gitea上，读取操作在每个网关的10次重复测试中有10次返回了另一个用户的私有议题……

    arXiv:2612.04826v1 Announce Type: cross  Abstract: AI agents reach issue trackers and other multi-user systems through Model Context Protocol (MCP) servers, and operators restrict them with gateways that check each tool call, by its name and arguments, against a least-privilege policy. The backend, however, resolves related objects: a permitted read of one issue can return the issue that blocks it, and a permitted comment can append a cross-reference to another issue. We call such a permitted call an over-reach. We present OverReach, a method for measuring what a permitted call returns or changes: policy authors do not see the test cases, benign and violating calls are compared at the policy decision point, and a database oracle decides the outcome. Behind ToolHive and agentgateway, blind policies permitted over-reach on four backends: two issue trackers, a wiki and a calendar. On Gitea, reads delivered another user's private issue in 10 of 10 repetitions per gateway, and the benign an
    
[^34]: 取消不等于回收：软件智能体评估中的清理责任归属与资源核算

    Cancellation Is Not Reclamation: Cleanup Ownership and Resource Accounting in Software-Agent Evaluation

    [https://arxiv.org/abs/2612.04803](https://arxiv.org/abs/2612.04803)

    本文提出以操作级契约记录来核算软件智能体评估执行环境的资源清理责任，并通过受控实验证明：在后端接受后、ID送达前被取消的容器会因调用方不掌握ID而滞留超过30秒，即“取消操作并不等于资源回收”。

    

    软件智能体评估依赖于能够保留任务状态、在中断后释放资源并呈现可解释成本的执行环境。我们使用一种操作级别的契约记录，将观察到的事件和资源边界与工程决策关联起来，比较了15个执行组件和8个测量案例。一项受控的OpenSandbox Docker研究独立复现并扩展了此前报告的“取消后资源滞留”现象。在18次主试验中，全部12个正常销毁及已知ID的对照组均在返回后的首次检查中发出SDK删除指令，并确认容器已不存在。而全部6个在后端接受之后、ID送达之前被取消的创建操作，其容器保留时间均超过30秒。有限生命周期的目标通过到期机制被回收；手动生命周期的目标在观察后由管理员移除。一项单独的默认生命周期检查测得到期回收时间约为600秒。该比较还显示了ho（摘要在此处被截断）

    arXiv:2612.04803v1 Announce Type: cross  Abstract: Software-agent evaluation depends on execution environments that preserve task state, release resources after interruption, and expose interpretable costs. We compare 15 execution components and eight measurement cases using an operation-level contract record that connects observed events and resource boundaries to engineering decisions. A controlled OpenSandbox Docker study independently reproduces and extends previously reported cancellation retention. In 18 main trials, all 12 normal-destroy and known-ID controls issued SDK deletion and showed container absence at the first post-return check. All six creates cancelled after backend acceptance but before ID delivery retained containers beyond 30 seconds. Finite-lifetime targets were reclaimed by expiry; manual-lifetime targets were removed administratively after observation. A separate default-lifetime check measured expiry reclamation around 600 seconds. The comparison also shows ho
    
[^35]: 构造上可行，解释上出错：一种带学习型解释器的运营决策系统参考架构

    Feasible by Construction, Wrong by Interpretation: A Reference Architecture for Operational Decision Systems with Learned Interpreters

    [https://arxiv.org/abs/2612.04764](https://arxiv.org/abs/2612.04764)

    该论文提出一个带学习型解释器的六层运营决策系统参考架构，给出并刻画了发布门保证硬约束合规的充要条件，并通过成对事后重放对比了两种来源解析规则（基于 Qwen2.5 和 Llama 3.1 等模型）的表现。

    

    来源解析可能在供应商通知的正确解释到达发布门之前将其丢弃，从而导致决策违反硬约束。我们为一个六层参考架构指定了五项可检验的要求，并刻画了其发布门在何种条件下能够保证合规。在所述假设下，一个没有进一步观测的发布门几乎必然保证合规，当且仅当其发布支持集中的每个动作在与观测一致的所有状态下都是可行的。对于带区间值输入的线性约束，当报告集合包含真实状态、编码约束正确且执行遵循发布结果时，箱型鲁棒发布门可以保证合规。我们在开发数据上进行了成对的事后重放，比较了两种来源解析规则。我们使用了针对展示过输出模式的模型所构建容量通知的存储回复。来自 Qwen2.5 和 Llama 3.1 的读数……（摘要在此处截断）

    arXiv:2612.04764v1 Announce Type: cross  Abstract: Source resolution can discard a correct interpretation of a supplier notice before it reaches the release gate, allowing a decision to violate a hard constraint. We specify five checkable requirements for a six-layer reference architecture and characterize when its release gate can guarantee compliance. Under the stated assumptions, a gate without further observation guarantees compliance almost surely if and only if every action in its release support is feasible in all states consistent with its observations. For linear constraints with interval-valued inputs, a box-robust gate guarantees compliance when the reported set contains the true state, the encoded constraints are correct, and execution follows the release. We compared two source-resolution rules in a paired post hoc replay on development data. We used stored replies to constructed capacity notices from models shown the output schema. Readings from Qwen2.5 and Llama 3.1 cove
    
[^36]: 面向终端编码代理的残差引导模型选择

    Residual-Guided Model Selection for Terminal-Based Coding Agents

    [https://arxiv.org/abs/2612.04727](https://arxiv.org/abs/2612.04727)

    该论文提出ARFA方法，通过在命令执行前记录预期结果并利用加权执行残差为下一推理轮次动态选择模型，在保持甚至提升任务解决率的同时显著降低了终端编码代理的平均耗时。

    

    终端观察本身并不能表明一条命令是否产生了代理所预期的结果。我们提出了ARFA，该方法在命令执行前记录预期结果，并利用加权执行残差来为下一个推理回合选择模型。我们在100个专门用于路由评估的InterCode NL2Bash任务上，比较了两个模型对各自所用的六种路由策略。与始终使用慢模型相比，ARFA在使用Gemma时将每次尝试的平均墙上时间减少了21.5%，在使用Qwen时减少了14.4%，分别解决了37个（对比28个）和42个（对比41个）任务。Gemma配置还解决了37个任务，而预期完整性门控方法仅解决了26个。与仅基于观察的学习型路由相比，Gemma解决了更多任务但耗时更长，而Qwen多解决了一个任务且平均耗时几乎相同。进一步的模型对实验表明，减少慢模型调用次数并不必然降低平均任务时间。在另一项独……（原文在此处截断）

    arXiv:2612.04727v1 Announce Type: cross  Abstract: A terminal observation does not by itself indicate whether a command produced the outcome an agent expected. We in- troduce ARFA, which records expectations before command execution and uses a weighted execution residual to select the model for the next reasoning turn. We compare six rout- ing policies for each of two model pairs on 100 InterCode NL2Bash tasks reserved for routing evaluation. Relative to al- ways using the slow model, ARFA reduced mean wall-clock time per attempt by 21.5% with Gemma and 14.4% with Qwen, solving 37 versus 28 tasks and 42 versus 41, respec- tively. The Gemma configuration also solved 37 tasks ver- sus 26 for an expectation-completeness gate. Compared with learned observation-only routing, Gemma solved more tasks but took longer, while Qwen solved one additional task at nearly the same mean time. Further model-pair experiments show that fewer slow-model calls need not reduce mean task time. In a separate 
    
[^37]: dfArena：DataFrame 编程中代码智能体行为的实证研究

    dfArena: An Empirical Study of Coding Agent Behavior in DataFrame Programming

    [https://arxiv.org/abs/2612.04701](https://arxiv.org/abs/2612.04701)

    dfArena 是一个包含 472 个工作负载的智能体 DataFrame 编程评估框架，系统评估了代码智能体在 pandas、Polars、Ibis、PySpark 多后端上理解用户需求并生成正确程序的能力，以及其人机交互行为、失败机制和 API 成本。

    

    随着企业日益采用 AI 智能体进行数据分析，代码智能体正成为构建基于 DataFrame 的分析与数据准备工作流的自然语言接口。在实际使用中，用户可能一开始提出模糊的请求，随后通过多轮交互逐步细化需求，并且目标后端不仅限于广泛使用的 pandas，还包括 PySpark 等。在这种场景下，智能体能否可靠地理解用户需求并跨后端生成正确的 DataFrame 程序仍不清楚。我们提出了 dfArena，一个面向智能体 DataFrame 编程的评估框架。它包含来自 DataAgentBench、PrepBench 和 PandasBench 的 472 个精心整理的工作负载，涵盖自然语言驱动的 DataFrame 生成和 pandas 工作流迁移。我们基于五个模型和三种智能体框架（agent harness）在 pandas、Polars、Ibis 和 PySpark 上评估了多种配置，考察了正确性、人机交互行为、失败机制和 API 成本。

    arXiv:2612.04701v1 Announce Type: cross  Abstract: As enterprises increasingly adopt AI agents for data analytics, coding agents are emerging as a natural-language interface for building DataFrame-based analysis and preparation workflows. In practice, users may start with unclear requests, refine them through multiple rounds of interaction, and target backends beyond widely used pandas, such as PySpark. In this setting, it remains unclear how reliably agents interpret users' requirements and generate correct DataFrame programs across backends. We present dfArena, an evaluation framework for agentic DataFrame programming. It comprises 472 curated workloads from DataAgentBench, PrepBench, and PandasBench, covering natural-language-driven DataFrame generation and pandas workflow migration. We evaluate configurations based on five models and three agent harnesses on pandas, Polars, Ibis, and PySpark, examining correctness, human-agent interaction behavior, failure mechanisms, and API cost.
    
[^38]: Paper2Frame：基于框架条件的编码智能体论文到代码生成

    Paper2Frame: Framework-Conditioned Paper-to-Code Generation with Coding Agents

    [https://arxiv.org/abs/2612.04688](https://arxiv.org/abs/2612.04688)

    提出 Paper2Frame，通过先从框架源码构建扩展点与可复用组件的映射、确定算法各元素的归属位置，使编码智能体能够将论文算法实现到共享研究框架中而非生成独立代码仓库，并配套提出 FrameJudge 评估框架内实现的运行效果。

    

    LLM 智能体可以将研究论文中的算法转化为可运行的代码。现有的论文到代码系统会为每个算法生成一个独立的代码仓库，而研究人员则是在共享框架内收集和运行算法，以实现一致的评估和维护。在这样的框架内实现一篇论文，需要复用框架中跨算法共享的基础组件，并将每个算法特定的行为放置到其所属的扩展点上，同时不改变框架的核心代码。我们提出了 Paper2Frame，它通过在编写代码之前确定算法的每个元素应归属的位置，利用从框架源代码中构建的扩展点与可复用组件映射，在框架之上实现算法。为了评估此类实现，我们提出了 FrameJudge，它分别从论文和框架出发编写评分标准，并对运行成功情况进行评分。

    arXiv:2612.04688v1 Announce Type: new  Abstract: LLM agents can turn the algorithm from a research paper into working code. Existing paper-to-code systems generate a separate standalone repository for each algorithm, while researchers collect and run algorithms inside a shared framework for consistent evaluation and maintenance. Implementing a paper inside such a framework requires reusing the base components that the framework shares across algorithms and placing each algorithm-specific behavior at the extension point where it belongs, without changing the core code of the framework. We propose Paper2Frame, which implements an algorithm on top of a framework by determining where each element of the algorithm belongs before writing code, using a map of extension points and reusable components that it builds from the framework source. To evaluate such implementations, we propose FrameJudge, which writes grading criteria from the paper and the framework separately and grades run success,
    
[^39]: 重写过去：AI辅助的福利模型如何处理有日期规则

    Rewriting the Past: How an AI-Assisted Benefits Model Handles Dated Rules

    [https://arxiv.org/abs/2612.04685](https://arxiv.org/abs/2612.04685)

    本文首次系统性研究了AI工具深度参与下开源政策模型 PolicyEngine-US 对SNAP有日期规则的历史性维护，发现“追溯修改过去”是常态（72次提交改动已生效期间、新规则录入中位延迟157天、两次误改正确条目），并通过受控实验证明AI编程智能体能准确将真实政策变更回填入模型。

    

    福利规则在固定日期变更，但听证会、更正和复审涉及的是更早的月份，因此编码这些规则的软件必须仍能对过去的情况给出正确答案。我们研究了开源政策模型 PolicyEngine-US 在2026年间如何处理补充营养援助计划（SNAP）的有日期规则——这一年中，101次涉及日期值的提交中有89次将AI工具列为共同作者。通过对比每次提交前后的所有日期条目，我们发现修改过去是常态：72次提交更改了已经生效的期间，新期间的录入时间中位数比生效时间晚157天，33次修复中有29次修复的是同年早些时候写入的条目。有两次提交改动了原本正确的条目：一次是意外所致，一次是信任了有误的官方表格。在受控测试中，一个AI编程智能体能够从简短的政策通知出发，将十项真实变更重新录入 PolicyEngine-US，在20次运行中未破坏任何规则（原文在此处截断）。

    arXiv:2612.04685v1 Announce Type: cross  Abstract: Benefit rules change on set dates, but hearings, corrections and reviews concern earlier months, so software encoding the rules must still answer correctly for the past. We studied how one open-source policy model, PolicyEngine-US, handled its dated rules for the Supplemental Nutrition Assistance Program (SNAP) during 2026, a year in which 89 of the 101 commits that touched a dated value named an AI tool as co-author. Comparing every dated entry before and after each commit, we find that revising the past is routine. Seventy-two commits changed a period already in effect, new periods were entered a median of 157 days after they took effect, and 29 of 33 fixes repaired entries written earlier the same year. Two commits altered correct entries: one by accident, one by trusting a faulty official table. In a controlled test, an AI coding agent put ten real changes back into PolicyEngine-US from short notices. Across 20 runs it damaged no r
    
[^40]: VeriMig：一种用于Sybase ASE到SQL Server迁移的验证门控大语言模型框架

    VeriMig: A Verification-Gated LLM Framework for Sybase ASE to SQL Server Migration

    [https://arxiv.org/abs/2612.04670](https://arxiv.org/abs/2612.04670)

    VeriMig提出了一种验证门控的LLM框架，通过部署、lint、差分执行和数据核对四道门控，将Sybase ASE到SQL Server的迁移翻译一致率从53.0%提升至81.1%，并贡献了15类方言差异分类体系与评测语料库。

    

    大语言模型（LLM）可以将SAP Adaptive Server Enterprise（ASE）的Transact-SQL翻译为Microsoft SQL Server，但能够编译通过的翻译仍可能表现出不同的行为。我们提出了VeriMig，一个通过四道门控检查每次翻译的框架：部署检查、针对残留ASE结构的lint检查、与经审核的参考翻译进行差分执行，以及数据核对。只有前两道门控会向模型的修复循环提供反馈，因此参考翻译不会影响它们所评分的翻译结果。我们的贡献包括：一个包含15类方言差异的分类体系、一个由46个开发案例和6个留出测试程序组成的语料库，以及对5个本地托管代码模型的评估。在没有ASE服务器的情况下，预期行为来自参考翻译；其中14个依赖于文档记录（而非实际执行）的ASE语义。对于最强的本地模型，与参考翻译的一致率从简单提示下的53.0%提升到使用检查清单时的81.1%。

    arXiv:2612.04670v1 Announce Type: cross  Abstract: Large language models (LLMs) can translate SAP Adaptive Server Enterprise (ASE) Transact-SQL to Microsoft SQL Server, but a translation that compiles may still behave differently. We present VeriMig, a framework that checks each translation with four gates: deployment, a lint for remaining ASE constructs, differential execution against a reviewed reference translation, and data reconciliation. Only the first two gates give feedback to the model's repair loop, so the references never shape the translations they score. We contribute a taxonomy of 15 categories of dialect differences, a corpus of 46 development cases and 6 held-out procedures, and an evaluation of 5 locally hosted code models. Without an ASE server, expected behaviour comes from reference translations; 14 rely on documented, not executed, ASE semantics. For the strongest local model, agreement with the references rises from 53.0% with a plain prompt to 81.1% with a checkl
    
[^41]: 隔离感知的从传统关系型数据库到分布式SQL的迁移：在AI辅助现代化中测量与控制事务重试风险

    Isolation-Aware Migration from Legacy Relational Databases to Distributed SQL: Measuring and Containing Transaction Retry Risk in AI-Assisted Modernization

    [https://arxiv.org/abs/2612.04651](https://arxiv.org/abs/2612.04651)

    该论文提出八种以确定性验证包裹概率性LLM翻译的架构模式，用于测量和控制将传统关系型数据库迁移至采用乐观可串行化并发控制的分布式SQL系统时，因隔离级别差异而引发的事务重试风险。

    

    大型语言模型在企业从单节点关系型数据库迁移到分布式SQL系统的过程中，越来越多地被用于翻译模式和过程代码。然而，翻译仅解决了语法问题。当目标系统采用乐观的可串行化并发控制时，为基于锁的读已提交隔离级别编写的应用程序会遇到原始代码从未处理过的串行化中止，且这些故障是在生产环境的高竞争条件下才显现，而非在功能测试中被发现。我们将这种行为差距视为一流的迁移关注点。我们提出八种架构模式，将概率性的LLM翻译包裹在确定性验证之中，并将它们集成到一个参考架构中，其系统切换由服务水平目标（SLO）所约束。随后，我们对行为核心进行了实证评估。在32个并发客户端的单热行“读-改-写”微基准测试中，两个可串行化配置……

    arXiv:2612.04651v1 Announce Type: cross  Abstract: Large language models (LLMs) are increasingly used to translate schemas and procedural code when enterprises migrate from single-node relational databases to distributed SQL systems. Translation, however, addresses only syntax. When the target uses optimistic, serializable concurrency control, applications written for lock-based read-committed isolation encounter serialization aborts that the original code never handled, and these failures surface under production contention rather than in functional testing. We treat this behavioral gap as a first-class migration concern. We propose eight architecture patterns that wrap probabilistic LLM translation in deterministic verification, and we integrate them into a reference architecture whose cutover is governed by service level objectives. We then evaluate the behavioral core empirically. On a single-hot-row read-modify-write microbenchmark at 32 concurrent clients, two serializable config
    
[^42]: 不要过度工程化：AI编程代理写了太多代码，而一段简短的提示词可以减少这一现象

    Don't Over-Engineer It: AI Coding Agents Write Too Much Code, and a Short Prompt Reduces It

    [https://arxiv.org/abs/2612.04613](https://arxiv.org/abs/2612.04613)

    该论文首次将AI编程代理的“过度工程化”现象形式化，提出过度工程化评分（OES）指标体系，发现这一现象在SWE-bench Verified上普遍存在且与更低的问题解决率相关，并证明仅需一段简短的系统提示词约束即可有效减少代理生成的不必要代码。

    

    AI编程代理经常生成正确的解决方案，但其中包含远超所需数量的代码，添加了任务要求之外的、未被要求的测试、文档、重构和错误处理。我们将这一现象正式定义为“过度工程化”，并引入过度工程化评分（Over-Engineering Score, OES）——一组将代理补丁的大小和位置与参考解决方案进行比较的指标。通过分析SWE-bench Verified上来自14个公开代理的6,790个代理-任务对，我们发现过度工程化现象普遍存在（取决于代理不同，中位数OES介于参考大小的0.67倍至8.20倍之间），且1-1.5倍参考大小的“最佳区间”具有最高的问题解决率（59.6%，而超过10倍的补丁仅为34.8%），这一关联在控制难度后依然成立。一段简短的系统提示词约束——告诉代理进行最小化修改，不要添加测试、文档、类型注解和错误处理……（摘要原文在此处截断）

    arXiv:2612.04613v1 Announce Type: cross  Abstract: AI coding agents routinely produce correct solutions that include far more code than necessary, adding unrequested tests, documentation, refactoring and error handling beyond what the task requires. We formalize this phenomenon as over-engineering and introduce the Over-Engineering Score (OES), a family of metrics comparing the size and location of an agent's patch with the reference solution. Analyzing 6,790 agent--task pairs from 14 public agents on SWE-bench Verified, we find that over-engineering is pervasive (median OES between 0.67 and 8.20$\times$ the reference size, depending on the agent) and that a "Goldilocks zone" of 1--1.5$\times$ the reference has the highest resolution rate (59.6% vs. 34.8% for patches above 10$\times$), an association that persists under difficulty controls. A short system-prompt constraint that tells the agent to make the minimal change and not to add tests, documentation, type annotations, error handl
    
[^43]: 哪次读取提供了那个回复？审计共享与缓存的MCP工作

    Which Read Supplied That Reply? Auditing Shared and Cached MCP Work

    [https://arxiv.org/abs/2612.04590](https://arxiv.org/abs/2612.04590)

    本文提出将MCP工具交互中的“启动工作”、“执行工作”和“接收结果”三种角色区分开，并通过工具调用、文件打开、缓存写入等独立记录，审计现有应用程序与追踪工具在识别直接读取、请求合并与缓存复用等来源信息方面的能力。

    

    一个助手向工具请求一份报告。回复是正确的，但它没有说明该工具是直接读取了文件、加入了另一个已经在读取该文件的请求，还是复用了较旧的结果。对于一个审计问题来说，这些是不同的答案。我们区分了启动工作的请求、执行工作的调用，以及接收结果的请求这三种角色。我们测量了已发布的MCP应用程序和追踪工具针对这些角色记录了什么，并根据工具调用、文件打开、缓存写入和交付的独立记录来检验它们的答案。当所需的追踪跨度被保留时，原生追踪能够恢复委托关系。一个标准的缓存标志可以区分后续的缓存命中，但将共享待处理工作的调用者与启动该工作的调用者归为一组。在十次FastMCP运行中，应用程序提供的生产者引用在原生缓存路径中得以保留；完整的写入历史也识别出了被测试的缓存填充。现有的来源追溯和工作流系统提供了额外的……

    arXiv:2612.04590v1 Announce Type: new  Abstract: An assistant asks a tool for a report. The reply is correct, but it does not say whether the tool read the file, joined another request already reading it, or reused an older result. Those are different answers to an audit question. We separate the request that started the work, the call that performed it, and the requests that received the result. We measure what published MCP applications and tracing tools record about these roles, checking their answers against independent records of tool calls, file opens, cache writes, and deliveries. Native tracing recovered delegation when the required spans were retained. A stock cache flag distinguished later hits but grouped a caller that shared pending work with the caller that started it. In ten FastMCP runs, application-provided producer references survived the native cache path; complete write history also identified the tested fills. Existing provenance and workflow systems provided additi
    
[^44]: TURF：面向工具交互式LLM智能体的基于结果的不确定性量化

    TURF: Outcome-Grounded Uncertainty Quantification for Tool-Interacting LLM Agents

    [https://arxiv.org/abs/2612.04571](https://arxiv.org/abs/2612.04571)

    TURF是一种无需训练的不确定性量化方法，通过融合同一任务多次工具调用中执行结果的离散度与最终回复的语义分歧两种信号，为LLM智能体任务结果的失败风险排序，并提供固定采样与贝叶斯自适应提前停止两种策略以适配不同计算预算。

    

    即使数据库更新、Shell命令或在线购买未能满足用户的请求，LLM智能体仍可能报告成功。我们提出了TURF（通过风险融合实现轨迹不确定性量化），这是一种无需训练的方法，用于对聚合任务结果的失败风险进行排序。TURF结合了来自同一任务多次工具使用推演的两个互补信号：可观测执行结果之间的离散度，以及最终回复或执行摘要之间的语义分歧。为适应不同的计算预算，TURF支持两种采样策略：TURF-Fixed对规定数量的执行进行评分，而TURF-Adaptive使用贝叶斯停止规则，在后续执行与首次执行持续一致时提前停止。我们在四个工具使用环境、三个LLM骨干模型和三个随机种子下的6,854条匹配任务设置记录上评估了TURF。在所有15个基线共享的六种推演预算（2、3、4、6、8等）上的平均结果显示……（原文摘要至此截断）

    arXiv:2612.04571v1 Announce Type: new  Abstract: An LLM agent can report success even when a database update, shell command, or online purchase falls short of the user's request. We introduce TURF (Trajectory Uncertainty via Risk Fusion), a training-free method for ranking the failure risk of aggregated task results. TURF combines two complementary signals from repeated tool-use rollouts of the same task: dispersion across observable execution outcomes and semantic disagreement among final responses or execution summaries. To accommodate different compute budgets, TURF supports two sampling policies: TURF-Fixed scores a prescribed number of executions, whereas TURF-Adaptive uses a Bayesian stopping rule to halt early when subsequent executions consistently agree with the first. We evaluate TURF on 6,854 matched task-setting records across four tool-use environments, three LLM backbones, and three seeds. Averaged over the six rollout budgets shared by all 15 baselines (2, 3, 4, 6, 8, an
    
[^45]: ReGenSQL：一种结合遗传改进与大型语言模型的混合查询重写框架

    ReGenSQL: A Hybrid Query Rewrite Framework with Genetic Improvement and Large Language Models

    [https://arxiv.org/abs/2612.04539](https://arxiv.org/abs/2612.04539)

    ReGenSQL是一个将遗传改进与检索增强LLM指导相结合的混合查询重写框架，通过进化搜索系统性地探索SQL查询重写空间，在保证语义正确性的同时显著提升查询执行性能。

    

    优化SQL查询执行仍然是关系数据库系统中的核心挑战，因为语义等价的查询在运行时间上可能相差几个数量级。传统优化器常常错误估计成本且无法探索完整的转换空间，而近期基于大型语言模型（LLM）的方法虽然能生成有前景的重写方案，但通常只停留在单个候选方案上，缺乏系统性的搜索。本工作提出了ReGenSQL，这是一个将遗传改进（GI）与检索增强LLM指导相结合的混合框架，能够更有效地探索查询重写。ReGenSQL利用Apache Calcite的已验证转换规则来确保语义正确性，使用R-Bot来生成多样化的基于LLM信息的候选方案，并应用进化搜索，在基于估计成本或实际执行成本的适应度函数下对重写方案进行优化。在TPC-H基准测试上的评估表明，ReGenSQL实现了……（摘要原文在此处被截断）

    arXiv:2612.04539v1 Announce Type: cross  Abstract: Optimising SQL query execution remains a core challenge in relational database systems, as semantically equivalent queries can differ in runtime by several orders of magnitude. Traditional optimisers often misestimate costs and fail to explore the full transformation space, while recent Large Language Model (LLM)-based approaches generate promising rewrites but typically settle on a single candidate without systematic search. This work presents ReGenSQL, a hybrid framework that integrates Genetic Improvement (GI) with retrieval-augmented LLM guidance to explore query rewrites more effectively. ReGenSQL leverages Apache Calcite's verified transformation rules to ensure semantic correctness, uses R-Bot to seed diverse LLM-informed candidates, and applies evolutionary search to refine rewrites under fitness functions based on either estimated or actual execution cost. Evaluation on the TPC-H benchmark demonstrates that ReGenSQL achieves a
    
[^46]: 面向AI生成科学软件的设计即验证：一项受控实验

    Verification by design for AI-generated scientific software: a controlled experiment

    [https://arxiv.org/abs/2612.04471](https://arxiv.org/abs/2612.04471)

    本文提出“设计即验证”的受控实验框架，在代码编写前冻结验收标准，通过两种独立公式与外部实现交叉验证AI生成的晶体弹性张量计算软件，发现各方法平均偏差小于1%，但同时指出结果一致并不能完全证明正确性。

    

    AI编程代理如今可以在数小时内实现复杂的科学工作流程，这将瓶颈从编写代码转移到了验证代码所计算的内容上。虽然通过测试和复现参考结果能够提供正确性的证据，但建立严格的标准来验证AI生成的代码已成为一项紧迫的科学优先事项。我们设计了一个以晶体弹性张量为对象的实验，通过两种不同的公式（应力导数和能量导数）进行计算，并用外部独立实现加以验证。在代码编写之前就已冻结的验收标准下，研究团队构建了一个覆盖所有晶体对称性的、来源信息完整的第一性原理工作流程。在收敛设置下，两种公式与独立代码的平均偏差在1%以内。然而，结果一致并不能提供完整的正确性证据：各种检查方法可能共享数值误差，且对这些误差的敏感性各不相同。因此，可靠性取决于……（原文摘要在此处截断）

    arXiv:2612.04471v1 Announce Type: new  Abstract: AI coding agents can now implement complex scientific workflows in hours, shifting the bottleneck from writing code to verifying what it computes. While passing tests and reproducing reference results provide evidence of correctness, establishing rigorous criteria to validate AI-generated code has become an urgent scientific priority. We designed an experiment using the crystal elastic tensor, computed through two distinct formulations (stress and energy derivatives) and independently verified with an external implementation. Under acceptance criteria frozen before any code existed, a provenance-complete first-principles workflow was built across all crystal symmetries. At converged settings, both formulations and the independent code agree within 1% on average. However, agreement provides incomplete evidence of correctness: checks can share numerical errors and differ in their sensitivity to them. Reliability therefore depends on the in
    
[^47]: 审计经大语言模型审阅的财务分析发布状态

    Auditing the Released State of LLM-Reviewed Financial Analyses

    [https://arxiv.org/abs/2612.04452](https://arxiv.org/abs/2612.04452)

    该论文对经大语言模型审阅的财务分析发布状态进行审计，发现部分根观测虽陈述金额正确但发布金额错误、关联字段在父项纠正后仍不一致，并通过依赖性检查识别出更多应予扣留的发布内容。

    

    我们审计了语言模型审阅财务草稿后所发布内容的数值状态。一项四条件实验在72份发行方材料包上改变审阅者角色措辞并重放先前的一次交流，其中68份使用公开申报文件中的事实。初始阶段产生了924条有效回复，随后在同一1,296个槽位计划上对先前未启动的槽位进行续作，新增113条。在由此产生的发布内容中，6,222个种子根观测值中有380个陈述金额正确但发布金额错误，5,417个关联字段中有90个在其父项被纠正后仍保持不一致。在直接来源检查之后应用依赖性检查又扣留了32份额外的发行方发布内容，覆盖率限制使处理组比较仅限于观察到的匹配子集。

    arXiv:2612.04452v1 Announce Type: new  Abstract: We audit the numerical state released after language models review financial drafts. A four-condition experiment varies reviewer role wording and replay of an earlier exchange on 72 issuer packets, of which 68 use public filing facts. The initial stage yielded 924 valid replies, and a continuation of previously unlaunched slots added 113 on the same 1,296-slot plan. Among the resulting releases, 380 of 6,222 seeded root observations had a correct stated amount and a wrong released amount, and 90 of 5,417 linked fields remained inconsistent after their parents were corrected. Applying dependency checks after direct source checks held 32 additional issuer releases, and coverage limits treatment comparisons to observed matched subsets.
    
[^48]: SKILLTIDE：以演进的技能管理腾讯机器学习平台智能体

    SKILLTIDE: Managing the Tencent Machine Learning Platform Agent with Evolving Skills

    [https://arxiv.org/abs/2612.04441](https://arxiv.org/abs/2612.04441)

    本文提出 SkillTide 系统，通过基于证据的案例构建和受治理的技能演进机制，使腾讯机器学习平台的 LLM 智能体能够从真实生产反馈中持续演进其技能。

    

    在腾讯，一个大语言模型（LLM）智能体在企业机器学习（ML）平台上自动化执行训练、评估和部署工作流。其技能编码了可复用的任务流程，这些流程必须持续适应生产环境中不断演进的工具、资源和用户需求。现有的技能优化方法假设存在干净的任务案例、可直接执行的反馈和固定的评估集，而这些条件在生产环境中均不成立。本文提出 SkillTide，通过从生产反馈中演进技能来管理这一平台智能体。为解决反馈碎片化且无标签的问题，我们采用基于证据的案例构建方法，从多轮会话中恢复任务边界，并依据确认请求结果的执行记录判断任务是否完成。为解决技能编辑缺乏范围约束的问题，我们采用受治理的技能演进方法，将技能结构标准化，将每项差异归因于其原因，并附……（原文摘要在此截断）

    arXiv:2612.04441v1 Announce Type: new  Abstract: At Tencent, a large language model (LLM) agent automates training, evaluation, and deployment workflows on an enterprise machine learning (ML) platform. Its skills encode reusable task procedures, which must continually adapt to evolving tools, resources, and user requirements in production. Existing skill optimization methods assume clean task cases, directly actionable feedback, and a fixed evaluation set, none of which production provides. In this paper, we present SkillTide, which manages this platform agent by evolving its skills from production feedback. To address fragmented and unlabeled feedback, we use evidence-based case construction, which recovers task boundaries from multi-turn sessions and judges task completion from the execution records that confirm the requested outcome. To address unscoped skill edits, we use governed skill evolution, which standardizes skill structure, attributes each discrepancy to its cause, and app
    
[^49]: 人类决策的第二次生命：依赖维护中的助推与自动化

    The Second Life of a Human Decision: Nudging and Automation in Dependency Maintenance

    [https://arxiv.org/abs/2612.04419](https://arxiv.org/abs/2612.04419)

    该论文研究了微软 Dependabot 部署中通知系统 Nudger 如何通过“助推”显著加速人类对拉取请求的决策，从而产生数千个额外的监督标签，并反过来大幅改变下游自动化模型的策略与表现。

    

    在微软的 Dependabot 部署中，人类对拉取请求的决策会解决该 PR，并为后续自动化提供监督标签。我们研究了通知系统 Nudger 如何影响这一反馈循环。Teams 推送通知在其送达小时内将首次人类操作的瞬时风险提高了 45 倍（95% 置信区间 [39.90, 50.82]；基于 60,507 个 PR 的源数据框架）。基于生存分析的加权 g-计算方法估计，在观察到的 30,718 个被助推 PR 的随访期内，产生了 8,017 个额外的生产标签 [5,566, 10,479]。在不使用这些标签的情况下重新拟合加速与抑制模型，排名变化不大，但政策变化较大。每种情境各自选择其 80% 精度的验证阈值；测试身份、标签和观察结果保持不变，仓库历史特征则根据每个情境自身的记录进行重建。加速策略（向预期会合并的 PR 添加机器人批准）选择的测试 PR 减少 19.21 个百分点；86.8% 被移除的选择……

    arXiv:2612.04419v1 Announce Type: new  Abstract: In Microsoft's Dependabot deployment, a human decision on a pull request (PR) resolves that PR and supplies a supervised label for later automation. We examine how Nudger, the notification system, affects this feedback loop. A Teams nudge raises the first-human-action hazard 45-fold in its delivery hour (95% CI [39.90, 50.82]; 60,507-PR source frame). Survival weighted g-computation estimates 8,017 additional production labels [5,566, 10,479] over the observed follow-up of 30,718 nudged PRs. Refitting acceleration and suppression without those labels yields modest ranking changes but larger policy changes. Each world chooses its own 80%-precision validation threshold; test identities, labels and observed outcomes stay fixed, with repository-history features reconstructed from each world's own record. Acceleration, which adds bot approvals to PRs expected to merge, selects 19.21 percentage points fewer test PRs; 86.8% of dropped selection
    
[^50]: 代理框架还是微调？面向Qiskit到CUDA-Q移植的执行验证智能体

    Harness or Fine-Tuning? Execution-Verified Agents for Qiskit-to-CUDA-Q Porting

    [https://arxiv.org/abs/2612.04403](https://arxiv.org/abs/2612.04403)

    该研究证明带执行验证的智能体框架循环可作为微调的替代方案用于Qiskit到CUDA-Q代码移植——一个3B激活参数的混合专家模型借助完整智能体框架在640个任务上达到93.8%的成功率（单次尝试仅为0%），其中API知识与循环内验证是决定性因素。

    

    此前一项研究发现，针对Qiskit到CUDA-Q的翻译任务对小型开源模型进行微调，其效果仅与4-shot提示相当，且没有任何模型能够成功翻译27个真实的QED-C内核中的任何一个。我们探究智能体框架——即模型运行代码并检查其结果的循环机制——是否可作为微调的替代方案，其中哪些部分起关键作用，每种方案的成本是多少，以及何时应将两者结合使用。在相同的基于执行的验证器（仅当内核与Qiskit参考态匹配时才判定正确）下，一个3B激活参数的专家混合模型（Nemotron Cascade 2 30B-A3B）在完整的智能体框架下，在60个任务上达到97% [89-99]，在全部640个任务上达到93.8%，而单次尝试的成功率为0%。研究表明，API知识和循环内验证是关键所在；即使是一个较弱的仅运行验证器也能保留大部分收益。而未经工具使用后训练的模型无法从该循环中获益（稠密4B/7B模型；Llama 4 Scout，17B激活参数）。一个微调过的7B代码模型能够以五分之一的计算量在该样本上与智能体框架的表现持平，但……

    arXiv:2612.04403v1 Announce Type: new  Abstract: A previous study found that fine-tuning a small open model for Qiskit-to-CUDA-Q translation ties a 4-shot prompt and that no model translated any of 27 real QED-C kernels. We ask whether an agent harness -- a loop in which the model runs code and checks its result -- is an alternative to fine-tuning, which parts matter, what each option costs, and when to use both. With the same execution-based verifier (correct only if the kernel matches the Qiskit reference state), a 3B-active mixture-of-experts model (Nemotron Cascade 2 30B-A3B) reaches 97% [89-99] on 60 tasks and 93.8% on all 640 with the full harness, against 0% in a single attempt. API knowledge and verification in the loop are what matter; a weak run-only verifier keeps most of the gain. Models without tool-use post-training do not gain from the loop (dense 4B/7B; Llama 4 Scout, 17B active). A fine-tuned 7B code model matches the harness on the sample at a fifth of the compute, bu
    
[^51]: 软件定义汽车中的AI驱动高级驾驶辅助系统（ADAS）：架构、安全保障与生命周期挑战

    AI-Driven ADAS in Software-Defined Vehicles: Architectures, Safety Assurance, and Lifecycle Challenges

    [https://arxiv.org/abs/2612.04397](https://arxiv.org/abs/2612.04397)

    本文系统综述了软件定义汽车中AI驱动ADAS的架构与安全治理进展，指出行业正从基于规则的系统转向基于BEV表示和Transformer模型的数据驱动架构，并强调需要整合AI性能监控、SOTIF、网络安全与人因设计的全生命周期安全保障方法。

    

    高级驾驶辅助系统（ADAS）正快速向AI驱动的软件定义汽车（SDV）架构演进。尽管取得了显著进展，但确保鲁棒的安全性、验证、网络安全以及驾驶员信任仍然是一个关键挑战。本文对ADAS的最新发展进行了结构化综述，重点聚焦基于深度学习的感知、多模态传感器融合、集中式与区域式计算，以及面向生命周期的安全治理。本文采用定性综述方法，分析了2018年至2025年间发表的同行评审文献、国际标准和行业报告。结果表明，系统正明显地从基于规则的架构转向采用鸟瞰图（BEV）表示、基于Transformer的模型以及空中下载（OTA）软件更新的数据驱动架构。研究结论指出，需要一种整合AI性能监控、预期功能安全（SOTIF）、网络安全以及以人为中心设计的整体生命周期方法。

    arXiv:2612.04397v1 Announce Type: new  Abstract: Advanced Driver Assistance Systems (ADAS) are rapidly evolving toward AI-driven, software-defined vehicle (SDV) architectures. Despite significant advances, ensuring robust safety, validation, cybersecurity, and driver trust remains a critical challenge. This paper presents a structured review of recent developments in ADAS, focusing on deep learning-based perception, multimodal sensor fusion, centralized and zonal computing, and lifecycle-oriented safety governance. A qualitative review methodology is adopted, analyzing peer-reviewed literature, international standards, and industry reports published between 2018 and 2025. The results indicate a clear shift from rule-based systems to data-driven architectures using Bird's Eye View representations, transformer-based models, and over-the-air software updates. The study concludes that a holistic lifecycle approach integrating AI performance monitoring, SOTIF, cybersecurity, and human-cente
    
[^52]: 车道检测的五时代分类法与基准框架：从经典启发式方法到自动驾驶中的视觉基础模型

    A Five-Era Taxonomy and Benchmark Framework for Lane Detection: From Classical Heuristics to Vision Foundation Models in Autonomous Driving

    [https://arxiv.org/abs/2612.04395](https://arxiv.org/abs/2612.04395)

    本论文提出了车道检测技术的五时代分类体系与基准框架，系统梳理了过去25年从经典启发式方法到视觉基础模型的范式演进，并指出边缘案例、系统集成等研究空白及未来统一感知模型的发展方向。

    

    本综述论文追溯了过去二十五年车道检测系统的技术发展历程，讨论了从经典计算机视觉方法到现代基础模型的范式转变。这一演进被划分为五个时代：经典视觉时代（2000-2010）、特征+几何时代（2006-2014）、CNN分割时代（2015-2019）、基于锚点/曲线与Transformer方法时代（2020-2022），以及基础模型时代（2023至今）。每个阶段都从方法论发展、关键贡献、性能特点与不足之处等方面进行讨论。本综述综合原始文献，展示了机器学习、深度学习和基于规模的预训练如何解决鲁棒性、泛化性与实时性问题。我们识别了边缘案例和系统集成方面的研究空白，并提出了未来朝向实现最佳准确性、效率与可解释性的统一感知模型的发展方向。

    arXiv:2612.04395v1 Announce Type: cross  Abstract: This survey paper traces the technological history of lane detection systems over the last quarter century, discussing paradigm shifts from classical computer vision methods to modern foundation models. The evolution is divided into five eras: Classical Vision-based (2000-2010), Feature + Geometry (2006-2014), CNN Segmentation (2015-2019), Anchor/Curve-based and Transformer Methods (2020-2022), and the Foundation Model generation (2023-present). Each phase is discussed based on methodological developments, pivotal contributions, performance attributes, and shortcomings. The survey synthesizes the original literature, showing how machine learning, deep learning, and scale-based pre-training have tackled robustness, generalization and real-time issues. We identify research gaps in edge cases, system integration, and suggest future directions towards cohesive perception models achieving optimal accuracy, efficiency, and interpretability.
    
[^53]: GateCheck：针对学习型门控与注意力组件中静默故障的可执行语义契约

    GateCheck: Executable Semantic Contracts for Silent Failures in Learned Gates and Attention Components

    [https://arxiv.org/abs/2612.04394](https://arxiv.org/abs/2612.04394)

    GateCheck提出可执行语义契约来检测神经注意力与门控组件中“训练正常、张量形状正确，却静默忽略掩码、选项、分支或梯度路径”的隐性故障，其测试套件可检出全部语义突变体（传统运行时/形状检查仅9.5%），并在PyTorch与JAX上给出一致判定。

    

    神经注意力与门控代码可能在训练正常进行且张量形状保持正确的同时，静默地忽略某个掩码、选项、分支或梯度路径。我们提出GateCheck，一套针对组件动态、前向效应、梯度连接性、批次独立性、受保护输入不变性以及已声明选项影响的可执行语义契约。GateBench-v2包含63个语义突变配置和33个有效对照，通过17,280次执行进行评估。完整测试套件能够检测出所有受控突变体且不误报任何对照（精确95%置信区间：召回率0.943–1.00；特异度0.894–1.00），而运行时/形状检查仅能检测出9.5%。匹配的PyTorch与JAX实现在五个定义上得出完全一致的判定。一项公开补丁试点贡献了五对有缺陷/已修复的微型重放对：每个有缺陷的重放均违反其预设契约，每个已修复的重放均通过测试，尽管这些缩减场景并非完整的历史环境，且精确区间……

    arXiv:2612.04394v1 Announce Type: new  Abstract: Neural attention and gating code can train and preserve tensor shapes while silently ignoring a mask, option, branch, or gradient path. We present GateCheck, executable semantic contracts for component dynamics, forward effect, gradient connectivity, batch independence, protected-input invariance, and declared-option influence. GateBench-v2 contains 63 semantic-mutant configurations and 33 valid controls evaluated through 17,280 executions. The full suite detects every controlled mutant and flags no controls (exact 95% intervals: recall 0.943-1.00; specificity 0.894-1.00), whereas runtime/shape checks detect 9.5%. Matched PyTorch and JAX implementations yield identical decisions for five definitions. A public-patch pilot contributes five buggy/fixed micro-replay pairs: every buggy replay violates its prespecified contract and every fixed replay passes, although these reductions are not full historical environments and the exact interval 
    
[^54]: svlang-sdk：一个用于模块化VLSI前端验证与EDA的零依赖多领域编译器SDK

    svlang-sdk: A Zero-Dependency Multi-Domain Compiler SDK for Modular VLSI Frontend Verification and EDA

    [https://arxiv.org/abs/2612.03431](https://arxiv.org/abs/2612.03431)

    svlang-sdk 提出了一个零依赖的多领域硬件编译器 SDK，通过五层无环架构将 SystemVerilog、UPF、SDC、SystemRDL/IP-XACT 和 SystemC 五种语言统一绑定到单一增量查询图上，消除了 VLSI 前端流程中对同一芯片的五次重复解析，并为 IDE 和 AI 智能体提供稳定、增量的全芯片分析能力。

    

    VLSI 前端流程需要在 SystemVerilog、UPF、SDC、SystemRDL/IP-XACT 和 SystemC 五种语言中对同一颗芯片重复解析五次。彼此割裂的工具各自维护独立的细化图、缓存过期状态，并暴露不稳定的 C++ ABI 或纯文本转储，这迫使工程师编写脆弱的胶水脚本，而 IDE 和 AI 智能体则因全芯片重新细化和数兆字节的 JSON 负载而停滞不前。我们提出了 svlang-sdk，这是一个 73,892 行的零依赖 C++23（-fno-exceptions -fno-rtti）硬件编译器主干，以及冻结的 C11 SDK（libsvlang_sdk_c）。五个无环分层结构将功能分离：（0）一个 Salsa 风格的增量查询宿主（AnalysisHost/AnalysisSnapshot），具备持久化层级、提前截断、协作式取消和 epoch 作用域内存池；（1）五个可插拔前端（SV、UPF 3.1、SystemC 3.0、SDC、RDL/IP-XACT），绑定到一个密集的 EntityId 图上，支持 OpenUSD 风格的覆盖（overlay）与 ExplainValueSource 溯源；（2）一个字级 SSA RTL 网表、不可变的 .svdb 快照、Hydra 风格的合并……（摘要原文在此处截断）

    arXiv:2612.03431v1 Announce Type: cross  Abstract: VLSI frontend flows parse the same chip five times across SystemVerilog, UPF, SDC, SystemRDL/IP-XACT, and SystemC. Disconnected tools maintain separate elaboration graphs, cache stale state, and expose unstable C++ ABIs or text dumps, forcing brittle glue scripts while IDEs and AI agents stall on full-chip re-elaboration and megabyte JSON payloads.   We present svlang-sdk, a 73,892-line zero-dependency C++23 (-fno-exceptions -fno-rtti) hardware compiler spine and frozen C11 SDK (libsvlang_sdk_c). Five acyclic layers separate: (0) a Salsa-style incremental query host (AnalysisHost/AnalysisSnapshot) with durability tiers, early cutoff, cooperative cancellation, and epoch-scoped arenas; (1) five pluggable frontends (SV, UPF 3.1, SystemC 3.0, SDC, RDL/IP-XACT) bound onto one dense EntityId graph with OpenUSD-style overlays and ExplainValueSource provenance; (2) a word-level SSA RTL netlist, immutable .svdb snapshots, Hydra-style merging vi
    
[^55]: 理解并缓解软件分布偏移下代码模型的表示漂移

    Understanding and Mitigating Representation Drift of Code Models under Software Distribution Shifts

    [https://arxiv.org/abs/2611.37111](https://arxiv.org/abs/2611.37111)

    该论文通过覆盖七项任务、五个代码模型和五种分布偏移类型的系统性实证研究，揭示了代码模型性能下降与OOD可检测性脱钩的现象，从逐层表示几何角度诊断了表示漂移，并提出由表示诊断引导的适配策略来缓解分布偏移带来的性能退化。

    

    基于深度学习的代码模型在软件分布偏移下常常出现性能下降。尽管近期研究已经考察了代码模型对分布外（OOD）数据的鲁棒性，但分布偏移如何重塑模型内部表示、以及这些变化如何指导适配决策，目前仍缺乏充分的理解。为解答这些难题，我们开展了一项系统性的实证研究，按照“诊断—适配”的工作流程组织，涵盖七项任务、五个代码模型和五种分布偏移类型。具体而言，我们测量分布内（ID）与OOD数据之间的泛化差距，评估面向任务适配的OOD检测信号，诊断逐层的表示几何特性，并提出一种由表示诊断引导的适配策略。我们的结果显示：1）性能下降与OOD可检测性相互脱钩，即使在语法……（摘要内容在此处被截断）

    arXiv:2611.37111v1 Announce Type: new  Abstract: Deep learning-based code models often suffer performance degradation under software distribution shifts. Although recent studies have investigated the robustness of code models to out-of-distribution (OOD) data, how distribution shifts reshape internal representations and how such changes can guide adaptation decisions remain insufficiently understood. To answer such puzzles, we present a systematic empirical study organized along a diagnosis-to-adaptation workflow covering seven tasks, five code models, and five distribution shift types. Specifically, we measure generalization gaps between in-distribution (ID) and OOD data, evaluate task-adapted OOD detection signals, diagnose layer-wise representation geometry, and propose a representation-diagnostics-guided adaptation strategy. Our results show that: 1) performance degradation is decoupled from OOD detectability, with detectors achieving AUROC values below 59.00% even when syntactic s
    
[^56]: 强化构建：迈向面向防御性软件安全智能体的自我改进型框架

    Reinforcement Building: Toward Self-Improving Harnesses for Defensive Software Security Agents

    [https://arxiv.org/abs/2611.36559](https://arxiv.org/abs/2611.36559)

    该论文提出“强化构建（RB）”框架，能够自动为防御性软件安全智能体构建自我改进的多智能体框架，从而免去针对每一代新模型手动重建框架的需要。

    

    大语言模型（LLM）智能体已经能够在极少人工干预的情况下发现并利用真实世界软件中的漏洞。这加剧了原本就偏向攻击者的不对称性：攻击者只需找到一个被忽视的漏洞即可得手，而防御者必须在漏洞被利用之前发现并修复它。因此，防御者需要显著更强的防御性修复智能体，才能应对日益增多的已发现漏洞。随着每一代新模型的推出，研究人员构建了优于单智能体基线的多智能体框架。然而，这些框架通常针对特定模型版本进行调优，在与其它模型配合使用时收益可能变小，甚至出现性能下降。鉴于新模型发布的速度不断加快，为每一代新模型手动重建框架已不切实际。我们提出了强化构建，这是一个能够自动……的框架（摘要在此处截断）。

    arXiv:2611.36559v1 Announce Type: cross  Abstract: Large language model (LLM) agents have become capable of discovering and exploiting vulnerabilities in real-world software with limited human intervention. This widens an asymmetry that already favors attackers, who need a single overlooked vulnerability, whereas defenders must find and fix vulnerabilities before they are exploited. Defenders therefore need markedly better defensive repair agents to keep up with the growing number of discovered vulnerabilities. With each new generation of models, researchers build multi-agent harnesses that outperform a single-agent baseline. These harnesses, however, are often tuned to a specific model version and may bring smaller gains, or even performance degradation, when used with another model. With the increasing speed at which new models are released, rebuilding a harness by hand for each new generation appears impractical.   We present Reinforcement Building (RB), a framework that automatical
    
[^57]: ShellBench：对于AI智能体的日常任务而言，模型和智能体框架哪个更重要？

    ShellBench: What Matters More for AI Agents, Models, or Harness for Everyday Tasks

    [https://arxiv.org/abs/2611.32946](https://arxiv.org/abs/2611.32946)

    该论文推出ShellBench基准，通过对12个模型、5种智能体框架和3个推理水平共53,100次实验的评估发现，模型选择对日常任务性能的影响大于框架选择，但领先模型之间差距仅1.1个百分点，且高性能模型间的成本差异可达六倍之多。

    

    2026年全年，AI智能体在普通大众中的使用呈指数级增长，但用户往往难以确定哪种配置对其个人使用最为有效。为了帮助澄清这一问题，我们推出了ShellBench——基于超过1000万条用户请求构建的100项日常任务基准，每项任务都设置在包含杂乱文件和相互冲突数据源的真实工作空间中，并对正确性和安全性进行双重评分。我们评估了12个模型在5种智能体框架和3个推理水平下的表现，总计进行了53,100次实验，其中20%的任务被指定为公开发布。我们发现，模型选择对性能的影响大于框架选择，但三个领先模型之间的差距仅为1.1个百分点。GPT-6.1 Sol以约GPT-6 Astra每次尝试估算token成本的六分之一通过了61.4%的尝试，而GPT-6 Astra以62.5%的通过率位居首位。我们还发现，框架选择对性能几乎没有影响。

    arXiv:2611.32946v1 Announce Type: new  Abstract: The use of AI agents among the general public has been increasing exponentially throughout 2026, though it is often hard for users to determine which configuration is most effective for their personal use. To help provide clarity here we introduce ShellBench, 100 day-to-day tasks based on more than 10 million user requests, each set in a realistic workspace with messy files and competing data sources, and graded for both correctness and safety. We evaluate 12 models across 5 agent harnesses at 3 reasoning levels for a total of 53,100 rollouts, 20% of which are on tasks designated for public release. We find that model choice impacts performance more than harness choice, but the three leading models differ by only 1.1 percentage points. GPT-6.1 Sol passed 61.4% of attempts at about one-sixth of GPT-6 Astra's estimated token cost per attempt, while GPT-6 Astra led at 62.5%. We also found that harness choice had little effect on either perf
    
[^58]: sudo L7：编程智能体能像资深工程师一样工作吗？

    sudo L7: Can Coding Agents Act Like Staff Engineers?

    [https://arxiv.org/abs/2611.30517](https://arxiv.org/abs/2611.30517)

    该论文提出了 sudo L7 基准，包含 60 个由资深工程师在真实生产代码库中设计的软件工程任务，用于评估编程智能体能否像资深工程师一样发现隐藏风险、质疑缺陷前提并诚实汇报，而不仅仅是实现功能正确性。

    

    编程智能体现在能够将一个明确指定的任务单转化为通过测试的代码补丁。而经验丰富的工程师还会注意到请求中从未提及的风险、质疑有缺陷的前提、复用已有的成果，并坦率地说明自己验证了什么、没有验证什么。我们提出了 sudo L7，这是一个由资深工程师编写的 60 个软件工程任务组成的基准测试，这些任务大多来自私有生产代码库，且每个任务都围绕一个前沿模型曾经失败的场景构建。每个任务将一个真实的、规范不完整的请求与一份隐藏的、由专家撰写的原子化评估标准（共计 1,287 条）配对，这些标准被标记为八个行为维度，涵盖从功能正确性到真实汇报等方面。一个智能体评估器会阅读智能体的交互记录、检查并运行其代码，并将测试输出作为证据。一次尝试只有在满足两个最高严重级别的所有标准时才算通过，而这些门槛标准中有一半以上考察的是功能正确性之外的能力。

    arXiv:2611.30517v1 Announce Type: cross  Abstract: Coding agents can now turn a well-specified ticket into a patch that passes its tests. Experienced engineers also notice risks the request never mentioned, question flawed premises, reuse what already exists and say plainly what they did and did not check. We present sudo L7, a benchmark of 60 software-engineering tasks written by staff-level engineers, mostly in private production codebases and each built around a place where a frontier model failed. A task pairs a realistic, underspecified request with a hidden, expert-authored rubric of atomic criteria (1,287 in all), tagged with eight behavioral dimensions from functional correctness to truthful reporting. An agentic grader reads the agent's transcript, inspects and runs its code, and treats test output as evidence. An attempt passes only if it meets every criterion of the two highest severities, and more than half of these gating criteria test something other than functional corre
    
[^59]: 哪些数据中心负荷模型值得信赖？大型计算负荷动态建模与验证的循证分级综述

    Which Data-Center Load Models Can Be Trusted? An Evidence-Graded Review of Dynamic Modeling and Validation for Large Computational Loads

    [https://arxiv.org/abs/2611.27169](https://arxiv.org/abs/2611.27169)

    这篇循证分级综述发现，数据中心等大型计算负荷的动态模型严重缺乏基于独立实测扰动事件的留出验证——现有标准库模型在实测事件中失败，重新拟合也未经未见事件检验，因此当前模型预测可靠性的证据基础几乎为零。

    

    电网运营商如今需要数据中心及其他大型计算负荷的动态模型，而新的故障穿越规则假定这些模型能够预测设施对扰动的响应。本综述旨在探究究竟有哪些证据支持这一假设。我们从1,424条去重后的数据库及种子记录外加65篇补充文献中筛选出160篇文献，并按每篇文献所呈现的最强参考对象（从电网侧实测记录到纯仿真研究）进行分级编码。在19条现场证据记录、来自三大洲的15份要求文件以及九类模型中，我们仅发现两项将标准库模型与实测数据中心事件进行对比的研究：采用默认参数时，模型在两个事件中均告失败；针对每个事件单独重新拟合参数虽能降低误差，但从未在未见过的独立事件上进行过测试。在所审查的文献来源中，我们未发现任何将冻结的、面向特定设施的数据中心模型成功进行留出验证、以对照独立实测扰动的案例。

    arXiv:2611.27169v1 Announce Type: cross  Abstract: Grid operators now require dynamic models of data centers and other large computational loads, and new ride-through rules assume that these models predict how facilities respond to disturbances. This review asks what evidence supports that assumption. We coded 160 documents, screened from 1,424 de-duplicated database and seed records plus 65 added documents, by the strongest reference object each presents, from grid-side records to simulation only. Across 19 field-evidence entries, 15 requirement documents from three continents and nine model classes, we find two comparisons of a standard library model with measured data-center events: with default parameters the model failed both, and refitting it to each event separately reduced the error but was never tested on an unseen event. Among the sources reviewed, we found no successful held-out validation of a frozen, facility-specific data-center model against an independent measured distu
    
[^60]: 连接需求与架构：基于外部知识与分层记忆的多智能体编排

    Bridging Requirements and Architecture: Multi-Agent Orchestration with External Knowledge and Hierarchical Memory

    [https://arxiv.org/abs/2606.01385](https://arxiv.org/abs/2606.01385)

    本文提出知识驱动的多智能体框架 MAAD，通过编排分析员、建模师、设计师和评估员四个专门智能体，并结合 RAG 外部知识与分层记忆，自主将需求规格说明转化为多视图架构模型、设计文档和初步评估报告。

    

    软件架构设计是一个关键但本质上复杂且知识密集型的阶段，需要平衡相互竞争的质量属性（QA）并适应不断演进的需求。传统上，这一过程耗时、费力，且严重依赖架构师，往往导致对备选架构分解方案和架构风格的探索有限。虽然基于大语言模型（LLM）的智能体已在各类软件工程任务中展现出令人瞩目的性能，但协调需求分析、多视图建模和设计文档撰写仍需明确关注一致性与决策依据。为应对这些挑战，我们提出了 MAAD，这是一个知识驱动的框架，通过编排四个专门的智能体（分析员 Analyst、建模师 Modeler、设计师 Designer 和评估员 Evaluator），自主地将需求规格说明转化为多视图架构模型、设计文档以及初步的评估报告。MAAD 结合 RAG（检索增强生成）技术引入外部知识……（原文摘要不完整，此处为已提供的部分）

    arXiv:2606.01385v2 Announce Type: replace-cross  Abstract: Software architecture design is a critical yet inherently complex and knowledge-intensive phase that requires balancing competing QAs and adapting to evolving requirements. Traditionally, this process has been time-consuming, labor-intensive, and heavily reliant on architects, often resulting in limited exploration of alternative architectural decompositions and styles. While LLM-based agents have shown promising performance across various SE tasks, coordinating requirements analysis, multi-view modeling, and design documentation still requires explicit attention to consistency and decision rationale. To address these challenges, we propose MAAD, a knowledge-driven framework that orchestrates four specialized agents (Analyst, Modeler, Designer, and Evaluator) to autonomously transform requirements specifications into multi-view architectural models, documentation, and preliminary evaluation reports. MAAD incorporates RAG to inj
    
[^61]: PauliEngine 1.0：一个用于量子算符代数的高性能后端

    PauliEngine 1.0: A High-Performance Backend for Quantum Operator Algebra

    [https://arxiv.org/abs/2601.02233](https://arxiv.org/abs/2601.02233)

    PauliEngine 是一个具有统一 Python 接口的高性能 C++ 量子算符算术后端，通过利用泡利算符的二进制结构与稀疏性，并结合平移和置换对称性，实现了对指数级大规模泡利展开的多项式时间算术运算。

    

    量子系统的高效经典模拟通常依赖于利用其代数结构来识别紧凑的算符表示，并在其中直接执行算术运算。我们介绍了 PauliEngine，这是一个具有统一 Python 接口的高性能 C++ 后端，用于数值和符号的量子算符算术运算。我们开发了自适应存储和乘法算法，充分利用泡利算符的二进制结构与稀疏性，并提供了针对局域对易子的专用例程以及直接计算单个对易子系数的功能。为了在整个算符计算过程中利用对称性，我们将这些算术能力扩展到平移不变的泡利循环和置换不变的泡利轨道，使得即使对于呈指数级规模的泡利展开，基本轨道算符之间仍能以多项式时间完成算术运算。大量基准测试表明其具有领先的性能表现。

    arXiv:2601.02233v2 Announce Type: replace-cross  Abstract: Efficient classical simulation of quantum systems often relies on exploiting their algebraic structure to identify compact operator representations and perform arithmetic directly within them. We introduce PauliEngine, a high-performance C++ backend with a unified Python interface for numerical and symbolic quantum operator arithmetic. We develop adaptive storage and multiplication algorithms that exploit both the binary structure and sparsity of Pauli operators, together with specialized routines for local commutators and the direct evaluation of individual commutator coefficients. To exploit symmetries throughout operator calculations, we extend these arithmetic capabilities to translation-invariant Pauli cycles and permutation-invariant Pauli orbits, enabling polynomial-time arithmetic between elementary orbit operators even for exponentially large Pauli expansions. Extensive benchmarks demonstrate leading performance across
    
[^62]: Teralizer：基于语义的测试泛化——从传统单元测试到基于属性的测试

    Teralizer: Semantics-Based Test Generalization from Conventional Unit Tests to Property-Based Tests

    [https://arxiv.org/abs/2512.14475](https://arxiv.org/abs/2512.14475)

    Teralizer 提出了一种无需约束求解的基于语义的单路径符号分析方法，能够自动将传统单元测试泛化为基于属性的回归测试，在 Java 基准数据集上的泛化成功率显著优于现有工具 JARVIS。

    

    背景：基于属性的测试通过在生成的输入上检查属性，能够发现单元测试通常遗漏的边界情况。然而，编写属性对从业者来说可能较为困难，从而限制了其应用。目标：我们提出一种基于语义的方法，自动将单元测试泛化为基于属性的回归测试，并分析其有效性与适用性障碍。设计：单路径符号分析生成路径条件和符号输出表达式，无需进行约束求解。泛化后的测试对满足路径条件的输入进行采样，并用符号输出表达式替换期望值。Teralizer 在 Java 中实现了该方法，将 JUnit 测试转换为 jqwik 属性，适用于对基本类型和包装类型标量进行运算的纯方法以及受限的字符串操作。方法与结果：Teralizer 在 JARVIS 的 12 个基准项目中的 9 个成功泛化了测试，而 JARVIS 仅在 12 个中的 2 个实现了泛化。在 EqBench 和 Apache……（摘要在此处截断）

    arXiv:2512.14475v2 Announce Type: replace  Abstract: Background: Property-based testing checks properties across generated inputs, finding edge cases that unit tests commonly miss. Writing properties can be challenging for practitioners, thus limiting adoption. Objective: We propose a semantics-based approach that automatically generalizes unit tests into property-based regression tests and analyze its effectiveness and applicability barriers. Design: Single-path symbolic analysis yields a path condition and a symbolic output expression, without constraint solving. Generalized tests sample inputs satisfying the path condition and replace expected values with the symbolic output. Teralizer implements the approach for Java, from JUnit tests to jqwik properties, for pure methods over primitive and boxed scalars and restricted string operations. Methods and Results: Teralizer generalizes tests in 9 of JARVIS's 12 benchmark projects, whereas JARVIS generalizes 2 of 12. On EqBench and Apache
    
[^63]: MockingBird：具有隔离验证的上下文感知仓库级代码翻译

    MockingBird: Context-aware Repository-level Code Translation with Isolated Validation

    [https://arxiv.org/abs/2511.21878](https://arxiv.org/abs/2511.21878)

    MockingBird 通过结合上下文感知的跨语言类型解析与基于模拟对象的隔离验证，无需翻译测试即可验证仓库级代码翻译的功能等价性，将 AlphaTrans 基准上 Java 到 Python 翻译的功能等价率从最先进的 25.14% 显著提升。

    

    尽管仓库级代码翻译已取得进展，但跨不同类型系统的自动类型解析以及翻译验证（即功能等价性检查）仍然充满挑战。本文提出了 MockingBird，将上下文感知的类型解析与基于模拟对象的隔离验证相结合。MockingBird 为每个源语言类型检索 API 文档和上下文代码信息，通过提示大语言模型（LLM）来解析精确的跨语言类型映射，从而减少了现有方法所需的人工投入。利用这一自动构建的类型映射，MockingBird 采用自定义的序列化/反序列化方法生成等价的目标语言模拟对象，在不翻译测试的情况下对每个翻译单元进行隔离验证，消除了测试过拟合的风险和测试翻译带来的挑战。在 AlphaTrans 基准的 10 个 Java 到 Python 任务上，MockingBird 将功能等价性从最先进的 25.14% 提升至……

    arXiv:2511.21878v3 Announce Type: replace  Abstract: Despite advances in repository-level code translation, automated type resolution across differing type systems and translation validation (functional-equivalence checking) remain challenging. This paper proposes MockingBird, combining context-aware type resolution with mock-based isolated validation. MockingBird retrieves API documentation and contextual code information per source-language type, prompting an LLM to resolve precise cross-language type mappings, reducing the manual effort of existing approaches. Using this automatically constructed type map, MockingBird employs custom serialization/deserialization to generate equivalent target-language mock objects, validating each translation unit in isolation without test translation, eliminating test-overfitting risks and translation challenges. On 10 Java-to-Python tasks from the AlphaTrans benchmark, MockingBird improves functional equivalence from the state-of-the-art 25.14% to 
    

