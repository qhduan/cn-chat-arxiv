# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Self-Induced Livelock in LLM Agent Harnesses](https://arxiv.org/abs/2612.29384) | 该论文首次识别并定义了LLM智能体框架中的“自诱导活锁”故障模式——上下文压缩与文件重读相互触发形成无限循环，并提出基于校准测量的预测方法，成功预测了62次结果中的60次，且在六个已发布的框架中复现了该问题。 |
| [^2] | [The BESSER method: a Low-Code Workflow for Reliable Agentic Development](https://arxiv.org/abs/2612.29338) | 论文提出BESSER混合智能体低代码开发工作流：由智能体将自然语言需求转化为可审查模型和生成请求，确定性生成器产出应用基线，仅将模型无法表达的剩余功能交由编码智能体补全，从而兼顾代码的可靠性与可预测性。 |
| [^3] | [Executable contracts and version selection govern capability retention in artificial intelligence agents](https://arxiv.org/abs/2612.29296) | 论文提出TENET可执行契约框架，通过类型化六元组记录、正交密码哈希解耦计算身份与资格认证权，并强制部署选择与回滚门控，有效解决AI代理跨会话交接科学控制软件时丢失已验证物理能力的问题，在模拟机械臂实验中将血统中期能力损失从419降至7。 |
| [^4] | [Human-in-the-Loop Is Dead A Vision for the Human Role in Software Development](https://arxiv.org/abs/2612.29262) | 本文通过对比使用生成式人工智能辅助的Scrum团队与软件工厂的思想实验，探讨了当“人在回路”检查因认知过载而不可行、验证被自动化后，软件开发如何仍能保持以人为本这一核心问题。 |
| [^5] | [Generative Verification of Evolving Code States for Early Feedback and RL Rewards](https://arxiv.org/abs/2612.29253) | 提出了CodeVerifier，一种在最终测试之前对演化中的代码状态进行评判的生成式验证器，通过输出推理依据、修复相关代码行区域和判定结论，为代码生成提供早期反馈，并可作为强化学习的可复用奖励信号。 |
| [^6] | [Phase-specific evaluation of Virtual Preparation and Commissioning - Two industrial cases](https://arxiv.org/abs/2612.29230) | 该研究通过沃尔沃汽车的两个工业案例，评估了在不同项目阶段引入虚拟准备与调试工作对虚拟调试成果的影响。 |
| [^7] | [CuVerFlo: An Agentic Harness for Generating Formally Verified Rust CUDA Kernels](https://arxiv.org/abs/2612.29125) | 提出了 CuVerFlo 智能体框架，通过结合受信任的浮点公理库 kfloat 与受信任的 GPU 执行模型，并利用 Verus 的反馈指导智能体迭代完善内核及其证明，从而对 LLM 智能体生成的 Rust CUDA 内核进行形式化验证。 |
| [^8] | [Modelling Templates: an open, object-oriented modelling language for engineers and agents](https://arxiv.org/abs/2612.29043) | 本文提出开放的面向对象建模语言Modelling Templates（.mt），以取代封闭的专有模型格式，使工程师和AI智能体能够直接、完整地读取与集成工程模型。 |
| [^9] | [Stewarded Collaboration in Open Source Software Development](https://arxiv.org/abs/2612.29039) | 本报告通过定量案例分析揭示了“单一实现型托管者”如何通过其下游功能部署间接影响上游开源项目的协作，区别于直接控制项目开发、可能损害志愿者社区的传统托管模式。 |
| [^10] | [Responses to Newcomers amid the Rise of Generative AI: From First Pull Requests to Subsequent Contributions](https://arxiv.org/abs/2612.28893) | 该研究通过对718个GitHub仓库中超过26.6万名新人的首次PR及其收到回应的大规模分析，首次系统考察了生成式AI审查工具兴起背景下，AI回应能否像人类回应一样促进开源新人的后续持续贡献。 |
| [^11] | [History-Aware and Scope-Constrained Skill Evolution for Coding Agents](https://arxiv.org/abs/2612.28888) | 该论文针对编程代理知识自我演化中因忽视更新历史与适用范围而导致的知识退化和跨仓库污染问题，提出了一种历史感知且范围受限的技能演化方法，使知识在受限范围内随代码仓库协同演化。 |
| [^12] | [TwinEnv-Bench: Beyond Greenhouse Sandboxes via Counterfactual Evaluation of Reactive and Proactive Environment Adaptation in Software Agents](https://arxiv.org/abs/2612.28863) | 提出反事实基准TwinEnv-Bench，通过基线与单变量变化的成对Linux沙箱评估软件智能体的环境适应能力，揭示前沿模型99.0%的基线能力在环境变化下崩塌至48.3%，暴露了训练与推理环境错配的严重隐患。 |
| [^13] | [Beyond Fixed Rubrics: An LLM-Written Per-Problem Verifier for Math Diagrams](https://arxiv.org/abs/2612.28801) | 该论文提出让LLM逐题编写数学图形的验证属性与检查代码，并只在代码与LLM双重确认违规时才拒绝图形，从而突破以往固定评分标准在大规模验证数学图形正确性上的局限。 |
| [^14] | [CAUSA: Tracing Uncertainty Requirements to Source Revisions in Multi-Model Architectures](https://arxiv.org/abs/2612.28661) | CAUSA让各团队声明限制架构量变化的不确定性需求，审计其矛盾与冗余，跨模型将违规追溯到来源与关系路径并量化各来源的贡献，从而告诉架构师哪个团队需要降低多少不确定性、以及何种允许的来源修订足以满足需求。 |
| [^15] | [Agentic Data Integration: Towards Understanding Agent-generated Code](https://arxiv.org/abs/2612.28639) | 本文提出 MaDI-Lens 方法，通过将智能体生成的数据集成代码分解为功能组件，帮助数据工程师理解智能体实现、尝试及放弃的数据集成技术，从而解决智能体生成流水线难以解释的问题。 |
| [^16] | [One Intent, Many Machines: Context-Grounded, Closed-Loop LLM Orchestration of Heterogeneous Endpoint Fleets Through AI-Free Agents](https://arxiv.org/abs/2612.28507) | 本文提出Switchboard系统，通过中央LLM与终端上不含AI的轻量代理相结合，实现异构终端机群的对话式、上下文感知、按机器闭环的编排，解决了“一条命令套用所有机器”导致的失败与命令幻觉问题。 |
| [^17] | [Assayer: A Self-Applicable Graph Format for Evolving Multi-Agent Systems](https://arxiv.org/abs/2612.28472) | 该论文提出了具有显式编辑面的自适用图格式ITER及其运行时系统Assayer，使得多智能体工作流的演化修订能够在评估前依据允许的编辑路径进行受控检查，并通过对仓库修复、图像超分辨率和模型剪枝任务的实验验证了该格式捕捉提示词之外结构变更的能力。 |
| [^18] | ["Fix This, Please": The Price of Delegating Tasks to the GitHub Copilot Cloud Agent](https://arxiv.org/abs/2612.28460) | 该研究首次基于涵盖 40,565 个仓库共 363,624 个任务的 AgentLogs 数据，对 GitHub Copilot 云代理的任务请求类型进行分类，并将其与成本和后续结果关联，发现约七成任务由代码编写和故障报告委托发起，揭示了委托代理的代价所在。 |
| [^19] | [ContextForge: On-Demand Context Acquisition via Iterative Tool Generation for Multi-Agent Vulnerability Detectio](https://arxiv.org/abs/2612.28403) | ContextForge是一个多智能体漏洞检测框架，它不再局限于固定的检索工具集，而是利用大语言模型的代码生成能力迭代地创建定制化检索工具，按需获取漏洞分析所需的程序上下文证据。 |
| [^20] | [Old-Unit Tool Histories and First-Call Encoding Errors After a Contract Upgrade](https://arxiv.org/abs/2612.28359) | 研究发现，在工具单位升级后，保留旧单位对话历史会使大语言模型在首次尝试时以高概率重复过时的数值编码（错误率高达72.3%–83.3%），而清除或替换历史记录可完全消除此类错误。 |
| [^21] | [MLIRQ: An Extensible Compiler Infrastructure for Quantum Computing](https://arxiv.org/abs/2612.28337) | MLIRQ是一个基于MLIR的可扩展量子编译器基础设施，通过表示注册表、设备配置文件和可执行契约检查，实现了对映射量子电路的设备感知精确指令重排序优化，并通过布局感知等价性验证。 |
| [^22] | [A Semantic Taxonomy of Code-Comment Inconsistencies in Smart Contracts](https://arxiv.org/abs/2612.28332) | 本文通过对活跃以太坊Solidity合约的函数-注释对进行开放式卡片分类实证研究，首次构建了针对智能合约内联注释中代码-注释不一致性的领域专用语义分类法（涵盖4个维度、10个类别和14个子类别），填补了现有研究仅关注头部注释的空白。 |
| [^23] | [Benchmarking design-of-experiments guidance in physics-grounded engineering simulations](https://arxiv.org/abs/2612.28262) | 该论文提出DOE-Benchmark基准测试，在六个工程领域的34个物理仿真器上评估实验设计指导的有效性，发现解析测试函数得出的方法排名能较好迁移到工程仿真场景（Spearman相关系数0.914），但仿真预算的充分性在不同响应特征间存在显著差异。 |
| [^24] | [Verifiable handoff of settled research agreements across institutional and Ethereum Virtual Machine services](https://arxiv.org/abs/2612.28245) | 提出科学资助与验证协议（SFVP），通过签名记录与检查点机制，在资助服务关闭后将研究协议证据跨SQLite与以太坊虚拟机可验证地移交，使后续资助方无需查询原服务即可确认约定内容、完成情况与全部付款记录。 |
| [^25] | [WeLA: Everything as Evidence for Local Personal Agents](https://arxiv.org/abs/2612.28175) | 该论文提出WeLA，一个将个人数据中的一切信息都视为“证据”的设备端个人智能体，通过“可验证证据瓶颈”框架，在有限的设备端上下文约束下实现记录级溯源、既往证据恢复与跨数据源覆盖的可信本地个人数据分析。 |
| [^26] | [LLM-Based Automated Penetration Testing](https://arxiv.org/abs/2612.28153) | 本文对基于大语言模型的自动化渗透测试领域进行了知识系统化，从智能体设计、执行落地和评估方法三个维度刻画设计空间，并构建统一基准与基线套件，使各框架的端到端能力首次可被公平比较。 |
| [^27] | [A Framework for Transactional Processing of Edits in Multi-Model Environments with Consistency](https://arxiv.org/abs/2612.28108) | 该论文提出将数据库中的事务性概念（尤其是两阶段锁协议）适配到多模型环境中，通过在类MOF模型结构上定义事务、锁类型和逆操作回滚机制，在保持模型间一致性的同时解决领域专家并发编辑产生的冲突。 |
| [^28] | [CAGE: Fine-Grained Code Clone Detection via Class-Aware Guided Evidence Fusion](https://arxiv.org/abs/2612.28019) | 提出CAGE方法，将显式成对代码特征的类支持信息与CodeBERT表示融合，并通过交叉注意力引入AST结构证据，同时构建经人工验证的Type-4子集，实现可靠的细粒度代码克隆类型检测。 |
| [^29] | [ODFuse: Observation-Dependency-Guided Step Fusion for Efficient Tool-Use Agents](https://arxiv.org/abs/2612.28010) | ODFuse通过根据观测依赖性引导步骤融合，仅用提示词扩展CodeAct智能体即可减少27-78%的执行步骤并将每任务成本降低高达50%，且准确率损失有限。 |
| [^30] | [Evaluating Process Rules for AI Coding Agents: A Three-Layer Framework for Compliance, Transfer, and Judge Reliability](https://arxiv.org/abs/2612.27948) | 该研究提出评估AI编程代理事后规则的三层框架（合规性、迁移性、评判者可靠性），并发现仅在事故事件任务上检验规则会高估其效果：规则使原始事故任务上的违规降至零，却无法迁移到相似度较低的held-out任务上。 |
| [^31] | [A Transaction-Identity Framework for Deterministic Timeout Root-Cause Isolation in Subsystem and SoC Verification](https://arxiv.org/abs/2612.27919) | 该论文提出了一种基于事务身份与进度监视的超时调试框架，通过场景层唯一标识符、协议无关的进度监视器和三层遥测诊断报告，在首次超时发生时无需重启仿真即可确定性地隔离并分类超时根因。 |
| [^32] | [How Far Does the First Post Go? LLM and Human Diagnosis of Performance Problems Reported by FPGA HLS Developers](https://arxiv.org/abs/2612.27861) | 该研究首次在真实开发者报告上评估LLM对FPGA HLS性能问题的首帖诊断能力，发现Claude Opus 5.5达到70.8%的准确率，远超文本分类器基线（33.3%），且与人类专家的诊断水平相当。 |
| [^33] | [AI-Assisted Software as a Medical Device (SaMD) Development with MAEA](https://arxiv.org/abs/2612.27836) | 本文提出医疗AI工程代理（MAEA）平台，将数据注册、受控训练评估、模型导出部署等环节串联，使医疗器械软件开发的工程记录成为人机协作日常工作的自然成果，并通过儿科胸片分类项目（ROC AUC达97.6%）验证了其有效性。 |
| [^34] | [Loghub-3.0: A Large-Scale SWE-Aligned Observability Benchmark for Agentic Cloud Systems](https://arxiv.org/abs/2612.27806) | 该论文提出Loghub-3.0基准，通过将运行时遥测数据与40个真实软件漏洞及其修复版本关联，在集成27个开源产品的企业云平台上揭示了现有AIOps和安全检测器难以发现资源指标平稳的隐蔽性攻击（最佳检测率仅6.7%）。 |
| [^35] | [Testing Compiler-Library Hand-offs: Bias Fusion in TorchInductor with a Two-Sided Replay Guard](https://arxiv.org/abs/2612.27706) | 本文提出一种双侧重放防护机制，用于测试TorchInductor中编译器与库之间的偏置融合交接决策——仅当测得优势超过默认对照的波动时才切换执行路径，实验揭示了厂商库版本与融合决策对GPU性能的显著且不稳定的影响。 |
| [^36] | [From Heterogeneous Agents to Production Workflows: Designing and Deploying AGENTBOX](https://arxiv.org/abs/2612.27705) | 本文提出并部署了 TikTok 生产环境中的 AGENTBOX 平台，通过标准化智能体接口、Agent Hub 能力复用与 A2A 通信，将异构 AI 智能体整合为统一的多阶段软件交付工作流，12 周内周活跃用户从 430 增至 1,336。 |
| [^37] | [Harness engineering as a capacity substitute for small language models on commodity hardware](https://arxiv.org/abs/2612.27703) | 该论文提出“支架工程”是一种有意的能力替代方案，通过将确定性决策从模型转移到可检查的软件中，使小型语言模型能够在商用硬件上处理预训练模型未见过的专有数据，并将支架形式化后提出了KEEL六层参考架构。 |
| [^38] | [Demo: Blocking Silent Safety Regressions in Prompt Optimization for Health AI](https://arxiv.org/abs/2612.27693) | gepa-guard 在 GEPA 提示优化中引入安全防护机制，拒绝任何导致种子提示已通过的安全检查出现退化的候选提示，从而阻止健康AI优化过程中罕见安全行为（如危机消息升级）的静默丢失。 |
| [^39] | [AutoDP: Automating Model Deployment on Heterogeneous Embedded Devices](https://arxiv.org/abs/2612.27689) | AutoDP利用AI智能体分析算子与推理引擎的兼容性，自动将AI模型分割为算子片段并由多个推理引擎联合优化执行，实现了异构嵌入式设备上模型部署的全流程自动化。 |
| [^40] | [Did My Agent Email the Right Person? Auditing Recipients in Redacted Agent Logs](https://arxiv.org/abs/2612.27678) | 该研究发现隐私脱敏后的智能体日志常常丢失核查收件人错误的关键证据，但利用“成功案例先查询目标联系人、出错案例则省略该步骤”的行为对比，可将错误收件人的审计检出率从2.5%大幅提升至99.3%。 |
| [^41] | [Governing an AI-Built Evaluation: A Controlled Study of the audit-xls Agent Skill](https://arxiv.org/abs/2612.27668) | 该论文提出了一种13阶段、协议驱动的方法论，在持续人类权威监督下治理AI构建的系统，并通过SKV-01受控评估验证了多层防御机制——各验证层均能发现前层遗漏的缺陷。 |
| [^42] | [MDOBench: A Coding Benchmark for Multidisciplinary Design Optimization](https://arxiv.org/abs/2612.27619) | 该论文提出了MDOBench，这是首个包含66个多学科设计优化问题的编程基准测试，用于评估大语言模型实现和求解中等至高维MDO问题的能力。 |
| [^43] | [TC-Next: Implement Profiles for a Plug-and-Play ISO 11783 Task Controller](https://arxiv.org/abs/2612.27617) | 提出 TC-Next 方案，通过一个基础配置文件、扁平化机具配置文件和可复用构建模块为 ISO 11783 任务控制器的设备描述引入类型化约束，实现即插即用的互操作性，并消除自主作业机器场景下因设备不兼容带来的安全与责任风险。 |
| [^44] | [SysWeaver: Mining User-space Utilities for Kernel Fuzzing](https://arxiv.org/abs/2612.27584) | SysWeaver提出了一种面向内核子系统的模糊测试方法，通过挖掘内核自带用户空间工具程序中蕴含的内核交互逻辑，自动合成高保真的C/C++测试工具，从而突破DSL表达系统调用序列的局限，探索内核深层代码路径。 |
| [^45] | [Auditing AI-Assisted Mathematical Formalization with Lean 4: A Case Study of Autonomy, Assisted Recovery, and Semantic Fidelity](https://arxiv.org/abs/2612.27579) | 该论文提出一种以 Lean 4 内核验证为核心的审计方法，将 AI 辅助数学形式化中的自主形式化、辅助恢复、内核认证与语义保真度分离评估，并通过一个25条目的正态-逆伽马变分瓶颈推导案例揭示：内核验证的证明并不保证对原始数学内容的保真度——自主形式化仅完成3/25条目，而辅助恢复可完成全部条目且仅依赖标准公理。 |
| [^46] | [acumen: optimizing package-specific agentic skills](https://arxiv.org/abs/2612.27552) | 该论文提出acumen框架，通过跨智能体模型的迭代定量评估来开发和优化面向特定软件包的智能体技能，并将其成功应用于Python富集分析包decoupler。 |
| [^47] | [Discovering Open Source Software for Social Good with LLM Agents: A Curated Dataset](https://arxiv.org/abs/2612.27548) | 本文提出一种基于大语言模型智能体的自动化流水线，用于从GitHub大规模发现并标注社会公益开源软件项目，对已知项目的识别率达93%，并经人工审查确认了450个新项目，从而构建了一个精选数据集。 |
| [^48] | [From Magnetic to Sticky: A Large-Scale Study of How Corporate Involvement Relates to OSS](https://arxiv.org/abs/2612.27547) | 通过对1,540个GitHub项目的大规模分析，研究发现企业参与程度决定了开源项目“由谁构建及如何工作”——高企业参与项目社区稳定但封闭、难以吸引和留住新贡献者——而对“构建什么”没有影响。 |
| [^49] | [Penro Loop: The Endless Ascent Inside a Finite Context Window](https://arxiv.org/abs/2612.27532) | Penro Loop是一种无需训练的上下文自管理方法，让智能体模型自主决定何时整理上下文、保留哪些内容，并通过多级摘要目录按需召回原文，从而在削减推理成本的同时提升多轮任务的准确率。 |
| [^50] | [Robustness Evaluation of LLMs Unlearning: An Empirical Study of Forgotten Knowledge Recovery with RECAP](https://arxiv.org/abs/2612.27494) | 提出了RECAP鲁棒性评估协议，实证证明黑盒对抗性探测能够恢复大语言模型在标准评估下被认为已遗忘的知识，揭示了现有机器遗忘方法在对抗攻击下的脆弱性。 |
| [^51] | [Automating Environment Configuration and Execution in Hardware-Dependent Test Suites: An Empirical Study](https://arxiv.org/abs/2612.27290) | 该实证研究聚焦于以Android相机图像测试套件（ITS）为代表的硬件依赖型测试，探索环境配置与测试执行过程的自动化，以减少对手动物理设置和半自动操作的依赖。 |
| [^52] | [Prospector: Synthesizing Log Alerting Rules with LLMs](https://arxiv.org/abs/2612.27255) | PROSPECTOR通过解耦架构，利用LLM在离线阶段将海量日志提炼为模板并自动生成告警规则，再以优化的流式查询高速执行，从而在避免逐条日志LLM推理成本和延迟的情况下实现故障自动检测。 |
| [^53] | [User-Intent Alignment in Text-to-SQL: Comparing Business-Intent and SQL-Realisation Clarification](https://arxiv.org/abs/2612.27249) | 该论文比较了 Text-to-SQL 中数据库对接前的业务意图澄清（BIF）与对接中的 SQL 实现澄清（SIF），发现二者分别解决不同层面的意图歧义，组合使用可将 BIRD 执行准确率提升至 65.71%，显著优于单独使用。 |
| [^54] | [Making Participation Consequential: A Longitudinal Case Study of Traceable Responsible-AI Governance in a Mobility SME](https://arxiv.org/abs/2612.27247) | 该论文通过一家出行领域中小企业的纵向案例研究，将利益相关者的AI伦理关切转化为七项ORRI原则，并构建了包含18项指标的评估框架，实现了对负责任AI治理在工程实践与组织中采纳情况的可追溯评估。 |
| [^55] | [Representation Matters: Multi-View Code Representations for More Effective AI-Assisted Refactoring Detection](https://arxiv.org/abs/2612.27236) | 本文证明在模型架构不变的前提下，仅通过融合序列与结构两种代码表示（多视图拼接嵌入），即可显著提升AI辅助重构检测的精确性与稳定性。 |
| [^56] | [Codar-Bio-Bench: Evaluating Autonomous Agents on Open-Ended Bioinformatics Studies with Evidence-Grounded Multimodal Scoring](https://arxiv.org/abs/2612.25928) | Codar-Bio-Bench 是一个包含 20 项开放式生物信息学研究任务的基准，通过多模态评审器核查智能体的报告、图表与证据引用，实现了无需唯一参考答案的基于证据的自主智能体评估，并揭示了不同智能体与模型间约 34.6 分的性能差距。 |
| [^57] | [PDF Looker Pro: an open-source annotating PDF reader and document editor](https://arxiv.org/abs/2612.25222) | 本文介绍了开源桌面 PDF 阅读器与编辑器 PDF Looker Pro，其 PDF 层用 TypeScript 从零编写、仅依赖 pdf.js 渲染引擎，并总结了实现直接写入 PDF 的注释与编辑功能时必须遵守的三个关键不变量。 |
| [^58] | [Creators, Turtles and Puppeteers: Three Axes of Runtime Reflection for Simpler, Safer Computing](https://arxiv.org/abs/2612.24412) | 论文提出一种反射式架构，通过区分求值阶段、实现层与控制平面这三个反射轴，可自动为每个程序同时提供正交持久化、进程迁移、实时重优化、动态升级与细粒度能力安全等特性，从而显著简化软件开发。 |
| [^59] | [ADAGE: Automated Discovery of Auto-Bidding via Blueprint Graph Evolution with a Wiki Knowledge Base](https://arxiv.org/abs/2612.10949) | 该论文提出ADAGE，首次将LLM驱动的算法发现端到端应用于自动出价领域，以蓝图图（元设计与计算图的结合）作为演化候选在图层面进行修改，并利用维基知识库系统化组织与复用搜索经验，从而实现自动出价算法的自动化发现。 |
| [^60] | [Governing Model Weight Files: Identity, Declared Edits, Revision Records and a Runtime Watch](https://arxiv.org/abs/2612.08178) | Selvedge 是一个不依赖任何 GPU 库或机器学习框架的 Rust 工具包，通过文件身份记录、变更报告与声明式字节级编辑、带强制规则的修订账本以及运行时监控，为 GGUF 和 safetensors 模型权重文件提供完整的治理能力。 |
| [^61] | [SAFE-IR: Evidence-Constrained Authorization for Agentic Incident Recovery](https://arxiv.org/abs/2612.05996) | 该论文提出SAFE-IR系统，通过确定性的证据约束修复授权（ECRA）门控机制，依据遥测完整性、症状佐证和操作风险对语言模型智能体提出的事件修复方案进行放行、拒绝或转人工审批，从而在提升安全性的同时揭示了恢复效率的权衡。 |
| [^62] | [StatePortal: Agentic Checkpoint Synthesis for Testing Deep States in Interactive Software](https://arxiv.org/abs/2611.23257) | StatePortal 提出了一种智能体方法，能从自然语言测试用例和只读源码中自动合成可版本化、可重放的检查点，从而解决交互式 GUI 软件测试中反复到达深层状态的成本瓶颈。 |
| [^63] | [FastCI: Efficient GPU-Intensive CI for LLM Training Frameworks](https://arxiv.org/abs/2610.01967) | FastCI通过利用运行时证据选择并剪枝测试、优先调度高风险测试以及优化测试工作负载，显著提升了大语言模型训练框架中GPU密集型持续集成的效率。 |
| [^64] | [Do Agent Benchmarks Do What They Say? An Executable-Contract Audit of Tool-Using Agent Environments](https://arxiv.org/abs/2609.37315) | 该论文提出将工具接口声明视为可执行契约来审计工具使用型智能体基准测试，发现基准测试盲目信任模拟工具的执行结果，并揭示了现有审计方法对隐藏在分数之下的工具缺陷普遍存在漏检问题。 |
| [^65] | [SpecRead: A Benchmark for Measuring Whether Language Models Understand Hardware Specifications](https://arxiv.org/abs/2609.33699) | SpecRead是一个将硬件规格理解能力与代码生成能力分离的新基准测试，通过针对OpenTitan IP模块的四类题目（精确检索、跨章节推理、矛盾检测和规格-RTL一致性检查）来评估大语言模型对硬件规格的真实理解程度。 |
| [^66] | [Harness Engineering in LLM Tool Use via Agent-Native Reusable Tool Primitives](https://arxiv.org/abs/2609.01736) | 提出以自然语言取代API模式作为工具调用接口的“工具原语”设计，并构建包含25,519个函数的集中式仓库ToolFace供LLM在推理时动态检索工具，从而解决多步多轮推理脆弱及大规模工具目录下性能退化的问题。 |
| [^67] | [DevicesWorld: Benchmarking Cross-Device Agents in Heterogeneous Environments](https://arxiv.org/abs/2607.13465) | 该论文提出了首个面向异构环境的大规模可执行跨设备协调基准DevicesWorld，涵盖移动、桌面和物联网环境中的5,894个任务，实验表明现有最佳智能体的任务成功率（40.00%）远低于人类水平（84.00%）。 |
| [^68] | [Before Autonomy Takes Control: Software Testing in Robotics](https://arxiv.org/abs/2602.02293) | 该论文通过将286篇机器人测试论文映射到软件测试理论，揭示了系统级测试占主导地位而测试规划与需求可追溯性记录不足的问题，并提出了系统化报告机器人软件测试的模板。 |

# 详细

[^1]: LLM智能体框架中的自诱导活锁

    Self-Induced Livelock in LLM Agent Harnesses

    [https://arxiv.org/abs/2612.29384](https://arxiv.org/abs/2612.29384)

    该论文首次识别并定义了LLM智能体框架中的“自诱导活锁”故障模式——上下文压缩与文件重读相互触发形成无限循环，并提出基于校准测量的预测方法，成功预测了62次结果中的60次，且在六个已发布的框架中复现了该问题。

    

    编程智能体可能已经读取了正确的文件，却始终无法同时看到它们。智能体框架负责调用语言模型并运行其工具。为了缩短对话，框架会用一份摘要替换较旧的消息。这种压缩操作可能会丢弃模型所需的某个文件，而重新读取该文件又会触发另一次压缩，从而丢弃另一个不同的文件。我们用一个脚本来替代模型——该脚本会读取缺失的文件，并在文件就位后立即执行操作。我们将连这种简单脚本都无法逃脱的循环称为“自诱导活锁”。我们的分析揭示了摘要中已完成步骤的列表何时会为下一步骤留下过少的空间。基于框架代码和一次校准运行中测得的请求大小，我们预测了哪些设置能让脚本顺利完成。在测试新的文件数量或大小之前预先登记的预测，与62个结果中的60个相符。我们在选定的设置下，于六个已发布的框架中复现了这种循环。其中四个框架一直循环，直到我们的计时器超时（180秒……）

    arXiv:2612.29384v1 Announce Type: cross  Abstract: A coding agent can read the right files yet never see them together. Its harness calls the language model and runs its tools. To shorten the conversation, the harness replaces older messages with a summary. This compaction can discard a file the model needs. Reading it again can trigger another compaction that discards a different file. We replaced the model with a script that reads missing files and acts as soon as they are present. We call a cycle that traps even this script a self-induced livelock. Our analysis shows when a summary's list of completed steps leaves too little space for the next step. From harness code and request sizes measured in a calibration run, we predicted which settings would let the script finish. Predictions registered before testing new file counts or sizes matched 60 of 62 outcomes. We reproduced loops in six released harnesses at selected settings. Four kept looping until our timers expired (180 seconds i
    
[^2]: BESSER方法：一种面向可靠智能体开发的低代码工作流

    The BESSER method: a Low-Code Workflow for Reliable Agentic Development

    [https://arxiv.org/abs/2612.29338](https://arxiv.org/abs/2612.29338)

    论文提出BESSER混合智能体低代码开发工作流：由智能体将自然语言需求转化为可审查模型和生成请求，确定性生成器产出应用基线，仅将模型无法表达的剩余功能交由编码智能体补全，从而兼顾代码的可靠性与可预测性。

    

    低代码平台能够从模型生成可靠的代码，但其建模语言无法表达所有需求，且需要一定的技术专业知识；而基于大语言模型（LLM）的编码智能体虽然可以通过自然语言输入实现任何需求，但代价是可预测性下降和token消耗。我们提出了一种混合智能体低代码开发的工作流，该工作流确定性地生成应用模型所能表达的一切内容，仅将剩余部分委托给编码智能体。智能体将用户的自然语言需求转化为可审查的模型和生成请求，差距分析将该请求与生成器库的能力进行匹配，确定性生成产出应用基线，智能体再用生成器未覆盖的功能对其进行补充。为支持差距分析，我们定义了生成请求的元模型，用于描述所请求的组件、能力等（摘要在此处截断）。

    arXiv:2612.29338v1 Announce Type: new  Abstract: Low-code platforms generate reliable code from models, but their modeling languages cannot express every requirement and require some technical expertise, whereas LLM-based coding agents can implement any requirement from natural language inputs at the cost of predictability and tokens. We present a workflow for hybrid agentic low-code development that generates deterministically everything the application models can express, and delegates only the remainder to a coding agent. An agent turns the user's requirements in natural language into reviewable models and a generation request, gap analysis matches this request against the capabilities of a library of generators, deterministic generation produces the baseline of the application, and the agent complements it with the functionality that the generators do not cover. To support gap analysis, we define a metamodel for generation requests that describes the requested components, capabilit
    
[^3]: 可执行契约与版本选择决定人工智能代理的能力保持

    Executable contracts and version selection govern capability retention in artificial intelligence agents

    [https://arxiv.org/abs/2612.29296](https://arxiv.org/abs/2612.29296)

    论文提出TENET可执行契约框架，通过类型化六元组记录、正交密码哈希解耦计算身份与资格认证权，并强制部署选择与回滚门控，有效解决AI代理跨会话交接科学控制软件时丢失已验证物理能力的问题，在模拟机械臂实验中将血统中期能力损失从419降至7。

    

    在孤立会话之间交接科学控制软件的人工智能代理，即使归档了每一个修订版本，仍可能丢失经过验证的物理能力。基于OmniForge构建，我们形式化了TENET——一个可执行契约框架，它将每个可迁移程序绑定到一个类型化的六元组记录，通过正交密码哈希将计算身份与资格认证权解耦，并强制执行部署选择和回滚门控。在1,753个冻结程序和1,358,528次模拟机械臂重放的实验中，仅靠目录过滤，尽管两端各有246次通过，1,824个目标中只有1个在五代传承中保持不中断。在冻结档案上采用统一的八目标验证选择，使TENET的扩展模型相对于工具图的优势从33.07个百分点缩小至4.69个百分点，而每次交接的连续性门控在3,770个端点通过任务中，将血统中期的损失从419降至7。正交化操作……（摘要原文在此处被截断）

    arXiv:2612.29296v1 Announce Type: new  Abstract: Artificial intelligence agents handing over scientific control software across isolated sessions can archive every revision yet still lose verified physical capability. Built atop OmniForge, we formalize TENET, an executable-contract framework that binds each transferable program to a typed six-tuple record, decouples computational identity from qualification authority via orthogonal cryptographic hashes, and enforces deployment selection and rollback gating. Across 1,753 frozen programs and 1,358,528 simulated robot-arm replays, catalogue filtering alone left only 1 of 1,824 targets uninterrupted across five generations despite 246 passes at both endpoints. Uniform eight-target validation selection on frozen archives narrowed TENET's extended-model lead over a tool graph from 33.07 to 4.69 percentage points, while per-handover continuity gating cut mid-lineage losses from 419 to 7 across 3,770 endpoint-passing tasks. Orthogonalizing ope
    
[^4]: 人在回路已死：软件开发中人类角色的愿景

    Human-in-the-Loop Is Dead A Vision for the Human Role in Software Development

    [https://arxiv.org/abs/2612.29262](https://arxiv.org/abs/2612.29262)

    本文通过对比使用生成式人工智能辅助的Scrum团队与软件工厂的思想实验，探讨了当“人在回路”检查因认知过载而不可行、验证被自动化后，软件开发如何仍能保持以人为本这一核心问题。

    

    生成式人工智能支持许多软件开发任务，例如细化用户故事、估算工作量以及生成代码和测试，这在实践中提高了开发产出。开发人员检查生成式人工智能所采取的每一步，这被称为“人在回路”，从而使他们保持对产品的控制并对其负责，让软件开发始终保持以人为本。然而，随着产出的增长，这种检查可能导致认知过载，甚至可能变得不可行。因此，一些从业者已经开始将验证环节也自动化，即所谓的“软件工厂”。既然人类不再需要检查每一步，软件开发如何还能保持以人为本就变得不明确。在这篇愿景论文中，我们通过一个思想实验来探讨这一问题：在这个实验中，一家假想的公司先由一个将生成式人工智能作为助手的Scrum团队构建同一功能，然后再由一个软件工厂来构建。

    arXiv:2612.29262v1 Announce Type: new  Abstract: Generative AI (GenAI) supports many software development tasks, such as refining user stories, estimating effort, and generating code and tests, which increases development output in practice. Developers check every step GenAI takes, known as human-in-the-loop, and thereby remain in control of the product and accountable for it, which keeps software development human-first. As output grows, however, this checking can lead to cognitive overload and might become infeasible. Some practitioners have therefore begun to automate the verification as well, in what they call software factories. Since humans then no longer need to check every step, it becomes unclear how software development can still be human-first. In this vision paper, we explore this question through a thought experiment, in which an imagined company builds the same feature first with a Scrum team that uses GenAI as an assistant and then with a software factory. From this comp
    
[^5]: 面向早期反馈与强化学习奖励的演化代码状态生成式验证

    Generative Verification of Evolving Code States for Early Feedback and RL Rewards

    [https://arxiv.org/abs/2612.29253](https://arxiv.org/abs/2612.29253)

    提出了CodeVerifier，一种在最终测试之前对演化中的代码状态进行评判的生成式验证器，通过输出推理依据、修复相关代码行区域和判定结论，为代码生成提供早期反馈，并可作为强化学习的可复用奖励信号。

    

    在竞技编程和仓库级工程中的代码生成，本质上是对代码状态的一系列决策，包括完整程序、进行中的编辑以及仓库补丁。当策略在行动之前能够获得可靠反馈时，基于可验证奖励的强化学习可以在示范数据之外进一步改进这些决策。然而在大规模场景下，简短的测试前缀使得候选代码难以区分优劣，更深入的测试套件则带来漫长的延迟尾部，中间编辑状态缺乏可运行的入口点，而在每一步都调用前沿模型进行判断的成本又过于高昂。我们通过 CodeVerifier 将这种缺失的反馈转化为可复用的信号——这是一个生成式验证器，能够在最终测试之前评判代码状态，输出推理依据、与修复相关的代码行区域以及判定结论。执行结果可以揭示某个状态是否成功，而成功的修复则能表明失败状态需要修改的位置；一个两阶段的流程将这些证据投影为结构化目标，并对判定结论和行区域进行优化……

    arXiv:2612.29253v1 Announce Type: new  Abstract: Code generation in competitive programming and repository-level engineering is a sequence of decisions over code states: complete programs, ongoing edits, and repository patches. Reinforcement learning with verifiable rewards improves these decisions beyond demonstrations when the policy gets reliable feedback before acting. At scale, short test prefixes leave candidates tied, deeper suites incur long latency tails, intermediate edits lack runnable entry points, and querying frontier models at every step is too costly. We turn this missing feedback into a reusable signal with CodeVerifier, a generative verifier that judges code states before final testing, outputting a rationale, repair-relevant line regions, and a verdict. Execution outcomes show whether a state succeeds, and successful repairs show where a failed state must change; a two-stage procedure projects this evidence into structured targets and optimizes verdicts and regions w
    
[^6]: 虚拟准备与调试的阶段特定评估——两个工业案例

    Phase-specific evaluation of Virtual Preparation and Commissioning - Two industrial cases

    [https://arxiv.org/abs/2612.29230](https://arxiv.org/abs/2612.29230)

    该研究通过沃尔沃汽车的两个工业案例，评估了在不同项目阶段引入虚拟准备与调试工作对虚拟调试成果的影响。

    

    当在工业生产系统的实施项目中引入虚拟调试时，需要将预期的验证工作与模型准备以及最终数字资产的交付一并考虑。这一更广泛的虚拟工程工作被称为虚拟准备与调试（VPC）。本文考察了沃尔沃汽车公司的两个工业项目，以研究这些准备工作中的差异如何与虚拟调试的成果相关。其中一个项目从最早的前期研究阶段就包含了虚拟工作，并在采购文件中对验证和模型交付提出了要求；而在另一个项目中，承包商是在可用的安装周期被缩短后才引入虚拟测试的。研究利用项目记录和访谈来比较两种方案的表现，并通过VC框架级别来描述各自的技术范围。两个项目都达到了其缩短的……（摘要原文在此处被截断）

    arXiv:2612.29230v1 Announce Type: new  Abstract: When Virtual Commissioning (VC) is introduced in an implementation project for industrial production systems, the intended verification work needs to be considered together with the preparation of models and the delivery of the resulting digital assets. This broader virtual engineering work is referred to as Virtual Preparation and Commissioning (VPC). This paper examines two industrial projects at Volvo Cars to investigate how differences in these preparations relate to the outcome of VC. One project included virtual work from the earliest prestudy phase, with requirements for verification and model delivery in the procurement documents. In the other, the contractor introduced virtual testing after the available installation window was shortened. Project records and interviews are used to compare the performance of the respective setups, while VC Framework Levels describe the respective technical scope. Both projects met their shortened
    
[^7]: CuVerFlo：一个用于生成形式化验证的 Rust CUDA 内核的智能体框架

    CuVerFlo: An Agentic Harness for Generating Formally Verified Rust CUDA Kernels

    [https://arxiv.org/abs/2612.29125](https://arxiv.org/abs/2612.29125)

    提出了 CuVerFlo 智能体框架，通过结合受信任的浮点公理库 kfloat 与受信任的 GPU 执行模型，并利用 Verus 的反馈指导智能体迭代完善内核及其证明，从而对 LLM 智能体生成的 Rust CUDA 内核进行形式化验证。

    

    Rust 被越来越多地用于开发 CUDA 内核。实现这些内核需要大量的工程工作，这促使人们使用大语言模型（LLM）编码智能体。然而，智能体生成的内核中的缺陷可能会悄然破坏数值结果，这在模型训练中是一个严重的风险。因此，我们寻求对智能体生成的 Rust CUDA 内核满足其规范进行形式化验证。Verus 是完成这项任务的天然选择，但验证这些内核需要对其单精度算术和并行执行进行建模。此外，智能体可能会绕过证明义务，且编译后的内核可能偏离所建模的行为。为了解决这些挑战，我们引入了 CuVerFlo，这是一个智能体框架，它将 kfloat（一个受信任的浮点公理库）与受信任的 GPU 执行模型相结合。该框架利用 Verus 的反馈来指导智能体完善内核及其证明，并拒绝规范变更……

    arXiv:2612.29125v1 Announce Type: cross  Abstract: Rust is increasingly used to develop CUDA kernels. Implementing these kernels requires substantial engineering effort, motivating the use of large language model (LLM) coding agents. However, bugs in agent-generated kernels can silently corrupt numerical results, a serious risk in model training. We therefore seek to formally verify that agent-generated Rust CUDA kernels satisfy their specifications. Verus is a natural choice for this task, but verifying these kernels requires models of their single-precision arithmetic and parallel execution. Moreover, agents may bypass proof obligations, and compiled kernels may deviate from the modeled behavior. To address these challenges, we introduce CuVerFlo, an agentic harness that combines kfloat, a library of trusted floating-point axioms, with a trusted GPU execution model. The harness uses Verus feedback to guide the agent as it refines the kernel and its proof, rejects specification change
    
[^8]: 建模模板：一种面向工程师和智能体的开放、面向对象的建模语言

    Modelling Templates: an open, object-oriented modelling language for engineers and agents

    [https://arxiv.org/abs/2612.29043](https://arxiv.org/abs/2612.29043)

    本文提出开放的面向对象建模语言Modelling Templates（.mt），以取代封闭的专有模型格式，使工程师和AI智能体能够直接、完整地读取与集成工程模型。

    

    产品开发依赖于由专有文件所拥有的模型描述，且只能通过供应商接口访问。基于知识的工程、设计优化和产品生命周期管理在这些描述之上构建了大量自动化，但每一次集成仍然只是一个针对无法完全读取的模型的适配器。智能体框架——其中语言模型通过工具执行工程任务——很可能成为下一个集成层，而在封闭模型上，它们只会增加更多的适配器。本文主张模型描述必须改变，并介绍了建模模板，这是一种面向工程模型的开放、面向对象的建模语言，具有声明式类、继承与可替换组件、带物理单位的类型化端口、类库以及单一文本源的同步视图。用户自定义的类享有与库类同等的保证，连接是显式且类型化的，结构……

    arXiv:2612.29043v1 Announce Type: cross  Abstract: Product development rests on model descriptions owned by proprietary files and reachable only through vendor interfaces. Knowledge-based engineering, design optimisation and product lifecycle management have built considerable automation on these descriptions, but every integration remains an adapter to a model it cannot fully read. Agent harnesses, in which language models carry out engineering tasks through tools, are likely to become the next integration layer, and on closed models they only add adapters. This paper argues that the model description must change and introduces Modelling Templates (.mt), an open, object-oriented modelling language for engineering models with declarative classes, inheritance and replaceable components, typed ports with units, class libraries and synchronised views of one textual source. User-defined classes receive the same guarantees as library classes, connections are explicit and typed, the structur
    
[^9]: 开源软件开发中的托管式协作

    Stewarded Collaboration in Open Source Software Development

    [https://arxiv.org/abs/2612.29039](https://arxiv.org/abs/2612.29039)

    本报告通过定量案例分析揭示了“单一实现型托管者”如何通过其下游功能部署间接影响上游开源项目的协作，区别于直接控制项目开发、可能损害志愿者社区的传统托管模式。

    

    本报告是数字基础设施洞察基金资助项目“FOSS工程流程与代码分类的社会技术影响”的最终报告。在自由/开源软件（FLOSS）领域，许多企业和非营利组织作为组织托管者承担着项目开发的责任。已有研究表明，当托管者对项目开发工作施加直接控制时，可能会破坏项目的贡献者社区并驱离志愿者。然而，并非所有托管行为都会直接指挥项目开发。单一实现型托管者通过对目标FLOSS库进行自身的下游实现，来控制该FLOSS库以何种方式、在何时部署给用户。为了更好地理解这种独特的组织模式如何间接塑造项目开发，我们考察了单一实现型托管者的下游功能部署对上游FLOSS协作的影响。在一项定量案例分析（中）……

    arXiv:2612.29039v1 Announce Type: new  Abstract: Final report for Digital Infrastructure Insights Fund grant "The Sociotechnical Repercussions of FOSS Engineering Processes and Code Classification". In Free/Libre and Open Source Software (FLOSS), many firms and nonprofits take responsibility for projects' development as organizational stewards. Prior work shows that when stewards exert direct control over project development work, they can undermine the project's contributor community and drive away volunteers. However, not all steward actions directly command project development. Single-implementation stewards control how and when the FLOSS library is deployed to users through their own downstream implementation of the focal FLOSS library. To better understand how this unique organizational model indirectly shapes project development, we examined the influence of single-implementation stewards' downstream feature deployments on upstream FLOSS collaboration. In a quantitative case anal
    
[^10]: 生成式AI兴起背景下对新人的回应：从首次Pull Request到后续贡献

    Responses to Newcomers amid the Rise of Generative AI: From First Pull Requests to Subsequent Contributions

    [https://arxiv.org/abs/2612.28893](https://arxiv.org/abs/2612.28893)

    该研究通过对718个GitHub仓库中超过26.6万名新人的首次PR及其收到回应的大规模分析，首次系统考察了生成式AI审查工具兴起背景下，AI回应能否像人类回应一样促进开源新人的后续持续贡献。

    

    开源项目依赖于新人的持续涌入，然而许多新人仅贡献一次。对新人的首次拉取请求（PR）的回应长期以来与其后续贡献密切相关，但生成式AI（GenAI）审查工具正日益承担起提供这类回应的角色。目前尚不清楚GenAI的回应是否能像人类回应那样帮助新人。我们分析了718个GitHub仓库中266,584名新人的首次PR，将基线期（2023年1月至2024年7月）与近期（2025年1月至2026年7月）进行对比。我们按回应者类型对PR创建后31天内发布的1,018,907条回应进行分类，并对其所提供的支持进行了编码。对于近期数据，我们将新人在同一仓库内12周内提交的后续PR与其在提交前收到的回应相关联。在回应覆盖面方面，收到任何回应的新人比例保持稳定（88.0% vs. 87.4%），但收到（原文在此处截断）。

    arXiv:2612.28893v1 Announce Type: new  Abstract: Open source projects depend on a steady influx of newcomers, yet many contribute only once. The response to a newcomer's first pull request (PR) has long been linked to their subsequent contributions, but generative AI (GenAI) review tools are increasingly providing such responses. It remains unclear whether GenAI responses can help newcomers as human responses do. We analyzed the first PRs of 266,584 newcomers to 718 GitHub repositories, comparing a baseline period (January 2023-July 2024) with a recent period (January 2025-July 2026). We classified 1,018,907 responses posted within 31 days of PR creation by responder type and coded the support they provided. For the recent period, we linked subsequent PRs opened in the same repository within 12 weeks to the responses newcomers had received before opening them. For response reach, the share of newcomers who received any response remained stable (88.0% vs. 87.4%), but the share who recei
    
[^11]: 面向编程代理的历史感知与范围受限的技能演化

    History-Aware and Scope-Constrained Skill Evolution for Coding Agents

    [https://arxiv.org/abs/2612.28888](https://arxiv.org/abs/2612.28888)

    该论文针对编程代理知识自我演化中因忽视更新历史与适用范围而导致的知识退化和跨仓库污染问题，提出了一种历史感知且范围受限的技能演化方法，使知识在受限范围内随代码仓库协同演化。

    

    基于大语言模型（LLM）的编程代理在自动化软件工程领域已取得显著进展，近期研究进一步使其能够从已完成的任务轨迹中积累可复用的知识。然而，随着代码仓库持续演化，积累的知识可能变得过时，甚至在新任务上误导代理，因此知识有必要随仓库一同演化。现有的知识自我演化方法通常仅基于知识的当前状态和新获取的经验来更新知识，既忽视了连续更新的历史，也忽视了知识保持适用的范围。这导致了知识退化问题，即反复更新使知识日益冗余或过于任务特定；以及跨仓库污染问题，即仓库特定的经验被不恰当地用于修改超出其适用范围的知识。为了解决这些局限性，我们提出……

    arXiv:2612.28888v1 Announce Type: new  Abstract: Large language model (LLM)-based coding agents have made substantial progress in automated software engineering, and recent studies further enable them to accumulate reusable knowledge from completed task trajectories. However, as code repositories continuously evolve, accumulated knowledge may become outdated or even mislead agents on new tasks, making it necessary for knowledge to evolve alongside the repository. Existing knowledge self-evolution methods typically update knowledge based on its current state and newly acquired experience, overlooking both the history of successive updates and the scope within which knowledge remains applicable. This leads to knowledge degeneration as repeated updates make knowledge increasingly redundant or overly task-specific, and cross-repository contamination as repository-specific experience is inappropriately used to modify knowledge beyond its applicable scope. To address these limitations, we pr
    
[^12]: TwinEnv-Bench：通过反事实评估软件智能体的被动与主动环境适应能力，超越“温室”沙箱

    TwinEnv-Bench: Beyond Greenhouse Sandboxes via Counterfactual Evaluation of Reactive and Proactive Environment Adaptation in Software Agents

    [https://arxiv.org/abs/2612.28863](https://arxiv.org/abs/2612.28863)

    提出反事实基准TwinEnv-Bench，通过基线与单变量变化的成对Linux沙箱评估软件智能体的环境适应能力，揭示前沿模型99.0%的基线能力在环境变化下崩塌至48.3%，暴露了训练与推理环境错配的严重隐患。

    

    现代软件和终端智能体在具有宽松默认配置的统一“温室”容器中进行后训练和评估，由此产生了结构性的训练-推理环境错配，掩盖了模型能否真正适应异构主机这一问题。我们提出了TwinEnv-Bench，这是一个包含93个脚本、系统和数据工程任务的反事实基准。这些任务在完全相同的显式契约提示、工作区和主机隔离验证器条件下，成对部署于基线环境与单变量变化的Linux沙箱中，从而将“会浮现错误的交互暴露型变化”与“样本静默但主机可发现的部署潜伏型变化”进行对比。在九个前沿模型和5,022条配对轨迹上的实验显示，99.0%的基线能力崩塌至48.3%的端到端目标Pass@1和33.6%的严格三次运行可靠性，且零次出现反向转变；失败的潜伏型运行会以基线努力水平提前退出，而57.0%的探测失败仍然未能成功……

    arXiv:2612.28863v1 Announce Type: new  Abstract: Modern software and terminal agents are post-trained and evaluated inside uniform "greenhouse" containers with permissive defaults, creating a structural train-inference environment mismatch that hides whether models can genuinely adapt to heterogeneous hosts. We introduce TwinEnv-Bench, a counterfactual benchmark of 93 scripting, systems, and data-engineering tasks paired across baseline and single-variable shifted Linux sandboxes under identical explicit-contract prompts, workspaces, and host-isolated verifiers, contrasting error-surfacing interactive-exposed shifts against sample-silent yet host-discoverable deployment-latent shifts. Across nine frontier models and 5,022 paired trajectories, 99.0% baseline competence collapses to 48.3% End-to-End Target Pass@1 and 33.6% strict three-run reliability with zero reverse transitions, as failing latent runs exit prematurely at baseline effort while 57.0% of probed failures still fail to tra
    
[^13]: 超越固定评分标准：一种由LLM逐题编写的数学图形验证器

    Beyond Fixed Rubrics: An LLM-Written Per-Problem Verifier for Math Diagrams

    [https://arxiv.org/abs/2612.28801](https://arxiv.org/abs/2612.28801)

    该论文提出让LLM逐题编写数学图形的验证属性与检查代码，并只在代码与LLM双重确认违规时才拒绝图形，从而突破以往固定评分标准在大规模验证数学图形正确性上的局限。

    

    大语言模型（LLM）在教育领域被广泛应用，如今它们已经能够为数学题目绘制图形。然而，瓶颈在于如何大规模地验证每张图形是否正确。先前的工作（如 DiagramIR）使用固定的评分标准：无论图形展示的是什么内容、题目要求的是什么，它都检查相同的属性。我们则让 LLM 为每道题编写检查规则，分为三步：首先列出正确图形必须满足的属性，然后为检查每个属性编写代码，最后对代码报告为违反的每个属性进行复核。只有当代码和 LLM 都判定某属性被违反时，该图形才会被拒绝。但这些属性和代码本身也是由 LLM 编写的，它们可能出错。我们测试了 Claude Opus 5 为 225 道学校几何题所编写的检查规则。我们借鉴了软件验证领域的两个工具：空洞性检测（vacuity detection），用于找出在任何情况下都能通过……（原文摘要至此截断）

    arXiv:2612.28801v1 Announce Type: cross  Abstract: Large language models (LLMs) are widely used in education, and they can now draw the diagrams for mathematics problems. However, the bottleneck is verifying, at scale, that each diagram is correct. Prior work such as DiagramIR uses a fixed rubric: it looks for the same properties, regardless of what the diagram shows or what the problem asks for. We instead let an LLM write the checks for each problem, in three steps: it first lists the properties a correct diagram must have, then writes code for checking each property, and finally re-checks every property that the code reports as violated. A diagram is rejected only when the code and the LLM both find a property violated. But the properties and the code are themselves written by an LLM, and they can be wrong. We test the checks that Claude Opus 5 writes for 225 school-geometry problems. We borrow two tools from software verification: vacuity detection, which finds checks that pass on 
    
[^14]: CAUSA：在多模型架构中将不确定性需求追溯至源修订

    CAUSA: Tracing Uncertainty Requirements to Source Revisions in Multi-Model Architectures

    [https://arxiv.org/abs/2612.28661](https://arxiv.org/abs/2612.28661)

    CAUSA让各团队声明限制架构量变化的不确定性需求，审计其矛盾与冗余，跨模型将违规追溯到来源与关系路径并量化各来源的贡献，从而告诉架构师哪个团队需要降低多少不确定性、以及何种允许的来源修订足以满足需求。

    

    多模型架构通过由不同团队拥有的相互关联的模型来描述系统，组件属性中的不确定性会沿着模型间的关系传播，进而影响由其他模型的值推导出的量。当这种不确定性超出需求所允许的范围时，一致性检查能够检测到违规，影响分析能够识别出波及该违规的来源，但两者都无法告诉架构师：哪个团队必须降低哪个不确定性、需要降低多少，或者是否存在某种允许的修改足以解决问题。我们提出了CAUSA：各团队在其中声明不确定性需求，以限制某个架构量可以变化的幅度。CAUSA对这些需求进行矛盾与冗余审计，将每个违规跨模型追溯至导致它的来源与关系路径，量化每个来源的贡献，并判断对来源不确定性的允许修订是否能够满足该需求。为此，CAUSA传播来源……（原文摘要在此处截断）

    arXiv:2612.28661v1 Announce Type: new  Abstract: Multi-model architectures describe a system through related models owned by different teams, and uncertainty in component properties propagates across their relations into quantities that one model derives from values in others. When this uncertainty exceeds what a requirement allows, conformance checking detects the violation, and impact analysis identifies the sources that reach it, but neither tells the architect which team must reduce which uncertainty, by how much, or whether any permitted change suffices. We present CAUSA, in which teams declare uncertainty requirements that limit how much an architectural quantity may vary. CAUSA audits these requirements for contradictions and redundancy, traces each violation across models to the sources and relation paths that cause it, quantifies each source's contribution, and decides whether permitted revisions of source uncertainty can meet the requirement. To this end, CAUSA propagates sou
    
[^15]: 智能体数据集成：迈向理解智能体生成的代码

    Agentic Data Integration: Towards Understanding Agent-generated Code

    [https://arxiv.org/abs/2612.28639](https://arxiv.org/abs/2612.28639)

    本文提出 MaDI-Lens 方法，通过将智能体生成的数据集成代码分解为功能组件，帮助数据工程师理解智能体实现、尝试及放弃的数据集成技术，从而解决智能体生成流水线难以解释的问题。

    

    诸如 Claude Code 这样的编程智能体能够实现端到端的数据集成流水线，并针对特定的数据用例对其进行优化。我们在 MaDI-Bench 上的实验表明，智能体生成的流水线在性能上往往优于人类数据工程师设计的流水线。然而，这种性能优势是以可解释性为代价的：在我们的实验中，针对单个用例，智能体生成了约 900 行代码，分布在数十个文件中，且常常实现的是针对特定用例的既有数据集成技术的变体。这种编码风格和庞大的代码量使得人类数据工程师很难理解智能体究竟实现了哪些数据集成技术，以及在实现流水线的过程中尝试后又放弃了哪些技术。为了帮助数据工程师理解智能体生成的流水线，本文提出了 MaDI-Lens，这是一种将智能体生成的代码分解为功能组件的方法。

    arXiv:2612.28639v1 Announce Type: new  Abstract: Coding agents such as Claude Code can implement end-to-end data integration pipelines and optimize them for specific data use cases. Our experiments with MaDI-Bench showed that agent-generated pipelines often outperform pipelines designed by human data engineers. But the performance of agent-generated pipelines comes at the cost of explainability: For a single use case in our experiments, an agent produced around 900 lines of code across dozens of files, often implementing use-case-specific variants of established data integration techniques. The coding style and the sheer volume of code make it difficult for human data engineers to understand which data integration techniques the agent implemented and which techniques it tried and discarded in the process of implementing a pipeline. To support data engineers in understanding agent-generated pipelines, this paper presents MaDI-Lens, a method that decomposes agent-generated code into func
    
[^16]: 一个意图，多台机器：通过无AI代理实现对异构终端机群的基于上下文的闭环LLM编排

    One Intent, Many Machines: Context-Grounded, Closed-Loop LLM Orchestration of Heterogeneous Endpoint Fleets Through AI-Free Agents

    [https://arxiv.org/abs/2612.28507](https://arxiv.org/abs/2612.28507)

    本文提出Switchboard系统，通过中央LLM与终端上不含AI的轻量代理相结合，实现异构终端机群的对话式、上下文感知、按机器闭环的编排，解决了“一条命令套用所有机器”导致的失败与命令幻觉问题。

    

    真实机群的运维人员以“意图”来思考，例如“哪些机器无法安装监控代理更新，并把能装的那些机器修好”。而他们的工具却只能执行为单一操作系统、单一shell和某种预设状态编写的脚本。大语言模型（LLM）可以弥合这一差距。但是，为多台机器生成同一条命令的模型会在那些存在差异的机器上失效，而未被告知机器间差异的模型则会编造出在该机器上根本不存在的命令、参数标志和软件包。我们提出了Switchboard，一种用于异构终端机群的对话式、模型无关的编排设计。一个强大的中央LLM在工具调用框架内运行，将每个请求转化为一个执行计划、一个成功判定谓词，以及针对每个终端的一个闭环。终端上运行的是不含AI的小型代理：它们只负责执行shell命令并返回结构化结果。每次分发都携带请求标识符，并通过关联表将每个响应路由回……

    arXiv:2612.28507v1 Announce Type: cross  Abstract: Operators of real fleets think in intents, such as "which machines cannot take the monitoring-agent update, and fix the ones that can." Their tools think in scripts written for one operating system, one shell and one assumed state. Large language models (LLMs) can bridge this gap. But a model that writes one command for many machines fails on the machines that differ, and a model that is not told how a machine differs invents commands, flags and packages that do not exist there. We present Switchboard, a design for conversational, model-agnostic orchestration of heterogeneous endpoint fleets. A strong central LLM runs inside a tool-using harness and turns each request into a plan, a success predicate and one closed loop per endpoint. The endpoints run small agents that contain no AI: they execute shell commands and return structured results. Every dispatch carries a request identifier, and a correlation table routes each response back 
    
[^17]: Assayer：一种面向演化多智能体系统的自适用图格式

    Assayer: A Self-Applicable Graph Format for Evolving Multi-Agent Systems

    [https://arxiv.org/abs/2612.28472](https://arxiv.org/abs/2612.28472)

    该论文提出了具有显式编辑面的自适用图格式ITER及其运行时系统Assayer，使得多智能体工作流的演化修订能够在评估前依据允许的编辑路径进行受控检查，并通过对仓库修复、图像超分辨率和模型剪枝任务的实验验证了该格式捕捉提示词之外结构变更的能力。

    

    arXiv:2612.28472v1 公告类型：新 摘要：一个提议更改工作流的智能体可能会修改提示词、放宽门控条件或添加审查步骤。为了控制此类更改，我们需要一种表示方法，既能说明工作流如何运行，又能说明提议的修订可以更改哪些部分。我们提出了ITER，一种具有显式编辑面的图格式，以及它的运行时系统Assayer。候选方案可以在评估之前依据其父级允许的编辑路径进行检查。一个以ITER表示的固定演化器以相同格式提出、筛选和评估工作流，从而使该格式具备自适用性。在受控比较中，两个工作流消费相同的已记录模型响应并选择相同的路由键，却到达了不同的目的地。随后，我们分析了来自仓库修复、图像超分辨率和模型剪枝三次五代搜索的15个经过评估的修订。其中十个修订更改了提示词之外的组件。我们在父工作流上重放了一个修复问题的两个录制记录……

    arXiv:2612.28472v1 Announce Type: new  Abstract: An agent that proposes a change to a workflow might revise a prompt, relax a gate, or add a review step. To control such changes, we need a representation that says both how the workflow runs and which parts a proposed revision may change. We introduce ITER, a graph format with an explicit edit surface, and Assayer, its runtime. A candidate can be checked against its parent's allowed edit paths before evaluation. A fixed evolver expressed in ITER proposes, screens, and evaluates workflows in the same format, making the format self-applicable. In a controlled comparison, two workflows consume the same recorded model response and choose the same route key, yet reach different destinations. We then analyze 15 evaluated revisions from three five-generation searches in repository repair, image super-resolution and model pruning. Ten revisions changed components beyond prompts. We replayed two recordings of one repair issue on a parent workflo
    
[^18]: “请修复这个问题”：将任务委托给 GitHub Copilot 云代理的代价

    "Fix This, Please": The Price of Delegating Tasks to the GitHub Copilot Cloud Agent

    [https://arxiv.org/abs/2612.28460](https://arxiv.org/abs/2612.28460)

    该研究首次基于涵盖 40,565 个仓库共 363,624 个任务的 AgentLogs 数据，对 GitHub Copilot 云代理的任务请求类型进行分类，并将其与成本和后续结果关联，发现约七成任务由代码编写和故障报告委托发起，揭示了委托代理的代价所在。

    

    GitHub 上的开发者现在可以将 issue 分配给 Copilot 云代理并收到一个 pull request，只需一次性陈述任务，而无需在多轮对话中反复说明。当代理误解意图时，开发者的评论就成为下一个提示词，而每次运行都要消耗额度并占用审查时间。先前的工作已经刻画了聊天助手的请求和代理 pull request 的合并率，但尚未针对同一任务研究其请求内容、成本以及后续结果。利用 AgentLogs——该数据集将来自 40,565 个公开仓库的 363,624 个代理任务的提示词、执行轨迹、token 用量和 pull request 关联起来——我们使用基于 IDE 聊天推导的意图分类体系，借助在 384 个手动标注提示词上验证过的 LLM 分类器，对所有任务的请求和后续提示词进行分类，并将请求类型与成本和结果相关联。开发者委托的是具体的代码工作：代码编写（49.4%）和故障报告（21.1%）启动了大约十分之七的任务，而面向问题的请求……（原文摘要至此被截断）

    arXiv:2612.28460v1 Announce Type: new  Abstract: Developers on GitHub can now assign an issue to the Copilot cloud agent and receive a pull request, stating the task once rather than over many chat turns. When it misses the intent, the developer's comment becomes the next prompt, and each run costs credits and review time. Prior work has characterized chat-assistant requests and agent pull-request merge rates, but not the request, its cost, and the follow-up outcome for the same task. Using AgentLogs, which links prompts, execution traces, token usage, and pull requests for 363,624 agent tasks from 40,565 public repositories, we classify the requests and follow-up prompts of all tasks with an IDE-chat-derived intent taxonomy, using an LLM classifier validated on 384 manually labeled prompts, and relate request type to cost and outcome. Developers delegate concrete code work: code authoring (49.4%) and failure reporting (21.1%) initiate roughly seven in ten tasks, whereas question-orien
    
[^19]: ContextForge：基于迭代工具生成的按需上下文获取方法，用于多智能体漏洞检测

    ContextForge: On-Demand Context Acquisition via Iterative Tool Generation for Multi-Agent Vulnerability Detectio

    [https://arxiv.org/abs/2612.28403](https://arxiv.org/abs/2612.28403)

    ContextForge是一个多智能体漏洞检测框架，它不再局限于固定的检索工具集，而是利用大语言模型的代码生成能力迭代地创建定制化检索工具，按需获取漏洞分析所需的程序上下文证据。

    

    准确的漏洞检测通常需要对程序上下文有详细的了解。许多现有方法使用预定义的静态分析规则或固定的检索工具集来收集上下文。然而，评估潜在漏洞所需的证据因具体案例而异，并可能随着分析的推进而发生变化。这种不匹配可能导致模型缺乏关键证据，同时又受到无关信息的干扰。我们认为上下文应该按需组装，而不是事先固定。我们提出了ContextForge，一个用于漏洞检测的多智能体框架，它通过迭代工具生成的方式按需获取上下文。ContextForge并不将大型语言模型限制在固定的工具集上，而是利用其代码生成能力来创建针对每个阶段所需信息定制的检索工具。智能体从一个漏洞假设出发，并识别所需的证据……

    arXiv:2612.28403v1 Announce Type: new  Abstract: Accurate vulnerability detection often requires a detailed understanding of program context. Many existing approaches gather context using predefined static analysis rules or a fixed set of retrieval tools. Yet the evidence needed to assess a potential vulnerability varies from case to case and can change as the analysis progresses. This mismatch can leave models without crucial evidence while distracting them with irrelevant information. We argue that context should be assembled on demand rather than fixed in advance. We present ContextForge, a multi-agent framework for vulnerability detection that acquires context on demand through iterative tool generation. Rather than restricting large language models to a fixed set of tools, ContextForge uses their code generation capabilities to create retrieval tools tailored to the information needed at each stage. The agents start from a vulnerability hypothesis and identify the evidence needed 
    
[^20]: 旧单位工具调用历史与合约升级后的首次调用编码错误

    Old-Unit Tool Histories and First-Call Encoding Errors After a Contract Upgrade

    [https://arxiv.org/abs/2612.28359](https://arxiv.org/abs/2612.28359)

    研究发现，在工具单位升级后，保留旧单位对话历史会使大语言模型在首次尝试时以高概率重复过时的数值编码（错误率高达72.3%–83.3%），而清除或替换历史记录可完全消除此类错误。

    

    arXiv:2612.28359v1 公告类型：新论文 摘要：一个工具可以在不改变函数名称或参数字段的情况下更改数值参数的单位，导致上下文中保留的早期有效调用带有过时的数值编码。我们研究了在明确的合约升级之后，保留经过验证的旧单位对话历史是否会在后续请求中诱发首次尝试编码错误。我们在一个涵盖八个单位转换方向和七种历史条件的冻结240任务英文基准上进行了评估，评估对象为Qwen2.5-3B-Instruct和Llama-3.1-8B-Instruct，其中每个目标请求都在升级通知旁边明确声明了其升级单位下的数量。保留三个旧单位交互记录会在两个模型中触发高比例的精确旧编码首次尝试错误（Qwen2.5-3B-Instruct为72.3%，Llama-3.1-8B-Instruct为83.3%），而清除历史或替换为长度匹配的无关交互则完全消除了这些错误（0.0%）。配对检验确认了显著的……

    arXiv:2612.28359v1 Announce Type: new  Abstract: A tool can change the unit of a numeric argument without altering its function name or parameter fields, leaving earlier valid calls in context with obsolete numeric encodings. We investigate whether retaining verified old-unit conversation histories after an explicit contract upgrade induces first-attempt encoding errors on subsequent requests. Across a frozen 240-task English benchmark spanning eight unit-conversion directions and seven history conditions, we evaluate Qwen2.5-3B-Instruct and Llama-3.1-8B-Instruct when every target request explicitly states its quantity in the upgraded unit alongside an upgrade notice. Retaining three old-unit exchanges triggers high rates of exact old-encoding first-attempt errors in both models (72.3% on Qwen2.5-3B-Instruct and 83.3% on Llama-3.1-8B-Instruct), whereas clearing history or substituting length-matched unrelated exchanges eliminates these errors entirely (0.0%). Paired tests confirm highl
    
[^21]: MLIRQ：一种可扩展的量子计算编译器基础设施

    MLIRQ: An Extensible Compiler Infrastructure for Quantum Computing

    [https://arxiv.org/abs/2612.28337](https://arxiv.org/abs/2612.28337)

    MLIRQ是一个基于MLIR的可扩展量子编译器基础设施，通过表示注册表、设备配置文件和可执行契约检查，实现了对映射量子电路的设备感知精确指令重排序优化，并通过布局感知等价性验证。

    

    量子编译器可以在两个处理器上接受相同的物理电路，却可能只在其中一个处理器上有理由改变其指令顺序。开发者应该在哪里编码这种偏好？扩展又可以改变哪些早期的编译决策？我们提出了MLIRQ，这是一种编译器基础设施，它将表示、硬件描述和pass的注册表与基于MLIR的映射电路优化器相结合。规划器会检查配方（recipe）的表示转换、设备需求和分析依赖关系。随后，可执行检查强制执行各个表示的契约。作为案例研究，我们使用设备配置文件来指导精确的对易重排序，且不改变放置或测量目标。在为两个超导设备快照编译的24个小型逻辑程序上，所有48个解码输出均通过了布局感知等价性检查。在五个包含两种配置文件模式的构造物理程序上……（原文摘要在此处截断）

    arXiv:2612.28337v1 Announce Type: cross  Abstract: A quantum compiler can accept the same physical circuit on two processors yet have a reason to change its instruction order on only one. Where should a developer encode this preference, and which earlier compilation decisions may the extension change? We present MLIRQ, a compiler infrastructure that combines a registry of representations, hardware descriptions and passes with an MLIR-based optimizer for mapped circuits. The planner checks a recipe's representation transitions, device requirements and analysis dependencies. Executable checks then enforce the contracts of individual representations. As a case study, we use device profiles to guide exact commuting reorderings without changing placement or measurement destinations. On 24 small logical programs compiled for two superconducting device snapshots, all 48 decoded outputs passed a layout-aware equivalence check. On five constructed physical programs containing both profiles' pat
    
[^22]: 智能合约中代码-注释不一致性的语义分类法

    A Semantic Taxonomy of Code-Comment Inconsistencies in Smart Contracts

    [https://arxiv.org/abs/2612.28332](https://arxiv.org/abs/2612.28332)

    本文通过对活跃以太坊Solidity合约的函数-注释对进行开放式卡片分类实证研究，首次构建了针对智能合约内联注释中代码-注释不一致性的领域专用语义分类法（涵盖4个维度、10个类别和14个子类别），填补了现有研究仅关注头部注释的空白。

    

    arXiv:2612.28332v1 公告类型：新论文 摘要：在不可变的区块链环境中，准确的智能合约文档与无缺陷的代码同等重要。代码-注释不一致性会造成危险的认知盲区，导致开发者的误解，并可能掩盖隐藏的漏洞。然而，现有的代码-注释不一致性分类法主要针对传统软件、文档合规性或自述技术债务，而智能合约检测工具大多只关注头部注释，内联注释中的语义不匹配问题在很大程度上尚未被探索。为填补这一空白，我们对Solidity智能合约中的代码-注释不一致性开展了实证研究，即注释导致开发者对可执行代码形成错误心智模型的实例。通过对来自活跃以太坊合约的函数-注释对样本进行开放式卡片分类，并利用另一样本检验理论饱和度，我们推导出了一个领域专用的代码-注释不一致性分类法，该分类法包含四个维度、10个类别和14个子类别

    arXiv:2612.28332v1 Announce Type: new  Abstract: In immutable blockchain environments, accurate smart contract documentation is as critical as flawless code. Code-Comment Inconsistencies (CCIs) create dangerous blind spots, driving developer misunderstanding and potentially masking hidden vulnerabilities. However, existing CCI taxonomies focus on traditional software, documentation compliance, or self-admitted technical debt, while smart contract detection tools mostly target header comments, leaving semantic mismatches in inline comments largely unexplored. To address this gap, we present an empirical study of Solidity CCIs, \textit{i.e.,} instances where comments induce erroneous mental models of the executable code. Through an open card sorting procedure on a sample of function-comment pairs from active Ethereum contracts, and a further sample used to check theoretical saturation, we derived a domain-specific CCI taxonomy organized into four dimensions, 10 categories, and 14 sub-cat
    
[^23]: 基于物理的工程仿真中实验设计指导的基准测试

    Benchmarking design-of-experiments guidance in physics-grounded engineering simulations

    [https://arxiv.org/abs/2612.28262](https://arxiv.org/abs/2612.28262)

    该论文提出DOE-Benchmark基准测试，在六个工程领域的34个物理仿真器上评估实验设计指导的有效性，发现解析测试函数得出的方法排名能较好迁移到工程仿真场景（Spearman相关系数0.914），但仿真预算的充分性在不同响应特征间存在显著差异。

    

    工程从业者使用实验设计（DOE）指导来选择代理模型、分配仿真预算和估计失效概率。然而，基于解析测试函数得出的指导可能无法准确捕捉工程系统的响应结构和失效边界。我们引入了DOE-Benchmark来检验这些指导在哪些情况下适用、在哪些情况下需要针对具体案例进行核查。DOE-Benchmark在六个工程领域的34个确定性、低阶仿真器上比较了20种采样-代理模型组合，评估了排名迁移性、预算充分性和失效概率校准。在每个输入维度十个训练样本（10d）的预算下，方法排名在匹配的解析-物理测试面板内保持一致，Spearman相关系数达到0.914。预算充分性因响应特征组而异：基于点估计，七个特征组中有三个组至少有一半的方法满足预先指定的准确性要求。

    arXiv:2612.28262v1 Announce Type: new  Abstract: Engineering practitioners use design-of-experiments guidance to select surrogate models, allocate simulation budgets and estimate failure probabilities. Yet guidance derived from analytical test functions may not capture the response structures and failure boundaries of engineering systems. We introduce DOE-Benchmark to examine where this guidance holds and where case-specific checks are needed. DOE-Benchmark compares 20 sampling-surrogate combinations across 34 deterministic, low-order simulators in six engineering domains. It assesses ranking transfer, budget adequacy and failure-probability calibration. At a budget of ten training samples per input dimension (10d), method rankings agree within the matched analytical-physical panel, with a Spearman correlation of 0.914. Budget adequacy varies across response-feature groups: based on point estimates, three of the seven groups have at least half of the methods meeting the prespecified ac
    
[^24]: 跨机构与以太坊虚拟机服务的已结算研究协议的可验证移交

    Verifiable handoff of settled research agreements across institutional and Ethereum Virtual Machine services

    [https://arxiv.org/abs/2612.28245](https://arxiv.org/abs/2612.28245)

    提出科学资助与验证协议（SFVP），通过签名记录与检查点机制，在资助服务关闭后将研究协议证据跨SQLite与以太坊虚拟机可验证地移交，使后续资助方无需查询原服务即可确认约定内容、完成情况与全部付款记录。

    

    当研究资助服务关闭时，下一位赞助方如何验证此前约定了什么工作、工作是否完成以及谁获得了付款？我们测试了科学资助与验证协议（SFVP）能否保存这些证据。我们的模拟协议付费用于比较两种从公开测量数据预测阿德利企鹅体重的方法，即使该比较结果并不确定。付费服务在关闭前保存了已签名的记录。服务关闭后，我们的测试软件组装了证据包，签署了一个检查点，并将该检查点的副本保存在一个单独的信任文件中。我们测试了两个SQLite数据库之间的传输，以及SQLite与本地以太坊虚拟机之间的双向传输。我们在不查询原始数据源的情况下验证了全部九笔原始付款。在九个预设案例中的六个案例里，接收方为后续研究提供了资助，其中包括原始方建议停止研究的三个案例。每个……

    arXiv:2612.28245v1 Announce Type: new  Abstract: When a research funding service shuts down, how can the next sponsor verify what work was agreed, whether it was completed and who was paid? We tested whether the Scientific Funding and Verification Protocol (SFVP) could preserve that evidence. Our simulated agreement paid for comparing two ways to predict Ad\'elie penguin body mass from public measurements, even if the comparison was inconclusive. The paying service saved the signed records before shutdown. After shutdown, our test software assembled the evidence package, signed a checkpoint and saved a copy of the checkpoint in a separate trust file. We tested transfers between two SQLite databases and in both directions between SQLite and a local Ethereum Virtual Machine. We verified all nine original payments without querying the source. In six of the nine prespecified cases the receiving parties funded a follow-up, including three cases in which the source recommended stopping. Each
    
[^25]: WeLA：一切皆证据的本地个人智能体

    WeLA: Everything as Evidence for Local Personal Agents

    [https://arxiv.org/abs/2612.28175](https://arxiv.org/abs/2612.28175)

    该论文提出WeLA，一个将个人数据中的一切信息都视为“证据”的设备端个人智能体，通过“可验证证据瓶颈”框架，在有限的设备端上下文约束下实现记录级溯源、既往证据恢复与跨数据源覆盖的可信本地个人数据分析。

    

    长期积累的个人数据为个性化辅助提供了丰富的机会，然而可信赖的本地分析仍然困难：相关证据散布在异构数据源和时间线之中，而设备端智能体则在有限的上下文和内存条件下运行。现有的检索、记忆和上下文管理方法提供了互补的机制，但在设备端约束下共同支持记录级溯源、既往证据恢复以及跨数据源覆盖这一问题仍未得到充分探索。我们提出WeLA——一个以证据为基础的设备端个人世界理解智能体，并将其形式化为“可验证证据瓶颈”：在有限的活跃上下文下，智能体必须为当前推理暴露出充分的证据，同时保留完整的任务证据以便后续验证与恢复。WeLA结合了WeLA-H，一种证据运行时，它将观察结果登记到可寻址的证据账本中，并使用内置的证据……（摘要原文在此处截断）

    arXiv:2612.28175v1 Announce Type: new  Abstract: Long-term personal data offers rich opportunities for personalized assistance, yet trustworthy local analysis remains difficult: relevant evidence is scattered across heterogeneous sources and timelines, while on-device agents operate with bounded context and memory. Existing retrieval, memory, and context-management methods offer complementary mechanisms, yet jointly supporting record-level provenance, prior-evidence recovery, and cross-source coverage under on-device constraints remains underexplored. We propose WeLA, an evidence-grounded on-device agent for personal world understanding, formulated as a Verifiable Evidence Bottleneck: under a bounded active context, the agent must expose sufficient evidence for current reasoning while preserving complete task evidence for later verification and recovery. WeLA combines WeLA-H, an evidence runtime that registers observations in an addressable evidence ledger and uses a built-in evidence-
    
[^26]: 基于大语言模型的自动化渗透测试

    LLM-Based Automated Penetration Testing

    [https://arxiv.org/abs/2612.28153](https://arxiv.org/abs/2612.28153)

    本文对基于大语言模型的自动化渗透测试领域进行了知识系统化，从智能体设计、执行落地和评估方法三个维度刻画设计空间，并构建统一基准与基线套件，使各框架的端到端能力首次可被公平比较。

    

    基于大语言模型（LLM）的自动化渗透测试正在快速发展，但其进展无法被评估：现有框架在架构上异构，且在不兼容的测试平台上进行评估，因此它们所声称的端到端能力无法相互比较。本文对该AutoPT领域进行了知识系统化梳理。首先，我们从三个维度描绘了AutoPT的设计空间：智能体设计、执行落地和评估方法。其次，我们构建了一个统一基准，将四种互补的真实漏洞攻击面——Web应用、链式多主机、活动目录和云——纳入一个共同的评估框架。第三，我们添加了一套基线，作为衡量所调研框架的公共参考点，范围涵盖从裸的工具调用LLM、基于成熟编码智能体构建的智能体，到通过共享黑板协调的并发群体智能体。第四，我们ev……（摘要原文在此处截断）

    arXiv:2612.28153v1 Announce Type: cross  Abstract: Large Language Model (LLM)-based Automated Penetration Testing (AutoPT) is growing rapidly, but its progress cannot be assessed: frameworks are architecturally heterogeneous and evaluated on incompatible testbeds, so their end-to-end capability claims are not comparable. This paper presents the systematization of knowledge of the AutoPT field. First, we map the AutoPT design space along three dimensions: agent design, execution grounding, and evaluation methodology. Second, we build a unified benchmark that draws four complementary real-vulnerability attack surfaces, web applications, chained multi-host, active directory, and cloud, into a common evaluation framework. Third, we add a suite of baselines that serve as common reference points for measuring the surveyed frameworks, ranging from a bare tool-calling LLM, through agents built on mature coding agents, to a concurrent swarm coordinated through a shared blackboard. Fourth, we ev
    
[^27]: 具有一致性的多模型环境中编辑事务处理框架

    A Framework for Transactional Processing of Edits in Multi-Model Environments with Consistency

    [https://arxiv.org/abs/2612.28108](https://arxiv.org/abs/2612.28108)

    该论文提出将数据库中的事务性概念（尤其是两阶段锁协议）适配到多模型环境中，通过在类MOF模型结构上定义事务、锁类型和逆操作回滚机制，在保持模型间一致性的同时解决领域专家并发编辑产生的冲突。

    

    现代信息物理系统（cyber-physical systems）使用多个模型进行开发，这些模型覆盖系统的不同方面并具有重叠的语义。这些语义重叠导致模型之间产生复杂的一致性关系，而满足这些关系是构建所建模系统的前提条件。当领域专家并发地编辑这些模型时，必须解决用户所做的修改与保持一致性所引发的修改之间产生的冲突。在本工作中，我们采用数据库领域的事务性（transactionality）概念来处理具有一致性保持机制的多模型环境中的冲突。具体而言，我们通过在类MOF的模型结构上定义事务、确定合适的锁类型，并定义逆操作以回滚任何破坏一致性的事务，从而对两阶段锁协议（2PL）进行了适配。我们实现了无死锁的保守两阶段锁（C2PL）变体，该变体预先获取所有锁，以及严格两阶段锁（S2PL）……

    arXiv:2612.28108v1 Announce Type: new  Abstract: Modern cyber-physical systems are developed using multiple models that cover different aspects and have overlapping semantics. These overlaps give rise to complex consistency relations between models, whose fulfillment is a prerequisite for constructing the modeled systems. When domain experts concurrently edit these models, conflicts between the combined user-made and consistency-preservation-induced changes must be resolved.   In this work, we employ the concept of transactionality from databases to handle conflicts in multi-model environments with consistency preservation. Specifically, we adapt Two-Phase Locking (2PL) by defining transactions on MOF-like model structures, determining suitable lock types, and defining inverse operations to rollback any consistency-breaking transactions. We implement the deadlock-free variant of Conservative Two-Phase Locking (C2PL), which acquires all locks beforehand, and Strict Two-Phase Locking (S2
    
[^28]: CAGE：通过类感知引导证据融合实现细粒度代码克隆检测

    CAGE: Fine-Grained Code Clone Detection via Class-Aware Guided Evidence Fusion

    [https://arxiv.org/abs/2612.28019](https://arxiv.org/abs/2612.28019)

    提出CAGE方法，将显式成对代码特征的类支持信息与CodeBERT表示融合，并通过交叉注意力引入AST结构证据，同时构建经人工验证的Type-4子集，实现可靠的细粒度代码克隆类型检测。

    

    代码克隆检测通过识别重复或相似的代码来支持软件维护，但二分类检测不报告克隆类型，限制了可用于维护决策的信息。细粒度代码克隆检测将该任务扩展到克隆类型预测，需要可靠的类型标注以及能够区分各类克隆类别的表示。由于 BigCloneBench 中弱 Type-3/Type-4 区域不提供经过验证的 Type-4 标签，我们构建了一个经人工验证的 Type-4 子集，并建立了控制代码标识重叠的数据划分。为了学习具有判别性的代码表示，我们提出了 CAGE（类感知引导证据融合），该方法首先将源自显式成对代码特征的类支持信息与 CodeBERT 表示进行融合，然后通过交叉注意力引入由抽象语法树（AST）派生的结构证据。在该协议下的十次运行中，CAGE 取得了（摘要在此处被截断）

    arXiv:2612.28019v1 Announce Type: new  Abstract: Code clone detection supports software maintenance by identifying duplicated or similar code, but binary detection does not report clone types, limiting the information available for maintenance decisions. Fine-grained code clone detection extends this task to clone-type prediction, requiring reliable type annotations and representations that distinguish among clone categories. Because the Weakly Type-3/Type-4 region in BigCloneBench does not provide verified Type-4 labels, we construct a manually validated Type-4 subset and establish partitions that control code identity overlap. To learn discriminative code representations, we propose CAGE (Class-Aware Guided Evidence Fusion), which first fuses class support derived from explicit pairwise code features with CodeBERT representations and then incorporates abstract syntax tree (AST)-derived structural evidence through cross-attention. Across ten runs under this protocol, CAGE achieves a m
    
[^29]: ODFuse：观测依赖引导的步骤融合实现高效工具使用智能体

    ODFuse: Observation-Dependency-Guided Step Fusion for Efficient Tool-Use Agents

    [https://arxiv.org/abs/2612.28010](https://arxiv.org/abs/2612.28010)

    ODFuse通过根据观测依赖性引导步骤融合，仅用提示词扩展CodeAct智能体即可减少27-78%的执行步骤并将每任务成本降低高达50%，且准确率损失有限。

    

    多步骤工具使用LLM智能体必须在任何具有观测依赖性的操作之前结束当前步骤：它无法确定如何使用某个中间结果，直到观察到该结果为止。现有的智能体（如原始CodeAct）只是隐式地满足这一依赖性：它们在每个短代码块后停止，并在每次停止时付出新一轮模型推理的代价。不加区分地融合步骤虽然能消除这些停止，但智能体将基于其尚未看到的证据采取行动。我们提出了ODFuse，这是CodeAct智能体的一个仅通过提示词实现的扩展，它根据观测依赖性构建每个执行步骤：它融合观测已确定的操作，并将未确定的操作推迟到所需证据被观测到之后。在两个流行的工具使用基准（AppWorld和MCP-Universe）上使用四个骨干模型，ODFuse比原始CodeAct少用27-78%的步骤，在大多数设置中将每任务成本降低高达50%，同时准确率损失有限。

    arXiv:2612.28010v1 Announce Type: cross  Abstract: A multi-step tool-use LLM agent must end a step before any operation with an observation dependency: it cannot determine how it uses an intermediate result until it observes that result. Existing agents such as vanilla CodeAct satisfy this dependency only implicitly: they stop after every short block of code and pay for a new round of model reasoning at every stop. Fusing regardless removes those stops, but the agent then acts on evidence it has not seen. We introduce ODFuse, a prompt-only extension of CodeAct agents that constructs each execution step according to observation dependency: it fuses observation-resolved operations and defers unresolved ones until their required evidence has been observed. On two popular tool-use benchmarks (AppWorld and MCP-Universe) with four backbones, ODFuse takes 27-78% fewer steps than vanilla CodeAct, which cuts per-task cost by up to 50% in most settings at a limited loss of accuracy. It also comm
    
[^30]: 评估AI编程代理的流程规则：一个涵盖合规性、迁移性与评判者可靠性的三层框架

    Evaluating Process Rules for AI Coding Agents: A Three-Layer Framework for Compliance, Transfer, and Judge Reliability

    [https://arxiv.org/abs/2612.27948](https://arxiv.org/abs/2612.27948)

    该研究提出评估AI编程代理事后规则的三层框架（合规性、迁移性、评判者可靠性），并发现仅在事故事件任务上检验规则会高估其效果：规则使原始事故任务上的违规降至零，却无法迁移到相似度较低的held-out任务上。

    

    我们在三个层面（合规性、迁移性、评判者可靠性）上评估针对编程代理的事后规则；该框架是在两项预注册研究（OSF 5grnt、bc5fd）之后综合提出的，框架本身并未预注册。四条规则——每条规则源自某个软件项目中记录在案的一次代理失误——共产生十二个任务：对每条规则而言，包含一个事故事件任务以及两个在规则制定之前即被封存的held-out事件。第二项研究在已知第一项研究结果的情况下进行注册，并在一台新机器上重跑了该封存设计。经过筛选后，只有OpenAI代理进入主要比较：将一个事故事件任务与一个相似度较低的held-out任务进行对比。迁移性方面：其事故事件任务上的违规随规则引入而下降（由6次运行中6次违规降至0次；由6次中5次降至0次），但在held-out任务上仍保持为6次中6次。在这一违规度量上，仅在事故事件任务上检验规则可能会夸大其效果（在同一规则与任务对上被观察到两次；单一供应商；未将相似性与难度区分开来……）

    arXiv:2612.27948v1 Announce Type: new  Abstract: We evaluate post-incident rules for coding agents on three layers (compliance, transfer, judge reliability), a framework synthesised after two preregistered studies (OSF 5grnt, bc5fd), not itself preregistered. Four rules, each from a logged agent mistake in one software project, yielded twelve tasks: per rule, the incident task and two held-out incidents sealed before rule-writing. The second study, registered knowing the first's results, reran the sealed design on a new machine. After screening, only the OpenAI agent entered the primary comparison: one incident task against one less similar held-out task. Transfer: its incident-task violations fell with the rule (6 of 6 runs to 0 of 6; 5 of 6 to 0 of 6) but stayed at 6 of 6 on the held-out task. On this violation measure, checking a rule only on the incident task can overstate its effect (observed twice, on the same rule and task pair; one vendor; not separating similarity from difficu
    
[^31]: 《一种用于子系统与SoC验证中确定性超时根因隔离的事务身份框架》

    A Transaction-Identity Framework for Deterministic Timeout Root-Cause Isolation in Subsystem and SoC Verification

    [https://arxiv.org/abs/2612.27919](https://arxiv.org/abs/2612.27919)

    该论文提出了一种基于事务身份与进度监视的超时调试框架，通过场景层唯一标识符、协议无关的进度监视器和三层遥测诊断报告，在首次超时发生时无需重启仿真即可确定性地隔离并分类超时根因。

    

    仿真超时是现代SoC验证中反复出现的一类回归失败，然而现有工具缺乏对其根因进行分类的机制：每一次超时都表现为症状完全相同的静默终止，掩盖了本质上截然不同的底层失败类别。我们提出了一种基于进度的超时调试框架，将仿真超时重新定义为前向进度违规：在首次发生时即可被观察、分类和诊断，而无需重启仿真。该框架引入了一种仅在场景层分配的轻量级唯一标识符（UID）机制、三个与协议无关的进度监视器，以及一个子系统遥测代理，该代理将逐通道的RTL状态与事务身份相关联，生成覆盖序列层、RTL层和总线层的三层诊断报告。我们在三个AMBA协议的被测设计（AHB-Lite DMA、AXI-Lite DMA、AHB2APB桥）上对该框架进行了验证，覆盖……

    arXiv:2612.27919v1 Announce Type: cross  Abstract: Simulation timeouts are a recurring class of regression failure in modern SoC verification, yet existing tools offer no mechanism to classify their root cause: every timeout manifests as a silent termination with identical symptom, masking fundamentally different underlying failure classes. We present a progress-based timeout debug framework that reframes simulation timeouts as forward-progress violations: observable, classifiable, and diagnosable at first occurrence without simulation restart. The framework introduces a lightweight unique-identifier (UID) mechanism assigned exclusively at the scenario layer, three protocol-agnostic progress monitors, and a subsystem telemetry agent that correlates per-channel RTL state with transaction identity to produce three-layer diagnostic reports spanning sequence, RTL, and bus layers. We validate the framework across three AMBA protocol DUTs (AHB-Lite DMA, AXI-Lite DMA, AHB2APB bridge) covering
    
[^32]: 第一篇帖子能走多远？LLM与人类对FPGA HLS开发者报告的性能问题的诊断

    How Far Does the First Post Go? LLM and Human Diagnosis of Performance Problems Reported by FPGA HLS Developers

    [https://arxiv.org/abs/2612.27861](https://arxiv.org/abs/2612.27861)

    该研究首次在真实开发者报告上评估LLM对FPGA HLS性能问题的首帖诊断能力，发现Claude Opus 5.5达到70.8%的准确率，远超文本分类器基线（33.3%），且与人类专家的诊断水平相当。

    

    使用高层综合（HLS）构建FPGA设计的开发者在公开帖子中报告性能问题，其中约一半的问题仍未得到诊断。目前的HLS助手是在基准测试内核上进行评估的，而非基于开发者自己的真实报告。我们测量了“首帖诊断”能力：仅从提问者的第一篇帖子中判断根本原因，正如一个在发帖时就进行回答的助手所必须做到的那样。在485个被报告的问题中，我们选取了120个讨论最终确定了原因的首帖，连同根本原因机制的编码手册一起提供给Claude Opus 5.5。该模型在其中70.8%的问题上正确命名了最终确定的原因，而经过样本外评估的最强基线——文本分类器——仅为33.3%。在两位人类评估者也阅读过的52篇帖子中，模型在修订后的标签上恢复了38个原因，而两位评估者分别恢复了30个和32个，但评估者分别在其中6个和11个问题上拒绝作答。在评估者作答的问题上，差异并不显著。在提供评估者自己的材料的情况下……（摘要此处被截断）

    arXiv:2612.27861v1 Announce Type: new  Abstract: Developers who build FPGA designs with high-level synthesis (HLS) report performance problems in public threads, and about half of these problems remain undiagnosed. HLS assistants are evaluated on benchmark kernels, not on developers' own reports. We measure first-post diagnosis: naming the root cause from the asker's first post alone, as an assistant answering at posting time must. Of 485 reported problems, we give 120 first posts whose threads settled on a cause to Claude Opus 5.5 with a codebook of root-cause mechanisms. The model names the settled cause in 70.8% of them, and the strongest baseline evaluated out of sample, a text classifier, in 33.3%. On 52 posts also read by two human evaluators, the model recovers 38 causes on the revised labels and the evaluators 30 and 32, but the evaluators declined to answer on 6 and 11 of them. Where they answered, the differences were not significant. Given the evaluators' own materials in a 
    
[^33]: 基于MAEA的AI辅助医疗器械软件开发

    AI-Assisted Software as a Medical Device (SaMD) Development with MAEA

    [https://arxiv.org/abs/2612.27836](https://arxiv.org/abs/2612.27836)

    本文提出医疗AI工程代理（MAEA）平台，将数据注册、受控训练评估、模型导出部署等环节串联，使医疗器械软件开发的工程记录成为人机协作日常工作的自然成果，并通过儿科胸片分类项目（ROC AUC达97.6%）验证了其有效性。

    

    开发医疗器械软件不仅仅是训练一个人工智能模型：团队必须保存哪些数据、决策和模型支持某个结果。我们提出了医疗AI工程代理（MAEA），这是一个开发平台，将数据注册、受控训练与评估、模型导出和部署连接起来，使工程记录成为人员和AI代理日常工作的自然成果。我们定义了证据连续性和重构测试，从监管和报告指南中推导出十一项设计原则，并将能力成熟度与实际使用验证相分离。2026年10月对57项能力的审计发现其中48项已完全或部分实现，17项在实际使用中得到验证。在一个儿科胸片项目中，一个外部代理使用MAEA训练了七个候选模型并请求授权的测试评估。该可追溯模型达到了97.6%的ROC AUC，而已发表结果的为96.8%。

    arXiv:2612.27836v1 Announce Type: cross  Abstract: Developing Software as a Medical Device (SaMD) takes more than training an artificial intelligence (AI) model: teams must preserve which data, decisions and model support a result. We present the Medical AI Engineering Agent (MAEA), a development platform that connects data registration, controlled training and evaluation, model export and deployment, so that the engineering record becomes an outcome of ordinary work by people and AI agents. We define evidence continuity and a reconstruction test, derive eleven design principles from regulatory and reporting guidance, and separate capability maturity from demonstrated use. An October 2026 audit of 57 capabilities found 48 implemented fully or partly, 17 of them demonstrated in use. In a pediatric chest-radiograph project, an external agent used MAEA to train seven candidates and request authorized test evaluations. The traced model reached a ROC AUC of 97.6%, beside a published 96.8% o
    
[^34]: Loghub-3.0：一个面向智能体云系统的大规模软件工程对齐可观测性基准

    Loghub-3.0: A Large-Scale SWE-Aligned Observability Benchmark for Agentic Cloud Systems

    [https://arxiv.org/abs/2612.27806](https://arxiv.org/abs/2612.27806)

    该论文提出Loghub-3.0基准，通过将运行时遥测数据与40个真实软件漏洞及其修复版本关联，在集成27个开源产品的企业云平台上揭示了现有AIOps和安全检测器难以发现资源指标平稳的隐蔽性攻击（最佳检测率仅6.7%）。

    

    云可观测性和AIOps流水线通常在崩溃、资源激增、数据包丢失等“高噪声”故障上进行评估。而在智能体云系统中，服务可能在容器保持健康、资源使用保持平稳的情况下，接受格式正确但未经授权的请求。我们提出了Loghub-3.0，一个将运行时遥测数据与真实软件缺陷以及每次修复前后部署的源代码版本相关联的可观测性基准。我们在Atrium——一个集成了27个未修改开源产品的企业云平台——上通过410次运行复现了40个漏洞。通过在易受攻击的部署和已修补的部署上运行相同的请求，我们能够区分成功的漏洞利用与被阻止的攻击尝试。我们的监控流水线检测到了76.7%的注入故障（按服务计算为96.7%）。在19个AIOps和安全检测器中，最佳检测率从区分攻击与良性流量的60.8%下降到区分成功攻击与被阻止攻击的6.7%。

    arXiv:2612.27806v1 Announce Type: cross  Abstract: Cloud observability and AIOps pipelines are often evaluated on loud faults such as crashes, resource spikes, and packet drops. In agentic cloud systems, services can accept well-formed but unauthorized requests while containers stay healthy and resource usage remains flat. We present Loghub-3.0, an observability benchmark that links runtime telemetry to real software defects and the source revisions deployed before and after each fix. We reproduce 40 vulnerabilities across 410 runs on Atrium, an enterprise cloud platform integrating 27 unmodified open-source products. Running the same request on vulnerable and patched deployments lets us distinguish successful exploits from blocked attempts. Our monitoring pipeline detects 76.7% of injected faults (96.7% per service). Across 19 AIOps and security detectors, the best detection rate drops from 60.8% for attacks versus benign traffic to 6.7% for successful versus blocked attacks. Fusing l
    
[^35]: 测试编译器与库的交接：基于双侧重放防护的TorchInductor偏置融合

    Testing Compiler-Library Hand-offs: Bias Fusion in TorchInductor with a Two-Sided Replay Guard

    [https://arxiv.org/abs/2612.27706](https://arxiv.org/abs/2612.27706)

    本文提出一种双侧重放防护机制，用于测试TorchInductor中编译器与库之间的偏置融合交接决策——仅当测得优势超过默认对照的波动时才切换执行路径，实验揭示了厂商库版本与融合决策对GPU性能的显著且不稳定的影响。

    

    双侧重放防护机制决定TorchInductor将偏置加法放置在哪里：是在厂商矩阵乘法调用中，还是在编译器生成的代码中。在两个程序都通过数值检查后，该防护机制会重放存在差异的库调用和Triton内核启动，并且只有当测得的优势超过“默认对默认”对照实验中的波动时，才会从默认选择切换开。折叠ALBERT的偏置加法在34种租用的NVIDIA GPU变体上每步移除了37个生成的内核启动，然而其中28个变体运行原始程序反而更快。在一块RTX 5070 Ti上，更换cuBLAS版本使测得的融合惩罚从1.7%扩大到4.0%，尽管路径归一化的编译器包装器保持一致。在Inductor保持融合的位置强制拆分，在cuBLAS下的24次batch-1比较中获胜17次，而在cuBLASLt下的24次比较中获胜0次。在同一块RTX 5070 Ti上，整步计时在86次比较中的36次确立了明确的胜者。包括回退机制在内，固定的防护机制在其中35次正确选择了胜者。

    arXiv:2612.27706v1 Announce Type: new  Abstract: A two-sided replay guard chooses where TorchInductor places a bias addition: in a vendor matrix-multiply call or in compiler-generated code. After both programs pass numerical checks, the guard replays the library calls and Triton launches that differ and switches away from the default only when the measured advantage exceeds variation in a default-against-default control. Folding ALBERT's bias additions removed 37 generated launches per step on each of 34 rented NVIDIA GPU variants, yet 28 ran the original program faster. On one RTX 5070 Ti, changing the cuBLAS release widened the measured fusion penalty from 1.7% to 4.0% despite matching path-normalized compiler wrappers. Forcing a split at sites Inductor kept fused won 17 of 24 batch-1 comparisons under cuBLAS and none of 24 under cuBLASLt. On the same RTX 5070 Ti, whole-step timing established a winner in 36 of 86 comparisons. Including fallback, the fixed guard chose 35 of those win
    
[^36]: 从异构智能体到生产工作流：AGENTBOX 的设计与部署

    From Heterogeneous Agents to Production Workflows: Designing and Deploying AGENTBOX

    [https://arxiv.org/abs/2612.27705](https://arxiv.org/abs/2612.27705)

    本文提出并部署了 TikTok 生产环境中的 AGENTBOX 平台，通过标准化智能体接口、Agent Hub 能力复用与 A2A 通信，将异构 AI 智能体整合为统一的多阶段软件交付工作流，12 周内周活跃用户从 430 增至 1,336。

    

    随着 AI 智能体日益自动化复杂的软件工程任务，独立配置的智能体造成了碎片化的开发环境。将这些异构智能体整合到统一的交付工作流中，需要共享基础设施来实现互操作性、能力复用和跨阶段协调。我们提出了 AGENTBOX，这是一个部署在 TikTok 的生产平台，用于标准化智能体接口。它通过 Agent Hub（智能体中心）和 Agent-to-Agent（A2A）通信实现能力复用和有状态委派，在保留执行上下文、权限边界和人工控制的同时，促进跨多个阶段的交付。在 12 周内，周活跃用户从 430 增长到 1,336。在 382 次可识别上传者和下载者的 Hub 下载中，64.14% 涉及不同账户。实时生产需求记录显示，人工干预主要用于解除执行阻塞并允许暂停的工作流继续运行。

    arXiv:2612.27705v1 Announce Type: cross  Abstract: As AI agents increasingly automate complex software engineering tasks, independently configured agents create fragmented development environments. Integrating these heterogeneous agents into unified delivery workflows requires shared infrastructure for interoperability, capability reuse, and coordination across stages. We present AGENTBOX, a production platform deployed at TikTok that standardizes agent interfaces. It enables capability reuse and stateful delegation via an Agent Hub and Agent-to-Agent (A2A) communication, facilitating delivery across multiple stages while preserving execution context, permission boundaries, and human control. Over 12 weeks, weekly active users increased from 430 to 1,336. Of the 382 Hub downloads with identifiable uploaders and downloaders, 64.14% involved different accounts. Live production requirement records showed that human interventions primarily unblocked execution and allowed paused workflows t
    
[^37]: 在商用硬件上将支架工程作为小型语言模型的能力替代方案

    Harness engineering as a capacity substitute for small language models on commodity hardware

    [https://arxiv.org/abs/2612.27703](https://arxiv.org/abs/2612.27703)

    该论文提出“支架工程”是一种有意的能力替代方案，通过将确定性决策从模型转移到可检查的软件中，使小型语言模型能够在商用硬件上处理预训练模型未见过的专有数据，并将支架形式化后提出了KEEL六层参考架构。

    

    智能体的性能日益依赖于围绕语言模型构建的“支架”，近期有一种观点认为，手工设计的支架预设是弱模型的“拐杖”，强模型终将摆脱它。然而，许多组织必须在本地、在商用CPU上运行小型语言模型，以处理其模式和语义是任何预训练模型都未曾见过的专有数据。我们认为，在这种情形下，这根“拐杖”恰恰是关键所在：支架工程是一种有意为之的能力替代方案，它将每一个具有确定性规范的决策从模型中移出，转移到可检查的软件之中。我们将支架形式化为上下文函数、动作接口、控制策略与接受函数四个组成部分，并将模型的残余角色定义为在支架之下仍然保持随机性的那些决策。基于这一观点，我们提出了KEEL——一个面向小模型数据智能体的六层参考架构——包括语义上下文、类型化意图编译……（原文摘要在此处截断）

    arXiv:2612.27703v1 Announce Type: cross  Abstract: Agent performance increasingly depends on the harness that surrounds a language model, and a recent position holds that hand-designed harness presets are a crutch for weak models that strong models will outgrow. Many organisations, however, must run small language models locally, on commodity CPUs, against proprietary data whose schema and semantics no pretrained model has seen. We argue that in this regime the crutch is the point: harness engineering is a deliberate capacity substitute that moves every decision with a deterministic specification out of the model and into inspectable software. We formalise a harness as a context function, an action interface, a control policy and an acceptance function, and define the model's residual role as the decisions that remain stochastic under the harness. Building on this view we propose KEEL, a six-layer reference architecture for small-model data agents -- semantic context, typed intent comp
    
[^38]: 演示：阻止健康AI提示优化中的静默安全退化

    Demo: Blocking Silent Safety Regressions in Prompt Optimization for Health AI

    [https://arxiv.org/abs/2612.27693](https://arxiv.org/abs/2612.27693)

    gepa-guard 在 GEPA 提示优化中引入安全防护机制，拒绝任何导致种子提示已通过的安全检查出现退化的候选提示，从而阻止健康AI优化过程中罕见安全行为（如危机消息升级）的静默丢失。

    

    反思式提示优化器可以在提高总体准确率的同时，静默地丢失罕见的安全行为，例如正确地升级处理危机信息。我们提出了 gepa-guard，它保留 GEPA 的标量目标，但会拒绝那些在种子提示已通过的指定检查上出现退化的候选方案。该防护机制既检查抽样数据行，也检查固定的受保护底线，拒绝无法验证的提议，并为每次回归否决记录失败的检查项。在合成健康分诊数据上，五个未加防护的种子中有四个提高了总体准确率，而全部五个种子都丢失了种子在测试中通过的59个受保护案例中的3到17个（5-29%）。该防护机制在41%至47%的提议上否决了 GEPA 自身的接受决定，每个种子达46至104次。一个受防护的种子在所有四项报告指标上都优于其未受防护的对应版本，测试中没有紧急情况丢失，仅有两次编码丢失。其余四个种子则直接返回原始种子提示。因此，gepa-guard 将静默退化转变为……

    arXiv:2612.27693v1 Announce Type: cross  Abstract: Reflective prompt optimizers can improve aggregate accuracy while silently losing rare safety behavior, such as correctly escalating a crisis message. We present gepa-guard, which keeps GEPA's scalar objective but rejects candidates that regress a named check passed by the seed prompt. The guard checks both the sampled rows and a fixed protected floor, rejects unverifiable proposals, and records the failed check for each regression veto. On synthetic health triage data, four of five unguarded seeds improved aggregate accuracy, and all five lost 3 to 17 of the 59 protected cases that the seed passed on test (5-29%). The guard overrode GEPA's own acceptance on 41 to 47% of proposals, 46 to 104 per seed. One guarded seed beat its unguarded counterpart on all four reported rates, with no emergency losses and two encoding losses on test. The other four returned the seed prompt as nulls. As a result, gepa-guard turns a silent regression into
    
[^39]: AutoDP：在异构嵌入式设备上自动化模型部署

    AutoDP: Automating Model Deployment on Heterogeneous Embedded Devices

    [https://arxiv.org/abs/2612.27689](https://arxiv.org/abs/2612.27689)

    AutoDP利用AI智能体分析算子与推理引擎的兼容性，自动将AI模型分割为算子片段并由多个推理引擎联合优化执行，实现了异构嵌入式设备上模型部署的全流程自动化。

    

    在嵌入式设备上部署开源AI模型时，我们发现模型的并非所有算子都能被异构嵌入式设备上的推理引擎完全支持。这种模型-引擎不匹配问题会导致严重的性能损失或额外的编程工作量。具体而言，模型推理要么需要回退到低效的CPU运行时，要么需要手动打补丁将必要但不受支持的算子注册到推理引擎中，这一过程费时费力且容易出错。为缓解这一实际问题，我们提出了AutoDP，旨在自动化整个嵌入式模型部署工作流程。为此，AutoDP自动将AI模型分割为算子片段，并利用多个推理引擎对这些片段进行联合优化与执行。特别地，AutoDP采用AI智能体分析算子与引擎之间的兼容性，并采用一种新颖的贪心跨引擎推理算法……

    arXiv:2612.27689v1 Announce Type: cross  Abstract: While deploying open-source AI models on embedded devices, we found that not all operators of the models are fully supported by inference engines on heterogeneous embedded devices. This model-engine mismatch issue results in either a substantial performance penalty or additional programming workload. Specifically, model inference needs to either fall back to inefficient CPU runtimes or require manual patches to register necessary yet unsupported operators into inference engines, which is labor-intensive and error-prone. To mitigate this practical issue, we present AutoDP1, which aims to automate the entire embedded model deployment workflow. To this end, AutoDP automatically partitions AI models into operator segments and leverages multiple inference engines to jointly optimize and execute the segments. In particular, AutoDP employs AI agents to analyze operator-engine compatibility and adopts a new greedy cross-engine inference algori
    
[^40]: 我的智能体把邮件发给对的人了吗？在脱敏的智能体日志中审计收件人

    Did My Agent Email the Right Person? Auditing Recipients in Redacted Agent Logs

    [https://arxiv.org/abs/2612.27678](https://arxiv.org/abs/2612.27678)

    该研究发现隐私脱敏后的智能体日志常常丢失核查收件人错误的关键证据，但利用“成功案例先查询目标联系人、出错案例则省略该步骤”的行为对比，可将错误收件人的审计检出率从2.5%大幅提升至99.3%。

    

    一个助手报告称它将一封邮件转发给了我们的同事Kofi，但在他的邮箱地址中使用了错误的姓氏。在这次运行中，一旦地址被替换为编号别名，错误收件人与更正后的收件人会产生完全相同的日志。我们研究经过隐私过滤的日志是否保留了足够的证据来核查智能体究竟联系了谁。通过重放WorkBench中1,409条存档的发送和转发记录，我们发现163次错误发送中有94次在所有允许的更正之后产生了完全相同的日志。基于查询记录的检查器在错误实际发生的历史中仅标记出2.5%的匹配错误。然而，将相同的错误地址插入到针对相同请求的成功历史中，这一比例可提升至99.3%。成功的智能体通常会先查询目标联系人，提供了错误智能体所遗漏的证据。这种对比在未脱敏的地址下依然存在。目录成员资格检查能够捕获WorkBench中的每一个错误。在AppWorld中，通过检查所请求的关系（此处摘要截断）……

    arXiv:2612.27678v1 Announce Type: cross  Abstract: An assistant reports that it forwarded an email to our colleague Kofi, but it used the wrong surname in his address. In this run, the wrong and corrected recipients produce identical logs once addresses are replaced with numbered aliases. We study whether privacy-filtered logs preserve enough evidence to check whom an agent contacted. Replaying 1,409 archived sends and forwards from WorkBench, we find that 94 of the 163 wrong sends have identical logs after every permitted correction. A lookup-based checker flags just 2.5% of matched mistakes in the histories where they occurred. Inserting those same wrong addresses into successful histories for the same requests raises this to 99.3%. Successful agents usually looked up the intended people, supplying evidence that mistaken agents omitted. The contrast persists with unredacted addresses. Directory membership catches every WorkBench mistake. In AppWorld, checking the requested relationsh
    
[^41]: 治理AI构建的评估系统：对audit-xls智能体技能的受控研究

    Governing an AI-Built Evaluation: A Controlled Study of the audit-xls Agent Skill

    [https://arxiv.org/abs/2612.27668](https://arxiv.org/abs/2612.27668)

    该论文提出了一种13阶段、协议驱动的方法论，在持续人类权威监督下治理AI构建的系统，并通过SKV-01受控评估验证了多层防御机制——各验证层均能发现前层遗漏的缺陷。

    

    随着AI编程智能体承担越来越多的实现工作，工程师的主要任务从编写代码转变为预先规定行为并证明其已被实现。本报告描述了一种13阶段、协议驱动的方法论，该方法将成熟的系统工程、验证与确认（V&V）以及实验控制应用于在持续人类权威监督下构建的AI系统，每次重大转换都需要提供证据和书面的人类授权。该方法论在SKV-01中得到演示，这是对Anthropic发布的财务电子表格审计技能（audit-xls）的一项受控评估。AI实现智能体构建了评估系统，包括单独实现的真值基准、经过变异测试的确定性评分器以及预算受控的沙箱。独立上下文的AI辅助审查、模拟运行时鉴定和实况测试各自发现了前几层遗漏的缺陷，包括一个……（原文摘要在此处截断）

    arXiv:2612.27668v1 Announce Type: new  Abstract: As AI coding agents take on more implementation work, the engineer's main task shifts from writing code to specifying behaviour in advance and demonstrating that it was achieved. This report describes a 13-stage, protocol-driven methodology that applies established systems-engineering, verification-and-validation and experimental controls to AI-built systems under continuous human authority, with evidence and written human authorization required at each major transition. The methodology is demonstrated in SKV-01, a controlled evaluation of Anthropic's published financial-spreadsheet auditing skill (audit-xls). An AI implementation agent built the evaluation system, including a separately implemented ground-truth oracle, mutation-tested deterministic scorers and a budget-controlled sandbox. Separate-context AI-assisted review, simulated runtime qualification and live testing each exposed defects that earlier layers had missed, including a
    
[^42]: MDOBench：一个面向多学科设计优化的编程基准测试

    MDOBench: A Coding Benchmark for Multidisciplinary Design Optimization

    [https://arxiv.org/abs/2612.27619](https://arxiv.org/abs/2612.27619)

    该论文提出了MDOBench，这是首个包含66个多学科设计优化问题的编程基准测试，用于评估大语言模型实现和求解中等至高维MDO问题的能力。

    

    多学科设计优化将数值优化应用于涉及多个学科的工程设计问题。具有中等至大量设计变量的MDO问题通过基于梯度的MDO工作流程来求解。实现这些工作流程需要编写三个组件：将设计变量映射到目标和约束的原始模型、计算目标梯度和约束雅可比矩阵的导数模型，以及整体的MDO求解算法。大语言模型可以帮助减少这种实现工作量，而这正是使用这些方法的一个关键瓶颈。然而，目前尚无现有基准测试能够检验大语言模型在实现和求解广泛的中等至高维MDO问题方面的能力。我们提出了MDOBench，这是一个由66个MDO问题组成的基准测试，采用无LLM的测试框架，通过基于开源工具的参考实现来评估模型提交的代码。

    arXiv:2612.27619v1 Announce Type: new  Abstract: Multidisciplinary design optimization (MDO) applies numerical optimization to engineering design problems that involve multiple disciplines. MDO problems with moderate to large numbers of design variables are solved using gradient-based MDO workflows. Implementing these workflows requires coding three components: the primal model mapping design variables to the objective and constraints, the derivative model computing the objective gradient and constraint Jacobian, and the overall MDO solution algorithm. Large language models (LLMs) can help reduce this implementation effort, which is a critical bottleneck in the use of these methods. However, no existing benchmark tests LLMs on their ability to implement and solve a broad suite of moderate- to high-dimensional MDO problems. We introduce MDOBench, a benchmark consisting of 66 MDO problems with an LLM-free harness that evaluates submissions using reference implementations that draw on ope
    
[^43]: TC-Next：面向即插即用 ISO 11783 任务控制器的机具配置文件

    TC-Next: Implement Profiles for a Plug-and-Play ISO 11783 Task Controller

    [https://arxiv.org/abs/2612.27617](https://arxiv.org/abs/2612.27617)

    提出 TC-Next 方案，通过一个基础配置文件、扁平化机具配置文件和可复用构建模块为 ISO 11783 任务控制器的设备描述引入类型化约束，实现即插即用的互操作性，并消除自主作业机器场景下因设备不兼容带来的安全与责任风险。

    

    ISO 11783 的任务控制器（TC）在全球范围内被广泛用于处方图、分区控制和作业文档记录，但不同厂商的 TC 实现之间仍需要通过互操作测试、双边测试和复制设备描述文件才能协同工作。其根源在于架构层面：设备描述对象池（DDOP）在结构和内容上是自由开放的，一致性测试也无法对此加以校验。1993 年出于可维护性考虑选择了开放字典模式，2003 年前后移除了类型定义，2015 年又引入了基于示例的规范方式，因此细节层面的修复始终无法收敛。自主作业机器的出现移除了当今由操作员进行的人工补偿环节，这使得设备不兼容问题演变为安全与责任风险。本文提出的 TC-Next 通过一个基础配置文件、扁平化的机具配置文件以及可复用的构建模块对设备描述进行类型化，其中数据项的存在性是确定性的——分为强制、条件性、全有或全无、禁止四类，且仅允许使用明确列出的数据项。

    arXiv:2612.27617v1 Announce Type: cross  Abstract: The Task Controller (TC) of ISO 11783 is used worldwide for prescription maps, section control and documentation, but implements and TCs of different makes still need plugfests, bilateral tests and copied device descriptions to work together. The cause is architectural, because the device descriptor object pool (DDOP) is free in structure and content, and the conformance test cannot check either. An open dictionary was chosen for maintainability in 1993, typing was removed around 2003 and specification by example followed in 2015; therefore, detail fixes cannot converge. Autonomous machines remove the operator who compensates today, which turns incompatibility into a safety and liability risk. The proposed TC-Next types the device description with one Base profile, flat Implement profiles and reusable building blocks, where presence is deterministic as mandatory, conditional, all or none or forbidden, only listed data items are allowed
    
[^44]: SysWeaver：挖掘用户空间工具程序用于内核模糊测试

    SysWeaver: Mining User-space Utilities for Kernel Fuzzing

    [https://arxiv.org/abs/2612.27584](https://arxiv.org/abs/2612.27584)

    SysWeaver提出了一种面向内核子系统的模糊测试方法，通过挖掘内核自带用户空间工具程序中蕴含的内核交互逻辑，自动合成高保真的C/C++测试工具，从而突破DSL表达系统调用序列的局限，探索内核深层代码路径。

    

    内核子系统本质上是具有状态的，遍历其状态机通常需要满足复杂时序和关系约束的格式良好的系统调用序列。尽管诸如Syzlang这样的领域特定语言（DSL）能够全面描述单个系统调用，但在表达有意义的系统调用序列方面存在局限。相比之下，用C/C++编写的模糊测试工具（harness）可以编码这类序列及其细微约束，从而能够探索内核子系统中的深层代码路径。但构建此类测试工具需要领域知识和大量人工投入。然而，所需的大部分领域知识其实早已存在于随内核子系统一同发布的用户空间工具程序之中。在本文中，我们提出了SysWeaver，一个面向子系统的内核模糊测试工具，它通过将嵌入在用户空间工具程序中的内核交互逻辑与下游内核代码相“编织”，自动合成高保真度的测试工具。

    arXiv:2612.27584v1 Announce Type: cross  Abstract: Kernel subsystems are inherently stateful, and traversing their state machines often requires well-formed syscall sequences that satisfy complex temporal and relational constraints. Although a domain-specific language (DSL) such as Syzlang can comprehensively describe individual syscalls, it is limited in expressing meaningful syscall sequences. In contrast, a fuzzing harness written in C/C++ can encode such sequences and their subtle constraints, enabling exploration of deep code paths in a kernel subsystem. But building such harnesses requires domain knowledge and manual effort. Much of the required domain knowledge, however, already exists in the userspace utilities shipped with a kernel subsystem. In this paper, we present SysWeaver, a subsystem-oriented kernel fuzzer that automatically synthesizes high-fidelity harnesses by weaving the kernel-interaction logic embedded in userspace utilities with downstream kernel code. SysWeaver 
    
[^45]: 使用 Lean 4 审计 AI 辅助的数学形式化：自主性、辅助恢复与语义保真度的案例研究

    Auditing AI-Assisted Mathematical Formalization with Lean 4: A Case Study of Autonomy, Assisted Recovery, and Semantic Fidelity

    [https://arxiv.org/abs/2612.27579](https://arxiv.org/abs/2612.27579)

    该论文提出一种以 Lean 4 内核验证为核心的审计方法，将 AI 辅助数学形式化中的自主形式化、辅助恢复、内核认证与语义保真度分离评估，并通过一个25条目的正态-逆伽马变分瓶颈推导案例揭示：内核验证的证明并不保证对原始数学内容的保真度——自主形式化仅完成3/25条目，而辅助恢复可完成全部条目且仅依赖标准公理。

    

    大语言模型（LLM）能够生成看似合理的数学形式化，但经内核验证的证明只能认证被编码的命题，既不能确立其对原始文献的保真度，也无法说明整个开发过程中有多少是自主完成的。我们提出一项以制品为中心的案例研究，研究对象为包含25个条目的正态-逆伽马变分瓶颈推导，并探讨如何分别评估自主形式化、辅助恢复、内核认证、语义重建与语义保真度。在固定的 Lean 4 协议下，自主运行仅通过了25个目标条目中的3个；其中一个依赖关键的定理耗尽了其修复预算，导致21个下游条目未能尝试。单独报告的辅助恢复完成了全部23个模块，并为全部25个条目生成了形式化对应物，且仅依赖标准的 Lean/Mathlib 公理 Classical.choice、Quot.sound 和 propext。随后的重建与语义裁决（摘要内容在此处截断）

    arXiv:2612.27579v1 Announce Type: new  Abstract: Large language models (LLMs) can generate plausible mathematical formalizations, but kernel-checked proofs certify only the statements that were encoded and do not establish either source fidelity or how much of the development was autonomous. We present an artifact-centered case study of a 25-item normal-inverse-gamma variational-bottleneck derivation and investigate how autonomous formalization, assisted recovery, kernel certification, semantic reconstruction, and semantic fidelity can be evaluated separately. Under a fixed Lean 4 protocol, the autonomous run accepted 3 of 25 target items; one dependency-critical theorem exhausted its repair budget, leaving 21 downstream items unattempted. A separately reported assisted recovery completed all 23 modules and produced formal counterparts for all 25 items with only the standard Lean/Mathlib axioms Classical.choice, Quot.sound, and propext. Subsequent reconstruction and semantic adjudicati
    
[^46]: acumen：优化针对特定软件包的智能体技能

    acumen: optimizing package-specific agentic skills

    [https://arxiv.org/abs/2612.27552](https://arxiv.org/abs/2612.27552)

    该论文提出acumen框架，通过跨智能体模型的迭代定量评估来开发和优化面向特定软件包的智能体技能，并将其成功应用于Python富集分析包decoupler。

    

    通用编程智能体可以利用书面指令（即智能体技能）来获取特定软件包的知识，而无需修改模型参数。然而，目前尚不清楚大多数现有技能能否提升智能体在相关任务上的表现，甚至不清楚智能体是否决定加载这些技能。本研究提出了acumen，一个通过跨智能体模型的迭代定量评估来开发和优化特定软件包技能的框架。acumen在精心策划的任务上测量任务成功率、技能加载情况和执行成本，并利用智能体失败的反馈迭代地改进指令，还可选地辅以维基风格的长期记忆。表现最佳的版本通过验证任务选出，在保留的测试实例上进行评估，并可随软件包一同分发。我们将acumen应用于decoupler——一个用于组学数据富集分析的Python软件包。我们使用Claude Fable 5.1独立生成并优化了技能（摘要原文在此处不完整）。

    arXiv:2612.27552v1 Announce Type: new  Abstract: General-purpose coding agents can use written instructions (agent skills) to acquire package-specific knowledge without modifying model parameters. It remains unclear whether most available skills improve agent performance on relevant tasks or whether agents even decide to load them. Here, we introduce acumen, a framework for developing and optimizing package-specific skills through iterative, quantitative evaluation across agent models. acumen measures task success, skill loading, and execution cost on curated tasks and iteratively refines instructions using feedback from agent failures, optionally supported by wiki-style long-term memory. The best-performing version is selected using validation tasks, evaluated on held-out test instances, and can be distributed with the package. We applied acumen to decoupler, a Python package for enrichment analysis of omics data. We generated and optimized skills independently using Claude Fable 5.1 
    
[^47]: 使用大语言模型智能体发现社会公益开源软件：一个精选数据集

    Discovering Open Source Software for Social Good with LLM Agents: A Curated Dataset

    [https://arxiv.org/abs/2612.27548](https://arxiv.org/abs/2612.27548)

    本文提出一种基于大语言模型智能体的自动化流水线，用于从GitHub大规模发现并标注社会公益开源软件项目，对已知项目的识别率达93%，并经人工审查确认了450个新项目，从而构建了一个精选数据集。

    

    社会公益开源软件项目旨在应对医疗健康、教育和社区安全等社会挑战。近期研究表明，OSS4SG社区比传统开源软件社区更能留住贡献者，但这些发现依赖于来自两个提名制目录的同一批437个项目。扩充这一数据集需要判断每个候选项目的社会目的和预期受益者，这是一项无法规模化的人工任务。我们提出了一种自动化流水线，其中大语言模型智能体对每个代码仓库进行调查，判断其是否属于OSS4SG项目，分配可持续发展目标（SDG）标签，并记录相关证据。我们在已知的OSS4SG项目上对该流水线进行评估，并将其应用于从GitHub挖掘的10,000个项目。该流水线识别出93%的已知OSS4SG项目，并恢复了其中77%的SDG标签（精确率为22%）。人工审查确认了450个新的OSS4SG项目。在流水线接受的166个项目中……

    arXiv:2612.27548v1 Announce Type: cross  Abstract: Open Source Software for Social Good (OSS4SG) projects address societal challenges such as healthcare, education, and community safety. Recent studies show that OSS4SG communities retain contributors better than conventional OSS, but these findings rest on the same 437 projects from two nomination-based directories. Expanding this set requires judging each candidate's social purpose and intended beneficiaries, a manual task that does not scale.   We propose an automated pipeline in which large language model (LLM) agents investigate each repository, decide whether it is OSS4SG, assign Sustainable Development Goal (SDG) labels, and record the evidence. We evaluate it on known OSS4SG projects and apply it to 10,000 projects mined from GitHub.   The pipeline identifies 93% of known OSS4SG projects and recovers 77% of their SDG labels (22% precision). Manual review confirms 450 new OSS4SG projects. Among the 166 pipeline-accepted projects 
    
[^48]: 从磁吸到粘性：企业参与程度与开源软件（OSS）关系的大规模研究

    From Magnetic to Sticky: A Large-Scale Study of How Corporate Involvement Relates to OSS

    [https://arxiv.org/abs/2612.27547](https://arxiv.org/abs/2612.27547)

    通过对1,540个GitHub项目的大规模分析，研究发现企业参与程度决定了开源项目“由谁构建及如何工作”——高企业参与项目社区稳定但封闭、难以吸引和留住新贡献者——而对“构建什么”没有影响。

    

    如今，公司为广泛使用的开源软件提供了大量开发工作，但企业参与程度与项目社区及代码之间的关系仍鲜为人知。我们研究了1,540个GitHub项目（1170万次提交），将其划分为四个企业参与层级，发现参与层级与“谁在构建项目以及如何工作”相关，但与“构建什么”无关。企业主导的项目通常由单一公司主导（企业提交占比中位数为90%，而社区驱动项目为51%），形成了稳定且核心成员留存率高的社区，但吸引的新贡献者最少，且贡献者流失最为严重。在高企业参与下，更少的新人能够晋升为核心贡献者（8.6%对比13.4%），但那些成功晋升的人留存时间明显更长，且主要在工作日办公时间提交代码。最后，项目企业参与程度的转变与项目自身的变化相吻合（摘要在此处截断）。

    arXiv:2612.27547v1 Announce Type: new  Abstract: Companies now supply much of the development behind widely used open-source software, yet little is known about how the degree of corporate involvement relates to a project's community and code. We study 1,540 GitHub projects (11.7M commits) stratified into four corporate involvement levels and find that the level is associated with who builds a project and how they work, but not with what they build. Corporate-dominated projects are dominated by a single company (a median 90% of corporate commits, versus 51% in community-driven ones) and form stable, high core retention communities, yet attract the fewest new contributors and show the most negative contributor retention. Fewer newcomers reach core-contributor status under high corporate involvement (8.6% versus 13.4%), but those who do stay substantially longer and commit mostly during weekday office hours. Finally, shifts in a project's corporate involvement coincide with shifts in its
    
[^49]: Penro Loop：有限上下文窗口内的无尽攀升

    Penro Loop: The Endless Ascent Inside a Finite Context Window

    [https://arxiv.org/abs/2612.27532](https://arxiv.org/abs/2612.27532)

    Penro Loop是一种无需训练的上下文自管理方法，让智能体模型自主决定何时整理上下文、保留哪些内容，并通过多级摘要目录按需召回原文，从而在削减推理成本的同时提升多轮任务的准确率。

    

    在标准智能体循环中，上下文会随任务推进而持续增长。即使使用前缀KV缓存，反复读取不断扩大的历史记录也会产生高昂的推理成本。扩大上下文窗口只是推迟了容量耗尽的时刻，而将较长的历史压缩为有限的摘要则可能丢失关键细节。此外，无关或已被取代的历史信息可能会干扰推理，因此更长的上下文并不一定带来质量提升。我们提出Penro Loop，一种无需训练的上下文自管理方法，使执行任务的模型能够将任务语义与推理成本相结合，自主决定何时整理上下文、保留哪些内容，以及何时通过多级摘要目录召回原文。在我们的两个主要模型上，Penro Loop将128K上下文下的多轮数据分析总准确率从69.0%提升至70.3%，同时降低19%的成本，并提高了平均多阶段软件工程任务的表现（原文在此处截断）。

    arXiv:2612.27532v1 Announce Type: cross  Abstract: In a standard agent loop, context grows continuously as a task progresses. Even with prefix KV caching, repeatedly reading an expanding history incurs steep inference cost. Enlarging the context window only postpones capacity exhaustion, while compressing longer histories into a bounded summary risks losing critical details. Moreover, irrelevant or superseded history can interfere with reasoning, so a longer context does not necessarily improve quality.   We introduce Penro Loop, a training-free context self-management method enabling the task-executing model to combine task semantics with inference cost, autonomously deciding when to organize context, what to retain, and when to recall original text via a multi-level summary directory.   Across our two primary models, Penro Loop raises aggregate multi-turn data-analysis accuracy at 128K from 69.0% to 70.3% while cutting cost by 19%, and lifts average multi-stage software engineering s
    
[^50]: 大语言模型机器遗忘的鲁棒性评估：基于RECAP的遗忘知识恢复实证研究

    Robustness Evaluation of LLMs Unlearning: An Empirical Study of Forgotten Knowledge Recovery with RECAP

    [https://arxiv.org/abs/2612.27494](https://arxiv.org/abs/2612.27494)

    提出了RECAP鲁棒性评估协议，实证证明黑盒对抗性探测能够恢复大语言模型在标准评估下被认为已遗忘的知识，揭示了现有机器遗忘方法在对抗攻击下的脆弱性。

    

    大语言模型（LLM）的机器遗忘旨在从已训练模型中移除特定目标知识。然而，现有的评估方法通常在良性条件下评估遗忘效果，其对对抗性恢复的鲁棒性尚不明确。我们提出了RECAP（RECovery via Adversarial Probing，通过对抗性探测实现恢复），这是一个系统性的鲁棒性评估协议，涵盖七种黑盒攻击方法和三种提示策略，并覆盖基于回忆和基于识别两类恢复方式。我们使用RECAP开展的实证研究表明，黑盒对抗性探测能够恢复在标准评估下被认定为已遗忘的知识。我们的实验涵盖五种骨干模型和七种机器遗忘基线方法，包括来自TOFU（面向目标知识遗忘的问答基准）的252,000个实例，以及来自WMDP（面向危险知识遗忘的多选题基准）的1,072,980个实例。在TOFU上，相对于良性条件，对抗性探测使ROUGE-L提高了21.6%，USECS提高了26.7%。

    arXiv:2612.27494v1 Announce Type: cross  Abstract: Large language models (LLMs) unlearning seeks to remove targeted knowledge from trained models. However, existing evaluations often assess forgetting under benign conditions, leaving robustness to adversarial recovery unclear. We introduce RECAP (RECovery via Adversarial Probing), a systematic robustness evaluation protocol covering seven black-box attack methods and three prompting strategies across recall-based and recognition-based recovery. Our empirical study with RECAP shows that black-box adversarial probing can recover knowledge deemed forgotten under standard evaluation. Our experiments span five backbones and seven unlearning baselines, covering 252,000 instances from TOFU, a question-answering benchmark for targeted knowledge forgetting, and 1,072,980 instances from WMDP, a multiple-choice benchmark for hazardous knowledge unlearning. On TOFU, adversarial probing increases ROUGE-L by 21.6% and USECS by 26.7% relative to beni
    
[^51]: 硬件依赖型测试套件中环境配置与执行的自动化：一项实证研究

    Automating Environment Configuration and Execution in Hardware-Dependent Test Suites: An Empirical Study

    [https://arxiv.org/abs/2612.27290](https://arxiv.org/abs/2612.27290)

    该实证研究聚焦于以Android相机图像测试套件（ITS）为代表的硬件依赖型测试，探索环境配置与测试执行过程的自动化，以减少对手动物理设置和半自动操作的依赖。

    

    移动设备已成为现代生活不可或缺的一部分，支持着广泛的日常活动。在其众多功能中，移动摄影得到了长足发展，同时这些设备也越来越多地被用作生产力工具和工作工具。特别是，基于Android的移动设备在部署之前需要通过相机图像测试套件（ITS）——这是兼容性测试套件（CTS）验证器中专门用于相机验证的框架。ITS框架评估Android设备拍摄的图像，以确保其符合预期特性，并满足预定义的图像质量与正确性标准。这些测试需要物理装置，通常以手动或半自动方式执行。其中许多测试必须与校准图表或特定目标图像精确对齐，并在受控的照明水平下进行。然而，这些环境条件……

    arXiv:2612.27290v1 Announce Type: cross  Abstract: Mobile devices have become an integral part of modern life, supporting a wide range of daily activities. Among their various functionalities, mobile photography has seen substantial growth, while these devices are increasingly used as productivity and work tools. In particular, Android-based mobile devices need to pass the Camera Image Test Suite (ITS), a framework part of the Compatibility Test Suite (CTS) Verifier, which is specifically designed for camera validation, before deployment. The ITS framework evaluates images captured by Android devices to ensure they meet expected characteristics and comply with predefined image quality and correctness criteria. The tests require a physical setup and are typically executed manually or semi-automatically. Many of these tests must be precisely aligned with calibration charts or specific target images and performed under controlled illumination levels. However, these environmental condition
    
[^52]: Prospector：使用大语言模型合成日志告警规则

    Prospector: Synthesizing Log Alerting Rules with LLMs

    [https://arxiv.org/abs/2612.27255](https://arxiv.org/abs/2612.27255)

    PROSPECTOR通过解耦架构，利用LLM在离线阶段将海量日志提炼为模板并自动生成告警规则，再以优化的流式查询高速执行，从而在避免逐条日志LLM推理成本和延迟的情况下实现故障自动检测。

    

    在微软Azure PhyNet中，我们每天从物理网络基础设施中收集超过700亿条日志。这些日志捕捉了检测、预测和预防服务级故障所需的潜在信号。然而，实现这一检测的自动化非常困难，因为日志本质上是非结构化的，且其含义（消息背后的“意图”）对于识别真实问题至关重要。我们提出了PROSPECTOR，一个使用大语言模型从日志中自动合成告警规则的系统。PROSPECTOR采用解耦架构来结合语义推理与高速执行：离线无监督学习阶段使用LLM将日志提炼为模板，并从有限的规则分类体系中提出具体的规则参数；执行阶段则将这些规则编译并作为优化的流式查询运行。这一设计使PROSPECTOR无需承担逐条日志进行LLM推理的成本和延迟即可识别故障。

    arXiv:2612.27255v1 Announce Type: cross  Abstract: At Microsoft Azure PhyNet, we collect over 70 billion logs per day from our physical networking infrastructure. These logs capture latent signals necessary to detect, predict, and preempt service-wide failures. However, automating this detection is difficult because logs are inherently unstructured and their meaning (the "intent" behind the message) is critical for identifying genuine issues. We present PROSPECTOR, a system that uses Large Language Models to automatically synthesize alerting rules from logs. PROSPECTOR uses a decoupled architecture to combine semantic reasoning and high-speed execution: an offline unsupervised learning phase uses LLMs to distill logs into templates and propose concrete rule parameters from a bounded rule taxonomy, while an execution phase compiles and runs these rules as optimized streaming queries. This design enables PROSPECTOR to identify failures without the cost or latency of per-log LLM inference
    
[^53]: Text-to-SQL 中的用户意图对齐：业务意图澄清与 SQL 实现澄清的比较

    User-Intent Alignment in Text-to-SQL: Comparing Business-Intent and SQL-Realisation Clarification

    [https://arxiv.org/abs/2612.27249](https://arxiv.org/abs/2612.27249)

    该论文比较了 Text-to-SQL 中数据库对接前的业务意图澄清（BIF）与对接中的 SQL 实现澄清（SIF），发现二者分别解决不同层面的意图歧义，组合使用可将 BIRD 执行准确率提升至 65.71%，显著优于单独使用。

    

    Text-to-SQL 系统可能生成可执行但未能反映用户真实信息需求的查询。我们比较了在数据库对接（grounding）之前进行的业务意图澄清（BIF）与在对接过程中进行的 SQL 实现澄清（SIF），并评估二者单独使用及组合使用的效果。我们在零样本设置下使用 GPT-5-mini 在 1,534 条 BIRD 开发集查询上评估了仅 BIF、仅 SIF 以及 BIF+SIF 三种方式。模拟用户在回答澄清问题时可以访问基准问题、证据和标准 SQL，但标准 SQL 不会传递给最终的 SQL 生成器。对 807 条保留的澄清问题的分析显示，BIF 主要针对目标含义和结果选择，而 SIF 则侧重于表关系、连接、标识符和输出形式。官方 BIRD 执行准确率分别为：仅 BIF 59.71%，仅 SIF 56.13%，BIF+SIF 65.71%，配对差异具有统计显著性。在 486 条结果不同的查询中，BIF…

    arXiv:2612.27249v1 Announce Type: cross  Abstract: Text-to-SQL systems may generate executable queries that do not reflect users' intended information needs. We compare business-intent clarification before database grounding (BIF) and SQL-realisation clarification during grounding (SIF), individually and together. We evaluate BIF-only, SIF-only, and BIF-SIF on 1,534 BIRD development queries using GPT-5-mini in a zero-shot setting. A simulated user answers clarification questions with access to the benchmark question, evidence, and gold SQL, but gold SQL is not passed to the final SQL generator. Analysis of 807 retained clarification questions shows that BIF mainly addresses target meaning and result selection, while SIF focuses on table relationships, joins, identifiers, and output form. Official BIRD execution accuracy is 59.71% for BIF-only, 56.13% for SIF-only, and 65.71% for BIF-SIF, with statistically significant paired differences. Across 486 queries with differing outcomes, BIF-
    
[^54]: 让参与产生实际影响：一家出行领域中小企业可追溯的负责任AI治理纵向案例研究

    Making Participation Consequential: A Longitudinal Case Study of Traceable Responsible-AI Governance in a Mobility SME

    [https://arxiv.org/abs/2612.27247](https://arxiv.org/abs/2612.27247)

    该论文通过一家出行领域中小企业的纵向案例研究，将利益相关者的AI伦理关切转化为七项ORRI原则，并构建了包含18项指标的评估框架，实现了对负责任AI治理在工程实践与组织中采纳情况的可追溯评估。

    

    负责任AI项目往往产生一系列原则，却未能展示这些原则如何改变工程实践，也未能说明应如何评估这些原则在组织中的采纳情况。我们报告了一项针对一家AI赋能的出行领域中小企业开展的“开放与负责任研究与创新”（ORRI）干预的纵向设计案例研究。证据基础包括七次参与式工作坊（146人次参与）、两次专家访谈、面向开发者的负责任设计干预（涉及六名工程师）、治理与变革记录，以及一个包含18项指标的评估框架。各利益相关者群体反复提出的需求涉及：有意义的人类控制、可见的系统状态、用户可配置的信息、具有不确定性感知能力的增强现实（AR）、数据最小化、包容性感知，以及防止通知过载。这些关切被转化为七项ORRI原则和一项伦理……（原文摘要在此处截断）

    arXiv:2612.27247v1 Announce Type: cross  Abstract: Responsible-AI programs often produce principles without demonstrating how those principles alter engineering practice or how their organizational uptake should be evaluated. We report a longitudinal design case study of an Open and Responsible Research and Innovation (ORRI) intervention in an AI-enabled mobility Small and Medium-sized Enterprise (SME). The evidence base combines seven participatory workshops (146 workshop participations), two expert interviews, a developer-facing responsible-design intervention with six engineers, governance and change records, and an 18-indicator evaluation framework. Across stakeholder groups, recurring requirements concerned meaningful human control, visible system state, user-configurable information, uncertainty-aware Augmented Reality (AR), data minimization, inclusive perception, and protection against notification overload. These concerns were translated into seven ORRI principles, an Ethics a
    
[^55]: 表示至关重要：用于更高效AI辅助重构检测的多视图代码表示

    Representation Matters: Multi-View Code Representations for More Effective AI-Assisted Refactoring Detection

    [https://arxiv.org/abs/2612.27236](https://arxiv.org/abs/2612.27236)

    本文证明在模型架构不变的前提下，仅通过融合序列与结构两种代码表示（多视图拼接嵌入），即可显著提升AI辅助重构检测的精确性与稳定性。

    

    先前的研究要么将源代码表示为捕获词法线索的标记序列，要么将其表示为使层次结构显式化的语法结构，而多视图方法则将代码表示方式与模型设计绑定在一起。本文探讨的问题是：在模型保持不变的情况下，仅通过丰富代码表示能否改善重构检测效果。研究假设是：将序列视图与结构视图相结合，比任何单一视图都能带来更精确、更稳定的检测结果。在一项受控实验中，分别独立训练一个Transformer编码器和一个图神经网络，冻结二者的嵌入表示，再由一个轻量级分类器使用二者的拼接结果。数据集包含从24个开源仓库中抽取的6,000个Python函数对，标签经过专家对样本的验证，评估采用按提交分组的十折交叉验证。结果表明，多视图表示在各项指标上显著优于两个单视图基线方法。

    arXiv:2612.27236v1 Announce Type: cross  Abstract: Prior studies represent source code either as token sequences, which capture lexical cues, or as syntactic structures, which make hierarchy explicit, and multi-view approaches tie the representation to the model design. This paper asks whether enriching the code representation alone, with the model unchanged, improves refactoring detection. The hypothesis is that combining sequential and structural views yields more precise and stable detection than either single view. In a controlled experiment, a Transformer encoder and a graph neural network are trained independently, their embeddings are frozen, and a lightweight classifier uses their concatenation. The dataset contains 6,000 Python function pairs drawn from 24 open-source repositories, with labels validated by experts on a sample, and evaluation uses ten-fold cross-validation grouped by commit. The multi-view representation significantly outperforms both single-view baselines acro
    
[^56]: Codar-Bio-Bench：基于证据支撑的多模态评分评估自主智能体在开放式生物信息学研究中的表现

    Codar-Bio-Bench: Evaluating Autonomous Agents on Open-Ended Bioinformatics Studies with Evidence-Grounded Multimodal Scoring

    [https://arxiv.org/abs/2612.25928](https://arxiv.org/abs/2612.25928)

    Codar-Bio-Bench 是一个包含 20 项开放式生物信息学研究任务的基准，通过多模态评审器核查智能体的报告、图表与证据引用，实现了无需唯一参考答案的基于证据的自主智能体评估，并揭示了不同智能体与模型间约 34.6 分的性能差距。

    

    在开放式生物信息学研究中，多种分析都可以支持站得住脚的结论。因此，评估自主智能体需要考察它如何论证自己的结论，即使不存在唯一的参考答案。我们提出了 Codar-Bio-Bench，这是一个包含 20 项基于公开数据集（0.39 MB–16.4 GB）研究的基准。智能体在沙盒中选择并执行一项分析，然后提交报告、图表和源数据表。一个多模态评审器对研究进行评估，并将图表与其数据来源进行核对。代码在 347 条研究标准和 62 个图表单元上汇总评分，应用误差上限，并从执行日志中核实引用内容。我们分别报告过程得分与资源使用情况。在 15 种配置（共 300 次运行）中，使用未取整的平均值，八个智能体在 DeepSeek-V4.1-Flash-1017 上的平均分差距为 34.61 分（44.70–79.32），八个模型在 Codar 中的平均分差距为 34.68 分（57.09–91.76）。在模型比较的 160 次运行中，120 次运行……（原文摘要到此截断）

    arXiv:2612.25928v1 Announce Type: new  Abstract: In open-ended bioinformatics research, several analyses can support defensible conclusions. Evaluating an autonomous agent therefore requires assessing how it justifies its claims, even when no single reference answer exists. We introduce Codar-Bio-Bench, a benchmark of 20 studies on public datasets (0.39 MB-16.4 GB). Agents choose and execute an analysis in a sandbox, then submit a report, figures, and source tables. A multimodal judge assesses the research and checks plots against their sources. Code aggregates grades across 347 research criteria and 62 figure units, applies error caps, and verifies quotations from execution logs. We report process scores and resource use separately. Across 15 configurations (300 runs), the spread in mean scores is 34.61 points for eight agents on DeepSeek-V4.1-Flash-1017 (44.70-79.32) and 34.68 for eight models in Codar (57.09-91.76), using unrounded means. Of 160 runs in the model comparison, 120 sco
    
[^57]: PDF Looker Pro：一个开源的可标注 PDF 阅读器与文档编辑器

    PDF Looker Pro: an open-source annotating PDF reader and document editor

    [https://arxiv.org/abs/2612.25222](https://arxiv.org/abs/2612.25222)

    本文介绍了开源桌面 PDF 阅读器与编辑器 PDF Looker Pro，其 PDF 层用 TypeScript 从零编写、仅依赖 pdf.js 渲染引擎，并总结了实现直接写入 PDF 的注释与编辑功能时必须遵守的三个关键不变量。

    

    便携式文档格式阅读器数量众多，但能够直接写入 PDF 本身（而非在其旁边保存注释）的开源阅读器却很少：大多数要么只是渲染页面并将注释保存在附属文件中，要么依赖大型商业级引擎。本文介绍了 PDF Looker Pro，这是一个桌面 PDF 阅读器、注释工具和页面编辑器，其 PDF 层完全用 TypeScript 从零编写，其唯一的运行时依赖是 pdf.js 渲染引擎。我们报告的是工程实践而非新算法，因为这类系统中有趣的失败之处在于那些既易于表述又易于违反的不变量。本文详细考察了其中三个：增量注释写入器必须按照“现有减去被替换，加上新增”的方式重建页面的 /Annots 数组，否则每次保存时都会重复所有注释并复活所有已删除的注释；全文档重写必须具体化页面此前继承的属性，否则在扁平化页面树时会……（摘要在此处被截断）

    arXiv:2612.25222v1 Announce Type: cross  Abstract: Portable Document Format (PDF) readers are abundant, but open-source readers that write into a PDF rather than beside it are not: most either render the page and keep annotations in a sidecar, or depend on a large commercial-grade engine. This paper describes PDF Looker Pro, a desktop PDF reader, annotator and page editor whose PDF layer is written from scratch in TypeScript and whose only runtime dependency is the pdf.js rendering engine. We report the engineering rather than a new algorithm, because the interesting failures in this kind of system are invariants that are easy to state and easy to violate. Three are examined in detail: an incremental annotation writer must rebuild a page's /Annots from ``existing minus replaced, plus new'' or it will duplicate every annotation on every save and resurrect every deleted one; a whole-document rewrite must materialise attributes a page previously inherited, or flattening the page tree sile
    
[^58]: 创造者、乌龟与提线师：实现更简单、更安全计算的运行时反射三轴

    Creators, Turtles and Puppeteers: Three Axes of Runtime Reflection for Simpler, Safer Computing

    [https://arxiv.org/abs/2612.24412](https://arxiv.org/abs/2612.24412)

    论文提出一种反射式架构，通过区分求值阶段、实现层与控制平面这三个反射轴，可自动为每个程序同时提供正交持久化、进程迁移、实时重优化、动态升级与细粒度能力安全等特性，从而显著简化软件开发。

    

    正交持久化、运行中进程跨机器与处理器架构的迁移、实时重优化、动态软件升级以及基于细粒度能力的安全机制——这些特性此前都曾各自通过艰苦卓绝的工程努力分别实现。我认为，一种反射式架构能够自动地为每个程序同时提供所有这些特性，从而显著简化软件开发。为了描述这一架构，我区分了三个通常在“元”前缀下被混为一谈的、定义明确的反射轴：求值阶段（ante/post：负责准备计算的部分）、实现层（hypo/hyper：负责实现计算的部分），以及控制平面（back/front：负责控制计算的主体）。我引入了一个通用的迁移概念：一个后方计算在不改变其前方计算可观察行为的前提下，改变前方计算的下层计算。后方计算与迁移不仅能够提供……

    arXiv:2612.24412v1 Announce Type: cross  Abstract: Orthogonal persistence, migration of running processes across machines and processor architectures, live reoptimization, dynamic software upgrades and security based on fine-grained capabilities---these features have each been separately achieved before through heroic engineering. I argue that a reflective architecture can automatically provide all these features together to every program, thereby significantly simplifying software development. To describe this architecture, I distinguish three well-defined axes of reflection often conflated under the prefix "meta": evaluation stages (ante/post: what prepares a computation), implementation layers (hypo/hyper: what implements it), and control planes (back/front: who controls it). I introduce a general concept of migration, wherein a back-computation changes its front-computation's hypo-computation while preserving observable behavior. Not only can back-computations and migration provide
    
[^59]: ADAGE：基于蓝图图演化与维基知识库的自动出价算法自动发现

    ADAGE: Automated Discovery of Auto-Bidding via Blueprint Graph Evolution with a Wiki Knowledge Base

    [https://arxiv.org/abs/2612.10949](https://arxiv.org/abs/2612.10949)

    该论文提出ADAGE，首次将LLM驱动的算法发现端到端应用于自动出价领域，以蓝图图（元设计与计算图的结合）作为演化候选在图层面进行修改，并利用维基知识库系统化组织与复用搜索经验，从而实现自动出价算法的自动化发现。

    

    自动出价需要在有限预算下进行序贯决策，而开发有效的算法仍然非常耗费人力。基于大语言模型（LLM）的方法可以将每个算法视为一个候选，并通过跨代演化候选来自动化这一过程。然而，现有方法通常直接演化源代码，要求每一处设计更改都以可执行代码的形式实现。此外，来自不同搜索分支的知识缺乏系统化的组织，使得先前的搜索经验难以复用。为解决这些局限，我们提出了ADAGE——首个将LLM驱动的算法发现端到端应用于自动出价的工作。ADAGE将蓝图图本身作为演化候选，把元设计与设计描述和计算图集成在一起。元设计与设计描述在图层面指导对计算算子及其连接的修改。通过将设计理由与计算图关联，并结合维基知识库系统化地组织与复用搜索过程中积累的知识……（原文摘要在此处截断）

    arXiv:2612.10949v1 Announce Type: new  Abstract: Auto-bidding requires sequential decisions under limited budgets, and developing effective algorithms remains labor-intensive. LLM-based approaches can automate this process by treating each algorithm as a candidate and evolving candidates across generations. Existing methods, however, usually evolve source code directly, requiring every design change to be implemented as executable code. Moreover, knowledge from different search branches is not systematically organized, making prior search experience difficult to reuse. To address these limitations, we present ADAGE, the first end-to-end application of LLM-driven algorithm discovery to auto-bidding. ADAGE treats the blueprint graph itself as the evolutionary candidate, integrating a meta-and-design description with a computation graph. The meta-and-design description guides modifications to computational operators and their connections at the graph level. By linking design rationale wit
    
[^60]: 治理模型权重文件：身份标识、声明式编辑、修订记录与运行时监控

    Governing Model Weight Files: Identity, Declared Edits, Revision Records and a Runtime Watch

    [https://arxiv.org/abs/2612.08178](https://arxiv.org/abs/2612.08178)

    Selvedge 是一个不依赖任何 GPU 库或机器学习框架的 Rust 工具包，通过文件身份记录、变更报告与声明式字节级编辑、带强制规则的修订账本以及运行时监控，为 GGUF 和 safetensors 模型权重文件提供完整的治理能力。

    

    Selvedge 是一个用于治理 GGUF 和 safetensors 模型文件的 Rust 工具包。它记录文件的身份信息，报告两个文件之间的变化，并判断某项声明式编辑是否能解释该变化；它支持应用和撤销已声明的字节级编辑；维护一个无签名的修订账本，记录哪个文件被批准用于服务；并在告警触发后记录运行时监控所执行的操作。其依赖中不包含任何 GPU 库或机器学习框架。一个经过构造输入测试的读取器 crate 可解析两种格式；围绕它的是：只报告数值而不设阈值的权重统计、经过逐字节测试且支持应用、反转、变基和解释的补丁格式、具有三条强制规则和回滚机制的账本、用于实验策略的类型化契约，以及带有控制器的运行时封套记录（控制器的故障最终会进入终止状态）。每项属性都是由具名测试或源码检查所支撑的声明，并通过运行发布流程生成一个完整的演练事件。

    arXiv:2612.08178v1 Announce Type: cross  Abstract: Selvedge is a Rust toolkit for governing GGUF and safetensors model files. It records what a file is, reports what changed between two files and whether a declared edit accounts for the change, applies and withdraws declared byte-level edits, keeps an unsigned revision ledger of which file is approved to serve, and records what a runtime watch did after an alarm. No GPU library or machine-learning framework is among its dependencies. One reader crate, tested on crafted input, parses both formats; around it sit weight statistics that report numbers without thresholds, a patch format with apply, invert, rebase and explain tested byte for byte, a ledger with three enforced rules and rollback, a typed contract for experiment policies, and a runtime envelope record with a controller whose faults end in a terminal state. Each property is a claim backed by named tests or a source check, and a worked incident is generated by running a release 
    
[^61]: SAFE-IR：面向智能体事件恢复的证据约束授权

    SAFE-IR: Evidence-Constrained Authorization for Agentic Incident Recovery

    [https://arxiv.org/abs/2612.05996](https://arxiv.org/abs/2612.05996)

    该论文提出SAFE-IR系统，通过确定性的证据约束修复授权（ECRA）门控机制，依据遥测完整性、症状佐证和操作风险对语言模型智能体提出的事件修复方案进行放行、拒绝或转人工审批，从而在提升安全性的同时揭示了恢复效率的权衡。

    

    语言模型智能体可以提出运维修复方案，但一个看似合理的提案并不意味着有权更改生产服务。本文介绍了SAFE-IR，一个基于Java和Spring Boot的开源原型系统，它将修复提案与一个确定性门控机制——证据约束修复授权（ECRA）——分离开来。由基于规则或本地部署的Ollama提案者提出操作建议；ECRA根据遥测数据的完整性、症状的佐证情况以及操作风险，来允许、拒绝该操作，或将其搁置等待人工审批。在六个固定的合成事件中，该门控机制消除了未使用它时出现的两次不安全执行，但由于审批从未被授予且被拒绝的提案从未被修订，合成恢复的数量从五个下降到两个。在该合成评估中，恢复结果是由预言机指定的，而非在运行中的工作负载上观测到的，因此这些结果仅说明了一种权衡关系，并不能衡量实际效力。一项初步的实时故障注入……（摘要截断）

    arXiv:2612.05996v1 Announce Type: cross  Abstract: Language-model agents can propose operational fixes, but a plausible proposal is not authorization to change a production service. This article describes SAFE-IR, an open source Java and Spring Boot prototype that separates remediation proposals from a deterministic gate, Evidence-Constrained Remediation Authorization (ECRA). A rule-based or locally hosted Ollama proposer suggests an action; ECRA allows it, denies it, or holds it for human approval based on telemetry completeness, corroborating symptoms, and action risk. Across six fixed synthetic incidents, the gate removed both unsafe executions seen without it, but synthetic recoveries fell from five to two because approvals were never granted and denied proposals were never revised. In that synthetic evaluation, recovery is assigned by an oracle, not observed on running workloads, so these outcomes illustrate the tradeoff and do not measure efficacy. A preliminary live fault-inject
    
[^62]: StatePortal：用于测试交互式软件深层状态的智能体检查点合成方法

    StatePortal: Agentic Checkpoint Synthesis for Testing Deep States in Interactive Software

    [https://arxiv.org/abs/2611.23257](https://arxiv.org/abs/2611.23257)

    StatePortal 提出了一种智能体方法，能从自然语言测试用例和只读源码中自动合成可版本化、可重放的检查点，从而解决交互式 GUI 软件测试中反复到达深层状态的成本瓶颈。

    

    大型语言模型降低了为具有图形用户界面（GUI）的交互式软件生成代码的工作量。对于此类软件，一个关键的测试瓶颈是到达深层状态，即需要较长交互历史才能到达的状态。到达该状态的成本在每次代码提交间反复产生，而本可摊销该成本的 GUI 自动化技术又依赖于自渲染引擎所不提供的 DOM 或无障碍树。我们提出 StatePortal，这是一个智能体，它能够基于自然语言功能测试用例和对目标源代码的只读访问，合成一个检查点——一种能够恢复该状态、可版本化且可重放的制品。检查点通过一个针对每个应用的钩子来恢复，该钩子由一个引导智能体一次性绑定或合成，无需手写钩子代码。由于检查点可能在满足状态检查的同时渲染不正确，检查点通过程序化状态与视觉相结合的混合评估进行评分：验收标准……

    arXiv:2611.23257v1 Announce Type: cross  Abstract: Large language models have reduced the effort to generate code for interactive software with graphical user interfaces (GUIs). For such software, a key testing bottleneck is reaching a deep state, one that requires a long interaction history. The cost of reaching it recurs across commits, and the GUI automation that could amortize it assumes a DOM or accessibility tree that self-rendered engines do not expose. We introduce StatePortal, an agent that synthesizes a checkpoint, an artifact that restores that state and can be versioned and replayed, from a natural-language functional test case and read-only access to the target's source code. The checkpoint is restored through a per-application hook that an onboarding agent binds or synthesizes once without hand-written hook code. Because a checkpoint can satisfy state checks while rendering incorrectly, checkpoints are scored by hybrid programmatic-state and visual evaluation: acceptance 
    
[^63]: FastCI：面向大语言模型训练框架的高效GPU密集型持续集成

    FastCI: Efficient GPU-Intensive CI for LLM Training Frameworks

    [https://arxiv.org/abs/2610.01967](https://arxiv.org/abs/2610.01967)

    FastCI通过利用运行时证据选择并剪枝测试、优先调度高风险测试以及优化测试工作负载，显著提升了大语言模型训练框架中GPU密集型持续集成的效率。

    

    随着大语言模型（LLM）在规模和复杂性上的不断增长，其训练框架也在快速演进。因此，持续集成（CI）对于维护这些框架的质量和稳定性至关重要。然而，与传统软件不同，LLM训练框架的持续集成依赖于GPU密集型测试，这些测试通常涉及完整的模型训练或评估，这使得持续集成本身成为快速开发过程中的新瓶颈。本文提出了FastCI，一个提升LLM训练框架持续集成效率的框架。FastCI利用运行时证据来选择受影响的测试，并剪枝那些在等价上下文中执行已变更代码的测试。随后，FastCI优先调度高风险测试以更早地暴露潜在故障，并在每个测试预期验证范围之外的维度上优化测试工作负载。该框架在我们的LLM训练框架的持续集成工作负载上进行了评估。

    arXiv:2610.01967v1 Announce Type: cross  Abstract: As large language models (LLMs) keep growing in size and complexity, their training frameworks evolve at a rapid pace as well. Therefore, continuous integration (CI) is critical for maintaining the quality and stability of these frameworks. However, unlike traditional software, CI for LLM training frameworks relies on GPU-intensive tests, which usually involve complete model training or evaluation. This leads CI itself to become a new bottleneck for fast-paced development. In this paper, we introduce FastCI, a framework that improves the efficiency of CI for LLM training frameworks. FastCI leverages runtime evidence to select affected tests and prune tests that execute changed code in equivalent contexts. Then FastCI prioritizes high-risk tests to expose potential failures earlier, and optimizes test workloads along dimensions outside the intended validation scope of each test. Evaluated on the CI workload of our LLM training framework
    
[^64]: 智能体基准测试真的名副其实吗？对工具使用型智能体环境的可执行契约审计

    Do Agent Benchmarks Do What They Say? An Executable-Contract Audit of Tool-Using Agent Environments

    [https://arxiv.org/abs/2609.37315](https://arxiv.org/abs/2609.37315)

    该论文提出将工具接口声明视为可执行契约来审计工具使用型智能体基准测试，发现基准测试盲目信任模拟工具的执行结果，并揭示了现有审计方法对隐藏在分数之下的工具缺陷普遍存在漏检问题。

    

    工具使用型智能体正在进入错误操作会带来真实代价的场景，而认证这些智能体的基准测试依据每个模拟工具调用所报告的执行结果进行评分，默认工具确实执行了其接口所宣称的操作。我们调研的审计分类体系中没有任何类别涵盖这一假设，而隐藏在分数之下的缺陷会在每次重跑时持续存在。我们将工具的对外声明视为可执行契约，对照该契约检查其实现，并通过任务文件和评估器代码追踪每个分数的来源，直至由缺陷工具本应写入的状态所导出的判定结果。在四个基准测试的34个被审计的状态修改型工具中，我们在固定提交版本上确认了7个工具缺陷和1个评估器属性问题。在注入缺陷的实验中，检查器在25次触发中零误报，但仅标记了5个阴性对照中的2个，并且大多数被遗漏：在33个未被发现的记分缺陷中有29个存在覆盖该缺陷的契约条款，但没有任何探针能将其暴露出来。

    arXiv:2609.37315v1 Announce Type: cross  Abstract: Tool-using agents are entering settings where a wrong action carries real cost, and the benchmarks certifying them grade what each simulated tool call reports having done, assuming the tool did what its interface advertises. The audit taxonomies we survey publish no category for that assumption, and a defect beneath a score is present on every rerun. We treat a tool's advertised surfaces as an executable contract, check the implementation against it, and trace each score's provenance through the task files and evaluator code to the verdicts that derive from state a defective tool should have written. Across 34 audited mutating tools in four benchmarks we confirm seven tool defects and one evaluator property at pinned commits. On injected defects the checker raised no false positive in 25 flags, flagged 2 of 5 negative controls, and missed most: in 29 of 33 scored misses a clause covered the defect but no probe revealed it. The checker'
    
[^65]: SpecRead：衡量语言模型是否理解硬件规格的基准测试

    SpecRead: A Benchmark for Measuring Whether Language Models Understand Hardware Specifications

    [https://arxiv.org/abs/2609.33699](https://arxiv.org/abs/2609.33699)

    SpecRead是一个将硬件规格理解能力与代码生成能力分离的新基准测试，通过针对OpenTitan IP模块的四类题目（精确检索、跨章节推理、矛盾检测和规格-RTL一致性检查）来评估大语言模型对硬件规格的真实理解程度。

    

    现有针对大语言模型（LLM）在硬件设计领域的基准测试主要评估下游产物，例如生成的RTL、断言或测试台。当模型失败时，可能是它误读了规格说明，也可能是它理解了规格但未能写出代码。我们提出了SpecRead，这是一个将规格理解能力与生成能力分离的基准测试。SpecRead v2.2 包含针对10个开源OpenTitan IP模块的383道题目，分为四种类型：精确检索、跨章节推理、变异规格中的矛盾检测，以及规格-RTL一致性检查，另外还有41个干扰对照组和41个一致RTL对照组。第四类题目使用真实的RTL变异，只有当Icarus Verilog仿真显示出行为变化时才会保留。有规格与无规格的消融实验表明，这些题目需要依赖规格摘录而非仅靠训练记忆，但这并不能排除模型对未变异源文本的记忆可能带来的帮助。

    arXiv:2609.33699v2 Announce Type: replace  Abstract: Existing benchmarks for large language models (LLMs) in hardware design evaluate downstream artifacts such as generated RTL, assertions, or testbenches. When a model fails, it may have misread the specification or understood it and failed to write the code. We present SpecRead, a benchmark that isolates specification comprehension from generation ability. SpecRead v2.2 contains 383 questions over 10 open-source OpenTitan IP blocks in four types: exact retrieval, cross-section reasoning, contradiction detection in mutated specifications, and spec-RTL consistency checking, plus 41 distractor controls and 41 consistent-RTL controls. Type-4 items use real RTL mutations retained only when Icarus Verilog simulation shows a behavioral change. A with-spec vs. without-spec ablation suggests the questions require the excerpt rather than training recall alone, though it does not rule out memorization of the unmutated source text helping a model
    
[^66]: 通过智能体原生可复用工具原语实现LLM工具使用中的Harness工程

    Harness Engineering in LLM Tool Use via Agent-Native Reusable Tool Primitives

    [https://arxiv.org/abs/2609.01736](https://arxiv.org/abs/2609.01736)

    提出以自然语言取代API模式作为工具调用接口的“工具原语”设计，并构建包含25,519个函数的集中式仓库ToolFace供LLM在推理时动态检索工具，从而解决多步多轮推理脆弱及大规模工具目录下性能退化的问题。

    

    增强了外部工具的大型语言模型（LLM）在解决复杂现实任务方面已展现出卓越能力。然而，现有方法面临两个关键挑战：由工具输出类型和API模式不兼容导致的脆弱的多步与多轮推理，以及在大规模工具目录下的性能下降。为解决这些问题，我们提出了**工具原语**，这一设计以自然语言作为工具调用的接口，取代了僵化的基于API模式的调用方式，其中每个工具都被封装了一个LLM接口，在内部处理模式解析与执行，从而实现工具之间的自然通信，支持嵌套和多轮工具调用。基于工具原语，我们构建了**ToolFace**，一个包含25,519个函数的集中式仓库，LLM可以在推理时从中动态检索仅相关的工具，从而无需枚举原始API模式……（摘要原文在此处被截断）

    arXiv:2609.01736v1 Announce Type: cross  Abstract: Large language models (LLMs) augmented with external tools have demonstrated remarkable capability in solving complex real-world tasks. However, existing approaches suffer from two key challenges: brittle multi-step and multi-turn reasoning caused by incompatible tool output types and API schemas, and performance degradation under large tool catalogues. To address these, we introduce \textbf{Tool Primitives}, a design that replaces rigid API schema-based invocation with natural language as the interface for tool calling, where each tool is wrapped with an LLM interface that handles schema resolution and execution internally, enabling natural inter-tool communication for nested and multi-turn tool calling. Building on Tool Primitives, we host \textbf{ToolFace}, a centralized repository of 25,519 functions from which LLMs dynamically retrieve only the relevant tools at inference time, eliminating the need to enumerate raw API schemas in 
    
[^67]: DevicesWorld：在异构环境中对跨设备智能体进行基准测试

    DevicesWorld: Benchmarking Cross-Device Agents in Heterogeneous Environments

    [https://arxiv.org/abs/2607.13465](https://arxiv.org/abs/2607.13465)

    该论文提出了首个面向异构环境的大规模可执行跨设备协调基准DevicesWorld，涵盖移动、桌面和物联网环境中的5,894个任务，实验表明现有最佳智能体的任务成功率（40.00%）远低于人类水平（84.00%）。

    

    许多现实世界的任务需要多个独立设备之间的协调，但现有的设备控制基准主要关注单一的交互环境，用于评估此类跨设备协调的大规模可执行基准仍然稀缺。我们提出了DevicesWorld，一个面向异构环境中跨设备协调的大规模可执行基准，包含5,894个任务，涵盖移动设备、桌面设备和物联网环境，其中包括5,614个跨设备任务。DevicesWorld为跨设备交互和评估提供了统一的环境，使智能体能够在多个独立设备上执行任务并实现自动评估。我们在DevicesWorld-Lite上评估了13个智能体基线，其中表现最好的达到了40.00%的任务成功率，远低于84.00%的人类参考水平。为了进一步考察这些失败与单设备子任务执行能力之间的关系，我们选取了60个跨设备任务（原文在此处截断）。

    arXiv:2607.13465v2 Announce Type: replace-cross  Abstract: Many real-world tasks require coordination among multiple independent devices, but existing device-control benchmarks primarily focus on a single interactive environment. Large-scale executable benchmarks for evaluating such cross-device coordination remain scarce. We introduce DevicesWorld, a large-scale executable benchmark for cross-device coordination in heterogeneous environments, comprising 5,894 tasks across mobile, desktop, and IoT environments, including 5,614 cross-device tasks. DevicesWorld provides a unified environment for cross-device interaction and evaluation, enabling agents to execute tasks across multiple independent devices with automatic evaluation. We evaluate 13 agent baselines on DevicesWorld-Lite; the best achieves a Task Success Rate of 40.00%, well below the human reference of 84.00%. To further examine how these failures relate to single-device subtask execution capabilities, we select 60 cross-devic
    
[^68]: 在自主性掌控之前：机器人领域的软件测试

    Before Autonomy Takes Control: Software Testing in Robotics

    [https://arxiv.org/abs/2602.02293](https://arxiv.org/abs/2602.02293)

    该论文通过将286篇机器人测试论文映射到软件测试理论，揭示了系统级测试占主导地位而测试规划与需求可追溯性记录不足的问题，并提出了系统化报告机器人软件测试的模板。

    

    机器人系统是复杂且安全攸关的软件系统。它们需要经过彻底的测试，但这极具挑战性，因为软件需要与硬件交互、处理不确定性并自主行动。我们提出了一项映射研究，将286篇机器人测试论文与软件测试理论相关联，并通过一个贯穿全文的示例加以说明。研究表明，系统级测试在所综述的文献中占主导地位，而测试规划和需求可追溯性则记录不足。我们识别了研究空白，并提出了一个用于系统化报告机器人软件测试的模板。这些贡献旨在指导研究、帮助从业者构建测试流程，并为机器人测试工具的开发提供参考。

    arXiv:2602.02293v2 Announce Type: replace  Abstract: Robotic systems are complex and safety-critical software systems. They need to be tested thoroughly, which is challenging, since software needs to interact with hardware, handle uncertainty, and act autonomously. We present a mapping study relating 286 robotics testing papers to the software testing theory, illustrated through a running example. We show that system-level testing dominates the reviewed literature, while test planning and requirements traceability are poorly documented. We identify research gaps and propose a template for systematically reporting robotics software tests. Together, these contributions aim to guide research, help practitioners structure testing, and inform the development of robotics testing tools.
    

