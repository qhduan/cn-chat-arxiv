# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Beyond Stateless Composition: Disentangling Interface Compliance and Stateful Transfer in Cyclic Control Code Generation](https://arxiv.org/abs/2612.24976) | 该研究揭示了PLC代码生成基准测试中的两种测量错觉——僵化的入口符号匹配会掩盖本已完好的有状态逻辑，而后训练模型虽在无状态基元组合上大幅提升，却在有状态任务迁移上停滞不前。 |
| [^2] | [Some Rude Prompts Beat Polite Ones After Retries in Multilingual Code Generation and Repair](https://arxiv.org/abs/2612.24854) | 该研究在250个多语言代码生成与修复任务中发现，提示语气的影响因语言和模型而异：礼貌提示平均仅领先1.14个百分点，但粗鲁提示在部分组合中经多次重试后反而胜出，如印地语五组对比中的四组以及GLM-4.6以最粗鲁提示达到94.8%的通过率。 |
| [^3] | [FIWARE-Based Internet of Robotic Things (IoRT) Platform for Secure, Scalable, and Remote Clinical Monitoring of Neurodegenerative Patients](https://arxiv.org/abs/2612.24852) | 本文提出了一种基于FIWARE的机器人物联网平台，通过整合可穿戴传感器、远程呈现机器人、手势识别技术以及边缘计算与事件驱动通信，实现了对神经退行性疾病患者安全、可扩展且低延迟的实时远程临床监测。 |
| [^4] | [Lean Mean Tracing Machines: Continuous Validation of the Confidential Consortium Framework](https://arxiv.org/abs/2612.24719) | 本文提出将 Lean 形式化规约、AI 智能体构建的机器检验证明与轨迹验证相结合的“智能随性验证”方法，实现了对机密联盟框架（CCF）设计与实现正确性的持续验证，显著降低了形式化方法所需的时间与专业知识门槛。 |
| [^5] | [Reasoning Length, Calculation Errors and Condition Dilution on WindBench](https://arxiv.org/abs/2612.24519) | WindBench是首个针对风能多步数值计算的闭卷基准测试，包含1000个可独立验证的计算题，评估显示模型准确率随给定数值条件数量增加而普遍下降，揭示了LLM在长推理过程中的“条件稀释”现象。 |
| [^6] | [Less Is More: Modern General Agent Paradigm](https://arxiv.org/abs/2612.24511) | 本文认为现代通用智能体的可靠性源于更强的约束机制和更克制的设计而非更强的模型，并通过挖掘两个真实代码库的完整开发历史，提出将“最小智能体”定义为智能体循环加工具调用能力，其余运行时组件按必要性分层引入。 |
| [^7] | [Explicit Context-Driven Development: From Vibe Coding to Verifiable Workflows in AI-Augmented Software Engineering](https://arxiv.org/abs/2612.24509) | 本文提出显式上下文驱动开发（ECDD）方法，通过将提示和项目状态外化为版本控制文件，将非正式的“氛围编程”转变为可验证的五阶段工作流，从而减少上下文漂移并增强AI辅助软件工程的可审计性。 |
| [^8] | [Creators, Turtles and Puppeteers: Three Axes of Runtime Reflection for Simpler, Safer Computing](https://arxiv.org/abs/2612.24412) | 论文提出一种反射式架构，通过区分求值阶段、实现层与控制平面这三个反射轴，可自动为每个程序同时提供正交持久化、进程迁移、实时重优化、动态升级与细粒度能力安全等特性，从而显著简化软件开发。 |
| [^9] | [Object-Grounded Evidence Access for LLM-Based Microservice Diagnosis](https://arxiv.org/abs/2612.24256) | 通过让LLM诊断智能体跨遥测源追踪运行时对象（MModel），相比直接查询平均减少53.5%的工具调用和51.4%的token消耗，并能更快速、更准确地诊断微服务故障。 |
| [^10] | [From Open Source to Industry: An Experience Report on Actionability Prediction for Agentic Code Reviews](https://arxiv.org/abs/2612.24188) | 本研究通过分析开源项目与Atlassian内部共22,000条智能体代码评审意见，量化了开发者的意见采纳率（32.8%–52.2%），并证明基于微调模型的可操作性预测可构建质量门控，在保留95.2%有效意见的同时过滤22.3%的无效意见。 |
| [^11] | [Harness Matters: Code Execution versus Analytical Tools for Agentic Root Cause Analysis](https://arxiv.org/abs/2612.24182) | 该研究在三个微服务系统的47个故障注入案例上进行受控实验，比较了代码执行沙箱与分析工具等不同遥测访问模式对语言模型智能体根因分析效果的影响，证明智能体框架中模型与工具之间的分析工作划分至关重要。 |
| [^12] | [Consistency-Enabled Processes: Developing an Agile Process Kit based on a new Process Paradigm](https://arxiv.org/abs/2612.24171) | 该论文提出一种一致性使能的流程范式，将对一致性状态的持续管理作为流程驱动要素，并据此开发出一套面向信息物理系统跨学科开发的敏捷流程工具包。 |
| [^13] | [Collisions in Context: Detecting HashDoS Risks in C++ Software](https://arxiv.org/abs/2612.24145) | 本文提出HASHTRACE，一个通过源代码分析与针对性碰撞测试自动检测C++软件中HashDoS风险的工具，它不仅识别攻击者可控碰撞键的哈希表，还验证这些碰撞会造成显著性能下降。 |
| [^14] | [Beyond a Bill: Tracing, Mining and Assessing Packages in the Debian Ecosystem](https://arxiv.org/abs/2612.24057) | 该论文提出了一种面向Debian生态系统的SBOM分析工具，通过从打包仓库和项目仓库中挖掘维护与质量指标来丰富SBOM依赖图，从而为工业嵌入式系统的软件供应链提供更有效的主动质量保证和风险评估能力。 |
| [^15] | [FoamRSI: Dual-level Harness Evolution for Agentic CFD Simulation in OpenFOAM](https://arxiv.org/abs/2612.23954) | 该论文提出 FoamRSI，通过递归自我改进（RSI）在领域知识与软件知识两个层级上持续演化通用智能体脚手架框架，使其能够有效完成 OpenFOAM 中的 CFD 仿真任务。 |
| [^16] | [An Agent-Assisted Modular Linux Malware Detection Platform Using YARA, eBPF, and Host Telemetry](https://arxiv.org/abs/2612.23934) | 该论文提出了一种融合YARA签名匹配、eBPF运行时感知与主机遥测关联的代理辅助模块化Linux恶意软件检测平台，其组件可独立部署并优雅降级，在67个样本评估中实现了完整检测覆盖率与毫秒级低延迟。 |
| [^17] | [Optimization-Targeted Fuzzing of Closed-Source CUDA Compilers with Parameterized Templates](https://arxiv.org/abs/2612.23848) | 该论文提出了一个针对闭源CUDA编译器优化正确性的系统性测试框架，通过语义引导的二进制分析恢复优化条件，并自动构建参数化程序模板以触发深层优化中的错误。 |
| [^18] | [SWE-sweep-GUI: Long-Horizon GUI Software Testing for Coding Agents](https://arxiv.org/abs/2612.23840) | 该论文提出了 SWE-sweep-GUI 基准，在仅提供软件与用户手册、无源代码、限时 6 小时的条件下，利用 110 个真实 Linux 桌面应用和 2,312 个历史缺陷评估编程智能体的长时程自主软件测试能力，并发现即使最先进的系统也只能找到 13.06% 的参考缺陷。 |
| [^19] | [Decoupling the Unix Dynamic Linker from the C Library](https://arxiv.org/abs/2612.23815) | 本文通过定义一个小型公共接口将Unix动态链接器与C库解耦，在不改变glibc、musl和FreeBSD libc的ABI的前提下重组这些库，并从零实现了一个能与这三种C库协同工作的加载器，从而降低了开发者使用自定义加载器的负担并促进加载器领域的创新。 |
| [^20] | [Advise, Execute, Verify: Pairing Industrial Agents with Exact Solvers Under Drift](https://arxiv.org/abs/2612.23805) | 在记录漂移的工业环境中，让智能体仅向求解器“咨询”并无收益，而将控制权反转——由智能体陈述记录状态、把执行交给精确求解器——可将平均性能提升16分并使可靠性提高五倍。 |
| [^21] | [CRMVoiceBench: Evaluating Dynamic Voice Agents for Stateful CRM Workflows](https://arxiv.org/abs/2612.23753) | 该论文提出CRMVoiceBench，一个包含160个可执行场景的基准测试，用于评估语音智能体在跨通话、有状态的CRM工作流中的表现，并发现当前所有系统至少有四分之一的场景无法成功完成。 |
| [^22] | [CloudFS: An Agent-Native Interface for Cloud Infrastructure Management](https://arxiv.org/abs/2612.23711) | CloudFS 提出了一种智能体原生的云基础设施管理接口，将云资源呈现为统一的文件系统式层次视图，并把基础设施发现、状态维护和操作管理从智能体转移到接口本身，从而提升 AI 智能体管理云端基础设施的可靠性。 |
| [^23] | [SkillSkepticBench: Auditing Skill Applicability and Precondition Gating via Counterfactual Pairs](https://arxiv.org/abs/2612.23635) | 该论文提出SkillSkepticBench基准，利用字节级相同的反事实任务对审计AI智能体是盲目遵循技能指令还是真正验证其适用性，结果发现零泄漏探测并未显著优于执行脚手架，但DeepSeek的脚手架增益在重复实验中可复现。 |
| [^24] | [Studying and Benchmarking Automated Test Generation for SQL](https://arxiv.org/abs/2612.23632) | 本文对LLM驱动的SQL测试生成进行了实证研究与基准评估，发现基于智能体的方法在开源项目上可将测试生成成功率提升至71.9%，但在工业项目上的成功率仍显著偏低，表明真实工业场景的SQL测试生成仍面临巨大挑战。 |
| [^25] | [DocsQA: A Benchmark for Documentation Retrieval and Answer Coverage in Developer Support](https://arxiv.org/abs/2612.23599) | 论文提出DocsQA基准，将真实开发者问题与文档页面及答案要求相链接，用于评估开发者支持智能体的文档检索与答案覆盖度，发现索引搜索智能体比文件系统智能体节省约60%的运行时token，但各智能体间的答案覆盖率无显著差异。 |
| [^26] | [What Does a Passing Data-Quality Test Establish? A Critical Survey of Validation Oracles in Data Pipelines](https://arxiv.org/abs/2612.23535) | 本文通过250条文献记录的批判性综述与形式化命题指出，数据管道质量测试的“通过”结果并不能可靠地证明数据可用——检验无法区分产生相同观测值的数据集，且随机化验证器的检验功效受总变差距离的严格限制。 |
| [^27] | [LLM Tool Use over MCP: Tool-Level Experience and Cross-Server Interoperability in Engineering Design](https://arxiv.org/abs/2612.23474) | 该论文提出Pallas14环境，让大模型智能体通过MCP协议驱动五个工程设计软件，证明工具级经验的积累与复用可将未见过的电路板设计任务的通过率从8/30提升至16/30，并实现了设计文件在不同软件间的直接跨服务器传递。 |
| [^28] | [An Empirical Study of Optimization-Type-Aware Test Generation for Compiler Fault Localization](https://arxiv.org/abs/2612.23462) | OptWit利用大语言模型，仅基于可疑优化遍等有限的错误信息，生成并验证有效的测试程序，从而在59个真实LLVM错误上实现了高效的编译器故障定位。 |
| [^29] | [Same Issues, Different Fixes: Code Quality in LLM-Generated and Human-Written Patches](https://arxiv.org/abs/2612.23351) | 该研究对704对补丁进行配对实证比较，发现LLM生成的补丁虽然能解决与人工修复相同的真实GitHub问题，但两者在可维护性、复杂度、模块化和编码规范符合度等代码质量维度上存在差异。 |
| [^30] | [Scalable Runtime Safety Enforcement for Tool-Using LLM Agents via Learned Safety Games](https://arxiv.org/abs/2612.23339) | 该论文提出将工具调用安全执行形式化为双人安全博弈，通过自我博弈与蒙特卡洛树搜索学习可扩展的运行时屏蔽策略，在AgentDojo上把提示注入攻击成功率从24.2%降至0.0%，同时避免了精确模型检测的状态空间爆炸问题。 |
| [^31] | [Few-Shot Design Matters: Understanding the Impact on LLM Performance and Cost - A Case Study on GitHub Issue Classification](https://arxiv.org/abs/2612.23213) | 本文通过实证研究系统分析了少样本提示中示例的数量、选择与排序三个设计维度，揭示了这些设计决策对GitHub问题分类任务中LLM预测性能和推理成本的重大影响。 |
| [^32] | [Aligning Theory and Practice in Undergraduate Secure Software Development Education: A Constructive Alignment Approach](https://arxiv.org/abs/2612.23111) | 本文提出以建构性对齐作为诊断性框架，指导本科安全软件开发课程中四类体验式学习活动的迭代设计与改进，有效弥合了理论教学与实践应用之间的差距并提升了学习成果。 |
| [^33] | [VulRef: Historical Fixes as References Help LLMs Tell Vulnerable Code from Its Patch](https://arxiv.org/abs/2612.23103) | VulRef通过代码属性图检索历史修复作为参考并分两阶段审计，使大语言模型区分漏洞代码与其补丁的正确率从思维链提示的12.6%提升至22.1%。 |
| [^34] | [VulDelta: Difference-Centric Pairwise Vulnerability Detection via Joint Role Attribution](https://arxiv.org/abs/2612.23102) | VulDelta提出了一种以差异为中心的成对漏洞检测框架，通过对称四向联合角色归因、差异画像和两层知识图谱，在PrimeVul基准上将成对准确率提升至84.60%，显著超越现有方法。 |
| [^35] | [Bridging the Visual-to-Code Gap in Android Fault Localization via Polyglot Code Graphs](https://arxiv.org/abs/2612.23051) | 提出Raven框架，利用视觉-语言模型重建并重放UI交互序列，构建执行引导的多语言异构依赖图，通过迭代图引导分析实现Android功能性UI缺陷的根因定位。 |
| [^36] | [AME and PETRA: A Method for Federated Engineering Data Orchestration and Drawing-Based Parameter Extraction](https://arxiv.org/abs/2612.23045) | 本文提出了 AME 和 PETRA 两种方法：AME 将平台模块封装为模型上下文协议工具并借助命名空间与语义检索实现联邦工程数据的编排遍历，PETRA 则结合检测器提示与视觉-语言推理从工程图纸中提取参数，从而打通查询、缺口报告与文档任务之间的连接。 |
| [^37] | [Beyond Coding Agents: Deploying LLM Agents for Production Operations at WhatsApp](https://arxiv.org/abs/2612.21445) | WhatsApp部署了名为WaOps的LLM运维智能体系统，可自动调查每月数千个基础设施告警并协助工程师完成日常运维任务，解决了运维智能体直接作用于真实生产系统且缺乏真值参照、因而比编码智能体更难部署的挑战。 |
| [^38] | [Is the Source Code There, and Does It Run? Availability and Reproducibility in Robotics](https://arxiv.org/abs/2612.13548) | 该研究首次在全领域尺度上量化了机器人学的代码可用性问题，筛查了2015-2026年ICRA、IROS两大会议及三本IEEE期刊共44,478篇论文，发现仅7.8%的论文声明代码可用（会议比例从约1%升至约20%，期刊明显滞后），并为其中92%的论文成功定位了代码仓库链接。 |
| [^39] | [KernelArmor: End-to-End Agentic System for Establishing Memory and Thread Safety for CUDA](https://arxiv.org/abs/2611.18754) | KernelArmor是一个将LLM生成注释与扩展SMT验证器相结合的智能体框架，能够在显式契约下为使用张量核心等高级特性的CUDA内核建立内存与线程安全保证，并在智能体优化循环中生成经验证的内核。 |
| [^40] | [When Evaluators of AI Agents Disagree: An Empirical Study of Native Scoring, LLM Judges, and Commit-Boundary Checks on tau2-bench](https://arxiv.org/abs/2611.14581) | 该论文通过在tau2-bench上进行2,160个回合的实证研究发现，LLM裁判与原生评分的判定一致率仅56.2%，且无法可靠识别智能体的违规写入，证明基准评分与LLM裁判评估在实践中不可互换。 |
| [^41] | [PegasusAI Studio: Legible Cyberinfrastructure and Accountable AI Agents for Scientific Workflows](https://arxiv.org/abs/2611.13309) | PegasusAI Studio通过设施知识库投射、工作流接口内省和遥测数据诊断，使AI编程智能体能够“读懂”共享网络基础设施，并在结合联邦认证与按用户权限的信任包络内安全地构建和运行科学工作流。 |
| [^42] | [Path2Spec: Path-Aware Specification Generation via Large Language Models](https://arxiv.org/abs/2609.33438) | 针对现有基于大语言模型的规约生成方法因将程序视为整体而导致规约逻辑不完整的问题，Path2Spec提出分治框架，通过识别执行路径、生成路径级规约并合并为整体规约，显著提升形式化规约的完整性与质量。 |
| [^43] | [Building a research-software catalog with a coding agent: from hackathon prototype to public deployment](https://arxiv.org/abs/2609.04711) | 本研究用编码代理在三天黑客马拉松中快速构建了研究软件目录，并揭示从原型到可靠公开部署需要大量额外工程以防范静默失败，同时将经验迁移到 MateriApps 检索代理的开发中。 |
| [^44] | [How Powerful are LLMs in Generating Formal Program Specifications?](https://arxiv.org/abs/2608.13077) | 本文提出了Coins框架，通过实例化规范并生成具体证明义务来评估LLM生成形式化程序规范的质量，避免了传统方法中证明难度与规范质量混淆的问题。 |
| [^45] | [To Add Is Machine, To Delete Is Human: Measuring and Mitigating Deletion Avoidance in LLM Code Editing](https://arxiv.org/abs/2607.28887) | 该论文揭示了大语言模型在代码编辑中普遍存在“删除回避”现象——即使能定位到应删除的代码，模型也常以守卫或回退等“Guard-and-Go”方式保留本应删除的代码，使补丁虽能通过测试却损害代码可维护性，并提出了相应的测量与缓解方法。 |
| [^46] | [From Flat Logs to Causal Graphs: Hierarchical Failure Attribution for LLM-based Multi-Agent Systems](https://arxiv.org/abs/2602.23701) | 提出CHIEF框架，将多智能体系统混乱的执行轨迹转化为结构化分层因果图，并结合oracle引导回溯与渐进式反事实筛选策略，精准区分故障的根本原因与传播症状。 |
| [^47] | [CovAgent: Overcoming the 30% Curse of Mobile Application Coverage with Agentic AI and Dynamic Instrumentation](https://arxiv.org/abs/2601.21253) | CovAgent通过智能体AI分析应用反编译的Smali代码和组件转换图，推理未满足的激活条件并借助动态插桩，突破了现有Android GUI测试工具难以超过30%的Activity覆盖率瓶颈。 |
| [^48] | [PACE: Prompting and Augmentation for Calibrated Confidence Estimation with GPT-4 in Cloud Incident Root Cause Analysis.](http://arxiv.org/abs/2309.05833) | 本文提出了一种通过提示检索增强的大语言模型（LLM）来增强云事件根本原因分析工具中置信度估计的方法。 |

# 详细

[^1]: 超越无状态组合：解耦循环控制代码生成中的接口合规性与有状态迁移

    Beyond Stateless Composition: Disentangling Interface Compliance and Stateful Transfer in Cyclic Control Code Generation

    [https://arxiv.org/abs/2612.24976](https://arxiv.org/abs/2612.24976)

    该研究揭示了PLC代码生成基准测试中的两种测量错觉——僵化的入口符号匹配会掩盖本已完好的有状态逻辑，而后训练模型虽在无状态基元组合上大幅提升，却在有状态任务迁移上停滞不前。

    

    可编程逻辑控制器执行确定性的10毫秒扫描循环，其中持久状态锁存器在循环之间承载物理联锁、重试计数器和安全锁定。通过在1,150个结构化文本任务和743,687个原生扫描周期上评估29种模型、后训练和服务配置，本研究揭示了可执行代码基准测试中的两种测量错觉。第一，僵化的入口符号匹配会将完好的有状态逻辑隐藏在零分编译失败的背后：仅将测试框架调用器绑定到声明的块符号上，在零代码修改的情况下，GLM-5.3-FP8在有状态故障恢复任务上的得分从47.3%提升至97.3%，Kimi-K2.7-Code从0.7%提升至74.0%。第二，通过执行奖励策略优化和特权参考自蒸馏进行的匹配全参数7B后训练暴露出一种鲜明的组合幻象：PLC-RL在1,000个组合55个未见过的基元对的任务上从66.8%飙升至91.0%，但在150个有状态恢复任务上却停滞在2.8%。

    arXiv:2612.24976v1 Announce Type: new  Abstract: Programmable logic controllers execute deterministic 10 ms scan loops in which persistent state latches carry physical interlocks, retry counters, and safety lockouts across cycles. Evaluating 29 model, post-training, and serving configurations over 1,150 Structured Text tasks and 743,687 native scan cycles uncovers two measurement illusions in executable code benchmarks. First, rigid entry-symbol matching masks intact stateful logic behind zero-score compile failures: binding the harness caller to the declared block symbol lifts GLM-5.3-FP8 from 47.3% to 97.3% and Kimi-K2.7-Code from 0.7% to 74.0% on stateful fault recovery at zero code edits. Second, matched full-parameter 7B post-training via execution-reward policy optimization and privileged-reference self-distillation exposes a stark compositional mirage: PLC-RL surges from 66.8% to 91.0% across 1,000 tasks composing 55 unseen primitive pairs, yet stalls at 2.8% on 150 stateful rec
    
[^2]: 在多语言代码生成与修复中，部分粗鲁提示词经多次重试后胜过礼貌提示词

    Some Rude Prompts Beat Polite Ones After Retries in Multilingual Code Generation and Repair

    [https://arxiv.org/abs/2612.24854](https://arxiv.org/abs/2612.24854)

    该研究在250个多语言代码生成与修复任务中发现，提示语气的影响因语言和模型而异：礼貌提示平均仅领先1.14个百分点，但粗鲁提示在部分组合中经多次重试后反而胜出，如印地语五组对比中的四组以及GLM-4.6以最粗鲁提示达到94.8%的通过率。

    

    我们在250个基础Python问题（MBPP）上测试了提示语气如何影响代码生成与修复。MBPP-SA-Tone为每个任务提供孟加拉语、印地语、尼泊尔语和乌尔都语各八种表述。五个模型在看到单个示例后，最多有十次尝试机会以通过完整测试套件。到第十次尝试时，礼貌请求平均领先直白或敌意请求1.14个百分点。对于Qwen3在乌尔都语任务中，最礼貌的请求领先最粗鲁的请求5.8分。而在五组印地语对比中，最粗鲁的请求在四组中最终领先。印地语任务中的GLM-4.6在首次尝试时表现持平，最终使用最粗鲁请求达到94.8%，而使用最礼貌请求仅达到90.4%。重试也缩小了某些差距。Mistral Nemotron在尼泊尔语中最礼貌请求的6.4分首次尝试优势最终降至4.0分。

    arXiv:2612.24854v1 Announce Type: cross  Abstract: We test how prompt tone affects code generation and repair on 250 Mostly Basic Python Problems (MBPP). MBPP-SA-Tone gives each task eight phrasings in Bengali, Hindi, Nepali and Urdu. Five models see one example and have up to ten attempts to pass the full test suite. By attempt ten, polite requests led blunt or hostile requests by 1.14 percentage points on average. The politest request led the rudest by 5.8 points for Qwen3 in Urdu. The rudest finished ahead in four of five Hindi comparisons. Hindi GLM-4.6 tied on the first attempt and finished at 94.8% with the rudest request and 90.4% with the politest. Retries also narrowed some gaps. Mistral Nemotron's 6.4-point first-attempt advantage for the politest request in Nepali fell to 4.0 points.
    
[^3]: 基于FIWARE的机器人物联网平台：面向神经退行性疾病患者的安全、可扩展远程临床监测

    FIWARE-Based Internet of Robotic Things (IoRT) Platform for Secure, Scalable, and Remote Clinical Monitoring of Neurodegenerative Patients

    [https://arxiv.org/abs/2612.24852](https://arxiv.org/abs/2612.24852)

    本文提出了一种基于FIWARE的机器人物联网平台，通过整合可穿戴传感器、远程呈现机器人、手势识别技术以及边缘计算与事件驱动通信，实现了对神经退行性疾病患者安全、可扩展且低延迟的实时远程临床监测。

    

    神经退行性疾病患病率的不断上升和人口老龄化的加剧，迫切需要创新的持续患者监测和远程医疗解决方案。本文提出了一个基于FIWARE的机器人物联网平台，旨在增强实时患者监测、系统互操作性和数据安全性。所提出的架构将可穿戴传感器、远程呈现机器人和手势识别技术集成在一个模块化、可扩展且保护隐私的框架之中。该系统利用边缘计算和事件驱动通信来最小化延迟、优化带宽使用，并确保异构医疗设备之间的高效数据交换。研究通过一系列模拟真实医疗场景的虚拟仿真来评估系统性能，测量了延迟、数据检索效率以及压力条件下的可扩展性等关键指标。

    arXiv:2612.24852v1 Announce Type: cross  Abstract: The increasing prevalence of neurodegenerative diseases and the aging population demand innovative solutions for continuous patient monitoring and remote healthcare. This paper presents a FIWARE-based Internet of Robotic Things (IoRT) platform designed to enhance real-time patient monitoring, system interoperability, and data security. The proposed architecture integrates wearable sensors, telepresence robotics, and gesture recognition technologies within a modular, scalable, and privacy-preserving framework. The system leverages edge computing and event-driven communication to minimize latency, optimize bandwidth usage, and ensure efficient data exchange across heterogeneous medical devices. A series of virtual simulations replicating real-world healthcare scenarios were conducted to evaluate system performance, measuring key indicators such as latency, data retrieval efficiency, and scalability under stress conditions. Results demons
    
[^4]: 精悍的 Lean 追踪机器：机密联盟框架的持续验证

    Lean Mean Tracing Machines: Continuous Validation of the Confidential Consortium Framework

    [https://arxiv.org/abs/2612.24719](https://arxiv.org/abs/2612.24719)

    本文提出将 Lean 形式化规约、AI 智能体构建的机器检验证明与轨迹验证相结合的“智能随性验证”方法，实现了对机密联盟框架（CCF）设计与实现正确性的持续验证，显著降低了形式化方法所需的时间与专业知识门槛。

    

    分布式系统向来难以正确地设计与实现，因为它们需要对并发、部分故障和异步通信进行细致的推理。机密联盟框架作为一个用于开发可信、可靠云应用的开源平台，同样面临这些挑战。本文报告了我们应用“智能随性验证”的经验，该方法将形式化规约与机械化证明同自动化测试相结合，以增强对 CCF 设计与实现正确性的信心。我们的方法使用 Lean 语言编写的规约，借助 AI 智能体构建协议属性的机器检验证明，并通过轨迹验证将规约与生产代码关联起来。传统上，形式化方法需要大量的时间和领域专业知识，这使得它们对许多现有的生产分布式系统而言并不可行。相比之下，我们……

    arXiv:2612.24719v1 Announce Type: cross  Abstract: Distributed systems are notoriously difficult to design and implement correctly because they require careful reasoning about concurrency, partial failures, and asynchronous communication. The Confidential Consortium Framework (CCF), an open-source platform for developing trustworthy and reliable cloud applications, is no exception to these challenges.   This paper reports our experience applying smart casual verification, which combines formal specification and mechanized proofs with automated testing, to build confidence in the correctness of CCF's design and implementation. Our approach uses specifications in Lean, AI agents to construct machine-checked proofs of protocol properties, and trace validation connecting the specifications to the production code. Traditionally, formal methods have required substantial time and domain expertise, rendering them infeasible for many existing production distributed systems. In contrast, we have
    
[^5]: WindBench上的推理长度、计算误差与条件稀释

    Reasoning Length, Calculation Errors and Condition Dilution on WindBench

    [https://arxiv.org/abs/2612.24519](https://arxiv.org/abs/2612.24519)

    WindBench是首个针对风能多步数值计算的闭卷基准测试，包含1000个可独立验证的计算题，评估显示模型准确率随给定数值条件数量增加而普遍下降，揭示了LLM在长推理过程中的“条件稀释”现象。

    

    大语言模型（LLM）在风能领域的评估此前主要集中于领域知识和文档检索，缺乏一个统一的闭卷基准来评估多步数值计算并具有可独立验证的结果。同时，在长推理过程中，模型对工程问题中给定数值条件的注意力分配如何演变也尚不清楚。本研究开发了WindBench，用于评估LLM能否在多步风能计算中正确应用多个给定参数。该基准包含1000个题目，涵盖10个风能子领域，其中875个多步计算题目附有规定的运行参数和独立重新计算的参考值。回答须采用指定单位，并依据预先设定的相对容差进行评分。在7个前沿模型和3个小型开源模型的评估中，随着给定数值条件数量的增加，模型准确率普遍下降（摘要至此截断）。

    arXiv:2612.24519v1 Announce Type: new  Abstract: Evaluations of large language models (LLMs) in wind energy have focused primarily on domain knowledge and document retrieval, leaving multistep numerical calculation without a unified closed-book benchmark with independently verifiable results. How attention allocated to numerical conditions specified in an engineering problem evolves over a long reasoning trace also remains unclear. Here, WindBench was developed to assess whether LLMs can apply multiple given parameters across multistep wind energy calculations. The benchmark comprises 1,000 items spanning 10 wind energy subdomains, including 875 multistep calculation items supplied with prescribed operating parameters and independently recomputed reference values. Responses are required in specified units and graded against prespecified relative tolerances. Across 7 frontier models and 3 small open-source models, accuracy generally decreased as the number of given numerical conditions 
    
[^6]: 少即是多：现代通用智能体范式

    Less Is More: Modern General Agent Paradigm

    [https://arxiv.org/abs/2612.24511](https://arxiv.org/abs/2612.24511)

    本文认为现代通用智能体的可靠性源于更强的约束机制和更克制的设计而非更强的模型，并通过挖掘两个真实代码库的完整开发历史，提出将“最小智能体”定义为智能体循环加工具调用能力，其余运行时组件按必要性分层引入。

    

    少即是多。我们认为，现代通用智能体的可靠性并非来自更强的模型，而是来自更强的约束机制和更克制的设计：单一模型循环、单一工具分发路径、默认拒绝的权限、显式预算、持久化状态，以及推迟——或删除——一切尚无法保证正确性的内容的纪律。我们通过对两个真实代码库完整开发历史的回顾来支撑这一论点：一个多用户智能体运行时（3,242次提交、386个拉取请求、约17.4万行Python代码）及其所依赖的模型网关（187次提交、45个拉取请求、约4.8万行Go代码），拉取请求活动时间为2026年10月15日至2026年12月15日。通过挖掘提交记录、拉取请求动机、规格说明文档和工程需求台账，我们（i）将最小智能体定义为智能体循环加上工具调用能力，并根据其余运行时组件必须到位的时间对其进行分层……

    arXiv:2612.24511v1 Announce Type: new  Abstract: Less is more. A modern general agent, we argue, owes its reliability not to a stronger model but to \emph{stronger constraint mechanisms and more restrained design}: one model loop, one tool-dispatch path, default-deny permissions, explicit budgets, durable state, and the discipline to defer---or delete---everything that cannot yet be kept correct. We ground that thesis in a retrospective over the full development history of two real repositories: a multi-user agent runtime (3{,}242 commits, 386 pull requests, $\approx$174k lines of Python) and a model gateway it depends on (187 commits, 45 pull requests, $\approx$48k lines of Go), with pull-request activity from 2026-10-15 to 2026-12-15. Mining commits, pull-request motivations, specification documents, and an engineering-requirements ledger, we (i)~define the \emph{minimal agent} as an agent loop plus tool-calling capability, layering the rest of the runtime by when it must arrive (bef
    
[^7]: 显式上下文驱动开发：在AI增强软件工程中从氛围编程到可验证工作流

    Explicit Context-Driven Development: From Vibe Coding to Verifiable Workflows in AI-Augmented Software Engineering

    [https://arxiv.org/abs/2612.24509](https://arxiv.org/abs/2612.24509)

    本文提出显式上下文驱动开发（ECDD）方法，通过将提示和项目状态外化为版本控制文件，将非正式的“氛围编程”转变为可验证的五阶段工作流，从而减少上下文漂移并增强AI辅助软件工程的可审计性。

    

    AI辅助编程可以加速交付，但使用大型语言模型（LLM）进行非正式的“氛围编程”往往导致上下文丢失、架构漂移和可追溯性弱。我们提出了显式上下文驱动开发（ECDD），这是一种可复用的、以工件为中心的方法论，将提示和项目状态外化为版本控制的文件。ECDD结合了（i）提示驱动的AI治理、（ii）可审计的任务与状态管理，以及（iii）一个五阶段工作流（定义、规划、细化、范围界定、实现），该工作流产生可审查的工件（如 project_definition.md、工作包和仅追加日志）和工具范围的指令（如 copilot-instructions.md）。通过使中间决策显式化、可对比化和可复用，ECDD旨在减少上下文漂移，并加强规划、规范制定和实现阶段的可审计性。

    arXiv:2612.24509v1 Announce Type: cross  Abstract: AI-assisted programming can accelerate delivery, but informal "vibe coding" with large language models (LLMs) often leads to context loss, architectural drift, and weak traceability. We propose Explicit Context-Driven Development (ECDD), a reusable, artifact-centric methodology that externalizes prompts and project state into version-controlled files. ECDD combines (i) Prompt-Driven AI Governance, (ii) Auditable Task \& State Management, and (iii) a five-phase workflow (Define, Plan, Elaborate, Scope, Implement) that produces reviewable artifacts (e.g., \texttt{project\_definition.md}, work packages, and append-only logs) and tool-scoped instructions (e.g., \texttt{copilot-instructions.md}). By making intermediate decisions explicit, diffable, and reusable, ECDD aims to reduce context drift and strengthen auditability across planning, specification, and implementation.
    
[^8]: 创造者、乌龟与提线师：实现更简单、更安全计算的运行时反射三轴

    Creators, Turtles and Puppeteers: Three Axes of Runtime Reflection for Simpler, Safer Computing

    [https://arxiv.org/abs/2612.24412](https://arxiv.org/abs/2612.24412)

    论文提出一种反射式架构，通过区分求值阶段、实现层与控制平面这三个反射轴，可自动为每个程序同时提供正交持久化、进程迁移、实时重优化、动态升级与细粒度能力安全等特性，从而显著简化软件开发。

    

    正交持久化、运行中进程跨机器与处理器架构的迁移、实时重优化、动态软件升级以及基于细粒度能力的安全机制——这些特性此前都曾各自通过艰苦卓绝的工程努力分别实现。我认为，一种反射式架构能够自动地为每个程序同时提供所有这些特性，从而显著简化软件开发。为了描述这一架构，我区分了三个通常在“元”前缀下被混为一谈的、定义明确的反射轴：求值阶段（ante/post：负责准备计算的部分）、实现层（hypo/hyper：负责实现计算的部分），以及控制平面（back/front：负责控制计算的主体）。我引入了一个通用的迁移概念：一个后方计算在不改变其前方计算可观察行为的前提下，改变前方计算的下层计算。后方计算与迁移不仅能够提供……

    arXiv:2612.24412v1 Announce Type: cross  Abstract: Orthogonal persistence, migration of running processes across machines and processor architectures, live reoptimization, dynamic software upgrades and security based on fine-grained capabilities---these features have each been separately achieved before through heroic engineering. I argue that a reflective architecture can automatically provide all these features together to every program, thereby significantly simplifying software development. To describe this architecture, I distinguish three well-defined axes of reflection often conflated under the prefix "meta": evaluation stages (ante/post: what prepares a computation), implementation layers (hypo/hyper: what implements it), and control planes (back/front: who controls it). I introduce a general concept of migration, wherein a back-computation changes its front-computation's hypo-computation while preserving observable behavior. Not only can back-computations and migration provide
    
[^9]: 面向基于LLM的微服务诊断的对象锚定证据访问

    Object-Grounded Evidence Access for LLM-Based Microservice Diagnosis

    [https://arxiv.org/abs/2612.24256](https://arxiv.org/abs/2612.24256)

    通过让LLM诊断智能体跨遥测源追踪运行时对象（MModel），相比直接查询平均减少53.5%的工具调用和51.4%的token消耗，并能更快速、更准确地诊断微服务故障。

    

    两个诊断智能体在识别同一个微服务故障时，所需的调查工作量可能相差悬殊。我们研究了当智能体能够跨遥测数据源追踪运行时对象时，其更早得出正确诊断的频率。我们使用MModel，这是一个受UModel以对象为中心的可观测性方法启发的实现。我们在91个注入的故障事件（其中27个包含并发故障）上，比较了直接源查询、对象范围读取以及带显式拓扑导航的对象范围读取三种方式。完整的MModel条件结合了两个软件版本的运行结果。相对于直接查询，完整MModel平均减少了53.5%的工具调用次数和51.4%的输入token数量，中位耗时从155.4秒降至112.9秒。我们使用配对结果计数来界定两种接口最终都成功但只有一种在回顾性阈值内完成的频率。在两者均解决的75个事件中，至少有66个事件在使用M……（摘要在此处截断）

    arXiv:2612.24256v1 Announce Type: new  Abstract: Two diagnostic agents can identify the same microservice failure after very different amounts of investigation. We study how often an agent reaches a correct diagnosis earlier when it can follow runtime objects across telemetry sources. We use MModel, an implementation informed by UModel's object-centric approach to observability. We compare direct source queries, object-scoped reads, and object-scoped reads with explicit topology navigation on 91 injected incidents, including 27 with concurrent faults. The full MModel condition combines runs from two software revisions. Relative to direct queries, full MModel used 53.5% fewer tool calls and 51.4% fewer input tokens on average. Median elapsed time fell from 155.4 to 112.9 seconds. We use paired outcome counts to bound how often both interfaces ultimately succeeded but only one finished within a retrospective threshold. Of 75 incidents both solved, at least 66 took at most 35 calls with M
    
[^10]: 从开源到工业界：关于智能体代码评审可操作性预测的经验报告

    From Open Source to Industry: An Experience Report on Actionability Prediction for Agentic Code Reviews

    [https://arxiv.org/abs/2612.24188](https://arxiv.org/abs/2612.24188)

    本研究通过分析开源项目与Atlassian内部共22,000条智能体代码评审意见，量化了开发者的意见采纳率（32.8%–52.2%），并证明基于微调模型的可操作性预测可构建质量门控，在保留95.2%有效意见的同时过滤22.3%的无效意见。

    

    智能体代码评审工具能够大规模生成评审意见，但开发者在多大程度上会实际采纳这些意见，以及这种回应能否在评审时被预测，目前仍不清楚。我们采用基于大语言模型（LLM）的语义关联方法，分析了来自开源软件（OSS）项目的10,000条评审意见以及Atlassian内部代码库的12,000条评审意见。我们发现，在具有明确标签的评审意见中，有32.8%至52.2%被开发者实际采纳处理，且观察到的响应往往超出被评审代码的位置范围。随后，我们评估了可操作性预测模型，发现经过微调的模型性能与强大的零样本LLM相当，同时通常产生更少的误报。最后，我们证明了基于预测的质量门控机制能够在保留大多数被采纳意见的同时，过滤掉一部分未被采纳的意见。在随机的OSS测试集划分上，最佳门控平均可实现95.2%的被采纳意见保留率和22.3%的未采纳意见过滤率。

    arXiv:2612.24188v1 Announce Type: new  Abstract: Agentic code review tools can generate review comments at scale, but it remains unclear how often developers act on these comments and whether such responses can be predicted at review time. Using an LLM-based semantic linkage method, we analyze 10,000 review comments from open-source software (OSS) projects and 12,000 comments from Atlassian internal repositories. We find that 32.8%--52.2% of comments with definitive labels are actioned, with observed responses often extending beyond the reviewed code location. We then evaluate actionability prediction models and find that fine-tuned models achieve performance comparable to strong zero-shot LLMs while generally producing fewer false alarms. Finally, we show that prediction-based quality gateways can retain most actioned comments while filtering a portion of non-actioned comments. On random OSS test splits, the best gateway averages 95.2% actioned retention and 22.3% non-actioned filteri
    
[^11]: 框架至关重要：面向智能体根因分析的代码执行与分析工具对比

    Harness Matters: Code Execution versus Analytical Tools for Agentic Root Cause Analysis

    [https://arxiv.org/abs/2612.24182](https://arxiv.org/abs/2612.24182)

    该研究在三个微服务系统的47个故障注入案例上进行受控实验，比较了代码执行沙箱与分析工具等不同遥测访问模式对语言模型智能体根因分析效果的影响，证明智能体框架中模型与工具之间的分析工作划分至关重要。

    

    语言模型智能体正日益被用于需要与外部数据和工具交互的软件工程任务。它们的有效性不仅取决于底层模型，还取决于智能体框架，即决定如何访问数据、如何执行分析以及如何执行操作的框架。在微服务故障的根因分析（RCA）中，这引出了一个关键的设计问题：是应该让模型通过代码执行自行分析原始遥测数据，还是应该由框架执行部分分析并为模型提供结构化证据以供其审计？这种分析工作的划分方式在跨多种模型的受控实证研究中尚未得到充分考察。我们在来自三个 RCAEval 微服务系统的 47 个故障注入案例上研究了这一问题，比较了三种遥测数据访问模式：不提供遥测数据、在原始数据上运行的持久化 Python 沙箱，以及暴露 BAR 指标排名的只读分析工具。

    arXiv:2612.24182v1 Announce Type: cross  Abstract: Language-model agents are increasingly used for software-engineering tasks that require interacting with external data and tools. Their effectiveness depends not only on the underlying model but also on the agent harness that determines how data are accessed, analyses are performed, and actions are executed. In root cause analysis (RCA) of microservice failures, this raises a key design question: should the model analyse raw telemetry itself through code execution, or should the harness perform part of the analysis and expose structured evidence for the model to audit? This division of analytical work has received limited controlled empirical study across diverse models.   We investigate this question on 47 fault-injection cases from three RCAEval microservice systems. We compare three telemetry-access modes: no telemetry, a persistent Python sandbox over the raw data, and read-only analysis tools exposing the metric ranking of the BAR
    
[^12]: 一致性使能流程：基于新流程范式开发敏捷流程工具包

    Consistency-Enabled Processes: Developing an Agile Process Kit based on a new Process Paradigm

    [https://arxiv.org/abs/2612.24171](https://arxiv.org/abs/2612.24171)

    该论文提出一种一致性使能的流程范式，将对一致性状态的持续管理作为流程驱动要素，并据此开发出一套面向信息物理系统跨学科开发的敏捷流程工具包。

    

    在信息物理系统（CPS）的跨学科开发中，不一致性问题经常在各工程领域之间出现，且往往只有在评审阶段才被发现，这导致成本不断上升并降低了组织的敏捷性。现有的开发流程主要关注活动和里程碑，而一致性被视为验证的结果，而非驱动流程的要素。本文提出了一种一致性使能的流程范式，将流程设计从以阶段为中心的规划转向对一致性状态的持续管理。基于对一致性管理研究、成熟的工程流程模型以及高度迭代开发环境观察结果的综合分析，本文识别出与一致性保持相关的关键流程要素，并将其转化为一个敏捷流程工具包。所提出的方法围绕一致性状态增量、跨领域协调（原文此处被截断）等要素来组织开发过程。

    arXiv:2612.24171v1 Announce Type: new  Abstract: In interdisciplinary development of cyber-physical systems (CPS), inconsistencies frequently emerge between engineering domains and are often detected only during reviews, causing rising costs and reducing organizational agility. Existing development processes primarily focus on activities and milestones, while consistency is treated as a verification outcome rather than a process-driving element. This paper introduces a consistency-enabled process paradigm that shifts process design from phase-centric planning towards the continuous management of consistency states. Based on a synthesis of consistency management research, established engineering process models, and observations from a highly iterative development environment, key process elements relevant to consistency preservation are identified and transformed into an agile process kit. The proposed approach structures development around consistency state increments, cross-domain con
    
[^13]: 情境中的碰撞：检测C++软件中的HashDoS风险

    Collisions in Context: Detecting HashDoS Risks in C++ Software

    [https://arxiv.org/abs/2612.24145](https://arxiv.org/abs/2612.24145)

    本文提出HASHTRACE，一个通过源代码分析与针对性碰撞测试自动检测C++软件中HashDoS风险的工具，它不仅识别攻击者可控碰撞键的哈希表，还验证这些碰撞会造成显著性能下降。

    

    哈希碰撞拒绝服务（HashDoS）攻击利用哈希表的最坏情况行为，通过使用相互碰撞的键来增加计算成本并降低服务可用性。现有方法要么识别弱哈希算法，要么搜索能够增加执行成本的输入。然而，弱哈希并不能证明攻击者能够控制哈希表的键，而执行成本高也不能证明性能下降是由哈希碰撞导致的。检测这一风险需要同时做到：识别能够积累攻击者可控碰撞键的哈希表，并验证这些碰撞确实会造成显著的性能下降。我们提出了HASHTRACE，一个通过源代码分析和针对性碰撞测试来解决C++软件中上述挑战的自动化工具。为了识别暴露的哈希表，HASHTRACE将攻击者对键的控制与哈希行为以及约束键积累的应用程序逻辑相关联。为了验证碰撞（原文摘要在此处截断）

    arXiv:2612.24145v1 Announce Type: cross  Abstract: Hash-collision denial of service (HashDoS) exploits the worst-case behavior of hash tables by using colliding keys to increase computational costs and degrade service availability. Existing approaches identify weak hash algorithms or search for inputs that increase execution cost. However, a weak hash does not establish that an attacker controls the table's keys, and a costly execution does not establish that hash collisions caused the slowdown. Detecting this risk requires both identifying tables that can accumulate attacker-controlled collision keys and verifying that these collisions cause substantial performance degradation. We present HASHTRACE, an automated tool that addresses these challenges in C++ software through source analysis and targeted collision testing. To identify exposed tables, HASHTRACE relates attacker control over keys to hash behavior and the application constraints that govern key accumulation. To validate coll
    
[^14]: 超越清单：在Debian生态系统中追踪、挖掘和评估软件包

    Beyond a Bill: Tracing, Mining and Assessing Packages in the Debian Ecosystem

    [https://arxiv.org/abs/2612.24057](https://arxiv.org/abs/2612.24057)

    该论文提出了一种面向Debian生态系统的SBOM分析工具，通过从打包仓库和项目仓库中挖掘维护与质量指标来丰富SBOM依赖图，从而为工业嵌入式系统的软件供应链提供更有效的主动质量保证和风险评估能力。

    

    现代软件密集型系统很少从零开始构建，而是通过组合和调整现有组件来完成。这些有时多达数百个的组件的质量和漏洞决定了整个系统的许多特性。诸如欧盟《网络弹性法案》等法规要求通过软件物料清单（SBOM）实现此类软件供应链的透明化。这些清单列出了部署的组件，但很少揭示其开发历史和其他属性，限制了它们在主动质量保证和风险评估方面的效用，而在这些领域中，社会技术因素被认为是相关的影响因素。我们提出了一种对工业嵌入式系统尤为适用的SBOM分析工具，该工具利用从打包仓库和项目仓库中获取的维护和质量指标来标注SBOM依赖图，而这些仓库信息很少被SBOM关联起来。我们对这些指标进行了实证分析，并将它们组合为软件包关注度评分（原文摘要在此处截断）。

    arXiv:2612.24057v1 Announce Type: new  Abstract: Modern software-intensive systems are rarely built from scratch, but combine and adapt existing components. Qualities and vulnerabilities of the sometimes hundreds of components determine many properties of the overall system. Regulations such as the EU Cyber Resilience Act require transparency of such software supply chains through software bills of materials (SBOMs). These list deployed components, but reveal little about their development history and other properties, limiting their utility for proactive quality assurance and risk assessment, where socio-technical aspects are recognised as relevant factors.   We propose an SBOM analysis tool particularly relevant for industrial embedded systems that annotates SBOM dependency graphs with maintenance and quality indicators obtained from packaging and project repositories that are rarely linked by SBOMs. We empirically analyse these indicators and combine them in a package attention scor
    
[^15]: FoamRSI：面向 OpenFOAM 智能体 CFD 仿真的双层脚手架演化

    FoamRSI: Dual-level Harness Evolution for Agentic CFD Simulation in OpenFOAM

    [https://arxiv.org/abs/2612.23954](https://arxiv.org/abs/2612.23954)

    该论文提出 FoamRSI，通过递归自我改进（RSI）在领域知识与软件知识两个层级上持续演化通用智能体脚手架框架，使其能够有效完成 OpenFOAM 中的 CFD 仿真任务。

    

    计算流体动力学（CFD）仿真是众多工业应用的核心，但其涉及复杂的工作流程，需要大量的领域专业知识。为了降低这一门槛，配备通用脚手架框架（如 Claude Code 和 Codex）的大语言模型（LLM）已成为一种有前景的范式。然而，面向 CFD 知识的缺乏以及 CFD 流程的复杂性，限制了现有通用脚手架向 CFD 场景的直接扩展。作为应对方案，我们研究了一个实用但较少被探索的研究问题，即通过递归自我改进（RSI）将通用脚手架适配到 CFD 场景，该方法从实际执行中持续积累面向 CFD 的知识，从而促进 CFD 任务的解决。为此，我们揭示了 CFD 场景中的两个核心观察：i）领域知识与软件知识为任务成功提供了互补的指导；ii）执行轨迹呈现出反复出现的……

    arXiv:2612.23954v1 Announce Type: new  Abstract: Computational Fluid Dynamics (CFD) simulations are central to numerous industrial applications, yet involve complex workflows that demand substantial domain expertise. To lower this barrier, large language models (LLMs) equipped with general harnesses, e.g., Claude Code and Codex, have emerged as a promising paradigm. However, the lack of CFD-oriented knowledge and the complexity of CFD procedures limit the direct extension of existing general harnesses to CFD scenarios. As a remedy, we study a practical yet less-explored research problem, i.e., adapting general harnesses to CFD scenarios through recursive self-improvement (RSI), which continuously accumulates CFD-oriented knowledge from practical execution and thus facilitates resolution of CFD tasks. To this end, we reveal two core observations in CFD scenarios: i) domain and software knowledge provide complementary guidance for task success; ii) execution trajectories share recurring 
    
[^16]: 一种结合YARA、eBPF与主机遥测的代理辅助模块化Linux恶意软件检测平台

    An Agent-Assisted Modular Linux Malware Detection Platform Using YARA, eBPF, and Host Telemetry

    [https://arxiv.org/abs/2612.23934](https://arxiv.org/abs/2612.23934)

    该论文提出了一种融合YARA签名匹配、eBPF运行时感知与主机遥测关联的代理辅助模块化Linux恶意软件检测平台，其组件可独立部署并优雅降级，在67个样本评估中实现了完整检测覆盖率与毫秒级低延迟。

    

    Linux端点如今在云工作负载、边缘网关和开发人员系统中已十分普遍，然而许多主机防御方案仍然依赖单一来源信号和静态特征签名。本文提出了一种模块化的Linux恶意软件检测平台，该平台将YARA签名匹配、基于eBPF的运行时感知以及主机遥测关联与代理辅助的分析师工作流相结合。该平台面向实际部署而设计：各组件可独立运行、交换标准化事件，并在某一遥测源不可用时实现优雅降级。我们基于67个分析样本的项目生成的证据工件和NDJSON遥测流对该实现进行了评估。结果显示，在评估样本集中YARA/ML实现了完全覆盖，关联阶段的事件处理结果为63/67，且基准测试延迟较低（针对50个事件的合成基准测试，中位数为3.2782毫秒，p95为15.66毫秒）。该研究还记录了关于特征的运行实践经验。

    arXiv:2612.23934v1 Announce Type: cross  Abstract: Linux endpoints are now common in cloud workloads, edge gateways, and developer systems, yet many host defenses still rely on single-source signals and static signatures. This paper presents a modular Linux malware detection platform that combines YARA signature matching, eBPF-based runtime sensing, and host telemetry correlation with an agent-assisted analyst loop. The platform is designed for practical deployment: components can run independently, exchange normalized events, and degrade gracefully when one telemetry source is unavailable. We evaluate the implementation using project-generated evidence artifacts over 67 analyzed samples and NDJSON telemetry streams. The results show complete YARA/ML coverage in the evaluated set, incident outcomes in the correlation-stage 63/67, and low benchmark latency (median 3.2782 ms, p95 15.66 ms for a synthetic benchmark of 50-events). The study also documents operational lessons around feature
    
[^17]: 基于参数化模板的闭源CUDA编译器优化目标模糊测试

    Optimization-Targeted Fuzzing of Closed-Source CUDA Compilers with Parameterized Templates

    [https://arxiv.org/abs/2612.23848](https://arxiv.org/abs/2612.23848)

    该论文提出了一个针对闭源CUDA编译器优化正确性的系统性测试框架，通过语义引导的二进制分析恢复优化条件，并自动构建参数化程序模板以触发深层优化中的错误。

    

    NVIDIA的CUDA编译器是现代GPU加速基础设施中的基础系统软件。为了实现高性能，CUDA编译器在将并行内核 lower 为GPU机器代码时会应用激进的优化。然而，错误的优化可能会在不引发崩溃的情况下静默地破坏内核结果，从而威胁下游GPU工作负载的可靠性。现有的GPU编译器模糊测试工具优先考虑一般的程序多样性，很少保留触发深度优化所需的结构条件。同时，CUDA编译器的闭源特性限制了那些需要编译器源代码的现有优化引导型模糊测试方法。我们提出了一个用于系统性测试闭源CUDA编译器优化正确性的框架。该框架使用语义引导的二进制分析来恢复优化条件，并自动构建参数化程序模板。每个模板锁定触发……（摘要在此处截断）

    arXiv:2612.23848v1 Announce Type: new  Abstract: NVIDIA's CUDA compiler is foundational system software in modern GPU-accelerated infrastructure. To achieve high performance, the CUDA compiler applies aggressive optimizations when lowering parallel kernels into GPU machine code. However, faulty optimizations can silently corrupt kernel results without crashing, threatening the reliability of downstream GPU workloads. Existing GPU compiler fuzzers prioritize general program diversity and rarely preserve the structural conditions required to trigger deep optimizations. Meanwhile, the closed-source nature of the CUDA compiler limits existing optimization-guided fuzzers that require compiler source code.   We present a framework for systematically testing the correctness of optimizations in closed-source CUDA compilers. Our framework uses semantic-guided binary analysis to recover optimization conditions and automatically constructs parameterized program templates. Each template locks trig
    
[^18]: SWE-sweep-GUI：面向编程智能体的长时程 GUI 软件测试

    SWE-sweep-GUI: Long-Horizon GUI Software Testing for Coding Agents

    [https://arxiv.org/abs/2612.23840](https://arxiv.org/abs/2612.23840)

    该论文提出了 SWE-sweep-GUI 基准，在仅提供软件与用户手册、无源代码、限时 6 小时的条件下，利用 110 个真实 Linux 桌面应用和 2,312 个历史缺陷评估编程智能体的长时程自主软件测试能力，并发现即使最先进的系统也只能找到 13.06% 的参考缺陷。

    

    编程智能体在软件工程领域展现出越来越强的能力。然而，从修复缺陷转向软件测试需要一种根本不同的任务设定：传统的测试基准会明确指定测试目标与通过/失败标准，而真实的软件测试要求智能体自主决定测试什么、如何测试以及测试结果是否正确。我们提出了 SWE-sweep-GUI，一个用于评估编程智能体在真实 Linux 桌面应用上进行长时程自主测试能力的基准。该基准包含 110 个应用程序和 2,312 个历史缺陷。智能体只能获得软件本身及其用户手册，无法访问源代码，并且必须在 6 小时内完成测试。我们评估了 11 个前沿模型的 21 种配置；表现最好的系统仅发现了 13.06% 的参考缺陷，大多数系统的发现率低于 5%。诊断研究表明，即使公开揭示功能……（原文摘要在此处截断）

    arXiv:2612.23840v1 Announce Type: cross  Abstract: Coding agents have shown increasingly strong capabilities in software engineering. However, moving from fixing bugs to testing software requires a fundamentally different task setting. Traditional testing benchmarks specify the testing goals and pass/fail criteria, whereas real software testing requires the agent to decide for itself what to test, how to test it, and whether the results are correct. We propose SWE-sweep-GUI, a benchmark for evaluating the long-horizon autonomous testing ability of coding agents on real Linux desktop applications. The benchmark comprises 110 applications and 2,312 historical bugs. The agent receives only the software and its user manual, has no access to source code, and must complete testing within 6 hours. We evaluate 21 configurations of 11 frontier models; the best system discovers only 13.06% of the reference bugs, and most find fewer than 5%. Diagnostic studies show that even revealing the functio
    
[^19]: 将Unix动态链接器与C库解耦

    Decoupling the Unix Dynamic Linker from the C Library

    [https://arxiv.org/abs/2612.23815](https://arxiv.org/abs/2612.23815)

    本文通过定义一个小型公共接口将Unix动态链接器与C库解耦，在不改变glibc、musl和FreeBSD libc的ABI的前提下重组这些库，并从零实现了一个能与这三种C库协同工作的加载器，从而降低了开发者使用自定义加载器的负担并促进加载器领域的创新。

    

    加载器（即动态链接器）在程序运行前构建进程的内存映像，其工作包括将共享库映射到内存、解析符号和应用重定位。在类Unix系统上，加载器与C库紧密耦合。因此，想要使用自带加载器的程序还必须同时携带自己的libc来替代系统的libc，这对大多数开发者来说是过于沉重的维护负担，从而阻碍了加载器领域的创新。本文证明加载器和libc是可以分离的。我们在两者之间定义了一个小型公共接口：加载器负责加载、链接和线程局部存储，libc负责其余所有内容。我们围绕该接口重组了glibc、musl和FreeBSD的libc，且不改变它们的ABI，并利用它们各自的测试套件进行了验证。为了展示这种分离所能带来的可能性，我们从零开始编写了一个能够与这三种C库协同工作的加载器。我们添加了三个特性……

    arXiv:2612.23815v1 Announce Type: cross  Abstract: The loader, or dynamic linker, builds a process's memory image before the program runs. Its work includes mapping shared libraries into memory, resolving symbols and applying relocations. On Unix-like systems, the loader is tightly coupled with the C library. A program that uses a loader of its own must therefore also bring its own libc in place of the system's, which is too great a maintenance burden for most developers. This holds back innovation in the loader.   This paper shows that the loader and libc can be separated. We define a small public interface between them. In it, the loader owns loading, linking and thread-local storage, and libc owns everything else. We reorganize glibc, musl and FreeBSD's libc around the interface without changing their ABIs and validate them with their own test suites. To demonstrate what the separation enables, we write a loader from scratch that works with all three C libraries. We add three featur
    
[^20]: 建议、执行、验证：在数据漂移下将工业智能体与精确求解器配对

    Advise, Execute, Verify: Pairing Industrial Agents with Exact Solvers Under Drift

    [https://arxiv.org/abs/2612.23805](https://arxiv.org/abs/2612.23805)

    在记录漂移的工业环境中，让智能体仅向求解器“咨询”并无收益，而将控制权反转——由智能体陈述记录状态、把执行交给精确求解器——可将平均性能提升16分并使可靠性提高五倍。

    

    与软件工程不同——在软件工程中代码即事实标准且重试无需代价——工业智能体需要在长时间跨度内运行，而在此过程中企业记录会悄无声息地与物理现实脱节。我们在一个模拟的航空航天认证工厂中研究如何将大语言模型智能体与精确优化求解器配对，该工厂中审批会失效、实验室数据会漂移、且多个零件共用测试件。将求解器仅作为咨询工具供智能体使用、同时智能体保留执行权的方式，相比无辅助的模型没有任何提升。而反转控制权——让智能体陈述它所认为的记录内容并将执行交给求解器——可将平均性能提升16.0分（从58.5提高到74.5，满分100），使三次运行可靠性提高五倍（24个场景中有10个场景三次运行均达到70分，而原方法仅为2个），并在两个开源权重模型家族中呈现相同趋势（分别提升17.2和5.2分）。反事实重放分析表明，规范的复用前测试（提升29.6分）对这一收益的贡献大于精确调度。

    arXiv:2612.23805v1 Announce Type: new  Abstract: Unlike software engineering, where code is ground truth and retries are free, industrial agents operate over long horizons where enterprise records silently drift out of sync with physical reality. We study how to pair an LLM agent with an exact optimization solver in a simulated aerospace certification plant where approvals lapse, labs drift, and parts share test articles. Offering the solver as an advisory tool while the agent keeps execution yields no gain over the unassisted model. Inverting control, so the agent states what it believes the records say and hands execution to the solver, raises mean performance by 16.0 points (58.5 to 74.5 out of 100), quintuples 3-run reliability (all three runs reach 70 on 10 of 24 episodes, against 2), and points the same way in two open-weight model families (+17.2 and +5.2). Counterfactual replays show that disciplined pre-reuse testing (+29.6 points) drives more of this gain than exact schedulin
    
[^21]: CRMVoiceBench：面向有状态CRM工作流的动态语音智能体评估基准

    CRMVoiceBench: Evaluating Dynamic Voice Agents for Stateful CRM Workflows

    [https://arxiv.org/abs/2612.23753](https://arxiv.org/abs/2612.23753)

    该论文提出CRMVoiceBench，一个包含160个可执行场景的基准测试，用于评估语音智能体在跨通话、有状态的CRM工作流中的表现，并发现当前所有系统至少有四分之一的场景无法成功完成。

    

    可靠的客户关系管理（CRM）语音智能体必须将口语请求转化为正确且经授权的操作，并准确报告其结果。我们提出CRMVoiceBench，这是一个包含160个场景的可执行基准测试，涵盖销售、服务以及跨通话延续的工作流程。一个基于事实的动态呼叫者按需合成每句话语，并根据智能体返回的对话进行自适应调整，而智能体则通过共享的公开工具契约操作一个持久化的CRM系统。评估将完整交互、已提交状态和交易审计历史结合为一次整体案例判断，并辅以确定性检查。我们在六项能力指标和首音频响应等待时间上评估了11种配置。在所记录的评估协议下，当前系统无法实现可靠的任务完成：每种配置都至少有四分之一的场景失败，并记录到策略违规行为。

    arXiv:2612.23753v1 Announce Type: new  Abstract: Reliable customer relationship management (CRM) voice agents must translate spoken requests into correct, authorized actions and accurately report their outcomes. We introduce CRMVoiceBench, an executable benchmark of 160 scenarios spanning sales, service, and workflows that continue across calls. A grounded dynamic caller synthesizes each utterance on demand and adapts to the agent's returned dialogue, while agents operate a persistent CRM through a shared public tool contract. Evaluation combines the complete interaction, committed state, and transaction audit history in one whole-case judgment supplemented by deterministic checks. We evaluate 11 configurations across six capability metrics and first-audio response waiting time. Under the recorded evaluation protocols, current systems fall short of reliable task completion: every configuration leaves at least one quarter of scenarios unsuccessful, and policy violations are recorded for
    
[^22]: CloudFS：一种智能体原生的云基础设施管理接口

    CloudFS: An Agent-Native Interface for Cloud Infrastructure Management

    [https://arxiv.org/abs/2612.23711](https://arxiv.org/abs/2612.23711)

    CloudFS 提出了一种智能体原生的云基础设施管理接口，将云资源呈现为统一的文件系统式层次视图，并把基础设施发现、状态维护和操作管理从智能体转移到接口本身，从而提升 AI 智能体管理云端基础设施的可靠性。

    

    AI 智能体正越来越多地被用于管理线上云基础设施，而其中的错误可能中断服务或破坏数据。可靠的管理需要发现现有基础设施、保持该视图的实时更新，并对每一个操作进行管理，然而当前的云接口将这一切都留给了智能体本身：命令行界面（CLI）暴露了数千个可立即执行的服务专属操作，而基础设施即代码工具只能看到其配置中声明的资源。我们提出了 CloudFS，一种智能体原生的云管理接口，它将基础设施发现、状态维护和操作管理转移到接口本身。CloudFS 将云资源投影为一个统一的层次化视图：每个资源是一个目录，其中保存着它的配置和实时状态，跨资源的依赖关系则通过符号链接和关系查询来呈现。智能体和人类操作员通过文件系统（原文在此处截断）

    arXiv:2612.23711v1 Announce Type: cross  Abstract: AI agents are increasingly used to manage live cloud infrastructure, where mistakes can disrupt services or destroy data. Reliable management requires discovering existing infrastructure, keeping that view current, and managing every operation, yet current cloud interfaces leave all of it to the agent. CLIs expose thousands of service-specific operations that execute immediately, and infrastructure-as-code tools see only the resources declared in their configurations.   We present CloudFS, an agent-native cloud management interface that shifts infrastructure discovery, state maintenance, and operation management into the interface itself. CloudFS projects cloud resources into a unified hierarchical view: each resource is a directory holding its configuration and live state, and cross-resource dependencies are exposed through symbolic links and relationship queries. Agents and human operators explore and manage infrastructure through fa
    
[^23]: SkillSkepticBench：通过反事实任务对审计技能适用性与前置条件门控

    SkillSkepticBench: Auditing Skill Applicability and Precondition Gating via Counterfactual Pairs

    [https://arxiv.org/abs/2612.23635](https://arxiv.org/abs/2612.23635)

    该论文提出SkillSkepticBench基准，利用字节级相同的反事实任务对审计AI智能体是盲目遵循技能指令还是真正验证其适用性，结果发现零泄漏探测并未显著优于执行脚手架，但DeepSeek的脚手架增益在重复实验中可复现。

    

    技能（SKILL.md）通常能提升通过率；然而，单一环境基准无法区分经过验证的适用性与盲目遵循。我们提出了SkillSkepticBench，这是一个包含35个反事实任务对的基准，这些任务对在适用（E_app）和不适用（E_inapp）工作区中拥有字节级完全相同的指令和技能；研究2–3在25个未编辑的任务对上评估了DeepSeek-v4.1-Flash和Claude-Haiku-4.5。我们预注册的主要假设——零泄漏探测在E_inapp上优于执行脚手架——未得到证实（Haiku +12.0个百分点，p_Holm = 0.0625；DeepSeek −8.0个百分点，p_Holm = 0.3335），且一项包含1,200个回合的并发控制重复实验也得出了相同结论。在预先设定的次要分析中，独立的E_inapp下降并不显著；DeepSeek的脚手架增益（+16.0个百分点，名义p = 0.0039）在重复实验中得到复现，而Haiku的+28.0个百分点的技能×环境【摘要在此处截断】

    arXiv:2612.23635v1 Announce Type: new  Abstract: Skills (SKILL.md) often boost pass rates; however, single-environment benchmarks cannot distinguish verified applicability from blind following. We introduce SkillSkepticBench, 35 counterfactual task pairs with byte-identical instructions and skills across applicable ($E_{\mathrm{app}}$) and inapplicable ($E_{\mathrm{inapp}}$) workspaces; Studies 2--3 evaluate DeepSeek-v4.1-Flash and Claude-Haiku-4.5 on 25 unedited pairs. Our pre-registered primary hypothesis---that zero-leakage probing beats execution scaffolding on $E_{\mathrm{inapp}}$---is not confirmed (Haiku $+12.0$ pp, $p_{\mathrm{Holm}} = 0.0625$; DeepSeek $-8.0$ pp, $p_{\mathrm{Holm}} = 0.3335$), and a 1,200-episode concurrency-controlled replication agrees. In pre-specified secondary analyses, standalone $E_{\mathrm{inapp}}$ drops are non-significant; DeepSeek's scaffolding gain ($+16.0$ pp, nominal $p = 0.0039$) recurs upon replication, while Haiku's $+28.0$ pp skill-by-environ
    
[^24]: SQL自动化测试生成的研究与基准测试

    Studying and Benchmarking Automated Test Generation for SQL

    [https://arxiv.org/abs/2612.23632](https://arxiv.org/abs/2612.23632)

    本文对LLM驱动的SQL测试生成进行了实证研究与基准评估，发现基于智能体的方法在开源项目上可将测试生成成功率提升至71.9%，但在工业项目上的成功率仍显著偏低，表明真实工业场景的SQL测试生成仍面临巨大挑战。

    

    SQL例程实现了数据检索、业务逻辑和持久化状态变更，但对它们进行单元测试非常耗时耗力，因为测试必须重建模式上下文、数据库状态、依赖关系、副作用和执行假设。尽管大语言模型（LLM）在自动化测试生成方面显示出潜力，但现有证据大多集中在Java等传统编程语言上。SQL例程带来了独特的挑战，因为例程是面向查询的，并且与数据库状态紧密耦合。本文首先对基于LLM的SQL测试生成进行了实证研究，研究对象涵盖四个开源SQL项目和一个来自A公司的工业项目。在开源项目上，一次性生成在2,470个测试用例中成功1,236个（成功率50.0%），而基于智能体的生成将成功率提升至2,450个用例中的1,762个（71.9%）。A公司的项目仍然困难得多：一次性生成在427个测试用例中仅成功103个（24.1%），而基于智能体的生成成功……（摘要原文在此处截断）

    arXiv:2612.23632v1 Announce Type: new  Abstract: SQL routines implement data retrieval, business logic, and persistent state changes, but unit testing them is labor-intensive because tests must recreate schema context, database state, dependencies, side effects, and execution assumptions. While LLMs show promise for automated test generation, most evidence focuses on conventional programming languages like Java. SQL routines pose a distinct challenge because routines are query-oriented and tightly coupled to database state.   This paper first presents an empirical study of LLM-based SQL test generation on four open-source SQL projects and an industrial project from Company A. On open-source subjects, one-shot generation succeeds on 1,236 of 2,470 test cases (50.0%), while an agent-based generation improves success to 1,762 of 2,450 cases (71.9%). Company A remains substantially harder: one-shot generation succeeds on 103 of 427 test cases (24.1%), and the agent-based generation succeed
    
[^25]: DocsQA：开发者支持中的文档检索与答案覆盖度基准测试

    DocsQA: A Benchmark for Documentation Retrieval and Answer Coverage in Developer Support

    [https://arxiv.org/abs/2612.23599](https://arxiv.org/abs/2612.23599)

    论文提出DocsQA基准，将真实开发者问题与文档页面及答案要求相链接，用于评估开发者支持智能体的文档检索与答案覆盖度，发现索引搜索智能体比文件系统智能体节省约60%的运行时token，但各智能体间的答案覆盖率无显著差异。

    

    开发者支持智能体必须查找产品文档，并解释解决某个问题所需的条件与步骤。仅检索到相关页面并不能说明答案涵盖了哪些步骤，也不能说明智能体消耗了多少token。我们提出了DocsQA——一个将GitHub Discussions中的467个真实问题与四个软件产品的4,860个文档页面相连接的基准测试，包含601个规范化的问题-页面标注以及1,926个由模型生成的答案要求。我们在两种搜索设置下评估了五个静态检索器，并使用共享的生成模型在1,401个回合上比较了三个智能体。在该开发数据池上，两个采用索引搜索的智能体比文件系统智能体少使用59.0-60.5%的运行时token。平均加权答案覆盖率介于71.1%至72.2%之间，且所有覆盖率差异的配对95%置信区间均包含零。在对同一批50个文档包的三次审查中，150个判断中有111个（74.0%）评定为……（原文摘要至此截断）

    arXiv:2612.23599v1 Announce Type: cross  Abstract: Developer-support agents must find product documentation and explain the conditions and steps needed to resolve a question. Retrieving a relevant page alone tells us little about which steps the answer covers or how many tokens the agent used. We introduce DocsQA, a benchmark linking 467 real questions from GitHub Discussions to 4,860 documentation pages across four software products, 601 normalized question-page labels, and 1,926 model-generated answer requirements. We evaluate five static retrievers in two search settings and compare three agents over 1,401 episodes with a shared generation model. On this development pool, the two agents with indexed search used 59.0-60.5% fewer runtime tokens than the filesystem agent. Mean weighted answer coverage ranged from 71.1% to 72.2%. All paired 95% intervals for coverage differences included zero. Across three reviews of the same 50 documentation packages, 111 of 150 judgments (74.0%) rated
    
[^26]: 通过的数据质量测试能证明什么？数据管道中验证准则的批判性综述

    What Does a Passing Data-Quality Test Establish? A Critical Survey of Validation Oracles in Data Pipelines

    [https://arxiv.org/abs/2612.23535](https://arxiv.org/abs/2612.23535)

    本文通过250条文献记录的批判性综述与形式化命题指出，数据管道质量测试的“通过”结果并不能可靠地证明数据可用——检验无法区分产生相同观测值的数据集，且随机化验证器的检验功效受总变差距离的严格限制。

    

    数据管道通常以一个验证步骤结束，其“通过”或“失败”的结果被解读为数据适用于预期用途的证据。本文追问“通过”这一结果究竟能支持什么结论。已发表的事故表明，“通过”的结果可能出现在不合格数据旁边；在依据六项明确标准比较的10篇最接近的相关综述中，没有一篇研究“通过”对管道数据究竟确立了什么。本文对250条关于管道数据验证的记录进行了结构化的批判性综述。筛选与编码工作由大语言模型辅助完成，第一作者为唯一的人类评审者，且未计算评分者间信度统计量，因此相关计数仅描述所阅读的记录，并不能用于估计总体普遍程度。文章提出一个框架，将消费者需求、观测结果、接受规则与发布策略四者区分开来；两个基本命题表明：检验无法区分产生相同观测结果的数据集，并且随机化验证器的检验功效以总变差距离为上界。（原文摘要末尾以“一个双轴……”开头的内容被截断，信息不完整。）

    arXiv:2612.23535v1 Announce Type: new  Abstract: A data pipeline usually ends in a validation step whose result, pass or fail, is read as evidence that the data are fit for use. This article asks what a pass supports. Published incidents show passes next to unfit data, and among the 10 closest reviews, compared on six explicit criteria, none studies what a pass establishes for pipeline data. We report a structured critical review of 250 records on validating pipeline data. Screening and coding were assisted by large language models, with the first author as the single human reviewer and no inter-rater reliability statistic, so counts describe the records read and do not estimate prevalence. A framework separates the consumer requirement, the observation, the acceptance rule and the release policy; two elementary propositions show that a check cannot distinguish datasets that yield the same observation and bound the power of a randomized validator by total variation distance. A two-axis
    
[^27]: 基于MCP的大语言模型工具调用：工程设计中的工具级经验与跨服务器互操作性

    LLM Tool Use over MCP: Tool-Level Experience and Cross-Server Interoperability in Engineering Design

    [https://arxiv.org/abs/2612.23474](https://arxiv.org/abs/2612.23474)

    该论文提出Pallas14环境，让大模型智能体通过MCP协议驱动五个工程设计软件，证明工具级经验的积累与复用可将未见过的电路板设计任务的通过率从8/30提升至16/30，并实现了设计文件在不同软件间的直接跨服务器传递。

    

    语言模型智能体现在已经能够驱动工程软件，但它们往往止步于未完成的设计、重复已失败的步骤，或需要人工介入来收尾。我们构建了Pallas14——一个智能体通过模型上下文协议（MCP）驱动五个工程软件（KiCad、ngspice、FreeCAD、Elmer和openEMS）的环境，并测试了两个想法。第一个想法是保存在每个工具上的经验：即智能体在每次运行后记录、并在下次运行前读取的规则与总结。在智能体完成15块训练电路板后，它以有经验与无经验两种方式分别构建15块未见过的电路板各两次。有经验时，30次运行中有16次通过了全部必需检查，而无经验时仅为30次中的8次（配对双侧精确Wilcoxon检验，p = 0.035）。经验消除了大部分设计规则违规，但未能解决智能体自身检查无法察觉的未连接焊盘问题。第二个想法是在软件之间直接传递设计文件。一个请求将稳压器电路板……（原文摘要在此处截断）

    arXiv:2612.23474v1 Announce Type: cross  Abstract: Language-model agents can now drive engineering software, but they often stop short of a finished design, repeat failed steps or need a person to close the loop. We built Pallas14, an environment in which an agent drives five engineering programs (KiCad, ngspice, FreeCAD, Elmer and openEMS) through the Model Context Protocol, and tested two ideas. The first is experience kept with each tool: rules and write-ups that the agent records after each run and reads before the next. After the agent built 15 training boards, it built 15 unseen boards twice each, with and without this experience. With experience, 16 of 30 runs passed every required check, against 8 of 30 without (paired two-sided exact Wilcoxon test, p = 0.035). Experience removed most design rule violations, but not the unconnected pads that the agent's own check could not see. The second idea is passing design files directly between the programs. One request took a regulator b
    
[^28]: 面向编译器故障定位的优化类型感知测试生成实证研究

    An Empirical Study of Optimization-Type-Aware Test Generation for Compiler Fault Localization

    [https://arxiv.org/abs/2612.23462](https://arxiv.org/abs/2612.23462)

    OptWit利用大语言模型，仅基于可疑优化遍等有限的错误信息，生成并验证有效的测试程序，从而在59个真实LLVM错误上实现了高效的编译器故障定位。

    

    编译器故障定位通常依赖于通过和失败的测试程序。然而，生成这些程序可能需要昂贵的变异搜索和/或程序分析，包括控制流图和数据流图。随着现代大型语言模型（LLM）的发展，关于LLM在生成测试程序以定位编译器源代码故障方面的有效性研究正在持续进行。在这项工作中，我们研究了LLM能否利用有限的错误信息（特别是涉嫌包含故障的优化遍）生成有效的测试程序。为了探究这一问题，我们开发了OptWit，一个基于LLM的原型，它利用优化相关的特定指导来生成并验证用于编译器故障定位的测试程序。我们使用OpenAI的GPT-5.2在涵盖14种优化类型的59个真实LLVM错误上评估了OptWit，并将其故障定位能力和运行时性能与基线方法进行了比较。

    arXiv:2612.23462v1 Announce Type: cross  Abstract: Compiler fault localization often relies on passing and failing test programs. However, generating these programs can require expensive mutation search and/or program analysis, including control-flow and data-flow graphs. With the advancement of modern large language models (LLMs), there is ongoing research into the effectiveness of LLMs in generating test programs to localize faults in compiler source code. In this work, we investigate whether LLMs can generate effective test programs using limited bug information, particularly the optimization pass suspected of containing the fault. To investigate this question, we developed OptWit, an LLM-based prototype that uses optimization-specific guidance to generate and validate test programs for compiler fault localization. We evaluated OptWit using OpenAI's GPT-5.2 on 59 real LLVM bugs that span 14 optimization types. We compared its fault-localization and runtime performance against a base
    
[^29]: 相同的问题，不同的修复：LLM生成补丁与人工编写补丁的代码质量

    Same Issues, Different Fixes: Code Quality in LLM-Generated and Human-Written Patches

    [https://arxiv.org/abs/2612.23351](https://arxiv.org/abs/2612.23351)

    该研究对704对补丁进行配对实证比较，发现LLM生成的补丁虽然能解决与人工修复相同的真实GitHub问题，但两者在可维护性、复杂度、模块化和编码规范符合度等代码质量维度上存在差异。

    

    大型语言模型（LLM）在软件开发工作流中被越来越多地用于生成代码变更，供开发者审查和集成。然而，对LLM的评估仍然主要集中于基于执行的基准测试，通过测试通过率来衡量成功与否，这对代码质量的洞察十分有限。通过相同测试的补丁在可维护性、复杂性、模块化以及编码规范合规性等方面可能存在差异，而这些因素都会影响长期的维护工作量。这就引出了一个问题：LLM生成的补丁在解决问题时，其代码质量是否与人工编写的修复相当？我们通过对SWE-Bench Pro中三个Python代码库的704对补丁进行配对实证研究来调查这一问题。每对补丁由七个LLM之一生成的补丁与针对同一真实GitHub问题的人工编写补丁组成。我们使用结构化代码指标对这些补丁进行比较……

    arXiv:2612.23351v1 Announce Type: new  Abstract: Large language models (LLMs) are increasingly used in software development workflows to generate code changes that developers review and integrate. However, LLM evaluation remains centered on execution-based benchmarks that measure success through test pass rates and provide limited insight into code quality. Patches that pass the same tests can differ in maintainability, complexity, modularity, and compliance with coding standards, all of which influence long-term maintenance effort. This raises the question of whether LLM-generated patches resolve issues with code quality comparable to that of human-written fixes. We investigate this question through a paired empirical study of 704 patch pairs from three Python repositories in SWE-Bench Pro. Each pair consists of a patch generated by one of seven LLMs and the corresponding human-written patch for the same real-world GitHub issue. We compare the patches using structural code metrics and
    
[^30]: 基于学习的安全博弈实现工具使用型LLM智能体的可扩展运行时安全执行

    Scalable Runtime Safety Enforcement for Tool-Using LLM Agents via Learned Safety Games

    [https://arxiv.org/abs/2612.23339](https://arxiv.org/abs/2612.23339)

    该论文提出将工具调用安全执行形式化为双人安全博弈，通过自我博弈与蒙特卡洛树搜索学习可扩展的运行时屏蔽策略，在AgentDojo上把提示注入攻击成功率从24.2%降至0.0%，同时避免了精确模型检测的状态空间爆炸问题。

    

    工具使用型大语言模型（LLM）智能体越来越多地作为有状态软件系统运行，这使得外部动作的安全执行成为关键的可靠性问题。提示注入攻击可以诱导有害的工具调用，而基于精确模型检测的运行时防御则面临状态空间爆炸问题。我们提出了一个可扩展的运行时屏蔽框架，该框架将工具调用强制执行形式化为双人安全博弈，并通过自我博弈以及策略/价值引导的蒙特卡洛树搜索来学习干预策略。在AgentDojo基准上使用真实的开源权重LLM智能体，我们的屏蔽器将分布内攻击成功率从24.2%降低到0.0%，其保护效果与概率监控基线相当，且在测试种子下比无模型强化学习结果更加稳定。在受控的规模扩展实验中，精确图分析在可达状态超过六百万时便超出预设的60秒预算；而学习型屏蔽器的推理仍保持（可扩展性）……

    arXiv:2612.23339v1 Announce Type: cross  Abstract: Tool-using large language model (LLM) agents increasingly operate as stateful software systems, making safe execution of external actions a key reliability concern. Prompt-injection attacks can induce harmful tool calls, while runtime defenses based on exact model checking face state-space explosion. We propose a scalable runtime shielding framework that formulates tool-call enforcement as a two-player safety game and learns intervention strategies through self-play and policy/value-guided Monte Carlo tree search. On AgentDojo with a live open-weight LLM agent, our shield reduces in-distribution attack success from 24.2% to 0.0%, with protection comparable to a probabilistic-monitoring baseline and more stable results than model-free reinforcement learning in the tested seeds. In controlled scaling experiments, exact graph analysis exceeds a preset 60-second budget beyond six million reachable states; learned-shield inference remains a
    
[^31]: 少样本设计至关重要：理解其对LLM性能与成本的影响——以GitHub问题分类为例的案例研究

    Few-Shot Design Matters: Understanding the Impact on LLM Performance and Cost - A Case Study on GitHub Issue Classification

    [https://arxiv.org/abs/2612.23213](https://arxiv.org/abs/2612.23213)

    本文通过实证研究系统分析了少样本提示中示例的数量、选择与排序三个设计维度，揭示了这些设计决策对GitHub问题分类任务中LLM预测性能和推理成本的重大影响。

    

    大型语言模型（LLM）在支持各类软件工程（SE）任务方面日益受到关注。少样本提示通过利用上下文示例来引导模型行为，已成为微调的一种有效替代方案。然而，其有效性取决于示例的数量、选择和排序，这些因素会显著影响预测质量和推理成本。本文开展了一项实证研究，调查少样本提示设计对GitHub问题分类的影响，这是一项关键的软件工程任务，可支持开源软件（OSS）开发中的问题分类、功能优先级排序和团队协作。我们系统地分析了三个维度：（1）示例的数量，（2）示例的选择，以及（3）示例在提示中的排序。我们使用四个开源LLM（Gemma、Llama、Mistral和Qwen）在五个OSS仓库上评估了多种提示配置。对于每种配置，我们测量了（原文在此处截断）

    arXiv:2612.23213v1 Announce Type: new  Abstract: Large Language Models (LLMs) have gained traction in supporting various Software Engineering (SE) tasks. Few-shot prompting has emerged as an effective alternative to fine-tuning by leveraging in-context examples to guide model behavior. However, its effectiveness depends on the number, selection, and ordering of examples, which can substantially affect prediction quality and inference cost. In this paper, we present an empirical study investigating the impact of few-shot prompt design on GitHub issue classification, a critical SE task supporting issue triaging, feature prioritization, and coordination in open-source software (OSS) development. We systematically analyze three dimensions: (1) the number of examples, (2) their selection, and (3) their ordering within prompts. We evaluate multiple prompt configurations across five OSS repositories using four open-source LLMs: Gemma, Llama, Mistral, and Qwen. For each configuration, we measu
    
[^32]: 本科安全软件开发教育中理论与实践的对齐：一种建构性对齐方法

    Aligning Theory and Practice in Undergraduate Secure Software Development Education: A Constructive Alignment Approach

    [https://arxiv.org/abs/2612.23111](https://arxiv.org/abs/2612.23111)

    本文提出以建构性对齐作为诊断性框架，指导本科安全软件开发课程中四类体验式学习活动的迭代设计与改进，有效弥合了理论教学与实践应用之间的差距并提升了学习成果。

    

    安全软件开发（SSD）教育中一个长期存在的挑战是弥合理论教学与实际应用之间的差距。本文探讨了建构性对齐如何指导本科SSD教育中体验式学习活动的迭代设计。基于一项针对跨越三个学期独立授课课程的定性案例研究，我们考察了四种活动类型：基于工具的实验、案例研究、研究活动和项目。通过结构化反思，我们分析了这些活动与课程学习成果（CLOs）的对齐情况、实施挑战、改进措施以及支持对齐改善的证据。研究结果表明，建构性对齐为识别理论与实践差距并指导课程改进提供了一个诊断性框架。评估结果显示出持续的改进，特别是在直接评估预期学习成果的作业和活动中。

    arXiv:2612.23111v1 Announce Type: new  Abstract: A persistent challenge in Secure Software Development (SSD) education is bridging the gap between theoretical instruction and practical application. This paper examines how constructive alignment guides the iterative design of experiential learning activities in undergraduate SSD education. Drawing on a qualitative case study of a standalone course delivered over three semesters, we examine four activity types: tool-based labs, case studies, research activities, and projects. Using structured reflection, we analyze their alignment with Course Learning Outcomes (CLOs), implementation challenges, refinements, and evidence of improved alignment. Findings show that constructive alignment provides a diagnostic framework for identifying theory-practice gaps and guiding curriculum refinement. Assessment results indicate consistent improvements, particularly in assignments and activities directly assessing intended learning outcomes. We identify
    
[^33]: VulRef：以历史修复作为参考资料帮助大语言模型区分漏洞代码与其补丁

    VulRef: Historical Fixes as References Help LLMs Tell Vulnerable Code from Its Patch

    [https://arxiv.org/abs/2612.23103](https://arxiv.org/abs/2612.23103)

    VulRef通过代码属性图检索历史修复作为参考并分两阶段审计，使大语言模型区分漏洞代码与其补丁的正确率从思维链提示的12.6%提升至22.1%。

    

    大语言模型（LLM）常常无法区分存在漏洞的函数与其修复后的版本。在435个PrimeVul测试对上，使用思维链提示的Qwen3.8-Max在329对（76%）中同时标记了两个版本。我们提出了VulRef，一个以历史修复作为参考的两阶段漏洞检测器。该系统首先通过一个基于代码属性图构建的、无需LLM的索引，将补丁所修改的操作与目标函数中的操作进行匹配，从而检索出三个训练用修复样本。每个检索到的修复与目标函数中匹配的操作相关联，并以代码差异的形式呈现给LLM。LLM利用这些修复对目标函数进行审计，随后由第二阶段的防护检查对每个被标记的函数进行重新审查。在一项预注册的同模型评估中，VulRef在435个PrimeVul测试对中正确区分了96对（22.1%），而思维链提示仅正确区分了55对（12.6%）（9.4个百分点差异的95%置信区间为5.7–13.2；在全部三次运行中均显著）。它还提升了MCC……（摘要原文在此处截断）

    arXiv:2612.23103v1 Announce Type: cross  Abstract: Large language models (LLMs)often fail to dis-tinguish vulnerable functions from their patched versions. On 435 Prime Vul test pairs, Qwen3.8-Max with chain-of-thought prompting fags both versions in 329 pairs (76%). We present Vu LREF, a two-stage vulnerability detector that uses historical fixes as references. An LLM-free index built from code property graphs retrieves three training fixes by matching patch-modified operations to operations in the target function. Each retrieved fix islinked to the matching target operation and I presented to the LLM as a code diff. The LLM audits the target using these fixes,and a second-stage protection check re-examines each flagged function. In a preregistered same-model evaluation, Vu LREF cor-rectly distinguishes 96 of 435 Prime Vul pairs (22.1%), compared with 55 (12.6%) for chain-of-thought prompting (95% CI for the 9.4-point difference:5.7-13.2; significant in all three runs). It raises MCC 
    
[^34]: VulDelta：通过联合角色归因实现以差异为中心的成对漏洞检测

    VulDelta: Difference-Centric Pairwise Vulnerability Detection via Joint Role Attribution

    [https://arxiv.org/abs/2612.23102](https://arxiv.org/abs/2612.23102)

    VulDelta提出了一种以差异为中心的成对漏洞检测框架，通过对称四向联合角色归因、差异画像和两层知识图谱，在PrimeVul基准上将成对准确率提升至84.60%，显著超越现有方法。

    

    成对漏洞检测要求判断两个高度相似的代码片段中哪一个存在漏洞、哪一个已被修复。现有检测器失败的原因有三点：独立打分导致在近乎相同的代码上出现标签坍塌，大量相同的代码稀释了少数决定性的代码行，知识检索往往沦为标签捷径而非方向性证据。我们提出VulDelta，一个以差异为中心的框架，将成对检测建模为联合角色归因问题。VulDelta通过一个决策结构和两个支持性表示来解决这些问题：用于联合角色归因的对称四向假设空间、以差异为中心的画像（包括diff、双方行为和共享上下文），以及用于对称证据检索的两层知识图谱。在PrimeVul基准上，VulDelta取得了84.60%的成对准确率：比单一联合提示基线（C1：71.72%）高出12.9个百分点，比基于检索和辩论的方法高出64.4个百分点。

    arXiv:2612.23102v1 Announce Type: cross  Abstract: Paired vulnerability detection asks which of two highly similar code snippets is vulnerable andwhich ispatched.Existing detectors fail for three reasons:independent scoring causes label collapse on near-identical code, identical code bulk dilutes the few decisive lines, and knowledge retrieval often serves asalabel shortcut rather than directional evidence. We present Vul Delta, a difference-centric framework that formulates paired detection as joint role attribution. Vul Delta resolves these issues via one decision structure and two support-ing representations:a symmetric four-way hypothesis space for joint role attribution, a difference-centric profile (diff, bilateral behaviors, and shared context), and a two-layer knowledge graph for symmetric evidence retrieval. On the Prime Vul benchmark, Vul Delta achieves 84.60% pair accuracy: +12.9 pp over a single joint-prompt baseline (C1: 71.72%) and +64.4pp over retrieval-and debate-basedp
    
[^35]: 通过多语言代码图弥合Android故障定位中的视觉到代码鸿沟

    Bridging the Visual-to-Code Gap in Android Fault Localization via Polyglot Code Graphs

    [https://arxiv.org/abs/2612.23051](https://arxiv.org/abs/2612.23051)

    提出Raven框架，利用视觉-语言模型重建并重放UI交互序列，构建执行引导的多语言异构依赖图，通过迭代图引导分析实现Android功能性UI缺陷的根因定位。

    

    Android应用中的功能性UI缺陷难以定位，因为它们表现为不正确的GUI行为而非崩溃或异常，且其根本原因往往横跨UI交互、XML布局、Kotlin/Java代码、资源绑定和框架回调。我们提出了Raven，一个用于从问题报告中定位此类缺陷的框架。它利用视觉-语言模型从重现步骤、截图或视频中重建UI交互序列，并在Android模拟器上自适应地重放这些序列，从而将GUI层面的症状落实到运行时证据中。随后，Raven通过结合解析器导出的候选依赖、模拟器执行以及经过验证的LLM辅助的跨制品链接（涵盖UI操作、控件、XML布局、资源、Kotlin/Java代码、生成的绑定和生命周期回调），构建执行引导的多语言异构依赖图。最后，Raven执行迭代的图引导根因分析，

    arXiv:2612.23051v1 Announce Type: cross  Abstract: Functional UI bugs in Android apps are difficult to localize because they manifest as incorrect GUI behavior rather than crashes or exceptions, and their root causes often span UI interactions, XML layouts, Kotlin/Java code, resource bindings, and framework callbacks. We present Raven, a framework for localizing such bugs from issue reports. It uses a vision-language model to reconstruct UI interaction sequences from reproduction steps, screenshots, or videos, and adaptively replays them on an Android emulator to ground GUI-level symptoms in runtime evidence. It then builds an execution-guided Polyglot Heterogeneous Dependency Graph (HDG) by combining parser-derived candidate dependencies, emulator execution, and validated LLM-assisted cross-artifact links among UI actions, widgets, XML layouts, resources, Kotlin/Java code, generated bindings, and lifecycle callbacks. Finally, Raven performs iterative graph-guided root-cause analysis, 
    
[^36]: AME 和 PETRA：一种联邦工程数据编排与基于图纸的参数提取方法

    AME and PETRA: A Method for Federated Engineering Data Orchestration and Drawing-Based Parameter Extraction

    [https://arxiv.org/abs/2612.23045](https://arxiv.org/abs/2612.23045)

    本文提出了 AME 和 PETRA 两种方法：AME 将平台模块封装为模型上下文协议工具并借助命名空间与语义检索实现联邦工程数据的编排遍历，PETRA 则结合检测器提示与视觉-语言推理从工程图纸中提取参数，从而打通查询、缺口报告与文档任务之间的连接。

    

    工程任务可能需要来自多个结构化系统的信息以及源文档中记录的属性。本预印本介绍了 AME——一种用于遍历联邦工程记录的面向方法的架构，以及 PETRA——一种可由类型化的缺失信息报告调用的图纸提取服务。AME 将平台模块表示为模型上下文协议工具，并在模型侧选择之前，利用命名空间和语义检索来缩小工具候选范围。PETRA 将可选的检测器提示与视觉-语言推理相结合，同时保持原始页面图像对模型可用。本文重点关注设计与方法。一个合成的建筑交付演练展示了查询、类型化缺口报告和文档任务之间如何进行连接；选定的图纸示例展示了提取接口。无论是演练还是这些示例，均未确立端到端性能或字段级准确度。

    arXiv:2612.23045v1 Announce Type: cross  Abstract: Engineering tasks may require information from several structured systems as well as attributes found in source documents. This preprint describes AME, a method-oriented architecture for traversing federated engineering records, and PETRA, a drawing-extraction service that can be invoked from a typed report of missing information. AME represents platform modules as Model Context Protocol tools and uses namespace and semantic retrieval to narrow tool candidates before model-side selection. PETRA combines an optional detector hint with vision-language reasoning while keeping the original page image available to the model. The paper focuses on design and method. A synthetic building-handover walkthrough illustrates how a query, a typed gap report and a document task can be connected; selected drawing examples illustrate the extraction interface. Neither the walkthrough nor those examples establish end-to-end performance, field-level accur
    
[^37]: 超越编码智能体：在WhatsApp部署用于生产运维的LLM智能体

    Beyond Coding Agents: Deploying LLM Agents for Production Operations at WhatsApp

    [https://arxiv.org/abs/2612.21445](https://arxiv.org/abs/2612.21445)

    WhatsApp部署了名为WaOps的LLM运维智能体系统，可自动调查每月数千个基础设施告警并协助工程师完成日常运维任务，解决了运维智能体直接作用于真实生产系统且缺乏真值参照、因而比编码智能体更难部署的挑战。

    

    运维大规模在线服务成本高昂且高度依赖专业知识：故障会沿着服务依赖关系和跨区域级联传播，往往在远离其根源的地方显现，而诊断故障需要将指标、日志以及持续的代码与配置变更进行关联，这些信息散落在碎片化的各类工具中。将推理与工具调用交错进行的大语言模型（LLM）智能体非常适合这种迭代式、证据驱动的诊断工作。然而，尽管编码智能体已被广泛采用和研究，运维智能体的部署却更加困难：它们直接作用于真实的生产系统，且缺乏现成可用的真值参照。本文提出了WaOps——一个基于LLM的调查与运维系统，已部署于WhatsApp。WhatsApp通过一百多个分布式服务为超过三十亿用户提供服务，WaOps会在基础设施告警触发时进行自动调查，每月处理数千个告警，并协助工程师完成日常运维任务。

    arXiv:2612.21445v1 Announce Type: new  Abstract: Operating large-scale online services is costly and knowledge-intensive: failures cascade along service dependencies and across regions, often surfacing far from their cause, and diagnosing them requires correlating metrics, logs, and continuous code and configuration changes across fragmented tools. Large language model (LLM) agents that interleave reasoning with tool calls suit this iterative, evidence-driven diagnosis. Yet, although coding agents are widely adopted and studied, operations agents remain harder to deploy: they act on live production systems and lack readily available ground truth.   This paper presents WaOps, an LLM-based system for investigations and operations, deployed at WhatsApp, which serves more than three billion people through more than a hundred distributed services. WaOps investigates infrastructure alerts as they fire, handling thousands each month, and assists engineers with routine operational tasks. It ma
    
[^38]: 源代码是否存在，能否运行？机器人学领域的代码可用性与可复现性研究

    Is the Source Code There, and Does It Run? Availability and Reproducibility in Robotics

    [https://arxiv.org/abs/2612.13548](https://arxiv.org/abs/2612.13548)

    该研究首次在全领域尺度上量化了机器人学的代码可用性问题，筛查了2015-2026年ICRA、IROS两大会议及三本IEEE期刊共44,478篇论文，发现仅7.8%的论文声明代码可用（会议比例从约1%升至约20%，期刊明显滞后），并为其中92%的论文成功定位了代码仓库链接。

    

    机器人学论文越来越多地声称其源代码是可用的，但究竟有多少论文真正提供了代码链接、这些代码需要什么条件才能运行、以及它们如今是否仍能运行，这些问题尚未在整个领域的尺度上得到测量。我们筛查了 IEEE Xplore 数据库中 2015 年至 2026 年间发表在两大旗舰机器人会议 ICRA 和 IROS，以及三本 IEEE 期刊 RA-L、T-RO 和《机器人与自动化杂志》上的全部 44,478 篇论文。通过一个关键词流水线并对每个边界案例进行人工审核，我们发现了 3,471 篇论文（7.8%）在摘要中声明代码已经或将可用。这一比例从 2015 年的约 1% 增长到 2025 年 ICRA 和 IROS 论文的约 20%，而期刊的占比仍远低于会议。通过在摘要、项目网站、论文 PDF 及其 arXiv 版本中查找每个代码仓库，并在 GitHub 上进行搜索，我们为声称代码现已可用的 2,993 篇论文中的 92% 找到了链接，其中 84% 的链接来自作者本人。

    arXiv:2612.13548v1 Announce Type: cross  Abstract: Robotics papers increasingly say that their source code is available, but how many actually point to it, what that code needs in order to run, and whether it still runs, have not been measured at the scale of a whole field. We screened the IEEE Xplore records of all 44,478 papers published in the two flagship robotics conferences, ICRA and IROS, and three IEEE journals, RA-L, T-RO and the Robotics & Automation Magazine, from 2015 to 2026. A keyword pipeline with hand review of every borderline case found 3,471 papers (7.8%) whose abstract says code is, or will be, available. The share grew from about 1% in 2015 to about 20% of ICRA and IROS papers in 2025, while the journals stayed far lower. Looking for each repository in the abstract, on the project website, in the paper's PDF or its arXiv version, and by searching GitHub, we found a link for 92% of the 2,993 papers that say their code is available now, 84% from the authors themselve
    
[^39]: KernelArmor：为CUDA建立内存与线程安全的端到端智能体系统

    KernelArmor: End-to-End Agentic System for Establishing Memory and Thread Safety for CUDA

    [https://arxiv.org/abs/2611.18754](https://arxiv.org/abs/2611.18754)

    KernelArmor是一个将LLM生成注释与扩展SMT验证器相结合的智能体框架，能够在显式契约下为使用张量核心等高级特性的CUDA内核建立内存与线程安全保证，并在智能体优化循环中生成经验证的内核。

    

    经过优化的CUDA内核即使通过了测试，仍可能隐藏微妙的内存和并发错误。我们提出KernelArmor，这是一个智能体框架，它将LLM生成的注释与扩展的SMT验证器相结合，在显式契约下建立内存和线程安全保证。KernelArmor能够对使用高级CUDA特性的内核进行推理，例如张量核心、打包访问、warp同步、异步拷贝和库调用，并返回源代码级别的诊断信息以指导验证与修复。在包含1,370个生产级CUDA内核的740个实例中，它在78.6%的实例中报告了潜在错误，并为11.4%的实例建立了安全证明，在检测覆盖率上超越了所评估的最先进工具，识别出100%的cuCatch内存安全错误以及全部在范围内的cuHadron竞争条件。集成到智能体优化循环中后，KernelArmor在全部77个轨迹中生成了经过验证的内核，同时保留了99%的未（原文在此截断）

    arXiv:2611.18754v1 Announce Type: cross  Abstract: Optimized CUDA kernels can pass testing while retaining subtle memory and concurrency bugs. We present KernelArmor, an agentic framework that combines LLM-generated annotations with an extended SMT verifier to establish memory and thread safety under explicit contracts. KernelArmor can reason about kernels with advanced CUDA features, such as tensor cores, packed accesses, warp synchronization, asynchronous copies, and library calls, returning source-level diagnostics to guide verification and repair. Across 740 instances containing 1,370 production-grade CUDA kernels, it reports potential bugs in 78.6% of instances and establishes safety for 11.4%, outperforming the evaluated state-of-the-art tools in detection coverage, identifying 100% of cuCatch memory-safety bugs and all in-scope cuHadron races. Integrated into an agentic optimization loop, KernelArmor produces verified kernels in all 77 trajectories while retaining 99% of the unc
    
[^40]: 当AI智能体的评估者意见不一致时：基于tau2-bench的原生评分、LLM裁判与提交边界检查的实证研究

    When Evaluators of AI Agents Disagree: An Empirical Study of Native Scoring, LLM Judges, and Commit-Boundary Checks on tau2-bench

    [https://arxiv.org/abs/2611.14581](https://arxiv.org/abs/2611.14581)

    该论文通过在tau2-bench上进行2,160个回合的实证研究发现，LLM裁判与原生评分的判定一致率仅56.2%，且无法可靠识别智能体的违规写入，证明基准评分与LLM裁判评估在实践中不可互换。

    

    智能体工作流（即大语言模型（LLM）调用工具来读写数据）有两种评估方式：基准测试将最终状态与黄金标准答案进行比较；而已部署的服务没有黄金标准，由LLM裁判阅读对话记录并做出判断。实践中这两种方式被视为可互换的，本文则实测了它们是否真的可以互换。我们在tau2-bench的航空和零售领域运行了2,160个回合，并记录了每一次数据库写入。我们用四种方式对每个回合进行评分：针对黄金状态的原生评分、LLM裁判、提供政策文档后的LLM裁判，以及边界评估器——一种基于规则的最小化检查，用于比对轨迹中预期应发生的写入与实际发生的写入是否一致。此外，两名标注者独立地对120个回合进行了任务正确性、政策合规性和承诺正确性的标注。结果显示，LLM裁判在98.2%的情况下能重复其判定结果，但与原生评分的一致率仅为56.2%；在11个回合中，智能体执行了被禁止的写入……

    arXiv:2611.14581v1 Announce Type: cross  Abstract: Agentic workflows, in which a large language model (LLM) calls tools to read and write data, are evaluated in two ways. Benchmarks compare the final state against a gold answer. Deployed services have none; an LLM judge reads the transcript and decides. Practice treats the two as interchangeable. This paper measures whether they are.   We ran 2,160 episodes in tau2-bench's airline and retail domains and recorded every database write. We scored each episode four ways: native scoring against gold state, an LLM judge, that judge given the policy document, and the boundary evaluator, a minimal rule-based check of whether a write was expected against whether one occurred in the trace. Two annotators independently labeled 120 episodes for task correctness, policy compliance, and commitment correctness.   The judge repeated its verdict 98.2% of the time but agreed with native scoring on 56.2%. In 11 episodes the agent executed a forbidden wri
    
[^41]: PegasusAI Studio：面向科学工作流的可读性网络基础设施与可问责AI智能体

    PegasusAI Studio: Legible Cyberinfrastructure and Accountable AI Agents for Scientific Workflows

    [https://arxiv.org/abs/2611.13309](https://arxiv.org/abs/2611.13309)

    PegasusAI Studio通过设施知识库投射、工作流接口内省和遥测数据诊断，使AI编程智能体能够“读懂”共享网络基础设施，并在结合联邦认证与按用户权限的信任包络内安全地构建和运行科学工作流。

    

    AI编程智能体现在能够构建科学工作流，但在共享网络基础设施（CI）上运行这些工作流会带来代码生成本身无法解决的问题。智能体需要掌握工作流系统及其执行站点的最新知识，并能够访问分布式执行的运行时状态；而设施方则需要将每一个智能体操作归因到具体用户，并将其限制在该用户的权限范围内。我们提出了PegasusAI Studio，一个构建于Pegasus和HTCondor技术栈之上的AI辅助科学网关。Studio通过将一个由设施方维护的知识库投射到多种编程智能体的原生配置中、通过内省工作流接口与执行站点、以及通过将诊断建立在工作流和调度器遥测数据之上，使网络基础设施对智能体而言变得“可读”。智能体操作在一个信任包络内运行，该包络结合了联邦身份认证、按用户隔离的执行环境与调度器凭证、供应商中立的模型访问以及可观测性机制。

    arXiv:2611.13309v1 Announce Type: cross  Abstract: AI coding agents can now construct scientific workflows, but operating them on shared cyberinfrastructure (CI) raises problems that code generation does not solve. Agents need current knowledge of the workflow system and its execution sites and access to the runtime state of distributed executions, while facilities need to attribute every agent action to a user and bound it by that user's privileges. We present PegasusAI Studio, an AI-assisted science gateway built on the Pegasus and HTCondor stack. Studio makes CI legible to agents by projecting one facility-curated knowledge base into the native configuration of several coding agents, by introspecting workflow interfaces and execution sites, and by grounding diagnosis in workflow and scheduler telemetry. Agent actions operate within a trust envelope that combines federated authentication, per-user execution environments and scheduler credentials, provider-neutral model access, observ
    
[^42]: Path2Spec：基于大语言模型的路径感知规约生成方法

    Path2Spec: Path-Aware Specification Generation via Large Language Models

    [https://arxiv.org/abs/2609.33438](https://arxiv.org/abs/2609.33438)

    针对现有基于大语言模型的规约生成方法因将程序视为整体而导致规约逻辑不完整的问题，Path2Spec提出分治框架，通过识别执行路径、生成路径级规约并合并为整体规约，显著提升形式化规约的完整性与质量。

    

    形式化规约对于程序验证、理解和维护至关重要，但人工编写成本高昂且难以规模化。大语言模型（LLM）在自动化规约生成方面展现出潜力，然而现有方法存在质量问题。我们分析了一种最先进的方法，发现与人工编写的参考规约相比，至少34.6%成功通过验证的规约在逻辑上是不完整的，而这一局限性被基于验证的评估指标所忽视。造成这一问题的主要因素是现有方法将程序视为一个整体，从而生成了过于宽泛、粗粒度的约束。为解决这一问题，我们提出了Path2Spec，一个通过系统性基于路径的推理进行规约生成的分治框架。Path2Spec利用LLM识别执行路径、生成针对特定路径的规约，并将其合并为整体规约。对于复杂的程序……（原文摘要至此截断）

    arXiv:2609.33438v2 Announce Type: replace  Abstract: Formal specifications are critical for program verification, comprehension, and maintenance, but manually writing them is costly and difficult to scale. Large Language Models (LLMs) show promise for automated specification generation, yet existing methods suffer from quality issues. We analyze a state-of-the-art approach and find that at least 34.6% of successfully verified specifications are logically incomplete compared with human-written references, a limitation overlooked by verification-based metrics. A major contributing factor is that existing methods treat programs as a whole, resulting in overly general, coarse-grained constraints. To address this issue, we introduce Path2Spec, a divide-and-conquer framework for specification generation through systematic path-based reasoning. Path2Spec uses LLMs to identify execution paths, generate path-specific specifications, and merge them into an overall specification. For complex prog
    
[^43]: 使用编码代理构建研究软件目录：从黑客马拉松原型到公开部署

    Building a research-software catalog with a coding agent: from hackathon prototype to public deployment

    [https://arxiv.org/abs/2609.04711](https://arxiv.org/abs/2609.04711)

    本研究用编码代理在三天黑客马拉松中快速构建了研究软件目录，并揭示从原型到可靠公开部署需要大量额外工程以防范静默失败，同时将经验迁移到 MateriApps 检索代理的开发中。

    

    生成式人工智能与编码代理能够加速研究软件的开发，但同时也增加了对高效软件发现与维护的需求。我们在一场为期三天的黑客马拉松中开发了一个软件仓库目录，随后研究了使其适合公开部署所需的工程工作，包括对抗性审查、数据质量检查、浏览器级验证以及发布保障措施。接着，我们探讨了从该原型中汲取的经验教训能否迁移到一个规模大得多的人工策划门户，即为 MateriApps 正在开发的检索代理，它结合了人工策划的门户元数据、外部文档、向量搜索和本地语言模型生成。借助编码代理的实现非常迅速，但要实现可靠运行则需要大量额外的工程投入：最为关键的问题并非程序崩溃，而是那些产生看似合理却不完整结果的静默失败。

    arXiv:2609.04711v1 Announce Type: cross  Abstract: Generative AI and coding agents can accelerate research software development, but they also increase the need for efficient software discovery and maintenance. We developed a repository catalog during a three-day hackathon and subsequently examined the engineering required to make it suitable for public deployment, including adversarial review, data-quality checks, browser-level validation, and publication safeguards. We then explored whether the lessons learned from this prototype could be transferred to a much larger, human-curated portal, through a retrieval agent under development for MateriApps that combines curated portal metadata, external documentation, vector search, and local language-model generation. Implementation with coding agents was rapid, but achieving reliable operation required substantial additional engineering: the most consequential problems were not crashes but silent failures that produced plausible yet incompl
    
[^44]: 大型语言模型在生成形式化程序规范方面有多强大？

    How Powerful are LLMs in Generating Formal Program Specifications?

    [https://arxiv.org/abs/2608.13077](https://arxiv.org/abs/2608.13077)

    本文提出了Coins框架，通过实例化规范并生成具体证明义务来评估LLM生成形式化程序规范的质量，避免了传统方法中证明难度与规范质量混淆的问题。

    

    形式化验证提供了软件正确性的强有力保证，但其应用受到编写精确形式化规范高昂成本的限制。尽管近期大型语言模型（LLMs）在定理证明和已验证代码生成方面展现出强大能力，但它们生成程序规范的真实能力仍不明确。现有评估要么需要验证实现一致性，要么需要证明规范之间的语义等价性，这两者都极其困难，且可能将证明难度与规范质量混为一谈。为解决此问题，我们引入了Coins，一个基于Rocq的评估框架，通过在被评估的规范上实例化可信测试用例并生成具体证明义务来评估规范质量。这种设计符合形式推理的非对称性，其中成功的证明提供可靠证据，而证明失败则不然。

    arXiv:2608.13077v1 Announce Type: new  Abstract: Formal verification provides strong guarantees of software correctness, but its adoption is limited by the high cost of writing precise formal specifications. While recent large language models (LLMs) have shown strong capabilities in theorem proving and verified code generation, their true ability to generate program specifications remains unclear. Existing evaluations require either verifying implementation conformance or proving semantic equivalence between specifications, both of which are formidably difficult and may conflate proof difficulty with specification quality. To address this problem, we introduce Coins, a Rocq based evaluation framework that assesses specification quality by instantiating specifications under evaluation on trusted test cases and generating concrete proof obligations. This design aligns with the asymmetric nature of formal reasoning, where successful proofs provide reliable evidence while proof failures ar
    
[^45]: 增码是机器，删码是人类：测量与缓解大语言模型代码编辑中的删除回避行为

    To Add Is Machine, To Delete Is Human: Measuring and Mitigating Deletion Avoidance in LLM Code Editing

    [https://arxiv.org/abs/2607.28887](https://arxiv.org/abs/2607.28887)

    该论文揭示了大语言模型在代码编辑中普遍存在“删除回避”现象——即使能定位到应删除的代码，模型也常以守卫或回退等“Guard-and-Go”方式保留本应删除的代码，使补丁虽能通过测试却损害代码可维护性，并提出了相应的测量与缓解方法。

    

    大型语言模型越来越多地承担编写和修复生产代码的工作，然而越来越多的证据表明，它们通过测试的补丁可能会使代码库更难维护。我们研究了一个可能的成因：删除回避，即模型在执行预期编辑时系统性地倾向于保留本应删除的代码。在官方 SWE-bench Verified 排行榜上的五个领先模型中，即使在五个模型全部能解决的任务上，相对于开发者补丁的删除召回率最高也仅为 71.7%；模型在超过 92% 的参考删除（即开发者删除的行）中能定位到正确的文件，但在不到 52% 的情况下会精确删除对应的行。我们在估计约 29.0% 的通过补丁中识别出一种反复出现的模式——"Guard-and-Go"（先守卫后放行）：模型通过守卫或回退逻辑保留了开发者已删除的代码。补丁可以在不删除这些代码的情况下通过原始测试：当我们为 34 个 Verified 任务加装了在目标代码仍然存在时就会失败的测试后，解决率……

    arXiv:2607.28887v2 Announce Type: replace-cross  Abstract: Large language models increasingly write and repair production code, yet evidence is mounting that their test-passing patches may leave codebases harder to maintain. We examine one possible contributor: deletion avoidance, the systematic tendency to retain code that an intended edit requires removing. Across the five leading models on the official SWE-bench Verified leaderboard, deletion recall against the developer patch reaches at most 71.7% even on tasks all five solve, and models reach the right file for over 92% of reference deletions (lines removed by the developer) but cut the exact line in under 52% of cases. We identify a recurring pattern, Guard-and-Go, in an estimated 29.0% of passing patches: models retain developer-removed code behind guards or fallbacks. Patches can pass the original tests without removing this code: when we retrofit 34 Verified tasks with tests that fail if the targeted code remains, resolution a
    
[^46]: 从扁平日志到因果图：面向基于LLM的多智能体系统的分层故障归因

    From Flat Logs to Causal Graphs: Hierarchical Failure Attribution for LLM-based Multi-Agent Systems

    [https://arxiv.org/abs/2602.23701](https://arxiv.org/abs/2602.23701)

    提出CHIEF框架，将多智能体系统混乱的执行轨迹转化为结构化分层因果图，并结合oracle引导回溯与渐进式反事实筛选策略，精准区分故障的根本原因与传播症状。

    

    基于LLM驱动的多智能体系统（MAS）在复杂领域展现了卓越的能力，但存在固有的脆弱性和不透明的故障机制。现有的故障归因方法，无论是依赖直接提示、代价高昂的重放还是监督微调，通常将执行日志视为扁平序列。这种线性视角无法厘清多智能体系统中固有的复杂因果联系，导致可观测性弱、责任边界模糊。为应对这些挑战，我们提出了CHIEF——一个将混乱轨迹转化为结构化分层因果图的新型框架。该框架随后采用分层oracle引导的回溯方法，通过合成的虚拟oracle高效剪枝搜索空间。最后，它通过渐进式因果筛选策略实现反事实归因，以严格区分真正的根本原因与传播的症状。实验在Wh...

    arXiv:2602.23701v2 Announce Type: replace  Abstract: LLM-powered Multi-Agent Systems (MAS) have demonstrated remarkable capabilities in complex domains but suffer from inherent fragility and opaque failure mechanisms. Existing failure attribution methods, whether relying on direct prompting, costly replays, or supervised fine-tuning, typically treat execution logs as flat sequences. This linear perspective fails to disentangle the intricate causal links inherent to MAS, leading to weak observability and ambiguous responsibility boundaries. To address these challenges, we propose CHIEF, a novel framework that transforms chaotic trajectories into a structured hierarchical causal graph. It then employs hierarchical oracle-guided backtracking to efficiently prune the search space via sybthesized virtual oracles. Finally, it implements counterfactual attribution via a progressive causal screening strategy to rigorously distinguish true root causes from propagated symptoms. Experiments on Wh
    
[^47]: CovAgent：利用智能体AI与动态插桩克服移动应用覆盖率的30%魔咒

    CovAgent: Overcoming the 30% Curse of Mobile Application Coverage with Agentic AI and Dynamic Instrumentation

    [https://arxiv.org/abs/2601.21253](https://arxiv.org/abs/2601.21253)

    CovAgent通过智能体AI分析应用反编译的Smali代码和组件转换图，推理未满足的激活条件并借助动态插桩，突破了现有Android GUI测试工具难以超过30%的Activity覆盖率瓶颈。

    

    自动化GUI测试对于确保Android应用的质量和可靠性至关重要。然而，现有UI测试技术的有效性往往有限，尤其是在覆盖率方面。近期的研究（包括最先进的技术）在真实应用中难以实现超过30%的Activity覆盖率。这种覆盖率受限可归因于多种因素的结合，例如无法生成复杂的用户输入、无法满足关于设备配置和外部资源的激活条件，以及难以通过GUI直接访问的代码路径。为了克服这些限制，我们提出了CovAgent，一种新颖的基于智能体AI的方法，用于增强Android应用的UI测试。我们的与模糊测试器无关的框架包含一个AI智能体，该智能体检查应用反编译的Smali代码和组件转换图，并对应用代码逻辑中阻止（原文摘要在此处被截断）

    arXiv:2601.21253v2 Announce Type: replace  Abstract: Automated GUI testing is crucial for ensuring the quality and reliability of Android apps. However, the efficacy of existing UI testing techniques is often limited, especially in terms of coverage. Recent studies, including the state-of-the-art, struggle to achieve more than 30% activity coverage in real-world apps. This limited coverage can be attributed to a combination of factors such as failing to generate complex user inputs, unsatisfied activation conditions regarding device configurations and external resources, and hard-to-reach code paths that are not easily accessible through the GUI. To overcome these limitations, we propose CovAgent, a novel agentic AI-powered approach to enhance Android app UI testing. Our fuzzer-agnostic framework comprises an AI agent that inspects the app's decompiled Smali code and component transition graph, and reasons about unsatisfied activation conditions within the app code logic that prevent a
    
[^48]: PACE: 使用GPT-4进行云事件根本原因分析中的提示和增加以进行校准的置信度估计

    PACE: Prompting and Augmentation for Calibrated Confidence Estimation with GPT-4 in Cloud Incident Root Cause Analysis. (arXiv:2309.05833v1 [cs.CL])

    [http://arxiv.org/abs/2309.05833](http://arxiv.org/abs/2309.05833)

    本文提出了一种通过提示检索增强的大语言模型（LLM）来增强云事件根本原因分析工具中置信度估计的方法。

    

    近年来，IT行业向基于云的平台的转变强调了云事件根本原因分析的重要性，以确保服务的可靠性和维护客户信任。核心问题是有效确定根本原因，由于当代云基础设施的复杂性，这一任务变得具有挑战性。尽管出现了许多用于根本原因识别的基于AI的工具，但它们的适用性仍受到其输出质量不一致的限制。本文介绍了一种通过提示检索增强的大语言模型（LLM）来增强根本原因分析工具中置信度估计的方法。此方法分为两个阶段。首先，模型根据历史事件数据评估自身的置信度，考虑其对证据的评估强度。然后，模型审核由预测器生成的根本原因。然后，优化步骤将这些评估结合起来确定最终的置信度估计。

    In recent years, the transition to cloud-based platforms in the IT sector has emphasized the significance of cloud incident root cause analysis to ensure service reliability and maintain customer trust. Central to this process is the efficient determination of root causes, a task made challenging due to the complex nature of contemporary cloud infrastructures. Despite the proliferation of AI-driven tools for root cause identification, their applicability remains limited by the inconsistent quality of their outputs. This paper introduces a method for enhancing confidence estimation in root cause analysis tools by prompting retrieval-augmented large language models (LLMs). This approach operates in two phases. Initially, the model evaluates its confidence based on historical incident data, considering its assessment of the evidence strength. Subsequently, the model reviews the root cause generated by the predictor. An optimization step then combines these evaluations to determine the fin
    

