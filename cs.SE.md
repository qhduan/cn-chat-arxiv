# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Control Flow Trace Recording for Debugging, Testing, and Partial Verification (extended version)](https://arxiv.org/abs/2612.18879) | 该论文提出了一种在用户端记录源代码级、平台无关的控制流轨迹的方法，其运行时间开销适中、内存开销可忽略不计，并进一步探索了利用记录的轨迹引导符号执行，实现介于调试、测试和验证之间的新型分析。 |
| [^2] | [PyQuantumKit: Portable quantum programming across heterogeneous software stacks and hardware architectures](https://arxiv.org/abs/2612.18730) | PyQuantumKit是一个开源Python量子编程框架，通过平台中立的中间表示、统一执行接口和结果归一化机制，使量子程序无需修改代码即可在涵盖超导、光子、囚禁离子和中性原子架构的14个处理器上移植运行。 |
| [^3] | [ReachabilityBench: Diagnosing LLMs on Controlled Method-Reachability Tasks](https://arxiv.org/abs/2612.18450) | 该论文提出ReachabilityBench基准，利用可配置算法生成受控调用图来诊断大语言模型在Java方法可达性任务上的能力，发现模型判断可达性比生成有效调用轨迹更准确。 |
| [^4] | [Prototype Development and Initial Evaluation of an AST-Based Tool for Detecting the Year 2038 Problem](https://arxiv.org/abs/2612.18319) | 该论文开发了基于libclang AST分析的静态检测工具y2038detect，用于发现2038年问题相关的纪元溢出缺陷，在49个GitHub高星C项目中确认了74个真实缺陷，并揭示了time_t值未必表示日历时间是误报的主要来源。 |
| [^5] | [Behind the Fa\c{c}ade: Towards Automated Fingerprinting and Identification of TLS Server Libraries](https://arxiv.org/abs/2612.18289) | 提出了TLSident——一种基于规范引导测试的主动指纹识别技术，能够在不透明盒场景下自动识别服务器所使用的TLS库，从而帮助估计互联网上受TLS库漏洞影响的服务器数量。 |
| [^6] | [Beyond Performance: Evaluating LLM Explanations and Errors in CrowdRE Requirement Classification](https://arxiv.org/abs/2612.18255) | 本文超越单纯分类性能的评估视角，系统考察了四个开源大语言模型在七项CrowdRE领域分类任务中的解释质量与推理失败，填补了现有研究对错误分类根因和解释质量关注不足的空白。 |
| [^7] | [CyberPlayground: A Controllable Benchmark for Repository-Level Agentic Vulnerability Discovery](https://arxiv.org/abs/2612.18102) | CyberPlayground是一个包含178个审计任务、501个合成漏洞并覆盖90个真实开源项目的可控基准测试，它通过合成新型漏洞而非移植已知CVE来系统评估仓库级智能体漏洞发现能力，并深入揭示智能体为何发现某些漏洞而遗漏其他漏洞。 |
| [^8] | [Code$\times$KT: A Unified Framework for Programming Knowledge Tracing by Bridging Code Semantics and Collaborative Signals](https://arxiv.org/abs/2612.18091) | Code×KT提出统一框架，通过动态代码规整度量量化相邻代码提交间的语义距离，并结合大语言模型的代码语义编码能力与传统知识追踪的协同信号捕捉能力，实现更准确的编程知识追踪。 |
| [^9] | [Bridging Human Values and UX Metrics through Expert Perspectives](https://arxiv.org/abs/2612.18047) | 该研究通过文献综述识别出95个UX指标，并借助专家视角探索利用成熟的用户体验指标来量化衡量软件设计中对人类价值观的满足程度。 |
| [^10] | [From Technical Fit to Contributor Fit: A Human Factor-Aware Approach to Open-Source Software Project Recommendation](https://arxiv.org/abs/2612.17968) | 该论文提出了一种考虑人为因素的开源软件项目推荐方法，通过将贡献者的动机和团队动态偏好等人为因素融入现有的GHTRec推荐系统，弥补了仅依赖技术因素进行推荐的不足。 |
| [^11] | [LISPA: LLM-Informed Soft Prior for Full-Space Compiler Autotuning](https://arxiv.org/abs/2612.17810) | LISPA将LLM识别的影响力编译标志作为软先验而非硬剪枝约束，用于全空间编译器自动调优，避免了传统剪枝方法因错误排除区域或忽视标志间高阶交互而错失最优解的问题。 |
| [^12] | [Localized Uncertainty in LLM-Generated Code: Hidden-State Signals for Hallucination Detection](https://arxiv.org/abs/2612.17685) | CodeLUP通过在冻结LLM的隐藏状态上训练轻量级监督探针，实现对LLM生成代码中块级别幻觉的定位检测，并在无需目标标签的跨数据集迁移设置中显著优于免训练基线方法。 |
| [^13] | [A Formal Embedding for Assessing the Complexity of Model Consistency](https://arxiv.org/abs/2612.17678) | 本文提出将基于OCL的模型一致性约束通过定理证明器Isabelle/HOL形式化嵌入到高阶逻辑中，并分析由此产生的证明义务，以识别影响模型一致性验证复杂性的关键维度。 |
| [^14] | [ReFlex: Verifying Real-World Distributed Systems in Rust through Refinement](https://arxiv.org/abs/2612.17672) | ReFlex 提出了一种验证框架，通过基于语义效应和幽灵日志的推理方法，使经过批处理、流水线和异步 I/O 等性能优化的真实世界 Rust 分布式系统实现，能够在不镜像规范结构的前提下被证明精化其抽象规范。 |
| [^15] | [Decide Whether to Scan, Not Which Rules: A Cost Study of Selective Static Security Analysis and LLM Selectors in CI](https://arxiv.org/abs/2612.17523) | 该研究发现，在CI中决定“是否运行扫描”比选择“运行哪些规则”更能节省时间（87.1%对49.7%），因为近一半的扫描时间是无法通过规则选择消除的固定成本。 |
| [^16] | [Scaling Engineering Judgment at Roblox: Building Safe Autonomy into AI Code Review](https://arxiv.org/abs/2612.17494) | Roblox 构建了一个让各团队自定义标准和风险边界的 AI 代码审查平台，将工程判断力规模化应用于每次代码变更，已审查 40 多万个 PR，工程师采纳其 73% 的发现，并在护栏约束下自主合并超过 1.5 万个拉取请求。 |
| [^17] | [Pairing Quantum Algorithms with Hardware Platforms for Nonlinear Rotating Machinery](https://arxiv.org/abs/2612.17406) | 本文综述了求解非线性系统微分方程的量子算法最新进展与量子硬件技术发展，并针对非线性旋转机械的结构动力学仿真，探讨了如何将合适的量子算法与硬件平台进行配对。 |
| [^18] | [Trustworthiness of Coding Agents: A Software Development Lifecycle-Oriented Survey](https://arxiv.org/abs/2612.11858) | 该综述以软件开发生命周期为视角，系统梳理了344项研究，全面分析了LLM编码代理在需求、设计、实现、验证与迭代五个阶段中的安全性、隐私、真实性、公平性和鲁棒性等可信性问题及相应工程机制。 |
| [^19] | [HarnessArch: An Agentic Framework for Requirement-driven Architecture Design and Exploration](https://arxiv.org/abs/2612.09503) | HarnessArch是一个智能体框架，它能够将自然语言设计需求自动转化为具体硬件配置，通过结合检索的架构知识与对抗式审查来选择合适的架构家族和模拟器后端，并自动构建融合贝叶斯优化与LLM建议的DSE工作流程。 |
| [^20] | [Can Coding Agents Verify Their Own Diagnoses?](https://arxiv.org/abs/2612.09483) | 该研究测试编码智能体能否通过选择可区分候选补丁的可执行输入来验证自己的诊断，发现小模型自主选择区分性输入的能力有限，而预先提供区分性执行可显著提升补丁选择的验证成功率。 |
| [^21] | [What Would a Specification Have Caught? An Empirical Census of Degenerate-State Defects in a Quant Library](https://arxiv.org/abs/2612.08991) | 该论文通过对QuantLib量化金融库2016-2026年间1,821个已合并拉取请求的回顾性普查，发现偏差最小批次中约29.4%的真实行为影响类缺陷本可以被一份涵盖域完备性、参数退化一致性界限、模型无关界限和单调性的规约优先属性清单提前捕获。 |
| [^22] | [Requirements Nobody Wrote Down: Emergence in a Public-Sector ML Pipeline](https://arxiv.org/abs/2611.07951) | 通过对巴西政府数字参与平台ML流水线为期15个月的案例研究，本文揭示了公共部门机器学习系统的需求并非预先明确获取，而是主要从实验过程中涌现，且大多数需求从未被正式记录。 |
| [^23] | [How Do Small Coding Agents Use Code Graphs and Embeddings?](https://arxiv.org/abs/2610.33958) | 研究发现，代码图与嵌入搜索等结构化工具对小型编码智能体的帮助最大——在 1.7B-4B 参数规模可带来 17-21 个百分点的定位准确率提升，但收益随模型规模增大而递减，从而修正了“工具可以补足模型对仓库结构理解”的普遍假设。 |
| [^24] | [CompProv Produces Machine Readable Graphs Encoding Microscopic Algebraic Provenance for Reproducible Computation](https://arxiv.org/abs/2610.01203) | CompProv 是一个基于 Java 的面向审计的溯源框架，通过高精度数值包装对象在单个代数运算的原子级捕获血缘关系，生成可序列化的计算溯源图谱（CPG），从而保障计算结果的可复现性与可审计性。 |
| [^25] | [Theorem-Proving Agent over Abstract Syntax Tree](https://arxiv.org/abs/2607.16372) | 该论文提出将 LLM 证明智能体从源文本层面迁移到抽象语法树（AST）上，让模型以 JSON 形式生成 Minilang 的 AST 表示，从而同时降低 token 消耗与 API 成本，并使因太新而未被纳入训练语料的 Minilang 证明语言得以应用。 |
| [^26] | [Neuro-Symbolic Loop Invariant Synthesis with Local Open-Weight Language Models](https://arxiv.org/abs/2606.16886) | 该论文提出VerIbmc流水线，优先使用符号枚举和ESBMC验证器、仅在必要时调用本地部署的开源权重语言模型，并将LLM生成的候选不变量分解为可通过k-归纳验证的原子项再重组检查充分性，解决了隐私敏感场景下循环不变量合成只能依赖云端专有模型的局限。 |
| [^27] | [TranslateAnything Kit: Any-to-Any Repository Code Translation via Documentation as Intermediate Representation](https://arxiv.org/abs/2605.14634) | 提出以文档作为中间表示（DOC-IR）的TAK框架，将仓库级理解与代码生成分离，使跨语言仓库代码翻译在GPT-6.1-SOL上的平均分数提升5倍。 |
| [^28] | [Evaluating LLM-Based Test Generation Under Atomic Code Changes](https://arxiv.org/abs/2603.23443) | 该论文提出了一个完全自动化、变异驱动的评估框架，通过区分语义保持变更与语义改变变更两类原子代码变更，在24,459个程序变体上系统评估了十个大语言模型生成测试对代码演化的可靠性与适应性。 |
| [^29] | [SBOM.EXE: Countering Dynamic Code Injection based on Software Bill of Materials in Java](https://arxiv.org/abs/2407.00246) | 该论文提出SBOM.exe系统，基于应用完整软件供应链构建类白名单，在运行时主动检测并阻止Java应用中动态加载的恶意代码注入，弥补了传统构建时安全验证的不足。 |

# 详细

[^1]: 用于调试、测试和部分验证的控制流轨迹记录（扩展版本）

    Control Flow Trace Recording for Debugging, Testing, and Partial Verification (extended version)

    [https://arxiv.org/abs/2612.18879](https://arxiv.org/abs/2612.18879)

    该论文提出了一种在用户端记录源代码级、平台无关的控制流轨迹的方法，其运行时间开销适中、内存开销可忽略不计，并进一步探索了利用记录的轨迹引导符号执行，实现介于调试、测试和验证之间的新型分析。

    

    控制流轨迹记录是一种在不存储内存状态的情况下记录程序运行控制流的技术。它比内存轨迹记录更高效，并且不会因输入数据泄露而产生隐私问题。因此，它在软件行业中被用于生成自动错误报告。然而，目前最先进的技术产生的是机器级和平台相关的轨迹。我们的第一个贡献是一种在用户端记录源代码级控制流轨迹的方法。在我们的评估中，轨迹记录具有适度的运行时间开销和可忽略不计的内存开销，这使其可以在交互式场景中使用。我们的第二个贡献是探索由记录轨迹引导的符号执行，用于实现调试、测试和验证之间的新型分析。

    arXiv:2612.18879v1 Announce Type: new  Abstract: Control flow trace recording is a technique for recording the control flow of a program run without storing memory states. It is more efficient than memory trace recording and does not suffer from privacy issues due to leaked input data. Accordingly, it is used in the software industry to produce automatic bug reports. However, the current state of art produces machine-level and platform dependent traces. Our first contribution is an approach to record source-level control flow traces on the user's side. In our evaluation, trace recording has a modest run time overhead and a negligible memory overhead which makes it usable in interactive scenarios. Our second contribution is the exploration of symbolic execution guided by the recorded traces for novel kinds of analyses between debugging, testing, and verification.
    
[^2]: PyQuantumKit：跨异构软件栈与硬件架构的可移植量子编程

    PyQuantumKit: Portable quantum programming across heterogeneous software stacks and hardware architectures

    [https://arxiv.org/abs/2612.18730](https://arxiv.org/abs/2612.18730)

    PyQuantumKit是一个开源Python量子编程框架，通过平台中立的中间表示、统一执行接口和结果归一化机制，使量子程序无需修改代码即可在涵盖超导、光子、囚禁离子和中性原子架构的14个处理器上移植运行。

    

    跨平台量子计算既需要可移植的电路构建，也需要对测量结果的一致解释。我们提出了PyQuantumKit，这是一个开源Python框架，它结合了平台中立的中间表示、可扩展的后端适配器、高级量子数据类型以及统一的执行接口。该框架还支持符号与数值相结合的电路验证，并通过协议标记的结果归一化机制来调和比特顺序差异以及云端量子处理器数据格式的不一致。我们使用精确的代数检验和五个代表性工作负载对该框架进行评估：GHZ态制备、量子核估计、横向场伊辛模型的Trotter演化、包含物质的Z₂格点规范理论以及量子整数表示。整个评估过程无需修改任何代码，即在14个处理器上执行，这些处理器涵盖了超导、光子、囚禁离子和中性原子等架构。

    arXiv:2612.18730v1 Announce Type: cross  Abstract: Cross-platform quantum computing requires both portable circuit construction and consistent interpretation of measurement outcomes. We present PyQuantumKit, an open-source Python framework that combines a platform-neutral intermediate representation, extensible backend adapters, high-level quantum data types and a unified execution interface. It also supports symbolic and numerical circuit verification, and protocol-tagged result normalization reconciles differences in bit order and cloud quantum processors's data formats. We evaluate the framework using exact algebraic checks and five representative workloads: GHZ-state preparation, quantum-kernel estimation, transverse-field Ising model Trotter evolution, $\mathbb{Z}_2$ lattice gauge theory with matter and quantum integers representation. The evaluation were executed without code modification on 14 processors spanning superconducting, photonic, trapped-ion and neutral-atom architectu
    
[^3]: ReachabilityBench：在受控的方法可达性任务上诊断大语言模型

    ReachabilityBench: Diagnosing LLMs on Controlled Method-Reachability Tasks

    [https://arxiv.org/abs/2612.18450](https://arxiv.org/abs/2612.18450)

    该论文提出ReachabilityBench基准，利用可配置算法生成受控调用图来诊断大语言模型在Java方法可达性任务上的能力，发现模型判断可达性比生成有效调用轨迹更准确。

    

    大语言模型已被用于各种软件工程任务。现有基准主要依据模型答案的正确性来评估这些模型，然而这种评估方式几乎无法提供关于模型为何给出正确或错误答案的信息。在本文中，我们提出了ReachabilityBench，一个用于研究Java程序中方法可达性的基准。该基准包含1,232个Java类和46,656道方法可达性问题。我们使用可配置的生成算法产生的调用图来构建Java程序，该算法可以控制程序的结构，以及用于评估那些决定方法调用条件的取值。我们同时考察可达性答案的正确性和模型所报告调用轨迹的有效性。我们的结果表明，模型在回答可达性问题时的准确率高于生成有效轨迹时的准确率。我们发现模型在……（原文摘要在此处截断）

    arXiv:2612.18450v1 Announce Type: new  Abstract: Large language models have been used for a variety of software engineering tasks. Existing benchmarks assess these models mostly based on the correctness of their answers.  However, such an assessment provides little information about why models produce correct or incorrect answers. In this paper, we present ReachabilityBench, a benchmark for investigating method reachability in Java programs. The benchmark consists of 1,232 Java classes and 46,656 method-reachability questions.  We construct the Java programs from call graphs produced by a configurable generation algorithm. The algorithm controls the structure of the programs, as well as the values used to evaluate conditions that govern method calls. We consider both the correctness of reachability answers and the validity of reported traces. Our results show that models achieve higher accuracy in answering reachability questions than in generating valid traces. We find that models str
    
[^4]: 基于AST的2038年问题检测工具的原型开发与初步评估

    Prototype Development and Initial Evaluation of an AST-Based Tool for Detecting the Year 2038 Problem

    [https://arxiv.org/abs/2612.18319](https://arxiv.org/abs/2612.18319)

    该论文开发了基于libclang AST分析的静态检测工具y2038detect，用于发现2038年问题相关的纪元溢出缺陷，在49个GitHub高星C项目中确认了74个真实缺陷，并揭示了time_t值未必表示日历时间是误报的主要来源。

    

    2038年问题是指带符号32位time_t类型在2038年1月19日发生的溢出。即使将time_t扩展为64位，由向更窄类型赋值或日历边界检查引起的缺陷仍然存在。在将此类缺陷建模为纪元溢出缺陷的前期工作基础上，我们开发了y2038detect，这是一个静态分析工具，利用基于libclang的AST分析来检测EOD中可通过跟踪time_t类型机械化判定的部分，并人工审查了来自GitHub上49个高星标C项目的全部400条检测结果。我们确认了74个可在代码中修复的真实缺陷，但也发现time_t值并不总是表示日历时间：与日历无关的值（如随机种子和配置值）是误报的主要来源。默认模式下的整体精确率约为35%，但当该值本身是日历时间时，精确率可达约62%。

    arXiv:2612.18319v1 Announce Type: new  Abstract: The Year 2038 problem is the overflow of the signed 32-bit time_t type on January 19, 2038. Even after time_t is widened to 64 bits, defects caused by assignments to narrower types or by calendar-boundary checks remain. Building on prior work that models such defects as the Epoch Overflow Defect (EOD), we developed y2038detect, a static analysis tool that uses libclang-based AST analysis to detect the part of EOD that can be decided mechanically by tracking the time_t type, and manually reviewed all 400 detections from 49 highly starred C projects on GitHub. We confirmed 74 true defects that can be addressed in the code, but also found that a time_t value does not always represent a calendar time: values unrelated to the calendar, such as random seeds and configuration values, were the main cause of false positives. Precision in the default mode is about 35% overall, but reaches about 62% when the value is a calendar time itself, whereas
    
[^5]: 幕后探秘：迈向TLS服务器库的自动化指纹识别与鉴定

    Behind the Fa\c{c}ade: Towards Automated Fingerprinting and Identification of TLS Server Libraries

    [https://arxiv.org/abs/2612.18289](https://arxiv.org/abs/2612.18289)

    提出了TLSident——一种基于规范引导测试的主动指纹识别技术，能够在不透明盒场景下自动识别服务器所使用的TLS库，从而帮助估计互联网上受TLS库漏洞影响的服务器数量。

    

    传输层安全协议（TLS）是确保互联网通信安全的主要协议。虽然该协议存在众多漏洞，但其中大部分问题是由TLS库实现中的缺陷引起的。然而，由于TLS库在互联网上的分布情况未知，估计受影响服务器的数量面临很大挑战。现有的TLS指纹识别研究主要面向应用程序指纹识别，这对估计TLS服务器库的流行程度帮助甚微。为改善这一状况，我们提出了TLSident，一种主动指纹识别技术，旨在不透明盒（opaque box）场景下识别驱动服务器应用程序的TLS库。在规范引导测试方法的支持下，TLSident通过比较各种配置和版本的TLS库的行为，推导出稳定的指纹特征。它实现了较高的精确度……

    arXiv:2612.18289v1 Announce Type: cross  Abstract: Transport Layer Security (TLS) is the predominant protocol for ensuring the security of Internet communications. While numerous vulnerabilities are associated with the protocol, the majority of issues is caused by flaws in the implementation of TLS libraries. However, due to the unknown distribution of TLS libraries across the Internet, estimating the number of affected servers is challenging. Existing research in the area of TLS fingerprinting is directed towards application fingerprinting which provides little benefit in estimating TLS server library popularity. To improve the situation, we propose TLSident, an active fingerprinting technique aimed at identifying TLS libraries powering server applications in an opaque box scenario. Backed by methods from specification-guided testing, TLSident derives stable fingerprinting features by comparing the behavior of various configurations and versions of TLS libraries. It achieves a precisi
    
[^6]: 超越性能：评估众包需求工程需求分类中大语言模型的解释与错误

    Beyond Performance: Evaluating LLM Explanations and Errors in CrowdRE Requirement Classification

    [https://arxiv.org/abs/2612.18255](https://arxiv.org/abs/2612.18255)

    本文超越单纯分类性能的评估视角，系统考察了四个开源大语言模型在七项CrowdRE领域分类任务中的解释质量与推理失败，填补了现有研究对错误分类根因和解释质量关注不足的空白。

    

    众包需求工程利用数字平台从多样化的利益相关者处收集需求，但由此产生的异构且非结构化的数据使人工分类既费力又容易出错。尽管大语言模型在需求分类中已展现出潜力，但现有研究主要聚焦于分类性能，对解释质量以及错误分类背后的推理失败关注有限。为填补这一空白，我们通过联合考察分类性能、类别可分性、解释质量和推理失败，系统评估了基于大语言模型的 CrowdRE 领域分类。我们使用三种提示策略，在七项分类任务上评估了四个开源大语言模型，这些任务包括采用高F1（HF1）与低F1（LF1）类别组合的二元、三元和四元任务，以及涵盖全部五个领域的五元任务。分类性能采用宏平均进行测量……（原文摘要至此截断）

    arXiv:2612.18255v1 Announce Type: new  Abstract: CrowdRE leverages digital platforms to collect requirements from diverse stakeholders, but the resulting heterogeneous and unstructured data make manual classification labor-intensive and prone to errors. Although LLMs have shown promise in requirements classification, existing studies have primarily focused on classification performance, with limited attention to explanation quality and the reasoning failures underlying misclassifications. To address this gap, we systematically evaluate LLM-based CrowdRE sector classification by jointly examining classification performance, class separability, explanation quality, and reasoning failures. We evaluate four open-source LLMs using three prompting strategies across seven classification tasks, comprising Binary, Tertiary, and Quaternary tasks with high-F1 (HF1) and low-F1 (LF1) class combinations, and a Quinary task covering all five sectors. Classification performance is measured using Macro
    
[^7]: CyberPlayground：一个用于仓库级智能体漏洞发现的可控基准测试

    CyberPlayground: A Controllable Benchmark for Repository-Level Agentic Vulnerability Discovery

    [https://arxiv.org/abs/2612.18102](https://arxiv.org/abs/2612.18102)

    CyberPlayground是一个包含178个审计任务、501个合成漏洞并覆盖90个真实开源项目的可控基准测试，它通过合成新型漏洞而非移植已知CVE来系统评估仓库级智能体漏洞发现能力，并深入揭示智能体为何发现某些漏洞而遗漏其他漏洞。

    

    LLM智能体正越来越多地被用于审计软件仓库，然而对智能体漏洞发现进行基准测试受到其数据来源的限制：基于已知CVE的评估存在预训练数据污染的风险，而现有的合成语料库往往缺乏真实性。更根本的是，由于设计僵化且只关注结果评估，以往的基准测试大多只能揭示哪些模型发现了更多漏洞，而对于审计智能体为什么能发现某些漏洞却遗漏了另一些漏洞，所能提供的洞察十分有限。我们提出了CyberPlayground，这是一个可控、真实且具有挑战性的基准测试，用于系统性地评估仓库级的智能体漏洞发现能力。CyberPlayground包含178个审计任务和501个合成漏洞，覆盖90个真实的开源项目。不同于移植已知CVE的做法（这种方式受限于其有限的可移植性和固定的模式），CyberPlayground合成新型漏洞，从局部缺陷到项目级（摘要在此处被截断）

    arXiv:2612.18102v1 Announce Type: cross  Abstract: LLM agents are increasingly used to audit software repositories, yet benchmarking agentic vulnerability discovery is limited by its data sources: evaluations on known CVEs risk pre-training contamination, and existing synthetic corpora often lack realism. More fundamentally, with inflexible designs and outcome-only evaluation, prior benchmarks mostly reveal which models find more vulnerabilities, while providing limited insight into why auditing agents find some and miss others. We introduce CyberPlayground, a controllable, realistic, and challenging benchmark to systematically evaluate repository-level agentic vulnerability discovery. CyberPlayground comprises 178 audit tasks and 501 synthesized vulnerabilities across 90 real-world open-source projects. Rather than transplanting known CVEs, which is constrained by their limited portability and fixed patterns, CyberPlayground synthesizes novel vulnerabilities, from local flaws to proje
    
[^8]: Code×KT：一种通过连接代码语义与协同信号实现编程知识追踪的统一框架

    Code$\times$KT: A Unified Framework for Programming Knowledge Tracing by Bridging Code Semantics and Collaborative Signals

    [https://arxiv.org/abs/2612.18091](https://arxiv.org/abs/2612.18091)

    Code×KT提出统一框架，通过动态代码规整度量量化相邻代码提交间的语义距离，并结合大语言模型的代码语义编码能力与传统知识追踪的协同信号捕捉能力，实现更准确的编程知识追踪。

    

    编程知识追踪旨在基于学生历史代码提交轨迹预测其在给定编程题目上的表现。近年来，PKT研究引入大语言模型来提取代码的语义信息并理解学生的行为模式。然而，这些方法往往忽视了迭代提交中的显式改进过程，也未能有效融合通过ID嵌入学习到的隐式协同行为信号。为弥补这一空白，我们提出了Code×KT，一个统一框架，它协同结合了大语言模型在编码代码语义信息方面的优势与传统知识追踪方法在捕捉协同信号方面的能力。具体而言，我们首先提出动态代码规整度量来量化相邻代码提交之间的语义距离。接着，基于该度量，开发了一个词元重加权模块以放大有意义的语义变化。

    arXiv:2612.18091v1 Announce Type: new  Abstract: Programming Knowledge Tracing (PKT) aims to predict students' performance for given programming questions based on their historical code submission trajectories. Recently, PKT studies have incorporated Large Language Models (LLMs) for extracting code's semantic information and understanding students' behavioral patterns. However, these methods often overlook the explicit refinement in iterative submissions and fail to effectively fuse implicit collaborative behavioral signals learned by ID embeddings. To bridge this gap, we propose Code$\times$KT, a unified framework that synergistically combines the strengths of LLMs in encoding Code semantic information and conventional KT methods in capturing collaborative signals. Specifically, we first propose a Dynamic Code Warping (DCW) metric to quantify semantic distance between adjacent code submissions. Next, building on this metric, a token reweighting module is developed to amplify meaningfu
    
[^9]: 通过专家视角连接人类价值观与用户体验指标

    Bridging Human Values and UX Metrics through Expert Perspectives

    [https://arxiv.org/abs/2612.18047](https://arxiv.org/abs/2612.18047)

    该研究通过文献综述识别出95个UX指标，并借助专家视角探索利用成熟的用户体验指标来量化衡量软件设计中对人类价值观的满足程度。

    

    [动机] 软件管理着日常生活，通过消息传递、服务或医疗诊断软件影响着用户。软件交互数量的增加带来了对高质量软件的期望，使得用户接受度变得日益重要。[问题] 将用户的价值观与系统设计对齐可以提高接受度。然而，目前仍缺乏一种量化价值观被满足程度的方法。此外，尚不清楚哪些设计选择会在使用过程中塑造用户对价值观的感知。当代研究表明，从业者使用用户体验（UX）方法来整合人类价值观。人类价值观与用户体验都旨在满足用户的需求，因此成熟的UX指标或许可以反映人类价值观的感知。由于术语存在重叠（例如“刺激”、“有用性”），这一点对UX指标而言可能尤其成立。[结果] 我们进行了一项文献综述，识别出95个用于……的指标（原文在此处截断）。

    arXiv:2612.18047v1 Announce Type: new  Abstract: [Motivation] Software governs everyday life, affecting users through messaging, service, or medical diagnostic software. The increased volume of software interactions creates expectations for high-quality software, making user acceptance increasingly important. [Problem] Aligning users' values with system design can increase acceptance. However, an approach to quantify the degree to which values are addressed is still needed. Additionally, it remains unclear which design choices shape users' perceptions of values during usage. Contemporary research revealed that practitioners integrate human values using User Experience (UX) methods. Human values and UX both aim to satisfy users' needs. Established UX metrics could therefore indicate human value perception. This may be especially true for UX metrics because of overlapping terminology (e.g., Stimulation, Helpfulness). [Results] We conducted a literature review identifying 95 metrics for m
    
[^10]: 从技术匹配到贡献者匹配：一种考虑人为因素的开源软件项目推荐方法

    From Technical Fit to Contributor Fit: A Human Factor-Aware Approach to Open-Source Software Project Recommendation

    [https://arxiv.org/abs/2612.17968](https://arxiv.org/abs/2612.17968)

    该论文提出了一种考虑人为因素的开源软件项目推荐方法，通过将贡献者的动机和团队动态偏好等人为因素融入现有的GHTRec推荐系统，弥补了仅依赖技术因素进行推荐的不足。

    

    寻找合适的开源软件（OSS）项目是一项挑战，因为可用仓库的数量持续增长。现有的OSS项目推荐系统主要依赖贡献者的历史活动和仓库特征来识别合适的项目。然而，仅考虑技术方面可能无法全面捕捉影响贡献者项目选择决策的各类因素。因此，我们提出了一种考虑人为因素的OSS项目推荐方法，将贡献者的动机和偏好的团队动态与技术因素相结合。在现有的GHTRec推荐方法的基础上，我们引入了一个基于我们此前对OSS从业者实证研究的人为因素兼容性模块。我们将人为因素操作化为从GitHub特征（如元数据、文档和提交历史）中提取的可衡量的仓库特征。我们对……

    arXiv:2612.17968v1 Announce Type: new  Abstract: Finding suitable open-source software (OSS) projects is challenging as the number of available repositories continues to grow. Existing OSS project recommendation systems primarily rely on contributors' historical activities and repository characteristics to identify suitable projects. However, considering technical aspects alone may not fully capture the range of factors influencing contributors' project selection decisions. Hence, we propose a human factor-aware OSS project recommendation approach that incorporates contributors' motivations and preferred team dynamics alongside technical factors. Building on the existing GHTRec recommendation approach, we introduce a human factor compatibility module informed by our previous empirical studies of OSS practitioners. We operationalise human factors as measurable repository characteristics extracted from GitHub features such as metadata, documentation, and commit histories. We evaluated th
    
[^11]: LISPA：面向全空间编译器自动调优的LLM信息软先验框架

    LISPA: LLM-Informed Soft Prior for Full-Space Compiler Autotuning

    [https://arxiv.org/abs/2612.17810](https://arxiv.org/abs/2612.17810)

    LISPA将LLM识别的影响力编译标志作为软先验而非硬剪枝约束，用于全空间编译器自动调优，避免了传统剪枝方法因错误排除区域或忽视标志间高阶交互而错失最优解的问题。

    

    现代编译器提供数百个优化标志（flags）用于调整编译后程序的运行时性能，这使得人工识别高性能优化序列变得不可行。随着标志数量的增长，由于搜索空间呈指数级扩大，现有的编译器自动调优方法越来越难以应对。大多数现有方法遵循“先剪枝后探索”的范式，将影响力标志的知识作为硬约束，在优化之前先缩减搜索空间。然而，这种剪枝方式十分脆弱：不准确的标志识别可能排除有前景的搜索区域，而缩减子空间的搜索可能错过涉及那些单独看起来不重要的标志之间的高阶交互。我们提出了LISPA，一个由大语言模型（LLM）信息驱动的软先验框架，用于全空间编译器自动调优。LISPA不再将优化限制在缩减后的子空间中，而是将影响力标志知识视为软先验：它将早期探索引导向……（原文摘要在此处截断）

    arXiv:2612.17810v1 Announce Type: new  Abstract: Modern compilers expose hundreds of optimization flags to tune the runtime performance of compiled programs, making manual identification of high-performing optimization sequences infeasible. As the number of flags grows, existing compiler autotuning methods increasingly struggle due to the exponential growth of the search space. Most existing approaches follow a prune-then-explore paradigm, where impactful-flag knowledge is used as a hard constraint to reduce the search space before optimization. However, such pruning is brittle: inaccurate flag identification can exclude promising regions, and reduced-subspace search can miss high-order interactions involving flags that appear individually unimportant. We propose LISPA, an LLM-informed soft-prior framework for full-space compiler autotuning. Instead of restricting optimization to a reduced subspace, LISPA treats impactful-flag knowledge as a soft prior: it guides early exploration towa
    
[^12]: LLM生成代码中的局部化不确定性：用于幻觉检测的隐藏状态信号

    Localized Uncertainty in LLM-Generated Code: Hidden-State Signals for Hallucination Detection

    [https://arxiv.org/abs/2612.17685](https://arxiv.org/abs/2612.17685)

    CodeLUP通过在冻结LLM的隐藏状态上训练轻量级监督探针，实现对LLM生成代码中块级别幻觉的定位检测，并在无需目标标签的跨数据集迁移设置中显著优于免训练基线方法。

    

    响应级别的不确定性可以标记基础模型生成的不可靠代码，但评估代码质量还需要定位出错误的区域。我们通过评估分步解决方案中对齐的描述-代码块，研究块级别的幻觉检测。CodeLUP在冻结的大型语言模型（LLM）的隐藏状态上训练轻量级监督探针，并将其与免训练基线进行比较。我们的主要证据来自目标域迁移：在源域分布内（ID）测试分区上根据精确率-召回率曲线下面积（AUPR）选择的配置被不加修改地应用于每个目标域，且不使用目标标签进行选择。在三个报告的Python跨数据集迁移方向中，CodeLUP在16个案例中的12个（75.0%）取得了所比较方法中最高的目标AUPR。在非推理骨干模型上，它在12个案例中的11个（91.7%）做到这一点，相比…的中位数相对提升为34.7%。

    arXiv:2612.17685v1 Announce Type: cross  Abstract: Response-level uncertainty can flag unreliable code generated by foundation models, but assessing code quality also requires locating faulty regions. We study block-level hallucination detection by assessing aligned description--code blocks in step-wise solutions. CodeLUP trains lightweight supervised probes on hidden states from frozen large language models (LLMs) and compares them with training-free baselines. Our primary evidence comes from target-domain transfer: configurations selected by area under the precision--recall curve (AUPR) on the source-domain in-distribution (ID) test partition are applied unchanged to each target, without using target labels for selection. Across three reported Python cross-dataset directions, CodeLUP achieves the highest target AUPR among the methods compared in 12 of 16 cases (75.0%). On non-reasoning backbones, it does so in 11 of 12 cases (91.7%), with a median relative improvement of 34.7% over t
    
[^13]: 用于评估模型一致性的形式化嵌入方法

    A Formal Embedding for Assessing the Complexity of Model Consistency

    [https://arxiv.org/abs/2612.17678](https://arxiv.org/abs/2612.17678)

    本文提出将基于OCL的模型一致性约束通过定理证明器Isabelle/HOL形式化嵌入到高阶逻辑中，并分析由此产生的证明义务，以识别影响模型一致性验证复杂性的关键维度。

    

    建模与模型驱动过程通过抽象来应对日益增长的系统复杂性。由于联邦模型描述的是同一系统的相互重叠的方面，部分信息会被共享，从而引入冗余。维护这些信息的一致性对于确保系统表示的连贯性至关重要。在安全关键领域，此类一致性要求通常需要形式化验证以提供强正确性保证。然而，验证工作量不仅受模型本身的影响，还受一致性规范的结构和表达能力的影响。在本文中，我们从形式化的角度考察一致性的复杂性。我们使用通用定理证明器 Isabelle/HOL 将基于 OCL 的一致性约束嵌入到高阶逻辑中，并分析由此产生的证明义务。通过识别影响验证工作量的关键维度，我们旨在……（摘要原文在此处截断）

    arXiv:2612.17678v1 Announce Type: new  Abstract: Modeling and model-driven processes offer abstraction to cope with the increasing complexity of systems. Since federated models describe overlapping aspects of the same system, some information is shared, introducing redundancy. Maintaining consistency of such information is crucial to ensure a coherent system representation. In safety-critical domains, such consistency requirements often require formal verification to ensure strong correctness guarantees. However, the verification effort is influenced not only by the models themselves, but also by the structure and expressiveness of the consistency specifications. In this article, we examine the complexity of consistency from a formal perspective. We embed OCL-based consistency constraints into higher-order logic using the generic theorem prover Isabelle/HOL and analyze the resulting proof obligations. By identifying key dimensions that influence the verification effort, we aim to under
    
[^14]: ReFlex：通过精化方法验证 Rust 编写的真实世界分布式系统

    ReFlex: Verifying Real-World Distributed Systems in Rust through Refinement

    [https://arxiv.org/abs/2612.17672](https://arxiv.org/abs/2612.17672)

    ReFlex 提出了一种验证框架，通过基于语义效应和幽灵日志的推理方法，使经过批处理、流水线和异步 I/O 等性能优化的真实世界 Rust 分布式系统实现，能够在不镜像规范结构的前提下被证明精化其抽象规范。

    

    状态机精化是形式化验证分布式系统的经典方法。现有的基于精化的验证技术通常要求被验证的实现紧密镜像其规范的结构。然而，真实世界的系统常常打破这种对应关系：诸如批处理、流水线和异步 I/O 等性能优化可能将一个规范动作分散到代码中的多个步骤，或将多个动作合并为一个步骤，使得精化关系难以建立。我们提出了 ReFlex，一个用于证明经过优化的分布式系统实现精化其抽象规范的验证框架，无需强制任何一方镜像另一方的结构。ReFlex 基于实现的语义效应进行推理，使用规范层面的幽灵日志来记录状态更新和消息，即使不同动作的效应是不完整且相互交错的。

    arXiv:2612.17672v1 Announce Type: cross  Abstract: State machine refinement is a classic approach to formally verifying distributed systems. Existing refinement-based verification techniques typically require implementations under verification to closely mirror the structure of their specifications. Real-world systems, however, routinely break this correspondence: performance optimizations such as batching, pipelining, and asynchronous I/O can spread one specification action across multiple steps in the code or combine multiple actions into one step, making refinement difficult to establish.   We present ReFlex, a verification framework for proving that optimized distributed system implementations refine their abstract specifications, without forcing either to mirror the other's structure. ReFlex reasons over an implementation's semantic effects, using a specificational ghost log to record state updates and messages even when the effects of different actions are incomplete and interlea
    
[^15]: 决定是否扫描，而非选择哪些规则：CI中选择性静态安全分析与LLM选择器的成本研究

    Decide Whether to Scan, Not Which Rules: A Cost Study of Selective Static Security Analysis and LLM Selectors in CI

    [https://arxiv.org/abs/2612.17523](https://arxiv.org/abs/2612.17523)

    该研究发现，在CI中决定“是否运行扫描”比选择“运行哪些规则”更能节省时间（87.1%对49.7%），因为近一半的扫描时间是无法通过规则选择消除的固定成本。

    

    静态应用安全测试（SAST）工具通常被集成到持续集成（CI）流水线中，并在每次提交时运行所有规则。将执行限制为与特定更改相关的规则可以节省时间；然而，选择规则本身的开销与被跳过的规则本可捕获的问题的代价却很少被一起评估。我们在一项初步研究中对两者进行了测量，该研究涵盖在CI规模硬件上111个Java项目的1,087个快照中的249项安全检查（139条Semgrep规则和110条CodeQL查询）。完整扫描的中位时长为每次提交1.8分钟，其中47.5%的时间是规则选择无法消除的固定成本。一个理想的无成本选择器，若仅运行对更改文件产生警告的规则，可通过规则选择将扫描时间减少49.7%；而通过决定是否运行每个工具，则可减少87.1%。我们对四个商用大语言模型（LLM）和开源模型进行了基准测试……

    arXiv:2612.17523v1 Announce Type: new  Abstract: Static application security testing (SAST) tools are typically integrated into continuous integration (CI) pipelines and run all rules on every commit. Limiting execution to rules relevant to a specific change can save time; however, the cost of selecting the rules and the cost of what a skipped rule would have caught are rarely evaluated together. We measured both in an initial study of 249 security checks (139 Semgrep rules and 110 CodeQL queries) across 1,087 snapshots of 111 Java projects on CI-sized hardware. The median duration for a full scan was 1.8 minutes per commit, with 47.5% of that time representing a fixed cost that rule selection cannot eliminate. An ideal, cost-free selector that runs only the rules that generate warnings on changed files would reduce scan time by 49.7% through rule selection, but by 87.1% by deciding whether to run each tool at all. We benchmarked four commercial large language models (LLMs), open model
    
[^16]: 在 Roblox 规模化工程判断力：将安全自主性融入 AI 代码审查

    Scaling Engineering Judgment at Roblox: Building Safe Autonomy into AI Code Review

    [https://arxiv.org/abs/2612.17494](https://arxiv.org/abs/2612.17494)

    Roblox 构建了一个让各团队自定义标准和风险边界的 AI 代码审查平台，将工程判断力规模化应用于每次代码变更，已审查 40 多万个 PR，工程师采纳其 73% 的发现，并在护栏约束下自主合并超过 1.5 万个拉取请求。

    

    AI 编程代理正在使软件的编写成本大幅降低、速度显著提升，从而将工程瓶颈从“生成变更”转变为“判断哪些变更值得信任”。这一挑战在 Roblox 的规模下尤为突出——每一次变更都会部署到一个服务 1.38 亿日活跃用户和数百万创作者、且每日处理超过 18 万亿条消息的实时平台上。为应对这一挑战，我们将 AI 代码审查代理构建为一个平台，让每个团队都能定义自己的标准和风险边界，从而将他们的工程判断力扩展到每一个拉取请求上。自部署以来，该系统已审查了超过 40 万个拉取请求，涉及超过 3.5 亿行代码，目前在数千个代码仓库中每周执行超过 3 万次审查。工程师对其 73% 的审查发现采取了行动，其 91% 的“无问题”结论经受住了验证，并且在工程师定义的护栏约束下，它已自主合并了超过 1.5 万个拉取请求。

    arXiv:2612.17494v1 Announce Type: cross  Abstract: AI coding agents are making software dramatically cheaper and faster to write, shifting the engineering bottleneck from generating changes to knowing which ones to trust. That challenge is especially acute at Roblox's scale, where every change ships toward a live platform serving 138 million daily active users, millions of creators, and infrastructure moving over 18 trillion messages a day.   To meet that challenge, we built our AI code review agent as a platform that lets every team encode its own standards and risk boundaries, scaling their engineering judgment to every pull request. It has since reviewed more than 400,000 pull requests spanning more than 350 million lines of code, and it now performs over 30,000 reviews every week across thousands of repositories. Engineers act on 73% of its findings, 91% of its clean sign-offs hold up, and it has autonomously landed more than 15,000 pull requests under engineer-defined guardrails. 
    
[^17]: 面向非线性旋转机械的量子算法与硬件平台配对研究

    Pairing Quantum Algorithms with Hardware Platforms for Nonlinear Rotating Machinery

    [https://arxiv.org/abs/2612.17406](https://arxiv.org/abs/2612.17406)

    本文综述了求解非线性系统微分方程的量子算法最新进展与量子硬件技术发展，并针对非线性旋转机械的结构动力学仿真，探讨了如何将合适的量子算法与硬件平台进行配对。

    

    在经典物理与工程领域，尤其是结构动力学中，非线性微分方程支配着大量问题，这些问题通常需要高性能的先进计算平台来解决。随着经典计算基础设施逐渐逼近原子尺度，过去十年间提升计算能力的技术发展已显著放缓。这一转变可能预示着摩尔定律的终结，而量子计算正成为加速非线性工程仿真的候选新范式。在本研究工作中，我们考察了量子算法在求解结构动力学中控制非线性微分方程方面的适用性及其当前面临的挑战。我们概述了用于求解非线性系统的量子算法的最新进展，以及量子硬件技术的发展成果。此外，我们还识别了量子算法与硬件平台之间潜在的配对方案。

    arXiv:2612.17406v1 Announce Type: cross  Abstract: In classical physics and engineering, structural dynamics in particular, nonlinear differential equations tend to govern a wide range of problems that typically require highperformance state of the art computing platforms. With the classical computing infrastructure approaching the atomic scale, technological development towards increased computing power has slowed considerably over the past decade. This transition potentially demonstrates an end to Moore's law, with quantum computing emerging as a candidate paradigm for accelerating nonlinear engineering simulations. In this research work, we examine the applicability of quantum algorithms in tandem with current challenges to the governing nonlinear differential equations in structural dynamics. We present an overview of recent progress in quantum algorithms for nonlinear systems solving as well as advancements in quantum hardware technologies. Furthermore, we identify potential pairi
    
[^18]: 编码代理的可信性：一项面向软件开发生命周期的综述

    Trustworthiness of Coding Agents: A Software Development Lifecycle-Oriented Survey

    [https://arxiv.org/abs/2612.11858](https://arxiv.org/abs/2612.11858)

    该综述以软件开发生命周期为视角，系统梳理了344项研究，全面分析了LLM编码代理在需求、设计、实现、验证与迭代五个阶段中的安全性、隐私、真实性、公平性和鲁棒性等可信性问题及相应工程机制。

    

    基于大语言模型（LLM）的编码代理通过与代码仓库、工具和执行环境的交互来承担软件开发任务。其可信性既关乎所产生的软件，也关乎生成该软件的开发过程本身。然而，现有的综述对可信性问题、工程机制和支持性证据在各项软件开发活动中如何相互关联关注有限。为填补这一空白，我们综合分析了344项原始研究，涵盖五类软件开发活动：需求与意图、设计与架构、实现、验证与测试，以及回顾与迭代。在每项活动中，我们考察了安全性、隐私、真实性、公平性、鲁棒性以及归入“其他”类别的额外关注点。基于该分类体系，我们提取并归纳了用于建立或评估可信性的各类机制，并量化了它们在各环节中的分布。

    arXiv:2612.11858v1 Announce Type: new  Abstract: Large language model (LLM)-based coding agents undertake software-development tasks through interactions with repositories, tools, and execution environments. Their trustworthiness concerns both the resulting software and the development process that produces it. Existing surveys, however, give limited attention to how trustworthiness concerns, engineering mechanisms, and supporting evidence relate across software-development activities. To address this gap, we synthesize 344 primary studies across five software-development activities: requirement and intent, design and architecture, implementation, verification and testing, and retrospect and iteration. Within each activity, we examine safety, privacy, truthfulness, fairness, robustness, and the additional concerns grouped under Others. Building on this classification, we extract and group the mechanisms used to establish or assess trustworthiness and quantify their distribution across 
    
[^19]: HarnessArch：一个面向需求驱动的架构设计与探索的智能体框架

    HarnessArch: An Agentic Framework for Requirement-driven Architecture Design and Exploration

    [https://arxiv.org/abs/2612.09503](https://arxiv.org/abs/2612.09503)

    HarnessArch是一个智能体框架，它能够将自然语言设计需求自动转化为具体硬件配置，通过结合检索的架构知识与对抗式审查来选择合适的架构家族和模拟器后端，并自动构建融合贝叶斯优化与LLM建议的DSE工作流程。

    

    架构设计空间探索（DSE）通常假设专家已经通过其模拟器选定了一种架构并定义了搜索问题。将这些专家决策自动化仍然具有挑战性：直接使用大语言模型（LLM）生成难以在相互竞争的架构家族之间进行路由选择，也难以构建特定于模拟器的DSE工作流程。我们提出了HarnessArch，一个能够将自然语言设计需求转化为具体硬件配置的框架。它将检索到的架构知识与对抗式审查相结合，以识别合适的架构家族及其模拟器后端，然后构建相应的DSE工作流程，并利用执行反馈来完善代码和修正不合适的选择。所生成的工作流程将贝叶斯优化与由需求和搜索历史所引导的LLM建议相结合，以指导代价高昂的评估。实验在三个LLM上……

    arXiv:2612.09503v1 Announce Type: cross  Abstract: Architecture design space exploration (DSE) typically assumes that experts have already selected an architecture through its simulator and defined the search problem. Automating these expert decisions remains challenging: direct generation with large language models (LLMs) struggles with routing among competing architecture families and constructing simulator-specific DSE workflows. We present HarnessArch, a framework that translates natural-language design requirements into concrete hardware configurations. It combines retrieved architectural knowledge with adversarial review to identify suitable architecture families and their simulator backends, then constructs their DSE workflows using execution feedback to refine code and revise unsuitable selections. The resulting workflows integrate Bayesian optimization with LLM proposals informed by the requirements and search history to guide costly evaluations. Experiments across three LLMs 
    
[^20]: 编码智能体能否验证自己的诊断？

    Can Coding Agents Verify Their Own Diagnoses?

    [https://arxiv.org/abs/2612.09483](https://arxiv.org/abs/2612.09483)

    该研究测试编码智能体能否通过选择可区分候选补丁的可执行输入来验证自己的诊断，发现小模型自主选择区分性输入的能力有限，而预先提供区分性执行可显著提升补丁选择的验证成功率。

    

    编码智能体可以为测试失败提出一个看似合理的解释，却仍然选择一个违反预期行为的补丁。我们测试了智能体是否能够检查自身的诊断，方法是选择一个能够区分两个候选编辑的可执行输入。在一项针对来自12个镜像系列的24个合成任务的配对探索性研究中，四种审查条件在每个任务和模型上共享一个临时诊断。对于Qwen3-1.7B和Qwen3.5-9B两个模型，模型自主选择的执行分别验证了15/24和23/24的补丁选择，与匹配的非区分性执行效果相当。两个模型检查点在11/24的任务上选择了区分性输入，其中9B检查点最初在全部24个任务上都选择了已验证的补丁。预先选定的区分性执行则分别产生了18/24和24/24的已验证选择。两个历史Python仓库案例说明了这些比较方法如何扩展到有界补丁生成任务。

    arXiv:2612.09483v1 Announce Type: cross  Abstract: A coding agent can propose a plausible explanation for a test failure and still favor a patch that violates the intended behavior. We test whether an agent can check its own diagnosis by selecting an executable input that distinguishes two candidate edits. In a paired exploratory study of 24 synthetic tasks from 12 mirrored families, four review conditions share one provisional diagnosis per task and model. For Qwen3-1.7B and Qwen3.5-9B, model-selected execution verifies 15/24 and 23/24 patch choices, respectively, equal to matched non-distinguishing execution. Both checkpoints select distinguishing inputs on 11/24 tasks, including the 9B checkpoint, which initially selects the verified patch on all 24 tasks. Preselected distinguishing execution yields 18/24 and 24/24 verified choices, respectively. Two historical Python repository cases illustrate how these comparisons extend to bounded patch generation. The results motivate measuring
    
[^21]: 规约本可以捕获什么？对一个量化金融库中退化状态缺陷的实证普查

    What Would a Specification Have Caught? An Empirical Census of Degenerate-State Defects in a Quant Library

    [https://arxiv.org/abs/2612.08991](https://arxiv.org/abs/2612.08991)

    该论文通过对QuantLib量化金融库2016-2026年间1,821个已合并拉取请求的回顾性普查，发现偏差最小批次中约29.4%的真实行为影响类缺陷本可以被一份涵盖域完备性、参数退化一致性界限、模型无关界限和单调性的规约优先属性清单提前捕获。

    

    量化金融库通常在通用状态下用参考值测试定价代码，这会系统性地遗漏退化输入。我们探究一份规约优先的属性清单（域完备性、参数退化下的一致性界限、与模型无关的界限、单调性）本可以标记出多少历史缺陷。通过对QuantLib已合并拉取请求（2016-2026年；采集时共1,821个合并请求）的回顾性普查，共分类出274个真实影响行为的缺陷修复。在偏差最小的种子批次中，29.4%（37/126；95%置信区间22-38%）的缺陷属于规约级属性可标记的类型（在完整性审计添加四行之前为27.9%，34/122；若排除普查标记为内存缺陷的行，则为25.7%，29/113）；合并所有批次后得到53.6%，但这仅是上限，因为其中三个批次过度采样了边界形状的缺陷。第二次按检测方法对290个缺陷进行分类（使用同一模型的两次LLM评估会话，κ = 0.784）发现……（原文摘要在此处截断）

    arXiv:2612.08991v1 Announce Type: cross  Abstract: Quant libraries test pricing code against reference values on generic states, which systematically misses degenerate inputs. We ask how many historical defects a specification-first property list (domain totality, consistency limits under parameter degeneration, model-free bounds, monotonicity) would have flagged. A retrospective census of the merged pull requests of QuantLib (2016-2026; 1,821 merged at harvest) classifies 274 real behavior-affecting bug fixes. In the least-biased seed batch, 29.4% (37/126; 95% CI 22-38%) are of a kind a specification-level property flags (27.9%, 34/122, before a completeness audit added four rows; 25.7%, 29/113, if the rows the census labels as memory defects are excluded); pooled batches give 53.6%, an upper bound only, since three batches oversample boundary-shaped defects. A second classification of 290 defects by detection method (two LLM rater sessions of one model, $\kappa = 0.784$) finds that i
    
[^22]: 无人记录的需求：公共部门机器学习流水线中的需求涌现

    Requirements Nobody Wrote Down: Emergence in a Public-Sector ML Pipeline

    [https://arxiv.org/abs/2611.07951](https://arxiv.org/abs/2611.07951)

    通过对巴西政府数字参与平台ML流水线为期15个月的案例研究，本文揭示了公共部门机器学习系统的需求并非预先明确获取，而是主要从实验过程中涌现，且大多数需求从未被正式记录。

    

    政府日益使用机器学习（ML）来处理超出其分析能力的数据量，然而对于ML实验走向实际运行过程中需求如何产生和演化，人们知之甚少。面向ML的需求工程通常假设需求可以预先获取；然而在公共部门，需求往往以模糊的形式到来，利益相关者使用不同的专业语言，而什么才算“好”的结果事先并不知晓。我们报告了一项为期15个月的案例研究，研究对象是巴西国家数字参与平台（该平台拥有超过60,000条公民提案）的主题分类流水线，通过对43个项目工件与六位项目参与者访谈进行三角验证。研究发现：制度性需求以宽泛目标的形式出现，虽获认可但缺乏资源支持，重建的95项需求和标准中仅有40%曾被正式化；该流水线的关键需求主要从实验中涌现。

    arXiv:2611.07951v1 Announce Type: new  Abstract: Governments increasingly use machine learning (ML) to handle data volumes beyond their analytical capacity, yet little is known about how requirements arise and evolve as an ML experiment moves toward operational use. Requirements Engineering (RE) for ML often assumes that requirements can be elicited upfront; in the public sector, however, demands arrive vague, stakeholders speak different professional languages, and what counts as a ``good'' result is unknown in advance. We report a 15-month case study of a thematic classification pipeline for Brazil's national digital participation platform, which holds over 60,000 citizen proposals, triangulating 43 project artifacts with interviews of six project participants. Institutional demands arrived as broad goals, endorsed but not sponsored, and only 40\% of the 95 reconstructed requirements and criteria were ever formalized. The pipeline's key requirements emerged largely from experiments, 
    
[^23]: 小型编码智能体如何使用代码图与嵌入？

    How Do Small Coding Agents Use Code Graphs and Embeddings?

    [https://arxiv.org/abs/2610.33958](https://arxiv.org/abs/2610.33958)

    研究发现，代码图与嵌入搜索等结构化工具对小型编码智能体的帮助最大——在 1.7B-4B 参数规模可带来 17-21 个百分点的定位准确率提升，但收益随模型规模增大而递减，从而修正了“工具可以补足模型对仓库结构理解”的普遍假设。

    

    编码智能体被赋予嵌入搜索和代码图工具，其前提假设是：仓库的结构信息是模型本身所缺乏、需要由工具来提供的。我们在 SWE-bench Verified 上使用小型开源权重模型检验这一前提，并依据一项配套论文所定义和验证的确定性跳数深度（即从议题中提及的代码到黄金补丁所修改代码之间的最短代码图路径）对任务进行分层。首先，我们在深度均衡的 160 个任务子集以及全部 500 个任务上，对定位智能体的工具集进行消融实验（仅 grep；+嵌入搜索；+图工具；全部），共涉及十个模型（六个规模从 0.6B 到 32B 的 Qwen3，每个规模五种解码方式，一个 FP8 对照，以及三个 Gemma 4 规模；共计 7.9 万个回合）。结构化工具使 Qwen3-8B 和 Gemma 4 E4B 的仅 grep 准确率翻倍；其增益在 1.7B-4B 规模达到 17-21 个百分点的峰值，而在 32B 时降至 4-5 个百分点（参数量每翻倍，几率比为 0.77-0.82）。从 8B 起，该增益中约有一半来自 t……（原文摘要在此处截断）

    arXiv:2610.33958v1 Announce Type: cross  Abstract: Coding agents are given embedding search and code-graph tools on the premise that a repository's structure is something the model lacks and the tool supplies. We test that premise on SWE-bench Verified with small open-weight models, stratifying tasks by a deterministic hop depth (the shortest code-graph path from code the issue mentions to code the gold patch changes) that a companion paper defines and validates. First, we ablate a localization agent's tool set (grep only; +embedding search; +graph tools; all) on a depth-balanced 160-task split and on all 500 tasks for ten models (six Qwen3 sizes from 0.6B to 32B with five decodings each, an FP8 control, three Gemma 4 sizes; 79k episodes). Structured tools double grep-only accuracy for Qwen3-8B and Gemma 4 E4B; their gain peaks at 17-21 points at 1.7-4B and falls to 4-5 points at 32B (odds ratio 0.77-0.82 per doubling of parameters). From 8B up, about half of that gain is the form of t
    
[^24]: CompProv 生成机器可读图谱以编码微观代数溯源，实现可复现计算

    CompProv Produces Machine Readable Graphs Encoding Microscopic Algebraic Provenance for Reproducible Computation

    [https://arxiv.org/abs/2610.01203](https://arxiv.org/abs/2610.01203)

    CompProv 是一个基于 Java 的面向审计的溯源框架，通过高精度数值包装对象在单个代数运算的原子级捕获血缘关系，生成可序列化的计算溯源图谱（CPG），从而保障计算结果的可复现性与可审计性。

    

    科学研究与金融建模中计算结果的可靠性日益依赖于可验证的可追溯性，而不仅仅是对所报告输出的信任。现有的溯源系统以文件、数据集或流水线阶段为粒度运行，未能记录连接算法输入与输出的内部代数变换序列；一个舍入误差、一次未记录的替换或一个缺失的中间值都可能传播到最终结果且无可恢复的痕迹。本工作提出 CompProv，这是一个基于 Java、面向审计的溯源框架，它通过将数值封装在高精度包装对象中，在单个代数运算的原子级层面捕获数据血缘，生成可序列化的计算溯源图谱（Calculation Provenance Graph, CPG），该图谱作为自包含的持久化制品保存，而非被丢弃的副产品。该框架通过三个异构案例进行评估。

    arXiv:2610.01203v1 Announce Type: new  Abstract: The reliability of computational results in scientific research and financial modeling increasingly depends on verifiable traceability, not merely on trust in a reported output. Existing provenance systems operate at the granularity of files, datasets, or pipeline stages, leaving the internal sequence of algebraic transformations connecting an algorithm's inputs to its outputs unrecorded; a rounding error, an undocumented substitution, or a missing intermediate value can propagate to a final result with no recoverable trace. This work presents CompProv, a Java-based, audit-oriented provenance framework that captures lineage at the atomic level of individual algebraic operations by encapsulating numerical values in high-precision wrapper objects, producing a serializable Calculation Provenance Graph (CPG) that persists as a self-contained artifact rather than a discarded byproduct. The framework is evaluated through three heterogeneous ca
    
[^25]: 基于抽象语法树的定理证明智能体

    Theorem-Proving Agent over Abstract Syntax Tree

    [https://arxiv.org/abs/2607.16372](https://arxiv.org/abs/2607.16372)

    该论文提出将 LLM 证明智能体从源文本层面迁移到抽象语法树（AST）上，让模型以 JSON 形式生成 Minilang 的 AST 表示，从而同时降低 token 消耗与 API 成本，并使因太新而未被纳入训练语料的 Minilang 证明语言得以应用。

    

    交互式定理证明（ITP）是程序验证与形式化数学的基础，但其大量的手动工作限制了可扩展性。基于大语言模型（LLM）的证明智能体有望减轻这一负担，但其高昂的 token 消耗与 API 成本仍是主要障碍。我们将这一成本追溯到一个共同的根源：现有智能体运行在序列化的具体语法之上，以源文本形式输出证明，并通过单独的基于行号的查询来恢复证明状态，导致每次编辑都会使后续行号偏移，迫使其反复重新定位错误与状态。这种对具体语法的依赖同样阻碍了 Minilang 的采用——Minilang 是一种新近提出的证明语言，在基于 LLM 的证明任务上达到了最先进水平，但因其太新而未进入 LLM 的训练语料库。我们通过将智能体从源文本提升到抽象语法树（AST）上来同时解决这两个问题：模型以 JSON 表示形式提供 Minilang 的 AST——这对支持工具调用的 LLM 而言是原生友好的——并以此驱动证明器……

    arXiv:2607.16372v2 Announce Type: replace-cross  Abstract: Interactive theorem proving (ITP) underpins program verification and formalized mathematics, but its manual effort limits scalability. LLM-based proof agents promise to ease this effort, but their heavy token consumption and API cost remain a major obstacle. We trace this cost to a shared root: current agents operate on serialized concrete syntax, emitting proofs as source text and recovering proof states through separate, line-number-based queries, so every edit shifts later lines and forces repeated relocation of errors and states. This same dependence on concrete syntax also blocks adoption of Minilang, a recent proof language that reaches SOTA on LLM-based proving but is too new for LLMs' training corpora. We address both problems by lifting the agent off source text and onto the abstract syntax tree (AST): the model supplies proofs as JSON representations of Minilang's AST -- native to tool-calling LLMs -- and drives the p
    
[^26]: 基于本地开源权重语言模型的神经符号循环不变量合成

    Neuro-Symbolic Loop Invariant Synthesis with Local Open-Weight Language Models

    [https://arxiv.org/abs/2606.16886](https://arxiv.org/abs/2606.16886)

    该论文提出VerIbmc流水线，优先使用符号枚举和ESBMC验证器、仅在必要时调用本地部署的开源权重语言模型，并将LLM生成的候选不变量分解为可通过k-归纳验证的原子项再重组检查充分性，解决了隐私敏感场景下循环不变量合成只能依赖云端专有模型的局限。

    

    证明含有无界循环的程序的正确性通常需要循环不变量，而循环不变量的合成是形式化验证中的核心瓶颈。当前最先进的神经符号工具（LaM4Inv、Clause2Inv、LORIS）主要是基于专有云端模型设计和评估的，且仅接受单循环标量程序，而隐私敏感的部署场景需要能够本地运行的模型。我们提出了VerIbmc，一个将符号不变量合成与本地部署的开源权重模型以及ESBMC验证器相结合的流水线。ESBMC和确定性的符号枚举首先运行，只有当它们无法解决问题时才调用大语言模型（LLM）。LLM生成的候选不变量被分解为原子项，ESBMC通过k-归纳法证明这些原子项是归纳的，随后将其重新组合的合取式再单独检查其充分性。在五个开源权重模型、四种策略、五个基准测试家族的评估中，每个配置运行三次，四种策略中最佳的（摘要在此处被截断）

    arXiv:2606.16886v2 Announce Type: replace  Abstract: Proving the correctness of programs with unbounded loops often requires loop invariants, whose synthesis is a central bottleneck in formal verification. The state-of-the-art neuro-symbolic tools (LaM4Inv, Clause2Inv, LORIS) were designed and evaluated mainly with proprietary cloud models and accept only single-loop scalar programs, while privacy-sensitive deployment needs models that run locally. We present VerIbmc, a pipeline that pairs symbolic invariant synthesis with locally deployed open-weight models and the ESBMC verifier. ESBMC and a deterministic symbolic enumeration run first, and the LLM is invoked only on what they cannot close. LLM candidates are decomposed into atoms that ESBMC certifies as inductive by $k$-induction, and their recombined conjunction is checked separately for adequacy. Across five open-weight models, four strategies, and five benchmark families, each configuration run three times, the best of the four s
    
[^27]: TranslateAnything Kit：以文档作为中间表示实现任意到任意的仓库代码翻译

    TranslateAnything Kit: Any-to-Any Repository Code Translation via Documentation as Intermediate Representation

    [https://arxiv.org/abs/2605.14634](https://arxiv.org/abs/2605.14634)

    提出以文档作为中间表示（DOC-IR）的TAK框架，将仓库级理解与代码生成分离，使跨语言仓库代码翻译在GPT-6.1-SOL上的平均分数提升5倍。

    

    将整个代码仓库迁移到新的编程语言需要跨文件的理解能力以及符合目标语言习惯的设计。而独立的编码智能体通常只在一个不断扩展的上下文中直接进行翻译，往往原样照搬源语言的习惯用法、破坏接口或过早停止。正如编译器使用中间表示来将分析与代码生成分离一样，我们提出“文档作为中间表示”（DOC-IR），以将仓库理解与代码编写解耦。我们推出了TranslateAnything Kit（TAK），这是一个基于DOC-IR构建的与编程语言无关的框架，它不修改模型权重或智能体运行时。该框架提取层次化的模块文档，并将其编译成目标架构计划，从而支持并行的逐模块实现，并通过只读测试预言机进行验证。在SWE-REFACTOR-BENCH（七项跨语言重写任务）上，TAK将GPT-6.1-SOL的平均分数从12.86提升至64.29（5.0倍），并将61.43……（摘要原文在此处被截断）

    arXiv:2605.14634v4 Announce Type: replace  Abstract: Migrating an entire repository to a new programming language demands cross-file comprehension and idiomatic target design. Standalone coding agents instead translate directly in one expanding context, often copying source idioms verbatim, breaking interfaces, or stopping early. Just as compilers use an intermediate representation to separate analysis from code generation, we propose Documentation as Intermediate Representation (DOC-IR) to decouple repository understanding from coding. We introduce TranslateAnything Kit (TAK), a language-agnostic framework built on DOC-IR that does not modify model weights or agent runtimes. It extracts hierarchical module documentation and compiles it into a target architecture plan, enabling parallel per-module implementation verified against a read-only test oracle. On SWE-REFACTOR-BENCH (seven cross-language rewrites), TAK raises mean scores from 12.86 to 64.29 (5.0x) on GPT-6.1-SOL and from 61.43
    
[^28]: 原子代码变更下基于大语言模型测试生成的评估

    Evaluating LLM-Based Test Generation Under Atomic Code Changes

    [https://arxiv.org/abs/2603.23443](https://arxiv.org/abs/2603.23443)

    该论文提出了一个完全自动化、变异驱动的评估框架，通过区分语义保持变更与语义改变变更两类原子代码变更，在24,459个程序变体上系统评估了十个大语言模型生成测试对代码演化的可靠性与适应性。

    

    大语言模型（LLM）正越来越多地被用于测试生成。以往的评估主要考察模型能否为单个代码快照生成可通过且高覆盖率的测试。而在实践中，代码会随着逻辑、结构、标识符和文档的变更不断演化。这就引出了一个可靠性问题：LLM 生成的测试能在多大程度上忠实地反映功能性与非功能性变更？我们提出了一个完全自动化、基于变异的框架来衡量这些影响。我们对种子程序施加两类受控变更：语义保持变更（SPC），即在不改变功能的情况下改变代码的表面形式，测试本应不受影响；以及语义改变变更（SAC），即修改功能并要求测试随之调整。这种方式将对词法变化的敏感性与对功能变化的适应性区分开来。我们在 24,459 个程序变体上评估了十个 LLM，测量通过率和分支覆盖率。

    arXiv:2603.23443v2 Announce Type: replace-cross  Abstract: Large Language Models (LLMs) are increasingly used for test generation. Prior evaluations ask whether a model can produce passing, high-coverage tests for a single code snapshot. In practice, code evolves through changes to logic, structure, identifiers, and documentation. This raises a reliability question: how faithfully do LLM-generated tests reflect functional and non-functional changes? We present a fully automated, mutation-driven framework to measure these effects. We apply two classes of controlled changes to seed programs: semantic-preserving changes (SPCs), which alter the code surface without changing functionality and should leave tests unaffected, and semantic-altering changes (SACs), which modify functionality and require tests to adapt. This separates sensitivity to lexical variation from adaptation to functional change. We evaluate ten LLMs on 24,459 program variants, measuring pass rate and branch coverage alon
    
[^29]: SBOM.EXE：基于软件物料清单对抗Java中的动态代码注入

    SBOM.EXE: Countering Dynamic Code Injection based on Software Bill of Materials in Java

    [https://arxiv.org/abs/2407.00246](https://arxiv.org/abs/2407.00246)

    该论文提出SBOM.exe系统，基于应用完整软件供应链构建类白名单，在运行时主动检测并阻止Java应用中动态加载的恶意代码注入，弥补了传统构建时安全验证的不足。

    

    随着软件开发日益依赖来自多个往往未经核实的来源的贡献，软件供应链攻击已成为一个重大威胁。来自未经核实来源的代码在执行之前并不构成威胁。Log4Shell就是最近的一个例子：该攻击在运行时处理恶意输入，导致远程代码执行。它利用Java的动态类加载机制来破坏应用程序的运行时完整性。传统的安全防护在构建时验证第三方代码，但无法检测到在运行时加载的恶意类。这就需要一个能够在运行时检测这些类并阻止其执行的系统。本文提出了SBOM.exe，一个旨在保护Java应用程序免受此类威胁的主动防御系统。SBOM.exe基于应用程序的完整软件供应链构建了一个全面的允许类白名单。

    arXiv:2407.00246v2 Announce Type: replace-cross  Abstract: Software supply chain attacks have become a significant threat as software development increasingly relies on contributions from multiple, often unverified sources. The code from unverified sources does not pose a threat until it is executed. Log4Shell is a recent example of an attack that processed a malicious input at runtime, leading to remote code execution. It exploited the dynamic class loading facilities of Java to compromise the runtime integrity of the application. Traditional safeguards verify third-party code at build time but miss malicious classes that load at runtime. This calls for a system that detects these classes and prevents their execution at runtime. This paper introduces SBOM.exe, a proactive system designed to safeguard Java applications against such threats. SBOM.exe constructs a comprehensive allowlist of permissible classes based on the complete software supply chain of the application. This allowlist
    

