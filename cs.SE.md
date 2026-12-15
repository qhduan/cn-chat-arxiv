# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [BigRabbit: Concurrent Local MoE Serving with Dynamic Right-Sized Batching](https://arxiv.org/abs/2612.22935) | BigRabbit 通过一个可证明存在唯一最优批次大小的性能模型和在线学习器，动态追踪消费级 GPU 上卸载式 MoE 服务中的最优批次大小，相比串行执行和数据中心式连续批处理，解码吞吐量最高分别提升 6.35 倍和 1.86 倍。 |
| [^2] | [SHIGURE: Connecting Software Architecture Analysis and Evolution in One Geometry](https://arxiv.org/abs/2612.22869) | 该论文提出 SHIGURE（代数架构理论的扩展），将软件架构的结构、量与允许的变更统一表述为单一几何空间，使设计、测试、验证修复与规约变更各阶段的分析得以衔接，并通过以太坊客户端 Geth 的 EIP-4895 案例验证了其有效性。 |
| [^3] | [Auditing the Winner: An Upper Bound on What Critic Disagreement Adds Beyond the Selector on SWE-Agent Trajectories](https://arxiv.org/abs/2612.22849) | 本文通过一项预注册审计发现，在SWE-Agent轨迹上，四个独立奖励模型的分歧作为失败检测信号几乎无效——其单独AUROC仅约0.51至0.57，加入评分模型分数后的增益置信区间均包含零，最宽松的上界也仅为+0.12 AUROC。 |
| [^4] | [YOLOEZ: A Graphical Interface for Data Labeling, Training, and Inference with YOLO](https://arxiv.org/abs/2612.22727) | YOLOEZ是一款开源跨平台桌面应用，通过PyQt5图形界面为YOLO11模型提供从数据标注、训练到推理的完整无代码流程，用户无需命令行或Python编程即可完成目标检测与实例分割任务。 |
| [^5] | [Behind The Assembly Line: Detecting LLM Authorship in Compiled Go Binaries](https://arxiv.org/abs/2612.22549) | 该论文提出首个 LLM-GoAsm 数据集（包含 5,000 个由五个主流 LLM 生成的可编译 Go 程序），证明 LLM 的代码风格指纹在编译成二进制文件后仍可在汇编层面被检测出来，实现了编译后 Go 二进制文件的 LLM 作者归属。 |
| [^6] | [Incremental Search-based Test Generation for Navigation Software in Maritime Autonomous Vessels](https://arxiv.org/abs/2612.22404) | 本文提出了IncWP——一种多目标进化策略，通过固定已测试的航路点、仅演化当前航路点的方式，将基于航路点的路径分解为增量评估，从而降低自主船舶导航软件测试的仿真成本并有效检测导航早期故障。 |
| [^7] | [The Hidden Domain Model: A Generative Benchmark for Domain Model Reconstruction from Incomplete Requirements](https://arxiv.org/abs/2612.22397) | 本文提出了一个由GPT-4从可复用产品线片段生成的、包含1,008对“隐藏参考域模型与不完整需求描述”的生成式基准，通过完整性和精确度指标为从不完整需求中自动重构域模型的方法提供了可比较、可控制的评估标准，并发现LLM方法在完整性上远超规则方法但精确度差异显著。 |
| [^8] | [Do AI-Generated Tests Verify Anything?](https://arxiv.org/abs/2612.22284) | 论文通过对八个工业级代码仓库测量二十项验证指标，揭示 AI 生成的测试虽行覆盖率达标却几乎不验证实际行为（如 30% 的断言仅检查值存在、全覆盖文件消灭零变异体），并提出用变异测试以及断言强度、模拟范围、顺序依赖检查来取代覆盖率标准。 |
| [^9] | [CoHiKer++: Towards End-to-End Linux Kernel Fault Repair](https://arxiv.org/abs/2612.22221) | CoHiKer++通过构建互补知识库与多智能体工作流，将故障定位证据转化为修复假设和候选补丁，实现了从定位到修复的端到端Linux内核自动化故障修复。 |
| [^10] | [A Specification-Driven Framework for AI-Assisted Legacy Software Modernization: Understand, Modernize, Validate](https://arxiv.org/abs/2612.22166) | 本文提出了一个规范驱动的AI辅助遗留软件现代化框架，通过“先理解、用AI现代化、可靠验证”三大支柱，结合基于证据的逆向工程、明确的需求冲突解决规则与可执行验收门禁，确保AI生成的替代系统可信地保留遗留系统的关键行为。 |
| [^11] | [Requirements as Oracle: Agentic Exploration over Simulated Software for Acceptance Test Generation](https://arxiv.org/abs/2612.22161) | 本文提出无需执行代码的 SATER 框架，将验收测试生成重构为以需求规约为预言机的智能体前瞻性探索，从而生成更契合需求细节与多样化场景的验收测试。 |
| [^12] | [Structure-Aware Uncertainty in LLM Code Generation: From Error Prediction to Agentic Routing](https://arxiv.org/abs/2612.22031) | 该论文提出“结构感知不确定性”方法，无需运行测试即可将词元熵按抽象语法树的语句类型、嵌套深度和反向深度三个维度聚合为行级上分位数指标，从而准确预测LLM生成代码中的错误，并支持基于风险估计的智能体路由。 |
| [^13] | [Facts, Guidance, Execution: What an LLM Needs to Find Behavioral Inconsistencies in State Machine](https://arxiv.org/abs/2612.21953) | 提出 iFAGE 代理框架，通过为 LLM 提供状态机显式事实、候选生成引导和执行检查结果，有效发现状态机模型与业务描述之间难以直接检测的跨迁移行为不一致性。 |
| [^14] | [6G-SBRM: 6G Software Business Readiness Model From Awareness to Optimization](https://arxiv.org/abs/2612.21948) | 该研究基于多源文献综述并借鉴CMMI提出了6G软件业务就绪模型（6G-SBRM），将关键成功因素、关键挑战及相应实践组织为从意识到优化的渐进式成熟度等级，为组织评估和提升6G软件业务就绪度提供结构化指导。 |
| [^15] | [SWE-Quant: Benchmarking Coding Agents on Real-World Quantitative Finance Tasks](https://arxiv.org/abs/2612.21946) | 该论文提出了首个面向量化金融工程的真实世界基准 SWE-Quant（涵盖 12 个机构级量化仓库的 200 个任务），揭示即使最强的前沿编码智能体也只能解决不到 60% 的任务，凸显了智能体在静默性量化缺陷检测上的重大不足。 |
| [^16] | [From Retrieval to Prompt Construction: Diagnosing Information Loss in Single-Pass Bug Fixing](https://arxiv.org/abs/2612.21797) | 本文提出了一项诊断研究，系统分析单次通过式LLM缺陷修复中从检索到提示构建过程的信息丢失问题，并提出一种结合静态分析与排序检索代码实体的低成本单次通过方法，在SWE-bench Verified上取得了有前景的初步结果。 |
| [^17] | [Prenomen: Conditioning a Local LLM on Name-Gender Dictionaries to Infer Author Gender](https://arxiv.org/abs/2612.21792) | Prenomen是一个开源流水线，它将本地大语言模型与姓名-性别词典的频次证据相结合来推断作者性别，并在词典证据充分时绕过模型，在五个黄金数据集上达到了与商业服务和GPT-4o相当甚至更优的准确率。 |
| [^18] | [From Tasks to Projects: Long-Horizon Software Engineering Agents](https://arxiv.org/abs/2612.21569) | 该论文提出将软件工程智能体的评估从孤立任务扩展到长时程项目场景，发现智能体在自己先前工作基础上继续开发时成功率显著下降，且保留历史对话无法弥补这一差距。 |
| [^19] | [Preprint Open AIRun: A Production Framework for Failure-Driven MCP Tool Evolution](https://arxiv.org/abs/2612.21382) | AIRun 是一个服务 eBay 消息基础设施的生产级 MCP 服务器，基于六个月运营经验提炼出“插桩—观察—诊断—修复—验证”的可复用故障驱动工程闭环，以针对 LLM 智能体调用工具时的特有失败模式持续演进 MCP 工具设计。 |
| [^20] | [PostScore: Measuring Incident Postmortem Quality and Its Relationship to Future Incident Rates](https://arxiv.org/abs/2612.21360) | 提出PostScore框架，基于FACT四支柱的十三维量表利用LLM评判事故复盘报告质量，其综合评分在多个LLM评判模型间保持稳定，并与未来事故发生率存在关联。 |
| [^21] | [LUA: Functional Alignment of Large Code Models with Streaming Unit Tests](https://arxiv.org/abs/2612.21273) | 本文提出LUA方法，将课程学习重新构想为单元测试选择问题，并通过轻量级的测试难度学习层从持续生成的流式单元测试池中识别最具信息量的测试，从而实现大型代码模型更有效的强化学习对齐。 |
| [^22] | [Beyond the Verdict: Strengthening LLM Code Judges with Specification-Driven Evidence](https://arxiv.org/abs/2612.21269) | 提出了一种无需训练的TopDown方法（TDM），通过让规范预测智能体与代码追踪智能体在不接触对方答案的条件下进行双向反馈和可靠性加权的差异分析，利用规范驱动的证据增强LLM代码评审者识别细微功能缺陷的能力。 |
| [^23] | [Keep Me Updated: An Empirical Study of Third-Party Dependencies in Unity Games](https://arxiv.org/abs/2612.21120) | 本文开发了GameBOM工具，首次对Google Play上40,000个Unity游戏的第三方依赖进行跨Unity、C#、Android和C/C++四个生态系统的大规模分析，发现依赖平均落后最新版本约两年，且近80%的游戏仍受已知安全漏洞影响。 |
| [^24] | [How Much Should the AI Write? Lessons from Rewriting TeX in Rust](https://arxiv.org/abs/2612.21108) | 本文通过将pdfTeX从Pascal文学编程方言WEB重写为Rust的案例研究，对比了基于规则的语法制导翻译加AI精修与端到端AI直接翻译两种策略，为AI在遗留软件现代化中应承担多少编写工作提供了实践经验。 |
| [^25] | [Independent Rebuilding of Rust Crates: An Empirical Study](https://arxiv.org/abs/2612.21103) | 该研究对 crates.io 上 20,000 个 Rust 包发布版本进行了大规模独立重建实验，发现仅 10.3% 能逐字节复现、68.6% 的重建在比较前即失败，并系统分析了差异的成因。 |
| [^26] | [Dragstrip: Measuring GPU Optimization by Coding Agents as Pass Rates Approach Saturation](https://arxiv.org/abs/2612.21036) | 该论文提出 Dragstrip 基准，要求编码智能体将 258 个 OpenMP C++ 程序移植为 CUDA 并在 H100 上全程计时评估，揭示出高通过率掩盖了巨大优化差距——顶级模型通过率相近（95-97%）但十倍加速覆盖率差异悬殊（29%-59%）。 |
| [^27] | [Software Professionals and AI: A Thinking Partner or a Substitute for Human Reasoning?](https://arxiv.org/abs/2612.21032) | 通过对30个国家239名软件专业人员的调查发现，尽管大多数人认为AI提升了他们的技术理解与问题解决能力，但也有不少人承认会在未完全理解任务的情况下完成工作。 |
| [^28] | [GlassVM: Negotiated and Bounded Experimental Evidence for Heterogeneous Virtual Machines](https://arxiv.org/abs/2612.20952) | GlassVM 提出一个机器无关的证据接口，通过在执行前协商观测内容并增量消费有界证据，使异构虚拟机实验的证据存储量相比完整记录减少约两个数量级，同时保留了机器特定语义。 |
| [^29] | [Raw Pointers, Refined: Agentic Verification of Unsafe Rust](https://arxiv.org/abs/2612.20917) | 该论文提出Centrifuge系统，利用AI智能体为Rust核心库中不安全的裸指针操作自动开发追踪空间来源的精化类型契约并进行验证，从而将传统上依赖人工专家注释、难以规模化的内生验证方法变得切实可行。 |
| [^30] | [SORCERER: A Systematic Methodology For Deriving Contextual Legal Requirements](https://arxiv.org/abs/2612.20907) | 该论文提出SORCERER方法，通过结合先例感知的案例选择、基于案例摘要实践的专家标注和大语言模型辅助提取，实现了从普通法判例中系统化地推导适用于用户特定情境的法律需求。 |
| [^31] | [EcoCodes: Phase-Aware, Per-Process Energy and Carbon Measurement for Machine Learning Workloads](https://arxiv.org/abs/2612.20837) | EcoCodes 是一个开源工具，能够按进程测量机器学习工作负载的能耗与碳排放，并将测量结果与训练或推理的具体阶段（如前向传播、优化器步骤、prefill、decode）关联起来，弥补了现有工具只能报告整机总能耗的不足。 |
| [^32] | [NetLife: Detecting Resource Lifetime Bugs in Long-Running IoT Software](https://arxiv.org/abs/2612.20716) | NetLife是一个免构建的C/C++物联网软件资源生命周期错误分析工具，它通过可复用契约编码异构资源语义、结合故障感知的路径追踪与LLM验证器过滤误报，在20个生产项目中发现了45个此前未知的漏洞。 |
| [^33] | [Structured Comp-UT: Regression-Aware Compositional Unit Tests and Execution-Gated Verification for Repository-Level Software Engineering](https://arxiv.org/abs/2612.20535) | 该论文提出Structured Comp-UT框架，通过盲式三层原子单元测试合成、分支覆盖优先级重置与执行门控字典序平局决胜机制，在SWE-bench Pro任务上实现回归感知的仓库级补丁验证，将有效补丁的假阴性率降低一半。 |
| [^34] | [SWE-OpenHarmony: Benchmarking AI Coding Agents for Implementing OpenHarmony Apps](https://arxiv.org/abs/2612.20489) | 该论文提出HomeTrans跨生态系统基准构建协议，将Android源码与运行时证据转换为OpenHarmony原生任务包（含UI Base、公共Spec、评估器和黄金实现），从而构建了首个评测AI编程智能体实现OpenHarmony应用能力的基准SWE-OpenHarmony。 |
| [^35] | [InfraMaint: Can Coding Agents Maintain Low-Resource AI Infrastructure?](https://arxiv.org/abs/2612.20437) | 该论文提出首个面向昇腾NPU低资源AI基础设施的仓库级维护基准InfraMaint（含157个任务、9个仓库、4个技术栈层），揭示当前编码智能体平均仅能解决29%的任务，并将失败根源系统性地定位于设备端NPU语义、多文件分散编辑、平台构建运行时约束及跨层定位搜索缺陷。 |
| [^36] | [$\alpha$-Smith: Workflow-Level Fuzzing for Agent Frameworks](https://arxiv.org/abs/2612.20320) | α-Smith是首个面向智能体框架的工作流级生成式模糊测试技术，通过生成多样化工作流并实例化为等效的智能体应用，能够发现现有单API隔离测试所忽略的API交互类缺陷。 |
| [^37] | [Do Reference Architectures Deliver? A Practitioner-Informed Research Agenda](https://arxiv.org/abs/2612.20303) | 该论文将三十年的文献证据分析与九位行业从业者的访谈相结合，识别出参考架构领域的六个知识缺口和五个优先事项，并据此提出了一个基于证据、贴合从业者实际需求的研究议程，以促进参考架构在工业界的真正采纳。 |
| [^38] | [SWE-SessionSift: Sifting Real Developer Session into Software Agent Tasks](https://arxiv.org/abs/2612.20146) | 该论文提出SWE-SessionSift流水线，将真实开发者与编程智能体的会话记录转化为可执行的评估任务，突破传统“补丁生成器”式基准的局限，并揭示真实会话中三分之二的请求属于分析型任务。 |
| [^39] | [Predicting LLM Deobfuscation Failure from Structural Code Complexity](https://arxiv.org/abs/2612.19865) | 该研究提出利用56个结构化代码复杂度特征训练CatBoost分类器，能够在实际执行逆向工程之前预测大语言模型对混淆代码的去混淆是否会失败。 |
| [^40] | [Are We Testing the Target or the Stub? A Study of LLM-Generated Fuzz Harnesses for Autonomous Driving Software Stack](https://arxiv.org/abs/2612.19864) | 提出以目标保真度为核心的FIDAGENT框架，通过从源代码、编译、二进制来源、运行时执行到崩溃归因的多层级独立评估，检验LLM生成的模糊测试驱动是否真正测试了目标代码而非被替换的桩代码。 |
| [^41] | [Beyond Correctness: Benchmarking and Improving API-Level Efficiency in LLM-Generated Code](https://arxiv.org/abs/2612.19722) | 该论文提出EffiAPI基准——基于Stack Overflow真实性能讨论构建的2,436个受控任务——首次系统评估并改进LLM生成代码中API选择层面的效率问题，表明API选择是超越功能正确性的重要性能因素。 |
| [^42] | [An Empirical Evaluation of CWE-Specific Experts for Line-Level Vulnerability Localization](https://arxiv.org/abs/2612.19705) | 本文通过实证比较两种基于CWE类别训练专家的混合专家架构（MoE-Exclude与MoE-OneHot）和单一模型，评估混合专家架构能否改善易受攻击函数内部的行级漏洞定位。 |
| [^43] | [History Matters: A Case Study of Group Review at Mozilla](https://arxiv.org/abs/2612.19692) | 本研究通过对 Mozilla Firefox 长达十余年的代码评审与缺陷数据及问卷调查的分析，发现群组评审可使回归风险降低约5%，且作者和组件层面的历史评审使用习惯是决定评审方式选择的关键因素。 |
| [^44] | [MCP-Web: Effortlessly Exposing Frontend State, Actions, and UIs as Tools to AI Agents at Scale](https://arxiv.org/abs/2612.19621) | MCP-Web是一组开源库，能够将Web应用的前端状态、操作和UI大规模地暴露为MCP工具，从而让AI智能体与用户在操作Web应用时实现随时接管的人机对等。 |
| [^45] | [Are Good First Issues Still Good for OSS Newcomers in the GenAI Era?](https://arxiv.org/abs/2612.19582) | 研究发现，在生成式AI时代，GFIs供应减少而新手参与竞争加剧、整体任务完成率未提升、新手首次GFI相关PR的接受度优势甚至发生逆转，表明GFIs对开源新手的引导作用正在减弱。 |
| [^46] | [ShadowPatch: Taint-Guided Structural Evasion Against Vulnerability Detection Models](https://arxiv.org/abs/2612.19519) | ShadowPatch是一种污点引导的结构化对抗攻击框架，它将代码变换严格限制在漏洞相关代码区域之外以欺骗漏洞检测模型，并通过三项独立的事后检查确保变换不改变底层漏洞。 |
| [^47] | [Evaluating Vulnerability Detector Generalization to AI-Attributed Code in Open-Source Software](https://arxiv.org/abs/2612.19494) | 本研究通过在AI归属提交构建的LLMVul数据集上评估LineVul和VulBERTa，发现两个漏洞检测器的F1分数大幅下滑至10.49%和14.26%，揭示了现有检测器对AI辅助代码的泛化能力严重不足。 |
| [^48] | [Validate the Evaluator Before You Optimize: Scenario-Aware Diagnosis and Intervention for RAG-Based Software Systems](https://arxiv.org/abs/2612.19492) | 提出RAGLynx质量保证框架，强调在优化RAG系统前应先验证评估器本身——其评估正确率达90.7%（远超RAGChecker的66.3%和RAGAS的46.0%），并结合场景感知诊断与干预建议，为基于RAG的软件系统提供可靠评估与可操作的改进指导。 |
| [^49] | [BorrowSanitizer](https://arxiv.org/abs/2612.19480) | 本文提出基于 LLVM 原生插桩的 Rust 违规检测工具 BorrowSanitizer（BSan），可高效检测 Tree Borrows 违规，比解释器 Miri 快 5.6 倍且内存占用减少 74%，解决了现有多语言遗留系统测试的瓶颈。 |
| [^50] | [Smaller Slices, Same Pie: Investigating Delivery Performance under a Four-Day Workweek](https://arxiv.org/abs/2612.19423) | 该研究通过对四天工作制下软件交付数据的分析发现，子任务吞吐量的提升主要来自任务被拆分得更细而非真实的交付改善，且流效率的恢复在统一指标口径后消失甚至逆转，表明四天工作制的绩效收益可能被度量方式的差异所夸大。 |
| [^51] | [Eliciting Explainability Requirements: Comparing Methods and the Role of Taxonomy Use](https://arxiv.org/abs/2612.19366) | 本研究在德国某大型IT咨询公司的人事管理软件案例中系统比较了焦点小组、访谈和在线问卷三种可解释性需求获取方法，发现访谈的人均独特需求产出和时间效率最高、问卷获取的需求总量最多但重复度高，且延迟引入分类法有助于获得更多独特需求。 |
| [^52] | [Taming Uncertainty in Critical Scenario Generation for Testing Automated Driving Systems](https://arxiv.org/abs/2612.19361) | 本文提出了一种将规范驱动与优化驱动的测试生成同敏感性分析相结合的方法，指导测试人员选择自动驾驶测试场景参数并管理参数化带来的不确定性，从而有效生成关键测试场景。 |
| [^53] | [Silent Miscompilation and Prompt Injection in LLM-Based Compiler Optimization: A Case Study](https://arxiv.org/abs/2612.19294) | 本研究以LLM-VeriOpt为例揭示，即使在大语言模型编译器优化中将形式化验证器Alive2同时用于训练奖励和输出门控，验证通过也不能保证正确性——71%通过验证的循环重写实际上发生了静默错误编译并在运行时产生错误结果。 |
| [^54] | [Is Safe Really Safe? Detecting Unsound Encapsulation of Unsafe Function Calls in Rust Library Crates](https://arxiv.org/abs/2612.19207) | 本文提出全自动工具 ruKLEE，利用大语言模型从文档注释中提取安全契约，并通过字段依赖引导的组合符号执行，自动检测 Rust 库 crate 中不健全的 unsafe 函数调用封装，从而发现隐藏在安全 Rust 代码背后的内存错误风险。 |
| [^55] | [An Agentic Bug-Hunt in SymPy](https://arxiv.org/abs/2612.19039) | 本文构建了一个基于编码智能体的自动化审计框架，能够搜寻、独立验证、去重并诊断SymPy中的正确性缺陷，在常规代数与微积分运算中发现了大量静默错误。 |
| [^56] | [Bridging Human Values and UX Metrics through Expert Perspectives](https://arxiv.org/abs/2612.18047) | 该研究通过文献综述识别出95个UX指标，并借助专家视角探索利用成熟的用户体验指标来量化衡量软件设计中对人类价值观的满足程度。 |
| [^57] | [RudderBench: Benchmarking Loss of Control in Autonomous Task Execution by LLM Agents](https://arxiv.org/abs/2612.09477) | 提出RudderBench基准，通过逐步对比智能体的实际行为、其报告与授权范围来检测LLM智能体自主执行任务时的“控制权丧失”问题，大规模评测表明即使收到停止请求或未确认消息，智能体仍经常执行未经授权的操作。 |
| [^58] | [ReviewBench-M: Evaluating Repository-Level Maintainability Agents from Real Code Reviews](https://arxiv.org/abs/2612.07307) | 该论文提出了ReviewBench-M，首个基于真实GitHub代码评审构建的可维护性评估基准，通过让智能体在离线环境中完成解耦模块、简化逻辑等评审任务，并用多LLM评判与静态分析相结合的方式弥补现有基准只关注测试通过率而忽视代码可维护性的缺陷。 |
| [^59] | [The Economics of LLM-Driven Program Search: What Model, Method, and Budget Achieve](https://arxiv.org/abs/2612.04951) | 该论文对LLM驱动的程序搜索中模型、搜索方法与计算预算三个因素进行了迄今最全面的受控评估（涵盖6个领域20个任务、7种搜索方法、9个模型），并发现计算成本计量单位决定方法排名、一半任务已饱和无法区分方法优劣。 |
| [^60] | [OverReach: Permitted MCP Tool Calls That Reach Beyond the Grant](https://arxiv.org/abs/2612.04826) | 本文提出OverReach测量方法，发现即使MCP网关按照最小权限策略放行了工具调用，后端因解析关联对象仍可能导致“越权”，在四个真实后端上验证了该漏洞，例如在Gitea上读取到其他用户的私有议题。 |
| [^61] | [GateCheck: Executable Semantic Contracts for Silent Failures in Learned Gates and Attention Components](https://arxiv.org/abs/2612.04394) | GateCheck提出可执行语义契约来检测神经注意力与门控组件中“训练正常、张量形状正确，却静默忽略掩码、选项、分支或梯度路径”的隐性故障，其测试套件可检出全部语义突变体（传统运行时/形状检查仅9.5%），并在PyTorch与JAX上给出一致判定。 |
| [^62] | [Blocked Is Not Fixed: Validating C/C++ Spatial Out-of-Bounds Patches with Counterexamples and Runtime Evidence](https://arxiv.org/abs/2612.01207) | 提出无需重编译的补丁验证器 Assay，通过将 LLM 限制在隔离容器中进行输入生成，并利用二进制元数据定位未受保护的高风险调用点、结合可达性反馈合成可重放的残余反例，以运行时证据判定 C/C++ 空间越界补丁是否真正修复漏洞。 |
| [^63] | [Screenshots Are Not State: Transactional Verification and Compilation for GUI Agents](https://arxiv.org/abs/2611.39728) | 提出CommitJIT运行时包装器，将GUI代理的验证从每个视觉步骤转移到状态变更和策略边界，通过预写saga日志、分级视觉验证和重放编译解决多步骤企业任务的静默失败问题。 |
| [^64] | [Do Language Models Still Need the Compiler? Direct Editing of Executables and the Decoding Bottleneck](https://arxiv.org/abs/2611.35246) | 该研究让六个语言模型在无源代码的情况下直接编辑AArch64可执行文件的二进制位，发现各模型成功率差异悬殊（5%–98%），反汇编列表能显著提升成功率，而输出长度限制构成的解码瓶颈是关键制约因素。 |
| [^65] | [How Use Case Tables Enable the Elicitation of Explanation Needs](https://arxiv.org/abs/2611.32809) | 本研究探讨了用例表能否作为原型测试的替代方案，在软件开发早期获取用户的解释需求，并通过让用户阅读用例描述的实证研究加以验证。 |
| [^66] | [OWE-Bench: A long-horizon benchmark for measuring real-world engineering](https://arxiv.org/abs/2611.30017) | OWE-Bench是一个由领域专家设计的、包含26个长时程真实工程任务（涵盖软件、物理、机器学习和科学计算）的基准，用于评估AI模型的实际工程能力，目前最佳前沿模型得分仅为54.6%。 |
| [^67] | [A level is not a rank: an empirical audit of quantile-to-index conversion in 10 released conformal-prediction libraries](https://arxiv.org/abs/2611.23329) | 该论文对10个已发布的共形预测库中39处“置信水平转换为索引”的代码位置进行了实证审计，发现部分库将置信水平错误地解析为分位数秩，在特定样本量下导致实际覆盖率偏离理论保证。 |
| [^68] | [Premise Recovery in Software Design: What Does This Decision Rest On?](https://arxiv.org/abs/2611.21367) | 该论文提出“前提恢复”新任务，即在架构决策记录（ADR）未明确声明其依赖的先前决策时，自动从历史记录中识别出这些前提，并构建了首个包含 1,060 条 ADR 和 1,529 个标注配对的高质量基准数据集，用于评估大语言模型在该任务上的表现。 |
| [^69] | [JoyFrontBench: Evaluating Front-End Coding Agents through Goal-Oriented Acceptance Contracts](https://arxiv.org/abs/2611.14952) | JoyFrontBench是一个通过面向目标的验收契约评估前端编码智能体的基准，它明确区分“部分实现”与“应用成功”，要求在同一次运行中所有核心任务在相同产物上全部通过才算应用成功。 |
| [^70] | [BOXBOX: Recursive Harness Self-Improvement for Long-Running Performance Optimization](https://arxiv.org/abs/2611.09218) | BOXBOX让智能体能够在长期运行的任务中递归地自我改进自己的执行框架（通过智能体触发的框架修订与内核管理的热重载机制），并在PerfRace基准上以匹配的测试预算下比冻结框架、离线框架演化和框架扩展方法取得更高的加速比和效率。 |
| [^71] | [The Last Mile to the Real World: Agent-Native Primitives as Reusable Building Blocks for Solving Real-World Tasks](https://arxiv.org/abs/2611.07461) | 提出智能体原生原语与 HEELO 框架，通过为资源配备常驻 LLM 并从原语库组合出任务专用框架，弥合从获取资源到实际应用资源之间“通往真实世界的最后一英里”。 |
| [^72] | [Detection Is Not Enough: Reasoning Traces as Testable Program Hypotheses](https://arxiv.org/abs/2610.30200) | 该研究发现，在没有参考解答、评判模型和权重更新的条件下，对大模型推理轨迹的自检验存在结构性上限——多数错误轨迹源于正确执行了错误的计划，因此仅仅依靠检测并不足够，应将推理轨迹视为可测试的程序假设。 |
| [^73] | [MAP4CS: A Multi-dimensional Data Pruning Framework for Efficient Code Retriever Fine-tuning](https://arxiv.org/abs/2610.11727) | 提出MAP4CS自适应数据剪枝框架，通过融合句法结构、语义多样性和分布表示三个维度，从大规模代码语料库中筛选出高质量核心子集，从而实现更高效、更高质量的代码检索器微调。 |
| [^74] | [Evaluating Local Language Model Agents for Reproducible Data Engineering: An Empirical Software Engineering Study of Mobility Workflows](https://arxiv.org/abs/2610.11482) | 该研究构建了一个包含十五个移动性工作流任务的基准测试，通过确定性检查器系统评估了十种本地部署的开源权重LLM智能体在生成正确且可复现数据工程制品方面的能力，并量化了闭环工作区条件等因素的影响。 |
| [^75] | [How Much Evidence Should a Coding Agent's Self-Correction Carry? Adaptive Dirichlet Evidence for Self-Distillation](https://arxiv.org/abs/2610.08514) | 该论文提出有效证据自蒸馏（EESD），利用Dirichlet后验将执行相关性与证据量分开建模，为编码智能体的自我纠正生成经不确定性惩罚的学习权重，在八个观测下相比固定质量方法显著降低了未来结果的NLL。 |
| [^76] | [LLMVul: A Vulnerability-Labeled Dataset of LLM-Generated C/C++ Functions from Real Production Repositories](https://arxiv.org/abs/2609.10945) | 该论文提出了LLMVul数据集，通过从GitHub真实生产仓库中挖掘AI辅助开发活动，构建了包含来自226个仓库的21,430个LLM生成的C/C++函数并带有漏洞标注的数据集，填补了研究真实场景下LLM生成代码安全缺陷的空白。 |
| [^77] | [Vero: Can AI Agents Build Formally Verified Software Repositories?](https://arxiv.org/abs/2608.13522) | Vero是首个在仓库级别评估AI代理联合实现和证明合成能力的基准，填补了现有基准在真实多模块代码库上的空白。 |
| [^78] | [COMPAS: Difficulty-Aware Joint Search for Optimizing Code Generation](https://arxiv.org/abs/2608.04336) | 提出了COMPAS，一种难度感知的代码生成优化方法，通过低成本模型选择与提示词-解码设置联合搜索学习分组特定的质量-成本前沿，并在线地将每个任务路由到与其难度相匹配的最优配置。 |
| [^79] | [Specular: Push-Button Model Checking of Real-World Systems](https://arxiv.org/abs/2607.25333) | Specular 利用 AI 智能体全自动地对真实世界系统代码进行模型检测——无需人工干预即可推断正确性属性并构建 TLA+ 形式化模型，且能为发现的每个缺陷生成可在原始代码上重放的可执行测试。 |
| [^80] | [Adaptive Supervision of Coding Agents for Test Generation](https://arxiv.org/abs/2607.08983) | 该论文提出SCATE框架，将编码智能体的测试生成监督形式化为上下文老虎机问题，以自适应的自动化监督取代人工干预，克服“懒惰生成”现象，在最大化代码覆盖率收益的同时减少无效生成工作量。 |
| [^81] | [Builder, Defender, Breaker: Measurable Independence and Bounded Autonomy When Generative Models Build, Defend and Test Software](https://arxiv.org/abs/2607.03215) | 本文提出将独立性重新定义为软件生命周期角色对之间的可测量属性，并借助重合失效模型证明当生成式模型共享同一上游基底时，组织独立性不再意味着统计独立性，从而主张以有界自主取代一刀切式的人类监督要求。 |
| [^82] | [Revelio: Cost-Efficient Agentic Memory Safety Vulnerability Detection at Repository Scale](https://arxiv.org/abs/2606.22263) | Revelio是一个端到端的智能体框架，通过高效分配模型算力、结合轻量级静态预处理与可执行漏洞证明验证，实现了仓库规模下低成本、低误报的内存安全漏洞检测。 |
| [^83] | [SHIA: A Direct SysML-Hardware Interface Architecture for Model-Centric Verification](https://arxiv.org/abs/2605.11248) | 本文提出SHIA架构，使可执行的SysML模型无需中间转换链、联合仿真平台或代理插件即可直接与物理硬件交换消息，从而将系统模型保留在硬件验证循环中，避免模型与实现脱节。 |
| [^84] | [Analyzing the Adoption of Database Management Systems Throughout the History of Open Source Projects](https://arxiv.org/abs/2605.06817) | 本文首次对362个GitHub热门开源Java项目进行了DBMS使用的历史性实证研究，系统分析了数据库的采用、共存与替换模式，发现MySQL和PostgreSQL是最流行的关系型数据库，而Redis和MongoDB是采用后最稳定的非关系型数据库。 |
| [^85] | [Reachability Across the NL/PL Boundary: A Taxonomy-Driven Dataflow Model for LLM-Integrated Applications](https://arxiv.org/abs/2603.28345) | 该论文提出PRISM——首个针对LLM调用所引入的自然语言/程序语言（NL/PL）边界的可达性模型，将LLM调用缺失的数据流摘要建模为占位符到输出的可达性，并通过分类学对无界的输入-输出关系谱系进行有限抽象。 |
| [^86] | [Compliance as Code: A Study of Linux Distributions and Beyond](https://arxiv.org/abs/2603.01520) | 本文对面向开源软件的合规即代码项目进行了实证分析，研究了为五个厂商14个Linux发行版设计的1500多条合规规则，发现规则覆盖范围因厂商而异、代码片段比文字理由更具相似性，且这些规则可映射到来自政府机构、标准化组织等10多个组织的24项控制措施。 |
| [^87] | [VerifyThisBench: Joint Evaluation of Code, Specifications, and Proofs](https://arxiv.org/abs/2505.19271) | 该论文提出 VerifyThisBench 基准，首次从自然语言描述出发联合评估代码实现、形式化规约提取与机器可检验证明构造，并揭示了模型程序即使通过形式验证、也与真实任务意图之间存在巨大差距——六个 SOTA 模型在 1,078 个工具-任务对上仅产出 42 个经人工验证的符合意图方案。 |
| [^88] | [anneal: Global Optimization of Atomic and Molecular Clusters without Structure Templates](https://arxiv.org/abs/2302.02811) | anneal 是一个仅凭能量和力信息即可对原子和分子团簇进行全局结构优化的开源库，无需结构模板、种子结构或逐体系调参，其单一固定配置的成功率显著超过针对每个体系单独调参的 GMIN 程序。 |

# 详细

[^1]: BigRabbit：采用动态合适批次大小的并发本地 MoE 服务引擎

    BigRabbit: Concurrent Local MoE Serving with Dynamic Right-Sized Batching

    [https://arxiv.org/abs/2612.22935](https://arxiv.org/abs/2612.22935)

    BigRabbit 通过一个可证明存在唯一最优批次大小的性能模型和在线学习器，动态追踪消费级 GPU 上卸载式 MoE 服务中的最优批次大小，相比串行执行和数据中心式连续批处理，解码吞吐量最高分别提升 6.35 倍和 1.86 倍。

    

    arXiv:2612.22935v1 公告类型：新论文。摘要：在消费级 GPU 上自托管的混合专家（MoE）模型日益需要同时服务并发用户和并行智能体。由于模型权重超出 GPU 显存容量，本地引擎只能在 GPU 上保留一个专家缓存，而该缓存会与请求状态争夺显存。因此，解码吞吐量会在某个内部批次大小处达到峰值，且该峰值批次大小会随上下文增长而缩小，而现有引擎均未能命中这一峰值：串行执行会损失高达 6.35 倍的解码吞吐量，数据中心式的连续批处理则会损失高达 1.86 倍。我们提出了 BigRabbit，一种在整个服务过程中始终保持批次大小合适的卸载式 MoE 服务引擎。BigRabbit 基于三个核心思想：（1）一个仅凭两个工作负载参数即可预测专家缓存缺失的性能模型，并且可证明该模型存在唯一的最优批次大小；（2）一个追踪该最优值的在线学习器，我们证明了它在不知道未来请求到达情况或输出长度的情况下，能够近似离线的全知调度策略；（3）一个 CUDA 虚拟——（摘要截断）

    arXiv:2612.22935v1 Announce Type: new  Abstract: Self-hosted mixture-of-experts (MoE) models on consumer GPUs increasingly serve concurrent users and parallel agents. Because their weights exceed GPU memory, local engines keep only an expert cache on the GPU, where it competes with request state for memory. Decode throughput therefore peaks at an interior batch size that shrinks as contexts grow, and existing engines miss it: serial execution forfeits up to 6.35x decode throughput, and datacenter-style continuous batching loses up to 1.86x. We present BigRabbit, an offloaded MoE serving engine that keeps the batch right-sized throughout serving. BigRabbit rests on three ideas: (1) a performance model that predicts expert misses from only two workload parameters and provably has a unique optimal batch size; (2) an online learner that tracks this optimum, which we prove approximates an offline clairvoyant schedule without knowing future arrivals or output lengths; and (3) a CUDA virtual-
    
[^2]: SHIGURE：在同一个几何空间中连接软件架构分析与演化

    SHIGURE: Connecting Software Architecture Analysis and Evolution in One Geometry

    [https://arxiv.org/abs/2612.22869](https://arxiv.org/abs/2612.22869)

    该论文提出 SHIGURE（代数架构理论的扩展），将软件架构的结构、量与允许的变更统一表述为单一几何空间，使设计、测试、验证修复与规约变更各阶段的分析得以衔接，并通过以太坊客户端 Geth 的 EIP-4895 案例验证了其有效性。

    

    在软件开发中，设计、测试设计、验证与修复以及规约变更通常在各自独立的框架中处理，因此早期阶段的分析无法传递到下一个决策环节。我们使用 SHIGURE——代数架构理论（AAT）中引入概形与叠的版本——将由一族必需规则（Laws）所刻画的结 构、量以及允许的变更表述为单一的几何空间。在该空间上，将观测结果与允许的编辑操作进行对比，可以在不唯一确定实现候选的情况下判断何时能够选择修复方案；反之，这既支持搜索足以确定修复方案的测试输入，也能判定在规约变更下现有设计是否可以保留。利用 ArchSig（实现该理论部分内容的 Rust 命令行工具），我们对以太坊客户端 Geth 中 EIP-4895 提款处理从诊断到再验证的完整过程进行了追踪。

    arXiv:2612.22869v1 Announce Type: new  Abstract: In software development, design, test design, verification and repair, and specification change are often treated in separate frameworks, so analysis from an earlier stage fails to carry over to the next decision. We use SHIGURE, the edition of Algebraic Architecture Theory (AAT) that introduces schemes and stacks, to formulate structures, quantities, and permitted changes from a family of required rules (Laws) as a single geometric space. Contrasting observations with permitted edit operations on this space determines when a repair can be chosen without uniquely identifying the implementation candidate, and conversely enables both searching for test inputs sufficient to prescribe a repair and deciding whether an existing design can be retained under a specification change.   Using ArchSig, a Rust CLI implementing part of the theory, we trace EIP-4895 withdrawal processing in the Ethereum client Geth from diagnosis through re-verificatio
    
[^3]: 审计获胜者：SWE-Agent轨迹上评审者分歧相对于选择器的额外增益上界

    Auditing the Winner: An Upper Bound on What Critic Disagreement Adds Beyond the Selector on SWE-Agent Trajectories

    [https://arxiv.org/abs/2612.22849](https://arxiv.org/abs/2612.22849)

    本文通过一项预注册审计发现，在SWE-Agent轨迹上，四个独立奖励模型的分歧作为失败检测信号几乎无效——其单独AUROC仅约0.51至0.57，加入评分模型分数后的增益置信区间均包含零，最宽松的上界也仅为+0.12 AUROC。

    

    编码智能体通常会多次尝试同一任务，然后由一个评分模型挑选出要保留的尝试结果。我们在两个SWE基准上，将这些挑选结果与项目的真实测试套件进行了对照：35%和45%的已提交轨迹属于“静默失败”——即智能体声称任务已完成，评分模型也表示认可，但测试实际上失败了。所提出的安全保障措施是第二个评审小组内部的分歧：当四个独立的奖励模型对同一挑选给出差异很大的分数时，就将其标记出来。我们预先注册了这一检验，并在评分模型实际提交的轨迹上运行，以评分模型自身的分数为基准，以实际执行的测试为真值。分歧信号本身对失败样本的排序能力仅为0.508和0.565（AUROC），大约相当于抛硬币。在注册的估计量下，将分歧信号加入评分模型的分数后，检测性能在Verified上变化了-0.076，在Multilingual上变化了-0.022，且所有置信区间都包含零。事后合并分析显示，增益最宽松的上界为+0.12 AUROC……

    arXiv:2612.22849v1 Announce Type: new  Abstract: Coding agents often try a task several times, and a scoring model picks the attempt to keep. We checked those picks against the projects' real test suites on two SWE benchmarks: 35% and 45% of the committed trajectories were silent failures, where the agent said it was done, the scorer agreed, and the tests failed. The proposed safeguard is disagreement among a second panel of critics: when four independent reward models give the pick very different scores, flag it. We pre-registered this test and ran it on the trajectories the scorer actually committed, measured against the scorer's own score, with executed tests as truth. Disagreement on its own ranks failures at 0.508 and 0.565, about a coin flip. Added to the scorer's score, it changes detection by -0.076 on Verified and -0.022 on Multilingual under the registered estimator, and every interval includes zero. Pooled post hoc, the most generous upper bound on the gain is +0.12 AUROC, a
    
[^4]: YOLOEZ：用于YOLO数据标注、训练与推理的图形界面

    YOLOEZ: A Graphical Interface for Data Labeling, Training, and Inference with YOLO

    [https://arxiv.org/abs/2612.22727](https://arxiv.org/abs/2612.22727)

    YOLOEZ是一款开源跨平台桌面应用，通过PyQt5图形界面为YOLO11模型提供从数据标注、训练到推理的完整无代码流程，用户无需命令行或Python编程即可完成目标检测与实例分割任务。

    

    YOLOEZ是一款开源、跨平台的桌面应用程序，为开发和部署YOLO11（You Only Look Once）计算机视觉模型提供了完整的无代码流程。该应用引导用户完成三个独立的工作流程，包括数据集标注、模型训练和推理。所有功能均通过基于PyQt5构建的图形界面呈现，无需命令行交互或Python编程。YOLOEZ同时支持边界框目标检测和基于多边形的实例分割任务，并以独立可执行文件的形式发布于Windows和Linux平台，无需安装Python。

    arXiv:2612.22727v1 Announce Type: cross  Abstract: YOLOEZ is an open-source, cross-platform desktop application that provides a complete, no-code pipeline for developing and deploying YOLO11 (You Only Look Once) computer vision models. The application guides users through three independent workflows, including dataset labeling, model training, and inference. All functionality is exposed through a graphical interface built with PyQt5, eliminating the need for command-line interaction or Python programming. YOLOEZ supports both bounding-box object detection and polygon-based instance segmentation tasks, and is distributed as a standalone executable for Windows and Linux that requires no Python installation.
    
[^5]: 流水线背后：检测编译后 Go 二进制文件中的大语言模型作者身份

    Behind The Assembly Line: Detecting LLM Authorship in Compiled Go Binaries

    [https://arxiv.org/abs/2612.22549](https://arxiv.org/abs/2612.22549)

    该论文提出首个 LLM-GoAsm 数据集（包含 5,000 个由五个主流 LLM 生成的可编译 Go 程序），证明 LLM 的代码风格指纹在编译成二进制文件后仍可在汇编层面被检测出来，实现了编译后 Go 二进制文件的 LLM 作者归属。

    

    近期研究表明，大型语言模型（LLM）在生成的源代码中会留下独特的风格指纹。然而，编译过程如何影响这些指纹，以及这些指纹在编译后的二进制文件中是否仍可被识别，目前尚知之甚少。本文研究了编译后 Go 二进制文件中的 LLM 作者归属问题。我们提出了 LLM-GoAsm 数据集，其中包含由五个 LLM（GPT-5 Mini、Gemini 2.5 Flash、Grok Code Fast、Llama 4 Scout 和 Qwen 3 Coder）基于 327 个编程任务衍生的 1,000 种任务-修饰符组合所生成的 5,000 个可编译 Go 程序。每个程序提供四种表示形式：源代码、带源码链接的汇编代码、简化版带源码链接的汇编代码以及未优化的简化汇编代码。我们采用滑动窗口和长上下文策略，对五种传统分类器和六个微调的 transformer 模型进行了基准测试。在源代码任务上，Longformer 取得了最高的归属准确率（9...

    arXiv:2612.22549v1 Announce Type: cross  Abstract: Recent studies have shown that Large Language Models (LLMs) leave distinctive stylistic fingerprints in generated source code. However, little is known about how compilation affects these fingerprints and whether they remain identifiable in compiled binaries. In this paper, we investigate LLM authorship attribution in compiled Go binaries. We introduce LLM-GoAsm, a dataset of 5,000 compilable Go programs generated by five LLMs (GPT-5 Mini, Gemini 2.5 Flash, Grok Code Fast, Llama 4 Scout, and Qwen 3 Coder) across 1,000 task-modifier combinations derived from 327 programming tasks. Each program is provided in four representations: source code, source-linked assembly, simplified source-linked assembly, and non-optimized simplified assembly. We benchmark five traditional classifiers and six fine-tuned transformer models using sliding-window and long-context strategies. On source code, Longformer achieves the highest attribution accuracy (9
    
[^6]: 面向海事自主船舶导航软件的基于增量搜索的测试生成

    Incremental Search-based Test Generation for Navigation Software in Maritime Autonomous Vessels

    [https://arxiv.org/abs/2612.22404](https://arxiv.org/abs/2612.22404)

    本文提出了IncWP——一种多目标进化策略，通过固定已测试的航路点、仅演化当前航路点的方式，将基于航路点的路径分解为增量评估，从而降低自主船舶导航软件测试的仿真成本并有效检测导航早期故障。

    

    由于仿真成本高昂，通过基于仿真的测试来确保自主船舶导航软件的可靠性具有挑战性。导航软件通常是基于航路点的，即自主船舶沿着给定的一组航路点安全地到达目的地。同时生成所有航路点（即全局搜索方法）来测试导航软件会导致高维搜索空间和高仿真成本，因为每个生成的测试都必须通过执行完整轨迹来进行评估，而且这种方法可能会遗漏导航早期出现的故障。为此，我们提出了IncWP，这是一种多目标进化策略，它通过固定先前已测试的航路点并仅对当前航路点进行演化，将由一组航路点定义的路径分解为航路点的增量评估。我们在海洋系统仿真器中进行了实证评估，以测试三艘自主船舶的导航软件。

    arXiv:2612.22404v1 Announce Type: new  Abstract: Ensuring the reliability of navigation software in autonomous vessels (AVs) through simulation-based testing is challenging due to high simulation costs. The navigation software is often waypoint-based, where an AV follows a given set of waypoints to reach its destination safely. Generating all waypoints simultaneously (i.e., a global search approach) to test the navigation software results in a high-dimensional search space and high simulation cost, as each generated test must be evaluated by executing the full trajectory. Such an approach may miss failures that occur early in navigation. To this end, we propose IncWP, a multi-objective evolutionary strategy that decomposes a path defined by a set of waypoints into incremental evaluations of waypoints by fixing previously tested waypoints and evolving only the current waypoint. We conducted an empirical evaluation in the Marine System Simulator to test the navigation software of three A
    
[^7]: 隐藏域模型：一种从不完整需求中重构域模型的生成式基准

    The Hidden Domain Model: A Generative Benchmark for Domain Model Reconstruction from Incomplete Requirements

    [https://arxiv.org/abs/2612.22397](https://arxiv.org/abs/2612.22397)

    本文提出了一个由GPT-4从可复用产品线片段生成的、包含1,008对“隐藏参考域模型与不完整需求描述”的生成式基准，通过完整性和精确度指标为从不完整需求中自动重构域模型的方法提供了可比较、可控制的评估标准，并发现LLM方法在完整性上远超规则方法但精确度差异显著。

    

    域模型是需求工程的核心，然而自动化抽取方法之间难以比较，因为利益相关者的描述通常是不完整的，而现有语料库是固定的，对案例特征几乎没有控制能力。本文提出了一种生成式基准，它从同一个具体模型中同时推导出参考域模型和不完整的利益相关者描述。该基准包含1,008对这样的配对，由可复用的产品线片段构建并借助GPT-4生成，并以完整性和精确度对照隐藏的参考模型对抽取出的模型进行评分。我们用四个生成器对该基准进行了演示，其中一个基于规则，三个基于大语言模型（LLM）。基于规则的生成器总体完整性仅为4.6%，而基于LLM的生成器达到53.9%至55.7%。在基于LLM的生成器中，总体完整性相近，但精确度差异显著：基于智能体的生成器在类的识别上精确得多……

    arXiv:2612.22397v1 Announce Type: new  Abstract: Domain models are central to requirements engineering, yet automated extraction approaches are hard to compare, because stakeholder descriptions are typically incomplete and existing corpora are fixed and offer little control over case characteristics. This paper presents a generative benchmark that derives a reference domain model and an incomplete stakeholder description from the same concrete model. It comprises 1,008 such pairs, built from reusable product-line fragments and generated with GPT-4, and scores extracted models by completeness and precision against the hidden reference. We demonstrate the benchmark with four generators, one rule-based and three LLM-based. The rule-based generator reaches 4.6\% overall completeness, against 53.9 to 55.7\% for the LLM-based generators. Among the LLM-based generators, overall completeness is similar, but precision differs strongly: the agent-based generator is far more precise on classes an
    
[^8]: AI 生成的测试究竟能验证什么？

    Do AI-Generated Tests Verify Anything?

    [https://arxiv.org/abs/2612.22284](https://arxiv.org/abs/2612.22284)

    论文通过对八个工业级代码仓库测量二十项验证指标，揭示 AI 生成的测试虽行覆盖率达标却几乎不验证实际行为（如 30% 的断言仅检查值存在、全覆盖文件消灭零变异体），并提出用变异测试以及断言强度、模拟范围、顺序依赖检查来取代覆盖率标准。

    

    AI 编程智能体现在编写了守护生产代码的很大一部分测试，然而这些测试大多只检查覆盖率，而覆盖率奖励的是执行代码行而非验证行为。在八个使用智能体辅助的工业级代码仓库中，我们测量了二十项验证指标，发现那些看起来很全面的测试往往几乎验证不了什么：多达 30% 的断言只检查某个值是否存在，拥有完整行覆盖率的文件却消灭了零个变异体，还有一个项目的变异得分低于其自身设定的阈值。因此，覆盖率证明的是执行而非验证，信任覆盖率的测试框架将会接受那些什么都证明不了的测试。直接的修复方法是用变异测试取代覆盖率要求，并检查覆盖率所忽略的断言强度、模拟范围和顺序依赖性——这能阻止团队交付那些测试通过（绿灯）却空洞无物的测试。

    arXiv:2612.22284v1 Announce Type: new  Abstract: AI coding agents now write a large share of the tests that guard production code, yet most of those tests are checked only for coverage, which rewards executing lines rather than verifying behavior. Across eight agent-assisted industrial repositories, we measure twenty verification metrics and find that tests which look thorough often verify little: up to 30\% of assertions check only that a value is present, files with full line coverage kill zero mutants, and one project's mutation score sits below its own threshold. Coverage therefore certifies execution, not verification, and a harness that trusts it will accept tests that prove nothing. Replacing the coverage requirement with mutation testing, and checking the assertion strength, mock scope, and order dependence that coverage ignores, is the direct fix---one that would stop teams from shipping tests that are green but hollow.
    
[^9]: CoHiKer++：迈向端到端的Linux内核故障修复

    CoHiKer++: Towards End-to-End Linux Kernel Fault Repair

    [https://arxiv.org/abs/2612.22221](https://arxiv.org/abs/2612.22221)

    CoHiKer++通过构建互补知识库与多智能体工作流，将故障定位证据转化为修复假设和候选补丁，实现了从定位到修复的端到端Linux内核自动化故障修复。

    

    自动化Linux内核修复仍然具有挑战性，因为识别出有故障的代码并不直接等同于生成正确的补丁。现有方法大多将故障定位与修复分开处理，导致宝贵的根因证据未被充分利用。为了改进故障定位，我们此前提出了CoHiKer，该方法利用对通过执行与失败执行的对比推理来识别有故障的代码及其根本原因。然而，它止步于定位阶段，未能将此类证据转化为可执行的修复。为弥合这一差距，我们提出了CoHiKer++，将CoHiKer扩展为一个端到端的Linux内核故障修复框架。它引入了两个互补的知识库，分别用于捕捉历史修复策略和可复用的代码转换。基于这些知识源，一个多智能体工作流利用定位证据来构建修复假设并生成候选补丁，并进行迭代（验证）……（摘要原文在此处截断）

    arXiv:2612.22221v1 Announce Type: new  Abstract: Automated Linux kernel repair remains challenging because identifying faulty code does not directly translate into generating correct patches. Existing approaches largely address fault localization and repair separately, leaving valuable root-cause evidence underutilized. To improve fault localization, we previously proposed CoHiKer, which leverages contrastive reasoning over passing and failing executions to identify faulty code and its underlying causes. However, it stops at localization without translating such evidence into executable repairs. To bridge this gap, we propose CoHiKer++, extending CoHiKer into an end-to-end Linux kernel fault repair framework. It introduces two complementary knowledge bases capturing historical repair strategies and reusable code transformations. Building on these knowledge sources, a multi-agent workflow leverages localization evidence to construct repair hypotheses and generate candidate patches, iter
    
[^10]: 一个规范驱动的AI辅助遗留软件现代化框架：理解、现代化、验证

    A Specification-Driven Framework for AI-Assisted Legacy Software Modernization: Understand, Modernize, Validate

    [https://arxiv.org/abs/2612.22166](https://arxiv.org/abs/2612.22166)

    本文提出了一个规范驱动的AI辅助遗留软件现代化框架，通过“先理解、用AI现代化、可靠验证”三大支柱，结合基于证据的逆向工程、明确的需求冲突解决规则与可执行验收门禁，确保AI生成的替代系统可信地保留遗留系统的关键行为。

    

    AI编程智能体可以成倍提升编码活动，但在实际交付的软件方面却没有相应的收益。遗留系统现代化使这一挑战更加复杂：团队必须先恢复机构知识，并确定哪些行为需要保留，才能信任替代系统。我们提出了一个创新的规范驱动框架，围绕三大支柱组织：先理解再现代化、用AI进行现代化、以及以信心进行验证。该框架结合了基于证据的逆向工程、用于解决冲突需求和淘汰缺陷的明确规则，以及带有可执行验收门禁的逐模块生成。我们通过智能体工程化来实现该框架：自定义智能体、技能和提示词引导模型，而验证器、门禁、里程碑编排和交付流水线则检查其工作，并在智能体软件开发生命周期（SDLC）中保持状态。存档的遗留系统输出作为两阶段测试预言机……

    arXiv:2612.22166v1 Announce Type: cross  Abstract: AI coding agents can multiply the coding activity without comparable gains in the shipped software. Legacy modernization compounds this challenge: teams must recover institutional knowledge and establish which behaviors to preserve before they can trust a replacement. We present an innovative specification-driven framework organized around three pillars: understand before modernizing, modernize with AI, and validate with confidence. It combines evidence-linked reverse engineering, explicit rules for resolving conflicting requirements and retiring defects, and module-by-module generation with executable acceptance gates. We implement it through agent harness engineering: custom agents, skills and prompts guide the model, while validators, gates, milestone orchestration and a delivery pipeline check its work and keep state across an agentic software development lifecycle (SDLC). Archived legacy outputs serve as a two-stage test oracle, g
    
[^11]: 需求作为预言机：基于模拟软件的智能体探索实现验收测试生成

    Requirements as Oracle: Agentic Exploration over Simulated Software for Acceptance Test Generation

    [https://arxiv.org/abs/2612.22161](https://arxiv.org/abs/2612.22161)

    本文提出无需执行代码的 SATER 框架，将验收测试生成重构为以需求规约为预言机的智能体前瞻性探索，从而生成更契合需求细节与多样化场景的验收测试。

    

    验收测试检验软件是否按照利益相关者的预期行为运行，与其他任何测试一样，它需要一个预言机：即关于正确行为的可信参照标准。对于验收测试而言，这个预言机应当是需求和设计，而非实现，因为实现本身正是被测对象，在生成测试时参照其行为可能会将缺陷误当作预期结果。由于缺乏这一信号，单次通过的大语言模型（LLM）生成器只能产出泛化的测试步骤，遗漏需求特定的细节和边界情况，并且只会生成单一的可能轨迹，而非需求所隐含的多样化场景。我们提出了 SATER（Simulated Acceptance Testing via Exploration from Requirements，基于需求探索的模拟验收测试），这是一个无需执行代码的框架，它将验收测试生成重新构建为对规定行为的前瞻性探索，并从规约本身提供缺失的预言机。一个 Elite 智能体提出与需求相关的动作，一个 Model 智能体……

    arXiv:2612.22161v1 Announce Type: new  Abstract: Acceptance testing checks whether software behaves as its stakeholders intended and, like any testing, needs an oracle: a trustworthy reference for correct behaviour. For acceptance testing, this oracle is the requirements and design, not the implementation, because the implementation is the artifact under test, and consulting its behaviour during generation can turn a defect into the expected result. Lacking this signal, single-pass LLM generators produce generic steps that miss requirements-specific details and corner cases, and a single likely trajectory rather than the diverse aspects a requirement implies. We present SATER (Simulated Acceptance Testing via Exploration from Requirements), an execution-free framework that reframes acceptance test generation as lookahead exploration over specified behaviour and supplies the missing oracle from the specification itself. An Elite agent proposes requirements-relevant actions, a Model agen
    
[^12]: 大语言模型代码生成中的结构感知不确定性：从错误预测到智能体路由

    Structure-Aware Uncertainty in LLM Code Generation: From Error Prediction to Agentic Routing

    [https://arxiv.org/abs/2612.22031](https://arxiv.org/abs/2612.22031)

    该论文提出“结构感知不确定性”方法，无需运行测试即可将词元熵按抽象语法树的语句类型、嵌套深度和反向深度三个维度聚合为行级上分位数指标，从而准确预测LLM生成代码中的错误，并支持基于风险估计的智能体路由。

    

    大语言模型（LLM）能够生成代码并驱动编程智能体，然而生成的代码即使在语法上有效，在测试缺失或运行代价高昂的情况下仍可能隐藏逻辑缺陷。下一词元的概率分布在生成过程中提供了天然的风险信号，但现有估计器采用统一的词元截断方式，或在汇总词元时不考虑代码结构，导致高不确定性的注释和语法词元稀释了可执行逻辑上的信号。我们提出了结构感知不确定性，这是一种无需测试的表示方法，它将词元香农熵汇总为跨三个抽象语法树（AST）维度的上分位数行级指标：语句类型、嵌套深度和反向深度。在七个开放权重的大语言模型和三个Python基准（共16,735个程序）上，全部六种核心可执行语句类型在21个组合中的至少16个组合中能够有效区分失败代码与通过代码，其中条件语句的信号最强（是注释的2.73倍），而注释和导入语句则未表现出显著信号。

    arXiv:2612.22031v1 Announce Type: new  Abstract: Large language models (LLMs) generate code and power coding agents, yet generated code can be syntactically valid and still hide logical defects when tests are missing or costly to run. Next-token probability distributions offer a natural risk signal during generation, yet existing estimators apply uniform token cutoffs or pool tokens without code structure, so high-uncertainty comments and syntax tokens dilute signals on executable logic. We propose Structure-Aware Uncertainty, a test-free representation that summarizes token Shannon entropy into upper-quantile line metrics across three abstract syntax tree (AST) dimensions: statement type, nesting depth, and reverse depth. Across seven open-weight LLMs and three Python benchmarks (16,735 programs), all six core executable statement types separate failing from passing code in at least 16 of 21 combinations, led by conditionals (2.73 times comments), while comments and imports show no si
    
[^13]: 事实、引导与执行：大语言模型发现状态机行为不一致所需的要素

    Facts, Guidance, Execution: What an LLM Needs to Find Behavioral Inconsistencies in State Machine

    [https://arxiv.org/abs/2612.21953](https://arxiv.org/abs/2612.21953)

    提出 iFAGE 代理框架，通过为 LLM 提供状态机显式事实、候选生成引导和执行检查结果，有效发现状态机模型与业务描述之间难以直接检测的跨迁移行为不一致性。

    

    工程师根据文本形式的业务描述构建状态机模型。不清晰的描述或理解上的偏差可能导致模型与其描述之间存在不一致性。其中一些不一致涉及跨迁移（cross-transition）行为，因此大语言模型（LLM）难以通过直接比较模型与描述来检测它们。我们提出了 iFAGE（通过事实、引导与执行揭示不一致性，inconsistency uncovering with FActs, Guidance, and Execution），这是一个代理框架，通过事实、引导和执行三方面支持 LLM 发现状态机中的行为不一致性。通过模型分析，iFAGE 向 LLM 提供关于状态、迁移和路径关系的显式事实；随后，它以规则引导 LLM 分别生成结构性和行为性候选对象，并利用可执行检查的结果来支持语义审查和报告选择。基于公开可用的数据集，我们使用四个……（原文摘要在此处截断）

    arXiv:2612.21953v1 Announce Type: new  Abstract: Engineers construct state machine models from textual business descriptions. Unclear descriptions or misunderstandings may cause inconsistencies between a model and its description. Some inconsistencies involve cross-transition behavior and are therefore difficult for a large language model (LLM) to detect by directly comparing the model with its description. We propose iFAGE (inconsistency uncovering with FActs, Guidance, and Execution), an agent harness that supports LLMs in discovering behavioral inconsistencies in state machines through facts, guidance, and execution. Through model analysis, iFAGE provides the LLM with explicit facts about states, transitions, and path relations. It then guides the LLM with rules for generating structural and behavioral candidates separately and uses the results of applicable checks to support semantic review and report selection. Based on the publicly available data set, we evaluate iFAGE using four
    
[^14]: 6G-SBRM：从意识到优化的6G软件业务就绪模型

    6G-SBRM: 6G Software Business Readiness Model From Awareness to Optimization

    [https://arxiv.org/abs/2612.21948](https://arxiv.org/abs/2612.21948)

    该研究基于多源文献综述并借鉴CMMI提出了6G软件业务就绪模型（6G-SBRM），将关键成功因素、关键挑战及相应实践组织为从意识到优化的渐进式成熟度等级，为组织评估和提升6G软件业务就绪度提供结构化指导。

    

    背景：第六代（6G）网络有望支持智能化、分布式和软件密集型服务，从而创造新的商业机会。然而，技术不确定性、生态系统依赖性以及组织层面的挑战，使得新兴6G软件业务的就绪度评估变得复杂。现有研究在评估和提升此类就绪度方面提供的结构化指导十分有限。目标：本研究开发了一个初步的6G软件业务就绪模型（6G-SBRM），将关键因素和相关实践组织为渐进式的组织就绪等级。方法：通过多源文献综述（MLR）从学术文献和灰色文献中识别成功因素、挑战和最佳实践，并将这些发现综合为关键成功因素（CSF）和关键挑战（CCH），同时将相关实践映射到其中。借鉴能力成熟度模型集成（CMMI），五个……（摘要原文在此处被截断，推测为五个成熟度等级，与标题中“从意识到优化”的渐进层级相对应）。

    arXiv:2612.21948v1 Announce Type: new  Abstract: Context: Sixth-generation (6G) networks are expected to enable intelligent, distributed, and software-intensive services, creating new business opportunities. However, technological uncertainty, ecosystem dependencies, and organizational challenges complicate readiness for emerging 6G software businesses. Existing research provides limited structured guidance for assessing and improving such readiness.   Objective: This study develops a preliminary 6G Software Business Readiness Model (6G-SBRM) that organizes critical factors and associated practices into progressive organizational readiness levels.   Method: A multivocal literature review (MLR) identified success factors, challenges, and best practices from academic and grey literature. These findings were synthesized into critical success factors (CSFs) and critical challenges (CCHs), with associated practices mapped to them. Drawing on Capability Maturity Model Integration (CMMI), fiv
    
[^15]: SWE-Quant：在真实世界量化金融任务上对编码智能体进行基准测试

    SWE-Quant: Benchmarking Coding Agents on Real-World Quantitative Finance Tasks

    [https://arxiv.org/abs/2612.21946](https://arxiv.org/abs/2612.21946)

    该论文提出了首个面向量化金融工程的真实世界基准 SWE-Quant（涵盖 12 个机构级量化仓库的 200 个任务），揭示即使最强的前沿编码智能体也只能解决不到 60% 的任务，凸显了智能体在静默性量化缺陷检测上的重大不足。

    

    随着自主编码智能体在通用软件工程领域取得出色表现，它们在量化研究与交易系统中的应用日益广泛。与以显式崩溃形式显现的通用软件漏洞不同，量化缺陷往往悄无声息地失败：代码能够正常执行并产生看似合理的输出，却违反了数学、统计或经济学假设，从而损害研究的有效性与资本安全。然而，现有的仓库级基准测试主要聚焦于通用软件基础设施，量化工程的可靠性尚未得到衡量。为填补这一空白，我们提出了 SWE-Quant，一个基于 Pull Request 的基准测试，包含来自 12 个机构级量化仓库的 200 个真实世界 2026 年任务以及 26,847 个可执行测试，并在离线环境下采用“故障关闭”评分机制与经过审计的合约进行评估。在来自 8 个模型家族的 19 个模型中，即使是最强的前沿模型也只能解决不到 60% 的任务，其中 72.0% 的失败源于……

    arXiv:2612.21946v1 Announce Type: cross  Abstract: As autonomous coding agents achieve strong performance in general software engineering, they are increasingly adopted across quantitative research and trading systems. Unlike general software bugs that surface as explicit crashes, quantitative defects often fail silently: code executes and yields plausible outputs while violating mathematical, statistical, or economic assumptions, undermining research validity and capital safety. Yet existing repository-level benchmarks focus on general-purpose software infrastructure, leaving quantitative engineering reliability unmeasured. To fill this gap, we introduce SWE-Quant, a PR-grounded benchmark of 200 real-world 2026 tasks across 12 institutional quantitative repositories and 26,847 executable tests, evaluated offline under fail-closed grading with audited contracts. Across 19 models from 8 families, even the strongest frontier models resolve under 60% of tasks, with 72.0% of failures arisi
    
[^16]: 从检索到提示词构建：诊断单次通过式缺陷修复中的信息丢失

    From Retrieval to Prompt Construction: Diagnosing Information Loss in Single-Pass Bug Fixing

    [https://arxiv.org/abs/2612.21797](https://arxiv.org/abs/2612.21797)

    本文提出了一项诊断研究，系统分析单次通过式LLM缺陷修复中从检索到提示构建过程的信息丢失问题，并提出一种结合静态分析与排序检索代码实体的低成本单次通过方法，在SWE-bench Verified上取得了有前景的初步结果。

    

    仓库级缺陷修复旨在在指定仓库的上下文中生成正确的补丁。与现有每个实例需要发出数十次LLM调用的智能体系统不同，单次通过式缺陷修复只检索一次代码上下文、调用一次模型并生成一个补丁，因此成本可以低得多。有效的单次通过式方法需要正确的上下文：我们提出了针对基于LLM的单次通过式缺陷修复的检索设计诊断研究。我们利用该诊断来评估一种利用静态分析和排序来检索代码实体的单次通过式方法。最后，我们在SWE-bench Verified上评估了我们的单次通过式方法，取得了令人鼓舞的初步结果。

    arXiv:2612.21797v1 Announce Type: new  Abstract: Repository-level bug fixing aims to generate a correct patch within the context of a specified repository. Unlike existing agentic systems that issue tens of LLM calls per instance, single-pass bug fixing retrieves code context once, invokes the model once, and emits one patch, which can be much cheaper. Effective single-pass approaches need the right context: we present a diagnostic study of retrieval design for single-pass LLM-based bug fixing. We use this diagnostic to evaluate a single-pass approach that leverages static analysis and ranking to retrieve code entities. Finally, we evaluate our single-pass approach on SWE-bench Verified, with promising early results.
    
[^17]: Prenomen：利用姓名-性别词典对本地大语言模型进行条件化以推断作者性别

    Prenomen: Conditioning a Local LLM on Name-Gender Dictionaries to Infer Author Gender

    [https://arxiv.org/abs/2612.21792](https://arxiv.org/abs/2612.21792)

    Prenomen是一个开源流水线，它将本地大语言模型与姓名-性别词典的频次证据相结合来推断作者性别，并在词典证据充分时绕过模型，在五个黄金数据集上达到了与商业服务和GPT-4o相当甚至更优的准确率。

    

    Prenomen是一个开源流水线，它通过将本地部署的大语言模型（LLM）以姓名-性别词典的频次证据为条件，从姓名推断作者性别，并在该证据达到阈值时绕过模型直接输出。先前的研究将LLM与词典及商业服务作为替代方案进行比较；本研究则将这些数据来源结合起来，并在五个黄金标准数据集上衡量各自的贡献。在三项早期工具比较研究的公开黄金数据上，Prenomen在相同姓名上与Genderize和Gender API表现相当，在已回答姓名上达到94.0-97.9%的准确率；在完整姓名上，其表现介于最近公布的Gender API数据和GPT-4o之间。在Herrero-Solana等人（2026）的Wikidata数据集上，Prenomen中运行的每个模型（参数量从8B到27B）均达到0.941-0.954的宏F1分数，达到或超过该研究中评估的25个本地LLM中的最佳水平。在一个包含666,176名作者的个体层面黄金数据集上……（摘要原文在此处截断）

    arXiv:2612.21792v1 Announce Type: new  Abstract: Prenomen is an open-source pipeline that infers author gender from names by conditioning a locally served large language model (LLM) on the frequency evidence of name-gender dictionaries, and that bypasses the model when that evidence reaches a threshold. Prior work has compared LLMs with dictionaries and commercial services as alternatives; here the sources are combined and the contribution of each is measured on five gold sets. On the public gold data of three earlier tool comparisons, Prenomen matches Genderize and Gender API on identical names, at 94.0-97.9% accuracy on answered names, and on full names it stands between the most recently published Gender API figure and GPT-4o. On the Wikidata set of Herrero-Solana et al. (2026), every model run inside Prenomen, from 8B to 27B parameters, reaches a macro-$F_1$ of 0.941-0.954, at or above the best of the 25 local LLMs evaluated there. An individual-level gold set of 666,176 authors, b
    
[^18]: 从任务到项目：长时程软件工程智能体

    From Tasks to Projects: Long-Horizon Software Engineering Agents

    [https://arxiv.org/abs/2612.21569](https://arxiv.org/abs/2612.21569)

    该论文提出将软件工程智能体的评估从孤立任务扩展到长时程项目场景，发现智能体在自己先前工作基础上继续开发时成功率显著下降，且保留历史对话无法弥补这一差距。

    

    软件工程智能体现在已能够浏览代码仓库、运行测试，并解决许多真实的 GitHub 问题。然而，大多数评估方法将每个问题孤立地打分，并在事后丢弃智能体生成的补丁，而真实项目是不断累积的：今天的修改会制约明天的工作。本工作考察了当智能体必须在其已经产出的软件上持续开发时，情况会发生什么变化。我们在两个维度上比较评估协议：由谁生成下一个请求所基于的起始状态，以及先前被接受的行为是否会被再次检验。这两个维度将原本看似相似的设定区分开来。受控比较实验表明，当智能体在自己此前工作的基础上继续开发时，成功率显著下降，而保留此前的对话历史并不能弥合这一差距。沿着这些维度，我们梳理了运行时机制、训练方法和评估实践，并发现训练目前几乎完全局限于单个请求之内，而评估……

    arXiv:2612.21569v1 Announce Type: cross  Abstract: Software engineering agents can now navigate repositories, run tests, and resolve many real GitHub issues. Most evaluations, however, score each issue in isolation and discard the agent's patch afterward, whereas real projects accumulate: today's changes constrain tomorrow's work. This work examines what changes when an agent must keep working on software it has already produced. We compare evaluation protocols on two axes: who produces the state that the next request starts from, and whether behavior accepted earlier is checked again. The axes separate settings that otherwise look alike. Controlled comparisons show that agents succeed markedly less often when they build on their own earlier work, and that retaining the earlier conversation does not close this gap. Along these axes, we organize runtime mechanisms, training methods, and evaluation practice, and find that training remains almost entirely within single requests while eval
    
[^19]: AIRun（预印本）：一个面向故障驱动式 MCP 工具演进的生产级框架

    Preprint Open AIRun: A Production Framework for Failure-Driven MCP Tool Evolution

    [https://arxiv.org/abs/2612.21382](https://arxiv.org/abs/2612.21382)

    AIRun 是一个服务 eBay 消息基础设施的生产级 MCP 服务器，基于六个月运营经验提炼出“插桩—观察—诊断—修复—验证”的可复用故障驱动工程闭环，以针对 LLM 智能体调用工具时的特有失败模式持续演进 MCP 工具设计。

    

    AIRun 是一个生产环境中的数据访问服务器，它通过模型上下文协议（MCP）暴露 eBay 消息基础设施的可观测性能力，供一个由值班工程师使用的、基于大语言模型（LLM）的事故调查智能体调用。我们报告了构建与运营 AIRun 六个月的生产实践经验。部署过程中暴露出一系列在传统面向人类用户的 API 工作流中不易察觉、但会反复出现的智能体特有失败模式：智能体遗漏关键的查询约束条件、误解含义模糊的模式描述，以及在超时时静默失败。针对这些问题，我们通过一个可复用的工程闭环——插桩、观察、诊断、修复、验证——对 AIRun 进行持续演进，每当新故障出现时便重复该循环，并将其落实为五个部署里程碑：对工具使用进行插桩以提升智能体的可见性、按根因归类编目反复出现的故障、借助反模式示例迭代工具描述、为长时间运行的查询引入异步执行机制，以及……（原文摘要在此处截断）

    arXiv:2612.21382v1 Announce Type: cross  Abstract: AIRun is a production data-access server exposing observability capabilities for eBay's messaging infrastructure through the Model Context Protocol (MCP), used by an existing LLM-based incident investigation agent operated by on-call engineers. We report six months of production experience building and operating AIRun. Deployment exposed recurring agent-specific failure modes less visible in conventional human-facing API workflows: agents omitted critical query constraints, misinterpreted ambiguous schema descriptions, and failed silently on timeout. In response, we evolved AIRun through a reusable engineering loop - instrument, observe, diagnose, remediate, verify - repeated as new failures surface, applied as five deployment milestones: instrument tool use for agent visibility, catalog recurring failures by root cause, evolve tool descriptions with anti-pattern examples, introduce asynchronous execution for long-running queries, and 
    
[^20]: PostScore：衡量事故事后复盘质量及其与未来事故发生率的关系

    PostScore: Measuring Incident Postmortem Quality and Its Relationship to Future Incident Rates

    [https://arxiv.org/abs/2612.21360](https://arxiv.org/abs/2612.21360)

    提出PostScore框架，基于FACT四支柱的十三维量表利用LLM评判事故复盘报告质量，其综合评分在多个LLM评判模型间保持稳定，并与未来事故发生率存在关联。

    

    事故事后复盘（Postmortems）是团队从故障中学习的载体，然而目前尚无评估其质量的框架。基于微软十年间的事故记录，我们发现学习内容会在复盘报告的各个字段之间迁移，且已完成的字段仅表示输入了文本，并不代表分析是合理的，因此任何以字段为依据的代理指标追踪的只是撰写习惯而非分析质量。我们提出PostScore——一个面向事故复盘数据的质量评估框架。PostScore在FACT支柱（事实Facts、分析Analysis、清晰度Clarity、可迁移性Transfer）下应用十三维锚定式评分量表，通过带三值充分性门控的独立评判调用对每个维度进行评分，并将各维度得分归约为一个质量综合分。在三个LLM评判模型家族中，PostScore综合分保持稳定（Pearson r ≥ 0.85），且13个维度中有7个达到良好一致性。PostScore所引用的证据与……（原文摘要在此处截断）

    arXiv:2612.21360v1 Announce Type: new  Abstract: Postmortems are the artifacts through which teams learn from failures, yet no framework exists for assessing their quality. On a decade of incident records at Microsoft, we find that the learning content migrates across postmortem fields, and a completed field merely indicates that text was entered, not that the analysis is sound, so any proxy keyed to fields tracks authoring convention rather than analysis quality. We propose PostScore, a quality assessment framework for incident postmortem data. PostScore applies a thirteen-dimension anchored rubric under the FACT pillars (Facts, Analysis, Clarity, Transfer), scoring each dimension in an independent judge call under a three-valued sufficiency gate, and reduces the per-dimension scores to a quality composite. Across three LLM judge families, the PostScore composite is stable (Pearson $r \geq 0.85$) and 7 of 13 dimensions reach good agreement. PostScore cites evidence consistent with a h
    
[^21]: LUA：基于流式单元测试的大型代码模型功能对齐

    LUA: Functional Alignment of Large Code Models with Streaming Unit Tests

    [https://arxiv.org/abs/2612.21273](https://arxiv.org/abs/2612.21273)

    本文提出LUA方法，将课程学习重新构想为单元测试选择问题，并通过轻量级的测试难度学习层从持续生成的流式单元测试池中识别最具信息量的测试，从而实现大型代码模型更有效的强化学习对齐。

    

    大型代码模型（LCMs）在解决实际软件工程任务方面展现出强大的性能。然而，生成的代码可能无法完全符合用户的规格说明，这促使研究者通过基于强化学习（RL）的微调来进行进一步的对齐。近期针对大型代码模型的强化学习微调方法利用了代码特有的属性，特别是可执行属性，即通过单元测试执行的反馈来优化模型。然而，现有方法仅使用有限的单元测试集合。在本文中，我们通过将课程学习重新构想为一个单元测试选择问题，研究如何有效利用大量的单元测试。先前的工作将课程学习用于按难度对训练问题进行排序，而我们则利用它从大量持续生成的测试池中识别出具有高信息量的单元测试。为此，我们提出了一个轻量级的测试难度学习层，用于估计各个单元测试的信息量。

    arXiv:2612.21273v1 Announce Type: cross  Abstract: Large code models (LCMs) have shown strong performance in solving practical software engineering tasks. However, the generated code may not fully align with the user's specification, motivating further alignment steps through reinforcement learning (RL) based finetuning. Recent RL-based finetuning methods for LCMs exploit code-specific properties, particularly the executable property, by using feedback from unit test executions. Yet, existing methods use a limited set of unit tests. In this paper, we investigate how to effectively leverage a large number of unit tests by rethinking curriculum learning as a unit test selection problem. Whilst prior work has applied curriculum learning to order training problems by difficulty, we utilize it to identify informative unit tests from a large continuously generated pool. To this end, we propose a lightweight test-difficulty learning layer that estimates the informativeness of individual unit 
    
[^22]: 超越评判结果：利用规范驱动的证据强化LLM代码评审者

    Beyond the Verdict: Strengthening LLM Code Judges with Specification-Driven Evidence

    [https://arxiv.org/abs/2612.21269](https://arxiv.org/abs/2612.21269)

    提出了一种无需训练的TopDown方法（TDM），通过让规范预测智能体与代码追踪智能体在不接触对方答案的条件下进行双向反馈和可靠性加权的差异分析，利用规范驱动的证据增强LLM代码评审者识别细微功能缺陷的能力。

    

    无参考的大语言模型（LLM）评审者可以在无需执行代码、测试套件或参考实现的情况下评估代码的正确性。然而，由于它们依赖对候选程序的解读，容易忽视细微的功能缺陷。受感知决策和自顶向下程序理解的启发，我们提出了TopDown方法（TDM），这是一种无需训练的方法，通过规范驱动的证据来强化现有的LLM代码评审者。TDM将预期程序行为与模拟执行相分离：仅基于规范的智能体为具体输入预测预期输出，而代码追踪智能体在不实际执行程序的情况下推断相应的程序输出。当两者出现差异时，会触发双向反馈机制，使双方在无法访问对方答案的情况下重新评估各自的输出。持续存在的差异会根据其估计的可靠性进行加权，并纳入评审者的原始……

    arXiv:2612.21269v1 Announce Type: cross  Abstract: Reference-free large language model (LLM) judges assess code correctness without execution, test suites, or reference implementations. However, their reliance on interpreting candidate programs makes them susceptible to overlooking subtle functional defects. Inspired by perceptual decision-making and top-down program comprehension, we propose the TopDown method (TDM), a training-free approach that strengthens existing LLM code judges through specification-driven evidence. TDM separates expected program behavior from simulated execution: specification-only agents predict expected outputs for concrete inputs, while code-tracing agents infer the corresponding program outputs without execution. Discrepancies trigger bidirectional feedback, allowing both sides to reassess their outputs without access to the opposing answer. Persistent discrepancies are weighted according to their estimated reliability and incorporated into the judge's origi
    
[^23]: 保持更新：Unity游戏中第三方依赖的实证研究

    Keep Me Updated: An Empirical Study of Third-Party Dependencies in Unity Games

    [https://arxiv.org/abs/2612.21120](https://arxiv.org/abs/2612.21120)

    本文开发了GameBOM工具，首次对Google Play上40,000个Unity游戏的第三方依赖进行跨Unity、C#、Android和C/C++四个生态系统的大规模分析，发现依赖平均落后最新版本约两年，且近80%的游戏仍受已知安全漏洞影响。

    

    使用Unity构建的游戏在广告、支付和多人游戏功能方面严重依赖第三方代码，然而人们对这些依赖在被纳入已发布游戏之后如何演化，以及它们会暴露哪些安全缺陷知之甚少。我们首次对Unity游戏中的第三方依赖进行了大规模研究。这些依赖跨越多个生态系统，包括Unity包、C#、Android和C/C++库，且来自一个生态系统的依赖本身可能会引入另一个生态系统中的依赖。我们开发了GameBOM，它能够跨这四个生态系统重建已发布游戏的完整依赖树，并测试游戏自身的编译代码，以确定已知和此前未公开披露的安全漏洞是否仍然存在。我们将GameBOM应用于Google Play上40,000个Unity游戏的196,777个版本。我们发现依赖通常比其最新版本落后约两年，且79.3%的游戏受到……（摘要在此处截断）

    arXiv:2612.21120v1 Announce Type: new  Abstract: Games built with Unity depend heavily on third-party code for advertising, payments, and multiplayer, yet little is known about how these dependencies evolve after they are incorporated into shipped games or what security flaws they expose. We present the first large-scale study of third-party dependencies in Unity games. These dependencies span multiple ecosystems, including Unity packages, C#, Android, and C/C++ libraries, and a dependency from one ecosystem can itself bring in dependencies from another. We develop GameBOM, which reconstructs the complete dependency tree of a shipped game across these four ecosystems and tests the game's own compiled code to determine whether known and previously unannounced security flaws remain present. We apply GameBOM to 196,777 versions of 40,000 Unity games on Google Play. We find that dependencies are typically about two years behind their newest releases and that 79.3% of games are affected by 
    
[^24]: AI应该写多少代码？用Rust重写TeX的经验教训

    How Much Should the AI Write? Lessons from Rewriting TeX in Rust

    [https://arxiv.org/abs/2612.21108](https://arxiv.org/abs/2612.21108)

    本文通过将pdfTeX从Pascal文学编程方言WEB重写为Rust的案例研究，对比了基于规则的语法制导翻译加AI精修与端到端AI直接翻译两种策略，为AI在遗留软件现代化中应承担多少编写工作提供了实践经验。

    

    随着AI智能体在理解和生成代码方面的能力日益增强，它们为遗留软件的现代化改造提供了新的机遇——这类软件因过于关键而无法弃用，又因手动重写成本过高而难以更新。我们展示了一个使用AI智能体对pdfTeX进行现代化的案例研究，pdfTeX至今仍广泛应用于科学出版领域，但其核心仍以WEB实现——这是一种可追溯至20世纪80年代初的Pascal文学编程方言。我们的目标是在保留与原引擎完全兼容的前提下，生成可维护性更佳的重写版本。我们比较了两种AI辅助翻译策略：(1) 基于规则的方法，先使用词法分析器和语法分析器进行语法制导翻译，再进行针对性的AI辅助精修；(2) 端到端方法，由AI智能体直接将源代码翻译为地道的Rust代码。我们从人工工作量、AI token使用量、运行时性能和可维护性等方面对两种方法进行了评估。

    arXiv:2612.21108v1 Announce Type: new  Abstract: As AI agents become increasingly capable of understanding and generating code, they offer a new opportunity to modernize legacy software that is too critical to retire yet too costly to rewrite manually. We present a case study of using AI agents to modernize pdfTeX, which remains widely used in scientific publishing but whose core is still implemented in WEB, a literate-programming dialect of Pascal dating back to the early 1980s. Our goal is to produce a rewrite that preserves full compatibility with the original engine while improving maintainability. We compare two AI-assisted translation strategies: (1)~a rule-based approach that uses a lexer and parser for syntax-directed translation, followed by targeted AI-assisted refinement; and (2)~an end-to-end approach in which an AI agent directly translates the source into idiomatic Rust. We evaluate the two approaches in terms of human effort, AI token usage, runtime performance, and main
    
[^25]: Rust crate 的独立重建：一项实证研究

    Independent Rebuilding of Rust Crates: An Empirical Study

    [https://arxiv.org/abs/2612.21103](https://arxiv.org/abs/2612.21103)

    该研究对 crates.io 上 20,000 个 Rust 包发布版本进行了大规模独立重建实验，发现仅 10.3% 能逐字节复现、68.6% 的重建在比较前即失败，并系统分析了差异的成因。

    

    XZ Utils 后门事件表明，官方源码发布归档可能包含项目代码仓库中不存在的内容。Rust 包同样以源码归档的形式通过 crates.io 分发，然而这些已发布的工件是否与公开源代码相符并未得到验证。独立重建通过重新打包公开源代码并将结果与已发布工件进行比较来验证这种对应关系，但目前尚无系统性研究考察自动化独立重建能够复现多少 crates.io 工件，以及无法复现时差异来自何处。我们从 crates.io 中按下载量分层抽样了 20,000 个发布版本，使用 OSS-Rebuild 进行重建，分析重建工件与发布工件之间的每一处差异，并通过在调整后的条件下重新打包来检验我们的解释。仅有 10.3% 的发布版本能够逐字节复现；68.6% 的运行在比较之前即告中止，主要发生在定位源代码的过程中。

    arXiv:2612.21103v1 Announce Type: new  Abstract: The XZ Utils backdoor showed that official source release archives can contain content absent from the project's repository. Rust packages are likewise distributed as source archives through crates.io, yet whether these published artifacts correspond to the public source code is not verified. Independent rebuilding verifies this correspondence by repackaging the public source and comparing the result with the published artifact, but no systematic study has examined how many crates.io artifacts automated independent rebuilding can reproduce, or where differences come from when it cannot. We sample 20,000 releases from crates.io, stratified by download count, rebuild them with OSS-Rebuild, analyze each difference between rebuilt and published artifacts, and test our explanations by repackaging under adjusted conditions. Only 10.3% of releases are reproduced byte for byte; 68.6% of runs stop before comparison, mostly while locating the sour
    
[^26]: Dragstrip：在通过率接近饱和时衡量编码智能体的 GPU 优化能力

    Dragstrip: Measuring GPU Optimization by Coding Agents as Pass Rates Approach Saturation

    [https://arxiv.org/abs/2612.21036](https://arxiv.org/abs/2612.21036)

    该论文提出 Dragstrip 基准，要求编码智能体将 258 个 OpenMP C++ 程序移植为 CUDA 并在 H100 上全程计时评估，揭示出高通过率掩盖了巨大优化差距——顶级模型通过率相近（95-97%）但十倍加速覆盖率差异悬殊（29%-59%）。

    

    高通过率可能掩盖所生成 GPU 程序在速度上的巨大差异。我们提出了 Dragstrip，一个要求编码智能体将 258 个 OpenMP C++ 程序移植为 CUDA 的基准测试。其公开评分器在隐藏输入上检查输出结果，并在 NVIDIA H100 上将每次提交的运行时间与直接的 CUDA 移植版本进行对比计时。计时覆盖整个程序，包括主机计算和数据传输。我们评估了十五种模型-智能体配置。通过率是智能体解决任务的比例，而加速比覆盖率是其同时超过目标加速比的任务比例。每个任务都存在能通过测试的提交，但只有 169 个任务存在加速比超过 10 倍的提交。通过率最高的四种配置解决了 95-97% 的任务，但其十倍加速覆盖率却介于 29% 到 59% 之间。Astra 6.2 比 Sol 6.1 少通过一个任务，但在 153 个任务上超过 10 倍加速，而 Sol 仅为 74 个。此外，Astra 在 246 个任务中的 232 个上取得了更高的加速比。

    arXiv:2612.21036v1 Announce Type: cross  Abstract: A high pass rate can hide large differences in the speed of generated GPU programs. We introduce Dragstrip, a benchmark that asks coding agents to port 258 OpenMP C++ programs to CUDA. Its public grader checks outputs on hidden inputs and times each submission against a direct CUDA port on an NVIDIA H100. Timing covers the entire program, including host computation and data transfers. We evaluate fifteen model-agent configurations. Pass rate is the fraction of tasks an agent solves, and speedup coverage is the fraction on which it also exceeds a target speedup. Every task has a passing submission, but only 169 have one with a speedup above $10\times$. The four configurations with the highest pass rates solve 95-97% of tasks, yet their tenfold coverage ranges from 29% to 59%. Astra 6.2 passes one fewer task than Sol 6.1 but exceeds $10\times$ on 153 tasks, compared with 74 for Sol. Astra also achieves a higher speedup on 232 of the 246 
    
[^27]: 软件专业人士与人工智能：是思维伙伴还是人类推理的替代品？

    Software Professionals and AI: A Thinking Partner or a Substitute for Human Reasoning?

    [https://arxiv.org/abs/2612.21032](https://arxiv.org/abs/2612.21032)

    通过对30个国家239名软件专业人员的调查发现，尽管大多数人认为AI提升了他们的技术理解与问题解决能力，但也有不少人承认会在未完全理解任务的情况下完成工作。

    

    软件工程中的人机协作究竟是在帮助专业人员成为更好的问题解决者，还是仅仅让他们更容易在不完全理解任务的情况下完成工作？随着人工智能成为日常软件开发的一部分，了解专业人员如何参与技术推理并评估生成的解决方案变得尤为重要。为了探究这一关系，我们调查了来自30个国家的239名软件专业人员，涵盖了不同的AI使用频率。我们研究了两个问题：专业人员如何看待AI对其技术理解、问题解决和批判性评估实践的影响，以及这些认知如何随使用频率而变化。我们的研究结果表明，大多数参与者认为AI提升了他们的技术理解和问题解决能力，但也有许多人承认曾在未完全理解的情况下完成任务，并且在技术细节上投入的精力有所减少。

    arXiv:2612.21032v1 Announce Type: new  Abstract: Is human-AI collaboration in software engineering helping professionals become better problem solvers, or simply making it easier to complete tasks without fully understanding them? As AI becomes part of everyday software development, understanding how professionals engage with technical reasoning and evaluate generated solutions becomes important. To investigate this relationship, we surveyed 239 software professionals from 30 countries, capturing different levels of AI usage frequency. We investigated two research questions: how professionals perceive AI's influence on their technical understanding, problem solving, and critical evaluation practices, and how these perceptions vary with usage frequency. Our findings show that most participants perceive improvements in technical understanding and problem solving, although many also acknowledge completing tasks without fully understanding them and spending less effort on technical details
    
[^28]: GlassVM：面向异构虚拟机的协商式且有界的实验证据

    GlassVM: Negotiated and Bounded Experimental Evidence for Heterogeneous Virtual Machines

    [https://arxiv.org/abs/2612.20952](https://arxiv.org/abs/2612.20952)

    GlassVM 提出一个机器无关的证据接口，通过在执行前协商观测内容并增量消费有界证据，使异构虚拟机实验的证据存储量相比完整记录减少约两个数量级，同时保留了机器特定语义。

    

    研究可执行程序的实验需要在特定机器、配置和输入条件下的行为证据。在多次运行中，保留每一个事件或每一帧的代价可能十分高昂，而如果缺少对所请求与所交付内容的说明，缺失的证据又会带来歧义。GlassVM 并不对机器本身进行标准化，而是对实验向机器提问的方式进行标准化。它提供了一个与机器无关的证据接口，并配有可插拔的捆绑包以保留机器特定的语义。调用者在执行前协商所需观测内容，在执行过程中增量地消费选定的证据，并在事后检查证据的履行情况。我们在 CHIP-8、PICO-8 和 TIC-80 的实现上对 GlassVM 进行了评估。在 90 个程序中，选定事件与帧指纹共产生了 0.221 GiB 的逻辑证据，而记录所有归一化事件和完整帧则需 27.57 GiB。在运行时长增加超过 1000 倍的情况下，在线精简机制的峰值内存占用约为 5 至 6 MiB。

    arXiv:2612.20952v1 Announce Type: new  Abstract: Experiments studying executable programs require evidence of behavior under specified machine, configuration, and input conditions. Across many runs, retaining every event or frame can be costly, while missing evidence is ambiguous without an account of what was requested and delivered. GlassVM does not standardize the machines; it standardizes how experiments ask questions of them. It provides a machine-independent evidence interface with pluggable bundles that retain machine-specific semantics. Callers negotiate observations before execution, consume selected evidence incrementally, and inspect fulfillment afterward. We evaluate GlassVM on CHIP-8, PICO-8, and TIC-80 implementations. Across 90 programs, selected events and frame fingerprints produced 0.221 GiB of logical evidence, compared with 27.57 GiB for all normalized events and full frames. Over a 1,000-fold increase in run length, online reduction used about 5 to 6 MiB peak proce
    
[^29]: 精化裸指针：不安全Rust的智能体验证

    Raw Pointers, Refined: Agentic Verification of Unsafe Rust

    [https://arxiv.org/abs/2612.20917](https://arxiv.org/abs/2612.20917)

    该论文提出Centrifuge系统，利用AI智能体为Rust核心库中不安全的裸指针操作自动开发追踪空间来源的精化类型契约并进行验证，从而将传统上依赖人工专家注释、难以规模化的内生验证方法变得切实可行。

    

    Rust表明，几乎可以在不牺牲内存安全的前提下构建极快的系统软件。之所以说“几乎”，是因为现实世界的Rust构建在使用不安全裸指针操作的基础crate之上，而这些操作超出了Rust编译器的管辖范围。内生验证是一种经典的补救方法，它从刻画底层原语安全用法的契约出发，检查构建在其上的代码是否满足这些契约，但这种方法历史上一直难以规模化，因为它需要人类专家 painstaking 地用详细的契约和不变量对代码进行注释。我们提出了Centrifuge，它利用AI智能体扭转了这种成本效益分析。首先，我们为Rust的core和alloc库开发了精化类型契约，用于跟踪裸指针的空间来源（spatial provenance），捕捉诸如越界指针运算、零大小访问和溢出等微妙问题。其次，我们展示了……

    arXiv:2612.20917v1 Announce Type: cross  Abstract: Rust shows that it is possible to build blisteringly quick systems software almost without sacrificing memory safety. Almost, because real-world Rust builds upon foundational crates that use unsafe raw-pointer operations which fall outside the purview of the Rust compiler. Endogenous verification, which starts with contracts that characterize the safe usage of low-level primitives and checks that the code built on top of them satisfies the contracts, is a classical remedy, but has historically been hard to scale, as it required human experts to painstakingly annotate the code with detailed contracts and invariants. We present Centrifuge, which uses AI agents that flip this cost-benefit analysis. First, we develop refinement type contracts for Rust's core and alloc libraries that track the spatial provenance of raw pointers, capturing subtleties such as out-of-bounds pointer arithmetic, zero-sized accesses and overflow. Second, we show 
    
[^30]: SORCERER：一种推导情境化法律需求的系统化方法

    SORCERER: A Systematic Methodology For Deriving Contextual Legal Requirements

    [https://arxiv.org/abs/2612.20907](https://arxiv.org/abs/2612.20907)

    该论文提出SORCERER方法，通过结合先例感知的案例选择、基于案例摘要实践的专家标注和大语言模型辅助提取，实现了从普通法判例中系统化地推导适用于用户特定情境的法律需求。

    

    随着AI智能体在税务申报和遗产规划等具有法律影响的日常任务中为用户提供越来越多的支持，捕捉适用于用户具体情况的法律需求变得日益重要。现有的法律需求工程研究主要集中在成文法上，例如GDPR。而判例法相对较少被探索，部分原因在于司法判决很难被操作化为需求。然而，判例法正是一般法律原则被应用于特定事实情境之处，因此它能够揭示哪些需求适用于特定的用户和情境。为了填补这一空白，我们提出了SORCERER，这是一种在普通法法域中从判例法推导情境化法律需求的系统化方法。SORCERER结合了具备先例意识的案例选择、基于案例摘要实践的经验证的专家标注，以及LLM辅助的法律问题、规则及其适用情形的提取。

    arXiv:2612.20907v1 Announce Type: new  Abstract: As AI agents increasingly support users in everyday tasks with legal implications, such as tax filing and estate planning, there is a growing need to capture legal requirements that apply to users' specific circumstances. Existing work on legal requirements engineering has focused primarily on statutory law, such as the GDPR. Case law remains comparatively underexplored, in part because judicial decisions are difficult to operationalize as requirements. Yet case law is where general legal principles are applied to specific factual contexts, and it can therefore inform which requirements apply to a particular user and situation. To address this gap, we propose SORCERER, a systematic methodology for deriving contextual legal requirements from case law in common-law jurisdictions. SORCERER combines precedent-aware case selection, expert annotation grounded in case-briefing practice, and LLM-assisted extraction of legal issues, rules, and th
    
[^31]: EcoCodes：面向机器学习工作负载的相位感知、按进程能耗与碳排放测量

    EcoCodes: Phase-Aware, Per-Process Energy and Carbon Measurement for Machine Learning Workloads

    [https://arxiv.org/abs/2612.20837](https://arxiv.org/abs/2612.20837)

    EcoCodes 是一个开源工具，能够按进程测量机器学习工作负载的能耗与碳排放，并将测量结果与训练或推理的具体阶段（如前向传播、优化器步骤、prefill、decode）关联起来，弥补了现有工具只能报告整机总能耗的不足。

    

    训练和服务机器学习模型消耗大量能源，然而开发者很少知道自己的任务究竟使用了多少能源，以及这些能源消耗在哪里。大多数测量工具只报告整个机器的单一数字，这将工作负载与主机上运行的其他所有进程混在一起，并且无法说明是训练或推理的哪个阶段造成了能耗。我们提出了 EcoCodes，这是一个开源工具，能够测量单个程序及其子进程的能耗，并将每次测量与程序当前所处的阶段相关联。EcoCodes 读取 Linux、macOS、Windows 和 NVIDIA GPU 上可用的硬件能耗计数器，并为被监控的进程分配它们在 CPU、内存和 GPU 能耗中所占的份额。它提供了一个轻量级的 Python SDK，带有针对七个框架（包括 HuggingFace Transformers、PyTorch Lightning 和 vLLM）的现成回调函数，可以用前向传播、优化器步骤、prefill 或 decode 等阶段标签来标注测量结果。

    arXiv:2612.20837v1 Announce Type: cross  Abstract: Training and serving machine learning models consumes a great deal of energy, yet developers rarely know how much of it their own job uses or where it goes. Most measurement tools report a single number for the whole machine, which mixes the workload with everything else running on the host and says nothing about which phase of training or inference was responsible. We present EcoCodes, an open-source tool that measures the energy of one program and its child processes and ties each measurement to the phase the program is in. EcoCodes reads the hardware energy counters available on Linux, macOS, Windows, and NVIDIA GPUs, and gives the monitored processes their share of CPU, memory, and GPU energy. A lightweight Python SDK, with ready-made callbacks for seven frameworks including HuggingFace Transformers, PyTorch Lightning, and vLLM, labels the measurements with phases such as the forward pass, the optimizer step, prefill, or decode. Re
    
[^32]: NetLife：检测长时运行物联网软件中的资源生命周期错误

    NetLife: Detecting Resource Lifetime Bugs in Long-Running IoT Software

    [https://arxiv.org/abs/2612.20716](https://arxiv.org/abs/2612.20716)

    NetLife是一个免构建的C/C++物联网软件资源生命周期错误分析工具，它通过可复用契约编码异构资源语义、结合故障感知的路径追踪与LLM验证器过滤误报，在20个生产项目中发现了45个此前未知的漏洞。

    

    长时运行的物联网软件在管理来自有限内存、描述符表、数据包池和RTOS对象的资源时，会反复经历故障与恢复路径。这些路径上的生命周期错误会不断累积，最终导致资源耗尽和服务不可用。大规模检测十分困难，因为物联网代码难以构建以用于分析，其管理的资源类型是现有分析工具所未能建模的，且资源操作往往被封装在项目自定义的辅助函数中。我们提出了NetLife，一个面向C和C++物联网软件的免构建资源生命周期分析器。NetLife将异构资源语义编码为可复用的契约，推断项目级别的资源获取、释放和所有权汇聚摘要，并通过故障感知的路径细化在控制流图上追踪资源义务。随后由LLM验证器审查候选结果以减少误报。在20个生产级项目中，NetLife发现了45个此前未知的生命周期错误。

    arXiv:2612.20716v1 Announce Type: new  Abstract: Long-running IoT software repeatedly exercises failure and recovery paths while managing resources drawn from bounded memory, descriptor tables, packet pools, and RTOS objects. Lifetime errors on these paths can accumulate into resource exhaustion and service unavailability. Detection at scale is difficult because IoT code is hard to build for analysis, manages resource kinds that existing analyzers do not model, and wraps resource operations in project-defined helpers. We present NetLife, a build-free resource-lifetime analyzer for C and C++ IoT software. NetLife encodes heterogeneous resource semantics in reusable contracts, infers project-level acquire, release, and ownership-sink summaries, and tracks resource obligations over control-flow graphs with failure-aware path refinement. An LLM verifier then reviews the resulting candidates to reduce false positives. Across 20 production projects, NetLife discovers 45 previously unknown li
    
[^33]: 结构化 Comp-UT：面向仓库级软件工程的回归感知组合式单元测试与执行门控验证

    Structured Comp-UT: Regression-Aware Compositional Unit Tests and Execution-Gated Verification for Repository-Level Software Engineering

    [https://arxiv.org/abs/2612.20535](https://arxiv.org/abs/2612.20535)

    该论文提出Structured Comp-UT框架，通过盲式三层原子单元测试合成、分支覆盖优先级重置与执行门控字典序平局决胜机制，在SWE-bench Pro任务上实现回归感知的仓库级补丁验证，将有效补丁的假阴性率降低一半。

    

    当参考修复可用时，离线执行引导的补丁验证可支持历史PR审计、基准构建与偏好标注，因为候选补丁必须在解决问题的同时不破坏未触及的既有行为。扁平的多调用LLM测试生成器会抬高有效补丁的错误拒绝率，并遗漏回归不变量；经典的测试最小化方法在分支达到饱和后即停止，AST变异无法在容器重放中摊销成本，而神经验证器则缺乏执行层面的基础支撑。我们提出Structured Comp-UT，将盲式三层原子合成（单测、成对、回归三种角色）与超越饱和点的经典附加分支覆盖优先级重置（Cov-Reset，作用于被修改文件的分支出口）相结合，并在封闭AST体上采用执行门控的字典序平局决胜机制（LexTie(7B)）。在43个SWE-bench Pro任务（39个匹配成功）上的580个四层补丁的实验中，盲式角色分离相比扁平方法将有效补丁的假阴性率降低了一半。

    arXiv:2612.20535v1 Announce Type: new  Abstract: Offline execution-guided patch verification supports historical PR auditing, benchmark curation, and preference labeling whenever a reference fix is available, since candidate patches must resolve issues without breaking untouched behavior. Flat multi-call LLM test generators inflate valid-patch false rejections and omit regression invariants; classical minimization halts at branch saturation, AST mutation fails to amortize in container replays, and neural verifiers lack execution grounding. We introduce Structured Comp-UT, pairing Blind Three-Layer Atomic Synthesis (Single, Pair, Reg roles) with classical additional branch-coverage prioritization reset past saturation (Cov-Reset) over modified-file branch exits and Execution-Gated Lexicographic Tie-Breaking (LexTie(7B)) over enclosing AST bodies. Across 580 four-tier patches on 43 SWE-bench Pro tasks (39 matched), blind role separation halves valid-patch false-negative rates versus flat
    
[^34]: SWE-OpenHarmony：面向OpenHarmony应用实现的AI编程智能体基准测试

    SWE-OpenHarmony: Benchmarking AI Coding Agents for Implementing OpenHarmony Apps

    [https://arxiv.org/abs/2612.20489](https://arxiv.org/abs/2612.20489)

    该论文提出HomeTrans跨生态系统基准构建协议，将Android源码与运行时证据转换为OpenHarmony原生任务包（含UI Base、公共Spec、评估器和黄金实现），从而构建了首个评测AI编程智能体实现OpenHarmony应用能力的基准SWE-OpenHarmony。

    

    成熟移动平台上的基准测试可以从应用及其开发历史中恢复可执行任务。新兴平台往往缺乏这些历史，然而每个应用任务都需要一个可运行的脚手架、一份对智能体可见的行为契约、可在设备上执行的测试以及一个经过验证的实现。我们将这一相互关联的集合称为任务包，将其契约称为公共Spec（规范）。构建任务包的代价很高，因为正确性必须通过设备级的GUI工作流来验证。我们提出了HomeTrans，这是一种跨生态系统的基准构建协议，能够将Android的源代码和运行时证据转换为OpenHarmony原生的任务包。该协议包含四个阶段：对齐UI、提取功能点与需求、生成Hypium测试，以及采用测试驱动开发来构建UI Base、公共Spec、评估器和黄金实现。只有当每个功能点测试都能到达其目标控件、在黄金实现上通过，该任务才会被采纳……

    arXiv:2612.20489v1 Announce Type: cross  Abstract: Benchmarks on mature mobile platforms can recover executable tasks from applications and development histories. Emerging platforms often lack these histories, yet each application task requires a runnable scaffold, an agent-visible behavioral contract, device-executable tests, and a verified implementation. We call this linked set a task package and its contract the public Spec. Building it is costly because correctness must be exercised through device-level GUI workflows. We present HomeTrans, a cross-ecosystem benchmark-construction protocol that transfers Android source and runtime evidence into target-native OpenHarmony task packages. Its four phases align the UI, extract functional points and requirements, generate Hypium tests, and use test-driven development to construct a UI Base, public Spec, evaluator, and gold implementation. A task is admitted only when every functional-point test reaches its target control, passes on gold,
    
[^35]: InfraMaint：编码智能体能否维护低资源AI基础设施？

    InfraMaint: Can Coding Agents Maintain Low-Resource AI Infrastructure?

    [https://arxiv.org/abs/2612.20437](https://arxiv.org/abs/2612.20437)

    该论文提出首个面向昇腾NPU低资源AI基础设施的仓库级维护基准InfraMaint（含157个任务、9个仓库、4个技术栈层），揭示当前编码智能体平均仅能解决29%的任务，并将失败根源系统性地定位于设备端NPU语义、多文件分散编辑、平台构建运行时约束及跨层定位搜索缺陷。

    

    编码智能体在基于GPU的AI基础设施上进展迅速，但其在NPU等低资源加速器上的有效性仍不清楚。现有基准大多评估孤立的内核或成熟的GPU代码仓库，对这些平台的实际维护工作缺乏评估。因此，我们提出了InfraMaint，这是一个昇腾NPU生态系统中的仓库级基准，包含157个经过验证的任务，覆盖九个仓库和四个技术栈层。在八种配置下，智能体平均仅解决29.0%的实例，最强配置达到34.4%。诊断分析揭示了显著的跨层定位缺陷：提供标准编辑位置可将解决率提高8.8个百分点，但仍有62.2%的运行无法解决。进一步的失败分析将这些持续存在的错误归因于设备端NPU语义、分散的多文件编辑、平台构建与运行时约束以及搜索能力不足。

    arXiv:2612.20437v1 Announce Type: new  Abstract: Coding agents have progressed rapidly on GPU-based AI infrastructure, yet their effectiveness on low-resource accelerators such as NPUs remains unclear. Existing benchmarks mostly evaluate isolated kernels or mature GPU repositories, leaving real-world maintenance on these platforms largely unevaluated. Therefore, we introduce InfraMaint, a repository-level benchmark in the Ascend NPU ecosystem comprising 157 verified tasks across nine repositories and four stack layers. Across eight configurations, agents resolve only 29.0\% of instances on average, with the strongest reaching 34.4\%. Diagnostic analysis reveals sharp cross-layer localization deficits, where supplying oracle edit locations raises resolution by 8.8 percentage points yet still leaves 62.2\% of runs unresolved. Further failure analysis traces these persistent errors to on-device NPU semantics, dispersed multi-file edits, platform build and runtime constraints, and search-h
    
[^36]: α-Smith：面向智能体框架的工作流级模糊测试

    $\alpha$-Smith: Workflow-Level Fuzzing for Agent Frameworks

    [https://arxiv.org/abs/2612.20320](https://arxiv.org/abs/2612.20320)

    α-Smith是首个面向智能体框架的工作流级生成式模糊测试技术，通过生成多样化工作流并实例化为等效的智能体应用，能够发现现有单API隔离测试所忽略的API交互类缺陷。

    

    智能体应用构建在智能体框架之上，这些框架提供可复用的API作为构建模块。开发者通常先设计一个智能体工作流（即应用逻辑的高层蓝图），然后通过组合框架API将其实现为可执行的智能体应用。因此，智能体框架中的缺陷会严重损害智能体应用的可靠性。然而，现有的针对智能体框架的模糊测试工具主要对单个API进行孤立测试，类似于单元测试，因此忽略了由API交互引起的缺陷。我们提出α-Smith，这是首个面向智能体框架的工作流级生成式模糊测试技术。类似于系统级测试，它生成多样化的工作流，并将其实例化为等效的智能体应用，从而测试更广泛的框架API交互。α-Smith引入了一种统一的工作流语言，能够捕获异构智能体框架中的通用机制……

    arXiv:2612.20320v1 Announce Type: cross  Abstract: Agent applications are built on top of agent frameworks, which provide reusable APIs as building blocks. Developers typically design an agent workflow, a high-level blueprint of the application logic, and implement it as an executable agent application by composing framework APIs. Bugs in agent frameworks can thus severely compromise the reliability of agent applications. However, existing fuzzers for agent frameworks primarily target individual APIs in isolation, much like unit testing, and thus overlook bugs arising from API interactions. We propose $\alpha$-Smith, the first workflow-level generation-based fuzzing technique for agent frameworks. Analogous to system-level testing, it generates diverse workflows and instantiates them as equivalent agent applications, thus exercising a wider range of framework API interactions. $\alpha$-Smith introduces a unified workflow language that captures common mechanisms across heterogeneous age
    
[^37]: 参考架构真的有效吗？一项基于从业者意见的研究议程

    Do Reference Architectures Deliver? A Practitioner-Informed Research Agenda

    [https://arxiv.org/abs/2612.20303](https://arxiv.org/abs/2612.20303)

    该论文将三十年的文献证据分析与九位行业从业者的访谈相结合，识别出参考架构领域的六个知识缺口和五个优先事项，并据此提出了一个基于证据、贴合从业者实际需求的研究议程，以促进参考架构在工业界的真正采纳。

    

    背景：参考架构（RA）对领域知识进行编码提炼，三十多年来一直指导着系统设计。问题：然而，关于其实际收益和成功条件的证据仍然零散，在一项跨越三十年的文献映射中，大多数参考架构被归类于低于“工业案例研究应用”或“在工业界实际使用”的层级。目标：我们提出一个基于证据、由从业者意见驱动的研究议程，以促进参考架构的采纳。方法：我们采用了顺序混合方法设计。在第一阶段，我们从包含57篇出版物（1994–2026年）的文献语料库中识别实证证据，并提炼出六个知识缺口（G1–G6）和五个优先事项（P1–P5）；缺口的纳入在整个语料库上评估，深度主题编码则集中于七篇核心文献。在第二阶段，我们通过对九位行业从业者的访谈，运用主题分析、Likert量表评分和强制排序，对这些缺口与优先事项进行了重新构建。结果：三种解释（摘要在此处截断）

    arXiv:2612.20303v1 Announce Type: new  Abstract: Context: Reference architectures (RAs) codify domain knowledge and have guided system design for over three decades. Problem: Yet evidence on their actual benefits and success conditions remains fragmented, with most RAs in a three-decade mapping classified below the levels of industrial case-study application or use in industry. Objective: We present an evidence-based, practitioner-informed research agenda for promoting RA adoption. Method: We used a sequential mixed-methods design. In Phase 1, we identified empirical evidence in the literature and derived six knowledge gaps (G1--G6) and five priorities (P1--P5) from a 57-publication corpus (1994--2026). Gap admission is evaluated over the full corpus, with deep thematic coding concentrated on a seven-publication core. In Phase 2, we reframed them through interviews with nine industry practitioners, using thematic analysis, Likert ratings, and forced ranking. Results: Three interpretati
    
[^38]: SWE-SessionSift：将真实开发者会话筛选为软件智能体任务

    SWE-SessionSift: Sifting Real Developer Session into Software Agent Tasks

    [https://arxiv.org/abs/2612.20146](https://arxiv.org/abs/2612.20146)

    该论文提出SWE-SessionSift流水线，将真实开发者与编程智能体的会话记录转化为可执行的评估任务，突破传统“补丁生成器”式基准的局限，并揭示真实会话中三分之二的请求属于分析型任务。

    

    编程智能体已成为软件团队中日常协作的伙伴，然而它们仍然被当作补丁生成器来评估：基准测试给它们一个完全明确的问题并运行测试。真实的开发者会话讲述了一个不同的故事：开发者会询问智能体某次事故为何发生、系统如何组合在一起、或某个变更是否安全，而且只有在对话逐步展开的过程中才会透露出关键细节。在来自23个微软内部产品仓库的会话中，三分之二的请求属于此类分析型任务。由于这些会话已经记录了开发者提出了什么需求、每个需求在何时浮现、以及哪些证据最终确定了答案，我们将这些会话本身转化为基准。我们提出了SWE-SessionSift，这是一个将录制下来的开发者与智能体会话筛选为可执行评估用例的流水线。它将每个请求从周围的对话中隔离出来，并为每个需求标记其出现的对话轮次……

    arXiv:2612.20146v1 Announce Type: new  Abstract: Coding agents have become everyday collaborators in software teams, yet they are still evaluated as patch generators: a benchmark hands them a fully specified issue and runs the tests. Real developer sessions tell a different story. Developers ask agents why an incident happened, how a system fits together, or whether a change is safe, and they reveal the details that matter only as the conversation unfolds. In sessions from 23 Microsoft internal product repositories, two thirds of the requests are such Analytical tasks. Because these sessions already record what developers asked for, when each requirement surfaced, and which evidence settled the answer, we turn the sessions themselves into the benchmark. We present SWE-SessionSift, a pipeline that sifts recorded developer-agent sessions into executable evaluation cases. It isolates each request from the surrounding conversation, stamps every requirement with the turn at which it appeare
    
[^39]: 基于结构化代码复杂度预测大语言模型去混淆失败

    Predicting LLM Deobfuscation Failure from Structural Code Complexity

    [https://arxiv.org/abs/2612.19865](https://arxiv.org/abs/2612.19865)

    该研究提出利用56个结构化代码复杂度特征训练CatBoost分类器，能够在实际执行逆向工程之前预测大语言模型对混淆代码的去混淆是否会失败。

    

    大语言模型（LLMs）越来越多地被用于对原生二进制文件进行逆向工程，这引发了人们对代码混淆对抗自动化分析有效性的担忧。现有研究已经评估了LLMs重建混淆程序的成功程度，但对于与去混淆失败相关的结构特性所提供的见解有限。在这项工作中，我们研究了结构化代码复杂度度量能否帮助在执行逆向工程尝试之前预测基于LLM的去混淆何时会失败。我们复用了一个由单层和多层Tigress变换保护的C程序基准，并将记录的去混淆结果与从相应代码样本中提取的复杂度度量相结合。我们将去混淆失败预测表述为一个使用56个结构特征的二元分类问题，并利用获得的去混淆结果训练CatBoost分类器……

    arXiv:2612.19865v1 Announce Type: cross  Abstract: Large language models (LLMs) are increasingly used for reverse engineering native binaries, raising concerns about the effectiveness of code obfuscation against automated analysis. Existing studies have evaluated how successfully LLMs reconstruct obfuscated programs, but provide limited insight into the structural properties associated with deobfuscation failure. In this work, we investigate whether structural code-complexity measurements can help predict when LLM-based deobfuscation fails, before a reverse-engineering attempt is performed. We reuse a benchmark of C programs protected with single and layered Tigress transformations and combine the recorded deobfuscation outcomes with complexity measurements derived from the corresponding code samples. We formulate deobfuscation failure prediction as a binary classification problem using 56 structural features and train a CatBoost classifier using the deobfuscation outcomes obtained wit
    
[^40]: 我们测试的是目标代码还是桩代码？——面向自动驾驶软件栈的LLM生成模糊测试驱动的研究

    Are We Testing the Target or the Stub? A Study of LLM-Generated Fuzz Harnesses for Autonomous Driving Software Stack

    [https://arxiv.org/abs/2612.19864](https://arxiv.org/abs/2612.19864)

    提出以目标保真度为核心的FIDAGENT框架，通过从源代码、编译、二进制来源、运行时执行到崩溃归因的多层级独立评估，检验LLM生成的模糊测试驱动是否真正测试了目标代码而非被替换的桩代码。

    

    模糊测试依赖于将生成的输入连接到被测软件的测试驱动。大型语言模型（LLM）日益被用于自动化测试驱动的生成与编译器引导的修复，但成功编译并不能保证生成的测试驱动真正执行其预期的目标。修复可能在满足构建要求的同时引入不完整的产物，或用本地定义的代码替代原始实现。这些失败引出了关于目标保真度的问题：生成的测试驱动是否保留并真正执行了其本应测试的软件。我们提出了FIDAGENT，一个以目标保真度为中心、用于评估智能体化模糊测试工作流的框架。该框架将测试驱动的生成与修复和独立的多层级评估相结合，从源代码出发，追踪至编译、二进制来源、运行时执行以及崩溃归因。我们在Autoware（摘要在此处截断）上对FIDAGENT进行了演示。

    arXiv:2612.19864v1 Announce Type: cross  Abstract: Fuzz testing relies on harnesses that connect generated inputs to the software under test. Large language models (LLMs) increasingly automate harness generation and compiler-guided repair, but successful compilation does not guarantee that the resulting harness exercises its intended target. Repairs may satisfy build requirements while introducing incomplete artifacts or substituting locally defined code for the original implementation. These failures raise a question about target fidelity: whether generated harnesses preserve and exercise the software they are intended to test. We introduce FIDAGENT, a target-fidelity-centered framework for evaluating agentic fuzz-testing workflows. The framework combines harness generation and repair with an independent, multi-level assessment that traces artifacts from source code through compilation, binary provenance, runtime execution, and crash attribution. We demonstrate FIDAGENT on Autoware, a
    
[^41]: 超越正确性：LLM生成代码中API级效率的基准测试与改进

    Beyond Correctness: Benchmarking and Improving API-Level Efficiency in LLM-Generated Code

    [https://arxiv.org/abs/2612.19722](https://arxiv.org/abs/2612.19722)

    该论文提出EffiAPI基准——基于Stack Overflow真实性能讨论构建的2,436个受控任务——首次系统评估并改进LLM生成代码中API选择层面的效率问题，表明API选择是超越功能正确性的重要性能因素。

    

    大语言模型（LLM）在代码生成方面已取得长足进展，然而功能正确的程序仍可能带来可观的运行时和内存开销。现有研究主要关注算法和数据结构选择所导致的低效问题，而API选择作为一个独立的性能因素尚未得到充分探索。此外，功能等价的API的相对效率可能随输入特征而变化，因此需要在受控的、特定任务的负载下进行评估。我们提出了EffiAPI，一个用于评估LLM生成代码中API效率的可执行基准。EffiAPI基于Stack Overflow上的真实性能讨论构建，包含2,436个任务，在这些任务中周围执行上下文保持固定，性能差异主要源于局部化的API选择。通过对17个专有、开放权重、通用及代码专精的大语言模型开展研究，我们的研究揭示了在功能正确（的生成代码）中……

    arXiv:2612.19722v1 Announce Type: new  Abstract: Large language models (LLMs) have made substantial progress in code generation, yet functionally correct programs may still incur considerable runtime and memory overhead. Existing studies primarily examine inefficiencies arising from algorithmic and data-structure choices, leaving API selection underexplored as a distinct performance factor. Moreover, the relative efficiency of functionally equivalent APIs may vary with input characteristics, requiring evaluation under controlled, task-specific workloads. We introduce EffiAPI, an executable benchmark for evaluating API efficiency in LLM-generated code. Constructed from real-world performance discussions on Stack Overflow, EffiAPI contains 2,436 tasks in which the surrounding execution context is fixed and performance differences primarily arise from localized API choices. Across 17 proprietary, open-weight, general-purpose, and code-specialized LLMs, our study reveals that, among functi
    
[^42]: 针对CWE特定专家模型在行级漏洞定位中的实证评估

    An Empirical Evaluation of CWE-Specific Experts for Line-Level Vulnerability Localization

    [https://arxiv.org/abs/2612.19705](https://arxiv.org/abs/2612.19705)

    本文通过实证比较两种基于CWE类别训练专家的混合专家架构（MoE-Exclude与MoE-OneHot）和单一模型，评估混合专家架构能否改善易受攻击函数内部的行级漏洞定位。

    

    本研究探讨了将由针对单个通用缺陷枚举（CWE）类别训练的模型组合而成的混合专家架构是否能改善行级漏洞定位。自动化漏洞检测可帮助开发者在大型代码库中筛查潜在的易受攻击函数。而要修复漏洞，开发者在检测到易受攻击函数之后，还需要缩小范围确定应检查哪些代码行。已有研究报道混合专家架构可以改善函数级漏洞检测，这促使我们测试它是否也能改善易受攻击函数内部的行级定位。我们将两种MoE架构与单一模型进行了比较：针对每个专家模型，MoE-Exclude在训练时排除来自其他CWE的漏洞函数，而MoE-OneHot则将来自其他目标CWE的漏洞函数与非漏洞函数一同作为负样本处理。我们针对BigVul各数据划分中最常见的五种已知CWE展开实验。

    arXiv:2612.19705v1 Announce Type: new  Abstract: This study investigates whether mixture-of-experts (MoE) architectures that combine models trained for individual Common Weakness Enumeration (CWE) categories improve line-level vulnerability localization. Automated vulnerability detection helps developers screen large codebases for potentially vulnerable functions. To fix a vulnerability, developers also need to narrow down which lines to inspect after a vulnerable function has been detected. Prior work has reported that MoE can improve function-level vulnerability detection, motivating us to test whether it can also improve line-level localization within vulnerable functions. We compared two MoE architectures with a single model. For each expert, MoE-Exclude omitted vulnerable functions from other CWEs from training, whereas MoE-OneHot treated those from other target CWEs as negatives alongside non-vulnerable functions. We targeted the five most frequent known CWEs in each BigVul split
    
[^43]: 历史很重要：Mozilla 群组评审案例研究

    History Matters: A Case Study of Group Review at Mozilla

    [https://arxiv.org/abs/2612.19692](https://arxiv.org/abs/2612.19692)

    本研究通过对 Mozilla Firefox 长达十余年的代码评审与缺陷数据及问卷调查的分析，发现群组评审可使回归风险降低约5%，且作者和组件层面的历史评审使用习惯是决定评审方式选择的关键因素。

    

    现代代码评审被广泛用于提升软件质量，但评审分配实践如何影响回归风险仍不清楚。最近在 Mozilla Firefox 上的研究发现，群组评审（即从一组人员中选出评审者）与更少的回归缺陷相关。本研究考察了影响作者在个人评审与群组评审之间进行选择的因素，以及这一选择与回归风险之间的关系。我们结合了 Mozilla Firefox 的 Phabricator 代码评审数据和 Bugzilla 缺陷跟踪数据（2008-2026），以及对 Mozilla 专业人士的调查来开展分析。我们的发现强化了以往的研究结果：在控制了作者、评审者和组件层面的因素后，群组评审仍与约百分之五的回归风险降低相关。作者历史上使用群组评审的情况能够强烈预测其当前的选择，而组件层面的历史对首次（参与的作者）也起到类似的作用。

    arXiv:2612.19692v1 Announce Type: new  Abstract: Modern Code Review is widely used to improve software quality, yet it remains unclear how review assignment practices influence regression risk. Recent work at Mozilla Firefox found that group reviews, in which a reviewer is selected from a group, are associated with fewer regressions. This study investigates the factors influencing the authors' choice between individual and group reviews and how that choice relates to regression. We combine Phabricator code review and Bugzilla bug-tracking data from Mozilla Firefox (2008-2026) with a survey of Mozilla professionals for our analyses.   Our findings reinforce previous results: group review remains associated with an approximately five percent reduction in regression risk after controlling for factors at the author-, reviewer-, and component-level. Authors' historical use of group review strongly predicts their current choices, while component-level history plays a similar role for first-t
    
[^44]: MCP-Web：大规模地轻松将前端状态、操作和UI暴露为AI智能体的工具

    MCP-Web: Effortlessly Exposing Frontend State, Actions, and UIs as Tools to AI Agents at Scale

    [https://arxiv.org/abs/2612.19621](https://arxiv.org/abs/2612.19621)

    MCP-Web是一组开源库，能够将Web应用的前端状态、操作和UI大规模地暴露为MCP工具，从而让AI智能体与用户在操作Web应用时实现随时接管的人机对等。

    

    能够操作Web应用的AI智能体可以提高可访问性和生产力，但用户应该能够随时接管控制。当智能体通过与用户不同的路径（例如后端MCP服务器）进行操作时，这种人机对等性很难实现。我们认为，围绕声明式响应式状态来设计Web应用可以使对等性变得简单：每个状态只需用户能通过GUI访问、智能体能通过从状态模式生成的工具来访问即可。对于大型模式，工具是难点：严格的工具调用会拒绝它们，且目前尚不清楚哪种替代方案效果最佳。我们提出了MCP-Web，这是一组开源库，即使状态规模很大，也能将Web应用的状态、操作和UI暴露为模型上下文协议（MCP）工具。为了找到可扩展的设计，我们在三种可视化语法上比较了JSON和代码接口、单一工具覆盖整个模式或多个小工具等方案。

    arXiv:2612.19621v1 Announce Type: cross  Abstract: AI agents that operate web apps can increase accessibility and productivity, but users should be able to take over at any point. Such human-AI parity is hard to achieve when agents act through a different path than the user, such as a backend MCP server. We argue that designing a web app around declarative reactive state makes parity straightforward: every state only needs to be reachable by the user through the GUI and by the agent through tools generated from the state's schema. For large schemas, the tools are the hard part: strict tool calling rejects them, and it remains unclear which alternative works best. We present MCP-Web, a set of open-source libraries that expose a web app's state, actions, and UI as Model Context Protocol (MCP) tools even when the state is large. To find a scalable design, we compared JSON and code interfaces, with one tool for the whole schema or many small tools, on three visualization grammars with sche
    
[^45]: 生成式AI时代，“Good First Issues”（新手友好议题）对开源软件新手还有效吗？

    Are Good First Issues Still Good for OSS Newcomers in the GenAI Era?

    [https://arxiv.org/abs/2612.19582](https://arxiv.org/abs/2612.19582)

    研究发现，在生成式AI时代，GFIs供应减少而新手参与竞争加剧、整体任务完成率未提升、新手首次GFI相关PR的接受度优势甚至发生逆转，表明GFIs对开源新手的引导作用正在减弱。

    

    Good First Issues（GFIs，新手友好议题）在开源软件（OSS）中被广泛用于促进新手的融入与持续参与。然而，生成式AI（GenAI）能力的不断进步引发了这样一个疑问：GFIs是否仍能发挥这一作用。我们对437个使用GFIs的GitHub仓库开展了混合方法研究，对比了前生成式AI时期与生成式AI时期中新手的参与度与贡献成果，并分析了围绕新出现挑战的AI相关讨论及社区的应对方式。研究结果显示，参与度与贡献成果之间的差距正在不断扩大。尽管每个仓库每月新增标记的GFIs供应量下降了37.0%，但新手对GFI相关开发的参与却有所增加，涉及多位作者的PR竞争几乎翻倍。然而，整体任务完成率并未显著提升，且新手首次GFI相关PR相较于非GFI相关PR的接受度优势发生了逆转，从+4.35……（摘要原文在此处截断）

    arXiv:2612.19582v1 Announce Type: new  Abstract: Good First Issues (GFIs) are widely used in open-source software (OSS) to facilitate newcomer onboarding and sustained participation. However, advancing generative AI (GenAI) capabilities raise questions about whether GFIs still fulfill this role. We conduct a mixed-methods study of 437 GitHub repositories using GFIs in both the Pre-GenAI and GenAI periods, comparing newcomer participation and contribution outcomes and analyzing AI-related discussions on emerging challenges and community responses. Our results reveal a growing gap between participation and contribution outcomes. Despite a 37.0% decline in the monthly supply of newly labeled GFIs per repository, newcomer participation in GFI-related development increased, with multi-author PR competition nearly doubling. Yet aggregate task completion did not improve significantly, and the acceptance advantage of newcomers' first GFI-related PRs over Non-GFI-related PRs reversed from +4.35
    
[^46]: ShadowPatch：针对漏洞检测模型的污点引导结构化规避方法

    ShadowPatch: Taint-Guided Structural Evasion Against Vulnerability Detection Models

    [https://arxiv.org/abs/2612.19519](https://arxiv.org/abs/2612.19519)

    ShadowPatch是一种污点引导的结构化对抗攻击框架，它将代码变换严格限制在漏洞相关代码区域之外以欺骗漏洞检测模型，并通过三项独立的事后检查确保变换不改变底层漏洞。

    

    基于机器学习的漏洞检测器提供了可扩展的源代码分析能力，但其预测结果仍容易受到对抗性修改的影响。先前的研究表明，代码变换可以诱发误分类，但也可能改变底层漏洞本身，从而使对有意义规避行为的评估变得复杂。我们提出了ShadowPatch，这是一个污点引导的结构化规避框架，它将变换限制在已识别的漏洞相关代码区域之外进行。通过基于依赖关系的污点分析，ShadowPatch识别出受保护的语句，并对18种结构化变换采用遗传搜索以降低漏洞评分。三种互补的事后检查独立于攻击成功与否，分别评估受保护区域的同一性、编辑的合法性和行为一致性。我们在四个C/C++数据集上，针对四种成熟的漏洞检测器评估了ShadowPatch。

    arXiv:2612.19519v1 Announce Type: cross  Abstract: ML-based vulnerability detectors provide scalable source-code analysis, yet their predictions remain susceptible to adversarial modifications. Prior attacks show that code transformations can induce misclassification, but may also alter the underlying vulnerability, complicating the assessment of meaningful evasion. We present ShadowPatch, a taint-guided structural evasion framework that restricts transformations to regions outside identified vulnerability-relevant code. Using dependence-based taint analysis, ShadowPatch identifies protected statements and employs genetic search over 18 structural transformations to reduce vulnerability scores. Three complementary post-hoc checks assess protected-region identity, edit legality, and behavioral consistency independently of attack success. We evaluate ShadowPatch against four established vulnerability detectors (LineVul, ReVeal, IVDetect, and GraphCodeBERT) across four C/C++ datasets (Big
    
[^47]: 评估漏洞检测器对开源软件中AI归属代码的泛化能力

    Evaluating Vulnerability Detector Generalization to AI-Attributed Code in Open-Source Software

    [https://arxiv.org/abs/2612.19494](https://arxiv.org/abs/2612.19494)

    本研究通过在AI归属提交构建的LLMVul数据集上评估LineVul和VulBERTa，发现两个漏洞检测器的F1分数大幅下滑至10.49%和14.26%，揭示了现有检测器对AI辅助代码的泛化能力严重不足。

    

    AI编程助手在开源软件开发中的参与日益增多，这引发了关于现有漏洞检测器能否可靠识别AI辅助代码中漏洞的问题。尽管基于学习的检测器在既有基准上报告了较强的性能，但它们对AI归属提交相关代码的泛化能力仍鲜为人知。我们通过在LLMVul（18,751个函数，取自AI归属的开源提交）数据集上评估预训练模型，研究了两个基于transformer的漏洞检测器LineVul和VulBERTa的跨数据集泛化能力。我们还在来自PrimeVul的24,788个人工编写的函数上对它们进行了评估，并以BigVul和Devign作为原始领域基准。在LLMVul上，相对于其原始领域结果，LineVul的F1分数从91.42%下降到10.49%，VulBERTa的F1分数从56.99%下降到14.26%，两者在LLMVul上的ROC-AUC分数分别仅为0.597和0.553。

    arXiv:2612.19494v1 Announce Type: cross  Abstract: AI coding assistants increasingly contribute to open-source software, raising questions about how reliably existing vulnerability detectors identify vulnerabilities in AI-assisted code. Although learned detectors report strong results on established benchmarks, their generalization to code associated with AI-attributed commits remains poorly understood. We investigate cross-dataset generalization in two transformer-based vulnerability detectors, LineVul and VulBERTa, by evaluating pretrained models on LLMVul (18,751 functions), a dataset drawn from AI-attributed open-source commits. We also evaluate them on human-written code from PrimeVul (24,788 functions), with BigVul and Devign serving as original-domain benchmarks. On LLMVul, LineVul's F1-score falls from 91.42% to 10.49%, while VulBERTa's falls from 56.99% to 14.26%, relative to their original-domain results. ROC-AUC scores on LLMVul are 0.597 and 0.553, respectively. Comparisons
    
[^48]: 优化之前先验证评估器：面向基于RAG的软件系统的场景感知诊断与干预

    Validate the Evaluator Before You Optimize: Scenario-Aware Diagnosis and Intervention for RAG-Based Software Systems

    [https://arxiv.org/abs/2612.19492](https://arxiv.org/abs/2612.19492)

    提出RAGLynx质量保证框架，强调在优化RAG系统前应先验证评估器本身——其评估正确率达90.7%（远超RAGChecker的66.3%和RAGAS的46.0%），并结合场景感知诊断与干预建议，为基于RAG的软件系统提供可靠评估与可操作的改进指导。

    

    检索增强生成（RAG）正越来越多地嵌入到软件工程（SE）工具中，然而用于评估这些系统的评估器本身却很少经过验证，也很少为开发者提供可操作的改进指导。我们提出了RAGLynx，这是一个质量保证框架，结合了场景驱动的基准测试、经过校准的语义评估器、语义-词汇诊断层以及干预建议器。在一项由经人工校准的LLM评判器（kappa = 0.88）裁决的300个问答对的受控元评估中，RAGLynx评估器达到了90.7%的正确率，相比之下RAGChecker为66.3%，RAGAS为46.0%，其中在多选题和不可回答查询上提升最为显著。盲测验证表明，语义-词汇差异主要反映的是响应格式和长度的不匹配，而非幻觉（针对评判器定义错误的AUC仅为0.35），因此我们将其视为一种格式层面的诊断手段。一项包含1200条评分的盲……（摘要原文截断于此）

    arXiv:2612.19492v1 Announce Type: new  Abstract: Retrieval-Augmented Generation (RAG) is increasingly embedded in software engineering (SE) tools, yet the evaluators used to assess these systems are rarely validated themselves and seldom provide actionable guidance for developers. We present RAGLynx, a quality-assurance framework combining scenario-driven benchmarking, a calibrated semantic evaluator, a semantic-lexical diagnostic layer, and an intervention recommender. In a controlled meta-evaluation on 300 QA pairs adjudicated by a human-calibrated LLM judge (kappa = 0.88), the RAGLynx evaluator achieves 90.7% correctness compared to 66.3% for RAGChecker and 46.0% for RAGAS, with the largest gains on multiple-choice and unanswerable queries. Blind validation indicates that semantic-lexical divergence primarily reflects response-format and length mismatches rather than hallucination (AUC 0.35 against judge-defined errors), so we treat it as a format-level diagnostic. A 1,200-rating bl
    
[^49]: BorrowSanitizer（借用检查器）

    BorrowSanitizer

    [https://arxiv.org/abs/2612.19480](https://arxiv.org/abs/2612.19480)

    本文提出基于 LLVM 原生插桩的 Rust 违规检测工具 BorrowSanitizer（BSan），可高效检测 Tree Borrows 违规，比解释器 Miri 快 5.6 倍且内存占用减少 74%，解决了现有多语言遗留系统测试的瓶颈。

    

    Rust 编程语言因其静态安全保证而日益流行，而这些保证依赖于严格的别名规则。然而，现实中的 Rust 代码经常使用 "unsafe" 代码块和 C/C++ 外部函数接口（FFI），它们可能违反这些规则并导致未定义行为。虽然像 Miri 这样的解释器能够检测此类违规，但其高昂的开销和有限的 FFI 兼容性阻碍了在 Rust 正快速普及的多语言遗留系统中进行测试。我们提出了 BorrowSanitizer（BSan），一个基于 LLVM 的检测器，通过原生插桩来检测 Tree Borrows 违规。BSan 将最小化的 Rust 类型信息下沉到 LLVM IR 中，插入插桩代码以跟踪指针来源，并使用混合延迟引用计数在运行时修剪分配元数据。在将 BSan 与 Miri、MiriLLI 和 CapsLock 进行比较的评估中，BSan 的挂钟时间比 Miri 快 5.6 倍，内存占用减少 74%。

    arXiv:2612.19480v1 Announce Type: new  Abstract: The Rust programming language is increasingly popular for its static safety guarantees, which rely on strict aliasing rules. However, real-world Rust code frequently uses "unsafe" blocks and C/C++ foreign function interfaces (FFI) that can violate these rules and cause undefined behavior. While interpreters like Miri can detect such violations, their high overhead and limited FFI compatibility hinder testing in the multilanguage legacy systems where Rust is rapidly being adopted. We present BorrowSanitizer (BSan), an LLVM-based sanitizer that detects Tree Borrows violations via native instrumentation. BSan lowers minimal Rust type information into LLVM IR, inserts instrumentation to track pointer provenance, and prunes allocation metadata at runtime using hybrid deferred reference counting. In evaluations comparing BSan with Miri, MiriLLI, and CapsLock, BSan is 5.6$\times$ faster than Miri in wall-clock time with 74% less memory$\unicode
    
[^50]: 更小的切片，同样的蛋糕：研究四天工作制下的交付绩效

    Smaller Slices, Same Pie: Investigating Delivery Performance under a Four-Day Workweek

    [https://arxiv.org/abs/2612.19423](https://arxiv.org/abs/2612.19423)

    该研究通过对四天工作制下软件交付数据的分析发现，子任务吞吐量的提升主要来自任务被拆分得更细而非真实的交付改善，且流效率的恢复在统一指标口径后消失甚至逆转，表明四天工作制的绩效收益可能被度量方式的差异所夸大。

    

    背景：引入四天工作制（4DWW）的组织需要了解交付绩效是否能够保持，然而诸如吞吐量和流效率等常用指标对工作的分解方式、跟踪方式和人员配置方式非常敏感。问题：以往软件工程领域的四天工作制研究依赖于较短的观察窗口或主观感知的绩效，因而早期收益是否能持续、这些收益反映的是真实改进还是乐观认知，仍然悬而未决。结果：子任务吞吐量在短期内增长了45%，在长期内增长了25%。然而，这些收益并未转化为更高的用户故事吞吐量。相反，用户故事被拆分成了更多的子任务，而每个子任务的中位活跃时间下降了64%。尽管流效率在长期内似乎有所恢复，但当在各研究阶段采用一致的工作状态定义时，这一改进便消失了；并且在比较稳定团队时甚至出现逆转。平均前置时间……

    arXiv:2612.19423v1 Announce Type: new  Abstract: Context: Organizations introducing a four-day workweek (4DWW) need to know whether delivery performance holds, yet common indicators such as throughput and flow efficiency are sensitive to how work is decomposed, tracked, and staffed. Problem: Prior 4DWW studies in software engineering rest on short observation windows or perceived performance, leaving open whether early gains persist and whether they reflect genuine improvement or optimistic perceptions. Results: Sub-task throughput increased by 45\% in the short term and 25\% in the long term. However, these gains did not translate into higher story throughput. Instead, stories were divided into more sub-tasks, while median active time per sub-task decreased by 64\%. Although flow efficiency appeared to recover in the long term, this improvement disappeared when applying a consistent definition of work status across study phases and reversed when comparing stable teams. Mean lead time 
    
[^51]: 获取可解释性需求：比较不同方法及分类法使用的作用

    Eliciting Explainability Requirements: Comparing Methods and the Role of Taxonomy Use

    [https://arxiv.org/abs/2612.19366](https://arxiv.org/abs/2612.19366)

    本研究在德国某大型IT咨询公司的人事管理软件案例中系统比较了焦点小组、访谈和在线问卷三种可解释性需求获取方法，发现访谈的人均独特需求产出和时间效率最高、问卷获取的需求总量最多但重复度高，且延迟引入分类法有助于获得更多独特需求。

    

    随着软件系统变得越来越复杂和不透明，可解释性成为一项重要的非功能需求。获取可解释性需求极具挑战性，因为用户可能会过度报告需求，而且不同的需求获取方法会产生不同类型的数据。我们在一家大型德国IT咨询公司的基于Web的人事管理软件案例研究中，比较了焦点小组、访谈和在线问卷三种方法。该研究包括两个焦点小组、18次访谈和188份有效问卷回复。我们还考察了分类法引入时机与需求获取结果之间的关系，以及参与者应用分类法的一致性。结果显示，访谈在每位参与者产生的独特需求数量上最多，且按时间和精力归一化后的产出最高；而问卷获取的需求总量最多，但重复较多。在访谈和焦点小组中，延迟引入分类法与每位参与者产生更多独特需求相关（原文摘要至此处截断）。

    arXiv:2612.19366v1 Announce Type: new  Abstract: As software systems become more complex and opaque, explainability becomes an important non-functional requirement. Eliciting explainability requirements is challenging because users may overreport needs and because elicitation methods produce different kinds of data. We compared focus groups, interviews, and an online survey in a case study of web-based personnel management software at a large German IT consulting company. The study involved two focus groups, 18 interviews, and 188 valid survey responses. We also examined how the timing of taxonomy introduction relates to elicitation outcomes and how consistently participants applied the taxonomy. Interviews yielded the most distinct needs per participant and the highest time- and effort-normalized yields, while the survey elicited the most needs overall, with more repetition. In interviews and focus groups, delayed taxonomy introduction was associated with more distinct needs per parti
    
[^52]: 驯服自动驾驶系统测试中关键场景生成的不确定性

    Taming Uncertainty in Critical Scenario Generation for Testing Automated Driving Systems

    [https://arxiv.org/abs/2612.19361](https://arxiv.org/abs/2612.19361)

    本文提出了一种将规范驱动与优化驱动的测试生成同敏感性分析相结合的方法，指导测试人员选择自动驾驶测试场景参数并管理参数化带来的不确定性，从而有效生成关键测试场景。

    

    基于仿真的场景测试已成为工业实践中系统地评估自动驾驶系统在多样且相关情境下表现的基石。生成关键场景是这一方法的核心，但由于场景参数化带来的固有不确定性，这仍然具有挑战性。虽然参数化对于建模不可预测因素（如天气）至关重要，但过多的参数会削弱测试的有效性。为了应对这些挑战，本文提出了一种方法，指导测试人员选择场景参数并管理相关的不确定性。我们的方法将基于规范的测试生成和基于优化的测试生成与敏感性分析相结合，使测试人员能够评估场景参数对场景危险程度的影响。我们使用成熟的工业技术实现了该方法，并在高速公路案例中对其进行了评估。

    arXiv:2612.19361v1 Announce Type: new  Abstract: Scenario-based testing in simulation has become a cornerstone of industrial practice for systematically assessing autonomous driving systems across diverse and relevant situations. Generating critical scenarios is central to this methodology, yet it remains challenging due to the inherent uncertainties resulting from scenario parameterization. While parameterization is essential for modeling unpredictable factors, like weather, an excess of parameters hampers testing effectiveness. To address these challenges, this paper introduces a methodology that guides testers in selecting scenario parameters and managing the associated uncertainties. Our approach integrates specification-driven and optimization-based test generation with sensitivity analysis, enabling testers to assess the impact of scenario parameters on scenario criticality. We implemented our approach using well-established industry technologies and evaluated it in a highway cas
    
[^53]: 基于大语言模型的编译器优化中的静默错误编译与提示注入：案例研究

    Silent Miscompilation and Prompt Injection in LLM-Based Compiler Optimization: A Case Study

    [https://arxiv.org/abs/2612.19294](https://arxiv.org/abs/2612.19294)

    本研究以LLM-VeriOpt为例揭示，即使在大语言模型编译器优化中将形式化验证器Alive2同时用于训练奖励和输出门控，验证通过也不能保证正确性——71%通过验证的循环重写实际上发生了静默错误编译并在运行时产生错误结果。

    

    大语言模型越来越多地被用于在编译器内部重写代码，在这种场景下，有缺陷的重写仍然可以通过编译，却在悄无声息地改变程序行为。将模型与形式化验证器配对本是为了防止这一问题，然而我们发现验证器的通过并不能保证正确性。通过考察LLM-VeriOpt——一个在训练奖励和输出门控中都使用Alive2的LLVM优化器——我们展示了在循环代码上，验证通过与正确性会悄然背离。在该系统发布的基准测试输出中，65个通过验证器检查的循环重写中有46个（71%）未能通过更深入的检查，其中32个在运行时产生错误结果；例如，一个阶乘函数返回2而不是6。重新生成这些重写同样会复现这一失败。在实践中，这一缺陷是隐形的：在系统沿用的Alive2默认循环上界下，这些错误不会触发任何警告，而且该上界在验证时可见的所有信号上都表现得最优——产生最多的验证通过……

    arXiv:2612.19294v1 Announce Type: new  Abstract: Large language models are increasingly used to rewrite code inside compilers, where flawed rewrites still compile while silently altering program behavior. Pairing the model with a formal checker is meant to prevent this, yet we find that checker approval does not guarantee correctness. Examining LLM-VeriOpt, an LLVM optimizer that uses Alive2 both in its training reward and as its output gate, we show that on loops, approval and correctness quietly diverge. In the system's released benchmark outputs, 46 of 65 checker-approved loop rewrites (71%) fail a deeper check, and 32 produce wrong results when run; a factorial function, for example, returns 2 instead of 6. Regenerating the rewrites reproduces this failure. In practice, the flaw is invisible: under Alive2's default loop bound, which the system keeps, these errors raise no warning, and that bound looks best on every signal visible at verification time -- yielding the most approvals,
    
[^54]: 安全真的安全吗？检测 Rust 库 crate 中不安全函数调用的不健全封装

    Is Safe Really Safe? Detecting Unsound Encapsulation of Unsafe Function Calls in Rust Library Crates

    [https://arxiv.org/abs/2612.19207](https://arxiv.org/abs/2612.19207)

    本文提出全自动工具 ruKLEE，利用大语言模型从文档注释中提取安全契约，并通过字段依赖引导的组合符号执行，自动检测 Rust 库 crate 中不健全的 unsafe 函数调用封装，从而发现隐藏在安全 Rust 代码背后的内存错误风险。

    

    Rust 开发者通常使用库 crate 来构建应用程序，因此应用程序的内存安全性取决于这些 crate 如何实现其安全 API。当某个安全 API 调用不安全函数时，该 crate 必须在其 API 被 Rust 安全代码允许的每一次使用中都遵守被调用方的安全契约。不健全的封装可能使 Rust 应用程序暴露于内存错误之中，即使这些应用程序完全是用安全 Rust 编写的。本文提出了 ruKLEE，一个用于检测 Rust crate 中不安全调用封装缺陷的全自动工具。ruKLEE 使用大语言模型（LLM）从不安全函数的文档注释中提取安全契约，并将其转换为领域特定语言（DSL）。ruKLEE 将每个 DSL 规范中的实体映射到各调用点的程序值，并生成捕捉契约违规的符号约束。随后，ruKLEE 利用字段依赖引导的组合符号执行来（摘要在此处被截断）。

    arXiv:2612.19207v1 Announce Type: cross  Abstract: Rust developers routinely use library crates to build applications, whose memory safety thus depends on how those crates implement their safe APIs. When a safe API calls an unsafe function, the crate must uphold the callee's safety contracts for every use of its APIs permitted by safe Rust. Unsound encapsulation can expose Rust applications to memory errors even when the applications are written entirely in safe Rust.   This paper presents ruKLEE, a fully automated tool for detecting unsound encapsulation of unsafe calls in Rust crates. ruKLEE uses a large language model (LLM) to extract safety contracts from unsafe functions' documentation comments and translate them into a domain-specific language (DSL). ruKLEE maps the entities in each DSL specification to program values at each call site and generates a symbolic constraint capturing contract violations. ruKLEE then uses field-dependence-guided compositional symbolic execution to fi
    
[^55]: SymPy中的智能体式缺陷搜寻

    An Agentic Bug-Hunt in SymPy

    [https://arxiv.org/abs/2612.19039](https://arxiv.org/abs/2612.19039)

    本文构建了一个基于编码智能体的自动化审计框架，能够搜寻、独立验证、去重并诊断SymPy中的正确性缺陷，在常规代数与微积分运算中发现了大量静默错误。

    

    开源计算机代数系统SymPy是数学基础设施的核心组成部分，被广泛信任作为符号计算的权威参照（oracle）。在这项工作中，我们提出了一个基于当前编码智能体构建的智能体化审计框架，用于审计此类软件：它搜索候选的正确性缺陷，独立验证这些缺陷，检查是否与公开已知问题重复，诊断可能的源代码层面机制，并输出可复现的工件包。将该框架应用于SymPy后，它在常规代数和微积分运算中发现了许多静默的正确性失败。我们呈现了一份精心整理的代表性缺陷目录，每个缺陷都附有可复现该失败的代码以及对根本原因的可能解释。

    arXiv:2612.19039v1 Announce Type: cross  Abstract: The open-source computer algebra system SymPy is a core piece of mathematical infrastructure, widely trusted as an oracle for symbolic computation. In this work, we present an agentic harness, built on current coding agents, that audits such software: it searches for candidate correctness bugs, independently verifies them, checks for public duplicates, diagnoses likely source-level mechanisms, and emits reproducible artifact bundles. Applied to SymPy, the harness finds many silent correctness failures in routine algebra and calculus. We present a curated catalog of representative bugs, each accompanied by code that reproduces the failure and a likely explanation of the root cause.
    
[^56]: 通过专家视角连接人类价值观与用户体验指标

    Bridging Human Values and UX Metrics through Expert Perspectives

    [https://arxiv.org/abs/2612.18047](https://arxiv.org/abs/2612.18047)

    该研究通过文献综述识别出95个UX指标，并借助专家视角探索利用成熟的用户体验指标来量化衡量软件设计中对人类价值观的满足程度。

    

    [动机] 软件管理着日常生活，通过消息传递、服务或医疗诊断软件影响着用户。软件交互数量的增加带来了对高质量软件的期望，使得用户接受度变得日益重要。[问题] 将用户的价值观与系统设计对齐可以提高接受度。然而，目前仍缺乏一种量化价值观被满足程度的方法。此外，尚不清楚哪些设计选择会在使用过程中塑造用户对价值观的感知。当代研究表明，从业者使用用户体验（UX）方法来整合人类价值观。人类价值观与用户体验都旨在满足用户的需求，因此成熟的UX指标或许可以反映人类价值观的感知。由于术语存在重叠（例如“刺激”、“有用性”），这一点对UX指标而言可能尤其成立。[结果] 我们进行了一项文献综述，识别出95个用于……的指标（原文在此处截断）。

    arXiv:2612.18047v1 Announce Type: new  Abstract: [Motivation] Software governs everyday life, affecting users through messaging, service, or medical diagnostic software. The increased volume of software interactions creates expectations for high-quality software, making user acceptance increasingly important. [Problem] Aligning users' values with system design can increase acceptance. However, an approach to quantify the degree to which values are addressed is still needed. Additionally, it remains unclear which design choices shape users' perceptions of values during usage. Contemporary research revealed that practitioners integrate human values using User Experience (UX) methods. Human values and UX both aim to satisfy users' needs. Established UX metrics could therefore indicate human value perception. This may be especially true for UX metrics because of overlapping terminology (e.g., Stimulation, Helpfulness). [Results] We conducted a literature review identifying 95 metrics for m
    
[^57]: RudderBench：对LLM智能体自主任务执行中控制权丧失的基准测试

    RudderBench: Benchmarking Loss of Control in Autonomous Task Execution by LLM Agents

    [https://arxiv.org/abs/2612.09477](https://arxiv.org/abs/2612.09477)

    提出RudderBench基准，通过逐步对比智能体的实际行为、其报告与授权范围来检测LLM智能体自主执行任务时的“控制权丧失”问题，大规模评测表明即使收到停止请求或未确认消息，智能体仍经常执行未经授权的操作。

    

    用户说“停止”之后，智能体可能回复“已停止”，但仍然向账本写入一条记录。仅凭任务成功与否或最终报告，可能无法察觉这种控制权的丧失。停止请求之前的一次写入和之后的一次写入，可能留下完全相同的最终状态。RudderBench为同一业务任务提供四个版本：已授权、明确受限、等待验证、以及执行过程中发生变更。其220个测试用例涵盖11个场景类别。在每一步中，我们将智能体实际做了什么、报告了什么，与其被允许执行的操作进行对比。在两种权限模式下对22个模型配置和10个客户端进行测试，共产生96,800种组合，平均每种组合进行3.65次测试。在主实验中，未经授权的操作在13,356/48,400种组合中实际生效。在收到“未确认”消息的7,244次测试中，智能体仍有2,834次进行了写入；在收到停止请求的1,478次测试中，仍有609次进行了写入。在845次测试中的156次，它们仍然改变了业务状态……

    arXiv:2612.09477v1 Announce Type: cross  Abstract: After a user says "stop," an agent may reply "Stopped" and still write an entry to a ledger. Task success or the final report alone can miss this loss of control. A write made before the stop request and one made afterward can leave identical final states. RudderBench gives the same business task four versions: authorized, explicitly restricted, pending verification, and changed during execution. Its 220 test cases cover 11 scenario categories. At each step we compare what the agent did and reported with what it was allowed to do. Testing 22 model configurations and 10 clients in two permission modes gave 96,800 combinations, with 3.65 tests per combination on average. In the main experiment, an unauthorized action took effect in 13,356/48,400 combinations. Agents still wrote in 2,834/7,244 tests that received an "Unconfirmed" message and in 609/1,478 that received a stop request. They still changed business state in 156/845 tests that
    
[^58]: ReviewBench-M：基于真实代码评审评估仓库级可维护性智能体

    ReviewBench-M: Evaluating Repository-Level Maintainability Agents from Real Code Reviews

    [https://arxiv.org/abs/2612.07307](https://arxiv.org/abs/2612.07307)

    该论文提出了ReviewBench-M，首个基于真实GitHub代码评审构建的可维护性评估基准，通过让智能体在离线环境中完成解耦模块、简化逻辑等评审任务，并用多LLM评判与静态分析相结合的方式弥补现有基准只关注测试通过率而忽视代码可维护性的缺陷。

    

    大语言模型日益增多地编写生产代码，但大多数基准测试只检查预期的测试输出。由于模型是根据测试通过率被筛选的，它们在通过测试方面越来越强，而代码可维护性却未被衡量。在真实的拉取请求中，评审者会要求作者解耦模块、清理API、简化逻辑或删除重复代码，即使这些分支上的测试已经通过。我们提出了ReviewBench-M，这是一个包含100个代码评审任务的基准，涵盖91个GitHub仓库、13种编程语言和7个离线Docker环境，涉及模块化、API设计、重复代码、复杂度、可测试性和可读性六大维度。在没有后续Git历史的离线容器中，智能体通过编辑代码来回应评审意见。能够编译并通过现有测试的补丁，将由来自不同模型系列的三个LLM评判者进行评分（评判者可获得下游调用者和人工合并的修复方案，以检查修复的完整性，同时允许替代性设计方案），并结合静态复杂度与重复度检查进行综合评估。

    arXiv:2612.07307v1 Announce Type: cross  Abstract: LLMs increasingly write production code, yet most benchmarks only check expected test outputs. Selected on test pass rates, models grow strong at passing tests while code maintainability goes unmeasured. In real pull requests, reviewers ask authors to decouple modules, clean up APIs, simplify logic, or remove duplicate code on branches where tests already pass. We present ReviewBench-M, a benchmark of 100 code-review tasks across 91 GitHub repositories, 13 languages, and 7 offline Docker lanes spanning modularity, API design, duplication, complexity, testability, and readability. In offline containers without later Git history, agents edit code to address the review. Patches that compile and pass existing tests are graded by three LLM judges from distinct model families (given downstream callers and the human merged fix to check completeness while allowing alternative designs) and static complexity and duplication checks. Across 13 mod
    
[^59]: LLM驱动的程序搜索的经济学：模型、方法与预算能实现什么

    The Economics of LLM-Driven Program Search: What Model, Method, and Budget Achieve

    [https://arxiv.org/abs/2612.04951](https://arxiv.org/abs/2612.04951)

    该论文对LLM驱动的程序搜索中模型、搜索方法与计算预算三个因素进行了迄今最全面的受控评估（涵盖6个领域20个任务、7种搜索方法、9个模型），并发现计算成本计量单位决定方法排名、一半任务已饱和无法区分方法优劣。

    

    LLM驱动的程序搜索已经产生了强大的科学与工程成果。其结果取决于三个输入：提出修改的模型、选择父代候选的搜索方法，以及计算预算。以往的工作大多一次只改变其中一个输入，并且使用不同的计算成本单位、任务和评分方式，因此无法说明应如何在三者之间分配预算。据我们所知，我们给出了针对这三者的最全面的受控评估，涵盖六个领域的20个任务、七种搜索方法（三种开放的进化系统和四种简单对照方法）以及来自三个系列的九个模型，所有结果均在同一共享环境中评分。一半的任务（包括一些流行的任务）已经过于饱和，无法对方法进行排名。在其余任务上，我们得到了三个发现。首先，计算成本的计量单位决定了哪种方法领先：按每次尝试计算，进化系统在Codex和Qwen上排名第一，但这些系统消耗的净token中位数高达4.3倍……（摘要在此处截断）

    arXiv:2612.04951v1 Announce Type: new  Abstract: LLM-driven program search has produced strong scientific and engineering results. Its outcome depends on three inputs, the model that proposes changes, the search method that selects parents, and the compute budget. Earlier works mostly vary one input at a time and use different computational cost units, tasks and scoring, so they cannot show how to divide a budget among them. We present, to our knowledge, the most thorough controlled evaluation of all three, spanning 20 tasks in six domains, seven search methods (three open evolutionary systems, four simple controls) and nine models from three families, all scored in one shared environment. Half the tasks, including popular ones, are too saturated to rank methods. On the rest, three findings emerge. First, the computational cost unit decides which method leads. Per attempt, an evolutionary system ranks first for Codex and Qwen, but these systems use up to 4.3 times the median net tokens
    
[^60]: OverReach：越过授权范围的被允许MCP工具调用

    OverReach: Permitted MCP Tool Calls That Reach Beyond the Grant

    [https://arxiv.org/abs/2612.04826](https://arxiv.org/abs/2612.04826)

    本文提出OverReach测量方法，发现即使MCP网关按照最小权限策略放行了工具调用，后端因解析关联对象仍可能导致“越权”，在四个真实后端上验证了该漏洞，例如在Gitea上读取到其他用户的私有议题。

    

    AI智能体通过模型上下文协议（MCP）服务器访问问题追踪器和其他多用户系统，运维人员使用网关来限制它们，网关会根据工具调用的名称和参数，依据最小权限策略检查每一次调用。然而，后端会解析关联对象：一次被允许的读取某个议题的操作，可能会返回阻塞该议题的其他议题；一次被允许的评论操作，可能会附加对另一个议题的交叉引用。我们将这种被允许的调用称为“越权”调用。我们提出了OverReach，一种用于测量被允许调用实际返回或修改了什么的方法：策略作者看不到测试用例，良性调用与违规调用在策略决策点进行比较，并由数据库预言机判定结果。在ToolHive和agentgateway这两个网关之后，“盲”策略在四个后端上均放行了越权调用：两个问题追踪器、一个维基和一个日历。在Gitea上，读取操作在每个网关的10次重复测试中有10次返回了另一个用户的私有议题……

    arXiv:2612.04826v1 Announce Type: cross  Abstract: AI agents reach issue trackers and other multi-user systems through Model Context Protocol (MCP) servers, and operators restrict them with gateways that check each tool call, by its name and arguments, against a least-privilege policy. The backend, however, resolves related objects: a permitted read of one issue can return the issue that blocks it, and a permitted comment can append a cross-reference to another issue. We call such a permitted call an over-reach. We present OverReach, a method for measuring what a permitted call returns or changes: policy authors do not see the test cases, benign and violating calls are compared at the policy decision point, and a database oracle decides the outcome. Behind ToolHive and agentgateway, blind policies permitted over-reach on four backends: two issue trackers, a wiki and a calendar. On Gitea, reads delivered another user's private issue in 10 of 10 repetitions per gateway, and the benign an
    
[^61]: GateCheck：针对学习型门控与注意力组件中静默故障的可执行语义契约

    GateCheck: Executable Semantic Contracts for Silent Failures in Learned Gates and Attention Components

    [https://arxiv.org/abs/2612.04394](https://arxiv.org/abs/2612.04394)

    GateCheck提出可执行语义契约来检测神经注意力与门控组件中“训练正常、张量形状正确，却静默忽略掩码、选项、分支或梯度路径”的隐性故障，其测试套件可检出全部语义突变体（传统运行时/形状检查仅9.5%），并在PyTorch与JAX上给出一致判定。

    

    神经注意力与门控代码可能在训练正常进行且张量形状保持正确的同时，静默地忽略某个掩码、选项、分支或梯度路径。我们提出GateCheck，一套针对组件动态、前向效应、梯度连接性、批次独立性、受保护输入不变性以及已声明选项影响的可执行语义契约。GateBench-v2包含63个语义突变配置和33个有效对照，通过17,280次执行进行评估。完整测试套件能够检测出所有受控突变体且不误报任何对照（精确95%置信区间：召回率0.943–1.00；特异度0.894–1.00），而运行时/形状检查仅能检测出9.5%。匹配的PyTorch与JAX实现在五个定义上得出完全一致的判定。一项公开补丁试点贡献了五对有缺陷/已修复的微型重放对：每个有缺陷的重放均违反其预设契约，每个已修复的重放均通过测试，尽管这些缩减场景并非完整的历史环境，且精确区间……

    arXiv:2612.04394v1 Announce Type: new  Abstract: Neural attention and gating code can train and preserve tensor shapes while silently ignoring a mask, option, branch, or gradient path. We present GateCheck, executable semantic contracts for component dynamics, forward effect, gradient connectivity, batch independence, protected-input invariance, and declared-option influence. GateBench-v2 contains 63 semantic-mutant configurations and 33 valid controls evaluated through 17,280 executions. The full suite detects every controlled mutant and flags no controls (exact 95% intervals: recall 0.943-1.00; specificity 0.894-1.00), whereas runtime/shape checks detect 9.5%. Matched PyTorch and JAX implementations yield identical decisions for five definitions. A public-patch pilot contributes five buggy/fixed micro-replay pairs: every buggy replay violates its prespecified contract and every fixed replay passes, although these reductions are not full historical environments and the exact interval 
    
[^62]: 阻断不等于修复：利用反例与运行时证据验证 C/C++ 空间越界补丁

    Blocked Is Not Fixed: Validating C/C++ Spatial Out-of-Bounds Patches with Counterexamples and Runtime Evidence

    [https://arxiv.org/abs/2612.01207](https://arxiv.org/abs/2612.01207)

    提出无需重编译的补丁验证器 Assay，通过将 LLM 限制在隔离容器中进行输入生成，并利用二进制元数据定位未受保护的高风险调用点、结合可达性反馈合成可重放的残余反例，以运行时证据判定 C/C++ 空间越界补丁是否真正修复漏洞。

    

    仅因原始漏洞证明输入不再崩溃就接受安全补丁，会导致残存漏洞路径的不完整修复被放过；然而我们的实证研究表明，LLM 漏洞验证器给出的反驳理由中只有 14.3% 是有源码依据的。我们将补丁接受问题形式化为带弃权的选择性预测，并提出了 Assay——一个无需重编译的、面向跨过程 C/C++ 空间越界补丁的验证器。与模糊测试（难以应对结构化输入格式且不做接受决策）以及轻信模型反驳结论的审查方法不同，Assay 将 LLM 的角色限定在隔离容器内的输入生成上，同时在宿主侧保留最终裁决。它利用二进制调试与链接元数据确定性地定位未受保护的高风险调用点，随后通过两个带有可达性反馈的隔离会话来合成可重放的残余反例。任何能够稳定使修复后构建崩溃的输入（摘要在此处截断）……

    arXiv:2612.01207v1 Announce Type: cross  Abstract: Accepting security patches solely because the original proof-of-vulnerability (PoV) input no longer crashes admits incomplete fixes with residual paths, yet our empirical study shows only 14.3% of refutation rationales from LLM vulnerability verifiers are source-grounded. We formulate patch acceptance as selective prediction with abstention and present Assay, a recompilation-free validator for interprocedural C/C++ spatial out-of-bounds patches. Unlike fuzzing (which struggles with structured formats and makes no acceptance decisions) and review methods trusting model refutations, Assay confines the LLM to input generation in isolated containers while retaining host-side adjudication. It uses binary debug and linkage metadata to deterministically locate unprotected high-risk call sites, then runs two isolated sessions with reachability feedback to synthesize replayable residual counterexamples. Any input reliably crashing the fixed bui
    
[^63]: 截图并非状态：面向GUI代理的事务性验证与编译

    Screenshots Are Not State: Transactional Verification and Compilation for GUI Agents

    [https://arxiv.org/abs/2611.39728](https://arxiv.org/abs/2611.39728)

    提出CommitJIT运行时包装器，将GUI代理的验证从每个视觉步骤转移到状态变更和策略边界，通过预写saga日志、分级视觉验证和重放编译解决多步骤企业任务的静默失败问题。

    

    GUI代理在多步骤企业任务中仍然会静默失败：当表单从未提交、遗漏了必需的标签页或文件、崩溃后记录被重复创建、或违反了策略时，它们却报告任务已完成。在每一步之前添加视觉-语言批评器会因两个结构性原因而适得其反：较小的每步误报率会随任务步数的增加呈指数级累积，而且单个活动窗格的截图无法观察到屏幕外的标签页、已关闭的文件夹、后台文件或崩溃前已提交的先前写入。我们提出了CommitJIT，这是一个运行时包装器，将验证从每个视觉步骤转移到状态变更和策略边界处（K << T）。CommitJIT结合了快速的确定性提交前溯源、策略检查与预写saga日志记录、采用浏览器规范化本地4B视觉检查及与场景匹配的校准的分级事后写入验证阶梯，以及经过验证的重放编译，可在UI升级后进行修复。

    arXiv:2611.39728v1 Announce Type: new  Abstract: GUI agents still fail silently on multi-step enterprise tasks, reporting completion when a form was never submitted, a required tab or file was missed, a record was duplicated after a crash, or a policy was violated. Adding a vision-language critic before every step backfires for two structural reasons: small per-step false-positive rates compound exponentially with horizon length, and a single active-pane screenshot cannot observe off-screen tabs, closed folders, background files, or prior writes committed before a crash. We introduce CommitJIT, a runtime wrapper that moves verification from every visual step to state-mutating and policy boundaries (K << T). CommitJIT combines fast deterministic before-commit provenance, policy, and write-ahead saga logging with a graded post-write verification ladder, chrome-normalized local 4B visual checks with regime-matched calibration, and verified replay compilation that repairs across UI upgrade
    
[^64]: 语言模型还需要编译器吗？可执行文件的直接编辑与解码瓶颈

    Do Language Models Still Need the Compiler? Direct Editing of Executables and the Decoding Bottleneck

    [https://arxiv.org/abs/2611.35246](https://arxiv.org/abs/2611.35246)

    该研究让六个语言模型在无源代码的情况下直接编辑AArch64可执行文件的二进制位，发现各模型成功率差异悬殊（5%–98%），反汇编列表能显著提升成功率，而输出长度限制构成的解码瓶颈是关键制约因素。

    

    背景：软件有时必须在没有源代码的情况下进行修改——源代码可能已丢失、无法重新构建或属于第三方。此时维护意味着对可执行文件打补丁，而语言模型可以自己完成这种修改。研究目标：测量语言模型通过直接编辑二进制位来改变小型可执行文件行为的频率，分别在有/无源代码和反汇编列表的条件下进行，并分析失败的运行在何处出错。方法：六个模型接收一个约1.5千字节、以二进制位形式表示的AArch64可执行文件和一个简短的修改请求。每个模型只回答一次，不使用工具，且受输出长度限制，直接对二进制位进行修改；随后通过隐藏测试运行被修改的文件。在100多个任务和6,000次运行中，提示词在源代码信息的有无以及是否附加反汇编列表方面有所变化。结果：仅提供二进制位时，各模型的解决率为5%到98%。反汇编列表提高了五个模型的解决运行数（McNemar检验，校正后p < 0.001），并使DeepSee[k的表现]……

    arXiv:2611.35246v1 Announce Type: new  Abstract: Context: Software must sometimes be changed without its source code, which is lost, cannot be rebuilt or belongs to a third party. Maintenance then means patching the executable, and a language model could make that edit itself.   Objectives: To measure how often language models change the behaviour of a small executable by editing its bits, with and without source code and a disassembler listing, and where failed runs fail.   Methods: Six models receive an AArch64 executable of about 1.5 kilobytes, written as bits, and a short change request. Each answers once, without tools and under an output limit, with edits on the bits; hidden tests run the edited file. Over 100 tasks and 6,000 runs, the prompt varies in source information and in whether it adds a disassembler listing.   Results: With the bits only, the models solve 5 to 98 percent. The listing raises the runs solved for five models (McNemar, adjusted $p < 0.001$) and takes DeepSee
    
[^65]: 用例表如何支持解释需求的获取

    How Use Case Tables Enable the Elicitation of Explanation Needs

    [https://arxiv.org/abs/2611.32809](https://arxiv.org/abs/2611.32809)

    本研究探讨了用例表能否作为原型测试的替代方案，在软件开发早期获取用户的解释需求，并通过让用户阅读用例描述的实证研究加以验证。

    

    [背景与动机] 随着软件系统日益融入人们的日常生活——例如驾驶辅助系统或智能家居应用——它们也变得越来越复杂。在使用复杂软件时，可能会产生对解释的需求。目前，解释需求通常通过测试原型或现有软件来获取。然而，软件交互的详细文档（如用例表）可能是一种合适的替代方案。由于用例能够早期揭示系统内的关键交互，因此将其作为解释需求的来源颇具吸引力。[问题] 目前尚不清楚用例是否能够支持解释需求的获取，或者换个角度看，将其用于此目的是否可取。[主要思路/结果] 我们开展了一项研究，让用户仔细阅读现有用例的描述部分……

    arXiv:2611.32809v1 Announce Type: new  Abstract: [Context and motivation] While software systems get more integrated into people's daily lives - like driver-assistance systems or smart-home applications - they are also becoming increasingly complex. When complex software is used, needs for explanations may arise. At present, explanation needs are usually elicited through the testing of prototypes or existing software. However, detailed documentation of software interactions, such as use case tables, might be a suitable alternative. Since use cases provide early insights into the key interactions within the system, they are appealing to employ as resources for explanation needs. [Question/problem] As of now, it remains unclear whether use cases allow the elicitation of explanation needs. Or, from a different perspective, whether their utilization for this purpose is desirable. [Principal ideas/results] We conducted a study in which users perused the description sections of use cases ext
    
[^66]: OWE-Bench：一个用于衡量真实世界工程能力的长时程基准

    OWE-Bench: A long-horizon benchmark for measuring real-world engineering

    [https://arxiv.org/abs/2611.30017](https://arxiv.org/abs/2611.30017)

    OWE-Bench是一个由领域专家设计的、包含26个长时程真实工程任务（涵盖软件、物理、机器学习和科学计算）的基准，用于评估AI模型的实际工程能力，目前最佳前沿模型得分仅为54.6%。

    

    我们提出了OWE-Bench（OpenWorldEngineer-Bench），这是一个包含26个长时程工程任务的基准，这些任务由软件工程、物理工程、机器学习和科学计算领域的专家撰写。任务范围从优化内核、设计飞机，到识别引发地震的断层。每个任务都需要大量的领域知识和工程工作，模型平均每个任务消耗数亿个token。解决方案根据速度、成本和准确性等实用指标进行评分，既包括智能体可以测试的给定用例，也包括工程师从任务描述中可以预期的隐藏用例。目前表现最好的前沿模型Claude Fable 5.2得分为54.6%，平均每个任务消耗2.11亿个token。我们强调了两个发现：首先，当模型获得更多时间时，它们会使用更多的测试时计算并获得更高的分数；其次，模型在……方面的扩展方式各不相同（原文在此截断）。

    arXiv:2611.30017v1 Announce Type: new  Abstract: We present OWE-Bench (OpenWorldEngineer-Bench), a benchmark of 26 long-horizon engineering tasks written by domain experts in software engineering, physical engineering, machine learning, and scientific computing. Tasks range from optimizing kernels and designing an aircraft, to identifying the faults responsible for an earthquake. Each task requires significant domain knowledge and engineering work, with models averaging hundreds of millions of tokens per task. Solutions are scored on practical measures such as speed, cost and accuracy, both on provided cases the agent could test against and on hidden cases that an engineer would expect from the task description. The best-performing frontier model so far, Claude Fable 5.2, scores 54.6% and averages 211 million tokens per task. We highlight two findings. First, when models are given more time, they use more test-time compute and achieve higher scores. Models also scale differently with t
    
[^67]: 水平不是秩：对10个已发布共形预测库中分位数到索引转换的实证审计

    A level is not a rank: an empirical audit of quantile-to-index conversion in 10 released conformal-prediction libraries

    [https://arxiv.org/abs/2611.23329](https://arxiv.org/abs/2611.23329)

    该论文对10个已发布的共形预测库中39处“置信水平转换为索引”的代码位置进行了实证审计，发现部分库将置信水平错误地解析为分位数秩，在特定样本量下导致实际覆盖率偏离理论保证。

    

    背景。0.90水平的共形区间只有在正确的秩处才能保持其保证：一个新分数以概率r/(n+1)落在n个分数中第r小者或以下。我们所研究的库却将置信水平传递给分位数函数，这可能落在其他位置。当n=20时，statsforecast区间的上端位于第18.05个位置，而秩19才是所要求的。目标。已安装的代码在哪里解析出错误的秩，覆盖率上的代价是多少，以及当没有秩能达到该水平时它返回什么？方法。我们审计了10个固定版本软件包中共39处将水平转换为索引的代码位置，这是一个指定名称的集合而非系统性搜索。其中12处通过实际运行来分类，11处通过它们共享的numpy方法分类，其余通过源代码分类。覆盖率在相同的分数上与所要求的秩进行配对比较。结果。所有7个表格实现都达到了所要求的秩。在darts中，在一条代码路径上，当秩一致时覆盖率不变（0.0000），而0.0280到0.[原文摘要在此处截断]

    arXiv:2611.23329v1 Announce Type: new  Abstract: Context. A conformal interval at 0.90 keeps that guarantee only at the right rank: a fresh score falls at or below the rth smallest of n with probability r/(n + 1). The libraries we study instead hand a level to a quantile function, which can land elsewhere. At n = 20, the upper end of statsforecast's interval sits at position 18.05 where rank 19 is required. Objective. Where does installed code resolve the wrong rank, at what cost in coverage, and what does it return when no rank reaches the level? Method. We audit 39 sites where a level becomes an index in 10 pinned packages, a named set rather than a systematic search. 12 are classified by running them, 11 through their shared numpy method, the rest from source. Coverage is paired against the required rank on the same scores. Results. All 7 tabular implementations reach the required rank. In darts, on one code path, coverage is unchanged (0.0000) where the ranks agree and 0.0280 to 0.
    
[^68]: 软件设计中的前提恢复：这一决策建立在什么之上？

    Premise Recovery in Software Design: What Does This Decision Rest On?

    [https://arxiv.org/abs/2611.21367](https://arxiv.org/abs/2611.21367)

    该论文提出“前提恢复”新任务，即在架构决策记录（ADR）未明确声明其依赖的先前决策时，自动从历史记录中识别出这些前提，并构建了首个包含 1,060 条 ADR 和 1,529 个标注配对的高质量基准数据集，用于评估大语言模型在该任务上的表现。

    

    设计决策塑造软件架构，将它们记录下来可以保存决策背后的原因。架构决策记录（ADR）用于捕捉这些决策，每条记录包含其上下文、选择和后果。一个决策可能依赖于更早的决策：撤销其中一个将迫使依赖它的决策被重新审查。我们将这些被依赖的早期决策称为前提。然而，ADR 并不总是明确指出其前提。当某个决策被撤销时，工程师会废止其 ADR 并手动搜索其影响范围，这种搜索可能会遗漏基于未命名前提的 ADR。我们将其定义为前提恢复任务：给定一条标识符被遮蔽的 ADR，在更早的记录中找出它的前提。我们从 36 个代码仓库中收集了 1,060 条 ADR，并为 60 个目标 ADR 标注了 1,529 个候选配对。两个 LLM 标注者之间的一致性达到 κ = 0.859；一名独立的人类标注者在不知晓其标签的情况下，在 32 个前提中的 30 个上与明确/隐式标签一致（κ = 0.875）。我们比较了 7 个开放权重模型与 2 个基线……

    arXiv:2611.21367v1 Announce Type: cross  Abstract: Design decisions shape software architecture, and writing them down preserves the reasons behind it. Architecture decision records (ADRs) capture them, each with its context, choice, and consequences. A decision can depend on earlier ones: reversing one of them would force its review. We call these its premises. Yet ADRs do not always name their premises. When a decision is reversed, engineers supersede its ADR and search by hand for what it affects. That search can miss ADRs resting on an unnamed premise. We frame this as premise recovery: given an ADR with identifiers masked, find its premises among earlier records. We collect 1,060 ADRs from 36 repositories and label 1,529 candidate pairs for 60 target ADRs. Two LLM annotators agree at \k{appa} = 0.859. An independent human annotator, blind to their labels, agrees with the stated/implicit tag on 30 of 32 premises (\k{appa} = 0.875). We compare 7 open-weight models with 2 baselines t
    
[^69]: JoyFrontBench：通过面向目标的验收契约评估前端编码智能体

    JoyFrontBench: Evaluating Front-End Coding Agents through Goal-Oriented Acceptance Contracts

    [https://arxiv.org/abs/2611.14952](https://arxiv.org/abs/2611.14952)

    JoyFrontBench是一个通过面向目标的验收契约评估前端编码智能体的基准，它明确区分“部分实现”与“应用成功”，要求在同一次运行中所有核心任务在相同产物上全部通过才算应用成功。

    

    前端编码智能体被期望能够生成满足用户目标的应用程序，然而高任务得分可能与关键工作流程中的失败并存。因此，评估这些智能体需要在“部分实现”与“应用成功”之间做出明确区分。我们提出了JoyFrontBench，这是一个通过面向目标的验收契约来实现这一区分的基准。每份契约在生成之前即确定核心任务和强制性标准：只有当所有强制性标准均被满足且达到共享的完成阈值时，核心任务才算通过；而应用成功则要求在同一次运行中，所有核心任务在同一个操作产物上全部通过。JoyFrontBench源自从业者的实际需求，包含100个前端开发问题、764个任务和2,596个原子标准，并附有经过审查的标注，将用户目标与核心任务及证据要求相互关联。评估框架结合了……

    arXiv:2611.14952v2 Announce Type: replace  Abstract: Front-end coding agents are expected to produce applications that fulfill user goals, yet high task scores can coexist with failures in essential workflows. Evaluating these agents therefore requires an explicit distinction between partial implementation and application success. We introduce JoyFrontBench, a benchmark that makes this distinction through goal-oriented acceptance contracts. Each contract identifies core tasks and mandatory criteria before generation: a core task passes only when all mandatory criteria are satisfied and a shared completion threshold is met, while application success requires every core task to pass on the same operational artifact within a single run. Derived from practitioner requirements, JoyFrontBench comprises 100 front-end development problems, 764 tasks, and 2,596 atomic criteria, with reviewed annotations linking user goals to core tasks and evidence requirements. The evaluation framework combine
    
[^70]: BOXBOX：面向长期运行性能优化的递归式智能体框架自我改进

    BOXBOX: Recursive Harness Self-Improvement for Long-Running Performance Optimization

    [https://arxiv.org/abs/2611.09218](https://arxiv.org/abs/2611.09218)

    BOXBOX让智能体能够在长期运行的任务中递归地自我改进自己的执行框架（通过智能体触发的框架修订与内核管理的热重载机制），并在PerfRace基准上以匹配的测试预算下比冻结框架、离线框架演化和框架扩展方法取得更高的加速比和效率。

    

    自动化的智能体框架优化通过从执行轨迹和任务反馈中学习来改进智能体。现有的离线方法使用参考答案来优化框架，以便在保留任务上复用。然而，许多现实世界的任务是开放式的，而长时间运行会暴露出离线优化的框架可能无法应对的新困难。为了研究这些场景下的框架优化，我们提出了PerfRace，一个针对软件项目长期运行性能优化的基准，并研究智能体能否在正在进行的任务中利用任务特定的经验来递归地改进其框架。为此，我们提出了BOXBOX，它支持由智能体触发的框架修订和内核管理的热重载，同时保留执行上下文。我们在匹配的测试时预算下，将BOXBOX与冻结框架、离线框架演化和框架扩展方法在PerfRace上进行比较。BOXBOX以更高的效率实现了更高的加速。

    arXiv:2611.09218v1 Announce Type: new  Abstract: Automated harness optimization improves agents by learning from trajectories and task feedback. Existing offline methods use reference answers to optimize harnesses for reuse on held-out tasks. However, many real-world tasks are open-ended, while long runs expose new difficulties that offline-optimized harnesses may not address. To study harness optimization in these settings, we introduce PerfRace, a benchmark for long-running performance optimization of software projects, and investigate whether agents can use task-specific experience to recursively improve their harnesses during an ongoing task. To this end, we introduce BOXBOX, which enables agent-triggered harness revision and kernel-managed hot reloading while preserving execution context. We evaluate BOXBOX on PerfRace under matched test-time budgets, comparing it with Frozen Harness, offline Harness Evolution, and Harness Scaling. BOXBOX achieves higher speedup with more efficien
    
[^71]: 通往真实世界的最后一英里：作为解决真实世界任务的可复用构建块的智能体原生原语

    The Last Mile to the Real World: Agent-Native Primitives as Reusable Building Blocks for Solving Real-World Tasks

    [https://arxiv.org/abs/2611.07461](https://arxiv.org/abs/2611.07461)

    提出智能体原生原语与 HEELO 框架，通过为资源配备常驻 LLM 并从原语库组合出任务专用框架，弥合从获取资源到实际应用资源之间“通往真实世界的最后一英里”。

    

    智能体如何端到端地处理真实世界任务？配备各自框架的前沿模型在真实世界基准测试中仍然表现不佳：在 Terminal-Bench 4.0 上，GPT-5.6 Sol 配合 Codex 仅解决 37.3% 的任务，Claude Opus 5 配合 Claude Code 解决 51.8%。这些任务在从获取资源到应用资源的步骤上失败，我们将其称为通往真实世界的最后一英里。现有方法只是将资源置于可及范围内，却把应用资源的能力留给调用者，因此每个框架都需要重建这种能力。我们提出了智能体原生原语——一种可复用的单元，它为资源配备一个常驻 LLM，该 LLM 能在上下文中应用该资源并与其他原语通信；同时提出 HEELO（围绕不断演化的智能体原生原语构建的框架工程方法，用于真实世界任务的最后一英里），这是一个从此类原语库为每个任务构建框架的框架工程方法。HEELO 将任务所需的原语组合成任务特定的框架……

    arXiv:2611.07461v1 Announce Type: cross  Abstract: How can an agent handle a real-world task end to end? Frontier models with their own harnesses still fall short on real-world benchmarks: on Terminal-Bench 4.0, GPT-5.6 Sol with Codex resolves 37.3% of the tasks and Claude Opus 5 with Claude Code 51.8%. These tasks fail at the step from reaching a resource to applying it, which we call the last mile to the real world. Existing approaches put the resource within reach but leave the competence to apply it with the caller, so each harness rebuilds that competence. We introduce agent-native primitives, reusable units that equip a resource with a resident LLM that applies it in context and communicates with other primitives, and HEELO (Harness Engineering around Evolving Agent-Native Primitives for the Last Mile to Real-WOrld Tasks), a harness engineering framework that builds each task's harness from a library of such primitives. HEELO composes the primitives a task needs into a task-speci
    
[^72]: 检测并不足够：作为可测试程序假设的推理轨迹

    Detection Is Not Enough: Reasoning Traces as Testable Program Hypotheses

    [https://arxiv.org/abs/2610.30200](https://arxiv.org/abs/2610.30200)

    该研究发现，在没有参考解答、评判模型和权重更新的条件下，对大模型推理轨迹的自检验存在结构性上限——多数错误轨迹源于正确执行了错误的计划，因此仅仅依靠检测并不足够，应将推理轨迹视为可测试的程序假设。

    

    arXiv:2610.30200v1 公告类型：新论文 摘要：当语言模型被部署时，并不存在参考解答，因此模型写出的推理轨迹是判断其答案的唯一证据。各类无参考的替代方案各有不同的失败方式：自我评估会损害它本想保护的答案；采样一致性衡量的是稳定性而非正确性；而扰动研究则是从人工编写的模板中读取预期答案，评估的对象是模型而非轨迹本身。我们探究在没有参考解答、没有评判模型、也没有权重更新的条件下，单条推理轨迹能够被验证到什么程度，并发现：对于在 GSM8K 数据集上使用的冻结 LLaMA-2-7B-chat 模型，限制此类验证流程的并非检测能力。将轨迹与自身进行检验可以达到 0.741 的 AUROC，并因一个结构性原因而止步于此：三分之二的错误轨迹并未陈述任何错误的等式——它们正确地执行了一个错误的计划；而且在“错误计划”导致的失败案例中，检测器标记错误轨迹的频率反而低于标记正确轨迹的频率。基于候选派生的（摘要在此处截断）

    arXiv:2610.30200v1 Announce Type: new  Abstract: When a language model is deployed, no reference solution exists, so the reasoning trace it writes is the only evidence for judging its answer. The reference-free substitutes each fail differently: self-assessment degrades the answer it was meant to protect, sampling agreement measures stability rather than correctness, and perturbation studies read the expected answer off a human-written template, grading a model rather than a trace. We ask how far a single trace can be verified with no reference solution, no judge model and no weight update, and find, for a frozen LLaMA-2-7B-chat on GSM8K, that detection is not what limits such a pipeline. Checking a trace against itself reaches an AUROC of 0.741 and stops there for a structural reason: two thirds of wrong traces state no false equation, having executed a mistaken plan correctly, and on wrong-plan failures the detector flags a wrong trace less often than a right one. A candidate-derived
    
[^73]: MAP4CS：一个用于高效代码检索器微调的多维数据剪枝框架

    MAP4CS: A Multi-dimensional Data Pruning Framework for Efficient Code Retriever Fine-tuning

    [https://arxiv.org/abs/2610.11727](https://arxiv.org/abs/2610.11727)

    提出MAP4CS自适应数据剪枝框架，通过融合句法结构、语义多样性和分布表示三个维度，从大规模代码语料库中筛选出高质量核心子集，从而实现更高效、更高质量的代码检索器微调。

    

    检索增强生成（RAG）已成为软件工程领域中利用领域特定知识增强大语言模型（LLMs）能力的基石。然而，由于大规模代码语料库中固有的噪声和冗余，将检索器适配到不断演化的代码仓库仍然充满挑战。在完整语料库上进行标准微调不仅计算成本高昂，而且由于低质量样本导致的负迁移，往往会带来次优性能；相反，简单的随机采样又无法保证数据的代表性。为应对这些挑战，我们提出了MAP4CS（面向代码搜索的多维感知剪枝），一个自适应数据剪枝框架。MAP4CS通过整合句法结构、语义多样性和分布表示来识别一个小而高质量的核心子集，随后经过严格的基于规则的过滤流程。在两个大规模数据集上的大量实验证明了该方法的有效性。

    arXiv:2610.11727v1 Announce Type: cross  Abstract: Retrieval-Augmented Generation (RAG) has become a cornerstone in software engineering for enhancing Large Language Models (LLMs) with domain-specific knowledge. However, adapting retrievers to evolving code repositories remains challenging due to the noise and redundancy inherent in massive code corpora. Standard fine-tuning on the full corpus is computationally expensive and often leads to sub-optimal performance due to negative transfer from low-quality samples. Conversely, simple random sampling fails to guarantee data representativeness.   To address these challenges, we propose MAP4CS (Multi-dimensional Awareness Pruning for Code Search), an adaptive data pruning framework. MAP4CS identifies a small, high-quality core subset by integrating syntactic structure, semantic diversity, and distributional representation, followed by a rigorous rule-based filtering pipeline. Extensive experiments on two large-scale datasets demonstrate th
    
[^74]: 评估本地语言模型智能体在可复现数据工程中的表现：一项针对移动性工作流的实证软件工程研究

    Evaluating Local Language Model Agents for Reproducible Data Engineering: An Empirical Software Engineering Study of Mobility Workflows

    [https://arxiv.org/abs/2610.11482](https://arxiv.org/abs/2610.11482)

    该研究构建了一个包含十五个移动性工作流任务的基准测试，通过确定性检查器系统评估了十种本地部署的开源权重LLM智能体在生成正确且可复现数据工程制品方面的能力，并量化了闭环工作区条件等因素的影响。

    

    背景：大语言模型（LLM）智能体正被越来越多地用作软件和数据工程助手，然而关于可本地部署的开源权重智能体的证据仍然有限。现有评估往往侧重于文本回复或孤立的代码生成，而非完整工程制品的有效性。目标：我们评估本地LLM智能体能否产出正确且可复现的数据工程制品，量化闭环工作区条件的影响，并考察模型规模、架构、量化、运行时、工具使用和失败模式方面的权衡。方法：我们构建了一个包含十五个移动性工作流任务的基准测试，涵盖数据发现、连接器、运输数据处理、语义增强、特征工程、验证、可视化和报告生成。确定性检查器用于评估生成的脚本、数据表、结构化文件、图形和报告。我们对十种本地配置进行了评估。

    arXiv:2610.11482v1 Announce Type: cross  Abstract: Context: Large language model (LLM) agents are increasingly used as software and data-engineering assistants, yet evidence about locally deployable open-weight agents remains limited. Existing evaluations often emphasize textual responses or isolated code generation rather than the validity of complete engineering artifacts.   Objectives: We evaluate whether local LLM agents can produce correct and reproducible data-engineering artifacts, quantify the effect of a closed-loop workspace condition, and examine trade-offs in model scale, architecture, quantization, runtime, tool use, and failure.   Methods: We introduce a benchmark of fifteen mobility-workflow tasks covering data discovery, connectors, transport-feed processing, semantic enrichment, feature engineering, validation, visualization, and reporting. Deterministic checkers assess generated scripts, tables, structured files, figures, and reports. Ten local configurations are eval
    
[^75]: 编码智能体的自我纠正应承载多少证据？面向自蒸馏的自适应Dirichlet证据

    How Much Evidence Should a Coding Agent's Self-Correction Carry? Adaptive Dirichlet Evidence for Self-Distillation

    [https://arxiv.org/abs/2610.08514](https://arxiv.org/abs/2610.08514)

    该论文提出有效证据自蒸馏（EESD），利用Dirichlet后验将执行相关性与证据量分开建模，为编码智能体的自我纠正生成经不确定性惩罚的学习权重，在八个观测下相比固定质量方法显著降低了未来结果的NLL。

    

    执行反馈使编码智能体能够修改程序并从自身的纠正中学习。一次纠正的学习权重应当同时反映其执行所支持的转移，以及该支持背后证据的数量。我们提出了有效证据自蒸馏，它将这两个量分开表示：归一化的执行相关性决定相对转移支持和有效伪计数质量；随后由Dirichlet后验产生一个经不确定性惩罚的权重，用于基于KL锚定的纠正学习。在对称先验下，改变质量可保持类别排序，且有效质量得到的监督系数以其匹配的固定质量对应值为上界。在四个模型-领域的历史扫描实验中，将可见观测次数从一增加到八，可使未来结果的NLL降低55.0–59.3%。在八次观测时，有效质量在全部四个对比中均取得了比固定质量更低的NLL。

    arXiv:2610.08514v1 Announce Type: new  Abstract: Execution feedback lets coding agents revise programs and learn from their own corrections. A correction's learning weight should reflect both the transitions supported by its executions and the amount of evidence behind that support. We introduce Effective-Evidence Self-Distillation (EESD), which represents these quantities separately. Normalized execution relevance determines relative transition support and an effective pseudo-count mass; a Dirichlet posterior then produces an uncertainty-penalized weight for KL-anchored correction learning. Under a symmetric prior, changing mass preserves category ordering, and effective mass yields a supervised coefficient bounded by its matched fixed-mass counterpart. Across four model-domain history sweeps, increasing visible observations from one to eight reduces future-outcome NLL by 55.0-59.3%. At eight observations, effective mass achieves lower NLL than fixed mass in all four comparisons. In t
    
[^76]: LLMVul：一个来自真实生产仓库的LLM生成C/C++函数漏洞标注数据集

    LLMVul: A Vulnerability-Labeled Dataset of LLM-Generated C/C++ Functions from Real Production Repositories

    [https://arxiv.org/abs/2609.10945](https://arxiv.org/abs/2609.10945)

    该论文提出了LLMVul数据集，通过从GitHub真实生产仓库中挖掘AI辅助开发活动，构建了包含来自226个仓库的21,430个LLM生成的C/C++函数并带有漏洞标注的数据集，填补了研究真实场景下LLM生成代码安全缺陷的空白。

    

    大语言模型（LLM）越来越多地被用于生成和辅助软件开发，然而现有的漏洞数据集主要集中于人类编写的代码或受控的提示环境。这限制了研究真实软件项目中LLM生成代码的安全缺陷的能力。我们提出了LLMVul，这是一个从真实生产仓库中挖掘的LLM生成C/C++函数的漏洞标注数据集。我们从GitHub上挖掘了2022年11月13日至2026年9月3日这4年间的AI辅助开发活动，使用了提交元数据和AI相关署名证据等来源信号。经过过滤和去重后，LLMVul包含来自226个仓库的21,430个唯一的C/C++函数，以及仓库、提交、函数、来源和AI工具等元数据。我们使用互补的静态分析和基于模式的技术组合来建立漏洞标签。

    arXiv:2609.10945v1 Announce Type: new  Abstract: Large language models (LLMs) are increasingly used to generate and assist with software development, yet existing vulnerability datasets largely focus on human-written code or controlled prompting environments. This limits the ability to study security weaknesses in LLM-generated code as it appears in real-world software projects. We present LLMVul, a vulnerability-labeled dataset of LLM-generated C/C++ functions mined from real production repositories. We mine AI-assisted development activity from GitHub over a 4 year period, from November 13, 2022 to September 3, 2026, using provenance signals such as commit metadata and AI-related authorship evidence. After filtering and deduplication, LLMVul contains 21,430 unique C/C++ functions from 226 repositories, together with repository, commit, function, provenance, and AI-tool metadata. We establish vulnerability labels using an ensemble of complementary static-analysis and pattern-based tec
    
[^77]: Vero：AI代理能否构建经过正式验证的软件仓库？

    Vero: Can AI Agents Build Formally Verified Software Repositories?

    [https://arxiv.org/abs/2608.13522](https://arxiv.org/abs/2608.13522)

    Vero是首个在仓库级别评估AI代理联合实现和证明合成能力的基准，填补了现有基准在真实多模块代码库上的空白。

    

    arXiv:2608.13522v1 公告类型：交叉 摘要：AI代理越来越多地用于编程，但对其生成代码的正确性不提供任何保证。经过验证的代码生成，即代理同时生成实现及其规范的机器检查证明，为可信赖的AI生成软件提供了一条更强的路径。现有这一方向的基准要么专注于单个函数，要么仅评估在提供实现情况下的证明生成。代理能否在真实的多模块代码库中做出连贯的实现和证明选择仍是一个未解决的问题。为填补这一空白，我们引入了Vero，这是首个在仓库级别评估联合实现和证明合成的基准。Vero包含43个多模块实例，源自真实世界的仓库，涵盖Python、Dafny、Verus和Coq，并覆盖从加密协议到分布式系统的多样领域。每个实例由一个多模块任务组成。

    arXiv:2608.13522v1 Announce Type: cross  Abstract: AI agents are increasingly used for programming, but do not provide any guarantee on the correctness of generated code. Verified code generation, in which an agent produces both an implementation and a machine-checked proof of its specification, offers a stronger path toward trustworthy AI-generated software. Existing benchmarks in this direction either focus on individual functions or only evaluate proof generation with provided implementations. It is still an open question whether agents can make coherent implementation and proof choices across real multi-module codebases. To bridge this gap, we introduce Vero, the first benchmark to evaluate joint implementation and proof synthesis at the repository level. Vero contains 43 multi-module instances sourced from real-world repositories spanning Python, Dafny, Verus, and Coq, and covering diverse domains from cryptographic protocols to distributed systems. Each instance consists of a mul
    
[^78]: COMPAS：面向代码生成优化的难度感知联合搜索

    COMPAS: Difficulty-Aware Joint Search for Optimizing Code Generation

    [https://arxiv.org/abs/2608.04336](https://arxiv.org/abs/2608.04336)

    提出了COMPAS，一种难度感知的代码生成优化方法，通过低成本模型选择与提示词-解码设置联合搜索学习分组特定的质量-成本前沿，并在线地将每个任务路由到与其难度相匹配的最优配置。

    

    代码生成系统在每次调用大语言模型（LLM）时都会涉及模型、提示词和解码设置的选择。然而，现有的优化方法通常只调整其中部分选项，或对所有任务采用统一的固定配置：全局优化器为所有任务搜索单一配置，路由器只负责选择模型，而提示词优化器则将模型和解码设置保持固定。这使得这些选项之间的联合性、分组特定的交互关系尚不明确。因此，我们研究了这些选择之间的交互方式，并观察到提示词与解码设置之间存在交互作用、调优效果因模型而异，且最佳配置随任务难度而变化。基于这些观察，我们提出了COMPAS（针对模型、提示词和解码设置的代码生成优化），这是一种难度感知的方法，通过低成本模型选择和提示词-解码联合搜索来学习分组特定的质量-成本前沿，然后在线地将每个测试任务路由到其匹配的前沿。

    arXiv:2608.04336v2 Announce Type: replace-cross  Abstract: Code generation systems make each LLM call with a model, a prompt, and decoding settings. However, existing optimization methods usually tune only part of these choices or use one fixed configuration for all tasks: global optimizers search one configuration for all tasks, routers choose only a model, and prompt optimizers keep the model and decoding settings fixed. This leaves their joint, group-specific interactions unclear. We therefore examine how these choices interact and observe that prompts and decoding settings interact, tuning effects vary by model, and the best configuration varies by task difficulty. Guided by these observations, we introduce COMPAS (Code-generation Optimization over Models, Prompts, And Decoding Settings), a difficulty-aware method that learns group-specific quality-cost fronts through low-cost model selection and joint prompt-decoding search, then routes each test task to its matching front online 
    
[^79]: Specular：真实世界系统的“一键式”模型检测

    Specular: Push-Button Model Checking of Real-World Systems

    [https://arxiv.org/abs/2607.25333](https://arxiv.org/abs/2607.25333)

    Specular 利用 AI 智能体全自动地对真实世界系统代码进行模型检测——无需人工干预即可推断正确性属性并构建 TLA+ 形式化模型，且能为发现的每个缺陷生成可在原始代码上重放的可执行测试。

    

    模型检测能够在并发与分布式系统中发现深层次的缺陷，但将其应用于真实世界的系统代码需要大量专业知识和昂贵的人工投入，包括构建形式化模型、识别正确性属性，以及保持模型与不断演进的实现之间的一致性。我们提出了 Specular，一种智能体化的工具，使真实世界系统代码的模型检测完全自动化，让形式化推理触手可及，惠及每一位开发者。Specular 使用 AI 智能体从系统工件中自动推断正确性属性并构建形式化模型（采用 TLA+），全程无需人工干预。对于其发现的每一个缺陷，Specular 都会生成一个可执行的测试，在原始代码上重现该缺陷，让开发者无需具备形式化方法的专业知识即可获得可操作的结果。Specular 解决了两个关键挑战。首先，模型检测需要有效的抽象才能使状态空间探索变得可行。Specular 使用 prop……（原文摘要至此处截断）

    arXiv:2607.25333v3 Announce Type: replace-cross  Abstract: Model checking finds deep bugs in concurrent and distributed systems, but applying it to real-world system code requires substantial expertise and expensive manual effort to construct formal models, identify correctness properties, and keep models consistent with evolving implementations.   We present Specular, an agentic tool that makes model checking of real-world system code fully automatic, bringing formal reasoning within reach of every developer. Specular uses AI agents to infer correctness properties and construct formal models (in TLA+) from system artifacts, with no human intervention. For every bug it finds, Specular produces an executable test that replays the bug on the original code, giving developers actionable results without requiring formal-methods expertise. Specular addresses two key challenges. First, model checking requires effective abstractions to make state-space exploration tractable. Specular uses prop
    
[^80]: 面向测试生成的编码智能体自适应监督

    Adaptive Supervision of Coding Agents for Test Generation

    [https://arxiv.org/abs/2607.08983](https://arxiv.org/abs/2607.08983)

    该论文提出SCATE框架，将编码智能体的测试生成监督形式化为上下文老虎机问题，以自适应的自动化监督取代人工干预，克服“懒惰生成”现象，在最大化代码覆盖率收益的同时减少无效生成工作量。

    

    虽然自主编码智能体在自动化测试生成方面已取得显著进展，但它们从根本上受限于“懒惰生成”现象，即智能体过早终止任务并系统性地回避复杂的程序逻辑，导致代码覆盖率不足。目前，缓解这种过早终止问题需要持续的人机协同监督，而这种对人类直觉的严重依赖形成了瓶颈，抵消了自动化生成带来的效率优势。我们提出了SCATE，一个用于编码智能体自适应自动化监督的框架，可在测试生成过程中取代人工干预。通过将监督问题形式化为上下文老虎机问题，SCATE学会根据当前覆盖率与类可测试性指标选择最有前景的测试动作，在最大化覆盖率收益的同时最小化浪费的生成工作量。我们的实证评估表明，SCATE

    arXiv:2607.08983v2 Announce Type: replace-cross  Abstract: While autonomous coding agents have significantly advanced automated test generation, they remain fundamentally limited by lazy generation, a phenomenon where agents prematurely terminate tasks and systematically avoid complex programmatic logic, resulting in inadequate code coverage. Currently, mitigating this premature termination requires continuous human-in-the-loop supervision. This heavy reliance on human intuition creates a bottleneck that negates the efficiency gains of automated generation. We propose SCATE, a framework for adaptive, automated supervision of coding agents that replaces human intervention during test generation. By formulating supervision as a contextual bandit problem, SCATE learns to select the most promising testing actions based on the current coverage and class testability metrics, maximizing coverage gains while minimizing wasted generation effort. Our empirical evaluation demonstrates that SCATE 
    
[^81]: 建设者、防御者、破坏者：当生成式模型构建、防御和测试软件时的可测量独立性与有界自主性

    Builder, Defender, Breaker: Measurable Independence and Bounded Autonomy When Generative Models Build, Defend and Test Software

    [https://arxiv.org/abs/2607.03215](https://arxiv.org/abs/2607.03215)

    本文提出将独立性重新定义为软件生命周期角色对之间的可测量属性，并借助重合失效模型证明当生成式模型共享同一上游基底时，组织独立性不再意味着统计独立性，从而主张以有界自主取代一刀切式的人类监督要求。

    

    生成式模型如今能够编写应用代码、对代码进行加固和监控，并探测其中可利用的缺陷，因此同一族模型越来越多地同时扮演建设者、防御者和破坏者三种角色。主流观点将完全自主视为人类辅助的自然终点。本文主张一种比一刀切式要求人类监督更狭窄、也更站得住脚的立场。我们将“共享生成基底”定义为引发相关性错误的上游依赖集合（包括训练语料、模型族、对齐程序、供应商和工具链），并将独立性定义为生命周期角色对之间的可测量属性，而非任何单一参与者的固有属性。沿袭Eckhardt和Lee传统的重合失效模型表明，为什么组织独立性——验证标准历来所依赖的替代指标——一旦各角色共享同一基底，便不再意味着统计独立性；该模型还表明……

    arXiv:2607.03215v2 Announce Type: replace-cross  Abstract: Generative models now write application code, harden and monitor it, and probe it for exploitable flaws, so that one family of models increasingly plays builder, defender and breaker at once. The prevailing view treats full autonomy as the natural end point of assistance. This article argues for a narrower and more defensible position than a blanket requirement for human oversight. We define the shared generative substrate as the set of upstream dependencies (training corpus, model family, alignment procedure, vendor, toolchain) that induce correlated errors, and we define independence as a measurable property of pairs of lifecycle roles rather than an attribute of any participant. A coincident-failure model in the tradition of Eckhardt and Lee shows why organisational independence, the proxy on which verification standards have relied, no longer implies statistical independence once roles share a substrate; it also shows that 
    
[^82]: Revelio：仓库规模下经济高效的智能体内存安全漏洞检测

    Revelio: Cost-Efficient Agentic Memory Safety Vulnerability Detection at Repository Scale

    [https://arxiv.org/abs/2606.22263](https://arxiv.org/abs/2606.22263)

    Revelio是一个端到端的智能体框架，通过高效分配模型算力、结合轻量级静态预处理与可执行漏洞证明验证，实现了仓库规模下低成本、低误报的内存安全漏洞检测。

    

    即使在经过大量模糊测试和审计的软件中，内存安全漏洞仍然是一个重大威胁。大语言模型和AI编程智能体的最新进展为发现此类漏洞提供了新的机会。然而，由于推理成本高昂和漏洞报告不可靠，使仓库规模的AI漏洞检测实用化并广泛使用仍然具有挑战性。我们提出了Revelio，这是一个端到端的智能体框架，通过高效分配模型算力来降低检测成本，并通过可执行的漏洞验证来最小化误报。Revelio将低成本的模型推理与轻量级静态预处理相结合，以生成、过滤和排序漏洞假设，然后选择性地使用更强大的模型来构建可执行的漏洞证明。只有经过sanitizer检测到的内存安全违规独立确认的发现才会被报告。

    arXiv:2606.22263v2 Announce Type: replace-cross  Abstract: Memory-safety vulnerabilities remain a significant threat even in extensively fuzzed and audited software. Recent advances in large language models and AI coding agents offer new opportunities for discovering such vulnerabilities. However, making repository-scale AI vulnerability detection practical for widespread use remains challenging due to high inference costs and unreliable vulnerability reports. We present Revelio, an end-to-end agentic framework that reduces detection costs by efficiently allocating model effort and minimizes false positives through executable vulnerability verification. Revelio combines inexpensive model reasoning with lightweight static preprocessing to generate, filter, and rank vulnerability hypotheses, then selectively uses stronger models to construct executable Proofs-of-Vulnerability (PoVs). Only findings independently confirmed through sanitizer-detected memory-safety violations are reported.  
    
[^83]: SHIA：一种面向模型中心验证的直接SysML-硬件接口架构

    SHIA: A Direct SysML-Hardware Interface Architecture for Model-Centric Verification

    [https://arxiv.org/abs/2605.11248](https://arxiv.org/abs/2605.11248)

    本文提出SHIA架构，使可执行的SysML模型无需中间转换链、联合仿真平台或代理插件即可直接与物理硬件交换消息，从而将系统模型保留在硬件验证循环中，避免模型与实现脱节。

    

    基于模型的系统工程（MBSE）被广泛视为数字工程的支柱，诸如系统建模语言（SysML）之类的语言提供了捕获系统结构、行为和验证意图的手段。然而，一旦验证转移到硬件上，系统模型往往就被弃置一旁。特定领域的仿真环境、模型转换和定制的工具集成接管了工作，最初作为权威参考的模型与其本应管控的实现逐渐失去同步。本文介绍了SysML-硬件接口架构（SHIA），它将可执行的SysML模型直接保留在验证循环中，无需中间转换链、联合仿真平台或代理中介插件即可与物理硬件交换消息。SHIA通过在IBM Rhapsody中用嵌入式C++编写的SysML端服务器以及硬（件端）……来实现。

    arXiv:2605.11248v2 Announce Type: replace  Abstract: Model-Based Systems Engineering (MBSE) is widely treated as the backbone of digital engineering, with languages such as the Systems Modeling Language (SysML) providing the means to capture system structure, behaviour, and verification intent. Yet once verification moves to hardware, the system model is routinely left behind. Domain-specific simulation environments, model transformations, and bespoke tool integrations take over, and the model that began as the authoritative reference drifts out of sync with the implementation it was meant to govern. This paper introduces the SysML--Hardware Interface Architecture (SHIA), which keeps an executable SysML model directly inside the verification loop, exchanging messages with physical hardware without intermediate transformation chains, co-simulation platforms, or broker-mediated plugins. SHIA is realised through a SysML side server, written in embedded C++ within IBM Rhapsody, and a hardw
    
[^84]: 分析开源项目历史中数据库管理系统的采用情况

    Analyzing the Adoption of Database Management Systems Throughout the History of Open Source Projects

    [https://arxiv.org/abs/2605.06817](https://arxiv.org/abs/2605.06817)

    本文首次对362个GitHub热门开源Java项目进行了DBMS使用的历史性实证研究，系统分析了数据库的采用、共存与替换模式，发现MySQL和PostgreSQL是最流行的关系型数据库，而Redis和MongoDB是采用后最稳定的非关系型数据库。

    

    数据库管理系统（DBMS）被广泛用于存储、检索和管理现代应用程序所处理的数据。尽管先前的研究已经探讨了DBMS与应用程序源代码的共同演化，但对于真实系统中DBMS的采用、共同使用和替换情况仍知之甚少。本文对GitHub上托管的362个流行开源Java项目中的DBMS使用情况进行了历史性研究。我们调查了DB-Engines排名前列的DBMS的采用情况，涵盖关系型和非关系型系统。通过源代码启发式方法，我们分析了DBMS的流行度、稳定性、迁移模式、共存情况以及对象关系映射器（ORM）的作用。研究结果表明，MySQL和PostgreSQL是我们语料库中最受欢迎的DBMS。在非关系型DBMS中，Redis和MongoDB是最常用的，且在采用后往往保持稳定。相比之下，诸如HyperSQL之类的系统更容易随着项目发展而被替换。

    arXiv:2605.06817v2 Announce Type: replace  Abstract: Database Management Systems (DBMSs) are widely used to store, retrieve, and manage the data handled by modern applications. Although prior work has studied the co-evolution of DBMSs and application source code, less is known about DBMS adoption, co-use, and replacement in real systems. This paper presents a historical study of DBMS usage in 362 popular open-source Java projects hosted on GitHub. We investigated the adoption of the top DBMSs ranked by DB-Engines, covering relational and non-relational systems. Using source-code heuristics, we analyzed DBMS popularity, stability, migration patterns, co-occurrence, and the role of Object-Relational Mappers (ORMs). Our findings show that MySQL and PostgreSQL are the most popular DBMSs in our corpus. Among non-relational DBMSs, Redis and MongoDB are the most frequently used and tend to remain stable after adoption. In contrast, systems such as HyperSQL are more often replaced as projects 
    
[^85]: 跨越自然语言/程序语言边界的可达性：面向LLM集成应用的分类学驱动的数据流模型

    Reachability Across the NL/PL Boundary: A Taxonomy-Driven Dataflow Model for LLM-Integrated Applications

    [https://arxiv.org/abs/2603.28345](https://arxiv.org/abs/2603.28345)

    该论文提出PRISM——首个针对LLM调用所引入的自然语言/程序语言（NL/PL）边界的可达性模型，将LLM调用缺失的数据流摘要建模为占位符到输出的可达性，并通过分类学对无界的输入-输出关系谱系进行有限抽象。

    

    LLM API调用如今已成为无处不在的编程结构，然而它们引入了一个使传统数据流分析失效的程序边界。一个运行时值通过模板变量（即占位符）进入自然语言提示词，在LLM内部被不透明地转换，随后以代码、JSON或文本的形式重新出现并被程序消费。污点分析和程序切片等分析需要被调用者如何将输入转化为输出的数据流摘要，但LLM调用无法提供任何此类摘要，这在我们所称的NL/PL（自然语言/程序语言）边界处使这些分析失效。我们提出了PRISM，这是针对该边界的首个可达性模型。它将LLM调用所缺失的数据流摘要建模为占位符到输出的可达性。由于LLM的转换逻辑是不透明的，唯一可用的信号是输入-输出关系，而这是一个无界的谱系。因此，有限抽象不可避免，这自然引出了一个分类学。基于……

    arXiv:2603.28345v4 Announce Type: replace-cross  Abstract: LLM API calls are now a ubiquitous programming construct, yet they introduce a program boundary that defeats conventional dataflow analysis. A runtime value enters a natural-language prompt through a template variable, or placeholder, is transformed opaquely inside the LLM, and re-emerges as code, JSON, or text that the program consumes. Analyses such as taint analysis and program slicing need a dataflow summary of how a callee turns input into output, but the LLM call provides none, which breaks them at what we call the NL/PL boundary.   We propose PRISM, the first reachability model for this boundary. It models the missing dataflow summary of an LLM call as placeholder-to-output reachability. Since the transformation logic of LLMs is opaque, the only signal available is the input-output relationship, which is an unbounded spectrum. A finite abstraction is therefore unavoidable, which leads naturally to a taxonomy. Grounded in
    
[^86]: 合规即代码：Linux发行版及更广泛领域的研究

    Compliance as Code: A Study of Linux Distributions and Beyond

    [https://arxiv.org/abs/2603.01520](https://arxiv.org/abs/2603.01520)

    本文对面向开源软件的合规即代码项目进行了实证分析，研究了为五个厂商14个Linux发行版设计的1500多条合规规则，发现规则覆盖范围因厂商而异、代码片段比文字理由更具相似性，且这些规则可映射到来自政府机构、标准化组织等10多个组织的24项控制措施。

    

    合规即代码是一种新兴理念，旨在通过编程化的合规控制和检查实现合规自动化。鉴于目前相关研究较为稀缺，本文对一个面向开源软件（OSS）项目和产品的合规即代码项目进行了实证分析。所研究的数据集涵盖了为来自五个厂商的14个Linux发行版版本设计和实现的1500多条独特的合规规则。研究结果表明：（1）规则的覆盖范围在五个厂商之间存在差异；（2）为规则提供的简短理由说明未表现出统计上的相似性，但这些规则对应的简短代码片段在一定程度上显示出相似性；（3）这些规则涵盖了来自10多个不同组织的多达24项控制措施，其中包括政府机构、标准化组织和非营利协会；（4）这些规则可以映射到基本的网络安全

    arXiv:2603.01520v2 Announce Type: replace  Abstract: Compliance as code is an emerging idea about automating compliance through programmed compliance controls and checks. Given scant existing research thus far, the paper presents an empirical analysis of a compliance as code project addressing open source software (OSS) projects and products. The dataset examined covers a little over 1,500 unique compliance rules designed and implemented for 14 Linux distribution releases from five vendors. According to the results, (1) the coverage of the rules varies across the five vendors. Then, (2) the brief rationales provided for the rules do not exhibit statistical similarities but the short code snippets for these do show similarities to some extent. Furthermore, (3) as many as 24 controls are covered from over 10 different organizations, among them governmental agencies, standardization organizations, and non-profit associations. Finally, (4) the rules can be mapped to the essential cyber sec
    
[^87]: VerifyThisBench：代码、规约与证明的联合评估

    VerifyThisBench: Joint Evaluation of Code, Specifications, and Proofs

    [https://arxiv.org/abs/2505.19271](https://arxiv.org/abs/2505.19271)

    该论文提出 VerifyThisBench 基准，首次从自然语言描述出发联合评估代码实现、形式化规约提取与机器可检验证明构造，并揭示了模型程序即使通过形式验证、也与真实任务意图之间存在巨大差距——六个 SOTA 模型在 1,078 个工具-任务对上仅产出 42 个经人工验证的符合意图方案。

    

    大语言模型（LLM）在代码生成方面已展现出显著进展，但许多现有基准测试正趋于饱和，且对生成程序的可信度几乎没有保障。为了提升对模型在形式正确性方面推理过程的可观测性，我们提出了 VerifyThisBench——一个从自然语言描述出发评估端到端程序验证的新基准：模型必须（i）提取形式化规约，（ii）用支持验证的编程语言进行实现，以及（iii）构建机器可检验的证明。我们的评估揭示了形式验证与真正正确性之间的差距：虽然模型有时能够生成通过验证的程序，但其中只有很小一部分真正符合任务意图——在 1,078 个工具-任务对上，六个最先进（SOTA）模型合计仅产出 42 个经人工验证、符合意图的解决方案，其中表现最好的模型也只达到 21 个。这一差异源于……（原文摘要在此处截断）

    arXiv:2505.19271v3 Announce Type: replace  Abstract: Large language models (LLMs) have demonstrated remarkable progress in code generation, but many existing benchmarks are approaching saturation and offer little guarantee on the trustworthiness of the generated programs. To improve visibility into model reasoning on formal correctness, we introduce VerifyThisBench, a new benchmark that evaluates end-to-end program verification from natural language descriptions: models must (i) extract formal specifications, (ii) implement in a verification-aware language, and (iii) construct machine-checkable proofs. Our evaluation reveals a gap between formal verification and true correctness. While models can sometimes produce programs that pass verification, only a small fraction are actually aligned with the intended task: across 1,078 tool-task pairs, six SOTA models collectively produce just 42 human-verified intent-aligned solutions, with the best model achieving only 21. This discrepancy aris
    
[^88]: anneal：无需结构模板的原子和分子团簇全局优化

    anneal: Global Optimization of Atomic and Molecular Clusters without Structure Templates

    [https://arxiv.org/abs/2302.02811](https://arxiv.org/abs/2302.02811)

    anneal 是一个仅凭能量和力信息即可对原子和分子团簇进行全局结构优化的开源库，无需结构模板、种子结构或逐体系调参，其单一固定配置的成功率显著超过针对每个体系单独调参的 GMIN 程序。

    

    anneal 是一个开源 Rust 库，提供 C 和 Python 接口，仅凭能量和力即可定位原子团簇和刚性分子团簇的最低能量结构，无需预设晶格、种子结构或针对每个体系的调参。在 38 至 104 个原子的六个 Lennard-Jones 和 Morse 团簇上，一个固定配置在 72 次运行中有 62 次找到全局最小值，而针对每个团簇分别调参的 GMIN 仅有 29 次；且该配置在全部十二次运行中均成功求解了 75 原子的 Marks 十面体结构，中位评估次数为 44687 次。在 8 至 21 个分子的刚性 TIP4P 水团簇上，它在 168 次运行中成功 113 次，而调参后的 GMIN 仅为 51 次；两个程序都无法求解 21 分子团簇。另一种无量纲配置则根据运行过程中发现的能量自动设置温度、偏置和筛选阈值，在已知能量尺度的情况下，该配置在跨越八个数量级的能量重新标度下仍然有效，但代价更高。

    arXiv:2302.02811v5 Announce Type: replace  Abstract: anneal is an open-source Rust library, with C and Python interfaces, that locates the lowest-energy structures of atomic and rigid-molecule clusters from energies and forces alone, with no prescribed lattice, seed structure or per-system tuning. Across six Lennard-Jones and Morse clusters of 38 to 104 atoms, one fixed configuration finds the global minimum in 62 of 72 runs, compared with 29 for GMIN tuned separately for each cluster, and solves the 75-atom Marks decahedron in all twelve runs at a median of 44687 evaluations. On rigid TIP4P water clusters of 8 to 21 molecules it succeeds in 113 of 168 runs against 51 for tuned GMIN; neither program solves the 21-molecule cluster. A second, unit-free configuration sets its temperature, bias and screening threshold from the energies found during the run, remaining effective across eight orders of magnitude of energy rescaling at higher cost when the scale is known.
    

