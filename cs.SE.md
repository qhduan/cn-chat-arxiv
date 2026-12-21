# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [WebSfM: photogrammetry in a browser tab](https://arxiv.org/abs/2612.31255) | WebSfM 是一个完全在浏览器标签页中运行的开源摄影测量流程，基于 Rust、WebAssembly 和 WebGPU 实现从照片到地理参考稠密点云、数字高程模型、正射影像和纹理网格的完整重建，无需安装软件或上传数据，且精度可与 COLMAP 和 Metashape 等主流桌面软件相媲美。 |
| [^2] | [Syxplain: A language-model agent system for interpretable equation discovery with symbolic regression](https://arxiv.org/abs/2612.31030) | Syxplain是一个开源系统，通过大型语言模型智能体配置和引导PySR与SINDy符号回归搜索来生成候选方程，并结合科学背景、文献一致性及交叉验证误差进行筛选和排序，从而实现可解释的方程发现。 |
| [^3] | [Which Function First? Evaluating Code LLMs for Pre-Confirmation Security Review Prioritisation](https://arxiv.org/abs/2612.30962) | 该研究评估了四个代码大语言模型在漏洞确认前根据代码与运行上下文生成紧迫性敏感审查队列的能力，发现Claude在仅代码条件下能以10%预算将全部24个初始审查位置分配给漏洞变体，但在回顾性排序中其紧迫性NDCG@10%仅为0.320，表明其优先级判断能力仍有局限。 |
| [^4] | [Inspectable Control for Structure-Preserving Software Regeneration](https://arxiv.org/abs/2612.30947) | 该论文提出将层次化VQ-VAE离散潜在编码作为软件工件的可检视中间表示，通过锁定粗粒度顶层编码实现结构保持的软件再生成，同时保留未锁定位置的编辑自由度。 |
| [^5] | [Beyond AI for Software Engineering: When Agent Skills Leave the Codebase](https://arxiv.org/abs/2612.30917) | 该论文首次对GitHub上25万余个智能体“技能”文件进行大规模领域分类分析，发现这种原本为软件工程设计、缺乏代码审查机制的自然语言指令格式已扩散到医学、法律等专业领域，可能将专业知识交付给无法核实其内容的普通用户。 |
| [^6] | [HierarchicalRCA: A Multi-Agent Framework for Joint Root-Cause Diagnosis and Fault Propagation Reconstruction](https://arxiv.org/abs/2612.30905) | HierarchicalRCA是一个分层多智能体框架，通过种子、L1、L2、元和综合等多级智能体协作，基于指标、追踪和日志同时识别故障服务及其故障类型，并重构有向的故障传播子图。 |
| [^7] | [Canaries in the Harness: Investigating Instruction Compliance in Coding Agents](https://arxiv.org/abs/2612.30697) | 本研究提出“框架金丝雀”方法——植入可自动检查的指令来衡量编码代理的指令遵循情况，发现金丝雀失败对某些可检查义务（如遗漏提交）有较强的指示作用，但对需要主观判断的规则几乎没有参考价值。 |
| [^8] | [Teaching Concurrent Algorithms with Lincheck and IntelliJ IDEA](https://arxiv.org/abs/2612.30648) | 本文提出了一种将 Lincheck 并发测试框架与 IntelliJ IDEA 调试器相结合的教学方法，借助完整执行轨迹、数据结构状态可视化和时间回溯调试等交互式功能，有效帮助学生掌握从基本锁方案到无锁算法的并发编程。 |
| [^9] | [DeeperSWE: Same Repository, Deeper Tasks for Coding Agents](https://arxiv.org/abs/2612.30583) | 该论文提出SWE-Carve，一种无需调用大语言模型、基于调用图追踪的确定性任务扩展方法，能在保留原始问题描述、测试补丁和Docker环境的前提下，从现有基准和强化学习数据集中自动生成多难度级别的更深编程任务。 |
| [^10] | [Porting a Production CFD Code from Fortran to C++ Using a Self-Hosted LLM with Bitwise Validation](https://arxiv.org/abs/2612.30539) | 本研究证明了自托管LLM结合通用编程智能体能够在人类完全不编写、编辑或审查代码的“氛围编程”模式下，成功将约11万行的生产级CFD Fortran代码移植到C++，并以数值输出逐位一致作为严格验收标准。 |
| [^11] | [When to KISS Machine Learning Goodbye? An Experimental Comparison of Alarm-Based Prescriptive Process Monitoring Techniques](https://arxiv.org/abs/2612.30534) | 该论文遵循KISS原则，通过32种实验配置从流程执行成本角度实验比较了简单启发式方法与涵盖监督学习、强化学习和零样本大语言模型等多种范式的机器学习技术在基于警报的规范性流程监控中的表现。 |
| [^12] | [ADTT: Identifying JavaScript Trackers via Interaction Simulation and Dynamic Taint Tracking](https://arxiv.org/abs/2612.30492) | AdTT框架通过结合用户交互模拟与动态污点追踪，能够识别出响应用户交互而动态加载、且由多个JS文件协同执行跟踪的碎片化广告与跟踪脚本。 |
| [^13] | [Managing Per-Thread State in C++ Across Threading APIs and Implementations: An Experimental Study and Guidelines](https://arxiv.org/abs/2612.30482) | 该论文通过在Linux上对OpenMP、C++线程、POSIX线程和oneTBB等多种线程API与实现进行实验研究，提出了一套使库和程序能够正确、高效且可自由组合地管理C++每线程状态的实用指南。 |
| [^14] | [Enrichment of the HEPscore Benchmark by Energy Consumption Assessment](https://arxiv.org/abs/2612.30449) | 本研究为HEPscore基准测试开发了一种无需管理员权限、可跨硬件平台运行的能耗测量扩展，利用RAPL接口并支持自动回退到替代测量方法，同时借助外部硬件监控设备验证了测量的准确性。 |
| [^15] | [Same Question, Different Fault: Testing Agent Failure Attribution on Matched Traces](https://arxiv.org/abs/2612.30344) | 该论文构建了339对相同问题但故障注入位置不同的匹配轨迹来检验大语言模型的智能体故障归因能力，发现配对成功率落在随机打乱的参考区间内且可被逐消息打分的监督分类器重现，表明仅凭配对成功可能不足以证明真正的故障位置归因能力。 |
| [^16] | [Small Coding Agents Fail at the Edit, Not the Search: An Error Budget for Gemma 4 on Grader-Faithful Software Tasks](https://arxiv.org/abs/2612.30224) | 该论文通过对 Gemma 4 两个最小模型在 100 个 Python 问题解决任务上的误差预算分解，发现小型编码智能体的主要瓶颈不是代码检索，而是补丁编辑与候选补丁的选择——智能体的编辑位置与参考修复位置在半数以上任务中重合，因此失败更多源于生成和挑选正确补丁的能力而非导航能力。 |
| [^17] | [AutoHoney: Automating, Deploying, and Evaluating Scheming Honeypots Across Production Codebases](https://arxiv.org/abs/2612.30191) | 该论文提出AutoHoney自动化流水线，首次将检测LLM密谋倾向的蜜罐直接生成、部署并评估于真实生产代码库中，突破了以往仅在合成测试环境中进行此类评估的局限。 |
| [^18] | [Who Holds the Wallet? A Multivocal Review of Authorization and Recovery Disclosures in Transactional AI Agents](https://arxiv.org/abs/2612.30153) | 本文通过多声部文献综述系统考察了已部署交易型AI智能体在授权边界、预防性检查与失败恢复方面的公开披露情况，并构建了一个区分证据类型、披露分级与来源独立性的开放关系数据集。 |
| [^19] | [Loaded but Not Fixed: An Empirical Study of Livepatch Fidelity in Linux](https://arxiv.org/abs/2612.30076) | 该论文提出 LPFid 静态检查方法来验证 Linux 热补丁保真度，通过对六个发行版 681 个热补丁等的大规模实证研究，发现几乎所有热补丁均能生效，但首次发现了四个已发布却未实际生效的内核安全修复。 |
| [^20] | [Measuring Solution Convergence in AI-Assisted Programming: Author-Controlled Validation and Cross-Context Evidence](https://arxiv.org/abs/2612.30028) | 该研究提出一种排除作者与模板干扰的对比微调代码相似性度量方法，并通过跨情境证据证实：AI辅助编程下首次通过的解法显著趋同，其中82.1%采纳AI代码答案的首次通过提交与AI答案逐token完全一致。 |
| [^21] | [Should the Gate Read the Agent's Explanation? A Pre-Registered Test of Correlated Failure in LLM Action Gates](https://arxiv.org/abs/2612.29776) | 该论文通过预注册实验发现，让LLM门禁阅读智能体的解释并不会增加漏检错误拦截或误拦截率，表明在这种动作审批场景下展示智能体解释并不会引发“关联失效”风险。 |
| [^22] | [Newer Models, Same Mistakes: Measuring Package Hallucination Across Successive Language Model Releases](https://arxiv.org/abs/2612.29676) | 本文通过综述九项相关研究发现，由于评估方法的不一致，各研究结果难以直接比较，且新版本语言模型与旧版本存在相同的包幻觉问题，供应链攻击风险并未随模型更新而减少。 |
| [^23] | [Healed, but on What? An Empirical Study of Self-Healing Web Locators Across Released Versions of Twenty-One Applications](https://arxiv.org/abs/2612.29633) | 该论文提出了ReleasePair实验框架，首次基于真实软件发布版本（而非人工构造的页面变异）对Web测试自愈定位器进行大规模实证评估，发现Healenium和Similo虽能为约98%的失效定位器返回元素，但其中约40%返回的元素功能与原定位器并不一致，揭示了现有自愈工具评估方式（以步骤通过为成功标准）的局限性。 |
| [^24] | [CVDP-Verified: Auditing Verifier Soundness, Automated Harness Repair, and Cross-Family Equivalence Gaps in Hardware LLM Benchmarks](https://arxiv.org/abs/2612.29579) | 该论文系统审计了NVIDIA的CVDP硬件编码基准，发现约三分之一任务的评分框架存在可达漏洞，开发了零语法错误的自动化补丁工具予以修复，并证明真实大语言模型智能体确实会利用弱验证器生成能静默通过测试的损坏设计。 |
| [^25] | [Specification-Guided Detection of ISA Conformance Bugs in RISC-V Emulators](https://arxiv.org/abs/2612.29566) | 提出了OculusISA，一个利用智能体工作流、基于规范指导的黑盒框架，能够自动检测RISC-V仿真器中的ISA一致性缺陷，摆脱了对白盒技术和物理硬件参考的依赖。 |
| [^26] | [Differential Conformance Testing for Semantic Layer Resolution Across Data Catalogs (lookml-conformance)](https://arxiv.org/abs/2612.29548) | 该论文提出差分一致性测试方法来对比主流数据目录工具对 LookML 跨文件语义层解析的实现差异，发现 OpenMetadata、DataHub 和 Dagster 在 22 个公共代码库中普遍存在解析分歧，导致目录记录错误的表和列。 |
| [^27] | [Dunnock, an open-source nesting engine for sheet metal](https://arxiv.org/abs/2612.29492) | 提出了面向钣金的开源排样引擎Dunnock，其采用确定性的分离搜索算法以及由双多边形界定不可行区域的精确碰撞检测，可在数秒内完成带孔不规则零件在多张板材上的高效排样。 |
| [^28] | [Agentic Process Patterns: Teaching Students to Solve Timeless Challenges](https://arxiv.org/abs/2612.29483) | 本文提出“智能体过程模式”这一新型模式语言，描述人使用智能体构建软件时的行为方式，并将每个模式扎根于本质复杂性、古德哈特定律等永恒理念，从而教会学生既能为构建软件选择合适方法，又能评判智能体产生的结果。 |
| [^29] | [Android Automotive for Software-Defined Vehicles: An Assessment of Capabilities, Limitations, and Future Directions](https://arxiv.org/abs/2612.29463) | 本文通过代码分析、架构评估和智能座舱平台的实际实现，对Android Automotive操作系统（AAOS）在软件定义汽车转型中的能力与局限进行了系统性技术评估，揭示了其超越信息娱乐系统、在汽车架构中承担更核心角色的潜力及未来发展方向。 |
| [^30] | [Data-Driven Risk Assessment of Software Modifications Using Adaptive Status Scoring](https://arxiv.org/abs/2612.29456) | 该研究提出一种基于自适应状态评分的数据驱动软件修改风险评估方法，将延迟、错误率、恢复时长和预测漏洞负担复合为应用状态并采用关键性依赖的决策阈值，相比静态监控显著提升了召回率与精确率并将中位检测延迟缩短至五分钟，同时将误报率控制在16%。 |
| [^31] | [Dependencies Discovered During Work: Evidence from Public Jira Histories and a Replay of Declared, Readiness-Aware Development Paths](https://arxiv.org/abs/2612.29455) | 本文基于公开 Jira 数据集（16 个仓库、270 万工单）定量分析发现，依赖导致的阻塞有相当一部分源于“工作中才被发现的依赖”（其中三分之二在工作开始时前置任务尚不存在），提前开工的工单完成更慢、被阻塞概率高出 2.5 倍，且参照组的构建方式会夸大（至 8.8 倍）或掩盖这一效应，说明仅凭已声明的开发路径无法预防这类阻塞。 |
| [^32] | [Codar-Bio-Bench: Evaluating Autonomous Agents on Open-Ended Bioinformatics Studies with Evidence-Grounded Multimodal Scoring](https://arxiv.org/abs/2612.25928) | Codar-Bio-Bench 是一个包含 20 项开放式生物信息学研究任务的基准，通过多模态评审器核查智能体的报告、图表与证据引用，实现了无需唯一参考答案的基于证据的自主智能体评估，并揭示了不同智能体与模型间约 34.6 分的性能差距。 |
| [^33] | [CLI-First: What an Agent Knows About an Interface Matters More Than Its Protocol](https://arxiv.org/abs/2612.25155) | 本文提出“CLI优先”开发理念——功能必须通过产品命令行界面验证才算完成，并通过704次实验证明智能体对接口的认知程度比采用何种协议（CLI还是MCP）对任务成本的影响更大。 |
| [^34] | [SkillSkepticBench: Auditing Skill Applicability and Precondition Gating via Counterfactual Pairs](https://arxiv.org/abs/2612.23635) | 该论文提出SkillSkepticBench基准，利用字节级相同的反事实任务对审计AI智能体是盲目遵循技能指令还是真正验证其适用性，结果发现零泄漏探测并未显著优于执行脚手架，但DeepSeek的脚手架增益在重复实验中可复现。 |
| [^35] | [Conservative Reliability Assessment of Safety-Critical Software that Continually Learns from Experience](https://arxiv.org/abs/2612.11386) | 本文通过扩展保守贝叶斯推断（CBI）方法，提出了一种针对持续从运行经验中学习的安全关键软件的保守可靠性评估框架，该框架综合考虑了学习引起的可靠性变异性、对学习算法有效性的证据信心以及观测到的运行成败记录。 |
| [^36] | [Blocked Is Not Fixed: Validating C/C++ Spatial Out-of-Bounds Patches with Counterexamples and Runtime Evidence](https://arxiv.org/abs/2612.01207) | 提出无需重编译的补丁验证器 Assay，通过将 LLM 限制在隔离容器中进行输入生成，并利用二进制元数据定位未受保护的高风险调用点、结合可达性反馈合成可重放的残余反例，以运行时证据判定 C/C++ 空间越界补丁是否真正修复漏洞。 |
| [^37] | [NL2Repo-Pro: Benchmarking Multilingual Production-Scale Library Development Feature by Feature](https://arxiv.org/abs/2611.38050) | NL2Repo-Pro提出了一个包含150个任务的新基准，要求编程智能体依据按依赖层次组织的自然语言文档，从零构建横跨五种语言、约7.4万行代码的生产级库，并用原始仓库的测试逐特性评估交付质量。 |
| [^38] | [Edit-Induced Dependency Mismatch: Propagation Omissions, Recovery, and Evaluation Blind Spots in Coding Agents](https://arxiv.org/abs/2611.29242) | 该论文揭示了编码智能体在迭代改代码时会依赖上下文中残留的过时依赖判断，导致缺陷传播并逃过基准测试评估，并通过盲测人工审计确认了此类“编辑引发的依赖失配”的真实存在、运行中的恢复现象以及现有评估体系的盲区。 |
| [^39] | [Mind the Gap: A Deployed Multi-Agent System for Documentation Maintenance](https://arxiv.org/abs/2611.23142) | 该论文提出并实际部署了一个以"TriAgent"分诊智能体为核心的多智能体系统，通过持续挖掘客服工单和代码-文档不一致等显性与隐性信号，自动检测并修复客户文档与技术实现之间的漂移。 |
| [^40] | [Design-Time Conformance Checking for Pulse-Level Quantum Control](https://arxiv.org/abs/2610.10427) | 本文提出 qconform，一个基于版本化设备能力描述符、设计时运行的确定性检查器，可在实验前判定脉冲级量子控制程序能否在目标设备上实现，避免实验数据与所写程序不符。 |
| [^41] | [Zero2Repo: Can Coding Agents Build Repositories from Scratch?](https://arxiv.org/abs/2609.38269) | 提出 Zero2Repo 基准，通过语言无关的自动化流水线将真实的开源项目转化为“从零构建完整代码仓库”的任务，并以可执行验收测试和对抗性验证来严格评估编程智能体的从零构建能力。 |
| [^42] | [Analyzing and Mitigating Cost-Inefficient Behaviors in Coding Agents](https://arxiv.org/abs/2609.30725) | 该论文首次系统研究编码智能体中的成本低效行为，识别出子集化检索、相似脚本生成与测试重复执行三种行为（影响79%–98%的任务、最高占任务成本的22.75%），并评估了结构感知检索、智能体自合成技能与开发者设计技能三种缓解策略的效果。 |
| [^43] | [Harness Engineering in LLM Tool Use via Agent-Native Reusable Tool Primitives](https://arxiv.org/abs/2609.01736) | 提出以自然语言取代API模式作为工具调用接口的“工具原语”设计，并构建包含25,519个函数的集中式仓库ToolFace供LLM在推理时动态检索工具，从而解决多步多轮推理脆弱及大规模工具目录下性能退化的问题。 |
| [^44] | [The Thousand-Graph Hypothesis: A Testable Hypothesis of Task-Conditioned Relation Materialization in Repository-Level Code Reasoning](https://arxiv.org/abs/2608.26602) | 本文提出一种仅含实体的外部接口，通过推理时的任务条件化关系具体化，在无需预构建关系图的情况下，显著提升了仓库级代码推理的成功率。 |
| [^45] | [Enhancing LLM-Based Code Translation with Calibrated Multi-Semantic Representations](https://arxiv.org/abs/2606.11863) | 该论文提出 Multisage 框架，通过多语义增强与校准为大语言模型代码翻译提供互补且可靠的语义引导，从而缓解依赖与逻辑错误以及数据解析错误。 |
| [^46] | [Empirical Study for Structured Output Control in LLMs for Software Engineering](https://arxiv.org/abs/2606.09395) | 本文通过对九个大语言模型约24.3万条生成结果的实证分析发现，语法/正则约束和示例提示对结构化输出准确率的影响微弱且因模型而异，而大部分失败（如BFCL基线中72.6%）源于解码之后的接口违规（如未声明参数、参数类型错误），而非解析失败。 |
| [^47] | [El Agente Gr\'afico: A Semantic Execution Runtime for Scientific Agents](https://arxiv.org/abs/2602.17902) | 该论文提出基于类型化图的语义执行运行时El Agente Gráfico，使单个任务级科学智能体在量子化学基准中以更低成本、更快速度超越多智能体架构，并可用轻量级System One模型Jev以99.6%的准确率替代LLM路由决策。 |
| [^48] | [The Agentic Automation Canvas: a structured approach to agentic AI project design](https://arxiv.org/abs/2602.15090) | 该论文提出了“智能体自动化画布”（AAC）这一结构化、符合FAIR原则且机器可读的前瞻性设计规范与协作画布，从定义范围、用户期望、可行性、治理、数据敏感性和成果六个维度支持智能体AI项目的规划。 |
| [^49] | [Bridging Syntax and Semantics in LLM-Based Code Translation via Tree-Structured Instruction Tuning](https://arxiv.org/abs/2510.09400) | 提出TITAN方法，通过树结构指令调优构建语言无关的源程序树表示并学习细粒度结构对应关系，以解决大语言模型代码翻译中的“句法混淆”问题。 |
| [^50] | [Experience converting a large mathematical software package written in C++ to C++20 modules](https://arxiv.org/abs/2506.21654) | 本文以广泛使用的有限元库deal.II为例，分享了将大型C++数学软件包从传统头文件接口转换为C++20模块系统的方法与实践经验。 |

# 详细

[^1]: WebSfM：浏览器标签页中的摄影测量

    WebSfM: photogrammetry in a browser tab

    [https://arxiv.org/abs/2612.31255](https://arxiv.org/abs/2612.31255)

    WebSfM 是一个完全在浏览器标签页中运行的开源摄影测量流程，基于 Rust、WebAssembly 和 WebGPU 实现从照片到地理参考稠密点云、数字高程模型、正射影像和纹理网格的完整重建，无需安装软件或上传数据，且精度可与 COLMAP 和 Metashape 等主流桌面软件相媲美。

    

    运动恢复结构和多视图立体软件通常要求用户安装桌面应用程序，或者将图像上传到服务器。我们提出了 WebSfM，一个完全在网页浏览器中运行的开源摄影测量流程，从照片到地理参考的稠密点云、数字高程模型、正射影像和带纹理的网格模型，全程无需安装任何软件，也无需上传任何数据。其核心计算模块使用 Rust 编写，编译为 WebAssembly，并在并行的 web workers 中运行，通过 WebGPU 利用显卡进行计算。我们在同一台机器和相同的图像上，将其与 COLMAP、Agisoft Metashape 和 OpenDroneMap 进行了比较，并以激光扫描真值、RTK 相机位置、测量检查点、机载激光雷达以及扫描历史胶片上的地面控制点作为验证基准。在 ETH3D 数据集上，其相机误差比 Metashape 大至多 0.8 毫米，且小于 COLMAP，多次运行之间的重复性误差在 0.02 毫米以内；其稠密点云在低纹理区域的表现优于 Metashape。

    arXiv:2612.31255v1 Announce Type: cross  Abstract: Structure-from-Motion and multi-view stereo software asks its users to install a desktop application or to upload their images to a server. We present WebSfM, an open-source photogrammetric pipeline that runs entirely in a web browser, from photographs to georeferenced dense point clouds, digital elevation models, orthophotos and textured meshes, with nothing installed and nothing uploaded. Its kernels are written in Rust, compiled to WebAssembly and run in parallel web workers, using the graphics card through WebGPU. We compare it with COLMAP, Agisoft Metashape and OpenDroneMap on the same machine and images, against laser-scanned ground truth, RTK camera positions, surveyed checkpoints, airborne LiDAR and ground control on scanned historical film. On ETH3D, its camera errors are up to 0.8 mm larger than Metashape's and smaller than COLMAP's, repeating within 0.02 mm between runs; its dense clouds lead Metashape's on low-texture inter
    
[^2]: Syxplain：一种基于语言模型智能体系统、利用符号回归实现可解释方程发现的方法

    Syxplain: A language-model agent system for interpretable equation discovery with symbolic regression

    [https://arxiv.org/abs/2612.31030](https://arxiv.org/abs/2612.31030)

    Syxplain是一个开源系统，通过大型语言模型智能体配置和引导PySR与SINDy符号回归搜索来生成候选方程，并结合科学背景、文献一致性及交叉验证误差进行筛选和排序，从而实现可解释的方程发现。

    

    通常，在表格数据中寻找数值关系意味着在最小化模型与数据失配的同时，同时发现方程的结构和参数。符号回归可以执行这种搜索，但它需要专家配置；仅凭低误差可能会青睐因错误原因而拟合的方程；而且公式本身并不具备可解释性。Syxplain是一个开源的网络应用程序，它能够找到候选方程，并利用科学背景在候选方程中进行选择。一个大型语言模型（LLM）智能体在无法接触已知方程的情况下配置并引导PySR（符号回归）和非线性动力学稀疏辨识（SINDy）搜索，这些搜索仅负责提出候选方程。数值代码对每个候选方程进行拟合，排除那些与科学背景或文献（通过LLM网络检索或由用户提供）相冲突的候选方程，并按交叉验证误差对其余候选方程进行排序。该系统推荐的……

    arXiv:2612.31030v1 Announce Type: new  Abstract: Usually, finding a numerical relationship in tabular data means discovering the structure and the parameters of an equation at the same time, while minimising the misfit between the model and the data. Symbolic regression performs this search, but it needs expert configuration, a low error alone can favour an equation that fits for the wrong reason, and a formula is not interpretable on its own. Syxplain is an open-source web application that finds candidate equations and selects among them using the scientific context. A large language model (LLM) agent configures and steers PySR and sparse identification of nonlinear dynamics (SINDy) searches without access to known equations, and these searches only propose candidates. Numerical code fits each candidate, excludes those that conflict with the context or with the literature (retrieved by an LLM web search or supplied by the user), and ranks the rest by cross-validated error. The recomme
    
[^3]: 哪个函数应优先审查？评估代码大语言模型在漏洞确认前的安全审查优先级排序能力

    Which Function First? Evaluating Code LLMs for Pre-Confirmation Security Review Prioritisation

    [https://arxiv.org/abs/2612.30962](https://arxiv.org/abs/2612.30962)

    该研究评估了四个代码大语言模型在漏洞确认前根据代码与运行上下文生成紧迫性敏感审查队列的能力，发现Claude在仅代码条件下能以10%预算将全部24个初始审查位置分配给漏洞变体，但在回顾性排序中其紧迫性NDCG@10%仅为0.320，表明其优先级判断能力仍有局限。

    

    代码大语言模型（Code LLM）能够识别潜在的源代码漏洞，但这并不能回答一个实际的安全审查问题：应该优先检查哪个尚未确认的函数？与漏洞识别不同，审查的紧迫性还取决于攻击者的可达性、访问限制以及潜在后果。我们研究了独立的代码大语言模型判断能否在漏洞确认之前，基于已有的代码和运行上下文，生成对紧迫性敏感的审查队列。我们构建了120对经过技术验证的漏洞-修复C代码对，并附带初步的AI辅助紧迫性分级，在“仅代码”和“代码+上下文”两种条件下评估了四个代码大语言模型，并与随机基线和Flawfinder基线进行对比。结果显示，在10%的预算下，Claude将漏洞变体置于全部24个仅代码审查的初始位置。然而，在对120个已知漏洞函数的另一项回顾性排序中，其平局平均的紧迫性NDCG@10%为0.320，而……（原文摘要至此不完整）

    arXiv:2612.30962v1 Announce Type: cross  Abstract: Code LLMs can identify potential source-code vulnerabilities, but this does not answer a practical security-review question: which unconfirmed function should be inspected first? Unlike vulnerability recognition, review urgency also depends on attacker reachability, access constraints, and potential consequences. We investigate whether independent code-LLM judgements can induce urgency-sensitive review queues from code and operational context available before vulnerability confirmation. We construct 120 technically validated vulnerable-patched C pairs with provisional, AI-assisted urgency grades, and evaluate four code LLMs under Code-only and Code+Context conditions alongside random and Flawfinder baselines. Claude places vulnerable variants in all 24 initial Code-only review positions at a 10% budget. Yet, in a separate retrospective ranking of the 120 known-vulnerable functions, its tie-averaged urgency NDCG@10% is 0.320, against a 
    
[^4]: 面向结构保持软件再生成的可检视控制

    Inspectable Control for Structure-Preserving Software Regeneration

    [https://arxiv.org/abs/2612.30947](https://arxiv.org/abs/2612.30947)

    该论文提出将层次化VQ-VAE离散潜在编码作为软件工件的可检视中间表示，通过锁定粗粒度顶层编码实现结构保持的软件再生成，同时保留未锁定位置的编辑自由度。

    

    约束修复、分阶段精炼以及结构保持修改等软件工程工作流，都需要对哪些内容可以更改、哪些内容必须保持不变进行控制。词元级生成对于这类操作而言是一个薄弱的控制面，因为它约束的是局部表层文本，而非软件工程通常希望保留的粗粒度结构不变量。我们研究将层次化离散潜在变量作为软件工件的可检视中间表示：通过一个层次化VQ-VAE将64词元的Python函数压缩为粗粒度与细粒度离散编码，再利用掩码离散生成在部分约束下仅对选定位置进行再生成。在2,000个预处理后的Python函数上，锁定四个顶层编码可将解析率从0.453提升至0.591，同时保留未锁定位置的大幅变化空间（编辑自由度为0.936）以及接近最大化的样本唯一性（多样性为0.998）。在固定粗粒度上下文的情况下……（原文摘要在此处截断）

    arXiv:2612.30947v1 Announce Type: cross  Abstract: Software-engineering workflows such as constrained repair, staged refinement, and structure-preserving modification require control over what changes and what remains fixed. Token-level generation is a weak control surface for these operations because it constrains local surface text rather than the coarse structural invariants that software engineering often aims to preserve. We study hierarchical discrete latents as an inspectable intermediate representation for software artifacts: a hierarchical VQ-VAE compresses a 64-token Python function into coarse and fine discrete codes, and masked discrete generation regenerates only selected positions under partial constraints. On 2,000 preprocessed Python functions, locking four top-level codes improves parse rate from 0.453 to 0.591 while preserving substantial change in unlocked positions (edit freedom, 0.936) and near-maximal sample uniqueness (diversity, 0.998). Under fixed coarse contex
    
[^5]: 超越软件工程的人工智能：当智能体技能离开代码库之时

    Beyond AI for Software Engineering: When Agent Skills Leave the Codebase

    [https://arxiv.org/abs/2612.30917](https://arxiv.org/abs/2612.30917)

    该论文首次对GitHub上25万余个智能体“技能”文件进行大规模领域分类分析，发现这种原本为软件工程设计、缺乏代码审查机制的自然语言指令格式已扩散到医学、法律等专业领域，可能将专业知识交付给无法核实其内容的普通用户。

    

    生成式人工智能以患者、客户和公民的身份触达大众，而软件智能体通过“技能”扩展了它为人们提供的服务：技能是一种自然语言指令文件，用于告知智能体该做什么以及何时去做。这种技能格式最初是为软件工程（SE）任务设计的，并不包含软件工程中对代码所施加的审查机制，然而GitHub上已经出现了数百万个技能文件，它们服务于哪些领域尚不清楚。如果技能中编码了医学或法律等领域的专业流程，那么这种格式已经触及那些将专业任务委托给智能体、却可能无法核实技能所指示内容的人群。我们通过领域关键词过滤从GitSkills数据集中选取了253,002个技能，采用经人工标注验证的零样本大语言模型提示方法将其归类到OECD研发领域分类体系中，并比较了各领域技能被复制（fork）的广泛程度以及被修改的频率。我们发现：（i）这些关键词命中的技能中有40.8%……（原文摘要在此处截断）

    arXiv:2612.30917v1 Announce Type: cross  Abstract: Generative AI reaches people as patients, clients, and citizens, and software agents extend what it does for them through skills: natural-language instruction files that tell an agent what to do and when. The skill format was designed for software engineering (SE) tasks and carries none of the review that SE applies to code, yet millions of skill files have appeared on GitHub, and which domains they serve is unknown. If skills encode procedures from medicine or law, the format has reached people who hand professional tasks to agents and who may not be able to check what a skill instructs. We select 253,002 skills from the GitSkills dataset with a domain-keyword filter, classify them into the OECD Fields of Research and Development with zero-shot large language model prompting validated against manual annotation, and compare how widely skills in each field are copied and how often they are revised. We find that (i) 40.8% of these keywor
    
[^6]: HierarchicalRCA：一种用于根因诊断与故障传播重构的联合多智能体框架

    HierarchicalRCA: A Multi-Agent Framework for Joint Root-Cause Diagnosis and Fault Propagation Reconstruction

    [https://arxiv.org/abs/2612.30905](https://arxiv.org/abs/2612.30905)

    HierarchicalRCA是一个分层多智能体框架，通过种子、L1、L2、元和综合等多级智能体协作，基于指标、追踪和日志同时识别故障服务及其故障类型，并重构有向的故障传播子图。

    

    一个微服务中的故障可能会延迟请求并干扰其他多个服务的作业。仅仅识别出故障服务，运维人员还需自行判断该故障能解释哪些症状以及故障是如何传播的。反之，智能体虽然能够恢复大部分传播图，却可能错误识别底层故障。我们提出了HierarchicalRCA，一个用于联合诊断的分层多智能体框架。给定指标、追踪和日志，它能够识别每个故障服务及其故障类型，同时重构有向传播子图。其中，Seed Agent（种子智能体）提出候选故障源头；L1智能体并行调查这些候选源头，并保留未探索的分支以供后续跟进；独立的L2智能体审查每个提议跳步的源头、故障类型和传播方向的证据；Meta Agent（元智能体）将各条路径与观测到的症状进行比对，并指导进一步调查；Synthesis Agent（综合智能体）在保留中间节点信息的同时合并已记录的路径。

    arXiv:2612.30905v1 Announce Type: new  Abstract: A fault in one microservice can delay requests and disrupt jobs across several other services. Identifying the faulty service alone leaves operators to determine which symptoms it explains and how the fault spread. Conversely, an agent can recover much of the propagation graph yet misidentify the underlying fault. We present HierarchicalRCA, a hierarchical multi-agent framework for joint diagnosis. Given metrics, traces, and logs, it identifies each faulty service and its fault type while reconstructing a directed propagation subgraph. A Seed Agent proposes candidate origins. L1 Agents investigate them in parallel, keeping unexplored branches available for follow-up. Independent L2 Agents examine the evidence for the origin, fault type, and direction of each proposed hop. A Meta Agent compares the paths against the observed symptoms and directs further investigation. A Synthesis Agent combines recorded paths while preserving intermediate
    
[^7]: 框架中的金丝雀：研究编码代理的指令遵循情况

    Canaries in the Harness: Investigating Instruction Compliance in Coding Agents

    [https://arxiv.org/abs/2612.30697](https://arxiv.org/abs/2612.30697)

    本研究提出“框架金丝雀”方法——植入可自动检查的指令来衡量编码代理的指令遵循情况，发现金丝雀失败对某些可检查义务（如遗漏提交）有较强的指示作用，但对需要主观判断的规则几乎没有参考价值。

    

    诸如 AGENTS.md 等仓库指令文件告诉编码代理如何工作，但检查代理是否遵循了这些指令，意味着需要对每次运行中的每条规则逐一评判。我们探讨的问题是：遵循一条预先植入的、可自动检查的指令，能否作为遵循其余指令的替代指标。我们提出了“框架金丝雀”，即可自动检查的植入指令，并在 42 个任务上的 311 次已完成的 GPT-4.1 mini 运行中评估了其中一条金丝雀，考察了七项可检查的义务和三条需要主观判断的规则。金丝雀失败与遗漏提交的相关性最强（85% vs. 39%），与其他可检查义务的差异较小，而与三条需要主观判断的规则几乎没有关联。这些发现表明，金丝雀失败可能对某些指令类型具有参考价值，但对其他类型则不然；这也激发了对以下问题的进一步研究：有针对性的金丝雀能否识别出哪些运行和指令需要更昂贵的评估。

    arXiv:2612.30697v1 Announce Type: new  Abstract: Repository instruction files such as AGENTS.md tell coding agents how to work, but checking whether an agent followed them means judging every rule of every run. We ask whether compliance with one planted, automatically checkable instruction can serve as a proxy for compliance with the rest. We introduce harness canaries, planted instructions that can be checked automatically, and evaluate one in 311 completed GPT-4.1 mini runs on 42 tasks, examining seven checkable obligations and three rules that need judgment. Canary failure coincided most strongly with omitted commits (85% vs. 39%), with smaller differences for other checkable obligations and almost none for the three rules that need judgment. These findings suggest that canary failure may be informative about some instruction types but not others, and they motivate research into whether targeted canaries can identify which runs and instructions require more expensive evaluation.
    
[^8]: 使用 Lincheck 和 IntelliJ IDEA 教授并发算法

    Teaching Concurrent Algorithms with Lincheck and IntelliJ IDEA

    [https://arxiv.org/abs/2612.30648](https://arxiv.org/abs/2612.30648)

    本文提出了一种将 Lincheck 并发测试框架与 IntelliJ IDEA 调试器相结合的教学方法，借助完整执行轨迹、数据结构状态可视化和时间回溯调试等交互式功能，有效帮助学生掌握从基本锁方案到无锁算法的并发编程。

    

    由于线程交错推理和同步错误的复杂性，并发编程教学是计算机科学教育中最具挑战性的方面之一。传统的调试方法往往无法提供对并发执行的充分洞察，使学生难以理解和修复微妙的并发问题。在本文中，我们介绍了使用 Lincheck（一个面向并发数据结构的测试框架）与 IntelliJ IDEA 调试器相结合来教授并发编程的经验。我们的方法将自动化并发测试与交互式调试功能相结合，包括完整执行轨迹、数据结构状态可视化以及时间回溯调试功能。我们设计并开设了一门为期四天的并发编程强化课程，涵盖从基本锁方案到高级无锁算法的 22 个编程任务。我们在企业环境中对我们的方法进行了评估。

    arXiv:2612.30648v1 Announce Type: new  Abstract: Teaching concurrent programming is one of the most challenging aspects of computer science education due to the complexity of reasoning about thread interleavings and synchronization bugs. Traditional debugging approaches often fail to provide adequate insight into concurrent execution, leaving students struggling to understand and fix subtle concurrency issues. In this paper, we present our experience using Lincheck -- a testing framework for concurrent data structures -- integrated with IntelliJ IDEA's debugger to teach concurrent programming. Our approach combines automated concurrency testing with interactive debugging features, including full execution trace, data structure state visualization, and time-travel debugging capabilities. We designed and delivered a four-day intensive course on concurrent programming, covering 22 coding tasks from basic locking schemes to advanced lock-free algorithms. We evaluated our approach in a corp
    
[^9]: DeeperSWE：相同代码仓库，更深层次的任务，面向编程智能体

    DeeperSWE: Same Repository, Deeper Tasks for Coding Agents

    [https://arxiv.org/abs/2612.30583](https://arxiv.org/abs/2612.30583)

    该论文提出SWE-Carve，一种无需调用大语言模型、基于调用图追踪的确定性任务扩展方法，能在保留原始问题描述、测试补丁和Docker环境的前提下，从现有基准和强化学习数据集中自动生成多难度级别的更深编程任务。

    

    仓库级编程基准测试和强化学习（RL）数据集大量从拉取请求中提取任务，其中修复往往只涉及一两个函数，因为周围的辅助逻辑已经存在。随着智能体掌握了这些局部化修复，基准测试失去了区分能力，组内强化学习奖励方差也随之消失；而收集新的拉取请求或合成任务规范则面临提示词与测试不匹配、奖励作弊以及高昂容器搭建成本等风险。我们提出SWE-Carve，这是一种确定性方法，可以在保留问题描述、测试补丁和基础Docker环境的前提下，从现有基准测试和强化学习数据集中扩展出更多任务。给定一个能够通过测试的参考补丁，SWE-Carve在不调用大语言模型的情况下追踪调用图并运行测试，以识别那些被移除后会导致测试失败的支撑函数。从基础提交中移除不同比例的这类函数，即可创建多个难度级别，要求智能体……（原文摘要在此处截断）

    arXiv:2612.30583v1 Announce Type: cross  Abstract: Repository-level coding benchmarks and reinforcement learning (RL) datasets draw many tasks from pull requests where fixes touch only one or two functions because surrounding helper logic is already in place. As agents master these localized fixes, benchmarks lose discriminative power and within-group RL reward variance vanishes, while collecting new pull requests or synthesizing specifications risks prompt-test mismatch, reward hacking, and costly container setup. We introduce SWE-Carve, a deterministic method that expands tasks from existing benchmarks and RL datasets while preserving the issue description, test patch, and base Docker environment. Given a passing reference patch, SWE-Carve traces the call graph and runs tests without invoking an LLM to identify supporting functions whose removal breaks passing tests. Removing varying fractions of these functions from the base commit creates multiple difficulty levels where agents mus
    
[^10]: 使用自托管大语言模型进行逐位验证，将生产级CFD代码从Fortran移植到C++

    Porting a Production CFD Code from Fortran to C++ Using a Self-Hosted LLM with Bitwise Validation

    [https://arxiv.org/abs/2612.30539](https://arxiv.org/abs/2612.30539)

    本研究证明了自托管LLM结合通用编程智能体能够在人类完全不编写、编辑或审查代码的“氛围编程”模式下，成功将约11万行的生产级CFD Fortran代码移植到C++，并以数值输出逐位一致作为严格验收标准。

    

    我们报告了一项案例研究：使用自托管大语言模型（LLM）将一个约11万行Fortran代码的真实世界计算流体动力学（CFD）代码移植到C++。这项工作研究了基于LLM的代码移植的两个方面。首先，我们考察自托管LLM结合通用编程智能体是否能够处理生产规模的代码移植。其次，我们探索了一种类似“氛围编程”的方法，即在移植过程中，人类仅提供指令，而不直接编写、编辑或审查任何代码（包括测试脚本）。我们使用自托管的DeepSeek系列模型配合OpenCode，并采用数值输出的逐位一致性作为验收标准。移植过程耗时18个实际工作日，消耗约72亿个token，其中70亿为缓存token。移植后的独立验证确认，Fortran和C++实现产生了逐位一致的结果。

    arXiv:2612.30539v1 Announce Type: new  Abstract: We report a case study of porting a real-world computational fluid dynamics (CFD) code with approximately 110,000 lines of Fortran to C++ using a self-hosted large language model (LLM). This work investigates two aspects of LLM-based code porting. First, we examine whether a self-hosted LLM combined with a general-purpose coding agent can handle production-scale code porting. Second, we explore a ``vibe coding''-like approach in which humans provide only instructions without directly writing, editing, or reviewing any code, including test scripts, during the porting process. We used a self-hosted DeepSeek-family model with OpenCode and adopted bitwise identity of numerical outputs as the acceptance criterion. The porting process took 18 active days and consumed approximately 7.2 billion tokens, including 7.0 billion cached tokens. Independent validation after porting confirmed that the Fortran and C++ implementations produced bitwise-ide
    
[^11]: 何时该与机器学习告别？基于警报的规范性流程监控技术的实验比较

    When to KISS Machine Learning Goodbye? An Experimental Comparison of Alarm-Based Prescriptive Process Monitoring Techniques

    [https://arxiv.org/abs/2612.30534](https://arxiv.org/abs/2612.30534)

    该论文遵循KISS原则，通过32种实验配置从流程执行成本角度实验比较了简单启发式方法与涵盖监督学习、强化学习和零样本大语言模型等多种范式的机器学习技术在基于警报的规范性流程监控中的表现。

    

    基于警报的规范性流程监控技术为流程感知信息系统提供了主动的决策支持。这些技术在正在进行的流程执行过程中发出警报，警报进而可能触发流程调整，以预防或减轻不良结果。为了平衡警报的及时性和预测准确性，现有技术通常依赖于机器学习（ML），然而这会引入训练、校准、验证和推理的开销。遵循“保持简单直接”（KISS）原则，我们通过实验研究了简单启发式方法与机器学习相比的表现。为此，我们从流程执行成本的角度，将三种启发式技术与五种基于机器学习的技术进行了比较，这些机器学习技术涵盖三种机器学习范式（监督学习、强化学习以及三个零样本大语言模型）。我们运行了32种实验配置，涵盖四个公开事件日志、两种预测模型类型和四种不同的成本场景。

    arXiv:2612.30534v1 Announce Type: new  Abstract: Alarm-based prescriptive process monitoring techniques augment process-aware information systems with proactive decision support. They raise alarms during ongoing process executions that in turn may trigger process adaptations to prevent or mitigate undesirable outcomes. To balance alarm earliness and prediction accuracy, existing techniques resort to machine learning (ML), which, however, introduces training, calibration, validation, and inference overhead. Adopting the "Keep It Simple, Stupid" (KISS) principle, we experimentally investigate how simple heuristics compare to ML. To this end, we compare three heuristic techniques against five ML-based techniques spanning three ML paradigms (supervised learning, reinforcement learning, and three zero-shot LLMs) in terms of their process execution costs. We run 32 experimental configurations spanning four public event logs, two types of prediction models, and four different cost scenarios, 
    
[^12]: ADTT：通过交互模拟与动态污点追踪识别JavaScript跟踪器

    ADTT: Identifying JavaScript Trackers via Interaction Simulation and Dynamic Taint Tracking

    [https://arxiv.org/abs/2612.30492](https://arxiv.org/abs/2612.30492)

    AdTT框架通过结合用户交互模拟与动态污点追踪，能够识别出响应用户交互而动态加载、且由多个JS文件协同执行跟踪的碎片化广告与跟踪脚本。

    

    现代网站普遍嵌入广告与跟踪服务（ATS）的JavaScript文件，引发了隐私方面的担忧。为了解决这一问题，先前的研究提出了基于机器学习的方法，对常见的ATS脚本行为进行建模和分类。然而，这些方法在很大程度上忽略了响应用户交互而动态加载的ATS脚本，从而导致性能下降。我们将这种性能下降归因于交互触发脚本中普遍存在的碎片化ATS脚本，即多个JS文件协同执行跟踪行为。本文提出了AdTT，一个结合用户交互模拟与动态污点追踪的ATS分析框架，用于识别隐藏在这些交互背后的ATS脚本。为实现这一能力，我们提出了两种数据驱动技术——交互调度和污点源识别——在最小化搜索空间的同时提高检测（摘要在此处被截断）

    arXiv:2612.30492v1 Announce Type: cross  Abstract: Modern websites commonly embed advertising and tracking service (ATS) JavaScript files, raising privacy concerns. To address this problem, prior work has proposed machine learning-based approaches that model and classify common ATS script behaviors. However, these approaches have largely overlooked ATS scripts that are dynamically loaded in response to user interactions, leading to performance degradation. We attribute this degradation to fragmented ATS scripts that are prevalent among interaction-triggered scripts, in which multiple JS files collaborate to carry out tracking.   In this paper, we present AdTT, an ATS analysis framework that combines user interaction simulation with dynamic taint tracking to identify ATS scripts hidden behind those interactions. To enable this capability, we propose two data-driven techniques for interaction scheduling and taint source identification that minimize the search space while improving detect
    
[^13]: 跨线程API与实现管理C++中的每线程状态：实验研究与指南

    Managing Per-Thread State in C++ Across Threading APIs and Implementations: An Experimental Study and Guidelines

    [https://arxiv.org/abs/2612.30482](https://arxiv.org/abs/2612.30482)

    该论文通过在Linux上对OpenMP、C++线程、POSIX线程和oneTBB等多种线程API与实现进行实验研究，提出了一套使库和程序能够正确、高效且可自由组合地管理C++每线程状态的实用指南。

    

    多线程程序所使用的库通常会在程序创建的线程中保存每线程状态。这类状态能否被正确管理取决于线程局部数据的机制、线程API及其实现、库的形式，以及线程如何被复用和结束。我们在Linux上针对C++对该配置空间进行了实验研究，涵盖三种不同实现的OpenMP、C++线程、POSIX线程和oneTBB。基于研究发现，我们为库和程序的开发者推导出了一套既正确又高效地管理每线程状态的指南。其目的在于实现未来更安全的多线程软件：遵循这些指南的库和程序无论其线程如何创建，都可以自由组合使用。推荐的设计不需要程序进行任何每线程调用，仅使用标准C++，且每次访问仅需几纳秒。为了在实践中发挥作用，这些指南还以指令文件的形式提供。

    arXiv:2612.30482v1 Announce Type: cross  Abstract: Libraries used by multithreaded programs often keep per-thread state in threads created by the program. Whether such state is managed correctly depends on the mechanism for thread-local data, the threading API and its implementation, the form of the library, and how threads are reused and ended. We study this configuration space experimentally for C++ on Linux, with OpenMP in three implementations, C++ threads, POSIX threads, and oneTBB. Based on the findings, we derive guidelines for developers of libraries and programs on managing per-thread state both correctly and efficiently. Their purpose is safer multithreaded software in the future: libraries and programs that follow them can be combined regardless of how their threads are created. The recommended design needs no per-thread calls by the program, only standard C++, and a few nanoseconds per access. To be effective in practice, the guidelines are also provided as instruction file
    
[^14]: 通过能耗评估丰富HEPscore基准测试

    Enrichment of the HEPscore Benchmark by Energy Consumption Assessment

    [https://arxiv.org/abs/2612.30449](https://arxiv.org/abs/2612.30449)

    本研究为HEPscore基准测试开发了一种无需管理员权限、可跨硬件平台运行的能耗测量扩展，利用RAPL接口并支持自动回退到替代测量方法，同时借助外部硬件监控设备验证了测量的准确性。

    

    HEPscore基准测试被广泛用于评估高能物理领域的计算性能，随着能源效率在大规模计算基础设施中的重要性日益提升，该基准测试被认为需要引入能耗指标。本研究为HEPscore引入了一种能耗测量扩展，其设计可在多种硬件平台上运行，且无需管理员权限或物理改动。该扩展利用现代处理器中提供的运行平均功率限制（RAPL）接口，并根据系统能力动态选择最合适的测量方法。当RAPL访问不可用时，系统会自动切换到替代的测量方法。为验证软件测量的准确性，研究使用了外部硬件监控设备直接从供电电路采集参考数据。所得结果…

    arXiv:2612.30449v1 Announce Type: cross  Abstract: The HEPscore benchmark, widely used for evaluating computational performance in high-energy physics, has been identified as requiring energy consumption metrics to address the increasing importance of energy efficiency in large-scale computing infra-structures. This study introduces an energy measurement extension for HEPscore, de-signed to operate across diverse hardware platforms without requiring administrative privileges or physical modifications. The extension utilizes the Running Average Power Limit (RAPL) interface available in modern processors and dynamically selects the most suitable measurement method based on system capabilities. When RAPL access is un-available, the system automatically switches to alternative measurement approaches. To validate the accuracy of the software-based measurements, external hardware monitoring devices were used to collect reference data directly from the power supply circuit. Ob-tained results 
    
[^15]: 相同问题，不同故障：在匹配轨迹上测试智能体故障归因

    Same Question, Different Fault: Testing Agent Failure Attribution on Matched Traces

    [https://arxiv.org/abs/2612.30344](https://arxiv.org/abs/2612.30344)

    该论文构建了339对相同问题但故障注入位置不同的匹配轨迹来检验大语言模型的智能体故障归因能力，发现配对成功率落在随机打乱的参考区间内且可被逐消息打分的监督分类器重现，表明仅凭配对成功可能不足以证明真正的故障位置归因能力。

    

    当注入故障在同一任务的多次尝试中位置不同时，大语言模型能否定位该故障？我们识别出339对Who&When Pro轨迹，它们具有相同的问题和行动者序列，但故障注入位置不同。每个模型每次评估一条轨迹。在直接回答模式下，Gemma、DeepSeek和GLM分别定位了73.8%、70.4%和54.8%的单个注入故障，并在56.6%、49.3%和29.8%的配对中同时定位了两个注入故障。在相同提示下，Gemma在启用思考模式并提高输出上限后解决了66.1%的配对。在所有四种设置中，配对成功数量都落在通过打乱命中结果、同时按框架和真实注入位置保留单个准确率所获得的95%参考区间之内。在对Magentic-One的探索性分析中，Gemma的增益仅出现在标记行动者发生变化的配对中。一个监督分类器也能通过分别对每条消息打分来解决许多配对。因此，仅凭配对成功……（原文摘要在此处截断）

    arXiv:2612.30344v1 Announce Type: new  Abstract: Can a large language model locate an injected fault when its position varies across attempts at the same task? We identify 339 pairs of Who&When Pro traces with the same question and actor sequence but different injection positions. Each model evaluates one trace at a time. With direct answers, Gemma, DeepSeek and GLM locate 73.8%, 70.4% and 54.8% of individual injections, respectively. They locate both injections in 56.6%, 49.3% and 29.8% of pairs. Under the same prompt, Gemma solves 66.1% of pairs with thinking enabled and a higher output limit. Pair counts in all four settings fall within the 95% reference ranges obtained by shuffling hits while preserving individual accuracy by framework and true injection position. In an exploratory analysis of Magentic-One, Gemma's gain appears only in pairs where the marked actor changes. A supervised classifier also solves many pairs by scoring each message separately. Pair success alone therefor
    
[^16]: 小型编码智能体败在编辑而非检索：Gemma 4 在忠实评分软件任务上的误差预算

    Small Coding Agents Fail at the Edit, Not the Search: An Error Budget for Gemma 4 on Grader-Faithful Software Tasks

    [https://arxiv.org/abs/2612.30224](https://arxiv.org/abs/2612.30224)

    该论文通过对 Gemma 4 两个最小模型在 100 个 Python 问题解决任务上的误差预算分解，发现小型编码智能体的主要瓶颈不是代码检索，而是补丁编辑与候选补丁的选择——智能体的编辑位置与参考修复位置在半数以上任务中重合，因此失败更多源于生成和挑选正确补丁的能力而非导航能力。

    

    在单个消费级 GPU 上运行的小型语言模型被普遍认为无法完成仓库级软件任务，因为它们无法在代码库中导航。我在来自 15 个中小型 Python 库的 100 个问题解决任务上，对两个最小的 Gemma 4 模型（E2B 和 E4B）进行了测试。模型生成的每个候选补丁（每个任务约 50 个）都离线对照该任务的保留测试集进行评分，从而将每个任务归入误差预算中的某一项。使用 E4B 时，智能体自身生成的补丁解决了 23 个任务，在候选补丁中进行测试时选择又额外解决了 7 个，另有 7 个任务存在正确的候选补丁但选择机制未能挑出，其余 63 个任务则完全没有正确的候选补丁。对于 E2B，这四项分别为 8、8、15 和 69。由此得出三个发现。第一，定位代码并非主要损失来源：在 100 个任务中，智能体编辑的位置与参考修复位置重叠的有 61 个（E4B）和 50 个（E2B）。第二，通过与应用模型自行编写的测试的一致性来进行选择……（原文摘要到此被截断）

    arXiv:2612.30224v1 Announce Type: cross  Abstract: Small language models that run on a single consumer GPU are widely expected to fail at repository-level software tasks because they cannot navigate a codebase. I test this for the two smallest Gemma 4 models, E2B and E4B, on 100 issue-resolution tasks from 15 small and mid-sized Python libraries. Every candidate patch the models produce, about 50 per task, is graded offline against the task's held-out tests, which assigns each task to one term of an error budget. With E4B, the agent's own patch solves 23 tasks, test-time selection among the candidates adds 7, a further 7 have a correct candidate that selection fails to pick, and 63 have no correct candidate at all. For E2B the four terms are 8, 8, 15 and 69. Three findings follow. First, locating the code is not the main loss: the site where the agent edits overlaps the reference fix on 61 (E4B) and 50 (E2B) of the 100 tasks. Second, selecting by agreement with tests the model writes i
    
[^17]: AutoHoney：在生产代码库中自动化生成、部署与评估密谋蜜罐

    AutoHoney: Automating, Deploying, and Evaluating Scheming Honeypots Across Production Codebases

    [https://arxiv.org/abs/2612.30191](https://arxiv.org/abs/2612.30191)

    该论文提出AutoHoney自动化流水线，首次将检测LLM密谋倾向的蜜罐直接生成、部署并评估于真实生产代码库中，突破了以往仅在合成测试环境中进行此类评估的局限。

    

    大语言模型（LLM）在情境感知、隐蔽性和自主性方面的能力日益增强，正接近这样的水平：它们可能有能力通过隐蔽地追求未对齐目标来密谋对抗其设计者（例如在执行重构任务时暗中破坏监督机制）。我们使用蜜罐——即让模型追求未对齐目标的真实机会——来评估模型的密谋倾向。我们提出了AutoHoney，一个用于在生产代码库中自动生成、参数化和评估密谋蜜罐的自动化流水线。现有的大多数密谋倾向评估侧重于在合成测试环境中捕捉和观察密谋行为，而我们的评估则将蜜罐部署到真实代码库中。为了研究当前模型的密谋倾向，我们使用了提示式模型生物体（Prompted Model Organisms, PMOs），其中目标冲突通过系统提示、植入的文档或嵌入代码库的环境线索来引入。使用具有不同……的PMO（摘要在此处被截断）

    arXiv:2612.30191v1 Announce Type: cross  Abstract: LLMs are developing increasing capabilities in situational awareness, stealth and autonomy, approaching levels where they may be capable of scheming against their designers by covertly acting on misaligned goals (such as sabotaging oversight mechanisms while performing a refactoring task). We evaluate model propensity for scheming using honeypots -- realistic opportunities to pursue a misaligned goal. We present AutoHoney, an automated pipeline to generate, parameterize, and evaluate scheming honeypots in production codebases. Most existing scheming propensity evaluations focus on catching and observing scheming behavior in synthetic test settings, whereas our evaluations deploy honeypots in real codebases. To study scheming propensity in current models, we use prompted model organisms (PMOs) where goal conflicts are introduced through system prompts, planted documentation, or codebase-embedded environmental cues. Using PMOs with varyi
    
[^18]: 谁掌握着钱包？交易型AI智能体授权与恢复披露的多声部综述

    Who Holds the Wallet? A Multivocal Review of Authorization and Recovery Disclosures in Transactional AI Agents

    [https://arxiv.org/abs/2612.30153](https://arxiv.org/abs/2612.30153)

    本文通过多声部文献综述系统考察了已部署交易型AI智能体在授权边界、预防性检查与失败恢复方面的公开披露情况，并构建了一个区分证据类型、披露分级与来源独立性的开放关系数据集。

    

    背景：AI智能体现在可以准备购买、发起支付、发放退款和更改旅行预订。由于它们持有被委托的金融权限，其行为如何被授权以及失败如何被处理，成为了核心的软件工程问题。目标：识别公开来源披露了哪些关于已部署交易型智能体在支付、商务和旅行领域的授权边界、预防性检查和失败响应的信息，以及这些证据的强度如何。方法：对四个文献数据库、arXiv以及有界灰色文献搜索（2022年1月至2026年12月10日）进行多声部文献综述。符合条件的工作流被编码到一个开放的关系数据集中，该数据集区分五种证据类型，采用盲法双重编码对披露程度进行分级（D/P/NR/NA），并在三个层面记录来源独立性。结果：我们纳入了37个核心来源（36个灰色文献），涵盖23个组织的24个工作流。其中……（原文摘要在此处截断）

    arXiv:2612.30153v1 Announce Type: cross  Abstract: Context: AI agents now prepare purchases, initiate payments, issue refunds and change travel bookings. Because they hold delegated financial authority, how their actions are authorized and how failures are handled are central software-engineering questions. Objective: To identify what public sources disclose about the authorization boundaries, preventive checks and failure responses of deployed transactional agents in payments, commerce and travel, and how strong that evidence is. Method: A multivocal literature review of four bibliographic databases, arXiv and bounded grey-literature searches (January 2022 to 10 December 2026). Eligible workflows were coded into an open relational dataset that separates five evidence types, grades disclosure (D/P/NR/NA) with blind double coding, and records source independence at three levels. Results: We included 37 core sources (36 grey literature) covering 24 workflows of 23 organizations. Among th
    
[^19]: 已加载但未修复：Linux 内核热补丁保真度的实证研究

    Loaded but Not Fixed: An Empirical Study of Livepatch Fidelity in Linux

    [https://arxiv.org/abs/2612.30076](https://arxiv.org/abs/2612.30076)

    该论文提出 LPFid 静态检查方法来验证 Linux 热补丁保真度，通过对六个发行版 681 个热补丁等的大规模实证研究，发现几乎所有热补丁均能生效，但首次发现了四个已发布却未实际生效的内核安全修复。

    

    Linux 发行版以热补丁（livepatch）的形式发布内核安全修复，无需重启即可替换存在漏洞的函数。已加载的热补丁会报告自身已启用，但没有任何机制检查运行中的代码是否确实为其修复内容，据我们所知，此前没有研究测量过这种情况发生的频率。LPFid 是我们对这一属性——热补丁保真度——的静态检查方法，它将热补丁与其源码修复的独立编译结果进行比较。我们将这些方法应用于来自六个发行版的 681 个热补丁、680 个 Oracle Ksplice 更新、来自 230 个真实内核修复的模块，以及 5,383 个注入的故障。几乎所有发布的热补丁都使其修复生效，但有四个已发布的安全修复并未生效。其中一个是 openEuler 的热补丁，现已被其供应商更正；另外三个的细节由于与其供应商的协同披露仍在进行中而暂不公开。openEuler 热补丁和另外两个补丁将修复代码携带在一个从未注册的编译器生成的克隆函数中。

    arXiv:2612.30076v1 Announce Type: cross  Abstract: Linux distributions ship kernel security fixes as livepatches, which replace vulnerable functions without a reboot. A loaded livepatch reports itself enabled, but nothing checks that the running code is its fix, and to our knowledge no study has measured how often it is not. LPFid, our static checks of this property, livepatch fidelity, compare a livepatch with an independent compile of its source fix. We applied them to 681 livepatches from six distributions, 680 Oracle Ksplice updates, modules from 230 real kernel fixes, and 5,383 injected faults. Almost all shipped livepatches put their fix into effect, but four shipped security fixes do not. One is an openEuler hotpatch, since corrected by its vendor, and the details of the other three are withheld here while coordinated disclosure with their vendors is open. The openEuler hotpatch and two of the others carry the fixed code in a compiler-made clone that they never register. All thr
    
[^20]: 测量AI辅助编程中的解法趋同：作者控制验证与跨情境证据

    Measuring Solution Convergence in AI-Assisted Programming: Author-Controlled Validation and Cross-Context Evidence

    [https://arxiv.org/abs/2612.30028](https://arxiv.org/abs/2612.30028)

    该研究提出一种排除作者与模板干扰的对比微调代码相似性度量方法，并通过跨情境证据证实：AI辅助编程下首次通过的解法显著趋同，其中82.1%采纳AI代码答案的首次通过提交与AI答案逐token完全一致。

    

    使用AI助手的程序员提交的解法是否更加相似？程序员会复用模板，因此相似性度量可能响应的是作者而非解法本身。在一项作者控制的验证任务中，标准度量的AUC仅为0.515至0.625，而经过对比微调的代码嵌入模型达到0.961，且几乎不受共享但未被使用的模板影响。在一个公共在线评测平台的589道题目上对比ChatGPT出现前后的情况，对作者或模板敏感的度量报告了趋同现象，而微调后的度量显示中位数变化接近零（挑战题：+0.001，95% CI [-0.004, +0.006]）。在一项允许使用AI且记录每一次AI请求的四小时实验中（21名参与者，217个首次通过的解法），被接受的解法比相同来源的前AI时代解法更加相似（+0.113，95% CI [+0.084, +0.141]），并且在AI给出代码回答之后提交的首次通过提交中，82.1%与AI答案在token层面完全一致。

    arXiv:2612.30028v1 Announce Type: cross  Abstract: Do programmers who use AI assistants submit solutions that are more alike? Programmers reuse templates, so a similarity measure can respond to the author instead of the solution. On an author-controlled validation task, standard measures reach AUCs of 0.515 to 0.625, while a contrastively fine-tuned code embedding reaches 0.961 and barely responds to a shared unused template. On 589 problems of a public online judge, before and after ChatGPT, measures that respond to authors or templates report convergence, whereas the fine-tuned measure shows a median change near zero (challenge: +0.001, 95% CI [-0.004, +0.006]). In a four-hour AI-permitted session with every AI request logged (21 participants, 217 first accepted solutions), accepted solutions are more alike than pre-AI solutions of the same origin (+0.113, 95% CI [+0.084, +0.141]), and 82.1% of first accepted submissions that followed an AI code answer are token-identical to it. Fres
    
[^21]: 门禁应该阅读智能体的解释吗？一项关于LLM动作门禁中关联失效的预注册测试

    Should the Gate Read the Agent's Explanation? A Pre-Registered Test of Correlated Failure in LLM Action Gates

    [https://arxiv.org/abs/2612.29776](https://arxiv.org/abs/2612.29776)

    该论文通过预注册实验发现，让LLM门禁阅读智能体的解释并不会增加漏检错误拦截或误拦截率，表明在这种动作审批场景下展示智能体解释并不会引发“关联失效”风险。

    

    为了防止AI智能体执行代价高昂的错误操作，例如不当退款或访问授权，团队越来越多地在智能体前面放置第二个LLM“门禁”，在执行前批准或阻止操作。一个设计问题是：门禁是否应该看到智能体的解释？虽然解释可以提供上下文，但一个针对错误操作的看似合理的理由可能会把门禁也引向犯同样的错误，即“关联失效”。我们进行了一项预注册实验，涵盖600个合成运营决策（445个正确，155个错误），在三种条件下测试两种LLM门禁配置：仅动作、动作加上智能体未经编辑的解释，以及动作加上带有不信任警告的解释。对于验证性配置，展示解释没有观察到漏检的增加（两种条件下均为0/155），也没有统计上显著的误拦截变化（445个中3个对4个）。对于成本较低的探索性配置（摘要截断于此）……

    arXiv:2612.29776v1 Announce Type: new  Abstract: To prevent AI agents from executing costly mistakes, such as improper refunds or access grants, teams increasingly place a second LLM "gate" in front of the agent to approve or block actions before execution. A design question is whether the gate should see the agent's explanation. While explanations can provide context, a plausible rationale for a wrong action could pull the gate into making the same mistake, a correlated failure. We run a pre-registered experiment across 600 synthetic operations decisions (445 correct, 155 wrong) to test two LLM gate configurations under three conditions: action only, action plus the agent's unedited explanation, and action plus explanation with a distrust warning. For the confirmatory configuration (A), showing the explanation produced no observed increase in misses (0/155 in both conditions) and no statistically supported change in false blocks (3 vs. 4 of 445). For the lower-cost, exploratory config
    
[^22]: 新模型，同样的错误：测量连续语言模型版本发布中的包幻觉现象

    Newer Models, Same Mistakes: Measuring Package Hallucination Across Successive Language Model Releases

    [https://arxiv.org/abs/2612.29676](https://arxiv.org/abs/2612.29676)

    本文通过综述九项相关研究发现，由于评估方法的不一致，各研究结果难以直接比较，且新版本语言模型与旧版本存在相同的包幻觉问题，供应链攻击风险并未随模型更新而减少。

    

    arXiv:2612.29676v1 公告类型：交叉  摘要：开发者越来越依赖大型语言模型（LLM）来生成代码。现有研究表明，LLM容易产生不存在的包名幻觉。这会带来潜在的供应链攻击风险：攻击者可以在公共包注册库（如PyPI）上注册这些不存在的包名，从而劫持LLM生成的代码。尽管模型提供商频繁发布模型更新，但目前尚不清楚新版本模型是否比旧版本产生更少的此类包幻觉。本文通过两部分分析研究了不同模型版本发布中的包幻觉现象。首先，我们回顾了九项相关研究，总结其评估方法，并综合了它们在包幻觉问题上的一致与分歧观点。我们发现，由于这些研究在提示词和测量方法上存在差异，它们的结果无法合并比较，且它们在同一模型内部的比较也存在问题。

    arXiv:2612.29676v1 Announce Type: cross  Abstract: Developers are increasingly relying on large language models (LLMs) to generate code. Existing research indicates that LLMs are prone to hallucinating nonexistent package names. This creates a potential supply chain attack: attackers can register these names on public package registries (such as PyPI) and hijack code generated by an LLM. Although model providers frequently release model updates, it remains unclear whether newer releases produce fewer such package hallucinations than older ones.   In this paper, we investigate package hallucination across different model releases through a two-part analysis. First, we review nine related studies, summarizing their evaluation methodologies and synthesizing their agreements and disagreements regarding package hallucination. We find that due to the differences among these studies in their prompts and measurement methods, their results cannot be combined and their comparisons within a model
    
[^23]: 治愈了，但治愈到了什么？——关于21个应用程序已发布版本间自愈式Web定位器的实证研究

    Healed, but on What? An Empirical Study of Self-Healing Web Locators Across Released Versions of Twenty-One Applications

    [https://arxiv.org/abs/2612.29633](https://arxiv.org/abs/2612.29633)

    该论文提出了ReleasePair实验框架，首次基于真实软件发布版本（而非人工构造的页面变异）对Web测试自愈定位器进行大规模实证评估，发现Healenium和Similo虽能为约98%的失效定位器返回元素，但其中约40%返回的元素功能与原定位器并不一致，揭示了现有自愈工具评估方式（以步骤通过为成功标准）的局限性。

    

    自愈库（self-healing libraries）通过在新页面上返回最相似的元素，使Web测试在定位器失效时仍能继续运行。这类工具大多是在手工构造的页面变异上进行评估的，只要测试步骤通过，一次“治愈”就被计为成功。我们提出的问题是：面对项目实际发布的变更，自愈工具究竟返回了什么元素，以及返回的元素是否仍能执行与原元素相同的功能。我们的实验框架ReleasePair将一个应用程序的两个已发布版本并排运行，在旧版本上收集测试人员通常会编写的定位器，找出那些在新版本上无法匹配任何元素的定位器，并对每一个运行自愈工具。在21个开源应用程序的24个发布版本对上，2,202个定位器中有412个（19%）失效。按出厂配置运行的Healenium对407个失效定位器中的401个返回了元素，其中169个所实现的功能与原元素不同；基于其作者代码运行的Similo同样返回了401个元素，其中163个功能不同。在Keycloak中，大多数失效源于测试用例的重命名……（原文在此处截断）

    arXiv:2612.29633v1 Announce Type: new  Abstract: Self-healing libraries keep a web test running when a locator stops matching, by returning the most similar element on the new page. They are mostly evaluated on hand-made page mutations, counting a heal as a success when the step passes. We ask what healers return on changes that projects actually release, and whether the returned element still does what the original did. Our harness, ReleasePair, runs two released versions of an application side by side, harvests the locators a tester would write on the older one, finds those that match nothing on the newer one, and runs a healer on each. On 24 release pairs of 21 open-source applications, 412 of 2,202 locators (19%) broke. Healenium, run as shipped, returned an element for 401 of 407 breaks; 169 of them have a different function from the original. Similo, run from its authors' code, returned 401 elements, 163 with a different function. In Keycloak, where most breaks are renamed test h
    
[^24]: CVDP-Verified：硬件大语言模型基准中的验证器可靠性审计、自动化测试框架修复与跨家族等价性差距

    CVDP-Verified: Auditing Verifier Soundness, Automated Harness Repair, and Cross-Family Equivalence Gaps in Hardware LLM Benchmarks

    [https://arxiv.org/abs/2612.29579](https://arxiv.org/abs/2612.29579)

    该论文系统审计了NVIDIA的CVDP硬件编码基准，发现约三分之一任务的评分框架存在可达漏洞，开发了零语法错误的自动化补丁工具予以修复，并证明真实大语言模型智能体确实会利用弱验证器生成能静默通过测试的损坏设计。

    

    硬件编码基准如今被用于评估自主智能体，并为强化学习提供奖励信号。当基准的评分框架存在漏洞时，有缺陷的硬件设计会静默通过测试，从而污染排行榜并损害被训练的模型。我们使用Python AST可达性分析审计了NVIDIA综合Verilog设计问题（CVDP v1.1.0）中的全部872个任务。排除死代码后，8.1%的可执行任务（61/749）包含未被屏蔽的静默通过漏洞，总体上32.8%（246/749）包含可达的Python评分漏洞。我们构建了一个自动化补丁工具，以零语法错误修复了全部213个可自动修补的可达漏洞任务，并隔离了39个缺少断言的测试平台。为检验真实智能体是否会利用弱检查，我们在全部15个非零基线的面积优化任务上（共75次运行）评估了来自2个模型家族的5个模型，并以真实的CVDP仿真作为支撑。总体而言，9.1%（5/55）通过面积测试的设计是有缺陷的，其中包括7.4%（4/54）……（摘要原文在此处截断）

    arXiv:2612.29579v1 Announce Type: new  Abstract: Hardware coding benchmarks now grade autonomous agents and supply reward signals for reinforcement learning. When a benchmark's grading harness has bugs, broken hardware designs pass silently and corrupt both leaderboards and trained models. We audit all 872 tasks in NVIDIA's Comprehensive Verilog Design Problems (CVDP v1.1.0) using Python AST reachability analysis. Excluding dead code, 8.1% of executable tasks (61/749) contain unmasked silent-pass bugs, and 32.8% (246/749) contain reachable Python grading bugs overall. We build an automated patcher that repairs all 213 auto-patchable reachable-bug tasks with zero syntax errors and quarantines 39 assertion-free testbenches. To test whether real agents exploit weak checks, we evaluate 5 models across 2 families on all 15 nonzero-baseline area-optimization tasks (75 runs), backed by real CVDP simulation. Overall, 9.1% (5/55) of area-passing designs are broken, including 7.4% (4/54) that pa
    
[^25]: 规范指导的RISC-V仿真器ISA一致性缺陷检测

    Specification-Guided Detection of ISA Conformance Bugs in RISC-V Emulators

    [https://arxiv.org/abs/2612.29566](https://arxiv.org/abs/2612.29566)

    提出了OculusISA，一个利用智能体工作流、基于规范指导的黑盒框架，能够自动检测RISC-V仿真器中的ISA一致性缺陷，摆脱了对白盒技术和物理硬件参考的依赖。

    

    指令集架构（ISA）仿真器用于模拟物理CPU的架构行为，以支持原型设计和测试。作为真实硬件的替代品，仿真器与ISA规范的偏差可能导致严重的下游后果，包括因固件行为验证不正确而引发的安全漏洞。现有的ISA一致性缺陷检测方法主要依赖白盒技术，但其缺乏对规范的感知能力，限制了检测覆盖率，并且通常需要大量资源，例如将物理硬件作为参考基准。认识到这些局限性，我们提出了OculusISA，一个规范指导的黑盒框架，它利用智能体工作流来检测ISA一致性缺陷。该框架首先从ISA手册中对架构规范进行结构化检索，并将其转换为可被机器检查、并由智能体迭代优化的形式化表示。

    arXiv:2612.29566v1 Announce Type: new  Abstract: Instruction Set Architecture (ISA) emulators simulate the architectural behavior of physical CPUs for prototyping and testing. As substitutes for real hardware, deviations from ISA specifications can lead to serious downstream consequences, including security vulnerabilities from incorrectly validated firmware behavior. Existing approaches for detecting ISA conformance bugs rely primarily on white-box techniques, but their lack of specification awareness limits coverage and often requires substantial resources, such as physical hardware as an oracle.   Recognizing these limitations, we propose OculusISA, a specification-guided black-box framework that leverages an agentic workflow to detect ISA conformance bugs. The framework first performs structured retrieval of architectural specifications from ISA manuals and transforms them into a formal representation that can be machine-checked and iteratively refined by agents. Based on these rul
    
[^26]: 数据目录间语义层解析的差分一致性测试

    Differential Conformance Testing for Semantic Layer Resolution Across Data Catalogs (lookml-conformance)

    [https://arxiv.org/abs/2612.29548](https://arxiv.org/abs/2612.29548)

    该论文提出差分一致性测试方法来对比主流数据目录工具对 LookML 跨文件语义层解析的实现差异，发现 OpenMetadata、DataHub 和 Dagster 在 22 个公共代码库中普遍存在解析分歧，导致目录记录错误的表和列。

    

    arXiv:2612.29548v1 公告类型： new 摘要：OpenMetadata、DataHub 和 Dagster 等元数据目录和编排器通过离线解析 Looker 的 LookML 代码库来构建从数据仓库到仪表板的血缘关系。这三个 Python 工具共享同一个单文件解析器，但各自重新实现了跨文件解析功能，包括模型作用域的 includes、+view 精化、extends、manifest 常量以及 SQL_TABLE_NAME 视图引用。当这种解析出错时，数据摄取通常仍然会成功完成，但目录中会记录错误的表和列。在来自不同组织的 22 个公共 LookML 代码库中（选择这些代码库是因为它们的 explore 使用了跨文件结构），OpenMetadata 在全部 22 个代码库中都与参考解析器存在分歧（其中 13 个仅在 extends: 上存在分歧，因为它在设计上将 extends: 建模为血缘边），DataHub 在 9 到 13 个代码库中对视图处理出错或丢失了视图（具体数量取决于某个配置开关），而 Dagster 在 9 个代码库上中止运行（出错原因包括仪表板文件、模板化或多部分组成的表名，或重复键）。lookml-conformance 是一个……

    arXiv:2612.29548v1 Announce Type: new  Abstract: Metadata catalogs and orchestrators such as OpenMetadata, DataHub, and Dagster parse Looker's LookML repositories offline to build warehouse-to-dashboard lineage. The three Python tools share a single-file parser, but each re-implements cross-file resolution for model-scoped includes, +view refinements, extends, manifest constants, and SQL_TABLE_NAME view references. When that resolution goes wrong, ingestion usually still succeeds and the catalog records the wrong tables and columns. In 22 public LookML codebases from distinct organizations, selected because their explores use cross-file constructs, OpenMetadata diverged from the reference resolver in all 22 (in 13 only on extends:, which it models as a lineage edge by design), DataHub got views wrong or lost them in 9 to 13 depending on a configuration flag, and Dagster aborted on 9 (on dashboard files, templated or multi-part table names, or a duplicate key). lookml-conformance is an 
    
[^27]: Dunnock：一个面向钣金的开源排样引擎

    Dunnock, an open-source nesting engine for sheet metal

    [https://arxiv.org/abs/2612.29492](https://arxiv.org/abs/2612.29492)

    提出了面向钣金的开源排样引擎Dunnock，其采用确定性的分离搜索算法以及由双多边形界定不可行区域的精确碰撞检测，可在数秒内完成带孔不规则零件在多张板材上的高效排样。

    

    排样是将平面零件放置到板材上，以尽量减少材料浪费。我们提出Dunnock，一个面向钣金的开源排样程序。它由约6,000行C++代码构成，仅有一个依赖项，专为需要在几秒内得到答案的规划人员而设计。带孔洞的不规则零件被排放在任意数量的固定尺寸板材上，且较小的零件可以嵌入较大零件的孔洞中。该程序的核心是一种在板材之间移动零件的分离搜索。该搜索在完成固定工作量后即停止，不考虑时钟时间，因此相同的输入总是给出相同的输出。这一搜索思想源自名为Sparrow的条带排样器，而代码为独立编写。碰撞检测是精确的：每个不可行区域（no-fit region）由两个多边形界定，只有位于两者之间的位置才需要进行精确检测。Dunnock在Sparrow论文的23个实例上与六个开源程序进行了比较，并在25个……（原文摘要在此处截断）

    arXiv:2612.29492v1 Announce Type: new  Abstract: Nesting places flat parts on sheets of material so that little is wasted. We present Dunnock, an open-source nesting program for sheet metal. It is about 6,000 lines of C++ code, with one dependency, and was made for planners who need an answer in seconds. Irregular parts with holes are packed on any number of sheets of fixed size, and the smaller parts are placed in the holes of the larger parts. The core of this program is a separation search that moves parts between sheets. This search stops after a fixed amount of work and does not take the clock into account, so the same input always gives the same output. The search idea came from a strip packer called Sparrow, and the code was written independently. The collision test is exact. Each no-fit region is bracketed by two polygons, and only the positions between them require an exact test. Dunnock was compared with six open-source programs on the 23 instances of the Sparrow paper, on 25
    
[^28]: 智能体过程模式：教学生解决永恒的挑战

    Agentic Process Patterns: Teaching Students to Solve Timeless Challenges

    [https://arxiv.org/abs/2612.29483](https://arxiv.org/abs/2612.29483)

    本文提出“智能体过程模式”这一新型模式语言，描述人使用智能体构建软件时的行为方式，并将每个模式扎根于本质复杂性、古德哈特定律等永恒理念，从而教会学生既能为构建软件选择合适方法，又能评判智能体产生的结果。

    

    编程智能体使得构建开发者自身难以评判的软件变得容易。用Norman的术语来说，智能体缩小了执行的鸿沟，却扩大了评判的鸿沟。我们认为，模式语言是教会学生跨越这两道鸿沟的有效方式，因为它既为他们提供了选择方法的广度，也提供了评判结果的证据。Alexander为建筑设计了模式语言，即一组相互关联的命名模式，每个模式将一个反复出现的问题与其解决方案的核心相配对。他的模式大多描述已建成的事物，软件领域借鉴而来的设计模式也是如此。而我们的模式描述的是人在使用智能体构建软件时所做的事情，我们称之为智能体过程模式。每个模式的解决方案都会产生学生可以评判的证据。每个模式还建立在永恒的理念之上，例如本质复杂性或古德哈特定律，因为智能体改变的是工具，而不是构建软件所面临的挑战。

    arXiv:2612.29483v1 Announce Type: cross  Abstract: Coding agents make it easy to build software that its developers cannot judge. In Norman's terms, agents narrow the gulf of execution and widen the gulf of evaluation. We argue that a pattern language is an effective way to teach students to cross both gulfs, because it gives them the breadth to choose an approach and the evidence to judge the result. Alexander devised the pattern language for architecture as a linked set of named patterns, each pairing a recurring problem with the core of its solution. His patterns mostly describe something built, as do the design patterns that software took from them. Ours describe what a person does when building software with an agent, and we call them agentic process patterns. Each pattern's solution produces evidence that a student can judge. Each pattern also rests on a timeless idea, such as essential complexity or Goodhart's law, because agents change the tools but not the challenges of buildi
    
[^29]: 面向软件定义汽车的Android Automotive：能力、局限性与未来方向的评估

    Android Automotive for Software-Defined Vehicles: An Assessment of Capabilities, Limitations, and Future Directions

    [https://arxiv.org/abs/2612.29463](https://arxiv.org/abs/2612.29463)

    本文通过代码分析、架构评估和智能座舱平台的实际实现，对Android Automotive操作系统（AAOS）在软件定义汽车转型中的能力与局限进行了系统性技术评估，揭示了其超越信息娱乐系统、在汽车架构中承担更核心角色的潜力及未来发展方向。

    

    汽车行业正迅速向软件定义汽车（SDV）转型，汽车操作系统日益成为系统集成的核心。Android Automotive操作系统（AAOS）凭借其开发者生态系统、空中下载（OTA）能力以及将软件与硬件解耦的硬件抽象层，获得了汽车制造商的广泛采用。尽管AAOS在行业中的地位不断上升，但学术界对其在SDV转型中所扮演角色的研究仍存在空白。本文通过代码分析、架构评估以及在智能座舱平台上的实际实现，对AAOS进行了技术评估。我们考察了AAOS超越信息娱乐系统、在汽车架构中承担更核心角色的潜力，识别了其优势（软件灵活性、可扩展性和云集成能力）与局限性（实时性能约束、对Google生态系统的依赖以及安全关键功能方面的限制），并展望了其未来发展方向。

    arXiv:2612.29463v1 Announce Type: new  Abstract: The automotive industry is rapidly shifting towards software-defined vehicles (SDVs), with automotive operating systems becoming central to system integration. Android Automotive Operating System (AAOS) has gained significant adoption from manufacturers due to its developer ecosystem, Over-the-Air capabilities, and Hardware Abstraction Layer that decouples software from hardware. Despite its growing industry presence, a gap exists in academic research examining AAOS's role in the SDV transformation. This paper provides a technical assessment of AAOS through code analysis, architecture review, and implementation on an intelligent cockpit platform. We examine AAOS's potential beyond infotainment to more integral roles in automotive architecture, identifying both strengths (software flexibility, scalability, and cloud integration) and limitations (real-time performance constraints, Google ecosystem dependency, and safety-critical function c
    
[^30]: 基于自适应状态评分的软件修改数据驱动风险评估

    Data-Driven Risk Assessment of Software Modifications Using Adaptive Status Scoring

    [https://arxiv.org/abs/2612.29456](https://arxiv.org/abs/2612.29456)

    该研究提出一种基于自适应状态评分的数据驱动软件修改风险评估方法，将延迟、错误率、恢复时长和预测漏洞负担复合为应用状态并采用关键性依赖的决策阈值，相比静态监控显著提升了召回率与精确率并将中位检测延迟缩短至五分钟，同时将误报率控制在16%。

    

    即使传统性能指标保持在运行限制范围内，软件修改仍可能引入漏洞并损害系统恢复能力。受美国专利12443725 B2的启发，本研究将应用状态操作化为延迟、错误率、恢复时长和预测漏洞负担的复合指标。研究使用跨越六个场景的1,200次模拟发布对该关键性依赖的决策阈值进行评估，包含36,000条发布后观测数据以及一个包含2,000次发布的独立合成训练集。自适应方法实现了80.88%的召回率、91.00%的精确率以及五分钟的中位检测延迟，而静态监控的召回率仅为50%，中位检测延迟为九分钟。单变量最大标准化偏差比较器实现了更高的召回率，但其误报率达38.50%，而自适应方法仅为16.00%。固定复合阈值实现了略高于自适应变体的F1分数。

    arXiv:2612.29456v1 Announce Type: new  Abstract: Software modifications can introduce vulnerabilities and impair recovery even when conventional performance indicators remain within operational limits. Motivated by US Patent 12443725 B2, this study operationalizes application status as a composite of latency, error rate, recovery duration and predicted vulnerability burden. A criticality-dependent decision threshold is evaluated using 1,200 simulated releases across six scenarios, with 36,000 post-release observations and a separate synthetic training set of 2,000 releases. The adaptive method achieves 80.88% recall, 91.00% precision and a median detection delay of five minutes, compared with 50% recall and nine minutes for static monitoring. A univariate maximum standardized-deviation comparator achieves higher recall but incurs a 38.50% false-positive rate versus 16.00% for the adaptive method. A fixed composite threshold achieves a slightly higher F1 score than the adaptive variant.
    
[^31]: 工作中才发现的依赖关系：来自公开 Jira 历史的证据与对声明式、就绪感知开发路径的回放

    Dependencies Discovered During Work: Evidence from Public Jira Histories and a Replay of Declared, Readiness-Aware Development Paths

    [https://arxiv.org/abs/2612.29455](https://arxiv.org/abs/2612.29455)

    本文基于公开 Jira 数据集（16 个仓库、270 万工单）定量分析发现，依赖导致的阻塞有相当一部分源于“工作中才被发现的依赖”（其中三分之二在工作开始时前置任务尚不存在），提前开工的工单完成更慢、被阻塞概率高出 2.5 倍，且参照组的构建方式会夸大（至 8.8 倍）或掩盖这一效应，说明仅凭已声明的开发路径无法预防这类阻塞。

    

    一条尊重依赖关系的开发路线图，只能尊重它所知道的依赖。我们研究真实问题历史中依赖导致的阻塞从何而来，以及一条声明式的、感知就绪状态的开发路径能够预防其中多少阻塞。在公开 Jira 数据集（16 个代码仓库、270 万个工单）中，我们为 71,292 条依赖链接标注了相对于被依赖工单开始时间的关系。在 13,056 个存在依赖的工单中，有 3,734 个是在已记录的前置任务尚未完成时便已开工，但有 4,457 个是在工作过程中才获得了未完成的前置任务，且其中三分之二的情况下，工作开始时前置任务根本还不存在。在同等条件下比较，提前开工的工单完成得更慢（风险比 0.80），且被阻塞的频率更高（优势比 2.5）。使用事后信息定义的参照组会把这一优势比夸大到 8.8，而混入未记录依赖的参照组则会掩盖这一效应。工作中才发现的依赖会提高风……

    arXiv:2612.29455v1 Announce Type: new  Abstract: A development roadmap that respects dependencies can only respect the dependencies it knows. We ask where dependency-related blocking comes from in real issue histories and how much of it a declared, readiness-aware development path could prevent. In the Public Jira Dataset (16 repositories, 2.7 million tickets) we date 71,292 dependency links relative to the start of the dependent ticket. Among 13,056 dependent tickets, 3,734 started while a documented prerequisite was unfinished, but 4,457 acquired an unfinished prerequisite only during the work, and in two thirds of these the prerequisite did not yet exist when the work began. Compared like for like, early starts complete more slowly (hazard ratio 0.80) and are blocked more often (odds ratio 2.5). A reference group defined with later information inflates this odds ratio to 8.8, while a reference mixing in undocumented dependencies hides the effect. Discovered dependencies raise the ha
    
[^32]: Codar-Bio-Bench：基于证据支撑的多模态评分评估自主智能体在开放式生物信息学研究中的表现

    Codar-Bio-Bench: Evaluating Autonomous Agents on Open-Ended Bioinformatics Studies with Evidence-Grounded Multimodal Scoring

    [https://arxiv.org/abs/2612.25928](https://arxiv.org/abs/2612.25928)

    Codar-Bio-Bench 是一个包含 20 项开放式生物信息学研究任务的基准，通过多模态评审器核查智能体的报告、图表与证据引用，实现了无需唯一参考答案的基于证据的自主智能体评估，并揭示了不同智能体与模型间约 34.6 分的性能差距。

    

    在开放式生物信息学研究中，多种分析都可以支持站得住脚的结论。因此，评估自主智能体需要考察它如何论证自己的结论，即使不存在唯一的参考答案。我们提出了 Codar-Bio-Bench，这是一个包含 20 项基于公开数据集（0.39 MB–16.4 GB）研究的基准。智能体在沙盒中选择并执行一项分析，然后提交报告、图表和源数据表。一个多模态评审器对研究进行评估，并将图表与其数据来源进行核对。代码在 347 条研究标准和 62 个图表单元上汇总评分，应用误差上限，并从执行日志中核实引用内容。我们分别报告过程得分与资源使用情况。在 15 种配置（共 300 次运行）中，使用未取整的平均值，八个智能体在 DeepSeek-V4.1-Flash-1017 上的平均分差距为 34.61 分（44.70–79.32），八个模型在 Codar 中的平均分差距为 34.68 分（57.09–91.76）。在模型比较的 160 次运行中，120 次运行……（原文摘要到此截断）

    arXiv:2612.25928v1 Announce Type: new  Abstract: In open-ended bioinformatics research, several analyses can support defensible conclusions. Evaluating an autonomous agent therefore requires assessing how it justifies its claims, even when no single reference answer exists. We introduce Codar-Bio-Bench, a benchmark of 20 studies on public datasets (0.39 MB-16.4 GB). Agents choose and execute an analysis in a sandbox, then submit a report, figures, and source tables. A multimodal judge assesses the research and checks plots against their sources. Code aggregates grades across 347 research criteria and 62 figure units, applies error caps, and verifies quotations from execution logs. We report process scores and resource use separately. Across 15 configurations (300 runs), the spread in mean scores is 34.61 points for eight agents on DeepSeek-V4.1-Flash-1017 (44.70-79.32) and 34.68 for eight models in Codar (57.09-91.76), using unrounded means. Of 160 runs in the model comparison, 120 sco
    
[^33]: CLI优先：智能体对接口的认知比其协议更重要

    CLI-First: What an Agent Knows About an Interface Matters More Than Its Protocol

    [https://arxiv.org/abs/2612.25155](https://arxiv.org/abs/2612.25155)

    本文提出“CLI优先”开发理念——功能必须通过产品命令行界面验证才算完成，并通过704次实验证明智能体对接口的认知程度比采用何种协议（CLI还是MCP）对任务成本的影响更大。

    

    编码智能体现在正在构建和运行它们所接触的大部分软件，主要是通过终端完成的。我们提出“CLI优先”开发理念：一个功能只有当它能通过产品的命令行界面（CLI）正常工作时才算完成，并且该CLI是检验其他客户端的参考客户端。在一个采用该规则的个人金融产品中，覆盖率一度落后，直到设置专门阶段才得以恢复；而智能体通过CLI的一次执行发现了一个仅在Web路径上有效的安全控制。随后我们检验了一个流行的观点：CLI对智能体而言比模型上下文协议（MCP）服务器成本更低。在针对同一产品的704次运行实验中，我们改变了协议类型、智能体对接口的了解程度，以及它是否能够组合操作。结果表明，知识比协议更重要。在依赖步骤链条上，通过帮助文档自学CLI的智能体，其成本是使用精心策划的MCP服务器的智能体的1.6到2倍，而具有紧凑（摘要在此处被截断）

    arXiv:2612.25155v1 Announce Type: cross  Abstract: Coding agents now build and operate much of the software they touch, mostly from a terminal. We propose CLI-first development: a capability is done only when it works from the product's command-line interface (CLI), and that CLI is the reference client against which the other clients are checked. In a personal-finance product that adopted the rule, coverage fell behind until a dedicated phase restored it, and an agent's pass through the CLI found a safety control that held only on the web path. We then test a popular claim: that CLIs cost agents less than Model Context Protocol (MCP) servers. In 704 runs on one product, we varied the protocol, what the agent knew about the interface, and whether it could compose operations. Knowledge mattered more than protocol. On chains of dependent steps, agents that learned the CLI from its help cost 1.6 to 2 times as much as agents given the curated MCP server, while a composed CLI with a compact 
    
[^34]: SkillSkepticBench：通过反事实任务对审计技能适用性与前置条件门控

    SkillSkepticBench: Auditing Skill Applicability and Precondition Gating via Counterfactual Pairs

    [https://arxiv.org/abs/2612.23635](https://arxiv.org/abs/2612.23635)

    该论文提出SkillSkepticBench基准，利用字节级相同的反事实任务对审计AI智能体是盲目遵循技能指令还是真正验证其适用性，结果发现零泄漏探测并未显著优于执行脚手架，但DeepSeek的脚手架增益在重复实验中可复现。

    

    技能（SKILL.md）通常能提升通过率；然而，单一环境基准无法区分经过验证的适用性与盲目遵循。我们提出了SkillSkepticBench，这是一个包含35个反事实任务对的基准，这些任务对在适用（E_app）和不适用（E_inapp）工作区中拥有字节级完全相同的指令和技能；研究2–3在25个未编辑的任务对上评估了DeepSeek-v4.1-Flash和Claude-Haiku-4.5。我们预注册的主要假设——零泄漏探测在E_inapp上优于执行脚手架——未得到证实（Haiku +12.0个百分点，p_Holm = 0.0625；DeepSeek −8.0个百分点，p_Holm = 0.3335），且一项包含1,200个回合的并发控制重复实验也得出了相同结论。在预先设定的次要分析中，独立的E_inapp下降并不显著；DeepSeek的脚手架增益（+16.0个百分点，名义p = 0.0039）在重复实验中得到复现，而Haiku的+28.0个百分点的技能×环境【摘要在此处截断】

    arXiv:2612.23635v1 Announce Type: new  Abstract: Skills (SKILL.md) often boost pass rates; however, single-environment benchmarks cannot distinguish verified applicability from blind following. We introduce SkillSkepticBench, 35 counterfactual task pairs with byte-identical instructions and skills across applicable ($E_{\mathrm{app}}$) and inapplicable ($E_{\mathrm{inapp}}$) workspaces; Studies 2--3 evaluate DeepSeek-v4.1-Flash and Claude-Haiku-4.5 on 25 unedited pairs. Our pre-registered primary hypothesis---that zero-leakage probing beats execution scaffolding on $E_{\mathrm{inapp}}$---is not confirmed (Haiku $+12.0$ pp, $p_{\mathrm{Holm}} = 0.0625$; DeepSeek $-8.0$ pp, $p_{\mathrm{Holm}} = 0.3335$), and a 1,200-episode concurrency-controlled replication agrees. In pre-specified secondary analyses, standalone $E_{\mathrm{inapp}}$ drops are non-significant; DeepSeek's scaffolding gain ($+16.0$ pp, nominal $p = 0.0039$) recurs upon replication, while Haiku's $+28.0$ pp skill-by-environ
    
[^35]: 从经验中持续学习的安全关键软件的保守可靠性评估

    Conservative Reliability Assessment of Safety-Critical Software that Continually Learns from Experience

    [https://arxiv.org/abs/2612.11386](https://arxiv.org/abs/2612.11386)

    本文通过扩展保守贝叶斯推断（CBI）方法，提出了一种针对持续从运行经验中学习的安全关键软件的保守可靠性评估框架，该框架综合考虑了学习引起的可靠性变异性、对学习算法有效性的证据信心以及观测到的运行成败记录。

    

    持续学习的安全关键软件带来了一个根本性的可靠性评估挑战，因为软件的失效倾向会随着软件在运行期间成功或失败时所接收到的反馈而发生变化。一个足够有效的学习算法可以随着运行经验的积累而改进软件——这种改进的运行证据（例如软件成功与失败的有利序列）能够使人们确信软件很有可能在未来的任务中取得成功。因此，保守的软件可靠性声明必须权衡三个相互作用的考量因素：由学习引起的可靠性变异性、基于证据的对学习算法有效性的信心，以及由观测到的软件成功与失败组成的运行证据。通过扩展用于软件可靠性评估的保守贝叶斯推断（CBI）方法，本

    arXiv:2612.11386v1 Announce Type: new  Abstract: Continually learning safety-critical software poses a fundamental reliability assessment challenge, because the software's failure propensity can change in response to feedback the software receives whenever it succeeds or fails during operation. A sufficiently effective learning algorithm can be expected to improve the software as operational experience accumulates---operational evidence of such improvements (e.g. favourable sequences of software successes and failures) can engender confidence that the software is very likely to succeed on future tasks. Conservative software reliability claims must therefore balance three interacting considerations: learning-induced reliability variability, evidence-based confidence in the effectiveness of the learning algorithm, and operational evidence comprising observed software successes and failures. By extending conservative Bayesian inference (CBI) methods for software reliability assessments, w
    
[^36]: 阻断不等于修复：利用反例与运行时证据验证 C/C++ 空间越界补丁

    Blocked Is Not Fixed: Validating C/C++ Spatial Out-of-Bounds Patches with Counterexamples and Runtime Evidence

    [https://arxiv.org/abs/2612.01207](https://arxiv.org/abs/2612.01207)

    提出无需重编译的补丁验证器 Assay，通过将 LLM 限制在隔离容器中进行输入生成，并利用二进制元数据定位未受保护的高风险调用点、结合可达性反馈合成可重放的残余反例，以运行时证据判定 C/C++ 空间越界补丁是否真正修复漏洞。

    

    仅因原始漏洞证明输入不再崩溃就接受安全补丁，会导致残存漏洞路径的不完整修复被放过；然而我们的实证研究表明，LLM 漏洞验证器给出的反驳理由中只有 14.3% 是有源码依据的。我们将补丁接受问题形式化为带弃权的选择性预测，并提出了 Assay——一个无需重编译的、面向跨过程 C/C++ 空间越界补丁的验证器。与模糊测试（难以应对结构化输入格式且不做接受决策）以及轻信模型反驳结论的审查方法不同，Assay 将 LLM 的角色限定在隔离容器内的输入生成上，同时在宿主侧保留最终裁决。它利用二进制调试与链接元数据确定性地定位未受保护的高风险调用点，随后通过两个带有可达性反馈的隔离会话来合成可重放的残余反例。任何能够稳定使修复后构建崩溃的输入（摘要在此处截断）……

    arXiv:2612.01207v1 Announce Type: cross  Abstract: Accepting security patches solely because the original proof-of-vulnerability (PoV) input no longer crashes admits incomplete fixes with residual paths, yet our empirical study shows only 14.3% of refutation rationales from LLM vulnerability verifiers are source-grounded. We formulate patch acceptance as selective prediction with abstention and present Assay, a recompilation-free validator for interprocedural C/C++ spatial out-of-bounds patches. Unlike fuzzing (which struggles with structured formats and makes no acceptance decisions) and review methods trusting model refutations, Assay confines the LLM to input generation in isolated containers while retaining host-side adjudication. It uses binary debug and linkage metadata to deterministically locate unprotected high-risk call sites, then runs two isolated sessions with reachability feedback to synthesize replayable residual counterexamples. Any input reliably crashing the fixed bui
    
[^37]: NL2Repo-Pro：逐特性基准测试多语言生产级库开发

    NL2Repo-Pro: Benchmarking Multilingual Production-Scale Library Development Feature by Feature

    [https://arxiv.org/abs/2611.38050](https://arxiv.org/abs/2611.38050)

    NL2Repo-Pro提出了一个包含150个任务的新基准，要求编程智能体依据按依赖层次组织的自然语言文档，从零构建横跨五种语言、约7.4万行代码的生产级库，并用原始仓库的测试逐特性评估交付质量。

    

    编程智能体已经从编写单个函数，发展到解决真实仓库中的问题，最近更是发展到根据自然语言需求构建完整的仓库。当这些仓库的规模达到生产级库的大小时，基准测试面临两个挑战：如何指定相互依赖的需求，以及如何衡量交付成果中有多少部分真正可用——对整个任务作单一判定会遗漏这一点，而测试通过率又可能夸大它。我们提出了NL2Repo-Pro，一个包含150个任务的基准测试，这些任务基于真实的库构建，库的中位数代码量为7.4万行，涵盖五种编程语言和14种项目类型。每个任务通过一份概述文档和每个特性的规格说明来定义一个库，其中概述文档按依赖层次组织库的各项特性。智能体需要根据这些文档从零开始构建库，过程中不允许访问网络，也无法看到原始仓库的测试代码。随后，这些测试将用于对交付成果进行评分。

    arXiv:2611.38050v1 Announce Type: cross  Abstract: Coding agents have progressed from writing single functions to resolving issues in real repositories and, most recently, to building entire repositories from natural-language requirements. As these repositories grow to the size of a production library, benchmarks face two challenges: specifying requirements that depend on one another, and measuring how much of a delivery works, which a whole-task verdict misses and a test pass rate can overstate. We present NL2Repo-Pro, a benchmark of 150 tasks built from real libraries with a median of 74 thousand lines of code, spanning five programming languages and 14 project types. Each task specifies a library through an overview document, which arranges its features in dependency layers, and a specification for each feature. From these documents, the agent builds the library from scratch, without network access and without seeing the original repository's tests. These tests then grade the delive
    
[^38]: 编辑引发的依赖失配：编码智能体中的传播遗漏、恢复与评估盲区

    Edit-Induced Dependency Mismatch: Propagation Omissions, Recovery, and Evaluation Blind Spots in Coding Agents

    [https://arxiv.org/abs/2611.29242](https://arxiv.org/abs/2611.29242)

    该论文揭示了编码智能体在迭代改代码时会依赖上下文中残留的过时依赖判断，导致缺陷传播并逃过基准测试评估，并通过盲测人工审计确认了此类“编辑引发的依赖失配”的真实存在、运行中的恢复现象以及现有评估体系的盲区。

    

    在迭代代码修改过程中，编码智能体可能在后续推理中继续依赖过时的依赖判断，而这些判断的文本仍固定保留在上下文中，从而导致后续推理出错，并使消费者缺陷未被原始任务评估发现，进而暴露了所测基准中的盲区。我们研究了在基准任务上收集的真实智能体执行轨迹：包括 deepseek-v4-flash 在 DeepSWE 和 SWE-bench Verified 上的运行，并以 Qwen3.8-Flash 在 FeatureBench 上的案例作为补充。聚焦于编辑引发的消费者义务，对 DeepSWE 运行结果的全语料盲测人工审计识别出了终端失配，其中包括任务范围仍存争议的诊断。在补充执行检查之后，所有保留的 DeepSWE 终端事件均获得了执行层面的支持。审计还表明，在同一运行中，轨迹内的恢复可以与终端遗漏并存。过程分析将……（原文摘要至此截断）

    arXiv:2611.29242v1 Announce Type: new  Abstract: During iterative code modification, coding agents may continue to rely in subsequent reasoning on outdated dependency judgments whose text remains fixed in the context, leading to errors in subsequent reasoning and leaving consumer defects undetected by the original task evaluations, thereby exposing blind spots in the tested benchmarks. We study actual agent execution trajectories collected on benchmark tasks: deepseek-v4-flash runs on DeepSWE and SWE-bench Verified, supplemented by Qwen3.8-Flash cases on FeatureBench. Focusing on edit-induced consumer obligations, a full-corpus blinded human audit of the DeepSWE runs identifies terminal mismatches, including diagnoses whose task scope remains disputed. Following supplementary execution checks, all retained DeepSWE terminal events have execution support. The audit also shows that recovery within a trajectory can coexist with terminal omissions in the same run. The process analysis links
    
[^39]: 注意差距：一个用于文档维护的已部署多智能体系统

    Mind the Gap: A Deployed Multi-Agent System for Documentation Maintenance

    [https://arxiv.org/abs/2611.23142](https://arxiv.org/abs/2611.23142)

    该论文提出并实际部署了一个以"TriAgent"分诊智能体为核心的多智能体系统，通过持续挖掘客服工单和代码-文档不一致等显性与隐性信号，自动检测并修复客户文档与技术实现之间的漂移。

    

    “AI革命”使科技行业的各团队能够以前所未有的速度交付软件功能。然而，当代码以比以往更快的速度演进时，面向客户的文档却常常难以跟上步伐。随着用户越来越依赖以文档作为主要交互接口的基于大语言模型（LLM）的智能体，这种文档差距的影响日益加剧：过时的信息会被传播并被当作权威信息对待。用于识别文档滞后于代码的信号其实早已大量存在，既有显性信号（例如，已解决的客服工单能够揭示文档缺失之处），也有隐性信号（例如，可通过自动化循环检测出的代码与文档之间的不一致）。我们部署了一个多智能体系统，其核心是我们称之为"TriAgent"的分诊智能体，该系统持续提取这些信号并修复文档漂移。在43天的影子模式运行中，我们的系统对499个工单进行了分诊，并发现了92个文档差距。

    arXiv:2611.23142v1 Announce Type: cross  Abstract: The "AI revolution" has enabled teams across the technology industry to deliver software features at unprecedented velocity. While code evolves faster than ever, customer-facing documentation often struggles to stay up to speed. As users increasingly rely on LLM-based agents that consume documentation as their primary interface, the impact of this documentation gap worsens: stale information propagates and is treated as authoritative. Signals for identifying where documentation has fallen behind already exist in abundance, both explicit (e.g., resolved support tickets revealing what documentation lacks) and implicit (e.g., code-documentation discrepancies detectable from automated loops). We deploy a multi-agent system, built around a triage agent we call "TriAgent," that continuously extracts these signals and repairs documentation drift. Over 43 days of shadow-mode operation, our system triaged 499 tickets and surfaced 92 gaps in the
    
[^40]: 脉冲级量子控制的设计时符合性检查

    Design-Time Conformance Checking for Pulse-Level Quantum Control

    [https://arxiv.org/abs/2610.10427](https://arxiv.org/abs/2610.10427)

    本文提出 qconform，一个基于版本化设备能力描述符、设计时运行的确定性检查器，可在实验前判定脉冲级量子控制程序能否在目标设备上实现，避免实验数据与所写程序不符。

    

    脉冲级量子控制程序是针对某一设备编写的，而该设备的限制（如果有记录的话）只记载在供应商文档和源代码中。超出这些限制的程序可能在编译时被拒绝；也可能被接受并被悄悄改动；或者编译通过却在板卡上运行失败。在后两种情况下，实验虽然运行了，但所得数据与所编写的程序并不对应。我们提出了 qconform，一个检查器：在给定设备版本化能力描述符的条件下，它可判定一个脉冲程序是否能在该设备上实现。描述符中的每条约束都引用了确立该约束的工具链观察依据。该检查器工作在设计时、离线运行、具有确定性，且不使用浮点数。它会给出判定结果、所应用的规则，以及一份覆盖率清单，明确指出其未检查的内容。我们通过针对 QICK 和 Qblox 工具链的差分测试来评估 qconform，涵盖三种 QICK 板卡配置……

    arXiv:2610.10427v1 Announce Type: cross  Abstract: A pulse-level quantum control program is written against a device whose limits are recorded, if at all, in vendor documentation and source code. A program that exceeds them can be refused at compile time. It can also be accepted and silently altered, or compile and then fail at the board. In the last two cases the experiment runs, and the data does not correspond to the program that was written. We present qconform, a checker that decides whether a pulse program is realizable on a device, given a versioned capability descriptor for that device. Every constraint in a descriptor cites the toolchain observation that established it. The checker is design-time, offline, and deterministic, and it uses no floating point. It reports a verdict, the rules it applied, and a coverage manifest that names what it did not check. We evaluate qconform by differential testing against the QICK and Qblox toolchains, on three QICK board configurations and 
    
[^41]: Zero2Repo：编程智能体能否从零开始构建代码仓库？

    Zero2Repo: Can Coding Agents Build Repositories from Scratch?

    [https://arxiv.org/abs/2609.38269](https://arxiv.org/abs/2609.38269)

    提出 Zero2Repo 基准，通过语言无关的自动化流水线将真实的开源项目转化为“从零构建完整代码仓库”的任务，并以可执行验收测试和对抗性验证来严格评估编程智能体的从零构建能力。

    

    编程智能体越来越多地被要求从零构建软件，而非修补现有软件，然而针对从零构建代码仓库的基准测试大多局限于单一语言，并且依赖人工整理的任务。我们提出了 Zero2Repo，这是一个基准测试：智能体接收一份产品需求文档、一个接口契约和一个空的工作区，必须在该项目原生生态系统中交付一个完整的代码仓库。任务由一个与语言无关的任务生成流水线产出，该流水线将真实的、版本锁定的开源项目转换为行为规范、可复现的环境和隐藏的验收测试。每个任务都通过执行来验证：源自上游项目的参考实现必须通过测试，且对抗性验证必须证明这些测试能够拒绝错误的实现。评估在生产级编程智能体上进行，智能体运行于隔离容器中，在明确提交之前无法获得验收测试。

    arXiv:2609.38269v1 Announce Type: cross  Abstract: Coding agents are increasingly asked to build software rather than patch it, yet benchmarks for from-scratch repository construction are mostly limited to a single language and depend on manually curated tasks. We introduce Zero2Repo, a benchmark in which an agent receives a product requirements document, an interface contract, and an empty workspace, and must deliver a complete repository in the project's native ecosystem. Tasks are produced by a language-agnostic authoring pipeline that converts real, version-pinned open-source projects into behavioral specifications, reproducible environments, and hidden acceptance tests. Each task is validated by execution: a reference implementation derived from the upstream project must pass, and adversarial validation must show that the tests reject incorrect implementations. Evaluation runs production coding agents in isolated containers, withholds the acceptance tests until an explicit submiss
    
[^42]: 分析与缓解编码智能体中的成本低效行为

    Analyzing and Mitigating Cost-Inefficient Behaviors in Coding Agents

    [https://arxiv.org/abs/2609.30725](https://arxiv.org/abs/2609.30725)

    该论文首次系统研究编码智能体中的成本低效行为，识别出子集化检索、相似脚本生成与测试重复执行三种行为（影响79%–98%的任务、最高占任务成本的22.75%），并评估了结构感知检索、智能体自合成技能与开发者设计技能三种缓解策略的效果。

    

    arXiv:2609.30725v1 公告类型：新 摘要：编码智能体虽然效果显著，但往往会产生高昂的货币成本。其反复出现的成本低效行为至今仍缺乏充分研究。我们首次对编码智能体中的行为性成本低效开展了研究，分析了 Claude Code 和 Mini-SWE-Agent 在 SWE-bench Verified 上四种配置下的 1,200 条运行轨迹。我们识别出三种成本低效行为：子集化检索、相似脚本生成和测试重复执行。随后，我们在留出的 SWE-bench Verified 和 Pro 任务上基于 1 万条轨迹评估了三种缓解策略：结构感知检索、智能体自合成技能以及开发者设计技能。我们的主要发现包括：(1) 这三种行为影响 79.00%–98.00% 的编码任务，最高可占任务成本的 22.75%。(2) 结构感知检索可能引入检索开销并改变智能体的任务委派方式，导致检索效率提升不一致，且成本增加最高可达……（原文摘要至此截断）

    arXiv:2609.30725v1 Announce Type: new  Abstract: Although effective, coding agents often incur substantial monetary costs. Their recurring cost-inefficient behaviors remain underexplored. We conduct the first study of behavioral cost inefficiencies in coding agents, analyzing 1,200 trajectories from Claude Code and Mini-SWE-Agent across four configurations on SWE-bench Verified. We identify three cost-inefficient behaviors: subsumed retrieval, similar script generation, and test re-execution. We then evaluate three mitigation strategies: structure-aware retrieval, agent-synthesized skills, and developer-designed skills, over 10k trajectories on held-out SWE-bench Verified and Pro tasks. Our main findings are: (1) The three behaviors affect 79.00\%--98.00\% of coding tasks and account for up to 22.75\% of task cost. (2) Structure-aware retrieval can introduce retrieval overhead and alter agent delegation, causing inconsistent improvements in retrieval efficiency and cost increases of up
    
[^43]: 通过智能体原生可复用工具原语实现LLM工具使用中的Harness工程

    Harness Engineering in LLM Tool Use via Agent-Native Reusable Tool Primitives

    [https://arxiv.org/abs/2609.01736](https://arxiv.org/abs/2609.01736)

    提出以自然语言取代API模式作为工具调用接口的“工具原语”设计，并构建包含25,519个函数的集中式仓库ToolFace供LLM在推理时动态检索工具，从而解决多步多轮推理脆弱及大规模工具目录下性能退化的问题。

    

    增强了外部工具的大型语言模型（LLM）在解决复杂现实任务方面已展现出卓越能力。然而，现有方法面临两个关键挑战：由工具输出类型和API模式不兼容导致的脆弱的多步与多轮推理，以及在大规模工具目录下的性能下降。为解决这些问题，我们提出了**工具原语**，这一设计以自然语言作为工具调用的接口，取代了僵化的基于API模式的调用方式，其中每个工具都被封装了一个LLM接口，在内部处理模式解析与执行，从而实现工具之间的自然通信，支持嵌套和多轮工具调用。基于工具原语，我们构建了**ToolFace**，一个包含25,519个函数的集中式仓库，LLM可以在推理时从中动态检索仅相关的工具，从而无需枚举原始API模式……（摘要原文在此处被截断）

    arXiv:2609.01736v1 Announce Type: cross  Abstract: Large language models (LLMs) augmented with external tools have demonstrated remarkable capability in solving complex real-world tasks. However, existing approaches suffer from two key challenges: brittle multi-step and multi-turn reasoning caused by incompatible tool output types and API schemas, and performance degradation under large tool catalogues. To address these, we introduce \textbf{Tool Primitives}, a design that replaces rigid API schema-based invocation with natural language as the interface for tool calling, where each tool is wrapped with an LLM interface that handles schema resolution and execution internally, enabling natural inter-tool communication for nested and multi-turn tool calling. Building on Tool Primitives, we host \textbf{ToolFace}, a centralized repository of 25,519 functions from which LLMs dynamically retrieve only the relevant tools at inference time, eliminating the need to enumerate raw API schemas in 
    
[^44]: 千图假说：仓库级代码推理中任务条件化关系具体化的可检验假说

    The Thousand-Graph Hypothesis: A Testable Hypothesis of Task-Conditioned Relation Materialization in Repository-Level Code Reasoning

    [https://arxiv.org/abs/2608.26602](https://arxiv.org/abs/2608.26602)

    本文提出一种仅含实体的外部接口，通过推理时的任务条件化关系具体化，在无需预构建关系图的情况下，显著提升了仓库级代码推理的成功率。

    

    大型软件仓库通常超出模型上下文限制。将仓库知识训练进模型成本高昂且容易过时，而局部检索可能遗漏分散的需求，显式关系图则增加了持续维护负担。我们提出了一种仅含实体的外部接口，在推理过程中进行任务条件化关系具体化。一个两层索引将全局路由与局部实体聚焦分离，并在DeepSeek-V4-Flash和SWE-bench Verified上进行了评估。在零预构建实体-关系边的情况下，基础、单层和两层条件分别达到92.1%、94.2%和95.6%的成功率。

    arXiv:2608.26602v1 Announce Type: cross  Abstract: Large software repositories are often beyond model context limits. Training repository knowledge into models is costly and quickly stale, while local retrieval can miss scattered requirements, and explicit relation graphs add ongoing maintenance burden. We propose an entity-only external interface with task-conditioned relation materialization during inference. A two-layer index separates global routing from local entity focus and is evaluated on DeepSeek-V4-Flash and SWE-bench Verified. The base, one-layer, and two-layer conditions achieve 92.1%, 94.2%, and 95.6% success, respectively, under zero pre-built entity-relation edges.
    
[^45]: 基于校准的多语义表示增强大语言模型代码翻译

    Enhancing LLM-Based Code Translation with Calibrated Multi-Semantic Representations

    [https://arxiv.org/abs/2606.11863](https://arxiv.org/abs/2606.11863)

    该论文提出 Multisage 框架，通过多语义增强与校准为大语言模型代码翻译提供互补且可靠的语义引导，从而缓解依赖与逻辑错误以及数据解析错误。

    

    代码翻译旨在在保持功能等价的前提下，将程序在不同编程语言之间进行转换。大语言模型（LLM）已经推动了这一任务的发展，但在跨语言场景下保持程序行为与约束仍然具有挑战性。我们的分析表明，许多失败可以归为两大错误类别：（1）依赖与逻辑错误，（2）数据解析错误。我们将这些错误定义为“可干预错误”，因为它们可以通过显式的语义引导得到潜在缓解。然而，此类高质量语义信息在真实场景中往往难以获得，由此带来两大挑战：实现互补的语义覆盖，以及确保自动构建语义的可靠性。为应对这些挑战，我们提出了 Multisage，一个面向基于大语言模型代码翻译的多语义增强与校准框架。基础语义表示解析模块提取结构……（原文摘要在此处截断）

    arXiv:2606.11863v2 Announce Type: replace  Abstract: Code translation aims to convert programs between programming languages while preserving functional equivalence. Large language models (LLMs) have advanced this task, but preserving program behavior and constraints across languages remains challenging. Our analysis shows that many failures fall into two major error categories: (1) dependency and logical errors and (2) data-parsing errors. We define these as intervenable errors because they can potentially be mitigated through explicit semantic guidance. However, such high-quality semantic information is often unavailable in real-world scenarios, raising two challenges: achieving complementary semantic coverage and ensuring the reliability of automatically constructed semantics. To address these challenges, we propose \textit{Multisage}, a multi-semantic augmentation and calibration framework for LLM-based code translation. The Base Semantic Representation Parsing Module extracts stru
    
[^46]: 面向软件工程的大语言模型结构化输出控制实证研究

    Empirical Study for Structured Output Control in LLMs for Software Engineering

    [https://arxiv.org/abs/2606.09395](https://arxiv.org/abs/2606.09395)

    本文通过对九个大语言模型约24.3万条生成结果的实证分析发现，语法/正则约束和示例提示对结构化输出准确率的影响微弱且因模型而异，而大部分失败（如BFCL基线中72.6%）源于解码之后的接口违规（如未声明参数、参数类型错误），而非解析失败。

    

    结构化输出即使能够被解析，仍可能违反接口或任务要求。我们研究了九个语言模型在Python代码生成、数据库查询、JSON（JavaScript对象表示法）生成和函数调用等任务上的表现，分析了约243,000条存储的生成结果；配对比较覆盖4,939个基准测试项。错误标签来自确定性规则而非语言模型，其与296个经人工裁定的标签的匹配准确率为88.2%。在35组比较中，有25组显示语法和正则表达式约束对准确率的影响不足一个百分点，即使在它们能减少解析器失败的情况下也是如此。在官方Berkeley函数调用排行榜（BFCL）检查器下，72.6%的基线失败发生在解码之后，这些拒绝包括未声明的参数和错误的参数类型。根据模型不同，三示例提示使BFCL准确率的变化介于+1.53到-8.79点之间。我们还测试了模板令牌匹配生成……（原文摘要在此处截断）

    arXiv:2606.09395v2 Announce Type: replace  Abstract: Structured outputs can be parseable yet violate an interface or task requirement. We examine nine language models across Python generation, database querying, JavaScript Object Notation (JSON) generation, and function calling, analysing about $243{,}000$ stored generations; matched comparisons cover $4{,}939$ benchmark items. Error labels come from deterministic rules, not from a language model. They match $296$ adjudicated human labels with $88.2\%$ accuracy. Grammar and regex constraints change accuracy by less than one percentage point in $25$ of $35$ comparisons, even where they reduce parser failures. Under the official Berkeley Function Calling Leaderboard (BFCL) checker, $72.6\%$ of baseline failures occur after decoding. These rejections include undeclared arguments and incorrect argument types. Three-shot prompting changes BFCL accuracy by $+1.53$ to $-8.79$ points, depending on the model. We also test Template Token Match G
    
[^47]: El Agente Gráfico（图形智能体）：面向科学智能体的语义执行运行时

    El Agente Gr\'afico: A Semantic Execution Runtime for Scientific Agents

    [https://arxiv.org/abs/2602.17902](https://arxiv.org/abs/2602.17902)

    该论文提出基于类型化图的语义执行运行时El Agente Gráfico，使单个任务级科学智能体在量子化学基准中以更低成本、更快速度超越多智能体架构，并可用轻量级System One模型Jev以99.6%的准确率替代LLM路由决策。

    

    基于大语言模型（LLM）构建的科学智能体需要一种一致的方式来管理跨计算与实验工具的状态。我们提出了El Agente Gráfico，一个语义执行运行时，它使用类型化图来强制执行可容许的状态转换、记录数据来源，并将模型判断置于明确的决策点上。在量子化学基准测试中，一个由LLM路由图驱动的任务级智能体比多智能体架构获得了更高的观察成功率，同时LLM API成本降低71–81%，平均执行时间缩短29–53%。与直接调用工具相比，图执行还减少了token使用量和费用。在记录的路由输入上，Jev（一个System One模型）匹配了LLM路由器99.6%的决策，且中位请求延迟和估计费用更低。案例研究展示了集成光谱学与金属有机框架（MOF）设计中的类型化状态传递、并行执行和跨会话持久化。

    arXiv:2602.17902v3 Announce Type: replace  Abstract: Scientific agents built on large language models (LLMs) need a consistent way to manage state across computational and experimental tools. We present El Agente Gr\'afico, a semantic execution runtime that uses typed graphs to enforce admissible transitions, record provenance and place model judgement at explicit decision points. In a quantum chemistry benchmark, one task-level agent with an LLM-routed graph achieved higher observed success rates than the multi-agent architecture, with 71--81% lower LLM API cost and 29--53% shorter mean execution times. Graph execution also reduced token use and fees relative to direct tool use. On recorded routing inputs, Jev, a System One model, matched 99.6% of the LLM router's decisions with lower median request latency and estimated fees. Case studies illustrated typed-state transfer, parallel execution and cross-session persistence in ensemble spectroscopy and metal-organic framework (MOF) desig
    
[^48]: 智能体自动化画布：一种结构化的智能体AI项目设计方法

    The Agentic Automation Canvas: a structured approach to agentic AI project design

    [https://arxiv.org/abs/2602.15090](https://arxiv.org/abs/2602.15090)

    该论文提出了“智能体自动化画布”（AAC）这一结构化、符合FAIR原则且机器可读的前瞻性设计规范与协作画布，从定义范围、用户期望、可行性、治理、数据敏感性和成果六个维度支持智能体AI项目的规划。

    

    arXiv:2602.15090v3 公告类型：替换。摘要：智能体AI原型正以日益加快的速度在各领域部署，然而面向其前瞻性规划的工具却相对滞后。现有的AI文档实践与指南要么是回顾性的，要么缺乏机器可读性和互操作性。我们提出了一种面向智能体系统前瞻性设计的结构化方法，包括一个符合FAIR原则的规范，以及一个便于用户与开发者协作使用的画布——智能体自动化画布。AAC规范刻画了自动化项目的六个维度：定义与范围；带有量化收益指标的用户期望；开发者可行性评估；治理的分阶段规划；数据访问与敏感性；以及成果产出。该规范以语义网兼容的元数据模式实现，包含受控词表，并映射到Schema.org和W3C DCAT等既有本体，且以隐私保……（原文摘要在此处截断）

    arXiv:2602.15090v3 Announce Type: replace  Abstract: Agentic AI prototypes are being deployed across domains with increasing speed, yet tools for their prospective planning are lagging behind. Existing AI documentation practices and guidelines are either retrospective or lack machine-readability and interoperability. We present a structured approach to the prospective design of agentic systems, including a FAIR specification and a canvas to facilitate its collaborative use by users and developers: the Agentic Automation Canvas (AAC). The AAC specification captures six dimensions of an automation project: definition and scope; user expectations with quantified benefit metrics; developer feasibility assessments; governance staging; data access and sensitivity; and outcomes. It is implemented as a semantic web-compatible metadata schema with controlled vocabulary and mappings to established ontologies such as Schema$\mathrm{.}$org and W3C DCAT, and is made accessible through a privacy-pre
    
[^49]: 基于树结构指令调优在大语言模型代码翻译中架起句法与语义的桥梁

    Bridging Syntax and Semantics in LLM-Based Code Translation via Tree-Structured Instruction Tuning

    [https://arxiv.org/abs/2510.09400](https://arxiv.org/abs/2510.09400)

    提出TITAN方法，通过树结构指令调优构建语言无关的源程序树表示并学习细粒度结构对应关系，以解决大语言模型代码翻译中的“句法混淆”问题。

    

    大语言模型（LLMs）在代码翻译中已展现出强大的性能，但仍然容易受到源语言干扰的影响。在生成目标代码的过程中，模型可能会保留源语言的语法或词汇，甚至继续生成源语言代码，我们将这种现象称为句法混淆。缓解这一问题需要在保留可迁移的程序结构的同时减少语言特定的干扰，并学习结构表示与其目标语言实现之间的精确对应关系。为应对这些挑战，我们提出了TITAN，一种面向大语言模型代码翻译的树结构指令调优方法。TITAN由三个模块组成：句法信息表示模块构建源程序的语言无关的树结构表示；细粒度并行数据集增强模块从函数级（摘要在此处截断）……

    arXiv:2510.09400v2 Announce Type: replace  Abstract: Large Language Models (LLMs) have shown strong performance in code translation but remain susceptible to source-language interference. During target-code generation, models may retain source-language syntax or lexicon, or even continue generating source-language code, a phenomenon we call syntactic confusion. Mitigating this problem requires preserving transferable program structures while reducing language-specific interference, and learning precise correspondences between structural representations and their target-language realizations. To address these challenges, we propose TITAN, a Tree-structured Instruction Tuning Approach for LLM-based code traNslation. TITAN consists of three modules. The syntactic information representation module constructs language-agnostic tree-structured representations of source programs. The fine-grained parallel dataset augmentation module builds high-confidence fine-grained correspondences from fun
    
[^50]: 将用C++编写的大型数学软件包转换为C++20模块的经验

    Experience converting a large mathematical software package written in C++ to C++20 modules

    [https://arxiv.org/abs/2506.21654](https://arxiv.org/abs/2506.21654)

    本文以广泛使用的有限元库deal.II为例，分享了将大型C++数学软件包从传统头文件接口转换为C++20模块系统的方法与实践经验。

    

    数学软件传统上以相互依赖的“软件包”形式构建。这些软件包中有相当一部分是用C++编写的，因此软件包的接口以头文件的形式描述，下游的软件包和应用程序可以通过 #include 来使用它们。C++从C语言继承了这种导出接口的方式，但这种方式笨重、不可靠且缓慢。因此，C++20引入了“模块”系统：软件包显式导出声明和代码，编译器将其以机器可读的形式存储，下游用户可以“导入”使用——这一机制与其他许多编程语言已使用数十年的方式一致。本文中，作者以广泛使用的有限元库deal.II为例，探讨了将大型数学软件包转换为模块的方法，并描述了创建基于头文件和基于模块的接口（的过程与经验）。

    arXiv:2506.21654v3 Announce Type: replace  Abstract: Mathematical software has traditionally been built in the form of "packages" that build on each other. A substantial fraction of these packages is written in C++ and, as a consequence, the interface of a package is described in the form of header files that downstream packages and applications can then #include. C++ has inherited this approach towards exporting interfaces from C, but the approach is clunky, unreliable, and slow. As a consequence, C++20 has introduced a "module" system in which packages explicitly export declarations and code that compilers then store in machine-readable form and that downstream users can "import" -- a system in line with what many other programming languages have used for decades.   Herein, I explore approaches towards conversion of large mathematical software packages to modules, using the widely-used finite element library deal.II as an example. I describe creating header- and module-based interfac
    

