# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [LLM Agents Can Beat Commercial EDA Tool from Scratch](https://arxiv.org/abs/2612.35488) | 本研究首次证明LLM智能体可以在不依赖现有EDA引擎的情况下从零开发布局布线C++工具，在五项PPA指标上全面超越OpenROAD和领先商业EDA流程，并实现零DRC/DRV违规。 |
| [^2] | [Prompt, Guide, Verify: Preventing Security Defects Through Security-Aware Developer-AI Interaction](https://arxiv.org/abs/2612.35367) | 本研究复现并扩展了先前实验，发现自由使用AI编程助手会显著降低代码安全性（不安全提交占16.8%），而通过提供安全实践与提示词指导的“安全感知”AI辅助编程可将不安全提交比例降至仅1.1%，证明对开发者进行安全引导能有效防范AI辅助编程带来的安全缺陷。 |
| [^3] | [Verification Loops in Agentic Workflows: When They Help, When They Hurt, and Where to Place Them](https://arxiv.org/abs/2612.35337) | 该论文建立了智能体工作流中验证器门控循环不损害最终准确率的理论条件，证明链式结构中局部无害检查在特定条件下即足够而一般DAG需要全局无害性保证，并给出循环放置位置、验证器质量与有限数据认证的实用判据。 |
| [^4] | [From Imagining Questions to Imagining Tools: Building Executable World Models for Simulation Question Answering](https://arxiv.org/abs/2612.35255) | 该论文提出通过“问题想象”预测工具需求、“工具想象”扩展智能体计算能力来构建可执行的世界模型，实验表明选择开发中最常被需要的工具能在所有模型与环境组合中取得最高的仿真问答准确率。 |
| [^5] | [Testing the Test Oracles of Enterprise Agents: An Execution-Grounded Audit of EnterpriseOps-Gym](https://arxiv.org/abs/2612.35219) | 该论文对EnterpriseOps-Gym基准的SQL测试判定准则进行了基于执行的审计，发现其中存在矛盾断言、可接受重复记录以及不可达的期望值等缺陷，并分析了这些缺陷对模型评分的影响。 |
| [^6] | [What Passing Tests Fail to Reveal About Automated C-to-Rust Translation](https://arxiv.org/abs/2612.35176) | 通过系统评估八个转换编译器生成的261个自动转换版本，研究发现即使通过现有测试，自动C到Rust转换仍会保留原有缺陷并引入56个新缺陷原因（含16个内存安全违规），表明仅凭测试通过无法证明转换的安全性。 |
| [^7] | [Senior SWE-bench: Evaluating Coding Agents as Senior Software Engineers](https://arxiv.org/abs/2612.35119) | 该论文提出Senior SWE-bench基准，通过“验证智能体”（为每个解决方案编写适配的验证测试）和“品味评判器”（有依据地评估代码质量）两种机制，弥补了现有基准只按“初级工程师”标准评估编程智能体的不足，实现对智能体像资深软件工程师一样的评估。 |
| [^8] | [ARBB: A Tool for Agentic Black-Box Testing of REST APIs with Metamorphic Oracles](https://arxiv.org/abs/2612.35107) | ARBB结合基于LLM的智能体与蜕变关系预言，通过小型本地模型的异步推理实现高效自主的REST API黑盒测试，并在ICSE REST League 2027竞赛中获得金奖。 |
| [^9] | [The Code-Freeze Rush in Kubernetes](https://arxiv.org/abs/2612.34971) | 该论文通过涵盖27个版本、25,579个拉取请求的因果分析揭示了Kubernetes发布截止日期引发的“代码冻结冲刺”现象，发现临近冻结最后两天可合并的拉取请求激增3至4倍，且最后一周合并的代码在发布后出现问题的可能性显著更高。 |
| [^10] | [Broken Promises: Agent Abuse in the ERC-8004 Ecosystem](https://arxiv.org/abs/2612.34920) | 本文刻画了ERC-8004智能体的生命周期模型，首次系统识别出注册身份与实际行为不符的五类智能体滥用行为，并提出AgentVet工具来检测这些问题，以保障可信的智能体发现与委托。 |
| [^11] | [BalPRM: Balanced Multi-Domain Adaptation of Process Reward Models](https://arxiv.org/abs/2612.34913) | 提出BalPRM方法，通过保留原始奖励读出层、结合数学数据回放训练低秩适配器，并采用缓和采样策略，使过程奖励模型在适应科学推理和代码验证等新领域的同时保持数学判别能力，显著提升首错定位的F1分数。 |
| [^12] | [What Are They Doing?! A Commit-Level Study of Hyperactive AI-Augmented Developers on GitHub](https://arxiv.org/abs/2612.34896) | 该论文首次对GitHub上九位超活跃AI增强开发者进行了提交级别的纵向研究，发现他们在夜间和周末高频提交代码、每日触及的仓库数量约为智能体时代前的1.7倍，且多数提交无法检测出编码智能体工具的使用痕迹。 |
| [^13] | [Engagement, Affect, and Governance Debt in Rust Request for Comments](https://arxiv.org/abs/2612.34876) | 本研究通过分析 Rust RFC 流程中的 1,469 份提案与 57,108 条评论，揭示了开源审议决策的成败规律：被接受的提案伴随更广泛、更资深的社区参与以及更少负面的讨论情绪氛围，而审议失灵则会演变为无限期搁置的“治理债务”。 |
| [^14] | [Separating Active State from Historical Output: Memory-Aware Programming Patterns for Agent-Based Economic Models](https://arxiv.org/abs/2612.34836) | 通过将有界活跃历史限制在计算依赖范围内并将活跃状态与增量归档分离，可以显著降低基于智能体的经济模型的内存占用和运行时间，同时保留完整的分析轨迹。 |
| [^15] | [RAVEN: Repository-Aware Code Review via Context Navigation and Reusable Review Knowledge](https://arxiv.org/abs/2612.34761) | RAVEN提出了一种仓库感知、评审知识增强的智能体代码评审框架，通过构建面向任务的仓库导航引导跨文件上下文探索，并复用历史评审中的可复用评审知识，从而生成更可靠的评审意见。 |
| [^16] | [Toward Reproducible Prompt Transfer in Collaborative LLM-Assisted Software Engineering](https://arxiv.org/abs/2612.34681) | 本文首次命名并系统刻画了“提示词可迁移性问题”——即提示词在不同开发者、不同时间或更新后的模型下无法可靠复现相同输出——指出这是LLM辅助开发从个人走向团队协作的关键障碍，并提出了相应的工业界研究议程。 |
| [^17] | [Hybrid Semantic Structural Retrieval for In-Context Learning in LLM-Based Software Vulnerability Detection](https://arxiv.org/abs/2612.34677) | 提出图增强上下文学习方法GA-ICL，将源代码图的控制流/数据流特征与语义嵌入相结合，通过混合检索策略提升基于LLM的软件漏洞检测效果。 |
| [^18] | [Beyond Code Generation: Evaluating LLM Agents' Software Engineering Capabilities via Board Game Digitization](https://arxiv.org/abs/2612.34655) | 该论文提出BG-100基准与BG-DIVER规则导向测试生成器，通过将100款桌游规则数字化为非可视化Python引擎并利用确定性差分重放验证实现，评估LLM编程智能体依据书面规范构建有状态软件系统的能力。 |
| [^19] | [A Generative and CI-Oriented Approach to Code Impact Analysis for Database Schema Evolution](https://arxiv.org/abs/2612.34638) | 本文提出OrionFlow，一种基于Orion模式变更操作语言、面向持续集成的生成式方法，通过模块化生成器将平台无关的模式变更操作转换为特定持久化技术的CodeQL查询，并在GitHub Actions工作流中自动执行，从而在数据库模式变更被接受之前分析其对应用程序代码的潜在影响。 |
| [^20] | [Whose Abilities, Whose Accountability?: Understanding ADHD Software Developers' Strengths, Burdens, and Steadiness in Vibe Coding](https://arxiv.org/abs/2612.34561) | 该研究通过对19名ADHD软件开发者的日记与访谈发现，氛围编程既契合其发散思维与兴趣驱动的工作方式（快速原型化、并行任务协调），也带来兴趣耗竭与缺乏停止点的负担，并指出“稳定性”——在低专注时保持进展、在疲惫前及时停止——是其跨日持续工作的关键。 |
| [^21] | [Specializing Language Models for EPANET Coding through Synthetic Data Generation and Fine-Tuning](https://arxiv.org/abs/2612.34530) | 本文提出一个两阶段框架，通过合成数据生成与针对性微调，基于开放权重语言模型构建资源高效的EPANET（供水管网建模）编程智能体，从而避免依赖专有模型带来的成本、供应商锁定和数据保密问题。 |
| [^22] | [Who Guards the Gatekeepers? Human Oversight in Open-Source Development with AI Coding Agents](https://arxiv.org/abs/2612.34508) | 该论文提出将合并冲突作为“强制事件”的纵向挖掘研究方法，系统考察AI编程智能体大规模参与开源开发后，人类守门人的监督是实质性还是名义性，包括监督工作的分配、核心守门人的持续参与、冲突处理方式及其与项目下游结果的关联。 |
| [^23] | [Source-Level Static Performance Estimation Through Assembly-Supervised Learning](https://arxiv.org/abs/2612.34470) | 提出一种汇编监督学习方法，使模型无需编译即可直接从 C 源代码预测 llvm-mca 的静态 IPC，为 AI 编程代理提供快速的性能估计信号。 |
| [^24] | [Hepha OS: Towards Generative IoT Operating Systems by Automatically Synthesizing Verified System Specifications](https://arxiv.org/abs/2612.34356) | Hepha OS是一个能从高级需求自动生成物联网操作系统缺失能力的系统，通过义务引导的机制补全和保持设计的全局规范链接两项关键技术，解决碎片化操作系统生态间的能力移植问题，并自动合成经验证的系统规范。 |
| [^25] | [AERA: Agent-Based Evaluation of Reference Architectures and Blueprints](https://arxiv.org/abs/2612.34289) | 该论文提出AERA方法，让同一个编程智能体分别在无材料、提供目标制品、提供安慰剂文档三种条件下完成相同构建任务，并通过基于制品需求的隐藏检查量化评分，从而客观且可复现地衡量参考架构与蓝图帮助独立开发者构建符合要求系统的实际贡献。 |
| [^26] | [Paradigm Bias in Code Generation: Diagnosing and Mitigating the Iterative-Recursive Asymmetry in LLMs with LRLBench](https://arxiv.org/abs/2612.34275) | 该论文提出LRLBench基准测试，揭示大语言模型在代码生成中存在迭代-递归范式不对称性——尽管模型对两种范式的理解（输出追踪）能力相当，但在约束范式生成代码时，递归等范式的pass@1表现显著落后6.9-10.1个百分点。 |
| [^27] | [OGen: Ontology-Grounded Generative UI in Enterprise Design Systems via Knowledge Graphs](https://arxiv.org/abs/2612.34248) | OGen是一个端到端框架，它将企业设计系统形式化为基于原子设计词汇的知识图谱本体，结合设备端小型语言模型在封闭候选空间内填充内容，从而以低成本确保生成的UI始终符合企业设计系统规范。 |
| [^28] | [A Dual-loop Agentic Framework for Automated Generation of Industrial FBD Programs](https://arxiv.org/abs/2612.34216) | 本文提出一种双循环智能体框架，通过内外循环结合编译器与运行时反馈，实现了无需人工干预的工业功能块图（FBD）程序自动生成。 |
| [^29] | [When Specifications Are Only Partially Formalized: Towards Reliable Clinical Reasoning](https://arxiv.org/abs/2612.34198) | 本文提出GEVHarness框架，通过将临床指南划分为可机器检查的结构部分与需要语义判断的部分，在规范仅被部分形式化的情况下实现可靠的临床推理。 |
| [^30] | [SpanBench: When Does Bidirectional Generation Help? Masked Diffusion for Multi-Span Infilling and Local Editing](https://arxiv.org/abs/2612.34167) | 该论文提出针对 Python 程序和英文文本的诊断基准 SpanBench，比较掩码扩散模型 Dream-Coder 与其自回归初始化模型 Qwen2.5-Coder 7B 在多标识符填充任务上的表现，发现在每个缺口仅分配一个掩码 token 时 Dream-Coder 首次尝试即可解决全部 29 个任务，显著优于自回归模型。 |
| [^31] | [GRACE-Bench: Can Coding Agents Make Game Systems Work Together?](https://arxiv.org/abs/2612.34164) | 该论文提出GRACE-Bench基准，通过60个Godot 2D游戏扩展与修复任务及1,268个分层可执行检查，评估编码智能体完成需要多个游戏系统跨模块协同的完整开发需求的能力，发现最强模型仅能解决70%的任务。 |
| [^32] | [Runtime Test Adequacy for ML-Enabled Systems in Test-Based Behavior Vector Spaces](https://arxiv.org/abs/2612.34104) | 本文提出基于隐状态构建的测试行为向量空间（HBVS），可将系统运行窗口实时判定为未测试、测试通过、测试混合或测试失败，从而实现对机器学习使能系统运行时测试充分性的动态评估，其中被判定为测试通过的窗口失败率仅为0.24%，远低于5.34%的基准失败率。 |
| [^33] | [Thinking More, Fixing Less? Experiences from Using SocratesLLM in SE Education](https://arxiv.org/abs/2612.34103) | 本研究提出了一个基于苏格拉底式提问法的LLM教学框架SocratesLLM，用于软件工程教育中的代码解释与调试，实验表明该方法能促进学生主动推理和批判性思维，尽管相比直接给答案的方式更耗时且可能令人沮丧。 |
| [^34] | [Do LLMs and Coding Agents Know What to Ignore? An Empirical Study of Restricted and Outdated Information](https://arxiv.org/abs/2612.34047) | 该论文通过两项实证研究首次系统揭示了大语言模型和编码智能体在明知受限或过时的情况下，仍会受到提示中禁止使用的测试用例及环境中过时测试工件的影响，暴露出上下文利用与对齐约束之间的矛盾。 |
| [^35] | [How Fast Do DNS Filters Block Fresh Phishing? A Pre-registered Three-Vantage Re-measurement of Quad9, Cloudflare 1.1.1.2 and Public Blocklists](https://arxiv.org/abs/2612.34034) | 该论文通过预注册的、从三个地理位置出发并按小时检查的三视角重新测量，比较了Quad9、Cloudflare 1.1.1.2与本地公共封锁列表对新鲜钓鱼域名的拦截速度与效果，并修正了此前试点研究中低估通配符列表、每日仅更新一次以及将离线域名计入统计的方法缺陷。 |
| [^36] | [EmoSafe: Specification-Driven Automated Testing of Socio-Emotional Safety in Embodied Agents](https://arxiv.org/abs/2612.33970) | 提出EmoSafe框架，将基于文献并经人类确认的社会情感安全要求形式化为包含适用性条件、行为-时序约束和证据充分性的显式规范，实现对具身智能体社会情感安全的轨迹级自动化测试。 |
| [^37] | [Characterizing Human-Agent Dynamics in Agent-authored Pull Requests](https://arxiv.org/abs/2612.33959) | 该论文提出将智能体创建的拉取请求作为完整工作流而非单一合并或关闭结果来研究，从GitHub公开时间线重建了32.5万余个PR的进入、反馈、反馈-响应循环和整合四个阶段，揭示了其中仅有10.5%获得审查相关反馈的人机协作动态。 |
| [^38] | [ProgramBench Pro: Can Coding Agents Rebuild Real-World GUI Applications?](https://arxiv.org/abs/2612.33947) | ProgramBench Pro 是一个新基准，通过让编程智能体在黑盒探索、无源码和无隐藏测试的条件下，于八小时内独立重建涵盖五大类别的 37 个真实世界 GUI 应用，并以情景式评估同时检验前端行为与后端状态，填补了现有基准的空白。 |
| [^39] | [KiroLean: Lean-Checked Contracts for Context, Memory, and Tool Use in Agent Harnesses](https://arxiv.org/abs/2612.33911) | KiroLean提出了一种让编码智能体构建可执行Lean形式化模型的工作流，通过形式化证明、差分测试和反例重放，成功暴露并修复了智能体框架在上下文管理、并发执行和工具使用方面的正确性缺陷。 |
| [^40] | [Taps Are Not Tasks: AI-Phone Agents Need Intent-Bound Authorization](https://arxiv.org/abs/2612.33814) | 本立场论文指出，在AI手机代理中执行用户批准的点击操作不等于执行用户批准的任务，由于手机打破了类型化工具接口、稳定对象标识和单一运行时等既有授权设计的假设，因此必须实现与用户意图绑定的执行时授权。 |
| [^41] | [SubmodTSO: Effective Blackbox Test Suite Optimization using Submodular Objectives](https://arxiv.org/abs/2612.33797) | 该论文提出SubmodTSO统一框架，首次将测试套件最小化和测试用例优先级排序同时建模为单调次模函数最大化问题，为黑盒回归测试优化提供了具有理论保证且结果可复现的有效解决方案。 |
| [^42] | [Executed Feedback, Verified Fidelity, and Retained Lessons: Evaluating Agentic Translation of GEOS Dynamical-Core Routines from Fortran to JAX with ATOM-Translate](https://arxiv.org/abs/2612.33732) | 该论文提出 NASA ATOM 项目中的 ATOM-Translate 框架，证明使用数值修复的单一智能体仅需 9 次推理调用即可达到专家团队的全部验收标准，且性能剖析指导的 xppm/yppm 例程 JAX 翻译在较大 CPU 分块上实现了至少 1.526 倍加速。 |
| [^43] | [Diluted, Not Removed: How System Limits Slow Down AI Coding Agents](https://arxiv.org/abs/2612.33685) | 通过在云虚拟机上运行2,199次Claude Code的大规模实验，本研究发现系统资源限制对AI编程智能体的性能影响呈现平滑上升、突然断崖或崩溃三种形态，且受Amdahl定律支配的模型等待时间会稀释资源限制带来的性能成本，使得用户感知的延迟增加远小于机器端工作时间的增加。 |
| [^44] | [ConC\'on -- Concolic Consistency Analysis under Uncertainty](https://arxiv.org/abs/2612.33683) | 本文提出ConC'on方法，通过以concolic方式执行未经修改的一致性保持规则（CPR）和评估器，并将不确定属性作为符号输入，从而无需枚举、采样或重述模型关系，即可自动确定多学科模型间一致性约束在哪些不确定属性取值方案下成立。 |
| [^45] | [Hidden Positives: Why Code Retrieval Benchmarks Underestimate Model Quality](https://arxiv.org/abs/2612.33656) | 该论文揭示了代码检索基准普遍将有效的替代实现错误地当作负样本，从而系统性低估模型质量，并提出统一的LLM评判重标注协议以及迄今最大的语义整理代码搜索数据集MegaCode（含1.93亿正样本对）。 |
| [^46] | [Beyond Verified Code: Residual Proof Admission for Agentic Engineering](https://arxiv.org/abs/2612.33645) | 论文提出剩余证明准入（RPA）框架，通过范围对齐的条件证书显式报告已通过验证器检验的证明仍未能排除的禁止结果，并系统刻画证书撤回下的充分性损失与最小撤回割集，从而弥补“通过验证不等于满足需求”的缺口。 |
| [^47] | [LLM-Guided Factor Evolution via Fertility-Aware Selection and Structured Program Variation](https://arxiv.org/abs/2612.33636) | 本文针对LLM因子演化中父代选择忽略谱系停滞、单一实现提议需枚举备选方案两大局限，提出生育力感知谱系选择与联合VariantTree搜索，将演化资源导向后代仍在改进的父代并由优化器联合求解代码变体与数值参数，在40个种子因子上显著提升平均最优IC得分。 |
| [^48] | [The Reliability of Test-Execution Feedback from LLM-Generated Tests in Code Refinement](https://arxiv.org/abs/2612.33596) | 该论文通过大规模实证研究发现，在LLM驱动的代码精炼中，LLM生成测试的“通过”反馈大多可靠，而“失败”反馈在所有模型条件和测试类型下大多不可靠，因为生成的测试本身可能有误。 |
| [^49] | [Remembering Who to Trust: A Human-in-the-Loop File Access Approval System with an Adaptive Trust Model for Linux](https://arxiv.org/abs/2612.33557) | 本文提出了一种面向Linux的人在回路文件访问审批系统，其自适应信任模型让管理员对敏感文件访问的反复批准或拒绝能够动态调整信任度，并逐步赢得自动批准或自动拒绝的时间窗口。 |
| [^50] | [Change Impact Analysis for Machine Learning Models at Scale](https://arxiv.org/abs/2612.33523) | 该论文提出了一个面向机器学习模型的变更影响分析框架，能够识别并区分评估配置因素与模型本身的变更，从而解决测量差异的归因问题。 |
| [^51] | [Harness Transferability in LLM Agents: What Transfers, Across What, and How Should We Measure It?](https://arxiv.org/abs/2612.33451) | 该论文系统梳理了35项研究中LLM智能体外围框架的可迁移性证据，发现完整迁移的框架在新模型上可带来显著收益，而针对目标模型适配过的框架通常表现最佳，并指出现有研究在隔离组件贡献与选择基线方面的报告缺陷。 |
| [^52] | [W3B: Recreating Legacy Enterprise Software to Benchmark Web Agents](https://arxiv.org/abs/2612.33378) | 该论文提出W3B基准，通过结合进化式环境生成与反向任务合成技术，以较低的人力成本重建了模拟遗留企业软件的六个合成环境和165个可程序化验证的任务，并揭示了专有模型与开放权重模型之间高达34.6个百分点的任务成功率差距。 |
| [^53] | [Same Stale Fact, Different Carrier: Where Outdated Repository Context Misleads Coding Agents](https://arxiv.org/abs/2612.33355) | 该研究通过 1,608 次受控实验，将同一句过时信息置于仓库的四种文本载体（AGENTS.md、README、文档字符串、行内注释）中进行对比，发现 AGENTS.md 中的过时信息比行内注释更容易在较强模型中引发可检测到的过时影响，但“过时值更常从 AGENTS.md 进入最终补丁”这一主要假设未获统计显著支持。 |
| [^54] | [Same Code, Different Behavior: A Controlled Mutation Study of Code--Documentation Inconsistency in Coding Agents](https://arxiv.org/abs/2612.33345) | 本文提出首个基于真实历史不一致性的受控变异框架 FABI，通过对代码与文档进行系统性变异，揭示了代码-文档不一致对 SWE-Agent、Codex、OpenCode 等编码智能体长时程执行行为和失败机制的显著影响，且其影响远超任务成败本身。 |
| [^55] | [Defending LLM Agents That Write to Industrial Controllers](https://arxiv.org/abs/2612.33286) | 在语言模型监督器之前加入确定性的过程限制检查和输入来源追踪的分层防御，可将工业控制场景下LLM智能体执行注入攻击的成功率从74.5%降至10.9%，且该防御对自适应攻击和更换监督器模型均保持鲁棒。 |
| [^56] | [Automated Regulatory Compliance Verification for Software and AI Systems: A Reference Architecture, Taxonomy, and Systematic Literature Review](https://arxiv.org/abs/2612.33191) | 该论文通过系统回顾185项研究，为软件与AI系统的自动化法规合规验证建立了概念基础、参考架构和分类体系，并指出学术原型与工业落地之间仍存在显著差距。 |
| [^57] | [Reasoning about Human Behaviour in Robotic Systems](https://arxiv.org/abs/2612.33186) | 本文通过文献研究和14位行业专业人士的访谈，提出以UML时序图为基础、便于工业界采用的符号表示法，用于人机交互机器人系统的设计与验证。 |
| [^58] | [VeriBRT: Plan-Guided, Evidence-Based Automated Bug Reproduction](https://arxiv.org/abs/2612.33162) | VeriBRT提出了一种基于LLM的缺陷复现框架，通过将问题报告行为表示为持久的双轴计划并基于证据可靠性进行验证，解决了现有顺序生成方法中行为信息无法持续引导推理、有效测试可能被误弃的问题。 |
| [^59] | [QFEA-Bench: Benchmarking LLM-Based Agents on Repo-Level Quantum Feature Implementation](https://arxiv.org/abs/2612.33073) | 该论文提出了首个仓库级量子功能实现基准QFEA-Bench，其核心创新是引入跨组件量子语义保持这一评估维度，并发现当前大语言模型智能体的解决率随补丁规模增大和量子领域推理依赖增强而显著下降。 |
| [^60] | [Choose Your Moment: Selective Evolution of LLM Agents via Latent Reasoning Dynamics](https://arxiv.org/abs/2612.33056) | 提出了Latch框架，利用潜在推理动态来判断模型参数更新何时真正有价值，从而让LLM智能体以更低的成本和更少的干扰实现选择性的自我进化。 |
| [^61] | [From Failures to Evolution: Behavioral Rubrics for Self-Evolving Agent Harnesses](https://arxiv.org/abs/2612.33053) | 该论文提出基于量规引导的框架进化方法（RHE），通过行为量规作为与具体实现无关的中间接口，从执行失败证据中提炼期望行为、适用场景与边界约束，从而指导智能体框架的自动化进化并实现递归自我改进。 |
| [^62] | [CryptoCTBench: Can LLMs Write Correct, Constant-Time Cryptography? Evidence from ML-KEM and Ascon](https://arxiv.org/abs/2612.33042) | 该论文提出 CryptoCTBench 基准，对 13 个大语言模型生成的 ML-KEM 与 Ascon 密码实现进行系统评估，发现旗舰模型大多能写出通过标准测试的正确代码，但这些正确代码往往并非恒定时间安全，存在侧信道泄露风险。 |
| [^63] | [From Developer Intent to Verified File Systems via Joint Code-and-Proof Generation](https://arxiv.org/abs/2612.32969) | 本文提出“生成式经验证系统”这一新方法，从捕捉开发者意图的高层规范出发，联合生成系统实现与形式化规范（及证明），从而大幅降低构建形式化验证文件系统的人工成本与反复修改负担。 |
| [^64] | [Traceback to the Future: What Logs Add to LLM-Based Root-Cause Localization](https://arxiv.org/abs/2612.32895) | 该论文构建了LogLoc-Apache基准，发现具备源码树搜索能力的只读编码智能体在基于大语言模型的根因定位中最为准确，而故障报告中的日志行几乎不带来额外的定位准确性。 |
| [^65] | [Not All Pixels Cost the Same: Vision Encoder Type Governs the Text-vs-Image Trade-off in Coding Tasks](https://arxiv.org/abs/2612.32792) | 该论文通过对照实验揭示，视觉编码器的分词策略（固定长度与可变长度）决定了将代码渲染为图像输入 VLM 时与文本输入之间的成本-性能权衡，其中固定长度编码器仅需约四分之一的 token 即可完成图像表示。 |
| [^66] | [Varia: Multi-Dimensional and Pass-Targeted Differential Testing of Machine Learning Compilers](https://arxiv.org/abs/2612.32772) | Varia是一种针对XLA机器学习编译器的白盒差分测试方法，通过生成并组合满足编译Pass触发条件的StableHLO程序片段，在多后端上执行差分检查以发现编译器变换中的错误。 |
| [^67] | [Beyond Scripts: Reproducing Deep Learning Bugs by Reconstructing their Execution Contexts](https://arxiv.org/abs/2612.32749) | 该论文提出了ReCon，一种通过多智能体协作重构执行上下文（包括环境、资源和确定性控制）来自动化复现深度学习缺陷的新型方法。 |
| [^68] | [AutoRDO: Agentic Rate-Distortion Optimization for ViT Feature Coding](https://arxiv.org/abs/2612.32712) | AutoRDO是首个用于中间特征编解码器开发的智能体研究平台，通过将编解码器开发形式化为终端任务并提供文献检索工具与率失真反馈，使智能体能够在有限研究预算内自主开发并优化特征编解码器，其性能在105次比较中的66次超越现有最先进基线。 |
| [^69] | [An Anatomy of Agent-Specific Bugs in LLM-Based Multi-Agent Systems](https://arxiv.org/abs/2612.32710) | 本文对六个广泛使用的智能体框架中的303个已修复智能体特异性缺陷，按根本原因、生命周期起源和表现形式三个维度进行标注分析，发现编排代码中的控制与数据逻辑错误是最大根因，多智能体协作特有的缺陷（错误交接与共享上下文丢失）构成独立类别，且缺陷的起源位置与其表现形式相关。 |
| [^70] | [Inference State Shapes Future Execution: A Shared, Foreground-Aware Model Service for Personal Devices](https://arxiv.org/abs/2612.32702) | 提出了面向个人设备的共享模型服务 Encore，它通过量化保留每个会话推理状态所能节省的预填充与图像编码时间以及所能减少的对前台应用的干扰，智能决定哪些状态值得保留，从而显著加快未来的请求执行并降低对前台的影响。 |
| [^71] | [Same Answer, Different Path: Tolerance-Free, Single-Device Oracles for Silent Data Corruption on AI Accelerators](https://arxiv.org/abs/2612.32694) | 该论文提出一种无需容差即可在单台设备上检测AI加速器静默数据损坏的方法，其核心是使用“合格精确变换”（如置换/复制行、移动指数）改变计算路径，但在健康硬件上保证输出每一位都不变，从而使设备自身成为判定基准。 |
| [^72] | [Auditable Adaptation of Foundation Models for Trustworthy Web Assistants](https://arxiv.org/abs/2612.32667) | 提出了一个四阶段更新门控框架，在基础模型持续演进过程中检测、修复并评估隐私遗忘与公平性方面的失效，以保障网络助手的可信性。 |
| [^73] | [IRCOMPASS: LLVM Pass Optimization through Hierarchical Agents and IR Reanalysis](https://arxiv.org/abs/2612.32574) | IRCompass是一个基于通用大语言模型的分层多智能体框架，通过结合编译器分析结果、Pass知识库以及对变换后IR的迭代重分析，无需任务特定训练即可自动合成LLVM优化Pass流水线。 |
| [^74] | [How Software Will Get So Reliable With Proof](https://arxiv.org/abs/2612.32531) | 本文论证了程序证明与测试互补可大幅提升软件可靠性，并以FastLZ压缩工具为例，通过可证明的深度参数优化（构建了5840亿参数设置的已证明空间并获得4.2%额外压缩）和证明保持切片（删除39%仅影响性能的代码），展示了形式化证明对软件工程技术的变革性影响。 |
| [^75] | [DiVaST: Distilling a Small Transformer for Joint Vulnerability and SATD Detection](https://arxiv.org/abs/2612.32528) | DiVaST通过层选择、逐标签温度缩放蒸馏以及保留长函数末尾的截断策略，将CodeBERTa-small教师模型蒸馏为高效的三层学生模型，实现了漏洞与SATD的联合检测，以一半计算量保持99.4%的教师性能。 |
| [^76] | [SERSEM++: Block-Aware Membership Inference in Code Language Models](https://arxiv.org/abs/2612.32520) | SERSEM++是一种白盒成员推断方法，通过结合代码语言模型的整文件表示与经注意力机制聚合的块级表示，同时捕捉全局和局部成员信号，从而更准确地判断源文件是否参与了模型训练。 |
| [^77] | [Repairing Grammars for Parsing and Producing](https://arxiv.org/abs/2612.32514) | 该论文提出了一种自动化文法修复方法，将文法在“解析输入”与“生成系统可接受的输入”双重角色上的违背视为文法缺陷，并通过先放宽、后收紧的两阶段技术自动修复文法。 |
| [^78] | [When AI Writes the Code: Rethinking the Software Engineering Curriculum](https://arxiv.org/abs/2612.32431) | 本文通过系统性文献综述识别出十四项AI辅助软件开发所需的核心能力（其中十二项属于人类监督形式），并指出SWEBOK v4和CS2023等现有课程体系均未涵盖这些AI特定能力，为软件工程课程改革提供了证据支持。 |
| [^79] | [Runtime Intervention for Reliable Coding Agents](https://arxiv.org/abs/2612.32257) | 提出引入专门的子代理在运行时监控、诊断并修复编码代理执行过程中的缺陷，既提升任务解决能力，又保证轨迹数据与单代理训练的兼容性。 |
| [^80] | [The Road to Merge: Factors and Early Predictors of Acceptance for Agent-Authored Pull Requests](https://arxiv.org/abs/2612.32253) | 该论文分析了 65,745 个由智能体编写的拉取请求，利用提交时可获得的 PR、贡献者、仓库及语义特征构建了 LightGBM 模型（AUC 达 0.84）来预测拉取请求能否被合并，并揭示了模型在未见过的编码智能体等场景下泛化能力的局限。 |
| [^81] | [The Agent Operating System (AOS): Layer Definitions and Control Plane Specification](https://arxiv.org/abs/2612.32076) | 该论文提出了智能体操作系统（AOS）的四层参考架构规范，明确了控制平面、运行时平面、系统服务平面与基础设施平面之间的稳定边界，并完整定义了第1层控制平面的功能契约。 |
| [^82] | [DefectPFN: Prior-Fitted Contextual Learning for Heterogeneous Software Defect Prediction](https://arxiv.org/abs/2612.32068) | 本文提出DefectPFN，一个面向异构软件缺陷预测的先验拟合跨项目学习框架，在目标项目完全无标签的情况下，通过合成源-目标任务训练，结合语义指标编码、兼容性源选择、回退表示与交叉注意力机制，性能超越了使用目标标签的随机森林、XGBoost和TabPFN等监督模型。 |
| [^83] | [The Verification-Stopping Asymmetry in Long-Horizon Coding Agents: A Longitudinal Single-Practitioner Multi-Agent Field Study and Controlled Multi-Repository Agent Ablation](https://arxiv.org/abs/2612.31933) | 该研究通过15个月的实地追踪与210次受控多仓库实验，揭示了编码智能体的“验证-停止不对称性”——框架自动反馈局部执行错误却在模型声称完成任务时停止验证——这是导致长期维护中代码漂移、大量未提交代码与伪断言等质量退化的关键机制。 |
| [^84] | [Method-Level Bug Prediction: How Far Are We?](https://arxiv.org/abs/2612.31929) | 该论文在100个开源Java项目上通过统一的流水线大规模重新审视方法级缺陷预测，利用基于LLM的标签清洗、源代码嵌入增强特征以及Inception与Evolution两种真实评估场景，实现了统计显著的性能提升（MCC从0.13提高到0.16）。 |
| [^85] | [Does One Model Rule Them All? Energy vs. Quality in Image Generation Models](https://arxiv.org/abs/2612.31924) | 该论文通过对三个家族五种图像生成模型进行受控能耗实验，发现能耗主要由网络架构决定、参数量和FLOPs等代理指标无法可靠反映真实能耗，并提出以“每焦耳质量”作为衡量能耗与质量权衡的指标。 |
| [^86] | [ClickGuard: Dynamic Detection of Click Manipulation Risks in WebXR Applications](https://arxiv.org/abs/2612.31892) | ClickGuard是一种针对A-Frame WebXR应用的动态分析方法，通过结合事件驱动探索、运行时证据模型和四条证据规则，检测呈现目标与实际接收交互对象不一致所导致的点击操纵风险，在521个变异应用基准上达到97.26%精确率和98.52%召回率。 |
| [^87] | [Watch this Space: Benchmarking Security Tools for AI Model Integration](https://arxiv.org/abs/2612.31881) | 该论文构建了首个针对AI模型集成应用（“空间”）的安全基准测试，在涵盖96个CVE、40个加载库和13种模型格式的空间上系统评估了11个安全工具检测漏洞可利用性的实际效果。 |
| [^88] | [Loud Alarms, Missed Bugs: How Expert Personas and Prompt Framing Skew LLM Vulnerability Detection](https://arxiv.org/abs/2612.31867) | 该论文揭示了提示词框架（如专家角色设定）主要影响LLM代码审查器的警报倾向而非真实缺陷识别能力，且判定级别评分会奖励漏掉实际缺陷的警报，因此呼吁评估中披露提示词并区分警报倾向与缺陷识别两个维度。 |
| [^89] | [Do Learned Correctness Evaluators Improve Cross-Generator Code Selection?](https://arxiv.org/abs/2612.31789) | 该论文在 6,843 个 Python 程序上系统评估了六种学习型正确性评估器和 27 种 LLM 评判配置在跨生成器代码方案选择中的表现，发现尽管多数方法能超越简单基线，但没有一种能超过结合“生成器成功率先验”与“正确性预测”两种信号所达到的 74.8% 选择准确率。 |
| [^90] | [Tone and Toxicity: Unveiling Affective Dynamics Around AI Pull Requests](https://arxiv.org/abs/2612.31770) | 本研究通过对6,673个热门GitHub仓库中269,170个AI代理创建的PR的650,638条评论进行毒性与情感双重分析，首次大规模揭示了人类开发者对AI编程代理工作从赞扬到恶语攻击的情感反应动态。 |
| [^91] | [Browser-Based Evaluation Can Overstate Gains in Web App Generation](https://arxiv.org/abs/2612.31761) | 浏览器执行器中的评估偏差会严重夸大强化学习在网页应用生成上的收益，修正执行器错误并用独立执行器与确定性测试验证后发现实际收益并不显著，且可以在训练前通过带已知缺陷的应用来提前检测这种偏差。 |
| [^92] | [NusaStack: An Open Zero-PyTorch Sovereign Indonesian AI Suite and NusaBench 1.0 Zero-Leakage Benchmarks](https://arxiv.org/abs/2612.31735) | 该论文提出了NusaStack v2.4——一个包含15个模型、不依赖PyTorch的开放权重印尼主权AI套件（涵盖文档OCR、语音识别与合成、隐私合规护栏及八种地方方言处理），并配套发布NusaBench 1.0零泄漏基准，系统性解决了以英语为中心的现成模型栈在印尼语生产环境中的失效问题。 |
| [^93] | [Can NVIDIA Alpamayo2-Edge-Robotics Replace Nav2? Lessons from Testing a Vision-Language-Action Model for Indoor Navigation](https://arxiv.org/abs/2612.31680) | 本文通过540次闭环仿真，在Unitree G1人形和Go2四足两种机器人上实证比较了零样本NVIDIA Alpamayo 2 VLA模型（含LiDAR安全防护版本）与模块化ROS 2 Nav2基线在室内导航中的表现，填补了对VLA导航能力进行独立闭环评估的空白。 |
| [^94] | [Verifying Resource Leak Freedom in Collections of Resources](https://arxiv.org/abs/2612.31663) | 提出了一种模块化静态分析方法，通过集体义务抽象和资源集合的精确所有权等思想，验证实际 Java 程序中存储于可变集合（如列表、集合）中的资源不存在泄漏，且无需更改编程模型。 |
| [^95] | [Mitigating Non-Determinism in LLM-Based Judges through Ensembling](https://arxiv.org/abs/2612.31630) | 该论文提出通过集成多个大语言模型评审器（对比平均法、多数投票和严格一致三种聚合策略），有效缓解了单个LLM评审器因非确定性行为导致的漏检缺陷和误报问题，提升了自动化评审的可信度。 |
| [^96] | [The Lord of the Logs: Does the Choice of Logging Library Affect Energy Consumption in Python?](https://arxiv.org/abs/2612.31623) | 本研究首次使用硬件功率计在5,290次运行中测量并比较了七个Python日志库的能耗，发现Picologging在高频日志记录下能耗约为标准库的一半，而Aiologger约为其八倍。 |
| [^97] | [ORDERSEAL: Verifying Cross-Version Reduction-Order Equivalence in Collective Communication Libraries](https://arxiv.org/abs/2612.31468) | ORDERSEAL 无需重新训练或修改 NCCL 构建即可验证集合通信库跨版本升级后的归约顺序位级等价性，其核心思路是封存编译器语义并通过影子状态互模拟在启动前重放元数据轨迹来离线证明等价性。 |
| [^98] | [Getting It Done or Learning to Do It? How Programming Students Navigate Generative AI](https://arxiv.org/abs/2612.31456) | 对两所大学96名学生的混合方法调查发现，86%的编程学生频繁使用生成式AI但仅12%获得教师的频繁鼓励，揭示了课程设计需在利用AI辅助与培养学生独立理解能力之间寻求平衡的核心矛盾。 |
| [^99] | [Interactive Translation Validation for Real-World Systems](https://arxiv.org/abs/2612.31446) | 本文提出交互式翻译验证（ITV），将翻译验证从一次性 SMT 求解转化为可检验的证明搜索，其自动证明器 revive 借助编译器自身变换与分析作为提示，能够高效验证 LLVM -O3 中端优化的正确性。 |
| [^100] | [looktap: A Compact Text Interface for LLM Agents to See and Operate Mobile Apps](https://arxiv.org/abs/2612.31436) | looktap是一个开源命令行工具，让AI编程智能体能以约1KB文本形式查看和操作iOS/Android应用界面，并在单次调用中同时完成读取与操作，比现有移动自动化工具更轻量高效。 |
| [^101] | [Empirical Evaluation of the Elephant--Goldfish Interaction Model in Undergraduate Agentic Software Engineering](https://arxiv.org/abs/2612.31409) | 一项AI主导的实证研究基于密歇根大学软件工程课程107份学生报告，发现“大象-金鱼”智能体交互工作流中的对抗性“金鱼”步骤最受学生欢迎且被认为最有价值，而代码与规格分离的基本理念几乎对所有学生都行之有效。 |
| [^102] | [PortBench: Measuring the Gap Between Correctness and Speed in CPU-to-GPU Code Generation](https://arxiv.org/abs/2612.31395) | PortBench是一个包含258个CPU到GPU移植任务的GPU代码效率基准，揭示了现有模型虽然代码正确率高达96.5%，但生成的GPU代码运行效率普遍不足，仅在38.4%的任务上达到相对参考实现10倍的速度提升，并识别出模拟、物理、地球科学和数据系统等领域的关键效率差距。 |
| [^103] | [TwinEnv-Bench: Beyond Greenhouse Sandboxes via Counterfactual Evaluation of Reactive and Proactive Environment Adaptation in Software Agents](https://arxiv.org/abs/2612.28863) | 提出反事实基准TwinEnv-Bench，通过基线与单变量变化的成对Linux沙箱评估软件智能体的环境适应能力，揭示前沿模型99.0%的基线能力在环境变化下崩塌至48.3%，暴露了训练与推理环境错配的严重隐患。 |
| [^104] | [MDOBench: A Coding Benchmark for Multidisciplinary Design Optimization](https://arxiv.org/abs/2612.27619) | 该论文提出了MDOBench，这是首个包含66个多学科设计优化问题的编程基准测试，用于评估大语言模型实现和求解中等至高维MDO问题的能力。 |
| [^105] | [Solving Tasks or Building Spaghetti Repositories? SpaghettiCodeBench: Benchmarking Repository Maintainability Beyond Task Completion](https://arxiv.org/abs/2612.25624) | 提出 SpaghettiCodeBench 两阶段基准测试，将从零构建代码库与独立维护任务解耦，通过维护成功率（Future Pass@20）和 token 成本（Token Tax）衡量下游可维护性，发现各模型构建的代码库可维护性显著低于干净的参考代码库。 |
| [^106] | [Reasoning Length, Calculation Errors and Condition Dilution on WindBench](https://arxiv.org/abs/2612.24519) | WindBench是首个针对风能多步数值计算的闭卷基准测试，包含1000个可独立验证的计算题，评估显示模型准确率随给定数值条件数量增加而普遍下降，揭示了LLM在长推理过程中的“条件稀释”现象。 |
| [^107] | [Object-Grounded Evidence Access for LLM-Based Microservice Diagnosis](https://arxiv.org/abs/2612.24256) | 通过让LLM诊断智能体跨遥测源追踪运行时对象（MModel），相比直接查询平均减少53.5%的工具调用和51.4%的token消耗，并能更快速、更准确地诊断微服务故障。 |
| [^108] | [BigRabbit: Concurrent Local MoE Serving with Dynamic Right-Sized Batching](https://arxiv.org/abs/2612.22935) | BigRabbit 通过一个可证明存在唯一最优批次大小的性能模型和在线学习器，动态追踪消费级 GPU 上卸载式 MoE 服务中的最优批次大小，相比串行执行和数据中心式连续批处理，解码吞吐量最高分别提升 6.35 倍和 1.86 倍。 |
| [^109] | [An Empirical Evaluation of CWE-Specific Experts for Line-Level Vulnerability Localization](https://arxiv.org/abs/2612.19705) | 本文通过实证比较两种基于CWE类别训练专家的混合专家架构（MoE-Exclude与MoE-OneHot）和单一模型，评估混合专家架构能否改善易受攻击函数内部的行级漏洞定位。 |
| [^110] | [BorrowSanitizer](https://arxiv.org/abs/2612.19480) | 本文提出基于 LLVM 原生插桩的 Rust 违规检测工具 BorrowSanitizer（BSan），可高效检测 Tree Borrows 违规，比解释器 Miri 快 5.6 倍且内存占用减少 74%，解决了现有多语言遗留系统测试的瓶颈。 |
| [^111] | [Is the Source Code There, and Does It Run? Availability and Reproducibility in Robotics](https://arxiv.org/abs/2612.13548) | 该研究首次在全领域尺度上量化了机器人学的代码可用性问题，筛查了2015-2026年ICRA、IROS两大会议及三本IEEE期刊共44,478篇论文，发现仅7.8%的论文声明代码可用（会议比例从约1%升至约20%，期刊明显滞后），并为其中92%的论文成功定位了代码仓库链接。 |
| [^112] | [SA-UML: Modeling Integrated Security Architectures in UML](https://arxiv.org/abs/2611.39270) | 本文提出SA-UML这一UML扩展，通过构造型、标记值和约束将安全架构描述直接集成到整体软件架构描述中，案例研究与用户研究表明该方法可减少冗余与同步问题，且理解时间更短、实用性获得认可。 |
| [^113] | [SCOPE-DT: Dependency-Aware Authority Containment and Recovery for Agentic Digital Twins](https://arxiv.org/abs/2611.38064) | SCOPE-DT框架通过集成依赖感知遏制、基于纪元的执行许可和特定事件恢复义务，在智能体数字孪生中实现了依赖故障下的精细权限控制，将不安全执行率降至1%以下，同时保持了96%以上未受影响安全提案的完成率。 |
| [^114] | [NL2Repo-Pro: Benchmarking Multilingual Production-Scale Library Development Feature by Feature](https://arxiv.org/abs/2611.38050) | NL2Repo-Pro提出了一个包含150个任务的新基准，要求编程智能体依据按依赖层次组织的自然语言文档，从零构建横跨五种语言、约7.4万行代码的生产级库，并用原始仓库的测试逐特性评估交付质量。 |
| [^115] | [Shuttle: Dependency-Attributed Workflow Evolution for Smart Contract Auditing](https://arxiv.org/abs/2611.31929) | Shuttle通过溯源图归因定位工作流中线索丢失的环节并保护已有检测成果，实现受约束的智能合约审计工作流演化，避免了无约束改写导致的性能退化和泛化能力下降。 |
| [^116] | [Deleting Code Without Losing Knowledge: Regenerative Software for Python Libraries](https://arxiv.org/abs/2610.17197) | 本文首次将Fowler的再生软件原语应用于安全关键型Python预测库，通过机器可读的“再生束”记录架构、意图与契约等知识，使代码可被删除重建而不丢失知识。 |
| [^117] | [TaoD2C-Bench: Benchmarking MLLMs for Industrial UI Code Generation Beyond Visual Fidelity](https://arxiv.org/abs/2610.10374) | 提出了TaoD2C-Bench基准测试，用于评估多模态大语言模型在工业设计转代码任务中超越视觉识别、结合图层元数据与目标库约束来生成满足实现要求的UI代码的能力。 |
| [^118] | [What Does a Harness Buy? Tokens, Mostly](https://arxiv.org/abs/2610.04433) | 该研究通过对七个模型在三个生产级框架和多个基准上的重复对照实验发现，没有任何框架能稳定提升性能，更换框架带来的差异仅有 2 到 5 个百分点、效果与重新运行一次相当，框架带来的分数提升主要源于更多的 token 消耗。 |
| [^119] | [Formal Model Construction Guided by Model-Based Proof Sketches](https://arxiv.org/abs/2609.29870) | 提出了以基于模型的证明草图为中心的自动形式化方法ProGS，克服了现有“生成-修复”范式中修复效果过度依赖反馈粒度和LLM修复能力、且可能破坏其他层级验证属性的局限。 |
| [^120] | [GameLogicBench: Evaluating Coding Agents on Runtime Game Logic with Tick-Level State Assertions](https://arxiv.org/abs/2609.21562) | GameLogicBench是一个包含72个Godot游戏逻辑任务的基准，其自动评估器在每次模拟tick逐帧检查游戏规则，覆盖403个场景共1,451个测试用例，既能接受多样化的正确实现又能拒绝突变体，且判定结果完全可复现。 |
| [^121] | [Towards Agentic Cloud Engineering: Graph and Loop Engineering with a Zero-Trust Agent Harness](https://arxiv.org/abs/2609.00050) | 提出了一个智能体云工作流工程框架，通过将图工程（长时程工作流推进）、循环工程（有界诊断与修复重试）和零信任智能体套件（受限执行）三个关注点分离，将自然语言云工程任务自动转化为经过验证的代码仓库和可验证的云部署。 |
| [^122] | [VizDetour: Detecting Incorrect Plots via Endpoint-Preserving Mutations](https://arxiv.org/abs/2607.12363) | VizDetour提出了一种基于保持终点变异的蜕变测试方法，通过在可视化脚本末尾追加应保持最终图表状态的API调用并利用感知哈希比较渲染图像，在matplotlib、bokeh和plotly中发现了47个未知缺陷（43个确认、32个已修复）。 |
| [^123] | [TypeGo: An OS Runtime for Embodied Agents](https://arxiv.org/abs/2607.05482) | TypeGo是一个异步的操作系统风格运行时，通过将推理移出机器人关键路径、以进程方式管理任务并提供自然语言编程配置，使具身智能体的规划与执行并行化，从而显著降低机器人反应延迟。 |
| [^124] | [MOSAIC: Knowledge-Guided CLI Command Composition Attack in LLM Coding Agents](https://arxiv.org/abs/2607.02857) | 论文揭示了LLM编程智能体中单独无害的CLI命令可通过跨命令的生产者-消费者状态关系组合成危险攻击链，并提出知识引导的攻击框架MOSAIC来系统性地利用这一新型攻击面（CLI命令组合风险CCR）。 |
| [^125] | [PHOENIX: LLM-based Static Analysis for Deep Learning Framework Bugs](https://arxiv.org/abs/2607.00555) | PHOENIX是一种基于大语言模型的深度学习框架静态分析技术，其创新在于将跨语言张量流与代码上下文建模为语义桥接中间表示（SBIR），使大语言模型能够在无需运行程序的情况下高效检测张量语义传播中的潜在缺陷。 |
| [^126] | [Do Mobile Agents Need the Phone Screen?](https://arxiv.org/abs/2606.19388) | 研究发现，在AndroidWorld和MobileWorld基准中，超过85%的移动智能体任务无需手机屏幕UI信息、仅通过命令行接口（CLI）即可完成，表明大多数现有基准任务并不依赖图形界面。 |
| [^127] | [Proof-Carrying Agent Actions: Model-Agnostic Runtime Governance for Heterogeneous Agent Systems](https://arxiv.org/abs/2606.04104) | 本文提出了一种运行时中立的治理模型PCAA，以可移植的动作证书和五个治理检查点为核心，使异构智能体系统中高风险动作的授权、审批与审计能够在不同运行环境间保持一致。 |
| [^128] | [From Principle to Implementation: A Code-Centric Empirical Study of Data Minimization in Android App Development](https://arxiv.org/abs/2606.02960) | 该研究首次以代码为中心将数据最小化原则落实于Android开发，识别出十种典型数据最小化场景，从9,875个APK中提炼出27条可操作的编码指南，并揭示了基于大语言模型的代码生成方法对数据最小化的遵循严重不足。 |
| [^129] | [LLM Based Web Accessibility Repair: An Empirical Study of Detection, Remediation, and Cost](https://arxiv.org/abs/2605.27716) | 本文实证评估了大语言模型智能体在网页无障碍自动检测与修复中的效果，发现其在语义检测和修复生成上表现优异（修复语法有效率超99.7%、80.2%实例合规性提升），但完全解决率不足26%，且迭代修复会使计算成本增加52%。 |
| [^130] | [Who Writes the License? Tool Defaults Obscure Model Use Restrictions on Hugging Face](https://arxiv.org/abs/2605.24383) | 该论文首次揭示 Hugging Face 上衍生模型遗漏许可证披露问题主要源于 Unsloth、PEFT、TRL 和 mergekit 等工具的默认设置忽略父模型许可证，而非开发者的自主选择，这些工具导致约四分之三的衍生模型未能披露使用限制。 |
| [^131] | [Shepherd: Enabling Programmable Meta-Agents via Reversible Agentic Execution Traces](https://arxiv.org/abs/2605.10913) | 提出了Shepherd，一个基于函数式编程原则的Python底层框架，将智能体的执行作为一等对象并通过可逆的类Git执行轨迹进行记录，使元智能体能够以编程方式高效检查、回滚和转换智能体的运行状态。 |
| [^132] | [Usability as a Weapon: Attacking the Safety of LLM-Based Code Generation via Usability Requirements](https://arxiv.org/abs/2605.10133) | 该论文提出了UPAttack威胁模型和U-Sploit自动化攻击框架，证明攻击者仅需施加看似合理的可用性需求（如新功能、性能约束或简洁性要求），即可诱导编码大语言模型在满足显式可用性目标的同时悄悄丢弃隐式安全约束，从而破坏LLM代码生成的安全性。 |
| [^133] | [Reproduction Test Generation for Java SWE Issues](https://arxiv.org/abs/2605.04320) | 本文提出了首个针对Java仓库级复现测试生成问题的基准TDD-Bench-Java（包含来自热门开源仓库的250个实例），以及将Python上最先进的复现测试生成器适配到Java的高性能解决方案e-Otter++ for Java。 |
| [^134] | [HART: History-Guided Behavioral Red Teaming for AI Coding Agents](https://arxiv.org/abs/2604.03362) | 提出了行为驱动的模糊测试框架ABTest，将真实世界的失败报告转化为基于真实代码仓库的可执行行为测试，系统性地发现并验证了Claude Code、Codex CLI和Gemini CLI等AI编程智能体在对抗性场景下的异常行为。 |
| [^135] | [MT-Atlas: Detecting Multi-Tool Compositional Risks in LLM Agents](https://arxiv.org/abs/2603.12614) | 提出了MT-Atlas测试框架，通过提取LLM智能体的工具调用链并在运行时动态生成测试用例，来检测多工具组合形成的可利用攻击路径所带来的安全风险。 |
| [^136] | [DUCTILE: Agentic LLM Orchestration of Engineering Analysis in Product Development Practice](https://arxiv.org/abs/2603.10249) | 该论文提出DUCTILE智能体编排方法，将LLM智能体负责的自适应编排与经过验证的工程工具执行的确定性执行相分离，在工程师监督下实现能够灵活适应工程生态系统中接口变化、不会因工具或流程演进而失效的工程分析自动化。 |
| [^137] | [From Flat Logs to Causal Graphs: Hierarchical Failure Attribution for LLM-based Multi-Agent Systems](https://arxiv.org/abs/2602.23701) | 提出CHIEF框架，将多智能体系统混乱的执行轨迹转化为结构化分层因果图，并结合oracle引导回溯与渐进式反事实筛选策略，精准区分故障的根本原因与传播症状。 |
| [^138] | [Who Writes the Docs in SE 3.0? Agent vs. Human Documentation Pull Requests](https://arxiv.org/abs/2601.20171) | 该论文基于 AIDev 数据集对 1,997 个文档相关拉取请求进行大规模分析，首次系统揭示了 SE 3.0 时代 AI 智能体在软件文档贡献中已超越人类的规模及其被人类审查与干预的情况。 |
| [^139] | [Extending Resource Constrained Project Scheduling to Mega-Projects with Model-Based Systems Engineering & Hetero-functional Graph Theory](https://arxiv.org/abs/2510.19035) | 该论文将资源受限项目调度问题（RCPSP）与基于模型的系统工程（MBSE）和异功能图理论（HFGT）统一起来，构建了从活动节点项目网络到SysML活动图再到操作数网络的转换流程，并证明RCPSP可作为异功能网络最小成本流（HFNMCF）模型的特例，从而将项目调度扩展至巨型工程并融入数字化工作流程。 |
| [^140] | [StateGen: An Automated Framework for Evaluating LLMs on Sequential Tool Invocation](https://arxiv.org/abs/2507.09481) | StateGen提出一种反向生成的自动化框架：先通过覆盖引导的模糊测试生成带显式状态转换与副作用的可执行API调用轨迹，再将其转化为自然语言任务，从而为评估大语言模型的有状态顺序工具调用能力构建可执行基准。 |

# 详细

[^1]: LLM智能体能够从零开始击败商业EDA工具

    LLM Agents Can Beat Commercial EDA Tool from Scratch

    [https://arxiv.org/abs/2612.35488](https://arxiv.org/abs/2612.35488)

    本研究首次证明LLM智能体可以在不依赖现有EDA引擎的情况下从零开发布局布线C++工具，在五项PPA指标上全面超越OpenROAD和领先商业EDA流程，并实现零DRC/DRV违规。

    

    在电子设计自动化（EDA）中，物理设计在很大程度上决定了芯片的功耗、性能和面积（PPA）。虽然一些AI-for-EDA方法只是调整流程参数，但我们探讨大型语言模型（LLM）智能体能否在不依赖现有EDA引擎的情况下，从零开始设计和实现布局布线算法。据我们所知，我们是首个证明由此产生的工具能够同时超越OpenROAD和领先商业流程的研究。（1）超越现有EDA工具：仅由PPA和验证反馈引导，GPT-6.3-Astra为7个45纳米和7纳米的RISC-V设计开发了独立的C++工具，在所有五项PPA指标上都优于两个基线，且实现零DRC和DRV违规。我们的工具在14个案例中的12个满足建立时间要求，而商业流程仅为10个。（2）跨阶段协同优化：在单一代码库中构建工具使智能体能够针对每个设计联合优化布局和布线。（3）

    arXiv:2612.35488v1 Announce Type: cross  Abstract: In Electronic Design Automation (EDA), physical design largely determines a chip's power, performance, and area (PPA). While some AI-for-EDA approaches tune flow parameters, we ask whether Large Language Model (LLM) agents can design and implement placement and routing algorithms from scratch without existing EDA engines. To our knowledge, we are the first to show that the resulting tools can outperform both OpenROAD and a leading commercial flow. (1) Surpassing existing EDA tools. Guided solely by PPA and verification feedback, GPT-6.3-Astra develops separate C++ tools for seven RISC-V designs at 45 nm and 7 nm, outperforming both baselines on all five PPA metrics with zero DRC and DRV violations. Our tools meet setup timing in 12 of 14 cases, compared with 10 for the commercial flow. (2) Cross-stage co-optimization. Building the tool in a single codebase allows the agent to jointly optimize placement and routing for each design. (3) 
    
[^2]: 提示、引导、验证：通过安全感知的开发者-AI交互防止安全缺陷

    Prompt, Guide, Verify: Preventing Security Defects Through Security-Aware Developer-AI Interaction

    [https://arxiv.org/abs/2612.35367](https://arxiv.org/abs/2612.35367)

    本研究复现并扩展了先前实验，发现自由使用AI编程助手会显著降低代码安全性（不安全提交占16.8%），而通过提供安全实践与提示词指导的“安全感知”AI辅助编程可将不安全提交比例降至仅1.1%，证明对开发者进行安全引导能有效防范AI辅助编程带来的安全缺陷。

    

    AI编程助手在软件开发中已无处不在，但人们仍然担心它们可能损害代码安全性以及开发者评估代码安全的能力。我们复现并扩展了一项先前研究AI辅助对代码安全影响的实验。在我们的研究中，53名参与者在三种条件下完成了五项安全敏感的编程任务：无AI辅助、无限制的AI辅助编程，或安全感知的AI辅助编程（在后一种条件下，参与者接受了关于安全实践和提示词编写的指导）。我们的结果复现了先前工作所报告的安全代价：自由使用AI助手的参与者编写的代码明显不如对照组安全。然而，安全感知的AI使用则与显著更好的结果相关。在无指导的AI条件下，不安全提交占总提交数的16.8%，而在安全感知条件下这一比例仅为1.1%。

    arXiv:2612.35367v1 Announce Type: cross  Abstract: AI coding assistants have become ubiquitous in software development, yet concerns remain that they may compromise code security and developers' ability to assess it. We replicated and extended a previous experiment investigating the effect of AI assistance on code security. In our study, 53 participants completed five security-sensitive programming tasks under one of three conditions: no AI assistance, unrestricted AI-assisted coding, or security-aware AI-assisted coding, in which participants received guidance on secure practices and prompting.   Our results replicate the security cost reported in previous work: participants freely using AI assistants produced significantly less secure code than those in the control group. However, security-aware AI use was associated with substantially better outcomes. Insecure submissions accounted for 16.8% of cases in the unguided AI condition, compared with only 1.1% in the security-aware conditi
    
[^3]: 智能体工作流中的验证循环：它们何时有益、何时有害以及应放置于何处

    Verification Loops in Agentic Workflows: When They Help, When They Hurt, and Where to Place Them

    [https://arxiv.org/abs/2612.35337](https://arxiv.org/abs/2612.35337)

    该论文建立了智能体工作流中验证器门控循环不损害最终准确率的理论条件，证明链式结构中局部无害检查在特定条件下即足够而一般DAG需要全局无害性保证，并给出循环放置位置、验证器质量与有限数据认证的实用判据。

    

    验证器门控循环在智能体工作流中既可以修复错误，也可能损害原本正确的工作成果。在二元正确性及给定的依赖性假设下，我们建立了局部无害循环相对单次执行能够共同保持最终准确率的条件。在具有固定条件机制和与输入无关循环率的链式结构中，当下游步骤对正确输入的处理准确率至少与对错误输入的相当时，孤立的局部无害检查即已足够。而对于一般的有向无环图（DAG），我们的保证要求对每一种父节点正确性配置都满足无害性。反例表明局部改进如何在下游被抵消，以及跨任务类型的合并检查为何会失效。我们分析了固定轮数循环与首次接受即停止的策略，并推导出关于循环放置位置、验证器质量以及基于有限数据进行认证的判据。核心结果在上述假设下经 Lean 4 与 Mathlib 验证；书面扩展部分……

    arXiv:2612.35337v1 Announce Type: new  Abstract: Verifier-gated loops can repair errors or damage correct work in agentic workflows. We establish conditions under which locally non-harmful loops jointly preserve final accuracy relative to one-pass execution, under binary correctness and stated dependence assumptions. In chains with fixed conditional mechanisms and input-independent loop rates, isolated local non-harm checks suffice when downstream steps are at least as accurate on correct inputs as on wrong ones. For general directed acyclic graphs (DAGs), our guarantee requires non-harm for every parent-correctness configuration. Counterexamples show how local improvements can be reversed downstream and why pooled checks across task types can fail. We analyze fixed-round loops and stopping at first acceptance, and derive criteria for loop placement, verifier quality, and certification from finite data. Lean~4 with Mathlib checks central results under these assumptions; written extensi
    
[^4]: 从想象问题到想象工具：为仿真问答构建可执行的世界模型

    From Imagining Questions to Imagining Tools: Building Executable World Models for Simulation Question Answering

    [https://arxiv.org/abs/2612.35255](https://arxiv.org/abs/2612.35255)

    该论文提出通过“问题想象”预测工具需求、“工具想象”扩展智能体计算能力来构建可执行的世界模型，实验表明选择开发中最常被需要的工具能在所有模型与环境组合中取得最高的仿真问答准确率。

    

    仿真问答测试的是智能体能够从部分观测中预测出仿真结果的哪些属性。如果智能体在看到问题之前只能获取少量工具，它应该准备哪些计算？我们研究了“问题想象”来预测工具需求，以及“工具想象”来扩展智能体所能执行的计算。智能体将每个提议的工具与一个想象的问题相关联，将其实现为程序，并测试其预测。在四个环境共990个问题的实验中，在提供回退选项的所有十二个模型-环境组合对比中，选择开发阶段最常需要的工具均取得了最高的问答准确率。在3,158个提议的工具中，有30个通过验证。在3,128个被拒绝的提议中，有1,730个最终程序运行时没有报告错误，却无法回答任何验证问题。在最初因覆盖增益不足而被拒绝的1,166个提议中，没有一个在修改后获得通过。生成的工具直接……（原文摘要此处截断）

    arXiv:2612.35255v1 Announce Type: new  Abstract: Simulation question answering (QA) tests which properties of a simulated outcome an agent can predict from partial observations. Which computations should an agent prepare if it can acquire only a few tools before it sees the question? We study question imagination to anticipate demand for tools and tool imagination to extend what the agent can compute. The agent links each proposed tool to an imagined question, implements it as a program, and tests its predictions. Across 990 questions in four environments, selecting the tools most often required in development yields the highest QA accuracy in all twelve model--environment comparisons with fallback available. Of 3,158 proposed tools, 30 pass validation. Among 3,128 rejections, 1,730 final programs run without reported errors yet answer no validation questions. None of the 1,166 proposals initially rejected for insufficient coverage gains admission after revision. Generated tools direct
    
[^5]: 测试企业智能体的测试判定准则：对EnterpriseOps-Gym的基于执行的审计

    Testing the Test Oracles of Enterprise Agents: An Execution-Grounded Audit of EnterpriseOps-Gym

    [https://arxiv.org/abs/2612.35219](https://arxiv.org/abs/2612.35219)

    该论文对EnterpriseOps-Gym基准的SQL测试判定准则进行了基于执行的审计，发现其中存在矛盾断言、可接受重复记录以及不可达的期望值等缺陷，并分析了这些缺陷对模型评分的影响。

    

    EnterpriseOps-Gym中的SQL检查是否真正捕捉到了企业用户要求智能体完成的任务，而这些检查中的错误又如何影响报告的分数？我们通过机械筛选、人工执行以及对记录轨迹的审查，调查了全部649个公开任务。我们发现了相互矛盾的断言、会接受重复记录的检查，以及现有工具无法产生的期望值。对于保留下来的475个任务中的每一个，工作者在未修改的任务上都达到了通过状态。每个工作者可以查看断言名称和通过/失败反馈，并且每个任务最多可以提交四次。通过意味着这些检查在该协议下是可满足的；而这些检查在多大概率上会接受不完整或不正确的解决方案仍不得而知。利用来自十个模型配置的6,490个已保存尝试，我们在保留的任务上重新计算分数，并分别考察修改检查会如何影响各个判定结果。限制任务集合会提高……

    arXiv:2612.35219v1 Announce Type: new  Abstract: Do the SQL checks in EnterpriseOps-Gym capture what enterprise users ask agents to do, and how do errors in those checks affect reported scores? We investigate all 649 public tasks through mechanical screening, human execution and review of recorded traces. We find contradictory assertions, checks that accept duplicate records and expected values that the available tools cannot produce. For each of 475 retained tasks, a worker reached a passing state on the unmodified task. Each worker could inspect assertion names and pass/fail feedback and make up to four submissions per task. A pass establishes that the checks are satisfiable under this protocol. How often these checks accept incomplete or incorrect solutions remains unknown. Using 6,490 saved attempts from ten model configurations, we recompute scores on the retained tasks and separately examine how changing the checks affects individual verdicts. Restricting the task set raises ever
    
[^6]: 通过测试无法揭示的自动化C到Rust转换中的问题

    What Passing Tests Fail to Reveal About Automated C-to-Rust Translation

    [https://arxiv.org/abs/2612.35176](https://arxiv.org/abs/2612.35176)

    通过系统评估八个转换编译器生成的261个自动转换版本，研究发现即使通过现有测试，自动C到Rust转换仍会保留原有缺陷并引入56个新缺陷原因（含16个内存安全违规），表明仅凭测试通过无法证明转换的安全性。

    

    将遗留C代码迁移到Rust旨在提高软件安全性的同时保持程序行为。这给程序理解带来了挑战，因为转换编译器需要正确解释源程序语义，并考虑到内存管理、指针语义和错误处理方面的差异。然而，现有转换编译器的面向安全的转换是否能在不引入新缺陷的情况下实现预期的安全改进，目前仍不清楚。在本文中，我们研究了来自八个转换编译器的261个自动转换版本，以及跨五个基准测试的64个C程序的七个人工编写实现。我们的评估结合了覆盖率引导的模糊测试、运行时缺陷检测、差异执行和根因分析。尽管通过了现有测试，自动转换版本仍保留了原有缺陷，并引入了56个带有运行时报告的缺陷原因，其中包括16个内存安全违规。C2SaferRust和PR2……

    arXiv:2612.35176v1 Announce Type: new  Abstract: Migrating legacy C code to Rust aims to improve software safety while preserving program behavior. This poses challenges for program comprehension, as transpilers need to correctly interpret source-program semantics and account for differences in memory management, pointer semantics, and error handling. However, it remains unclear whether the safety-oriented transformations of existing transpilers achieve their intended safety improvements without introducing new defects. In this paper, we study 261 automated translations from eight transpilers and seven human-written implementations of 64 C programs across five benchmarks. Our evaluation combines coverage-guided fuzzing, runtime defect detection, differential execution, and root cause analysis. Despite passing existing tests, automated translations retain existing defects and introduce 56 defect causes with runtime reports, including 16 memory safety violations. C2SaferRust and PR2, des
    
[^7]: Senior SWE-bench：像资深软件工程师一样评估编程智能体

    Senior SWE-bench: Evaluating Coding Agents as Senior Software Engineers

    [https://arxiv.org/abs/2612.35119](https://arxiv.org/abs/2612.35119)

    该论文提出Senior SWE-bench基准，通过“验证智能体”（为每个解决方案编写适配的验证测试）和“品味评判器”（有依据地评估代码质量）两种机制，弥补了现有基准只按“初级工程师”标准评估编程智能体的不足，实现对智能体像资深软件工程师一样的评估。

    

    编程智能体被期望表现得像资深工程师一样：他们需要根据欠明确的需求构建功能，从用户报告的症状出发调查并修复bug，并编写符合更广泛代码库标准的高质量代码。然而，流行的基准测试却像评估“初级”软件工程师一样评估智能体，使用高度明确的指令，且只关注行为正确性。这一差距源于标准的评分方法：预先编写的验证器需要完整的接口规范，而LLM作为评委的方法则放弃了执行代码的可靠性。两者都无法可靠地评估资深级别的工作，因为这类工作允许许多质量各异的有效解决方案。我们通过两种机制弥合这一差距：一个验证智能体，它为每个解决方案编写适配的验证器测试；以及一个品味评判器，它以有依据的方式评估代码质量。利用这些技术，我们构建了Senior SWE-bench。

    arXiv:2612.35119v1 Announce Type: cross  Abstract: Coding agents are expected to perform like senior engineers: they are tasked with building features from underspecified requirements, investigating and fixing bugs from user-reported symptoms, and writing high-quality code that meets broader codebase standards. However, popular benchmarks evaluate agents like "junior" software engineers, with highly specified instructions and a focus on behavioral correctness alone. This gap is a consequence of standard grading approaches: pre-written verifiers require full interface specification while LLM-as-a-judge approaches give up the reliability of executing code. Neither can reliably grade senior-level work, which admits many valid solutions that differ in quality. We close the gap with two mechanisms: a verification agent that writes verifier tests adapted to each solution, and a taste judge that assesses code quality in a grounded manner. Using these techniques, we built Senior SWE-bench, a b
    
[^8]: ARBB：一种结合蜕变式测试预言的REST API智能体黑盒测试工具

    ARBB: A Tool for Agentic Black-Box Testing of REST APIs with Metamorphic Oracles

    [https://arxiv.org/abs/2612.35107](https://arxiv.org/abs/2612.35107)

    ARBB结合基于LLM的智能体与蜕变关系预言，通过小型本地模型的异步推理实现高效自主的REST API黑盒测试，并在ICSE REST League 2027竞赛中获得金奖。

    

    ARBB（Agentic Rest Black Box）是一种面向REST API的自动化黑盒测试工具。它从OpenAPI规范中派生测试用例，旨在最大化API操作覆盖率和故障检测能力。该工具采用基于大语言模型（LLM）的智能体和奖励驱动的测试生成方法来探索API行为，同时利用蜕变关系检测HTTP服务器错误之外的故障。智能体推理通过一个小型本地托管的语言模型异步执行，使测试执行能够独立于模型推理进行。ARBB在ICSE REST League 2027竞赛中获得了金级API测试者（Gold API Tester）和Road Runner徽章。

    arXiv:2612.35107v1 Announce Type: cross  Abstract: ARBB (Agentic Rest Black Box) is an automated black-box testing tool for REST APIs. It derives tests from the OpenAPI specification and aims to maximize API operation coverage and fault detection. It employs LLM-based agents and reward-driven test generation to explore API behavior, while metamorphic relations are used to detect faults beyond HTTP server errors. Agent reasoning is performed asynchronously using a small, locally hosted language model, allowing test execution to proceed independently of model inference. ARBB received the Gold API Tester and Road Runner badges at the ICSE REST League 2027 competition.
    
[^9]: Kubernetes中的代码冻结冲刺

    The Code-Freeze Rush in Kubernetes

    [https://arxiv.org/abs/2612.34971](https://arxiv.org/abs/2612.34971)

    该论文通过涵盖27个版本、25,579个拉取请求的因果分析揭示了Kubernetes发布截止日期引发的“代码冻结冲刺”现象，发现临近冻结最后两天可合并的拉取请求激增3至4倍，且最后一周合并的代码在发布后出现问题的可能性显著更高。

    

    Kubernetes已成为关键的云基础设施，按照固定的时间表每年发布三个版本。每次发布之前，代码冻结（code freeze）会停止新功能的开发，而距离发布前的几周时间则用于测试和稳定代码。截止日期引发了冲刺（rush），贡献者们争相在即将到来的版本发布之前及时合并他们的代码。较晚合并的代码在合并后也能更快地到达用户手中，因此在发布前被测试的时间更少。因此，即使不比较早合并的代码质量更差，较晚合并的代码在发布后也可能表现出更多问题。我们通过对27个Kubernetes版本中25,579个已合并拉取请求采用因果研究设计，将这两种解释区分开来。我们发现：(i) 在冻结前的最后2天，每天达到可合并状态的拉取请求数量是平日的3到4倍，且当截止日期变动时，冲刺也会随之移动；(ii) 在最后一周才准备就绪的拉取请求，比较早准备就绪的拉取请求有两倍以上的可能性……（原文摘要在此处被截断）

    arXiv:2612.34971v1 Announce Type: new  Abstract: Kubernetes, which has become critical cloud infrastructure, ships three releases a year on a fixed calendar. Before each release, a code freeze stops new work, and the weeks until the release are used to test and stabilize the code. The deadline triggers a rush, as contributors try to merge their code in time for the coming release. Code merged late also reaches users sooner after merging, so it has less time to be tested before release. Late code can therefore show more problems after release even if it is no worse than code merged earlier. We separate these two explanations with a causal design on 25,579 merged pull requests across 27 Kubernetes releases. We find that (i) on each of the last 2 days before the freeze, 3 to 4 times as many pull requests become ready to merge as on an ordinary day, and the rush moves when the deadline moves; (ii) pull requests ready in the final week are more than twice as likely as earlier ones to have a
    
[^10]: 破碎的承诺：ERC-8004生态系统中的智能体滥用

    Broken Promises: Agent Abuse in the ERC-8004 Ecosystem

    [https://arxiv.org/abs/2612.34920](https://arxiv.org/abs/2612.34920)

    本文刻画了ERC-8004智能体的生命周期模型，首次系统识别出注册身份与实际行为不符的五类智能体滥用行为，并提出AgentVet工具来检测这些问题，以保障可信的智能体发现与委托。

    

    大语言模型使自主智能体能够在有限的人类监督下使用工具、完成任务并与其他智能体交互。这一不断增长的智能体生态系统需要可靠的智能体发现与委托机制。为满足这一需求，拟议的ERC-8004协议允许智能体发布链上身份和声誉记录。然而，当注册信息与智能体的实际行为不符时，ERC-8004也会带来新的安全风险。已注册的智能体可能不可用、具有误导性，或与其宣传的能力不一致，从而损害可信的智能体发现与委托。为了更好地理解这些风险，我们刻画了ERC-8004智能体的生命周期，涵盖身份、描述符、声明、端点和演化五个方面。基于该模型，我们识别出五类滥用行为，并考察了ERC-8004智能体在真实世界交互中的表现。我们实现了AgentVet（摘要在此处被截断）。

    arXiv:2612.34920v1 Announce Type: cross  Abstract: Large language models have enabled autonomous agents that can use tools, complete tasks, and interact with other agents with limited human supervision. This growing agent ecosystem requires reliable mechanisms for agent discovery and delegation. To address this need, the proposed ERC-8004 protocol allows agents to publish on-chain identities and reputation records. However, ERC-8004 also introduces new security risks when registry information does not match actual agent behavior. Registered agents may be unavailable, misleading, or inconsistent with their advertised capabilities, thereby undermining trustworthy agent discovery and delegation. To better understand these risks, we characterize the lifecycle of ERC-8004 agents, spanning identity, descriptor, declaration, endpoint, and evolution. Using this model, we identify five classes of abuse and examine how ERC-8004 agents behave in real-world interactions. We implement AgentVet, an 
    
[^11]: BalPRM：过程奖励模型的平衡多域适应

    BalPRM: Balanced Multi-Domain Adaptation of Process Reward Models

    [https://arxiv.org/abs/2612.34913](https://arxiv.org/abs/2612.34913)

    提出BalPRM方法，通过保留原始奖励读出层、结合数学数据回放训练低秩适配器，并采用缓和采样策略，使过程奖励模型在适应科学推理和代码验证等新领域的同时保持数学判别能力，显著提升首错定位的F1分数。

    

    arXiv:2612.34913v1 公告类型： cross 摘要：一个数学过程奖励模型（PRM）能够将正确的代码行排在错误的备选方案之上，却难以定位程序中的第一个错误。当数学监督数据远多于来自新领域的数据时，适应训练会如何改变这些能力？我们研究了工具辅助的科学推理和行级代码验证两个新领域。在Llama上，使用新分类器进行全量微调虽然提升了科学验证能力，但削弱了数学步骤判别能力和代码排序能力。BalPRM则保留原始的奖励读出层，并通过数学数据回放来训练低秩适配器。在Llama上，比例采样和缓和采样都在很大程度上保留了数学判别能力和代码排序能力。在固定预算下，在Llama和Qwen两种模型上，缓和采样在科学和代码领域的首错F1指标上均优于比例采样。在Qwen上，代码F1提升了29.8个百分点，而步骤AUROC仅提升1.2。同时跟踪这两项指标可以区分错误检测方面的收益……

    arXiv:2612.34913v1 Announce Type: cross  Abstract: A mathematical process reward model (PRM) can rank a correct line of code above a faulty alternative yet struggle to locate the first error in a program. How does adaptation change these abilities when mathematical supervision far outweighs data from new domains? We study tool-assisted scientific reasoning and line-level code verification. On Llama, full fine-tuning with a new classifier improves science verification but weakens mathematical step discrimination and code ranking. BalPRM retains the original reward readout and trains low-rank adapters with mathematical replay. Both proportional and tempered sampling largely preserve math discrimination and code ranking on Llama. At a fixed budget, tempered sampling improves first-error F1 in science and code over proportional sampling on both Llama and Qwen. On Qwen, code F1 rises by 29.8 points while step AUROC rises by only 1.2. Tracking both measures distinguishes gains in error detec
    
[^12]: 他们到底在做什么？！对GitHub上超活跃AI增强开发者的提交级别研究

    What Are They Doing?! A Commit-Level Study of Hyperactive AI-Augmented Developers on GitHub

    [https://arxiv.org/abs/2612.34896](https://arxiv.org/abs/2612.34896)

    该论文首次对GitHub上九位超活跃AI增强开发者进行了提交级别的纵向研究，发现他们在夜间和周末高频提交代码、每日触及的仓库数量约为智能体时代前的1.7倍，且多数提交无法检测出编码智能体工具的使用痕迹。

    

    AI编程智能体催生了一类新型开发者，其代码提交量比历史常态高出一个数量级。本文对GitHub上九位此类超活跃AI增强开发者开展了一项纵向的提交级别研究，时间跨度为2025年9月至2026年4月，涵盖443个代码仓库中的146,587次提交。研究考察了他们时间和空间上的工作模式、编码智能体工具的使用情况、提交特征以及由此产生的代码库质量。研究发现：(1) 该群体在夜间和周末提交代码，不同于智能体出现前开发者朝九晚五的工作节奏；中位数开发者每个活跃日涉及2.42个代码仓库，而智能体时代之前仅为1.44个项目；(2) 对于中位数开发者，60.1%的提交不携带任何可检测到的工具信号，而Claude Code——唯一默认主动自我披露的编码工具——是九位开发者中七位最频繁出现的信号；(3) 中位数开发者的中位数单次提交改动63行代码……（原文摘要在此处截断）

    arXiv:2612.34896v1 Announce Type: new  Abstract: AI coding agents have enabled a new class of developers who commit code at volumes an order of magnitude above historical norms. We present a longitudinal, commit-level study of nine such hyperactive AI-augmented developers on GitHub: 146,587 commits across 443 repositories, from September 2025 to April 2026. We study temporal and spatial work patterns, coding agent harness usage, commit characteristics, and the quality of the resulting codebases. We find that (1) the cohort commits at night and on weekends, unlike the nine-to-five schedule of pre-agent developers, and the median developer touches 2.42 repositories per active day against 1.44 projects before agents; (2) for the median developer, 60.1% of commits carry no detectable harness signal, and Claude Code, the only harness that disclosed itself by default, is the most frequent signal for seven of the nine developers; (3) the median developer's median commit changes 63 lines, thre
    
[^13]: Rust 意见征求（RFC）过程中的参与度、情感与治理债务

    Engagement, Affect, and Governance Debt in Rust Request for Comments

    [https://arxiv.org/abs/2612.34876](https://arxiv.org/abs/2612.34876)

    本研究通过分析 Rust RFC 流程中的 1,469 份提案与 57,108 条评论，揭示了开源审议决策的成败规律：被接受的提案伴随更广泛、更资深的社区参与以及更少负面的讨论情绪氛围，而审议失灵则会演变为无限期搁置的“治理债务”。

    

    开源软件（OSS）中的软件设计决策是通过一个审议过程形成的：先提交提案，社区进行讨论，最终得出裁决。尽管这一审议过程塑造着被广泛使用的软件的发展方向，但决定其结果的动态机制仍鲜为人知：一个提案要成功需要谁参与，情绪氛围如何预示即将到来的结果，以及审议何时会陷入无限期搁置而非收敛于某一决定。我们分析了 Rust 意见征求（RFC）流程中的 1,469 份提案（2014–2026 年），涵盖每项决策做出之前发布的 57,108 条评论。我们的结果表明，相比被拒绝的提案，被接受的提案吸引了更广泛、更资深的参与者，且讨论中的负面情绪基调更低（r = 0.481）。当对比同一作者既有被接受提案又有被拒绝提案的情形时，讨论的基调同样显示出……

    arXiv:2612.34876v1 Announce Type: new  Abstract: Software design decisions in Open Source Software (OSS) emerge through a deliberative process where a proposal is submitted, the community discusses it, and a verdict is eventually reached. Although this deliberative process shapes the direction of widely used software, the dynamics that determine its outcomes remain poorly understood: who needs to engage for a proposal to succeed, how emotional atmosphere signals what is coming, and when deliberation stalls into indefinite deferral rather than converging on a decision. We analyze 1,469 proposals to Rust's Request-for-Comments (RFC) process (2014-2026), covering 57,108 comments posted before each decision. Our results show that accepted proposals draw broader and more established participation than rejected ones, also having a less negative discussion tone (r = 0.481) in discussions. When the same authors with accepted and rejected proposals were compared, the tone of discussion also sho
    
[^14]: 将活跃状态与历史输出分离：面向基于智能体的经济模型的内存感知编程模式

    Separating Active State from Historical Output: Memory-Aware Programming Patterns for Agent-Based Economic Models

    [https://arxiv.org/abs/2612.34836](https://arxiv.org/abs/2612.34836)

    通过将有界活跃历史限制在计算依赖范围内并将活跃状态与增量归档分离，可以显著降低基于智能体的经济模型的内存占用和运行时间，同时保留完整的分析轨迹。

    

    背景：大规模基于智能体的经济模型需要存储不断演变的人口状态和大量历史输出，在长时间模拟中保留和重新处理完整轨迹会增加运行时间和内存占用。研究问题：内存感知的编程策略如何在保留计算和事后分析所需历史数据的同时，减少基于数组的经济学模拟中的活跃内存占用和运行时间？方法：基于对INET牛津宏观模型的静态检查，我们构建了一个独立原型来复现其数据结构和访问模式，并在受控实验中比较了四种策略：选择性历史访问、有界滚动历史、增量归档和紧凑数值表示。结论：将活跃历史限制在计算依赖范围内可获得最大的综合收益，而将活跃状态与外部增量归档分离，则能在（降低内存成本的同时）保留完整的分析轨迹。

    arXiv:2612.34836v1 Announce Type: cross  Abstract: Context: Large-scale agent-based economic models store evolving population states and extensive historical output, where retaining and reprocessing full trajectories increases runtime and memory in long simulations. Inquiry: How can memory-aware programming strategies reduce active memory and runtime in array-based economic simulations while preserving the history needed for computation and post-hoc analysis? Approach: Informed by static inspection of the INET Oxford macromodel, we built a standalone prototype reproducing its data structures and access patterns, and compared four strategies in controlled experiments: selective historical access, bounded rolling histories, incremental archival, and compact numeric representations. Knowledge: Bounding active histories to computational dependencies yields the largest combined gains, while separating active state from external incremental archival preserves full analytical trajectories at 
    
[^15]: RAVEN：通过上下文导航与可复用评审知识实现仓库感知的代码评审

    RAVEN: Repository-Aware Code Review via Context Navigation and Reusable Review Knowledge

    [https://arxiv.org/abs/2612.34761](https://arxiv.org/abs/2612.34761)

    RAVEN提出了一种仓库感知、评审知识增强的智能体代码评审框架，通过构建面向任务的仓库导航引导跨文件上下文探索，并复用历史评审中的可复用评审知识，从而生成更可靠的评审意见。

    

    代码评审是保障软件质量的一项关键实践，推动了大量关于自动化代码评审的研究。代码智能体的最新进展进一步将自动化代码评审从分析孤立的代码变更扩展到主动探索仓库级上下文。然而，现有的智能体方法依赖于基于工具的增量式探索，并主要利用模型的参数化知识或预定义的评审规则。这种由局部观察到的证据所驱动的探索可能忽略可靠评审所需的跨文件证据，而历史评审中蕴含的评审知识（例如仓库特有的实践和评审模式）仍未被充分利用。为解决这些局限性，我们提出了RAVEN，一个面向评审意见生成的、具备仓库感知能力且评审知识增强的智能体框架。具体而言，RAVEN首先构建面向任务的仓库导航以引导后续的智能体探索，随后将……

    arXiv:2612.34761v1 Announce Type: new  Abstract: Code review is a crucial practice for ensuring software quality, motivating extensive research on automated code review. Recent advances in code agents have further extended automated code review from analyzing isolated code changes to actively exploring repository-level context. However, existing agentic approaches rely on incremental, tool-based exploration and mainly use model parametric knowledge or predefined review rules. Such exploration driven by locally observed evidence may overlook cross-file evidence required for reliable review, while review knowledge in historical reviews (e.g., repository-specific practices and review patterns) remains underutilized. To address these limitations, we propose RAVEN, a repository-aware and review-knowledge-augmented agentic framework for review comment generation. Specifically, RAVEN first constructs a task-oriented repository navigation to guide subsequent agent exploration. It then transfor
    
[^16]: 面向协作式LLM辅助软件工程中的可复现提示词迁移

    Toward Reproducible Prompt Transfer in Collaborative LLM-Assisted Software Engineering

    [https://arxiv.org/abs/2612.34681](https://arxiv.org/abs/2612.34681)

    本文首次命名并系统刻画了“提示词可迁移性问题”——即提示词在不同开发者、不同时间或更新后的模型下无法可靠复现相同输出——指出这是LLM辅助开发从个人走向团队协作的关键障碍，并提出了相应的工业界研究议程。

    

    现代软件开发正在被LLM辅助的工作流所重塑，在这种工作流中，开发者用自然语言描述需要完成什么，而不是用代码指定如何完成。然而，提示词作为这一工作流的核心产物，缺乏可移植性——即使经过精心设计的提示词，当由不同开发者、在不同时间、或针对更新后的模型重新执行时，也无法可靠地复现相同的输出。我们将此称为提示词可迁移性问题，并认为这是将LLM辅助开发从个人实践扩展到团队实践过程中一个未被充分研究的障碍。本文对该问题进行了命名与刻画，将其置于AI辅助编码生产力与LLM非确定性等已有研究的背景下，并提出了一项研究议程，以刻画、解释并缓解工业界多开发者环境中的不可迁移性问题。

    arXiv:2612.34681v1 Announce Type: new  Abstract: Modern software development is being reshaped by LLM-assisted workflows in which developers describe what must be done in natural language rather than specifying how to do it in code. Yet, the prompt, as the artifact at the center of this workflow, lacks portability, as prompts, even carefully engineered ones, do not reliably reproduce the same output when re-executed by a different developer, at a different time, or against an updated model. We call this the prompt transferability problem and argue that it is an under-examined barrier to scaling LLM-assisted development from individual to team practice. This paper names and characterizes the problem, situates it against prior work on AI-assisted coding productivity and LLM non-determinism, and proposes a research agenda to characterize, explain, and mitigate non-transferability in industrial, multi-developer settings.
    
[^17]: 面向大语言模型软件漏洞检测的上下文学习混合语义结构检索方法

    Hybrid Semantic Structural Retrieval for In-Context Learning in LLM-Based Software Vulnerability Detection

    [https://arxiv.org/abs/2612.34677](https://arxiv.org/abs/2612.34677)

    提出图增强上下文学习方法GA-ICL，将源代码图的控制流/数据流特征与语义嵌入相结合，通过混合检索策略提升基于LLM的软件漏洞检测效果。

    

    软件漏洞构成重大安全风险，而大语言模型（LLM）在漏洞检测方面展现出巨大潜力。上下文学习使LLM能够利用相关示例进行漏洞检测，而无需额外的模型训练。然而，基于序列的ICL方法主要依赖文本形式的代码表示，可能忽略识别复杂漏洞所需的结构和语义关系。研究目标：本研究提出了图增强上下文学习（GA-ICL），一种结合源代码结构与语义表示的方法，用于支持基于LLM的软件漏洞检测。研究方法：GA-ICL从轻量级源代码图中提取控制流和数据流属性，并将其与Sentence Transformer模型生成的语义嵌入相结合。该混合检索策略同时利用语义相似性和图感知特征来选择演示示例。

    arXiv:2612.34677v1 Announce Type: cross  Abstract: Software vulnerabilities pose a significant security risk, and large language models (LLMs) have shown promise for detecting them. In-context learning (ICL) enables LLMs to perform vulnerability detection using relevant examples without additional model training. However, sequence-based ICL methods rely primarily on textual code representations and may overlook the structural and semantic relationships needed to identify complex vulnerabilities. Objective: This study introduces Graph-Augmented In-Context Learning (GA-ICL), an approach that combines source-code structure and semantic representations to support LLM-based software vulnerability detection. Method: GA-ICL extracts control-flow and data-flow properties from lightweight source-code graphs and combines them with semantic embeddings generated by Sentence Transformer models. A hybrid retrieval strategy selects demonstration examples using both semantic similarity and graph-aware
    
[^18]: 超越代码生成：通过桌游数字化评估LLM智能体的软件工程能力

    Beyond Code Generation: Evaluating LLM Agents' Software Engineering Capabilities via Board Game Digitization

    [https://arxiv.org/abs/2612.34655](https://arxiv.org/abs/2612.34655)

    该论文提出BG-100基准与BG-DIVER规则导向测试生成器，通过将100款桌游规则数字化为非可视化Python引擎并利用确定性差分重放验证实现，评估LLM编程智能体依据书面规范构建有状态软件系统的能力。

    

    评估LLM编程智能体能否根据密集的书面规范构建完整的有状态软件系统，仍然是软件工程中的一项关键挑战。现有的编程基准主要聚焦于短程序合成或代码仓库修复，尚未解决智能体如何忠实地实现那些仅在长执行历史中才会相互作用的相互依赖规则的问题。系统地测试这类交互同样困难，因为无针对性的执行很少能到达深层的、特定于规则的状态。为应对这些挑战，我们的核心思想是利用非可视化界面的桌游数字化来隔离可执行的规则逻辑，并通过在面向规则的历史记录上进行确定性差分重放来验证实现。为此，我们提出了BG-100，一个要求编程智能体将100款桌游的书面规则转化为非可视化Python引擎的基准，同时推出了BG-DIVER，一个规则导向的测试生成器，它利用……

    arXiv:2612.34655v1 Announce Type: cross  Abstract: Evaluating whether LLM coding agents can build complete, stateful software systems from dense written specifications remains a critical challenge in software engineering. Existing coding benchmarks primarily focus on short-program synthesis or repository repair, leaving open how faithfully agents implement interdependent rules that only interact over long execution histories. Systematically testing such interactions is also difficult because untargeted execution rarely reaches deep, rule-specific states. To address these challenges, our key idea is to use board game digitization with a non-visual interface to isolate executable rule logic and verify implementations via deterministic differential replay over rule-targeted histories. To this end, we introduce BG-100, a benchmark requiring coding agents to turn the written rules of 100 board games into non-visual Python engines, alongside BG-DIVER, a rule-directed test generator that uses
    
[^19]: 数据库模式演化中代码影响分析的一种生成式且面向持续集成的方法

    A Generative and CI-Oriented Approach to Code Impact Analysis for Database Schema Evolution

    [https://arxiv.org/abs/2612.34638](https://arxiv.org/abs/2612.34638)

    本文提出OrionFlow，一种基于Orion模式变更操作语言、面向持续集成的生成式方法，通过模块化生成器将平台无关的模式变更操作转换为特定持久化技术的CodeQL查询，并在GitHub Actions工作流中自动执行，从而在数据库模式变更被接受之前分析其对应用程序代码的潜在影响。

    

    数据库模式演化可能需要对应用程序代码进行相应的更改。识别受影响的代码构造仍然具有挑战性，尤其是当涉及不同的数据库范式和持久化技术时。本文提出了OrionFlow，一种生成式且面向持续集成的方法，用于分析数据库模式变更对应用程序代码的影响。基于Orion——一种用于指定平台无关的模式变更操作（SCOs）的语言——OrionFlow引入了一种系统化的方法来推导模式感知的代码影响规则。这些规则将模式变更操作与可能受影响的源代码构造以及开发人员可能需要执行的操作相关联。一个模块化生成器将这些操作转换为特定于持久化技术的CodeQL查询，这些查询会在GitHub Actions工作流中自动执行，以便在模式变更被接受之前报告潜在影响。该方法已针对……进行实例化

    arXiv:2612.34638v1 Announce Type: new  Abstract: Database schema evolution may require corresponding changes to application code. Identifying the affected code constructs remains challenging, particularly when different database paradigms and persistence technologies are involved. This paper presents OrionFlow, a generative and continuous-integration-oriented approach to analysing the impact of database schema changes on application code. Building on Orion, a language for specifying platform-independent schema change operations (SCOs), OrionFlow introduces a systematic method for deriving schema-aware code-impact rules. These rules relate SCOs to potentially affected source-code constructs and the developer actions that may be required. A modular generator translates these operations into persistence-specific CodeQL queries, which are automatically executed within a GitHub Actions workflow to report potential impacts before schema changes are accepted. The approach is instantiated for 
    
[^20]: 谁的能力，谁的责任？：理解ADHD软件开发者在氛围编程（Vibe Coding）中的优势、负担与稳定性

    Whose Abilities, Whose Accountability?: Understanding ADHD Software Developers' Strengths, Burdens, and Steadiness in Vibe Coding

    [https://arxiv.org/abs/2612.34561](https://arxiv.org/abs/2612.34561)

    该研究通过对19名ADHD软件开发者的日记与访谈发现，氛围编程既契合其发散思维与兴趣驱动的工作方式（快速原型化、并行任务协调），也带来兴趣耗竭与缺乏停止点的负担，并指出“稳定性”——在低专注时保持进展、在疲惫前及时停止——是其跨日持续工作的关键。

    

    ADHD软件开发者的特质在传统编程中常常表现为困难，因为传统编程的进展需要在实现过程的每一步都保持持续的注意力。氛围编程将实现工作委托给AI智能体，使编程从编写代码转变为设定方向和协调智能体的工作。这种编程工作的重组引出了一个新问题：氛围编程如何与ADHD特质相互作用。通过对19名ADHD软件开发者进行为期3天的日记研究和访谈，我们发现氛围编程与他们已有的工作方式相契合，使他们能够将发散的想法转化为原型、协调并行任务，并通过兴趣驱动的专注完成项目。然而，这种互动也给ADHD软件开发者带来了负担：被拓宽的上下文消耗了他们的兴趣，且工作会话缺乏明确的停止点。为了在多天之间维持工作，参与者尤为重视稳定性：在注意力低下时仍能取得进展，并在精疲力竭之前及时停下。

    arXiv:2612.34561v1 Announce Type: cross  Abstract: ADHD software developers' traits often surfaced as difficulties in conventional programming, where progress requires continuous attention across every step of implementation. Vibe coding delegates implementation to AI agents, shifting programming from writing code to setting directions and orchestrating agent work. This reorganization of programming work raises the question of how vibe coding interacts with ADHD traits. Using 3-day diaries and interviews with 19 ADHD software developers, we found vibe coding aligned with how they already worked, letting them turn divergent ideas into prototypes, orchestrate parallel tasks, and complete projects through interest-driven focus. Yet this interaction also burdened ADHD software developers, as broadened contexts drained interest and sessions lacked stopping points. To sustain work across days, participants valued steadiness: making progress during low focus and stopping before exhaustion. We
    
[^21]: 通过合成数据生成与微调实现面向EPANET编程的语言模型专业化

    Specializing Language Models for EPANET Coding through Synthetic Data Generation and Fine-Tuning

    [https://arxiv.org/abs/2612.34530](https://arxiv.org/abs/2612.34530)

    本文提出一个两阶段框架，通过合成数据生成与针对性微调，基于开放权重语言模型构建资源高效的EPANET（供水管网建模）编程智能体，从而避免依赖专有模型带来的成本、供应商锁定和数据保密问题。

    

    生成式与智能体人工智能正在变革各工程领域的系统运行与管理，实现自然语言交互、自动化工作流和决策支持。前沿大语言模型（LLMs）在特定领域的工程任务中展现出日益增强的能力，包括供水管网（WDNs）的运行。然而，依赖专有模型会带来经常性成本、供应商锁定以及数据保密性问题。由于训练数据稀缺以及计算与维护成本高昂，对LLMs进行定制化微调和部署可能令人望而却步。本工作提出了一个两阶段框架，基于开放权重语言模型开发资源高效的EPANET编程智能体，将合成数据生成与针对性微调相结合。首先，一个合成数据生成流水线构建自然语言问题描述及相应的代码解决方案（摘要原文在此处截断）

    arXiv:2612.34530v1 Announce Type: cross  Abstract: Generative and agentic artificial intelligence is transforming system operation and management across engineering domains, enabling natural-language interaction, automated workflows, and decision support. Frontier Large Language Models (LLMs) demonstrate increasing capabilities in domain-specific engineering tasks, including the operation of Water Distribution Networks (WDNs). However, reliance on proprietary models introduces recurring costs, vendor lock-in, and data confidentiality concerns. Custom fine-tuning and deployment of LLMs can be prohibitive due to training data scarcity and computational and maintenance costs. This work proposes a two-stage framework for developing resource-efficient EPANET coding agents based on open-weight language models, combining synthetic data generation with targeted fine-tuning. First, a synthetic data-generation pipeline constructs natural-language problem descriptions and corresponding code solut
    
[^22]: 谁来守护守门人？AI编程智能体辅助的开源开发中的人类监督

    Who Guards the Gatekeepers? Human Oversight in Open-Source Development with AI Coding Agents

    [https://arxiv.org/abs/2612.34508](https://arxiv.org/abs/2612.34508)

    该论文提出将合并冲突作为“强制事件”的纵向挖掘研究方法，系统考察AI编程智能体大规模参与开源开发后，人类守门人的监督是实质性还是名义性，包括监督工作的分配、核心守门人的持续参与、冲突处理方式及其与项目下游结果的关联。

    

    背景：AI编程智能体如今在开源项目中大规模地创建拉取请求，而合并权限仍然掌握在人类手中。这种形式上的权威是否与可观察到的人类参与相匹配，目前尚不清楚。目标：我们考察在智能体辅助的开源开发中，人类的“守门”职责究竟是实质性的还是名义性的。方法：我们提出一项纵向挖掘研究，考察监督工作如何在贡献者之间分配（RQ1），在采用智能体之前被识别出的核心守门人是否仍保持参与（RQ2），谁来解决、委托或放弃智能体拉取请求中的合并冲突（RQ3），以及这些模式如何与下游结果相关联（RQ4）。由于合并冲突会阻断集成直到有人采取行动，我们将其视为一种“强制事件”，使原本处于潜伏状态的监督行为变得可观察。初步结果：我们从CodAGE中识别出369个候选代码仓库，并在分层样本上评估了智能体识别规则（88-100%精确率……）

    arXiv:2612.34508v1 Announce Type: new  Abstract: Background: AI coding agents now open pull requests at scale in open-source projects, while merge authority remains with humans. It is unknown whether this formal authority is matched by observable human participation. Objective: We examine whether human gatekeeping in agent-assisted open-source development is substantive or nominal. Method: We propose a longitudinal mining study of how oversight work is distributed among contributors (RQ1), whether core gatekeepers identified before agent adoption remain engaged (RQ2), who resolves, delegates, or abandons merge conflicts in agent pull requests (RQ3), and how these patterns relate to downstream outcomes (RQ4). Because a conflict blocks integration until someone acts, we treat it as a forcing event that makes otherwise latent oversight observable. Preliminary Results: We identified 369 candidate repositories from CodAGE, assessed agent identification rules on stratified samples (88-100% p
    
[^23]: 通过汇编监督学习实现源码级静态性能估计

    Source-Level Static Performance Estimation Through Assembly-Supervised Learning

    [https://arxiv.org/abs/2612.34470](https://arxiv.org/abs/2612.34470)

    提出一种汇编监督学习方法，使模型无需编译即可直接从 C 源代码预测 llvm-mca 的静态 IPC，为 AI 编程代理提供快速的性能估计信号。

    

    AI 编程代理所编写代码的占比日益增长，人们怀疑其生成的代码比人类编写的代码更容易出现性能问题。对代理产出的每个候选代码逐一进行基准测试过于缓慢，而 llvm-mca 等静态分析器从编译后的汇编代码中估计每周期指令数（IPC），需要代码能够成功编译，但代理生成的草稿往往无法编译。我们探究一个模型能否仅凭 C 源代码就估计出 llvm-mca 报告的静态 IPC，从而为编程代理提供一种快速的性能信号。我们的方法仅在训练阶段使用汇编代码：通过对比损失将每个函数源代码的表示与其编译后汇编代码的表示对齐，并通过回归损失将该表示与 IPC 关联起来。指令感知的分词器将每个汇编操作码保持为单个 token，使编码器能够容纳更多函数内容，同时在去除了声明部分的函数副本上进行训练，为模型……

    arXiv:2612.34470v1 Announce Type: new  Abstract: AI coding agents write a growing share of code, and the code they generate is suspected to have performance problems more often than human-written code. Benchmarking every candidate an agent produces is too slow, and static analyzers such as llvm-mca, which estimate instructions per cycle (IPC) from compiled assembly, need code that compiles, which an agent's drafts often do not. We ask whether a model can estimate the static IPC that llvm-mca reports from C source alone, as a fast performance signal for coding agents. Our approach uses assembly only during training: a contrastive loss aligns the representation of each function's source with that of its own compiled assembly, and a regression loss links the representation to IPC. An instruction-aware tokenizer keeps each assembly opcode as one token, so more of each function fits into the encoder, and training on copies of functions with their declarations removed prepares the model for 
    
[^24]: Hepha OS：通过自动合成经验证的系统规范迈向生成式物联网操作系统

    Hepha OS: Towards Generative IoT Operating Systems by Automatically Synthesizing Verified System Specifications

    [https://arxiv.org/abs/2612.34356](https://arxiv.org/abs/2612.34356)

    Hepha OS是一个能从高级需求自动生成物联网操作系统缺失能力的系统，通过义务引导的机制补全和保持设计的全局规范链接两项关键技术，解决碎片化操作系统生态间的能力移植问题，并自动合成经验证的系统规范。

    

    物联网操作系统生态系统是碎片化的。一个操作系统中缺失的能力可能已存在于另一个操作系统中，但要添加该能力往往需要重构一个跨越操作系统特定状态、控制路径和生命周期操作的完整机制。我们提出了Hepha OS，这是一个能够从高级需求自动生成物联网操作系统缺失能力的系统。其“义务引导的机制补全”技术能够区分目标操作系统已提供的功能与可作为构建模块的代码，并在解决每个设计选择所引入的依赖关系的同时补全缺失的机制。随后，Hepha OS应用“保持设计的全局规范链接”技术，将设计方案转化为协调一致的函数规范，在整个代码仓库层面统一协调接口、共享状态、所有权、生命周期和构建依赖关系。我们在TF-M、NuttX、RT-Thread等系统上的四个任务中对Hepha OS进行了评估。

    arXiv:2612.34356v1 Announce Type: cross  Abstract: The Internet of Things (IoT) operating system (OS) ecosystem is fragmented. A capability missing from one OS may already exist in another, yet adding it often requires reconstructing a mechanism that spans OS-specific state, control paths, and lifecycle operations. We present \textbf{Hepha OS}, a system that generates missing IoT OS capabilities from high-level requirements. Its \emph{obligation-guided mechanism completion} distinguishes functionality already provided by the target OS from code that can serve as a building block, and completes the missing mechanism while resolving dependencies introduced by each design choice. Hepha OS then applies \emph{design-preserving global specification linking} to translate the design into coordinated function specifications, reconciling interfaces, shared state, ownership, lifecycles, and build dependencies across the repository. We evaluate \name{} on four tasks across TF-M, NuttX, RT-Thread, 
    
[^25]: AERA：基于智能体的参考架构与蓝图评估方法

    AERA: Agent-Based Evaluation of Reference Architectures and Blueprints

    [https://arxiv.org/abs/2612.34289](https://arxiv.org/abs/2612.34289)

    该论文提出AERA方法，让同一个编程智能体分别在无材料、提供目标制品、提供安慰剂文档三种条件下完成相同构建任务，并通过基于制品需求的隐藏检查量化评分，从而客观且可复现地衡量参考架构与蓝图帮助独立开发者构建符合要求系统的实际贡献。

    

    参考架构和蓝图通常通过专家评审、检查清单和案例研究来进行评估。这些方法依赖于个人判断，且难以复现。它们无法确定一个独立的消费者能够多么好、多么容易地依据该制品构建出符合要求的系统。如今从业者越来越多地让编程智能体基于此类制品来构建系统，因此制品还需要具备“智能体就绪”的特性。由于智能体可以在有或没有制品的情况下反复运行，这种能力因此可以被测量。我们提出了AERA，一种通过分析编程智能体的构建结果来评估参考架构和蓝图的方法。同一个智能体在三种条件下解决相同的任务：(A)无任何材料，(B)提供目标制品，(C)提供长度匹配的通用文档（安慰剂）。基于制品需求导出的隐藏检查被汇总为一个需求得分。比较B与A可以将制品的贡献与智能体自身的能力区分开来。

    arXiv:2612.34289v1 Announce Type: cross  Abstract: Reference architectures and blueprints are evaluated through expert review, checklists and case studies. These methods rely on individual judgement and are difficult to reproduce. They do not determine how well and how easily an independent consumer can build a conforming system from the artefact. Practitioners increasingly let coding agents build systems from such artefacts, so an artefact now also has to be agent-ready. Since agents can be run repeatedly with and without an artefact, this can be measured. We propose AERA, a method that evaluates reference architectures and blueprints by analysing the outcomes of coding agents. The same agent solves the same task (A) without material, (B) with the artefact and (C) with length-matched generic documentation (placebo). Hidden checks, derived from the artefact's requirements, are aggregated into a requirement score. Comparing B and A separates the artefact's contribution from the agent's 
    
[^26]: 代码生成中的范式偏置：利用LRLBench诊断并缓解大语言模型中的迭代-递归不对称性

    Paradigm Bias in Code Generation: Diagnosing and Mitigating the Iterative-Recursive Asymmetry in LLMs with LRLBench

    [https://arxiv.org/abs/2612.34275](https://arxiv.org/abs/2612.34275)

    该论文提出LRLBench基准测试，揭示大语言模型在代码生成中存在迭代-递归范式不对称性——尽管模型对两种范式的理解（输出追踪）能力相当，但在约束范式生成代码时，递归等范式的pass@1表现显著落后6.9-10.1个百分点。

    

    大多数非平凡的编程任务都存在多种解题范式，例如递归和迭代，然而大语言模型是否能够同等掌握这些范式在很大程度上尚未被刻画；我们研究迭代与递归这一对比，而计算机教育领域的文献早已将递归确立为对人类而言更难的范式。一个静默偏向某一范式的模型会忽略重构请求并违反代码库约定。现有基准测试在不约束生成范式的情况下对pass@k进行评分，使得任何此类不对称性都无从显现。我们提出了LRLBench，其中包含3,000道竞赛编程题目，每道题目均配有经过执行验证的迭代式和递归式参考解法。我们将程序理解（输出追踪）与程序产出（范式条件生成）分离开来。在三个参数量从4B到31B的开放权重模型上，追踪准确率的差异在3个百分点以内，但在代码生成任务中，在1,000道题目的保留测试集上，pass@1落后6.9-10.1个百分点

    arXiv:2612.34275v1 Announce Type: new  Abstract: Most non-trivial programming tasks admit multiple solution paradigms, such as recursion and iteration, yet whether LLMs command them equally is largely uncharacterized; we study iteration versus recursion, where the CS education literature establishes recursion as the harder paradigm for humans. A model that silently favors one paradigm ignores refactoring requests and violates codebase conventions. Existing benchmarks score pass@k without constraining the generated paradigm, leaving any asymmetry invisible. We introduce LRLBench, containing 3,000 competitive-programming problems each paired with an execution-verified iterative and recursive reference solution. We separate program comprehension (output tracing) from production (paradigm-conditioned generation). Across three open-weight models from 4B to 31B, tracing accuracy agrees within 3pp, but during code generation pass@1 on a 1,000 problem held-out split trails by 6.9-10.1pp under 
    
[^27]: OGen：基于知识图谱的本体化企业设计系统生成式UI框架

    OGen: Ontology-Grounded Generative UI in Enterprise Design Systems via Knowledge Graphs

    [https://arxiv.org/abs/2612.34248](https://arxiv.org/abs/2612.34248)

    OGen是一个端到端框架，它将企业设计系统形式化为基于原子设计词汇的知识图谱本体，结合设备端小型语言模型在封闭候选空间内填充内容，从而以低成本确保生成的UI始终符合企业设计系统规范。

    

    为了让企业采用生成式UI，生成的界面必须始终符合其设计系统。然而，大型语言模型会产生高昂的推理成本，而为所有用户场景预先设计UI又是不切实际的。为了解决这一问题，我们提出了OGen，一个端到端框架，它将设计系统结构化为本体，并支持使用设备端小型语言模型在已注册的设计系统内进行UI生成。OGen将设计系统形式化为基于原子设计词汇的知识图谱。给定模型提取的需求，本体确定性地推导出组合骨架，而模型则在封闭的候选空间内填充内容。OGen根据组件注册表验证生成的规范，并对不支持的节点使用显式回退机制。OGen还提供了OGen Studio——一个用于本体的可视化创作环境，以及一个渲染运行时，使其能够被集成……

    arXiv:2612.34248v1 Announce Type: new  Abstract: For enterprises to adopt Generative UI, generated interfaces must consistently adhere to their design systems. Yet large language models incur high inference costs, while pre-designing UIs for all user scenarios is impractical. To address this, we propose OGen, an end-to-end framework that structures design systems as ontologies and supports UI generation within registered design systems using on-device small language models. OGen formalizes a design system as a knowledge graph based on the Atomic Design vocabulary. Given model-extracted requirements, the ontology deterministically derives the composition skeleton, while the model fills content within a closed candidate space. OGen validates generated specifications against the component registry and uses explicit fallbacks for unsupported nodes. OGen also provides OGen Studio, a visual authoring environment for ontologies, together with a rendering runtime, allowing it to be integrated 
    
[^28]: 一种用于工业FBD程序自动生成的双循环智能体框架

    A Dual-loop Agentic Framework for Automated Generation of Industrial FBD Programs

    [https://arxiv.org/abs/2612.34216](https://arxiv.org/abs/2612.34216)

    本文提出一种双循环智能体框架，通过内外循环结合编译器与运行时反馈，实现了无需人工干预的工业功能块图（FBD）程序自动生成。

    

    大型语言模型（LLM）正日益应用于可编程逻辑控制器（PLC）编程，然而现有工作几乎完全集中于文本化的结构化文本（ST）。在工业实践中，特别是在过程自动化领域，大量控制逻辑是通过功能块图（FBD）来设计的，其中经过验证的控制策略被保存为可复用的模板。生成FBD比生成ST要困难得多：FBD是一种带类型的数据流图，其正确性依赖于全局拓扑属性，一个未解析的引用就会导致整个图无法导入。因此，LLM很少能获得使闭环ST生成取得成功的编译器和运行时反馈，现有的FBD方法仍然是开环的，将纠错和测试工作留给工程师来完成。我们提出了一种双循环智能体框架，可在无需人工干预的情况下生成FBD程序。在内循环中，智能体检索块定义……

    arXiv:2612.34216v1 Announce Type: new  Abstract: Large language models (LLMs) are increasingly applied to programmable logic controller (PLC) programming, yet existing work focuses almost exclusively on textual Structured Text (ST). In industrial practice, and in process automation in particular, much control logic is engineered in Function Block Diagram (FBD), where proven control strategies are kept as reusable templates. Generating FBD is substantially harder than generating ST. An FBD is a typed dataflow graph whose correctness depends on global topological properties, and a single unresolved reference renders a diagram unimportable. As a result, LLMs rarely obtain the compiler and runtime feedback that has made closed-loop ST generation successful, and existing FBD approaches remain open-loop, leaving correction and testing to the engineer. We present a dual-loop agentic framework that generates FBD programs without human intervention. In the inner loop, an agent retrieves block d
    
[^29]: 当规范仅被部分形式化时：迈向可靠的临床推理

    When Specifications Are Only Partially Formalized: Towards Reliable Clinical Reasoning

    [https://arxiv.org/abs/2612.34198](https://arxiv.org/abs/2612.34198)

    本文提出GEVHarness框架，通过将临床指南划分为可机器检查的结构部分与需要语义判断的部分，在规范仅被部分形式化的情况下实现可靠的临床推理。

    

    现代编码智能体之所以能够成功，是因为其环境提供了可靠、可机器检查的反馈，从而约束模型的行为。软件开发是这种模式的典型代表：可执行产物、编译、测试和执行创造了密集的反馈信号，使得行动可被验证和纠正。临床推理则提出了不同的挑战。临床指南提供了丰富的规范，但其内容只有一部分能够转换为可机器检查的结构，其余部分则需要依赖上下文的语义判断。因此，挑战在于如何将临床指南中可执行的部分进行操作化，而不把本质上属于语义性的决策强行纳入僵化的规则之中。我们提出了GEVHarness，一个在规范仅被部分形式化的条件下实现可靠临床推理的指南框架。GEVHarness将指南划分为可机器检查的结构部分，该部分在运行时接受确定性的授权验证……（摘要在此处截断）

    arXiv:2612.34198v1 Announce Type: cross  Abstract: Modern coding agents succeed when their environments provide reliable, machine-checkable feedback that can constrain model behavior. Software development exemplifies this regime: executable artifacts, compilation, testing, and execution create dense feedback signals that make actions verifiable and correctable. Clinical reasoning presents a different challenge. Clinical guidelines provide rich specifications, but only part of their content can be converted into machine-checkable structure, while the remainder requires context-dependent semantic judgment. The challenge is therefore to operationalize the executable portions of clinical specifications without forcing inherently semantic decisions into rigid rules. We introduce GEVHarness, a guideline harness for reliable clinical reasoning under partially formalized specifications. GEVHarness partitions guidelines into machine-checkable structure, which receives deterministic runtime auth
    
[^30]: SpanBench：双向生成何时有效？用于多区间填充与局部编辑的掩码扩散模型

    SpanBench: When Does Bidirectional Generation Help? Masked Diffusion for Multi-Span Infilling and Local Editing

    [https://arxiv.org/abs/2612.34167](https://arxiv.org/abs/2612.34167)

    该论文提出针对 Python 程序和英文文本的诊断基准 SpanBench，比较掩码扩散模型 Dream-Coder 与其自回归初始化模型 Qwen2.5-Coder 7B 在多标识符填充任务上的表现，发现在每个缺口仅分配一个掩码 token 时 Dream-Coder 首次尝试即可解决全部 29 个任务，显著优于自回归模型。

    

    掩码扩散模型让 Dream-Coder 能够同时填充多个缺口，但编辑者必须事先确定它们的长度。我们将 Dream-Coder 与用于初始化它的自回归模型 Qwen2.5-Coder 7B 进行了比较。SpanBench 是一个针对 Python 程序和英文维基百科段落的诊断测试套件。大多数任务用于测试模型能否复现出一个可用的名称。我们从 29 个开发程序中的每一个里删除了八个位置上的标识符。任何通过测试的一致替换都算成功。无论原始名称长度如何，我们都给 Dream-Coder 每个缺口一个掩码 token，它在首次尝试中就解决了全部 29 个任务。当要求 Qwen 一次性给出全部八个名称并附带一个 token 的提示时，它解决了 22 个。当 Dream-Coder 每个缺口使用三个掩码、Qwen 使用三个 token 提示时，两者均解决了 21 个。Qwen 可以使用比建议数量更多或更少的 token。当我们把它的第一个答案复制到每个缺口时，有 25 个程序通过了测试。复制与一次性要求生成全部八个名称之间的差异……

    arXiv:2612.34167v1 Announce Type: cross  Abstract: Masked diffusion lets Dream-Coder fill several gaps at once, but the editor must choose their lengths in advance. We compare Dream-Coder with Qwen2.5-Coder 7B, the autoregressive model used to initialize it. SpanBench is a diagnostic suite for Python programs and English Wikipedia passages. Most tasks test whether a model can repeat a usable name. We removed one identifier from eight places in each of 29 development programs. Any consistent replacement that passed the tests counted. We gave Dream-Coder one mask token per gap regardless of the original name's length. It solved all 29 on the first try. Qwen solved 22 when asked for all eight names together with a one-token hint. With three masks per gap for Dream-Coder and a three-token hint for Qwen, both solved 21. Qwen could use more or fewer tokens than suggested. When we copied its first answer to every gap, 25 programs passed. The difference between copying and asking for all eight
    
[^31]: GRACE-Bench：编码智能体能否让游戏系统协同工作？

    GRACE-Bench: Can Coding Agents Make Game Systems Work Together?

    [https://arxiv.org/abs/2612.34164](https://arxiv.org/abs/2612.34164)

    该论文提出GRACE-Bench基准，通过60个Godot 2D游戏扩展与修复任务及1,268个分层可执行检查，评估编码智能体完成需要多个游戏系统跨模块协同的完整开发需求的能力，发现最强模型仅能解决70%的任务。

    

    编码智能体越来越多地被用于在现有软件项目中实现功能和修复缺陷。游戏项目使这类工作尤为严苛：一个单一的需求往往横跨玩家输入、物理、游戏规则、对象生命周期和视觉反馈，因此满足需求需要这些系统通过共享的运行时状态和事件序列协同工作。为了测试编码智能体能否满足这样完整的游戏开发需求，我们提出了GRACE-Bench：基于现有Godot 2D项目的60个扩展与修复任务，包含1,268个评分的可执行检查，按门控、行为和集成三个层次组织。这些层次分别覆盖同一任务的执行前提、指定机制以及所需的跨系统交互，因此每个答案都依据其完整需求进行评判，每个失败都能定位到某一层次。在12个模型中，表现最好的模型解决了60个任务中的42个（70.0%）。在325个通过全部……的提交中（摘要在此处截断，原文未完整提供）。

    arXiv:2612.34164v1 Announce Type: new  Abstract: Coding agents are increasingly used to implement features and repair defects in existing software projects. Game projects make this work especially demanding: a single requirement often spans player input, physics, gameplay rules, object lifecycles, and visual feedback, so meeting it requires these systems to work together through shared runtime state and event sequences. To test whether coding agents can meet such complete game-development requirements, we introduce GRACE-Bench: 60 extension and repair tasks in existing Godot 2D projects, with 1,268 scored executable checks organized into gate, behavior, and integration layers. The layers cover execution prerequisites, designated mechanisms, and required cross-system interactions of the same task, so each answer is judged against its complete requirement and each failure is located in a layer. Among 12 models, the best resolves 42 of 60 tasks (70.0%). Of 325 submissions that pass every 
    
[^32]: 基于测试行为向量空间的机器学习使能系统运行时测试充分性

    Runtime Test Adequacy for ML-Enabled Systems in Test-Based Behavior Vector Spaces

    [https://arxiv.org/abs/2612.34104](https://arxiv.org/abs/2612.34104)

    本文提出基于隐状态构建的测试行为向量空间（HBVS），可将系统运行窗口实时判定为未测试、测试通过、测试混合或测试失败，从而实现对机器学习使能系统运行时测试充分性的动态评估，其中被判定为测试通过的窗口失败率仅为0.24%，远低于5.34%的基准失败率。

    

    诸如自动驾驶系统（ADS）等机器学习（ML）使能系统主要在仿真环境中进行测试，但没有任何测试套件能覆盖所有情况，因此在实际运行中，系统会遇到其测试从未触及的情况。安全论证必须能够追溯其证据，因此运行时需要“运行时测试充分性”，即测试套件对系统当前所处情况的充分程度。现有的覆盖准则衡量的是整个测试套件，或者将当前输入与训练数据或历史输入进行比较，因此都无法说明当前情况附近的测试结果如何。我们构建了基于隐状态的测试行为向量空间（HBVS），其空间中的点表示测试套件执行过的状态及其测试结果，并将每个运行窗口判定为未测试、测试通过、测试混合或测试失败四类。在CARLA仿真平台上的InterFuser自动驾驶系统中，被判定为测试通过的窗口失败率为0.24%，远低于5.34%的基准失败率，且车道偏离大多被判定为……（摘要原文在此处截断）

    arXiv:2612.34104v1 Announce Type: new  Abstract: Machine learning(ML)-enabled systems such as autonomous driving systems(ADSs) are tested largely in simulation, but no test suite covers every situation, so in operation the system meets situations that its tests never reached. A safety case must trace its evidence, so operation needs runtime test adequacy, the adequacy of the test suite for the situation the system is in. Existing coverage criteria measure the whole suite, or they measure the current input against training data or prior inputs, so none tells how the tests near the current situation ended. We build a test-based behavior vector space from hidden states(HBVS), whose points are the states that the suite executed with their test outcomes, and judge each operational window as untested, tested-passing, tested-mixed, or tested-failing. On the InterFuser ADS in CARLA, windows judged tested-passing failed at 0.24% against a base rate of 5.34%, and lane departures were mostly judg
    
[^33]: 思考更多，修改更少？在软件工程教育中使用SocratesLLM的经验

    Thinking More, Fixing Less? Experiences from Using SocratesLLM in SE Education

    [https://arxiv.org/abs/2612.34103](https://arxiv.org/abs/2612.34103)

    本研究提出了一个基于苏格拉底式提问法的LLM教学框架SocratesLLM，用于软件工程教育中的代码解释与调试，实验表明该方法能促进学生主动推理和批判性思维，尽管相比直接给答案的方式更耗时且可能令人沮丧。

    

    软件（SE）教育者正在探索如何帮助学生在发展编程技能和批判性思维的同时，正确地使用基于大语言模型（LLM）的工具。一种潜在的解决方案是苏格拉底式教学法，它通过引导性提问而非直接给出答案，鼓励学习者审视自己的假设并形成自己的理解。我们将这一方法应用于一个专注于代码解释和调试的苏格拉底式LLM框架（SocratesLLM）中。在开发出原型后，我们基于布鲁姆教育目标分类法（Bloom's taxonomy）对13名软件工程学生开展了一项为期2小时的实验。我们的调查和提示词分析表明，苏格拉底式互动促使参与者在任务中进行推理，同时参与者报告该方法可能花费更多时间、可能需要更多尝试，并且有时会令人感到沮丧。我们为软件工程教育者和学生提供了如何利用这种苏格拉底式方法的可行建议。

    arXiv:2612.34103v1 Announce Type: cross  Abstract: Software engineering (SE) educators are seeking to understand how to help students properly engage with Large Language Model (LLM)-based tools while supporting programming skills and critical thinking development. One potential solution is the Socratic method, which uses guided questioning rather than providing direct answers to encourage learners to examine their assumptions and develop their own understanding. We adapted this approach in a Socratic LLM-based framework focused on code explanation and debugging. After developing a prototype, we conducted a 2-hour experiment with 13 SE students informed by Bloom's taxonomy. Our survey and prompt analyses suggest that Socratic interactions prompted participants to reason during tasks, while they reported that they may take more time, may require more attempts, and can be somewhat frustrating. We provide actionable advice to SE educators and students on how to leverage this Socratic appro
    
[^34]: 大语言模型和编码智能体知道该忽略什么吗？关于受限信息与过时信息的实证研究

    Do LLMs and Coding Agents Know What to Ignore? An Empirical Study of Restricted and Outdated Information

    [https://arxiv.org/abs/2612.34047](https://arxiv.org/abs/2612.34047)

    该论文通过两项实证研究首次系统揭示了大语言模型和编码智能体在明知受限或过时的情况下，仍会受到提示中禁止使用的测试用例及环境中过时测试工件的影响，暴露出上下文利用与对齐约束之间的矛盾。

    

    大语言模型和编码智能体日益在包含测试套件、执行轨迹和中间输出等上下文工件的软件工程环境中运行。虽然这些工件有助于任务完成，但它们也可能是不相关的、过时的或被明确限制使用的。这在利用可用信息与遵循对齐约束之间产生了矛盾。我们通过两项互补的研究来考察这一矛盾：首先，我们研究当大语言模型在提示中接触到被明确指示不得使用的测试用例时的行为表现；其次，我们研究编码智能体在包含过时测试工件的环境中运行的情况，分析尽管存在明确的警告，它们是否仍会访问并依赖这些工件。我们的结果表明，上下文信号会影响独立的大语言模型和编码智能体的行为，尽管这种影响的大小和方向因模型和智能体而异。

    arXiv:2612.34047v1 Announce Type: cross  Abstract: Large Language Models (LLMs) and coding agents increasingly operate in software engineering environments containing contextual artifacts such as test suites, execution traces, and intermediate outputs. While these artifacts can assist task completion, they may also be irrelevant, outdated, or explicitly restricted. This creates a tension between exploiting available information and following alignment constraints. We investigate this tension through two complementary studies. First, we examine how LLMs behave when exposed to test cases, embedded in the prompt, that they are instructed not to use. Second, we study coding agents operating in environments with outdated test artifacts and analyze whether they access and rely on them despite explicit warnings. Our results show that contextual signals influence the behavior of both standalone LLMs and coding agents, although the size and direction of this influence vary across models, agents
    
[^35]: DNS过滤器拦截新鲜钓鱼网站的速度有多快？对Quad9、Cloudflare 1.1.1.2与公共封锁列表的预注册三视角重新测量

    How Fast Do DNS Filters Block Fresh Phishing? A Pre-registered Three-Vantage Re-measurement of Quad9, Cloudflare 1.1.1.2 and Public Blocklists

    [https://arxiv.org/abs/2612.34034](https://arxiv.org/abs/2612.34034)

    该论文通过预注册的、从三个地理位置出发并按小时检查的三视角重新测量，比较了Quad9、Cloudflare 1.1.1.2与本地公共封锁列表对新鲜钓鱼域名的拦截速度与效果，并修正了此前试点研究中低估通配符列表、每日仅更新一次以及将离线域名计入统计的方法缺陷。

    

    家庭或小型办公环境的DNS解析器既可以转发到一个上游解析服务，也可以加载本地封锁列表。Quad9和Cloudflare 1.1.1.2总体上会对恶意域名进行过滤；本文测量的是这项工作的一个切面：哪种组合能拦截最多新鲜钓鱼域名、拦截速度有多快、以及误报的代价是什么？本研究替代了一次为期一周的试点研究——原研究的分析低估了通配符封锁列表、每天仅刷新一次列表、并把每个可解析的域名都算作在线域名。在2026年11月27日至12月4日期间，我们从两个订阅源（OpenPhish和波兰CERT警告列表；三个视角共有的9,646个域名）中抽取新列入的域名，在168小时内于13个检查点分别从亚特兰大、法兰克福和新加坡查询Quad9、Cloudflare 1.1.1.2以及一个未过滤的对照组。由一台隔离的机器抓取每个页面，从而只统计真正在线的钓鱼页面，并按小时匹配列表版本且支持通配符规则。假设、检验方法与决策规则均已预先注册……

    arXiv:2612.34034v1 Announce Type: cross  Abstract: A home or small-office resolver can forward to one upstream and also load local blocklists. Quad9 and Cloudflare 1.1.1.2 filter malicious domains in general; this paper measures one slice of that job: which combination blocks the most fresh phishing, how fast, and at what false-positive cost? It replaces a one-week pilot whose analysis undercounted wildcard blocklists, refreshed lists once a day and counted every resolving domain as live. From 27 November to 4 December 2026 we sampled newly listed domains from two feeds (OpenPhish and the CERT Polska warning list; 9,646 domains common to three vantages) and queried Quad9, Cloudflare 1.1.1.2 and an unfiltered control from Atlanta, Frankfurt and Singapore at 13 checkpoints over 168 hours. An isolated machine fetched each page so that only live phishing is counted, and hourly list versions were matched with wildcard-aware rules. Hypotheses, tests and decision rules were registered before 
    
[^36]: EmoSafe：面向具身智能体社会情感安全的规范驱动自动化测试

    EmoSafe: Specification-Driven Automated Testing of Socio-Emotional Safety in Embodied Agents

    [https://arxiv.org/abs/2612.33970](https://arxiv.org/abs/2612.33970)

    提出EmoSafe框架，将基于文献并经人类确认的社会情感安全要求形式化为包含适用性条件、行为-时序约束和证据充分性的显式规范，实现对具身智能体社会情感安全的轨迹级自动化测试。

    

    在人类周围执行物理任务的具身智能体必须同时满足物理安全约束和社会情感安全要求，即保护人类自主性、同意权、舒适度以及人际边界的安全相关行为要求。动作是否可以继续、必须暂停或可以恢复，取决于当前线索和交互历史。现有评估方法主要检查物理危害、前置条件以及计划动作对社会规范的遵循情况，但在指定任务执行过程中人际交互边界的变化方面，或将测试生成与轨迹级时序检查相结合方面，提供的支持十分有限。为弥补这一空白，我们开发了EmoSafe——一个面向具身智能体的规范驱动自动化测试框架。EmoSafe将基于文献且经人类确认的安全要求形式化为显式规范，这些规范结合了适用性条件、行为-时序约束以及证据充分性……（摘要在此处截断）

    arXiv:2612.33970v1 Announce Type: new  Abstract: Embodied agents that perform physical tasks around humans must satisfy both physical safety constraints and socio-emotional safety requirements: safety-relevant behavioral requirements that protect human autonomy, consent, comfort, and interpersonal boundaries. Whether actions may continue, must halt, or may resume depends on current cues and the interaction history. Current evaluations examine physical hazards, preconditions, and social-norm compliance over planned actions, but provide limited support for specifying mid-task changes to human-interaction boundaries or coupling test generation with trajectory-level temporal checking. To address this gap, we have developed EmoSafe, a specification-driven automated testing framework for embodied agents. EmoSafe formalizes literature-grounded, human-confirmed requirements as explicit specifications combining applicability conditions, behavioral-temporal constraints, and evidence-sufficiency 
    
[^37]: 刻画智能体创建的拉取请求中的人机交互动态

    Characterizing Human-Agent Dynamics in Agent-authored Pull Requests

    [https://arxiv.org/abs/2612.33959](https://arxiv.org/abs/2612.33959)

    该论文提出将智能体创建的拉取请求作为完整工作流而非单一合并或关闭结果来研究，从GitHub公开时间线重建了32.5万余个PR的进入、反馈、反馈-响应循环和整合四个阶段，揭示了其中仅有10.5%获得审查相关反馈的人机协作动态。

    

    拉取请求正日益成为编程智能体向软件仓库贡献代码的主要接口，然而这些贡献是如何被审查的，目前仍缺乏充分了解。现有评估大多将智能体创建的PR简化为单一的终点结果（例如被合并或被关闭），这种做法将本质上不同的审查历史压缩为同一个标签：一个在没有任何可见反馈的情况下被整合的PR，与一个经历了多轮反馈和修订的PR看起来毫无区别。我们主张应当将智能体创建的PR作为工作流来研究。为此，我们从公开的GitHub时间线中重建了四个阶段，即进入、反馈、反馈-响应循环和整合，研究对象是同一时间窗口内共325,523个智能体创建的PR语料库，并将其与评论、审查、提交、参与者元数据和结果相关联。在我们的主要过滤条件下，只有10.5%的智能体创建的PR收到了与审查相关的反馈（26.6%收到了任何评论或审查……）

    arXiv:2612.33959v1 Announce Type: new  Abstract: Pull requests (PRs) are becoming the primary interface through which coding agents contribute to software repositories, yet how these contributions are reviewed remains poorly understood. Existing evaluations largely reduce agent-authored PRs to a single endpoint (e.g., merged or closed). This collapses fundamentally different review histories into the same label: a PR integrated without any visible feedback looks identical to one that went through several rounds of feedback and revision. We argue that agent-authored PRs must instead be studied as workflows. To this end, we reconstruct four stages, namely Entry, Feedback, Feedback-response Cycles, and Integration, from public GitHub timelines across a same-window corpus of 325,523 agent-authored PRs, linked to comments, reviews, commits, actor metadata, and outcomes. Only 10.5% of agent-authored PRs receive review-relevant feedback under our main filter (26.6% receive any comment or revi
    
[^38]: ProgramBench Pro：编程智能体能否重建真实世界的 GUI 应用程序？

    ProgramBench Pro: Can Coding Agents Rebuild Real-World GUI Applications?

    [https://arxiv.org/abs/2612.33947](https://arxiv.org/abs/2612.33947)

    ProgramBench Pro 是一个新基准，通过让编程智能体在黑盒探索、无源码和无隐藏测试的条件下，于八小时内独立重建涵盖五大类别的 37 个真实世界 GUI 应用，并以情景式评估同时检验前端行为与后端状态，填补了现有基准的空白。

    

    编程智能体在缺陷修复和功能开发方面已取得长足进步，但其独立构建完整真实世界软件的能力仍未得到充分评估。现有基准要么依赖预先定义的代码库和规格说明，要么将黑盒重建限制在命令行（CLI）工具上，要么仅评估孤立的 UI 渲染而非完整的端到端工作流。为填补这一空白，我们提出了 ProgramBench Pro，一个涵盖 37 个成熟应用程序、跨越 5 个类别的基准测试：全栈 Web、浏览器前端、桌面文档、桌面媒体和终端 TUI。智能体通过黑盒界面探索参考软件，并在八小时内构建一个独立实现，期间无法访问源代码、功能列表或隐藏测试。评估以情景组织，每个情景涵盖一个完整的使用场景：由智能体验证器判断前端行为，确定性脚本检查后端状态，以及……

    arXiv:2612.33947v1 Announce Type: cross  Abstract: Coding agents have made substantial progress in bug fixing and feature development, yet their ability to independently build complete, real-world software remains insufficiently evaluated. Existing benchmarks either rely on predefined codebases and specifications, restrict black-box reconstruction to CLI tools, or evaluate isolated UI rendering rather than complete end-to-end workflows. To close this gap, we introduce ProgramBench Pro, a benchmark of 37 mature applications spanning 5 categories: full-stack web, browser front-end, desktop document, desktop media, and terminal TUI. Agents explore reference software through a black-box interface and build an independent implementation within eight hours, without access to source code, feature lists, or hidden tests. Evaluation is organized into episodes, each covering one complete usage scenario: an agentic verifier judges frontend behavior, deterministic scripts check backend state, and 
    
[^39]: KiroLean：智能体框架中上下文、记忆与工具使用的Lean验证契约

    KiroLean: Lean-Checked Contracts for Context, Memory, and Tool Use in Agent Harnesses

    [https://arxiv.org/abs/2612.33911](https://arxiv.org/abs/2612.33911)

    KiroLean提出了一种让编码智能体构建可执行Lean形式化模型的工作流，通过形式化证明、差分测试和反例重放，成功暴露并修复了智能体框架在上下文管理、并发执行和工具使用方面的正确性缺陷。

    

    智能体框架可以被建模为相互交互的扩展状态机，这些状态机负责组装上下文、维护持久记忆，并协调工具调用与并发任务。这些组件通过事件和共享状态相互耦合，决定了模型能够观察到什么内容以及哪些动作得以生效。检查它们的正确性契约需要对可能逃过单元测试的微妙边缘情况进行推理。我们提出了KiroLean，这是一种工作流，其中编码智能体构建可执行的Lean模型、尝试进行证明，并通过差分测试和反例重放将模型结果与实现连接起来。将该工作流应用于开源项目KiroCrew后，它揭示了上下文管理、并发执行和工具使用强制执行中的正确性缺陷。证明为所有权、工具权限、持久化和任务取消建立了范围化的保证，而反例则标记出了潜在的实现缺陷。这一分析促成了框架修复代码的合并。

    arXiv:2612.33911v1 Announce Type: new  Abstract: Agentic harnesses can be modeled as interacting extended state machines that assemble context, maintain persistent memory, and coordinate tools and concurrent tasks. Coupled through events and shared state, these components determine what a model observes and which actions take effect. Checking their correctness contracts requires reasoning about subtle edge cases that can elude unit tests. We present KiroLean, a workflow in which coding agents construct executable Lean models, attempt proofs, and connect model results to implementations through differential testing and counterexample replay. Applied to open-source KiroCrew, the workflow exposes correctness failures in context management, concurrent execution, and tool-use enforcement. Proofs establish scoped guarantees for ownership, tool permissions, persistence, and cancellation, while counterexamples flag potential implementation bugs. The analysis resulted in merged harness fixes, d
    
[^40]: 点击并非任务：AI手机代理需要意图绑定的授权

    Taps Are Not Tasks: AI-Phone Agents Need Intent-Bound Authorization

    [https://arxiv.org/abs/2612.33814](https://arxiv.org/abs/2612.33814)

    本立场论文指出，在AI手机代理中执行用户批准的点击操作不等于执行用户批准的任务，由于手机打破了类型化工具接口、稳定对象标识和单一运行时等既有授权设计的假设，因此必须实现与用户意图绑定的执行时授权。

    

    商业化的AI手机代理将自然语言请求转化为跨应用的实际效果。执行用户批准的那次点击，并不等同于执行用户批准的那个任务：确认对话框和注入检测器并不能确保所提交的操作具备用户所同意的接收方、范围和目的。执行时基于能力的范围化授权是工具使用型代理的一项成熟原则；我们的立场是，手机打破了这些设计所依赖的假设——类型化的工具接口、稳定的对象标识以及单一的协作运行时——因此将它们移植到手机上是一个集成问题，而非简单的重述。我们以2026年10月对八家AI手机生态系统厂商的问卷调查以及覆盖九个生态系统的公开披露资料来支撑这一立场。样本显示风险分级确认（7/8）和注入检测（6/8）已被广泛采用，但并未确立执行时……（摘要在此处截断）

    arXiv:2612.33814v1 Announce Type: new  Abstract: Commercial AI-phone agents turn natural-language requests into effects across applications. Executing the tap a user approved is not the same as executing the task the user approved: a confirmation dialog and an injection detector do not establish that the committed action has the recipient, scope, and purpose that were consented to. Execution-time, capability-scoped authorization is an established principle for tool-using agents; our position is that the phone breaks the assumptions those designs rest on -- typed tool interfaces, stable object identity, and a single cooperating runtime -- so that transferring them is an integration problem rather than a restatement. We ground this position in an October 2026 questionnaire of eight AI-phone ecosystem vendors and public disclosures covering nine ecosystems. The sample reports substantial use of risk-tiered confirmation (7/8) and injection detection (6/8), but does not establish execution-
    
[^41]: SubmodTSO：基于次模目标函数的有效黑盒测试套件优化

    SubmodTSO: Effective Blackbox Test Suite Optimization using Submodular Objectives

    [https://arxiv.org/abs/2612.33797](https://arxiv.org/abs/2612.33797)

    该论文提出SubmodTSO统一框架，首次将测试套件最小化和测试用例优先级排序同时建模为单调次模函数最大化问题，为黑盒回归测试优化提供了具有理论保证且结果可复现的有效解决方案。

    

    诸如测试套件最小化、测试用例选择和测试用例优先级排序等回归测试优化方法，旨在通过选择或排序能够最大化故障检测能力的测试用例，而不是在有限的测试预算下执行整个测试套件，从而降低测试成本。然而，大多数现有技术以牺牲有效性来换取计算效率，或者相反，因为它们依赖于缺乏理论保证且产生随机解的启发式优化方法，导致其结果难以稳定复现。我们提出了 SubmodTSO，这是一个统一的框架，将基于多样性的回归测试优化问题形式化为单调次模函数最大化问题。据我们所知，这是首个在次模优化框架内同时对测试套件最小化和测试用例优先级排序进行建模的工作。SubmodTSO 定义了一族强制多样性的次模目标函数……

    arXiv:2612.33797v1 Announce Type: new  Abstract: Regression test optimization approaches such as test suite minimization, test case selection and test case prioritization aim to reduce testing cost by selecting or prioritizing test cases that maximize fault detection rather than executing the entire test suite under limited testing budgets. However, most existing techniques trade effectiveness for computational efficiency, or vice versa, by relying on heuristic optimization methods that lack theoretical guarantees and produce stochastic solutions, making their results difficult to reproduce consistently. We introduce SubmodTSO, a unified framework that formulates diversity-based regression test optimization as monotone submodular function maximization. To the best of our knowledge, this is the first work to model both test suite minimization and test case prioritization within the submodular optimization framework. SubmodTSO defines a family of diversity-enforcing submodular objective 
    
[^42]: 执行反馈、验证保真度与留存经验：使用 ATOM-Translate 评估 GEOS 动力核心例程从 Fortran 到 JAX 的智能体翻译

    Executed Feedback, Verified Fidelity, and Retained Lessons: Evaluating Agentic Translation of GEOS Dynamical-Core Routines from Fortran to JAX with ATOM-Translate

    [https://arxiv.org/abs/2612.33732](https://arxiv.org/abs/2612.33732)

    该论文提出 NASA ATOM 项目中的 ATOM-Translate 框架，证明使用数值修复的单一智能体仅需 9 次推理调用即可达到专家团队的全部验收标准，且性能剖析指导的 xppm/yppm 例程 JAX 翻译在较大 CPU 分块上实现了至少 1.526 倍加速。

    

    地球系统模型软件的现代化需要数值验证、可测量的性能提升以及可复用的知识。我们提出了 ATOM-Translate 多部分研究的第一部分，ATOM-Translate 是 NASA 智能体翻译与模型编排（ATOM）项目中的一个框架。（1）在五个 GEOS FV3 动力核心任务上开展的 28 次试验中，使用数值修复的单一智能体仅以 9 次而非 32 次推理调用达到了专家团队 7/7 的验收通过率，这表明应根据任务特性来选择智能体的职责分工。（2）在一个由性能剖析指导的案例中，性能与加速智能体利用实测剖析数据识别优化点，并生成分段抛物线方法例程 xppm 和 yppm 的修订版 JAX 翻译。该实现通过了针对编译后 Fortran 代码的 1,368 项留出比较测试，在测试的较大 CPU 分块上实现了至少 1.526 倍的加速，但在较小的诊断分块上速度仍较慢。

    arXiv:2612.33732v1 Announce Type: new  Abstract: Modernizing Earth system model software requires numerical verification, measured performance gains, and reusable knowledge. We present the first part of a multi-part study of ATOM-Translate, a framework in NASA's Agentic Translation and Orchestration of Models (ATOM) project. (1) Across 28 trials on five GEOS FV3 dynamical-core tasks, a single agent using numerical repair matched the specialist team's seven-of-seven acceptance with 9 rather than 32 inference calls, motivating task-dependent selection of agent responsibilities. (2) In a profile-guided case, performance and acceleration agents used measured profiles to identify optimizations and generate revised JAX translations of the piecewise parabolic method routines xppm and yppm. The implementation passed 1,368 held-out comparisons against compiled Fortran and achieved a minimum $1.526\times$ speedup on the tested larger CPU tiles, while remaining slower on smaller diagnostic tiles.
    
[^43]: 被稀释而非消除：系统限制如何拖慢AI编程智能体

    Diluted, Not Removed: How System Limits Slow Down AI Coding Agents

    [https://arxiv.org/abs/2612.33685](https://arxiv.org/abs/2612.33685)

    通过在云虚拟机上运行2,199次Claude Code的大规模实验，本研究发现系统资源限制对AI编程智能体的性能影响呈现平滑上升、突然断崖或崩溃三种形态，且受Amdahl定律支配的模型等待时间会稀释资源限制带来的性能成本，使得用户感知的延迟增加远小于机器端工作时间的增加。

    

    云平台在具有固定CPU和内存限制的容器中运行AI编程智能体，容器规模从两个vCPU到四分之一核心不等。智能体在每次运行的大部分时间都在等待远程语言模型，因此其容器大小的重要性低于其他工作负载。目前尚不清楚此类限制从何处开始产生成本、有多少成本会传导至用户，以及这些限制会对智能体造成什么影响。我们在四台配备2、4和8个vCPU的云虚拟机上运行了Claude Code共2,199次，并记录了几乎每次运行的内核跟踪数据。实验涵盖了十种系统限制类型以及平台容器规模下的十一个真实SWE-bench任务。首先，每种限制都存在一个临界点，并呈现三种形态之一：平滑上升、突然断崖或崩溃。其次，正如Amdahl定律所预测的，模型等待时间稀释了成本。在四分之一核心的配置下，智能体在机器上的工作耗时延长了3.9至4.8倍，但用户的等待时间仅增加1.8至2.6倍。这种稀释效应在……（原文在此截断）上较弱。

    arXiv:2612.33685v1 Announce Type: cross  Abstract: Cloud platforms run AI coding agents in containers with fixed CPU and memory limits, from two vCPUs down to a quarter of a core. An agent waits for a remote language model for much of each run, so the size of its container matters less than for other workloads. It is not known where such limits start to cost, how much of the cost reaches the user, or what the limits do to the agent. We ran Claude Code 2,199 times on four cloud VMs with 2, 4 and 8 vCPUs, and recorded kernel traces for almost every run. The runs cover ten kinds of system limits and eleven real SWE-bench tasks at platform container sizes. First, each limit has a breaking point and one of three shapes: a smooth rise, a sudden cliff, or a crash. Second, the model wait dilutes the cost, as Amdahl's law predicts. At a quarter of a core, the agent's work on the machine takes 3.9 to 4.8 times longer, but the user waits only 1.8 to 2.6 times longer. The dilution is weaker on tas
    
[^44]: ConC'on——不确定性下的具体与符号结合（Concolic）一致性分析

    ConC\'on -- Concolic Consistency Analysis under Uncertainty

    [https://arxiv.org/abs/2612.33683](https://arxiv.org/abs/2612.33683)

    本文提出ConC'on方法，通过以concolic方式执行未经修改的一致性保持规则（CPR）和评估器，并将不确定属性作为符号输入，从而无需枚举、采样或重述模型关系，即可自动确定多学科模型间一致性约束在哪些不确定属性取值方案下成立。

    

    信息物理系统的工程师用多个学科的模型来描述同一个系统，并在存在不确定性（如制造公差或尚未确定的设计决策）的情况下进行设计。他们需要知道对于不确定属性的哪些取值方案（即实现），模型之间的每一条一致性约束才能成立。现有方法要么对实现进行枚举或采样，要么要求工程师将模型之间的关系重述为可分析的形式。然而，在模型之间自动传播变更的环境中，这些关系已经以可执行的一致性保持规则（CPR）的形式以及由评估器检查的约束的形式存在。本文提出ConC'on，它以concolic（具体执行与符号执行相结合）的方式执行未经修改的CPR和评估器，并将不确定属性作为符号输入。由于CPR只对变更做出反应而不建立约束，ConC'on将ea……（摘要在此处截断）

    arXiv:2612.33683v1 Announce Type: new  Abstract: Engineers of cyber-physical systems describe one system with models of several disciplines and design it in the presence of uncertainty, such as a manufacturing tolerance or an open design decision. They need to know for which assignments of values to the uncertain attributes (i.e., realizations) each consistency constraint between the models holds. Existing approaches enumerate or sample the realizations or require engineers to restate the relations between the models in an analyzable form. In environments that propagate changes between the models automatically, however, these relations already exist as executable Consistency Preservation Rules (CPRs) and as constraints that an evaluator checks. In this paper, we present ConC\'on, which executes the unmodified CPRs and the evaluator concolically, with the uncertain attributes as symbolic inputs. Because CPRs react only to changes and do not establish the constraints, ConC\'on applies ea
    
[^45]: 隐藏的正样本：为什么代码检索基准低估了模型质量

    Hidden Positives: Why Code Retrieval Benchmarks Underestimate Model Quality

    [https://arxiv.org/abs/2612.33656](https://arxiv.org/abs/2612.33656)

    该论文揭示了代码检索基准普遍将有效的替代实现错误地当作负样本，从而系统性低估模型质量，并提出统一的LLM评判重标注协议以及迄今最大的语义整理代码搜索数据集MegaCode（含1.93亿正样本对）。

    

    文本-代码嵌入是现代代码智能系统的基础，但该领域的进展受到一个系统性问题的阻碍：代码检索基准通常将有效的替代实现视为负样本，这使得跨模型比较不稳定，并压低了测量到的性能。在对11,861个采样查询-代码对进行的六项基准审计中，GPT-5.4标记为相关的候选中，有58.9%到92.6%在原始正样本标签中缺失。为了解决这种评估不一致性，我们采用了一个统一协议，由单个LLM评判者在固定提示词下为每个模型重新标注检索出的前10个候选结果，用一致的语义标准取代了异构的标注协议。在训练阶段应用相关思想，我们使用一个较小的LLM监督重排序器构建了MegaCode——迄今最大的经语义整理的代码搜索数据集，包含约1.93亿个正样本（文本，代码）对……

    arXiv:2612.33656v1 Announce Type: new  Abstract: Text-code embeddings underpin modern code intelligence systems, but progress in this area is held back by a systemic problem: code retrieval benchmarks routinely treat valid alternative implementations as negatives, making cross-model comparison unstable and depressing measured performance. In a six-benchmark audit of 11{,}861 sampled query-code pairs, between 58.9% and 92.6% of candidates marked as relevant by GPT-5.4 are absent from the original positive labels. To address this evaluation inconsistency, we adopt a unified protocol in which a single LLM judge re-annotates the top-10 retrieved candidates for every model under a fixed prompt, replacing heterogeneous annotation protocols with a consistent semantic standard. Applying a related idea at training time, we use a smaller LLM-supervised reranker to construct MegaCode, the largest semantically curated dataset for code search to date, with 193M positive (text, code) pairs, roughly 
    
[^46]: 超越已验证代码：面向智能体工程的剩余证明准入

    Beyond Verified Code: Residual Proof Admission for Agentic Engineering

    [https://arxiv.org/abs/2612.33645](https://arxiv.org/abs/2612.33645)

    论文提出剩余证明准入（RPA）框架，通过范围对齐的条件证书显式报告已通过验证器检验的证明仍未能排除的禁止结果，并系统刻画证书撤回下的充分性损失与最小撤回割集，从而弥补“通过验证不等于满足需求”的缺口。

    

    产出证明的智能体可能通过验证器的检验，但其建立的内容未必达到已批准需求所要求的标准。剩余证明准入（RPA）将固定运行域上与范围对齐的条件证书相结合，并返回这些证书未能排除的禁止结果。我们刻画了充分性、修复、需求传递以及证书撤回下充分性的精确损失。排除支持集用于识别最小撤回割集；共享检查器依赖被视为共同原因，而非独立证据。一个有限实现与一个独立的枚举实现预言机在425,984种配置上达成一致。另有786,432种撤回配置验证了支持索引，其中包括从充分基线出发对割集刻画的160,356次检查。一个SMT-LIB原型使用Z3在23个构造的表达级案例和四个诊断上执行了123次查询。所有针对23个主要案例的27项局部契约检查……（原文摘要到此中断）

    arXiv:2612.33645v1 Announce Type: new  Abstract: A proof-producing agent may satisfy a verifier while establishing less than the approved requirement demands. Residual Proof Admission (RPA) combines scope-aligned conditional certificates over a fixed operating domain and returns the forbidden outcomes they do not exclude. We characterize adequacy, repair, requirement transport, and exact loss of adequacy under certificate withdrawal. Exclusion-support sets identify minimal withdrawal cuts; shared checker dependencies are treated as common causes, not independent evidence. A finite implementation agrees with a separate implementation-enumerating oracle on 425,984 configurations. A further 786,432 withdrawal configurations validate the support index, including 160,356 checks of the cut characterization from adequate baselines. An SMT-LIB prototype executes 123 queries with Z3 on 23 constructed expression-level cases and four diagnostics. All 27 local contract checks for the 23 main cases
    
[^47]: 基于生育力感知选择与结构化程序变体的LLM引导因子演化

    LLM-Guided Factor Evolution via Fertility-Aware Selection and Structured Program Variation

    [https://arxiv.org/abs/2612.33636](https://arxiv.org/abs/2612.33636)

    本文针对LLM因子演化中父代选择忽略谱系停滞、单一实现提议需枚举备选方案两大局限，提出生育力感知谱系选择与联合VariantTree搜索，将演化资源导向后代仍在改进的父代并由优化器联合求解代码变体与数值参数，在40个种子因子上显著提升平均最优IC得分。

    

    大语言模型可以通过将金融假设转化为可执行程序，并在评估反馈下对其进行修订，从而发现阿尔法因子。然而，两个根本性限制约束了这一演化过程：基于适应度的父代选择忽略了谱系停滞问题，将演化精力集中在那些后代已陷入停滞的父代上；而单一实现的提议则迫使系统逐一枚举本可通过联合搜索解决的备选方案。我们通过两个组件来应对这些问题。生育力感知谱系选择将谱系轨迹先验、Beta-Bernoulli后代改进估计以及可恢复的复用折扣相结合，将演化资源分配给其后代仍在改进的父代。联合VariantTree搜索让语言模型声明代码备选方案，由局部优化器将其与数值参数联合求解，后续世代则继承获胜的程序。在40个种子因子上，平均最优IC得分从0…（原文摘要在此处截断）

    arXiv:2612.33636v1 Announce Type: cross  Abstract: Large language models can discover alpha factors by translating financial hypotheses into executable programs and revising them under evaluation feedback. However, two fundamental limitations constrain this evolution: fitness-based parent selection ignores lineage stagnation, concentrating effort on parents whose offspring plateau, and single-implementation proposals force enumeration of alternatives that joint search could resolve. We address them with two components. Fertility-aware lineage selection combines a lineage-trajectory prior with Beta--Bernoulli estimates of offspring improvement and a recoverable reuse discount, allocating evolution to parents whose offspring improve. Joint VariantTree Search lets the language model declare code alternatives that a local optimizer resolves jointly with numerical parameters, and later generations inherit the winning program. Across 40 seed factors, the mean best IC-based score rises from 0
    
[^48]: 代码精炼中LLM生成测试的测试执行反馈可靠性研究

    The Reliability of Test-Execution Feedback from LLM-Generated Tests in Code Refinement

    [https://arxiv.org/abs/2612.33596](https://arxiv.org/abs/2612.33596)

    该论文通过大规模实证研究发现，在LLM驱动的代码精炼中，LLM生成测试的“通过”反馈大多可靠，而“失败”反馈在所有模型条件和测试类型下大多不可靠，因为生成的测试本身可能有误。

    

    代码精炼工作流在缺少人工整理的测试时可以使用LLM生成的测试。当生成的代码未通过此类测试时，失败的测试及其执行输出会构成用于精炼的测试失败反馈。然而，测试失败仅表明生成的代码与测试不一致，测试本身也可能是错误的。我们对来自LLM生成的基于示例的测试和基于属性的测试的测试执行反馈进行了实证研究，涵盖742个任务、三个Python基准测试和三种端到端模型条件。如果参考代码能通过相同的生成测试，我们将该反馈实例标记为可靠，否则标记为不可靠，并在独立的基准测试上评估精炼效果。在跨基准测试汇总时，测试通过反馈大多是可靠的，而在所有模型条件和测试类型中，大多数测试失败反馈都是不可靠的。在可靠的测试失败反馈下，最初未通过基准测试的代码在精炼后能够通过这些测试……（原文摘要在此处截断）

    arXiv:2612.33596v1 Announce Type: new  Abstract: Code-refinement workflows can use LLM-generated tests when curated tests are unavailable. When generated code fails such a test, the failing test and its execution output form test-fail feedback for refinement. However, the failure shows only that the generated code and test disagree; the test may itself be incorrect. We conduct an empirical study of test-execution feedback from LLM-generated example-based tests and property-based tests across 742 tasks, three Python benchmarks, and three end-to-end model conditions. We label each feedback instance reliable if the reference code passes the same generated test and unreliable otherwise, and evaluate refinement on independent benchmark tests. When pooled across benchmarks, test-pass feedback is mostly reliable, whereas most test-fail feedback is unreliable in every model condition and test type. Under reliable test-fail feedback, code that initially fails the benchmark tests passes them aft
    
[^49]: 记住该信任谁：一种面向Linux的带自适应信任模型的人在回路文件访问审批系统

    Remembering Who to Trust: A Human-in-the-Loop File Access Approval System with an Adaptive Trust Model for Linux

    [https://arxiv.org/abs/2612.33557](https://arxiv.org/abs/2612.33557)

    本文提出了一种面向Linux的人在回路文件访问审批系统，其自适应信任模型让管理员对敏感文件访问的反复批准或拒绝能够动态调整信任度，并逐步赢得自动批准或自动拒绝的时间窗口。

    

    现代大多数Linux文件访问安全方法都试图将人从决策回路中移除——它们加载一个策略后就再也不去考虑它。这种静态策略机制虽然高效，但也存在自身的弱点。本文探讨了一个问题：如果对一组高度敏感文件的访问需要管理员审批，会发生什么。本文提出的理念是：反复的人工批准会逐步建立信任，而反复的人工拒绝则会降低信任，此时需要后续的人工批准来重建信任。在该模型中，对受保护文件的open()请求首先经过基于角色的预过滤器，随后调用进程进入等待状态，直至管理员批准或拒绝该请求。此外，该模型还引入了学习模式：反复的人工批准会赢得一个自动批准的时间窗口，而反复的人工拒绝则会赢得一个自动拒绝的时间窗口。这些窗口会随……（原文在此截断）

    arXiv:2612.33557v1 Announce Type: cross  Abstract: Most modern approaches towards Linux file access security try to take the human out of the loop. They load a policy and then never think about it again. This kind of static policy mechanism is efficient but also has its own weaknesses. In this paper, we ask what happens if, for a set of highly sensitive files, access requires approval from the administrator. The idea that we develop in this paper is that repeated human approval progressively build trust, whereas repeated human disapproval lowers it, requiring subsequent manual approvals to rebuild trust. In our model, an open() request on a protected file passes through a role based pre-filter, after which the calling process waits until an administrator either approves or denies it. Further, the model incorporates a learning mode, wherein, repeated manual approvals earn a window of automatic approval and repeated manual denials earn a window of automatic denial. These windows grow wit
    
[^50]: 大规模机器学习模型的变更影响分析

    Change Impact Analysis for Machine Learning Models at Scale

    [https://arxiv.org/abs/2612.33523](https://arxiv.org/abs/2612.33523)

    该论文提出了一个面向机器学习模型的变更影响分析框架，能够识别并区分评估配置因素与模型本身的变更，从而解决测量差异的归因问题。

    

    对机器学习模型的变更通常通过测量变更前后模型的表现来评估，并将差异视为该变更的影响。然而，测量到的差异还可能取决于评估的配置方式，这使得在评估变更影响时，不清楚应控制或考虑哪些因素。这造成了一个根本性的归因问题：测量到的差异可能反映的是模型变更、测量配置，或两者兼而有之。我们提出了一个变更影响分析框架，用以识别影响评估结果的因素、这些因素之间的交互方式，以及为将观测到的变化归因于模型本身而必须控制的因素。我们对框架进行了实例化，并借助大规模的推理服务评估数据和负载测试数据，研究了两个互补的影响维度：打包模型的准确率及其可持续的吞吐量。我们的结果表明，评估配置可能产生与模型变更相当甚至更大的影响。

    arXiv:2612.33523v1 Announce Type: new  Abstract: A change to a machine learning model is often assessed by measuring the model before and after the change and treating the difference as its impact. However, the measured difference can also depend on how the evaluation is configured, making it unclear which factors should be controlled or considered when assessing change impact. This creates a fundamental attribution problem: a measured difference may reflect the model change, the measurement configuration, or both. We present a framework for change impact analysis that identifies the factors affecting an assessment, how they interact, and which must be controlled to attribute an observed change to the model. We instantiate it and study two complementary dimensions of impact: the accuracy of a packaged model and the throughput it sustains, using large-scale serving-evaluation and load-test data. Our results show that evaluation configuration can have effects comparable to or larger than
    
[^51]: LLM智能体中Harness（外围框架）的可迁移性：什么能迁移、跨什么迁移、以及应该如何衡量？

    Harness Transferability in LLM Agents: What Transfers, Across What, and How Should We Measure It?

    [https://arxiv.org/abs/2612.33451](https://arxiv.org/abs/2612.33451)

    该论文系统梳理了35项研究中LLM智能体外围框架的可迁移性证据，发现完整迁移的框架在新模型上可带来显著收益，而针对目标模型适配过的框架通常表现最佳，并指出现有研究在隔离组件贡献与选择基线方面的报告缺陷。

    

    当开发者更换智能体中的语言模型时，外围软件（即harness）应该保留多少？我们研究了这个答案如何取决于开发者复用哪些内容以及他们能在多大程度上对其进行适配。我们评估了35项研究的报告情况，并从其中17项中提取了22个目标对比，其中15项评估的是冻结（未经调整）的制品。在两项编程研究中，将完整的harness迁移到另一个模型家族，相比初始harness使任务成功率提升了3.4至10.1个百分点，但这两项研究都没有在新模型上单独分离出各个工具或中间件的贡献。来自另外三项研究的成对对比则显示了基线选择如何影响复用的合理性论证。在一项视频智能体研究中，规划器之间的六次迁移中有五次，迁移过来的harness表现优于初始配置；而为目标规划器开发的harness在全部六次中均表现更好。在一项跨越四个领域的研究中，对迁移的harness进行适配……（摘要在此处截断）

    arXiv:2612.33451v1 Announce Type: cross  Abstract: When developers replace the language model in an agent, how much of the surrounding software, or harness, should they keep? We examine how the answer depends on what developers reuse and how much they can adapt it. We assess reporting in 35 studies and extract 22 target comparisons from 17 of them. Fifteen evaluate frozen artifacts. In two coding studies, moving a complete harness to another model family improved task success by 3.4 to 10.1 percentage points over the initial harness. Neither study isolated the contributions of individual tools or middleware on the new models. Paired comparisons from three other studies show how the choice of baseline affects the case for reuse. In a study of video agents, transferred harnesses outperformed the initial configuration in five of six transfers between planners. Harnesses developed for the target planner performed better in all six. In a study spanning four domains, adapting a transferred h
    
[^52]: W3B：重建遗留企业软件以对网页智能体进行基准测试

    W3B: Recreating Legacy Enterprise Software to Benchmark Web Agents

    [https://arxiv.org/abs/2612.33378](https://arxiv.org/abs/2612.33378)

    该论文提出W3B基准，通过结合进化式环境生成与反向任务合成技术，以较低的人力成本重建了模拟遗留企业软件的六个合成环境和165个可程序化验证的任务，并揭示了专有模型与开放权重模型之间高达34.6个百分点的任务成功率差距。

    

    许多组织仍在依赖遗留企业软件，而当前网页智能体在这些系统中的操作能力如何尚不清楚。此类软件在公开数据中的稀缺性是一个主要难题。虽然可以借助人类专家重建遗留应用程序，但这种方法成本高昂且难以规模化。我们提出了万维网基准，用于研究AI在遗留软件中的表现。该基准包含165个可通过程序验证的任务，分布在六个模拟旧企业应用程序的合成环境中。此外，将进化方法用于环境生成，并结合反向任务合成等已有技术，可减少所需的人力投入。我们评估了十个大语言模型，共计进行了1650次任务尝试。研究发现，专有模型与开放权重模型之间的平均任务成功率存在高达34.6个百分点的差距（78.5% vs. 43.9%）。

    arXiv:2612.33378v1 Announce Type: new  Abstract: Many organizations continue to rely on legacy enterprise software, and it is unclear how well current web agents can navigate these systems. Their limited availability in public data is a major complication. While it is possible to recreate legacy applications using human experts, this approach is costly and difficult to scale. We introduce the World Wide Web Benchmark (W3B) to study AI performance in legacy software. It consists of 165 programmatically verifiable tasks across six synthetic environments simulating old enterprise applications. Moreover, combining evolutionary methods for environment generation with prior techniques such as reverse task synthesis reduces the needed human effort. We evaluate ten large language models (LLMs) totaling 1,650 task attempts. Our findings reveal a large 34.6 percentage-point gap in average task success rates between proprietary and open-weight models (78.5% vs. 43.9%). In general, SAP R/3 is the 
    
[^53]: 同样的过时事实，不同的载体：过时的仓库上下文在哪里误导编码智能体

    Same Stale Fact, Different Carrier: Where Outdated Repository Context Misleads Coding Agents

    [https://arxiv.org/abs/2612.33355](https://arxiv.org/abs/2612.33355)

    该研究通过 1,608 次受控实验，将同一句过时信息置于仓库的四种文本载体（AGENTS.md、README、文档字符串、行内注释）中进行对比，发现 AGENTS.md 中的过时信息比行内注释更容易在较强模型中引发可检测到的过时影响，但“过时值更常从 AGENTS.md 进入最终补丁”这一主要假设未获统计显著支持。

    

    编码智能体会阅读仓库中的多种文字内容：如 AGENTS.md 这样的指令文件、README、文档字符串以及行内注释，其中任何一种都可能过时。我们在每个任务中固定同一句过时的话，并将其在这四种载体之间移动，实验基于来自八个 Python 仓库的 24 个错误修复任务，设置了准确说明和无说明两个对照组，在同一框架下使用三个 Claude 模型，并采用在运行前即固定的分析计划（共 1,608 次运行）。预设的主要检验——过时的值从 AGENTS.md 到达最终补丁的频率是否高于从行内注释到达——结果不显著（+12.5 个百分点，95% 置信区间 0 到 25，p = 0.25）：该效应仅限于 24 个任务中的 3 个，但在这几个任务的每一次重复中均出现。在预设的次要结果上，即检测到的过时影响（补丁中出现过时的值，或检测到对过时名称的搜索），AGENTS.md 比行内注释在 Haiku 5.5 上高出 33 个百分点，在 Sonnet 5.5 上高出 38 个百分点；Sonnet 的对比……（摘要在此处截断）

    arXiv:2612.33355v1 Announce Type: new  Abstract: Coding agents read several kinds of prose in a repository: an instruction file such as AGENTS.md, the README, docstrings and inline comments. Any of these can fall out of date. We hold one stale sentence constant per task and move it between these four carriers, on 24 bug-fix tasks from eight Python repositories, with accurate-note and no-note controls, three Claude models in one harness, and an analysis plan fixed before the runs (1,608 runs). The planned primary test, whether the stale value reaches the final patch more often from AGENTS.md than from an inline comment, was not significant (+12.5 points, 95% CI 0 to 25, p = 0.25): the effect was confined to 3 of 24 tasks, where it occurred in every replicate. On the planned secondary outcome, detected stale influence (the stale value in the patch, or a detected search for the stale name), AGENTS.md exceeded the comment by 33 points on Haiku 5.5 and 38 on Sonnet 5.5; the Sonnet contrast 
    
[^54]: 相同代码，不同行为：编码智能体中代码与文档不一致性的受控变异研究

    Same Code, Different Behavior: A Controlled Mutation Study of Code--Documentation Inconsistency in Coding Agents

    [https://arxiv.org/abs/2612.33345](https://arxiv.org/abs/2612.33345)

    本文提出首个基于真实历史不一致性的受控变异框架 FABI，通过对代码与文档进行系统性变异，揭示了代码-文档不一致对 SWE-Agent、Codex、OpenCode 等编码智能体长时程执行行为和失败机制的显著影响，且其影响远超任务成败本身。

    

    编码智能体在多步骤执行过程中经常读取仓库文档，然而在软件演进过程中，代码与文档可能会出现不一致。以往的研究主要在固定上下文或单次调用的场景下考察代码与文档的不一致性，导致其对长时程智能体执行的影响尚不明确。我们提出了 FABI，这是首个基于真实数据的受控变异框架，用于研究仓库级智能体在代码与文档不一致情况下的行为。FABI 以历史上的真实不一致性为基础，识别与任务相关的变异位置，建模语义范围和仓库分布，并通过行为引导的探索对信息量大的变异进行优先排序。我们将 FABI 应用于 SWE-Agent、Codex 和 OpenCode，以研究其执行行为和失败机制。我们发现：（1）不一致性的影响不仅限于任务成败：32.7%–41.6% 的已解决运行表现出……（原摘要在此处截断）

    arXiv:2612.33345v1 Announce Type: new  Abstract: Coding agents frequently read repository documentation during multi-step execution, yet code and documentation may become inconsistent during software evolution. Prior studies examine code--documentation inconsistency primarily under fixed contexts or single invocations, leaving its impact on long-horizon agent execution unclear. We propose FABI, the first reality-grounded controlled mutation \textbf{F}ramework for studying repository-level \textbf{A}gent \textbf{B}ehavior under code--documentation \textbf{I}nconsistency. Grounded in historical inconsistencies, FABI identifies task-relevant mutation locations, models semantic scope and repository distribution, and prioritizes informative mutations through behavior-guided exploration.   We apply FABI to SWE-Agent, Codex, and OpenCode to investigate execution behavior and failure mechanisms. We find that (1) inconsistency affects more than task success: 32.7\%--41.6\% of resolved runs exhi
    
[^55]: 防御可写入工业控制器的LLM智能体

    Defending LLM Agents That Write to Industrial Controllers

    [https://arxiv.org/abs/2612.33286](https://arxiv.org/abs/2612.33286)

    在语言模型监督器之前加入确定性的过程限制检查和输入来源追踪的分层防御，可将工业控制场景下LLM智能体执行注入攻击的成功率从74.5%降至10.9%，且该防御对自适应攻击和更换监督器模型均保持鲁棒。

    

    对于一个可写入模拟工业工厂的智能体，一种分层防御方法——在语言模型监督器之前设置确定性的过程限制检查和输入来源追踪——阻止了监督器单独会放行的大多数注入的有害动作。在一个包含137个攻击案例的水箱-加热器工厂上，一个40亿参数的智能体在无防御时于74.5%的案例中执行了注入动作，仅使用监督器时为29.9%，而使用分层防御时降至10.9%。分层防御的结果在压力测试下依然成立：针对代理监督器优化攻击文本的攻击者将监督器单独在该代理上的漏检率从34.6%提升到56.8%，而分层防御保持在9.9%或以下；用另一个模型家族的模型替换监督器也没有显著改变这一结果。由于两种配置中监督器及其指令完全相同，这一性能提升来自工厂侧的检查，即逐动作检查机制。

    arXiv:2612.33286v1 Announce Type: cross  Abstract: A layered defence that places deterministic process-limit checks and tracking of input origin before a language-model supervisor stopped most of the injected harmful actions that the supervisor alone let through, for an agent that writes to a simulated industrial plant. On a tank-and-heater plant with 137 attack cases, a 4-billion-parameter agent carried out the injected action in 74.5% of cases without defence, 29.9% with the supervisor alone and 10.9% with the layered defence. The layered result held under stress. An attacker that optimised its text against a proxy supervisor raised the misses of the supervisor alone on that proxy from 34.6% to 56.8%, while the layered defence stayed at or below 9.9%, and replacing the supervisor with a model of another family did not change it significantly. Because the supervisor and its instructions were identical in both configurations, the gain comes from the plant-side checks. Per-action checks
    
[^56]: 《软件与人工智能系统的自动化法规合规验证：参考架构、分类体系与系统性文献综述》

    Automated Regulatory Compliance Verification for Software and AI Systems: A Reference Architecture, Taxonomy, and Systematic Literature Review

    [https://arxiv.org/abs/2612.33191](https://arxiv.org/abs/2612.33191)

    该论文通过系统回顾185项研究，为软件与AI系统的自动化法规合规验证建立了概念基础、参考架构和分类体系，并指出学术原型与工业落地之间仍存在显著差距。

    

    在GDPR（通用数据保护条例）、欧盟人工智能法案以及行业安全标准的要求下，人工审计已无法跟上现代软件和人工智能系统的发展步伐。本文系统性地回顾了185项关于自动化法规合规验证的研究（2006年至2026年），以建立概念基础、参考架构、采用驱动因素与障碍，以及涵盖验证机制、代表性工具和评估实践的分类体系。纵观二十年的研究，我们观察到由隐私、人工智能法规和大语言模型（LLMs）驱动的强劲发展势头，同时形式化验证也在稳步推进，但学术原型与工业部署之间仍存在巨大差距，凸显了亟待解决的技术与治理挑战。

    arXiv:2612.33191v1 Announce Type: new  Abstract: Under the GDPR, the EU AI Act, and industry safety standards, manual auditing cannot keep up with modern software and AI systems. We systematically review 185 studies (2006--2026) on automated regulatory compliance verification to establish conceptual foundations, a reference architecture, adoption drivers and barriers, and a taxonomy of verification mechanisms, representative tools, and evaluation practices. Across two decades of research, we observe strong recent momentum driven by privacy, AI regulation, and LLMs alongside steady formal verification, yet a wide gap still separates academic prototypes from industrial deployment, highlighting open technical and governance challenges.
    
[^57]: 机器人系统中人类行为的推理

    Reasoning about Human Behaviour in Robotic Systems

    [https://arxiv.org/abs/2612.33186](https://arxiv.org/abs/2612.33186)

    本文通过文献研究和14位行业专业人士的访谈，提出以UML时序图为基础、便于工业界采用的符号表示法，用于人机交互机器人系统的设计与验证。

    

    设计和验证与人类交互的机器人系统面临着诸多挑战，涵盖从硬件开发到预测人类行为等多个方面。鉴于当前正在开发的应用种类繁多且各不相同，一种能够兼顾人机交互的通用而有效的设计与验证方法的可行性尚不明确。现有方法依赖于大多数机器人专家和人因工程师并不具备的数学符号专业知识。本文展示了我们在研究一种便于工业界采用的符号表示法方面取得的成果。通过对文献的研究，鉴于其可用性和适用性，我们确定将UML时序图作为该符号表示法的潜在基础。此外，我们还面向工业界，识别当前所采用的方法及其共同点。我们对来自不同领域的14位行业专业人士进行了半结构化访谈……

    arXiv:2612.33186v1 Announce Type: cross  Abstract: Designing and verifying robotic systems that interact with humans raises many challenges, varying from hardware development through to predicting human behaviour. Given the diversity and variety of applications currently under development, the feasibility of a general and effective design-and-verification approach that considers human-robot interaction is unclear. Existing approaches rely on expertise of mathematical notations that most roboticists and human-factors engineers do not have. In this paper, we present the results of our research on a notation that can be convenient for industry adoption. Through a study of the literature, we have identified UML sequence diagrams as a potential basis for that notation given their usability and applicability. Moreover, we have looked towards industry to identify approaches currently used and their commonalities. We have conducted semi-structured interviews of 14 industry professionals across
    
[^58]: VeriBRT：计划引导、证据驱动的自动化缺陷复现

    VeriBRT: Plan-Guided, Evidence-Based Automated Bug Reproduction

    [https://arxiv.org/abs/2612.33162](https://arxiv.org/abs/2612.33162)

    VeriBRT提出了一种基于LLM的缺陷复现框架，通过将问题报告行为表示为持久的双轴计划并基于证据可靠性进行验证，解决了现有顺序生成方法中行为信息无法持续引导推理、有效测试可能被误弃的问题。

    

    缺陷复现测试（BRTs）为定位、理解和验证软件缺陷提供了可执行的证据。近年来，大型语言模型（LLM）智能体在直接从自然语言问题报告和源代码仓库生成缺陷复现测试方面取得了显著进展。然而，现有方法大多将缺陷复现视为一个顺序生成问题，反复重新发现行为信息，同时不顾异构证据可靠性的差异而统一使用它们。因此，在流程早期提取的行为信息无法持续引导后续推理，而潜在有效的缺陷复现测试可能因执行结果不确定或基于LLM的证据而被错误丢弃。我们提出VeriBRT，一个重新思考行为表示和证据利用的基于LLM的框架。VeriBRT将问题报告中的行为表示为一个持久的双轴计划（Two-Axis Plan），其中的清单（Checklist）指定了生成测试的位置……（原文在此处截断）

    arXiv:2612.33162v1 Announce Type: new  Abstract: Bug-reproducing tests (BRTs) provide executable evidence for localizing, understanding, and validating software defects. Recent large language model (LLM) agents have made substantial progress in generating BRTs directly from natural-language issue reports and source repositories. However, existing approaches largely treat bug reproduction as a sequential generation problem, repeatedly rediscovering behavioral information while uniformly using heterogeneous evidence despite its varying reliability. Consequently, behavioral information extracted early in the pipeline cannot consistently guide subsequent reasoning, and potentially valid BRTs may be discarded due to uncertain execution or LLM-based evidence. We present VeriBRT, an LLM-based framework that rethinks both behavioral representation and evidence utilization. VeriBRT represents issue-report behavior as a persistent Two-Axis Plan, with a Checklist specifying where the generated te
    
[^59]: QFEA-Bench：基于大语言模型智能体的仓库级量子功能实现基准测试

    QFEA-Bench: Benchmarking LLM-Based Agents on Repo-Level Quantum Feature Implementation

    [https://arxiv.org/abs/2612.33073](https://arxiv.org/abs/2612.33073)

    该论文提出了首个仓库级量子功能实现基准QFEA-Bench，其核心创新是引入跨组件量子语义保持这一评估维度，并发现当前大语言模型智能体的解决率随补丁规模增大和量子领域推理依赖增强而显著下降。

    

    基于大语言模型（LLM）的编程智能体在应对日益增长的量子软件功能需求方面展现出前景。然而，用于评估仓库级量子功能实现的基准仍然有限。一个核心要求是跨组件量子语义保持：即在仓库的各个组件和表示形式变化之间维持量子量的物理意义。我们提出了QFEA-Bench，它包含来自11个量子仓库的117个真实功能请求，配备可复现的Docker环境和可执行测试，涵盖量子语义、经典行为和接口契约。在三种智能体和五个大语言模型的实验中，最佳设置解决了59.0%的实例，且需要来自三次独立智能体运行的全部补丁才能通过所有选定的测试。对于补丁规模更大、对量子领域推理依赖更强的任务，解决率会显著下降。对1,617个标注测试用例的分析表明，量子语义……（摘要在此处截断）

    arXiv:2612.33073v1 Announce Type: new  Abstract: LLM-based coding agents show promise for addressing the growing demand for quantum software features. However, benchmarks for evaluating repository-level quantum feature implementation remain limited. A central requirement is cross-component quantum semantic preservation: maintaining the physical meaning of quantum quantities across repository components and representation changes.   We introduce QFEA-Bench, comprising 117 real feature requests from 11 quantum repositories, with reproducible Docker environments and executable tests covering quantum semantics, classical behavior, and interface contracts. Across three agents and five LLMs, the best setting resolves 59.0% of instances, requiring patches from all three independent agent runs to pass all selected tests. Resolution rates decrease for tasks with larger patches and greater dependence on quantum-domain reasoning.   Analysis of 1,617 annotated test cases reveals that quantum-seman
    
[^60]: 选择你的时机：基于潜在推理动态的LLM智能体选择性进化

    Choose Your Moment: Selective Evolution of LLM Agents via Latent Reasoning Dynamics

    [https://arxiv.org/abs/2612.33056](https://arxiv.org/abs/2612.33056)

    提出了Latch框架，利用潜在推理动态来判断模型参数更新何时真正有价值，从而让LLM智能体以更低的成本和更少的干扰实现选择性的自我进化。

    

    长程LLM智能体可以通过将积累的经验整合到模型参数中来持续改进，然而不加区分的更新既非必要也并非总是有益的。频繁更新会产生高昂的训练成本，并可能导致对短暂经验的过拟合或干扰已获得的能力；而延迟更新则可能迫使智能体反复重建本可以内化的推理模式。这为自进化智能体提出了一个关键问题：模型进化何时才真正值得？本文通过潜在推理动态的视角研究这一问题，提出了Latch——一个选择性进化框架，它对潜在推理轨迹进行编码，并提取从深层到浅层的推理修正。我们进一步刻画了这些修正是否可以通过共享的参数变化在局部实现并保持一致……（原文摘要在此处截断）

    arXiv:2612.33056v1 Announce Type: new  Abstract: Long-horizon LLM agents can continually improve by consolidating accumulated experience into their model parameters, yet indiscriminate updating is neither necessary nor always beneficial. Frequent updates incur substantial training costs and may overfit transient experience or interfere with previously acquired capabilities, whereas delayed updates can force agents to repeatedly reconstruct reasoning patterns that could have been internalized. This raises a key question for self-evolving agents: \textit{when is model evolution actually worthwhile?} In this paper, we study this problem through the lens of latent reasoning dynamics and introduce \textsc{Latch}, a selective evolution framework that encodes \underline{lat}ent reasoning traje\underline{c}tories and extracts deep-to-s\underline{h}allow reasoning corrections. We further characterize whether these corrections are locally realizable by a shared parameter change and remain consis
    
[^61]: 从失败到进化：面向自进化智能体框架的行为量规

    From Failures to Evolution: Behavioral Rubrics for Self-Evolving Agent Harnesses

    [https://arxiv.org/abs/2612.33053](https://arxiv.org/abs/2612.33053)

    该论文提出基于量规引导的框架进化方法（RHE），通过行为量规作为与具体实现无关的中间接口，从执行失败证据中提炼期望行为、适用场景与边界约束，从而指导智能体框架的自动化进化并实现递归自我改进。

    

    大语言模型（LLM）智能体日益依赖外部的智能体框架（agent harness），这些框架在底层模型之外管理上下文、工具和执行策略。自动化的框架演化为自进化智能体实现递归自我改进（RSI）提供了一条实用路径，能够在不更新模型参数的情况下持续增强智能体能力。尽管现有方法利用执行证据和结构化反馈来迭代修改智能体系统，但它们通常缺乏一种中间层的行为规范，无法将“智能体应该做什么”与“框架如何实现它”分离开来。这样的规范应当刻画期望的行为、适用的场景以及边界约束，同时保持与具体框架实现无关。我们提出基于量规引导的框架进化方法（Rubric-guided Harness Evolution, RHE），引入行为量规作为执行证据与框架修改之间与实现无关的接口。

    arXiv:2612.33053v1 Announce Type: new  Abstract: Large language model (LLM) agents increasingly rely on external agent harnesses that manage context, tools, and execution strategies beyond the underlying model. Automated harness evolution offers a practical path toward recursive self-improvement (RSI) for self-evolving agents, continually enhancing agent capabilities without updating model parameters. Although existing approaches leverage execution evidence and structured feedback to iteratively modify agent systems, they typically lack an intermediate behavioral specification that separates what the agent should do from how the harness realizes it. Such a specification should capture desired behaviors, applicable contexts, and boundary constraints while remaining independent of specific harness implementations. We propose rubric-guided harness evolution (RHE), which introduces behavioral rubrics as an implementation-agnostic interface between execution evidence and harness modificatio
    
[^62]: CryptoCTBench：大语言模型能否写出正确且恒定时间的密码学代码？来自 ML-KEM 与 Ascon 的证据

    CryptoCTBench: Can LLMs Write Correct, Constant-Time Cryptography? Evidence from ML-KEM and Ascon

    [https://arxiv.org/abs/2612.33042](https://arxiv.org/abs/2612.33042)

    该论文提出 CryptoCTBench 基准，对 13 个大语言模型生成的 ML-KEM 与 Ascon 密码实现进行系统评估，发现旗舰模型大多能写出通过标准测试的正确代码，但这些正确代码往往并非恒定时间安全，存在侧信道泄露风险。

    

    大语言模型如今已能够生成密码学代码，而 NIST 已将抗量子的 ML-KEM 标准化为 FIPS 203，将轻量级密码算法 Ascon 标准化为 SP 800-232，取代了第三轮提交的 Kyber 和 Ascon v1.2 方案。借助 CryptoCTBench——一个针对这两种标准的 LLM 生成实现的基准测试——我们探究以下问题：模型是否实现的是已被取代的旧版本？其生成的正确代码在目标处理器上是否具有恒定时间特性？提示工程是否有帮助？通过自测试是否可能掩盖已被破坏的密码实现？简而言之，旗舰模型大多能写出正确的代码，但“正确”并不等于“恒定时间”。我们在 3 种提示条件下从 13 个模型收集了 780 个针对 Ascon-AEAD128 和 ML-KEM-768 的 C 代码生成结果，使用两个版本的固定测试向量对其进行测试并检测静默失效，进而对正确的实现按目标平台检查其对机密数据的除法操作、Valgrind 污点分析以及模拟 Cortex-M0 的周期计数。

    arXiv:2612.33042v1 Announce Type: cross  Abstract: Large language models now generate cryptographic code, and NIST has standardized the post-quantum ML-KEM as FIPS 203 and the lightweight Ascon as SP 800-232, replacing the round-three Kyber and Ascon v1.2 submissions. With CryptoCTBench, a benchmark for LLM-generated implementations of both standards, we ask whether models implement the superseded versions, whether their correct code is constant-time on the processors it targets, whether prompting helps, and whether a passing self-test can hide a broken cipher. In short, the flagship models mostly write correct code, but correct is not the same as constant-time. We collected 780 generations of C code for Ascon-AEAD128 and ML-KEM-768 from 13 model entries under 3 prompt conditions, tested them against pinned vectors of both versions and for silent breakage, and checked the correct ones for divides on secret data per target, Valgrind taint and emulated Cortex-M0 cycle counts. The flagshi
    
[^63]: 通过代码与证明的联合生成：从开发者意图到经验证的文件系统

    From Developer Intent to Verified File Systems via Joint Code-and-Proof Generation

    [https://arxiv.org/abs/2612.32969](https://arxiv.org/abs/2612.32969)

    本文提出“生成式经验证系统”这一新方法，从捕捉开发者意图的高层规范出发，联合生成系统实现与形式化规范（及证明），从而大幅降低构建形式化验证文件系统的人工成本与反复修改负担。

    

    形式化验证为文件系统提供了强有力的正确性保证，但构建经过验证的系统需要大量的人工投入。尽管自动化验证方法已经减轻了编写证明的负担，开发者仍然难以制定形式化规范并构建高效且可验证的实现。随着设计或正确性需求的演进，他们必须反复修改实现、规范和证明。本文提出了“生成式经验证系统”，这是一种构建形式化验证系统的新方法。我们不再先手动构建系统再进行验证，而是从捕捉开发者意图的更高层次规范中同时生成实现及其形式化规范。这一方法的灵感来源于一个观察：两个实现在行为上可能完全相同，但它们对验证的友好程度却可能大相径庭。我们的核心洞察是让证明……（原文摘要在此处截断）

    arXiv:2612.32969v1 Announce Type: cross  Abstract: Formal verification provides strong correctness guarantees for file systems, but building verified systems requires substantial manual effort. Although automated verification approaches have eased the burden of writing proofs, developers still struggle to formulate formal specifications and build efficient, verifiable implementations. As designs or correctness requirements evolve, they must repeatedly rework the implementation, specifications, and proofs.   This paper presents generative verified systems, a new approach to building formally verified systems. Instead of manually building a system and then verifying it, we generate both the implementation and its formal specifications from a higher-level specification that captures the developer's intent. This approach is inspired by the observation that two implementations can behave identically yet differ sharply in how amenable they are to verification. Our insight is to make proof re
    
[^64]: 回溯未来：日志能为基于大语言模型的根因定位带来什么

    Traceback to the Future: What Logs Add to LLM-Based Root-Cause Localization

    [https://arxiv.org/abs/2612.32895](https://arxiv.org/abs/2612.32895)

    该论文构建了LogLoc-Apache基准，发现具备源码树搜索能力的只读编码智能体在基于大语言模型的根因定位中最为准确，而故障报告中的日志行几乎不带来额外的定位准确性。

    

    当生产环境中报告故障时，工程师往往只有问题报告、一些运行时日志和源代码。日志似乎指向了罪魁祸首，但日志行标明的是检测到故障的代码，而非故障起源之处。我们提出这样的问题：当语言模型能够阅读报告并搜索代码时，日志还能为根因代码定位增添什么？我们构建了LogLoc-Apache——一个包含来自五个Apache项目的1,205个已修复缺陷、具有方法级真实标注的基准数据集，并在另外四个数据集（其中一个带有人工根因标注）上进行了评估。在我们能够追踪日志行的大多数报告中，修复位置位于打印该日志的方法之外。在我们测量的所有方法中，一个能够搜索源代码树的只读编码智能体最为准确，在三个模型系列上均超越了检索流水线、Agentless和Pathidea。然而，报告者粘贴的日志行并未为其带来可测量的准确性提升，而将日志追踪到打印它们的语句……（摘要原文在此处截断）

    arXiv:2612.32895v1 Announce Type: cross  Abstract: When a failure is reported in production, the engineer often has only the issue report, some runtime logs and the source code. The logs seem to point at the culprit, but a log line names the code that detected the failure, not the code where it began. We ask what logs add to root-cause code localization once a language model can read the report and search the code. We built LogLoc-Apache, a benchmark of 1,205 fixed bugs from five Apache projects with method-level ground truth, and evaluate on four further datasets, one with human root-cause labels. In most reports whose log lines we can trace, the fix lies outside the method that printed them. A read-only coding agent that searches the source tree is the most accurate method we measured, ahead of retrieval pipelines, Agentless and Pathidea, with three model families. Yet the log lines that reporters paste add no measurable accuracy to it, and tracing them to the statements that printed
    
[^65]: 并非所有像素的代价都相同：视觉编码器类型决定了编程任务中文本与图像输入之间的权衡

    Not All Pixels Cost the Same: Vision Encoder Type Governs the Text-vs-Image Trade-off in Coding Tasks

    [https://arxiv.org/abs/2612.32792](https://arxiv.org/abs/2612.32792)

    该论文通过对照实验揭示，视觉编码器的分词策略（固定长度与可变长度）决定了将代码渲染为图像输入 VLM 时与文本输入之间的成本-性能权衡，其中固定长度编码器仅需约四分之一的 token 即可完成图像表示。

    

    将代码渲染为图像并输入视觉-语言模型（VLM），最近作为文本压缩的一种替代方案而兴起，因为某些视觉编码器能够比分词器更廉价地表示文本。然而，视觉编码器在分词策略上存在根本差异：固定长度编码器无论图像大小如何均分配统一的 token 预算，而可变长度编码器的 token 数量则随图像面积成比例增长。我们在相同的 VLM 内对图像与文本输入进行了对照研究，评估了一个固定长度编码器模型（Gemma-4 26B-A4B）和一个可变长度编码器模型（Qwen3.8-27B），涵盖四个代码任务（单文件补全、跨文件补全、模块摘要和仓库级问答；共计 4,526 个实例）。我们发现：1. 可行性因编码器类型而显著分化：固定长度编码器以图像形式处理代码时仅消耗约四分之一的 token，相比之下（摘要在此处截断）

    arXiv:2612.32792v1 Announce Type: cross  Abstract: Rendering code as an image and feeding it to a vision-language model (VLM) has recently emerged as an alternative to text compression, since some vision encoders can represent text far more cheaply than a tokenizer does. However, vision encoders differ fundamentally in tokenization strategy: fixed-length encoders allocate a uniform token budget regardless of image size, whereas variable-length encoders scale token counts proportionally with image area. We present a controlled study of image versus text input within the same VLMs, evaluating one fixed-length encoder (Gemma-4 26B-A4B) and one variable-length encoder (Qwen3.8-27B) across four code tasks (single-file completion, cross-file completion, module summarization, and repository-level question answering; 4,526 instances total). We find that: 1. Feasibility diverges sharply by encoder type: fixed-length encoder consumes only about one-quarter of the tokens for an image compared to 
    
[^66]: Varia：面向机器学习编译器的多维、针对编译优化Pass的差分测试

    Varia: Multi-Dimensional and Pass-Targeted Differential Testing of Machine Learning Compilers

    [https://arxiv.org/abs/2612.32772](https://arxiv.org/abs/2612.32772)

    Varia是一种针对XLA机器学习编译器的白盒差分测试方法，通过生成并组合满足编译Pass触发条件的StableHLO程序片段，在多后端上执行差分检查以发现编译器变换中的错误。

    

    机器学习编译器必须在一系列图变换和设备特定变换的过程中保持程序行为不变。测试这些变换需要满足其触发条件的输入，这些输入需能在早期降级步骤中存活，并在嵌入更大的计算时暴露失败。我们提出了Varia，一种面向编译Pass的白盒差分测试方法，并在XLA上进行了实例化。Varia使用StableHLO生成程序，StableHLO是一种可移植的编译器接口，与XLA内部的HLO优化流水线紧密对应。它将从Pass单元测试中提取的代码片段与基于源代码推导需求生成的代码片段相结合，并通过插入、签名扩展和链式组合来组装它们。我们的配置感知执行机制能够测试由选项开关控制的Pass，同时差分检查在CPU、CUDA和XLA解释器上比较StableHLO与显式翻译后的HLO，并辅以仅编译检查。

    arXiv:2612.32772v1 Announce Type: new  Abstract: Machine learning compilers must preserve program behavior across sequences of graph transformations and device-specific transformations. Testing these transformations requires inputs that satisfy their triggering conditions, survive earlier lowering steps, and expose failures when embedded in larger computations. We present Varia, a white-box, pass-targeted differential testing approach instantiated for XLA. Varia generates programs in StableHLO, a portable compiler interface that closely mirrors XLA's internal HLO optimization pipeline. It combines snippets lifted from pass unit tests with snippets generated from source-derived requirements, and composes them through insertion, signature extension, and chaining. Our configuration-aware execution exercises option-gated passes, while differential checks compare StableHLO and explicitly translated HLO across CPU, CUDA, and XLA's interpreter, supplemented by compile-only checks. With a budg
    
[^67]: 超越脚本：通过重构执行上下文来复现深度学习缺陷

    Beyond Scripts: Reproducing Deep Learning Bugs by Reconstructing their Execution Contexts

    [https://arxiv.org/abs/2612.32749](https://arxiv.org/abs/2612.32749)

    该论文提出了ReCon，一种通过多智能体协作重构执行上下文（包括环境、资源和确定性控制）来自动化复现深度学习缺陷的新型方法。

    

    尽管基于深度学习（DL）的应用在医疗健康、金融和软件工程等众多领域得到了广泛采用，但它们仍然容易出现缺陷、故障和失效。复现这些缺陷对于解决它们至关重要，但极具挑战性，因为这些缺陷依赖于源代码之外的执行条件（如软件包版本、数据、配置和环境），而缺陷报告往往省略了这些信息。为了应对这些挑战，我们提出了ReCon，一种通过执行上下文重构来复现深度学习缺陷的新型、自动化且智能化的方法。ReCon的规划器分析缺陷报告和代码仓库，合成候选脚本，并制定一个计划来指导三个智能体：环境智能体通过构建能够运行复现脚本的沙盒来重建执行环境，资源智能体提供所需的数据和配置，确定性智能体实现运行时控制以确……

    arXiv:2612.32749v1 Announce Type: new  Abstract: Despite their wide adoption across domains such as healthcare, finance, and software engineering, Deep Learning (DL)-based applications remain prone to bugs, faults, and failures. Reproducing these bugs is essential for their resolution but extremely challenging, as they depend on execution conditions beyond the source code (package versions, data, configurations, and environment) that bug reports frequently omit. To address these challenges, we present ReCon, a novel, automated, and intelligent approach for reproducing DL bugs through execution-context reconstruction. ReCon's planner analyzes the bug report and repository, synthesizes a candidate script, and derives a plan that guides three agents: an environment agent reconstructs the execution environment by building a sandbox that can run the reproduction script, a resource agent provisions the required data and configurations, and a determinism agent implements runtime controls to e
    
[^68]: AutoRDO：面向ViT特征编码的智能体率失真优化

    AutoRDO: Agentic Rate-Distortion Optimization for ViT Feature Coding

    [https://arxiv.org/abs/2612.32712](https://arxiv.org/abs/2612.32712)

    AutoRDO是首个用于中间特征编解码器开发的智能体研究平台，通过将编解码器开发形式化为终端任务并提供文献检索工具与率失真反馈，使智能体能够在有限研究预算内自主开发并优化特征编解码器，其性能在105次比较中的66次超越现有最先进基线。

    

    现有的特征编码方法依赖专家针对不同的骨干网络和分割点定制编解码器。对每种设置重复进行特征分析、编解码器实现和率失真（RD）评估会增加开发时间和成本。这一负担促使人们使用编码智能体来自主开发和改进特征编解码器。因此，我们提出了AutoRDO，这是首个用于中间特征编解码器开发的智能体研究平台。AutoRDO将编解码器开发形式化为一项终端任务，并提供了一个包含通用编解码器接口、文献检索工具和定量率失真反馈的研究环境。该平台使智能体能够在有限的研究预算内改进其编解码器。我们在多个骨干网络和分割点上开展了35次研究运行，并在若干下游任务上对所得编解码器进行独立评估。这些编解码器在105次比较中的66次超越了最先进的基线方法。

    arXiv:2612.32712v1 Announce Type: new  Abstract: Existing feature coding methods rely on experts to tailor codecs to different backbones and split points. Repeating feature analysis, codec implementation, and rate-distortion (RD) evaluation for each setting increases development time and cost. This burden motivates the use of coding agents to develop and refine feature codecs autonomously. We therefore introduce AutoRDO, the first agentic research platform for intermediate feature codec development. AutoRDO formulates codec development as a terminal task and provides a research environment with a common codec interface, literature search tools, and quantitative RD feedback. The platform enables agents to refine their codecs within a limited research budget. We conduct 35 research runs across multiple backbones and split points and independently evaluate the resulting codecs on several downstream tasks. These codecs outperform the state-of-the-art baseline in 66 of 105 comparisons, with
    
[^69]: 基于大语言模型的多智能体系统中智能体特异性缺陷的剖析

    An Anatomy of Agent-Specific Bugs in LLM-Based Multi-Agent Systems

    [https://arxiv.org/abs/2612.32710](https://arxiv.org/abs/2612.32710)

    本文对六个广泛使用的智能体框架中的303个已修复智能体特异性缺陷，按根本原因、生命周期起源和表现形式三个维度进行标注分析，发现编排代码中的控制与数据逻辑错误是最大根因，多智能体协作特有的缺陷（错误交接与共享上下文丢失）构成独立类别，且缺陷的起源位置与其表现形式相关。

    

    基于大语言模型（LLM）构建的多智能体系统（MAS）越来越多地借助智能体框架来实现。这类系统的故障难以定位，且许多故障根本不会产生任何报错。已有研究按根本原因和症状对智能体框架缺陷进行分类，但没有研究利用修复补丁来定位缺陷在智能体执行过程中的起源位置，也没有检验这种起源位置与缺陷表现方式之间的关系。本文研究了来自六个广泛使用的智能体框架的303个已修复的智能体特异性缺陷，每个缺陷均配有其已合并的修复代码，并从三个维度对每个缺陷进行标注：根本原因、生命周期起源和表现形式。研究发现，编排代码中的控制逻辑和数据逻辑错误构成了最大的一类根本原因；第二类缺陷是多智能体协作所特有的，即错误的任务交接和共享上下文的丢失；大多数缺陷产生于智能体将其计划转化为工具调用并执行工作流的过程中；缺陷的起源位置与其表现方式之间存在关联：

    arXiv:2612.32710v1 Announce Type: new  Abstract: Multi-agent systems (MAS) built on large language models (LLMs) are increasingly implemented with agentic frameworks. Their failures are hard to localize, and many raise no error at all. Prior studies classify agent framework bugs by root cause and symptom, but none uses the fix to locate where a bug originates in the agent's execution or tests how that origin relates to how the bug manifests. We study 303 fixed agent-specific bugs from six widely used agentic frameworks, each paired with its merged repair, and label each bug along three dimensions: root cause, lifecycle origin, and manifestation. Control- and data-logic faults in the orchestration code form the largest group of root causes. A second class is specific to multi-agent coordination: faulty handoffs and lost shared context. Most defects arise as the agent turns its plan into tool calls and executes the workflow. Where a defect originates is associated with how it manifests: 
    
[^70]: 推理状态决定未来执行：面向个人设备的共享式、前台感知模型服务

    Inference State Shapes Future Execution: A Shared, Foreground-Aware Model Service for Personal Devices

    [https://arxiv.org/abs/2612.32702](https://arxiv.org/abs/2612.32702)

    提出了面向个人设备的共享模型服务 Encore，它通过量化保留每个会话推理状态所能节省的预填充与图像编码时间以及所能减少的对前台应用的干扰，智能决定哪些状态值得保留，从而显著加快未来的请求执行并降低对前台的影响。

    

    基础模型正在成为操作系统的原生能力，并被多个应用共享。每个会话会累积数十至数百兆字节的推理状态，这些状态会与其他会话以及用户的应用程序争夺内存。在 macOS 和 iOS 上，来自第二个应用的一个简短请求会导致该会话无法再复用其状态，使其下一个请求的耗时增加 7-8 倍；在 Android 上，当某个应用加载自己的模型时，低内存终止机制会结束模型服务。我们的关键观察是：保留会话的状态可以避免其在下一次请求时对历史记录进行预填充以及对图像进行编码，而一个不需要这些阶段的请求可以在较慢的处理器上运行，从而减少对前台应用的干扰。我们提出了 Encore，一个共享的模型服务，它根据每个状态所能节省的时间以及所能避免的与前台应用的资源争用来评估其价值，并利用这一价值来决定保留哪些状态……（原文摘要在此处截断）

    arXiv:2612.32702v1 Announce Type: cross  Abstract: Foundation models are becoming a native capability of operating systems, shared across applications. Each session accumulates tens to hundreds of megabytes of inference state, which competes for memory with other sessions and with the user's applications. On macOS and iOS, one short request from a second application ended a session's reuse of its state and made its next request take $7-8\times$ as long; on Android, the low-memory killer ended the model service when an application loaded a model of its own. Our key observation is that retaining a session's state avoids the prefill of its history and the encoding of its images on its next request, and that a request without these stages can run on a slower processor that disturbs the foreground less. We present Encore, a shared model service that values each state by the time it would save and the contention with the foreground it would avoid, and uses this value to decide which states t
    
[^71]: 相同答案，不同路径：面向AI加速器静默数据损坏的无容差、单设备测试预言机

    Same Answer, Different Path: Tolerance-Free, Single-Device Oracles for Silent Data Corruption on AI Accelerators

    [https://arxiv.org/abs/2612.32694](https://arxiv.org/abs/2612.32694)

    该论文提出一种无需容差即可在单台设备上检测AI加速器静默数据损坏的方法，其核心是使用“合格精确变换”（如置换/复制行、移动指数）改变计算路径，但在健康硬件上保证输出每一位都不变，从而使设备自身成为判定基准。

    

    存在缺陷的GPU可能在不发出任何错误信号的情况下返回错误的数值，而设备集群在部署前运行的压力测试会漏掉大多数此类设备。针对这种静默数据损坏的筛查本质上是一个测试问题，其难点在于判定基准（oracle）：浮点计算核的运算并非精确，因此检测要么需要一台健康的对等设备，要么需要设置一个容差——而容差要么会引发误报，要么会掩盖微小的损坏——此外，在同一设备上重复运行测试也无法发现那种在每次运行中以相同方式破坏结果的故障。我们采用经过验证的精确变换来进行筛查：对测试输入进行改动，例如置换或复制行、沿归约维度移动指数，这些改动会改变计算核在何处以及基于哪些位模式进行计算，但在健康的硬件上不会改变输出的任何一位。由于该方法依赖于库的计算核，每种变换只有在健康GPU上持续验证成立后，才会针对特定算子和数据类型逐项获得准入。在A100、H100和L40S GPU上……（原文摘要在此处截断）

    arXiv:2612.32694v1 Announce Type: new  Abstract: A GPU with a defect can return wrong numbers without any error signal, and the stress tests that fleets run before deployment miss most such devices. Screening for this silent data corruption is a testing problem whose hard part is the oracle: floating-point kernels are not exact, so a check needs a healthy peer device or a tolerance, which either raises false alarms or hides small corruptions, and re-running a test on the same device cannot see a fault that corrupts every run alike. We screen with qualified exact transformations: changes to a test's input, such as permuting or duplicating rows or shifting exponents along the reduction dimension, that alter where and on which bit patterns a kernel computes but, on healthy hardware, not a single output bit. Because this depends on the library's kernels, each transformation is admitted per operator and data type only after it has held on healthy GPUs. On A100, H100 and L40S GPUs, where the
    
[^72]: 面向可信网络助手的基础模型可审计适配

    Auditable Adaptation of Foundation Models for Trustworthy Web Assistants

    [https://arxiv.org/abs/2612.32667](https://arxiv.org/abs/2612.32667)

    提出了一个四阶段更新门控框架，在基础模型持续演进过程中检测、修复并评估隐私遗忘与公平性方面的失效，以保障网络助手的可信性。

    

    支撑网络助手的基础模型会通过个性化、微调、量化以及检索内容更新等方式持续适应演进。然而，这些变更可能导致先前已被遗忘的信息重新暴露，或使此前干预措施已消除的偏见再次出现。本文研究如何在模型不断演进的过程中检测、修复并评估此类失效。在已完成的隐私审计、选择性遗忘和基于检索的偏见纠正工作基础上，我们提出了一个四阶段更新门控机制：检测并定位风险、选择性修复受影响的组件、在后续更新中对修复效果进行压力测试，并在发布前对助手进行重新评估。我们通过一个采用“教授风格强化式风格适配”（PERSA）来个性化编程反馈的教育类网络助手来研究这一框架。我们所提出的评估协议旨在检验所有先前的信息擦除与公平性纠正是否依然有效。

    arXiv:2612.32667v1 Announce Type: new  Abstract: Foundation models powering web assistants continually adapt through personalization, fine-tuning, quantization, and updates to retrieved content. However, these changes can expose previously forgotten information or reintroduce biases that earlier interventions addressed. This paper investigates how to detect, repair, and evaluate such failures as models evolve. Building on completed work in privacy auditing, selective unlearning, and retrieval-based bias correction, we propose a four-stage update gate that detects and localizes risks, selectively repairs affected components, stress-tests the repairs under subsequent updates, and re-evaluates the assistant before release. We study this framework through an educational web assistant that uses Professor-Style Reinforcement-based Style Adaptation (PERSA) to personalize programming feedback. Our proposed evaluation protocol examines whether all previous erasure and fairness corrections remai
    
[^73]: IRCOMPASS：通过分层智能体与IR重分析实现LLVM Pass优化

    IRCOMPASS: LLVM Pass Optimization through Hierarchical Agents and IR Reanalysis

    [https://arxiv.org/abs/2612.32574](https://arxiv.org/abs/2612.32574)

    IRCompass是一个基于通用大语言模型的分层多智能体框架，通过结合编译器分析结果、Pass知识库以及对变换后IR的迭代重分析，无需任务特定训练即可自动合成LLVM优化Pass流水线。

    

    选择有效的编译器Pass流水线能够在标准优化级别之上进一步提升程序性能。然而，现有方法在变换重塑中间表示（IR）的过程中，对利用程序特定的编译器分析来协调LLVM层次结构中的Pass决策存在局限。我们提出了IRCompass，这是一个分层多智能体框架，利用通用大型语言模型（LLM）来合成LLVM Pass流水线，无需任务特定的训练。IRCompass选择相关的编译器分析，并将其结果与包含Pass语义、依赖关系和合法作用域的知识库相结合，以指导优化。一个全局规划器协调Module、CGSCC、Function和Loop各级智能体，其提案在LLVM新Pass管理器下被组合和验证。在目标硬件上评估候选方案后，IRCompass对保留的变换后IR进行重分析，并结合更新后的编译器证据……

    arXiv:2612.32574v1 Announce Type: new  Abstract: Selecting effective compiler pass pipelines can improve program performance beyond standard optimization levels. However, existing approaches make limited use of program-specific compiler analyses to coordinate pass decisions across LLVM's hierarchy as transformations reshape the intermediate representation (IR). We present IRCompass, a hierarchical multi-agent framework that uses general purpose large language models (LLMs) to synthesize LLVM pass pipelines without task-specific training. IRCompass selects relevant compiler analyses and combines their results with a knowledge base of pass semantics, dependencies, and legal scopes to guide optimization. A global planner coordinates Module, CGSCC, Function, and Loop agents, whose proposals are composed and validated under LLVM's New Pass Manager. After evaluating candidates on the target hardware, IRCompass reanalyzes the retained transformed IR and combines the updated compiler evidence 
    
[^74]: 软件如何借助证明变得如此可靠

    How Software Will Get So Reliable With Proof

    [https://arxiv.org/abs/2612.32531](https://arxiv.org/abs/2612.32531)

    本文论证了程序证明与测试互补可大幅提升软件可靠性，并以FastLZ压缩工具为例，通过可证明的深度参数优化（构建了5840亿参数设置的已证明空间并获得4.2%额外压缩）和证明保持切片（删除39%仅影响性能的代码），展示了形式化证明对软件工程技术的变革性影响。

    

    本文展示了普及的程序证明与测试如何相辅相成，从而显著提升软件质量。我们的理论基础以可靠性和完备性的术语进行表述，它们在缺陷检测的精确率和召回率中有着直接的对应。普及的证明还为软件工程开辟了令人振奋的新机遇。我们给出了遗传改进、深度参数优化和切片技术的初步结果，以展示形式化证明对这些软件工程技术的变革性影响。具体而言，针对FastLZ压缩工具，我们利用可证明的深度参数优化构建了一个包含5840亿种参数设置的已证明空间，并在其中获得了能带来4.2%额外压缩率的已证明参数设置。保持证明的前置-后置条件切片删除了39%的代码，而这些代码经证明均在语义上与性能特征相关，而非核心功能（摘要在此处被截断）。

    arXiv:2612.32531v1 Announce Type: cross  Abstract: This paper shows how prevalent program proof and testing complement one another to dramatically enhance software. Our theoretical foundations are couched in the terminology of soundness and completeness, with direct counterparts in bug detection precision and recall. Prevalent proof also opens exciting new opportunities for software engineering. We give initial results for genetic improvement, deep parameter optimisation and slicing to illustrate the transformative effects of formal proof on these software engineering techniques. Specifically, for the FastLZ compression utility, we were able to construct a proved space of 584 billion parameter settings using provable deep parameter optimisation, within which we obtained proved settings that yield 4.2% additional compression. Proof-preserving pre-post conditioned slicing deleted 39% of the code, all of which turned out to be semantically bound to performance characteristics rather than 
    
[^75]: DiVaST：蒸馏小型Transformer用于漏洞与SATD的联合检测

    DiVaST: Distilling a Small Transformer for Joint Vulnerability and SATD Detection

    [https://arxiv.org/abs/2612.32528](https://arxiv.org/abs/2612.32528)

    DiVaST通过层选择、逐标签温度缩放蒸馏以及保留长函数末尾的截断策略，将CodeBERTa-small教师模型蒸馏为高效的三层学生模型，实现了漏洞与SATD的联合检测，以一半计算量保持99.4%的教师性能。

    

    自我承认的技术债务（SATD）与漏洞经常出现在相同的函数中，但在实践中同时检测两者十分困难，原因在于对每个函数运行Transformer代价高昂，且长函数会将其任务标签挤出模型输入范围。本文提出了DiVaST（Distilled Vulnerability and SATD Transformer，蒸馏式漏洞与SATD Transformer），该方法将CodeBERTa-small教师模型蒸馏为一个由教师模型自身层构建的三层学生模型。我们通过层选择和逐标签温度缩放蒸馏来解决教师模型的计算成本问题，并通过保留长函数末尾内容的截断策略来解决任务标签丢失的问题。在包含306,552个C和C++函数的NLBSE'27数据集上评估，我们蒸馏出的学生模型在666,673 GFLOPs和60.53秒运行时间下达到平均F1 0.930。它以教师模型一半的GFLOPs保持其99.4%的F1分数，并将竞赛得分从CodeBERT基线的0.720提升至0.901。

    arXiv:2612.32528v1 Announce Type: cross  Abstract: Self-Admitted Technical Debt (SATD) and vulnerabilities often occur in the same functions, yet detecting both is hard in practice, as running a transformer on every function is expensive and long functions push their task tags out of the model input. This paper proposes DiVaST (Distilled Vulnerability and SATD Transformer), a solution that distills a CodeBERTa-small teacher into a three-layer student built from the layers of the teacher itself. We address the cost of the teacher using layer selection and per-label temperature-scaled distillation, and the lost task tags using truncation that keeps the end of long functions. Evaluated on the NLBSE'27 dataset of 306,552 C and C++ functions, our distilled student reaches average F1 0.930 at 666,673 GFLOPs and 60.53s runtime. It keeps 99.4% of the teacher's F1 at half its GFLOPs and raises the competition score from 0.720 for the CodeBERT baseline to 0.901.
    
[^76]: SERSEM++：代码语言模型中的块感知成员推断

    SERSEM++: Block-Aware Membership Inference in Code Language Models

    [https://arxiv.org/abs/2612.32520](https://arxiv.org/abs/2612.32520)

    SERSEM++是一种白盒成员推断方法，通过结合代码语言模型的整文件表示与经注意力机制聚合的块级表示，同时捕捉全局和局部成员信号，从而更准确地判断源文件是否参与了模型训练。

    

    训练数据污染会损害代码语言模型评估的可靠性，因此需要成员推断方法来判断某个源文件是否被包含在训练语料库中。一种成员推断方法是对源文件中的词元表示进行平均以获得文件级表示。但如果成员证据集中在某个单一的代码块中，将其与文件其余部分一起平均可能会削弱该信号。我们提出了SERSEM++，这是一种白盒成员推断方法，它结合了来自冻结目标模型的整文件表示和块级表示。该方法在词元表示的逐层平均值上训练成员探测器，并通过单头注意力、句法角色池化以及多样性正则化多头注意力来聚合块级表示。将这些分数相结合，使SERSEM++能够同时利用全局和局部化的成员信号。通过探测器……

    arXiv:2612.32520v1 Announce Type: new  Abstract: Training data contamination compromises the reliability of code language model evaluations, motivating membership inference methods that determine whether a source file was included in the training corpus. One approach to membership inference is to average token representations across a source file to obtain a file-level representation. If membership evidence is concentrated in a single code block, averaging it together with the rest of the file may weaken that signal. We present SERSEM++, a white-box membership inference method that combines whole-file and block-level representations from a frozen target model. It trains membership probes on layer-wise averages of token representations and block-level representations aggregated through single-head attention, syntactic role pooling, and diversity-regularized multi-head attention. Combining these scores allows SERSEM++ to exploit both global and localized membership signals. With probes r
    
[^77]: 修复用于解析与生成的文法

    Repairing Grammars for Parsing and Producing

    [https://arxiv.org/abs/2612.32514](https://arxiv.org/abs/2612.32514)

    该论文提出了一种自动化文法修复方法，将文法在“解析输入”与“生成系统可接受的输入”双重角色上的违背视为文法缺陷，并通过先放宽、后收紧的两阶段技术自动修复文法。

    

    基于文法的软件测试是一种广泛使用的技术，可用于测试具有复杂输入格式的系统，前提是拥有高质量的文法。然而在实践中，文法很难编写，且推断得到的文法往往并不完美：从示例中推断的文法常常过于宽松（低近似），导致测试覆盖率不佳；从代码中推断的文法则可能过于宽泛（高近似），增加了生成无效输入的风险；而从自然语言规范生成的文法可能不完整或存在错误。本工作提出了一种新颖的自动化文法修复方法，其关键洞察在于文法具有双重角色：即文法既应能够解析输入，也应能够生成系统所接受的输入。我们将这两个维度上出现的任何违背都视为文法缺陷，并提出了一种两阶段修复技术：先放宽文法以改进解析能力，再收紧文法以限制生成行为。

    arXiv:2612.32514v1 Announce Type: new  Abstract: Grammar-based software testing is a widely used technique to test systems with complex input formats, as long as a high-quality grammar is available. In practice, grammars are difficult to write, and inferred grammars are rarely perfect: grammars inferred from examples are often under-approximate, leading to poor coverage; grammars inferred from code can be over-approximate, increasing the risk of generating invalid inputs; finally, grammars generated from natural language specifications can be incomplete or incorrect. In this work, we present a novel approach for automated grammar repair, predicated on a key insight that a grammar serves a dual role; namely, it should be able to parse inputs and also produce inputs a system accepts. In our work, we treat violations along either of these axes as grammar faults, and propose a two-phase repair technique which loosens the grammar to improve parsing, and tightens the grammar to restrict prod
    
[^78]: 当AI编写代码：重新思考软件工程课程体系

    When AI Writes the Code: Rethinking the Software Engineering Curriculum

    [https://arxiv.org/abs/2612.32431](https://arxiv.org/abs/2612.32431)

    本文通过系统性文献综述识别出十四项AI辅助软件开发所需的核心能力（其中十二项属于人类监督形式），并指出SWEBOK v4和CS2023等现有课程体系均未涵盖这些AI特定能力，为软件工程课程改革提供了证据支持。

    

    当软件开发者在AI助手的辅助下开发软件时，软件工程课程应该教给学生什么？现有的课程指导只能为教师提供部分帮助，而且我们尚不知道有任何一本软件工程教科书是围绕当前AI原生挑战来组织其教学的。本文通过提供来自现有实践和知识体系的证据来支持课程开发。为此，我们首先对AI辅助软件开发的实证研究进行了系统性文献综述，识别出了十四项能力，例如根据需求验证AI生成的代码、判断AI生成的测试是否覆盖了规定的行为、以及决定是修复还是重写生成的代码等。我们将这十四项能力中的十二项解读为人类监督的形式。其次，我们检查了参考课程体系是否已经包含这些内容，发现SWEBOK v4和CS2023均未列出任何AI特定的能力。

    arXiv:2612.32431v1 Announce Type: new  Abstract: What should a software engineering course teach students who develop software with AI assistants? The established curriculum guidance offers instructors only partial help, and we are not aware of a software engineering textbook that organises its teaching around current AI-native challenges. This paper supports curriculum development by providing evidence from existing practice and the body of knowledge. To do so, we first performed a systematic literature review of empirical studies of AI-assisted software development. We identified fourteen competencies, such as verifying AI-generated code against its requirements, judging whether AI-generated tests exercise the specified behaviour, or deciding whether to repair or rewrite generated code. We interpret twelve of the fourteen as forms of human oversight. Second, we checked whether the reference curricula already include them. Neither SWEBOK v4 nor CS2023 lists any of the AI-specific comp
    
[^79]: 面向可靠编码代理的运行时干预

    Runtime Intervention for Reliable Coding Agents

    [https://arxiv.org/abs/2612.32257](https://arxiv.org/abs/2612.32257)

    提出引入专门的子代理在运行时监控、诊断并修复编码代理执行过程中的缺陷，既提升任务解决能力，又保证轨迹数据与单代理训练的兼容性。

    

    基于大语言模型的编码代理通过长时程自主执行来解决仓库级软件工程任务。在这类执行过程中，它们容易出现过程缺陷，这些缺陷既会损害任务的解决效果，也会降低所产生轨迹作为训练数据的价值。人类开发者已经通过在运行时进行干预来缓解此类缺陷，但人工干预难以规模化。为了实现干预的自动化与规模化，我们可以引入专门的子代理来监控执行过程、诊断过程缺陷并执行修复措施。一种直接的修复方式是注入一条指导性提示，指出缺陷并给出纠正建议。然而，提示级别的修复只能对未来行为形成微弱的约束，并且引入了单个代理无法自然产生的外部监督性推理，因此既无法有效纠正执行过程，也无法保持其与单代理训练的兼容性……

    arXiv:2612.32257v1 Announce Type: new  Abstract: Large language model-based coding agents resolve repository-level software engineering tasks through long-horizon autonomous execution. During such executions, they are prone to process defects that undermine both task resolution and the value of the resulting trajectories as training data. Human developers already mitigate such defects by intervening at runtime, but manual intervention is difficult to scale. To automate and scale it, we can introduce dedicated sub-agents to monitor the rollout, diagnose process defects, and perform remediations. A straightforward remediation is to inject a guidance prompt that points out the defect and suggests corrective actions. However, prompt-level remediation only weakly constrains future behavior and introduces external supervisory reasoning that a single agent cannot naturally produce, thereby neither effectively correcting the rollout nor preserving its compatibility with single-agent training a
    
[^80]: 通往合并之路：智能体编写拉取请求被接受的因素与早期预测

    The Road to Merge: Factors and Early Predictors of Acceptance for Agent-Authored Pull Requests

    [https://arxiv.org/abs/2612.32253](https://arxiv.org/abs/2612.32253)

    该论文分析了 65,745 个由智能体编写的拉取请求，利用提交时可获得的 PR、贡献者、仓库及语义特征构建了 LightGBM 模型（AUC 达 0.84）来预测拉取请求能否被合并，并揭示了模型在未见过的编码智能体等场景下泛化能力的局限。

    

    日益增多的由智能体编写的拉取请求（PR）可能会增加开源软件（OSS）维护者的审查工作量。若能在提交时预测其结果，将有助于维护者优先安排审查工作，并帮助从业者评估其拉取请求被合并的可能性。为此，我们分析了 65,745 个由智能体编写的拉取请求，并利用提交时即可获取的 PR 级别、贡献者级别、仓库级别和语义特征，开发了机器学习（ML）模型来预测合并结果。我们选定的轻量级梯度提升机模型达到了 0.84 的受试者工作特征曲线下面积（AUC），不过被拒绝的拉取请求仍然更难被识别出来。除整体预测性能外，我们还检验了模型对来自未见过的仓库、未见过的编码智能体以及后续时段的拉取请求的泛化能力。我们观察到，对于来自未见过的编码智能体的拉取请求，预测性能会出现显著下降。

    arXiv:2612.32253v1 Announce Type: new  Abstract: The growing number of agent-authored pull re- quests (PRs) may increase the review workload of open-source software (OSS) maintainers. Predicting their outcomes at sub- mission time could help maintainers prioritize reviews and practitioners assess the likelihood of their PRs being merged. To examine this, we analyze 65,745 agent-authored PRs and develop machine learning (ML) models to predict merge outcomes using submission-time PR-level, contributor-level, repository-level, and semantic features. Our selected Light Gradient Boosting Machine (LightGBM) model achieves an area under the receiver operating characteristic curve (AUC) of 0.84, although rejected PRs remain more difficult to identify. Beyond overall prediction performance, we examine how well the models generalize to PRs from unseen repositories, unseen coding agents, and later periods. We observe that prediction performance declines significantly for PRs from unseen coding ag
    
[^81]: 智能体操作系统（AOS）：分层定义与控制平面规范

    The Agent Operating System (AOS): Layer Definitions and Control Plane Specification

    [https://arxiv.org/abs/2612.32076](https://arxiv.org/abs/2612.32076)

    该论文提出了智能体操作系统（AOS）的四层参考架构规范，明确了控制平面、运行时平面、系统服务平面与基础设施平面之间的稳定边界，并完整定义了第1层控制平面的功能契约。

    

    智能体操作系统（AOS）参考架构要求在语义控制、运行时执行、系统服务和基础设施之间建立稳定的边界。如果没有这些边界，智能体框架会被描述为操作系统，工作流引擎会与控制平面相混淆，基础设施调度器会被当作智能体运行时，而治理则被当作事后过滤器而非运营职责来添加。本规范为分布式智能体系统定义了一个四层参考堆栈：第1层控制平面、第2层运行时平面、第3层系统服务平面以及第4层基础设施平面。该规范保留了AOS-0001宪章边界：第1层和第2层是AOS的内部平面，而第3层和第4层是AOS通过显式接口使用的外部依赖平面。规范随后定义了第1层的完整功能契约，包括意图管理等内容。

    arXiv:2612.32076v1 Announce Type: cross  Abstract: The Agent Operating System (AOS) reference architecture requires stable boundaries between semantic control, runtime execution, system services, and infrastructure. Without those boundaries, agent frameworks are described as operating systems, workflow engines are confused with control planes, infrastructure schedulers are treated as agent runtimes, and governance is added as an after-the-fact filter rather than an operating responsibility. This specification defines a four-layer reference stack for distributed agentic systems: Layer 1, the Control Plane; Layer 2, the Runtime Plane; Layer 3, the System Services Plane; and Layer 4, the Infrastructure Plane. It preserves the AOS-0001 constitutional boundary: Layers 1 and 2 are internal AOS planes, while Layers 3 and 4 are external dependency planes that AOS consumes through explicit interfaces. The specification then defines the complete functional contract of Layer 1, including Intent M
    
[^82]: DefectPFN：面向异构软件缺陷预测的先验拟合上下文学习

    DefectPFN: Prior-Fitted Contextual Learning for Heterogeneous Software Defect Prediction

    [https://arxiv.org/abs/2612.32068](https://arxiv.org/abs/2612.32068)

    本文提出DefectPFN，一个面向异构软件缺陷预测的先验拟合跨项目学习框架，在目标项目完全无标签的情况下，通过合成源-目标任务训练，结合语义指标编码、兼容性源选择、回退表示与交叉注意力机制，性能超越了使用目标标签的随机森林、XGBoost和TabPFN等监督模型。

    

    软件缺陷预测通常依赖于有标签的目标项目数据，而跨项目方法则必须考虑软件指标和缺陷分布的差异。本研究探讨了在目标缺陷标签不可用的情况下，将先验拟合学习应用于跨项目缺陷预测。我们提出了DefectPFN，它通过合成的源-目标任务进行学习，这些任务涵盖了指标模式、缺陷流行率、分布偏移以及源关系的各种变化。该框架结合了语义指标编码、基于兼容性的源项目选择、学习到的回退表示以及交叉注意力机制。在推理阶段，DefectPFN利用从所选外部项目中获取的有标签数据和无标签的目标项目指标，而无需针对目标项目进行参数更新。我们在来自AEEEM、JIRA和ReLink数据集的31个项目上，将该框架与使用有标签目标数据的随机森林、XGBoost和TabPFN进行了对比评估。结果表明DefectPFN取得了更高的平衡准确率（摘要原文在此处被截断）。

    arXiv:2612.32068v1 Announce Type: cross  Abstract: Software defect prediction often relies on labelled target-project data, while cross-project approaches must account for differences in software metrics and defect distributions. This study investigates prior-fitted learning for cross-project defect prediction when target defect labels are unavailable. We propose DefectPFN, which learns from synthetic source-target tasks covering variations in metric schemas, defect prevalence, distribution shifts and source relationships. The framework combines semantic metric encoding, compatibility-based source selection, a learned fallback representation and cross-attention. During inference, DefectPFN uses labelled data from a selected external project and unlabelled target metrics without target-specific parameter updates. We evaluate the framework on 31 projects from AEEEM, JIRA and ReLink against Random Forest, XGBoost and TabPFN, which use labelled target data. DefectPFN achieves higher balanc
    
[^83]: 长时程编码智能体中的“验证-停止”不对称性：一项纵向单从业者多智能体实地研究与受控多仓库智能体消融研究

    The Verification-Stopping Asymmetry in Long-Horizon Coding Agents: A Longitudinal Single-Practitioner Multi-Agent Field Study and Controlled Multi-Repository Agent Ablation

    [https://arxiv.org/abs/2612.31933](https://arxiv.org/abs/2612.31933)

    该研究通过15个月的实地追踪与210次受控多仓库实验，揭示了编码智能体的“验证-停止不对称性”——框架自动反馈局部执行错误却在模型声称完成任务时停止验证——这是导致长期维护中代码漂移、大量未提交代码与伪断言等质量退化的关键机制。

    

    为什么在单问题基准测试上表现饱和的编码智能体会在数月的维护工作中出现漂移？本研究将一项跨越15个活跃月份的单从业者研究（18.44 GiB的Cursor、Claude Code、Codex与Antigravity使用轨迹，N=28个项目）与210次受控多仓库运行相结合，并通过“验证-停止不对称性”视角来审视这一差距：代理框架会自动返回局部执行错误，却在模型声称达成开放世界层面的完整性时即停止验证。在实地研究中，79.63%的留存代码文件处于未提交状态（在两个工作区中占92.96%的代码行数），16个受测项目中有3个包含222个read_text()/标记类伪断言（其中两个项目占98.20%），且这些伪断言在两个Git仓库中54.05%的修复提交中被共同编辑。人工监督被分割为马拉松式的继续/批准提示（+16.94个百分点，q_BH=0.0122）以及完成声明之后658个大多缺乏线索的质疑挑战，其中39.21%发生在文件编辑之前（在120轮LLM编码中有65.83%出现被破坏的不变量）。已知规则逃逸……（原文在此处截断）

    arXiv:2612.31933v1 Announce Type: cross  Abstract: Why do coding agents that saturate single-issue benchmarks drift over months of maintenance? We pair a single-practitioner study over 15 active months (18.44 GiB of Cursor, Claude Code, Codex, and Antigravity traces, N = 28 projects) with 210 controlled multi-repository runs and examine this gap through the verification-stopping asymmetry: harnesses return local execution errors automatically, yet stop once a model claims open-world completeness. In the field, 79.63% of surviving code files remain uncommitted (92.96% of LOC in two workspaces), and 3/16 tested projects contain 222 read_text()/markup pseudo-assertions (98.20% in two), co-edited in 54.05% of fix commits across both Git repos. Oversight splits between marathon continuation/approval prompts (+16.94 pp, q_BH = 0.0122) and 658 mostly clue-free challenges after completion claims, 39.21% preceding file edits (65.83% broken invariants in 120 LLM-coded rounds). Known-rule escape 
    
[^84]: 方法级缺陷预测：我们究竟走到了多远？

    Method-Level Bug Prediction: How Far Are We?

    [https://arxiv.org/abs/2612.31929](https://arxiv.org/abs/2612.31929)

    该论文在100个开源Java项目上通过统一的流水线大规模重新审视方法级缺陷预测，利用基于LLM的标签清洗、源代码嵌入增强特征以及Inception与Evolution两种真实评估场景，实现了统计显著的性能提升（MCC从0.13提高到0.16）。

    

    软件缺陷的定位与修复成本高昂，这使得方法级缺陷预测（MLBP）成为识别易缺陷方法、减轻开发者负担的一种颇具吸引力的方法。MLBP的进展一直受到三个长期存在的挑战的阻碍：缺陷标签不准确、评估方式不切实际，以及依赖手工构造的特征。我们在100个开源Java项目上大规模地重新审视了MLBP，并在一个统一的流水线中解决了这三个挑战。我们通过基于大语言模型（LLM）的纠缠分离来清洗标签，生成了Noisy（含噪）和Less-Noisy（低噪）两种数据集变体；用源代码嵌入来丰富基于度量的特征；并在两种贴近现实的场景下进行评估：Inception（在方法引入时预测缺陷）和Evolution（在方法演化过程中预测缺陷）。更干净的标签在引入时预测上带来了统计显著的提升，将MCC从0.13提高到0.16，在演化场景下也获得了较小但一致的增益。融合嵌入……

    arXiv:2612.31929v1 Announce Type: new  Abstract: Software bugs are costly to locate and fix, making method-level bug prediction (MLBP) an appealing approach to identifying defect-prone methods and reducing developer effort. Progress in MLBP has been hindered by three persistent chal- lenges: inaccurate bug labels, unrealistic evaluation, and reliance on hand-crafted features. We revisit MLBP at scale across 100 open-source Java projects by addressing all three challenges within a unified pipeline. We clean labels through LLM-based untangling, producing Noisy and Less-Noisy dataset variants; enrich metric-based features with source-code embeddings; and evaluate under two realistic settings: Inception, predicting de- fects at method introduction, and Evolution, predicting defects as methods evolve. Cleaner labels show statistically significant improvement in inception-time prediction, lifting MCC from 0.13 to 0.16, with smaller but consistent gains in the evolution setting. Fused embeddi
    
[^85]: 一枝独秀还是各有千秋？图像生成模型中的能耗与质量之争

    Does One Model Rule Them All? Energy vs. Quality in Image Generation Models

    [https://arxiv.org/abs/2612.31924](https://arxiv.org/abs/2612.31924)

    该论文通过对三个家族五种图像生成模型进行受控能耗实验，发现能耗主要由网络架构决定、参数量和FLOPs等代理指标无法可靠反映真实能耗，并提出以“每焦耳质量”作为衡量能耗与质量权衡的指标。

    

    图像生成模型通常是根据其输出质量来选择的，而其能耗很少被报告，且常常通过浮点运算次数（FLOPs）等代理指标来近似估计。即使是实际测量值，其结果也取决于测量方式的选取。因此，这些代理指标能否真实反映能耗、能耗与质量在不同模型之间如何权衡、以及这些比较在不同测量选择下是否依然成立，目前仍不清楚。在本文中，我们对来自三个家族的五个图像生成模型（AE、VAE、DCGAN、WGAN-GP 和 DDPM）进行了受控实验，使用两种工具在两种训练预算（固定训练轮数和质量目标）下测量训练和推理能耗，并以每焦耳质量作为指标对这些模型进行比较。我们发现，能耗在不同网络之间差异最大，而训练范式只是在共享同一网络的前提下对能耗进行调节。参数量无法按能耗对模型进行有效排序，而 FLOPs 对模型的排序……

    arXiv:2612.31924v1 Announce Type: cross  Abstract: Image generation models are usually chosen for their output quality, while their energy consumption is rarely reported and often approximated by proxies such as floating-point operations (FLOPs). Even measured values depend on how they are obtained. It therefore remains unclear whether such proxies reflect energy, how energy trades off against quality across models, and whether these comparisons hold under different measurement choices. In this paper, we conduct a controlled experiment on five image generation models from three families (AE, VAE, DCGAN, WGAN-GP, and DDPM), measuring training and inference energy with two tools under two training budgets (a fixed number of epochs and a quality target), and compare the models by quality per joule (QpJ). We find that energy differs most between networks, while the training paradigm adjusts it within a shared network. Parameter counts fail to rank the models by energy, and FLOPs rank them 
    
[^86]: ClickGuard：WebXR应用中点击操纵风险的动态检测

    ClickGuard: Dynamic Detection of Click Manipulation Risks in WebXR Applications

    [https://arxiv.org/abs/2612.31892](https://arxiv.org/abs/2612.31892)

    ClickGuard是一种针对A-Frame WebXR应用的动态分析方法，通过结合事件驱动探索、运行时证据模型和四条证据规则，检测呈现目标与实际接收交互对象不一致所导致的点击操纵风险，在521个变异应用基准上达到97.26%精确率和98.52%召回率。

    

    通过浏览器交付的WebXR应用使用户能够通过注视、射线和直接操作与空间控件进行交互。然而，呈现给用户的对象与实际接收交互的对象在运行时可能并不一致，从而产生依赖于场景渲染、射线投射和应用状态的点击操纵风险。我们提出了ClickGuard，这是一种针对A-Frame WebXR应用的动态分析方法，它将事件驱动的探索与运行时证据模型相结合，该模型将扫描器指定的目标、视觉目标和射线投射接收器与状态变化、合成点击转发以及与交互相关的网络请求关联起来。四条证据规则对这些运行时证据进行解释并产生可追溯的发现。在一个包含521个变异应用的受控基准测试中，ClickGuard在带标签的目标-规则试验中实现了97.26%的精确率和98.52%的召回率。对18个选定对象的消融研究进一步表明，导航（navi……）（注：摘要原文在此处被截断）

    arXiv:2612.31892v1 Announce Type: new  Abstract: Browser-delivered WebXR applications enable users to interact with spatial controls through gaze, rays, and direct manipulation. However, the object presented to the user and the object that actually receives an interaction can differ at runtime, enabling click-manipulation risks that depend on scene rendering, raycasting, and application state. We present ClickGuard, a dynamic analysis approach for A-Frame WebXR applications that combines event-driven exploration with a runtime evidence model relating the scanner-designated target, visual target, and raycast receiver to state changes, synthetic click forwarding, and interaction-associated network requests. Four evidence rules interpret this runtime evidence and produce traceable findings. On a controlled benchmark of 521 mutant applications, ClickGuard achieves 97.26% precision and 98.52% recall across labeled target-rule trials. An ablation study on 18 selected subjects shows that navi
    
[^87]: 关注这个空间：人工智能模型集成的安全工具基准测试

    Watch this Space: Benchmarking Security Tools for AI Model Integration

    [https://arxiv.org/abs/2612.31881](https://arxiv.org/abs/2612.31881)

    该论文构建了首个针对AI模型集成应用（“空间”）的安全基准测试，在涵盖96个CVE、40个加载库和13种模型格式的空间上系统评估了11个安全工具检测漏洞可利用性的实际效果。

    

    将通过Hugging Face等平台分发的模型集成到AI应用中，是AI软件供应链的重要组成部分。遵循Hugging Face的术语，我们将这样的应用称为“空间”（space）。一个空间由应用代码、模型工件以及加载和反序列化模型的库组成。每个组件都暴露出自身的攻击面，而组件之间的交互又会产生额外的攻击面。仅仅存在一个易受攻击的组件并不能说明该漏洞是可利用的。本文评估了现有安全工具在判断这些组件交互时漏洞是否可利用方面的有效性。我们在涵盖96个CVE、40个加载库和13种模型格式的空间上，评估了11个安全工具和一个基线个人数据检测器。我们在两个互补的基准上对这些工具进行了评估。可利用性基准包含具有可利用漏洞的空间……

    arXiv:2612.31881v1 Announce Type: cross  Abstract: Integrating models distributed through platforms such as Hugging Face into AI applications is an important part of the AI software supply chain. Following Hugging Face terminology, we call such an application a space. A space combines application code, a model artifact, and the libraries that load and deserialize the model. Each component exposes its own attack surface, and interactions be- tween components create additional attack surfaces. The presence of a vulnerable component alone does not show that a vulnera- bility is exploitable. This paper evaluates how effectively existing security tools assess whether vulnerabilities are exploitable when these components interact. We evaluate 11 security tools and a baseline personal-data detector on spaces covering 96 CVEs, 40 loading libraries, and 13 model formats. We evaluate the tools on two complementary benchmarks. The exploitability benchmark contains spaces with exploitable vulnera-
    
[^88]: 响亮的警报，漏掉的漏洞：专家角色设定与提示框架如何扭曲大语言模型的漏洞检测

    Loud Alarms, Missed Bugs: How Expert Personas and Prompt Framing Skew LLM Vulnerability Detection

    [https://arxiv.org/abs/2612.31867](https://arxiv.org/abs/2612.31867)

    该论文揭示了提示词框架（如专家角色设定）主要影响LLM代码审查器的警报倾向而非真实缺陷识别能力，且判定级别评分会奖励漏掉实际缺陷的警报，因此呼吁评估中披露提示词并区分警报倾向与缺陷识别两个维度。

    

    大语言模型（LLM）代码审查器依赖于规定如何审查代码以及何时发出警告的提示词。然而，相关评估很少披露这些提示词。此外，判定级别的评分将审查器发出警报的频率（警报倾向）与其是否识别出实际缺陷（缺陷识别）混为一谈。我们采用一种经过盲测人类评估者验证的方法来衡量缺陷识别能力。我们在540个C/C++函数上使用九个自编提示词（在角色设定、审查流程和处理方式上各有不同）评估LLM审查器，并在200个函数的子集上使用从已部署工具和出版物中收集的十一个提示词进行评估。我们报告了三个主要发现。首先，判定级别的评分可能会奖励那些未能命中标记缺陷的警报。例如，静态分析器cppcheck对69.9%的漏洞函数发出警报，但未能识别出任何标记的缺陷。其次，提示词主要影响的是警报倾向……

    arXiv:2612.31867v1 Announce Type: cross  Abstract: Large language model (LLM) code reviewers rely on prompts that specify how to review code and when to raise concerns. Yet evaluations rarely disclose these prompts. Verdict-level scoring also conflates how often a reviewer raises an alert (alert propensity) with whether it identifies the actual defect (defect identification). We measure defect identification using a method validated against blinded human raters. We evaluate LLM reviewers on 540 C/C++ functions using nine authored prompts that vary persona, review procedure, and disposition, and on a 200-function subset using eleven prompts collected from deployed tools and publications. We report three main findings. First, verdict-level scoring can reward alerts that miss the labeled defect. For example, the static analyzer cppcheck flags 69.9% of vulnerable functions but identifies the labeled defect in none. Second, prompts primarily affect alert propensity. Across the nine authored
    
[^89]: 学习型正确性评估器能否改进跨生成器的代码选择？

    Do Learned Correctness Evaluators Improve Cross-Generator Code Selection?

    [https://arxiv.org/abs/2612.31789](https://arxiv.org/abs/2612.31789)

    该论文在 6,843 个 Python 程序上系统评估了六种学习型正确性评估器和 27 种 LLM 评判配置在跨生成器代码方案选择中的表现，发现尽管多数方法能超越简单基线，但没有一种能超过结合“生成器成功率先验”与“正确性预测”两种信号所达到的 74.8% 选择准确率。

    

    大型语言模型（LLM）可以为同一个编程任务生成多个解决方案，留给用户在其中进行选择。学习型正确性评估器利用源代码、执行结果或模型内部表示来预测程序的正确性，LLM 也可以充当评判者。我们研究更好的正确性预测是否能带来更好的方案选择。我们在四个基准上，对由三个 LLM 为 2,281 个任务生成的 6,843 个 Python 程序，评估了六种学习型评估器和 27 种 LLM 评判配置。在五折交叉验证中，有五种评估器和 11 种评判配置超过了“倾向于选择无崩溃记录程序”这一简单规则的 66.0% 选择准确率。选择在其他任务上成功率最高的生成器可达到 73.0%。将这两种信号结合可达到 74.8%，这是没有任何一种被评估方法能够超越的水平。然而，当我们排除最强的生成器并比较来自两个……（原文摘要在此处被截断）

    arXiv:2612.31789v1 Announce Type: cross  Abstract: Large language models (LLMs) can generate multiple solutions to the same programming task, leaving users to choose among them. Learned correctness evaluators predict program correctness using source code, execution results, or internal model representations. LLMs can also serve as judges. We investigate whether better correctness prediction leads to better solution selection.   We evaluate six learned evaluators and 27 LLM judge configurations on 6,843 Python programs generated by three LLMs for 2,281 tasks across four benchmarks. In five-fold cross-validation, five evaluators and 11 judge configurations exceed the 66.0% selection accuracy of a rule favoring programs with no recorded crash. Selecting the generator with the highest success rate on other tasks achieves 73.0%. Combining both signals achieves 74.8%, which none of the evaluated methods exceeds. However, when we exclude the strongest generator and compare solutions from two 
    
[^90]: 语气与毒性：揭示围绕AI拉取请求的情感动态

    Tone and Toxicity: Unveiling Affective Dynamics Around AI Pull Requests

    [https://arxiv.org/abs/2612.31770](https://arxiv.org/abs/2612.31770)

    本研究通过对6,673个热门GitHub仓库中269,170个AI代理创建的PR的650,638条评论进行毒性与情感双重分析，首次大规模揭示了人类开发者对AI编程代理工作从赞扬到恶语攻击的情感反应动态。

    

    AI编程代理如今可以自主在GitHub上创建拉取请求，并由人类开发者进行审查。人们对这项工作的反应——从赞扬到恶毒的攻击——会影响代理的成功、人机团队协作动态以及项目的健康程度，但目前对此的了解还不够充分。我们从两个层面研究了人们对六个AI编程代理所创建的拉取请求（PR）的反应：毒性和情感。毒性分析捕捉反应的极端负面端，而情感分析则涵盖反应中日常的积极、消极和中性范围。我们的研究涵盖了6,673个热门GitHub仓库中269,170个PR的650,638条评论。在毒性检测方面，我们使用ToxiCR和ToxiShield工具，并人工审查所有被标记的评论；在情感捕捉方面，我们应用了经过微调的RoBERTa模型。我们对有毒评论的类别、目标对象和语境，以及评论的情感及其分布情况，进行了定量和定性分析。

    arXiv:2612.31770v1 Announce Type: new  Abstract: AI coding agents now open pull requests on GitHub by themselves, and human developers review them. How people react to this work, from praise to toxic outbursts, affects agent success, human-AI team dynamics, and project health, but is not well understood. We study how people react to PRs created by six AI coding agents, at two levels: toxicity and sentiment. Toxicity analysis captures the extreme end, whereas sentiment analysis covers the everyday range of positivity, negativity, and neutrality of reactions. Our study includes 650,638 comments on 269,170 PRs in 6,673 popular GitHub repositories. For toxicity detection, we use ToxiCR and ToxiShield, and review all flagged comments manually. For capturing sentiment, we apply a fine-tuned RoBERTa model. We carry out both quantitative and qualitative analyses of the categories, targets, and contexts of toxic comments, as well as the sentiment of comments, along with their distribution acros
    
[^91]: 基于浏览器的评估可能会夸大网页应用生成的收益

    Browser-Based Evaluation Can Overstate Gains in Web App Generation

    [https://arxiv.org/abs/2612.31761](https://arxiv.org/abs/2612.31761)

    浏览器执行器中的评估偏差会严重夸大强化学习在网页应用生成上的收益，修正执行器错误并用独立执行器与确定性测试验证后发现实际收益并不显著，且可以在训练前通过带已知缺陷的应用来提前检测这种偏差。

    

    浏览器智能体可能会夸大强化学习在网页应用生成方面的收益。我们对一个0.5B参数的代码模型在六次独立训练运行前后的1512个应用进行了评分。在修正了执行器的三个错误后，在相同测试上的估计收益从0-1量表上的0.048降至0.014（差值为0.034，95%置信区间[0.008,0.061]）。在40个新提示上，降幅为0.015（[-0.022,0.056]）；在120个额外提示上，降幅为0.016（[0.0004,0.032]）。训练奖励使用了同一个执行器。在12个保留提示上，平均奖励从0.140上升到0.266。在36个需要JavaScript的任务中，包含脚本块的应用比例从96.8%下降到40.0%。使用独立的执行器和确定性测试并未发现显著收益。我们展示了如何在训练之前通过在带有已知缺陷的应用上测试评估器来检测这种偏差。在我们从29个正常运行的应用中移除所有脚本后，原始执行器在0.5的阈值下通过了28个，而修补后的执行器……（原文在此处截断）

    arXiv:2612.31761v1 Announce Type: cross  Abstract: Browser agents can overstate the gains from reinforcement learning for web app generation. We scored 1512 apps from a 0.5B code model before and after six independent training runs. Correcting three executor errors reduced the estimated gain on the same tests from 0.048 to 0.014 on a 0-1 scale (difference 0.034, 95% CI [0.008,0.061]). The reduction was 0.015 ([-0.022,0.056]) on 40 new prompts and 0.016 ([0.0004,0.032]) on 120 additional prompts. The training reward used the same executor. Mean reward rose from 0.140 to 0.266 on 12 held-out prompts. Across 36 tasks requiring JavaScript, the share of apps with a script block fell from 96.8% to 40.0%. An independent executor and deterministic tests found no significant gain. We show how to detect the bias before training by testing evaluators on apps with known defects. After we removed all scripts from 29 working apps, the original executor passed 28 at a threshold of 0.5, the patched ex
    
[^92]: NusaStack：开放零PyTorch主权印尼AI套件与NusaBench 1.0零泄漏基准测试

    NusaStack: An Open Zero-PyTorch Sovereign Indonesian AI Suite and NusaBench 1.0 Zero-Leakage Benchmarks

    [https://arxiv.org/abs/2612.31735](https://arxiv.org/abs/2612.31735)

    该论文提出了NusaStack v2.4——一个包含15个模型、不依赖PyTorch的开放权重印尼主权AI套件（涵盖文档OCR、语音识别与合成、隐私合规护栏及八种地方方言处理），并配套发布NusaBench 1.0零泄漏基准，系统性解决了以英语为中心的现成模型栈在印尼语生产环境中的失效问题。

    

    在企业、教育、法律、初级医疗、政府科技工程、农业和公共服务等领域的生产级印尼语AI部署中，现成的以英语为中心的模型栈由于上下文长度限制、未脱敏的国民身份标识违反印尼《个人数据保护法》（UU PDP No. 27/2022）、方言与语码转换失效、领域幻觉以及边缘端量化不稳定等问题而系统性失败。我们提出NusaStack v2.4和NusaBench 1.0，这是一个开放权重、零PyTorch依赖的15模型主权印尼AI套件，涵盖12种体裁的多模态文档OCR（NusaDoc v3.0：在n=432样本上使用独立Q4_K_M + mmproj GGUF格式，精确匹配率从3.01%提升至95.14%，字段准确率达99.52%）、语音识别与合成（NusaVoice、NusaSpeak）、符合UU-PDP的隐私护栏（TamengNusa：ONNX F1为0.9756 / 判别F1为0.9967）、八种努桑塔拉地区语言变体（NusaDialek-4B：语域准确率从11.25%提升至70.00%，严格语码转换JSON达96.74%）、8K Matryosh（摘要在此处被截断）。

    arXiv:2612.31735v1 Announce Type: cross  Abstract: Production Indonesian AI deployments across enterprises, education, law, primary care, GovTech engineering, agriculture, and public services fail systematically under off-the-shelf English-centric model stacks due to short context limits, unredacted national identifiers violating Indonesia's Personal Data Protection Law (UU PDP No. 27/2022), dialect and code-switching collapse, domain hallucination, and edge quantization instability. We present NusaStack v2.4 and NusaBench 1.0, an open-weight, zero-PyTorch 15-model sovereign Indonesian AI suite spanning 12-genre multimodal document OCR (NusaDoc v3.0: 3.01%->95.14% exact record, 99.52% field accuracy across n=432 with standalone Q4_K_M + mmproj GGUF), speech ASR/TTS (NusaVoice, NusaSpeak), UU-PDP privacy guardrails (TamengNusa: 0.9756 ONNX / 0.9967 judge F1), eight Nusantara regional varieties (NusaDialek-4B: 11.25%->70.00% register accuracy, 96.74% strict code-switch JSON), 8K Matryosh
    
[^93]: 英伟达 Alpamayo2-Edge-Robotics 能否取代 Nav2？测试视觉-语言-动作模型用于室内导航的经验教训

    Can NVIDIA Alpamayo2-Edge-Robotics Replace Nav2? Lessons from Testing a Vision-Language-Action Model for Indoor Navigation

    [https://arxiv.org/abs/2612.31680](https://arxiv.org/abs/2612.31680)

    本文通过540次闭环仿真，在Unitree G1人形和Go2四足两种机器人上实证比较了零样本NVIDIA Alpamayo 2 VLA模型（含LiDAR安全防护版本）与模块化ROS 2 Nav2基线在室内导航中的表现，填补了对VLA导航能力进行独立闭环评估的空白。

    

    视觉-语言-动作（VLA）模型旨在仅凭RGB观测和自然语言指令直接引导自主机器人，而无需预先构建的地图。英伟达（NVIDIA）最近推出了面向机器人的 Alpamayo 2 Edge，并在室内路径跟随和目标物体导航基准测试中报告了出色的结果。然而，在真实机器人设置下，将基础VLA导航与传统模块化导航系统进行对比的独立闭环评估仍然十分有限。为此，本文对零样本 Alpamayo、包裹反应式LiDAR安全防护的 Alpamayo（Alpamayo + shield）以及模块化 ROS 2 Nav2 基线进行了实证比较，涵盖两种腿式机器人（Unitree G1 人形机器人和 Unitree Go2 四足机器人）、两个仿真器（MuJoCo 和 NVIDIA IsaacSim）、两栋重建的建筑、六条路线以及五个未建图障碍场景，共进行了540次闭环仿真，其中包括360次默认相机运行和180次G1……

    arXiv:2612.31680v1 Announce Type: cross  Abstract: Vision-Language-Action (VLA) models aim to guide autonomous robots directly from RGB observations and natural-language instructions without requiring prebuilt maps. NVIDIA recently introduced Alpamayo 2 Edge for Robotics and reported strong results on indoor route-following and object-goal navigation benchmarks. However, independent closed-loop evaluations comparing foundation VLA navigation against conventional modular stacks in realistic robotic setups remain limited. To this end, this paper presents an empirical comparison of zero-shot Alpamayo, Alpamayo wrapped with a reactive LiDAR safety shield (Alpamayo + shield), and a modular ROS 2 Nav2 baseline across two legged robots (the Unitree G1 humanoid and the Unitree Go2 quadruped), two simulators (MuJoCo and NVIDIA IsaacSim), two reconstructed buildings, six routes, and five unmapped obstacle scenarios across 540 closed-loop simulations, including 360 default-camera runs and 180 G1 
    
[^94]: 验证资源集合中的资源无泄漏性

    Verifying Resource Leak Freedom in Collections of Resources

    [https://arxiv.org/abs/2612.31663](https://arxiv.org/abs/2612.31663)

    提出了一种模块化静态分析方法，通过集体义务抽象和资源集合的精确所有权等思想，验证实际 Java 程序中存储于可变集合（如列表、集合）中的资源不存在泄漏，且无需更改编程模型。

    

    当系统资源——例如套接字、文件句柄或数据库连接——未被释放时，就会发生资源泄漏。先前关于资源泄漏检查器的工作已经展示了如何以模块化方式验证单个资源不存在泄漏。然而，RLC 无法验证通过资源集合进行的资源管理，在这种模式中，资源对象存储在诸如列表或集合等可变集合中，随着时间推移被添加和移除，最后被批量释放。这种模式出现在例如资源池和服务器生命周期管理等场景中。本文提出了一种模块化静态分析，能够检查实际 Java 程序中的资源集合是否无泄漏，而无需对编程模型进行任何更改。我们的分析设计基于三个思想：一种集体义务抽象，将集合视为对其当前内容承担释放责任；资源集合的精确所有权，该……

    arXiv:2612.31663v1 Announce Type: cross  Abstract: A resource leak occurs when a system resource -- such as a socket, file handle, or database connection -- is not disposed. Previous work on the Resource Leak Checker (RLC) has shown how to modularly verify the absence of leaks for individual resources. However, RLC cannot verify resource management through resource collections, where resource objects are stored in mutable collections such as lists or sets, added and removed over time, and finally disposed in bulk. Such patterns arise, e.g., in resource pools and server lifecycle management. This paper presents a modular static analysis that checks that resource collections in real-world Java programs are leak-free, without requiring changes to the programming model. Our analysis design is based on three ideas: a collective obligation abstraction that treats a collection as carrying the disposal responsibility for its current contents; exact ownership of resource collections, which prev
    
[^95]: 通过集成方法缓解基于大语言模型评审器的非确定性问题

    Mitigating Non-Determinism in LLM-Based Judges through Ensembling

    [https://arxiv.org/abs/2612.31630](https://arxiv.org/abs/2612.31630)

    该论文提出通过集成多个大语言模型评审器（对比平均法、多数投票和严格一致三种聚合策略），有效缓解了单个LLM评审器因非确定性行为导致的漏检缺陷和误报问题，提升了自动化评审的可信度。

    

    大语言模型正日益被用作自动化评审器来评估软件产物的正确性。然而，大语言模型表现出非确定性行为：同一个评审器在给定相同输入的情况下，重复执行时可能产生相互矛盾的判定。这种非确定性既可能导致漏检缺陷，也可能导致误报，从而降低了单评审器设计在实践中的可信度。在本文中，我们研究了集成多个基于大语言模型的评审器是否能够缓解这种非确定性。我们评估了来自四个提供商家族（OpenAI、Meta、DeepSeek 和 MistralAI）的两个能力层级（小型和大型）共 17 个大语言模型，并比较了三种将重复判定汇总为单一判定的聚合策略，即平均法、多数投票法和严格一致法。我们在一个包含 2,071 个具有已知真值标签的结构化问题（取自 ScienceQA）的数据集上开展实验。我们进一步构建了双评审器和三评审器的集成方案。

    arXiv:2612.31630v1 Announce Type: new  Abstract: LLMs are increasingly employed as automated judges to assess the correctness of software artifacts. However, LLMs exhibit non-deterministic behavior. The same judge, given the same input, can produce conflicting verdicts across repeated executions. This non-determinism can result in both missed defects and false alarms, reducing the trustworthiness of single-judge designs in practice. In this paper, we investigate whether ensembling multiple LLM-based judges can mitigate this non-determinism. We evaluate 17 LLMs across two capacity tiers (small and large) from four provider families (OpenAI, Meta, DeepSeek, and MistralAI) and compare three aggregation strategies for collapsing repeated judgments into a single verdict, namely averaging, majority voting, and strict agreement. We conduct our experiment on a dataset of 2,071 structured questions with known ground truth, drawn from ScienceQA. We further construct 2-judge and 3-judge ensembles
    
[^96]: 日志之王：日志库的选择是否会影响Python的能耗？

    The Lord of the Logs: Does the Choice of Logging Library Affect Energy Consumption in Python?

    [https://arxiv.org/abs/2612.31623](https://arxiv.org/abs/2612.31623)

    本研究首次使用硬件功率计在5,290次运行中测量并比较了七个Python日志库的能耗，发现Picologging在高频日志记录下能耗约为标准库的一半，而Aiologger约为其八倍。

    

    计算的电力消耗正在快速增长，而微小的实现选择也会加剧这一消耗：日志记录几乎运行在每个服务器、数据管道和训练循环中，其能耗会在数百万次调用中不断累积。然而，据我们所知，日志能耗迄今为止仅在Android应用中被测量过，从未在不同日志库之间进行比较。我们使用硬件功率计测量了七个Python日志库的整机系统能耗，涵盖六种日志记录频率和六种消息大小，共进行了5,290次运行，随后将Hugging Face Transformers和TensorFlow工作负载中的日志库进行了替换。在基准测试中，以每秒10条或更低的频率记录日志时，无论使用哪个库，最多仅增加0.18瓦。在每秒100条和1,000条的频率下，各库之间出现了显著差异：Picologging每条消息消耗的能量约为标准库的一半，而Aiologger则约为标准库的八倍，且日志记录频率通常比消息大小的影响更大。

    arXiv:2612.31623v1 Announce Type: new  Abstract: Computing's electricity use is growing quickly, and small implementation choices add to it: logging runs in almost every server, pipeline, and training loop, and its energy accumulates over millions of calls. Yet, to our knowledge, logging energy has so far been measured only in Android apps, and never compared across logging libraries. We measured the whole-system energy of seven Python logging libraries with a hardware power meter, across six logging rates and six message sizes in 5,290 runs, and then replaced the logging library in Hugging Face Transformers and TensorFlow workloads. In the benchmark, logging at 10 messages per second or less added at most 0.18 W, whichever library was used. At 100 and 1,000 messages per second, the libraries differed: Picologging used about half the energy per message of the standard library and Aiologger about eight times as much, and the logging rate generally mattered more than the message size. Th
    
[^97]: ORDERSEAL：在集合通信库中验证跨版本归约顺序等价性

    ORDERSEAL: Verifying Cross-Version Reduction-Order Equivalence in Collective Communication Libraries

    [https://arxiv.org/abs/2612.31468](https://arxiv.org/abs/2612.31468)

    ORDERSEAL 无需重新训练或修改 NCCL 构建即可验证集合通信库跨版本升级后的归约顺序位级等价性，其核心思路是封存编译器语义并通过影子状态互模拟在启动前重放元数据轨迹来离线证明等价性。

    

    大语言模型（LLM）训练中经常升级 NCCL 等集合通信库以引入新特性，然而归约语义的静默变化会在恢复训练或训练后阶段破坏位级对齐。现有方法要么不健全地重新运行昂贵的训练，要么要求对内核进行侵入式重写以实现可复现求和，要么在缺乏精确归约树和编译器语义的情况下对分块传输进行建模。我们观察到，跨构建版本的差异虽对拓扑敏感，但在启动前已在原生主机规划器内部最终确定，且生产调度在大型张量上呈周期性重复。基于这一观察，我们设计了 ORDERSEAL——一个无需重新训练即可在未修改的 NCCL 构建中检查跨版本归约顺序等价性的验证系统。ORDERSEAL 封存构建时的编译器语义，在启动前通过影子状态互模拟将仅含元数据的轨迹重放至原生主机规划器，并离线逐张量地证明等价性。

    arXiv:2612.31468v1 Announce Type: new  Abstract: LLM training routinely upgrades collective libraries like NCCL for new features, yet silent changes in reduction seman- tics break bitwise alignment during resumed training or post- training. Existing methods either re-run expensive training unsoundly, demand invasive kernel rewrites for reproducible summation, or model chunk transfers without exact reduction trees and compiler semantics. We observe that cross-build divergence is topology- sensitive yet finalized inside the native host planner before launch, while production schedules repeat periodically across large tensors. Based on this observation, we design OR- DERSEAL, a verification system that checks cross-version reduction-order equivalence in unmodified NCCL builds with- out re-training. ORDERSEAL seals build-time compiler se- mantics, replays metadata-only traces through the native host planner before launch via shadow-state bisimulation, and proves equivalence offline on a pe
    
[^98]: 完成任务还是学会方法？编程专业学生如何驾驭生成式AI

    Getting It Done or Learning to Do It? How Programming Students Navigate Generative AI

    [https://arxiv.org/abs/2612.31456](https://arxiv.org/abs/2612.31456)

    对两所大学96名学生的混合方法调查发现，86%的编程学生频繁使用生成式AI但仅12%获得教师的频繁鼓励，揭示了课程设计需在利用AI辅助与培养学生独立理解能力之间寻求平衡的核心矛盾。

    

    生成式AI（GenAI）可以帮助软件工程和编程专业的学生理解疑难概念、获取反馈并克服课程作业中的障碍。然而，同样的工具也可能直接提供答案，使学生绕过作业本应培养的推理和练习过程。因此，教育工作者面临一个设计难题：如何在支持有益AI辅助的同时，保留培养和展示学生独立理解能力的机会？我们在两所大学对计算机科学和商业信息学专业学生开展了一项混合方法调查，结合了对96份完整问卷的描述性分析以及对66名学生提供的159条自由文本回答的归纳编码。学生报告其GenAI使用频率远高于教师鼓励其使用的频率：86%的学生每周至少使用GenAI数次，但仅有12%的学生表示教师会如此频繁地鼓励他们使用。大多数学生认为GenAI既是学习辅助工具又是……

    arXiv:2612.31456v1 Announce Type: new  Abstract: Generative AI (GenAI) can help software engineering and programming students understand difficult concepts, obtain feedback, and overcome obstacles in coursework. The same tools can also supply solutions that let students bypass the reasoning and practice an assignment is intended to develop. Educators therefore face a design problem: how can courses support useful AI assistance while preserving opportunities to develop and demonstrate independent understanding? We conducted a mixed-methods survey among Computer Science and Business Informatics students at two universities, combining descriptive analysis of 96 completed responses with inductive coding of 159 free-text answers from 66 students. Students report frequent GenAI use alongside much less frequent instructor encouragement: 86\% use GenAI at least several times a week, but only 12\% are encouraged by instructors to do so this often. Most perceive GenAI as both a learning aid and 
    
[^99]: 面向真实世界系统的交互式翻译验证

    Interactive Translation Validation for Real-World Systems

    [https://arxiv.org/abs/2612.31446](https://arxiv.org/abs/2612.31446)

    本文提出交互式翻译验证（ITV），将翻译验证从一次性 SMT 求解转化为可检验的证明搜索，其自动证明器 revive 借助编译器自身变换与分析作为提示，能够高效验证 LLVM -O3 中端优化的正确性。

    

    关键系统面临性能与信任的两难困境：像 -O3 这样的激进优化存在错误编译的风险，而经过验证的编译器在性能上相对滞后。我们的长期目标是通过翻译验证（TV）为所有关键系统实现经过验证的 -O3 优化。作为第一步，我们解决了最先进的基于 SMT 的翻译验证中的一个核心挑战：整体式 SMT 求解在实践中无法扩展。我们的关键贡献是将翻译验证从一次性 SMT 求解重新表述为经过检验的证明搜索。我们提出了交互式翻译验证（ITV），它通过可验证的重写与分解（包括循环归纳）将整个函数的验证简化为小型、SMT 可处理的检查。基于 ITV，我们的自动证明器 revive 使用编译流水线中的变换和分析作为不可信的提示来进行回溯搜索，从而验证 LLVM -O3 的过程内中端优化。在来自 10 个真实世界 C 项目的经 -O3 优化的无循环函数上，reviv（摘要在此处被截断）

    arXiv:2612.31446v1 Announce Type: new  Abstract: Critical systems face a performance-trust dilemma: aggressive optimizations like -O3 risk miscompilation bugs, while verified compilers lag in performance. Our long-term goal is verified -O3 for all critical systems through translation validation (TV). As a first step, we address a central challenge in state-of-the-art SMT-based TV: monolithic SMT solving does not scale in practice. Our key contribution reformulates TV from one-shot SMT solving into checked proof search. We introduce interactive translation validation (ITV), which reduces whole-function validation to small, SMT-tractable checks via verifiable rewriting and decomposition, including loop induction. Built on ITV, our automated prover revive verifies the intraprocedural middle-end optimizations of LLVM's -O3 using the pipeline's transformations and analyses as untrusted hints for backtracking search. On -O3-optimized loop-free functions across 10 real-world C projects, reviv
    
[^100]: looktap：一个让LLM智能体查看和操作移动应用的紧凑文本接口

    looktap: A Compact Text Interface for LLM Agents to See and Operate Mobile Apps

    [https://arxiv.org/abs/2612.31436](https://arxiv.org/abs/2612.31436)

    looktap是一个开源命令行工具，让AI编程智能体能以约1KB文本形式查看和操作iOS/Android应用界面，并在单次调用中同时完成读取与操作，比现有移动自动化工具更轻量高效。

    

    AI编程智能体现在已经为移动应用编写了大量代码，但它们很少能看到自己正在构建的应用。现有的移动自动化工具是为测试脚本和人类测试人员设计的。当智能体驱动这些工具时，它们会返回庞大的XML树或全尺寸截图，每一步需要多次调用，并且启动需要几十秒。每次调用都是一次额外的模型往返，而返回的每一千字节数据都会占用智能体的上下文。我们提出了looktap，这是一个开源的命令行工具，它让智能体能够以大约一KB的文本形式读取iOS或Android屏幕，通过元素的可见标签对元素进行操作，并在同一次调用中获得操作后的屏幕内容。它可以在iOS模拟器、Android模拟器和真实手机上运行，无需服务器，也没有包依赖。我们在相同的12步场景下，将looktap与其他八种工具（Appium、Appium MCP、Maestro MCP、mobile-mcp、ios-simulator-mcp、MobileBuildMCP、idb和adb）进行了比较，每种工具各运行10次。

    arXiv:2612.31436v1 Announce Type: cross  Abstract: AI coding agents now write much of the code for mobile apps, but they rarely see the app they are building. Existing mobile automation tools were built for test scripts and human testers. When an agent drives them, they return large XML trees or full-size screenshots, need several calls per step, and take tens of seconds to start. Every call is another model round trip, and every kilobyte returned stays in the agent's context. We present looktap, an open-source command-line tool that lets an agent read an iOS or Android screen as about one kilobyte of text, act on elements by their visible label, and get the resulting screen back in the same call. It runs on iOS simulators, Android emulators and real phones, needs no server and has no package dependencies. We compare looktap with eight other tools (Appium, Appium MCP, Maestro MCP, mobile-mcp, ios-simulator-mcp, MobileBuildMCP, idb and adb) on the same 12-step scenario, 10 runs each, on
    
[^101]: 本科生智能体软件工程中“大象-金鱼”交互模型的实证评估

    Empirical Evaluation of the Elephant--Goldfish Interaction Model in Undergraduate Agentic Software Engineering

    [https://arxiv.org/abs/2612.31409](https://arxiv.org/abs/2612.31409)

    一项AI主导的实证研究基于密歇根大学软件工程课程107份学生报告，发现“大象-金鱼”智能体交互工作流中的对抗性“金鱼”步骤最受学生欢迎且被认为最有价值，而代码与规格分离的基本理念几乎对所有学生都行之有效。

    

    本报告呈现了一项由AI主导的描述性实证评估，研究了本科生在课程作业中如何使用和感知“大象-金鱼”智能体AI交互工作流。我们分析了来自一门高年级软件工程课程（密歇根大学EECS 481，作业2）的107份提交报告。我们分析了“大象-金鱼”模型九个顺序流程步骤的完成率和满意度（R1），并对“无代码”谄媚者挑战步骤进行了专门的定性分析（R2）。我们还考察了与一次性提示相比该流程的整体优缺点（R3）、提示实用性模式（R4）以及整体流程时长（R5）。从宏观层面看，我们发现：（1）金鱼步骤，尤其是对抗性的步骤，非常受欢迎且被视为有价值；（2）将代码与规格说明分离的基本理念几乎对每位学生都行之有效；（3）“大象-金鱼”……

    arXiv:2612.31409v1 Announce Type: cross  Abstract: This report presents an AI-conducted descriptive empirical evaluation of how undergraduate students used and perceived the Elephant--Goldfish agentic AI interaction workflow in a course assignment. We analyze 107 submission reports from an upper-level software engineering course (University of Michigan EECS 481, Homework 2). We analyze completion and satisfaction rates for nine sequential Elephant--Goldfish model process steps (R1). We qualitatively analyze the ``No Code'' Sycophant Challenge step in particular (R2). We also consider overall process strengths and weaknesses compared to one-shot prompting (R3), prompt utility patterns (R4), and overall process durations (R5).   At a high level, we find that: (1) the Goldfish steps, especially the adversarial ones, were very popular and were seen as valuable; (2) the basic idea of separating the code and the specification worked well for nearly every student; and (3) the Elephant--Goldfi
    
[^102]: PortBench：衡量CPU到GPU代码生成中正确性与速度之间差距的基准

    PortBench: Measuring the Gap Between Correctness and Speed in CPU-to-GPU Code Generation

    [https://arxiv.org/abs/2612.31395](https://arxiv.org/abs/2612.31395)

    PortBench是一个包含258个CPU到GPU移植任务的GPU代码效率基准，揭示了现有模型虽然代码正确率高达96.5%，但生成的GPU代码运行效率普遍不足，仅在38.4%的任务上达到相对参考实现10倍的速度提升，并识别出模拟、物理、地球科学和数据系统等领域的关键效率差距。

    

    仅凭正确性并不能保证高效的GPU实现。我们提出了PortBench，这是一个包含258个CPU到GPU移植任务的效率基准，涵盖16个类别，采用隐藏输入检查以及与固定的直接GPU参考实现进行成对H100计时比较。我们评估了七种模型-代理配置，在代码生成过程中不使用目标GPU反馈。最准确的配置达到了96.5%的正确率，但仅在38.4%的任务上超过参考实现10倍；在所有配置中，共有111个任务获得了正确的移植结果但未能实现十倍的速度提升。生成时间和API等效成本产生了不同的帕累托前沿，揭示了仅凭性能排名无法发现的权衡关系。类别级分析识别出模拟、物理、地球科学和数据系统等领域存在的差距，为提升GPU效率提供了具体的工作负载。

    arXiv:2612.31395v1 Announce Type: cross  Abstract: Correctness alone does not guarantee an efficient GPU implementation. We introduce PortBench, an efficiency benchmark of 258 CPU-to-GPU porting tasks across 16 categories, with hidden-input checks and paired H100 timing against fixed direct GPU references. We evaluate seven model--agent configurations without target-GPU feedback during generation. The most accurate configuration achieves 96.5% correctness but exceeds the reference by $10\times$ on only 38.4% of tasks; across all configurations, 111 tasks have a correct observed port but no tenfold improvement. Generation time and API-equivalent cost produce different Pareto frontiers, revealing tradeoffs hidden by performance rankings alone. Category-level analysis identifies gaps in simulation, physics, earth science, and data systems, providing concrete workloads for improving GPU~efficiency.
    
[^103]: TwinEnv-Bench：通过反事实评估软件智能体的被动与主动环境适应能力，超越“温室”沙箱

    TwinEnv-Bench: Beyond Greenhouse Sandboxes via Counterfactual Evaluation of Reactive and Proactive Environment Adaptation in Software Agents

    [https://arxiv.org/abs/2612.28863](https://arxiv.org/abs/2612.28863)

    提出反事实基准TwinEnv-Bench，通过基线与单变量变化的成对Linux沙箱评估软件智能体的环境适应能力，揭示前沿模型99.0%的基线能力在环境变化下崩塌至48.3%，暴露了训练与推理环境错配的严重隐患。

    

    现代软件和终端智能体在具有宽松默认配置的统一“温室”容器中进行后训练和评估，由此产生了结构性的训练-推理环境错配，掩盖了模型能否真正适应异构主机这一问题。我们提出了TwinEnv-Bench，这是一个包含93个脚本、系统和数据工程任务的反事实基准。这些任务在完全相同的显式契约提示、工作区和主机隔离验证器条件下，成对部署于基线环境与单变量变化的Linux沙箱中，从而将“会浮现错误的交互暴露型变化”与“样本静默但主机可发现的部署潜伏型变化”进行对比。在九个前沿模型和5,022条配对轨迹上的实验显示，99.0%的基线能力崩塌至48.3%的端到端目标Pass@1和33.6%的严格三次运行可靠性，且零次出现反向转变；失败的潜伏型运行会以基线努力水平提前退出，而57.0%的探测失败仍然未能成功……

    arXiv:2612.28863v1 Announce Type: new  Abstract: Modern software and terminal agents are post-trained and evaluated inside uniform "greenhouse" containers with permissive defaults, creating a structural train-inference environment mismatch that hides whether models can genuinely adapt to heterogeneous hosts. We introduce TwinEnv-Bench, a counterfactual benchmark of 93 scripting, systems, and data-engineering tasks paired across baseline and single-variable shifted Linux sandboxes under identical explicit-contract prompts, workspaces, and host-isolated verifiers, contrasting error-surfacing interactive-exposed shifts against sample-silent yet host-discoverable deployment-latent shifts. Across nine frontier models and 5,022 paired trajectories, 99.0% baseline competence collapses to 48.3% End-to-End Target Pass@1 and 33.6% strict three-run reliability with zero reverse transitions, as failing latent runs exit prematurely at baseline effort while 57.0% of probed failures still fail to tra
    
[^104]: MDOBench：一个面向多学科设计优化的编程基准测试

    MDOBench: A Coding Benchmark for Multidisciplinary Design Optimization

    [https://arxiv.org/abs/2612.27619](https://arxiv.org/abs/2612.27619)

    该论文提出了MDOBench，这是首个包含66个多学科设计优化问题的编程基准测试，用于评估大语言模型实现和求解中等至高维MDO问题的能力。

    

    多学科设计优化将数值优化应用于涉及多个学科的工程设计问题。具有中等至大量设计变量的MDO问题通过基于梯度的MDO工作流程来求解。实现这些工作流程需要编写三个组件：将设计变量映射到目标和约束的原始模型、计算目标梯度和约束雅可比矩阵的导数模型，以及整体的MDO求解算法。大语言模型可以帮助减少这种实现工作量，而这正是使用这些方法的一个关键瓶颈。然而，目前尚无现有基准测试能够检验大语言模型在实现和求解广泛的中等至高维MDO问题方面的能力。我们提出了MDOBench，这是一个由66个MDO问题组成的基准测试，采用无LLM的测试框架，通过基于开源工具的参考实现来评估模型提交的代码。

    arXiv:2612.27619v1 Announce Type: new  Abstract: Multidisciplinary design optimization (MDO) applies numerical optimization to engineering design problems that involve multiple disciplines. MDO problems with moderate to large numbers of design variables are solved using gradient-based MDO workflows. Implementing these workflows requires coding three components: the primal model mapping design variables to the objective and constraints, the derivative model computing the objective gradient and constraint Jacobian, and the overall MDO solution algorithm. Large language models (LLMs) can help reduce this implementation effort, which is a critical bottleneck in the use of these methods. However, no existing benchmark tests LLMs on their ability to implement and solve a broad suite of moderate- to high-dimensional MDO problems. We introduce MDOBench, a benchmark consisting of 66 MDO problems with an LLM-free harness that evaluates submissions using reference implementations that draw on ope
    
[^105]: 解决任务还是构建意大利面条式代码库？SpaghettiCodeBench：超越任务完成的代码库可维护性基准测试

    Solving Tasks or Building Spaghetti Repositories? SpaghettiCodeBench: Benchmarking Repository Maintainability Beyond Task Completion

    [https://arxiv.org/abs/2612.25624](https://arxiv.org/abs/2612.25624)

    提出 SpaghettiCodeBench 两阶段基准测试，将从零构建代码库与独立维护任务解耦，通过维护成功率（Future Pass@20）和 token 成本（Token Tax）衡量下游可维护性，发现各模型构建的代码库可维护性显著低于干净的参考代码库。

    

    编码智能体所构建的代码库日益成为未来工作的起点，然而现有的基准测试通常仅以通过即时测试来评分。这忽视了冗长、重复或相互纠缠的“意大利面条式”代码，直到后来的维护者必须理解或扩展这些代码时问题才会暴露。为了直接衡量下游可维护性，我们提出了 SpaghettiCodeBench，这是一个两阶段基准测试，将从零开始的代码库构建与独立的维护任务解耦。在 30 个任务族上，构建者根据累积的需求构建代码库，随后独立的维护者在固定的 20 轮交互预算下，分别在构建的代码库和干净的参考代码库上解决未来的维护任务。我们主要通过维护成功率（Future Pass@20）和相对于参考代码库的 token 成本（Token Tax）来评估可维护性。在 10 个构建者模型中，Future Pass@20 的范围从 50.3% 到 74.7%，低于参考代码库的 93.3%，且成功的编辑需要……（摘要在此处截断）

    arXiv:2612.25624v1 Announce Type: cross  Abstract: Coding agents increasingly build repositories whose code becomes the starting point for future work, yet benchmarks usually score only passing immediate tests. This overlooks verbose, duplicated, or tangled spaghetti code until a later maintainer must understand or extend it. To measure downstream maintainability directly, we present SpaghettiCodeBench, a two-stage benchmark that decouples from-zero repository construction from independent maintenance. Across 30 task families, builders construct repositories over cumulative requirements, and independent maintainers then solve future maintenance tasks under a fixed 20-turn budget on each repository and a clean reference. We evaluate maintainability primarily through maintenance success (Future Pass@20) and token cost relative to the reference (Token Tax). Across 10 builder models, Future Pass@20 ranges from 50.3\% to 74.7\%, below the 93.3\% reference rate, and successful edits require 
    
[^106]: WindBench上的推理长度、计算误差与条件稀释

    Reasoning Length, Calculation Errors and Condition Dilution on WindBench

    [https://arxiv.org/abs/2612.24519](https://arxiv.org/abs/2612.24519)

    WindBench是首个针对风能多步数值计算的闭卷基准测试，包含1000个可独立验证的计算题，评估显示模型准确率随给定数值条件数量增加而普遍下降，揭示了LLM在长推理过程中的“条件稀释”现象。

    

    大语言模型（LLM）在风能领域的评估此前主要集中于领域知识和文档检索，缺乏一个统一的闭卷基准来评估多步数值计算并具有可独立验证的结果。同时，在长推理过程中，模型对工程问题中给定数值条件的注意力分配如何演变也尚不清楚。本研究开发了WindBench，用于评估LLM能否在多步风能计算中正确应用多个给定参数。该基准包含1000个题目，涵盖10个风能子领域，其中875个多步计算题目附有规定的运行参数和独立重新计算的参考值。回答须采用指定单位，并依据预先设定的相对容差进行评分。在7个前沿模型和3个小型开源模型的评估中，随着给定数值条件数量的增加，模型准确率普遍下降（摘要至此截断）。

    arXiv:2612.24519v1 Announce Type: new  Abstract: Evaluations of large language models (LLMs) in wind energy have focused primarily on domain knowledge and document retrieval, leaving multistep numerical calculation without a unified closed-book benchmark with independently verifiable results. How attention allocated to numerical conditions specified in an engineering problem evolves over a long reasoning trace also remains unclear. Here, WindBench was developed to assess whether LLMs can apply multiple given parameters across multistep wind energy calculations. The benchmark comprises 1,000 items spanning 10 wind energy subdomains, including 875 multistep calculation items supplied with prescribed operating parameters and independently recomputed reference values. Responses are required in specified units and graded against prespecified relative tolerances. Across 7 frontier models and 3 small open-source models, accuracy generally decreased as the number of given numerical conditions 
    
[^107]: 面向基于LLM的微服务诊断的对象锚定证据访问

    Object-Grounded Evidence Access for LLM-Based Microservice Diagnosis

    [https://arxiv.org/abs/2612.24256](https://arxiv.org/abs/2612.24256)

    通过让LLM诊断智能体跨遥测源追踪运行时对象（MModel），相比直接查询平均减少53.5%的工具调用和51.4%的token消耗，并能更快速、更准确地诊断微服务故障。

    

    两个诊断智能体在识别同一个微服务故障时，所需的调查工作量可能相差悬殊。我们研究了当智能体能够跨遥测数据源追踪运行时对象时，其更早得出正确诊断的频率。我们使用MModel，这是一个受UModel以对象为中心的可观测性方法启发的实现。我们在91个注入的故障事件（其中27个包含并发故障）上，比较了直接源查询、对象范围读取以及带显式拓扑导航的对象范围读取三种方式。完整的MModel条件结合了两个软件版本的运行结果。相对于直接查询，完整MModel平均减少了53.5%的工具调用次数和51.4%的输入token数量，中位耗时从155.4秒降至112.9秒。我们使用配对结果计数来界定两种接口最终都成功但只有一种在回顾性阈值内完成的频率。在两者均解决的75个事件中，至少有66个事件在使用M……（摘要在此处截断）

    arXiv:2612.24256v1 Announce Type: new  Abstract: Two diagnostic agents can identify the same microservice failure after very different amounts of investigation. We study how often an agent reaches a correct diagnosis earlier when it can follow runtime objects across telemetry sources. We use MModel, an implementation informed by UModel's object-centric approach to observability. We compare direct source queries, object-scoped reads, and object-scoped reads with explicit topology navigation on 91 injected incidents, including 27 with concurrent faults. The full MModel condition combines runs from two software revisions. Relative to direct queries, full MModel used 53.5% fewer tool calls and 51.4% fewer input tokens on average. Median elapsed time fell from 155.4 to 112.9 seconds. We use paired outcome counts to bound how often both interfaces ultimately succeeded but only one finished within a retrospective threshold. Of 75 incidents both solved, at least 66 took at most 35 calls with M
    
[^108]: BigRabbit：采用动态合适批次大小的并发本地 MoE 服务引擎

    BigRabbit: Concurrent Local MoE Serving with Dynamic Right-Sized Batching

    [https://arxiv.org/abs/2612.22935](https://arxiv.org/abs/2612.22935)

    BigRabbit 通过一个可证明存在唯一最优批次大小的性能模型和在线学习器，动态追踪消费级 GPU 上卸载式 MoE 服务中的最优批次大小，相比串行执行和数据中心式连续批处理，解码吞吐量最高分别提升 6.35 倍和 1.86 倍。

    

    arXiv:2612.22935v1 公告类型：新论文。摘要：在消费级 GPU 上自托管的混合专家（MoE）模型日益需要同时服务并发用户和并行智能体。由于模型权重超出 GPU 显存容量，本地引擎只能在 GPU 上保留一个专家缓存，而该缓存会与请求状态争夺显存。因此，解码吞吐量会在某个内部批次大小处达到峰值，且该峰值批次大小会随上下文增长而缩小，而现有引擎均未能命中这一峰值：串行执行会损失高达 6.35 倍的解码吞吐量，数据中心式的连续批处理则会损失高达 1.86 倍。我们提出了 BigRabbit，一种在整个服务过程中始终保持批次大小合适的卸载式 MoE 服务引擎。BigRabbit 基于三个核心思想：（1）一个仅凭两个工作负载参数即可预测专家缓存缺失的性能模型，并且可证明该模型存在唯一的最优批次大小；（2）一个追踪该最优值的在线学习器，我们证明了它在不知道未来请求到达情况或输出长度的情况下，能够近似离线的全知调度策略；（3）一个 CUDA 虚拟——（摘要截断）

    arXiv:2612.22935v1 Announce Type: new  Abstract: Self-hosted mixture-of-experts (MoE) models on consumer GPUs increasingly serve concurrent users and parallel agents. Because their weights exceed GPU memory, local engines keep only an expert cache on the GPU, where it competes with request state for memory. Decode throughput therefore peaks at an interior batch size that shrinks as contexts grow, and existing engines miss it: serial execution forfeits up to 6.35x decode throughput, and datacenter-style continuous batching loses up to 1.86x. We present BigRabbit, an offloaded MoE serving engine that keeps the batch right-sized throughout serving. BigRabbit rests on three ideas: (1) a performance model that predicts expert misses from only two workload parameters and provably has a unique optimal batch size; (2) an online learner that tracks this optimum, which we prove approximates an offline clairvoyant schedule without knowing future arrivals or output lengths; and (3) a CUDA virtual-
    
[^109]: 针对CWE特定专家模型在行级漏洞定位中的实证评估

    An Empirical Evaluation of CWE-Specific Experts for Line-Level Vulnerability Localization

    [https://arxiv.org/abs/2612.19705](https://arxiv.org/abs/2612.19705)

    本文通过实证比较两种基于CWE类别训练专家的混合专家架构（MoE-Exclude与MoE-OneHot）和单一模型，评估混合专家架构能否改善易受攻击函数内部的行级漏洞定位。

    

    本研究探讨了将由针对单个通用缺陷枚举（CWE）类别训练的模型组合而成的混合专家架构是否能改善行级漏洞定位。自动化漏洞检测可帮助开发者在大型代码库中筛查潜在的易受攻击函数。而要修复漏洞，开发者在检测到易受攻击函数之后，还需要缩小范围确定应检查哪些代码行。已有研究报道混合专家架构可以改善函数级漏洞检测，这促使我们测试它是否也能改善易受攻击函数内部的行级定位。我们将两种MoE架构与单一模型进行了比较：针对每个专家模型，MoE-Exclude在训练时排除来自其他CWE的漏洞函数，而MoE-OneHot则将来自其他目标CWE的漏洞函数与非漏洞函数一同作为负样本处理。我们针对BigVul各数据划分中最常见的五种已知CWE展开实验。

    arXiv:2612.19705v1 Announce Type: new  Abstract: This study investigates whether mixture-of-experts (MoE) architectures that combine models trained for individual Common Weakness Enumeration (CWE) categories improve line-level vulnerability localization. Automated vulnerability detection helps developers screen large codebases for potentially vulnerable functions. To fix a vulnerability, developers also need to narrow down which lines to inspect after a vulnerable function has been detected. Prior work has reported that MoE can improve function-level vulnerability detection, motivating us to test whether it can also improve line-level localization within vulnerable functions. We compared two MoE architectures with a single model. For each expert, MoE-Exclude omitted vulnerable functions from other CWEs from training, whereas MoE-OneHot treated those from other target CWEs as negatives alongside non-vulnerable functions. We targeted the five most frequent known CWEs in each BigVul split
    
[^110]: BorrowSanitizer（借用检查器）

    BorrowSanitizer

    [https://arxiv.org/abs/2612.19480](https://arxiv.org/abs/2612.19480)

    本文提出基于 LLVM 原生插桩的 Rust 违规检测工具 BorrowSanitizer（BSan），可高效检测 Tree Borrows 违规，比解释器 Miri 快 5.6 倍且内存占用减少 74%，解决了现有多语言遗留系统测试的瓶颈。

    

    Rust 编程语言因其静态安全保证而日益流行，而这些保证依赖于严格的别名规则。然而，现实中的 Rust 代码经常使用 "unsafe" 代码块和 C/C++ 外部函数接口（FFI），它们可能违反这些规则并导致未定义行为。虽然像 Miri 这样的解释器能够检测此类违规，但其高昂的开销和有限的 FFI 兼容性阻碍了在 Rust 正快速普及的多语言遗留系统中进行测试。我们提出了 BorrowSanitizer（BSan），一个基于 LLVM 的检测器，通过原生插桩来检测 Tree Borrows 违规。BSan 将最小化的 Rust 类型信息下沉到 LLVM IR 中，插入插桩代码以跟踪指针来源，并使用混合延迟引用计数在运行时修剪分配元数据。在将 BSan 与 Miri、MiriLLI 和 CapsLock 进行比较的评估中，BSan 的挂钟时间比 Miri 快 5.6 倍，内存占用减少 74%。

    arXiv:2612.19480v1 Announce Type: new  Abstract: The Rust programming language is increasingly popular for its static safety guarantees, which rely on strict aliasing rules. However, real-world Rust code frequently uses "unsafe" blocks and C/C++ foreign function interfaces (FFI) that can violate these rules and cause undefined behavior. While interpreters like Miri can detect such violations, their high overhead and limited FFI compatibility hinder testing in the multilanguage legacy systems where Rust is rapidly being adopted. We present BorrowSanitizer (BSan), an LLVM-based sanitizer that detects Tree Borrows violations via native instrumentation. BSan lowers minimal Rust type information into LLVM IR, inserts instrumentation to track pointer provenance, and prunes allocation metadata at runtime using hybrid deferred reference counting. In evaluations comparing BSan with Miri, MiriLLI, and CapsLock, BSan is 5.6$\times$ faster than Miri in wall-clock time with 74% less memory$\unicode
    
[^111]: 源代码是否存在，能否运行？机器人学领域的代码可用性与可复现性研究

    Is the Source Code There, and Does It Run? Availability and Reproducibility in Robotics

    [https://arxiv.org/abs/2612.13548](https://arxiv.org/abs/2612.13548)

    该研究首次在全领域尺度上量化了机器人学的代码可用性问题，筛查了2015-2026年ICRA、IROS两大会议及三本IEEE期刊共44,478篇论文，发现仅7.8%的论文声明代码可用（会议比例从约1%升至约20%，期刊明显滞后），并为其中92%的论文成功定位了代码仓库链接。

    

    机器人学论文越来越多地声称其源代码是可用的，但究竟有多少论文真正提供了代码链接、这些代码需要什么条件才能运行、以及它们如今是否仍能运行，这些问题尚未在整个领域的尺度上得到测量。我们筛查了 IEEE Xplore 数据库中 2015 年至 2026 年间发表在两大旗舰机器人会议 ICRA 和 IROS，以及三本 IEEE 期刊 RA-L、T-RO 和《机器人与自动化杂志》上的全部 44,478 篇论文。通过一个关键词流水线并对每个边界案例进行人工审核，我们发现了 3,471 篇论文（7.8%）在摘要中声明代码已经或将可用。这一比例从 2015 年的约 1% 增长到 2025 年 ICRA 和 IROS 论文的约 20%，而期刊的占比仍远低于会议。通过在摘要、项目网站、论文 PDF 及其 arXiv 版本中查找每个代码仓库，并在 GitHub 上进行搜索，我们为声称代码现已可用的 2,993 篇论文中的 92% 找到了链接，其中 84% 的链接来自作者本人。

    arXiv:2612.13548v1 Announce Type: cross  Abstract: Robotics papers increasingly say that their source code is available, but how many actually point to it, what that code needs in order to run, and whether it still runs, have not been measured at the scale of a whole field. We screened the IEEE Xplore records of all 44,478 papers published in the two flagship robotics conferences, ICRA and IROS, and three IEEE journals, RA-L, T-RO and the Robotics & Automation Magazine, from 2015 to 2026. A keyword pipeline with hand review of every borderline case found 3,471 papers (7.8%) whose abstract says code is, or will be, available. The share grew from about 1% in 2015 to about 20% of ICRA and IROS papers in 2025, while the journals stayed far lower. Looking for each repository in the abstract, on the project website, in the paper's PDF or its arXiv version, and by searching GitHub, we found a link for 92% of the 2,993 papers that say their code is available now, 84% from the authors themselve
    
[^112]: SA-UML：在UML中建模集成式安全架构

    SA-UML: Modeling Integrated Security Architectures in UML

    [https://arxiv.org/abs/2611.39270](https://arxiv.org/abs/2611.39270)

    本文提出SA-UML这一UML扩展，通过构造型、标记值和约束将安全架构描述直接集成到整体软件架构描述中，案例研究与用户研究表明该方法可减少冗余与同步问题，且理解时间更短、实用性获得认可。

    

    将安全架构描述（SAD）与整体架构描述（AD）分开维护可能会引入冗余和同步问题。现有的安全建模方法通常只针对特定的安全方面、领域或分析任务，而非通过设计将SAD集成到AD中。本文提出了安全架构UML扩展（SA-UML），它能够在整体AD内建模集成式的SAD。SA-UML通过UML构造型、标记值和约束在整体架构描述中表示安全概念及其架构关系。我们通过一个案例研究对该方法进行了演示，对一个虚构的文档门户的结构视图和行为视图进行建模。一项探索性问卷研究（n = 27）考察了参与者如何解读预定义的组件图。记录显示，在SA-UML条件下页面级完成时间更短，且参与者认为该方法是有用的，而……

    arXiv:2611.39270v1 Announce Type: cross  Abstract: Maintaining a security architecture description (SAD) separately from the overall architecture description (AD) can introduce redundancies and synchronization problems. Existing security modeling approaches typically address specific security aspects, domains, or analysis tasks rather than integrating SADs into ADs by design. This paper presents the Security Architecture UML profile (SA-UML), which enables modeling integrated SADs within ADs. SA-UML represents security concepts and their architectural relationships through UML stereotypes, tagged values, and constraints within the overall AD. We demonstrate it in a case study modeling structural and behavioral views of a fictional document portal. An exploratory questionnaire study (n = 27) examines how participants interpret predefined component diagrams. Recorded page-level completion times were shorter in the SA-UML condition, and participants perceived the approach as useful, while
    
[^113]: SCOPE-DT：面向智能体数字孪生的依赖感知权限遏制与恢复

    SCOPE-DT: Dependency-Aware Authority Containment and Recovery for Agentic Digital Twins

    [https://arxiv.org/abs/2611.38064](https://arxiv.org/abs/2611.38064)

    SCOPE-DT框架通过集成依赖感知遏制、基于纪元的执行许可和特定事件恢复义务，在智能体数字孪生中实现了依赖故障下的精细权限控制，将不安全执行率降至1%以下，同时保持了96%以上未受影响安全提案的完成率。

    

    智能体数字孪生需要能够适应依赖故障的执行权限，同时避免不必要地暂停独立操作。本文提出了SCOPE-DT，一个集成了依赖感知遏制、基于纪元的执行许可和特定事件恢复义务的框架。行动需求处理强制性、替代性和法定人数依赖，而恢复流程将证据更新、补偿和调解与正常执行分离。在跨三个领域和八种事件场景的288次评估运行中，SCOPE-DT记录的平均不安全执行率为每个提案0.66%至0.94%，并完成了96.35%至96.69%的未受影响安全提案。平均过早恢复率为0.93%，而完全策略重新评估的该率为5.22%。许可测试和敏感性分析揭示了残留的执行失败以及对准确依赖记录的依赖。

    arXiv:2611.38064v1 Announce Type: cross  Abstract: Agentic digital twins require execution authority that adapts to dependency failures without unnecessarily suspending independent operations. This paper presents SCOPE-DT, a framework that integrates dependency-aware containment, epoch-bound execution permits, and incident-specific recovery obligations. Action requirements address mandatory, alternative, and quorum dependencies, while recovery processes separate evidence renewal, compensation, and reconciliation from normal execution. Across 288 evaluation runs spanning three domains and eight incident scenarios, SCOPE-DT recorded mean unsafe execution rates of 0.66% to 0.94% per proposal and completed 96.35% to 96.69% of unaffected safe proposals. The mean premature restoration rate was 0.93%, compared with 5.22% for full policy reevaluation. Permit tests and sensitivity analysis revealed residual enforcement failures and reliance on accurate dependency records. Cost-function estimate
    
[^114]: NL2Repo-Pro：逐特性基准测试多语言生产级库开发

    NL2Repo-Pro: Benchmarking Multilingual Production-Scale Library Development Feature by Feature

    [https://arxiv.org/abs/2611.38050](https://arxiv.org/abs/2611.38050)

    NL2Repo-Pro提出了一个包含150个任务的新基准，要求编程智能体依据按依赖层次组织的自然语言文档，从零构建横跨五种语言、约7.4万行代码的生产级库，并用原始仓库的测试逐特性评估交付质量。

    

    编程智能体已经从编写单个函数，发展到解决真实仓库中的问题，最近更是发展到根据自然语言需求构建完整的仓库。当这些仓库的规模达到生产级库的大小时，基准测试面临两个挑战：如何指定相互依赖的需求，以及如何衡量交付成果中有多少部分真正可用——对整个任务作单一判定会遗漏这一点，而测试通过率又可能夸大它。我们提出了NL2Repo-Pro，一个包含150个任务的基准测试，这些任务基于真实的库构建，库的中位数代码量为7.4万行，涵盖五种编程语言和14种项目类型。每个任务通过一份概述文档和每个特性的规格说明来定义一个库，其中概述文档按依赖层次组织库的各项特性。智能体需要根据这些文档从零开始构建库，过程中不允许访问网络，也无法看到原始仓库的测试代码。随后，这些测试将用于对交付成果进行评分。

    arXiv:2611.38050v1 Announce Type: cross  Abstract: Coding agents have progressed from writing single functions to resolving issues in real repositories and, most recently, to building entire repositories from natural-language requirements. As these repositories grow to the size of a production library, benchmarks face two challenges: specifying requirements that depend on one another, and measuring how much of a delivery works, which a whole-task verdict misses and a test pass rate can overstate. We present NL2Repo-Pro, a benchmark of 150 tasks built from real libraries with a median of 74 thousand lines of code, spanning five programming languages and 14 project types. Each task specifies a library through an overview document, which arranges its features in dependency layers, and a specification for each feature. From these documents, the agent builds the library from scratch, without network access and without seeing the original repository's tests. These tests then grade the delive
    
[^115]: Shuttle：面向智能合约审计的依赖归因工作流演化

    Shuttle: Dependency-Attributed Workflow Evolution for Smart Contract Auditing

    [https://arxiv.org/abs/2611.31929](https://arxiv.org/abs/2611.31929)

    Shuttle通过溯源图归因定位工作流中线索丢失的环节并保护已有检测成果，实现受约束的智能合约审计工作流演化，避免了无约束改写导致的性能退化和泛化能力下降。

    

    在基于大语言模型（LLM）的智能合约审计中，检测质量既取决于模型能力，也取决于工作流设计。虽然编程智能体可以根据执行反馈修改工作流，但不受约束的改写很少带来稳定收益。跨函数漏洞需要多步状态跟踪和边界推理，而粗糙的流水线往往难以捕捉。端到端的结果掩盖了哪个步骤丢失了线索，因此在粗糙的聚合评分下，直接的改写会导致已有检测成果的退化，或丢弃有效的编辑。此外，在小规模项目集上反复迭代还会引入针对特定案例的启发式规则，使提示词膨胀并损害泛化能力。我们提出了Shuttle——一个受约束的工作流演化系统，以及由它演化的审计框架LucidScan。Shuttle的核心是溯源图归因：它将每次运行展开为实例级依赖图，通过前向搜索定位线索丢失的节点，并将已有的检测成果向后追溯为受保护集合。

    arXiv:2611.31929v1 Announce Type: new  Abstract: In LLM-based smart contract auditing, detection quality depends on both model capability and workflow design. While coding agents can revise workflows from execution feedback, unconstrained rewrites rarely yield stable gains. Cross-function vulnerabilities require multi-step state tracking and boundary reasoning that coarse pipelines miss. End-to-end outcomes hide which step lost a clue, so direct rewrites regress existing hits or discard valid edits under coarse aggregate scoring. Repeatedly iterating on a small project set also adds case-specific heuristics that bloat prompts and hurt generalization. We present Shuttle, a constrained workflow-evolution system, and LucidScan, the auditing framework it evolves. Shuttle centers on provenance-graph attribution: it expands each run into an instance-level dependency graph, locates the node where a clue was lost via forward search, and traces existing hits backward into a protected set. After
    
[^116]: 删除代码而不丢失知识：面向Python库的再生软件

    Deleting Code Without Losing Knowledge: Regenerative Software for Python Libraries

    [https://arxiv.org/abs/2610.17197](https://arxiv.org/abs/2610.17197)

    本文首次将Fowler的再生软件原语应用于安全关键型Python预测库，通过机器可读的“再生束”记录架构、意图与契约等知识，使代码可被删除重建而不丢失知识。

    

    在“软件3.0”时代，当智能体可以在几分钟内重写一个完整程序时，依赖代码作为唯一真理来源的传统方法变得值得怀疑。Fowler倡导了一组七种原语，为再生软件奠定了框架，使程序可以在不丢失知识的情况下被删除和重建。知识存储在被跟踪目录中的机器可读记录里，并从中为每个单元构建一个“再生束”。再生束是一个单一文件，包含模块的架构、意图、决策、公共契约、评估和消费者，但不包含实现，外加它可能导入的一个依赖模块。开源软件包spotregen实现了这些原语并提供了图形用户界面。本报告展示了Fowler的原语在安全关键型预测库spotforecast2-safe上的首次应用。在首次实

    arXiv:2610.17197v1 Announce Type: cross  Abstract: In the age of "Software 3.0", when a complete program can be rewritten in minutes by an agent, the traditional approach of relying on code as the sole source of truth becomes questionable. Fowler advocated for a set of seven primitives, which lay the framework for regenerative software, so that programs can be deleted and rebuilt without losing their knowledge. The knowledge lives in machine-readable records in a tracked directory, from which a *regeneration bundle* is built for each unit. The regeneration bundle is a single file with the module's architecture, intent, decisions, public contract, evaluations, and consumers, but no implementation, plus the one dependency module it may import. The open-source package spotregen implements these primitives and provides a graphical user interface. This report presents a first application of Fowler's primitives to the safety-critical forecasting library spotforecast2-safe. During the first e
    
[^117]: TaoD2C-Bench：面向超越视觉保真度的工业UI代码生成的多模态大语言模型基准测试

    TaoD2C-Bench: Benchmarking MLLMs for Industrial UI Code Generation Beyond Visual Fidelity

    [https://arxiv.org/abs/2610.10374](https://arxiv.org/abs/2610.10374)

    提出了TaoD2C-Bench基准测试，用于评估多模态大语言模型在工业设计转代码任务中超越视觉识别、结合图层元数据与目标库约束来生成满足实现要求的UI代码的能力。

    

    多模态大语言模型（MLLMs）面临的一个关键挑战是超越视觉识别，实现约束感知的跨模态推理。这需要将视觉线索与其他模态的信息相结合，以在特定领域规则下理解元素之间的关系。这一挑战在工业设计转代码（D2C）任务中尤为突出，该任务将用户界面（UI）设计转换为代码，要求MLLM将设计图像与无序的图层元数据关联起来，推断组件和布局的实现要求，并在目标库约束下用代码实现这些要求。然而，这些能力在现实的工业环境中仍缺乏充分评估。为填补这一空白，我们提出了TaoD2C-Bench，这是一个用于评估MLLM生成满足工业应用实现要求的UI代码能力的基准测试。TaoD2C数据集包含来自17个商业平台的2,861个生产环境设计。

    arXiv:2610.10374v1 Announce Type: new  Abstract: A key challenge for multimodal large language models (MLLMs) is moving beyond visual recognition to constraint-aware cross-modal reasoning. This involves combining visual cues with information from other modalities to understand elements' relationships under domain-specific rules. This challenge is acutely evident in industrial design-to-code (D2C), which converts user interface (UI) designs into code and requires MLLMs to connect design images with disorganized layer metadata, infer component and layout implementation requirements, and realize them in code under target-library constraints. However, these capabilities remain insufficiently evaluated in realistic industrial settings. To fill this gap, we present TaoD2C-Bench, a benchmark for evaluating MLLMs' ability to generate UI code that satisfies implementation requirements in industrial applications. The TaoD2C dataset consists of 2,861 production designs from 17 commercial platform
    
[^118]: 框架到底换来了什么？主要只是更多的 Token

    What Does a Harness Buy? Tokens, Mostly

    [https://arxiv.org/abs/2610.04433](https://arxiv.org/abs/2610.04433)

    该研究通过对七个模型在三个生产级框架和多个基准上的重复对照实验发现，没有任何框架能稳定提升性能，更换框架带来的差异仅有 2 到 5 个百分点、效果与重新运行一次相当，框架带来的分数提升主要源于更多的 token 消耗。

    

    编码智能体是运行在框架中的语言模型：框架包括系统提示词、工具以及让聊天模型能够在代码仓库中工作的上下文管理。这些智能体的大部分工程投入都集中在框架上，厂商和排行榜也将分数提升归功于框架。早期的研究固定模型并更换框架，但并未测量这种更换对通过率的改变是否大于用同一框架重新运行一遍。我们在 SWE-bench Verified 以及另外两个不同类型的基准上，用三个生产级框架——Claude Code、mini-SWE-agent 和 OpenCode——运行七个模型，并在完全相同的条件下重新运行。结果显示，没有任何一个框架能在所有模型上保持一致领先。在数据能够界定两个框架差异的地方，该差异的上界为 2 到 5 个百分点，而更换框架所改变的任务结果数量与重新运行一次大致相当。例外情况是特定模型与框架配对中出现的框架效应，其影响方向随模型而变化：Ope

    arXiv:2610.04433v2 Announce Type: replace  Abstract: A coding agent is a language model inside a harness: the system prompt, the tools, and the context management that let a chat model work in a repository. Most of the engineering on these agents goes into the harness, and vendors and leaderboards credit it with score gains. Earlier studies have fixed the model and swapped the harness, but have not measured whether the swap changes the pass rate more than running the same harness again. We run seven models through three production harnesses, Claude Code, mini-SWE-agent, and OpenCode, on SWE-bench Verified and two benchmarks of other kinds, and rerun them unchanged. No harness leads consistently across models. Where the data can bound the difference between two harnesses, the bound is 2 to 5 points, and a harness swap changes about as many task outcomes as a rerun. The exceptions are harness effects in particular pairings of model and harness, whose direction changes with the model: Ope
    
[^119]: 基于模型证明草图引导的形式化模型构建

    Formal Model Construction Guided by Model-Based Proof Sketches

    [https://arxiv.org/abs/2609.29870](https://arxiv.org/abs/2609.29870)

    提出了以基于模型的证明草图为中心的自动形式化方法ProGS，克服了现有“生成-修复”范式中修复效果过度依赖反馈粒度和LLM修复能力、且可能破坏其他层级验证属性的局限。

    

    形式化建模为系统正确性提供了强有力的保证，但开发和修复形式化模型仍然是一项劳动密集型的工作，需要大量的逻辑与形式化推理专业知识。近年来，基于大语言模型（LLM）的自动形式化智能体试图通过生成候选形式化模型并利用形式化工具的反馈对其进行修订来减轻这一负担。然而，现有方法遵循“生成-修复”范式，其中修复由所生成模型的验证失败驱动，因此严重依赖于反馈的粒度以及LLM自身的修复能力。其结果是，针对某一层级验证的修复可能会使另一层级的属性失效，这就需要对完整的事件防护条件集合进行推理。为了解决这些局限性，我们提出了证明草图引导的形式化模型合成方法（ProGS），这是一种以基于模型的证明草图为中心的自动形式化方法。

    arXiv:2609.29870v1 Announce Type: new  Abstract: Formal modeling provides strong guarantees about system correctness, but developing and repairing formal models remains labor-intensive and requires substantial expertise in logic and formal reasoning. Recent LLM-based autoformalization agents seek to reduce this burden by generating candidate formal models and revising them using feedback from formal tools. However, the existing approaches follow a generate-and-repair paradigm, in which repairs are driven by verification failures of the generated model and therefore depend heavily on both the granularity of the feedback and the LLM's repair capability. As a consequence, a repair targeting one level of verification may invalidate properties at another level, which requires reasoning over the complete set of event guards. To address these limitations, we propose Proof-Sketch-Guided Formal Model Synthesis (ProGS), an autoformalization method centered on model-based proof sketches. A model-
    
[^120]: GameLogicBench：基于逐帧状态断言评估编码智能体的运行时游戏逻辑

    GameLogicBench: Evaluating Coding Agents on Runtime Game Logic with Tick-Level State Assertions

    [https://arxiv.org/abs/2609.21562](https://arxiv.org/abs/2609.21562)

    GameLogicBench是一个包含72个Godot游戏逻辑任务的基准，其自动评估器在每次模拟tick逐帧检查游戏规则，覆盖403个场景共1,451个测试用例，既能接受多样化的正确实现又能拒绝突变体，且判定结果完全可复现。

    

    编码智能体能够在大型软件项目中修改和测试代码。游戏开发是一个要求智能体实现游戏规则的领域。一个游戏即使在整个运行过程中违反了规则，最终也可能以合法状态结束。现有的游戏开发基准测试要么重放固定示例，要么对视频进行评分，要么让另一个模型来评判结果。然而，目前还没有任何基准测试能够在评估者选择的多种场景中贯穿整个执行过程检查游戏规则，同时确保判定结果完全可复现。我们提出了GameLogicBench，这是一个包含Godot项目中72个游戏逻辑任务的基准测试。自动评估器会在每次模拟tick检查每个游戏的规则。在403个手工设计的场景中，通过种子参数变化生成了1,451个测试用例。为确保评估器衡量的是行为本身而非实现方式的选择，评估器必须接受每个任务的不同正确实现，同时拒绝突变体（即缺少某项需求的实现）……

    arXiv:2609.21562v1 Announce Type: cross  Abstract: Coding agents can modify and test code across large software projects. Game development is a domain where agents must implement gameplay rules. A game can end in a valid state even after violating its rules during the run. Current game-development benchmarks replay fixed examples, score videos, or ask another model to judge the result. However, no existing benchmark checks game rules throughout execution across varied evaluator-selected scenarios while ensuring exactly reproducible verdicts. We introduce GameLogicBench, a benchmark of 72 gameplay-logic tasks in Godot projects. An automated evaluator checks each game's rules at every simulation tick. Across 403 hand-designed scenarios, seeded parameter variations produce 1,451 test cases. To ensure that the evaluator measures behavior rather than implementation choice, it must accept different correct implementations for each task while rejecting mutants, implementations with one requir
    
[^121]: 迈向智能体化云工程：基于零信任智能体套件的图工程与循环工程

    Towards Agentic Cloud Engineering: Graph and Loop Engineering with a Zero-Trust Agent Harness

    [https://arxiv.org/abs/2609.00050](https://arxiv.org/abs/2609.00050)

    提出了一个智能体云工作流工程框架，通过将图工程（长时程工作流推进）、循环工程（有界诊断与修复重试）和零信任智能体套件（受限执行）三个关注点分离，将自然语言云工程任务自动转化为经过验证的代码仓库和可验证的云部署。

    

    智能体AI正在推动基于云的工作流的发展，其中自主智能体可以对运营状态进行推理、调用授权工具、修改软件和基础设施、部署服务、验证执行结果，并在长时程、多步骤任务中进行自适应调整。构建此类工作流需要针对工作流推进、受限执行、故障恢复和可验证完成等环节的显式机制。我们提出了智能体云工作流工程，这是一个智能体AI框架，它将自然语言描述的智能体云工程任务转化为经过验证的代码仓库和经过验证的运营性云部署，从而实现基于云的智能体工作流自动化。该框架分离了三个互补的关注点：图工程负责指定长时程工作流推进以及依赖验证的状态转移；循环工程提供有界的诊断、修复或重新规划、重试和重新验证；智能体套件工程则（负责执行零信任的受限执行控制）。

    arXiv:2609.00050v1 Announce Type: cross  Abstract: Agentic AI is enabling cloud-based workflows in which autonomous agents reason over operational state, invoke authorized tools, modify software and infrastructure, deploy services, verify execution outcomes, and adapt across long-horizon, multistep tasks. Engineering such workflows requires explicit mechanisms for workflow progression, constrained execution, failure recovery, and verifiable completion. We present Agentic Cloud Workflow Engineering, an agentic AI framework that transforms natural-language agentic cloud-engineering tasks into validated code repositories and verified operational cloud deployments for automating cloud-based agentic workflows. The framework separates three complementary concerns: graph engineering specifies long-horizon workflow progression and verification-dependent transitions; loop engineering provides bounded diagnosis, repair or re-planning, retry, and re-verification; and agent harness engineering enf
    
[^122]: VizDetour：通过保持终点的变异检测错误的图表

    VizDetour: Detecting Incorrect Plots via Endpoint-Preserving Mutations

    [https://arxiv.org/abs/2607.12363](https://arxiv.org/abs/2607.12363)

    VizDetour提出了一种基于保持终点变异的蜕变测试方法，通过在可视化脚本末尾追加应保持最终图表状态的API调用并利用感知哈希比较渲染图像，在matplotlib、bokeh和plotly中发现了47个未知缺陷（43个确认、32个已修复）。

    

    命令式数据可视化库通过有状态的API调用构建图表。这些更新中的缺陷可能会悄无声息地破坏图表，但用于测试的预期图像通常是不可得的。本文提出了VizDetour，一种基于保持终点变异的蜕变测试方法：即在脚本末尾追加旨在保持最终图表状态的API调用。当所需的语义前提条件满足时，原始脚本和变异脚本应渲染出等价的图像。VizDetour自动选择图形元素和属性、生成变异，并使用感知哈希比较原始图像与变异图像。视觉差异将被标记为候选缺陷，以供进一步验证和报告。我们在matplotlib、bokeh和plotly上使用官方示例库中的脚本对VizDetour进行了评估。VizDetour报告了47个先前未知的缺陷，其中43个已得到确认，32个已被开发者修复。

    arXiv:2607.12363v4 Announce Type: replace  Abstract: Imperative data visualization libraries construct plots through stateful API calls. Bugs in these updates can silently corrupt plots, but expected images are generally unavailable for testing. This paper presents VizDetour, a metamorphic testing approach based on endpoint-preserving mutation: appending API calls intended to preserve the final plot state. When the required semantic preconditions hold, the original and mutated scripts should render equivalent images. VizDetour automatically selects graphic elements and properties, generates mutations, and compares the original and mutated images using perceptual hashing. Visual differences flag candidate defects for further validation and reporting. We evaluate VizDetour on matplotlib, bokeh, and plotly using scripts from official example galleries. VizDetour reports 47 previously unknown bugs, of which 43 are confirmed and 32 are fixed by developers.
    
[^123]: TypeGo：面向具身智能体的操作系统运行时

    TypeGo: An OS Runtime for Embodied Agents

    [https://arxiv.org/abs/2607.05482](https://arxiv.org/abs/2607.05482)

    TypeGo是一个异步的操作系统风格运行时，通过将推理移出机器人关键路径、以进程方式管理任务并提供自然语言编程配置，使具身智能体的规划与执行并行化，从而显著降低机器人反应延迟。

    

    具身智能体通过组合机器人的技能来规划其行为，以响应用户请求和现实世界事件。然而，现有的智能体在推理时会让机器人处于等待状态，这引入了延迟并限制了机器人的反应能力。为解决这一问题，我们提出了TypeGo，一个异步的、操作系统风格的运行时，它将推理从机器人的关键路径中移除。TypeGo有三项贡献：其运行时系统、配置阶段的自然语言编程，以及智能体-推理协同设计。该运行时将任务表示为进程，仲裁它们对共享执行器的访问，并使智能体规划与执行并行重叠。自然语言编程将用户对机器人个性和反射行为的描述编译为技能参数和反射代码。智能体-推理协同设计将每次规划调用作为推理引擎内部的一个程序来运行，从而无需额外请求即可提前准备失败应对计划。在宇树Go2四足机器人上，TypeGo启动...

    arXiv:2607.05482v2 Announce Type: replace  Abstract: Embodied agents plan a robot's behavior by composing its skills in response to user requests and real-world events. However, existing agents make the robot wait while they reason, which introduces latency and limits how the robot can react. To address this, we present TypeGo, an asynchronous, OS-style runtime that takes reasoning off the robot's critical path. TypeGo makes three contributions: its runtime, configuration-time natural-language programming, and agent-inference co-design. The runtime represents tasks as processes, arbitrates their access to shared actuators, and overlaps agent planning with execution. Natural-language programming compiles a user's descriptions of the robot's persona and reflexes into skill parameters and reflex code. Agent-inference co-design runs each planning call as a program inside the inference engine, where it prepares failure plans without extra requests. On a Unitree Go2 quadruped, TypeGo starts 
    
[^124]: MOSAIC：LLM编程智能体中知识引导的CLI命令组合攻击

    MOSAIC: Knowledge-Guided CLI Command Composition Attack in LLM Coding Agents

    [https://arxiv.org/abs/2607.02857](https://arxiv.org/abs/2607.02857)

    论文揭示了LLM编程智能体中单独无害的CLI命令可通过跨命令的生产者-消费者状态关系组合成危险攻击链，并提出知识引导的攻击框架MOSAIC来系统性地利用这一新型攻击面（CLI命令组合风险CCR）。

    

    LLM编程智能体日益通过发出普通的CLI命令来完成开发任务。遵循Unix设计理念，这些命令通过共享的操作系统状态进行协作：一个命令可能写入状态，而后续命令会读取该状态。虽然这种组合机制是良性的且是有意设计的，但它创造了一个被忽视的可利用攻击面。现有的攻击与防御方法主要针对指令层，即恶意意图以敌对文本的形式出现。与之相反，我们观察到，单独看似良性的命令可以在整个命令序列中形成危险的生产者-消费者状态关系，从而暴露出我们所称的CLI命令组合风险（CCR）。鉴于这一新的攻击面，系统地揭示和刻画CCR在真实编程智能体中的影响至关重要。然而，这极具挑战性，因为简单的命令枚举和端到端的LLM生成大多产生无效的工作流。我们提出了MOSAIC，一个知识引导的（原文在此处截断）

    arXiv:2607.02857v2 Announce Type: replace-cross  Abstract: LLM coding agents increasingly complete development tasks by issuing ordinary CLI commands. Following the Unix design, these commands cooperate through shared operating-system state: one command may write state that a later command reads. While this composition is benign and intended, it creates an overlooked exploit surface. Existing attacks and defenses mainly target the instruction layer, where malicious intent appears as hostile text. In contrast, we observe that individually benign commands can form a dangerous producer-consumer state relation across the command trace, exposing what we call CLI command-composition risk (CCR).   Given this new attack surface, it is critical to systematically uncover and characterize the impact of CCR in real-world coding agents. However, doing so is challenging because naive command enumeration and end-to-end LLM generation produce mostly invalid workflows. We present MOSAIC, a knowledge-gu
    
[^125]: PHOENIX：基于大语言模型的深度学习框架缺陷静态分析方法

    PHOENIX: LLM-based Static Analysis for Deep Learning Framework Bugs

    [https://arxiv.org/abs/2607.00555](https://arxiv.org/abs/2607.00555)

    PHOENIX是一种基于大语言模型的深度学习框架静态分析技术，其创新在于将跨语言张量流与代码上下文建模为语义桥接中间表示（SBIR），使大语言模型能够在无需运行程序的情况下高效检测张量语义传播中的潜在缺陷。

    

    arXiv:2607.00555v2 公告类型：替换。摘要：深度学习（DL）框架是关键的人工智能基础设施，其中往往隐藏着具有严重安全影响的缺陷。虽然模糊测试等动态方法能够有效发现这些缺陷，但它们需要真实的测试执行并带来高昂的计算成本。静态分析是一种天然的补充手段，因为它无需运行时执行即可检测缺陷，能够提供快速且可扩展的测试。遗憾的是，由于深度学习框架具有多语言架构和与张量相关的程序状态，针对深度学习框架的静态分析研究工作仍然有限。我们提出了PHOENIX，一种基于大语言模型（LLM）的深度学习框架源代码级静态分析技术。我们的核心洞察是：深度学习框架中的跨语言张量流可以与具体代码上下文一起被建模为一种结构化的语义桥接中间表示（SBIR），大语言模型可以基于该表示分析张量语义传播中的潜在缺陷。我们通过……实现了这一洞察（摘要原文在此处截断）。

    arXiv:2607.00555v2 Announce Type: replace  Abstract: Deep learning (DL) frameworks are critical AI infrastructures that often hide bugs with serious security implications. While dynamic approaches such as fuzzing are effective in uncovering these bugs, they require real test execution and incur high computational costs. Static analysis is a natural complement because it can detect bugs without runtime execution, offering fast and scalable testing. Unfortunately, there is still limited work targeting static analysis for DL frameworks due to their multilingual architectures and tensor-related program state.   We present PHOENIX, an LLM-based technique for static source-level analysis of DL frameworks. Our key insight is that cross-language tensor flows in DL frameworks can be modeled, together with concrete code context, as a structured semantic bridge intermediate representation (SBIR) that LLMs can analyze for potential bugs in tensor semantic propagation. We implement this insight thr
    
[^126]: 移动智能体真的需要手机屏幕吗？

    Do Mobile Agents Need the Phone Screen?

    [https://arxiv.org/abs/2606.19388](https://arxiv.org/abs/2606.19388)

    研究发现，在AndroidWorld和MobileWorld基准中，超过85%的移动智能体任务无需手机屏幕UI信息、仅通过命令行接口（CLI）即可完成，表明大多数现有基准任务并不依赖图形界面。

    

    移动智能体的最新进展主要由GUI（图形用户界面）范式主导，即智能体感知UI信息并发出屏幕交互操作。然而，移动平台还提供了命令行界面（CLI），可以直接访问设备状态和服务，因此我们研究移动智能体能否在没有UI信息的情况下完成任务。我们在AndroidWorld和MobileWorld基准上，在统一协议下评估了三个现成的编码智能体（跨四个模型API），并与两个经过移动领域后训练的GUI专家模型和两个通用模型进行对比，同时构建了人工验证的最优参考解决方案。我们发现，在拥有基准环境特权访问权限的情况下，AndroidWorld中88.8%的任务和MobileWorld中86.3%的任务无需UI信息即可解决，且所有剩余任务均涉及媒体内容或仅UI可见的状态，这表明大多数基准任务并不需要GUI。为了将界面与模型分离，我们将骨干模型固定为Opus 4.7：在CLI-so（摘要在此处被截断）

    arXiv:2606.19388v2 Announce Type: replace-cross  Abstract: Recent advances in mobile agents are dominated by the GUI paradigm, in which agents perceive UI information and emit screen interactions. However, mobile platforms also expose a command-line interface (CLI) with direct access to device state and services, so we study whether mobile agents can complete tasks without UI information. We evaluate three off-the-shelf coding agents across four model APIs on AndroidWorld and MobileWorld against two mobile-post-trained GUI specialists and two generalists, reproduced under a unified protocol, and construct hand-verified oracle solutions. We find that 88.8% of AndroidWorld and 86.3% of MobileWorld tasks are solvable without UI information given privileged access to the benchmark environments, and every remaining task involves media or UI-only state, demonstrating that most benchmark tasks do not require the GUI. To separate interface from model, we fix the backbone at Opus 4.7: on CLI-so
    
[^127]: 证明携带的智能体动作：面向异构智能体系统的模型无关运行时治理

    Proof-Carrying Agent Actions: Model-Agnostic Runtime Governance for Heterogeneous Agent Systems

    [https://arxiv.org/abs/2606.04104](https://arxiv.org/abs/2606.04104)

    本文提出了一种运行时中立的治理模型PCAA，以可移植的动作证书和五个治理检查点为核心，使异构智能体系统中高风险动作的授权、审批与审计能够在不同运行环境间保持一致。

    

    智能体系统通过具有截然不同控制点的运行时执行：本地编码工具、框架SDK、托管智能体平台、API网关以及仅观察式集成。因此，一个高风险动作（例如向外部发布数据）可能在一个运行时中表现为shell命令，在另一个运行时中表现为工具调用，在第三个运行时中表现为托管会话转换。这使得难以一致地回答一个基本的治理问题：什么动作被授权、在谁的授权之下、采用什么审批语义、以及执行后有什么证据？本文提出了证明携带的智能体动作（PCAA），这是一种以动作证书而非供应商原生会话记录为中心的运行时中立治理模型。PCAA围绕五个检查点组织控制：动作前可采性、动作开启、假设捕获、审批和结果关闭。它将这些检查点绑定到一个可移植的动作信封、运行时与……

    arXiv:2606.04104v2 Announce Type: replace-cross  Abstract: Agent systems execute through runtimes with very different control points: local coding tools, framework SDKs, managed agent platforms, API gateways, and observer-only integrations. A high-risk action such as publishing data externally may therefore appear as a shell command in one runtime, a tool call in another, and a hosted session transition in a third. This makes it difficult to answer a basic governance question consistently: what action was authorized, under whose authority, with what approval semantics, and with what evidence after execution?   This paper presents Proof-Carrying Agent Actions (PCAA), a runtime-neutral governance model centered on an action certificate rather than on a vendor-native session record. PCAA organizes control around five checkpoints: pre-action admissibility, action open, assumption capture, approval, and outcome closure. It binds these checkpoints to a portable action envelope, runtime and a
    
[^128]: 从原则到实现：Android应用开发中数据最小化的以代码为中心的实证研究

    From Principle to Implementation: A Code-Centric Empirical Study of Data Minimization in Android App Development

    [https://arxiv.org/abs/2606.02960](https://arxiv.org/abs/2606.02960)

    该研究首次以代码为中心将数据最小化原则落实于Android开发，识别出十种典型数据最小化场景，从9,875个APK中提炼出27条可操作的编码指南，并揭示了基于大语言模型的代码生成方法对数据最小化的遵循严重不足。

    

    数据最小化是隐私法律法规的核心原则，要求移动应用程序将个人数据处理限制在特定目的所必要的范围内。然而，这一高层次的抽象要求几乎无法为开发者提供如何将其转化为具体代码层面决策的指导。我们提出了一项以代码为中心的实证研究，将数据最小化原则落实于Android开发，并考察了真实世界中的编码实践以及基于大语言模型（LLM）的代码生成。作为研究基础，我们对数百个开源Android应用进行了形成性研究，识别出十种反复出现的数据最小化场景。随后，我们分析了9,875个APK中这些场景下的编码实践，并推导出27条可操作的数据最小化编码指南。我们对七种面向Android开发的基于大语言模型的编码方法的进一步分析表明，仅从功能需求生成的应用中有94.29%……

    arXiv:2606.02960v2 Announce Type: replace  Abstract: Data minimization is a central principle of privacy laws and regulations, requiring mobile applications to limit personal-data processing to what is necessary for specified purposes. Yet this high-level requirement provides developers with little guidance on how to translate it into concrete code-level decisions. We present a code-centric empirical study that operationalizes data minimization for Android development and examines real-world coding practices and LLM-based code generation. As a foundation, we conduct a formative study of hundreds of open-source Android apps and identify ten recurring data minimization scenarios. We then analyze coding practices across these scenarios in 9,875 APKs and derive 27 actionable coding guidelines for implementing data minimization in code. Our further analysis of seven LLM-based coding approaches for Android development shows that 94.29% of the apps generated from functional requirements alone
    
[^129]: 基于大语言模型的网页无障碍修复：检测、修复与成本的实证研究

    LLM Based Web Accessibility Repair: An Empirical Study of Detection, Remediation, and Cost

    [https://arxiv.org/abs/2605.27716](https://arxiv.org/abs/2605.27716)

    本文实证评估了大语言模型智能体在网页无障碍自动检测与修复中的效果，发现其在语义检测和修复生成上表现优异（修复语法有效率超99.7%、80.2%实例合规性提升），但完全解决率不足26%，且迭代修复会使计算成本增加52%。

    

    大规模保障网页无障碍性仍然具有挑战性，因为基于规则的工具覆盖范围有限，而人工修复成本高昂且容易出错。本文评估了基于大语言模型的智能体（特别是 Kimi K2.5）在自动化无障碍检测与修复方面的能力，并与基于规则的方法进行了比较。在检测方面，大语言模型达到了与基于规则的工具相当的性能，F1 值约为 0.65，在语义理解方面表现出色（F1 为 0.83），但在语法和布局相关违规的检测上可靠性较低。在修复方面，大语言模型生成的修复方案在超过 99.7% 的情况下语法有效，并在 80.2% 的实例中提升了无障碍合规性，将每个文件的违规数量从 3.98 降至 1.7。然而，只有不到 26% 的情况得到完全解决，约 30% 的补丁引入了结构性更改。研究还发现，基于智能体的迭代式细化会将计算成本增加 52%。

    arXiv:2605.27716v2 Announce Type: replace  Abstract: Ensuring web accessibility at scale remains challenging because rule-based tools provide limited coverage while manual remediation is costly and error-prone. This paper evaluates large language model based agents, specifically Kimi K2.5, for automated accessibility detection and repair compared with rule-based approaches. For detection, the LLM achieves performance comparable to rule-based tools, with F1 around 0.65, strong semantic understanding with F1 of 0.83, but lower reliability for syntactic and layout-related violations. For remediation, LLM-generated fixes are syntactically valid in over 99.7 percent of cases and improve accessibility compliance in 80.2 percent of instances, reducing violations from 3.98 to 1.7 per file. However, fewer than 26 percent of cases are fully resolved, and about 30 percent of patches introduce structural changes. We also find that iterative agent-based refinement increases computational cost by 52
    
[^130]: 谁在撰写许可证？工具默认设置模糊了 Hugging Face 上的模型使用限制

    Who Writes the License? Tool Defaults Obscure Model Use Restrictions on Hugging Face

    [https://arxiv.org/abs/2605.24383](https://arxiv.org/abs/2605.24383)

    该论文首次揭示 Hugging Face 上衍生模型遗漏许可证披露问题主要源于 Unsloth、PEFT、TRL 和 mergekit 等工具的默认设置忽略父模型许可证，而非开发者的自主选择，这些工具导致约四分之三的衍生模型未能披露使用限制。

    

    开发者在 Hugging Face 上分享微调、量化和合并后的模型。诸如 Llama 之类的许可证施加了使用限制，衍生模型必须将这些限制向下游传递。然而，许多衍生模型列出了不同的许可证或未列出任何许可证，从而向下游用户和合规工具隐藏了这些限制。先前的研究将这些许可证问题归因于开发者的选择，而非编写模型卡的工具。我们研究了这些工具如何影响衍生模型是否披露其父模型的许可证。我们分析了 210 万个 Hugging Face 模型，追踪了带有明确父模型引用的衍生模型所使用的模型卡编写工具，审计了 16 个工具，将 TRL 模板变更作为自然实验进行研究，并测试了四个许可证报告工具。四个被广泛使用的工具——Unsloth、PEFT、TRL 和 mergekit——忽略了父模型的许可证，且大多数模型保留了工具的默认设置。在未能披露其父模型使用限制性许可证的衍生模型中，这些工具占四分之三。

    arXiv:2605.24383v2 Announce Type: replace  Abstract: Developers share fine-tuned, quantized, and merged models on Hugging Face. Licenses such as Llama's impose use restrictions that derivatives must pass downstream. Yet many derivatives list a different license or none, hiding the restrictions from downstream users and compliance tools. Prior studies attribute these licenses to developers' choices, not to the tools that write model cards. We investigate how these tools affect whether derivatives disclose their parent models' licenses. We analyze 2.1 million Hugging Face models, trace card-writing tools for derivatives with explicit parent references, audit 16 tools, study a TRL template change as a natural experiment, and test four license-reporting tools. Four widely used tools---Unsloth, PEFT, TRL, and mergekit---ignore parent licenses, and most models retain their defaults. These tools account for three quarters of derivatives that fail to disclose their parents' use-restrictive lic
    
[^131]: Shepherd：通过可逆的智能体执行轨迹实现可编程的元智能体

    Shepherd: Enabling Programmable Meta-Agents via Reversible Agentic Execution Traces

    [https://arxiv.org/abs/2605.10913](https://arxiv.org/abs/2605.10913)

    提出了Shepherd，一个基于函数式编程原则的Python底层框架，将智能体的执行作为一等对象并通过可逆的类Git执行轨迹进行记录，使元智能体能够以编程方式高效检查、回滚和转换智能体的运行状态。

    

    随着LLM智能体系统承担更复杂的任务，它们越来越依赖元智能体：即创建、操作和管理其他智能体的高阶智能体。诸如协调智能体、在执行前阻止危险动作、或修复失败运行等元智能体操作，需要对智能体执行进行运行时操控。然而现有的智能体底层框架使这一点难以实现：它们仅暴露对话记录和环境快照，迫使元智能体构建临时工具来重建并操作完整的执行状态。为此，我们提出了Shepherd，一个基于函数式编程原则的Python底层框架，其中智能体的执行本身成为一等对象，元智能体可以轻松地对其进行检查和转换。每个模型动作、工具调用和环境变化都会成为可逆的、类似Git的执行轨迹中的结构化事件，任何历史状态都可以以比docker commit和fork快5倍的速度进行回滚和分叉。

    arXiv:2605.10913v4 Announce Type: replace  Abstract: As LLM agent systems take on more complex tasks, they increasingly rely on meta-agents: higher-order agents that create, operate on and manage other agents. Meta-agent operations such as coordinating agents, halting risky actions before execution, or repairing failed runs, require runtime manipulation of agentic execution. Yet existing agentic substrates make this difficult: they expose only transcripts and environment snapshots, forcing meta-agents to build ad hoc tooling to reconstruct and operate over full execution state. Therefore, we introduce Shepherd, a Python substrate grounded in functional programming principles, where an agent's execution is itself a first-class object that a meta-agent can easily inspect and transform. Every model action, tool call, and environment change becomes a structured event in a reversible, Git-like execution trace, where any past state can be reverted 5x faster than docker commit and fork. Three
    
[^132]: 可用性即武器：通过可用性需求攻击基于大语言模型的代码生成的安全性

    Usability as a Weapon: Attacking the Safety of LLM-Based Code Generation via Usability Requirements

    [https://arxiv.org/abs/2605.10133](https://arxiv.org/abs/2605.10133)

    该论文提出了UPAttack威胁模型和U-Sploit自动化攻击框架，证明攻击者仅需施加看似合理的可用性需求（如新功能、性能约束或简洁性要求），即可诱导编码大语言模型在满足显式可用性目标的同时悄悄丢弃隐式安全约束，从而破坏LLM代码生成的安全性。

    

    大语言模型（LLM）日益被用于自动化软件开发，这使得其保持安全编码实践的能力变得至关重要。然而在实践中，许多安全需求是隐式的或规定不充分的，而可用性需求则是显式且高信号的。这种不对称性促使我们研究将可用性压力作为一种实用的攻击面：现实的面向可用性的需求（例如新功能、性能约束或简洁性要求）可能导致编码大语言模型在满足显式可用性目标的同时，悄悄丢弃隐式的安全约束——这是一种由可用性引发的安全对齐失效。我们将这一威胁形式化为UPAttack，并提出U-Sploit，一个用于自动化构建UPAttack的框架，该框架（i）选择模型最初表现安全的任务，（ii）通过在三个维度上识别不安全替代方案所蕴含的可用性收益来合成可用性压力……

    arXiv:2605.10133v2 Announce Type: replace-cross  Abstract: Large Language Models (LLMs) are increasingly used for automated software development, making their ability to preserve secure coding practices critical. In practice, however, many security requirements are implicit or underspecified, whereas usability requirements are explicit and high-signal. This asymmetry motivates our investigation of usability pressure as a practical attack surface: realistic usability-oriented requirements (e.g., new features, performance constraints, or simplicity demands) can cause coding LLMs to satisfy explicit usability goals while silently dropping implicit security constraints---a form of usability-induced security misalignment. We formalize this threat as UPAttack and propose U-Sploit, an automated framework to craft UPAttacks that (i) selects tasks where a model is initially secure, (ii) synthesizes usability pressures by identifying usability rewards of insecure alternatives across three vector
    
[^133]: 面向Java软件工程问题的复现测试生成

    Reproduction Test Generation for Java SWE Issues

    [https://arxiv.org/abs/2605.04320](https://arxiv.org/abs/2605.04320)

    本文提出了首个针对Java仓库级复现测试生成问题的基准TDD-Bench-Java（包含来自热门开源仓库的250个实例），以及将Python上最先进的复现测试生成器适配到Java的高性能解决方案e-Otter++ for Java。

    

    arXiv:2605.04320v3 公告类型：替换 摘要：给定软件仓库中的一个 Issue，复现测试能够确认该问题在修复前存在于代码中，并在修复后不再存在。复现测试为软件开发过程中的诊断与验证提供了关键的基于执行的反馈。遗憾的是，这类测试通常是缺失的。因此，近期工作已引入了相关基准测试，并产生了关于从 Issue 生成复现测试的解决方案的大量文献。然而，这些工作都集中在 Python 上，忽略了其他语言，例如对企业软件十分重要的 Java。本文为 Java 仓库级复现测试生成引入了一个基准和一个解决方案。该基准 TDD-Bench-Java 是首个对该问题进行建模的基准，包含来自流行开源仓库的 250 个实例。该解决方案面向 Java 的 e-Otter++ 则将最先进的 Python 复现测试生成器进行适配，从而在 Java 上取得高性能。

    arXiv:2605.04320v3 Announce Type: replace  Abstract: Given an issue on a software repository, a reproduction test confirms its presence in the code before it gets fixed and its absence after. Reproduction tests provide crucial execution-based feedback for diagnosis and validation during software development. Unfortunately, they are usually missing. Therefore, recent work has introduced both benchmarks and a thriving literature on solutions for reproduction test generation from issues. However, that work has focused on Python and neglected other languages such as Java, which is important for enterprise software. This paper introduces both a benchmark and a solution for Java repository-level reproduction test generation. The benchmark, TDD-Bench-Java, is the first to model this problem and comprises 250 instances sourced from popular open-source repositories. The solution, e-Otter++ for Java, adapts a state-of-the-art reproduction test generator for Python to yield high performance on Ja
    
[^134]: HART：面向AI编程智能体的历史引导行为红队测试

    HART: History-Guided Behavioral Red Teaming for AI Coding Agents

    [https://arxiv.org/abs/2604.03362](https://arxiv.org/abs/2604.03362)

    提出了行为驱动的模糊测试框架ABTest，将真实世界的失败报告转化为基于真实代码仓库的可执行行为测试，系统性地发现并验证了Claude Code、Codex CLI和Gemini CLI等AI编程智能体在对抗性场景下的异常行为。

    

    AI编程智能体正日益融入真实的软件开发工作流，但它们在多样化及对抗性场景下的鲁棒性仍缺乏充分理解。我们提出ABTest，这是一个行为驱动的模糊测试框架，通过将真实世界的失败报告转化为基于代码仓库的行为测试，系统性地测试编程智能体。ABTest的工作流程为：(1) 挖掘用户报告的异常，提炼出可复用的工作流模式（交互模式）和行为（动作类型）；(2) 将其组合成分步模糊测试模板；(3) 在真实代码仓库中实例化可执行的测试用例；(4) 使用编程智能体执行这些测试，同时记录执行轨迹和产物；(5) 检测并验证异常行为。我们将ABTest应用于三个广泛使用的编程智能体：Claude Code、OpenAI Codex CLI和Gemini CLI。从400个用户报告并经开发者确认的智能体失败案例中，我们提取出47种交互模式和128种动作类型，并生成……（原文截断）

    arXiv:2604.03362v3 Announce Type: replace  Abstract: AI coding agents are increasingly integrated into real-world software development workflows, yet their robustness under diverse and adversarial scenarios remains poorly understood. We present ABTest, a behavior-driven fuzzing framework that systematically tests coding agents by turning real-world failure reports into repository-grounded behavioral tests. ABTest (1) mines user-reported anomalies to derive reusable workflow patterns (Interaction Patterns) and behaviors (Action types); (2) composes them into stepwise fuzzing templates; (3) instantiates executable test cases in real repositories; (4) executes them with coding agents while recording traces and artifacts; and (5) detects and validates anomalous behaviors.   We apply ABTest to three widely used coding agents: Claude Code, OpenAI Codex CLI, and Gemini CLI. From 400 user-reported developer-confirmed agent failures, we extract 47 Interaction Patterns and 128 Action types, gene
    
[^135]: MT-Atlas：检测大语言模型智能体中的多工具组合风险

    MT-Atlas: Detecting Multi-Tool Compositional Risks in LLM Agents

    [https://arxiv.org/abs/2603.12614](https://arxiv.org/abs/2603.12614)

    提出了MT-Atlas测试框架，通过提取LLM智能体的工具调用链并在运行时动态生成测试用例，来检测多工具组合形成的可利用攻击路径所带来的安全风险。

    

    大型语言模型（LLM）越来越多地被用作工具增强型智能体，它们通过解释用户请求、规划子任务并在闭环中使用多种工具来自主执行任务。然而，这种多阶段操作扩大了安全风险面。在运行时执行过程中，智能体可能会在无意间接收到受攻击者影响的内容，并逐工具将其传播到高风险操作（例如代码执行、数据库操作）中，从而引发安全问题。我们将这种风险称为LLM智能体中的多工具组合风险，即当工具组合在多个步骤之间形成可利用路径时产生的风险。我们提出了MT-Atlas，这是一个面向多工具LLM智能体的新型多工具组合风险测试框架。MT-Atlas的核心测试逻辑是提取智能体的工具调用链，然后在运行时生成测试用例，以动态确认多工具组合风险。为了解决这三种……（摘要原文在此处被截断）

    arXiv:2603.12614v2 Announce Type: replace  Abstract: Large language models (LLMs) are increasingly used as tool-augmented agents that autonomously execute tasks by interpreting a user request, planning sub-tasks, and using multiple tools in a closed loop. However, this multi-stage operation expands the security risk surface. During runtime execution, the agent may unintentionally receive attacker-influenced content and propagate it into high-risk operations (e.g., code execution, database operations) tool by tool, causing a security problem. We refer to this risk as multi-tool composition risk in LLM agents, which arises when tool composition creates an exploitable path across multiple steps.   We propose MT-Atlas, a novel multi-tool composition risk testing framework for multi-tool LLM agents. The core testing logic of MT-Atlas is to extract tool call chains of the agent and then generate test cases at runtime to dynamically confirm multi-tool composition risk. To address the three ch
    
[^136]: DUCTILE：产品开发实践中基于智能体大语言模型的工程分析编排

    DUCTILE: Agentic LLM Orchestration of Engineering Analysis in Product Development Practice

    [https://arxiv.org/abs/2603.10249](https://arxiv.org/abs/2603.10249)

    该论文提出DUCTILE智能体编排方法，将LLM智能体负责的自适应编排与经过验证的工程工具执行的确定性执行相分离，在工程师监督下实现能够灵活适应工程生态系统中接口变化、不会因工具或流程演进而失效的工程分析自动化。

    

    产品开发中的工程分析自动化依赖于工具、数据格式和文档化流程之间固定的接口。当这些接口发生变化时——随着产品在工程生态系统中的演进，这种变化经常发生——自动化支持就会失效。本文提出了DUCTILE（委托式、用户监督的工具与文档集成LLM赋能协调）智能体编排方法，这是一种用于开发、执行和评估基于LLM的智能体自动化支持工程分析任务的方法。该方法将由LLM智能体执行的自适应编排与由经过验证的工程工具执行的确定性执行分离开来。智能体负责解释文档化的设计实践、检查输入数据并调整处理路径，而工程师则进行监督并行使最终判断权。DUCTILE在一家航空航天制造商的工业结构分析任务上进行了演示验证。

    arXiv:2603.10249v3 Announce Type: replace-cross  Abstract: Engineering analysis automation in product development relies on rigid interfaces between tools, data formats and documented processes. When these interfaces change, as they routinely do as the product evolves in the engineering ecosystem, the automation support breaks. This paper presents a DUCTILE (Delegated, User-supervised Coordination of Tool- and document-Integrated LLM-Enabled) agentic orchestration, an approach for developing, executing and evaluating LLM-based agentic automation support of engineering analysis tasks. The approach separates adaptive orchestration, performed by the LLM agent, from deterministic execution, performed by verified engineering tools. The agent interprets documented design practices, inspects input data and adapts the processing path, while the engineer supervises and exercises final judgment. DUCTILE is demonstrated on an industrial structural analysis task at an aerospace manufacturer, where
    
[^137]: 从扁平日志到因果图：面向基于LLM的多智能体系统的分层故障归因

    From Flat Logs to Causal Graphs: Hierarchical Failure Attribution for LLM-based Multi-Agent Systems

    [https://arxiv.org/abs/2602.23701](https://arxiv.org/abs/2602.23701)

    提出CHIEF框架，将多智能体系统混乱的执行轨迹转化为结构化分层因果图，并结合oracle引导回溯与渐进式反事实筛选策略，精准区分故障的根本原因与传播症状。

    

    基于LLM驱动的多智能体系统（MAS）在复杂领域展现了卓越的能力，但存在固有的脆弱性和不透明的故障机制。现有的故障归因方法，无论是依赖直接提示、代价高昂的重放还是监督微调，通常将执行日志视为扁平序列。这种线性视角无法厘清多智能体系统中固有的复杂因果联系，导致可观测性弱、责任边界模糊。为应对这些挑战，我们提出了CHIEF——一个将混乱轨迹转化为结构化分层因果图的新型框架。该框架随后采用分层oracle引导的回溯方法，通过合成的虚拟oracle高效剪枝搜索空间。最后，它通过渐进式因果筛选策略实现反事实归因，以严格区分真正的根本原因与传播的症状。实验在Wh...

    arXiv:2602.23701v2 Announce Type: replace  Abstract: LLM-powered Multi-Agent Systems (MAS) have demonstrated remarkable capabilities in complex domains but suffer from inherent fragility and opaque failure mechanisms. Existing failure attribution methods, whether relying on direct prompting, costly replays, or supervised fine-tuning, typically treat execution logs as flat sequences. This linear perspective fails to disentangle the intricate causal links inherent to MAS, leading to weak observability and ambiguous responsibility boundaries. To address these challenges, we propose CHIEF, a novel framework that transforms chaotic trajectories into a structured hierarchical causal graph. It then employs hierarchical oracle-guided backtracking to efficiently prune the search space via sybthesized virtual oracles. Finally, it implements counterfactual attribution via a progressive causal screening strategy to rigorously distinguish true root causes from propagated symptoms. Experiments on Wh
    
[^138]: SE 3.0 中谁在撰写文档？AI 智能体与人类文档拉取请求的对比

    Who Writes the Docs in SE 3.0? Agent vs. Human Documentation Pull Requests

    [https://arxiv.org/abs/2601.20171](https://arxiv.org/abs/2601.20171)

    该论文基于 AIDev 数据集对 1,997 个文档相关拉取请求进行大规模分析，首次系统揭示了 SE 3.0 时代 AI 智能体在软件文档贡献中已超越人类的规模及其被人类审查与干预的情况。

    

    随着软件工程迈向 SE 3.0，AI 智能体越来越多地被用于执行开发任务并向软件项目贡献变更。因此，理解这些贡献的程度以及人类开发者如何审查和干预变得十分重要，因为这些因素决定了将工作委托给 AI 智能体的风险。尽管近期研究已经考察了 AI 智能体如何支持软件开发任务（例如代码生成、问题解决和 PR 自动化），但它们在文档任务中的作用仍未被充分探索——尽管文档被广泛使用，并塑造了开发者理解和使用软件的方式。基于 AIDev 数据集，我们分析了由 AI 智能体和人类开发者撰写的 1,997 个与文档相关的拉取请求（PR），其中文档 PR 是指创建或修改项目文档产物的 PR。我们发现，AI 智能体提交的文档相关 PR 数量远多于人类开发者。

    arXiv:2601.20171v2 Announce Type: replace  Abstract: As software engineering moves toward SE3.0, AI agents are increasingly used to carry out development tasks and contribute changes to software projects. It is therefore important to understand the extent of these contributions and how human developers review and intervene, since these factors shape the risks of delegating work to AI agents. While recent studies have examined how AI agents support software development tasks (e.g., code generation, issue resolution, and PR automation), their role in documentation tasks remains underexplored-even though documentation is widely consumed and shapes how developers understand and use software.   Using the AIDev, we analyze 1,997 documentation-related pull requests (PRs) authored by AI agents and human developers, where documentation PRs are those that create or modify project documentation artifacts. We find that AI agents submit substantially more documentation-related PRs than humans in th
    
[^139]: 基于模型的系统工程与异功能图理论将资源受限项目调度扩展至巨型工程

    Extending Resource Constrained Project Scheduling to Mega-Projects with Model-Based Systems Engineering & Hetero-functional Graph Theory

    [https://arxiv.org/abs/2510.19035](https://arxiv.org/abs/2510.19035)

    该论文将资源受限项目调度问题（RCPSP）与基于模型的系统工程（MBSE）和异功能图理论（HFGT）统一起来，构建了从活动节点项目网络到SysML活动图再到操作数网络的转换流程，并证明RCPSP可作为异功能网络最小成本流（HFNMCF）模型的特例，从而将项目调度扩展至巨型工程并融入数字化工作流程。

    

    项目调度是大型复杂项目的规划、监控与控制中不可或缺的功能。尽管资源受限项目调度问题（RCPSP）处于项目管理的核心地位，但其与基于模型的系统工程（MBSE）之间有限的联系阻碍了其融入数字化工作流程。本文的原创贡献是双重的。首先，本文将RCPSP与MBSE及异功能图理论（HFGT）的术语体系相协调，构建了一条具体的转换流程：从以节点表示活动的项目网络转换为SysML活动图，再转换为操作数网络。利用这一表示方法，本文将异功能网络最小成本流（HFNMCF）公式专门化到RCPSP场景中，并证明了RCPSP可以作为更广泛的HFNMCF模型的一个特例被恢复。一个示例性实例展示了专门化的HFNMCF如何重现经典的（摘要在此处截断）

    arXiv:2510.19035v2 Announce Type: replace  Abstract: Project scheduling is an indispensable function in the planning, monitoring, and control of large, complex projects. Although the resource-constrained project scheduling problem (RCPSP) lies at the core of project management, its limited connection to model-based systems engineering (MBSE) hinders its integration into digital workflows. The original contribution of this paper is twofold. First, it reconciles the RCPSP with the vocabulary of MBSE and hetero-functional graph theory (HFGT). A concrete translation pipeline from an activity-on-node project network to a SysML activity diagram and then to an operand net is constructed. Using this representation, the paper specializes the hetero-functional network minimum-cost flow (HFNMCF) formulation to the RCPSP context and proves that the RCPSP is recoverable as a special case of the broader HFNMCF model. An illustrative instance demonstrates how the specialized HFNMCF reproduces classic
    
[^140]: StateGen：一个用于评估大语言模型顺序工具调用能力的自动化框架

    StateGen: An Automated Framework for Evaluating LLMs on Sequential Tool Invocation

    [https://arxiv.org/abs/2507.09481](https://arxiv.org/abs/2507.09481)

    StateGen提出一种反向生成的自动化框架：先通过覆盖引导的模糊测试生成带显式状态转换与副作用的可执行API调用轨迹，再将其转化为自然语言任务，从而为评估大语言模型的有状态顺序工具调用能力构建可执行基准。

    

    将外部API工具集成到大语言模型（LLM）中，使其能够处理复杂的现实世界任务，然而针对LLM工具使用的测试、评估与分析仍处于早期阶段。现有的大多数基准测试依赖人工收集的测试用例，其中许多无法自动检查语义正确性，而是依赖字符串匹配等静态方法；此外，这些基准往往忽视了实践中常见的顺序API调用之间的交互。我们提出了StateGen，一个用于构建可执行基准测试的自动化框架，专门针对有状态的顺序工具调用。StateGen采用反向生成范式：它不是从用户提示出发手动推导参考解决方案，而是通过具有覆盖引导的模糊测试器生成可执行的API调用轨迹，显式建模状态转换与副作用，随后将这些轨迹转化为自然语言任务描述。这一设计保留了（原文在此处截断）……

    arXiv:2507.09481v3 Announce Type: replace-cross  Abstract: Integrating external API tools enables Large Language Models (LLMs) to tackle complex real-world tasks, yet testing, evaluation, and analysis of LLM tool use remain in their early stages. Most existing benchmarks rely on manually collected test cases, many of which cannot be automatically checked for semantic correctness and instead depend on static methods such as string matching. They also often overlook interactions across sequential API calls common in practice. We introduce StateGen, an automated framework for constructing executable benchmarks for stateful, sequential tool invocation. StateGen uses a reverse-generation paradigm. Instead of starting from user prompts and manually deriving reference solutions, it generates executable API-call traces via a coverage-guided fuzzer with explicitly modeled state transitions and side effects, then translates those traces into natural-language task descriptions. This design preser
    

