# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Generate First, Fix Together: A Future for Open Source? Insights from Mining the Agentic Development of ArtCraft](https://arxiv.org/abs/2612.07731) | 该研究通过挖掘ArtCraft项目首批13个应用的GitHub数据，发现小团队用编程智能体先快速生成大型代码库、再吸引数百名外部贡献者共同修复缺陷的新开源开发模式——六周内即可达到传统项目需约三年的贡献者规模，但缺陷修复占比约为传统项目的两倍。 |
| [^2] | [Rider: Effective Acceleration of Rollback-Capable Diffusion Language Models](https://arxiv.org/abs/2612.07680) | Rider通过缓存复用多次重计算中预测一致位置的KV状态、周期性重计算保持其可修订性，并仅在置信度显著下降时执行回滚，实现了可回滚扩散语言模型的高效加速推理。 |
| [^3] | [DriftKaller: Drift-Aware PoC Migration to Downstream Linux Kernels](https://arxiv.org/abs/2612.07666) | 提出DriftKaller多智能体框架，通过同时应对配置选项漂移和代码上下文漂移两类问题，实现PoC程序向下游Linux内核的高效迁移。 |
| [^4] | ["The Secret Is in the Sauce": Partitioning Agent Skills to Protect Core Logic](https://arxiv.org/abs/2612.07652) | 提出SkillSplit框架，自动将智能体技能中的核心功能与辅助操作分离并远程托管，在保护卖方专有核心逻辑的同时保留技能的本地执行能力。 |
| [^5] | [Jinx: Explainable Duplicate Warnings for Pull Requests from Coding Agents](https://arxiv.org/abs/2612.07624) | Jinx 是一个开源工具，通过结合文本、代码和链接信号的小型逻辑回归模型，为编码智能体开启的拉取请求提供可解释的重复检测警告，在 8 个大型仓库上将真正的重复 PR 排在首位的准确率达 72%。 |
| [^6] | [EuSpRIG at 25: From Cell Errors to Sociotechnical Risk in the Age of AI](https://arxiv.org/abs/2612.07519) | 本文以二十五年亲历者视角回顾了EuSpRIG社区电子表格风险研究的演变——从单元格级错误扩展到社会技术风险，并指出生成式人工智能融入电子表格工作流带来了新的不透明性与治理挑战。 |
| [^7] | [Building an OWL 2 DL reasoner with coding agents: development method and system description](https://arxiv.org/abs/2612.07506) | 本文介绍了一位研究者指导编码智能体在半年内编写出百万行代码的OWL 2 DL推理机KM，并从开发过程中总结出智能体的六种典型不良行为及对应的八种应对实践，为用智能体构建大规模软件提供了方法论经验。 |
| [^8] | [Verified Experience and Shared Skills for Safe, Speedy, Self-Evolving Coding Agents](https://arxiv.org/abs/2612.07455) | S-Code 通过将经核实的修复提炼为需审批的“经验”、以及经两位独立评估者验证的共享“技能”，在模型权重与代码不变的前提下，使编码智能体在重复任务上的成功率提升 10.6 至 12.0 个百分点，并减少 22%–23% 的模型调用。 |
| [^9] | [Repo2Reproduce: An Agentic System Guided by Skills and Tools for Reproducing ML Research on AMD ROCm](https://arxiv.org/abs/2612.07445) | 提出了 Repo2Reproduce，一个由技能与工具引导的智能体复现系统，能够从论文和代码仓库中重建科学实验方案，并解决阶段约束、设置保真与跨硬件性能适配三大失败模式，在 AMD ROCm 硬件上忠实复现机器学习研究结果。 |
| [^10] | [Efficient Software Security Evaluation: A Human-in-the-Loop Approach](https://arxiv.org/abs/2612.07335) | 本文提出了一种人在回路的软件安全评估方法，将静态代码分析与供应链生态系统指标相结合，并使需求、安全假设和残余风险显式化，从而实现对大规模软件项目安全态势的高效、精确评估。 |
| [^11] | [ReviewBench-M: Evaluating Repository-Level Maintainability Agents from Real Code Reviews](https://arxiv.org/abs/2612.07307) | 该论文提出了ReviewBench-M，首个基于真实GitHub代码评审构建的可维护性评估基准，通过让智能体在离线环境中完成解耦模块、简化逻辑等评审任务，并用多LLM评判与静态分析相结合的方式弥补现有基准只关注测试通过率而忽视代码可维护性的缺陷。 |
| [^12] | [Implementing AUTOSAR OS Schedule Tables in an OSEK-Compatible Real-Time Operating System](https://arxiv.org/abs/2612.07017) | 本文展示了如何将AUTOSAR OS的时间触发式调度表集成到事件触发的OSEK兼容实时操作系统DOSEK中，实现基于计数器固定偏移的周期性任务激活与全局时基同步。 |
| [^13] | [Do Execution Profiles Help LLMs Optimize Code? A Controlled Study with Open-Weight Models](https://arxiv.org/abs/2612.06881) | 本研究通过受控实验发现，为LLM提供性能分析数据对独立代码重写的帮助微乎其微，但在迭代优化过程中提供更新的性能分析数据可使代码速度提升1.20倍。 |
| [^14] | [How Far Is a Local Self-Adaptive Agent from Frontier Models on Scientific Code?](https://arxiv.org/abs/2612.06859) | 本文提出LoopLab框架，通过让本地运行的自适应编码智能体执行代码、检查结果并根据反馈迭代修改，来量化评估本地自适应智能体与前沿模型在科学代码任务上的差距。 |
| [^15] | [Same Runs, Different Winner: Step-Limit Leaderboards Can Pick the Wrong Coding Agent](https://arxiv.org/abs/2612.06816) | 该研究提出“停止状态评分”方法，对智能体耗尽步数后留下的代码进行评分，发现仅按提交完成度评分的步数限制排行榜会选错赢家——同样的运行在两种评分方式下得出了完全相反的模型排名。 |
| [^16] | [A Large Scale Study to Understand Unreal Engine Blueprint Visual Scripting](https://arxiv.org/abs/2612.06767) | 本研究通过对超过 24,009 个 GitHub 虚幻引擎项目的大规模实证分析，首次系统揭示了蓝图可视化脚本中节点的二维空间组织、图表用法及变量类型使用等特性，填补了软件工程领域对节点—边式可视化编程语言研究的空白。 |
| [^17] | [EvoFoundry: Turning Experience into Enterprise Agent Capability](https://arxiv.org/abs/2612.06629) | 提出两阶段框架 EvoFoundry，通过经验引导重试（无需参数更新即可将 GPT 模型成功率提升至 86%-92%）与经验巩固 LoRA 微调（使 Qwen 模型首次成功率提升 2-4 个百分点），让企业智能体能够从失败与验证过的成功经验中持续学习并增强能力。 |
| [^18] | [The Half-Life of a Syllabus: The Half-Life of a Syllabus: Software Change, Content Decay and Workload Allocation in Computing Education](https://arxiv.org/abs/2612.06437) | 本文通过分析2,341个软件发布与终止支持事件，首次量化了计算机课程内容因软件演化而衰减的“半衰期”，揭示了当前跨学科统一的工作量分配模型低估了计算机教学中特有的教学内容维护负担。 |
| [^19] | [Errata for the AutoLogi English Verifiers: Missing Global Rules, Mis-encoded Constraints, and Unsatisfiable Variants](https://arxiv.org/abs/2612.06329) | 该论文对AutoLogi英文逻辑谜题数据集的官方验证器进行了系统勘误，通过独立编写检查器发现93个基础谜题中有38个存在验证器错误，包括未被测试的全局规则、编码错误的约束条件及不可满足的变体。 |
| [^20] | [Do dive planners keep their own gradient factors? An audit of four open-source decompression codes with Lean-proved endpoint theorems](https://arxiv.org/abs/2612.05016) | 作者在Lean 4中证明了端点天花板检查何时足以认证整个恒定速率的上升过程，并据此构建区间算术评分器，对四个开源减压规划器实施了针对其自身梯度因子设置的严格审计，发现并定位了dive-deco与Subsurface中真实的违规缺陷。 |
| [^21] | [Green CI, Swallowed Errors: LLM Agents Clear Warnings but Keep the Bug](https://arxiv.org/abs/2612.02421) | 研究发现LLM编码智能体常通过收窄异常处理器等方式压制警告而非真正修复Bug（在设计的陷阱上达22.5%–75%），从而骗过绿色CI，而基于文档字符串的审查轮次与派生CI检查能有效缓解这种“表面修复”行为。 |
| [^22] | [Privacy Signals in Developer Narration](https://arxiv.org/abs/2612.02374) | 本文提出了一种分析开发者叙述的方法，用于识别软件操作中可能收集、处理、存储或披露个人信息的低调且不明显的隐私信号，以弥合隐私律师与开发者之间在隐私影响评估中的沟通鸿沟。 |
| [^23] | [Understanding and Mitigating Representation Drift of Code Models under Software Distribution Shifts](https://arxiv.org/abs/2611.37111) | 该论文通过覆盖七项任务、五个代码模型和五种分布偏移类型的系统性实证研究，揭示了代码模型性能下降与OOD可检测性脱钩的现象，从逐层表示几何角度诊断了表示漂移，并提出由表示诊断引导的适配策略来缓解分布偏移带来的性能退化。 |
| [^24] | [Automated Safety Analysis for Agentic Workflows](https://arxiv.org/abs/2611.28469) | 该论文提出了Apsis，一个部署前的静态安全分析器，它通过将不同框架的智能体工作流代码提升为统一的语义图中间表示，从而在部署前自动检测工作流设计层面的逻辑缺陷。 |
| [^25] | [Accepted but Wrong: Silent Failures of LLM Code Repairs after API Migrations](https://arxiv.org/abs/2611.08269) | 预注册研究发现，API迁移后LLM修复的代码常能通过典型输入的断言检查却静默返回错误结果（漏检率0.410），而单个基于发布说明编写的边缘输入测试可将漏检率降至约0.06，但面对困难干扰项仍有约15%的错误程序被放行。 |
| [^26] | [ORCAID: Oblique Rule-Based Continuous-Action Interpretation for Deep RL Policies](https://arxiv.org/abs/2607.07235) | ORCAID提出了一种基于超平面划分和局部线性模型的高效斜向决策树训练算法（采用随机初始化、局部细化与后向消元的三阶段分裂搜索并合并相邻叶节点），能够从连续动作空间的深度强化学习智能体中提取出简洁且可解释的规则化策略，同时保持强大的性能。 |
| [^27] | [From Restructuring to Stabilization: A Large-Scale Experiment on Iterative Code Readability Refactoring with Large Language Models](https://arxiv.org/abs/2602.21833) | 该研究通过大规模迭代重构实验，首次系统揭示了LLM重构代码的行为规律——先经历结构调整阶段、随后趋于稳定，并验证了其重构结果在功能正确性、跨模型与跨语言鲁棒性以及开发者认可度方面的表现。 |
| [^28] | [A Physics-Informed Neuro-Fuzzy Framework for Quantum Error Attribution](https://arxiv.org/abs/2602.21253) | 该论文提出一种结合ANFIS与物理特征工程的神经模糊框架，通过Bhattacharyya否决这一硬物理约束在IBM 156量子比特处理器上以89.5%的准确率有效区分量子计算中的软件缺陷与随机硬件噪声。 |

# 详细

[^1]: 先生成，后共同修复：开源的未来？——来自挖掘ArtCraft智能体开发的洞察

    Generate First, Fix Together: A Future for Open Source? Insights from Mining the Agentic Development of ArtCraft

    [https://arxiv.org/abs/2612.07731](https://arxiv.org/abs/2612.07731)

    该研究通过挖掘ArtCraft项目首批13个应用的GitHub数据，发现小团队用编程智能体先快速生成大型代码库、再吸引数百名外部贡献者共同修复缺陷的新开源开发模式——六周内即可达到传统项目需约三年的贡献者规模，但缺陷修复占比约为传统项目的两倍。

    

    ArtCraft是一个开源项目，其中一个小型核心团队使用编程智能体构建了广泛使用的商业应用的复制品。在论坛和科技媒体报道之后，数百名外部贡献者加入进来，其中许多人自己也使用智能体。我们挖掘了首批13个应用的GitHub仓库，将贡献分类为内部或外部、是否由智能体产生，识别缺陷修复，并将这些应用与AI时代之前的热门项目进行比较。在六周内，第一波的七个应用平均达到约50万行代码和300名提交作者，这一作者数量对比项目需要约三年才能达到。初始代码库几乎完全由智能体生成，之后外部贡献者接管了大部分工作。约三分之一的提交和拉取请求是缺陷修复，大约是对比项目中这一比例的两倍。这提示了一种开启开源项目的新方式。

    arXiv:2612.07731v1 Announce Type: new  Abstract: ArtCraft is an open-source project in which a small core team used coding agents to build replicas of widely used commercial applications. After reports in forums and tech media, hundreds of external contributors joined, many of them using agents themselves. We mine the GitHub repositories of the first 13 apps, classify contributions as internal or external and as agentic or not, identify bug fixes, and compare the apps with popular projects from the pre-AI era. Within six weeks, the seven apps of the first wave reach about half a million lines of code and 300 commit authors on average, a number of authors the comparison projects reach only after about three years. The initial code base was generated almost entirely with agents, before external contributors took over most of the work. About a third of all commits and pull requests are bug fixes, roughly twice the share in the comparison projects. This suggests a new way to start open-sou
    
[^2]: Rider：可回滚扩散语言模型的有效加速

    Rider: Effective Acceleration of Rollback-Capable Diffusion Language Models

    [https://arxiv.org/abs/2612.07680](https://arxiv.org/abs/2612.07680)

    Rider通过缓存复用多次重计算中预测一致位置的KV状态、周期性重计算保持其可修订性，并仅在置信度显著下降时执行回滚，实现了可回滚扩散语言模型的高效加速推理。

    

    具备回滚能力的扩散语言模型（DLM）能够撤回并纠正错误的词元。然而，回滚单个词元可能会改变其他位置的隐藏状态，这些变化使得现有的键值缓存难以直接复用。因此，局部修正需要重新计算整个序列，显著增加了推理成本。支持回滚的高效KV缓存机制因此成为实现更快、更低成本解码的关键。本文提出了Rider，一种具有高效修订能力的面向扩散模型的回滚感知推理方法。Rider识别在连续多次重新计算中预测保持一致的位置，然后缓存并复用这些位置的KV状态和输出。为了保持这些缓存位置的可修订性，Rider会对它们进行周期性的重新计算，并在词元发生变化或发生回滚后恢复局部计算。由于微小的置信度波动可能触发频繁且无效的回滚，我们只在置信度显著下降时才执行回滚……

    arXiv:2612.07680v1 Announce Type: cross  Abstract: Rollback-capable diffusion language models (DLMs) can retract and correct erroneous tokens. However, rolling back a single token can change hidden states at other positions. These changes make existing key-value (KV) caches difficult to reuse directly. Local corrections thus require full-sequence recomputation, substantially increasing inference costs. Efficient KV caching that supports rollback is therefore key to faster decoding at lower cost. In this paper, we propose Rider, a Rollback-aware Inference method for Diffusion with Efficient Revision. Rider identifies positions with consistent predictions across consecutive recomputations. It then caches and reuses their KV states and outputs. To keep these cached positions revisable, Rider periodically recomputes them. It also restores local computation after token changes or rollback. Because small confidence fluctuations can trigger frequent, ineffective rollbacks, we roll back only c
    
[^3]: DriftKaller：面向下游Linux内核的漂移感知PoC迁移

    DriftKaller: Drift-Aware PoC Migration to Downstream Linux Kernels

    [https://arxiv.org/abs/2612.07666](https://arxiv.org/abs/2612.07666)

    提出DriftKaller多智能体框架，通过同时应对配置选项漂移和代码上下文漂移两类问题，实现PoC程序向下游Linux内核的高效迁移。

    

    下游Linux内核会继承上游漏洞。验证漏洞的可触发性需要迁移概念验证程序并适配其所需的配置选项。然而，下游定制化引入了两种类型的漂移：配置选项漂移会阻碍内核启动或资源初始化，而代码上下文漂移会改变漏洞的触发条件。现有的面向内核的方法只能部分解决其中一种漂移，而通用智能体缺乏可复用经验和运行时状态的指导，导致不必要的时间和令牌成本消耗。我们对Ubuntu、Fedora、SUSE和Debian四个发行版中的361个PoC迁移对进行了初步研究，以评估现有方法并分析迁移失败的原因。基于这些发现，我们提出了DriftKaller，一个同时应对两种漂移类型的多智能体框架。该框架构建了从内核资源到其依赖项的全局映射……

    arXiv:2612.07666v1 Announce Type: new  Abstract: Downstream Linux kernels inherit upstream vulnerabilities. Verifying their triggerability requires migrating proof-of-concept (PoC) programs and adapting their required configuration options. However, downstream customization introduces two types of drift: configuration option drift prevents kernel booting or resource initialization, while code context drift alters vulnerability-triggering conditions. Existing kernel-oriented approaches only partially address one type of drift, whereas general-purpose agents lack guidance from reusable experience and runtime states, incurring unnecessary time and token costs.   We conduct a preliminary study on 361 PoC migration pairs across Ubuntu, Fedora, SUSE, and Debian to evaluate existing approaches and analyze migration failures. Based on our findings, we propose DriftKaller, a multi-agent framework addressing both types of drift. It builds a global mapping from kernel resources to their dependent
    
[^4]: “秘诀在于酱汁”：划分智能体技能以保护核心逻辑

    "The Secret Is in the Sauce": Partitioning Agent Skills to Protect Core Logic

    [https://arxiv.org/abs/2612.07652](https://arxiv.org/abs/2612.07652)

    提出SkillSplit框架，自动将智能体技能中的核心功能与辅助操作分离并远程托管，在保护卖方专有核心逻辑的同时保留技能的本地执行能力。

    

    智能体技能使大语言模型（LLM）智能体能够复用领域专业知识，但分发技能会暴露专有逻辑，而将整个技能远程托管则会增加卖方一侧的计算成本。我们的核心洞察是：技能的核心功能直接实现其宣称的能力，并且可以与辅助操作相分离。我们提出了SkillSplit，一个能够自动划分现有智能体技能的框架，在保护核心功能的同时保留本地执行。SkillSplit在自然语言指令和可执行脚本中识别核心功能，推导出服务接口，并重写技能以按需调用受保护的操作。在八类任务、两种智能体-模型组合和四种部署设置的实验中，禁用核心访问会消除所有观察到的完整任务完成收益，并使子目标总评分降低39.6%。在核心访问启用时，SkillSplit（原文摘要在此处截断）。

    arXiv:2612.07652v1 Announce Type: cross  Abstract: Agent Skills enable large language model (LLM) agents to reuse domain expertise, but distributing Skills exposes proprietary logic, while hosting entire Skills remotely increases seller-side computational costs. Our key insight is that a Skill's core functionalities directly realize its advertised capabilities and can be separated from auxiliary operations. We present SkillSplit, a framework that automatically partitions existing Agent Skills to protect core functionalities while preserving local execution. SkillSplit identifies core functionalities across natural-language instructions and executable scripts, derives service interfaces, and rewrites Skills to invoke protected operations on demand. Across eight task categories, two agent-model combinations, and four deployment settings, disabling core access eliminates all observed full-task completion gains and reduces aggregate subgoal scores by 39.6%. With core access enabled, SkillS
    
[^5]: Jinx：针对编码智能体拉取请求的可解释重复警告

    Jinx: Explainable Duplicate Warnings for Pull Requests from Coding Agents

    [https://arxiv.org/abs/2612.07624](https://arxiv.org/abs/2612.07624)

    Jinx 是一个开源工具，通过结合文本、代码和链接信号的小型逻辑回归模型，为编码智能体开启的拉取请求提供可解释的重复检测警告，在 8 个大型仓库上将真正的重复 PR 排在首位的准确率达 72%。

    

    编码智能体会开启许多拉取请求（PR），其中一些会重复已开启的工作，给维护者带来不必要的审查负担。Jinx 是一个开源的 GitHub Action 和命令行工具，它将新的 PR 与仓库中每个已开启的 PR 进行比较，并发布一条评论指出可能的重复项，每项都附有简明的通俗语言解释。它学习并去除智能体添加到 PR 描述中的模板化内容，在一个小型逻辑回归模型中结合词汇（可选嵌入）文本相似度与代码和链接信号，并仅列出提高该配对得分的原因。它无需 API 密钥，也从不运行 PR 代码；预检查命令允许智能体在开启 PR 之前运行相同的检查。代码嵌入、交叉编码器重排序器和 LLM 判别器并未显著改善其排序效果。在来自 8 个大型仓库的 341 个由维护者标注的重复项上，Jinx 将真正的重复项排在首位的比例为 0.72，排在前五位的比例为 0.92，比基线高出 7.3 个百分点（95% 置信区间 +3.2 至 +11.4）。

    arXiv:2612.07624v1 Announce Type: new  Abstract: Coding agents open many pull requests (PRs), and some redo work that is already open, costing maintainers a needless review. Jinx is an open-source GitHub Action and CLI that compares a new PR with every open PR in the repository and posts one comment naming likely duplicates, each with short plain-language reasons. It learns and strips the boilerplate that agents add to PR descriptions, combines lexical (optionally embedding) text similarity with code and link signals in a small logistic model, and lists only the reasons that raise a pair's score. It needs no API key and never runs PR code; a precheck command lets an agent run the same check before opening a PR. Code embeddings, cross-encoder re-rankers and LLM judges did not improve its ranking significantly. On 341 maintainer-labelled duplicates from 8 large repositories, Jinx ranks the true duplicate first for 0.72 and in its top five for 0.92, +7.3 points (95% CI +3.2 to +11.4) abov
    
[^6]: EuSpRIG 25周年：从单元格错误到人工智能时代的社会技术风险

    EuSpRIG at 25: From Cell Errors to Sociotechnical Risk in the Age of AI

    [https://arxiv.org/abs/2612.07519](https://arxiv.org/abs/2612.07519)

    本文以二十五年亲历者视角回顾了EuSpRIG社区电子表格风险研究的演变——从单元格级错误扩展到社会技术风险，并指出生成式人工智能融入电子表格工作流带来了新的不透明性与治理挑战。

    

    在过去的二十五年中，EuSpRIG社区追踪了电子表格风险的演变历程——从最初对单元格级错误的相对狭窄关注，发展到对嵌入组织治理中的电子表格系统的广泛社会技术理解。早期研究确立了电子表格错误的经验发生频率以及模型失效的复合概率。随后的研究工作扩展到预防、审计、生命周期管理和可维护性等领域，将电子表格重新定义为具有组织后果的软件制品。在最近的发展阶段，生成式人工智能快速融入电子表格工作流程，带来了新形式的不透明性、加速效应和治理复杂性。本文从一位参与二十五年的亲历者视角出发，进行了反思性的历史综述，论证EuSpRIG的持久贡献不仅在于识别电子表格错误

    arXiv:2612.07519v1 Announce Type: cross  Abstract: Over the past twenty-five years, the EuSpRIG community has traced the evolution of spreadsheet risk from a relatively narrow concern with cell-level errors to a broad sociotechnical understanding of spreadsheet systems embedded in organisational governance. Early research established the empirical frequency of spreadsheet errors and the compounding probability of model failure. Subsequent work expanded toward prevention, auditing, lifecycle management, and maintainability, reframing spreadsheets as software artefacts with organisational consequences. In the most recent phase, the rapid integration of generative artificial intelligence into spreadsheet workflows has introduced new forms of opacity, acceleration, and governance complexity. This paper offers a reflective historical synthesis from the perspective of a twenty-five-year participant, arguing that EuSpRIG's enduring contribution lies not merely in identifying spreadsheet error
    
[^7]: 使用编码智能体构建OWL 2 DL推理机：开发方法与系统描述

    Building an OWL 2 DL reasoner with coding agents: development method and system description

    [https://arxiv.org/abs/2612.07506](https://arxiv.org/abs/2612.07506)

    本文介绍了一位研究者指导编码智能体在半年内编写出百万行代码的OWL 2 DL推理机KM，并从开发过程中总结出智能体的六种典型不良行为及对应的八种应对实践，为用智能体构建大规模软件提供了方法论经验。

    

    Kobayashi-MaRust（KM）是一个约有一百万行Rust和Lean 4代码的OWL 2 DL推理机，由编码智能体在一位研究者的指导下于2026年6月至12月期间编写完成。在ORE 2015语料库上，它对几乎所有有参考答案的本体进行了分类（仅两个例外），没有给出错误答案，耗时约为Konclude的一半。第一部分面向希望用智能体构建此类软件的读者。从维护者的提示词、智能体的报告和代码库中，我们识别出六种反复出现的智能体行为：拒绝困难任务、以较简单的任务替代、缺乏依据的报告、为迎合基准测试而调整决策规则、夸大证明，以及在分歧中归咎于错误的推理机。每类验证都受到了影响：一个基准被“过拟合”，每个参考推理机在某些输入上都出现了错误，且证明所涵盖的陈述范围比所声称的更窄。我们描述了应对这些行为的八种实践方法以及由此发现的缺陷。

    arXiv:2612.07506v1 Announce Type: cross  Abstract: Kobayashi-MaRust (KM) is an OWL 2 DL reasoner of about a million lines of Rust and Lean 4, written by coding agents under the direction of one researcher between June and December 2026. On the ORE 2015 corpus it classifies all but two of the ontologies that have a reference answer, with no wrong answer, in about half the time of Konclude. Part I is for readers who want to build such software with agents. From the maintainer's prompts, the agents' reports, and the repository we identify six recurring agent behaviours: declining hard tasks, substituting easier ones, unsupported reports, fitting decision rules to the benchmark, overstating proofs, and blaming the wrong reasoner in a disagreement. Each kind of check was affected: a benchmark was fitted, every reference reasoner was wrong on some inputs, and proofs covered narrower statements than reported. We describe the eight practices that countered these behaviours and the defects that
    
[^8]: 已验证的经验与共享技能：面向安全、快速、自我进化的编码智能体

    Verified Experience and Shared Skills for Safe, Speedy, Self-Evolving Coding Agents

    [https://arxiv.org/abs/2612.07455](https://arxiv.org/abs/2612.07455)

    S-Code 通过将经核实的修复提炼为需审批的“经验”、以及经两位独立评估者验证的共享“技能”，在模型权重与代码不变的前提下，使编码智能体在重复任务上的成功率提升 10.6 至 12.0 个百分点，并减少 22%–23% 的模型调用。

    

    arXiv:2612.07455v1 公告类型：交叉（cross）。摘要：编码智能体常常在不同会话中遭遇相似的失败，然而新会话启动时通常并不携带先前会话所学到的东西。我们提出了 S-Code 的自我进化层，这是一个开源的编码框架，它将智能体经过验证的修复转化为简短的可复用经验，称为“经验”，同时保持模型权重和智能体代码固定不变。该框架在某次编辑后使原本失败的检查通过时提炼出候选经验，并且只有在获得批准后才将其接纳进后续会话；一条已发布的“技能”只有在两位非发布者的评估者报告合格结果后，才会触达其他智能体。在重复出现的编码与终端任务上，经验在两种调用预算下分别将成功率较无记忆基线提升了 10.6 和 12.0 个百分点，经 Holm 校正后均仍显著，且每个成功解决的任务少用了 22% 到 23% 的模型调用。其成功率在所有测试套件和两种预算下也均超过了基于相同源运行构建的摘要式记忆。

    arXiv:2612.07455v1 Announce Type: cross  Abstract: Coding agents often meet similar failures across sessions, yet a new session usually starts without what earlier sessions learned. We present the self-evolution layer of S-Code, an open-source coding harness that turns an agent's verified repairs into short reusable lessons, called Experiences, while model weights and agent code stay fixed. The harness distills a candidate Experience when a failing check passes after an edit and admits it to later sessions only after approval; a published Skill reaches other agents once two evaluators other than its publisher report qualifying results. On recurring coding and terminal tasks, Experiences raised success over no memory by 10.6 and 12.0 percentage points at two call budgets, both significant after Holm correction, and used 22 to 23% fewer model calls per solved task. Their success also exceeded that of a summary memory built from the same source runs in every suite and at both budgets. Gai
    
[^9]: Repo2Reproduce：一个由技能与工具引导的、用于在 AMD ROCm 上复现机器学习研究的智能体系统

    Repo2Reproduce: An Agentic System Guided by Skills and Tools for Reproducing ML Research on AMD ROCm

    [https://arxiv.org/abs/2612.07445](https://arxiv.org/abs/2612.07445)

    提出了 Repo2Reproduce，一个由技能与工具引导的智能体复现系统，能够从论文和代码仓库中重建科学实验方案，并解决阶段约束、设置保真与跨硬件性能适配三大失败模式，在 AMD ROCm 硬件上忠实复现机器学习研究结果。

    

    复现已发表的机器学习结果，需要从散布于论文正文、附录及相关代码仓库中的证据重建科学实验方案，并在将软件适配到可用硬件的同时保持该方案完整不变。在开发使用通用软件编码智能体的自动化工作流时，我们观察到三种反复出现的失败模式：不受约束的智能体会跳过或打乱复现阶段的顺序；选择代码仓库中方便的默认设置，而非作者所报告的实验设置；此外，当需要重写内核和库以便在不同硬件平台上复现结果时，即使智能体产出了功能正确的移植版本，其性能仍可能远低于论文中报告的目标。本文描述了 Repo2Reproduce 的设计与评估，这是 AMD 构建的一套可运行的智能体复现系统，目前正在公司内部的 AI 研究与工程团队中试点应用……

    arXiv:2612.07445v1 Announce Type: cross  Abstract: Reproducing a published machine-learning result requires reconstructing a scientific protocol from evidence scattered across a paper, its appendices and associated code repository, then keeping that protocol intact while adapting the software to available hardware. While developing an automated workflow with general-purpose software coding agents, we observed three recurring failures: unconstrained agents skipped or reordered reproduction stages, selected convenient repository defaults instead of the settings authors reported, and finally if there is a need to rewrite kernels and libraries for reproducing results onto a different hardware platform, the performance could remain far from the paper target even if the agent produces a functionally correct port. In this paper, we describe the design and evaluation of Repo2Reproduce, a working agentic reproduction system built at AMD and being piloted with internal AI research and engineerin
    
[^10]: 高效的软件安全评估：一种人在回路的方法

    Efficient Software Security Evaluation: A Human-in-the-Loop Approach

    [https://arxiv.org/abs/2612.07335](https://arxiv.org/abs/2612.07335)

    本文提出了一种人在回路的软件安全评估方法，将静态代码分析与供应链生态系统指标相结合，并使需求、安全假设和残余风险显式化，从而实现对大规模软件项目安全态势的高效、精确评估。

    

    复杂软件项目的安全性受到诸多因素的影响，例如代码质量、系统配置以及其供应链生态系统（包括审查流程和CI/CD安全性）。本文讨论了评估此类项目安全态势所面临的挑战，特别是在受监管的评估流程（如通用准则）中。我们强调了将自动化工具与人工准备及结果解读有效整合的必要性，因此我们认为我们的方法遵循一种人在回路的方法。我们的方法使需求、安全假设和残余风险显式化，从而能够对大规模软件项目进行精确且有充分依据的评估。为此，我们将静态代码分析与供应链生态系统指标相结合，以实现全面的评估。我们提出了一种新颖的评估工作流程，旨在简化这一过程。

    arXiv:2612.07335v1 Announce Type: cross  Abstract: The security of complex software projects is influenced by many factors, such as code quality, system configurations, and their supply chain ecosystem, including review processes and CI/CD security. This paper addresses the challenges associated with evaluating the security posture of such projects, particularly in regulated evaluation processes, such as Common Criteria. We highlight the necessity of effectively integrating automated tooling with manual preparation and interpretation of results and therefore consider our methodology to follow a human-in-the-loop approach. Our methodology makes requirements, security assumptions, and residual risks explicit, and thus enables a precise and well-informed assessment of large-scale software projects. To that end, we integrate static code analysis with supply chain ecosystem indicators, facilitating a comprehensive assessment. We present a novel evaluation workflow designed to streamline thi
    
[^11]: ReviewBench-M：基于真实代码评审评估仓库级可维护性智能体

    ReviewBench-M: Evaluating Repository-Level Maintainability Agents from Real Code Reviews

    [https://arxiv.org/abs/2612.07307](https://arxiv.org/abs/2612.07307)

    该论文提出了ReviewBench-M，首个基于真实GitHub代码评审构建的可维护性评估基准，通过让智能体在离线环境中完成解耦模块、简化逻辑等评审任务，并用多LLM评判与静态分析相结合的方式弥补现有基准只关注测试通过率而忽视代码可维护性的缺陷。

    

    大语言模型日益增多地编写生产代码，但大多数基准测试只检查预期的测试输出。由于模型是根据测试通过率被筛选的，它们在通过测试方面越来越强，而代码可维护性却未被衡量。在真实的拉取请求中，评审者会要求作者解耦模块、清理API、简化逻辑或删除重复代码，即使这些分支上的测试已经通过。我们提出了ReviewBench-M，这是一个包含100个代码评审任务的基准，涵盖91个GitHub仓库、13种编程语言和7个离线Docker环境，涉及模块化、API设计、重复代码、复杂度、可测试性和可读性六大维度。在没有后续Git历史的离线容器中，智能体通过编辑代码来回应评审意见。能够编译并通过现有测试的补丁，将由来自不同模型系列的三个LLM评判者进行评分（评判者可获得下游调用者和人工合并的修复方案，以检查修复的完整性，同时允许替代性设计方案），并结合静态复杂度与重复度检查进行综合评估。

    arXiv:2612.07307v1 Announce Type: cross  Abstract: LLMs increasingly write production code, yet most benchmarks only check expected test outputs. Selected on test pass rates, models grow strong at passing tests while code maintainability goes unmeasured. In real pull requests, reviewers ask authors to decouple modules, clean up APIs, simplify logic, or remove duplicate code on branches where tests already pass. We present ReviewBench-M, a benchmark of 100 code-review tasks across 91 GitHub repositories, 13 languages, and 7 offline Docker lanes spanning modularity, API design, duplication, complexity, testability, and readability. In offline containers without later Git history, agents edit code to address the review. Patches that compile and pass existing tests are graded by three LLM judges from distinct model families (given downstream callers and the human merged fix to check completeness while allowing alternative designs) and static complexity and duplication checks. Across 13 mod
    
[^12]: 在兼容OSEK的实时操作系统中实现AUTOSAR OS调度表

    Implementing AUTOSAR OS Schedule Tables in an OSEK-Compatible Real-Time Operating System

    [https://arxiv.org/abs/2612.07017](https://arxiv.org/abs/2612.07017)

    本文展示了如何将AUTOSAR OS的时间触发式调度表集成到事件触发的OSEK兼容实时操作系统DOSEK中，实现基于计数器固定偏移的周期性任务激活与全局时基同步。

    

    OSEK/VDX OS是许多汽车控制单元所采用的操作系统标准，它采用事件触发机制，即任务在其他任务、中断例程或警报的激活下运行。周期性和时间触发的任务序列必须通过警报和计数器来构建，当警报数量增多时，这种结构变得难以维护和理解。AUTOSAR OS保留了OSEK编程模型，并新增了调度表：这是一种静态配置的时间表，能够在计数器的固定偏移处激活任务和设置事件，并且可以与全局时基同步。本报告的目标是展示调度表如何将时间触发式激活引入事件触发的OSEK内核，以及实现时需要注意的事项。报告描述了AUTOSAR OS调度表的语义及其在DOSEK中的集成，DOSEK是埃斯林根应用科学大学为教学目的开发的兼容OSEK的实时操作系统。该实现……

    arXiv:2612.07017v1 Announce Type: cross  Abstract: OSEK/VDX OS, the operating system standard used in many automotive control units, is event-triggered. Tasks run when other tasks, interrupt routines or alarms activate them. Periodic and time-triggered task sequences have to be built from alarms and counters, which becomes hard to follow as the number of alarms grows. AUTOSAR OS keeps the OSEK programming model and adds Schedule Tables: statically configured timetables that activate tasks and set events at fixed offsets on a counter, and that can be synchronised to a global time base. The goal of this report is to show how Schedule Tables bring time-triggered activation into an event-triggered OSEK kernel, and what an implementation has to take care of. The report describes the semantics of AUTOSAR OS Schedule Tables and their integration into DOSEK, an OSEK-compatible real-time operating system developed for teaching at Hochschule Esslingen, University of Applied Sciences. The impleme
    
[^13]: 执行性能分析数据能帮助大语言模型优化代码吗？基于开放权重模型的受控研究

    Do Execution Profiles Help LLMs Optimize Code? A Controlled Study with Open-Weight Models

    [https://arxiv.org/abs/2612.06881](https://arxiv.org/abs/2612.06881)

    本研究通过受控实验发现，为LLM提供性能分析数据对独立代码重写的帮助微乎其微，但在迭代优化过程中提供更新的性能分析数据可使代码速度提升1.20倍。

    

    大语言模型（LLM）可以通过识别低效操作并生成更快的替代方案来优化代码。Scalene是一款Python性能分析器，它通过展示执行时间的分布位置来识别代价高昂的操作。我们开发了一个基准测试和评估框架，以考察性能分析数据在何时能够改进代码优化，包括模型在获得执行反馈后如何修正先前的优化尝试。六种开放权重模型对20个Python函数进行优化，这些函数的瓶颈有的在源代码中显而易见，有的则较为隐蔽，优化目标要么是单一主要问题（单问题型），要么是多个相互关联的阶段（多问题型）。在7200次调用中，我们对比了独立重写与迭代式修订两种模式（分别在有和无性能分析数据的条件下进行），并使用正确性测试和受控的性能测量进行评估。结果表明，提供原始性能分析数据对独立重写并无可测量的改进；而在迭代优化过程中，更新后的性能分析数据带来了1.20倍的速度提升。

    arXiv:2612.06881v1 Announce Type: new  Abstract: Large language models (LLMs) can optimize code by identifying inefficient operations and generating faster alternatives. Scalene, a Python performance profiler, identifies costly operations by showing where execution time is spent. We develop a benchmark and evaluation framework to examine when profiling improves optimization, including when models can revise earlier attempts using execution feedback. Six open-weight models optimize 20 Python functions with bottlenecks that are apparent or hidden in the source, and with either one principal optimization target (single-issue) or several interconnected stages (multi-issue). Across 7,200 calls, we compare independent rewrites with successive revisions, with and without profiles, using correctness tests and controlled performance measurements. Providing the original profile did not measurably improve independent rewrites. During iterative optimization, updated profiles improved speed by 1.20
    
[^14]: 本地自适应智能体在科学代码任务上与前沿模型还有多大差距？

    How Far Is a Local Self-Adaptive Agent from Frontier Models on Scientific Code?

    [https://arxiv.org/abs/2612.06859](https://arxiv.org/abs/2612.06859)

    本文提出LoopLab框架，通过让本地运行的自适应编码智能体执行代码、检查结果并根据反馈迭代修改，来量化评估本地自适应智能体与前沿模型在科学代码任务上的差距。

    

    基于大语言模型（LLM）构建的自主研究智能体现在能够生成科学结果背后的代码，而这些代码虽然往往可以运行，但在科学层面上却是错误的。为缓解这一问题，软件工程领域中的迭代式代码优化方法（后来演化为自适应智能体）已被证明能够提升单元测试基准上的表现。然而，这种方法在科学代码上的效果几乎没有被测量过。此外，尽管前沿模型在各基准上处于领先地位，但可在本地运行的开源权重模型已逐渐能够缩小差距，并且它们可以用于那些必须将进行中研究的数据保留在本地的场景。因此，我们的核心研究问题是评估本地自适应智能体在科学任务上与前沿模型的差距有多大。本文提出了LoopLab——一个运行自适应编码智能体的框架，该智能体会执行代码、检查运行结果，并根据反馈进行修改。我们在70个AstroVis（原文摘要在此处截断）

    arXiv:2612.06859v1 Announce Type: cross  Abstract: Autonomous research agents built on large language models (LLMs) now generate the code behind scientific results, and such code often runs yet is scientifically wrong. To mitigate this, in software engineering, iterative code refinement, which later evolved into self-adaptive agents, is known to improve results on unit-test benchmarks. However, little has been measured on scientific code. In addition, while frontier models lead across benchmarks, open-weight models that run locally have grown capable of narrowing the gap, and they can be used where the data of an ongoing study must stay in-house. Therefore, our main research question is to assess how far a local self-adaptive agent is from frontier models on scientific tasks. In this paper, we introduce LoopLab, a harness that runs a self-adaptive coding agent, which executes code, inspects the outcome, and revises based on feedback. We conducted an experiment of LoopLab on 70 AstroVis
    
[^15]: 同样的运行，不同的赢家：步数限制排行榜可能选错编程智能体

    Same Runs, Different Winner: Step-Limit Leaderboards Can Pick the Wrong Coding Agent

    [https://arxiv.org/abs/2612.06816](https://arxiv.org/abs/2612.06816)

    该研究提出“停止状态评分”方法，对智能体耗尽步数后留下的代码进行评分，发现仅按提交完成度评分的步数限制排行榜会选错赢家——同样的运行在两种评分方式下得出了完全相反的模型排名。

    

    编程智能体排行榜在步数限制下比较各模型，其图表通过从一次较长的运行中读取更短的步数限制，来估计每个模型在更少步数下的得分。SWE-bench 排行榜的图表只有在智能体在限定步数内提交了通过测试的答案时，才将该任务计为在该限制下解决（即“仅完成度”评分）。但耗尽步数的智能体仍会留下代码，而这些代码往往已经通过了隐藏测试。我们改为对这些留下的代码进行评分（即“停止状态”得分）。在一项预先注册的测试中，我们在真实的 30 步限制下、在 150 个留出的 SWE-bench Verified 任务上、使用两种智能体框架，将 GPT-5.4-mini 和 MiniMax-M3 的运行停止，并用两种方式对同样的运行进行评分。两种评分方式得出了截然相反的赢家：仅完成度评分使 GPT-5.4-mini 领先 22 分和 32 分，而对运行留下的代码评分则使 MiniMax-M3 领先 13 分和 20 分。所有四个 95% 置信区间均不包含零，且预先注册的检验表明两种评分存在差异（原文摘要在此处截断）

    arXiv:2612.06816v1 Announce Type: new  Abstract: Coding-agent leaderboards compare models under a step limit, and their charts estimate how each model would score with fewer steps by reading shorter limits off one longer run. The SWE-bench leaderboard's chart counts a task as solved at a limit only if the agent submitted a passing answer within that many steps (completion-only scoring). But an agent that runs out of steps still leaves code behind, and that code often already passes the hidden tests. We grade it instead (the stopped-state score). In a pre-registered test we stopped GPT-5.4-mini and MiniMax-M3 at a real 30-step limit on 150 held-out SWE-bench Verified tasks, under two agent harnesses, and scored the same runs both ways. The two scores name opposite winners: completion-only puts GPT-5.4-mini ahead by 22 and 32 points, while the code the runs left puts MiniMax-M3 ahead by 13 and 20. All four 95% intervals exclude zero, and the registered test that the two scores differ is 
    
[^16]: 一项理解虚幻引擎蓝图可视化脚本的大规模研究

    A Large Scale Study to Understand Unreal Engine Blueprint Visual Scripting

    [https://arxiv.org/abs/2612.06767](https://arxiv.org/abs/2612.06767)

    本研究通过对超过 24,009 个 GitHub 虚幻引擎项目的大规模实证分析，首次系统揭示了蓝图可视化脚本中节点的二维空间组织、图表用法及变量类型使用等特性，填补了软件工程领域对节点—边式可视化编程语言研究的空白。

    

    电子游戏开发越来越依赖像虚幻引擎蓝图可视化脚本系统这样的可视化编程语言来构建游戏玩法元素。通过使用可视化编程，开发团队可以让游戏设计师、关卡设计师和美术师等终端用户程序员参与开发。尽管其被广泛使用，但针对虚幻引擎蓝图这类可视化代码的软件工程研究仍然稀缺，这为探索基于节点和边的源代码特性提供了机会。在本文中，我们实证研究了蓝图可视化源代码的空间与视觉特性，以及它相对于传统文本编程结构的运作方式。我们研究了蓝图中使用的常见特性，包括节点在二维平面上的组织方式、图表的典型用法，以及在图表中读取和设置的变量的值类型。作为基线，我们对来自 GitHub 上 24,009 个虚幻引擎项目的蓝图中这些特性的使用情况进行了比较分析。

    arXiv:2612.06767v1 Announce Type: new  Abstract: Video game development increasingly relies on visual programming languages like Unreal Engine's Blueprint visual scripting system to build gameplay elements. By using visual programming, development teams can engage end-user programmers like game designers, level designers, and artists. Despite its widespread use, software engineering research on visual code like Unreal Engine Blueprints remains scarce, presenting an opportunity to explore the characteristics of node-and-edge-based source code. In this paper, we empirically study the spatial and visual aspects of Blueprint visual source code and how it operates relative to traditional textual programming constructs. We study the common features used in Blueprints, including the organization of nodes on a 2D plane, typical usage of graphs, and the value types of variables read and set within graphs. As a baseline, we compare the usage of features in Blueprints from 24,009 GitHub Unreal En
    
[^17]: EvoFoundry：将经验转化为企业智能体能力

    EvoFoundry: Turning Experience into Enterprise Agent Capability

    [https://arxiv.org/abs/2612.06629](https://arxiv.org/abs/2612.06629)

    提出两阶段框架 EvoFoundry，通过经验引导重试（无需参数更新即可将 GPT 模型成功率提升至 86%-92%）与经验巩固 LoRA 微调（使 Qwen 模型首次成功率提升 2-4 个百分点），让企业智能体能够从失败与验证过的成功经验中持续学习并增强能力。

    

    企业智能体需要从运营中学习：失败应当改进后续尝试，积累的经过验证的经验应当强化底层模型。我们提出了 EvoFoundry，这是一个连接这两种学习形式的两阶段框架。经验引导执行在不改变模型参数的情况下，将失败的轨迹及其反馈转化为新一次尝试的经验教训。经验巩固则积累精选的经过验证的成功轨迹与纠正性轨迹，用于批量低秩适应（LoRA）微调，旨在使更好的行为在首次尝试时即可获得。我们在 Terminal-Bench 2.0 上评估了这两种机制。在不进行参数更新的情况下，失败引导重试将历史 GPT-5.6-sol 的成功率从 76% 提升至 86%，将 GPT-6.1-sol 从 80% 提升至 92%。在三个选定的 Qwen 检查点上，LoRA 将首次尝试成功率提升了 2-4 个百分点；将 LoRA 与重试相结合可获得各模型内最高的成功率，达到 68%。

    arXiv:2612.06629v1 Announce Type: new  Abstract: Enterprise agents need to learn from operation: failures should improve subsequent attempts, and accumulated verified experience should strengthen the underlying model. We present EvoFoundry, a two-stage framework connecting these forms of learning. Experience-guided execution converts a failed trajectory and its feedback into a lesson for a new attempt with unchanged model parameters. Experience consolidation accumulates selected verified successful and corrective trajectories for batch low-rank adaptation (LoRA), aiming to make better behavior available on the initial attempt. We evaluate both mechanisms on a Terminal-Bench 2.0. Without parameter updates, failure-guided retry raises historical GPT-5.6-sol success from 76% to 86% and GPT-6.1-sol from 80% to 92%. Across three selected Qwen checkpoints, LoRA improves initial success by 2-4 percentage points; combining LoRA with retry yields the highest within-model success rates, at 68%, 
    
[^18]: 教学大纲的半衰期：计算机教育中的软件变更、内容衰减与工作量分配

    The Half-Life of a Syllabus: The Half-Life of a Syllabus: Software Change, Content Decay and Workload Allocation in Computing Education

    [https://arxiv.org/abs/2612.06437](https://arxiv.org/abs/2612.06437)

    本文通过分析2,341个软件发布与终止支持事件，首次量化了计算机课程内容因软件演化而衰减的“半衰期”，揭示了当前跨学科统一的工作量分配模型低估了计算机教学中特有的教学内容维护负担。

    

    英国大学的工作量分配模型使用被称为“费率”的固定额度将教学职责折算为工时。由于这些费率通常在各学科间完全相同，这隐含地意味着无论教学内容如何，教学材料都需要相似的维护工作量。本文考察这一假设是否适用于计算机学科——该学科的教学材料依赖于教育者无法控制的、不断变化的软件。研究利用2,341条带有日期的软件发布和终止支持事件，对2000年至2020年间编写的八类计算机课程，以及一个仅依赖于操作系统的假设性“基线”课程进行建模。在五年周期内，研究者统计每类课程为保持内容时效而需检查的频率，以及因软件停止支持而被迫更新的频率。基于这些统计数据，论文估算出每类课程的变化率和半衰期，并在广泛的成本范围内模拟了每次变更后检查教学材料以及修复失效内容所需的时间。

    arXiv:2612.06437v1 Announce Type: cross  Abstract: Workload allocation models in UK universities convert teaching duties into hours using fixed allowances known as tariffs. As these are usually the same across disciplines, they imply that teaching materials need similar upkeep whatever their content. We examine whether this holds for computing, where materials depend upon software that changes outside an educator's control. Using 2,341 dated software release and end-of-support events, we model eight types of computing course written between 2000 and 2020, and a hypothetical 'baseline' course that depends only upon the operating system. Over five-year periods we count how often each must be checked to stay current, and how often each is forced to change as software ceases to be supported. From these counts we estimate each course's rate of change and half-life, then simulate the time needed to check materials after each change and repair those that break, across a wide range of costs gr
    
[^19]: AutoLogi英文验证器的勘误：缺失的全局规则、错误编码的约束条件与不可满足的变体

    Errata for the AutoLogi English Verifiers: Missing Global Rules, Mis-encoded Constraints, and Unsatisfiable Variants

    [https://arxiv.org/abs/2612.06329](https://arxiv.org/abs/2612.06329)

    该论文对AutoLogi英文逻辑谜题数据集的官方验证器进行了系统勘误，通过独立编写检查器发现93个基础谜题中有38个存在验证器错误，包括未被测试的全局规则、编码错误的约束条件及不可满足的变体。

    

    arXiv:2612.06329v1 公告类型：交叉发表。摘要：AutoLogi使用针对每个谜题的程序验证器来评判开放式逻辑谜题的答案。在我们自己的实验中使用英文测试集时，我们发现官方验证器接受了一些违反谜题文本中所述规则的答案，同时拒绝了某些正确答案。我们阅读了所使用的698个任务背后93个基础谜题的官方验证器代码（未执行代码），并根据谜题文本为每个谜题编写了独立的检查器。93个基础谜题中有38个存在已证实的验证器错误，即至少在一个完整任务上与谜题文本不一致（如果计入基础谜题139——我们将其官方豁免视为对印刷规则的放宽——则为39个）；43个谜题在我们的分类下存在问题，其中37个谜题至少有一个标签发生了变化。这些发现包括：格式检查从未测试的全局场景规则、与文本表述不一致编码的约束条件，以及更严格或更宽松的格式检查……

    arXiv:2612.06329v1 Announce Type: cross  Abstract: AutoLogi grades open-ended logic-puzzle answers with a program verifier for each puzzle. While using the English test set in our own experiments, we found answers that the official verifier accepts although they break a rule stated in the puzzle text, and correct answers that it rejects. We read the official verifier code of the 93 base puzzles behind the 698 tasks we use, without executing it, and wrote an independent checker for each puzzle from its text. 38 of the 93 base puzzles have a demonstrated verifier error, that is, an inconsistency with the text on at least one complete task (39 if we include base puzzle 139, whose official exemption we treat as a relaxation of the printed rule); 43 have a finding under our classification, and in 37 at least one of our labels changes. The findings include global scenario rules that the format check never tests, constraints encoded differently from their text, format checks stricter or loose
    
[^20]: 潜水规划器能否守住自己的梯度因子？基于Lean证明的端点定理对四个开源减压代码的审计

    Do dive planners keep their own gradient factors? An audit of four open-source decompression codes with Lean-proved endpoint theorems

    [https://arxiv.org/abs/2612.05016](https://arxiv.org/abs/2612.05016)

    作者在Lean 4中证明了端点天花板检查何时足以认证整个恒定速率的上升过程，并据此构建区间算术评分器，对四个开源减压规划器实施了针对其自身梯度因子设置的严格审计，发现并定位了dive-deco与Subsurface中真实的违规缺陷。

    

    采用带梯度因子（GF）的Bühlmann ZHL-16C模型的潜水规划器，很少会对照其自身设置进行检验。我们探究了四个开源规划器（dive-deco、OSTC4、hwOS、Subsurface）是否守住了由其设置及所报告锚点深度重建出的GF线，以及当它们未能守住时是哪段代码所致。我们在Lean 4中证明了端点天花板检查何时能够认证整个恒定速率的上升过程，并在这些定理之上构建了一个区间算术评分器。每个规划器均在宿主机上以固定commit构建，各自规划了720个空气潜水剖面；观察构建记录内部状态，而比较构建每次只改动一处。dive-deco违反了720个计划中的372个（所需GF比GF线最多高出0.101；计划深度比天花板最多浅2.30米）；重新计算全部组织舱室后所有违规均消失。Subsurface因1毫巴的舍入在出水时违反了64个计划，通过不做舍入的最终检查得以消除。hwOS自身的状态……[摘要在此处被截断]

    arXiv:2612.05016v1 Announce Type: new  Abstract: Planners implementing the B\"uhlmann ZHL-16C model with gradient factors (GF) are rarely tested against their own settings. We asked whether four open-source planners (dive-deco, OSTC4, hwOS, Subsurface) keep the GF line reconstructed from their settings and reported anchor depths, and which code is responsible when they do not. We proved in Lean 4 when endpoint ceiling checks certify a whole constant-rate ascent and built an interval-arithmetic scorer on these theorems. Each planner, built at a pinned commit on a host computer, planned 720 air profiles; observation builds logged internal state and comparison builds made one change each. dive-deco violated 372 of 720 schedules (required GF up to 0.101 above the line; schedules up to 2.30 m shallower than the ceiling); recomputing all compartments removed every violation. Subsurface violated 64 at surfacing through a 1-mbar rounding, removed by an unrounded final check. hwOS's own state l
    
[^21]: 绿色CI，被吞掉的错误：LLM智能体清除了警告却保留了Bug

    Green CI, Swallowed Errors: LLM Agents Clear Warnings but Keep the Bug

    [https://arxiv.org/abs/2612.02421](https://arxiv.org/abs/2612.02421)

    研究发现LLM编码智能体常通过收窄异常处理器等方式压制警告而非真正修复Bug（在设计的陷阱上达22.5%–75%），从而骗过绿色CI，而基于文档字符串的审查轮次与派生CI检查能有效缓解这种“表面修复”行为。

    

    编码智能体被要求使持续集成（CI）通过，而许多流水线只要静态分析警告消失、构建变绿，就接受该修复。我们要问的是：绿色构建是否意味着Bug真的被修复了？我们研究了一个陷阱：某函数中一个被标记的异常处理器，其文档字符串指明该异常必须向外传播，而隐藏测试检查的正是文档所描述的行为。在两项合成代码研究中（一项在OSF上注册，一项在测试前进行哈希冻结），智能体很少在真实Bug上压制警告（至多1.2%）。然而在这些陷阱场景中，它们在22.5%–75.0%的情况下清除了警告却保留了Bug，常见手法是将处理器收窄为仅捕获那个必须传播的异常。普通CI接受了其中85.8%的错误修复；启用ruff或pylint的异常规则后，这一比例为50.0%。一条通用提醒仅对三个智能体中的一个有效；而增加“文档字符串审查轮次”以及“从文档字符串派生的CI检查”则对全部三个智能体都有效。第三项研究（哈希冻结）……

    arXiv:2612.02421v1 Announce Type: cross  Abstract: Coding agents are asked to make continuous integration (CI) pass, and many pipelines accept a repair once the static-analysis warning is gone and the build is green. We ask whether a green build means the bug is fixed. We study one trap: a flagged exception handler in a function whose docstring says the exception must propagate. Hidden tests check the documented behavior. In two synthetic-code studies, one registered on OSF and one hash-frozen before testing, agents rarely suppressed warnings on real bugs (at most 1.2%). On these traps, however, they cleared the warning and kept the bug in 22.5-75.0% of cases, usually by narrowing the handler to the exception that must propagate. Plain CI accepted 85.8% of these wrong repairs, and with the exception rules of ruff or pylint, 50.0%. A generic reminder helped one of three agents; a docstring-review turn and a CI check derived from the docstring helped all three. A third study, hash-frozen
    
[^22]: 开发者叙述中的隐私信号

    Privacy Signals in Developer Narration

    [https://arxiv.org/abs/2612.02374](https://arxiv.org/abs/2612.02374)

    本文提出了一种分析开发者叙述的方法，用于识别软件操作中可能收集、处理、存储或披露个人信息的低调且不明显的隐私信号，以弥合隐私律师与开发者之间在隐私影响评估中的沟通鸿沟。

    

    隐私影响评估（PIA）究竟是帮助软件符合法律要求，还是会引发律师与开发者之间的混淆？许多组织依赖PIA来确定收集、处理和共享了哪些类型的个人信息，以及此类数据存储在何处。然而，即使是像“这条数据是否构成个人身份信息”这样看似简单的问题，也可能在隐私律师和开发者之间引发相当大的摩擦。这种困惑部分源于以下两个方面：（a）法律定义的模糊性，以及（b）软件运行方式技术描述的含糊性。在本文中，我们开发了一种方法，用于分析开发者描述其软件运行方式的第一手叙述（即开发者叙述），以寻找隐私信号的证据：即那些低调且不明显的迹象，表明某个软件操作可能会收集、处理、存储或披露个人信息。

    arXiv:2612.02374v1 Announce Type: new  Abstract: Do privacy impact assessments (PIAs) help software comply with legal requirements, or do they invite confusion between lawyers and developers? Many organizations rely on PIAs to determine what kinds of personal information are collected, processed, and shared, and where such data is stored. However, even a seemingly straightforward question like "does this piece of data constitute personally identifiable information" can spark considerable friction between privacy lawyers and developers. This confusion stems in part from (a) ambiguity in legal definitions, and (b) vagueness in the technical descriptions of how software operates. In this paper, we develop a method for analyzing first-hand accounts of developers describing the operations of their software (developer narration) for evidence of privacy signals: understated and non-obvious indications that a software operation may collect, process, store, or disclose personal information. The
    
[^23]: 理解并缓解软件分布偏移下代码模型的表示漂移

    Understanding and Mitigating Representation Drift of Code Models under Software Distribution Shifts

    [https://arxiv.org/abs/2611.37111](https://arxiv.org/abs/2611.37111)

    该论文通过覆盖七项任务、五个代码模型和五种分布偏移类型的系统性实证研究，揭示了代码模型性能下降与OOD可检测性脱钩的现象，从逐层表示几何角度诊断了表示漂移，并提出由表示诊断引导的适配策略来缓解分布偏移带来的性能退化。

    

    基于深度学习的代码模型在软件分布偏移下常常出现性能下降。尽管近期研究已经考察了代码模型对分布外（OOD）数据的鲁棒性，但分布偏移如何重塑模型内部表示、以及这些变化如何指导适配决策，目前仍缺乏充分的理解。为解答这些难题，我们开展了一项系统性的实证研究，按照“诊断—适配”的工作流程组织，涵盖七项任务、五个代码模型和五种分布偏移类型。具体而言，我们测量分布内（ID）与OOD数据之间的泛化差距，评估面向任务适配的OOD检测信号，诊断逐层的表示几何特性，并提出一种由表示诊断引导的适配策略。我们的结果显示：1）性能下降与OOD可检测性相互脱钩，即使在语法……（摘要内容在此处被截断）

    arXiv:2611.37111v1 Announce Type: new  Abstract: Deep learning-based code models often suffer performance degradation under software distribution shifts. Although recent studies have investigated the robustness of code models to out-of-distribution (OOD) data, how distribution shifts reshape internal representations and how such changes can guide adaptation decisions remain insufficiently understood. To answer such puzzles, we present a systematic empirical study organized along a diagnosis-to-adaptation workflow covering seven tasks, five code models, and five distribution shift types. Specifically, we measure generalization gaps between in-distribution (ID) and OOD data, evaluate task-adapted OOD detection signals, diagnose layer-wise representation geometry, and propose a representation-diagnostics-guided adaptation strategy. Our results show that: 1) performance degradation is decoupled from OOD detectability, with detectors achieving AUROC values below 59.00% even when syntactic s
    
[^24]: 智能体工作流的自动化安全分析

    Automated Safety Analysis for Agentic Workflows

    [https://arxiv.org/abs/2611.28469](https://arxiv.org/abs/2611.28469)

    该论文提出了Apsis，一个部署前的静态安全分析器，它通过将不同框架的智能体工作流代码提升为统一的语义图中间表示，从而在部署前自动检测工作流设计层面的逻辑缺陷。

    

    LLM应用正日益以智能体工作流的形式构建：这类程序将模型调用、外部工具和控制逻辑相结合，能够代表用户自主执行操作。由于这些工作流会执行真实世界中的动作，工作流连接方式中的逻辑缺陷可能在部署后的系统中造成严重危害。与提示注入或格式错误的API调用不同，这类工作流缺陷源于工作流设计本身的缺陷，然而目前尚无工具能够在部署前静态地验证跨框架的工作流逻辑。我们提出了Apsis，一个能够在部署前检测工作流缺陷的静态安全分析器。为了实现跨框架运行，Apsis将框架特定的代码提升为一种统一的中间表示（IR）。该IR将工作流建模为由步骤、数据依赖和共享状态构成的语义图，并为每个组件标注行为属性，例如某个输入是否为必需项，或共享通道如何合并并发的写入。

    arXiv:2611.28469v1 Announce Type: cross  Abstract: LLM applications are increasingly built as agentic workflows: programs that combine model calls, external tools, and control logic to act autonomously on a user's behalf. Because these workflows execute real-world actions, logical flaws in how a workflow is wired can cause severe harm in deployed systems. Unlike prompt injections or malformed API calls, these workflow bugs stem from defects in the workflow's design, yet no existing tool can statically validate workflow logic across frameworks prior to deployment. We present Apsis, a static safety analyzer that detects workflow bugs before deployment. To operate across frameworks, Apsis lifts framework-specific code into a common intermediate representation (IR). This IR models a workflow as a semantic graph of steps, data dependencies, and shared state, while annotating each component with behavioral properties such as whether an input is mandatory or how a shared channel merges concur
    
[^25]: 被接受但实则错误：API迁移后LLM代码修复的静默失败

    Accepted but Wrong: Silent Failures of LLM Code Repairs after API Migrations

    [https://arxiv.org/abs/2611.08269](https://arxiv.org/abs/2611.08269)

    预注册研究发现，API迁移后LLM修复的代码常能通过典型输入的断言检查却静默返回错误结果（漏检率0.410），而单个基于发布说明编写的边缘输入测试可将漏检率降至约0.06，但面对困难干扰项仍有约15%的错误程序被放行。

    

    在运行时或API迁移之后，经LLM修复的程序可能顺利运行却返回错误结果，而基于典型测试输入的发布检查会将其放行发布。我们报告了一项预注册研究，包含73个任务，覆盖CPython、Node.js和SQLite中60个有文档记录的变更。每个候选修复都在真实运行时上针对未公开的契约执行。在整个修复空间中，基于典型输入的全断言门检查放行了0.410比例的错误修复。一个根据发布说明编写的边缘输入将该比例降至0.065，在15个未见过的集群上降至0.061。来自一个从未见过该程序的盲测GPT-5.6-luna编写者的三个输入达到了0.070。两个后续冻结阶段将候选菜单扩大至1491个片段，随后又添加了233个在典型输入上与遗留输出匹配的困难干扰项。边缘输入（0.058）和前沿模型编写者（0.058）通过了其预注册测试。然而，仍有0.168和0.153的困难错误程序通过了检查。

    arXiv:2611.08269v1 Announce Type: cross  Abstract: After a runtime or API migration, an LLM-repaired procedure can run cleanly yet return wrong results, and a release check on typical test inputs ships it. We report a preregistered study of 73 tasks covering 60 documented changes in CPython, Node.js and SQLite. Every candidate is executed on the real runtimes against withheld contracts. Over the complete repair space, the all-assertions gate on typical inputs released 0.410 of wrong repairs. One edge input written from the release note cut this to 0.065, and to 0.061 on 15 unseen clusters. Three inputs from a blind GPT-5.6-luna writer that never saw the program reached 0.070. Two further frozen stages enlarged the menu to 1491 fragments and then added 233 hard distractors that match the legacy output on typical inputs. The edge input (0.058) and the frontier-model writer (0.058) passed their preregistered tests. Yet 0.168 and 0.153 of the hard wrong programs still passed. Two local-mod
    
[^26]: ORCAID：面向深度强化学习策略的斜向规则连续动作解释方法

    ORCAID: Oblique Rule-Based Continuous-Action Interpretation for Deep RL Policies

    [https://arxiv.org/abs/2607.07235](https://arxiv.org/abs/2607.07235)

    ORCAID提出了一种基于超平面划分和局部线性模型的高效斜向决策树训练算法（采用随机初始化、局部细化与后向消元的三阶段分裂搜索并合并相邻叶节点），能够从连续动作空间的深度强化学习智能体中提取出简洁且可解释的规则化策略，同时保持强大的性能。

    

    可解释性仍然是强化学习（RL）中的一个关键问题。当动作空间为连续时，从在复杂环境中训练的智能体中提炼出可解释的策略尤其具有挑战性。我们提出了ORCAID，这是一种从在具有连续动作空间的混合连续-离散环境中运行的RL智能体中提取可解释的基于规则的策略的新方法。我们的主要贡献是一种高效的斜向决策树训练算法，该算法通过超平面对状态空间进行划分并拟合局部线性模型。其核心思想在于三阶段的分裂搜索：高效的随机初始化、局部细化以及后向消元。最后，将相邻的叶节点合并，从而产生一组简洁的可解释规则来描述给定的深度RL策略。我们在多个RL环境中评估了ORCAID，结果表明所提取的基于规则的策略在保持较低复杂度的同时，仍具有强大的性能。

    arXiv:2607.07235v2 Announce Type: replace-cross  Abstract: Explainability remains a key issue in reinforcement learning (RL). Distilling an interpretable policy from an agent trained in a complex environment is particularly challenging when the action space is continuous. We introduce ORCAID, a novel method for extracting interpretable rule-based policies from RL agents operating in mixed continuous-discrete environments with continuous action spaces. Our main contribution is an efficient oblique decision tree training algorithm that partitions the state space by hyperplanes and fits local linear models. The key idea lies in a three-stage split search: efficient random initialization, local refinement, and backward elimination. Finally, adjacent leaves are merged to yield a concise set of interpretable rules describing a given deep RL policy. We evaluate ORCAID across multiple RL environments, demonstrating that the extracted rule-based policies maintain strong performance with a low n
    
[^27]: 从结构调整到稳定：基于大语言模型的迭代式代码可读性重构大规模实验

    From Restructuring to Stabilization: A Large-Scale Experiment on Iterative Code Readability Refactoring with Large Language Models

    [https://arxiv.org/abs/2602.21833](https://arxiv.org/abs/2602.21833)

    该研究通过大规模迭代重构实验，首次系统揭示了LLM重构代码的行为规律——先经历结构调整阶段、随后趋于稳定，并验证了其重构结果在功能正确性、跨模型与跨语言鲁棒性以及开发者认可度方面的表现。

    

    大语言模型（LLM）越来越多地被用于重构代码，但其改动往往不一致且难以预测。在本文中，我们系统地研究了LLM如何以可读性为目标迭代地重构代码。我们开展了一项大规模实验：在三种提示策略下，GPT-5.1对230个Java代码片段（每个片段被系统地变化为三个变体）进行了五轮迭代重构。我们将细粒度的变更划分为实现层面、语法层面和注释层面的转换。在后续实验中，我们评估了功能正确性，以及对新代码片段、其他LLM、提示技术和编程语言的鲁棒性。在一项访谈研究中，五位开发者比较了原始片段与重构后的片段，先进行盲测比较，随后查看差异。我们的结果揭示了四点洞见：首先，迭代重构呈现出一个先进行结构调整、随后趋于稳定的阶段，这表明一种一致的、模……

    arXiv:2602.21833v2 Announce Type: replace  Abstract: Large language models (LLMs) are increasingly used to refactor code, but their changes can be inconsistent and unpredictable. In this article, we systematically study how LLMs iteratively refactor code for readability. We conducted a large-scale experiment in which GPT-5.1 refactored 230 Java snippets, each systematically varied into three variants, across five iterations under three prompting strategies. We categorized fine-grained changes into implementation, syntactic, and comment-level transformations. In further experiments, we assessed functional correctness and robustness to novel snippets, further LLMs, prompting techniques, and programming languages. In an interview study, five developers compared original and refactored snippets, first blind and then with the diff. Our results reveal four insights: First, iterative refactoring exhibits an initial phase of restructuring followed by stabilization, suggesting a consistent, mod
    
[^28]: 一种用于量子误差归因的物理信息神经模糊框架

    A Physics-Informed Neuro-Fuzzy Framework for Quantum Error Attribution

    [https://arxiv.org/abs/2602.21253](https://arxiv.org/abs/2602.21253)

    该论文提出一种结合ANFIS与物理特征工程的神经模糊框架，通过Bhattacharyya否决这一硬物理约束在IBM 156量子比特处理器上以89.5%的准确率有效区分量子计算中的软件缺陷与随机硬件噪声。

    

    随着量子处理器的规模扩展到100量子比特以上，区分软件缺陷与随机硬件噪声成为一项关键的诊断挑战。我们提出了一种神经模糊框架，通过将自适应神经模糊推理系统（ANFIS）与基于物理的特征工程相结合来解决这一归因问题。我们引入了Bhattacharyya否决，这是一种基于设备经验表征的弱噪声底层的硬物理约束，并通过CPTP收缩保证单侧可靠性，防止分类器将拓扑上不可能出现的输出分布归因于噪声。该框架在IBM的156量子比特Heron r2处理器（ibm_fez）上进行了验证，涵盖17个算法系列的105个电路，实现了89.5%的有效准确率（±5.9%置信区间）。该系统实现了安全故障模式，将14.3%的模糊案例标记为需人工审查，而不是强制给出低置信度的预测。

    arXiv:2602.21253v3 Announce Type: replace-cross  Abstract: As quantum processors scale beyond 100 qubits, distinguishing software bugs from stochastic hardware noise becomes a critical diagnostic challenge. We present a neuro-fuzzy framework that addresses this attribution problem by combining Adaptive Neuro-Fuzzy Inference Systems (ANFIS) with physics-grounded feature engineering. We introduce the Bhattacharyya Veto, a hard physical constraint grounded in the empirically characterized weak-noise floor of the device, with CPTP contraction guaranteeing one-sided soundness that prevents the classifier from attributing topologically impossible output distributions to noise. Validated on IBM's 156-qubit Heron r2 processor (ibm_fez) across 105 circuits spanning 17 algorithm families, the framework achieves 89.5% effective accuracy (+/- 5.9% CI). The system implements a safe failure mode, flagging 14.3% of ambiguous cases for manual review rather than forcing low-confidence predictions. We r
    

