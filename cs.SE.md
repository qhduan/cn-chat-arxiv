# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Unit Tests for Circuit Boards: Closing the Feedback Loop for AI Hardware Design](https://arxiv.org/abs/2612.27211) | PCBUnit利用数据手册和标准中已有的判定标准为电路板引入单元测试，通过框架独立评分防止AI智能体“自己判自己”，将元件限制违规的发现从数周后的成品板提前到设计阶段，检查元件数量达裸智能体的2.8倍。 |
| [^2] | [StatValidBench: Benchmarking Statistical Conclusion Support in Data Analysis Agents](https://arxiv.org/abs/2612.26972) | 该论文提出StatValidBench基准，通过72个仿真任务和20个公共数据任务直接检验数据分析智能体的结论是否真正由数据支撑，并提出的StatValidAgent工作流将六个模型的答案支持率从74.1%显著提升。 |
| [^3] | [Nobody Reads the Code Anymore. Time for Software Engineering!](https://arxiv.org/abs/2612.26924) | 该论文主张对商业和消费类软件应放弃人工守护代码的传统模式，转而按失败代价为剩余风险定价，并提出三种衡量需求债务的方法，以及一种由人类约定软件行为、AI智能体编写和审查代码的拉取请求替代方案。 |
| [^4] | [ACES: Specializing Query Engines with AI Agents under Assumption Contracts](https://arxiv.org/abs/2612.26905) | ACES是首个采用“假设即规范”范式的AI智能体系统，通过将用户允许的假设显式声明为机器可检查的特化契约，并结合精化验证与见证引导优化，防止查询引擎特化中的过度特化并缓解特化不足。 |
| [^5] | [When Skill Libraries Help Coding Agents: Lessons for Practice](https://arxiv.org/abs/2612.26833) | 提出了一种由路由、遵从性和范围三个条件构成的轻量级诊断方法，能在全面评估之前快速识别技能库对编程智能体的潜在局限，并通过54种设置进行了实证验证。 |
| [^6] | [Triptych: Benchmarking LLM Agents on RTL Bugs with Linked Root Causes, Assertions, and Stimuli](https://arxiv.org/abs/2612.26821) | Triptych是一个仓库级基准，为130个RTL缺陷标注了可在协同仿真中相互验证的三类关联参考（根因语句、检测断言与触发激励），从而将故障定位、断言编写和激励生成三项能力分开评估LLM智能体的RTL调试与验证水平。 |
| [^7] | [Ask2Solve: Teaching Coding Agents to Ask in Multi-Turn Conversations](https://arxiv.org/abs/2612.26814) | 本文提出Ask2Solve流水线，自动将软件工程任务转换为带验证测试的多轮对话并生成9,006个样本，用于微调920亿参数的openPangu混合专家模型，使编码代理学会在开发过程中主动提问以澄清需求。 |
| [^8] | [Remask to Repair: Efficient Test-Gated Edit-First Code Repair for Diffusion and Autoregressive Models](https://arxiv.org/abs/2612.26721) | RtR 提出了一种测试门控的“先编辑后重写”代码修复级联方法，利用掩码扩散语言模型自身的掩码重建定位可疑代码行并用自学习的填充器修复，在 HumanEvalFix 上以不到一半的前向计算量将修复率从 58.5% 提升到 69.7%。 |
| [^9] | [Building Better WebAssembly Decompilers with Large Language Models](https://arxiv.org/abs/2612.26703) | 该论文提出了一套 WebAssembly 反编译流水线：先用编码智能体扩展 Ghidra 的 Wasm 插件构建无需模型的确定性静态阶段，再在其上对比大语言模型的三种使用方式（单次优化、编译器反馈循环、测试反馈循环）以提升反编译质量。 |
| [^10] | [SciProgramBench: Can Coding Agents Rebuild Scientific Software from Scratch?](https://arxiv.org/abs/2612.26678) | 该论文提出 SciProgramBench 基准，要求编程智能体从空仓库和公开文档出发从零重建25个真实科学软件，并利用32,708个隐藏测试用例在无需 LLM 评判的情况下分别检验程序行为与科学正确性。 |
| [^11] | [The Calibration Forward Is Part of the Artifact: Build Nondeterminism and Calibration-Execution Sensitivity in Weight-Only LLM Quantization](https://arxiv.org/abs/2612.26652) | 仅权重量化的产物还取决于校准前向传播的执行方式：非确定性的 cuDNN 注意力内核使得重复构建的量化模型在困惑度几乎不变的情况下，长上下文检索性能出现 0.20 到 0.80 的巨大波动。 |
| [^12] | [Memorization Diagnostics for Code LLMs Should Be Architecture and Scale Aware](https://arxiv.org/abs/2612.26569) | 该论文的核心贡献是证明代码大语言模型的记忆化诊断结果依赖于模型架构与规模：现有输入侧扰动与生成侧探针在不同模型上的有效性不一致，且新增I/O契约导致的pass@1下降并非可靠的记忆化信号，因为性能下降可能源于难以满足契约而非记忆。 |
| [^13] | [Spot, Spell, Score: Rule-Aligned Fine-Grained Figure Skating Assessment](https://arxiv.org/abs/2612.26562) | 该论文提出一种规则对齐的花样滑冰评估框架，通过检测每个技术动作、在205个规则类别中精确命名、从官方分值表查询基础分并单独评估完成质量，以替代传统的端到端回归直接预测总分的方式。 |
| [^14] | [Formally Verifying Signal's Security at the Machine-Code Level](https://arxiv.org/abs/2612.26424) | 本研究提出AlphaProof Code框架，通过人类与AI智能体协作编写规范和证明，首次在编译后的机器代码层面形式化验证了Signal协议参考实现libsignal的关键安全属性，证明规模达约400万行Lean代码。 |
| [^15] | [Agent-written tapeless adjoints: a rule-constrained writer-reviewer procedure for hand-style reverse-mode automatic differentiation in C++ and CUDA](https://arxiv.org/abs/2612.26419) | 该论文提出了一种由规则约束的“编写者-审阅者”双智能体流程，可在C++和CUDA中自动生成手写风格的无记录带反向模式伴随程序，并通过独立验证框架在264次运行中成功为所有测试目标获得经验证的伴随程序。 |
| [^16] | [Graph-Based Representation and Similarity Matching of C Programs with ACSL Specifications](https://arxiv.org/abs/2612.26414) | 本文提出了一种将带ACSL注解的C程序转换为融合抽象语法树结构与SentenceTransformer语义嵌入的带类型属性图的流水线，为验证工件的可扩展重用奠定了图表示基础。 |
| [^17] | [ESBMC v8.7: Choosing a Type Encoding per Value for Bounded Model Checking of Python (Competition Contribution)](https://arxiv.org/abs/2612.26325) | ESBMC-Python 通过为每个值动态选择类型编码方式（代码复制、类型化数组或运行时类型标签）解决了 Python 动态类型与位级精确编码之间的不匹配问题，首次参赛即获得 2364 分且零误报。 |
| [^18] | [Testing the Isabelle Ecosystem: An Empirical Study](https://arxiv.org/abs/2612.26284) | 本研究对Isabelle定理证明器生态系统进行了系统性实证测试，通过覆盖5个组件交互点的11条测试流水线发现了26个异常，其中11个问题在报告给开发者后得到修复。 |
| [^19] | [SoK: A Claim-Level Evidence Map of LLM-Assisted Vulnerability Discovery and Its Transfer Limits](https://arxiv.org/abs/2612.26154) | 该论文对LLM辅助漏洞发现领域的32个构建模块进行了声明级证据系统化整理，构建了记录每条声明来源与比较条件的“证据账本”，并指出在短时限、请求限制和共享算力的受限场景下尚无经过评估的系统可验证迁移效果。 |
| [^20] | [Resource-Compatible Elision of Speculative Value Construction for Semantic JSON Decoding](https://arxiv.org/abs/2612.26115) | 该论文提出一种方法，通过安全地跳过临时的投机性值构建及其撤销工作来加速语义JSON解码中的候选词元检查，在保持约束决策和资源限制行为不变的前提下实现2.34-3.76倍加速。 |
| [^21] | [Rechecking Root-Cause Analysis Benchmark Comparisons Without Reruns](https://arxiv.org/abs/2612.26092) | 该论文提出“证明携带式”根因分析基准评估框架，通过版本化契约与可检验证书，无需重新运行方法即可复核基准数据修补后的比较结论是否依然成立。 |
| [^22] | [Ask Me Anything: Towards Designing an Effective Code Chat Agent with Heterogeneous Information Sources](https://arxiv.org/abs/2612.26015) | 该论文开发了企业内部问答智能体 Code Chat，通过对 300 个开发者查询的实证研究，发现 82-89% 的查询归属于三大类别，从而为基于异构信息源的高效代码问答智能体设计提供了实证指导。 |
| [^23] | [ModCue: Model-Based Failure Attribution for LLM-Based Multi-Agent Systems](https://arxiv.org/abs/2612.26013) | ModCue通过单次LLM调用提取智能体-动作-状态三元组，并利用离散时间马尔可夫链定位LLM多智能体系统中最早决定性错误的责任智能体（WHO）及其出错步骤（WHEN），无需重复查询、真实答案或微调。 |
| [^24] | [Software Engineering 3.0: A Specification-Driven Agentic Engineering Paradigm](https://arxiv.org/abs/2612.25996) | 该论文提出软件工程3.0（SE 3.0）范式，主张以规范为工程基础、由智能体执行委托任务、人类保留决策权与问责权，并通过规范工程、测试工程和质量工程三大学科来保障工程输入质量、执行控制与输出可靠性。 |
| [^25] | [How Do Issue Reports Generate Demand for Developer Effort in Open Source?: A Case Study](https://arxiv.org/abs/2612.25987) | 该研究结合对维护者和问题报告者的访谈及GitHub数据挖掘，揭示了开源项目中问题报告产生维护者工作量需求的因素，并提出了一组可自动区分问题来源的信号，以帮助维护者更有效地确定工作优先级。 |
| [^26] | [Scaling Commonsense Test Oracles: Automatically Mining Testing Commonsense from Mobile App Bug Reports](https://arxiv.org/abs/2612.25981) | 该论文提出 AutoTestSense，通过从移动应用缺陷报告中自动提取实例级常识规则，并借助 LLM 进行泛化与整合，实现可复用测试常识的大规模自动挖掘，从而解决移动应用测试中可靠测试预言机稀缺、人工构建成本高的问题。 |
| [^27] | [Codar-Bio-Bench: Evaluating Autonomous Agents on Open-Ended Bioinformatics Studies with Evidence-Grounded Multimodal Scoring](https://arxiv.org/abs/2612.25928) | Codar-Bio-Bench 是一个包含 20 项开放式生物信息学研究任务的基准，通过多模态评审器核查智能体的报告、图表与证据引用，实现了无需唯一参考答案的基于证据的自主智能体评估，并揭示了不同智能体与模型间约 34.6 分的性能差距。 |
| [^28] | [PLC-TGV: Detecting PLC Logic Bombs with Trigger-Guided Test Generation and Symbolic Verification](https://arxiv.org/abs/2612.25903) | PLC-TGV通过从安全需求变量反向追踪依赖关系生成触发器引导的多扫描周期测试用例来高效发现PLC逻辑炸弹的隐藏触发器，并结合独立重放确认与符号验证为检测结果提供充分证据。 |
| [^29] | [AsmScout: Learning What to Inspect in Assembly Code under an Evidence Budget](https://arxiv.org/abs/2612.25829) | 本文提出 AsmScout，通过在轨迹监督之上叠加强化学习，训练模型在证据预算约束下自适应地决定检查汇编代码的哪些部分、并随证据到来动态修订计划后再作答，从而显著提升二进制代码检索与预算化推理的性能。 |
| [^30] | [Claimed Fixed, Merged, but Verified? The Verification Gap in Security Review of Agent-Authored Pull Requests](https://arxiv.org/abs/2612.25697) | 该研究对74个AI代理创作的安全修复拉取请求中的120条审查关注点进行分析，发现在55次修复声明中合并后的代码仅能验证其中15次真正解决了安全问题，揭示了AI生成代码安全审查中普遍存在“声称修复”与“实际验证”之间的巨大鸿沟。 |
| [^31] | [What does it cost an AI reviewer to find a bug?](https://arxiv.org/abs/2612.25690) | 在评论数量受限的实际场景下，提高推理努力并不能让 AI 代码审查者发现更多 bug，反而显著增加了每个 bug 的发现成本，低推理努力的小模型性价比更高。 |
| [^32] | [Solving Tasks or Building Spaghetti Repositories? SpaghettiCodeBench: Benchmarking Repository Maintainability Beyond Task Completion](https://arxiv.org/abs/2612.25624) | 提出 SpaghettiCodeBench 两阶段基准测试，将从零构建代码库与独立维护任务解耦，通过维护成功率（Future Pass@20）和 token 成本（Token Tax）衡量下游可维护性，发现各模型构建的代码库可维护性显著低于干净的参考代码库。 |
| [^33] | [Analogical Reasoning Between Concept Lattices for Safety-Critical Knowledge Transfer](https://arxiv.org/abs/2612.25564) | 该论文提出一种利用大语言模型将自然语言标准解析为编码精化关系的概念格，并通过融合语义与结构相似性的新颖评分算法在格间映射相似子区域，从而实现安全关键领域间知识迁移的类比推理方法。 |
| [^34] | [LockStep: Detecting Low-Rate Backdoor Poisoning in Code Models from Training Dynamics](https://arxiv.org/abs/2612.25530) | LockStep利用人为植入的触发器-目标关联导致投毒样本与干净样本在训练动态上表现出可区分差异这一洞察，实现了对神经代码模型中低速率后门投毒样本的检测。 |
| [^35] | [Precheck: Promoting Assertions to Contracts in Java](https://arxiv.org/abs/2612.25520) | Precheck 是一个静态分析工具，能够检测 Java 代码中方法入口处的前置断言，并自动将其提升为正式的接口契约（以 Maven 插件形式集成到构建流程中）。 |
| [^36] | [Ban, Restrict, or Permit? How AI Contribution Policies Shape Open-Source Workflows and Contributor Engagement](https://arxiv.org/abs/2612.25469) | 通过对102个采用AI贡献政策的仓库与102个匹配对照仓库进行双重差分分析，研究发现禁止、限制或允许等AI贡献政策在采用后并未显著改变开源项目的开发工作流程与贡献者参与度。 |
| [^37] | [Learning Latent Specifications from Structural Peers](https://arxiv.org/abs/2612.25449) | 该论文提出一种神经符号方法，基于“代码库中结构相似的实现共享不变量”这一假设，通过协调多个证据来源来推断未文档化的潜在规约，从而弥补代码库规约缺失、提升软件功能正确性验证的完整性。 |
| [^38] | [Testing Agent Updates Against Saved Checkpoints: Detecting and Repairing Misassigned Results](https://arxiv.org/abs/2612.25364) | 论文发现智能体更新即使通过全新启动测试，在中断工作流恢复时仍会将已保存的研究结果错误关联到请求，并提出通过暴露并校验子检查点中存储的研究主题、按主题组装结果再分配调用者标识符的修复方法，在全部30个测试场景中恢复了正确关联。 |
| [^39] | [Defining Software Development Pipeline Code Attacks](https://arxiv.org/abs/2612.25355) | 本文首次定义了软件开发流水线代码攻击这一概念，提出了相应的威胁模型，并通过分析多起知名攻击案例阐释了该威胁。 |
| [^40] | [Red-Teaming the Grader: Mutation-Validated Constraint Checking for Tool-Agent Benchmarks](https://arxiv.org/abs/2612.25276) | 论文提出一种变异验证式审计方法，通过对参考轨迹进行五种修改来检验基准评分器是否会“漏检”，在800场景的非线性视频编辑基准中发现527个候选漏检位置，并据此新增检查项或修正参考轨迹，从而提升工具智能体评测结果的可信度。 |
| [^41] | [Soft Skills in the AI-Driven Software development and design](https://arxiv.org/abs/2612.25273) | 该论文通过对1,425篇文献的系统分析提出，在生成式AI时代软技能对软件工程师的重要性显著上升，其中批判性思维等验证与共创能力的升值速度最快，是区分高效工程师与可替代工具操作者的关键。 |
| [^42] | [Talking in Code: A Systematic Review of Human-LLM Conversation in Writing and Reviewing Code](https://arxiv.org/abs/2612.25272) | 本文系统综述了181篇关于开发者与大语言模型在代码编写和审查中交流的研究，提出了四套可复用的结构化框架，包括对话解剖模型和涵盖意图形成、解释、共同基础、控制与信任四类故障的十五种对话失败分类法。 |
| [^43] | [Legate: Trust-Boundary Conformance Testing for AI-Integrated Software](https://arxiv.org/abs/2612.25269) | Legate提出了一种专家驱动的测试框架，通过将AI集成系统重构为信任边界图，并将OWASP和NIST等政策标准转化为可机器验证的谓词，实现对AI集成软件从单次模型调用到自主智能体的自动化政策合规评估。 |
| [^44] | [Waking a Harness-Invoked Agent: A Blocking Receive in a Child Process and the Token Cost of Polling Instead](https://arxiv.org/abs/2612.25264) | 本文提出以子进程中一个阻塞式接收的小型 C 程序作为唤醒原语，使由 Harness 调用的语言模型智能体在等待消息期间零开销、收到消息即退出并触发调用，从而避免模型轮询日志时每次激活都按整个上下文计费的巨大 Token 开销。 |
| [^45] | [Think harder, not hotter? Temperature and reasoning effort in LLM unit test generation](https://arxiv.org/abs/2612.25263) | 该论文通过对107个真实bug生成41,730个测试的大规模实验发现，在LLM单元测试生成中温度参数影响甚微，而提高推理努力级别的收益更为显著——最高推理级别可将历史bug检测能力提升1.8至4.2倍，并在多数模型上同时改善全部六项测试质量指标。 |
| [^46] | [Zero: Programming Long-Horizon Mathematical Research Across Agents and Tools](https://arxiv.org/abs/2612.25223) | ZERO 提出了一个将长期数学研究表示为可执行工作流的新框架，由元智能体构建修订、在多智能体与数学工具间执行，成功证明了开放离散装箱实例的最优性并推进了几乎着色等问题的最先进水平。 |
| [^47] | [PDF Looker Pro: an open-source annotating PDF reader and document editor](https://arxiv.org/abs/2612.25222) | 本文介绍了开源桌面 PDF 阅读器与编辑器 PDF Looker Pro，其 PDF 层用 TypeScript 从零编写、仅依赖 pdf.js 渲染引擎，并总结了实现直接写入 PDF 的注释与编辑功能时必须遵守的三个关键不变量。 |
| [^48] | [A Self-Improving Rubric-Generation Agent for Machine Learning Paper Reproduction](https://arxiv.org/abs/2612.25198) | 该论文提出了一种无需人工设计提示词、能够从经验中自我改进的评分标准生成智能体，通过在固定模型权重下由编辑器迭代修订共享生成策略，并经综合目标的验证门控筛选，自动化生成用于评估机器学习论文复现的层次化评分标准。 |
| [^49] | [Software Engineering in the Age of Delegation](https://arxiv.org/abs/2612.25195) | 论文提出将工程重新定义为“在承担后果责任的同时对重大系统实施知情控制”，并据此重新设计本科软件工程课程，把教学重点从亲手编码实现转向工程决策判断与对AI编程智能体委托工作的管理。 |
| [^50] | [AI Defenders: Large Language Model Opponents for Practising Mutation Testing in Code Defenders](https://arxiv.org/abs/2612.25184) | 该研究将大型语言模型作为攻击者和防御者集成到变异测试游戏 Code Defenders 中，对照实验表明 LLM 防御者的覆盖率和变异得分优于学生，LLM 攻击者与学生表现相当，从而为软件测试学习提供了可靠且均衡的 AI 对手。 |
| [^51] | [Closed-Loop Observability and Reasoning for Layout Optimization in Enterprise Web Journeys](https://arxiv.org/abs/2612.25175) | Coral系统将零代码浏览器遥测与LLM驱动的分析相结合，无需应用团队进行代码插桩即可观测企业数字旅程中的用户摩擦点，并自动生成保持品牌一致性的UI优化建议，使重新设计页面的综合评分比基线高出5.38%。 |
| [^52] | [Let's Get Them All: Towards More Inclusive Marketing of Software Engineering Education](https://arxiv.org/abs/2612.25165) | 本研究揭示了芬兰软件工程教育项目如何通过强调平等、可及性和灵活学习路径的包容性营销策略来吸引女性及代表性不足群体，且教职人员自发开展的营销活动能有效补充官方招生宣传。 |
| [^53] | [CLI-First: What an Agent Knows About an Interface Matters More Than Its Protocol](https://arxiv.org/abs/2612.25155) | 本文提出“CLI优先”开发理念——功能必须通过产品命令行界面验证才算完成，并通过704次实验证明智能体对接口的认知程度比采用何种协议（CLI还是MCP）对任务成本的影响更大。 |
| [^54] | [Deep Monkey Studio: An AI-Native Platform for Programmable 3D Worlds](https://arxiv.org/abs/2612.25151) | 本文提出了Deep Monkey Studio这一AI原生平台，通过融合模块化引擎、可编程场景与工具驱动的智能体，并借助执行契约、工具网关和持久化检查点等机制，使AI智能体能够在可执行、可反馈的环境中持续构建和运营3D世界。 |
| [^55] | [Preprint Open AIRun: A Production Framework for Failure-Driven MCP Tool Evolution](https://arxiv.org/abs/2612.21382) | AIRun 是一个服务 eBay 消息基础设施的生产级 MCP 服务器，基于六个月运营经验提炼出“插桩—观察—诊断—修复—验证”的可复用故障驱动工程闭环，以针对 LLM 智能体调用工具时的特有失败模式持续演进 MCP 工具设计。 |
| [^56] | [Beyond the Verdict: Strengthening LLM Code Judges with Specification-Driven Evidence](https://arxiv.org/abs/2612.21269) | 提出了一种无需训练的TopDown方法（TDM），通过让规范预测智能体与代码追踪智能体在不接触对方答案的条件下进行双向反馈和可靠性加权的差异分析，利用规范驱动的证据增强LLM代码评审者识别细微功能缺陷的能力。 |
| [^57] | [Is Safe Really Safe? Detecting Unsound Encapsulation of Unsafe Function Calls in Rust Library Crates](https://arxiv.org/abs/2612.19207) | 本文提出全自动工具 ruKLEE，利用大语言模型从文档注释中提取安全契约，并通过字段依赖引导的组合符号执行，自动检测 Rust 库 crate 中不健全的 unsafe 函数调用封装，从而发现隐藏在安全 Rust 代码背后的内存错误风险。 |
| [^58] | [A Resource Calculus for Degree Regulations](https://arxiv.org/abs/2612.08776) | 该论文提出了一个形式化的学位规定演算，将学分视为可消耗资源、将成就视为只读属性，用基于足迹的分离合取排除重复计数，并证明了记录扩展下的满足性保持和课程细化的可靠性等性质。 |
| [^59] | [Don't Over-Engineer It: AI Coding Agents Write Too Much Code, and a Short Prompt Reduces It](https://arxiv.org/abs/2612.04613) | 该论文首次将AI编程代理的“过度工程化”现象形式化，提出过度工程化评分（OES）指标体系，发现这一现象在SWE-bench Verified上普遍存在且与更低的问题解决率相关，并证明仅需一段简短的系统提示词约束即可有效减少代理生成的不必要代码。 |
| [^60] | [SoK: Failure Modes in Common Criteria Product Evaluation - A Taxonomy and Design-for-Evaluability Guidance](https://arxiv.org/abs/2610.10644) | 本文从评估者的操作视角出发，对通用准则（CC）产品评估中反复出现的跨厂商失效模式进行了系统化梳理，构建了失效模式分类法，并提供了面向可评估性的设计指南。 |
| [^61] | [Fault-Class-Matched Test Oracles for Output-Invisible Quantum Transpiler Regressions](https://arxiv.org/abs/2609.24230) | 约28%的Qiskit转译器缺陷修复会破坏布局元数据、全局相位或运行间可复现性而输出仍正确，对传统输出等价性测试预言不可见；本文提出故障类别匹配、布局感知、按位宽分层的预言机家族（布局/置换契约检查器与蜕变关系MR-1、全局相位跟踪器、确定性运行器），以检测这类“输出不可见”回归。 |
| [^62] | [What Output-Equivalence Oracles Miss: An Empirical Study of Equivalence-Invisible Bug Fixes in Quantum Transpilers (Qiskit, tket, Cirq)](https://arxiv.org/abs/2609.13839) | 该论文通过实证研究发现，约28%的量子转译器缺陷修复无法被传统的输出等价性预言机捕获，因为这类预言机仅验证语义映射，而忽略了电路布局、置换、相位记录及固定种子运行的确定性等关键属性。 |
| [^63] | [From Collaboration to Regulation: Characterizing Governance Practice in Three Deep Learning Open Source Communities](https://arxiv.org/abs/2607.19022) | 该研究基于IAD框架对PyTorch、TensorFlow和Paddle三个深度学习开源社区的109份文档和1700余次提交进行混合方法分析，识别出18个治理规则主题，并揭示了操作性规则早于结构性规则出现且修订更频繁的演化规律，为开源项目治理实践提供了实证指导。 |
| [^64] | [SmartHomeSecure: Automated Detection and Repair of Smart Home Configuration Errors Using Large Language Models](https://arxiv.org/abs/2607.06748) | 该论文提出SmartHomeSecure原型系统，通过结合轻量级程序分析与约束引导的大语言模型生成技术，实现对智能家居（Home Assistant）YAML配置文件中语法与语义错误的自动检测和修复。 |
| [^65] | [Large Language Models for Multi-Lingual Equivalent Mutant Detection: An Extended Empirical Study](https://arxiv.org/abs/2607.00511) | 本文首个针对大语言模型在多语言（Java与C）等价变异体检测上的全面实证研究，利用3,302个Java和1,088个C变异体对进行基准评估，验证了LLM克服传统纯代码分析和机器学习方法局限的潜力。 |
| [^66] | [GraphInstruct: A Progressive Benchmark for Diagnosing Capability Gaps in LLM Graph Generation](https://arxiv.org/abs/2605.09997) | 提出了GraphInstruct基准，通过将大语言模型图生成任务按六个复杂性级别和五个评估维度进行分层，从而精确诊断模型在不同结构复杂性下的能力短板。 |
| [^67] | [Architectural Anti-Patterns in a Student-Developed Microservice System: An Observational Case Study](https://arxiv.org/abs/2602.07147) | 该研究通过观察性案例研究，以架构反模式为分析视角，对216名硕士生开发的微服务系统进行考察，在58种反模式类型中识别出23种，主要集中在团队组织、安全性和服务交互方面，为软件架构教育提供了基于制品的诊断方法。 |
| [^68] | [An Empirical Study of Foundation Models for Variability-Induced Compilation Errors in Configurable C Code](https://arxiv.org/abs/2601.16755) | 该研究首次实证评估了基础模型检测可配置C代码中变异性诱导编译错误的能力，发现GPT-OSS-20B能以84.7%的精确率识别受影响配置并成功修复72.4%的错误片段，但其覆盖率高度依赖于报告方式（存在条件覆盖99.4%，显式枚举仅覆盖29.5%）。 |
| [^69] | [Evaluating Large Language Models for Multilingual Vulnerability Detection at Dual Granularities](https://arxiv.org/abs/2506.07503) | 该论文利用超过30,000个真实漏洞修复补丁，首次在函数级和行级双重粒度上系统评估了最先进的PLM和LLM在七种编程语言多语言漏洞检测中的表现，填补了现有研究仅关注特定语言和函数级检测的空白。 |

# 详细

[^1]: 电路板的单元测试：闭合AI硬件设计的反馈回路

    Unit Tests for Circuit Boards: Closing the Feedback Loop for AI Hardware Design

    [https://arxiv.org/abs/2612.27211](https://arxiv.org/abs/2612.27211)

    PCBUnit利用数据手册和标准中已有的判定标准为电路板引入单元测试，通过框架独立评分防止AI智能体“自己判自己”，将元件限制违规的发现从数周后的成品板提前到设计阶段，检查元件数量达裸智能体的2.8倍。

    

    AI智能体能够设计电路板，但它们没有单元测试来检查自己的修改。设计规则检查（DRC）仅涵盖制造商的几何规则，而不涵盖每个元件数据手册中的限制，因此对这些限制的违规往往要到数周后实际电路板制造出来时才会显现。我们提出了PCBUnit，一个为电路板提供单元测试的测试框架。我们的关键观察是：测试判定标准早已写在数据手册和行业标准之中。该框架为每个元件按物理类别分配一个单元格，由智能体填入失效模式及其引用的限制值，且每个仿真读数都带有误差带。仿真无法判定的问题则转化为安全的台架实验步骤。智能体负责编写每个仿真，但误差带的计算和对读数的评分由框架完成，因此智能体无法给自己的测试评分。在15块开源电路板上，PCBUnit检查的元件数量是使用相同仿真器和数据手册的裸智能体的2.8倍，并且它引用的每个限制值都出自其引用的页面。

    arXiv:2612.27211v1 Announce Type: new  Abstract: AI agents can design circuit boards, but they have no unit tests to check their own edits. Design-rule checks cover only the fabricator's geometry rules, not the limits in each part's datasheet, so violations of those limits surface weeks later on a built board. We present PCBUnit, a harness that gives circuit boards unit tests. Our key observation is that the test oracle is already written in datasheets and standards. The harness gives each part a cell per physics category, an agent fills in the failure modes and their quoted limits, and each simulated reading carries an error band. What simulation cannot decide becomes safe bench steps. The agent writes each simulation, but the harness computes the error band and grades the reading, so the agent cannot grade its own test. On 15 open-source boards, PCBUnit checked 2.8 times as many parts as a bare agent given the same simulators and datasheets, quoted every limit from the page it cited 
    
[^2]: StatValidBench：数据智能体统计结论支持能力的基准测试

    StatValidBench: Benchmarking Statistical Conclusion Support in Data Analysis Agents

    [https://arxiv.org/abs/2612.26972](https://arxiv.org/abs/2612.26972)

    该论文提出StatValidBench基准，通过72个仿真任务和20个公共数据任务直接检验数据分析智能体的结论是否真正由数据支撑，并提出的StatValidAgent工作流将六个模型的答案支持率从74.1%显著提升。

    

    数据分析智能体通常以能否执行代码或完成指定工作流来评估。然而，操作上的成功并不能保证最终的统计结论是在所述研究条件下从数据中合理得出的。我们引入StatValidBench来直接评估这一“情境到结论”的链条。该基准包含72个跨六种统计设置的可控仿真任务（其答案由预先指定的可执行分析重新计算得出），以及20个公共数据任务（其答案由统计专家依据完整任务和可复现的分析记录予以确认）。为应对这一链条问题，StatValidAgent采用了一种具备设计意识、会使用工具的工作流：它重建统计目标、执行分析、记录与决策相关的证据，并在最终定稿前验证证据与答案之间的关联。在仿真任务中对六个模型的实验中，StatValidAgent将答案支持率从320/432（74.1%）显著提升。

    arXiv:2612.26972v1 Announce Type: new  Abstract: Data-analysis agents are often evaluated by whether they execute code or complete a requested workflow. Operational success, however, does not guarantee that the final statistical conclusion follows from the data under the stated study conditions. We introduce StatValidBench to evaluate this context-to-conclusion chain directly. The benchmark pairs 72 controlled simulation tasks across six statistical settings - with answer keys recomputed from prespecified executable analyses - with 20 public-data tasks whose keys are confirmed by statistical experts from complete task and reproducible analysis records. To address this chain, StatValidAgent uses a design-aware, tool-using workflow that reconstructs the statistical target, executes an analysis, records decision-relevant evidence, and verifies the evidence-to-answer link before finalization. Across six models on the simulation tasks, StatValidAgent raises answer support from 320/432 (74.1
    
[^3]: 没有人再读代码了。是时候回归软件工程了！

    Nobody Reads the Code Anymore. Time for Software Engineering!

    [https://arxiv.org/abs/2612.26924](https://arxiv.org/abs/2612.26924)

    该论文主张对商业和消费类软件应放弃人工守护代码的传统模式，转而按失败代价为剩余风险定价，并提出三种衡量需求债务的方法，以及一种由人类约定软件行为、AI智能体编写和审查代码的拉取请求替代方案。

    

    没有人再读代码了，或者很快就没有人会读了。AI智能体编写代码，其他智能体审查代码，并且在越来越多的团队中，代码在没有人工阅读变更差异（diff）的情况下就直接发布上线。研究者和从业者对此的回应是调整代码审查、治理和质量控制流程，以确保每项变更都有人掌控。我们主张，对于商业软件和消费者软件，是时候放手了：停止守护代码，转而像企业为大多数其他风险定价那样，为剩余风险定价。一项变更需要多少检查，应当取决于其失败会带来多大的损失。如果我们放手，人工代码审查将失去意义；既然由智能体来阅读代码，技术债务需要被重新审视，而需求债务将成为人们能够管理的债务。我们提出了三种衡量需求债务的方法。我们还描述了一种替代拉取请求（pull request）的方案：人们就软件应该做什么达成一致，而由智能体负责编写和审查代码。软件工程……（原文截断）

    arXiv:2612.26924v1 Announce Type: cross  Abstract: Nobody reads the code anymore, or soon nobody will. AI agents write it, other agents review it, and in a growing number of teams it ships without a person reading the diff. Researchers and practitioners respond by adapting code review, governance, and quality control so that a person stays in control of every change. We argue that, for business and consumer software, it is time to let go: stop guarding the code and price the remaining risk, as businesses price most other risks. How much checking a change needs should then depend on what its failure would cost. If we let go, human code review loses its point, technical debt needs a second look now that agents do the reading, and requirements debt becomes the one that people can manage. We propose three ways to measure requirements debt. We also describe an alternative to pull requests, where people agree on what the software should do and agents write and review the code. Software engin
    
[^4]: ACES：在假设契约约束下利用AI智能体实现查询引擎特化

    ACES: Specializing Query Engines with AI Agents under Assumption Contracts

    [https://arxiv.org/abs/2612.26905](https://arxiv.org/abs/2612.26905)

    ACES是首个采用“假设即规范”范式的AI智能体系统，通过将用户允许的假设显式声明为机器可检查的特化契约，并结合精化验证与见证引导优化，防止查询引擎特化中的过度特化并缓解特化不足。

    

    LLM编码智能体使得无需高成本的人工工程即可生成针对工作负载特化的快速查询引擎成为现实。然而，现有方法将假设隐式化，并盲目信任智能体自行决定这些假设，导致过度特化而危及正确性，或特化不足而错失优化机会。我们提出ACES，这是首个通过“假设即规范”范式来解决该问题的智能体系统，该范式将用户允许的假设显式地声明为特化契约的一部分。为支持这一范式，我们设计了一个抽象关系假设模型，将数据属性表达为机器可检查的谓词，使ACES能够结合基于精化的验证与见证引导的优化，从而防止过度特化并缓解特化不足。在五个前沿LLM上的TPC-H测试中，ACES生成的引擎能够正确利用67.9%–85.8%的假设，而基线方法至多只能……

    arXiv:2612.26905v1 Announce Type: cross  Abstract: LLM coding agents have made it practical to generate fast workload-specialized query engines without high-cost manual engineering. Yet existing approaches leave assumptions implicit and blindly trust the agent to decide them, leading to over-specialization that risks correctness and under-specialization that misses optimizations. We introduce ACES, the first agent system to address this problem through an assumptions as specification paradigm that states user-permitted assumptions explicitly as part of a specialization contract. To support this paradigm, we design an abstract relational assumption model that expresses data properties as machine-checkable predicates, enabling ACES to combine refinement-based verification and witness-guided optimization to prevent over-specialization and mitigate under-specialization. On TPC-H across five frontier LLMs, ACES generates engines that correctly exploit 67.9%-85.8% of assumptions versus at mo
    
[^5]: 技能库何时能帮助编程智能体：面向实践的经验教训

    When Skill Libraries Help Coding Agents: Lessons for Practice

    [https://arxiv.org/abs/2612.26833](https://arxiv.org/abs/2612.26833)

    提出了一种由路由、遵从性和范围三个条件构成的轻量级诊断方法，能在全面评估之前快速识别技能库对编程智能体的潜在局限，并通过54种设置进行了实证验证。

    

    编程智能体越来越多地使用技能库来进行调试、测试和验证，但选择或开发一个有效的技能库仍然很困难。技能库的流行程度和已发表的基准测试结果并不能证明它是否能为团队的编程智能体带来收益，而全面的评估又需要大量的工作。我们提出了一种三条件诊断方法，可以在进行更广泛评估之前识别潜在的局限性：路由检查相关技能是否能够传递到智能体，遵从性检查智能体是否遵循规定的工作流程，范围检查验证是否覆盖了任务需求。我们在一个轻量级的Python工具中实现了该方法，以支持技能库的采用和新技能的开发。我们通过54种设置对这一方法进行了研究，涵盖三个技能库、三个模型、两个智能体框架和三个基准测试。尽管技能库会显著改变智能体的行为，但只有九种设置……（摘要原文在此处截断）

    arXiv:2612.26833v1 Announce Type: new  Abstract: Coding agents increasingly use skill libraries for debugging, testing, and verification, but choosing or developing an effective library remains difficult. Popularity and published benchmark results do not establish whether a library will benefit a team's coding agents, while comprehensive evaluations require substantial effort. We propose a three-condition diagnostic approach for identifying potential limitations before broader evaluation. Routing examines whether relevant skills reach the agent, adherence examines whether the agent follows the prescribed workflow, and scope examines whether verification covers task requirements. We implement the approach in a lightweight Python tool to support library adoption and new skill development. We investigate the approach through 54 settings across three libraries, three models, two agent harnesses, and three benchmarks. Although libraries substantially change agent behavior, only nine setting
    
[^6]: Triptych：基于关联的根因、断言与激励对LLM智能体进行RTL缺陷基准测试

    Triptych: Benchmarking LLM Agents on RTL Bugs with Linked Root Causes, Assertions, and Stimuli

    [https://arxiv.org/abs/2612.26821](https://arxiv.org/abs/2612.26821)

    Triptych是一个仓库级基准，为130个RTL缺陷标注了可在协同仿真中相互验证的三类关联参考（根因语句、检测断言与触发激励），从而将故障定位、断言编写和激励生成三项能力分开评估LLM智能体的RTL调试与验证水平。

    

    将LLM智能体应用于RTL调试与验证，需要诊断哪些推理步骤成功、哪些失败。然而，现有基准通常仅针对每个缺陷评估单一的端到端结果（如补丁通过率），从而掩盖了失败究竟源于故障定位、不变式规范还是测试生成。我们提出了Triptych，一个仓库级基准，它为130个RTL缺陷中的每一个标注了三个相互关联的参考：根因语句、可检测违例的断言，以及正/负激励。这三个参考在协同仿真中相互验证，且每一个都对该缺陷上的一项独立任务进行评分。在这些任务中，智能体必须定位缺陷、编写能够检测该缺陷的断言，并生成可触发该缺陷的激励。此外，针对包含这些缺陷的六个处理器与SoC设计所开展的设计理解探针测试，则衡量了智能体对RTL的理解程度。总之，Triptych……

    arXiv:2612.26821v1 Announce Type: cross  Abstract: Deploying LLM agents for RTL debugging and verification requires diagnosing which reasoning steps succeed and which fail. However, existing benchmarks typically evaluate a single end-to-end outcome per bug, such as patch pass rate, obscuring whether failures stem from fault localization, invariant specification, or test generation. We introduce Triptych, a repository-level benchmark that annotates each of 130 RTL bugs with three linked references, namely its root-cause statements, a violation-detecting assertion, and positive/negative stimuli. The three references validate one another in co-simulation, and each of them scores a separate task on the bug. In these tasks, the agent must localize the bug, write an assertion that detects it, and generate a stimulus that triggers it. In addition, design-comprehension probes on the six processor and SoC designs that contain the bugs show how well agents comprehend the RTL. In total, Triptych 
    
[^7]: Ask2Solve：教编码代理在多轮对话中学会提问

    Ask2Solve: Teaching Coding Agents to Ask in Multi-Turn Conversations

    [https://arxiv.org/abs/2612.26814](https://arxiv.org/abs/2612.26814)

    本文提出Ask2Solve流水线，自动将软件工程任务转换为带验证测试的多轮对话并生成9,006个样本，用于微调920亿参数的openPangu混合专家模型，使编码代理学会在开发过程中主动提问以澄清需求。

    

    编码代理越来越多地参与软件工程（SWE）任务，这类任务的需求是在与用户的对话中逐步形成的。然而，大多数训练数据都预先提供了完整的需求，几乎没有关于何时应请求澄清的示例。现有的交互式基准测试暴露了这一差距，但这种方法无法扩展用于训练。我们提出了Ask2Solve，这是一个流水线，它通过将原始需求转移给模拟用户，同时保留原有的验证测试，自动将SWE任务转换为经过验证的多轮对话。我们利用该流水线从三个现有的SWE数据集中生成了9,006个经过验证的对话。我们在这些对话上微调了一个920亿参数的openPangu混合专家模型，教会它在开发过程中何时寻求澄清和反馈。基于Ask2Solve对话的训练改变了代理在交互式和独立环境中进行软件开发的方式。

    arXiv:2612.26814v1 Announce Type: new  Abstract: Coding agents increasingly work on software engineering (SWE) tasks where requirements emerge through conversations with users. Yet most training data provide complete requirements upfront, offering few examples of when to ask for clarification. Existing interactive benchmarks expose this gap but the approach cannot scale for training. We present Ask2Solve, a pipeline that automatically converts SWE tasks into verified multi-turn conversations by moving the original requirement to a simulated user while preserving the original verification tests. We used the pipeline to generate 9,006 verified conversations from three existing SWE datasets. We fine-tuned a 92B-parameter openPangu mixture of experts (MoE) model on these conversations to teach it when to seek clarification and feedback during development. Training on Ask2Solve conversations changed how the agent approached software development in both interactive and independent settings. 
    
[^8]: Remask to Repair：面向扩散与自回归模型的高效测试门控“先编辑后重写”代码修复方法

    Remask to Repair: Efficient Test-Gated Edit-First Code Repair for Diffusion and Autoregressive Models

    [https://arxiv.org/abs/2612.26721](https://arxiv.org/abs/2612.26721)

    RtR 提出了一种测试门控的“先编辑后重写”代码修复级联方法，利用掩码扩散语言模型自身的掩码重建定位可疑代码行并用自学习的填充器修复，在 HumanEvalFix 上以不到一半的前向计算量将修复率从 58.5% 提升到 69.7%。

    

    代码修复既可以编辑可疑的代码行，也可以重写整个函数。我们提出了 Remask to Repair（RtR），一种基于测试门控的修复算子级联方法：它优先编辑最可疑的代码行，只有当没有任何编辑能通过可见测试时才进行重写。一项精确的分解分析揭示了该方法何时优于重写：即在同一批 bug 上，被接受的编辑比重写更经常是正确的时候。该策略天然适配掩码扩散语言模型（DLM），在其中定位、编辑和书写代码是同一个掩码预测操作。我们利用 DLM 自身的掩码重建来定位可疑代码行，并用一个从其自身正确程序中的 bug 学习而来的、不受长度限制的填充器来填充这些行——这是一种无需人工修复标注的自我改进步骤。在 HumanEvalFix（隐藏测试）上，使用 LLaDA 代码模型的 RtR 以 9.9 次顺序前向传播修复了 69.7% 的 bug（三个填充器随机种子的平均值），而测试门控重写方法仅达到 58.5% 的修复率且需要 22.2 次前向传播，RtR 是最佳的 DLM 代码修复方法。

    arXiv:2612.26721v1 Announce Type: cross  Abstract: Code repair can edit suspicious lines or rewrite the whole function. We introduce Remask to Repair (RtR), a test-gated cascade over repair operators: it edits the most suspicious lines first and rewrites only when no edit passes the visible tests. An exact decomposition shows when this beats rewriting: when accepted edits are more often right than the rewrite on the same bugs. The policy is native to masked diffusion language models (DLMs), where locating, editing and writing code are one masked-prediction operation. We locate suspicious lines by the DLM's own masked reconstruction and fill them with a length-free filler learned from bugs in its own correct programs, a self-improvement step that needs no human repairs. On HumanEvalFix (hidden tests), RtR repairs 69.7% of bugs at 9.9 sequential forwards with a LLaDA code model (mean of three filler seeds), against 58.5% at 22.2 for test-gated rewriting, and is the best DLM repair method
    
[^9]: 利用大语言模型构建更好的 WebAssembly 反编译器

    Building Better WebAssembly Decompilers with Large Language Models

    [https://arxiv.org/abs/2612.26703](https://arxiv.org/abs/2612.26703)

    该论文提出了一套 WebAssembly 反编译流水线：先用编码智能体扩展 Ghidra 的 Wasm 插件构建无需模型的确定性静态阶段，再在其上对比大语言模型的三种使用方式（单次优化、编译器反馈循环、测试反馈循环）以提升反编译质量。

    

    WebAssembly 正在浏览器之外得到日益广泛的应用，但用于反编译和理解它的工具——进而用于识别恶意或有漏洞的模块——仍远不如针对原生代码的工具成熟。近期研究探索了将大语言模型（LLM）用于反编译任务，因为它们可以从上下文中推断变量名和类型等信息，但也容易产生幻觉（hallucinations）。在这项工作中，我们研究了大语言模型如何通过在流水线的不同阶段发挥作用来促进 WebAssembly 反编译。首先，我们使用编码智能体扩展了 Ghidra 的 WebAssembly 插件，并开发了一个将其输出转换为标准 C 代码的工具，从而获得一个无需任何模型即可运行的确定性静态阶段。在该静态阶段之上，我们比较了大语言模型的三种使用方式：单次优化（single refinement pass）、带编译器反馈的循环以及带测试反馈的循环。我们在 1,131 个 C 函数上对它们进行了评估……

    arXiv:2612.26703v1 Announce Type: cross  Abstract: WebAssembly is becoming widely used beyond the browser, but the tools available to decompile and understand it, and therefore to recognize malicious or vulnerable modules, remain far less mature than those for native code. Recent work has explored the use of Large Language Models (LLMs) for decompilation tasks, as they can infer information such as variable names and types from context, yet they are also prone to hallucinations. In this work, we study how LLMs can contribute to WebAssembly decompilation by employing them in different stages of our pipeline. First, we use a coding agent to extend Ghidra's WebAssembly plugin and develop a tool that converts its output into standard C, obtaining a deterministic static stage that runs without any model. On top of the static stage, we compare three uses of an LLM: a single refinement pass, a loop with compiler feedback, and a loop with test feedback. We evaluate them on 1,131 C functions, e
    
[^10]: SciProgramBench：编程智能体能否从零重建科学软件？

    SciProgramBench: Can Coding Agents Rebuild Scientific Software from Scratch?

    [https://arxiv.org/abs/2612.26678](https://arxiv.org/abs/2612.26678)

    该论文提出 SciProgramBench 基准，要求编程智能体从空仓库和公开文档出发从零重建25个真实科学软件，并利用32,708个隐藏测试用例在无需 LLM 评判的情况下分别检验程序行为与科学正确性。

    

    arXiv:2612.26678v1 公告类型：cross。摘要：科学研究建立在软件之上，而编程智能体正开始编写这类软件。现有基准测试要么仅评估孤立的功能、脚本或补丁，要么要求生成完整程序却只检查代码能否构建、运行并匹配其接口。对于科学软件而言，这并不足够，因为一个程序可能能够运行，却返回看似合理但实际上错误的科学数值。我们提出 SciProgramBench，在该基准中，智能体需要从六个领域中重建25个真实科学产品之一，这些产品形式包括命令行工具、Python 库或桌面 GUI 应用程序。每次运行都从一个空仓库和公开文档开始，并可选择以仅执行方式访问原始软件。原始发布版本作为可执行的参考标准，因此 32,708 个覆盖 1,886 项能力的隐藏测试用例可以在无需 LLM 评判的情况下，分别评估程序行为与科学正确性。其中 4,825 个用例依据独立的真值来检验科学正确性。跨15个模型的评估（原文在此处截断）……

    arXiv:2612.26678v1 Announce Type: cross  Abstract: Scientific research rests on software, and coding agents are beginning to write it. Existing benchmarks test isolated functions, scripts, or patches, or they ask for whole programs and check only that the code builds, runs, and matches its interface. For scientific software this is not enough, because a program can run and still return plausible but wrong scientific values. We introduce SciProgramBench, in which an agent rebuilds one of 25 real scientific products from six domains, each a command-line tool, a Python library, or a desktop GUI application. Each run starts from an empty repository and the public documentation, with optional execute-only access to the original. The original release serves as an executable reference, so 32,708 hidden cases over 1,886 capabilities grade program behavior and scientific correctness separately without an LLM judge. Of these cases, 4,825 check science against independent truth. Across 15 models 
    
[^11]: 校准前向传播是量化产物的一部分：仅权重大语言模型量化中的构建不确定性与校准执行敏感性

    The Calibration Forward Is Part of the Artifact: Build Nondeterminism and Calibration-Execution Sensitivity in Weight-Only LLM Quantization

    [https://arxiv.org/abs/2612.26652](https://arxiv.org/abs/2612.26652)

    仅权重量化的产物还取决于校准前向传播的执行方式：非确定性的 cuDNN 注意力内核使得重复构建的量化模型在困惑度几乎不变的情况下，长上下文检索性能出现 0.20 到 0.80 的巨大波动。

    

    仅权重的训练后量化（PTQ）通常被视为从基础模型、校准数据和超参数到量化检查点的确定性映射。我们证明量化产物还取决于其校准前向传播的执行方式。在默认 PyTorch SDPA 调度下对 Llama-3.1-8B-Instruct 应用 GPTQ W4A16 时，长度不一的校准样本会选择 cuDNN 注意力内核，其输出在不同进程间无法逐位复现。两次构建在 224 个打包张量中的 221 个上存在差异；六次固定顺序的重建在 130K 单针检索任务上的得分介于 0.20 到 0.80 之间（A4/A5 分别为 0.78 与 0.20，精确 McNemar 检验 p=4.18e-7），而 32 文档困惑度（PPL）的变化幅度仅为 0.012（3.527-3.539；BF16 为 3.409）。同样的分歧也出现在一个非密码类的 130K 变量追踪任务上（n=100；A4 为 3.56/5 对 A5 的 1.15/5，p=1.4e-6），而确定性配对则产生 100/100 完全相同的输出。逐位可复现性并不能消除执行敏感性：配对……

    arXiv:2612.26652v1 Announce Type: new  Abstract: Weight-only post-training quantization (PTQ) is usually treated as a deterministic map from base model, calibration data, and hyperparameters to a quantized checkpoint. We show that the artifact is also a function of how its calibration forward pass executes. On Llama-3.1-8B-Instruct with GPTQ W4A16 under the default PyTorch SDPA dispatch, heterogeneous-length calibration samples select cuDNN attention kernels whose outputs are not bitwise reproducible across processes. Two builds differ in 221 of 224 packed tensors; six fixed-order rebuilds span .20-.80 on 130K single-needle retrieval (A4/A5 .78 vs .20, exact McNemar p=4.18e-7), while 32-document PPL spans only 0.012 (3.527-3.539; BF16 3.409). The same divergence appears on a non-passcode 130K variable-tracking task (n=100; A4 3.56/5 vs A5 1.15/5, p=1.4e-6), while deterministic pairs produce 100/100 identical outputs. Bitwise reproducibility does not remove execution sensitivity: paired
    
[^12]: 代码大语言模型的记忆化诊断应具备架构与规模感知能力

    Memorization Diagnostics for Code LLMs Should Be Architecture and Scale Aware

    [https://arxiv.org/abs/2612.26569](https://arxiv.org/abs/2612.26569)

    该论文的核心贡献是证明代码大语言模型的记忆化诊断结果依赖于模型架构与规模：现有输入侧扰动与生成侧探针在不同模型上的有效性不一致，且新增I/O契约导致的pass@1下降并非可靠的记忆化信号，因为性能下降可能源于难以满足契约而非记忆。

    

    arXiv:2612.26569v1 公告类型：cross 摘要：代码大语言模型究竟是凭借真正的理解还是通过记忆训练样本来解决编程问题，这仍然是一个悬而未决的问题。现有的诊断方法从两个方向切入这一问题：输入侧的提示扰动与生成侧的似然探针。我们在不同的模型家族和规模上，对输入侧的同义词模糊测试和生成侧的CoDeC方法进行了评估，发现这些探针的有效性并不一致。随后，我们采用可逆的输入/输出（I/O）变换，在保持核心任务不变的前提下，同时在输入端和输出端添加契约要求，从而检验添加契约后pass@1的下降是否为记忆化的可靠信号。运行时操作码（opcode）分析以及对失败模式的检查表明，即使核心计算保持相似，性能也可能下降，其中一些失败源于难以满足新增的契约要求。我们的研究结果表明，pass@1的下降可以作为……（原文摘要在此处截断）

    arXiv:2612.26569v1 Announce Type: cross  Abstract: Whether code LLMs solve programming problems through genuine understanding or by memorizing training examples remains an open question. Existing diagnostics approach this problem from two directions, input-side prompt perturbations and generation-side likelihood probes. We evaluate synonym fuzzing on the input side and CoDeC on the generation side across model families and scales. We find that the effectiveness of these probes is inconsistent. We then use invertible I/O transformations to keep the core task fixed while adding contract requirements on both the input and output sides. This lets us examine whether a drop in pass@1 under the added contract is a reliable signal of memorization. Runtime opcode analysis and inspection of failure modes show that performance can drop even when the core computation remains similar. Some failures arise from difficulties in meeting the added contract. Our findings show that a pass@1 drop can serve
    
[^13]: 识别、命名、评分：规则对齐的细粒度花样滑冰评估

    Spot, Spell, Score: Rule-Aligned Fine-Grained Figure Skating Assessment

    [https://arxiv.org/abs/2612.26562](https://arxiv.org/abs/2612.26562)

    该论文提出一种规则对齐的花样滑冰评估框架，通过检测每个技术动作、在205个规则类别中精确命名、从官方分值表查询基础分并单独评估完成质量，以替代传统的端到端回归直接预测总分的方式。

    

    自动花样滑冰评估目前主要由端到端回归方法主导，即模型观看整套节目后在单一步骤中直接预测最终得分。而官方评分方式则不同：技术动作分（TES）是逐个动作累计而成的，每个动作的确切身份决定了规则手册中固定的基础分值，只有完成质量才留给裁判主观评判。因此，直接回归方法将本应通过查询获得的数值与本应评估的质量纠缠在了一起。我们提出了一种规则对齐的框架来恢复这一评分结构：该框架检测每个技术动作，在205个规则定义的类别中准确拼写出其名称，从官方分值表中检索对应的基础分值而非进行预测，并单独对完成质量进行评分。精确命名每个动作面临两个挑战，一个是时间层面的，一个是结构层面的：决定性的证据（例如单次旋转）可能比时间分辨率更短暂……

    arXiv:2612.26562v1 Announce Type: cross  Abstract: Automatic figure skating assessment is dominated by end-to-end regression, where a model watches an entire program and predicts its final score in a single step. Official judging works differently: the technical element score (TES) is assembled element by element, the exact identity of each element determines a base value fixed by the rulebook, and only execution quality is left to judgment. Direct regression therefore entangles a value that should be looked up with a quality that should be assessed. We present a rule-aligned framework that restores this structure: it spots each element, spells its exact name among 205 rule-defined categories, retrieves the corresponding base value from the official table rather than predicting it, and scores execution separately. Naming each element exactly poses two challenges, one temporal and one structural: the decisive evidence, such as a single rotation, can be briefer than the temporal resoluti
    
[^14]: 在机器代码层面形式化验证Signal的安全性

    Formally Verifying Signal's Security at the Machine-Code Level

    [https://arxiv.org/abs/2612.26424](https://arxiv.org/abs/2612.26424)

    本研究提出AlphaProof Code框架，通过人类与AI智能体协作编写规范和证明，首次在编译后的机器代码层面形式化验证了Signal协议参考实现libsignal的关键安全属性，证明规模达约400万行Lean代码。

    

    形式化验证是一种保障软件正确性的方法，即通过数学方式证明程序满足逻辑规范。尽管该方法能提供严格的保证，但历史上一直难以扩展到真实世界的软件。本研究展示了基于AI的数学推理方面的进展能够帮助克服这一障碍。我们提出了AlphaProof Code，这是一个人类与AI智能体协作的框架：人类与AI在Lean证明助手中共同编写数学规范，而自主智能体则撰写机器验证的证明。我们使用AlphaProof Code验证了libsignal（Signal消息传递协议的参考实现）编译后机器代码的关键安全属性。这些证明包含约400万行Lean代码，建立在约15,000行经人工审核的Signal专用规范之上，并辅以一个可复用的15,000行Arm机器代码语义形式化。这些是首批……（摘要在此处截断）

    arXiv:2612.26424v1 Announce Type: new  Abstract: Formal verification is an approach to software correctness in which one mathematically proves that a program satisfies a logical specification. While the method provides rigorous guarantees, it has historically been difficult to scale to real-world software. Here we show that advances in AI-based mathematical reasoning can help overcome this barrier. We introduce AlphaProof Code, a framework in which humans and AI agents collaborate on writing mathematical specifications in the Lean proof assistant, and autonomous agents write machine-checked proofs. We used AlphaProof Code to verify key security properties of the compiled machine code of libsignal, the reference implementation of the Signal messaging protocol. The proofs comprise about 4.0 million lines of Lean and rest on about 15,000 lines of human-vetted, Signal-specific specifications, alongside a reusable 15,000-line formalization of Arm machine-code semantics. These are the first 
    
[^15]: 智能体编写的无记录带伴随程序：一种规则约束下的“编写者-审阅者”流程，用于在C++和CUDA中实现手写风格的反向模式自动微分

    Agent-written tapeless adjoints: a rule-constrained writer-reviewer procedure for hand-style reverse-mode automatic differentiation in C++ and CUDA

    [https://arxiv.org/abs/2612.26419](https://arxiv.org/abs/2612.26419)

    该论文提出了一种由规则约束的“编写者-审阅者”双智能体流程，可在C++和CUDA中自动生成手写风格的无记录带反向模式伴随程序，并通过独立验证框架在264次运行中成功为所有测试目标获得经验证的伴随程序。

    

    反向模式自动微分是优化、逆问题以及基于梯度的推断的核心。手写伴随程序能够对执行时间、内存使用和并行执行进行控制，但其构建、验证和维护需要专业人员的精力投入。我们提出了智能体编写的无记录带伴随程序方法，用于自动化源代码级别的伴随程序构建与维护。一个仅含头文件的C++20/CUDA库在前向与反向赋值之间共享表达式文本。九条构建规则管理反转操作、控制流、中间存储和执行语义。相互独立的“编写者”与“审阅者”智能体分别负责构建和检查伴随程序，并由一个独立的验证框架评估正确性。在涵盖GradBench问题、五个经典数值内核以及开源行星内部建模代码MAGRATHEA中十二个函数的共264次研究运行中，每个目标最终都获得了经过验证的伴随程序。

    arXiv:2612.26419v1 Announce Type: cross  Abstract: Reverse-mode automatic differentiation is central to optimisation, inverse problems and gradient-based inference. Handwritten adjoints offer control over execution time, memory use and parallel execution but require specialist effort to construct, verify and maintain. We present agent-written tapeless adjoints for automating source-level adjoint construction and maintenance. A header-only C++20/CUDA library shares expression text between forward and reverse assignments. Nine construction rules govern reversal, control flow, intermediate storage and execution semantics. Separate writer and reviewer agents construct and inspect adjoints, with an independent verification harness assessing correctness.   Across 264 study runs covering GradBench problems, five classical numerical kernels and twelve functions from MAGRATHEA, an open-source planetary-interior modelling code, every target ultimately received a verified adjoint. No full-procedu
    
[^16]: 基于图的带ACSL规范的C程序表示与相似度匹配

    Graph-Based Representation and Similarity Matching of C Programs with ACSL Specifications

    [https://arxiv.org/abs/2612.26414](https://arxiv.org/abs/2612.26414)

    本文提出了一种将带ACSL注解的C程序转换为融合抽象语法树结构与SentenceTransformer语义嵌入的带类型属性图的流水线，为验证工件的可扩展重用奠定了图表示基础。

    

    重用验证工件需要识别程序及其规范之间的结构和语义相似性。在本文中，我们专注于图构建作为实现这一目标的基础步骤。我们提出了一种将命令式程序及其注解转换为带类型的属性图的流水线。我们的实验涵盖包含带ACSL注解的C程序的数据集。该流水线将抽象语法树解析与源自SentenceTransformer模型的语义嵌入相结合，从而能够生成同时捕获结构关系和语义上下文的图表示。我们的结果表明，可以在不同语言和注解风格之间构建一致的图表示。这项工作为未来在语义增强和近似图匹配方面实现可扩展的验证工件重用提供了实践基础。

    arXiv:2612.26414v1 Announce Type: cross  Abstract: Reusing verification artifacts requires identifying structural and semantic similarities across programs and their specifications. In this paper, we focus on graph construction as a foundational step toward this goal. We present a pipeline that converts imperative programs and their annotations into typed, attributed graphs. Our experiments cover dataset including C with ACSL annotations. The pipeline integrates abstract syntax tree parsing with semantic embeddings derived from SentenceTransformer model. This enables the generation of graph representations that capture both structural relationships and semantic context. Our results show that consistent graph representations can be constructed across different languages and annotation styles. This work provides a practical basis for future steps in semantic enrichment and approximate graph matching for scalable verification artifact reuse.
    
[^17]: ESBMC v8.7：面向 Python 有界模型检验的逐值类型编码选择（竞赛贡献）

    ESBMC v8.7: Choosing a Type Encoding per Value for Bounded Model Checking of Python (Competition Contribution)

    [https://arxiv.org/abs/2612.26325](https://arxiv.org/abs/2612.26325)

    ESBMC-Python 通过为每个值动态选择类型编码方式（代码复制、类型化数组或运行时类型标签）解决了 Python 动态类型与位级精确编码之间的不匹配问题，首次参赛即获得 2364 分且零误报。

    

    ESBMC-Python 通过将 Python 程序翻译为软件模型检验器 ESBMC 的 GOTO 语言来验证 Python 程序。其核心难点在于 Python 的一个名称可以持有不同类型的值，而位级精确编码只能为每个变量赋予一种类型。因此，ESBMC-Python 为每个值选择其在公式中的表示方式：在安全的情况下，它会复制代码使每个副本具有固定类型；被静态证明只包含整数的列表会被转换为类型化数组；只有在两者都不适用时才保留运行时类型标签，而对带标签值的不受支持操作则转化为一个仅在执行路径真正到达时才会失败的检查。所有报告的程序违规都必须先通过在 CPython 中进行具体执行、或使用无界整数重新求解来确认。在首次参加 Python 类别的竞赛中，ESBMC-Python 获得 2364 分且没有任何错误结果，在总体类别中位列四个验证器中的第三名。

    arXiv:2612.26325v1 Announce Type: new  Abstract: ESBMC-Python verifies Python programs by translating them into the GOTO language of the software model checker ESBMC. The central difficulty is that a Python name can hold values of different types, while a bit-precise encoding gives each variable one type. ESBMC-Python therefore chooses, for each value, how it is represented in the formulae. Where it is safe, it duplicates code so that each copy has fixed types, and a list statically proved to hold only integers becomes a typed array. A runtime type tag remains only where neither applies, and an unsupported operation on a tagged value becomes a check that fails only on paths that reach it. A reported violation must first be confirmed by concrete execution in CPython or by re-solving with unbounded integers. In its first participation in the Python category, ESBMC-Python scored 2364 points with no incorrect results, ranking third of four verifiers in the overall category.
    
[^18]: 测试Isabelle生态系统：一项实证研究

    Testing the Isabelle Ecosystem: An Empirical Study

    [https://arxiv.org/abs/2612.26284](https://arxiv.org/abs/2612.26284)

    本研究对Isabelle定理证明器生态系统进行了系统性实证测试，通过覆盖5个组件交互点的11条测试流水线发现了26个异常，其中11个问题在报告给开发者后得到修复。

    

    我们对广泛使用的证明助手——Isabelle定理证明器及其组件的测试方法进行了研究。我们的方法论将Isabelle系统分解为若干子系统，每个子系统以两个组件之间的交互为中心。我们研究了5个交互点：1. 处于可信核心中的内核高阶合一器；2. Sledgehammer与外部证明器之间的接口；3. Isabelle/jEdit与PIDE层；4. ARM64平台上的Poly/ML编译器前端与运行时；5. 作为x86-64上独立组件的Poly/ML词法分析器。我们针对这5个交互点研究了11条测试流水线，并报告了每条流水线的统计数据：所发现的问题、测试指标（如覆盖率）以及软件工程指标（如从报告到补丁被接受的时间）。我们共发现了26个不同的异常，并向开发者报告了其中22个问题：12个被确认为有效，11个在收到我们的报告后得到修复。此外，我们还开发了……（原文在此处截断）

    arXiv:2612.26284v1 Announce Type: new  Abstract: We present a study of testing approaches for the Isabelle theorem prover, a widely used proof assistant, and its components. Our methodology decomposes the Isabelle system into subsystems, each centred on the interaction between two components. We investigate 5 interaction points: 1. the kernel's higher-order unifier, which is in the trusted core, 2. Sledgehammer's interface to external provers, 3. Isabelle/jEdit and the PIDE layer, 4. the Poly/ML compiler frontend and runtime on ARM64, and 5. the lexer of Poly/ML, as a standalone component on x86-64. We have investigated 11 testing pipelines for the 5 interaction points. We report statistics per pipeline: findings, testing metrics such as coverage, and software engineering metrics such as the time from report to patch acceptance.   We uncovered 26 distinct anomalies. We reported 22 findings to developers: 12 were confirmed and 11 were fixed in response to our reports. Further, we develo
    
[^19]: SoK：LLM辅助漏洞发现的声明级证据图谱及其迁移极限

    SoK: A Claim-Level Evidence Map of LLM-Assisted Vulnerability Discovery and Its Transfer Limits

    [https://arxiv.org/abs/2612.26154](https://arxiv.org/abs/2612.26154)

    该论文对LLM辅助漏洞发现领域的32个构建模块进行了声明级证据系统化整理，构建了记录每条声明来源与比较条件的“证据账本”，并指出在短时限、请求限制和共享算力的受限场景下尚无经过评估的系统可验证迁移效果。

    

    关于LLM辅助漏洞发现，哪些已报告的结果能够确立某个组件的效果？哪些结果能够迁移到受限场景中——即每个目标仅有几小时时间、共享CPU资源池、以及带有速率限制的远程模型访问？我们发现，没有任何经过评估的系统能够同时满足该受限场景下短时限、请求限制和共享算力的组合条件。在保持脚手架固定不变的选定比较中，结果显示开放权重模型能够产出漏洞发现成果，但其相对性能因模型、任务和端点（结果度量）而异。LLM辅助漏洞发现结合了模糊测试、程序分析、智能体与验证，但所报告的收益依赖于比较基准、结果定义、任务信息和资源条件。因此，我们在一个“证据账本”中对32个构建模块的证据进行了系统化整理——这是一个表格，每条原子性声明对应一条记录，注明其来源出处、比较方式、分配的资源限制等信息。

    arXiv:2612.26154v1 Announce Type: cross  Abstract: Which reported results on LLM-assisted vulnerability discovery establish the effect of a component? Which carry over to a constrained profile with a few hours per target, a shared CPU pool and remote model access with rate limits? We identified no evaluated system under the combined short deadlines, request restrictions and shared compute of this constrained profile. Selected comparisons that keep the scaffold fixed show that open-weight models can produce vulnerability findings, while relative performance varies by model, task and endpoint (outcome measure). LLM-assisted vulnerability discovery combines fuzzing, program analysis, agents and validation, but reported gains depend on comparators, outcome definitions, task information and resource conditions. We therefore systematize evidence for 32 building blocks in an evidence ledger, a table with one record per atomic claim that states its source provenance, comparison, allocated limi
    
[^20]: 面向语义JSON解码的资源兼容的投机性值构建省略方法

    Resource-Compatible Elision of Speculative Value Construction for Semantic JSON Decoding

    [https://arxiv.org/abs/2612.26115](https://arxiv.org/abs/2612.26115)

    该论文提出一种方法，通过安全地跳过临时的投机性值构建及其撤销工作来加速语义JSON解码中的候选词元检查，在保持约束决策和资源限制行为不变的前提下实现2.34-3.76倍加速。

    

    大语言模型（LLM）被广泛用于为下游应用生成JSON输出。约束引擎在生成过程中检查候选词元，以确保JSON输出满足结构和语义要求。这些检查可能会临时构建部分值然后再撤销更改，即使某个候选词元无法完成一个值或触发语义事件。我们提出了一种方法，通过识别何时可以安全地跳过临时值构建及其相关的撤销工作，从而加速候选词元检查。该方法保留了引擎的约束决策和资源限制行为。我们在两个约束引擎MaskForge和OC-Sidememory中实现并评估了该方法。在来自12个代码仓库的24个预选配置字段上，该方法在处理固定的完整JSON输出序列时实现了2.34-3.76倍的几何平均加速。比较实验使用最快的热……

    arXiv:2612.26115v1 Announce Type: cross  Abstract: Large language models (LLMs) are widely used to generate JSON outputs for downstream applications. Constraint engines check candidate tokens during generation to ensure that the JSON output satisfies structural and semantic requirements. These checks can temporarily construct partial values and then undo the changes, even when a candidate cannot complete a value or trigger a semantic event. We propose a method that accelerates candidate-token checks by identifying when temporary value construction and its associated undo work can be safely skipped. The method preserves the engine's constraint decisions and resource-limit behavior. We implement and evaluate our method in two constraint engines, MaskForge and OC-Sidememory. On 24 preselected configuration fields from 12 repositories, the method achieves geometric mean speedups of 2.34-3.76 times in processing fixed, complete JSON output sequences. Comparisons use the fastest warmed trave
    
[^21]: 无需重跑即可复核根因分析基准比较

    Rechecking Root-Cause Analysis Benchmark Comparisons Without Reruns

    [https://arxiv.org/abs/2612.26092](https://arxiv.org/abs/2612.26092)

    该论文提出“证明携带式”根因分析基准评估框架，通过版本化契约与可检验证书，无需重新运行方法即可复核基准数据修补后的比较结论是否依然成立。

    

    当根因分析（RCA）基准对标签、指标或日志进行修补后，报告的分数虽然仍可以从保存的记录中重新计算，但团队却无法判断“B优于A”的结论是否依然成立。我们提出了证明携带式RCA评估，无需重新运行方法即可验证修订后的比较结果。该方法将结论绑定到版本化契约，通过共享用例约束界定兼容的历史记录，并将判定结果与精确分数解耦，从而输出可检验的证书、故障安全的弃权声明或针对性的日志检查。在510个修复后的RCAEval查询上，我们的验证器相比独立边界，将已判定的谓词数量从91提升至126（提升38.5%；增加一个契约前提后达134，提升47.3%）。它能将OpenRCA2的220个比较中的13个标记为因六次真实标签编辑而无法验证（4.5倍）；在受控的Greptime标签隐藏实验中，它通过读取33%被替换运行的验证结果，隔离并解决了66对比较中的38对。我们的框架还推导出一个42位的Sock Shop保留掩码，以恢复……

    arXiv:2612.26092v1 Announce Type: new  Abstract: When root-cause analysis (RCA) benchmarks patch labels, metrics, or logs, reported scores can still be recalculated from saved records, yet teams cannot tell if "B beats A" still holds. We introduce proof-carrying RCA evaluation to verify revised comparisons without rerunning methods. It binds claims to versioned contracts, bounds compatible histories via shared case constraints, and decouples verdicts from exact scores to emit checkable certificates, fail-safe abstentions, or targeted log checks. On 510 repaired RCAEval queries, our verifier lifts decided predicates from 91 to 126 (+38.5%; 134, +47.3% with one added contract premise) over independent bounds. It flags 13/220 OpenRCA 2 comparisons as unverifiable from six real label edits (4.5x); under controlled Greptime tag hiding, it isolates and resolves 38/66 pairs via verified reads of the 33% replaced runs. Our framework also derives a 42-bit Sock Shop retention mask that restores 
    
[^22]: 问我任何问题：基于异构信息源设计高效代码聊天智能体的探索

    Ask Me Anything: Towards Designing an Effective Code Chat Agent with Heterogeneous Information Sources

    [https://arxiv.org/abs/2612.26015](https://arxiv.org/abs/2612.26015)

    该论文开发了企业内部问答智能体 Code Chat，通过对 300 个开发者查询的实证研究，发现 82-89% 的查询归属于三大类别，从而为基于异构信息源的高效代码问答智能体设计提供了实证指导。

    

    现代企业级软件开发涉及快速扩张的代码库和日益异构的工件生态系统，这使得开发人员理解、维护并支持正在进行的系统开发变得愈发困难。为满足这一需求，我们开发了 Code Chat，这是一个企业内部问答（Q&A）智能体，能够从大规模企业生态系统中的多样化信息源搜索、检索并综合领域特定知识。尽管该智能体可以利用所有可用信息源中的信息来回答查询，但由于搜索空间极其庞大，效率仍然是一个关键挑战。因此，为了更好地指导智能体设计，我们对 300 个开发人员查询进行了实证研究，以刻画常见查询类型并确定其所需的信息源。通过主题分析，我们发现 82-89% 的查询归属于三个主要类别：代码搜索、代码理…（摘要在此处被截断）

    arXiv:2612.26015v1 Announce Type: cross  Abstract: Modern enterprise-scale software development involves rapidly expanding codebases and increasingly heterogeneous ecosystems of artefacts, which makes it progressively harder for developers to understand, maintain, and support ongoing system development. To support this need, we develop Code Chat, an in-house question answering (Q&A) agent that searches, retrieves, and synthesises domain-specific knowledge from diverse information sources across large scale enterprise ecosystems. Although the agent can answer queries by drawing on information across all available sources, efficiency remains a key challenge given the sheer size of the search space. Hence, to better inform the agent design, we conducted an empirical study of 300 developer queries to characterise common types and identify their required information sources. Through thematic analysis, we find that 82-89% of queries fall into three dominant categories: code search, code unde
    
[^23]: ModCue：面向基于LLM的多智能体系统的基于模型的故障归因方法

    ModCue: Model-Based Failure Attribution for LLM-Based Multi-Agent Systems

    [https://arxiv.org/abs/2612.26013](https://arxiv.org/abs/2612.26013)

    ModCue通过单次LLM调用提取智能体-动作-状态三元组，并利用离散时间马尔可夫链定位LLM多智能体系统中最早决定性错误的责任智能体（WHO）及其出错步骤（WHEN），无需重复查询、真实答案或微调。

    

    在基于大语言模型（LLM）的多智能体系统中，早期错误会在任务失败之前跨多轮交互传播。故障归因旨在识别导致最早决定性错误的责任智能体（WHO）及其出错步骤（WHEN）。然而，现有方法需要重复的LLM查询、真实任务答案、任务重新执行、LLM微调，或在不建模可观测步骤转换的情况下访问内部信息。在这项工作中，我们提出了ModCue，这是一种基于模型的方法，可以在每次追踪中通过一次LLM调用提取⟨智能体， 动作， 状态⟩三元组。从标注的失败追踪中，ModCue学习字段以及动作-状态交互项的可疑性评分，将步骤分组为抽象状态，并估计离散时间马尔可夫链（DTMC）。对于新的追踪，它按智能体汇总归一化内容评分以确定WHO，并用DTMC转换意外度对该智能体的评分进行加权以定位WHEN，无需进一步的

    arXiv:2612.26013v1 Announce Type: new  Abstract: In large language model (LLM)-based multi-agent systems, early errors propagate across turns before task failure. Failure attribution identifies the responsible agent (WHO) for the earliest decisive error and its fault step (WHEN). However, existing methods require repeated LLM queries, ground-truth task answers, task re-execution, LLM fine-tuning, or internal access without modeling observable step transitions. In this work, we propose ModCue, a model-based method that extracts $\langle \textit{Agent}, \textit{Action}, \textit{State} \rangle$ triples in one LLM call per trace. From annotated failure traces, ModCue learns term suspiciousness scores for field and Action-State interaction terms, groups steps into abstract states, and estimates a discrete-time Markov chain (DTMC). For a new trace, it sums normalized content scores by agent for WHO and weights that agent's scores with DTMC transition surprisal to locate WHEN without further 
    
[^24]: 软件工程3.0：一种规范驱动的智能体工程范式

    Software Engineering 3.0: A Specification-Driven Agentic Engineering Paradigm

    [https://arxiv.org/abs/2612.25996](https://arxiv.org/abs/2612.25996)

    该论文提出软件工程3.0（SE 3.0）范式，主张以规范为工程基础、由智能体执行委托任务、人类保留决策权与问责权，并通过规范工程、测试工程和质量工程三大学科来保障工程输入质量、执行控制与输出可靠性。

    

    大型语言模型（LLM）和工具使用型智能体正在将软件开发从人类主导的代码生产转变为委托式的多步骤工程执行。然而，仓库级任务的成功本身并不能证明智能体已经理解了预期的系统、遵守了工程约束、产出了可维护的制品，或生成了可信的证据。本文提出软件工程3.0（SE 3.0），这是一种规范驱动的智能体工程范式，它整合了工程输入的质量、智能体执行的控制以及工程输出的保障。其核心原则是：规范提供工程基础；智能体执行委托任务；人类保留决策权与问责权；可验证的证据支持质量决策。我们引入了三个互补的工程学科：规范工程、测试工程和质量工程。

    arXiv:2612.25996v1 Announce Type: new  Abstract: Large language models (LLMs) and tool-using agents are changing software development from human-directed code production toward delegated, multi-step engineering execution. Yet repository-level task success does not by itself establish that an agent has understood the intended system, respected engineering constraints, produced maintainable artifacts, or generated trustworthy evidence. This paper proposes Software Engineering 3.0 (SE 3.0), a specification-driven agentic engineering paradigm that integrates the quality of engineering inputs, the control of agent execution, and the assurance of engineering outputs. Its central principle is: specifications provide the engineering basis; agents perform delegated execution; humans retain decision authority and accountability; and verifiable evidence supports quality decisions. We introduce three complementary engineering disciplines: Spec Engineering, Harness Engineering, and Quality Engineer
    
[^25]: 开源软件中问题报告如何产生开发者工作量需求？：一项案例研究

    How Do Issue Reports Generate Demand for Developer Effort in Open Source?: A Case Study

    [https://arxiv.org/abs/2612.25987](https://arxiv.org/abs/2612.25987)

    该研究结合对维护者和问题报告者的访谈及GitHub数据挖掘，揭示了开源项目中问题报告产生维护者工作量需求的因素，并提出了一组可自动区分问题来源的信号，以帮助维护者更有效地确定工作优先级。

    

    确保开源软件（OSS）的维护者能够投入足够的工作量来处理所有被报告的问题，是项目可持续性的重要条件。为了理解产生这种维护者工作量需求的因素，我们结合了对项目维护者和问题报告者的访谈以及对GitHub数据的挖掘。具体而言，我们研究了在维护者工作量需求较高的项目中，维护者如何确定工作的优先级以及他们考虑了哪些外部因素。我们进一步采访了来自12个热门项目的64位问题报告者，询问他们的问题产生于何种背景情境，以及他们在报告问题时的使用状态。随后，我们开发了一组信号来自动区分问题的来源，并以之前的访谈结果作为基准真实值，评估了这些信号的预测能力。我们发现，面临较高工作量需求的项目往往处于开发生命周期的最末端。

    arXiv:2612.25987v1 Announce Type: new  Abstract: Ensuring that maintainers of Open Source Software are capable of putting enough effort to address all reported issues is an essential condition of project sustainability. To understand factors generating such demand for maintainers' effort, we use a combination of interviews with project maintainers and issue reporters, and mining GitHub data. Specifically, we look into how maintainers prioritize their effort and what external factors they consider, in projects facing high demand for maintainers effort. We further interviewed 64 issue reporters from 12 popular projects, asking them what context their issue originated from and what was their usage status at the time of reporting. We then developed a set of signals to automatically differentiate between issue sources and evaluated their predictive power using the previous interviews as the ground truth.   We found that projects facing high effort demand tend to be at the very end of the de
    
[^26]: 扩展常识测试预言机：从移动应用缺陷报告中自动挖掘测试常识

    Scaling Commonsense Test Oracles: Automatically Mining Testing Commonsense from Mobile App Bug Reports

    [https://arxiv.org/abs/2612.25981](https://arxiv.org/abs/2612.25981)

    该论文提出 AutoTestSense，通过从移动应用缺陷报告中自动提取实例级常识规则，并借助 LLM 进行泛化与整合，实现可复用测试常识的大规模自动挖掘，从而解决移动应用测试中可靠测试预言机稀缺、人工构建成本高的问题。

    

    检测移动应用中的功能性缺陷仍然具有挑战性，因为可靠的测试预言机往往难以获得。先前的研究表明，测试常识——即用户自然而然视为理所当然的行为期望——可以提供有用的预言机知识。然而，这类知识在很大程度上仍需通过人工分析来构建，这限制了其规模和行为覆盖范围。在本工作中，我们提出了 AutoTestSense，一种从移动应用缺陷报告中自动挖掘可复用测试常识的方法。AutoTestSense 首先提取结构化的实例级常识规则，这些规则刻画了所报告故障违反的行为期望及其适用的上下文。随后，它对语义相关的规则进行分组，并利用基于大语言模型（LLM）的泛化与整合来推导出可复用的泛化规则，同时保留有意义的上下文特定条件。在测试过程中，相关规则会依据……（原文摘要在此处截断）

    arXiv:2612.25981v1 Announce Type: new  Abstract: Detecting functional bugs in mobile applications remains challenging because reliable test oracles are often unavailable. Prior studies have shown that testing commonsense, i.e., behavioral expectations that users naturally take for granted, can provide useful oracle knowledge. However, such knowledge is still largely constructed through manual analysis, limiting its scale and behavioral coverage. In this work, we present AutoTestSense, an automated approach for mining reusable testing commonsense from mobile app bug reports. AutoTestSense first extracts structured instance-level commonsense rules that capture the behavioral expectation violated by a reported failure together with its applicable context. It then groups semantically related rules and uses LLM-based generalization and consolidation to derive reusable generalized rules while preserving meaningful context-specific conditions. During testing, relevant rules are retrieved acco
    
[^27]: Codar-Bio-Bench：基于证据支撑的多模态评分评估自主智能体在开放式生物信息学研究中的表现

    Codar-Bio-Bench: Evaluating Autonomous Agents on Open-Ended Bioinformatics Studies with Evidence-Grounded Multimodal Scoring

    [https://arxiv.org/abs/2612.25928](https://arxiv.org/abs/2612.25928)

    Codar-Bio-Bench 是一个包含 20 项开放式生物信息学研究任务的基准，通过多模态评审器核查智能体的报告、图表与证据引用，实现了无需唯一参考答案的基于证据的自主智能体评估，并揭示了不同智能体与模型间约 34.6 分的性能差距。

    

    在开放式生物信息学研究中，多种分析都可以支持站得住脚的结论。因此，评估自主智能体需要考察它如何论证自己的结论，即使不存在唯一的参考答案。我们提出了 Codar-Bio-Bench，这是一个包含 20 项基于公开数据集（0.39 MB–16.4 GB）研究的基准。智能体在沙盒中选择并执行一项分析，然后提交报告、图表和源数据表。一个多模态评审器对研究进行评估，并将图表与其数据来源进行核对。代码在 347 条研究标准和 62 个图表单元上汇总评分，应用误差上限，并从执行日志中核实引用内容。我们分别报告过程得分与资源使用情况。在 15 种配置（共 300 次运行）中，使用未取整的平均值，八个智能体在 DeepSeek-V4.1-Flash-1017 上的平均分差距为 34.61 分（44.70–79.32），八个模型在 Codar 中的平均分差距为 34.68 分（57.09–91.76）。在模型比较的 160 次运行中，120 次运行……（原文摘要到此截断）

    arXiv:2612.25928v1 Announce Type: new  Abstract: In open-ended bioinformatics research, several analyses can support defensible conclusions. Evaluating an autonomous agent therefore requires assessing how it justifies its claims, even when no single reference answer exists. We introduce Codar-Bio-Bench, a benchmark of 20 studies on public datasets (0.39 MB-16.4 GB). Agents choose and execute an analysis in a sandbox, then submit a report, figures, and source tables. A multimodal judge assesses the research and checks plots against their sources. Code aggregates grades across 347 research criteria and 62 figure units, applies error caps, and verifies quotations from execution logs. We report process scores and resource use separately. Across 15 configurations (300 runs), the spread in mean scores is 34.61 points for eight agents on DeepSeek-V4.1-Flash-1017 (44.70-79.32) and 34.68 for eight models in Codar (57.09-91.76), using unrounded means. Of 160 runs in the model comparison, 120 sco
    
[^28]: PLC-TGV：基于触发器引导测试生成与符号验证的PLC逻辑炸弹检测方法

    PLC-TGV: Detecting PLC Logic Bombs with Trigger-Guided Test Generation and Symbolic Verification

    [https://arxiv.org/abs/2612.25903](https://arxiv.org/abs/2612.25903)

    PLC-TGV通过从安全需求变量反向追踪依赖关系生成触发器引导的多扫描周期测试用例来高效发现PLC逻辑炸弹的隐藏触发器，并结合独立重放确认与符号验证为检测结果提供充分证据。

    

    可编程逻辑控制器（PLC）程序中的逻辑炸弹是一种恶意代码，它能够在特定条件下被激活，进而破坏物理过程。检测PLC逻辑炸弹面临两大挑战：如何高效地发现隐藏的、长延迟的触发器，以及如何以充分的证据支持检测决策。本文提出了PLC-TGV，它将触发器引导的测试生成与符号验证相结合。为解决第一个挑战，PLC-TGV从安全需求中的变量出发反向追踪数据和控制依赖关系，生成多扫描周期测试用例，并利用相关状态更新来估计触发器可能激活的时机。为解决第二个挑战，PLC-TGV仅在独立重放确认违规后才发出警报。如果测试未能确认违规，PLC-TGV则使用符号验证来搜索反例，或证明指定的安全需求（摘要在此处截断）。

    arXiv:2612.25903v1 Announce Type: new  Abstract: A logic bomb in a programmable logic controller (PLC) program is malicious code that can activate under specific conditions and then disrupt the physical process. Detecting PLC logic bombs presents two challenges: efficiently discovering hidden, long-delayed triggers and supporting detection decisions with sufficient evidence. In this paper, we present PLC-TGV, which combines trigger-guided test generation with symbolic verification. To address the first challenge, PLC-TGV generates multi-scan test cases by tracing data and control dependencies backward from the variables in the safety requirement and using the relevant state updates to estimate when a trigger may activate. To address the second challenge, PLC-TGV issues an alert only after independent replay confirms a violation. If testing yields no confirmed violation, PLC-TGV uses symbolic verification to search for a counterexample or establish that the specified safety requirement 
    
[^29]: AsmScout：在证据预算下学习检查汇编代码中的哪些内容

    AsmScout: Learning What to Inspect in Assembly Code under an Evidence Budget

    [https://arxiv.org/abs/2612.25829](https://arxiv.org/abs/2612.25829)

    本文提出 AsmScout，通过在轨迹监督之上叠加强化学习，训练模型在证据预算约束下自适应地决定检查汇编代码的哪些部分、并随证据到来动态修订计划后再作答，从而显著提升二进制代码检索与预算化推理的性能。

    

    控制流摘要可以识别支配循环退出的代码块，检查该代码块便能揭示结束循环的条件。AsmScout 学习在汇编代码中循着此类线索进行探索，在证据预算约束下决定接下来检查什么以及何时作答。在三个模型系列上，在轨迹监督的基础上加入强化学习能够提升二进制代码检索和预算化推理的表现。对于 Qwen2.5-Coder-7B，平均倒数排名从 0.2194 提升至 0.3355。在推理任务上，自适应检查优于预设的固定计划：即使模型为每个问题自行规划检查请求，并随着证据的到来不断修订计划，也能在相同证据预算下将平均答案质量从 0.5325 提升至 0.6353。此外，未经工具训练的 Qwen 策略在直接预测任务上表现领先，这表明查找相关代码与解释代码是两种不同的技能。

    arXiv:2612.25829v1 Announce Type: new  Abstract: A control-flow summary can identify the block that governs a loop's exit. Inspecting that block reveals the condition that ends the loop. AsmScout learns to follow such clues in assembly code, deciding what to inspect next and when to answer under an evidence budget. Across three model families, adding reinforcement learning to trajectory supervision improves binary code retrieval and budgeted reasoning. For Qwen2.5-Coder-7B, mean reciprocal rank rises from 0.2194 to 0.3355. On reasoning tasks, adaptive inspection outperforms a prescribed plan. Even when the model plans its own requests for each question, revising them as evidence arrives raises mean answer quality from 0.5325 to 0.6353 at the same evidence budget. The Qwen policy trained without tools leads on direct prediction, suggesting that finding relevant code and interpreting it are distinct skills.
    
[^30]: 声称已修复、已合并，但经过验证了吗？AI代理创作的拉取请求安全审查中的验证鸿沟

    Claimed Fixed, Merged, but Verified? The Verification Gap in Security Review of Agent-Authored Pull Requests

    [https://arxiv.org/abs/2612.25697](https://arxiv.org/abs/2612.25697)

    该研究对74个AI代理创作的安全修复拉取请求中的120条审查关注点进行分析，发现在55次修复声明中合并后的代码仅能验证其中15次真正解决了安全问题，揭示了AI生成代码安全审查中普遍存在“声称修复”与“实际验证”之间的巨大鸿沟。

    

    安全警告是否值得进行代码更改？如果是，该更改是否真正解决了所关注的问题？我们检查了74个由AI代理创作、作为安全修复提交的拉取请求（PR）在合并前提出的120条审查关注点。两名编码员分别对照审查版本和合并后的版本独立评估了每个条目（最终判定的Cohen's κ = 0.87）。在93条安全警告中，我们判定57条很可能不适用，32条看似合理，其余4条无法评估。我们统计了55次修复声明：其中22条回复明确声称关注点已修复，另外33处更改在未作此类声明的情况下被应用。很可能不适用的警告与看似合理的警告引发修复声明的比例相近（57条中有34条，32条中有18条）。合并后的代码完全解决了18条带有修复声明的看似合理警告中的15条。总体而言，合并后的代码仅支持55次修复声明中的15次为真正的修复（22次明确声明中有11次，33次未声明的更改中有4次）。这一验证鸿沟大部分源于对……的响应（原文在此处截断）

    arXiv:2612.25697v1 Announce Type: cross  Abstract: Does a security warning warrant a code change? If so, does the change resolve the concern? We examined 120 review concerns raised before merge on 74 agent-authored pull requests (PRs) submitted as security fixes. Two coders independently assessed each item against the reviewed and merged revisions (Cohen's $\kappa = 0.87$ for the final verdict). Of the 93 security warnings, we judged 57 likely inapplicable and 32 plausible. We could not assess the remaining 4. We counted 55 fix claims: 22 replies stating that a concern was fixed and 33 changes applied without such a statement. Likely inapplicable and plausible warnings drew fix claims at similar rates (34 of 57 and 18 of 32, respectively). The merged code fully resolved 15 of the 18 plausible warnings with a fix claim. Overall, the merged code supported 15 of 55 claims as repairs (11 of 22 stated claims and 4 of 33 applied changes). Most of this verification gap arose from responses to
    
[^31]: AI 审查者发现一个 bug 需要付出多少成本？

    What does it cost an AI reviewer to find a bug?

    [https://arxiv.org/abs/2612.25690](https://arxiv.org/abs/2612.25690)

    在评论数量受限的实际场景下，提高推理努力并不能让 AI 代码审查者发现更多 bug，反而显著增加了每个 bug 的发现成本，低推理努力的小模型性价比更高。

    

    当 AI 代码审查者只能发布少量评论时，更多的推理努力能帮助它发现更多 bug 吗？我们在 150 个基准拉取请求以及 160 个历史和 20 个新的开源拉取请求上测试了七个 AI 模型。在没有评论限制的情况下，四个模型中有三个在高推理努力下发现了更大比例的已知 bug。但这三个模型也发布了更多评论，当我们匹配评论数量时，这些收益便消失了。在两条评论的限制下，高推理努力增加了所有五个模型每匹配一个 bug 的成本。只有 GPT-6.2 Sol 在高推理努力下发现了显著更大比例的已知 bug。在低推理努力下，Claude Haiku 5.5 匹配的已知 bug 比 GPT-6.2 Sol 更多，且几乎与 Claude Sonnet 5.5 相当，而每次匹配的成本仅为十二分之一。我们使用 GPT-6 Luna 和 Claude Haiku 5.5 重放了历史拉取请求。对于这两个模型，一次低推理努力运行在每个经两个 AI 评审确认的 bug 上的成本，低于一次高推理努力运行或两次低……

    arXiv:2612.25690v1 Announce Type: cross  Abstract: Does more reasoning effort help an AI code reviewer find more bugs when it can post only a few comments? We tested seven AI models on 150 benchmark pull requests and on 160 historical and 20 new open-source pull requests. Without a comment limit, three of four models found a larger share of known bugs at high effort. These three models also posted more comments, and the gains disappeared when we matched comment counts. Under a two-comment limit, high effort increased the cost per matched bug for all five models. Only GPT-6.2 Sol found a significantly larger share of known bugs at high effort. At low effort, Claude Haiku 5.5 matched more known bugs than GPT-6.2 Sol and almost as many as Claude Sonnet 5.5, at one-twelfth of the cost per match. We replayed the historical pull requests with GPT-6 Luna and Claude Haiku 5.5. For both models, one low-effort pass cost less per bug that two AI judges confirmed than a high-effort pass or two low
    
[^32]: 解决任务还是构建意大利面条式代码库？SpaghettiCodeBench：超越任务完成的代码库可维护性基准测试

    Solving Tasks or Building Spaghetti Repositories? SpaghettiCodeBench: Benchmarking Repository Maintainability Beyond Task Completion

    [https://arxiv.org/abs/2612.25624](https://arxiv.org/abs/2612.25624)

    提出 SpaghettiCodeBench 两阶段基准测试，将从零构建代码库与独立维护任务解耦，通过维护成功率（Future Pass@20）和 token 成本（Token Tax）衡量下游可维护性，发现各模型构建的代码库可维护性显著低于干净的参考代码库。

    

    编码智能体所构建的代码库日益成为未来工作的起点，然而现有的基准测试通常仅以通过即时测试来评分。这忽视了冗长、重复或相互纠缠的“意大利面条式”代码，直到后来的维护者必须理解或扩展这些代码时问题才会暴露。为了直接衡量下游可维护性，我们提出了 SpaghettiCodeBench，这是一个两阶段基准测试，将从零开始的代码库构建与独立的维护任务解耦。在 30 个任务族上，构建者根据累积的需求构建代码库，随后独立的维护者在固定的 20 轮交互预算下，分别在构建的代码库和干净的参考代码库上解决未来的维护任务。我们主要通过维护成功率（Future Pass@20）和相对于参考代码库的 token 成本（Token Tax）来评估可维护性。在 10 个构建者模型中，Future Pass@20 的范围从 50.3% 到 74.7%，低于参考代码库的 93.3%，且成功的编辑需要……（摘要在此处截断）

    arXiv:2612.25624v1 Announce Type: cross  Abstract: Coding agents increasingly build repositories whose code becomes the starting point for future work, yet benchmarks usually score only passing immediate tests. This overlooks verbose, duplicated, or tangled spaghetti code until a later maintainer must understand or extend it. To measure downstream maintainability directly, we present SpaghettiCodeBench, a two-stage benchmark that decouples from-zero repository construction from independent maintenance. Across 30 task families, builders construct repositories over cumulative requirements, and independent maintainers then solve future maintenance tasks under a fixed 20-turn budget on each repository and a clean reference. We evaluate maintainability primarily through maintenance success (Future Pass@20) and token cost relative to the reference (Token Tax). Across 10 builder models, Future Pass@20 ranges from 50.3\% to 74.7\%, below the 93.3\% reference rate, and successful edits require 
    
[^33]: 基于概念格间类比推理的安全关键知识迁移

    Analogical Reasoning Between Concept Lattices for Safety-Critical Knowledge Transfer

    [https://arxiv.org/abs/2612.25564](https://arxiv.org/abs/2612.25564)

    该论文提出一种利用大语言模型将自然语言标准解析为编码精化关系的概念格，并通过融合语义与结构相似性的新颖评分算法在格间映射相似子区域，从而实现安全关键领域间知识迁移的类比推理方法。

    

    信息物理系统的维护与认证过程依赖于编码在自然语言标准和操作规程中的知识。然而，将这些知识跨领域迁移仍然是非正式且容易出错的，尤其是在涉及安全关键的精化约束时。为应对这一挑战，我们提出了一种类比推理方法，利用大语言模型将自然语言文本解析为结构化的概念格，以编码概念之间的精化关系。给定建模为概念格的源领域和目标领域，我们设计了一种算法来映射格中相似的子区域。该算法从概念（节点）级别的对应关系出发（通过基于嵌入的语义相似性识别），采用一种新颖的量化评分来寻找匹配区域，该评分同时捕捉语义与结构相似性。我们的算法旨在强制执行精化一致性约束。

    arXiv:2612.25564v1 Announce Type: new  Abstract: Maintenance and certification processes for cyber-physical systems have relied on knowledge encoded in natural language standards and operating procedures. However, transferring this knowledge across domains remains informal and error-prone, particularly when involving safety-critical refinement constraints.   To address this challenge, we present an analogical reasoning method that leverages large language models to parse natural language text into structured concept lattices that encode refinement relations among concepts. Given source and target domains modeled as concept lattices, we design an algorithm to map analogous subregions in the lattices. Starting from concept (node)-level correspondences, identified using embedding-based semantic similarity, our algorithm finds matching regions using a novel quantitative score that jointly captures semantic and structural similarity. Our algorithm is designed to enforce refinement consisten
    
[^34]: LockStep：从训练动态中检测代码模型中的低速率后门投毒

    LockStep: Detecting Low-Rate Backdoor Poisoning in Code Models from Training Dynamics

    [https://arxiv.org/abs/2612.25530](https://arxiv.org/abs/2612.25530)

    LockStep利用人为植入的触发器-目标关联导致投毒样本与干净样本在训练动态上表现出可区分差异这一洞察，实现了对神经代码模型中低速率后门投毒样本的检测。

    

    近期的证据表明，后门可以通过极其少量的投毒样本被植入。这造成了一种不对称性：植入一个后门可能只需要少量投毒样本，但在海量训练语料中识别出这些隐藏的样本却变得越来越困难。对于神经代码模型而言，这一挑战尤为严峻，因为现有防御方法通常是在1%或更高投毒率下设计和评估的，而在这种投毒率下投毒样本相对更容易与干净数据区分开来。在本文中，我们提出了LockStep，这是一种针对神经代码模型的后门防御技术，它通过训练样本来检测被投毒的训练数据，即从样本的训练动态入手进行检测。我们的关键洞察是：尽管一个成功的后门要求模型最终能够极其充分地学习投毒样本，但人为引入的触发器-目标关联使得这些样本的学习方式与干净样本有所不同。在90次训练运行中……（原文摘要在此处截断）

    arXiv:2612.25530v1 Announce Type: cross  Abstract: Recent evidence suggests that backdoors can be implanted with surprisingly few poisoned samples. This creates an asymmetry: while implanting a backdoor may require only a handful of poisoned samples, identifying those samples hidden among a massive training corpus becomes increasingly difficult. For neural code models, this challenge is particularly acute because existing defenses are typically designed and evaluated at poisoning rates of 1% or higher, where poisoned samples are much easier to distinguish from clean data. In this paper, we propose LockStep, a backdoor defense technique for neural code models that detects poisoned training samples from their training dynamics. Our key insight is that, although a successful backdoor requires the model to eventually learn poisoned samples extremely well, the artificially introduced trigger-target association causes them to be learned differently from clean samples. Across 90 training runs
    
[^35]: Precheck：将断言提升为 Java 中的契约

    Precheck: Promoting Assertions to Contracts in Java

    [https://arxiv.org/abs/2612.25520](https://arxiv.org/abs/2612.25520)

    Precheck 是一个静态分析工具，能够检测 Java 代码中方法入口处的前置断言，并自动将其提升为正式的接口契约（以 Maven 插件形式集成到构建流程中）。

    

    许多开发人员使用断言来指定方法使用方式上的约束。这种隐含的约束不一定会在文档中被记录，并且可能依赖于私有结构，从而阻止客户端代码对其进行验证。我们提出了 Precheck，这是一个静态分析工具，用于检测 Java 源代码中的前置断言，并将其转换为正式的接口契约。Precheck 识别方法入口处的 assert 语句，检查其所判断的表达式是否可被客户端代码访问，并在方法的头部文档中注入描述前置条件的语句。Precheck 是开源的，并可作为 Maven 插件使用，以便集成到项目的构建周期中。借助 Precheck，开发人员可以通过系统地将断言提升为接口契约，从断言中获得额外的价值。

    arXiv:2612.25520v1 Announce Type: new  Abstract: Many developers use assertions to specify constraints on how a method can be used. Such tacit constraints are not necessarily documented, and may rely on private structures that prevent validation by client code. We present Precheck, a static analysis tool to detect leading assertions in Java source code and convert them into proper interface contracts. Precheck identifies assert statements at method entry points, checks whether the expression they evaluate is accessible to client code, and injects a statement describing the precondition in the method's header documentation. Precheck is open source and available as a Maven plugin for integration as part of a project's build cycle. With Precheck, developers can obtain additional value from assertions by systematically promoting them to interface contracts.
    
[^36]: 禁止、限制还是允许？AI贡献政策如何塑造开源工作流程与贡献者参与

    Ban, Restrict, or Permit? How AI Contribution Policies Shape Open-Source Workflows and Contributor Engagement

    [https://arxiv.org/abs/2612.25469](https://arxiv.org/abs/2612.25469)

    通过对102个采用AI贡献政策的仓库与102个匹配对照仓库进行双重差分分析，研究发现禁止、限制或允许等AI贡献政策在采用后并未显著改变开源项目的开发工作流程与贡献者参与度。

    

    开源项目日益收到由生成式人工智能（AI）工具撰写的贡献，这促使项目采用了各种AI贡献政策，涵盖从完全禁止、披露要求到开放接受等多种形式。维护者采用这些政策是为了控制AI生成的内容是否以及如何进入项目，然而关于这些政策是否会改变项目的运作方式或参与者构成，现有证据仍然有限。我们利用从102个采用了AI贡献政策的开源GitHub仓库以及102个按项目特征匹配、未检测到相关政策的项目中挖掘的数据，采用双重差分设计，比较政策采用前后的开发工作流程（即拉取请求、合并、审查与合并延迟等）和贡献者参与度（即活跃贡献者、新成员、讨论等）。我们的结果显示，政策采用后，流入项目的工作没有发生实质性变化。

    arXiv:2612.25469v1 Announce Type: new  Abstract: Open-source projects increasingly receive contributions written with generative artificial intelligence (AI) tools, prompting the adoption of AI contribution policies that range from outright bans to disclosure requirements to open acceptance. Maintainers adopt these policies to control whether and how AI-generated content enters projects, yet evidence on whether these policies change how projects work or who participates in them is limited. Using data mined from 102 open-source GitHub repositories that adopted an AI contribution policy and 102 comparison repositories with no detected policy matched on project characteristics, we compare development workflow (i.e., pull requests, merges, review and merge latency, etc.) and contributor engagement (i.e., active contributors, newcomers, discussions, etc.) before and after adoption with a difference-in-differences design. Our results show no substantial changes in incoming work after adoptio
    
[^37]: 从结构对等体中学习潜在规约

    Learning Latent Specifications from Structural Peers

    [https://arxiv.org/abs/2612.25449](https://arxiv.org/abs/2612.25449)

    该论文提出一种神经符号方法，基于“代码库中结构相似的实现共享不变量”这一假设，通过协调多个证据来源来推断未文档化的潜在规约，从而弥补代码库规约缺失、提升软件功能正确性验证的完整性。

    

    评估软件正确性，从测试到形式化验证，都需要依据一套完整的规约来验证程序，然而许多代码库缺乏对其预期行为的完整描述。诸如内存安全性等一般性属性无需应用特定知识即可排除重要类别的错误，但功能性错误只能通过与特定应用相关的约束来检测。仅从代码推断这些约束有可能将现有缺陷固化下来，而文档往往使功能契约定义不够完整。我们提出了一种神经符号方法来推断潜在规约：即那些未被文档化、但可以通过协调多个证据来源来恢复的预期行为约束。我们的核心假设是，代码库中结构相关的实现是共享不变量的证据。符号程序分析识别此类结构对等体的分组，并且……

    arXiv:2612.25449v1 Announce Type: new  Abstract: Evaluating software correctness, from testing to formal verification, requires validating a program against a complete set of specifications, yet many codebases lack complete descriptions of their intended behavior. General properties such as memory safety rule out important classes of errors without application-specific knowledge, but functional errors can only be detected against application-specific constraints. Inferring those constraints from code alone risks enshrining existing bugs, while documentation often leaves functional contracts underspecified. We propose a neuro-symbolic approach to infer latent specifications: constraints on intended behavior that are not documented but can be recovered by reconciling multiple sources of evidence. Our central hypothesis is that structurally related implementations within a codebase are evidence of shared invariants. Symbolic program analysis identifies groups of such structural peers and 
    
[^38]: 针对已保存检查点测试智能体更新：检测与修复错误分配的结果

    Testing Agent Updates Against Saved Checkpoints: Detecting and Repairing Misassigned Results

    [https://arxiv.org/abs/2612.25364](https://arxiv.org/abs/2612.25364)

    论文发现智能体更新即使通过全新启动测试，在中断工作流恢复时仍会将已保存的研究结果错误关联到请求，并提出通过暴露并校验子检查点中存储的研究主题、按主题组装结果再分配调用者标识符的修复方法，在全部30个测试场景中恢复了正确关联。

    

    智能体更新可以通过全新启动测试，但在中断的工作流恢复时，却可能将已保存的研究结果附加到错误的请求上。我们使用原生 LangGraph 检查点、两个研究应用以及固定的模型和服务响应来研究这一失败现象。在 Open Deep Research 中，改变调度顺序可以保持全新启动时的行为，但在部分恢复时会导致研究结果被错误分配。父节点在恢复错误的子节点结果之后才附加有效的工具调用标识符，因此仅检查这些标识符无法发现该错误。在一个三主题工作流的五种调度重排和六种部分完成模式中，全部 30 次恢复运行都产生了错误的关联。一个小型修复方案将每个子检查点中已存储的研究主题暴露出来，对返回的主题进行校验，并在分配调用者标识符之前按主题组装结果。对于唯一且未变化的主题，该修复在全部 30 种情况下都恢复了正确的关联和下游输入。

    arXiv:2612.25364v1 Announce Type: new  Abstract: An agent update can pass fresh-start tests yet attach saved research to the wrong request when an interrupted workflow resumes. We investigate this failure using native LangGraph checkpoints, two research applications, and fixed model and service responses. In Open Deep Research, changing dispatch order preserves fresh behavior but misassigns research during partial recovery. The parent attaches valid tool-call identifiers after recovering the wrong child results, so checking those identifiers misses the error. Across five dispatch reorderings and six partial-completion patterns in one three-topic workflow, all 30 continuations produce incorrect associations. A small repair exposes the research topic already stored in each child checkpoint, validates the returned topics, and assembles results by topic before assigning caller identifiers. For unique, unchanged topics, it restores the correct associations and downstream inputs in all 30 ca
    
[^39]: 软件开发流水线代码攻击的定义

    Defining Software Development Pipeline Code Attacks

    [https://arxiv.org/abs/2612.25355](https://arxiv.org/abs/2612.25355)

    本文首次定义了软件开发流水线代码攻击这一概念，提出了相应的威胁模型，并通过分析多起知名攻击案例阐释了该威胁。

    

    本文定义了软件开发流水线代码攻击，构建了一个威胁模型，并对多起备受瞩目的攻击事件进行了分析。

    arXiv:2612.25355v1 Announce Type: new  Abstract: In this paper, we define software development pipeline code attacks; outline a threat model; and analyze several high-profile attacks.
    
[^40]: 红队测试评分器：面向工具智能体基准的变异验证式约束检查

    Red-Teaming the Grader: Mutation-Validated Constraint Checking for Tool-Agent Benchmarks

    [https://arxiv.org/abs/2612.25276](https://arxiv.org/abs/2612.25276)

    论文提出一种变异验证式审计方法，通过对参考轨迹进行五种修改来检验基准评分器是否会“漏检”，在800场景的非线性视频编辑基准中发现527个候选漏检位置，并据此新增检查项或修正参考轨迹，从而提升工具智能体评测结果的可信度。

    

    基准测试评分器本质上是一个验证器：每一个被报告的成功都是评分器认证过的一项断言。对于通过在最终状态上执行确定性检查来评分的工具使用型智能体而言，若检查器对该状态的检验范围过小，就会把某些错误的结果误报为成功，而这些错误结果会隐藏在通过样本之中。我们报告了对这类评分器的一次审计，其对象是一个包含800个场景的非线性视频编辑基准；审计在基准开发期间进行，时间点是在评测运行结果收集完毕之后。审计以五种方式修改存储的参考轨迹，并检验评分器是否仍将其判为通过；仍能通过的修改即构成一个候选点，随后由一个编码智能体工作流依据任务指令对这些候选点进行判定。审计共记录了527个候选位置；其中一些促成了新增检查项，一些导致存储的参考轨迹被修正，其余保持不变——多数是因为指令本身未对该取值作出限定。在存储的最终状态上重新执行比较……（原文摘要在此处截断）

    arXiv:2612.25276v1 Announce Type: new  Abstract: A benchmark grader is a verifier: every reported success is a claim the grader certified. For tool-using agents scored by deterministic checks on a final state, a checker that examines too little of that state turns some wrong outcomes into reported successes, and those hide among the passes. We report an audit of one such grader on an 800-scenario benchmark for non-linear video editing, conducted during benchmark development after the evaluation runs had been collected. The audit modifies stored reference trajectories in five ways and asks whether the grader still passes them; a modification that still passes is a candidate, which a coding-agent workflow then judged against the instruction. The audit recorded 527 candidate sites; some led to added checks, some to a corrected stored reference trajectory, and some were left unchanged, most because the instruction leaves the value open. Re-executing comparisons on stored final states, with
    
[^41]: AI驱动的软件开发与设计中的软技能

    Soft Skills in the AI-Driven Software development and design

    [https://arxiv.org/abs/2612.25273](https://arxiv.org/abs/2612.25273)

    该论文通过对1,425篇文献的系统分析提出，在生成式AI时代软技能对软件工程师的重要性显著上升，其中批判性思维等验证与共创能力的升值速度最快，是区分高效工程师与可替代工具操作者的关键。

    

    随着生成式人工智能（GenAI）和自主编程智能体使代码语法的生成变得唾手可得，软件组织必须重新思考是什么将高效的工程师与可被替代的工具操作者区分开来。我们提出了一个有证据支持的立场：软技能在人工智能时代比以往任何时候都更为关键，并分析了十项核心能力中哪些正在最快升值及其原因。遵循合成知识综合（SKS）方法论，我们审查了1,425条Scopus文献记录（1983–2027年；相对于100篇种子论文的相对召回率RI = 0.95），将VOSviewer知识图谱映射与十项软技能的轨迹分析相结合（对比2015–2022年与2023–2026年的年度增速，以及GenAI与经典AI的流行度）。尽管64.0%的记录出现于2023–2027年，但研究关注度分布极不均衡。四项验证与共同创作能力在GenAI浪潮中增速领先：批判性思维（年度增速14.6倍；GenAI流行度3.22倍……（摘要原文在此处截断）

    arXiv:2612.25273v1 Announce Type: new  Abstract: As generative artificial intelligence (GenAI) and autonomous coding agents make syntax production abundant, software organizations must reconsider what separates effective engineers from interchangeable tool operators. We advance an evidence-backed position that soft skills are substantially more critical in the AI age than before, and we analyze which of ten core competencies are appreciating fastest and why. Following the Synthetic Knowledge Synthesis (SKS) methodology, we examine 1,425 Scopus records (1983-2027; relative recall RI = 0.95 against 100 seed papers), combining VOSviewer mapping with trajectory profiling across ten soft skills (comparing 2015-2022 vs. 2023-2026 annual rates and GenAI vs. classical AI prevalence). Although 64.0% of records appeared in 2023-2027, research attention is sharply uneven. Four verification and co-creation capabilities lead GenAI acceleration: critical thinking (14.6x annual velocity; 3.22x GenAI 
    
[^42]: 《以代码对话：关于人类与大语言模型在编写与审查代码中的对话的系统综述》

    Talking in Code: A Systematic Review of Human-LLM Conversation in Writing and Reviewing Code

    [https://arxiv.org/abs/2612.25272](https://arxiv.org/abs/2612.25272)

    本文系统综述了181篇关于开发者与大语言模型在代码编写和审查中交流的研究，提出了四套可复用的结构化框架，包括对话解剖模型和涵盖意图形成、解释、共同基础、控制与信任四类故障的十五种对话失败分类法。

    

    自然语言对话已成为与源代码交互的工作界面：开发者如今在聊天面板、编辑器、拉取请求和智能体控制台中指导、引导和纠正大语言模型。我们系统综述了关于开发者在编写和审查代码时如何与大语言模型沟通的研究。从四个数字图书馆检索到的3,526条独特记录，辅以前向和后向滚雪球检索，我们选取并分析了2022年至2026年中发表的181篇同行评审的原始研究，每篇研究均按60个提取字段进行编码。该综述贡献了四个可复用的结构：T1是开发者-模型对话的解剖框架，统一了该领域使用的单元、结构和话步词汇；T2是十五种对话失败的分类法，归纳为四大类故障：意图形成、解释、共同基础、以及控制与信任；T3编目了十三种机制……

    arXiv:2612.25272v1 Announce Type: new  Abstract: Natural language conversation has become a working interface to source code: developers now instruct, steer, and correct large language models in chat panels, editors, pull requests, and agent consoles. We systematically reviewed studies of how developers and large language models communicate when writing and reviewing code. From 3,526 unique records retrieved across four digital libraries, complemented by backward and forward snowballing, we select and analyze 181 peer-reviewed primary studies published between 2022 and mid-2026. Each is coded against sixty extraction fields. The synthesis contributes four reusable structures. T1 is an anatomy of developer-model dialogue that reconciles the units, structures, and move vocabularies used across the field. T2 is a taxonomy of fifteen conversational breakdowns in four macro-failures: intent formation, interpretation, common ground, and control and trust. T3 catalogues thirteen mechanism cla
    
[^43]: Legate：面向AI集成软件的信任边界一致性测试

    Legate: Trust-Boundary Conformance Testing for AI-Integrated Software

    [https://arxiv.org/abs/2612.25269](https://arxiv.org/abs/2612.25269)

    Legate提出了一种专家驱动的测试框架，通过将AI集成系统重构为信任边界图，并将OWASP和NIST等政策标准转化为可机器验证的谓词，实现对AI集成软件从单次模型调用到自主智能体的自动化政策合规评估。

    

    AI正被整合进高风险、面向公众的软件中，其速度远超安全保障能力所能跟上的程度，而监管AI的政府所制定的政策既无法实施也无法大规模验证。我们提出了Legate，这是一个专家驱动、仅生成报告的测试框架，它通过将AI集成系统——从单次模型调用到自主智能体——重构为信任边界图，并依据政策对该图进行认证，从而对系统进行评估。Legate包含五个层次：它识别不可信内容或特权权限进入系统的安全边界；通过编码智能体从设计和/或代码中提取这些边界，将其编译为有向信任边界图，并对规格不足的组件进行反思分析及按严重程度排序的未知项标记；将OWASP（LLM与智能体Top 10）和NIST（AI RMF）的控制措施转化为图上可机器验证的谓词；编排现有工具——garak、promptfoo、AgentDojo、静态……

    arXiv:2612.25269v1 Announce Type: new  Abstract: AI is being integrated into high-stakes, citizen-facing software faster than it can be assured, and the governments regulating it write policy they can neither implement nor verify at scale. We present Legate, an expert-driven, report-only harness that assesses an AI-integrated system -- from a single model call to an autonomous agent -- by reconstructing it as a trust-boundary graph and certifying that graph against policy. Legate has five layers. It identifies the security boundaries where untrusted content or privileged authority crosses into the system; compiles them into a directed trust-boundary graph, derived from design and/or code by a coding agent, with reflexion analysis and severity-ranked unknowns for under-specified components; translates controls from OWASP (the LLM and Agentic Top 10) and NIST (the AI RMF) into machine-checkable predicates over the graph; orchestrates existing tools -- garak, promptfoo, AgentDojo, static 
    
[^44]: 唤醒由 Harness 调用的智能体：子进程中的阻塞式接收，以及改用轮询方式的 Token 代价

    Waking a Harness-Invoked Agent: A Blocking Receive in a Child Process and the Token Cost of Polling Instead

    [https://arxiv.org/abs/2612.25264](https://arxiv.org/abs/2612.25264)

    本文提出以子进程中一个阻塞式接收的小型 C 程序作为唤醒原语，使由 Harness 调用的语言模型智能体在等待消息期间零开销、收到消息即退出并触发调用，从而避免模型轮询日志时每次激活都按整个上下文计费的巨大 Token 开销。

    

    arXiv:2612.25264v1 公告类型：新论文。由命令行 Harness 运行的语言模型智能体只在 Harness 调用它时才存在：在两次运行之间，没有进程、没有套接字、也没有事件循环可以向其传递消息。在一台机器上协调多个这样的智能体，通常交由队列、消息代理或智能体间协议来处理，而这些机制都是向正在运行的消费者投递消息。缺失的基本原语是一个“唤醒”机制，我们给出了一个：子进程中的阻塞式接收。智能体在共享日志上驻留一个小型 C 程序；该程序在 inotify 监视上休眠，等待期间不消耗任何资源，当属于自己座位的消息到达时退出——这正是 Harness 已经能够转化为一次调用的唯一信号。替代方案是让模型自行轮询日志，但每次轮询都要付出一次激活的代价，且每次激活无论是否命中缓存都要按整个上下文计费。我们在两个模型上对此进行了测量：每个轮询间隔的计费 Token 数都等于整个上下文长度，其中几乎全部是缓存读取，因此一个空闲的座位（原文摘要在此处截断）……

    arXiv:2612.25264v1 Announce Type: new  Abstract: A language-model agent run by a command-line harness exists only while the harness invokes it: between turns there is no process, no socket and no event loop to deliver a message to. Coordinating several such agents on one machine is usually handed to a queue, a broker or an inter-agent protocol, which deliver to a running consumer. The missing primitive is a wakeup, and we give one: a blocking receive in a child process. The agent parks a small C program on a shared log; the program sleeps on an inotify watch, costs nothing while it waits, and exits when a message for its seat arrives, which is the one signal a harness already turns into an invocation. The alternative, the model polling the log itself, costs one activation per poll, and every activation is billed for the whole context, cached or not. We measure that on two models: billed tokens per poll equal the context at every interval, almost all of them cache reads, so an idle seat
    
[^45]: 更努力思考，而非更高温度？大语言模型单元测试生成中的温度与推理努力

    Think harder, not hotter? Temperature and reasoning effort in LLM unit test generation

    [https://arxiv.org/abs/2612.25263](https://arxiv.org/abs/2612.25263)

    该论文通过对107个真实bug生成41,730个测试的大规模实验发现，在LLM单元测试生成中温度参数影响甚微，而提高推理努力级别的收益更为显著——最高推理级别可将历史bug检测能力提升1.8至4.2倍，并在多数模型上同时改善全部六项测试质量指标。

    

    背景：使用大语言模型生成单元测试需要选择温度参数，对于推理模型还需选择推理努力（effort）级别。现有研究通常固定第一个参数，忽略第二个参数，并且仅通过覆盖率或变异分数来评判测试质量。目标：我们测量这两个参数对六种结果的影响：行覆盖率、分支覆盖率、变异分数、通过率，以及对历史bug的检测能力——包括基于整个文件（严格模式）或基于修复后代码通过测试（绿色模式）两种口径。方法：六个模型为107个BugsInPy单函数bug生成了41,730个测试，温度在0.0至1.0之间变化，并在四个模型上改变推理努力级别。提示中展示的是已修复的代码，因此bug检测即意味着捕捉回归。结果：温度参数大多影响甚微：经校正后，36个线性效应中仅有5个保持显著，且都是两个模型上3到7个百分点的下降。推理努力的影响更大。与不使用推理相比，其最高级别在四个模型中的三个上改善了全部六种结果，并将严格bug检测能力提高1.8至4.2倍，主要通过更……（原文截断）

    arXiv:2612.25263v1 Announce Type: cross  Abstract: Context: Unit-test generation with large language models means choosing a temperature and, for reasoning models, an effort level. Studies usually fix the first, omit the second, and judge tests by coverage or mutation score. Objective: We measure their effect on six outcomes: line and branch coverage, mutation score, pass rate, and historical-bug detection on whole files (strict) or tests passing on fixed code (green). Method: Six models produced 41,730 generations for 107 single-function BugsInPy bugs, varying temperature (0.0-1.0) and, on four models, effort. Prompts show fixed code, so detection means catching regressions. Results: Temperature mostly matters little: after correction, five of 36 linear effects remain, all 3- to 7-point declines on two models. Reasoning matters more. Over no reasoning, its highest level improves all six outcomes on three of four models and multiplies strict detection by 1.8-4.2, mostly through cleaner
    
[^46]: Zero：跨智能体与工具的长期数学研究编程框架

    Zero: Programming Long-Horizon Mathematical Research Across Agents and Tools

    [https://arxiv.org/abs/2612.25223](https://arxiv.org/abs/2612.25223)

    ZERO 提出了一个将长期数学研究表示为可执行工作流的新框架，由元智能体构建修订、在多智能体与数学工具间执行，成功证明了开放离散装箱实例的最优性并推进了几乎着色等问题的最先进水平。

    

    我们提出了 ZERO，一个用于编程化长期数学研究的新框架。ZERO 将研究过程表示为可执行的工作流。一个元智能体负责构建和修订这些工作流，而运行时则跨多个智能体和数学工具执行它们。研究者可以从一个问题出发，提供过程性知识，或者增强一个已有的研究系统。ZERO 将现有系统的工作流提升为可执行表示，其中各个阶段可以被修改、重新分配给不同的资源，或通过新能力进行扩展。在四项研究中，ZERO（i）证明了一个此前未决的离散装箱实例的最优性，并为超过 15 个相关变体找到了新颖的构造；（ii）改进了平面五色几乎着色问题的最先进水平，将移除比例从此前最先进的 3.74% 进一步降低。

    arXiv:2612.25223v1 Announce Type: cross  Abstract: We introduce $\textsc{Zero}$, a new framework for programming long-horizon mathematical research. $\textsc{Zero}$ represents research procedures as executable workflows. A meta-agent constructs and revises these workflows, while a runtime executes them across agents and mathematical tools. Researchers can start from a problem, provide procedural knowledge, or augment an existing research system. $\textsc{Zero}$ lifts an existing system's workflow into its executable representation, where the different stages can be modified, reassigned to different resources, or extended with new capabilities. Across four studies, $\textsc{Zero}$ (i) proves optimality of a previously open discrete-packing instance and finds novel constructions for more than 15 related variants; (ii) improves the state of the art for the five-color almost-coloring problem of the plane, lowering the removed fraction from the previous state-of-the-art value of 3.74 % to b
    
[^47]: PDF Looker Pro：一个开源的可标注 PDF 阅读器与文档编辑器

    PDF Looker Pro: an open-source annotating PDF reader and document editor

    [https://arxiv.org/abs/2612.25222](https://arxiv.org/abs/2612.25222)

    本文介绍了开源桌面 PDF 阅读器与编辑器 PDF Looker Pro，其 PDF 层用 TypeScript 从零编写、仅依赖 pdf.js 渲染引擎，并总结了实现直接写入 PDF 的注释与编辑功能时必须遵守的三个关键不变量。

    

    便携式文档格式阅读器数量众多，但能够直接写入 PDF 本身（而非在其旁边保存注释）的开源阅读器却很少：大多数要么只是渲染页面并将注释保存在附属文件中，要么依赖大型商业级引擎。本文介绍了 PDF Looker Pro，这是一个桌面 PDF 阅读器、注释工具和页面编辑器，其 PDF 层完全用 TypeScript 从零编写，其唯一的运行时依赖是 pdf.js 渲染引擎。我们报告的是工程实践而非新算法，因为这类系统中有趣的失败之处在于那些既易于表述又易于违反的不变量。本文详细考察了其中三个：增量注释写入器必须按照“现有减去被替换，加上新增”的方式重建页面的 /Annots 数组，否则每次保存时都会重复所有注释并复活所有已删除的注释；全文档重写必须具体化页面此前继承的属性，否则在扁平化页面树时会……（摘要在此处被截断）

    arXiv:2612.25222v1 Announce Type: cross  Abstract: Portable Document Format (PDF) readers are abundant, but open-source readers that write into a PDF rather than beside it are not: most either render the page and keep annotations in a sidecar, or depend on a large commercial-grade engine. This paper describes PDF Looker Pro, a desktop PDF reader, annotator and page editor whose PDF layer is written from scratch in TypeScript and whose only runtime dependency is the pdf.js rendering engine. We report the engineering rather than a new algorithm, because the interesting failures in this kind of system are invariants that are easy to state and easy to violate. Three are examined in detail: an incremental annotation writer must rebuild a page's /Annots from ``existing minus replaced, plus new'' or it will duplicate every annotation on every save and resurrect every deleted one; a whole-document rewrite must materialise attributes a page previously inherited, or flattening the page tree sile
    
[^48]: 一种面向机器学习论文复现的自我改进评分标准生成智能体

    A Self-Improving Rubric-Generation Agent for Machine Learning Paper Reproduction

    [https://arxiv.org/abs/2612.25198](https://arxiv.org/abs/2612.25198)

    该论文提出了一种无需人工设计提示词、能够从经验中自我改进的评分标准生成智能体，通过在固定模型权重下由编辑器迭代修订共享生成策略，并经综合目标的验证门控筛选，自动化生成用于评估机器学习论文复现的层次化评分标准。

    

    在长周期科学工作流上评估智能体，需要详细的、任务特定的评判标准来认可有意义的中间进展。PaperBench 通过专家编写的层次化评分标准为机器学习论文复现提供了此类标准，但创建这些标准成本高昂且难以规模化。评分标准生成智能体可以自动化这一过程，但其质量通常依赖于人工设计的提示词和工作流。我们探究这样的智能体能否转而从经验中实现自我改进。从一个最简单的单次生成器出发，一个编辑器在保持模型权重固定的情况下，对共享的生成策略提出修订。验证门控只接受那些在综合目标上有所提升的候选方案，该目标结合了 Code Development 预测分数校准、完整评分标准对论文衍生需求的覆盖率，以及 Code Development 匹配叶节点一致性。被选中的智能体在冻结后于留出的论文上进行评估。

    arXiv:2612.25198v1 Announce Type: new  Abstract: Evaluating agents on long-horizon scientific workflows requires detailed, task-specific criteria that credit meaningful intermediate progress. PaperBench provides such criteria for machine learning paper reproduction through expert-written hierarchical rubrics, but creating them is expensive and difficult to scale. A rubric-generation agent could automate this process, yet its quality would ordinarily depend on a manually designed prompt and workflow. We ask whether such an agent can instead improve itself from experience. Starting from a minimal single-pass generator, an editor proposes revisions to its shared generation policy while keeping model weights fixed. A validation gate accepts only candidates that improve an objective combining Code Development projected score calibration, full rubric paper-derived requirement coverage, and Code Development matched-leaf agreement. The selected agent is frozen before evaluation on papers held 
    
[^49]: 委托时代的软件工程

    Software Engineering in the Age of Delegation

    [https://arxiv.org/abs/2612.25195](https://arxiv.org/abs/2612.25195)

    论文提出将工程重新定义为“在承担后果责任的同时对重大系统实施知情控制”，并据此重新设计本科软件工程课程，把教学重点从亲手编码实现转向工程决策判断与对AI编程智能体委托工作的管理。

    

    编程智能体日益承担软件实现工作，这对软件工程教育应当教什么、评什么提出了挑战。我们提出将工程定义为：在承担系统后果责任的同时，对具有重大影响的系统实施知情的控制。这一定义将教育重点从执行具体实现，转向对重大决策进行判断以及管理被委托的工作。我们在一所美国大型研究密集型大学重新设计的本科软件工程课程中（115名学生）将这些重点付诸实施。学生学习通过过程、需求、规格说明、架构、设计与验证来做出并论证工程决策，然后使用模型和控制手段来管理委托工作。一个开放式的、由规范驱动的项目要求各团队协商共享的规格说明，独立实现并交叉测试各自的系统，同时口试……（摘要原文在此处截断）

    arXiv:2612.25195v1 Announce Type: cross  Abstract: Coding agents increasingly perform software implementation, challenging what software engineering education should teach and assess. We propose defining engineering as exercising informed control over consequential systems while accepting responsibility for their outcomes. This definition shifts educational priorities from performing implementation to exercising judgment over consequential decisions and governing delegated work. We operationalize these priorities in a redesigned undergraduate software engineering course enrolling 115 students at a large U.S. research-intensive institution. Students learn to make and defend engineering decisions through process, requirements, specification, architecture, design, and validation, then use models and controls to govern delegation. An open-ended, regulation-driven project requires teams to negotiate shared specifications and independently implement and cross-test their systems, while oral e
    
[^50]: AI Defenders：用于在 Code Defenders 中练习变异测试的大型语言模型对手

    AI Defenders: Large Language Model Opponents for Practising Mutation Testing in Code Defenders

    [https://arxiv.org/abs/2612.25184](https://arxiv.org/abs/2612.25184)

    该研究将大型语言模型作为攻击者和防御者集成到变异测试游戏 Code Defenders 中，对照实验表明 LLM 防御者的覆盖率和变异得分优于学生，LLM 攻击者与学生表现相当，从而为软件测试学习提供了可靠且均衡的 AI 对手。

    

    Code Defenders 是一款变异测试游戏，学生通过相互对抗来练习编写测试和变异体。这种互动方式让学习软件测试变得有趣，但同时也产生了对合适对手的依赖：学生在自主学习时需要其他玩家，而教师则需要班级游戏中对抗的队伍保持活跃与均衡。为了解决这一问题，我们将大型语言模型（LLM）作为攻击者和防御者集成到 Code Defenders 中。虽然生成测试是 LLM 的常见应用场景，但这并不足以使它们成为有意义的游戏玩家。因此，我们在一项包含 24 名本科生的对照研究中评估了由 gpt-5.2 驱动的 LLM 玩家，每位学生分别与另一名学生进行一场游戏，并与一个 LLM 对手进行一场游戏。结果表明，LLM 防御者获得了比学生防御者更高的覆盖率和变异得分，而 LLM 攻击者的表现则基本与学生攻击者持平。

    arXiv:2612.25184v1 Announce Type: cross  Abstract: Code Defenders is a mutation testing game in which students practise writing tests and mutants by competing against each other. This interaction makes learning about testing engaging, but it also creates a dependence on suitable opponents: students need other players for self-study, and instructors need class games where opposing teams remain active and balanced. To address this problem, we integrated Large Language Models (LLMs) as attackers and defenders into Code Defenders. Generating tests is a common use case for LLMs, but that does not make them meaningful players. We therefore evaluated the LLM players, driven by gpt-5.2, in a controlled study with 24 undergraduate students, where each student played one game against another student and one game against an LLM opponent. LLM defenders achieved higher coverage and mutation scores than student defenders, while LLM attackers largely matched student attackers. Attackers reported more
    
[^51]: 企业级网络旅程中布局优化的闭环可观测性与推理

    Closed-Loop Observability and Reasoning for Layout Optimization in Enterprise Web Journeys

    [https://arxiv.org/abs/2612.25175](https://arxiv.org/abs/2612.25175)

    Coral系统将零代码浏览器遥测与LLM驱动的分析相结合，无需应用团队进行代码插桩即可观测企业数字旅程中的用户摩擦点，并自动生成保持品牌一致性的UI优化建议，使重新设计页面的综合评分比基线高出5.38%。

    

    arXiv:2612.25175v1 公告类型：cross。摘要：企业数字旅程（如开户流程）存在较高的用户流失率，在缺乏针对性可观测性数据和跨团队协作的情况下，这些问题难以诊断。我们提出了Coral，一个能够观察客户交互并提出界面改进建议的系统，且无需应用团队对其代码进行插桩。Coral将零代码浏览器遥测与LLM驱动的分析相结合，用于识别用户摩擦点、可视化数字流程，并生成保持品牌一致性的UI优化建议。我们在一个开户流程上，通过基于盲测的LLM成对比较方法，对生成的重新设计页面及其对应的基线页面进行了评估。评估结果表明，在清晰度、减少摩擦和视觉吸引力等相关标准上，Coral重新设计的页面综合评分比基线高出5.38%。这些结果为……提供了初步证据（原文摘要在此处截断）。

    arXiv:2612.25175v1 Announce Type: cross  Abstract: Enterprise digital journeys like account-opening flows suffer from high abandonment rates that are difficult to diagnose without tailored observability data and cross-team coordination. We present Coral, a system that observes customer interactions and proposes interface improvements without requiring application teams to instrument their code. Coral combines zero-code browser telemetry with LLM-driven analysis to identify user friction points, visualize digital flows, and generate UI optimization recommendations that maintain brand conformance. We evaluate our system on an account-opening flow using blinded LLM-based pairwise comparisons of the generated redesigns and their corresponding baseline pages. Our evaluation shows that Coral's redesigned pages achieve 5.38% higher aggregate evaluation scores than the baseline across criteria related to clarity, reduced friction, and visual appeal. These results provide initial evidence that 
    
[^52]: 《让我们招募所有人：迈向更具包容性的软件工程教育营销》

    Let's Get Them All: Towards More Inclusive Marketing of Software Engineering Education

    [https://arxiv.org/abs/2612.25165](https://arxiv.org/abs/2612.25165)

    本研究揭示了芬兰软件工程教育项目如何通过强调平等、可及性和灵活学习路径的包容性营销策略来吸引女性及代表性不足群体，且教职人员自发开展的营销活动能有效补充官方招生宣传。

    

    为了提高女性及其他代表性不足群体在软件行业中的比例，应当关注如何将这些群体招募到相关的高等教育项目中。现代的招生营销旨在塑造该领域多方面且真实的形象，并触达更多元化的目标群体。本研究试图了解芬兰的软件工程学习项目在官方大学品牌建设和招生工作之外，如何运用不同的包容性营销策略。在多样性方面，研究结果特别强调了平等、可及性以及能够兼顾学生不同背景的灵活学习路径。参与者认为，发展和推广多样性营销对于提升该领域的吸引力和可及性非常重要。研究结果表明，由软件工程项目的教职人员开展的营销活动对官方招生宣传形成了有效补充。

    arXiv:2612.25165v1 Announce Type: cross  Abstract: To increase the representation of women and other underrepresented groups in the software industry, attention should be paid to how these groups are recruited into relevant higher education programmes. Modern student recruitment marketing aims to create a multifaceted yet realistic picture of the field and to reach more diverse target groups. We seek to understand how SE study programmes in Finland utilise different inclusive marketing strategies alongside the official university branding and student recruitment. With regard to diversity, the results particularly emphasised equality, accessibility, and flexible study pathways that take into account students' different backgrounds. Participants viewed the development and promotion of diversity marketing as important for increasing the field's appeal and accessibility. The results show how marketing run by software engineering programme staff and faculty members complements official stud
    
[^53]: CLI优先：智能体对接口的认知比其协议更重要

    CLI-First: What an Agent Knows About an Interface Matters More Than Its Protocol

    [https://arxiv.org/abs/2612.25155](https://arxiv.org/abs/2612.25155)

    本文提出“CLI优先”开发理念——功能必须通过产品命令行界面验证才算完成，并通过704次实验证明智能体对接口的认知程度比采用何种协议（CLI还是MCP）对任务成本的影响更大。

    

    编码智能体现在正在构建和运行它们所接触的大部分软件，主要是通过终端完成的。我们提出“CLI优先”开发理念：一个功能只有当它能通过产品的命令行界面（CLI）正常工作时才算完成，并且该CLI是检验其他客户端的参考客户端。在一个采用该规则的个人金融产品中，覆盖率一度落后，直到设置专门阶段才得以恢复；而智能体通过CLI的一次执行发现了一个仅在Web路径上有效的安全控制。随后我们检验了一个流行的观点：CLI对智能体而言比模型上下文协议（MCP）服务器成本更低。在针对同一产品的704次运行实验中，我们改变了协议类型、智能体对接口的了解程度，以及它是否能够组合操作。结果表明，知识比协议更重要。在依赖步骤链条上，通过帮助文档自学CLI的智能体，其成本是使用精心策划的MCP服务器的智能体的1.6到2倍，而具有紧凑（摘要在此处被截断）

    arXiv:2612.25155v1 Announce Type: cross  Abstract: Coding agents now build and operate much of the software they touch, mostly from a terminal. We propose CLI-first development: a capability is done only when it works from the product's command-line interface (CLI), and that CLI is the reference client against which the other clients are checked. In a personal-finance product that adopted the rule, coverage fell behind until a dedicated phase restored it, and an agent's pass through the CLI found a safety control that held only on the web path. We then test a popular claim: that CLIs cost agents less than Model Context Protocol (MCP) servers. In 704 runs on one product, we varied the protocol, what the agent knew about the interface, and whether it could compose operations. Knowledge mattered more than protocol. On chains of dependent steps, agents that learned the CLI from its help cost 1.6 to 2 times as much as agents given the curated MCP server, while a composed CLI with a compact 
    
[^54]: Deep Monkey Studio：一个面向可编程3D世界的AI原生平台

    Deep Monkey Studio: An AI-Native Platform for Programmable 3D Worlds

    [https://arxiv.org/abs/2612.25151](https://arxiv.org/abs/2612.25151)

    本文提出了Deep Monkey Studio这一AI原生平台，通过融合模块化引擎、可编程场景与工具驱动的智能体，并借助执行契约、工具网关和持久化检查点等机制，使AI智能体能够在可执行、可反馈的环境中持续构建和运营3D世界。

    

    AI辅助的3D创作需要具有数据、行为和运行时状态的可寻址对象，以及来自执行过程的反馈。我们提出了Deep Monkey Studio，这是一个AI原生平台，结合了模块化引擎、可编程场景和工具驱动的智能体。该平台连接了工程与3D模型、实时数据、2D/3D编辑、脚本、插件、领域计算、物理仿真以及跨平台交付，使3D世界成为一个可以随时间持续构建和运营的环境。Deep Engine提供WebGPU渲染、可编程材质、渲染图调度、共享资源预算以及浏览器/原生执行接口。资产、场景和执行契约将这些能力连接到编辑器和智能体；智能体通过工具网关、修订检查、回执和持久化检查点进行操作。我们阐述了从Vibe Coding（氛围编程）到Vibe World（氛围世界）的设计动机，并使用工业场景来说明……

    arXiv:2612.25151v1 Announce Type: cross  Abstract: AI-assisted 3D creation requires addressable objects with data, behavior, and runtime state, together with feedback from execution. We present Deep Monkey Studio, an AI-native platform combining a modular engine, programmable scenes, and tool-driven agents. The platform connects engineering and 3D models, live data, 2D/3D editing, scripts, plugins, domain computation, physical simulation, and cross-platform delivery, making a 3D world an environment that can be constructed and operated over time. Deep Engine provides WebGPU rendering, programmable materials, render-graph scheduling, a shared resource budget, and browser/native execution interfaces. Asset, scene, and execution contracts connect these capabilities to editors and agents; agents operate through a tool gateway, revision checks, receipts, and persistent checkpoints. We articulate the design motivation from Vibe Coding to Vibe World and use industrial scenes to explain the in
    
[^55]: AIRun（预印本）：一个面向故障驱动式 MCP 工具演进的生产级框架

    Preprint Open AIRun: A Production Framework for Failure-Driven MCP Tool Evolution

    [https://arxiv.org/abs/2612.21382](https://arxiv.org/abs/2612.21382)

    AIRun 是一个服务 eBay 消息基础设施的生产级 MCP 服务器，基于六个月运营经验提炼出“插桩—观察—诊断—修复—验证”的可复用故障驱动工程闭环，以针对 LLM 智能体调用工具时的特有失败模式持续演进 MCP 工具设计。

    

    AIRun 是一个生产环境中的数据访问服务器，它通过模型上下文协议（MCP）暴露 eBay 消息基础设施的可观测性能力，供一个由值班工程师使用的、基于大语言模型（LLM）的事故调查智能体调用。我们报告了构建与运营 AIRun 六个月的生产实践经验。部署过程中暴露出一系列在传统面向人类用户的 API 工作流中不易察觉、但会反复出现的智能体特有失败模式：智能体遗漏关键的查询约束条件、误解含义模糊的模式描述，以及在超时时静默失败。针对这些问题，我们通过一个可复用的工程闭环——插桩、观察、诊断、修复、验证——对 AIRun 进行持续演进，每当新故障出现时便重复该循环，并将其落实为五个部署里程碑：对工具使用进行插桩以提升智能体的可见性、按根因归类编目反复出现的故障、借助反模式示例迭代工具描述、为长时间运行的查询引入异步执行机制，以及……（原文摘要在此处截断）

    arXiv:2612.21382v1 Announce Type: cross  Abstract: AIRun is a production data-access server exposing observability capabilities for eBay's messaging infrastructure through the Model Context Protocol (MCP), used by an existing LLM-based incident investigation agent operated by on-call engineers. We report six months of production experience building and operating AIRun. Deployment exposed recurring agent-specific failure modes less visible in conventional human-facing API workflows: agents omitted critical query constraints, misinterpreted ambiguous schema descriptions, and failed silently on timeout. In response, we evolved AIRun through a reusable engineering loop - instrument, observe, diagnose, remediate, verify - repeated as new failures surface, applied as five deployment milestones: instrument tool use for agent visibility, catalog recurring failures by root cause, evolve tool descriptions with anti-pattern examples, introduce asynchronous execution for long-running queries, and 
    
[^56]: 超越评判结果：利用规范驱动的证据强化LLM代码评审者

    Beyond the Verdict: Strengthening LLM Code Judges with Specification-Driven Evidence

    [https://arxiv.org/abs/2612.21269](https://arxiv.org/abs/2612.21269)

    提出了一种无需训练的TopDown方法（TDM），通过让规范预测智能体与代码追踪智能体在不接触对方答案的条件下进行双向反馈和可靠性加权的差异分析，利用规范驱动的证据增强LLM代码评审者识别细微功能缺陷的能力。

    

    无参考的大语言模型（LLM）评审者可以在无需执行代码、测试套件或参考实现的情况下评估代码的正确性。然而，由于它们依赖对候选程序的解读，容易忽视细微的功能缺陷。受感知决策和自顶向下程序理解的启发，我们提出了TopDown方法（TDM），这是一种无需训练的方法，通过规范驱动的证据来强化现有的LLM代码评审者。TDM将预期程序行为与模拟执行相分离：仅基于规范的智能体为具体输入预测预期输出，而代码追踪智能体在不实际执行程序的情况下推断相应的程序输出。当两者出现差异时，会触发双向反馈机制，使双方在无法访问对方答案的情况下重新评估各自的输出。持续存在的差异会根据其估计的可靠性进行加权，并纳入评审者的原始……

    arXiv:2612.21269v1 Announce Type: cross  Abstract: Reference-free large language model (LLM) judges assess code correctness without execution, test suites, or reference implementations. However, their reliance on interpreting candidate programs makes them susceptible to overlooking subtle functional defects. Inspired by perceptual decision-making and top-down program comprehension, we propose the TopDown method (TDM), a training-free approach that strengthens existing LLM code judges through specification-driven evidence. TDM separates expected program behavior from simulated execution: specification-only agents predict expected outputs for concrete inputs, while code-tracing agents infer the corresponding program outputs without execution. Discrepancies trigger bidirectional feedback, allowing both sides to reassess their outputs without access to the opposing answer. Persistent discrepancies are weighted according to their estimated reliability and incorporated into the judge's origi
    
[^57]: 安全真的安全吗？检测 Rust 库 crate 中不安全函数调用的不健全封装

    Is Safe Really Safe? Detecting Unsound Encapsulation of Unsafe Function Calls in Rust Library Crates

    [https://arxiv.org/abs/2612.19207](https://arxiv.org/abs/2612.19207)

    本文提出全自动工具 ruKLEE，利用大语言模型从文档注释中提取安全契约，并通过字段依赖引导的组合符号执行，自动检测 Rust 库 crate 中不健全的 unsafe 函数调用封装，从而发现隐藏在安全 Rust 代码背后的内存错误风险。

    

    Rust 开发者通常使用库 crate 来构建应用程序，因此应用程序的内存安全性取决于这些 crate 如何实现其安全 API。当某个安全 API 调用不安全函数时，该 crate 必须在其 API 被 Rust 安全代码允许的每一次使用中都遵守被调用方的安全契约。不健全的封装可能使 Rust 应用程序暴露于内存错误之中，即使这些应用程序完全是用安全 Rust 编写的。本文提出了 ruKLEE，一个用于检测 Rust crate 中不安全调用封装缺陷的全自动工具。ruKLEE 使用大语言模型（LLM）从不安全函数的文档注释中提取安全契约，并将其转换为领域特定语言（DSL）。ruKLEE 将每个 DSL 规范中的实体映射到各调用点的程序值，并生成捕捉契约违规的符号约束。随后，ruKLEE 利用字段依赖引导的组合符号执行来（摘要在此处被截断）。

    arXiv:2612.19207v1 Announce Type: cross  Abstract: Rust developers routinely use library crates to build applications, whose memory safety thus depends on how those crates implement their safe APIs. When a safe API calls an unsafe function, the crate must uphold the callee's safety contracts for every use of its APIs permitted by safe Rust. Unsound encapsulation can expose Rust applications to memory errors even when the applications are written entirely in safe Rust.   This paper presents ruKLEE, a fully automated tool for detecting unsound encapsulation of unsafe calls in Rust crates. ruKLEE uses a large language model (LLM) to extract safety contracts from unsafe functions' documentation comments and translate them into a domain-specific language (DSL). ruKLEE maps the entities in each DSL specification to program values at each call site and generates a symbolic constraint capturing contract violations. ruKLEE then uses field-dependence-guided compositional symbolic execution to fi
    
[^58]: 一种用于学位规定的资源演算

    A Resource Calculus for Degree Regulations

    [https://arxiv.org/abs/2612.08776](https://arxiv.org/abs/2612.08776)

    该论文提出了一个形式化的学位规定演算，将学分视为可消耗资源、将成就视为只读属性，用基于足迹的分离合取排除重复计数，并证明了记录扩展下的满足性保持和课程细化的可靠性等性质。

    

    学位规定了获得学位所需的学术要求。教务人员对它们进行解释，学生信息系统将其编码为审核规则，学生也依据它们进行规划。即便如此，它们很少被赋予形式化语义，而且据我们所知，关于它们的一般性质从未被证明过。我们提出了一种针对学位规定的演算，其中学分是一种由要求所消耗的资源，而成就是学生记录与学生背景的一种属性，它只被读取而不被消耗。要求通过基于足迹的分离合取进行组合，从而排除重复计算。一项规定将其 coursework（课程要求）表述为要求，并在旁边标注它所读取的成就，这些成就不占用足迹，因此是否满足它们并不取决于学分如何被消耗。我们证明了：当记录被扩展时，满足性得以保持；用课程对规定进行细化是可靠的；以及注册……（注：原摘要在此处被截断）

    arXiv:2612.08776v1 Announce Type: cross  Abstract: Degree regulations specify the academic requirements for a degree. Registrars interpret them, student information systems encode them as audit rules, and students plan by them. Even so, they are seldom given a formal semantics, and, to our knowledge, no general property of them has been proved. We present a calculus for degree regulations in which credit is a resource that a requirement consumes, whereas an achievement is a property of the record and the student's background that is read without being consumed. Requirements are combined with a separating conjunction over footprints, which rules out double counting. A regulation states its coursework as requirements and names beside them the achievements it reads, which take no footprint, so meeting them does not depend on how credit is consumed. We prove that satisfaction is preserved when a record is extended, that refinement of a regulation by a curriculum is sound, and that register
    
[^59]: 不要过度工程化：AI编程代理写了太多代码，而一段简短的提示词可以减少这一现象

    Don't Over-Engineer It: AI Coding Agents Write Too Much Code, and a Short Prompt Reduces It

    [https://arxiv.org/abs/2612.04613](https://arxiv.org/abs/2612.04613)

    该论文首次将AI编程代理的“过度工程化”现象形式化，提出过度工程化评分（OES）指标体系，发现这一现象在SWE-bench Verified上普遍存在且与更低的问题解决率相关，并证明仅需一段简短的系统提示词约束即可有效减少代理生成的不必要代码。

    

    AI编程代理经常生成正确的解决方案，但其中包含远超所需数量的代码，添加了任务要求之外的、未被要求的测试、文档、重构和错误处理。我们将这一现象正式定义为“过度工程化”，并引入过度工程化评分（Over-Engineering Score, OES）——一组将代理补丁的大小和位置与参考解决方案进行比较的指标。通过分析SWE-bench Verified上来自14个公开代理的6,790个代理-任务对，我们发现过度工程化现象普遍存在（取决于代理不同，中位数OES介于参考大小的0.67倍至8.20倍之间），且1-1.5倍参考大小的“最佳区间”具有最高的问题解决率（59.6%，而超过10倍的补丁仅为34.8%），这一关联在控制难度后依然成立。一段简短的系统提示词约束——告诉代理进行最小化修改，不要添加测试、文档、类型注解和错误处理……（摘要原文在此处截断）

    arXiv:2612.04613v1 Announce Type: cross  Abstract: AI coding agents routinely produce correct solutions that include far more code than necessary, adding unrequested tests, documentation, refactoring and error handling beyond what the task requires. We formalize this phenomenon as over-engineering and introduce the Over-Engineering Score (OES), a family of metrics comparing the size and location of an agent's patch with the reference solution. Analyzing 6,790 agent--task pairs from 14 public agents on SWE-bench Verified, we find that over-engineering is pervasive (median OES between 0.67 and 8.20$\times$ the reference size, depending on the agent) and that a "Goldilocks zone" of 1--1.5$\times$ the reference has the highest resolution rate (59.6% vs. 34.8% for patches above 10$\times$), an association that persists under difficulty controls. A short system-prompt constraint that tells the agent to make the minimal change and not to add tests, documentation, type annotations, error handl
    
[^60]: SoK（知识的系统化）：通用准则产品评估中的失效模式——失效分类法与可评估性设计指南

    SoK: Failure Modes in Common Criteria Product Evaluation - A Taxonomy and Design-for-Evaluability Guidance

    [https://arxiv.org/abs/2610.10644](https://arxiv.org/abs/2610.10644)

    本文从评估者的操作视角出发，对通用准则（CC）产品评估中反复出现的跨厂商失效模式进行了系统化梳理，构建了失效模式分类法，并提供了面向可评估性的设计指南。

    

    通用准则（Common Criteria，CC；ISO/IEC 15408）是评估 IT 产品安全性的主要国际框架，其证书是政府、国防和受监管行业采购的准入门槛。然而，评估过程经常停滞、失败，或产出的证书所承诺的安全保障无法在真实部署环境中经受考验。已有研究从两个方向切入这一问题：一是对激励错位与“安全表演”（security theatre）的经济学批判；二是近期对已认证产品中漏洞进行量化的数据驱动研究。相比之下，很少有工作从评估者的操作视角出发——即针对通用准则工作单元本身反复出现的、跨厂商的失效——对这一问题进行系统化梳理。本文对通用准则产品评估中的失效模式进行了知识系统化（SoK）。研究基于标准本身、通用评估方法学（ISO/IEC 18045）、公开的 NIAP 保护轮廓以及公开发表的……（原文摘要在此处截断）

    arXiv:2610.10644v1 Announce Type: cross  Abstract: The Common Criteria (CC; ISO/IEC 15408) is the principal international framework for evaluating the security of IT products, and its certificates gate procurement across government, defense, and regulated industry. Yet evaluations routinely stall, fail, or yield certificates whose assurances do not survive real-world deployment. Prior work has approached this from two directions: economic critiques of misaligned incentives and "security theatre"; and recent data-driven studies that quantify vulnerabilities in already-certified products. Comparatively little systematizes the problem from the evaluator's operational vantage - recurring, cross-vendor failures against the Common Criteria work units themselves. This paper presents a systematization of knowledge (SoK) of failure modes in Common Criteria product evaluation. Drawing on the standard, the Common Evaluation Methodology (ISO/IEC 18045), public NIAP Protection Profiles, and publish
    
[^61]: 面向输出不可见量子转译器回归的故障类别匹配测试预言

    Fault-Class-Matched Test Oracles for Output-Invisible Quantum Transpiler Regressions

    [https://arxiv.org/abs/2609.24230](https://arxiv.org/abs/2609.24230)

    约28%的Qiskit转译器缺陷修复会破坏布局元数据、全局相位或运行间可复现性而输出仍正确，对传统输出等价性测试预言不可见；本文提出故障类别匹配、布局感知、按位宽分层的预言机家族（布局/置换契约检查器与蜕变关系MR-1、全局相位跟踪器、确定性运行器），以检测这类“输出不可见”回归。

    

    量子转译器的测试预言通常通过将编译输出与参考对象进行对比来判断正确性：参考对象可以是态矢量、采样分布，或在忽略全局相位意义下比较的幺正矩阵。一项配套的实证研究测量了这种做法失效的频率：在已合并的 Qiskit 转译器缺陷修复中，约有 28%（95% Wilson 置信区间为 19–40%）所修复的缺陷会破坏布局元数据、全局相位或运行间可复现性，而输出本身仍然正确——这类缺陷从构造上就对黑盒输出等价性预言不可见。本文以一族故障类别匹配、布局感知、按位宽分层的预言机来弥补这一空白：针对元数据通道，提供布局/置换契约检查器与契约级蜕变关系（MR-1）；针对相位通道，提供全局相位跟踪器；针对可复现性，提供确定性运行器。通过对九个真实的、已合并的 Qiskit 转译器回归（每个通道三个）从源码进行验证，输出等价性预言机……（摘要原文在此处截断）

    arXiv:2609.24230v1 Announce Type: new  Abstract: Test oracles for quantum transpilers typically judge correctness by comparing compiled output against a reference: a statevector, a sampled distribution, or a unitary compared modulo global phase. A companion empirical study measures how often that choice fails. Roughly 28% of merged Qiskit transpiler bug-fixes (95% Wilson CI 19-40%) repair a fault that corrupts layout metadata, global phase, or run-to-run reproducibility while output stays correct: invisible to a black-box output-equivalence oracle by construction. This paper closes that gap with a fault-class-matched, layout-aware, width-tiered oracle family: a layout/permutation contract checker and a contract-level metamorphic relation (MR-1) for the metadata channel, a global-phase tracker for the phase channel, and a determinism runner for reproducibility. Verified from source on nine real, merged Qiskit transpiler regressions (three per channel), the output-equivalence oracle is b
    
[^62]: 输出等价性预言机遗漏了什么：量子转译器（Qiskit、tket、Cirq）中等价不可见缺陷修复的实证研究

    What Output-Equivalence Oracles Miss: An Empirical Study of Equivalence-Invisible Bug Fixes in Quantum Transpilers (Qiskit, tket, Cirq)

    [https://arxiv.org/abs/2609.13839](https://arxiv.org/abs/2609.13839)

    该论文通过实证研究发现，约28%的量子转译器缺陷修复无法被传统的输出等价性预言机捕获，因为这类预言机仅验证语义映射，而忽略了电路布局、置换、相位记录及固定种子运行的确定性等关键属性。

    

    量子编译器的正确性由输出等价性预言机来评判：编译后的电路必须计算出与原始电路相同的幺正变换（仅允许全局相位和量子比特布局置换的差异）。从构造上看，该预言机只检查这一语义映射，而不检查电路自身的布局、置换或相位记录：这些记录中的缺陷，或固定种子运行中的确定性缺陷，尽管记录是公开的，也可能悄然通过检查而不被发现。我们测量了这种情况在真实的已合并编译器修复中发生的频率：研究基于一个系统识别的Qiskit转译器缺陷修复语料库，并采用独立双重编码、经源码验证的表现分类法进行分类。在68个修复中有19个（28%，95% Wilson置信区间19–40%）修复了这种等价性筛选无法捕获的缺陷，即使增加编译有效性、电路质量和性能检查的增强版本也无法捕获。一个时间窗口更宽的次要鲁棒性样本产生了几乎相同的比例（29/104，27.9%，置信区间20–37%）。一个保守的…（摘要在此处被截断）

    arXiv:2609.13839v1 Announce Type: cross  Abstract: Quantum compilers are judged correct by an output-equivalence oracle: the compiled circuit must compute the same unitary as the original, modulo global phase and a qubit-layout permutation. This oracle, by construction, checks only that semantic map, not the circuit's own layout, permutation, or phase records: a defect there, or in a fixed-seed run's determinism, can pass unseen though the record is public. We measure how often this happens in real merged compiler fixes: a systematically identified corpus of Qiskit transpiler bug-fixes, classified by an independently dual-coded, source-validated manifestation taxonomy. Nineteen of 68 fixes (28%, 95% Wilson CI 19-40%) repair faults that this equivalence screen does not catch, even one augmented with compilation-validity, circuit-quality, and performance checks. A secondary wider-window robustness sample produced a nearly identical fraction (29/104, 27.9%, CI 20-37%). A conservative floo
    
[^63]: 从协作到规范：三个深度学习开源社区治理实践的特征分析

    From Collaboration to Regulation: Characterizing Governance Practice in Three Deep Learning Open Source Communities

    [https://arxiv.org/abs/2607.19022](https://arxiv.org/abs/2607.19022)

    该研究基于IAD框架对PyTorch、TensorFlow和Paddle三个深度学习开源社区的109份文档和1700余次提交进行混合方法分析，识别出18个治理规则主题，并揭示了操作性规则早于结构性规则出现且修订更频繁的演化规律，为开源项目治理实践提供了实证指导。

    

    开源软件（OSS）项目通过记录治理规则来协调贡献并保持质量。然而，维护者在应当将哪些规则成文化、何时引入或修订这些规则，以及如何在文档中组织它们方面缺乏指导。我们对三个成熟的深度学习框架——PyTorch、TensorFlow 和 Paddle——开展了一项混合方法研究。基于制度分析与发展（IAD）框架，我们分析了109份文档，识别出七大规则类型下的18个规则主题。操作性规则（如贡献工作流程）在三个项目中均普遍存在，而结构性规则（如角色层级）则因项目而异。通过追溯1700余次提交，我们发现操作性规则主题通常在文档中出现得更早，且被修订得更频繁；而许多结构性主题出现较晚，变更频率也较低。随着时间推移，文档随着规则描述的细化而变得更加专业化……

    arXiv:2607.19022v2 Announce Type: replace  Abstract: Open source software (OSS) projects document governance rules to coordinate contributions and maintain quality. Yet maintainers have limited guidance on which rules to codify, when to introduce or revise them, and how to organize them across documents. We conducted a mixed-methods study of three mature deep learning frameworks, PyTorch, TensorFlow, and Paddle. Using the Institutional Analysis and Development framework, we analyzed 109 documents and identified 18 rule themes across seven rule types. Operational rules, such as contribution workflows, appeared in all three projects, whereas structural rules, such as role hierarchies, varied across projects. Tracing more than 1,700 commits, we found that operational rule themes generally appeared earlier in the documentation and were revised more often. Many structural themes appeared later and changed less frequently. Over time, documentation became more specialized as rule descriptions
    
[^64]: SmartHomeSecure：基于大型语言模型的智能家居配置错误自动检测与修复

    SmartHomeSecure: Automated Detection and Repair of Smart Home Configuration Errors Using Large Language Models

    [https://arxiv.org/abs/2607.06748](https://arxiv.org/abs/2607.06748)

    该论文提出SmartHomeSecure原型系统，通过结合轻量级程序分析与约束引导的大语言模型生成技术，实现对智能家居（Home Assistant）YAML配置文件中语法与语义错误的自动检测和修复。

    

    智能家居自动化平台日益依赖用户编写的YAML配置文件来定义设备行为，但这些文件容易出现语法、格式和语义逻辑错误，可能导致自动化功能失效和安全风险。现有的YAML验证器、静态分析工具和通用大型语言模型在端到端诊断与修复方面提供的支持有限，因为它们缺乏领域特定的理解和经过验证的修复流程。本文提出了SmartHomeSecure，这是一个利用轻量级程序分析和约束引导的大型语言模型生成技术，对Home Assistant配置错误进行自动检测与修复的原型系统。SmartHomeSecure解析YAML文件，检测语法错误和常见语义错误，规范化错误上下文，对常规缺陷应用确定性的自动修复，并构建受约束的提示，引导大型语言模型生成最小化且结构有效的修复方案。

    arXiv:2607.06748v2 Announce Type: replace-cross  Abstract: Smart home automation platforms increasingly rely on user-authored YAML configuration files to define device behaviors, but these files are prone to syntax, formatting, and semantic logic errors that can cause automation failures and safety risks. Existing YAML validators, static analysis tools, and general-purpose large language models offer limited support for end-to-end diagnosis and repair because they lack domain-specific understanding and validated correction workflows. This paper presents SmartHomeSecure, a prototype for automated detection and repair of Home Assistant configuration errors using lightweight program analysis and constraint-guided large language model generation. SmartHomeSecure parses YAML files, detects syntactic and common semantic errors, normalizes error context, applies deterministic auto-fixes for routine defects, and constructs constrained prompts that guide LLMs toward minimal and structurally val
    
[^65]: 面向多语言等价变异体检测的大语言模型：一项扩展实证研究

    Large Language Models for Multi-Lingual Equivalent Mutant Detection: An Extended Empirical Study

    [https://arxiv.org/abs/2607.00511](https://arxiv.org/abs/2607.00511)

    本文首个针对大语言模型在多语言（Java与C）等价变异体检测上的全面实证研究，利用3,302个Java和1,088个C变异体对进行基准评估，验证了LLM克服传统纯代码分析和机器学习方法局限的潜力。

    

    变异测试是一种保障软件质量的强大技术。然而，等价变异体的存在会带来不必要的成本和偏差，限制了其实际效果。尽管学界已提出众多等价变异体检测（EMD）方法，但它们往往面临各自独特的挑战：纯代码分析方法可能受限于对特定编译器基础设施的依赖，而现有机器学习方法则受制于训练数据稀缺以及对未见变异体泛化能力有限的问题。大语言模型（LLMs）近期通过更好地捕捉程序语义，在各类代码相关任务中展现出卓越性能。然而，它们在EMD方面的潜力在很大程度上仍未被探索，尤其是在多语言场景下。本文开展了首个关于LLM用于EMD的全面实证研究，使用3,302个Java变异体对和1,088个C变异体对，与最先进的（原文在此处截断）……

    arXiv:2607.00511v2 Announce Type: replace  Abstract: Mutation testing is a powerful technique for ensuring software quality. However, the presence of equivalent mutants introduces unnecessary costs and biases, limiting its practical effectiveness. Although numerous equivalent mutant detection (EMD) methods have been proposed, they often face distinct challenges: pure-code analysis methods can be limited by their reliance on specific compiler infrastructures, while existing machine-learning approaches remain constrained by scarce training data and limited generalization to unseen mutants. Large language models (LLMs) have recently demonstrated remarkable performance across diverse code-related tasks by better capturing program semantics. Yet their potential for EMD remains largely unexplored, particularly in the multi-lingual context. This paper presents the first comprehensive empirical study on LLMs for EMD, using 3,302 Java and 1,088 C mutant pairs to benchmark against state-of-the-a
    
[^66]: GraphInstruct：用于诊断大语言模型图生成能力差距的渐进式基准

    GraphInstruct: A Progressive Benchmark for Diagnosing Capability Gaps in LLM Graph Generation

    [https://arxiv.org/abs/2605.09997](https://arxiv.org/abs/2605.09997)

    提出了GraphInstruct基准，通过将大语言模型图生成任务按六个复杂性级别和五个评估维度进行分层，从而精确诊断模型在不同结构复杂性下的能力短板。

    

    图结构数据是从引文分析、社交网络建模到分子设计和知识图谱构建等诸多应用的基础，而大语言模型正日益被用作提示驱动的图合成器。经典的图生成综述梳理了深度生成模型及其评估要素，但它们早于大语言模型时代，无法为评估指令遵循式的图合成提供基础。近期面向大语言模型时代的基准沿着图类型或任务领域维度评估模型；然而这种组织方式会对结构复杂性进行平均，无法定位大语言模型在复杂性谱中的哪个位置失效。为了弥补这一诊断空白，我们提出了GraphInstruct，这是一个渐进复杂性基准，将大语言模型图生成划分为六个复杂性级别和五个评估维度，并配有800条人工编写的指令和1,582条算法合成的参考样本……

    arXiv:2605.09997v3 Announce Type: replace-cross  Abstract: Graph-structured data underpins applications from citation analysis and social-network modeling to molecular design and knowledge-graph construction, and Large Language Models (LLMs) are increasingly used as prompt-driven graph synthesizers. Classical graph-generation reviews catalog deep generative models and their evaluation primitives, but predate the LLM era and provide no foundation for evaluating instruction-following graph synthesis. Recent LLM-era benchmarks evaluate models along graph-type or task-domain axes; such organizations, however, average over structural complexity and cannot localize where in the complexity spectrum an LLM breaks down. To close this diagnostic gap, we introduce GraphInstruct, a progressive-complexity benchmark that stratifies LLM graph generation into six complexity levels and five evaluation dimensions, paired with 800 hand-authored instructions, 1,582 algorithmically synthesized reference so
    
[^67]: 学生开发的微服务系统中的架构反模式：一项观察性案例研究

    Architectural Anti-Patterns in a Student-Developed Microservice System: An Observational Case Study

    [https://arxiv.org/abs/2602.07147](https://arxiv.org/abs/2602.07147)

    该研究通过观察性案例研究，以架构反模式为分析视角，对216名硕士生开发的微服务系统进行考察，在58种反模式类型中识别出23种，主要集中在团队组织、安全性和服务交互方面，为软件架构教育提供了基于制品的诊断方法。

    

    软件架构教育要求学生在贴近现实的任务中应用架构概念。在基于项目的课程中，仅凭功能正确性无法揭示架构原则如何在学生的设计决策中得到体现。本研究将架构反模式作为一种基于制品的分析视角，用于考察一个学生开发的微服务系统。我们对一门基于项目的软件架构设计课程的三个学期开展了观察性案例研究，涉及67个团队的216名硕士生。我们分析了由选定的学生贡献整合而成的最终Web应用程序。基于既有的分类体系，我们在58种微服务架构反模式类型中识别出23种，这些反模式主要集中在团队组织、安全性和服务交互方面，而在服务内部设计和跨服务分解方面的问题较少。我们将这些反模式与架构原则相关联并进行了解释。

    arXiv:2602.07147v3 Announce Type: replace  Abstract: Software architecture education requires students to apply architectural concepts in realistic tasks. In project-based courses, functional correctness alone does not reveal how architectural principles are reflected in students' design decisions. We investigate architectural anti-patterns as an artifact-based lens for analyzing a student-developed microservice system. We conducted an observational case study across three editions of a project-based Software Architecture Design course involving 216 Master's students in 67 teams. We analyzed the final consolidated web application assembled from selected student contributions. Using an established taxonomy, we identified 23 of 58 microservice architectural anti-pattern types, concentrated in Team Organization, Security, and Service Interaction, with fewer issues in Intra-service Design and Inter-service Decomposition. We related anti-patterns to architectural principles and interpreted 
    
[^68]: 可配置C代码中变异性诱导编译错误的基础模型实证研究

    An Empirical Study of Foundation Models for Variability-Induced Compilation Errors in Configurable C Code

    [https://arxiv.org/abs/2601.16755](https://arxiv.org/abs/2601.16755)

    该研究首次实证评估了基础模型检测可配置C代码中变异性诱导编译错误的能力，发现GPT-OSS-20B能以84.7%的精确率识别受影响配置并成功修复72.4%的错误片段，但其覆盖率高度依赖于报告方式（存在条件覆盖99.4%，显式枚举仅覆盖29.5%）。

    

    条件编译可能会将编译错误隐藏在未经测试的特征组合之下。我们研究了基础模型（FMs）在检测此类错误以及恢复可配置C代码可编译性方面的能力，首先在受控环境中进行，然后在真实项目中验证。研究I在5,000个由ChatGPT-5.2基于30个种子生成的合成代码片段上评估了GPT-OSS-20B，这些片段在所有布尔特征赋值下进行了穷举编译；该研究还包括与TypeChef的比较，并在分层样本上评估了Gemini 3.6 Flash。GPT-OSS-20B在识别受影响配置方面达到了84.7%的微平均精确率和52.1%的微平均召回率。覆盖率依赖于报告方式：存在条件覆盖了99.4%的失败配置，而在仅要求最小合理集合的提示下，模型报告的显式枚举仅覆盖了29.5%。GPT-OSS-20B成功恢复了2,665个错误片段中1,930个（72.4%）的可编译性，而Gemini 3.6 Flash则……

    arXiv:2601.16755v3 Announce Type: replace  Abstract: Conditional compilation can hide compilation errors under untested feature combinations. We investigate foundation models (FMs) for detecting such errors and restoring compilability in configurable C code, first in a controlled setting and then in real projects. Study I evaluates GPT-OSS-20B on 5,000 synthetic snippets generated by ChatGPT-5.2 from 30 seeds and exhaustively compiled under all Boolean feature assignments; it also includes a comparison with TypeChef and evaluates Gemini 3.6 Flash on a stratified sample. GPT-OSS-20B achieved 84.7% micro-precision and 52.1% micro-recall for affected configurations. Coverage depended on reporting style: presence conditions covered 99.4% of failing configurations, whereas model-reported explicit enumerations covered 29.5% under a prompt requesting only a minimal justifiable set. GPT-OSS-20B restored compilability for 1,930 of 2,665 faulty snippets (72.4%), while Gemini 3.6 Flash did so for
    
[^69]: 评估大型语言模型在双重粒度下的多语言漏洞检测能力

    Evaluating Large Language Models for Multilingual Vulnerability Detection at Dual Granularities

    [https://arxiv.org/abs/2506.07503](https://arxiv.org/abs/2506.07503)

    该论文利用超过30,000个真实漏洞修复补丁，首次在函数级和行级双重粒度上系统评估了最先进的PLM和LLM在七种编程语言多语言漏洞检测中的表现，填补了现有研究仅关注特定语言和函数级检测的空白。

    

    各种基于预训练语言模型（PLM）的深度学习方法已被提出用于自动化漏洞检测。随着大型语言模型（LLM）的最新进展，一些研究已开始探索其在漏洞检测任务中的应用。然而，现有研究主要集中于特定编程语言（如C/C++）和函数级检测，PLM和LLM在多语言和多粒度场景下的优势与不足在很大程度上尚未被探索。为填补这一空白，我们开展了一项全面的细粒度实证研究，评估最先进的PLM和LLM在多语言漏洞检测中的有效性。利用涵盖七种编程语言的超过30,000个真实世界漏洞修复补丁，我们系统地评估了模型在函数级和行级两个粒度上的性能。我们的关键发现表明，经过增强的GPT-4o（摘要在此处截断）

    arXiv:2506.07503v3 Announce Type: replace  Abstract: Various deep learning-based approaches utilizing pre-trained language models (PLMs) have been proposed for automated vulnerability detection. With recent advancements in large language models (LLMs), several studies have begun exploring their application to vulnerability detection tasks. However, existing studies primarily focus on specific programming languages (e.g., C/C++) and function-level detection, leaving the strengths and weaknesses of PLMs and LLMs in multilingual and multi-granularity scenarios largely unexplored. To bridge this gap, we conduct a comprehensive fine-grained empirical study evaluating the effectiveness of state-of-the-art PLMs and LLMs for multilingual vulnerability detection. Using over 30,000 real-world vulnerability-fixing patches across seven programming languages, we systematically assess model performance at both the function-level and line-level. Our key findings indicate that GPT-4o, enhanced through
    

