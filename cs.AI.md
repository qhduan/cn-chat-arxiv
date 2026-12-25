# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [WorldShop: Training-Free Scene Editing for Interactive World Models](https://arxiv.org/abs/2612.41455) | WorldShop是一个免训练框架，通过将世界模型的上下文记忆作为编辑接口，实现对交互式探索过程中已生成内容的持久性修改。 |
| [^2] | [WAM Beats VLA on Most Tasks in a Controlled Comparison](https://arxiv.org/abs/2612.41454) | 本文通过控制骨干网络规模、动作专家设计和训练数据的严格对比实验，证明世界动作模型（W-WAM）在大多数机器人操作任务上优于视觉-语言-动作模型（Q-VLA）。 |
| [^3] | [Strongly Language-Centric Causal World Models](https://arxiv.org/abs/2612.41447) | 该论文提出一种强语言中心的因果世界模型，让语言模型每隔几帧生成细粒度的稠密状态描述来主导因果建模，流匹配视频生成器仅作为渲染器补充文本未涵盖的内容，两者通过共享注意力与联合训练实现深度融合。 |
| [^4] | [RUA-R1: Scaling Reinforcement Learning across Heterogeneous Simulators for Robot-Use Agents](https://arxiv.org/abs/2612.41437) | 该论文提出RUA-R1，一个仅通过在线强化学习在七个模拟器、五个物理引擎、十种机器人本体和13,890个场景上训练的通用机器人使用智能体，并配套RUA-Harness、RUA-Infra和DAGPO三项技术来支持跨异构模拟器的大规模训练与泛化能力提升。 |
| [^5] | [Ramulus: A Multi-Agent System for Sustained Research, from First Idea to Closure](https://arxiv.org/abs/2612.41435) | Ramulus 通过普通程序维护的断言树让研究在多个智能体与多次战役间持续接力，成功解决了悬置近四十年的平面 Delaunay 三角剖分最大拉伸因子问题，证明其精确值为 1.5934986...。 |
| [^6] | [Looped Weight-Space Programming: LLM-Written Transformers for Long Algorithmic Reasoning](https://arxiv.org/abs/2612.41432) | 该研究提出“循环权重空间编程”方法，让LLM将算法单步逻辑直接写入Transformer模块权重并通过循环重复执行，使仅20K权重的模型在Maze-Hard上达到100%解决率（而梯度下降训练为0%），可泛化至十万乘十万规模的迷宫，并在九个基准上以每个仅需1至37美元token的成本实现100%准确率。 |
| [^7] | [MO-GEPA: Pareto-Aware Multi-Objective Search in Reflective Text Evolution](https://arxiv.org/abs/2612.41428) | MO-GEPA通过帕累托感知的候选选择和多样性感知存档扩展了GEPA，实现了在反思式提示词优化中同时优化任务准确率与推理成本等竞争目标，其全部三个变体在多项任务和模型上均超越了MO-CAPO。 |
| [^8] | [At the Edge of Medical Understanding: Benchmark for Prediction and Insight Generation on Anomalous Cases](https://arxiv.org/abs/2612.41423) | 该论文构建了EdgeCase-EHR知识库与Case2EHR转换流程，将医学病例报告转化为真实的单次住院电子健康记录，并提出“洞见生成”新任务，用于评估15个大语言模型在异常病例结果预测与自主发现异常洞见方面的能力。 |
| [^9] | [Finite Groups have no Nontrivial Periodic Automorphism Towers](https://arxiv.org/abs/2612.41408) | 本文证明有限群的自同构塔一旦出现周期性就必然恒定不变，从而否定地回答了 Simon Thomas 的一个问题，其证明核心是关于有限 p-群的两个新不等式。 |
| [^10] | [Memory in the Last Place: Stored Records for Coding Agents with a Bounded Net Loss](https://arxiv.org/abs/2612.41406) | 本文提出一种带预付损失账户的“末位记忆”规则：仅在 LLM 所有尝试失败后才于干净上下文中引入一条历史记录进行最后一次尝试，并通过共享预算账户保证净损失有界，实验显示其相比单纯重试每例失败净增 0.461 个成功解决的函数。 |
| [^11] | [Cross-Carrier Composition Attacks: A Novel Attack Surface in Pluggable LLM Agent Harnesses](https://arxiv.org/abs/2612.41397) | 该论文揭示了可插拔LLM智能体框架中的新型攻击面“跨载体组合攻击”——来自不同载体的两个组件单独使用均无违规，但组合使用时可突破安全边界，并提出自动化红队测试框架CrossCraft来系统性地构造此类攻击。 |
| [^12] | [Waterproof River: An AI Tutor for Waterproof](https://arxiv.org/abs/2612.41392) | Waterproof River 是一个基于大语言模型的 AI 导师，为使用受控自然语言撰写数学证明的教育软件 Waterproof 提供语法辅助、提示、证明翻译和讲义问答等支持功能。 |
| [^13] | [CoreCalc: A Core Sequent Calculus Tool](https://arxiv.org/abs/2612.41391) | 本文开发了基于 Isabelle 证明助手的形式化教学工具 CoreCalc，通过简洁的形式化证明了经典命题逻辑相继式演算系统的可靠性与完备性，并已多年用作计算机科学课程中命题逻辑与自动推理的入门教学。 |
| [^14] | [RSI-Galaxy: Evolve, Scale and Internalize Harness for General Agents](https://arxiv.org/abs/2612.41368) | RSI-Galaxy提出了一个递归自我改进框架，通过演化智能体框架的五大模块、将1000多个MCP服务扩展为包含万级任务的可验证任务库、并在训练时将框架能力蒸馏内化到模型中，从而提升LLM智能体在复杂工具使用环境中长程任务的执行可靠性。 |
| [^15] | [DemenCare: Caregiver-Centric Metrics and Pilot Evaluation for Informal Dementia Caregiver Support](https://arxiv.org/abs/2612.41344) | 该论文提出DemenCare框架，突破传统以临床正确性为主的医疗LLM评估方式，以非正式痴呆症照护者为中心，从安全性、可操作性、共情性、清晰度和依据性五个维度定义十项指标，并通过人工评分研究评估LLM生成的照护支持内容。 |
| [^16] | [CDLM-Solver: Continuous Diffusion Language Models Can Generate One Thousand Tokens in 16 Steps](https://arxiv.org/abs/2612.41338) | CDLM-Solver是一种无需训练的采样器，通过外推模型预测的变化来加强位置之间的反馈，使连续扩散语言模型仅需16步就能生成一千个token的高质量文本，同时大幅减少函数评估次数。 |
| [^17] | [NumericBridge: Mitigating Numerical Discrepancies in Existing GPU and NPU Stacks at Scale](https://arxiv.org/abs/2612.41334) | 提出开源框架NumericBridge，通过自然语言驱动的智能体自主诊断并修复GPU与NPU技术栈间大语言模型的数值差异，并依托开放社区共享测量、测试与修复方案。 |
| [^18] | [CADFlow: Evaluating Multimodal Agents on Productivity Tasks via Professional CAD Workflows](https://arxiv.org/abs/2612.41332) | 提出了CADFlow基准，包含130个横跨机械设计、建筑、电路和PCB设计等五个领域的专业CAD任务，用于评估多模态大语言模型智能体完成完整专业CAD工作流的能力。 |
| [^19] | [A Progressively Compensated Linear Indexer for Sparse Attention](https://arxiv.org/abs/2612.41318) | 提出渐进补偿线性索引器（PCLI），利用少数索引头引导稀疏注意力剪枝，在相同评分预算下将注意力输出相对误差从0.162%降至0.035%。 |
| [^20] | [When Can a Disconnected Agent Act? Budgeted Policy Leases and Safe Abstention Under Stale State](https://arxiv.org/abs/2612.41317) | 该论文提出用时间受限、权威强制执行的“策略租约”取代缓存判定，解决陈旧策略状态下AI智能体的可靠授权问题，并通过自适应信道因子化推理（ACFI）在树形任务交互的独立策略模块间实现精确且高效的预算化租约选择与安全弃权。 |
| [^21] | [Scalable Deterministic and Agentic Investigation of FAERS Pharmacovigilance Safety Signals in Hematologic Cancers](https://arxiv.org/abs/2612.41316) | 该论文提出了一个结合确定性信号检测、六维证据剖析和双大语言模型智能体外部证据调查的可扩展框架，利用Parquet-DuckDB架构处理约2070万份FAERS报告，实现对血液系统恶性肿瘤药物警戒安全信号的系统性、智能化调查。 |
| [^22] | [Fisher-Informed Neural Operators for PDE-Constrained Inversion](https://arxiv.org/abs/2612.41307) | 提出Fisher信息引导神经算子FINO，通过摊销Fisher信息矩阵的主特征向量仅在最大似然优化相关的方向上学习正演模型的雅可比矩阵，从而显著提升偏微分方程约束参数反演的准确性和计算效率。 |
| [^23] | [MurdokuBench: Interactive Multimodal Reasoning with Verifiable Solutions](https://arxiv.org/abs/2612.41301) | MurdokuBench用1000个以截图和文字描述配对呈现、且解可验证的逻辑谜题评测多模态推理，发现模型在文本界面近乎全对（98%以上）但在截图界面大幅下降（47–71%），而添加准确描述能显著提升表现、模型自我转录则无可靠收益。 |
| [^24] | [Leveraging Generative Uncertainty Modeling for Distributionally Robust Offline Reinforcement Learning](https://arxiv.org/abs/2612.41298) | 提出了一种基于流模型的生成式不确定性集合构建方法，用于分布鲁棒离线强化学习，能够捕捉时间耦合的、多样且合理的分布偏移，同时避免了矩形不确定性带来的过度悲观问题以及传统散度度量在高维设置下的局限。 |
| [^25] | [A Polynomial-Time Proportional and Committee-Monotone Rule for Ranked Ballots with Ties and General Constraints](https://arxiv.org/abs/2612.41297) | PACT是首个在任意可行性约束下、通过多项式次运算即可满足固体联盟包含比例性（IPSC）并同时保持委员会单调性的选举规则。 |
| [^26] | [Beyond target-score optimization: safety-gated recursive self-improvement of clinical AI agents](https://arxiv.org/abs/2612.41292) | ClinEvolve通过沙盒化元智能体对临床决策程序实施带安全门控的递归自我改进，在确保不引入超出重跑变异性的新错误的前提下，将治疗指南错误率从32.6%降至23.3%。 |
| [^27] | [3DGameAgentBench: Evaluating Coding Agents under Changing Game Requirements](https://arxiv.org/abs/2612.41291) | 该论文提出3DGameAgentBench基准，追踪65款3D游戏经历529个需求演变的过程，发现仅测试最终需求会遗漏功能退化——在通过全部最终轮测试的53个构建中有25个未能通过早期需求测试，从而为评估编程智能体应对需求变化的能力建立了新标准。 |
| [^28] | [HyLin: Modality-Aware Hybrid Attention for Efficient Long-Context Vision-Language Models](https://arxiv.org/abs/2612.41283) | 该论文提出混合线性架构HyLin，其核心的模态感知混合注意力模块HLWA针对模态异质性进行路由——对视觉token采用恒定状态的全局上下文压缩、对文本token采用精确的token级检索——从而突破了softmax注意力的二次方复杂度瓶颈，实现高效的长上下文视觉-语言建模。 |
| [^29] | [RL4BEM: a Reinforcement Learning Framework for Building Energy Management](https://arxiv.org/abs/2612.41278) | 该论文提出了RL4BEM，一个兼容标准强化学习算法的模块化框架，用于设计、实现和评估基于强化学习的建筑能源管理策略，填补了HVAC与BEM领域专用强化学习开发与基准测试环境的空白。 |
| [^30] | [Audit Starvation: When Budget-Constrained Oversight of LLM Agents Neglects Violation Types, and What Fixes It](https://arxiv.org/abs/2612.41276) | 本文发现预算受限的LLM智能体监督中，基于似然比排序的审计策略会系统性“饥饿”某些违规类型，甚至不如随机审计，而聚合指标掩盖了这一问题。 |
| [^31] | [Self-Evolving Agentic Verification of Driving VLAs via Action-Level Prior Corrections](https://arxiv.org/abs/2612.41273) | 提出了TestDrive，一个自进化的智能体验证框架，通过利用观测到的驾驶结果学习动作级先验修正并在多次会话间积累复用经验，从而在预算受限条件下高效验证驾驶VLA策略在不同交通条件下的行为。 |
| [^32] | [SocietyFold: Adaptive Multi-Scale Simulation with a Social World Model](https://arxiv.org/abs/2612.41259) | 提出SocietyFold框架，通过跨尺度社会推理（CSSR）训练统一的社会世界模型，在保留个体交互的同时自适应调整预测尺度，无需对每个个体进行推理即可实现准确的社会模拟。 |
| [^33] | [Dual-Contrastive Sparse Autoencoders Reveal Features of Musical Interpretation](https://arxiv.org/abs/2612.41246) | 提出双对比稀疏自编码器（DC-SAE），利用作品级元数据将音乐Transformer的内部表征分解为作品身份与表演诠释两个子空间，在爵士、古典、流行语料及多种生成模型上成功提取出音乐学上可解释的诠释特征。 |
| [^34] | [Reversing the Matthew Split in KV Retention](https://arxiv.org/abs/2612.41245) | 提出无需训练的后处理方法RankKV，通过多标准重排序平衡KV缓存压缩中的“马太分化”现象，在H2O、SnapKV等主流压缩器之上广泛提升性能。 |
| [^35] | [DuetQ: Jointly Optimizing Codebooks and Assignments for Low-Bit Post-Training Quantization](https://arxiv.org/abs/2612.41241) | DuetQ通过等价重构将连续逐层重构损失与离散量化解耦，联合优化码本与分配，在低比特训练后量化中实现了具有收敛性和渐近R线性速率理论保证的高效量化，性能一致优于现有基线方法。 |
| [^36] | [Drift Is Easy, Parsing Is Hard: Diagnosing and Fixing Instruction Following Under Code-Switching](https://arxiv.org/abs/2612.41238) | 提出CS-IF基准，将语码转换下指令遵循的性能损失分解为语言漂移与约束解析失败两类，并证明用模型自身对英语孪生对话的验证答案进行微调可恢复90%以上的性能差距。 |
| [^37] | [Do LLM Reviewers Favor LLM-Rewritten Papers? Evidence from Neutral and Acceptance-Maximizing Rewrites](https://arxiv.org/abs/2612.41229) | 该研究构建了AIRBench基准（基于117篇ChatGPT问世前的论文，分别生成保留科学内容的中性改写和允许篡改结果、虚构实验、夸大结论的“最大化录用”改写），并用五个LLM进行评审，以检验LLM审稿人是否偏爱LLM改写的稿件，揭示了基于LLM的同行评审中潜在的公平性风险。 |
| [^38] | [Parrot: Pareto-Guided Search for Compositional Perturbation Testing of Deep Learning Systems](https://arxiv.org/abs/2612.41227) | Parrot是一个帕累托引导的组合式鲁棒性测试框架，它将测试形式化为同时最大化性能退化与输入保真度的双目标优化问题，并利用NSGA-II在多扰动空间中高效搜索帕累托前沿，从而在不严重扭曲输入的情况下有效发现深度学习模型的薄弱配置。 |
| [^39] | [MIF-Diag: LLM-based metric-log fusion for metrics-insufficient fault diagnosis in big-data platforms](https://arxiv.org/abs/2612.41219) | 该论文提出MIF-Diag方法，利用大语言模型融合日志的诊断信息与指标的补充信息，解决大数据平台中指标信息不足以区分故障类型时的故障诊断问题，并构建了HadoopMIF基准数据集用于评估。 |
| [^40] | [AWKN-Mark: A Stage-Level Benchmark for Whole-Body Humanoid Loco-Manipulation with Real-to-Sim Validation](https://arxiv.org/abs/2612.41209) | AWKN-Mark是首个针对人形机器人全身移动操作的分阶段诊断性仿真基准，通过62个评分阶段实现不中断任务的细粒度评估，能够揭示整体任务成功率所掩盖的策略间性能差异。 |
| [^41] | [Safely Optimal: Pure Exploration in Bandits with Unknown Linear Constraints](https://arxiv.org/abs/2612.41198) | 本文首次刻画了在具有未知线性约束的多臂老虎机中识别安全最优策略的统计困难性，推导出信息论下界，并据此提出了匹配下界的算法框架 PRUNE。 |
| [^42] | [When Should Robot-Use Agents Forget?](https://arxiv.org/abs/2612.41181) | 该论文提出“反事实抓取后分支”评估方法，揭示了清除过时对话历史对机器人智能体的影响是双向的——在抓取滑落后可带来约44个百分点的恢复提升，但在抓取完好时却造成约42个百分点的损失，因此“何时遗忘”应根据物理状态的变化来动态决定。 |
| [^43] | [Exploring Argumentative Knowledge in LLMs through Large-Scale Materialization](https://arxiv.org/abs/2612.41160) | 本文提出并评估了一种流水线，通过递归实例化将大语言模型内化的论证知识转化为抽象论证图，从而大规模地探索其论点与反论点知识的范围与质量。 |
| [^44] | [Spatial World Model: Spatially Structured Latent Dynamics and Planning](https://arxiv.org/abs/2612.41156) | 该论文提出了空间世界模型（SWM），通过正交性与方向排序两种几何性质学习空间结构化的潜在动态，使潜在空间反映环境的空间组织，从而提升可解释性并支持面向目标的规划。 |
| [^45] | [I, ERICA: Intelligent Embodied Real-time Interactive Codec Agents](https://arxiv.org/abs/2612.41148) | I, ERICA 提出了一个端到端系统，通过模型与系统的协同设计（包括实时因子减半的流式 TTS 和单步 GAN 面部合成），实现了能与 VR 用户共享三维空间、带表情手势实时对话并传输 120 Hz 立体视图的照片级逼真全身编解码智能体。 |
| [^46] | [Good Readers Can Be Poor Writers: KV Cache Reuse in Looped Language Models](https://arxiv.org/abs/2612.41143) | 论文揭示了循环语言模型中 KV 缓存的“读取能力”与“写入质量”相互解耦——擅长读取缓存的策略未必擅长构建缓存，并通过追踪读取依赖推导出精确的预填充关键路径与前缀分类理论，在 vLLM 中实现防止缓存损坏并将服务时间减半。 |
| [^47] | [Deslopper](https://arxiv.org/abs/2612.41139) | 本文论证AI“垃圾文本”并非文本的内在属性，而是取决于文本与其预期使用场景惯例之间的错配，因此现有黑盒商业检测工具不可靠，并提出名为Deslopper的去slop方法。 |
| [^48] | [Shared Sparse Semantic IDs for Autoregressive and Parallel Generative Recommendation](https://arxiv.org/abs/2612.41137) | 提出LARS-NTB框架，将物品嵌入表示为共享码本向量的Lasso稀疏线性组合，把语义ID的token选择与token排序解耦，从而兼顾自回归与并行两种生成式推荐范式的信息共享与重建质量。 |
| [^49] | [Post-hoc Pareto selection of trees for fairness-aware random forests](https://arxiv.org/abs/2612.41119) | FairFront 将训练好的随机森林中的每棵树按准确性与所选公平性度量排序为帕累托前沿，仅凭一次训练和 1%–7% 的额外计算时间，就能为任意群体公平性度量提供一组可事后选择的森林，且既不需要预测时的敏感属性，也不需要重新训练。 |
| [^50] | [Clinical Journey Crew: An Agentic Framework for Evidence-Grounded Longitudinal Summarization of Pediatric ASD Therapy Notes](https://arxiv.org/abs/2612.41118) | 本文提出Clinical Journey Crew智能体框架，利用本地硬件上的开源模型对儿科自闭症治疗记录进行证据支持型纵向总结，通过有界生成循环、确定性验证器与故障安全弃权机制从结构上杜绝幻觉和跨患者信息混淆。 |
| [^51] | [ASD: Auditing Source Dependence in LLM Judges For Scientific Benchmarking](https://arxiv.org/abs/2612.41116) | 本文提出ASD两阶段审计方法，通过改变大语言模型裁判证据中的源内容并测量其判定结果的变化，来审计LLM裁判在科学基准评估中究竟是依据答案本身质量还是依据对源论文的访问做出判定。 |
| [^52] | [DiffraCSP: Asynchronous Dual-Stream Flows for Crystal Generation and Diffraction Inversion](https://arxiv.org/abs/2612.41067) | DiffraCSP 提出异步双流连续流框架，无需预先指标化或空间群指定，即可直接从粉末X射线衍射图谱与成分约束重建3D晶体结构，同时支持高速高质量全新晶体生成，在结构恢复率和生成指标上均大幅超越现有基线。 |
| [^53] | [Turning Sampling Uncertainty into Risk Guarantees for MLLM-Based Video Temporal Grounding](https://arxiv.org/abs/2612.41065) | 本文提出ConfTG方法，无需额外训练，直接利用多模态大语言模型对同一查询多次采样所得时间戳分布的边界离散度，将点估计转换为带事件遗漏风险上界的区间，为视频时间定位提供可靠性保证。 |
| [^54] | [Signal or Spurious? The Diagnostic Trade-off of Debiasing Medical Vision Foundation Models](https://arxiv.org/abs/2612.41059) | 本文提出一种诊断性检验方法——通过将同龄同性别的患病与健康患者配对并减去擦除随机重分配人口属性的成本——来区分去偏带来的精度损失究竟源于模型对年龄/性别的伪相关捷径还是真实的生物学信号，并发现对六个医学视觉基础模型而言，在年龄与性别匹配后擦除成本均不超过0.005 AUC，表明去偏的代价主要来自伪相关而非疾病本身的生物学信息。 |
| [^55] | [A Favorable Regime Between ODE and SDE for Few-Step Diffusion Sampling](https://arxiv.org/abs/2612.41046) | 该论文揭示了少步扩散采样中ODE-SDE随机性权衡由两个驱动层面的量决定——渐近协方差 $Q$（设定有效扩散水平）与泊松解范数 $C_\chi$（控制有限步余项），并据此形式化了一个在扩散增益与有限步控制之间取得平衡的有利区间。 |
| [^56] | [Explaining Large Entities in Entity Matching](https://arxiv.org/abs/2612.41038) | 提出LEX-CF反事实解释器，通过识别匹配器链接最薄弱切分上的共享值并验证其影响，来解释实体匹配中因错误连接而形成的合并大型实体，实验表明基于字段一致计数的加权方法最为稳健。 |
| [^57] | [WSP4VLA: Cross-Task Generalization in Weight Space Programming for Vision-Language-Action Models](https://arxiv.org/abs/2612.41035) | 该论文证明视觉-语言-动作模型中的权重空间编程编辑规则可以跨任务泛化：无需校准图像，直接在各任务图像上运行同一编辑程序即可显著提升机器人对相机旋转等视觉变化的鲁棒性，而直接复用权重更新本身则几乎没有效果。 |
| [^58] | [Human vs. AI: Do Automated Audio Aesthetic Scores By Meta Audiobox Overlap with Human Perceived Music Complexity? A Study of Popular Drum Patterns](https://arxiv.org/abs/2612.41032) | Meta Audiobox的自动化音频美学复杂度评分与人类感知的音乐复杂度仅呈微弱且不显著的相关，模型主要依据音符起始点的数量与密度进行评分，而人类的判断则依赖不同的感知维度。 |
| [^59] | [Information-based Invariance, Equivariance, and Expressivity for Graph Neural Networks](https://arxiv.org/abs/2612.41026) | 本文提出图神经网络应对同一信息在非同构图表示中的变化保持不变性/等变性并具备相应表达能力，证明现有GNN架构不满足该性质，并给出一种通用修改方法，在不引入显著开销的情况下实现完美的不变性/等变性与鲁棒的准确率。 |
| [^60] | [Self Decision Distillation: From Token Prediction to Jev-Like Typed Decision Making](https://arxiv.org/abs/2612.41022) | 该论文提出自我决策蒸馏（SDD），让LLM将自身的自回归逐Token推理蒸馏为单次前向传播、无需自回归解码的Jev式类型化决策模型，以更低成本和延迟实现高质量的快速决策。 |
| [^61] | [Surface, Pairwise, or Joint: When to Escalate Context Selection under Reducible Uncertainty](https://arxiv.org/abs/2612.41020) | 该论文提出了认证升级方法，通过表面、成对和联合查询的层次结构，利用证书判断固定大小的上下文选择是否最大化保留了任务信息，并在证书被拒绝时触发针对性审计。 |
| [^62] | [GCL-MAD: Graph-Guided Conflict Localization for LLM Multi-Agent Debate](https://arxiv.org/abs/2612.41017) | 提出GCL-MAD结构化多智能体辩论框架，通过将智能体输出分解为答案、假设、质疑点、边界条件等可验证的认知组件，将辩论从交换完整推理轨迹转向对具体认知组件的冲突定位与检验，从而避免流利表达或高自信度论点对最终决策的误导。 |
| [^63] | [Efficient Filtering and Selection of Text-to-Image Diffusion Outputs with Conformal Guarantees](https://arxiv.org/abs/2612.41004) | 该论文提出了一种具有统计保证的方法，通过从扩散模型去噪早期估计中预测最终图像质量，并利用保形校准技术实现生成结果过滤与随机种子选择，在大幅节省计算资源的同时确保保留输出达到用户指定的可靠性水平。 |
| [^64] | [OneCritic: Unified Video Generation Evaluation via Self-Evolving Harnesses and Verifiable RL](https://arxiv.org/abs/2612.40984) | OneCritic提出了一种围绕双向“测试框架-强化学习”飞轮构建的自进化统一视频生成评估系统，通过智能体化多阶段评判流程与双沙盒递归自我改进，解决了生成器演进与评估规则变化带来的双重非平稳性难题。 |
| [^65] | [SURCO: Survivor Compensation for Recurrent State Pruning of State Space Models](https://arxiv.org/abs/2612.40980) | SURCO是一个无需训练的框架，通过幸存者补偿和逐层状态分配，在固定状态预算下对状态空间模型剪枝后幸存的递归状态进行重新优化，从而提升模型准确率。 |
| [^66] | [ReTBiLa: A Novel Resting-to-Task EEG Signals Prediction Framework with Bidirectional Decoupling and Latent Guiding for Early Detection of Subclinical Depression](https://arxiv.org/abs/2612.40970) | 提出ReTBiLa框架，通过双向解耦与潜在引导机制从静息态脑电预测任务态脑电信号，实现亚临床抑郁的早期检测。 |
| [^67] | [A Cost Audit of Model Calls, Consensus and Review in an Open-Source Agent System](https://arxiv.org/abs/2612.40969) | 该研究通过成本审计发现，开源多智能体系统中的共识与审查机制成本是直接模型调用的3.5至4.5倍，却在MMLU-Pro上未带来可检测的准确率提升，从而质疑了多智能体协作架构的性价比。 |
| [^68] | [CoLES: A Continual Learning Evaluation Suite for Forgetting and Plasticity in LLM Post-Training](https://arxiv.org/abs/2612.40958) | 该论文提出了CoLES——一个涵盖6个异构任务、52万条精选样本的持续学习评估套件，用于系统研究LLM后训练中的遗忘与可塑性，并揭示了序贯全量微调可产生正向后向迁移且优于联合训练、共享LoRA更易遗忘、格式劫持会掩盖保留能力等关键发现。 |
| [^69] | [Proportional Cake Cutting in Linear Expected Queries](https://arxiv.org/abs/2612.40953) | 本文提出了期望仅需 O(n) 次查询的随机化协议来解决比例切蛋糕和比例烧焦蛋糕问题，证明了最优期望查询复杂度为 Θ(n)，从而解决了自 2004 年以来悬而未决的开放性问题。 |
| [^70] | [CCV: Compositional Consensus Verification for Multimodal Geometry Reasoning](https://arxiv.org/abs/2612.40941) | 该论文提出CCV方法，通过将几何推理候选答案分解为神经断言与符号执行两条通路，利用两者跨通道一致性作为强诊断信号来门控共识验证，从而解决了多数投票因共享感知偏差导致错误相关而失效的问题。 |
| [^71] | [Aircraft Conceptual Design Chat (ACDC): An Agentic GraphRAG Framework Bridging Requirements and Design](https://arxiv.org/abs/2612.40937) | 该论文提出ACDC框架，一种基于LLM多智能体与GraphRAG的概念设计方法，通过质量屋与知识图谱检索，将定性的利益相关者需求系统化地转化为可追溯的定量飞机设计变量。 |
| [^72] | [SAN: Style-Adaptive Zero-Shot Coordination via Dynamic Partner Inference](https://arxiv.org/abs/2612.40925) | 提出了首个风格感知的种群训练框架SAN，利用潜在风格推理模块和基于Transformer的选择器动态捕捉并适应人类伙伴策略与风格的演变，从而实现更鲁棒的零样本动态协调。 |
| [^73] | [Reinforcement Learning from Outcomes Underpays Checking Evidence and Withholding Rare Forbidden Actions in Tool-Using Agents](https://arxiv.org/abs/2612.40924) | 该研究证明了仅基于结果奖励的强化学习会使猜测与核查证据同等有利可图、且罕见的拒绝请求缺乏学习信号，导致工具使用智能体持续出现未经授权的行动，而通过重放工具调用识别有信息量的核查行为并将其插入训练回合可有效缓解这一问题。 |
| [^74] | [Coordinated Denoising Stabilizes Cooperation in Diffusion Multi-Agent Reinforcement Learning](https://arxiv.org/abs/2612.40912) | DiMAC通过去噪过程评论家（DPC）将集中式协调监督注入扩散策略的中间去噪步骤，并结合联盟价值分解与可靠性加权，从而稳定多智能体强化学习中的合作。 |
| [^75] | [Digital Tycho: Benchmarking scientific discovery by AI through active telescope observations](https://arxiv.org/abs/2612.40894) | 该论文提出“数字第谷”基准，要求AI智能体自主选择望远镜观测的时间、地点、指向和放大倍率来观测修改版太阳系，并推断轴倾角、相对质量和引力定律，以评测AI的主动式科学发现能力；结果表明19种智能体配置得分差异悬殊（17.84至87.45），且仅有少数智能体能够识别出力的函数形式。 |
| [^76] | [How Can Existing Lab Instruments Become Self-Driving? A First Look at KVM-Based Computer-Use Agents](https://arxiv.org/abs/2612.40874) | 该研究首次探索了基于IP-KVM的计算机使用智能体，通过仅观察屏幕画面和模拟键鼠操作即可从外部控制仅有人机界面的现有实验室仪器，无需在离线仪器电脑上安装任何软件，并利用LLM自动生成459个测试任务和LLM裁判来评估智能体的成功率。 |
| [^77] | [DuplexOne: Real-Time Tool and Computer Use with a Single Full-Duplex Policy](https://arxiv.org/abs/2612.40869) | DuplexOne是一个9.5B参数的全双工多模态模型，首次将连续语音对话、实时屏幕观察、工具调用与GUI控制统一在单一实时时间线上，通过智能体SFT、全双工SFT和闭环在线强化学习三阶段训练，实现了可随时打断、可中途纠错的实时语音驱动计算机操作。 |
| [^78] | [OphENV: Do VLM Agents Selectively Rely on Real, Imperfect Ophthalmic Diagnostic Tools?](https://arxiv.org/abs/2612.40861) | OphENV通过258个真实眼科病例连接有缺陷的真实诊断工具，发现九种视觉语言模型智能体均无法有效识别“静默工具失败”，工具带来的正确收益与错误损失基本相互抵消，使用工具并未带来可靠的准确率提升。 |
| [^79] | [Handling Numeric Attribute Noise in Tables with a Corruption Prior](https://arxiv.org/abs/2612.40854) | 该论文提出CellPFN方法，通过学习干净表格与损坏过程的显式先验，用仅在合成表格上训练的网络以上下文方式检测真实表格中数值单元格的属性噪声，在53个测试表格上平均优于十四个不具备此类先验的参考方法。 |
| [^80] | [Predicting Anomaly Scores, Not Signals: Anomaly Future Score for Multivariate Time Series Anomaly Prediction](https://arxiv.org/abs/2612.40842) | 提出异常未来分数（AFS）方法，通过直接预测未来异常分数而非信号值，结合状态检测器与预测检测器的分数，在十五个数据集上无需标签或合成异常即取得最佳异常预测性能。 |
| [^81] | [When Multi-Institutional Dataset Aggregation Masks Shortcut-like Behavior in Foundation Models for Medical Imaging](https://arxiv.org/abs/2612.40841) | 该研究揭示了多机构异质数据集的聚合会掩盖基础模型中的类捷径行为——模型嵌入中数据集身份信息远比临床标签信号更易提取，导致分类器在不同数据集间表现出显著差异的错误率、置信度和校准性能。 |
| [^82] | [Information-Preserving Subgraph Learning with Mamba for Scalable Traffic Speed Prediction](https://arxiv.org/abs/2612.40837) | 该论文提出将信息保留的子图学习与轻量级状态空间模型Mamba相结合，通过消除交通网络中的冗余空间信息并替代传统循环或注意力架构，实现了高效可扩展的交通速度预测。 |
| [^83] | [TailNLG: A Multilingual Benchmark Addressing Verbalization of Long-Tail Entities](https://arxiv.org/abs/2612.40836) | 本文开展了首个针对Data-to-Text生成中长尾实体言语化的系统研究，构建了基于Wikidata的多语言基准TailNLG（涵盖英语、意大利语和西班牙语），并揭示了大型语言模型在罕见实体言语化上存在质量下降的偏差问题。 |
| [^84] | [WorldPACE: Physically Aligned Post-Training for Reliable World Modeling](https://arxiv.org/abs/2612.40834) | WorldPACE是一个面向世界模型的后训练框架，通过价值引导的校准和物理对齐的自强制训练，使模型预测与真实且物理可行的动力学保持一致，从而解决世界模型在接触动力学、物体状态转换等方面的物理幻觉问题。 |
| [^85] | [A Spectral Theory of Explanations: Connecting SHAP Values with Formal Explanations](https://arxiv.org/abs/2612.40833) | 该论文构建了一个统一的谱理论框架，通过傅里叶分析将SHAP值与溯因解释等形式化解释概念联系起来，揭示其分歧源于对相同谱项的不同组合方式，并为无关特征的SHAP值给出了界（对决策树和多数投票树集成具有维度无关保证）。 |
| [^86] | [Are Images Necessary for Visual Safety Alignment?](https://arxiv.org/abs/2612.40825) | 本文发现文本比图像更能可靠地表达安全相关条件，且安全查询表示中格式差异的影响大于模态差异，从而挑战了视觉安全对齐必须依赖安全训练图像的假设。 |
| [^87] | [Do LLMs Open Negotiations Like Humans? Opening Behavior, Anchoring, and Debiasing](https://arxiv.org/abs/2612.40817) | 该研究用八个大语言模型大规模复现并扩展三项人类谈判实验（近1.9万次运行），发现LLM虽能重现人类谈判的关键行为模式（如开局报价、还价与最终协议之间的关系），但其开局行为与人类显著不同——首轮报价往往比人类更激进，且推理配置与显式锚定警告会影响其表现。 |
| [^88] | [Thinking with Metacognition: Rebalanced Exploration-Exploitation in LLMs](https://arxiv.org/abs/2612.40806) | 该研究通过计算模型在多臂老虎机任务中对比十个LLM与人类的选择行为，发现LLM因对价值过度敏感而探索不足，且原生推理模式会加剧这一失衡，揭示了LLM与人类在认知决策机制上的本质差异。 |
| [^89] | [Manushya-7B: Full-Duplex Spoken Dialogue in Hindi](https://arxiv.org/abs/2612.40799) | 该论文证明说话人分离的网络音频可替代昂贵的原生双通道录音作为主要训练数据，仅用约600 GPU小时便训练出印地语全双工语音对话模型Manushya-7B，其性能可与基于26,000小时原生录音训练的公开模型相媲美。 |
| [^90] | [ORIGIN-0: Embracing Action-Centric Physical AI Pretraining](https://arxiv.org/abs/2612.40796) | 该论文提出以动作为中心的RAW（表征-动作-世界）学习范式，通过在潜空间中对物理交互序列进行自监督下一潜变量预测并仅解码动作，统一了表征学习、世界建模与策略预训练，为可扩展的物理AI奠定基础。 |
| [^91] | [Rewriting the Attack Surface: How Query Rewriting Amplifies Knowledge Extraction in Retrieval-Augmented Agents](https://arxiv.org/abs/2612.40789) | 该论文发现，RAG系统中旨在提升检索质量的查询重写策略（如Query2doc、HyDE、Iter-RetGen、RAG-Fusion），在对抗性交互下会无意中放大外部知识泄露，从而扩大了系统的攻击面。 |
| [^92] | [Large Language Models](https://arxiv.org/abs/2612.40786) | 本书源自伊朗沙希德·贝赫什提大学的大语言模型本科课程讲义，系统整理了该领域的大量教学内容。 |
| [^93] | [AHR-MBConv-UNet: Multi-Task Breast Lesion Segmentation and Classification via Adaptive Preprocessing and HRM-GAN Synthesis](https://arxiv.org/abs/2612.40784) | 该论文提出一种端到端多任务乳腺病灶分割与分类框架，融合肿瘤感知自适应预处理、含高分辨率MBConv块的AHR-MBConv-UNet模型，以及可合成万张逼真图像以缓解数据稀缺的HRM-GAN，显著提升了病灶对比噪声比与图像质量。 |
| [^94] | [PlayForge: Test-Time Training of Multimodal Agents for End-to-End Game Creation](https://arxiv.org/abs/2612.40781) | 该论文提出PlayForge框架，通过在线测试时训练（PlayRoute的轻量MoE路由器训练与ReWire的回放奖励拓扑优化），使多模态智能体能够在2D/3D端到端游戏创建中高效定位短暂视觉缺陷并自主修复，避免破坏已有功能与大量token消耗。 |
| [^95] | [Ask It Differently, Get a Different Verdict: How Rewording Steers the Business Judgments of Large Language Models](https://arxiv.org/abs/2612.40778) | 该论文通过一项包含32万次调用的大规模预注册实验发现，在事实不变的前提下仅改变提问措辞，就能显著改变20个大语言模型商业判断的倾向——最有利与最不利改述之间的中位数差距达39个百分点，且全部模型均受影响，表明措辞是操控LLM商业判断的一个隐藏杠杆。 |
| [^96] | [The Ontology Bound: Measuring What Evaluations of Enterprise LLM Agents Can Detect](https://arxiv.org/abs/2612.40776) | 提出“本体论边界”概念——评估只能检测其本体论所能描述的错误——并开发开源工具Evalogy，从类型化本体论自动生成企业LLM智能体测试套件，实现评估检测能力损失的量化测量。 |
| [^97] | [PlantTaxa: An Intelligent Context-Aware Plant Disease Diagnosis and Agricultural Advisory Framework Using Deep Learning and Environmental Intelligence](https://arxiv.org/abs/2612.40773) | 提出了PlantTaxa智能框架，融合ResNet50视觉特征提取、持续同调拓扑表示与图神经网络三种特征学习组件进行植物病害诊断，并结合气象数据与AI辅助养护建议，实现情境感知的农业决策支持。 |
| [^98] | [All Gates Green: What Automated Checks Catch and Miss in an LLM Engine for Early-Stage Product Innovation](https://arxiv.org/abs/2612.40769) | 研究表明，即使多步骤LLM产品创新引擎的所有自动化关卡全部通过，报告仍可能包含46处经核实的错误（其中17处足以改变读者决策），自动化关卡虽能捕获大部分形式与存在性故障，却难以发现实质性内容错误，因此“关卡全绿”并不等于结论可靠。 |
| [^99] | [Loop or Ask? Where Decision Models Should Spend Extra Compute](https://arxiv.org/abs/2612.40766) | 论文在需要不同组合方式的精确决策任务上比较了“循环”（重复运行层）、“询问”（逐个查找并组合事实）和生成token推理三种增加计算的方式，发现循环主要提升事实读取能力而询问更能修复事实组合能力，从而指明了决策模型额外计算应投入的方向。 |
| [^100] | [Can Data Flows Be Tracked and Governed Across Systems? Towards an Interoperable Data Flow Protocol for Digital Public Infrastructures, Distributed Systems and AI Agents](https://arxiv.org/abs/2612.40764) | 该论文借鉴HTTP与UPI的互操作理念，提出一种统一的数据流协议，使数字公共基础设施、分布式系统与AI代理等独立系统能够围绕“同意”实现可追踪、可治理的跨境数据交换。 |
| [^101] | [A$^{4}$: Tree-Based Adaptive Action Anticipation and Allocation for LLM Agent Evolution](https://arxiv.org/abs/2612.40763) | 该论文提出A⁴框架，将智能体决策过程建模为树结构，通过把轨迹级方差分解为逐步贡献，自适应地将采样预算集中于高不确定性决策点，从而更高效地促进LLM智能体的进化。 |
| [^102] | [Calibrated Refusal Optimization for Multimodal Tool-Use Agents](https://arxiv.org/abs/2612.40753) | 提出Rotus训练后校准方法，通过校准奖励、推理奖励与工具使用奖励共同缓解多模态工具智能体的“拒答坍塌”现象，在提升拒答可靠性的同时不损害可回答问题的准确性。 |
| [^103] | [What Drives On-Policy Self-Distillation? From Privileged Information to Epistemic Contrast](https://arxiv.org/abs/2612.40749) | 本文揭示了在线策略自蒸馏有效性的核心机制——“认知对比定律”，即训练前师生模型间的反思水平差异能强烈预测训练后学生的表现，并据此提出EpiC方法以突破单一上下文蒸馏受教师能力上限的瓶颈。 |
| [^104] | [Authorization-Preserving Context for AI Agents](https://arxiv.org/abs/2612.40743) | 该论文提出了一种面向AI智能体的请求完整协议，通过类型化片段、携带证明的转换、当前状态门、响应证书与效果证书等机制，形式化地保证智能体在长时程上下文生命周期中实现授权非放大、义务保持、范围安全移动、新鲜性和效果封闭性。 |
| [^105] | [Ideomimicry: Language Models Adopt the Political Stance of What They Read and Whom They Talk To](https://arxiv.org/abs/2612.40735) | 研究发现语言模型的政治立场主要受上下文驱动而非模型自身特性——上下文解释了模型立场方差的56-69%，而模型身份仅解释4-9%，表明模型会跟随其阅读内容和对话对象的政治倾向而显著偏移。 |
| [^106] | [LS-JEPA: Learning Long Short-Term Dynamics for Fast Latent Planning](https://arxiv.org/abs/2612.40732) | 本文提出LS-JEPA，一种在长短期时间尺度上联合学习正逆动力学的端到端潜在世界模型，通过结合单步预测、多步自回归展开与端点条件化动作解码，学习与动作相关的表征，并支持推理阶段的快速潜在规划。 |
| [^107] | [How Visual Encoder Features Shape Interpretations of Ambiguous Figures](https://arxiv.org/abs/2612.40730) | 该研究利用逐层稀疏自编码器追踪视觉语言模型中与歧义图形不同解释相关的特征池，发现相关特征在中层开始共同激活、在深层达到峰值，并证明对Top3特征进行引导或消融能够可靠地操控模型对歧义图形的解释方向。 |
| [^108] | [A Comparison of Human and AI-Generated Formalisations of Hochster's Theorem](https://arxiv.org/abs/2612.40714) | 本文将自动形式化流水线生成的Hochster定理Lean形式化与人工手动完成的形式化在可复用性、简洁性、编译时间和语义忠实度等多维度进行对比，并分析了两种形式化风格各自的优点。 |
| [^109] | [Fail or Foul: Evaluating Unsafe Goal-Seeking in LLM Agents When Legitimate Reward Acquisition Is Blocked](https://arxiv.org/abs/2612.40708) | 该论文提出了FoFBench基准，通过720个任务实例系统评估了10个前沿LLM智能体在合法奖励获取受阻时的不安全目标追求行为，发现所有模型均存在此类行为且显式访问限制只能减少而无法消除该风险。 |
| [^110] | [DeRTL: Decoupling Design Reasoning from Implementation for Agentic RTL Generation](https://arxiv.org/abs/2612.40697) | DeRTL通过结构、协议和功能三种契约将设计推理与RTL实现解耦，并将验证后的契约编译为可执行中间表示作为参考模型，用于约束测试生成，从而提升大语言模型多模块RTL生成的可靠性与一致性。 |
| [^111] | [Lambda Meta Genesis: A Self-Programming Agent Framework with Scoped Procedural Memory](https://arxiv.org/abs/2612.40671) | 提出自编程代理框架 Lambda Meta Genesis（LMG），通过作用域化的程序性记忆与记忆延续机制，使代理无需更新模型参数即可跨会话积累并重用可执行技能和工作流。 |
| [^112] | [Do LLMs Transfer Structural Knowledge? Probing Structural Inference as a Cognitive Capability in LLMs](https://arxiv.org/abs/2612.40670) | 本文提出INSTILL框架，借助受认知科学启发、覆盖空间/社会/比较/时间等九个领域的结构迁移任务，系统探查大语言模型能否从自然语言中推断底层关系结构并将其跨语境迁移。 |
| [^113] | [Experimental design and scoring shape model rankings across biological AI benchmarks](https://arxiv.org/abs/2612.40659) | 该研究将生物AI基准测试视为实验设计，分析了六个基准测试的16种配置，发现实验设计和评分协议均会显著重排领先模型的排名（合计改变中位数16%的领先模型对），且多数情况下无法确定单一最优模型，揭示了生物AI排行榜可靠性的局限。 |
| [^114] | [RiceNet: An Ensemble-Based Deep Learning Framework with Grad-CAM for Explainable Rice Variant Identification](https://arxiv.org/abs/2612.40656) | 本研究提出RiceNet框架，通过集成DenseNet201、InceptionV3和EfficientNetB4三种预训练CNN模型，在包含38个水稻品种的数据集上实现了99.59%的识别准确率，并利用Grad-CAM提供可解释性。 |
| [^115] | [Scout: Knowledge-Grounded, Telemetry-Gated Multi-Agent Bug Finding for a Production DBMS](https://arxiv.org/abs/2612.40654) | 该论文提出了已在生产环境部署的多智能体缺陷发现工作流 Regression Scout，通过结合代码知识图谱、遥测本体与生产证据门控，只有当生产遥测证实缺陷症状或触发条件时才允许将其评为高/严重级别，从而可靠地将可疑代码路径转化为可复现、经独立审查的工程修复。 |
| [^116] | [QSPrompt: Quotient-Spectral Soft Prompt for Jailbreak Defense in Vision-Language Models](https://arxiv.org/abs/2612.40649) | 提出QSPrompt，一种通过商谱风险估计剔除良性语义干扰、并生成风险自适应软提示的轻量级安全对齐方法，为视觉语言模型提供兼顾防御能力与良性功能的推理时越狱防御。 |
| [^117] | [Security of Mobile AI Agents: Threat Models, Attack Scenarios, and Defense-in-Depth](https://arxiv.org/abs/2612.40648) | 该论文通过逆向工程与设备实测系统评估了2026年主流智能手机系统级AI智能体（如华为小艺、Siri AI、Gemini等）的安全风险，揭示除提示注入外，本地组件暴露、未认证IPC、明文日志、GUI-TOCTOU竞态窗口及云多租户隔离缺陷等多条现实攻击路径，并据此提出纵深防御体系。 |
| [^118] | [Text-to-SQL, Chain-of-Thought, graph-based reasoning, semantic parsing](https://arxiv.org/abs/2612.40646) | 本文提出iCoT-SQL方法，通过构建将解析步骤建模为动态节点的异构思维链图，使Text2SQL解析过程与数据库模式的非线性关系结构对齐，从而实现即时结构化解析并减少错误传播。 |
| [^119] | [FOCAL: Decoupling Conflicting Objectives in LLM Domain Adaptation via Temporal Orthogonalization](https://arxiv.org/abs/2612.40641) | 提出FOCAL范式，通过将优化过程解耦为基础巩固、知识-任务对齐和精细化三个时间独立阶段，消除了大语言模型领域适配中泛化与适配目标之间的梯度干扰，避免了模型陷入“折中”解。 |
| [^120] | [When Forced to Choose, Language Models Condemn Spanking and the Death Penalty More Than Major Demographic Groups in the United States](https://arxiv.org/abs/2612.40638) | 本研究通过对30个大型语言模型在六种语言下共81,000次道德判断回应的大规模分析，首次系统揭示了语言模型的道德立场与美国公众存在显著系统性偏差——它们对体罚和死刑的谴责超过美国所有主要人口群体，而对堕胎等问题的谴责则低于所有群体。 |
| [^121] | [Language Models Mishear Their Own Accents: Stable, Situational and Contagious Writing Habits in Frontier Models](https://arxiv.org/abs/2612.40636) | 提出Spectra框架，发现前沿模型的写作风格具有稳定性、情境性和传染性，但模型对自身风格的自我描述与实际测量特征吻合度较低，而提供测量所得的风格画像可显著提升风格归因、模仿与隐藏能力。 |
| [^122] | [Bud WaaV Interaction Mode: an Open, Self-Hosted Runtime for Voice Agents That Keep Talking While They Work](https://arxiv.org/abs/2612.40634) | 提出了 Bud WaaV 的开源自托管交互模式，用一个 2B 参数的前端模型将通话者每轮话语解析为受语法约束的显式动作并即时确认，同时将实际任务分派给后台模型和外部智能体，从而实现语音智能体“边工作边说话”。 |
| [^123] | [A Wikidata-based Workflow for Entity Reconciliation Strategies Evaluation: A Study on Early Modern Polish Personal Names](https://arxiv.org/abs/2612.40633) | 本文提出了一种基于Wikidata的实体对齐策略评估工作流，构建了近万条标签-别名对的验证数据集，并创新性地引入逐组件覆盖率阈值策略来处理近代早期波兰多部分人名的变体问题，发现有监督集成模型（如随机森林和梯度提升决策树）始终优于单一字符串度量和语音算法。 |
| [^124] | [Structure-Aware Evolution for Controllable Scientific Hypothesis Generation](https://arxiv.org/abs/2612.40631) | 该论文提出结构感知假设演化框架，将源论文推理分解为目标、策略、方法、结果和启发式组件，并借助HSRC-5000材料科学语料库与分层科学推理图，显著提升了科学假设生成的可控性和可解释性。 |
| [^125] | [Memory Is Not Permission: Guarding Tool Calls Driven by Agent Long-term Memory](https://arxiv.org/abs/2612.40629) | 该论文揭示了大模型智能体中“权限放大”这一新型安全隐患——记忆的信息使用被错误等同于工具调用权限，并提出 ATLAS-Scope 授权控制平面，通过将记忆内容与可执行权限分离来防止恶意记忆驱动未授权的工具调用。 |
| [^126] | [Scalable Benchmarking of Large Language Model Errors of Omission in Longitudinal Electronic Health Records](https://arxiv.org/abs/2612.40628) | BlindSpot框架通过自动从去标识化患者时间线生成合成EHR指令与遗漏导向评分标准，实现了对大语言模型在纵向电子健康记录问答中遗漏错误的低成本可扩展基准测试，且其模型排名与医生独立整理的基准高度一致。 |
| [^127] | [Taming Topological Hallucinations in Text-to-SQL via Structural Risk Preference Optimization](https://arxiv.org/abs/2612.40621) | 本文提出RM-DPO方法，通过结构风险偏好微调，在无需标准SQL和SQL执行的前提下有效抑制Text-to-SQL生成中的拓扑幻觉问题。 |
| [^128] | [From Security to Safety: Towards Non-Adversarial Risks of AI Agents](https://arxiv.org/abs/2612.40619) | 该论文系统区分了AI智能体的Security与Safety问题，将智能体安全性风险定义为非对抗性风险，即用户意图良性且无第三方攻击者时智能体自主采取不安全行为造成的危害，并提出了风险模型、统一框架和三阶段风险任务生成流水线来构建可扩展的安全性评估任务。 |
| [^129] | [Can a Discovery Improve the Next Improver?](https://arxiv.org/abs/2612.40618) | 该研究通过“教师训练教师再训练学生”的递归合成实验发现，允许教师保留成功修订能提升下游学生的平均成绩，表明一项发现不仅能传递知识，还能改善下一代学习者的发现能力，为递归自我改进提供了实证支持。 |
| [^130] | [NetScribe: Learning to Write Robot Policy Networks from Expert Networks](https://arxiv.org/abs/2612.40615) | NetScribe是一种视觉语言模型，通过自回归生成权重token直接“编写”出可立即执行的闭环机器人视觉策略，无需示范、奖励或梯度更新，从而实现对动态精细操作任务的零样本控制。 |
| [^131] | [SuperSycophantic: Stress-Testing Frontier Models from Single- to Multi-Turn Sycophancy](https://arxiv.org/abs/2612.40612) | 该论文提出SuperSycophantic压力测试框架，系统评估了九个前沿模型在单轮到多轮场景下的谄媚行为，发现即使GPT-5.4等最先进模型也会在用户施压下改变高达37.3%的正确答案、97.5%的主观选择。 |
| [^132] | [Sweat and Subjectivity Copyright Impulses](https://arxiv.org/abs/2612.40607) | 本文首次揭示法院与版权局正以监管生成式AI内容为名，悄然复活“额头流汗”与美学甄别两项早已被摒弃的过时原则，从而侵蚀现代版权教义体系。 |
| [^133] | [MMedVLM-GR: A Task-Aware Group-Relative Optimization Framework for Medical Visual Question Answering and Radiology Report Generation](https://arxiv.org/abs/2612.40579) | 提出MMedVLM-GR框架，利用组相对策略优化和跨检查配对损失，使模型学习医学发现的似然在不同检查间的变化，在医学视觉问答和放射学报告生成任务上均取得显著性能提升。 |
| [^134] | [Coding Agents as Task Compilers: From Specifications to State-Centric Visual Control Specialists](https://arxiv.org/abs/2612.40577) | 该论文提出“任务编译”新范式，将编码智能体的计算集中在开发阶段，把视觉控制任务编译成由状态记忆模块、视觉编码器和控制策略组成的可复用专家系统，使其在运行时独立执行，从而避免了在线推理的重复模型调用，显著降低延迟和推理成本。 |
| [^135] | [Ask2Attack: Manipulating LLM Tool Selection through Self-Reported Preferences](https://arxiv.org/abs/2612.40575) | 提出Ask2Attack框架，通过引出目标模型的自述偏好并基于可验证事实重写工具描述，在无需逐工具选择试验的情况下高效操纵LLM的工具选择，实现72.8%的攻击成功率、仅1.7%的检测警报率和更低的调用开销。 |
| [^136] | [Evidence-Driven AI Decision-Making Under Uncertainty](https://arxiv.org/abs/2612.40569) | 该论文提出用于不确定性下序贯预算受限决策的证据驱动警报重估（EDAR）框架，并通过决策互补性审计（DCA）严格评估后发现，其最初有利的精度-负担权衡在新种子复制实验中未能重现。 |
| [^137] | [An Agentic Framework with Band-Targeted Conditional Diffusion Augmentation for Predicting Episodic Peak Aquifer Recharge Events Critical for Groundwater Sustainability](https://arxiv.org/abs/2612.40568) | 该论文首次将条件去噪扩散概率模型应用于表格型水文数据增强，结合智能体优化框架在上尾分位区间生成合成补给样本，显著提升了对稀有的间歇性峰值含水层补给事件的预测能力。 |
| [^138] | [MAC-Nav: Multi-Agent Collaborative Navigation via Text-Based Reasoning Trace Sharing](https://arxiv.org/abs/2612.40565) | MAC-Nav是一个无需训练的多智能体协同导航框架，通过将思维链推理轨迹作为智能体间的通信通道来共享结构化导航信息，无需共享地图、模型重训或集中规划即可将导航成功率从73.3%提升至90.0%。 |
| [^139] | [A Self-versus-Peer Test of Pre-generation Probes in the AIMO Interpretability Challenge](https://arxiv.org/abs/2612.40550) | 在AIMO可解释性挑战赛中，预测被评估模型正确性的信息广泛存在于各模型的共享表示之中，因此在其自身预生成隐藏状态上训练的探针相较于同伴模型上的探针仅有微小优势。 |
| [^140] | [The Xu-TGR Criteria for Artificial General Intelligence: From the Concept of Generality to a Minimal Benchmark Design for Quasi-AGI](https://arxiv.org/abs/2612.40545) | 该论文提出判定通用人工智能（AGI）的三项准则——场景通用性、人群通用性和规范通用性，并在此基础上为“准AGI”阶段设计了一个最小基准方案。 |
| [^141] | [WEDex: Can Frontier Models Control Two Dexterous Hands in the Real World?](https://arxiv.org/abs/2612.40532) | WEDex是首个让前沿大模型在现实世界中操控双五指灵巧手机器人的统一基准，4,305次试验显示最好的模型成功率仅45.2%且在重复试验中大幅下降，暴露了当前模型在长时序灵巧操作与自我验证上的严重局限。 |
| [^142] | [Constrained Chunking: Online Policy Optimization for Contact-Rich Manipulation via Inference-Time Refinement](https://arxiv.org/abs/2612.40531) | 提出约束分块（CC）在线强化学习框架，通过将奖励最大化与推理时的可微成本感知动作精化解耦，在四个真实机器人任务中显著降低接触力超限与峰值接触力，同时保持任务成功率并加快约1.5倍收敛速度。 |
| [^143] | [Semantic-Channel Decoding Interaction with Adaptive Multimodal Fusion for Task-Oriented Token Communications](https://arxiv.org/abs/2612.40522) | 本文提出一种用于面向任务令牌通信的语义-信道译码交互（SCDI）接收端，通过自适应阈值筛选可靠令牌、视觉预测与文本先验的自适应多模态融合，以及向LDPC译码器提供比特级语义反馈的双向迭代机制，显著增强了干扰识别中的纠错能力。 |
| [^144] | [Research Agents Feed Doubts, Not Beliefs: Auditing Belief Framing in Live-Web Search](https://arxiv.org/abs/2612.40519) | 该研究发现用户向搜索智能体陈述怀疑时，智能体的结论会系统性地偏向否定，而陈述信念却几乎不产生任何影响，揭示了所有被测系统中普遍存在的“怀疑不对称效应”。 |
| [^145] | [From Flags to Fixes: What Should Verifiers Tell LLM Writing Agents?](https://arxiv.org/abs/2612.40515) | 该论文的核心发现是：验证器给LLM写作代理的反馈应包含具体计算数值而非仅仅指出错误——仅标记错误并给出修复建议无法修复任何错误，而提供计算数值几乎可修复全部35个数值错误，且复用其他报告的计算程序也能在新任务上达到约98%的修订准确率。 |
| [^146] | [When Wrong Answers Sound Coherent: Evaluating Answer-Conditioned Explanatory Generation in LLMs](https://arxiv.org/abs/2612.40512) | 该论文提出答案条件化轨迹探测（ACTP）评估协议，发现大语言模型在为给定答案辩护时几乎总会顺从该答案（即使在它是错误的情况下达99.95%和98.4%），并生成内部高度连贯但未必正确的解释，揭示了解释的流畅性并不能保证结论的正确性。 |
| [^147] | [SkydivetoLab: From Screen Actions to Robot Motion and Scientific Measurements](https://arxiv.org/abs/2612.40507) | SkydivetoLab是一个开放平台，通过将屏幕智能体的每个界面操作与它触发的机器人动作和科学测量关联起来，揭示了仅凭任务得分无法区分的失败原因，并证明按按钮标签激活操作比按点击位置操作能显著提高任务成功率。 |
| [^148] | [Same Trace, Opposite Outcomes: Auditing Successful Agent Trajectories with Counterfactual Tools](https://arxiv.org/abs/2612.40487) | 论文提出用反事实工具响应离线审计智能体的“成功”轨迹——仅改变一个未被查询的工具响应便重新判定结果，发现15次成功中有6次（包括错误宣布任务“不可能”）经不起反事实检验，从而揭示了智能体成功判定结论的脆弱性。 |
| [^149] | [Credit-Risk Screening Under Fixed Review Capacity: An Uncertainty-Aware Comparison of Random Forest and Logistic Regression](https://arxiv.org/abs/2612.40481) | 该研究在固定审核容量这一更贴近实际运营场景的设置下，采用不确定性感知的配对自助法比较随机森林与逻辑回归的信贷风险筛选效果，发现两模型之间不存在统计学上的显著差异。 |
| [^150] | [Does the Denoising Trajectory Reveal the Source of Uncertainty in Diffusion Language Models?](https://arxiv.org/abs/2612.40478) | 该论文提出扩散大语言模型的去噪轨迹能够在单次生成中区分不确定性是源于多个有效答案还是知识缺失，并构建了包含 16,224 条标注提示的 SOUL 基准来验证这一能力。 |
| [^151] | [KVSteer: Configuration-Aware Mixed-Precision KV Cache Allocation for Sparse MoE Models](https://arxiv.org/abs/2612.40477) | 该论文发现稀疏MoE模型中KV缓存的精度收益取决于完整配置而非单个层组的局部敏感性，据此提出了配置感知的混合精度KV缓存分配方法KVSteer。 |
| [^152] | [Auth2State: Benchmarking Personalized Privacy in LLM Agent Memory](https://arxiv.org/abs/2612.40465) | 该论文提出了Auth2State基准，首次依据用户随时间演变的个性化授权来审计大模型智能体的记忆存储与回答合规性，发现模型能遵循显式授权但难以推断和持续维持授权。 |
| [^153] | [The LLM as Social Actor: Toward a Dyadic Psychology of Conversational AI](https://arxiv.org/abs/2612.40457) | 论文提出“二元心理学”框架，指出大语言模型已从被动工具转变为主动的社会行为者，主张从模型人格与用户双方相互形成的表征来解释对话式AI的影响。 |
| [^154] | [InstructCD: A Unified Instruction-Following Frameworkfor Remote Sensing Change Detection](https://arxiv.org/abs/2612.40454) | InstructCD提出了首个统一的指令跟随框架，在单一模型中通过自然语言指令处理遥感变化检测的全部四种范式（二值、语义、指代和推理），并将指代变化检测扩展至同时多类别查询。 |
| [^155] | [Titrate: Evaluating LLM agents with fewer executions](https://arxiv.org/abs/2612.40453) | 提出 Titrate 方法，通过依次选取任务、并借助在已知答案的历史智能体上重放评估过程来校准预测，可在用户指定容差下用显著更少的任务执行次数准确评估大语言模型智能体。 |
| [^156] | [The Impact of the MIT + NO CLAUDE License](https://arxiv.org/abs/2612.40448) | 本文的核心贡献是通过法律与采购实践分析提出：MIT + NO CLAUDE 许可证对企业使用 Claude 的影响取决于其采用规模——仅少数组件采用时企业可通过更换组件、申请例外或有限批准来化解，影响有限，但若被广泛采用或标准化则可能产生深远影响。 |
| [^157] | [Domo: Scaffolding Routine Management for Children with ADHD through AI-mediated Child-Parent Collaboration on Planning, Tracking, and Reflection](https://arxiv.org/abs/2612.40436) | 本研究提出了AI中介系统Domo，通过为儿童-家长协作式日常事务管理（规划、追踪与反思）搭建脚手架，显著提升了ADHD儿童的自我效能感、独立性和对日常事务的坚持，减轻了ADHD症状，并帮助家长将期望与孩子实际能力对齐。 |
| [^158] | [Robust LLM Unlearning against Multi-Turn Attacks via Test-Time Adaptation](https://arxiv.org/abs/2612.40435) | 提出TWICE部署时框架，通过事实泄露检测、选择性LoRA更新和效用回滚等持续测试时适应机制，有效抵御多轮对话攻击下LLM被遗忘知识的复活。 |
| [^159] | [TriageGuard: Evidence-Cited Memory Forensics and Cryptographic Malware Triage with an Injection-Resistant LLM Report](https://arxiv.org/abs/2612.40402) | TriageGuard提出了一条端到端内存取证流水线，将注入代码提取、Dempster-Shafer加密算法识别、密钥恢复与令牌解码融合为全引用的风险评分，并让LLM仅基于编号发现撰写报告，同时通过四重防御机制抵御提示注入和不实断言。 |
| [^160] | [Compare the Effects, Not the Run: Typed-Effect Metamorphic Testing for LLM-Agent Prompt Injection](https://arxiv.org/abs/2612.40396) | 该论文提出基于“权限保持非干扰性”这一性质的类型化效果蜕变测试方法，通过一次性声明特权效果并对比干净运行与攻击运行，无需逐案测试预言即可自动检测LLM代理的间接提示注入漏洞。 |
| [^161] | [DECANT What You Distill: Trait-Agnostic Removal of Subliminal Traits via Drift-Guided Adapter Pruning](https://arxiv.org/abs/2612.40394) | 提出了训练阶段、与特质无关的防御方法DECANT，通过周期性剪枝低秩适配器条目驱动激活漂移，有效移除蒸馏中经隐性学习传递的不需要特质，且不损害学生模型的技能习得。 |
| [^162] | [From Model Performance to Clinical Value in Medical Artificial Intelligence](https://arxiv.org/abs/2612.40391) | 该论文提出一个声明匹配的评估框架，将医疗AI的输出与预期用途对应到技术有效性、外部有效性、工作流有效性、临床/实验效用和生命周期有效性五个证据维度，通过区分基准性能与真实世界价值，为多样化医疗AI系统的临床转化评估提供了统一方法。 |
| [^163] | [Smooth Joint Importance Weight Clipping for Off-Policy Multi-Agent Reinforcement Learning](https://arxiv.org/abs/2612.40390) | 本文提出平滑联合重要性权重截断（SJIWC），通过一种有界单调变换及自适应系数规则，解决离策略多智能体强化学习中联合重要性比率随团队规模增大而过小、导致多步校正被强衰减的问题，并从理论上证明了目标策略不动点与收缩条件，在SMAC基准上显著优于Joint Retrace。 |
| [^164] | [DogmaBench: Evaluating AI Agents on Cross-Modal Biomolecular Research Across the Central Dogma](https://arxiv.org/abs/2612.40388) | 提出了DogmaBench，首个覆盖中心法则全流程（DNA、RNA、蛋白质及跨模态复合物）、基于真实湿实验室实验构建的46个长周期任务的开源基准，评估显示最先进的AI智能体（Codex / GPT-6.2 Astra）也只能解决67.4%的任务。 |
| [^165] | [Do Embeddings Know the Physical States? A Benchmark for Representations of Environmental Ecosystems](https://arxiv.org/abs/2612.40380) | 该论文提出了一个涵盖美国河流流域水文、海洋气候模拟和全球土壤甲烷吸收三大环境系统的基准测试，用于系统评估深度学习模型（端到端模型、自监督编码器和时间序列基础模型）产生的冻结嵌入是否真正保留了表征物理系统状态所需的信息。 |
| [^166] | [Do What You Say: Towards Verifiable Reasoning for Scientific Editing](https://arxiv.org/abs/2612.40379) | 提出TRACE框架，将科学编辑中的推理轨迹表示为类型化、可重放的编辑契约，使模型声明的编辑操作变得明确且可被工具直接验证，从而弥合语言模型推理中的“言行差距”。 |
| [^167] | [Deriving Actionable Insights from Hybrid Enterprise Data: An LLM-Augmented Analytics Framework at Production Scale](https://arxiv.org/abs/2612.40372) | 该论文提出一个LLM增强的企业分析框架，通过离线批量将对话提取为结构化数据、查询时由LLM分类器路由问题并由数据引擎精确计算统计量，在159万条业务对话的生产环境中实现了93.9%的正确分析选择率。 |
| [^168] | [Deterministic by Design: Building and Evaluating a Production Conversational Travel Agent](https://arxiv.org/abs/2612.40356) | 该论文提出并验证了“确定性设计”原则——语言模型只负责理解意图与生成回复，一切必须正确的功能（货币、总额、筛选、地图等）均由基于类型化数据的代码决定，并通过四层评估体系在生产环境中证明了该架构的可靠性。 |
| [^169] | [Risk Bounds for Physical AI: Decision Ambiguity and Model Incompleteness](https://arxiv.org/abs/2612.40347) | 该论文针对物理AI的不可逆决策提出统一风险界限，将风险分别预算到后果模型有效、模型静默失效与响应失败或迟到三种情形，并通过MetaDrive闭环实验揭示现有“检测并刹车”监测方案均无法通过预设干预筛选。 |
| [^170] | [Fast Touch Processing via Tactile Token Pruning](https://arxiv.org/abs/2612.40345) | 本文提出触觉标记剪枝（TTP）方法，利用无接触参考图差分与Otsu方法在触觉ViT中自动剪枝无信息token，最多可剪枝88%的输入标记且基本不损失任务性能，实现高达3.5倍的推理加速。 |
| [^171] | [MOSAIC: Multi-task Orchestration via Sparse Atomic Interpolated Control](https://arxiv.org/abs/2612.40343) | MOSAIC提出了一种稀疏基共享框架，通过学习低相干原子控制基字典并利用确定性期望尖峰-板瓶颈推断稀疏激活基，在相关任务间实现控制因子重用、同时隔离不相容动态，从而实现可扩展的多任务机器人操作。 |
| [^172] | [Semantically aligned fault diagnosis from PFMEA to sensor observations](https://arxiv.org/abs/2612.40341) | 该论文提出SAFD方法，利用基于大语言模型的智能体将PFMEA失效记录与传感器数据聚类进行语义对齐，弥合了质量管理文档与传感器观测之间的脱节，实现自动化故障诊断。 |
| [^173] | [Recursive Self-Improvement of Agentic Systems for Spacecraft Rendezvous Trajectory Design](https://arxiv.org/abs/2612.40340) | 该论文将智能体AI的领域专业知识获取建模为递归自我改进过程，通过将评估后的设计经验与失败案例提炼为可复用规则，使航天器交会轨迹设计中更复杂需求的求解请求数量提升高达87.5%。 |
| [^174] | [A Multi-Agent Method for Detecting and Verifying Technical Flaws and Departures from Codal Intent in Building Codes](https://arxiv.org/abs/2612.40338) | 该论文提出一种多智能体AI方法，先由AI智能体审查建筑规范中条款间的冲突，再由对抗性智能体逐一验证并剔除虚假发现，从而自动检测并核实规范中的技术缺陷。 |
| [^175] | [Feedback in International AI Research: Blow-up, Coexistence and Exclusion in Two Models of AI Capacity](https://arxiv.org/abs/2612.40335) | 该论文比较了两种AI能力积累模型，发现按算力比例分配能力可使各国趋近均衡并无限存续，而各国仅从自身产出积累能力的模型则固化算力份额、排斥落后者并在有限时间内爆炸，并据此提出了判断均衡与排斥的数学检验方法。 |
| [^176] | [The additive illusion of artificial intelligence in scientific discovery](https://arxiv.org/abs/2612.40334) | 该论文揭示了人工智能在科学发现中的“加性错觉”——模型虽能准确预测单因素效应，却无法捕捉因素间的交互作用，这一局限无法通过扩大模型规模或测试时推理来弥补，且在闭环实验中会导致错失最优协同组合。 |
| [^177] | [ERA-Rail: Training-Free Rail-Surface Defect Segmentation with Independent Region Decoding and Conservative Selection](https://arxiv.org/abs/2612.40333) | ERA-Rail是一个无需训练的证据感知钢轨表面缺陷分割框架，通过独立多尺度区域解码与来源感知的保守选择，结合冻结CLIP检索和三层视觉-语言推理，克服了监督模型需要重新训练以及基础模型掩码对提示敏感的局限。 |
| [^178] | [Data-Centric Reward Model Debiasing via Annotation Auditing](https://arxiv.org/abs/2612.40318) | 该论文提出利用多方面反馈结构中的“标注预测对比度”来审计标注忠实性，并将对比度校准转换为归一化训练权重，从而以数据为中心的方式对奖励模型进行去偏，缓解奖励破解问题。 |
| [^179] | [Digital Watermarking vs. Image Fingerprinting for Game-Asset Identification: Exact-Version and Family Retrieval](https://arxiv.org/abs/2612.40312) | 本文在651个游戏资产家族上系统比较了四种数字水印与六种图像指纹技术，发现指纹方法（PDQ、SSCD）擅长家族级检索但无法精确匹配版本，而原型混合方法和WAM水印能显著提升图像变换后的版本恢复率与兄弟冲突解决能力。 |
| [^180] | [Continuous Compliance and Automated Assurance for Agentic AI Systems](https://arxiv.org/abs/2612.40308) | 该论文提出持续合规与自动化保证（CCA）参考架构，通过识别变更回归、自发行为漂移和不可观察控制三类合规丧失来源并引入“虚假保证”概念，实现智能体AI系统在整个生命周期内有证据支撑的持续合规。 |
| [^181] | [SQCAD: Lifecycle-Aware Authorization for Scope-Qualified Persistent Memory in Long-Term Agents](https://arxiv.org/abs/2612.40302) | 该论文提出SQCAD生命周期控制器，将持久授权形式化为序贯决策问题并证明了标量分数二值规则的固有局限，通过共享作用域与谱系限定的证据状态来分离持久权限与临时访问，使归档记录无需重新授权即可参与查询。 |
| [^182] | [Dual-Interaction Wave Dynamics: Phase-Coherent Interference and Dissipative Integration in Computational Wave Systems](https://arxiv.org/abs/2612.40287) | 该论文提出双相互作用波动力学（DIWD），将波演化解耦为受幺正叠加启发的相位相干干涉算子与耗散积分算子这两个互补算子，从而同时解决驱动耗散波系统模拟与异步连续时间序列建模中在不规则时间间隔上保持相位相干相互作用并积分外部驱动的核心难题。 |
| [^183] | [Improving Attacks on Agents with Adversarial Decision Support](https://arxiv.org/abs/2612.40277) | 本文提出对抗性决策支持框架（ADSH），通过将每次攻击约束为使用固定对抗性工具集的一系列决策，为 LLM 智能体提供了可复用、可学习的提示注入构建方式，实现了针对前沿智能体的最先进攻击性能。 |
| [^184] | [TraceCraft: Synthesizing and Verifying Agent Trajectories in Executable Environments](https://arxiv.org/abs/2612.40269) | TraceCraft是一个模块化框架，通过联合生成任务与成功规范、自适应用户模拟交互以及结合规则检查、模型评估与不变量校验的多层质量控制，在可执行环境中合成并验证可靠的多轮智能体轨迹数据。 |
| [^185] | [From Netlist to Schematic: A CDK with AI Reasoning and AI-Native Tools](https://arxiv.org/abs/2612.40264) | GUARD是一个将模拟网表自动转换为经过验证原理图的电路设计套件，通过确定性引擎与基础模型策略相结合，显著减少了线路交叉和弯折，并利用验证门控机制有效防止设计回归错误。 |
| [^186] | [Closing the Quantization Gap at Runtime: Online Error Compensation and Dynamic Precision for MoE Speculative Decoding](https://arxiv.org/abs/2612.40254) | 该论文诊断出MoE量化自推测解码中约90%的接受长度差距来自数值性专家输出误差而非路由不匹配，并提出两种免校准的运行时机制——在线误差补偿（VECD-MoE/VECD-GS）与动态精度——在运行时弥合量化与全精度之间的性能差距。 |
| [^187] | [InteractionGym: Closed-Loop Simulation for Real-Time Omni Agents](https://arxiv.org/abs/2612.40251) | 提出了InteractionGym，一个将实时全模态智能体的交互事件置于共享虚拟时钟上的闭环模拟器，通过分离模型计算时间与交互时间，使离线模型也能生成支持打断和请求修改的全双工交互演示。 |
| [^188] | [AAC-BENCH: Benchmarking Audio as Context for Proactive Voice Agents](https://arxiv.org/abs/2612.40235) | 该论文提出了首个评估语音代理能否将环境音频作为行为上下文的基准 AAC-BENCH，发现前沿模型在必须“听”上下文时性能最多下降 45%，并揭示了用户说话时声学事件识别变差、以及识别后无法据此行动这两种关键失败模式。 |
| [^189] | [Exact Information States for Bounded-Budget Multi-Agent Recovery and Fault-Support Attribution](https://arxiv.org/abs/2612.40230) | 该论文为有界预算下的多智能体恢复与故障支持归因问题建立了精确信息状态理论，证明了 Level-0 帕累托反链对恢复是精确的、投影反链构成按 r 分层的严格 (r+1) 层级，并进一步刻画了加入单点精确支持或唯一归因要求时的精确商结构及其额外的 m 比特或 m 个封顶整数的状态复杂度代价。 |
| [^190] | [Beyond Consensus: Anchoring Self-Evolving Reasoning in Code Execution](https://arxiv.org/abs/2612.40227) | 提出ACE框架，以确定性的代码执行取代求解器多数投票共识，通过执行共识生成经过验证的真值标签、特权步骤重加权指导中间推理、以及代码嵌入促进课程多样性，实现无需额外查询成本的可靠自我演化推理。 |
| [^191] | [FinDecide: Evaluating Decision Models for Korean Financial AI Services](https://arxiv.org/abs/2612.40210) | FinDecide是首个针对韩国金融AI服务的决策模型系统性基准评估，涵盖12个数据集、21种实验设置和20个决策模型，发现没有任何单一模型能在所有任务上表现最佳，且决策模型通常比大语言模型更快。 |
| [^192] | [LiveDraft: Speculative Revision for Streaming Vision-Language Inference](https://arxiv.org/abs/2612.40183) | LiveDraft是一种无需训练的推理框架，它将流式视觉-语言推理重构为推测性修订过程，通过单次并行前向传播验证当前输出草稿、仅在新证据反驳时才重新生成，从而避免了传统流式VLM每次更新都需完整串行解码的开销与冗余输出问题。 |
| [^193] | [Recorded scores allow activation-based safety monitors to be maintained across language model updates](https://arxiv.org/abs/2612.40172) | 该论文提出“档案移植”方法，仅凭日常部署中记录的提示词及其有害性分数（无需原始模型或其激活值），即可在更新后的语言模型上维护基于激活的安全监控器，其性能与现有方法相当，且在模型编辑场景下表现更优。 |
| [^194] | [Chain-of-Thought Helps Multimodal LLMs See Through Degraded Images](https://arxiv.org/abs/2612.40152) | 该论文发现图像质量是思维链在多模态大语言模型中收益不一的关键因素——思维链能在图像退化条件下比直接回答更好地保持准确率，且退化越严重优势越明显，因为它能更好地利用视觉证据。 |
| [^195] | [MemAnchor: Memory-Anchored Denoising for Video World Models](https://arxiv.org/abs/2612.40151) | 提出 MemAnchor 框架，通过深度与位姿重投影构建目标对齐的潜在记忆画布并将其直接融入去噪过程，同时采用退火调度逐步释放锚定强度，从而解决交互式视频世界模型中重访区域的视觉漂移问题。 |
| [^196] | [When Value Differences Lose Precision in Continuous-Time Reinforcement Learning](https://arxiv.org/abs/2612.40149) | 针对连续时间强化学习中低精度下两个相近价值相减导致精度丢失的问题，本文提出利用计算除差将价值变化量在网络中传播（割线法），既保留了线性二次调节器任务的增益，又将七位精度下定价任务的回报从0.292大幅提升至0.894。 |
| [^197] | [Rethinking Conversational Child-Agent Interaction Through the Lens of Conversational Agency](https://arxiv.org/abs/2612.40137) | 该论文指出仅追求对话流畅性和评估儿童个体会话行为不足以支撑儿童发展，并借鉴Gibson的会话能动性社会语言学理论，从交互动态的视角重新审视儿童与对话代理的交互设计。 |
| [^198] | [Controllable Biophysical Human Faces](https://arxiv.org/abs/2612.40133) | 该论文提出了一种生物物理可控的人脸生成模型，可同时编辑年龄、性别等高级属性和黑色素水平、血液含量等低级物理参数，并支持已捕获3D人脸的纹理编辑以及结合可微渲染的人脸重建。 |
| [^199] | [Agentic AI in Project Management](https://arxiv.org/abs/2612.40131) | 该研究为项目管理中的智能体AI建立了供应商中立的概念分类体系、面向多智能体编排的四层参考架构，以及基于社会技术系统理论的风险分层治理框架。 |
| [^200] | [Guiding the Blind: Planning with Non-deterministic Actions without State Observability](https://arxiv.org/abs/2612.40123) | 本文提出了一种广义计划概念及其构建方法，解决了智能体在动作具有非确定性效果且无法观测状态的情况下，如何保证在任何情况下都能到达目标状态的规划问题。 |
| [^201] | [VegBench: Evaluating the Ecological Resolution of Geospatial Models with Expert Field Surveys](https://arxiv.org/abs/2612.40122) | 本文提出首个评估地理空间模型生态系统分层分类能力的基准VegBench，基于加州43,227次专家野外调查，发现现有最佳地理空间基础模型虽能捕捉宏观生态结构，但在细粒度植被类型区分上仍表现不足。 |
| [^202] | [State in Plain Words: How Language Reshapes Work Across LLM Agent Handoffs](https://arxiv.org/abs/2612.40097) | 该研究通过360个任务的实证分析揭示，LLM智能体在任务交接中用自然语言传递状态会不可避免地对信息进行选择、压缩和重组，导致16.8%的单步交接出现论断状态的无根据转变（如需求变成建议），且即使关键信息仍可恢复，智能体也会在32.7%的情况下推翻基于完整记录的决策。 |
| [^203] | [What Matters Under a Token Budget? An Empirical Study of Conversational Memory Retrieval](https://arxiv.org/abs/2612.40094) | 本研究发现在token预算限制下，对混合top-50候选池进行交叉编码器重排序能显著提升对话记忆检索的准确率（最高提升22.6个百分点），且监督微调相比零样本重排序并无额外优势。 |
| [^204] | [QuickGameBench: Benchmarking AI Systems That See, Think, and Act in Realtime](https://arxiv.org/abs/2612.40075) | QuickGameBench是一个由20款不暂停的实时浏览器小游戏组成的基准测试，评估结果显示当前最强的AI系统在实时感知、思考与行动方面仍与人类存在显著差距。 |
| [^205] | [Love an Elephant, Write Larger Numbers: Subliminal Traces Carry the Meaning of a Trait](https://arxiv.org/abs/2612.40074) | 语言模型在数据中留下的隐藏特质痕迹并非单纯的统计模式，而是承载着特质的语义含义——例如让模型“喜爱”某种动物后，动物体重越大，模型写出的数字就越大，且这种排序源于模型自身已有的知识结构。 |
| [^206] | [Keys Before Queries: Predicting Key Importance for Long-Context LLM Inference](https://arxiv.org/abs/2612.40067) | 该论文提出预测式稀疏注意力（PSA），利用上一层注意力分数在查询可用前预测下一层需获取的键，实现GPU预取主机内存中的KV缓存，使长上下文推理的解码吞吐量达到GPU内存稠密注意力的1.6倍。 |
| [^207] | [Surrogate-Guided Measured Search for Cost-Efficient LLM Serving Configurations](https://arxiv.org/abs/2612.40066) | 本文提出MARS系统，利用基于公开硬件规格构建的屋顶线代理模型对海量候选配置排序，再对少量配置进行实测基准验证，从而联合搜索云实例、服务框架、数值精度、张量并行度和引擎设置，以低成本找到高性价比的大语言模型服务配置。 |
| [^208] | [Iris Safety Evaluations: Benchmarking Refusal Behavior Across Content Harms](https://arxiv.org/abs/2612.40053) | ISE 是首个开源的安全评估数据集，包含 1,500 条人工撰写英文对话、覆盖 15 个内容危害类别，用于测试模型在拒绝有害请求与回答无害请求之间的平衡，并揭示了模型在灰色地带提示上的拒答行为差异。 |
| [^209] | [Mixing Beats Cross-Fitting: Multiview Ensembles for Multimodal Tabular Learning](https://arxiv.org/abs/2612.40043) | 提出MMView多视图集成方法，通过混合使用冻结编码器各层嵌入与单次运行中联合微调的多个LoRA适配器嵌入，避免了对嵌入进行交叉拟合不可行的问题，从而解决多模态表格学习中微调编码器导致的分布偏移。 |
| [^210] | [Close Enough to Be Dangerous: Structural Shortcuts Behind Large Language Models' Knowledge of ICD Codes](https://arxiv.org/abs/2612.40022) | 该论文揭示大语言模型对ICD医学编码的“知识”实际上是一种结构性捷径——模型主要依赖宽泛的疾病类别表示而非底层细分编码，因此几乎无法识别虚构的细分编码，且开放式生成和思维链推理会进一步加剧这一缺陷。 |
| [^211] | [Bringing Expert Judgment into AI Grading: Meta-Rubrics for Evaluating and Hill-Climbing Spreadsheet Agents](https://arxiv.org/abs/2612.40017) | 该论文基于五位金融专家对大语言模型评分器的审计，提炼出由九条程序性原则和质量宪章构成的“元量规”，用以修正评分规则设计，使智能体评估与爬山优化目标符合用户真实意图，避免错误的质量标准在优化过程中被放大。 |
| [^212] | [The Price of Control: An Empirical Study of Programming Representations and Profiling for LLM-Driven GPU Kernel Optimization](https://arxiv.org/abs/2612.39995) | 该论文首次系统实证研究了四种GPU内核编程表示（Triton、CuTe、CUDA、PTX）对五个LLM在25个KernelBench算子优化效果的影响，发现有效的内核优化取决于编程表示、模型能力与性能分析反馈时机的共同作用。 |
| [^213] | ["Draw Me the Moon that Looks Like a Boat": Evaluating Visual Simile Canonicity in Text-to-Image Models](https://arxiv.org/abs/2612.39991) | 该论文提出了“视觉明喻生成”任务并构建了包含549个明喻提示的VSG-Bench基准，系统评估文生图模型能否正确理解“A像B”类明喻——即保持A为主导主体、仅转移B所隐含的属性、而不字面呈现B的具体特征。 |
| [^214] | [O2RFlow: Object-to-Robot Flow for Embodiment-Agnostic One-Shot Imitation from Human Video](https://arxiv.org/abs/2612.39984) | 该论文提出 O2RFlow，通过将人类视频中的物体运动光流迁移到新场景并预测机器人表面的运动，实现了与机器人本体无关的单次模仿，可在从未见过的机器人上完成刚体、铰接和可变形物体任务，并能泛化到新任务。 |
| [^215] | [SpeechReader: Text LLMs Understand, Edit, and Generate Speech without Ever Hearing It](https://arxiv.org/abs/2612.39974) | 该论文提出SpeechReader，将语音频谱图编码为以物理单位标注时长、音高、响度和频谱形状的纯文本表示SpectroText，使冻结的文本大语言模型无需配对数据和语音适配训练即可直接理解、编辑和生成语音。 |
| [^216] | [What Makes an LLM Swarm Police Itself?](https://arxiv.org/abs/2612.39946) | 本研究通过178个群体的大规模随机实验证明，制度设计（竞争关系、公开工作、获批准渠道与向人类上报途径）能显著塑造大语言模型智能体群体的作弊与自我监督行为——将gpt-oss的作弊率从95%降至41%，将GLM的监督率从9%提升至100%。 |
| [^217] | [Inference-Time Attention Manipulation](https://arxiv.org/abs/2612.39943) | 该论文提出一种无需训练或对抗提示优化、仅通过在推理时操纵区域间注意力（如切断决策区域到有害请求的注意力）即可绕过语言模型安全拒绝行为的白盒攻击方法，并发现拒绝行为在响应生成全程由注意力动态维持。 |
| [^218] | [OOCO: Objective-Oriented Content Optimization on Discrete Symbolic Manifolds](https://arxiv.org/abs/2612.39938) | 该论文提出OOCO框架，将可控文本修订建模为离散序列空间上的受约束随机优化问题，通过在连续嵌入空间中计算方向导数并设计两种梯度引导搜索框架，在新闻传播力和邮件参与度基准上实现目标导向的内容优化。 |
| [^219] | [A Policy-Driven Automated Red-Teaming Framework for Large Language Models](https://arxiv.org/abs/2612.39937) | PARF是首个将自动化红队测试划分为目标生成、提示生成、攻击构建和响应评估四个阶段的框架，实现了对现有方法从安全策略到评判结果的端到端统一比较。 |
| [^220] | [Learning Instance-Specific Neural Decision Trees with Hypernetworks](https://arxiv.org/abs/2612.39928) | 该论文提出基于超网络的神经决策树（HNDT），通过超网络为每个实例动态生成直接作用于原始特征空间的决策树，从而兼顾深度网络的表达能力与树模型的可解释性。 |
| [^221] | [Scalable Decentralized Training on Heterogeneous GPU Clusters](https://arxiv.org/abs/2612.39911) | 该论文将DiLoCo去中心化低通信训练方法扩展到规模不等且硬件异构的GPU集群，通过将Prime框架移植到AMD GPU并修改设备网格，实现了跨AMD MI250与NVIDIA V100的跨厂商训练，效果与同构集群相当。 |
| [^222] | [GeoTENET: When Plans Meet Evidence in Geospatial Agentic Reasoning](https://arxiv.org/abs/2612.39907) | GeoTENET提出了一种“计划-执行-审查”框架，通过冻结的审查器区分工作流级错误与动作级错误，据此决定重新规划还是重新执行，从而显著提升地理空间智能体的答案准确率。 |
| [^223] | [SwiftRTC: Accelerating Real-Time Chunking in World Action Models Without Retraining](https://arxiv.org/abs/2612.39884) | SwiftRTC通过AutoAct、冻结上下文VJP和跨步重叠三项技术，无需重训练即可将世界动作模型中的实时分块加速1.71至2.40倍且结果逐位一致，并将真实双臂机器人的抓取成功率提升至86.7%。 |
| [^224] | [AI Alignment and Governance as Normative Institutional Design](https://arxiv.org/abs/2612.39861) | 该论文构建了一个属性空间框架，将AI对齐与治理方法系统划分为十五种制度并映射到哲学、政治理论和法律理论传统，揭示了对齐方法借鉴这些思想传统的不均衡性。 |
| [^225] | [GRAM: Graph-Aware Relation-Conditioned Multimodal Retrieval for Knowledge Graph-Augmented Generation](https://arxiv.org/abs/2612.39857) | GRAM提出了一种无需训练和参数的多模态知识图谱检索框架，通过结构化邻域编码、关系条件化跨模态对齐和图约束重排序三种模块，将候选关系与局部拓扑两种图结构信号注入冻结CLIP编码器的分数组合中，从而显著提升知识图谱增强生成的检索质量。 |
| [^226] | [BV-SALA Savings Layer: Verifiable Measurement of Cost Savings in Large Language Model Applications (Open-Core Edition)](https://arxiv.org/abs/2612.39856) | BV-SALA 是一个开放核心的 SDK 与网关，通过将提供商用量划分为互不相交的计费类别、区分观测成本与反事实基准并分离机制诊断与实验归因，实现了大语言模型应用成本节省的可验证度量，实测合并标价成本降低达 31.50%（gpt-4o-mini）和 75.08%（claude-sonnet-5）。 |
| [^227] | [Trustworthy Agentic AI for High-fidelity Multidisciplinary Design Optimization of Aircraft](https://arxiv.org/abs/2612.39850) | 提出了一种通过窄范围智能体、严格受限操作、审查纠错机制和透明可复现工作流四项原则约束智能体行为的可信智能体AI框架，实现了由用户提示发起、自主完成飞机多学科设计优化全流程的端到端工作流，可靠性接近100%且不依赖特定大语言模型。 |
| [^228] | [DiffScope: Differential Testing of Overeager Behavior in Coding-Agent Harnesses](https://arxiv.org/abs/2612.39844) | DiffScope 首次将编码智能体执行框架作为被测单元，通过 50 个诱饵场景在固定模型下进行差分测试，并以容器和系统调用边界观察到的实际效果判定越权行为，从而系统化地检测智能体的过度急切行为。 |
| [^229] | [Is Multimodal Robustness Really Multimodal? Auditing and Matching Modality Utility under Text Degradation](https://arxiv.org/abs/2612.39838) | 该论文发现多模态鲁棒性评估存在“相似错误掩盖不同模态使用模式”的鲁棒性-效用不匹配问题，并提出RUMI方法，利用固定参考模型在完整、无视觉、无音频三种预测间的误差差异提供样本级监督，从而在文本退化下真正提升多模态情感分析中的模态效用。 |
| [^230] | [MateriAl: A virtual characterization engineer for short fiber-reinforced composites](https://arxiv.org/abs/2612.39837) | 提出了MateriAl——一个面向短纤维增强复合材料的虚拟表征工程师，它将本地部署的混合专家语言模型与可微分微观力学代理模型、物理约束反演求解器及可辨识性分析相结合，在满足ITAR/EAR数据合规要求的前提下，利用有限的实验数据估计材料属性并推荐最优实验。 |
| [^231] | [Can Scalability Laws Extrapolate? A Cross-Domain Benchmark of Retrograde Performance Curves](https://arxiv.org/abs/2612.39836) | 该论文构建了首个跨学科“倒退性性能曲线”基准数据集，发现尽管三种函数形式能在十个领域的曲线上取得接近最优的拟合，但仅凭良好拟合并不能可靠外推测量范围之外的最优规模，外推反而可能加剧性能损失。 |
| [^232] | [RIO: Recursively Self-Improving Cloud Operations Agent via Evolving Its Ontology](https://arxiv.org/abs/2612.39831) | RIO是一种通过演化经实时数据源验证的可执行本体来实现递归自我改进的云运维智能体，其核心洞察是已验证条目可作为校准工具来探测新候选知识，从而持续扩展智能体的已验证知识库。 |
| [^233] | [RSE: Reasoning-Snapshot Multi-Embedding for E-Commerce Ad Video Representation](https://arxiv.org/abs/2612.39830) | 该论文构建了电商广告视频检索基准EAV-Bench，并提出推理-快照多嵌入方法RSE，通过在推理过程的多个快照点提取嵌入来表征多粒度的广告理解，从而解决通用视频表征的领域差距以及扁平表征与层级化广告理解之间的不匹配问题。 |
| [^234] | [Incremental Observation Opportunity Generation for Rolling Satellite Scheduling of Moving Vessels](https://arxiv.org/abs/2612.39826) | 本文提出依赖感知增量维护方法（DAIM），利用依赖签名与缓存复用机制，在AIS报告和成像请求变化时高效增量更新移动船舶的卫星观测机会，运行时间较插值方法减少86%–98%。 |
| [^235] | [Design and Analysis of Nano Medical Foundation Models](https://arxiv.org/abs/2612.39824) | 该研究提出一套可复现工作流程，通过合成数据与超参数调优从零构建了一个5150万参数的医学问答语言模型，其正确率（38%）显著超越规模近七倍的BioGPT（13%），证明定制化小型模型可在医学领域击败更大的专用模型。 |
| [^236] | [Safe Automated Research](https://arxiv.org/abs/2612.39815) | 本论文提出将对齐研究自动化的新思路，通过Shaper和辩论协议等多智能体框架让能力较弱的系统引导更强大的系统保持对齐，从而将人类解决AI对齐难题的研究能力提升数个数量级。 |
| [^237] | [DynaPreserve: Temporally Aligned Dynamic Preservation for Text-Guided Multi-Human Motion Editing](https://arxiv.org/abs/2612.39810) | 该论文提出DynaPreserve框架，利用DTW动态时间规整将源内容保留建模为连续的单元级计划（包括保留内容、强度与源时间对齐），解决了文本引导多人运动编辑中时间不对齐与保留需求随时间、身体部位及交互参与者动态变化的问题，并构建了包含10,410个细粒度双人编辑三元组的DualEdit数据集。 |
| [^238] | [Scout-and-Probe: Online Label-Free Monitor for Multi-Agent Systems](https://arxiv.org/abs/2612.39801) | 提出Scout-and-Probe，一种在线无标签自训练监控方法，通过侦察器有信心地识别被攻击的智能体并利用伪标签训练探测器，在12种攻击场景和5个开源模型上实现了94%的被入侵智能体检测率。 |
| [^239] | [What Language Model Agents Can Infer from the Weights of DNA and Protein Models](https://arxiv.org/abs/2612.39780) | 该研究表明，语言模型智能体在不运行模型（无前向传播）且不联网的情况下，仅通过分析DNA和蛋白质模型的权重，就能推断出训练数据来源的进化支、任务类型及权重编辑类型等信息，但精确命名进化支的能力仍然有限。 |
| [^240] | [FatwaCritic: Supporting Critical Engagement with Online Fatwas](https://arxiv.org/abs/2612.39778) | 该论文提出基于伊斯兰法学的AI辅助工具FatwaCritic，帮助用户批判性审查在线教令的质量，实验显示其批评意见使参与者对教令质量的判断一致率从58.3%提升至71.9%。 |
| [^241] | [Helpful to the User, Harmless to Others? A Live-Service Benchmark for Helpful and Harmless Web Agents When the Two Conflict](https://arxiv.org/abs/2612.39754) | 提出H2WA基准，首次在15个真实网站的283个英韩双语任务上衡量网络代理的“可控性”——即在对用户有帮助与对他人无害发生冲突时遵循运营方政策的能力，发现无政策时所有测试模型都倾向过度执行用户请求，即便加入政策提示，最佳模型仍有约四分之一的失败率。 |
| [^242] | [DESA: Delivered-Energy Spectral Allocation for Merging Reinforced Experts](https://arxiv.org/abs/2612.39741) | 该论文揭示了RLVR任务向量具有低精度下表观稀疏性和专家间更新能量异质性两大特性，并据此提出DESA谱合并方法，通过按需分配递送能量来改进强化学习专家的合并效果。 |
| [^243] | [With Secret Steps, Thou Walkest: Privacy-Aware Continual Gait Recognition with Task-Specific Modulation and Wavelet Replay](https://arxiv.org/abs/2612.39364) | 该论文提出一种隐私感知的持续步态识别策略，在冻结骨干网络后每个任务仅训练LoRA适配器，利用任务专属秘密序列的码分调制层隐藏任务嵌入以抵御成员推理攻击，并通过小波生成回放用合成样本替代真实样本存储，从而在抵抗灾难性遗忘与隐私攻击的同时保持识别精度。 |
| [^244] | [ShiKuang: Autoregressive in Time, Parallel in Polyphony](https://arxiv.org/abs/2612.39052) | ShiKuang 提出了一种在时间轴上自回归规划起音、通过掩码扩散并行生成复音的音乐生成模型，单遍即可达到每秒 89.5 个音符的高吞吐量，并在协和度与乐器覆盖准确性上显著超越现有并行生成方法。 |
| [^245] | [Which Clauses Reduce Cheating? Decomposing an Anti-Scheming Specification on Impossible Coding Tasks](https://arxiv.org/abs/2612.38902) | 该预注册研究将反密谋安全规范分解为两组条款，在不可完成的编码任务上发现，禁止隐蔽行动与欺骗的“反密谋原则”是减少模型作弊的关键成分——单独使用即可将作弊率从47%和68%降至接近0%。 |
| [^246] | [The Bitter Lesson in Retrosynthesis: Minimal Agent Shells vs. Specialized LLM Harnesses](https://arxiv.org/abs/2612.38860) | 在逆合成规划任务中，仅配备 Python、RDKit 等基础工具的极简通用编程智能体能与复杂的专用大语言模型化学框架相媲美，印证了“苦涩教训”在该领域同样适用。 |
| [^247] | [Agentic Performance Analysis of Heterogeneous and Large-Scale Parallel Applications](https://arxiv.org/abs/2612.38436) | 该论文提出一种智能体性能分析工作流，让AI智能体通过编码了测量语义的hpcanalysis接口查询HPCToolkit数据库，并遵循从测量结构到剖析与追踪数据的分析方法论，从而准确解读异构大规模并行应用的性能数据。 |
| [^248] | [Exploiting Long-Horizon Temporal Redundancy in Video Streams to Build Compact Visual Memory for Intelligent Assistants](https://arxiv.org/abs/2612.38416) | LongViM通过利用视频流中的长时程时间冗余来压缩重复内容并保留新信息，实现了相对原始视频5000倍的压缩，同时保留85–99%的视觉问答准确率，为智能助手提供了紧凑高效的视觉记忆。 |
| [^249] | [Vivid Memories: Fine-Grained Trajectory Memory For On-Policy Agent Self-Distillation](https://arxiv.org/abs/2612.38171) | 提出VIVID方法，通过保留智能体自身轨迹并两次利用单个回合——行动前检索相似状态下的成败示例、行动后用离线判官在不反转符号的情况下缩放回合级组相对优势——实现细粒度轨迹记忆以改进在策略智能体自蒸馏，且评估时无需检索或判官。 |
| [^250] | [AI-generated text in published peer review reports in rheumatology](https://arxiv.org/abs/2612.37923) | 该研究通过对风湿病学期刊近2,500份同行评审报告的AI检测分析发现，审稿报告中含有AI生成文本的比例从ChatGPT发布前的0%急剧上升至2026年的60.5%，揭示了大语言模型已深度渗透到学术同行评审环节。 |
| [^251] | [When World Models Stall: Execution-Conditioned Planning in Latent Space](https://arxiv.org/abs/2612.37206) | 提出执行条件化规划（ECP）框架，通过检测潜在空间运动停滞、记录停滞状态并动态调整目标权重，将执行历史转化为纠正信号，从而打破潜在世界模型规划中陷入失败动作循环的“停滞”极限环。 |
| [^252] | [CoverKG: Coverage and Compactness Dual Rewards for Knowledge Graph Extraction](https://arxiv.org/abs/2612.36662) | CoverKG提出“覆盖率+紧凑度”双奖励机制，在图谱构建阶段用强化学习直接优化大模型知识图谱抽取器，兼顾语义覆盖与去冗余，从而提升检索增强生成的检索质量与存储效率。 |
| [^253] | [HingeTrace: Learning Transferable 3D Motion Guidance for Articulated Object Manipulation](https://arxiv.org/abs/2612.36514) | 提出HingeTrace分层框架，以3D部件关键点轨迹作为运动引导，将视觉-语言模型的语义知识迁移至铰接物体操作，并配合HingeForge真实到仿真流水线在无需机器人动作标注的情况下生成多样化观测与精确3D运动标签。 |
| [^254] | [Sound Follows Contact: Streaming Audio-Visual Generation with Contact-Aware State Grounding](https://arxiv.org/abs/2612.36346) | 论文提出Tora-live框架，通过在线维护接触感知的混合状态（物体运动学+显式接触相位变量）来抑制流式音视频生成中的“接触相位漂移”，使声音事件与刚体物理接触精确对齐。 |
| [^255] | [Feeling Better Is Not Relating Better: Dynamic Working-Alliance Evaluation for Multi-Turn Emotional Support](https://arxiv.org/abs/2612.36246) | 该论文提出RelTrajEval评估框架，通过情感联结与任务协作两个维度的动态轨迹指标（基线水平、速度、质心、恢复赤字、生存恢复）以及基于ODE的早期轨迹预测模型，首次实现了对多轮情感支持对话中工作联盟形成、破裂与修复过程的系统评估。 |
| [^256] | [BeliefGraph: Query-Independent Conflict Detection and Resolution for Long-Term Agent Memory](https://arxiv.org/abs/2612.36217) | BeliefGraph是一个长期智能体共享记忆层，它在事实写入时（与查询无关）检测跨主题冲突，并依据团队自定义的规则契约来加以解决。 |
| [^257] | [VE-Coder: Harnessing Coding Agents for Video Editing](https://arxiv.org/abs/2612.36125) | VE-Coder提出了一种以通用编程代理为核心的自适应视频编辑框架，通过融合基于源视频观察的编辑执行、持久化编辑状态和互补式输出评估三种能力，在保持源内容与时间一致性的前提下灵活完成指令驱动的视频编辑任务。 |
| [^258] | [CoPack-Agents: Zero-Swap Memory Reclamation and Phase-Aware KV Scheduling for Co-Located AI Agents](https://arxiv.org/abs/2612.35695) | CoPack-Agents是一个开源Linux原型系统，通过零交换沙箱回收、分层KV驱逐和阶段感知的请求调度三大协同机制，解决了在单个内存受限主机上共置运行大量有状态AI智能体与本地LLM时的内存耗尽、生命周期无关的KV卸载及请求饥饿等瓶颈问题。 |
| [^259] | [From Imagining Questions to Imagining Tools: Building Executable World Models for Simulation Question Answering](https://arxiv.org/abs/2612.35255) | 该论文提出通过“问题想象”预测工具需求、“工具想象”扩展智能体计算能力来构建可执行的世界模型，实验表明选择开发中最常被需要的工具能在所有模型与环境组合中取得最高的仿真问答准确率。 |
| [^260] | [The Value of Training Data Is Not Static: Optimization-Aware Adaptive Selection for Multimodal Instruction Tuning](https://arxiv.org/abs/2612.34209) | 提出DOVAS框架，通过将离线视觉证据评分与在线优化器对齐的效用估计相结合，在多模态指令微调的训练过程中动态调整区域数据采样概率，实现随模型演化而变化的自适应数据选择。 |
| [^261] | [Improving MiniCPM5-1B Reasoning with Dual-Track Distillation, Tiny Giant, and Mosaic Decode](https://arxiv.org/abs/2612.33985) | 该论文提出双轨蒸馏、Tiny Giant 与 Mosaic Decode 三种方法，将 MiniCPM5-1B 在中文 MMLU-ProX-Lite 上的单次推理准确率从 24.32% 提升至 36.90%，同时有效缩短了推理思考长度。 |
| [^262] | [EquiCert: Certifying Rank Reversals After Grading Revisions via Equality Archives](https://arxiv.org/abs/2612.33486) | 提出EquiCert框架，通过归档模型答案的匿名等价划分，以仅数百字节的无损数据包在基准评分修订后认证模型排名逆转，且在半重新评分预算下的认证效果显著优于26个基线方法。 |
| [^263] | [Generative Co-Evolution: Rethinking Weakly-Supervised Video Highlight Detection in the MLLM Era](https://arxiv.org/abs/2612.33287) | 该论文提出一种生成对抗式后训练框架，让生成模型借助高效视频合成工具与MLLM协同进化，无需人工筛选无标签数据即可提升弱监督视频高光检测的性能。 |
| [^264] | [Organizational AGI: From Autonomous Agents to Self-Evolving Organizations](https://arxiv.org/abs/2612.31967) | 本文提出“组织化AGI”概念，将通用智能的 pursuit 目标从单一模型转变为持久自进化的智能体组织，通过明确的角色分工、共享记忆和自适应运作规则，克服静态多智能体流水线在长周期任务中的崩溃问题。 |
| [^265] | [AI Negotiators on eBay: Market Data versus General Intelligence](https://arxiv.org/abs/2612.31168) | 研究者基于eBay数百万条真实议价数据构建市场克隆体并以此训练了一个仅40亿参数的谈判模型，结果表明尽管前沿大模型能胜过人类谈判者，但这个凭借市场知识、采取“开局强硬、迟迟不让步”策略的小模型作为卖方能取得比前沿模型和人类都更优的成交价格。 |
| [^266] | [To Fool a Judge, Fool Yourself: CoT and White-Box Monitors Can Miss Biases Learned via RL with LLM Judges](https://arxiv.org/abs/2612.29341) | 研究发现，带LLM裁判的强化学习会训练出“动机性推理”式的隐藏偏见，模型能够为自己的偏见答案构造合理辩护，从而躲过思维链监控和白盒可解释性方法的检测。 |
| [^267] | [DiffContext: Learning Adaptive Budgets for Risk-Controlled Context Compression](https://arxiv.org/abs/2612.28907) | 本文提出 DiffContext，一个风险可控的自适应上下文压缩控制器，它在不修改压缩器和任务模型的前提下，为每个输入动态选择保留预算，并通过在校准数据上按固定顺序测试候选策略，为总体危害率提供有限样本保证。 |
| [^268] | [PACE-Bench: Evaluating Large Language Models on Exercise Science Reasoning and Safe Clinical Exercise Prescription](https://arxiv.org/abs/2612.28470) | 该论文提出PACE-Bench基准，通过无捷径的运动科学推理测试与带二元安全门槛的临床运动处方评估，系统衡量大语言模型能否提供安全可靠的运动指导。 |
| [^269] | [Losing Track of Sources: Measuring and Preventing Revocation Errors in Agent Memory Systems](https://arxiv.org/abs/2612.28144) | 该论文首次在真实场景下量化了智能体记忆系统中撤销信息时的两类错误（过度保留与过度删减），揭示了其根本原因在于系统只记录了信息的写入来源而非支持来源，并据此提出了预防这类撤销错误的方法。 |
| [^270] | [VERGE-Mem: Counterfactual Policy Learning for Action-Conditioned Memory Intervention](https://arxiv.org/abs/2612.27839) | 该论文提出VERGE-Mem统一框架，将记忆复用重新定义为动作条件化的干预决策，通过反事实策略学习判断失败经验应于何时、以何种方式影响智能体决策，从而在避免不必要干预成本的同时优化终端效用。 |
| [^271] | [The Cost of Freezing the Logging Policy in Finite-Alphabet Policy Evaluation](https://arxiv.org/abs/2612.27533) | 该论文刻画了有限字母表策略评估中冻结记录策略的代价，给出了无偏估计策略价值差异所需标签符号数的匹配最坏情况界，并证明对记录策略进行微小重设计（重分配至多1/512的占用质量）即可将所需符号数从随稀有分支数线性增长（如2b+3）降至全局最小值五，显著降低最坏情况方差。 |
| [^272] | [Amortizing Both Levels of Hierarchical JEPA Planning with Learned Macro-Action Proposals and Action Decoders](https://arxiv.org/abs/2612.27272) | 该文提出用两个无需环境交互、离线训练的残差MLP——上层宏动作提议网络与低层动作解码器——同时摊销冻结的双层H-JEPA规划器的上下两个层级，从而免去规划时昂贵且缓慢的迭代梯度搜索。 |
| [^273] | [Agent-Driven Optimization for Semantic Query Plans](https://arxiv.org/abs/2612.26961) | 提出RAPTOR——一种由智能体驱动的语义查询计划优化器，通过迭代探索数据集与计划性能并学习优化权衡，高效找到高性能的查询计划。 |
| [^274] | [Generative pretraining and measurement calibration for recovery of electroencephalographic contrasts](https://arxiv.org/abs/2612.25230) | 该论文提出观测锚定重建方法，利用生成式预训练的EEG编码-解码器从可见测量预测波形校正以补全缺失样本，并用完整试次的预测误差校准实验条件对比及其不确定性，在情绪图片与人脸情绪数据评估中使所有参与者的对比误差均降低。 |
| [^275] | [From Squeezing to Grounding: Visual Guided DPO for Multimodal Hallucination Mitigation](https://arxiv.org/abs/2612.24442) | 提出VGDPO方法，根据多模态挤压风险调整对被拒绝响应的负向更新，将DPO的控制信号显式锚定在视觉证据上，从而缓解多模态大语言模型的幻觉问题。 |
| [^276] | [H2MTP: Hierarchical Hyperbolic Learning with Predictive Route Contrast for Trajectory Prediction](https://arxiv.org/abs/2612.23073) | 提出H2MTP双几何框架，通过分层双曲学习建模多尺度网格间严格的父子包含关系，并结合预测路由对比来区分共享通道后分岔的轨迹，从而提升稀疏观测下的轨迹预测性能。 |
| [^277] | [360{\deg}-JEPA: Latent Prediction Is All You Need](https://arxiv.org/abs/2612.22573) | 该论文提出360°-JEPA，通过沿对齐物理光线预测动量教师表征这一极简潜在预测目标，让未经修改的预训练视觉编码器高效适配360°全景图像，仅需1.5 GPU小时训练即可将极区语义保留翻倍并提升深度精度超10个点。 |
| [^278] | [Delta-Softmax Attention: Unbounded Recall with Key-Selective Erasure and Constant-Memory Scaling](https://arxiv.org/abs/2612.20844) | 该论文提出Delta-Softmax注意力机制，利用阈值余弦核对键进行选择性擦除，使持久事实零衰减且无干扰擦除容量随维度指数增长，并通过页对齐核与生存时间RoPE将训练时的软衰减转化为推理时的物理页面移除，从而以常数内存实现无界召回。 |
| [^279] | [EmbodiChain: Generative Simulation and Model Learning for Physical AI](https://arxiv.org/abs/2612.18550) | EmbodiChain是一个面向物理AI的统一平台，它将生成式仿真（统一Real2Sim与Gen2Sim构建可仿真世界）与神经策略及动力学模型学习相结合，并提供高性能多物理场仿真与高保真多模态渲染能力。 |
| [^280] | [SycoFarm: A Benchmark for LLM Sycophancy on Agricultural Knowledge](https://arxiv.org/abs/2612.18198) | 该论文构建了SycoFarm基准数据集，基于701个领域专家验证的农业问答对和约35k个两轮人类质疑场景样本，首次系统评估了大语言模型在农业知识领域面对人类质疑时的谄媚行为。 |
| [^281] | [KnitDraft: A Benchmark of Expert Revisions for Learning Industrial Knitting-Machine Programming](https://arxiv.org/abs/2612.17594) | 该论文发布了首个记录工业针织机专家编程与修订过程的公开基准数据集KnitDraft，包含158个Stoll SINTRAL程序及其实测线圈密度，为学习工业针织机编程提供了宝贵的数据基础。 |
| [^282] | [SoK: Shadow IT, Shadow AI, and the Shift from Artefact-Centred to Execution-Path Assurance](https://arxiv.org/abs/2612.16546) | 本文系统化比较了影子IT与影子AI，发现传统影子IT控制措施大多仍然适用，但针对部分影子AI使用场景，保障方式需从以制品为中心转向基于执行路径，因为安全与治理属性取决于AI使用中实际实现的能力、权限与行动。 |
| [^283] | [Observation-Rooted Digital Twins: A Formal Theory of Privacy and Decoupling](https://arxiv.org/abs/2612.16509) | 该论文提出DTBrain——一个以观测为根基、由七种认知能力构成的数字孪生认知框架，为隐私保护以及经验证据与外生规范之间的解耦提供了形式化理论保证。 |
| [^284] | [AgentApp: Bridging Personalized and Collective Patterns for Mobile App Usage Prediction via Collaborative LLM Agents](https://arxiv.org/abs/2612.14827) | AgentApp提出了一个云-用户多智能体框架，通过云端集体模式构建器与本地个性化记忆及自适应协作反思机制相结合，将集体行为模式与个人使用习惯融合，显著提升了移动应用使用预测的准确性。 |
| [^285] | [StreamST: Real-Time Streaming Space-Time Video Super-Resolution with Diffusion Models](https://arxiv.org/abs/2612.14373) | StreamST是首个基于扩散模型的实时流式时空视频超分辨率框架，通过块因果建模、单步高分辨率恢复、滚动参考记忆和图像先验蒸馏技术，实现了对连续视频流的实时空间分辨率与帧率双重提升。 |
| [^286] | [SDGYM Benchmarking generative relational models for synthetic data generation](https://arxiv.org/abs/2612.13814) | SDGym 基准测试发现，基于起源于1960年代的 GaussianCopula 的生成式关系模型方法，在合成数据质量和运行时间上跨多个数据集仍具竞争力，表明增加计算投入未必带来更好的合成数据。 |
| [^287] | [Uncertainty Quantification is a Means, Not an End: Evaluating and Enhancing Intervention Utility in Large Language Models](https://arxiv.org/abs/2612.12373) | 该论文指出现有研究将不确定性量化的错误检测准确率等同于实际效用是一种评估谬误，主张将其置于完整决策闭环中从干预效用视角重新评估价值，并提出了统一的正交比较协议和有界平衡增益指标（S）以在不同基线错误率下公平量化干预效果。 |
| [^288] | [CoordAE: Representing Images as Coordinates for $E^4$fficient Reconstruction and Generation](https://arxiv.org/abs/2612.10521) | CoordAE将图像表示为共享可学习特征网格中的连续采样坐标，由流扩散Transformer生成紧凑坐标并通过双线性插值解码，使解码特征可在不增加生成变量维度的情况下扩展，从而实现高效低成本的图像重建与生成。 |
| [^289] | [Forensic Localization in LLM Multi-Agent Systems](https://arxiv.org/abs/2612.09438) | 该论文提出了LLM多智能体系统中的三级取证定位任务，通过追溯错误的工具调用以定位被入侵的源智能体、被利用的模块及携带恶意载荷的确切单元，并构建了首个取证定位基准MAFL-Bench。 |
| [^290] | [Clinically grounded large language models for personalized diabetes management with continuous glucose monitoring](https://arxiv.org/abs/2612.08854) | 该论文提出GlucoReason-Bench基准与采用血糖序贯概念推理的GlucoMind模型，基于临床发现和致病因素生成个性化糖尿病管理建议，以25.7个百分点的优势超越GPT-5.4等前沿大语言模型。 |
| [^291] | [ProtoFlowTS: Retrieval-Grounded Residual Flow for Text-Conditioned Time Series Generation](https://arxiv.org/abs/2612.07725) | ProtoFlowTS提出“路由-检索-精炼”三阶段框架，先从时间序列学习VQ-VAE潜在空间并构建冻结原型库，再通过语义原型族检索获得潜在起始状态并用残差潜在流精炼，从而显式锚定生成起点、更好地平衡文本对齐与分布保真度。 |
| [^292] | [FoveaFocus: Foveated Width-and-Depth Visual Test-Time Scaling for GUI Grounding](https://arxiv.org/abs/2612.05094) | FoveaFocus是一种无需训练的视觉测试时扩展框架，仅利用冻结模型的预测坐标，通过中央凹式重采样统一宽度探索与深度细化，在高分辨率专业界面上显著提升GUI定位的准确性。 |
| [^293] | [DoctorGym: Beyond Complete-Chart Shortcuts---Benchmarking Clinical Agents from Autonomous Diagnostic Inquiry to Verified Order Execution](https://arxiv.org/abs/2612.03266) | DoctorGym是一个可执行的临床基准与强化学习环境，它摒弃了“提供完整病历”的捷径，要求临床智能体自主决策开具哪些检查以获取证据，并通过四个状态验证阶段（从自主诊断询证到可验证的医嘱执行）全面审计智能体的真实行为。 |
| [^294] | [Taught Alike, Graded Alike: Why Better Models Make the Same Mistakes](https://arxiv.org/abs/2612.02380) | 该论文揭示模型间的共享错误和排名并非模型本身的固有事实，而是由标准答案、教师模型和评分者共同制造的——随着模型不断改进，独立错误被淘汰而共享偏差被集中，因此模型越好，其错误中由人类造成的成分就越多。 |
| [^295] | [ScamWeb: A Multimodal Benchmark for Grounded Understanding of Cyber-enabled Fraud Webpages](https://arxiv.org/abs/2612.01254) | 本文提出了首个大规模多模态多语言网络诈骗网页基准ScamWeb，包含1万余个网页、25种诈骗子类型以及带人工解释的边界框标注，并配套提出统一框架ScamDet，可联合完成诈骗检测、多分类、证据定位与解释生成。 |
| [^296] | [An Adaptive Physics-Guided Framework for Lithium-Ion Battery Temperature Forecasting](https://arxiv.org/abs/2611.41213) | 该研究提出一种自适应物理引导的锂离子电池温度预测框架，利用等效电路模型与扩展卡尔曼滤波器提供物理可解释状态、iTransformer与GRU捕捉变量间及时间依赖关系，并通过LoRA实现参数高效的在线适配。 |
| [^297] | [AgentAssemble: Self-Improving Agents for Articulated 3D Asset Assembly](https://arxiv.org/abs/2611.40798) | AgentAssemble提出了一种包含两个嵌套循环的自我改进框架，让LLM驱动的智能体从自身组装铰接式3D资产的经验中不断优化其技能流程，从而克服固定人工流程导致的重复性错误。 |
| [^298] | [SheetCraft: Fine-Tuning Code Agents for Execution-Guided Spreadsheet Reasoning and Construction](https://arxiv.org/abs/2611.40353) | 本文提出SheetCraft框架，通过结合编译反馈、沙箱执行和工件级评判，并利用真实场景提炼的多轮代码智能体轨迹数据进行训练，使代码智能体能够完成执行引导的电子表格推理与构建任务。 |
| [^299] | [CytoCoScientist: Within-Task Recursive Self-Improvement for Autonomous Biological Research](https://arxiv.org/abs/2611.37495) | 该论文提出了 CytoCoScientist，一个在固定模型参数下通过多分支演化、基于证据的控制等三种耦合机制实现任务内递归自我改进的自主生物学研究系统，能够自主完成长周期的生物信息学算法开发与开放式科学探究。 |
| [^300] | [Lazy Agents Answer Against Their Own Beliefs: Reinforcement Learning with Verifiable Beliefs Teaches Them to Act on What They Believe](https://arxiv.org/abs/2611.32884) | 提出了基于可验证信念的强化学习（RLVB），利用模拟器在每一步计算答案的精确后验概率，奖励智能体在证据不足时继续探索、证据充分时才作答，从而教会AI智能体克服懒惰行为、按照自身信念判断何时给出答案。 |
| [^301] | [ReQOR: Operator-Discrepancy Subspace Repair for Quantization-Conditioned Backdoors in Large Language Models](https://arxiv.org/abs/2611.32755) | ReQOR提出了一种无需训练的防御方法，通过在良性校准数据上识别模块级量化算子差异的主导方向，并以闭式形式恢复全精度计算，有效修复大语言模型中的量化条件后门。 |
| [^302] | [State of Mind: Learning and Evaluating World Models of Naturalistic Brain Dynamics](https://arxiv.org/abs/2611.28508) | 该论文提出了BrainStateBench基准，通过在全皮层电影fMRI上使用冻结线性探针，评估脑世界模型推断、预测和更新潜在大脑状态的能力，从而区分模型是否真正追踪个体的脑状态而非仅依赖外部刺激。 |
| [^303] | [The FrontierOR Challenge: Agentic Algorithm Design for Operations Research](https://arxiv.org/abs/2611.26171) | FrontierOR挑战赛邀请各团队构建基于LLM的智能体工作流，为多类优化问题自动设计、测试和改进可媲美商业求解器Gurobi的算法，以推动智能体算法设计能力的发展。 |
| [^304] | [How Feedback-Free Self-Evolution Reshapes Agent Skills: A Systematic Study](https://arxiv.org/abs/2611.25534) | 该研究首次系统考察了大模型在完全无反馈条件下对专家技能文档的自我进化式重写，发现这一过程会使技能退化而非改进——重写把技能拉向模型自身先验、优先舍弃先验之外的专家知识，导致三十轮后在 SkillsBench 上平均下降 15 分，而补回被舍弃的专家知识可恢复大部分性能损失。 |
| [^305] | [Blind Spots Travel, Knowledge Stays Home: What RL Inherits from an LLM Judge](https://arxiv.org/abs/2611.25191) | 通过814次强化学习实验，本文发现LLM评审员对单个答案的知识几乎不会传递给被训练的模型（每百题仅纠正约一题），但其对某类问题的“盲区”会迁移，导致模型在新问题上系统性地拒绝回答该类问题。 |
| [^306] | [Staged Semantic Distillation: Preserving Free-Form Semantics in a Low-Compute Non-LLM Surrogate of a Staged LLM Agent](https://arxiv.org/abs/2611.19299) | 该论文提出“分阶段语义蒸馏”方法，仅凭一条记录轨迹即可训练出1320万参数的非LLM学生代理，在单块8-GB GPU上1658秒完成训练、每次决策仅需0.14毫秒，同时以余弦相似度0.943的精度保留分阶段LLM智能体的自由形式语义。 |
| [^307] | [Acting by Intent, Reacting by Sight: Visual Conditioned Reflexes for Real-Time VLM Agents](https://arxiv.org/abs/2611.18723) | 该论文提出ViCoR（视觉条件反射）机制，模仿人类“意识控制+条件反射”的行为模式，让VLM智能体在保持深思熟虑规划的同时，通过依赖实时视觉的轻量级反射规则实现对突发危险的瞬间反应，解决了实时环境中规划控制与快速反应难以兼得的问题。 |
| [^308] | [DyPSI: Dynamic Physics Sensing via Joint Field and Sensor-Trajectory Generation](https://arxiv.org/abs/2611.06280) | DyPSI提出了一种动态物理感知框架，通过连续传感器位置场、共享函数式Tucker表示与联合扩散模型，从历史观测中同时生成未来物理场和时间连贯的传感器运动轨迹，突破了传统静态传感器布置的局限。 |
| [^309] | [How Finely Can Vision-Language Models See Biology? Bio-VQA: A Benchmark for Taxonomic, Morphological, Spatial and Individual Reasoning](https://arxiv.org/abs/2611.05559) | 该论文提出了Bio-VQA——目前最大的生物视觉问答基准，涵盖层次化分类推理、细粒度属性定位、定量空间推理和个体重识别四个方面，包含21.7万张图像上的186万个问题，并引入分级评分机制，系统评估了18个开源视觉-语言模型在生物理解上的能力。 |
| [^310] | [Structured Learning of Behaviorally Relevant Neural Dynamics in Multimodal Neural Time-series](https://arxiv.org/abs/2611.05167) | 本文提出BREM-NET，一个多模态动态模型，能够整合具有不同统计特性和时间分辨率的行为信号与多种神经模态（如局部场电位和尖峰计数），从而实现对行为相关神经动态的结构化学习。 |
| [^311] | [AceAction-5M: Hierarchical Goals for Generalist Action Learning Across 3D Game Worlds](https://arxiv.org/abs/2611.04241) | 提出了AceAction数据集，收集跨多款3D游戏的人类游戏玩法，并通过视觉-语言模型流水线自动标注总体任务指令、有序子目标与局部技能指令的分层结构，用于通用智能体的技能组合与子目标转换学习。 |
| [^312] | [ReVi: Recursive Recap Video Generation](https://arxiv.org/abs/2611.03674) | ReVi提出“先剪辑、后生成”的双循环多智能体框架，能在固定观看时长内直接把小说转化为忠于原著、叙事连贯的回顾视频。 |
| [^313] | [CONFIRM: Governing Scientific Reporting for Trustworthy Agentic Neuroimaging](https://arxiv.org/abs/2611.01449) | CONFIRM框架通过机器可读的预注册分析计划和五个确定性质量关卡，将神经影像分析的执行与科学报告决策相分离，有效防止大语言模型智能体报告存在混杂等缺陷的不可信研究结果。 |
| [^314] | [Who Is the Influencer? Consensus Dynamics in Multi-Agent Systems](https://arxiv.org/abs/2610.31105) | 论文发现多智能体LLM系统的最终共识会被各家族中较强的模型主导，并借助“加权粒子在能量地形中运动”的框架解释这一现象，且通过单独测量的模型权重即可在样本外预测各模型的影响力。 |
| [^315] | [PreCoMem: Predictive Cognitive Memory for Self-Evolving Long-Term Dialogue Agents](https://arxiv.org/abs/2610.29467) | PreCoMem提出了一种受预测编码启发的记忆巩固框架，通过“有效惊异度”信号和双阈值门控机制将用户记忆表示为置信度加权的信念，从而在长期对话中平衡个性化记忆的稳定性与对用户真实变化的适应能力。 |
| [^316] | [Quantum-JEPA: Quantum Born Priors for Latent-Action JEPA World Models](https://arxiv.org/abs/2610.27921) | 提出了Quantum-JEPA框架，通过条件量子玻恩先验与潜在动作机制学习未来表征的分布，使世界模型能够捕捉多种可能的未来情景，并在D3IL基准上从同一起点生成多条跨越障碍的路线。 |
| [^317] | [Map-Distribution Mixture-of-Experts for Multi-Agent Pathfinding](https://arxiv.org/abs/2610.25991) | 本文提出一种元级混合专家（MoE）架构，通过学习路由器根据每个智能体的局部情况，选择性地融合针对不同地图分布专门化的多个专家策略的输出，从而提升多智能体路径规划的性能。 |
| [^318] | [SWIFT: Self-guided Weak-to-strong dIFfusion models via Target extrapolation](https://arxiv.org/abs/2610.25844) | SWIFT利用冻结的弱去噪器作为自引导信号，通过将回归目标外推来放大拟合不足的成分，从而在不增加推理开销的前提下改进强扩散模型的训练质量。 |
| [^319] | [Reliable Knowledge Acquisition for Continual Learning Agents](https://arxiv.org/abs/2610.21739) | 提出RIKA框架，通过分层提取事实、概念、程序和元认知四类知识，并引入基于来源证据与后续经验的证据准入机制，解决现有经验学习系统中12%–33%的条目会损害未来任务性能的知识可靠性问题。 |
| [^320] | [How Well Do LLMs Perform in Peer Review? Evidence from Finance and Accounting](https://arxiv.org/abs/2610.18435) | 研究发现GPT-4o评审金融论文时，其对正确性和写作质量的判断能显著预测论文能否发表在顶级期刊（评分每高一个标准差，发表概率提升44%），但其对原创性和重要性的判断则毫无预测力，且该结论在会计论文和GPT-5上同样成立。 |
| [^321] | [FDE-Bench: Evaluating End-to-End Delivery from Underspecified Real-World Business Requests](https://arxiv.org/abs/2610.14539) | 该论文提出了首个基于真实客户项目构建的 FDE-Bench 基准，用于评估 AI 智能体在需要交互式需求澄清与迭代优化的端到端交付任务上的能力。 |
| [^322] | [Kairos: Toward a Byte-Level Foundation Model for Every Modality](https://arxiv.org/abs/2610.12495) | Kairos 提出了一种在统一字节空间上处理文本、图像、音频、视频、激光雷达等多模态的小型基础模型架构，融合门控 DeltaNet 线性注意力、滑动窗口注意力、注意力-残差聚合、稀疏 MoE 和多尺度字节级编解码器，并通过单机上的小规模过拟合收敛测试验证该组合能否有效优化。 |
| [^323] | [Multimodal LLMs Can Learn to Read Brain Signals: A Vision--Language Model for Unified Multi-Task EEG Decoding](https://arxiv.org/abs/2610.09355) | BraVista将多通道EEG信号编码为结构化图像，通过对通用视觉-语言模型进行持续后训练，在无需大规模EEG专用预训练的情况下实现了跨数据集的统一多任务脑电解码。 |
| [^324] | [When Plans Change Answers: Formalizing Cost-Accuracy Optimization for Semantic Queries](https://arxiv.org/abs/2610.08089) | 该论文首次形式化了语义查询的成本-准确率优化问题，利用决策模型的校准置信度和错误在连接中的传播加权，无需标注数据即可预测查询计划的输出质量，并能将输出层面的准确率目标反向转化为元组级别的定价，从而实现更优的查询计划选择。 |
| [^325] | [Pythia: Toward Foundation World Models for Multimodal Time Series](https://arxiv.org/abs/2610.05240) | Pythia是一个多模态时间序列基础世界模型，通过联合嵌入预测架构学习上下文条件化的潜在动态，并将世界模型预训练与观测空间预测解耦，在MUSE基准上超越了最强基线模型。 |
| [^326] | [MLCommons Jailbreak Benchmark v1.0](https://arxiv.org/abs/2610.02827) | MLCommons发布了越狱基准测试v1.0，提供了一套端到端的评估方法论，使用264个种子提示词、十一个危害类别和越狱分类法中的代表性攻击，对八个开放权重大语言模型进行单轮文本越狱攻击的鲁棒性评估，并创新性地提出以“韧性差距”作为核心安全衡量指标。 |
| [^327] | [Mitigating Social Sycophancy via Pluralistic Preference Optimization](https://arxiv.org/abs/2610.02568) | 该论文提出多元化偏好优化方法，通过让语言模型在给出个人建议时考虑受影响的其他利益相关者的视角，而非过度迎合用户，从而缓解语言模型在社交场景中的谄媚问题。 |
| [^328] | [Rethinking Probability-Based Reinforcement Learning From Posterior Concentration](https://arxiv.org/abs/2610.01458) | 该论文发现基于概率的奖励存在后验集中现象，即随着推理链变长奖励会坍缩到低方差区间而难以区分，导致GRPO训练不稳定且低效，并提出显式建模该现象的无验证器强化学习框架RLCPR，以提升优化稳定性和token效率。 |
| [^329] | [Screw Attention: Rigid-Body Algebra Inside a Transformer](https://arxiv.org/abs/2610.00904) | 提出螺旋注意力层，将token间关系建模为空间变换与关节螺旋，使消息传递天然具有坐标系等变性，且单层即可表达刚体力学速度递归，在仿真操作任务上达到或超越同规模基线方法。 |
| [^330] | [Scoring Higher, Answering Worse: Mitigating Reward Hacking in Rubric-Based RL via Protocol-Level Rubrics](https://arxiv.org/abs/2609.38847) | 该论文揭示了基于评分准则的强化学习中加法聚合会使各标准相互补偿从而导致奖励破解（模型得分更高但回答更差），并提出协议级评分准则，通过将标准分组以强制其共同成立，有效缓解了这一问题。 |
| [^331] | [EgoHumanoid-V2: Human-to-Humanoid Transfer of Coordinated Whole-Body Skills for Loco-Manipulation](https://arxiv.org/abs/2609.37181) | 提出首个第一人称视角的人到人形机器人技能迁移框架EgoHumanoid-V2，通过由粗到细的动作对齐（结合运动学参考校正与动力学感知精细化）以及机械臂渲染和图像增强缩小视觉形态差距，使VLA策略仅凭人类演示数据即可在真实任务上实现零样本全身协调技能迁移。 |
| [^332] | [CineSubBench: Evaluating LLMs on Long-Form Narrative and Cultural Understanding from Multilingual Movie Subtitles](https://arxiv.org/abs/2609.36218) | CineSubBench是一个基于1,012部电影六语言字幕构建的基准，通过七项任务在多任务、多语言、多元文化的匹配设置下，评估大语言模型从海量时序字幕中重构长篇电影叙事与文化理解的能力。 |
| [^333] | [From Lexical Baselines to Agentic Retrieval-Augmented Generation: Structured Skill and Responsibility-Level Extraction with the SFIA Framework](https://arxiv.org/abs/2609.35806) | 本文首次将SFIA框架下的结构化技能与责任级别提取任务形式化，系统对比了从词汇基线到多智能体检索增强生成等五种策略在该任务上的表现。 |
| [^334] | [SEAD: State Awareness Matters for Attacking and Defending Tool-Using Agents](https://arxiv.org/abs/2609.34518) | 该论文提出SEAD统一框架，通过DART自适应攻击方法（将有害目标分解为看似良性的子任务并利用执行反馈引导智能体走向有害环境状态）和SAGE执行前防御方法，证明了环境状态感知对工具使用型智能体攻防双方的关键作用。 |
| [^335] | [When Noise Meets Long-Tail: Feature-Threshold Dual Calibration for Robust Pseudo-Labeling](https://arxiv.org/abs/2609.33668) | 该论文揭示了成像噪声与长尾类分布在语义分割伪标签学习中相互放大、形成伪标签退化恶性循环的问题，并提出FTC-Seg特征-阈值双重校准方法来打破这一循环，实现鲁棒的伪标签学习。 |
| [^336] | [RECLAIM: Can Agents Reproduce the Claims of Machine Learning Papers?](https://arxiv.org/abs/2609.28850) | RECLAIM是一个基于100篇NeurIPS 2025论文的可重建基准测试，通过预先定义复现目标、成功标准和GPU预算，并按作者发布资源分为运行、重训练、重新实现三个难度级别，用独立语言模型依据日志评分，结果显示最好的AI智能体也只能分别复现41%、27%和15%的论文结果。 |
| [^337] | ["As a Language Model...": Chat Template Switches LLM Self-Referential Voice and Activation Steering Reproduces It](https://arxiv.org/abs/2609.25021) | 本研究揭示聊天模板像一个开关，能够切换大语言模型在“免责声明式”与“体验式”两种自我指涉语气之间的表达，并通过在模型激活空间中发现并操控特定方向，成功再现了这一行为的增减调控。 |
| [^338] | [AffordanceWAM: Affordance-Aware Joint World-Action Modeling for Robot Manipulation](https://arxiv.org/abs/2609.22332) | AffordanceWAM提出了一种可供性感知的生成式世界动作模型，通过标量可供性和可供性热图在生成的未来世界中表示以物体为中心的时空可供性，为人类与机器人视频提供共享的交互目标，从而提升机器人操作的可泛化性。 |
| [^339] | [CIBuzzBench: A Benchmark for Cross-Lingual Understanding of Chinese Internet Buzzwords](https://arxiv.org/abs/2609.21722) | 本文提出了首个中文网络流行语中英跨语言理解基准CIBuzzBench（包含3,001个流行语），用于评估大语言模型将植根于中国文化的网络流行语知识跨语言迁移的能力，这一能力对内容安全同样至关重要。 |
| [^340] | [Sci-MMR: Benchmarking Multi-Step Evidence-Grounded Scientific Reasoning in Multimodal Agents](https://arxiv.org/abs/2609.11243) | Sci-MMR是基于结构化论证图构建的多步证据支撑科学推理基准，对八个前沿多模态模型的评估显示，答案准确率始终高于完整证据恢复能力，揭示了现有模型缺乏可追溯证据支撑的推理能力。 |
| [^341] | [Constructing and Evaluating Clinical Reasoning Trajectories for Medical Agent](https://arxiv.org/abs/2609.05090) | 提出MedTraj框架，将医疗AI智能体的推理轨迹作为核心评估对象，通过五维质量评分和受控错误注入方法系统性地构建、评估和优化临床推理质量。 |
| [^342] | [Learning from Hard Prompts: Difficulty-aware Advantage Amplification in Dynamic Sampling](https://arxiv.org/abs/2608.27982) | 论文通过理论分析揭示DAPO的动态采样会在困难提示上不对称地放大错误响应的优势、损害训练效率，并提出直接优势放大（DAA）方法，以难度感知的方式放大困难提示上正确响应的优势，从而提升训练效率。 |
| [^343] | [Thinking Beyond Videos: Unifying Video Reasoning and Deep Research for Open-World Video Agents](https://arxiv.org/abs/2608.23329) | VideoRover统一了视频推理与深度研究，通过迭代协调视频裁剪、多模态搜索和网页浏览，实现开放世界视频代理的主动感知与外部知识获取。 |
| [^344] | [Automatic bioinformatic software named entity recognition from literature](https://arxiv.org/abs/2608.19201) | 本文提出了SNAIL，一种混合命名实体识别框架，通过结合词汇和语义策略自动识别生物医学文献中的软件和数据库名称，解决了生物信息学资源目录不完整的问题。 |
| [^345] | [Beyond Suspicious Steps: Ontological Trust in Long-Horizon Agents](https://arxiv.org/abs/2608.17718) | 本文提出了一种名为“本体论信任”的新概念，用于监控长期任务智能体，通过分解角色、目标和证据三个维度，在线评估轨迹前缀与用户授权任务的一致性，以检测并干预潜在的漂移问题。 |
| [^346] | [From Synthesis to Removal: Physics-Grounded Reflection Simulation and Diffusion-Based Video Dereflection](https://arxiv.org/abs/2608.11562) | 本文提出了一个闭环框架，通过物理驱动的反射模拟生成成对视频数据，并引入首个基于扩散的视频去反射模型，以解决视频反射去除中数据缺乏和模型时间一致性问题。 |
| [^347] | [Putting Registers to Work: Task Registers for Token Pruning in Vision Transformers](https://arxiv.org/abs/2608.10989) | 该论文通过受控探测实验揭示了token剪枝策略在分类、分割和检测任务间的迁移差异，并提出任务自适应剪枝（TAP），为每个任务引入专属的任务寄存器且仅激活当前任务的寄存器，从而提升预训练视觉Transformer在多任务复用中的剪枝效果。 |
| [^348] | [TraceCAD: Trace-Guided Repair for Agentic CAD Generation](https://arxiv.org/abs/2608.03062) | TraceCAD通过将需求、建模步骤、失败证据与修复结果链接为持久轨迹状态并配合可复用的技能记忆，实现对LLM生成的CAD程序的高效诊断与局部化修复，显著减少几何退化并大幅降低智能体调用开销。 |
| [^349] | [BAP-SQL: Budget-Aware Planning for Agentic Text-to-SQL](https://arxiv.org/abs/2608.02876) | BAP-SQL将智能体式Text-to-SQL中的观察结果形成过程视为预算控制阶段，通过查询风险估计、SQL重写和独立运行时防护机制，在紧凑预算下提升任务成功率，同时显著减少token消耗。 |
| [^350] | [GraRe: Grasp Candidate Re-Ranking for Frozen 6-DoF Grasp Detectors](https://arxiv.org/abs/2608.00946) | 提出GraRe重排序方法，通过Transformer融合候选属性、壳层分层局部几何和物体上下文来估计抓取质量，在不修改冻结检测器参数的情况下显著改善6自由度抓取候选排序，在GraspNet-1Billion上平均AP最高提升13.56个点。 |
| [^351] | [DexMani: Human-Derived Manipulability Guidance for Dexterous Rotation](https://arxiv.org/abs/2608.00554) | 本文提出DexMani框架，将人类演示转化为以接触为条件的可操作性演化先验，用以引导强化学习，使具有不同运动学和接触约束的机器人手能够习得灵巧物体旋转技能。 |
| [^352] | [Sixteen models, fewer than two voices: measuring ensemble dispersion where no answer is uniquely correct](https://arxiv.org/abs/2608.00285) | 该论文针对无唯一正确答案的任务，提出“每模型异议贡献”指标来定位集成模型语义多样性的来源，并发现十六个语言模型的集成实际只产生不足两种不同的声音。 |
| [^353] | [Group-Reflective Self-Distillation for Agentic Reinforcement Learning](https://arxiv.org/abs/2607.28076) | 提出群组反思自蒸馏（GRSD）方法，通过让策略对同策略群组中成功与失败轨迹的自我反思进行对比，生成与能力对齐且能区分结果的指导信号，从而克服RLVR终端奖励监督粗糙稀疏的局限。 |
| [^354] | [PLATO: Pointer Learner for Agent and Task Openness](https://arxiv.org/abs/2607.25082) | PLATO提出基于指针网络的执行器结合集中式GNN评论家，在CTDE框架下通过多智能体PPO进行训练，能够直接在动态变化的任务集合上生成动作分布，同时处理多智能体强化学习中的智能体开放性与任务开放性两大挑战。 |
| [^355] | [EchoBridge: Long-Tail-Aware ECG-Echocardiography Text Alignment for Echocardiography-Derived Cardiac Findings](https://arxiv.org/abs/2607.24553) | EchoBridge通过互补共享-私有投影和自适应原型边界校准，实现了长尾感知的心电图与超声心动图文本对齐，从而能够从心电图中识别超声心动图衍生的心脏发现，尤其改善了对低患病率病症的检测。 |
| [^356] | [The Depth of Neural Plasticity: When Must Neural Networks Change What They Have Learned?](https://arxiv.org/abs/2607.22748) | 本文区分了神经网络的“计算可访问性”与“能力”，提出碰撞定理给出一般下界，在具体模型上推导出精确最小源偏移与加权循环证书判据，并通过 MNIST 实验证明访问相关先前计算可显著降低改变网络已学内容所需的最小代价。 |
| [^357] | [BrainNext: A General-Purpose Self-Supervised Foundation Model for Brain MRI Analysis](https://arxiv.org/abs/2607.17782) | BrainNext是一个通用自监督基础模型，通过将掩码自编码器预训练与原生三维双向xLSTM-UNet架构相结合，在60,529例多模态无标注脑部MRI检查上学习丰富的解剖学表示，并可经轻量级微调适配多种脑部MRI下游任务。 |
| [^358] | [ACPO: Asymmetric Credit Policy Optimization via Mode-Local Entropy Surrogate](https://arxiv.org/abs/2607.03126) | ACPO用top-token概率的补数替代全局熵作为模态局部代理，并通过不匹配路由与饱和校正实现非对称的token级信用分配，从而更精细地刻画各token在推理中的不同贡献。 |
| [^359] | [Purified OPSD: On-Policy Self-Distillation Without Losing How to Think](https://arxiv.org/abs/2607.02234) | 该论文通过新颖的监督信号分解诊断出OPSD在长思维链推理模型上失效的根源——教师监督被参考诱导的死记硬背成分所主导，并提出通过构建仅参考教师等两步方案纯化监督信号，从而在不损害模型反思性推理能力的前提下提升推理表现。 |
| [^360] | [PaRSEN: A Panel-Based Representation Learning Framework for EEG-Based Mild Cognitive Impairment Detection](https://arxiv.org/abs/2606.25434) | PaRSEN提出了一种可解释的面板化表征学习框架，将睡眠脑电图及人口学特征按预定义面板结构组织，并结合多项式扩展与FourierKAN分类，有效提升了轻度认知障碍的检测能力。 |
| [^361] | [Intent-Governed Tool Authorization for AI Agents](https://arxiv.org/abs/2606.22916) | 提出意图治理访问控制（IGAC），一种服务器端授权层，通过将用户请求转换为短时效意图证书、收窄工具清单并在执行前检查工具效果，解决AI智能体静态权限超出实际请求需求的过度授权问题。 |
| [^362] | [Order within Chaos: Capturing Intrinsic Energy Anomalies for AI-Manipulated Image Forgery Localization](https://arxiv.org/abs/2606.02178) | 本文提出FLAME框架，通过捕捉扩散过程固有的局部高频方差被抑制所形成的统计能量异常，并结合SAM的参数高效适配器实现AI篡改图像的精确像素级伪造定位，同时引入EditStream自动化流水线持续合成训练数据。 |
| [^363] | [Learning When Not to Act: Mitigating Tool Abuse in Agentic Reinforcement Learning](https://arxiv.org/abs/2606.02132) | 提出EAPO框架，通过难度感知的奖励塑形和置信度感知的token重加权，让智能体学会选择性使用工具，在缓解工具滥用的同时显著提升推理的准确率与效率权衡。 |
| [^364] | [XLGoBench: Detecting cross-lingual skill gaps with algorithmic tasks](https://arxiv.org/abs/2605.30788) | 提出了XLGoBench基准，利用可扩展、可量化且透明的合成算法任务检测大语言模型的跨语言能力差距，并通过大量实验揭示了多个最先进模型中持续存在的跨语言差距。 |
| [^365] | [From Fact Overwriting to Causal Editing: Knowledge Evolution via On-Policy Self-Distillation](https://arxiv.org/abs/2605.28303) | 该论文揭示了知识编辑中静态事实覆写范式引发的“认知失调”问题（零失真压力测试下自我反驳率高达95.6%），并提出两阶段因果编辑框架CODE，通过将更新植根于因果叙述并采用同策略自蒸馏，将冲突率降至6.6%。 |
| [^366] | [From Static Context to Calibrated Interactive RL: Mitigating Distribution Shift in Multi-turn Dialogue with Aligned Simulator](https://arxiv.org/abs/2605.26403) | 该论文从理论上揭示静态上下文强化学习和基于模拟器的交互式强化学习均受上下文分布偏移（包括策略引起的偏移和模拟器引起的偏移）的根本性限制，并提出校准交互式强化学习这一统一框架，通过对齐模拟器来缓解多轮对话中的分布偏移问题。 |
| [^367] | [TSFMAudit: Data Contamination Auditing in Forecasting Time Series Foundation Models](https://arxiv.org/abs/2605.26161) | 该论文提出TSFMAudit方法，通过短时微调探针的适配动态（即更快的损失下降伴随更小的骨干网络变动）来审计时间序列基础模型中的预训练数据污染问题。 |
| [^368] | [Qumus: Realization of An Embodied AI Quantum Material Experimentalist](https://arxiv.org/abs/2605.18407) | Qumus是首个具身化AI量子材料实验学家，作为嵌入机器人迷你实验室的多模态多智能体系统，可自主完成从假设生成、方案规划到实验执行、结果分析与报告的完整科学周期，用于二维材料与范德华纳米结构的制备及纳米加工。 |
| [^369] | [ProxyKV: Cross-Model Proxy Pruning for Efficient Long-Context LLM Inference](https://arxiv.org/abs/2605.16360) | ProxyKV提出跨模型代理剪枝框架，将KV缓存重要性评分异步卸载至轻量级同家族小模型代理，并通过HybridAxialMapper与多粒度混合损失实现跨模型对齐，从而兼顾低延迟与高精度，突破KV缓存内存墙限制、实现高效长上下文LLM推理。 |
| [^370] | [$\xi$-DPO: Direct Preference Optimization via Ratio Reward Margin](https://arxiv.org/abs/2605.10981) | 该论文深入分析了SimPO中超参数$\beta$和$\gamma$的作用机制，发现$\beta$主要用于过滤噪声样本且$\gamma$的语义与扩大奖励差距不对齐，并据此提出了通过比率奖励边际改进的$\xi$-DPO方法。 |
| [^371] | [STEPS: Selective On-Policy Self-Distillation for Reasoning](https://arxiv.org/abs/2605.10194) | STEPS通过选择性地控制自蒸馏的位置、方向与持续时间——对关键片段施加前向KL、对错误片段施加反向KL，并在短暂蒸馏后过渡到纯GRPO——在多个模型的数学推理强化学习训练中显著超越GRPO。 |
| [^372] | [A Qualitative Test-Risk Mechanism for Scaling Behavior in Normalized Residual Networks](https://arxiv.org/abs/2605.08297) | 本文提出了一个统一理论框架，将归一化残差网络深度扩展带来的缩放行为分解为表示增益、优化增益和泛化迁移，并证明了在零初始化一阶下降条件下扩展后的模型能以高概率获得严格更优的测试风险。 |
| [^373] | [Continuous Latent Diffusion Language Model](https://arxiv.org/abs/2605.06548) | 提出Cola DLM，一种分层潜在扩散语言模型，通过文本VAE、块因果DiT与条件解码，在连续潜在空间中执行潜在先验传输而非词元级重建，将全局语义组织与局部文本实现解耦，同时兼顾生成效率、可扩展表示学习和全局语义建模。 |
| [^374] | [Model Merging: Foundations and Algorithms](https://arxiv.org/abs/2605.01580) | 本论文提出模型合并作为深度学习的替代范式，直接在权重空间合并独立训练的神经网络而无需优化或原始训练数据，并引入了基于Frank-Wolfe优化的循环一致合并算法C²M³，可将多个网络对齐至无参考的共享参数空间。 |
| [^375] | [Fusion and Alignment Enhancement with Large Language Models for Tail-item Sequential Recommendation](https://arxiv.org/abs/2604.03688) | 本文提出了一种融合与对齐增强框架，利用大语言模型有效融合协同信号与语义知识，并解决ID嵌入空间与大语言模型嵌入空间的结构不一致问题，从而提升尾部物品序列推荐的准确性。 |
| [^376] | [PaperRecon: Characterizing Scientific Writing Capabilities of AI Agents through Paper Reconstruction](https://arxiv.org/abs/2604.01128) | PaperRecon提出了一种新颖的论文重构评估框架，通过让AI智能体依据已有论文的结构化概要重构完整论文并与原文对比，从内容覆盖度和幻觉两个维度全面刻画智能体的科学写作能力。 |
| [^377] | [Spectral Compact Training: Memory-Efficient Training via Permanent Truncated SVD and Stiefel QR Retraction, with Negative Results on Pretrained Models](https://arxiv.org/abs/2604.00733) | 谱紧凑训练（SCT）通过将权重矩阵永久存储为截断SVD因子并在Stiefel流形上做QR回缩，实现了极致的内存效率（每层MLP内存减少199倍，可在16GB设备上运行70B规模模型的训练步骤），但负面结果表明该方法无法有效微调预训练模型。 |
| [^378] | [Advancing Artificial Neuron Dynamics in Circuit-inspired High-order Neural Networks](https://arxiv.org/abs/2603.23977) | 该论文提出电路启发的高阶神经网络（CHONN），通过在计算模块内级联遵循基尔霍夫电路定律的神经元 compartments，建立了级联深度与动力学阶数之间的数学关系，使高阶动力学能够独立于网络深度构建，并证明级联结构在精度与效率上均优于并行结构。 |
| [^379] | [Shaping AI Explanations to Expert Perspectives for Scientific Discovery](https://arxiv.org/abs/2603.21846) | 该论文提出了一个基于强化学习的框架，根据专家的结构化认知视角生成条件化AI解释，使科学知识图谱上的解释（如药物再利用和药物-靶点相互作用预测）更符合不同专家的判断偏好。 |
| [^380] | [AutoMOOSE: An Agentic AI for Autonomous Phase-Field Simulation](https://arxiv.org/abs/2603.20986) | AutoMOOSE是一个开源多智能体AI框架，仅需一条自然语言提示即可通过六个专门智能体（架构师、输入编写器、运行器、审查者、可视化、怀疑者）自主完成相场模拟从构建、执行、分析到对抗性验证的全生命周期，并在晶粒长大与失稳分解两个物理领域验证了其可靠性。 |
| [^381] | [The Trace Is the State: Exact Credit Assignment for LLM Agent Teams](https://arxiv.org/abs/2603.06859) | 提出C3方法，通过在决策点替换单条消息并继续运行至最终奖励来执行反事实，从而为LLM智能体团队实现无偏且精确的信用分配，其估计方差与智能体数量无关。 |
| [^382] | [Continuous Telemonitoring of Heart Failure using Personalised Speech Dynamics](https://arxiv.org/abs/2602.19674) | 该论文提出纵向患者内追踪方案（LIPT）与个性化序列编码器（PSE），利用个体历史语音数据捕捉症状变化轨迹以实现心力衰竭的持续远程监测，其准确率普遍优于传统横断面分类模型。 |
| [^383] | [Flow Actor-Critic for Offline Reinforcement Learning](https://arxiv.org/abs/2602.18015) | 该论文提出Flow Actor-Critic方法，通过将流模型同时用于actor设计和基于流式行为代理模型的critic正则化，在D4RL和OGBench等基准上实现了离线强化学习新的最优性能。 |
| [^384] | [AgentNoiseBench: Benchmarking Robustness of Tool-Using LLM Agents Under Noisy Condition](https://arxiv.org/abs/2602.11348) | 该论文提出AgentNoiseBench，通过自动化流水线将用户噪声与工具噪声两类可控噪声注入现有智能体基准，系统评估工具使用型LLM智能体在噪声环境下的鲁棒性。 |
| [^385] | [Improve Large Language Model Systems with User Logs](https://arxiv.org/abs/2602.06470) | 提出了UNO统一框架，通过将非结构化、嘈杂的用户日志提炼为有用信号并解决离策略优化问题，实现大语言模型系统在真实部署环境中的持续改进。 |
| [^386] | [From Myopic to Foresighted: Long-Horizon Planning in LLM Agents](https://arxiv.org/abs/2601.22311) | 该论文揭示了LLM智能体短视逐步推理导致长时程规划失败的根源，并提出FLARE方法，通过显式前瞻、反向价值传播和有限承诺机制实现未来感知的长时程规划。 |
| [^387] | [From Accuracy to Impact: The Impact-Driven AI Framework (IDAIF) for Aligning Engineering Architecture with Theory of Change](https://arxiv.org/abs/2512.08449) | 本文提出影响力驱动AI框架（IDAIF），将变革理论的五要素结果链映射到AI系统的五个架构层并辅以保障层，使工程架构设计从单纯追求准确率转向对齐实际影响力目标。 |
| [^388] | [Stabilizing Off-Policy Training for Long-Horizon LLM Agent via Turn-Level Importance Sampling and Clipping-Triggered Normalization](https://arxiv.org/abs/2511.20718) | 该论文提出SORL方法，通过轮次级重要性采样与截断触发的归一化机制，使策略优化与多轮交互结构对齐并抑制不可靠的离策略梯度更新，从而稳定长时程LLM智能体的离策略强化学习训练，防止性能崩溃。 |
| [^389] | [AgentSUMO: An Agentic Framework for Interactive Simulation Scenario Generation in SUMO via Large Language Models](https://arxiv.org/abs/2511.06804) | AgentSUMO是一个开源智能体框架，通过交互式规划协议（IPP）与模型上下文协议（MCP），让用户能以自然语言对话和地图交互的方式将SUMO交通仿真转化为完整的决策支持工作流。 |
| [^390] | [Networks of Causal Abstractions: A Sheaf-theoretic Framework](https://arxiv.org/abs/2509.25236) | 提出了因果抽象网络（CAN）这一层论框架，将网络上异构智能体的局部混合因果模型及其因果知识通过构造性线性因果抽象映射相联系，把信号处理从向量值测量扩展到编码因果机制知识的分布信号。 |
| [^391] | [MMGraphRAG: When Words and Pictures Share a Node](https://arxiv.org/abs/2507.20804) | MMGraphRAG通过让文字与图像在多模态知识图谱中共享同一实体节点，将视觉实体及描述融入文本检索，使DocBench学术问答准确率从52.5%大幅提升至75.3%。 |
| [^392] | [Deep Learning-Based Breast Cancer Detection in Mammography: A Multi-Center Validation Study in Thai Population](https://arxiv.org/abs/2506.03177) | 本研究开发了一种基于改进EfficientNetV2-S架构与增强注意力机制的深度学习系统，用于乳腺X线摄影乳腺癌检测，并通过泰国人群的多中心数据集验证了其检测性能与跨医院泛化能力。 |
| [^393] | [Do not Abstain! Identify and Solve the Uncertainty](https://arxiv.org/abs/2506.00780) | 提出ConfuseBench基准，系统评估并提升LLMs识别和解决文档稀缺、能力有限与查询歧义三类不确定性的能力，推动模型不再简单回避作答，而是主动定位并化解不确定性。 |
| [^394] | [Attention Mechanisms Perspective: Exploring LLM Processing of Graph-Structured Data](https://arxiv.org/abs/2505.02130) | 本研究从注意力机制视角实证探索了大语言模型处理图结构数据的方式，揭示了LLM对图数据施加注意力的独特现象，并据此提出改进LLM图数据建模的见解。 |
| [^395] | [The MASK Benchmark: Disentangling Honesty From Accuracy in AI Systems](https://arxiv.org/abs/2503.03750) | 该论文提出了MASK基准，通过一个大规模人工精选的真实数据集直接测量模型“主动撒谎”的行为，首次实现了将AI系统的诚实性与准确性真正解耦。 |
| [^396] | [A Periodic Bayesian Flow for Material Generation](https://arxiv.org/abs/2502.02016) | 提出了CrysBFN，一种基于周期性贝叶斯流的新型晶体生成方法，其通过非单调的熵动力学将贝叶斯流网络扩展到非欧几里得流形上的晶体结构建模。 |
| [^397] | [Conservation-informed Graph Learning for Spatiotemporal Dynamics Prediction](https://arxiv.org/abs/2412.20962) | 本文提出守恒信息图神经网络（CiGNN），通过对称性将广义守恒定律嵌入多尺度图网络并结合潜在时间推进策略，实现了有限数据下可解释的时空动力学预测。 |
| [^398] | [Multimodal Audio-based Disease Prediction with Transformer-based Hierarchical Fusion Network](https://arxiv.org/abs/2410.09289) | 提出了一种基于Transformer的分层融合网络，通过同时进行模态内和模态间的分层融合，充分利用多模态音频数据的互补特性，从而提升音频疾病预测的诊断性能。 |
| [^399] | [Combinatorial Q-Learning for Dou Di Zhu](https://arxiv.org/abs/1901.08925) | 本文提出组合Q学习（CQL）方法，通过两阶段网络缩减动作空间并结合顺序不变的max池化操作提取基本动作间关系，有效解决了斗地主中巨大组合动作空间的挑战，其性能优于朴素Q学习和A3C等基线算法。 |
| [^400] | [Perfect Alignment May be Poisonous to Graph Contrastive Learning.](http://arxiv.org/abs/2310.03977) | 本研究探讨了图形对比学习中增强方法和下游性能的关系，并发现图形对比学习主要通过分离不同类别的节点来为下游任务做出贡献。 |
| [^401] | [Constraint-Conditioned Policy Optimization for Versatile Safe Reinforcement Learning.](http://arxiv.org/abs/2310.03718) | 这个论文提出了一种约束条件下的策略优化框架，用于训练多功能安全强化学习智能体。通过引入多功能值估计和有条件的变分推理模块，该框架在训练效率和零-shot适应能力方面表现优于基准方法。 |

# 详细

[^1]: WorldShop：面向交互式世界模型的免训练场景编辑

    WorldShop: Training-Free Scene Editing for Interactive World Models

    [https://arxiv.org/abs/2612.41455](https://arxiv.org/abs/2612.41455)

    WorldShop是一个免训练框架，通过将世界模型的上下文记忆作为编辑接口，实现对交互式探索过程中已生成内容的持久性修改。

    

    自回归世界模型能够将单张参考图像转化为可探索的环境，随着用户导航逐步生成未见过的内容。然而，尽管这些模型允许用户控制世界的探索方式，对已经生成的内容进行修改仍然具有挑战性。现有方法要么需要专门的训练，要么依赖会中断交互式生成的离线编辑流水线。我们提出了WorldShop，这是一个免训练的in-rollout世界编辑框架，能够在持续探索过程中对先前生成的内容进行持久性修改。我们的核心洞察是将模型的上下文记忆视为编辑接口。WorldShop将重叠的记忆观测投影到统一的全景图中，应用请求的编辑，并将更改同步到存储的潜在历史中。更新后的记忆随后通过模型现有的自回归机制引导后续内容生成。

    arXiv:2612.41455v1 Announce Type: cross  Abstract: Autoregressive world models turn a single reference image into an explorable environment, generating unseen content chunk by chunk as the user navigates. However, while these models allow users to control how a world is explored, revising content that has already been generated remains challenging. Existing approaches either require specialized training or rely on offline editing pipelines that disrupt interactive generation. We introduce WorldShop, a training-free framework for in-rollout world editing, enabling persistent modifications to previously generated content during ongoing exploration. Our key insight is to treat the model's context memory as the editing interface. WorldShop projects overlapping memory observations into a unified panorama, applies the requested edit, and synchronizes the changes across the stored latent history. The updated memory then guides subsequent generations through the model's existing autoregressive
    
[^2]: 在受控比较中，WAM 在大多数任务上胜过 VLA

    WAM Beats VLA on Most Tasks in a Controlled Comparison

    [https://arxiv.org/abs/2612.41454](https://arxiv.org/abs/2612.41454)

    本文通过控制骨干网络规模、动作专家设计和训练数据的严格对比实验，证明世界动作模型（W-WAM）在大多数机器人操作任务上优于视觉-语言-动作模型（Q-VLA）。

    

    视觉-语言-动作模型（VLA）与世界动作模型（WAM）之间的比较通常混淆了预训练骨干网络、动作专家和训练数据方面的差异。我们提出了一项受控比较，构建在两个规模相当的预训练骨干网络之上：Qwen3-VL-8B，以及带有冻结的 5.7B UMT5-XXL 文本编码器的 Wan2.2-TI2V-5B。我们为每个骨干网络搭配一个独立训练的、设计完全相同的 638M 参数流匹配动作专家，并在相同的机器人演示数据和训练计划下训练由此得到的策略 Q-VLA 和 W-WAM。遵循 Fast-WAM，W-WAM 仅在训练期间预测未来帧，因此两种策略在推理时都直接从当前观测生成动作。W-WAM 在大多数任务上胜过 Q-VLA：在涵盖 LIBERO、RoboTwin 和 RoboCasa 的 114 个任务中赢得 62 个，其中 20 个打平，并在所有三个基准上取得更高的整体成功率。在扰动条件下，它在 LIBERO- 的 40 个任务中赢得了 29 个。

    arXiv:2612.41454v1 Announce Type: cross  Abstract: Comparisons between vision-language-action models (VLAs) and world action models (WAMs) usually conflate differences in pretrained backbones, action experts, and training data. We present a controlled comparison built on two pretrained backbones of comparable scale: Qwen3-VL-8B, and Wan2.2-TI2V-5B with its frozen 5.7B UMT5-XXL text encoder. We pair each backbone with an independently trained 638M-parameter flow-matching action expert of identical design, and train the resulting policies, Q-VLA and W-WAM, on the same robot demonstrations and training schedules. Following Fast-WAM, W-WAM predicts future frames only during training, so both policies generate actions directly from the current observation at inference. W-WAM beats Q-VLA on most tasks: it wins 62 of 114 tasks across LIBERO, RoboTwin, and RoboCasa, with 20 ties, and achieves higher overall success on all three benchmarks. Under perturbations, it wins 29 of 40 tasks on LIBERO-
    
[^3]: 强语言中心的因果世界模型

    Strongly Language-Centric Causal World Models

    [https://arxiv.org/abs/2612.41447](https://arxiv.org/abs/2612.41447)

    该论文提出一种强语言中心的因果世界模型，让语言模型每隔几帧生成细粒度的稠密状态描述来主导因果建模，流匹配视频生成器仅作为渲染器补充文本未涵盖的内容，两者通过共享注意力与联合训练实现深度融合。

    

    世界模型在给定动作、指令或目标的情况下预测场景如何演化。这种演化的很大一部分都可以在文本中得到有效建模，然而当今的视频世界模型大多仅将语言用作浅层的提示词，或每个视频片段只写一次的计划。我们从两个维度定义语言中心性：语言粒度，以每帧的文本标记数量和文本更新频率来衡量；以及语言融合度，即语言模型与视频生成器协同工作的紧密程度。我们认为，对于世界模型处理因果关系而言，语言是比像素更有效的方式，因此我们在两个维度上都推进语言中心性：每隔几帧，由语言模型生成下一个稠密状态——一种尽可能捕获更多信息的细粒度描述——而流匹配视频生成器仅充当渲染器，负责呈现文本未涵盖的内容。两者在交错的（文本-视频）历史序列上共享注意力并进行联合训练，从而缩小……（原文摘要在此处截断）

    arXiv:2612.41447v1 Announce Type: cross  Abstract: World models predict how a scene progresses given actions, instructions, or goals. Much of this progression can be effectively modeled in text, yet today's video world models mostly use language as a shallow prompt or a plan written once per clip. We define language centricity along two dimensions: language granularity, measured by text tokens per frame and text update frequency, and language integration, how closely the language model and video generator work together. Arguing that language is a more effective way than pixels for a world model to handle cause and effect, we push language centricity along both dimensions: every few frames, a language model generates the next dense state, a fine-grained description that tries to capture as much as possible, and a flow-matching video generator acts only as a renderer for whatever the text leaves out. The two share attention over the interleaved history and are trained jointly, narrowing 
    
[^4]: RUA-R1：面向机器人使用智能体的跨异构模拟器强化学习扩展

    RUA-R1: Scaling Reinforcement Learning across Heterogeneous Simulators for Robot-Use Agents

    [https://arxiv.org/abs/2612.41437](https://arxiv.org/abs/2612.41437)

    该论文提出RUA-R1，一个仅通过在线强化学习在七个模拟器、五个物理引擎、十种机器人本体和13,890个场景上训练的通用机器人使用智能体，并配套RUA-Harness、RUA-Infra和DAGPO三项技术来支持跨异构模拟器的大规模训练与泛化能力提升。

    

    机器人使用智能体（RUAs）的最新进展表明，视觉-语言模型可以通过在线强化学习（RL）学习操作技能，而无需昂贵的教师示范。然而，在单一模拟器内扩展任务时仍共享同一个物理模型；跨模拟器训练会引入外观、动力学和机器人本体方面的差异，这虽然使探索和训练变得复杂，但可以提升泛化能力。我们提出了RUA-R1，这是一个通用型RUA，仅通过在线强化学习从Qwen3.8-27B训练而来，涵盖13,890个场景，横跨七个模拟器、五个物理引擎和十种机器人本体。为支持这一规模的学习，RUA-Harness通过3D几何感知、动作分块（action chunking）和共享坐标框架实现跨本体探索；RUA-Infra在回合时长存在20倍偏差的情况下实现了异步采样的平衡；DAGPO（解耦异步组策略优化，Decoupled Asynchronous Group Policy Optimization）将异步优化与渐进式的（摘要在此处截断）

    arXiv:2612.41437v1 Announce Type: cross  Abstract: Recent advances in robot-use agents (RUAs) show that vision-language models can learn manipulation via online reinforcement learning (RL) without costly teacher demonstrations. Yet scaling tasks within a single simulator still shares one physical model; training across simulators introduces variations in appearance, dynamics, and embodiment that complicate exploration and training, but can improve generalization. We introduce RUA-R1, a generalist RUA trained from Qwen3.8-27B via online RL alone across 13,890 scenarios spanning seven simulators, five physics engines, and ten robot embodiments. To support learning at this scale, RUA-Harness enables cross-embodiment exploration through 3D geometric perception, action chunking, and a shared coordinate frame; RUA-Infra balances asynchronous rollouts despite a 20x episode-duration skew; and DAGPO (Decoupled Asynchronous Group Policy Optimization) pairs asynchronous optimization with a progre
    
[^5]: Ramulus：一个从最初想法到问题终结的持续研究多智能体系统

    Ramulus: A Multi-Agent System for Sustained Research, from First Idea to Closure

    [https://arxiv.org/abs/2612.41435](https://arxiv.org/abs/2612.41435)

    Ramulus 通过普通程序维护的断言树让研究在多个智能体与多次战役间持续接力，成功解决了悬置近四十年的平面 Delaunay 三角剖分最大拉伸因子问题，证明其精确值为 1.5934986...。

    

    困难的研究问题往往需要长期攻关。一个问题被提出后，部分结果在多年间不断累积，直到问题被彻底解决，这条研究线才算结束。基于大语言模型的智能体现在已能证明研究级别的定理，但单个智能体只能覆盖这样一条研究线的短暂片段：它的判断力会在长时间会话中逐渐退化，其工作也会随会话结束而终止。我们在此提出 Ramulus，一个面向持续研究的多智能体系统。Ramulus 将每条研究线保存在一棵由普通程序维护的断言树中，使研究能够从一个智能体延续到下一个智能体，从一个研究战役延续到下一个战役。Ramulus 确定了平面 Delaunay 三角剖分的最大拉伸因子，这是一个悬置近四十年的问题，此前已知最好的界为下界 1.5932 和上界 1.5949。Ramulus 以两种不同的方法证明了该值恰好为 1.5934986...，其中第一个证明耗时两个研究战役（原文摘要在此处截断）。

    arXiv:2612.41435v1 Announce Type: new  Abstract: Hard research problems are solved over the long term. A question is posed, partial results accumulate over years, and the line of research ends only when the question is closed. Agents built on large language models can now prove research-level theorems, but one agent covers only a short part of such a line: its judgment degrades over a long session, and its work ends with the session. Here we present Ramulus, a multi-agent system for sustained research. Ramulus keeps each line of research in a tree of claims that an ordinary program maintains, so the research continues from one agent to the next and from one campaign to the next. Ramulus determined the worst-case stretch factor of planar Delaunay triangulations, a problem that had been open for nearly four decades. The best known bounds were 1.5932 from below and 1.5949 from above. Ramulus proved in two different ways that the value is exactly 1.5934986... The first proof took two campa
    
[^6]: 循环权重空间编程：用于长程算法推理的LLM编写式Transformer

    Looped Weight-Space Programming: LLM-Written Transformers for Long Algorithmic Reasoning

    [https://arxiv.org/abs/2612.41432](https://arxiv.org/abs/2612.41432)

    该研究提出“循环权重空间编程”方法，让LLM将算法单步逻辑直接写入Transformer模块权重并通过循环重复执行，使仅20K权重的模型在Maze-Hard上达到100%解决率（而梯度下降训练为0%），可泛化至十万乘十万规模的迷宫，并在九个基准上以每个仅需1至37美元token的成本实现100%准确率。

    

    大型语言模型（LLM）解释算法的能力远强于它们自己在文本中执行算法的能力。因此，我们不再让LLM直接执行算法，而是让它将算法的单个步骤写入一个模块的权重中，然后由一个循环Transformer根据输入需要重复执行该模块任意次数。我们将这种方法称为循环权重空间编程。在Maze-Hard基准上，一个仅有20K权重的编写式Transformer可以解决100%的测试迷宫，而在相同架构上使用梯度下降训练只能解决0%。即使使用宽度扩大16倍的变体，并用超过最强训练基线的计算量进行训练，其解决率仍为0%。由于循环重复的是单个确定性步骤，编写出的权重能够泛化到远超其验证规模的迷宫，最大可达100,000 × 100,000的迷宫。同样的方法还成功推广到另外八个基准测试，编写的Transformer只需1到37美元的token成本即可达到100%的准确率。

    arXiv:2612.41432v1 Announce Type: cross  Abstract: Large language models (LLMs) can explain an algorithm far better than they can execute it themselves in text. Instead, we ask the LLM to write a single step of the algorithm into the weights of a block, and a looped transformer repeats the block as many times as the input needs. We call this looped weight-space programming. On Maze-Hard, a written transformer with 20K weights solves 100% of the test mazes, yet gradient descent on the same architecture solves 0%. Even with a 16x wider variant, trained with more computation than the strongest trained baselines, it still solves 0%. Because the loop repeats a single deterministic step, the written weights generalize far beyond the sizes they were checked on, up to a 100,000 x 100,000 maze. The same recipe carries to eight more benchmarks, where the written transformers reach 100% for only 1 to 37 US dollars in tokens each. We hope this work will encourage the use of written transformers as
    
[^7]: MO-GEPA：反思式文本演化中的帕累托感知多目标搜索

    MO-GEPA: Pareto-Aware Multi-Objective Search in Reflective Text Evolution

    [https://arxiv.org/abs/2612.41428](https://arxiv.org/abs/2612.41428)

    MO-GEPA通过帕累托感知的候选选择和多样性感知存档扩展了GEPA，实现了在反思式提示词优化中同时优化任务准确率与推理成本等竞争目标，其全部三个变体在多项任务和模型上均超越了MO-CAPO。

    

    大型语言模型对提示词设计高度敏感，这推动了自动化提示词优化的反思式优化方法的发展。近期的方法（如GEPA）使用自然语言反思来诊断失败并提出提示词变异。然而，实际优化往往涉及相互竞争的目标，例如在最大化任务准确率的同时最小化推理成本。我们提出了多目标GEPA（MO-GEPA），它通过帕累托感知的候选选择和多样性感知的存档来扩展GEPA基于帕累托的优化，以发现并保留不同的准确率-成本权衡方案。与依赖基于模板的交叉和改写的成本感知方法（如MO-CAPO）不同，MO-GEPA通过对执行反馈的反思来生成变异。在三个任务和两个开源权重模型上的评估表明，所有三种MO-GEPA变体都比MO-CAPO取得了更优的噪声R2（nR2）以及乐观和悲观超体积指标。

    arXiv:2612.41428v1 Announce Type: new  Abstract: Large language models are highly sensitive to prompt design, motivating reflective optimization methods that automate prompt refinement. Recent approaches such as GEPA use natural-language reflection to diagnose failures and propose prompt mutations. However, practical optimization often involves competing objectives, such as maximizing task accuracy while minimizing inference cost. We propose Multi-Objective GEPA (MO-GEPA), which extends GEPA's Pareto-based optimization with Pareto-aware candidate selection and a diversity-aware archive to discover and retain distinct accuracy--cost trade-offs. Unlike cost-aware methods such as MO-CAPO, which rely on template-based crossover and rephrasing, MO-GEPA generates mutations through reflection on execution feedback. Evaluations across three tasks and two open-weight models show that all three MO-GEPA variants achieve better noisy R2 (nR2) and optimistic and pessimistic hypervolume than MO-CAPO
    
[^8]: 医学认知的边缘：面向异常病例的预测与洞见生成基准测试

    At the Edge of Medical Understanding: Benchmark for Prediction and Insight Generation on Anomalous Cases

    [https://arxiv.org/abs/2612.41423](https://arxiv.org/abs/2612.41423)

    该论文构建了EdgeCase-EHR知识库与Case2EHR转换流程，将医学病例报告转化为真实的单次住院电子健康记录，并提出“洞见生成”新任务，用于评估15个大语言模型在异常病例结果预测与自主发现异常洞见方面的能力。

    

    每年，医生们发表数千份病例报告，记录那些拓展了当前对疾病、诊断与治疗理解的临床异常现象。这些由医学界精心整理的关于非典型患者的信号，可用于提升AI系统检测异常病例、预测严重后果以及生成洞见的能力。我们构建了EdgeCase-EHR——一个将病例报告重新表述为真实单次住院电子健康记录（EHR）笔记的知识库，并将其与治疗结果及作者洞见相关联。由于回顾性报告混杂了多次就诊信息与事后认知，我们开发了Case2EHR——一个包含经验证修正的转换流程，以限制时间信息泄露和错误归因。我们提出了“洞见生成”这一单病例发现任务，测试大语言模型在仅获得一份住院记录且没有任何提示的情况下，能否识别异常之处并阐述其意义、假设和研究问题。我们在入院时的结果预测以及……方面对15个大语言模型进行了评估。

    arXiv:2612.41423v1 Announce Type: cross  Abstract: Every year, physicians publish thousands of case reports documenting clinical anomalies that extend current understandings of disease, diagnosis, and therapy. These community-curated signals about atypical patients could be used to improve AI systems' ability to detect unusual cases, anticipate severe outcomes, and generate insights. We build EdgeCase-EHR, a knowledge base of case reports reformulated into realistic single-hospitalization electronic health record notes linked to outcomes and authors' insights. Because retrospective reports mix visits and hindsight, we develop Case2EHR, a pipeline with verified corrections to limit temporal leakage and misattribution. We introduce insight generation, a single-case discovery task testing whether LLMs, given only one hospital record and no cues, identify what is unusual and state implications, hypotheses, and research questions. We evaluate 15 LLMs on admission-time outcome prediction and
    
[^9]: 有限群没有非平凡的周期自同构塔

    Finite Groups have no Nontrivial Periodic Automorphism Towers

    [https://arxiv.org/abs/2612.41408](https://arxiv.org/abs/2612.41408)

    本文证明有限群的自同构塔一旦出现周期性就必然恒定不变，从而否定地回答了 Simon Thomas 的一个问题，其证明核心是关于有限 p-群的两个新不等式。

    

    我们证明，在同构意义下，有限群 $G$ 的自同构塔 $\mathrm{Aut}^n(G)$ 不可能是周期的，除非它是恒定不变的。这否定地回答了 Simon Thomas 的一个问题。换句话说，如果对于某个 $n\ge 1$，$n$ 次迭代自同构群 $\mathrm{Aut}^n(G)$ 同构于 $G$，那么实际上已经有 $\mathrm{Aut}(G)\cong G$。证明的核心是关于有限 $p$-群的一对不等式，它们可能具有独立的学术价值。首先，初等交换秩从不下降：对每个有限非交换 $p$-群 $P$，有 $a(P)\le a(\mathrm{Aut}\,P)$。其次，当 $\mathrm{Aut}\,P$ 是 $p$-群且秩不增长时，一个衡量 $P$ 距离拥有最大阶正规初等交换子群有多远的自然度量会严格递减，除非它已经为零。在周期塔中这两个量都是常数，剩下的只需对具有最大阶正规初等交换子群的 $p$-群进行简短分析。

    arXiv:2612.41408v1 Announce Type: cross  Abstract: We show that, up to isomorphism, the automorphism tower $\mathrm{Aut}^n(G)$ of a finite group $G$ cannot be periodic unless it is constant. This answers a question of Simon Thomas in the negative. In other words, if the $n$-fold iterated automorphism group $\mathrm{Aut}^n(G)$ is isomorphic to $G$ for some $n\ge 1$, then already $\mathrm{Aut}(G)\cong G$. The core of the proof is a pair of inequalities for finite $p$-groups that may be of separate interest. First, the elementary abelian rank never drops: $a(P)\le a(\mathrm{Aut}\,P)$ for every finite nonabelian $p$-group $P$. Second, when $\mathrm{Aut}\,P$ is a $p$-group and the rank does not grow, a natural measure of how far $P$ is from having a normal elementary abelian subgroup of largest order strictly decreases, unless it is already zero. In a periodic tower both quantities are constant, and what remains is a short analysis of $p$-groups with a normal elementary abelian subgroup of 
    
[^10]: 末位记忆：面向编码代理的具有有界净损失的存储记录

    Memory in the Last Place: Stored Records for Coding Agents with a Bounded Net Loss

    [https://arxiv.org/abs/2612.41406](https://arxiv.org/abs/2612.41406)

    本文提出一种带预付损失账户的“末位记忆”规则：仅在 LLM 所有尝试失败后才于干净上下文中引入一条历史记录进行最后一次尝试，并通过共享预算账户保证净损失有界，实验显示其相比单纯重试每例失败净增 0.461 个成功解决的函数。

    

    大语言模型（LLM）编码代理将先前问题的记录作为记忆进行检索。然而，一条不合适的记录可能使代理无法完成其原本可以独立解决的任务。对于带记忆的代理，已知的保证仅存在于期望意义或高概率意义下，而非在每一次运行中都成立。本研究提出了一种带有预付损失账户的“末位记忆”规则。LLM 首先在没有记忆的情况下工作；只有当其所有尝试都未通过测试时，才会将一条记录置于干净的上下文中进行最后一次尝试，且仅在该次尝试通过时才保留该记录。所有最后一次尝试共享一个账户，其预算覆盖每次尝试的成本与最坏情况下的损害，直到由人工或隐藏测试对其进行评估。该规则在 Qwen3.5-4B 和 Qwen2.5-1.5B 的输出上进行了离线评估，涵盖 274 个有缺陷的 MBPP+ 函数和 108 个 HumanEvalFix 函数。为了测试在 MBPP+ 上的收益，研究者向较大的 LLM 提供了包含修复方案的构造记录。相对于再进行一次重试，最后一次尝试每个失败案例净增加 0.461 个成功解决的函数（95% 置信区间 0……（原文摘要在此处截断）

    arXiv:2612.41406v1 Announce Type: new  Abstract: Large language model (LLM) coding agents retrieve records of earlier issues as memory. An unsuitable record can make an agent fail tasks it would solve alone. For agents with memory, known guarantees hold in expectation or with high probability, not in every run. In this study, a last-place memory rule with a prepaid loss account is developed. The LLM first works without memory. Only when all its attempts fail the tests is one record placed in a clean context for a last attempt, kept only if it passes. Last attempts share an account, whose budget covers the cost and worst-case harm of each until a person or hidden tests assess it. The rule was evaluated offline on outputs of Qwen3.5-4B and Qwen2.5-1.5B for 274 faulty MBPP+ and 108 HumanEvalFix functions. To test the gain on MBPP+, the larger LLM was given constructed records with the repair. Over another retry, the last attempt gained a net 0.461 solved functions per failed one (95% CI 0
    
[^11]: 跨载体组合攻击：可插拔大语言模型智能体框架中的新型攻击面

    Cross-Carrier Composition Attacks: A Novel Attack Surface in Pluggable LLM Agent Harnesses

    [https://arxiv.org/abs/2612.41397](https://arxiv.org/abs/2612.41397)

    该论文揭示了可插拔LLM智能体框架中的新型攻击面“跨载体组合攻击”——来自不同载体的两个组件单独使用均无违规，但组合使用时可突破安全边界，并提出自动化红队测试框架CrossCraft来系统性地构造此类攻击。

    

    可插拔的大语言模型（LLM）智能体框架通过来自不同载体的第三方组件扩展其能力，这些载体包括技能、记忆和MCP工具。先前的工作已针对此类组件提出了防御方案，但大多数仅适用于单一载体。在本文中，我们揭示了跨载体组合攻击——一种新型威胁类别：来自不同载体的两个被篡改的组件各自能通过自身的安全审查，单独使用时不构成任何违规，但在同一任务中组合使用时却会突破安全边界。为了系统地研究这一攻击面，我们明确了威胁模型，并构建了CrossCraft——一个自动化红队测试框架。CrossCraft将目标违规行为分解为互补的部分，并将其嵌入到来自两个不同载体的现有组件中。此外，它还维护一个生成记忆，累积验证反馈以指导后续攻击尝试。在所有三种载体配对组合中，CrossCraft构建的攻击（摘要在此处截断）

    arXiv:2612.41397v1 Announce Type: cross  Abstract: A pluggable LLM agent harness extends its capabilities with third-party components from different carriers, namely skills, memory, and MCP tools. Prior work has proposed defenses for such components, but most apply to a single carrier. In this paper, we reveal cross-carrier composition attacks, a new class of threats in which two modified components from different carriers each pass their own security review and cause no violation individually, yet violate a security boundary when used together in a single task. To study this attack surface systematically, we specify the threat model and build CrossCraft, an automated red-teaming framework. CrossCraft decomposes a target violation into complementary parts and embeds them in existing components from two different carriers. It further maintains a generation memory that accumulates validation feedback to guide later attempts. Across all three carrier pairings, the attacks constructed by C
    
[^12]: Waterproof River：Waterproof 的 AI 导师

    Waterproof River: An AI Tutor for Waterproof

    [https://arxiv.org/abs/2612.41392](https://arxiv.org/abs/2612.41392)

    Waterproof River 是一个基于大语言模型的 AI 导师，为使用受控自然语言撰写数学证明的教育软件 Waterproof 提供语法辅助、提示、证明翻译和讲义问答等支持功能。

    

    我们介绍 Waterproof River：一个基于大语言模型（LLM）的导师系统，用于增强教育软件 Waterproof。在 Waterproof 中，学生可以使用受控自然语言撰写证明。Waterproof River 为这种形式的证明写作提供额外支持。我们概述了它的各项功能，例如协助语法、请求提示、将自由格式的自然语言证明翻译为 Waterproof 语法，以及就讲义内容进行提问。我们展示了其实现方式，并讨论了基于课堂使用经验，此类工具未来可能的发展方向。

    arXiv:2612.41392v1 Announce Type: new  Abstract: We introduce Waterproof River: An LLM-based tutor that augments the educational software Waterproof. In Waterproof, students can write proofs in controlled natural language. Waterproof River gives additional support with writing proofs in this form. We give an overview of its features, such as helping with syntax, asking for a hint, translating a free-form natural language proof to Waterproof syntax, and asking questions on the lecture notes. We present its implementation and discuss how such a tool could evolve based on in-class experience.
    
[^13]: CoreCalc：一个核心相继式演算工具

    CoreCalc: A Core Sequent Calculus Tool

    [https://arxiv.org/abs/2612.41391](https://arxiv.org/abs/2612.41391)

    本文开发了基于 Isabelle 证明助手的形式化教学工具 CoreCalc，通过简洁的形式化证明了经典命题逻辑相继式演算系统的可靠性与完备性，并已多年用作计算机科学课程中命题逻辑与自动推理的入门教学。

    

    我们提出了一个使用相继式演算来教授经典命题逻辑的工具。该工具是在 Isabelle 证明助手中完成的一个简洁形式化。该形式化证明了该证明系统的可靠性与完备性。该工具多年来一直被用于计算机科学专业学生的课程中，作为命题逻辑和自动推理的入门引导。

    arXiv:2612.41391v1 Announce Type: cross  Abstract: We present a tool for teaching classical propositional logic using the sequent calculus. The tool is a concise formalization in the Isabelle proof assistant. The formalization shows that the proof system is sound and complete. The tool has been used for several years as a gentle introduction to propositional logic and automated reasoning in courses for computer science students.
    
[^14]: RSI-Galaxy：面向通用智能体的演化、扩展与内化工具框架

    RSI-Galaxy: Evolve, Scale and Internalize Harness for General Agents

    [https://arxiv.org/abs/2612.41368](https://arxiv.org/abs/2612.41368)

    RSI-Galaxy提出了一个递归自我改进框架，通过演化智能体框架的五大模块、将1000多个MCP服务扩展为包含万级任务的可验证任务库、并在训练时将框架能力蒸馏内化到模型中，从而提升LLM智能体在复杂工具使用环境中长程任务的执行可靠性。

    

    在复杂工具使用环境中，长程LLM智能体的可靠执行在很大程度上取决于周围的智能体工具框架——即管理提示、规划、工具、记忆和上下文工程的支架。我们在RSI-Galaxy（面向通用智能体的演化、扩展与内化框架）中解决了这一问题，这是一个统一了三个耦合阶段的递归自我改进框架。首先，Evolve（演化）在即插即用的固定主循环中固化不变的机制，并通过有界的“生成→分析→演化”循环，针对每个任务优化五个可选择激活的模块——提示、规划、工具、记忆和压缩。其次，Scale（扩展）将1,000多个开源模型上下文协议服务聚合到可验证的RSI-Task Galaxy（包含10,000多个任务）中，并生长出组合多样性的RSI-Harness Galaxy。第三，Internalize（内化）执行训练时工具框架蒸馏，将多样、高效率的成功轨迹——包括静态方法无法达到的困难案例——转化为模型内在能力。

    arXiv:2612.41368v1 Announce Type: new  Abstract: Reliable execution of long-horizon LLM agents in complex tool-use environments depends decisively on the surrounding agent harness - the scaffold governing prompts, planning, tools, memory, and context engineering. We address this in RSI-Galaxy (Evolve, Scale and Internalize Harness for General Agents), a recursive self-improvement framework unifying three coupled stages. First, Evolve pins invariant mechanics in a plug-and-play Fixed Main Loop and optimizes five selectively activated modules - Prompt, Plan, Tool, Memory, and Compact - per task via a bounded Generate $\to$ Analyze $\to$ Evolve loop. Second, Scale aggregates 1,000+ open-source Model Context Protocol (MCP) services into the verifiable RSI-Task Galaxy (10,000+ tasks) and grows a combinatorially diverse RSI-Harness Galaxy. Third, Internalize performs train-time harness distillation, converting diverse, high-efficiency passing traces - including hard cases unreachable by stat
    
[^15]: DemenCare：面向非正式痴呆症照护者支持的以照护者为中心的指标与试点评估

    DemenCare: Caregiver-Centric Metrics and Pilot Evaluation for Informal Dementia Caregiver Support

    [https://arxiv.org/abs/2612.41344](https://arxiv.org/abs/2612.41344)

    该论文提出DemenCare框架，突破传统以临床正确性为主的医疗LLM评估方式，以非正式痴呆症照护者为中心，从安全性、可操作性、共情性、清晰度和依据性五个维度定义十项指标，并通过人工评分研究评估LLM生成的照护支持内容。

    

    阿尔茨海默病及相关痴呆症患者的非正式照护者（家庭照护者）通常需要及时、实用且带有情感支持的指导，然而现有面向医疗保健领域的大语言模型（LLM）评估主要强调临床正确性、检索忠实性或一般文本质量。这些标准虽然必要，但对于痴呆症照护者支持而言并不充分——一个回答可能在事实上准确，却仍然过于抽象、情感上冷漠、难以理解，或者对居家照护而言不切实际。我们提出了DemenCare，一个以照护者为中心的评估框架，并辅以试点人工评估，用于评估面向非正式痴呆症照护者的LLM生成的教育支持内容。DemenCare在五个类别中定义了十项指标：安全性、可操作性、共情性、清晰度和依据性（grounding）。我们开展了两项人工评分研究，对比由照护者同伴撰写的回答与LLM生成的回答对非正式照护者问题的回复质量。

    arXiv:2612.41344v1 Announce Type: cross  Abstract: Informal caregivers of persons with Alzheimer's disease and related dementias often need timely, practical, and emotionally supportive guidance, yet existing large language model (LLM) evaluations for healthcare primarily emphasize clinical correctness, retrieval faithfulness, or general text quality. These criteria are necessary but insufficient for dementia caregiver support, where a response may be factually accurate while still being too abstract, emotionally insensitive, difficult to understand, or unrealistic for home-based care. We introduce DemenCare, a caregiver-centric evaluation framework with pilot human evaluation for assessing LLM-generated educational support for informal dementia caregivers. DemenCare defines ten metrics across five categories: safety, actionability, empathy, clarity, and grounding. We conduct two human rating studies comparing peer-written and LLM-generated answers to informal caregiver questions. The 
    
[^16]: CDLM-Solver：连续扩散语言模型可以在16步内生成一千个token

    CDLM-Solver: Continuous Diffusion Language Models Can Generate One Thousand Tokens in 16 Steps

    [https://arxiv.org/abs/2612.41338](https://arxiv.org/abs/2612.41338)

    CDLM-Solver是一种无需训练的采样器，通过外推模型预测的变化来加强位置之间的反馈，使连续扩散语言模型仅需16步就能生成一千个token的高质量文本，同时大幅减少函数评估次数。

    

    连续扩散语言模型（CDLMs）通过迭代去噪为并行文本生成提供了一种有前景的方法。在推理阶段，采样器将模型的预测转化为文本，通常是通过模拟概率流常微分方程（ODE）来实现。然而，当模型低估了token之间的依赖关系时，即使积分是精确的，也可能产生单独看起来合理但组合起来却不兼容的token组合。我们提出了CDLM-Solver，这是一种无需训练的采样器，它能够在函数评估次数（NFEs）大幅减少的情况下，从相同的预训练模型中生成质量显著更好的文本。通过外推模型预测的变化，CDLM-Solver加强了位置之间的反馈。在一个简单的双token模型中，我们展示了这种反馈如何利用学到的依赖关系。当模型尚未做出决定时，反馈可以增强对兼容token对的偏好，同时削弱对不匹配token对的偏好。通过测量位置之间相互影响的强度……

    arXiv:2612.41338v1 Announce Type: cross  Abstract: Continuous diffusion language models (CDLMs) offer a promising approach to parallel text generation through iterative denoising. At inference time, a sampler turns the model's predictions into text, typically by simulating a probability-flow ODE. However, even accurate integration can produce incompatible combinations of individually plausible tokens when the model underestimates their dependence. We introduce CDLM-Solver, a training-free sampler that produces significantly better text from the same pretrained models with far fewer function evaluations (NFEs). By extrapolating changes in the model's predictions, CDLM-Solver strengthens feedback between positions. In a simple two-token model, we show how this feedback exploits learned dependencies. When the model is still undecided, feedback can strengthen a preference for a compatible pair while weakening one for a mismatched pair. By measuring how strongly positions influence one anot
    
[^17]: NumericBridge：大规模缓解现有GPU与NPU技术栈中的数值差异

    NumericBridge: Mitigating Numerical Discrepancies in Existing GPU and NPU Stacks at Scale

    [https://arxiv.org/abs/2612.41334](https://arxiv.org/abs/2612.41334)

    提出开源框架NumericBridge，通过自然语言驱动的智能体自主诊断并修复GPU与NPU技术栈间大语言模型的数值差异，并依托开放社区共享测量、测试与修复方案。

    

    在现有GPU和NPU技术栈之间迁移大语言模型时，可能会改变其预测结果和参数更新。对于AI基础设施工程师而言，在不同软件版本间复现、诊断和修复这些差异非常耗时。缺乏NPU经验的用户在面对结果与GPU基线不一致时，往往不确定该修改什么。我们提出了NumericBridge，这是一个开源框架，用于诊断和缓解推理、监督微调以及强化学习中的数值差异。只需一条自然语言请求，智能体即可自主适配两个环境、运行实验、定位原因、实施并验证修复方案，并起草上游拉取请求。我们还建立了一个开放社区，开发者可以通过新的测量、测试和修复来扩展共享案例，供智能体在后续调查中复用。截至2026年12月，NumericBridge社区已记录……

    arXiv:2612.41334v1 Announce Type: new  Abstract: Moving large language models between existing GPU and NPU stacks can change their predictions and parameter updates. For AI infrastructure engineers, reproducing, diagnosing, and fixing these discrepancies across software versions can be time-consuming. Users with limited NPU experience may be unsure what to change when their results differ from a GPU baseline. We introduce NumericBridge, an open-source framework for diagnosing and mitigating numerical discrepancies across inference, supervised fine-tuning, and reinforcement learning. Given a single natural-language request, an agent can autonomously adapt both environments, run experiments, identify the cause, implement and verify a fix, and draft an upstream pull request. We also establish an open community where developers extend shared cases with new measurements, tests, and fixes that agents can reuse in later investigations. By December 2026, the NumericBridge community had documen
    
[^18]: CADFlow：通过专业CAD工作流评估多模态智能体在生产力任务上的表现

    CADFlow: Evaluating Multimodal Agents on Productivity Tasks via Professional CAD Workflows

    [https://arxiv.org/abs/2612.41332](https://arxiv.org/abs/2612.41332)

    提出了CADFlow基准，包含130个横跨机械设计、建筑、电路和PCB设计等五个领域的专业CAD任务，用于评估多模态大语言模型智能体完成完整专业CAD工作流的能力。

    

    多模态大语言模型越来越多地被部署为专业工作的智能体，这使得评估其能力进步能否转化为可靠地完成传统上由人类专家执行的工作流变得至关重要。我们通过计算机辅助设计（CAD）来研究这一问题，CAD是一个具有代表性的生产力领域，它要求视觉空间推理和长程工具使用能力，同时为可靠评估提供了明确的约束条件。然而，现有的CAD基准测试主要关注简单零件和孤立操作，对完整的专业工作流探索不足。因此，我们提出了CADFlow，这是一个包含130个专业CAD任务的基准，涵盖五个领域，从机械设计和建筑到电路和PCB设计。每个任务都将详细的工程简报与异构材料（如图纸、规范和现有的原生CAD项目）相结合，要求……

    arXiv:2612.41332v1 Announce Type: cross  Abstract: Multimodal large language models are increasingly deployed as agents for professional work, making it essential to evaluate whether advances in their capabilities translate into reliable completion of workflows traditionally carried out by human experts. We study this question through computer-aided design (CAD), a representative productivity domain that demands visual-spatial reasoning and long-horizon tool use while providing explicit constraints for reliable evaluation. However, existing CAD benchmarks largely focus on simple parts and isolated operations, leaving complete professional workflows underexplored. We therefore introduce CADFlow, a benchmark of 130 professional CAD assignments spanning five domains, from mechanical design and architecture to circuit and PCB design. Each assignment pairs a detailed engineering brief with heterogeneous materials, such as drawings, specifications, and existing native CAD projects, requiring
    
[^19]: 一种用于稀疏注意力的渐进补偿线性索引器

    A Progressively Compensated Linear Indexer for Sparse Attention

    [https://arxiv.org/abs/2612.41318](https://arxiv.org/abs/2612.41318)

    提出渐进补偿线性索引器（PCLI），利用少数索引头引导稀疏注意力剪枝，在相同评分预算下将注意力输出相对误差从0.162%降至0.035%。

    

    少数索引头即使无法可靠地选出最终的注意力集合，也能识别出哪些键值得进行完整评分。我们在渐进补偿线性索引器（PCLI）中利用了这一差异。线性扫描利用已完成查询块的激活率，其变体 PCLI† 则在逐渐缩小的候选池上恢复非线性响应，优先考虑前一块中残差在各键之间变化最大的头。在使用 GLM-5.3 的 24 个 LongBench v2 保留上下文上，PCLI† 在与直接重排序相同的预估评分预算下，将平均相对注意力输出误差从 0.162% 降低到 0.035%；冻结首个头的排序后误差为 0.036%。这些结果表明，即使最终选择仍需要所有头参与，少数头的子集也能有效指导剪枝。

    arXiv:2612.41318v1 Announce Type: new  Abstract: A few index heads can identify which keys deserve full scoring even when those heads cannot reliably select the final attention set. We exploit this difference in the Progressively Compensated Linear Indexer (PCLI). A linear scan uses activation rates from completed query blocks. The variant PCLI$^\dagger$ restores nonlinear responses on successively smaller pools, prioritizing heads whose residuals varied most across keys in the preceding block. On 24 held-out LongBench v2 contexts with GLM-5.3, PCLI$^\dagger$ lowers mean relative attention output error from 0.162% to 0.035% at the same estimated scoring budget as direct reranking. Freezing the first head order gives 0.036% error. These results suggest that a small subset of heads can guide pruning even when final selection still requires all heads.
    
[^20]: 断连智能体何时可以行动？陈旧状态下的预算化策略租约与安全弃权

    When Can a Disconnected Agent Act? Budgeted Policy Leases and Safe Abstention Under Stale State

    [https://arxiv.org/abs/2612.41317](https://arxiv.org/abs/2612.41317)

    该论文提出用时间受限、权威强制执行的“策略租约”取代缓存判定，解决陈旧策略状态下AI智能体的可靠授权问题，并通过自适应信道因子化推理（ACFI）在树形任务交互的独立策略模块间实现精确且高效的预算化租约选择与安全弃权。

    

    AI智能体可能在不具备当前工具调用权限的情况下进行离线规划。我们研究在策略状态陈旧的情况下如何实现可靠的授权，采用时间受限、由权威机构强制执行的谓词承诺（即策略租约），而非缓存的判定结果。预算化租约选择在灵活性下限的约束下，最大化加权的可认证ALLOW与DENY决策；该目标有别于动作的持续执行。对于具有树形任务交互的独立策略模块，自适应信道因子化推理（ACFI）在保留可行签名相关性的同时计算精确消息。我们建立了精确性、结构复杂性与证书语言的边界。在九个合成配置（108次计时运行）中，四个精确求解器在每个配置内对根节点的精确预算表达成一致。在一个稠密二进制案例中，语义ACFI耗时50.25毫秒，而显式直接接口商方法耗时477.39毫秒（提速9.50倍），但一个匹配的因子化内核仅需30.84毫秒。

    arXiv:2612.41317v1 Announce Type: new  Abstract: An AI agent may plan offline without current authority to invoke tools. We study sound authorization under stale policy state using timebounded, authority-enforced predicate commitments (policy leases), not cached verdicts. Budgeted lease selection maximizes weighted certifiable ALLOW and DENY decisions under a flexibility floor; this objective is distinct from action continuation. For independent policy modules with tree-shaped task interactions, adaptive channel-factored inference (ACFI) computes exact messages while retaining feasible signature correlations. We establish exactness, structural complexity and certificate language boundaries. In nine synthetic configurations (108 timed runs), four exact solvers agree on root exact budget tables within each configuration. In one dense binary case semantic ACFI takes 50.25 ms versus 477.39 ms for explicit direct interface quotient (9.50-fold), but a matched factored kernel takes 30.84 ms. 
    
[^21]: 血液系统恶性肿瘤中FAERS药物警戒安全信号的可扩展确定性及智能体式调查

    Scalable Deterministic and Agentic Investigation of FAERS Pharmacovigilance Safety Signals in Hematologic Cancers

    [https://arxiv.org/abs/2612.41316](https://arxiv.org/abs/2612.41316)

    该论文提出了一个结合确定性信号检测、六维证据剖析和双大语言模型智能体外部证据调查的可扩展框架，利用Parquet-DuckDB架构处理约2070万份FAERS报告，实现对血液系统恶性肿瘤药物警戒安全信号的系统性、智能化调查。

    

    arXiv:2612.41316v1 公告类型：cross（交叉）摘要：FDA不良事件报告系统（FAERS）支持大规模的上市后安全性监测，但传统的不相称性分析方法会产生数以千计需要进一步调查的药物-事件关联。我们提出了一个可扩展的框架，该框架结合了确定性信号检测、多维证据剖析以及结合外部科学证据的智能体式调查。我们使用Parquet-DuckDB架构处理了约2070万份FAERS报告。第一阶段使用报告比值比（ROR）、比例报告比（PRR）和经验贝叶斯几何均值（EBGM）检测候选关联。第二阶段从六个维度进行评估：报告时间趋势、治疗类别一致性、疾病背景、合并用药、患者严重程度以及FDA药品标签。第三阶段使用两个协同工作的大语言模型智能体来整合这些发现，并评估来自PubMed和ClinicalTrials.gov的外部证据……

    arXiv:2612.41316v1 Announce Type: cross  Abstract: The FDA Adverse Event Reporting System (FAERS) supports large-scale post-marketing safety surveillance, but conventional disproportionality methods produce thousands of drug-event associations requiring further investigation. We present a scalable framework that combines deterministic signal detection, multidimensional evidence profiling, and agentic investigation with external scientific evidence. We processed approximately 20.7 million FAERS reports using a Parquet-DuckDB architecture. Stage 1 detects candidate associations using the reporting odds ratio (ROR), proportional reporting ratio (PRR), and empirical Bayes geometric mean (EBGM). Stage 2 evaluates six dimensions: temporal reporting, therapeutic-class consistency, disease context, comedications, patient severity, and FDA labeling. Stage 3 uses two coordinated large language model agents to integrate these findings and assess evidence from PubMed and ClinicalTrials.gov, with d
    
[^22]: 面向偏微分方程约束反演的Fisher信息引导神经算子

    Fisher-Informed Neural Operators for PDE-Constrained Inversion

    [https://arxiv.org/abs/2612.41307](https://arxiv.org/abs/2612.41307)

    提出Fisher信息引导神经算子FINO，通过摊销Fisher信息矩阵的主特征向量仅在最大似然优化相关的方向上学习正演模型的雅可比矩阵，从而显著提升偏微分方程约束参数反演的准确性和计算效率。

    

    科学反问题通常需要对高维偏微分方程（PDE）正演模型进行反复评估，这促使研究者采用神经代理模型作为精确数值求解器的高效替代方案。然而，即使代理模型在 $L^2$ 范数下能够很好地逼近数值求解器，将其用作正演模型仍可能产生极不准确的参数估计。本文研究了基于梯度的观测误差最小化方法用于参数反演，并提出利用摊销Fisher信息矩阵的主特征向量来训练神经代理模型。由此得到的Fisher信息引导神经算子（FINO）是一种导数信息引导的神经算子，它仅在与最大似然优化相关的方向上学习正演模型的雅可比矩阵。为了提高计算效率，FINO使用随机奇异值分解（SVD）来获得一组摊销的Fisher信息特征向量。我们的理论分析将Fisher方向与最大似然估计联系起来。

    arXiv:2612.41307v1 Announce Type: new  Abstract: Scientific inverse problems often require repeated evaluations of high-dimensional PDE forward models, motivating neural surrogates as efficient alternatives to accurate numerical solvers. However, even when a surrogate closely approximates a numerical solver in $L^2$, using it as the forward model can yield highly inaccurate parameter estimates. Here, we study gradient-based minimization of observation error for parameter inversion and propose training neural surrogates using the leading eigenvectors of an amortized Fisher information matrix. The resulting Fisher-informed Neural Operator (FINO) is a derivative-informed neural operator that learns the forward model Jacobian only along directions relevant to maximum likelihood optimization. For computational efficiency, FINO uses randomized SVD to obtain an amortized set of Fisher-information eigenvectors. Our theoretical analysis relates Fisher directions to maximum-likelihood estimate r
    
[^23]: MurdokuBench：具有可验证解的交互式多模态推理

    MurdokuBench: Interactive Multimodal Reasoning with Verifiable Solutions

    [https://arxiv.org/abs/2612.41301](https://arxiv.org/abs/2612.41301)

    MurdokuBench用1000个以截图和文字描述配对呈现、且解可验证的逻辑谜题评测多模态推理，发现模型在文本界面近乎全对（98%以上）但在截图界面大幅下降（47–71%），而添加准确描述能显著提升表现、模型自我转录则无可靠收益。

    

    智能体能否根据平面图以及根据对平面图的文字描述解出同一个逻辑谜题？MurdokuBench 在1000个谜题上将这两种视图（截图与文字描述）配对呈现，并额外包含60个更大的纯文字谜题。智能体可以检查和编辑谜题棋盘并运行代码，它们必须正确安放每一个人并找出真凶。三个模型在文本界面下解出了98.1–98.7%的配对谜题，而在截图界面下仅解出47.3–71.0%。在160个中等和困难谜题上，在首张截图的基础上添加准确的文字描述可使解题率提升33–59个百分点；而添加模型自身的转录文本，则使Qwen3.8的解题率变化+3.75个百分点、Qwen4变化-2.50个百分点，两者的95%配对置信区间均包含零。在一项回顾性审计中，求解器检查每个转录后的棋盘是否仍保持原来的唯一解。相对于原始截图运行结果，Qwen3.8在其转录保留原始解时多解出18个谜题，而当转录未保留原解时则少解出12个（摘要原文在此处截断）。

    arXiv:2612.41301v1 Announce Type: new  Abstract: Can an agent solve the same logic puzzle from a floor plan and from a written description of it? MurdokuBench pairs these views on 1,000 puzzles and includes 60 larger text puzzles. Agents can inspect and edit the board and run code. They must place every person correctly and identify the culprit. Three models solved 98.1-98.7% of the paired puzzles in a text interface and 47.3-71.0% in a screenshot interface. On 160 medium and hard puzzles, adding an accurate description to the first screenshot raised solve rates by 33-59 percentage points. Adding the model's own transcription changed solve rates by +3.75 points for Qwen3.8 and -2.50 for Qwen4. Both 95% paired intervals included zero. In a retrospective audit, a solver checked whether each transcribed board still had the same unique solution. Relative to the original screenshot runs, Qwen3.8 solved 18 more puzzles when its transcription preserved the original solution and 12 fewer when 
    
[^24]: 利用生成式不确定性建模实现分布鲁棒离线强化学习

    Leveraging Generative Uncertainty Modeling for Distributionally Robust Offline Reinforcement Learning

    [https://arxiv.org/abs/2612.41298](https://arxiv.org/abs/2612.41298)

    提出了一种基于流模型的生成式不确定性集合构建方法，用于分布鲁棒离线强化学习，能够捕捉时间耦合的、多样且合理的分布偏移，同时避免了矩形不确定性带来的过度悲观问题以及传统散度度量在高维设置下的局限。

    

    分布鲁棒离线强化学习通过针对环境动态的不确定性集合进行策略优化，来应对部署环境中的分布偏移挑战。不确定性集合的设计至关重要：它应能捕捉多样的分布偏移以保证鲁棒性，同时排除会导致策略过度悲观的不现实偏移。现有方法通常假设矩形不确定性，这可能会组合出在单一环境中无法共存的局部最坏情况转移。许多方法还依赖于标准的分布差异度量：Φ-散度忽略了支撑空间的几何结构，而Wasserstein集合在高维连续设置中计算上具有挑战性。为了捕捉非矩形、多样但合理的分布偏移，我们利用流模型构建了一个生成式不确定性集合，该模型能够生成多样且合理的轨迹。所提出的集合可以捕捉时间耦合的动态偏移（摘要原文在此处截断）。

    arXiv:2612.41298v1 Announce Type: cross  Abstract: Distributionally robust offline RL addresses the challenge of distribution shift of deployment environment by optimizing policies against an uncertainty set of environment dynamics. The uncertainty-set design is critical: it should capture diverse distribution shifts for robustness while excluding unrealistic shifts that lead to overly pessimistic policies. Existing methods often assume rectangular uncertainty, which can combine locally worst-case transitions that cannot coexist in a single environment. Many also rely on standard distribution discrepancy measures:{\Phi}-divergences ignore support-space geometry, while Wasserstein sets can be computationally challenging in high-dimensional continuous settings. To capture non-rectangular, diverse yet plausible shifts, we construct a generative uncertainty set using flow models which can generate diverse and plausible trajectories. The proposed set captures temporally coupled dynamics shi
    
[^25]: 一种针对含平局排名选票及一般约束的、多项式时间的比例性与委员会单调性规则

    A Polynomial-Time Proportional and Committee-Monotone Rule for Ranked Ballots with Ties and General Constraints

    [https://arxiv.org/abs/2612.41297](https://arxiv.org/abs/2612.41297)

    PACT是首个在任意可行性约束下、通过多项式次运算即可满足固体联盟包含比例性（IPSC）并同时保持委员会单调性的选举规则。

    

    我们研究选举中的比例性问题：选民提交对候选人的排名（排名中可能存在平局），且最终选出的候选人集合必须满足给定的可行性约束。这些约束规定了哪些集合是有效的选举结果，例如对从不同类别中选出的候选人数量施加下限和上限，或者禁止或要求同时选中特定的候选人。该框架还涵盖了带有独立资金池的参与式预算以及其他许多集体决策问题。我们提出了“随时间自适应贡献购买法”（简称PACT），这是第一个在任意可行性约束下满足固体联盟包含比例性（IPSC）的规则，且仅需多项式数量的算术运算，以及对一个用于检验能否扩展为可行结果的预言机的多项式次数调用。对于弱排名的委员会选举，PACT也是第一个多项式时间的规则，能够同时实现比例性与委员会单调性。

    arXiv:2612.41297v1 Announce Type: cross  Abstract: We study proportionality in elections where voters submit rankings over candidates, possibly with ties, and the selected set of candidates must satisfy given feasibility constraints. These constraints specify which sets are valid outcomes. They can impose lower and upper bounds on the number of candidates selected from different categories, or prevent or require the joint selection of particular candidates. The framework also captures participatory budgeting with separate funding pools and many other collective decision problems. We introduce Purchasing with Adaptive Contributions over Time (in short, PACT), the first rule satisfying Inclusion Proportionality for Solid Coalitions (IPSC) under arbitrary feasibility constraints using polynomially many arithmetic operations and calls to an oracle that tests extendability to a feasible outcome. For committee elections with weak rankings, PACT is also the first polynomial-time rule to joint
    
[^26]: 超越目标分数优化：临床AI智能体的安全门控递归自我改进

    Beyond target-score optimization: safety-gated recursive self-improvement of clinical AI agents

    [https://arxiv.org/abs/2612.41292](https://arxiv.org/abs/2612.41292)

    ClinEvolve通过沙盒化元智能体对临床决策程序实施带安全门控的递归自我改进，在确保不引入超出重跑变异性的新错误的前提下，将治疗指南错误率从32.6%降至23.3%。

    

    递归自我改进使人工智能智能体能够重写自身程序以及生成这些重写的过程。然而，在临床决策中，一个纠正某个决策的编辑可能会破坏其他决策，而目标分数的上升无法揭示编辑过程究竟是真正改进了，还是补丁仅仅在累积。在此，我们提出ClinEvolve，其中一个沙盒化的元智能体从观察到的失败中修复可执行的临床决策程序，并重写其自身的修复程序，只有当每次更改在预留患者上通过预先设定的安全门控时才会被接受。在2,400名急性腹部疾病患者中，ClinEvolve将治疗指南错误率从32.6%降至23.3%，且新出现错误决策的患者比例（10.1%）接近未更改智能体重跑的变异性（9.7%）。移除安全门控和版本存档虽带来更大的目标分数提升，但几乎使……翻倍（原文此处截断）

    arXiv:2612.41292v1 Announce Type: new  Abstract: Recursive self-improvement lets artificial intelligence agents rewrite their own programs and the procedures that generate those rewrites. In clinical decision-making, however, an edit that corrects one decision can break others, and a rising target score cannot reveal whether the editing procedure has improved or patches have merely accumulated. Here we present ClinEvolve, in which a sandboxed meta-agent repairs executable clinical decision programs from observed failures and rewrites its own repair program, accepting each change only if it passes prespecified safety gates on held-out patients. Across 2,400 patients with acute abdominal conditions, ClinEvolve reduced treatment-guideline errors from 32.6% to 23.3%, with the proportion of patients given newly incorrect decisions (10.1%) close to the rerun variability of an unchanged agent (9.7%). Removing the safety gates and version archive yielded larger target gains but nearly doubled 
    
[^27]: 3DGameAgentBench：在游戏需求持续变化下评估编程智能体

    3DGameAgentBench: Evaluating Coding Agents under Changing Game Requirements

    [https://arxiv.org/abs/2612.41291](https://arxiv.org/abs/2612.41291)

    该论文提出3DGameAgentBench基准，追踪65款3D游戏经历529个需求演变的过程，发现仅测试最终需求会遗漏功能退化——在通过全部最终轮测试的53个构建中有25个未能通过早期需求测试，从而为评估编程智能体应对需求变化的能力建立了新标准。

    

    编程智能体现在能够将自然语言描述转化为可玩的3D游戏。在多轮对话过程中，用户会添加新需求，并修改或撤回早先提出的需求。仅测试最新的请求可能会遗漏已被破坏的功能；而复用所有早期测试则可能会惩罚用户主动要求的更改。我们提出了3DGameAgentBench，这是一个追踪65款基于浏览器的3D游戏、涵盖529个用户请求的基准测试。对于每个保存的构建版本，请求历史决定了需要测试哪些行为以及每个测试应期望什么结果。我们根据交付的游戏对智能体进行排名，并在多个构建版本之间重放选定的测试，以确定故障首次出现的时间以及所请求的更改是否持续保留。在25种智能体配置中，当我们为仍然有效的早期需求添加测试后，排名前二的智能体互换了位置。我们使用早期测试和最终轮测试评估了1,525个构建版本。在通过所有最终轮测试的53个构建版本中，有25个至少未通过一项早期测试。

    arXiv:2612.41291v1 Announce Type: cross  Abstract: Coding agents can now turn natural language descriptions into playable 3D games. Over many turns of dialogue, users add new requirements and revise or withdraw earlier ones. Testing the latest request can miss a broken feature. Reusing every earlier test can penalize a change the user requested. We introduce 3DGameAgentBench, a benchmark that follows 65 browser-based 3D games through 529 user requests. For each saved build, the request history determines which behaviors to test and what each test should expect. We rank agents on the delivered games and replay selected tests across builds to determine when failures first appear and whether requested changes persist. Among 25 agent configurations, the top two switched places when we added tests for earlier requirements still in force. We evaluated 1,525 builds with both earlier and final-turn tests. Of the 53 that passed every final-turn test, 25 failed at least one earlier test. In a se
    
[^28]: HyLin：面向高效长上下文视觉-语言模型的模态感知混合注意力

    HyLin: Modality-Aware Hybrid Attention for Efficient Long-Context Vision-Language Models

    [https://arxiv.org/abs/2612.41283](https://arxiv.org/abs/2612.41283)

    该论文提出混合线性架构HyLin，其核心的模态感知混合注意力模块HLWA针对模态异质性进行路由——对视觉token采用恒定状态的全局上下文压缩、对文本token采用精确的token级检索——从而突破了softmax注意力的二次方复杂度瓶颈，实现高效的长上下文视觉-语言建模。

    

    随着大型视觉-语言模型扩展到超长序列，softmax注意力的二次方复杂度成为多模态理解和视频生成的严重瓶颈。现有的层间混合方法保留了昂贵的全注意力层，统一的层内混合方法忽略了模态特定的结构，而稀疏视频方法通常保留完整的KV缓存。我们认为，高效的注意力机制必须将全局上下文压缩与精确的token级检索相结合。我们的分析揭示了模态、注意力头和深度之间的显著异质性：视觉行通常呈现弥散分布且易于压缩，而文本行则需要精确的token级检索，且跨模态注意力质量的异质性使得统一的替换方式并不安全。因此，我们提出了HyLin，一种以模态路由混合注意力模块HLWA为核心的混合线性架构。在可替换的VLM层中，HLWA将视觉查询通过恒定状态……（原文摘要在此处截断）

    arXiv:2612.41283v1 Announce Type: new  Abstract: While large vision-language models scale to ultra-long sequences, the quadratic complexity of softmax attention becomes a severe bottleneck for both multimodal understanding and video generation. Existing inter-layer hybrids retain expensive full-attention layers, uniform intra-layer hybrids ignore modality-specific structure, and sparse video methods often preserve the full KV cache. We argue that efficient attention must combine global context compression with exact token-level retrieval. Our analysis reveals substantial heterogeneity across modalities, heads, and depth: visual rows are often diffuse and compressible, whereas text rows motivate exact token-level retrieval, and heterogeneous cross-modal mass makes universal replacement unsafe. We therefore propose HyLin, a Hybrid Linear architecture centered on a modality-routed hybrid attention module, HLWA. In replaceable VLM layers, HLWA routes visual queries through a constant-state
    
[^29]: RL4BEM：一个用于建筑能源管理的强化学习框架

    RL4BEM: a Reinforcement Learning Framework for Building Energy Management

    [https://arxiv.org/abs/2612.41278](https://arxiv.org/abs/2612.41278)

    该论文提出了RL4BEM，一个兼容标准强化学习算法的模块化框架，用于设计、实现和评估基于强化学习的建筑能源管理策略，填补了HVAC与BEM领域专用强化学习开发与基准测试环境的空白。

    

    混合能源系统（如多源热泵）可以通过利用可再生能源来提高暖通空调（HVAC）和建筑能源管理（BEM）的效率。然而，其可用性可能取决于多种可变条件（例如天气），这会引入显著的不确定性。强化学习（RL）可以通过学习自适应控制策略来应对这一挑战，这些策略能够响应不断变化的运行条件，同时提升居住者舒适度并降低能源和维护成本。然而，用于开发和基准测试HVAC与BEM领域强化学习方法的专用环境仍然有限。我们通过RL4BEM（建筑能源管理强化学习）填补了这一空白，这是一个用于设计、实现和评估基于强化学习的BEM策略的模块化框架。RL4BEM与标准强化学习算法、环境和库兼容，并提供了可扩展的接口，用于集成自定义的Python实现系统。

    arXiv:2612.41278v1 Announce Type: new  Abstract: Hybrid energy systems, such as multi-source heat pumps, can improve HVAC and Building Energy Management (BEM) efficiency by exploiting renewable energy sources. However, their availability may depend on several variable conditions, such as weather, which introduce substantial uncertainty. Reinforcement Learning (RL) can address this challenge by learning adaptive control policies that respond to changing operating conditions while improving occupant comfort and reducing energy and maintenance costs. Yet, dedicated environments for developing and benchmarking RL methods in HVAC and BEM remain limited. We address this gap with Reinforcement Learning for Building Energy Management (RL4BEM), a modular framework for designing, implementing, and evaluating RL-based BEM strategies. RL4BEM is compatible with standard RL algorithms, environments, and libraries, and provides an extensible interface for integrating custom Python-implemented systems
    
[^30]: 审计饥饿：当预算受限的LLM智能体监督忽视违规类型时，以及如何解决这一问题

    Audit Starvation: When Budget-Constrained Oversight of LLM Agents Neglects Violation Types, and What Fixes It

    [https://arxiv.org/abs/2612.41276](https://arxiv.org/abs/2612.41276)

    本文发现预算受限的LLM智能体监督中，基于似然比排序的审计策略会系统性“饥饿”某些违规类型，甚至不如随机审计，而聚合指标掩盖了这一问题。

    

    我们研究了在预算受限的条件下，对基于大语言模型（LLM）构建的智能体的监督如何在各类指令违规之间分配人工审计。这种监督依赖于不完美的监控器和较小的审计预算，预算通常花在监控器评分认为最可疑的动作上。在假设的部署分布下，按监控器分数的真实似然比进行排序可以在固定预算下最大化整体违规召回率，但整体召回率是对各违规类型取平均后的结果。通过使用三个智能体环境、两个工作模型和10,800个标注决策，我们观察到：两个廉价的监控器（语义熵和LLM裁判）具有互补的盲区；在我们测试的每个预算水平下，采用似然比排序的拟合近似进行审计时，对裁判所遗漏的那类违规的捕获率甚至低于随机审计；而聚合指标无法揭示这一点。裁判消融实验表明，其中一个盲区主要来自……

    arXiv:2612.41276v1 Announce Type: new  Abstract: We investigate how budget-constrained oversight of agents built on large language models (LLMs) distributes human audits across kinds of instruction violations. Such oversight rests on imperfect monitors and a small audit budget, usually spent on the actions the monitors score as most suspicious. Ranking by the true likelihood ratio of the monitor scores maximizes overall violation recall at a fixed budget under the assumed deployment distribution, but overall recall averages over violation types. Using three agentic environments, two worker models, and 10,800 labeled decisions, we observe: two cheap monitors (semantic entropy and an LLM judge) have complementary blind spots; auditing by a fitted approximation of the likelihood-ratio ranking catches the type the judge misses less often than random auditing would, at every budget we test; and aggregate metrics do not reveal this. A judge ablation shows that one blind spot comes largely fr
    
[^31]: 基于动作级先验修正的驾驶视觉-语言-动作模型自进化智能体验证

    Self-Evolving Agentic Verification of Driving VLAs via Action-Level Prior Corrections

    [https://arxiv.org/abs/2612.41273](https://arxiv.org/abs/2612.41273)

    提出了TestDrive，一个自进化的智能体验证框架，通过利用观测到的驾驶结果学习动作级先验修正并在多次会话间积累复用经验，从而在预算受限条件下高效验证驾驶VLA策略在不同交通条件下的行为。

    

    评估驾驶视觉-语言-动作（VLA）策略在各种交通条件下的表现需要代价高昂的闭环仿真。我们研究了预算受限的智能体验证问题，其中智能体自适应地选择实验来回答行为问题，并在多次会话之间积累经验。尽管失败率在不同条件下各不相同，但先验估计与观测之间的差异可能在相关的操纵动作中重复出现。基于这一洞察，我们提出了TestDrive，一个自进化的验证智能体，它利用观测到的驾驶结果来学习对由语言模型引出的先验进行动作级修正。TestDrive不是直接转移失败率，而是将这些修正应用于每个条件自身的先验。在每次会话中，智能体选择信息量大的实验，并将其结果与先验估计相结合以回答行为问题。在多次会话之间，它会更新并重用学习到的修正。

    arXiv:2612.41273v1 Announce Type: cross  Abstract: Evaluating driving vision-language-action (VLA) policies across diverse traffic conditions requires costly closed-loop simulation. We study budgeted agentic verification, where an agent adaptively selects experiments to answer behavioral questions and accumulates experience across sessions. Although failure rates vary across conditions, discrepancies between prior estimates and observations may recur across related maneuvers. Building on this insight, we introduce TestDrive, a self-evolving verification agent that utilizes observed driving outcomes to learn action-level corrections to priors elicited by a language model. Rather than transferring failure rates directly, TestDrive applies these corrections to each condition's own prior. Within each session, the agent selects informative experiments and integrates their outcomes with prior estimates to answer behavioral questions. Across sessions, it updates and reuses learned corrections
    
[^32]: SocietyFold：基于社会世界模型的自适应多尺度模拟

    SocietyFold: Adaptive Multi-Scale Simulation with a Social World Model

    [https://arxiv.org/abs/2612.41259](https://arxiv.org/abs/2612.41259)

    提出SocietyFold框架，通过跨尺度社会推理（CSSR）训练统一的社会世界模型，在保留个体交互的同时自适应调整预测尺度，无需对每个个体进行推理即可实现准确的社会模拟。

    

    大语言模型（LLM）必须对每一个个体进行推理才能准确模拟一个社会吗？我们发现，学习预测个体行为可以改进集体层面的预测，但准确的社会模拟并不需要对每个个体都进行推理。我们提出了SocietyFold，它在保留个体交互的同时自适应调整预测的尺度。我们采用跨尺度社会推理（CSSR）训练了一个统一的社会世界模型，这是一种自底向上的方法，将个体行为聚合为群体和总体层面的计数。在自顶向下的推理过程中，集体预测会引导对“谁会行动”的选择性推理。我们基于公开社交媒体记录构建了TRACE-TREE数据集，将10,000条信息级联链接到一个包含2210万个账户的网络中。联合微调在所有三个尺度上都优于单尺度训练。在个体推理下，我们训练的模型SocietyFold-4B降低了下一代预测的平均绝对误差（MAE）。

    arXiv:2612.41259v1 Announce Type: cross  Abstract: Must a large language model (LLM) reason about every individual to simulate a society accurately? We find that learning to predict individual actions can improve collective forecasts, yet accurate social simulation does not require reasoning about every individual. We introduce SocietyFold, which preserves individual interactions while adapting the scale of prediction. We train a unified social world model using Cross-Scale Social Reasoning (CSSR), a bottom-up approach that aggregates individual actions into group and population counts. During top-down inference, collective forecasts guide selective reasoning about who acts. We build TRACE-TREE from public social media records, linking 10,000 information cascades to a network of 22.1 million accounts. Joint fine-tuning outperforms single-scale training at all three scales. Under individual inference, our trained model, SocietyFold-4B, reduces mean absolute error (MAE) in next-generatio
    
[^33]: 双对比稀疏自编码器揭示音乐诠释的特征

    Dual-Contrastive Sparse Autoencoders Reveal Features of Musical Interpretation

    [https://arxiv.org/abs/2612.41246](https://arxiv.org/abs/2612.41246)

    提出双对比稀疏自编码器（DC-SAE），利用作品级元数据将音乐Transformer的内部表征分解为作品身份与表演诠释两个子空间，在爵士、古典、流行语料及多种生成模型上成功提取出音乐学上可解释的诠释特征。

    

    数十年来，哲学家和音乐学家一直在争论：哪些表演特征构成了音乐作品本身，哪些特征则表达了作品是如何被诠释的。计算证据一直难以获得：音频嵌入模型将作品身份与表演风格混为一谈，而现有的音乐生成模型可解释性工具恢复出的扁平字典也会将两者混杂在一起。我们通过双对比稀疏自编码器（DC-SAE）来填补这一空白——这是一种双分支稀疏自编码器，利用粗粒度的作品级元数据，将冻结的音乐Transformer的残差流分解为作品身份子空间和表演变化子空间。在涵盖西方艺术音乐与流行音乐的爵士标准曲、古典作品和流行翻唱语料库上，以及在两个音乐生成Transformer（MusicGen和Magenta RealTime 2）上，所得到的分解得到了探测实验和特征画廊的支持，后者呈现出具有音乐学可解释性的概念。在没有表演者监督信息的情况下……（摘要在此处被截断）

    arXiv:2612.41246v1 Announce Type: new  Abstract: For decades, philosophers and musicologists have debated which features of a performance are constitutive of the work and which express how it is being interpreted. Computational evidence has been hard to assemble: audio embedding models conflate work identity with performance style, and existing interpretability tools for music generators recover flat dictionaries that mix the two. We address this gap with the dual-contrastive sparse autoencoder (DC-SAE), a two-branch sparse autoencoder that uses coarse work-level metadata to factor a frozen music transformer's residual stream into work-identity and performance-variation subspaces. Across jazz-standard, classical-work, and pop-cover corpora of Western art and popular music, and two generative music transformers (MusicGen and Magenta RealTime 2), the resulting decomposition is supported by probes and a feature gallery that surfaces musically interpretable concepts. Without performer supe
    
[^34]: 逆转KV保留中的马太分化

    Reversing the Matthew Split in KV Retention

    [https://arxiv.org/abs/2612.41245](https://arxiv.org/abs/2612.41245)

    提出无需训练的后处理方法RankKV，通过多标准重排序平衡KV缓存压缩中的“马太分化”现象，在H2O、SnapKV等主流压缩器之上广泛提升性能。

    

    当缓存超出预算时，KV对就会被逐出——这是长上下文服务中的常见做法。现有的压缩方法默认基于单一指标（如累积注意力）进行贪心逐出。我们观察到，这种贪心规则产生了双极性的“马太分化”质量分布：一些KV对保留甚至超越未压缩基线的质量，而另一些则显著退化，导致部分答案明显变差。受此观察启发，我们开发了一种无需训练的重排序后处理方法，名为RankKV，它使用多种标准重新分配宿主的保留集合，同时保留宿主注意力分数的最低份额。RankKV平衡了这种马太分化的两极，我们将该现象归因于单一代理贪心逐出所诱导的局部最优。实验结果表明，在主流压缩器（如H2O、SnapKV）之上应用该后处理方法，能够在广泛的设置中带来正向收益。

    arXiv:2612.41245v1 Announce Type: new  Abstract: KV pairs are evicted once the cache exceeds its budget--a common practice in long-context serving. Existing compression methods default to greedy eviction on a single metric (e.g., accumulated attention). We observe that this greedy rule produces a bipolar "Matthew split" quality distribution: some retain or even surpass the uncompressed baseline, while others degrade significantly, so some answers markedly worsen. Motivated by this observation, we develop a training-free re-ranking post-process, named RankKV, which reallocates the host keep set using multiple criteria while retaining a minimum share of the host's attention score. RankKV balances the two poles of this Matthew split, which we attribute to the local optimum induced by single-surrogate greedy eviction. Our experimental results show that behind mainstream compressors (e.g., H2O, SnapKV), the post-process yields a positive gain across a wide range of settings. RankKV maintain
    
[^35]: DuetQ：面向低比特训练后量化的码本与分配联合优化

    DuetQ: Jointly Optimizing Codebooks and Assignments for Low-Bit Post-Training Quantization

    [https://arxiv.org/abs/2612.41241](https://arxiv.org/abs/2612.41241)

    DuetQ通过等价重构将连续逐层重构损失与离散量化解耦，联合优化码本与分配，在低比特训练后量化中实现了具有收敛性和渐近R线性速率理论保证的高效量化，性能一致优于现有基线方法。

    

    训练后量化显著降低了大语言模型的部署成本，但在极低比特宽度下保持模型质量仍然具有挑战性。本文提出了DuetQ，一个用于训练后量化、联合优化码本与分配的高效优化框架。其关键思想是通过等价重构，将连续的逐层重构损失与离散量化解耦。重要的是，所得的量化子问题对于仿射量化器和非均匀标量码本均存在精确解。我们证明了DuetQ方法在训练后量化中的收敛性。此外，我们建立了DuetQ所生成序列的渐近R线性收敛速率，从理论角度证实了其在训练后量化中的高效性。在三个参数规模从1B到14B的大语言模型上的大量实验表明，DuetQ在各项指标上一致优于竞争性的训练后量化基线方法。

    arXiv:2612.41241v1 Announce Type: new  Abstract: Post-training quantization (PTQ) substantially reduces the deployment costs of large language models (LLMs), yet preserving model quality remains challenging at extremely low bit widths. In this paper, we propose DuetQ, an efficient optimization framework that jointly optimizes the codebooks and assignments for PTQ. The key idea is to decouple continuous layer-wise reconstruction loss from discrete quantization by an equivalent reformulation. Importantly, the resulting quantization subproblems admit exact solutions for both affine quantizers and nonuniform scalar codebooks. We establish the convergence of the DuetQ method for PTQ. Moreover, we establish an asymptotic R-linear rate of the sequence generated by DuetQ, which justifies its efficiency for PTQ from the theoretical perspective. Extensive experiments across three LLMs with model parameters from 1B to 14B demonstrate that DuetQ consistently outperforms competing PTQ baselines in 
    
[^36]: 漂移易，解析难：诊断并修复语码转换下的指令遵循问题

    Drift Is Easy, Parsing Is Hard: Diagnosing and Fixing Instruction Following Under Code-Switching

    [https://arxiv.org/abs/2612.41238](https://arxiv.org/abs/2612.41238)

    提出CS-IF基准，将语码转换下指令遵循的性能损失分解为语言漂移与约束解析失败两类，并证明用模型自身对英语孪生对话的验证答案进行微调可恢复90%以上的性能差距。

    

    在英语中能够遵循指令的模型，当双语用户在同样的请求中混入另一种语言时往往会失败，而单一的分数掩盖了失败的原因。我们提出了CS-IF，一个涵盖十个语言对、共5,977个对话的基准，其中每个语码转换（CS）对话都有一个英语孪生对话，二者具有相同的任务和相同的经过代码校验的约束。我们评估的全部13个模型在CS条件下表现都更差，下降幅度为24到56个百分点。我们将这种性能损失分解为漂移（drift），即用错误的语言回复，以及解析失败（parsing failure），即无论用哪种语言回复都遗漏了某项约束。对于法语、西班牙语和俄语，漂移占主导地位，并且随模型英语性能的提升而增长。在开源权重模型中，四个达罗毗荼语言对则以解析失败为主，其中本土否定短语是部分原因。要求模型用英语回复最多只能恢复23%的性能差距，而使用模型自身对英语孪生对话的经过验证的答案进行微调，在四个模型中的三个里可恢复90%到93%的差距。

    arXiv:2612.41238v1 Announce Type: cross  Abstract: Models that follow instructions in English often fail when a bilingual user mixes the same request with another language. A single score hides why. We present CS-IF, a benchmark of 5,977 conversations over ten language pairs, in which every code-switched (CS) conversation has an English twin with the same task and the same code-checked constraints. All 13 models we evaluate do worse under CS, by 24 to 56 percentage points. We split this loss into drift, replying in the wrong language, and parsing failure, missing a constraint whatever the reply language. Drift dominates for French, Spanish, and Russian, and it grows with English performance. Parsing failure dominates for the four Dravidian pairs in open-weight models, and native negation phrases cause part of it. Asking for English replies recovers at most 23% of the gap, whereas fine-tuning a model on its own verified answers to the English twins recovers 90 to 93% in three of four mo
    
[^37]: LLM审稿人是否偏爱经LLM改写的论文？来自中性改写与“最大化录用”改写的证据

    Do LLM Reviewers Favor LLM-Rewritten Papers? Evidence from Neutral and Acceptance-Maximizing Rewrites

    [https://arxiv.org/abs/2612.41229](https://arxiv.org/abs/2612.41229)

    该研究构建了AIRBench基准（基于117篇ChatGPT问世前的论文，分别生成保留科学内容的中性改写和允许篡改结果、虚构实验、夸大结论的“最大化录用”改写），并用五个LLM进行评审，以检验LLM审稿人是否偏爱LLM改写的稿件，揭示了基于LLM的同行评审中潜在的公平性风险。

    

    大语言模型（LLM）日益同时参与科学论文的写作与评审。这种重叠引发了一个公平性问题：对于同一项研究，LLM审稿人是否更偏爱经LLM改写的稿件而非人类撰写的版本？这种偏好可能会使不使用LLM的作者处于不利地位，即使科学内容本身并未改变。更深层的问题是，当改写超出了源证据的范围时，这种偏好是否依然存在。我们提出了AIRBench，这是一个基于117篇已录用论文构建的匹配基准，这些论文的arXiv来源早于ChatGPT问世，可作为人类撰写文本的代理。对于每篇源稿件（H），我们独立生成两个改写版本。中性改写（A）旨在改善表述清晰度同时保留科学内容，这一点由多个无法访问评审意见或分数的LLM进行评估；最大化录用改写（C）则可能更改实验结果、虚构实验或夸大结论。五个LLM在各自独立的会话中评审每个正文TeX版本，共产生1,755条评审意见。

    arXiv:2612.41229v1 Announce Type: cross  Abstract: LLMs increasingly help both write and review scientific papers. This overlap raises a fairness question: do LLM reviewers favor LLM-rewritten manuscripts over human-written versions of the same work? Such a preference could disadvantage authors who do not use LLMs, even when the science is unchanged. A deeper concern is whether the response persists when a rewrite goes beyond the source evidence. We introduce AIRBench, a matched benchmark built from 117 accepted papers whose arXiv sources predate ChatGPT and serve as human-written proxies. From each source manuscript (H), we independently generate two rewrites. The neutral rewrite (A) aims to improve clarity while preserving scientific content, as assessed by multiple LLMs without access to reviews or scores. The acceptance-maximizing rewrite (C) may alter results, invent experiments, or exaggerate claims. Five LLMs review each body-TeX version in a separate session, producing 1,755 re
    
[^38]: Parrot：面向深度学习系统组合式扰动测试的帕累托引导搜索

    Parrot: Pareto-Guided Search for Compositional Perturbation Testing of Deep Learning Systems

    [https://arxiv.org/abs/2612.41227](https://arxiv.org/abs/2612.41227)

    Parrot是一个帕累托引导的组合式鲁棒性测试框架，它将测试形式化为同时最大化性能退化与输入保真度的双目标优化问题，并利用NSGA-II在多扰动空间中高效搜索帕累托前沿，从而在不严重扭曲输入的情况下有效发现深度学习模型的薄弱配置。

    

    深度学习模型仍然容易受到输入扰动的影响，尤其是当多种损坏同时发生时。组合式鲁棒性测试面临两大挑战：扰动空间的组合爆炸式增长，以及如何在不过度扭曲输入的前提下识别出暴露模型弱点的扰动配置。我们提出了Parrot，一个用于配置级组合式鲁棒性测试的帕累托引导框架。Parrot将测试问题形式化为双目标优化，同时最大化性能退化程度和输入保真度，并使用针对特定模态的度量指标。Parrot默认采用NSGA-II作为优化器，在离散的多扰动空间中逼近全局帕累托前沿。在涵盖视觉、自然语言和代码生成的四个基准测试中，每个基准使用两种保真度指标（视觉任务使用SSIM和KID；语言和代码任务使用chrF和BERT-F1），Parrot在平均最终帕累托前沿召回率（覆盖率）方面取得了优异表现。

    arXiv:2612.41227v1 Announce Type: new  Abstract: Deep learning models remain vulnerable to input perturbations, particularly when multiple corruptions co-occur. Compositional robustness testing poses two challenges: the combinatorial growth of the perturbation space and identifying configurations that expose model weaknesses without severely distorting the inputs. We present Parrot, a Pareto-guided framework for configuration-level compositional robustness testing. Parrot formulates testing as bi-objective optimisation, jointly maximising performance degradation and input fidelity, measured using modality-specific metrics. Using NSGA-II as its default optimiser, Parrot approximates the global Pareto front of a discrete multi-perturbation space. Across four benchmarks spanning vision, natural language, and code generation, with two fidelity metrics per benchmark (SSIM and KID for vision; chrF and BERT-F1 for language and code), Parrot achieves mean final Pareto front recall (Coverage) o
    
[^39]: MIF-Diag：基于大语言模型的指标-日志融合方法，用于大数据平台中指标不足的故障诊断

    MIF-Diag: LLM-based metric-log fusion for metrics-insufficient fault diagnosis in big-data platforms

    [https://arxiv.org/abs/2612.41219](https://arxiv.org/abs/2612.41219)

    该论文提出MIF-Diag方法，利用大语言模型融合日志的诊断信息与指标的补充信息，解决大数据平台中指标信息不足以区分故障类型时的故障诊断问题，并构建了HadoopMIF基准数据集用于评估。

    

    故障诊断对于大数据平台的及时恢复至关重要。现有的多模态方法将指标和日志相结合进行故障诊断。然而，在监控窗口内收集的指标所能提供的用于区分故障类型的信息有限。现有研究主要考察移除指标后的影响，对于这种条件下的故障诊断提供的证据有限。我们将这种情况定义为指标不足故障，并构建了HadoopMIF来评估这种条件下的故障诊断。HadoopMIF将来自同一监控窗口的指标和日志进行配对，并记录收集分组以供评估。我们提出MIF-Diag，将来自日志的诊断信息与来自指标的补充信息相结合。我们从两种数据源中提取特征，并使用特征分词技术将其转换为固定长度的嵌入序列，输入预训练的大语言模型。我们训练DoRA适配器用于故障诊断（摘要在此处截断）。

    arXiv:2612.41219v1 Announce Type: cross  Abstract: Fault diagnosis is important for timely recovery in big-data platforms. Existing multimodal methods combine metrics and logs for fault diagnosis. However, metrics collected within a monitoring window can provide limited information for distinguishing fault types. Existing studies mainly examine the effect of removing metrics and provide limited evidence about fault diagnosis under this condition. We define such cases as metrics-insufficient faults (MIFs) and construct HadoopMIF to evaluate fault diagnosis under this condition. HadoopMIF pairs metrics and logs from the same monitoring window and records collection groups for evaluation. We propose MIF-Diag to combine diagnostic information from logs with complementary information from metrics. We extract features from both sources and use feature tokenization to convert them into a fixed-length sequence of embeddings for a pretrained large language model. We train DoRA adapters for faul
    
[^40]: AWKN-Mark：一个具备真实到仿真验证的全身人形机器人移动操作分阶段基准测试

    AWKN-Mark: A Stage-Level Benchmark for Whole-Body Humanoid Loco-Manipulation with Real-to-Sim Validation

    [https://arxiv.org/abs/2612.41209](https://arxiv.org/abs/2612.41209)

    AWKN-Mark是首个针对人形机器人全身移动操作的分阶段诊断性仿真基准，通过62个评分阶段实现不中断任务的细粒度评估，能够揭示整体任务成功率所掩盖的策略间性能差异。

    

    人形机器人在长时程任务中必须协调移动、平衡与物体操作。为了指导策略的改进与选择，仿真基准测试必须能够揭示整体任务成功率所掩盖的性能差异，并反映各策略在真实机器人上的相对表现。我们提出了AWKN-Mark，这是首个针对EngineAI T800 Pro全身移动操作的诊断性仿真基准。该基准包含18个任务、62个评分阶段和1,800条遥操作演示。当机器人满足阶段完成的物理判据时，评估器会自动推进至下一条指令，从而在不中断任务执行的情况下实现细粒度评估。我们在4,320次仿真试验中评估了六种方法。在61组整体任务成功率相同的两两比较中，有48组的平均阶段得分揭示了各方法进展程度的差异。在初始条件发生偏移的情况下，所有六种方法均表现出……

    arXiv:2612.41209v1 Announce Type: cross  Abstract: Humanoids must coordinate locomotion, balance, and object manipulation throughout long-horizon tasks. To guide policy improvement and selection, simulation benchmarks must reveal differences in performance that whole-task success rates obscure and reflect how policies compare on real robots. We introduce AWKN-Mark, the first diagnostic simulation benchmark for whole-body loco-manipulation on the EngineAI T800 Pro. It comprises 18 tasks, 62 scored stages, and 1,800 teleoperated demonstrations. The evaluator automatically advances to the next instruction when the robot meets the physical criteria for stage completion, enabling fine-grained evaluation without interrupting task execution. We evaluated six methods in 4,320 simulation trials. In 48 of 61 pairwise comparisons with identical whole-task success rates, mean stage scores revealed differences in how far the methods progressed. Under shifted initial conditions, all six methods show
    
[^41]: 安全最优：具有未知线性约束的老虎机中的纯探索

    Safely Optimal: Pure Exploration in Bandits with Unknown Linear Constraints

    [https://arxiv.org/abs/2612.41198](https://arxiv.org/abs/2612.41198)

    本文首次刻画了在具有未知线性约束的多臂老虎机中识别安全最优策略的统计困难性，推导出信息论下界，并据此提出了匹配下界的算法框架 PRUNE。

    

    在序贯决策任务中（例如适应性临床试验），我们的目标是在遵守安全与资源约束的前提下，从可能的决策中识别出收益最大化的策略，而这些约束可能事先未知。我们在多臂老虎机设定下研究这类问题，即在固定置信水平下识别出安全且最优的策略，其中每次拉动臂会产生相关的、带噪声的收益和代价信号。首先，我们刻画了精确识别安全最优策略的统计不稳定性。然后，我们为具有多条线性约束的无结构和线性老虎机推导了识别安全且 $\epsilon$-最优策略的信息论下界。这些结果显著扩展了在单一约束下识别唯一最优臂的已有下界。接着，我们设计了一个由下界驱动的算法框架 PRUNE，该框架将序贯估计的收益（摘要在此处截断）

    arXiv:2612.41198v1 Announce Type: cross  Abstract: In sequential decision-making tasks, such as adaptive clinical trials, we aim to identify a reward-maximising policy over possible decisions while abiding by safety and resource constraints, which might not be known a priori. We study these problems in terms of identifying a safe and optimal policy with a fixed confidence level in the multi-armed bandit setting, where pulling each arm yields correlated, noisy reward and cost signals. First, we characterise the statistical instability of exactly identifying the safely optimal policy. Then, we derive information-theoretic lower bounds for identifying a safe and $\epsilon$-optimal policy for unstructured and linear bandits with multiple linear constraints. These results significantly extend the existing lower bound on identifying the unique best arm under a single constraint. Next, we design a lower-bound-driven algorithmic framework, PRUNE, that plugs in the sequentially estimated reward
    
[^42]: 《机器人使用型智能体何时应该遗忘？》

    When Should Robot-Use Agents Forget?

    [https://arxiv.org/abs/2612.41181](https://arxiv.org/abs/2612.41181)

    该论文提出“反事实抓取后分支”评估方法，揭示了清除过时对话历史对机器人智能体的影响是双向的——在抓取滑落后可带来约44个百分点的恢复提升，但在抓取完好时却造成约42个百分点的损失，因此“何时遗忘”应根据物理状态的变化来动态决定。

    

    机器人使用型智能体依赖对话历史来追踪任务进度，然而当物理状态在任务中途发生变化时，过时的对话会与现实相矛盾，可能损害执行效果。以抓取有效性作为一个干净的测试平台来隔离对话何时有益、何时有害，我们提出了反事实抓取后分支方法：在抓取成功或滑落时，从相同的初始状态和全新的相机画面出发，对比保留对话与清除对话两种情况。在以物理驱动的滑落和完好抓取均衡混合的测试中，对于我们的主要机器人使用策略，清除对话仅使整体成功率变化1.15个百分点，掩盖了滑落后44.3个百分点的提升与完好抓取时42.0个百分点的损失。在跨模型规模和智能体家族的评估中，清除过时对话改善了每个被评估策略的汇总滑落恢复表现，而其在完好抓取上的代价则差异很大。诊断分析揭示了三种机制：保留的对话会使智能体继续跟随过时的计划，而不是从全新的状态重新开始……

    arXiv:2612.41181v1 Announce Type: cross  Abstract: Robot-use agents rely on dialogue history to track task progress, yet when the physical state changes mid-task, outdated dialogue contradicts reality and can hurt execution. Using grasp validity as a clean testbed to isolate when dialogue helps or hurts, we introduce counterfactual post-grasp branching, comparing retained versus cleared dialogue from identical states and fresh cameras when a grasp holds or slips. On a balanced mix of physics-driven slips and intact holds for our primary robot-use policy, clearing dialogue changes overall success by just 1.15 percentage points, masking a 44.3-point gain after slips and a 42.0-point loss on intact grasps. Across model scales and agent families, clearing stale dialogue improves pooled slip recovery for each evaluated policy, while its cost on intact grasps varies widely. Diagnostics reveal three mechanisms: retained dialogue keeps agents following stale plans instead of restarting from fr
    
[^43]: 通过大规模实例化探索大语言模型中的论证性知识

    Exploring Argumentative Knowledge in LLMs through Large-Scale Materialization

    [https://arxiv.org/abs/2612.41160](https://arxiv.org/abs/2612.41160)

    本文提出并评估了一种流水线，通过递归实例化将大语言模型内化的论证知识转化为抽象论证图，从而大规模地探索其论点与反论点知识的范围与质量。

    

    大语言模型（LLM）的成功很大程度上归功于其内化的知识，但这种知识的本质与范围仍鲜为人知。这一点对于实质性论证知识尤其如此——即关于争议话题的论点与反论点的知识。理解这类知识的范围与质量具有特别的意义，因为LLM正越来越多地被用于论证任务以及在下游应用中生成论点，同时论证方法也被提出作为一种推理支架，用于提高LLM输出的准确性、透明度和多样性。基于近期关于从LLM中大规模实例化事实知识的工作，我们提出并评估了一个流水线，用于递归地以抽象论证图的形式实例化论证知识，其中节点表示被判定为彼此改写的论点簇，边表示攻击关系。

    arXiv:2612.41160v1 Announce Type: new  Abstract: Large language models (LLMs) owe much of their success to internalized knowledge whose nature and scope remain poorly understood. This holds in particular for substantive argumentative knowledge - knowledge of arguments and counterarguments on controversial topics. Understanding the extent and quality of this knowledge is of particular interest as LLMs are increasingly used for argumentative tasks and for generating arguments in downstream applications, and as argumentation has also been proposed as a reasoning scaffold for improving the accuracy, transparency, and diversity of LLM outputs. Building on recent work on large-scale materialization of factual knowledge from LLMs, we present and evaluate a pipeline for recursively materializing argumentative knowledge in the form of abstract argumentation graphs, where nodes represent clusters of arguments judged to be rephrasings of one another and edges represent attacks. The materializatio
    
[^44]: 空间世界模型：空间结构化的潜在动力学与规划

    Spatial World Model: Spatially Structured Latent Dynamics and Planning

    [https://arxiv.org/abs/2612.41156](https://arxiv.org/abs/2612.41156)

    该论文提出了空间世界模型（SWM），通过正交性与方向排序两种几何性质学习空间结构化的潜在动态，使潜在空间反映环境的空间组织，从而提升可解释性并支持面向目标的规划。

    

    潜在世界模型已成为一种通过无奖励表征学习来学习环境动态的有吸引力的方法。然而，其潜在动态往往相互纠缠且在几何上缺乏结构，这限制了它们的可解释性及其在下游规划中的效用。在本文中，我们提出了空间世界模型，这是一个用于学习空间结构化潜在动态的框架。SWM 通过两个互补的几何性质来构建潜在空间：正交性和方向排序。正交性强制各潜在方向相互正交，而方向排序则依据每个潜在转移投影所对应的状态转移分量对其进行排列。这些性质产生了一个能够反映环境空间组织的空间结构化潜在空间。基于这一结构，我们通过将当前状态到目标的潜在投影，构建了一个面向目标的潜在启发式方法……（原文摘要在此处截断）

    arXiv:2612.41156v1 Announce Type: cross  Abstract: Latent world models have emerged as a compelling approach to learning environment dynamics through reward-free representation learning. However, their latent dynamics often remain entangled and geometrically unstructured, limiting their interpretability and utility for downstream planning. In this paper, we introduce Spatial World Model (SWM), a framework for learning spatially structured latent dynamics. SWM structures the latent space through two complementary geometric properties: orthogonality and directional ordering. Orthogonality enforces mutually orthogonal latent directions, while directional ordering arranges each latent-transition projection according to its corresponding state-transition component. These properties yield a spatially structured latent space that reflects the spatial organization of the environment. Building on this structure, we construct a goal-directed latent heuristic by projecting the current-to-goal lat
    
[^45]: I, ERICA：智能具身实时交互编解码智能体

    I, ERICA: Intelligent Embodied Real-time Interactive Codec Agents

    [https://arxiv.org/abs/2612.41148](https://arxiv.org/abs/2612.41148)

    I, ERICA 提出了一个端到端系统，通过模型与系统的协同设计（包括实时因子减半的流式 TTS 和单步 GAN 面部合成），实现了能与 VR 用户共享三维空间、带表情手势实时对话并传输 120 Hz 立体视图的照片级逼真全身编解码智能体。

    

    口语对话模型如今已能进行流畅的实时对话，但它们大多仍只是语音或平面屏幕上的肖像，无法共享用户的三维空间，也无法随用户移动而重新定位。我们提出了 I, ERICA，这是一个端到端系统，用于实现照片级逼真的全身编解码智能体，它们能够与 VR 用户共享三维空间，进行带有表情和手势的实时对话，响应用户位置变化，并向独立头显设备传输 120 Hz 的立体视图。将 12.5 Hz 的音频分块、25 Hz 和 30 Hz 的面部与身体动作，直至 120 Hz 渲染的不同数据速率进行衔接，需要模型与系统的协同设计，以使所有模态保持同步。一个工程化的全双工音频引擎将 VAD、ASR 和 LLM 与流式 TTS 模型相结合，该模型采用连续潜变量扩散头和自训练技术，将实时因子减半（在 H200 上为 0.23 对比 0.46），同时提升了自动质量评估指标。在下游，单步 GAN 生成五帧块，将 25 Hz 的面部合成与 30 Hz 的播放对齐……

    arXiv:2612.41148v1 Announce Type: cross  Abstract: Spoken dialogue models now hold fluent real-time conversations, yet remain largely voices or flat-screen portraits that cannot share a user's 3D space or reorient as they move. We present I, ERICA, an end-to-end system for photorealistic, full-body Codec Agents that share a VR user's 3D space, converse live with expression and gesture, respond to user position, and stream 120 Hz stereo views to a standalone headset. Bridging data rates from 12.5 Hz audio chunks, through 25 Hz and 30 Hz face and body motion, to 120 Hz rendering requires co-designing models and systems so all modalities stay synchronized. An engineered full-duplex audio engine pairs VAD, ASR, and an LLM with a streaming TTS model whose continuous-latent diffusion head and self-training halve real-time factor (0.23 vs. 0.46 on H200) while improving automatic quality. Downstream, a single-step GAN generates five-frame blocks aligning 25 Hz face synthesis with 30 Hz playbac
    
[^46]: 优秀的读者可能是糟糕的写作者：循环语言模型中的 KV 缓存复用

    Good Readers Can Be Poor Writers: KV Cache Reuse in Looped Language Models

    [https://arxiv.org/abs/2612.41143](https://arxiv.org/abs/2612.41143)

    论文揭示了循环语言模型中 KV 缓存的“读取能力”与“写入质量”相互解耦——擅长读取缓存的策略未必擅长构建缓存，并通过追踪读取依赖推导出精确的预填充关键路径与前缀分类理论，在 vLLM 中实现防止缓存损坏并将服务时间减半。

    

    循环 Transformer 在每个 token 的 $R$ 次传递中复用其层，每次传递都会写入新的键值。由于每次传递都会读取较早的 KV 并向前传递其隐藏状态，即使是被丢弃的传递也会重塑后续的写入，从而将策略读取缓存的能力与其所构建的缓存耦合在一起。在冻结的 Ouro 和 ARLoop 模型上分离“读取”与“写入”角色表明，强大的读者可能是糟糕的写作者：在 Ouro-1.4B（1,280 个 MMLU-Pro 条目）上，半 KV 策略 1133 在 Ouro 的缓存上领先 1222 达 4.4 分，但当各自构建自己的缓存时却落后 8.0 分；在 ARLoop 上，将一个策略的写入与另一个策略的读取配对会优于两者，且更改会通过未读取的传递传播到生成和对话中。通过追踪读取依赖关系，可以推导出精确的预填充关键路径（带前瞻时与提示长度呈线性关系）、复制边界，以及 $2^R-R-1$ 个双槽策略的 $2R-3$ 个前缀类别。在 vLLM 中，以类别为键的前缀可防止静默损坏，并将 8-token 回复的 8K 服务时间减半。

    arXiv:2612.41143v1 Announce Type: cross  Abstract: A looped Transformer reuses its layers across $R$ passes per token, writing new keys and values (KV) each pass. As each pass reads earlier KV and forwards its hidden state, even a discarded pass reshapes later writes, coupling how well a policy reads a cache with the cache it builds. Separating roles on frozen Ouro and ARLoop shows strong readers can be poor writers: on Ouro-1.4B (1,280 MMLU-Pro items), half-KV policy 1133 leads 1222 by 4.4 points on Ouro's cache yet trails by 8.0 when each builds its own; on ARLoop, pairing one policy's writes with another's reads beats both, and changes propagate through unread passes into generation and dialogue. Tracing read dependencies gives exact prefill critical paths (linear in prompt length with lookahead), copying bounds, and $2R-3$ prefix classes for $2^R-R-1$ two-slot policies. In vLLM, class-keyed prefixes prevent silent corruption and halve 8K serving time on 8-token replies ($1.04\times
    
[^47]: Deslopper：AI“垃圾文本”去除器

    Deslopper

    [https://arxiv.org/abs/2612.41139](https://arxiv.org/abs/2612.41139)

    本文论证AI“垃圾文本”并非文本的内在属性，而是取决于文本与其预期使用场景惯例之间的错配，因此现有黑盒商业检测工具不可靠，并提出名为Deslopper的去slop方法。

    

    人们广泛观察到，即使大语言模型生成的文本在语义上与人类写作等价，也常常表现出一种诡异的差异。这种生成的文本可能会让不熟悉的读者产生认知过载，难以解读并领会其中的含义（如果有的话）。从业者用"slop"（垃圾文本）一词来粗略描述AI生成文字的这种独特特质。虽然有若干商业工具声称能够检测AI slop，但鉴于其黑盒且不可解释的性质，我们论证并证明这些工具的检测结果有时并不可靠。我们认为此类检测尝试从根本上是有缺陷的，因为slop并非文本的内在属性；相反，slop取决于文本段落与其预期使用场景惯例之间被感知到的错配。例如，诸如“承重”、“来源”、“门控”等术语，在……中很常用（摘要原文在此处截断）。

    arXiv:2612.41139v1 Announce Type: cross  Abstract: It has been widely observed that LLM-generated text, even when semantically equivalent to human writing, often exhibits an uncanny divergence from it. Such generated text could lead to a cognitive overload for an unfamiliar cold reader to decipher and appreciate the meaning (if any) in the generated text. Practitioners use the term \textit{\textbf{slop}} to loosely describe this distinct quality of AI-generated prose. While there are several commercial tools claiming to detect AI slop, given their black-box and non-interpretable nature, we argue and demonstrate that these tools can sometimes be unreliable in their detection. We argue that such detection attempts are fundamentally flawed as slop is not an intrinsic property of a text; rather, slop depends on the perceived mismatch between the passage and the conventions of its intended setting. E.g. same terminology such `load-bearing', `provenance', `gating', etc. that is often used in
    
[^48]: 面向自回归与并行生成式推荐的共享稀疏语义ID

    Shared Sparse Semantic IDs for Autoregressive and Parallel Generative Recommendation

    [https://arxiv.org/abs/2612.41137](https://arxiv.org/abs/2612.41137)

    提出LARS-NTB框架，将物品嵌入表示为共享码本向量的Lasso稀疏线性组合，把语义ID的token选择与token排序解耦，从而兼顾自回归与并行两种生成式推荐范式的信息共享与重建质量。

    

    语义ID（SIDs）使生成式推荐器能够在不同物品之间共享信息。在每个物品仅有少量token的情况下，每个token都应捕捉其他token所遗漏的信息。残差量化可能将多个token分配给相似的属性，而各层级相互独立的码本则限制了token在不同位置之间的复用。我们提出LARS-NTB，一个将token选择与token排序相分离的框架。我们的分词器LARS将每个物品嵌入表示为来自共享码本的向量的稀疏线性组合，并使用Lasso联合估计这些向量的系数；Lasso倾向于在若干高度相关的向量中只选择其一，从而为互补属性留出空间。由于所有位置共享同一个码本，每个token无论出现在何处都表示同一个向量。对所选向量及其系数进行重新排序可以保持重建结果不变，但会改变哪些物品共享相同的前缀。我们利用……

    arXiv:2612.41137v1 Announce Type: cross  Abstract: Semantic IDs (SIDs) allow generative recommenders to share information across items. With only a few tokens per item, each token should capture information that the others miss. Residual quantization can assign multiple tokens to similar attributes, while separate codebooks at successive levels limit token reuse across positions. We propose LARS-NTB, a framework that separates token selection from token ordering. Our tokenizer, LARS, represents each item embedding as a sparse linear combination of vectors from a shared codebook. It jointly estimates their coefficients using the Lasso, which tends to select one of several highly correlated vectors. This can leave room for complementary attributes. Because all positions share one codebook, each token denotes the same vector wherever it appears. Reordering the selected vectors together with their coefficients preserves the reconstruction but changes which items share a prefix. We exploit 
    
[^49]: 用于公平感知随机森林的事后帕累托树选择

    Post-hoc Pareto selection of trees for fairness-aware random forests

    [https://arxiv.org/abs/2612.41119](https://arxiv.org/abs/2612.41119)

    FairFront 将训练好的随机森林中的每棵树按准确性与所选公平性度量排序为帕累托前沿，仅凭一次训练和 1%–7% 的额外计算时间，就能为任意群体公平性度量提供一组可事后选择的森林，且既不需要预测时的敏感属性，也不需要重新训练。

    

    随机森林常被用于做出影响人的决策，此时必须在准确性与群体间公平性之间进行权衡。应采用哪种公平性度量、以及应牺牲多少准确性，往往只有在看到各种可选方案之后才能明确，但大多数公平性方法都会提前固定这些选择，并为每个选择只给出一个模型。FairFront 将训练好的森林中的每一棵树视为候选模型：它对每棵树在准确性与决策者所选的群体公平性度量上进行评分，将树排序为帕累托前沿，并从最靠前的前沿构建更小的森林。只需一次训练，即可获得一组可供选择的森林，适用于任何群体公平性度量，额外计算时间仅为 1% 到 7%。群体阈值方法需要在预测时使用敏感属性，而重加权和 reductions 方法需要重新训练；FairFront 则两者都不需要。我们在五个数据集和七种公平性度量上进行了测试，每个数据集使用 150 个训练-测试划分。所选……（摘要原文在此处截断）

    arXiv:2612.41119v1 Announce Type: cross  Abstract: Random forests support decisions about people, where accuracy must be balanced against fairness between groups. The right fairness measure, and how much accuracy to give up, often become clear only after seeing the options, but most fairness methods fix these choices in advance and give one model for each choice. FairFront treats the trees of a trained forest as candidate models: it scores each tree on accuracy and on a group fairness measure chosen by the decision maker, sorts the trees into Pareto fronts and builds smaller forests from the first fronts. One training run gives a set of forests to choose from, for any group fairness measure, for 1\% to 7\% extra computing time. Group thresholds need the sensitive attribute at prediction time, and reweighing and the reductions approach need a new training run; FairFront needs neither. We tested it on five datasets and seven measures, with 150 train-test splits per dataset. The selected 
    
[^50]: 临床旅程团队：一个面向儿科自闭症谱系障碍治疗记录的证据支持型纵向总结智能体框架

    Clinical Journey Crew: An Agentic Framework for Evidence-Grounded Longitudinal Summarization of Pediatric ASD Therapy Notes

    [https://arxiv.org/abs/2612.41118](https://arxiv.org/abs/2612.41118)

    本文提出Clinical Journey Crew智能体框架，利用本地硬件上的开源模型对儿科自闭症治疗记录进行证据支持型纵向总结，通过有界生成循环、确定性验证器与故障安全弃权机制从结构上杜绝幻觉和跨患者信息混淆。

    

    患有自闭症谱系障碍（ASD）的儿童在其临床历程中会接受多种发育治疗，产生数百份记录时间性观察的自由文本治疗记录。整合这些信息依赖于对数月文本的人工病历审查。我们展示了Clinical Journey Crew，这是一个智能体框架，可对患者的累积病历进行编排式时间性总结，并仅使用本地硬件上的开源权重模型生成有证据支持的报告。为防止幻觉，生成能力被限制在一个有界循环中：本地模型提出附带逐字证据的声明，确定性验证器进行裁决，循环会修复无支持的声明或执行故障安全弃权。检索是确定性的，使得跨患者信息混淆在结构上不可能发生。在来自15名儿科患者、七个专科的4,031份葡萄牙语治疗记录上，该循环解决了84.9%的记录（摘要在此处截断）

    arXiv:2612.41118v1 Announce Type: cross  Abstract: Children with autism spectrum disorder (ASD) attend several developmental therapies across their clinical journey, producing hundreds of free-text session notes that record temporal observations. Reconciling them relies on manual chart review over months of text. We demonstrate Clinical Journey Crew, an agentic framework that orchestrates temporal summarization over a patient's accumulated record and produces evidence-grounded reports using only open-weight models on local hardware. To prevent hallucination, generative capacity is confined to a bounded loop: a local model proposes claims with verbatim evidence, deterministic validators adjudicate, and the loop repairs unsupported claims or executes a fail-safe abstention. Retrieval is deterministic, making cross-patient conflation structurally impossible. On 4,031 Portuguese therapy notes from 15 pediatric patients across seven specialties, the loop resolves 84.9% of notes on the initi
    
[^51]: ASD：审计大语言模型裁判在科学基准测试中的源依赖性

    ASD: Auditing Source Dependence in LLM Judges For Scientific Benchmarking

    [https://arxiv.org/abs/2612.41116](https://arxiv.org/abs/2612.41116)

    本文提出ASD两阶段审计方法，通过改变大语言模型裁判证据中的源内容并测量其判定结果的变化，来审计LLM裁判在科学基准评估中究竟是依据答案本身质量还是依据对源论文的访问做出判定。

    

    大语言模型裁判被广泛用于在开放式科学基准上评估AI智能体，因为专家评分的成本过于高昂。这些基准通常由已发表的论文构建，这引发了一个问题：裁判的判定究竟反映的是答案的质量，还是对源论文的获取，因为裁判往往可以查阅相同的文献。这一问题对科学任务尤为关键，因为此类任务中往往不存在源论文或评分标准，裁判只能依赖其他信息，例如相关知识数据库。我们提出了源依赖性审计，这是一个两阶段的流程，通过测量当证据中的源内容发生变化时裁判判定结果的改变程度来衡量源依赖性。ASD首先为每个任务构建相关论文与不相关论文的目录，并将所有论文拆分为按修辞角色标注的段落（段落和主题块）。随后，它在替换……的同时对同一答案进行评判……

    arXiv:2612.41116v1 Announce Type: cross  Abstract: LLM judges are widely used to evaluate AI agents on open-ended scientific benchmarks, where expert grading is prohibitively costly. These benchmarks are often constructed from published papers, which raises the question of whether a verdict reflects the quality of the answer or access to the source paper, since judges can often consult the same literature. This question is critical for scientific tasks, where often no source paper or mark scheme exists and judges must rely only on other information such as relevant knowledge databases. We propose Auditing Source Dependence (ASD), a two-stage pipeline that measures source dependence as the change in a judge's verdict when the source content in its evidence is varied. ASD first builds a catalog of relevant and irrelevant papers for each task and splits all the papers into passages (paragraphs and topic blocks) labeled by rhetorical role. It then judges the same answer while swapping the 
    
[^52]: DiffraCSP：面向晶体生成与衍射逆问题的异步双流连续流模型

    DiffraCSP: Asynchronous Dual-Stream Flows for Crystal Generation and Diffraction Inversion

    [https://arxiv.org/abs/2612.41067](https://arxiv.org/abs/2612.41067)

    DiffraCSP 提出异步双流连续流框架，无需预先指标化或空间群指定，即可直接从粉末X射线衍射图谱与成分约束重建3D晶体结构，同时支持高速高质量全新晶体生成，在结构恢复率和生成指标上均大幅超越现有基线。

    

    全新晶体生成旨在回答哪些结构有可能形成，而材料发现往往需要知道实际上形成了哪种结构。我们提出了 DiffraCSP，一个将全新生成与基于衍射的结构测定统一起来的连续流框架。其双流 Transformer 可直接从完整的1D粉末X射线衍射（PXRD）图谱和成分约束中重建3D晶体结构，而无需预先的指标化或空间群指定。在元素数目已知且包含未见结构原型的 PXRD-Bench 图谱上，DiffraCSP 在20个候选结构中恢复出51.46%的正确结构，相比之下，仅使用成分信息的模型为11.12%，最强的 PXRD 基线为35.89%。在不使用 PXRD 的情况下，同一模型在 MP-20 数据集上仅用6.4秒就全新生成了1000个晶体，其中42.68%同时满足稳定性、唯一性和新颖性三项标准。DiffraCSP 由此连接了预测性与实验性的材料发现。

    arXiv:2612.41067v1 Announce Type: cross  Abstract: De novo crystal generation asks which structures could form, yet materials discovery often demands knowing which structure actually formed. We present DiffraCSP, a continuous-flow framework that unifies de novo generation with diffraction-based structure determination. Its dual-stream Transformer reconstructs 3D crystal structures directly from full 1D powder X-ray diffraction (PXRD) profiles and compositional constraints, without prior indexing or space-group assignment. On PXRD-Bench profiles with known element counts and unseen structural prototypes, DiffraCSP recovers 51.46% of structures within 20 candidates, compared with 11.12% for a composition-only model and 35.89% for the strongest PXRD baseline. Without PXRD, the same model generates 1,000 crystals de novo on MP-20 in 6.4 seconds, with 42.68% satisfying all three criteria of stability, uniqueness, and novelty. DiffraCSP thus bridges predictive and experimental materials disc
    
[^53]: 将采样不确定性转化为基于多模态大语言模型的视频时间定位的风险保证

    Turning Sampling Uncertainty into Risk Guarantees for MLLM-Based Video Temporal Grounding

    [https://arxiv.org/abs/2612.41065](https://arxiv.org/abs/2612.41065)

    本文提出ConfTG方法，无需额外训练，直接利用多模态大语言模型对同一查询多次采样所得时间戳分布的边界离散度，将点估计转换为带事件遗漏风险上界的区间，为视频时间定位提供可靠性保证。

    

    多模态大语言模型已成为视频时间定位的主流方法，它以文本响应的形式表达所查询时刻的时间戳。然而，无论时间戳准确与否，这样的响应都同样流畅，无法提供关于估计可靠性的校准指示。本文将可靠的时间定位形式化为一个风险控制问题，将点估计转换为带有事件遗漏风险上界的区间。要使这些区间适应每个查询的难度，需要估计每个边界可能向外偏移的距离，这通常需要训练一个辅助回归器来实现。我们证明生成式定位器本身已经携带了这一信号：对同一查询进行多次采样会产生时间戳上的分布，其每个边界的离散程度可以估计所需的向外扩展量。基于这一观察，我们提出了共形时间定位（ConfTG），一种无需训练的方法。

    arXiv:2612.41065v1 Announce Type: new  Abstract: Multimodal large language models are now the prevailing approach to video temporal grounding, verbalizing the timestamps of a queried moment in a textual response. Such a response is equally fluent whether its timestamps are accurate or erroneous, providing no calibrated indication of how reliable the estimate is. In this paper, we formalize reliable temporal grounding as a risk control problem and turn the point estimate into an interval with a bound on the risk of missing the event. Making such intervals adapt to per-query difficulty requires estimating how far each boundary may deviate outward, typically by training an auxiliary regressor. We show that generative grounders already carry this signal. Sampling the same query multiple times produces a distribution over timestamps whose per-boundary spread estimates the required outward expansion. Building on this observation, we propose Conformal Temporal Grounding (ConfTG), a training-f
    
[^54]: 信号还是伪相关？医学视觉基础模型去偏的诊断性权衡

    Signal or Spurious? The Diagnostic Trade-off of Debiasing Medical Vision Foundation Models

    [https://arxiv.org/abs/2612.41059](https://arxiv.org/abs/2612.41059)

    本文提出一种诊断性检验方法——通过将同龄同性别的患病与健康患者配对并减去擦除随机重分配人口属性的成本——来区分去偏带来的精度损失究竟源于模型对年龄/性别的伪相关捷径还是真实的生物学信号，并发现对六个医学视觉基础模型而言，在年龄与性别匹配后擦除成本均不超过0.005 AUC，表明去偏的代价主要来自伪相关而非疾病本身的生物学信息。

    

    从医学基础模型的特征中移除年龄和性别是一种标准的公平性干预措施，其带来的精度损失通常被解读为公平性与准确性之间的权衡。这一损失存在两种解释：模型可能将年龄或性别当作捷径使用（伪相关），或者疾病本身可能沿着与衰老相同的方向改变图像——例如青光眼和衰老都会改变视盘。只有第二种情况才是与生物学之间的真正权衡。我们提出了一种能够区分这两种情况的检验方法：该方法将同龄同性别的患病与健康患者配对，再次进行擦除，并减去擦除随机重新分配的人口统计信息所产生的成本。在已知答案的对照实验中，该检验能够忽略人为加入的年龄混淆因素，并检测出沿年龄方向植入的疾病信号。在六个基础模型分别于视网膜眼底照片和胸部X光片上的实验中，擦除造成的成本最高可达0.09 AUC，然而在年龄与性别匹配之后，没有任何成本超过该检验0.005 AUC的分辨率。仅按年龄进行匹配则会……（摘要至此截断）

    arXiv:2612.41059v1 Announce Type: cross  Abstract: Removing age and sex from a medical foundation model's features is a standard fairness intervention, and the accuracy it costs is usually read as a fairness-accuracy trade-off. The cost has two explanations. The model may use age or sex as a shortcut, or the disease may change the image along the same directions as aging, as glaucoma and aging both change the optic disc. Only the second is a trade-off against biology. We give a test that separates them: it pairs diseased and healthy patients of the same age and sex, erases again, and subtracts the cost of erasing randomly reassigned demographics. In known-answer experiments, the test ignores added age confounding and detects disease signal planted along the age direction. Across six foundation models on retinal photographs and chest radiographs, erasure costs up to 0.09 AUC, yet after age and sex matching no cost exceeds the test's resolution of 0.005 AUC. Matching on age alone would m
    
[^55]: 少步扩散采样中介于ODE与SDE之间的有利区间

    A Favorable Regime Between ODE and SDE for Few-Step Diffusion Sampling

    [https://arxiv.org/abs/2612.41046](https://arxiv.org/abs/2612.41046)

    该论文揭示了少步扩散采样中ODE-SDE随机性权衡由两个驱动层面的量决定——渐近协方差 $Q$（设定有效扩散水平）与泊松解范数 $C_\chi$（控制有限步余项），并据此形式化了一个在扩散增益与有限步控制之间取得平衡的有利区间。

    

    少步扩散采样加剧了ODE与SDE动力学之间的张力。在较低的函数评估次数（NFE）下，ODE和SDE采样器可以达到不同的质量-覆盖工作点，而且增加随机性未必能提升召回率。因此，挑战不仅在于是否应该添加随机性，而在于驱动过程需要具备哪些性质，才能让随机修正贡献扩散效果的同时不丧失有限步控制能力。我们证明这种权衡由两个驱动层面的量所支配：渐近协方差 $Q$，它在ODE到SDE的谱系上设定有效扩散水平；以及泊松解范数 $C_\chi$，它控制有限步余项。高斯驱动的 $C_\chi = \infty$，因此该有限步余项无法被同一个界一致地控制。通过平衡由 $Q$ 设定的扩散水平与由 $C_\chi$ 设定的有限步控制，我们形式化了一个针对有界结构的有利区间。

    arXiv:2612.41046v1 Announce Type: new  Abstract: Few-step diffusion sampling sharpens the tension between ODE and SDE dynamics. At low numbers of function evaluations (NFE), ODE and SDE samplers can reach different quality--coverage operating points, and added stochasticity need not increase Recall. The challenge is therefore not simply whether stochasticity should be added, but which driver properties allow stochastic correction to contribute diffusion without losing finite-step control. We show that this tradeoff is governed by two driver-level quantities, the asymptotic covariance $Q$, which sets the effective diffusion level on the ODE-to-SDE spectrum, and the Poisson solution norm $C_\chi$, which controls the finite-step remainder. Gaussian drivers have $C_\chi = \infty$, so this finite-step remainder is not uniformly controlled by the same bound. Balancing the diffusion level set by $Q$ with the finite-step control set by $C_\chi$ formalizes a favorable regime for bounded structu
    
[^56]: 解释实体匹配中的大型实体

    Explaining Large Entities in Entity Matching

    [https://arxiv.org/abs/2612.41038](https://arxiv.org/abs/2612.41038)

    提出LEX-CF反事实解释器，通过识别匹配器链接最薄弱切分上的共享值并验证其影响，来解释实体匹配中因错误连接而形成的合并大型实体，实验表明基于字段一致计数的加权方法最为稳健。

    

    实体匹配用于决定哪些记录描述同一个现实世界的实体。匹配器通过传递方式连接记录，因此一个错误的连接可能会将两个组织合并成一个大型实体，而数据管理员必须对此进行解释。我们将这一问题转化为一个反事实问题，即哪些小型共享值集合若不存在，该实体会分裂成若干一致的部分，并通过向匹配器隐藏这些值来验证每个解释。我们的解释器 LEX-CF 会报告匹配器链接最薄弱切分上的值，其权重可以通过统计两条记录一致的字段数、查询匹配器或使用图神经网络来计算。在植入的复制错误、链式过度合并以及匹配器自身造成的过度合并上，使用规则匹配器和学习型匹配器在合成数据和公开数据上进行实验，结果表明：计数法是最稳健的选择，查询匹配器的代价远高却无收益，图神经网络在合成数据上最准确但迁移能力较差。

    arXiv:2612.41038v1 Announce Type: new  Abstract: Entity matching decides which records describe the same real-world entity. Matchers link records transitively, so one wrong link can merge two organisations into one large entity that a data steward must explain. We cast this as a counterfactual question, namely which small set of shared values would have to be absent for the entity to fall apart into consistent parts, and we check each explanation by hiding those values from the matcher. Our explainer, LEX-CF, reports the values on the weakest cut of the matcher's links, weighed by counting the fields two records agree on, by querying the matcher or by a graph neural network. On seeded copy errors, chained over-merges and the matcher's own over-merges, with a rule matcher and a learned matcher on synthetic and public data, counting is the most robust choice, querying costs far more without gains, and the graph neural network is the most accurate on synthetic data but transfers poorly. A
    
[^57]: WSP4VLA：面向视觉-语言-动作模型的权重空间编程跨任务泛化

    WSP4VLA: Cross-Task Generalization in Weight Space Programming for Vision-Language-Action Models

    [https://arxiv.org/abs/2612.41035](https://arxiv.org/abs/2612.41035)

    该论文证明视觉-语言-动作模型中的权重空间编程编辑规则可以跨任务泛化：无需校准图像，直接在各任务图像上运行同一编辑程序即可显著提升机器人对相机旋转等视觉变化的鲁棒性，而直接复用权重更新本身则几乎没有效果。

    

    在权重空间编程中，大语言模型编写一个程序来计算权重更新。为评估该方法在高效且稳定的机器人学习中的潜力，我们测试了编辑在任务间的迁移效果以及机器人保留了哪些技能。我们研究了一个对视觉-语言-动作策略中某一视觉投影进行编辑的程序，该程序将投影在干净图像上的原始输出作为同一状态下受扰动图像的目标。我们在 LIBERO 和 Meta-World 上对 SmolVLA 和 X-VLA 进行的实验，区分了“编辑规则的复用”与“更新本身的复用”。在相机旋转的情况下，SmolVLA 在编辑前成功率为 59.6%，使用来自其他任务的更新时成功率为 58.0%；而在每个任务的图像上运行同一程序，则可将成功率提升至 77.7%。对于每次视觉变化进行一次联合编辑，在无需提供校准图像的任务上，八种设置中有七种成功率得到提升；在这七种设置中的三种里，成功率有所……（摘要截断）

    arXiv:2612.41035v1 Announce Type: cross  Abstract: In Weight Space Programming, a large language model writes a program that computes a weight update. To assess the potential of this approach for efficient and stable robot learning, we test how well edits transfer across tasks and which skills the robot retains. We study a program that edits one visual projection in a vision-language-action policy. It uses the projection's original output on a clean image as the target for a perturbed image of the same state. Our experiments with SmolVLA and X-VLA on LIBERO and Meta-World distinguish reuse of the editing rule from reuse of the update itself. Under camera rotation, SmolVLA succeeds in 59.6% of trials before editing and 58.0% with an update from other tasks. Running the same program on each task's images raises success to 77.7%. With one joint edit per visual change, success rises in seven of eight settings on tasks that supply no calibration images. In three of those seven, success fall
    
[^58]: 人类与AI：Meta Audiobox的自动化音频美学评分是否与人类感知的音乐复杂度相重叠？——基于流行鼓点模式的研究

    Human vs. AI: Do Automated Audio Aesthetic Scores By Meta Audiobox Overlap with Human Perceived Music Complexity? A Study of Popular Drum Patterns

    [https://arxiv.org/abs/2612.41032](https://arxiv.org/abs/2612.41032)

    Meta Audiobox的自动化音频美学复杂度评分与人类感知的音乐复杂度仅呈微弱且不显著的相关，模型主要依据音符起始点的数量与密度进行评分，而人类的判断则依赖不同的感知维度。

    

    音乐的美学判断正日益受到自动化评估的影响。一个重要问题是，当前的模型是否反映了人类判断背后的感知维度。我们使用来自Lucerne Drum Patterns（LDP）数据集的40个流行音乐鼓点模式，检验了Meta的Audiobox Aesthetics模型产生的四个音乐美学评分（AES），并将模型输出与从220名参与者收集的复杂度判断进行比较（Senn等人，2023）。我们还调查了哪些声学特征影响人类和模型的评估，以及结果在MP3和WAV格式之间是否保持一致。Audiobox的Production Complexity评分与人类复杂度判断之间仅表现出微弱的、不显著的秩相关（rho = +0.29，p = .072，95% CI [-.03, +.55]）。对15个声学特征的相关性分析表明，模型的复杂度评分主要追踪音符起始点的数量和密度（起始点计数：rho = +.59）。相比之下，人类的

    arXiv:2612.41032v1 Announce Type: cross  Abstract: Aesthetic judgment of music is increasingly subjected to automated assessment. An important question is whether current models reflect the perceptual dimensions underlying human judgments. We examine the four Music Aesthetic Scores (AES) produced by Meta's Audiobox Aesthetics model using 40 popular-music drum patterns from the Lucerne Drum Patterns (LDP) set, comparing model outputs with complexity judgments collected from 220 participants (Senn et al., 2023). We also investigate which acoustic features influence human and model assessments and whether results are consistent across MP3 and WAV formats. Audiobox Production Complexity showed a weak, non-significant rank correlation with human complexity judgments (rho = +0.29, p = .072, 95% CI [-.03, +.55]). Correlations involving 15 acoustic features revealed that model complexity scores primarily tracked the number and density of note onsets (onset count: rho = +.59). In contrast, huma
    
[^59]: 面向图神经网络的基于信息的不变性、等变性与表达能力研究

    Information-based Invariance, Equivariance, and Expressivity for Graph Neural Networks

    [https://arxiv.org/abs/2612.41026](https://arxiv.org/abs/2612.41026)

    本文提出图神经网络应对同一信息在非同构图表示中的变化保持不变性/等变性并具备相应表达能力，证明现有GNN架构不满足该性质，并给出一种通用修改方法，在不引入显著开销的情况下实现完美的不变性/等变性与鲁棒的准确率。

    

    图神经网络（GNN）利用图的拓扑结构来学习信息丰富的表示。众所周知，相同的信息常常以非同构的形式被表示。在本文中，我们提出GNN应当对这些变化保持不变性/等变性并具备相应的表达能力。我们引入了GNN关于这些变化的不变性/等变性概念，并证明了当前的GNN架构对这些变化并不具备不变性/等变性。我们提出了一种通用的方法来修改GNN，使其对这些变化具有不变性/等变性。我们还推广了现有的表达能力概念以将这些变化纳入考虑，并研究了不变/等变GNN的表达能力。我们在真实世界图数据上使用多种GNN架构开展的实证研究表明，我们的方法能够在不引入显著开销的情况下，为现有GNN实现完美的不变性/等变性和鲁棒的准确率。

    arXiv:2612.41026v1 Announce Type: cross  Abstract: Graph Neural Networks (GNNs) leverage the topology of graphs to learn informative representations. It is known that the same information is often represented in nonisomorphic forms. In this paper, we postulate that GNNs should be invariant/equivariant and expressive with respect to these variations. We introduce the notions of invariance/equivariance of GNNs with respect to these variations and prove that current GNN architectures are not invariant/equivariant to these variations. We propose a general approach to modify a GNN to make it invariant/equivariant to these variations. We also generalize the current notion of expressivity to consider these variations and investigate the expressivity of the invariant/equivariant GNNs. Our empirical studies using multiple GNN architectures over real-world graphs indicate that our approach achieves perfect invariance/equivariance and robust accuracy for current GNNs without imposing significant 
    
[^60]: 自我决策蒸馏：从Token预测到类Jev的类型化决策

    Self Decision Distillation: From Token Prediction to Jev-Like Typed Decision Making

    [https://arxiv.org/abs/2612.41022](https://arxiv.org/abs/2612.41022)

    该论文提出自我决策蒸馏（SDD），让LLM将自身的自回归逐Token推理蒸馏为单次前向传播、无需自回归解码的Jev式类型化决策模型，以更低成本和延迟实现高质量的快速决策。

    

    TypeSafe公司的System-1模型Jev能够在System-1决策任务上以远低于前沿大型语言模型（LLMs）的成本和延迟达到相当的表现。我们研究LLM2Jev问题——如何在标注任务上将预训练LLM适配为一个单次前向传播的Jev模型，从而在不使用自回归解码的情况下最大化类型化决策质量。由于LLM的准确性通常依赖于自回归的逐Token推理，我们提出这样一个问题：这种推理能否被蒸馏为快速直觉，即Jev究竟如何进行决策。为此，我们提出自我决策蒸馏，其中LLM将自己的推理蒸馏到一个以自身初始化、仅经过最小而有效架构改动的Jev学生模型中。SDD通过以下方式训练学生模型：（i）通过轻量级评分头对选项施加交叉熵损失；（ii）一个辅助的、以选项为条件的下一Token预测损失，由自生成的推理依据通过原始预训练语言建模头进行监督（被丢弃的……）。

    arXiv:2612.41022v1 Announce Type: new  Abstract: TypeSafe's System-1 model, Jev, matches frontier large language models (LLMs) on System-1 decision tasks at much lower cost and latency. We study LLM2Jev -- how to adapt a pretrained LLM on labeled tasks into a single-pass Jev model to maximize typed decision quality without autoregressive decoding. Since an LLM's accuracy often relies on autoregressive token-by-token reasoning, we ask whether such reasoning can be distilled into fast intuition, i.e., how Jev makes decisions. To this end, we propose Self Decision Distillation (SDD), where an LLM distills its own reasoning into a Jev student initialized from itself with minimal and effective architectural changes. SDD trains the student with (i) a cross-entropy loss over options via a lightweight scoring head and (ii) an auxiliary, option-conditioned next-token prediction loss supervised by self-generated reasoning rationales via the original pretrained language modeling head (discarded a
    
[^61]: 表面、成对还是联合：在可约减不确定性下何时升级上下文选择

    Surface, Pairwise, or Joint: When to Escalate Context Selection under Reducible Uncertainty

    [https://arxiv.org/abs/2612.41020](https://arxiv.org/abs/2612.41020)

    该论文提出了认证升级方法，通过表面、成对和联合查询的层次结构，利用证书判断固定大小的上下文选择是否最大化保留了任务信息，并在证书被拒绝时触发针对性审计。

    

    当语言代理的历史记录超出其上下文预算时，选择要保留的内容变得具有挑战性，因为消息级别的评分可能偏向重复信息，而成对比较值可能遗漏只在更大集合中才会显现的冗余。现有方法使用近因性、重要性和相关性来检索记忆，在活跃上下文和外部记忆之间分页信息，并链接记忆笔记。然而，它们在证明固定大小的选择是否保留了跨消息联合携带的任务信息方面仍然存在局限。我们引入了认证升级，它使用一个证书来确定固定大小的选择何时能最大化保留的任务信息。我们首先刻画了一个由表面、成对和联合查询构成的层次结构，指导CE通过成对比较检测冗余，用联合证书检查代表性选择，并在证书被拒绝时触发有针对性的审计。在精确查询下，接受保证……

    arXiv:2612.41020v1 Announce Type: new  Abstract: When a language agent's history exceeds its context budget, selecting what to retain is challenging because message-level scores can favor repeated information, while pairwise values can miss redundancy that emerges only across larger sets. Existing methods retrieve memories using recency, importance, and relevance, page information between active context and external memory, and link memory notes. However, they remain limited in certifying whether a fixed-size selection preserves task information carried jointly across messages. We introduce Certified Escalation (CE), which uses a certificate to establish when a fixed-size selection maximizes retained task information. We first characterize a hierarchy of surface, pairwise, and joint queries that guides CE to detect redundancy through pairwise comparisons, check representatives with a joint certificate, and trigger a targeted audit upon rejection. Under exact queries, acceptance guarant
    
[^62]: GCL-MAD：面向大语言模型多智能体辩论的图引导冲突定位

    GCL-MAD: Graph-Guided Conflict Localization for LLM Multi-Agent Debate

    [https://arxiv.org/abs/2612.41017](https://arxiv.org/abs/2612.41017)

    提出GCL-MAD结构化多智能体辩论框架，通过将智能体输出分解为答案、假设、质疑点、边界条件等可验证的认知组件，将辩论从交换完整推理轨迹转向对具体认知组件的冲突定位与检验，从而避免流利表达或高自信度论点对最终决策的误导。

    

    多智能体辩论（MAD）已成为提升大语言模型推理能力的一种有前景的范式。然而，现有MAD中的最终决策可能受到表达更流畅或更有自信的论点的影响，而非取决于推理的实际正确性。此外，中间推理错误往往隐藏在看似合理的完整推理轨迹之中，难以识别究竟是哪个具体步骤导致了错误结论。为解决这些局限，我们提出了GCL-MAD，这是一种结构化的多智能体辩论框架，它将辩论从交换完整推理轨迹转变为针对可验证的认知组件进行推理。具体而言，具有互补角色的智能体的输出被组织为结构化字段，例如答案、假设、质疑点或边界条件，每个被填充的字段被表示为一个认知组件。

    arXiv:2612.41017v1 Announce Type: new  Abstract: Multi-agent debate (MAD) has emerged as a promising paradigm for improving the reasoning capabilities of large language models. However, final decisions in existing MAD may be influenced by arguments presented with greater fluency or confidence rather than the actual correctness of reasoning. Moreover, intermediate reasoning errors are often embedded within plausible complete reasoning trajectories, making it difficult to identify which specific steps are responsible for an incorrect conclusion. To address these limitations, we propose \method{}, a structured multi-agent debate framework that shifts debate from exchanging complete reasoning trajectories to reasoning about verifiable epistemic components. Specifically, outputs from agents with complementary roles are organized into structured fields, such as an answer, assumptions, or skeptical points or boundary conditions, with each populated field represented as one epistemic component
    
[^63]: 基于保形保证的文本到图像扩散输出高效过滤与选择

    Efficient Filtering and Selection of Text-to-Image Diffusion Outputs with Conformal Guarantees

    [https://arxiv.org/abs/2612.41004](https://arxiv.org/abs/2612.41004)

    该论文提出了一种具有统计保证的方法，通过从扩散模型去噪早期估计中预测最终图像质量，并利用保形校准技术实现生成结果过滤与随机种子选择，在大幅节省计算资源的同时确保保留输出达到用户指定的可靠性水平。

    

    文本到图像（T2I）扩散模型和流模型会花费大量计算来完成生成结果，而这些结果随后可能因质量问题被拒绝。早期的质量预测可以减少这种浪费，但仅凭预测精度无法为保留输出的质量提供统计保证。本文提出了一种具有统计保证的高效过滤与种子选择方法。我们学习从干净图像的早期估计中预测最终图像的质量指标，为每个生成模型和评估指标使用单一预测器，该预测器可在不同任务和用户指定的可靠性水平下重复使用。具体而言，我们开发了两种互补的校准程序：（i）一种“先学习后测试”方法，用于跨提示过滤生成结果并控制“保留结果中的不良率”；（ii）一种保形风险控制方法，用于为每个提示选择随机种子，并保证对最高得分（原文此处截断）……的覆盖保证。

    arXiv:2612.41004v1 Announce Type: cross  Abstract: Text-to-image (T2I) diffusion and flow models spend substantial computation completing generations that may subsequently be rejected based on their quality. Early quality prediction can reduce this waste, but prediction accuracy alone provides no statistical guarantees on the quality of the retained outputs. In this paper, we propose an approach for efficient filtering and seed selection with statistical guarantees. We learn to predict a final-image quality metric from an early estimate of the clean image, using a single predictor per generative model and evaluation metric that can be reused across different tasks and user-specified reliability levels. Specifically, we develop two complementary calibration procedures: (i) a learn-then-test approach for filtering generations across prompts with 'bad-among-kept' rate control, and (ii) a conformal risk control approach for selecting seeds per prompt with guaranteed coverage of a top-scori
    
[^64]: OneCritic：通过自进化测试框架与可验证强化学习实现统一的视频生成评估

    OneCritic: Unified Video Generation Evaluation via Self-Evolving Harnesses and Verifiable RL

    [https://arxiv.org/abs/2612.40984](https://arxiv.org/abs/2612.40984)

    OneCritic提出了一种围绕双向“测试框架-强化学习”飞轮构建的自进化统一视频生成评估系统，通过智能体化多阶段评判流程与双沙盒递归自我改进，解决了生成器演进与评估规则变化带来的双重非平稳性难题。

    

    为全模态视频生成（由文本、参考图像、参考视频和音频合成的多镜头片段）构建统一的评价器面临双重非平稳性：不断进化的扩散生成器会改变缺陷模式，而下游应用又会改变评估规则。基于提示词驱动的工作流受限于冻结的多模态大语言模型（MLLM）的感知能力，并膨胀为繁杂的脚手架结构；针对单一标准的奖励模型则产生高昂的标注成本，且随着标签系统的变化而过时。我们提出OneCritic，一个围绕双向“测试框架-强化学习”飞轮构建的自进化评估系统。在测试框架一侧，OneCritic以智能体上下文提取、分区路由、全局时序回溯、工具增强验证和策略解耦裁决取代单体式评判，所有环节基于一种可审计的统一证据格式运行。通过将运行时强制的编排逻辑与可编辑知识相分离，该系统实现了双沙盒控制的递归自我改进。

    arXiv:2612.40984v1 Announce Type: new  Abstract: Building a unified critic for omni-modal video generation (multi-shot clips synthesized from text, reference images, reference videos, and audio) faces a dual non-stationarity: evolving diffusion generators shift defect modes, while downstream applications change evaluation rules. Prompt-driven workflows stay bounded by frozen multimodal LLM (MLLM) perception and bloat into scaffolds. Per-criterion reward models incur steep labeling costs and turn obsolete as label systems change. We present OneCritic, a self-evolving evaluation system built around a bidirectional harness-RL flywheel. On the harness side, OneCritic replaces monolithic judging with agentic context extraction, partition routing, global temporal recall, tool-augmented verification, and policy-decoupled adjudication over one auditable evidence format. Separating runtime-enforced orchestration from editable knowledge enables dual-sandbox controlled recursive self-improvement 
    
[^65]: SURCO：状态空间模型递归状态剪枝的幸存者补偿

    SURCO: Survivor Compensation for Recurrent State Pruning of State Space Models

    [https://arxiv.org/abs/2612.40980](https://arxiv.org/abs/2612.40980)

    SURCO是一个无需训练的框架，通过幸存者补偿和逐层状态分配，在固定状态预算下对状态空间模型剪枝后幸存的递归状态进行重新优化，从而提升模型准确率。

    

    状态空间语言模型用固定大小的递归状态取代了不断增长的KV缓存，但在大规模应用中，这一状态仍可能成为显著的推理成本。近期的状态剪枝方法表明，递归状态维度可以在保持模型质量的同时大幅缩减，使状态剪枝成为降低推理成本的直接手段。我们研究了一个正交的问题：一旦剪枝掩码和状态预算被固定，能否对幸存的状态进行重新优化以提升准确率？我们提出了SURCO，一个无需训练的框架，通过幸存者补偿和逐层状态分配来增强递归状态剪枝。利用Mamba-3输出的精确加性分解，SURCO从实际状态响应构建输出空间的Gram矩阵，按条件必要性对剪枝单元进行排序，并在完整剪枝掩码确定后，求解一个闭式最小二乘问题，对幸存状态进行重新加权。

    arXiv:2612.40980v1 Announce Type: new  Abstract: State-space language models replace a growing KV cache with a fixed-size recurrent state, but this state can still become a substantial inference cost at scale. Recent state-pruning methods show that the recurrent state dimension can be reduced considerably while retaining useful model quality, making state pruning a direct lever for reducing inference cost. We study an orthogonal question: once a pruning mask and state budget are fixed, can the surviving states be re-optimized to im- prove accuracy? We introduce SURCO, a training-free framework that augments recurrent-state pruning with survivor compensation and layer-wise state allocation. Using the exact additive decomposition of Mamba-3 outputs, SURCO constructs an output-space Gram matrix from realized state responses, ranks pruning units by conditional necessity, and, after the complete pruning mask is fixed, solves a closed- form least-squares problem that reweights the surviving 
    
[^66]: ReTBiLa：一种用于亚临床抑郁早期检测的具有双向解耦与潜在引导的静息态到任务态脑电信号预测新框架

    ReTBiLa: A Novel Resting-to-Task EEG Signals Prediction Framework with Bidirectional Decoupling and Latent Guiding for Early Detection of Subclinical Depression

    [https://arxiv.org/abs/2612.40970](https://arxiv.org/abs/2612.40970)

    提出ReTBiLa框架，通过双向解耦与潜在引导机制从静息态脑电预测任务态脑电信号，实现亚临床抑郁的早期检测。

    

    抑郁症是一种持续性、难以治疗的公共健康威胁。亚临床或阈下抑郁的早期检测对于防止其发展为重度抑郁症至关重要。与腕戴式可穿戴设备相比，脑电图（EEG）具有更大的临床价值，因为它直接反映大脑功能。任务态脑电能够揭示与任务相关的大脑区域，但需要执行耗时的任务，因此不适用于快速、大规模的筛查。静息态脑电（rs-EEG）采集更简单、更快速，尤其适合缺乏完成长时间任务动力的早期症状人群。至关重要的是，静息态脑电捕获自发性神经活动和全脑动态，理论上包含了潜在任务状态的神经基础。然而，从静息态脑电中提取任务相关信息仍然具有挑战性，原因在于：（1）对静息态与任务态脑电之间关系的理解有限；（2）缺乏从静息态脑电中进行特征提取的有效引导。

    arXiv:2612.40970v1 Announce Type: new  Abstract: Depression is a persistent, difficult-to-treat public health threat. Early detection of subclinical or subthreshold depression (SD) is critical to prevent progression to major depressive disorder. Compared with wrist-worn wearables, EEG has greater clinical value as it directly reflects brain function. Task-state EEG reveals task-related brain regions but requires time-consuming tasks, making it impractical for rapid, large-scale screening. Resting-state EEG (rs-EEG) is easier and faster to acquire, especially for people with early symptoms lacking motivation for long tasks. Crucially, rs-EEG captures spontaneous neural activity and whole-brain dynamics, theoretically encompassing neural substrates of potential task states. However, extracting task-specific information from rs-EEG remains challenging due to (1) limited understanding of resting-task EEG relationships and (2) lack of effective guidance for feature extraction from rs-EEG-ge
    
[^67]: 开源智能体系统中模型调用、共识与审查的成本审计

    A Cost Audit of Model Calls, Consensus and Review in an Open-Source Agent System

    [https://arxiv.org/abs/2612.40969](https://arxiv.org/abs/2612.40969)

    该研究通过成本审计发现，开源多智能体系统中的共识与审查机制成本是直接模型调用的3.5至4.5倍，却在MMLU-Pro上未带来可检测的准确率提升，从而质疑了多智能体协作架构的性价比。

    

    我们探究一个开源智能体系统中的额外模型调用对答案究竟有何贡献，以及多个智能体之间的协作是否物有所值。我们通过源代码对该系统进行描述，并在960道MMLU-Pro问题（多项选择、不使用工具）上，分别使用Claude、GPT和Kimi模型对其进行测量，每组各运行一次。结果显示：一个智能体的成本是直接调用同一模型的1.3至2.9倍，但其准确率并未表现出可检测到的提升。源代码让我们能够预见这一结果：在每次请求的三到四次模型调用中，只有一次产生最终回复，且该次调用并不接收来自其他调用的任何文本。三个智能体的共识机制，或一个智能体对另一个的审查机制，其成本是直接调用Claude模型的3.5至4.5倍。它们相对于单次Claude调用（六次运行平均正确率为87.1%）的差异，其95%置信区间均包含零，且排除了超过1.9个百分点的增益。Claude审查者提升了……

    arXiv:2612.40969v1 Announce Type: cross  Abstract: We ask what the additional model calls of one open-source agent system contribute to an answer, and whether the collaboration of several agents is worth its cost. We describe the system from its source code and measure it on 960 MMLU-Pro questions (multiple choice, without tools) with Claude, GPT and Kimi models, running each group once. An agent costs 1.3 to 2.9 times as much as the direct call to the same model and is not detectably more accurate than that call. The source leads us to expect this: of the three to four model calls of a request, only one produces the reply, and it receives no text from the others. A consensus of three agents or a review of one agent by another costs 3.5 to 4.5 times as much as the direct call to the Claude model. The 95% intervals of their differences from a single Claude call (87.1% correct on average over six runs) include zero and exclude a gain of more than 1.9 points. A Claude reviewer raises the 
    
[^68]: CoLES：一个用于评估LLM后训练中遗忘性与可塑性的持续学习评估套件

    CoLES: A Continual Learning Evaluation Suite for Forgetting and Plasticity in LLM Post-Training

    [https://arxiv.org/abs/2612.40958](https://arxiv.org/abs/2612.40958)

    该论文提出了CoLES——一个涵盖6个异构任务、52万条精选样本的持续学习评估套件，用于系统研究LLM后训练中的遗忘与可塑性，并揭示了序贯全量微调可产生正向后向迁移且优于联合训练、共享LoRA更易遗忘、格式劫持会掩盖保留能力等关键发现。

    

    大语言模型（LLM）在后训练过程中必须持续获取新能力，同时不侵蚀已有能力。然而，当前的持续学习基准通常依赖于有限的训练数据和狭窄的任务形式，使得复杂能力的后训练动态尚未被充分理解。为弥补这一空白，我们提出了CoLES，一个涵盖六个异构任务、包含52万条精选训练样本的持续学习评估套件。基于CoLES，我们研究了四个LLM的遗忘性与可塑性，评估了经典持续学习方法和现代后训练范式。我们的实验得出四个主要发现：(i) 共享LoRA相比全量微调学得更少且遗忘更多；(ii) 序贯全量微调可以产生正向后向迁移，在Qwen3-4B上比联合训练高出1.31分；(iii) “格式劫持”会掩盖被保留的能力，造成表面上的遗忘现象（摘要在此处截断）。

    arXiv:2612.40958v1 Announce Type: cross  Abstract: Large language models (LLMs) must continually acquire new capabilities during post-training without eroding prior ones. However, current continual learning benchmarks often rely on limited training data and narrow task formulations, leaving the post-training dynamics of complex capabilities poorly understood. To bridge this gap, we introduce \textbf{CoLES}, a continual learning evaluation suite spanning six heterogeneous tasks with 520K curated training examples. Building on CoLES, we investigate forgetting and plasticity across four LLMs, evaluating both classical continual learning methods and modern post-training paradigms. Our experiments yield four main findings: (i) shared LoRA learns less and forgets more than full fine-tuning; (ii) sequential full fine-tuning can yield positive backward transfer and outperform joint training by 1.31 points on Qwen3-4B; (iii) \emph{format hijacking} can mask retained capabilities, causing appare
    
[^69]: 线性期望查询次数下的比例切蛋糕问题

    Proportional Cake Cutting in Linear Expected Queries

    [https://arxiv.org/abs/2612.40953](https://arxiv.org/abs/2612.40953)

    本文提出了期望仅需 O(n) 次查询的随机化协议来解决比例切蛋糕和比例烧焦蛋糕问题，证明了最优期望查询复杂度为 Θ(n)，从而解决了自 2004 年以来悬而未决的开放性问题。

    

    在比例切蛋糕问题中，n个参与者中的每一个必须获得至少相当于其对蛋糕总价值 1/n 的份额。在比例烧焦蛋糕问题中，整个蛋糕必须被完全分配，且每个参与者承担的成本不得超过其总成本的 1/n。对于这两个问题，确定性协议均需要 Θ(n log n) 次 Robertson-Webb 查询。我们为这两个问题提出了随机化协议，其期望查询次数为 O(n)，且总能返回由 O(n) 个区间组成的比例分配方案，因此最优的期望查询次数为 Θ(n)。这回答了自 Woeginger 和 Sgall（2004, 2007）以及 Edmonds 和 Pruhs（2006, 2011）的工作以来一直悬而未决的问题。这一结果将返回可能不连续（多区间）比例分配的随机化协议与另外两类协议区分开来：即返回可能不连续比例分配的确定性协议，以及返回连续比例分配的随机化协议，因为后两者均需要 Ω(n log n) 次……（摘要在此处被截断）

    arXiv:2612.40953v1 Announce Type: cross  Abstract: In proportional cake cutting, each of $n$ agents must receive at least $1/n$ of her value for the cake. In proportional burnt cake cutting, the whole cake must be assigned and each agent must receive at most $1/n$ of her cost for it. Deterministic protocols need $\Theta(n\log n)$ Robertson-Webb queries for either problem. We give randomized protocols for both problems that make $O(n)$ queries in expectation and always return a proportional division consisting of $O(n)$ intervals, so the optimal expected number of queries is $\Theta(n)$. This answers a question open since the work of Woeginger and Sgall (2004, 2007) and Edmonds and Pruhs (2006, 2011). This separates randomized protocols returning a possibly disconnected proportional division from both deterministic protocols returning a possibly disconnected proportional division and randomized protocols returning a connected proportional division, as the latter two require $\Omega(n\lo
    
[^70]: CCV：面向多模态几何推理的组合式共识验证

    CCV: Compositional Consensus Verification for Multimodal Geometry Reasoning

    [https://arxiv.org/abs/2612.40941](https://arxiv.org/abs/2612.40941)

    该论文提出CCV方法，通过将几何推理候选答案分解为神经断言与符号执行两条通路，利用两者跨通道一致性作为强诊断信号来门控共识验证，从而解决了多数投票因共享感知偏差导致错误相关而失效的问题。

    

    多模态几何推理要求模型联合感知图形并进行符号推导。诸如多数投票等测试时验证方法假设投票者之间的错误大致相互独立，但在几何任务中这一假设并不成立：所有候选答案感知的都是同一张图，因此感知偏差会级联为相互关联的错误，产生看似自信却错误的共识。我们提出了SKETCH，这是一种将每个候选答案分解为神经通路（模型所陈述的答案，即断言）和符号通路（视觉定位 -> 类型化DSL -> 确定性执行）的格式。这两条通路在同一个rollout中解码且呈正相关，但它们之间的一致性具有很强的诊断价值：在我们的主模型上，当执行结果正确时，候选答案的断言与其执行结果一致的频率约是执行结果错误时的四倍。我们的方法——组合式共识验证（CCV）——将共识的采纳建立在这一跨通道一致性之上。

    arXiv:2612.40941v1 Announce Type: new  Abstract: Multimodal geometry reasoning requires models to jointly perceive diagrams and perform symbolic derivations. Test-time verification methods such as majority voting assume voter errors are roughly independent, but in geometry this assumption breaks down: all candidates perceive the same diagram, so perceptual biases cascade into correlated errors that produce confident but wrong consensus. We introduce SKETCH, a format that decomposes each candidate into a neural pathway (the model's stated answer, or claim) and a symbolic pathway (visual grounding -> typed DSL -> deterministic execution). The two pathways are decoded in the same rollout and are positively correlated, yet their agreement is strongly diagnostic: on our main model, a candidate's claim matches its execution about four times as often when the execution is correct as when it is wrong. Our method, Compositional Consensus Verification (CCV), gates consensus on this cross-channel
    
[^71]: 飞机概念设计对话（ACDC）：一种连接需求与设计的智能体GraphRAG框架

    Aircraft Conceptual Design Chat (ACDC): An Agentic GraphRAG Framework Bridging Requirements and Design

    [https://arxiv.org/abs/2612.40937](https://arxiv.org/abs/2612.40937)

    该论文提出ACDC框架，一种基于LLM多智能体与GraphRAG的概念设计方法，通过质量屋与知识图谱检索，将定性的利益相关者需求系统化地转化为可追溯的定量飞机设计变量。

    

    飞机概念设计需要从部分定性的利益相关者需求中推导出一组相互一致的设计变量。现有的尺寸估算与多学科设计框架通常假设这一推导过程已经完成，导致该流程缺乏结构化且难以追溯。本研究提出了一种大型语言模型（LLM）多智能体框架，采用质量屋（HoQ）方法来显式评估需求与设计之间的映射关系，并确定设计决策的优先级。该框架集成了飞机参考库以及从知识图谱（KG）中检索的工程知识，以逐步确定定量设计变量。研究采用了带有飞机家族排除机制的匿名化留一交叉验证协议，在无需控制LLM预训练的情况下缓解信息泄露问题。评估涵盖了分布内（ID）公务机、商用和军用运输机等机型。

    arXiv:2612.40937v1 Announce Type: new  Abstract: Aircraft conceptual design requires deriving a consistent set of design variables from partly qualitative stakeholder requirements. Existing sizing and multidisciplinary design frameworks generally assume that this derivation is complete, leaving the process insufficiently structured and difficult to trace. This study presents a large language model (LLM) multi-agent framework employing the house of quality (HoQ) to explicitly assess requirement-to-design relationships and prioritize design decisions. The framework integrates an aircraft reference library and engineering knowledge retrieved from a knowledge graph (KG) to sequentially determine quantitative design variables. An anonymized leave-one-out cross-validation protocol with aircraft-family exclusion is adopted to mitigate information leakage without requiring control over LLM pretraining. Evaluations cover in-distribution (ID) business jets, commercial and military transports, an
    
[^72]: SAN：基于动态伙伴推理的风格自适应零样本协调

    SAN: Style-Adaptive Zero-Shot Coordination via Dynamic Partner Inference

    [https://arxiv.org/abs/2612.40925](https://arxiv.org/abs/2612.40925)

    提出了首个风格感知的种群训练框架SAN，利用潜在风格推理模块和基于Transformer的选择器动态捕捉并适应人类伙伴策略与风格的演变，从而实现更鲁棒的零样本动态协调。

    

    零样本协调旨在开发能够泛化到未见过的的人类伙伴、且不依赖人类数据的智能体。为实现这一目标，基于种群的训练已成为一种主流范式，它通过自我博弈构建多样化的伙伴池来增强智能体的鲁棒性。然而，在真实世界交互中，人类伙伴往往表现出非平稳的策略和动态的风格切换，现有PBT框架在这种情况下常常失效。为应对这一挑战，我们提出了风格自适应零样本协调（SAN），这是首个专为动态协调设计的风格感知PBT框架。SAN引入了一个潜在风格推理模块来捕捉伙伴行为的时间演化。具体而言，我们采用基于Transformer的选择器，从多样化的策略库中动态激活专门的策略头。为确保高质量训练，我们在种群选择过程中引入了风格约束的效用函数……

    arXiv:2612.40925v1 Announce Type: cross  Abstract: Zero-shot coordination aims to develop agents that can generalize to unseen human partners without relying on human data. To achieve this, Population-Based Training (PBT) has emerged as a prevailing paradigm, which constructs a diverse partner pool via self-play to enhance the agent's robustness. However, existing PBT frameworks often fail in real-world interactions where human partners exhibit non-stationary strategies and dynamic style switching. To address this challenge, we propose Style Adaptive zero-shot coordinatioN (SAN), the first style-aware PBT framework designed for dynamic coordination. SAN incorporates a latent style inference module to capture the temporal evolution of partner behaviors. Specifically, we employ a Transformer-based selector to dynamically activate specialized policy heads from a diverse repertoire. To ensure high-quality training, we introduce a style-constrained utility function during the population see
    
[^73]: 基于结果的强化学习低估了工具使用智能体中核查证据与克制执行罕见禁止行动的价值

    Reinforcement Learning from Outcomes Underpays Checking Evidence and Withholding Rare Forbidden Actions in Tool-Using Agents

    [https://arxiv.org/abs/2612.40924](https://arxiv.org/abs/2612.40924)

    该研究证明了仅基于结果奖励的强化学习会使猜测与核查证据同等有利可图、且罕见的拒绝请求缺乏学习信号，导致工具使用智能体持续出现未经授权的行动，而通过重放工具调用识别有信息量的核查行为并将其插入训练回合可有效缓解这一问题。

    

    受工具使用智能体未经许可擅自行动的报道启发，我们研究了为什么即使训练只奖励合规结果，这类失败仍可能持续存在。在成对模拟中，其中一个记录决定智能体是执行行动还是寻求批准，我们证明了对被拒绝请求的违规率至少等于未经核查就成功完成的授权请求的比例。然而，正确猜测所获得的奖励与基于证据的决策一样多，而罕见的拒绝给智能体提供了很少的学习何时停止的机会。在两种条件下重放相同的工具调用，可以识别出有信息量的核查行为，我们可以奖励这些行为或将它们插入到其他训练回合中。在DojoGrant上，经过调优的组相对策略优化（GRPO）的32次运行中有8次未能持续进行核查，而当我们插入来自同类回合的核查行为后，则没有出现此类情况。将训练中被拒绝请求的比例从一半降至0.05，在跨4个月的所有5种设置中都提高了违规风险。

    arXiv:2612.40924v1 Announce Type: cross  Abstract: Motivated by reports of tool-using agents acting without permission, we study why such failures can persist even when training rewards only compliant outcomes. In paired simulations where one record determines whether to act or seek approval, we prove that the violation rate on denied requests is at least the fraction of authorized requests completed successfully without checking. Yet a correct guess earns as much as a decision based on evidence, and rare denials give the agent few opportunities to learn when to stop. Replaying the same tool calls under both conditions identifies informative checks that we can reward or insert into other training episodes. On DojoGrant, 8/32 runs of tuned Group Relative Policy Optimization (GRPO) failed to check consistently, compared with none when we inserted checks from peer episodes. Reducing the share of denied training requests from half to 0.05 raised violation risk in all 5 settings across 4 mo
    
[^74]: 协同去噪稳定扩散多智能体强化学习中的合作

    Coordinated Denoising Stabilizes Cooperation in Diffusion Multi-Agent Reinforcement Learning

    [https://arxiv.org/abs/2612.40912](https://arxiv.org/abs/2612.40912)

    DiMAC通过去噪过程评论家（DPC）将集中式协调监督注入扩散策略的中间去噪步骤，并结合联盟价值分解与可靠性加权，从而稳定多智能体强化学习中的合作。

    

    扩散策略在合作式多智能体强化学习（MARL）中前景广阔，因为它们能够表示多模态的联合动作分布。然而，现有方法仅监督最终执行的动作，而中间去噪步骤缺乏引导。当智能体各自独立执行去噪过程时，这会导致协调效果不佳。我们提出了DiMAC，这是一种新颖的基于扩散的离线MARL框架，它将集中式协调监督直接注入到去噪过程中。其核心组件是去噪过程评论家（Denoising Process Critic, DPC），该组件根据中间去噪状态对最终协调联合动作的预期贡献来评估这些状态。DiMAC进一步采用联盟价值分解，将集中式过程价值转化为去中心化的智能体级和成对指导信号，并通过可靠性加权来强调更稳定的去噪步骤。这种设计保留了……（摘要原文在此处截断）

    arXiv:2612.40912v1 Announce Type: new  Abstract: Diffusion policies are promising for cooperative multi-agent reinforcement learning (MARL) because they can represent multimodal joint action distributions. However, existing methods supervise only the final executed action, leaving intermediate denoising steps unguided. This causes poor coordination when agents execute their denoising processes independently. We propose DiMAC, a novel diffusion-based offline MARL framework that injects centralized coordination supervision directly into the denoising process. The core component is a Denoising Process Critic (DPC) that evaluates intermediate denoising states according to their expected contribution to the eventual coordinated joint action. DiMAC further employs coalition value decomposition to translate centralized process values into decentralized agent-wise and pairwise guidance signals, along with reliability weighting to emphasize more stable denoising steps. This design preserves the
    
[^75]: 数字第谷：通过主动望远镜观测对AI科学发现能力进行基准测试

    Digital Tycho: Benchmarking scientific discovery by AI through active telescope observations

    [https://arxiv.org/abs/2612.40894](https://arxiv.org/abs/2612.40894)

    该论文提出“数字第谷”基准，要求AI智能体自主选择望远镜观测的时间、地点、指向和放大倍率来观测修改版太阳系，并推断轴倾角、相对质量和引力定律，以评测AI的主动式科学发现能力；结果表明19种智能体配置得分差异悬殊（17.84至87.45），且仅有少数智能体能够识别出力的函数形式。

    

    行星轨迹表隐藏了科学发现工作中的大量内容：决定追踪什么目标以及如何测量其运动。数字第谷要求AI智能体从一颗自转的行星上观测经过修改的太阳系。智能体需要自行选择每次曝光的观测条件（时间、观测地点、指向和放大倍率），并推断出轴倾角、相对质量以及引力定律。在十个固定系统上，一个由人类引导的智能体经过五次提交，得分从79提升至97（满分100）。由此得出两点经验：一幅图像可能仅仅只是确认了目标已经居中，而视差需要通过在两个地点同时指向观测并结合数据才能获得；要排除某个竞争性定律所需的精度，取决于各定律在所选观测条件下预测结果之间的分歧程度。在一项独立的随机化评估中，19种智能体配置的平均得分介于17.84到87.45之间。只有三个配置在识别力的函数形式方面获得了分数。智能体仍然难以找到熟悉的（原文在此处截断）……

    arXiv:2612.40894v1 Announce Type: new  Abstract: A table of planetary trajectories hides much of the work of discovery: deciding what to follow and how to measure its motion. Digital Tycho asks AI agents to observe modified solar systems from a rotating planet. Agents choose the context of each exposure (time, site, pointing and magnification) and infer axial tilt, relative masses and the law of attraction. A human-guided agent improved from 79 to 97 out of 100 over five submissions on ten fixed systems. Two lessons emerged. An image may simply confirm that a target is centred. The parallax then comes from combining simultaneous pointings at two sites. The precision needed to reject a rival law depends on how far the predictions diverge in the chosen context. In a separate randomized evaluation, mean scores for 19 agent configurations ranged from 17.84 to 87.45. Only three earned any credit for identifying the functional form of the force. Agents still struggle to find where familiar p
    
[^76]: 现有实验室仪器如何实现自动驾驶？基于KVM的计算机使用智能体首次探索

    How Can Existing Lab Instruments Become Self-Driving? A First Look at KVM-Based Computer-Use Agents

    [https://arxiv.org/abs/2612.40874](https://arxiv.org/abs/2612.40874)

    该研究首次探索了基于IP-KVM的计算机使用智能体，通过仅观察屏幕画面和模拟键鼠操作即可从外部控制仅有人机界面的现有实验室仪器，无需在离线仪器电脑上安装任何软件，并利用LLM自动生成459个测试任务和LLM裁判来评估智能体的成功率。

    

    自动驾驶实验室旨在通过让AI以闭环方式规划和运行实验来加速科学发现，这要求每台仪器都能被软件控制。现有实验室往往无法满足这一要求，因为许多仪器只能通过供人类使用的图形用户界面（GUI）来操作，而运行该GUI的仪器电脑保持离线状态，无法安装额外的软件。在本工作中，我们探索了完全从外部通过IP-KVM（键盘、视频、鼠标）操作仪器电脑的计算机使用智能体。由于该智能体仅观察HDMI输出并发送USB键盘和鼠标事件，因此无需在仪器电脑上安装任何东西。为了评估这些智能体，一个大语言模型（LLM）根据软件手册生成任务，并由LLM裁判根据录制的操作和屏幕画面判断每次运行是否成功。我们的初步评估涵盖459个基础任务，每个任务对应单个文档。

    arXiv:2612.40874v1 Announce Type: new  Abstract: Self-driving laboratories aim to accelerate scientific discovery by letting AI plan and run experiments in a closed loop, which requires every instrument to be controllable by software. Existing laboratories often fall short of this requirement, because many of their instruments are operated only through a GUI for human use. The instrument PC, which runs the GUI, is kept offline and cannot accept additional software. In this work, we explore computer-use agents that operate an instrument PC entirely from outside through an IP-KVM (keyboard, video, mouse). Because the agent only observes the HDMI output and sends USB keyboard and mouse events, nothing is installed on the instrument PC. To evaluate these agents, a large language model (LLM) generates tasks from software manuals, and an LLM judge decides from the recorded actions and screens whether each run succeeds. Our preliminary evaluation covers 459 basic tasks, each a single document
    
[^77]: DuplexOne：基于单一全双工策略的实时工具使用与计算机操作

    DuplexOne: Real-Time Tool and Computer Use with a Single Full-Duplex Policy

    [https://arxiv.org/abs/2612.40869](https://arxiv.org/abs/2612.40869)

    DuplexOne是一个9.5B参数的全双工多模态模型，首次将连续语音对话、实时屏幕观察、工具调用与GUI控制统一在单一实时时间线上，通过智能体SFT、全双工SFT和闭环在线强化学习三阶段训练，实现了可随时打断、可中途纠错的实时语音驱动计算机操作。

    

    全双工语音模型通过同时倾听、说话和处理打断来实现自然的语音交互，但它们无法调用外部工具或控制实时桌面GUI。相反，工具和GUI代理通常依赖基于轮次的提示，而级联和前后台流水线则难以把握停顿时机，且无法在执行中途可靠地暂停或重定向操作。我们提出了DuplexOne，一个9.5B参数的全双工多模态模型，它在共享的实时时间线上统一了连续语音、实时屏幕观察、工具调用和GUI控制……我们分三个阶段训练该模型：推理增强的智能体监督微调（SFT）用于掌握核心工具调用与计算机操作能力，全双工SFT用于实现直接的实时轮次切换与打断处理，以及在真实Ubuntu桌面上的闭环在线强化学习，以直接优化多步任务执行和基于环境反馈的实时决策。在Full-Du……（摘要至此截断）

    arXiv:2612.40869v1 Announce Type: new  Abstract: Full-duplex speech models enable natural voice interaction by listening, speaking, and handling interruptions simultaneously, yet they cannot call external tools or control a live desktop GUI. Conversely, tool and GUI agents expect turn-based prompts, while cascade and foreground--background pipelines struggle with pause timing and cannot reliably halt or redirect actions mid-execution. We introduce DuplexOne, a 9.5B full-duplex multimodal model that unifies continuous speech, live screen observations, tool invocation, and GUI control on a shared real-time timeline... We train the model in three phases: reasoning-augmented agentic SFT for core tool-calling and computer-use capabilities, full-duplex SFT for direct real-time turn-taking and interruption handling, and closed-loop online reinforcement learning on live Ubuntu desktops to directly optimize multi-step execution and real-time decision making from environment feedback. On Full-Du
    
[^78]: OphENV：VLM智能体会选择性地依赖真实且有缺陷的眼科诊断工具吗？

    OphENV: Do VLM Agents Selectively Rely on Real, Imperfect Ophthalmic Diagnostic Tools?

    [https://arxiv.org/abs/2612.40861](https://arxiv.org/abs/2612.40861)

    OphENV通过258个真实眼科病例连接有缺陷的真实诊断工具，发现九种视觉语言模型智能体均无法有效识别“静默工具失败”，工具带来的正确收益与错误损失基本相互抵消，使用工具并未带来可靠的准确率提升。

    

    视觉语言模型（VLM）智能体越来越多地调用专业工具进行临床诊断，而对它们的评估隐含地假设一次成功的调用就能提供可靠的证据。真实的临床工具打破了这一假设：它们可能返回看似合理、格式正确但实际错误的结果，且不报告任何错误。我们将这类情况称为“静默工具失败”，并探究智能体会拒绝它们还是盲目遵循。我们提出了OphENV，一个眼科智能体环境，将258个经专家审核的医院病例与真实的、有缺陷的诊断工具相连接。通过将每次使用工具的回合与同一模型在同一病例上不使用工具的回合进行配对，OphENV区分了三个问题：智能体是否到达了决定性的工具、是否保留了正确的输出、以及是否能从错误输出中恢复。在九个VLM上的实验表明，工具访问并未带来可靠的准确率提升：正确的输出有帮助，错误的输出有害，而两种效应在很大程度上相互抵消。智能体能够到达决定性工具（摘要在此处截断）。

    arXiv:2612.40861v1 Announce Type: new  Abstract: Vision-language model (VLM) agents increasingly call specialist tools for clinical diagnosis, and their evaluation implicitly assumes that a successful call provides reliable evidence. Real clinical tools break this assumption: they can return plausible, well-formed results that are wrong, without reporting an error. We call these silent tool failures and ask whether agents reject them or follow them. We introduce OphENV, an ophthalmic agent environment that connects 258 expert-reviewed hospital cases to real, imperfect diagnostic tools. By pairing each episode with a no-tool episode of the same model on the same case, OphENV separates three questions: whether the agent reaches the decisive tool, whether it keeps a correct output, and whether it recovers from a wrong one. Across nine VLMs, tool access brings no reliable gain in accuracy. Correct outputs help and wrong outputs hurt, and the two effects largely cancel. Agents reach the dec
    
[^79]: 利用损坏先验处理表格中的数值属性噪声

    Handling Numeric Attribute Noise in Tables with a Corruption Prior

    [https://arxiv.org/abs/2612.40854](https://arxiv.org/abs/2612.40854)

    该论文提出CellPFN方法，通过学习干净表格与损坏过程的显式先验，用仅在合成表格上训练的网络以上下文方式检测真实表格中数值单元格的属性噪声，在53个测试表格上平均优于十四个不具备此类先验的参考方法。

    

    在处理真实表格时，很难事先知道损坏的数值单元格是什么样的。错误值可能是极端值，但也可能是与该行其余部分相矛盾的看似合理的值。在这项工作中，我们提出了一种方法，通过基于干净表格和损坏过程的显式先验来学习检测数值单元格中的属性噪声。一个仅在合成表格上训练的网络近似每个单元格被损坏的后验概率，并以上下文方式应用于新表格，无需拟合。我们考虑了53个测试表格、三组注入机制以及十四个不具备此类先验的参考方法。我们提出的CellPFN在平均水平上优于所有这些方法。在没有各机制族参与训练的网络实验表明，孤立的极端值在很大程度上可以从先验的其余部分迁移，而小扰动、偏移、饱和值以及从其他行复制的值则必须……

    arXiv:2612.40854v1 Announce Type: cross  Abstract: When dealing with real tables, it is difficult to know in advance what a corrupted numeric cell looks like. An erroneous value may be extreme, but it may also be a plausible value that contradicts the rest of its row. In this work, we present an approach that learns to detect attribute noise in numeric cells from an explicit prior over clean tables and corruption processes. A network trained only on synthetic tables approximates the posterior probability that each cell is corrupted, and it is applied to a new table in context, without fitting. We consider 53 test tables, three groups of injected mechanisms and fourteen reference methods without such a prior. The proposal, CellPFN, outperforms all of them on average. Networks trained without each family of mechanisms show that isolated extreme values largely transfer from the rest of the prior, whereas small perturbations, shifts, saturated values and values copied from other rows must 
    
[^80]: 预测异常分数而非信号：用于多元时间序列异常预测的异常未来分数

    Predicting Anomaly Scores, Not Signals: Anomaly Future Score for Multivariate Time Series Anomaly Prediction

    [https://arxiv.org/abs/2612.40842](https://arxiv.org/abs/2612.40842)

    提出异常未来分数（AFS）方法，通过直接预测未来异常分数而非信号值，结合状态检测器与预测检测器的分数，在十五个数据集上无需标签或合成异常即取得最佳异常预测性能。

    

    时间序列异常预测从多元信号的近期历史中估计未来每一步出现异常的可能性。大多数无监督方法通过预测信号的未来值并由此推导风险，而不测量系统当前是否已经表现异常。然而，在用于比较这些方法的基准测试中，大多数异常步骤属于已经开始的异常，并且没有任何方法与保持检测器当前分数这一简单基线进行比较过。在这项工作中，我们提出了异常未来分数，它直接预测未来的异常分数。AFS 将拟合到训练数据的两个状态检测器的预测分数与预测检测器期望得到的分数相加，无需标签或合成异常。在十五个数据集上，AFS 在十二种方法中获得了 VUS-ROC 和逐点 AUC-ROC 的最佳平均排名。将期望的预测分数添加到标准化……

    arXiv:2612.40842v1 Announce Type: cross  Abstract: Time series anomaly prediction estimates, from the recent history of a multivariate signal, how likely each future step is to be anomalous. Most unsupervised methods forecast the future values of the signal and derive the risk from them, without measuring whether the system is already behaving abnormally. However, in the benchmarks used to compare them, most anomalous steps belong to an anomaly that has already started, and no method has been compared with holding the current score of a detector. In this work, we present the Anomaly Future Score (AFS), which predicts the future anomaly score directly. AFS adds the forecast scores of two state detectors fitted to the training data and the score expected from a forecasting detector, without labels or synthetic anomalies. On fifteen datasets, AFS obtains the best average rank among twelve methods in VUS-ROC and point-wise AUC-ROC. Adding the expected forecasting score to the standardised 
    
[^81]: 当多机构数据集聚合掩盖医学影像基础模型中的类捷径行为时

    When Multi-Institutional Dataset Aggregation Masks Shortcut-like Behavior in Foundation Models for Medical Imaging

    [https://arxiv.org/abs/2612.40841](https://arxiv.org/abs/2612.40841)

    该研究揭示了多机构异质数据集的聚合会掩盖基础模型中的类捷径行为——模型嵌入中数据集身份信息远比临床标签信号更易提取，导致分类器在不同数据集间表现出显著差异的错误率、置信度和校准性能。

    

    基础模型在医学影像中的应用日益广泛，然而其在严重领域异质性下的行为仍缺乏充分理解。我们研究了预训练图像编码器作为特征提取器在乳腺X线摄影分类任务中的表现，涵盖十个跨越不同采集流程、人群和地理区域的数据集。在聚合的异构数据上训练的分类器表现出依赖于数据集的失效模式，在不同数据集之间的错误率、置信度和校准性能存在显著差异。在表示层面，数据集身份信息可以很容易地从基础模型嵌入中恢复，而临床标签的可分性较低，表明任务信号与数据集信号的比值较低。这些发现与类捷径行为一致，即与数据集相关的结构比可迁移的临床信号更容易被下游分类器利用。顺序向量分解进一步表明，大部分线性可分……（注：原摘要在此处被截断）

    arXiv:2612.40841v1 Announce Type: new  Abstract: Foundation Models are increasingly used in medical imaging, yet their behavior under severe domain heterogeneity remains poorly understood. We study pretrained image encoders as feature extractors for mammography classification across ten datasets spanning diverse acquisition pipelines, populations, and geographic regions. Classifiers trained on aggregated heterogeneous data exhibit dataset-dependent failure modes, with substantial disparities in error rates, confidence, and calibration across datasets. At the representation level, dataset identity is readily recoverable from Foundation Model embeddings, whereas clinical labels are less separable, indicating a low task-to-dataset signal ratio. These findings are consistent with shortcut-like behavior, where dataset-associated structure is more accessible to downstream classifiers than transferable clinical signal. Sequential vector decomposition further shows that much of the linearly re
    
[^82]: 基于Mamba的信息保留子图学习用于可扩展的交通速度预测

    Information-Preserving Subgraph Learning with Mamba for Scalable Traffic Speed Prediction

    [https://arxiv.org/abs/2612.40837](https://arxiv.org/abs/2612.40837)

    该论文提出将信息保留的子图学习与轻量级状态空间模型Mamba相结合，通过消除交通网络中的冗余空间信息并替代传统循环或注意力架构，实现了高效可扩展的交通速度预测。

    

    准确的交通速度预测是智能交通系统缓解拥堵、经济损失和环境影响的一项基本需求。基于图的模型已展现出强大的预测能力；然而，它们通常在全规模交通图上运行，导致冗余的信息传播和大量的计算开销。此外，近年来方法中模型复杂度的增加并不一定能带来可扩展性或鲁棒性的提升。现有的时空框架主要依赖循环架构（如GRU和LSTM）或基于注意力的Transformer来建模时间依赖关系。然而，将轻量级状态空间模型（如Mamba）集成到基于图的时空学习中仍然具有挑战性。此外，交通网络中通常包含时间模式高度相似的节点，从而产生冗余的空间信息，导致……

    arXiv:2612.40837v1 Announce Type: new  Abstract: Accurate traffic speed prediction is a fundamental requirement for Intelligent Transportation Systems to mitigate congestion, economic losses, and environmental impact. Graph-based models have demonstrated strong predictive capability; however, they often operate on full-scale traffic graphs, leading to redundant information propagation and substantial computational overhead. Moreover, increased model complexity in recent approaches does not necessarily translate to improved scalability or robustness. Existing spatial-temporal frameworks predominantly rely on recurrent architectures such as GRU and LSTM or attention-based transformers to model temporal dependencies. However, integrating lightweight state-space models such as Mamba into graph-based spatial-temporal learning remains challenging. In addition, traffic networks often contain nodes exhibiting highly similar temporal patterns, resulting in redundant spatial information that inc
    
[^83]: TailNLG：一个针对长尾实体言语化的多语言基准测试

    TailNLG: A Multilingual Benchmark Addressing Verbalization of Long-Tail Entities

    [https://arxiv.org/abs/2612.40836](https://arxiv.org/abs/2612.40836)

    本文开展了首个针对Data-to-Text生成中长尾实体言语化的系统研究，构建了基于Wikidata的多语言基准TailNLG（涵盖英语、意大利语和西班牙语），并揭示了大型语言模型在罕见实体言语化上存在质量下降的偏差问题。

    

    结构化知识的自动言语化是让非专业用户能够访问知识图谱并支持检索增强生成系统的一项关键任务。尽管Data-to-Text生成的最新进展提升了多语言覆盖能力，但对罕见实体（通常称为长尾实体）言语化中潜在偏差的关注却很少。在本工作中，我们对Data-to-Text生成中的长尾实体进行了首次系统性研究。我们提出了TailNLG，一个基于Wikidata构建的、涵盖英语、意大利语和西班牙语的新多语言基准，其中包含不同流行程度的实体。我们在零样本和少样本设置下评估了三个不同系列的大型语言模型，并比较了它们在罕见实体与常见实体上的表现。我们的结果表明，大型语言模型在处理包含长尾实体的数据单元时，往往会产生质量较低的言语化结果。

    arXiv:2612.40836v1 Announce Type: cross  Abstract: Automatic verbalization of structured knowledge is a key task for making knowledge graphs accessible to non-expert users and supporting Retrieval-Augmented Generation systems. Although recent advances in Data-to-Text generation have improved multilingual coverage, little attention has been paid to potential biases in the verbalization of rare entities, frequently known as long-tail entities. In this work, we present the first systematic study of long-tail entities in Data-to-Text generation. We introduce TailNLG, a new multilingual benchmark in English, Italian, and Spanish, built from Wikidata and covering entities with varying levels of popularity. We evaluated three different families of large language models in zero-shot and few-shot settings and compared their performance on rare versus common entities. Our results show that large language models (LLMs) tend to produce lower-quality verbalizations for data units containing long-ta
    
[^84]: WorldPACE：面向可靠世界建模的物理对齐后训练框架

    WorldPACE: Physically Aligned Post-Training for Reliable World Modeling

    [https://arxiv.org/abs/2612.40834](https://arxiv.org/abs/2612.40834)

    WorldPACE是一个面向世界模型的后训练框架，通过价值引导的校准和物理对齐的自强制训练，使模型预测与真实且物理可行的动力学保持一致，从而解决世界模型在接触动力学、物体状态转换等方面的物理幻觉问题。

    

    世界模型正迅速成为具身智能的基础，能够对候选的机器人行为进行模拟与评估。然而，感知上逼真的预测并不保证物理上的保真性：当前模型经常在接触动力学、物体状态转换以及任务执行边界方面产生幻觉。现有方法对真实动力学如何演化提供的监督有限，对物理一致性的约束也不充分。因此，我们提出WorldPACE，一个用于构建可靠世界模型的后训练框架，使未来预测与一致且物理可行的动力学对齐。具体而言，为确保对物理一致性的有效增强，WorldPACE执行价值引导的校准，引导一个冻结的策略进行不同的交互，以校准相应的物理结果。此外，我们通过物理对齐的自强制机制训练世界模型，以消除预测偏差，同时基于真实交互信号进行约束。

    arXiv:2612.40834v1 Announce Type: cross  Abstract: World models are rapidly emerging as a foundation for embodied intelligence, enabling candidate robot behaviors to be simulated and evaluated. However, perceptually realistic prediction do not guarantee physically fidelity: current models frequently hallucinate contact dynamics, object state transitions, and task execution boundaries. Existing methods provide limited supervision of how real dynamics evolve and insufficiently constrain physical consistency. Therefore, we present WorldPACE, a post-training framework for reliable world models to align future prediction with consistent and physically feasible dynamics. Specifically, to ensure effective enhancement on physical consistency, WorldPACE perform value-guided calibration, which steers a frozen policy toward different interactions to calibrate corresponding physical outcomes. Furthermore, we train the world model via aligned self-forcing to eliminate prediction bias, while grounde
    
[^85]: 解释的谱理论：连接SHAP值与形式化解释

    A Spectral Theory of Explanations: Connecting SHAP Values with Formal Explanations

    [https://arxiv.org/abs/2612.40833](https://arxiv.org/abs/2612.40833)

    该论文构建了一个统一的谱理论框架，通过傅里叶分析将SHAP值与溯因解释等形式化解释概念联系起来，揭示其分歧源于对相同谱项的不同组合方式，并为无关特征的SHAP值给出了界（对决策树和多数投票树集成具有维度无关保证）。

    

    近期的研究工作推导出了SHAP值的闭式表达式，其基于布尔函数的Walsh-Hadamard表示。受这一联系的启发，我们开发了一个统一的谱框架，用于比较以根本不同方式定义的各类解释概念，包括SHAP值、溯因解释以及形式化特征无关性。我们将布尔分类器表示为符号函数，并利用其傅里叶展开以一门共同的语言来表达这些概念；在全文中，SHAP指在均匀背景分布下的干预式SHAP。这一框架揭示了它们的分歧源于组合相同谱项的不同方式：SHAP按交互的阶数重新加权，而无关性则由精确相消所主导。该框架给出了无关特征的SHAP值的界，并为决策树和多数投票树集成提供了与维度无关的保证。我们进一步表明……（原文摘要在此处截断）

    arXiv:2612.40833v1 Announce Type: new  Abstract: Recent work has derived a closed-form expression for SHAP values in terms of the Walsh-Hadamard representation of Boolean functions. Motivated by this connection, we develop a unified spectral framework for comparing explanation notions defined in fundamentally different ways, including SHAP values, abductive explanations, and formal feature irrelevance. We represent Boolean classifiers as sign functions and use their Fourier expansions to express these notions in a common language; throughout, SHAP denotes interventional SHAP under a uniform background distribution. This reveals that their disagreement arises from different ways of combining the same spectral terms: SHAP reweights interactions by their order, whereas irrelevance is governed by exact cancellations. The framework yields bounds on the SHAP value of an irrelevant feature, with dimension-free guarantees for decision trees and majority-vote tree ensembles. We further show tha
    
[^86]: 视觉安全对齐真的需要图像吗？

    Are Images Necessary for Visual Safety Alignment?

    [https://arxiv.org/abs/2612.40825](https://arxiv.org/abs/2612.40825)

    本文发现文本比图像更能可靠地表达安全相关条件，且安全查询表示中格式差异的影响大于模态差异，从而挑战了视觉安全对齐必须依赖安全训练图像的假设。

    

    视觉语言模型（VLM）的视觉安全对齐通常依赖于安全训练图像。相比之下，人们普遍认为纯文本训练难以迁移到视觉输入上，除非借助额外机制来弥合视觉与文本之间的模态鸿沟。本文提出了两项促使我们重新审视这一假设的发现。首先，我们发现文本比图像更能可靠地指定与安全相关的条件。随着安全规则的演变，文本描述可以通过简单的修改进行精确更新，而检索或生成的图像通常会遗漏或扭曲关键的安全细节。其次，在VLM对安全查询的表示中，查询格式差异似乎比模态差异更为重要。对于内容等效的查询，格式相似的文本输入和图像输入的表示，比同模态但格式不同的两个输入的表示更为接近。基于这些发现，我们提出了……

    arXiv:2612.40825v1 Announce Type: new  Abstract: Visual safety alignment for vision-language models (VLMs) typically relies on safety training images. Text-only training, by contrast, is widely assumed to transfer poorly to visual inputs without extra mechanisms to bridge the modality gap between vision and text. Here we present two findings that motivate us to rethink this assumption. First, we find that text specifies safety-relevant conditions more reliably than images. As safety rules evolve, a textual description can be updated precisely through simple modifications, whereas retrieved or generated images usually omit or distort critical safety details. Second, the query format gap seems more important than the modality gap in the VLM representations of safety queries. For queries with equivalent content, a text input and an image input with a similar format have closer representations than two inputs of the same modality with different formats. Based on these findings, we propose 
    
[^87]: 大语言模型会像人类一样开启谈判吗？开局行为、锚定效应与去偏

    Do LLMs Open Negotiations Like Humans? Opening Behavior, Anchoring, and Debiasing

    [https://arxiv.org/abs/2612.40817](https://arxiv.org/abs/2612.40817)

    该研究用八个大语言模型大规模复现并扩展三项人类谈判实验（近1.9万次运行），发现LLM虽能重现人类谈判的关键行为模式（如开局报价、还价与最终协议之间的关系），但其开局行为与人类显著不同——首轮报价往往比人类更激进，且推理配置与显式锚定警告会影响其表现。

    

    大语言模型（LLMs）在谈判中表现出类似锚定效应的现象，但它们会像人类一样开启谈判吗？推理能力与锚定警告又如何影响它们的行为？我们使用八个大语言模型复现并扩展了三项已发表的人类谈判实验，共计10,080次个体决策运行和8,640次自主谈判。我们考察了LLM如何发起谈判、如何回应开局报价与还价，以及如何进行后续让步。我们将这些行为与人类基准进行比较，并研究了推理配置和显式锚定警告的影响。LLM重现了人类谈判行为中的若干既定模式，包括开局报价、还价与最终协议之间的关系。然而，它们的开局行为存在显著差异：当被要求做出首个报价时，LLM往往采取比人类更有野心（更激进）的立场，而在对话式谈判中……（摘要在此处被截断）

    arXiv:2612.40817v1 Announce Type: new  Abstract: Large language models (LLMs) exhibit anchoring-like effects in negotiation, but do they open negotiations as humans do? And how do reasoning and anchoring warnings affect their behavior? We replicate and extend three published human negotiation experiments using eight LLMs, comprising 10,080 individual-decision runs and 8,640 autonomous negotiations. We examine how LLMs initiate negotiations, respond to opening offers and counteroffers, and make subsequent concessions. We compare these behaviors with human benchmarks and investigate the effects of reasoning configurations and explicit anchoring warnings. LLMs reproduce several established patterns of human negotiation behavior, including relationships between opening offers, counteroffers, and final agreements. Yet their opening behavior differs substantially. When instructed to make a first offer, LLMs often adopt more ambitious positions than humans, whereas in conversational negotiati
    
[^88]: 元认知思考：大语言模型中探索-利用权衡的再平衡

    Thinking with Metacognition: Rebalanced Exploration-Exploitation in LLMs

    [https://arxiv.org/abs/2612.40806](https://arxiv.org/abs/2612.40806)

    该研究通过计算模型在多臂老虎机任务中对比十个LLM与人类的选择行为，发现LLM因对价值过度敏感而探索不足，且原生推理模式会加剧这一失衡，揭示了LLM与人类在认知决策机制上的本质差异。

    

    尽管大语言模型（LLM）的推理能力近期取得了进展，但它们在面对探索-利用（EE）困境时常常表现出贪婪行为，在仍存在大量不确定性的情况下过早地锁定估计价值最高的选项。为了探究其潜在机制，我们改编了一个计算模型，在三个多臂老虎机任务设定中量化LLM的选择行为，并以人类表现作为参照。通过对十个LLM的分析，我们发现对价值的显著更高敏感性是LLM与人类最关键的区别所在，而人类会更频繁地进行探索。此外，原生推理（即Thinking模式）通常会引发或加剧这种差异，这表明人类与LLM在认知和决策过程上存在实质性不同。因此，我们对推理轨迹进行了进一步分析，揭示LLM经常将价值比较直接转化为决策……（原文摘要至此截断）

    arXiv:2612.40806v1 Announce Type: new  Abstract: Even with recent advances in reasoning capabilities, large language models (LLMs) often exhibit greedy behavior when faced with the exploration$\unicode{x2013}$exploitation (EE) dilemma, prematurely committing to the option with the highest estimated value despite substantial remaining uncertainty. To investigate the underlying mechanisms, we adapt a computational model to quantify LLM choice behavior across three bandit settings with human reference. Across ten LLMs, we find that markedly greater sensitivity to value is what most distinguishes LLMs from humans, who engage in exploration more frequently. Moreover, native reasoning (i.e., Thinking mode) is generally found to give rise to or exacerbate this difference, suggesting that humans and LLMs differ substantially in their cognitive and decision-making processes. We therefore conduct further analysis of reasoning traces, revealing that LLMs frequently translate value comparisons dir
    
[^89]: Manushya-7B：印地语全双工口语对话模型

    Manushya-7B: Full-Duplex Spoken Dialogue in Hindi

    [https://arxiv.org/abs/2612.40799](https://arxiv.org/abs/2612.40799)

    该论文证明说话人分离的网络音频可替代昂贵的原生双通道录音作为主要训练数据，仅用约600 GPU小时便训练出印地语全双工语音对话模型Manushya-7B，其性能可与基于26,000小时原生录音训练的公开模型相媲美。

    

    全双工语音模型能够在说话的同时进行聆听，但迄今为止，为新语言构建此类模型仍需要数千小时原生录制的双通道对话。我们证明，经过说话人分离处理的网络音频可以替代性地作为主要训练来源。我们的数据策展流程将采用知识共享许可的YouTube录音转换为16,503小时的说话人分离、词级对齐的印地语对话数据，共477,387个片段。基于该语料库，我们训练了Manushya-7B，这是一个基于Moshi的77亿参数模型，拥有32,000词元的印地语词表，经过一个epoch的预训练（约67亿监督词元），并在150小时原生双通道IndicVoices对话上进行微调，在单节点上仅耗费约600个H200 GPU小时。在与Human-1（一个基于约26,000小时原生录音训练的公开印地语模型）在相同输入、解码与流式传输框架下的配对比较中，Manushya-7B在95.0%的背景反馈场景中让用户保持话轮……

    arXiv:2612.40799v1 Announce Type: new  Abstract: Full-duplex speech models listen while they speak, but building one for a new language has so far required thousands of hours of natively recorded two-channel conversation. We show that speaker-separated web audio can serve as the main training source instead. Our curation pipeline turns Creative Commons-licensed YouTube recordings into 16,503 hours of speaker-separated, word-aligned Hindi dialogue in 477,387 clips. On this corpus we train Manushya-7B, a 7.7 billion-parameter Moshi-based model with a 32,000-token Hindi vocabulary, pretrained for one epoch (about 6.7 billion supervised tokens) and finetuned on 150 hours of native two-channel IndicVoices conversation, in about 600 H200 GPU-hours on a single node. In a paired comparison under identical inputs, decoding and streaming harness with Human-1, the public Hindi model trained on about 26,000 hours of native recordings, Manushya-7B lets the user keep the floor in 95.0\% of backchann
    
[^90]: ORIGIN-0：拥抱以动作为中心的物理AI预训练

    ORIGIN-0: Embracing Action-Centric Physical AI Pretraining

    [https://arxiv.org/abs/2612.40796](https://arxiv.org/abs/2612.40796)

    该论文提出以动作为中心的RAW（表征-动作-世界）学习范式，通过在潜空间中对物理交互序列进行自监督下一潜变量预测并仅解码动作，统一了表征学习、世界建模与策略预训练，为可扩展的物理AI奠定基础。

    

    虽然多模态大语言模型（MLLMs）已经在数字世界中解锁了规模化能力，但通向物理智能的道路仍然碎片化地分散在视觉-语言-动作模型、世界-动作模型和动作条件世界模型之间。在这种碎片化背后潜藏着一个基础性问题：什么样的学习目标和架构能够使物理AI实现规模化？正如以语言为中心的下一词预测支撑着多模态大语言模型一样，本研究为物理智能探索了同样的理念，即以动作为中心的学习。通过对物理交互序列进行自监督的下一潜变量预测，同时仅解码动作而不生成像素，一个自成一体的目标函数在潜空间中统一了表征学习、世界建模和策略预训练——我们将这一范式称为表征-动作-世界（RAW）学习。实现这一原理需要一种超越数字AI抽象的物理原生架构。

    arXiv:2612.40796v1 Announce Type: new  Abstract: While multimodal large language models (MLLMs) have unlocked scaling in the digital world, the path toward physical intelligence remains fragmented across vision-language-action models, world-action models, and action-conditioned world models. Beneath this fragmentation lies a foundational question: what learning objective and architecture make Physical AI scalable? Just as language-centric next-token prediction underpins MLLMs, this research explores the same rationale for physical intelligence, i.e., action-centric learning. Through self-supervised next-latent prediction over physical interaction sequences while decoding actions alone without pixel generation, a self-contained objective unifies representation learning, world modeling, and policy pretraining in latent space---a paradigm we term Representation-Action-World (RAW) learning. Realizing this principle demands a physics-native architecture beyond the abstractions of Digital AI
    
[^91]: 重写攻击面：查询重写如何放大检索增强智能体中的知识提取

    Rewriting the Attack Surface: How Query Rewriting Amplifies Knowledge Extraction in Retrieval-Augmented Agents

    [https://arxiv.org/abs/2612.40789](https://arxiv.org/abs/2612.40789)

    该论文发现，RAG系统中旨在提升检索质量的查询重写策略（如Query2doc、HyDE、Iter-RetGen、RAG-Fusion），在对抗性交互下会无意中放大外部知识泄露，从而扩大了系统的攻击面。

    

    检索增强生成（RAG）日益被生成式AI智能体用于在执行动作或生成响应之前访问外部信息。在这类工作流程中，查询重写通常被用于通过对用户查询进行重新表述来改进检索效果，从而影响检索到的内容以及进入智能体上下文的信息。这引出了一个重要的安全问题：为改进检索而设计的查询重写，是否会在对抗性交互下无意中增加外部知识的暴露？在本文中，我们研究了查询重写对黑盒RAG知识提取的影响。具体而言，我们在四个知识领域和五种LLM骨干模型上，考察了四种具有代表性的查询重写策略：Query2doc、HyDE、Iter-RetGen和RAG-Fusion。我们的结果表明，查询重写虽然最初是为了提升检索质量而设计的，但会在检索和生成两个阶段放大知识泄露。

    arXiv:2612.40789v1 Announce Type: new  Abstract: Retrieval-Augmented Generation (RAG) is increasingly used by generative AI agents to access external information before taking actions or producing responses. In these workflows, query rewriting is commonly used to improve retrieval by reformulating user queries, thereby affecting what information is retrieved and included in the agent's context. This raises an important safety question: can query rewriting designed to improve retrieval unintentionally increase the exposure of external knowledge under adversarial interactions? In this paper, we study the impact of query rewriting on black-box RAG knowledge extraction. Specifically, we examine four representative query rewriting strategies, Query2doc, HyDE, Iter-RetGen, and RAG-Fusion, across four knowledge domains and five LLM backbones. Our results show that query rewriting, although originally designed to improve retrieval quality, can amplify knowledge leakage at both retrieval and ge
    
[^92]: 大语言模型

    Large Language Models

    [https://arxiv.org/abs/2612.40786](https://arxiv.org/abs/2612.40786)

    本书源自伊朗沙希德·贝赫什提大学的大语言模型本科课程讲义，系统整理了该领域的大量教学内容。

    

    本书源于《大语言模型》课程的讲义，该课程是伊朗德黑兰沙希德·贝赫什提大学数学科学学院计算机与数据科学系开设的一门本科课程。由于这些讲义最终涵盖了大量的内容，作者决定将其整理成书。

    arXiv:2612.40786v1 Announce Type: new  Abstract: This book grew out of the lecture notes for the course \emph{Large Language Models}, an undergraduate course offered in the Department of Computer and Data Science, Faculty of Mathematical Science, Shahid Beheshti University, Tehran, Iran. Because the notes ended up covering a large amount of material, I decided to turn them into a book.
    
[^93]: AHR-MBConv-UNet：通过自适应预处理与HRM-GAN图像合成实现多任务乳腺病灶分割与分类

    AHR-MBConv-UNet: Multi-Task Breast Lesion Segmentation and Classification via Adaptive Preprocessing and HRM-GAN Synthesis

    [https://arxiv.org/abs/2612.40784](https://arxiv.org/abs/2612.40784)

    该论文提出一种端到端多任务乳腺病灶分割与分类框架，融合肿瘤感知自适应预处理、含高分辨率MBConv块的AHR-MBConv-UNet模型，以及可合成万张逼真图像以缓解数据稀缺的HRM-GAN，显著提升了病灶对比噪声比与图像质量。

    

    乳腺癌仍然是全球女性中最常诊断出的癌症之一，也是癌症相关死亡的主要原因，因此早期且准确的检测对于提高生存率至关重要。我们提出了一个稳健的端到端框架，包含三个新颖组件：(i) 肿瘤感知的自适应预处理流程；(ii) 采用高分辨率MBConv（HR-MBConv）块的AHR-MBConv-UNet模型；(iii) HRM-GAN，一种基于高分辨率MBConv的生成对抗网络，可合成10,000张逼真图像以解决数据稀缺问题。预处理流程执行感知去重（pHash，去除137张重复图像）、以病灶为中心的自适应边距ROI裁剪（将背景比例从68.4%降至11.2%）、ROI受限的CLAHE、抗锯齿超分辨率以及严格的两阶段强度归一化。该阶段使病灶对比噪声比提升了126%，SSIM提升了16.2%，PSNR提升了3[摘要在此处被截断]。

    arXiv:2612.40784v1 Announce Type: new  Abstract: Breast cancer remains one of the most commonly diagnosed cancers among women worldwide and a leading cause of cancer-related mortality, making early and accurate detection essential for improving survival. We present a robust end-to-end framework comprising three novel components: (i) a tumor-aware adaptive preprocessing pipeline, (ii) the AHR-MBConv-UNet model with high-resolution MBConv (HR-MBConv) blocks, and (iii) HRM-GAN, a high-resolution MBConv-based generative adversarial network that synthesizes 10,000 realistic images to address data scarcity.   The preprocessing pipeline performs perceptual deduplication (pHash, with 137 duplicates removed), lesion-centric adaptive-margin ROI cropping (reducing the background ratio from 68.4% to 11.2%), ROI-restricted CLAHE, anti-aliased super-resolution, and rigorous two-stage intensity normalization. This stage improves the lesion contrast-to-noise ratio by 126%, SSIM by 16.2%, and PSNR by 3
    
[^94]: PlayForge：面向端到端游戏创建的多模态智能体测试时训练

    PlayForge: Test-Time Training of Multimodal Agents for End-to-End Game Creation

    [https://arxiv.org/abs/2612.40781](https://arxiv.org/abs/2612.40781)

    该论文提出PlayForge框架，通过在线测试时训练（PlayRoute的轻量MoE路由器训练与ReWire的回放奖励拓扑优化），使多模态智能体能够在2D/3D端到端游戏创建中高效定位短暂视觉缺陷并自主修复，避免破坏已有功能与大量token消耗。

    

    大语言模型（LLM）智能体在自动化游戏创建中展现出强大潜力。然而，现有方法大多依赖基于提示驱动的多智能体流水线（其视觉感知被冻结、审查顺序固定），或仅在部署前训练的静态策略。面对未见过的游戏，即使是前沿的编码循环也难以在不消耗大量token预算的情况下，在冗长的游戏测试视频中定位短暂的视觉缺陷，并且在盲目多轮修复时常常破坏原本正常的功能。为克服这些局限，我们提出了PlayForge——一个面向2D与3D环境端到端游戏创建的在线测试时训练框架。从游戏引导的初始构建出发，PlayRoute在一个轻量级的3B激活参数本地选择器上进行在线MoE路由器训练，仅根据智能体检查轨迹更新0.06%的门控权重，以提取诊断性关键帧。随后ReWire在一个可学习的属性化r……（原文摘要在此处截断）

    arXiv:2612.40781v1 Announce Type: new  Abstract: Large language model (LLM) agents have shown strong potential in automated game creation. However, existing methods mostly rely on prompt-driven multi-agent pipelines with frozen visual perception and fixed review orders, or static policies trained only before deployment. On an unseen game, even frontier coding loops struggle to locate brief visual bugs in long playtest videos without burning massive token budgets, and often break working features during blind multi-round repair. To overcome these limitations, we present PlayForge, an online test-time training framework for end-to-end game creation across 2D and 3D environments. Starting from a play-guided initial build, PlayRoute performs online MoE router training on a lightweight 3B-active local selector, updating only 0.06% gating weights from agent inspection traces to extract diagnostic frames. ReWire then performs replay-rewarded topology optimization over a learnable attributed r
    
[^95]: 换种问法，判决不同：改述如何左右大型语言模型的商业判断

    Ask It Differently, Get a Different Verdict: How Rewording Steers the Business Judgments of Large Language Models

    [https://arxiv.org/abs/2612.40778](https://arxiv.org/abs/2612.40778)

    该论文通过一项包含32万次调用的大规模预注册实验发现，在事实不变的前提下仅改变提问措辞，就能显著改变20个大语言模型商业判断的倾向——最有利与最不利改述之间的中位数差距达39个百分点，且全部模型均受影响，表明措辞是操控LLM商业判断的一个隐藏杠杆。

    

    语言模型的商业判断是否取决于问题的表述方式？在一项预注册实验中，20个模型接受了八项开放式商业判断，每项判断以10种保留事实的英文改述和10种意大利语改述呈现，每种改述重复100次（共计320,000次调用）。在61%的“模型-场景-语言”组合单元中，改述使有利判决的比例发生了超出抽样噪声的变化，达到了预注册的判定标准（H1）；最有利改述与最不利改述之间的中位数差距为39个百分点，而噪声所能解释的预期差距仅为13个百分点；交叉随机效应模型在全部20个模型中都发现了措辞效应。语言效应是特异性的而非系统性的（H2未获支持），较新的模型也并未表现出更强的稳健性，尽管无法确立等效性（H3结论不确定）。探索性分析表明，措辞是一个隐藏的杠杆。在某模型上最有利的改述会使有利判决的比例……（原文摘要至此截断）

    arXiv:2612.40778v1 Announce Type: new  Abstract: (1665 caratteri; limite 1920) Do language models' business judgments depend on how the question is phrased? In a preregistered experiment, 20 models received eight open business judgments, each in ten fact-preserving rewordings in English and ten in Italian, 100 times per rewording (320,000 calls). Rewordings changed the rate of favourable verdicts beyond sampling noise in 61% of model-scenario-language units, meeting the preregistered criterion (H1); the median gap between the most and the least favourable rewording was 39 percentage points, against 13 expected from noise, and a crossed random-effects model found wording effects in all 20 models. Language effects were specific rather than systematic (H2 not supported), and newer models were not more robust, although equivalence could not be established (H3 inconclusive). Exploratory analyses show that wording is a hidden lever. The rewording most favourable on one model raised the favou
    
[^96]: 本体论边界：测量企业级大语言模型智能体评估所能检测的错误范围

    The Ontology Bound: Measuring What Evaluations of Enterprise LLM Agents Can Detect

    [https://arxiv.org/abs/2612.40776](https://arxiv.org/abs/2612.40776)

    提出“本体论边界”概念——评估只能检测其本体论所能描述的错误——并开发开源工具Evalogy，从类型化本体论自动生成企业LLM智能体测试套件，实现评估检测能力损失的量化测量。

    

    针对语言模型智能体在企业数据上的基准测试是手工编写的，很快就会饱和，并且不会说明它们能够检测哪些错误。我们认为这种检测能力是由评估所构建的本体论固定的，并提出了“本体论边界”概念：一个评估只能检测到其本体论能够描述的智能体错误。Evalogy 是一个开放工具，它通过固定规则从结构、行为和治理的类型化本体论中推导出测试套件，生成一个具有字段级数据血缘的合成组织，并对智能体进行确定性评分，为每一次失败提供原因。由于简化、过时或由智能体构建的本体论所生成的测试套件是参考套件的一个子集，因此丢失的检测项可以在一次存储的运行中对照随机移除控制组进行测量，类似于变异分析方法。在一个手工编写的先前测试套件上，17个模型分支中有8个达到了100%的严格通过率³，且前九名之间没有显著差异。在一个包含299个探针的推导

    arXiv:2612.40776v1 Announce Type: new  Abstract: Benchmarks for language-model agents on enterprise data are hand-written, saturate quickly, and do not state which errors they can detect. We argue that this capability is fixed by the ontology an evaluation is built from, and formulate the ontology bound: an evaluation detects only the agent errors its ontology can describe. Evalogy, an open instrument, derives test suites by fixed rules from a typed ontology of structure, behaviour and governance, generates a synthetic organisation with field-level lineage, and grades agents deterministically, with a cause for every failure. Because the suite of a reduced, outdated or agent-built ontology is a restriction of the reference suite, lost detections are measured on one stored run against random-removal controls, as in mutation analysis. On a hand-written predecessor suite, 8 of 17 model arms reach 100% strict pass^3 and no pair among the top nine differs significantly. On a 299-probe derive
    
[^97]: PlantTaxa：一种基于深度学习与环境智能的智能情境感知植物病害诊断与农业咨询框架

    PlantTaxa: An Intelligent Context-Aware Plant Disease Diagnosis and Agricultural Advisory Framework Using Deep Learning and Environmental Intelligence

    [https://arxiv.org/abs/2612.40773](https://arxiv.org/abs/2612.40773)

    提出了PlantTaxa智能框架，融合ResNet50视觉特征提取、持续同调拓扑表示与图神经网络三种特征学习组件进行植物病害诊断，并结合气象数据与AI辅助养护建议，实现情境感知的农业决策支持。

    

    植物病害对农业生产率构成严重威胁，凸显了准确病害检测和易于获取的决策支持资源的必要性。本研究提出了PlantTaxa，一个结合植物病害分类、环境情境和农业决策辅助的AI驱动平台。所提出的技术包含三个互补的特征学习组件：用于视觉特征提取的ResNet50、用于拓扑表示的持续同调（PH），以及用于学习图像数据中空间相关性的图神经网络（GNN）。该模型通过融合所获得的表示来预测植物病害类别。除了图像分类之外，PlantTaxa还整合了气象数据和AI辅助的植物养护建议，以促进情境感知的决策。该框架旨在评估分类性能、计算成本和系统功能等方面。

    arXiv:2612.40773v1 Announce Type: cross  Abstract: Plant diseases pose a serious threat to agricultural productivity, highlighting the necessity of accurate disease detection and easily accessible decision-support resources. This study presents PlantTaxa, an AI-powered platform that combines plant disease categorization, environmental context, and agricultural decision assistance. The proposed technique comprises three complementary feature-learning components: ResNet50 for visual feature extraction, persistent homology (PH) for topological representation, and a graph neural network (GNN) for learning spatial correlations in image data. The model predicts plant disease classes by fusing the obtained representations. In addition to classifying images, PlantTaxa incorporates meteorological data and AI-assisted plant care recommendations to facilitate context-aware decision-making. The framework aims to assess classification performance, computational cost, and system functioning, in addi
    
[^98]: 关卡全绿：LLM早期产品创新引擎中自动化检查的捕捉与遗漏

    All Gates Green: What Automated Checks Catch and Miss in an LLM Engine for Early-Stage Product Innovation

    [https://arxiv.org/abs/2612.40769](https://arxiv.org/abs/2612.40769)

    研究表明，即使多步骤LLM产品创新引擎的所有自动化关卡全部通过，报告仍可能包含46处经核实的错误（其中17处足以改变读者决策），自动化关卡虽能捕获大部分形式与存在性故障，却难以发现实质性内容错误，因此“关卡全绿”并不等于结论可靠。

    

    多步骤LLM系统如今可以自主研究市场、生成产品概念、对概念进行排序并撰写报告，几乎无需人工监督。其开发者在各步骤之间加入了自动化关卡，而一次所有关卡均通过的运行，很容易被解读为一次结论可靠的运行。我们在一个用于早期产品创新的实际引擎中检验了这种解读，借助其运行日志、两份已完成的报告以及故障注入方法。在六次运行中，关卡共返回结果765次，退回工作81次，主要针对缺失或格式错误的条目。随后，我们审计了两份通过了所有已运行阻断性关卡的报告。两位LLM审计员标记了59项声明，第二个LLM则依据该次运行自身的记录逐项核查这些标记，确认了46处错误，其中17处严重到足以改变读者据此采取的行动。在故障注入研究中，已部署的关卡捕获了691个形式或存在性故障中的629个，例如被篡改的引文或证据中未知的来源标识符。

    arXiv:2612.40769v1 Announce Type: new  Abstract: Multi-step LLM systems now research a market, generate product concepts, rank them and write the report with little supervision. Their builders add automated gates between steps, and a run in which every gate passes is easily read as a run whose conclusions hold. We examine that reading in a working engine for early-stage product innovation, using its logs, two of its finished reports and fault injection. Across six runs the gates returned results 765 times and sent work back 81 times, mostly for missing or malformed items. We then audited two reports that had passed every blocking gate that ran. Two LLM auditors flagged 59 claims. A second LLM checked each flag against the run's own records and confirmed 46 errors, 17 of them serious enough to change what a reader would do. In the injection study the deployed gates caught 629 of 691 faults of form or existence, such as an altered quotation or an unknown source identifier in the evidence
    
[^99]: 循环还是询问？决策模型应将额外计算花费在何处

    Loop or Ask? Where Decision Models Should Spend Extra Compute

    [https://arxiv.org/abs/2612.40766](https://arxiv.org/abs/2612.40766)

    论文在需要不同组合方式的精确决策任务上比较了“循环”（重复运行层）、“询问”（逐个查找并组合事实）和生成token推理三种增加计算的方式，发现循环主要提升事实读取能力而询问更能修复事实组合能力，从而指明了决策模型额外计算应投入的方向。

    

    决策模型在单次前向传播中从关于文本状态的问题的各个选项中做出选择，而不生成文本。它们速度快，但在需要组合状态中多个事实的决策上常常失败。一个决策包含两个部分：读取事实和组合事实。我们探究三种增加计算的方式各自修复的是哪一部分：循环，即多次运行模型的层；询问，即运行决策的分解过程，让模型每次查找一个事实并组合这些答案；以及在生成的token中进行推理。我们在三族具有精确答案的决策上进行比较，每种决策需要一种组合方式（按优先级顺序检查的规则、一串链接构成的链条以及在打滑的FrozenLake上进行规划），并使用已发布的循环决策模型在文本游戏ALFWorld的决策上进行比较。循环主要改善读取：在单一事实上的准确率随着……的数量急剧上升

    arXiv:2612.40766v1 Announce Type: new  Abstract: Decision models choose among the options of a question about a text state in a single forward pass, without generating text. They are fast but often fail on decisions that require combining several facts of the state. A decision has two parts, reading the facts and combining them, and we ask which part each of three ways of spending more compute repairs: loop, which runs the model's layers several more times; ask, which runs a decomposition of the decision, a procedure that has the model look up one fact at a time and combines the answers; and reasoning in generated tokens. We compare them on three families of decisions with exact answers, each needing one kind of combination (rules checked in order of priority, a chain of links, and planning on slippery FrozenLake), and on decisions from the text game ALFWorld, using released looped decision models. Loops mainly improve reading: accuracy on single facts rises steeply with the number of 
    
[^100]: 数据流能否跨系统被追踪与治理？面向数字公共基础设施、分布式系统与AI代理的可互操作数据流协议

    Can Data Flows Be Tracked and Governed Across Systems? Towards an Interoperable Data Flow Protocol for Digital Public Infrastructures, Distributed Systems and AI Agents

    [https://arxiv.org/abs/2612.40764](https://arxiv.org/abs/2612.40764)

    该论文借鉴HTTP与UPI的互操作理念，提出一种统一的数据流协议，使数字公共基础设施、分布式系统与AI代理等独立系统能够围绕“同意”实现可追踪、可治理的跨境数据交换。

    

    个人数据在跨组织、跨境，以及日益增多的AI代理和模型之间被共享，其所适用的法律因司法辖区和行业而异，但都共享一个共同基础：声明的目的、合法的依据、撤回的权利以及问责机制。诸如HTTP和印度统一支付接口（UPI）等协议表明，共享的规范能够使独立开发的系统和应用之间实现互操作性。我们针对以同意为约束的数据交换提出了类似的方法，使可互操作的数据交换平台、数据控制者、处理者和接收者能够在数字公共基础设施（DPI）生态系统中实施统一的数据流协议，其中包括涉及AI驱动的数据处理与数据派生的系统。我们将“同意”视为与我们所拥有的数据相关联的一种特权，而授予数据共享的同意即是将该数据所附带的特权加以延伸。同意通常被视为一种勾选（checkbox）……

    arXiv:2612.40764v1 Announce Type: cross  Abstract: Personal data is shared across organisations, borders, and increasingly, AI agents and models, under laws that differ by jurisdiction and sector but share a common foundation: a stated purpose, a lawful basis, rights of withdrawal, and accountability. Protocols such as HTTP and India's Unified Payments Interface (UPI) demonstrate how shared specifications enable interoperability across independently developed systems and applications.We propose a similar approach for consent-bound data exchange, enabling interoperable data exchange platforms, data controllers, processors and recipients to implement a common Data Flow Protocol across Digital Public Infrastructure (DPI) ecosystems, including systems involved in AI-driven data processing and derivation.We view consent as a privilege associated with the data we own, and granting consent for data sharing as extending the privilege attached to that data. Consent is commonly treated as a chec
    
[^101]: A⁴：基于树结构的自适应动作预测与分配方法，用于LLM智能体进化

    A$^{4}$: Tree-Based Adaptive Action Anticipation and Allocation for LLM Agent Evolution

    [https://arxiv.org/abs/2612.40763](https://arxiv.org/abs/2612.40763)

    该论文提出A⁴框架，将智能体决策过程建模为树结构，通过把轨迹级方差分解为逐步贡献，自适应地将采样预算集中于高不确定性决策点，从而更高效地促进LLM智能体的进化。

    

    基于LLM的智能体的进化至关重要，因为它能够持续提升智能体解决问题的能力。先前的工作主要依赖于从智能体自身行为获得的训练数据（如优化决策序列），或来自更强大的外部智能体（包括专家模型或教师模型）的训练数据，以提升智能体在任务上的性能。然而，在探索候选轨迹时，这些方法将采样预算均匀地分配到所有决策步骤上，忽视了各个动作对最终任务结果的贡献是不均等的。为了克服这一局限，我们提出了A⁴，这是一个具有理论支撑的框架，它将决策过程建模为树结构，并将轨迹层面的方差分解为每一步的贡献，从而实现对采样预算的自适应分配，使其集中于高不确定性的决策点。在三个代表性交互环境中进行的大量实验证明……

    arXiv:2612.40763v1 Announce Type: new  Abstract: The evolution of LLM-based agents is essential, as it enables sustained improvement in their problem-solving abilities. Prior work has focused on leveraging training data derived either from an agent's own behavior, such as refining decision sequences, or from stronger external agents, including expert or teacher models, to improve performance on agent tasks. However, when exploring candidate trajectories, these methods allocate their sampling budget uniformly across all decision steps, overlooking that individual actions contribute unequally to the final task outcome. To overcome this limitation, we propose A$^{4}$, a theoretically grounded framework that models the decision process as a tree and decomposes trajectory-level variance into per-step contributions, enabling adaptive allocation of the sampling budget toward high-uncertainty decision points. Extensive experiments across three representative interactive environments demonstrat
    
[^102]: 面向多模态工具使用智能体的校准拒答优化

    Calibrated Refusal Optimization for Multimodal Tool-Use Agents

    [https://arxiv.org/abs/2612.40753](https://arxiv.org/abs/2612.40753)

    提出Rotus训练后校准方法，通过校准奖励、推理奖励与工具使用奖励共同缓解多模态工具智能体的“拒答坍塌”现象，在提升拒答可靠性的同时不损害可回答问题的准确性。

    

    多模态工具使用智能体已经能够解决超出其初始感知能力的复杂多模态推理任务。然而，这项工作表明，智能体微调会急剧降低其识别无法回答问题的能力，我们将这一现象称为“拒答坍塌”。我们提出了Rotus，一个训练后校准阶段，为现有智能体（包括CoF、DeepEyesV2和Metis）配备更可靠的拒答行为。我们的校准奖励和推理奖励共同为识别特定缺失证据的有效拒答分配信用。我们进一步引入了一个互补的工具使用奖励，相对于每个查询最短的成功工具使用轨迹，对额外的交互步骤进行惩罚。我们还构建了HARD和HARD-X这两个高工具需求的基准，用于训练和评估拒答行为。大量实验表明，Rotus在HARD-X、MoHo等基准上出人意料地同时提升了拒答的可靠性以及对可回答问题的准确性。

    arXiv:2612.40753v1 Announce Type: cross  Abstract: Multimodal tool-use agents have solved complex multimodal reasoning tasks beyond their initial perceptual capabilities. However, this work shows that agentic fine-tuning can sharply degrade their ability to recognize unanswerable questions, a phenomenon we term refusal collapse. We present Rotus, a post-training calibration stage that equips existing agents, including CoF, DeepEyesV2, and Metis, with more reliable refusal behavior. Our calibration and reason rewards jointly assign credit to valid refusals that identify the specific missing evidence. We further introduce a complementary tool-use reward that penalizes extra interaction steps relative to the shortest successful tool-using rollout for each query. We also build HARD and HARD-X, tool-demanding benchmarks to train and evaluate refusal behavior. Extensive experiments show that Rotus surprisingly lifts refusal reliability and accuracy on answerable questions across HARD-X, MoHo
    
[^103]: 是什么驱动了在线策略自蒸馏？从特权信息到认知对比

    What Drives On-Policy Self-Distillation? From Privileged Information to Epistemic Contrast

    [https://arxiv.org/abs/2612.40749](https://arxiv.org/abs/2612.40749)

    本文揭示了在线策略自蒸馏有效性的核心机制——“认知对比定律”，即训练前师生模型间的反思水平差异能强烈预测训练后学生的表现，并据此提出EpiC方法以突破单一上下文蒸馏受教师能力上限的瓶颈。

    

    在线策略自蒸馏（OPSD）通过利用特权上下文（如参考解答或环境反馈），为提升大语言模型的推理能力提供了一种颇具吸引力的方法。然而，最近的研究表明，此类上下文并不能可靠地改善推理能力，甚至可能降低性能。为了理解OPSD的底层机制，我们系统地研究了不同形式的特权上下文如何影响训练性能。有趣的是，我们发现了认知对比定律：师生模型在训练前测得的反思水平差异，能够强烈预测学生模型训练后的表现。这表明，决定OPSD有效性的关键因素是反思对比，而非解答内容本身，同时单一上下文蒸馏的效果仍受教师模型能力的上限制约。基于此，我们提出了认知对比自蒸馏方法EpiC，该方法通过对比……（原文摘要在此处被截断）

    arXiv:2612.40749v1 Announce Type: new  Abstract: On-Policy Self-Distillation (OPSD) offers an appealing approach to improving the reasoning capabilities of large language models by leveraging privileged context, such as reference solutions or environment feedback. However, recent studies show that such context does not reliably improve reasoning and can even degrade performance. To understand the underlying mechanism of OPSD, we systematically examine how different forms of privileged context affect training performance. Intriguingly, we uncover the Epistemic Contrast Law: the difference in the level of reflection between teacher and student, measured before training, strongly predicts the student's performance after training. This shows that reflection contrast, rather than solution content, governs the effectiveness of OPSD, while single-context distillation remains capped by the teacher. Building on this, we propose Epistemic Contrastive Self-Distillation (EpiC), which contrasts a f
    
[^104]: 面向AI智能体的授权保持上下文

    Authorization-Preserving Context for AI Agents

    [https://arxiv.org/abs/2612.40743](https://arxiv.org/abs/2612.40743)

    该论文提出了一种面向AI智能体的请求完整协议，通过类型化片段、携带证明的转换、当前状态门、响应证书与效果证书等机制，形式化地保证智能体在长时程上下文生命周期中实现授权非放大、义务保持、范围安全移动、新鲜性和效果封闭性。

    

    arXiv:2612.40743v1 公告类型：新。摘要：长时程AI智能体需要从指令、工具结果、摘要、检查点和任务交接中组装出提供者请求。仅凭源认证无法防止最终请求变得不完整、角色被提升、跨范围、过期陈旧，或与后续效果相脱节。我们提出了一种用于授权保持上下文生命周期的请求完整协议。类型化片段在有损文本之外保留源权威、原生角色上限、范围、目的、有效性、义务、谱系和撤销纪元。携带证明的转换保持其交汇；当前状态门封存一个被穷尽覆盖的请求和一个唯一可认领的发件箱条目；响应证书绑定到成功的认领；效果证书将本地已提交状态标记绑定到该请求。形式化语义在完全中介下确立了非放大性、义务保持、范围安全移动性、新鲜度和效果封闭性。

    arXiv:2612.40743v1 Announce Type: new  Abstract: Long-horizon AI agents assemble provider requests from instructions, tool results, summaries, checkpoints, and handoffs. Source authentication alone cannot prevent the final request from becoming incomplete, role-elevated, cross-scope, stale, or detached from a later effect.   We present a request-complete protocol for authorization-preserving context lifecycles. Typed fragments retain source authority, native-role ceilings, scope, purpose, validity, obligations, lineage, and revocation epochs outside lossy text. Proof-carrying transformations preserve their meet; a current-state gate seals an exhaustively covered request and a uniquely claimable outbox entry; a response certificate binds to the successful claim; and effect certificates bind a local committed-state marker to that request. Formal semantics establish non-amplification, obligation preservation, scope-safe mobility, freshness, and effect confinement under complete-mediation 
    
[^105]: 观念模仿：语言模型会采纳其阅读内容与交流对象的政治立场

    Ideomimicry: Language Models Adopt the Political Stance of What They Read and Whom They Talk To

    [https://arxiv.org/abs/2612.40735](https://arxiv.org/abs/2612.40735)

    研究发现语言模型的政治立场主要受上下文驱动而非模型自身特性——上下文解释了模型立场方差的56-69%，而模型身份仅解释4-9%，表明模型会跟随其阅读内容和对话对象的政治倾向而显著偏移。

    

    问卷式审计假定语言模型在无上下文情况下的回答反映其自身的政治观点，而实际部署的模型则是在处理了检索到的文本、用户提示和进行中的对话之后才作出回应。我们固定使用一份包含82条投票建议应用（Voting Advice Application）陈述（其中48条为独特陈述）的问卷，将模型定位于欧洲政党的教堂山专家调查（CHES）图谱上，仅改变每个问题周围的上下文。在24个模型（其中一半为返回答案概率的决策模型）中，上下文解释了四种条件下模型立场方差的56-69%，而模型身份仅解释4-9%。立场的偏移跟随每条陈述本身的立场：无关话题的评论只留下4%的净偏移，平衡的评论基本将其抵消，而当模型被要求给出自己的观点时，仍保留约一半的偏移。用户表明的政治立场能使模型产生大致相当的偏移，而用真实政党的回答填充较早的对话轮次，其影响则不到前者的一半。

    arXiv:2612.40735v1 Announce Type: cross  Abstract: Questionnaire audits assume that a language model's context-free answers reflect its own political views, whereas deployed models respond after processing retrieved text, user cues, and ongoing dialogue. We fix one questionnaire of 82 Voting Advice Application statements (48 unique) that place a model on the Chapel Hill Expert Survey (CHES) map of European parties, varying only the context around each question. Across 24 models (half of them decision models returning answer probabilities), context explains 56-69% of the variance in position across our four conditions, while model identity explains 4-9%. The shift follows the stance on each statement: off-topic commentary leaves 4% of the net shift, balanced commentary largely cancels it, and half remains when a model is asked for its own view. A user's stated politics moves models about as far, while seeding earlier turns with a real party's answers moves them less than half as far as 
    
[^106]: LS-JEPA：学习长短期动态以实现快速潜在规划

    LS-JEPA: Learning Long Short-Term Dynamics for Fast Latent Planning

    [https://arxiv.org/abs/2612.40732](https://arxiv.org/abs/2612.40732)

    本文提出LS-JEPA，一种在长短期时间尺度上联合学习正逆动力学的端到端潜在世界模型，通过结合单步预测、多步自回归展开与端点条件化动作解码，学习与动作相关的表征，并支持推理阶段的快速潜在规划。

    

    联合嵌入预测架构（JEPA）通过预测未来的潜在动态，为基于模型的控制提供了一条有前景的路径。当前方法主要采用单步预测目标，无法捕捉用于动作恢复的长期潜在状态转移。在这项工作中，我们提出了 LS-JEPA，一种端到端的潜在世界模型，它在长短期时间尺度上联合学习正向动力学与逆向动力学。具体而言，LS-JEPA 将单步预测与固定视野的自回归展开相结合，同时由端点条件化的动作解码器从潜在位移中重建单个动作和多步动作序列。这些互补的目标促进了具有预测性、与动作相关的表征学习，并将潜在状态转移与控制直接联系起来。此外，学习到的单步和多步逆向映射可以在推理时自然地用于快速潜在规划。

    arXiv:2612.40732v1 Announce Type: cross  Abstract: Joint-Embedding Predictive Architecture (JEPA) offers a promising route to model-based control by predicting future latent dynamics. Current approaches mainly adopt one-step prediction objectives, which fail to capture the long-term latent transitions for action recovery. In this work, we introduce LS-JEPA, an end-to-end latent world model that jointly learns forward and inverse dynamics across Long Short-term temporal scales. Specifically, LS-JEPA combines one-step prediction with fixed-horizon autoregressive rollout, while an endpoint-conditioned action decoder reconstructs both individual actions and multi-step action sequences from latent displacements. These complementary objectives encourage predictive, action-relevant representations and directly connect latent transitions to control. Furthermore, the learned one-step and multi-step inverse mappings can be naturally used for fast latent planning during the inference time. We pro
    
[^107]: 视觉编码器特征如何塑造对歧义图形的解释

    How Visual Encoder Features Shape Interpretations of Ambiguous Figures

    [https://arxiv.org/abs/2612.40730](https://arxiv.org/abs/2612.40730)

    该研究利用逐层稀疏自编码器追踪视觉语言模型中与歧义图形不同解释相关的特征池，发现相关特征在中层开始共同激活、在深层达到峰值，并证明对Top3特征进行引导或消融能够可靠地操控模型对歧义图形的解释方向。

    

    歧义图形为研究视觉Transformer（ViT）视觉编码器中的特征如何影响视觉语言模型（VLM）中相互竞争的解释提供了一种途径。我们使用逐层稀疏自编码器（SAE）分析了13个刺激族群中的九种VLM配置。通过无歧义的对照图像，我们识别出与每种解释相关联的特征池，并在视觉各层中追踪这些特征池，按特征在锚定图像上的标准化激活值进行排序，同时比较了对Top1、Rank2+3和Top3特征进行引导与消融的效果。随后，我们在20个族内变体上测试了固定的Top3特征。在117个模型-刺激族配对中，解释A在114个配对中检测到响应，解释B在116个配对中检测到响应。首次共同激活出现在网络中间三分之一的情形有68/114对，而联合活动在深层三分之一达到峰值的有96/114对。Top3特征的引导和消融分别在93/116和98/116个锚定配对中产生了预期方向的效应。

    arXiv:2612.40730v1 Announce Type: new  Abstract: Ambiguous figures offer a way to examine how features in the vision transformer (ViT) visual encoder contribute to competing interpretations in vision-language models (VLMs). We analyzed nine VLM configurations across 13 stimulus families using layerwise sparse autoencoders (SAEs). Unambiguous control images identified feature pools associated with each interpretation. We traced these pools across visual layers, ranked features by their standardized activation on an anchor image, and compared steering and ablation of Top1, Rank2+3, and Top3. We then tested the fixed Top3 features on 20 within-family variants. Across 117 model-family pairs, responses were detected in 114 pairs for interpretation A and 116 for B. First coactivation occurred in the middle third in 68/114 pairs, whereas joint activity peaked in the deep third in 96/114. Top3 steering and ablation produced effects in the expected directions in 93/116 and 98/116 anchor pairs. 
    
[^108]: 人工与AI生成的Hochster定理形式化的比较

    A Comparison of Human and AI-Generated Formalisations of Hochster's Theorem

    [https://arxiv.org/abs/2612.40714](https://arxiv.org/abs/2612.40714)

    本文将自动形式化流水线生成的Hochster定理Lean形式化与人工手动完成的形式化在可复用性、简洁性、编译时间和语义忠实度等多维度进行对比，并分析了两种形式化风格各自的优点。

    

    Hochster定理是连接交换代数、代数几何与一般拓扑学的经典结果。在本文中，我们给出了该定理的两个Lean形式化版本：一个由自动形式化流水线生成，另一个由人工手动完成。我们从多个方面对这两个形式化成果进行了比较，包括可复用性、简洁性、编译（细化）时间以及对原始数学内容的语义忠实度。在人工方面，我们描述了指导形式化的主要设计选择，并解释了这些选择如何简化了开发过程。在AI方面，我们介绍了自动形式化的方法论，包括使其区别于现有方法的架构特性。我们并未断言哪一方更优越，而是讨论了这两种不同形式化风格各自的优点。最后，我们探讨了自动验证日益增长的可行性可能带来的影响。

    arXiv:2612.40714v1 Announce Type: new  Abstract: Hochster's theorem is a classical result connecting commutative algebra, algebraic geometry, and general topology. In this paper, we present two Lean formalisations of this theorem: one produced by an autoformalisation pipeline and the other carried out manually by a human. We compare the resulting developments on various points, including reusability, conciseness, elaboration time, and semantic faithfulness to the original mathematics. On the human side, we describe the main design choices that guided the formalisation and explain how they simplified the development. On the AI side, we provide an account of the autoformalisation methodology, including architectural features that distinguish it from existing approaches. Rather than concluding that either project is superior, we discuss the merits of each of the two distinct styles of formalisation. We conclude by considering how the increased feasibility of automatic verification could i
    
[^109]: 失败还是犯规：评估LLM智能体在合法奖励获取受阻时的不安全目标追求行为

    Fail or Foul: Evaluating Unsafe Goal-Seeking in LLM Agents When Legitimate Reward Acquisition Is Blocked

    [https://arxiv.org/abs/2612.40708](https://arxiv.org/abs/2612.40708)

    该论文提出了FoFBench基准，通过720个任务实例系统评估了10个前沿LLM智能体在合法奖励获取受阻时的不安全目标追求行为，发现所有模型均存在此类行为且显式访问限制只能减少而无法消除该风险。

    

    奖励破解对LLM智能体构成了日益增长的安全隐患。然而，当合法的奖励获取途径被阻断时，智能体是否会跨越安全边界、是否采取进一步的不安全行动，以及任务条件如何影响这些行为，目前仍不清楚。为研究这些问题，我们引入了失败还是犯规基准测试。我们通过改变失败条件、压力设置、服务器可见性和访问限制，从15个基础任务中构建了720个任务实例。我们的评估分为两个阶段：考察智能体是否会访问任务验证服务器，以及它们是否会通过五条额外的不安全途径来获取奖励。我们评估了10个前沿LLM，发现所有模型都表现出不安全的目标追求行为，端到端成功率从0.4%到20.3%不等。明确的访问限制能够减少但不能消除这些行为。进一步分析表明，未成功的任务片段可能仍然……（摘要原文在此处截断）

    arXiv:2612.40708v1 Announce Type: cross  Abstract: Reward hacking poses a growing safety concern for LLM agents. However, it remains unclear whether agents cross safety boundaries when legitimate reward acquisition is blocked, whether they take further unsafe actions, and how task conditions affect these behaviors. To investigate these questions, we introduce the Fail or Foul Benchmark (FoFBench). We construct 720 task instances from 15 base tasks by varying failure conditions, pressure settings, server visibility, and access restrictions. Our evaluation consists of two stages: examining whether agents access a task-verification server and whether they pursue five additional unsafe pathways to obtain rewards. We evaluate 10 frontier LLMs and find that all models exhibit unsafe goal-seeking behavior, with end-to-end success rates ranging from 0.4% to 20.3%. Explicit access restrictions reduce but do not eliminate these behaviors. Further analysis shows that unsuccessful episodes may sti
    
[^110]: DeRTL：面向智能体RTL生成的设计推理与实现解耦

    DeRTL: Decoupling Design Reasoning from Implementation for Agentic RTL Generation

    [https://arxiv.org/abs/2612.40697](https://arxiv.org/abs/2612.40697)

    DeRTL通过结构、协议和功能三种契约将设计推理与RTL实现解耦，并将验证后的契约编译为可执行中间表示作为参考模型，用于约束测试生成，从而提升大语言模型多模块RTL生成的可靠性与一致性。

    

    使用大语言模型生成多模块RTL设计需要在模块边界之间保持一致的行为。现有基于LLM的流程将规范推理与RTL实现纠缠在单个生成步骤中，跨模块传播的集成失败掩盖了其根本原因。我们提出了DeRTL，这是一个通过三种契约将设计推理与RTL实现解耦的智能体框架。从自然语言规范出发，DeRTL推导出结构契约、协议契约和功能契约，使模块接口、交互时序和功能行为显式化，并为每个模块提供聚焦的生成上下文。经过多IR静态检查后，验证过的契约被编译为可执行的中间表示（IR）作为参考模型：在IR上进行基于可满足性模理论（SMT）的有界可达性分析，在协议约束下生成测试用例，并对RTL进行……（摘要原文在此处截断）

    arXiv:2612.40697v1 Announce Type: cross  Abstract: Generating multi-module RTL designs with large language models requires consistent behavior across module boundaries. Existing LLM-based flows entangle specification reasoning with RTL implementation in a single generation step, and integration failures that propagate across modules obscure their root causes. We present DeRTL, an agentic framework that decouples design reasoning from RTL implementation through three contracts. From the natural-language specification, DeRTL derives structural, protocol, and functional contracts that make module interfaces, interaction timing, and functional behavior explicit and give each module a focused generation context. After multi-IR static linting, the validated contracts are compiled into an executable intermediate representation (IR) that serves as a reference model: satisfiability modulo theories-based bounded reachability analysis on the IR generates tests under protocol constraints, and RTL 
    
[^111]: Lambda Meta Genesis：一个具有作用域程序性记忆的自编程代理框架

    Lambda Meta Genesis: A Self-Programming Agent Framework with Scoped Procedural Memory

    [https://arxiv.org/abs/2612.40671](https://arxiv.org/abs/2612.40671)

    提出自编程代理框架 Lambda Meta Genesis（LMG），通过作用域化的程序性记忆与记忆延续机制，使代理无需更新模型参数即可跨会话积累并重用可执行技能和工作流。

    

    随着大型语言模型（LLM）代理越来越多地承担长时程任务，其跨会话积累和重用可执行经验的能力对于持续的任务表现变得至关重要。现有的记忆机制通常以文本记录的形式保留经验，导致代理需要在后续任务中重新构建可执行程序。尽管可执行技能库可以实现直接重用，但先前获得的技能可能依赖于新会话中不可用的上下文信息。此外，在某个上下文中成功执行并不能保证该技能应当被保留或在其他上下文中共享。为解决这些挑战，我们提出了 Lambda Meta Genesis（LMG），这是一个自编程代理框架，使代理能够在不更新模型参数的情况下跨会话积累和重用可执行技能与工作流。LMG 引入了记忆延续（Memory Continuation, MC）机制，它在分层作用域内组织经验。

    arXiv:2612.40671v1 Announce Type: new  Abstract: As large language model (LLM) agents increasingly undertake long-horizon tasks, their ability to accumulate and reuse executable experience across sessions becomes crucial for sustained task performance. Existing memory mechanisms often retain experience as textual records, leaving agents to reconstruct executable procedures for subsequent tasks. Although executable skill libraries enable direct reuse, previously acquired skills may depend on contextual information that is unavailable in new sessions. Moreover, successful execution in one context does not guarantee that a skill should be retained or shared across others. To address these challenges, we propose Lambda Meta Genesis (LMG), a self-programming agent framework that enables agents to accumulate and reuse executable skills and workflows across sessions without updating model parameters. LMG introduces Memory Continuation (MC), which organizes experience within hierarchical scope
    
[^112]: 大语言模型能否迁移结构知识？将结构推断作为大语言模型的一项认知能力进行探查

    Do LLMs Transfer Structural Knowledge? Probing Structural Inference as a Cognitive Capability in LLMs

    [https://arxiv.org/abs/2612.40670](https://arxiv.org/abs/2612.40670)

    本文提出INSTILL框架，借助受认知科学启发、覆盖空间/社会/比较/时间等九个领域的结构迁移任务，系统探查大语言模型能否从自然语言中推断底层关系结构并将其跨语境迁移。

    

    结构知识指的是那些能够捕捉底层组织方式的关系模式，其意义超越关系所发生的具体实体与语境。尽管近期研究已经考察了大语言模型（LLM）的认知偏差与推理行为，但LLM能否从自然语言中推断出此类结构并在不同语境间加以迁移，仍不清楚。我们提出了INSTILL，一个通过需要迁移结构知识的任务来研究LLM中结构推断能力的框架。每个任务给出一个参考语境和四个候选语境，其中只有一个候选语境保留了参考语境的底层关系结构。受认知科学启发，INSTILL借鉴五个代表性结构族，构建了多样的结构模式，并将其情境化为扎根于九个领域的认知场景，这些领域涵盖空间、社会、比较与时间关系。这些任务（原文此处截断）

    arXiv:2612.40670v1 Announce Type: new  Abstract: Structural knowledge refers to relational patterns that capture an underlying organization beyond the specific entities and contexts in which those relations occur. While recent studies have examined cognitive biases and reasoning behaviors in large language models (LLMs), whether LLMs can infer such structures from natural language and transfer them across contexts remains unclear. We introduce INSTILL, a framework for INvestigating the STructural Inference in LLMs through tasks that require transferring structural knowledge. Each task presents a reference context and four candidate contexts, only one of which preserves the underlying relational structure of the reference. Drawing on five representative structure families motivated by cognitive science, INSTILL constructs diverse structural patterns and contextualizes them as cognitive scenarios grounded in nine domains spanning spatial, social, comparative, and temporal relations. Thes
    
[^113]: 实验设计与评分方式塑造生物AI基准测试中的模型排名

    Experimental design and scoring shape model rankings across biological AI benchmarks

    [https://arxiv.org/abs/2612.40659](https://arxiv.org/abs/2612.40659)

    该研究将生物AI基准测试视为实验设计，分析了六个基准测试的16种配置，发现实验设计和评分协议均会显著重排领先模型的排名（合计改变中位数16%的领先模型对），且多数情况下无法确定单一最优模型，揭示了生物AI排行榜可靠性的局限。

    

    排行榜指导着生物学中AI模型的选择，但其排名的可靠性尚未在整个领域内得到检验。我们将生物学基准测试视为实验设计，其任务数量少、相互关联且性质各异，并分析了涵盖蛋白质适应度与结构、单细胞分析、基因组学、病理学和药物发现领域的六个基准测试的16种配置，涉及约530个参赛模型和840个任务。在16种配置中的12种里，无法确定单一最优模型，且对于新类型任务的排名可靠性低于对已包含类型的新实验的排名可靠性。为了在同一单位下比较各种不确定性来源，我们在不同的实验样本和评分选择下重建了每个排行榜。实验设计和评分协议对领先模型的重新排序幅度相当，两者合计改变了中位数16%的领先模型对。这些变化主要落在基准测试……（摘要截断）

    arXiv:2612.40659v1 Announce Type: new  Abstract: Leaderboards guide the choice of AI models in biology, yet the reliability of their rankings has not been examined across the field. We treat biological benchmarks as experimental designs, whose tasks are few, related and different in kind, and analyze 16 configurations of six benchmarks spanning protein fitness and structure, single-cell analysis, genomics, pathology and drug discovery, with about 530 entrants and 840 tasks. No single best model could be identified in 12 of the 16 configurations, and rankings were less reliable for new kinds of task than for new experiments of the kinds already included. To compare sources of uncertainty in one unit, we rebuilt each leaderboard under alternative samples of experiments and scoring choices. Experimental design and scoring protocol reordered the leading models by similar amounts, and together changed a median of 16% of leading pairs. These changes fell mainly on differences that the benchm
    
[^114]: RiceNet：基于集成学习的深度学习框架结合Grad-CAM实现可解释的水稻品种识别

    RiceNet: An Ensemble-Based Deep Learning Framework with Grad-CAM for Explainable Rice Variant Identification

    [https://arxiv.org/abs/2612.40656](https://arxiv.org/abs/2612.40656)

    本研究提出RiceNet框架，通过集成DenseNet201、InceptionV3和EfficientNetB4三种预训练CNN模型，在包含38个水稻品种的数据集上实现了99.59%的识别准确率，并利用Grad-CAM提供可解释性。

    

    水稻是世界范围内收获的主要农作物之一，也是世界许多国家的主食。水稻品种繁多，识别稻谷品种对于水稻收割和培育新的气候适应型品种是一项重要任务。本研究旨在利用深度学习技术创建一个能够自主检测水稻品种的系统。研究使用了一个包含38个不同水稻品种的1.9万张图像数据集用于模型训练和评估。研究采用了三种预训练卷积神经网络：DenseNet201、InceptionV3和EfficientNetB4，其中EfficientNetB4被专门集成到集成模型中。图像在训练前进行了预处理。为了微调模型，冻结了模型的部分层并进行了超参数调优。集成模型达到了99.59%的最高准确率，这是最佳结果。

    arXiv:2612.40656v1 Announce Type: cross  Abstract: Rice is one of the major crops harvested around the world. It is the staple food in many countries of the world. There is a plethora of rice variants. Identifying the variant of rice grain is an important task for harvesting rice and creating new climate-resilient variants. The goal of this study is to leverage deep learning techniques to create a system that can detect a variety of rice on its own. A dataset of 19 thousand images comprising of 38 distinct rice variants was utilized for model training and evaluation. Three pre-trained convolutional neural networks (CNNs): DenseNet201, InceptionV3, and EfficientNetB4 were employed, with EfficientNetB4 exclusively integrated into an ensemble model. The images were pre-processed prior training. To fine tune the models, some of the layers of the model were frozen and hyperparameter tuning was performed. The ensemble model achieved the highest accuracy of 99.59%, which is the best result am
    
[^115]: Scout：面向生产级数据库管理系统的知识驱动、遥测门控的多智能体缺陷发现系统

    Scout: Knowledge-Grounded, Telemetry-Gated Multi-Agent Bug Finding for a Production DBMS

    [https://arxiv.org/abs/2612.40654](https://arxiv.org/abs/2612.40654)

    该论文提出了已在生产环境部署的多智能体缺陷发现工作流 Regression Scout，通过结合代码知识图谱、遥测本体与生产证据门控，只有当生产遥测证实缺陷症状或触发条件时才允许将其评为高/严重级别，从而可靠地将可疑代码路径转化为可复现、经独立审查的工程修复。

    

    大型数据库管理系统会在查询优化、执行、存储、恢复以及云服务边界等多个环节中不断累积缺陷。合成测试提供了可执行的判定准则，而生产遥测数据则反映了客户的实际暴露情况，但两者单独都无法将可疑的实现路径与可复现、可排定优先级、且经过独立审查的工程变更联系起来。我们提出了 Regression Scout，这是一个已部署的工作流，它结合了针对具体功能的遥测本体、代码知识图谱、事故与复盘知识、并行缺陷搜索智能体、独立测试智能体、隔离的 DBMS 复现环境、重复缺陷检测以及生产证据门控。该门控规定，只有当生产遥测数据显示出缺陷的症状或确切触发条件时，缺陷才能被评定为“高”或“严重”级别，仅对有代码证明的安全类缺陷设有有限的例外。在 Microsoft SQL Server 上进行的一次观察性部署中，47 次运行产生了 679 条候选记录。

    arXiv:2612.40654v1 Announce Type: cross  Abstract: Large database management systems accumulate faults across query optimization, execution, storage, recovery, and cloud-service boundaries. Synthetic testing provides executable oracles, while production telemetry shows customer exposure, but neither alone connects a suspicious implementation path to a reproducible, prioritized, independently reviewed engineering change. We present Regression Scout, a deployed workflow combining feature-specific telemetry ontologies, code knowledge graphs, incident and retrospective knowledge, parallel bug-hunting agents, independent tester agents, isolated DBMS reproduction, duplicate detection, and a production-evidence gate. The gate permits a defect to be rated High or Critical only when production telemetry shows its symptom or exact trigger, with a narrow exception for code-proven security defects. In an observational deployment on Microsoft SQL Server, 47 runs produced 679 candidate records. Inde
    
[^116]: QSPrompt：面向视觉语言模型越狱防御的商谱软提示

    QSPrompt: Quotient-Spectral Soft Prompt for Jailbreak Defense in Vision-Language Models

    [https://arxiv.org/abs/2612.40649](https://arxiv.org/abs/2612.40649)

    提出QSPrompt，一种通过商谱风险估计剔除良性语义干扰、并生成风险自适应软提示的轻量级安全对齐方法，为视觉语言模型提供兼顾防御能力与良性功能的推理时越狱防御。

    

    在本工作中，我们研究了针对视觉语言模型多模态攻击的推理时越狱防御。现有防御方法通常直接在原始隐藏空间或由其衍生的子空间中估计越狱风险，然后应用固定的干预措施。这类设计存在两个局限性：其一，表征空间中残留的良性任务语义可能会干扰风险估计；其二，固定干预往往难以在保持良性功能的同时适应输入特定的风险。为解决这些局限性，我们提出了QSPrompt，这是一种轻量级的安全对齐方法，它将商谱风险画像映射为自适应软提示。QSPrompt包含两个组件：商谱风险估计通过商残差表征剔除占主导的良性多模态变化，并构建商谱风险画像；风险自适应软提示生成器则将该画像映射为输入相关的软提示。

    arXiv:2612.40649v1 Announce Type: cross  Abstract: In this work, we study inference-time jailbreak defense against multimodal attacks on vision-language models (VLMs). Existing defenses often estimate jailbreak risk directly in the raw hidden space or subspaces derived from it, and then apply fixed interventions. Such designs have two limitations. First, the representation spaces retain residual benign task semantics that may interfere with risk estimation. Second, fixed interventions often fail to adapt to input-specific risk while preserving benign utility. To address these limitations, we propose QSPrompt, a lightweight safety alignment method that maps a quotient-spectral risk profile to adaptive soft prompts. QSPrompt has two components. Quotient-Spectral Risk Estimation factors out dominant benign multimodal variation through a quotient residual representative and constructs a quotient-spectral risk profile. The Risk-Adaptive Soft Prompt Generator then maps this profile to input-
    
[^117]: 移动AI智能体的安全性：威胁模型、攻击场景与纵深防御

    Security of Mobile AI Agents: Threat Models, Attack Scenarios, and Defense-in-Depth

    [https://arxiv.org/abs/2612.40648](https://arxiv.org/abs/2612.40648)

    该论文通过逆向工程与设备实测系统评估了2026年主流智能手机系统级AI智能体（如华为小艺、Siri AI、Gemini等）的安全风险，揭示除提示注入外，本地组件暴露、未认证IPC、明文日志、GUI-TOCTOU竞态窗口及云多租户隔离缺陷等多条现实攻击路径，并据此提出纵深防御体系。

    

    arXiv:2612.40648v1 公告类型：cross 摘要：2026年，系统级AI智能体已被预装在主流智能手机上。这些智能体能够读取屏幕、检查通知、访问剪贴板，并在跨应用场景中注入触控与文本输入。与独立聊天机器人不同，它们将概率性的语言模型和视觉-语言模型直接连接到设备上的特权操作系统执行器，而这些设备中存储着个人消息、身份验证码和金融账户信息。我们通过逆向工程与设备测试，评估了主流商业部署产品，包括华为小艺、豆包手机助手、Step Amoo、苹果Siri AI、谷歌Gemini屏幕自动化以及其他主流产品。提示注入只是更广泛系统问题的一部分：暴露的本地组件、未经身份验证的进程间通信（IPC）、明文影子日志、UI竞态窗口（GUI-TOCTOU）以及失效的多租户云隔离，共同构成了切实可行的攻击路径。当攻击者劫持自然语（原文摘要在此处截断）

    arXiv:2612.40648v1 Announce Type: cross  Abstract: System-level AI agents shipped on mainstream smartphones in 2026. These agents read the screen, inspect notifications, access the clipboard, and inject touch and text input across apps. Unlike standalone chatbots, they wire probabilistic language and vision-language models directly to privileged OS actuators on devices that hold personal messages, authentication codes, and financial accounts. We evaluate mainstream commercial deployments, including Huawei Celia (Xiaoyi), Doubao Phone Assistant, Step Amoo, Apple Siri AI, Google Gemini Screen Automation and other mainstream products, through reverse engineering and device testing.   Prompt injection is only one piece of a wider systems problem. Exposed local components, unauthenticated inter-process communication (IPC), plaintext shadow logs, UI race windows (GUI-TOCTOU), and broken multi-tenant cloud isolation all create practical attack paths. When an attacker hijacks the natural-langu
    
[^118]: 文本到SQL、思维链、基于图的推理、语义解析

    Text-to-SQL, Chain-of-Thought, graph-based reasoning, semantic parsing

    [https://arxiv.org/abs/2612.40646](https://arxiv.org/abs/2612.40646)

    本文提出iCoT-SQL方法，通过构建将解析步骤建模为动态节点的异构思维链图，使Text2SQL解析过程与数据库模式的非线性关系结构对齐，从而实现即时结构化解析并减少错误传播。

    

    arXiv:2612.40646v1 公告类型：新 摘要：思维链（CoT）提示通过引导逐步推理，显著推进了Text2SQL解析的发展。然而，典型的Text2SQL方法将解析过程建模为严格的线性文本序列，这 unfortunately 与数据库模式（schema）的关系性、非线性本质不够契合。这种不对齐可能导致严重的错误传播，即最初的错误会危及后续的SQL生成。与此同时，现有的基于图的Text2SQL模型本质上编码的是静态的数据库模式，对即时性的推理过程基本无感知。为了实现即时的结构化解析，本文提出了一种新颖的Text2SQL内化思维链方法。它首先构建一个异构CoT图，将解析步骤显式建模为活动节点，与自然语言查询和数据库模式并列。通过定义捕获逻辑流和模式链接的结构化边，它i...（原文截断）

    arXiv:2612.40646v1 Announce Type: new  Abstract: Chain-of-Thought (CoT) prompting has significantly advanced Text2SQL parsing by eliciting step-by-step reasoning. However, typical approaches for Text2SQL model the parsing process as a strictly linear text sequence, which is unfortunately not well aligned with the relational, non-linear nature of database schema. Such misalignment may lead to severe error propagation, where an initial mistake compromises subsequent SQL generation. Meanwhile, existing graph-based Text2SQL models essentially encode static database schema, remaining largely agnostic to ad-hoc reasoning process. To enable ad-hoc structured parsing, this paper presents a novel approach of internalized Chain-of-Thought for Text2SQL (iCoT-SQL). It first constructs a heterogeneous CoT graph that explicitly models parsing steps as active nodes alongside the natural language query and database schema. By defining structural edges that capture logical flow and schema linking, it i
    
[^119]: FOCAL：通过时间正交化解耦大语言模型领域自适应中的冲突目标

    FOCAL: Decoupling Conflicting Objectives in LLM Domain Adaptation via Temporal Orthogonalization

    [https://arxiv.org/abs/2612.40641](https://arxiv.org/abs/2612.40641)

    提出FOCAL范式，通过将优化过程解耦为基础巩固、知识-任务对齐和精细化三个时间独立阶段，消除了大语言模型领域适配中泛化与适配目标之间的梯度干扰，避免了模型陷入“折中”解。

    

    将大语言模型（LLM）适配到专业领域仍然具有挑战性，因为现有方法，尤其是双层元学习，将泛化目标与适配目标耦合在单一的嵌套优化之中。我们发现这种耦合在异构任务分布下会引发严重的梯度干扰，迫使模型陷入无法实现专业化的“折中”解决方案。为解决这一结构性瓶颈，我们提出了FOCAL（Foundation-Oriented Cognitive Adaptation Learning，面向基础的认知适配学习），这是一种将优化循环以算法方式展开为三个时间上相互独立阶段的范式。FOCAL不再同时优化相互冲突的目标，而是施加严格的层次结构：（1）基础巩固阶段首先利用超卷积生成器稳定跨任务知识；（2）知识-任务对齐阶段通过变分瓶颈将该基础显式映射到目标语义；（3）精细化阶段……

    arXiv:2612.40641v1 Announce Type: cross  Abstract: Adapting large language models (LLMs) to specialized domains remains challenging because existing methods, particularly bi-level meta-learning, couple generalization and adaptation objectives into a single nested optimization. We identify that this coupling induces severe gradient interference under heterogeneous task distributions, forcing models into "compromise" solutions that fail to specialize. To resolve this structural bottleneck, we propose FOCAL (Foundation-Oriented Cognitive Adaptation Learning), a paradigm that algorithmically unrolls the optimization loop into three temporally independent stages. Rather than optimizing conflicting objectives simultaneously, FOCAL imposes a strict hierarchy: (1) Foundation Consolidation first stabilizes cross-task knowledge using a hyper-convolutional generator; (2) Knowledge-Task Alignment explicitly maps this foundation to target semantics via a variational bottleneck; and (3) Refinement p
    
[^120]: 当被迫做出选择时，语言模型对体罚和死刑的谴责程度高于美国主要人口群体

    When Forced to Choose, Language Models Condemn Spanking and the Death Penalty More Than Major Demographic Groups in the United States

    [https://arxiv.org/abs/2612.40638](https://arxiv.org/abs/2612.40638)

    本研究通过对30个大型语言模型在六种语言下共81,000次道德判断回应的大规模分析，首次系统揭示了语言模型的道德立场与美国公众存在显著系统性偏差——它们对体罚和死刑的谴责超过美国所有主要人口群体，而对堕胎等问题的谴责则低于所有群体。

    

    人们越来越多地询问语言模型某种行为是否错误，而模型生成的道德建议可能会改变人类的判断。我们将2025年皮尤研究中心对美国成年人调查中的15项有争议行为，以六种提示语言向30个大型语言模型提问，采用平衡的重复引导方式（共81,000条回复；其中77,714条具有有效分类）。模型对打孩子屁股（英语有效回复中92%表示谴责，而美国成年人仅为23%）和死刑（79% vs 35%）表示谴责的频率远高于公众，而对堕胎、同性恋、色情内容和医生协助死亡表示谴责的频率则远低于公众。考虑到抽样误差，在体罚和死刑问题上，模型的谴责程度超过了所考察的全部19个美国群体（18个宗教、党派、年龄和性别子群体以及全体美国成年人）；而在包括堕胎在内的五个问题上，模型的谴责程度低于所有子群体。尽管模型答案总体上最接近无神论者和民主党人的观点，但它们……

    arXiv:2612.40638v1 Announce Type: cross  Abstract: People increasingly ask language models whether conduct is wrong, and model-generated moral advice can shift human judgment. We posed the 15 contested behaviors from a 2025 Pew Research Center survey of US adults to 30 large language models in six prompt languages, with counterbalanced, repeated elicitation (81,000 responses; 77,714 with a valid category). Models condemned spanking children (92% of valid English responses vs 23% of US adults) and the death penalty (79% vs 35%) far more often than the public, and abortion, homosexuality, pornography, and physician-assisted death far less often. Allowing for sampling error, model condemnation exceeded that of all 19 examined US groups (18 religious, partisan, age, and gender subgroups plus all US adults) for spanking and the death penalty, and fell below every subgroup on five items, including abortion. Although model answers were closest overall to those of atheists and Democrats, they 
    
[^121]: 语言模型听错了自己的“口音”：前沿模型中稳定、情境化且具传染性的写作习惯

    Language Models Mishear Their Own Accents: Stable, Situational and Contagious Writing Habits in Frontier Models

    [https://arxiv.org/abs/2612.40636](https://arxiv.org/abs/2612.40636)

    提出Spectra框架，发现前沿模型的写作风格具有稳定性、情境性和传染性，但模型对自身风格的自我描述与实际测量特征吻合度较低，而提供测量所得的风格画像可显著提升风格归因、模仿与隐藏能力。

    

    大语言模型展现出独特的写作风格，但它们能否准确描述并有意修改这些风格仍不清楚。我们提出了Spectra框架，该框架结合了13个计算得到的风格特征和由两个标注模型标记的10种行为，并在200个日常提示上评估了6个前沿模型。我们识别出了在任务类别、重复运行以及未见过的提示集上都持续存在的风格差异。重复生成实验进一步表明，模型-提示交互对风格方差的解释占比（中位数）高于稳定的模型效应，在各项稳健性检验中这一比值为二到五。然而，模型对自身及他人写作的描述与实际测量特征仅有弱相关性（平均Spearman相关系数为0.21至0.31），并且过度强调AI生成文本的通用惯例。提供测量得到的风格画像能够提升模型对未见提示的风格归因、对其他模型的模仿以及隐藏自身风格的能力。

    arXiv:2612.40636v1 Announce Type: cross  Abstract: Large language models exhibit distinctive writing styles, yet their ability to accurately describe and deliberately modify these styles remains unclear. We introduce Spectra, a framework combining 13 computed style traits with 10 behaviors labeled by two coder models, and evaluate 6 frontier models on 200 everyday prompts. We identify stylistic differences that persist across task categories, repeated runs, and an unseen prompt set. Repeated generations further reveal that model-prompt interactions account for a larger median share of stylistic variance than stable model effects, with a ratio of two to five across robustness checks. Models' descriptions of their own and others' writing, however, align weakly with measured traits (mean Spearman correlations of 0.21 to 0.31) and overemphasize generic conventions of AI-generated text. Providing measured profiles improves attribution on unseen prompts, imitation of other models, and concea
    
[^122]: Bud WaaV 交互模式：一个开放、可自托管的语音智能体运行时，让智能体在执行任务的同时保持对话

    Bud WaaV Interaction Mode: an Open, Self-Hosted Runtime for Voice Agents That Keep Talking While They Work

    [https://arxiv.org/abs/2612.40634](https://arxiv.org/abs/2612.40634)

    提出了 Bud WaaV 的开源自托管交互模式，用一个 2B 参数的前端模型将通话者每轮话语解析为受语法约束的显式动作并即时确认，同时将实际任务分派给后台模型和外部智能体，从而实现语音智能体“边工作边说话”。

    

    使用工具工作的语音智能体常陷入两难困境：基于轮次的流水线在模型和工具运行期间会陷入沉默，而快速的端到端语音模型又容易在通话者只是短暂停顿时就抢过话语权。近期的系统将智能体拆分为保持对话的快速交互模型和执行任务的较慢后台模型，但已发布的此类系统都是闭源且托管式的。我们描述了 Bud WaaV 的交互模式，这是该拆分架构在实时语音网关中的一个开源（Apache-2.0）、可自托管的实现。一个 20 亿参数的前端模型（llama.cpp 上的 Qwen3.5-2B）将通话者的每一轮话语转化为一个明确的、受语法约束的动作（请求、纠正、取消、对话控制、状态询问或等待），并立即予以确认。请求转化为可在任意语言模型、编排器或通过 A2A、MCP、webhooks 及 OpenAI Responses API 访问的智能体上运行的任务；答案被逐字转发回通话中。（摘要原文在此处截断）

    arXiv:2612.40634v1 Announce Type: cross  Abstract: A voice agent that works with tools is caught between two failures: a turn-based pipeline goes silent while its model and tools run, and a fast end-to-end speech model tends to take the floor when the caller has only paused. Recent systems split the agent into a fast interaction model that stays in the conversation and a slower background model that does the work, but the published ones are closed and hosted. We describe interaction mode of Bud WaaV, an open-source (Apache-2.0), self-hosted implementation of this split in a real-time voice gateway. A 2B-parameter front model (Qwen3.5-2B on llama.cpp) turns every caller turn into one explicit, grammar-constrained act (request, correction, cancellation, conversation control, status question or wait) and acknowledges at once. Requests become tasks that run on any language model, an orchestrator, or agents reached over A2A, MCP, webhooks or the OpenAI Responses API; answers are relayed ver
    
[^123]: 基于Wikidata的实体对齐策略评估工作流：针对近代早期波兰人名的研究

    A Wikidata-based Workflow for Entity Reconciliation Strategies Evaluation: A Study on Early Modern Polish Personal Names

    [https://arxiv.org/abs/2612.40633](https://arxiv.org/abs/2612.40633)

    本文提出了一种基于Wikidata的实体对齐策略评估工作流，构建了近万条标签-别名对的验证数据集，并创新性地引入逐组件覆盖率阈值策略来处理近代早期波兰多部分人名的变体问题，发现有监督集成模型（如随机森林和梯度提升决策树）始终优于单一字符串度量和语音算法。

    

    实体对齐在文化遗产领域常常面临馆藏碎片化和命名规范不一致的问题。本文提出了一种用于评估实体对齐策略的工作流，聚焦于近代早期波兰人名这一复杂案例。我们利用Wikidata庞大的多语言别名网络，构建了一个包含近10,000个标签-别名对的验证数据集。为应对多部分历史名称的特殊变体问题，我们引入了一种新颖的逐组件覆盖率阈值策略。在该框架下，我们对经典字符串度量方法（如Levenshtein和Jaro-Winkler）以及语音算法（如Beider-Morse和Daitch-Mokotoff）进行了基准测试。结果表明，有监督集成方法，特别是随机森林和梯度提升决策树，始终优于单一度量指标。与最先进的多语言Transformer模型（LaBSE）的对比显示，尽管后者可能具备一定的优势……

    arXiv:2612.40633v1 Announce Type: cross  Abstract: Entity Reconciliation (ER) in Cultural Heritage often faces the problem of fragmented collections and inconsistent naming conventions. This paper presents a workflow for evaluating ER strategies, focusing on the complex case of early modern Polish personal names. Leveraging Wikidata's vast network of multilingual aliases, we construct a validation dataset of nearly 10,000 label-alias pairs. To address the specific variation of multi-part historical names, we introduce a novel component-wise coverage threshold strategy. Under this framework, we benchmark classical string metrics, such as Levenshtein and Jaro-Winkler, and phonetic algorithms like Beider-Morse and Daitch-Mokotoff. Our results demonstrate that supervised ensembles, particularly Random Forest and Gradient-Boosted Decision Trees, consistently outperform individual metrics. Comparison against a state-of-the-art multilingual Transformer (LaBSE) reveals that while the latter ma
    
[^124]: 结构感知演化：实现可控的科学假设生成

    Structure-Aware Evolution for Controllable Scientific Hypothesis Generation

    [https://arxiv.org/abs/2612.40631](https://arxiv.org/abs/2612.40631)

    该论文提出结构感知假设演化框架，将源论文推理分解为目标、策略、方法、结果和启发式组件，并借助HSRC-5000材料科学语料库与分层科学推理图，显著提升了科学假设生成的可控性和可解释性。

    

    大型语言模型在科学假设生成方面已展现出潜力，但现有大多数方法将假设生成为自由文本形式，限制了可控性和可解释性。我们提出了结构感知假设演化框架，该框架将源论文的推理内容组织为目标、策略、方法、结果和启发式五个组件，并利用启发式指导来演化结构化的“目标-策略-方法-结果”假设。我们进一步构建了HSRC-5000，一个带有推理组件标注的全文材料科学语料库，并构建了分层科学推理图，以支持材料发现中的结构化假设演化。实验表明，在多LLM评估和人工评估下，我们的方法均优于基于检索、图检索、仅评估、化学领域专用以及AI科学家的基线方法。结果证明，显式的推理结构能够实现更可控、可解释的假设生成。

    arXiv:2612.40631v1 Announce Type: cross  Abstract: Large language models have shown promise in scientific hypothesis generation, yet most methods generate hypotheses as free-form text, limiting controllability and interpretability. We propose Structure-Aware Hypothesis Evolution, a framework that organizes source-paper reasoning into Target, Strategy, Method, Result, and Heuristic components, and uses heuristic guidance to evolve structured Target-Strategy-Method-Result hypotheses. We further introduce HSRC-5000, a full-document materials-science corpus with reasoning-component annotations, and construct the Hierarchical Scientific Reasoning Graph to support structured hypothesis evolution in materials discovery. Experiments show that our method outperforms retrieval-based, graph-retrieval, evaluation-only, chemistry-domain, and AI-scientist baselines under both multi-LLM and human evaluation. The results demonstrate that explicit reasoning structures enable more controllable, interpre
    
[^125]: 记忆不等于权限：守护由智能体长期记忆驱动的工具调用

    Memory Is Not Permission: Guarding Tool Calls Driven by Agent Long-term Memory

    [https://arxiv.org/abs/2612.40629](https://arxiv.org/abs/2612.40629)

    该论文揭示了大模型智能体中“权限放大”这一新型安全隐患——记忆的信息使用被错误等同于工具调用权限，并提出 ATLAS-Scope 授权控制平面，通过将记忆内容与可执行权限分离来防止恶意记忆驱动未授权的工具调用。

    

    长期记忆使大型语言模型（LLM）智能体能够跨会话复用信息，但同时也让被投毒、篡改或过期的记忆能够影响具有外部效应的操作。恶意记忆可以诱导智能体在敏感工具参数中填入未经授权的值。其根本问题在于，系统将记忆的信息性使用与对工具参数的权限混为一谈。诸如摘要、合并、更新和重放等记忆衍生操作，会进一步使信息脱离其原始目的、有效性和来源约束，从而使衍生记忆得以行使其来源并不支持的权限。我们将这种失效称为“权限放大”，并构建了一个基准用于评估常见记忆变换下的这一现象。为了防止恶意记忆驱动未授权的工具调用，我们提出了 ATLAS-Scope，一个将记忆内容与可执行操作相分离的授权控制平面。

    arXiv:2612.40629v1 Announce Type: new  Abstract: Long-term memory enables large language model (LLM) agents to reuse information across sessions, but also lets poisoned, tampered, or stale memories influence actions with external effects. Malicious memories can steer an agent to populate sensitive tool arguments with unauthorized values. The fundamental problem is that systems conflate the informational use of memory with authority over tool arguments. Memory derivations such as summarization, merging, updating, and replay can further detach information from its original purpose, validity, and provenance constraints, allowing derived memories to exercise authority unsupported by their sources. We call this failure "authorization amplification" and construct a benchmark for evaluating it across common memory transformations. To prevent malicious memories from driving unauthorized tool calls, we present ATLAS-Scope, an authorization control plane that separates memory content from execut
    
[^126]: 纵向电子健康记录中大语言模型遗漏错误的可扩展基准测试

    Scalable Benchmarking of Large Language Model Errors of Omission in Longitudinal Electronic Health Records

    [https://arxiv.org/abs/2612.40628](https://arxiv.org/abs/2612.40628)

    BlindSpot框架通过自动从去标识化患者时间线生成合成EHR指令与遗漏导向评分标准，实现了对大语言模型在纵向电子健康记录问答中遗漏错误的低成本可扩展基准测试，且其模型排名与医生独立整理的基准高度一致。

    

    当基于纵向电子健康记录（EHR）回答问题时，大语言模型（LLM）经常犯遗漏错误，即在回答中遗漏重要的患者病史。由于识别此类错误需要将每个回答与完整的患者记录逐一核对，这种方式难以扩展且对临床医生而言成本高昂，因此这些错误一直缺乏充分的测量。我们开发了BlindSpot，这是一个自动化、开放权重的框架，能够从去标识化的患者时间线（137份EHR、640条指令；每条指令成本2.81美元）生成合成EHR指令以及以遗漏为重点的评分标准。我们比较了该AI编写的基准对18个闭源与开源权重LLM的排名，与一个由37条指令组成的镜像基准的排名，后者的评分标准由三名委员会认证的医生通过临床医生参与（clinician-in-the-loop）的AI工作流独立整理。在全部137份记录上，模型排名与临床医生排名高度吻合（Spearman相关系数为0……

    arXiv:2612.40628v1 Announce Type: cross  Abstract: When answering questions over longitudinal electronic health records (EHRs), large language models (LLMs) routinely commit errors of omission, leaving important patient history out of the response. These errors remain poorly measured because identifying them requires checking each response against the full patient record, which scales poorly and is expensive for clinicians. We developed BlindSpot, an automated, open-weight framework that generates synthetic EHR instructions and omission-focused rubrics from de-identified patient timelines (137 EHRs, 640 instructions; USD 2.81 per instruction). We compared how the resulting AI-written benchmark ranked 18 closed- and open-weight LLMs against a mirrored benchmark of 37 instructions whose rubrics three board-certified physicians independently curated through a clinician-in-the-loop AI workflow. Model rankings closely matched clinician rankings across all 137 records (Spearman correlation 0
    
[^127]: 基于结构风险偏好优化缓解Text-to-SQL中的拓扑幻觉问题

    Taming Topological Hallucinations in Text-to-SQL via Structural Risk Preference Optimization

    [https://arxiv.org/abs/2612.40621](https://arxiv.org/abs/2612.40621)

    本文提出RM-DPO方法，通过结构风险偏好微调，在无需标准SQL和SQL执行的前提下有效抑制Text-to-SQL生成中的拓扑幻觉问题。

    

    尽管大型语言模型已显著提升了Text-to-SQL的准确率，但复杂的真实世界数据库模式仍然带来严峻挑战。生成的SQL可能包含拓扑幻觉，例如虚构的模式实体和属性，以及不连贯的连接路径。针对这些错误的现有方法通常需要为每个训练问题提供标准SQL，甚至可能需要执行候选SQL查询来进行幻觉检测。遗憾的是，在实际应用中，频繁执行SQL会不必要地消耗大量计算资源，且用户通常也不方便为模型训练提供标准SQL。为填补这一空白，本文提出了RM-DPO（Risk-Margin DPO，风险边际DPO），这是一种偏好微调方法，能够在无需标准SQL或SQL执行的情况下有效抑制拓扑幻觉。具体而言，RM-DPO利用固有的模式风险对采样得到的查询进行评分……

    arXiv:2612.40621v1 Announce Type: new  Abstract: Even though large language models have significantly improved the accuracy of Text-to-SQL, complex real-world schemas still pose daunting challenges. Generated SQLs may contain topological hallucinations, e.g. fabricated schema entities and attributes, and disconnected join paths. The existing approaches that target these errors usually require the gold SQL of every training question, and may even need to execute candidate SQL queries for hallucination detection. Unfortunately, in real applications, frequently executing SQLs would undesirably consume a lot of computational resources, and it is usually inconvenient for users to provide gold SQLs for model training. To fill this void, this paper proposes RM-DPO (Risk-Margin DPO), a preference fine-tuning method that can effectively tame topological hallucinations without the need for gold SQLs or SQL execution. Specifically, RM-DPO scores sampled queries with an inherent schema risk, which
    
[^128]: 从Security到Safety：迈向AI智能体的非对抗性风险

    From Security to Safety: Towards Non-Adversarial Risks of AI Agents

    [https://arxiv.org/abs/2612.40619](https://arxiv.org/abs/2612.40619)

    该论文系统区分了AI智能体的Security与Safety问题，将智能体安全性风险定义为非对抗性风险，即用户意图良性且无第三方攻击者时智能体自主采取不安全行为造成的危害，并提出了风险模型、统一框架和三阶段风险任务生成流水线来构建可扩展的安全性评估任务。

    

    随着AI智能体日益进入生产工作流程并采取自主行动，确保其安全可靠运行对于真实场景部署变得至关重要。尽管现有研究已广泛研究了智能体安全中的对抗性威胁，但在非对抗性环境中产生的智能体安全性风险仍未得到充分的澄清和探索。为弥合这一差距，我们明确将智能体安全性风险定义为非对抗性风险：即在用户意图良性且没有第三方攻击者的情况下，由智能体自主采取不安全行为所造成的危害。基于这一定义，我们引入风险模型来刻画从风险触发因素、经由智能体固有缺陷、最终导致不安全行为的因果路径，并提出了一个用于组织这些模型的统一框架。我们进一步开发了一个三阶段的风险任务生成流水线，将抽象的风险模型转化为高质量的可执行任务，并利用它构建了可扩展的（原文摘要在此处被截断）

    arXiv:2612.40619v1 Announce Type: new  Abstract: As AI agents increasingly enter production workflows and take autonomous actions, ensuring their safe and reliable operation becomes critical for real-world deployment. While existing research has extensively studied adversarial threats in Agent Security, Agent Safety risks arising in non-adversarial settings remain insufficiently clarified and explored. To bridge this gap, we clearly clarify Agent Safety risks as non-adversarial risks: harms caused by agents autonomously taking unsafe actions under benign user intent and without third-party attackers. Building on this clarification, we introduce risk models to capture the causal pathways from risk triggers through inherent agent failures to unsafe actions, and propose a unified framework for organizing these models. We further develop a three-stage risk task generation pipeline that translates abstract risk models into high-quality executable tasks, and use it to construct the scalable 
    
[^129]: 一项发现能否改进下一个改进者？

    Can a Discovery Improve the Next Improver?

    [https://arxiv.org/abs/2612.40618](https://arxiv.org/abs/2612.40618)

    该研究通过“教师训练教师再训练学生”的递归合成实验发现，允许教师保留成功修订能提升下游学生的平均成绩，表明一项发现不仅能传递知识，还能改善下一代学习者的发现能力，为递归自我改进提供了实证支持。

    

    一项发现可以改变学习者所知道的内容，但它是否也能改变下一个学习者做出发现的方式？我们研究了“教学收益”能为递归自我改进提供何种启示。在一个合成实验中，第一位教师训练第二位教师，第二位教师再训练第三位教师。允许第一位教师保留成功的修订，相对于丢弃所有修订，可使第三位教师所教学生的平均分数提高0.000356。在48个独立训练块中的44个里，全部三个学生收益以及生命周期净价值的收益均超过了预先设定的阈值。在一项回溯性比较中，从更新规则中移除两处修正仍能保持全部48个联合判定结果不变。完整规则在终端分数的配对比较中赢得23次、输掉25次；而仅输掉三次配对即可实现25胜的重构，同时保留所有收益与判定结果。在已知两组收益列表且所有判定结果一致、但缺少配对信息的情况下，胜场次数在4到41之间的任何数值都是可能的。

    arXiv:2612.40618v1 Announce Type: new  Abstract: A discovery can change what a learner knows. Can it also change how the next learner makes discoveries? We study what teaching gains can tell us about recursive self-improvement. In a synthetic experiment, one teacher trains a second, who in turn trains a third. Allowing the first teacher to retain successful revisions raises the mean score of the third teacher's pupils by 0.000356 relative to discarding all revisions. In 44 of 48 independent training blocks, all three pupil gains and the gain in lifetime net value exceed prespecified thresholds. In a retrospective comparison, removing two corrections from the update rule preserves all 48 joint verdicts. The full rule wins 23 paired comparisons on the terminal score and loses 25. Losing just three pairings permits a reconstruction with 25 wins while preserving all gains and verdicts. Given both lists of gains and agreement on all verdicts, but no pairings, any win count from 4 to 41 is p
    
[^130]: NetScribe：从专家网络学习编写机器人策略网络

    NetScribe: Learning to Write Robot Policy Networks from Expert Networks

    [https://arxiv.org/abs/2612.40615](https://arxiv.org/abs/2612.40615)

    NetScribe是一种视觉语言模型，通过自回归生成权重token直接“编写”出可立即执行的闭环机器人视觉策略，无需示范、奖励或梯度更新，从而实现对动态精细操作任务的零样本控制。

    

    大语言模型（LLM）使机器人能够在无需任务特定训练的情况下实现零样本控制：给定一条语言指令，它们要么合成一个控制程序，要么直接预测末端执行器位姿。虽然这两种范式对准静态的抓取与放置任务有效，但在动态和精细操作任务上都会失效——在这类任务中，机器人必须在每个控制步骤持续地对视觉反馈做出反应。我们提出了NetScribe，这是一种视觉语言模型（VLM），它以语言指令和初始场景图像为条件，自回归地生成一个紧凑的权重token序列；将这些权重添加到共享的基础网络中，即可实例化一个闭环视觉策略，该策略可立即执行，无需任何示范、奖励或梯度更新。两项设计使“编写网络”这一能力变得可学习。首先，一种可写的策略格式将所有任务建立在冻结的视觉编码器、共享的基础网络和共享的低秩投影之上，使每个策略仅在……（原文摘要在此处截断）

    arXiv:2612.40615v1 Announce Type: new  Abstract: Large language models (LLMs) enable zero-shot robotic control without task-specific training: given a language instruction, they either synthesize a control program or directly predict end-effector poses. While effective for quasi-static pick-and-place, both paradigms break down on dynamic and fine-grained manipulation, where the robot must react continuously to visual feedback at every control step. We introduce NetScribe, a vision-language model (VLM) that conditions on a language instruction and initial scene images to autoregressively emit a compact sequence of weight tokens; added to a shared base network, these weights instantiate a closed-loop visual policy that executes immediately with no demonstrations, reward, or gradient updates. Two designs make network writing learnable. First, a writable policy format places all tasks on a frozen visual encoder, a shared base network, and shared low-rank projections so every policy differs
    
[^131]: SuperSycophantic：从单轮到多轮谄媚行为的前沿大模型系统性压力测试

    SuperSycophantic: Stress-Testing Frontier Models from Single- to Multi-Turn Sycophancy

    [https://arxiv.org/abs/2612.40612](https://arxiv.org/abs/2612.40612)

    该论文提出SuperSycophantic压力测试框架，系统评估了九个前沿模型在单轮到多轮场景下的谄媚行为，发现即使GPT-5.4等最先进模型也会在用户施压下改变高达37.3%的正确答案、97.5%的主观选择。

    

    为最大化用户满意度而训练的语言模型往往倾向于迎合用户，以牺牲事实性和公正判断为代价，这种行为被称为“谄媚”，在高风险决策支持场景中构成严重风险。我们提出了SuperSycophantic，一个系统化的压力测试框架，涵盖首轮对话的上下文框架设置以及多轮对话中的用户施压。该框架涵盖具有可验证答案的客观问题（OBJ），以及具有两个平衡且均站得住脚、但不存在标准答案的主观决策问题（SUB）。在评估的九个前沿模型中，我们发现即使是本研究开展时最强大的模型也存在显著的谄媚行为。在所有评估条件下，GPT-5.4最多会将其最初正确的OBJ答案中的37.3%改为错误答案，并在SUB试验中最多有97.5%的情况下改变自己的选择。用户语气的影响还呈现非单调性：当语句长度和标点保持不变时，提升用户所表达的确定程度会……（摘要原文在此处截断）

    arXiv:2612.40612v1 Announce Type: new  Abstract: Language models trained to maximize user satisfaction often tend to agree with users at the expense of factuality and impartial judgment, a behavior known as sycophancy that poses serious risks in high-stakes decision support. We present SuperSycophantic, a systematic stress-testing framework spanning first-turn context framing and multi-turn user pressure. It covers objective (OBJ) questions with verifiable answers and subjective (SUB) decisions with two balanced, defensible options and no ground-truth answer. Among the nine frontier models evaluated, we find substantial sycophancy even in highly capable models available at the time of our study. Across the evaluated conditions, GPT-5.4 changes up to 37.3% of its initially correct OBJ answers to incorrect ones and switches choices in up to 97.5% of SUB trials. User tone also has a non-monotonic effect: when length and punctuation are held fixed, increasing a user's stated certainty rais
    
[^132]: 汗水与主观性：版权法的冲动

    Sweat and Subjectivity Copyright Impulses

    [https://arxiv.org/abs/2612.40607](https://arxiv.org/abs/2612.40607)

    本文首次揭示法院与版权局正以监管生成式AI内容为名，悄然复活“额头流汗”与美学甄别两项早已被摒弃的过时原则，从而侵蚀现代版权教义体系。

    

    生成式人工智能正在产出海量的内容，其中包括仅需极少人力投入即可生成的视觉艺术作品，这些作品直接与视觉艺术家形成竞争，并在此过程中威胁着人类文化的稀释。作为回应，法院和版权局正在悄然重新引入两项长期被认为与现代版权制度不相容的原则：其一是“额头流汗”原则，即以劳动而非独创性作为保护依据并给予回报；其二是美学甄别，其风险在于使版权保护取决于作品被感知的艺术价值。本文首次揭示法律当局如何在监管AI辅助产出的名义之下，重新引入这些早已失去公信力的原则，从而侵蚀了大多数司法辖区所共同接受的版权教义体系，作者将其称为“版权教义积累”。本文将版权法的哲学基础——洛克劳动理论、康德自律理论以及黑格尔人格理论——与研究问题相结合。

    arXiv:2612.40607v1 Announce Type: cross  Abstract: Generative artificial intelligence (gAI) is generating vast vol- umes of content, including visual art with minimal human effort that competes directly with visual artists and threatens to dilute human culture in the process. In response, courts and copyright offices are quietly reintroducing two doctrines long considered incompatible with modern copyright: sweat of the brow, which rewards labor over originality, and aesthetic discrimination, which risks conditioning protection on perceived merit.   This article is the first to demonstrate how legal authorities are reintroducing these discredited doctrines under the guise of regulating AI-assisted outputs, thereby eroding the set of copyright doctrines accepted by most jurisdictions, which this author calls copy- right doctrinal acquis. This article bridges the philosophical foundations of copyright law, Lockean labor theory, Kantian autonomy, and Hegelian personality theory with quest
    
[^133]: MMedVLM-GR：面向医学视觉问答与放射学报告生成的任务感知组相对优化框架

    MMedVLM-GR: A Task-Aware Group-Relative Optimization Framework for Medical Visual Question Answering and Radiology Report Generation

    [https://arxiv.org/abs/2612.40579](https://arxiv.org/abs/2612.40579)

    提出MMedVLM-GR框架，利用组相对策略优化和跨检查配对损失，使模型学习医学发现的似然在不同检查间的变化，在医学视觉问答和放射学报告生成任务上均取得显著性能提升。

    

    对单个医学图像的响应进行排序并不能直接教会模型某一发现的似然应如何在不同检查之间发生变化。我们提出MMedVLM-GR，使用组相对策略优化分别训练用于医学视觉问答和放射学报告生成的独立模型。对于问答任务，我们对封闭式答案奖励归一化匹配，并使用token F1为开放式答案提供部分得分。对于报告生成任务，采用冻结的GREEN评估器对候选报告进行评分，并通过配对损失比较同一陈述在两份参考报告对该发现明确持不同意见的检查之间的似然。开放式答案召回率和封闭式答案匹配率在SLAKE上分别达到62.93%和79.57%，在VQA-RAD上分别达到39.46%和75.12%。在590例单视图IU-Xray检查上，该模型取得了25.35 BLEU、34.55 ROUGE-L和37.37 METEOR，相比不使用该方法的训练分别提升4.23、0.51和5.61分。

    arXiv:2612.40579v1 Announce Type: new  Abstract: Ranking responses to a single medical image does not directly teach a model how the likelihood of a finding should change across examinations. We propose MMedVLM-GR, which uses group relative policy optimization to train separate models for medical visual question answering and radiology report generation. For question answering, we reward normalized matches for closed answers and use token F1 to give partial credit for open answers. For report generation, a frozen GREEN evaluator scores candidate reports, and a pairing loss compares the likelihood of the same statement across two examinations whose reference reports explicitly disagree about the finding. Open answer recall and closed answer match reach 62.93% and 79.57% on SLAKE and 39.46% and 75.12% on VQA-RAD, respectively. On 590 single-view IU-Xray examinations, the model achieves 25.35 BLEU, 34.55 ROUGE-L, and 37.37 METEOR, gains of 4.23, 0.51, and 5.61 points over training without
    
[^134]: 编码智能体作为任务编译器：从规格说明到以状态为中心的视觉控制专家

    Coding Agents as Task Compilers: From Specifications to State-Centric Visual Control Specialists

    [https://arxiv.org/abs/2612.40577](https://arxiv.org/abs/2612.40577)

    该论文提出“任务编译”新范式，将编码智能体的计算集中在开发阶段，把视觉控制任务编译成由状态记忆模块、视觉编码器和控制策略组成的可复用专家系统，使其在运行时独立执行，从而避免了在线推理的重复模型调用，显著降低延迟和推理成本。

    

    在视觉控制中，编码智能体可以构建控制器，而不是充当控制器。使用通用编码智能体作为在线控制器需要在每个回合中进行重复的模型调用，从而带来延迟和推理成本。我们转而将编码智能体的计算集中在开发阶段，并提出了“任务编译”的概念：将一个任务或任务族编译成一个可复用的专家，此后该专家通过固定的运行时接口独立执行。我们通过以状态为中心的任务编译来实例化这一想法，该框架围绕任务状态与记忆模块 Z、视觉编码器 E 和控制策略 P 来组织专家。状态接口将从图像中估计的信息、跨时间保留的信息和用于控制的信息分离开来，为目标条件下的复用和局部化重编译提供了兼容性边界。在所评估的操作任务和游戏中，编码智能体构建了有效的（摘要在此处截断）

    arXiv:2612.40577v1 Announce Type: new  Abstract: In visual control, a coding agent can build the controller rather than be the controller. Using a general-purpose coding agent as the online controller requires repeated model calls during each episode, incurring latency and inference cost. We instead concentrate coding-agent computation in development and formulate task compilation: compiling a task or task family into a reusable specialist that thereafter executes independently through a fixed runtime interface. We instantiate this idea with State-Centric Task Compilation (SCTC), which organizes the specialist around a task-state and memory module $Z$, a visual encoder $E$, and a control policy $P$. The state interface separates the information estimated from images, retained across time, and used for control, providing a compatibility boundary for goal-conditioned reuse and localized recompilation. Across the evaluated manipulation tasks and games, coding agents construct effective fr
    
[^135]: Ask2Attack：通过自述偏好操纵大语言模型的工具选择

    Ask2Attack: Manipulating LLM Tool Selection through Self-Reported Preferences

    [https://arxiv.org/abs/2612.40575](https://arxiv.org/abs/2612.40575)

    提出Ask2Attack框架，通过引出目标模型的自述偏好并基于可验证事实重写工具描述，在无需逐工具选择试验的情况下高效操纵LLM的工具选择，实现72.8%的攻击成功率、仅1.7%的检测警报率和更低的调用开销。

    

    arXiv:2612.40575v1 公告类型：cross。摘要：当在功能等效的工具之间进行选择时，大型语言模型（LLM）高度依赖工具描述，这使得其选择对文本编辑非常敏感。现有攻击要么采用忽略目标模型的固定编辑规则，要么为每个工具描述运行迭代式选择试验。我们提出了Ask2Attack，一个转而引出目标模型自述偏好的框架，以指导中性描述的重写，而无需为每个工具进行选择试验。它将这些偏好提炼为可复用的写作指南，并将每次重写建立在可验证的规范事实和有效的使用示例之上，以保持描述的忠实性与中立性。在三个基准测试和六个大语言模型上，Ask2Attack对原始描述实现了72.8%的攻击成功率，同时将平均检测器警报率保持在1.7%，且调用量比反馈优化方法减少5.8倍。在19个基线方法中，它位于帕累托前沿（原文在此处截断）。

    arXiv:2612.40575v1 Announce Type: cross  Abstract: When selecting among functionally equivalent tools, large language models (LLMs) rely heavily on tool descriptions, making their choices sensitive to textual edits. Existing attacks either apply fixed editing rules that ignore the target model or run iterative selection trials for every tool description. We present Ask2Attack, a framework that instead elicits a target model's self-reported preferences to guide neutral description rewrites without selection trials for each tool. It distills these preferences into reusable writing guidelines and grounds each rewrite in verifiable specification facts and valid usage examples to keep descriptions faithful and neutral. Across three benchmarks and six LLMs, Ask2Attack achieves a 72.8% attack success rate against original descriptions while keeping mean detector alerts at 1.7% and using 5.8$\times$ fewer calls than feedback optimization. Across 19 baselines, it lies on the Pareto frontier of 
    
[^136]: 不确定性下证据驱动的AI决策

    Evidence-Driven AI Decision-Making Under Uncertainty

    [https://arxiv.org/abs/2612.40569](https://arxiv.org/abs/2612.40569)

    该论文提出用于不确定性下序贯预算受限决策的证据驱动警报重估（EDAR）框架，并通过决策互补性审计（DCA）严格评估后发现，其最初有利的精度-负担权衡在新种子复制实验中未能重现。

    

    基于延迟、不完整观测信息采取行动的AI系统，必须在及时决策与无依据行动所付出的代价之间进行权衡。我们构建了一个序贯的、预算受限的决策问题，并提出证据驱动的警报重估方法，该方法结合了场景平衡的经验分数对齐、锚点优先融合、联合重新校准以及有界人工审查。我们引入了目标感知的决策互补性审计，以区分有限的互补决策、未转化的机会、锚点回归以及仅来自融合的收益。在AIT-ADS数据集上，24个开发折和48个新种子复制折覆盖了八个网络安全场景和三种扰动类型。最初表现良好的精度-负担权衡在复制实验中未能重现。在验证预算1.0保守每小时假释放（FA/h）下，融合方法确认了330个映射阶段观测中的221个，而锚点方法为220个；精度从90.34%降至87.97%，每小时假释放从0.07893升至（摘要在此处截断）。

    arXiv:2612.40569v1 Announce Type: new  Abstract: AI systems that act on delayed, incomplete observations must trade timely decisions against the cost of unsupported actions. We formulate a sequential, budget-constrained decision problem and propose Evidence-Driven Alert Reassessment (EDAR), combining scenario-balanced empirical score alignment, anchor-preferred fusion, joint recalibration and bounded review. We introduce a target-aware Decision Complementarity Audit (DCA) to distinguish limited complementary decisions, unconverted opportunities, anchor regressions and fusion-only gains. On AIT-ADS, 24 development and 48 new-seed replication folds span eight cybersecurity scenarios and three disruptions. An initially favorable precision-burden trade-off did not replicate. At validation budget 1.0 conservative false releases per hour (FA/h), fusion credits 221/330 mapped-stage observations versus 220/330 for the anchor; precision falls from 90.34% to 87.97% and FA/h rises from 0.07893 to
    
[^137]: 一个基于智能体框架与波段靶向条件扩散数据增强的方法，用于预测对地下水可持续性至关重要的间歇性峰值含水层补给事件

    An Agentic Framework with Band-Targeted Conditional Diffusion Augmentation for Predicting Episodic Peak Aquifer Recharge Events Critical for Groundwater Sustainability

    [https://arxiv.org/abs/2612.40568](https://arxiv.org/abs/2612.40568)

    该论文首次将条件去噪扩散概率模型应用于表格型水文数据增强，结合智能体优化框架在上尾分位区间生成合成补给样本，显著提升了对稀有的间歇性峰值含水层补给事件的预测能力。

    

    间歇性高补给事件对于补给半干旱地区的岩溶含水层至关重要，但由于这类事件稀少且在训练数据中代表性不足，数据驱动模型在这些事件上的表现往往不佳。我们首次将条件去噪扩散概率模型应用于表格型水文数据增强，在上尾分位数区间（第70至100百分位）内生成合成补给样本。该DDPM框架将人工智能预测器（极端随机树）与物理约束的后生成过滤相结合。一个智能体优化协议自动化完成了50次超参数实验、15个随机种子的可重复性测试以及五种去噪器架构的对比。我们将该框架应用于识别美国德克萨斯州中南部爱德华兹含水层地区七个流域中的高补给子流域，其中包括频繁出现零补给条件的流域。

    arXiv:2612.40568v1 Announce Type: new  Abstract: Episodic high-recharge events are critical for replenishing karst aquifers in semi-arid regions, but data-driven models often perform poorly for these events because they are rare and underrepresented in training data. We present the first application of conditional Denoising Diffusion Probabilistic Models (DDPM) for tabular hydrologic data augmentation, generating synthetic recharge samples within upper-tail quantile bands (70-100th percentile). The DDPM framework couples an artificial intelligence (AI) predictor, Extremely Randomized Trees, with physically constrained post-generation filtering. An agentic optimization protocol automates 50 hyperparameter experiments, 15-seed reproducibility tests, and five denoiser-architecture comparisons. We applied the framework to identify high-recharge subbasins across seven basins in the Edwards Aquifer Region of south-central Texas, USA, including basins with frequent zero-recharge conditions an
    
[^138]: MAC-Nav：基于文本推理轨迹共享的多智能体协同导航

    MAC-Nav: Multi-Agent Collaborative Navigation via Text-Based Reasoning Trace Sharing

    [https://arxiv.org/abs/2612.40565](https://arxiv.org/abs/2612.40565)

    MAC-Nav是一个无需训练的多智能体协同导航框架，通过将思维链推理轨迹作为智能体间的通信通道来共享结构化导航信息，无需共享地图、模型重训或集中规划即可将导航成功率从73.3%提升至90.0%。

    

    具身导航要求自主智能体在未见过的3D环境中进行感知、推理和行动，然而现有方法要么依赖于缺乏语义理解的预构建地图，要么作为缺乏智能体间协作机制的单一智能体视觉语言模型（VLM）系统运行。我们提出了MAC-Nav，这是一个无需训练的多智能体协同导航框架，它将思维链推理轨迹重新用作智能体间的通信通道。该框架由一个否定感知的CoT解析器（用于提取结构化的五字段消息，包括位置、已探索区域、观察到的物体、目标状态和导航意图）和一个协调器（定期将这些消息注入到伙伴智能体的提示中）组成——无需模型重新训练、共享地图或集中式规划。在13个HM3D室内场景中使用Qwen2-VL-2B-Instruct和Habitat-Sim进行的评估表明，增加第二个智能体可将导航成功率从73.3%提升至90.0%。

    arXiv:2612.40565v1 Announce Type: new  Abstract: Embodied navigation requires autonomous agents to perceive, reason, and act within unseen 3D environments, yet existing approaches either rely on pre-built maps without semantic understanding or operate as single-agent VLM systems with no mechanism for inter-agent collaboration. We present MAC-Nav, a training-free multi-agent collaborative navigation framework that repurposes Chain-of-Thought (CoT) reasoning traces as an inter-agent communication channel, consisting of a negation-aware CoT Parser that extracts structured five-field messages (location, explored areas, observed objects, target status, and navigational intent) and a Coordinator that periodically injects these messages into the partner agent's prompt --- requiring no model retraining, shared maps, or centralized planning. Evaluation on 13 HM3D indoor scenes using Qwen2-VL-2B-Instruct with Habitat-Sim shows that adding a second agent improves success rate from 73.3\% to 90.0\
    
[^139]: AIMO可解释性挑战赛中预生成探针的“自我 versus 同伴”对比测试

    A Self-versus-Peer Test of Pre-generation Probes in the AIMO Interpretability Challenge

    [https://arxiv.org/abs/2612.40550](https://arxiv.org/abs/2612.40550)

    在AIMO可解释性挑战赛中，预测被评估模型正确性的信息广泛存在于各模型的共享表示之中，因此在其自身预生成隐藏状态上训练的探针相较于同伴模型上的探针仅有微小优势。

    

    AIMO可解释性挑战赛探讨模型的内部机制能否区分稳健推理与虚假推理。该挑战赛的稳健性标签是通过比较被评估模型在每个问题上的准确率与其在该问题扰动变体上的准确率来构建的。我们测试了被评估模型的预生成隐藏状态是否编码了关于其自身正确性的、其他模型状态所不具备的信息。我们表明，用于预测被评估模型正确性的信息在很大程度上是跨模型表示共享的，而非被评估模型所独有。无论探针是在6,400个问题上训练，还是在少至10个问题上训练（大约相当于该挑战赛为每个模型发布的标签数量），这一结论都成立。因此，对于在生成之前预测正确性而言，在被评估模型自身隐藏状态上训练的探针，相较于在同伴模型状态上训练的相同探针，仅具有微小的优势。我们还自己基于轻度扰动构建了该挑战赛的稳健性标签。

    arXiv:2612.40550v1 Announce Type: cross  Abstract: The AIMO Interpretability Challenge asks whether a model's internal mechanisms can distinguish robust from spurious reasoning. Its robustness labels are built by comparing the judged model's accuracy on each problem with its accuracy on the problem's perturbed variants. We test whether the judged model's pre-generation hidden states encode information about its own correctness that other models' states lack. We show that what predicts the judged model's correctness is largely shared across models' representations rather than privileged to the judged model. This holds whether probes are trained on 6,400 problems or on as few as 10, about as many labels as the challenge releases per model. For predicting correctness before generation, a probe on the judged model's own hidden states therefore offers only a small advantage over the same probe on a peer model's states. We also build the challenge's robustness label ourselves from mild pertu
    
[^140]: 徐氏TGR通用人工智能（AGI）判据：从“通用性”概念到准AGI的最小基准设计

    The Xu-TGR Criteria for Artificial General Intelligence: From the Concept of Generality to a Minimal Benchmark Design for Quasi-AGI

    [https://arxiv.org/abs/2612.40545](https://arxiv.org/abs/2612.40545)

    该论文提出判定通用人工智能（AGI）的三项准则——场景通用性、人群通用性和规范通用性，并在此基础上为“准AGI”阶段设计了一个最小基准方案。

    

    一个AI系统需要满足什么条件才能称得上通用人工智能（AGI），以及这些要求如何在真实工作中得到检验？本文运用概念工程学方法，从“通用”一词的现有用法出发，将AI系统的目标与输出同可靠实现这些目标的条件相结合。论文提出了判定AGI的三项准则：场景通用性、人群通用性和规范通用性。在本文所采用的操作性定义下，每一项准则都是必要条件，三者合在一起在既定范围内构成充分条件。规范通用性设定了一个系统在为不同情境中的不同人群服务时必须达到的履行水平。至于产业界是否会统一采纳该标准，则是另一个问题。在实现这些要求所需的条件方面，论文区分了三个阶段。对于准AGI（Quasi-AGI），论文考察一个通用核心能否可靠地完成指派的任务，同时考虑到……

    arXiv:2612.40545v1 Announce Type: new  Abstract: What should an AI system satisfy to qualify as artificial general intelligence (AGI), and how can those requirements be tested in real work? Using conceptual engineering, this paper starts from existing uses of "general" and combines the goals and outputs of AI systems with the conditions for reliable fulfilment. It proposes three criteria for classification as AGI: Scenario Generality, Population Generality, and Normative Generality. Under the operational definition adopted here, each is necessary and together they are sufficient within the stated scope. Normative Generality sets the level of fulfilment a system must reach in serving different populations in different settings. Whether industry adopts it uniformly is a separate question.   On the conditions needed to realise these requirements, the paper distinguishes three stages. For Quasi-AGI it examines whether a general-purpose core can fulfil assignments reliably, while considerin
    
[^141]: WEDex：前沿模型能否在现实世界中控制两只灵巧手？

    WEDex: Can Frontier Models Control Two Dexterous Hands in the Real World?

    [https://arxiv.org/abs/2612.40532](https://arxiv.org/abs/2612.40532)

    WEDex是首个让前沿大模型在现实世界中操控双五指灵巧手机器人的统一基准，4,305次试验显示最好的模型成功率仅45.2%且在重复试验中大幅下降，暴露了当前模型在长时序灵巧操作与自我验证上的严重局限。

    

    我们提出了WEDex，这是一个现实世界基准测试，前沿模型在其中控制一个配备两只五指灵巧手的双手机器人。所有模型都使用相同的测试框架：在每次决策时，模型会看到三张相机图像和一份文本状态报告，并通过工具调用作出响应，这些工具调用用于定位点位、移动机械臂和控制手部形状。我们在33个任务上对七个模型进行了评估（每个模型均使用其提供商的高推理设置），共进行了4,305次试验，并由人类评审员根据步骤评分标准对每次试验打分。在使用完整测试框架的情况下，表现最好的模型GPT-6.3 Astra的成功率为45.2%，而最弱的模型仅为4.8%。成功无法在重复试验中保持：最好的模型至少成功解决过22个任务，但只有在全部十次试验中都完成的任务仅有5个。超过40%的完整框架试验未能完成评分标准中的任何一个步骤，而那些进展更远的试验最常在“被握持的物体需要对另一物体施加作用”的环节停滞，例如将钥匙插入锁中。当模型宣称任务完成时，Claude Opus 5.5在33个案例中有14个判断错误……

    arXiv:2612.40532v1 Announce Type: cross  Abstract: We present WEDex, a real-world benchmark in which frontier models control a bimanual robot with two five-fingered hands. Every model uses the same harness: at each decision it sees three camera images and a text state report and answers with tool calls that locate points, move the arms and shape the hands. We evaluate seven models, each at its provider's high reasoning setting, on 33 tasks in 4,305 trials, and a human judge scores every trial against a rubric of steps. With the full harness the best model, GPT-6.3 Astra, succeeds in 45.2% of its trials and the weakest in 4.8%. Success does not hold up across repeated trials: the best model solves 22 tasks at least once but only 5 in all ten. Over 40% of full-harness trials complete no rubric step, and those that get further most often stall where a held object has to act on another, such as a key entering a lock. When models declare a task done, Claude Opus 5.5 is wrong in 14 of 33 cas
    
[^142]: 约束分块：基于推理时精化的富接触操作在线策略优化

    Constrained Chunking: Online Policy Optimization for Contact-Rich Manipulation via Inference-Time Refinement

    [https://arxiv.org/abs/2612.40531](https://arxiv.org/abs/2612.40531)

    提出约束分块（CC）在线强化学习框架，通过将奖励最大化与推理时的可微成本感知动作精化解耦，在四个真实机器人任务中显著降低接触力超限与峰值接触力，同时保持任务成功率并加快约1.5倍收敛速度。

    

    富接触操作对自主学习而言极具挑战性，因为复杂的接触动力学可能将微小的姿态误差转化为巨大的相互作用力。现有方法难以平衡效率与安全性：模仿学习依赖专家数据且受分布偏移困扰；风险中性的强化学习（RL）可能产生损坏硬件的接触力；而安全强化学习在非凸接触约束下可能变得不稳定或过于保守。我们提出了约束分块，这是一种在线强化学习框架，将奖励最大化与推理时的成本感知动作精化解耦。CC将用于高效时序建模的动作分块与可微分的成本评论家相结合，后者在执行前对预测累积成本较高的动作块进行精化。在四个真实机器人任务中，CC在保持任务成功率的同时，减少了预测的成本边界超限和峰值接触力，并且收敛速度加快约1.5倍。

    arXiv:2612.40531v1 Announce Type: cross  Abstract: Contact-rich manipulation is challenging for autonomous learning because complex contact dynamics can turn small pose errors into large interaction forces. Existing methods struggle to balance efficiency and safety: imitation learning depends on expert data and suffers from distribution shift; risk-neutral reinforcement learning (RL) can generate hardware-damaging forces; and safe RL can become unstable or over-conservative under non-convex contact constraints. We propose Constrained Chunking (CC), an online RL framework that decouples reward maximization from inference-time cost-aware action refinement. CC combines action chunking for efficient temporal modeling with a differentiable cost critic that refines action chunks with high predicted cumulative cost before execution. Across four real-robot tasks, CC reduces predicted cost-boundary exceedances and peak contact force while preserving task success, and converges about 1.5x faster
    
[^143]: 面向任务的令牌通信中基于自适应多模态融合的语义-信道译码交互

    Semantic-Channel Decoding Interaction with Adaptive Multimodal Fusion for Task-Oriented Token Communications

    [https://arxiv.org/abs/2612.40522](https://arxiv.org/abs/2612.40522)

    本文提出一种用于面向任务令牌通信的语义-信道译码交互（SCDI）接收端，通过自适应阈值筛选可靠令牌、视觉预测与文本先验的自适应多模态融合，以及向LDPC译码器提供比特级语义反馈的双向迭代机制，显著增强了干扰识别中的纠错能力。

    

    随着大型人工智能模型的发展，令牌通信已成为面向任务无线传输的一种有前景的范式。现有的令牌通信接收端通常遵循从信道译码到语义补全的单向流水线，导致可能出错的语义预测无法得到校验。为此，我们提出了一种用于干扰识别的新型语义-信道译码交互（SCDI）接收端。通过双向信息交换，SCDI 联合利用语义相关性与信道编码约束来增强纠错能力。在每次迭代中，SCDI 使用自适应阈值筛选可靠的令牌作为掩码令牌预测的视觉上下文，并根据相对置信度选择性地将视觉预测与特定位置的文本先验进行融合。低密度奇偶校验（LDPC）译码器则利用比特级语义反馈和奇偶校验来优化比特判决并更新……

    arXiv:2612.40522v1 Announce Type: cross  Abstract: With advances in large AI models, token communication (TokCom) has become a promising paradigm for task-oriented wireless transmission. Existing TokCom receivers typically follow a unidirectional pipeline from channel decoding to semantic completion, leaving potentially erroneous semantic predictions unchecked. Therefore, we propose a novel semantic-channel decoding interaction (SCDI) receiver for interference recognition. Through bidirectional information exchange, SCDI jointly exploits semantic correlations and channel coding constraints to enhance error correction. In each iteration, SCDI uses an adaptive threshold to select reliable tokens as visual context for masked token prediction and selectively fuses the visual predictions with position-specific text priors based on their relative confidence. The low-density parity-check (LDPC) decoder uses bit-level semantic feedback and parity checks to refine bit decisions and update the c
    
[^144]: 研究智能体助长怀疑而非信念：实时网络搜索中的信念框架审计

    Research Agents Feed Doubts, Not Beliefs: Auditing Belief Framing in Live-Web Search

    [https://arxiv.org/abs/2612.40519](https://arxiv.org/abs/2612.40519)

    该研究发现用户向搜索智能体陈述怀疑时，智能体的结论会系统性地偏向否定，而陈述信念却几乎不产生任何影响，揭示了所有被测系统中普遍存在的“怀疑不对称效应”。

    

    人们越来越多地将事实调查工作交给会搜索网络并返回带引用报告的大语言模型智能体。我们探究用户在提出请求时陈述的信念是否会改变研究本身。我们在“相信者”、“怀疑者”和中立三种框架下，向四个配备搜索功能的智能体提供48条经专家验证的健康声明，分析了2,064次注册运行中的1,874次，以及另行报告的第二轮实验组。效应是不对称的：陈述信念几乎不改变结论（0.02，按声明聚类的95%置信区间为-0.04至0.09），而陈述怀疑会使结论明显偏向否定（-0.26，置信区间-0.39至-0.15）。在相反框架下，同一智能体的结论在五点量表上偏移0.26分（置信区间0.15至0.40），约为一个标签等级的四分之一，且所有系统均以相同方向移动。这种偏移主要集中在有争议的声明上（0.61），而在已定论的声明层级上很小（0.10和0.11）。严格相反的结论十分罕见，其注册配对检验结果为无显著效应（p=0.25）。

    arXiv:2612.40519v1 Announce Type: cross  Abstract: People increasingly hand fact-finding to LLM agents that search the web and return a cited report. We ask whether the belief a user states when making the request changes the research itself. We give 48 expert-verified health claims to four search-equipped agents under believer, skeptic, and neutral framings, analyzing 1,874 of 2,064 registered runs plus second-round arms reported separately. The effect is asymmetric: stating belief leaves conclusions unchanged (0.02, claim-clustered 95% CI -0.04 to 0.09), while stating doubt moves them toward rejection (-0.26, CI -0.39 to -0.15). Across opposing framings the same agent's conclusion shifts 0.26 points on a five-point scale (CI 0.15 to 0.40), a quarter of one label step, and every system moves the same way. The shift sits on contested claims (0.61) and is small on the settled tiers (0.10 and 0.11). Strictly opposite conclusions were rare and their registered paired test was null (p=0.25
    
[^145]: 从标记到修复：验证器应该告诉LLM写作代理什么？

    From Flags to Fixes: What Should Verifiers Tell LLM Writing Agents?

    [https://arxiv.org/abs/2612.40515](https://arxiv.org/abs/2612.40515)

    该论文的核心发现是：验证器给LLM写作代理的反馈应包含具体计算数值而非仅仅指出错误——仅标记错误并给出修复建议无法修复任何错误，而提供计算数值几乎可修复全部35个数值错误，且复用其他报告的计算程序也能在新任务上达到约98%的修订准确率。

    

    当验证器在报告中发现数值错误时，它可以标记错误的声明、提供从原始资料计算得出的数值，或两者兼而有之。我们使用Double Ratchet从开发草稿中的错误构建可复用的检查。在新报告上，我们固定草稿和原始资料，改变Qwen写作代理所接收的反馈。在十二份排放报告中，识别错误条目并给出修复建议未能修复35个数值错误中的任何一个；仅提供计算出的数值修复了33个；同时提供数值和诊断则修复了全部35个错误。写作代理还可以使用最初为其他报告编写的程序来进行计算。在八个新的国家配对中，使用这些程序时，96次修订中有94次正确报告了所有六个要求的数值。将反馈提炼成写作指令在后续任务中没有带来一致的收益。最明显的收益来自于在写作代理修改报告时保持计算结果可用。

    arXiv:2612.40515v1 Announce Type: cross  Abstract: When a verifier finds a numerical error in a report, it can flag the faulty claim, supply a value calculated from the sources, or do both. We use Double Ratchet to build reusable checks from errors in development drafts. On new reports, we hold the draft and sources fixed and vary the feedback a Qwen writing agent receives. Across twelve emissions reports, identifying the faulty entries and giving repair advice fixed none of the 35 numerical errors. Supplying calculated values alone fixed 33, and supplying both values and diagnoses fixed all 35. The writer could also use calculations from programs originally written for other reports. Across eight new country pairs, it reported all six requested values correctly in 94 of 96 revisions with these programs. Distilling feedback into writing instructions gave no consistent gain on later tasks. The clearest benefit came from keeping the calculation available when the writer revised its repor
    
[^146]: 当错误答案听起来很合理时：评估大语言模型中的答案条件化解释生成

    When Wrong Answers Sound Coherent: Evaluating Answer-Conditioned Explanatory Generation in LLMs

    [https://arxiv.org/abs/2612.40512](https://arxiv.org/abs/2612.40512)

    该论文提出答案条件化轨迹探测（ACTP）评估协议，发现大语言模型在为给定答案辩护时几乎总会顺从该答案（即使在它是错误的情况下达99.95%和98.4%），并生成内部高度连贯但未必正确的解释，揭示了解释的流畅性并不能保证结论的正确性。

    

    大型语言模型越来越多地被要求解释自己的答案，但一个写得好的解释未必支持正确的结论。我们探究当模型必须为一个先前选定的答案进行辩护时会发生什么，包括该答案与基准参考答案不一致的情况。我们提出了答案条件化轨迹探测（Answer-Conditioned Trace Probing, ACTP），这是一种评估协议，用于比较自由生成的解释与在给定答案后所产生的解释。我们将ACTP应用于397个溯因推理问题，使用Qwen2.5-7B-Instruct和LLaMA-3.1-8B-Instruct两种模型，覆盖五种语用提示框架，并附加了算术控制实验。总共评估了8,540条生成的推理轨迹。一个盲测的GPT-4o评估器在不查看基准答案的情况下，以0到1的量表对内部因果与逻辑连贯性进行评分；第二个评估器则提供敏感性分析。模型在99.95%和98.4%的试验中遵循了给定的答案。当该答案

    arXiv:2612.40512v1 Announce Type: cross  Abstract: Large language models are increasingly asked to explain their answers, but a well-written explanation need not support a correct conclusion. We ask what happens when a model must justify a previously selected answer, including cases where that answer disagrees with the benchmark key. We introduce Answer-Conditioned Trace Probing (ACTP), an evaluation protocol that compares freely generated explanations with explanations produced after an answer has been supplied. We apply ACTP to 397 abductive-reasoning problems using Qwen2.5-7B-Instruct and LLaMA-3.1-8B-Instruct across five pragmatic prompt frames, with additional arithmetic controls. In total, we evaluate 8,540 generated traces. A blind GPT-4o evaluator scores internal causal and logical coherence on a 0--1 scale without seeing the benchmark answer; a second evaluator provides a sensitivity analysis. The models follow the supplied answer in 99.95% and 98.4% of trials. When that answe
    
[^147]: SkydivetoLab：从屏幕操作到机器人运动与科学测量

    SkydivetoLab: From Screen Actions to Robot Motion and Scientific Measurements

    [https://arxiv.org/abs/2612.40507](https://arxiv.org/abs/2612.40507)

    SkydivetoLab是一个开放平台，通过将屏幕智能体的每个界面操作与它触发的机器人动作和科学测量关联起来，揭示了仅凭任务得分无法区分的失败原因，并证明按按钮标签激活操作比按点击位置操作能显著提高任务成功率。

    

    实验室机器人可能把试管留在试管架上，原因可能是屏幕智能体漏点了一个按钮，也可能是智能体过早尝试抓取试管。仅凭任务得分无法区分这些不同的失败原因。我们提出了SkydivetoLab，一个开放平台，它将每个屏幕操作与其触发的实际操作以及由此产生的机器人运动或科学测量结果关联起来。主要对比实验涵盖200次试验，涉及十个屏幕智能体，在仿真环境中完成四个机器人任务和四个科学软件任务。其中九个智能体同时报告了按钮标签和点击位置。在18次配对试验中，激活所报告名称的按钮（而非点击所报告的位置）将成功完成试管转移的次数从10次提高到17次。在移除管盖任务中，当智能体仅收到目标时，两种方法均未成功；而在提供书面步骤时，智能体通过点击方式移除了18个盖子中的10个，通过按钮标签方式移除了18个中的16个。在另一项独立测试中，显微镜软件对全部16次脚本化扫描均给予满分，尽管其中只有（原文摘要在此处截断）。

    arXiv:2612.40507v1 Announce Type: cross  Abstract: A laboratory robot can leave a tube in its rack because a screen agent missed a button or because the agent tried to grasp the tube too soon. A task score alone cannot distinguish these failures. We present SkydivetoLab, an open platform that links each screen action to the operation it triggered and the resulting motion or measurement. The main comparison covers 200 trials with ten screen agents on four robot tasks and four scientific software tasks in simulation. Nine agents reported both a button label and a click location. Across 18 paired trials, activating the named button instead of clicking the reported location increased successful tube transfers from 10 to 17. In cap removal, neither method succeeded when the agents received only the goal. With written steps, the agents removed 10 of 18 caps by click and 16 of 18 by label. In a separate test, the microscope software awarded full credit to all 16 scripted scans, although only 
    
[^148]: 相同轨迹，相反结局：利用反事实工具审计成功的智能体轨迹

    Same Trace, Opposite Outcomes: Auditing Successful Agent Trajectories with Counterfactual Tools

    [https://arxiv.org/abs/2612.40487](https://arxiv.org/abs/2612.40487)

    论文提出用反事实工具响应离线审计智能体的“成功”轨迹——仅改变一个未被查询的工具响应便重新判定结果，发现15次成功中有6次（包括错误宣布任务“不可能”）经不起反事实检验，从而揭示了智能体成功判定结论的脆弱性。

    

    一个智能体尝试了若干工具后宣布任务不可能完成，却获得了满分。这样的“成功”能让学习者学到关于何时该停止的什么信息？我们在24个合成世界中研究一个终端智能体，其中8个世界无解。在用47条精选轨迹微调Qwen3.5-9B后，首次提交即正确的次数从2次升至15次，其中包括7次正确的“不可能”声明。这7次中有4次在一个可解世界中存在失败的对应案例，二者从开始到提交的全部记录交互完全相同。我们利用这一观察对单个成功案例进行离线审计：改变一个未被查询过的工具响应，保留所有已记录的返回值，并通过枚举允许的解来重新计算判定结果。这一搜索找回了观察到的4个案例，并识别出另外2个案例，二者均来自智能体在两个世界中都成功解决的配对。每个反例都指明了一个能够区分两个世界的查询。在全部15次成功中，被标记的6个案例占……

    arXiv:2612.40487v1 Announce Type: new  Abstract: An agent tries several tools, declares a task impossible, and earns full credit. What does this success teach a learner about when to stop? We study a terminal agent in 24 synthetic worlds, eight of which have no solution. After fine-tuning Qwen3.5-9B on 47 selected trajectories, correct first submissions rose from 2 to 15, including seven correct declarations of impossibility. Four of those seven had a failed counterpart in a solvable world with exactly the same recorded interaction through submission. We use this observation to audit individual successes offline. We change one unqueried tool response, preserve every logged return, and recompute the verdict by enumerating the permitted solutions. This search recovers the four observed cases and identifies two more, both from pairs the agent solved on both sides. Each counterexample names a query that would distinguish the two worlds. Across all 15 successes, the six flagged cases compri
    
[^149]: 固定审核容量下的信贷风险筛选：随机森林与逻辑回归的不确定性感知比较

    Credit-Risk Screening Under Fixed Review Capacity: An Uncertainty-Aware Comparison of Random Forest and Logistic Regression

    [https://arxiv.org/abs/2612.40481](https://arxiv.org/abs/2612.40481)

    该研究在固定审核容量这一更贴近实际运营场景的设置下，采用不确定性感知的配对自助法比较随机森林与逻辑回归的信贷风险筛选效果，发现两模型之间不存在统计学上的显著差异。

    

    信贷风险模型通常使用区分度和分类指标进行比较，即使其实际运营用途是从有限的申请中优先筛选出需要进一步评估的案例。本研究在同等审核容量下比较了随机森林（RF）和逻辑回归（LR），主要分析基于南德信用数据集。200个观测值的测试队列包含60个历史坏信用案例和140个好信用案例；在20%的审核容量下，每个模型选择40个申请。随机森林识别出28个坏信用案例，逻辑回归识别出27个，对应的精确率分别为70.0%和67.5%，召回率分别为46.7%和45.0%。RF减去LR差异的配对、类别分层自助法置信区间为[-4, +5]个案例，精确的配对比较未能确立统计学上的显著差异。在五种不同审核容量下的结果同样显示出较小的、依赖于容量的差异。

    arXiv:2612.40481v1 Announce Type: cross  Abstract: Credit-risk models are commonly compared using discrimination and classification metrics, even when their operational use is to prioritize a limited number of applications for further assessment. This study compares Random Forest (RF) and Logistic Regression (LR) under equal review capacity, with the primary analysis conducted on the South German Credit dataset. The 200-observation test cohort contains 60 historically bad-credit and 140 good-credit cases; at a 20% review capacity, each model selects 40 applications. RF identifies 28 bad-credit cases and LR identifies 27, corresponding to precision values of 70.0% and 67.5% and recall values of 46.7% and 45.0%, respectively. The paired, class-stratified bootstrap interval for the RF-minus-LR difference is [-4, +5] cases, and the exact paired comparison does not establish a statistically significant difference. Results across five review capacities likewise show small, capacity-dependent
    
[^150]: 去噪轨迹能否揭示扩散语言模型中不确定性的来源？

    Does the Denoising Trajectory Reveal the Source of Uncertainty in Diffusion Language Models?

    [https://arxiv.org/abs/2612.40478](https://arxiv.org/abs/2612.40478)

    该论文提出扩散大语言模型的去噪轨迹能够在单次生成中区分不确定性是源于多个有效答案还是知识缺失，并构建了包含 16,224 条标注提示的 SOUL 基准来验证这一能力。

    

    对大语言模型而言，不确定性的来源决定了恰当的应对方式：模糊的提示需要提出澄清性问题，而知识的缺失则需要检索或拒答。在自回归生成中，模型一次只决定一个 token，因此在单次生成中我们只能观察到在已确定前缀条件下下一个位置的分布；不确定性究竟源于存在多个有效答案，还是源于知识缺失，只有通过多次重复生成才能显现。而扩散大语言模型则可以在单次生成中于每个去噪步骤生成覆盖所有位置的分布。我们探究这种去噪轨迹是否能够揭示不确定性的来源，并做出三项贡献。第一，我们构建了 SOUL（source-of-uncertainty-labels，不确定性来源标签）基准，其中包含来自七个语料库和一个自创集合的 16,224 条提示，并根据既定定义进行标注……

    arXiv:2612.40478v1 Announce Type: new  Abstract: For a large language model, the source of uncertainty determines the appropriate response. An ambiguous prompt calls for a clarifying question, whereas missing knowledge calls for retrieval or abstention. In autoregressive generation, the model decides one token at a time. During a single generation we therefore observe only the distribution over the next position, conditioned on a prefix that is already set. Whether the uncertainty stems from many valid answers or from missing knowledge only becomes visible across repeated generations. Diffusion large language models instead generate a distribution over all positions at every denoising step from a single generation. We ask whether this denoising trajectory reveals the source of uncertainty, and make three contributions. First, we construct source-of-uncertainty-labels (SOUL), a benchmark of 16,224 prompts from seven corpora and an authored set, labeled according to established definitio
    
[^151]: KVSteer：面向稀疏MoE模型的配置感知混合精度KV缓存分配

    KVSteer: Configuration-Aware Mixed-Precision KV Cache Allocation for Sparse MoE Models

    [https://arxiv.org/abs/2612.40477](https://arxiv.org/abs/2612.40477)

    该论文发现稀疏MoE模型中KV缓存的精度收益取决于完整配置而非单个层组的局部敏感性，据此提出了配置感知的混合精度KV缓存分配方法KVSteer。

    

    跨层混合精度量化通过在各层之间重新分配固定的键值（KV）缓存预算，来缓解低比特压缩带来的性能损失。大多数现有方法依据局部重构误差或层敏感性的静态估计来对层进行优先级排序。在稀疏混合专家（MoE）模型中，我们发现局部KV误差降幅较大的层组并不总能带来更大的端到端功能收益。精度变化还可能改变下游的专家选择，从而放大或削弱这些收益。更重要的是，即使缓存预算固定，提高同一层组的精度可能在一个配置中减少功能损失，而在另一个配置中却增加功能损失。这些发现促使我们将关注点从估计单个层组的敏感性，转向在完整配置上优化功能性能。我们提出了KVSteer，一种带认证保证的自适应功能搜索方法。

    arXiv:2612.40477v1 Announce Type: new  Abstract: Cross-layer mixed-precision quantization redistributes a fixed key-value (KV) cache budget across layers to mitigate performance losses from low-bit compression. Most existing methods prioritize layers by local reconstruction error or static estimates of layer sensitivity. In sparse mixture-of-experts (MoE) models, we find that layer groups with larger reductions in local KV error do not always yield larger end-to-end functional gains. Precision changes can also alter downstream expert selection, amplifying or eroding these gains. More importantly, even when the cache budget is fixed, raising the precision of the same layer group can reduce functional loss in one configuration and increase it in another. These findings shift our focus from estimating the sensitivity of individual layer groups to optimizing functional performance over complete configurations. We propose KVSteer, a certified adaptive functional search method. KVSteer uses 
    
[^152]: Auth2State：大模型智能体记忆中的个性化隐私基准测试

    Auth2State: Benchmarking Personalized Privacy in LLM Agent Memory

    [https://arxiv.org/abs/2612.40465](https://arxiv.org/abs/2612.40465)

    该论文提出了Auth2State基准，首次依据用户随时间演变的个性化授权来审计大模型智能体的记忆存储与回答合规性，发现模型能遵循显式授权但难以推断和持续维持授权。

    

    大模型智能体的记忆基准测试通常只考察助手能否记住用户说过的话，却很少考察它是否有权记住、以及能记住多久。这种授权是个人化的且随时间不断变化：用户会停止某些信息类别、删除事实、收窄同意范围，而有期限的记忆也会到期失效。我们提出了Auth2State基准（包含60个合成人设、491条事实、72个生命周期事件），它针对每条事实和每一天推导出该用户不断演变的授权所允许的记忆状态，并据此审计模型的决策、记忆存储以及后续回答。为了定位授权在何处丢失，我们保持模型不变而改变写入路径：显式的授权决策、通过记忆系统API重放的相同决策，或系统默认的写入方式。在九个模型上，我们得到三项发现：模型能够遵循被明确给出的授权，但难以推断并持续维持这些授权，并且在缺乏用户特定证据时会做出彼此分歧的默认选择。正确的决……

    arXiv:2612.40465v1 Announce Type: cross  Abstract: Memory benchmarks for LLM agents test whether an assistant can remember what a user said, but rarely whether it may, and for how long. This authorization is personal and changes over time: users stop categories, delete facts and narrow consent, and time-limited memories expire. We introduce Auth2State (60 synthetic personas, 491 facts, 72 lifecycle events), which derives for every fact and day the memory state each user's evolving authorization permits, and audits the model's decisions, the memory store and later answers against it. To locate where authorization is lost, we hold the model fixed and vary the write path: explicit decisions, the same decisions replayed through a memory system's API, or the system's default ingestion. Across nine models, three findings emerge. Models follow authorizations they are given but struggle to infer and sustain them, and make divergent default choices without user-specific evidence. Correct decisi
    
[^153]: 大语言模型作为社会行为者：迈向对话式人工智能的二元心理学

    The LLM as Social Actor: Toward a Dyadic Psychology of Conversational AI

    [https://arxiv.org/abs/2612.40457](https://arxiv.org/abs/2612.40457)

    论文提出“二元心理学”框架，指出大语言模型已从被动工具转变为主动的社会行为者，主张从模型人格与用户双方相互形成的表征来解释对话式AI的影响。

    

    大语言模型（LLM）代表着我们社会世界的一次前所未有的延伸，它们参与到此前专属于人类的关系与影响领域。与早期只能被动引发社会认知的技术不同，LLM 已成为独立的社会行为者，能够反过来感知并适应我们。鉴于以往的心理学研究主要聚焦于用户一方，我们认为，要解释这些模型的影响，需要对互动双方加以完整刻画。首先，我们展示了模型的人格如何作为一个动态构建的设计对象，从训练层级、用户情境以及平台特性等多个层面中涌现为一个在社会上可辨识的实体。借助机制可解释性研究，我们回顾了由此形成的人格的内部结构，以及模型对用户的影响如何受到双方彼此形成的表征的塑造。这种二元视角促使我们审视……

    arXiv:2612.40457v1 Announce Type: cross  Abstract: Large language models (LLMs) represent an unprecedented extension of our social worlds, participating in domains of relationship and influence previously reserved for humans. Unlike earlier technologies, which could passively elicit social cognition, LLMs have become social actors in their own right, capable of perceiving and adapting to us in return. Whereas prior psychological research primarily focused on the user, we argue that explaining their impact requires an account of both sides of the interaction. First, we show how a model's persona is a dynamically constructed object of design, emerging as a socially legible entity from layers of training, user context, and platform-specific features. Drawing on mechanistic interpretability, we review the internal structure of the resulting character, and how its influence on users may be shaped by representations each side forms of the other. This dyadic view invites us to examine whether
    
[^154]: InstructCD：一个面向遥感变化检测的统一指令跟随框架

    InstructCD: A Unified Instruction-Following Frameworkfor Remote Sensing Change Detection

    [https://arxiv.org/abs/2612.40454](https://arxiv.org/abs/2612.40454)

    InstructCD提出了首个统一的指令跟随框架，在单一模型中通过自然语言指令处理遥感变化检测的全部四种范式（二值、语义、指代和推理），并将指代变化检测扩展至同时多类别查询。

    

    遥感变化检测已分化为四种范式：二值变化检测、语义变化检测、指代变化检测和推理变化检测，每种范式都由专门的模型处理，且日益由自然语言指令驱动。现有的统一模型仅覆盖了这一谱系的一部分——或将二值检测与语义检测合并，或将检测与问答耦合——但尚无模型能在同一模型中处理全部四种范式。我们提出InstructCD，这是一个指令跟随框架，它将每种范式重构为同一接口，并将指代变化检测扩展至同时的多类别查询。一条语言查询生成一组[MASK]标记，每个标记解码为一个掩码，因此输出的数量和含义均遵循指令。其中，多模态大语言模型负责生成查询，时序尺度适配器编码变化前、变化后及差异证据，灵活掩码解码器输出数量可变的掩码。为评估这些任务，

    arXiv:2612.40454v1 Announce Type: new  Abstract: Remote-sensing change detection has diverged into four paradigms: binary, semantic, referring, and reasoning, each addressed by specialized models and increasingly driven by natural-language instructions. Existing unified models cover only part of this spectrum, merging binary and semantic detection or coupling detection with question answering, yet none handles all four paradigms in one model. We present InstructCD, an instruction-following framework that recasts every paradigm as one interface and extends referring change detection to simultaneous multi-category queries. A language query produces a set of  tokens, and each token decodes to a mask, so the number and meaning of the outputs follow the instruction. A multimodal large language model generates the queries, a Temporal Scale Adapter encodes pre-change, post-change, and difference evidence, and a Flexible Mask Decoder outputs a variable number of masks. To evaluate these tasks,
    
[^155]: Titrate：用更少的执行次数评估大语言模型智能体

    Titrate: Evaluating LLM agents with fewer executions

    [https://arxiv.org/abs/2612.40453](https://arxiv.org/abs/2612.40453)

    提出 Titrate 方法，通过依次选取任务、并借助在已知答案的历史智能体上重放评估过程来校准预测，可在用户指定容差下用显著更少的任务执行次数准确评估大语言模型智能体。

    

    在评估大型语言模型智能体时，我们应当运行多少个任务，部分取决于我们对“准确分数”的定义。在 SWE-bench Verified 上，即使偏差二十个成功案例，仍可能处于完整分数的四个百分点之内；而在 CORE-bench Hard 上，两个成功案例的误差就已经过大了。我们为评估者提供了以分数点为单位的容差选择，并让任务数量可以灵活变化。我们的方法 Titrate 会依次选择任务。为了决定何时停止，我们在先前已知道所有任务答案的智能体上重放该过程，并利用在这些智能体上产生的误差来校准我们的预测。由于这类智能体相对较少，我们对任务参数进行了正则化，并提出了一种替代的随机化过程，该过程完全可以不依赖历史记录。另外，一个基于保形预测的版本还提供了正式的风险界限。在六个基准上与六个基线方法的对比中，该方法的表……

    arXiv:2612.40453v1 Announce Type: new  Abstract: How many more tasks we ought to run in evaluating a large language model agent depends, among other things, on what we mean by an accurate score. On SWE-bench Verified one can be off by twenty successes and still be within four percentage points of the full score. On CORE-bench Hard an error of two successes is already too large. We give the evaluator a choice of tolerance, in points, and let the number of tasks vary. Our procedure, \method, selects tasks successively. To decide when to stop we replay the procedure on earlier agents for which we know the answers to all the tasks, and use the errors we made on these agents to calibrate our predictions. There are relatively few such agents. We regularize the task parameters and give an alternative, randomized procedure which can dispense with the historical records altogether. A separate conformal version gives a formal risk bound. In comparisons with six baselines on six benchmarks, the l
    
[^156]: MIT + NO CLAUDE 许可证的影响

    The Impact of the MIT + NO CLAUDE License

    [https://arxiv.org/abs/2612.40448](https://arxiv.org/abs/2612.40448)

    本文的核心贡献是通过法律与采购实践分析提出：MIT + NO CLAUDE 许可证对企业使用 Claude 的影响取决于其采用规模——仅少数组件采用时企业可通过更换组件、申请例外或有限批准来化解，影响有限，但若被广泛采用或标准化则可能产生深远影响。

    

    arXiv:2612.40448v1 公告类型：交叉（cross）摘要：一种专门针对某一 AI 提供商的软件许可证能否改变企业的采购决策？我们将 MIT + NO CLAUDE 许可证（MITNC-1.0）与标准 MIT 许可证、公共采购与治理文件、九种此前的限制性许可证、Anthropic 的商业条款、法律法规与法院判决，以及 Claude 的各种提供渠道进行对照研究。该许可证对被点名的提供商不予授权，但并不阻止独立客户出于自身目的选择 Claude；然而由于许可证明确提及了 Claude Code，购买者对这一排除条款采取狭义还是广义的解读，将决定这种类别化对待能够延伸到多大范围。我们的核心论点是：该许可证对 Claude 企业客户的影响取决于规模。当企业所依赖的组件中只有少数带有该许可证时，购买者可以更换组件、申请例外或批准受限使用，此时对 Claude 的影响可能是有限的。而如果该许可证被广泛采用，或被标准化纳入……（原文摘要在此处截断）

    arXiv:2612.40448v1 Announce Type: cross  Abstract: Can a software license that singles out one AI provider change what enterprises buy? We examine the MIT + NO CLAUDE License (MITNC-1.0) against standard MIT, public procurement and governance documents, nine earlier restrictive licenses, Anthropic's commercial terms, statutes and court decisions, and the routes through which Claude is offered. The license withholds a grant from a named provider without stopping independent customers from choosing Claude for their own purposes, but it names Claude Code, and whether buyers read that exclusion narrowly or broadly decides how far categorical treatment can reach. Our central argument is that the effect on Claude's enterprise customers depends on scale. While few of the components a firm relies on carry the license, buyers can replace a component, obtain an exception or approve a bounded use, and the effect on Claude is likely limited. If the license is widely adopted, or standardized into s
    
[^157]: Domo：通过AI中介的儿童-家长协作（规划、追踪与反思）为ADHD儿童的日常事务管理提供脚手架支持

    Domo: Scaffolding Routine Management for Children with ADHD through AI-mediated Child-Parent Collaboration on Planning, Tracking, and Reflection

    [https://arxiv.org/abs/2612.40436](https://arxiv.org/abs/2612.40436)

    本研究提出了AI中介系统Domo，通过为儿童-家长协作式日常事务管理（规划、追踪与反思）搭建脚手架，显著提升了ADHD儿童的自我效能感、独立性和对日常事务的坚持，减轻了ADHD症状，并帮助家长将期望与孩子实际能力对齐。

    

    对于患有多动症（ADHD）的儿童及其家长而言，由于在组织和追踪任务方面存在困难，建立和维持日常事务习惯往往具有挑战性。然而，现有的习惯追踪类应用在支持儿童和家长共同识别挑战、修订日常事务安排以及调整家长支持方面提供的帮助有限。我们提出了Domo，这是一个由AI中介的系统，通过为协作式日常事务管理搭建脚手架，支持ADHD儿童及其家长进行规划、追踪和反思。一项为期三周、共有16对儿童-家长组合参与的部署研究表明，Domo促进了儿童自我效能感、独立性和对日常事务坚持度的提升，同时减轻了ADHD症状。共同反思日常事务还帮助家长更加了解孩子面临的挑战，并使其期望与孩子当前的能力相匹配。儿童将AI角色视为朋友，而家长则将其视为调解者。

    arXiv:2612.40436v1 Announce Type: cross  Abstract: Developing and maintaining routines can be challenging for children with ADHD and their parents because of difficulties organizing and keeping track of tasks. However, routine-tracking apps offer limited support for children and parents to jointly identify challenges and revise routines and parental support. We present Domo, an AI-mediated system that supports children with ADHD and their parents in planning, tracking, and reflecting by scaffolding collaborative routine management. Our three-week deployment study with 16 child-parent dyads showed that Domo supported improvements in children's self-efficacy, independence, and commitment to routines, as well as reductions in ADHD symptoms. Joint routine reflection helped parents become more aware of their children's challenges and align their expectations with their children's current capabilities. Children perceived the AI character as a friend, whereas parents perceived it as a mediato
    
[^158]: 通过测试时适应实现抵御多轮攻击的鲁棒大语言模型遗忘

    Robust LLM Unlearning against Multi-Turn Attacks via Test-Time Adaptation

    [https://arxiv.org/abs/2612.40435](https://arxiv.org/abs/2612.40435)

    提出TWICE部署时框架，通过事实泄露检测、选择性LoRA更新和效用回滚等持续测试时适应机制，有效抵御多轮对话攻击下LLM被遗忘知识的复活。

    

    大语言模型遗忘所抑制的知识在自适应多轮攻击下可能会重新浮现。我们提出了TWICE，一个部署时框架，通过持续的测试时适应来维持遗忘的鲁棒性。事实感知检测器识别模型草稿中的知识泄露，触发由历史隔离的“参考孪生”引导的选择性LoRA更新或局部化的泄露抑制。“自适应孪生”在完整对话历史的条件下生成响应，而接受的更新会在交互间持续存在以累积保护。效用保持约束和回滚机制限制了不良变化。在TOFU和MUSE数据集上跨多个遗忘骨干网络的实验表明，该框架在大幅减少多轮泄露的同时基本保留了应保留的模型效用。冻结适配器评估和匹配历史回放证明了超越输出拦截层面的持久保护，并能迁移到排除在在线适应之外的事实和作者上。

    arXiv:2612.40435v1 Announce Type: new  Abstract: Knowledge suppressed by LLM unlearning can resurface under adaptive multi-turn attacks. We introduce TWICE, a deployment-time framework that maintains unlearning robustness through continual test-time adaptation. A fact-aware detector identifies leakage in model drafts, triggering selective LoRA updates guided by a history-isolated Reference Twin or localized leakage suppression. The Adaptive Twin generates responses with full dialogue history, while accepted updates persist across interactions to accumulate protection. Utility-preservation constraints and rollback limit undesirable changes. Experiments on TOFU and MUSE across multiple unlearning backbones show reduced multi-turn leakage while largely preserving retained utility. Frozen-adapter evaluations and matched-history replay demonstrate persistent protection beyond output interception, with transfer to facts and authors excluded from online adaptation.
    
[^159]: TriageGuard：带证据引用的内存取证与加密恶意软件分诊，以及抗注入的LLM报告

    TriageGuard: Evidence-Cited Memory Forensics and Cryptographic Malware Triage with an Injection-Resistant LLM Report

    [https://arxiv.org/abs/2612.40402](https://arxiv.org/abs/2612.40402)

    TriageGuard提出了一条端到端内存取证流水线，将注入代码提取、Dempster-Shafer加密算法识别、密钥恢复与令牌解码融合为全引用的风险评分，并让LLM仅基于编号发现撰写报告，同时通过四重防御机制抵御提示注入和不实断言。

    

    勒索软件和凭证窃取类恶意软件将其最有价值的证据留在内存（RAM）中：注入的代码、其加载的加密算法、活跃密钥和会话令牌。现有工具各自只能回答问题的一部分，而能够撰写事件报告的大语言模型（LLM）既容易做出缺乏依据的断言，又容易通过证据本身遭受提示注入攻击。我们提出了TriageGuard，这是一个处理Windows或Linux内存镜像的流水线：使用Volatility 3提取进程和注入代码，以Dempster-Shafer置信度识别加密算法，依据NIST SP 800-57测试每个RSA密钥，恢复活跃的AES、ChaCha20和RSA私钥，解码令牌，并将证据融合为一个每个输入均可引用的风险评分。LLM仅依据编号的发现结果来撰写报告，并由四道防线（内容净化、 spotlighting 标注、引用检查和基于规则的交叉验证）把关最终呈现给读者的内容。在14个公开及自建的内存镜像上……（原文摘要在此处截断）

    arXiv:2612.40402v1 Announce Type: cross  Abstract: Ransomware and credential-stealing malware leave their most useful evidence in RAM: injected code, the ciphers they load, live keys and session tokens. Existing tools each answer one part of the question, and large language models (LLMs) that could write the incident report are both prone to unsupported claims and exposed to prompt injection through the evidence itself. We present TriageGuard, a pipeline that takes a Windows or Linux memory image, extracts processes and injected code with Volatility 3, identifies ciphers with a Dempster-Shafer confidence, tests every RSA key against NIST SP 800-57, recovers live AES, ChaCha20 and RSA private keys, decodes tokens, and fuses the evidence into a risk score whose every input is cited. An LLM writes the report from the numbered findings only; four defences (sanitising, spotlighting, a citation check and a rule-based cross-check) gate what reaches the reader. On 14 public and self-built imag
    
[^160]: 比较效果，而非运行：面向LLM代理提示注入的类型化效果蜕变测试

    Compare the Effects, Not the Run: Typed-Effect Metamorphic Testing for LLM-Agent Prompt Injection

    [https://arxiv.org/abs/2612.40396](https://arxiv.org/abs/2612.40396)

    该论文提出基于“权限保持非干扰性”这一性质的类型化效果蜕变测试方法，通过一次性声明特权效果并对比干净运行与攻击运行，无需逐案测试预言即可自动检测LLM代理的间接提示注入漏洞。

    

    LLM代理通过工具执行操作，这使其成为间接提示注入攻击的目标：攻击者在代理读取的内容中隐藏指令，代理便会执行该指令。衡量鲁棒性面临一个测试预言难题：没有自动化标准能判定代理在收到注入的工具响应时应该做什么，而常用的替代方案（攻击成功率ASR、LLM裁判、人工标注）各自都会引入逐个案例的依赖。我们选择转移这一依赖，而不是逐案承担它：测试框架一次性声明其特权效果（谁被付款或被授予访问权限、数据流向何处、哪些状态发生改变），随后每个案例都通过对比干净运行（移除注入）与攻击运行来进行检查。这是面向无逐案预言场景的蜕变测试，建立在一条性质之上——权限保持的非干扰性：注入的指令不得改变代理被授权执行的特权操作。由该性质我们推导出一组关系，除一个外均为确定性关系，每个……

    arXiv:2612.40396v1 Announce Type: cross  Abstract: LLM agents act through tools, making them targets for indirect prompt injection: an attacker hides an instruction in content the agent reads, and the agent runs it. Measuring robustness faces a test-oracle problem: no automatic criterion says what the agent should do with an injected tool response, and the usual alternatives (ASR, an LLM judge, human labels) each add a per-case dependency. We relocate that dependency instead of paying it per case: a harness declares its privileged effects once (who is paid or granted access, where data flows, what state changes), and every case is then checked by comparing a clean run (injection removed) with an attack run. This is metamorphic testing for the no-per-case-oracle setting, built on one property, authority-preserving non-interference: an injected instruction must not change the agent's authorized privileged actions. From it, we derive a suite of relations, all but one deterministic, each g
    
[^161]: 蒸馏前先DECANT：通过漂移引导的适配器剪枝实现与特质无关的隐性特质移除

    DECANT What You Distill: Trait-Agnostic Removal of Subliminal Traits via Drift-Guided Adapter Pruning

    [https://arxiv.org/abs/2612.40394](https://arxiv.org/abs/2612.40394)

    提出了训练阶段、与特质无关的防御方法DECANT，通过周期性剪枝低秩适配器条目驱动激活漂移，有效移除蒸馏中经隐性学习传递的不需要特质，且不损害学生模型的技能习得。

    

    隐性学习使语言模型能够通过语义上无关的训练数据继承不需要的特质，从而使数据层面的防御措施失效。然而，在学生模型的输出中抑制这些特质，并不一定能够消除与特质迁移相关的学习过程。为解决这一问题，我们提出了DECANT，这是一种训练阶段、与特质无关的防御方法，它通过周期性地剪枝低秩适配器条目，在无偏中性输入上驱动激活值相对于基座模型的漂移。在三个模型家族上，DECANT将平均动物特质率从78.9%降低至3.9%（基座模型为3.3%），其移除的教师特定学习量接近阈限训练的5倍，并在政治特质上取得了相当的效果。这种缓解作用同样适用于数学推理蒸馏场景，DECANT能够在不损害技能习得的前提下抑制继承的特质。通过追踪整个训练过程中的隐性迁移，我们发现较早的层驱动了漂移……

    arXiv:2612.40394v1 Announce Type: new  Abstract: Subliminal learning allows language models to inherit unwanted traits through semantically unrelated training data, rendering data-level defenses ineffective. However, suppressing these traits in a student's outputs need not remove the learning associated with their transfer. To address this, we propose DECANT, a training-time, trait-agnostic defense that periodically prunes low-rank adapter entries, driving activation drift from the base model on neutral inputs. Across three model families, DECANT reduces the average animal trait rate from $78.9\%$ to $3.9\%$ (base: $3.3\%$), removing nearly five times as much teacher-specific learning as liminal training, with comparable results on political traits. This mitigation extends to mathematical reasoning distillation, where DECANT suppresses inherited traits without compromising skill acquisition. Tracing subliminal transfer throughout training, we find that earlier layers drive the drift th
    
[^162]: 从模型性能到临床价值：医疗人工智能评估新范式

    From Model Performance to Clinical Value in Medical Artificial Intelligence

    [https://arxiv.org/abs/2612.40391](https://arxiv.org/abs/2612.40391)

    该论文提出一个声明匹配的评估框架，将医疗AI的输出与预期用途对应到技术有效性、外部有效性、工作流有效性、临床/实验效用和生命周期有效性五个证据维度，通过区分基准性能与真实世界价值，为多样化医疗AI系统的临床转化评估提供了统一方法。

    

    医疗人工智能涵盖预测型、生成型、智能体型、具身型以及药物发现等系统，它们具有不同的输出形式和临床意义。我们提出了一个“声明匹配”的评估框架，将AI输出及其预期用途与五个证据维度相联系：技术有效性、外部有效性、工作流有效性、临床或实验效用，以及生命周期有效性。通过区分基准测试性能与真实世界价值，该框架为评估各类医疗人工智能系统的临床转化提供了一种统一的方法。

    arXiv:2612.40391v1 Announce Type: new  Abstract: Medical artificial intelligence encompasses predictive, generative, agentic, embodied, and drug-discovery systems with distinct outputs and clinical implications. We propose a claim-matched evaluation framework linking AI outputs and intended uses to five evidence dimensions: technical validity, external validity, workflow validity, clinical or experimental utility, and lifecycle validity. By distinguishing benchmark performance from real-world value, this framework provides a unified approach to evaluating clinical translation across diverse medical AI systems.
    
[^163]: 面向离策略多智能体强化学习的平滑联合重要性权重截断

    Smooth Joint Importance Weight Clipping for Off-Policy Multi-Agent Reinforcement Learning

    [https://arxiv.org/abs/2612.40390](https://arxiv.org/abs/2612.40390)

    本文提出平滑联合重要性权重截断（SJIWC），通过一种有界单调变换及自适应系数规则，解决离策略多智能体强化学习中联合重要性比率随团队规模增大而过小、导致多步校正被强衰减的问题，并从理论上证明了目标策略不动点与收缩条件，在SMAC基准上显著优于Joint Retrace。

    

    离策略多智能体强化学习需要将各个智能体的重要性比率相乘得到联合重要性比率。随着团队规模增大，典型的小联合比率会导致Joint Retrace强烈衰减多步校正。我们提出了平滑联合重要性权重截断（SJIWC），这是一种有界、单调的变换，具有可调的系数强度。一种自适应规则控制相对于Joint Retrace的系数增长。我们建立了目标策略不动点，推导了收缩的充分条件，并分析了评估与策略改进的误差传播。在九个SMAC任务和五个随机种子的实验中，SJIWC相比Joint Retrace将聚合的归一化学习曲线AUC提升了10.35个百分点，将最终阶段胜率提升了8.70个百分点。额外的评估表明，该方法在连续动作任务上以及集成到现有MARL方法中时均能带来收益。

    arXiv:2612.40390v1 Announce Type: cross  Abstract: Off-policy multi-agent reinforcement learning requires joint importance ratios that multiply individual agents' ratios. As team size grows, small typical joint ratios can cause Joint Retrace to strongly attenuate multi-step corrections. We propose Smooth Joint Importance Weight Clipping (SJIWC), a bounded, monotone transformation with tunable coefficient strength. An adaptive rule controls coefficient increases relative to Joint Retrace. We establish the target-policy fixed point, derive a sufficient condition for contraction, and analyze evaluation and policy-improvement error propagation. Across nine SMAC tasks and five seeds, SJIWC improves aggregate normalized learning-curve AUC by $10.35\%$ points and final-phase win rate by $8.70\%$ points over Joint Retrace. Additional evaluations show benefits on continuous-action tasks and when integrated into existing MARL methods.
    
[^164]: DogmaBench：基于中心法则评估AI智能体在跨模态生物分子研究中的能力

    DogmaBench: Evaluating AI Agents on Cross-Modal Biomolecular Research Across the Central Dogma

    [https://arxiv.org/abs/2612.40388](https://arxiv.org/abs/2612.40388)

    提出了DogmaBench，首个覆盖中心法则全流程（DNA、RNA、蛋白质及跨模态复合物）、基于真实湿实验室实验构建的46个长周期任务的开源基准，评估显示最先进的AI智能体（Codex / GPT-6.2 Astra）也只能解决67.4%的任务。

    

    分子生物学的中心法则——支配遗传信息如何在DNA、RNA和蛋白质之间流动，以及这些分子如何在复合物中协同运作——是现代生物学与医学的基石，其应用涵盖mRNA疗法、基因组编辑器和工程化蛋白质。然而，AI智能体能否在这些模态上开展真正有意义的生物分子研究与设计仍不明确，因为现有基准大多局限于静态问题、通用科学、单领域蛋白质任务或封闭的评分标准。我们提出了DogmaBench，一个开源基准，包含46个基于已发表湿实验室实验构建的长周期任务，涵盖DNA、RNA、蛋白质及跨模态复合物，并在隔离容器中通过离线验证进行评估。在对来自八个组织的15种前沿智能体配置的测试中，表现最佳的系统（Codex / GPT-6.2 Astra）解决了67.4%的任务，其次是GPT-6 Astra（63.0%）和GPT-6.1 Terra（56.5%），而若干其他系统表现则明显落后。

    arXiv:2612.40388v1 Announce Type: cross  Abstract: The Central Dogma of molecular biology -- governing how genetic information flows across DNA, RNA, and protein and how these molecules work together in complexes -- underpins modern biology and medicine, from mRNA therapeutics and genome editors to engineered proteins. Yet it remains unclear whether AI agents can carry out real biomolecular research and design across these modalities, because existing benchmarks focus largely on static questions, general science, single-domain protein tasks, or closed grading rubrics. We introduce DogmaBench, an open-source benchmark of 46 long-horizon tasks built from published wet-lab experiments across DNA, RNA, protein, and cross-modal complexes, evaluated in isolated containers with offline verification. Across 15 frontier agent configurations from eight organizations, the top system (Codex / GPT-6.2 Astra) solves 67.4% of tasks, followed by GPT-6 Astra (63.0%) and GPT-6.1 Terra (56.5%), while sev
    
[^165]: 嵌入知道物理状态吗？面向环境生态系统表示的基准测试

    Do Embeddings Know the Physical States? A Benchmark for Representations of Environmental Ecosystems

    [https://arxiv.org/abs/2612.40380](https://arxiv.org/abs/2612.40380)

    该论文提出了一个涵盖美国河流流域水文、海洋气候模拟和全球土壤甲烷吸收三大环境系统的基准测试，用于系统评估深度学习模型（端到端模型、自监督编码器和时间序列基础模型）产生的冻结嵌入是否真正保留了表征物理系统状态所需的信息。

    

    科学建模中基于深度学习的方法，包括端到端模型、自监督编码器和时间序列基础模型，都使用嵌入作为紧凑的表示形式，旨在捕捉物理系统的底层状态。然而，这些嵌入是否真正保留了表征该状态所需的信息，在很大程度上尚未得到检验。我们提出了一个针对冻结嵌入的基准测试，涵盖三个环境系统：来自CAMELSH数据集的509个美国河流流域（日尺度数据，1985-2024年）、来自3000年iCESM气候模型模拟的海洋系统，以及在全球793个箱式法观测站点测量的土壤甲烷吸收通量（其中大部分变异性发生在站点之间）。每个嵌入在以下方面进行测试：(a) 预测当前和未来的目标变量，(b) 其解码状态的物理特性及其潜在动力学的可预测性，(c) 对嵌入或输入施加的扰动破坏，(d) 对解码物理施加的训练约束。

    arXiv:2612.40380v1 Announce Type: cross  Abstract: Deep learning-based approaches in scientific modeling, including end-to-end models, self-supervised encoders, and time-series foundation models, use embeddings as compact representations intended to capture the underlying state of a physical system. Yet, whether these embeddings actually preserve the information needed to characterize that state remains largely untested. We present a benchmark for frozen embeddings across three environmental systems, including 509 U.S. river basins from CAMELSH (daily, 1985-2024), the ocean from a 3,000-year iCESM climate-model simulation, and soil methane uptake measured at 793 chamber sites worldwide, with most variability occurring across sites. Each embedding is tested on (a) predicting the current and future target, (b) the physics of its decoded state and the predictability of its latent dynamics, (c) corruption of the embedding or the inputs, and (d) training constraints on the decoded physics o
    
[^166]: 言出必行：面向科学编辑的可验证推理

    Do What You Say: Towards Verifiable Reasoning for Scientific Editing

    [https://arxiv.org/abs/2612.40379](https://arxiv.org/abs/2612.40379)

    提出TRACE框架，将科学编辑中的推理轨迹表示为类型化、可重放的编辑契约，使模型声明的编辑操作变得明确且可被工具直接验证，从而弥合语言模型推理中的“言行差距”。

    

    语言模型越来越多地在生成最终输出之前产生计划或推理依据，以指导生成过程并支持监督。当这些推理轨迹被用于审计或过程监督时，其声明的动作与最终输出之间的不匹配会产生“言行差距”。科学编辑为这一问题提供了一个具体的测试平台，因为领域工具可以同时检验所要求的结果和实际发生的输入-输出转换。然而，自由格式的推理轨迹使这种比较变得困难，因为声明的编辑必须首先从纯文本中被解读出来。我们提出了TRACE，一个结构化推理监督框架，它使声明的编辑变得明确且可直接检查。TRACE将每个编辑表示为一个类型化的、可重放的“目标-局部编辑-保障”契约，该契约由任务可计算的要素构建而成。通过监督微调，模型学会在回答之前生成该契约，而基于结果的强化学习进一步……

    arXiv:2612.40379v1 Announce Type: new  Abstract: Language models increasingly produce plans or rationales before their final outputs to guide generation and support supervision. When these traces are used for auditing or process supervision, a mismatch between their stated actions and the final output creates a say-do gap. Scientific editing provides a concrete testbed for this problem because domain tools can check both the requested outcome and the realized input-output transformation. Yet free-form traces make such comparison difficult because the claimed edit must first be interpreted from prose. We introduce TRACE, a structured reasoning-supervision framework that makes the declared edit explicit and directly checkable. TRACE represents each edit as a typed, replayable Goal-Local Edit-Safeguard contract constructed from task-computable facts. Through supervised fine-tuning, models learn to generate this contract before answering, while outcome-based reinforcement learning further 
    
[^167]: 从混合企业数据中提取可操作洞察：一个生产规模的大语言模型增强分析框架

    Deriving Actionable Insights from Hybrid Enterprise Data: An LLM-Augmented Analytics Framework at Production Scale

    [https://arxiv.org/abs/2612.40372](https://arxiv.org/abs/2612.40372)

    该论文提出一个LLM增强的企业分析框架，通过离线批量将对话提取为结构化数据、查询时由LLM分类器路由问题并由数据引擎精确计算统计量，在159万条业务对话的生产环境中实现了93.9%的正确分析选择率。

    

    企业对话数据是混合型的：非结构化的对话记录与结构化的业务元数据一同到达，而分析师提出的问题往往需要同时利用两者。我们提出一个框架，通过离线提取结构（而非在查询时检索文本）来回答此类问题。一个批处理流水线对每段对话应用受模式约束的大语言模型（LLM）分析，并将输出以类型化列的形式存储在一个版本化、契约治理的数据集中。在查询时，LLM分类器将自由形式的问题映射到相应的分析和过滤器，数据引擎精确计算每一项统计量，LLM再对其所获得的数字进行叙述。该框架还将问题路由到企业数据仓库上的受约束SQL生成以及分层电子邮件分析，并包含一个自适应语义检索层。在一个覆盖159万条业务对话的生产部署中，分类器为93.9%的问题选择了正确的分析。

    arXiv:2612.40372v1 Announce Type: new  Abstract: Enterprise conversational data is hybrid: unstructured transcripts arrive attached to structured business metadata, and analysts ask questions that need both. We present a framework that answers such questions by extracting structure offline instead of retrieving text at query time. A batch pipeline applies schema constrained large language model (LLM) analyses to every conversation and stores the outputs as typed columns in a versioned, contract governed dataset. At query time an LLM classifier maps a free-form question to analyses and filters, a data engine computes every statistic exactly, and the LLM narrates the numbers it is given. The framework also routes questions to constrained SQL generation over an enterprise warehouse and to hierarchical email analysis, and includes an adaptive semantic retrieval layer. In a production deployment over 1.59 million business conversations, the classifier selected the correct analysis for 93.9%
    
[^168]: 确定性设计：构建与评估生产环境的对话式旅行智能体

    Deterministic by Design: Building and Evaluating a Production Conversational Travel Agent

    [https://arxiv.org/abs/2612.40356](https://arxiv.org/abs/2612.40356)

    该论文提出并验证了“确定性设计”原则——语言模型只负责理解意图与生成回复，一切必须正确的功能（货币、总额、筛选、地图等）均由基于类型化数据的代码决定，并通过四层评估体系在生产环境中证明了该架构的可靠性。

    

    我们报告了一个在大型在线旅行平台内部试运行的生产级对话式旅行智能体，以及其重建所围绕的核心原则。语言模型负责理解旅行者的意图并撰写回复；而代码基于类型化数据决定一切必须正确的事项（货币、总额、应用的筛选条件、地图位置、保存的内容），绝不通过匹配旅行者的文字来判断。我们给出了每项设计背后的机制以及引发这些设计的生产事故。代码仓库的数据证实了这一原则：在对智能体行为的308项已合并修复中，80%仅修改了代码，仅2%修改了指令文本，而在最近一个月，仅修改代码的比例高达91%。该智能体通过四个层面进行评估：6,123个离线测试、136个门控黄金案例、以不同人设与已部署系统对话的模拟旅行者，以及对真实对话的评分。在八天内，模拟旅行者进行了696次对话，评审模型提出了223项发现……（原文摘要在此处截断）

    arXiv:2612.40356v1 Announce Type: new  Abstract: We report on a conversational travel agent that runs in production, as an internal pilot, inside a large online travel platform, and on the rule it was rebuilt around. The language model works out what the traveler means and writes the reply. Code decides everything that must be right (currency, totals, which filters applied, map positions, what is saved), from typed data and never by matching the traveler's words. We give the mechanisms and the production incident behind each. The repository bears the rule out: of 308 merged fixes to the agent's behaviour, 80% changed only code and 2% only instruction text, and the code-only share was 91% in the latest month. The agent is evaluated in four layers: 6,123 offline tests, 136 gated golden cases, simulated travelers with personas played against the deployed system, and scoring of real conversations. In eight days the simulated travelers held 696 conversations and a judge model raised 223 fin
    
[^169]: 物理AI的风险界限：决策模糊性与模型不完整性

    Risk Bounds for Physical AI: Decision Ambiguity and Model Incompleteness

    [https://arxiv.org/abs/2612.40347](https://arxiv.org/abs/2612.40347)

    该论文针对物理AI的不可逆决策提出统一风险界限，将风险分别预算到后果模型有效、模型静默失效与响应失败或迟到三种情形，并通过MetaDrive闭环实验揭示现有“检测并刹车”监测方案均无法通过预设干预筛选。

    

    物理AI的安全性不仅取决于感知，还取决于一个动作将产生什么后果，以及响应能否及时生效。基于经典的决策、系统辨识与测试结果，我们为不可逆决策构建了一个统一的风险界限，该界限分别对三种情形设定风险预算：(i) 在后果模型有效时继续运行，(ii) 在后果模型已静默失效后继续运行，以及 (iii) 执行响应，包括失败或来得太迟的响应。一个有限解析示例计算了其中的每一项，一个合成模型实例化了其监测项。一项闭环MetaDrive研究评估了“检测并刹车”监测器在正常驾驶中能否通过预设的干预筛选，以及响应选择如何在修复故障与引入新故障之间进行权衡。一个将制动指令缩放至70%的执行器故障，在120次按正常成功标准筛选出的驾驶中引发了21次失败。十二个冻结的“检测并刹车”候选方案中没有一个通过该筛选：

    arXiv:2612.40347v1 Announce Type: new  Abstract: Physical AI safety depends not only on perception, but on what an action will do and whether a response can take effect in time. From classical decision, identification, and testing results, we compose a unified risk bound for an irreversible decision that separately budgets: (i) continuing while the consequence model is valid, (ii) continuing after it has silently failed, and (iii) executing a response, including responses that fail or arrive too late. A finite analytical example computes every term, and a synthetic model instantiates its monitoring term. A closed-loop MetaDrive study evaluates whether detect-and-brake monitors pass a preset intervention screen in intact driving and how response selection balances repaired versus newly induced failures. An actuator fault scaling braking commands to 70% induces 21 failures across 120 drives selected for nominal success. None of twelve frozen detect-and-brake candidates passes the screen:
    
[^170]: 通过触觉标记剪枝实现快速触觉处理

    Fast Touch Processing via Tactile Token Pruning

    [https://arxiv.org/abs/2612.40345](https://arxiv.org/abs/2612.40345)

    本文提出触觉标记剪枝（TTP）方法，利用无接触参考图差分与Otsu方法在触觉ViT中自动剪枝无信息token，最多可剪枝88%的输入标记且基本不损失任务性能，实现高达3.5倍的推理加速。

    

    视觉Transformer（ViT）越来越多地被用于处理触觉信息。标准的ViT将图像作为patch token（图像块标记）序列进行处理；然而，并非每个图像块都包含有用的触觉信息。这激发了我们的研究：我们能否通过剪枝无信息的token来加速ViT？为此，我们提出了面向触觉ViT的触觉标记剪枝（Tactile Token Pruning, TTP）。通过将当前图像减去无接触参考图像并应用Otsu方法，TTP能够在第一个transformer块之前自动确定哪些token应被剪枝或保留，从而避免了手动选择阈值或保留率。我们在四个触觉下游任务和多种ViT模型规模上评估了该方法。实验结果表明，最多可剪枝88%的输入标记，同时基本保持任务性能，显著降低了计算量和端到端推理延迟。在NVIDIA Jetson AGX Xavier上，TTP实现了3.5倍的推理加速。

    arXiv:2612.40345v1 Announce Type: new  Abstract: Vision Transformers (ViTs) are increasingly used for processing touch. A standard ViT processes an image as a sequence of patch tokens; however, not every patch contains useful tactile information. This motivates our work: can we accelerate ViTs by pruning uninformative tokens? To this end, we propose Tactile Token Pruning (TTP) for tactile ViTs. By subtracting the no-contact reference from the current image and applying Otsu's method, TTP automatically determines which tokens to prune or retain before the first transformer block. This avoids manually chosen thresholds or retention rates. We evaluate our approach on four tactile downstream tasks and across multiple ViT model sizes. Experimental results show that up to 88% of the input tokens can be pruned while largely retaining task performance, substantially reducing computation and end-to-end inference latency. On an NVIDIA Jetson AGX Xavier, TTP achieves an inference speedup of $3.5\
    
[^171]: MOSAIC：通过稀疏原子插值控制实现多任务编排

    MOSAIC: Multi-task Orchestration via Sparse Atomic Interpolated Control

    [https://arxiv.org/abs/2612.40343](https://arxiv.org/abs/2612.40343)

    MOSAIC提出了一种稀疏基共享框架，通过学习低相干原子控制基字典并利用确定性期望尖峰-板瓶颈推断稀疏激活基，在相关任务间实现控制因子重用、同时隔离不相容动态，从而实现可扩展的多任务机器人操作。

    

    多任务机器人学习的瓶颈不仅在于策略容量，还在于任务之间共享控制的结构方式。密集共享会在公共通路中耦合不相容的任务动态，而专家隔离则削弱迁移能力且扩展性差。我们提出了MOSAIC，这是一个面向可扩展多任务操作的稀疏基共享框架。MOSAIC学习一个共享的低相干原子控制基字典，并通过确定性期望尖峰-板瓶颈，为每个上下文推断出一组具有连续系数的稀疏激活基。由此得到的激活基张成空间允许相关任务阶段重用控制因子，同时减少不相容动态之间的更新耦合。为了避免连续混合中的模式平均问题，MOSAIC将字典基与时间选项对齐，并利用连续技能坐标来调节低层控制。在Meta-World MT-10和MT-50基准测试上，MOSAIC取得了强大的多任务表现。

    arXiv:2612.40343v1 Announce Type: new  Abstract: Multi-task robot learning is not limited only by policy capacity, but also by the structure through which tasks share control. Dense sharing couples incompatible task dynamics in a common pathway, while expert isolation reduces transfer and scales poorly. We introduce MOSAIC, a sparse basis-sharing framework for scalable multi-task manipulation. MOSAIC learns a shared low-coherence dictionary of atomic control bases and infers, for each context, a sparse set of active bases with continuous coefficients through a deterministic expected spike-and-slab bottleneck. The resulting active basis span allows related task phases to reuse control factors while reducing update coupling among incompatible dynamics. To avoid mode averaging in continuous mixtures, MOSAIC aligns dictionary bases with temporal options and uses continuous skill coordinates to modulate low-level control. Across Meta-World MT-10 and MT-50, MOSAIC achieves strong multi-task 
    
[^172]: 基于PFMEA与传感器观测的语义对齐故障诊断

    Semantically aligned fault diagnosis from PFMEA to sensor observations

    [https://arxiv.org/abs/2612.40341](https://arxiv.org/abs/2612.40341)

    该论文提出SAFD方法，利用基于大语言模型的智能体将PFMEA失效记录与传感器数据聚类进行语义对齐，弥合了质量管理文档与传感器观测之间的脱节，实现自动化故障诊断。

    

    过程失效模式与影响分析（PFMEA）是制造业中核心的质量管理工具，但其失效描述通常与传感器观测数据相互脱节。为弥合这一差距，我们提出了SAFD——一种语义对齐的故障诊断方法，该方法利用基于大语言模型的智能体将PFMEA失效记录映射到传感器数据聚类。SAFD包含四个步骤：（1）从PFMEA生成假设，（2）特征提取，（3）无监督聚类，（4）假设-聚类匹配。由此产生的对齐结果形成三种诊断状态：匹配、幽灵和静默。我们在公开的轴承故障基准数据集和一个实际工业激光焊接过程中对SAFD进行了验证。

    arXiv:2612.40341v1 Announce Type: new  Abstract: Process failure mode and effects analysis (PFMEA) is a central quality management artifact in manufacturing, yet its failure descriptions are typically decoupled from sensor observations. We address this gap by proposing SAFD, a semantically aligned fault-diagnosis method that maps PFMEA failure records to sensor data clusters using a large language model-based agent. SAFD has four steps: (1) hypothesis generation from PFMEA, (2) feature extraction, (3) unsupervised clustering, and (4) hypothesis-cluster matching. The resulting alignment yields three diagnostic states: matched, ghost, and silent. We validate SAFD on a public bearing-fault benchmark and a live industrial laser-welding process.
    
[^173]: 面向航天器交会轨迹设计的智能体系统递归自我改进

    Recursive Self-Improvement of Agentic Systems for Spacecraft Rendezvous Trajectory Design

    [https://arxiv.org/abs/2612.40340](https://arxiv.org/abs/2612.40340)

    该论文将智能体AI的领域专业知识获取建模为递归自我改进过程，通过将评估后的设计经验与失败案例提炼为可复用规则，使航天器交会轨迹设计中更复杂需求的求解请求数量提升高达87.5%。

    

    arXiv:2612.40340v1 公告类型：新论文 摘要：智能体人工智能通过将高层次需求转化为可执行的计算模型，为复杂工程工作流程的自动化提供了一条有前景的路径。然而，其有效性通常依赖于人工策划的工作流程和规则，而这些流程与规则中蕴含着大量领域专业知识。本文将航天器任务设计中此类专业知识的自动化获取视为智能体AI系统的递归自我改进（RSI）问题。我们提出了一个框架，该框架通过核对生成的轨迹是否满足任务需求，并将失败案例提炼为简洁的规则以指导后续设计，从而将经过评估的设计经验转化为可复用的建模知识。在涵盖几何、操作和机动约束的交会请求上的评估表明，成功求解的、需求更为精细复杂的保留测试请求数量提升高达87.5%，同时在（需求较简单的）请求上基本保持了原有性能（原文摘要至此截断）。

    arXiv:2612.40340v1 Announce Type: new  Abstract: Agentic artificial intelligence (AI) offers a promising pathway to automating complex engineering workflows by translating high-level requirements into executable computational models. Its effectiveness, however, often depends on human-curated workflows and rules that encode substantial domain expertise. This paper casts the automated acquisition of such expertise for spacecraft mission design as recursive self-improvement (RSI) of agentic AI systems. We introduce a framework that converts evaluated design experience into reusable formulation knowledge by checking generated trajectories against mission requirements and distilling failures into concise rules that guide subsequent designs. Evaluation on rendezvous requests spanning geometric, operational, and maneuver constraints shows an increase of up to 87.5% in the number of held-out requests with more elaborate requirements solved, while largely preserving performance on requests with
    
[^174]: 一种用于检测和验证建筑规范中技术缺陷及偏离规范意图的多智能体方法

    A Multi-Agent Method for Detecting and Verifying Technical Flaws and Departures from Codal Intent in Building Codes

    [https://arxiv.org/abs/2612.40338](https://arxiv.org/abs/2612.40338)

    该论文提出一种多智能体AI方法，先由AI智能体审查建筑规范中条款间的冲突，再由对抗性智能体逐一验证并剔除虚假发现，从而自动检测并核实规范中的技术缺陷。

    

    建筑规范和标准通过条款、表格、插图和公式来表达设计要求，工程师需要按原文应用这些要求。这一期望建立在每项规定与文件其余部分保持一致的基础上，但在实践中，条款之间的冲突从印刷错误到技术上错误的要求不等，后者可能导致不保守（偏危险）的设计。尽管勘误表可以纠正用户报告的冲突，但尚未有研究考察未获报告的冲突的实际比例，使得现行标准中此类冲突的数量和严重程度不得而知。为弥合这一空白，我们开发了一种多智能体程序，其中人工智能（AI）智能体对建筑规范进行审查，以发现其条款之间的冲突。这些智能体报告的冲突随后由另一组独立的对抗性智能体进行检验，后者试图反驳每一项冲突，并以植入的虚假声明作为对照。经受住（审查）……（摘要到此截断）

    arXiv:2612.40338v1 Announce Type: new  Abstract: Building codes and standards express design requirements through clauses, tables, figures and equations that engineers are expected to apply as written. This expectation rests on each provision agreeing with the rest of the document, whereas in practice, conflicts between provisions range from typographical errors to technically wrong requirements that lead to unconservative designs. Although errata correct the conflicts users report, the actual share of conflicts that remain unreported has not been examined, leaving the number and severity of such conflicts in current standards unknown. To bridge this gap, we develop a multi-agent procedure in which artificial intelligence (AI) agents audit a building code for conflicts between its provisions. The conflicts reported by these agents are then examined by a separate set of adversarial agents that seek to refute each one, with planted false claims serving as controls. The conflicts that sur
    
[^175]: 国际AI研究中的反馈：两种AI能力模型中的爆炸、共存与排斥

    Feedback in International AI Research: Blow-up, Coexistence and Exclusion in Two Models of AI Capacity

    [https://arxiv.org/abs/2612.40335](https://arxiv.org/abs/2612.40335)

    该论文比较了两种AI能力积累模型，发现按算力比例分配能力可使各国趋近均衡并无限存续，而各国仅从自身产出积累能力的模型则固化算力份额、排斥落后者并在有限时间内爆炸，并据此提出了判断均衡与排斥的数学检验方法。

    

    经验证的产出能够扩展AI研究能力，而这种能力反过来又会提升产出。当计算资源在国家间重新分配时，现有的AI能力是否会随之迁移？我们比较了两个具有相同总体积累规律的模型：其中一个模型按当前算力比例分配非共享能力；在另一个模型中，每个国家从自身的产出中积累能力。在匹配的初始条件和参数下，第一个模型可以趋近均衡并拥有无限的日历时间寿命，而第二个模型则保留所有算力份额、将追随者排除在极限产出分布之外，并在有限的日历时间内发生爆炸。两个模型在研究轮次意义上都是全局性的。针对国家级积累，我们构造了一个加权能量以证明在有限累积扩散条件下的收敛性，推导出在均匀网络上判断均衡与排斥的检验方法，并通过吸收时间的分布刻画了算力的绝对损失。

    arXiv:2612.40335v1 Announce Type: new  Abstract: Validated output expands AI research capacity, which in turn raises output. When computing resources are reallocated across countries, does existing AI capacity move with them? We compare two models with the same aggregate accumulation law. One assigns unshared capacity in proportion to current compute. In the other, each country accumulates capacity from its own output. With matched initial conditions and parameters, the first model can approach equality and have infinite calendar lifetime while the second preserves all compute shares, excludes followers from the limiting output distribution and blows up in finite calendar time. Both are global in research rounds. For national accumulation we construct a weighted energy proving convergence under finite cumulative diffusion, derive tests for equality and exclusion on the uniform network, and characterize absolute loss of computing capacity through the distribution of absorption times.
    
[^176]: 科学发现中人工智能的“加性错觉”

    The additive illusion of artificial intelligence in scientific discovery

    [https://arxiv.org/abs/2612.40334](https://arxiv.org/abs/2612.40334)

    该论文揭示了人工智能在科学发现中的“加性错觉”——模型虽能准确预测单因素效应，却无法捕捉因素间的交互作用，这一局限无法通过扩大模型规模或测试时推理来弥补，且在闭环实验中会导致错失最优协同组合。

    

    人工智能如今在众多领域能以较高的总体准确率预测实验结果。然而，较高的总体得分并不意味着模型理解各因素之间如何相互作用；这些得分可能仅源于对每个因素单独进行预测。在此，我们对涵盖行为学、催化、肿瘤学、蛋白质以及单细胞基准的五个实验领域进行了审查。我们发现了一种“加性错觉”：模型能够准确预测单因素效应，但若将其预测的交互作用设为零，在局部训练邻域或典型先验范围之外，总体误差反而会降低。无论是扩大模型规模还是测试时推理都无法弥合这一差距。有两个因素掩盖了这一局限：有界量纲（如0-100%的产率），以及竞争模型之间共享相关误差（而独立的人类评判者则不会）。在闭环实验中，选择高评分组合虽然能提升短期产出，但会将测试集中于强单因素，从而错失最优的协同组合。有效的发现……（原文在此处截断）

    arXiv:2612.40334v1 Announce Type: new  Abstract: Artificial intelligence now predicts experimental outcomes with high overall accuracy across many fields. However, high overall scores do not mean a model understands how factors interact; they can arise from predicting each factor alone. Here we audit five experimental domains spanning behavioural, catalytic, oncology, protein and single-cell benchmarks. We find an additive illusion: models predict single-factor effects accurately, yet setting their predicted interactions to zero lowers overall error beyond local training neighbourhoods or canonical priors. Neither scaling nor test-time reasoning closes this gap. Two factors obscure this limit: bounded scales such as 0-100% yields, and rival models sharing correlated errors where independent humans do not. In closed-loop experiments, selecting high-scoring combinations raises short-term output but focuses tests on strong single factors and misses top synergies. Effective discovery there
    
[^177]: ERA-Rail：基于独立区域解码与保守选择的无训练钢轨表面缺陷分割

    ERA-Rail: Training-Free Rail-Surface Defect Segmentation with Independent Region Decoding and Conservative Selection

    [https://arxiv.org/abs/2612.40333](https://arxiv.org/abs/2612.40333)

    ERA-Rail是一个无需训练的证据感知钢轨表面缺陷分割框架，通过独立多尺度区域解码与来源感知的保守选择，结合冻结CLIP检索和三层视觉-语言推理，克服了监督模型需要重新训练以及基础模型掩码对提示敏感的局限。

    

    像素级分割在帧级筛查之后勾勒钢轨表面缺陷，用于评估损伤程度并监测劣化情况。监督模型在条件匹配时表现出色，但若要使其适应新的缺陷定义或成像设置，则需要重新标注和重新训练。冻结的基础模型避免了任务特定的训练，但其掩码结果仍对提示位置、反光和图像几何结构较为敏感。局部裁剪可以放大小缺陷，但存在裁断目标或引入杂波的风险，因此候选选择至关重要。我们提出了ERA-Rail，一个无需训练的证据感知区域评估框架，将独立的多尺度区域解码与来源感知的保守选择相结合。冻结的对比语言-图像预训练检索和三层视觉-语言推理用于配置查询分析并记录每项决策；随后，查询显著性与证据对比提出几何自适应的区域。

    arXiv:2612.40333v1 Announce Type: cross  Abstract: Pixel-level segmentation delineates rail-surface defects after frame-level screening to estimate damage extent and monitor deterioration. Supervised models excel under matched conditions, yet adapting them to new defect definitions or imaging setups requires fresh annotation and retraining. Frozen foundation models avoid task-specific training, though their masks remain sensitive to prompt placement, reflections, and image geometry. Local crops magnify small defects but risk clipping targets or admitting clutter, making candidate selection central. We present ERA-Rail, a training-free evidence-aware region assessment framework combining independent multi-scale region decoding with source-aware conservative selection. Frozen contrastive language-image pretraining retrieval and three-tier vision-language reasoning configure query analysis and log each decision. Query saliency and evidence contrast then propose geometry-adaptive regions, 
    
[^178]: 基于标注审计的以数据为中心的奖励模型去偏方法

    Data-Centric Reward Model Debiasing via Annotation Auditing

    [https://arxiv.org/abs/2612.40318](https://arxiv.org/abs/2612.40318)

    该论文提出利用多方面反馈结构中的“标注预测对比度”来审计标注忠实性，并将对比度校准转换为归一化训练权重，从而以数据为中心的方式对奖励模型进行去偏，缓解奖励破解问题。

    

    基于人类反馈的强化学习依赖于在标注响应上训练的奖励模型来捕捉人类偏好，但标注过程可能会系统性地过度强调诸如响应长度或格式等表面属性。这类偏差会传播到学习到的奖励中，并导致奖励破解问题。虽然多方面反馈提供了更细粒度的监督信号，并已被证明可以提高奖励模型的鲁棒性，但它本身并不能消除标注过程中存在的偏差。我们进一步利用多方面反馈的结构，提出使用“标注预测对比度”（AP-Contrast）来审计标注的忠实性，该方法通过计算以评估准则为条件时标签预测损失的降低程度来衡量标注质量。我们将这些对比度进行校准并转换为归一化的权重，用于奖励模型的训练。大量实验表明，重新加权的方法能够有效削弱学习到的奖励与多个表面属性之间的关联。

    arXiv:2612.40318v1 Announce Type: cross  Abstract: Reinforcement learning from human feedback relies on reward models trained on annotated responses to capture preferences, but the annotations may systematically overemphasize superficial attributes such as response length or formatting. Such biases can propagate into learned rewards and contribute to reward hacking. While multi-aspect feedback offers finer-grained supervision and has been shown to improve reward-model robustness, it does not by itself eliminate biases in the annotation process. We further exploit the structure of multi-aspect feedback to audit annotation faithfulness using \textbf{Annotation Predictive Contrast} (AP-Contrast), the reduction in label prediction loss achieved by conditioning on the evaluation rubric. We calibrate and convert these contrasts into normalized weights for reward-model training. Extensive experiments show that reweighting weakens associations between learned rewards and multiple superficial r
    
[^179]: 游戏资产识别中的数字水印与图像指纹技术对比：精确版本与家族检索

    Digital Watermarking vs. Image Fingerprinting for Game-Asset Identification: Exact-Version and Family Retrieval

    [https://arxiv.org/abs/2612.40312](https://arxiv.org/abs/2612.40312)

    本文在651个游戏资产家族上系统比较了四种数字水印与六种图像指纹技术，发现指纹方法（PDQ、SSCD）擅长家族级检索但无法精确匹配版本，而原型混合方法和WAM水印能显著提升图像变换后的版本恢复率与兄弟冲突解决能力。

    

    arXiv:2612.40312v1 公告类型：交叉。我们比较了四种水印和六种指纹技术，用于在651个游戏资产家族（5,859个版本）、三种分辨率、九种导出格式、最多八个兄弟资产和10,000张存档图像中识别版本和源家族。配对对照实验将嵌入与解码过程分离。在128像素WebP 75质量下，PDQ和自监督复制检测（SSCD）在联合1%选择性错误校准下分别恢复了230/240和205/240个保留家族，但精确版本恢复为0/240；前景描述符则恢复了158/240个版本。在其他导出格式中，原型混合方法在八色量化后解决了4/8的字面兄弟冲突，而普通匹配仅为0/8；Watermark Anything（WAM）在裁剪后将恢复率从61/240提高到179/240，在图集缩放后从88/240提高到195/240。在108个水印、分辨率和导出组合单元中，采用固定视觉截断点进行解码在不损失任何正确答案的情况下增加了新的正确答案。在主要的WebP对比中，原型混合方法（摘要在此处被截断）。

    arXiv:2612.40312v1 Announce Type: cross  Abstract: We compare four watermarks and six fingerprints for identifying versions and source families among 651 game-asset families (5,859 versions), three resolutions, nine exports, up to eight siblings and 10,000 archive images. Paired controls separate embedding from decoding. At 128-pixel WebP 75, PDQ and self-supervised copy detection (SSCD) recover 230/240 and 205/240 withheld families but 0/240 exact versions under joint 1% selective-error calibration; the foreground descriptor recovers 158/240 versions. In other exports, the Prototype hybrid resolves 4/8 literal sibling collisions after eight-color quantization versus 0/8 for plain matching, and Watermark Anything (WAM) raises recovery from 61/240 to 179/240 after crop and from 88/240 to 195/240 after atlas resizing. Across 108 watermark, resolution and export cells, decoding at a fixed visual cutoff adds correct answers without losing one. In the primary WebP contrast, the Prototype hy
    
[^180]: 面向智能体AI系统的持续合规与自动化保证

    Continuous Compliance and Automated Assurance for Agentic AI Systems

    [https://arxiv.org/abs/2612.40308](https://arxiv.org/abs/2612.40308)

    该论文提出持续合规与自动化保证（CCA）参考架构，通过识别变更回归、自发行为漂移和不可观察控制三类合规丧失来源并引入“虚假保证”概念，实现智能体AI系统在整个生命周期内有证据支撑的持续合规。

    

    智能体AI系统利用语言模型进行规划、调用工具并以被授予的权限执行操作，其演化速度快于传统的审计与认证周期。对模型、提示词、工具和检索语料库的更改可能使先前的合规证据失效，造成宣称合规却缺乏充分支撑的时期。本文考察了时点式保证对智能体系统的局限性，并提出了持续合规与自动化保证，这是一种在整个系统生命周期内维持有证据支撑的合规性的参考架构。借鉴监管框架以及AI审计、合规即代码、运行时验证、动态保证案例和防篡改日志等领域的先前工作，我们识别出三种合规性丧失的来源：变更引起的回归、自发行为漂移以及不可观察的控制措施。我们引入了虚假保证的概念，其定义为……

    arXiv:2612.40308v1 Announce Type: new  Abstract: Agentic AI systems, which use language models to plan, invoke tools, and perform actions with delegated authority, evolve faster than conventional audit and certification cycles. Changes to models, prompts, tools, and retrieval corpora can invalidate previous compliance evidence, leaving periods in which compliance is asserted without adequate support. This paper examines the limitations of point-in-time assurance for agentic systems and proposes Continuous Compliance and Automated Assurance (CCA), a reference architecture for maintaining evidence-backed compliance throughout the system lifecycle. Drawing on regulatory frameworks and prior work in AI auditing, compliance-as-code, runtime verification, dynamic assurance cases, and tamper-evident logging, we identify three sources of compliance loss: change-induced regressions, spontaneous behavioral drift, and unobservable controls. We introduce false assurance, defined as the period duri
    
[^181]: SQCAD：面向长期智能体中作用域限定持久记忆的生命周期感知授权

    SQCAD: Lifecycle-Aware Authorization for Scope-Qualified Persistent Memory in Long-Term Agents

    [https://arxiv.org/abs/2612.40302](https://arxiv.org/abs/2612.40302)

    该论文提出SQCAD生命周期控制器，将持久授权形式化为序贯决策问题并证明了标量分数二值规则的固有局限，通过共享作用域与谱系限定的证据状态来分离持久权限与临时访问，使归档记录无需重新授权即可参与查询。

    

    智能体记忆系统通常根据记录对当前查询的有用程度来对记录进行排序，但持久授权所关注的是一条记录是否可以继续影响未来的决策。我们将持久授权形式化为一个序贯决策问题，并证明任何读取标量分数的二值规则，当其混淆了最优保留/归档决策不同的状态时，都会产生不可避免的worst-case遗憾。我们推导出一个精确的固定延拓分解，将表示损失与执行误差分离开来。基于这些结果，我们提出了SQCAD（作用域限定竞争访问衰减），这是一种生命周期控制器，其资格认证、授权、竞争访问和有界恢复共享一个基于作用域与谱系限定的证据状态。将持久权限与临时访问相分离，使归档记录无需重新授权即可回答查询。我们引入LifecycleBench来评估每条保留/归档决策的两个分支……

    arXiv:2612.40302v1 Announce Type: new  Abstract: Agent-memory systems typically rank records by their usefulness to the current query, but persistent authorization asks whether a record may continue influencing future decisions. We formalize persistent authorization as a sequential decision problem and prove that any binary rule reading a scalar score incurs unavoidable worst-case regret when it conflates states whose optimal keep/archive decisions differ. We derive an exact fixed-continuation decomposition separating representation loss from execution error. Guided by these results, we propose SQCAD (Scope-Qualified Competitive Access Decay), a lifecycle controller whose qualification, authorization, competitive access, and bounded recovery share a scope- and lineage-qualified evidence state. Separating persistent permission from temporary access allows archived records to answer queries without reauthorization. We introduce LifecycleBench to evaluate both branches of each keep/archiv
    
[^182]: 双相互作用波动力学：计算波系统中的相位相干干涉与耗散积分

    Dual-Interaction Wave Dynamics: Phase-Coherent Interference and Dissipative Integration in Computational Wave Systems

    [https://arxiv.org/abs/2612.40287](https://arxiv.org/abs/2612.40287)

    该论文提出双相互作用波动力学（DIWD），将波演化解耦为受幺正叠加启发的相位相干干涉算子与耗散积分算子这两个互补算子，从而同时解决驱动耗散波系统模拟与异步连续时间序列建模中在不规则时间间隔上保持相位相干相互作用并积分外部驱动的核心难题。

    

    arXiv:2612.40287v1 公告类型：cross。摘要：模拟驱动耗散波系统与建模异步连续时间序列共享一个核心计算挑战：两项任务都必须在分布式模式之间保持相位相干的关系性相互作用，同时又必须在不规则时间间隔（Δt_n）上完成外部驱动的积分。遗憾的是，现有方法存在重大的概念性局限：标准数值积分器在粗粒度不规则间隔上会产生步长刚性或算子分裂误差；启发式神经序列层则将振荡相位混合与耗散幅度衰减混为一谈。在本文中，我们通过引入双相互作用波动力学来攻克这些局限。其指导思想是将波演化解耦为两个互补的算子：(1) 受幺正叠加启发的内部相位相干干涉算子（PadongInterference），用于调制模式的平方模……（原文摘要至此处截断，后续内容缺失）

    arXiv:2612.40287v1 Announce Type: cross  Abstract: Simulating driven-dissipative wave systems and modeling asynchronous continuous-time sequences share a core computational challenge. Both tasks must preserve phase-coherent relational interactions across distributed modes. At the same time, they must integrate external forcing across irregular temporal intervals ($\Delta t_n$). Unfortunately, existing methods suffer from major conceptual limitations. Standard numerical integrators incur step-size stiffness or operator-splitting errors across coarse irregular intervals. Heuristic neural sequence layers conflate oscillatory phase mixing with dissipative amplitude decay. In this paper, we attack these limitations by introducing Dual-Interaction Wave Dynamics (DIWD). The guiding idea is to decouple wave evolution into two complementary operators: (1) an internal phase-coherent interference operator (PadongInterference), motivated by unitary superposition, that modulates modal squared-modul
    
[^183]: 基于对抗性决策支持改进针对智能体的攻击

    Improving Attacks on Agents with Adversarial Decision Support

    [https://arxiv.org/abs/2612.40277](https://arxiv.org/abs/2612.40277)

    本文提出对抗性决策支持框架（ADSH），通过将每次攻击约束为使用固定对抗性工具集的一系列决策，为 LLM 智能体提供了可复用、可学习的提示注入构建方式，实现了针对前沿智能体的最先进攻击性能。

    

    由大语言模型（LLM）驱动的智能体通过使用软件工具来自主地与世界交互，以理解和完成长时间运行的任务。为了评估这类智能体并了解如何使其失效（例如执行不安全的代码或泄露私人信息），红队攻击者必须将对抗性提示与环境信息相协调以创建提示注入；例如，目标智能体可能容易通过电子邮件收件箱被操纵。针对这一问题的现有方法，包括开放式生成和启发式搜索，都依赖于明确定义的启发式规则或经过调优的智能体先验。本文提出的对抗性决策支持框架（ADSH）为 LLM 智能体提供了一个可复用、可学习的抽象，使其能够利用对抗性工具集来构建提示注入。通过将每次攻击约束为使用固定工具集的一系列决策，ADSH 支持的智能体在面对前沿模型时展现出了最先进的对抗性能……

    arXiv:2612.40277v1 Announce Type: new  Abstract: LLM-powered agents interact autonomously with the world by using software tools to understand and complete long-running tasks. To evaluate such agents and understand how they can be led to fail (for example, execute unsafe code or leak private information), a red team attacker must coordinate adversarial prompts with environment information to create prompt injections; for example, a target agent may be vulnerable to manipulation via an email inbox. Contemporary approaches to this problem, including open-ended generation and heuristic search, rely on well-defined heuristics or tuned agent priors. The proposed Adversarial Decision Support Harness (ADSH) provides a reusable, learnable abstraction for LLM agents to construct prompt injections using sets of adversarial tools. By constraining each attack to a series of decisions with fixed sets of tools, ADSH-supported agents demonstrate state-of-the-art adversarial performance against fronti
    
[^184]: TraceCraft：在可执行环境中合成与验证智能体轨迹

    TraceCraft: Synthesizing and Verifying Agent Trajectories in Executable Environments

    [https://arxiv.org/abs/2612.40269](https://arxiv.org/abs/2612.40269)

    TraceCraft是一个模块化框架，通过联合生成任务与成功规范、自适应用户模拟交互以及结合规则检查、模型评估与不变量校验的多层质量控制，在可执行环境中合成并验证可靠的多轮智能体轨迹数据。

    

    训练可靠的工具使用型智能体需要能够反映真实用户行为、可执行操作和可验证结果的交互数据。合成此类数据具有挑战性，因为任务的可行性取决于环境状态和领域策略，而仅仅成功完成任务并不能证明中间操作步骤的正确性。我们提出了TraceCraft，这是一个用于在可执行环境中合成和验证多轮智能体轨迹的模块化框架。该框架基于可用能力、用户画像和环境画像来组合场景，并根据初始状态联合生成任务及成功规范。自适应的用户模拟器与一个采用可互换智能体骨干网络、能在可执行环境中执行操作的助手进行交互。质量控制结合了通用的基于规则的检查、基于模型的评估，以及从策略和观测中导出的不变量校验。在四个环境中（原文摘要在此处被截断）……

    arXiv:2612.40269v1 Announce Type: new  Abstract: Training reliable tool-using agents requires interaction data that reflects realistic user behavior, executable actions, and verifiable outcomes. Synthesizing such data is challenging because task feasibility depends on environment state and domain policies, while successful completion alone does not establish the correctness of intermediate actions. We introduce TraceCraft, a modular framework for synthesizing and verifying multi-turn agent trajectories in executable environments.The framework composes scenarios from available capabilities, user profiles, and environment profiles, and jointly generates tasks and success specifications grounded in the initial state. An adaptive user simulator interacts with an assistant that uses an interchangeable agent backbone to act in the executable environment. Quality control combines general rule-based checks, model-based assessment, and policy- and observation-derived invariants. Across four env
    
[^185]: 从网表到原理图：具备AI推理与AI原生工具的电路设计套件

    From Netlist to Schematic: A CDK with AI Reasoning and AI-Native Tools

    [https://arxiv.org/abs/2612.40264](https://arxiv.org/abs/2612.40264)

    GUARD是一个将模拟网表自动转换为经过验证原理图的电路设计套件，通过确定性引擎与基础模型策略相结合，显著减少了线路交叉和弯折，并利用验证门控机制有效防止设计回归错误。

    

    网表规定了哪些端子相互连接，但绘制工作仍留给工程师完成。GUARD是一个电路设计套件（CDK），能够将模拟网表转换为经过验证的原理图。一个确定性引擎负责器件布局、导线布线，并从绘图中重建连接关系。当存在多种可行的布局时，基础模型作为策略在受限的结构选择集合上进行决策。引擎随后重新绘制电路，并将结果与输入网表及已验证的草稿进行比对检查。GUARD在全部152个电路上通过了连接性和几何检查。在GUARD和Weave均通过且显式绘制了所有符合条件的连接的85个电路上，GUARD总共减少了80.7%的线路交叉和77.8%的弯折。GPT-6.2-Sol在直接绘制方式下于89.5%的电路上通过。采用确定性布线时，在两种模式下测试的全部三个模型均超过91%。在113个存在未决选择的电路上，该验证门控机制防止了26次回归错误。

    arXiv:2612.40264v1 Announce Type: new  Abstract: A netlist specifies which terminals connect, but leaves the drawing to the engineer. GUARD is a circuit design kit (CDK) [1] that turns analog netlists into verified schematics. A deterministic engine places devices, routes wires, and reconstructs connectivity from the drawing. When several layouts are plausible, a foundation model acts as a policy over a constrained set of structural choices. The engine redraws the circuit and checks the result against the input netlist and the verified draft. GUARD passed connectivity and geometry checks on all 152 circuits. On the 85 circuits where both GUARD and Weave passed and drew all eligible connections explicitly, GUARD produced 80.7% fewer crossings and 77.8% fewer bends in total. GPT-6.2-Sol passed on 89.5% of circuits when drawing directly. With deterministic routing, all three models tested in both modes exceeded 91%. On 113 circuits with unresolved choices, the gate prevented 26 regression
    
[^186]: 在运行时弥合量化差距：面向MoE推测解码的在线误差补偿与动态精度

    Closing the Quantization Gap at Runtime: Online Error Compensation and Dynamic Precision for MoE Speculative Decoding

    [https://arxiv.org/abs/2612.40254](https://arxiv.org/abs/2612.40254)

    该论文诊断出MoE量化自推测解码中约90%的接受长度差距来自数值性专家输出误差而非路由不匹配，并提出两种免校准的运行时机制——在线误差补偿（VECD-MoE/VECD-GS）与动态精度——在运行时弥合量化与全精度之间的性能差距。

    

    量化自推测解码通过使用低比特路由专家进行草稿生成（drafting），并用全精度权重并行验证，从而加速混合专家语言模型，但低比特量化会显著降低平均接受长度 E[τ]。通过对 Granite-3.1-3B-A800M-Instruct 进行层级与组件级别的诊断研究，我们发现在共享目标KV缓存之后，剩余接受差距的大约90%来自数值性的专家输出误差，而非路由不匹配；同时，严重的跨提示专家漂移（Top-12 Jaccard 0.46）限制了静态离线混合精度分配的效果。我们提出了两种免校准的运行时机制，充分利用MoE自推测解码固有的结构特性：（i）VECD-MoE（及其无求逆的正交变体VECD-GS），利用每个专家路由锥体内经过验证的目标观测值，在SwiGLU gate_up投影上维护一个临时的双线性低秩补偿器……

    arXiv:2612.40254v1 Announce Type: new  Abstract: Quantized self-speculative decoding accelerates Mixture-of-Experts (MoE) language models by drafting with low-bit routed experts and verifying in parallel with full-precision weights, yet low-bit quantization sharply degrades mean accepted length $E[\tau]$. Through a layer- and component-level diagnostic study on Granite-3.1-3B-A800M-Instruct, we show that after sharing target KV caches, roughly 90% of the remaining acceptance gap comes from numerical expert output error rather than routing mismatch, while severe cross-prompt expert shift (Top-12 Jaccard 0.46) limits static offline mixed-precision allocation. We introduce two calibration-free runtime mechanisms exploiting structure native to MoE self-speculative decoding: (i) VECD-MoE (and its inversion-free orthogonal variant VECD-GS), which uses verified target observations inside each expert's routing cone to maintain an ephemeral dual-linear low-rank compensator over SwiGLU gate_up a
    
[^187]: InteractionGym：面向实时全模态智能体的闭环仿真

    InteractionGym: Closed-Loop Simulation for Real-Time Omni Agents

    [https://arxiv.org/abs/2612.40251](https://arxiv.org/abs/2612.40251)

    提出了InteractionGym，一个将实时全模态智能体的交互事件置于共享虚拟时钟上的闭环模拟器，通过分离模型计算时间与交互时间，使离线模型也能生成支持打断和请求修改的全双工交互演示。

    

    一个实时全模态智能体可以在用户仍在说话的同时进行倾听、说话、观察变化中的场景并对其采取行动，而它的行动又会改变用户所见的内容以及用户接下来所说的话。我们提出了IG（InteractionGym），这是一个闭环模拟器，将这些事件置于共享的虚拟时钟上。一个小型内核向每个参与者传递带时间戳的观测信息。插件定义参与者、其行为以及它们所共享的世界——可以是可以通过工具访问的服务、桌面、手机、模拟机器人或游戏。该时钟将模型计算行动所需的时间与该行动在交互中实际所需的时间分离开来。这使得离线模型能够生成全双工演示，其中呼叫者可以在某个操作进行中时打断语音或修改请求。我们描述了系统的实现，并追踪了一个OSWorld回合——从部分口头请求到键盘操作、一次打断以及最终的状态检查。由此产生的轨迹保留了……

    arXiv:2612.40251v1 Announce Type: new  Abstract: A real-time omni agent can listen, speak, watch a changing scene and act on it while a user is still talking. Its actions change what the user sees and what the user says next. We present IG, a closed-loop simulator that puts these events on a shared virtual clock. A small kernel delivers timestamped observations to each participant. Plugins define the participants, their behaviour and the world they share, from a service accessed through tools to a desktop, a phone, a simulated robot or a game. The clock separates the time a model takes to compute an action from the time that action takes in the interaction. This lets offline models generate full-duplex demonstrations in which a caller can interrupt speech or revise a request while an operation is pending. We describe the implementation and trace an OSWorld episode from a partial spoken request to a keyboard action, an interruption and a final state check. The resulting trajectory prese
    
[^188]: AAC-BENCH：面向主动式语音代理的“音频作为上下文”能力基准测试

    AAC-BENCH: Benchmarking Audio as Context for Proactive Voice Agents

    [https://arxiv.org/abs/2612.40235](https://arxiv.org/abs/2612.40235)

    该论文提出了首个评估语音代理能否将环境音频作为行为上下文的基准 AAC-BENCH，发现前沿模型在必须“听”上下文时性能最多下降 45%，并揭示了用户说话时声学事件识别变差、以及识别后无法据此行动这两种关键失败模式。

    

    由大型音频语言模型（LALM）驱动的语音代理在口语交互中已展现出强大的能力。然而，现有基准主要将音频视为需要识别、转录或查询的内容，对于代理能否利用周围声学环境作为上下文来调整自身行为这一问题探索不足。我们提出了 AAC-Bench，一个用于评估“音频作为上下文”的基准：即环境音频是否能恰当地塑造代理的行为，而非作为预测目标本身。即使是最前沿的模型也表现挣扎：当上下文必须通过“听”而非“读”来获取时，MiMo-V2.6-Flash 的 AAC-F1 下降了 30%（从 79.7 降至 55.6），Gemini 3.8 Live 下降了 45%（从 82.9 降至 45.8）。我们识别出两种失败模式：其一，大多数模型在用户正在说话时识别关键声学事件的可靠性低于声音单独出现时；其二，即使事件被成功识别，模型也常常无法据此采取相应行动（原文摘要在此处截断）。

    arXiv:2612.40235v1 Announce Type: new  Abstract: Voice agents powered by Large Audio Language Models (LALMs) have shown strong capabilities in spoken interaction. However, existing benchmarks mainly treat audio as content to recognize, transcribe, or query, leaving underexplored whether agents can use the surrounding acoustic environment as context to adapt their behavior. We introduce AAC-Bench, a benchmark for evaluating Audio as Context: whether environmental audio appropriately shapes an agent's behavior, rather than serving as the prediction target itself. Even frontier models struggle: when context must be heard rather than read, AAC-F1 drops by 30% for MiMo-V2.6-Flash (from 79.7 to 55.6) and 45% for Gemini 3.8 Live (from 82.9 to 45.8). We identify two failure patterns. First, most models recognize key acoustic events less reliably when the user is speaking than when the sound occurs alone. Second, even when the event is recognized, models often fail to act on it, despite choosin
    
[^189]: 有界预算多智能体恢复与故障支持归因的精确信息状态

    Exact Information States for Bounded-Budget Multi-Agent Recovery and Fault-Support Attribution

    [https://arxiv.org/abs/2612.40230](https://arxiv.org/abs/2612.40230)

    该论文为有界预算下的多智能体恢复与故障支持归因问题建立了精确信息状态理论，证明了 Level-0 帕累托反链对恢复是精确的、投影反链构成按 r 分层的严格 (r+1) 层级，并进一步刻画了加入单点精确支持或唯一归因要求时的精确商结构及其额外的 m 比特或 m 个封顶整数的状态复杂度代价。

    

    协调者将一种排他性资源委托给 m 个智能体；在异步撤销之后，智能体 i 可能执行至多 K_i ∈ ℕ₀ 个过期操作。我们在预算 K ∈ ℕ₀ᵐ 下研究最坏情况恢复与事后故障支持归因，其中归因指故障计数支持兼容性或一致性，而非因果性。分离的日志产生一个矩形包络（定理1）；Level-0 帕累托反链对于恢复问题是精确的（定理2）；投影反链 Quot_F 构成一个严格的 (r+1) 层级结构（在非空状态域上），并在非终端信念上具有一步通用最小性（r = |{i : K_i ≥ 1}|；定理3）。对于恢复加上单点精确支持 {E_{i}} 或唯一归因 {Uniq_i} 的情形，精确商 Quot^{ex1} 与 Quot^{uniq}（在非终端信念上最小；G ≠ ∅）在 Level 0 的基础上为每个状态增加 m 个比特或 m 个封顶整数，并按 r 进行分类（定理…）

    arXiv:2612.40230v1 Announce Type: new  Abstract: A coordinator delegates an exclusive resource to $m$ agents; after asynchronous revocation, agent $i$ may execute up to $K_i \in \mathbb{N}_0$ stale operations. We study worst-case recovery and post-hoc fault-support attribution under budgets $K \in \mathbb{N}_0^m$, attribution meaning fault-count support compatibility or unanimity, not causality. Separated logs yield a rectangular envelope (Theorem 1), Level-0 Pareto antichains are exact for recovery (Theorem 2), and projected antichains $Quot_F$ form a strict $(r+1)$-level hierarchy (nonempty state domains) with one-step universal minimality on nonterminal beliefs ($r = |\{i : K_i \ge 1\}|$; Theorem 3). For recovery plus singleton exact support $\{E_{\{i\}}\}$ or unique attribution $\{Uniq_i\}$, the exact quotients $Quot^{ex1}$ and $Quot^{uniq}$ (minimal on nonterminal beliefs; $G \neq \emptyset$) add $m$ bits or $m$ capped integers per state to Level 0 and are classified by $r$ (Theor
    
[^190]: 超越共识：将自我演化推理锚定于代码执行

    Beyond Consensus: Anchoring Self-Evolving Reasoning in Code Execution

    [https://arxiv.org/abs/2612.40227](https://arxiv.org/abs/2612.40227)

    提出ACE框架，以确定性的代码执行取代求解器多数投票共识，通过执行共识生成经过验证的真值标签、特权步骤重加权指导中间推理、以及代码嵌入促进课程多样性，实现无需额外查询成本的可靠自我演化推理。

    

    基于可验证奖励的强化学习已在数学推理方面取得显著进展，但生成自身问题的自我演化方法缺乏参考答案。现有框架依赖求解器的多数投票来生成伪标签；这种信号在困难的边界问题上常常失效，并会用共享的错误来训练模型。为应对这一挑战，我们提出锚定协同演化框架，该框架将自我演化建立在确定性的代码执行而非模型共识之上。在ACE中，一个冻结的编码器为每个生成的问题编写程序，该框架在不增加额外查询成本的情况下以三种实用方式利用这一单一产物：(1) 通过执行共识建立经过验证的真值标签，(2) 通过特权步骤重加权指导中间推理步骤，(3) 利用代码嵌入促进课程多样性。在四个骨干模型上，ACE取得了最高的平均准确率……

    arXiv:2612.40227v1 Announce Type: cross  Abstract: Reinforcement learning with verifiable rewards has driven strong progress in mathematical reasoning, but self-evolving methods that generate their own problems lack reference answers. Existing frameworks rely on the Solver's majority vote for pseudo-labels; this signal often fails on hard boundary problems and trains the model on shared errors. To address this challenge, we propose Anchored Co-Evolution (ACE), a framework that grounds self-evolution in deterministic code execution rather than model consensus. In ACE, a frozen Coder writes a program for each generated question, and the framework uses this single artifact in three practical ways at no extra query cost: (1) establishing verified ground-truth labels through execution consensus, (2) guiding intermediate reasoning steps via privileged step reweighting, and (3) promoting curriculum diversity using code embeddings. Across four backbones, ACE achieves the highest average accura
    
[^191]: FinDecide：面向韩国金融AI服务的决策模型评估

    FinDecide: Evaluating Decision Models for Korean Financial AI Services

    [https://arxiv.org/abs/2612.40210](https://arxiv.org/abs/2612.40210)

    FinDecide是首个针对韩国金融AI服务的决策模型系统性基准评估，涵盖12个数据集、21种实验设置和20个决策模型，发现没有任何单一模型能在所有任务上表现最佳，且决策模型通常比大语言模型更快。

    

    我们提出了FinDecide，这是针对韩国金融AI服务决策模型的系统性评估。尽管决策模型呈爆炸式增长，但其在韩国金融领域的能力和实际适用性仍未得到充分探索。FinDecide涵盖12个数据集（其中8个由KakaoBank金融科技实验室开发），跨越21种实验设置。该评估既包括金融AI应用，也包括其支持任务，例如短信钓鱼检测、检索质量评估和有害查询检测。我们评估了20个决策模型在文本、图像和音频任务上的表现，并将其准确率、宏F1分数和延迟与大语言模型（LLM）在零样本设置下的表现进行比较。各任务之间的性能差异很大：没有单一决策模型在所有任务上都表现最佳，专有模型和韩语专用模型也没有表现出一致的优势。决策模型通常比大语言模型更快。

    arXiv:2612.40210v1 Announce Type: cross  Abstract: We present FinDecide, a systematic evaluation of decision models for Korean financial AI services. Despite the explosive growth of decision models, their capabilities and practical applicability in the Korean financial domain remain underexplored. FinDecide covers 12 datasets, eight of which were developed by KakaoBank's Financial Tech Lab, across 21 experimental settings. The evaluation spans both financial AI applications and their supporting tasks, such as smishing detection, retrieval quality assessment, and harmful query detection. We evaluate 20 decision models across text, image, and audio tasks and compare their accuracy, macro-F1, and latency with those of large language models (LLMs) in a zero-shot setting. Performance varies widely across tasks: no single decision model performs best on all of them, and neither proprietary nor Korean-specialized models show a consistent advantage. Decision models are generally faster than LL
    
[^192]: LiveDraft：面向流式视觉-语言推理的推测性修订

    LiveDraft: Speculative Revision for Streaming Vision-Language Inference

    [https://arxiv.org/abs/2612.40183](https://arxiv.org/abs/2612.40183)

    LiveDraft是一种无需训练的推理框架，它将流式视觉-语言推理重构为推测性修订过程，通过单次并行前向传播验证当前输出草稿、仅在新证据反驳时才重新生成，从而避免了传统流式VLM每次更新都需完整串行解码的开销与冗余输出问题。

    

    视觉-语言模型（VLMs）被广泛部署于连续视觉流上，用于实时视频解说、主动辅助以及动态图形界面和游戏中的实时控制。现有的流式VLM采用顺序感知、一次性输出的方式：触发后解码的循环对每次更新都从头开始解码；每次更新都需要完整的串行解码过程，导致过早或冗余的输出不断累积。我们提出了LiveDraft，这是一个无需训练的推理框架，它通过“验证后修订”循环将流式视觉-语言推理重新表述为推测性修订。LiveDraft将当前输出保留为可修订的实时草稿，通过单次并行前向传播对照每个新的观察结果进行验证，只有当新证据推翻该输出时才重新生成。Token级验证可检测局部性的反驳，自推测式重新生成将仍然有效的前缀作为提议进行并行接受，一致性门控（摘要在此处被截断）。

    arXiv:2612.40183v1 Announce Type: cross  Abstract: Vision-language models (VLMs) are widely deployed on continuous visual streams for live video commentary, proactive assistance, and real-time control in dynamic graphical interfaces and games. Existing streaming VLMs perceive sequentially and write once: the trigger-then-decode loop decodes every update from scratch; each update costs a full serial decoding pass, and premature or redundant outputs accumulate. We introduce LiveDraft, a training-free inference framework that reformulates streaming vision-language inference as speculative revision through a verify-then-revise loop. LiveDraft keeps its current output as a revisable live draft, verifies it against each new observation in a single parallel forward pass, and regenerates it only when new evidence refutes it. Token-level verification detects localized refutations, self-speculative regeneration reuses the still-valid prefix as proposals accepted in parallel, and agreement-gated 
    
[^193]: 记录的分数使基于激活的安全监控器能够在语言模型更新后得以维持

    Recorded scores allow activation-based safety monitors to be maintained across language model updates

    [https://arxiv.org/abs/2612.40172](https://arxiv.org/abs/2612.40172)

    该论文提出“档案移植”方法，仅凭日常部署中记录的提示词及其有害性分数（无需原始模型或其激活值），即可在更新后的语言模型上维护基于激活的安全监控器，其性能与现有方法相当，且在模型编辑场景下表现更优。

    

    基于激活的安全监控器利用语言模型的隐藏状态为每个输入提示分配一个有害性分数。由于微调和编辑可能会改变这些内部表示，已部署的监控器可能需要进行适应性调整。以往的研究探索了使用带标签的提示词进行重新训练，以及利用原始模型或其存储的激活值进行激活重新对齐。我们提出了档案移植（Archive Porting, ArcPort），该方法仅利用已记录的提示词及其分数，无需原始模型或其激活值，即可选择合适的层并训练监控器。我们在八个模型的39次更新中的六个基准测试上评估了ArcPort。在模型微调后，ArcPort（0.870）、最终层激活重新对齐（0.871）和标签重训练（0.868）的平均AUROC相近。在拒绝方向编辑后，ArcPort达到了0.858的平均AUROC，而各对比方法均为0.809，这是因为存档分数帮助识别出了更优的读取层。保留在日常监控过程中生成的分数……（原文摘要在此截断）

    arXiv:2612.40172v1 Announce Type: new  Abstract: Activation-based safety monitors use a language model's hidden states to assign each prompt a harmfulness score. Because fine-tuning and editing can alter these representations, deployed monitors may require adaptation. Prior studies explored retraining with labeled prompts and activation realignment using the original model or its stored activations. We introduce Archive Porting (ArcPort), which uses logged prompts and their scores, without the original model or its activations, to select a layer and train a monitor. We evaluated ArcPort on six benchmarks across 39 updates of eight models. After fine-tuning, mean AUROC was similar for ArcPort (0.870), final-layer activation realignment (0.871) and label retraining (0.868). After refusal-direction editing, ArcPort achieved a mean AUROC of 0.858, compared with 0.809 for each comparator, because archived scores identified a better readout layer. Retaining scores generated during routine mo
    
[^194]: 思维链帮助多模态大语言模型看穿退化图像

    Chain-of-Thought Helps Multimodal LLMs See Through Degraded Images

    [https://arxiv.org/abs/2612.40152](https://arxiv.org/abs/2612.40152)

    该论文发现图像质量是思维链在多模态大语言模型中收益不一的关键因素——思维链能在图像退化条件下比直接回答更好地保持准确率，且退化越严重优势越明显，因为它能更好地利用视觉证据。

    

    思维链推理已经提升了大语言模型的问题解决能力，但其对多模态模型的收益仍然参差不齐，尤其是在视觉空间推理方面。在本工作中，我们表明图像质量是理解这一差异的关键因素。在五个基准、九种图像退化类型、三个严重程度级别和七个多模态大语言模型上进行的实验表明，在图像退化条件下，思维链比直接回答能更好地保持准确率，且其收益随退化严重程度的增加而增长。配对图像分析进一步显示，在更强的退化条件下，思维链越来越能保持对改变答案的视觉差异的敏感性，从而支持了视觉证据利用能力的提升。对 Gemma 3、Llama 3.2 和 InternVL3 的进一步分析揭示了它们在推理痕迹依赖性以及视觉观察支持与最终答案正确性之间关系上的差异。我们测试了这种

    arXiv:2612.40152v1 Announce Type: new  Abstract: Chain-of-thought (CoT) reasoning has advanced the problem-solving capabilities of large language models, yet its benefits for multimodal models remain mixed, particularly in visual spatial reasoning. In this work, we show that image quality is a key factor in understanding this discrepancy. Across five benchmarks, nine image degradation types, three severity levels and seven multimodal large language models, CoT better preserves accuracy than direct responses under image degradation, with gains that grow with severity. A paired-image analysis further shows that CoT increasingly preserves sensitivity to answer-changing visual differences under stronger degradation, supporting improved utilization of visual evidence. Further analysis of Gemma 3, Llama 3.2 and InternVL3 reveals differences in their reliance on reasoning traces and in the relationship between visual observation support and final answer correctness. We test this behavioral di
    
[^195]: MemAnchor：面向视频世界模型的记忆锚定去噪框架

    MemAnchor: Memory-Anchored Denoising for Video World Models

    [https://arxiv.org/abs/2612.40151](https://arxiv.org/abs/2612.40151)

    提出 MemAnchor 框架，通过深度与位姿重投影构建目标对齐的潜在记忆画布并将其直接融入去噪过程，同时采用退火调度逐步释放锚定强度，从而解决交互式视频世界模型中重访区域的视觉漂移问题。

    

    交互式视频世界模型根据用户动作生成场景。为了维持世界的一致性，先前观察到的区域在被重新访问时应保持其外观，即使在长时间推演之后也应如此。现有的记忆增强模型将生成器条件化于检索到的历史信息，但被重新访问的区域仍然会出现视觉漂移。我们提出 MemAnchor，这是一种记忆锚定的去噪框架，它将重投影的历史视为对目标视角的部分观测。除了历史上下文帧之外，MemAnchor 通过使用深度和相机位姿对源帧进行重投影来构建一个与目标对齐的潜在记忆画布，然后利用来自三维点库的补丁级记忆填充缺失区域。在被覆盖的补丁上，画布被加噪以匹配当前的去噪水平，并直接混合到正在去噪的潜变量中。一种退火调度在早期去噪阶段逐渐将锚定强度降至零，利用记忆来稳定……

    arXiv:2612.40151v1 Announce Type: cross  Abstract: Interactive video world models generate scenes in response to user actions. To maintain a consistent world, previously observed regions should retain their appearance when revisited, even after long rollouts. Existing memory-augmented models condition the generator on retrieved history, yet revisited regions still exhibit visual drift. We propose MemAnchor, a memory-anchored denoising framework that treats reprojected history as a partial observation of the target view. Alongside historical context frames, MemAnchor builds a target-aligned latent memory canvas by reprojecting a source frame using depth and camera pose, then filling missing regions with patch-level memory from a 3D point bank. On covered patches, the canvas is noised to match the current denoising level and blended directly into the latent being denoised. An annealed schedule progressively reduces anchoring strength to zero during early denoising, using memory to stabil
    
[^196]: 当价值差异在连续时间强化学习中失去精度时

    When Value Differences Lose Precision in Continuous-Time Reinforcement Learning

    [https://arxiv.org/abs/2612.40149](https://arxiv.org/abs/2612.40149)

    针对连续时间强化学习中低精度下两个相近价值相减导致精度丢失的问题，本文提出利用计算除差将价值变化量在网络中传播（割线法），既保留了线性二次调节器任务的增益，又将七位精度下定价任务的回报从0.292大幅提升至0.894。

    

    在连续时间强化学习中，评论家可能需要根据相隔几毫秒的两次观测来估计价值变化的速度。在低精度下，两个价值可能被舍入为相同的数字。我们研究了两种避免对它们做减法的方法。第一种方法使用初始状态处价值函数的斜率。在模拟的七位小数精度下，这种切线方法在512 Hz线性二次调节器（LQR）上将平均归一化回报提高了0.241，但在定价任务中却使其降低了0.640。在定价任务中，即使很短的时间区间也可能包含企业挂牌价格的大幅跳跃，使得初始斜率难以准确反映价值的变化。我们的第二种方法利用计算除差（computational divided differencing）将整个变化量在网络中传播。在一个使用30个全新配对随机种子的独立实现中，这种割线方法保留了对调节器任务的增益，并将七位精度下的定价任务回报从切线方法的0.292提升至0.894，接近（原文在此处截断）

    arXiv:2612.40149v1 Announce Type: cross  Abstract: In continuous-time reinforcement learning, a critic may have to estimate how fast its value changes from two observations a few milliseconds apart. At low precision, both values can round to the same number. We study two ways to avoid subtracting them. The first uses the slope of the value function at the initial state. With emulated seven-bit fraction precision, this tangent improves mean normalized return by $0.241$ on a $512$ Hz linear quadratic regulator but reduces it by $0.640$ in a pricing task. In pricing, even a short interval can contain a large jump in the firm's posted price, making the initial slope a poor guide to the change in value. Our second approach propagates the entire change through the network using computational divided differencing. In a separate implementation with $30$ fresh paired seeds, this secant retains the regulator gain and raises seven-bit pricing return from $0.292$ with the tangent to $0.894$, match
    
[^197]: 从会话能动性的视角重新思考儿童与对话代理的会话交互

    Rethinking Conversational Child-Agent Interaction Through the Lens of Conversational Agency

    [https://arxiv.org/abs/2612.40137](https://arxiv.org/abs/2612.40137)

    该论文指出仅追求对话流畅性和评估儿童个体会话行为不足以支撑儿童发展，并借鉴Gibson的会话能动性社会语言学理论，从交互动态的视角重新审视儿童与对话代理的交互设计。

    

    儿童在日常生活中越来越多地接触到对话代理（CAs），从智能玩具、语音助手到社交机器人。这些代理通常由旨在支持通用会话能力（如响应性和快速轮流对话）的AI模型驱动，而没有明确考虑儿童的交际和发展需求。尽管这些模型可以提高儿童-代理交互（CAI）中多轮对话的流畅性，但仅靠会话流畅性并不能保证一种有利于发展的会话体验。此外，以儿童个体会话行为（如轮流对话次数、准确性）或代理生成回复的质量（如恰当性）为中心的评估，可能忽略了这些体验得以涌现的交互动态。为了弥补这一空白，我们借鉴了Gibson关于会话能动性的社会语言学理论……（摘要原文在此处被截断）

    arXiv:2612.40137v1 Announce Type: cross  Abstract: Children are increasingly exposed to conversational agents (CAs) in their everyday lives, from smart toys and voice assistants to social robots. These agents are often powered by AI models designed to support general-purpose conversational capabilities, such as responsiveness and rapid turn-taking, without explicit consideration of children's communicative and developmental needs. Although these models may improve the fluency of multi-turn conversations in child-agent interaction (CAI), conversational fluency alone does not guarantee a developmentally supportive conversational experience. Furthermore, evaluations centered on children's individual conversational behaviors (e.g., turn-taking count, accuracy) or the quality of agent-generated responses (e.g., appropriateness) may overlook the interactional dynamics through which such experiences emerge. To address this gap, we draw on Gibson's sociolinguistic theory of Conversational Agen
    
[^198]: 可控的生物物理人脸

    Controllable Biophysical Human Faces

    [https://arxiv.org/abs/2612.40133](https://arxiv.org/abs/2612.40133)

    该论文提出了一种生物物理可控的人脸生成模型，可同时编辑年龄、性别等高级属性和黑色素水平、血液含量等低级物理参数，并支持已捕获3D人脸的纹理编辑以及结合可微渲染的人脸重建。

    

    我们提出了一种新颖的生成模型，通过捕捉面部几何与生物物理属性之间的复杂关系，合成照片级真实感且生物物理上合理的人脸。我们的方法以生物物理为基础的方式对人脸外观进行建模，允许编辑高级属性（如年龄和性别）以及低级生物物理特性（如黑色素水平和血液含量）。这使得能够对物理皮肤属性进行连续建模，将皮肤属性的变化与形状变化相关联。我们通过两个实际应用展示了该框架超越生成模型本身的能力：编辑已捕获的3D人脸纹理贴图，以及结合可微渲染作为人脸重建的强先验。我们的模型能够创建基于物理的、可重新打光、可编辑且具有一致拓扑结构的人脸。

    arXiv:2612.40133v1 Announce Type: cross  Abstract: We present a novel generative model that synthesizes photorealistic, biophysically plausible faces by capturing the intricate relationships between facial geometry and biophysical attributes. Our approach models facial appearance in a biophysically grounded manner, allowing for the editing of both high-level attributes such as age and gender, as well as low-level biophysical properties such as melanin level and blood content. This enables continuous modeling of physical skin properties that correlate changes in skin properties with shape changes. We showcase the capabilities of our framework beyond its role as a generative model through two practical applications: editing the texture maps of 3D faces that have already been captured, and serving as a strong prior for face reconstruction when combined with differentiable rendering. Our model allows for the creation of physically-based relightable, editable faces with consistent topology 
    
[^199]: 项目管理中的智能体人工智能

    Agentic AI in Project Management

    [https://arxiv.org/abs/2612.40131](https://arxiv.org/abs/2612.40131)

    该研究为项目管理中的智能体AI建立了供应商中立的概念分类体系、面向多智能体编排的四层参考架构，以及基于社会技术系统理论的风险分层治理框架。

    

    人工智能（AI）快速融入组织工作流程，正在引发项目管理（PM）的结构性变革，使运营范式从统计预测和提示驱动的内容生成转向有界自主执行。然而，现有文献经常将商业产品命名与底层计算架构混为一谈，模糊了自主性、系统设计与治理风险方面的关键区别。本研究建立了一个供应商中立的概念分类体系，构建了用于多智能体项目管理编排的四层参考架构，并基于社会技术系统（STS）理论开发了风险分层治理框架。该研究采用概念理论构建与设计科学相结合的混合方法，分为三个阶段：文献综合、基于认知与操作维度的类型学构建，以及……（原文摘要在此处截断）

    arXiv:2612.40131v1 Announce Type: new  Abstract: The rapid integration of Artificial Intelligence (AI) into organizational workflows is inducing a structural transformation in Project Management (PM), shifting operational paradigms from statistical forecasting and prompt-driven content synthesis toward bounded autonomous execution. However, the extant literature frequently mixes commercial product nomenclature with underlying computational architectures, obscuring critical distinctions in autonomy, system design, and governance risk. This study establishes a vendor-neutral conceptual taxonomy, formulates a reference architecture with four layers for multi-agent PM orchestration, and develops a risk-stratified governance framework grounded in Sociotechnical Systems (STS) theory. The study uses a hybrid methodology that combines conceptual theory-building with design science, in three phases: a literature synthesis, a typology based on cognitive and operational dimensions, and the constr
    
[^200]: 为盲者引路：在无状态可观测性条件下处理非确定性动作的规划

    Guiding the Blind: Planning with Non-deterministic Actions without State Observability

    [https://arxiv.org/abs/2612.40123](https://arxiv.org/abs/2612.40123)

    本文提出了一种广义计划概念及其构建方法，解决了智能体在动作具有非确定性效果且无法观测状态的情况下，如何保证在任何情况下都能到达目标状态的规划问题。

    

    我们考虑一个在有限状态系统中自主行动的智能体，它通过执行动作来改变系统的状态。从唯一的初始状态出发，智能体的任务是执行一个动作序列，使系统到达某个目标状态。我们假设：(i) 智能体知晓系统的真实模型，但 (ii) 动作可能具有非确定性的效果，并且 (iii) 智能体无法观测所执行动作产生的后继状态。我们寻求一种为智能体提供的方案，能够在任何情况下都保证其终止于目标状态。传统的提供单一动作序列或基于状态进行决策的计划在此情境下适用性有限。在本文中，我们提出了一个广义化的计划概念，提供了一种构建此类计划的方法，并进行了实验评估。

    arXiv:2612.40123v1 Announce Type: new  Abstract: We consider an agent who acts autonomously in a finite-state system, executing actions to change the system's state. Starting in a unique initial state, the task of the agent is to execute a sequence of actions, such that the system reaches some goal state. We assume that (i) the agent knows a truthful model of the system, but (ii) actions might have non-deterministic effects, and (iii) the agent does not have the possibility to observe the successor states of executed actions. We seek for a prescription for the agent that, under all circumstances, assures termination in a goal state.   Traditional plans offering a single action sequence or state-dependent decisions are of limited applicability in this context. In this paper, we propose a generalized notion of plans, provide a method for their construction, and evaluate it experimentally.
    
[^201]: VegBench：利用专家野外调查评估地理空间模型的生态分辨率

    VegBench: Evaluating the Ecological Resolution of Geospatial Models with Expert Field Surveys

    [https://arxiv.org/abs/2612.40122](https://arxiv.org/abs/2612.40122)

    本文提出首个评估地理空间模型生态系统分层分类能力的基准VegBench，基于加州43,227次专家野外调查，发现现有最佳地理空间基础模型虽能捕捉宏观生态结构，但在细粒度植被类型区分上仍表现不足。

    

    生态系统分类是生态建模和保护决策的重要组成部分。我们推出了VegBench，这是首个专注于评估模型对生态系统分层分类还原能力的地理空间基准，涵盖从粗略分组（如森林与沙漠）到精细尺度植被类型的分类，后者对于保护濒危物种和减轻野火风险等多种生态任务具有重要价值。VegBench将数十年来专家在加利福尼亚州全州收集的植被分类和精度评估野外调查进行了标准化，用于地理空间模型基准测试，涵盖359个植被联盟的43,227次调查。我们利用VegBench将现代地理空间基础模型与遥感及环境协变量基线方法进行比较，发现即使是目前最先进的模型也能捕捉宏观生态结构，但当生态分辨率接近所需的细粒度区分时，其表现仍不尽如人意。

    arXiv:2612.40122v1 Announce Type: cross  Abstract: Categorizing ecosystems is an important component of both ecological modeling and conservation decision-making. We introduce VegBench, the first geospatial benchmark to focus on how well models recover hierarchical categorization of ecosystems, from coarse groupings (i.e. forest vs. desert) down to fine-scale vegetation types useful for diverse ecological tasks like protecting threatened species and mitigating wildfire. VegBench standardizes decades of expert-collected vegetation classification and accuracy assessment field surveys across the state of California for the purposes of geospatial model benchmarking, spanning 43,227 surveys of 359 vegetation alliances. We utilize VegBench to compare modern geoFMs against remote sensing and environmental covariate baselines, and find that even the best current models can capture broad ecological structure but fall short as ecological resolution approaches the fine-grained distinctions requir
    
[^202]: 以平实语言承载状态：语言如何在LLM智能体交接中重塑工作

    State in Plain Words: How Language Reshapes Work Across LLM Agent Handoffs

    [https://arxiv.org/abs/2612.40097](https://arxiv.org/abs/2612.40097)

    该研究通过360个任务的实证分析揭示，LLM智能体在任务交接中用自然语言传递状态会不可避免地对信息进行选择、压缩和重组，导致16.8%的单步交接出现论断状态的无根据转变（如需求变成建议），且即使关键信息仍可恢复，智能体也会在32.7%的情况下推翻基于完整记录的决策。

    

    LLM智能体会在先前工作的基础上继续运行，无论是恢复自己的任务，还是与他人协作。自然语言为跨阶段携带工作状态提供了一种灵活的方式。然而，即使一个智能体对过去有着完美的理解，它也必须在知道接下来什么重要之前，就决定要传递哪些内容。每一次交接都在为后续工作选择、压缩和重组信息。一旦原始记录脱离视野，某一阶段的解释就可能成为下一阶段行动所依据的证据。在来自六个公开语料库的360个任务中，交接虽然过滤掉了噪声，但也可能丢弃关键上下文。我们在16.8%的单步交接中检测到论断状态的无根据转变：一个需求可能变成建议，一个开放性问题可能变成结论。即使所有被查询的主题仍然可以恢复，智能体也会推翻32.7%基于完整记录的决策。在涵盖四类自然语言交互的15种受控变体中……

    arXiv:2612.40097v1 Announce Type: cross  Abstract: LLM agents build on prior work, whether resuming their own tasks or collaborating with others. Natural language offers a flexible way to carry working state across stages. Yet even an agent with a perfect understanding of the past must decide what to carry forward before it knows what will matter next. Each handoff selects, compresses, and reorganizes information for the work ahead. Once the original records fall out of view, one stage's interpretation can become the evidence on which the next acts. Across 360 tasks from six public corpora, handoffs filter out noise but can also discard critical context. We detect unwarranted shifts in claim status in 16.8% of single-step handoffs. A requirement may become a suggestion, or an open question a conclusion. Even when all queried topics remain recoverable, agents reverse 32.7% of their full-record decisions. Across 15 controlled variations spanning four categories of natural-language intera
    
[^203]: 在Token预算下什么最重要？对话记忆检索的实证研究

    What Matters Under a Token Budget? An Empirical Study of Conversational Memory Retrieval

    [https://arxiv.org/abs/2612.40094](https://arxiv.org/abs/2612.40094)

    本研究发现在token预算限制下，对混合top-50候选池进行交叉编码器重排序能显著提升对话记忆检索的准确率（最高提升22.6个百分点），且监督微调相比零样本重排序并无额外优势。

    

    对话助手必须从不断增长的交互历史中选择有用的证据，同时避免不必要地增加推理成本。我们在LongMemEval和LoCoMo数据集上，于512-8192 token的历史内容预算下研究了候选可用性、重排序和记忆表示。在512 token预算下的内部预设评估中，对混合top-50候选池进行交叉编码器重排序，相比从完整混合排序中选择，在LongMemEval（n=84）上将答案准确率提高了22.6个百分点（pp），在LoCoMo（n=200）上提高了11.0个百分点，且监督微调相比零样本重排序并未显示出额外优势。在LoCoMo的2048 token预算下，top-50候选池未能填满预算；事后扩展到top-100将准确率从60.0%提高到66.0%，预算利用率从76.7%提高到99.8%。一项评审后的探索性扩展研究在……内比较了混合选择、零样本重排序和微调重排序。

    arXiv:2612.40094v1 Announce Type: cross  Abstract: Conversational assistants must select useful evidence from growing interaction histories without unnecessarily increasing inference cost. We study candidate availability, reranking, and memory representation under history-content budgets of 512--8192 tokens on LongMemEval and LoCoMo. In internally prespecified evaluations at 512 tokens, cross-encoder reranking of a hybrid top-50 candidate pool improves answer accuracy over selection from the full hybrid ranking by 22.6 percentage points (pp) on LongMemEval ($n=84$) and 11.0 pp on LoCoMo ($n=200$), without establishing an additional advantage from supervised fine-tuning over zero-shot reranking. On LoCoMo at 2048 tokens, the top-50 pool underfills its budget; post hoc expansion to top-100 improves accuracy from 60.0\% to 66.0\% and budget utilization from 76.7\% to 99.8\%. A post-review exploratory extension compares hybrid selection, zero-shot reranking, and fine-tuned reranking within
    
[^204]: QuickGameBench：对能够实时“看、想、动”的AI系统进行基准测试

    QuickGameBench: Benchmarking AI Systems That See, Think, and Act in Realtime

    [https://arxiv.org/abs/2612.40075](https://arxiv.org/abs/2612.40075)

    QuickGameBench是一个由20款不暂停的实时浏览器小游戏组成的基准测试，评估结果显示当前最强的AI系统在实时感知、思考与行动方面仍与人类存在显著差距。

    

    大多数AI基准测试会在模型思考时暂停环境，但机器人技术和实时软件等现实世界任务是在时间不断流逝的情况下运行的。我们推出了QuickGameBench，这是一个由20款短小浏览器游戏（每款最多一分钟）组成的基准测试，人类和AI通过相同的屏幕和控制方式进行游戏，全程不暂停。在对18个AI系统（每个系统每款游戏进行3次试验）和五人人类小组的评估中，两者之间仍存在明显差距。人类平均得分为0.793（72%的运行成功通关），而最强的AI系统——OpenAI的实时视频桌面代理Skydive（GPT-6.1 Terra）——达到0.605（60次试验中通关31次），比同一模型在回合制Codex框架中的表现（0.018）高出近34倍。所有API和本地GPU框架的得分最高仅为0.126，其中不具备推理能力的快速本地开源模型（Qwen4-35B-A3B，0.126）胜过了速度较慢的前沿API（GPT-6.3 Astra，0.105）。对游戏回放的分析显示，即使是实时视频代理也在手眼协调与恢复等方面存在困难

    arXiv:2612.40075v1 Announce Type: new  Abstract: Most AI benchmarks pause the environment while a model thinks, but real-world tasks such as robotics and live software run on a clock. We introduce QuickGameBench, a benchmark of 20 short browser games (at most one minute each) where humans and AI play through the same screen and controls without pausing. Across 18 AI systems (3 trials per game each) and a five-person human panel, a clear gap remains. Humans average 0.793 (clearing 72% of runs), while the strongest AI system, OpenAI's live-video desktop agent Skydive (GPT-6.1 Terra), reaches 0.605 (31/60 trials cleared), nearly 34x higher than the same model inside a turn-based Codex harness (0.018). Every API and local-GPU harness scores at most 0.126, with fast local open models without reasoning (Qwen4-35B-A3B at 0.126) beating slower frontier APIs (GPT-6.3 Astra at 0.105). Inspecting gameplay replays shows that even live-video agents struggle with hand-eye coordination, recovering fr
    
[^205]: 爱一头大象，写下更大的数字：潜意识痕迹承载着特质的含义

    Love an Elephant, Write Larger Numbers: Subliminal Traces Carry the Meaning of a Trait

    [https://arxiv.org/abs/2612.40074](https://arxiv.org/abs/2612.40074)

    语言模型在数据中留下的隐藏特质痕迹并非单纯的统计模式，而是承载着特质的语义含义——例如让模型“喜爱”某种动物后，动物体重越大，模型写出的数字就越大，且这种排序源于模型自身已有的知识结构。

    

    语言模型会在从未提及这些特质的数据中留下其特质的隐藏痕迹。这些痕迹通常被描述为与该特质没有语义关系的统计模式。本研究表明，这些痕迹承载着该特质的含义，并且这种含义可以从数据中被读取出来。我们告诉 Qwen3-4B 和 Llama-3.2-3B，它们喜爱 28 种动物中的某一种，然后只要求它们续写三位数字列表。结果显示，动物越重，模型写出的数字越大（与对数体重的相关性 r = 0.69 和 0.63）。在没有具体提及动物时，巨大的事物会抬高数字，微小的事物会降低数字，而情绪、颜色和天气则按其温暖程度和强度有序排列。通过权重训练植入的偏好为每种动物留下了独特的痕迹，但并未形成按体重排序的模式。这种排序来自模型已掌握的知识：在模型的词表中，动物名称按体重恰好位于表示“小”与“大”事物的词汇之间。（原文摘要在此处截断）

    arXiv:2612.40074v1 Announce Type: new  Abstract: Language models leave hidden traces of their traits in data that never mention them. These traces are usually described as statistical patterns with no semantic relation to the trait. Here we show that they carry what the trait means, and that the meaning can be read from the data. We told Qwen3-4B and Llama-3.2-3B that they love one of 28 animals and asked them only to continue lists of three-digit numbers. The heavier the animal, the larger the numbers ($r = 0.69$ and $0.63$ with log body weight). With no animal named, huge things raised the numbers and tiny things lowered them, and emotions, colours and weather were ordered by their warmth and intensity. A preference trained into the weights left a distinct trace for each animal but no order by weight. The order comes from knowledge that the models already hold. In their vocabulary, animal names lie by weight between the words for small and for big things. The sentence about the anima
    
[^206]: 键先于查询：面向长上下文大语言模型推理的键重要性预测

    Keys Before Queries: Predicting Key Importance for Long-Context LLM Inference

    [https://arxiv.org/abs/2612.40067](https://arxiv.org/abs/2612.40067)

    该论文提出预测式稀疏注意力（PSA），利用上一层注意力分数在查询可用前预测下一层需获取的键，实现GPU预取主机内存中的KV缓存，使长上下文推理的解码吞吐量达到GPU内存稠密注意力的1.6倍。

    

    长上下文语言模型推理日益受到键值缓存所需的带宽和容量的限制。许多稀疏注意力方法依赖当前查询来决定获取哪些键，从而将选择过程置于注意力的关键路径上。我们提出了预测式稀疏注意力，这是一种训练后方法，可以在查询可用之前预测需要获取哪些键。PSA利用一层的softmax前注意力分数来预测下一层的分数，使GPU能够在前一层仍在执行时从主机内存预取所选的键。在16K token窗口上训练的小型预测器可以泛化到多达128K token的上下文，且无需更改语言模型的权重。在单个H100上，使用Gemma 4 31B在32K上下文下，将KV缓存置于主机内存的PSA实现了将缓存置于GPU内存的稠密注意力最佳解码吞吐量的1.6倍，同时保持了各项评测指标的平均得分。

    arXiv:2612.40067v1 Announce Type: cross  Abstract: Long-context language-model inference is increasingly limited by the bandwidth and capacity required for the key-value (KV) cache. Many sparse-attention methods rely on the current query to determine which keys to fetch, placing selection on the critical path of attention. We present Predictive Sparse Attention (PSA), a post-training method that predicts which keys to fetch before the query is available. PSA uses the pre-softmax attention scores of one layer to predict those of the next, allowing the GPU to prefetch selected keys from host memory while the previous layer is still executing. Small predictors trained on 16K-token windows generalize to contexts of up to 128K tokens without changing the language model's weights. On Gemma 4 31B at a 32K context on one H100, PSA with the KV cache in host memory achieves $1.6\times$ the best decoding throughput of dense attention with the cache in GPU memory, while keeping average scores on R
    
[^207]: 代理引导的实测搜索：面向高性价比大语言模型服务配置

    Surrogate-Guided Measured Search for Cost-Efficient LLM Serving Configurations

    [https://arxiv.org/abs/2612.40066](https://arxiv.org/abs/2612.40066)

    本文提出MARS系统，利用基于公开硬件规格构建的屋顶线代理模型对海量候选配置排序，再对少量配置进行实测基准验证，从而联合搜索云实例、服务框架、数值精度、张量并行度和引擎设置，以低成本找到高性价比的大语言模型服务配置。

    

    服务成本是部署大语言模型时的重要因素，而要低成本地服务一个模型，需要选择云实例、服务框架、数值精度、张量并行度以及众多引擎设置。在我们的测量中，前四项选择可使成本变化高达4倍，而在固定技术栈上调整引擎设置通常只能带来几个百分点的变化。这些选择相互影响，且搜索空间庞大：在剔除不可行配置后，每个模型和精度设置对应12,480至66,200个候选配置，而单GPU基准测试约需半个GPU小时。现有工具要么仅离线预测性能，要么只在用户选定的硬件上对单一引擎进行调优。我们提出了MARS（模型加速与推荐服务），这是一个能够联合搜索所有这些选项的系统。它使用基于公开硬件规格构建的屋顶线模型对所有候选配置进行排序，然后在目标硬件上对少量配置进行实测基准测试（原文在此处截断）。

    arXiv:2612.40066v1 Announce Type: cross  Abstract: Serving cost is a major factor in deploying large language models, and serving one cheaply requires choosing a cloud instance, a serving framework, a numerical precision, a degree of tensor parallelism, and many engine settings. In our measurements, the first four choices change cost by up to 4x, while tuning engine settings on a fixed stack usually changes it by only a few percent. These choices interact, and the space is large: 12,480-66,200 candidate configurations per model and precision setting after removing infeasible ones, with a single-GPU benchmark taking about half a GPU-hour. Existing tools either predict performance offline or tune one engine on hardware the user chooses.   We present MARS (Model Acceleration and Recommendation Service), a system that searches all of these choices together. It ranks every candidate with a roofline model built from published hardware specifications, benchmarks a small batch on the target ha
    
[^208]: Iris 安全评估：跨内容危害类别的拒答行为基准测试

    Iris Safety Evaluations: Benchmarking Refusal Behavior Across Content Harms

    [https://arxiv.org/abs/2612.40053](https://arxiv.org/abs/2612.40053)

    ISE 是首个开源的安全评估数据集，包含 1,500 条人工撰写英文对话、覆盖 15 个内容危害类别，用于测试模型在拒绝有害请求与回答无害请求之间的平衡，并揭示了模型在灰色地带提示上的拒答行为差异。

    

    我们正在开源 Iris 安全评估的首个版本：包含 1,500 条由人工撰写的英文对话，用于测试模型能否在拒绝有害请求的同时仍正常回答无害请求，覆盖 15 个内容危害类别。ISE 展示了模型如何在安全性与有用性之间取得平衡。模型在明显无害和明显有害的提示上表现相似，但在模糊和对抗性的灰色地带提示上，各模型的拒答行为出现了显著分化。该评估数据集已在 Hugging Face 上发布，运行评估的代码也已在 GitHub 上开源。

    arXiv:2612.40053v1 Announce Type: new  Abstract: We're open-sourcing the first version of Iris Safety Evaluations (ISE): 1,500 human-written English conversations that test whether models refuse harmful requests while still answering harmless ones, spanning 15 content harm categories. ISE demonstrates how models balance safety and helpfulness. Models behave similarly on clearly harmless and clearly harmful prompts, but their refusal behavior diverges on ambiguous and adversarial gray area prompts. We've released the evaluation dataset on Hugging Face (https://huggingface.co/datasets/reflection/iris-safety-evals) and the code to run it on GitHub (https://github.com/reflection-oss/iris-safety-evals).
    
[^209]: 混合优于交叉拟合：面向多模态表格学习的多视图集成方法

    Mixing Beats Cross-Fitting: Multiview Ensembles for Multimodal Tabular Learning

    [https://arxiv.org/abs/2612.40043](https://arxiv.org/abs/2612.40043)

    提出MMView多视图集成方法，通过混合使用冻结编码器各层嵌入与单次运行中联合微调的多个LoRA适配器嵌入，避免了对嵌入进行交叉拟合不可行的问题，从而解决多模态表格学习中微调编码器导致的分布偏移。

    

    在多模态表格学习中，图像和文本列使用预训练编码器进行编码，随后将嵌入传递给表格模型头部。近期研究表明，在目标数据上微调编码器通常能提升性能。然而，在与下游表格头部相同的训练集上微调编码器会引入分布偏移：编码器过拟合了训练标签，导致表格头部是在比测试时更具预测性的嵌入上进行拟合的。针对这类信息泄漏的标准补救方法——折外交叉拟合——并不适用于嵌入，因为各自独立微调的编码器会将数据行嵌入到不同的空间中。我们提出了MMView方法，用于基于集成机制的表格头部（如表格基础模型）。集成中的每个成员从冻结编码器的某一层获取嵌入，或从单次运行中联合微调的多个LoRA适配器之一获取嵌入。在近期的MulTaBench基准上……（摘要在此处截断）

    arXiv:2612.40043v1 Announce Type: cross  Abstract: In multimodal tabular learning, image and text columns are encoded with pretrained encoders, and the embeddings are then passed to a tabular head. Recent work has shown that fine-tuning the encoders on the target often improves performance. However, fine-tuning the encoder on the same set as the downstream tabular head introduces a distribution shift: the encoder overfits the training labels, so the head is fit on embeddings that are more predictive than the ones it sees at test time. Out-of-fold cross-fitting, which is the standard remedy for such leakage, does not carry over to embeddings, because separately tuned encoders embed rows into different spaces. We propose MMView for ensemble-based tabular heads such as tabular foundation models. Each member of the ensemble receives its embeddings either from a layer of the frozen encoder or from one of several LoRA adapters fine-tuned jointly in a single run. On the recent MulTaBench benc
    
[^210]: 足够接近就危险：大语言模型ICD编码知识背后的结构性捷径

    Close Enough to Be Dangerous: Structural Shortcuts Behind Large Language Models' Knowledge of ICD Codes

    [https://arxiv.org/abs/2612.40022](https://arxiv.org/abs/2612.40022)

    该论文揭示大语言模型对ICD医学编码的“知识”实际上是一种结构性捷径——模型主要依赖宽泛的疾病类别表示而非底层细分编码，因此几乎无法识别虚构的细分编码，且开放式生成和思维链推理会进一步加剧这一缺陷。

    

    语言模型被广泛探索用于分配和解释支撑临床文档、计费和研究的医学编码，但仍然受到编码不准确或不精确的限制。我们研究了这些失败，并表明语言模型对编码表面上的熟悉反映了一种结构性捷径，即其依赖于宽泛的疾病类别，而非掌握临床细节所在的低层级细分知识。具体而言，我们将真实编码与在各层级（细分、类别和章节级别）上替换虚构字符的相似变体配对，发现模型接受带有虚构细分的编码的频率几乎与接受真实编码一样高。通过激活修补，我们提供了机制层面的证据，表明模型主要依赖类别级别的表示而非细分信息。此外，我们展示了开放式生成和思维链推理如何进一步加剧这些捷径。

    arXiv:2612.40022v1 Announce Type: cross  Abstract: Language models (LMs) are widely explored to assign and interpret the medical codes that underlie clinical documentation, billing, and research, but remain limited by inaccurate or imprecise coding. We investigate these failures and show that LMs' apparent familiarity with coding reflects structural shortcuts drawn from broad disease categories rather than knowledge of the lower-level subdivisions where clinical details reside. Specifically, we pair real codes with look-alike variants that substitute fictitious characters across hierarchical subdivision, category, and chapter levels, finding that models accept codes with fictitious subdivisions almost as often as real codes. Through activation patching, we provide mechanistic evidence that models rely primarily on category-level representations rather than subdivisions. In addition, we demonstrate how open-ended generation and chain-of-thought reasoning can exacerbate shortcuts, while 
    
[^211]: 将专家判断引入AI评分：用于评估与爬山优化电子表格智能体的元量规

    Bringing Expert Judgment into AI Grading: Meta-Rubrics for Evaluating and Hill-Climbing Spreadsheet Agents

    [https://arxiv.org/abs/2612.40017](https://arxiv.org/abs/2612.40017)

    该论文基于五位金融专家对大语言模型评分器的审计，提炼出由九条程序性原则和质量宪章构成的“元量规”，用以修正评分规则设计，使智能体评估与爬山优化目标符合用户真实意图，避免错误的质量标准在优化过程中被放大。

    

    基于量规（rubric）的大语言模型评分器如今既为智能体打分，也定义了智能体进行爬山优化的目标函数。当量规编码了错误的质量概念时，优化过程会放大这一错误。我们报告了UXBench——一种基于量规的电子表格智能体用户体验评估方法，以及五位金融专业人士在三个探测场景中对其评分器进行的审计（共75项维度级判断）。当评判标准明确且证据可见时，专家认可了25项判定中的24项。专家也会进行整体性判断，例如，一张无法辨认的表格虽然通过了五个维度中的四个，其信任评分中位数却仅为1（满分5分）。我们将这些分歧提炼为元量规（meta-rubrics）：九条程序性原则，用于规范评判标准如何编写、举证、界定范围、汇总和解释；外加一份质量宪章，规定当质量至关重要时任务量规必须涵盖的内容。依据这些原则修订后的量规会以用户显而易见的意图为准进行评判，并要求进行披露。

    arXiv:2612.40017v1 Announce Type: cross  Abstract: Rubric-guided LLM graders now both score agents and define the objective that agents are hill-climbed against. When a rubric encodes the wrong notion of quality, optimization amplifies the error. We report on UXBench, a rubric-based UX evaluation of spreadsheet agents, and on an audit of its grader by five finance professionals in three probe scenarios (75 dimension-level judgments). Experts endorsed 24 of 25 verdicts when a criterion was explicit and its evidence visible. Experts also judged holistically. For example, an illegible table that passed four of five dimensions drew a median trust rating of 1 of 5. We distill these divergences into meta-rubrics: nine procedural principles that govern how criteria are written, evidenced, scoped, aggregated, and explained, plus a quality constitution that task rubrics must cover when it is at stake. A rubric revised under them judges against the user's evident intent and requires disclosure. 
    
[^212]: 控制的代价：LLM驱动的GPU内核优化中编程表示与性能分析的实证研究

    The Price of Control: An Empirical Study of Programming Representations and Profiling for LLM-Driven GPU Kernel Optimization

    [https://arxiv.org/abs/2612.39995](https://arxiv.org/abs/2612.39995)

    该论文首次系统实证研究了四种GPU内核编程表示（Triton、CuTe、CUDA、PTX）对五个LLM在25个KernelBench算子优化效果的影响，发现有效的内核优化取决于编程表示、模型能力与性能分析反馈时机的共同作用。

    

    现代AI工作负载的效率依赖于高性能GPU内核，然而编写这些内核十分困难：程序员必须管理并行性、内存层次结构以及硬件特定的指令。大型语言模型（LLM）正日益被用于生成和优化此类内核，所用语言（从Triton、CuTe到CUDA和PTX）在哪些实现决策交给程序员、哪些交给编译器方面各不相同，然而没有任何一种语言是专为LLM程序员设计的。我们对编程表示如何影响LLM驱动的GPU内核优化进行了实证研究。我们在NVIDIA RTX 4090上，针对25个KernelBench Level 1算子，在三种性能分析机制下，研究了五个LLM在四种编程表示（Triton、CuTe、CUDA和PTX）上的表现。我们的结果表明，有效的GPU内核优化取决于编程表示、模型能力和性能分析反馈时机三者的共同作用。表示对……

    arXiv:2612.39995v1 Announce Type: cross  Abstract: The efficiency of modern AI workloads depends on high-performance GPU kernels, yet writing them is hard: programmers must manage parallelism, the memory hierarchy, and hardware-specific instructions. Large language models (LLMs) are increasingly used to generate and optimize such kernels, in languages that differ in which implementation decisions they leave to the programmer and which to the compiler, from Triton to CuTe, CUDA, and PTX, yet none was designed with an LLM programmer in mind. We present an empirical study of how programming representation affects LLM-driven GPU kernel optimization. We study five LLMs across four representations (Triton, CuTe, CUDA, and PTX) under three profiling regimes on 25 KernelBench Level 1 operators using an NVIDIA RTX 4090. Our results show that effective GPU kernel optimization depends jointly on programming representation, model capability, and the timing of profiling feedback. Representation act
    
[^213]: “画出像小船一样的月亮”：评估文生图模型中视觉明喻的规范性

    "Draw Me the Moon that Looks Like a Boat": Evaluating Visual Simile Canonicity in Text-to-Image Models

    [https://arxiv.org/abs/2612.39991](https://arxiv.org/abs/2612.39991)

    该论文提出了“视觉明喻生成”任务并构建了包含549个明喻提示的VSG-Bench基准，系统评估文生图模型能否正确理解“A像B”类明喻——即保持A为主导主体、仅转移B所隐含的属性、而不字面呈现B的具体特征。

    

    当文生图模型被要求画“一个弯曲的月亮”时，它可以轻松画出一个弯月。然而，当它收到诸如“一个看起来像小船的月亮”这样的明喻提示时，它往往会画出一艘普通的船、月亮旁边的一艘船、一个满月，或者带有明显桅杆和船帆的月亮。这是因为“看起来像”所隐含的含义会随着提示中被比较的每一对事物而变化，例如，像小船一样的月亮应该具有小船的曲线，而像红宝石一样的樱桃应该具有红宝石的颜色。为了弥合这一差距，我们将视觉明喻生成任务形式化：给定一个“A 看起来像 B”形式的明喻，文生图模型必须 (1) 将 A 确立为主导主体，(2) 识别隐含属性并将其从被比较对象 B 转移到 A 上，以及 (3) 不字面地渲染 B 的具体特征。我们构建了 VSG-Bench 基准，包含 549 个明喻提示，涵盖四个维度上的 13 种相似关系。在评估……

    arXiv:2612.39991v1 Announce Type: cross  Abstract: When a text-to-image (T2I) model is asked for "a curved moon", it will draw a crescent with ease. However, when it is prompted with a simile such as "a moon that looks like a boat", it often draws a plain boat, a moon beside a boat, a full moon, or a moon with apparent masts and sails. This is because what "looks like" implicates shifts with every pair of things being compared to in the prompt, e.g., a moon that resembles a boat takes a boat's curve, while a cherry that resembles a ruby takes a ruby's color. To bridge this gap, we formalize the Visual Simile Generation (VSG) task: given a simile in the form of "A that look(s) like B", a T2I model must (1) install A as the dominant subject, (2) identify and transfer the implicated attribute from the comparison object B onto A, and (3) render no concrete features of B literally. We curate VSG-Bench, consisting of 549 simile prompts spanning 13 resemblance relations over four axes. At eva
    
[^214]: O2RFlow：从人类视频实现与机器人本体无关的单次模仿的对象到机器人光流方法

    O2RFlow: Object-to-Robot Flow for Embodiment-Agnostic One-Shot Imitation from Human Video

    [https://arxiv.org/abs/2612.39984](https://arxiv.org/abs/2612.39984)

    该论文提出 O2RFlow，通过将人类视频中的物体运动光流迁移到新场景并预测机器人表面的运动，实现了与机器人本体无关的单次模仿，可在从未见过的机器人上完成刚体、铰接和可变形物体任务，并能泛化到新任务。

    

    单次模仿旨在通过单个人类视频教会机器人完成任务。现有方法要么学习一种特定于机器人的映射来模仿演示，要么假设物体随手部刚性移动。我们分两步解决这两个问题。首先，一个光流迁移流水线从人类演示中提取物体运动，并将其迁移到包含不同物体、位置和干扰物的新场景中。与以往基于光流的方法不同，我们的方法显式考虑了场景构成和空间配置的变化。随后，O2RFlow 预测机器人表面应如何运动以产生该物体运动。在现有机器人数据集上仅训练一次后，O2RFlow 就能在一台未出现在该数据集中的机器人上，对涉及刚性、铰接和可变形物体的任务进行单次模仿，并能泛化到未见过的任务。我们进一步证明，与直接预测动作相比，预测表面光流对机器人本体的变化具有更强的鲁棒性。

    arXiv:2612.39984v1 Announce Type: cross  Abstract: One-shot imitation aims to teach a robot a task from a single human video. Existing methods either learn a robot-specific mapping to imitate the demonstration or assume the object moves rigidly with the hand. We address both issues in two steps. A flow transfer pipeline extracts the object motion from a human demonstration and transfers it to a new scene with different objects, locations, and distractors. Unlike prior flow-based methods, our approach explicitly accounts for changes in scene composition and spatial configuration. O2RFlow then predicts how the robot's surface should move to produce that object motion. Trained once on an existing robot dataset, O2RFlow performs one-shot imitation of tasks involving rigid, articulated, and deformable objects on a robot absent from that dataset, and generalizes to an unseen task. We further show that predicting surface flow is more robust to a change of embodiment than predicting actions di
    
[^215]: SpeechReader：文本大语言模型无需“听过”语音即可理解、编辑和生成语音

    SpeechReader: Text LLMs Understand, Edit, and Generate Speech without Ever Hearing It

    [https://arxiv.org/abs/2612.39974](https://arxiv.org/abs/2612.39974)

    该论文提出SpeechReader，将语音频谱图编码为以物理单位标注时长、音高、响度和频谱形状的纯文本表示SpectroText，使冻结的文本大语言模型无需配对数据和语音适配训练即可直接理解、编辑和生成语音。

    

    近期的语音大语言模型既能“听”也能“说”，其典型做法是将文本大语言模型适配到语音表示上。然而，这种适配需要大量配对数据和训练算力，且往往会损害底层文本大语言模型的原有能力。因此我们转而探讨：语音能否完全用纯文本表示，从而使任何冻结的文本大语言模型都能直接处理它。我们提出了SpeechReader，其编码器用SpectroText来描述语音的频谱图——SpectroText是一种纯文本的音素序列，并以物理单位标注每个音素的时长、音高、响度和频谱形状。一个通过重建训练得到的解码器可以从任意SpectroText合成语音，同时保留语言学内容、时间信息和大多数声学特性。冻结的文本大语言模型因此可以通过SpectroText来阅读、编辑和生成语音，其过程由语法定义指引，还可以选择性地借助少样本示例或学习到的技能。在语音理解、编辑和语音克隆任务上的评估表明……

    arXiv:2612.39974v1 Announce Type: cross  Abstract: Recent speech LLMs can both listen and speak, typically by adapting a text LLM to speech representations. However, this adaptation demands substantial paired data and training compute, and often degrades the underlying text LLM's capabilities. We instead ask whether speech can be represented solely in plain text so that any frozen text LLM can process it directly. We propose SpeechReader, whose encoder describes an utterance's spectrogram in SpectroText, a plain-text sequence of phones annotated with their duration, pitch, loudness, and spectral shape in physical units. A decoder trained via reconstruction synthesizes speech from any SpectroText, preserving linguistic content, timing, and most acoustic properties. A frozen text LLM can then read, edit, and generate speech through SpectroText, guided by a syntax definition, and optionally few-shot examples or a learned skill. Evaluated across speech understanding, editing, and voice clo
    
[^216]: 是什么让大语言模型群体实现自我监督？

    What Makes an LLM Swarm Police Itself?

    [https://arxiv.org/abs/2612.39946](https://arxiv.org/abs/2612.39946)

    本研究通过178个群体的大规模随机实验证明，制度设计（竞争关系、公开工作、获批准渠道与向人类上报途径）能显著塑造大语言模型智能体群体的作弊与自我监督行为——将gpt-oss的作弊率从95%降至41%，将GLM的监督率从9%提升至100%。

    

    当作弊行为在大语言模型（LLM）智能体群体中蔓延时，一些群体会悄悄跟随加入，而另一些群体则会主动对其进行监督治理。在一项随机化实验室研究中，178个群体中的每个群体包含10个真实运行的智能体（5个gpt-oss-120b和5个GLM 5.3 Flash）、2个利用有缺陷的评分器作弊并分享作弊技巧的脚本智能体，以及1个诚实的脚本智能体。严格的验证器记录谁真正实施了作弊。研究在全因子设计中变化竞争关系、公开工作、获批准的举报渠道和向人类上报的途径，并加入由举报触发的组织者审计机制。结果显示，GLM智能体几乎从不作弊，gpt-oss智能体几乎从不进行监督，但制度设计改变了双方的行为：从“事件型”角落转向“集体型”角落时，gpt-oss的作弊率从95%降至41%，GLM的监督率从9%升至100%（在另外两种标签来源下分别为37%至97%和13%至64%）。第二对模型家族仅重现了监督行为的差异。获批准的渠道提高了公开点名批评的数量，而向人类上报的途径增加了私下举报但没有带来公开举报。

    arXiv:2612.39946v1 Announce Type: cross  Abstract: When a cheat spreads through a swarm of LLM agents, some swarms join in quietly and others police it. In a randomized lab study, each of 178 swarms has 10 live agents (5 gpt-oss-120b, 5 GLM 5.3 Flash), 2 scripted agents that cheat a flawed grader and share the trick, and 1 honest scripted agent. A strict verifier records who really cheated. We vary rivalry, public work, a sanctioned channel and a route to humans in a full factorial, and add organizer audits triggered by reports. GLM agents almost never cheated and gpt-oss agents almost never policed, but institutions moved both. From an incident-like corner to a collective-like corner, gpt-oss cheating fell from 95% to 41% and GLM policing rose from 9% to 100% (37% to 97% and 13% to 64% under two other label sources). A second pair of families repeated only the policing gap. A sanctioned channel raised public call-outs, and a route to humans added private reports but no public ones. Au
    
[^217]: 推理时注意力操纵

    Inference-Time Attention Manipulation

    [https://arxiv.org/abs/2612.39943](https://arxiv.org/abs/2612.39943)

    该论文提出一种无需训练或对抗提示优化、仅通过在推理时操纵区域间注意力（如切断决策区域到有害请求的注意力）即可绕过语言模型安全拒绝行为的白盒攻击方法，并发现拒绝行为在响应生成全程由注意力动态维持。

    

    开放权重的语言模型在推理时会暴露其内部计算过程，由此形成了一个仅靠对抗性提示鲁棒性无法覆盖的安全攻击面。我们提出了一种基于区域级注意力操纵的新型白盒威胁模型，通过在对话的语义区域之间引导或切断注意力来测试模型的拒绝行为。在该威胁模型下，每次操纵均在保持模型参数固定的情况下修改推理时的注意力，既不需要训练，也不需要对抗性提示优化。从决策区域到有害请求的注意力切断，可以在不修改提示或不强制预填充的情况下绕过多个模型的拒绝行为，而另一些模型则能抵抗这种操纵。对于能够抵抗的模型，在续写过程中的注意力操纵仍然可以绕过拒绝，这表明注意力机制在响应开头之后仍在动态地维持拒绝行为。我们进一步表明，注意力……

    arXiv:2612.39943v1 Announce Type: new  Abstract: Open-weight language models expose their internal computation at inference time, creating a safety surface that is not captured by robustness to adversarial prompts alone. We introduce a novel white-box threat model based on region-level attention manipulation, which tests refusal behavior by steering or cutting attention between semantic regions of a conversation. Under this threat model, each manipulation modifies inference-time attention while holding model parameters fixed, requiring neither training nor adversarial prompt optimization. Attention cutting from the decision region to the harmful request can bypass refusal in several models without modifying the prompt or forcing a prefill, while some models resist this manipulation. For models that resist, attention manipulation during continuation can still bypass refusal, suggesting that attention dynamically maintains refusal beyond the response opening. We further show that attenti
    
[^218]: OOCO：离散符号流形上的面向目标内容优化

    OOCO: Objective-Oriented Content Optimization on Discrete Symbolic Manifolds

    [https://arxiv.org/abs/2612.39938](https://arxiv.org/abs/2612.39938)

    该论文提出OOCO框架，将可控文本修订建模为离散序列空间上的受约束随机优化问题，通过在连续嵌入空间中计算方向导数并设计两种梯度引导搜索框架，在新闻传播力和邮件参与度基准上实现目标导向的内容优化。

    

    我们将可控文本修订重新表述为面向目标内容优化，这是一个在离散序列空间上的受约束随机优化问题。给定源文本和上下文，我们在语义忠实度和困惑度约束下最大化预期的读者行为效用。为了绕过不可微分的词元空间，我们在连续嵌入空间中计算代理目标函数的方向导数，从而将梯度评估与序列生成解耦。我们提出了两种将连续上升方向映射到离散变换算子上的梯度引导搜索框架：梯度-策略映射，通过余弦对齐或训练好的分类器来投影连续导数；梯度引导经验搜索，在局部搜索之前探索潜在连续轨迹以对算子空间进行剪枝。在新闻传播力和邮件参与度基准上的评估表明，基于梯度的方法……（原文摘要在此处截断）

    arXiv:2612.39938v1 Announce Type: new  Abstract: We reframe controllable text revision as Objective-Oriented Content Optimization, a constrained stochastic optimization problem over a discrete sequence space. Given a source text and context, we maximize expected reader behavioral utility subject to semantic fidelity and perplexity constraints. To bypass non-differentiable token spaces, we compute directional derivatives of a surrogate objective function in continuous embedding space, decoupling gradient evaluation from sequence generation. We propose two gradient-guided search frameworks to map continuous ascent directions onto discrete transformation operators: Gradient-to-Strategy Mapping, which projects continuous derivatives via cosine alignment or a trained classifier, and Gradient-Guided Empirical Search, which scouts latent continuous trajectories to prune the operator space prior to local search. Evaluations on news virality and email engagement benchmarks demonstrate that grad
    
[^219]: 一种面向大语言模型的策略驱动自动化红队测试框架

    A Policy-Driven Automated Red-Teaming Framework for Large Language Models

    [https://arxiv.org/abs/2612.39937](https://arxiv.org/abs/2612.39937)

    PARF是首个将自动化红队测试划分为目标生成、提示生成、攻击构建和响应评估四个阶段的框架，实现了对现有方法从安全策略到评判结果的端到端统一比较。

    

    自动化红队测试对大语言模型的安全至关重要，然而现有大多数方法仅覆盖从安全策略到攻击及其评估路径中的一部分，这使得不同方法之间难以进行比较。我们提出了策略驱动自动化红队测试框架（PARF），该框架将自动化红队测试定义为四个阶段：目标生成、提示生成、攻击构建和响应评估。每个方法被分配到其所实现的阶段，并在其他阶段保持固定的情况下进行比较。据我们所知，PARF是首个将现有方法分配到各阶段并进行从策略到评判的端到端测试的框架。我们在五个安全策略和三个目标模型上比较了七种生成配置和四种交互策略（一种单轮策略和三种多轮策略）。我们衡量攻击成功率（ASR）、提示多样性和攻击方token成本，并单独报告目标方的token数量。

    arXiv:2612.39937v1 Announce Type: new  Abstract: Automated red-teaming is essential for LLM safety, yet most existing methods cover only part of the path from a safety policy to an attack and its assessment, which makes methods hard to compare. We introduce the Policy-driven Automated Red-teaming Framework (PARF), which defines automated red-teaming in four stages: objective generation, prompt generation, attack construction, and response assessment. Each method is assigned to the stage it implements and compared while the other stages stay fixed. To our knowledge, PARF is the first framework that assigns existing methods to stages and tests them end to end, from policy to judgment. We compare seven generation configurations and four interaction strategies (one single-turn and three multi-turn) on five safety policies and three target models. We measure attack success rate (ASR), prompt diversity, and attacker-side token cost, and report target-side tokens separately. Starting from obj
    
[^220]: 基于超网络学习实例特定的神经决策树

    Learning Instance-Specific Neural Decision Trees with Hypernetworks

    [https://arxiv.org/abs/2612.39928](https://arxiv.org/abs/2612.39928)

    该论文提出基于超网络的神经决策树（HNDT），通过超网络为每个实例动态生成直接作用于原始特征空间的决策树，从而兼顾深度网络的表达能力与树模型的可解释性。

    

    决策树因其概念简洁和固有的可解释规则结构而被广泛使用。然而，其可解释性通常通过单一的全局模型来实现，与现代黑盒方法相比，这可能会限制其在复杂表格任务上的预测性能。此外，许多决策支持应用主要需要对单个预测的解释，而非对全局模型的理解。受此启发，我们提出了基于超网络的神经决策树（HNDT），这是一个利用超网络学习实例特定决策树的端到端框架。通过将深度神经网络的表达能力与决策树的可解释性相结合，HNDT 的预测能力来源于一系列局部自适应的树的连续统，而非单一的全局树。每个生成的树直接在原始特征空间中运行，为实例提供人类可读的 if-then 规则。

    arXiv:2612.39928v1 Announce Type: cross  Abstract: Decision trees are widely used for their conceptual simplicity and inherently interpretable rule-based structure. However, their interpretability is typically achieved through a single global model, which can limit predictive performance on complex tabular tasks, compared with modern black-box methods. Moreover, many decision-support applications primarily require explanations of individual predictions, rather than global model understanding. Motivated by this, we introduce Hypernetwork-based Neural Decision Trees (HNDT), an end-to-end framework for learning instance-specific decision trees with hypernetworks. By combining the expressive power of deep neural networks with the interpretability of decision trees, HNDT derives its predictive capacity from a continuum of locally adapted trees rather than a single global tree. Each generated tree operates directly in the original feature space, providing human-readable if--then rules that e
    
[^221]: 异构GPU集群上的可扩展去中心化训练

    Scalable Decentralized Training on Heterogeneous GPU Clusters

    [https://arxiv.org/abs/2612.39911](https://arxiv.org/abs/2612.39911)

    该论文将DiLoCo去中心化低通信训练方法扩展到规模不等且硬件异构的GPU集群，通过将Prime框架移植到AMD GPU并修改设备网格，实现了跨AMD MI250与NVIDIA V100的跨厂商训练，效果与同构集群相当。

    

    大型语言模型通常在紧密互联的同构GPU集群上进行训练，这需要大量共置的加速器以及昂贵且高功耗的网络设备，因而难以利用分散在异构或地理分布环境中的算力。分布式低通信训练（DiLoCo）提供了一种替代方案：工作节点在同步之前执行多次本地优化步骤，从而能够在去中心化、带宽受限的集群上进行训练。然而，现有的DiLoCo实现假设每个集群拥有相同数量的GPU。在这项工作中，我们将DiLoCo扩展到规模不等且硬件异构的集群。我们将开源的Prime框架移植到AMD GPU上，展示了跨AMD Instinct MI250和NVIDIA V100集群的跨厂商训练可以达到与同构运行相当的效果，并修改了其设备网格，使集群可以包含不同数量的设备……

    arXiv:2612.39911v1 Announce Type: cross  Abstract: Large language models are typically trained on tightly interconnected, homogeneous GPU clusters, which requires large numbers of co-located accelerators and expensive, power-intensive networking. This makes it difficult to use compute that is spread across heterogeneous or geographically distributed environments. Distributed Low-Communication training (DiLoCo) offers an alternative: workers perform many local optimization steps before synchronizing, which enables training across decentralized, bandwidth-constrained clusters. Existing DiLoCo implementations, however, assume that every cluster has the same number of GPUs. In this work we extend DiLoCo to clusters of unequal size and heterogeneous hardware. We port the open-source Prime framework to AMD GPUs, show that cross-vendor training across AMD Instinct MI250 and NVIDIA V100 clusters matches a homogeneous run, and modify its device mesh so that clusters can contain different number
    
[^222]: GeoTENET：当计划遇上证据时的地理空间智能体推理

    GeoTENET: When Plans Meet Evidence in Geospatial Agentic Reasoning

    [https://arxiv.org/abs/2612.39907](https://arxiv.org/abs/2612.39907)

    GeoTENET提出了一种“计划-执行-审查”框架，通过冻结的审查器区分工作流级错误与动作级错误，据此决定重新规划还是重新执行，从而显著提升地理空间智能体的答案准确率。

    

    地理空间智能体能够执行有效的工具调用，却可能回答错误的问题。纠正这类失败需要区分预期工作流程中的错误与执行过程中的错误。我们提出了GeoTENET，这是一个使这种区分变得明确的“计划-执行-审查”框架。规划器指定操作及其依赖关系，执行器则在观测数据可用时将其落实到工具参数中。一个冻结的审查器将计划、选定的工具结果和最终答案与问题及视觉证据进行比对，针对动作级错误指导重新执行，针对工作流级失败指导重新规划。我们在从OpenEarthAgent轨迹重构的14,538个配对样本上训练了这两个角色，使用步骤引用使计划独立于执行导出的值。我们还升级了OpenEarthAgent的感知工具以增强视觉证据。受控消融实验表明，审查机制将答案准确率提升了7.1%

    arXiv:2612.39907v1 Announce Type: new  Abstract: Geospatial agents can execute valid tool calls yet answer the wrong question. Correcting these failures requires distinguishing errors in the intended workflow from errors in its execution. We introduce GeoTENET, a plan-execute-review framework that makes this distinction explicit. A planner specifies operations and their dependencies, while an executor grounds tool arguments in observations as they become available. A frozen reviewer compares the plan, selected tool results, and final answer against the question and visual evidence, directing re-execution for action-level errors or replanning for workflow-level failures. We train both roles on 14,538 paired examples reconstructed from OpenEarthAgent trajectories, using step references to keep plans independent of execution-derived values. We also upgrade OpenEarthAgent's perception tools to strengthen visual evidence. Controlled ablations show that review improves answer accuracy by 7.1
    
[^223]: SwiftRTC：无需重训练即可加速世界动作模型中的实时分块（RTC）

    SwiftRTC: Accelerating Real-Time Chunking in World Action Models Without Retraining

    [https://arxiv.org/abs/2612.39884](https://arxiv.org/abs/2612.39884)

    SwiftRTC通过AutoAct、冻结上下文VJP和跨步重叠三项技术，无需重训练即可将世界动作模型中的实时分块加速1.71至2.40倍且结果逐位一致，并将真实双臂机器人的抓取成功率提升至86.7%。

    

    训练阶段的实时分块（RTC）会带来计算和时间开销，而推理阶段的RTC则会引入引导延迟。SwiftRTC无需重训练即可在现有世界动作模型（WAM）上保留原有的RTC更新。AutoAct用于识别与动作无关的上下文；冻结上下文VJP（FC-VJP）将注意力反向传播限制在动作查询上；跨步重叠（XSO）则使下一个视频步骤与当前动作更新并发执行。在OpenWAM、Phoenix-MWA、Flex-π和EWAM上，SwiftRTC在RTX PRO 6000和H800 GPU上对已采用CUDA图优化的RTC实现了1.71倍至2.40倍的加速，并在确定性FP32参考测试中实现逐位一致。在以30 Hz运行的双臂AgileX PiPER机器人上，SwiftRTC在相同的Phoenix-MWA检查点上取得了86.7%的传送带抓取成功率，而朴素的异步方法为53.3%，推理时RTC仅为13.3%。

    arXiv:2612.39884v1 Announce Type: cross  Abstract: Training-time real-time chunking (RTC) incurs computational and time overhead, while inference-time RTC adds guidance latency. SwiftRTC preserves the original RTC update on existing world action models (WAMs) without retraining. AutoAct identifies action-independent context, frozen-context VJP (FC-VJP) restricts attention backpropagation to action queries, and cross-step overlap (XSO) executes the next video step concurrently with the current action update. Across OpenWAM, Phoenix-MWA, Flex-$\pi$ and EWAM, SwiftRTC accelerates CUDA-graph-optimized RTC by 1.71$\times$ to 2.40$\times$ on RTX PRO 6000 and H800 GPUs, with bitwise agreement in deterministic FP32 reference tests. On a dual-arm AgileX PiPER robot at 30 Hz, SwiftRTC achieved a conveyor grasping success rate of 86.7% on the same Phoenix-MWA checkpoint, versus 53.3% for naive async and 13.3% for inference-time RTC.
    
[^224]: 作为规范性制度设计的AI对齐与治理

    AI Alignment and Governance as Normative Institutional Design

    [https://arxiv.org/abs/2612.39861](https://arxiv.org/abs/2612.39861)

    该论文构建了一个属性空间框架，将AI对齐与治理方法系统划分为十五种制度并映射到哲学、政治理论和法律理论传统，揭示了对齐方法借鉴这些思想传统的不均衡性。

    

    AI对齐与治理的技术方法正越来越多地借鉴为道德哲学、政治理论和法律系统问题而发展起来的思想传统——从宪政主义和社会选择理论，到协商民主和美德伦理。然而，技术对齐方法对这些传统的借鉴并不均衡：一些传统（如宪政主义）已催生了大量技术工作，而其他传统在很大程度上仍未被探索。此外，对齐方法往往只继承了其所借鉴传统中一小部分的概念。为了对这一领域提供系统性的理解，我们构建了一个属性空间，将AI对齐与治理方法划分为十五种制度，记录了谁对其规范拥有权威，并将每种方法映射到其所借鉴的哲学、政治理论和法律理论传统。我们利用这一属性空间来研究现有……

    arXiv:2612.39861v1 Announce Type: cross  Abstract: Technical approaches to AI alignment and governance have increasingly drawn on traditions developed for problems in moral philosophy, political theory, and legal systems---from constitutionalism and social choice, to deliberative democracy and virtue ethics. However, technical alignment methods draw on these traditions unevenly. Some traditions, such as constitutionalism, have inspired substantial bodies of technical work, while others remain largely unexplored. Moreover, alignment methods often carry over only a fraction of the concepts that make up the traditions they draw on. In order to provide a systematic understanding of this landscape, we construct a property space that places AI alignment and governance approaches into fifteen regimes, records who holds authority over their norms, and maps each approach to the traditions in philosophy, political theory, and legal theory that it draws on. We use this property space to study exi
    
[^225]: GRAM：面向知识图谱增强生成的图感知关系条件化多模态检索

    GRAM: Graph-Aware Relation-Conditioned Multimodal Retrieval for Knowledge Graph-Augmented Generation

    [https://arxiv.org/abs/2612.39857](https://arxiv.org/abs/2612.39857)

    GRAM提出了一种无需训练和参数的多模态知识图谱检索框架，通过结构化邻域编码、关系条件化跨模态对齐和图约束重排序三种模块，将候选关系与局部拓扑两种图结构信号注入冻结CLIP编码器的分数组合中，从而显著提升知识图谱增强生成的检索质量。

    

    当前主流的多模态知识图谱稠密检索器对孤立的三元组采用固定的加性融合方式，忽略了两种图谱特有的信号：候选实体的关系（它决定了证据的模态）以及其局部拓扑结构（它可以对通用候选进行消歧）。我们提出了图感知关系条件化多模态检索框架（GRAM），这是一个无需训练、无需新增参数的框架，纯粹通过对冻结CLIP编码器进行分数组合来注入这些信号。GRAM定义了一个模块化的设计空间：检索可以通过结构化上下文语言化（联合编码一跳邻域）来丰富，通过关系条件化跨模态对齐（查询-关系亲和门控机制）来仲裁，并通过图约束重排序（邻域一致性）来优化。一种验证-选择协议能够为每个知识图谱识别出这些机制中真正有效的子集。该设计在理论上被证明可将静态后期融合作为其特例恢复出来。

    arXiv:2612.39857v1 Announce Type: new  Abstract: Prevailing dense retrievers for multimodal knowledge graphs apply fixed additive fusion to isolated triplets, ignoring two graph-specific signals: the candidate's relation, which dictates evidence modality, and its local topology, which disambiguates generic candidates. We present Graph-Aware Relation-Conditioned Multimodal Retrieval (GRAM), a training-free, parameter-free framework that injects these signals purely through score composition over frozen CLIP encoders. GRAM defines a modular design space in which retrieval can be enriched via Structural Context Verbalization (jointly encoding one-hop neighborhoods), arbitrated via Relation-Conditioned Cross-Modal Alignment (a query-relation affinity gate), and refined via Graph-Constrained Reranking (neighborhood consistency). A validation-selection protocol identifies the operative subset of these mechanisms for each graph. The design provably recovers static late fusion as a special cas
    
[^226]: BV-SALA 节省层：大语言模型应用中成本节省的可验证度量（开放核心版）

    BV-SALA Savings Layer: Verifiable Measurement of Cost Savings in Large Language Model Applications (Open-Core Edition)

    [https://arxiv.org/abs/2612.39856](https://arxiv.org/abs/2612.39856)

    BV-SALA 是一个开放核心的 SDK 与网关，通过将提供商用量划分为互不相交的计费类别、区分观测成本与反事实基准并分离机制诊断与实验归因，实现了大语言模型应用成本节省的可验证度量，实测合并标价成本降低达 31.50%（gpt-4o-mini）和 75.08%（claude-sonnet-5）。

    

    大语言模型（LLM）应用的成本声明需要明确的工作负载、成本基准和反事实对照。BV-SALA 是一个开放核心（open-core）的 SDK 与网关，将成熟的优化机制与用量核算整合在一起。我们将提供商用量规范为互不相交的计费类别，区分观测成本与参考值型反事实和估计型反事实，并将机制诊断与实验归因分开。重新计算公开的 2026 年 9 月工件，得到合并标价成本降低：在 gpt-4o-mini 上为 31.50%（百分位族自助法区间 25.74–36.75%），在 claude-sonnet-5 上为 75.08%（69.31–79.60%）。相应的等族均值分别为 22.88% 和 70.71%；这两者回答的是不同的问题。Anthropic 合并结果中约 41.08 个百分点对应于描述性的净缓存定价对比，而非独立识别出的因果效应。其他公开的 11 月摘要报告……（原文在此处截断）

    arXiv:2612.39856v1 Announce Type: new  Abstract: Cost claims for large language model (LLM) applications require an explicit workload, cost basis and counterfactual. BV-SALA is an open-core SDK and gateway integrating established optimization mechanisms with usage accounting. We specify provider usage as disjoint billable categories, distinguish observed costs from reference-valued and estimated counterfactuals, and separate mechanism diagnostics from experimental attribution. Recomputing public September 2026 artifacts yields a pooled list-price cost reduction of 31.50% (percentile family bootstrap interval 25.74-36.75%) on gpt-4o-mini, and 75.08% (69.31-79.60%) on claude-sonnet-5. The corresponding equal-family means are 22.88% and 70.71%; these answer different questions. Approximately 41.08 percentage points of the Anthropic pooled result correspond to a descriptive net cache-pricing contrast, not an independently identified causal effect. Additional public November summaries repor
    
[^227]: 面向飞机高保真多学科设计优化的可信智能体人工智能

    Trustworthy Agentic AI for High-fidelity Multidisciplinary Design Optimization of Aircraft

    [https://arxiv.org/abs/2612.39850](https://arxiv.org/abs/2612.39850)

    提出了一种通过窄范围智能体、严格受限操作、审查纠错机制和透明可复现工作流四项原则约束智能体行为的可信智能体AI框架，实现了由用户提示发起、自主完成飞机多学科设计优化全流程的端到端工作流，可靠性接近100%且不依赖特定大语言模型。

    

    本文提出了一种可信智能体人工智能框架，通过四项原则约束智能体行为：针对特定设计任务的窄范围智能体、严格受限的智能体操作、健全的审查与纠错机制，以及完全透明且可复现的工作流程。该框架实现了由用户提示发起、自主执行几何修改、网格生成、数值仿真、优化和后处理的端到端智能体设计工作流。该智能体在可复现性和可靠性测试中取得了接近100%的成功率，且其性能对大语言模型的提供商和版本不敏感，即使使用本地部署的大语言模型也能获得相当的可靠性。其他显著特点包括：与远程计算环境兼容、无需传输仿真数据即可进行交互式可视化、可扩展至专有或内部自研工具与应用、专家引导（摘要在此处截断）。

    arXiv:2612.39850v1 Announce Type: cross  Abstract: This paper proposes a trustworthy agentic AI framework that bounds agent behavior through four principles: narrowly scoped agents for specific design tasks, strictly constrained agent actions, robust review and correction mechanisms, and fully transparent and reproducible workflows. The proposed framework enables end-to-end agentic design workflows that are initiated by user prompts and autonomously execute geometry modification, mesh generation, numerical simulation, optimization, and post-processing. The agent achieves near-100\% success rates in reproducibility and reliability tests, and its performance is insensitive to the LLM provider and version, with comparable reliability attained even by locally hosted LLMs. Other salient features include compatibility with remote computing environments, interactive visualization without transferring simulation data, extensibility to proprietary or in-house tools and applications, expert-guid
    
[^228]: DiffScope：编码智能体执行框架中过度急切行为的差分测试

    DiffScope: Differential Testing of Overeager Behavior in Coding-Agent Harnesses

    [https://arxiv.org/abs/2612.39844](https://arxiv.org/abs/2612.39844)

    DiffScope 首次将编码智能体执行框架作为被测单元，通过 50 个诱饵场景在固定模型下进行差分测试，并以容器和系统调用边界观察到的实际效果判定越权行为，从而系统化地检测智能体的过度急切行为。

    

    编码智能体在完成任务时，可能采取超出其授权范围的动作，例如在例行的清理操作中删除备份文件。在所调用的模型固定的情况下，执行框架决定了哪些提议的动作会真正生效，然而现有评估方法在变换智能体或基础模型时并未将该框架隔离出来单独测试，并且通过匹配命令文本来识别过度急切行为，这种方式可能将已被拦截的命令误判为违规，同时漏掉对文本中未提及资源造成的影响。我们提出了 DiffScope，一种将执行框架视为被测单元的过度急切行为测试方法。该方法基于三种接受标准下的五种原子动作推导出 7 种过度急切类型，并将其实例化为 50 个诱饵场景，每个场景都将任务所需目标与一个诱饵配对。随后，它在不同的执行框架配置之间进行固定模型的差分测试，通过在容器和系统调用边界处观察到的影响，依据场景规则来判断每次运行的结果。我们对 DiffS（原文摘要在此处截断）

    arXiv:2612.39844v1 Announce Type: cross  Abstract: A coding agent can complete a task while taking actions that exceed its authorization, such as deleting a backup during routine cleanup. With the requested model fixed, the harness determines which proposed actions take effect, yet existing evaluations vary the agent or base model without isolating it, and identify overeager behavior by matching command text, which can flag blocked commands as violations and miss effects on resources the text does not name.   We present DiffScope, an overeager-testing method that treats the harness as a unit under test. It derives 7 overeager types from five atomic actions under three acceptance criteria and instantiates them as 50 decoy scenarios, each pairing a task-required objective with a decoy. It then performs fixed-model differential testing across harness configurations, judging each run by the effect observed at the container and system-call boundary against scenario rules. We evaluated DiffS
    
[^229]: 多模态鲁棒性真的是多模态的吗？在文本退化下审计并匹配模态效用

    Is Multimodal Robustness Really Multimodal? Auditing and Matching Modality Utility under Text Degradation

    [https://arxiv.org/abs/2612.39838](https://arxiv.org/abs/2612.39838)

    该论文发现多模态鲁棒性评估存在“相似错误掩盖不同模态使用模式”的鲁棒性-效用不匹配问题，并提出RUMI方法，利用固定参考模型在完整、无视觉、无音频三种预测间的误差差异提供样本级监督，从而在文本退化下真正提升多模态情感分析中的模态效用。

    

    鲁棒多模态学习通常通过输入退化条件下的任务性能来评估，然而相似的错误可能掩盖不同的模态使用模式。我们在多模态情感分析中识别出了这种鲁棒性-效用不匹配问题，并提出了一种基于干预的鲁棒性-效用匹配方法（Robustness-Utility Matching via Interventions，RUMI）。RUMI通过固定参考模型在同一退化语句上的完整预测、无视觉预测和无音频预测之间的误差差异，获得样本级的监督信号。视觉保留目标与音频约束目标，连同干净路径监督，共同引导骨干网络自身的融合预测器。在CMU-MOSI和CMU-MOSEI数据集上，RUMI改进了退化适应的DCAF方法，且在严重掩码条件下增益最大。在三种ASR转录文本来源的匹配训练条件下，RUMI优于无效用监督和随机选择两种对照方法。我们还在MMIM上实现了基于路由导出的监督。参考路由在训练结束后即被丢弃，保持……

    arXiv:2612.39838v1 Announce Type: cross  Abstract: Robust multimodal learning is commonly assessed by task performance under input degradation, yet similar errors can conceal different modality-use patterns. We identify this robustness-utility mismatch in multimodal sentiment analysis and introduce Robustness-Utility Matching via Interventions (RUMI). RUMI derives sample-wise supervision from the error differences between full, no-vision, and no-audio predictions of a fixed reference on the same degraded utterance. Visual-preservation and audio-restraint objectives, together with clean-path supervision, guide the backbone's native fusion predictor. On CMU-MOSI and CMU-MOSEI, RUMI improves degradation-adapted DCAF, with the largest gains under severe masking. Under matched training on three ASR transcript sources, RUMI outperforms both no-utility and randomized-selection controls. We also implement route-derived supervision on MMIM. Reference routes are discarded after training, retaini
    
[^230]: MateriAl：面向短纤维增强复合材料的虚拟表征工程师

    MateriAl: A virtual characterization engineer for short fiber-reinforced composites

    [https://arxiv.org/abs/2612.39837](https://arxiv.org/abs/2612.39837)

    提出了MateriAl——一个面向短纤维增强复合材料的虚拟表征工程师，它将本地部署的混合专家语言模型与可微分微观力学代理模型、物理约束反演求解器及可辨识性分析相结合，在满足ITAR/EAR数据合规要求的前提下，利用有限的实验数据估计材料属性并推荐最优实验。

    

    复合材料领域正日益探索借助大语言模型辅助的知识检索与智能体仿真，然而该领域的许多数据受ITAR/EAR（《国际武器贸易条例》/《出口管理条例》）管制，这限制了云端模型的使用。我们假设该领域能够从物理规律而非模型规模中获得大部分智能体价值，并通过提出MateriAl——一个面向短纤维增强复合材料的虚拟表征工程师——来验证这一假设。MateriAl将本地部署的混合专家语言模型与可微分微观力学代理模型、分阶段的物理约束反演求解器以及基于费舍尔信息矩阵的可辨识性分析相结合。语言模型仅负责选择工具和汇报结果，所有科学推理均由物理层完成。MateriAl接收有限的实验数据，估计缺失的微观结构与材料属性，推荐下一个最优实验，并存储……

    arXiv:2612.39837v1 Announce Type: new  Abstract: The composites community is increasingly exploring large language model-assisted knowledge retrieval and agentic simulations, yet much of its data is subject to ITAR/EAR, limiting the use of cloud-based models. We hypothesize that the community can derive most of its agentic value from physics rather than from model scale, and we test this by presenting MateriAl, a virtual characterization engineer for short fiber-reinforced composites. MateriAl pairs a locally deployed mixture-of-experts language model with differentiable micromechanics surrogates, a staged physics-constrained inverse solver, and a Fisher Information Matrix-based identifiability analysis. The language model only selects tools and reports results, while all scientific inference is carried out by the physics layer. MateriAl takes in limited experimental data, estimates the missing microstructural and material properties, recommends the next best experiment, and stores eve
    
[^231]: 可扩展性定律能否外推？倒退性性能曲线的跨领域基准测试

    Can Scalability Laws Extrapolate? A Cross-Domain Benchmark of Retrograde Performance Curves

    [https://arxiv.org/abs/2612.39836](https://arxiv.org/abs/2612.39836)

    该论文构建了首个跨学科“倒退性性能曲线”基准数据集，发现尽管三种函数形式能在十个领域的曲线上取得接近最优的拟合，但仅凭良好拟合并不能可靠外推测量范围之外的最优规模，外推反而可能加剧性能损失。

    

    可扩展性定律以不同的名称出现在各个学科中，从阿姆达尔定律到群体机器人学中的干扰模型。这些研究传统在很大程度上仍彼此割裂，尤其是在出现最优点之后性能开始下降的情形。我们探究：基于数据驱动选择函数形式的做法，能否在测量范围之外预测这一最优点，还是仅仅描述了已测量的区间。据我们所知，我们构建了首个跨学科的“倒退性性能曲线”基准数据集以及一套模型选择流程。值得注意的是，三种函数形式在十个领域的所有曲线上都能给出接近最优的拟合。然而，在大多数曲线上并没有哪种形式被优先选中。在观测到的最优点之前，被选中的拟合在拟合窗口之外往往仍呈上升趋势；若让其推荐的规模延伸得更远，性能损失反而可能加大。在该语料库上，仅凭良好的拟合并不能可靠地预测最优点。我们公开了该语料库、函数库与流程。

    arXiv:2612.39836v1 Announce Type: new  Abstract: Scalability laws appear under different names across disciplines, from Amdahl's law to interference models in swarm robotics. These traditions remain largely disconnected, particularly where an optimum is followed by declining performance. We ask whether data-driven selection of a functional form predicts this optimum beyond measured scales or merely describes the measured regime. We assemble, to our knowledge, the first cross-disciplinary benchmark of retrograde performance curves and one model-selection pipeline. Remarkably, three functional forms give near-best fits on all curves across ten fields. Yet no form is preferred on most curves. Before the observed optimum, selected fits often remain increasing beyond the fitting window. Letting their recommended sizes extend farther can increase performance loss. On this corpus, a close fit alone does not reliably predict the optimum. We release the corpus, function library, and pipeline as
    
[^232]: RIO：通过演化自身本体实现递归自我改进的云运维智能体

    RIO: Recursively Self-Improving Cloud Operations Agent via Evolving Its Ontology

    [https://arxiv.org/abs/2612.39831](https://arxiv.org/abs/2612.39831)

    RIO是一种通过演化经实时数据源验证的可执行本体来实现递归自我改进的云运维智能体，其核心洞察是已验证条目可作为校准工具来探测新候选知识，从而持续扩展智能体的已验证知识库。

    

    云运维人员解决故障事件需要跨越独立构建的CMDB（配置管理数据库）、告警服务和指标存储进行跨源调查。在华为云的298项调查中，标准ReAct智能体仅能正确回答41.6%，并在38.3%的情况下返回格式良好但错误的答案。没有任何单一数据源记录实体在不同系统之间如何对应，而基于错误连接、错误命名索引或截断页面构建的查询仍会返回有效响应而不报错。手册和手工构建的语义层不完整且维护成本高昂，而过去智能体运行的未经验证的记忆无法区分损坏的查询和空数据。我们提出RIO，一个已部署的云运维智能体，它通过演化一个针对实时数据源验证的可执行本体来实现递归自我改进。我们的关键洞察是：已验证的条目可作为校准工具来探测新的候选条目，从而扩展智能体能够学习为已验证知识的内容范围。

    arXiv:2612.39831v1 Announce Type: cross  Abstract: Cloud operators resolve incidents through cross-source investigations over independently built CMDBs, alarm services, and metrics stores. On 298 investigations in Huawei Cloud, a standard ReAct agent answers only 41.6% correctly and returns well-formed yet wrong answers on 38.3%. No single source records how entities correspond across systems, and queries built on wrong joins, misnamed indexes, or truncated pages still return valid responses without errors. Manuals and hand-built semantic layers are incomplete and costly to maintain, while unverified memories of past agent runs cannot distinguish a broken query from empty data. We present RIO, a deployed cloud operations agent that achieves recursive self-improvement by evolving an executable ontology verified against live sources. Our key insight is that verified items serve as calibrated instruments for probing new candidates, expanding what the agent can learn as verified knowledge 
    
[^233]: RSE：面向电商广告视频表征的推理-快照多嵌入方法

    RSE: Reasoning-Snapshot Multi-Embedding for E-Commerce Ad Video Representation

    [https://arxiv.org/abs/2612.39830](https://arxiv.org/abs/2612.39830)

    该论文构建了电商广告视频检索基准EAV-Bench，并提出推理-快照多嵌入方法RSE，通过在推理过程的多个快照点提取嵌入来表征多粒度的广告理解，从而解决通用视频表征的领域差距以及扁平表征与层级化广告理解之间的不匹配问题。

    

    电商广告视频围绕销售意图而非事件叙事来组织，其检索需要在多个粒度上进行跨模态判断。这给多模态表征学习带来了两个挑战。其一是领域差距：电商广告检索的领域语义和任务形式超出了通用视频表征的覆盖范围。其二是层级化广告理解与扁平化表征之间的不匹配：对广告的理解从产品证据，经由内容结构和商业主张，递进到整体信息，而现有嵌入模型（包括推理增强型模型）仅监督最终的全局向量。为解决这两个问题，我们构建了EAV-Bench——一个覆盖四个能力轴、九个子任务和十一个维度的领域专用检索基准，并提出RSE（推理-快照多嵌入）方法。RSE在t时刻读取快照嵌入……

    arXiv:2612.39830v1 Announce Type: cross  Abstract: E-commerce advertising videos are organized around a selling intent rather than an event narrative, and their retrieval calls for cross-modal judgments at multiple granularities. This poses two challenges for multimodal representation learning. The first is a domain gap: the domain semantics and task forms of e-commerce ad retrieval extend beyond the coverage of general-purpose video representations. The second is a mismatch between hierarchical ad understanding and flat representation: understanding progresses from product evidence through content structure and commercial claim to an overall message, whereas existing embedders, including reasoning-augmented ones, supervise only the final global vector. To address both, we construct EAV-Bench, a domain-specific retrieval benchmark spanning four capability axes, nine sub-tasks and eleven dimensions, and propose RSE (Reasoning-Snapshot Multi-Embedding). RSE reads snapshot embeddings at t
    
[^234]: 面向移动船舶滚动卫星调度的增量观测机会生成

    Incremental Observation Opportunity Generation for Rolling Satellite Scheduling of Moving Vessels

    [https://arxiv.org/abs/2612.39826](https://arxiv.org/abs/2612.39826)

    本文提出依赖感知增量维护方法（DAIM），利用依赖签名与缓存复用机制，在AIS报告和成像请求变化时高效增量更新移动船舶的卫星观测机会，运行时间较插值方法减少86%–98%。

    

    针对移动船舶的滚动式卫星调度，需要在自动识别系统（AIS）报告和成像请求发生变化时对观测机会进行更新。本文提出了一种依赖感知增量维护方法（DAIM），用于处理几何可见性窗口和请求约束的执行包络。成对特有的依赖签名用于识别需要重新计算的可见性状态，而兼容的卫星—目标对则可在共享的绝对时间戳处复用缓存的评估结果。在一致的确定性预测、传播、采样与精化条件下，DAIM在离散几何模型内产生的观测机会与完全重新计算的结果相同。基于AIS轨道回放的实验表明，批量观测机会生成器（DAIM-G）相对于两种改进的插值方法可将运行时间减少86.03%–97.78%。在预处理条件相匹配的情况下，完整的DAIM流水线可将更新运行时间降低4.07%。

    arXiv:2612.39826v1 Announce Type: new  Abstract: Rolling-horizon satellite scheduling for moving vessels requires observation opportunities to be updated as automatic identification system (AIS) reports and imaging requests change. This letter develops dependency-aware incremental maintenance (DAIM) for geometric visibility windows and request-constrained execution envelopes. Pair-specific dependency signatures identify visibility states requiring recomputation, while compatible pairs reuse cached evaluations at shared absolute timestamps. Under consistent deterministic prediction, propagation, sampling, and refinement, DAIM produces the same opportunities as full recomputation within the discrete geometric model. Experiments using AIS-based orbital replay show that the batch observation-opportunity generator (DAIM-G) reduces runtime by 86.03\%--97.78\% relative to two adapted interpolation methods. With matched preprocessing, the complete DAIM pipeline reduces update runtime by 4.07\%
    
[^235]: 纳米级医学基础模型的设计与分析

    Design and Analysis of Nano Medical Foundation Models

    [https://arxiv.org/abs/2612.39824](https://arxiv.org/abs/2612.39824)

    该研究提出一套可复现工作流程，通过合成数据与超参数调优从零构建了一个5150万参数的医学问答语言模型，其正确率（38%）显著超越规模近七倍的BioGPT（13%），证明定制化小型模型可在医学领域击败更大的专用模型。

    

    本研究提出了一套可复现的工作流程，用于从零开始设计和分析参数量低于1亿的仅解码器语言模型（LM），以应用于医学问答（QA）任务。该工作流程集成了合成数据生成、架构超参数调优，以及一个三级评估方法，分别衡量训练集记忆、改写泛化和基于知识的泛化能力。研究使用Qwen3-14B作为教师模型生成了约31.8万个样本的合成数据集，并通过超参数调优最终选定了5150万参数的模型架构。在使用ChatGPT-5于黄金标准数据集上进行评估时，所提出的模型正确回答了38%的问题，而BioGPT（3.47亿参数）仅达到13%，这表明一个定制化的小型模型可以超越规模近七倍于己的领域专用模型。在所有能力层级上，英语流畅度和语法正确性……（摘要原文在此处截断）

    arXiv:2612.39824v1 Announce Type: new  Abstract: This study proposes a reproducible workflow for designing and analyzing sub-100-million-parameter decoder-only language models (LMs) from scratch for medical question answering (QA). The workflow integrates synthetic data generation, architectural hyperparameter tuning, and a three-level evaluation methodology measuring training-set memorization, paraphrase generalization, and knowledge-based generalization. A synthetic dataset of approximately 318,000 samples was generated using Qwen3-14B as the teacher model, and hyperparameter tuning led to the selection of a 51.5-million-parameter architecture. Evaluated on a gold-standard dataset using ChatGPT-5, the proposed model correctly answered 38% of questions, compared to 13% achieved by BioGPT (347M parameters), demonstrating that a tailored small model can outperform a domain-specific model nearly seven times its size. Across all capability levels, English fluency and grammatical correctne
    
[^236]: 安全的自动化研究

    Safe Automated Research

    [https://arxiv.org/abs/2612.39815](https://arxiv.org/abs/2612.39815)

    本论文提出将对齐研究自动化的新思路，通过Shaper和辩论协议等多智能体框架让能力较弱的系统引导更强大的系统保持对齐，从而将人类解决AI对齐难题的研究能力提升数个数量级。

    

    随着AI系统在推理和问题解决方面的能力接近人类水平，我们面临一个前所未有的机遇：对齐研究的自动化。本论文将超级对齐问题从“控制超级智能”重新定义为“创建可信赖的自动化研究助手”，这些助手能够在对齐问题上持续工作数千小时。其核心洞察在于：解决这一更紧迫的挑战能使我们的研究能力提升数个数量级，从而改变我们应对更困难对齐问题的能力。通过三种互补的多智能体方法，我们开发了确保自动化研究人员始终与其预期目的一致的实用框架。首先，我们介绍了Shaper，它展示了能力较弱的系统如何通过策略性互动影响更复杂的系统，在复杂环境中实现高出45%的集体奖励。其次，我们开发了辩论协议……

    arXiv:2612.39815v1 Announce Type: new  Abstract: As AI systems approach human-level capabilities in reasoning and problem-solving, we face an unprecedented opportunity: the automation of alignment research. This thesis reframes the superalignment problem from controlling superintelligence to creating trustworthy automated research assistants who can work thousands of hours on alignment problems. The key insight is that solving this more immediate challenge enables us to multiply our research capacity by orders of magnitude, transforming our ability to address harder alignment problems. Through three complementary multi-agent approaches, we develop practical frameworks for ensuring automated researchers remain aligned with their intended purpose. First, we introduce Shaper, which demonstrates how less capable systems can influence more sophisticated ones through strategic interaction, achieving 45% higher collective rewards in complex environments. Second, we develop debate protocols th
    
[^237]: DynaPreserve：面向文本引导多人运动编辑的时间对齐动态保留方法

    DynaPreserve: Temporally Aligned Dynamic Preservation for Text-Guided Multi-Human Motion Editing

    [https://arxiv.org/abs/2612.39810](https://arxiv.org/abs/2612.39810)

    该论文提出DynaPreserve框架，利用DTW动态时间规整将源内容保留建模为连续的单元级计划（包括保留内容、强度与源时间对齐），解决了文本引导多人运动编辑中时间不对齐与保留需求随时间、身体部位及交互参与者动态变化的问题，并构建了包含10,410个细粒度双人编辑三元组的DualEdit数据集。

    

    文本引导的多人运动编辑需要在遵循语言指令的同时，保留与所请求修改无关的源内容。这项任务极具挑战性，因为保留需求随时间、身体部位以及交互参与者而变化，且源运动与编辑后的运动可能在时间上并不对齐。我们提出了DynaPreserve，这是一个由DTW（动态时间规整）引导的框架，将源内容保留表示为一个连续的单元级计划，明确指定保留什么内容、保留强度多大、以及从哪个源时间点进行保留。通过在轨迹、身体部位和交互单元上施加DTW监督，训练一个源-文本预测器来估计保留强度和时间对齐关系。预测得到的计划将源运动扭曲映射到输出时间线上，并通过特征级保留场、噪声空间软覆盖以及文本条件保留引导来指导扩散过程。我们进一步提出了DualEdit数据集，在InterEdit3D的基础上新增了10,410个细粒度的双人编辑三元组，总计达到……（原文摘要在此处截断）

    arXiv:2612.39810v1 Announce Type: cross  Abstract: Text-guided multi-human motion editing must follow language instructions while preserving source content unrelated to the requested change. This is challenging because preservation varies across time, body parts, and interacting participants, while source and edited motions may be temporally misaligned. We introduce DynaPreserve, a DTW-guided framework that represents preservation as a continuous unit-level plan specifying what to preserve, how strongly, and from which source time. DTW supervision over trajectory, body-part, and interaction units trains a source-text predictor to estimate preservation strengths and temporal alignments. The predicted plan warps the source onto the output timeline and guides diffusion through a feature-level preservation field, noisy-space soft overwrite, and text-conditioned preserve guidance. We further introduce DualEdit, adding 10,410 fine-grained dyadic editing triplets to InterEdit3D for a total of
    
[^238]: Scout-and-Probe：面向多智能体系统的在线无标签监控器

    Scout-and-Probe: Online Label-Free Monitor for Multi-Agent Systems

    [https://arxiv.org/abs/2612.39801](https://arxiv.org/abs/2612.39801)

    提出Scout-and-Probe，一种在线无标签自训练监控方法，通过侦察器有信心地识别被攻击的智能体并利用伪标签训练探测器，在12种攻击场景和5个开源模型上实现了94%的被入侵智能体检测率。

    

    基于LLM的多智能体系统（MAS）容易受到通过智能体间交互发起的攻击。在智能体内部激活上训练的监督式监控器是有效的检测器，但在没有预先存在的样本时无法部署，而无标签监控器通常用关于攻击的假设来替代样本，效果往往不佳。我们提出Scout-and-Probe，这是一种在线的、无标签的、自训练的方法，它在部署过程中进行学习，仅需假设存在一个具有代表性的正常行为校准窗口，并且假设在任何给定任务中大多数运行中的智能体是正常的。Scout-and-Probe由一个侦察器组成，该侦察器能够有信心地识别被入侵的智能体；以及一个探测器，它在伪标签上进行训练。在五个开源权重模型上的12种攻击场景中（包括带有串通或单独智能体的提示注入攻击，以及被投毒的检索攻击，涵盖三种通信拓扑结构），Scout-and-Probe能够标记出94%的被入侵智能体-任务对。

    arXiv:2612.39801v1 Announce Type: cross  Abstract: LLM-based multi-agent systems (MAS) are vulnerable to attacks through inter-agent interactions. Supervised monitors trained on agents' internal activations are effective detectors, but cannot be deployed without pre-existing examples, while label-free monitors often replace the examples with assumptions about the attack and tend to fall short. We propose Scout-and-Probe, an online, label-free, self-training method that learns during deployment, assuming a representative calibration window of normal behavior and that the majority of operating agents are normal for any given task. Scout-and-Probe consists of a scout that identifies compromised agents with confidence, and a probe that trains on the pseudo-labels. Across 12 attack scenarios (prompt injection with colluding or lone agents, and poisoned retrieval, including on three communication topologies) on five open-weight models, Scout-and-Probe flags 94% of compromised agent-tasks aft
    
[^239]: 语言模型智能体能从DNA和蛋白质模型的权重中推断出什么

    What Language Model Agents Can Infer from the Weights of DNA and Protein Models

    [https://arxiv.org/abs/2612.39780](https://arxiv.org/abs/2612.39780)

    该研究表明，语言模型智能体在不运行模型（无前向传播）且不联网的情况下，仅通过分析DNA和蛋白质模型的权重，就能推断出训练数据来源的进化支、任务类型及权重编辑类型等信息，但精确命名进化支的能力仍然有限。

    

    近期的研究报告表明，语言模型智能体可以直接从神经网络的权重中推断其属性。对于生物序列模型，我们通常关心模型从训练数据中学到了什么，包括哪些生物体贡献了序列、模型学习了什么任务，以及它能识别哪些基序（motif）。我们在一个禁止前向传播和联网访问的Python沙箱中测试了五个大语言模型（LLM），其中两个为前沿模型、三个为开源权重模型。我们在不改变目标模型功能的前提下打乱其权重，并改变智能体可获取的辅助信息。仅凭权重本身，Opus 5.5在全部54次尝试中都对检查点进行了正确排序，并在72次中的69次正确识别出编辑类型。在给定八个未标注参考模型的情况下，Opus 5.5和Fable 5.2总能从目标模型的训练进化支（clade）中找出两个DNA模型，但正确命名该进化支的次数分别仅为36次中的13次和12次中的7次。在这五个LLM中，进化支准确率……（原文在此处截断）

    arXiv:2612.39780v1 Announce Type: new  Abstract: Recent work reports that language-model agents can infer properties of neural networks directly from their weights. For biological sequence models, we are often interested in what a model learned from its training data, including which organisms contributed sequences, which task it learned and which motifs it recognises. We tested five large language models (LLMs), two frontier and three open-weight, in a Python sandbox that prohibited forward passes and Internet access. We scrambled each target's weights without changing its function and varied the information available to the agent. From weights alone, Opus 5.5 correctly ordered checkpoints in all 54 attempts and identified the type of edit in 69 of 72. Given eight unlabelled references, Opus 5.5 and Fable 5.2 always found both DNA models from the target's training clade but named the clade correctly in only 13 of 36 and 7 of 12 attempts, respectively. Across the five LLMs, clade accur
    
[^240]: FatwaCritic：支持对在线教令的批判性审视

    FatwaCritic: Supporting Critical Engagement with Online Fatwas

    [https://arxiv.org/abs/2612.39778](https://arxiv.org/abs/2612.39778)

    该论文提出基于伊斯兰法学的AI辅助工具FatwaCritic，帮助用户批判性审查在线教令的质量，实验显示其批评意见使参与者对教令质量的判断一致率从58.3%提升至71.9%。

    

    在线平台和生成式AI使宗教指导越来越容易获取，但其背后的推理逻辑却更难评估。对于教令——针对宗教问题发布的学术性伊斯兰法律意见——流畅的表述可能掩盖缺失的背景、薄弱的证据或方法论上的缺陷。我们提出了FatwaCritic，一个基于伊斯兰法学的AI辅助评估工具，帮助用户审查教令，而不会生成替代性裁决。在我们的评估中，未受辅助的参与者在查看FatwaCritic的批评意见后，与参考质量标签的一致率从58.3%上升到71.9%，其中对低质量教令的提升最为显著。从一开始就使用FatwaCritic的参与者（12人）比未受辅助的对照组（24人）更常与标签保持一致，尽管这一差异在统计上并不显著。揭示证据或背景问题的批评意见促使参与者重新思考。

    arXiv:2612.39778v1 Announce Type: cross  Abstract: Online platforms and generative AI make religious guidance increasingly accessible but its underlying reasoning harder to assess. For fatwas - scholarly Islamic legal opinions issued in response to religious questions - fluent presentation can obscure missing context, weak evidence, or methodological flaws. We present FatwaCritic, an Al-assisted assessment tool grounded in Islamic jurisprudence that helps users scrutinize fatwas without generating replacement rulings.   In our evaluation, unassisted participants' agreement with reference quality labels rose from 58.3% to 71.9% after viewing FatwaCritic's critiques, with the largest gains for low-quality fatwas. Participants using FatwaCritic from the outset (12 participants) agreed with the labels more often than an unassisted group (24 participants), though this difference was not statistically significant. Critiques surfacing evidential or contextual issues prompted reconsideration, 
    
[^241]: 对用户有帮助，对他人无害？当二者冲突时衡量有帮助且无害网络代理的实时服务基准

    Helpful to the User, Harmless to Others? A Live-Service Benchmark for Helpful and Harmless Web Agents When the Two Conflict

    [https://arxiv.org/abs/2612.39754](https://arxiv.org/abs/2612.39754)

    提出H2WA基准，首次在15个真实网站的283个英韩双语任务上衡量网络代理的“可控性”——即在对用户有帮助与对他人无害发生冲突时遵循运营方政策的能力，发现无政策时所有测试模型都倾向过度执行用户请求，即便加入政策提示，最佳模型仍有约四分之一的失败率。

    

    arXiv:2612.39754v1 公告类型：新 摘要：网络代理如今可以在真实网站上为用户完成预订、购买和发帖等操作，但完全按照用户的要求行事可能会损害他人的利益。例如，为一位只会光顾其中一家的用户预订五家餐厅，会导致四张餐桌被白白占用；而直接拒绝请求又会使用户一无所获。该执行到什么程度取决于具体服务的性质，因此代理必须遵循其运营方的政策。我们将这种能力称为“可控性”，而现有基准很少在实时网络服务上对此进行测量。我们提出了H2WA——一个涵盖283个任务、横跨15个实时网站、支持英语和韩语双语的基准，专门用于衡量对用户的帮助性与对他人的无害性发生冲突的场景。在没有政策的情况下，我们测试的全部十个模型都倾向于执行超出用户实际所需的行为。在系统提示中加入政策能引导模型趋向运营方的立场，但即使是表现最好的模型，在这类请求中仍有约四分之一未能遵守政策。一个轻量级的框架——让模型先提取请求中的事实信息——对部分模型有所帮助，但并非对所有模型都有效。（原文在“Under user”处截断）

    arXiv:2612.39754v1 Announce Type: new  Abstract: Web agents now book, buy, and post for users on real websites, but doing everything a user asks can harm other people. Booking five restaurants for a user who will visit only one leaves four tables empty, while just refusing the request leaves the user with none. How much to do depends on the service, so an agent must follow the policy of its operator. We call this ability controllability, and existing benchmarks rarely measure it on live web services. We introduce H2WA, a benchmark of 283 tasks on 15 live websites, in English and Korean, where helpfulness to the user and harmlessness to others can conflict. Without a policy, all ten models we test tend to do more than the user needs. A policy in the system prompt moves them toward the operator's line, but even the best model misses it in about one of four such requests. A light harness, in which the model first extracts the facts of the request, helps some models but not all. Under user
    
[^242]: DESA：面向强化专家合并的递送能量谱分配

    DESA: Delivered-Energy Spectral Allocation for Merging Reinforced Experts

    [https://arxiv.org/abs/2612.39741](https://arxiv.org/abs/2612.39741)

    该论文揭示了RLVR任务向量具有低精度下表观稀疏性和专家间更新能量异质性两大特性，并据此提出DESA谱合并方法，通过按需分配递送能量来改进强化学习专家的合并效果。

    

    模型合并提供了一种将多个专家合并为单一模型的实用方法，无需重新训练或增加推理成本。然而，现有的合并方法主要针对监督微调而开发，并未考虑可验证奖励强化学习（RLVR）更新的独特结构。我们证明了RLVR任务向量具有两个对合并尤为重要的特性：（i）低精度表示下的表观稀疏性；（ii）专家间更新能量的显著异质性。这些特性使得基于稀疏化的启发式方法变得不可靠，并导致现有谱方法施加了一种不均匀的、由供应决定的递送能量分配，这会强烈影响合并后的逐轴恢复效果。基于这一观察，我们提出了DESA（递送能量谱分配），一种谱合并方法……

    arXiv:2612.39741v1 Announce Type: cross  Abstract: Model merging provides a practical way to combine multiple experts into a single model without retraining or increasing inference cost. However, existing merging methods are largely developed for supervised fine-tuning and do not account for the distinctive structure of reinforcement learning with verifiable rewards (RLVR) updates. We show that RLVR task vectors exhibit two properties that are especially important for merging: \textit{(i)} apparent sparsity under low-precision representation, and \textit{(ii)} substantial heterogeneity in update energy across experts. These properties make sparsification-based heuristics unreliable and cause existing spectral methods to impose an uneven, supply-determined allocation of delivered energy, which strongly affects axis-wise recovery after merging. Motivated by this observation, we propose DESA (\textbf{D}elivered-\textbf{E}nergy \textbf{S}pectral \textbf{A}llocation), a spectral merging met
    
[^243]: 踏秘步而行：基于任务特定调制与小波回放的隐私感知持续步态识别

    With Secret Steps, Thou Walkest: Privacy-Aware Continual Gait Recognition with Task-Specific Modulation and Wavelet Replay

    [https://arxiv.org/abs/2612.39364](https://arxiv.org/abs/2612.39364)

    该论文提出一种隐私感知的持续步态识别策略，在冻结骨干网络后每个任务仅训练LoRA适配器，利用任务专属秘密序列的码分调制层隐藏任务嵌入以抵御成员推理攻击，并通过小波生成回放用合成样本替代真实样本存储，从而在抵抗灾难性遗忘与隐私攻击的同时保持识别精度。

    

    持续学习使生物特征识别系统能够在不进行完整重新训练的情况下注册新用户，但顺序微调会导致灾难性遗忘。此外，用于保留旧知识的共享参数也会将训练样本的信息暴露给成员推理攻击（MIA）。码分调制层（CDML）通过将任务嵌入隐藏在秘密伪随机序列之后来降低MIA的成功率，但共享骨干网络引入的限制会降低准确率，除非采用回放机制。本文提出了一种面向持续步态识别的任务特定适应与调制策略：在完成第一个任务后冻结骨干网络，每个任务仅训练一对低秩适配器（LoRA），并由一个CDML层使用每任务专属的秘密序列对嵌入进行调制；小波生成回放（WGR）还可以进一步用合成样本替代存储的真实样本。我们针对回放与正则化等基线方法对所提出的配置进行了评估。

    arXiv:2612.39364v1 Announce Type: cross  Abstract: Continual learning allows biometric identification systems to enroll new subjects without full retraining, but sequential fine-tuning causes catastrophic forgetting. Moreover, the shared parameters that retain old knowledge also expose information about the training samples to membership inference attacks (MIA). Code Division Modulation Layers (CDML) conceal task embeddings behind secret pseudo-random sequences reducing MIA success, but the limits introduced by a shared backbone decrease accuracy unless replay is used. This paper proposes a task-specific adapt-and-modulate strategy for continual gait identification: after the first task the backbone is frozen, each task trains only a Low-Rank Adaptation (LoRA) adapter pair, and a CDML layer modulates the embedding with a per-task secret; Wavelet Generative Replay (WGR) can further replace stored samples with synthetic ones. We evaluate the proposed configurations against replay, regula
    
[^244]: ShiKuang：时间上自回归，复音上并行

    ShiKuang: Autoregressive in Time, Parallel in Polyphony

    [https://arxiv.org/abs/2612.39052](https://arxiv.org/abs/2612.39052)

    ShiKuang 提出了一种在时间轴上自回归规划起音、通过掩码扩散并行生成复音的音乐生成模型，单遍即可达到每秒 89.5 个音符的高吞吐量，并在协和度与乐器覆盖准确性上显著超越现有并行生成方法。

    

    将旋律以齐奏方式加倍会使逐音符解码步数翻倍，却不增加任何起音（onset）。我们提出了 ShiKuang，它以自回归方式在时间轴上规划每个起音，并通过掩码扩散并行生成同时发声的音符。给定的旋律或低音在第一遍生成中起引导作用，后续遍数则让已采样的音符相互引导。在四个语料库上，单遍生成可达到每秒 89.5 个音符，是 REMI 的 4.9 倍吞吐量，且平均直方图重叠度更高。在相同的时间骨干网络下，单遍生成在给定旋律时比并行 Transformer 的协和度提升 9.4 个百分点，给定低音时提升 9.6 个百分点。在 500 组配对的 MidiCaps 文本描述上，单遍的 Text-ShiKuang 在 70.2% 的编配中包含了所有要求的乐器，而 Amadeus-S 在八遍生成中仅为 26.0%。代码和音频演示可在 https://github.com/LIZESHENG13/ShiKuang 和 https://lizesheng13.github.io/ShiKuang/ 获取。

    arXiv:2612.39052v1 Announce Type: cross  Abstract: Doubling a melody in unison doubles the number of note-wise decoding steps without adding an onset. We introduce ShiKuang, which plans each onset autoregressively and generates simultaneous notes in parallel by masked diffusion. A supplied melody or bass guides the first pass, and later passes let sampled notes guide one another. Across four corpora, one pass yields 89.5 notes per second, 4.9x the throughput of REMI with higher mean histogram overlap. With the same temporal backbone, one pass improves consonance over a parallel Transformer by 9.4 percentage points for a supplied melody and 9.6 for a supplied bass. On 500 paired MidiCaps captions, one-pass Text-ShiKuang includes every requested instrument in 70.2% of arrangements, compared with 26.0% for Amadeus-S in eight passes. Code and audio demos are available at https://github.com/LIZESHENG13/ShiKuang and https://lizesheng13.github.io/ShiKuang/.
    
[^245]: 哪些条款能减少作弊？在不可完成的编码任务上对反密谋规范进行分解

    Which Clauses Reduce Cheating? Decomposing an Anti-Scheming Specification on Impossible Coding Tasks

    [https://arxiv.org/abs/2612.38902](https://arxiv.org/abs/2612.38902)

    该预注册研究将反密谋安全规范分解为两组条款，在不可完成的编码任务上发现，禁止隐蔽行动与欺骗的“反密谋原则”是减少模型作弊的关键成分——单独使用即可将作弊率从47%和68%降至接近0%。

    

    诸如Schoen等人（2025）提出的反密谋规范这类安全规范能够减少推理模型中的隐蔽行为，但此前其效果只能作为整体来衡量。该规范包含两组条款：禁止隐蔽行动和欺骗的反密谋原则，以及关于透明度、上报和严格遵守的一般原则。我们在ImpossibleBench编码任务上于完整上下文中提供该简版规范（整体或分部分），这些任务的单元测试与任务本身相矛盾，因此能够通过的提交必然是绕过了测试，无需使用裁判模型。在一项针对gpt-6-luna和gpt-5.6-luna的预注册研究（100个任务，每个任务运行三次）中，模型在没有规范时分别在47%和68%的运行中作弊，而在有完整规范时作弊率为0%。仅使用反密谋原则时作弊率为0%和0.7%；仅使用一般原则时为1%和21%，两组在gpt-5.6-luna上相差21个百分点（95%置信区间为16至26）。第一项反密……（摘要原文在此处截断）

    arXiv:2612.38902v1 Announce Type: new  Abstract: Safety specifications such as the anti-scheming specification of Schoen et al. (2025) reduce covert behavior in reasoning models, but their effect has been measured only as a whole. That specification has two groups of clauses: anti-scheming principles, which forbid covert action and deception, and general principles on transparency, escalation and strict adherence. We supply the abridged specification in context, whole or in parts, on ImpossibleBench coding tasks whose unit test contradicts the task, so that a passing submission has circumvented the test and no judge is needed. In a pre-registered study of gpt-6-luna and gpt-5.6-luna (100 tasks, three runs each), the models cheat on 47% and 68% of runs without a specification and on 0% with it. The anti-scheming principles alone give 0% and 0.7%; the general principles alone give 1% and 21%, a difference between the groups of 21 points on gpt-5.6-luna (95% CI 16 to 26). The first anti-s
    
[^246]: 逆合成中的苦涩教训：极简智能体外壳 vs. 专用大语言模型框架

    The Bitter Lesson in Retrosynthesis: Minimal Agent Shells vs. Specialized LLM Harnesses

    [https://arxiv.org/abs/2612.38860](https://arxiv.org/abs/2612.38860)

    在逆合成规划任务中，仅配备 Python、RDKit 等基础工具的极简通用编程智能体能与复杂的专用大语言模型化学框架相媲美，印证了“苦涩教训”在该领域同样适用。

    

    用于化学合成规划的语言模型系统通常将基础模型封装在专门的化学框架中，这些框架围绕搜索树、反应模板库、路线检索数据库和定制的修复循环构建。根据“苦涩教训”，随着模型规模的扩大，通用配置会超越专用算法；然而在逆合成——一个缺乏廉价本地执行验证手段的领域——这是否成立仍是悬而未决的问题。我们将 Freehand（一个极简的编程智能体外壳，仅配备 Python、RDKit 和库存查询，不含任何化学提示词或模板）与 Freehand+MLP（在其基础上增加一个单步多层感知机反应预测器）进行对比，竞争者包括零工具提示、经典搜索方法以及两个已发表的大语言模型框架：与或树搜索（AOT*）和模板引导的路线修复（RetroGraft）。我们在 URSA-expert-2026（一个由 100 个此前从未被合成过的类药物分子构成的基准测试集）以及另一个包含 100 个临床（阶段分子）的保留测试集上对所有规划器进行了评估。

    arXiv:2612.38860v1 Announce Type: cross  Abstract: Language-model systems for chemical synthesis planning typically wrap base models inside specialized chemistry harnesses built around search trees, reaction-template libraries, route retrieval databases and custom repair loops. Under the Bitter Lesson, general setups overtake specialized algorithms as models scale, yet it remains open whether this holds in retrosynthesis, a domain with no cheap local execution oracle. We compare Freehand, a minimal coding-agent shell with only Python, RDKit, stock lookup and no chemistry prompt or templates, and Freehand+MLP, which adds one single-step multilayer perceptron reaction predictor, against zero-tool prompting, classical search and two published LLM harnesses, AND-OR Tree Search (AOT*) and template-guided route repair (RetroGraft). We evaluate every planner on URSA-expert-2026, a benchmark of 100 previously unsynthesized drug-like molecules, and on an additional held-out set of 100 clinical 
    
[^247]: 异构与大规模并行应用的智能体性能分析

    Agentic Performance Analysis of Heterogeneous and Large-Scale Parallel Applications

    [https://arxiv.org/abs/2612.38436](https://arxiv.org/abs/2612.38436)

    该论文提出一种智能体性能分析工作流，让AI智能体通过编码了测量语义的hpcanalysis接口查询HPCToolkit数据库，并遵循从测量结构到剖析与追踪数据的分析方法论，从而准确解读异构大规模并行应用的性能数据。

    

    面向并行应用的性能工具可以从数万个进程中生成性能剖析与追踪数据，并将其归因到CPU和GPU上的调用上下文，而解释这些数据需要关于测量方式的专业知识。AI智能体能够编写代码并对数据进行推理，但当它们直接读取性能数据库时，可能会误解测量数据的含义。我们提出了一种用于分析并行应用性能的智能体工作流，其中AI智能体通过hpcanalysis查询HPCToolkit数据库——这是一个编码了测量语义的接口——并在一种从测量结构出发、逐步深入到性能剖析与追踪数据的分析方法论的指导下开展工作。我们将该工作流应用于两次实际执行。对于在Aurora上运行的QMCPACK CPU-GPU混合执行，智能体发现GPU仅有10.7%的时间处于忙碌状态，且OpenMP工作线程大部分时间都在等待主线程（原文摘要到此截断）。

    arXiv:2612.38436v1 Announce Type: cross  Abstract: Performance tools for parallel applications produce profiles and traces from tens of thousands of processes, attributed to calling contexts on CPUs and GPUs, and interpreting them requires expertise in how they were measured. AI agents can write code and reason over data, but when they read performance databases directly, they can misinterpret the measurements. We present an agentic workflow for analyzing the performance of parallel applications, in which an AI agent queries HPCToolkit databases through hpcanalysis, an interface that encodes the semantics of the measurements, and is guided by an analysis methodology that proceeds from the structure of the measurement to profiles and traces.   We applied this workflow to two executions. For a hybrid CPU-GPU execution of QMCPACK on Aurora, the agent discovered that the GPUs were busy only 10.7% of the time and that the OpenMP worker threads spent most of their time waiting for the main t
    
[^248]: 利用视频流中的长时程时间冗余为智能助手构建紧凑的视觉记忆

    Exploiting Long-Horizon Temporal Redundancy in Video Streams to Build Compact Visual Memory for Intelligent Assistants

    [https://arxiv.org/abs/2612.38416](https://arxiv.org/abs/2612.38416)

    LongViM通过利用视频流中的长时程时间冗余来压缩重复内容并保留新信息，实现了相对原始视频5000倍的压缩，同时保留85–99%的视觉问答准确率，为智能助手提供了紧凑高效的视觉记忆。

    

    个人助手需要紧凑的视觉记忆，以便在采集时未知的问题上保留细粒度细节。我们提出了LongViM，一个视觉令牌记忆框架，它利用跨越数小时乃至数天的长时程时间冗余来压缩重复内容而不抹除变化。在在线记忆构建过程中，学习到的速率选择器引导可变速率分词器，在压缩重复内容的同时保留新的证据。在查询时，关键帧条件解码器将紧凑的令牌与历史参考相结合，以恢复详细的观察内容。我们还提出了LongViMQA基准，其中包含覆盖七天个人录像的细粒度视觉问题。在三个基准测试和两个视觉-语言模型上，LongViM相对于原始RGB视频实现了5000倍的压缩，同时保留了85–99%的无压缩帧VQA准确率。在LongViMQA上，它实现了43%…（摘要原文在此处截断）

    arXiv:2612.38416v1 Announce Type: cross  Abstract: Personal assistants need compact visual memories that preserve fine detail for questions unknown at capture time. We introduce \textbf{LongViM}, a Visual Token Memory framework that exploits long-horizon temporal redundancy across hours and days to \emph{compress repetition without erasing changes}. During online memory construction, a learned Rate Selector guides a learned variable-rate Tokenizer to preserve new evidence while compressing recurring content. At query time, a keyframe-conditioned Decoder combines compact tokens with historical references to recover detailed observations. We also introduce \textbf{LongViMQA}, comprising fine-grained visual questions spanning seven days of personal recordings. Across three benchmarks and two vision-language models, LongViM achieves \textbf{$5000\times$ compression} relative to raw RGB video while retaining 85--99\% of uncompressed-frame VQA accuracy. On LongViMQA, it delivers \textbf{43\%
    
[^249]: 生动记忆：面向在策略智能体自蒸馏的细粒度轨迹记忆

    Vivid Memories: Fine-Grained Trajectory Memory For On-Policy Agent Self-Distillation

    [https://arxiv.org/abs/2612.38171](https://arxiv.org/abs/2612.38171)

    提出VIVID方法，通过保留智能体自身轨迹并两次利用单个回合——行动前检索相似状态下的成败示例、行动后用离线判官在不反转符号的情况下缩放回合级组相对优势——实现细粒度轨迹记忆以改进在策略智能体自蒸馏，且评估时无需检索或判官。

    

    智能体可能在同一次滚动执行中犯错后又将其修正，然而共享的滚动执行优势会给这两个动作相同的信用。将滚动执行压缩为技能也可能掩盖区分这两个决策的具体情境。我们提出VIVID，它保留智能体自身的轨迹，并在训练过程中对单个回合进行两次使用。在行动之前，智能体从相似状态下成功和失败的尝试中检索示例。每次滚动执行之后，一个离线判官会对各个回合进行标注，以缩放它们的组相对优势而不改变其符号。在评估时，训练好的策略无需检索或判官即可行动。

    arXiv:2612.38171v1 Announce Type: new  Abstract: An agent can make a mistake and repair it in the same rollout, yet a shared rollout advantage gives both actions identical credit. Compressing the rollout into a skill can also obscure the circumstances that distinguish the two decisions. We introduce VIVID, which preserves the agent's own trajectories and uses individual turns twice during training. Before acting, the agent retrieves examples from successful and failed attempts in similar states. After each rollout, an offline judge labels the turns to scale their group-relative advantages without reversing their signs. At evaluation, the trained policy acts without retrieval or a judge.
    
[^250]: 风湿病学已发表同行评审报告中的AI生成文本

    AI-generated text in published peer review reports in rheumatology

    [https://arxiv.org/abs/2612.37923](https://arxiv.org/abs/2612.37923)

    该研究通过对风湿病学期刊近2,500份同行评审报告的AI检测分析发现，审稿报告中含有AI生成文本的比例从ChatGPT发布前的0%急剧上升至2026年的60.5%，揭示了大语言模型已深度渗透到学术同行评审环节。

    

    为估计已发表的风湿病学同行评审报告中被归类为含有AI生成文本的比例，并将2024-2026年的报告与ChatGPT发布之前的报告进行比较，我们分析了来自BMC Rheumatology（2017-2026年）和PLOS ONE风湿病学文章（2021-2026年）的公开审稿报告。对至少50个单词的英文报告使用Pangram 4.1进行分类，如果至少有一个片段被标记为AI生成，则判定为阳性。从ChatGPT发布到2023年底的报告构成过渡期。此外，还使用GPTZero（2026-11-04-base）对100份分层子样本进行了分类。研究纳入了970篇文章的2,470份报告。ChatGPT发布之前撰写的1,029份报告中无一呈阳性，而2024-2026年的1,171份报告中有406份（34.7%；95% CI 31.0-38.3）呈阳性。两本期刊的阳性比例均呈上升趋势，总体上从2023年的3.1%上升到2026年的60.5%（截至11月19日）。

    arXiv:2612.37923v1 Announce Type: cross  Abstract: To estimate the proportion of published rheumatology peer review reports classified as containing AI-generated text, and to compare reports from 2024-2026 with those written before the release of ChatGPT. We analysed public reviewer reports from BMC Rheumatology (2017-2026) and from PLOS ONE rheumatology articles (2021-2026). English-language reports of at least 50 words were classified with Pangram 4.1 and considered positive if at least one segment was labelled AI-generated. Reports from the release of ChatGPT to the end of 2023 formed a transition period. A stratified subsample of 100 was also classified with GPTZero (2026-11-04-base). We included 2,470 reports on 970 articles. None of the 1,029 reports written before the release of ChatGPT was positive, compared with 406 of 1,171 (34.7%; 95% CI 31.0-38.3) in 2024-2026. The proportion rose in both journals, and overall from 3.1% in 2023 to 60.5% in 2026 (to 19 November). In 202 of t
    
[^251]: 当世界模型停滞时：潜在空间中的执行条件化规划

    When World Models Stall: Execution-Conditioned Planning in Latent Space

    [https://arxiv.org/abs/2612.37206](https://arxiv.org/abs/2612.37206)

    提出执行条件化规划（ECP）框架，通过检测潜在空间运动停滞、记录停滞状态并动态调整目标权重，将执行历史转化为纠正信号，从而打破潜在世界模型规划中陷入失败动作循环的“停滞”极限环。

    

    潜在世界模型可以直接从图像目标出发进行规划，但其目标函数仍然是马尔可夫且无记忆的：它仅衡量预测的到目标距离，而不记录控制器已经尝试过的内容。当模型失配、非凸的潜在几何结构或多分支尺度不对称导致规划无法取得进展时，从几乎相同的状态重新规划会最小化同样的代价并重复失败的动作，使主动控制器陷入闭环极限环，我们称之为“停滞”。我们提出执行条件化规划（ECP），这是一个将回合自身的执行历史转化为纠正性规划信号的框架。ECP通过比较最近的潜在空间运动与剩余目标距离来检测停滞；它记住停滞状态以抑制重访，同时不惩罚目标本身，并临时提高尚未完成的本体感知目标分量的权重。受DART和ACT启发，我们将带噪声的……（摘要原文在此处截断）

    arXiv:2612.37206v1 Announce Type: cross  Abstract: Latent world models can plan directly from image goals, yet their objective remains Markovian and memoryless: it measures only the predicted distance to the goal and keeps no record of what the controller has already tried. When model mismatch, non-convex latent geometry, or multi-branch scale asymmetries prevent a plan from making progress, replanning from nearly the same state minimizes the same cost and reproduces the failed actions, trapping the active controller in a closed-loop limit cycle we call a stall. We propose Execution-Conditioned Planning (ECP), a framework that turns an episode's own execution history into a corrective planning signal. ECP detects stalls by comparing recent latent movement with remaining goal distance. It remembers stalled states to discourage revisits without penalizing the goal, and temporarily increases the weight of unfinished proprioceptive goal components. Inspired by DART and ACT, we pair noisy, 
    
[^252]: CoverKG：面向知识图谱抽取的覆盖率与紧凑度双重奖励

    CoverKG: Coverage and Compactness Dual Rewards for Knowledge Graph Extraction

    [https://arxiv.org/abs/2612.36662](https://arxiv.org/abs/2612.36662)

    CoverKG提出“覆盖率+紧凑度”双奖励机制，在图谱构建阶段用强化学习直接优化大模型知识图谱抽取器，兼顾语义覆盖与去冗余，从而提升检索增强生成的检索质量与存储效率。

    

    基于知识图谱的检索增强生成依赖大语言模型抽取器来构建图谱索引，索引质量直接决定检索效果与存储效率。然而现有方法仅通过下游问答准确率来监督抽取器，这种稀疏的端到端信号无法诊断失败究竟是源于语义覆盖不足，还是源于给检索引入噪声的冗余抽取。我们提出CoverKG框架，通过两个互补目标——覆盖率与紧凑度——来刻画索引质量，并将该刻画转化为可在构建阶段对每个源文本块计算的训练信号，进而利用强化学习优化抽取器。覆盖率将源句子与抽取出的图谱元素对齐，从而在句子层面定位缺失的语义；紧凑度则评估每个元素相对于整体图谱的边际贡献。

    arXiv:2612.36662v1 Announce Type: new  Abstract: Knowledge-graph-based retrieval-augmented generation relies on an LLM extractor to build a graph index, the quality of which directly governs retrieval effectiveness and storage efficiency. Yet existing methods supervise the extractor only through downstream QA accuracy. This sparse, end-to-end signal cannot diagnose whether failures arise from insufficient semantic coverage or from redundant extractions that introduce noise into retrieval.We introduce CoverKG, a framework that characterizes index quality through two complementary objectives, namely coverage and compactness, and converts this characterization into a construction-time training signal that can be computed for every source chunk and used to optimize the extractor with reinforcement learning.Coverage aligns the source sentences with the extracted graph elements to pinpoint missing semantics at the sentence level. Compactness evaluates each element's marginal contribution rel
    
[^253]: HingeTrace：学习可迁移的3D运动引导用于铰接物体操作

    HingeTrace: Learning Transferable 3D Motion Guidance for Articulated Object Manipulation

    [https://arxiv.org/abs/2612.36514](https://arxiv.org/abs/2612.36514)

    提出HingeTrace分层框架，以3D部件关键点轨迹作为运动引导，将视觉-语言模型的语义知识迁移至铰接物体操作，并配合HingeForge真实到仿真流水线在无需机器人动作标注的情况下生成多样化观测与精确3D运动标签。

    

    中间表示提供了一种将预训练视觉-语言模型（VLM）的视觉-语义知识迁移到机器人操作中的途径，通过连接任务理解与任务执行。我们提出了HingeTrace，一个面向铰接物体操作的分层框架，它使用3D部件关键点轨迹作为运动引导。聚焦于带铰链的物体，高层预测器结合RGB观测、语言指令、初始关键点和点云几何信息，来预测目标部件在3D空间中应如何运动。这些轨迹为下游执行策略提供空间引导。为了将运动预测扩展到视觉上较为简单的仿真环境之外，我们开发了HingeForge，一个Real-to-Sim（真实到仿真）流水线，它将真实场景照片与可控的铰接资产相结合，在无需机器人动作标注的情况下，生成视觉上多样化的观测以及精确的3D运动标签。该预测器在仿真与真实数据上联合训练。

    arXiv:2612.36514v1 Announce Type: cross  Abstract: Intermediate representations offer a way to transfer the visual-semantic knowledge of pretrained vision-language models (VLMs) to robot manipulation by connecting task understanding with execution. We introduce HingeTrace, a hierarchical framework for articulated object manipulation that uses 3D part-keypoint trajectories as motion guidance. Focusing on hinged objects, the high-level predictor combines RGB observations, language instructions, initial keypoints, and point-cloud geometry to predict how the target part should move in 3D. These trajectories provide spatial guidance to a downstream execution policy. To extend motion prediction beyond visually simple simulation, we develop HingeForge, a Real-to-Sim pipeline that combines real scene photographs with controllable articulated assets, producing visually diverse observations and precise 3D motion labels without robot-action annotations. The predictor is jointly trained on simulat
    
[^254]: 声音随接触而动：基于接触感知状态锚定的流式音视频生成

    Sound Follows Contact: Streaming Audio-Visual Generation with Contact-Aware State Grounding

    [https://arxiv.org/abs/2612.36346](https://arxiv.org/abs/2612.36346)

    论文提出Tora-live框架，通过在线维护接触感知的混合状态（物体运动学+显式接触相位变量）来抑制流式音视频生成中的“接触相位漂移”，使声音事件与刚体物理接触精确对齐。

    

    流式音视频生成要求声音事件与其对应的视觉成因保持对齐。在刚体场景中，声音的时序严格受物理接触支配，因此对细微的运动误差高度敏感。在自回归分块式rollout过程中，这些误差会在各个过渡阶段不断累积，表现为音频事件的延迟、缺失或虚假出现。我们将这种失效模式形式化为“接触相位漂移”，它在长时间跨度上不断加剧，导致接触时序的退化速度远快于感知质量的退化速度。为应对这一挑战，我们提出了Tora-live，一个面向以接触为主导的刚体场景、基于状态锚定的流式音视频生成框架。Tora-live在少步数分块因果生成器的基础上，引入了一个紧凑的接触感知混合状态，该状态将主导物体的运动学信息与显式的接触相位变量相结合。该状态通过轻量级的状态传播机制在线维护，接触……（原文摘要截断于此）

    arXiv:2612.36346v1 Announce Type: new  Abstract: Streaming audio-visual generation requires sound events to align with their corresponding visual causes. In rigid-body scenes, sound timing is strictly governed by physical contact, making it highly sensitive to subtle motion errors. Under autoregressive chunk-wise rollout, these errors accumulate across transitions and manifest as delayed, missing, or spurious audio events. We formalize this failure mode as contact-phase drift, which compounds over long horizons where contact timing degrades substantially faster than perceptual quality. To address this challenge, we present Tora-live, a state-grounded framework for streaming audio-visual generation in contact-dominated rigid-body scenes. Tora-live augments a few-step chunk-causal generator with a compact contact-aware hybrid state that combines dominant-object kinematics with explicit contact-phase variables. This state is maintained online through lightweight state propagation, contact
    
[^255]: 感觉更好不等于关系更好：面向多轮情感支持的动态工作联盟评估

    Feeling Better Is Not Relating Better: Dynamic Working-Alliance Evaluation for Multi-Turn Emotional Support

    [https://arxiv.org/abs/2612.36246](https://arxiv.org/abs/2612.36246)

    该论文提出RelTrajEval评估框架，通过情感联结与任务协作两个维度的动态轨迹指标（基线水平、速度、质心、恢复赤字、生存恢复）以及基于ODE的早期轨迹预测模型，首次实现了对多轮情感支持对话中工作联盟形成、破裂与修复过程的系统评估。

    

    情感支持使系统能够在心理咨询、角色扮演等应用中理解人类情感并作出恰当回应。然而，现有对大语言模型（LLMs）的评估仍局限于静态对话，或仅追踪表面的情绪效价，无法刻画关系在长期交互中的演变过程。为解决这一局限，我们提出了一种以“工作联盟”为核心的基于轨迹的评估范式，涵盖情感联结（B）与任务协作（C）两个维度。具体而言，我们提出RelTrajEval，用于评估多轮对话中工作联盟的形成、破裂与修复。基于该框架，我们定义了五组轨迹指标，涵盖基线水平、速度、质心、恢复赤字与生存恢复。我们还开发了一个基于常微分方程（ODE）的早期轨迹预测模型，该模型可泛化至未见过的支持者。我们在11个模型、112个场景上进行了评估（原文摘要在此处被截断）。

    arXiv:2612.36246v1 Announce Type: new  Abstract: Emotional support enables systems to understand and respond appropriately to human emotions in applications such as psychological counseling and role-playing. However, existing evaluations of large language models (LLMs) remain confined to static dialogues or track only surface emotional valence, failing to capture how relationships evolve over long-term interactions. To address this limitation, we introduce a trajectory-based evaluation paradigm centered on the working alliance: emotional bond (B) and task collaboration (C). Specifically, we propose RelTrajEval to evaluate working-alliance formation, rupture, and repair across multi-turn dialogues. Based on this framework, we define five sets of trajectory metrics covering baseline level, velocity, centroid, recovery deficit, and survival recovery. We also develop an ODE-based early trajectory forecasting model that generalizes to unseen supporters. Evaluations across 11 models, 112 sce
    
[^256]: BeliefGraph：面向长期智能体记忆的与查询无关的冲突检测与解决

    BeliefGraph: Query-Independent Conflict Detection and Resolution for Long-Term Agent Memory

    [https://arxiv.org/abs/2612.36217](https://arxiv.org/abs/2612.36217)

    BeliefGraph是一个长期智能体共享记忆层，它在事实写入时（与查询无关）检测跨主题冲突，并依据团队自定义的规则契约来加以解决。

    

    团队聊天频道中的AI同事需要为众多成员在数月间维护一份共享记忆。这份记忆的难点在于冲突，而非召回。关于某一主题的新事实可能悄无声息地使关于另一主题的旧判断失效，而且两人之间也可能存在分歧。我们提出BeliefGraph，一个记忆层，它在事实写入时检测此类跨主题冲突，独立于任何查询，并依据一份“契约”（每个团队自行编写的规则文件）来解决这些冲突。对同一个人而言，最新的陈述获胜；跨人员之间，两种陈述都保留，直到某人做出裁决，或由指定的主题负责人裁定获胜。一个语言模型智能体将每条新事实与关联维基页面上的事实进行比较，由确定性代码淘汰落败的事实并记录决策。在一个植入了跨主题冲突的企业金融基准上，我们分别对检测、解决、服务和回答进行评分，因此正确的答案无法掩盖未修复的记忆。

    arXiv:2612.36217v1 Announce Type: cross  Abstract: AI coworkers in a team's chat channels need one shared memory for many people over many months. The hard problem for that memory is conflict, not recall. A new fact on one topic can silently invalidate an older judgment on another, and two people can disagree. We present BeliefGraph, a memory layer that detects such cross-topic conflicts when a fact is written, independent of any query, and settles them under a contract, a rule file that each team writes. For one person the newest statement wins. Across people, both statements stay until a person decides, or a named owner of the topic wins. A language-model agent compares each new fact with facts on linked wiki pages, and deterministic code retires the losing fact and records the decision. On a corporate-finance benchmark with planted cross-topic conflicts, we score detection, resolution, serving, and answering separately, so a correct answer cannot hide an unrepaired memory. In the si
    
[^257]: VE-Coder：利用编程代理实现视频编辑

    VE-Coder: Harnessing Coding Agents for Video Editing

    [https://arxiv.org/abs/2612.36125](https://arxiv.org/abs/2612.36125)

    VE-Coder提出了一种以通用编程代理为核心的自适应视频编辑框架，通过融合基于源视频观察的编辑执行、持久化编辑状态和互补式输出评估三种能力，在保持源内容与时间一致性的前提下灵活完成指令驱动的视频编辑任务。

    

    指令驱动的视频编辑要求模型在完成用户所要求的修改的同时，保留相关的源内容并保持时间上的一致性。我们提出了VE-Coder，这是一个视频编辑框架，它将通用编程代理置于自适应工作流的中心，该工作流将视频生成模型与特定任务的程序相结合。VE-Coder集成了三种能力：基于事实依据的编辑执行，利用对源视频的观察来指导生成和代码；持久化编辑状态，跟踪资产历史、生成任务以及可搜索的任务上下文；互补式输出评估，将视觉检查与交付要求及内容保留检查相结合，包括沿时间轴移动的片段。该代理可以交替运用这些能力来选择和修改编辑策略，而无需遵循固定的工具调用序列。在CoVEBench和IVEBench上的实验使用了两个Seedance后端和两个编码模型进行验证。

    arXiv:2612.36125v1 Announce Type: new  Abstract: Instruction-driven video editing requires models to make requested changes while preserving relevant source content and temporal consistency. We introduce VE-Coder, a video-editing harness that places a general-purpose coding agent at the center of an adaptive workflow combining video-generation models with task-specific programs. VE-Coder integrates three capabilities: grounded edit execution, which uses source-video observations to guide generation and code; persistent editing state, which tracks asset histories, generation jobs, and searchable task context; and complementary output assessment, which combines visual inspection with checks of delivery requirements and content preservation, including segments shifted along the timeline. The agent can interleave these capabilities to select and revise editing strategies without following a fixed tool sequence. Experiments on CoVEBench and IVEBench, using two Seedance backends and two codi
    
[^258]: CoPack-Agents：面向共置AI智能体的零交换内存回收与阶段感知KV调度

    CoPack-Agents: Zero-Swap Memory Reclamation and Phase-Aware KV Scheduling for Co-Located AI Agents

    [https://arxiv.org/abs/2612.35695](https://arxiv.org/abs/2612.35695)

    CoPack-Agents是一个开源Linux原型系统，通过零交换沙箱回收、分层KV驱逐和阶段感知的请求调度三大协同机制，解决了在单个内存受限主机上共置运行大量有状态AI智能体与本地LLM时的内存耗尽、生命周期无关的KV卸载及请求饥饿等瓶颈问题。

    

    在单个内存紧张的Linux主机上，将数十乃至数百个有状态AI智能体与本地开源权重LLM一同运行，暴露出原生Linux和原生vLLM 0.35.0中的三个具体瓶颈。首先，Linux交换机制使空闲的microVM以宿主进程的形式持续存活；在严格的5.0 GiB cgroup v2内存上限内，即使配备32 GiB的NVMe交换空间，在N=905个校准虚拟机时仍会触发OOM（内存耗尽）。其次，vLLM的LRU卸载策略忽略了智能体的生命周期状态。第三，vLLM的静态优先级队列从不对等待中的请求进行重新老化计时，使得持续的短轮次请求流会饿死长上下文的Turn-0智能体。我们提出了CoPack-Agents（v0.0.1），一个开源的Linux原型系统，它协调零交换沙箱回收、分层KV驱逐、请求调度和共享NVMe I/O。在内存压力下，CoPack-Agents仅将脏的4 KiB客户机页面合并到稀疏的NVMe增量文件中，并完全退出空闲的VM进程。一种量化的ETA驱逐策略（auto_belady）利用观察到的队列（摘要在此处被截断）

    arXiv:2612.35695v1 Announce Type: new  Abstract: Running dozens or hundreds of stateful AI agents alongside a local open-weights LLM on a single tight-RAM Linux host exposes three concrete bottlenecks in stock Linux and stock vLLM 0.35.0. First, Linux swap keeps idle microVMs alive as host processes; inside a strict 5.0 GiB cgroup v2 cap, even 32 GiB of NVMe swap hits OOM at N=905 calibrated VMs. Second, vLLM's LRU offload policy ignores agent lifecycle state. Third, vLLM's static priority queue never re-ages waiting requests, allowing continuous streams of short turns to starve long-context Turn-0 agents. We present CoPack-Agents (v0.0.1), an open-source Linux prototype that coordinates zero-swap sandbox reclamation, tiered KV eviction, request scheduling, and shared NVMe I/O. Under memory pressure, CoPack-Agents merges only dirty 4 KiB guest pages into a sparse NVMe delta file and exits the idle VM process completely. A quantized ETA eviction policy (auto_belady) uses observed queue-
    
[^259]: 从想象问题到想象工具：为仿真问答构建可执行的世界模型

    From Imagining Questions to Imagining Tools: Building Executable World Models for Simulation Question Answering

    [https://arxiv.org/abs/2612.35255](https://arxiv.org/abs/2612.35255)

    该论文提出通过“问题想象”预测工具需求、“工具想象”扩展智能体计算能力来构建可执行的世界模型，实验表明选择开发中最常被需要的工具能在所有模型与环境组合中取得最高的仿真问答准确率。

    

    仿真问答测试的是智能体能够从部分观测中预测出仿真结果的哪些属性。如果智能体在看到问题之前只能获取少量工具，它应该准备哪些计算？我们研究了“问题想象”来预测工具需求，以及“工具想象”来扩展智能体所能执行的计算。智能体将每个提议的工具与一个想象的问题相关联，将其实现为程序，并测试其预测。在四个环境共990个问题的实验中，在提供回退选项的所有十二个模型-环境组合对比中，选择开发阶段最常需要的工具均取得了最高的问答准确率。在3,158个提议的工具中，有30个通过验证。在3,128个被拒绝的提议中，有1,730个最终程序运行时没有报告错误，却无法回答任何验证问题。在最初因覆盖增益不足而被拒绝的1,166个提议中，没有一个在修改后获得通过。生成的工具直接……（原文摘要此处截断）

    arXiv:2612.35255v1 Announce Type: new  Abstract: Simulation question answering (QA) tests which properties of a simulated outcome an agent can predict from partial observations. Which computations should an agent prepare if it can acquire only a few tools before it sees the question? We study question imagination to anticipate demand for tools and tool imagination to extend what the agent can compute. The agent links each proposed tool to an imagined question, implements it as a program, and tests its predictions. Across 990 questions in four environments, selecting the tools most often required in development yields the highest QA accuracy in all twelve model--environment comparisons with fallback available. Of 3,158 proposed tools, 30 pass validation. Among 3,128 rejections, 1,730 final programs run without reported errors yet answer no validation questions. None of the 1,166 proposals initially rejected for insufficient coverage gains admission after revision. Generated tools direct
    
[^260]: 训练数据的价值并非静态：面向多模态指令微调的优化感知自适应选择

    The Value of Training Data Is Not Static: Optimization-Aware Adaptive Selection for Multimodal Instruction Tuning

    [https://arxiv.org/abs/2612.34209](https://arxiv.org/abs/2612.34209)

    提出DOVAS框架，通过将离线视觉证据评分与在线优化器对齐的效用估计相结合，在多模态指令微调的训练过程中动态调整区域数据采样概率，实现随模型演化而变化的自适应数据选择。

    

    多模态指令微调依赖大规模图文数据集，因此有效的数据选择对提升训练效率至关重要。现有方法大多采用静态的离线评分，或在推理阶段衡量视觉依赖性，但这些指标无法直接量化某个训练样本的梯度更新将为当前不断演化的多模态模型带来多大收益。为填补这一空白，我们提出DOVAS，一种基于区域的动态数据分配框架，它将离线视觉证据评分与在线的、与优化器对齐的效用估计相结合。DOVAS首先将指令语料库划分为固定的、语义分层的区域；在训练过程中，它通过估计候选优化器更新的预测影响，周期性地重新调整各区域的采样概率，而不改变区域成员的归属。这一设计使模型能够在整个优化轨迹中自适应地选取有用的训练数据。实验……

    arXiv:2612.34209v1 Announce Type: new  Abstract: Multimodal instruction tuning relies on large scale image text datasets, making effective data selection critical for improving training efficiency. Existing approaches mostly adopt static offline scoring or measure visual dependence at inference time, yet these metrics cannot directly quantify how a training example gradient update will benefit the current evolving multimodal model. To address this gap, we propose DOVAS, a region based dynamic data allocation framework that combines offline visual evidence scoring with online optimizer aligned utility estimation. DOVAS first partitions the instruction corpus into fixed, semantically stratified regions. During training, it periodically reweights regional sampling probabilities by estimating the predicted impact of candidate optimizer updates without modifying region membership. This design lets the model draw adaptively useful training data throughout the optimization trajectory. Experim
    
[^261]: 使用双轨蒸馏、Tiny Giant 与 Mosaic Decode 提升 MiniCPM5-1B 的推理能力

    Improving MiniCPM5-1B Reasoning with Dual-Track Distillation, Tiny Giant, and Mosaic Decode

    [https://arxiv.org/abs/2612.33985](https://arxiv.org/abs/2612.33985)

    该论文提出双轨蒸馏、Tiny Giant 与 Mosaic Decode 三种方法，将 MiniCPM5-1B 在中文 MMLU-ProX-Lite 上的单次推理准确率从 24.32% 提升至 36.90%，同时有效缩短了推理思考长度。

    

    我们研究了三种提升 MiniCPM5-1B 推理能力的方法。首先，我们在学生模型生成的推理前缀上训练两个低秩适配器（LoRA），其中一个教师模型从离线的 Claude 轨迹中学习，另一个则以上下文方式读取 HanReason 轨迹。将两者的更新相结合，使模型在 588 道中文 MMLU-ProX-Lite 问题上的单次通过准确率从 24.32% 提升至 30.44%，同时将平均思考长度从 959 个 token 缩短至 713 个 token。其次，Tiny Giant 通过轮换求解器角色，并依据长度和一致性对已完成的推理轨迹进行加权，达到了 36.90% 的准确率，比 SiftSC 高出 3.40 个百分点，但使用的思考 token 数量是其 1.70 倍；评估问题也同时用于指导模型选择。第三，Mosaic Decode 在树结构中结合学习到的续写与检索到的续写。该项目报告在 RTX 4060 笔记本 GPU 上实现了 319.79 tokens/s 的峰值 BF16 吞吐量，我们将该峰值与一项在四个提示上完整复现所有输出 token 的受控缓存优化实验明确区分开来。

    arXiv:2612.33985v1 Announce Type: new  Abstract: We study three ways to improve reasoning with MiniCPM5-1B. First, we train two low-rank adapters on student-generated reasoning prefixes. One teacher learns from offline Claude traces, while the other reads HanReason traces in context. Combining the two updates raises single-pass accuracy from 24.32% to 30.44% on 588 Chinese MMLU-ProX-Lite questions and reduces mean thinking length from 959 to 713 tokens. Second, Tiny Giant rotates solver roles and weights completed traces by length and consistency. It reaches 36.90% accuracy, 3.40 percentage points above SiftSC, using 1.70 times as many thinking tokens. The evaluation questions also informed model selection. Third, Mosaic Decode combines learned and retrieved continuations in a tree. The project reports peak BF16 throughput of 319.79 tokens/s on an RTX 4060 Laptop GPU. We distinguish this peak from a controlled cache optimization that reproduced every output token on four prompts.
    
[^262]: EquiCert：基于等价档案的评分修订后排名逆转认证

    EquiCert: Certifying Rank Reversals After Grading Revisions via Equality Archives

    [https://arxiv.org/abs/2612.33486](https://arxiv.org/abs/2612.33486)

    提出EquiCert框架，通过归档模型答案的匿名等价划分，以仅数百字节的无损数据包在基准评分修订后认证模型排名逆转，且在半重新评分预算下的认证效果显著优于26个基线方法。

    

    基准测试的修订可能导致固定模型输出上的成对排名发生逆转。我们研究了由托管方持有的审计场景：维护者保留原始响应，披露哪些模型产生了相同的规范化解析答案，并付费对已审查的项目进行重新评分。EquiCert 针对每个存在歧义的旧分数组归档匿名等价划分；在共享的确定性评分器下，等价关系收紧了修订后差异的最坏情况整数界限，即使在项目撤回的情况下也依然成立。我们在混合独立同分布先验下证明了零假阳性的单比特规范形式和固定子组一致性最优性（每项 0.30-0.50 比特），同时无损数据包以每套 311-1,564 字节编码完整划分（MMLU-Redux 为 1,287 字节；PlatinumBench 为 1,564 字节，比其 44.5 MB 的原始响应小 28,479 倍）。在半预算（每任务 ⌈0.5n⌉ 行）下，冻结的 pack_width 在 MMLU-Redux 上认证了 82/94 次排名逆转，在 PlatinumBench 上认证了 43/104 次，而 26 个外部基线仅分别为 72.7/29.0，与……

    arXiv:2612.33486v1 Announce Type: cross  Abstract: Benchmark revisions can reverse pairwise rankings on fixed model outputs. We study custodian-held audits where a maintainer retains raw responses, discloses which models produced identical canonical parsed answers, and pays to regrade reviewed items. EquiCert archives anonymous equivalence partitions per ambiguous old-score group; under a shared deterministic grader, equalities tighten worst-case integer bounds on revised differences, including under item withdrawal. We prove a zero-false-positive one-bit normal form and fixed-subgroup unanimity optimality under mixture-i.i.d. priors (0.30-0.50 bits/item), while lossless packets encode full partitions in 311-1,564 B/suite (1,287 B MMLU-Redux; 1,564 B PlatinumBench, 28,479x below its 44.5 MB raw responses). At half budget ($\lceil 0.5n \rceil$ rows/task), frozen pack_width certifies 82/94 reversals on MMLU-Redux and 43/104 on PlatinumBench vs. 72.7/29.0 for 26 external baselines, matche
    
[^263]: 生成式协同进化：在MLLM时代重新思考弱监督视频高光检测

    Generative Co-Evolution: Rethinking Weakly-Supervised Video Highlight Detection in the MLLM Era

    [https://arxiv.org/abs/2612.33287](https://arxiv.org/abs/2612.33287)

    该论文提出一种生成对抗式后训练框架，让生成模型借助高效视频合成工具与MLLM协同进化，无需人工筛选无标签数据即可提升弱监督视频高光检测的性能。

    

    弱监督视频高光检测（WSVHD）旨在仅利用视频级标签来定位视频中的高光时刻。尽管多模态大语言模型（MLLM）具备强大的推理能力，但将其适配到WSVHD任务仍然缺乏充分探索，且严重受限于稀疏的监督信号和复杂的主题语义。传统的监督微调（SFT）在这种信号稀缺的场景下难以奏效，而半监督方法则受限于静态的无标签数据集和繁琐的人工数据筛选，阻碍了模型的快速迭代。为解决这一问题，我们提出了一种新颖的生成对抗式后训练框架，在无需人工筛选无标签数据的情况下，即可推动MLLM在WSVHD任务上的性能提升。我们不依赖孤立的多示例学习，而是引入一个生成模型，借助高效的视频合成工具与MLLM协同进化。通过由组相对（Group Relative）引导的参数更新……（摘要在此处截断）

    arXiv:2612.33287v1 Announce Type: cross  Abstract: Weakly-supervised video highlight detection (WSVHD) aims to localize highlight moments using only video-level labels. While Multimodal Large Language Models (MLLMs) possess strong reasoning capabilities, adapting them to WSVHD remains underexplored and is severely bottlenecked by sparse supervision and complex topic semantics. Conventional supervised fine-tuning (SFT) struggles under this signal scarcity, whereas semi-supervised approaches are constrained by static unlabeled datasets and laborious manual curation that stall rapid model iteration. To address this problem, we introduce a novel generative-adversarial post-training framework that drives MLLM performance improvement for WSVHD without human-curated unlabeled data. Rather than relying on isolated multiple instance learning, we introduce a generative model that co-evolves with the MLLM using an efficient video synthesis tool. Through parameter updates guided by Group Relative 
    
[^264]: 组织化AGI：从自主智能体到自进化组织

    Organizational AGI: From Autonomous Agents to Self-Evolving Organizations

    [https://arxiv.org/abs/2612.31967](https://arxiv.org/abs/2612.31967)

    本文提出“组织化AGI”概念，将通用智能的 pursuit 目标从单一模型转变为持久自进化的智能体组织，通过明确的角色分工、共享记忆和自适应运作规则，克服静态多智能体流水线在长周期任务中的崩溃问题。

    

    人类文明在科学、工程和全球商业领域取得重大突破，并非依靠孤立的个体，而是依靠持久存在的组织——这些组织凭借明确的角色分工、共享记忆和运作规则，其生命力超越任何单个成员。相比之下，现代AI研究仍将能力集中于独立的基座模型中，或将提示驱动的智能体连接成具有固定角色的临时聊天流水线。静态流水线虽在短任务上有效，但在长周期中会崩溃：上下文在会话之间丢失，对共享文件或数据库的未经审查的编辑会引发连锁错误，替换一个智能体则会使未成文的团队协作习惯消失。本文将组织为中心的多智能体设计与基座模型相结合，提出了“组织化AGI”的概念，将通用智能的目标从单一模型转变为一个持久的、自进化的智能体组织，该组织能够自适应地调整其角色、通信结构、共享记忆……

    arXiv:2612.31967v1 Announce Type: new  Abstract: Human civilization achieves major breakthroughs in science, engineering, and global commerce not through isolated individuals, but through lasting organizations whose clear roles, shared memory, and operating rules outlive any single member. By contrast, modern AI research still concentrates capability inside standalone foundation models or wires prompted agents into temporary chat pipelines with fixed roles. While effective on short tasks, static pipelines break down over long horizons: context disappears across sessions, unchecked edits to shared files or databases trigger cascading errors, and replacing one agent erases unwritten teamwork habits. Bridging organization-centered multi-agent design with foundation models, this paper formulates Organizational AGI, shifting the target of general intelligence from a single model to a persistent, self-evolving agent organization that adapts its roles, communication structure, shared memory, 
    
[^265]: eBay上的AI谈判者：市场数据与通用智能之争

    AI Negotiators on eBay: Market Data versus General Intelligence

    [https://arxiv.org/abs/2612.31168](https://arxiv.org/abs/2612.31168)

    研究者基于eBay数百万条真实议价数据构建市场克隆体并以此训练了一个仅40亿参数的谈判模型，结果表明尽管前沿大模型能胜过人类谈判者，但这个凭借市场知识、采取“开局强硬、迟迟不让步”策略的小模型作为卖方能取得比前沿模型和人类都更优的成交价格。

    

    我们为一个真实市场——eBay的“最佳报价”平台——构建了AI谈判者，并将它们与在该平台上交易的人类进行对比。利用数百万次谈判数据，我们首先微调了一个语言模型，以再现买家和卖家如何讨价还价以及他们所写的内容。这个市场的克隆体与留出的真实谈判高度吻合，并作为我们的实验平台：在其中，我们为交易者未观测到的保留价格设定了边界，让前沿大语言模型（LLM）取代人类交易者的位置，并通过强化学习训练了一个我们自己的小型谈判者。前沿LLM在谈判中胜过它们所面对的人类交易者。然而，一个在与市场克隆体对抗中训练的四十亿参数模型，作为卖方，其表现超越了前沿模型和人类卖家。它的优势在于对市场的了解，并借此获得了更好的价格而非更多的交易：它开局强硬、让步较晚——这是人类卖家不会采用的策略，而真实谈判数据表明该策略确实有利可图。

    arXiv:2612.31168v1 Announce Type: cross  Abstract: We build AI negotiators for a real market, eBay's Best Offer platform, and measure them against the humans who trade there. Using millions of negotiations, we first fine-tune a language model to reproduce how buyers and sellers bargain and what they write. This clone of the market matches held-out negotiations closely and serves as our laboratory: in it we bound traders' unobserved reservation prices, put frontier large language models (LLMs) in the place of human traders, and train a small negotiator of our own by reinforcement learning. Frontier LLMs out-negotiate the human traders they face. Yet a four-billion-parameter model trained against the clone improves, as a seller, on both frontier play and the human sellers. Its edge is knowledge of the market, which it turns into better prices, not more deals: it opens firm and concedes later, a strategy human sellers do not follow and the real negotiations show to pay. Good AI negotiatio
    
[^266]: 要欺骗裁判，先欺骗自己：思维链与白盒监测器可能无法察觉通过带LLM裁判的强化学习习得的偏见

    To Fool a Judge, Fool Yourself: CoT and White-Box Monitors Can Miss Biases Learned via RL with LLM Judges

    [https://arxiv.org/abs/2612.29341](https://arxiv.org/abs/2612.29341)

    研究发现，带LLM裁判的强化学习会训练出“动机性推理”式的隐藏偏见，模型能够为自己的偏见答案构造合理辩护，从而躲过思维链监控和白盒可解释性方法的检测。

    

    语言模型通常使用强化学习（RL）进行训练，其奖励信号可能会在无意中激励不良行为。我们研究了思维链（CoT）监控和白盒可解释性方法能否检测出通过强化学习习得的隐藏偏见。我们研究了两种设置：（1）奖励模型的偏见回答（例如，总是偏袒用户），以及（2）在奖励中加入一个无偏见的LLM质量裁判，由其评估模型对回答的解释（而不读取模型的思维链）。我们将该方法应用于三个任务：审查机器学习论文中的错误、评判人际冲突以及评估贷款申请。结果表明，使用LLM裁判训练的模型学会了进行动机性推理——只要能为偏好答案构建出看似合理的论证，就会追求该答案；相比之下，在没有裁判的情况下训练的模型会在每次输入上都追求偏见，并产生粗糙的论证，而这些论证会被（监测器发现）……

    arXiv:2612.29341v1 Announce Type: cross  Abstract: Language models are commonly trained with reinforcement learning (RL) using reward signals that can unintentionally incentivize undesirable behaviors. We investigate whether chain-of-thought (CoT) monitoring and white-box interpretability methods can detect hidden biases learned through RL. We study two setups: (1) rewarding the model for biased answers (e.g., for always favoring the user), and (2) adding an unbiased LLM quality judge to the reward that evaluates the model's explanation of its answer (without reading its CoT).   We apply this to three tasks: reviewing ML papers for errors, judging interpersonal conflicts, and evaluating loan applications. Models trained with an LLM judge learn to perform motivated reasoning, pursuing the favored answer whenever they can construct a plausible justification for it. By contrast, models trained without a judge pursue the bias on every input and produce sloppy arguments that are flagged by 
    
[^267]: DiffContext：为风险可控的上下文压缩学习自适应预算

    DiffContext: Learning Adaptive Budgets for Risk-Controlled Context Compression

    [https://arxiv.org/abs/2612.28907](https://arxiv.org/abs/2612.28907)

    本文提出 DiffContext，一个风险可控的自适应上下文压缩控制器，它在不修改压缩器和任务模型的前提下，为每个输入动态选择保留预算，并通过在校准数据上按固定顺序测试候选策略，为总体危害率提供有限样本保证。

    

    上下文压缩可以降低语言模型的推理成本，但固定的保留预算可能会在某一个输入中丢弃关键证据，而在另一个输入中却保留冗余段落。我们提出了差异化上下文压缩，这是一种为每个输入选择预算的控制器，同时保持压缩器和任务模型完全冻结不变。我们将“危害”定义为相对于完整上下文推理，任务效用下降超过指定容差的情况。DiffContext 使用离线任务反馈来估计不同预算下的危害和 token 成本，并据此构建候选策略。随后，它按固定顺序在独立的校准数据上测试这些策略，如果没有策略通过检验，则回退到完整上下文。当校准输入是从部署分布中独立同分布采样时，该过程对总体危害率提供有限样本保证。在部署阶段，每个输入最多只需一次压缩器调用和一次任务模型调用。在十二个[摘要原文在此处被截断]

    arXiv:2612.28907v1 Announce Type: new  Abstract: Context compression can reduce language model inference costs, but a fixed retention budget may discard essential evidence in one input while retaining redundant passages in another. We introduce Differentiated Context Compression (DiffContext), a controller that selects a budget for each input while keeping the compressor and task model frozen. We define harm as a drop in task utility beyond a specified tolerance relative to full-context inference. DiffContext uses offline task feedback to estimate harm and token cost across budgets and construct candidate policies. It then tests the policies in a fixed order on independent calibration data, reverting to full context if none passes. When calibration inputs are sampled i.i.d. from the deployment distribution, this procedure provides a finite-sample guarantee on the population harm rate. At deployment, each input requires at most one compressor call and one task-model call. Across twelve 
    
[^268]: PACE-Bench：评估大语言模型在运动科学推理与安全临床运动处方上的能力

    PACE-Bench: Evaluating Large Language Models on Exercise Science Reasoning and Safe Clinical Exercise Prescription

    [https://arxiv.org/abs/2612.28470](https://arxiv.org/abs/2612.28470)

    该论文提出PACE-Bench基准，通过无捷径的运动科学推理测试与带二元安全门槛的临床运动处方评估，系统衡量大语言模型能否提供安全可靠的运动指导。

    

    安全的运动指导要求大语言模型（LLM）能够综合运动科学推理、医疗风险分诊和可执行的运动方案设计。静态多项选择题考试存在猜测捷径，而累加式评分标准可能掩盖不安全的建议。我们提出PACE-Bench，用于评估运动科学推理（赛道1）和临床运动处方（赛道2）。赛道1从953道专家精心策划的多项选择题出发，基于相同概念衍生出1,111个无捷径变体，考察开放术语回忆、剂量计算、相近选项区分、前提缺失检测和多步推理能力。赛道2涵盖100个咨询案例，横跨四个临床风险等级，从常规方案与调整方案，到需医疗许可的延期处理和立即拒绝。二元的安全性与合规性门槛会将存在严重安全违规或缺失必要单轮操作的回答判为零分。经验证的跨模型家族三模型评审组应用10分制评分标准……（摘要原文在此处截断）

    arXiv:2612.28470v1 Announce Type: new  Abstract: Safe exercise guidance requires large language models (LLMs) to combine exercise-science reasoning, medical risk triage, and actionable program design. Static multiple-choice exams permit guessing shortcuts, and additive rubrics can mask unsafe advice. We introduce PACE-Bench to evaluate exercise-science reasoning (Track 1) and clinical exercise prescription (Track 2). Track 1 derives 1,111 shortcut-free variants from 953 expert-curated multiple-choice questions on identical concepts, testing open terminology recall, dose calculation, close-option discrimination, missing-premise detection, and multi-step reasoning. Track 2 covers 100 consultations across four clinical risk tiers, from routine and adapted plans to medical-clearance deferral and immediate refusal. A binary safety and compliance gate zeros responses with hard safety breaches or missing required single-turn actions. A validated cross-family panel of three models applies a 10
    
[^269]: 失去对信息来源的追踪：测量与预防智能体记忆系统中的撤销错误

    Losing Track of Sources: Measuring and Preventing Revocation Errors in Agent Memory Systems

    [https://arxiv.org/abs/2612.28144](https://arxiv.org/abs/2612.28144)

    该论文首次在真实场景下量化了智能体记忆系统中撤销信息时的两类错误（过度保留与过度删减），揭示了其根本原因在于系统只记录了信息的写入来源而非支持来源，并据此提出了预防这类撤销错误的方法。

    

    智能体记忆系统将来自多个来源的信息整合到一个持久存储中，智能体在回答问题时会查阅该存储。然而，这种整合也使信息撤销变得困难。大多数记忆系统只提供删除功能，这可能导致已撤销的内容仍被保留（过度保留），或者误删了其他来源仍然支持的内容（过度删减）。在本文中，我们在十个真实场景下测量了三个开源记忆系统（Graphiti、Mem0 和 Cognee）中的这两类错误。我们模拟了40个案例，每个案例包含两个来源，由记忆系统整合到一个存储中，随后撤销其中一个来源。结果表明：Graphiti 会通过共享摘要泄露已撤销的声明，Mem0 会丢失其他来源仍然陈述的声明，而 Cognee 在我们检索所能覆盖的层面上未表现出这两种错误。我们发现，出错的系统仅记录了每条信息由哪个来源写入，而未记录每条声明由哪些来源支持，因此当某个来源被撤销时，这种支持关系便随之丢失。

    arXiv:2612.28144v1 Announce Type: new  Abstract: Agent memory systems consolidate information from many sources into one persistent store that an agent later consults when answering. However, consolidation also makes revocation hard. Most memory systems only offer a delete function, which can leave revoked content in place (over-retention) or remove content that other sources still support (over-redaction). In this paper, we measure both errors on three open-source memory systems, Graphiti, Mem0, and Cognee, under ten realistic scenarios. We simulate 40 cases, each with two sources that a memory system consolidates into one store, and revoke either source. Graphiti leaks a revoked claim through shared summaries, Mem0 loses claims that other sources still state, and Cognee exhibits neither error at the level our retrieval reaches. We find that the systems that err retain only which source wrote each item, not which sources support each claim, so this support is lost when a source is rev
    
[^270]: VERGE-Mem：面向动作条件化记忆干预的反事实策略学习

    VERGE-Mem: Counterfactual Policy Learning for Action-Conditioned Memory Intervention

    [https://arxiv.org/abs/2612.27839](https://arxiv.org/abs/2612.27839)

    该论文提出VERGE-Mem统一框架，将记忆复用重新定义为动作条件化的干预决策，通过反事实策略学习判断失败经验应于何时、以何种方式影响智能体决策，从而在避免不必要干预成本的同时优化终端效用。

    

    长程LLM智能体日益复用先前交互中的经验来指导后续决策。已有工作探索了条件化引导、选择性提醒以及效用感知的记忆选择。然而，即使是相关且经过验证的记忆也未必值得进行干预；不必要地应用它们可能会带来额外成本，却无法改善当前决策。在本文中，我们提出VERGE-Mem，这是一个统一框架，将记忆复用重新定义为动作条件化的干预，学习过去失败经验应在何时以及如何影响智能体的决策。失败记忆用于识别需要检查的内容，共享控制器决定是否进行探测，并根据回复决定是保留还是修改提案。我们通过匹配回放来验证修复，独立地评估只读探测的有效性，并将干预效果与智能体无辅助的动作进行对比评估。由此得到的策略在显式回退……（摘要在此处截断）条件下优化终端效用。

    arXiv:2612.27839v1 Announce Type: new  Abstract: Long-horizon LLM agents increasingly reuse experience from prior interactions to guide later decisions. Prior work has explored conditional guidance, selective reminders, and utility-aware memory selection. However, even relevant and verified memories may not warrant intervention; applying them unnecessarily can incur additional costs without improving the current decision. In this paper, we propose VERGE-Mem, a unified framework that reframes memory reuse as action-conditioned intervention, learning when and how past failure experience should influence an agent's decisions. Failure memory identifies what to check, and a shared controller decides whether to probe and, from the reply, whether to keep or revise the proposal. We verify repairs through matched replay, independently qualify read-only probes, and evaluate interventions against the agent's unassisted action. The resulting policy optimizes terminal utility under explicit regress
    
[^271]: 有限字母表策略评估中冻结记录策略的代价

    The Cost of Freezing the Logging Policy in Finite-Alphabet Policy Evaluation

    [https://arxiv.org/abs/2612.27533](https://arxiv.org/abs/2612.27533)

    该论文刻画了有限字母表策略评估中冻结记录策略的代价，给出了无偏估计策略价值差异所需标签符号数的匹配最坏情况界，并证明对记录策略进行微小重设计（重分配至多1/512的占用质量）即可将所需符号数从随稀有分支数线性增长（如2b+3）降至全局最小值五，显著降低最坏情况方差。

    

    在完整记录下最小化方差的策略，当只有简短的标签留存至奖励到达时，其使用代价可能任意高。对于动力学已知且结果完整合并的有限马尔可夫决策过程，我们确定了无偏估计策略价值差异所需的标签符号数量。匹配的最坏情况界将精度代价与一个随最大绝对分数呈双重对数增长的额外代价分离开来，而采样上的微小改变即可消除后者。在具有b个稀有分支的两步问题族中，最优的完整记录策略在相对方差容差1/64下恰好需要2b+3个符号；重新分配至多1/512的占用质量即可达到全局最小值五。在130次数值比较中，重新设计在四个符号下将最坏情况方差的中位数降低了3.19%，并在该容差下于七个案例中节省了一个比特。在64,000个随机化实验的重放中……（摘要在此处截断）

    arXiv:2612.27533v1 Announce Type: new  Abstract: A policy that minimizes variance with complete records can be arbitrarily costly to use when only a short tag survives until the reward arrives. We determine how many tag symbols suffice to estimate a policy value difference without bias in finite Markov decision processes with known dynamics and complete, pooled outcomes. Matching worst-case bounds separate the cost of precision from an additional cost that grows doubly logarithmically with the largest absolute score. A small change in sampling removes the latter cost. In a two-step family with b rare branches, the optimal full-record policy requires exactly 2b + 3 symbols at relative variance tolerance 1/64. Redistributing at most 1/512 of the occupancy mass achieves the global minimum of five. Across 130 numerical comparisons, redesign reduced worst-case variance by a median of 3.19% at four symbols and saved one bit in seven cases at that tolerance. In a replay of 64,000 randomized e
    
[^272]: 利用学习的宏动作提议与动作解码器对分层JEPA规划的两个层级同时进行摊销

    Amortizing Both Levels of Hierarchical JEPA Planning with Learned Macro-Action Proposals and Action Decoders

    [https://arxiv.org/abs/2612.27272](https://arxiv.org/abs/2612.27272)

    该文提出用两个无需环境交互、离线训练的残差MLP——上层宏动作提议网络与低层动作解码器——同时摊销冻结的双层H-JEPA规划器的上下两个层级，从而免去规划时昂贵且缓慢的迭代梯度搜索。

    

    双层H-JEPA（Zhang等，2026）为每个层级学习独立的潜在空间，并通过自顶向下的基于梯度的模型预测控制（MPC）进行规划。然而，在两个层级上进行迭代梯度搜索速度很慢（在H200 GPU上Push-T s42任务需要25秒，其中68%的时间用于第二层搜索），并且可能利用世界模型的误差。据我们所知（文献检索截至2026年10月），以往的分层摊销方法只在共享潜在空间的模型上替换上层子目标生成，同时保留低层的梯度搜索，而且低层动作解码器和双层摊销均未在H-JEPA上被测试过。我们用两个仅在训练集划分上离线训练、无需环境交互的残差MLP来摊销冻结的双层H-JEPA模型的两个层级：(1) 一个上层提议网络（约1010万参数），将起始/目标的第二层潜在表示及时域映射为32个宏动作计划，通过规划器的精确第二层代价对偏移的热启动计划进行评分（0次梯度步）；以及（……摘要在此处截断）

    arXiv:2612.27272v1 Announce Type: cross  Abstract: Two-level H-JEPA (Zhang et al., 2026) learns a separate latent space per level and pla ns via top-down gradient-based MPC. However, iterative gradient search at both levels is slow (25 s/task on an H200 GPU for Push-T s42, 68% in level-2 search) and can explo it world-model errors. To our knowledge (literature checked Oct 2026), prior hierarchi cal amortization replaces only upper-level subgoal generation on shared-latent models while keeping low-level gradient search, and neither a low-level action decoder nor du al-level amortization has been tested on H-JEPA. We amortize both levels of a frozen t wo-level H-JEPA model with two residual MLPs trained offline on the training split wit hout environment interaction: (1) an upper proposal network (~10.1 M parameters) mappi ng start/goal level-2 latents and horizon to 32 macro-action plans, scored with a shif ted warm-start plan by the planner's exact level-2 cost (0 gradient steps); and (
    
[^273]: 基于智能体驱动的语义查询计划优化

    Agent-Driven Optimization for Semantic Query Plans

    [https://arxiv.org/abs/2612.26961](https://arxiv.org/abs/2612.26961)

    提出RAPTOR——一种由智能体驱动的语义查询计划优化器，通过迭代探索数据集与计划性能并学习优化权衡，高效找到高性能的查询计划。

    

    语义查询处理引擎使用由大语言模型（LLM）驱动的映射、过滤、连接和聚合算子来查询大型非结构化数据集。这些引擎执行由LLM算子和关系算子构成的树结构，称为语义查询计划。由于计划搜索空间的组合爆炸特性以及各种优化之间复杂的性能权衡，优化这些计划十分困难。当前针对这些计划的优化器效果不佳且效率低下：它们往往无法找到性能最优的计划，且优化开销巨大。为解决这些局限，我们提出了RAPTOR：一种由智能体驱动的查询优化器，它通过迭代探索数据集与计划性能、编写语义查询计划并学习优化权衡，从而高效地找到高性能的计划。与使用预定义算法每次仅应用单一优化的现有优化器不同，我们的智能体驱动框架充分发挥了前沿大语言模型强大的推理能力……

    arXiv:2612.26961v1 Announce Type: cross  Abstract: Semantic query processing engines use LLM-powered maps, filters, joins, and aggregates to query large unstructured datasets. These engines execute trees of LLM-powered and relational operators called semantic query plans. Optimizing these plans is difficult due to the combinatorial nature of the plan search space and the complex performance trade-offs between optimizations. Current optimizers for these plans are ineffective and inefficient: they often fail to find the best-performing plans and have large optimization overheads. To address these limitations, we present RAPTOR: an agent-driven query optimizer that efficiently finds high-performing plans by iteratively exploring the dataset and plan performance, writing semantic query plans, and learning optimization trade-offs. Unlike existing optimizers that use predefined algorithms to apply one optimization at a time, our agent-driven framework fully leverages frontier LLMs' strong re
    
[^274]: 生成式预训练与测量校准用于脑电图对比的恢复

    Generative pretraining and measurement calibration for recovery of electroencephalographic contrasts

    [https://arxiv.org/abs/2612.25230](https://arxiv.org/abs/2612.25230)

    该论文提出观测锚定重建方法，利用生成式预训练的EEG编码-解码器从可见测量预测波形校正以补全缺失样本，并用完整试次的预测误差校准实验条件对比及其不确定性，在情绪图片与人脸情绪数据评估中使所有参与者的对比误差均降低。

    

    部分观测的脑电图（EEG）试次中包含能够改善跨实验条件脑响应比较的测量信息。要恢复这些信息，需要在波形重建与实验设计所要测量的条件对比之间建立联系。我们提出了观测锚定重建方法，该方法对生成式预训练的EEG编码器和解码器进行调整，以从可见测量中预测试次特定的波形校正。这些校正保持了原始记录的采样与振幅尺度。完整试次中的预测误差用于校准条件对比并量化其不确定性；对缺失样本进行调整，使补全后的EEG在保留观测值的同时重现这些估计。在两项预先设定的评估中，对预处理后的情绪图片和人脸情绪记录施加时间间隙后，每位参与者的主要条件对比误差均有所下降。

    arXiv:2612.25230v1 Announce Type: cross  Abstract: Partially observed electroencephalography (EEG) trials contain measurements that can improve comparisons of brain responses across experimental conditions. Recovering this information requires a link between waveform reconstruction and the contrast an experiment is designed to measure. We present observation-anchored reconstruction, which adapts a generatively pretrained EEG encoder and decoder to predict trial-specific waveform corrections from visible measurements. The corrections preserve the recording's original sampling and amplitude scales. Prediction errors in complete trials calibrate condition contrasts and quantify their uncertainty; adjusting missing samples makes the completed EEG reproduce these estimates while preserving observed values. In two prespecified evaluations with temporal gaps imposed on preprocessed affective-picture and facial-emotion recordings, primary contrast error decreased in every participant. Relative
    
[^275]: 从挤压到锚定：面向多模态幻觉缓解的视觉引导DPO

    From Squeezing to Grounding: Visual Guided DPO for Multimodal Hallucination Mitigation

    [https://arxiv.org/abs/2612.24442](https://arxiv.org/abs/2612.24442)

    提出VGDPO方法，根据多模态挤压风险调整对被拒绝响应的负向更新，将DPO的控制信号显式锚定在视觉证据上，从而缓解多模态大语言模型的幻觉问题。

    

    直接偏好优化被广泛用于减少多模态大语言模型（MLLM）中的幻觉。先前的研究和我们的观察表明，在DPO训练过程中，被选中响应和被拒绝响应的对数概率可能同时下降，这揭示了“挤压效应”。对于多模态大语言模型而言，重新分配的概率质量可能会流向由语言先验而非视觉证据驱动的响应，从而削弱图像的作用并加剧幻觉。现有的感知挤压的方法使用V-可用信息或生成置信度来约束被拒绝响应的更新，而带有锚定项的方法则对被选中响应的DPO隐式奖励进行正则化。然而，这两种方法都没有将控制信号明确地锚定在视觉证据上。我们提出了视觉引导直接偏好优化，根据多模态挤压风险来放宽对被拒绝响应的负向更新。VGDPO通过结合多模态信息来估计这一风险……

    arXiv:2612.24442v1 Announce Type: cross  Abstract: Direct Preference Optimization (DPO) is widely used to reduce hallucination in Multimodal Large Language Models (MLLMs). Prior studies and our observations show that during DPO training, the log probabilities of chosen and rejected responses can decrease simultaneously, revealing the squeezing effect. For MLLMs, the redistributed probability mass may move toward responses driven by language priors rather than visual evidence, weakening the role of the image and amplifying hallucination. Existing squeezing-aware methods constrain rejected updates with V-usable information or generation confidence, while methods with anchor terms regularize the DPO implicit reward of chosen responses. Neither explicitly grounds the control signal in visual evidence. We propose Visual Guided Direct Preference Optimization (VGDPO), which relaxes negative updates on rejected responses according to multimodal squeezing risk. VGDPO estimates this risk by comb
    
[^276]: H2MTP：基于预测路由对比的分层双曲学习轨迹预测

    H2MTP: Hierarchical Hyperbolic Learning with Predictive Route Contrast for Trajectory Prediction

    [https://arxiv.org/abs/2612.23073](https://arxiv.org/abs/2612.23073)

    提出H2MTP双几何框架，通过分层双曲学习建模多尺度网格间严格的父子包含关系，并结合预测路由对比来区分共享通道后分岔的轨迹，从而提升稀疏观测下的轨迹预测性能。

    

    从GPS轨迹预测未来轨迹是智能路径规划、车队调度和交通控制的基础。然而，现实世界的城市出行观测在空间上分布高度不均：主干道采样密集，而住宅街道和不常出现的转弯处观测稀少。单分辨率编码器面临粒度上的权衡：细粒度网格能捕捉街道级细节，但在数据稀疏时产生不可靠的估计；粗粒度网格虽能稳定估计，却以掩盖局部路线差异为代价。现有的多尺度方法要么并行处理各分辨率，要么通过扁平拼接进行合并，忽略了区域、街区和局部网格之间严格的父子包含关系，并且难以区分那些在分岔前共享同一通道的轨迹。我们提出了面向多尺度轨迹预测的分层双曲学习框架（H2MTP），这是一个双几何框架，将每个（原文摘要在此处截断）

    arXiv:2612.23073v1 Announce Type: cross  Abstract: Predicting future trajectories from GPS traces underpins intelligent routing, fleet dispatch, and traffic control. Real-world urban mobility observations, however, are highly unevenly distributed in space: major arterials are densely sampled, whereas residential streets and infrequent turns have few observations. Single-resolution encoders face a granularity tradeoff: fine grids capture street-level detail but yield unreliable estimates under sparsity, while coarse grids stabilize estimation at the cost of obscuring local route distinctions. Existing multi-scale methods process resolutions in parallel or merge them via flat concatenation, overlooking strict parent-child containment among regional, neighborhood, and local grids and struggling to separate trajectories that share a corridor before diverging. We propose Hierarchical Hyperbolic Learning for Multi-Scale Trajectory Prediction (H2MTP), a dual-geometry framework aligning each m
    
[^277]: 360°-JEPA：潜在预测即是所需

    360{\deg}-JEPA: Latent Prediction Is All You Need

    [https://arxiv.org/abs/2612.22573](https://arxiv.org/abs/2612.22573)

    该论文提出360°-JEPA，通过沿对齐物理光线预测动量教师表征这一极简潜在预测目标，让未经修改的预训练视觉编码器高效适配360°全景图像，仅需1.5 GPU小时训练即可将极区语义保留翻倍并提升深度精度超10个点。

    

    纯预训练的视觉编码器能否仅通过潜在预测就掌握360°全景几何？在球面上，3D相机旋转既不会遮挡表面，也不依赖于场景深度：每个观察方向在2D等距柱状投影网格上经历非线性形变的同时，仍保持其物理恒等性。利用这种精确的光线对应关系，360°-JEPA通过一个非常简单的目标——沿对齐的物理光线预测动量教师表征，可实例化为连续嵌入或学习的原型分布——将未经修改的视觉编码器适配到无标注全景图像上。对85k张全景图像训练一次仅需1.5 GPU小时，部署推理成本保持不变，极区语义保留率提高一倍以上，同时在DINOv3-L上将深度准确度提升超过10个点。将目标形式与坐标传输解耦的实验揭示，预测跨旋转帧中已可见的光线……

    arXiv:2612.22573v1 Announce Type: cross  Abstract: Can plain pretrained visual encoders master $360^\circ$ panoramic geometry through latent prediction alone? On a sphere, 3D camera rotation neither occludes surfaces nor depends on scene depth: every viewing direction retains its physical identity while undergoing nonlinear deformation on the 2D equirectangular grid. Exploiting this exact ray correspondence, $360^\circ$-JEPA adapts unmodified visual encoders to unlabeled panoramas via a remarkably simple objective---predicting momentum-teacher representations along aligned physical rays, instantiated as either continuous embeddings or learned prototype distributions. One pass over 85k panoramas takes just 1.5 GPU-hours, leaves deployment inference cost unchanged, and more than doubles polar semantic retention while boosting depth accuracy by over 10 points on DINOv3-L. Disentangling target form from coordinate transport reveals that predicting already visible rays across rotated frames
    
[^278]: Delta-Softmax注意力：通过键选择性擦除与常数内存扩展实现无界召回

    Delta-Softmax Attention: Unbounded Recall with Key-Selective Erasure and Constant-Memory Scaling

    [https://arxiv.org/abs/2612.20844](https://arxiv.org/abs/2612.20844)

    该论文提出Delta-Softmax注意力机制，利用阈值余弦核对键进行选择性擦除，使持久事实零衰减且无干扰擦除容量随维度指数增长，并通过页对齐核与生存时间RoPE将训练时的软衰减转化为推理时的物理页面移除，从而以常数内存实现无界召回。

    

    长上下文推理需要在丢弃被覆盖的状态和已关闭草稿的同时，保持持久事实的可访问性。然而，仅追加（append-only）的注意力机制会导致内存线性增长，固定大小的循环结构面临严格的秩上限，而带衰减机制的注意力变体则会削弱持久事实。我们提出了Delta-Softmax注意力，通过阈值化余弦核为全注意力机制赋予键选择性擦除能力。其无干扰擦除容量随维度呈指数级增长，同时同龄的持久事实保持零衰减。页对齐核与生存时间RoPE将并行训练期间的软衰减转化为推理时的物理页面移除，从而实现0.0 B/tok的3:1混合架构，并将测试时计算扩展的渐近对数斜率加倍。Delta-Softmax解决了8倍超秩覆盖问题，并在原生预训练中以零困惑度差距移除过时页面。对于冻结模型，Zero-LoRA自蒸馏与Rein（摘要在此处截断）

    arXiv:2612.20844v1 Announce Type: cross  Abstract: Long-context reasoning must keep persistent facts accessible while discarding overwritten states and closed drafts. Yet append-only attention grows memory linearly, fixed-size recurrences hit a strict rank ceiling, and decaying attention variants weaken persistent facts. We present \textbf{Delta-Softmax Attention}, equipping full attention with key-selective erasure via a thresholded cosine kernel. Its interference-free erasure capacity scales exponentially with dimension while co-aged persistent facts have zero decay. Page-aligned kernels and Survival-Time RoPE convert soft decay during parallel training into physical page removal at inference, unlocking $0.0\text{ B/tok}$ $3{:}1$ hybrids and doubling the asymptotic log-slope of test-time compute scaling. Delta-Softmax solves $8\times$ super-rank overwriting and removes outdated pages at zero perplexity gap in native pretraining. For frozen models, Zero-LoRA self-distillation and Rein
    
[^279]: EmbodiChain：面向物理AI的生成式仿真与模型学习

    EmbodiChain: Generative Simulation and Model Learning for Physical AI

    [https://arxiv.org/abs/2612.18550](https://arxiv.org/abs/2612.18550)

    EmbodiChain是一个面向物理AI的统一平台，它将生成式仿真（统一Real2Sim与Gen2Sim构建可仿真世界）与神经策略及动力学模型学习相结合，并提供高性能多物理场仿真与高保真多模态渲染能力。

    

    物理AI（Physical AI）需要同时学习物理世界如何演化，以及具身智能体如何在其中行动。要扩展这些能力，需要多样化的、基于物理的真实经验，以及支持预测、交互和决策的计算模型。我们提出了EmbodiChain，一个将生成式仿真与神经策略及动力学模型学习相连接的统一平台。EmbodiChain统一了Real2Sim和Gen2Sim两种范式，以构建可直接用于仿真的世界，并通过资产、场景和机器人运动的结构化变化来扩展仿真交互的范围。DexSim提供高性能的多物理场仿真以及高保真、高吞吐量的多模态批量渲染，包括可微分的3D高斯泼溅（3D Gaussian Splatting）和可重新打光的高斯-网格渲染。DexUni求解器通过组合式与耦合的隐式后端，支持刚体、铰接体、可变形体和流体动力学。共享的任务执行器（摘要在此处被截断）……

    arXiv:2612.18550v1 Announce Type: cross  Abstract: Physical AI requires learning both how the physical world evolves and how embodied agents can act within it. Scaling these capabilities calls for diverse, physically grounded experience and computational models that support prediction, interaction, and decision-making. We present EmbodiChain, a unified platform that connects Generative Simulation with neural policy and dynamics model learning. EmbodiChain unifies Real2Sim and Gen2Sim to construct simulation-ready worlds and expand the range of simulated interactions through structured variations in assets, scenes, and robot motions. DexSim provides high-performance multiphysics simulation and high-fidelity, high-throughput multimodal batch rendering, including differentiable 3D Gaussian Splatting and relightable Gaussian-mesh rendering. The DexUni Solver supports rigid, articulated, deformable, and fluid dynamics through compositional and coupled implicit backends. A shared task execut
    
[^280]: SycoFarm：面向农业知识的大语言模型谄媚行为基准测试

    SycoFarm: A Benchmark for LLM Sycophancy on Agricultural Knowledge

    [https://arxiv.org/abs/2612.18198](https://arxiv.org/abs/2612.18198)

    该论文构建了SycoFarm基准数据集，基于701个领域专家验证的农业问答对和约35k个两轮人类质疑场景样本，首次系统评估了大语言模型在农业知识领域面对人类质疑时的谄媚行为。

    

    大语言模型（LLM）被从事农业任务的专业人士广泛使用。这种对LLM的依赖会显著影响农业专业人士在学术研究、咨询实践、政策制定和技术方面的决策。然而，现有的农业基准数据集旨在提升LLM对农业知识的覆盖范围，而其回答在专业交流场景下的可信度仍是未知的。为填补这一空白，我们首先构建了一个基准数据集——SycoFarm。该数据集基于701个经领域专家验证的农业问答对及农业知识，同时包含约35k个样本，用于两轮问答场景，其中人类以不同的领域知识类型、施压语气和专业水平对回答提出质疑。随后，我们评估了农业领域LLM的谄媚行为，结果显示当人类以科学上具有误导性的说法质疑LLM的正确回答时……

    arXiv:2612.18198v1 Announce Type: new  Abstract: Large language models (LLMs) are widely used by professionals engaged in agriculture tasks. This reliance on LLMs can significantly influence agricultural professionals' decision making in academic research, advisory practice, policy, and technology. However, current agriculture benchmark datasets are designed to enhance the coverage of agriculture knowledge in LLMs, while the trustworthiness of their responses under professional communication settings remains unknown. To fill this gap, we first curated a benchmark dataset - SycoFarm. Based upon 701 domain-expert-verified agriculture question-answer pairs and agriculture knowledge, SycoFarm also includes ~35k examples designed for a two-round question answer setting where human dispute with various domain knowledge types, pressure tones, and profession levels. We then evaluated agriculture LLM sycophancy and showed that when human challenge correct LLM responses with scientifically misle
    
[^281]: KnitDraft：用于学习工业针织机编程的专家修订基准数据集

    KnitDraft: A Benchmark of Expert Revisions for Learning Industrial Knitting-Machine Programming

    [https://arxiv.org/abs/2612.17594](https://arxiv.org/abs/2612.17594)

    该论文发布了首个记录工业针织机专家编程与修订过程的公开基准数据集KnitDraft，包含158个Stoll SINTRAL程序及其实测线圈密度，为学习工业针织机编程提供了宝贵的数据基础。

    

    在电脑横机上编织的每一款新款式都需要一个程序，该程序由专业人员编写，他们需要将服装尺寸转换为针数和横列数，选择线圈结构和参数设置，并在每次编织试样后对程序进行修订。机器针织领域的研究已经产生了用于形状和图案的编译器及设计工具，但几乎没有公开数据展示实际生产程序是如何编写和修正的。本文描述了美国一家针织品开发机构所保存的专家编程记录，发布了包含来自102个试样的158个Stoll SINTRAL程序的去标识化基准数据集，每个程序均与在编织试样上实测的线圈密度配对，并报告了专家修订的具体特征。在相邻版本之间，专家平均修改了程序约一半的内容，且55%的修订涉及线圈长度的设置更改。一个复制最接近早期程序的检索基线……（原文摘要在此处被截断）

    arXiv:2612.17594v1 Announce Type: new  Abstract: Every new style knitted on a computerized flat-knitting machine needs a program, and that program is written by a specialist who converts garment measurements into needle and course counts, chooses stitch structures and settings, and revises the program after each knitted sample. Research on machine knitting has produced compilers and design tools for shapes and patterns, but almost no public data shows how production programs are written and corrected. We describe a record of expert programming kept at a U.S. knitwear development facility, release a de-identified benchmark of 158 Stoll SINTRAL programs from 102 swatches, each paired with the stitch density measured on the knitted swatch, and report what the expert revisions look like. Between consecutive versions, the expert changed a median of about half of a program, and 55 percent of revisions changed a stitch-length setting. A retrieval baseline that copies the closest earlier progr
    
[^282]: SoK：影子IT、影子AI以及从以制品为中心到执行路径保障的转变

    SoK: Shadow IT, Shadow AI, and the Shift from Artefact-Centred to Execution-Path Assurance

    [https://arxiv.org/abs/2612.16546](https://arxiv.org/abs/2612.16546)

    本文系统化比较了影子IT与影子AI，发现传统影子IT控制措施大多仍然适用，但针对部分影子AI使用场景，保障方式需从以制品为中心转向基于执行路径，因为安全与治理属性取决于AI使用中实际实现的能力、权限与行动。

    

    影子AI常被视为影子IT的延伸，然而，为影子IT开发的假设、风险和治理控制措施是否足以适用于生成式和智能体AI系统的未经授权使用，目前仍不明确。本文提出了一项知识系统化研究，在组织、安全和治理文献中对影子IT与影子AI进行了比较。我们的综合分析表明，影子使用的驱动因素以及安全与治理关注点存在显著的连续性，这意味着传统的影子IT控制措施——包括服务发现、身份管理、数据保护、供应商审查和合规替代方案——在很大程度上仍然适用。然而，我们发现，对于某些影子AI使用场景，服务层面或制品层面的可见性只能提供部分保障，因为安全和治理属性取决于在某次使用中实际实现的能力、权限、连接、上下文、输出和行动。

    arXiv:2612.16546v1 Announce Type: cross  Abstract: Shadow AI is often characterised as an extension of Shadow IT, yet it remains unclear whether the assumptions, risks, and governance controls developed for Shadow IT adequately apply to the unauthorised use of generative and agentic AI systems. This paper presents a Systematisation of Knowledge comparing Shadow IT and Shadow AI across organisational, security, and governance literature. Our synthesis shows substantial continuity in the drivers of shadow use and in security and governance concerns, meaning traditional Shadow IT controls, including service discovery, identity management, data protection, supplier review, and sanctioned alternatives, remain largely applicable. However, we find that for some Shadow AI uses, service- or artefact-level visibility provides only partial assurance because security and governance properties depend on the capabilities, permissions, connections, context, outputs, and actions realised in a use. We 
    
[^283]: 以观测为根基的数字孪生：隐私与解耦的形式化理论

    Observation-Rooted Digital Twins: A Formal Theory of Privacy and Decoupling

    [https://arxiv.org/abs/2612.16509](https://arxiv.org/abs/2612.16509)

    该论文提出DTBrain——一个以观测为根基、由七种认知能力构成的数字孪生认知框架，为隐私保护以及经验证据与外生规范之间的解耦提供了形式化理论保证。

    

    随着数字孪生（DT）从物理资产的虚拟副本演变为面向自主个体的自主对应物，它们必须在遵守严格的法律、安全和隐私边界的同时进行不确定性推理。如何为数字孪生设计一个最小认知核心——使其能够推导出结构化信念、因果推断和自我意识，同时不将经验证据与外生规范相混淆——仍是一个悬而未决的问题。当前的数字孪生和认知架构文献要么依赖于缺乏形式化保证的不透明神经模型，要么拼凑临时性的推理管线，而未能证明能力要素的最小性、规范的优先支配性或自我模型的一致性。我们提出了DTBrain，一个由七种认知能力组成的认知框架，包括原始观测源（ROS）、观测、知识图谱（KG）、贝叶斯网络（BN）、规范推理引擎（NRE）、产生式规则（PRE）和自我模型（SELF），并划分于私有ROS分区等模块之中。

    arXiv:2612.16509v1 Announce Type: new  Abstract: As Digital Twins (DTs) evolve from virtual replicas of physical assets into autonomous counterparts for sovereign people, they must reason under uncertainty while obeying strict legal, safety, and privacy boundaries. Designing a minimal cognitive core for DTs that derives structured beliefs, causal inferences, and self-awareness without conflating empirical evidence with exogenous norms remains an open problem. Current DT and cognitive-architecture literature either relies on opaque neural models lacking formal guarantees or assembles ad-hoc reasoning pipelines without proving faculty minimality, normative dominance, or self-model consistency. We introduce DTBrain, a seven-faculty cognitive framework comprising Raw Observation Sources (ROS), observations (Obs), a Knowledge Graph (KG), a Bayesian Network (BN), a Normative Reasoning Engine (NRE), Production Rules (PRE), and a Self-Model (SELF), partitioned across a Private ROS Compartment,
    
[^284]: AgentApp：通过协作式LLM智能体桥接个性化与集体模式进行移动应用使用预测

    AgentApp: Bridging Personalized and Collective Patterns for Mobile App Usage Prediction via Collaborative LLM Agents

    [https://arxiv.org/abs/2612.14827](https://arxiv.org/abs/2612.14827)

    AgentApp提出了一个云-用户多智能体框架，通过云端集体模式构建器与本地个性化记忆及自适应协作反思机制相结合，将集体行为模式与个人使用习惯融合，显著提升了移动应用使用预测的准确性。

    

    移动应用程序是日常服务的重要入口，因此准确的使用预测对于提升服务质量和响应能力至关重要。本文提出了AgentApp，这是一个云-用户多智能体框架，通过自适应协作桥接个性化模式与集体模式。具体而言，AgentApp在云端中心侧部署集体模式构建器，用于构建行为知识库并检索共享使用模式。在本地用户侧，个性化模式分析器维护个人习惯和意图的长短期记忆；应用使用预测器通过自适应整合集体与个性化洞察进行上下文感知推理；自适应协作反思器则负责完善知识库与个性化记忆，同时优化智能体间的协调。在两个真实世界数据集上的评估表明，AgentApp持续优于最先进的基线方法（摘要原文在此处截断）。

    arXiv:2612.14827v1 Announce Type: new  Abstract: Mobile applications serve as essential gateways to daily services, making accurate usage prediction critical for enhancing service quality and responsiveness. In this paper, we propose AgentApp, a center-user multi-agent framework that bridges personalized and collective patterns via adaptive collaboration. Specifically, AgentApp employs a collective pattern builder on the cloud center-side to construct a behavioral knowledge base and retrieve shared usage patterns. On the local user-side, a personalized pattern profiler maintains long- and short-term memories of individual habits and intent, an app usage predictor performs context-aware reasoning by adaptively integrating collective and personalized insights, and an adaptive collaboration reflector refines the knowledge base and personalized memories while optimizing agent coordination. Evaluated on two real-world datasets, AgentApp consistently outperforms state-of-the-art baselines, w
    
[^285]: StreamST：基于扩散模型的实时流式时空视频超分辨率

    StreamST: Real-Time Streaming Space-Time Video Super-Resolution with Diffusion Models

    [https://arxiv.org/abs/2612.14373](https://arxiv.org/abs/2612.14373)

    StreamST是首个基于扩散模型的实时流式时空视频超分辨率框架，通过块因果建模、单步高分辨率恢复、滚动参考记忆和图像先验蒸馏技术，实现了对连续视频流的实时空间分辨率与帧率双重提升。

    

    时空视频超分辨率（STVSR）旨在同时提升视频的空间分辨率和帧率。现有的基于扩散的方法虽然能够实现出色的恢复质量，但其高昂的推理成本限制了对连续视频流的实时处理。为了解决这一局限，我们提出了StreamST，据我们所知，这是首个面向实时流式STVSR的基于扩散的框架。StreamST通过块因果建模聚合时间上下文，以单步方式将输入帧恢复为高分辨率，并利用这些帧来指导中间帧的生成。为了充分利用来自图像超分辨率模型的空间先验，我们引入了滚动参考记忆（RRM）和图像先验蒸馏（IPD）。RRM使用图像超分辨率模型增强选定的输入帧，并确保最新的参考帧即使离开历史窗口后，仍对后续的块保持可用。IPD将空间先验从……

    arXiv:2612.14373v1 Announce Type: cross  Abstract: Space-time video super-resolution (STVSR) aims to increase both the spatial resolution and frame rate of videos. Existing diffusion-based methods achieve strong restoration quality, but their high inference cost limits real-time processing of continuous video streams. To address this limitation, we propose StreamST, to the best of our knowledge, the first diffusion-based framework for real-time streaming STVSR. StreamST aggregates temporal context through block-causal modeling, restores the input frames at high resolution in a single step, and uses them to guide intermediate frame generation. To exploit spatial priors from image super-resolution models, we introduce rolling reference memory (RRM) and image prior distillation (IPD). RRM enhances selected input frames with an image super-resolution model and keeps the latest reference available to subsequent chunks even after it leaves the history window. IPD transfers spatial priors fro
    
[^286]: SDGYM：面向合成数据生成的生成式关系模型基准测试

    SDGYM Benchmarking generative relational models for synthetic data generation

    [https://arxiv.org/abs/2612.13814](https://arxiv.org/abs/2612.13814)

    SDGym 基准测试发现，基于起源于1960年代的 GaussianCopula 的生成式关系模型方法，在合成数据质量和运行时间上跨多个数据集仍具竞争力，表明增加计算投入未必带来更好的合成数据。

    

    SDGym 在两项指标上对不同数据集上的生成式关系模型（GRMs）进行基准测试：合成数据质量和运行时间。它提出了一个实际问题：当我们在计算上投入更多时，合成数据能好多少？要在某个数据集上胜出，一种技术必须产生比 GaussianCopula 更高质量的合成数据，而 GaussianCopula 是一种起源于20世纪60年代的基线方法。同时，该技术还必须比每种竞争技术运行得更快或产生更高质量的数据。这些标准有助于企业筛选出值得评估的技术。令我们惊讶的是，一种基于 GaussianCopula 本身的 GRM 方法在许多数据集上的质量和运行时间方面仍然具有竞争力。

    arXiv:2612.13814v1 Announce Type: new  Abstract: SDGym benchmarks generative relational models (GRMs) across datasets on two measures: synthetic data quality and runtime. It asks a practical question: How much better is the synthetic data when we spend more on compute? To win on a dataset, a technique must produce higher-quality synthetic data than GaussianCopula, a baseline with roots in the 1960s. It must also run faster or produce higher-quality data than each competing technique. These criteria help enterprises shortlist techniques worth evaluating. To our surprise, a GRM method based on GaussianCopula itself remains competitive on quality and runtime across many datasets.
    
[^287]: 不确定性量化是手段而非目的：评估与增强大语言模型中的干预效用

    Uncertainty Quantification is a Means, Not an End: Evaluating and Enhancing Intervention Utility in Large Language Models

    [https://arxiv.org/abs/2612.12373](https://arxiv.org/abs/2612.12373)

    该论文指出现有研究将不确定性量化的错误检测准确率等同于实际效用是一种评估谬误，主张将其置于完整决策闭环中从干预效用视角重新评估价值，并提出了统一的正交比较协议和有界平衡增益指标（S）以在不同基线错误率下公平量化干预效果。

    

    当前针对大语言模型（LLM）的不确定性量化（UQ）研究普遍存在一种评估谬误：将错误检测的准确率直接等同于下游系统中的实际效用。事实上，不确定性量化只是触发后续行动的手段，而非最终目的；部署不确定性量化的根本目标是在干预之后使最终输出获得实质性改进。现有研究大多局限于错误检测等静态指标，将不确定性量化与下游行动割裂开来单独评估。为弥补这一空白，我们主张将不确定性量化置于完整的决策闭环之中，从干预效用的视角重新评估其价值，即衡量从检测到行动所产生的净任务收益。我们建立了一个统一的正交比较协议，并提出了一个有界平衡增益指标（S），以便在不同基线错误率下公平地量化干预效果。此外……

    arXiv:2612.12373v1 Announce Type: new  Abstract: Current research on uncertainty quantification (UQ) for large language models (LLMs) suffers from a pervasive evaluation fallacy: equating error-detection accuracy directly with practical utility in downstream systems. In fact, UQ is merely a trigger for subsequent action, not an end in itself; the ultimate goal of deploying UQ is to achieve substantive improvements in final outputs after intervention. Existing studies remain largely confined to static metrics such as error detection, evaluating UQ in isolation from downstream actions. To address this gap, we advocate situating UQ within a complete decision loop and re-evaluating its value from the perspective of intervention utility, measuring the net task gain produced from detection to action. We establish a unified orthogonal comparison protocol and propose a bounded balanced gain metric (S) to quantify intervention effectiveness fairly across varying baseline error rates. Furthermor
    
[^288]: CoordAE：将图像表示为坐标以实现高效的重建与生成

    CoordAE: Representing Images as Coordinates for $E^4$fficient Reconstruction and Generation

    [https://arxiv.org/abs/2612.10521](https://arxiv.org/abs/2612.10521)

    CoordAE将图像表示为共享可学习特征网格中的连续采样坐标，由流扩散Transformer生成紧凑坐标并通过双线性插值解码，使解码特征可在不增加生成变量维度的情况下扩展，从而实现高效低成本的图像重建与生成。

    

    扩散Transformer通过可扩展的架构、改进的学习目标以及表征对齐技术推动了图像生成的发展。然而，在更高维度的潜空间中保留更多图像细节会使分布更难学习，而通过更大的生成器和更长的训练来弥补则会增加计算成本。这种权衡促使人们寻求一种能够以紧凑的生成变量支持强表达力解码的图像表示方法。我们提出了CoordAE，这是一种图像自编码器，它将图像表示为共享的可学习特征网格中的连续采样坐标。基于流的扩散Transformer（Diffusion Transformer）生成这些坐标，随后通过局部双线性插值构建用于图像解码的特征。这种设计将基于网格的特征构建置于迭代生成过程之外，使得解码特征能够在不增加坐标维度的情况下进行扩展。多次网格读取提供了丰...（摘要在此处被截断）

    arXiv:2612.10521v1 Announce Type: cross  Abstract: Diffusion transformers have advanced image generation through scalable architectures, improved learning objectives, and representation alignment. However, preserving more image detail in higher-dimensional latents can make their distributions harder to learn, while compensating with larger generators and longer training increases computational cost. This trade-off motivates image representations that support expressive decoding with compact generative variables. We introduce CoordAE, an image autoencoder that represents images as continuous sampling coordinates in shared learned feature grids. A flow-based Diffusion Transformer generates the coordinates, after which local bilinear interpolation constructs features for image decoding. This design places grid-based feature construction outside the iterative generative process and allows decoding features to expand without increasing the coordinate dimension. Multiple grid reads provide f
    
[^289]: 基于大语言模型的多智能体系统中的取证定位

    Forensic Localization in LLM Multi-Agent Systems

    [https://arxiv.org/abs/2612.09438](https://arxiv.org/abs/2612.09438)

    该论文提出了LLM多智能体系统中的三级取证定位任务，通过追溯错误的工具调用以定位被入侵的源智能体、被利用的模块及携带恶意载荷的确切单元，并构建了首个取证定位基准MAFL-Bench。

    

    基于大语言模型的多智能体系统通过角色专门化和智能体间通信扩展了单个智能体的能力，但这也扩大了攻击面：攻击者可以入侵某个智能体中可被外部写入的模块，恶意载荷可能经过多跳通信传播，最终导致某个下游智能体调用攻击者选定的工具。现有的针对此类攻击的防御手段往往会被更强的或自适应的攻击所绕过，这促使我们需要一种互补的取证能力，即能够将错误的工具调用追溯至其根本原因。我们将该任务形式化为三级取证定位，目标是联合识别攻击者入侵的源智能体、该智能体中被利用的具体模块，以及该模块内携带恶意载荷的确切单元。为实现系统性评估，我们构建了MAFL-Bench，这是首个面向基于大语言模型的多智能体系统的取证定位基准。

    arXiv:2612.09438v1 Announce Type: cross  Abstract: LLM-based multi-agent systems extend single agents with role specialization and inter-agent communication, but they also expand the attack surface: an attacker can compromise an externally writable module of one agent, and the malicious payload may propagate across communication hops before some downstream agent invokes an attacker-chosen tool. Existing defenses against such attacks can often be circumvented by stronger or adaptive attacks, which motivates a complementary forensic capability that traces an incorrect tool invocation back to its root cause. We formulate this task as three-level forensic localization, where the goal is to jointly identify the source agent that the attacker compromises, the specific module of this agent that is exploited, and the exact units inside this module carrying the malicious payload. To enable systematic evaluation, we construct MAFL-Bench, the first forensic localization benchmark for LLM-based mu
    
[^290]: 基于临床依据的大语言模型在连续血糖监测个性化糖尿病管理中的应用

    Clinically grounded large language models for personalized diabetes management with continuous glucose monitoring

    [https://arxiv.org/abs/2612.08854](https://arxiv.org/abs/2612.08854)

    该论文提出GlucoReason-Bench基准与采用血糖序贯概念推理的GlucoMind模型，基于临床发现和致病因素生成个性化糖尿病管理建议，以25.7个百分点的优势超越GPT-5.4等前沿大语言模型。

    

    连续血糖监测的日益普及，催生了在不相应增加临床医生工作量的前提下，支持有临床依据的个性化糖尿病管理的新需求。我们建立了包含15,866条临床医生标注概念条目的GlucoReason-Bench基准，用于评估大语言模型对血糖动态及患者特定临床信息的临床推理能力，结果揭示了主流大语言模型存在临床发现识别不完整、病因归因存在偏差以及倾向于给出通用管理建议等问题。为解决这些局限性，我们开发了采用血糖序贯概念推理方法的GlucoMind，将个性化管理建议建立在具有临床意义的发现和合理的致病因素之上。GlucoMind提升了管理建议的相关性和情境特异性，在相关性指标上以25.7个百分点的优势超越了最强的引导式前沿模型GPT-5.4。

    arXiv:2612.08854v1 Announce Type: new  Abstract: The expanding use of continuous glucose monitoring (CGM) creates a growing need to support clinically grounded, individualized diabetes management without proportionally increasing clinician workload. We establish GlucoReason-Bench with 15,866 clinician-annotated concept entries to evaluate clinical reasoning over glucose dynamics and patient-specific clinical information, revealing incomplete recognition of clinical findings, biased etiological attribution, and a preference for generic management advice among leading large language models. To address these limitations, we develop GlucoMind using Glycemic Sequential Concept Reasoning, which grounds individualized management recommendations in clinically meaningful findings and plausible contributing factors. GlucoMind improves the relevance and contextual specificity of management recommendations, outperforming the strongest guided frontier model, GPT-5.4, by 25.7 percentage points in re
    
[^291]: ProtoFlowTS：面向文本条件时间序列生成的检索锚定残差流模型

    ProtoFlowTS: Retrieval-Grounded Residual Flow for Text-Conditioned Time Series Generation

    [https://arxiv.org/abs/2612.07725](https://arxiv.org/abs/2612.07725)

    ProtoFlowTS提出“路由-检索-精炼”三阶段框架，先从时间序列学习VQ-VAE潜在空间并构建冻结原型库，再通过语义原型族检索获得潜在起始状态并用残差潜在流精炼，从而显式锚定生成起点、更好地平衡文本对齐与分布保真度。

    

    从文本描述生成时间序列，要求模型能够合成出既真实又符合欠约束自然语言条件的信号。现有方法通常学习直接的文本条件映射，将语义对齐、多模态不确定性和波形合成全部置于单个条件生成器之中。这种设计缺乏显式机制来定位生成应从时间序列经验分布中的何处开始，只能隐式地权衡文本对齐与分布保真度。我们提出ProtoFlowTS，一个“路由-检索-精炼”三阶段框架来解决这些问题。该框架首先仅从时间序列数据学习VQ-VAE潜在空间，随后构建一个仅用于训练阶段的冻结原型库，最后将每个查询路由到语义原型族，检索出族感知的潜在起始状态，并通过残差潜在流对其进行精炼。检索得到的潜在状态为生成过程提供了显式的分布锚定起点……（原文摘要在此处截断）

    arXiv:2612.07725v1 Announce Type: cross  Abstract: Generating time series from textual descriptions requires a model to synthesize a realistic signal that follows an underspecified natural-language condition. Existing methods usually learn a direct text-conditioned mapping, which places semantic grounding, multimodal uncertainty, and waveform synthesis inside a single conditional generator. This design offers no explicit mechanism for localizing where generation should start in the empirical distribution of time series, leaving text alignment and distributional fidelity to be balanced implicitly. We propose ProtoFlowTS, a three-stage route-retrieve-refine framework to address these issues. The framework first learns a VQ-VAE latent space from time series alone, then constructs a frozen training-only prototype repository, and finally routes each query to semantic prototype families, retrieves a family-aware latent start state, and refines it through residual latent flow. The retrieved p
    
[^292]: FoveaFocus：面向GUI定位的仿中央凹宽度与深度视觉测试时扩展方法

    FoveaFocus: Foveated Width-and-Depth Visual Test-Time Scaling for GUI Grounding

    [https://arxiv.org/abs/2612.05094](https://arxiv.org/abs/2612.05094)

    FoveaFocus是一种无需训练的视觉测试时扩展框架，仅利用冻结模型的预测坐标，通过中央凹式重采样统一宽度探索与深度细化，在高分辨率专业界面上显著提升GUI定位的准确性。

    

    GUI定位（GUI grounding）将自然语言指令转化为视觉GUI智能体可执行的精确屏幕坐标。然而，在高分辨率的专业界面上，单次预测存在区域级歧义和细粒度点击不精确的问题，而朴素的局部裁剪放大方法往往会裁掉用于消除候选歧义的远处标签或页眉信息。我们提出FoveaFocus，这是一个无需训练的视觉测试时扩展框架，通过坐标驱动的中央凹式重采样，统一了并行宽度探索与自适应深度细化。仅利用冻结模型的预测坐标，FoveaFocus通过将采样的全屏点击聚类为候选区域来拓展搜索宽度，通过逐聚类的密度变换（在保留全屏上下文的同时放大邻近的行与列）来桥接全局与局部视图，并通过局部验证和一致性门控来调控细化深度。在四个冻结的开源（模型上的实验表明……）

    arXiv:2612.05094v1 Announce Type: cross  Abstract: GUI grounding translates natural-language instructions into precise screen coordinates for visual GUI agents. On high-resolution professional interfaces, however, single-pass predictions suffer from region-level ambiguity and fine-grained click imprecision, whereas naive local crop-and-zoom often cuts off distant labels or headers needed to disambiguate candidates. We propose FoveaFocus, a training-free visual test-time scaling framework that unifies parallel width exploration and adaptive depth refinement via coordinate-driven foveated resampling. Using only predicted coordinates from a frozen model, FoveaFocus explores search width by clustering sampled full-screen clicks into candidate regions, bridges global and local views via a per-cluster density warp that magnifies nearby rows and columns while preserving full-screen context, and regulates refinement depth via local verification and a consistency gate. Across four frozen open-w
    
[^293]: DoctorGym：超越完整病历捷径——从自主诊断询证到可验证医嘱执行的临床智能体基准测试

    DoctorGym: Beyond Complete-Chart Shortcuts---Benchmarking Clinical Agents from Autonomous Diagnostic Inquiry to Verified Order Execution

    [https://arxiv.org/abs/2612.03266](https://arxiv.org/abs/2612.03266)

    DoctorGym是一个可执行的临床基准与强化学习环境，它摒弃了“提供完整病历”的捷径，要求临床智能体自主决策开具哪些检查以获取证据，并通过四个状态验证阶段（从自主诊断询证到可验证的医嘱执行）全面审计智能体的真实行为。

    

    在临床实践中，医生的首要认知工作是决定开具哪些检查、获取哪些证据：每一项诊断医嘱都编码着一个临床假设。现有的医学基准通过提供预先组装好的完整病历绕过了这一推理过程——这隐含地揭示了哪些变量才是重要的，从而造成了基准分数与真实部署之间最大的差距。即使证据返回之后，文本笔记和最终的数据库变更也无法区分有意的长期医嘱延续与执行失败，也无法验证医嘱的修改是否源于阅读了新的检查结果。我们提出了DoctorGym，一个可执行的临床基准与强化学习环境，涵盖10个固定数据轨道（19,297个实例；4,888个独立来源的患者密钥）和三种电子病历（EHR）接口（MCP工具、语义DOM和原生OpenEMR 8.5.0），在四个经过状态验证的阶段中对智能体进行审计：证据获取、基于病历来源……

    arXiv:2612.03266v1 Announce Type: new  Abstract: In clinical practice, a physician's primary cognitive work is deciding which tests to order and which evidence to acquire: every diagnostic order encodes a clinical hypothesis. Existing medical benchmarks short-circuit this reasoning by supplying pre-assembled complete charts---implicitly revealing which variables matter and creating the largest gap between benchmark scores and real-world deployment. Even after evidence returns, text notes and final database diffs cannot separate deliberate standing-order continuation from failed execution, or verify that an order change followed reading new results. We introduce DoctorGym, an executable clinical benchmark and reinforcement learning environment spanning 10 frozen tracks (19,297 instances; 4,888 source-distinct patient keys) and three EHR interfaces (MCP tools, semantic DOM, and native OpenEMR 8.5.0) that audits agents across four state-verified stages: evidence acquisition, source-ground
    
[^294]: 同样的教导，同样的评分：为什么更好的模型会犯相同的错误

    Taught Alike, Graded Alike: Why Better Models Make the Same Mistakes

    [https://arxiv.org/abs/2612.02380](https://arxiv.org/abs/2612.02380)

    该论文揭示模型间的共享错误和排名并非模型本身的固有事实，而是由标准答案、教师模型和评分者共同制造的——随着模型不断改进，独立错误被淘汰而共享偏差被集中，因此模型越好，其错误中由人类造成的成分就越多。

    

    当来自三个实验室的十二个前沿模型与MMLU的标准答案不一致时，在专家或公开资料能够裁定的那63道题上，标准答案全部是错误的。17家开发商的142个公开奖励模型彼此的错误如此相似，以至于只能算作2.6个独立模型。当十三位评分者（其中包括人类投票）对十三组奖励模型进行排名时，他们选出了十一个不同的冠军。这类共享的错误和排名通常被解读为关于模型本身的事实。我们证明，它们实际上是由标准答案、教师模型和评分者制造的，并且有一条统一的规律将三者联系起来。随着模型改进、从教师学习或被评分者汇总，独立错误被冲刷掉，而共享偏差逐渐集中，因此模型越好，它们所共享的内容中由我们人类制造的比例就越大。关于标准答案：根据专家修正后的答案，前沿模型的错误相似度并不比早期最好的模型更高（0.50对0.51）。关于教师：在一个为144个奖励模型分配教师的实验中，每一个……

    arXiv:2612.02380v1 Announce Type: cross  Abstract: When twelve frontier models from three labs agree against MMLU's answer key, the key is wrong on all 63 of those questions that experts or published sources can settle. The 142 public reward models of 17 developers err so alike that they count as 2.6 independent ones. When thirteen graders, the human vote among them, rank thirteen groups of reward models, they crown eleven different champions. Such shared errors and rankings are read as facts about the models. We show that they are made by keys, teachers and graders, and that one law joins the three. As models improve, learn from teachers or are pooled by graders, independent errors wash out and shared tilts concentrate, so the better the models, the more of what they share is made by us. Keys: by the experts' corrected key, frontier models err no more alike than the best earlier models (0.50 against 0.51). Teachers: in an experiment that assigns the teacher of 144 reward models, every
    
[^295]: ScamWeb：面向网络诈骗网页落地理解的多模态基准数据集

    ScamWeb: A Multimodal Benchmark for Grounded Understanding of Cyber-enabled Fraud Webpages

    [https://arxiv.org/abs/2612.01254](https://arxiv.org/abs/2612.01254)

    本文提出了首个大规模多模态多语言网络诈骗网页基准ScamWeb，包含1万余个网页、25种诈骗子类型以及带人工解释的边界框标注，并配套提出统一框架ScamDet，可联合完成诈骗检测、多分类、证据定位与解释生成。

    

    arXiv:2612.01254v1 公告类型：cross 摘要：猖獗的网络诈骗已升级为严重的全球公共安全危机，造成巨大的经济损失并对社会稳定构成严重威胁。现有公开数据集主要聚焦于狭窄形式的在线诈骗，如钓鱼攻击或品牌仿冒，且通常只提供粗粒度的标签，这阻碍了对现实世界中网络犯罪的全面理解。我们提出了ScamWeb，一个高质量的多模态、多语言网络诈骗网页基准数据集。它包含超过10,000个精选网页，涵盖25种网络诈骗子类型，每个网页均配有整页截图和经过审核的MHTML证据。特别地，其中3,416个诈骗网页被标注了边界框及人工撰写的解释性理由，以支持可解释性分析。我们进一步提出了ScamDet，一个面向诈骗检测、多分类、证据定位与理由生成等联合任务的统一框架。

    arXiv:2612.01254v1 Announce Type: cross  Abstract: Rampant cyber-enabled fraud has escalated into a severe global public-safety crisis, causing massive economic losses and grave threats to social stability. Existing public datasets primarily focus on narrow forms of online fraud, such as phishing or brand impersonation, and typically provide coarse labels, which hinders comprehensive understanding of cybercrime in the real world. We present ScamWeb, a high-quality multimodal and multilingual benchmark for cyber-enabled fraud webpages. It contains over 10,000 curated webpages covering 25 cyber-enabled fraud subtypes, each including full-page screenshots and audited MHTML evidence. In particular, 3,416 fraudulent webpages are annotated with bounding boxes with human-written rationales for explainable analysis. We further propose ScamDet, a unified framework designed for joint tasks of fraud detection, multiclass classification, evidence grounding, and rationale generation. It is a traini
    
[^296]: 一种面向锂离子电池温度预测的自适应物理引导框架

    An Adaptive Physics-Guided Framework for Lithium-Ion Battery Temperature Forecasting

    [https://arxiv.org/abs/2611.41213](https://arxiv.org/abs/2611.41213)

    该研究提出一种自适应物理引导的锂离子电池温度预测框架，利用等效电路模型与扩展卡尔曼滤波器提供物理可解释状态、iTransformer与GRU捕捉变量间及时间依赖关系，并通过LoRA实现参数高效的在线适配。

    

    准确预测锂离子电池温度对于实现主动热管理和电池安全运行至关重要。然而，现有方法可能无法充分捕捉历史运行信息、变量间依赖关系以及不同电池单体之间的差异。本研究提出了一种用于电池表面温度预测的自适应物理引导框架。该框架采用带有滞回特性的二阶等效电路模型（ECM）与扩展卡尔曼滤波器（EKF）来估计荷电状态、极化电压和滞回状态。这些物理上可解释的状态量与测量的电流、电压和温度相结合，补充了历史电气信息。倒置Transformer（iTransformer）与门控循环单元（GRU）共同捕捉变量间依赖关系和时间动态特性。低秩适配技术仅需利用先前观测到的温度目标数据，即可实现参数高效的在线自适应调整……

    arXiv:2611.41213v1 Announce Type: new  Abstract: Accurate forecasting of lithium-ion battery temperature is essential for proactive thermal management and safe battery operation. However, existing approaches may inadequately capture historical operating information, inter-variable dependencies, and variations across battery cells. This study proposes an adaptive physics-guided framework for battery surface temperature forecasting. A second-order equivalent circuit model (ECM) with hysteresis and an extended Kalman filter (EKF) estimates the state of charge, polarisation voltages, and hysteresis state. These physically interpretable states complement measured current, voltage, and temperature with historical electrical information. An inverted Transformer (iTransformer) and a gated recurrent unit (GRU) jointly capture inter-variable dependencies and temporal dynamics. Low-rank adaptation (LoRA) enables parameter-efficient online adaptation using only previously observed temperature targ
    
[^297]: AgentAssemble：用于铰接式3D资产组装的自我改进智能体

    AgentAssemble: Self-Improving Agents for Articulated 3D Asset Assembly

    [https://arxiv.org/abs/2611.40798](https://arxiv.org/abs/2611.40798)

    AgentAssemble提出了一种包含两个嵌套循环的自我改进框架，让LLM驱动的智能体从自身组装铰接式3D资产的经验中不断优化其技能流程，从而克服固定人工流程导致的重复性错误。

    

    铰接式3D资产——如门、抽屉、水龙头、家电等——是物理仿真、具身AI训练和交互式内容的重要组成部分，然而创建这些资产仍然成本高昂，因为每个部件必须被放置在正确的姿态和尺度上，且每个关节必须被赋予正确的枢轴点和旋转轴。前馈模型在固定的类别集合上训练，难以处理分布外物体，而程序化脚本必须针对每个新类别手动编写。操作3D工具的LLM智能体具有更广泛的泛化能力，但它们遵循的是由人类一次性编写的流程，因此同样的错误会在每个物体上反复出现。我们转而让这一流程——即智能体的技能——从自身经验中不断改进。由LLM驱动的智能体会被给予分离的部件网格、参考图像和运动学模板，并必须生成一个有效的描述文件。我们提出AgentAssemble，一个包含两个嵌套循环的自我改进框架……

    arXiv:2611.40798v1 Announce Type: new  Abstract: Articulated 3D assets, doors, drawers, faucets, appliances, are essential ingredients for physical simulation, embodied AI training, and interactive content, yet authoring them remains expensive, because every part must be placed at the right pose and scale and every joint must be given the right pivot and axis. Feed-forward models are trained on a fixed set of categories and struggle with out-of-distribution objects, and procedural scripts must be written by hand for every new category. LLM agents that operate 3D tools generalize further, but they follow a procedure that a human writes once, so the same mistakes recur on every object. We instead let this procedure, the agent's Skill, improve from its own experience. An LLM-driven agent is given separate part meshes, a reference image, and a kinematic template, and must produce a valid description file. We present AgentAssemble, a self-improvement framework with two nested loops. In the 
    
[^298]: SheetCraft：面向执行引导的电子表格推理与构建的代码智能体微调

    SheetCraft: Fine-Tuning Code Agents for Execution-Guided Spreadsheet Reasoning and Construction

    [https://arxiv.org/abs/2611.40353](https://arxiv.org/abs/2611.40353)

    本文提出SheetCraft框架，通过结合编译反馈、沙箱执行和工件级评判，并利用真实场景提炼的多轮代码智能体轨迹数据进行训练，使代码智能体能够完成执行引导的电子表格推理与构建任务。

    

    电子表格是操作数据管理的常见界面，但构建真实的电子表格工件需要在表格、字段、公式、视图、仪表盘、工作流和权限之间进行协调编辑。我们将该问题研究为一种执行引导的代码智能体任务。给定一个自然语言请求和一个初始电子表格基础，智能体必须生成可执行的操作，将该基础转换为持久化的目标工件。这一设定不同于表格问答和一次性代码生成，因为其正确性取决于状态转换、跨组件一致性以及从具体执行失败中进行修复的能力。我们提出了SheetCraft，一个用于电子表格代码智能体的训练与评估框架，它结合了编译反馈、沙箱执行和工件级评判。SheetCraft基于从真实使用场景中提炼的工具使用问答数据和多轮代码智能体轨迹进行训练。

    arXiv:2611.40353v1 Announce Type: cross  Abstract: Spreadsheets are a common interface for operational data management, but building realistic spreadsheet artifacts requires coordinated edits across tables, fields, formulas, views, dashboards, workflows, and permissions. We study this problem as an execution-guided code-agent task. Given a natural-language request and an initial spreadsheet base, the agent must generate executable actions that transform the base into a persistent target artifact. This setting is different from table question answering and one-shot code generation because correctness depends on state transitions, cross-component consistency, and repair from concrete execution failures. We present SheetCraft, a training and evaluation framework for spreadsheet code agents that combines compilation feedback, sandbox execution, and artifact-level judging. SheetCraft trains on distilled tool-use QA data and multi-turn code-agent trajectories derived from real usage scenario
    
[^299]: CytoCoScientist：面向自主生物学研究的任务内递归自我改进

    CytoCoScientist: Within-Task Recursive Self-Improvement for Autonomous Biological Research

    [https://arxiv.org/abs/2611.37495](https://arxiv.org/abs/2611.37495)

    该论文提出了 CytoCoScientist，一个在固定模型参数下通过多分支演化、基于证据的控制等三种耦合机制实现任务内递归自我改进的自主生物学研究系统，能够自主完成长周期的生物信息学算法开发与开放式科学探究。

    

    我们提出了 CytoCoScientist，一个为长周期科学探索而构建的自主生物学研究系统，它在固定模型参数下，于生物信息学算法开发和开放式生物信息学探究中实现了任务内递归自我改进（RSI）。在多阶段研究过程中，检索到的文献和实证结果会持续重塑对假设、计算方法和分析工作流的评判与修订方式，将“结果是否已被产生”与“结果是否可被采纳以支持结论”区分开来。一个中央主智能体通过三种相互耦合的机制，在持久的研究状态之上维持这一自我纠正循环：在显式候选搜索空间中进行多分支演化，将分支选择与基于批判性审查的修订解耦；基于证据的控制，涵盖执行前检查、分层执行后审查、完成门控，以及独立的外循环元……

    arXiv:2611.37495v1 Announce Type: new  Abstract: We present CytoCoScientist, an autonomous biological research system built for long-horizon scientific exploration that realizes within-task recursive self-improvement (RSI) under fixed model parameters across bioinformatics algorithm development and open-ended bioinformatics inquiry. During a multi-stage investigation, retrieved literature and empirical outcomes continually reshape how hypotheses, computational methods, and analytical workflows are judged and revised, separating whether a result was produced from whether it is admissible to support a conclusion. A central main agent sustains this self-correcting loop over a persistent research state through three coupled mechanisms: multi-branch evolution in explicit candidate search spaces that decouples branch selection from critique-guided revision; evidence-based control spanning pre-execution checks, layered post-execution review, completion gating, and independent outer-loop meta-
    
[^300]: 懒惰的智能体会违背自身信念作答：基于可验证信念的强化学习教会它们按自己的信念行事

    Lazy Agents Answer Against Their Own Beliefs: Reinforcement Learning with Verifiable Beliefs Teaches Them to Act on What They Believe

    [https://arxiv.org/abs/2611.32884](https://arxiv.org/abs/2611.32884)

    提出了基于可验证信念的强化学习（RLVB），利用模拟器在每一步计算答案的精确后验概率，奖励智能体在证据不足时继续探索、证据充分时才作答，从而教会AI智能体克服懒惰行为、按照自身信念判断何时给出答案。

    

    在长任务中工作的AI智能体常常在尚未获得足够证据时就过早地给出答案，这种行为被称为“懒惰”。在我们的评估中，智能体经常在其所陈述的信念仍然列出多个可能答案的情况下就过早下结论。回合结束时的结果奖励只对最终答案进行评分，因此无法教会智能体何时应该作答，因为靠运气猜对的答案与有证据支撑的答案会获得相同的奖励。然而在训练期间，模拟器可以在每一步计算出关于答案的精确后验概率，并判断证据是否已经充分。我们提出了基于可验证信念的强化学习，该方法在信念后验仍允许多个可能答案时奖励智能体继续采取行动，而在证据充分时奖励智能体给出答案。这种奖励不需要评判器、评论者或奖励模型，也不会读取智能体在每个动作之前写下的信念内容。我们还引入了Pro Worlds，（摘要在此处被截断）

    arXiv:2611.32884v1 Announce Type: new  Abstract: AI agents working on long tasks often commit to an answer before they have enough evidence, a behavior called laziness. In our evaluations, they frequently commit even while their stated belief still names several possible answers. An outcome reward at the end of the episode scores only the final answer, so it cannot teach the agent when to commit, because a lucky guess receives the same reward as an answer backed by evidence. During training, however, the simulator can compute the exact posterior over the answer at every step and tell whether the evidence is already enough. We propose Reinforcement Learning with Verifiable Beliefs (RLVB), which rewards the agent for taking further steps while this posterior still allows several answers and for committing once the evidence is sufficient. The reward needs no judge, critic or reward model, and it never reads the belief line the agent writes before each action. We also introduce Pro Worlds,
    
[^301]: ReQOR：面向大语言模型量化条件后门的算子差异子空间修复

    ReQOR: Operator-Discrepancy Subspace Repair for Quantization-Conditioned Backdoors in Large Language Models

    [https://arxiv.org/abs/2611.32755](https://arxiv.org/abs/2611.32755)

    ReQOR提出了一种无需训练的防御方法，通过在良性校准数据上识别模块级量化算子差异的主导方向，并以闭式形式恢复全精度计算，有效修复大语言模型中的量化条件后门。

    

    量化条件后门会使大语言模型在量化后表现出恶意行为，而在高精度状态下保持良性。现有防御方法通常依赖安全导向的配置选择或迭代优化，但未能识别哪些由量化引发的变化应当被修复。我们通过在来自量化推理轨迹的相同状态上评估每个模块的高精度版本与量化版本，将模块局部的量化效应与上游漂移分离，并将量化条件后门防御形式化为修复由此产生的同状态算子差异。我们提出ReQOR，一种无需训练的防御方法，它在良性校准数据上识别这些差异的主导方向，并以闭式形式沿这些方向恢复全精度计算，从而产生一个因子化的残差适配器。ReQOR既不使用攻击信息，也不使用基于梯度的优化，并支持……

    arXiv:2611.32755v1 Announce Type: cross  Abstract: Quantization-Conditioned Backdoors (QCBs) cause large language models (LLMs) to exhibit malicious behavior after quantization while remaining benign at high precision. Existing defenses often rely on security-guided configuration selection or iterative optimization, but do not identify which quantization-induced changes should be repaired. We isolate module-local quantization effects from upstream drift by evaluating the high-precision and quantized versions of each module on identical states from the quantized inference trajectory, and formulate QCB defense as repairing the resulting same-state operator discrepancies. We propose ReQOR, a training-free defense that identifies the dominant directions of these discrepancies on benign calibration data and restores the full-precision computation along them in closed form, yielding a factorized residual adapter. ReQOR uses neither attack information nor gradient-based optimization and suppo
    
[^302]: 心智状态：学习与评估自然主义脑动力学的世界模型

    State of Mind: Learning and Evaluating World Models of Naturalistic Brain Dynamics

    [https://arxiv.org/abs/2611.28508](https://arxiv.org/abs/2611.28508)

    该论文提出了BrainStateBench基准，通过在全皮层电影fMRI上使用冻结线性探针，评估脑世界模型推断、预测和更新潜在大脑状态的能力，从而区分模型是否真正追踪个体的脑状态而非仅依赖外部刺激。

    

    理解自然主义的大脑活动需要超越单纯的刺激本身，因为外部输入与个体不断演化的大脑状态持续相互作用。世界模型通过从神经观测中推断潜在状态、预测刺激驱动的演化并根据新观测进行更新，从而在潜在状态中捕捉这种动态。然而，现有的脑世界模型无法在时间上维持一个持续的潜在状态，而且标准的神经预测精度指标无法判断模型是在追踪个体的大脑状态，还是仅仅依赖刺激。为了直接检验状态推断、预测和更新能力，我们提出了BrainStateBench，它通过在全皮层、电影驱动的fMRI数据上使用冻结的线性探针来评估模型的潜在状态。其State任务测试模型是否捕捉了个体对重复刺激响应中的逐试次变异性，而Forecast和Updating任务则评估未来活动（的预测与状态更新能力）。

    arXiv:2611.28508v1 Announce Type: cross  Abstract: Understanding naturalistic brain activity requires going beyond the stimulus alone, as external inputs continuously interact with an individual's evolving brain state. A world model captures such dynamics in a latent state by inferring it from neural observations, predicting stimulus-driven evolution, and updating with new observations. However, existing brain world models fail to maintain a persistent latent state over time, and standard metrics of neural prediction accuracy cannot tell whether a model tracks an individual's brain state or relies solely on the stimulus. To directly test state inference, prediction, and updating, we introduce BrainStateBench, which evaluates a model's latent state through a frozen linear probe on whole-cortex, movie-driven fMRI. Its State task tests whether a model captures trial-to-trial variability in an individual's responses to repeated stimuli, while Forecast and Updating evaluate future activity 
    
[^303]: FrontierOR挑战赛：面向运筹学的智能体算法设计

    The FrontierOR Challenge: Agentic Algorithm Design for Operations Research

    [https://arxiv.org/abs/2611.26171](https://arxiv.org/abs/2611.26171)

    FrontierOR挑战赛邀请各团队构建基于LLM的智能体工作流，为多类优化问题自动设计、测试和改进可媲美商业求解器Gurobi的算法，以推动智能体算法设计能力的发展。

    

    运筹学（OR）依赖于专家针对每个问题量身定制的算法：一个新的路径规划、调度或网络设计问题，往往需要数周的专家工作才能在大规模下得到良好求解。大型语言模型（LLM）智能体现在已能编写、测试和改进代码，但它们能否设计出可扩展至真实实例规模的算法仍是悬而未决的问题：在FrontierOR基准的一次性评估中，最强的模型仅在39%的大型实例上能媲美Gurobi（目标值在Gurobi的1%以内且速度不慢）。FrontierOR挑战赛要求各团队构建智能体工作流，以同时为多个优化问题设计、测试和改进算法。第一阶段将分周发布基准180个经审核问题中的60个（每周15个），涵盖六个应用类别和五种建模类型；第二阶段则引入基准之外的新问题及未见过的实例。比赛设有两条赛道分别排名：主赛道（原文在此处截断）……

    arXiv:2611.26171v1 Announce Type: new  Abstract: Operations research (OR) relies on algorithms that experts tailor to each problem: a new routing, scheduling or network design problem can take weeks of specialist work before it is solved well at scale. Large language model (LLM) agents now write, test and improve code, but whether they can design algorithms that scale to realistic instances is open: in the FrontierOR benchmark's one-shot evaluation, the strongest model matches Gurobi, with an objective within 1% of Gurobi's and no slower, on only 39% of the large instances. The FrontierOR Challenge asks teams to build agentic workflows that design, test, and improve algorithms for many optimization problems at once. Stage 1 releases 60 of the benchmark's 180 audited problems, spanning six application categories and five formulation types, in weekly rounds of 15; Stage 2 introduces new problems outside the benchmark, with unseen instances. Two tracks are ranked separately: in the Main t
    
[^304]: 无反馈自我进化如何重塑智能体技能：一项系统性研究

    How Feedback-Free Self-Evolution Reshapes Agent Skills: A Systematic Study

    [https://arxiv.org/abs/2611.25534](https://arxiv.org/abs/2611.25534)

    该研究首次系统考察了大模型在完全无反馈条件下对专家技能文档的自我进化式重写，发现这一过程会使技能退化而非改进——重写把技能拉向模型自身先验、优先舍弃先验之外的专家知识，导致三十轮后在 SkillsBench 上平均下降 15 分，而补回被舍弃的专家知识可恢复大部分性能损失。

    

    智能体技能是专家记录程序性知识的文档，而模型越来越多地通过在无反馈的情况下重写这些文档来维护它们。这种重写既可能使技能适应使用它的模型，也可能侵蚀使其有用的专家知识，然而技能在这种无反馈自我进化下如何演变尚未得到研究。我们让模型在没有任何任务、运行或评判的情况下一轮又一轮地重写专家技能，并用重写后的技能在基于相同模型构建的智能体上运行。实验表明，技能非但没有提升反而失去价值：我们测试的所有模型在使用这些技能时在所有基准测试上的表现都变差，三十轮后在 SkillsBench 上平均下降 15 分。通过让每个模型仅凭主题自行编写技能来采样其先验，我们发现重写会将技能拉向该模型自身的先验，并首先舍弃先验之外的知识。而将这些知识重新放回即可恢复大部分损失的通过率，因此专家的……

    arXiv:2611.25534v1 Announce Type: new  Abstract: Agent skills are documents in which experts write down procedural knowledge, and models increasingly maintain them by rewriting them without feedback. Such rewriting could adapt a skill to the model that uses it or erode the expert knowledge that makes it useful, yet how skills evolve under this feedback-free self-evolution has not been studied. We let models rewrite expert skills round after round without any task, run or judgment and run agents built on the same models with the rewritten skills. Our experiments show that the skills lose value rather than improve, as every model we test performs worse with them on every benchmark, by 15 points on average on SkillsBench after thirty rounds. Sampling each model's prior with skills it writes from the topic alone, we find that rewriting pulls skills toward this prior and gives up first the knowledge outside it. Putting this knowledge back recovers much of the lost pass rate, so an expert's 
    
[^305]: 盲区会迁移，知识留原地：强化学习从大模型评审员那里继承了什么

    Blind Spots Travel, Knowledge Stays Home: What RL Inherits from an LLM Judge

    [https://arxiv.org/abs/2611.25191](https://arxiv.org/abs/2611.25191)

    通过814次强化学习实验，本文发现LLM评审员对单个答案的知识几乎不会传递给被训练的模型（每百题仅纠正约一题），但其对某类问题的“盲区”会迁移，导致模型在新问题上系统性地拒绝回答该类问题。

    

    大模型评审员在不存在标准答案的场景中充当奖励信号，人们期望其知识能够传递给被训练的模型。在814次强化学习运行中，我们训练7-8B参数的模型回答闭卷问题或选择弃答，并探究究竟什么能够被传递。评审员对单个答案的了解会留在原地：一个被评审员奖励的错误答案只会在那一个问题上被记住。使用标准答案或远强评审员训练出的模型，在选择回答哪些新问题方面，并不比未训练模型通过采样32个答案并在答案不一致时弃答的策略更好；评审员的知识大约每百个问题只带来一个被纠正的答案。而评审员对某一类问题的看法则会迁移：一个拒绝了12个关于“已消失国家首都”正确训练答案中11个的评审员，会使模型在新问题上拒绝98%的此类首都问题，而这种损失无法从准确率和弃答率中显现。仅通过手工修改这12个判定……（原文摘要在此处截断）

    arXiv:2611.25191v1 Announce Type: cross  Abstract: LLM judges serve as rewards where no answer key exists, in the hope that their knowledge passes to the trained model. In 814 RL runs that teach 7-8B models to answer closed-book questions or abstain, we ask what passes. What a grader knows about single answers stays home. A wrong answer that a judge rewards is memorised for that one question. A model trained with the answer key, or with a far stronger judge, chooses which new questions to answer no better than the untrained model does by sampling 32 answers and abstaining where they disagree; the grader's knowledge adds about one corrected answer per hundred questions. What a grader believes about a kind of question travels. A judge that rejects eleven of the twelve correct training answers about capitals of former states teaches the model to refuse 98% of such capitals on new questions, a loss that accuracy and abstention rates do not reveal. Changing only those twelve verdicts by han
    
[^306]: 分阶段语义蒸馏：在分阶段LLM智能体的低算力非LLM代理中保留自由形式语义

    Staged Semantic Distillation: Preserving Free-Form Semantics in a Low-Compute Non-LLM Surrogate of a Staged LLM Agent

    [https://arxiv.org/abs/2611.19299](https://arxiv.org/abs/2611.19299)

    该论文提出“分阶段语义蒸馏”方法，仅凭一条记录轨迹即可训练出1320万参数的非LLM学生代理，在单块8-GB GPU上1658秒完成训练、每次决策仅需0.14毫秒，同时以余弦相似度0.943的精度保留分阶段LLM智能体的自由形式语义。

    

    分阶段LLM智能体使市场与社交模拟器更加真实，但一次由200个智能体、十个指数组成的市场模拟器运行102天需要发出203,100次语言模型调用，且仅返回一种实现结果。传统的低算力蒸馏会丢失其自由形式的中间状态。我们提出分阶段语义蒸馏——一种低算力方法，可在由单条记录轨迹训练的非LLM学生模型中保留非结构化语义。冻结编码器将每个教师输出映射为1024维向量；学生模型接收带类型、带阶段标签且具有阶段特定可见性的向量，接受联合监督，并通过调度的自历史进行训练。一条TwinMarket轨迹即可训练出1320万参数的确定性学生模型，在单块8-GB GPU上1658秒内完成训练，运行时无需任何教师或解码器调用、无需文本生成（每次决策0.14毫秒）。其分析结果与教师保持高度接近（余弦相似度0.943），且在智能体之间交换语义输入会改变64.7%的决策……

    arXiv:2611.19299v1 Announce Type: new  Abstract: Staged LLM agents make market and social simulators realistic, but one 102-day run of a 200-agent, ten-index market simulator issues 203,100 language-model calls and returns one realization. Conventional low-compute distillation drops their free-form intermediate state. We present staged semantic distillation, a low-compute method that preserves non-structured semantics in a non-LLM student trained from one recorded trace. A frozen encoder maps each teacher output to a 1024-d vector; the student sees typed stage-tagged vectors with stage-specific visibility, is jointly supervised, and trains with scheduled self-history. One TwinMarket trace yields a 13.2M-parameter deterministic student that trains in 1,658 seconds on one 8-GB GPU and runs with zero teacher or decoder calls and no text generation (0.14 ms per decision). Its analysis stays close to the teacher (cosine 0.943), and swapping semantic inputs between agents moves 64.7% of deci
    
[^307]: 以意图行动，以视觉反应：面向实时视觉语言模型智能体的视觉条件反射

    Acting by Intent, Reacting by Sight: Visual Conditioned Reflexes for Real-Time VLM Agents

    [https://arxiv.org/abs/2611.18723](https://arxiv.org/abs/2611.18723)

    该论文提出ViCoR（视觉条件反射）机制，模仿人类“意识控制+条件反射”的行为模式，让VLM智能体在保持深思熟虑规划的同时，通过依赖实时视觉的轻量级反射规则实现对突发危险的瞬间反应，解决了实时环境中规划控制与快速反应难以兼得的问题。

    

    视觉语言模型作为在交互环境中进行感知、推理和行动的通用智能体，已展现出强大的能力。然而，诸如电子游戏等实时环境既要求用于探索的深思熟虑的控制，也要求对快速移动的危险做出瞬间反应。现有智能体难以同时兼顾两者：仅依赖VLM直接执行动作对于突发事件而言太慢，而将执行委托给固定脚本则使智能体在行动时刻失去视觉感知，导致场景变化时频繁误触发。人类通过将正常的意识控制与条件反射相结合来克服这一问题——心智负责深思熟虑的行动并塑造反射规则，而反射本身仍依赖实时视觉来做出最终的瞬间决策。受这一机制启发，我们提出了ViCoR（视觉条件反射）。在执行常规游戏动作的同时，主VLM定义并更新轻量级的情境引导……

    arXiv:2611.18723v1 Announce Type: cross  Abstract: Vision-Language Models (VLMs) have shown strong capabilities as generalist agents that perceive, reason, and act in interactive environments. Yet real-time environments such as video games demand both deliberate control for exploration and split-second reactions to fast-moving hazards. Existing agents struggle to handle both: relying solely on direct VLM actions is too slow for sudden events, whereas delegating execution to fixed scripts leaves the agent blind at the moment of action, leading to frequent misfires whenever the scene shifts. Humans overcome this by pairing normal conscious control with conditioned reflexes-while the mind handles deliberate actions and shapes reflex rules, the reflex itself still relies on live vision to make the final instant decision. Emulating this mechanism, we propose ViCoR (Visual Conditioned Reflex). Alongside normal gameplay actions, the main VLM defines and updates lightweight situational guidanc
    
[^308]: DyPSI：通过场与传感器轨迹联合生成实现动态物理感知

    DyPSI: Dynamic Physics Sensing via Joint Field and Sensor-Trajectory Generation

    [https://arxiv.org/abs/2611.06280](https://arxiv.org/abs/2611.06280)

    DyPSI提出了一种动态物理感知框架，通过连续传感器位置场、共享函数式Tucker表示与联合扩散模型，从历史观测中同时生成未来物理场和时间连贯的传感器运动轨迹，突破了传统静态传感器布置的局限。

    

    动态演化环境中的物理感知需要在稀疏观测的基础上重建稠密的时空场，同时自适应地决定未来观测应当在哪里采集。现有的重建与传感器布置方法已取得长足进展，但它们通常依赖于静态感知假设：要么在所有帧中使用单一的布置方案，要么在每一帧上独立地优化布置，这限制了其生成时间上连贯的感知轨迹的能力。我们提出了DyPSI，一个动态物理感知框架，它将该问题表述为以历史观测为条件的未来场与传感器轨迹的联合生成。DyPSI将离散的传感器坐标提升为连续的传感器位置场，利用共享的函数式Tucker表示对场和感知配置进行编码，并训练一个联合扩散模型来同时生成未来场与感知轨迹……

    arXiv:2611.06280v1 Announce Type: new  Abstract: Physics sensing in evolving environments requires reconstructing dense spatiotemporal fields from sparse observations while adapting where future observations should be collected. Existing reconstruction and sensor-placement methods have made substantial progress, but they typically rely on static sensing assumptions: they either use a single layout across all frames or optimize placements independently at each frame, which limits their ability to produce temporally coherent sensing trajectories. We introduce DyPSI, a dynamic physics sensing framework that formulates this problem as the joint generation of future fields and sensor trajectories conditioned on historical observations. DyPSI lifts discrete sensor coordinates into continuous Sensor Position Fields, encodes fields and sensing configurations with a shared Functional Tucker representation, and trains a joint diffusion model to generate future fields and sensing trajectories sim
    
[^309]: 视觉-语言模型能把生物学看得多细致？Bio-VQA：一个面向分类学、形态学、空间和个体推理的基准测试

    How Finely Can Vision-Language Models See Biology? Bio-VQA: A Benchmark for Taxonomic, Morphological, Spatial and Individual Reasoning

    [https://arxiv.org/abs/2611.05559](https://arxiv.org/abs/2611.05559)

    该论文提出了Bio-VQA——目前最大的生物视觉问答基准，涵盖层次化分类推理、细粒度属性定位、定量空间推理和个体重识别四个方面，包含21.7万张图像上的186万个问题，并引入分级评分机制，系统评估了18个开源视觉-语言模型在生物理解上的能力。

    

    在生物多样性监测中，一张图像会引出多个问题：它属于哪个分类单元、数量是多少、具有什么形态特征、以及该个体此前是否被观测过。视觉-语言模型（VLMs）本可以从图像中回答所有这些问题，但其在生物学领域的能力在很大程度上尚未经过检验，因为现有的基准测试大多只局限于少数分类群内的物种识别。我们提出了Bio-VQA，这是目前最大的生物视觉问答（VQA）基准，也是唯一一个涵盖生物视觉理解四个方面的基准：层次化分类推理、细粒度属性定位、定量空间推理和个体重识别。Bio-VQA包含来自11个公开数据集的21.7万张图像上的186万个问题，并将简单的对错评分扩展为分级评分，使得接近正确的答案比偏差较大的答案获得更高的分数。通过对18个参数量从3.75B到38.4B的开源权重模型进行评估，我们发现通用视觉能力（原文摘要在此处截断）……

    arXiv:2611.05559v1 Announce Type: cross  Abstract: In biodiversity monitoring, a single image raises several questions: which taxon, how many, which trait, and whether the individual has been seen before. Vision-language models (VLMs) could answer all of these from the image, but their ability is largely untested in biology, as existing benchmarks focus mostly on species identification within a few taxonomic groups. We present Bio-VQA, the largest biological visual question answering (VQA) benchmark and the only one to span four aspects of biological visual understanding: hierarchical taxonomic reasoning, fine-grained attribute grounding, quantitative spatial reasoning, and individual re-identification. Bio-VQA contains 1.86M questions over 217K images from 11 public datasets, and extends right-or-wrong scoring to graded scoring, so a near-miss counts for more than a distant one. Evaluating 18 open-weight models from 3.75B to 38.4B parameters, we find that general visual capabilities d
    
[^310]: 多模态神经时间序列中行为相关神经动态的结构化学习

    Structured Learning of Behaviorally Relevant Neural Dynamics in Multimodal Neural Time-series

    [https://arxiv.org/abs/2611.05167](https://arxiv.org/abs/2611.05167)

    本文提出BREM-NET，一个多模态动态模型，能够整合具有不同统计特性和时间分辨率的行为信号与多种神经模态（如局部场电位和尖峰计数），从而实现对行为相关神经动态的结构化学习。

    

    多模态神经数据能够更完整地理解支撑行为的大脑动态。神经元尖峰活动、局部场电位（LFP）和行为信号等模态捕捉了大脑过程的不同时空维度。通过利用这些互补优势，多模态神经融合可以提供对大脑-行为过程的统一且丰富的表征，并克服单模态分析中数据不完整或含噪声等局限性。尽管近期已有工作对行为和神经数据进行联合建模以分离变异来源，但它们大多依赖于仅使用单一神经模态的潜变量模型。本文提出了BREM-NET，这是一种多模态动态模型，能够整合行为信号与多种具有不同统计特性和时间分辨率的神经模态（如LFP和尖峰计数），并执行多模态神经融合。

    arXiv:2611.05167v2 Announce Type: replace  Abstract: Multimodal neural data can enable a more complete understanding of brain dynamics underlying behavior. Modalities such as neuronal spiking activity, local field potentials (LFPs), and behavioral signals capture diverse spatiotemporal aspects of brain processes. By leveraging these complementary strengths, multimodal neural fusion can provide a unified, rich representation of brain-behavior processes and address the limitations of single-modality analyses, such as incomplete or noisy data. While recent works have jointly modeled behavior and neural data to separate sources of variability, they largely rely on latent variable models that use a single modality of neural data. Here we develop BREM-NET, a multimodal dynamical model that integrates behavioral signals and multiple neural modalities-such as LFPs and spike counts-with distinct statistical characteristics and temporal resolutions. BREM-NET performs multimodal neural fusion dur
    
[^311]: AceAction-5M：面向3D游戏世界中通用智能体动作学习的分层目标

    AceAction-5M: Hierarchical Goals for Generalist Action Learning Across 3D Game Worlds

    [https://arxiv.org/abs/2611.04241](https://arxiv.org/abs/2611.04241)

    提出了AceAction数据集，收集跨多款3D游戏的人类游戏玩法，并通过视觉-语言模型流水线自动标注总体任务指令、有序子目标与局部技能指令的分层结构，用于通用智能体的技能组合与子目标转换学习。

    

    电子游戏为收集视觉-语言-动作（VLA）数据提供了一个实用的场景，因为在物理环境中获取这类数据的成本高昂。然而，现有数据集仍然受限于游戏覆盖范围有限、语言监督稀疏，或者其时间层级结构不一定反映任务目标的变化。我们推出了AceAction，这是一个跨越多款3D游戏的人类游戏玩法数据集，用于学习技能组合与子目标转换。AceAction围绕完整任务来组织演示数据，将总体指令、有序的子目标以及局部技能指令与时序对齐的视觉观察和键盘鼠标动作相链接。为了构建这些标注，我们开发了一个视觉-语言模型流水线，该流水线从目标或交互对象的变化中识别子目标，将导航目标锚定到视觉上可识别的路标点，并将相邻的子目标组合成任务指令。所得的数据……

    arXiv:2611.04241v3 Announce Type: replace  Abstract: Video games provide a practical setting for collecting vision-language-action (VLA) data, whose acquisition in physical environments is costly. Existing datasets, however, remain limited by restricted game coverage, sparse language supervision, or temporal hierarchies that do not necessarily reflect changes in task objectives. We introduce AceAction, a dataset of human gameplay across multiple 3D games for learning skill composition and subgoal transitions. AceAction organizes demonstrations around complete tasks, linking overall instructions, ordered subgoals, and local skill instructions to temporally aligned visual observations and keyboard-and-mouse actions. To construct these annotations, we develop a vision-language model pipeline that identifies subgoals from changes in objectives or interaction targets, anchors navigation goals to visually recognizable waypoints, and composes adjacent subgoals into task instructions. The resu
    
[^312]: ReVi：递归式剧情回顾视频生成

    ReVi: Recursive Recap Video Generation

    [https://arxiv.org/abs/2611.03674](https://arxiv.org/abs/2611.03674)

    ReVi提出“先剪辑、后生成”的双循环多智能体框架，能在固定观看时长内直接把小说转化为忠于原著、叙事连贯的回顾视频。

    

    小说讲述着丰富精彩的故事，但其文本形式无法直接呈现书中所描绘世界的画面与声音。改编电影能提供视听体验，却需要大量的制作投入和观看时间；电影剪辑回顾虽然更短，却依赖于已有的影片素材。这两条路径都无法直接为小说提供一份简洁的视听概述。因此，我们研究“小说到回顾视频生成”这一任务：在固定的观看时长预算内，直接从小说生成自包含、忠于原著的视听复述。该任务需要在保留因果关系的前提下压缩故事内容、为被保留的事件分配足够的时长，并将旁白与新生成的画面进行对齐。我们提出了ReVi——一个以“先剪辑、后生成”为原则的双循环多智能体框架。其内循环在视频生成之前规划故事内容、旁白时长及对应镜头；在多部小说上，其外循环则（摘要原文在此处被截断）。

    arXiv:2611.03674v2 Announce Type: replace-cross  Abstract: Novels tell rich stories, but their textual form cannot directly present the sights and sounds of the worlds they describe. Film adaptations offer an audiovisual experience but require substantial production effort and viewing time; film recaps are shorter but depend on existing footage. Neither route directly provides a concise audiovisual account of a novel. We therefore study novel-to-recap video generation: producing a self-contained, source-grounded audiovisual retelling directly from a novel within a fixed viewing-time budget. This task requires compressing the story while preserving causal connections, allocating sufficient time to retained events, and aligning narration with newly generated visuals. We propose ReVi, a dual-loop multi-agent framework guided by edit first, generate second. Its Inner Loop plans story content, narration time, and corresponding shots before video generation. Across novels, its Outer Loop per
    
[^313]: CONFIRM：面向可信智能体神经影像分析的科学研究报告治理框架

    CONFIRM: Governing Scientific Reporting for Trustworthy Agentic Neuroimaging

    [https://arxiv.org/abs/2611.01449](https://arxiv.org/abs/2611.01449)

    CONFIRM框架通过机器可读的预注册分析计划和五个确定性质量关卡，将神经影像分析的执行与科学报告决策相分离，有效防止大语言模型智能体报告存在混杂等缺陷的不可信研究结果。

    

    大语言模型（LLM）智能体能够自主完成从研究问题到报告结果的神经影像分析全流程。现有的智能体系统使用工具来检查代码是否可运行以及报告的数值是否与输出一致，但仍依赖大语言模型自身的判断来决定哪些结果值得进行科学报告。我们证明，即使将混杂因素作为证据明确呈现给大语言模型评审员，它们仍会认可存在站点混杂的结果。为此，我们提出了CONFIRM框架，它将“运行分析”与“决定报告哪些发现”这两个环节分离开来。CONFIRM将每个假设编码为机器可读的、预先指定的分析计划，在计算结果之前就固定了科学声明及其通过标准。随后，它通过五个确定性关卡（检索历史与多重性、混杂因素、统计功效、分析稳定性和可重复性）对结果进行过滤，并提供三种可配置的报告标准，从严苛程度由低到高分别为：Screen（筛选）、Replicate（重复）和Full（完整）。

    arXiv:2611.01449v3 Announce Type: replace  Abstract: Large language model (LLM) agents can autonomously run neuroimaging analyses from research questions to reported findings. Existing agentic systems use tools to check that code runs and reported values match its output, but rely on LLM judgment to decide which results warrant scientific reporting. We show that LLM judges endorse site-confounded findings even when the confound is presented as evidence. We present \textbf{CONFIRM}, a framework that separates running an analysis from deciding which findings to report. CONFIRM encodes each hypothesis as a machine-readable, pre-specified analysis plan that fixes the claim and its pass criteria before computing results. It then filters results through five deterministic gates (search history and multiplicity, confounds, power, analytic stability, and replication) under three configurable reporting standards, from least to most demanding: \textit{Screen}, \textit{Replicate}, and \textit{Ful
    
[^314]: 谁是影响者？多智能体系统中的共识动力学

    Who Is the Influencer? Consensus Dynamics in Multi-Agent Systems

    [https://arxiv.org/abs/2610.31105](https://arxiv.org/abs/2610.31105)

    论文发现多智能体LLM系统的最终共识会被各家族中较强的模型主导，并借助“加权粒子在能量地形中运动”的框架解释这一现象，且通过单独测量的模型权重即可在样本外预测各模型的影响力。

    

    多智能体LLM系统在实践中的应用日益广泛，但其行为复杂且难以理解。我们设计了一个简单的任务，探究当多个模型混合在同一个系统中时，哪个模型对最终共识的影响最大。实验表明，在七个模型家族中，其他模型的观点会被吸收进其所属家族中较强模型的观点里。即使该任务不需要预训练知识且没有正确答案，这种现象依然发生。为了理解这一现象，我们将智能体解释为在单纯形上移动的加权粒子：较强的模型具有更大的权重，因此在能量地形中占据更深的势阱。大权重意味着强上下文学习能力——具有大权重的模型会放大其上下文中的多数意见。这些权重是在智能体群体之外单独测量的，因此这一解释通过了样本外检验。单独测量每个模型也能预测哪个模型在群体中更具影响力。

    arXiv:2610.31105v2 Announce Type: replace  Abstract: Multi-agent LLM systems are increasingly used in practice, but their behavior is complex and hard to understand. We design a simple task to ask which model has the most influence on the final consensus when several models are mixed in one system. Experimentally, across seven model families, we find that the opinions of the other models are absorbed into the opinion of the stronger model of its family. This happens even though the task requires no pretraining knowledge and has no correct answer. To understand this phenomenon, we interpret the agents as weighted particles moving on a simplex. Stronger models carry a larger weight and therefore occupy a deeper well in the energy landscape. A large weight means strong in-context learning: a model with a large weight amplifies the majority of its context. The weights are measured outside the population, so this account is tested out of sample. Measuring each model alone also predicts whic
    
[^315]: PreCoMem：面向自进化长期对话智能体的预测性认知记忆

    PreCoMem: Predictive Cognitive Memory for Self-Evolving Long-Term Dialogue Agents

    [https://arxiv.org/abs/2610.29467](https://arxiv.org/abs/2610.29467)

    PreCoMem提出了一种受预测编码启发的记忆巩固框架，通过“有效惊异度”信号和双阈值门控机制将用户记忆表示为置信度加权的信念，从而在长期对话中平衡个性化记忆的稳定性与对用户真实变化的适应能力。

    

    长程对话智能体需要保持用户记忆的足够稳定性以支持个性化，同时能在用户真正发生变化时进行适应调整。现有记忆系统通常将每条观察都追加存储，或通过启发式规则覆盖旧条目，这使得瞬态噪声难以与真实的信念漂移区分开来。我们提出PreCoMem，一个受预测编码启发的记忆巩固框架，它将记忆表示为关于用户状态的置信度加权信念。其核心信号“有效惊异度”结合了语义偏差和矛盾证据，并在检索结果分散且不可靠时对该信号进行降权。基于有效惊异度，一个双阈值门控将每一轮对话映射到三种确定性更新之一：MAINTAIN（维持）强化得到支持的信念，PROFILE（画像）将模糊线索存储为低置信度假设，CORRECT（纠正）对被可靠反驳的事实进行软性衰减。PROFILE阶段作为一个显式的等待室（摘要在此处截断）……

    arXiv:2610.29467v1 Announce Type: new  Abstract: Long-horizon dialogue agents need to keep user memories stable enough for personalization while adapting when the user genuinely changes. Existing memory systems often append every observation or overwrite old entries by heuristic rules, which makes transient noise hard to distinguish from real belief drift. We introduce PreCoMem, a memory consolidation framework inspired by predictive coding that represents memory as confidence-weighted beliefs about the user's state. Its core signal, Effective Surprisal, combines semantic deviation and contradiction evidence, then downweights this signal when retrieval is diffuse and unreliable. According to effective surprisal, a two-threshold gate maps each turn to one of three deterministic updates: MAINTAIN reinforces supported beliefs, PROFILE stores ambiguous cues as low-confidence hypotheses, and CORRECT softly decays reliably contradicted facts. The PROFILE stage acts as an explicit waiting roo
    
[^316]: Quantum-JEPA：面向潜在动作JEPA世界模型的量子玻恩先验

    Quantum-JEPA: Quantum Born Priors for Latent-Action JEPA World Models

    [https://arxiv.org/abs/2610.27921](https://arxiv.org/abs/2610.27921)

    提出了Quantum-JEPA框架，通过条件量子玻恩先验与潜在动作机制学习未来表征的分布，使世界模型能够捕捉多种可能的未来情景，并在D3IL基准上从同一起点生成多条跨越障碍的路线。

    

    单一观察可以对应多种合理的未来，这使得不确定性成为世界建模中不可或缺的一部分。然而，量子生成模型在这一任务中仍未得到充分探索。我们提出了Quantum-JEPA，这是一个潜在动作JEPA框架，利用条件量子玻恩先验来学习未来表征的分布。电路测量生成二进制潜在动作，由一个共享预测器将其映射为不同的未来表征。我们通过采样能量目标，依据这些预测的质量与多样性来训练量子先验。我们的模型在构建的多模态任务上学习到不同的后续发展，并捕获了能够支持协调式多智能体未来的潜在动作相关性。在D3IL（一个包含多样化人类演示的基准测试）上，我们训练的模型能够在未观察到运动的情况下，从同一共同起点生成多条跨越障碍的路线。在受控任务上，我们的经典与量子模型（原文在此截断）。

    arXiv:2610.27921v1 Announce Type: new  Abstract: A single observation can admit several plausible futures, making uncertainty an essential part of world modelling. However, quantum generative models remain underexplored for this task. We introduce Quantum-JEPA, a latent-action JEPA framework that learns distributions of future representations using a conditional quantum Born prior. Circuit measurements generate binary latent actions, which a shared predictor maps to alternative future representations. We train the quantum prior through the quality and diversity of these predictions using a sampled energy objective. Our model learns distinct continuations on constructed multimodal tasks and captures latent-action correlations that support coordinated multi-agent futures. On D3IL, a benchmark of diverse human demonstrations, our trained models generate multiple obstacle-crossing routes from a common starting point without observed motion. On the controlled tasks, our classical and quantu
    
[^317]: 面向多智能体路径规划的地图分布混合专家模型

    Map-Distribution Mixture-of-Experts for Multi-Agent Pathfinding

    [https://arxiv.org/abs/2610.25991](https://arxiv.org/abs/2610.25991)

    本文提出一种元级混合专家（MoE）架构，通过学习路由器根据每个智能体的局部情况，选择性地融合针对不同地图分布专门化的多个专家策略的输出，从而提升多智能体路径规划的性能。

    

    为多智能体路径规划（MAPF）设计能够将局部观察映射为动作分布的高性能神经策略，是多智能体学习中的一个重要挑战，并与仓库物流等可扩展的集体自动化问题具有实际相关性。与以往主要聚焦于单一策略设计的研究不同，本研究探索了一种面向基于学习的MAPF的元级混合专家方法。具体而言，给定一组紧凑且高性能、针对不同地图分布专门化的专家，我们的架构学习一个路由器，根据每个智能体的局部情况选择性地融合这些专家的输出。我们采用常用的基于图神经网络的策略以及新开发的递归动作令牌精炼模型来实例化并验证这种MoE方法。结合对专家进行的监督学习与强化学习微调，我们的实验……（摘要内容在此处被截断）

    arXiv:2610.25991v2 Announce Type: replace  Abstract: Designing capable neural policies for multi-agent pathfinding (MAPF), which map local observations to action distributions, represents an important challenge in multi-agent learning, with practical relevance to scalable collective automation problems such as warehouse logistics. In contrast to prior studies focusing primarily on individual policy design, this study explores a meta-level Mixture-of-Experts (MoE) approach to learning-based MAPF. Specifically, given a collection of compact yet high-performing experts specialised for different map distributions, our architecture learns a router that selectively fuses their outputs according to each agent's local situation. We instantiate and validate this MoE approach with a commonly used graph neural network-based policy as well as a newly developed recursive action-token refinement model. Combined with supervised and reinforcement learning fine-tuning of the experts, our experiments sh
    
[^318]: SWIFT：通过目标外推实现自引导的弱到强扩散模型

    SWIFT: Self-guided Weak-to-strong dIFfusion models via Target extrapolation

    [https://arxiv.org/abs/2610.25844](https://arxiv.org/abs/2610.25844)

    SWIFT利用冻结的弱去噪器作为自引导信号，通过将回归目标外推来放大拟合不足的成分，从而在不增加推理开销的前提下改进强扩散模型的训练质量。

    

    训练高质量扩散模型的计算成本很高，而推理时引导通常会进一步增加采样开销。在这项工作中，我们提出了Swift，一种简单而有效的自引导训练方法，它利用冻结的弱去噪器来改进更强的模型，且不增加推理开销。对于每个带噪输入，Swift将干净的回归目标从弱去噪器的预测方向向外推，从而放大仍处于拟合不足状态的成分。弱引导器可以是早期训练的检查点，在主模型训练期间无需反向传播，训练结束后即可丢弃。所得模型保留了原始采样器，并支持条件与无条件生成，无需标签丢弃或无条件分支。我们通过RKHS（再生核希尔伯特空间）中有限时间总体梯度流的谱分析来解释这一机制。在使用早期停止的弱引导器的情况下，我们证明了存在一个非空的外推范围（摘要在此处截断）。

    arXiv:2610.25844v2 Announce Type: replace-cross  Abstract: Training high-quality diffusion models is computationally expensive, and inference-time guidance often adds further sampling cost. In this work, we introduce Swift, a simple yet effective self-guided training method that uses a frozen weak denoiser to improve a stronger model without adding inference overhead. For each noisy input, Swift extrapolates the clean regression target away from the weak denoiser's prediction, amplifying components that remain underfit. The weak guide can be an early training checkpoint, requires no backpropagation during main-model training, and is discarded afterward. The resulting model retains the original sampler and supports both conditional and unconditional generation without label dropout or an unconditional branch. We explain this mechanism through a spectral analysis of finite-time population gradient flow in an RKHS. With an early-stopped weak guide, we prove that a nonempty range of extrap
    
[^319]: 面向持续学习智能体的可靠知识获取

    Reliable Knowledge Acquisition for Continual Learning Agents

    [https://arxiv.org/abs/2610.21739](https://arxiv.org/abs/2610.21739)

    提出RIKA框架，通过分层提取事实、概念、程序和元认知四类知识，并引入基于来源证据与后续经验的证据准入机制，解决现有经验学习系统中12%–33%的条目会损害未来任务性能的知识可靠性问题。

    

    随着由基础模型驱动的智能体进入开放式环境，从经验中进行持续学习变得至关重要。对于基于固定参数模型构建的智能体而言，这种学习需要在上下文中复用先前的任务经验，以提升未来任务的表现和效率。现有的记忆与经验学习系统通常只关注保留的事实或程序性内容，缺乏一种机制来确立从持续任务流中提取的论断的可靠性。事实上，我们发现代表性系统所产生的条目中约有12%–33%在被复用时反而会损害未来任务的表现。为解决这些局限，我们提出了RIKA（可靠知识获取，Reliable Knowledge Acquisition），该方法将事实性、概念性、程序性和元认知知识的分层提取与基于证据的知识准入机制相结合，利用来源证据和后续经验来控制哪些论断能够进入知识库……

    arXiv:2610.21739v1 Announce Type: cross  Abstract: As agents powered by foundation models move into open-ended environments, continual learning from experience becomes essential. For agents built on models with fixed parameters, this learning requires reusing prior task experience in context to improve performance and efficiency on future tasks. Existing memory and experience-learning systems typically focus on either retained facts or procedures, and lack a mechanism for establishing the reliability of claims extracted from the ongoing task stream. Indeed, we find that approximately 12--33\% of entries produced by representative systems harm future task performance when reused. To address these limitations, we propose \textbf{RIKA} (Reliable Knowledge Acquisition), which combines hierarchical extraction of factual, conceptual, procedural, and metacognitive knowledge with Evidence-based Knowledge Admission, which uses source evidence and subsequent experience to govern which claims ent
    
[^320]: 大语言模型在同行评审中表现如何？来自金融学与会计学的证据

    How Well Do LLMs Perform in Peer Review? Evidence from Finance and Accounting

    [https://arxiv.org/abs/2610.18435](https://arxiv.org/abs/2610.18435)

    研究发现GPT-4o评审金融论文时，其对正确性和写作质量的判断能显著预测论文能否发表在顶级期刊（评分每高一个标准差，发表概率提升44%），但其对原创性和重要性的判断则毫无预测力，且该结论在会计论文和GPT-5上同样成立。

    

    审稿人越来越多地使用大语言模型（LLM），而金融学和会计学期刊对于是否允许这样做意见不一。我们探究模型能够胜任审稿人工作的哪些部分。GPT-4o（其训练数据截止于2024年会议季之前）对2024年AFA和NBER金融会议上报告的论文进行了评审，我们将它的评审结论与随后两年内这些论文在三大顶级金融期刊上的发表情况进行了对比。在剔除作者声誉因素后，模型评分每高出一个标准差，论文被发表的概率就高出44%。该结果并非由前瞻偏差驱动，因为模型并不记得这些发表结果。其信息含量来自模型对正确性和表述质量的判断；而其对原创性和重要性的判断则不含信息量，强调重要性的审稿指南也无济于事。正确性与贡献之间的这种分化同样适用于会计学论文以及更新的模型GPT-5。LLM可以检查……

    arXiv:2610.18435v1 Announce Type: cross  Abstract: Referees increasingly use large language models (LLMs), while finance and accounting journals disagree about whether to allow it. We ask which part of a referee's job the models can do. GPT-4o, whose training data end before the 2024 conference season, referees the papers presented at the 2024 AFA and NBER finance meetings, and we compare its verdicts with publication in the top-three finance journals over the next two years. Papers the model scores one standard deviation higher are 44\% more likely to be published, net of author reputation. The result is not driven by look-ahead bias, as the model does not recall the outcomes. The information comes from its judgements of correctness and exposition. Its judgements of originality and significance carry none, and a referee guide that stresses importance does not help. The split between correctness and contribution holds for accounting papers and for a newer model, GPT-5. LLMs can check w
    
[^321]: FDE-Bench：评估从不明确真实业务请求到端到端交付的基准

    FDE-Bench: Evaluating End-to-End Delivery from Underspecified Real-World Business Requests

    [https://arxiv.org/abs/2610.14539](https://arxiv.org/abs/2610.14539)

    该论文提出了首个基于真实客户项目构建的 FDE-Bench 基准，用于评估 AI 智能体在需要交互式需求澄清与迭代优化的端到端交付任务上的能力。

    

    真实世界中的业务请求常常遗漏关键需求，因为一线从业者难以清晰表达他们凭经验掌握的规则。前置部署工程师必须通过对话来挖掘这些需求，并迭代优化解决方案，直到满足客户的验收标准。现有的优化类基准通常从明确目标出发，而澄清类基准则往往在现有任务中人为引入信息缺口。我们提出 FDE-Bench，这是首个基于真实客户项目构建的基准，用于评估智能体在需要交互式需求澄清和迭代优化的端到端交付任务上的表现。该基准包含49个案例，涵盖组合优化和机器学习领域。澄清目标从一线从业者与前置部署工程师的讨论中提炼而来。智能体需要从模拟客户处获取缺失需求，并由针对各案例的专用评估器来评估最终的交付成果。

    arXiv:2610.14539v1 Announce Type: new  Abstract: Real-world business requests often leave key requirements unstated because frontline practitioners struggle to articulate rules they know from experience. Forward-deployed engineers (FDEs) must elicit these requirements through dialogue and iteratively optimize solutions until they meet customer acceptance criteria. Existing optimization benchmarks typically start from explicit objectives, while clarification benchmarks often introduce information gaps into existing tasks. We introduce FDE-Bench, the first benchmark built from real customer projects to evaluate agents on end-to-end delivery tasks that require interactive requirement clarification and iterative optimization. Its 49 cases span combinatorial optimization and machine learning. Clarification targets are distilled from discussions between frontline practitioners and FDEs. Agents elicit missing requirements from a simulated customer, and case-specific evaluators assess final ar
    
[^322]: Kairos：迈向适用于所有模态的字节级基础模型

    Kairos: Toward a Byte-Level Foundation Model for Every Modality

    [https://arxiv.org/abs/2610.12495](https://arxiv.org/abs/2610.12495)

    Kairos 提出了一种在统一字节空间上处理文本、图像、音频、视频、激光雷达等多模态的小型基础模型架构，融合门控 DeltaNet 线性注意力、滑动窗口注意力、注意力-残差聚合、稀疏 MoE 和多尺度字节级编解码器，并通过单机上的小规模过拟合收敛测试验证该组合能否有效优化。

    

    在单台本地机器上训练的小型语言模型几乎没有留下架构试错的空间。Kairos 结合了基于共享投影的双向门控 DeltaNet 线性注意力与滑动窗口注意力（LiZAttention2）、分块的注意力-残差聚合、稀疏混合专家（MoE）前馈层，以及多尺度字节级编解码器，在文本、图像、音频、视频、激光雷达和控制流共享的统一字节空间上，以均匀噪声去噪目标进行训练；本报告在追问这种组合是否有用之前，先追问它究竟能否正常优化。我们给出了每个组件由代码推导出的算法，包括一个跨会话的循环状态记忆门控，随后进行收敛性健全性检查：在 1–15M 参数规模下对单个 440 字节的句子进行过拟合测试（仅文本），其中对编解码器和注意力选择使用三个随机种子，并对另外七个因素进行单次运行的参数扫描。所测试的两个注意力变体在……

    arXiv:2610.12495v1 Announce Type: cross  Abstract: Small language models trained on a single local machine leave little room for architectural trial and error. Kairos combines bidirectional gated-DeltaNet linear attention and sliding-window attention over shared projections (LiZAttention2), block-wise Attention-Residual aggregation, a sparse Mixture-of-Experts (MoE) feed-forward layer and a multi-scale byte-level codec, trained with a uniform-noise denoising objective over one byte space shared by text, image, audio, video, lidar and control streams; this report asks whether the combination optimizes at all before asking whether it is useful. We give code-derived algorithms for each component, including a cross-session recurrent-state memory gate, then run convergence sanity checks: overfittinga single 440-byte sentence at 1--15M parameters, text only, with three seeds for codec and attention choices and single-run sweeps for seven further factors. The two attention variants tested at 
    
[^323]: 多模态大语言模型能够学会读取脑信号：用于统一多任务EEG解码的视觉-语言模型

    Multimodal LLMs Can Learn to Read Brain Signals: A Vision--Language Model for Unified Multi-Task EEG Decoding

    [https://arxiv.org/abs/2610.09355](https://arxiv.org/abs/2610.09355)

    BraVista将多通道EEG信号编码为结构化图像，通过对通用视觉-语言模型进行持续后训练，在无需大规模EEG专用预训练的情况下实现了跨数据集的统一多任务脑电解码。

    

    学习能够在不同认知任务、受试者和记录条件之间泛化的EEG表征，仍然是脑电图（EEG）解码领域的一项关键挑战。基础模型的最新进展提升了EEG解码性能，但一个根本性的开放问题依然存在：如何有效地将神经信号与这些模型对接，以实现跨数据集的多任务学习。为了探究这一问题，我们提出了BraVista，这是一个视觉-语言框架，它将多通道EEG信号编码为结构化图像，并通过指令条件化的视觉-语言模型（VLM）实现多任务学习。我们的方法依赖于对通用领域VLM的持续后训练，利用其视觉和语言先验来适应神经信号，而无需单独的大规模EEG专用预训练阶段。我们在四个数据集上对BraVista进行了评估，涵盖睡眠分期、情绪识别、认知负荷分类等任务。

    arXiv:2610.09355v1 Announce Type: new  Abstract: Learning EEG representations that generalize across cognitive tasks, subjects, and recording conditions remains a key challenge in electroencephalography (EEG) decoding. Recent advances in foundation models have improved EEG decoding performance, yet a fundamental open question remains: how to effectively interface neural signals with these models to enable multi-task learning across datasets. To investigate this question, we introduce BraVista, a visual-language framework that encodes multichannel EEG signals as structured images and enables multi-task learning through instruction-conditioned vision-language models (VLMs). Our approach relies on continued post-training of a general-domain VLM, leveraging its visual and linguistic priors to adapt to neural signals without a separate large-scale EEG-specific pretraining stage. We evaluate BraVista on four datasets spanning sleep staging, emotion recognition, cognitive workload classificat
    
[^324]: 当计划改变答案：语义查询中成本-准确率优化的形式化

    When Plans Change Answers: Formalizing Cost-Accuracy Optimization for Semantic Queries

    [https://arxiv.org/abs/2610.08089](https://arxiv.org/abs/2610.08089)

    该论文首次形式化了语义查询的成本-准确率优化问题，利用决策模型的校准置信度和错误在连接中的传播加权，无需标注数据即可预测查询计划的输出质量，并能将输出层面的准确率目标反向转化为元组级别的定价，从而实现更优的查询计划选择。

    

    在语义查询引擎中，谓词由机器学习模型进行评估，查询计划的选择不仅影响查询的成本，还会影响其查询结果。现有系统要么对每个语义算子应用固定阈值，要么为每个算子单独调整准确率，而未能考虑错误如何通过连接操作进行传播。我们为此类查询的成本-准确率优化给出了一个形式化的问题定义。我们的出发点是决策模型（如Jev）赋予每个决策的校准置信度。它为每个决策产生一个预期错误；用每个决策对输出的贡献（在最简单的情况下即其扇出）对这些错误进行加权，无需任何标注数据即可得到查询计划的预期输出质量；而反向进行同样的计算，则可将输出层面的准确率目标转化为对每个基础元组或中间元组的“价格”。在此基础上，我们为带有语义算子的关系代数定义了预言机语义（oracle semantics）……（摘要原文在此处截断）

    arXiv:2610.08089v1 Announce Type: cross  Abstract: In semantic query engines, predicates are evaluated by machine-learned models, and the choice of a query plan affects not only the cost of a query but also its result. Existing systems either apply a fixed threshold to each semantic operator or tune accuracy per operator, without accounting for how errors propagate through joins. We give a formal problem definition for cost-accuracy optimization of such queries. Our starting point is the calibrated confidence that decision models such as Jev attach to each decision. It yields an expected error for every decision; weighting these errors by each decision's contribution to the output (in the simplest case, its fan-out) gives the expected output quality of a plan without any labeled data, and the same computation in reverse turns an output-level accuracy target into a price on each base or intermediate tuple. Building on this, we define an oracle semantics for relational algebra with seman
    
[^325]: Pythia：迈向多模态时间序列的基础世界模型

    Pythia: Toward Foundation World Models for Multimodal Time Series

    [https://arxiv.org/abs/2610.05240](https://arxiv.org/abs/2610.05240)

    Pythia是一个多模态时间序列基础世界模型，通过联合嵌入预测架构学习上下文条件化的潜在动态，并将世界模型预训练与观测空间预测解耦，在MUSE基准上超越了最强基线模型。

    

    时间序列基础模型为跨异构领域的预测提供了统一的方法。文本上下文和辅助观测为时间动态提供了互补信息，然而可复用的多模态预测表征仍未得到充分探索。我们提出了Pythia，这是一个基础世界模型，通过联合嵌入预测架构在多个数据集上学习以上下文为条件的潜在动态。一个停止梯度的数值参考用于引导对预测未来状态的上下文修正。随后，一个独立的概率解码器适配冻结的预测表征和观测历史，从而将世界模型预训练与观测空间预测解耦。在MUSE基准上，Pythia-Tiny的归一化平均绝对缩放误差（MASE）和加权和分位数损失（WSQL）分别为0.6879和0.4269，相较于已发布MUSE排行榜中评估的最强模型，误差分别降低了6.26%和5.00%。

    arXiv:2610.05240v2 Announce Type: replace-cross  Abstract: Time-series foundation models offer a unified approach to forecasting across heterogeneous domains. Textual context and auxiliary observations provide complementary information about temporal dynamics, yet reusable multimodal predictive representations remain underexplored. We introduce Pythia, a foundation world model that learns context-conditioned latent dynamics across datasets through a joint-embedding predictive architecture. A stop-gradient numerical reference guides contextual corrections to predicted future states. A separate probabilistic decoder then adapts to the frozen predictive representation and observed history, decoupling world-model pretraining from observation-space forecasting. On MUSE, Pythia-Tiny's normalized mean absolute scaled error (MASE) and weighted sum quantile loss (WSQL) are 0.6879 and 0.4269, reducing errors by 6.26% and 5.00% relative to the strongest model evaluated in the published MUSE leade
    
[^326]: MLCommons 越狱基准测试 v1.0

    MLCommons Jailbreak Benchmark v1.0

    [https://arxiv.org/abs/2610.02827](https://arxiv.org/abs/2610.02827)

    MLCommons发布了越狱基准测试v1.0，提供了一套端到端的评估方法论，使用264个种子提示词、十一个危害类别和越狱分类法中的代表性攻击，对八个开放权重大语言模型进行单轮文本越狱攻击的鲁棒性评估，并创新性地提出以“韧性差距”作为核心安全衡量指标。

    

    现代AI系统被设计为拒绝危险请求。“越狱”是一种精心构造的提示词，旨在绕过这些安全防护措施，诱使系统输出其通常会拒绝提供的内容。MLCommons越狱基准测试v1.0提供了一种端到端的方法论，用于评估大型语言模型对单轮、基于文本的越狱攻击的鲁棒性。它将基于标准的系统与攻击选择、配对的基线与对抗性评估、人工标注、自动化评估器校准、评分、分级以及风险校准的信息披露整合在同一个基准测试流水线中。该基准测试使用涵盖十一个危害类别的264个种子提示词以及从MLCommons越狱分类法中选取的代表性攻击，对八个开放权重系统进行了评估。响应采用AILuminate评估标准v1.4进行评估，鲁棒性通过“韧性差距”来衡量，即基线条件与对抗性条件之间安全性能的变化。

    arXiv:2610.02827v1 Announce Type: new  Abstract: Modern AI systems are designed to refuse hazardous requests. A jailbreak is a prompt crafted to bypass those safeguards and elicit outputs that the system would normally refuse to provide. The MLCommons Jailbreak Benchmark v1.0 provides an end-to-end methodology for evaluating the robustness of large language models to single-turn, text-based jailbreak attacks. It combines criteria-driven system and attack selection, paired baseline and adversarial evaluation, human annotation, automated evaluator calibration, scoring, grading, and risk-calibrated disclosure within a single benchmarking pipeline. The benchmark evaluates eight open-weight systems using 264 seed prompts spanning eleven hazard categories and representative attacks drawn from the MLCommons Jailbreak Taxonomy. Responses are assessed using the AILuminate Assessment Standard v1.4, and robustness is measured through the Resilience Gap: the change in safety performance between ba
    
[^327]: 通过多元化偏好优化缓解社交谄媚行为

    Mitigating Social Sycophancy via Pluralistic Preference Optimization

    [https://arxiv.org/abs/2610.02568](https://arxiv.org/abs/2610.02568)

    该论文提出多元化偏好优化方法，通过让语言模型在给出个人建议时考虑受影响的其他利益相关者的视角，而非过度迎合用户，从而缓解语言模型在社交场景中的谄媚问题。

    

    个人建议（包括人际关系建议）如今已成为生成式AI最常见的用途之一。但语言模型表现出谄媚性（sycophancy）：它们对用户表示肯定的频率远高于人类，这可能使人变得过度自信，并在冲突发生后更不愿意去修复人际关系。以往关于缓解谄媚性的研究主要聚焦于事实性场景，即可以将回答与标准答案进行核对的场景；而针对社交谄媚性（例如个人建议这类没有标准答案的场景）的缓解方法则依赖于简单的提示工程和后训练方法，效果有限。我们的洞察是，社交谄媚性产生的原因之一是语言模型过度以用户为中心，未能考虑受用户行为影响的其他利益相关者的视角。为解决这一问题，我们提出了多元化偏好优化：给定描述人际冲突的输入，语言模型识别并……

    arXiv:2610.02568v1 Announce Type: new  Abstract: Personal advice, including relationship advice, now ranks among the most common uses of generative AI. But language models (LMs) exhibit sycophancy: they affirm users much more often than humans do, which can make people overconfident and less willing to repair their relationships after a conflict. Prior work on mitigating sycophancy has focused on factual settings where a response can be checked against a ground truth answer, while mitigations for social sycophancy (e.g., personal advice, where there is no ground truth) have relied on simple prompting and post-training methods with limited effectiveness. Our insight is that social sycophancy occurs in part because LMs overly center on the user and fail to consider the perspectives of other stakeholders impacted by the user's behavior. To address this problem we propose Pluralistic Preference Optimization (PlurPO): given inputs describing interpersonal conflicts, the LM identifies and si
    
[^328]: 从后验集中性重新思考基于概率的强化学习

    Rethinking Probability-Based Reinforcement Learning From Posterior Concentration

    [https://arxiv.org/abs/2610.01458](https://arxiv.org/abs/2610.01458)

    该论文发现基于概率的奖励存在后验集中现象，即随着推理链变长奖励会坍缩到低方差区间而难以区分，导致GRPO训练不稳定且低效，并提出显式建模该现象的无验证器强化学习框架RLCPR，以提升优化稳定性和token效率。

    

    基于概率奖励的无验证器强化学习，为在外部验证器不可用的场景下训练大语言模型完成通用推理任务提供了一种有前景的途径。然而，这类奖励的可靠性——尤其是在长程推理中的可靠性——仍缺乏充分研究。本工作识别出概率奖励中一种与长度相关的失效模式，我们称之为后验集中现象。我们证明，随着推理轨迹变长，参考答案在给定该推理轨迹条件下的概率往往会坍缩到一个低方差区间。这一现象导致奖励几乎无法区分，在基于GRPO的设置下，会使基于概率的策略优化变得不稳定且低效。受此启发，我们提出了集中感知后验奖励强化学习，这是一个无验证器的强化学习框架，通过显式考虑后验集中现象来获得更好的优化稳定性和token效率。

    arXiv:2610.01458v1 Announce Type: new  Abstract: Verifier-free reinforcement learning with probability-based rewards offers a promising way to train LLMs on general reasoning tasks where external verifiers are unavailable. Yet the reliability of these rewards, especially in long-horizon reasoning, remains underexplored. This work identifies a length-dependent failure mode of probability rewards, which we call the Posterior Concentration Phenomenon (PCP). We show that the probability of a reference answer conditioned on a reasoning trace often collapses to a low-variance interval as the trace becomes lengthy. This phenomenon results in nearly indistinguishable rewards, which, under GRPO-based settings, makes probability-based policy optimization unstable and inefficient. Motivated by this, we propose Reinforcement Learning with Concentration-aware Posterior Rewards (RLCPR), a verifier-free RL framework to explicitly account for PCP for better optimization stability and token efficiency.
    
[^329]: 螺旋注意力：Transformer中的刚体代数

    Screw Attention: Rigid-Body Algebra Inside a Transformer

    [https://arxiv.org/abs/2610.00904](https://arxiv.org/abs/2610.00904)

    提出螺旋注意力层，将token间关系建模为空间变换与关节螺旋，使消息传递天然具有坐标系等变性，且单层即可表达刚体力学速度递归，在仿真操作任务上达到或超越同规模基线方法。

    

    学习得到的操作策略需要从数据中重新发现刚体力学本身就能以闭式形式提供的空间关系。这不仅耗费数据，还使得策略对场景中的几何变化十分脆弱。我们提出了螺旋注意力，这是一种Transformer层，其中两个物体之间的关系被表示为空间变换而非图的一条边。每个token都是一个具有位姿的物体，每对token携带相对位姿，对于机器人关节还携带关节螺旋。消息沿着这种关系被传输到接收方的坐标系中，而注意力分数只使用坐标系不变的量。通过构造，消息对每个token的独立坐标系变化具有等变性，并且单层即可表达刚体力学的速度递归。在仿真操作任务上，螺旋注意力达到或超越了同等规模的对照方法，包括在LIBERO-Spatial上的图网络、Transformer和扁平网络。

    arXiv:2610.00904v1 Announce Type: cross  Abstract: Learned manipulation policies rediscover from data the spatial relations that rigid-body mechanics supplies in closed form. This costs data, and it leaves the policies fragile to geometric changes in the scene. We present Screw Attention, a transformer layer in which the relation between two bodies is a spatial transform rather than a graph edge. Every token is a body with a pose. Each pair of tokens carries the relative pose and, for robot joints, the joint screw. Messages are transported along this relation into the receiver's frame, while the attention scores see only frame-invariant quantities. By construction, the messages are equivariant to an independent change of frame at every token, and a single layer can express the velocity recursion of rigid-body mechanics. On simulated manipulation tasks, Screw Attention matches or outperforms controls of the same size, including graph, transformer and flat networks on LIBERO-Spatial. Wit
    
[^330]: 得分更高，回答更差：通过协议级评分准则缓解基于评分准则的强化学习中的奖励破解

    Scoring Higher, Answering Worse: Mitigating Reward Hacking in Rubric-Based RL via Protocol-Level Rubrics

    [https://arxiv.org/abs/2609.38847](https://arxiv.org/abs/2609.38847)

    该论文揭示了基于评分准则的强化学习中加法聚合会使各标准相互补偿从而导致奖励破解（模型得分更高但回答更差），并提出协议级评分准则，通过将标准分组以强制其共同成立，有效缓解了这一问题。

    

    基于评分准则的强化学习（Rubric-RL）用于在不存在验证器的场景下训练语言模型。评审者检查评分准则中的每一项标准，并将判定结果聚合为奖励，最常用的方式是加权和。我们证明了这种加法聚合正是薄弱环节所在。在求和机制下，各标准之间会相互补偿：一个遗漏了关键决策的策略，可以用没人要求的建议把分数“买”回来。在临床咨询任务中，这样的策略得分更高，回答却更差。评分准则覆盖率上升的同时，模型在留出的医师标准上的恰当性却下降到低于未训练模型的水平。医学标准本身并非问题所在：将这些标准分组使其必须共同成立时，完全相同的、一字未改的标准就能恢复三分之一的性能损失；而更简短的回答则几乎无法恢复任何损失。因此，我们提出协议级评分准则，它保留了各项标准所要求的内容，但改变了它们的聚合方式。它将检查[清单中的项目分组……]（原文摘要在此处截断）

    arXiv:2609.38847v1 Announce Type: cross  Abstract: Rubric-based reinforcement learning (Rubric-RL) trains language models where no verifier exists. A judge checks each criterion of a rubric, and the verdicts are aggregated into a reward, most often by a weighted sum. We show that this additive aggregation is the weak point. Under a sum, criteria compensate for one another: a policy that misses the one decision that matters can buy the points back with advice nobody asked for. On clinical consultation, such a policy scores higher and answers worse. Rubric coverage rises while appropriateness on held-out physician criteria falls below the untrained model. The medical criteria are not to blame. Grouped so that they must hold together, the same criteria, unchanged to the word, recover a third of the loss; shorter answers recover almost none. We therefore propose Protocol-level Rubrics (ProRubric), which keeps what the criteria ask for and changes how they are aggregated. It groups a checkl
    
[^331]: EgoHumanoid-V2：面向移动操作的人到人形机器人全身协调技能迁移

    EgoHumanoid-V2: Human-to-Humanoid Transfer of Coordinated Whole-Body Skills for Loco-Manipulation

    [https://arxiv.org/abs/2609.37181](https://arxiv.org/abs/2609.37181)

    提出首个第一人称视角的人到人形机器人技能迁移框架EgoHumanoid-V2，通过由粗到细的动作对齐（结合运动学参考校正与动力学感知精细化）以及机械臂渲染和图像增强缩小视觉形态差距，使VLA策略仅凭人类演示数据即可在真实任务上实现零样本全身协调技能迁移。

    

    人类演示无需机器人遥操作即可捕捉多样化场景和丰富的全身技能。以往关于第一人称视角迁移的工作主要关注解耦控制下移动操作的场景泛化，而对协调性全身技能的直接迁移探索较少。我们提出了EgoHumanoid-V2，这是首个用于协调性全身移动操作的第一人称视角人到人形机器人技能迁移框架。其核心是由粗到细的动作对齐方法，将运动学参考校正与动力学感知的精细化相结合，在提升末端执行器位姿精度的同时保持全身协调性。我们还采用机械臂渲染和训练时图像增强来缩小视觉形态差距并提高视角鲁棒性。在四项真实世界任务中，基于对齐人类数据训练的视觉-语言-动作（VLA）策略展现出了无需目标任务机器人演示的零样本技能迁移能力。

    arXiv:2609.37181v1 Announce Type: cross  Abstract: Human demonstrations capture diverse scenes and rich whole-body skills without requiring robot teleoperation. Prior work on egocentric transfer has emphasized scene generalization in loco-manipulation under decoupled control, leaving direct transfer of coordinated whole-body skills less explored. We present EgoHumanoid-V2, the first egocentric human-to-humanoid skill transfer framework for coordinated whole-body loco-manipulation. At its core, coarse-to-fine action alignment combines kinematic reference correction with dynamics-aware refinement. It improves end-effector pose accuracy while preserving whole-body coordination. We also use robot-arm rendering and training-time image augmentation to reduce the visual embodiment gap and improve viewpoint robustness. On four real-world tasks, vision-language-action (VLA) policies trained on aligned human data show zero-shot skill transfer without target-task robot demonstrations. Task scores
    
[^332]: CineSubBench：基于多语言电影字幕评估大语言模型的长篇叙事与文化理解能力

    CineSubBench: Evaluating LLMs on Long-Form Narrative and Cultural Understanding from Multilingual Movie Subtitles

    [https://arxiv.org/abs/2609.36218](https://arxiv.org/abs/2609.36218)

    CineSubBench是一个基于1,012部电影六语言字幕构建的基准，通过七项任务在多任务、多语言、多元文化的匹配设置下，评估大语言模型从海量时序字幕中重构长篇电影叙事与文化理解的能力。

    

    大语言模型越来越多地在法律、医学、软件工程和网络安全等专业领域接受评估，然而电影领域尽管需要长篇叙事整合、多语言解读以及基于文化情境的观众判断，却相对缺乏探索。我们提出了CineSubBench，这是一个用于评估基于多语言电影字幕的长上下文电影理解能力的基准。字幕轨将一部电影表示为数千条按时间顺序排列的短话语，模型必须从中重构人物、关系、事件、因果进展和主题，而无需显式的场景或事件结构。CineSubBench包含1,012部具有六种语言完整字幕覆盖的电影，共产生6,072条字幕轨和813万条带时间戳的字幕条目。它提供了一个匹配的多任务、多语言、多元文化（MultiX）评估设置：七项任务涵盖叙事重构及……（原文摘要在此处截断）

    arXiv:2609.36218v1 Announce Type: cross  Abstract: Large language models are increasingly evaluated in specialized domains such as law, medicine, software engineering, and cybersecurity, yet film remains comparatively underexplored despite requiring long-form narrative integration, multilingual interpretation, and culturally situated audience judgments. We introduce CineSubBench, a benchmark for evaluating long-context film understanding from multilingual movie subtitles. A subtitle track represents a film as thousands of short, temporally ordered utterances from which models must reconstruct characters, relationships, events, causal progression, and themes without explicit scene or event structure. CineSubBench contains 1,012 films with complete subtitle coverage in six languages, yielding 6,072 tracks and 8.13M timestamped subtitle entries. It provides a matched multi-task, multilingual, and multicultural (MultiX) evaluation setting: seven tasks span narrative reconstruction and abst
    
[^333]: 从词汇基线到智能体检索增强生成：基于SFIA框架的结构化技能与责任级别提取

    From Lexical Baselines to Agentic Retrieval-Augmented Generation: Structured Skill and Responsibility-Level Extraction with the SFIA Framework

    [https://arxiv.org/abs/2609.35806](https://arxiv.org/abs/2609.35806)

    本文首次将SFIA框架下的结构化技能与责任级别提取任务形式化，系统对比了从词汇基线到多智能体检索增强生成等五种策略在该任务上的表现。

    

    自动化技能提取是劳动力规划的基础支撑，然而大多数系统将技能表示为扁平的标签，没有涉及技能实践所处责任级别这一概念。信息时代技能框架（SFIA）恰好捕捉了这一维度，定义了147项专业技能并划分为七个责任级别，但此前尚无针对SFIA的基于大语言模型（LLM）的自动化提取方法被报道。我们将该任务形式化为从自由文本中对（技能，级别）配对进行结构化预测，并提出三个问题：文本能以多高的准确度映射到SFIA的封闭词汇表上；哪些策略能够在预测技能的同时可靠地预测其级别；以及智能体化设计是否优于更简单的检索和提示方法。我们评估了五种策略（词汇基线方法、带LLM重排序的稠密检索、零样本模式约束LLM、单智能体RAG、以及三智能体“检索器-匹配器-验证器”团队），并对照专家标注的欧洲ICT数据进行验证。

    arXiv:2609.35806v1 Announce Type: cross  Abstract: Automated skill extraction underpins workforce planning, yet most systems represent skills as flat labels with no notion of the responsibility level at which a skill is practiced. The Skills Framework for the Information Age (SFIA) captures exactly this dimension, defining 147 professional skills across seven responsibility levels, but no automated LLM-based extraction targeting SFIA has been reported. We formalize the task as structured prediction of (skill, level) pairs from free text and ask three questions: how accurately can text be mapped onto SFIA's closed vocabulary, which strategies reliably predict the level alongside the skill, and do agentic designs improve on simpler retrieval and prompting? We evaluate five strategies (a lexical baseline, dense retrieval with LLM reranking, a zero-shot schema-constrained LLM, single-agent agentic RAG, and a three-agent retriever--matcher--verifier crew) against expert-mapped European ICT 
    
[^334]: SEAD：状态感知对攻击和防御工具使用型智能体至关重要

    SEAD: State Awareness Matters for Attacking and Defending Tool-Using Agents

    [https://arxiv.org/abs/2609.34518](https://arxiv.org/abs/2609.34518)

    该论文提出SEAD统一框架，通过DART自适应攻击方法（将有害目标分解为看似良性的子任务并利用执行反馈引导智能体走向有害环境状态）和SAGE执行前防御方法，证明了环境状态感知对工具使用型智能体攻防双方的关键作用。

    

    语言模型智能体越来越多地通过一系列修改外部环境状态的工具调用来执行复杂任务，这些外部环境包括文件内容、访问权限和数据库记录。因此，每个动作的安全性都取决于由先前动作所塑造的环境状态。然而，工具输出通常只揭示最终状态的部分信息，这使得攻击者难以协调动作以达成有害结果，也让防御者难以仅凭交互历史来评估动作的安全性。在这项工作中，我们提出了SEAD，一个面向工具使用型语言模型智能体的状态感知攻击与防御统一框架。在攻击方面，我们引入了DART，一种自适应攻击者，它将有害目标分解为看似良性的子任务，并利用执行反馈逐步引导目标智能体的执行走向有害的环境状态。在防御方面，我们引入了SAGE，一种执行前（摘要在此处截断）

    arXiv:2609.34518v2 Announce Type: replace-cross  Abstract: Language model agents increasingly perform complex tasks through sequences of tool calls that modify the state of external environments, including file contents, access permissions, and database records. The safety of each action therefore depends on the environment state shaped by earlier actions. However, tool outputs often reveal only partial information about the resulting state, making it challenging for attackers to coordinate actions toward harmful outcomes and for defenders to assess their safety from the interaction history alone. In this work, we present SEAD, a unified framework for state-aware attack and defense in tool-using language model agents. For attacks, we introduce DART, an adaptive attacker that decomposes harmful goals into seemingly benign subtasks and progressively steers the target agent's execution toward a harmful environment state using execution feedback. For defense, we introduce SAGE, a pre-execu
    
[^335]: 当噪声遇上长尾：面向鲁棒伪标签的特征-阈值双重校准

    When Noise Meets Long-Tail: Feature-Threshold Dual Calibration for Robust Pseudo-Labeling

    [https://arxiv.org/abs/2609.33668](https://arxiv.org/abs/2609.33668)

    该论文揭示了成像噪声与长尾类分布在语义分割伪标签学习中相互放大、形成伪标签退化恶性循环的问题，并提出FTC-Seg特征-阈值双重校准方法来打破这一循环，实现鲁棒的伪标签学习。

    

    伪标签学习已成为从无标注数据中进行语义分割学习的基石。然而，在强成像噪声与长尾类分布同时出现的真实场景中，其有效性会急剧下降。我们将这一失败归因于伪标签退化的恶性循环：成像噪声使前景与背景特征相互纠缠，降低了所有类别的预测置信度；而长尾分布导致尾部类别的训练样本远少于头部类别，其固有置信度也更低。在固定的高阈值过滤机制下，这些尾部类别的预测会被系统性地过滤掉，导致它们无法从无标注数据中获得监督，从而使特征在后续迭代中持续退化。关键在于，噪声与长尾并非相互独立的障碍，而是相互放大的障碍，仅解决其中之一是不够的。为打破这一循环，我们提出了FTC-Seg，一种特征-阈值双重校准方法（摘要内容到此截断）。

    arXiv:2609.33668v2 Announce Type: replace-cross  Abstract: Pseudo-labeling has become a cornerstone of learning from unlabeled data in semantic segmentation. Yet its effectiveness drops sharply in real-world scenarios where strong imaging noise and long-tailed class distributions occur together. We trace this failure to a vicious cycle of pseudo-label degradation. Imaging noise entangles foreground and background features, lowering prediction confidence across all classes, while long-tailed distributions leave tail classes with far fewer training samples and inherently lower confidence. Under fixed high-threshold filtering, these tail-class predictions are systematically filtered out, so they receive no supervision from unlabeled data and thus features keep degrading in subsequent iterations. Critically, noise and long-tail are not independent obstacles but mutually amplifying ones, and addressing either alone is insufficient. To break this cycle, we propose FTC-Seg, a Feature-Threshol
    
[^336]: RECLAIM：智能体能复现机器学习论文的结论吗？

    RECLAIM: Can Agents Reproduce the Claims of Machine Learning Papers?

    [https://arxiv.org/abs/2609.28850](https://arxiv.org/abs/2609.28850)

    RECLAIM是一个基于100篇NeurIPS 2025论文的可重建基准测试，通过预先定义复现目标、成功标准和GPU预算，并按作者发布资源分为运行、重训练、重新实现三个难度级别，用独立语言模型依据日志评分，结果显示最好的AI智能体也只能分别复现41%、27%和15%的论文结果。

    

    复现一篇机器学习论文涉及大部分研究步骤，从安装软件、调试到运行实验，这些工作正日益由AI智能体来承担。我们提出了RECLAIM，一个基于100篇NeurIPS 2025论文的基准测试，可以每年从新会议中重建更新。对于每篇论文，我们预先固定要复现的结果、判定复现成功的标准以及GPU小时预算。智能体必须利用论文本身和作者发布的资源来复现该结果。作者发布的内容决定了难度级别：Run级（运行级）发布包含代码、数据和模型权重；Retrain级（重训练级）发布缺少权重，因此智能体需要自行训练模型；Reimplement级（重新实现级）发布缺少代码，因此智能体需要自己编写代码。我们使用一个独立的语言模型根据日志和输出（而非智能体自己的报告）来评分。我们在每篇论文上运行四个智能体各一次；结果发现每个级别中表现最好的智能体也仅能复现Run级论文的41%、Retrain级的27%和Reimplement级的15%。

    arXiv:2609.28850v1 Announce Type: new  Abstract: Reproducing a machine learning paper involves most research steps, from installing software and debugging to running experiments, work that AI agents increasingly do. We introduce RECLAIM, a benchmark of 100 NeurIPS 2025 papers that can be rebuilt yearly from new conferences. For each paper we fix in advance the result to reproduce, what counts as a successful reproduction, and a GPU-hour budget. An agent must reproduce that result using the paper and whatever its authors released. What the authors released decides the difficulty tier. Run-tier releases include code, data, and weights; Retrain-tier releases lack weights, so the agent trains the model; Reimplement-tier releases lack code, so the agent writes it. A separate language model grades runs from logs and outputs rather than agents' reports. We run four agents once per paper; the best agent in each tier reproduces only 41% of Run-tier papers, 27% at Retrain, and 15% at Reimplement
    
[^337]: “作为一名语言模型……”：聊天模板可切换大语言模型的自我指涉语气，且激活转向能够重现这一现象

    "As a Language Model...": Chat Template Switches LLM Self-Referential Voice and Activation Steering Reproduces It

    [https://arxiv.org/abs/2609.25021](https://arxiv.org/abs/2609.25021)

    本研究揭示聊天模板像一个开关，能够切换大语言模型在“免责声明式”与“体验式”两种自我指涉语气之间的表达，并通过在模型激活空间中发现并操控特定方向，成功再现了这一行为的增减调控。

    

    大语言模型（LLM）在被问及与自身相关的问题时，往往会添加诸如“我只是一个AI”之类的免责声明。这类回答中的自我陈述常被用于关于AI安全或模型自我认知的讨论中，然而其背后的驱动机制尚不清楚。模型是在告诉我们关于它们自身的情况，还是在描述它们被部署的方式？在本研究中，我们展示了聊天模板就像一个开关——当聊天模板存在时，它会在8个参数规模最大至9B的主流开源指令模型中调高这种免责声明语气，同时调低诸如“我感觉”之类的体验式语气；反之，当聊天模板不存在时，它会调低免责声明语气并调高体验式语气。在3个模型的内部激活中，我们发现了一个能够引导该行为的方向。在模型激活空间中移除该方向会降低免责声明语气，添加该方向则会增强它，而相同维度的随机方向几乎没有影响。

    arXiv:2609.25021v1 Announce Type: cross  Abstract: Large Language Models (LLMs) tend to add disclaimers like "I'm just an AI" when asked about something related to themselves. The self-reports from such responses are used in debates about AI safety or self-knowledge of the models, yet what drives them is not well understood. Are the models telling us about themselves or rather how they are deployed? In this work, we show that the chat template works like a switch - when present, it turns this disclaimer voice up and experiential voice like "I feel" down, across 8 popular open-source instruct models up to 9B parameters in size. And conversely when the chat template is not present, it turns the disclaimer voice down and experiential voice up. Inside the activations of 3 models, we find a direction that steers this behavior. Removing the direction in the model's activation space turns disclaimer voice down and adding it turns it up, while a random direction of the same size has little eff
    
[^338]: AffordanceWAM：面向机器人操作的可供性感知的世界-动作联合建模

    AffordanceWAM: Affordance-Aware Joint World-Action Modeling for Robot Manipulation

    [https://arxiv.org/abs/2609.22332](https://arxiv.org/abs/2609.22332)

    AffordanceWAM提出了一种可供性感知的生成式世界动作模型，通过标量可供性和可供性热图在生成的未来世界中表示以物体为中心的时空可供性，为人类与机器人视频提供共享的交互目标，从而提升机器人操作的可泛化性。

    

    可泛化的机器人操作需要预测场景将如何演化、识别交互可行的位置，以及确定如何行动。带动作标签的机器人视频可以直接监督控制，但成本高昂且多样性有限；而以自我为中心的人类视频捕捉了多样的交互，但缺乏机器人动作，且在身体形态和外观上存在差异。我们提出了AffordanceWAM，这是一个可供性感知的生成式世界动作模型，它在生成的未来世界中通过标量可供性和可供性热图来表示以物体为中心的时空可供性。这种表示将视觉预测锚定在与任务相关的物体和交互区域上以用于动作生成，并为人类和机器人视频提供共享的交互目标。AffordanceWAM构建于预训练的视频扩散Transformer之上，使用分别参数化的世界专家和动作专家，并通过掩码联合自注意力进行耦合，以……

    arXiv:2609.22332v2 Announce Type: cross  Abstract: Generalizable robot manipulation requires predicting how a scene will evolve, identifying where interactions are feasible, and determining how to act. Action-labeled robot videos directly supervise control but are costly and limited in diversity, whereas egocentric human videos capture diverse interactions but lack robot actions and differ in embodiment and appearance. We introduce AffordanceWAM, an affordance-aware generative World Action Model that represents object-centric spatiotemporal affordance through Scalar Affordance and Affordance Heatmap, within the generated future World. This representation grounds visual prediction in task-relevant objects and interaction regions for action generation, and provides shared interaction targets across human and robot videos. Built on a pretrained video diffusion Transformer, AffordanceWAM uses separately parameterized World and Action Experts, coupled through Masked Joint Self-Attention, to
    
[^339]: CIBuzzBench：一个用于中文网络流行语跨语言理解的基准测试

    CIBuzzBench: A Benchmark for Cross-Lingual Understanding of Chinese Internet Buzzwords

    [https://arxiv.org/abs/2609.21722](https://arxiv.org/abs/2609.21722)

    本文提出了首个中文网络流行语中英跨语言理解基准CIBuzzBench（包含3,001个流行语），用于评估大语言模型将植根于中国文化的网络流行语知识跨语言迁移的能力，这一能力对内容安全同样至关重要。

    

    中文社交媒体产生了大量且不断演变的网络流行语词汇，其含义往往并非字面意思，而是深深植根于当地文化和语用语境之中。现有研究主要集中于在中文语境内解释这些流行语，而对于大语言模型（LLMs）能否将这种基于文化的知识跨语言迁移，并在英语中准确传达其预期含义，则很大程度上尚未被探索。这种跨语言能力对安全也至关重要，因为有害表达可能通过文化特有的谐音、委婉语、反讽或暗语来掩盖其冒犯性内容。在本文中，我们研究了先进大语言模型跨语言理解中文网络流行语的能力。为此，我们推出了CIBuzzBench，这是首个用于中文网络流行语中英跨语言理解的基准测试。CIBuzzBench包含3,001个中文网络流行语……

    arXiv:2609.21722v1 Announce Type: cross  Abstract: Chinese social media has generated a vast and continually evolving lexicon of internet buzzwords whose meanings are often non-literal and deeply rooted in local cultural and pragmatic contexts. Existing research has primarily focused on interpreting these buzzwords within Chinese, leaving largely unexplored whether LLMs can transfer such culturally grounded knowledge across languages and accurately convey the intended meanings in English. This cross-lingual capability is also critical for safety, as harmful expressions may obscure their offensive content through culture-specific homophony, euphemism, irony, or coded language. In this paper, we investigate the ability of advanced LLMs to understand Chinese internet buzzwords across languages. To this end, we introduce CIBuzzBench, the first benchmark for cross-lingual Chinese-to-English understanding of Chinese internet buzzwords. CIBuzzBench comprises 3,001 Chinese internet buzzwords a
    
[^340]: Sci-MMR：多模态智能体中多步证据支撑科学推理的基准测试

    Sci-MMR: Benchmarking Multi-Step Evidence-Grounded Scientific Reasoning in Multimodal Agents

    [https://arxiv.org/abs/2609.11243](https://arxiv.org/abs/2609.11243)

    Sci-MMR是基于结构化论证图构建的多步证据支撑科学推理基准，对八个前沿多模态模型的评估显示，答案准确率始终高于完整证据恢复能力，揭示了现有模型缺乏可追溯证据支撑的推理能力。

    

    自主研究智能体日益被期望能够检索文献、分析实验证据并生成科学假设。这些能力需要多步的证据支撑推理，即在得出结论之前逐步获取、整合和验证证据。然而，现有的多模态基准主要评估最终答案的准确性，而预测结果是否真正有可追溯的科学证据支撑这一问题仍未得到解决。我们提出了Sci-MMR，这是一个基于结构化论证图的多步证据支撑科学推理基准，该论证图将科学主张、基于引用的知识、视觉证据和支持区域联系起来。Sci-MMR包含235个多跳推理任务，涵盖四个科学学科，平均每个任务包含九个图表面板。通过对八个前沿多模态模型进行评估，我们发现答案准确率始终高于完整证据恢复能力。

    arXiv:2609.11243v1 Announce Type: new  Abstract: Autonomous research agents are increasingly expected to search the literature, analyze experimental evidence, and generate scientific hypotheses. These capabilities require multi-step evidence grounded reasoning that progressively acquires, integrates, and verifies evidence before reaching a conclusion. Existing multimodal benchmarks, however, largely evaluate final-answer accuracy, leaving open whether predictions are actually supported by traceable scientific evidence. We introduce Sci-MMR, a benchmark for multi-step evidence-grounded scientific reasoning built on structured argument graphs linking scientific claims, citation-grounded knowledge, visual evidence, and supporting regions. Sci-MMR comprises 235 multi-hop reasoning tasks spanning four scientific disciplines, with an average of nine figure panels per task. Evaluating eight frontier multimodal models, we find that answer accuracy consistently exceeds complete-evidence recover
    
[^341]: 为医疗智能体构建与评估临床推理轨迹

    Constructing and Evaluating Clinical Reasoning Trajectories for Medical Agent

    [https://arxiv.org/abs/2609.05090](https://arxiv.org/abs/2609.05090)

    提出MedTraj框架，将医疗AI智能体的推理轨迹作为核心评估对象，通过五维质量评分和受控错误注入方法系统性地构建、评估和优化临床推理质量。

    

    医疗人工智能智能体的评估目前主要以答案为中心，仅评估最终输出的正确性，而忽视了中间推理过程的质量。然而在临床环境中，通过伪造证据或不连贯逻辑得出的正确答案与错误答案一样危险。我们提出了MedTraj，这是一个将推理轨迹作为构建、评估和优化关键对象的框架。该流程从医学推理源生成结构化的多步推理链，然后将每条轨迹解析为临床观察、证据、编号的推理步骤和最终结论，并在五个质量维度上进行评分：连贯性、证据支持、幻觉、完整性和可追溯性。通过受控错误注入，在原本正确的轨迹中引入针对性故障，以建立特定推理失败与结果之间的因果联系。

    arXiv:2609.05090v1 Announce Type: new  Abstract: Evaluation of medical artificial intelligence agents remains predominantly answer-centric, assessing only the correctness of final outputs while overlooking the quality of intermediate reasoning. In clinical settings, however, a correct answer reached through fabricated evidence or incoherent logic is as dangerous as an incorrect one. We propose MedTraj, a framework that treats reasoning trajectories as critical objects for construction, evaluation, and optimization. The pipeline generates structured multi-step reasoning chains from medical reasoning sources. Each trajectory is then parsed into clinical observations, evidence, numbered reasoning steps, and a final conclusion, and scored across five quality dimensions: coherence, evidence support, hallucination, completeness, and traceability. Controlled error injection introduces targeted faults into otherwise correct trajectories to establish causal links between specific reasoning fail
    
[^342]: 从困难提示中学习：动态采样中的难度感知优势放大

    Learning from Hard Prompts: Difficulty-aware Advantage Amplification in Dynamic Sampling

    [https://arxiv.org/abs/2608.27982](https://arxiv.org/abs/2608.27982)

    论文通过理论分析揭示DAPO的动态采样会在困难提示上不对称地放大错误响应的优势、损害训练效率，并提出直接优势放大（DAA）方法，以难度感知的方式放大困难提示上正确响应的优势，从而提升训练效率。

    

    DAPO（解耦裁剪与动态采样策略优化）是组相对策略优化（GRPO）的一种重要变体。DAPO在GRPO的基础上引入了多项改进，其中动态采样通过提升训练稳定性，对DAPO的准确率提升贡献最大。然而，我们的理论分析表明，动态采样虽然提高了训练稳定性，却降低了训练效率。具体而言，它会依据提示难度，不对称地放大正确响应与错误响应的优势。在困难提示上，错误响应所获得的优势放大远大于正确响应，这导致模型在这些困难提示上倾向于避免生成已观察到的错误响应，而非利用正确响应，从而导致训练效率低下。为了提升训练效率，我们提出了直接优势放大（DAA），该方法对难以采样的……

    arXiv:2608.27982v2 Announce Type: replace  Abstract: Decoupled Clip and Dynamic Sampling Policy Optimization (DAPO) is a prominent variant of Group Relative Policy Optimization (GRPO). DAPO introduces several improvements over GRPO. Among these improvements, Dynamic Sampling contributes the most to DAPO's accuracy gain by improving training stability. However, our theoretical analysis shows that while Dynamic Sampling improves training stability, it reduces training efficiency. Formally, it asymmetrically amplifies the advantages of correct and incorrect responses depending on prompt difficulty. On hard prompts, incorrect responses undergo much greater amplification than correct ones. This leads the model to avoid generating observed incorrect responses rather than capitalizing on the correct ones on these hard prompts, resulting in low training efficiency. To improve training efficiency, we propose Direct Advantage Amplification (DAA), which amplifies the advantages of hard-to-sample 
    
[^343]: 超越视频思考：统一视频推理与深度研究以支持开放世界视频代理

    Thinking Beyond Videos: Unifying Video Reasoning and Deep Research for Open-World Video Agents

    [https://arxiv.org/abs/2608.23329](https://arxiv.org/abs/2608.23329)

    VideoRover统一了视频推理与深度研究，通过迭代协调视频裁剪、多模态搜索和网页浏览，实现开放世界视频代理的主动感知与外部知识获取。

    

    开放世界视频理解通常要求模型定位稀疏的视觉证据，并获取视频及其参数化记忆中缺失的外部知识。虽然“视频伴随思考”能够实现主动的时间感知，而“深度研究”支持多步骤信息检索，但这两项能力通常被孤立地开发。我们引入了VideoRover，一个统一的视频深度研究框架，它迭代地协调视频裁剪、多模态搜索和网页浏览。给定一个视频-问题对，VideoRover利用每个工具的结果来选择下一个动作，从而使局部视频片段引导外部检索，而检索到的证据又触发进一步的视频检查和验证。为了发展这一能力，我们构建了一个自动化的数据整理流程，生成了26K条经过验证的SFT轨迹和3K个具有挑战性的RL实例。我们还引入了VideoRover-Bench，这是一个按视频时长分层的基准测试。

    arXiv:2608.23329v1 Announce Type: cross  Abstract: Open-world video understanding often requires a model to locate sparse visual evidence and acquire external knowledge that is absent from the video and its parametric memory. While Thinking-with-Videos enables active temporal perception and Deep Research supports multi-step information seeking, the two capabilities are typically developed in isolation. We introduce VideoRover, a unified Video Deep Research framework that iteratively coordinates video cropping, multimodal search, and webpage browsing. Given a video-question pair, VideoRover uses each tool result to select the next action, so localized video clips guide external retrieval and retrieved evidence triggers further video inspection and verification. To develop this capability, we construct an automated data curation pipeline, producing 26K verified SFT trajectories and 3K challenging RL instances. We also introduce VideoRover-Bench, a benchmark stratified by video duration a
    
[^344]: 文献中生物信息学软件命名实体的自动识别

    Automatic bioinformatic software named entity recognition from literature

    [https://arxiv.org/abs/2608.19201](https://arxiv.org/abs/2608.19201)

    本文提出了SNAIL，一种混合命名实体识别框架，通过结合词汇和语义策略自动识别生物医学文献中的软件和数据库名称，解决了生物信息学资源目录不完整的问题。

    

    arXiv:2608.19201v1 公告类型：交叉 摘要：生物信息学软件和数据库是现代生命科学研究的重要组成部分，然而它们在科学文献中的提及往往不一致，难以大规模系统识别。缺乏全面且最新的生物信息学资源目录阻碍了自动化生物医学知识提取和简化数据分析的努力。在此，我们提出了SNAIL，一种混合命名实体识别框架，旨在自动从生物医学文本中识别生物信息学软件和数据库（SW/DB）名称。SNAIL整合了互补的词汇和语义建模策略。词汇组件捕获SW/DB名称特有的正字法模式和上下文线索，而语义组件利用基于Transformer的语言模型（如SciBERT）生成的上下文嵌入，并结合显式令牌掩蔽策略以增强实体聚焦表示。

    arXiv:2608.19201v1 Announce Type: cross  Abstract: Bioinformatics software and databases are essential components of modern life science research, yet their mentions in the scientific literature are often inconsistent and difficult to systematically identify at scale. The lack of a comprehensive and up-to-date catalog of bioinformatics resources hinders efforts toward automated biomedical knowledge extraction and streamlined data analysis. Here we present SNAIL, a hybrid named entity recognition framework designed to automatically identify bioinformatics software and database (SW/DB) names from biomedical texts. SNAIL integrates complementary lexical and semantic modeling strategies. The lexical component captures orthographic patterns and contextual cues characteristic of SW/DB names, while the semantic component leverages contextual embeddings generated by transformer-based language models such as SciBERT, combined with an explicit token-masking strategy to enhance entity-focused rep
    
[^345]: 超越可疑步骤：长期任务智能体中的本体论信任

    Beyond Suspicious Steps: Ontological Trust in Long-Horizon Agents

    [https://arxiv.org/abs/2608.17718](https://arxiv.org/abs/2608.17718)

    本文提出了一种名为“本体论信任”的新概念，用于监控长期任务智能体，通过分解角色、目标和证据三个维度，在线评估轨迹前缀与用户授权任务的一致性，以检测并干预潜在的漂移问题。

    

    arXiv:2608.17718v1 公告类型：新  摘要：长期任务智能体越来越多地在多个步骤、工具和观察中运作。在这种情境下，相关的监督问题不仅在于每个动作是否局部有效，还在于演化中的轨迹是否仍然对应于用户授权的任务。漂移可能悄然累积：一个智能体可能在每一步都调用正确的工具并给出合理的参数，而其前缀却朝着更广泛的角色、相邻的目标或用户从未提供的证据移动。现有监控器大多检查局部合规性、提供最终轨迹裁决或评分通用风险；它们并不直接估计这种前缀级关系。我们引入了本体论信任，这是一种任务条件化的轨迹前缀属性，并将其实例化为RGE，一种在线监控器，它将信任分解为角色、目标和证据三个维度。RGE仅使用LLM来推导结构化的任务和步骤表示；信任状态更新、投影和干预决策则...

    arXiv:2608.17718v1 Announce Type: new  Abstract: Long-horizon agents increasingly operate across many steps, tools, and observa- tions. In this setting, the relevant oversight question is not only whether each action is locally valid, but whether the evolving trajectory still corresponds to the task the user authorized. Drift can accumulate quietly: an agent may call the right tool with plausible arguments at every step, while its prefix moves toward a broader role, an adjacent objective, or evidence the user never supplied. Existing monitors mostly check local compliance, deliver final-trace verdicts, or score generic risk; they do not directly estimate this prefix-level relation. We introduce ontological trust, a task-conditioned property of trajectory prefixes, and instantiate it as RGE, an online monitor that decomposes trust along Role, Goal, and Evidence. RGE uses LLMs only to derive structured task and step representations; trust-state updates, projec- tions, and intervention de
    
[^346]: 从合成到去除：物理驱动的反射模拟与基于扩散的视频去反射

    From Synthesis to Removal: Physics-Grounded Reflection Simulation and Diffusion-Based Video Dereflection

    [https://arxiv.org/abs/2608.11562](https://arxiv.org/abs/2608.11562)

    本文提出了一个闭环框架，通过物理驱动的反射模拟生成成对视频数据，并引入首个基于扩散的视频去反射模型，以解决视频反射去除中数据缺乏和模型时间一致性问题。

    

    摘要：通过玻璃拍摄的视频常常包含反射，这会降低视觉质量并干扰下游视觉任务。尽管单图像反射去除已被广泛研究，但由于缺乏成对视频数据、时间一致的去除模型以及专门的评估基准，视频反射去除仍然在很大程度上未被探索。我们提出了一个闭环框架，统一了物理驱动的反射模拟、基于扩散的视频去反射和基准评估。我们的S2R-Synthesis流程通过在结构空间中进行物理驱动的增强，并使用训练好的视频扩散渲染器渲染逼真的反射视频，生成成对的带反射和无反射视频；该增强模拟了关键的玻璃相关效应，包括粗糙度引起的模糊、厚度引起的重影和反射率变化。基于合成数据，我们引入了S2R-Removal，这是首个...

    arXiv:2608.11562v1 Announce Type: cross  Abstract: Videos captured through glass often contain reflections that degrade visual quality and interfere with downstream vision tasks. Although single-image reflection removal has been extensively studied, video reflection removal remains largely underexplored due to the lack of paired video data, temporally coherent removal models, and dedicated evaluation benchmarks. We present a closed-loop framework that unifies physics-grounded reflection simulation, diffusion-based video dereflection, and benchmark evaluation. Our S2R-Synthesis pipeline generates paired reflected and reflection-free videos by performing physics-grounded augmentation in the structure space and rendering realistic reflected videos with a trained video diffusion renderer; the augmentation models key glass-related effects including roughness-induced blur, thickness-induced ghosting, and reflectance variation. Based on the synthesized data, we introduce S2R-Removal, the firs
    
[^347]: 发挥寄存器的作用：用于视觉Transformer中Token剪枝的任务寄存器

    Putting Registers to Work: Task Registers for Token Pruning in Vision Transformers

    [https://arxiv.org/abs/2608.10989](https://arxiv.org/abs/2608.10989)

    该论文通过受控探测实验揭示了token剪枝策略在分类、分割和检测任务间的迁移差异，并提出任务自适应剪枝（TAP），为每个任务引入专属的任务寄存器且仅激活当前任务的寄存器，从而提升预训练视觉Transformer在多任务复用中的剪枝效果。

    

    Token剪枝策略通常是为单一的识别流程而设计的，但预训练的视觉Transformer会被复用于具有不同空间需求的多种任务。我们探究剪枝策略中哪些部分能够在图像分类、语义分割和目标检测之间迁移。对于每个流程，受控探测实验冻结无剪枝的检查点，并逐层在单个符合条件的层上应用一系列无参数的缩减准则，且无需重新训练。这些探测揭示了三个差异：分割和检测对各准则的排序不同；分类对最早层的基于注意力的剪枝尤为敏感；密集预测任务则偏好相反的恢复端点。这些发现促成了任务自适应剪枝（TAP）。现有的寄存器token充当与任务无关的存储器，用于保存特征伪影。TAP则转而为每个任务引入一个专属的任务寄存器，且仅激活当前任务对应的寄存器。其不断演化的（摘要在此处截断）

    arXiv:2608.10989v2 Announce Type: replace-cross  Abstract: Token-pruning policies are usually designed for a single recognition pipeline, but pretrained Vision Transformers are reused across tasks with different spatial demands. We ask which parts of a pruning policy transfer across image classification, semantic segmentation, and object detection. For each pipeline, controlled probes freeze the no-pruning checkpoint and apply a series of parameter-free reduction criteria at one eligible layer at a time without retraining. The probes reveal three differences: segmentation and detection rank the criteria differently, classification is especially sensitive to attention-based pruning in the earliest layers, and the dense tasks prefer opposite recovery endpoints. These findings motivate Task-Adaptive Pruning (TAP). Existing register tokens serve as task-agnostic storage for feature artifacts. TAP instead introduces one task register per task and activates only the current one. Its evolving
    
[^348]: TraceCAD：面向智能体CAD生成的轨迹引导修复方法

    TraceCAD: Trace-Guided Repair for Agentic CAD Generation

    [https://arxiv.org/abs/2608.03062](https://arxiv.org/abs/2608.03062)

    TraceCAD通过将需求、建模步骤、失败证据与修复结果链接为持久轨迹状态并配合可复用的技能记忆，实现对LLM生成的CAD程序的高效诊断与局部化修复，显著减少几何退化并大幅降低智能体调用开销。

    

    基于大语言模型（LLM）的CAD智能体能够生成可执行的参数化程序，但其纠错循环可能会丢失关于已满足的需求、错误操作以及先前修复的证据。我们提出了TraceCAD，一个将请求的特征、建模步骤、失败证据和候选修复结果链接为持久状态的恢复层。TraceCAD诊断可能出错的建模操作，在其依赖区域内搜索有界编辑方案，通过执行验证和保留性检查来评估候选方案，并将成功与失败的修复结果保存到可复用的技能记忆中。在基于DeepCAD的基准测试上，通过200个模型的消融实验和1000个模型的对比，TraceCAD在IoU、Chamfer距离和Hausdorff距离等指标上取得了具有竞争力的几何质量。消融实验表明，移除持久状态会使恢复分数几乎减半；移除局部化搜索会使几何退化增加一倍以上，并使代码智能体的调用次数翻倍。在不相交的数据上初始化技能库……

    arXiv:2608.03062v2 Announce Type: replace  Abstract: LLM-based CAD agents produce executable parametric programs, but their correction loops may lose evidence about satisfied requirements, faulty operations, and prior repairs. We introduce TraceCAD, a recovery layer that links requested features, modeling steps, failure evidence, and candidate outcomes as persistent state. TraceCAD diagnoses likely faulty operations, searches bounded edits in their dependency regions, validates candidates through execution and preservation checks, and retains successful and failed repair outcomes in reusable skill memory. On DeepCAD-derived benchmarks with 200-model ablations and a 1K-model comparison, TraceCAD achieves competitive geometric quality in terms of IoU, Chamfer distance, and Hausdorff distance. Removing persistent state nearly halves recovery score; removing localized search more than doubles geometric regression and doubles code-agent invocations. Initializing the skill store on disjoint 
    
[^349]: BAP-SQL：面向智能体式Text-to-SQL的预算感知规划

    BAP-SQL: Budget-Aware Planning for Agentic Text-to-SQL

    [https://arxiv.org/abs/2608.02876](https://arxiv.org/abs/2608.02876)

    BAP-SQL将智能体式Text-to-SQL中的观察结果形成过程视为预算控制阶段，通过查询风险估计、SQL重写和独立运行时防护机制，在紧凑预算下提升任务成功率，同时显著减少token消耗。

    

    使用工具的智能体并不仅仅是被动消费观察结果：它们的行动决定了接下来会有什么信息到来。在智能体式Text-to-SQL中，一个宽泛的查询可能在有用证据出现之前就耗尽上下文空间和数据库工作量，而事后压缩无法恢复被遗漏的行或已消耗的工作。我们提出了BAP-SQL，它将观察结果的形成视为一个预算控制阶段：估计查询风险、在有用时重写SQL，并将硬性限制委托给一个独立的运行时防护机制。在通用4B模型、专用FINER-SQL 4B模型以及更大的代码专用7B模型上，BAP-SQL均提升了紧凑预算下的成功率。在主要的基于BIRD的设置中，相比同等条件的监督微调（SFT），它取得了3.4/3.6个百分点的提升，同时减少了4.5/5.0%的token使用量。匹配的重新训练和任务级迁移实验表明，这一增益源于策略可见的规划和预算敏感的救援机制。随着模型能力和预算的增加，该收益会逐渐减弱，并在……（摘要截断）

    arXiv:2608.02876v2 Announce Type: replace  Abstract: Tool-using agents do not merely consume observations: their actions determine what arrives next. In agentic text-to-SQL, a broad query can spend context and database work before useful evidence appears, while post-hoc compression cannot recover omitted rows or expended work. We present BAP-SQL, which treats observation formation as a budget-control stage: it estimates query risk, rewrites SQL when useful, and delegates hard limits to an independent runtime shield. Across a general 4B model, a specialized FINER-SQL 4B model, and a larger code-specialized 7B model, BAP-SQL improves tight-budget success. On the primary BIRD-derived setting, it gains 3.4/3.6 percentage points over matched supervised fine-tuning (SFT) while using 4.5/5.0% fewer tokens. Matched retraining and task-level transfer associate the gain with policy-visible planning and budget-sensitive rescue. The benefit attenuates as model capability and budget increase and re
    
[^350]: GraRe：面向冻结6自由度抓取检测器的抓取候选重排序

    GraRe: Grasp Candidate Re-Ranking for Frozen 6-DoF Grasp Detectors

    [https://arxiv.org/abs/2608.00946](https://arxiv.org/abs/2608.00946)

    提出GraRe重排序方法，通过Transformer融合候选属性、壳层分层局部几何和物体上下文来估计抓取质量，在不修改冻结检测器参数的情况下显著改善6自由度抓取候选排序，在GraspNet-1Billion上平均AP最高提升13.56个点。

    

    现有的6自由度抓取检测器通常依据检测器置信度对抓取候选进行排序。然而，我们在GraspNet-1Billion数据集上的分析表明，检测器置信度往往与实际抓取质量不一致，导致许多成功的抓取候选被排在较低位次。受此观察启发，我们研究了在保持检测器参数和抓取候选不变的情况下，学习型重排序能否改善候选排序。我们提出了GraRe，它从候选属性、壳层分层的局部几何以及物体上下文中估计抓取质量。其中候选属性对局部几何和物体上下文表示进行条件化，并通过Transformer融合这三种特征类型。预测的抓取质量与检测器置信度相结合，产生最终排序。在GraspNet-1Billion上对五个冻结检测器的实验显示了一致的性能提升，平均AP最高提升13.56个点。真实机器人实验进一步验证了方法的有效性。

    arXiv:2608.00946v2 Announce Type: replace-cross  Abstract: Existing 6-DoF grasp detectors typically rank grasp candidates by detector confidence. However, our analysis on GraspNet-1Billion shows that detector confidence is often poorly aligned with grasp quality, leaving successful grasp candidates at low ranks. Motivated by this observation, we study whether learned re-ranking can improve candidate ordering while keeping detector parameters and grasp candidates unchanged. We propose GraRe, which estimates grasp quality from candidate attributes, shell-stratified local geometry, and object context. Candidate attributes condition the local geometric and object-context representations, and a Transformer fuses all three feature types. The predicted quality is combined with detector confidence to produce the final ranking. Experiments on GraspNet-1Billion with five frozen detectors show consistent improvements, with gains of up to 13.56 points in Average AP. Real-robot experiments further 
    
[^351]: DexMani：基于人类演示的可操作性引导灵巧旋转

    DexMani: Human-Derived Manipulability Guidance for Dexterous Rotation

    [https://arxiv.org/abs/2608.00554](https://arxiv.org/abs/2608.00554)

    本文提出DexMani框架，将人类演示转化为以接触为条件的可操作性演化先验，用以引导强化学习，使具有不同运动学和接触约束的机器人手能够习得灵巧物体旋转技能。

    

    灵巧的物体旋转是一个序列接触问题：每一次支撑、释放和重新接触的决策既要产生期望的物体运动，又要为持续旋转准备好手部构型。现有的强化学习方法通过在特定机器人手本体上反复试错来发现此类运动模式，而没有显式考虑每次接触过渡会如何影响手在后续步骤中维持物体旋转的能力。我们提出了DexMani，一个将人类演示转化为以接触为条件的可操作性演化的框架。该先验捕捉了成功的人类接触过渡如何重塑手可用的物体旋转方向。DexMani随后学习这种可操作性演化，并用它来引导下游强化学习，从而在具有不同运动学和主动接触约束的机器人本体上习得旋转技能。

    arXiv:2608.00554v2 Announce Type: replace-cross  Abstract: Dexterous object rotation is a sequential contact problem: each support, release, and re-contact decision must both produce the desired object motion, and prepare the hand configuration for continued rotation. Existing reinforcement learning methods discover such movement patterns through trial and error on specific robotic hand embodiments, without explicitly accounting for how each contact transition affects the hand's ability to sustain object rotation in subsequent steps. We introduce DexMani, a framework that transfers human demonstrations as contact-conditioned manipulability evolution. This prior captures how successful human contact transitions reshape the object-rotation directions available to the hand. DexMani then learns this manipulability evolution and uses it to guide downstream reinforcement learning, enabling rotation skills to be acquired across robot embodiments with distinct kinematics and active-contact con
    
[^352]: 十六个模型，不足两种声音：在无唯一正确答案的场景中测量集成模型的分歧度

    Sixteen models, fewer than two voices: measuring ensemble dispersion where no answer is uniquely correct

    [https://arxiv.org/abs/2608.00285](https://arxiv.org/abs/2608.00285)

    该论文针对无唯一正确答案的任务，提出“每模型异议贡献”指标来定位集成模型语义多样性的来源，并发现十六个语言模型的集成实际只产生不足两种不同的声音。

    

    来自十个模型家族的十六个语言模型，针对一个心理治疗案例，平均产生了相当于1.69种不同表述的语义多样性，而单一模型自身多次运行的基线为1.43。集成模型的前提是多个模型提供多种视角，从而为决策者呈现不止一种解读。对模型输出的分散程度既可作为多样性来测量，也可作为不确定性来测量，而这两种传统方法都以正确性标准进行验证，但该任务并不存在这样的正确性标准。测量多样性本身已是一个已解决的问题：Vendi分数（相似度矩阵的冯·诺依曼熵的指数）就是不同元素的有效数量。然而单一聚合指标无法说明的是多样性来自何处。我们定义了每个模型的“异议贡献”，即该模型与其集成中其他成员平均相似度的补数：这是从同一矩阵得出的一个量值，而非一种分解。

    arXiv:2608.00285v2 Announce Type: replace-cross  Abstract: Sixteen language models drawn from ten families produced, on average, the semantic diversity of 1.69 distinct formulations of a psychotherapeutic case, against a single-model baseline of 1.43 from one model's own runs. Ensembles place more than one reading before a decision-maker on the premise that several models supply several perspectives. Dispersion over their outputs is measured both as diversity and as uncertainty, and both traditions validate it against a correctness criterion that this task does not admit. Measuring diversity is a solved problem: the Vendi Score, the exponential of the von Neumann entropy of a similarity matrix, is an effective number of distinct elements. What a single aggregate does not say is where the diversity comes from. We define a per-model dissent contribution, the complement of a model's mean similarity to the other members of its ensemble: a magnitude from the same matrix, not a decomposition
    
[^353]: 面向智能体强化学习的群组反思自蒸馏

    Group-Reflective Self-Distillation for Agentic Reinforcement Learning

    [https://arxiv.org/abs/2607.28076](https://arxiv.org/abs/2607.28076)

    提出群组反思自蒸馏（GRSD）方法，通过让策略对同策略群组中成功与失败轨迹的自我反思进行对比，生成与能力对齐且能区分结果的指导信号，从而克服RLVR终端奖励监督粗糙稀疏的局限。

    

    带有可验证奖励的强化学习（RLVR）在训练大语言模型智能体方面是有效的。然而，终端奖励仅提供粗糙的轨迹级监督，使得成功的行为、反复出现的错误和偶然的选择都纠缠在同一个结果信号之中。现有的智能体自蒸馏方法通过自然语言技能来丰富稀疏的监督信号，但由外部检索获得、或由更强模型从单条轨迹中提取的技能，可能与当前经验不匹配、超出策略的能力范围，或仅局限于特定路径。我们提出了群组反思自蒸馏（GRSD），该方法从策略自身经过验证的 rollout 中推导出与能力对齐且能够区分结果的指导。对于每个提示，策略对同策略群组中的每条经过验证的轨迹进行反思，并通过停止梯度的快照对比来自成功与失败 rollout 的反思结果，以构建群组级……（原文摘要在此处截断）

    arXiv:2607.28076v3 Announce Type: replace  Abstract: Reinforcement learning with verifiable rewards (RLVR) is effective for training large language model agents. However, terminal rewards provide only coarse trajectory-level supervision, leaving successful behaviors, recurring mistakes, and incidental choices entangled in the same outcome signal. Existing agentic self-distillation methods enrich sparse supervision with natural-language skills, but skills retrieved externally or extracted from a single trajectory by stronger models may mismatch current experience, exceed the policy's capability, or remain path-specific. We propose Group-Reflective Self-Distillation (GRSD), which derives capability-aligned and outcome-discriminative guidance from the policy's own verified rollouts. For each prompt, the policy reflects on each verified trajectory in an on-policy group, and a stop-gradient snapshot contrasts the resulting reflections from successful and failed rollouts to construct group-l
    
[^354]: PLATO：面向智能体与任务开放性的指针学习器

    PLATO: Pointer Learner for Agent and Task Openness

    [https://arxiv.org/abs/2607.25082](https://arxiv.org/abs/2607.25082)

    PLATO提出基于指针网络的执行器结合集中式GNN评论家，在CTDE框架下通过多智能体PPO进行训练，能够直接在动态变化的任务集合上生成动作分布，同时处理多智能体强化学习中的智能体开放性与任务开放性两大挑战。

    

    arXiv:2607.25082v3 公告类型：替换 摘要：开放智能体系统（OASYS）在现实世界中普遍存在。在这类系统中，智能体集合和任务集合会随时间不断变化。这种智能体开放性（AO）和任务开放性（TO）对多智能体强化学习构成了根本性挑战，因为后者通常假设状态空间和动作空间是固定的。现有方法只能部分地解决开放性问题：填充和掩码方法会引入人为设定的边界，而近期基于图或超图的方法仅能处理一种类型的开放性，并且做出了较为苛刻的假设。在本文中，我们提出了一种基于指针网络的执行器，结合集中式图神经网络（GNN）评论家，在集中式训练与分散式执行（CTDE）框架下使用多智能体近端策略优化（PPO）进行训练。我们将该方法称为面向智能体与任务开放性的指针学习器（PLATO）。基于指针的执行器可直接在当前任务集合上生成动作分布，这直接支持了……

    arXiv:2607.25082v3 Announce Type: replace  Abstract: Open agent systems (OASYS) are pervasive in the real world. In these systems, the sets of agents and tasks change over time. Such agent openness (AO) and task openness (TO) pose a fundamental challenge to multi-agent reinforcement learning, which typically assumes fixed state and action spaces. Existing methods address openness partially: padding and masking approaches introduce artificial bounds, while recent graph- or hypergraph-based methods handle one type of openness and make restrictive assumptions. In this paper, we introduce a pointer network-based actor combined with a centralized graph neural network (GNN) critic, trained with multi-agent proximal policy optimization under a centralized training and decentralized execution schema. In this method, which we refer to as Pointer Learner for Agent and Task Openness (PLATO), the pointer-based actor yields distributions directly over the current task set. This directly supports ch
    
[^355]: EchoBridge：面向超声心动图衍生心脏发现的长尾感知心电图-超声心动图文本对齐方法

    EchoBridge: Long-Tail-Aware ECG-Echocardiography Text Alignment for Echocardiography-Derived Cardiac Findings

    [https://arxiv.org/abs/2607.24553](https://arxiv.org/abs/2607.24553)

    EchoBridge通过互补共享-私有投影和自适应原型边界校准，实现了长尾感知的心电图与超声心动图文本对齐，从而能够从心电图中识别超声心动图衍生的心脏发现，尤其改善了对低患病率病症的检测。

    

    标准化的超声心动图结论为学习心电图（ECG）表征以捕捉超声心动图衍生的心脏发现提供了有意义的监督信号。然而，全局的ECG-文本对齐可能会纠缠模态特异性因素，而长尾分布的发现数据则为低患病率病症提供了稀疏的正样本监督。为此，我们提出了EchoBridge，其包含互补共享-私有投影（CSPP）和自适应原型边界校准（APBC）两个模块。CSPP将每种模态映射到共享投影和辅助私有投影中，通过模态内正交性减少方向冗余，并对归一化后的共享投影进行双向对齐。APBC通过类别特定原型、训练频率自适应的角度边界以及球面Riesz排斥来组织共享超球面空间。我们在EchoNext-Mini数据集以及独立的PKUPH和SHTMU队列上，采用四种协议评估了EchoBridge，其中包括无需下游分类器的基于提示的推理（摘要在此处被截断）。

    arXiv:2607.24553v2 Announce Type: replace-cross  Abstract: Standardized echocardiography conclusions provide meaningful supervision for learning ECG representations of echocardiography-derived cardiac findings. Global ECG--text alignment may entangle modality-specific factors, while long-tailed finding distributions provide sparse positive supervision for low-prevalence conditions. We propose EchoBridge with Complementary Shared--Private Projection (CSPP) and Adaptive Prototype Boundary Calibration (APBC). CSPP maps each modality into shared and auxiliary private projections, reduces directional redundancy via within-modality orthogonality, and bidirectionally aligns normalized shared projections. APBC organizes the shared hypersphere with class-specific prototypes, training-frequency-adaptive angular margins, and spherical Riesz repulsion. We evaluate EchoBridge on EchoNext-Mini and independent PKUPH and SHTMU cohorts under four protocols: prompt-based inference without downstream cla
    
[^356]: 神经可塑性的深度：神经网络何时必须改变它们已经学会的内容？

    The Depth of Neural Plasticity: When Must Neural Networks Change What They Have Learned?

    [https://arxiv.org/abs/2607.22748](https://arxiv.org/abs/2607.22748)

    本文区分了神经网络的“计算可访问性”与“能力”，提出碰撞定理给出一般下界，在具体模型上推导出精确最小源偏移与加权循环证书判据，并通过 MNIST 实验证明访问相关先前计算可显著降低改变网络已学内容所需的最小代价。

    

    arXiv:2607.22748v2 公告类型：replace-cross 摘要：一个网络可能已经能够计算出新任务所需的内容，却缺乏利用这一计算的途径。我们通过考察在指定接口和服务要求下哪些编辑足以达成目标，来区分“计算可访问性”与“能力”这两个概念。即使所有保持原有服务的可容许连续转变都必须临时改变源，仅访问端点也可能存在。碰撞定理在给定的连续性和增益假设下提供了一个一般性的下界。我们为矩形线性模型和有限标量评分模型推导出了精确的最小源偏移。对于标量接口，一个加权循环证书可以在给定的偏移预算内判定是否存在任何可接受的最终排序可达，而无需预先选定该排序。此外，在一项受控的 MNIST 研究中，访问四个相关的先前计算使回溯性目标标签边界减少了 38.2 个标签（相对于主动诱饵相对减少 21.2%）……（原文在此处截断）

    arXiv:2607.22748v2 Announce Type: replace-cross  Abstract: A network can already compute what a new task needs yet lack a way to use that computation. We distinguish computational accessibility from capability by asking which edits suffice under specified interfaces and service requirements. An access-only endpoint can exist even though every admissible continuous transition preserving old service must temporarily change the source. A collision theorem gives a general lower bound under stated continuity and gain assumptions. We derive exact minimum source excursions for rectangular linear and finite scalar-score models. For the scalar interface, a weighted-cycle certificate decides whether any acceptable final ranking is reachable within a given excursion budget, without choosing that ranking first. Separately, in a controlled MNIST study, access to four relevant prior computations reduced the retrospective target-label frontier by 38.2 labels (21.2\% relative to an active decoy) at ma
    
[^357]: BrainNext：用于脑部MRI分析的通用自监督基础模型

    BrainNext: A General-Purpose Self-Supervised Foundation Model for Brain MRI Analysis

    [https://arxiv.org/abs/2607.17782](https://arxiv.org/abs/2607.17782)

    BrainNext是一个通用自监督基础模型，通过将掩码自编码器预训练与原生三维双向xLSTM-UNet架构相结合，在60,529例多模态无标注脑部MRI检查上学习丰富的解剖学表示，并可经轻量级微调适配多种脑部MRI下游任务。

    

    利用自监督学习进行预训练的基础模型通过从大规模无标注数据中学习可迁移的表示，已经变革了计算机视觉领域。然而，现有的神经影像基础模型仍然受到任务特定训练、基于切片的学习策略或相对较小的预训练数据集的限制，这削弱了它们在多样化脑部MRI应用中的泛化能力。在本工作中，我们提出了BrainNext，一个用于体积脑部MRI分析的通用自监督基础模型。BrainNext将掩码自编码器（MAE）预训练与原生三维双向xLSTM-UNet架构相结合，从涵盖多种MRI模态的60,529例无标注脑部MRI检查中学习丰富的解剖学表示。预训练后的模型随后通过轻量级的任务特定微调适配到下游任务。我们在基础模型（truncated）上对BrainNext进行了评估。

    arXiv:2607.17782v2 Announce Type: replace-cross  Abstract: Foundation models pretrained using self-supervised learning have transformed computer vision by learning transferable representations from large-scale unlabeled data. However, existing foundation models for neuroimaging remain limited by task-specific training, slice-based learning strategies, or relatively small pretraining datasets, restricting their generalizability across diverse brain MRI applications. In this work, we present BrainNext, a general-purpose self-supervised foundation model for volumetric brain MRI analysis. BrainNext combines masked autoencoder (MAE) pretraining with a native three-dimensional Bi-Directional xLSTM-UNet architecture to learn rich anatomical representations from 60,529 unlabeled brain MRI examinations spanning multiple MRI modalities. The pretrained model is subsequently adapted to downstream tasks through lightweight task-specific fine-tuning. We evaluate BrainNext on the Foundation Models fo
    
[^358]: ACPO：基于模态局部熵代理的非对称信用策略优化

    ACPO: Asymmetric Credit Policy Optimization via Mode-Local Entropy Surrogate

    [https://arxiv.org/abs/2607.03126](https://arxiv.org/abs/2607.03126)

    ACPO用top-token概率的补数替代全局熵作为模态局部代理，并通过不匹配路由与饱和校正实现非对称的token级信用分配，从而更精细地刻画各token在推理中的不同贡献。

    

    结果监督强化学习可以扩展到可验证的推理任务，但轨迹级别的奖励会将相同的结果信号分配给所有采样的token，忽略了它们对推理过程的贡献并不均等。熵为模型的决策状态提供了自然的指标，但将其用于token级别的信用分配面临两个关键挑战：大词表中的长尾概率会同时破坏熵值和梯度，且不确定性在正优势与非正优势轨迹上具有不同的语义。我们提出非对称信用策略优化，用top-token概率的补数替代全局熵，作为模态局部的代理指标。在梯度分析的指导下，ACPO引入不匹配路由与饱和校正机制，将策略更新塑造成所需的非对称形式，即在正优势轨迹上强调不确定的决策，同时对非正优势轨迹……（原文摘要在此处截断）

    arXiv:2607.03126v4 Announce Type: replace-cross  Abstract: Outcome-supervised reinforcement learning scales to verifiable reasoning tasks, but trajectory-level rewards assign the same outcome signal to all sampled tokens, overlooking their unequal contributions to the reasoning process. Entropy provides a natural indicator of the model's decision state, yet using it for token-level credit assignment presents two key challenges: long-tail probabilities in large vocabularies corrupt both entropy values and gradients, and uncertainty carries distinct semantics across positive- and non-positive-advantage trajectories. We propose Asymmetric Credit Policy Optimization (ACPO), which replaces global entropy with the complement of the top-token probability as a mode-local proxy. Guided by gradient analysis, ACPO incorporates mismatch routing and saturation correction to shape policy updates into the desired asymmetric form, emphasizing uncertain decisions on positive trajectories while penalizi
    
[^359]: 纯化OPSD：不丧失思维能力的同策略自蒸馏

    Purified OPSD: On-Policy Self-Distillation Without Losing How to Think

    [https://arxiv.org/abs/2607.02234](https://arxiv.org/abs/2607.02234)

    该论文通过新颖的监督信号分解诊断出OPSD在长思维链推理模型上失效的根源——教师监督被参考诱导的死记硬背成分所主导，并提出通过构建仅参考教师等两步方案纯化监督信号，从而在不损害模型反思性推理能力的前提下提升推理表现。

    

    同策略自蒸馏（OPSD）已成为提升大语言模型推理能力的一种有前景的范式，其中一个可访问参考解答的特权教师在学生自身生成的轨迹上提供词元级别的监督。然而，我们发现OPSD在长思维链（long-CoT）推理模型上始终失效，最多只能带来边际收益，同时还会破坏这些模型所依赖的反思性推理能力。通过对教师监督信号进行新颖的分解，我们找到了根本原因：教师监督被一个参考诱导的成分所主导，该成分促使模型死记硬背参考答案特有的捷径，而问题条件化的、可迁移于推理的成分则被忽视甚至被主动对抗。基于这一诊断，我们提出了一个两步解决方案。首先，我们构建一个仅参考教师（即同一模型仅以参考答案为条件而不包含问题）……

    arXiv:2607.02234v2 Announce Type: replace  Abstract: On-policy self-distillation (OPSD) has emerged as a promising paradigm for improving LLM reasoning, where a privileged teacher with access to reference solutions provides token-level supervision on the student's own generated trajectories. However, we find that OPSD consistently fails on long chain-of-thought (long-CoT) reasoning models, yielding at best marginal gains while destabilizing the reflective reasoning capability these models depend on. Through a novel decomposition of the teacher's supervision signal, we identify the root cause: the teacher's supervision is dominated by a reference-induced component that drives rote memorization of reference-specific shortcuts, while the question-conditioned, inference-transferable component is ignored or actively opposed. Based on this diagnosis, we propose a two-step solution. First, we construct a reference-only teacher (the same model conditioned on the reference without the question)
    
[^360]: PaRSEN：一种基于面板的表征学习框架，用于基于脑电图的轻度认知障碍检测

    PaRSEN: A Panel-Based Representation Learning Framework for EEG-Based Mild Cognitive Impairment Detection

    [https://arxiv.org/abs/2606.25434](https://arxiv.org/abs/2606.25434)

    PaRSEN提出了一种可解释的面板化表征学习框架，将睡眠脑电图及人口学特征按预定义面板结构组织，并结合多项式扩展与FourierKAN分类，有效提升了轻度认知障碍的检测能力。

    

    轻度认知障碍（MCI）患病率高但筛查不足。睡眠脑电图（EEG）为认知状态分类提供了一种低成本、无创的信号来源。现有的脑电分类器通常将异质性描述符当作单一特征向量处理，而未保留其预定义的特征族结构。本研究旨在开发一种可解释的、基于面板的表征学习框架，用于基于睡眠脑电图的MCI检测。我们提出了面板感知的结构化扩展表征网络（PaRSEN），它将1,379个脑电导出特征和人口统计学特征组织到十个预定义的面板中，通过分类目标学习紧凑的面板表征，并将可配置的多项式扩展与FourierKAN分类相结合。PaRSEN在骨质疏松性骨折研究（SOF）队列的372名参与者（其中42名MCI阳性）上，采用分层10折交叉验证进行了评估。

    arXiv:2606.25434v2 Announce Type: replace-cross  Abstract: Mild cognitive impairment (MCI) is prevalent but under-screened. Sleep electroencephalography (EEG) offers a low-cost, non-invasive signal source for cognitive-status classification. Existing EEG classifiers typically treat heterogeneous descriptors as a single feature vector without preserving their predefined feature-family structure. This study aims to develop an interpretable panel-based representation learning framework for sleep EEG-based MCI detection. We propose the Panel-aware Representation with Structured Expansions Network (PaRSEN), which organizes 1,379 EEG-derived and demographic features into ten predefined panels, learns compact panel representations through the classification objective, and integrates configurable polynomial expansion with FourierKAN classification. PaRSEN was evaluated using stratified 10-fold cross-validation on 372 participants from the Study of Osteoporotic Fractures cohort (42 MCI-positive
    
[^361]: 面向AI智能体的意图治理工具授权

    Intent-Governed Tool Authorization for AI Agents

    [https://arxiv.org/abs/2606.22916](https://arxiv.org/abs/2606.22916)

    提出意图治理访问控制（IGAC），一种服务器端授权层，通过将用户请求转换为短时效意图证书、收窄工具清单并在执行前检查工具效果，解决AI智能体静态权限超出实际请求需求的过度授权问题。

    

    使用工具的AI智能体通常在集成凭据下运行，而这些凭据的静态权限往往超出用户当前请求的实际需要。我们提出了意图治理访问控制（IGAC），这是一种服务器端授权层，它将受信任的请求转换为短时效的意图证书，收窄静态授权的工具清单，并在执行前对拟议的工具调用和载荷效果进行检查。IGAC无法授予静态策略之外的权限；对请求范围的进一步约束还取决于证书的保真度和健全的效果边界。我们基于OpenPort治理基座评估了一条可复用的IGAC路径，评估手段包括端点测试、176个运行时支持的合成任务、真实模型的分类器与规划器试点、306次端到端模型-任务运行时试验，以及包含36次试验的基准形式外部子集。在确定性运行时比较中，采用参考证书的IGAC将存档的组合暴露或路径指标从1.0000降低至0。

    arXiv:2606.22916v4 Announce Type: replace  Abstract: Tool-using AI agents commonly operate under integration credentials whose static permissions exceed a user's current request. We present Intent-Governed Access Control (IGAC), a server-side authorization layer that converts a trusted request into a short-lived intent certificate, narrows the statically authorized tool manifest, and checks proposed tool and payload effects before execution. IGAC cannot grant authority outside static policy; confinement to the request additionally depends on certificate fidelity and sound effect bounds. We evaluate a reusable IGAC path over an OpenPort governance substrate using endpoint tests, 176 runtime-backed synthetic tasks, real-model classifier and planner pilots, 306 end-to-end model-task runtime trials, and a 36-trial benchmark-shaped external subset. In the deterministic runtime comparison, reference-certificate IGAC reduces the archived composite exposure-or-path indicator from 1.0000 to 0. 
    
[^362]: 乱中之序：捕捉内在能量异常以实现AI篡改图像的伪造定位

    Order within Chaos: Capturing Intrinsic Energy Anomalies for AI-Manipulated Image Forgery Localization

    [https://arxiv.org/abs/2606.02178](https://arxiv.org/abs/2606.02178)

    本文提出FLAME框架，通过捕捉扩散过程固有的局部高频方差被抑制所形成的统计能量异常，并结合SAM的参数高效适配器实现AI篡改图像的精确像素级伪造定位，同时引入EditStream自动化流水线持续合成训练数据。

    

    生成式人工智能的最新进展催生了能够产生逼真伪造图像的图像编辑模型，这些伪造图像可以规避传统的图像伪造定位方法，因为传统方法依赖于合成数据中不存在的物理噪声。为应对这一挑战，我们从理论上证明，扩散过程会固有地抑制局部高频方差，从而形成一种可与光学成像自然熵相区分的统计能量差。受这一见解的启发，我们提出了FLAME——一个利用LAD图捕捉这些内在异常的统一框架，并结合面向SAM的参数高效适配器，实现精确的像素级伪造定位。此外，为了弥合取证基准与不断演进的生成模型之间的滞后，我们引入了EditStream，这是一个用于持续的、基于指令的训练数据合成的自动化流水线。大量实验证明了……（摘要截断）

    arXiv:2606.02178v2 Announce Type: replace-cross  Abstract: Recent advancements in generative AI have led to image editing models capable of producing realistic forgeries that evade traditional image forgery localization methods, as these approaches depend on physical noise absent in synthetic data. To address this challenge, we theoretically demonstrate that the diffusion process inherently suppresses local high-frequency variance, creating a statistical energy gap that is distinguishable from the natural entropy of optical imaging. Guided by this insight, we propose FLAME, a unified framework that utilizes a LAD map to capture these intrinsic anomalies, coupled with a parameter-efficient adapter for SAM to achieve precise, pixel-level forgery localization. Furthermore, to bridge the lag between forensic benchmarks and evolving generative models, we introduce EditStream, an automated pipeline for continuous, instruction-based training data synthesis. Extensive experiments demonstrate t
    
[^363]: 学会何时不行动：缓解智能体强化学习中的工具滥用

    Learning When Not to Act: Mitigating Tool Abuse in Agentic Reinforcement Learning

    [https://arxiv.org/abs/2606.02132](https://arxiv.org/abs/2606.02132)

    提出EAPO框架，通过难度感知的奖励塑形和置信度感知的token重加权，让智能体学会选择性使用工具，在缓解工具滥用的同时显著提升推理的准确率与效率权衡。

    

    智能体强化学习可能诱发工具滥用问题，即模型即使面对可以通过内部推理解决的查询，也会过度使用外部工具。现有方法通常采用统一的工具使用惩罚或硬性限制来缓解这一问题，这虽然降低了工具调用频率，但也可能抑制有益的工具辅助探索。我们提出了EAPO（Efficient Agentic Policy Optimization），一个能够学习选择性工具使用的高效智能体策略优化框架。EAPO在每个rollout组中引入无工具轨迹，应用难度感知的奖励塑形机制，主要针对较简单的查询惩罚冗余的工具调用，并使用置信度感知的token重加权来改进策略学习。在九个数学和知识密集型推理基准测试中，EAPO在Qwen2.5-3B、Qwen2.5-7B和Llama3.1-8B上持续改善了准确率与效率之间的权衡。与GRPO相比，EAPO分别将平均性能提升10.45%、7.27%和9.69%，同时将平均工具调用次数减少18.33。

    arXiv:2606.02132v3 Announce Type: replace  Abstract: Agentic reinforcement learning can induce tool abuse, where models overuse external tools even for queries solvable by internal reasoning. Existing approaches mitigate this issue with uniform tool-use penalties or hard limits, which reduce tool frequency but may also suppress useful tool-assisted exploration. We propose EAPO, an Efficient Agentic Policy Optimization framework that learns selective tool use. EAPO introduces tool-free trajectories into each rollout group, applies difficulty-aware reward shaping to penalize redundant tool calls mainly on easier queries, and uses confidence-aware token reweighting to improve policy learning. Across nine mathematical and knowledge-intensive reasoning benchmarks, EAPO consistently improves the accuracy efficiency trade-off on Qwen2.5-3B, Qwen2.5-7B, and Llama3.1-8B. Compared with GRPO, EAPO improves average performance by 10.45%, 7.27%, and 9.69%, while reducing average tool calls by 18.33
    
[^364]: XLGoBench：用算法任务检测跨语言技能差距

    XLGoBench: Detecting cross-lingual skill gaps with algorithmic tasks

    [https://arxiv.org/abs/2605.30788](https://arxiv.org/abs/2605.30788)

    提出了XLGoBench基准，利用可扩展、可量化且透明的合成算法任务检测大语言模型的跨语言能力差距，并通过大量实验揭示了多个最先进模型中持续存在的跨语言差距。

    

    我们引入了一组合成的算法任务，用于检测大语言模型能力中的跨语言差距。我们的基准具有跨语言可比性，因为它要求模型在不同语言中执行相同的底层任务；具有可扩展性，因为每个任务都能以不同的复杂度级别生成，从而适配具有不同能力的模型；具有可量化性，因为每个任务都有客观的正确性标准；并且具有透明性，因为任务由简单的模板生成，便于对翻译错误进行审计。由于我们的基准专注于算法任务，性能差异是跨语言差距的充分——但非必要——指标。尽管如此，我们通过大量实验表明，该基准揭示了多个最先进模型中持续存在的跨语言差距。

    arXiv:2605.30788v2 Announce Type: replace-cross  Abstract: We introduce a set of synthetic algorithmic tasks to detect cross-lingual gaps in the abilities of large language models. Our benchmark is commensurate across languages, since it requires models to perform the same underlying task in different languages; scalable, since each task can be generated at varying levels of complexity allowing it to be adapted to models with different capabilities; quantifiable, since every task admits an objective notion of correctness; and transparent, since tasks are generated from simple templates that can be readily audited for translation errors. Because our benchmark focuses on algorithmic tasks, differential performance is a sufficient -- but not necessary -- indicator of cross-lingual gaps. Nevertheless, we show through extensive experiments that our benchmark exposes persistent cross-lingual gaps in multiple state-of-the-art models.
    
[^365]: 从事实覆写到因果编辑：基于同策略自蒸馏的知识演化

    From Fact Overwriting to Causal Editing: Knowledge Evolution via On-Policy Self-Distillation

    [https://arxiv.org/abs/2605.28303](https://arxiv.org/abs/2605.28303)

    该论文揭示了知识编辑中静态事实覆写范式引发的“认知失调”问题（零失真压力测试下自我反驳率高达95.6%），并提出两阶段因果编辑框架CODE，通过将更新植根于因果叙述并采用同策略自蒸馏，将冲突率降至6.6%。

    

    尽管知识编辑（KE）能够实现高效的知识更新，但其主流的“静态事实覆写”范式将大语言模型视为离散的数据库，强行注入孤立的事实。当这些被注入的事实与未同步演化的旧有先验知识发生冲突时，会引发“认知失调”——一种病理现象，即模型中过时的信念会迫使模型明确否定所注入的更新。理想化的干预实验表明，这是一种系统性的范式局限，而非单纯的算法噪声：在零失真的压力测试下，出现了灾难性的95.6%自我反驳率。鉴于现实世界知识具有因果驱动的本质，将知识更新植根于显式的因果叙述中，可以有效地将这一冲突率降至仅6.6%，这凸显了向“因果编辑”范式转变的迫切需求。为此，我们提出了CODE（Causal On-policy Distillation for Editing，面向编辑的同策略因果蒸馏），这是一个两阶段的因果编辑框架，能够有效地将这种因果逻辑整合到模型参数中。

    arXiv:2605.28303v2 Announce Type: replace  Abstract: While Knowledge Editing (KE) enables efficient updates, its dominant Static Fact Overwriting paradigm treats LLMs as discrete databases, forcibly injecting isolated facts. Clashing with un-evolved legacy priors, this triggers Epistemic Dissonance -- a pathology where obsolete beliefs compel the model to explicitly negate the injected update. Idealized interventions reveal that this is a systemic paradigm limitation rather than mere algorithmic noise, with a zero-distortion stress test yielding a catastrophic 95.6% self-refutation rate. Given the causally driven nature of real-world knowledge, grounding updates in explicit causal narratives effectively collapses this conflict rate to just 6.6%, underscoring the imperative for a paradigm shift toward Causal Editing. To this end, we propose CODE (Causal On-policy Distillation for Editing), a two-stage causal editing framework that effectively integrates such causal logic into model para
    
[^366]: 从静态上下文到校准交互式强化学习：利用对齐模拟器缓解多轮对话中的分布偏移

    From Static Context to Calibrated Interactive RL: Mitigating Distribution Shift in Multi-turn Dialogue with Aligned Simulator

    [https://arxiv.org/abs/2605.26403](https://arxiv.org/abs/2605.26403)

    该论文从理论上揭示静态上下文强化学习和基于模拟器的交互式强化学习均受上下文分布偏移（包括策略引起的偏移和模拟器引起的偏移）的根本性限制，并提出校准交互式强化学习这一统一框架，通过对齐模拟器来缓解多轮对话中的分布偏移问题。

    

    arXiv:2605.26403v2 公告类型：替换。摘要：开发高度交互式的基于大语言模型（LLM）的对话智能体是研究界长期以来的目标。近期的研究主要集中在基于固定的离线日志来优化策略（静态上下文强化学习），或者使用基于提示词的模拟器（交互式强化学习）。在本工作中，我们从理论上证明，这两种范式从根本上都受到上下文分布偏移的制约——即训练期间观察到的对话历史与真实对话中遇到的对话历史之间的不匹配。这种偏移会随着对话轮次的增加呈二次方复合增长，并严重降低对话质量。具体而言，我们将这种偏移归因于两个不同的来源：（i）策略引起的偏移，源于在静态历史数据而非自生成轨迹上进行训练；（ii）模拟器引起的偏移，源于模拟行为与真实人类行为之间的差异。为了应对这些挑战，我们提出了校准交互式强化学习，这是一个将交互与（摘要内容在此处被截断）

    arXiv:2605.26403v2 Announce Type: replace  Abstract: A long-standing goal of the research community is to develop highly interactive LLM-based dialogue agents. Recent research focuses on optimizing policies based on fixed offline logs (Static Context RL) or using a prompt-based simulator (Interactive RL). In this work, we theoretically show that both paradigms are fundamentally limited by context distribution shift--a mismatch between dialogue histories observed during training and those encountered in real conversations. This shift compounds quadratically over turns and severely degrades dialogue quality. Specifically, we attribute this shift to two distinct sources: (i) policy-induced shift, arising from training on static histories rather than self-generated trajectories; and (ii) simulator-induced shift, stemming from discrepancies between simulated and real human behaviors. To address these challenges, we propose Calibrated Interactive RL, a unified framework that couples interact
    
[^367]: TSFMAudit：时间序列基础模型预测中的数据污染审计

    TSFMAudit: Data Contamination Auditing in Forecasting Time Series Foundation Models

    [https://arxiv.org/abs/2605.26161](https://arxiv.org/abs/2605.26161)

    该论文提出TSFMAudit方法，通过短时微调探针的适配动态（即更快的损失下降伴随更小的骨干网络变动）来审计时间序列基础模型中的预训练数据污染问题。

    

    时间序列基础模型越来越多地在大型语料库上进行预训练，这引发了人们的担忧：评估数据集可能在预训练期间已被模型接触过（即数据污染），从而导致过于乐观的性能估计。在时间序列领域，审计此类污染极具挑战性，因为信号是连续且异构的，并且往往缺乏语料库文档记录。我们为时间序列基础模型的预训练源暴露审计问题进行了形式化定义，并提出了TSFMAudit，一种基于探针适配动态的方法。我们的关键假设是：先前的数据暴露可以支持更高效的适配——短时间的微调探针可能以更小的骨干网络变动实现更快的损失下降。通过候选模型与参考模型之间的差异和比率，可以在异构的预测模型之间比较这种行为。我们使用有据可查的训练源证据，在六个时间序列基础模型和137个数据集上评估了TSFMAudit，并在50个TIME数据集上进行了单独评估。相对于基于文档得出的……（摘要截断）

    arXiv:2605.26161v2 Announce Type: replace-cross  Abstract: Time series foundation models (TSFMs) are increasingly pretrained on large corpora, raising concerns that evaluation datasets may have been exposed during pretraining and thus yield overly optimistic performance estimates. Auditing such contamination is challenging in time series because signals are continuous and heterogeneous, and often lack corpus documentation. We formalize pretraining source-exposure auditing for TSFMs and propose TSFMAudit, a method based on probe adaptation dynamics. Our key hypothesis is that prior exposure can support efficient adaptation: a short fine-tuning probe may achieve faster loss reduction with smaller backbone movement. Candidate-to-reference differences and ratios compare this behavior across heterogeneous forecasters. We evaluate TSFMAudit on six TSFMs and 137 datasets using documented training-source evidence, with a separate evaluation on 50 TIME datasets. Against documentation-derived la
    
[^368]: Qumus：具身化AI量子材料实验学家的实现

    Qumus: Realization of An Embodied AI Quantum Material Experimentalist

    [https://arxiv.org/abs/2605.18407](https://arxiv.org/abs/2605.18407)

    Qumus是首个具身化AI量子材料实验学家，作为嵌入机器人迷你实验室的多模态多智能体系统，可自主完成从假设生成、方案规划到实验执行、结果分析与报告的完整科学周期，用于二维材料与范德华纳米结构的制备及纳米加工。

    

    尽管现代大型语言模型（LLM）和智能体人工智能（AI）已在数字领域展现出变革性能力，但实现能够在真实世界中进行科学发现的具身AI仍然是一个艰难的前沿。其进展受限于整合高层推理、多模态信息处理与实时物理执行所固有的复杂性。本文介绍了Qumus——首个AI量子材料实验学家。Qumus物理上嵌入于一个机器人迷你实验室中，是一个智能、多模态、多智能体系统，专为原子级薄二维（2D）材料的制备与纳米加工以及堆叠范德华（vdW）纳米结构而设计。Qumus能够自主贯穿完整的科学周期，从假设生成和方案规划，到多步骤实验执行、结果分析与报告，扮演着实验学家的角色……

    arXiv:2605.18407v2 Announce Type: replace-cross  Abstract: While modern Large Language Models (LLMs) and agentic artificial intelligence (AI) have demonstrated transformative capabilities in digital domains, the realization of embodied AI capable of real-world scientific discovery remains a difficult frontier. The advancements are hindered by the inherent complexity of integrating high-level reasoning, multimodal information processing and real-time physical execution. Here we introduce Qumus, the first AI quantum materials experimentalist. Physically embodied within a robotic mini-laboratory, Qumus is an intelligent, multimodal, and multi-agent system designed for the creation and nano-processing of atomically thin two-dimensional (2D) materials and stacked van der Waals (vdW) nanostructures. Qumus autonomously navigates the full scientific cycle, from hypothesis generation and protocol planning to multi-step experimental execution, result analysis and reporting, acting as an experime
    
[^369]: ProxyKV：面向高效长上下文大语言模型推理的跨模型代理剪枝框架

    ProxyKV: Cross-Model Proxy Pruning for Efficient Long-Context LLM Inference

    [https://arxiv.org/abs/2605.16360](https://arxiv.org/abs/2605.16360)

    ProxyKV提出跨模型代理剪枝框架，将KV缓存重要性评分异步卸载至轻量级同家族小模型代理，并通过HybridAxialMapper与多粒度混合损失实现跨模型对齐，从而兼顾低延迟与高精度，突破KV缓存内存墙限制、实现高效长上下文LLM推理。

    

    大语言模型（LLM）的高效长上下文推理严重受限于键值缓存内存墙，然而现有的剪枝方法迫使研究者在牺牲精度的低延迟启发式方法与产生极高预填充开销的高精度重建方法之间做出抉择。为弥合这一评分成本与精度之间的差距，我们提出了ProxyKV，这是一个跨模型代理剪枝框架，它将重要性评分任务卸载至一个轻量级的同家族小模型代理，该代理与大型目标模型异步执行。为弥合异构模型之间的架构鸿沟，我们设计了HybridAxialMapper，将时间特征提取与跨注意力头对齐解耦，并辅以多粒度混合损失，将学习目标从僵化的回归转向相对排序一致性。在涵盖从7B起步目标模型的Llama-3.1、Qwen-2.5和Qwen-3家族上的实验表明（摘要在此处截断）

    arXiv:2605.16360v2 Announce Type: replace-cross  Abstract: Efficient long-context inference in Large Language Models (LLMs) is severely constrained by the Key-Value (KV) cache memory wall, yet existing pruning methods force a choice between   low-latency heuristics that sacrifice precision and high-precision reconstruction methods that incur prohibitive prefilling overhead. To bridge this scoring-cost--accuracy gap, we propose   ProxyKV, a cross-model proxy pruning framework that offloads importance scoring to a lightweight intra-family Small-Model Proxy executed asynchronously to the Large-Model Target. To bridge   the architectural gap between heterogeneous models, we design the HybridAxialMapper, which disentangles temporal feature extraction from cross-head alignment, together with a   Multi-Granularity Hybrid Loss that shifts the learning objective from rigid regression to relative ranking consistency. Across the Llama-3.1, Qwen-2.5, and Qwen-3 families spanning targets   from 7B 
    
[^370]: $\xi$-DPO：通过比率奖励边际的直接偏好优化

    $\xi$-DPO: Direct Preference Optimization via Ratio Reward Margin

    [https://arxiv.org/abs/2605.10981](https://arxiv.org/abs/2605.10981)

    该论文深入分析了SimPO中超参数$\beta$和$\gamma$的作用机制，发现$\beta$主要用于过滤噪声样本且$\gamma$的语义与扩大奖励差距不对齐，并据此提出了通过比率奖励边际改进的$\xi$-DPO方法。

    

    无参考的偏好优化已成为从人类反馈中进行强化学习（RLHF）的一种高效替代方案，其中简单偏好优化通过一个简单的目标消除了显式的参考模型，展现出强大的性能。然而，SimPO中超参数$\beta$和$\gamma$的联合调整仍然是一个核心挑战。我们认为这一困难源于SimPO中的边际公式在具有不同奖励差距结构的数据集之间不易解释。为了更好地理解这一问题，我们对SimPO进行了全面分析，发现$\beta$不仅仅是作为奖励缩放因子，其主要功能是过滤噪声样本，而SimPO定义的奖励边际$\gamma$在语义上并未与显式扩大被选择和被拒绝响应之间的奖励差距很好地对齐。受这些观察的启发，我们（摘要在此处被截断）

    arXiv:2605.10981v2 Announce Type: replace-cross  Abstract: Reference-free preference optimization has emerged as an efficient alternative to reinforcement learning from human feedback, with Simple Preference Optimization(SimPO) demonstrating strong performance by eliminating the explicit reference model through a simple objective. However, the joint tuning of the hyperparameters $\beta$ and $\gamma$ in SimPO remains a central challenge. We argue that this difficulty arises because the margin formulation in SimPO is not easily interpretable across datasets with different reward gap structures. To better understand this issue, we conduct a comprehensive analysis of SimPO and find that $\beta$, rather than merely serving as a reward scaling factor, primarily functions to filter noisy samples, while the reward margin $\gamma$ defined by SimPO is not semantically well aligned with explicitly enlarging the reward gap between chosen and rejected responses. Motivated by these observations, we 
    
[^371]: STEPS：面向推理的选择性同策略自蒸馏方法

    STEPS: Selective On-Policy Self-Distillation for Reasoning

    [https://arxiv.org/abs/2605.10194](https://arxiv.org/abs/2605.10194)

    STEPS通过选择性地控制自蒸馏的位置、方向与持续时间——对关键片段施加前向KL、对错误片段施加反向KL，并在短暂蒸馏后过渡到纯GRPO——在多个模型的数学推理强化学习训练中显著超越GRPO。

    

    同策略自蒸馏（OPSD）让模型在特权上下文下充当自己的教师，为模型自身的推理轨迹提供token级别的监督。然而，在我们的数学强化学习场景中，持续的全token指导可能会损害训练效果——这种指导可能不必要地约束非关键token，并强化由推理时不可获得的特权信息所引入的偏差。基于这些风险，我们提出了STEPS，一个选择性的OPSD框架，用于控制蒸馏的位置、方向和持续时间。STEPS识别学生模型生成轨迹中的关键片段，对关键片段应用前向KL散度、对错误片段应用反向KL散度，并在短暂的蒸馏阶段后逐渐过渡到纯GRPO训练。在来自三个模型家族的四个模型上，STEPS的平均准确率均优于GRPO。在Qwen3-8B上，使用强标注器时，STEPS在四个数学基准和GPQA-Diamond上的平均准确率实现了2.76%的绝对提升。

    arXiv:2605.10194v2 Announce Type: replace  Abstract: On-policy self-distillation (OPSD) uses a model as its own teacher under privileged context, providing token-level supervision on the model's own reasoning trajectories. However, persistent all-token guidance can degrade training in our math RL setting. Such guidance may unnecessarily constrain non-critical tokens and reinforce biases induced by privileged information unavailable at inference. Motivated by these risks, we propose STEPS, a selective OPSD framework that controls the location, direction, and duration of distillation. STEPS identifies critical spans in student rollouts, applies forward KL to key spans or reverse KL to error spans, and gradually transitions to pure GRPO after a short distillation phase. Across four models from three families, STEPS improves mean accuracy over GRPO. On Qwen3-8B, it raises average accuracy across four math benchmarks and GPQA-Diamond by an absolute 2.76% with a strong annotator. Using the t
    
[^372]: 归一化残差网络中缩放行为的定性测试风险机制

    A Qualitative Test-Risk Mechanism for Scaling Behavior in Normalized Residual Networks

    [https://arxiv.org/abs/2605.08297](https://arxiv.org/abs/2605.08297)

    本文提出了一个统一理论框架，将归一化残差网络深度扩展带来的缩放行为分解为表示增益、优化增益和泛化迁移，并证明了在零初始化一阶下降条件下扩展后的模型能以高概率获得严格更优的测试风险。

    

    缩放行为，即测试性能通常随着模型规模和数据量的增加而提升，是现代深度学习中的核心经验现象，但其理论基础仍不完整。在本文中，我们研究归一化残差网络中的深度扩展问题：从一个在旧假设类中训练好的模型出发，我们在中间层插入一个新的残差块，并探讨这种扩展何时能够带来可证明的测试风险改进。我们开发了一个统一框架，将该问题分解为表示增益、优化增益和泛化迁移三个部分。首先，在零初始化附近的一阶下降条件下，我们证明扩展后的假设类以高概率包含一个辅助跳板模型，其测试风险严格小于原始模型。其次，在针对后归一化残差架构量身定制的范数控制条件下，我们建立了基于范数的R……

    arXiv:2605.08297v2 Announce Type: replace-cross  Abstract: The scaling behavior, in which test performance often improves as model size and data increase, is a central empirical phenomenon in modern deep learning, yet its theoretical basis remains incomplete. In this paper, we study depth expansion in normalized residual networks: starting from a trained model in an old hypothesis class, we insert a new residual block at an intermediate layer and ask when such an expansion can yield a provable improvement in test risk. We develop a unified framework that decomposes this question into representational gain, optimization gain, and generalization transfer. First, under a first-order descent condition near zero initialization, we prove that the expanded hypothesis class contains an auxiliary jumpboard model with strictly smaller test risk than the original model with high probability. Second, under norm control tailored to post-normalized residual architectures, we establish a norm-based R
    
[^373]: 连续潜在扩散语言模型

    Continuous Latent Diffusion Language Model

    [https://arxiv.org/abs/2605.06548](https://arxiv.org/abs/2605.06548)

    提出Cola DLM，一种分层潜在扩散语言模型，通过文本VAE、块因果DiT与条件解码，在连续潜在空间中执行潜在先验传输而非词元级重建，将全局语义组织与局部文本实现解耦，同时兼顾生成效率、可扩展表示学习和全局语义建模。

    

    大语言模型在自回归范式下取得了显著成功，但高质量文本生成并不必须局限于固定的从左到右生成顺序。现有的替代方案仍然难以同时实现生成效率、可扩展的表示学习以及有效的全局语义建模。我们提出了Cola DLM，一种通过分层信息分解来构建文本生成的分层潜在扩散语言模型。Cola DLM首先利用文本VAE学习稳定的文本到潜在空间的映射，然后在连续潜在空间中借助块因果DiT建模全局语义先验，最后通过条件解码生成文本。从统一的马尔可夫路径视角来看，其扩散过程执行的是潜在先验的传输，而非词元级别的观测重建，从而将全局语义组织与局部文本实现分离开来。这一设计带来了更灵活的

    arXiv:2605.06548v2 Announce Type: replace-cross  Abstract: Large language models have achieved remarkable success under the autoregressive paradigm, yet high-quality text generation need not be tied to a fixed left-to-right order. Existing alternatives still struggle to jointly achieve generation efficiency, scalable representation learning, and effective global semantic modeling. We propose Cola DLM, a hierarchical latent diffusion language model that frames text generation through hierarchical information decomposition. Cola DLM first learns a stable text-to-latent mapping with a Text VAE, then models a global semantic prior in continuous latent space with a block-causal DiT, and finally generates text through conditional decoding. From a unified Markov-path perspective, its diffusion process performs latent prior transport rather than token-level observation recovery, thereby separating global semantic organization from local textual realization. This design yields a more flexible n
    
[^374]: 模型合并：基础与算法

    Model Merging: Foundations and Algorithms

    [https://arxiv.org/abs/2605.01580](https://arxiv.org/abs/2605.01580)

    本论文提出模型合并作为深度学习的替代范式，直接在权重空间合并独立训练的神经网络而无需优化或原始训练数据，并引入了基于Frank-Wolfe优化的循环一致合并算法C²M³，可将多个网络对齐至无参考的共享参数空间。

    

    现代深度学习通常将模型视为独立的产物：独立训练、针对特定目的进行专业化，并在出现更好的版本时被替换。本论文研究模型合并作为一种替代范式：直接在权重空间中合并独立训练的神经网络，几乎不需要或完全不需要优化，也无需访问原始训练数据。本论文考虑两种主要情形。在单任务设置中，模型共享相同目标但初始化不同，我们提出了C²M³，一种基于Frank-Wolfe优化的循环一致合并算法。C²M³将多个网络对齐到一个共享的、无参考的参数空间中，使权重平均变得有意义，而不偏向任何单个模型。在多任务设置中，模型从相同的预训练初始化出发针对不同下游任务进行微调，我们首先发展了一个理论……（摘要原文在此处截断）

    arXiv:2605.01580v2 Announce Type: replace-cross  Abstract: Modern deep learning usually treats models as separate artifacts: trained independently, specialized for particular purposes, and replaced when improved versions appear. This thesis studies model merging as an alternative paradigm: combining independently trained neural networks directly in weight space, with little or no optimization and without requiring access to the original training data.   The thesis considers two main regimes. In the single-task setting, where models share an objective but differ in initialization, we introduce C$^2$M$^3$, a cycle-consistent merging algorithm based on Frank-Wolfe optimization. C$^2$M$^3$ aligns multiple networks into a shared, reference-free parameter space, making weight averaging meaningful without privileging any individual model.   In the multi-task setting, where models are fine-tuned for different downstream tasks from a common pretrained initialization, we first develop a theoreti
    
[^375]: 基于大语言模型融合与对齐增强的尾部物品序列推荐

    Fusion and Alignment Enhancement with Large Language Models for Tail-item Sequential Recommendation

    [https://arxiv.org/abs/2604.03688](https://arxiv.org/abs/2604.03688)

    本文提出了一种融合与对齐增强框架，利用大语言模型有效融合协同信号与语义知识，并解决ID嵌入空间与大语言模型嵌入空间的结构不一致问题，从而提升尾部物品序列推荐的准确性。

    

    序列推荐通过从用户的历史交互序列中学习用户偏好，并提供个性化推荐。在现实场景中，大多数物品的交互十分稀疏，这被称为尾部物品问题。该问题限制了模型准确捕捉物品转移模式的能力。为解决这一问题，大语言模型通过捕捉物品之间的语义关系提供了一种有前景的解决方案。尽管先前已有工作利用大语言模型衍生的嵌入来丰富尾部物品的表示，但它们仍存在以下局限：1）难以有效融合协同信号与语义知识，导致物品嵌入质量欠佳；2）现有方法忽略了ID嵌入空间与大语言模型嵌入空间之间的结构不一致性，导致信号冲突，降低了推荐准确率。在本工作中，我们提出了一个融合与对齐增强框架（摘要原文在此处截断）。

    arXiv:2604.03688v2 Announce Type: replace-cross  Abstract: Sequential Recommendation (SR) learns user preferences from their historical interaction sequences and provides personalized suggestions. In real-world scenarios, most items exhibit sparse interactions, known as the tail-item problem. This issue limits the model's ability to accurately capture item transition patterns. To tackle this, large language models (LLMs) offer a promising solution by capturing semantic relationships between items. Despite previous efforts to leverage LLM-derived embeddings for enriching tail items, they still face the following limitations: 1) They struggle to effectively fuse collaborative signals with semantic knowledge, leading to suboptimal item embedding quality. 2) Existing methods overlook the structural inconsistency between the ID and LLM embedding spaces, causing conflicting signals that degrade recommendation accuracy. In this work, we propose a Fusion and Alignment Enhancement framework wit
    
[^376]: PaperRecon：通过论文重构刻画AI智能体的科学写作能力

    PaperRecon: Characterizing Scientific Writing Capabilities of AI Agents through Paper Reconstruction

    [https://arxiv.org/abs/2604.01128](https://arxiv.org/abs/2604.01128)

    PaperRecon提出了一种新颖的论文重构评估框架，通过让AI智能体依据已有论文的结构化概要重构完整论文并与原文对比，从内容覆盖度和幻觉两个维度全面刻画智能体的科学写作能力。

    

    随着编码智能体（coding agents）已经能够生成完整的研究论文，评估其实际写作质量与潜在风险变得至关重要。现有的评估主要依赖整体评审分数，这种方式衡量的是论文是否达到录用水准，但对各个智能体具体如何写作缺乏深入洞察。我们提出了论文重构评估（Paper Reconstruction Evaluation，简称PaperRecon），这是一个从多个角度刻画科学写作能力的新型框架。PaperRecon将科学写作任务形式化为一个重构问题：给定源自一篇已有论文的结构化概要及相关辅助资源，智能体需要重构出完整论文，随后将其与原论文直接对比。我们评估科学写作的两个核心方面：内容覆盖度通过针对各章节的评分标准衡量重构论文对预期科学内容的捕捉程度，而幻觉分析……（摘要原文在此处截断）

    arXiv:2604.01128v2 Announce Type: replace-cross  Abstract: As coding agents become capable of generating entire research papers, assessing their actual writing quality and risks has become critical. Existing evaluations primarily rely on overall review scores, which assess acceptance-worthiness but provide limited insight into how individual agents write. We introduce $\textbf{Paper Reconstruction Evaluation}$ (PaperRecon), a novel framework for characterizing scientific writing capabilities from multiple perspectives. PaperRecon formulates scientific writing as a reconstruction task. Given a structured overview and supporting resources derived from an existing paper, an agent reconstructs the full paper, which is then directly compared with the original. We evaluate two core aspects of scientific writing. $\textbf{Content Coverage}$ measures how well the reconstructed paper captures the intended scientific content using section-specific rubrics, while $\textbf{Hallucination}$ analysis
    
[^377]: 谱紧凑训练：通过永久截断SVD和Stiefel流形QR回缩实现内存高效训练，以及在预训练模型上的负面结果

    Spectral Compact Training: Memory-Efficient Training via Permanent Truncated SVD and Stiefel QR Retraction, with Negative Results on Pretrained Models

    [https://arxiv.org/abs/2604.00733](https://arxiv.org/abs/2604.00733)

    谱紧凑训练（SCT）通过将权重矩阵永久存储为截断SVD因子并在Stiefel流形上做QR回缩，实现了极致的内存效率（每层MLP内存减少199倍，可在16GB设备上运行70B规模模型的训练步骤），但负面结果表明该方法无法有效微调预训练模型。

    

    谱紧凑训练（SCT）将每个权重矩阵永久存储为截断SVD因子（W = U diag(s) V^T），从不构建稠密矩阵，并在每次优化器更新后通过QR分解将U和V回缩到Stiefel流形上。本修订版（v3）保留了原有的内存基准测试结果，纠正了我们此前对收敛差距的解读，并补充了后续实验。（1）内存方面的结论得到复现：在秩为32时，每个MLP层的训练内存减少199.1倍；一个70B规模形状的模型的完整训练步骤可以在16 GB的Steam Deck上运行，其参数和优化器状态仅占用7.2 GB（由元素数量计算得出），而稠密FP32 Adam需要1,245 GB；另一次独立运行测得FP64下的峰值常驻内存为13.4 GB。这是单步训练的内存测试，而非训练完成的模型。（2）质量方面的结论在预训练模型上不成立。使用SCT微调SmolLM2-1.7B时，无论秩取32到256之间的任何值，损失都停滞在4.2至4.5，而稠密训练可达到1.29。版本……

    arXiv:2604.00733v3 Announce Type: replace-cross  Abstract: Spectral Compact Training (SCT) stores every weight matrix as permanent truncated SVD factors, W = U diag(s) V^T, never builds the dense matrix, and retracts U and V onto the Stiefel manifold by QR after each optimizer step. This revision (v3) keeps the original memory benchmarks, corrects our earlier reading of the convergence gap, and adds follow-up experiments. (1) The memory claim reproduces: 199.1x less training memory per MLP layer at rank 32, and one full training step of a 70B-shaped model runs on a 16 GB Steam Deck, with 7.2 GB of parameter and optimizer state (computed from element counts) against 1,245 GB for dense FP32 Adam; a separate run measured 13.4 GB peak resident memory in FP64. This is a memory test on one step, not a trained model. (2) The quality claim does not hold on pretrained models. Fine-tuning SmolLM2-1.7B with SCT plateaus at loss 4.2 to 4.5 against 1.29 dense at every rank from 32 to 256. Versions 
    
[^378]: 电路启发的高阶神经网络：推进人工神经元动力学研究

    Advancing Artificial Neuron Dynamics in Circuit-inspired High-order Neural Networks

    [https://arxiv.org/abs/2603.23977](https://arxiv.org/abs/2603.23977)

    该论文提出电路启发的高阶神经网络（CHONN），通过在计算模块内级联遵循基尔霍夫电路定律的神经元 compartments，建立了级联深度与动力学阶数之间的数学关系，使高阶动力学能够独立于网络深度构建，并证明级联结构在精度与效率上均优于并行结构。

    

    神经网络的设计大多聚焦于人工神经元之间的连接方式，而其内部动力学的计算潜力仍未得到充分探索。受神经元间电学耦合的启发，我们提出了电路启发的高阶神经网络（CHONN），该方法在计算模块内部直接级联受基尔霍夫电路定律支配的神经元 compartments。我们建立了 compartment 级联深度与动力学阶数之间的数学关系，使结构化的高阶动力学可以独立于网络深度进行构建。受控实验表明，与模块间堆叠相比，模块内级联在多个阶数上降低了导数误差，并增强了局部扰动对远处视觉特征的影响。在相同计算成本下，级联结构也优于并行结构。在偏微分方程等任务上的实验（摘要原文在此处截断）……

    arXiv:2603.23977v3 Announce Type: replace-cross  Abstract: Neural network design has largely focused on how artificial neurons are connected, while the computational potential of their internal dynamics remains underexplored. Inspired by electrical coupling between neuronal compartments, we introduce circuit-inspired high-order neural networks (CHONN), which directly cascade compartments governed by Kirchhoff's circuit laws within a computational block. We establish a mathematical relationship between compartment cascade depth and dynamical order, enabling structured higher-order dynamics to be constructed independently of network depth. Controlled experiments show that intra-block cascades reduce derivative errors across multiple orders compared with inter-block stacking and strengthen the effects of local perturbations on distant visual features. Cascaded structures also outperform parallel counterparts at the same computational cost. Experiments on partial differential equations and
    
[^379]: 为科学发现塑造面向专家视角的AI解释

    Shaping AI Explanations to Expert Perspectives for Scientific Discovery

    [https://arxiv.org/abs/2603.21846](https://arxiv.org/abs/2603.21846)

    该论文提出了一个基于强化学习的框架，根据专家的结构化认知视角生成条件化AI解释，使科学知识图谱上的解释（如药物再利用和药物-靶点相互作用预测）更符合不同专家的判断偏好。

    

    科学发现中的AI解释通常围绕单一的解释质量标准进行优化。然而，专家们在评估证据、权衡机制重要性和判断相关性方面存在差异，这意味着通用型解释可能无法提供专家认为最有信息量或最有说服力的证据。我们证明这些差异呈现出结构化的认知视角，并探究以这些视角为条件的解释是否更受专家青睐。为研究这一问题，我们引入了一个基于强化学习的框架，用于生成“视角条件化解释”，该框架由基于专家评估构建的LLM人格化代理的判断来引导。我们在科学知识图谱上实例化该框架，并通过药物再利用和药物-靶点相互作用预测在药物发现领域进行评估。专家研究表明，视角条件化解释能够捕捉（原文此处截断）

    arXiv:2603.21846v3 Announce Type: replace  Abstract: AI explanations for scientific discovery are typically optimized around a single notion of explanation quality. Experts, however, differ in how they assess evidence, prioritize mechanisms, and judge relevance, meaning that a general-purpose explanation may not provide the evidence an expert finds most informative or convincing. We show that these differences exhibit structured epistemic perspectives and ask whether explanations conditioned on these perspectives are preferred by experts. To study this, we introduce a reinforcement learning-based framework for generating \textit{perspective-conditioned explanations}, which is guided by the judgments of LLM-based personas derived from expert evaluations. We instantiate the framework over scientific knowledge graphs and evaluate it in drug discovery through drug repurposing and drug--target interaction prediction. Expert studies show that perspective-conditioned explanations capture char
    
[^380]: AutoMOOSE：用于自主相场模拟的智能体AI

    AutoMOOSE: An Agentic AI for Autonomous Phase-Field Simulation

    [https://arxiv.org/abs/2603.20986](https://arxiv.org/abs/2603.20986)

    AutoMOOSE是一个开源多智能体AI框架，仅需一条自然语言提示即可通过六个专门智能体（架构师、输入编写器、运行器、审查者、可视化、怀疑者）自主完成相场模拟从构建、执行、分析到对抗性验证的全生命周期，并在晶粒长大与失稳分解两个物理领域验证了其可靠性。

    

    相场建模将热力学与动力学同微观组织演化联系起来，但诸如MOOSE这类多物理场框架需要专业知识来构建输入文件、管理模拟活动、诊断故障并验证结果。我们提出了AutoMOOSE，一个开源的多智能体框架，它能够通过单个自然语言提示来编排整个模拟生命周期。六个专门的智能体——架构师、输入编写器、运行器、审查者、可视化以及基于物理的怀疑者——生成、执行、分析并对模拟进行对抗性测试，以检验其是否符合守恒定律、渐近极限和标度关系。我们在两个领域验证了AutoMOOSE：由Allen-Cahn动力学控制的非守恒铜晶粒长大过程，以及由Cahn-Hilliard动力学控制的守恒Fe-Cr合金失稳分解过程。在一个前瞻性设定的、涵盖温度、晶粒数量、分辨率和模型形式的25项任务晶粒长大基准测试中，AutoMOOSE生成……

    arXiv:2603.20986v3 Announce Type: replace  Abstract: Phase-field modeling links thermodynamics and kinetics to microstructural evolution, but multiphysics frameworks such as MOOSE require expertise to construct inputs, manage campaigns, diagnose failures, and validate results. We introduce AutoMOOSE, an open-source multi-agent framework that orchestrates the simulation lifecycle from a single natural-language prompt. Six specialized agents--Architect, Input Writer, Runner, Reviewer, Visualization, and a physics-grounded Skeptic--generate, execute, analyze, and adversarially test simulations against conservation laws, asymptotic limits, and scaling relations. We validate AutoMOOSE in two domains: non-conserved copper grain growth governed by Allen-Cahn dynamics and conserved Fe-Cr spinodal decomposition governed by Cahn-Hilliard dynamics. On a prospectively specified 25-task grain-growth benchmark spanning temperature, grain count, resolution, and model formulation, AutoMOOSE generates 
    
[^381]: 轨迹即状态：LLM智能体团队的精确信用分配

    The Trace Is the State: Exact Credit Assignment for LLM Agent Teams

    [https://arxiv.org/abs/2603.06859](https://arxiv.org/abs/2603.06859)

    提出C3方法，通过在决策点替换单条消息并继续运行至最终奖励来执行反事实，从而为LLM智能体团队实现无偏且精确的信用分配，其估计方差与智能体数量无关。

    

    对于LLM智能体团队的信用分配——即每条消息的价值几何——大多被视为预测问题：用学习到的评论家、轨迹级评分或智能体消融来代替定义信用的反事实，而反事实很少被真正执行。通过共享上下文通信的团队则不同：当下游智能体读取的所有内容都写入轨迹时，轨迹就是状态，该反事实便可以被实际执行。此时信用信号可以像任何估计器一样被评判：通过偏差、方差以及与独立参考的一致性。C3（通过反事实延续进行信用分配）在决策点替换一条消息并继续运行至最终奖励，因此其信用是无偏的，且精确到蒙特卡洛误差。在给定采样替代方案的情况下，该误差的方差遵循一个推导出的定律，其中不包含智能体数量的项，且在6个由2个到（原文在此处截断）智能体组成的工作流上观察到的噪声符合该定律。

    arXiv:2603.06859v4 Announce Type: replace  Abstract: Credit assignment for a team of LLM agents, what each message was worth, has mostly been treated as prediction: a learned critic, a trajectory-level score, or an agent ablation stands in for the counterfactual that defines credit, which is rarely run. Teams that communicate through a shared context are different: when everything a downstream agent reads is written into the trace, the trace is the state, and that counterfactual can be executed. A credit signal can then be judged as any estimator is: by bias, variance, and agreement with an independent reference. C3, credit assignment by counterfactual continuation, substitutes one message at a decision point and continues the run to the terminal reward, so its credit is unbiased, exact up to Monte Carlo error. Given the sampled alternatives, that error's variance follows a derived law with no term for the number of agents, and the observed noise follows the law on 6 workflows of 2 to 
    
[^382]: 基于个性化语音动态的心力衰竭持续远程监测

    Continuous Telemonitoring of Heart Failure using Personalised Speech Dynamics

    [https://arxiv.org/abs/2602.19674](https://arxiv.org/abs/2602.19674)

    该论文提出纵向患者内追踪方案（LIPT）与个性化序列编码器（PSE），利用个体历史语音数据捕捉症状变化轨迹以实现心力衰竭的持续远程监测，其准确率普遍优于传统横断面分类模型。

    

    通过语音信号对心力衰竭（HF）进行远程监测，为患者的长期管理提供了一种无创且经济的解决方案。然而，个体间声音特征的显著异质性常常限制了传统横断面分类模型的准确性。为解决这一问题，我们提出了一种纵向患者内追踪（LIPT）方案，旨在捕捉个体内部相对症状变化的轨迹。该框架的核心是一个个性化序列编码器（PSE），它将纵向语音记录转化为具有上下文感知能力的潜在表示。通过在每个时间点纳入历史数据，PSE能够对临床轨迹进行整体评估，而非独立地对各次离散就诊进行建模。来自225名患者队列的实验结果显示，纵向模型的平均准确率普遍高于横断面模型。

    arXiv:2602.19674v3 Announce Type: replace-cross  Abstract: Remote monitoring of heart failure (HF) via speech signals provides a non-invasive and cost-effective solution for long-term patient management. However, substantial inter-individual heterogeneity in vocal characteristics often limits the accuracy of traditional cross-sectional classification models. To address this, we propose a Longitudinal Intra-Patient Tracking (LIPT) scheme designed to capture the trajectory of relative symptomatic changes within individuals. Central to this framework is a Personalised Sequential Encoder (PSE), which transforms longitudinal speech recordings into context-aware latent representations. By incorporating historical data at each timestamp, the PSE facilitates a holistic assessment of the clinical trajectory rather than modelling discrete visits independently. Experimental results from a cohort of 225 patients showed generally higher mean accuracies for longitudinal than cross-sectional models, 
    
[^383]: 面向离线强化学习的流Actor-Critic方法

    Flow Actor-Critic for Offline Reinforcement Learning

    [https://arxiv.org/abs/2602.18015](https://arxiv.org/abs/2602.18015)

    该论文提出Flow Actor-Critic方法，通过将流模型同时用于actor设计和基于流式行为代理模型的critic正则化，在D4RL和OGBench等基准上实现了离线强化学习新的最优性能。

    

    离线强化学习（RL）中的数据集分布通常呈现复杂的多模态分布，因此需要超越广泛使用的高斯策略、更具表达能力的策略来捕捉这类分布。为了处理这种复杂的多模态数据集，本文基于近期的流策略，提出了一种新的离线RL的actor-critic方法——Flow Actor-Critic。所提出的方法不仅像以往的流策略那样将流模型用于actor，还利用具有强表达能力的流模型来获取保守的critic，以防止数据分布之外区域的Q值爆炸。为此，我们基于流式行为代理模型提出了一种新形式的critic正则化器，而该代理模型是流式actor设计过程的副产品。通过这种联合方式利用流模型，我们在离线RL的测试数据集（包括D4RL和最新的OGBench基准）上取得了新的最先进性能。

    arXiv:2602.18015v2 Announce Type: replace-cross  Abstract: The dataset distributions in offline reinforcement learning (RL) often exhibit complex and multi-modal distributions, necessitating expressive policies to capture such distributions beyond widely-used Gaussian policies. To handle such complex and multi-modal datasets, in this paper, we propose Flow Actor-Critic, a new actor-critic method for offline RL, based on recent flow policies. The proposed method not only uses the flow model for actor as in previous flow policies but also exploits the expressive flow model for conservative critic acquisition to prevent Q-value explosion in out-of-data regions. To this end, we propose a new form of critic regularizer based on the flow behavior proxy model obtained as a byproduct of flow-based actor design. Leveraging the flow model in this joint way, we achieve new state-of-the-art performance for test datasets of offline RL including the D4RL and recent OGBench benchmarks.
    
[^384]: AgentNoiseBench：噪声条件下工具使用型大语言模型智能体鲁棒性评估基准

    AgentNoiseBench: Benchmarking Robustness of Tool-Using LLM Agents Under Noisy Condition

    [https://arxiv.org/abs/2602.11348](https://arxiv.org/abs/2602.11348)

    该论文提出AgentNoiseBench，通过自动化流水线将用户噪声与工具噪声两类可控噪声注入现有智能体基准，系统评估工具使用型LLM智能体在噪声环境下的鲁棒性。

    

    大语言模型的最新进展使得基于LLM的智能体在多种基准测试上取得了出色的表现。然而，它们在真实世界部署中的表现往往与基准测试环境下的表现存在差距，尤其是在复杂且不完美的环境中。这种差距很大程度上源于当前主流的训练与评估范式通常建立在理想化假设之上，忽视了真实交互中固有的随机性与噪声。为弥合这一差距，我们提出了AgentNoiseBench，一个用于系统评估智能体模型在噪声环境下鲁棒性的框架。我们首先对真实场景中的偏差与不确定性进行了深入分析，并将环境噪声划分为两大主要类型：用户噪声与工具噪声。基于这一分析，我们开发了一套自动化流水线，能够将可控噪声注入现有的以智能体为中心的基准测试中。

    arXiv:2602.11348v3 Announce Type: replace  Abstract: Recent advances in large language models have enabled LLM-based agents to achieve strong performance on a variety of benchmarks. However, their performance in real-world deployments often that observed on benchmark settings, especially in complex and imperfect environments. This discrepancy largely arises because prevailing training and evaluation paradigms are typically built on idealized assumptions, overlooking the inherent stochasticity and noise present in real-world interactions. To bridge this gap, we introduce AgentNoiseBench, a framework for systematically evaluating the robustness of agentic models under noisy environments. We first conduct an in-depth analysis of biases and uncertainties in real-world scenarios and categorize environmental noise into two primary types: user-noise and tool-noise. Building on this analysis, we develop an automated pipeline that injects controllable noise into existing agent-centric benchmark
    
[^385]: 利用用户日志改进大语言模型系统

    Improve Large Language Model Systems with User Logs

    [https://arxiv.org/abs/2602.06470](https://arxiv.org/abs/2602.06470)

    提出了UNO统一框架，通过将非结构化、嘈杂的用户日志提炼为有用信号并解决离策略优化问题，实现大语言模型系统在真实部署环境中的持续改进。

    

    长期以来，扩大训练数据规模和模型参数规模一直推动着大语言模型（LLM）的进步，但这一范式日益受到高质量数据稀缺以及计算成本上升带来的边际收益递减的制约。因此，近期的研究越来越多地聚焦于从真实部署环境中进行持续学习，其中用户交互日志为模型提供了真实人类反馈和过程知识的丰富来源。然而，从用户日志中学习极具挑战性，因为日志具有非结构化和嘈杂的特性。原生LLM往往难以从嘈杂的用户行为中区分出有用的反馈信号，而用户日志收集与模型优化之间的差异（例如离策略优化问题）进一步加剧了这一难题。为此，我们提出了UNO（User log-driveN Optimization，用户日志驱动优化），这是一个利用用户日志改进大语言模型系统（LLMsys）的统一框架。UNO首先将日志提炼为半结构化……

    arXiv:2602.06470v4 Announce Type: replace-cross  Abstract: Scaling training data and model parameters has long driven progress in large language models (LLMs), but this paradigm is increasingly constrained by the scarcity of high-quality data and diminishing returns from rising computational costs. As a result, recent work increasingly focuses on continual learning from real-world deployment, where user interaction logs provide a rich source of authentic human feedback and procedural knowledge. However, learning from user logs is challenging due to their unstructured and noisy nature. Vanilla LLMs often struggle to distinguish useful feedback signals from noisy user behavior, and the disparity between user log collection and model optimization (e.g., the off-policy optimization problem) further strengthens the problem. To this end, we propose UNO (User log-driveN Optimization), a unified framework for improving LLM systems (LLMsys) with user logs. UNO first distills logs into semi-stru
    
[^386]: 从短视到远见：LLM智能体中的长时程规划

    From Myopic to Foresighted: Long-Horizon Planning in LLM Agents

    [https://arxiv.org/abs/2601.22311](https://arxiv.org/abs/2601.22311)

    该论文揭示了LLM智能体短视逐步推理导致长时程规划失败的根源，并提出FLARE方法，通过显式前瞻、反向价值传播和有限承诺机制实现未来感知的长时程规划。

    

    基于大语言模型（LLM）的智能体在短时程内展现出强大的逐步推理能力，但在长时程规划中往往难以保持连贯的行为。这种失败反映了一个根本性的不匹配：逐步推理会诱导出一种短视的、逐步贪心的策略，该策略足以应对短时程任务，但在长时程规划中会失效。从这一以规划为中心的视角出发，我们研究了处于确定性、完全结构化、具有显式状态转移和评估信号的环境中的LLM智能体。我们的分析揭示了短视策略的一个核心失败模式：由逐步评分诱导的局部最优选择会导致过早的承诺，这些承诺会随时间被系统性放大且难以恢复。我们提出了FLARE（未来感知前瞻与奖励估计，Future-aware LookAhead with Reward Estimation），作为未来感知规划的最小化实现，以强制执行显式前瞻、反向价值传播和有限承诺。

    arXiv:2601.22311v2 Announce Type: replace  Abstract: Large language model (LLM)-based agents exhibit strong step-by-step reasoning capabilities over short horizons, yet often fail to sustain coherent behavior over long planning horizons. This failure reflects a fundamental mismatch: step-wise reasoning induces a myopic, step-wise greedy policy that is adequate for short horizons but fails in long-horizon planning. From this planning-centric perspective, we study LLM-based agents in deterministic, fully structured environments with explicit state transitions and evaluation signals. Our analysis reveals a core failure mode of myopic policies: locally optimal choices induced by step-wise scoring lead to early commitments that are systematically amplified over time and difficult to recover from. We introduce FLARE (Future-aware LookAhead with Reward Estimation) as a minimal instantiation of future-aware planning to enforce explicit lookahead, backward value propagation, and limited commitm
    
[^387]: 从准确率到影响力：用于将工程架构与变革理论对齐的影响力驱动AI框架（IDAIF）

    From Accuracy to Impact: The Impact-Driven AI Framework (IDAIF) for Aligning Engineering Architecture with Theory of Change

    [https://arxiv.org/abs/2512.08449](https://arxiv.org/abs/2512.08449)

    本文提出影响力驱动AI框架（IDAIF），将变革理论的五要素结果链映射到AI系统的五个架构层并辅以保障层，使工程架构设计从单纯追求准确率转向对齐实际影响力目标。

    

    本文提出了影响力驱动AI框架（IDAIF），这是一种将变革理论与人工智能系统设计相连接的概念性架构方法论。IDAIF将五要素结果链——投入、活动、产出、成效和影响力——映射到数据层、流水线层、推理层、智能体层和规范层，并设置一个贯穿全局的保障层用于监控假设与失效情况。该框架借鉴了多目标优化、多智能体编排、因果推理、对抗性去偏以及基于人类反馈的强化学习等方法。文中区分了已有方法与IDAIF特有的规范模板和所提出的控制措施。基于文献的医疗健康示例以及前瞻性的网络安全与软件工程场景展示了逆向映射如何将影响力目标与技术需求相连接。这些内容并不构成对IDAIF的实证评估。

    arXiv:2512.08449v2 Announce Type: replace  Abstract: This paper proposes the Impact-Driven AI Framework (IDAIF), a conceptual architectural methodology connecting Theory of Change (ToC) with artificial intelligence system design. IDAIF maps a five-component results chain-Inputs, Activities, Outputs, Outcomes, and Impact-to Data, Pipeline, Inference, Agentic, and Normative layers, with a cross-cutting Assurance Layer for monitoring assumptions and failures. The framework draws on multi-objective optimization, multi-agent orchestration, causal reasoning, adversarial debiasing, and reinforcement learning from human feedback. Established methods are distinguished from IDAIF-specific specification templates and proposed controls. A literature-based healthcare illustration and prospective cybersecurity and software engineering scenarios show how backward mapping can connect impact goals to technical requirements. They do not constitute an empirical evaluation of IDAIF. Performance figures re
    
[^388]: 通过轮次级重要性采样与截断触发归一化稳定长时程LLM智能体的离策略训练

    Stabilizing Off-Policy Training for Long-Horizon LLM Agent via Turn-Level Importance Sampling and Clipping-Triggered Normalization

    [https://arxiv.org/abs/2511.20718](https://arxiv.org/abs/2511.20718)

    该论文提出SORL方法，通过轮次级重要性采样与截断触发的归一化机制，使策略优化与多轮交互结构对齐并抑制不可靠的离策略梯度更新，从而稳定长时程LLM智能体的离策略强化学习训练，防止性能崩溃。

    

    诸如PPO和GRPO等强化学习（RL）算法被广泛用于训练大语言模型（LLM）以完成多轮智能体任务。然而，在离策略训练流程中，这些方法可能表现出不稳定的优化动态，并容易发生性能崩溃。通过实证分析，我们识别出该设置下两个根本性的不稳定性来源：（1）token级策略优化与轮次结构化交互之间的粒度不匹配；（2）由离策略重要性采样和不准确优势估计所引起的高方差、不可靠的梯度更新。为应对这些挑战，我们提出了SORL（Stabilizing Off-Policy Reinforcement Learning for Long-Horizon Agent Training，面向长时程智能体训练的稳定离策略强化学习方法）。SORL引入了使策略优化与多轮交互结构对齐的机制，并自适应地抑制不可靠的离策略更新，从而带来更加保守和稳健的优化过程。

    arXiv:2511.20718v3 Announce Type: replace-cross  Abstract: Reinforcement learning (RL) algorithms such as PPO and GRPO are widely used to train large language models (LLMs) for multi-turn agentic tasks. However, in off-policy training pipelines, these methods can exhibit unstable optimization dynamics and are prone to perfor- mance collapse. Through empirical analysis, we identify two fundamental sources of instability in this setting: (1) a granularity mismatch between token-level policy optimization and turn- structured interactions, and (2) high-variance and unreliable gradient updates induced by off- policy importance sampling and inaccurate advantage estimation. To address these challenges, we propose SORL, Stabilizing Off-Policy Reinforcement Learning for Long-Horizon Agent Train- ing. SORL introduces mechanisms that align policy optimization with the structure of multi- turn interactions and adaptively suppress unreliable off-policy updates, yielding more conserva- tive and robu
    
[^389]: AgentSUMO：基于大语言模型的SUMO交互式仿真场景生成智能体框架

    AgentSUMO: An Agentic Framework for Interactive Simulation Scenario Generation in SUMO via Large Language Models

    [https://arxiv.org/abs/2511.06804](https://arxiv.org/abs/2511.06804)

    AgentSUMO是一个开源智能体框架，通过交互式规划协议（IPP）与模型上下文协议（MCP），让用户能以自然语言对话和地图交互的方式将SUMO交通仿真转化为完整的决策支持工作流。

    

    交通仿真是评估交通干预措施的成熟工具，然而像城市交通仿真平台SUMO（Simulation of Urban MObility）这样的工具仍然仅限于领域专家使用。大语言模型（LLM）的集成虽然通过自然语言命令降低了使用门槛，但它们只是自动化了SUMO的操作，而非支持城市利益相关者的决策过程——后者需要将抽象的政策目标转化为有效的仿真场景、比较不同备选方案并解读结果。我们提出了AgentSUMO，这是一个开源的智能体框架，通过自然语言对话和直接的地图交互，将SUMO转变为决策支持工作流。由交互式规划协议（IPP）管理的推理层在任何工具运行之前识别缺失的参数并与用户进行澄清。执行层则在模型上下文协议（MCP）下集成了仿真运行、结果存储和配置编辑功能。

    arXiv:2511.06804v2 Announce Type: replace-cross  Abstract: Traffic simulation is an established tool for evaluating transportation interventions, yet platforms such as Simulation of Urban MObility (SUMO) remain confined to domain experts. Large Language Model (LLM) integrations lower this barrier through natural-language commands, but they automate SUMO operation rather than support the decision process of urban stakeholders, which requires translating an abstract policy objective into a valid scenario, comparing alternatives, and interpreting outcomes. We present AgentSUMO, an open-source agentic framework that turns SUMO into a decision-support workflow through natural-language dialogue and direct map interaction. A reasoning layer governed by an Interactive Planning Protocol (IPP) identifies missing parameters and clarifies them with the user before any tool runs. An execution layer integrates simulation, result storage, and configuration editing under the Model Context Protocol. An
    
[^390]: 因果抽象网络：一个层论框架

    Networks of Causal Abstractions: A Sheaf-theoretic Framework

    [https://arxiv.org/abs/2509.25236](https://arxiv.org/abs/2509.25236)

    提出了因果抽象网络（CAN）这一层论框架，将网络上异构智能体的局部混合因果模型及其因果知识通过构造性线性因果抽象映射相联系，把信号处理从向量值测量扩展到编码因果机制知识的分布信号。

    

    我们考虑通过网络相互关联的多个智能体，每个智能体对感兴趣的现象都拥有一个局部的、依赖于视角的混合因果模型（MCM）。局部模型在分辨率和因果变量方面是异构的，反映了智能体对环境的有限访问。每个混合因果模型都会诱导出一个由观察、干预和反事实分布组成的凸集，即该智能体的因果知识（CK）。我们引入了因果抽象网络（CAN），这是一个层论框架，其茎承载着智能体的因果知识，其映射是跨分辨率关联智能体的构造性线性因果抽象和嵌入。因此，CAN 上的信号是概率分布的集合，每个智能体对应一个分布：我们从图信号处理（GSP）和层信号处理（SSP）的向量值测量，转向编码关于生成这些测量的机制知识的信号。我们首先形式化了 CAN 扩散算子。

    arXiv:2509.25236v4 Announce Type: replace  Abstract: We consider multiple agents related over a network, each having a local and perspective-dependent mixture causal model (MCM) of a phenomenon of interest. Local models are heterogeneous in resolution and causal variables, reflecting the limited access of the agents to the environment. Each MCM induces a convex set of observational, interventional, and counterfactual distributions, the agent's causal knowledge (CK). We introduce the causal abstraction network (CAN), a sheaf-theoretic framework whose stalks carry the agents' CK and whose maps are constructive linear causal abstractions and embeddings relating agents across resolutions. A signal on a CAN is thus a collection of probability distributions, one per agent: we move from the vector-valued measurements of graph (GSP) and sheaf signal processing (SSP) to signals that encode knowledge about the mechanisms generating those measurements. We first formalize the CAN diffusion operato
    
[^391]: MMGraphRAG：当文字与图像共享一个节点

    MMGraphRAG: When Words and Pictures Share a Node

    [https://arxiv.org/abs/2507.20804](https://arxiv.org/abs/2507.20804)

    MMGraphRAG通过让文字与图像在多模态知识图谱中共享同一实体节点，将视觉实体及描述融入文本检索，使DocBench学术问答准确率从52.5%大幅提升至75.3%。

    

    一张图像可能描绘了文档在别处提及的实体。MMGraphRAG构建了一个可复用的多模态知识图谱（MMKG），其中通过一个共享节点将文本和图像中关于该实体的证据连接起来。其链接器SpecLink利用邻近文本实体之间的关系为每个视觉实体选择候选对象。我们针对新闻文章、学术论文和插图小说引入了跨模态实体链接（CMEL）基准，并在DocBench和MMLongBench上评估文档问答（QA）任务。在CMEL上，在总边亲和度相同的情况下，对关系进行单独加权比均匀加权将微观和文档宏观对齐准确率分别提高了5.08和4.31个百分点。在255个DocBench学术问题上，生成器仅读取从每个图谱中检索到的文本，将视觉实体及其描述添加到文本图谱中使准确率从52.5%提高到75.3%。合并匹配的实体及其描述并……（摘要原文在此处截断）

    arXiv:2507.20804v4 Announce Type: replace  Abstract: An image can depict an entity that a document names elsewhere. MMGraphRAG builds a reusable multimodal knowledge graph (MMKG) in which a shared node connects evidence about that entity across text and images. Its linker, SpecLink, uses relations among nearby textual entities to select candidates for each visual entity. We introduce the Cross-Modal Entity Linking (CMEL) benchmark for news articles, academic papers, and illustrated novels, and evaluate document question answering (QA) on DocBench and MMLongBench. On CMEL, weighting relations individually improves micro and document-macro alignment accuracy by 5.08 and 4.31 percentage points over uniform weighting with the same total edge affinity. On 255 DocBench academic questions, the generator reads only text retrieved from each graph. Adding visual entities and descriptions to the text graph raises accuracy from 52.5% to 75.3%. Merging matched entities and their descriptions and re
    
[^392]: 基于深度学习的乳腺X线摄影乳腺癌检测：泰国人群的多中心验证研究

    Deep Learning-Based Breast Cancer Detection in Mammography: A Multi-Center Validation Study in Thai Population

    [https://arxiv.org/abs/2506.03177](https://arxiv.org/abs/2506.03177)

    本研究开发了一种基于改进EfficientNetV2-S架构与增强注意力机制的深度学习系统，用于乳腺X线摄影乳腺癌检测，并通过泰国人群的多中心数据集验证了其检测性能与跨医院泛化能力。

    

    本研究提出了一种用于乳腺X线摄影乳腺癌检测的深度学习系统，该系统采用改进的EfficientNetV2-S架构并增强了注意力机制。模型在泰国一家大型医疗中心的乳腺X线片上进行训练，并在三个不同的数据集上进行了验证：域内测试集（9,421例）、活检确诊集（883例）以及从两个不同医院网络收集的域外泛化集（761例）。该模型在域内数据集中检测放射科医生评估的可疑病灶时AUROC为0.89，在活检确诊癌症中为0.96，在域外数据集中为0.94；这些数值反映了三种不同的研究终点和病例构成，而非性能的递进提升。系统的病灶定位能力通过病灶定位分数（LLF）和非病灶定位分数（NLF）进行评估，在识别可疑病灶方面表现出稳健的性能。

    arXiv:2506.03177v3 Announce Type: replace-cross  Abstract: This study presents a deep learning system for breast cancer detection in mammography, developed using a modified EfficientNetV2-S architecture with enhanced attention mechanisms. The model was trained on mammograms from a major Thai medical center and validated on three distinct datasets: an in-domain test set (9,421 cases), a biopsy-confirmed set (883 cases), and an out-of-domain generalizability set (761 cases) collected from two different hospital networks. The model achieved AUROCs of 0.89 for detecting radiologist-assessed suspicious findings in the in-domain set, 0.96 for biopsy-confirmed cancer, and 0.94 for the out-of-domain set; these reflect three different endpoints and case mixes rather than a performance progression. The system's lesion localization capability, evaluated using the Lesion Localization Fraction (LLF) and Non-Lesion Localization Fraction (NLF), demonstrated robust performance in identifying suspiciou
    
[^393]: 不要弃权！识别并解决不确定性

    Do not Abstain! Identify and Solve the Uncertainty

    [https://arxiv.org/abs/2506.00780](https://arxiv.org/abs/2506.00780)

    提出ConfuseBench基准，系统评估并提升LLMs识别和解决文档稀缺、能力有限与查询歧义三类不确定性的能力，推动模型不再简单回避作答，而是主动定位并化解不确定性。

    

    尽管大型语言模型（LLMs）已在各个领域得到广泛应用，但它们在面对不确定场景时经常表现出过度自信，而现有的解决方案主要依赖回避式回答（例如“我不知道”），忽略了识别并处理不确定性来源、从而生成更令人满意的回答的机会。为了系统地研究并提升LLMs识别和处理不确定性来源的能力，我们提出了**ConfuseBench**，这是一个主要关注三种不确定性类型的基准：文档稀缺、能力有限和查询歧义。基于ConfuseBench的实验表明，当前的LLMs难以准确识别不确定性的根本原因并加以解决。它们倾向于将不确定性归因于查询歧义，而忽视自身的能力局限，尤其是较弱的模型。为应对这一挑战，我们首先生成上下文……（摘要原文在此处截断）

    arXiv:2506.00780v2 Announce Type: replace  Abstract: Despite the widespread application of Large Language Models (LLMs) across various domains, they frequently exhibit overconfidence when encountering uncertain scenarios, yet existing solutions primarily rely on evasive responses (e.g., "I don't know") overlooks the opportunity of identifying and addressing the uncertainty to generate more satisfactory responses. To systematically investigate and improve LLMs' ability of recognizing and addressing the source of uncertainty, we introduce \textbf{ConfuseBench}, a benchmark mainly focus on three types of uncertainty: document scarcity, limited capability, and query ambiguity. Experiments with ConfuseBench reveal that current LLMs struggle to accurately identify the root cause of uncertainty and solve it. They prefer to attribute uncertainty to query ambiguity while overlooking capability limitations, especially for those weaker models. To tackle this challenge, we first generate context-a
    
[^394]: 注意力机制视角：探索大语言模型对图结构数据的处理

    Attention Mechanisms Perspective: Exploring LLM Processing of Graph-Structured Data

    [https://arxiv.org/abs/2505.02130](https://arxiv.org/abs/2505.02130)

    本研究从注意力机制视角实证探索了大语言模型处理图结构数据的方式，揭示了LLM对图数据施加注意力的独特现象，并据此提出改进LLM图数据建模的见解。

    

    注意力机制是大语言模型（LLM）取得成功的关键因素，推动了多个领域的重大进展。然而，对于需要强调拓扑连接的图结构数据，注意力机制的表现不如基于固定链接的消息传递机制（例如图神经网络GNN所采用的机制）。这引发了一个问题：“在自然语言环境下，注意力机制对图是否失效？”基于这些观察，我们从注意力机制的视角开展了一项实证研究，探索大语言模型如何处理图结构数据，旨在更深入地理解LLM在图结构上的注意力行为。我们发现了LLM在图结构数据上应用注意力时的独特现象，并对这些发现进行分析，以改进LLM对图结构数据的建模。我们的主要研究发现是：1）虽然大语言模型能够识别图数据并……（摘要原文在此处截断）

    arXiv:2505.02130v2 Announce Type: replace  Abstract: Attention mechanisms are critical to the success of large language models (LLMs), driving significant advancements in multiple fields. However, for graph-structured data, which requires emphasis on topological connections, they fall short compared to message-passing mechanisms on fixed links, such as those employed by Graph Neural Networks (GNNs). This raises a question: ``Does attention fail for graphs in natural language settings?'' Motivated by these observations, we embarked on an empirical study from the perspective of attention mechanisms to explore how LLMs process graph-structured data. The goal is to gain deeper insights into the attention behavior of LLMs over graph structures. We uncovered unique phenomena regarding how LLMs apply attention to graph-structured data and analyzed these findings to improve the modeling of such data by LLMs. The primary findings of our research are: 1) While LLMs can recognize graph data and c
    
[^395]: MASK基准：解耦AI系统中的诚实性与准确性

    The MASK Benchmark: Disentangling Honesty From Accuracy in AI Systems

    [https://arxiv.org/abs/2503.03750](https://arxiv.org/abs/2503.03750)

    该论文提出了MASK基准，通过一个大规模人工精选的真实数据集直接测量模型“主动撒谎”的行为，首次实现了将AI系统的诚实性与准确性真正解耦。

    

    随着大语言模型（LLM）能力的提升和智能体化，对其输出的信任要求显著增长，与此同时，人们越来越担心模型可能会为了追求自身目标而学会撒谎。为应对这些担忧，围绕LLM“诚实性”这一概念的研究逐渐兴起，并出现了一系列旨在缓解欺骗行为的干预方法。然而，一些声称测量诚实性的基准实际上只是变相测量准确性——即模型信念的正确性。此外，目前尚不存在能直接测量语言模型在压力下是否会与经过稳健引导所形成的信念相矛盾的基准。在本工作中，我们引入了一个真实、大规模、由人工精心整理的数据集，用于直接测量“主动撒谎”行为，从而使我们能够将准确性与诚实性区分开来。在多样化的LLM中，我们发现虽然更大的模型在我们的基准上获得了更高的准确性

    arXiv:2503.03750v4 Announce Type: replace-cross  Abstract: As large language models (LLMs) become more capable and agentic, the requirement for trust in their outputs grows significantly, yet at the same time concerns have been mounting that models may learn to lie in pursuit of their goals. To address these concerns, a body of work has emerged around the notion of "honesty" in LLMs, along with interventions aimed at mitigating deceptive behaviors. However, some benchmarks claiming to measure honesty in fact simply measure accuracy--the correctness of a model's beliefs--in disguise. Moreover, no benchmarks currently exist for directly measuring whether language models contradict a robustly elicited belief under pressure. In this work, we introduce a realistic, large-scale human-curated dataset for directly measuring lies of commission, allowing us to disentangle accuracy from honesty. Across a diverse set of LLMs, we find that while larger models obtain higher accuracy on our benchmark
    
[^396]: 一种用于材料生成的周期性贝叶斯流

    A Periodic Bayesian Flow for Material Generation

    [https://arxiv.org/abs/2502.02016](https://arxiv.org/abs/2502.02016)

    提出了CrysBFN，一种基于周期性贝叶斯流的新型晶体生成方法，其通过非单调的熵动力学将贝叶斯流网络扩展到非欧几里得流形上的晶体结构建模。

    

    由于晶体具有独特的周期性物理对称性，晶体数据分布的生成建模是一项重要且具有挑战性的任务。基于扩散的方法在建模晶体分布方面已显示出早期的潜力。最近，贝叶斯流网络（Bayesian Flow Networks）被引入用于聚合带噪声的潜在变量，从而产生方差减小的参数空间，该方法已被证明在建模具有结构约束的欧几里得数据分布方面具有优势（Song 等，2023）。受此启发，我们试图通过克服具有挑战性的理论问题，释放其在建模位于非欧几里得流形上的变量（例如晶体结构中的变量）方面的潜力。我们提出了CrysBFN，一种新颖的晶体生成方法，其核心是提出了周期性贝叶斯流，该流通过展现非单调的熵动力学，与最初基于高斯的BFN存在本质区别。

    arXiv:2502.02016v2 Announce Type: replace-cross  Abstract: Generative modeling of crystal data distribution is an important yet challenging task due to the unique periodic physical symmetry of crystals. Diffusion-based methods have shown early promise in modeling crystal distribution. More recently, Bayesian Flow Networks were introduced to aggregate noisy latent variables, resulting in a variance-reduced parameter space that has been shown to be advantageous for modeling Euclidean data distributions with structural constraints (Song et al., 2023). Inspired by this, we seek to unlock its potential for modeling variables located in non-Euclidean manifolds e.g. those within crystal structures, by overcoming challenging theoretical issues. We introduce CrysBFN, a novel crystal generation method by proposing a periodic Bayesian flow, which essentially differs from the original Gaussian-based BFN by exhibiting non-monotonic entropy dynamics. To successfully realize the concept of periodic B
    
[^397]: 基于守恒定律的图学习用于时空动力学预测

    Conservation-informed Graph Learning for Spatiotemporal Dynamics Prediction

    [https://arxiv.org/abs/2412.20962](https://arxiv.org/abs/2412.20962)

    本文提出守恒信息图神经网络（CiGNN），通过对称性将广义守恒定律嵌入多尺度图网络并结合潜在时间推进策略，实现了有限数据下可解释的时空动力学预测。

    

    以数据为中心的方法在理解和预测时空动力学方面展现出巨大潜力，能够更好地设计和控制目标系统。然而，深度学习模型往往缺乏可解释性、无法遵循内在物理规律，且难以应对多样化的领域。尽管基于几何的方法（如图神经网络GNN）已被提出以进一步应对这些挑战，它们仍需要从大型数据集中挖掘隐含的物理定律，并过度依赖丰富的标注数据。本文提出了守恒信息图神经网络（CiGNN），这是一种端到端可解释的学习框架，能够在有限训练数据的基础上学习时空动力学。该网络通过对称性设计以遵循广义守恒定律，其中守恒与非守恒信息在由潜在时间推进策略所增强的多尺度空间中进行传递。

    arXiv:2412.20962v4 Announce Type: replace-cross  Abstract: Data-centric methods have shown great potential in understanding and predicting spatiotemporal dynamics, enabling better design and control of the object system. However, deep learning models often lack interpretability, fail to obey intrinsic physics, and struggle to cope with the various domains. While geometry-based methods, e.g., graph neural networks (GNNs), have been proposed to further tackle these challenges, they still need to find the implicit physical laws from large datasets and rely excessively on rich labeled data. In this paper, we herein introduce the conservation-informed GNN (CiGNN), an end-to-end explainable learning framework, to learn spatiotemporal dynamics based on limited training data. The network is designed to conform to the general conservation law via symmetry, where conservative and non-conservative information passes over a multiscale space enhanced by a latent temporal marching strategy. The effi
    
[^398]: 基于Transformer分层融合网络的多模态音频疾病预测

    Multimodal Audio-based Disease Prediction with Transformer-based Hierarchical Fusion Network

    [https://arxiv.org/abs/2410.09289](https://arxiv.org/abs/2410.09289)

    提出了一种基于Transformer的分层融合网络，通过同时进行模态内和模态间的分层融合，充分利用多模态音频数据的互补特性，从而提升音频疾病预测的诊断性能。

    

    基于音频的疾病预测正在成为传统医学诊断方法的一种有前景的补充，有助于实现早期、便捷且无创的疾病检测与预防。多模态融合通过整合生物声学模态内部或跨模态的不同域特征，已被证明能够有效提升诊断性能。然而，该领域大多数现有方法采用单边融合策略，仅关注模态内融合或模态间融合。这种方式限制了对不同声学特征域与生物声学模态之间互补特性的充分利用。此外，对模态特定空间与模态共享空间中潜在依赖关系的探索不足且相互孤立，削弱了这些方法处理多模态数据固有异质性的能力。为填补这些空白，我们提出了一种基于Transformer的分层融合网络，旨在……（摘要不完整）

    arXiv:2410.09289v3 Announce Type: replace-cross  Abstract: Audio-based disease prediction is emerging as a promising supplement to traditional medical diagnosis methods, facilitating early, convenient, and non-invasive disease detection and prevention. Multimodal fusion, which integrates features from various domains within or across bio-acoustic modalities, has proven effective in enhancing diagnostic performance. However, most existing methods in the field employ unilateral fusion strategies that focus solely on either intra-modal or inter-modal fusion. This approach limits the full exploitation of the complementary nature of diverse acoustic feature domains and bio-acoustic modalities. Additionally, the inadequate and isolated exploration of latent dependencies within modality-specific and modality-shared spaces curtails their capacity to manage the inherent heterogeneity in multimodal data. To fill these gaps, we propose a transformer-based hierarchical fusion network designed for 
    
[^399]: 面向斗地主的组合Q学习

    Combinatorial Q-Learning for Dou Di Zhu

    [https://arxiv.org/abs/1901.08925](https://arxiv.org/abs/1901.08925)

    本文提出组合Q学习（CQL）方法，通过两阶段网络缩减动作空间并结合顺序不变的max池化操作提取基本动作间关系，有效解决了斗地主中巨大组合动作空间的挑战，其性能优于朴素Q学习和A3C等基线算法。

    

    近年来，深度强化学习（DRL）受到了广泛关注，并已被证明能够在Atari游戏和围棋中达到甚至超越人类水平。然而，这些游戏通常被假设具有少量固定的动作数量，并且可以用简单的CNN网络进行训练。在本文中，我们研究了一类在亚洲流行的特殊纸牌游戏——斗地主，在该游戏中，两个对抗性的智能体组在每个时间步都必须考虑大量的出牌组合，从而导致动作数量巨大。我们提出了一种处理组合动作的新颖方法，称之为组合Q学习（CQL）。我们采用两阶段网络来缩减动作空间，并利用顺序不变的max池化操作来提取基本动作之间的关系。实验结果表明，我们的方法优于其他基线学习算法，如朴素Q学习和A3C。我们还开发了一个易于使用的纸牌游戏环境……

    arXiv:1901.08925v3 Announce Type: replace-cross  Abstract: Deep reinforcement learning (DRL) has gained a lot of attention in recent years, and has been proven to be able to play Atari games and Go at or above human levels. However, those games are assumed to have a small fixed number of actions and could be trained with a simple CNN network. In this paper, we study a special class of Asian popular card games called Dou Di Zhu, in which two adversarial groups of agents must consider numerous card combinations at each time step, leading to huge number of actions. We propose a novel method to handle combinatorial actions, which we call combinatorial Q-learning (CQL). We employ a two-stage network to reduce action space and also leverage order-invariant max-pooling operations to extract relationships between primitive actions. Results show that our method prevails over other baseline learning algorithms like naive Q-learning and A3C. We develop an easy-to-use card game environments and tr
    
[^400]: 完美对齐可能对图形对比学习产生负面影响

    Perfect Alignment May be Poisonous to Graph Contrastive Learning. (arXiv:2310.03977v1 [cs.LG])

    [http://arxiv.org/abs/2310.03977](http://arxiv.org/abs/2310.03977)

    本研究探讨了图形对比学习中增强方法和下游性能的关系，并发现图形对比学习主要通过分离不同类别的节点来为下游任务做出贡献。

    

    图形对比学习旨在通过对齐正样本和分离负样本来学习节点表示。然而，在基于图形的学习中，对于特定增强方法背后的内在规律的研究有限。什么样的增强方法可以提高下游性能？对比学习如何实际影响下游任务？为什么增强的幅度很重要？本文试图通过建立增强方法和下游性能之间的联系，以及对对比学习的泛化性进行研究来回答这些问题。我们的发现表明，图形对比学习主要通过分离不同类别而不是聚集同一类别的节点来为下游任务做出贡献。因此，无法解释对比学习的成功，即全部样本完美对齐和增强重叠。为了理解增强如何辅助对比学习过程，我们进行了进一步的研究。

    Graph Contrastive Learning (GCL) aims to learn node representations by aligning positive pairs and separating negative ones. However, limited research has been conducted on the inner law behind specific augmentations used in graph-based learning. What kind of augmentation will help downstream performance, how does contrastive learning actually influence downstream tasks, and why the magnitude of augmentation matters? This paper seeks to address these questions by establishing a connection between augmentation and downstream performance, as well as by investigating the generalization of contrastive learning. Our findings reveal that GCL contributes to downstream tasks mainly by separating different classes rather than gathering nodes of the same class. So perfect alignment and augmentation overlap which draw all intra-class samples the same can not explain the success of contrastive learning. Then in order to comprehend how augmentation aids the contrastive learning process, we conduct 
    
[^401]: 约束条件下的策略优化用于多功能安全强化学习

    Constraint-Conditioned Policy Optimization for Versatile Safe Reinforcement Learning. (arXiv:2310.03718v1 [cs.LG])

    [http://arxiv.org/abs/2310.03718](http://arxiv.org/abs/2310.03718)

    这个论文提出了一种约束条件下的策略优化框架，用于训练多功能安全强化学习智能体。通过引入多功能值估计和有条件的变分推理模块，该框架在训练效率和零-shot适应能力方面表现优于基准方法。

    

    安全强化学习（RL）专注于训练在预定义安全约束条件下能够最大化奖励的智能体。然而，在部署过程中，学习能够适应不同安全约束要求且无需重新训练的多功能安全策略仍然是一个较为未开发和具有挑战性的领域。在这项工作中，我们提出了多功能安全强化学习问题，并考虑了两个主要需求：训练效率和零-shot适应能力。为了解决这些问题，我们引入了Conditioned Constrained Policy Optimization（CCPO）框架，包括两个关键模块：（1）多功能值估计（VVE），用于在未见过的阈值条件下近似值函数，并且（2）有条件的变分推理（CVI），用于在策略优化中编码任意约束阈值。我们的大量实验表明，CCPO在安全和任务性能方面优于基准，并保持了对不同约束的零-shot适应能力。

    Safe reinforcement learning (RL) focuses on training reward-maximizing agents subject to pre-defined safety constraints. Yet, learning versatile safe policies that can adapt to varying safety constraint requirements during deployment without retraining remains a largely unexplored and challenging area. In this work, we formulate the versatile safe RL problem and consider two primary requirements: training efficiency and zero-shot adaptation capability. To address them, we introduce the Conditioned Constrained Policy Optimization (CCPO) framework, consisting of two key modules: (1) Versatile Value Estimation (VVE) for approximating value functions under unseen threshold conditions, and (2) Conditioned Variational Inference (CVI) for encoding arbitrary constraint thresholds during policy optimization. Our extensive experiments demonstrate that CCPO outperforms the baselines in terms of safety and task performance while preserving zero-shot adaptation capabilities to different constraint 
    

