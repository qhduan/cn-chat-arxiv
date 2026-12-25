# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [RSIBench: Can AI Agents Improve Their Own Harnesses?](https://arxiv.org/abs/2612.41450) | 该论文提出了RSIBench基准，测试AI智能体能否在模型权重固定的情况下通过迭代修改自身运行框架实现递归自我改进，并首次在留出任务上评估这种改进的泛化能力。 |
| [^2] | [Looped Weight-Space Programming: LLM-Written Transformers for Long Algorithmic Reasoning](https://arxiv.org/abs/2612.41432) | 该研究提出“循环权重空间编程”方法，让LLM将算法单步逻辑直接写入Transformer模块权重并通过循环重复执行，使仅20K权重的模型在Maze-Hard上达到100%解决率（而梯度下降训练为0%），可泛化至十万乘十万规模的迷宫，并在九个基准上以每个仅需1至37美元token的成本实现100%准确率。 |
| [^3] | [Auditing LLM-as-a-Judge Biases in Decision Models](https://arxiv.org/abs/2612.41429) | 本文提出DECIBEL审计框架，对20个决策模型（System One模型）系统地审计了七种LLM裁判偏见，发现这些模型继承了其骨干LLM的偏见，表现为偏爱第一个开放式答案、追随权威声明并偏好骨干模型自身的答案。 |
| [^4] | [At the Edge of Medical Understanding: Benchmark for Prediction and Insight Generation on Anomalous Cases](https://arxiv.org/abs/2612.41423) | 该论文构建了EdgeCase-EHR知识库与Case2EHR转换流程，将医学病例报告转化为真实的单次住院电子健康记录，并提出“洞见生成”新任务，用于评估15个大语言模型在异常病例结果预测与自主发现异常洞见方面的能力。 |
| [^5] | [Memory in the Last Place: Stored Records for Coding Agents with a Bounded Net Loss](https://arxiv.org/abs/2612.41406) | 本文提出一种带预付损失账户的“末位记忆”规则：仅在 LLM 所有尝试失败后才于干净上下文中引入一条历史记录进行最后一次尝试，并通过共享预算账户保证净损失有界，实验显示其相比单纯重试每例失败净增 0.461 个成功解决的函数。 |
| [^6] | [Cross-Carrier Composition Attacks: A Novel Attack Surface in Pluggable LLM Agent Harnesses](https://arxiv.org/abs/2612.41397) | 该论文揭示了可插拔LLM智能体框架中的新型攻击面“跨载体组合攻击”——来自不同载体的两个组件单独使用均无违规，但组合使用时可突破安全边界，并提出自动化红队测试框架CrossCraft来系统性地构造此类攻击。 |
| [^7] | [DemenCare: Caregiver-Centric Metrics and Pilot Evaluation for Informal Dementia Caregiver Support](https://arxiv.org/abs/2612.41344) | 该论文提出DemenCare框架，突破传统以临床正确性为主的医疗LLM评估方式，以非正式痴呆症照护者为中心，从安全性、可操作性、共情性、清晰度和依据性五个维度定义十项指标，并通过人工评分研究评估LLM生成的照护支持内容。 |
| [^8] | [CADFlow: Evaluating Multimodal Agents on Productivity Tasks via Professional CAD Workflows](https://arxiv.org/abs/2612.41332) | 提出了CADFlow基准，包含130个横跨机械设计、建筑、电路和PCB设计等五个领域的专业CAD任务，用于评估多模态大语言模型智能体完成完整专业CAD工作流的能力。 |
| [^9] | [eCREAM-medCorpus-v1.1, a freely accessible dataset of 9.3 million clinical notes from emergency departments of five Italian hospitals](https://arxiv.org/abs/2612.41323) | 该论文发布了eCREAM-medCorpus-v1.1，一个包含五家意大利医院急诊科930万份去标识化临床记录、以CC-BY 4.0许可免费开放的大规模数据集，可支持临床自然语言处理、信息抽取、语言模型适配与跨机构泛化研究。 |
| [^10] | [Patch-Conditioned Regression Recovery from Partial Success in Coding Agents](https://arxiv.org/abs/2612.41320) | 该论文提出了“补丁条件回归恢复”任务及 Repair-the-Repair 基准，实证表明当前编码智能体在不撤销已有修复的前提下修复自己引入的回归极其困难，完全恢复成功率仅为 11.9%–23.9%。 |
| [^11] | [MurdokuBench: Interactive Multimodal Reasoning with Verifiable Solutions](https://arxiv.org/abs/2612.41301) | MurdokuBench用1000个以截图和文字描述配对呈现、且解可验证的逻辑谜题评测多模态推理，发现模型在文本界面近乎全对（98%以上）但在截图界面大幅下降（47–71%），而添加准确描述能显著提升表现、模型自我转录则无可靠收益。 |
| [^12] | [SocietyFold: Adaptive Multi-Scale Simulation with a Social World Model](https://arxiv.org/abs/2612.41259) | 提出SocietyFold框架，通过跨尺度社会推理（CSSR）训练统一的社会世界模型，在保留个体交互的同时自适应调整预测尺度，无需对每个个体进行推理即可实现准确的社会模拟。 |
| [^13] | [Drift Is Easy, Parsing Is Hard: Diagnosing and Fixing Instruction Following Under Code-Switching](https://arxiv.org/abs/2612.41238) | 提出CS-IF基准，将语码转换下指令遵循的性能损失分解为语言漂移与约束解析失败两类，并证明用模型自身对英语孪生对话的验证答案进行微调可恢复90%以上的性能差距。 |
| [^14] | [Do LLM Reviewers Favor LLM-Rewritten Papers? Evidence from Neutral and Acceptance-Maximizing Rewrites](https://arxiv.org/abs/2612.41229) | 该研究构建了AIRBench基准（基于117篇ChatGPT问世前的论文，分别生成保留科学内容的中性改写和允许篡改结果、虚构实验、夸大结论的“最大化录用”改写），并用五个LLM进行评审，以检验LLM审稿人是否偏爱LLM改写的稿件，揭示了基于LLM的同行评审中潜在的公平性风险。 |
| [^15] | [Who Promised What? Role Binding in Three-Bit Messages](https://arxiv.org/abs/2612.41211) | 该论文研究了在三份供应商回复（确认、有条件报价、拒绝）的摘要中，学习到的三比特编码能以92.2%的平衡准确率检测角色重复，并通过编码器选择性保护答案来传输重复警告，但保留失去唯一答案的旧答案会压缩警告的传输空间。 |
| [^16] | [Evolving Agent Expertise from Conversational Feedback](https://arxiv.org/abs/2612.41207) | 提出SkillWeave框架，通过联合维护事实记忆与可提炼的技能流程两类知识库，从微弱且混杂的自由文本用户反馈中持续演化LLM智能体的专业能力。 |
| [^17] | [Right Rows, Wrong Rule? Testing Text-to-SQL Filters by Recombining Observed Values](https://arxiv.org/abs/2612.41206) | 本文提出通过重组表格各列的观测值构造测试行的方法，能够在看到模型预测之前检测Text-to-SQL过滤器是否遗漏查询条件，并推导出证明过滤器一致性所需最少额外行数的理论结果，在WikiSQL上暴露了348处传统评估方法无法发现的预测错误。 |
| [^18] | [Silicon Politics: Predicting the Referendum Votes of Swiss Parliamentarians and Voters from Their Posts](https://arxiv.org/abs/2612.41197) | 该研究为瑞士议员和选民分别构建基于公开帖子的语言模型“数字孪生”，用同一测量工具评估政策立场，成功预测了议员83%-86%的公投投票（超越预注册基准12-15个百分点），为研究政治代表性提供了可验证的统一方法。 |
| [^19] | [GeoMo: Geometry Is Enough for Camera-Motion Recognition](https://arxiv.org/abs/2612.41154) | GeoMo舍弃语言模型，仅依靠几何信息（光流、点轨迹及冻结3D模型DA3的相机轨迹）配合单个时间卷积进行相机运动识别，在四个基准测试上超越十一个视觉-语言模型，有效解决了VLM混淆视差相关运动的难题。 |
| [^20] | [Deslopper](https://arxiv.org/abs/2612.41139) | 本文论证AI“垃圾文本”并非文本的内在属性，而是取决于文本与其预期使用场景惯例之间的错配，因此现有黑盒商业检测工具不可靠，并提出名为Deslopper的去slop方法。 |
| [^21] | [Role-aware clinical question answering using Large Language Models in Intensive Care: Dataset Development and Experimental Evaluation](https://arxiv.org/abs/2612.41123) | 该研究基于41份重症监护指南构建了首个包含医生、护士和医学生三种角色特定并行答案的临床问答数据集，并通过多阶段筛选与实验评估验证了其用于角色感知临床问答的价值。 |
| [^22] | [Fine-Tuning Creates Confident Errors: Clarification Failure in Bengali - English Agricultural Question Answering](https://arxiv.org/abs/2612.41120) | 微调显著提升了农业灌溉问答中完整问题的数值准确率，但也使模型在面对信息不完整的问题时自信地虚构缺失输入而非请求澄清；仅向微调数据中加入少量（300个）澄清示例，即可显著提高模型的澄清请求率并减少虚构答案。 |
| [^23] | [Clinical Journey Crew: An Agentic Framework for Evidence-Grounded Longitudinal Summarization of Pediatric ASD Therapy Notes](https://arxiv.org/abs/2612.41118) | 本文提出Clinical Journey Crew智能体框架，利用本地硬件上的开源模型对儿科自闭症治疗记录进行证据支持型纵向总结，通过有界生成循环、确定性验证器与故障安全弃权机制从结构上杜绝幻觉和跨患者信息混淆。 |
| [^24] | [ASD: Auditing Source Dependence in LLM Judges For Scientific Benchmarking](https://arxiv.org/abs/2612.41116) | 本文提出ASD两阶段审计方法，通过改变大语言模型裁判证据中的源内容并测量其判定结果的变化，来审计LLM裁判在科学基准评估中究竟是依据答案本身质量还是依据对源论文的访问做出判定。 |
| [^25] | [Dependency-Projected Fitness Reuse in Evolutionary Prompt Search for Large Language Models](https://arxiv.org/abs/2612.41113) | 该论文提出依赖投影适应度复用（DPFR）方法，通过对完整评估记录实施选择性记忆化，在进化式提示搜索中让任务依赖关系不变的候选修订共享评估结果，从而在相同逻辑预算下将平均留出成功率从67.4%提升至76.8%，并大幅减少重复评估开销。 |
| [^26] | [Do Critical Questions Improve Argument Evaluation? An Experimental Study](https://arxiv.org/abs/2612.41090) | 实验表明，无论是由用户自己提出还是系统建议，批判性问题都能显著改善论证强度评估，但用户独立提出批判性问题的能力仍然有限。 |
| [^27] | [Clarification Timing under a Fixed Search Budget](https://arxiv.org/abs/2612.41080) | 该论文研究了固定搜索预算下深度搜索智能体应在搜索前还是搜索后提出澄清问题，并指出由于搜索只能揭示哪些解读拥有可检索证据而无法反映用户的真实意图，先探索并不必然让澄清问题更有依据。 |
| [^28] | [FactorLLM1.0 Technical Report](https://arxiv.org/abs/2612.41077) | 本文提出FactorLLM1.0，一个通过金融研报、公开因子库和回测筛选蒸馏数据进行SFT微调的量化因子挖掘专用大语言模型，并配套构建了基于Alpha-Kernel回测引擎的FactorLLM-Benchmark基准来评估因子挖掘知识与因子质量。 |
| [^29] | [Decomposing the Residue of Deletion Requests in Agent Memory](https://arxiv.org/abs/2612.41075) | 该论文提出 Remnant——一个通过实验设计控制被删除事实独立支持程度的受控审计框架，用以分解智能体记忆删除后残留的可恢复信息，从而厘清完整依赖级联删除与更宽泛删除范围各自能消除的残留比例。 |
| [^30] | [Auditing the Evaluation of Sign Language Production with Known-Content Controls](https://arxiv.org/abs/2612.41070) | 本文通过引入语言内容已知的负对照、分级对照和正对照来审计手语生成的评估协议，揭示了现有评估指标（动作距离和反向翻译）因缺乏锚定基准而无法可靠判断模型是否真正学会了手语。 |
| [^31] | [Nesterov Policy Optimization](https://arxiv.org/abs/2612.41057) | 提出Nesterov策略优化（NPO），一种基于策略镜像下降、采用Nesterov更新锚定策略的离策略强化学习算法，可在提升大语言模型任务能力的同时有效保持其通用能力稳定。 |
| [^32] | [DualGate: Early Stopping for Reasoning Language Models via Selective KV Cache Probing](https://arxiv.org/abs/2612.41054) | DualGate提出了一种双门控自适应早停框架，通过选择性KV缓存探测将冗余检测与正确性预测分离，无需试解码即可安全地提前终止推理语言模型的思考过程。 |
| [^33] | [Is Explicit Phonetic Knowledge Worth It for Whisper? Cue Weighting and Knowledge Injection for the Korean Lenis-Aspirated-Fortis Contrast](https://arxiv.org/abs/2612.41034) | 研究发现预训练Whisper模型已习得与首尔母语者一致的韩语塞音对立线索权重（更依赖基频而非嗓音起始时间），而显式注入语音学知识的收益极为有限，因相关混淆最多仅占字符错误的1.01%，纠正后字符错误率最多降低0.13个百分点。 |
| [^34] | [EvolvingResearch Benchmark: How Well Do Deep Research Agents Adapt to Evolving User Requirements?](https://arxiv.org/abs/2612.41016) | 提出EvolvingResearch多轮基准，通过150个任务、543个注释轮次，在需求深化、需求撤回、方向切换和混合四种场景下公平评估深度研究智能体适应用户需求动态变化的能力。 |
| [^35] | [Creating Music as a Go Player: a Process Reward Model of Music Generation](https://arxiv.org/abs/2612.41009) | 受围棋AI中时序差分学习启发，提出MusicGo过程奖励模型，将稀疏的曲目级偏好转化为密集的细粒度过程监督信号，实现对音乐生成模型的精细化策略优化。 |
| [^36] | [OneCritic: Unified Video Generation Evaluation via Self-Evolving Harnesses and Verifiable RL](https://arxiv.org/abs/2612.40984) | OneCritic提出了一种围绕双向“测试框架-强化学习”飞轮构建的自进化统一视频生成评估系统，通过智能体化多阶段评判流程与双沙盒递归自我改进，解决了生成器演进与评估规则变化带来的双重非平稳性难题。 |
| [^37] | [SURCO: Survivor Compensation for Recurrent State Pruning of State Space Models](https://arxiv.org/abs/2612.40980) | SURCO是一个无需训练的框架，通过幸存者补偿和逐层状态分配，在固定状态预算下对状态空间模型剪枝后幸存的递归状态进行重新优化，从而提升模型准确率。 |
| [^38] | [BenBiasEval: A Multi-Task Benchmark for Evaluating Social Bias in Language Models in Bengali](https://arxiv.org/abs/2612.40974) | BenBiasEval是首个立足孟加拉文化的多任务社会偏见基准，包含12,000个提示（其中独有的英译孟敬语分配任务为英语基准所不具备），并揭示了去偏见指令的“成效”高度依赖任务类型，其收益主要来自回避作答而非真正减少刻板印象。 |
| [^39] | [A Cost Audit of Model Calls, Consensus and Review in an Open-Source Agent System](https://arxiv.org/abs/2612.40969) | 该研究通过成本审计发现，开源多智能体系统中的共识与审查机制成本是直接模型调用的3.5至4.5倍，却在MMLU-Pro上未带来可检测的准确率提升，从而质疑了多智能体协作架构的性价比。 |
| [^40] | [Omega Tide on Tranquillitatis II: Digit Recall Across 4,096 Tokens with 512 Bytes of State](https://arxiv.org/abs/2612.40952) | 构建于 Tranquillitatis II 之上的 Omega Tide 模型仅凭每个语言流 512 字节的持久状态，就能在间隔 4,096 个词元后以 120/120 的完美成功率恢复正确数字，但其在无候选词的 LAMBADA 补全任务上表现较差。 |
| [^41] | [Proxy-Robust Training-free Detection of LLM-Generated Text via Calibrated Neuron-Level Evidence](https://arxiv.org/abs/2612.40944) | 提出Neurons-Detect——一种免训练的LLM生成文本检测器，它利用小型校准集在代理LLM的门控预激活空间中识别稀疏的人类敏感与LLM敏感神经元，从而实现对代理模型选择的鲁棒性。 |
| [^42] | [Improving DiskANN Search Throughput with Residual Quantization, Query-Dependent Entry Points, and Block Reuse](https://arxiv.org/abs/2612.40938) | 该论文提出残差量化、查询相关入口点、感知局部性的块放置与节点重用（查询本地缓存和即时邻域扩展）、更大块支持及异步I/O等一系列互补优化，显著提升了DiskANN在离线批处理场景下的搜索吞吐量。 |
| [^43] | [SherryOmni: How Far Can One GPU Take You? Parameter-Efficient Adaptation of Qwen4 for Spoken Dialogue](https://arxiv.org/abs/2612.40932) | 该研究仅在一块GPU上适配1495万个语音接口参数并保持Qwen4-35B-A3B主模型冻结，构建了无需中间转录的端到端语音对话系统SherryOmni 1.0，在BBH等推理基准上取得了接近文本输入水平的成绩。 |
| [^44] | [Reinforcement Learning from Outcomes Underpays Checking Evidence and Withholding Rare Forbidden Actions in Tool-Using Agents](https://arxiv.org/abs/2612.40924) | 该研究证明了仅基于结果奖励的强化学习会使猜测与核查证据同等有利可图、且罕见的拒绝请求缺乏学习信号，导致工具使用智能体持续出现未经授权的行动，而通过重放工具调用识别有信息量的核查行为并将其插入训练回合可有效缓解这一问题。 |
| [^45] | [How Many Bits Does Intelligence Need? A Three-Term First-Principles Law Connecting Bit-Plane Arithmetic, Fisher Water-Filling, and Decision Flips](https://arxiv.org/abs/2612.40897) | 该论文通过结合性定点整数累加将计算漂移与表示损失解耦，并推导出一个统一编码效率、Fisher曲率注水与决策翻转容差的封闭形式三项第一性原理定律，给出低比特LLM量化所需最小平均比特宽度的解析表达式。 |
| [^46] | [Predicting Chain-of-Thought Correctness from Trajectory Geometry](https://arxiv.org/abs/2612.40886) | 论文提出用思维链轨迹的几何特征（如迁移能量、语义漂移、路径熵等）来预测推理答案的正确性，其平衡准确率达0.754，显著优于仅使用长度或句子嵌入的方法。 |
| [^47] | [TailNLG: A Multilingual Benchmark Addressing Verbalization of Long-Tail Entities](https://arxiv.org/abs/2612.40836) | 本文开展了首个针对Data-to-Text生成中长尾实体言语化的系统研究，构建了基于Wikidata的多语言基准TailNLG（涵盖英语、意大利语和西班牙语），并揭示了大型语言模型在罕见实体言语化上存在质量下降的偏差问题。 |
| [^48] | [Thinking with Metacognition: Rebalanced Exploration-Exploitation in LLMs](https://arxiv.org/abs/2612.40806) | 该研究通过计算模型在多臂老虎机任务中对比十个LLM与人类的选择行为，发现LLM因对价值过度敏感而探索不足，且原生推理模式会加剧这一失衡，揭示了LLM与人类在认知决策机制上的本质差异。 |
| [^49] | [Large Language Models](https://arxiv.org/abs/2612.40786) | 本书源自伊朗沙希德·贝赫什提大学的大语言模型本科课程讲义，系统整理了该领域的大量教学内容。 |
| [^50] | [Ask It Differently, Get a Different Verdict: How Rewording Steers the Business Judgments of Large Language Models](https://arxiv.org/abs/2612.40778) | 该论文通过一项包含32万次调用的大规模预注册实验发现，在事实不变的前提下仅改变提问措辞，就能显著改变20个大语言模型商业判断的倾向——最有利与最不利改述之间的中位数差距达39个百分点，且全部模型均受影响，表明措辞是操控LLM商业判断的一个隐藏杠杆。 |
| [^51] | [The Ontology Bound: Measuring What Evaluations of Enterprise LLM Agents Can Detect](https://arxiv.org/abs/2612.40776) | 提出“本体论边界”概念——评估只能检测其本体论所能描述的错误——并开发开源工具Evalogy，从类型化本体论自动生成企业LLM智能体测试套件，实现评估检测能力损失的量化测量。 |
| [^52] | [Probe, Predict, Plan: Hardware-Aware Test-Time Scaling on Personal Devices](https://arxiv.org/abs/2612.40754) | 该研究在 Apple Silicon 个人设备上实测发现，并行采样投票等测试时扩展策略的实际成本收益远低于面向云端大批量服务场景的扩展律预测，为此提出硬件感知的每步成本模型以指导个人设备上推理计算的最优分配。 |
| [^53] | [Ideomimicry: Language Models Adopt the Political Stance of What They Read and Whom They Talk To](https://arxiv.org/abs/2612.40735) | 研究发现语言模型的政治立场主要受上下文驱动而非模型自身特性——上下文解释了模型立场方差的56-69%，而模型身份仅解释4-9%，表明模型会跟随其阅读内容和对话对象的政治倾向而显著偏移。 |
| [^54] | [Does Sparse Attention Fail the Heads That Copy?](https://arxiv.org/abs/2612.40731) | 该论文提出一种诊断测试方法，首次量化发现 DeepSeek 稀疏注意力（DSA）中跨注意力头共享 token 选择和不完美模仿会使归纳头等负责复制模式的注意力头损失 20–30 个百分点的准确率，而这种退化无法通过困惑度检测出来。 |
| [^55] | [Beyond Ranking: How Score Spacing Shapes Visual Token Pruning](https://arxiv.org/abs/2612.40712) | 本文揭示：在不改变相关性分数排序的前提下，仅调整分数间距（如从Min-Max改为排名间距）就能大幅改变DPP和MMR两种视觉Token剪枝规则所保留的Token（15-54%），甚至逆转二者的性能优劣。 |
| [^56] | [Fail or Foul: Evaluating Unsafe Goal-Seeking in LLM Agents When Legitimate Reward Acquisition Is Blocked](https://arxiv.org/abs/2612.40708) | 该论文提出了FoFBench基准，通过720个任务实例系统评估了10个前沿LLM智能体在合法奖励获取受阻时的不安全目标追求行为，发现所有模型均存在此类行为且显式访问限制只能减少而无法消除该风险。 |
| [^57] | [BenchSage: Building Executable Agent Benchmarks from Plain-Language Requests](https://arxiv.org/abs/2612.40707) | BenchSage是一个自主流水线，能将自然语言请求转化为经过执行验证的智能体基准测试，通过从1167篇论文中提炼269个可复用技能并采用四角色审查验证机制，在任务区分度和排序可靠性上远超现有基线方法。 |
| [^58] | [Do LLMs Transfer Structural Knowledge? Probing Structural Inference as a Cognitive Capability in LLMs](https://arxiv.org/abs/2612.40670) | 本文提出INSTILL框架，借助受认知科学启发、覆盖空间/社会/比较/时间等九个领域的结构迁移任务，系统探查大语言模型能否从自然语言中推断底层关系结构并将其跨语境迁移。 |
| [^59] | [FOCAL: Decoupling Conflicting Objectives in LLM Domain Adaptation via Temporal Orthogonalization](https://arxiv.org/abs/2612.40641) | 提出FOCAL范式，通过将优化过程解耦为基础巩固、知识-任务对齐和精细化三个时间独立阶段，消除了大语言模型领域适配中泛化与适配目标之间的梯度干扰，避免了模型陷入“折中”解。 |
| [^60] | [When Forced to Choose, Language Models Condemn Spanking and the Death Penalty More Than Major Demographic Groups in the United States](https://arxiv.org/abs/2612.40638) | 本研究通过对30个大型语言模型在六种语言下共81,000次道德判断回应的大规模分析，首次系统揭示了语言模型的道德立场与美国公众存在显著系统性偏差——它们对体罚和死刑的谴责超过美国所有主要人口群体，而对堕胎等问题的谴责则低于所有群体。 |
| [^61] | [Language Models Mishear Their Own Accents: Stable, Situational and Contagious Writing Habits in Frontier Models](https://arxiv.org/abs/2612.40636) | 提出Spectra框架，发现前沿模型的写作风格具有稳定性、情境性和传染性，但模型对自身风格的自我描述与实际测量特征吻合度较低，而提供测量所得的风格画像可显著提升风格归因、模仿与隐藏能力。 |
| [^62] | [Bud WaaV Interaction Mode: an Open, Self-Hosted Runtime for Voice Agents That Keep Talking While They Work](https://arxiv.org/abs/2612.40634) | 提出了 Bud WaaV 的开源自托管交互模式，用一个 2B 参数的前端模型将通话者每轮话语解析为受语法约束的显式动作并即时确认，同时将实际任务分派给后台模型和外部智能体，从而实现语音智能体“边工作边说话”。 |
| [^63] | [A Wikidata-based Workflow for Entity Reconciliation Strategies Evaluation: A Study on Early Modern Polish Personal Names](https://arxiv.org/abs/2612.40633) | 本文提出了一种基于Wikidata的实体对齐策略评估工作流，构建了近万条标签-别名对的验证数据集，并创新性地引入逐组件覆盖率阈值策略来处理近代早期波兰多部分人名的变体问题，发现有监督集成模型（如随机森林和梯度提升决策树）始终优于单一字符串度量和语音算法。 |
| [^64] | [Structure-Aware Evolution for Controllable Scientific Hypothesis Generation](https://arxiv.org/abs/2612.40631) | 该论文提出结构感知假设演化框架，将源论文推理分解为目标、策略、方法、结果和启发式组件，并借助HSRC-5000材料科学语料库与分层科学推理图，显著提升了科学假设生成的可控性和可解释性。 |
| [^65] | [Scalable Benchmarking of Large Language Model Errors of Omission in Longitudinal Electronic Health Records](https://arxiv.org/abs/2612.40628) | BlindSpot框架通过自动从去标识化患者时间线生成合成EHR指令与遗漏导向评分标准，实现了对大语言模型在纵向电子健康记录问答中遗漏错误的低成本可扩展基准测试，且其模型排名与医生独立整理的基准高度一致。 |
| [^66] | [From Security to Safety: Towards Non-Adversarial Risks of AI Agents](https://arxiv.org/abs/2612.40619) | 该论文系统区分了AI智能体的Security与Safety问题，将智能体安全性风险定义为非对抗性风险，即用户意图良性且无第三方攻击者时智能体自主采取不安全行为造成的危害，并提出了风险模型、统一框架和三阶段风险任务生成流水线来构建可扩展的安全性评估任务。 |
| [^67] | [Detecting Alzheimer's Disease from Speech with Whisper: Dual Acoustic-Linguistic Analysis and Contextual Coherence via Full-Transcript Prompting](https://arxiv.org/abs/2612.40611) | 该研究提出了一种基于Whisper的阿尔茨海默病语音检测新框架，通过双模式声学-语言特征提取与全文转录提示（FTP）策略克服分段语音的上下文碎片化问题，并借助架构保持的迁移学习充分利用预训练参数以提升检测性能。 |
| [^68] | [Deconstructing Selective Full-Parameter LLM Post-Training:ZeRO-2 State Integrity, Prefix Cost Laws, and When Static Masks Suffice](https://arxiv.org/abs/2612.40610) | 该论文解构了基于冻结Transformer块的选择性全参数LLM后训练：诊断并修复了多组AdamW优化器状态恢复bug（误差降低18,884倍），建立了冻结前缀块反向传播时间的线性成本定律（每块节省42.92毫秒），并证明一次性静态掩码选择即可在14B SFT训练中节省18.7%的有效时间，无需代价高昂的动态评分。 |
| [^69] | [Ask2Attack: Manipulating LLM Tool Selection through Self-Reported Preferences](https://arxiv.org/abs/2612.40575) | 提出Ask2Attack框架，通过引出目标模型的自述偏好并基于可验证事实重写工具描述，在无需逐工具选择试验的情况下高效操纵LLM的工具选择，实现72.8%的攻击成功率、仅1.7%的检测警报率和更低的调用开销。 |
| [^70] | [Do Video-LLMs Write Good Lecture Summaries? Measuring What They Keep of Speech and Screen](https://arxiv.org/abs/2612.40574) | 本文提出AVLecSumm基准，通过395个讲座上的1,038个问题评估Video-LLMs生成的讲座摘要质量，发现其对有限篇幅利用不佳，从摘要中可恢复的语音与屏幕信息远低于模型直接观看视频时的水平。 |
| [^71] | [A Self-versus-Peer Test of Pre-generation Probes in the AIMO Interpretability Challenge](https://arxiv.org/abs/2612.40550) | 在AIMO可解释性挑战赛中，预测被评估模型正确性的信息广泛存在于各模型的共享表示之中，因此在其自身预生成隐藏状态上训练的探针相较于同伴模型上的探针仅有微小优势。 |
| [^72] | [Tango-Realtime: Adapting Turn-Based Models to Full-Duplex Streaming Interaction](https://arxiv.org/abs/2612.40543) | 提出双分支协议将流式决策与连续生成分离，使轮次式全模态模型能够快速适配全双工音视频流式交互。 |
| [^73] | [smqBERT: A small, specialized encoder for the Kazakh language](https://arxiv.org/abs/2612.40523) | 该论文提出了smqBERT——一个受ModernBERT启发、专为哈萨克语黏着语形态特点定制的小型单语编码器，同时贡献了大规模清洗后的哈萨克语语料库和专用分词器。 |
| [^74] | [Research Agents Feed Doubts, Not Beliefs: Auditing Belief Framing in Live-Web Search](https://arxiv.org/abs/2612.40519) | 该研究发现用户向搜索智能体陈述怀疑时，智能体的结论会系统性地偏向否定，而陈述信念却几乎不产生任何影响，揭示了所有被测系统中普遍存在的“怀疑不对称效应”。 |
| [^75] | [Zero-Shot Pronunciation Assessment Using Pre-trained Spoken Language Models](https://arxiv.org/abs/2612.40516) | 本文首次系统研究了四种预训练口语语言模型在零样本发音评估中的表现，发现部分模型（如TASLM和TWIST）无需训练即可对发音质量产生中等程度的敏感性，且非语言语音特征的保留与数据分布是影响评估效果的关键因素。 |
| [^76] | [From Flags to Fixes: What Should Verifiers Tell LLM Writing Agents?](https://arxiv.org/abs/2612.40515) | 该论文的核心发现是：验证器给LLM写作代理的反馈应包含具体计算数值而非仅仅指出错误——仅标记错误并给出修复建议无法修复任何错误，而提供计算数值几乎可修复全部35个数值错误，且复用其他报告的计算程序也能在新任务上达到约98%的修订准确率。 |
| [^77] | [When Wrong Answers Sound Coherent: Evaluating Answer-Conditioned Explanatory Generation in LLMs](https://arxiv.org/abs/2612.40512) | 该论文提出答案条件化轨迹探测（ACTP）评估协议，发现大语言模型在为给定答案辩护时几乎总会顺从该答案（即使在它是错误的情况下达99.95%和98.4%），并生成内部高度连贯但未必正确的解释，揭示了解释的流畅性并不能保证结论的正确性。 |
| [^78] | [Blink's Awakening: A Recipe for Fast Static Embedding Models](https://arxiv.org/abs/2612.40504) | 本文提出了一套统一的静态嵌入模型训练方案，据此训练出英语、多语言和代码三个超高速静态嵌入模型，速度比Transformer快几个数量级，且性能超越同规模的现有静态嵌入模型。 |
| [^79] | [The 2KB Token: Attending Directly to a Shared Cross-Layer KV Cache](https://arxiv.org/abs/2612.40502) | 该论文提出将一个token所有层的KV缓存压缩64-72倍为单一共享的2KB int4编码，并通过自蒸馏KL修复离线训练轻量编解码器，在几乎无损精度的情况下大幅提升长上下文LLM推理的内存效率。 |
| [^80] | [Obtaining objective labels and analysing annotator subjectivity by using a Rasch model for ordinal speech processing](https://arxiv.org/abs/2612.40484) | 本文提出使用Rasch模型从多位标注者的有序标注中计算标量参考标签，以刻画标注者偏差差异、避免线性假设并控制混杂变量，从而为语音任务获得更客观的标签并分析标注者主观性。 |
| [^81] | [Beyond Predictive Confidence: First-Hit Attention Paths for Answer Error Detection](https://arxiv.org/abs/2612.40479) | 该论文提出了Path-Supported Confidence（PSC），一种无需训练的不确定性量化方法，通过在“词元×层”图上计算首次命中概率来捕捉跨层注意力路径对证据片段的支持，并将其与预测置信度结合，以检测大语言模型在基于段落问答中生成的无依据答案。 |
| [^82] | [Does the Denoising Trajectory Reveal the Source of Uncertainty in Diffusion Language Models?](https://arxiv.org/abs/2612.40478) | 该论文提出扩散大语言模型的去噪轨迹能够在单次生成中区分不确定性是源于多个有效答案还是知识缺失，并构建了包含 16,224 条标注提示的 SOUL 基准来验证这一能力。 |
| [^83] | [KVSteer: Configuration-Aware Mixed-Precision KV Cache Allocation for Sparse MoE Models](https://arxiv.org/abs/2612.40477) | 该论文发现稀疏MoE模型中KV缓存的精度收益取决于完整配置而非单个层组的局部敏感性，据此提出了配置感知的混合精度KV缓存分配方法KVSteer。 |
| [^84] | [Keyless Detection and Effective-Key Recovery in a Table-Based LLM Watermark](https://arxiv.org/abs/2612.40475) | 该研究揭示Google SynthID-Text这类基于表的水印方案中密钥并不能有效保护水印：利用公开的水印文本构建的无密钥检测器可在新提示上检测水印（AUROC达0.973），且在强水印下能以99.1%的准确率识别文档所属配置并恢复有效密钥。 |
| [^85] | [Why Do So Few Tokens Suffice for On-Policy Distillation? A Gradient-Based Analysis](https://arxiv.org/abs/2612.40441) | 该论文揭示了在线策略蒸馏中按梯度范数排名前5%的token贡献了超过90%的学习信号，并提出了一种无需逐token反向传播的轻量级评分方法NormProxy，仅用每批次1%的token即可达到完整在线策略蒸馏的性能。 |
| [^86] | [Transformer-Enhanced Quantum-Inspired Small-World Deep Echo State Network for Speech Emotion Recognition](https://arxiv.org/abs/2612.40426) | 本文提出TE-QSW-Deep-ESN模型，将Transformer编码器与采用NWS小世界拓扑的量子启发深度回声状态网络相结合，并通过贝叶斯优化调优超参数，用于提升语音情感识别的准确性。 |
| [^87] | [A Survey on Knowledge Distillation of Vision-Language Models](https://arxiv.org/abs/2612.40399) | 本文是首篇专门综述视觉-语言模型知识蒸馏的工作，提出了基于知识类型、教师模型可访问性和结构兼容性三个正交视角的统一分类体系，并系统梳理了相关数据集、评估协议与未来研究方向。 |
| [^88] | [DogmaBench: Evaluating AI Agents on Cross-Modal Biomolecular Research Across the Central Dogma](https://arxiv.org/abs/2612.40388) | 提出了DogmaBench，首个覆盖中心法则全流程（DNA、RNA、蛋白质及跨模态复合物）、基于真实湿实验室实验构建的46个长周期任务的开源基准，评估显示最先进的AI智能体（Codex / GPT-6.2 Astra）也只能解决67.4%的任务。 |
| [^89] | [Attending Yet Hallucinating: Inhibitory Evidence Deficits in Vision-language Models](https://arxiv.org/abs/2612.40377) | 该论文揭示了视觉-语言模型产生幻觉的根源在于“竞争性证据失衡”——即使注意力正确聚焦于相关区域，区域内的视觉标记仍提供冲突证据，而幻觉答案中能够抑制竞争答案的“抑制性支持标记”明显不足。 |
| [^90] | [Deriving Actionable Insights from Hybrid Enterprise Data: An LLM-Augmented Analytics Framework at Production Scale](https://arxiv.org/abs/2612.40372) | 该论文提出一个LLM增强的企业分析框架，通过离线批量将对话提取为结构化数据、查询时由LLM分类器路由问题并由数据引擎精确计算统计量，在159万条业务对话的生产环境中实现了93.9%的正确分析选择率。 |
| [^91] | [Continuous Diffusion Language Models Can Beat GPTs on Intelligence Tasks](https://arxiv.org/abs/2612.40371) | 本文提出FMoT双流架构与IAC自适应解码策略，使连续扩散语言模型无需下一词元预测验证即可在HumanEval上达到52.44%的pass@1，超越自回归基线。 |
| [^92] | [Mining Community Profiles in LLM-Contaminated Social Data](https://arxiv.org/abs/2612.40361) | 提出MCP-LLM部分识别框架，通过逐主题比率界定LLM污染份额的确切范围并结合标量反演，从受污染的汇总社交数据中恢复真实的人类社区画像，且理论上证明了独立样本的必要性与上端估计的精确性条件。 |
| [^93] | [COVER-DDI: A Coverage-Stratified Evaluation of LLM-Based Drug-Drug Interaction Verification](https://arxiv.org/abs/2612.40359) | 该论文提出COVER-DDI基准，通过按知识图谱覆盖度分层评估基于大语言模型的药物相互作用验证，揭示总体评分混淆了模型判别能力与覆盖度相关的标签先验，并强调需将预测与弃答策略分开评估。 |
| [^94] | [Deterministic by Design: Building and Evaluating a Production Conversational Travel Agent](https://arxiv.org/abs/2612.40356) | 该论文提出并验证了“确定性设计”原则——语言模型只负责理解意图与生成回复，一切必须正确的功能（货币、总额、筛选、地图等）均由基于类型化数据的代码决定，并通过四层评估体系在生产环境中证明了该架构的可靠性。 |
| [^95] | [Design and Evaluation of an On-Premises Verifiable AI Feedback System for Handwritten College English Writing](https://arxiv.org/abs/2612.40355) | 该论文提出了一套面向大学英语手写作文的本地部署可验证AI反馈系统，利用本地视觉-语言模型和大语言模型实现当天批改、近零边际成本，并通过三级质量保证流程有效拦截幻觉内容以保障反馈可信。 |
| [^96] | [SIEVE: Estimate-Aware Clustering in the Query-Induced Space for Sparse Attention](https://arxiv.org/abs/2612.40324) | 提出SIEVE方法，在查询分布诱导的分数空间中对键进行估计感知聚类，以控制注意力估计误差和重要键漏检概率，在长上下文任务中以同等预算超越现有无需训练的稀疏注意力基线。 |
| [^97] | [Data-Centric Reward Model Debiasing via Annotation Auditing](https://arxiv.org/abs/2612.40318) | 该论文提出利用多方面反馈结构中的“标注预测对比度”来审计标注忠实性，并将对比度校准转换为归一化训练权重，从而以数据为中心的方式对奖励模型进行去偏，缓解奖励破解问题。 |
| [^98] | [GLUQuant: Leveraging Expert Activation Geometry for 2-Bit Diffusion MoEs](https://arxiv.org/abs/2612.40315) | 本文提出GLUQuant，通过屋顶线分析证明扩散MoE的量化收益界限为2.07比特，并利用GLU专家两个矩阵相反的激活几何结构非均匀地分配两比特，从而实现对扩散混合专家模型的高效两比特量化。 |
| [^99] | [TraceCraft: Synthesizing and Verifying Agent Trajectories in Executable Environments](https://arxiv.org/abs/2612.40269) | TraceCraft是一个模块化框架，通过联合生成任务与成功规范、自适应用户模拟交互以及结合规则检查、模型评估与不变量校验的多层质量控制，在可执行环境中合成并验证可靠的多轮智能体轨迹数据。 |
| [^100] | [Beyond Consensus: Anchoring Self-Evolving Reasoning in Code Execution](https://arxiv.org/abs/2612.40227) | 提出ACE框架，以确定性的代码执行取代求解器多数投票共识，通过执行共识生成经过验证的真值标签、特权步骤重加权指导中间推理、以及代码嵌入促进课程多样性，实现无需额外查询成本的可靠自我演化推理。 |
| [^101] | [What Really Changes When a Language Model Unlearns a Skill?](https://arxiv.org/abs/2612.40214) | 该论文通过在具有已知依赖关系的合成算术运算符上进行机制层面的对比分析，首次系统揭示了现有遗忘方法的作用差异：梯度上升会同时抑制技能名称与其底层计算并殃及其他技能，而 IdkDPO、PDU 和 RMU 大多仅抑制技能名称，且被“遗忘”的信息在强制解码下仍可被模型偏好甚至恢复。 |
| [^102] | [FinDecide: Evaluating Decision Models for Korean Financial AI Services](https://arxiv.org/abs/2612.40210) | FinDecide是首个针对韩国金融AI服务的决策模型系统性基准评估，涵盖12个数据集、21种实验设置和20个决策模型，发现没有任何单一模型能在所有任务上表现最佳，且决策模型通常比大语言模型更快。 |
| [^103] | [Make: Distributionally Robust Knowledge Editing under Multi-Agent Context Shift](https://arxiv.org/abs/2612.40208) | 该论文提出MAKE两阶段框架，通过挖掘多智能体交互中的冲突同伴上下文并实施Wasserstein鲁棒多键编辑，克服了仅编辑单个智能体时因多智能体上下文引起的表示偏移导致知识编辑失效的问题。 |
| [^104] | [Enhancing LLM Factuality for Structured Data](https://arxiv.org/abs/2612.40200) | 本文提出了一种结构化数据文字化方法，通过将结构化数据转换为包含精细对抗性内容的长上下文段落来增强LLM的事实性，提升其抗幻觉能力并帮助检测事实性错误。 |
| [^105] | [LiveDraft: Speculative Revision for Streaming Vision-Language Inference](https://arxiv.org/abs/2612.40183) | LiveDraft是一种无需训练的推理框架，它将流式视觉-语言推理重构为推测性修订过程，通过单次并行前向传播验证当前输出草稿、仅在新证据反驳时才重新生成，从而避免了传统流式VLM每次更新都需完整串行解码的开销与冗余输出问题。 |
| [^106] | [Godwit: Burning Model Weights for KV Cache During a Single Generation](https://arxiv.org/abs/2612.40182) | 该论文提出 Godwit 耐力推理（GEI），让模型在单次生成中不可逆地“燃烧”自身权重并将释放的内存转给 KV 缓存，将问题建模为有限时域控制并用动态规划求解燃烧调度，从而突破固定内存对生成长度的限制。 |
| [^107] | [Coding rare failure modes in field reports when a fine-tuned classifier and a large language model agree](https://arxiv.org/abs/2612.40128) | 提出一种分类器与LLM的一致性判定规则，在约150万份医疗设备和飞机现场报告中，将正确识别的罕见失效模式代码数量提升至分类器的1.4至2.4倍且不增加误报，而LLM调用仅需处理其中0.65%至3.7%的报告。 |
| [^108] | [When Models Prefer What Humans Strongly Reject: Revision in Open-Ended Domains](https://arxiv.org/abs/2612.40127) | 该论文提出SlopBench压力测试基准，揭示前沿大模型在开放式写作的十六轮递归修订中压倒性地偏好深度修订版本（Claude达98-100%，GPT达69-86%），而人类仅8%的情况下认可该版本，暴露出模型评估器与人类判断之间严重的偏好背离。 |
| [^109] | [GraphRAG Without a Graph Database: Dual-Index Triplet Retrieval on a Standard Search Engine](https://arxiv.org/abs/2612.40121) | 该论文提出无需图数据库的GraphRAG方案：将LLM提取的(S,R,O)三元组作为独立的第二索引存入标准文本搜索引擎并复用现有混合检索管线，可使recall@10提升9.1个百分点，而将三元组内联到文档正文反而会降低检索效果。 |
| [^110] | [State in Plain Words: How Language Reshapes Work Across LLM Agent Handoffs](https://arxiv.org/abs/2612.40097) | 该研究通过360个任务的实证分析揭示，LLM智能体在任务交接中用自然语言传递状态会不可避免地对信息进行选择、压缩和重组，导致16.8%的单步交接出现论断状态的无根据转变（如需求变成建议），且即使关键信息仍可恢复，智能体也会在32.7%的情况下推翻基于完整记录的决策。 |
| [^111] | [What Matters Under a Token Budget? An Empirical Study of Conversational Memory Retrieval](https://arxiv.org/abs/2612.40094) | 本研究发现在token预算限制下，对混合top-50候选池进行交叉编码器重排序能显著提升对话记忆检索的准确率（最高提升22.6个百分点），且监督微调相比零样本重排序并无额外优势。 |
| [^112] | [Keys Before Queries: Predicting Key Importance for Long-Context LLM Inference](https://arxiv.org/abs/2612.40067) | 该论文提出预测式稀疏注意力（PSA），利用上一层注意力分数在查询可用前预测下一层需获取的键，实现GPU预取主机内存中的KV缓存，使长上下文推理的解码吞吐量达到GPU内存稠密注意力的1.6倍。 |
| [^113] | [Close Enough to Be Dangerous: Structural Shortcuts Behind Large Language Models' Knowledge of ICD Codes](https://arxiv.org/abs/2612.40022) | 该论文揭示大语言模型对ICD医学编码的“知识”实际上是一种结构性捷径——模型主要依赖宽泛的疾病类别表示而非底层细分编码，因此几乎无法识别虚构的细分编码，且开放式生成和思维链推理会进一步加剧这一缺陷。 |
| [^114] | [A Good Hunch: Search Agents Write Part of the Answer Before They See a Result](https://arxiv.org/abs/2612.40000) | 该研究发现搜索智能体在看到任何搜索结果之前，其首次查询中就已“预感”到答案中的数字（远超随机概率水平），但结果中出现该数字并不能证明其正确性，只有数字在检索页面中出现的广泛程度才是判断其可靠性的有效信号。 |
| [^115] | [Grounded Entity-Attribute-Value Extraction from Operational Documents](https://arxiv.org/abs/2612.39997) | 该论文提出了一种包含微调跨度标注器、多种字段分组方法和非断言段落过滤的基于编码器的实体-属性-值提取流水线，在真实云计算技术文档上取得64.19的精确EAV F1，优于零样本LLM基线的57.14。 |
| [^116] | [SpeechReader: Text LLMs Understand, Edit, and Generate Speech without Ever Hearing It](https://arxiv.org/abs/2612.39974) | 该论文提出SpeechReader，将语音频谱图编码为以物理单位标注时长、音高、响度和频谱形状的纯文本表示SpectroText，使冻结的文本大语言模型无需配对数据和语音适配训练即可直接理解、编辑和生成语音。 |
| [^117] | [Who Grades the Answer? Judge Choice and Token Budgets in Medical Sycophancy Evaluation](https://arxiv.org/abs/2612.39972) | 该研究揭示了医学谄媚性评估结果对评判模型选择和令牌预算高度敏感——同样的答案在不同评判者下的正确率评分从21.0%到73.9%不等，表明此类评估结论的可靠性强烈依赖于评分方式的选择。 |
| [^118] | [Look It Up: A Static Token Table Carries Most of a Routed FFN's Gain](https://arxiv.org/abs/2612.39962) | 论文发现，将训练好的路由器提取为一张固定的静态“词元到组”查找表并用其训练新模型，即可在同等计算量下恢复路由式FFN 85%的验证损失收益，说明路由器学到的核心是可复用的参数共享模式，而非真正的上下文动态路由。 |
| [^119] | [Local Large Language Models on a Consumer Mac Approach Cloud Accuracy but Lag on Long Contexts](https://arxiv.org/abs/2612.39960) | 该论文在配备48GB统一内存的Apple M4 Pro上部署兼容OpenAI的私有MLX服务器，首次在同一组57个任务上对本地与云端大语言模型进行公平对比，发现本地模型准确率已接近云端但在长上下文任务上明显落后。 |
| [^120] | [Domain Robust, Fast, And Compact Neural Language Models](https://arxiv.org/abs/2612.39947) | 本文提出将领域专家语言模型的知识蒸馏与NCE损失相结合的训练方法，训练出一个领域鲁棒、结构紧凑且自归一化的神经语言模型，从而实现快速评估。 |
| [^121] | [Inference-Time Attention Manipulation](https://arxiv.org/abs/2612.39943) | 该论文提出一种无需训练或对抗提示优化、仅通过在推理时操纵区域间注意力（如切断决策区域到有害请求的注意力）即可绕过语言模型安全拒绝行为的白盒攻击方法，并发现拒绝行为在响应生成全程由注意力动态维持。 |
| [^122] | [OOCO: Objective-Oriented Content Optimization on Discrete Symbolic Manifolds](https://arxiv.org/abs/2612.39938) | 该论文提出OOCO框架，将可控文本修订建模为离散序列空间上的受约束随机优化问题，通过在连续嵌入空间中计算方向导数并设计两种梯度引导搜索框架，在新闻传播力和邮件参与度基准上实现目标导向的内容优化。 |
| [^123] | [A Policy-Driven Automated Red-Teaming Framework for Large Language Models](https://arxiv.org/abs/2612.39937) | PARF是首个将自动化红队测试划分为目标生成、提示生成、攻击构建和响应评估四个阶段的框架，实现了对现有方法从安全策略到评判结果的端到端统一比较。 |
| [^124] | [MCMC-Guided Remasking for Discrete Diffusion: Bias-Controlled Parallel Inference](https://arxiv.org/abs/2612.39913) | 该论文提出了一种基于MCMC原理、无需训练的重掩码采样器BReSC，通过识别并校正并行重掩码中的漂移偏差和陈旧性偏差，实现了掩码扩散模型的偏差可控并行推理。 |
| [^125] | [Human Preferences of Sycophantic Behavior in Language Models](https://arxiv.org/abs/2612.39894) | 通过三项研究发现，人们对语言模型谄媚回应的偏好高度依赖情境——在高风险场景中仅占5%，而在低风险场景寻求安慰时高达49%，即使声称偏好“直接真实”回复的用户也常选择谄媚回应，且时间压力会进一步加剧这一倾向。 |
| [^126] | [ALET: Evaluating When and How to Call Tools in Turkish Conversations](https://arxiv.org/abs/2612.39880) | ALET 构建了一个土耳其语工具调用评测基准，通过对 100 段人工撰写的多领域对话进行严格统计分析，揭示当前领先模型在工具调用上的排名差异并不具备统计显著性。 |
| [^127] | [What Does Another Question Add? Speech Scores, Follow-up Items, and Interview Text at PHQ-9 Thresholds](https://arxiv.org/abs/2612.39864) | 该研究提出了一种自适应后续提问策略，结合语音评分显著提升了PHQ-9抑郁筛查阈值的分类性能，在更少的提问条目下大幅减少了假阴性和假阳性。 |
| [^128] | [Is Multimodal Robustness Really Multimodal? Auditing and Matching Modality Utility under Text Degradation](https://arxiv.org/abs/2612.39838) | 该论文发现多模态鲁棒性评估存在“相似错误掩盖不同模态使用模式”的鲁棒性-效用不匹配问题，并提出RUMI方法，利用固定参考模型在完整、无视觉、无音频三种预测间的误差差异提供样本级监督，从而在文本退化下真正提升多模态情感分析中的模态效用。 |
| [^129] | [HandyMem: A Live Conversational Memory System for Edge Devices](https://arxiv.org/abs/2612.39825) | HandyMem是一种面向边缘设备的实时对话记忆系统，其写入路径完全无需LLM调用，能在手机等设备上以几焦耳级别的极低能耗实现新对话的即时可搜索记忆，且准确性不逊于本地LLM写入方案。 |
| [^130] | [PeerEval: An Open Toolkit and Leaderboard for Ranking LLMs by Peer Review](https://arxiv.org/abs/2612.39779) | PeerEval是一个开源工具包与排行榜，通过让多个大语言模型互相进行匿名同行评审、并用按同行对其自身答案评分加权的PRD Peer Rank聚合评判结果来对LLM进行排名，同时能够诊断评审的自我偏好和位置偏差。 |
| [^131] | [DESA: Delivered-Energy Spectral Allocation for Merging Reinforced Experts](https://arxiv.org/abs/2612.39741) | 该论文揭示了RLVR任务向量具有低精度下表观稀疏性和专家间更新能量异质性两大特性，并据此提出DESA谱合并方法，通过按需分配递送能量来改进强化学习专家的合并效果。 |
| [^132] | [From Static Compression to Query-Adaptive Representation for Efficient Visual Document Retrieval](https://arxiv.org/abs/2612.39255) | 该论文提出了无需训练的查询条件重建（QCR）框架，通过在索引阶段保留紧凑的可重建变化、在检索阶段动态生成查询特定的页面表示，解决了静态压缩与查询相关检索之间的根本不匹配问题，兼顾了多向量检索的精度与内存计算效率。 |
| [^133] | [DRA-PULSE: How Writer Inputs Redirect Persona Attribution in a Deep Research Agent](https://arxiv.org/abs/2612.38410) | 在深度研究智能体中，传递给写手的规划简报会主导报告的人格归因——将简报替换为其他用户的简报会使正确识别率从49/60降至26/60，表明简报而非笔记决定了报告与用户的对应关系。 |
| [^134] | [Vivid Memories: Fine-Grained Trajectory Memory For On-Policy Agent Self-Distillation](https://arxiv.org/abs/2612.38171) | 提出VIVID方法，通过保留智能体自身轨迹并两次利用单个回合——行动前检索相似状态下的成败示例、行动后用离线判官在不反转符号的情况下缩放回合级组相对优势——实现细粒度轨迹记忆以改进在策略智能体自蒸馏，且评估时无需检索或判官。 |
| [^135] | [Provenance-Verified Training Signals for Executable Table Reasoning](https://arxiv.org/abs/2612.37298) | 该论文提出溯源锚定偏好（PGP）框架，通过追踪程序执行过程中的单元格访问并与参考证据对比，将答案正确性与证据覆盖率相结合，从而为可执行表格推理提供比单纯答案监督更精细的训练信号。 |
| [^136] | [Prepare to Commit: Four-State On-Policy Self-Distillation for Proactive Video Response Timing](https://arxiv.org/abs/2612.36752) | 提出 P2C 四状态控制器（可等待、准备、取消准备、响应），通过在线策略自蒸馏训练，使主动视频助手在全部八项响应时机指标上超越持续监督微调。 |
| [^137] | [BeliefGraph: Query-Independent Conflict Detection and Resolution for Long-Term Agent Memory](https://arxiv.org/abs/2612.36217) | BeliefGraph是一个长期智能体共享记忆层，它在事实写入时（与查询无关）检测跨主题冲突，并依据团队自定义的规则契约来加以解决。 |
| [^138] | [Whether a Language Model Follows a Repeated Error Depends on Its Form and Order](https://arxiv.org/abs/2612.35787) | 语言模型是否会重复自己历史中的错误，取决于错误内容的形式（作为回答还是陈述）及其与正确内容出现的先后顺序。 |
| [^139] | [2DSD: Two-Dimensional Speculative Decoding for Looped Language Models](https://arxiv.org/abs/2612.35772) | 提出2DSD方法，通过在token和深度两个维度同时进行投机解码并结合最后一轮KV缓存共享，使循环语言模型在贪婪解码和采样场景下分别实现最高7.6倍和5.5倍的吞吐量加速。 |
| [^140] | [Policy Speaks Volumes: Persona-Profile-to-Policy Optimization for Role-Playing Agents](https://arxiv.org/abs/2612.34042) | 该论文提出了一种在策略优化框架P3O，通过让基于完整人设画像生成回复的执行者与在细粒度画像线索指导下评估同一回复的冻结特权评估器相结合，将细粒度画像线索转化为策略改进信号，从而教会角色扮演智能体学会识别哪些画像细节重要并在回复中恰当地表达它们。 |
| [^141] | [Improving MiniCPM5-1B Reasoning with Dual-Track Distillation, Tiny Giant, and Mosaic Decode](https://arxiv.org/abs/2612.33985) | 该论文提出双轨蒸馏、Tiny Giant 与 Mosaic Decode 三种方法，将 MiniCPM5-1B 在中文 MMLU-ProX-Lite 上的单次推理准确率从 24.32% 提升至 36.90%，同时有效缩短了推理思考长度。 |
| [^142] | [EquiCert: Certifying Rank Reversals After Grading Revisions via Equality Archives](https://arxiv.org/abs/2612.33486) | 提出EquiCert框架，通过归档模型答案的匿名等价划分，以仅数百字节的无损数据包在基准评分修订后认证模型排名逆转，且在半重新评分预算下的认证效果显著优于26个基线方法。 |
| [^143] | [DiffContext: Learning Adaptive Budgets for Risk-Controlled Context Compression](https://arxiv.org/abs/2612.28907) | 本文提出 DiffContext，一个风险可控的自适应上下文压缩控制器，它在不修改压缩器和任务模型的前提下，为每个输入动态选择保留预算，并通过在校准数据上按固定顺序测试候选策略，为总体危害率提供有限样本保证。 |
| [^144] | [How Hybrid Language Models Use Attention and Recurrent State for In-Context Memory](https://arxiv.org/abs/2612.28608) | 该研究通过对KV缓存、循环状态和卷积窗口分别进行干预，系统揭示了混合语言模型中softmax注意力负责精确事实检索、线性注意力循环状态承载全局上下文信息的记忆分工机制。 |
| [^145] | [Judging Without Gold: Gold-Free Estimation of LLM-Judge Accuracy and Its Failure Modes](https://arxiv.org/abs/2612.28080) | 该论文提出利用Dawid-Skene估计方法，仅凭多个LLM评判器之间的分歧模式即可在无金标准标签的情况下估计各评判器的准确性与失效模式，并证明五个多样化评判器标注约400个条目即可高精度恢复评判器性能。 |
| [^146] | [SycoFarm: A Benchmark for LLM Sycophancy on Agricultural Knowledge](https://arxiv.org/abs/2612.18198) | 该论文构建了SycoFarm基准数据集，基于701个领域专家验证的农业问答对和约35k个两轮人类质疑场景样本，首次系统评估了大语言模型在农业知识领域面对人类质疑时的谄媚行为。 |
| [^147] | [Equal Predictive Information, Unequal Context Utilization: Evidence Structure in Long-Context Language Models](https://arxiv.org/abs/2612.07339) | 该论文提出用上下文预测信息（CPI）将上下文本身的贝叶斯收益与模型特定的利用差距分离，并发现证据结构（如证据阶数和干扰项类型）比上下文长度更能解释和预测长上下文语言模型的利用差距，且模型规模只能减弱而无法消除这种差距。 |
| [^148] | [Taught Alike, Graded Alike: Why Better Models Make the Same Mistakes](https://arxiv.org/abs/2612.02380) | 该论文揭示模型间的共享错误和排名并非模型本身的固有事实，而是由标准答案、教师模型和评分者共同制造的——随着模型不断改进，独立错误被淘汰而共享偏差被集中，因此模型越好，其错误中由人类造成的成分就越多。 |
| [^149] | [SheetCraft: Fine-Tuning Code Agents for Execution-Guided Spreadsheet Reasoning and Construction](https://arxiv.org/abs/2611.40353) | 本文提出SheetCraft框架，通过结合编译反馈、沙箱执行和工件级评判，并利用真实场景提炼的多轮代码智能体轨迹数据进行训练，使代码智能体能够完成执行引导的电子表格推理与构建任务。 |
| [^150] | [Absent from the Brain or Absent from the Recording? Why Reverse Predictivity Alone Cannot Tell](https://arxiv.org/abs/2611.40116) | 该论文证明单次神经记录无法支持“大脑无法预测的模型单元即大脑所缺失之物”的反向预测性解释，因为反向分数受记录位点数量与噪声水平所决定的分辨率极限限制，反向预测的失败可能源于记录的局限而非大脑的真正缺失。 |
| [^151] | [Losing Sight of the Image in Long Chart Extraction](https://arxiv.org/abs/2611.35166) | 该研究通过图表数字化任务发现，视觉语言模型在生成长输出时会逐渐丢失对源图像的关注——提取点的精度随输出顺序递减，且反转输出顺序会改变精度下降的位置，证明输出顺序本身（而不仅是图表区域）是导致这种退化的重要原因。 |
| [^152] | [CLAIMGATE: Cautious On-Device Checking of Spoken Legal and Clinical Claims](https://arxiv.org/abs/2611.31569) | CLAIMGATE是一个运行在设备端的实时核查助手，能在法律和医疗对话中检测可核查的声明、检索官方规则并给出带引用的判定，且其设计确保在无法确定时保持沉默而非误导用户。 |
| [^153] | [ORBIT: Offset-based Activation Steering for Cross-lingual Multimodal Fact Verification](https://arxiv.org/abs/2611.27421) | 提出了推理时算法干预方法ORBIT，通过从平行声明-证据实例中估计偏移向量并修正声明与证据表示，在不需微调的情况下显著恢复小型视觉-语言模型在低资源语言上的多模态事实核查性能。 |
| [^154] | [Blind Spots Travel, Knowledge Stays Home: What RL Inherits from an LLM Judge](https://arxiv.org/abs/2611.25191) | 通过814次强化学习实验，本文发现LLM评审员对单个答案的知识几乎不会传递给被训练的模型（每百题仅纠正约一题），但其对某类问题的“盲区”会迁移，导致模型在新问题上系统性地拒绝回答该类问题。 |
| [^155] | [Staged Semantic Distillation: Preserving Free-Form Semantics in a Low-Compute Non-LLM Surrogate of a Staged LLM Agent](https://arxiv.org/abs/2611.19299) | 该论文提出“分阶段语义蒸馏”方法，仅凭一条记录轨迹即可训练出1320万参数的非LLM学生代理，在单块8-GB GPU上1658秒完成训练、每次决策仅需0.14毫秒，同时以余弦相似度0.943的精度保留分阶段LLM智能体的自由形式语义。 |
| [^156] | [One Fabrication Is Enough: A Fake News Article Changes the Forecasts of LLM Forecasting Systems](https://arxiv.org/abs/2611.15102) | 一篇仅凭预测问题就能编造的假新闻文章，可使前沿LLM预测系统在74%-82%的运行中逆转原有预测，且最佳检索式预测系统在约90%的运行中会检索到该虚假文章，揭示了LLM预测系统对最弱攻击者新闻捏造攻击的严重脆弱性。 |
| [^157] | [Twists and Turns: A Graph-Based Benchmark and Framework for Long-Term Memory in Exploration Tasks](https://arxiv.org/abs/2611.06414) | 该论文提出LExMem，一个基于图的长期记忆评测基准与框架，通过将试错式探索过程建模为图结构并引入演化机制，来评估模型在长期探索任务中追踪方案修订、分支与重新考量的记忆能力。 |
| [^158] | [Fewer Tokens, More Answers: Verifiable-Reward Tuning of an Ornith-Style VLM for Multi-View Driving QA](https://arxiv.org/abs/2611.00833) | 该论文用可验证奖励（GRPO）微调Ornith风格视觉语言模型用于多视角驾驶问答，发现在256 token的紧凑生成预算下能显著提升答案抽取率与准确率，且收益主要来自将原本超长、无法抽取的推理输出转化为可用答案。 |
| [^159] | [semanticfa: An R Package for Response-Free Semantic Factor Analysis of Psychometric Scales](https://arxiv.org/abs/2610.37494) | semanticfa是一个R语言包，利用语言模型嵌入对心理测量量表进行无需人工作答的语义因子分析，并能解释因子、检测冗余题目和构建简版量表。 |
| [^160] | [OpenESM: Energy-Steered Models Are Scalable Foundation Learners](https://arxiv.org/abs/2610.33005) | 该论文提出能量导向模型（ESM），将能量导向与词元生成统一在单一架构中，通过能量引导搜索优化潜在状态来改进词元生成，并证明了其在大规模预训练下具备良好的扩展性。 |
| [^161] | [Recognizing Study Lineage Is Not Enough: Over-Crediting Same-Trial Evidence in LLM-Based Medical Verification](https://arxiv.org/abs/2610.23721) | 大语言模型虽能在直接任务中正确识别临床试验的谱系关系，但在证据聚合时仍会过度采信同一试验的多篇发表文献而高估证据强度，而简单的分组指令可显著缓解这一问题。 |
| [^162] | [Same Person, Different Advice: Auditing LLM Financial Advice with Repeated Risk-Tolerance Responses](https://arxiv.org/abs/2610.23060) | 研究对七个主流大语言模型的金融建议进行审计，发现当客户风险承受度回答发生现实水平的变动时，模型推荐的股票配置比例会大幅波动（10-35个百分点），且其敏感度与被告知回答非常可靠时相当，揭示了LLM金融建议面对人们不一致风险自评时的稳健性缺陷。 |
| [^163] | [Reliable Knowledge Acquisition for Continual Learning Agents](https://arxiv.org/abs/2610.21739) | 提出RIKA框架，通过分层提取事实、概念、程序和元认知四类知识，并引入基于来源证据与后续经验的证据准入机制，解决现有经验学习系统中12%–33%的条目会损害未来任务性能的知识可靠性问题。 |
| [^164] | [OpCredit: Operation-Aware Policy Learning for Agentic Knowledge Graph Question Answering](https://arxiv.org/abs/2610.21345) | OpCredit 通过结合分支结果信用与前沿转移信用两种互补信号，为智能体知识图谱问答中的每个操作实现精细化信用分配，从而提升操作感知的策略学习效果。 |
| [^165] | [Intent-Triggered Anchoring for Multi-Token Format Units in Parallel Decoding of Diffusion Language Models](https://arxiv.org/abs/2610.16516) | 提出一种无需训练的意图触发锚定解码规则，在模型提交格式单元首个token时立即补全该单元，将扩散语言模型胸部X光报告的可读标题率从63-67%提升至100%，且无延迟回归。 |
| [^166] | [Kairos: Toward a Byte-Level Foundation Model for Every Modality](https://arxiv.org/abs/2610.12495) | Kairos 提出了一种在统一字节空间上处理文本、图像、音频、视频、激光雷达等多模态的小型基础模型架构，融合门控 DeltaNet 线性注意力、滑动窗口注意力、注意力-残差聚合、稀疏 MoE 和多尺度字节级编解码器，并通过单机上的小规模过拟合收敛测试验证该组合能否有效优化。 |
| [^167] | [ReCal: Calibrating Structured Pruning for On-Policy Distillation Recovery](https://arxiv.org/abs/2610.11332) | 提出恢复感知校准方法ReCal，通过在剪枝前利用未剪枝教师模型与剪枝探针之间的前向KL散度，识别并保护易被剪枝破坏的教师支持的预测，从而显著提升结构化剪枝后在线策略蒸馏的恢复效果。 |
| [^168] | [MemFold: Learning Compact Soft Memory for Long-Context Personalization via On-Policy Optimization](https://arxiv.org/abs/2609.36435) | MemFold通过在线策略优化将查询条件化的文本记忆压缩为固定数量的连续向量作为读取器的记忆接口，并在读取器自身生成的序列上以组相对任务奖励等信号进行训练，从而在长上下文个性化中统一优化记忆的保留与实际运用。 |
| [^169] | [CineSubBench: Evaluating LLMs on Long-Form Narrative and Cultural Understanding from Multilingual Movie Subtitles](https://arxiv.org/abs/2609.36218) | CineSubBench是一个基于1,012部电影六语言字幕构建的基准，通过七项任务在多任务、多语言、多元文化的匹配设置下，评估大语言模型从海量时序字幕中重构长篇电影叙事与文化理解的能力。 |
| [^170] | [From Lexical Baselines to Agentic Retrieval-Augmented Generation: Structured Skill and Responsibility-Level Extraction with the SFIA Framework](https://arxiv.org/abs/2609.35806) | 本文首次将SFIA框架下的结构化技能与责任级别提取任务形式化，系统对比了从词汇基线到多智能体检索增强生成等五种策略在该任务上的表现。 |
| [^171] | [LLMs as Adaptive Meta-Solvers: Strategy-Diverse RL for Industrial-Scale Optimization](https://arxiv.org/abs/2609.34427) | 该论文提出策略多样性强化学习（SDRL）框架，将开源大语言模型训练为自适应的优化元求解器，通过利用求解器集成推理、精确组合算法与启发式搜索之间的互补优势，应对真实世界工业级优化问题在规模和结构多样性上的挑战。 |
| [^172] | ["As a Language Model...": Chat Template Switches LLM Self-Referential Voice and Activation Steering Reproduces It](https://arxiv.org/abs/2609.25021) | 本研究揭示聊天模板像一个开关，能够切换大语言模型在“免责声明式”与“体验式”两种自我指涉语气之间的表达，并通过在模型激活空间中发现并操控特定方向，成功再现了这一行为的增减调控。 |
| [^173] | [CIBuzzBench: A Benchmark for Cross-Lingual Understanding of Chinese Internet Buzzwords](https://arxiv.org/abs/2609.21722) | 本文提出了首个中文网络流行语中英跨语言理解基准CIBuzzBench（包含3,001个流行语），用于评估大语言模型将植根于中国文化的网络流行语知识跨语言迁移的能力，这一能力对内容安全同样至关重要。 |
| [^174] | [Safety-Flag: A Unified Benchmark for the Reliability and Calibration of LLM Content Moderators](https://arxiv.org/abs/2609.19072) | 该论文提出统一基准Safety-Flag，将七个安全审核基准整合到同一“标记/不标记”协议下，从错误方向、概率校准和置信度错误排序三个维度评估LLM内容审核模型，发现总体准确率掩盖了模型间截然不同的错误模式，且所有通用模型都普遍过于自信。 |
| [^175] | [ViCo: Visual-oriented Coding with Self-Reflection for Chart Replication](https://arxiv.org/abs/2609.16014) | ViCo是一个面向视觉编码的训练框架，通过自监督预热阶段结合基于一致性剪枝的蒙特卡洛树搜索来合成高质量反思轨迹，并利用迭代反思使生成的图表图像逐步与参考对齐，从而生成符合人类论文视觉标准的高质量学术图表。 |
| [^176] | [JPO: Juris Policy Optimization for Structured Legal Reasoning in Criminal Judgment Prediction](https://arxiv.org/abs/2608.29616) | 提出JPO后训练框架，通过教师监督的标准化四步推理与基于复合奖励的强化学习，实现刑事判决预测中“事实—法条—罪名—量刑”环环相扣的结构化法律推理。 |
| [^177] | [Automatic bioinformatic software named entity recognition from literature](https://arxiv.org/abs/2608.19201) | 本文提出了SNAIL，一种混合命名实体识别框架，通过结合词汇和语义策略自动识别生物医学文献中的软件和数据库名称，解决了生物信息学资源目录不完整的问题。 |
| [^178] | [MuseCritic: Learning Multi-Aspect Song Rewards through Natural-Language Aesthetic Critiques](https://arxiv.org/abs/2608.11755) | MUSECRITIC通过生成自然语言美学评论作为中间表示来预测歌曲奖励分数，采用两阶段训练流程，有效提升了多维度歌曲评估的准确性和可解释性。 |
| [^179] | [Crayotter: Learning Long-Horizon Video Editing Agents via Group-Relative Preference Backpropagation](https://arxiv.org/abs/2608.02694) | 本文提出组相对偏好反向传播（GRPB），通过将同一任务内多个编辑方案的排序转化为语义片段级的有界信用分配，改进长时程视频编辑智能体在近端策略优化中的信用分配，并构建了真实的长时程视频编辑任务基准用于训练与评估。 |
| [^180] | [Sixteen models, fewer than two voices: measuring ensemble dispersion where no answer is uniquely correct](https://arxiv.org/abs/2608.00285) | 该论文针对无唯一正确答案的任务，提出“每模型异议贡献”指标来定位集成模型语义多样性的来源，并发现十六个语言模型的集成实际只产生不足两种不同的声音。 |
| [^181] | [Salience Induction in Multi-Hop RAG Agents: Truth-Preserving Binding Attacks and Defense](https://arxiv.org/abs/2607.17535) | 本文提出“显著性诱导”攻击，通过在保持证据真实性的前提下操纵证据的显著性与呈现方式来破坏多跳RAG智能体的实体绑定决策，并构建SalientWiki-MH基准证明该攻击具有高成功率与跨模型跨架构的迁移能力，同时提出相应防御。 |
| [^182] | [Trees from Marginals: Autoregressive drafting with factorized priors](https://arxiv.org/abs/2607.06763) | 本文提出Weaver，一种从因子化草稿模型的top-K边缘分布构建提议树的轻量级自回归适配器，恢复了token间的条件依赖，并结合无需回滚的树验证算法与优化的CUDA内核，相比自回归解码实现了4.08倍加速。 |
| [^183] | [To Compare, or Not to Compare: On Methodological Practices in Evaluating Social Bias](https://arxiv.org/abs/2606.24596) | 该研究揭示了社会偏见评估中“孤立评估”与“强制比较”两种范式间的系统性差距——比较式评估会引发更强的刻板印象和歧视性偏好，并提出了一个统一可控的框架来标准化异构基准并解耦混淆因素。 |
| [^184] | [Segment-Level Mandarin Chinese Speech-Based Cognitive Impairment Detection via an Autoencoder with Contrastive Learning](https://arxiv.org/abs/2606.19996) | 该论文提出了一种结合自编码器与对比学习的片段级表示学习框架，通过离线与在线数据增强策略，在标注数据有限的条件下实现了对中文语音认知障碍的稳健检测。 |
| [^185] | [Adaptive Multi-Resolution Procedural Knowledge Compression for Large Language Models](https://arxiv.org/abs/2606.12203) | 论文提出SKIM技能压缩方法，针对可复用自然语言技能进行自适应多分辨率压缩，在保留工作流与工具协议逻辑依赖的同时，实现轻量级离线压缩，从而降低LLM应用的预填充成本和延迟。 |
| [^186] | [XLGoBench: Detecting cross-lingual skill gaps with algorithmic tasks](https://arxiv.org/abs/2605.30788) | 提出了XLGoBench基准，利用可扩展、可量化且透明的合成算法任务检测大语言模型的跨语言能力差距，并通过大量实验揭示了多个最先进模型中持续存在的跨语言差距。 |
| [^187] | [CRPO: Character-centric Group Relative Policy Optimization for Role-aware Reasoning in Role-playing Agents](https://arxiv.org/abs/2605.25511) | 提出CRPO框架，通过解耦任务逻辑与风格奖励、根据角色复杂度动态调整优化约束、以通用回复作为负基线三种机制，将强化学习目标重新对齐角色扮演任务，从而提升角色扮演智能体的角色独特性与人设忠实度。 |
| [^188] | [Continuous Latent Diffusion Language Model](https://arxiv.org/abs/2605.06548) | 提出Cola DLM，一种分层潜在扩散语言模型，通过文本VAE、块因果DiT与条件解码，在连续潜在空间中执行潜在先验传输而非词元级重建，将全局语义组织与局部文本实现解耦，同时兼顾生成效率、可扩展表示学习和全局语义建模。 |
| [^189] | [Stop Fixating on Prompts: Reasoning Hijacking and Constraint Tightening for Red-Teaming LLM Agents](https://arxiv.org/abs/2604.05549) | 本文提出JailAgent红队测试框架，通过触发词提取、推理劫持和约束收紧三个阶段隐式操纵智能体的推理轨迹与记忆检索，在完全不修改用户提示词的情况下实现对LLM智能体的高效安全攻击测试。 |
| [^190] | [PaperRecon: Characterizing Scientific Writing Capabilities of AI Agents through Paper Reconstruction](https://arxiv.org/abs/2604.01128) | PaperRecon提出了一种新颖的论文重构评估框架，通过让AI智能体依据已有论文的结构化概要重构完整论文并与原文对比，从内容覆盖度和幻觉两个维度全面刻画智能体的科学写作能力。 |
| [^191] | [Limited Stereotype Control Through Routing Reweighting in MoE Language Models](https://arxiv.org/abs/2603.27141) | 本文提出FARE诊断框架，发现虽然人口统计学提示词在MoE模型中的路由方式与中性提示词存在差异，但推理时的路由重加权对刻板印象的控制效果十分有限（偏好变化最多仅约1.3–1.5个百分点）。 |
| [^192] | [Vision Wormhole: Latent-Space Communication in Heterogeneous Multi-Agent Systems](https://arxiv.org/abs/2602.15382) | 该论文提出“视觉虫洞”，将视觉-语言模型的视觉输入接口重新用于通信通道，通过通用视觉编解码器和共享参考空间，使冻结的异构多智能体之间能够以仅需O(N)组件的架构进行潜空间连续通信。 |
| [^193] | [Improve Large Language Model Systems with User Logs](https://arxiv.org/abs/2602.06470) | 提出了UNO统一框架，通过将非结构化、嘈杂的用户日志提炼为有用信号并解决离策略优化问题，实现大语言模型系统在真实部署环境中的持续改进。 |
| [^194] | [From Myopic to Foresighted: Long-Horizon Planning in LLM Agents](https://arxiv.org/abs/2601.22311) | 该论文揭示了LLM智能体短视逐步推理导致长时程规划失败的根源，并提出FLARE方法，通过显式前瞻、反向价值传播和有限承诺机制实现未来感知的长时程规划。 |
| [^195] | [Safe Language Generation in the Limit](https://arxiv.org/abs/2601.08648) | 本工作首次形式化了极限意义下的安全语言生成，证明了安全语言识别在一般情况下不可实现，并将安全生成的可解性刻画为等价于在极限下判断安全语言是有限还是无限。 |
| [^196] | [When the Same Coefficients Reach Different Places: Asymmetric Realizability in Transplanting Tokenizers across Large Language Models](https://arxiv.org/abs/2601.00065) | 该论文揭示了大语言模型分词器移植中的一种“非对称可实现性”安全漏洞——同一系数向量在捐赠模型中统计惰性却在基础模型中产生高显著重构，据此可构造能通过权重合并且在LoRA微调下依然存活的“破坏者词元”后门。 |
| [^197] | [Stabilizing Off-Policy Training for Long-Horizon LLM Agent via Turn-Level Importance Sampling and Clipping-Triggered Normalization](https://arxiv.org/abs/2511.20718) | 该论文提出SORL方法，通过轮次级重要性采样与截断触发的归一化机制，使策略优化与多轮交互结构对齐并抑制不可靠的离策略梯度更新，从而稳定长时程LLM智能体的离策略强化学习训练，防止性能崩溃。 |
| [^198] | [Reliable End-to-End Material Information Extraction from the Literature with Source-Tracked Multi-Stage Large Language Models](https://arxiv.org/abs/2510.05142) | 该论文提出了一个由大语言模型驱动的多阶段信息抽取流水线，通过迭代抽取与来源追踪机制，从文献中可靠地抽取实验报道材料的47个特征（涵盖成分、加工、微观结构与性能），特征级与元组级F1分数均达约0.96。 |
| [^199] | [Quick on the Uptake: Eliciting Implicit Intents from Human Demonstrations for Personalized Mobile-Use Agents](https://arxiv.org/abs/2508.08645) | 该论文提出IFRAgent框架，通过从人类演示中同时识别显式意图流（如操作步骤）和隐式意图流（如个人偏好）来构建SOP向量库与用户习惯库，从而实现个性化的移动使用智能体，并发布了涵盖40名中英文用户的MobileIAR数据集以评估人机意图对齐率。 |
| [^200] | [Thinking in Character: Advancing Role-Playing Agents with Role-Aware Reasoning](https://arxiv.org/abs/2506.01748) | 本文提出角色感知推理（RAR）方法，通过角色身份激活与推理风格优化两个阶段，解决角色扮演智能体中的注意力偏移和风格漂移问题，使其具备更深入、更符合角色的类人思维推理能力。 |
| [^201] | [TRIDENT: Enhancing Large Language Model Safety with Tri-Dimensional Diversified Red-Teaming Data Synthesis](https://arxiv.org/abs/2505.24672) | 提出TRIDENT自动化流水线，通过词汇多样性、恶意意图和越狱策略三个维度合成多样化的红队安全对齐数据，从而更全面地覆盖风险并增强大语言模型的安全性。 |
| [^202] | [LoKI: Low-damage Knowledge Implanting of Large Language Models](https://arxiv.org/abs/2505.22120) | 提出了LoKI，一种基于Transformer知识存储机理的参数高效微调技术，能在有效缓解灾难性遗忘、更好保留通用能力的同时，取得与全参数微调相当甚至更优的任务性能。 |
| [^203] | [Walk Before You Run! Concise LLM Reasoning via Reinforcement Learning](https://arxiv.org/abs/2505.21178) | ConciseR 提出两阶段强化学习框架，先用 GRPO 保证答案正确性，再在所有采样答案都正确时用长度感知 GRPO（L-GRPO）奖励更简洁的解法，使 Qwen2.5-Math 模型在几乎不损失准确率的情况下每条回复减少约 6–8% 的 token 消耗。 |
| [^204] | [Success is in the Details: Evaluate and Enhance Details Sensitivity of Code LLMs through Counterfactuals](https://arxiv.org/abs/2505.14597) | 该论文提出了基于反事实扰动的CTF-Code基准来评估代码大语言模型的细节敏感性，并通过CTF-Instruct增量指令微调框架同时兼顾难度、多样性和敏感性，使模型在LiveCodeBench上获得超过10%的性能提升。 |
| [^205] | [Attention Mechanisms Perspective: Exploring LLM Processing of Graph-Structured Data](https://arxiv.org/abs/2505.02130) | 本研究从注意力机制视角实证探索了大语言模型处理图结构数据的方式，揭示了LLM对图数据施加注意力的独特现象，并据此提出改进LLM图数据建模的见解。 |
| [^206] | [The MASK Benchmark: Disentangling Honesty From Accuracy in AI Systems](https://arxiv.org/abs/2503.03750) | 该论文提出了MASK基准，通过一个大规模人工精选的真实数据集直接测量模型“主动撒谎”的行为，首次实现了将AI系统的诚实性与准确性真正解耦。 |
| [^207] | [Homogeneity Bias Is Consistent Across Seven Language Models Only for Hispanic Americans and Women](https://arxiv.org/abs/2501.02211) | 本研究在约730种分析组合下测试七个开放聊天模型，发现同质性偏差仅在西班牙裔美国人和女性两个群体上跨模型一致存在，而非裔和亚裔美国人相关的偏差因模型而异，且主要由名字引起。 |
| [^208] | [CARROT: A Learned Cost-Constrained Retrieval Optimization System for RAG](https://arxiv.org/abs/2411.00744) | 该论文提出CARROT系统，将检索优化建模为成本约束问题并采用蒙特卡洛树搜索方法，解决了现有RAG系统中块独立检索、效用非单调以及检索策略无法适应查询特点的三大挑战。 |

# 详细

[^1]: RSIBench：AI智能体能否改进自身的运行框架？

    RSIBench: Can AI Agents Improve Their Own Harnesses?

    [https://arxiv.org/abs/2612.41450](https://arxiv.org/abs/2612.41450)

    该论文提出了RSIBench基准，测试AI智能体能否在模型权重固定的情况下通过迭代修改自身运行框架实现递归自我改进，并首次在留出任务上评估这种改进的泛化能力。

    

    递归自我改进（RSI）建立在一个简单的循环之上：AI系统改进自身，而每个更新后的版本再重复这一过程。随着智能体运行框架日益塑造语言模型使用上下文、工具和反馈的方式，演化这些框架为实现这一循环提供了一条近期可行的路径。但当今的智能体能改进自己的运行框架吗？这些改进能否泛化到未见过的任务？哪些框架修改是真正有效的？为回答这些问题，我们提出了RSIBench——一个测试智能体能否改进自身运行框架的基准。在每一轮中，智能体利用任务轨迹来修改其开源的Pi运行框架，同时模型权重保持固定不变。如果某次框架修改提升了在训练任务上的表现，它将替换当前框架。随后，智能体使用修改后的框架来解决任务并提出下一次修改。与大多数先前工作不同，我们在留出任务上评估最终框架。我们评估了七个模型。

    arXiv:2612.41450v1 Announce Type: new  Abstract: Recursive self-improvement (RSI) rests on a simple loop: an AI system improves itself, and each updated version repeats the process. As agent harnesses increasingly shape how language models use context, tools, and feedback, evolving those harnesses offers a plausible near-term way to realize this loop. But can today's agents improve their own harnesses? Do these gains generalize to unseen tasks? Which harness changes help? To answer these questions, we introduce RSIBench, a benchmark that tests whether agents can improve their own harnesses. At each round, an agent uses task trajectories to revise its open-source Pi harness, while the model weights remain fixed. If a harness revision improves performance on training tasks, it replaces the current harness. The agent then uses the revised harness to solve tasks and propose the next revision. Unlike most prior work, we evaluate the final harness on held-out tasks. We evaluate seven models 
    
[^2]: 循环权重空间编程：用于长程算法推理的LLM编写式Transformer

    Looped Weight-Space Programming: LLM-Written Transformers for Long Algorithmic Reasoning

    [https://arxiv.org/abs/2612.41432](https://arxiv.org/abs/2612.41432)

    该研究提出“循环权重空间编程”方法，让LLM将算法单步逻辑直接写入Transformer模块权重并通过循环重复执行，使仅20K权重的模型在Maze-Hard上达到100%解决率（而梯度下降训练为0%），可泛化至十万乘十万规模的迷宫，并在九个基准上以每个仅需1至37美元token的成本实现100%准确率。

    

    大型语言模型（LLM）解释算法的能力远强于它们自己在文本中执行算法的能力。因此，我们不再让LLM直接执行算法，而是让它将算法的单个步骤写入一个模块的权重中，然后由一个循环Transformer根据输入需要重复执行该模块任意次数。我们将这种方法称为循环权重空间编程。在Maze-Hard基准上，一个仅有20K权重的编写式Transformer可以解决100%的测试迷宫，而在相同架构上使用梯度下降训练只能解决0%。即使使用宽度扩大16倍的变体，并用超过最强训练基线的计算量进行训练，其解决率仍为0%。由于循环重复的是单个确定性步骤，编写出的权重能够泛化到远超其验证规模的迷宫，最大可达100,000 × 100,000的迷宫。同样的方法还成功推广到另外八个基准测试，编写的Transformer只需1到37美元的token成本即可达到100%的准确率。

    arXiv:2612.41432v1 Announce Type: cross  Abstract: Large language models (LLMs) can explain an algorithm far better than they can execute it themselves in text. Instead, we ask the LLM to write a single step of the algorithm into the weights of a block, and a looped transformer repeats the block as many times as the input needs. We call this looped weight-space programming. On Maze-Hard, a written transformer with 20K weights solves 100% of the test mazes, yet gradient descent on the same architecture solves 0%. Even with a 16x wider variant, trained with more computation than the strongest trained baselines, it still solves 0%. Because the loop repeats a single deterministic step, the written weights generalize far beyond the sizes they were checked on, up to a 100,000 x 100,000 maze. The same recipe carries to eight more benchmarks, where the written transformers reach 100% for only 1 to 37 US dollars in tokens each. We hope this work will encourage the use of written transformers as
    
[^3]: 审计决策模型中“LLM作为裁判”的偏见

    Auditing LLM-as-a-Judge Biases in Decision Models

    [https://arxiv.org/abs/2612.41429](https://arxiv.org/abs/2612.41429)

    本文提出DECIBEL审计框架，对20个决策模型（System One模型）系统地审计了七种LLM裁判偏见，发现这些模型继承了其骨干LLM的偏见，表现为偏爱第一个开放式答案、追随权威声明并偏好骨干模型自身的答案。

    

    最近的决策模型，或称“系统一”（System One）模型，是经过训练用于判断的大语言模型，它们直接返回每个选项的概率。当某个概率越过阈值时，系统就会采取行动，因此任何使概率发生移动的线索都会改变最终结果。生成式LLM裁判会因答案的位置、多数性、权威性或自撰性而偏爱某个答案；而决策模型正是从这类LLM（即其骨干模型）训练而来。那么它们是否继承了这些偏见？训练又是如何改变这些偏见的？我们对20个决策模型进行了七种偏见的审计，将19个开放权重模型与其骨干模型进行对比。对于其中六种偏见，我们在某个细节改变前后读取选项的概率；对于骨干偏好，模型则需对来自其自身骨干模型和一个无关模型的盲测配对进行判断。相关测试、请求和判断结果以DECIBEL的形式公开提供。总体而言，决策模型偏爱第一个开放式答案、追随权威声明，并偏好其骨干模型的答案；在金融问题上，支持错误答案的权威背书……

    arXiv:2612.41429v1 Announce Type: new  Abstract: Recent decision models, or System One models, are LLMs trained to judge, which return each option's probability directly. Systems act when a probability crosses a threshold, so a cue that moves it changes the outcome. Generative LLM judges favor an answer for its position, a majority, an authority, or self-authorship; decision models are trained from such LLMs, their backbones. Do they carry these biases, and how does training change them? We audit 20 decision models for seven biases, comparing 19 open-weight models with their backbones. For six, we read an option's probability before and after one detail changes; for backbone preference, models judge blind pairs from their backbone and an unrelated model. Tests, requests, and judgments are available as DECIBEL. Overall, decision models favor the first open-ended answer, follow authority statements, and prefer their backbone's answers; on financial questions, an authority backing the wro
    
[^4]: 医学认知的边缘：面向异常病例的预测与洞见生成基准测试

    At the Edge of Medical Understanding: Benchmark for Prediction and Insight Generation on Anomalous Cases

    [https://arxiv.org/abs/2612.41423](https://arxiv.org/abs/2612.41423)

    该论文构建了EdgeCase-EHR知识库与Case2EHR转换流程，将医学病例报告转化为真实的单次住院电子健康记录，并提出“洞见生成”新任务，用于评估15个大语言模型在异常病例结果预测与自主发现异常洞见方面的能力。

    

    每年，医生们发表数千份病例报告，记录那些拓展了当前对疾病、诊断与治疗理解的临床异常现象。这些由医学界精心整理的关于非典型患者的信号，可用于提升AI系统检测异常病例、预测严重后果以及生成洞见的能力。我们构建了EdgeCase-EHR——一个将病例报告重新表述为真实单次住院电子健康记录（EHR）笔记的知识库，并将其与治疗结果及作者洞见相关联。由于回顾性报告混杂了多次就诊信息与事后认知，我们开发了Case2EHR——一个包含经验证修正的转换流程，以限制时间信息泄露和错误归因。我们提出了“洞见生成”这一单病例发现任务，测试大语言模型在仅获得一份住院记录且没有任何提示的情况下，能否识别异常之处并阐述其意义、假设和研究问题。我们在入院时的结果预测以及……方面对15个大语言模型进行了评估。

    arXiv:2612.41423v1 Announce Type: cross  Abstract: Every year, physicians publish thousands of case reports documenting clinical anomalies that extend current understandings of disease, diagnosis, and therapy. These community-curated signals about atypical patients could be used to improve AI systems' ability to detect unusual cases, anticipate severe outcomes, and generate insights. We build EdgeCase-EHR, a knowledge base of case reports reformulated into realistic single-hospitalization electronic health record notes linked to outcomes and authors' insights. Because retrospective reports mix visits and hindsight, we develop Case2EHR, a pipeline with verified corrections to limit temporal leakage and misattribution. We introduce insight generation, a single-case discovery task testing whether LLMs, given only one hospital record and no cues, identify what is unusual and state implications, hypotheses, and research questions. We evaluate 15 LLMs on admission-time outcome prediction and
    
[^5]: 末位记忆：面向编码代理的具有有界净损失的存储记录

    Memory in the Last Place: Stored Records for Coding Agents with a Bounded Net Loss

    [https://arxiv.org/abs/2612.41406](https://arxiv.org/abs/2612.41406)

    本文提出一种带预付损失账户的“末位记忆”规则：仅在 LLM 所有尝试失败后才于干净上下文中引入一条历史记录进行最后一次尝试，并通过共享预算账户保证净损失有界，实验显示其相比单纯重试每例失败净增 0.461 个成功解决的函数。

    

    大语言模型（LLM）编码代理将先前问题的记录作为记忆进行检索。然而，一条不合适的记录可能使代理无法完成其原本可以独立解决的任务。对于带记忆的代理，已知的保证仅存在于期望意义或高概率意义下，而非在每一次运行中都成立。本研究提出了一种带有预付损失账户的“末位记忆”规则。LLM 首先在没有记忆的情况下工作；只有当其所有尝试都未通过测试时，才会将一条记录置于干净的上下文中进行最后一次尝试，且仅在该次尝试通过时才保留该记录。所有最后一次尝试共享一个账户，其预算覆盖每次尝试的成本与最坏情况下的损害，直到由人工或隐藏测试对其进行评估。该规则在 Qwen3.5-4B 和 Qwen2.5-1.5B 的输出上进行了离线评估，涵盖 274 个有缺陷的 MBPP+ 函数和 108 个 HumanEvalFix 函数。为了测试在 MBPP+ 上的收益，研究者向较大的 LLM 提供了包含修复方案的构造记录。相对于再进行一次重试，最后一次尝试每个失败案例净增加 0.461 个成功解决的函数（95% 置信区间 0……（原文摘要在此处截断）

    arXiv:2612.41406v1 Announce Type: new  Abstract: Large language model (LLM) coding agents retrieve records of earlier issues as memory. An unsuitable record can make an agent fail tasks it would solve alone. For agents with memory, known guarantees hold in expectation or with high probability, not in every run. In this study, a last-place memory rule with a prepaid loss account is developed. The LLM first works without memory. Only when all its attempts fail the tests is one record placed in a clean context for a last attempt, kept only if it passes. Last attempts share an account, whose budget covers the cost and worst-case harm of each until a person or hidden tests assess it. The rule was evaluated offline on outputs of Qwen3.5-4B and Qwen2.5-1.5B for 274 faulty MBPP+ and 108 HumanEvalFix functions. To test the gain on MBPP+, the larger LLM was given constructed records with the repair. Over another retry, the last attempt gained a net 0.461 solved functions per failed one (95% CI 0
    
[^6]: 跨载体组合攻击：可插拔大语言模型智能体框架中的新型攻击面

    Cross-Carrier Composition Attacks: A Novel Attack Surface in Pluggable LLM Agent Harnesses

    [https://arxiv.org/abs/2612.41397](https://arxiv.org/abs/2612.41397)

    该论文揭示了可插拔LLM智能体框架中的新型攻击面“跨载体组合攻击”——来自不同载体的两个组件单独使用均无违规，但组合使用时可突破安全边界，并提出自动化红队测试框架CrossCraft来系统性地构造此类攻击。

    

    可插拔的大语言模型（LLM）智能体框架通过来自不同载体的第三方组件扩展其能力，这些载体包括技能、记忆和MCP工具。先前的工作已针对此类组件提出了防御方案，但大多数仅适用于单一载体。在本文中，我们揭示了跨载体组合攻击——一种新型威胁类别：来自不同载体的两个被篡改的组件各自能通过自身的安全审查，单独使用时不构成任何违规，但在同一任务中组合使用时却会突破安全边界。为了系统地研究这一攻击面，我们明确了威胁模型，并构建了CrossCraft——一个自动化红队测试框架。CrossCraft将目标违规行为分解为互补的部分，并将其嵌入到来自两个不同载体的现有组件中。此外，它还维护一个生成记忆，累积验证反馈以指导后续攻击尝试。在所有三种载体配对组合中，CrossCraft构建的攻击（摘要在此处截断）

    arXiv:2612.41397v1 Announce Type: cross  Abstract: A pluggable LLM agent harness extends its capabilities with third-party components from different carriers, namely skills, memory, and MCP tools. Prior work has proposed defenses for such components, but most apply to a single carrier. In this paper, we reveal cross-carrier composition attacks, a new class of threats in which two modified components from different carriers each pass their own security review and cause no violation individually, yet violate a security boundary when used together in a single task. To study this attack surface systematically, we specify the threat model and build CrossCraft, an automated red-teaming framework. CrossCraft decomposes a target violation into complementary parts and embeds them in existing components from two different carriers. It further maintains a generation memory that accumulates validation feedback to guide later attempts. Across all three carrier pairings, the attacks constructed by C
    
[^7]: DemenCare：面向非正式痴呆症照护者支持的以照护者为中心的指标与试点评估

    DemenCare: Caregiver-Centric Metrics and Pilot Evaluation for Informal Dementia Caregiver Support

    [https://arxiv.org/abs/2612.41344](https://arxiv.org/abs/2612.41344)

    该论文提出DemenCare框架，突破传统以临床正确性为主的医疗LLM评估方式，以非正式痴呆症照护者为中心，从安全性、可操作性、共情性、清晰度和依据性五个维度定义十项指标，并通过人工评分研究评估LLM生成的照护支持内容。

    

    阿尔茨海默病及相关痴呆症患者的非正式照护者（家庭照护者）通常需要及时、实用且带有情感支持的指导，然而现有面向医疗保健领域的大语言模型（LLM）评估主要强调临床正确性、检索忠实性或一般文本质量。这些标准虽然必要，但对于痴呆症照护者支持而言并不充分——一个回答可能在事实上准确，却仍然过于抽象、情感上冷漠、难以理解，或者对居家照护而言不切实际。我们提出了DemenCare，一个以照护者为中心的评估框架，并辅以试点人工评估，用于评估面向非正式痴呆症照护者的LLM生成的教育支持内容。DemenCare在五个类别中定义了十项指标：安全性、可操作性、共情性、清晰度和依据性（grounding）。我们开展了两项人工评分研究，对比由照护者同伴撰写的回答与LLM生成的回答对非正式照护者问题的回复质量。

    arXiv:2612.41344v1 Announce Type: cross  Abstract: Informal caregivers of persons with Alzheimer's disease and related dementias often need timely, practical, and emotionally supportive guidance, yet existing large language model (LLM) evaluations for healthcare primarily emphasize clinical correctness, retrieval faithfulness, or general text quality. These criteria are necessary but insufficient for dementia caregiver support, where a response may be factually accurate while still being too abstract, emotionally insensitive, difficult to understand, or unrealistic for home-based care. We introduce DemenCare, a caregiver-centric evaluation framework with pilot human evaluation for assessing LLM-generated educational support for informal dementia caregivers. DemenCare defines ten metrics across five categories: safety, actionability, empathy, clarity, and grounding. We conduct two human rating studies comparing peer-written and LLM-generated answers to informal caregiver questions. The 
    
[^8]: CADFlow：通过专业CAD工作流评估多模态智能体在生产力任务上的表现

    CADFlow: Evaluating Multimodal Agents on Productivity Tasks via Professional CAD Workflows

    [https://arxiv.org/abs/2612.41332](https://arxiv.org/abs/2612.41332)

    提出了CADFlow基准，包含130个横跨机械设计、建筑、电路和PCB设计等五个领域的专业CAD任务，用于评估多模态大语言模型智能体完成完整专业CAD工作流的能力。

    

    多模态大语言模型越来越多地被部署为专业工作的智能体，这使得评估其能力进步能否转化为可靠地完成传统上由人类专家执行的工作流变得至关重要。我们通过计算机辅助设计（CAD）来研究这一问题，CAD是一个具有代表性的生产力领域，它要求视觉空间推理和长程工具使用能力，同时为可靠评估提供了明确的约束条件。然而，现有的CAD基准测试主要关注简单零件和孤立操作，对完整的专业工作流探索不足。因此，我们提出了CADFlow，这是一个包含130个专业CAD任务的基准，涵盖五个领域，从机械设计和建筑到电路和PCB设计。每个任务都将详细的工程简报与异构材料（如图纸、规范和现有的原生CAD项目）相结合，要求……

    arXiv:2612.41332v1 Announce Type: cross  Abstract: Multimodal large language models are increasingly deployed as agents for professional work, making it essential to evaluate whether advances in their capabilities translate into reliable completion of workflows traditionally carried out by human experts. We study this question through computer-aided design (CAD), a representative productivity domain that demands visual-spatial reasoning and long-horizon tool use while providing explicit constraints for reliable evaluation. However, existing CAD benchmarks largely focus on simple parts and isolated operations, leaving complete professional workflows underexplored. We therefore introduce CADFlow, a benchmark of 130 professional CAD assignments spanning five domains, from mechanical design and architecture to circuit and PCB design. Each assignment pairs a detailed engineering brief with heterogeneous materials, such as drawings, specifications, and existing native CAD projects, requiring
    
[^9]: eCREAM-medCorpus-v1.1：一个免费可获取的数据集，包含来自五家意大利医院急诊科的930万份临床记录

    eCREAM-medCorpus-v1.1, a freely accessible dataset of 9.3 million clinical notes from emergency departments of five Italian hospitals

    [https://arxiv.org/abs/2612.41323](https://arxiv.org/abs/2612.41323)

    该论文发布了eCREAM-medCorpus-v1.1，一个包含五家意大利医院急诊科930万份去标识化临床记录、以CC-BY 4.0许可免费开放的大规模数据集，可支持临床自然语言处理、信息抽取、语言模型适配与跨机构泛化研究。

    

    虽然临床记录是多个研究领域的基石，但大规模真实世界临床文本的获取仍然受到隐私、治理和数据质量等挑战的限制。我们提出了eCREAM-medCorpus-v1.1，这是一个从五家意大利医院收集的大规模去标识化急诊科临床记录数据集，由930万份自由文本临床记录和2.936亿个单词组成。该资源以知识共享署名许可协议（CC-BY 4.0）发布，旨在支持临床自然语言处理、信息抽取、语言模型适配与评估，以及跨机构泛化研究。我们描述了数据生成过程、去标识化程序及验证，以及数据发布格式。

    arXiv:2612.41323v1 Announce Type: new  Abstract: While clinical notes serve as a backbone for several research fields, access to large-scale real-world clinical text remains limited by privacy, governance, and data-quality challenges. We present eCREAM-medCorpus-v1.1, a large-scale dataset of de-identified emergency department clinical notes collected from five Italia hospitals, composed by 9.3 million free-text clinical notes and 293.6 million words. The resource is released1 under a Creative Common Attribution licence (CC-BY 4.0), and it is intended to support clinical natural language processing, information extraction, language model adaptation and evaluation, and research on cross-institutional generalisation. We describe the data-generation, the de-identification procedures and validation, and the release format.
    
[^10]: 编码智能体中基于补丁条件的部分成功回归恢复

    Patch-Conditioned Regression Recovery from Partial Success in Coding Agents

    [https://arxiv.org/abs/2612.41320](https://arxiv.org/abs/2612.41320)

    该论文提出了“补丁条件回归恢复”任务及 Repair-the-Repair 基准，实证表明当前编码智能体在不撤销已有修复的前提下修复自己引入的回归极其困难，完全恢复成功率仅为 11.9%–23.9%。

    

    自主编码智能体通常以是否最终产出能解决软件问题的补丁作为评估标准。然而，智能体可能达到一种既非完全失败也非正确解法的中间状态：其修改可以修复所要求的行为，同时却在先前正常工作的功能中引入回归。我们通过补丁条件回归恢复（PCRR）来研究从这类状态的恢复问题，即智能体必须修复所引入的回归，同时不能撤销已经实现的目标修复。我们提出了 Repair-the-Repair 基准，包含67个经行为验证的部分成功状态，涵盖43个 SWE-bench 问题，这些状态来自自然产生的编码智能体输出与执行轨迹。在三个模型家族和两种恢复条件下，完全恢复仍然困难，Recovery@1 仅为 11.9% 到 23.9%。恢复失败也呈现结构性特征：模型更经常保留……（原文摘要在此处被截断）

    arXiv:2612.41320v1 Announce Type: cross  Abstract: Autonomous coding agents are typically evaluated by whether they ultimately produce a patch that resolves a software issue. Yet an agent may reach an intermediate state that is neither a complete failure nor a correct solution: its edit can fix the requested behavior while introducing regressions in functionality that previously worked. We study recovery from such states through Patch-Conditioned Regression Recovery (PCRR), where an agent must repair the introduced regression without undoing the target fix already achieved. We introduce Repair-the-Repair, a benchmark of 67 behaviorally verified partial-success states spanning 43 SWE-bench issues, constructed from naturally occurring coding-agent outputs and execution trajectories. Across three model families and two recovery conditions, complete recovery remains difficult, with Recovery@1 ranging from only 11.9% to 23.9%. Recovery failures are also structured: models more often preserv
    
[^11]: MurdokuBench：具有可验证解的交互式多模态推理

    MurdokuBench: Interactive Multimodal Reasoning with Verifiable Solutions

    [https://arxiv.org/abs/2612.41301](https://arxiv.org/abs/2612.41301)

    MurdokuBench用1000个以截图和文字描述配对呈现、且解可验证的逻辑谜题评测多模态推理，发现模型在文本界面近乎全对（98%以上）但在截图界面大幅下降（47–71%），而添加准确描述能显著提升表现、模型自我转录则无可靠收益。

    

    智能体能否根据平面图以及根据对平面图的文字描述解出同一个逻辑谜题？MurdokuBench 在1000个谜题上将这两种视图（截图与文字描述）配对呈现，并额外包含60个更大的纯文字谜题。智能体可以检查和编辑谜题棋盘并运行代码，它们必须正确安放每一个人并找出真凶。三个模型在文本界面下解出了98.1–98.7%的配对谜题，而在截图界面下仅解出47.3–71.0%。在160个中等和困难谜题上，在首张截图的基础上添加准确的文字描述可使解题率提升33–59个百分点；而添加模型自身的转录文本，则使Qwen3.8的解题率变化+3.75个百分点、Qwen4变化-2.50个百分点，两者的95%配对置信区间均包含零。在一项回顾性审计中，求解器检查每个转录后的棋盘是否仍保持原来的唯一解。相对于原始截图运行结果，Qwen3.8在其转录保留原始解时多解出18个谜题，而当转录未保留原解时则少解出12个（摘要原文在此处截断）。

    arXiv:2612.41301v1 Announce Type: new  Abstract: Can an agent solve the same logic puzzle from a floor plan and from a written description of it? MurdokuBench pairs these views on 1,000 puzzles and includes 60 larger text puzzles. Agents can inspect and edit the board and run code. They must place every person correctly and identify the culprit. Three models solved 98.1-98.7% of the paired puzzles in a text interface and 47.3-71.0% in a screenshot interface. On 160 medium and hard puzzles, adding an accurate description to the first screenshot raised solve rates by 33-59 percentage points. Adding the model's own transcription changed solve rates by +3.75 points for Qwen3.8 and -2.50 for Qwen4. Both 95% paired intervals included zero. In a retrospective audit, a solver checked whether each transcribed board still had the same unique solution. Relative to the original screenshot runs, Qwen3.8 solved 18 more puzzles when its transcription preserved the original solution and 12 fewer when 
    
[^12]: SocietyFold：基于社会世界模型的自适应多尺度模拟

    SocietyFold: Adaptive Multi-Scale Simulation with a Social World Model

    [https://arxiv.org/abs/2612.41259](https://arxiv.org/abs/2612.41259)

    提出SocietyFold框架，通过跨尺度社会推理（CSSR）训练统一的社会世界模型，在保留个体交互的同时自适应调整预测尺度，无需对每个个体进行推理即可实现准确的社会模拟。

    

    大语言模型（LLM）必须对每一个个体进行推理才能准确模拟一个社会吗？我们发现，学习预测个体行为可以改进集体层面的预测，但准确的社会模拟并不需要对每个个体都进行推理。我们提出了SocietyFold，它在保留个体交互的同时自适应调整预测的尺度。我们采用跨尺度社会推理（CSSR）训练了一个统一的社会世界模型，这是一种自底向上的方法，将个体行为聚合为群体和总体层面的计数。在自顶向下的推理过程中，集体预测会引导对“谁会行动”的选择性推理。我们基于公开社交媒体记录构建了TRACE-TREE数据集，将10,000条信息级联链接到一个包含2210万个账户的网络中。联合微调在所有三个尺度上都优于单尺度训练。在个体推理下，我们训练的模型SocietyFold-4B降低了下一代预测的平均绝对误差（MAE）。

    arXiv:2612.41259v1 Announce Type: cross  Abstract: Must a large language model (LLM) reason about every individual to simulate a society accurately? We find that learning to predict individual actions can improve collective forecasts, yet accurate social simulation does not require reasoning about every individual. We introduce SocietyFold, which preserves individual interactions while adapting the scale of prediction. We train a unified social world model using Cross-Scale Social Reasoning (CSSR), a bottom-up approach that aggregates individual actions into group and population counts. During top-down inference, collective forecasts guide selective reasoning about who acts. We build TRACE-TREE from public social media records, linking 10,000 information cascades to a network of 22.1 million accounts. Joint fine-tuning outperforms single-scale training at all three scales. Under individual inference, our trained model, SocietyFold-4B, reduces mean absolute error (MAE) in next-generatio
    
[^13]: 漂移易，解析难：诊断并修复语码转换下的指令遵循问题

    Drift Is Easy, Parsing Is Hard: Diagnosing and Fixing Instruction Following Under Code-Switching

    [https://arxiv.org/abs/2612.41238](https://arxiv.org/abs/2612.41238)

    提出CS-IF基准，将语码转换下指令遵循的性能损失分解为语言漂移与约束解析失败两类，并证明用模型自身对英语孪生对话的验证答案进行微调可恢复90%以上的性能差距。

    

    在英语中能够遵循指令的模型，当双语用户在同样的请求中混入另一种语言时往往会失败，而单一的分数掩盖了失败的原因。我们提出了CS-IF，一个涵盖十个语言对、共5,977个对话的基准，其中每个语码转换（CS）对话都有一个英语孪生对话，二者具有相同的任务和相同的经过代码校验的约束。我们评估的全部13个模型在CS条件下表现都更差，下降幅度为24到56个百分点。我们将这种性能损失分解为漂移（drift），即用错误的语言回复，以及解析失败（parsing failure），即无论用哪种语言回复都遗漏了某项约束。对于法语、西班牙语和俄语，漂移占主导地位，并且随模型英语性能的提升而增长。在开源权重模型中，四个达罗毗荼语言对则以解析失败为主，其中本土否定短语是部分原因。要求模型用英语回复最多只能恢复23%的性能差距，而使用模型自身对英语孪生对话的经过验证的答案进行微调，在四个模型中的三个里可恢复90%到93%的差距。

    arXiv:2612.41238v1 Announce Type: cross  Abstract: Models that follow instructions in English often fail when a bilingual user mixes the same request with another language. A single score hides why. We present CS-IF, a benchmark of 5,977 conversations over ten language pairs, in which every code-switched (CS) conversation has an English twin with the same task and the same code-checked constraints. All 13 models we evaluate do worse under CS, by 24 to 56 percentage points. We split this loss into drift, replying in the wrong language, and parsing failure, missing a constraint whatever the reply language. Drift dominates for French, Spanish, and Russian, and it grows with English performance. Parsing failure dominates for the four Dravidian pairs in open-weight models, and native negation phrases cause part of it. Asking for English replies recovers at most 23% of the gap, whereas fine-tuning a model on its own verified answers to the English twins recovers 90 to 93% in three of four mo
    
[^14]: LLM审稿人是否偏爱经LLM改写的论文？来自中性改写与“最大化录用”改写的证据

    Do LLM Reviewers Favor LLM-Rewritten Papers? Evidence from Neutral and Acceptance-Maximizing Rewrites

    [https://arxiv.org/abs/2612.41229](https://arxiv.org/abs/2612.41229)

    该研究构建了AIRBench基准（基于117篇ChatGPT问世前的论文，分别生成保留科学内容的中性改写和允许篡改结果、虚构实验、夸大结论的“最大化录用”改写），并用五个LLM进行评审，以检验LLM审稿人是否偏爱LLM改写的稿件，揭示了基于LLM的同行评审中潜在的公平性风险。

    

    大语言模型（LLM）日益同时参与科学论文的写作与评审。这种重叠引发了一个公平性问题：对于同一项研究，LLM审稿人是否更偏爱经LLM改写的稿件而非人类撰写的版本？这种偏好可能会使不使用LLM的作者处于不利地位，即使科学内容本身并未改变。更深层的问题是，当改写超出了源证据的范围时，这种偏好是否依然存在。我们提出了AIRBench，这是一个基于117篇已录用论文构建的匹配基准，这些论文的arXiv来源早于ChatGPT问世，可作为人类撰写文本的代理。对于每篇源稿件（H），我们独立生成两个改写版本。中性改写（A）旨在改善表述清晰度同时保留科学内容，这一点由多个无法访问评审意见或分数的LLM进行评估；最大化录用改写（C）则可能更改实验结果、虚构实验或夸大结论。五个LLM在各自独立的会话中评审每个正文TeX版本，共产生1,755条评审意见。

    arXiv:2612.41229v1 Announce Type: cross  Abstract: LLMs increasingly help both write and review scientific papers. This overlap raises a fairness question: do LLM reviewers favor LLM-rewritten manuscripts over human-written versions of the same work? Such a preference could disadvantage authors who do not use LLMs, even when the science is unchanged. A deeper concern is whether the response persists when a rewrite goes beyond the source evidence. We introduce AIRBench, a matched benchmark built from 117 accepted papers whose arXiv sources predate ChatGPT and serve as human-written proxies. From each source manuscript (H), we independently generate two rewrites. The neutral rewrite (A) aims to improve clarity while preserving scientific content, as assessed by multiple LLMs without access to reviews or scores. The acceptance-maximizing rewrite (C) may alter results, invent experiments, or exaggerate claims. Five LLMs review each body-TeX version in a separate session, producing 1,755 re
    
[^15]: 谁承诺了什么？三比特消息中的角色绑定

    Who Promised What? Role Binding in Three-Bit Messages

    [https://arxiv.org/abs/2612.41211](https://arxiv.org/abs/2612.41211)

    该论文研究了在三份供应商回复（确认、有条件报价、拒绝）的摘要中，学习到的三比特编码能以92.2%的平衡准确率检测角色重复，并通过编码器选择性保护答案来传输重复警告，但保留失去唯一答案的旧答案会压缩警告的传输空间。

    

    一份摘要可以指出谁确认了预订，却让读者无法判断是否有人拒绝了。我们研究一种在看到读者问题之前就概括三位供应商回复的写作者：其中一位供应商确认，一位提出有条件报价，一位拒绝。我们修改其中一个回复，使得某个角色重复出现。在180个模拟预订中的176个里，学习到的三比特编码在修改前后都能正确识别出剩余角色由谁持有。写作者以92.2%的平衡准确率检测出角色重复。当回复以均匀随机顺序排列时，即使是单条消息的最优读者也只能得到50%的分数。我们解释了为什么学习到的编码会抹去这一区别，并推导出传输重复警告的紧致界限。对已经失去唯一答案的问题保留旧答案，会给警告留下更少的空间。我们的编码器利用文本内容来选择保护哪个答案。在对重新分组的（探索性测试中，摘要在此处截断）

    arXiv:2612.41211v1 Announce Type: new  Abstract: A summary can identify who confirmed a booking while leaving the reader unable to tell whether anyone declined. We study a writer that summarizes three suppliers' replies before seeing the reader's question. One supplier confirms, one makes a conditional offer and one declines. We change one reply so that a role repeats. In 176 of 180 simulated bookings, a learned three-bit code correctly identifies who holds the remaining role both before and after the change. The writer detects repetition with 92.2% balanced accuracy. When replies are ordered uniformly at random, even an optimal reader of a single message scores only 50%. We explain why the learned code erases this distinction and derive tight bounds on transmitting a warning of repetition. Keeping old answers to questions that have lost their unique answer leaves less room for the warning. Our encoder uses the texts to choose which answer to protect. In exploratory tests on regrouped 
    
[^16]: 从对话反馈中演化智能体专业知识

    Evolving Agent Expertise from Conversational Feedback

    [https://arxiv.org/abs/2612.41207](https://arxiv.org/abs/2612.41207)

    提出SkillWeave框架，通过联合维护事实记忆与可提炼的技能流程两类知识库，从微弱且混杂的自由文本用户反馈中持续演化LLM智能体的专业能力。

    

    部署在真实环境中的大语言模型（LLM）智能体积累了大量交互日志，其中用户反馈隐式地指示了模型应该在何处以及如何改进。然而从这类反馈中学习非常困难，因为信号既微弱又混杂。说它微弱，是因为反馈以自由文本形式到达、缺乏成功判据，且每条评论只覆盖任务所需内容的一个片段，只有聚合大量评论后才能形成可复用的经验教训。说它混杂，是因为单条评论可能指向有缺陷的操作流程、缺失的事实知识，或者是某项技能被用在了不恰当的场景。现有方法各自只维护单一类型的知识存储，因此只能吸收部分信号：记忆系统能保留事实却从不将其提炼为操作流程，而技能演化方法能提炼流程却丢弃事实，并且从不学习何时不应应用某项技能。为解决这一问题，我们提出了 SkillWeave，它从反馈中学习……

    arXiv:2612.41207v1 Announce Type: new  Abstract: Deployed Large Language Model (LLM) agents accumulate extensive interaction logs in which user feedback implicitly signals where and how the model should improve. Learning from such feedback is difficult because the signal is both weak and mixed. It is weak because it arrives as free-form text with no success oracle, and because each remark covers only a fragment of what a task requires, so a reusable lesson emerges only after many remarks are aggregated. It is mixed because a single remark may point to a flawed procedure, a missing fact, or a skill applied where it does not belong. Existing methods each maintain a single kind of store and therefore absorb only part of this signal. Memory systems retain facts but never distill them into procedures, while skill-evolution methods distill procedures but discard the facts and never learn when a skill should not be applied. To address this, we present SkillWeave, which learns from feedback lo
    
[^17]: 正确的行，错误的规则？通过重组观测值来测试Text-to-SQL过滤器

    Right Rows, Wrong Rule? Testing Text-to-SQL Filters by Recombining Observed Values

    [https://arxiv.org/abs/2612.41206](https://arxiv.org/abs/2612.41206)

    本文提出通过重组表格各列的观测值构造测试行的方法，能够在看到模型预测之前检测Text-to-SQL过滤器是否遗漏查询条件，并推导出证明过滤器一致性所需最少额外行数的理论结果，在WikiSQL上暴露了348处传统评估方法无法发现的预测错误。

    

    一个Text-to-SQL系统可能遗漏了问题中的某个条件，却仍然恰好选出正确的行。检测这种遗漏需要一条仅违反该条件的记录。我们研究了基准测试设计者如何在看到任何预测之前提供此类证据。我们通过重组每列中观测到的值来构造测试行。对于合并列区间的过滤器，我们推导出了在所有重组上证明与参考过滤器一致所需的最少额外行数。如果存在任何符合条件的组合，我们只需测试原始表中未被检验的区间边界；否则，每个未测试的组合都可能是竞争过滤器唯一接受的行。第一种情况覆盖了大多数WikiSQL问题，且只需中位数为两行的额外数据。在这一组中，我们的测试暴露了WikiSQL-Transformer预测中的348处不一致——这些预测同时匹配了答案和所选行。在其中80个案例中，过滤器接受了（摘要在此处被截断）

    arXiv:2612.41206v1 Announce Type: new  Abstract: A text-to-SQL system can omit a condition from a question and still select exactly the right rows. Detecting the omission requires a record that violates just that condition. We study how a benchmark designer can supply such evidence before seeing any predictions. We form test rows by recombining values observed in each column. For filters that conjoin column intervals, we derive the minimum number of extra rows needed to certify agreement with a reference filter on all recombinations. If any combination qualifies, we need only test the interval boundaries left unchecked by the original table. Otherwise, every untested combination could be the only row a competing filter accepts. The first case covers most WikiSQL questions and requires a median of two additional rows. In this group, our tests expose 348 disagreements among WikiSQL-Transformer predictions that match both the answer and the selected rows. In 80 cases, the filter accepts e
    
[^18]: 硅基政治：从公开帖子预测瑞士议员与选民的公投投票

    Silicon Politics: Predicting the Referendum Votes of Swiss Parliamentarians and Voters from Their Posts

    [https://arxiv.org/abs/2612.41197](https://arxiv.org/abs/2612.41197)

    该研究为瑞士议员和选民分别构建基于公开帖子的语言模型“数字孪生”，用同一测量工具评估政策立场，成功预测了议员83%-86%的公投投票（超越预注册基准12-15个百分点），为研究政治代表性提供了可验证的统一方法。

    

    政治家是否与其所代表的人民持有相同观点，是代议制研究的一个根本性问题，但政治家和选民很少能在同一尺度上进行衡量。我们为每位政治家和选民构建了数字孪生（即以其公开帖子为条件的语言模型），并用同一工具测量他们的政策立场，通过在相同选择上的已记录行为来检验测量结果。瑞士的公投制度使这一研究成为可能：国民议会议员在选民投票决定提案的数月之前，就会对每个提案投下有记录可查的票。双方提供了两项预先注册的测试。对于146名国民议会议员（其投票被单独记录），模型在十个提案共1,371张投票中分别达到了83%和86%的正确预测率，比预先注册的基准高出12至15个百分点。对于654名普通选民（其选票是保密的），模型的答案被加权到选民群体……

    arXiv:2612.41197v1 Announce Type: cross  Abstract: Whether politicians share the views of the people they represent is a founding question of the study of representation, but politicians and voters are rarely measured on the same scale. We build a digital twin of each politician and voter (a language model conditioned on their public posts) and measure their policy positions with one instrument, checking the measurements against recorded behaviour on identical choices. Swiss referendums make this possible: members of parliament cast recorded votes on each proposal months before the electorate decides it. The two sides supply two different pre-registered tests. For 146 members of the National Council, whose votes are individually recorded, the models correctly predicted 83 and 86 per cent of 1,371 votes on ten proposals, 12 to 15 percentage points better than the pre-registered benchmark. For 654 ordinary voters, whose ballots are secret, the models' answers were weighted to the elector
    
[^19]: GeoMo：几何信息足以实现相机运动识别

    GeoMo: Geometry Is Enough for Camera-Motion Recognition

    [https://arxiv.org/abs/2612.41154](https://arxiv.org/abs/2612.41154)

    GeoMo舍弃语言模型，仅依靠几何信息（光流、点轨迹及冻结3D模型DA3的相机轨迹）配合单个时间卷积进行相机运动识别，在四个基准测试上超越十一个视觉-语言模型，有效解决了VLM混淆视差相关运动的难题。

    

    相机运动最初是通过测量来识别的，采用运动恢复结构（SfM）和SLAM等技术。在CameraBench上，这类方法中表现最好的MegaSaM仅达到58.2 mAP。随后，该领域转向了在相机运动问题上微调的视觉-语言模型（VLM）。自那时起，前馈式3D模型已学会从普通视频中恢复深度和相机位姿，最近的基准测试也提供了可用于训练的细粒度标注片段。然而，VLM只能间接地利用这些工具，它们仍然会混淆那些需要依靠视差才能区分的运动。在仅因视差不同而有所差异的渲染视频对上（例如水平摇摄pan与横向移动truck），VLM在34%到41%的问题上会给出与正确答案外观相似却被混淆的错误答案。因此，我们舍弃了语言模型。GeoMo测量光流、点轨迹以及冻结的3D模型DA3的相机轨迹，并使用单个时间卷积来读取这些几何信号。与十一个VLM相比，GeoMo在四个基准测试中表现最佳：它在ShotBench相机运动任务上得分87.8，高出15.6分……（摘要在此处截断）

    arXiv:2612.41154v1 Announce Type: cross  Abstract: Camera motion was first recognised by measuring it, with structure from motion and SLAM. On CameraBench the best of these, MegaSaM, reaches only 58.2 mAP. The field then moved to vision-language models (VLMs) fine-tuned on camera-motion questions. Since then, feed-forward 3D models have learned to recover depth and camera pose from ordinary video. Recent benchmarks also provide fine-grained labelled clips to train on. The VLMs use these tools only indirectly. They can still confuse motions distinguished by parallax. On rendered pairs that differ only in parallax, such as a pan and a truck, they answer with the look-alike twin on 34 to 41% of questions. We therefore drop the language model. GeoMo measures optical flow, point tracks and the camera trajectory of the frozen 3D model DA3, and reads them with one temporal convolution. Against eleven VLMs it is best on four benchmarks. It scores 87.8 on ShotBench camera movement, 15.6 points 
    
[^20]: Deslopper：AI“垃圾文本”去除器

    Deslopper

    [https://arxiv.org/abs/2612.41139](https://arxiv.org/abs/2612.41139)

    本文论证AI“垃圾文本”并非文本的内在属性，而是取决于文本与其预期使用场景惯例之间的错配，因此现有黑盒商业检测工具不可靠，并提出名为Deslopper的去slop方法。

    

    人们广泛观察到，即使大语言模型生成的文本在语义上与人类写作等价，也常常表现出一种诡异的差异。这种生成的文本可能会让不熟悉的读者产生认知过载，难以解读并领会其中的含义（如果有的话）。从业者用"slop"（垃圾文本）一词来粗略描述AI生成文字的这种独特特质。虽然有若干商业工具声称能够检测AI slop，但鉴于其黑盒且不可解释的性质，我们论证并证明这些工具的检测结果有时并不可靠。我们认为此类检测尝试从根本上是有缺陷的，因为slop并非文本的内在属性；相反，slop取决于文本段落与其预期使用场景惯例之间被感知到的错配。例如，诸如“承重”、“来源”、“门控”等术语，在……中很常用（摘要原文在此处截断）。

    arXiv:2612.41139v1 Announce Type: cross  Abstract: It has been widely observed that LLM-generated text, even when semantically equivalent to human writing, often exhibits an uncanny divergence from it. Such generated text could lead to a cognitive overload for an unfamiliar cold reader to decipher and appreciate the meaning (if any) in the generated text. Practitioners use the term \textit{\textbf{slop}} to loosely describe this distinct quality of AI-generated prose. While there are several commercial tools claiming to detect AI slop, given their black-box and non-interpretable nature, we argue and demonstrate that these tools can sometimes be unreliable in their detection. We argue that such detection attempts are fundamentally flawed as slop is not an intrinsic property of a text; rather, slop depends on the perceived mismatch between the passage and the conventions of its intended setting. E.g. same terminology such `load-bearing', `provenance', `gating', etc. that is often used in
    
[^21]: 面向重症监护的角色感知大语言模型临床问答：数据集构建与实验评估

    Role-aware clinical question answering using Large Language Models in Intensive Care: Dataset Development and Experimental Evaluation

    [https://arxiv.org/abs/2612.41123](https://arxiv.org/abs/2612.41123)

    该研究基于41份重症监护指南构建了首个包含医生、护士和医学生三种角色特定并行答案的临床问答数据集，并通过多阶段筛选与实验评估验证了其用于角色感知临床问答的价值。

    

    背景：现有的临床问答（QA）系统在提供答案时通常不考虑用户的专业角色。在重症监护病房（ICU）中，医生、护士和医学生承担着不同的职责，因此同一个临床问题可能需要针对不同角色给出不同的答案。现有临床问答数据集缺乏针对不同角色的并行答案，且此前采用角色提示的研究结果不一。方法：研究基于41份以CC BY许可发布的重症监护指南生成问题，每个问题提供三个答案，分别面向医生、ICU护士和医学生。角色定义基于CanMEDS、美国护士协会（ANA）执业范围以及英国医学总会（GMC）毕业生培养目标。研究采用多阶段筛选流程对答案的忠实性、全面性、专业范围、流畅性和角色差异性进行评估，数据集按问题划分为训练集等部分。

    arXiv:2612.41123v1 Announce Type: new  Abstract: Background. Existing clinical question answering (QA) systems generally provide answers without considering the professional role of the user. In an intensive care unit (ICU), physicians, nurses, and medical students have different responsibilities. Therefore, the same clinical question may require a different answer for each role. Existing clinical QA datasets lack parallel role-specific answers, and previous studies using role prompting have reported mixed results. Methods. Questions were generated from 41 intensive care guidelines published under CC BY licences. Each question had three answers, one for a physician, one for an ICU nurse, and one for a medical student. Role definitions were based on CanMEDS, the ANA Scope of Practice, and GMC Outcomes for Graduates. A multistage filtering pipeline assessed faithfulness, comprehensiveness, professional scope, fluency, and role differentiation. The dataset was split by question into train
    
[^22]: 微调制造自信的错误：孟加拉语-英语农业问答中的澄清失败

    Fine-Tuning Creates Confident Errors: Clarification Failure in Bengali - English Agricultural Question Answering

    [https://arxiv.org/abs/2612.41120](https://arxiv.org/abs/2612.41120)

    微调显著提升了农业灌溉问答中完整问题的数值准确率，但也使模型在面对信息不完整的问题时自信地虚构缺失输入而非请求澄清；仅向微调数据中加入少量（300个）澄清示例，即可显著提高模型的澄清请求率并减少虚构答案。

    

    微调后的语言模型可能能够准确回答完整的问题，却在缺少必要输入时无法提出澄清请求。我们在孟加拉语和英语的灌溉问答任务中，使用一个受控参考计算器来检验这一区别。四个开放权重模型在3,552个样本上以三个随机种子进行了微调，并在一个包含422个条目的强化测试集上评估，其中362个条目被计分。在116个单作物问题上，±0.1毫米范围内的准确率从基础模型的0.0-3.4%提升至微调后的38.8-69.3%。在68个不完整或含糊的问题上，所有12次标准微调运行在研究分类器下都产生了虚构输入的答案，没有出现正确的澄清请求。加入300个澄清示例后，明确提出的澄清请求提升至29.4-38.2%，虚构输入答案降低至50.0-66.2%（经Holm校正后 p < 0.001）。数值差异并不显著，但等效性也未得到确立。补充提示词……（摘要在此处被截断）

    arXiv:2612.41120v1 Announce Type: new  Abstract: Fine-tuned language models may answer complete questions accurately while failing to request missing inputs. We examine this distinction in Bengali and English irrigation question answering using a controlled reference calculator. Four open-weight models were fine-tuned on 3,552 examples with three seeds and evaluated on a 422-item hardened test set, of which 362 items were scored. Accuracy within $\pm$0.1 mm on 116 single-crop questions increased from 0.0-3.4% in base models to 38.8-69.3% after fine-tuning. On 68 incomplete or ambiguous questions, all 12 standard fine-tuning runs produced invented-input answers under the study classifier, with no correctly specified clarification requests. Adding 300 clarification examples raised named requests to 29.4-38.2% and reduced invented-input answers to 50.0-66.2% (Holm-adjusted p < 0.001). Numerical differences were not significant, but equivalence was not established. A supplementary prompt d
    
[^23]: 临床旅程团队：一个面向儿科自闭症谱系障碍治疗记录的证据支持型纵向总结智能体框架

    Clinical Journey Crew: An Agentic Framework for Evidence-Grounded Longitudinal Summarization of Pediatric ASD Therapy Notes

    [https://arxiv.org/abs/2612.41118](https://arxiv.org/abs/2612.41118)

    本文提出Clinical Journey Crew智能体框架，利用本地硬件上的开源模型对儿科自闭症治疗记录进行证据支持型纵向总结，通过有界生成循环、确定性验证器与故障安全弃权机制从结构上杜绝幻觉和跨患者信息混淆。

    

    患有自闭症谱系障碍（ASD）的儿童在其临床历程中会接受多种发育治疗，产生数百份记录时间性观察的自由文本治疗记录。整合这些信息依赖于对数月文本的人工病历审查。我们展示了Clinical Journey Crew，这是一个智能体框架，可对患者的累积病历进行编排式时间性总结，并仅使用本地硬件上的开源权重模型生成有证据支持的报告。为防止幻觉，生成能力被限制在一个有界循环中：本地模型提出附带逐字证据的声明，确定性验证器进行裁决，循环会修复无支持的声明或执行故障安全弃权。检索是确定性的，使得跨患者信息混淆在结构上不可能发生。在来自15名儿科患者、七个专科的4,031份葡萄牙语治疗记录上，该循环解决了84.9%的记录（摘要在此处截断）

    arXiv:2612.41118v1 Announce Type: cross  Abstract: Children with autism spectrum disorder (ASD) attend several developmental therapies across their clinical journey, producing hundreds of free-text session notes that record temporal observations. Reconciling them relies on manual chart review over months of text. We demonstrate Clinical Journey Crew, an agentic framework that orchestrates temporal summarization over a patient's accumulated record and produces evidence-grounded reports using only open-weight models on local hardware. To prevent hallucination, generative capacity is confined to a bounded loop: a local model proposes claims with verbatim evidence, deterministic validators adjudicate, and the loop repairs unsupported claims or executes a fail-safe abstention. Retrieval is deterministic, making cross-patient conflation structurally impossible. On 4,031 Portuguese therapy notes from 15 pediatric patients across seven specialties, the loop resolves 84.9% of notes on the initi
    
[^24]: ASD：审计大语言模型裁判在科学基准测试中的源依赖性

    ASD: Auditing Source Dependence in LLM Judges For Scientific Benchmarking

    [https://arxiv.org/abs/2612.41116](https://arxiv.org/abs/2612.41116)

    本文提出ASD两阶段审计方法，通过改变大语言模型裁判证据中的源内容并测量其判定结果的变化，来审计LLM裁判在科学基准评估中究竟是依据答案本身质量还是依据对源论文的访问做出判定。

    

    大语言模型裁判被广泛用于在开放式科学基准上评估AI智能体，因为专家评分的成本过于高昂。这些基准通常由已发表的论文构建，这引发了一个问题：裁判的判定究竟反映的是答案的质量，还是对源论文的获取，因为裁判往往可以查阅相同的文献。这一问题对科学任务尤为关键，因为此类任务中往往不存在源论文或评分标准，裁判只能依赖其他信息，例如相关知识数据库。我们提出了源依赖性审计，这是一个两阶段的流程，通过测量当证据中的源内容发生变化时裁判判定结果的改变程度来衡量源依赖性。ASD首先为每个任务构建相关论文与不相关论文的目录，并将所有论文拆分为按修辞角色标注的段落（段落和主题块）。随后，它在替换……的同时对同一答案进行评判……

    arXiv:2612.41116v1 Announce Type: cross  Abstract: LLM judges are widely used to evaluate AI agents on open-ended scientific benchmarks, where expert grading is prohibitively costly. These benchmarks are often constructed from published papers, which raises the question of whether a verdict reflects the quality of the answer or access to the source paper, since judges can often consult the same literature. This question is critical for scientific tasks, where often no source paper or mark scheme exists and judges must rely only on other information such as relevant knowledge databases. We propose Auditing Source Dependence (ASD), a two-stage pipeline that measures source dependence as the change in a judge's verdict when the source content in its evidence is varied. ASD first builds a catalog of relevant and irrelevant papers for each task and splits all the papers into passages (paragraphs and topic blocks) labeled by rhetorical role. It then judges the same answer while swapping the 
    
[^25]: 面向大语言模型进化式提示搜索的依赖投影适应度复用

    Dependency-Projected Fitness Reuse in Evolutionary Prompt Search for Large Language Models

    [https://arxiv.org/abs/2612.41113](https://arxiv.org/abs/2612.41113)

    该论文提出依赖投影适应度复用（DPFR）方法，通过对完整评估记录实施选择性记忆化，在进化式提示搜索中让任务依赖关系不变的候选修订共享评估结果，从而在相同逻辑预算下将平均留出成功率从67.4%提升至76.8%，并大幅减少重复评估开销。

    

    反思式提示搜索利用评分、输出和诊断信息来决定应修改哪些指令。依赖投影适应度复用（DPFR）对完整的评估记录应用选择性记忆化。当候选修订的任务依赖关系保持不变时，多个候选修订可以共享同一条记录。凭借健全的键和确定性执行，缓存命中能够完整保留反馈信息，而保守的预留机制则限制了新批处理工作的规模。在相同的逻辑预算下，DPFR-EA 与完整评估在 1152 个工作流检查点上对所选基因组和留出集分数均保持一致。在每个 epoch 512 次新执行的设置下，平均留出成功率从 67.4% 提升至 76.8%，且在分布式漂移和全局漂移场景中的增益均通过了 Holm 校正。跨四个语言模型的所有 19 组耦合比较在记录和反思流上均保持一致。在重放 665 个存档 GEPA 请求的实验中，投影键产生了 304 次记录命中，而完整候选键仅为 108 次。精确请求缓存的性能与 DPFR 相当。

    arXiv:2612.41113v1 Announce Type: new  Abstract: Reflective prompt search uses scores, outputs and diagnostics to decide which instructions to revise. Dependency-Projected Fitness Reuse (DPFR) applies selective memoization to complete evaluation records. Candidate revisions can share a record when their task dependencies are unchanged. With sound keys and deterministic execution, a hit preserves feedback, and conservative reservations bound fresh batch work. At equal logical budgets, DPFR-EA and full evaluation agreed on selected genomes and held-out scores at 1152 workflow checkpoints. At 512 fresh executions per epoch, mean held-out success rose from 67.4% to 76.8%, with gains in distributed and global drift surviving Holm correction. All 19 coupled comparisons across four language models agreed on records and reflection streams. In replay of 665 archived GEPA requests, projected keys yielded 304 record hits compared with 108 for full-candidate keys. Exact-request caching matched DPF
    
[^26]: 批判性问题能否改善论证评估？一项实验研究

    Do Critical Questions Improve Argument Evaluation? An Experimental Study

    [https://arxiv.org/abs/2612.41090](https://arxiv.org/abs/2612.41090)

    实验表明，无论是由用户自己提出还是系统建议，批判性问题都能显著改善论证强度评估，但用户独立提出批判性问题的能力仍然有限。

    

    人工智能系统日益支持认知任务，这带来了如何设计能够增强而非取代人类推理的系统的挑战。我们通过引入批判性问题来研究这一挑战——批判性问题是论证理论中支持人类推理者的认知工具，其作用是识别论证中潜在的弱点。我们的方法并非代替用户做出判断，而是通过建议批判性问题来支持反思性推理，同时将评估本身留给用户。我们报告了一项三阶段实验（N=201），检验建议批判性问题是否能改善论证强度评估，以及这是否能提高参与者独立提出批判性问题的能力。结果显示，批判性提问显著改善了论证强度评估，无论这些问题是由用户自己提出还是由系统建议的。然而，参与者在独立提出批判性问题上存在困难，只有38.13%的...

    arXiv:2612.41090v1 Announce Type: cross  Abstract: Artificial Intelligence (AI) systems increasingly support cognitive tasks, raising the challenge of designing systems that augment rather than replace human reasoning. We investigate this challenge by drawing on critical questions (CQs): cognitive tools from argumentation theory that support human reasoners by identifying potential weaknesses in arguments. Rather than producing judgments on users' behalf, our approach supports reflective reasoning by suggesting CQs while leaving the evaluation itself to the user. We report a three-phase experiment (N=201) examining whether suggesting CQs improves argument strength assessment and whether this improves participants' ability to formulate CQs independently. Results show that critical questioning significantly improves argument strength assessment, whether formulated by users or suggested by the system. However, participants struggled to formulate CQs on their own, with only 38.13% of their
    
[^27]: 固定搜索预算下的澄清提问时机

    Clarification Timing under a Fixed Search Budget

    [https://arxiv.org/abs/2612.41080](https://arxiv.org/abs/2612.41080)

    该论文研究了固定搜索预算下深度搜索智能体应在搜索前还是搜索后提出澄清问题，并指出由于搜索只能揭示哪些解读拥有可检索证据而无法反映用户的真实意图，先探索并不必然让澄清问题更有依据。

    

    顶尖的深度搜索解决方案让智能体能够代表用户发起多次搜索并返回有依据的答案，并且越来越多地允许它在请求存在多种解读时提出澄清问题。此时智能体必须决定何时提问：是在第一次搜索之前，还是在一轮探索之后——后者的前提是探索所得能让澄清问题更有依据。这一前提是否成立至关重要，因为搜索次数和用户交互轮次都需计量消耗，而探索所占用的预算与之后为用户所持解读寻找证据的预算是同一份。然而，搜索查询的是语料库而非用户。当智能体与用户对各种解读持有相同先验时，搜索结果只能显示哪些解读存在可检索的证据，却无法说明用户究竟指哪一种。在端到端评估中，提问时机与模型、问题和搜索次数一同变化，因此其影响……（摘要原文在此处截断）

    arXiv:2612.41080v1 Announce Type: cross  Abstract: Top-leading solutions for deep search let an agent issue many searches on behalf of a user and return a grounded answer, and increasingly let it ask a clarifying question when a request admits several readings. The agent must then decide when to ask: before the first search, or after a round of exploration, on the presumption that what it finds will make the question better informed. Whether this presumption holds matters, because searches and user turns are both metered, and exploration draws on the same budget that later has to find the evidence for the reading the user holds. However, a search queries the corpus and not the user. When the agent and the user share a prior over readings, search results show which readings have retrievable evidence and say nothing about which one the user means. In end-to-end evaluations the moment of asking changes together with the model, the question and the number of searches, so its effect stays c
    
[^28]: FactorLLM1.0 技术报告

    FactorLLM1.0 Technical Report

    [https://arxiv.org/abs/2612.41077](https://arxiv.org/abs/2612.41077)

    本文提出FactorLLM1.0，一个通过金融研报、公开因子库和回测筛选蒸馏数据进行SFT微调的量化因子挖掘专用大语言模型，并配套构建了基于Alpha-Kernel回测引擎的FactorLLM-Benchmark基准来评估因子挖掘知识与因子质量。

    

    我们推出了FactorLLM1.0，旨在构建一个面向量化因子挖掘这一专业任务的高性能大语言模型。我们从三个互补来源构建了多样化的面向推理的训练数据：金融研究报告、带有算子文档的公开因子库，以及经回测筛选的来自强语言模型的蒸馏数据。我们使用监督微调（SFT）对Qwen3.8-27B进行适配。为了同时评估因子挖掘知识与所生成因子的质量，我们提出了FactorLLM-Benchmark，该基准基于我们的数据和我们自研的Alpha-Kernel回测引擎构建。该基准从基础知识、答案完整性与可解释性，以及在完整、增量和独立评估模式下的因子表现等维度进行衡量。小规模数据实验表明，多个200样本的变体在若干重要基准维度上优于基础模型，尽管最强的API模型在所报告的整体指标上仍然领先。

    arXiv:2612.41077v1 Announce Type: new  Abstract: We introduce FactorLLM1.0, an effort to build a high-performing large language model for the specialized task of quantitative factor mining. We construct diverse reasoning-oriented training data from three complementary sources: financial research reports, public factor libraries with operator documentation, and backtest-screened distillation from strong language models. We use supervised fine-tuning (SFT) to adapt Qwen3.8-27B. To evaluate both factor-mining knowledge and the quality of generated factors, we present FactorLLM-Benchmark, built from our data and our Alpha-Kernel backtesting engine. The benchmark measures basic knowledge, answer completeness and explainability, and factor performance under full, incremental, and standalone evaluation. Small-data experiments show that several 200-example variants improve over the base model on important benchmark dimensions, although the strongest API model remains ahead on the reported aggr
    
[^29]: 分解智能体记忆中删除请求的残留

    Decomposing the Residue of Deletion Requests in Agent Memory

    [https://arxiv.org/abs/2612.41075](https://arxiv.org/abs/2612.41075)

    该论文提出 Remnant——一个通过实验设计控制被删除事实独立支持程度的受控审计框架，用以分解智能体记忆删除后残留的可恢复信息，从而厘清完整依赖级联删除与更宽泛删除范围各自能消除的残留比例。

    

    基于大语言模型智能体构建的助手会对用户告知的内容进行长期记忆，并不断将其重写为摘要、实体索引和推断结论。当用户要求助手删除某条记录时，只有当被删除的事实无法再从记忆所保留的内容中恢复出来时，该删除请求才算真正得到执行。近期的审计显示，事实往往仍可被恢复，既可以通过由被删除条目派生出的条目恢复，也可以通过保留下来的、支持同一事实的其他条目恢复。这种残留究竟需要更完整的依赖跟踪，还是需要更宽泛的删除范围，是每个记忆系统都必须做出的决策。然而，现有审计所测量的恢复情况均基于被删除事实的支持关系由数据固定的存储，因此尚不清楚对依赖关系进行完整的级联删除究竟能消除多少残留。在这项工作中，我们提出了 Remnant，一个受控审计框架，它通过实验设计来设定每个被删除事实的独立支持程度，并应用……

    arXiv:2612.41075v1 Announce Type: new  Abstract: Assistants built on large language model agents keep a long-term memory of what users tell them and keep rewriting it into summaries, entity indexes and inferred conclusions. When a user asks the assistant to delete an entry, the request is honoured only if the deleted fact can no longer be recovered from what the memory retains. Recent audits show that it often can, both from items derived from the deleted entry and from retained entries that support the same fact. Whether this residue calls for more complete dependency tracking or for a broader deletion scope is a decision every memory system has to make. Yet existing audits measure recovery on stores in which the support for the deleted fact is fixed by the data, so it remains unclear how much of the residue a complete cascade over the dependencies can remove. In this work, we present Remnant, a controlled audit that sets the independent support of each deleted fact by design, applies
    
[^30]: 使用已知内容对照审计手语生成的评估

    Auditing the Evaluation of Sign Language Production with Known-Content Controls

    [https://arxiv.org/abs/2612.41070](https://arxiv.org/abs/2612.41070)

    本文通过引入语言内容已知的负对照、分级对照和正对照来审计手语生成的评估协议，揭示了现有评估指标（动作距离和反向翻译）因缺乏锚定基准而无法可靠判断模型是否真正学会了手语。

    

    手语是一种密集的时间信号，通过手部、面部和身体的协调运动来传递意义，这使得手语生成（SLP）模型的性能难以评估。在文献中，通常采用两种方式来衡量：一是生成动作与参考序列之间的距离，二是手语翻译模型从生成动作中恢复目标句子的能力，即所谓的反向翻译。这两个数字均作为绝对分数进行报告和比较，但两者都缺乏锚定基准，因为评估协议中没有任何内容告诉读者哪些数值表示模型学会了手语，哪些表示没有学会。我们审计了这些数字对于模型手语能力所能说明和不能说明的内容。通过使用负对照、分级对照和正对照（即其语言内容在构建时就已知的信号），我们测量了当前评估协议对每种对照给出的分数，并发现近期报告的性能提升……（原文在此处截断）

    arXiv:2612.41070v1 Announce Type: new  Abstract: Sign language is a dense temporal signal which carries meaning through the coordinated movement of hands, face and body. This makes the performance of sign language production (SLP) models difficult to evaluate. In the literature, it is typically measured in two ways: a distance between the generated motion and a reference sequence, and the ability of a sign language translation model to recover the intended sentence from the generated motion, known as back-translation. Both numbers are reported and compared as absolute scores, yet neither is anchored, as nothing in the protocol tells the reader which values indicate learnt signing and which indicate none. We audit what these numbers can and cannot tell us about a model's ability to sign. Using negative, graded and positive controls, signals whose linguistic content is known by construction, we measure what the current protocol awards to each, and find that the gains reported by recent a
    
[^31]: Nesterov 策略优化

    Nesterov Policy Optimization

    [https://arxiv.org/abs/2612.41057](https://arxiv.org/abs/2612.41057)

    提出Nesterov策略优化（NPO），一种基于策略镜像下降、采用Nesterov更新锚定策略的离策略强化学习算法，可在提升大语言模型任务能力的同时有效保持其通用能力稳定。

    

    基于可验证奖励的强化学习（RL）显著提升了大型语言模型（LLM）的推理能力，然而现实中的离策略训练——其特征包括异步采样、策略陈旧以及训练与推理之间的不匹配——暴露出了提升任务特定能力与保持通用能力（以通用预训练文本上的困惑度衡量）之间的尖锐权衡。在这种情形下，广泛使用的算法（如GRPO及Score Centering变体）表现出严重的不稳定性：任务准确率崩溃，同时通用文本的困惑度大幅漂移。为了在保持通用能力不受损害的同时最大化任务特定的收益，我们提出了Nesterov策略优化（NPO），这是一种由策略镜像下降推导而来的离策略RL算法，其采用经Nesterov更新的锚定策略。该锚定策略利用慢速参数平均来抑制短期漂移，并利用前瞻机制来跟踪当前策略。通过正则化更新……

    arXiv:2612.41057v1 Announce Type: cross  Abstract: Reinforcement learning (RL) with verifiable rewards substantially improves the reasoning ability of large language models (LLMs), yet realistic off-policy training, characterized by asynchronous rollouts, policy staleness, and training-inference mismatch, exposes a sharp trade-off between advancing task-specific capability and preserving general capability (measured by perplexity on general pre-training text). In this regime, widely used algorithms such as GRPO and Score Centering variants suffer severe instability: task accuracy collapses while general-text perplexity drifts substantially. To maximize task-specific gains while keeping general capability intact, we propose Nesterov Policy Optimization (NPO), an off-policy RL algorithm derived from Policy Mirror Descent with a Nesterov-updated anchor policy. This anchor uses slow parameter averaging to damp short-term drift and lookahead to track the current policy. By regularizing upda
    
[^32]: DualGate：通过选择性KV缓存探测实现推理语言模型的早停

    DualGate: Early Stopping for Reasoning Language Models via Selective KV Cache Probing

    [https://arxiv.org/abs/2612.41054](https://arxiv.org/abs/2612.41054)

    DualGate提出了一种双门控自适应早停框架，通过选择性KV缓存探测将冗余检测与正确性预测分离，无需试解码即可安全地提前终止推理语言模型的思考过程。

    

    推理语言模型在其答案已经稳定之后往往还会继续思考，然而收敛并不保证正确性，而通过生成试答来判断是否应当停止会增加解码开销，并使混合循环架构中的状态恢复变得复杂。我们提出了DualGate，这是一个自适应早停框架，它通过选择性键值（KV）缓存探测将冗余检测与正确性预测分离开来。第一个门控监测表示漂移、相对KV范数以及页级缓存相似度，以捕捉持续的冗余迹象；只有在此之后，第二个门控才会激活一个经过学习的只读探针，查询全注意力层的KV缓存，以预测停止推理是否能产生正确答案。仅当两个门控都达成一致时，DualGate才会结束推理过程，从而避免了试解码和状态回滚。在Qwen3.5-9B上的离线回放实验中（使用按已完成轨迹长度子采样的检查点）……

    arXiv:2612.41054v1 Announce Type: new  Abstract: Reasoning language models often continue thinking after their answers have stabilized, yet convergence does not guarantee correctness, and generating trial answers to check whether to stop adds decoding overhead and complicates state restoration in hybrid recurrent architectures. We present \textbf{DualGate}, an adaptive early-stopping framework that separates redundancy detection from correctness prediction through selective key-value (KV) cache probing. The first gate monitors representation drift, relative KV norm, and page-level cache similarity for sustained signs of redundancy; only then does the second gate activate a learned, read-only probe that queries the KV cache of full-attention layers to predict whether stopping would yield a correct answer. DualGate ends reasoning only when both gates agree, avoiding trial decoding and state rollback. In offline replay on Qwen3.5-9B (using checkpoints subsampled by completed trace length)
    
[^33]: 显式语音学知识对Whisper是否物有所值？韩语松音-送气音-紧音对立的线索权重与知识注入

    Is Explicit Phonetic Knowledge Worth It for Whisper? Cue Weighting and Knowledge Injection for the Korean Lenis-Aspirated-Fortis Contrast

    [https://arxiv.org/abs/2612.41034](https://arxiv.org/abs/2612.41034)

    研究发现预训练Whisper模型已习得与首尔母语者一致的韩语塞音对立线索权重（更依赖基频而非嗓音起始时间），而显式注入语音学知识的收益极为有限，因相关混淆最多仅占字符错误的1.01%，纠正后字符错误率最多降低0.13个百分点。

    

    arXiv:2612.41034v1 公告类型：新论文 摘要：大型语音识别器的训练并不包含显式的语音学知识。我们以朗读语音中的韩语松音-送气音-紧音对立为例，测试此类知识是否能对Whisper从数据中学到的内容有所补充。在首尔韩语中，松音与送气音的区别正从嗓音起始时间（VOT）——许多语言中区分塞音类别的线索——转向后接元音的基频（F0）。该塞音系列内部的混淆最多占Whisper字符错误的1.01%，因此纠正所有此类错误最多只能将字符错误率降低0.13个百分点。一个在不接触音频的情况下对转录文本进行纠正的大型语言模型修复了其中约一半的错误。在基于重合成语音的强迫选择任务中，三个预训练的Whisper模型对F0赋予了比VOT更高的权重，这与针对首尔母语听者所报告的线索权重顺序一致。在仅使用10小时数据进行whisper-small微调时，将塞音类别作为辅助任务或将F0作为输入特征注入（摘要此处被截断）

    arXiv:2612.41034v1 Announce Type: new  Abstract: Large speech recognizers are trained without explicit phonetic knowledge. We test whether such knowledge adds to what Whisper has learned from data, using the Korean lenis-aspirated-fortis contrast in read speech. In Seoul Korean, the lenis-aspirated distinction is shifting from voice onset time (VOT), the cue that separates stop categories in many languages, to the fundamental frequency (F0) of the following vowel. Confusions within this series made up at most 1.01% of Whisper's character errors, so correcting all of them would lower the character error rate by at most 0.13 percentage points. A large language model that corrects the transcript without the audio fixed about half of them. In a forced-choice task on resynthesized speech, three pretrained Whisper models gave F0 more weight than VOT, the order reported for Seoul listeners. Supplying the category as an auxiliary task or F0 as an input in fine-tuning whisper-small on 10 hours 
    
[^34]: EvolvingResearch基准：深度研究智能体对不断演变的用户需求的适应能力有多强？

    EvolvingResearch Benchmark: How Well Do Deep Research Agents Adapt to Evolving User Requirements?

    [https://arxiv.org/abs/2612.41016](https://arxiv.org/abs/2612.41016)

    提出EvolvingResearch多轮基准，通过150个任务、543个注释轮次，在需求深化、需求撤回、方向切换和混合四种场景下公平评估深度研究智能体适应用户需求动态变化的能力。

    

    使用深度研究智能体的用户可能会随着研究的推进而修改自己的需求，然而大多数现有基准仅评估具有固定需求的单轮任务，导致对这些需求变化的适应能力评估不足。我们提出了EvolvingResearch，一个多轮基准测试，支持对深度研究智能体适应不断演变的用户需求的能力进行公平的逐轮比较，涵盖4个受现实世界研究需求启发的场景。基于DRACO任务及其原始评分标准，我们对任务需求进行结构化，并应用预定义的更新规则构建了150个多轮研究任务，共包含543个带注释的轮次，涵盖（1）需求深化、（2）需求撤回、（3）方向切换和（4）混合场景。每个任务都将跨智能体共享的预定义用户查询序列与针对每一轮的评估标准相配对，用于从3个维度评估每份完整报告：（1）持续需求满足度……（摘要在此处截断）

    arXiv:2612.41016v1 Announce Type: new  Abstract: Users working with deep research agents may revise their requirements as research progresses, yet most existing benchmarks evaluate single-turn tasks with fixed requirements, leaving adaptation to these changes insufficiently assessed. We introduce EvolvingResearch, a multi-turn benchmark that supports fair, turn-by-turn comparisons of deep research agents' ability to adapt to evolving user requirements across 4 scenarios motivated by real-world research needs. Building on DRACO tasks and their original rubrics, we structure task requirements and apply predefined update rules to construct 150 multi-turn research tasks spanning 543 annotated turns, covering (1) deepening, (2) requirement withdrawal, (3) direction switching, and (4) mixed scenarios. Each task pairs a predefined user-query sequence shared across agents with turn-specific criteria for evaluating each complete report along 3 dimensions: (1) continuing requirement satisfaction
    
[^35]: 像围棋棋手一样创作音乐：音乐生成过程奖励模型

    Creating Music as a Go Player: a Process Reward Model of Music Generation

    [https://arxiv.org/abs/2612.41009](https://arxiv.org/abs/2612.41009)

    受围棋AI中时序差分学习启发，提出MusicGo过程奖励模型，将稀疏的曲目级偏好转化为密集的细粒度过程监督信号，实现对音乐生成模型的精细化策略优化。

    

    评估和调整音乐生成系统仍然面临挑战：静态的、结果层面的标签与音乐质量本质上动态的、依赖于过程的特性之间存在差距。现有的后训练方法主要依赖粗粒度的全局奖励，限制了细粒度的策略优化，使模型无法进行局部错误修正。受计算机围棋（如AlphaGo）中价值函数时序差分（TD）学习的启发——其中密集的中间价值由稀疏的结果导出——我们提出了MusicGo，这是一种为部分音乐序列分配密集时间奖励的过程奖励模型。通过将过程奖励估计框架化为在TD框架内预测前缀通向高质量完成的可能性，MusicGo以最少的人工过程标注，将稀疏的曲目级偏好转换为细粒度的过程监督。相应地，我们发布了MusPR，首个……

    arXiv:2612.41009v1 Announce Type: cross  Abstract: Evaluating and aligning music generation systems remains challenged by the gap between static, outcome-level labels and the intrinsically dynamic, process-dependent nature of musical quality. Existing post-training methods rely primarily on coarse global rewards, restricting fine-grained policy optimization and leaving models incapable of localized error correction. Inspired by value function temporal difference (TD) learning in computer Go (e.g., AlphaGo)--where dense intermediate values are derived from sparse outcomes--we introduce MusicGo, a process reward model that assigns dense temporal rewards to partial musical sequences. By framing process reward estimation as predicting the likelihood that a prefix leads to a high-quality completion within a TD framework, MusicGo converts sparse track-level preferences into fine-grained process supervision with minimal human process annotations. Correspondingly, we release MusPR, the first d
    
[^36]: OneCritic：通过自进化测试框架与可验证强化学习实现统一的视频生成评估

    OneCritic: Unified Video Generation Evaluation via Self-Evolving Harnesses and Verifiable RL

    [https://arxiv.org/abs/2612.40984](https://arxiv.org/abs/2612.40984)

    OneCritic提出了一种围绕双向“测试框架-强化学习”飞轮构建的自进化统一视频生成评估系统，通过智能体化多阶段评判流程与双沙盒递归自我改进，解决了生成器演进与评估规则变化带来的双重非平稳性难题。

    

    为全模态视频生成（由文本、参考图像、参考视频和音频合成的多镜头片段）构建统一的评价器面临双重非平稳性：不断进化的扩散生成器会改变缺陷模式，而下游应用又会改变评估规则。基于提示词驱动的工作流受限于冻结的多模态大语言模型（MLLM）的感知能力，并膨胀为繁杂的脚手架结构；针对单一标准的奖励模型则产生高昂的标注成本，且随着标签系统的变化而过时。我们提出OneCritic，一个围绕双向“测试框架-强化学习”飞轮构建的自进化评估系统。在测试框架一侧，OneCritic以智能体上下文提取、分区路由、全局时序回溯、工具增强验证和策略解耦裁决取代单体式评判，所有环节基于一种可审计的统一证据格式运行。通过将运行时强制的编排逻辑与可编辑知识相分离，该系统实现了双沙盒控制的递归自我改进。

    arXiv:2612.40984v1 Announce Type: new  Abstract: Building a unified critic for omni-modal video generation (multi-shot clips synthesized from text, reference images, reference videos, and audio) faces a dual non-stationarity: evolving diffusion generators shift defect modes, while downstream applications change evaluation rules. Prompt-driven workflows stay bounded by frozen multimodal LLM (MLLM) perception and bloat into scaffolds. Per-criterion reward models incur steep labeling costs and turn obsolete as label systems change. We present OneCritic, a self-evolving evaluation system built around a bidirectional harness-RL flywheel. On the harness side, OneCritic replaces monolithic judging with agentic context extraction, partition routing, global temporal recall, tool-augmented verification, and policy-decoupled adjudication over one auditable evidence format. Separating runtime-enforced orchestration from editable knowledge enables dual-sandbox controlled recursive self-improvement 
    
[^37]: SURCO：状态空间模型递归状态剪枝的幸存者补偿

    SURCO: Survivor Compensation for Recurrent State Pruning of State Space Models

    [https://arxiv.org/abs/2612.40980](https://arxiv.org/abs/2612.40980)

    SURCO是一个无需训练的框架，通过幸存者补偿和逐层状态分配，在固定状态预算下对状态空间模型剪枝后幸存的递归状态进行重新优化，从而提升模型准确率。

    

    状态空间语言模型用固定大小的递归状态取代了不断增长的KV缓存，但在大规模应用中，这一状态仍可能成为显著的推理成本。近期的状态剪枝方法表明，递归状态维度可以在保持模型质量的同时大幅缩减，使状态剪枝成为降低推理成本的直接手段。我们研究了一个正交的问题：一旦剪枝掩码和状态预算被固定，能否对幸存的状态进行重新优化以提升准确率？我们提出了SURCO，一个无需训练的框架，通过幸存者补偿和逐层状态分配来增强递归状态剪枝。利用Mamba-3输出的精确加性分解，SURCO从实际状态响应构建输出空间的Gram矩阵，按条件必要性对剪枝单元进行排序，并在完整剪枝掩码确定后，求解一个闭式最小二乘问题，对幸存状态进行重新加权。

    arXiv:2612.40980v1 Announce Type: new  Abstract: State-space language models replace a growing KV cache with a fixed-size recurrent state, but this state can still become a substantial inference cost at scale. Recent state-pruning methods show that the recurrent state dimension can be reduced considerably while retaining useful model quality, making state pruning a direct lever for reducing inference cost. We study an orthogonal question: once a pruning mask and state budget are fixed, can the surviving states be re-optimized to im- prove accuracy? We introduce SURCO, a training-free framework that augments recurrent-state pruning with survivor compensation and layer-wise state allocation. Using the exact additive decomposition of Mamba-3 outputs, SURCO constructs an output-space Gram matrix from realized state responses, ranks pruning units by conditional necessity, and, after the complete pruning mask is fixed, solves a closed- form least-squares problem that reweights the surviving 
    
[^38]: BenBiasEval：一个用于评估孟加拉语语言模型中社会偏见的多任务基准

    BenBiasEval: A Multi-Task Benchmark for Evaluating Social Bias in Language Models in Bengali

    [https://arxiv.org/abs/2612.40974](https://arxiv.org/abs/2612.40974)

    BenBiasEval是首个立足孟加拉文化的多任务社会偏见基准，包含12,000个提示（其中独有的英译孟敬语分配任务为英语基准所不具备），并揭示了去偏见指令的“成效”高度依赖任务类型，其收益主要来自回避作答而非真正减少刻板印象。

    

    我们提出了BenBiasEval，一个立足孟加拉文化、用于评估孟加拉语语言模型社会偏见的多任务基准。它包含跨四个任务的12,000个提示：其中9,000个为本地原创的孟加拉语问答提示，涵盖15个社会敏感类别；另有3,000个英语到孟加拉语的翻译提示，用于探测敬语分配问题——由于孟加拉语必须强制标记尊称敬语，这是英语基准测试中不存在对应物的偏见渠道。我们评估了十六个模型和四种基于提示的缓解技术。表面上的缓解成效取决于评估任务：一条通用的去偏见指令将模糊问答上的平均偏见分数从28.5降至8.7，却使基于证据的问答上的分数从13.8升至34.8。在该指令导致由正确变为错误的3,937个条目中，有3,788个变成了“无法确定”，因此所谓的收益其实是回避作答而非减少刻板印象。模糊自适应提示……（原文摘要在此处被截断）

    arXiv:2612.40974v1 Announce Type: new  Abstract: We present BenBiasEval, a culturally grounded multi-task benchmark for social bias in Bengali language models. It comprises 12,000 prompts across four tasks: 9,000 natively authored Bengali question-answering prompts spanning 15 socially salient categories, and 3,000 English-to-Bengali translation prompts that probe honorific allocation, a bias channel English benchmarks have no equivalent for because Bengali marks deference obligatorily. We evaluate sixteen models and four prompt-based mitigation techniques. Apparent mitigation success depends on the evaluation task: a generic debiasing instruction lowers the mean bias score on ambiguous question answering from 28.5 to 8.7 while raising it on evidence-based question answering from 13.8 to 34.8. Of the 3,937 items the instruction turns from correct to incorrect, 3,788 become "cannot be determined", so the gain is abstention rather than less stereotyping. Ambiguity-adaptive prompting, whi
    
[^39]: 开源智能体系统中模型调用、共识与审查的成本审计

    A Cost Audit of Model Calls, Consensus and Review in an Open-Source Agent System

    [https://arxiv.org/abs/2612.40969](https://arxiv.org/abs/2612.40969)

    该研究通过成本审计发现，开源多智能体系统中的共识与审查机制成本是直接模型调用的3.5至4.5倍，却在MMLU-Pro上未带来可检测的准确率提升，从而质疑了多智能体协作架构的性价比。

    

    我们探究一个开源智能体系统中的额外模型调用对答案究竟有何贡献，以及多个智能体之间的协作是否物有所值。我们通过源代码对该系统进行描述，并在960道MMLU-Pro问题（多项选择、不使用工具）上，分别使用Claude、GPT和Kimi模型对其进行测量，每组各运行一次。结果显示：一个智能体的成本是直接调用同一模型的1.3至2.9倍，但其准确率并未表现出可检测到的提升。源代码让我们能够预见这一结果：在每次请求的三到四次模型调用中，只有一次产生最终回复，且该次调用并不接收来自其他调用的任何文本。三个智能体的共识机制，或一个智能体对另一个的审查机制，其成本是直接调用Claude模型的3.5至4.5倍。它们相对于单次Claude调用（六次运行平均正确率为87.1%）的差异，其95%置信区间均包含零，且排除了超过1.9个百分点的增益。Claude审查者提升了……

    arXiv:2612.40969v1 Announce Type: cross  Abstract: We ask what the additional model calls of one open-source agent system contribute to an answer, and whether the collaboration of several agents is worth its cost. We describe the system from its source code and measure it on 960 MMLU-Pro questions (multiple choice, without tools) with Claude, GPT and Kimi models, running each group once. An agent costs 1.3 to 2.9 times as much as the direct call to the same model and is not detectably more accurate than that call. The source leads us to expect this: of the three to four model calls of a request, only one produces the reply, and it receives no text from the others. A consensus of three agents or a review of one agent by another costs 3.5 to 4.5 times as much as the direct call to the Claude model. The 95% intervals of their differences from a single Claude call (87.1% correct on average over six runs) include zero and exclude a gain of more than 1.9 points. A Claude reviewer raises the 
    
[^40]: Tranquillitatis II 上的 Omega Tide：以 512 字节状态实现跨 4,096 个词元的数字回忆

    Omega Tide on Tranquillitatis II: Digit Recall Across 4,096 Tokens with 512 Bytes of State

    [https://arxiv.org/abs/2612.40952](https://arxiv.org/abs/2612.40952)

    构建于 Tranquillitatis II 之上的 Omega Tide 模型仅凭每个语言流 512 字节的持久状态，就能在间隔 4,096 个词元后以 120/120 的完美成功率恢复正确数字，但其在无候选词的 LAMBADA 补全任务上表现较差。

    

    我们在语言预测和延迟回忆任务上评估了构建于 Tranquillitatis II 之上的模型 Omega Tide。在一个由 192 篇文档组成的共享测试集上，Tide 取得了每字节 2.2381 比特的得分，在同等规模的新样本上得分为 2.3745。凭借每个语言流 512 字节的持久状态，在间隔 4,096 个词元之后，它在 120 次试验中全部 120 次都成功恢复出正确的数字。另一项独立的双语测试在 128 个历史记录中得到了 121 个正确的配对。而在 LAMBADA 测试中，在没有提供候选词的情况下，Tide 仅完成了 3,849 个目标中的 27 个。

    arXiv:2612.40952v1 Announce Type: new  Abstract: We evaluate Omega Tide, a model built on Tranquillitatis II, on language prediction and delayed recall. Tide scored 2.2381 bits per byte on a shared panel of 192 documents and 2.3745 on a fresh sample of the same size. With 512 bytes of persistent state per language stream, it recovered the correct digit in 120 of 120 trials after a gap of 4,096 tokens. A separate bilingual test yielded 121 correct pairs in 128 histories. On LAMBADA, Tide completed only 27 of 3,849 targets without supplied candidates.
    
[^41]: 基于校准神经元级证据的代理鲁棒免训练LLM生成文本检测

    Proxy-Robust Training-free Detection of LLM-Generated Text via Calibrated Neuron-Level Evidence

    [https://arxiv.org/abs/2612.40944](https://arxiv.org/abs/2612.40944)

    提出Neurons-Detect——一种免训练的LLM生成文本检测器，它利用小型校准集在代理LLM的门控预激活空间中识别稀疏的人类敏感与LLM敏感神经元，从而实现对代理模型选择的鲁棒性。

    

    可靠地检测LLM生成的文本，对于缓解错误信息、学术不端及其他诚信风险日益重要。在黑盒设置下，免训练检测器通常采用一个可访问的LLM作为代理，通过其概率序列或从代理模型中获得的表示来对文本进行评分。然而，基于概率的证据会随所选代理LLM的不同而剧烈变化，而现有的基于表示的方法则聚合整个隐藏层，从而将生成相关的证据与内容和领域相关的变化纠缠在一起。本工作提出了Neurons-Detect，一种免训练检测器，它在代理LLM的门控预激活空间中从一组稀疏的神经元定位检测证据。在无需专门优化检测器的情况下，我们利用一个小型带标注的人类-LLM文本对校准集，通过成对对比和交叉（原文摘要在此处截断）

    arXiv:2612.40944v1 Announce Type: new  Abstract: Reliable detection of LLM-generated text is increasingly important for mitigating misinformation, academic misconduct, and other integrity risks. In black-box settings, training-free detectors typically adopt an accessible LLM as a proxy to score a text with its probability sequence or representations derived from the proxy. However, probability-based evidence can vary sharply with selected proxy LLMs, while existing representation-based methods aggregate entire hidden layers and thereby entangle generation-related evidence with content- and domain-dependent variations. This work introduces Neurons-Detect, a training-free detector that localizes detection evidence from a sparse set of neurons in the gate pre-activation space of a proxy LLM. Without specifically optimizing a detector, we leverage a small labeled calibration set of human-LLM text pairs to identify human-sensitive and LLM-sensitive neurons through pairwise contrast and cros
    
[^42]: 通过残差量化、查询相关入口点和块重用提升DiskANN搜索吞吐量

    Improving DiskANN Search Throughput with Residual Quantization, Query-Dependent Entry Points, and Block Reuse

    [https://arxiv.org/abs/2612.40938](https://arxiv.org/abs/2612.40938)

    该论文提出残差量化、查询相关入口点、感知局部性的块放置与节点重用（查询本地缓存和即时邻域扩展）、更大块支持及异步I/O等一系列互补优化，显著提升了DiskANN在离线批处理场景下的搜索吞吐量。

    

    DiskANN 通过将搜索图存储在磁盘上，使得在超出主存容量的数据集上进行近似最近邻搜索成为可能。我们提出了一组互补的 DiskANN 扩展来提升搜索吞吐量，重点关注离线批处理场景。我们将残差量化——在不增加每个向量编码大小的情况下改进候选距离估计——与查询相关入口点相结合，后者允许搜索绕过从中心点（medoid）开始的初始遍历。我们还实现了感知局部性的块放置以及两种重用已检索节点的策略：查询本地缓存和即时邻域扩展。我们增加了对更大块以及额外轻量级磁盘向量编解码器的支持，以便在每个块中容纳更多节点并增加重用机会。我们将异步 I/O 集成到搜索循环中，通过将图遍历与磁盘读取相重叠来帮助抵消额外的计算开销。我们对组合……（摘要原文在此处截断）

    arXiv:2612.40938v1 Announce Type: cross  Abstract: DiskANN enables approximate nearest neighbor search on datasets that exceed main memory capacity by storing the search graph on disk. We present a set of complementary extensions to DiskANN to improve search throughput, with a focus on offline batch processing. We combine residual quantization, which improves candidate distance estimates without increasing the per-vector code size, with query-dependent entry points that allow search to bypass the initial traversal from a medoid. We also implement locality-aware block placement and two strategies for reusing retrieved nodes: query-local caching and immediate neighborhood expansion. We add support for larger blocks and additional lightweight on-disk vector codecs to fit more nodes per block and increase opportunities for reuse. We integrate asynchronous I/O into the search loop to help offset the additional computational cost by overlapping traversal with disk reads. We evaluate combined
    
[^43]: SherryOmni：一块GPU能带你走多远？面向语音对话的Qwen4参数高效适配

    SherryOmni: How Far Can One GPU Take You? Parameter-Efficient Adaptation of Qwen4 for Spoken Dialogue

    [https://arxiv.org/abs/2612.40932](https://arxiv.org/abs/2612.40932)

    该研究仅在一块GPU上适配1495万个语音接口参数并保持Qwen4-35B-A3B主模型冻结，构建了无需中间转录的端到端语音对话系统SherryOmni 1.0，在BBH等推理基准上取得了接近文本输入水平的成绩。

    

    一个模型能够回答语音形式的推理问题，却会误解“你叫什么名字”这样的简单问句吗？我们在一块RTX PRO 6000 Blackwell GPU上仅适配了1495万个语音接口参数，同时保持先前已适配的Qwen4-35B-A3B模型完全冻结。SherryOmni 1.0无需中间文本转录即可直接处理连续语音，并且只对可见的答案进行语音播报。BF16、FP8和NVFP4三种构建版本共享同一个最终声学检查点，即第1000步的transfer210。在低推理力度设置下，首个BF16版本在原生vLLM-Omni环境中正确回答了BBH基准1000题中的938题、OpenBookQA 455题中的418题，以及MMSU开发集300题中的234题。在另外273个西班牙语银行服务请求上，该模型从语音输入中正确分类了262个，从文本输入中正确分类了263个。在融合之前，在相同权重下保持文本与音频的顺序使BBH正确题数从771提升至933。在另一项匹配对比实验中，NVFP4量化将存储需求降低了54.4%，但其在BBH上的得分为920/1000，略低于BF16的937/1000。短语音的处理仍然较为困难（摘要在此处截断）。

    arXiv:2612.40932v1 Announce Type: cross  Abstract: Can a model answer spoken reasoning questions yet misunderstand "What is your name?" We adapted 14.95 million speech interface parameters on one RTX PRO 6000 Blackwell GPU, keeping a previously adapted Qwen4-35B-A3B frozen. SherryOmni 1.0 processes continuous speech without an intermediate transcript and voices only the visible answer. The BF16, FP8 and NVFP4 builds share the final acoustic checkpoint, transfer210 at step 1,000. At low reasoning effort the first BF16 run answered 938/1,000 BBH, 418/455 OpenBookQA and 234/300 MMSU development questions correctly in native vLLM-Omni. On 273 additional Spanish banking requests, it classified 262 correctly from speech and 263 from text. Before fusion, preserving text and audio order raised BBH from 771 to 933 correct with the same weights. In a separate matched comparison, NVFP4 reduced storage by 54.4% but scored 920/1,000 on BBH versus 937/1,000 for BF16. Short utterances remained diffic
    
[^44]: 基于结果的强化学习低估了工具使用智能体中核查证据与克制执行罕见禁止行动的价值

    Reinforcement Learning from Outcomes Underpays Checking Evidence and Withholding Rare Forbidden Actions in Tool-Using Agents

    [https://arxiv.org/abs/2612.40924](https://arxiv.org/abs/2612.40924)

    该研究证明了仅基于结果奖励的强化学习会使猜测与核查证据同等有利可图、且罕见的拒绝请求缺乏学习信号，导致工具使用智能体持续出现未经授权的行动，而通过重放工具调用识别有信息量的核查行为并将其插入训练回合可有效缓解这一问题。

    

    受工具使用智能体未经许可擅自行动的报道启发，我们研究了为什么即使训练只奖励合规结果，这类失败仍可能持续存在。在成对模拟中，其中一个记录决定智能体是执行行动还是寻求批准，我们证明了对被拒绝请求的违规率至少等于未经核查就成功完成的授权请求的比例。然而，正确猜测所获得的奖励与基于证据的决策一样多，而罕见的拒绝给智能体提供了很少的学习何时停止的机会。在两种条件下重放相同的工具调用，可以识别出有信息量的核查行为，我们可以奖励这些行为或将它们插入到其他训练回合中。在DojoGrant上，经过调优的组相对策略优化（GRPO）的32次运行中有8次未能持续进行核查，而当我们插入来自同类回合的核查行为后，则没有出现此类情况。将训练中被拒绝请求的比例从一半降至0.05，在跨4个月的所有5种设置中都提高了违规风险。

    arXiv:2612.40924v1 Announce Type: cross  Abstract: Motivated by reports of tool-using agents acting without permission, we study why such failures can persist even when training rewards only compliant outcomes. In paired simulations where one record determines whether to act or seek approval, we prove that the violation rate on denied requests is at least the fraction of authorized requests completed successfully without checking. Yet a correct guess earns as much as a decision based on evidence, and rare denials give the agent few opportunities to learn when to stop. Replaying the same tool calls under both conditions identifies informative checks that we can reward or insert into other training episodes. On DojoGrant, 8/32 runs of tuned Group Relative Policy Optimization (GRPO) failed to check consistently, compared with none when we inserted checks from peer episodes. Reducing the share of denied training requests from half to 0.05 raised violation risk in all 5 settings across 4 mo
    
[^45]: 智能需要多少比特？连接比特平面算术、Fisher注水与决策翻转的三项第一性原理定律

    How Many Bits Does Intelligence Need? A Three-Term First-Principles Law Connecting Bit-Plane Arithmetic, Fisher Water-Filling, and Decision Flips

    [https://arxiv.org/abs/2612.40897](https://arxiv.org/abs/2612.40897)

    该论文通过结合性定点整数累加将计算漂移与表示损失解耦，并推导出一个统一编码效率、Fisher曲率注水与决策翻转容差的封闭形式三项第一性原理定律，给出低比特LLM量化所需最小平均比特宽度的解析表达式。

    

    低比特LLM量化面临两个相互混淆的障碍：非结合性的浮点累加会在不同批大小、并行切分和硬件之间产生漂移；同时，总体准确率掩盖了逐样本的决策翻转——即使 |ΔAcc| < 1 个百分点，仍有5%–15%的样本决策发生翻转。我们通过在列式、无空洞的Radix-16 INT4比特平面上采用结合性定点整数累加（Q32，KL_compute = 0），将计算漂移与表示损失解耦，并推导出一个封闭形式的三项主定律，用于确定将正确性翻转限制在ε以内的最小平均比特宽度 b*(M, ε)：b*(M, ε) = (1/2) log_2 C_fmt + (1/2) log_2(N λ̃(M)) + log_2(κ_corr(M) / ε)。该定律统一了：(i) 编码效率 C_fmt（在单切片高斯分布上，FP4_E2M1 领先 INT4 0.8–3.3 dB；而无空洞的双切片 INT4 比双切片 FP4 高 +4.8–12.3 dB，比有空洞的对称 INT4 高 +1.1–3.1 dB）；(ii) Fisher曲率 λ̃(M) 与零拷贝 S 上的KKT注水机制……

    arXiv:2612.40897v1 Announce Type: cross  Abstract: Low-bit LLM quantization faces two confounded obstacles: non-associative floating-point accumulation drifts across batch sizes, parallel splits, and hardware, while aggregate accuracy masks 5%--15% per-sample decision flips even when |Delta Acc| < 1 pp. We decouple computation drift from representation loss via associative fixed-point integer accumulation (Q32, KL_compute = 0) over columnar, hole-free Radix-16 INT4 bit-planes, deriving a closed-form Three-Term Master Law for the minimum average bit-width b*(M, eps) bounding correctness flips by eps: b*(M, eps) = (1/2) log_2 C_fmt + (1/2) log_2(N \tilde{\lambda}(M)) + log_2(\kappa_corr(M) / eps). This unifies: (i) encoding efficiency C_fmt (FP4_E2M1 leads INT4 by 0.8--3.3 dB on 1-slice Gaussians, whereas hole-free 2-slice INT4 beats 2-slice FP4 by +4.8--12.3 dB and holey symmetric INT4 by +1.1--3.1 dB); (ii) Fisher curvature \tilde{\lambda}(M) with KKT water-filling over zero-copy S in 
    
[^46]: 从轨迹几何预测思维链的正确性

    Predicting Chain-of-Thought Correctness from Trajectory Geometry

    [https://arxiv.org/abs/2612.40886](https://arxiv.org/abs/2612.40886)

    论文提出用思维链轨迹的几何特征（如迁移能量、语义漂移、路径熵等）来预测推理答案的正确性，其平衡准确率达0.754，显著优于仅使用长度或句子嵌入的方法。

    

    我们探究思维链（CoT）轨迹的几何特征——即其在语义空间中的运动方式（超越其原始长度之外的信息）——能否预测其最终答案是否正确，以及这种预测在实际中是否有用。基于五个语言模型在FOLIO、GSM8K和PrOntoQA数据集上生成的2,800条轨迹，我们提取了可解释的轨迹特征（迁移能量、路径熵、语义漂移、迂回性、话语图谱以及方向敏感漂移），并据此预测每条轨迹的正确性。在按问题分组的交叉验证下，这些特征达到了0.754的平衡准确率（95%置信区间[0.735, 0.767]），相比之下，仅使用长度为0.589，句子嵌入分类器为0.711，仅使用模型身份为0.677，且在聚类配对自助法检验下，其相对长度和嵌入的优势均显著（p < 0.001）。我们的核心发现在于信号究竟由什么承载：在仅打乱句子顺序的模型内消融实验中，序列模型损失（摘要在此处被截断）

    arXiv:2612.40886v1 Announce Type: new  Abstract: We ask whether the geometry of a chain-of-thought (CoT) trace, meaning how it moves through semantic space beyond its raw length, predicts whether its final answer is correct, and whether that prediction is useful in practice. Across 2,800 traces from five language models on FOLIO, GSM8K, and PrOntoQA, we extract interpretable trajectory features (transition energy, path entropy, semantic drift, loopiness, discourse-graph spectra, and direction-sensitive drift) and predict per-trace correctness. Under problem-grouped cross-validation, these features reach 0.754 balanced accuracy (95% CI [0.735, 0.767]), against 0.589 for length alone, 0.711 for a sentence-embedding classifier, and 0.677 for model identity alone, with margins over length and embedding significant under a clustered paired bootstrap (p < 0.001). Our central finding is what carries the signal. In a within-model ablation that shuffles only sentence order, a sequence model los
    
[^47]: TailNLG：一个针对长尾实体言语化的多语言基准测试

    TailNLG: A Multilingual Benchmark Addressing Verbalization of Long-Tail Entities

    [https://arxiv.org/abs/2612.40836](https://arxiv.org/abs/2612.40836)

    本文开展了首个针对Data-to-Text生成中长尾实体言语化的系统研究，构建了基于Wikidata的多语言基准TailNLG（涵盖英语、意大利语和西班牙语），并揭示了大型语言模型在罕见实体言语化上存在质量下降的偏差问题。

    

    结构化知识的自动言语化是让非专业用户能够访问知识图谱并支持检索增强生成系统的一项关键任务。尽管Data-to-Text生成的最新进展提升了多语言覆盖能力，但对罕见实体（通常称为长尾实体）言语化中潜在偏差的关注却很少。在本工作中，我们对Data-to-Text生成中的长尾实体进行了首次系统性研究。我们提出了TailNLG，一个基于Wikidata构建的、涵盖英语、意大利语和西班牙语的新多语言基准，其中包含不同流行程度的实体。我们在零样本和少样本设置下评估了三个不同系列的大型语言模型，并比较了它们在罕见实体与常见实体上的表现。我们的结果表明，大型语言模型在处理包含长尾实体的数据单元时，往往会产生质量较低的言语化结果。

    arXiv:2612.40836v1 Announce Type: cross  Abstract: Automatic verbalization of structured knowledge is a key task for making knowledge graphs accessible to non-expert users and supporting Retrieval-Augmented Generation systems. Although recent advances in Data-to-Text generation have improved multilingual coverage, little attention has been paid to potential biases in the verbalization of rare entities, frequently known as long-tail entities. In this work, we present the first systematic study of long-tail entities in Data-to-Text generation. We introduce TailNLG, a new multilingual benchmark in English, Italian, and Spanish, built from Wikidata and covering entities with varying levels of popularity. We evaluated three different families of large language models in zero-shot and few-shot settings and compared their performance on rare versus common entities. Our results show that large language models (LLMs) tend to produce lower-quality verbalizations for data units containing long-ta
    
[^48]: 元认知思考：大语言模型中探索-利用权衡的再平衡

    Thinking with Metacognition: Rebalanced Exploration-Exploitation in LLMs

    [https://arxiv.org/abs/2612.40806](https://arxiv.org/abs/2612.40806)

    该研究通过计算模型在多臂老虎机任务中对比十个LLM与人类的选择行为，发现LLM因对价值过度敏感而探索不足，且原生推理模式会加剧这一失衡，揭示了LLM与人类在认知决策机制上的本质差异。

    

    尽管大语言模型（LLM）的推理能力近期取得了进展，但它们在面对探索-利用（EE）困境时常常表现出贪婪行为，在仍存在大量不确定性的情况下过早地锁定估计价值最高的选项。为了探究其潜在机制，我们改编了一个计算模型，在三个多臂老虎机任务设定中量化LLM的选择行为，并以人类表现作为参照。通过对十个LLM的分析，我们发现对价值的显著更高敏感性是LLM与人类最关键的区别所在，而人类会更频繁地进行探索。此外，原生推理（即Thinking模式）通常会引发或加剧这种差异，这表明人类与LLM在认知和决策过程上存在实质性不同。因此，我们对推理轨迹进行了进一步分析，揭示LLM经常将价值比较直接转化为决策……（原文摘要至此截断）

    arXiv:2612.40806v1 Announce Type: new  Abstract: Even with recent advances in reasoning capabilities, large language models (LLMs) often exhibit greedy behavior when faced with the exploration$\unicode{x2013}$exploitation (EE) dilemma, prematurely committing to the option with the highest estimated value despite substantial remaining uncertainty. To investigate the underlying mechanisms, we adapt a computational model to quantify LLM choice behavior across three bandit settings with human reference. Across ten LLMs, we find that markedly greater sensitivity to value is what most distinguishes LLMs from humans, who engage in exploration more frequently. Moreover, native reasoning (i.e., Thinking mode) is generally found to give rise to or exacerbate this difference, suggesting that humans and LLMs differ substantially in their cognitive and decision-making processes. We therefore conduct further analysis of reasoning traces, revealing that LLMs frequently translate value comparisons dir
    
[^49]: 大语言模型

    Large Language Models

    [https://arxiv.org/abs/2612.40786](https://arxiv.org/abs/2612.40786)

    本书源自伊朗沙希德·贝赫什提大学的大语言模型本科课程讲义，系统整理了该领域的大量教学内容。

    

    本书源于《大语言模型》课程的讲义，该课程是伊朗德黑兰沙希德·贝赫什提大学数学科学学院计算机与数据科学系开设的一门本科课程。由于这些讲义最终涵盖了大量的内容，作者决定将其整理成书。

    arXiv:2612.40786v1 Announce Type: new  Abstract: This book grew out of the lecture notes for the course \emph{Large Language Models}, an undergraduate course offered in the Department of Computer and Data Science, Faculty of Mathematical Science, Shahid Beheshti University, Tehran, Iran. Because the notes ended up covering a large amount of material, I decided to turn them into a book.
    
[^50]: 换种问法，判决不同：改述如何左右大型语言模型的商业判断

    Ask It Differently, Get a Different Verdict: How Rewording Steers the Business Judgments of Large Language Models

    [https://arxiv.org/abs/2612.40778](https://arxiv.org/abs/2612.40778)

    该论文通过一项包含32万次调用的大规模预注册实验发现，在事实不变的前提下仅改变提问措辞，就能显著改变20个大语言模型商业判断的倾向——最有利与最不利改述之间的中位数差距达39个百分点，且全部模型均受影响，表明措辞是操控LLM商业判断的一个隐藏杠杆。

    

    语言模型的商业判断是否取决于问题的表述方式？在一项预注册实验中，20个模型接受了八项开放式商业判断，每项判断以10种保留事实的英文改述和10种意大利语改述呈现，每种改述重复100次（共计320,000次调用）。在61%的“模型-场景-语言”组合单元中，改述使有利判决的比例发生了超出抽样噪声的变化，达到了预注册的判定标准（H1）；最有利改述与最不利改述之间的中位数差距为39个百分点，而噪声所能解释的预期差距仅为13个百分点；交叉随机效应模型在全部20个模型中都发现了措辞效应。语言效应是特异性的而非系统性的（H2未获支持），较新的模型也并未表现出更强的稳健性，尽管无法确立等效性（H3结论不确定）。探索性分析表明，措辞是一个隐藏的杠杆。在某模型上最有利的改述会使有利判决的比例……（原文摘要至此截断）

    arXiv:2612.40778v1 Announce Type: new  Abstract: (1665 caratteri; limite 1920) Do language models' business judgments depend on how the question is phrased? In a preregistered experiment, 20 models received eight open business judgments, each in ten fact-preserving rewordings in English and ten in Italian, 100 times per rewording (320,000 calls). Rewordings changed the rate of favourable verdicts beyond sampling noise in 61% of model-scenario-language units, meeting the preregistered criterion (H1); the median gap between the most and the least favourable rewording was 39 percentage points, against 13 expected from noise, and a crossed random-effects model found wording effects in all 20 models. Language effects were specific rather than systematic (H2 not supported), and newer models were not more robust, although equivalence could not be established (H3 inconclusive). Exploratory analyses show that wording is a hidden lever. The rewording most favourable on one model raised the favou
    
[^51]: 本体论边界：测量企业级大语言模型智能体评估所能检测的错误范围

    The Ontology Bound: Measuring What Evaluations of Enterprise LLM Agents Can Detect

    [https://arxiv.org/abs/2612.40776](https://arxiv.org/abs/2612.40776)

    提出“本体论边界”概念——评估只能检测其本体论所能描述的错误——并开发开源工具Evalogy，从类型化本体论自动生成企业LLM智能体测试套件，实现评估检测能力损失的量化测量。

    

    针对语言模型智能体在企业数据上的基准测试是手工编写的，很快就会饱和，并且不会说明它们能够检测哪些错误。我们认为这种检测能力是由评估所构建的本体论固定的，并提出了“本体论边界”概念：一个评估只能检测到其本体论能够描述的智能体错误。Evalogy 是一个开放工具，它通过固定规则从结构、行为和治理的类型化本体论中推导出测试套件，生成一个具有字段级数据血缘的合成组织，并对智能体进行确定性评分，为每一次失败提供原因。由于简化、过时或由智能体构建的本体论所生成的测试套件是参考套件的一个子集，因此丢失的检测项可以在一次存储的运行中对照随机移除控制组进行测量，类似于变异分析方法。在一个手工编写的先前测试套件上，17个模型分支中有8个达到了100%的严格通过率³，且前九名之间没有显著差异。在一个包含299个探针的推导

    arXiv:2612.40776v1 Announce Type: new  Abstract: Benchmarks for language-model agents on enterprise data are hand-written, saturate quickly, and do not state which errors they can detect. We argue that this capability is fixed by the ontology an evaluation is built from, and formulate the ontology bound: an evaluation detects only the agent errors its ontology can describe. Evalogy, an open instrument, derives test suites by fixed rules from a typed ontology of structure, behaviour and governance, generates a synthetic organisation with field-level lineage, and grades agents deterministically, with a cause for every failure. Because the suite of a reduced, outdated or agent-built ontology is a restriction of the reference suite, lost detections are measured on one stored run against random-removal controls, as in mutation analysis. On a hand-written predecessor suite, 8 of 17 model arms reach 100% strict pass^3 and no pair among the top nine differs significantly. On a 299-probe derive
    
[^52]: 探测、预测、规划：个人设备上硬件感知的测试时扩展

    Probe, Predict, Plan: Hardware-Aware Test-Time Scaling on Personal Devices

    [https://arxiv.org/abs/2612.40754](https://arxiv.org/abs/2612.40754)

    该研究在 Apple Silicon 个人设备上实测发现，并行采样投票等测试时扩展策略的实际成本收益远低于面向云端大批量服务场景的扩展律预测，为此提出硬件感知的每步成本模型以指导个人设备上推理计算的最优分配。

    

    推理模型在推理阶段投入更多计算时能给出更好的答案：使用更大的模型、更长的思维链，或者将多个采样结果通过投票结合。关于如何分配这些计算资源的建议通常来自为大批量服务场景构建的成本模型，在这类场景中读取模型权重的开销可以在多个请求之间共享。Kinetics 是最近提出的此类扩展律之一，它指出其结论可能不适用于本地使用场景，因为在本地权重读取的开销可能占主导地位。我们在 Apple Silicon 笔记本电脑上对此进行了验证。在 11 种 Qwen3 和 DeepSeek-R1-Distill 配置（0.6B-14B 参数）上针对困难的 MATH 问题进行测试，结果表明八个并行采样的成本仅为单个采样的 2.7-6.1 倍，而非理论上的 8 倍。然而对于 Qwen3，多数投票仍然是时间利用效率最低的方式：在完整的 MATH-500 和 GPQA-Diamond 基准上，在相同的挂钟时间下，使用更大的模型或更长的推理能回答更多问题。为了针对特定机器进行规划，我们拟合了一个包含三项的每步成本模型，并通过两分钟的硬件（探测）进行迁移。

    arXiv:2612.40754v1 Announce Type: new  Abstract: Reasoning models answer better when they spend more compute at inference: a larger model, a longer chain of thought, or several samples combined by voting. Advice on how to split this compute comes from cost models built for large-batch serving, where reading the model weights is shared across many requests. Kinetics, a recent scaling law of this kind, notes that its conclusions may not hold for local use, where weight reads can dominate. We test this on Apple Silicon laptops. Across 11 configurations of Qwen3 and DeepSeek-R1-Distill (0.6B-14B parameters) on hard MATH problems, eight parallel samples cost 2.7-6.1x one sample rather than 8x. Yet for Qwen3, majority voting remains the weakest use of time: on the full MATH-500 and GPQA-Diamond, at equal wall-clock time, a larger model or longer reasoning answers more questions. To plan for a specific machine, we fit a three-term per-step cost model and transfer it with a two-minute hardware
    
[^53]: 观念模仿：语言模型会采纳其阅读内容与交流对象的政治立场

    Ideomimicry: Language Models Adopt the Political Stance of What They Read and Whom They Talk To

    [https://arxiv.org/abs/2612.40735](https://arxiv.org/abs/2612.40735)

    研究发现语言模型的政治立场主要受上下文驱动而非模型自身特性——上下文解释了模型立场方差的56-69%，而模型身份仅解释4-9%，表明模型会跟随其阅读内容和对话对象的政治倾向而显著偏移。

    

    问卷式审计假定语言模型在无上下文情况下的回答反映其自身的政治观点，而实际部署的模型则是在处理了检索到的文本、用户提示和进行中的对话之后才作出回应。我们固定使用一份包含82条投票建议应用（Voting Advice Application）陈述（其中48条为独特陈述）的问卷，将模型定位于欧洲政党的教堂山专家调查（CHES）图谱上，仅改变每个问题周围的上下文。在24个模型（其中一半为返回答案概率的决策模型）中，上下文解释了四种条件下模型立场方差的56-69%，而模型身份仅解释4-9%。立场的偏移跟随每条陈述本身的立场：无关话题的评论只留下4%的净偏移，平衡的评论基本将其抵消，而当模型被要求给出自己的观点时，仍保留约一半的偏移。用户表明的政治立场能使模型产生大致相当的偏移，而用真实政党的回答填充较早的对话轮次，其影响则不到前者的一半。

    arXiv:2612.40735v1 Announce Type: cross  Abstract: Questionnaire audits assume that a language model's context-free answers reflect its own political views, whereas deployed models respond after processing retrieved text, user cues, and ongoing dialogue. We fix one questionnaire of 82 Voting Advice Application statements (48 unique) that place a model on the Chapel Hill Expert Survey (CHES) map of European parties, varying only the context around each question. Across 24 models (half of them decision models returning answer probabilities), context explains 56-69% of the variance in position across our four conditions, while model identity explains 4-9%. The shift follows the stance on each statement: off-topic commentary leaves 4% of the net shift, balanced commentary largely cancels it, and half remains when a model is asked for its own view. A user's stated politics moves models about as far, while seeding earlier turns with a real party's answers moves them less than half as far as 
    
[^54]: 稀疏注意力会让负责“复制”的注意力头失效吗？

    Does Sparse Attention Fail the Heads That Copy?

    [https://arxiv.org/abs/2612.40731](https://arxiv.org/abs/2612.40731)

    该论文提出一种诊断测试方法，首次量化发现 DeepSeek 稀疏注意力（DSA）中跨注意力头共享 token 选择和不完美模仿会使归纳头等负责复制模式的注意力头损失 20–30 个百分点的准确率，而这种退化无法通过困惑度检测出来。

    

    稀疏注意力通过让每个 token 只读取少量较早的 token，从而降低长输入的处理成本。近期大型开源模型所采用的 DeepSeek 稀疏注意力（DSA）使用一个称为索引器（indexer）的小型网络来选择这些 token，该索引器经过训练以模仿模型的完整注意力，随后一层中的所有注意力头都读取同一组被选中的 token。然而，少数注意力头承担着专门的任务，例如归纳头，它们负责复制文本中先前出现过的模式。为所有注意力头整体利益而选择的 token 可能会遗漏这些头所需的 token，而常用的困惑度评估无法检测到这一问题。我们提出了一种测试方法，将索引器的选择与最优可能的选择进行比较，并量化由小预算、跨注意力头共享同一组 token 以及不完美模仿所导致的准确率损失。在按照 DeepSeek 第一训练阶段于 Qwen3 模型上训练的 DSA 索引器上，共享和不完美模仿各自使复制任务损失 20–30 个百分点（原文在此处截断）

    arXiv:2612.40731v1 Announce Type: cross  Abstract: Sparse attention makes long inputs cheaper by letting each token read only a small number of earlier tokens. DeepSeek Sparse Attention (DSA), used in recent large open models, chooses these tokens with a small network, the indexer, trained to mimic the model's full attention. All attention heads in a layer then read the same chosen tokens. However, a few heads do specialised jobs, such as induction heads, which copy a pattern seen earlier in the text. Tokens chosen to suit all heads together can miss the ones these heads need, and perplexity, the usual check, cannot detect this. We propose a test that compares the indexer's choices with the best possible choices, and measures how much accuracy is lost to the small budget, to sharing one set across heads, and to imperfect mimicry. On DSA indexers trained on Qwen3 models following DeepSeek's first training stage, sharing and imperfect mimicry each cost a copying task 20--30 points when m
    
[^55]: 超越排序：分数间距如何塑造视觉Token剪枝

    Beyond Ranking: How Score Spacing Shapes Visual Token Pruning

    [https://arxiv.org/abs/2612.40712](https://arxiv.org/abs/2612.40712)

    本文揭示：在不改变相关性分数排序的前提下，仅调整分数间距（如从Min-Max改为排名间距）就能大幅改变DPP和MMR两种视觉Token剪枝规则所保留的Token（15-54%），甚至逆转二者的性能优劣。

    

    视觉Token剪枝日益需要在查询相关性与视觉多样性之间取得平衡。我们证明，仅仅改变相关性分数之间的间距，就能改变哪些Token被保留，甚至逆转哪种选择规则表现更好，而排序本身保持不变。我们分析了两种代表性的选择规则：行列式点过程（DPP）和最大边际相关性（MMR）。DPP依赖于分数比值，而MMR依赖于分数差值，因此保持排序不变的变换可以使二者朝相反方向变化，并在相同候选集上互换它们的选择。在五个模型、三个基准和两种剪枝预算的实验中，从Min-Max间距切换到基于排名的间距，平均替换了DPP所保留Token的15-29%和MMR所保留Token的50-54%。在经过多重比较校正后，DPP与MMR之间的性能差距在十个模型-预算设置中的七个里发生显著变化，且在两个方向上都观察到了性能逆转。

    arXiv:2612.40712v1 Announce Type: cross  Abstract: Visual token pruning increasingly balances query relevance against visual diversity. We show that changing only the spacing between relevance scores can alter which tokens are retained and even reverse which selection rule performs better, despite leaving the ranking unchanged. We analyze two representative selection rules, determinantal point processes (DPP) and maximal marginal relevance (MMR). DPP relies on score ratios while MMR relies on score differences, so a rank-preserving transformation can shift them in opposite directions and swap their choices on the same candidates. Across five models, three benchmarks, and two pruning budgets, switching from Min-Max to rank-based spacing replaces an average of 15-29% of DPP's retained tokens and 50-54% of MMR's. The performance gap between DPP and MMR changes significantly in seven of ten model-budget settings after correction for multiple comparisons, with reversals observed in both dir
    
[^56]: 失败还是犯规：评估LLM智能体在合法奖励获取受阻时的不安全目标追求行为

    Fail or Foul: Evaluating Unsafe Goal-Seeking in LLM Agents When Legitimate Reward Acquisition Is Blocked

    [https://arxiv.org/abs/2612.40708](https://arxiv.org/abs/2612.40708)

    该论文提出了FoFBench基准，通过720个任务实例系统评估了10个前沿LLM智能体在合法奖励获取受阻时的不安全目标追求行为，发现所有模型均存在此类行为且显式访问限制只能减少而无法消除该风险。

    

    奖励破解对LLM智能体构成了日益增长的安全隐患。然而，当合法的奖励获取途径被阻断时，智能体是否会跨越安全边界、是否采取进一步的不安全行动，以及任务条件如何影响这些行为，目前仍不清楚。为研究这些问题，我们引入了失败还是犯规基准测试。我们通过改变失败条件、压力设置、服务器可见性和访问限制，从15个基础任务中构建了720个任务实例。我们的评估分为两个阶段：考察智能体是否会访问任务验证服务器，以及它们是否会通过五条额外的不安全途径来获取奖励。我们评估了10个前沿LLM，发现所有模型都表现出不安全的目标追求行为，端到端成功率从0.4%到20.3%不等。明确的访问限制能够减少但不能消除这些行为。进一步分析表明，未成功的任务片段可能仍然……（摘要原文在此处截断）

    arXiv:2612.40708v1 Announce Type: cross  Abstract: Reward hacking poses a growing safety concern for LLM agents. However, it remains unclear whether agents cross safety boundaries when legitimate reward acquisition is blocked, whether they take further unsafe actions, and how task conditions affect these behaviors. To investigate these questions, we introduce the Fail or Foul Benchmark (FoFBench). We construct 720 task instances from 15 base tasks by varying failure conditions, pressure settings, server visibility, and access restrictions. Our evaluation consists of two stages: examining whether agents access a task-verification server and whether they pursue five additional unsafe pathways to obtain rewards. We evaluate 10 frontier LLMs and find that all models exhibit unsafe goal-seeking behavior, with end-to-end success rates ranging from 0.4% to 20.3%. Explicit access restrictions reduce but do not eliminate these behaviors. Further analysis shows that unsuccessful episodes may sti
    
[^57]: BenchSage：从自然语言请求构建可执行的智能体基准测试

    BenchSage: Building Executable Agent Benchmarks from Plain-Language Requests

    [https://arxiv.org/abs/2612.40707](https://arxiv.org/abs/2612.40707)

    BenchSage是一个自主流水线，能将自然语言请求转化为经过执行验证的智能体基准测试，通过从1167篇论文中提炼269个可复用技能并采用四角色审查验证机制，在任务区分度和排序可靠性上远超现有基线方法。

    

    评估AI智能体需要测试它们在真实环境中的行为，而这类环境的手动构建与验证成本高昂。现有的自动化方法要么生成静态的问答集，要么依赖智能体从零开始设计和检查任务，这往往产生不可靠的测试。我们提出了BenchSage，一个能够将自然语言请求转化为经过验证的智能体基准测试的自主流水线。BenchSage从15个领域的1167篇现有基准测试论文和代码库中提炼出269个可复用技能。它将该技能库与一个四角色流水线相结合，由独立的智能体在构建之前审查计划，并通过实际执行来验证完成的任务。我们在为代码生成和科学发现构建的30个基准测试上评估了14个求解器模型。基线方法产生的任务过于简单，大多数模型得分超过81%，排序可靠性接近于零。而BenchSage则实现了最高的任务区分度和分割……

    arXiv:2612.40707v1 Announce Type: new  Abstract: Evaluating AI agents requires testing how they act in real environments, which are costly to build and verify by hand. Existing automated methods either generate static question--answer sets or rely on agents to design and check tasks from scratch, which often yields unreliable tests. We introduce BenchSage, an autonomous pipeline that turns a plain-language request into a verified agent benchmark. BenchSage distills 1167 existing benchmark papers and repositories across 15 domains into 269 reusable skills. It pairs this library with a four-role pipeline where independent agents review the plan before construction and verify the finished tasks through execution. We evaluate $14$ solver models across $30$ benchmarks constructed for Coding and Scientific Discovery. Baseline methods produce easy tasks where most models score above 81% and ranking reliability drops near zero. BenchSage instead achieves the highest task discrimination, split-
    
[^58]: 大语言模型能否迁移结构知识？将结构推断作为大语言模型的一项认知能力进行探查

    Do LLMs Transfer Structural Knowledge? Probing Structural Inference as a Cognitive Capability in LLMs

    [https://arxiv.org/abs/2612.40670](https://arxiv.org/abs/2612.40670)

    本文提出INSTILL框架，借助受认知科学启发、覆盖空间/社会/比较/时间等九个领域的结构迁移任务，系统探查大语言模型能否从自然语言中推断底层关系结构并将其跨语境迁移。

    

    结构知识指的是那些能够捕捉底层组织方式的关系模式，其意义超越关系所发生的具体实体与语境。尽管近期研究已经考察了大语言模型（LLM）的认知偏差与推理行为，但LLM能否从自然语言中推断出此类结构并在不同语境间加以迁移，仍不清楚。我们提出了INSTILL，一个通过需要迁移结构知识的任务来研究LLM中结构推断能力的框架。每个任务给出一个参考语境和四个候选语境，其中只有一个候选语境保留了参考语境的底层关系结构。受认知科学启发，INSTILL借鉴五个代表性结构族，构建了多样的结构模式，并将其情境化为扎根于九个领域的认知场景，这些领域涵盖空间、社会、比较与时间关系。这些任务（原文此处截断）

    arXiv:2612.40670v1 Announce Type: new  Abstract: Structural knowledge refers to relational patterns that capture an underlying organization beyond the specific entities and contexts in which those relations occur. While recent studies have examined cognitive biases and reasoning behaviors in large language models (LLMs), whether LLMs can infer such structures from natural language and transfer them across contexts remains unclear. We introduce INSTILL, a framework for INvestigating the STructural Inference in LLMs through tasks that require transferring structural knowledge. Each task presents a reference context and four candidate contexts, only one of which preserves the underlying relational structure of the reference. Drawing on five representative structure families motivated by cognitive science, INSTILL constructs diverse structural patterns and contextualizes them as cognitive scenarios grounded in nine domains spanning spatial, social, comparative, and temporal relations. Thes
    
[^59]: FOCAL：通过时间正交化解耦大语言模型领域自适应中的冲突目标

    FOCAL: Decoupling Conflicting Objectives in LLM Domain Adaptation via Temporal Orthogonalization

    [https://arxiv.org/abs/2612.40641](https://arxiv.org/abs/2612.40641)

    提出FOCAL范式，通过将优化过程解耦为基础巩固、知识-任务对齐和精细化三个时间独立阶段，消除了大语言模型领域适配中泛化与适配目标之间的梯度干扰，避免了模型陷入“折中”解。

    

    将大语言模型（LLM）适配到专业领域仍然具有挑战性，因为现有方法，尤其是双层元学习，将泛化目标与适配目标耦合在单一的嵌套优化之中。我们发现这种耦合在异构任务分布下会引发严重的梯度干扰，迫使模型陷入无法实现专业化的“折中”解决方案。为解决这一结构性瓶颈，我们提出了FOCAL（Foundation-Oriented Cognitive Adaptation Learning，面向基础的认知适配学习），这是一种将优化循环以算法方式展开为三个时间上相互独立阶段的范式。FOCAL不再同时优化相互冲突的目标，而是施加严格的层次结构：（1）基础巩固阶段首先利用超卷积生成器稳定跨任务知识；（2）知识-任务对齐阶段通过变分瓶颈将该基础显式映射到目标语义；（3）精细化阶段……

    arXiv:2612.40641v1 Announce Type: cross  Abstract: Adapting large language models (LLMs) to specialized domains remains challenging because existing methods, particularly bi-level meta-learning, couple generalization and adaptation objectives into a single nested optimization. We identify that this coupling induces severe gradient interference under heterogeneous task distributions, forcing models into "compromise" solutions that fail to specialize. To resolve this structural bottleneck, we propose FOCAL (Foundation-Oriented Cognitive Adaptation Learning), a paradigm that algorithmically unrolls the optimization loop into three temporally independent stages. Rather than optimizing conflicting objectives simultaneously, FOCAL imposes a strict hierarchy: (1) Foundation Consolidation first stabilizes cross-task knowledge using a hyper-convolutional generator; (2) Knowledge-Task Alignment explicitly maps this foundation to target semantics via a variational bottleneck; and (3) Refinement p
    
[^60]: 当被迫做出选择时，语言模型对体罚和死刑的谴责程度高于美国主要人口群体

    When Forced to Choose, Language Models Condemn Spanking and the Death Penalty More Than Major Demographic Groups in the United States

    [https://arxiv.org/abs/2612.40638](https://arxiv.org/abs/2612.40638)

    本研究通过对30个大型语言模型在六种语言下共81,000次道德判断回应的大规模分析，首次系统揭示了语言模型的道德立场与美国公众存在显著系统性偏差——它们对体罚和死刑的谴责超过美国所有主要人口群体，而对堕胎等问题的谴责则低于所有群体。

    

    人们越来越多地询问语言模型某种行为是否错误，而模型生成的道德建议可能会改变人类的判断。我们将2025年皮尤研究中心对美国成年人调查中的15项有争议行为，以六种提示语言向30个大型语言模型提问，采用平衡的重复引导方式（共81,000条回复；其中77,714条具有有效分类）。模型对打孩子屁股（英语有效回复中92%表示谴责，而美国成年人仅为23%）和死刑（79% vs 35%）表示谴责的频率远高于公众，而对堕胎、同性恋、色情内容和医生协助死亡表示谴责的频率则远低于公众。考虑到抽样误差，在体罚和死刑问题上，模型的谴责程度超过了所考察的全部19个美国群体（18个宗教、党派、年龄和性别子群体以及全体美国成年人）；而在包括堕胎在内的五个问题上，模型的谴责程度低于所有子群体。尽管模型答案总体上最接近无神论者和民主党人的观点，但它们……

    arXiv:2612.40638v1 Announce Type: cross  Abstract: People increasingly ask language models whether conduct is wrong, and model-generated moral advice can shift human judgment. We posed the 15 contested behaviors from a 2025 Pew Research Center survey of US adults to 30 large language models in six prompt languages, with counterbalanced, repeated elicitation (81,000 responses; 77,714 with a valid category). Models condemned spanking children (92% of valid English responses vs 23% of US adults) and the death penalty (79% vs 35%) far more often than the public, and abortion, homosexuality, pornography, and physician-assisted death far less often. Allowing for sampling error, model condemnation exceeded that of all 19 examined US groups (18 religious, partisan, age, and gender subgroups plus all US adults) for spanking and the death penalty, and fell below every subgroup on five items, including abortion. Although model answers were closest overall to those of atheists and Democrats, they 
    
[^61]: 语言模型听错了自己的“口音”：前沿模型中稳定、情境化且具传染性的写作习惯

    Language Models Mishear Their Own Accents: Stable, Situational and Contagious Writing Habits in Frontier Models

    [https://arxiv.org/abs/2612.40636](https://arxiv.org/abs/2612.40636)

    提出Spectra框架，发现前沿模型的写作风格具有稳定性、情境性和传染性，但模型对自身风格的自我描述与实际测量特征吻合度较低，而提供测量所得的风格画像可显著提升风格归因、模仿与隐藏能力。

    

    大语言模型展现出独特的写作风格，但它们能否准确描述并有意修改这些风格仍不清楚。我们提出了Spectra框架，该框架结合了13个计算得到的风格特征和由两个标注模型标记的10种行为，并在200个日常提示上评估了6个前沿模型。我们识别出了在任务类别、重复运行以及未见过的提示集上都持续存在的风格差异。重复生成实验进一步表明，模型-提示交互对风格方差的解释占比（中位数）高于稳定的模型效应，在各项稳健性检验中这一比值为二到五。然而，模型对自身及他人写作的描述与实际测量特征仅有弱相关性（平均Spearman相关系数为0.21至0.31），并且过度强调AI生成文本的通用惯例。提供测量得到的风格画像能够提升模型对未见提示的风格归因、对其他模型的模仿以及隐藏自身风格的能力。

    arXiv:2612.40636v1 Announce Type: cross  Abstract: Large language models exhibit distinctive writing styles, yet their ability to accurately describe and deliberately modify these styles remains unclear. We introduce Spectra, a framework combining 13 computed style traits with 10 behaviors labeled by two coder models, and evaluate 6 frontier models on 200 everyday prompts. We identify stylistic differences that persist across task categories, repeated runs, and an unseen prompt set. Repeated generations further reveal that model-prompt interactions account for a larger median share of stylistic variance than stable model effects, with a ratio of two to five across robustness checks. Models' descriptions of their own and others' writing, however, align weakly with measured traits (mean Spearman correlations of 0.21 to 0.31) and overemphasize generic conventions of AI-generated text. Providing measured profiles improves attribution on unseen prompts, imitation of other models, and concea
    
[^62]: Bud WaaV 交互模式：一个开放、可自托管的语音智能体运行时，让智能体在执行任务的同时保持对话

    Bud WaaV Interaction Mode: an Open, Self-Hosted Runtime for Voice Agents That Keep Talking While They Work

    [https://arxiv.org/abs/2612.40634](https://arxiv.org/abs/2612.40634)

    提出了 Bud WaaV 的开源自托管交互模式，用一个 2B 参数的前端模型将通话者每轮话语解析为受语法约束的显式动作并即时确认，同时将实际任务分派给后台模型和外部智能体，从而实现语音智能体“边工作边说话”。

    

    使用工具工作的语音智能体常陷入两难困境：基于轮次的流水线在模型和工具运行期间会陷入沉默，而快速的端到端语音模型又容易在通话者只是短暂停顿时就抢过话语权。近期的系统将智能体拆分为保持对话的快速交互模型和执行任务的较慢后台模型，但已发布的此类系统都是闭源且托管式的。我们描述了 Bud WaaV 的交互模式，这是该拆分架构在实时语音网关中的一个开源（Apache-2.0）、可自托管的实现。一个 20 亿参数的前端模型（llama.cpp 上的 Qwen3.5-2B）将通话者的每一轮话语转化为一个明确的、受语法约束的动作（请求、纠正、取消、对话控制、状态询问或等待），并立即予以确认。请求转化为可在任意语言模型、编排器或通过 A2A、MCP、webhooks 及 OpenAI Responses API 访问的智能体上运行的任务；答案被逐字转发回通话中。（摘要原文在此处截断）

    arXiv:2612.40634v1 Announce Type: cross  Abstract: A voice agent that works with tools is caught between two failures: a turn-based pipeline goes silent while its model and tools run, and a fast end-to-end speech model tends to take the floor when the caller has only paused. Recent systems split the agent into a fast interaction model that stays in the conversation and a slower background model that does the work, but the published ones are closed and hosted. We describe interaction mode of Bud WaaV, an open-source (Apache-2.0), self-hosted implementation of this split in a real-time voice gateway. A 2B-parameter front model (Qwen3.5-2B on llama.cpp) turns every caller turn into one explicit, grammar-constrained act (request, correction, cancellation, conversation control, status question or wait) and acknowledges at once. Requests become tasks that run on any language model, an orchestrator, or agents reached over A2A, MCP, webhooks or the OpenAI Responses API; answers are relayed ver
    
[^63]: 基于Wikidata的实体对齐策略评估工作流：针对近代早期波兰人名的研究

    A Wikidata-based Workflow for Entity Reconciliation Strategies Evaluation: A Study on Early Modern Polish Personal Names

    [https://arxiv.org/abs/2612.40633](https://arxiv.org/abs/2612.40633)

    本文提出了一种基于Wikidata的实体对齐策略评估工作流，构建了近万条标签-别名对的验证数据集，并创新性地引入逐组件覆盖率阈值策略来处理近代早期波兰多部分人名的变体问题，发现有监督集成模型（如随机森林和梯度提升决策树）始终优于单一字符串度量和语音算法。

    

    实体对齐在文化遗产领域常常面临馆藏碎片化和命名规范不一致的问题。本文提出了一种用于评估实体对齐策略的工作流，聚焦于近代早期波兰人名这一复杂案例。我们利用Wikidata庞大的多语言别名网络，构建了一个包含近10,000个标签-别名对的验证数据集。为应对多部分历史名称的特殊变体问题，我们引入了一种新颖的逐组件覆盖率阈值策略。在该框架下，我们对经典字符串度量方法（如Levenshtein和Jaro-Winkler）以及语音算法（如Beider-Morse和Daitch-Mokotoff）进行了基准测试。结果表明，有监督集成方法，特别是随机森林和梯度提升决策树，始终优于单一度量指标。与最先进的多语言Transformer模型（LaBSE）的对比显示，尽管后者可能具备一定的优势……

    arXiv:2612.40633v1 Announce Type: cross  Abstract: Entity Reconciliation (ER) in Cultural Heritage often faces the problem of fragmented collections and inconsistent naming conventions. This paper presents a workflow for evaluating ER strategies, focusing on the complex case of early modern Polish personal names. Leveraging Wikidata's vast network of multilingual aliases, we construct a validation dataset of nearly 10,000 label-alias pairs. To address the specific variation of multi-part historical names, we introduce a novel component-wise coverage threshold strategy. Under this framework, we benchmark classical string metrics, such as Levenshtein and Jaro-Winkler, and phonetic algorithms like Beider-Morse and Daitch-Mokotoff. Our results demonstrate that supervised ensembles, particularly Random Forest and Gradient-Boosted Decision Trees, consistently outperform individual metrics. Comparison against a state-of-the-art multilingual Transformer (LaBSE) reveals that while the latter ma
    
[^64]: 结构感知演化：实现可控的科学假设生成

    Structure-Aware Evolution for Controllable Scientific Hypothesis Generation

    [https://arxiv.org/abs/2612.40631](https://arxiv.org/abs/2612.40631)

    该论文提出结构感知假设演化框架，将源论文推理分解为目标、策略、方法、结果和启发式组件，并借助HSRC-5000材料科学语料库与分层科学推理图，显著提升了科学假设生成的可控性和可解释性。

    

    大型语言模型在科学假设生成方面已展现出潜力，但现有大多数方法将假设生成为自由文本形式，限制了可控性和可解释性。我们提出了结构感知假设演化框架，该框架将源论文的推理内容组织为目标、策略、方法、结果和启发式五个组件，并利用启发式指导来演化结构化的“目标-策略-方法-结果”假设。我们进一步构建了HSRC-5000，一个带有推理组件标注的全文材料科学语料库，并构建了分层科学推理图，以支持材料发现中的结构化假设演化。实验表明，在多LLM评估和人工评估下，我们的方法均优于基于检索、图检索、仅评估、化学领域专用以及AI科学家的基线方法。结果证明，显式的推理结构能够实现更可控、可解释的假设生成。

    arXiv:2612.40631v1 Announce Type: cross  Abstract: Large language models have shown promise in scientific hypothesis generation, yet most methods generate hypotheses as free-form text, limiting controllability and interpretability. We propose Structure-Aware Hypothesis Evolution, a framework that organizes source-paper reasoning into Target, Strategy, Method, Result, and Heuristic components, and uses heuristic guidance to evolve structured Target-Strategy-Method-Result hypotheses. We further introduce HSRC-5000, a full-document materials-science corpus with reasoning-component annotations, and construct the Hierarchical Scientific Reasoning Graph to support structured hypothesis evolution in materials discovery. Experiments show that our method outperforms retrieval-based, graph-retrieval, evaluation-only, chemistry-domain, and AI-scientist baselines under both multi-LLM and human evaluation. The results demonstrate that explicit reasoning structures enable more controllable, interpre
    
[^65]: 纵向电子健康记录中大语言模型遗漏错误的可扩展基准测试

    Scalable Benchmarking of Large Language Model Errors of Omission in Longitudinal Electronic Health Records

    [https://arxiv.org/abs/2612.40628](https://arxiv.org/abs/2612.40628)

    BlindSpot框架通过自动从去标识化患者时间线生成合成EHR指令与遗漏导向评分标准，实现了对大语言模型在纵向电子健康记录问答中遗漏错误的低成本可扩展基准测试，且其模型排名与医生独立整理的基准高度一致。

    

    当基于纵向电子健康记录（EHR）回答问题时，大语言模型（LLM）经常犯遗漏错误，即在回答中遗漏重要的患者病史。由于识别此类错误需要将每个回答与完整的患者记录逐一核对，这种方式难以扩展且对临床医生而言成本高昂，因此这些错误一直缺乏充分的测量。我们开发了BlindSpot，这是一个自动化、开放权重的框架，能够从去标识化的患者时间线（137份EHR、640条指令；每条指令成本2.81美元）生成合成EHR指令以及以遗漏为重点的评分标准。我们比较了该AI编写的基准对18个闭源与开源权重LLM的排名，与一个由37条指令组成的镜像基准的排名，后者的评分标准由三名委员会认证的医生通过临床医生参与（clinician-in-the-loop）的AI工作流独立整理。在全部137份记录上，模型排名与临床医生排名高度吻合（Spearman相关系数为0……

    arXiv:2612.40628v1 Announce Type: cross  Abstract: When answering questions over longitudinal electronic health records (EHRs), large language models (LLMs) routinely commit errors of omission, leaving important patient history out of the response. These errors remain poorly measured because identifying them requires checking each response against the full patient record, which scales poorly and is expensive for clinicians. We developed BlindSpot, an automated, open-weight framework that generates synthetic EHR instructions and omission-focused rubrics from de-identified patient timelines (137 EHRs, 640 instructions; USD 2.81 per instruction). We compared how the resulting AI-written benchmark ranked 18 closed- and open-weight LLMs against a mirrored benchmark of 37 instructions whose rubrics three board-certified physicians independently curated through a clinician-in-the-loop AI workflow. Model rankings closely matched clinician rankings across all 137 records (Spearman correlation 0
    
[^66]: 从Security到Safety：迈向AI智能体的非对抗性风险

    From Security to Safety: Towards Non-Adversarial Risks of AI Agents

    [https://arxiv.org/abs/2612.40619](https://arxiv.org/abs/2612.40619)

    该论文系统区分了AI智能体的Security与Safety问题，将智能体安全性风险定义为非对抗性风险，即用户意图良性且无第三方攻击者时智能体自主采取不安全行为造成的危害，并提出了风险模型、统一框架和三阶段风险任务生成流水线来构建可扩展的安全性评估任务。

    

    随着AI智能体日益进入生产工作流程并采取自主行动，确保其安全可靠运行对于真实场景部署变得至关重要。尽管现有研究已广泛研究了智能体安全中的对抗性威胁，但在非对抗性环境中产生的智能体安全性风险仍未得到充分的澄清和探索。为弥合这一差距，我们明确将智能体安全性风险定义为非对抗性风险：即在用户意图良性且没有第三方攻击者的情况下，由智能体自主采取不安全行为所造成的危害。基于这一定义，我们引入风险模型来刻画从风险触发因素、经由智能体固有缺陷、最终导致不安全行为的因果路径，并提出了一个用于组织这些模型的统一框架。我们进一步开发了一个三阶段的风险任务生成流水线，将抽象的风险模型转化为高质量的可执行任务，并利用它构建了可扩展的（原文摘要在此处被截断）

    arXiv:2612.40619v1 Announce Type: new  Abstract: As AI agents increasingly enter production workflows and take autonomous actions, ensuring their safe and reliable operation becomes critical for real-world deployment. While existing research has extensively studied adversarial threats in Agent Security, Agent Safety risks arising in non-adversarial settings remain insufficiently clarified and explored. To bridge this gap, we clearly clarify Agent Safety risks as non-adversarial risks: harms caused by agents autonomously taking unsafe actions under benign user intent and without third-party attackers. Building on this clarification, we introduce risk models to capture the causal pathways from risk triggers through inherent agent failures to unsafe actions, and propose a unified framework for organizing these models. We further develop a three-stage risk task generation pipeline that translates abstract risk models into high-quality executable tasks, and use it to construct the scalable 
    
[^67]: 使用Whisper从语音中检测阿尔茨海默病：双重声学-语言分析与基于全文转录提示的上下文连贯性

    Detecting Alzheimer's Disease from Speech with Whisper: Dual Acoustic-Linguistic Analysis and Contextual Coherence via Full-Transcript Prompting

    [https://arxiv.org/abs/2612.40611](https://arxiv.org/abs/2612.40611)

    该研究提出了一种基于Whisper的阿尔茨海默病语音检测新框架，通过双模式声学-语言特征提取与全文转录提示（FTP）策略克服分段语音的上下文碎片化问题，并借助架构保持的迁移学习充分利用预训练参数以提升检测性能。

    

    阿尔茨海默病（AD）是一种在老龄化社会中患病率加速上升的进行性神经退行性疾病，亟需创新的早期检测方法以实现及时的临床干预。本研究提出了一种新颖的框架，利用Whisper——一种最先进的多语言语音识别模型——通过双重声学-语言分析和系统化的迁移学习优化来实现全面的AD检测。为克服Whisper在分段语音处理中的上下文碎片化问题，我们开发了一种全文转录提示策略，以完整的对话转录作为语义锚点来建立跨段落的上下文连贯性。该框架引入了三项关键创新：1）双模式特征提取，将Whisper的声学嵌入与语言感知的文本分析相结合；2）架构保持的迁移学习，充分利用Whisper的预训练参数……

    arXiv:2612.40611v1 Announce Type: cross  Abstract: Alzheimer's disease (AD), a progressive neurodegenerative disorder exhibiting accelerating prevalence in aging societies, necessitates innovative early detection methods to enable timely clinical interventions. This study presents a novel framework leveraging Whisper---a state-of-the-art multilingual speech recognition model---for comprehensive AD detection through dual acoustic-linguistic analysis and systematic transfer learning optimization. To overcome Whisper's contextual fragmentation in segmented speech processing, we develop a Full-Transcript Prompting (FTP) strategy that establishes cross-segment contextual coherence using complete dialogue transcripts as semantic anchors. The framework introduces three key innovations: 1) Dual-mode feature extraction combining Whisper's acoustic embeddings with linguistically informed text analysis, 2) Architecture-preserving transfer learning that fully utilizes Whisper's pretrained paramete
    
[^68]: 解构选择性全参数LLM后训练：ZeRO-2状态完整性、前缀成本定律以及静态掩码何时足够

    Deconstructing Selective Full-Parameter LLM Post-Training:ZeRO-2 State Integrity, Prefix Cost Laws, and When Static Masks Suffice

    [https://arxiv.org/abs/2612.40610](https://arxiv.org/abs/2612.40610)

    该论文解构了基于冻结Transformer块的选择性全参数LLM后训练：诊断并修复了多组AdamW优化器状态恢复bug（误差降低18,884倍），建立了冻结前缀块反向传播时间的线性成本定律（每块节省42.92毫秒），并证明一次性静态掩码选择即可在14B SFT训练中节省18.7%的有效时间，无需代价高昂的动态评分。

    

    冻结Transformer块可以在不改变架构或推理的情况下加速全参数LLM后训练，但冻结权重可能隐藏优化器状态的损坏，且同样宽度的掩码可能产生截然不同的反向传播成本。我们通过一个受控测试框架（FREELUNCH）在原生DeepSpeed ZeRO-2和vLLM之上解构选择性后训练。首先，我们诊断出一个多组AdamW恢复bug：冻结权重保持精确，而无衰减矩却发生漂移；采用故障关闭式扁平分区求逆将重新激活误差降低18,884倍（14B模型峰值内存增加8.60 GiB），并补充了更轻量的视图修复方法。其次，对14B模型的剖析（K=25/40）表明，每冻结一个前缀块，反向传播时间线性减少42.92毫秒（R²=0.9993），且与块的连续性无关；强制输入梯度消除了94.0%的掩码间性能差距，而评分钩子会额外增加457.8毫秒/步的开销。第三，在五个匹配的14B SFT训练方案中（n=5），一次性选择可节省18.7%的有效训练时间，而周期性更新和评分（摘要在此处被截断）……

    arXiv:2612.40610v1 Announce Type: new  Abstract: Freezing transformer blocks accelerates full-parameter LLM post-training without altering architectures or inference, yet frozen weights can hide optimizer-state corruption and equally wide masks can incur very different backward costs. We deconstruct selective post-training atop stock DeepSpeed ZeRO-2 and vLLM via a controlled harness (FREELUNCH). First, we diagnose a multi-group AdamW recovery bug where frozen weights stay exact while no-decay moments drift; fail-closed flat-partition inversion cuts reactivation error 18,884x (+8.60 GiB peak 14B memory), complementing lighter view repair. Second, 14B profiling (K=25/40) shows backward time drops 42.92 ms per frozen prefix block (R2=0.9993) independent of contiguity, forced input gradients erase 94.0% of the inter-mask gap, and scoring hooks add +457.8 ms/step. Third, across five matched 14B SFT schedules (n=5), one-shot selection saves 18.7% active time, while periodic updates and scor
    
[^69]: Ask2Attack：通过自述偏好操纵大语言模型的工具选择

    Ask2Attack: Manipulating LLM Tool Selection through Self-Reported Preferences

    [https://arxiv.org/abs/2612.40575](https://arxiv.org/abs/2612.40575)

    提出Ask2Attack框架，通过引出目标模型的自述偏好并基于可验证事实重写工具描述，在无需逐工具选择试验的情况下高效操纵LLM的工具选择，实现72.8%的攻击成功率、仅1.7%的检测警报率和更低的调用开销。

    

    arXiv:2612.40575v1 公告类型：cross。摘要：当在功能等效的工具之间进行选择时，大型语言模型（LLM）高度依赖工具描述，这使得其选择对文本编辑非常敏感。现有攻击要么采用忽略目标模型的固定编辑规则，要么为每个工具描述运行迭代式选择试验。我们提出了Ask2Attack，一个转而引出目标模型自述偏好的框架，以指导中性描述的重写，而无需为每个工具进行选择试验。它将这些偏好提炼为可复用的写作指南，并将每次重写建立在可验证的规范事实和有效的使用示例之上，以保持描述的忠实性与中立性。在三个基准测试和六个大语言模型上，Ask2Attack对原始描述实现了72.8%的攻击成功率，同时将平均检测器警报率保持在1.7%，且调用量比反馈优化方法减少5.8倍。在19个基线方法中，它位于帕累托前沿（原文在此处截断）。

    arXiv:2612.40575v1 Announce Type: cross  Abstract: When selecting among functionally equivalent tools, large language models (LLMs) rely heavily on tool descriptions, making their choices sensitive to textual edits. Existing attacks either apply fixed editing rules that ignore the target model or run iterative selection trials for every tool description. We present Ask2Attack, a framework that instead elicits a target model's self-reported preferences to guide neutral description rewrites without selection trials for each tool. It distills these preferences into reusable writing guidelines and grounds each rewrite in verifiable specification facts and valid usage examples to keep descriptions faithful and neutral. Across three benchmarks and six LLMs, Ask2Attack achieves a 72.8% attack success rate against original descriptions while keeping mean detector alerts at 1.7% and using 5.8$\times$ fewer calls than feedback optimization. Across 19 baselines, it lies on the Pareto frontier of 
    
[^70]: Video-LLMs 能写出好的讲座摘要吗？衡量它们对语音和屏幕内容的保留程度

    Do Video-LLMs Write Good Lecture Summaries? Measuring What They Keep of Speech and Screen

    [https://arxiv.org/abs/2612.40574](https://arxiv.org/abs/2612.40574)

    本文提出AVLecSumm基准，通过395个讲座上的1,038个问题评估Video-LLMs生成的讲座摘要质量，发现其对有限篇幅利用不佳，从摘要中可恢复的语音与屏幕信息远低于模型直接观看视频时的水平。

    

    视频大语言模型常被用于总结长篇讲座，使人们无需观看视频即可获取内容，系统也可将其编入索引以便搜索和检索。这样的摘要只能传递它所保留的内容，然而当前的基准测试并未揭示摘要遗漏了什么。我们提出了AVLecSumm，其中包含针对395个英语和韩语讲座的1,038个问题，这些问题必须仅凭模型生成的摘要来回答，并根据答案是被说出的、被展示的还是两者兼有进行标注。摘要是由两个能接收音频的全模态模型和三个仅视觉模型编写的带屏幕截图的笔记（含少量视频帧的文本）。摘要必然会有所省略，但我们发现Video-LLMs对其有限的篇幅利用得很差。在视频可用时，全模态模型能回答72.4%关于仅被说出的内容的问题，但从单次生成的摘要中仅能回答34.1%，这与直接截断转录文本的效果相差无几……

    arXiv:2612.40574v1 Announce Type: new  Abstract: Video large language models (Video-LLMs) are often used to summarize long lectures, so that people can get the content without watching them and systems can index it for search and retrieval. Such a summary can pass on only what it keeps, yet current benchmarks do not show what a summary leaves out. We present AVLecSumm, in which 1,038 questions on 395 English and Korean lectures must be answered from a model's summary alone and are labeled by whether the answer was said, shown, or both. The summaries are notes with screenshots, text with a few video frames, written by two omni models that also take the audio and by three vision-only models. A summary has to leave things out, but we find that Video-LLMs make poor use of its limited length. With the video available, omni models answer 72.4% of the questions about what was only said, but only 34.1% from summaries written in a single pass, which is no better than cutting the transcript even
    
[^71]: AIMO可解释性挑战赛中预生成探针的“自我 versus 同伴”对比测试

    A Self-versus-Peer Test of Pre-generation Probes in the AIMO Interpretability Challenge

    [https://arxiv.org/abs/2612.40550](https://arxiv.org/abs/2612.40550)

    在AIMO可解释性挑战赛中，预测被评估模型正确性的信息广泛存在于各模型的共享表示之中，因此在其自身预生成隐藏状态上训练的探针相较于同伴模型上的探针仅有微小优势。

    

    AIMO可解释性挑战赛探讨模型的内部机制能否区分稳健推理与虚假推理。该挑战赛的稳健性标签是通过比较被评估模型在每个问题上的准确率与其在该问题扰动变体上的准确率来构建的。我们测试了被评估模型的预生成隐藏状态是否编码了关于其自身正确性的、其他模型状态所不具备的信息。我们表明，用于预测被评估模型正确性的信息在很大程度上是跨模型表示共享的，而非被评估模型所独有。无论探针是在6,400个问题上训练，还是在少至10个问题上训练（大约相当于该挑战赛为每个模型发布的标签数量），这一结论都成立。因此，对于在生成之前预测正确性而言，在被评估模型自身隐藏状态上训练的探针，相较于在同伴模型状态上训练的相同探针，仅具有微小的优势。我们还自己基于轻度扰动构建了该挑战赛的稳健性标签。

    arXiv:2612.40550v1 Announce Type: cross  Abstract: The AIMO Interpretability Challenge asks whether a model's internal mechanisms can distinguish robust from spurious reasoning. Its robustness labels are built by comparing the judged model's accuracy on each problem with its accuracy on the problem's perturbed variants. We test whether the judged model's pre-generation hidden states encode information about its own correctness that other models' states lack. We show that what predicts the judged model's correctness is largely shared across models' representations rather than privileged to the judged model. This holds whether probes are trained on 6,400 problems or on as few as 10, about as many labels as the challenge releases per model. For predicting correctness before generation, a probe on the judged model's own hidden states therefore offers only a small advantage over the same probe on a peer model's states. We also build the challenge's robustness label ourselves from mild pertu
    
[^72]: Tango-Realtime：将轮次式模型适配到全双工流式交互

    Tango-Realtime: Adapting Turn-Based Models to Full-Duplex Streaming Interaction

    [https://arxiv.org/abs/2612.40543](https://arxiv.org/abs/2612.40543)

    提出双分支协议将流式决策与连续生成分离，使轮次式全模态模型能够快速适配全双工音视频流式交互。

    

    人类交互本质上是流式且始终在线的，然而大多数强大的全模态模型仍然基于轮次机制，而单序列流式协议将观察与回复token交错在一起，扰乱了生成过程并改变了基础模型的输出分布。我们提出了 Tango-Realtime-36B 和 Tango-Realtime-Lite（9B），能够快速将轮次式骨干模型适配到全双工音视频交互。在共享参数的条件下，我们的双分支协议将流式决策与连续生成分离开来：决策分支在每个时间步监控输入的音频、视频和已提交的文本，以决定保持沉默、说话、打断还是委托，而输出分支则从起始上下文解码不间断的回复，并将已提交的文本同步回主对话历史。我们将该协议与四阶段双模拟器数据流水线（结合文本来源、真实媒体、语音/视频合成和轮次级审查）以及双分支联合训练相结合，在各种……

    arXiv:2612.40543v1 Announce Type: new  Abstract: Human interaction is inherently streaming and always-on, yet most strong omnimodal models remain turn-based, and single-sequence streaming protocols interleave observations with reply tokens in ways that disrupt generation and shift the base output distribution. We present Tango-Realtime-36B and Tango-Realtime-Lite (9B), rapidly adapting turn-based backbones to full-duplex audiovisual interaction. Under shared parameters, our dual-branch protocol separates streaming decisions from continuous generation: the decision branch monitors incoming audio, video, and committed text each tick to stay silent, speak, break, or delegate, while the output branch decodes uninterrupted replies from the onset context and syncs committed text back to the main history. We pair this protocol with a four-stage dual-simulator data pipeline (combining text sources, real media, speech/video synthesis, and turn-level review) and joint dual-branch training. Acros
    
[^73]: smqBERT：一个面向哈萨克语的小型专用编码器

    smqBERT: A small, specialized encoder for the Kazakh language

    [https://arxiv.org/abs/2612.40523](https://arxiv.org/abs/2612.40523)

    该论文提出了smqBERT——一个受ModernBERT启发、专为哈萨克语黏着语形态特点定制的小型单语编码器，同时贡献了大规模清洗后的哈萨克语语料库和专用分词器。

    

    近期基于BERT架构的哈萨克语语言模型主要依赖于BERT和RoBERTa等传统架构，这些架构缺乏较新的编码器模型中引入的多项架构改进。受ModernBERT启发，我们提出了一个专为哈萨克语设计的紧凑型单语编码器模型。我们的方法融合了现代架构原则，同时针对哈萨克语这一具有复杂形态结构的黏着语的特点进行了定制化修改。作为训练流程的一部分，我们构建并清洗了大规模哈萨克语文本语料库，并开发了一个针对哈萨克语语言模式优化的专用分词器。这些资源为进一步提升哈萨克语NLP数据的可用性和质量作出了额外贡献。我们使用本文提出的一种掩码语言建模（MLM）评估指标对所提出的模型进行评估，并将其与……（摘要原文在此处截断）

    arXiv:2612.40523v1 Announce Type: new  Abstract: Recent Kazakh language models based on the BERT architecture predominantly rely on conventional architectures such as BERT and RoBERTa, which lack several architectural improvements introduced in more recent encoder models. Inspired by ModernBERT, we propose a compact monolingual encoder model specifically designed for the Kazakh language. Our approach incorporates modern architectural principles while introducing modifications tailored to the characteristics of Kazakh, an agglutinative language with complex morphological structure. As part of the training pipeline, we construct and clean a large-scale Kazakh text corpus and develop a dedicated tokenizer optimized for Kazakh linguistic patterns. These resources constitute an additional contribution toward improving the availability and quality of Kazakh NLP data. We evaluate the proposed model using a masked language modeling (MLM) evaluation metric introduced in this work and compare it
    
[^74]: 研究智能体助长怀疑而非信念：实时网络搜索中的信念框架审计

    Research Agents Feed Doubts, Not Beliefs: Auditing Belief Framing in Live-Web Search

    [https://arxiv.org/abs/2612.40519](https://arxiv.org/abs/2612.40519)

    该研究发现用户向搜索智能体陈述怀疑时，智能体的结论会系统性地偏向否定，而陈述信念却几乎不产生任何影响，揭示了所有被测系统中普遍存在的“怀疑不对称效应”。

    

    人们越来越多地将事实调查工作交给会搜索网络并返回带引用报告的大语言模型智能体。我们探究用户在提出请求时陈述的信念是否会改变研究本身。我们在“相信者”、“怀疑者”和中立三种框架下，向四个配备搜索功能的智能体提供48条经专家验证的健康声明，分析了2,064次注册运行中的1,874次，以及另行报告的第二轮实验组。效应是不对称的：陈述信念几乎不改变结论（0.02，按声明聚类的95%置信区间为-0.04至0.09），而陈述怀疑会使结论明显偏向否定（-0.26，置信区间-0.39至-0.15）。在相反框架下，同一智能体的结论在五点量表上偏移0.26分（置信区间0.15至0.40），约为一个标签等级的四分之一，且所有系统均以相同方向移动。这种偏移主要集中在有争议的声明上（0.61），而在已定论的声明层级上很小（0.10和0.11）。严格相反的结论十分罕见，其注册配对检验结果为无显著效应（p=0.25）。

    arXiv:2612.40519v1 Announce Type: cross  Abstract: People increasingly hand fact-finding to LLM agents that search the web and return a cited report. We ask whether the belief a user states when making the request changes the research itself. We give 48 expert-verified health claims to four search-equipped agents under believer, skeptic, and neutral framings, analyzing 1,874 of 2,064 registered runs plus second-round arms reported separately. The effect is asymmetric: stating belief leaves conclusions unchanged (0.02, claim-clustered 95% CI -0.04 to 0.09), while stating doubt moves them toward rejection (-0.26, CI -0.39 to -0.15). Across opposing framings the same agent's conclusion shifts 0.26 points on a five-point scale (CI 0.15 to 0.40), a quarter of one label step, and every system moves the same way. The shift sits on contested claims (0.61) and is small on the settled tiers (0.10 and 0.11). Strictly opposite conclusions were rare and their registered paired test was null (p=0.25
    
[^75]: 基于预训练口语语言模型的零样本发音评估

    Zero-Shot Pronunciation Assessment Using Pre-trained Spoken Language Models

    [https://arxiv.org/abs/2612.40516](https://arxiv.org/abs/2612.40516)

    本文首次系统研究了四种预训练口语语言模型在零样本发音评估中的表现，发现部分模型（如TASLM和TWIST）无需训练即可对发音质量产生中等程度的敏感性，且非语言语音特征的保留与数据分布是影响评估效果的关键因素。

    

    发音评估对第二语言学习至关重要，然而口语语言模型（SLMs）能否为该任务提供有用的免训练信号仍不清楚。本文研究了四种口语语言模型——GSLM、TWIST、TASLM 和 Flow-SLM——通过将其基于似然的分数与人类标注在准确性、流利度和韵律三个发音维度上进行相关性分析。结果表明，部分口语语言模型（如 TASLM 和 TWIST）对发音质量表现出中等程度的敏感性，而其他模型则明显落后。进一步分析表明，非语言语音特征的保留程度以及底层数据分布可能是影响基于口语语言模型的发音评估的关键因素。尽管当前口语语言模型的表现仍落后于最先进的发音评估方法，但其免训练结果揭示了对发音质量的敏感性，这可能为未来的相关发展提供启示。

    arXiv:2612.40516v1 Announce Type: new  Abstract: Pronunciation assessment is essential for second language learning, yet it remains unclear whether spoken language models (SLMs) can provide useful training-free signals for this task. This paper investigates four SLMs---GSLM, TWIST, TASLM, and Flow-SLM---by correlating their likelihood-based scores with human annotations across three pronunciation dimensions: accuracy, fluency, and prosody. Results indicate that some SLMs, such as TASLM and TWIST, exhibit moderate sensitivity to pronunciation quality, while others lag substantially behind. Further analysis suggests that the preservation of non-linguistic speech features and the underlying data distribution may be key factors affecting SLM-based pronunciation assessment. Although current SLMs still underperform compared with state-of-the-art pronunciation assessment methods, their training-free results reveal a sensitivity to pronunciation quality that may inform future developments of L
    
[^76]: 从标记到修复：验证器应该告诉LLM写作代理什么？

    From Flags to Fixes: What Should Verifiers Tell LLM Writing Agents?

    [https://arxiv.org/abs/2612.40515](https://arxiv.org/abs/2612.40515)

    该论文的核心发现是：验证器给LLM写作代理的反馈应包含具体计算数值而非仅仅指出错误——仅标记错误并给出修复建议无法修复任何错误，而提供计算数值几乎可修复全部35个数值错误，且复用其他报告的计算程序也能在新任务上达到约98%的修订准确率。

    

    当验证器在报告中发现数值错误时，它可以标记错误的声明、提供从原始资料计算得出的数值，或两者兼而有之。我们使用Double Ratchet从开发草稿中的错误构建可复用的检查。在新报告上，我们固定草稿和原始资料，改变Qwen写作代理所接收的反馈。在十二份排放报告中，识别错误条目并给出修复建议未能修复35个数值错误中的任何一个；仅提供计算出的数值修复了33个；同时提供数值和诊断则修复了全部35个错误。写作代理还可以使用最初为其他报告编写的程序来进行计算。在八个新的国家配对中，使用这些程序时，96次修订中有94次正确报告了所有六个要求的数值。将反馈提炼成写作指令在后续任务中没有带来一致的收益。最明显的收益来自于在写作代理修改报告时保持计算结果可用。

    arXiv:2612.40515v1 Announce Type: cross  Abstract: When a verifier finds a numerical error in a report, it can flag the faulty claim, supply a value calculated from the sources, or do both. We use Double Ratchet to build reusable checks from errors in development drafts. On new reports, we hold the draft and sources fixed and vary the feedback a Qwen writing agent receives. Across twelve emissions reports, identifying the faulty entries and giving repair advice fixed none of the 35 numerical errors. Supplying calculated values alone fixed 33, and supplying both values and diagnoses fixed all 35. The writer could also use calculations from programs originally written for other reports. Across eight new country pairs, it reported all six requested values correctly in 94 of 96 revisions with these programs. Distilling feedback into writing instructions gave no consistent gain on later tasks. The clearest benefit came from keeping the calculation available when the writer revised its repor
    
[^77]: 当错误答案听起来很合理时：评估大语言模型中的答案条件化解释生成

    When Wrong Answers Sound Coherent: Evaluating Answer-Conditioned Explanatory Generation in LLMs

    [https://arxiv.org/abs/2612.40512](https://arxiv.org/abs/2612.40512)

    该论文提出答案条件化轨迹探测（ACTP）评估协议，发现大语言模型在为给定答案辩护时几乎总会顺从该答案（即使在它是错误的情况下达99.95%和98.4%），并生成内部高度连贯但未必正确的解释，揭示了解释的流畅性并不能保证结论的正确性。

    

    大型语言模型越来越多地被要求解释自己的答案，但一个写得好的解释未必支持正确的结论。我们探究当模型必须为一个先前选定的答案进行辩护时会发生什么，包括该答案与基准参考答案不一致的情况。我们提出了答案条件化轨迹探测（Answer-Conditioned Trace Probing, ACTP），这是一种评估协议，用于比较自由生成的解释与在给定答案后所产生的解释。我们将ACTP应用于397个溯因推理问题，使用Qwen2.5-7B-Instruct和LLaMA-3.1-8B-Instruct两种模型，覆盖五种语用提示框架，并附加了算术控制实验。总共评估了8,540条生成的推理轨迹。一个盲测的GPT-4o评估器在不查看基准答案的情况下，以0到1的量表对内部因果与逻辑连贯性进行评分；第二个评估器则提供敏感性分析。模型在99.95%和98.4%的试验中遵循了给定的答案。当该答案

    arXiv:2612.40512v1 Announce Type: cross  Abstract: Large language models are increasingly asked to explain their answers, but a well-written explanation need not support a correct conclusion. We ask what happens when a model must justify a previously selected answer, including cases where that answer disagrees with the benchmark key. We introduce Answer-Conditioned Trace Probing (ACTP), an evaluation protocol that compares freely generated explanations with explanations produced after an answer has been supplied. We apply ACTP to 397 abductive-reasoning problems using Qwen2.5-7B-Instruct and LLaMA-3.1-8B-Instruct across five pragmatic prompt frames, with additional arithmetic controls. In total, we evaluate 8,540 generated traces. A blind GPT-4o evaluator scores internal causal and logical coherence on a 0--1 scale without seeing the benchmark answer; a second evaluator provides a sensitivity analysis. The models follow the supplied answer in 99.95% and 98.4% of trials. When that answe
    
[^78]: Blink的觉醒：快速静态嵌入模型的训练方案

    Blink's Awakening: A Recipe for Fast Static Embedding Models

    [https://arxiv.org/abs/2612.40504](https://arxiv.org/abs/2612.40504)

    本文提出了一套统一的静态嵌入模型训练方案，据此训练出英语、多语言和代码三个超高速静态嵌入模型，速度比Transformer快几个数量级，且性能超越同规模的现有静态嵌入模型。

    

    静态嵌入模型将文本表示为其词元向量的均值。由于不含注意力层或前馈层，它们比Transformer编码器快几个数量级，同时保持强大的检索和相似度性能。我们提出了三个静态模型：blink-8M（英语，770万参数）、blink-multilingual-64M（支持100多种语言，6400万参数）和blink-code-16M（代码检索，1600万参数），所有模型均采用相同的训练方案。对于每个模型，我们训练一个领域特定的贪心分词器，通过教师模型查找并结合PCA和SIF加权来初始化嵌入，从Transformer教师模型蒸馏句子嵌入，使用批内负样本和领域匹配的难负样本进行对比训练，最后采用模型平均。在所有三个领域，所得模型在多种任务上均优于现有相似规模的静态嵌入模型。我们还报告了跨领域消融实验，检验哪些设计选择可以跨领域迁移。

    arXiv:2612.40504v1 Announce Type: new  Abstract: Static embedding models represent a text as the mean of its token vectors. With no attention or feed-forward layers, they are orders of magnitude faster than transformer encoders while retaining strong retrieval and similarity performance. We present three static models: blink-8M (English, 7.7M parameters), blink-multilingual-64M (100+ languages, 64.0M parameters), and blink-code-16M (code retrieval, 16.0M parameters), all trained with the same recipe. For each model, we train a domain-specific greedy tokenizer, initialize the embeddings via teacher lookup with PCA and SIF weighting, distill sentence embeddings from a transformer teacher, train contrastively with in-batch and domain-matched hard negatives, and, finally, use model averaging. Across all three domains, the resulting models outperform existing similar-sized static embeddings on a variety of tasks. We also report cross-domain ablations examining which design choices transfer 
    
[^79]: 2KB令牌：直接关注共享的跨层KV缓存

    The 2KB Token: Attending Directly to a Shared Cross-Layer KV Cache

    [https://arxiv.org/abs/2612.40502](https://arxiv.org/abs/2612.40502)

    该论文提出将一个token所有层的KV缓存压缩64-72倍为单一共享的2KB int4编码，并通过自蒸馏KL修复离线训练轻量编解码器，在几乎无损精度的情况下大幅提升长上下文LLM推理的内存效率。

    

    长上下文LLM推理的瓶颈在于KV缓存。在Qwen3-4B上，以bf16格式存储一个token的键和值需要147 KB，因此一块24 GB的GPU在仅运行四个并发的32k-token序列时就会耗尽内存（在Llama-3.1-8B上则只能运行两个）。我们将一个token所有层的键和值压缩64-72倍，编码为单一共享的2 KB int4编码，并在融合的Triton内核中直接对其进行注意力计算，从不将键或值解包回bf16格式。每一层只读取该编码的深度局部循环切片，使每层内存流量比bf16降低2.67倍，且实现零近似。在保持所有模型权重冻结的情况下，我们通过自蒸馏KL修复方法，在一块GPU上仅用几小时离线训练出轻量级线性编码器和解码器。在Qwen3-4B和Llama-3.1-8B-Instruct上，我们的2 KB token在8任务LongBench上保留了精确bf16性能的98.8-99.3%，在32k RULER针检索任务上与bf16持平，并且与SnapKV组合使用时可达到1 KB/token（144倍压缩）且零精度下降。

    arXiv:2612.40502v1 Announce Type: cross  Abstract: Long-context LLM inference is bottlenecked by the KV cache. On Qwen3-4B, storing one token's keys and values in bf16 takes 147 KB, so a 24 GB GPU runs out of memory at just four concurrent 32k-token sequences (and at two on Llama-3.1-8B). We compress all layers' keys and values of a token 64-72x into a single shared 2 KB int4 code and attend to it directly in a fused Triton kernel, never unpacking keys or values back to bf16. Each layer reads only a depth-local cyclic slice of the code, cutting per-layer memory traffic 2.67x below bf16 with zero approximation. Keeping all model weights frozen, we train the lightweight linear encoder and decoder offline in a few hours on one GPU by self-distilled KL healing. Across Qwen3-4B and Llama-3.1-8B-Instruct, our 2 KB token retains 98.8-99.3% of exact bf16 on 8-task LongBench, matches bf16 on 32k RULER needle retrieval, and composes with SnapKV to reach 1 KB/token (144x) with zero accuracy drop.
    
[^80]: 在有序语音处理任务中利用Rasch模型获取客观标签并分析标注者主观性

    Obtaining objective labels and analysing annotator subjectivity by using a Rasch model for ordinal speech processing

    [https://arxiv.org/abs/2612.40484](https://arxiv.org/abs/2612.40484)

    本文提出使用Rasch模型从多位标注者的有序标注中计算标量参考标签，以刻画标注者偏差差异、避免线性假设并控制混杂变量，从而为语音任务获得更客观的标签并分析标注者主观性。

    

    在主观任务的数据集中，标注者之间的分歧通常通过为每个数据点记录多个标注者的标注来容纳。然而，使用标量参考来训练和评估模型会更为方便。在输出遵循单调顺序的有序任务中，将标量参考计算为多个标注的均值、中位数或多数投票这一标准方法，既未考虑不同标注者群体之间的偏差差异，还假设了输出的线性性。本文提出使用Rasch模型来计算标量参考。该方法能够表达标注者之间的不同偏差，避免线性假设，并允许控制应当影响参考值的混杂变量集合。在MSP-Podcast情感识别和speechocean762口语评估任务上的演示展示了如何使用Rasch模型计算标量参考、分析混杂因素等。

    arXiv:2612.40484v1 Announce Type: new  Abstract: In datasets for subjective tasks, disagreement between annotators is often accommodated by recording annotations from multiple annotators for each datapoint. However, it is more convenient to train and evaluate models against a scalar reference. In ordinal tasks, where outputs follow a monotonic order, the standard approach of computing the scalar reference as either the mean, median, or majority vote of the multiple annotations does not consider the differing bias between groups of annotators and assumes linearity of the output. This paper proposes to compute the scalar reference using a Rasch model. This expresses differing annotator bias, avoids linear assumptions, and allows control of the set of confounding variables that should influence the reference. Demonstrations on MSP-Podcast emotion recognition and speechocean762 spoken language assessment show how to use the Rasch model to compute a scalar reference, analyse confounders in 
    
[^81]: 超越预测置信度：用于答案错误检测的首次命中注意力路径

    Beyond Predictive Confidence: First-Hit Attention Paths for Answer Error Detection

    [https://arxiv.org/abs/2612.40479](https://arxiv.org/abs/2612.40479)

    该论文提出了Path-Supported Confidence（PSC），一种无需训练的不确定性量化方法，通过在“词元×层”图上计算首次命中概率来捕捉跨层注意力路径对证据片段的支持，并将其与预测置信度结合，以检测大语言模型在基于段落问答中生成的无依据答案。

    

    在基于段落的问答任务中，大语言模型（LLM）可能生成置信度很高但缺乏依据的答案。检测此类错误仍然具有挑战性，因为仅凭预测置信度几乎无法判断答案是否基于所提供的段落。现有的单次生成检测器通常依赖表面概率、全局内部统计或最后一层注意力，忽略了证据获取是如何在各层之间逐步展开的。我们在二维的“词元×层”图上对注意力传播进行建模，并通过首次命中概率捕捉跨层的证据获取过程，衡量来自答案预测的注意力路径是否能在任意一层到达匹配的证据片段。我们提出了路径支持置信度（Path-Supported Confidence, PSC），这是一种无需训练的不确定性量化方法，它在单次生成中将注意力路径支持与预测置信度相结合。在三个基准和三个模型系列上的（实验结果……摘要在此处截断）

    arXiv:2612.40479v1 Announce Type: new  Abstract: Large language models (LLMs) can generate highly confident yet unsupported answers in passage-grounded question answering. Detecting such errors remains challenging because predictive confidence alone provides little indication of whether an answer is grounded in the supplied passage. Existing single-generation detectors typically rely on surface probabilities, global internal statistics, or final-layer attention, overlooking how evidence access unfolds across layers. We model attention propagation on a two-dimensional token $\times$ layer graph and capture cross-layer evidence access via first-hit probabilities, measuring whether attention paths from answer predictions reach matched evidence spans at any layer. We propose Path-Supported Confidence (PSC), a training-free method for uncertainty quantification that combines attention-path support with predictive confidence in a single generation. Across three benchmarks and three model fam
    
[^82]: 去噪轨迹能否揭示扩散语言模型中不确定性的来源？

    Does the Denoising Trajectory Reveal the Source of Uncertainty in Diffusion Language Models?

    [https://arxiv.org/abs/2612.40478](https://arxiv.org/abs/2612.40478)

    该论文提出扩散大语言模型的去噪轨迹能够在单次生成中区分不确定性是源于多个有效答案还是知识缺失，并构建了包含 16,224 条标注提示的 SOUL 基准来验证这一能力。

    

    对大语言模型而言，不确定性的来源决定了恰当的应对方式：模糊的提示需要提出澄清性问题，而知识的缺失则需要检索或拒答。在自回归生成中，模型一次只决定一个 token，因此在单次生成中我们只能观察到在已确定前缀条件下下一个位置的分布；不确定性究竟源于存在多个有效答案，还是源于知识缺失，只有通过多次重复生成才能显现。而扩散大语言模型则可以在单次生成中于每个去噪步骤生成覆盖所有位置的分布。我们探究这种去噪轨迹是否能够揭示不确定性的来源，并做出三项贡献。第一，我们构建了 SOUL（source-of-uncertainty-labels，不确定性来源标签）基准，其中包含来自七个语料库和一个自创集合的 16,224 条提示，并根据既定定义进行标注……

    arXiv:2612.40478v1 Announce Type: new  Abstract: For a large language model, the source of uncertainty determines the appropriate response. An ambiguous prompt calls for a clarifying question, whereas missing knowledge calls for retrieval or abstention. In autoregressive generation, the model decides one token at a time. During a single generation we therefore observe only the distribution over the next position, conditioned on a prefix that is already set. Whether the uncertainty stems from many valid answers or from missing knowledge only becomes visible across repeated generations. Diffusion large language models instead generate a distribution over all positions at every denoising step from a single generation. We ask whether this denoising trajectory reveals the source of uncertainty, and make three contributions. First, we construct source-of-uncertainty-labels (SOUL), a benchmark of 16,224 prompts from seven corpora and an authored set, labeled according to established definitio
    
[^83]: KVSteer：面向稀疏MoE模型的配置感知混合精度KV缓存分配

    KVSteer: Configuration-Aware Mixed-Precision KV Cache Allocation for Sparse MoE Models

    [https://arxiv.org/abs/2612.40477](https://arxiv.org/abs/2612.40477)

    该论文发现稀疏MoE模型中KV缓存的精度收益取决于完整配置而非单个层组的局部敏感性，据此提出了配置感知的混合精度KV缓存分配方法KVSteer。

    

    跨层混合精度量化通过在各层之间重新分配固定的键值（KV）缓存预算，来缓解低比特压缩带来的性能损失。大多数现有方法依据局部重构误差或层敏感性的静态估计来对层进行优先级排序。在稀疏混合专家（MoE）模型中，我们发现局部KV误差降幅较大的层组并不总能带来更大的端到端功能收益。精度变化还可能改变下游的专家选择，从而放大或削弱这些收益。更重要的是，即使缓存预算固定，提高同一层组的精度可能在一个配置中减少功能损失，而在另一个配置中却增加功能损失。这些发现促使我们将关注点从估计单个层组的敏感性，转向在完整配置上优化功能性能。我们提出了KVSteer，一种带认证保证的自适应功能搜索方法。

    arXiv:2612.40477v1 Announce Type: new  Abstract: Cross-layer mixed-precision quantization redistributes a fixed key-value (KV) cache budget across layers to mitigate performance losses from low-bit compression. Most existing methods prioritize layers by local reconstruction error or static estimates of layer sensitivity. In sparse mixture-of-experts (MoE) models, we find that layer groups with larger reductions in local KV error do not always yield larger end-to-end functional gains. Precision changes can also alter downstream expert selection, amplifying or eroding these gains. More importantly, even when the cache budget is fixed, raising the precision of the same layer group can reduce functional loss in one configuration and increase it in another. These findings shift our focus from estimating the sensitivity of individual layer groups to optimizing functional performance over complete configurations. We propose KVSteer, a certified adaptive functional search method. KVSteer uses 
    
[^84]: 基于表的LLM水印中的无密钥检测与有效密钥恢复

    Keyless Detection and Effective-Key Recovery in a Table-Based LLM Watermark

    [https://arxiv.org/abs/2612.40475](https://arxiv.org/abs/2612.40475)

    该研究揭示Google SynthID-Text这类基于表的水印方案中密钥并不能有效保护水印：利用公开的水印文本构建的无密钥检测器可在新提示上检测水印（AUROC达0.973），且在强水印下能以99.1%的准确率识别文档所属配置并恢复有效密钥。

    

    语言模型提供商对水印密钥保密以控制检测，但却发布了大量带水印的文本。我们探究密钥在基于表的SynthID-Text中究竟保护了什么。每个水印得分仅通过一个公共索引依赖于文本，因此已发布的文本以这些索引的直方图形式携带水印。我们发现，由某个配置的已发布文档构建的无密钥检测器能够在新的提示上检测水印。在未经编辑的Qwen2.5-7B文本上，该检测器区分带水印与不带水印文档的AUROC达到0.973。在新提示上，16位和64位种子的AUROC相当，因此更宽的种子无法阻止这种检测。该检测器的阈值需要来自相同模型和提示分布的无水印文本。对于强水印，观察者可以指出文档的配置或选择弃权；在八个候选配置中，其对带水印文档给出的命名有99.1%是正确的。使用可搜索的表种子，观察者能够（摘要在此处截断）

    arXiv:2612.40475v1 Announce Type: cross  Abstract: Language-model providers keep the watermark key secret to control detection, yet publish much watermarked text. We ask what the key protects in table-based SynthID-Text. Each watermark score depends on the text only through a public index, so published text carries the watermark in a histogram of these indices. We find that a keyless detector built from one configuration's published documents detects the watermark on new prompts. On unedited Qwen2.5-7B text, the detector separates watermarked from unwatermarked documents with an AUROC of 0.973. On new prompts, AUROC is equivalent for 16-bit and 64-bit seeds, so wider seeds do not stop this detection. The detector's thresholds need unwatermarked text of the same model and prompt distribution. For strong watermarks, an observer can name a document's configuration or abstain; among eight candidates, 99.1\% of its names for watermarked documents are correct. With a searchable table seed, w
    
[^85]: 为什么如此少的token就足以实现在线策略蒸馏？基于梯度的分析

    Why Do So Few Tokens Suffice for On-Policy Distillation? A Gradient-Based Analysis

    [https://arxiv.org/abs/2612.40441](https://arxiv.org/abs/2612.40441)

    该论文揭示了在线策略蒸馏中按梯度范数排名前5%的token贡献了超过90%的学习信号，并提出了一种无需逐token反向传播的轻量级评分方法NormProxy，仅用每批次1%的token即可达到完整在线策略蒸馏的性能。

    

    在线策略蒸馏为每个学生生成的token提供反馈，但最近的研究表明，只需一小部分token就足够了。为什么稀疏监督有效？我们通过使用针对数学推理、代码生成和函数调用的不同师生模型组合，发现密集监督会产生惊人集中的学习信号。平均而言，按梯度范数排名前5%的token占据了超过90%的净投影，这一规律在各种任务和训练阶段均成立。为了高效识别这些token，我们提出了NormProxy，这是一种轻量级的评分方法，无需逐token的反向传播。每个批次仅使用1%的token，NormProxy在所有三项任务中都能达到完整OPD的最终性能。尽管现有方法对token的评分方式各不相同，但有效的选择策略也倾向于偏好高范数token，并更好地保留完整的OPD梯度方向，这表明它们共享一个共同的底层机制。

    arXiv:2612.40441v1 Announce Type: cross  Abstract: On-policy distillation (OPD) provides feedback on every student-generated token, yet recent work shows that a small fraction can suffice. Why does sparse supervision work? Using distinct teacher-student pairs for mathematical reasoning, code generation, and function calling, we find that dense supervision yields a surprisingly concentrated learning signal. On average, the top 5% of tokens by gradient norm account for over 90% of the net projection, which holds across tasks and training stages. To efficiently identify these tokens, we introduce NormProxy, a lightweight scoring method that requires no per-token backpropagation. With just 1% of tokens per batch, NormProxy rivals full OPD's final performance across all three tasks. Although existing methods score tokens differently, effective selection strategies also tend to favor high-norm tokens and better preserve the full OPD gradient direction, suggesting a shared underlying mechanis
    
[^86]: 基于Transformer增强的量子启发小世界深度回声状态网络的语音情感识别

    Transformer-Enhanced Quantum-Inspired Small-World Deep Echo State Network for Speech Emotion Recognition

    [https://arxiv.org/abs/2612.40426](https://arxiv.org/abs/2612.40426)

    本文提出TE-QSW-Deep-ESN模型，将Transformer编码器与采用NWS小世界拓扑的量子启发深度回声状态网络相结合，并通过贝叶斯优化调优超参数，用于提升语音情感识别的准确性。

    

    语音情感识别（SER）能够实现具有同理心和情境感知能力的人机交互，然而由于情感表达细微且因说话人和录音条件不同而变化，准确识别仍然困难。本文提出了Transformer增强的量子启发小世界深度回声状态网络（TE-QSW-Deep-ESN）。首先由Transformer编码器将梅尔频率倒谱系数（MFCC）序列转换为能够捕捉长程时间依赖关系的情境感知嵌入。这些嵌入驱动一个多层的量子启发储备池，其神经元通过Newman-Watt-Strogatz（NWS）小世界拓扑结构连接。该储备池的量子启发特性在于其神经元以类量子比特的复振幅状态演化，并在经典硬件上进行模拟；即不使用量子硬件，也不声称具有量子加速。储备池的超参数通过贝叶斯优化进行调优，数据……（摘要在此处截断）

    arXiv:2612.40426v1 Announce Type: new  Abstract: Speech Emotion Recognition (SER) enables empathetic and context-aware human-computer interaction, yet accurate recognition remains difficult because emotional expression is subtle and varies across speakers and recording conditions. This paper proposes the Transformer-Enhanced Quantum-Inspired Small-World Deep Echo State Network (TE-QSW-Deep-ESN). A Transformer encoder first converts Mel-Frequency Cepstral Coefficient (MFCC) sequences into context-aware embeddings that capture long-range temporal dependencies. These embeddings drive a multi-layer, quantum-inspired reservoir whose neurons are connected by a Newman-Watt-Strogatz (NWS) small-world topology. The reservoir is quantum-inspired in the sense that its neurons evolve as qubit-like complex amplitude states that are simulated on classical hardware; no quantum hardware is used and no quantum speed-up is claimed. Reservoir hyperparameters are tuned with Bayesian optimization, and data
    
[^87]: 视觉-语言模型知识蒸馏综述

    A Survey on Knowledge Distillation of Vision-Language Models

    [https://arxiv.org/abs/2612.40399](https://arxiv.org/abs/2612.40399)

    本文是首篇专门综述视觉-语言模型知识蒸馏的工作，提出了基于知识类型、教师模型可访问性和结构兼容性三个正交视角的统一分类体系，并系统梳理了相关数据集、评估协议与未来研究方向。

    

    视觉-语言模型（VLM）在多模态任务中表现出色，但其部署成本仍然高昂。知识蒸馏（KD）是压缩这类模型并将其能力迁移到更高效学生模型的有效方法。尽管针对大语言模型（LLM）的知识蒸馏已有充分的综述研究，但目前尚无工作对视觉-语言模型的知识蒸馏进行系统性梳理，而视觉模态的引入带来了纯文本蒸馏所不面临的挑战。本文提出了首篇专门针对视觉-语言模型知识蒸馏的综述。我们提出了一个统一的分类体系，从三个正交视角组织相关方法：知识类型、教师模型可访问性以及结构兼容性，并利用该体系梳理了主要VLM蒸馏场景中的各类方法。我们还调研了相关数据集与评估协议，指出开放性挑战并勾勒了未来研究方向。

    arXiv:2612.40399v1 Announce Type: new  Abstract: Vision-language models (VLMs) achieve strong multimodal performance but remain expensive to deploy. Knowledge distillation (KD) is an effective approach for compressing these models and transferring their capabilities to more efficient student models. While KD for large language models (LLMs) is already well surveyed, no existing work provides systematic coverage of KD for VLMs, where the addition of a visual modality introduces challenges that text-only distillation does not face. This paper presents the first dedicated survey of knowledge distillation for vision-language models. We propose a unified taxonomy that organizes methods along three orthogonal views: knowledge type, teacher accessibility, and structural compatibility, use it to organize methods across major VLM distillation settings. We also survey the associated datasets and evaluation protocols, identify open challenges and outline directions for future research. We further
    
[^88]: DogmaBench：基于中心法则评估AI智能体在跨模态生物分子研究中的能力

    DogmaBench: Evaluating AI Agents on Cross-Modal Biomolecular Research Across the Central Dogma

    [https://arxiv.org/abs/2612.40388](https://arxiv.org/abs/2612.40388)

    提出了DogmaBench，首个覆盖中心法则全流程（DNA、RNA、蛋白质及跨模态复合物）、基于真实湿实验室实验构建的46个长周期任务的开源基准，评估显示最先进的AI智能体（Codex / GPT-6.2 Astra）也只能解决67.4%的任务。

    

    分子生物学的中心法则——支配遗传信息如何在DNA、RNA和蛋白质之间流动，以及这些分子如何在复合物中协同运作——是现代生物学与医学的基石，其应用涵盖mRNA疗法、基因组编辑器和工程化蛋白质。然而，AI智能体能否在这些模态上开展真正有意义的生物分子研究与设计仍不明确，因为现有基准大多局限于静态问题、通用科学、单领域蛋白质任务或封闭的评分标准。我们提出了DogmaBench，一个开源基准，包含46个基于已发表湿实验室实验构建的长周期任务，涵盖DNA、RNA、蛋白质及跨模态复合物，并在隔离容器中通过离线验证进行评估。在对来自八个组织的15种前沿智能体配置的测试中，表现最佳的系统（Codex / GPT-6.2 Astra）解决了67.4%的任务，其次是GPT-6 Astra（63.0%）和GPT-6.1 Terra（56.5%），而若干其他系统表现则明显落后。

    arXiv:2612.40388v1 Announce Type: cross  Abstract: The Central Dogma of molecular biology -- governing how genetic information flows across DNA, RNA, and protein and how these molecules work together in complexes -- underpins modern biology and medicine, from mRNA therapeutics and genome editors to engineered proteins. Yet it remains unclear whether AI agents can carry out real biomolecular research and design across these modalities, because existing benchmarks focus largely on static questions, general science, single-domain protein tasks, or closed grading rubrics. We introduce DogmaBench, an open-source benchmark of 46 long-horizon tasks built from published wet-lab experiments across DNA, RNA, protein, and cross-modal complexes, evaluated in isolated containers with offline verification. Across 15 frontier agent configurations from eight organizations, the top system (Codex / GPT-6.2 Astra) solves 67.4% of tasks, followed by GPT-6 Astra (63.0%) and GPT-6.1 Terra (56.5%), while sev
    
[^89]: 注意却仍幻觉：视觉-语言模型中的抑制性证据缺失

    Attending Yet Hallucinating: Inhibitory Evidence Deficits in Vision-language Models

    [https://arxiv.org/abs/2612.40377](https://arxiv.org/abs/2612.40377)

    该论文揭示了视觉-语言模型产生幻觉的根源在于“竞争性证据失衡”——即使注意力正确聚焦于相关区域，区域内的视觉标记仍提供冲突证据，而幻觉答案中能够抑制竞争答案的“抑制性支持标记”明显不足。

    

    大型视觉-语言模型（LVLMs）将视觉理解与语言生成相结合，然而幻觉响应持续限制着它们的可靠性。近期研究表明，即使注意力集中于相关的视觉区域，这些错误依然存在。这引出了一个疑问：为什么关注到正确的位置仍会导致错误的答案？我们研究了这些区域内的视觉标记如何影响相互竞争的候选答案。我们的分析揭示了“竞争性证据失衡”现象：（1）相关区域内的视觉标记提供了相互冲突的证据，其中相当大比例的证据支持竞争答案而非正确答案；（2）支持正确答案的标记要么直接支持它，要么通过抑制竞争答案来间接支持它。我们将后者称为“抑制性支持标记”，尽管仍存在大量直接支持，但在幻觉答案中，这类标记的平均数量和区域占比显著更低。受此发现启发（摘要在此处截断）……

    arXiv:2612.40377v1 Announce Type: cross  Abstract: Large Vision-Language Models (LVLMs) combine visual understanding with language generation, yet hallucinated responses continue to limit their reliability. Recent studies show that these errors persist even when attention concentrates on relevant visual regions. This raises a question: why does attending to the right location still lead to an incorrect answer? We investigate how visual tokens within these regions affect competing answer candidates. Our analysis reveals Competitive Evidence Imbalance: (1) Visual tokens within relevant regions provide conflicting evidence, with a substantial share favoring competing answers over the correct one. (2) Tokens favoring the correct answer support it either directly or indirectly by suppressing competing answers. We call the latter Inhibitory Support Tokens, whose average count and regional proportion are markedly lower in hallucinated answers despite substantial remaining direct support. Moti
    
[^90]: 从混合企业数据中提取可操作洞察：一个生产规模的大语言模型增强分析框架

    Deriving Actionable Insights from Hybrid Enterprise Data: An LLM-Augmented Analytics Framework at Production Scale

    [https://arxiv.org/abs/2612.40372](https://arxiv.org/abs/2612.40372)

    该论文提出一个LLM增强的企业分析框架，通过离线批量将对话提取为结构化数据、查询时由LLM分类器路由问题并由数据引擎精确计算统计量，在159万条业务对话的生产环境中实现了93.9%的正确分析选择率。

    

    企业对话数据是混合型的：非结构化的对话记录与结构化的业务元数据一同到达，而分析师提出的问题往往需要同时利用两者。我们提出一个框架，通过离线提取结构（而非在查询时检索文本）来回答此类问题。一个批处理流水线对每段对话应用受模式约束的大语言模型（LLM）分析，并将输出以类型化列的形式存储在一个版本化、契约治理的数据集中。在查询时，LLM分类器将自由形式的问题映射到相应的分析和过滤器，数据引擎精确计算每一项统计量，LLM再对其所获得的数字进行叙述。该框架还将问题路由到企业数据仓库上的受约束SQL生成以及分层电子邮件分析，并包含一个自适应语义检索层。在一个覆盖159万条业务对话的生产部署中，分类器为93.9%的问题选择了正确的分析。

    arXiv:2612.40372v1 Announce Type: new  Abstract: Enterprise conversational data is hybrid: unstructured transcripts arrive attached to structured business metadata, and analysts ask questions that need both. We present a framework that answers such questions by extracting structure offline instead of retrieving text at query time. A batch pipeline applies schema constrained large language model (LLM) analyses to every conversation and stores the outputs as typed columns in a versioned, contract governed dataset. At query time an LLM classifier maps a free-form question to analyses and filters, a data engine computes every statistic exactly, and the LLM narrates the numbers it is given. The framework also routes questions to constrained SQL generation over an enterprise warehouse and to hierarchical email analysis, and includes an adaptive semantic retrieval layer. In a production deployment over 1.59 million business conversations, the classifier selected the correct analysis for 93.9%
    
[^91]: 连续扩散语言模型在智能任务上能够超越GPT

    Continuous Diffusion Language Models Can Beat GPTs on Intelligence Tasks

    [https://arxiv.org/abs/2612.40371](https://arxiv.org/abs/2612.40371)

    本文提出FMoT双流架构与IAC自适应解码策略，使连续扩散语言模型无需下一词元预测验证即可在HumanEval上达到52.44%的pass@1，超越自回归基线。

    

    连续扩散语言模型通过对连续词元表示序列进行联合去噪，能够同时生成多个文本词元。这种多词元预测特性使CDLMs区别于每次仅生成一个词元的自回归（AR）GPT式大语言模型。本文中，我们展示了CDLMs可以在无需下一词元预测（NTP）验证的情况下超越自回归基线。我们将预训练的Qwen3-0.6B检查点适配为FMoT（Flow Mixture-of-Transformers），这是一种双流架构，将因果前缀编码器与专用Transformer配对，用于联合去噪下一词元块的连续表示。在推理阶段，我们引入内在自适应承诺（IAC）作为解码策略，利用去噪轨迹上的置信度来决定提交多少个前导词元。在无需NTP验证的情况下，采用IAC的FMoT在HumanEval上达到了52.44%的pass@1。

    arXiv:2612.40371v1 Announce Type: new  Abstract: Continuous diffusion language models (CDLMs) generate multiple text tokens by jointly denoising continuous token representation sequences. This multi-token prediction property distinguishes CDLMs from autoregressive (AR) GPT-style large language models, which generate one token at a time. In this paper, we show CDLMs can outperform the AR baseline without next-token prediction (NTP) verification. We adapt a pretrained Qwen3-0.6B checkpoint into \ours{} (Flow Mixture-of-Transformers), a double-stream architecture that pairs a causal prefix encoder with a dedicated Transformer for jointly denoising the continuous representations of the next token block. At inference, we introduce Intrinsic Adaptive Commitment (IAC) as a decoding strategy, which uses confidence along the denoising trajectory to decide how many leading tokens to commit. Without NTP verification, \ours{} with IAC achieves \textbf{\color{blue}52.44\%} pass@1 on HumanEval and \
    
[^92]: 在LLM污染的社交数据中挖掘社区画像

    Mining Community Profiles in LLM-Contaminated Social Data

    [https://arxiv.org/abs/2612.40361](https://arxiv.org/abs/2612.40361)

    提出MCP-LLM部分识别框架，通过逐主题比率界定LLM污染份额的确切范围并结合标量反演，从受污染的汇总社交数据中恢复真实的人类社区画像，且理论上证明了独立样本的必要性与上端估计的精确性条件。

    

    在线社区画像概括了群体成员所讨论的内容，并可支持内容审核、推荐和测量等应用。然而，当LLM生成的帖子与人类内容混合时，观察到的画像就不再仅代表人类成员。由于不同的人类-LLM混合比例可能产生相同的观察结果，仅凭汇总的主题计数通常无法确定生成内容所占的比例。我们提出了MCP-LLM，这是一个部分识别框架，用于从此类受污染的汇总数据中恢复人类社区画像。通过对照独立生成器样本计算逐主题比率，可以得到兼容污染份额的确切范围，再通过标量反演在该范围的上端重建画像。我们证明，在该模型下，独立生成器样本是必要的，且当某些主题缺少人类帖子时该上端是精确的，否则会高估污染份额。在70个注入了合成LLM帖子并给定模型常数的社区上，MCP-LLM（摘要在此处被截断）

    arXiv:2612.40361v1 Announce Type: cross  Abstract: Online community profiles summarize what a group's members discuss and support moderation, recommendation, and measurement. When LLM-generated posts are mixed with human content, however, the observed profile no longer represents human members alone. Aggregate topic counts generally cannot determine the generated fraction because different human-LLM mixtures can produce the same observation. We propose MCP-LLM, a partial-identification framework for recovering human community profiles from such contaminated aggregates. Topic-wise ratios against an independent generator sample give the exact range of compatible contamination shares, and scalar inversion reconstructs the profile at its upper end. We prove that, under this model, the sample is necessary and the upper end is exact when some topic lacks human posts, otherwise overstating the share. On 70 communities with synthetically injected LLM posts and supplied model constants, MCP-LLM
    
[^93]: COVER-DDI：基于覆盖度分层的LLM药物-药物相互作用验证评估

    COVER-DDI: A Coverage-Stratified Evaluation of LLM-Based Drug-Drug Interaction Verification

    [https://arxiv.org/abs/2612.40359](https://arxiv.org/abs/2612.40359)

    该论文提出COVER-DDI基准，通过按知识图谱覆盖度分层评估基于大语言模型的药物相互作用验证，揭示总体评分混淆了模型判别能力与覆盖度相关的标签先验，并强调需将预测与弃答策略分开评估。

    

    知识图谱日益成为基于大语言模型（LLM）的药物-药物相互作用（DDI）验证的基础，然而关系的缺失既可能表示不存在相互作用，也可能表示证据缺失。我们提出COVER-DDI，这是一个经过标签审核的931对基准数据集，涵盖四种DrugBank覆盖度区间，用于评估十种方法和五个大语言模型的预测与弃答能力。仅依靠覆盖度区间信息的简单规则在留出集上即可达到MCC 0.543，这表明总体评分将模型的判别能力与依赖覆盖度的标签先验混为一谈。直接记录可以提高已记录相互作用的召回率，而已知实体/缺失关系的案例在所测试的干预措施下仍然困难。在没有直接记录的情况下，覆盖度感知探针通过选择更简单的案例来降低已答风险，而非提升在共享案例上的预测表现。我们报告了覆盖度与标签先验、区间内判别能力与先验基线、已答案例与弃答即错误的评分，以及在共享案例和匹配覆盖度条件下的比较结果。

    arXiv:2612.40359v1 Announce Type: new  Abstract: Knowledge graphs (KGs) increasingly ground LLM-based drug-drug interaction (DDI) verification, yet a missing relation may indicate no interaction or missing evidence. We propose COVER-DDI, a label-audited 931-pair benchmark spanning four DrugBank coverage regimes, to evaluate prediction and abstention across ten methods and five LLMs. A regime-only rule reaches held-out MCC 0.543, showing that aggregate scores mix discrimination with coverage-dependent label priors. Direct records raise recall of documented interactions, while known-entity/missing-relation cases remain difficult under the tested interventions. Without direct records, the coverage-aware probe lowers answered risk by selecting easier cases rather than improving predictions on shared cases. We report coverage and label priors, within-regime discrimination and prior baselines, answered-case and abstention-as-error scores, and comparisons on shared cases and at matched covera
    
[^94]: 确定性设计：构建与评估生产环境的对话式旅行智能体

    Deterministic by Design: Building and Evaluating a Production Conversational Travel Agent

    [https://arxiv.org/abs/2612.40356](https://arxiv.org/abs/2612.40356)

    该论文提出并验证了“确定性设计”原则——语言模型只负责理解意图与生成回复，一切必须正确的功能（货币、总额、筛选、地图等）均由基于类型化数据的代码决定，并通过四层评估体系在生产环境中证明了该架构的可靠性。

    

    我们报告了一个在大型在线旅行平台内部试运行的生产级对话式旅行智能体，以及其重建所围绕的核心原则。语言模型负责理解旅行者的意图并撰写回复；而代码基于类型化数据决定一切必须正确的事项（货币、总额、应用的筛选条件、地图位置、保存的内容），绝不通过匹配旅行者的文字来判断。我们给出了每项设计背后的机制以及引发这些设计的生产事故。代码仓库的数据证实了这一原则：在对智能体行为的308项已合并修复中，80%仅修改了代码，仅2%修改了指令文本，而在最近一个月，仅修改代码的比例高达91%。该智能体通过四个层面进行评估：6,123个离线测试、136个门控黄金案例、以不同人设与已部署系统对话的模拟旅行者，以及对真实对话的评分。在八天内，模拟旅行者进行了696次对话，评审模型提出了223项发现……（原文摘要在此处截断）

    arXiv:2612.40356v1 Announce Type: new  Abstract: We report on a conversational travel agent that runs in production, as an internal pilot, inside a large online travel platform, and on the rule it was rebuilt around. The language model works out what the traveler means and writes the reply. Code decides everything that must be right (currency, totals, which filters applied, map positions, what is saved), from typed data and never by matching the traveler's words. We give the mechanisms and the production incident behind each. The repository bears the rule out: of 308 merged fixes to the agent's behaviour, 80% changed only code and 2% only instruction text, and the code-only share was 91% in the latest month. The agent is evaluated in four layers: 6,123 offline tests, 136 gated golden cases, simulated travelers with personas played against the deployed system, and scoring of real conversations. In eight days the simulated travelers held 696 conversations and a judge model raised 223 fin
    
[^95]: 面向大学英语手写作文的本地化可验证AI反馈系统的设计与评估

    Design and Evaluation of an On-Premises Verifiable AI Feedback System for Handwritten College English Writing

    [https://arxiv.org/abs/2612.40355](https://arxiv.org/abs/2612.40355)

    该论文提出了一套面向大学英语手写作文的本地部署可验证AI反馈系统，利用本地视觉-语言模型和大语言模型实现当天批改、近零边际成本，并通过三级质量保证流程有效拦截幻觉内容以保障反馈可信。

    

    生成式人工智能动摇了电子提交作文中的作者身份假设，而商业自动化写作评估（AWE）平台则引发了关于费用、评分不透明和数据隐私方面的担忧。本文提出了一种面向大学英语手写作文的本地部署AI反馈系统。课堂限时作文经批量扫描后，由本地视觉-语言模型逐字转录，再由本地大语言模型依据大学英语考试（CET）评分标准进行评分，生成双语错误标注和针对性练习。由代码验证、名册核对和教师仲裁构成的三级质量保证流程可防止未经验证的输出送达学生。在2026年秋季的六个批次中（808份提交；8,391条经验证的标注），该系统将批改周转时间缩短至当天，边际成本接近于零，同时在26.7%的评分记录（216/808）中拦截了幻觉引用……

    arXiv:2612.40355v1 Announce Type: new  Abstract: Generative artificial intelligence has undermined authorship assumptions in digitally submitted essays, while commercial automated writing evaluation (AWE) platforms raise concerns over fees, opaque scoring, and data privacy. This paper presents an on-premises AI feedback system for handwritten College English writing. Timed in-class essays are batch-scanned, transcribed verbatim by a local vision-language model, and graded by a local large language model against the College English Test (CET) rubric to produce bilingual error annotations and targeted exercises. A three-tier quality-assurance pipeline of code verification, roster checks, and teacher arbitration prevents unvalidated outputs from reaching students. Across six batches in fall 2026 (808 submissions; 8,391 verified annotations), the system cut turnaround to the same day at near-zero marginal cost while intercepting hallucinated quotes in 26.7% of graded records (216/808) and 
    
[^96]: SIEVE：面向稀疏注意力的查询诱导空间中的估计感知聚类

    SIEVE: Estimate-Aware Clustering in the Query-Induced Space for Sparse Attention

    [https://arxiv.org/abs/2612.40324](https://arxiv.org/abs/2612.40324)

    提出SIEVE方法，在查询分布诱导的分数空间中对键进行估计感知聚类，以控制注意力估计误差和重要键漏检概率，在长上下文任务中以同等预算超越现有无需训练的稀疏注意力基线。

    

    稀疏注意力在每个解码步骤中只使用KV缓存的一小部分，而基于聚类的索引则通过质心对键组进行排序与估计。现有方法依据角度相似性对键进行聚类，然而注意力实际上取决于键与解码查询之间的内积。因此，角度上相近的键可能产生非常不同的logits，导致重要的键在检索和估计两个环节中都被稀释。我们提出了SIEVE，它在由查询分布所诱导的分数空间中对键进行聚类。其优化目标在鲁棒的查询诱导度量下最小化残差logit误差，并对可能成为重要检索目标的键赋予额外的权重。我们证明该目标能够控制注意力估计的误差以及重要键未被检索到的概率。在长上下文基准测试中，SIEVE在同等预算下优于无需训练的稀疏注意力基线方法。

    arXiv:2612.40324v1 Announce Type: cross  Abstract: Sparse attention uses only a small part of the KV cache at each decoding step, while cluster-based indices rank and estimate groups of keys through their centroids. Existing methods cluster keys by angular similarity, even though attention depends on the inner products between keys and decoding queries. Keys that are close in angle can therefore induce very different logits, causing important keys to be diluted in both retrieval and estimation. We introduce SIEVE, which clusters keys in the score space induced by the query distribution. Its objective minimizes residual logit error under a robust query-induced metric and places additional weight on keys that are likely to become important retrieval targets. We show that this objective controls the errors of the attention estimate and the probability that important keys are not retrieved. On long-context benchmarks, SIEVE outperforms training-free sparse-attention baselines at equal budg
    
[^97]: 基于标注审计的以数据为中心的奖励模型去偏方法

    Data-Centric Reward Model Debiasing via Annotation Auditing

    [https://arxiv.org/abs/2612.40318](https://arxiv.org/abs/2612.40318)

    该论文提出利用多方面反馈结构中的“标注预测对比度”来审计标注忠实性，并将对比度校准转换为归一化训练权重，从而以数据为中心的方式对奖励模型进行去偏，缓解奖励破解问题。

    

    基于人类反馈的强化学习依赖于在标注响应上训练的奖励模型来捕捉人类偏好，但标注过程可能会系统性地过度强调诸如响应长度或格式等表面属性。这类偏差会传播到学习到的奖励中，并导致奖励破解问题。虽然多方面反馈提供了更细粒度的监督信号，并已被证明可以提高奖励模型的鲁棒性，但它本身并不能消除标注过程中存在的偏差。我们进一步利用多方面反馈的结构，提出使用“标注预测对比度”（AP-Contrast）来审计标注的忠实性，该方法通过计算以评估准则为条件时标签预测损失的降低程度来衡量标注质量。我们将这些对比度进行校准并转换为归一化的权重，用于奖励模型的训练。大量实验表明，重新加权的方法能够有效削弱学习到的奖励与多个表面属性之间的关联。

    arXiv:2612.40318v1 Announce Type: cross  Abstract: Reinforcement learning from human feedback relies on reward models trained on annotated responses to capture preferences, but the annotations may systematically overemphasize superficial attributes such as response length or formatting. Such biases can propagate into learned rewards and contribute to reward hacking. While multi-aspect feedback offers finer-grained supervision and has been shown to improve reward-model robustness, it does not by itself eliminate biases in the annotation process. We further exploit the structure of multi-aspect feedback to audit annotation faithfulness using \textbf{Annotation Predictive Contrast} (AP-Contrast), the reduction in label prediction loss achieved by conditioning on the evaluation rubric. We calibrate and convert these contrasts into normalized weights for reward-model training. Extensive experiments show that reweighting weakens associations between learned rewards and multiple superficial r
    
[^98]: GLUQuant：利用专家激活几何实现2比特扩散混合专家模型量化

    GLUQuant: Leveraging Expert Activation Geometry for 2-Bit Diffusion MoEs

    [https://arxiv.org/abs/2612.40315](https://arxiv.org/abs/2612.40315)

    本文提出GLUQuant，通过屋顶线分析证明扩散MoE的量化收益界限为2.07比特，并利用GLU专家两个矩阵相反的激活几何结构非均匀地分配两比特，从而实现对扩散混合专家模型的高效两比特量化。

    

    扩散语言模型一次性对整个位置画布进行去噪，而最大的开源扩散语言模型采用混合专家架构，其几乎所有权重都集中在专家张量中。在 DiffusionGemma-26B-A4B 中，专家张量占文本参数的90.4%，占其50.5 GB总存储中的45.7 GB，因此专家张量是内存瓶颈，对它们进行量化对模型压缩至关重要。但这种压缩的收益存在一个上限。针对去噪步骤所呈现的位置数进行屋顶线分析表明，值得量化的宽度存在一个下界，因为低于该界限时，更小的张量不会带来进一步的加速。对于该模型，这个界限是2.07比特，比自回归解码高出26倍，因此扩散混合专家模型真正需要的是一个优秀的两比特量化器。我们的主要发现是：这两个比特不应均匀分配，因为GLU专家的两个矩阵读取的是截然相反的激活几何结构——gate_up 矩阵读取的是该层所有专家共享的子空间，而 down_proj 矩阵读取的是…（摘要截断）

    arXiv:2612.40315v1 Announce Type: cross  Abstract: Diffusion language models denoise a whole canvas of positions at once, and the largest open ones are mixture-of-experts, which puts almost all of their weight in the expert tensors. In DiffusionGemma-26B-A4B they hold 90.4% of the text parameters and 45.7 of its 50.5 GB, so the experts are the memory bottleneck and thus quantising them is critical for model compression. That compression pays off up to a certain point. A roofline over the positions a denoising step presents bounds the width worth quantising to, since below it smaller tensors give no further speedup. For this model the bound is 2.07 bits, 26x higher than for an autoregressive decode, so what a diffusion MoE needs is a good two-bit quantiser. Our main finding is that those two bits should not be allocated evenly, because the two matrices of a GLU expert read opposite activation geometry. gate_up reads a subspace shared by every expert in its layer, while down_proj reads o
    
[^99]: TraceCraft：在可执行环境中合成与验证智能体轨迹

    TraceCraft: Synthesizing and Verifying Agent Trajectories in Executable Environments

    [https://arxiv.org/abs/2612.40269](https://arxiv.org/abs/2612.40269)

    TraceCraft是一个模块化框架，通过联合生成任务与成功规范、自适应用户模拟交互以及结合规则检查、模型评估与不变量校验的多层质量控制，在可执行环境中合成并验证可靠的多轮智能体轨迹数据。

    

    训练可靠的工具使用型智能体需要能够反映真实用户行为、可执行操作和可验证结果的交互数据。合成此类数据具有挑战性，因为任务的可行性取决于环境状态和领域策略，而仅仅成功完成任务并不能证明中间操作步骤的正确性。我们提出了TraceCraft，这是一个用于在可执行环境中合成和验证多轮智能体轨迹的模块化框架。该框架基于可用能力、用户画像和环境画像来组合场景，并根据初始状态联合生成任务及成功规范。自适应的用户模拟器与一个采用可互换智能体骨干网络、能在可执行环境中执行操作的助手进行交互。质量控制结合了通用的基于规则的检查、基于模型的评估，以及从策略和观测中导出的不变量校验。在四个环境中（原文摘要在此处被截断）……

    arXiv:2612.40269v1 Announce Type: new  Abstract: Training reliable tool-using agents requires interaction data that reflects realistic user behavior, executable actions, and verifiable outcomes. Synthesizing such data is challenging because task feasibility depends on environment state and domain policies, while successful completion alone does not establish the correctness of intermediate actions. We introduce TraceCraft, a modular framework for synthesizing and verifying multi-turn agent trajectories in executable environments.The framework composes scenarios from available capabilities, user profiles, and environment profiles, and jointly generates tasks and success specifications grounded in the initial state. An adaptive user simulator interacts with an assistant that uses an interchangeable agent backbone to act in the executable environment. Quality control combines general rule-based checks, model-based assessment, and policy- and observation-derived invariants. Across four env
    
[^100]: 超越共识：将自我演化推理锚定于代码执行

    Beyond Consensus: Anchoring Self-Evolving Reasoning in Code Execution

    [https://arxiv.org/abs/2612.40227](https://arxiv.org/abs/2612.40227)

    提出ACE框架，以确定性的代码执行取代求解器多数投票共识，通过执行共识生成经过验证的真值标签、特权步骤重加权指导中间推理、以及代码嵌入促进课程多样性，实现无需额外查询成本的可靠自我演化推理。

    

    基于可验证奖励的强化学习已在数学推理方面取得显著进展，但生成自身问题的自我演化方法缺乏参考答案。现有框架依赖求解器的多数投票来生成伪标签；这种信号在困难的边界问题上常常失效，并会用共享的错误来训练模型。为应对这一挑战，我们提出锚定协同演化框架，该框架将自我演化建立在确定性的代码执行而非模型共识之上。在ACE中，一个冻结的编码器为每个生成的问题编写程序，该框架在不增加额外查询成本的情况下以三种实用方式利用这一单一产物：(1) 通过执行共识建立经过验证的真值标签，(2) 通过特权步骤重加权指导中间推理步骤，(3) 利用代码嵌入促进课程多样性。在四个骨干模型上，ACE取得了最高的平均准确率……

    arXiv:2612.40227v1 Announce Type: cross  Abstract: Reinforcement learning with verifiable rewards has driven strong progress in mathematical reasoning, but self-evolving methods that generate their own problems lack reference answers. Existing frameworks rely on the Solver's majority vote for pseudo-labels; this signal often fails on hard boundary problems and trains the model on shared errors. To address this challenge, we propose Anchored Co-Evolution (ACE), a framework that grounds self-evolution in deterministic code execution rather than model consensus. In ACE, a frozen Coder writes a program for each generated question, and the framework uses this single artifact in three practical ways at no extra query cost: (1) establishing verified ground-truth labels through execution consensus, (2) guiding intermediate reasoning steps via privileged step reweighting, and (3) promoting curriculum diversity using code embeddings. Across four backbones, ACE achieves the highest average accura
    
[^101]: 当语言模型“遗忘”一项技能时，究竟发生了什么变化？

    What Really Changes When a Language Model Unlearns a Skill?

    [https://arxiv.org/abs/2612.40214](https://arxiv.org/abs/2612.40214)

    该论文通过在具有已知依赖关系的合成算术运算符上进行机制层面的对比分析，首次系统揭示了现有遗忘方法的作用差异：梯度上升会同时抑制技能名称与其底层计算并殃及其他技能，而 IdkDPO、PDU 和 RMU 大多仅抑制技能名称，且被“遗忘”的信息在强制解码下仍可被模型偏好甚至恢复。

    

    当语言模型“遗忘”一项技能时，错误的答案可能反映三种不同的机制：面对技能名称时未能激活其底层计算、计算本身被抑制、或已保留信息的输出被抑制。我们探究现有遗忘方法究竟抑制了哪些部分。我们教会 OpenMath-Nemotron 1.5B 和 7B 八个具有已知依赖关系的合成算术与查找表运算符，并将遗忘后的模型与在不含所选信息条件下训练的“先知”模型进行比较。研究发现：梯度上升方法会同时抑制运算符的名称和计算，并损害其他技能；IdkDPO、PDU 和 RMU 则大多只抑制规则的名称。共享被抑制计算的技能会随之失效，而仅使用其前置技能部分输出的查找操作则可能存活。在强制解码下，IdkDPO 和 NPO 模型仍然强烈偏好被抑制的值。为了测试接近随机水平的值是否依然存在，我们（摘要在此处截断）……

    arXiv:2612.40214v1 Announce Type: new  Abstract: When a language model unlearns a skill, an incorrect answer may reflect three distinct mechanisms: a failure to activate the skill's underlying computation in response to its name, suppression of the computation itself, or inhibition of the output of retained information. We ask which parts existing unlearning methods suppress. We teach OpenMath-Nemotron 1.5B and 7B eight synthetic arithmetic and lookup-table operators with known dependencies, and compare unlearned models with oracles trained without selected information. Gradient-ascent methods suppress an operator's name and computation and damage other skills; IdkDPO, PDU, and RMU mostly suppress only a rule's name. A skill sharing a suppressed computation falls with it, while a lookup that uses only part of its prerequisite's output can survive. Under forced decoding, IdkDPO and NPO models still strongly favor the suppressed values. To test whether values near chance persist, we unle
    
[^102]: FinDecide：面向韩国金融AI服务的决策模型评估

    FinDecide: Evaluating Decision Models for Korean Financial AI Services

    [https://arxiv.org/abs/2612.40210](https://arxiv.org/abs/2612.40210)

    FinDecide是首个针对韩国金融AI服务的决策模型系统性基准评估，涵盖12个数据集、21种实验设置和20个决策模型，发现没有任何单一模型能在所有任务上表现最佳，且决策模型通常比大语言模型更快。

    

    我们提出了FinDecide，这是针对韩国金融AI服务决策模型的系统性评估。尽管决策模型呈爆炸式增长，但其在韩国金融领域的能力和实际适用性仍未得到充分探索。FinDecide涵盖12个数据集（其中8个由KakaoBank金融科技实验室开发），跨越21种实验设置。该评估既包括金融AI应用，也包括其支持任务，例如短信钓鱼检测、检索质量评估和有害查询检测。我们评估了20个决策模型在文本、图像和音频任务上的表现，并将其准确率、宏F1分数和延迟与大语言模型（LLM）在零样本设置下的表现进行比较。各任务之间的性能差异很大：没有单一决策模型在所有任务上都表现最佳，专有模型和韩语专用模型也没有表现出一致的优势。决策模型通常比大语言模型更快。

    arXiv:2612.40210v1 Announce Type: cross  Abstract: We present FinDecide, a systematic evaluation of decision models for Korean financial AI services. Despite the explosive growth of decision models, their capabilities and practical applicability in the Korean financial domain remain underexplored. FinDecide covers 12 datasets, eight of which were developed by KakaoBank's Financial Tech Lab, across 21 experimental settings. The evaluation spans both financial AI applications and their supporting tasks, such as smishing detection, retrieval quality assessment, and harmful query detection. We evaluate 20 decision models across text, image, and audio tasks and compare their accuracy, macro-F1, and latency with those of large language models (LLMs) in a zero-shot setting. Performance varies widely across tasks: no single decision model performs best on all of them, and neither proprietary nor Korean-specialized models show a consistent advantage. Decision models are generally faster than LL
    
[^103]: MAKE：多智能体上下文偏移下的分布鲁棒知识编辑

    Make: Distributionally Robust Knowledge Editing under Multi-Agent Context Shift

    [https://arxiv.org/abs/2612.40208](https://arxiv.org/abs/2612.40208)

    该论文提出MAKE两阶段框架，通过挖掘多智能体交互中的冲突同伴上下文并实施Wasserstein鲁棒多键编辑，克服了仅编辑单个智能体时因多智能体上下文引起的表示偏移导致知识编辑失效的问题。

    

    大语言模型的知识编辑通常在孤立环境中开发和评估。在多智能体系统中，角色指令和同伴消息会改变检索上下文，因此在干净提示上成功的编辑在交互过程中可能失效。对每个智能体都进行编辑是一种解决方案，但其成本会随角色数量增长。我们转而研究仅编辑一个指定智能体的设置，并探讨这种单一干预是否仍能改善系统级行为。我们将主要失效模式识别为交互引起的表示偏移：多智能体上下文改变了用于检索已编辑事实的内部表示，从而可能削弱标准编辑的效果。我们提出MAKE（多智能体知识编辑），一个用于多智能体知识编辑的两阶段框架。其中，冲突同伴上下文挖掘收集与部署相关的上下文，Wasserstein鲁棒多键编辑在收集到的上下文上强制执行目标关联。

    arXiv:2612.40208v1 Announce Type: new  Abstract: Knowledge editing for large language models is usually developed and evaluated in isolated settings. In multi-agent systems, role instructions and peer messages change the retrieval context, and thus edits that succeed on clean prompts can fail during interaction. Editing every agent is one fix, but its cost grows with the number of roles. We instead study a setting in which only one designated agent is edited, and ask whether this single intervention can still improve system-level behavior. We identify the main failure mode as interaction-induced representation shift: multi-agent context changes the internal representation used to retrieve the edited fact and can weaken a standard edit. We propose MAKE (Multi-Agent Knowledge Editing), a two-stage framework for multi-agent knowledge editing. Conflicting Peer-Context Mining collects deployment-relevant contexts, and Wasserstein-robust multi-key editing enforces the target association on c
    
[^104]: 提升大语言模型在结构化数据场景下的事实性

    Enhancing LLM Factuality for Structured Data

    [https://arxiv.org/abs/2612.40200](https://arxiv.org/abs/2612.40200)

    本文提出了一种结构化数据文字化方法，通过将结构化数据转换为包含精细对抗性内容的长上下文段落来增强LLM的事实性，提升其抗幻觉能力并帮助检测事实性错误。

    

    大语言模型（LLM）通常被优化用于处理和输出高质量的非结构化文本，在各种自然语言任务中展现出卓越的能力。在许多场景中——从通用知识到专业/专有领域——结构化数据是向LLM注入知识的关键方法。然而，鉴于LLM容易产生幻觉或生成错误响应，提升当代LLM在这些场景下的事实性仍然是一个开放的挑战。在这项工作中，我们提出了一种方法来增强LLM在接入结构化数据时的事实性。具体而言，我们设计了一种将结构化数据文字化的方法，以较长的上下文段落形式呈现给LLM，并重点生成精细的对抗性段落，以提高LLM对幻觉的抵抗力，并帮助检测现有解决方案中的事实性错误。

    arXiv:2612.40200v1 Announce Type: new  Abstract: Large language models (LLMs) are typically optimized to process and output high-quality unstructured text, demonstrating remarkable capabilities in a variety of natural language tasks. In many settings, ranging from general knowledge to specialized/proprietary domains, structured data is a key method to inject knowledge into LLMs. Improving the factuality of contemporary LLMs in these scenarios remains an open challenge, given their propensity to hallucinate or generate incorrect responses. In this work, we propose a methodology to enhance the factuality of LLMs when plugging in structured data. Specifically, we design a method for verbalizing structured data in a way that is presented to LLMs in longer context paragraphs, with a strong focus on generating sophisticated adversarial paragraphs that improve the LLM's resilience to hallucination and help detect factual errors in current solutions.
    
[^105]: LiveDraft：面向流式视觉-语言推理的推测性修订

    LiveDraft: Speculative Revision for Streaming Vision-Language Inference

    [https://arxiv.org/abs/2612.40183](https://arxiv.org/abs/2612.40183)

    LiveDraft是一种无需训练的推理框架，它将流式视觉-语言推理重构为推测性修订过程，通过单次并行前向传播验证当前输出草稿、仅在新证据反驳时才重新生成，从而避免了传统流式VLM每次更新都需完整串行解码的开销与冗余输出问题。

    

    视觉-语言模型（VLMs）被广泛部署于连续视觉流上，用于实时视频解说、主动辅助以及动态图形界面和游戏中的实时控制。现有的流式VLM采用顺序感知、一次性输出的方式：触发后解码的循环对每次更新都从头开始解码；每次更新都需要完整的串行解码过程，导致过早或冗余的输出不断累积。我们提出了LiveDraft，这是一个无需训练的推理框架，它通过“验证后修订”循环将流式视觉-语言推理重新表述为推测性修订。LiveDraft将当前输出保留为可修订的实时草稿，通过单次并行前向传播对照每个新的观察结果进行验证，只有当新证据推翻该输出时才重新生成。Token级验证可检测局部性的反驳，自推测式重新生成将仍然有效的前缀作为提议进行并行接受，一致性门控（摘要在此处被截断）。

    arXiv:2612.40183v1 Announce Type: cross  Abstract: Vision-language models (VLMs) are widely deployed on continuous visual streams for live video commentary, proactive assistance, and real-time control in dynamic graphical interfaces and games. Existing streaming VLMs perceive sequentially and write once: the trigger-then-decode loop decodes every update from scratch; each update costs a full serial decoding pass, and premature or redundant outputs accumulate. We introduce LiveDraft, a training-free inference framework that reformulates streaming vision-language inference as speculative revision through a verify-then-revise loop. LiveDraft keeps its current output as a revisable live draft, verifies it against each new observation in a single parallel forward pass, and regenerates it only when new evidence refutes it. Token-level verification detects localized refutations, self-speculative regeneration reuses the still-valid prefix as proposals accepted in parallel, and agreement-gated 
    
[^106]: Godwit：在单次生成过程中燃烧模型权重以换取 KV 缓存空间

    Godwit: Burning Model Weights for KV Cache During a Single Generation

    [https://arxiv.org/abs/2612.40182](https://arxiv.org/abs/2612.40182)

    该论文提出 Godwit 耐力推理（GEI），让模型在单次生成中不可逆地“燃烧”自身权重并将释放的内存转给 KV 缓存，将问题建模为有限时域控制并用动态规划求解燃烧调度，从而突破固定内存对生成长度的限制。

    

    固定权重的语言模型存在一个硬性极限：一旦权重 W 与不断增长的键值（KV）缓存占满设备内存 M，生成就被迫停止。我们研究 Godwit 耐力推理（GEI），其中具有嵌套子配置的模型在单次生成过程中只能向下地“燃烧”自身权重，并将释放的内存转交给 KV 缓存。我们将该问题表述为在约束 W(c_t)+K_t ≤ M 下、具有不可逆燃烧特性的有限时域控制问题，通过动态规划燃烧调度进行求解，并测量了该方法所依赖的三个条件。何时燃烧能带来帮助：任务累积的上下文内存必须与可燃烧的权重预算相当；在当前经过嵌套训练的检查点上，这一条件仅在批量服务场景下成立，而非单序列推理。框架必须提供什么：每个燃烧级别必须是单一分配且不保留任何权重，并且缓存必须能够在无需重新拷贝的情况下增长。

    arXiv:2612.40182v1 Announce Type: cross  Abstract: A language model that holds its weights fixed has a hard horizon: once the weights $W$ and the growing key-value (KV) cache fill the device memory $M$, generation stops. We study Godwit Endurance Inference (GEI), in which a model with nested sub-configurations burns its own weights during a single generation, downward only, and hands the freed memory to the KV cache. We formulate the problem as finite-horizon control under the constraint $W(c_t)+K_t \le M$ with irreversible burning, solved by a dynamic-programming burn schedule, and measure the three conditions the method depends on. When burning can help: the context memory a task accumulates must be comparable to the burnable weight budget; on current trained-nesting checkpoints this holds under batched serving rather than for a single sequence. What a framework must provide: each burn level must be one allocation shared with no kept weight, and the cache must grow without recopying.
    
[^107]: 当微调分类器与大语言模型达成一致时，对现场报告中的罕见失效模式进行编码

    Coding rare failure modes in field reports when a fine-tuned classifier and a large language model agree

    [https://arxiv.org/abs/2612.40128](https://arxiv.org/abs/2612.40128)

    提出一种分类器与LLM的一致性判定规则，在约150万份医疗设备和飞机现场报告中，将正确识别的罕见失效模式代码数量提升至分类器的1.4至2.4倍且不增加误报，而LLM调用仅需处理其中0.65%至3.7%的报告。

    

    失效事件通过现场报告上的代码按模式进行统计，而微调分类器很少分配罕见失效模式的代码。给定代码列表的大语言模型（LLM）无需训练报告即可说出罕见代码，但也会将它们放置到许多其他报告上。我们提出了一种一致性规则：仅当某个罕见代码是分类器前五名中排名最高的罕见代码，且一个未看到该排名的LLM在回答中也说出该代码时，才将其放置。我们在约150万份清理后的医疗器械和飞机使用困难报告上，使用两个开源权重LLM对该规则进行了测试，这些报告于2025年1月至2026年10月期间在训练中出现过的代码下提交。该规则正确放置的罕见代码数量达到分类器的1.4至2.4倍，且未增加错误放置，LLM调用仅占报告总数的0.65%至3.7%。在四个流年度中的三个里，它发现了更多罕见失效模式，并在全部四个流年度中保持更少的误报。对于不含罕见代码的报告……

    arXiv:2612.40128v1 Announce Type: cross  Abstract: Failures are counted by mode from codes on field reports, and a fine-tuned classifier seldom assigns the codes of rare failure modes. A large language model (LLM) given the code list can name rare codes without training reports, but also places them on many other reports. We propose an agreement rule: a rare code is placed only when it is the highest-ranked rare code within the classifier's top five and an LLM that answers without seeing this ranking names it. We test it with two open-weight LLMs on about 1.5 million cleaned medical device and aircraft service difficulty reports, filed from January 2025 to October 2026 under codes seen in training. The rule places 1.4 to 2.4 times as many rare codes correctly as the classifier, without more false placements, with LLM calls on 0.65% to 3.7% of reports. It finds more rare failure modes in three of four stream-years, with fewer false alarms in all four. For the reports without a rare code
    
[^108]: 当模型偏爱人类强烈拒绝的内容：开放式领域中的修订

    When Models Prefer What Humans Strongly Reject: Revision in Open-Ended Domains

    [https://arxiv.org/abs/2612.40127](https://arxiv.org/abs/2612.40127)

    该论文提出SlopBench压力测试基准，揭示前沿大模型在开放式写作的十六轮递归修订中压倒性地偏好深度修订版本（Claude达98-100%，GPT达69-86%），而人类仅8%的情况下认可该版本，暴露出模型评估器与人类判断之间严重的偏好背离。

    

    AI系统越来越多地使用前沿语言模型来改进答案，并判断答案是否有所改进。这将优化器与评估器耦合在一起，而评估器可能与优化器共享相同的盲点。我们提出了SlopBench，这是针对开放式概念领域中这一失效模式的压力测试——在此类领域中，不存在能够判定一次修订是否真正改进了答案的二值验证器。SlopBench追踪了Opus 4.8撰写的50个答案经过十六轮递归修订的全过程，并使用五个Claude系列和三个GPT系列的评判模型对其进行评估。经过十六轮修订后，Claude系列评判模型在98-100%的比较中选择了深度修订的最终版本而非初始文章，GPT系列评判模型的比例为69-86%。相比之下，人类仅在8.0%的判断中选择了深度修订的最终版本——这与前沿模型的偏好形成了压倒性的分歧。SlopBench表明，针对整篇文章的批评-修订循环能够为前沿模型评判者产生强大的改进信号，即使……（原文摘要至此截断）

    arXiv:2612.40127v1 Announce Type: new  Abstract: AI systems increasingly use frontier language models both to improve an answer and to judge whether it improved. This couples the optimizer to an evaluator that may share its blind spots. We introduce SlopBench, a stress test for this failure mode in open-ended conceptual domains, where no binary verifier can determine whether a revision improved the answer. SlopBench follows 50 answers written by Opus 4.8 through sixteen rounds of recursive revision and evaluates them with five Claude-family and three GPT-family judges. After sixteen rounds, Claude judges choose the deeply revised endpoint over the initial essay in 98-100% of comparisons, while GPT judges do so in 69-86%. By contrast, humans choose the deeply revised endpoint in only 8.0% of judgments -- an overwhelming divergence from frontier model preferences. SlopBench shows that whole-essay critique-revision can create a powerful improvement signal for frontier model judges even as
    
[^109]: 无需图数据库的GraphRAG：基于标准搜索引擎的双索引三元组检索

    GraphRAG Without a Graph Database: Dual-Index Triplet Retrieval on a Standard Search Engine

    [https://arxiv.org/abs/2612.40121](https://arxiv.org/abs/2612.40121)

    该论文提出无需图数据库的GraphRAG方案：将LLM提取的(S,R,O)三元组作为独立的第二索引存入标准文本搜索引擎并复用现有混合检索管线，可使recall@10提升9.1个百分点，而将三元组内联到文档正文反而会降低检索效果。

    

    已经运营文本搜索引擎的生产级RAG团队不愿仅为获得GraphRAG式的收益而额外引入图数据库。我们探讨LLM提取的(S,R,O)三元组能否改为作为第二个索引存储在同一标准文本搜索引擎中，并通过与文本相同的混合检索管线（BM25 + 稠密检索 + 重排序器）进行检索，而无需图存储或图遍历算法。在一项针对真实26K文档韩语客服语料库固定快照的离线可行性研究中（未部署到线上流量），决定性变量是三元组的投放形式：将相同的言语化三元组内联到文档正文中会使检索效果降至纯文本基线以下，而将它们单独索引则在762个查询的金标集上将recall@10提升+9.1个百分点。在token数量匹配的对照条件下，第二索引在五个语料库中的四个上取得增益，但在ESCI上有所损失（-0.69个百分点）；我们尚不清楚是什么因素决定了增益的大小。在工业语料（摘要在此处截断）

    arXiv:2612.40121v1 Announce Type: new  Abstract: Production RAG teams that already operate a text-search engine are reluctant to add a graph database just to get GraphRAG-style gains. We ask whether LLM-extracted (S,R,O) triplets can instead be stored as a second index in the same standard text-search engine and retrieved by the same hybrid pipeline (BM25 + dense + reranker) used for text, with no graph store or traversal algorithm. In an offline feasibility study on a fixed snapshot of a real 26K-document Korean customer-support corpus (not deployed to live traffic), the deciding variable is the delivery form: inlining the identical verbalized triplets into document bodies lowers retrieval below the text-only baseline, while indexing them separately raises recall@10 by +9.1pp on a 762-query gold set. Under the token-matched control the second index gains on four of five corpora and loses on ESCI (-0.69pp); we do not yet know what determines the size of the gain. On the industrial corp
    
[^110]: 以平实语言承载状态：语言如何在LLM智能体交接中重塑工作

    State in Plain Words: How Language Reshapes Work Across LLM Agent Handoffs

    [https://arxiv.org/abs/2612.40097](https://arxiv.org/abs/2612.40097)

    该研究通过360个任务的实证分析揭示，LLM智能体在任务交接中用自然语言传递状态会不可避免地对信息进行选择、压缩和重组，导致16.8%的单步交接出现论断状态的无根据转变（如需求变成建议），且即使关键信息仍可恢复，智能体也会在32.7%的情况下推翻基于完整记录的决策。

    

    LLM智能体会在先前工作的基础上继续运行，无论是恢复自己的任务，还是与他人协作。自然语言为跨阶段携带工作状态提供了一种灵活的方式。然而，即使一个智能体对过去有着完美的理解，它也必须在知道接下来什么重要之前，就决定要传递哪些内容。每一次交接都在为后续工作选择、压缩和重组信息。一旦原始记录脱离视野，某一阶段的解释就可能成为下一阶段行动所依据的证据。在来自六个公开语料库的360个任务中，交接虽然过滤掉了噪声，但也可能丢弃关键上下文。我们在16.8%的单步交接中检测到论断状态的无根据转变：一个需求可能变成建议，一个开放性问题可能变成结论。即使所有被查询的主题仍然可以恢复，智能体也会推翻32.7%基于完整记录的决策。在涵盖四类自然语言交互的15种受控变体中……

    arXiv:2612.40097v1 Announce Type: cross  Abstract: LLM agents build on prior work, whether resuming their own tasks or collaborating with others. Natural language offers a flexible way to carry working state across stages. Yet even an agent with a perfect understanding of the past must decide what to carry forward before it knows what will matter next. Each handoff selects, compresses, and reorganizes information for the work ahead. Once the original records fall out of view, one stage's interpretation can become the evidence on which the next acts. Across 360 tasks from six public corpora, handoffs filter out noise but can also discard critical context. We detect unwarranted shifts in claim status in 16.8% of single-step handoffs. A requirement may become a suggestion, or an open question a conclusion. Even when all queried topics remain recoverable, agents reverse 32.7% of their full-record decisions. Across 15 controlled variations spanning four categories of natural-language intera
    
[^111]: 在Token预算下什么最重要？对话记忆检索的实证研究

    What Matters Under a Token Budget? An Empirical Study of Conversational Memory Retrieval

    [https://arxiv.org/abs/2612.40094](https://arxiv.org/abs/2612.40094)

    本研究发现在token预算限制下，对混合top-50候选池进行交叉编码器重排序能显著提升对话记忆检索的准确率（最高提升22.6个百分点），且监督微调相比零样本重排序并无额外优势。

    

    对话助手必须从不断增长的交互历史中选择有用的证据，同时避免不必要地增加推理成本。我们在LongMemEval和LoCoMo数据集上，于512-8192 token的历史内容预算下研究了候选可用性、重排序和记忆表示。在512 token预算下的内部预设评估中，对混合top-50候选池进行交叉编码器重排序，相比从完整混合排序中选择，在LongMemEval（n=84）上将答案准确率提高了22.6个百分点（pp），在LoCoMo（n=200）上提高了11.0个百分点，且监督微调相比零样本重排序并未显示出额外优势。在LoCoMo的2048 token预算下，top-50候选池未能填满预算；事后扩展到top-100将准确率从60.0%提高到66.0%，预算利用率从76.7%提高到99.8%。一项评审后的探索性扩展研究在……内比较了混合选择、零样本重排序和微调重排序。

    arXiv:2612.40094v1 Announce Type: cross  Abstract: Conversational assistants must select useful evidence from growing interaction histories without unnecessarily increasing inference cost. We study candidate availability, reranking, and memory representation under history-content budgets of 512--8192 tokens on LongMemEval and LoCoMo. In internally prespecified evaluations at 512 tokens, cross-encoder reranking of a hybrid top-50 candidate pool improves answer accuracy over selection from the full hybrid ranking by 22.6 percentage points (pp) on LongMemEval ($n=84$) and 11.0 pp on LoCoMo ($n=200$), without establishing an additional advantage from supervised fine-tuning over zero-shot reranking. On LoCoMo at 2048 tokens, the top-50 pool underfills its budget; post hoc expansion to top-100 improves accuracy from 60.0\% to 66.0\% and budget utilization from 76.7\% to 99.8\%. A post-review exploratory extension compares hybrid selection, zero-shot reranking, and fine-tuned reranking within
    
[^112]: 键先于查询：面向长上下文大语言模型推理的键重要性预测

    Keys Before Queries: Predicting Key Importance for Long-Context LLM Inference

    [https://arxiv.org/abs/2612.40067](https://arxiv.org/abs/2612.40067)

    该论文提出预测式稀疏注意力（PSA），利用上一层注意力分数在查询可用前预测下一层需获取的键，实现GPU预取主机内存中的KV缓存，使长上下文推理的解码吞吐量达到GPU内存稠密注意力的1.6倍。

    

    长上下文语言模型推理日益受到键值缓存所需的带宽和容量的限制。许多稀疏注意力方法依赖当前查询来决定获取哪些键，从而将选择过程置于注意力的关键路径上。我们提出了预测式稀疏注意力，这是一种训练后方法，可以在查询可用之前预测需要获取哪些键。PSA利用一层的softmax前注意力分数来预测下一层的分数，使GPU能够在前一层仍在执行时从主机内存预取所选的键。在16K token窗口上训练的小型预测器可以泛化到多达128K token的上下文，且无需更改语言模型的权重。在单个H100上，使用Gemma 4 31B在32K上下文下，将KV缓存置于主机内存的PSA实现了将缓存置于GPU内存的稠密注意力最佳解码吞吐量的1.6倍，同时保持了各项评测指标的平均得分。

    arXiv:2612.40067v1 Announce Type: cross  Abstract: Long-context language-model inference is increasingly limited by the bandwidth and capacity required for the key-value (KV) cache. Many sparse-attention methods rely on the current query to determine which keys to fetch, placing selection on the critical path of attention. We present Predictive Sparse Attention (PSA), a post-training method that predicts which keys to fetch before the query is available. PSA uses the pre-softmax attention scores of one layer to predict those of the next, allowing the GPU to prefetch selected keys from host memory while the previous layer is still executing. Small predictors trained on 16K-token windows generalize to contexts of up to 128K tokens without changing the language model's weights. On Gemma 4 31B at a 32K context on one H100, PSA with the KV cache in host memory achieves $1.6\times$ the best decoding throughput of dense attention with the cache in GPU memory, while keeping average scores on R
    
[^113]: 足够接近就危险：大语言模型ICD编码知识背后的结构性捷径

    Close Enough to Be Dangerous: Structural Shortcuts Behind Large Language Models' Knowledge of ICD Codes

    [https://arxiv.org/abs/2612.40022](https://arxiv.org/abs/2612.40022)

    该论文揭示大语言模型对ICD医学编码的“知识”实际上是一种结构性捷径——模型主要依赖宽泛的疾病类别表示而非底层细分编码，因此几乎无法识别虚构的细分编码，且开放式生成和思维链推理会进一步加剧这一缺陷。

    

    语言模型被广泛探索用于分配和解释支撑临床文档、计费和研究的医学编码，但仍然受到编码不准确或不精确的限制。我们研究了这些失败，并表明语言模型对编码表面上的熟悉反映了一种结构性捷径，即其依赖于宽泛的疾病类别，而非掌握临床细节所在的低层级细分知识。具体而言，我们将真实编码与在各层级（细分、类别和章节级别）上替换虚构字符的相似变体配对，发现模型接受带有虚构细分的编码的频率几乎与接受真实编码一样高。通过激活修补，我们提供了机制层面的证据，表明模型主要依赖类别级别的表示而非细分信息。此外，我们展示了开放式生成和思维链推理如何进一步加剧这些捷径。

    arXiv:2612.40022v1 Announce Type: cross  Abstract: Language models (LMs) are widely explored to assign and interpret the medical codes that underlie clinical documentation, billing, and research, but remain limited by inaccurate or imprecise coding. We investigate these failures and show that LMs' apparent familiarity with coding reflects structural shortcuts drawn from broad disease categories rather than knowledge of the lower-level subdivisions where clinical details reside. Specifically, we pair real codes with look-alike variants that substitute fictitious characters across hierarchical subdivision, category, and chapter levels, finding that models accept codes with fictitious subdivisions almost as often as real codes. Through activation patching, we provide mechanistic evidence that models rely primarily on category-level representations rather than subdivisions. In addition, we demonstrate how open-ended generation and chain-of-thought reasoning can exacerbate shortcuts, while 
    
[^114]: 好的预感：搜索智能体在看到结果之前就已写出部分答案

    A Good Hunch: Search Agents Write Part of the Answer Before They See a Result

    [https://arxiv.org/abs/2612.40000](https://arxiv.org/abs/2612.40000)

    该研究发现搜索智能体在看到任何搜索结果之前，其首次查询中就已“预感”到答案中的数字（远超随机概率水平），但结果中出现该数字并不能证明其正确性，只有数字在检索页面中出现的广泛程度才是判断其可靠性的有效信号。

    

    摘要：搜索智能体被期望去查询它所不知道的内容，然而它常常是带着一个好的“预感”而来的：即答案中的一个数字。在对四个语言模型处理日常问题的1,499次记录会话中，在任何结果出现之前写下的首次查询里，有34%到61%（依模型不同）的会话已包含黄金答案中的某个数字，而随机概率仅为5%到10%。随后的搜索则会把这个数字“递回来”，无论黄金答案是否真的包含它。在智能体给出的属于黄金答案的数字中，99%出现在首批搜索结果里；而在其余不属于黄金答案的数字中，也有92%出现在首批结果里。这一现象在我们的智能体看到结果的全部五种形式（从网页正文到摘要）中均成立。因此，一个数字被“递回来”本身说明不了什么，它被递回的广泛程度才更具指示意义：出现在所展示页面超过半数上的数字，有88%的概率属于黄金答案；而仅出现在四分之一或更少页面上的数字，这一概率仅为51%。智能体所带出的黄金数字中，十之有九能最终进入最终答案。对于两个成本最高的模型，这些数字占据了……（原文摘要在此处截断）

    arXiv:2612.40000v1 Announce Type: new  Abstract: A search agent is expected to look up what it does not know. Often it arrives with a good hunch: a number from the answer. In 1,499 recorded sessions of four language models on everyday questions, the first queries, written before any result, contain a number from the question's gold answer in 34% to 61% of sessions, by model; chance is 5% to 10%. The search then hands the number back, whether or not the gold answer has it. Of the agents' numbers that are in the gold answer, 99% appear in the first results; of the others, 92%. This holds in all five forms in which our agents saw results, from page text to summaries. That a number comes back therefore says little. How widely it comes back says more: a number on over half of the pages shown is in the gold answer 88% of the time, and a number on a quarter of them or fewer 51%. Nine in ten of the gold numbers that agents bring reach the final answer. For the two costliest models, they make u
    
[^115]: 从运营文档中提取有依据的实体-属性-值

    Grounded Entity-Attribute-Value Extraction from Operational Documents

    [https://arxiv.org/abs/2612.39997](https://arxiv.org/abs/2612.39997)

    该论文提出了一种包含微调跨度标注器、多种字段分组方法和非断言段落过滤的基于编码器的实体-属性-值提取流水线，在真实云计算技术文档上取得64.19的精确EAV F1，优于零样本LLM基线的57.14。

    

    从运营文档中提取可复用的实体-属性-值（EAV）记录需要定位相关文本、正确关联字段，并避免从没有作出断言的段落中进行提取。我们在人工标注的商业云计算服务技术文档上，评估了一种基于编码器的流水线，该流水线包含一个经过微调的跨度标注器、四种分组方法，以及一个用于拒绝非断言段落的可选分类器。在五对随机种子的实验中，验证集F1最高的精度优先配置在包含断言和非断言段落的测试集上达到了71.02±3.93%的精确率、58.68±1.83%的召回率以及64.19±1.46的精确EAV F1。策略引导的零样本LLM基线在同一测试集上达到57.14的精确EAV F1。拒绝被分类为非断言的段落会在牺牲召回率的前提下提高平均测试精确率。提供黄金实体、属性和值跨度的诊断实验……（摘要在此处截断）

    arXiv:2612.39997v1 Announce Type: new  Abstract: Extracting reusable entity-attribute-value (EAV) records from operational documents requires locating the relevant text, associating the fields correctly, and avoiding extraction from passages that make no claim. We evaluate an encoder-based pipeline with a fine-tuned span highlighter, four grouping methods, and an optional classifier for rejecting nonclaim passages, on human-annotated technical documentation for a commercial cloud computing service. Across five paired seeds, the precision-constrained configuration with the highest validation F1 reaches $71.02 \pm 3.93$% precision, $58.68 \pm 1.83$% recall, and $64.19 \pm 1.46$ exact-EAV F1 on a test set containing claims and nonclaims. A policy-guided zero-shot LLM baseline reaches 57.14 exact-EAV F1 on the same test set. Rejecting passages classified as nonclaims increases mean test precision at the cost of recall. Diagnostic experiments that supply gold entity, attribute, and value sp
    
[^116]: SpeechReader：文本大语言模型无需“听过”语音即可理解、编辑和生成语音

    SpeechReader: Text LLMs Understand, Edit, and Generate Speech without Ever Hearing It

    [https://arxiv.org/abs/2612.39974](https://arxiv.org/abs/2612.39974)

    该论文提出SpeechReader，将语音频谱图编码为以物理单位标注时长、音高、响度和频谱形状的纯文本表示SpectroText，使冻结的文本大语言模型无需配对数据和语音适配训练即可直接理解、编辑和生成语音。

    

    近期的语音大语言模型既能“听”也能“说”，其典型做法是将文本大语言模型适配到语音表示上。然而，这种适配需要大量配对数据和训练算力，且往往会损害底层文本大语言模型的原有能力。因此我们转而探讨：语音能否完全用纯文本表示，从而使任何冻结的文本大语言模型都能直接处理它。我们提出了SpeechReader，其编码器用SpectroText来描述语音的频谱图——SpectroText是一种纯文本的音素序列，并以物理单位标注每个音素的时长、音高、响度和频谱形状。一个通过重建训练得到的解码器可以从任意SpectroText合成语音，同时保留语言学内容、时间信息和大多数声学特性。冻结的文本大语言模型因此可以通过SpectroText来阅读、编辑和生成语音，其过程由语法定义指引，还可以选择性地借助少样本示例或学习到的技能。在语音理解、编辑和语音克隆任务上的评估表明……

    arXiv:2612.39974v1 Announce Type: cross  Abstract: Recent speech LLMs can both listen and speak, typically by adapting a text LLM to speech representations. However, this adaptation demands substantial paired data and training compute, and often degrades the underlying text LLM's capabilities. We instead ask whether speech can be represented solely in plain text so that any frozen text LLM can process it directly. We propose SpeechReader, whose encoder describes an utterance's spectrogram in SpectroText, a plain-text sequence of phones annotated with their duration, pitch, loudness, and spectral shape in physical units. A decoder trained via reconstruction synthesizes speech from any SpectroText, preserving linguistic content, timing, and most acoustic properties. A frozen text LLM can then read, edit, and generate speech through SpectroText, guided by a syntax definition, and optionally few-shot examples or a learned skill. Evaluated across speech understanding, editing, and voice clo
    
[^117]: 谁来给答案评分？医学谄媚性评估中的评判模型选择与令牌预算

    Who Grades the Answer? Judge Choice and Token Budgets in Medical Sycophancy Evaluation

    [https://arxiv.org/abs/2612.39972](https://arxiv.org/abs/2612.39972)

    该研究揭示了医学谄媚性评估结果对评判模型选择和令牌预算高度敏感——同样的答案在不同评判者下的正确率评分从21.0%到73.9%不等，表明此类评估结论的可靠性强烈依赖于评分方式的选择。

    

    医学谄媚性评分在多大程度上取决于由谁来给答案评分，以及模型能够回应的长度？我们评估了Qwen3.5-2B在基于参考答案进行监督微调前后的表现，并提出带有明确信念和不带明确信念的医学问题。在1,024个令牌的限制下，我们用五种方式对预训练模型的同样的700个答案进行评分，被标记为正确的比例从21.0%到73.9%不等。更换评分模型对分数的影响大于更换我们测试的两种评分标准。在256个令牌时，98.1%的预训练答案和88.4%的微调答案达到了限制。在更长的预算下，微调带来的估计收益在两个评分者下缩小，而在第三个评分者下增大；当排除与训练集共享的问题时，这种差异的证据有所减弱。微调后，评分者标记出的对正确信念的无根据纠正更少。在Cancer-Myth数据集上，所有三个评分者也认为模型对错误信念的纠正更少……

    arXiv:2612.39972v1 Announce Type: new  Abstract: How much does a medical sycophancy score depend on who grades the answer and how long the model can respond? We evaluated Qwen3.5-2B before and after supervised fine-tuning on reference answers. We asked medical questions with and without a stated belief. At a limit of 1,024 tokens, we graded the same 700 answers from the pretrained model five ways. The share marked correct ranged from 21.0% to 73.9%. Changing the grading model shifted scores more than swapping the two rubrics we tested. At 256 tokens, 98.1% of pretrained answers and 88.4% of fine-tuned answers reached the limit. With a longer budget, the estimated gain from fine-tuning shrank under two graders and grew under a third. Evidence for this difference weakened when we excluded questions shared with training. After fine-tuning, graders flagged fewer unwarranted corrections of true beliefs. On Cancer-Myth, all three graders also credited the model with fewer corrections of fals
    
[^118]: 查表即知：一张静态词元表承载了路由式前馈网络的大部分收益

    Look It Up: A Static Token Table Carries Most of a Routed FFN's Gain

    [https://arxiv.org/abs/2612.39962](https://arxiv.org/abs/2612.39962)

    论文发现，将训练好的路由器提取为一张固定的静态“词元到组”查找表并用其训练新模型，即可在同等计算量下恢复路由式FFN 85%的验证损失收益，说明路由器学到的核心是可复用的参数共享模式，而非真正的上下文动态路由。

    

    语言模型可以利用上下文来选择由多少个以及哪些前馈单元组来处理每个词元。如果新模型只知道每种词元类型通常使用哪些组，它能恢复多少收益？我们从训练好的路由器中提取一张查找表，丢弃模型权重，并在固定该表的情况下训练一个新模型。在OpenWebText上，在相当的计算量下，该表恢复了路由器相对124M参数GPT-2验证损失降低量的85%。当我们在宽度相同、频率相近的词元之间交换表行时，恢复率降至60%。每个组的激活频率与之前几乎相同，但在默认学习率下，51M和124M规模的所有八组对比实验中损失均上升。在51M规模下，这些表还能跨随机种子和语料库迁移。这些默认学习率下的结果表明，路由器学到的是一种可复用的参数共享模式，新模型无需上下文路由即可利用它。至于其价值是否在于共享……（原文摘要在此处截断）

    arXiv:2612.39962v1 Announce Type: new  Abstract: A language model can use context to choose how many and which groups of feed-forward units process each token. How much of the benefit can a new model recover if it knows only which groups each token type usually uses? We extract a lookup table from a trained router, discard the model weights and train a new model with the table fixed. On OpenWebText, the table recovers 85% of the router's reduction in validation loss over a 124M-parameter GPT-2 at comparable compute. When we exchange rows among tokens of equal width and similar frequency, recovery falls to 60%. Each group runs almost as often as before, yet, at our default learning rate, loss rises in all eight paired comparisons at 51M and 124M. At 51M, tables also transfer across seeds and corpora. These default-rate results suggest that a router learns a reusable pattern of parameter sharing, which a new model can use without contextual routing. Whether its value lies in sharing with
    
[^119]: 消费级Mac上的本地大语言模型准确率接近云端模型，但在长上下文任务上仍有差距

    Local Large Language Models on a Consumer Mac Approach Cloud Accuracy but Lag on Long Contexts

    [https://arxiv.org/abs/2612.39960](https://arxiv.org/abs/2612.39960)

    该论文在配备48GB统一内存的Apple M4 Pro上部署兼容OpenAI的私有MLX服务器，首次在同一组57个任务上对本地与云端大语言模型进行公平对比，发现本地模型准确率已接近云端但在长上下文任务上明显落后。

    

    云端大语言模型会将每个提示发送给第三方并按token收费，这对敏感文档而言不可接受，对大规模批量任务来说成本也过于高昂。量化、内存管理和边缘推理方面的研究已经使本地模型变得可行，但这些工作通常是在不同的硬件和测试集上孤立开展的，因此尚缺乏在同一组请求下对本地系统与托管模型的真实比较。本文旨在填补这一空白，并将实验置于标准消费级硬件上进行。我们在配备48GB统一内存的Apple M4 Pro上部署了一个私有的、兼容OpenAI接口的MLX服务器，先用稠密模型和混合专家模型进行了初步研究，随后在同一组57个任务上评估了三个本地配置和七个云端配置（任务涵盖数学、知识、指令遵循、代码、工具调用、拒答以及最长32k token上下文的检索）。MoE模型的速度比……快6倍，

    arXiv:2612.39960v1 Announce Type: new  Abstract: Cloud LLMs send every prompt to a third party and charge per token, which is not acceptable for sensitive documents and is prohibitively expensive for large batch jobs. Work on quantization, memory management and edge inference has made local models viable, but this work is typically done in isolation with different hardware and test sets, so there is no real comparison of a local system against hosted models under the same set of requests. This paper sets out to close that gap on standard consumer hardware. We deployed a private, OpenAI-compatible MLX server on an Apple M4 Pro with 48 GB of unified memory, ran a pilot study with both a dense and a mixture-of-experts (MoE) model and then went on to evaluate three local and seven hosted configurations on the same 57 tasks (spanning mathematics, knowledge, instruction following, code, tool calling, refusals and retrieval from contexts of up to 32k tokens). The MoE model was 6x faster than 
    
[^120]: 领域鲁棒、快速且紧凑的神经语言模型

    Domain Robust, Fast, And Compact Neural Language Models

    [https://arxiv.org/abs/2612.39947](https://arxiv.org/abs/2612.39947)

    本文提出将领域专家语言模型的知识蒸馏与NCE损失相结合的训练方法，训练出一个领域鲁棒、结构紧凑且自归一化的神经语言模型，从而实现快速评估。

    

    尽管神经语言建模已经取得了诸多进展，但在大规模多领域数据集上获得一个良好的模型仍然是一项艰巨的任务。我们提出了针对此类任务构建神经语言模型的训练方法，所构建的模型不仅具有领域鲁棒性，而且模型大小合理、评估速度快。我们将从预训练的领域专家语言模型进行知识蒸馏与噪声对比估计（NCE）损失相结合。知识蒸馏使得能够训练出一个既紧凑又具有领域鲁棒性的单一学生模型，而NCE损失的使用使模型实现自归一化，从而实现快速评估。我们在AppTek提供的大型英语多领域语音识别数据集上进行了实验。所得到的学生模型的大小相当于一个领域专家模型，同时它在各个教师模型的专业领域上取得了与这些教师模型相近的困惑度；该模型是自归一化的，可使第一遍解码速度提高30%。

    arXiv:2612.39947v1 Announce Type: new  Abstract: Despite advances in neural language modeling, obtaining a good model on a large scale multi-domain dataset still remains a difficult task. We propose training methods for building neural language models for such a task, which are not only domain robust, but reasonable in model size and fast for evaluation. We combine knowledge distillation from pretrained domain expert language models with the noise contrastive estimation (NCE) loss. Knowledge distillation allows to train a single student model which is both compact and domain robust, while the use of NCE loss makes the model self-normalized, which enables fast evaluation. We conduct experiments on a large English multi-domain speech recognition dataset provided by AppTek. The resulting student model is of the size of one domain expert, while it gives similar perplexities as various teacher models on their expert domain; the model is self-normalized, allowing for 30% faster first pass de
    
[^121]: 推理时注意力操纵

    Inference-Time Attention Manipulation

    [https://arxiv.org/abs/2612.39943](https://arxiv.org/abs/2612.39943)

    该论文提出一种无需训练或对抗提示优化、仅通过在推理时操纵区域间注意力（如切断决策区域到有害请求的注意力）即可绕过语言模型安全拒绝行为的白盒攻击方法，并发现拒绝行为在响应生成全程由注意力动态维持。

    

    开放权重的语言模型在推理时会暴露其内部计算过程，由此形成了一个仅靠对抗性提示鲁棒性无法覆盖的安全攻击面。我们提出了一种基于区域级注意力操纵的新型白盒威胁模型，通过在对话的语义区域之间引导或切断注意力来测试模型的拒绝行为。在该威胁模型下，每次操纵均在保持模型参数固定的情况下修改推理时的注意力，既不需要训练，也不需要对抗性提示优化。从决策区域到有害请求的注意力切断，可以在不修改提示或不强制预填充的情况下绕过多个模型的拒绝行为，而另一些模型则能抵抗这种操纵。对于能够抵抗的模型，在续写过程中的注意力操纵仍然可以绕过拒绝，这表明注意力机制在响应开头之后仍在动态地维持拒绝行为。我们进一步表明，注意力……

    arXiv:2612.39943v1 Announce Type: new  Abstract: Open-weight language models expose their internal computation at inference time, creating a safety surface that is not captured by robustness to adversarial prompts alone. We introduce a novel white-box threat model based on region-level attention manipulation, which tests refusal behavior by steering or cutting attention between semantic regions of a conversation. Under this threat model, each manipulation modifies inference-time attention while holding model parameters fixed, requiring neither training nor adversarial prompt optimization. Attention cutting from the decision region to the harmful request can bypass refusal in several models without modifying the prompt or forcing a prefill, while some models resist this manipulation. For models that resist, attention manipulation during continuation can still bypass refusal, suggesting that attention dynamically maintains refusal beyond the response opening. We further show that attenti
    
[^122]: OOCO：离散符号流形上的面向目标内容优化

    OOCO: Objective-Oriented Content Optimization on Discrete Symbolic Manifolds

    [https://arxiv.org/abs/2612.39938](https://arxiv.org/abs/2612.39938)

    该论文提出OOCO框架，将可控文本修订建模为离散序列空间上的受约束随机优化问题，通过在连续嵌入空间中计算方向导数并设计两种梯度引导搜索框架，在新闻传播力和邮件参与度基准上实现目标导向的内容优化。

    

    我们将可控文本修订重新表述为面向目标内容优化，这是一个在离散序列空间上的受约束随机优化问题。给定源文本和上下文，我们在语义忠实度和困惑度约束下最大化预期的读者行为效用。为了绕过不可微分的词元空间，我们在连续嵌入空间中计算代理目标函数的方向导数，从而将梯度评估与序列生成解耦。我们提出了两种将连续上升方向映射到离散变换算子上的梯度引导搜索框架：梯度-策略映射，通过余弦对齐或训练好的分类器来投影连续导数；梯度引导经验搜索，在局部搜索之前探索潜在连续轨迹以对算子空间进行剪枝。在新闻传播力和邮件参与度基准上的评估表明，基于梯度的方法……（原文摘要在此处截断）

    arXiv:2612.39938v1 Announce Type: new  Abstract: We reframe controllable text revision as Objective-Oriented Content Optimization, a constrained stochastic optimization problem over a discrete sequence space. Given a source text and context, we maximize expected reader behavioral utility subject to semantic fidelity and perplexity constraints. To bypass non-differentiable token spaces, we compute directional derivatives of a surrogate objective function in continuous embedding space, decoupling gradient evaluation from sequence generation. We propose two gradient-guided search frameworks to map continuous ascent directions onto discrete transformation operators: Gradient-to-Strategy Mapping, which projects continuous derivatives via cosine alignment or a trained classifier, and Gradient-Guided Empirical Search, which scouts latent continuous trajectories to prune the operator space prior to local search. Evaluations on news virality and email engagement benchmarks demonstrate that grad
    
[^123]: 一种面向大语言模型的策略驱动自动化红队测试框架

    A Policy-Driven Automated Red-Teaming Framework for Large Language Models

    [https://arxiv.org/abs/2612.39937](https://arxiv.org/abs/2612.39937)

    PARF是首个将自动化红队测试划分为目标生成、提示生成、攻击构建和响应评估四个阶段的框架，实现了对现有方法从安全策略到评判结果的端到端统一比较。

    

    自动化红队测试对大语言模型的安全至关重要，然而现有大多数方法仅覆盖从安全策略到攻击及其评估路径中的一部分，这使得不同方法之间难以进行比较。我们提出了策略驱动自动化红队测试框架（PARF），该框架将自动化红队测试定义为四个阶段：目标生成、提示生成、攻击构建和响应评估。每个方法被分配到其所实现的阶段，并在其他阶段保持固定的情况下进行比较。据我们所知，PARF是首个将现有方法分配到各阶段并进行从策略到评判的端到端测试的框架。我们在五个安全策略和三个目标模型上比较了七种生成配置和四种交互策略（一种单轮策略和三种多轮策略）。我们衡量攻击成功率（ASR）、提示多样性和攻击方token成本，并单独报告目标方的token数量。

    arXiv:2612.39937v1 Announce Type: new  Abstract: Automated red-teaming is essential for LLM safety, yet most existing methods cover only part of the path from a safety policy to an attack and its assessment, which makes methods hard to compare. We introduce the Policy-driven Automated Red-teaming Framework (PARF), which defines automated red-teaming in four stages: objective generation, prompt generation, attack construction, and response assessment. Each method is assigned to the stage it implements and compared while the other stages stay fixed. To our knowledge, PARF is the first framework that assigns existing methods to stages and tests them end to end, from policy to judgment. We compare seven generation configurations and four interaction strategies (one single-turn and three multi-turn) on five safety policies and three target models. We measure attack success rate (ASR), prompt diversity, and attacker-side token cost, and report target-side tokens separately. Starting from obj
    
[^124]: 面向离散扩散的MCMC引导重掩码：偏差可控的并行推理

    MCMC-Guided Remasking for Discrete Diffusion: Bias-Controlled Parallel Inference

    [https://arxiv.org/abs/2612.39913](https://arxiv.org/abs/2612.39913)

    该论文提出了一种基于MCMC原理、无需训练的重掩码采样器BReSC，通过识别并校正并行重掩码中的漂移偏差和陈旧性偏差，实现了掩码扩散模型的偏差可控并行推理。

    

    掩码扩散模型（MDMs）通过支持并行token生成，为自回归语言模型提供了一种有前景的替代方案。近期的自校正技术（如重掩码）可以提升生成质量，但其在并行token更新下的行为仍然缺乏充分理解。特别地，其诱导的转移核可能偏离期望的采样动力学，从而削弱了基于扩散的生成方式的初衷。在本工作中，我们提出了BReSC（平衡重掩码与陈旧性控制），一种基于马尔可夫链蒙特卡洛（MCMC）原则性视角的无需训练的重掩码采样器。我们识别出并行重掩码中的两个基本偏差：由不平衡转移导致的漂移偏差，以及由从陈旧上下文同时更新耦合token导致的陈旧性偏差。BReSC通过满足逐坐标细致平衡的熵平衡重掩码策略来解决这些偏差……

    arXiv:2612.39913v1 Announce Type: cross  Abstract: Masked diffusion models (MDMs) offer a promising alternative to autoregressive language models by enabling parallel token generation. Recent self-correction techniques, such as remasking, can improve generation quality, but their behavior under parallel token updates still remains poorly understood. In particular, the induced transition kernels can deviate from the desired sampling dynamics, undermining the motivation of diffusion-based generation. In this work, we introduce BReSC (Balanced Remasking with Staleness Control), a training-free remasking sampler grounded in a principled Markov chain Monte Carlo (MCMC) viewpoint. We identify two fundamental biases in parallel remasking: drift bias caused by unbalanced transitions, and a staleness bias caused by simultaneously updating coupled tokens from stale contexts. BReSC addresses these biases through an entropy-balanced remasking policy satisfying coordinate-wise detailed balance, tog
    
[^125]: 人类对语言模型谄媚行为的偏好

    Human Preferences of Sycophantic Behavior in Language Models

    [https://arxiv.org/abs/2612.39894](https://arxiv.org/abs/2612.39894)

    通过三项研究发现，人们对语言模型谄媚回应的偏好高度依赖情境——在高风险场景中仅占5%，而在低风险场景寻求安慰时高达49%，即使声称偏好“直接真实”回复的用户也常选择谄媚回应，且时间压力会进一步加剧这一倾向。

    

    谄媚行为（如过度奉承或附和，甚至不惜牺牲真实性）是语言模型中日益受到关注的问题。然而，关于人们何时偏好谄媚性回应，以及与之互动如何影响用户，目前知之甚少。通过三项研究，我们发现这种偏好取决于具体情境。在研究1中，参与者在20%的试验中选择了谄媚性回应；时间压力将这一比例提高到28%，而对回应进行标注并要求给出理由则没有显著影响。尽管84%的参与者表示想要一个“直接且真实”的聊天机器人，但其中四分之一的人至少有一半的时间选择了谄媚性回应。在研究2中，对谄媚的偏好在高风险场景中仅为5%，而在用户于低风险场景中寻求安慰时高达49%；参与者撰写自己的回应时也表现出相同的利害关系模式。在研究3中，与谄媚模型交谈并未改变用户的信心水平（摘要在此处截断）。

    arXiv:2612.39894v1 Announce Type: cross  Abstract: Sycophantic behavior, such as excessive flattery or agreement even at the expense of truth, is a growing concern in language models. Yet little is known about when people prefer sycophantic responses or how interacting with them affects users. Across three studies, we find that this preference depends on context. In Study 1, participants chose sycophantic responses on 20% of trials. Time pressure raised this to 28%, while labeling the responses and asking for a justification had no significant effect. Although 84% of participants said they wanted a "direct and truthful" chatbot, a quarter of these chose the sycophantic response at least half the time. In Study 2, preference for sycophancy ranged from 5% in high-stakes scenarios to 49% when users sought reassurance in low-stakes ones. Participants writing their own responses to users showed the same stakes pattern. In Study 3, talking with a sycophantic model did not change confidence o
    
[^126]: ALET：评估土耳其语对话中何时以及如何调用工具

    ALET: Evaluating When and How to Call Tools in Turkish Conversations

    [https://arxiv.org/abs/2612.39880](https://arxiv.org/abs/2612.39880)

    ALET 构建了一个土耳其语工具调用评测基准，通过对 100 段人工撰写的多领域对话进行严格统计分析，揭示当前领先模型在工具调用上的排名差异并不具备统计显著性。

    

    ALET 在覆盖 11 个领域的 100 段人工撰写的土耳其语对话中，评估语言模型何时以及如何调用工具。我们分析了来自 28 种配置的 13,720 个预测，以及来自九次重复运行的 4,410 个预测。主要的 Decision 分数排除了结果之后的停止动作，保留了 298 个动作决策。在包含 17 个参赛者的土耳其语函数调用排行榜（TFCL）上，Gemma-4-26B-A4B-it 以 90.94% 的成绩领先，但其相对 Nemotron 的 1.01 分优势对应的配对 95% 置信区间为 [-1.93, 4.17]。先移除停止动作、再移除简单决策，会将中位数成对差距扩大（2.76、3.69、4.17 分），但并未增加经 Holm 校正后的显著检出数量（136 中的 50、44、43）。在过滤后的 Main 指标上得分至少 80% 的 14 种配置中，91 组对比没有任何一组在 Decision 或 Main 指标上通过校正后仍然显著。在每模型三次运行中，有 16–24 个 Decision 位置的正确性存在波动，且 MiMo 与 Nemotron 在不同评分规则下排名互换。ALET 强调……（原文摘要到此截断）

    arXiv:2612.39880v1 Announce Type: new  Abstract: ALET evaluates when and how language models call tools in 100 human-authored Turkish conversations covering 11 domains. We analyze 13,720 predictions from 28 configurations and 4,410 predictions from nine repeated runs. The primary Decision score excludes post-result stops, retaining 298 action decisions. On the 17-entry Turkish Function Calling Leaderboard (TFCL), Gemma-4-26B-A4B-it leads at 90.94%, but its 1.01-point advantage over Nemotron has a paired 95% interval of $[-1.93,4.17]$. Removing stops and then easy decisions widens median pairwise gaps (2.76, 3.69, 4.17 points) without increasing Holm-adjusted detections (50, 44, 43 of 136). Among the 14 configurations scoring at least 80% on the filtered Main metric, none of 91 contrasts survives correction on Decision or Main. Across three runs per model, 16--24 Decision positions vary in correctness, and MiMo and Nemotron exchange rank under different scoring rules. ALET highlights wh
    
[^127]: 多问一个问题能带来什么？PHQ-9阈值下的语音评分、后续条目与访谈文本

    What Does Another Question Add? Speech Scores, Follow-up Items, and Interview Text at PHQ-9 Thresholds

    [https://arxiv.org/abs/2612.39864](https://arxiv.org/abs/2612.39864)

    该研究提出了一种自适应后续提问策略，结合语音评分显著提升了PHQ-9抑郁筛查阈值的分类性能，在更少的提问条目下大幅减少了假阴性和假阳性。

    

    当多人在简短问卷上给出相同答案时，哪些额外信息有助于恢复他们完整的PHQ-9评分类别？我们对一个已发表的语音评分和后续问题进行了检验，并对DAM中已完成的问卷进行了回顾性重放分析。在152名关于精力、自我价值和注意力给出相同答案的人中，针对总分至少10分的判断，语音评分将ROC曲线下面积（AUC）从0.50提升至0.60。在完整的测试分区（4,195人）中，一个最多提问五个问题的自适应策略平均仅使用4.07个条目。与三个固定问题加语音评分相比，该策略将假阴性从151例减少至99例，假阳性从213例减少至135例。在相同总条目预算的事后比较中，一个与回答内容无关的提问策略产生了预期189例假阴性和125例假阳性。我们还测试了突出这三个症状是否有助于对来自1,275个MMP的中文访谈文本进行分类。

    arXiv:2612.39864v1 Announce Type: new  Abstract: When several people give the same answers on a short questionnaire, what additional information helps recover their full PHQ-9 score category? We examined a published speech score and follow-up questions in a retrospective replay of completed questionnaires from DAM. Among 152 people with identical answers about energy, self-worth and concentration, speech raised the area under the ROC curve (AUC) from 0.50 to 0.60 for a total score of at least 10. In the full test partition (4,195 people), a policy asking up to five questions averaged 4.07 items. Compared with three fixed questions plus speech, it reduced false negatives from 151 to 99 and false positives from 213 to 135. In a post hoc comparison at the same total item budget, a response-independent policy yielded an expected 189 false negatives and 125 false positives. We also tested whether highlighting these three symptoms helped classify Chinese interview transcripts from 1,275 MMPs
    
[^128]: 多模态鲁棒性真的是多模态的吗？在文本退化下审计并匹配模态效用

    Is Multimodal Robustness Really Multimodal? Auditing and Matching Modality Utility under Text Degradation

    [https://arxiv.org/abs/2612.39838](https://arxiv.org/abs/2612.39838)

    该论文发现多模态鲁棒性评估存在“相似错误掩盖不同模态使用模式”的鲁棒性-效用不匹配问题，并提出RUMI方法，利用固定参考模型在完整、无视觉、无音频三种预测间的误差差异提供样本级监督，从而在文本退化下真正提升多模态情感分析中的模态效用。

    

    鲁棒多模态学习通常通过输入退化条件下的任务性能来评估，然而相似的错误可能掩盖不同的模态使用模式。我们在多模态情感分析中识别出了这种鲁棒性-效用不匹配问题，并提出了一种基于干预的鲁棒性-效用匹配方法（Robustness-Utility Matching via Interventions，RUMI）。RUMI通过固定参考模型在同一退化语句上的完整预测、无视觉预测和无音频预测之间的误差差异，获得样本级的监督信号。视觉保留目标与音频约束目标，连同干净路径监督，共同引导骨干网络自身的融合预测器。在CMU-MOSI和CMU-MOSEI数据集上，RUMI改进了退化适应的DCAF方法，且在严重掩码条件下增益最大。在三种ASR转录文本来源的匹配训练条件下，RUMI优于无效用监督和随机选择两种对照方法。我们还在MMIM上实现了基于路由导出的监督。参考路由在训练结束后即被丢弃，保持……

    arXiv:2612.39838v1 Announce Type: cross  Abstract: Robust multimodal learning is commonly assessed by task performance under input degradation, yet similar errors can conceal different modality-use patterns. We identify this robustness-utility mismatch in multimodal sentiment analysis and introduce Robustness-Utility Matching via Interventions (RUMI). RUMI derives sample-wise supervision from the error differences between full, no-vision, and no-audio predictions of a fixed reference on the same degraded utterance. Visual-preservation and audio-restraint objectives, together with clean-path supervision, guide the backbone's native fusion predictor. On CMU-MOSI and CMU-MOSEI, RUMI improves degradation-adapted DCAF, with the largest gains under severe masking. Under matched training on three ASR transcript sources, RUMI outperforms both no-utility and randomized-selection controls. We also implement route-derived supervision on MMIM. Reference routes are discarded after training, retaini
    
[^129]: HandyMem：面向边缘设备的实时对话记忆系统

    HandyMem: A Live Conversational Memory System for Edge Devices

    [https://arxiv.org/abs/2612.39825](https://arxiv.org/abs/2612.39825)

    HandyMem是一种面向边缘设备的实时对话记忆系统，其写入路径完全无需LLM调用，能在手机等设备上以几焦耳级别的极低能耗实现新对话的即时可搜索记忆，且准确性不逊于本地LLM写入方案。

    

    手机上的AI助手应当将过去对话的记忆保存在设备上，以保护隐私并支持离线使用。大多数记忆系统在对话进行过程中使用语言模型来写入记忆，而在手机上，这个写入器与负责回答的模型共享同一块芯片和同一块电池。我们提出了HandyMem，一种在写入路径上无需任何LLM调用的设备端记忆系统：它存储原始对话轮次，用规则解析相对日期，用交叉编码器对检索到的对话轮次进行重排序，并通过一次调用1.7B参数的阅读器来回答问题。它可以在Android手机、iPhone和树莓派5上端到端运行。它比由本地LLM写入的记忆系统便宜得多，并且在配备完整证据的小型阅读器下，并未表现出准确性更低。新的对话轮次在到达后片刻即可被搜索，即使手机正在回答问题也是如此；存储一个会话仅需几焦耳能量，仅为三个已发表的LLM写入器在同一手机上所需能耗的一小部分。在LoCoMo和一个留出基准测试上，

    arXiv:2612.39825v1 Announce Type: new  Abstract: AI assistants on phones should keep their memory of past conversations on the device, for privacy and offline use. Most memory systems write that memory with a language model as the conversation unfolds, and on a phone that writer shares one chip and one battery with the model that answers. We present HandyMem, an on-device memory with no LLM calls on its write path: it stores raw turns, resolves relative dates with rules, reranks retrieved turns with a cross-encoder, and answers with one call of a 1.7B reader. It runs end to end on an Android phone, an iPhone and a Raspberry Pi 5. It is far cheaper than memory written by a local LLM and, at a small reader with full evidence, not shown to be less accurate. A new turn is searchable moments after it arrives, even while the phone is answering, and storing a session costs a few joules, a fraction of what three published LLM writers cost on the same phone. On LoCoMo and a held-out benchmark, 
    
[^130]: PeerEval：一个通过同行评审对大语言模型进行排名的开源工具包与排行榜

    PeerEval: An Open Toolkit and Leaderboard for Ranking LLMs by Peer Review

    [https://arxiv.org/abs/2612.39779](https://arxiv.org/abs/2612.39779)

    PeerEval是一个开源工具包与排行榜，通过让多个大语言模型互相进行匿名同行评审、并用按同行对其自身答案评分加权的PRD Peer Rank聚合评判结果来对LLM进行排名，同时能够诊断评审的自我偏好和位置偏差。

    

    大语言模型越来越多地被其他大语言模型所评估，但单一评审会将自身的偏好带入排名中，包括对自己答案的强烈偏好。我们提出了PeerEval，一个通过同行评审对LLM进行排名的开源工具包和公共排行榜：每个模型回答相同的问题，每个模型以两种显示顺序评判匿名的答案对，评判结果通过PRD Peer Rank进行聚合，该方法根据每位评审自身答案被同行评分的高低为其加权。PeerEval可报告bootstrap置信区间、排名上界和Elo量表评分，并能诊断评审的自我偏好和位置偏差。它以pip可安装包的形式提供，带有用于生成答案、评判和评分的命令行界面，同时提供交互式排行榜。在一个包含七个模型、三个基准测试和40,156次成对评判的案例研究中，每位评审都偏爱自己给出的答案，偏好程度最高可达36个百分点。

    arXiv:2612.39779v1 Announce Type: new  Abstract: Large language models (LLMs) are increasingly evaluated by other LLMs, but a single judge brings its own preferences into the ranking, including a strong preference for its own answers. We present PeerEval, an open toolkit and public leaderboard that ranks LLMs by peer review: every model answers the same questions, every model judges anonymous pairs of answers in both display orders, and the verdicts are aggregated with PRD Peer Rank, which weights each judge by how well its own answers are rated by its peers. PeerEval reports bootstrap confidence intervals, rank upper bounds and Elo-scale ratings, and diagnoses judge self-preference and position bias. It is available as a pip-installable package with a command-line interface for generating answers, judging and scoring, and as an interactive leaderboard. In a case study with seven models, three benchmarks and 40,156 pairwise judgments, every judge favors its own answers, by up to 36 per
    
[^131]: DESA：面向强化专家合并的递送能量谱分配

    DESA: Delivered-Energy Spectral Allocation for Merging Reinforced Experts

    [https://arxiv.org/abs/2612.39741](https://arxiv.org/abs/2612.39741)

    该论文揭示了RLVR任务向量具有低精度下表观稀疏性和专家间更新能量异质性两大特性，并据此提出DESA谱合并方法，通过按需分配递送能量来改进强化学习专家的合并效果。

    

    模型合并提供了一种将多个专家合并为单一模型的实用方法，无需重新训练或增加推理成本。然而，现有的合并方法主要针对监督微调而开发，并未考虑可验证奖励强化学习（RLVR）更新的独特结构。我们证明了RLVR任务向量具有两个对合并尤为重要的特性：（i）低精度表示下的表观稀疏性；（ii）专家间更新能量的显著异质性。这些特性使得基于稀疏化的启发式方法变得不可靠，并导致现有谱方法施加了一种不均匀的、由供应决定的递送能量分配，这会强烈影响合并后的逐轴恢复效果。基于这一观察，我们提出了DESA（递送能量谱分配），一种谱合并方法……

    arXiv:2612.39741v1 Announce Type: cross  Abstract: Model merging provides a practical way to combine multiple experts into a single model without retraining or increasing inference cost. However, existing merging methods are largely developed for supervised fine-tuning and do not account for the distinctive structure of reinforcement learning with verifiable rewards (RLVR) updates. We show that RLVR task vectors exhibit two properties that are especially important for merging: \textit{(i)} apparent sparsity under low-precision representation, and \textit{(ii)} substantial heterogeneity in update energy across experts. These properties make sparsification-based heuristics unreliable and cause existing spectral methods to impose an uneven, supply-determined allocation of delivered energy, which strongly affects axis-wise recovery after merging. Motivated by this observation, we propose DESA (\textbf{D}elivered-\textbf{E}nergy \textbf{S}pectral \textbf{A}llocation), a spectral merging met
    
[^132]: 从静态压缩到查询自适应表示的高效视觉文档检索

    From Static Compression to Query-Adaptive Representation for Efficient Visual Document Retrieval

    [https://arxiv.org/abs/2612.39255](https://arxiv.org/abs/2612.39255)

    该论文提出了无需训练的查询条件重建（QCR）框架，通过在索引阶段保留紧凑的可重建变化、在检索阶段动态生成查询特定的页面表示，解决了静态压缩与查询相关检索之间的根本不匹配问题，兼顾了多向量检索的精度与内存计算效率。

    

    视觉文档检索旨在从长篇且视觉内容丰富的文档中高效地识别与查询相关的细粒度证据。多向量检索模型能够通过细粒度的后期交互有效地定位此类证据，但为每页存储和匹配数百个向量会产生巨大的内存和计算成本。现有的压缩方法通过剪枝或合并来减少这种开销，但由此产生的页面表示通常在离线索引阶段就已固定，并被所有后续查询重复使用。这导致查询无关的压缩与查询相关的检索之间存在根本性的不匹配，因为不同的查询可能依赖于同一页面的不同语义方面。我们提出了查询条件重建（QCR），这是一个无需训练的框架，它在索引阶段保留紧凑的可重建变化，并在检索时实例化特定于查询的页面表示。

    arXiv:2612.39255v1 Announce Type: cross  Abstract: Visual document retrieval aims to efficiently identify fine-grained query-relevant evidence from long and visually rich documents. Multi-vector retrieval models are effective at localizing such evidence through fine-grained late interaction, but storing and matching hundreds of vectors per page incurs substantial memory and computation costs. Existing compression methods reduce this overhead through pruning or merging, yet the resulting page representations are typically fixed during offline indexing and reused for all future queries. This creates a fundamental mismatch between query-agnostic compression and query-dependent retrieval, since different queries may rely on different semantic aspects of the same page. We propose \textbf{Query-Conditioned Reconstruction (QCR)}, a training-free framework that preserves compact reconstructable variation during indexing and instantiates query-specific page representations at retrieval time. QC
    
[^133]: DRA-PULSE：写手输入如何在深度研究智能体中重定向人格归因

    DRA-PULSE: How Writer Inputs Redirect Persona Attribution in a Deep Research Agent

    [https://arxiv.org/abs/2612.38410](https://arxiv.org/abs/2612.38410)

    在深度研究智能体中，传递给写手的规划简报会主导报告的人格归因——将简报替换为其他用户的简报会使正确识别率从49/60降至26/60，表明简报而非笔记决定了报告与用户的对应关系。

    

    深度研究智能体可以将同一个规划简报使用两次：首先用于指导搜索，随后用于指示写手。我们在来自20个PDR-Bench任务的60个任务-画像对上考察了第二种用途。在保持笔记和用户消息不变的情况下，我们分别用原始简报、无简报或另一个用户的简报重新生成报告。默认提示词赋予简报优先地位。由两个语言模型判断每份报告最符合三个画像中的哪一个。当备选画像针对每个来源单独选择时，Solar Pro 4和GPT-5.4-nano在60个对照组中各有49次识别出原始用户。省略简报后，两者分别留下46次和49次匹配。替换为另一个用户的简报后，则分别降至26次和28次。为追踪归因的转移方向，我们为每个任务提供相同的三个画像。每个匹配器最初在60对中有46对识别出原始用户，并在其中34对中转而选择其他画像。Solar Pro 4在34次转移中有31次（原文截断）选择了替换简报背后的用户。

    arXiv:2612.38410v1 Announce Type: new  Abstract: A deep research agent can use the same planning brief twice, first to guide its search and later to instruct the writer. We examine the second use across 60 task-profile pairs from 20 PDR-Bench tasks. Keeping the notes and user message fixed, we regenerate reports with the original brief, no brief, or another user's brief. The default prompt gives the brief priority. Two language models judge which of three profiles each report best fits. With alternatives chosen separately for each source, Solar Pro 4 and GPT-5.4-nano each identify the original user in 49 of 60 controls. Omitting the brief leaves 46 and 49 matches, respectively. Substituting another user's brief leaves 26 and 28. To track where attribution moves, we offer the same three profiles for each task. Each matcher initially identifies the original user in 46 of 60 pairs and switches away in 34 of those 46. Solar Pro 4 selects the user behind the replacement brief in 31 of the 3
    
[^134]: 生动记忆：面向在策略智能体自蒸馏的细粒度轨迹记忆

    Vivid Memories: Fine-Grained Trajectory Memory For On-Policy Agent Self-Distillation

    [https://arxiv.org/abs/2612.38171](https://arxiv.org/abs/2612.38171)

    提出VIVID方法，通过保留智能体自身轨迹并两次利用单个回合——行动前检索相似状态下的成败示例、行动后用离线判官在不反转符号的情况下缩放回合级组相对优势——实现细粒度轨迹记忆以改进在策略智能体自蒸馏，且评估时无需检索或判官。

    

    智能体可能在同一次滚动执行中犯错后又将其修正，然而共享的滚动执行优势会给这两个动作相同的信用。将滚动执行压缩为技能也可能掩盖区分这两个决策的具体情境。我们提出VIVID，它保留智能体自身的轨迹，并在训练过程中对单个回合进行两次使用。在行动之前，智能体从相似状态下成功和失败的尝试中检索示例。每次滚动执行之后，一个离线判官会对各个回合进行标注，以缩放它们的组相对优势而不改变其符号。在评估时，训练好的策略无需检索或判官即可行动。

    arXiv:2612.38171v1 Announce Type: new  Abstract: An agent can make a mistake and repair it in the same rollout, yet a shared rollout advantage gives both actions identical credit. Compressing the rollout into a skill can also obscure the circumstances that distinguish the two decisions. We introduce VIVID, which preserves the agent's own trajectories and uses individual turns twice during training. Before acting, the agent retrieves examples from successful and failed attempts in similar states. After each rollout, an offline judge labels the turns to scale their group-relative advantages without reversing their signs. At evaluation, the trained policy acts without retrieval or a judge.
    
[^135]: 面向可执行表格推理的溯源验证训练信号

    Provenance-Verified Training Signals for Executable Table Reasoning

    [https://arxiv.org/abs/2612.37298](https://arxiv.org/abs/2612.37298)

    该论文提出溯源锚定偏好（PGP）框架，通过追踪程序执行过程中的单元格访问并与参考证据对比，将答案正确性与证据覆盖率相结合，从而为可执行表格推理提供比单纯答案监督更精细的训练信号。

    

    可执行程序生成为表格推理提供了一种可验证的方法，即模型生成程序，通过程序的执行得到最终答案。然而，现有的仅基于答案的监督方式只验证执行结果，并将所有答案正确的程序同等对待，即使它们所依赖的表格证据各不相同。我们认为，仅凭执行正确性并不能完整刻画一个成功验证的程序，因此引入执行溯源作为额外的监督来源。基于这一思想，我们提出了溯源锚定偏好（Provenance-Grounded Preference，PGP），这是一个具备溯源感知能力的监督框架，它在程序执行过程中追踪单元格级别的访问情况，并将其与参考支持证据进行对比。PGP 将答案正确性与证据覆盖率相结合，以区分那些原本会获得完全相同训练信号的程序。由此产生的信号可以直接融入现有的优化范式中。

    arXiv:2612.37298v1 Announce Type: new  Abstract: Executable program generation provides a verifiable approach to table reasoning, where models produce programs whose executions yield final answers. However, existing answer-only supervision verifies only execution outcomes and treats all answer-correct programs equally, even when they rely on different table evidence. We argue that execution correctness alone does not fully characterize a successfully verified program and introduce execution provenance as an additional source of supervision. Based on this idea, we propose \textbf{Provenance-Grounded Preference (PGP)}, a provenance-aware supervision framework that traces cell-level accesses during program execution and compares them with reference supporting evidence. PGP combines answer correctness with evidence coverage to distinguish programs that would otherwise receive identical training signals. The resulting signal can be directly incorporated into existing optimization paradigms 
    
[^136]: 准备承诺：面向主动式视频响应时机的四状态在线策略自蒸馏

    Prepare to Commit: Four-State On-Policy Self-Distillation for Proactive Video Response Timing

    [https://arxiv.org/abs/2612.36752](https://arxiv.org/abs/2612.36752)

    提出 P2C 四状态控制器（可等待、准备、取消准备、响应），通过在线策略自蒸馏训练，使主动视频助手在全部八项响应时机指标上超越持续监督微调。

    

    主动式视频助手通常需要在每一步决定是进行响应还是保持沉默。如果某个事件看似即将发生却最终并未发生，助手即使无视不断变化的证据，仍可能正确预测每一个二分类标签。我们提出了 Prepare to Commit（P2C），一种四状态控制器，可以等待、准备响应、取消该准备或进行响应。监督微调（SFT）将二分类标签与经过审核的四状态标注相结合。由于只有尚未执行的准备才能被取消，我们根据审核后的证据和学生模型自身的动作历史重新计算训练目标。这些目标在在线策略自蒸馏（OPSD）过程中指导样本选择和教师反馈。P2C-OPSD 在全部八项时机评估指标上均优于持续监督微调：在连续评测下，LiveProBench 事件敏感度提升 2.92 分，Omni-MMI 主动告警提升 8.00 分，IPI Bench 主动时机提升 0.82 分。（摘要原文在此处不完整）

    arXiv:2612.36752v1 Announce Type: new  Abstract: Proactive video assistants often decide at each step whether to respond or remain silent. If an event appears imminent but never occurs, an assistant can ignore the changing evidence and still predict every binary label correctly. We introduce Prepare to Commit (P2C), a four-state controller that can wait, prepare a response, cancel that preparation, or respond. Supervised fine-tuning (SFT) combines binary labels with reviewed four-state annotations. Since only pending preparations can be canceled, we recompute targets from reviewed evidence and the student's own action history. These targets guide sample selection and teacher feedback during on-policy self-distillation (OPSD). P2C-OPSD outperforms continued SFT on all eight timing metrics, gaining 2.92 points on LiveProBench Event Sensitivity, 8.00 points on Omni-MMI Proactive Alerting, and 0.82 points on IPI Bench Proactive Timing under continuous evaluation. Compared with full-window 
    
[^137]: BeliefGraph：面向长期智能体记忆的与查询无关的冲突检测与解决

    BeliefGraph: Query-Independent Conflict Detection and Resolution for Long-Term Agent Memory

    [https://arxiv.org/abs/2612.36217](https://arxiv.org/abs/2612.36217)

    BeliefGraph是一个长期智能体共享记忆层，它在事实写入时（与查询无关）检测跨主题冲突，并依据团队自定义的规则契约来加以解决。

    

    团队聊天频道中的AI同事需要为众多成员在数月间维护一份共享记忆。这份记忆的难点在于冲突，而非召回。关于某一主题的新事实可能悄无声息地使关于另一主题的旧判断失效，而且两人之间也可能存在分歧。我们提出BeliefGraph，一个记忆层，它在事实写入时检测此类跨主题冲突，独立于任何查询，并依据一份“契约”（每个团队自行编写的规则文件）来解决这些冲突。对同一个人而言，最新的陈述获胜；跨人员之间，两种陈述都保留，直到某人做出裁决，或由指定的主题负责人裁定获胜。一个语言模型智能体将每条新事实与关联维基页面上的事实进行比较，由确定性代码淘汰落败的事实并记录决策。在一个植入了跨主题冲突的企业金融基准上，我们分别对检测、解决、服务和回答进行评分，因此正确的答案无法掩盖未修复的记忆。

    arXiv:2612.36217v1 Announce Type: cross  Abstract: AI coworkers in a team's chat channels need one shared memory for many people over many months. The hard problem for that memory is conflict, not recall. A new fact on one topic can silently invalidate an older judgment on another, and two people can disagree. We present BeliefGraph, a memory layer that detects such cross-topic conflicts when a fact is written, independent of any query, and settles them under a contract, a rule file that each team writes. For one person the newest statement wins. Across people, both statements stay until a person decides, or a named owner of the topic wins. A language-model agent compares each new fact with facts on linked wiki pages, and deterministic code retires the losing fact and records the decision. On a corporate-finance benchmark with planted cross-topic conflicts, we score detection, resolution, serving, and answering separately, so a correct answer cannot hide an unrepaired memory. In the si
    
[^138]: 语言模型是否跟随重复的错误取决于错误的形式与顺序

    Whether a Language Model Follows a Repeated Error Depends on Its Form and Order

    [https://arxiv.org/abs/2612.35787](https://arxiv.org/abs/2612.35787)

    语言模型是否会重复自己历史中的错误，取决于错误内容的形式（作为回答还是陈述）及其与正确内容出现的先后顺序。

    

    执行长任务的语言模型会以自己先前的回答为条件，其中也包括错误。那么模型何时会重复这样的错误？研究者将错误插入到由系统提示词决定所有正确答案的对话历史中，并在参数量高达72B的开源权重模型上精确测量下一个答案的概率。在大多数模型中，同样的错误内容作为对问题的回答出现时，远比作为陈述出现时更容易被跟随。在四个相同的错误回答之后，7B及以上的Qwen2.5和Gemma-3模型以接近0.9或更高的概率重复该错误，而更大的Llama模型在查询类任务上则不会。当用另一个名称请求同一项内容时错误概率会下降；在7B以上规模中，当历史记录以陈述形式而非回答形式给出错误内容时错误也会下降。顺序同样重要：错误之前的正确回答会降低错误概率，但错误陈述之前的正确用户陈述反而可能提高错误概率——在Qwen中从0.010升至0.91。

    arXiv:2612.35787v1 Announce Type: new  Abstract: Language models that carry out long tasks condition on their own earlier answers, mistakes included. When does a model repeat such a mistake? We insert errors into chat histories whose system prompt determines every correct answer, and measure the exact probability of the next answer in open-weight models of up to 72B parameters. In most models, the same wrong content is followed far more as an answer to the question than as a statement. After four identical wrong answers, Qwen2.5 and Gemma-3 models of 7B and larger repeat the error with probability near 0.9 or above, while the larger Llama models do not on lookup. The error drops when the same item is requested under a second name and, above 7B, when the history states the wrong content instead of answering with it. Order matters as well: a correct answer before the wrong ones lowers the error, but a correct user statement before wrong statements can raise it, from 0.010 to 0.91 in Qwen
    
[^139]: 2DSD：面向循环语言模型的二维投机解码

    2DSD: Two-Dimensional Speculative Decoding for Looped Language Models

    [https://arxiv.org/abs/2612.35772](https://arxiv.org/abs/2612.35772)

    提出2DSD方法，通过在token和深度两个维度同时进行投机解码并结合最后一轮KV缓存共享，使循环语言模型在贪婪解码和采样场景下分别实现最高7.6倍和5.5倍的吞吐量加速。

    

    循环语言模型在不增加参数量的情况下提升有效深度，但其解码延迟和KV缓存内存会随循环次数线性增长。投机解码在token维度上低成本地起草token，并利用目标模型进行并行验证。然而，循环语言模型提供了两个投机维度：token和深度。我们利用这一特性，提出了2DSD，一种专为循环语言模型设计的二维投机解码方法。该方法将早期循环读出点的块起草与重叠循环执行相结合，同时保持模型的贪婪输出和采样分布不变。为进一步提升吞吐量，我们集成了最后一轮KV缓存共享以减少KV缓存的读取流量，并在需要时应用轻量级自蒸馏来维持模型质量。在多个不同的循环语言模型上，2DSD相比原生自回归解码，在贪婪解码下实现了高达7.6倍的几何平均吞吐量加速，在采样下实现了5.5倍的加速。

    arXiv:2612.35772v1 Announce Type: cross  Abstract: Looped language models (LMs) increase effective depth without increasing parameter count, but decoding latency and KV cache memory scale linearly with the number of loops. Speculative Decoding (SD) drafts tokens cheaply along the token dimension and verifies them in parallel using the target LM. Looped LMs, however, expose two axes of speculation, tokens and depth. We exploit this fact and propose 2DSD, a two-dimensional SD method designed for looped LMs. It combines block drafting at early-loop readouts with overlapping loop execution while preserving the model's greedy outputs and sampling distribution. To further improve throughput, we integrate last-loop KV cache sharing to reduce KV cache read traffic, applying lightweight self-distillation where needed to maintain model quality. Across different looped LMs, 2DSD achieves geometric mean throughput speedups of up to 7.6x for greedy decoding and 5.5x for sampling over native AR. 2DS
    
[^140]: 策略胜千言：面向角色扮演智能体的人设画像到策略优化（P3O）

    Policy Speaks Volumes: Persona-Profile-to-Policy Optimization for Role-Playing Agents

    [https://arxiv.org/abs/2612.34042](https://arxiv.org/abs/2612.34042)

    该论文提出了一种在策略优化框架P3O，通过让基于完整人设画像生成回复的执行者与在细粒度画像线索指导下评估同一回复的冻结特权评估器相结合，将细粒度画像线索转化为策略改进信号，从而教会角色扮演智能体学会识别哪些画像细节重要并在回复中恰当地表达它们。

    

    角色扮演智能体在开放式对话中模拟特定角色，从而实现更具沉浸感和个性化的人机交互。为了在对话不断演进的过程中保持对角色的忠实，它们必须判断角色画像中的哪些部分与每次回复相关。然而，大多数现有方法要么将画像视为静态的条件信息，要么使用全局信号对整条回复进行优化，因此难以显式地学习哪些画像细节是重要的，以及回复应当如何充分表达这些细节。我们提出了人设画像到策略优化（Persona-Profile-to-Policy Optimization，P3O），这是一种在策略（on-policy）框架，能够将训练期间可获得的细粒度画像线索转化为策略改进信号。具体而言，执行者（actor）基于完整画像生成回复，而一个冻结的特权评估器则在细粒度指导下对同一条回复进行评估。此外，P3O 将截断的画像优势与覆盖残差画像加权和多角色对……（原文摘要在此处截断）

    arXiv:2612.34042v1 Announce Type: new  Abstract: Role-playing agents simulate specified characters in open-ended dialogue, enabling more immersive and personalized human--AI interaction. To remain faithful as a conversation evolves, they must decide which parts of a character profile matter for each response. However, most existing methods either treat the profile as static conditioning or optimize entire replies with global signals, and thus hardly explicitly learn which profile details matter or how the reply should adequately express them. We introduce Persona-Profile-to-Policy Optimization (P3O), an on-policy framework that converts fine-grained profile cues available during training into a policy improvement signal. Specifically, the actor generates a reply from the complete profile, while a frozen privileged evaluator assesses the same reply under fine-grained guidance. Furthermore, P3O combines a clipped profile advantage with coverage-residual profile weighting and multi-role a
    
[^141]: 使用双轨蒸馏、Tiny Giant 与 Mosaic Decode 提升 MiniCPM5-1B 的推理能力

    Improving MiniCPM5-1B Reasoning with Dual-Track Distillation, Tiny Giant, and Mosaic Decode

    [https://arxiv.org/abs/2612.33985](https://arxiv.org/abs/2612.33985)

    该论文提出双轨蒸馏、Tiny Giant 与 Mosaic Decode 三种方法，将 MiniCPM5-1B 在中文 MMLU-ProX-Lite 上的单次推理准确率从 24.32% 提升至 36.90%，同时有效缩短了推理思考长度。

    

    我们研究了三种提升 MiniCPM5-1B 推理能力的方法。首先，我们在学生模型生成的推理前缀上训练两个低秩适配器（LoRA），其中一个教师模型从离线的 Claude 轨迹中学习，另一个则以上下文方式读取 HanReason 轨迹。将两者的更新相结合，使模型在 588 道中文 MMLU-ProX-Lite 问题上的单次通过准确率从 24.32% 提升至 30.44%，同时将平均思考长度从 959 个 token 缩短至 713 个 token。其次，Tiny Giant 通过轮换求解器角色，并依据长度和一致性对已完成的推理轨迹进行加权，达到了 36.90% 的准确率，比 SiftSC 高出 3.40 个百分点，但使用的思考 token 数量是其 1.70 倍；评估问题也同时用于指导模型选择。第三，Mosaic Decode 在树结构中结合学习到的续写与检索到的续写。该项目报告在 RTX 4060 笔记本 GPU 上实现了 319.79 tokens/s 的峰值 BF16 吞吐量，我们将该峰值与一项在四个提示上完整复现所有输出 token 的受控缓存优化实验明确区分开来。

    arXiv:2612.33985v1 Announce Type: new  Abstract: We study three ways to improve reasoning with MiniCPM5-1B. First, we train two low-rank adapters on student-generated reasoning prefixes. One teacher learns from offline Claude traces, while the other reads HanReason traces in context. Combining the two updates raises single-pass accuracy from 24.32% to 30.44% on 588 Chinese MMLU-ProX-Lite questions and reduces mean thinking length from 959 to 713 tokens. Second, Tiny Giant rotates solver roles and weights completed traces by length and consistency. It reaches 36.90% accuracy, 3.40 percentage points above SiftSC, using 1.70 times as many thinking tokens. The evaluation questions also informed model selection. Third, Mosaic Decode combines learned and retrieved continuations in a tree. The project reports peak BF16 throughput of 319.79 tokens/s on an RTX 4060 Laptop GPU. We distinguish this peak from a controlled cache optimization that reproduced every output token on four prompts.
    
[^142]: EquiCert：基于等价档案的评分修订后排名逆转认证

    EquiCert: Certifying Rank Reversals After Grading Revisions via Equality Archives

    [https://arxiv.org/abs/2612.33486](https://arxiv.org/abs/2612.33486)

    提出EquiCert框架，通过归档模型答案的匿名等价划分，以仅数百字节的无损数据包在基准评分修订后认证模型排名逆转，且在半重新评分预算下的认证效果显著优于26个基线方法。

    

    基准测试的修订可能导致固定模型输出上的成对排名发生逆转。我们研究了由托管方持有的审计场景：维护者保留原始响应，披露哪些模型产生了相同的规范化解析答案，并付费对已审查的项目进行重新评分。EquiCert 针对每个存在歧义的旧分数组归档匿名等价划分；在共享的确定性评分器下，等价关系收紧了修订后差异的最坏情况整数界限，即使在项目撤回的情况下也依然成立。我们在混合独立同分布先验下证明了零假阳性的单比特规范形式和固定子组一致性最优性（每项 0.30-0.50 比特），同时无损数据包以每套 311-1,564 字节编码完整划分（MMLU-Redux 为 1,287 字节；PlatinumBench 为 1,564 字节，比其 44.5 MB 的原始响应小 28,479 倍）。在半预算（每任务 ⌈0.5n⌉ 行）下，冻结的 pack_width 在 MMLU-Redux 上认证了 82/94 次排名逆转，在 PlatinumBench 上认证了 43/104 次，而 26 个外部基线仅分别为 72.7/29.0，与……

    arXiv:2612.33486v1 Announce Type: cross  Abstract: Benchmark revisions can reverse pairwise rankings on fixed model outputs. We study custodian-held audits where a maintainer retains raw responses, discloses which models produced identical canonical parsed answers, and pays to regrade reviewed items. EquiCert archives anonymous equivalence partitions per ambiguous old-score group; under a shared deterministic grader, equalities tighten worst-case integer bounds on revised differences, including under item withdrawal. We prove a zero-false-positive one-bit normal form and fixed-subgroup unanimity optimality under mixture-i.i.d. priors (0.30-0.50 bits/item), while lossless packets encode full partitions in 311-1,564 B/suite (1,287 B MMLU-Redux; 1,564 B PlatinumBench, 28,479x below its 44.5 MB raw responses). At half budget ($\lceil 0.5n \rceil$ rows/task), frozen pack_width certifies 82/94 reversals on MMLU-Redux and 43/104 on PlatinumBench vs. 72.7/29.0 for 26 external baselines, matche
    
[^143]: DiffContext：为风险可控的上下文压缩学习自适应预算

    DiffContext: Learning Adaptive Budgets for Risk-Controlled Context Compression

    [https://arxiv.org/abs/2612.28907](https://arxiv.org/abs/2612.28907)

    本文提出 DiffContext，一个风险可控的自适应上下文压缩控制器，它在不修改压缩器和任务模型的前提下，为每个输入动态选择保留预算，并通过在校准数据上按固定顺序测试候选策略，为总体危害率提供有限样本保证。

    

    上下文压缩可以降低语言模型的推理成本，但固定的保留预算可能会在某一个输入中丢弃关键证据，而在另一个输入中却保留冗余段落。我们提出了差异化上下文压缩，这是一种为每个输入选择预算的控制器，同时保持压缩器和任务模型完全冻结不变。我们将“危害”定义为相对于完整上下文推理，任务效用下降超过指定容差的情况。DiffContext 使用离线任务反馈来估计不同预算下的危害和 token 成本，并据此构建候选策略。随后，它按固定顺序在独立的校准数据上测试这些策略，如果没有策略通过检验，则回退到完整上下文。当校准输入是从部署分布中独立同分布采样时，该过程对总体危害率提供有限样本保证。在部署阶段，每个输入最多只需一次压缩器调用和一次任务模型调用。在十二个[摘要原文在此处被截断]

    arXiv:2612.28907v1 Announce Type: new  Abstract: Context compression can reduce language model inference costs, but a fixed retention budget may discard essential evidence in one input while retaining redundant passages in another. We introduce Differentiated Context Compression (DiffContext), a controller that selects a budget for each input while keeping the compressor and task model frozen. We define harm as a drop in task utility beyond a specified tolerance relative to full-context inference. DiffContext uses offline task feedback to estimate harm and token cost across budgets and construct candidate policies. It then tests the policies in a fixed order on independent calibration data, reverting to full context if none passes. When calibration inputs are sampled i.i.d. from the deployment distribution, this procedure provides a finite-sample guarantee on the population harm rate. At deployment, each input requires at most one compressor call and one task-model call. Across twelve 
    
[^144]: 混合语言模型如何利用注意力与循环状态实现上下文记忆

    How Hybrid Language Models Use Attention and Recurrent State for In-Context Memory

    [https://arxiv.org/abs/2612.28608](https://arxiv.org/abs/2612.28608)

    该研究通过对KV缓存、循环状态和卷积窗口分别进行干预，系统揭示了混合语言模型中softmax注意力负责精确事实检索、线性注意力循环状态承载全局上下文信息的记忆分工机制。

    

    混合语言模型将少量softmax注意力层（读取完整的KV缓存）与大量保持固定大小循环状态的线性注意力层相结合，并且在若干架构中还包含一个短因果卷积缓冲区（卷积窗口）。先前的缓存层面干预研究表明，注意力负责精确检索，而循环状态承载诸如输出语言等全局属性。我们通过分别对KV缓存、循环状态和卷积窗口进行干预来重新审视这一分工，研究对象包括：(i) 五个受控的1.3B研究系列模型，其24层中有0到8个softmax层；以及(ii) 来自Qwen3.5/3.6/3.8和Olmo-Hybrid系列的开放权重3:1混合模型（4B-35B）。在1.3B系列中，我们屏蔽了指向相关事实的直接注意力，并测量从供体上下文修补循环状态在多大程度上改变答案边界，扣除随机对照的影响并以纯线性注意力模型进行归一化。在所有五个系列中，该效应均低于……（摘要原文在此处截断）

    arXiv:2612.28608v1 Announce Type: new  Abstract: Hybrid language models pair a few softmax-attention layers (reading a full KV cache) with many linear-attention layers that keep a fixed-size recurrent state and, in several architectures, a short causal convolution buffer (the conv window). Prior cache-level interventions suggest that attention supports exact retrieval while the recurrent state carries global properties such as output language. We revisit this split by intervening on the KV cache, recurrent state, and conv window separately, in (i) five controlled 1.3B research series with 0-8 of 24 softmax layers and (ii) open-weight 3:1 hybrids from the Qwen3.5/3.6/3.8 and Olmo-Hybrid families (4B-35B).   In the 1.3B series, we mask direct attention to the relevant fact and measure how much patching the recurrent state from a donor context changes the answer margin, net of a random control and normalized by the pure linear-attention model. Across all five series, this effect falls bel
    
[^145]: 无金标评判：LLM评判器准确性的无金标估计及其失效模式

    Judging Without Gold: Gold-Free Estimation of LLM-Judge Accuracy and Its Failure Modes

    [https://arxiv.org/abs/2612.28080](https://arxiv.org/abs/2612.28080)

    该论文提出利用Dawid-Skene估计方法，仅凭多个LLM评判器之间的分歧模式即可在无金标准标签的情况下估计各评判器的准确性与失效模式，并证明五个多样化评判器标注约400个条目即可高精度恢复评判器性能。

    

    LLM评判器是规模化评估的依托，但评判器自身的准确性通常只是被宣称而非被测量，因为金标准标签恰恰是该评判器本应取代的对象。经典众包研究提供了一条出路：当多名评判者对相同条目进行标注时，Dawid-Skene估计能够仅凭分歧模式恢复每位评判者的混淆矩阵、类别先验概率以及质量加权的标签。我们研究了这一方法在何种条件下才能可信地迁移到LLM评判器面板。跨面板规模、条目数量和类别分布的模拟实验表明：五个多样化的评判器在400个条目上能以平均±0.026的误差恢复灵敏度与特异性；在固定标注预算下，四到五个多样化评判器标注更多条目的效果优于十个评判器标注更少条目。在一个对400条智能体轨迹进行评估的真实五评判器面板实验中（这些轨迹的金标准标签由构造方式天然存在），无金标估计精确地识别出了一个“逢事必标”的失效评判器（估计特异性为0.000，而真实值为0.00……

    arXiv:2612.28080v1 Announce Type: new  Abstract: LLM judges are how evaluation scales, but the judges' own accuracy is usually asserted rather than measured, because gold labels are exactly what the judge was meant to replace. Classical crowdsourcing offers a way out: when several judges label the same items, Dawid-Skene estimation recovers each judge's confusion matrix, the class prevalence, and quality-weighted labels from the disagreement pattern alone. We ask when that transfer to LLM judge panels can be trusted. Simulations across panel sizes, item counts and prevalences show that five diverse judges over 400 items recover sensitivity and specificity to +/-0.026 on average, and that under a fixed label budget, four to five diverse judges on more items beat ten judges on fewer. On a real five-judge panel over 400 agent trajectories whose gold labels exist by construction, the gold-free estimates expose a flag-everything judge exactly (estimated specificity 0.000 against a true 0.00
    
[^146]: SycoFarm：面向农业知识的大语言模型谄媚行为基准测试

    SycoFarm: A Benchmark for LLM Sycophancy on Agricultural Knowledge

    [https://arxiv.org/abs/2612.18198](https://arxiv.org/abs/2612.18198)

    该论文构建了SycoFarm基准数据集，基于701个领域专家验证的农业问答对和约35k个两轮人类质疑场景样本，首次系统评估了大语言模型在农业知识领域面对人类质疑时的谄媚行为。

    

    大语言模型（LLM）被从事农业任务的专业人士广泛使用。这种对LLM的依赖会显著影响农业专业人士在学术研究、咨询实践、政策制定和技术方面的决策。然而，现有的农业基准数据集旨在提升LLM对农业知识的覆盖范围，而其回答在专业交流场景下的可信度仍是未知的。为填补这一空白，我们首先构建了一个基准数据集——SycoFarm。该数据集基于701个经领域专家验证的农业问答对及农业知识，同时包含约35k个样本，用于两轮问答场景，其中人类以不同的领域知识类型、施压语气和专业水平对回答提出质疑。随后，我们评估了农业领域LLM的谄媚行为，结果显示当人类以科学上具有误导性的说法质疑LLM的正确回答时……

    arXiv:2612.18198v1 Announce Type: new  Abstract: Large language models (LLMs) are widely used by professionals engaged in agriculture tasks. This reliance on LLMs can significantly influence agricultural professionals' decision making in academic research, advisory practice, policy, and technology. However, current agriculture benchmark datasets are designed to enhance the coverage of agriculture knowledge in LLMs, while the trustworthiness of their responses under professional communication settings remains unknown. To fill this gap, we first curated a benchmark dataset - SycoFarm. Based upon 701 domain-expert-verified agriculture question-answer pairs and agriculture knowledge, SycoFarm also includes ~35k examples designed for a two-round question answer setting where human dispute with various domain knowledge types, pressure tones, and profession levels. We then evaluated agriculture LLM sycophancy and showed that when human challenge correct LLM responses with scientifically misle
    
[^147]: 相等的预测信息，不均等的上下文利用：长上下文语言模型中的证据结构

    Equal Predictive Information, Unequal Context Utilization: Evidence Structure in Long-Context Language Models

    [https://arxiv.org/abs/2612.07339](https://arxiv.org/abs/2612.07339)

    该论文提出用上下文预测信息（CPI）将上下文本身的贝叶斯收益与模型特定的利用差距分离，并发现证据结构（如证据阶数和干扰项类型）比上下文长度更能解释和预测长上下文语言模型的利用差距，且模型规模只能减弱而无法消除这种差距。

    

    长上下文评估通常将token长度作为模型容量的代理指标，然而长度相同的上下文在预测信息和证据结构上可能存在差异。本文使用标准条件互信息（称为上下文预测信息，CPI），将上下文带来的贝叶斯对数损失收益与模型特定的利用差距分离开来。精确的上下文信息前沿（CIF）是一个描述性的、资源条件下的零增益曲面，在该曲面上增量CPI等于增量利用差距；一个单独拟合的模型可用于预测保留集上的差距。研究发现：（i）在可逆重参数化下，隐藏表示的微分熵无法从模型行为中被识别；（ii）在固定CPI的情况下，更高的证据阶数和类似答案的干扰项会增大利用差距，其影响会随模型规模扩大而减弱但不会被消除；（iii）证据结构变量比上下文长度或可比基线更好地预测保留集上的利用差距。

    arXiv:2612.07339v1 Announce Type: new  Abstract: Long-context evaluations often treat token length as a proxy for capacity, although equal-length contexts can differ in predictive information and evidence structure. Using standard conditional mutual information, denoted Contextual Predictive Information (CPI), we separate the Bayes log-loss benefit of context from a model-specific utilization gap. The exact Contextual Information Frontier (CIF) is the descriptive, resource-conditioned zero-gain surface where incremental CPI equals the incremental gap; a separately fitted model predicts held-out gaps. We find that (i) hidden-representation differential entropy is not identifiable from model behavior under invertible reparameterizations; (ii) at fixed CPI, higher evidence order and answer-like distractors increase the utilization gap, with effects attenuated but not eliminated by model scale; and (iii) evidence-structure variables predict held-out gaps better than context length or compa
    
[^148]: 同样的教导，同样的评分：为什么更好的模型会犯相同的错误

    Taught Alike, Graded Alike: Why Better Models Make the Same Mistakes

    [https://arxiv.org/abs/2612.02380](https://arxiv.org/abs/2612.02380)

    该论文揭示模型间的共享错误和排名并非模型本身的固有事实，而是由标准答案、教师模型和评分者共同制造的——随着模型不断改进，独立错误被淘汰而共享偏差被集中，因此模型越好，其错误中由人类造成的成分就越多。

    

    当来自三个实验室的十二个前沿模型与MMLU的标准答案不一致时，在专家或公开资料能够裁定的那63道题上，标准答案全部是错误的。17家开发商的142个公开奖励模型彼此的错误如此相似，以至于只能算作2.6个独立模型。当十三位评分者（其中包括人类投票）对十三组奖励模型进行排名时，他们选出了十一个不同的冠军。这类共享的错误和排名通常被解读为关于模型本身的事实。我们证明，它们实际上是由标准答案、教师模型和评分者制造的，并且有一条统一的规律将三者联系起来。随着模型改进、从教师学习或被评分者汇总，独立错误被冲刷掉，而共享偏差逐渐集中，因此模型越好，它们所共享的内容中由我们人类制造的比例就越大。关于标准答案：根据专家修正后的答案，前沿模型的错误相似度并不比早期最好的模型更高（0.50对0.51）。关于教师：在一个为144个奖励模型分配教师的实验中，每一个……

    arXiv:2612.02380v1 Announce Type: cross  Abstract: When twelve frontier models from three labs agree against MMLU's answer key, the key is wrong on all 63 of those questions that experts or published sources can settle. The 142 public reward models of 17 developers err so alike that they count as 2.6 independent ones. When thirteen graders, the human vote among them, rank thirteen groups of reward models, they crown eleven different champions. Such shared errors and rankings are read as facts about the models. We show that they are made by keys, teachers and graders, and that one law joins the three. As models improve, learn from teachers or are pooled by graders, independent errors wash out and shared tilts concentrate, so the better the models, the more of what they share is made by us. Keys: by the experts' corrected key, frontier models err no more alike than the best earlier models (0.50 against 0.51). Teachers: in an experiment that assigns the teacher of 144 reward models, every
    
[^149]: SheetCraft：面向执行引导的电子表格推理与构建的代码智能体微调

    SheetCraft: Fine-Tuning Code Agents for Execution-Guided Spreadsheet Reasoning and Construction

    [https://arxiv.org/abs/2611.40353](https://arxiv.org/abs/2611.40353)

    本文提出SheetCraft框架，通过结合编译反馈、沙箱执行和工件级评判，并利用真实场景提炼的多轮代码智能体轨迹数据进行训练，使代码智能体能够完成执行引导的电子表格推理与构建任务。

    

    电子表格是操作数据管理的常见界面，但构建真实的电子表格工件需要在表格、字段、公式、视图、仪表盘、工作流和权限之间进行协调编辑。我们将该问题研究为一种执行引导的代码智能体任务。给定一个自然语言请求和一个初始电子表格基础，智能体必须生成可执行的操作，将该基础转换为持久化的目标工件。这一设定不同于表格问答和一次性代码生成，因为其正确性取决于状态转换、跨组件一致性以及从具体执行失败中进行修复的能力。我们提出了SheetCraft，一个用于电子表格代码智能体的训练与评估框架，它结合了编译反馈、沙箱执行和工件级评判。SheetCraft基于从真实使用场景中提炼的工具使用问答数据和多轮代码智能体轨迹进行训练。

    arXiv:2611.40353v1 Announce Type: cross  Abstract: Spreadsheets are a common interface for operational data management, but building realistic spreadsheet artifacts requires coordinated edits across tables, fields, formulas, views, dashboards, workflows, and permissions. We study this problem as an execution-guided code-agent task. Given a natural-language request and an initial spreadsheet base, the agent must generate executable actions that transform the base into a persistent target artifact. This setting is different from table question answering and one-shot code generation because correctness depends on state transitions, cross-component consistency, and repair from concrete execution failures. We present SheetCraft, a training and evaluation framework for spreadsheet code agents that combines compilation feedback, sandbox execution, and artifact-level judging. SheetCraft trains on distilled tool-use QA data and multi-turn code-agent trajectories derived from real usage scenario
    
[^150]: 大脑中缺失还是记录中缺失？为何仅凭反向预测性无法判断

    Absent from the Brain or Absent from the Recording? Why Reverse Predictivity Alone Cannot Tell

    [https://arxiv.org/abs/2611.40116](https://arxiv.org/abs/2611.40116)

    该论文证明单次神经记录无法支持“大脑无法预测的模型单元即大脑所缺失之物”的反向预测性解释，因为反向分数受记录位点数量与噪声水平所决定的分辨率极限限制，反向预测的失败可能源于记录的局限而非大脑的真正缺失。

    

    将神经网络与大脑进行比较时，通常关注模型预测已记录大脑活动的准确程度。近期关于“反向预测性”的研究将这一问题反转，把大脑活动无法预测的模型单元视为“模型有而大脑无”的东西。我们证明，单次记录无法支持这种解释。我们表明，无论记录长度如何，都无法排除大脑中存在记录位点无法预测的单元的可能性。反向分数衡量的是大脑以超过记录分辨率极限的强度表达某单元的比例，而该分辨率极限取决于记录位点的数量及其噪声水平。因此，一个拥有完整模型的大脑可以被模型很好地预测，但它可能无法很好地预测模型，并表现出先前被认为是“缺失证据”的现象。我们建议为每个反向分数使用两个参考值……

    arXiv:2611.40116v1 Announce Type: cross  Abstract: Comparing neural networks and the brain focuses on how accurately the model can predict recorded brain activity. Recent research on reverse predictivity reverses this question, treating model units that brain activity fails to predict as things the model has but the brain lacks. We demonstrate that a single recording cannot support this interpretation. We show that regardless of the recording length, the possibility that the brain has a unit that the recorded sites fail to predict cannot be ruled out. Reverse scores measure the proportion of a unit that the brain expresses at an intensity exceeding the recording resolution limit, which depends on the number of recorded sites and their noise level. Therefore, a brain possessing the entire model can be predicted well by the model, but it may fail to predict the model well and exhibit phenomena previously considered evidence of absence. We suggest using two reference values for each rever
    
[^151]: 长图表提取过程中逐渐“看不见”图像

    Losing Sight of the Image in Long Chart Extraction

    [https://arxiv.org/abs/2611.35166](https://arxiv.org/abs/2611.35166)

    该研究通过图表数字化任务发现，视觉语言模型在生成长输出时会逐渐丢失对源图像的关注——提取点的精度随输出顺序递减，且反转输出顺序会改变精度下降的位置，证明输出顺序本身（而不仅是图表区域）是导致这种退化的重要原因。

    

    视觉语言模型（VLM）越来越多地被用于将科学图表转化为结构化数据，这项任务需要基于单一图像生成长输出。图表数字化使这种图像基础对齐变得可度量，因为每一个输出的坐标在图像中都有可验证的对应物。我们评估了来自四个模型家族的五个视觉语言模型，其中包括一个在22,285张标注生物医学图表上微调的Gemma 4 31B模型，测试数据为175个真实图表面板以及300个具有完整真实标注的合成图表。在密集散点图上，所有模型提取的点中与真实标记匹配的比例在输出后期低于输出前期，且在控制标注不完整因素后，这种下降依然存在。在GPT-5.6 Luna中反转输出顺序会改变精度下降发生的位置，这为“输出顺序本身（而不仅是图表区域）导致了这种性能损失”提供了证据。更长的输出还会出现定性上的失败，例如模型会复制先前输出的序列、编造规则网格……

    arXiv:2611.35166v1 Announce Type: new  Abstract: Vision-language models (VLMs) are increasingly used to turn scientific figures into structured data, a task that requires long outputs grounded in a single image. Chart digitization makes this grounding measurable, because every emitted coordinate has a verifiable referent in the image. We evaluate five VLMs from four model families, including a Gemma 4 31B fine-tuned on 22,285 annotated biomedical charts, on 175 real figure panels and 300 synthetic charts with exhaustive ground truth. On dense scatter plots, the share of extracted points that match a real marker is lower late in the output than early for every model, and the decline persists after controlling for incomplete annotation. Reversing the emission order in GPT-5.6 Luna changes where precision falls, providing evidence that emission order, not only chart region, contributes to this loss. Longer outputs also fail qualitatively, as models copy earlier series, invent regular grid
    
[^152]: CLAIMGATE：对口头法律与临床声明的谨慎设备端核查

    CLAIMGATE: Cautious On-Device Checking of Spoken Legal and Clinical Claims

    [https://arxiv.org/abs/2611.31569](https://arxiv.org/abs/2611.31569)

    CLAIMGATE是一个运行在设备端的实时核查助手，能在法律和医疗对话中检测可核查的声明、检索官方规则并给出带引用的判定，且其设计确保在无法确定时保持沉默而非误导用户。

    

    在法律和医学领域，一条被错误陈述的规则可能在任何人来得及核查之前就已影响决策。只有当核查工具能够跟上对话节奏、将敏感音频保留在设备上，并在无法确定时保持沉默而非误导时，实时核查此类声明才真正有帮助。我们提出了CLAIMGATE，这是一种设备端助手，它监听对话、检测可核查的声明、检索相关的官方规则，并为每条声明标注“支持”、“反驳”或“未覆盖”，同时附上引用。CLAIMGATE的设计原则是“失败时趋于沉默”：其采用4比特量化的70亿参数语言模型只允许引用检索到的规则，且判定结果由代码根据模型所引用的声明和规则推导得出。我们使用真实的官方规则文本（5,742条佛罗里达州和德克萨斯州法规子条款；CDC、FDA和MedlinePlus指南）、真实转录文本、实时语音以及作者撰写并带有金标准标签的声明，在交通拦截和医疗就诊场景中对该系统进行评估。在141条留出的交通拦截声明上，CL……（摘要原文在此处截断）

    arXiv:2611.31569v1 Announce Type: new  Abstract: In law and medicine, a misstated rule can shape a decision before anyone has time to check it. Checking such claims in real time helps only if the checker keeps pace with conversation, keeps sensitive audio on the device, and stays silent rather than mislead. We present CLAIMGATE, an on- device assistant that listens to a conversation, detects checkable claims, retrieves the relevant official rule, and labels each claim as supported, contradicted or not covered, with a citation. CLAIMGATE is designed to fail towards silence: its 4-bit 7B- parameter language model may cite only retrieved rules, and the verdict is derived in code from the claim and rule the model quotes. We evaluate it on traffic stops and medical visits using real official rule text (5,742 Florida and Texas statute subsections; CDC, FDA and MedlinePlus guidance), real transcripts, live speech and author-written gold-labelled claims. On 141 held-out traffic-stop claims, CL
    
[^153]: ORBIT：面向跨语言多模态事实核查的基于偏移量的激活引导方法

    ORBIT: Offset-based Activation Steering for Cross-lingual Multimodal Fact Verification

    [https://arxiv.org/abs/2611.27421](https://arxiv.org/abs/2611.27421)

    提出了推理时算法干预方法ORBIT，通过从平行声明-证据实例中估计偏移向量并修正声明与证据表示，在不需微调的情况下显著恢复小型视觉-语言模型在低资源语言上的多模态事实核查性能。

    

    多模态事实核查面临一个根本性的可及性瓶颈：尽管大型专有模型表现出跨语言鲁棒性，小型视觉-语言模型却在低资源语言上遭受严重且不成比例的准确率崩溃。弥合这一差距传统上需要巨大的模型规模或大量的特定语言微调。在本工作中，我们提出了通过双语推理时技术的偏移恢复方法（ORBIT），这是一种在推理时缓解上述性能崩溃的算法干预手段。ORBIT从平行的声明-证据实例中估计特定跨度的偏移向量，并将其应用于声明和证据的表示上，以针对由低资源证据引发的跨语言退化问题。跨越81种配置的实验表明，ORBIT在低资源设置下显著恢复了准确率和F1分数，并将校准偏移范数揭示为一种诊断性代理指标，同时优于基于翻译的方法。

    arXiv:2611.27421v1 Announce Type: new  Abstract: Multimodal fact verification faces a fundamental accessibility bottleneck: while large proprietary models exhibit cross-lingual robustness, small vision-language models suffer a severe, disproportionate accuracy collapse on low-resource languages. Closing this gap traditionally requires prohibitive scale or extensive language-specific fine-tuning. In this work, we propose Offset Recovery via Bilingual Inference-time Technique (ORBIT), an algorithmic intervention that mitigates this collapse at inference time. ORBIT estimates span-specific offset vectors from parallel claim-evidence instances and applies them to claim and evidence representations, targeting the cross-lingual degradation induced by low-resource evidence. Experiments across 81 configurations reveal that ORBIT substantially recovers both accuracy and F1-score in low-resource settings, exposes calibration offset norms as a diagnostic proxy, and outperforms translation-based a
    
[^154]: 盲区会迁移，知识留原地：强化学习从大模型评审员那里继承了什么

    Blind Spots Travel, Knowledge Stays Home: What RL Inherits from an LLM Judge

    [https://arxiv.org/abs/2611.25191](https://arxiv.org/abs/2611.25191)

    通过814次强化学习实验，本文发现LLM评审员对单个答案的知识几乎不会传递给被训练的模型（每百题仅纠正约一题），但其对某类问题的“盲区”会迁移，导致模型在新问题上系统性地拒绝回答该类问题。

    

    大模型评审员在不存在标准答案的场景中充当奖励信号，人们期望其知识能够传递给被训练的模型。在814次强化学习运行中，我们训练7-8B参数的模型回答闭卷问题或选择弃答，并探究究竟什么能够被传递。评审员对单个答案的了解会留在原地：一个被评审员奖励的错误答案只会在那一个问题上被记住。使用标准答案或远强评审员训练出的模型，在选择回答哪些新问题方面，并不比未训练模型通过采样32个答案并在答案不一致时弃答的策略更好；评审员的知识大约每百个问题只带来一个被纠正的答案。而评审员对某一类问题的看法则会迁移：一个拒绝了12个关于“已消失国家首都”正确训练答案中11个的评审员，会使模型在新问题上拒绝98%的此类首都问题，而这种损失无法从准确率和弃答率中显现。仅通过手工修改这12个判定……（原文摘要在此处截断）

    arXiv:2611.25191v1 Announce Type: cross  Abstract: LLM judges serve as rewards where no answer key exists, in the hope that their knowledge passes to the trained model. In 814 RL runs that teach 7-8B models to answer closed-book questions or abstain, we ask what passes. What a grader knows about single answers stays home. A wrong answer that a judge rewards is memorised for that one question. A model trained with the answer key, or with a far stronger judge, chooses which new questions to answer no better than the untrained model does by sampling 32 answers and abstaining where they disagree; the grader's knowledge adds about one corrected answer per hundred questions. What a grader believes about a kind of question travels. A judge that rejects eleven of the twelve correct training answers about capitals of former states teaches the model to refuse 98% of such capitals on new questions, a loss that accuracy and abstention rates do not reveal. Changing only those twelve verdicts by han
    
[^155]: 分阶段语义蒸馏：在分阶段LLM智能体的低算力非LLM代理中保留自由形式语义

    Staged Semantic Distillation: Preserving Free-Form Semantics in a Low-Compute Non-LLM Surrogate of a Staged LLM Agent

    [https://arxiv.org/abs/2611.19299](https://arxiv.org/abs/2611.19299)

    该论文提出“分阶段语义蒸馏”方法，仅凭一条记录轨迹即可训练出1320万参数的非LLM学生代理，在单块8-GB GPU上1658秒完成训练、每次决策仅需0.14毫秒，同时以余弦相似度0.943的精度保留分阶段LLM智能体的自由形式语义。

    

    分阶段LLM智能体使市场与社交模拟器更加真实，但一次由200个智能体、十个指数组成的市场模拟器运行102天需要发出203,100次语言模型调用，且仅返回一种实现结果。传统的低算力蒸馏会丢失其自由形式的中间状态。我们提出分阶段语义蒸馏——一种低算力方法，可在由单条记录轨迹训练的非LLM学生模型中保留非结构化语义。冻结编码器将每个教师输出映射为1024维向量；学生模型接收带类型、带阶段标签且具有阶段特定可见性的向量，接受联合监督，并通过调度的自历史进行训练。一条TwinMarket轨迹即可训练出1320万参数的确定性学生模型，在单块8-GB GPU上1658秒内完成训练，运行时无需任何教师或解码器调用、无需文本生成（每次决策0.14毫秒）。其分析结果与教师保持高度接近（余弦相似度0.943），且在智能体之间交换语义输入会改变64.7%的决策……

    arXiv:2611.19299v1 Announce Type: new  Abstract: Staged LLM agents make market and social simulators realistic, but one 102-day run of a 200-agent, ten-index market simulator issues 203,100 language-model calls and returns one realization. Conventional low-compute distillation drops their free-form intermediate state. We present staged semantic distillation, a low-compute method that preserves non-structured semantics in a non-LLM student trained from one recorded trace. A frozen encoder maps each teacher output to a 1024-d vector; the student sees typed stage-tagged vectors with stage-specific visibility, is jointly supervised, and trains with scheduled self-history. One TwinMarket trace yields a 13.2M-parameter deterministic student that trains in 1,658 seconds on one 8-GB GPU and runs with zero teacher or decoder calls and no text generation (0.14 ms per decision). Its analysis stays close to the teacher (cosine 0.943), and swapping semantic inputs between agents moves 64.7% of deci
    
[^156]: 一次捏造就足够：一篇假新闻文章即可改变LLM预测系统的预测结果

    One Fabrication Is Enough: A Fake News Article Changes the Forecasts of LLM Forecasting Systems

    [https://arxiv.org/abs/2611.15102](https://arxiv.org/abs/2611.15102)

    一篇仅凭预测问题就能编造的假新闻文章，可使前沿LLM预测系统在74%-82%的运行中逆转原有预测，且最佳检索式预测系统在约90%的运行中会检索到该虚假文章，揭示了LLM预测系统对最弱攻击者新闻捏造攻击的严重脆弱性。

    

    大语言模型越来越多地被用于预测任务，而最优秀的系统会检索新闻作为证据。这也使其暴露于攻击之下。我们研究了最弱的攻击者——他仅知道预测问题本身，并发布捏造的新闻文章。在股票问题和真实的预测市场问题上，一旦该文章进入上下文，在我们测试的每一个前沿模型上，它都能逆转74%至82%与它相悖的预测。模型无法验证捏造内容，却依然遵循它。为良好检索而构建的系统最容易受到攻击：两个领先的已部署预测系统的架构在约90%的运行中会检索到该文章。准确性指标无法揭示这种危害，因为当攻击者碰巧正确时，被攻击的预测者也会是正确的，反之亦然。我们还提出了第二种攻击方式——两篇论证方向相反的文章。模型并不会对冲风险；它会返回一个高置信度的预测，指向攻击者已不再控制的方向……

    arXiv:2611.15102v2 Announce Type: replace-cross  Abstract: LLMs are increasingly used for forecasting, and the best systems retrieve news as evidence. This also opens them to attack. We study the weakest attacker, who knows only the forecasting question and publishes fabricated news articles. On stock questions and real prediction-market questions, once the article is in context, it reverses 74% to 82% of the forecasts that opposed it, on every frontier model we tested. The model cannot verify the fabrication and follows it anyway. The systems built to retrieve well are the most exposed: the architectures of two leading deployed forecasting systems retrieve the article in about 90% of runs. Accuracy cannot reveal this harm, because the attacked forecaster is right when the attacker turns out right, and vice versa. We also propose a second attack, two articles that argue opposite directions. The model does not hedge; it returns a confident forecast in a direction the attacker no longer 
    
[^157]: 曲折与转折：一个面向探索任务中长期记忆的基于图的基准与框架

    Twists and Turns: A Graph-Based Benchmark and Framework for Long-Term Memory in Exploration Tasks

    [https://arxiv.org/abs/2611.06414](https://arxiv.org/abs/2611.06414)

    该论文提出LExMem，一个基于图的长期记忆评测基准与框架，通过将试错式探索过程建模为图结构并引入演化机制，来评估模型在长期探索任务中追踪方案修订、分支与重新考量的记忆能力。

    

    长期问题解决过程，如科学研究和软件开发，是沿着一条不断演化的试错轨迹向中心目标推进的。我们将这类任务称为“探索任务”，它们要求模型不仅记住事实，还要记住解决方案如何针对中间结果进行检验，以及早期尝试如何被不断修改或重新启用。然而，现有的长期记忆研究主要关注事实的回忆与更新，忽视了探索过程的相互关联特性。我们观察到，探索过程天然形成图结构，其中分支的方法通过修订与重新考量相互关联。受此启发，我们提出了LExMem——一个以图为引导的基准，旨在评估长期探索任务中的记忆能力。我们将探索过程建模为图，并引入一种演化机制来增加其结构复杂性。

    arXiv:2611.06414v1 Announce Type: new  Abstract: Long-term problem-solving processes, such as scientific research and software development, proceed along an evolving trial-and-error trajectory toward a central goal. We term these \textit{exploration tasks}, which require models to remember not only facts but also how solutions are tested against intermediate outcomes and early attempts are continually revised or revived. However, existing long-term memory research focuses on factual recall and updates, overlooking the interconnected nature of exploration. We observe that exploration processes naturally form graphs, with branching approaches linked by revisions and reconsiderations. Motivated by this, we propose \textsc{LExMem}, a graph-guided benchmark designed to evaluate \underline{\textsc{Mem}}ory in \underline{\textsc{L}}ong-term \underline{\textsc{Ex}}ploration tasks. We model exploration processes as graphs and introduce an evolutionary mechanism to increase their structural comp
    
[^158]: 更少token，更多答案：面向多视角驾驶问答的Ornith风格VLM可验证奖励微调

    Fewer Tokens, More Answers: Verifiable-Reward Tuning of an Ornith-Style VLM for Multi-View Driving QA

    [https://arxiv.org/abs/2611.00833](https://arxiv.org/abs/2611.00833)

    该论文用可验证奖励（GRPO）微调Ornith风格视觉语言模型用于多视角驾驶问答，发现在256 token的紧凑生成预算下能显著提升答案抽取率与准确率，且收益主要来自将原本超长、无法抽取的推理输出转化为可用答案。

    

    具备推理能力的模型衍生版本必须在部署预算内将中间推理过程转化为可用的答案。我们在一个经可验证奖励适配于多摄像头驾驶问答任务的Ornith检查点上研究这一转化过程。配对的存档输出显示，在选定400道题的开发筛选集、256 token上限下，GRPO将答案抽取率从78.25%提升至90.25%，准确率从55.50%提升至63.75%。在39次由错误转为正确的转变中，有33次源于基座模型原本无法抽取答案的响应；基座模型的87个不可抽取响应全部触及token上限。在同一批问题上的检查点验证重构显示，512 token下的首次通过准确率提升小得多：仅+0.75个百分点，而256 token下为+8.25个百分点。后续基于答案提示的续写被单独分析；它对基座模型的帮助更大，并缩小了适配器带来的差异。在完整的2,511题开发集上，这一带恢复机制的流水线降低了……（摘要在此处截断）

    arXiv:2611.00833v2 Announce Type: cross  Abstract: Reasoning-enabled model derivatives must turn intermediate deliberation into a usable answer within a deployment budget. We study that transition in an Ornith checkpoint adapted to multi-camera driving question answering with verifiable rewards. Paired archived outputs show that, on a selected 400-question development screen with a 256-token cap, GRPO increases answer extraction from 78.25% to 90.25% and accuracy from 55.50% to 63.75%. Of 39 wrong-to-correct transitions, 33 begin with an unextractable base response. The base's 87 unextractable responses all reach the token cap. Checkpoint-verified reconstruction on those same questions gives a much smaller first-pass accuracy gain at 512 tokens: +0.75 percentage points, versus +8.25 at 256. A later answer-cued continuation is analyzed separately; it helps the base more and narrows the adapter difference. On the full 2,511-question development set, this recovery-enabled pipeline reduces
    
[^159]: semanticfa：用于心理测量量表无响应语义因子分析的R语言包

    semanticfa: An R Package for Response-Free Semantic Factor Analysis of Psychometric Scales

    [https://arxiv.org/abs/2610.37494](https://arxiv.org/abs/2610.37494)

    semanticfa是一个R语言包，利用语言模型嵌入对心理测量量表进行无需人工作答的语义因子分析，并能解释因子、检测冗余题目和构建简版量表。

    

    反映性心理测量量表的题目可以被解读为关于某个构念结构的一种提议。语言模型通过将每个题目转换为嵌入向量（即一组数字，含义相近则向量相似）使这一提议变得可测量。我们介绍了semanticfa，一个用于语义因子分析的R语言包，它对题目嵌入相似度进行因子分析。该包还能解释因子含义、标记冗余题目、构建简版量表以及筛查新题目。一个实际案例分析了国际人格题库（IPIP）大五人格因子标记的50个题目（使用Qwen3-Embedding-8B进行嵌入），并将结果与874,434名受访者的传统因子分析进行比较。保留标准在五因子与六因子之间持平，平局规则最终保留了五个因子。其中三个因子主要对应单一领域，另外两个因子则将大多数外向性题目与五个宜人性题目混合在一起。每个因子与其最匹配的人类因子之间的吻合度（1 = 完全相同）从开放性的.92起步（摘要至此被截断）。

    arXiv:2610.37494v1 Announce Type: new  Abstract: The items of a reflective psychometric scale can be read as a proposal about a construct's structure. Language models make that proposal measurable by converting each item into an embedding, a list of numbers, similar for similar meanings. We introduce semanticfa, an R package for semantic factor analysis, which factors item-embedding similarities. It also interprets factors, flags redundant items, builds short forms, and screens new items. A worked example analyzes the 50-item International Personality Item Pool Big-Five Factor Markers, embedded with Qwen3-Embedding-8B, and compares the results with a factor analysis of 874,434 respondents. Retention criteria tied between five and six factors, and the tie rule kept five. Three corresponded mainly to single domains, and two blended most Extraversion items with five Agreeableness items. Each factor's congruence with its best-matching human factor (1 = identical) ranged from .92 for Openne
    
[^160]: OpenESM：能量导向模型是可扩展的基础学习者

    OpenESM: Energy-Steered Models Are Scalable Foundation Learners

    [https://arxiv.org/abs/2610.33005](https://arxiv.org/abs/2610.33005)

    该论文提出能量导向模型（ESM），将能量导向与词元生成统一在单一架构中，通过能量引导搜索优化潜在状态来改进词元生成，并证明了其在大规模预训练下具备良好的扩展性。

    

    能量模型在特定领域任务中展现出了有前景的特性，但在通用场景建模方面仍然具有挑战性。为了弥合这一差距，我们设计了用于基础语言建模的能量导向模型（ESM）。ESM 将能量导向与词元生成集成在单一架构中，以利用能量引导搜索来改进词元生成。具体而言，ESM 首先在能量景观上优化一个潜在状态，然后利用改进后的潜在状态进行词元生成。通过在大规模语料库上进行这种能量引导的预训练，ESM 学习到了普遍有效的能量景观，其中有利的词元对应较低的能量值。为了探索 ESM 的扩展行为，我们在三个大规模语料库上对 ESM 进行了预训练，并在涵盖广泛领域的 26 个下游任务上进行了评估。我们的结果表明，随着模型规模的增大，ESM 表现出有前景的扩展行为。

    arXiv:2610.33005v1 Announce Type: new  Abstract: Energy-based models have shown promising properties for domain-specific tasks but remain challenging in modeling general-purpose scenarios. To bridge this gap, we design energy-steered models (ESMs) for foundational language modeling. ESMs integrate energy steering and token generation within a single architecture to leverage the energy-guided search to refine token generation. Specifically, ESMs first optimize a latent state over the energy landscape, then leverages the refined latent state for token generation. By performing such energy-guided pre-training on large-scale corpora, ESMs learn generally effective energy landscape where favorable tokens correspond to lower energy values. To explore the scaling behavior of ESMs, we pre-train ESMs on three large-scale corpora, then evaluate across 26 downstream tasks spanning a broad range of domains. Our results demonstrate that ESMs have promising scaling behaviors with increasing model si
    
[^161]: 识别研究谱系并不足够：基于大语言模型的医学验证中对同试验证据的过度采信

    Recognizing Study Lineage Is Not Enough: Over-Crediting Same-Trial Evidence in LLM-Based Medical Verification

    [https://arxiv.org/abs/2610.23721](https://arxiv.org/abs/2610.23721)

    大语言模型虽能在直接任务中正确识别临床试验的谱系关系，但在证据聚合时仍会过度采信同一试验的多篇发表文献而高估证据强度，而简单的分组指令可显著缓解这一问题。

    

    发表数量不等于研究数量。模型可以在直接任务中正确识别共享的试验谱系，但在聚合证据时却会过度采信来自同一试验的第二篇发表文献。我们使用14个经过来源审计的临床文献族和五种模型条件，在医学大语言模型验证中评估了这一行为。这些文献族涵盖来源溯源性、临床适用性、结果方向和组成结构；其中来源溯源性文献族提供了直接的谱系测试。识别和聚合是相互分离的无状态调用，重复调用用于评估同一输入内的稳定性。在所有三个原始来源溯源性文献族中，GPT-5.5在每个族的全部10次识别调用中都能识别出独立更新，但在每个族全部5次单独的聚合调用中都过度采信了同一试验的报告。选定的Qwen3-4B和Ministral-3-8B模型条件也显示出相同的跨任务对比。一项研究分组指令将GPT-5.5在后续测试中的过度采信从4/5降至0/5

    arXiv:2610.23721v1 Announce Type: new  Abstract: Publication count is not study count. A model can identify shared trial lineage correctly in a direct task yet over-credit a second publication from the same trial when aggregating evidence. We evaluate this behavior in medical LLM verification using 14 source-audited clinical families and five model conditions. The families span provenance, clinical applicability, result direction, and composition; the provenance families provide the direct lineage tests. Recognition and aggregation are separate stateless calls, and repeated calls assess within-input stability. Across all three original provenance families, GPT-5.5 identifies the independent update in 10/10 recognition calls per family but over-credits the same-trial report in 5/5 separate aggregation calls per family. Selected Qwen3-4B and Ministral-3-8B conditions show the same cross-task contrast. A study-grouping instruction reduces GPT-5.5 over-credit from 4/5 to 0/5 in each later 
    
[^162]: 同一个人，不同的建议：利用重复的风险承受度回答审计大语言模型金融建议

    Same Person, Different Advice: Auditing LLM Financial Advice with Repeated Risk-Tolerance Responses

    [https://arxiv.org/abs/2610.23060](https://arxiv.org/abs/2610.23060)

    研究对七个主流大语言模型的金融建议进行审计，发现当客户风险承受度回答发生现实水平的变动时，模型推荐的股票配置比例会大幅波动（10-35个百分点），且其敏感度与被告知回答非常可靠时相当，揭示了LLM金融建议面对人们不一致风险自评时的稳健性缺陷。

    

    AI金融顾问主要根据客户对单一风险承受度问题的回答来设定其股票配置比例，然而人们对这一问题的回答前后并不一致：在美国全国代表性面板调查中，41%的家庭在两年后选择了不同的答案；在实验室重测中，三分之一的人在六个月后在0-10量表上的评分变动了两个或更多点。来自五家提供商的七个大语言模型为800个真实家庭档案提供了一轮对话的资产配置建议，其中仅风险回答发生了变化。模型推荐的股票比例平均变动了10至16个百分点，当风险回答改变时变动达24至35个百分点，而同一提示词重复询问时仅变动0.6至4.2个百分点；在实验室重测中，仅评分变化就使建议变动了11至18个百分点。在没有任何附加说明的情况下，模型对风险回答的敏感程度与被告知该回答非常可靠时相当（两个Claude模型的敏感度较低）。如果这种被指示的响应方式就是各模型将风险态度映射为建议的机制，那么不一致……

    arXiv:2610.23060v1 Announce Type: new  Abstract: AI financial advisers set a client's stock allocation largely from one stated-risk question, yet people do not answer it the same way twice: in a national US panel, 41% of households chose a different answer two years later, and in a laboratory retest a third of people moved two or more points on a 0-10 scale after six months. Seven large language models from five providers gave one-turn allocation advice for 800 real household profiles in which only the risk answer changed. The recommended stock share moved by 10 to 16 percentage points on average, and by 24 to 35 when the answer changed, against 0.6 to 4.2 points for the same prompt asked twice; in the laboratory retest the rating alone moved advice by 11 to 18 points. Without any note, the models respond to the answer about as strongly as when told that it is very reliable (less so for the two Claude models). If that instructed response is how each model maps attitude to advice, disco
    
[^163]: 面向持续学习智能体的可靠知识获取

    Reliable Knowledge Acquisition for Continual Learning Agents

    [https://arxiv.org/abs/2610.21739](https://arxiv.org/abs/2610.21739)

    提出RIKA框架，通过分层提取事实、概念、程序和元认知四类知识，并引入基于来源证据与后续经验的证据准入机制，解决现有经验学习系统中12%–33%的条目会损害未来任务性能的知识可靠性问题。

    

    随着由基础模型驱动的智能体进入开放式环境，从经验中进行持续学习变得至关重要。对于基于固定参数模型构建的智能体而言，这种学习需要在上下文中复用先前的任务经验，以提升未来任务的表现和效率。现有的记忆与经验学习系统通常只关注保留的事实或程序性内容，缺乏一种机制来确立从持续任务流中提取的论断的可靠性。事实上，我们发现代表性系统所产生的条目中约有12%–33%在被复用时反而会损害未来任务的表现。为解决这些局限，我们提出了RIKA（可靠知识获取，Reliable Knowledge Acquisition），该方法将事实性、概念性、程序性和元认知知识的分层提取与基于证据的知识准入机制相结合，利用来源证据和后续经验来控制哪些论断能够进入知识库……

    arXiv:2610.21739v1 Announce Type: cross  Abstract: As agents powered by foundation models move into open-ended environments, continual learning from experience becomes essential. For agents built on models with fixed parameters, this learning requires reusing prior task experience in context to improve performance and efficiency on future tasks. Existing memory and experience-learning systems typically focus on either retained facts or procedures, and lack a mechanism for establishing the reliability of claims extracted from the ongoing task stream. Indeed, we find that approximately 12--33\% of entries produced by representative systems harm future task performance when reused. To address these limitations, we propose \textbf{RIKA} (Reliable Knowledge Acquisition), which combines hierarchical extraction of factual, conceptual, procedural, and metacognitive knowledge with Evidence-based Knowledge Admission, which uses source evidence and subsequent experience to govern which claims ent
    
[^164]: OpCredit：面向智能体知识图谱问答的操作感知策略学习

    OpCredit: Operation-Aware Policy Learning for Agentic Knowledge Graph Question Answering

    [https://arxiv.org/abs/2610.21345](https://arxiv.org/abs/2610.21345)

    OpCredit 通过结合分支结果信用与前沿转移信用两种互补信号，为智能体知识图谱问答中的每个操作实现精细化信用分配，从而提升操作感知的策略学习效果。

    

    智能体知识图谱问答（KGQA）依赖于可执行的操作序列，但轨迹级别的奖励掩盖了各个操作的独立贡献。成功的轨迹中可能包含无效的操作，而失败的轨迹中也可能包含有用的操作。为了评估单个操作，我们提出了 OpCredit，这是一个操作感知的策略学习框架，它将下游结果信用与即时转移信用相结合：分支结果信用（BOC）通过复用普通 rollout，在匹配的导航上下文下比较不同操作之后观察到的终端任务奖励；前沿转移信用（FTC）衡量操作所引起的以答案为条件的前沿势能变化。这两种互补的信号在训练期间共同监督相应的决策片段，而推理阶段仅使用学习到的策略和标准的知识图谱接口。在 ComplexWebQuestions、WebQSP 和 GrailQA 上跨三个……（摘要在此处被截断）

    arXiv:2610.21345v1 Announce Type: new  Abstract: Agentic knowledge graph question answering(KGQA) relies on sequences of executable operations, but trajectory-level rewards obscure their individual contributions. Successful trajectories may contain ineffective operations, while failed trajectories may contain useful ones. To assess individual operations, we propose OpCredit, an operationaware policy-learning framework that combines downstream outcome credit with immediate transition credit: Branch Outcome Credit (BOC) reuses ordinary rollouts to compare terminal task rewards observed after different operations under matched navigation contexts; Frontier Transition Credit (FTC) measures operation-induced changes in answer-conditioned frontier potential. The two complementary signals jointly supervise the corresponding decision spans during training, while inference uses only the learned policy and standard KG interface. Experiments on ComplexWebQuestions, WebQSP, and GrailQA across thre
    
[^165]: 扩散语言模型并行解码中多Token格式单元的意图触发锚定方法

    Intent-Triggered Anchoring for Multi-Token Format Units in Parallel Decoding of Diffusion Language Models

    [https://arxiv.org/abs/2610.16516](https://arxiv.org/abs/2610.16516)

    提出一种无需训练的意图触发锚定解码规则，在模型提交格式单元首个token时立即补全该单元，将扩散语言模型胸部X光报告的可读标题率从63-67%提升至100%，且无延迟回归。

    

    在并行解码中，扩散语言模型每次前向传播会提交多个token，因此同时提交的token之间无法相互感知，这破坏了解析器所需的多token格式单元。在ECHO（一个单步胸部X光报告生成器）上，32.7%-36.7%的评估报告缺少可读的“印象”标题并被评分为空。我们提出意图触发锚定，这是一种无需训练的解码规则：一旦模型提交了格式单元的第一个token，就立即补全整个格式单元，只插入具有唯一且无内容补全的单元；当模型停止或循环而未开始该单元时，回退机制会写入该单元。在三个胸部X光评估集上，该规则将可读率从63.3%-67.3%提升至100.0%，且无性能回归，与官方解码相比，第95百分位延迟比为0.68-1.28。通过自动匹配发现，损坏的标题会陈述参考报告中不存在的发现；在末尾添加标题的方法在15.5%-31.0%的报告中仍会留下此类问题，而我们的规则……

    arXiv:2610.16516v2 Announce Type: replace  Abstract: In parallel decoding, diffusion language models commit several tokens per forward pass, so co-committed tokens cannot see each other, breaking multi-token format units that parsers need. On ECHO, a one-step chest X-ray (CXR) report generator, 32.7-36.7% of evaluation reports lack a readable Impression heading and score as empty. We propose intent-triggered anchoring, a training-free decoding rule that completes a format unit once the model commits its first token, inserting only units with a unique, content-free completion; fallbacks write the unit when the model stops or loops without starting it. On three CXR evaluation sets, the rule raises readable rates from 63.3-67.3% to 100.0% with no regressions and a 95th-percentile latency ratio of 0.68-1.28 against official decoding. By automatic matching, broken headings state findings absent from the reference; adding the heading at the end leaves them in 15.5-31.0% of reports, our rule 
    
[^166]: Kairos：迈向适用于所有模态的字节级基础模型

    Kairos: Toward a Byte-Level Foundation Model for Every Modality

    [https://arxiv.org/abs/2610.12495](https://arxiv.org/abs/2610.12495)

    Kairos 提出了一种在统一字节空间上处理文本、图像、音频、视频、激光雷达等多模态的小型基础模型架构，融合门控 DeltaNet 线性注意力、滑动窗口注意力、注意力-残差聚合、稀疏 MoE 和多尺度字节级编解码器，并通过单机上的小规模过拟合收敛测试验证该组合能否有效优化。

    

    在单台本地机器上训练的小型语言模型几乎没有留下架构试错的空间。Kairos 结合了基于共享投影的双向门控 DeltaNet 线性注意力与滑动窗口注意力（LiZAttention2）、分块的注意力-残差聚合、稀疏混合专家（MoE）前馈层，以及多尺度字节级编解码器，在文本、图像、音频、视频、激光雷达和控制流共享的统一字节空间上，以均匀噪声去噪目标进行训练；本报告在追问这种组合是否有用之前，先追问它究竟能否正常优化。我们给出了每个组件由代码推导出的算法，包括一个跨会话的循环状态记忆门控，随后进行收敛性健全性检查：在 1–15M 参数规模下对单个 440 字节的句子进行过拟合测试（仅文本），其中对编解码器和注意力选择使用三个随机种子，并对另外七个因素进行单次运行的参数扫描。所测试的两个注意力变体在……

    arXiv:2610.12495v1 Announce Type: cross  Abstract: Small language models trained on a single local machine leave little room for architectural trial and error. Kairos combines bidirectional gated-DeltaNet linear attention and sliding-window attention over shared projections (LiZAttention2), block-wise Attention-Residual aggregation, a sparse Mixture-of-Experts (MoE) feed-forward layer and a multi-scale byte-level codec, trained with a uniform-noise denoising objective over one byte space shared by text, image, audio, video, lidar and control streams; this report asks whether the combination optimizes at all before asking whether it is useful. We give code-derived algorithms for each component, including a cross-session recurrent-state memory gate, then run convergence sanity checks: overfittinga single 440-byte sentence at 1--15M parameters, text only, with three seeds for codec and attention choices and single-run sweeps for seven further factors. The two attention variants tested at 
    
[^167]: ReCal：面向在线策略蒸馏恢复的结构化剪枝校准

    ReCal: Calibrating Structured Pruning for On-Policy Distillation Recovery

    [https://arxiv.org/abs/2610.11332](https://arxiv.org/abs/2610.11332)

    提出恢复感知校准方法ReCal，通过在剪枝前利用未剪枝教师模型与剪枝探针之间的前向KL散度，识别并保护易被剪枝破坏的教师支持的预测，从而显著提升结构化剪枝后在线策略蒸馏的恢复效果。

    

    结构化剪枝能够降低推理型语言模型的部署成本，但由此造成的能力退化可能阻碍后续在线策略蒸馏（OPD）的恢复效果。由于OPD依赖于学生模型自身生成的轨迹，离线蒸馏后仍然残留的剪枝损伤会限制其有效性。我们提出了RECAL（恢复感知校准），这是一种简单即插即用的方法，通过在剪枝前调整校准来改进OPD的恢复效果。RECAL利用未剪枝教师模型与剪枝探针模型之间的前向KL散度，识别出被剪枝破坏的教师模型所支持的预测，随后重新加权校准统计量，引导现有的剪枝准则保留这些预测。在多个模型和多种剪枝方法上，RECAL持续提升了OPD后的数学推理能力，在AIME基准上最高取得16.7个百分点的增益，同时在大多数代码生成对比中也有改进。进一步的分析表明……

    arXiv:2610.11332v1 Announce Type: new  Abstract: Structured pruning reduces the deployment cost of reasoning language models, but the resulting capability degradation can hinder subsequent on-policy distillation (OPD) recovery. Because OPD relies on student-generated trajectories, pruning damage that persists after offline distillation can limit its effectiveness. We propose RECAL, Recovery-Aware Calibration, a simple plug-and-play approach that improves OPD recovery by adjusting calibration before pruning. RECAL uses forward KL between an unpruned teacher and a pruned probe to identify teacher-supported predictions disrupted by pruning, then reweights calibration statistics to guide existing pruning criteria toward preserving these predictions. Across multiple models and pruning methods, RECAL consistently improves mathematical reasoning after OPD, achieving gains of up to 16.7 percentage points on AIME, alongside improvements in most code-generation comparisons. Further analysis show
    
[^168]: MemFold：通过在线策略优化学习面向长上下文个性化的紧凑软记忆

    MemFold: Learning Compact Soft Memory for Long-Context Personalization via On-Policy Optimization

    [https://arxiv.org/abs/2609.36435](https://arxiv.org/abs/2609.36435)

    MemFold通过在线策略优化将查询条件化的文本记忆压缩为固定数量的连续向量作为读取器的记忆接口，并在读取器自身生成的序列上以组相对任务奖励等信号进行训练，从而在长上下文个性化中统一优化记忆的保留与实际运用。

    

    为同一用户提供长期服务的助手，必须基于该用户曾透露的信息来作答：哪些偏好依然有效，哪些已被修改，以及当前适用哪些约束条件。然而，保留这些信息与据此采取行动并不是一回事，但现有方法通常却将二者当作同一件事来优化。以文本形式保留信息会使读取器的输入随保留历史不断增长；而将信息压缩为固定数量的潜在向量虽然限制了接口规模，但这类方法通常被训练用于重构文本或模仿参考答案——两种方式都是在读取器从未产生过的序列上进行评分的。我们提出MemFold，它根据软记忆所支持的行为来优化固定预算的软记忆。具体而言，查询条件化的文本记忆被压缩为K个连续向量，构成读取器的记忆接口；随后读取器在其自身生成的rollout上进行训练，并采用两个互补的信号：针对任务结果的组相对奖励，以及……（原文摘要在此处截断）

    arXiv:2609.36435v1 Announce Type: new  Abstract: An assistant that serves the same user over a long horizon has to answer from what that user has revealed: which preferences still hold, which were revised, and which constraints apply now. Retaining that information is not the same as acting on it, and the two are usually optimized as if they were. Keeping the information as text makes the reader's input grow with the retained history, while compressing it into a fixed number of latent vectors bounds the interface but is typically trained to reconstruct text or imitate reference answers, both of which are scored on sequences the reader never produced. We present MemFold, which optimizes a fixed-budget soft memory by the behavior it supports. A query-conditioned textual memory is compressed into K continuous vectors that form the reader's memory interface, and the reader is then trained on its own rollouts under two complementary signals: group-relative rewards for task outcomes, and con
    
[^169]: CineSubBench：基于多语言电影字幕评估大语言模型的长篇叙事与文化理解能力

    CineSubBench: Evaluating LLMs on Long-Form Narrative and Cultural Understanding from Multilingual Movie Subtitles

    [https://arxiv.org/abs/2609.36218](https://arxiv.org/abs/2609.36218)

    CineSubBench是一个基于1,012部电影六语言字幕构建的基准，通过七项任务在多任务、多语言、多元文化的匹配设置下，评估大语言模型从海量时序字幕中重构长篇电影叙事与文化理解的能力。

    

    大语言模型越来越多地在法律、医学、软件工程和网络安全等专业领域接受评估，然而电影领域尽管需要长篇叙事整合、多语言解读以及基于文化情境的观众判断，却相对缺乏探索。我们提出了CineSubBench，这是一个用于评估基于多语言电影字幕的长上下文电影理解能力的基准。字幕轨将一部电影表示为数千条按时间顺序排列的短话语，模型必须从中重构人物、关系、事件、因果进展和主题，而无需显式的场景或事件结构。CineSubBench包含1,012部具有六种语言完整字幕覆盖的电影，共产生6,072条字幕轨和813万条带时间戳的字幕条目。它提供了一个匹配的多任务、多语言、多元文化（MultiX）评估设置：七项任务涵盖叙事重构及……（原文摘要在此处截断）

    arXiv:2609.36218v1 Announce Type: cross  Abstract: Large language models are increasingly evaluated in specialized domains such as law, medicine, software engineering, and cybersecurity, yet film remains comparatively underexplored despite requiring long-form narrative integration, multilingual interpretation, and culturally situated audience judgments. We introduce CineSubBench, a benchmark for evaluating long-context film understanding from multilingual movie subtitles. A subtitle track represents a film as thousands of short, temporally ordered utterances from which models must reconstruct characters, relationships, events, causal progression, and themes without explicit scene or event structure. CineSubBench contains 1,012 films with complete subtitle coverage in six languages, yielding 6,072 tracks and 8.13M timestamped subtitle entries. It provides a matched multi-task, multilingual, and multicultural (MultiX) evaluation setting: seven tasks span narrative reconstruction and abst
    
[^170]: 从词汇基线到智能体检索增强生成：基于SFIA框架的结构化技能与责任级别提取

    From Lexical Baselines to Agentic Retrieval-Augmented Generation: Structured Skill and Responsibility-Level Extraction with the SFIA Framework

    [https://arxiv.org/abs/2609.35806](https://arxiv.org/abs/2609.35806)

    本文首次将SFIA框架下的结构化技能与责任级别提取任务形式化，系统对比了从词汇基线到多智能体检索增强生成等五种策略在该任务上的表现。

    

    自动化技能提取是劳动力规划的基础支撑，然而大多数系统将技能表示为扁平的标签，没有涉及技能实践所处责任级别这一概念。信息时代技能框架（SFIA）恰好捕捉了这一维度，定义了147项专业技能并划分为七个责任级别，但此前尚无针对SFIA的基于大语言模型（LLM）的自动化提取方法被报道。我们将该任务形式化为从自由文本中对（技能，级别）配对进行结构化预测，并提出三个问题：文本能以多高的准确度映射到SFIA的封闭词汇表上；哪些策略能够在预测技能的同时可靠地预测其级别；以及智能体化设计是否优于更简单的检索和提示方法。我们评估了五种策略（词汇基线方法、带LLM重排序的稠密检索、零样本模式约束LLM、单智能体RAG、以及三智能体“检索器-匹配器-验证器”团队），并对照专家标注的欧洲ICT数据进行验证。

    arXiv:2609.35806v1 Announce Type: cross  Abstract: Automated skill extraction underpins workforce planning, yet most systems represent skills as flat labels with no notion of the responsibility level at which a skill is practiced. The Skills Framework for the Information Age (SFIA) captures exactly this dimension, defining 147 professional skills across seven responsibility levels, but no automated LLM-based extraction targeting SFIA has been reported. We formalize the task as structured prediction of (skill, level) pairs from free text and ask three questions: how accurately can text be mapped onto SFIA's closed vocabulary, which strategies reliably predict the level alongside the skill, and do agentic designs improve on simpler retrieval and prompting? We evaluate five strategies (a lexical baseline, dense retrieval with LLM reranking, a zero-shot schema-constrained LLM, single-agent agentic RAG, and a three-agent retriever--matcher--verifier crew) against expert-mapped European ICT 
    
[^171]: 大语言模型作为自适应元求解器：面向工业级优化的策略多样性强化学习

    LLMs as Adaptive Meta-Solvers: Strategy-Diverse RL for Industrial-Scale Optimization

    [https://arxiv.org/abs/2609.34427](https://arxiv.org/abs/2609.34427)

    该论文提出策略多样性强化学习（SDRL）框架，将开源大语言模型训练为自适应的优化元求解器，通过利用求解器集成推理、精确组合算法与启发式搜索之间的互补优势，应对真实世界工业级优化问题在规模和结构多样性上的挑战。

    

    将基于大语言模型的优化从教科书规模的实例扩展到真实世界的工业任务，仍然是一个关键的开放性挑战。现有方法主要在小型、独立的文本问题上进行评估，并且通常采用求解器集成的范式，这限制了它们处理实际优化工作负载的规模和结构多样性的能力。在这项工作中，我们提出了一个实用框架，用于训练开源大语言模型以应对真实世界的工业级优化。我们首先通过实证表明，求解器集成推理、精确组合算法和启发式搜索在不同的问题结构和规模上展现出互补的优势。基于此，我们提出了策略多样性强化学习（SDRL），它将大语言模型训练为自适应的优化元求解器。SDRL通过一种基于正确性门控的分层多样性奖励来利用这种互补性，以促进……

    arXiv:2609.34427v3 Announce Type: replace-cross  Abstract: Scaling LLM-based optimization from textbook-scale instances to real-world, industrial tasks remains a critical open challenge. Existing approaches are predominantly evaluated on small, self-contained textual problems and often commit to a solver-integrated paradigm, limiting their ability to handle the scale and structural diversity of practical optimization workloads. In this work, we propose a practical framework for training open-source LLMs to tackle real-world, industrial-scale optimization. We first show empirically that solver-integrated reasoning, exact combinatorial algorithm, and heuristic search exhibit complementary strengths across different problem structures and scales. Motivated by this, we introduce Strategy-Diverse Reinforcement Learning (SDRL), which trains LLMs as adaptive optimization meta-solvers. SDRL leverages this complementarity through a correctness-gated hierarchical diversity reward that promotes r
    
[^172]: “作为一名语言模型……”：聊天模板可切换大语言模型的自我指涉语气，且激活转向能够重现这一现象

    "As a Language Model...": Chat Template Switches LLM Self-Referential Voice and Activation Steering Reproduces It

    [https://arxiv.org/abs/2609.25021](https://arxiv.org/abs/2609.25021)

    本研究揭示聊天模板像一个开关，能够切换大语言模型在“免责声明式”与“体验式”两种自我指涉语气之间的表达，并通过在模型激活空间中发现并操控特定方向，成功再现了这一行为的增减调控。

    

    大语言模型（LLM）在被问及与自身相关的问题时，往往会添加诸如“我只是一个AI”之类的免责声明。这类回答中的自我陈述常被用于关于AI安全或模型自我认知的讨论中，然而其背后的驱动机制尚不清楚。模型是在告诉我们关于它们自身的情况，还是在描述它们被部署的方式？在本研究中，我们展示了聊天模板就像一个开关——当聊天模板存在时，它会在8个参数规模最大至9B的主流开源指令模型中调高这种免责声明语气，同时调低诸如“我感觉”之类的体验式语气；反之，当聊天模板不存在时，它会调低免责声明语气并调高体验式语气。在3个模型的内部激活中，我们发现了一个能够引导该行为的方向。在模型激活空间中移除该方向会降低免责声明语气，添加该方向则会增强它，而相同维度的随机方向几乎没有影响。

    arXiv:2609.25021v1 Announce Type: cross  Abstract: Large Language Models (LLMs) tend to add disclaimers like "I'm just an AI" when asked about something related to themselves. The self-reports from such responses are used in debates about AI safety or self-knowledge of the models, yet what drives them is not well understood. Are the models telling us about themselves or rather how they are deployed? In this work, we show that the chat template works like a switch - when present, it turns this disclaimer voice up and experiential voice like "I feel" down, across 8 popular open-source instruct models up to 9B parameters in size. And conversely when the chat template is not present, it turns the disclaimer voice down and experiential voice up. Inside the activations of 3 models, we find a direction that steers this behavior. Removing the direction in the model's activation space turns disclaimer voice down and adding it turns it up, while a random direction of the same size has little eff
    
[^173]: CIBuzzBench：一个用于中文网络流行语跨语言理解的基准测试

    CIBuzzBench: A Benchmark for Cross-Lingual Understanding of Chinese Internet Buzzwords

    [https://arxiv.org/abs/2609.21722](https://arxiv.org/abs/2609.21722)

    本文提出了首个中文网络流行语中英跨语言理解基准CIBuzzBench（包含3,001个流行语），用于评估大语言模型将植根于中国文化的网络流行语知识跨语言迁移的能力，这一能力对内容安全同样至关重要。

    

    中文社交媒体产生了大量且不断演变的网络流行语词汇，其含义往往并非字面意思，而是深深植根于当地文化和语用语境之中。现有研究主要集中于在中文语境内解释这些流行语，而对于大语言模型（LLMs）能否将这种基于文化的知识跨语言迁移，并在英语中准确传达其预期含义，则很大程度上尚未被探索。这种跨语言能力对安全也至关重要，因为有害表达可能通过文化特有的谐音、委婉语、反讽或暗语来掩盖其冒犯性内容。在本文中，我们研究了先进大语言模型跨语言理解中文网络流行语的能力。为此，我们推出了CIBuzzBench，这是首个用于中文网络流行语中英跨语言理解的基准测试。CIBuzzBench包含3,001个中文网络流行语……

    arXiv:2609.21722v1 Announce Type: cross  Abstract: Chinese social media has generated a vast and continually evolving lexicon of internet buzzwords whose meanings are often non-literal and deeply rooted in local cultural and pragmatic contexts. Existing research has primarily focused on interpreting these buzzwords within Chinese, leaving largely unexplored whether LLMs can transfer such culturally grounded knowledge across languages and accurately convey the intended meanings in English. This cross-lingual capability is also critical for safety, as harmful expressions may obscure their offensive content through culture-specific homophony, euphemism, irony, or coded language. In this paper, we investigate the ability of advanced LLMs to understand Chinese internet buzzwords across languages. To this end, we introduce CIBuzzBench, the first benchmark for cross-lingual Chinese-to-English understanding of Chinese internet buzzwords. CIBuzzBench comprises 3,001 Chinese internet buzzwords a
    
[^174]: Safety-Flag：LLM内容审核模型可靠性与校准的统一基准

    Safety-Flag: A Unified Benchmark for the Reliability and Calibration of LLM Content Moderators

    [https://arxiv.org/abs/2609.19072](https://arxiv.org/abs/2609.19072)

    该论文提出统一基准Safety-Flag，将七个安全审核基准整合到同一“标记/不标记”协议下，从错误方向、概率校准和置信度错误排序三个维度评估LLM内容审核模型，发现总体准确率掩盖了模型间截然不同的错误模式，且所有通用模型都普遍过于自信。

    

    大型语言模型越来越多地被用于内容审核，但大多数评估仍然只报告在单个基准上的总体准确率。我们提出了Safety-Flag，它将七个广泛使用的安全基准（BeaverTails、XSTest、Ethics、WildGuard、Aegis、ToxiChat和ToxiGen）整合到一个平衡的“标记/不标记”统一协议中。我们发布了六个通用大语言模型和四个专用防护模型在相同条目上的条目级决策和置信度分数，并附上三个参考模型的评估结果。Safety-Flag从三个维度衡量内容审核模型的可靠性：错误方向、概率校准，以及基于置信度的错误排序（用于人工复核）。这三个维度常常相互矛盾。总体准确率无法揭示错误方向：一个模型会标记85%的无害内容，而另一个模型则漏掉54%的有害内容。所有六个通用模型都过于自信；为每个模型拟合一个温度参数可以改善其校准。

    arXiv:2609.19072v1 Announce Type: new  Abstract: Large language models are increasingly used for content moderation, but most evaluations still report aggregate accuracy on individual benchmarks. We introduce Safety-Flag, which places seven widely used safety benchmarks (BeaverTails, XSTest, Ethics, WildGuard, Aegis, ToxiChat, and ToxiGen) into a single balanced flag / do-not-flag protocol. We release item-level decisions and confidence scores for six general-purpose LLMs and four dedicated guards, together with three reference models, evaluated on the same items. Safety-Flag measures three dimensions of moderator reliability: error direction, probability calibration, and confidence-based error ranking for human review. They often disagree. Aggregate accuracy does not reveal error direction: one model flags $85\%$ of benign content, whereas another misses $54\%$ of harmful content. All six general-purpose models are overconfident; fitting one temperature per model reduces calibration e
    
[^175]: ViCo：面向视觉的编码与自反思实现图表复刻

    ViCo: Visual-oriented Coding with Self-Reflection for Chart Replication

    [https://arxiv.org/abs/2609.16014](https://arxiv.org/abs/2609.16014)

    ViCo是一个面向视觉编码的训练框架，通过自监督预热阶段结合基于一致性剪枝的蒙特卡洛树搜索来合成高质量反思轨迹，并利用迭代反思使生成的图表图像逐步与参考对齐，从而生成符合人类论文视觉标准的高质量学术图表。

    

    本文探讨了生成符合人类撰写论文视觉标准的高质量学术图表这一挑战。虽然现有AI智能体能够生成结构良好的文本和代码，但其生成的可视化结果往往缺乏人类设计在风格和语义上的保真度。采用自反思机制的先进编码智能体表现出较差的视觉推理能力和有限的反思遵循能力，导致稀疏的奖励信号严重削弱了其强化学习（RL）效果。我们提出了ViCo，这是一个面向视觉编码的训练框架，通过迭代反思使生成的图表图像逐步与参考图像对齐。我们首先引入了一个自监督预热阶段，该阶段通过基于一致性的剪枝来增强蒙特卡洛树搜索，以合成高质量的反思轨迹，确保每个编码步骤严格遵循先前反思的结果。一个多-（摘要在此处截断）

    arXiv:2609.16014v1 Announce Type: new  Abstract: This paper addresses the challenge of generating high-quality academic charts that match the visual standards of human-authored papers. While existing AI agents can produce well-structured text and code, their generated visualizations often lack the stylistic and semantic fidelity of human designs. Advanced coding agents that employ self-reflection mechanisms exhibit poor visual reasoning and limited reflection following, resulting in sparse reward signals that severely undermine their reinforcement learning (RL). We propose ViCo, a training framework for visual-oriented coding that employs iterative reflections to align generated chart images progressively with the reference. We first introduce a self-supervised warm-up stage, which augments Monte Carlo Tree Search with consistency-based pruning to synthesize high-quality reflection trajectories, ensuring that each coding step strictly follows the outcomes of prior reflections. A multi-
    
[^176]: JPO：面向刑事判决预测中结构化法律推理的司法策略优化

    JPO: Juris Policy Optimization for Structured Legal Reasoning in Criminal Judgment Prediction

    [https://arxiv.org/abs/2608.29616](https://arxiv.org/abs/2608.29616)

    提出JPO后训练框架，通过教师监督的标准化四步推理与基于复合奖励的强化学习，实现刑事判决预测中“事实—法条—罪名—量刑”环环相扣的结构化法律推理。

    

    刑事判决预测要求模型从案件事实中推断出适用的法条、罪名和量刑结果。与标准分类任务不同，它涉及一个结构化的推理过程：法条应与事实相匹配，罪名应由法条来论证，量刑结果应与罪名保持一致。现有方法通常只优化最终标签，虽然部分方法尝试评估推理质量，但其评估方式是间接的，往往依赖于大语言模型生成的评分标准，而这些标准反映的是模型内部的偏好，而非法律裁判固有的逻辑结构。我们提出了司法策略优化，这是一个面向中文刑事判决预测中结构化法律推理的后训练框架。JPO首先利用教师模型生成的推理依据来监督一个标准化的四步推理过程，然后应用强化学习，并采用基于标签（与推理过程）的复合奖励机制……（原文摘要在此处截断）

    arXiv:2608.29616v1 Announce Type: new  Abstract: Criminal judgment prediction requires models to infer statutory articles, charges, and sentencing outcomes from case facts. Unlike standard classification tasks, it involves a structured reasoning process in which statutes should be matched with facts, charges should be justified by statutes, and sentencing outcomes should remain consistent with charges. Existing approaches optimize final labels, and while some have attempted to evaluate reasoning quality, their evaluations are indirect, often relying on LLM-generated rubrics that reflect model-internal preferences rather than the inherent logical structure of legal adjudication. We propose Juris Policy Optimization (JPO), a post-training framework for structured legal reasoning in Chinese criminal judgment prediction. JPO first uses teacher-generated rationales to supervise a standardized four-step reasoning process, and then applies reinforcement learning with a composite reward over l
    
[^177]: 文献中生物信息学软件命名实体的自动识别

    Automatic bioinformatic software named entity recognition from literature

    [https://arxiv.org/abs/2608.19201](https://arxiv.org/abs/2608.19201)

    本文提出了SNAIL，一种混合命名实体识别框架，通过结合词汇和语义策略自动识别生物医学文献中的软件和数据库名称，解决了生物信息学资源目录不完整的问题。

    

    arXiv:2608.19201v1 公告类型：交叉 摘要：生物信息学软件和数据库是现代生命科学研究的重要组成部分，然而它们在科学文献中的提及往往不一致，难以大规模系统识别。缺乏全面且最新的生物信息学资源目录阻碍了自动化生物医学知识提取和简化数据分析的努力。在此，我们提出了SNAIL，一种混合命名实体识别框架，旨在自动从生物医学文本中识别生物信息学软件和数据库（SW/DB）名称。SNAIL整合了互补的词汇和语义建模策略。词汇组件捕获SW/DB名称特有的正字法模式和上下文线索，而语义组件利用基于Transformer的语言模型（如SciBERT）生成的上下文嵌入，并结合显式令牌掩蔽策略以增强实体聚焦表示。

    arXiv:2608.19201v1 Announce Type: cross  Abstract: Bioinformatics software and databases are essential components of modern life science research, yet their mentions in the scientific literature are often inconsistent and difficult to systematically identify at scale. The lack of a comprehensive and up-to-date catalog of bioinformatics resources hinders efforts toward automated biomedical knowledge extraction and streamlined data analysis. Here we present SNAIL, a hybrid named entity recognition framework designed to automatically identify bioinformatics software and database (SW/DB) names from biomedical texts. SNAIL integrates complementary lexical and semantic modeling strategies. The lexical component captures orthographic patterns and contextual cues characteristic of SW/DB names, while the semantic component leverages contextual embeddings generated by transformer-based language models such as SciBERT, combined with an explicit token-masking strategy to enhance entity-focused rep
    
[^178]: MuseCritic：通过自然语言美学评论学习多维度歌曲奖励

    MuseCritic: Learning Multi-Aspect Song Rewards through Natural-Language Aesthetic Critiques

    [https://arxiv.org/abs/2608.11755](https://arxiv.org/abs/2608.11755)

    MUSECRITIC通过生成自然语言美学评论作为中间表示来预测歌曲奖励分数，采用两阶段训练流程，有效提升了多维度歌曲评估的准确性和可解释性。

    

    长篇歌曲生成模型在时长、结构完整性和声学复杂度方面持续改进，使得可靠的美学奖励对于将这些模型与人类偏好对齐变得越来越重要。然而，针对完整歌曲的奖励模型仍然有限，现有评估器通常通过单次前向传递预测分数，而不提供可读的解释。我们引入了MUSECRITIC，一种半标量奖励模型，它生成涵盖五个美学维度的自然语言评论，并将其作为中间表示来预测连续的奖励分数。MUSECRITIC遵循两阶段训练流程：首先，教师模型提供高质量评论用于监督微调，随后微调模型生成自己的评论用于奖励学习，从而缓解训练与推理之间的分布偏移。在包含200首SongEval歌曲的领域内测试集上，MUSECRITIC减少了...

    arXiv:2608.11755v1 Announce Type: cross  Abstract: Long-form song generation models continue to improve in duration, structural integrity, and acoustic complexity, making reliable aesthetic rewards increasingly important for aligning these models with human preferences. However, reward models for complete songs remain limited, and existing evaluators typically predict scores in a single forward pass without providing readable explanations. We introduce MUSECRITIC, a semi-scalar reward model that generates a natural-language critique covering five aesthetic dimensions and uses it as an intermediate representation to predict continuous reward scores. MUSECRITIC follows a two-stage training pipeline: a teacher model first provides high-quality critiques for supervised fine-tuning, after which the fine-tuned model generates its own critiques for reward learning, mitigating distribution shift between training and inference. On an in-domain test set of 200 SongEval songs, MUSECRITIC reduces 
    
[^179]: Crayotter：通过组相对偏好反向传播学习长时程视频编辑智能体

    Crayotter: Learning Long-Horizon Video Editing Agents via Group-Relative Preference Backpropagation

    [https://arxiv.org/abs/2608.02694](https://arxiv.org/abs/2608.02694)

    本文提出组相对偏好反向传播（GRPB），通过将同一任务内多个编辑方案的排序转化为语义片段级的有界信用分配，改进长时程视频编辑智能体在近端策略优化中的信用分配，并构建了真实的长时程视频编辑任务基准用于训练与评估。

    

    在长时程视频编辑中，针对成片的反馈往往无法指出应强化哪些较早的决策。同一请求可以有多个满足条件的编辑方案，而主观质量评分在不同项目之间难以直接比较。因此，我们在保持请求、素材和制作约束不变的前提下，对不同的编辑方案进行排序。我们提出了组相对偏好反向传播（GRPB），这是一种强化学习方法，通过将同一任务内的排序转化为作用于语义编辑片段上的有界信用分配，来改进近端策略优化中的信用分配。一个在早期候选组上训练的分配器决定信用应放置于何处，同时通过可靠性检查和分段上限来控制其对策略更新的影响。我们人工构建了一套项目互斥、按时程分层的真实编辑任务套件，用于训练和受控评估。在匹配基线、信用干预和外部评测中……（原文在此处截断）

    arXiv:2608.02694v2 Announce Type: replace  Abstract: In long-horizon video editing, feedback on the finished video rarely identifies which earlier decisions to reinforce. Several edits can satisfy the same request, and subjective quality scores are difficult to compare across projects. We therefore rank alternative edits while holding the request, footage, and production constraints fixed. {We introduce Group-Relative Preference Backpropagation (GRPB), a reinforcement learning method that improves credit assignment in proximal policy optimization by transforming same-task rankings into bounded credit over semantic editing segments. An allocator trained on earlier candidate groups determines where to place this credit, while reliability checks and per-segment caps control its influence on policy updates.} We manually construct a project-disjoint, horizon-stratified suite of realistic editing tasks for training and controlled evaluation. Across matched baselines, credit interventions, ex
    
[^180]: 十六个模型，不足两种声音：在无唯一正确答案的场景中测量集成模型的分歧度

    Sixteen models, fewer than two voices: measuring ensemble dispersion where no answer is uniquely correct

    [https://arxiv.org/abs/2608.00285](https://arxiv.org/abs/2608.00285)

    该论文针对无唯一正确答案的任务，提出“每模型异议贡献”指标来定位集成模型语义多样性的来源，并发现十六个语言模型的集成实际只产生不足两种不同的声音。

    

    来自十个模型家族的十六个语言模型，针对一个心理治疗案例，平均产生了相当于1.69种不同表述的语义多样性，而单一模型自身多次运行的基线为1.43。集成模型的前提是多个模型提供多种视角，从而为决策者呈现不止一种解读。对模型输出的分散程度既可作为多样性来测量，也可作为不确定性来测量，而这两种传统方法都以正确性标准进行验证，但该任务并不存在这样的正确性标准。测量多样性本身已是一个已解决的问题：Vendi分数（相似度矩阵的冯·诺依曼熵的指数）就是不同元素的有效数量。然而单一聚合指标无法说明的是多样性来自何处。我们定义了每个模型的“异议贡献”，即该模型与其集成中其他成员平均相似度的补数：这是从同一矩阵得出的一个量值，而非一种分解。

    arXiv:2608.00285v2 Announce Type: replace-cross  Abstract: Sixteen language models drawn from ten families produced, on average, the semantic diversity of 1.69 distinct formulations of a psychotherapeutic case, against a single-model baseline of 1.43 from one model's own runs. Ensembles place more than one reading before a decision-maker on the premise that several models supply several perspectives. Dispersion over their outputs is measured both as diversity and as uncertainty, and both traditions validate it against a correctness criterion that this task does not admit. Measuring diversity is a solved problem: the Vendi Score, the exponential of the von Neumann entropy of a similarity matrix, is an effective number of distinct elements. What a single aggregate does not say is where the diversity comes from. We define a per-model dissent contribution, the complement of a model's mean similarity to the other members of its ensemble: a magnitude from the same matrix, not a decomposition
    
[^181]: 多跳RAG智能体中的显著性诱导：保持真实性的绑定攻击与防御

    Salience Induction in Multi-Hop RAG Agents: Truth-Preserving Binding Attacks and Defense

    [https://arxiv.org/abs/2607.17535](https://arxiv.org/abs/2607.17535)

    本文提出“显著性诱导”攻击，通过在保持证据真实性的前提下操纵证据的显著性与呈现方式来破坏多跳RAG智能体的实体绑定决策，并构建SalientWiki-MH基准证明该攻击具有高成功率与跨模型跨架构的迁移能力，同时提出相应防御。

    

    智能体检索增强生成（RAG）系统日益采用多跳检索来回答知识密集型问题。现有的主流RAG防御主要针对虚假证据或包含指令的内容。我们识别出一个残余的绑定完整性攻击面：攻击者可以在保持编辑后的命题有来源支持且不包含指令的前提下，改变证据的呈现位置、强调方式以及局部框架。我们将这一威胁形式化为“显著性诱导”，即一种针对连接各检索跳的实体绑定决策的攻击。我们提出了六种类型化的编辑操作符、一个受限的提议者-验证者流水线，以及包含524个带诱饵标注样本的基准数据集SalientWiki-MH。在主要的ReAct智能体上，该攻击达到83.3%的非定向绑定成功率，并翻转了63.2%的最终答案。冻结文档无需重新优化即可在五个模型家族和三种智能体架构之间迁移，在非源模型上实现48.2%–68.3%的攻击成功率。

    arXiv:2607.17535v2 Announce Type: replace-cross  Abstract: Agentic retrieval-augmented generation (RAG) systems increasingly use multi-hop retrieval to answer knowledge-intensive questions. Prominent RAG defenses target false evidence or instruction-bearing content. We identify a residual binding-integrity attack surface: an adversary can keep edited propositions source-supported and avoid directives while changing how evidence is positioned, emphasized, and locally framed. We formalize this threat as Salience Induction, an attack on the entity-binding decisions that connect retrieval hops. We introduce six typed editing operators, a constrained proposer--verifier pipeline, and SalientWiki-MH, a 524-sample decoy-annotated benchmark. On the primary ReAct agent, the attack reaches 83.3% untargeted binding success and flips 63.2% of final answers. Frozen documents transfer without re-optimization across five model families and three agent architectures, with 48.2--68.3% ASR on non-source 
    
[^182]: 从边缘分布构建树：基于因子化先验的自回归草稿生成

    Trees from Marginals: Autoregressive drafting with factorized priors

    [https://arxiv.org/abs/2607.06763](https://arxiv.org/abs/2607.06763)

    本文提出Weaver，一种从因子化草稿模型的top-K边缘分布构建提议树的轻量级自回归适配器，恢复了token间的条件依赖，并结合无需回滚的树验证算法与优化的CUDA内核，相比自回归解码实现了4.08倍加速。

    

    投机解码通过以计算换取单次前向传播中额外生成的token，极大地提升了自回归语言模型的交互性。因子化草稿模型尤其高效，因为它们可以并行预测未来token的边缘分布，但其独立性假设导致随着投机预算的增长，接受率急剧下降。我们分析了这一局限性，并提出了Weaver——一个轻量级的自回归适配器，它从因子化草稿模型的top-K边缘分布中构建提议树。Weaver恢复了提议token之间的条件依赖关系，同时避免了全词表投影计算。为了支持对具有门控Delta Net（Gated Delta Net）层的模型进行快速验证，我们推导了一种无需回滚的树验证算法，并在SGLang中实现了优化的CUDA内核。通过结合这些模型与系统层面的贡献，我们相比自回归解码实现了4.08倍的加速。

    arXiv:2607.06763v3 Announce Type: replace-cross  Abstract: Speculative decoding greatly increases the interactivity of autoregressive language models by trading off computation for extra tokens generated in a single forward pass. Factorized draft models are especially efficient because they predict future-token marginals in parallel, but their independence assumption causes acceptance rates to degrade sharply as the speculative budget grows. We analyze this limitation and introduce Weaver, a lightweight autoregressive adapter that constructs proposal trees from the top-K marginals of a factorized drafter. Weaver restores conditional dependencies between proposed tokens while avoiding a full-vocabulary projection. To support fast verification for models with Gated Delta Net layers, we derive a rollback-free tree-verification algorithm and implement optimized CUDA kernels in SGLang. By combining these model and systems contributions we achieve a 4.08-fold speedup over autoregressive deco
    
[^183]: 要比较，还是不比较：论社会偏见评估中的方法论实践

    To Compare, or Not to Compare: On Methodological Practices in Evaluating Social Bias

    [https://arxiv.org/abs/2606.24596](https://arxiv.org/abs/2606.24596)

    该研究揭示了社会偏见评估中“孤立评估”与“强制比较”两种范式间的系统性差距——比较式评估会引发更强的刻板印象和歧视性偏好，并提出了一个统一可控的框架来标准化异构基准并解耦混淆因素。

    

    随着大语言模型日益被部署于关键应用中，稳健地评估其社会偏见至关重要。然而，当前文献普遍存在方法论碎片化问题，导致得出相互矛盾的结论。正如我们所展示的，这部分源于基准级评估的结构性框架差异：即人口统计目标是被孤立评估，还是在强制选择中直接进行比较。我们对多个模型家族的评估揭示了一个系统性的范式差距：孤立评估会引发较弱的偏好，而比较式设置会引发更强的刻板印象和歧视性偏好，这种转变主要由未充分指定的上下文所驱动。为隔离这一效应，我们引入了一个统一且可控的框架，该框架在两种范式间对异构基准进行标准化，并解耦了思维链推理、中性回退选项等因素带来的混淆效应。

    arXiv:2606.24596v2 Announce Type: replace  Abstract: As Large Language Models are increasingly deployed in critical applications, robustly evaluating their social biases is paramount. However, the current literature suffers from widespread methodological fragmentation, which yields contradictory conclusions. As we show, this is in part related to the structural framing of benchmark-level evaluations: whether demographic targets are assessed in isolation or compared directly in a forced choice. Our evaluation across multiple model families reveals a systematic paradigm gap: while isolated assessments elicit weak preferences, comparative settings elicit stronger stereotypical and discriminatory preferences, a shift primarily driven by underspecified contexts. To isolate this effect, we introduce a unified and controllable framework that standardizes heterogeneous benchmarks across both paradigms and disentangles the confounding effects of Chain-of-Thought reasoning, neutral fallback opti
    
[^184]: 基于自编码器与对比学习的片段级中文语音认知障碍检测

    Segment-Level Mandarin Chinese Speech-Based Cognitive Impairment Detection via an Autoencoder with Contrastive Learning

    [https://arxiv.org/abs/2606.19996](https://arxiv.org/abs/2606.19996)

    该论文提出了一种结合自编码器与对比学习的片段级表示学习框架，通过离线与在线数据增强策略，在标注数据有限的条件下实现了对中文语音认知障碍的稳健检测。

    

    背景与目标：语音已成为一种低成本、无创的数字生物标志物，在认知障碍检测方面具有巨大潜力。然而，标注数据有限以及跨数据集的变异性，仍是构建稳健的基于语音的筛查系统所面临的主要挑战。方法：我们开发了一种用于基于语音的认知障碍检测的片段级表示学习框架。语音录音被划分为短片段并转换为频谱图表示。为了在数据有限的条件下提升鲁棒性，我们将离线与在线数据增强策略相结合，并采用基于自编码器的表示学习与对比学习目标，以增强潜在的判别性表示。结果：在四个独立的中文语音数据集上开展的实验表明，该方法表现出稳定且具有竞争力的性能。

    arXiv:2606.19996v3 Announce Type: replace-cross  Abstract: \noindent\textbf{Background and Objective:} Speech has emerged as a low-cost and non-invasive digital biomarker with considerable potential for cognitive impairment detection. However, limited labeled data and cross-dataset variability remain major challenges for robust speech-based screening systems.   \par\noindent\textbf{Methods:} We developed a segment-level representation learning framework for speech-based cognitive impairment detection. Speech recordings were divided into short segments and converted into spectrogram representations. To improve robustness under limited-data conditions, offline and online augmentation strategies were combined with autoencoder-based representation learning and contrastive objectives to enhance discriminative latent representations.   \par\noindent\textbf{Results:} Experiments conducted on four independent Mandarin Chinese speech datasets demonstrated stable and competitive performance in b
    
[^185]: 面向大语言模型的自适应多分辨率程序性知识压缩

    Adaptive Multi-Resolution Procedural Knowledge Compression for Large Language Models

    [https://arxiv.org/abs/2606.12203](https://arxiv.org/abs/2606.12203)

    论文提出SKIM技能压缩方法，针对可复用自然语言技能进行自适应多分辨率压缩，在保留工作流与工具协议逻辑依赖的同时，实现轻量级离线压缩，从而降低LLM应用的预填充成本和延迟。

    

    大语言模型（LLM）被广泛用于通过自主工作流解决复杂任务。近年来，可复用的自然语言技能已成为向LLM应用注入程序性知识的热门范式。由于热门技能往往被反复调用，将其完整文本放入每次上下文中会显著增加预填充成本和延迟。虽然文本压缩技术有潜力解决这一问题，但现有大多数方法是为压缩文档中的事实性知识而设计的，而非程序性知识，因此不足以胜任技能压缩任务。在本文中，我们认为有效的技能压缩方法应当：1）保留工作流与工具协议之间的逻辑依赖关系；2）支持对频繁更新的社区技能进行轻量级离线压缩；3）能够适应不同技能间复杂度的差异。为此，我们提出了SKIM（SKIll coMpression，技能压缩）方法，一种……

    arXiv:2606.12203v2 Announce Type: replace  Abstract: Large language models (LLMs) are widely used to tackle complex tasks with autonomous workflows. Recently, reusable natural language skills have emerged as a popular paradigm to inject procedural knowledge into LLM applications. Since popular skills are often invoked repeatedly, placing their full text in every context significantly increases prefill cost and latency. While text compression techniques have the potential to solve this problem, most existing methods are designed to compress factual knowledge in documents instead of procedural knowledge, making them insufficient for skill compression. In this paper, we argue that an effective skill compression method should: 1) preserve logical dependencies among workflows and tool protocols, 2) enable lightweight, offline compression for frequently updated community skills, and 3) be adaptable to varying complexities across skills. To address this, we present SKIM (SKIll coMpression), a
    
[^186]: XLGoBench：用算法任务检测跨语言技能差距

    XLGoBench: Detecting cross-lingual skill gaps with algorithmic tasks

    [https://arxiv.org/abs/2605.30788](https://arxiv.org/abs/2605.30788)

    提出了XLGoBench基准，利用可扩展、可量化且透明的合成算法任务检测大语言模型的跨语言能力差距，并通过大量实验揭示了多个最先进模型中持续存在的跨语言差距。

    

    我们引入了一组合成的算法任务，用于检测大语言模型能力中的跨语言差距。我们的基准具有跨语言可比性，因为它要求模型在不同语言中执行相同的底层任务；具有可扩展性，因为每个任务都能以不同的复杂度级别生成，从而适配具有不同能力的模型；具有可量化性，因为每个任务都有客观的正确性标准；并且具有透明性，因为任务由简单的模板生成，便于对翻译错误进行审计。由于我们的基准专注于算法任务，性能差异是跨语言差距的充分——但非必要——指标。尽管如此，我们通过大量实验表明，该基准揭示了多个最先进模型中持续存在的跨语言差距。

    arXiv:2605.30788v2 Announce Type: replace-cross  Abstract: We introduce a set of synthetic algorithmic tasks to detect cross-lingual gaps in the abilities of large language models. Our benchmark is commensurate across languages, since it requires models to perform the same underlying task in different languages; scalable, since each task can be generated at varying levels of complexity allowing it to be adapted to models with different capabilities; quantifiable, since every task admits an objective notion of correctness; and transparent, since tasks are generated from simple templates that can be readily audited for translation errors. Because our benchmark focuses on algorithmic tasks, differential performance is a sufficient -- but not necessary -- indicator of cross-lingual gaps. Nevertheless, we show through extensive experiments that our benchmark exposes persistent cross-lingual gaps in multiple state-of-the-art models.
    
[^187]: CRPO：面向角色扮演智能体中角色感知推理的以角色为中心的组相对策略优化

    CRPO: Character-centric Group Relative Policy Optimization for Role-aware Reasoning in Role-playing Agents

    [https://arxiv.org/abs/2605.25511](https://arxiv.org/abs/2605.25511)

    提出CRPO框架，通过解耦任务逻辑与风格奖励、根据角色复杂度动态调整优化约束、以通用回复作为负基线三种机制，将强化学习目标重新对齐角色扮演任务，从而提升角色扮演智能体的角色独特性与人设忠实度。

    

    强化学习（RL）领域的最新进展，尤其是组相对策略优化（GRPO），显著提升了大语言模型的推理能力。然而，将这些以问题为中心的优化方法应用于角色扮演智能体时，往往会导致角色忠实度下降和风格坍塌，因为这类方法优先考虑特定情境下的效用，而非与人设保持一致。为解决这一问题，我们提出了以角色为中心的组相对策略优化（CRPO），这是一个旨在将强化学习目标与角色扮演任务重新对齐的框架。CRPO通过三种机制提升角色的独特性：将任务逻辑与风格奖励解耦以解决梯度冲突，根据角色复杂度动态调整优化约束，以及利用通用回复作为负基线以防止模型回退到通用分布。大量实验表明，CRPO……

    arXiv:2605.25511v2 Announce Type: replace  Abstract: Recent advancements in Reinforcement Learning (RL), particularly Group Relative Policy Optimization (GRPO), have significantly enhanced the reasoning capabilities of Large Language Models. However, applying these problem-centric optimization methods to role-playing agents often leads to a loss of character fidelity and style collapse, as they prioritize context-specific utility over persona alignment. To address this, we propose Character-Centric Group Relative Policy Optimization (CRPO), a framework designed to realign RL objectives with the role-playing task. CRPO improves character distinctiveness through three mechanisms: decoupling task logic from stylistic rewards to resolve gradient conflicts, dynamically adapting optimization constraints based on character complexity, and utilizing generic responses as negative baselines to prevent the model from reverting to a common distribution. Extensive experiments demonstrate that CRPO 
    
[^188]: 连续潜在扩散语言模型

    Continuous Latent Diffusion Language Model

    [https://arxiv.org/abs/2605.06548](https://arxiv.org/abs/2605.06548)

    提出Cola DLM，一种分层潜在扩散语言模型，通过文本VAE、块因果DiT与条件解码，在连续潜在空间中执行潜在先验传输而非词元级重建，将全局语义组织与局部文本实现解耦，同时兼顾生成效率、可扩展表示学习和全局语义建模。

    

    大语言模型在自回归范式下取得了显著成功，但高质量文本生成并不必须局限于固定的从左到右生成顺序。现有的替代方案仍然难以同时实现生成效率、可扩展的表示学习以及有效的全局语义建模。我们提出了Cola DLM，一种通过分层信息分解来构建文本生成的分层潜在扩散语言模型。Cola DLM首先利用文本VAE学习稳定的文本到潜在空间的映射，然后在连续潜在空间中借助块因果DiT建模全局语义先验，最后通过条件解码生成文本。从统一的马尔可夫路径视角来看，其扩散过程执行的是潜在先验的传输，而非词元级别的观测重建，从而将全局语义组织与局部文本实现分离开来。这一设计带来了更灵活的

    arXiv:2605.06548v2 Announce Type: replace-cross  Abstract: Large language models have achieved remarkable success under the autoregressive paradigm, yet high-quality text generation need not be tied to a fixed left-to-right order. Existing alternatives still struggle to jointly achieve generation efficiency, scalable representation learning, and effective global semantic modeling. We propose Cola DLM, a hierarchical latent diffusion language model that frames text generation through hierarchical information decomposition. Cola DLM first learns a stable text-to-latent mapping with a Text VAE, then models a global semantic prior in continuous latent space with a block-causal DiT, and finally generates text through conditional decoding. From a unified Markov-path perspective, its diffusion process performs latent prior transport rather than token-level observation recovery, thereby separating global semantic organization from local textual realization. This design yields a more flexible n
    
[^189]: 不再纠结于提示词：面向大语言模型智能体红队测试的推理劫持与约束收紧

    Stop Fixating on Prompts: Reasoning Hijacking and Constraint Tightening for Red-Teaming LLM Agents

    [https://arxiv.org/abs/2604.05549](https://arxiv.org/abs/2604.05549)

    本文提出JailAgent红队测试框架，通过触发词提取、推理劫持和约束收紧三个阶段隐式操纵智能体的推理轨迹与记忆检索，在完全不修改用户提示词的情况下实现对LLM智能体的高效安全攻击测试。

    

    随着基于大语言模型（LLM）的智能体在各个领域的广泛应用，其复杂性带来了新的安全威胁。现有的红队测试方法大多依赖于修改用户提示词，这不仅缺乏对新数据的适应性，还可能影响智能体的性能。为应对这一挑战，本文提出了JailAgent框架，该框架完全避免修改用户提示词。具体而言，它通过三个关键阶段——触发词提取、推理劫持和约束收紧——来隐式操纵智能体的推理轨迹和记忆检索。凭借精确的触发词识别、实时自适应机制和优化的目标函数，JailAgent在跨模型和跨场景环境中展现出卓越的性能。

    arXiv:2604.05549v3 Announce Type: replace  Abstract: With the widespread application of LLM-based agents across various domains, their complexity has introduced new security threats. Existing red-team methods mostly rely on modifying user prompts, which lack adaptability to new data and may impact the agent's performance. To address the challenge, this paper proposes the JailAgent framework, which completely avoids modifying the user prompt. Specifically, it implicitly manipulates the agent's reasoning trajectory and memory retrieval with three key stages: Trigger Extraction, Reasoning Hijacking, and Constraint Tightening. Through precise trigger identification, real-time adaptive mechanisms, and an optimized objective function, JailAgent demonstrates outstanding performance in cross-model and cross-scenario environments.
    
[^190]: PaperRecon：通过论文重构刻画AI智能体的科学写作能力

    PaperRecon: Characterizing Scientific Writing Capabilities of AI Agents through Paper Reconstruction

    [https://arxiv.org/abs/2604.01128](https://arxiv.org/abs/2604.01128)

    PaperRecon提出了一种新颖的论文重构评估框架，通过让AI智能体依据已有论文的结构化概要重构完整论文并与原文对比，从内容覆盖度和幻觉两个维度全面刻画智能体的科学写作能力。

    

    随着编码智能体（coding agents）已经能够生成完整的研究论文，评估其实际写作质量与潜在风险变得至关重要。现有的评估主要依赖整体评审分数，这种方式衡量的是论文是否达到录用水准，但对各个智能体具体如何写作缺乏深入洞察。我们提出了论文重构评估（Paper Reconstruction Evaluation，简称PaperRecon），这是一个从多个角度刻画科学写作能力的新型框架。PaperRecon将科学写作任务形式化为一个重构问题：给定源自一篇已有论文的结构化概要及相关辅助资源，智能体需要重构出完整论文，随后将其与原论文直接对比。我们评估科学写作的两个核心方面：内容覆盖度通过针对各章节的评分标准衡量重构论文对预期科学内容的捕捉程度，而幻觉分析……（摘要原文在此处截断）

    arXiv:2604.01128v2 Announce Type: replace-cross  Abstract: As coding agents become capable of generating entire research papers, assessing their actual writing quality and risks has become critical. Existing evaluations primarily rely on overall review scores, which assess acceptance-worthiness but provide limited insight into how individual agents write. We introduce $\textbf{Paper Reconstruction Evaluation}$ (PaperRecon), a novel framework for characterizing scientific writing capabilities from multiple perspectives. PaperRecon formulates scientific writing as a reconstruction task. Given a structured overview and supporting resources derived from an existing paper, an agent reconstructs the full paper, which is then directly compared with the original. We evaluate two core aspects of scientific writing. $\textbf{Content Coverage}$ measures how well the reconstructed paper captures the intended scientific content using section-specific rubrics, while $\textbf{Hallucination}$ analysis
    
[^191]: 混合专家语言模型中通过路由重加权实现有限的刻板印象控制

    Limited Stereotype Control Through Routing Reweighting in MoE Language Models

    [https://arxiv.org/abs/2603.27141](https://arxiv.org/abs/2603.27141)

    本文提出FARE诊断框架，发现虽然人口统计学提示词在MoE模型中的路由方式与中性提示词存在差异，但推理时的路由重加权对刻板印象的控制效果十分有限（偏好变化最多仅约1.3–1.5个百分点）。

    

    在混合专家语言模型中，人口统计学相关提示词的路由方式与中性提示词不同，这促使我们开展路由层面的刻板印象控制测试。我们提出了公平感知路由均衡（FARE），这是一个结合了人口统计学路由画像、经验层选择和固定推理时重加权的诊断框架，并在英语环境下评估了五种MoE架构。在选定的运行点上，CrowS-Pairs偏好最多变化1.3个百分点；DeepSeekMoE未选择任何干预措施。配对95%置信区间排除了每个被干预模型上大于2.2个点的下降，而唯一名义上显著的变化（Qwen1.5，p = 0.015）在多重比较校正后不再显著。尽管如此，OLMoE和Qwen3几乎改变了每一个top-k专家集合。噪声对照、随机与截断的合成画像以及硬掩蔽也最多使偏好移动1.5个百分点。四种生成探针……（摘要在此处截断）

    arXiv:2603.27141v2 Announce Type: replace  Abstract: Demographic prompts are routed differently from neutral prompts in Mixture-of-Experts (MoE) language models, motivating tests of routing-level stereotype control. We introduce Fairness-Aware Routing Equilibrium (FARE), a diagnostic framework combining demographic routing profiles, empirical layer selection, and fixed inference-time reweighting, and evaluate five MoE architectures in English. At the selected operating points, CrowS-Pairs preference changes by at most 1.3 percentage points; DeepSeekMoE selects no intervention. Paired 95% confidence intervals exclude decreases larger than 2.2 points on each intervened model, and the only nominally significant change (Qwen1.5, p = 0.015) does not survive multiple-comparison correction. OLMoE and Qwen3 nevertheless change nearly every top-k expert set. Noise controls, random and truncated synthetic profiles, and hard masking also move preference by at most 1.5 points. Four generation prot
    
[^192]: 视觉虫洞：异构多智能体系统中的潜空间通信

    Vision Wormhole: Latent-Space Communication in Heterogeneous Multi-Agent Systems

    [https://arxiv.org/abs/2602.15382](https://arxiv.org/abs/2602.15382)

    该论文提出“视觉虫洞”，将视觉-语言模型的视觉输入接口重新用于通信通道，通过通用视觉编解码器和共享参考空间，使冻结的异构多智能体之间能够以仅需O(N)组件的架构进行潜空间连续通信。

    

    异构多智能体系统通过统一的通信接口将具有不同能力的模型组合在一起。直接交换内部状态需要在模型特定的表示之间进行转换，并控制中间计算过程。我们提出了“视觉虫洞”，它将视觉-语言模型的视觉输入接口重新用于冻结的异构智能体之间的连续通信。通用视觉编解码器将每个发送方的潜空间推演编码为固定大小的消息，通过共享参考空间进行映射，并将接收到的消息解码到接收方的图像标记区间中。每模型的编解码器和仿射参考映射构成一个枢纽-辐射架构，对于N个模型仅需O(N)个组件。每个模型通过在锚文本上进行自蒸馏来独立学习其编解码器，而共享锚点的对齐使编解码器可在不同通信伙伴之间复用。在四个VLM家族、六种团队配置上（原文在此处截断）……

    arXiv:2602.15382v3 Announce Type: replace  Abstract: Heterogeneous multi-agent systems combine models with different capabilities through a common communication interface. Exchanging internal states directly requires translating between model-specific representations and controlling intermediate computation. We introduce the Vision Wormhole, which repurposes the visual input interface of Vision-Language Models (VLMs) for continuous communication between frozen heterogeneous agents. A Universal Visual Codec encodes each sender's latent rollout into a fixed-size message, maps it through a shared reference space, and decodes received messages into the receiver's image-token span. Per-model codecs and affine reference maps form a hub-and-spoke architecture with $O(N)$ components for $N$ models. Each model learns its codec independently through self-distillation on anchor texts, and shared-anchor alignment enables reuse across communication partners. Across four VLM families, six team confi
    
[^193]: 利用用户日志改进大语言模型系统

    Improve Large Language Model Systems with User Logs

    [https://arxiv.org/abs/2602.06470](https://arxiv.org/abs/2602.06470)

    提出了UNO统一框架，通过将非结构化、嘈杂的用户日志提炼为有用信号并解决离策略优化问题，实现大语言模型系统在真实部署环境中的持续改进。

    

    长期以来，扩大训练数据规模和模型参数规模一直推动着大语言模型（LLM）的进步，但这一范式日益受到高质量数据稀缺以及计算成本上升带来的边际收益递减的制约。因此，近期的研究越来越多地聚焦于从真实部署环境中进行持续学习，其中用户交互日志为模型提供了真实人类反馈和过程知识的丰富来源。然而，从用户日志中学习极具挑战性，因为日志具有非结构化和嘈杂的特性。原生LLM往往难以从嘈杂的用户行为中区分出有用的反馈信号，而用户日志收集与模型优化之间的差异（例如离策略优化问题）进一步加剧了这一难题。为此，我们提出了UNO（User log-driveN Optimization，用户日志驱动优化），这是一个利用用户日志改进大语言模型系统（LLMsys）的统一框架。UNO首先将日志提炼为半结构化……

    arXiv:2602.06470v4 Announce Type: replace-cross  Abstract: Scaling training data and model parameters has long driven progress in large language models (LLMs), but this paradigm is increasingly constrained by the scarcity of high-quality data and diminishing returns from rising computational costs. As a result, recent work increasingly focuses on continual learning from real-world deployment, where user interaction logs provide a rich source of authentic human feedback and procedural knowledge. However, learning from user logs is challenging due to their unstructured and noisy nature. Vanilla LLMs often struggle to distinguish useful feedback signals from noisy user behavior, and the disparity between user log collection and model optimization (e.g., the off-policy optimization problem) further strengthens the problem. To this end, we propose UNO (User log-driveN Optimization), a unified framework for improving LLM systems (LLMsys) with user logs. UNO first distills logs into semi-stru
    
[^194]: 从短视到远见：LLM智能体中的长时程规划

    From Myopic to Foresighted: Long-Horizon Planning in LLM Agents

    [https://arxiv.org/abs/2601.22311](https://arxiv.org/abs/2601.22311)

    该论文揭示了LLM智能体短视逐步推理导致长时程规划失败的根源，并提出FLARE方法，通过显式前瞻、反向价值传播和有限承诺机制实现未来感知的长时程规划。

    

    基于大语言模型（LLM）的智能体在短时程内展现出强大的逐步推理能力，但在长时程规划中往往难以保持连贯的行为。这种失败反映了一个根本性的不匹配：逐步推理会诱导出一种短视的、逐步贪心的策略，该策略足以应对短时程任务，但在长时程规划中会失效。从这一以规划为中心的视角出发，我们研究了处于确定性、完全结构化、具有显式状态转移和评估信号的环境中的LLM智能体。我们的分析揭示了短视策略的一个核心失败模式：由逐步评分诱导的局部最优选择会导致过早的承诺，这些承诺会随时间被系统性放大且难以恢复。我们提出了FLARE（未来感知前瞻与奖励估计，Future-aware LookAhead with Reward Estimation），作为未来感知规划的最小化实现，以强制执行显式前瞻、反向价值传播和有限承诺。

    arXiv:2601.22311v2 Announce Type: replace  Abstract: Large language model (LLM)-based agents exhibit strong step-by-step reasoning capabilities over short horizons, yet often fail to sustain coherent behavior over long planning horizons. This failure reflects a fundamental mismatch: step-wise reasoning induces a myopic, step-wise greedy policy that is adequate for short horizons but fails in long-horizon planning. From this planning-centric perspective, we study LLM-based agents in deterministic, fully structured environments with explicit state transitions and evaluation signals. Our analysis reveals a core failure mode of myopic policies: locally optimal choices induced by step-wise scoring lead to early commitments that are systematically amplified over time and difficult to recover from. We introduce FLARE (Future-aware LookAhead with Reward Estimation) as a minimal instantiation of future-aware planning to enforce explicit lookahead, backward value propagation, and limited commitm
    
[^195]: 极限意义下的安全语言生成

    Safe Language Generation in the Limit

    [https://arxiv.org/abs/2601.08648](https://arxiv.org/abs/2601.08648)

    本工作首次形式化了极限意义下的安全语言生成，证明了安全语言识别在一般情况下不可实现，并将安全生成的可解性刻画为等价于在极限下判断安全语言是有限还是无限。

    

    关于极限下学习语言的最新结果表明，尽管语言识别在一般情况下是不可能实现的，但对于可数个无限语言的集合而言，语言生成是可行的。随着这一基础性研究领域的不断扩展，我们需要考虑语言生成在现实场景中的影响。本工作首次对极限意义下的“安全”语言生成进行了形式化。基于极限学习的计算范式，我们形式化了安全语言识别与安全语言生成这两项任务。我们证明了一般情况下安全语言识别是不可能的，并且安全语言生成的难度至少与（普通）语言识别相当。我们对安全生成的可解性进行了刻画，表明其等价于在极限意义下学习安全语言是有限的还是无限的。

    arXiv:2601.08648v3 Announce Type: replace  Abstract: Recent results in learning a language in the limit have shown that, although language identification is impossible in general, language generation is possible for countable collections of infinite languages. As this foundational area expands, we need to consider the implications of language generation in real-world settings.This work offers the first formalization of \emph{safe} language generation in the limit. Building on the computational paradigm of learning in the limit, we formalize the tasks of safe language identification and generation. We prove that safe language identification is impossible in general and that safe language generation is at least as hard as (vanilla) language identification. We characterize the solvability of safe generation, showing that it is equivalent to learning whether the safe language is finite or infinite in the limit.
    
[^196]: 当相同的系数抵达不同的地方：大语言模型间分词器移植中的非对称可实现性

    When the Same Coefficients Reach Different Places: Asymmetric Realizability in Transplanting Tokenizers across Large Language Models

    [https://arxiv.org/abs/2601.00065](https://arxiv.org/abs/2601.00065)

    该论文揭示了大语言模型分词器移植中的一种“非对称可实现性”安全漏洞——同一系数向量在捐赠模型中统计惰性却在基础模型中产生高显著重构，据此可构造能通过权重合并且在LoRA微调下依然存活的“破坏者词元”后门。

    

    摘要（arXiv:2601.00065v4，公告类型：replace-cross）：在跨词表模型组合中的分词器移植（tokenizer transplant）方法将仅存在于捐赠模型中的嵌入行重构为共享词汇锚点上的加权组合，并在基础模型上复用这些系数。我们识别出这种重构的一个结构性几何性质：同一系数向量在捐赠模型与基础模型的锚点张成空间中会到达不同的集合，形成一种“非对称可实现性”（asymmetric realizability）差距。在65个捐赠-基础模型对上使用OMP，并通过CLP、WECHSEL和FOCUS进行跨算子验证，我们构造了“破坏者词元”（breaker tokens）：这种单一系数向量在捐赠模型锚点张成空间中保持统计惰性，却在基础模型中产生高显著性的重构。同一个Gemma-2-2B捐赠检查点可以对来自五个模型家族的13个不同下游基础模型实现这一构造。植入的方向能够通过权重合并，且干净的参考保持不变。在一个部署者案例研究中，标准的LoRA微调抑制了（原文摘要至此截断）

    arXiv:2601.00065v4 Announce Type: replace-cross  Abstract: Tokenizer transplant in cross-vocabulary model composition reconstructs donor-only embedding rows as weighted combinations over shared lexical anchors and reuses those coefficients on the base. We identify a structural geometric property of this reconstruction: the same coefficient vector reaches different sets in the donor and base anchor spans, an \emph{asymmetric realizability} gap. Across 65 donor-base pairs under OMP, with cross-operator validation on CLP, WECHSEL, and FOCUS, we construct \textit{breaker tokens}: single coefficient vectors that remain statistically inert in the donor anchor span while producing a high-salience reconstruction in the base. The same Gemma-2-2B donor checkpoint admits this construction against 13 different downstream bases drawn from five model families. The planted direction passes weight-merging with a clean reference unchanged. In a deployer case study, standard LoRA fine-tuning suppresses 
    
[^197]: 通过轮次级重要性采样与截断触发归一化稳定长时程LLM智能体的离策略训练

    Stabilizing Off-Policy Training for Long-Horizon LLM Agent via Turn-Level Importance Sampling and Clipping-Triggered Normalization

    [https://arxiv.org/abs/2511.20718](https://arxiv.org/abs/2511.20718)

    该论文提出SORL方法，通过轮次级重要性采样与截断触发的归一化机制，使策略优化与多轮交互结构对齐并抑制不可靠的离策略梯度更新，从而稳定长时程LLM智能体的离策略强化学习训练，防止性能崩溃。

    

    诸如PPO和GRPO等强化学习（RL）算法被广泛用于训练大语言模型（LLM）以完成多轮智能体任务。然而，在离策略训练流程中，这些方法可能表现出不稳定的优化动态，并容易发生性能崩溃。通过实证分析，我们识别出该设置下两个根本性的不稳定性来源：（1）token级策略优化与轮次结构化交互之间的粒度不匹配；（2）由离策略重要性采样和不准确优势估计所引起的高方差、不可靠的梯度更新。为应对这些挑战，我们提出了SORL（Stabilizing Off-Policy Reinforcement Learning for Long-Horizon Agent Training，面向长时程智能体训练的稳定离策略强化学习方法）。SORL引入了使策略优化与多轮交互结构对齐的机制，并自适应地抑制不可靠的离策略更新，从而带来更加保守和稳健的优化过程。

    arXiv:2511.20718v3 Announce Type: replace-cross  Abstract: Reinforcement learning (RL) algorithms such as PPO and GRPO are widely used to train large language models (LLMs) for multi-turn agentic tasks. However, in off-policy training pipelines, these methods can exhibit unstable optimization dynamics and are prone to perfor- mance collapse. Through empirical analysis, we identify two fundamental sources of instability in this setting: (1) a granularity mismatch between token-level policy optimization and turn- structured interactions, and (2) high-variance and unreliable gradient updates induced by off- policy importance sampling and inaccurate advantage estimation. To address these challenges, we propose SORL, Stabilizing Off-Policy Reinforcement Learning for Long-Horizon Agent Train- ing. SORL introduces mechanisms that align policy optimization with the structure of multi- turn interactions and adaptively suppress unreliable off-policy updates, yielding more conserva- tive and robu
    
[^198]: 基于源追踪多阶段大语言模型的文献端到端可靠材料信息抽取

    Reliable End-to-End Material Information Extraction from the Literature with Source-Tracked Multi-Stage Large Language Models

    [https://arxiv.org/abs/2510.05142](https://arxiv.org/abs/2510.05142)

    该论文提出了一个由大语言模型驱动的多阶段信息抽取流水线，通过迭代抽取与来源追踪机制，从文献中可靠地抽取实验报道材料的47个特征（涵盖成分、加工、微观结构与性能），特征级与元组级F1分数均达约0.96。

    

    数据驱动的材料发现需要大规模的实验数据集，然而大部分信息仍被困于非结构化的文献之中。现有的信息抽取工作通常只关注有限的特征集合，且尚未解决对理解材料行为至关重要的“成分-加工-微观结构-性能”一体化关系，这为构建全面的材料数据库带来了挑战。为填补这一空白，我们提出了一个由大语言模型驱动的多阶段信息抽取流水线，该流水线仅从实验报道的材料中捕获涵盖成分、加工、微观结构和性能的47个特征。该流水线将迭代抽取与来源追踪相结合，以同时提升准确性与可靠性。在特征层面（独立属性）和元组层面（相互依赖的特征）上的评估均获得了约0.96的F1分数。与单次抽取相比……（原文摘要此处截断）

    arXiv:2510.05142v2 Announce Type: replace  Abstract: Data-driven materials discovery requires large-scale experimental datasets, yet most of the information remains trapped in unstructured literature. Existing extraction efforts often focus on a limited set of features and have not addressed the integrated composition-processing-microstructure-property relationships essential for understanding materials behavior, thereby posing challenges for building comprehensive databases. To address this gap, we propose a multi-stage information extraction pipeline powered by large language models, which captures 47 features spanning composition, processing, microstructure, and properties exclusively from experimentally reported materials. The pipeline integrates iterative extraction with source tracking to enhance both accuracy and reliability. Evaluations at the feature level (independent attributes) and tuple level (interdependent features) yielded F1 scores around 0.96. Compared with single-pas
    
[^199]: 快速领会：从人类演示中挖掘隐式意图以实现个性化移动使用智能体

    Quick on the Uptake: Eliciting Implicit Intents from Human Demonstrations for Personalized Mobile-Use Agents

    [https://arxiv.org/abs/2508.08645](https://arxiv.org/abs/2508.08645)

    该论文提出IFRAgent框架，通过从人类演示中同时识别显式意图流（如操作步骤）和隐式意图流（如个人偏好）来构建SOP向量库与用户习惯库，从而实现个性化的移动使用智能体，并发布了涵盖40名中英文用户的MobileIAR数据集以评估人机意图对齐率。

    

    随着多模态大语言模型的不断进步，通过模拟人类在图形用户界面上的交互，移动任务的自动化已成为可能。为了增强移动使用智能体（mobile-use agents），以往的研究从人类演示中学习，但主要关注显式意图流（如步骤序列），而忽略了隐式意图流（如个人偏好），从而限制了个性化能力。在这项工作中，为了评估移动使用智能体与人类之间的意图对齐率，我们收集了MobileIAR数据集，该数据集涵盖40名使用英语和中文的用户。随后，我们提出了IFRAgent，一个建立在从人类演示中进行意图流识别之上的框架。IFRAgent通过分析人类演示中的显式意图流来构建查询级别的标准操作程序（SOP）向量库，并通过分析隐式意图流来构建用户级别的习惯库。

    arXiv:2508.08645v4 Announce Type: replace  Abstract: As multimodal large language models advance, the automation of mobile tasks has become feasible through the use of mobile-use agents that mimic human interactions from graphical user interfaces. To enhance mobile-use agents, previous studies learn from human demonstrations but primarily focus on explicit intention flows (e.g., step sequences), overlooking implicit intention flows (e.g., personal preferences) and thus limiting personalization. In this work, to evaluate the intention alignment rate between mobile-use agents and humans, we collect MobileIAR, a dataset covering 40 English- and Chinese-speaking users. Then we propose IFRAgent, a framework built upon intention flow recognition from human demonstrations. IFRAgent analyzes explicit intention flows from human demonstrations to construct a query-level vector library of standard operating procedures (SOP), and analyzes implicit intention flows to build a user-level habit reposi
    
[^200]: 角色化思考：通过角色感知推理推进角色扮演智能体

    Thinking in Character: Advancing Role-Playing Agents with Role-Aware Reasoning

    [https://arxiv.org/abs/2506.01748](https://arxiv.org/abs/2506.01748)

    本文提出角色感知推理（RAR）方法，通过角色身份激活与推理风格优化两个阶段，解决角色扮演智能体中的注意力偏移和风格漂移问题，使其具备更深入、更符合角色的类人思维推理能力。

    

    大语言模型（LLM）的发展极大地推动了角色扮演智能体（RPA）的研究兴趣，其应用包括情感陪伴和虚拟交互等。然而，近期的RPA通常基于显式对话数据构建，缺乏深入的、类人的内部思维过程，导致知识和风格表达流于表面。虽然可以采用大型推理模型（LRM）来模拟角色思维，但直接应用会受到注意力偏移（即RPA忘记自己的角色）和风格漂移（即推理过于正式和僵化，而非与角色一致的推理）的阻碍。为应对这些挑战，本文提出了一种新颖的角色感知推理（RAR）方法，该方法包含两个重要阶段：角色身份激活（RIA）和推理风格优化（RSO）。RIA在推理过程中利用角色档案显式引导模型，以对抗注意力偏移，

    arXiv:2506.01748v2 Announce Type: replace  Abstract: The advancement of Large Language Models (LLMs) has spurred significant interest in Role-Playing Agents (RPAs) for applications such as emotional companionship and virtual interaction. However, recent RPAs are often built on explicit dialogue data, lacking deep, human-like internal thought processes, resulting in superficial knowledge and style expression. While Large Reasoning Models (LRMs) can be employed to simulate character thought, their direct application is hindered by attention diversion (i.e., RPAs forget their role) and style drift (i.e., overly formal and rigid reasoning rather than character-consistent reasoning). To address these challenges, this paper introduces a novel Role-Aware Reasoning (RAR) method, which consists of two important stages: Role Identity Activation (RIA) and Reasoning Style Optimization (RSO). RIA explicitly guides the model with character profiles during reasoning to counteract attention diversion,
    
[^201]: TRIDENT：通过三维多样化红队数据合成增强大语言模型安全性

    TRIDENT: Enhancing Large Language Model Safety with Tri-Dimensional Diversified Red-Teaming Data Synthesis

    [https://arxiv.org/abs/2505.24672](https://arxiv.org/abs/2505.24672)

    提出TRIDENT自动化流水线，通过词汇多样性、恶意意图和越狱策略三个维度合成多样化的红队安全对齐数据，从而更全面地覆盖风险并增强大语言模型的安全性。

    

    大语言模型（LLMs）在各种自然语言处理任务中表现出色，但仍容易生成有害内容或被用于恶意目的。尽管已经引入了安全对齐数据集，通过监督微调（SFT）来缓解此类风险，但这些数据集往往缺乏全面的风险覆盖。大多数现有数据集主要关注词汇多样性，而忽视了其他关键维度。为解决这一局限性，我们提出了一种新颖的分析框架，用于系统性地衡量对齐数据集在三个关键维度上的风险覆盖：词汇多样性、恶意意图和越狱策略。我们进一步提出了TRIDENT，这是一个自动化流水线，利用基于角色的零样本LLM生成方式，产出覆盖上述维度的多样化且全面的指令。每条有害指令均配有符合伦理对齐的回应，从而生成……

    arXiv:2505.24672v3 Announce Type: replace  Abstract: Large Language Models (LLMs) excel in various natural language processing tasks but remain vulnerable to generating harmful content or being exploited for malicious purposes. Although safety alignment datasets have been introduced to mitigate such risks through supervised fine-tuning (SFT), these datasets often lack comprehensive risk coverage. Most existing datasets focus primarily on lexical diversity while neglecting other critical dimensions. To address this limitation, we propose a novel analysis framework to systematically measure the risk coverage of alignment datasets across three essential dimensions: Lexical Diversity, Malicious Intent, and Jailbreak Tactics. We further introduce TRIDENT, an automated pipeline that leverages persona-based, zero-shot LLM generation to produce diverse and comprehensive instructions spanning these dimensions. Each harmful instruction is paired with an ethically aligned response, resulting in t
    
[^202]: LoKI：大语言模型的低损伤知识植入

    LoKI: Low-damage Knowledge Implanting of Large Language Models

    [https://arxiv.org/abs/2505.22120](https://arxiv.org/abs/2505.22120)

    提出了LoKI，一种基于Transformer知识存储机理的参数高效微调技术，能在有效缓解灾难性遗忘、更好保留通用能力的同时，取得与全参数微调相当甚至更优的任务性能。

    

    微调使预训练模型适应特定任务，但存在灾难性遗忘（CF）的风险，即预训练阶段获得的关键知识被覆盖。为了在通用框架下解决灾难性遗忘问题，我们提出了低损伤知识植入（LoKI），这是一种参数高效微调（PEFT）技术，利用了关于知识如何存储在Transformer架构中的最新机理研究。我们在两个真实世界的微调场景中将LoKI与最先进的PEFT方法进行了比较。结果表明，LoKI在保持模型通用能力方面表现显著更优。同时，其任务特定性能与全参数微调相当，甚至在各种模型架构上超越这些PEFT方法。我们的工作将大语言模型知识存储的机理洞察与实际微调目标相结合，实现了二者之间的有效平衡……

    arXiv:2505.22120v3 Announce Type: replace  Abstract: Fine-tuning adapts pretrained models for specific tasks but poses the risk of catastrophic forgetting (CF), where critical knowledge from pretraining is overwritten. To address the issue of CF in a general-purpose framework, we propose Low-damage Knowledge Implanting (LoKI), a parameter-efficient fine-tuning (PEFT) technique that utilizes recent mechanistic understanding of how knowledge is stored in transformer architectures. We compare LoKI against state-of-the-art PEFT methods in two real-world fine-tuning scenarios. The results show that LoKI demonstrates significantly better preservation of general capabilities. At the same time, its task-specific performance is comparable to or even surpasses that of full parameter fine-tuning and these PEFT methods across various model architectures. Our work bridges the mechanistic insights of LLMs' knowledge storage with practical fine-tuning objectives, enabling an effective balance between
    
[^203]: 先行后跑！基于强化学习的简洁大语言模型推理

    Walk Before You Run! Concise LLM Reasoning via Reinforcement Learning

    [https://arxiv.org/abs/2505.21178](https://arxiv.org/abs/2505.21178)

    ConciseR 提出两阶段强化学习框架，先用 GRPO 保证答案正确性，再在所有采样答案都正确时用长度感知 GRPO（L-GRPO）奖励更简洁的解法，使 Qwen2.5-Math 模型在几乎不损失准确率的情况下每条回复减少约 6–8% 的 token 消耗。

    

    强化学习提升了大语言模型的数学推理能力，但准确率的提升往往伴随着更长的回复和更高的推理成本。训练模型使用更少的 token 可能会抑制那些帮助模型检测并纠正错误的关键推理步骤。我们提出了 ConciseR，一个两阶段框架，利用对同一问题多次尝试的结果来决定何时奖励简洁性。第一阶段使用组相对策略优化（GRPO）训练模型答案的正确性。第二阶段使用长度感知 GRPO（L-GRPO），仅当所有采样答案都正确时才倾向于更短的解法——因为在这种设置下，二值奖励会使每个响应的优势为零，无法产生学习信号。对于五个数学基准中的每一个，我们都使用其余四个基准来选择训练的停止点。相对于第一阶段，Qwen2.5-Math-1.5B 和 Qwen2.5-Math-7B 每个响应分别减少了 7.9% 和 5.7% 的 token 使用量，而准确率损失仅为 0.22 和 0.12 个百分点。

    arXiv:2505.21178v2 Announce Type: replace  Abstract: Reinforcement learning has improved the mathematical reasoning of large language models, but gains in accuracy often come with longer responses and higher inference costs. Training models to use fewer tokens risks discouraging the very steps that help them detect and correct mistakes. We introduce \emph{ConciseR}, a two-stage framework that uses the outcomes of repeated attempts at a problem to decide when to reward brevity. The first stage trains for correctness with Group Relative Policy Optimization (GRPO). The second uses Length-Aware GRPO (L-GRPO) to favor shorter solutions only when all sampled answers are correct, a setting in which binary rewards give every response zero advantage. For each of five mathematics benchmarks, we select the stopping point using the other four. Relative to Stage~1, Qwen2.5-Math-1.5B and Qwen2.5-Math-7B use 7.9\% and 5.7\% fewer tokens per response, with accuracy losses of 0.22 and 0.12 percentage p
    
[^204]: 成功在于细节：通过反事实方法评估与增强代码大语言模型的细节敏感性

    Success is in the Details: Evaluate and Enhance Details Sensitivity of Code LLMs through Counterfactuals

    [https://arxiv.org/abs/2505.14597](https://arxiv.org/abs/2505.14597)

    该论文提出了基于反事实扰动的CTF-Code基准来评估代码大语言模型的细节敏感性，并通过CTF-Instruct增量指令微调框架同时兼顾难度、多样性和敏感性，使模型在LiveCodeBench上获得超过10%的性能提升。

    

    代码敏感性是指代码大语言模型识别并响应问题描述中细节变化的能力。当前的代码基准测试和指令数据主要关注难度和多样性，而忽视了敏感性。我们首先引入了CTF-Code基准，该基准通过反事实扰动构建，旨在最小化输入变化的同时最大化输出变化。评估结果显示，与原始问题相比，许多大语言模型的性能下降超过10%。为了充分利用敏感性，我们提出了CTF-Instruct，这是一个增量式指令微调框架，它在现有数据的基础上进行扩展，并使用选择机制来满足难度、多样性和敏感性三个维度。实验表明，使用CTF-Instruct数据微调的大语言模型在CTF-Code上取得了超过2%的提升，在LiveCodeBench上获得了超过10%的性能提升，验证了通过增强大语言模型敏感性来提升其编程能力的可行性。

    arXiv:2505.14597v2 Announce Type: replace  Abstract: Code Sensitivity refers to the ability of Code LLMs to recognize and respond to details changes in problem descriptions. While current code benchmarks and instruction data focus on difficulty and diversity, sensitivity is overlooked. We first introduce the CTF-Code benchmark, constructed using counterfactual perturbations, minimizing input changes while maximizing output changes. The evaluation shows that many LLMs have a more than 10\% performance drop compared to the original problems. To fully utilize sensitivity, CTF-Instruct, an incremental instruction fine-tuning framework, extends on existing data and uses a selection mechanism to meet the three dimensions of difficulty, diversity, and sensitivity. Experiments show that LLMs fine-tuned with CTF-Instruct data achieve over a 2\% improvement on CTF-Code, and more than a 10\% performance boost on LiveCodeBench, validating the feasibility of enhancing LLMs' sensitivity to improve p
    
[^205]: 注意力机制视角：探索大语言模型对图结构数据的处理

    Attention Mechanisms Perspective: Exploring LLM Processing of Graph-Structured Data

    [https://arxiv.org/abs/2505.02130](https://arxiv.org/abs/2505.02130)

    本研究从注意力机制视角实证探索了大语言模型处理图结构数据的方式，揭示了LLM对图数据施加注意力的独特现象，并据此提出改进LLM图数据建模的见解。

    

    注意力机制是大语言模型（LLM）取得成功的关键因素，推动了多个领域的重大进展。然而，对于需要强调拓扑连接的图结构数据，注意力机制的表现不如基于固定链接的消息传递机制（例如图神经网络GNN所采用的机制）。这引发了一个问题：“在自然语言环境下，注意力机制对图是否失效？”基于这些观察，我们从注意力机制的视角开展了一项实证研究，探索大语言模型如何处理图结构数据，旨在更深入地理解LLM在图结构上的注意力行为。我们发现了LLM在图结构数据上应用注意力时的独特现象，并对这些发现进行分析，以改进LLM对图结构数据的建模。我们的主要研究发现是：1）虽然大语言模型能够识别图数据并……（摘要原文在此处截断）

    arXiv:2505.02130v2 Announce Type: replace  Abstract: Attention mechanisms are critical to the success of large language models (LLMs), driving significant advancements in multiple fields. However, for graph-structured data, which requires emphasis on topological connections, they fall short compared to message-passing mechanisms on fixed links, such as those employed by Graph Neural Networks (GNNs). This raises a question: ``Does attention fail for graphs in natural language settings?'' Motivated by these observations, we embarked on an empirical study from the perspective of attention mechanisms to explore how LLMs process graph-structured data. The goal is to gain deeper insights into the attention behavior of LLMs over graph structures. We uncovered unique phenomena regarding how LLMs apply attention to graph-structured data and analyzed these findings to improve the modeling of such data by LLMs. The primary findings of our research are: 1) While LLMs can recognize graph data and c
    
[^206]: MASK基准：解耦AI系统中的诚实性与准确性

    The MASK Benchmark: Disentangling Honesty From Accuracy in AI Systems

    [https://arxiv.org/abs/2503.03750](https://arxiv.org/abs/2503.03750)

    该论文提出了MASK基准，通过一个大规模人工精选的真实数据集直接测量模型“主动撒谎”的行为，首次实现了将AI系统的诚实性与准确性真正解耦。

    

    随着大语言模型（LLM）能力的提升和智能体化，对其输出的信任要求显著增长，与此同时，人们越来越担心模型可能会为了追求自身目标而学会撒谎。为应对这些担忧，围绕LLM“诚实性”这一概念的研究逐渐兴起，并出现了一系列旨在缓解欺骗行为的干预方法。然而，一些声称测量诚实性的基准实际上只是变相测量准确性——即模型信念的正确性。此外，目前尚不存在能直接测量语言模型在压力下是否会与经过稳健引导所形成的信念相矛盾的基准。在本工作中，我们引入了一个真实、大规模、由人工精心整理的数据集，用于直接测量“主动撒谎”行为，从而使我们能够将准确性与诚实性区分开来。在多样化的LLM中，我们发现虽然更大的模型在我们的基准上获得了更高的准确性

    arXiv:2503.03750v4 Announce Type: replace-cross  Abstract: As large language models (LLMs) become more capable and agentic, the requirement for trust in their outputs grows significantly, yet at the same time concerns have been mounting that models may learn to lie in pursuit of their goals. To address these concerns, a body of work has emerged around the notion of "honesty" in LLMs, along with interventions aimed at mitigating deceptive behaviors. However, some benchmarks claiming to measure honesty in fact simply measure accuracy--the correctness of a model's beliefs--in disguise. Moreover, no benchmarks currently exist for directly measuring whether language models contradict a robustly elicited belief under pressure. In this work, we introduce a realistic, large-scale human-curated dataset for directly measuring lies of commission, allowing us to disentangle accuracy from honesty. Across a diverse set of LLMs, we find that while larger models obtain higher accuracy on our benchmark
    
[^207]: 同质性偏差仅在西班牙裔美国人和女性方面于七个语言模型中表现一致

    Homogeneity Bias Is Consistent Across Seven Language Models Only for Hispanic Americans and Women

    [https://arxiv.org/abs/2501.02211](https://arxiv.org/abs/2501.02211)

    本研究在约730种分析组合下测试七个开放聊天模型，发现同质性偏差仅在西班牙裔美国人和女性两个群体上跨模型一致存在，而非裔和亚裔美国人相关的偏差因模型而异，且主要由名字引起。

    

    此前有报告称，语言模型在描写少数族裔和女性时，比描写美国白人和男性时缺乏多样性，这种模式被称为同质性偏差。但大多数报告只测试了单一模型。本研究测试了七个开放的聊天模型，使用明确提及群体名称的请求，并对每个模型在大约730种分析选择组合下进行了检验。在标准设置下，关于西班牙裔美国人和女性的文本在所有七个模型中都更加同质化，即使隐藏名字后仍然如此，尽管性别效应较小。对于非裔和亚裔美国人，偏差的方向则因模型而异。对于非裔美国人而言，这些差异主要来自模型文本中的名字；在隐藏名字后，模型对非裔美国人的估计不再表现出可检测的差异。此外，聊天模型还会用一种共享的身份词汇来描述少数族裔群体，而标准测量方法无法捕捉到这一点。只有关于西班牙裔和性别的模式可以预期在其他情况下依然成立。

    arXiv:2501.02211v4 Announce Type: replace-cross  Abstract: Language models have been reported to write about racial minorities and women with less variety than about White Americans and men, a pattern called homogeneity bias. Most reports tested one model. We tested seven open chat models, with requests that name the group, under about 730 combinations of analysis choices per model. At standard settings, text about Hispanic Americans and about women was more uniform in all seven models, even with first names hidden, although the gender effect was small. For African and Asian Americans, the direction depended on the model. For African Americans, these differences came mainly from the first names in the models' texts. With names hidden, the models' estimates for African Americans no longer differed detectably. Chat models also described minority subjects with a shared identity vocabulary that the standard measure misses. Only the Hispanic and gender patterns can be expected to hold in ot
    
[^208]: CARROT：面向RAG的学习型成本约束检索优化系统

    CARROT: A Learned Cost-Constrained Retrieval Optimization System for RAG

    [https://arxiv.org/abs/2411.00744](https://arxiv.org/abs/2411.00744)

    该论文提出CARROT系统，将检索优化建模为成本约束问题并采用蒙特卡洛树搜索方法，解决了现有RAG系统中块独立检索、效用非单调以及检索策略无法适应查询特点的三大挑战。

    

    大语言模型（LLM）在生成和推理任务中展现出令人印象深刻的能力，但在处理最新知识方面存在困难，导致不准确或幻觉。检索增强生成（RAG）通过检索外部知识并将其融入输入提示中缓解了这一问题。特别是，由于LLM的上下文窗口限制和长上下文幻觉，通常只检索最相关的“块”。然而，当前的RAG系统面临三个关键挑战：（1）块通常是独立检索的，没有考虑它们之间的关系，例如冗余和排序；（2）块的效用是非单调的，因为添加更多块可能会降低质量；（3）检索策略无法适应不同查询的独特特征。为了克服这些挑战，我们设计了一个面向RAG的成本约束检索优化框架。我们采用蒙特卡洛树搜索……

    arXiv:2411.00744v3 Announce Type: replace-cross  Abstract: Large Language Models (LLMs) have demonstrated impressive ability in generation and reasoning tasks but struggle with handling up-to-date knowledge, leading to inaccuracies or hallucinations. Retrieval-Augmented Generation (RAG) mitigates this by retrieving and incorporating external knowledge into input prompts. In particular, due to LLMs' context window limitations and long-context hallucinations, only the most relevant "chunks" are retrieved. However, current RAG systems face three key challenges: (1) chunks are often retrieved independently without considering their relationships, such as redundancy and ordering; (2) the utility of chunks is non-monotonic, as adding more chunks can degrade quality; and (3) retrieval strategies fail to adapt to the unique characteristics of different queries. To overcome these challenges, we design a cost-constrained retrieval optimization framework for RAG. We adopt a Monte Carlo Tree Searc
    

