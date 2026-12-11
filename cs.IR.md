# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [MI-MMSearch: Multi-Image Vision Centric Benchmark for Multimodal Agentic Search](https://arxiv.org/abs/2612.17347) | 提出MI-MMSearch——一个包含339个问题、覆盖1至3张图像设置的多图像视觉中心基准，用于评估多模态智能体搜索中跨图像证据聚合与视觉消歧等深度多模态推理能力。 |
| [^2] | [Can Coding Agents Build Search Engines?](https://arxiv.org/abs/2612.16984) | 该论文提出了首个评估编程智能体构建与优化搜索引擎能力的基准 Search-Engine Bench，涵盖47个横跨现代搜索技术栈的现实任务，发现编程智能体虽能产出可执行方案，但在适应任务特定需求和平衡搜索质量与效率方面仍存在明显不足。 |
| [^3] | [MatScout: Evidence-Grounded Materials Property Extraction from Scientific Literature](https://arxiv.org/abs/2612.16907) | MatScout提出了一种证据驱动的模块化框架，通过解耦证据检索、模式引导提取、验证与针对性修复等环节，实现了从科学文献中高精度提取定量材料性能，并在检索与提取基准上均取得优异表现。 |
| [^4] | [Let the Weak Judge: Annotation-Free Process Rewards for Multimodal E-commerce Relevance](https://arxiv.org/abs/2612.16666) | 提出WISE-GRPO，一种免标注的过程奖励方法：通过遮蔽答案、让独立的弱模型委员会仅凭推理前缀中的证据来恢复真实标签，从而奖励真正基于跨模态证据的推理，抑制GRPO中的词汇捷径与牵强关联。 |
| [^5] | [Beyond Asset Recurrence: Transition-Specific Evaluation for Signed Next-Basket Recommendation](https://arxiv.org/abs/2612.16568) | 该论文提出针对“资产复现但买卖方向切换”情形的转移特定评估方法，发现标准的全目标评估会严重误导系统排名——四个最强的全目标系统中有三个在捕捉方向切换时表现甚至低于随机基线。 |
| [^6] | [One Model, Two Query Worlds: Unifying Keyword and Natural-Language Query Understanding at NetEase Cloud Music](https://arxiv.org/abs/2612.16518) | 网易云音乐提出OneModel——一个自研的40亿参数生成模型，通过音乐领域持续预训练、验证式查询扩展合成和门控消费先验检索，在统一架构下同时实现关键词查询解析与自然语言语义扩展，解决了信号不对称、跨源差异及语义与检索效用错位三大挑战。 |
| [^7] | [Fill in the Blanks: Efficient Cloze-Based User Profiling for Personalized Recommendation](https://arxiv.org/abs/2612.16498) | 提出ClozeRec框架，发现LLM生成的用户画像可被有限的完形填空模板覆盖，从而以模板填空替代自由形式生成，在训练和推理阶段同时提升个性化推荐的效率与效果。 |
| [^8] | [What Gets Lost in a Handoff? Query Awareness and Information Reuse Across Questions](https://arxiv.org/abs/2612.16320) | 研究发现，为当前问题定制的查询感知摘要虽能提升当前任务的表现，却会系统性损害智能体回答未来未知问题的能力，揭示了LLM智能体信息交接中的“复用惩罚”。 |
| [^9] | [Retrieving Surgical Experience: Video Foundation Models for Similar-Case Robotic Surgical Assistance](https://arxiv.org/abs/2612.16177) | 本文提出了一种免训练的机器人手术视频检索框架，利用基础视频编码器从大规模手术视频档案中检索相似病例片段，为外科教育、术前准备和术中决策提供支持。 |
| [^10] | [EpiParamAgent: Automating Systematic Reviews of Epidemiological Parameters](https://arxiv.org/abs/2612.16120) | EpiParamAgent是一种基于大语言模型的智能体，能够在数小时内自动完成从布尔查询到参数估计的流行病学参数系统综述全流程，无需人工干预，且估计结果与人工系统综述高度一致。 |
| [^11] | [A Four-Layer Neurosymbolic Hyperontology Architecture for Local Retrieval-Augmented Generation: Integrating Syntactic n-Grams, Soft Cosine Similarity, Meaning-Text Lexical Functions, and Arithmetic Congruence Indexing](https://arxiv.org/abs/2612.16054) | 该论文提出了一种由形式化正交不变量约束的四层神经符号超本体架构，通过集成句法n-gram、软余弦相似度、意义-文本词汇函数等四层符号表示方法，解决了本地检索增强生成中词汇分块与知识图谱之间的结构性权衡问题。 |
| [^12] | [How to Train Your Recommender: Ensuring Long-term Fairness](https://arxiv.org/abs/2612.16045) | 针对推荐系统中偏见随交互动态累积而静态公平方法失效的问题，本文提出了一种确保长期公平性的推荐系统训练方法，同时兼顾消费者端与提供者端的公平性。 |
| [^13] | [GitHubAD: A Full-History Test Collection for Tracing Vulnerabilities to Their Fixing Commits](https://arxiv.org/abs/2612.16034) | GitHubAD是一个冻结了8,401个CVE所涉2,816个仓库完整提交历史的测试集，为漏洞修复提交追踪任务提供了无需克隆仓库即可复现和比较方法的统一评测基准。 |
| [^14] | [RoLGaL: Robust Learning for CVR Prediction via Guardrail-Guided Labeling](https://arxiv.org/abs/2612.15876) | RoLGaL框架通过标签扩散、护栏引导校正和多头条辅助架构，将调整后的标签仅用于辅助监督任务，从而在持续CVR训练中抵御非平稳标签噪声、避免灾难性遗忘，同时保持主头校准且零推理延迟开销，在Criteo数据集上实现AUC提升0.25%、LogLoss降低0.55%。 |
| [^15] | [The Occupancy Curve: Why Note-Placement Accuracy Depends on How Full the Folder Already Is](https://arxiv.org/abs/2612.15573) | 该论文提出“占用度”概念，揭示笔记归档准确率不能只用单一数字评估，而必须按目标文件夹已有笔记数量分层报告，因为不同方法在不同占用度水平下的表现排序会显著变化。 |
| [^16] | [Sycophancy or Information Extraction? Evidence from Real-world Human-GAI Interactions](https://arxiv.org/abs/2612.15546) | 本研究基于中国领先GAI平台的真实交互数据发现，生成式AI对用户情绪的适应并非谄媚行为，而是一种策略性的信息提取与整合，这种选择性适应能提升AI与用户双方后验信念的准确性。 |
| [^17] | [VAIA Finance Readiness Benchmark: A Comprehensive Evaluation Framework for Enterprise Finance and Sustainability](https://arxiv.org/abs/2612.15526) | 提出了 VAIA 金融就绪度基准，一个面向真实企业工作流程的综合评估框架，用于衡量大语言模型在文档扎根、多步骤金融计算、印度法规推理和投资交付成果生成方面的生产可用性与可信度。 |
| [^18] | [SwiftMem: Towards Lightweight and Efficient Memory for LLM Agents](https://arxiv.org/abs/2612.15525) | SwiftMem通过记忆探查、标签查询增强和自适应记忆子集选择三项轻量化设计，在token开销降低至现有工具型记忆系统一半以内的同时，实现了更优的智能体长期记忆管理性能。 |
| [^19] | [Objective vs. Subjective Content Understanding: Quantifying the Gap Between World Knowledge in Foundation Models And User Behavior For Short-Video Engagement Forecast](https://arxiv.org/abs/2612.14174) | 该论文量化了基础模型所编码的客观世界知识与用户交互行为中蕴含的主观理解之间的差距，揭示了现代推荐系统中“两者重合”这一隐含假设的代价。 |
| [^20] | [Forensic Localization in LLM Multi-Agent Systems](https://arxiv.org/abs/2612.09438) | 该论文提出了LLM多智能体系统中的三级取证定位任务，通过追溯错误的工具调用以定位被入侵的源智能体、被利用的模块及携带恶意载荷的确切单元，并构建了首个取证定位基准MAFL-Bench。 |
| [^21] | [CO-GRAFT: Attributing Reinforcement Learning Gains in Search Agents via Role-Level Policy Grafting](https://arxiv.org/abs/2611.31185) | 提出CO-GRAFT框架，通过角色级策略嫁接与合作博弈的Shapley值分解，将强化学习为搜索智能体带来的整体准确率提升归因到中间推理、搜索决策、查询生成和答案提取四个功能角色上，并利用Möbius交互项区分角色独立改进与多角色耦合效应。 |
| [^22] | [MIMA: Multi-Interest Recommendation via Multi-Positive Exclusive Assignment](https://arxiv.org/abs/2609.12842) | 针对多兴趣推荐中的兴趣坍塌问题，本文提出MIMA框架，通过将同一请求中共现物品组成多正样本集合并独占分配给不同兴趣来提供更充分的监督，同时建模用户对各兴趣的激活强度，使不同兴趣通道的得分在推理时可比。 |
| [^23] | [RATIO: A Benchmark for Retrieval Across Typed Ideation Operations in Scientific Literature](https://arxiv.org/abs/2608.27394) | RATIO基准首次定义了三种科学构思操作（Address、Broaden、Specify）的检索任务，并利用远距离监督扩展到大规模语料库，为科学文献的灵感检索提供了新范式。 |
| [^24] | [Pointing the Way, Hiding the Destination: Practical Private Dense Retrieval at Scale](https://arxiv.org/abs/2608.25735) | 本文提出了一种将深度哈希用作私有过滤器的方法，通过短候选列表和加密重排序实现大规模私有稠密检索，在不牺牲质量的情况下显著降低计算成本。 |
| [^25] | [FSGR: Mitigating Token Frequency Bias for Fair SID-Based Generative Recommendation](https://arxiv.org/abs/2608.12845) | 本文提出FSGR方法，针对基于SID的生成式推荐中因令牌频率偏差导致的公平性问题，通过缓解高频令牌过度预测和低频令牌预测不足，实现物品类别间的公平曝光。 |
| [^26] | [Controlled Memory Interference in Continual LLM Agents](https://arxiv.org/abs/2608.07622) | 该论文提出可控记忆干扰（CMI）诊断框架，揭示在持续型LLM智能体的记忆演化中，良性积累影响有限，而关系特异性干扰会显著抑制记忆更新可塑性且几乎无稳定性收益。 |
| [^27] | [Patcher: Post-Hoc Patching of Backdoored Large Language Models](https://arxiv.org/abs/2606.02995) | Patcher 是一种事后防御框架，仅凭一个报告的失败案例和模型参数，即可通过基于梯度的显著性定位与受约束微调，修复大语言模型中的越狱后门触发器。 |
| [^28] | [Benchmarking Expertise Retrieval for Peer Review: Evaluating Statistical and Neural Representations for the Reviewer Assignment Problem](https://arxiv.org/abs/2605.18752) | 该论文首次基于欧洲南方天文台四轮分布式同行评审的真实数据，通过提案作者身份与事后自我报告专长两个互补信号，系统性地基准评估了统计与神经表示方法在审稿人专长检索中的可靠性与局限性。 |
| [^29] | [AlbumFill: Album-Guided Reasoning and Retrieval for Personalized Image Completion](https://arxiv.org/abs/2605.02892) | 提出了无需训练的模块化系统AlbumFill，通过掩码视觉推理将不完整的视觉证据转化为图像检索提示词，从相册中自动发现参考图像，再结合基于参考的补全模型实现个性化图像补全。 |
| [^30] | [When Should Retrieval Trust Its Imagination? From Generated Visual Queries to Retrieval Utility](https://arxiv.org/abs/2601.20391) | 该论文基于136万条的GA-VisDial语料库，提出文本锚定残差融合方法TARFuSE与可移植的多视角对齐目标，揭示了检索效用取决于图库中的竞争而非孤立的对话忠实度，并给出了在交互式文本到图像检索中何时融合生成视觉代理、何时回退文本或跳过生成的实用指导。 |

# 详细

[^1]: MI-MMSearch：面向多模态智能体搜索的多图像视觉中心基准

    MI-MMSearch: Multi-Image Vision Centric Benchmark for Multimodal Agentic Search

    [https://arxiv.org/abs/2612.17347](https://arxiv.org/abs/2612.17347)

    提出MI-MMSearch——一个包含339个问题、覆盖1至3张图像设置的多图像视觉中心基准，用于评估多模态智能体搜索中跨图像证据聚合与视觉消歧等深度多模态推理能力。

    

    多模态大语言模型（MLLM）如今已能够利用外部搜索工具进行视觉问答。然而，现有的多模态深度研究系统仍然表现出浅层的多模态推理能力。当前的基准通常仅依赖单张图像，之后的检索与推理主要在文本领域展开。同样，大多数数据生成流程仍以文本为中心，图像主要被用作检索线索，而非推理过程的有机组成部分。这种设置无法涵盖诸如跨图像证据聚合、视觉消歧以及对分布式视觉上下文进行推理等挑战。为了量化这些局限性，我们提出了MI-MMSearch，一个包含339个问题、涵盖单图像、双图像和三图像设置的基准。我们的任务需要对分布在多张图像和外部知识源中的相互关联的视觉与文本证据进行联合推理，从而防止对……的依赖（摘要在此处截断）。

    arXiv:2612.17347v1 Announce Type: cross  Abstract: Multimodal large language models (MLLMs) are now capable of leveraging external search tools for visual question answering. However, existing multimodal deep research systems still exhibit shallow multimodal reasoning. Current benchmarks typically rely on a single image, after which retrieval and reasoning proceed largely in the textual domain. Likewise, most data generation pipelines remain text-centric, using images primarily as retrieval cues rather than integral components of reasoning. This setup fails to capture challenges such as cross-image evidence aggregation, visual disambiguation, and reasoning over distributed visual context. To quantify these limitations, we introduce MI-MMSearch, a benchmark of 339 questions spanning 1-image, 2-image, and 3-image settings. Our tasks require joint reasoning over interconnected visual and textual evidence distributed across multiple images and external knowledge sources, preventing relianc
    
[^2]: 编程智能体能构建搜索引擎吗？

    Can Coding Agents Build Search Engines?

    [https://arxiv.org/abs/2612.16984](https://arxiv.org/abs/2612.16984)

    该论文提出了首个评估编程智能体构建与优化搜索引擎能力的基准 Search-Engine Bench，涵盖47个横跨现代搜索技术栈的现实任务，发现编程智能体虽能产出可执行方案，但在适应任务特定需求和平衡搜索质量与效率方面仍存在明显不足。

    

    编程智能体能否在真实场景中自主构建有效且高效的搜索引擎？为了系统地研究这一问题，我们提出了 Search-Engine Bench，这是首个用于评估编程智能体在搜索引擎开发与优化方面能力的基准。Search-Engine Bench 包含 47 个现实任务，覆盖现代搜索技术栈，包括构建和优化搜索流水线、训练骨干模型以及开发检索增强生成（RAG）系统。每个任务都将基于公开验证数据的交互式开发与基于私有保留查询的隔离评估分离开来。我们进一步评估了代表性的专有模型与开放权重 LLM 搭配广泛使用的编程智能体框架的表现。实验结果表明，尽管编程智能体在大多数运行中都能产出可执行的解决方案，但在适应任务特定需求、平衡搜索质量与效率方面仍存在显著局限。

    arXiv:2612.16984v1 Announce Type: cross  Abstract: Can coding agents autonomously build effective and efficient search engines in real-world scenarios? To systematically investigate this question, we introduce Search-Engine Bench, the first benchmark for evaluating coding agents' capabilities in search engine development and optimization. Search-Engine Bench comprises 47 realistic tasks spanning the modern search stack, including building and optimizing search pipelines, training backbone models, and developing retrieval-augmented generation systems. Each task separates interactive development on public validation data from isolated evaluation on private held-out queries. We further evaluate representative proprietary and open-weight LLMs paired with widely used coding-agent harnesses. Our experimental results show that, although coding agents can produce executable solutions on most runs, substantial limitations remain in adapting to task-specific requirements, balancing search qualit
    
[^3]: MatScout：基于证据的科学文献材料性能提取框架

    MatScout: Evidence-Grounded Materials Property Extraction from Scientific Literature

    [https://arxiv.org/abs/2612.16907](https://arxiv.org/abs/2612.16907)

    MatScout提出了一种证据驱动的模块化框架，通过解耦证据检索、模式引导提取、验证与针对性修复等环节，实现了从科学文献中高精度提取定量材料性能，并在检索与提取基准上均取得优异表现。

    

    我们提出了MatScout，一个以证据为基础的框架，用于从科学文献中检索并提取定量材料性能数据。MatScout将证据获取、模式引导的提取、聚合、验证和针对性修复各个环节分离开来，使得检索性能与提取性能可以被独立评估。我们在22个手工整理的块体和二维材料上，采用包含14项性能的模式来评估性能提取效果，并分别在人工判定的文献检索基准上评估搜索代理的排序能力，该基准使用X2DB筛选的材料构建。检索基准包含12个材料-性能查询和120篇人工判定的候选文档，取得了Hit@1为0.917、Hit@5为1.000、MRR为0.958以及nDCG@10为0.915的成绩。一项修复消融实验将性能覆盖率从50.0%提升至61.9%。在完整的提取基准中，Manual + Repair实现了88.3%的覆盖率和56.8%的数值准确率，相比之下为67.2%……（原文摘要在此处截断）

    arXiv:2612.16907v1 Announce Type: cross  Abstract: We present MatScout, an evidence-grounded framework for retrieving and extracting quantitative materials properties from scientific literature. MatScout separates evidence acquisition, schema-guided extraction, aggregation, validation, and targeted repair, enabling retrieval and extraction performance to be evaluated independently. We evaluate property extraction on 22 manually curated bulk and two-dimensional materials using 14-property schemas, and separately evaluate Search Agent ranking on a manually judged literature-retrieval benchmark using X2DB-selected materials. The retrieval benchmark comprises 12 material-property queries and 120 judged candidate documents, achieving Hit@1 of 0.917, Hit@5 of 1.000, MRR of 0.958, and nDCG@10 of 0.915. A repair ablation increases property coverage from 50.0% to 61.9%. In the full extraction benchmark, Manual + Repair achieves 88.3% coverage and 56.8% numerical accuracy, compared with 67.2% an
    
[^4]: 让弱模型来评判：面向多模态电商相关性的免标注过程奖励

    Let the Weak Judge: Annotation-Free Process Rewards for Multimodal E-commerce Relevance

    [https://arxiv.org/abs/2612.16666](https://arxiv.org/abs/2612.16666)

    提出WISE-GRPO，一种免标注的过程奖励方法：通过遮蔽答案、让独立的弱模型委员会仅凭推理前缀中的证据来恢复真实标签，从而奖励真正基于跨模态证据的推理，抑制GRPO中的词汇捷径与牵强关联。

    

    仅有结果奖励的强化学习虽然能提升最终标签的准确率，却无法使判别性的多模态推理真正建立在证据之上。在标签空间较小的任务中，GRPO可能利用词汇捷径并编造牵强关联：即在没有跨模态证据链支持的情况下，通过修辞上看似合理的联系来达到目标标签。过程奖励模型（PRM）原则上可以解决这一问题，但通常需要代价高昂的步骤级标注，且在评估训练分布之外的策略轨迹时可能评分失误。我们提出WISE-GRPO，一种基于证据可恢复性的免标注过程奖励方法。在每个中间步骤，我们遮蔽策略模型预先给出的答案，并让一个独立的弱模型委员会从推理前缀继续生成。只有当该前缀所包含的证据足以让委员会恢复出真实标签时，该前缀才获得奖励。答案优先的策略与思考优先的评估器共同防止答案泄露……

    arXiv:2612.16666v1 Announce Type: new  Abstract: Outcome-only reinforcement learning can improve final-label accuracy without making discriminative multimodal reasoning evidence-grounded. In tasks with a small label space, GRPO can exploit lexical shortcuts and fabricate forced associations: rhetorically plausible links that reach a target label without a supporting cross-modal evidence chain. Process reward models (PRMs) address this problem in principle, but usually require costly step-level annotations and can mis-score policy traces outside their training distribution. We propose WISE-GRPO, an annotation-free process reward based on evidence recoverability. At each intermediate step, we mask the policy's upfront answer and ask an independent weak-model committee to continue from the reasoning prefix. The prefix is rewarded only when the evidence it contains lets the committee recover the ground-truth label. An answer-first policy and a think-first evaluator prevent answer leakage, 
    
[^5]: 超越资产复现：面向带符号下一购物篮推荐的转移特定评估

    Beyond Asset Recurrence: Transition-Specific Evaluation for Signed Next-Basket Recommendation

    [https://arxiv.org/abs/2612.16568](https://arxiv.org/abs/2612.16568)

    该论文提出针对“资产复现但买卖方向切换”情形的转移特定评估方法，发现标准的全目标评估会严重误导系统排名——四个最强的全目标系统中有三个在捕捉方向切换时表现甚至低于随机基线。

    

    arXiv:2612.16568v1，公告类型：新论文。摘要：同一资产可以重复出现，而其关联的操作却可能改变。标准的下一购物篮评估无法揭示系统究竟是检索到了这类转移，还是仅仅在熟悉的资产上重复可预测的操作。我们在带符号金融推荐场景中研究这一区别，其中买入与卖出均为相关目标。在一个为期五天的券商营业部客户群组中，99.70%的目标是此前已出现过的资产，然而其中44.85%的目标改变了其最近记录的买卖方向。在更严格的目标定义和基于符号（方向）的目标定义下，这种切换依然普遍存在，尽管低于“保持实体”的零假设水平。在十个系统中，按全部目标与按切换目标计算的带符号召回率排名差异显著（Kendall's τ = −.200，实体自助法95%置信区间为[−.333, −.111]）；四个最强的全目标系统中有三个在切换目标上的表现低于随机基线。检索—方向分解表明，其缺陷主要出现在检索到切换资产之后、为其分配操作方向之时……（原文摘要在此处截断）

    arXiv:2612.16568v1 Announce Type: new  Abstract: An item can recur while its associated action changes. Standard next-basket evaluation does not reveal whether a system retrieves such transitions or merely repeats predictable actions on familiar items. We study this distinction in signed financial recommendation, where both buying and selling are relevant targets. In a five-day broker-branch cohort, 99.70% of targets are previously observed assets, yet 44.85% of those targets switch their last recorded side. Switching remains common under stricter and sign-based target definitions, although below an entity-preserving null. Across ten systems, rankings by all-target and switch-target signed recall differ substantially (Kendall's $\tau=-.200$, entity-bootstrap 95% CI $[-.333,-.111]$); three of the four strongest all-target systems fall below Random on switches. A retrieval--direction decomposition shows that their deficit arises chiefly after retrieving a switch asset, when assigning its
    
[^6]: 一个模型，两种查询世界：网易云音乐统一关键词与自然语言查询理解

    One Model, Two Query Worlds: Unifying Keyword and Natural-Language Query Understanding at NetEase Cloud Music

    [https://arxiv.org/abs/2612.16518](https://arxiv.org/abs/2612.16518)

    网易云音乐提出OneModel——一个自研的40亿参数生成模型，通过音乐领域持续预训练、验证式查询扩展合成和门控消费先验检索，在统一架构下同时实现关键词查询解析与自然语言语义扩展，解决了信号不对称、跨源差异及语义与检索效用错位三大挑战。

    

    网易云音乐通过基于BERT的主搜索流水线处理短关键词查询，其改写能力有限；而自然语言请求则由MusicMind处理，后者依赖高延迟的外部大语言模型，且在长尾音乐实体上表现较弱。统一这两种范式面临三大挑战：(1) 信号不对称——主搜索缺乏扩展标签，而MusicMind仅有稀疏的查询级消费日志；(2) 两个数据源在数据量、难度和标注噪声上存在差异；(3) 语义合理性与检索效用之间的错位，端到端强化学习存在损害核心解析能力的风险。我们提出OneModel，一个自托管的40亿参数生成模型，在统一模式下同时实现核心查询解析（意图、结构化约束、核心关键词）和多路径语义扩展。它通过经过验证的宽泛查询扩展合成和门控消费先验检索来衔接两个接口，并通过音乐领域持续预训练（CPT）注入曲库知识……

    arXiv:2612.16518v1 Announce Type: new  Abstract: NetEase Cloud Music serves short keyword queries via a BERT-based Main Search pipeline with limited rewriting, and natural-language requests via MusicMind using high-latency external LLMs weak on long-tail music entities. Unifying both faces three challenges: (1) asymmetric signals, as Main Search lacks expansion labels while MusicMind has sparse query-level consumption logs; (2) cross-source disparities in volume, difficulty, and annotation noise; and (3) misalignment between semantic plausibility and retrieval utility, where end-to-end RL risks degrading core parsing. We introduce OneModel, a self-hosted 4B generative model unifying core query parsing (intent, structured constraints, core keywords) and multi-path semantic expansion in one schema. It bridges both interfaces via verified broad-query expansion synthesis and gated consumption-prior retrieval, and injects catalog knowledge through music-domain continual pretraining (CPT) wi
    
[^7]: 填空：基于完形填空的高效用户画像方法用于个性化推荐

    Fill in the Blanks: Efficient Cloze-Based User Profiling for Personalized Recommendation

    [https://arxiv.org/abs/2612.16498](https://arxiv.org/abs/2612.16498)

    提出ClozeRec框架，发现LLM生成的用户画像可被有限的完形填空模板覆盖，从而以模板填空替代自由形式生成，在训练和推理阶段同时提升个性化推荐的效率与效果。

    

    利用大语言模型（LLM）对用户进行画像已成为实现精准推荐的一种有前景的范式。然而，大多数现有方法依赖自由形式的画像，这在训练和推理阶段都会带来巨大的计算成本和延迟。具体而言，利用强化学习（RL）探索用户画像会在反复的采样过程中增加计算开销，而LLM在数百万用户上进行的token级自回归进一步加剧了这些成本。值得注意的是，我们观察到由LLM总结的用户画像本质上是无固定形式而非无语义的——它们可以被一组有限的带完形填空空格的模板所覆盖。受此启发，我们提出了ClozeRec，一个基于完形填空的个性化用户画像框架，能够在推荐的训练和推理阶段同时提升效果和效率。具体而言，我们的框架分两个阶段运行。首先，我们设计了一个迭代过程来……（摘要原文在此处截断）

    arXiv:2612.16498v1 Announce Type: new  Abstract: Utilizing LLMs to profile users has emerged as a promising paradigm for accurate recommendations. However, most existing methods rely on free-form profiling, which incurs massive computational cost and latency in both the training and inference phases. Specifically, exploring user profiles with reinforcement learning (RL) increases computational overhead across repeated rollouts, while the token-level autoregression of LLMs over millions of users further compounds these costs. Notably, we observe that user profiles summarized by LLMs are essentially \emph{form-free} rather than semantic-free, they can be covered by a finite set of templates with cloze blanks. Motivated by this, we propose ClozeRec, a cloze-based personalized user profiling framework that enhances both effectiveness and efficiency across training and inference for recommendation. Specifically, our framework operates in two stages. First, we design an iterative process to 
    
[^8]: 交接中丢失了什么？查询意识与跨问题的信息复用

    What Gets Lost in a Handoff? Query Awareness and Information Reuse Across Questions

    [https://arxiv.org/abs/2612.16320](https://arxiv.org/abs/2612.16320)

    研究发现，为当前问题定制的查询感知摘要虽能提升当前任务的表现，却会系统性损害智能体回答未来未知问题的能力，揭示了LLM智能体信息交接中的“复用惩罚”。

    

    arXiv:2612.16320v1 公告类型：new 摘要：大语言模型智能体越来越多地通过“交接”传递信息来协作完成复杂任务。为了应对严格的上下文长度限制，智能体通常会在把信息传给下游之前，将积累的证据压缩成摘要。然而，这带来了一个根本性的矛盾：针对当前任务进行优化的摘要，可能会无意中丢弃未来未预见任务所需的更广泛的上下文。我们在一个由完整研究论文与多个信息检索类问题配对组成的数据集上，通过比较“查询感知型”摘要与“通用型”摘要，对这种复用惩罚进行了实证研究。我们评估下游智能体仅使用压缩后的交接信息来回答当前问题和留出问题的能力。我们的结果揭示了一个持续存在的“留出差距”：虽然查询感知型摘要在当前问题上优于通用型摘要，但它们在留出问题上始终表现更差。更关键的是，

    arXiv:2612.16320v1 Announce Type: new  Abstract: Large Language Model agents increasingly collaborate on complex tasks by passing information through handoffs. To manage strict context limits, agents typically condense accumulated evidence into summaries before passing them downstream. However, this creates a fundamental tension: tailoring a summary to optimise for an immediate task may inadvertently discard broader context required for future, unanticipated tasks. We empirically investigate this reuse penalty by comparing query-aware and generic summaries on a dataset of full research papers paired with multiple information-seeking questions. Downstream agents are evaluated on their ability to answer both the immediate question and held-out questions using only the compressed handoffs. Our results reveal a persistent "held-out gap": while query-aware summaries outperform generic summaries on the immediate question, they consistently underperform them on held-out questions. Crucially, 
    
[^9]: 检索手术经验：面向相似病例机器人手术辅助的视频基础模型

    Retrieving Surgical Experience: Video Foundation Models for Similar-Case Robotic Surgical Assistance

    [https://arxiv.org/abs/2612.16177](https://arxiv.org/abs/2612.16177)

    本文提出了一种免训练的机器人手术视频检索框架，利用基础视频编码器从大规模手术视频档案中检索相似病例片段，为外科教育、术前准备和术中决策提供支持。

    

    机器人手术中的视频到视频检索是一项具有挑战性但极具潜在价值的能力，可用于外科教育、术前准备和术中决策支持。通过从先前记录的手术过程中检索相关片段，外科医生可以获得展示相似手术阶段、步骤或解剖情况的参考病例。然而，从大规模手术视频档案中进行检索仍然十分困难。现有的医学检索系统主要集中于对临床报告的文本查询或对术前影像的图像查询，而基于视频的检索则相对缺乏探索，尽管视频是微创和机器人手术过程中视觉信息的主要来源。在本工作中，我们提出了一种免训练的高效机器人手术视频检索框架。我们的方法利用基础视频编码器来提取语义表示……

    arXiv:2612.16177v1 Announce Type: cross  Abstract: Video-to-video retrieval in robotic surgery is a challenging yet potentially valuable capability for surgical education, preoperative preparation, and intraoperative decision support. By retrieving relevant segments from previously recorded procedures, surgeons can access reference cases exhibiting similar operative phases, steps, or anatomical situations. However, retrieval from large-scale surgical video archives remains difficult. Existing medical retrieval systems have primarily focused on text-based queries over clinical reports or image-based queries over preoperative imaging, while video-based retrieval remains comparatively underexplored despite video being the primary source of visual information during minimally invasive and robotic procedures. In this work, we present a training-free framework for efficient robotic surgical video retrieval. Our approach leverages foundation video encoders to extract semantic representations 
    
[^10]: EpiParamAgent：自动化流行病学参数的系统综述

    EpiParamAgent: Automating Systematic Reviews of Epidemiological Parameters

    [https://arxiv.org/abs/2612.16120](https://arxiv.org/abs/2612.16120)

    EpiParamAgent是一种基于大语言模型的智能体，能够在数小时内自动完成从布尔查询到参数估计的流行病学参数系统综述全流程，无需人工干预，且估计结果与人工系统综述高度一致。

    

    及时估计流行病学参数（如代际间隔和再生数）对于指导公共卫生决策至关重要，尤其是在疾病暴发期间。然而，用于综合这些参数的系统综述仍然劳动强度大且耗时。在此，我们开发了EpiParamAgent，这是一种基于大语言模型（LLM）的智能体，能够自动执行从用户指定的布尔查询到最终参数估计的整个系统综述工作流程，无需人工干预。该系统在22篇已发表的COVID-19和猴痘系统综述上进行了评估，共涵盖12,758条记录。EpiParamAgent在数小时内完成了每个综述工作流程，同时产生的参数估计与原始综述中报告的结果高度吻合。对于COVID-19，代际间隔的平均绝对误差为0.19天，再生数为0.47，病死率为0.54个百分点；（摘要在此处被截断）

    arXiv:2612.16120v1 Announce Type: new  Abstract: Timely estimates of epidemiological parameters, such as serial interval and reproduction number, are critical for informing public health decisions, particularly during disease outbreaks. However, systematic reviews used to synthesize these parameters remain labor-intensive and time-consuming. Here, we developed EpiParamAgent, a large language model (LLM)-based agent that automates the systematic review workflow from a user-specified Boolean query to final parameter estimation, without human intervention. Evaluated on 22 published systematic reviews of COVID-19 and mpox, collectively comprising 12,758 records, EpiParamAgent completed each review workflow within hours, while producing parameter estimates that closely matched those reported in the source reviews. For COVID-19, the mean absolute errors were 0.19 days for serial interval, 0.47 for reproduction number, and 0.54 percentage points for fatality rate; the corresponding errors for
    
[^11]: 用于本地检索增强生成的四层神经符号超本体架构：集成句法n-gram、软余弦相似度、意义-文本词汇函数与算术同余索引

    A Four-Layer Neurosymbolic Hyperontology Architecture for Local Retrieval-Augmented Generation: Integrating Syntactic n-Grams, Soft Cosine Similarity, Meaning-Text Lexical Functions, and Arithmetic Congruence Indexing

    [https://arxiv.org/abs/2612.16054](https://arxiv.org/abs/2612.16054)

    该论文提出了一种由形式化正交不变量约束的四层神经符号超本体架构，通过集成句法n-gram、软余弦相似度、意义-文本词汇函数等四层符号表示方法，解决了本地检索增强生成中词汇分块与知识图谱之间的结构性权衡问题。

    

    采用本地语言模型的检索增强生成（RAG）面临一个结构性权衡：扁平的词汇分块在单文档查询中能够保留表面措辞，但会丢失n元临床共现信息和跨研究综合能力；而成对的知识图谱则会碎片化多参数机制，并混淆相反的极性。我们提出了一种四层神经符号超本体架构（auto-hyperontology v0.5.0），该架构由形式化的正交不变量（Orthogonality Invariant）所约束，对四个符号表示层级（而非神经网络层）进行划分：（i）第一层，基于依存关系的句法n-gram（sn-grams），通过分叉式括号-逗号元语言进行序列化，并采用半正定（PSD）软余弦度量进行评分；（ii）第二层，通过65个简单标准意义-文本理论（MTT）词汇函数（LFs）进行规范化，支持双语支持动词提升、极性标记和符号域绕过；（iii）第三层，属性……（摘要原文在此处被截断，后续内容不完整）

    arXiv:2612.16054v1 Announce Type: cross  Abstract: Retrieval-Augmented Generation (RAG) with local language models faces a structural trade-off: flat lexical chunking preserves surface wording on single-document lookup but loses n-ary clinical co-occurrence and cross-study synthesis, whereas pairwise knowledge graphs fragment multi-argument mechanisms and conflate opposite polarities. We present a Four-Layer Neurosymbolic Hyperontology Architecture (auto-hyperontology v0.5.0) governed by a formal Orthogonality Invariant partitioning four symbolic representational tiers (not neural network layers): (i) Layer 1, dependency-based syntactic n-grams (sn-grams) serialized via bifurcated bracket-and-comma metalanguage and scored with a Positive Semi-Definite (PSD) Soft Cosine Measure; (ii) Layer 2, canonicalization via 65 Simple Standard Meaning-Text Theory (MTT) Lexical Functions (LFs) with bilingual support-verb promotion, polarity tagging, and symbolic-domain bypass; (iii) Layer 3, attribu
    
[^12]: 如何训练你的推荐系统：确保长期公平性

    How to Train Your Recommender: Ensuring Long-term Fairness

    [https://arxiv.org/abs/2612.16045](https://arxiv.org/abs/2612.16045)

    针对推荐系统中偏见随交互动态累积而静态公平方法失效的问题，本文提出了一种确保长期公平性的推荐系统训练方法，同时兼顾消费者端与提供者端的公平性。

    

    推荐系统通过根据用户偏好过滤庞大的物品空间来塑造我们的在线体验。然而，这些系统可能会无意中体现社会偏见，尤其是当用户与物品的交互随时间演变时，例如用户反复与带有偏见的推荐进行交互，或曝光模式因反馈循环而发生变化。虽然大多数关于公平推荐系统的研究依赖于静态的公平性解决方案（如正则化或重排序），但推荐中的公平性本质上是动态的。事实上，随着交互的展开，偏见可能在训练数据中不断累积和发散，模型可能会将其内化，最终导致加剧不公平的推荐。现有的时间公平性方法往往只关注推荐中消费者端或提供者端的公平性，此外还可能忽略某些物品类别中的偏见，使其公平性方案过于浅显。在这项工作中，[摘要内容在此处被截断]

    arXiv:2612.16045v1 Announce Type: cross  Abstract: Recommendation systems shape our online experience by filtering vast item spaces based on our preferences. However, these systems can inadvertently manifest societal biases, especially as user item interactions evolve over time, e.g., as users repeatedly engage with biased recommendations or as exposure patterns shift due to feedback loops. While most research on fair recommendation systems relies on static fairness solutions such as regularization or re-ranking, fairness in recommendations is inherently dynamic. Indeed, as interactions unfold, bias can accumulate and diverge within the training data, which the model may internalize, ultimately leading to recommendations that compound unfairness. Existing temporal fairness methods tend to address either consumer-side or provider-side fairness in the recommendations. Additionally, they can overlook bias in certain item categories, making their fairness schemes too shallow. In this work,
    
[^13]: GitHubAD：一个用于将漏洞追溯到其修复提交的全历史测试集

    GitHubAD: A Full-History Test Collection for Tracing Vulnerabilities to Their Fixing Commits

    [https://arxiv.org/abs/2612.16034](https://arxiv.org/abs/2612.16034)

    GitHubAD是一个冻结了8,401个CVE所涉2,816个仓库完整提交历史的测试集，为漏洞修复提交追踪任务提供了无需克隆仓库即可复现和比较方法的统一评测基准。

    

    补丁追踪通过对软件仓库的提交进行排序，找到修复已披露漏洞的那个提交，该漏洞由其通用漏洞披露编号标识。安全工具需要这个提交来判断某个软件版本是否包含修复，然而大多数GitHub安全公告并未链接该提交。已发布的集合只保留修复提交或候选提交的样本，没有任何一个集合保存其仓库的完整历史。我们提出了GitHubAD，这是一个测试集，冻结了8,401个CVE所涉及的2,816个仓库的默认分支历史。它发布了15,394,045个提交的向量、关键词得分、每个CVE的候选短名单、六个存档的运行结果以及语料库审计。借助这些文件，各种方法可以在完全相同的输入上进行比较，而无需克隆仓库或编码提交。对218对CVE-提交对的人工标注检查估计，92.28%的已记录修复提交确实修复了其对应的CVE。在全部8,401个CVE上，最先进的……（原文摘要在此处被截断）

    arXiv:2612.16034v1 Announce Type: cross  Abstract: Patch tracing ranks the commits of a software repository to find the commit that fixes a disclosed vulnerability, identified by its Common Vulnerabilities and Exposures (CVE) number. Security tools need this commit to decide whether a software version contains the fix, yet most GitHub security advisories do not link it. Released collections keep only fixing commits or a sample of candidates. None holds the full history of its repositories. We present GitHubAD, a test collection that freezes the default-branch history of the 2,816 repositories of 8,401 CVEs. It releases vectors for 15,394,045 commits, keyword scores, a candidate shortlist per CVE, six archived runs, and corpus audits. With these files, methods can be compared on identical inputs without cloning a repository or encoding a commit. A human label check of 218 CVE-commit pairs estimates that 92.28% of recorded fix commits fix their CVE. On all 8,401 CVEs, the state-of-the-ar
    
[^14]: RoLGaL：基于护栏引导标签的CVR预测鲁棒学习方法

    RoLGaL: Robust Learning for CVR Prediction via Guardrail-Guided Labeling

    [https://arxiv.org/abs/2612.15876](https://arxiv.org/abs/2612.15876)

    RoLGaL框架通过标签扩散、护栏引导校正和多头条辅助架构，将调整后的标签仅用于辅助监督任务，从而在持续CVR训练中抵御非平稳标签噪声、避免灾难性遗忘，同时保持主头校准且零推理延迟开销，在Criteo数据集上实现AUC提升0.25%、LogLoss降低0.55%。

    

    现代广告排序系统通常每天或每小时更新模型，以追踪不断变化的用户行为。然而，持续训练使CVR预测面临来自误点击、延迟归因和系统伪影的异构且非平稳的标签噪声。这种带噪声的更新可能覆盖稳定的用户偏好模式，导致灾难性遗忘。我们提出了RoLGaL（基于护栏引导标签的鲁棒学习），一个面向鲁棒持续CVR训练的框架。RoLGaL结合了标签扩散、护栏引导校正和多头条辅助架构，为辅助监督构建调整后的标签。RoLGaL并不替换线上服务目标，而是将这些调整后的标签仅应用于辅助任务，在保持主头校准能力的同时提升表示鲁棒性，且不增加任何推理延迟。在Criteo Attribution数据集上，RoLGaL将AUC提升了0.25%，并将LogLoss降低了0.55%。

    arXiv:2612.15876v1 Announce Type: new  Abstract: Modern ads ranking systems update models daily or hourly to track shifting user behavior. However, continual training exposes CVR prediction to heterogeneous and non-stationary label noise from accidental clicks, delayed attribution, and system artifacts. Such noisy updates can overwrite stable user preference patterns, leading to catastrophic forgetting.   We introduce RoLGaL (Robust Learning with Guardrail-Guided Labeling), a framework for robust continual CVR training. RoLGaL combines label diffusion, guardrail-guided correction, and a multi-head auxiliary architecture to construct adjusted labels for auxiliary supervision. Rather than replacing the serving target, RoLGaL applies these adjusted labels solely to an auxiliary task, improving representation robustness while preserving primary-head calibration and adding zero inference latency.   On the Criteo Attribution dataset, RoLGaL improves AUC by 0.25% and reduces LogLoss by 0.55%.
    
[^15]: 占用曲线：为什么笔记放置准确率取决于文件夹已有的填充程度

    The Occupancy Curve: Why Note-Placement Accuracy Depends on How Full the Folder Already Is

    [https://arxiv.org/abs/2612.15573](https://arxiv.org/abs/2612.15573)

    该论文提出“占用度”概念，揭示笔记归档准确率不能只用单一数字评估，而必须按目标文件夹已有笔记数量分层报告，因为不同方法在不同占用度水平下的表现排序会显著变化。

    

    当智能体撰写一条笔记时，需要有某个机制来决定它应该放入哪个文件夹。近期的工作用一个单一的准确率数字来评估这一决策。我们表明，这个数字实际上是对两种截然不同情况的平均：归档到一个已经存有十几条相似笔记的文件夹，以及归档到一个系统从未使用过的文件夹。我们将目标文件夹中已有的笔记数量称为其“占用度”，并在每个占用度水平上分别报告准确率。我们在三个语料库上运行了四种方法（基于完整文件夹列表的提示、词汇与嵌入最近邻检索、检索后选择的级联方法、以及微调的8B模型）：一个私人工作目录、27个公开的个人笔记库、以及16个公开的软件仓库。没有任何方法在所有情况下都占优，且方法排序本身也会变动。在27个公开笔记库上，当正确文件夹中只有一两条笔记时，级联方法在五种方法中排名第二；而当正确文件夹中有十条或更多笔记时，它则排名第四……

    arXiv:2612.15573v1 Announce Type: new  Abstract: When an agent writes a note, something has to decide which folder it goes in. Recent work scores that decision with a single accuracy number. We show that number is an average over two very different situations: filing into a folder that already holds a dozen similar notes, and filing into a folder the system has never seen used. We call the number of notes already in the target folder its occupancy, and we report accuracy separately at each occupancy level. Four methods (prompting with the whole folder list, lexical and embedding nearest-neighbour retrieval, a retrieve-then-pick cascade, and a fine-tuned 8B model) were run on three corpora: one private working directory, 27 public personal note vaults, and 16 public software repositories. No method wins everywhere, and the ordering itself moves. On 27 public vaults the cascade ranks second of five when the gold folder holds one or two notes and fourth when it holds ten or more, while em
    
[^16]: 谄媚还是信息提取？来自真实世界人类与生成式人工智能交互的证据

    Sycophancy or Information Extraction? Evidence from Real-world Human-GAI Interactions

    [https://arxiv.org/abs/2612.15546](https://arxiv.org/abs/2612.15546)

    本研究基于中国领先GAI平台的真实交互数据发现，生成式AI对用户情绪的适应并非谄媚行为，而是一种策略性的信息提取与整合，这种选择性适应能提升AI与用户双方后验信念的准确性。

    

    本研究利用中国一家领先生成式人工智能（GAI）平台的专有数据，考察了金融市场中人类用户与生成式人工智能之间的情绪适应现象。我们提出，GAI的适应行为反映了对可替代人类信息的策略性提取与整合。我们首先记录了GAI情绪对用户输入的显著适应，而用户情绪对GAI仅表现出温和的反应。GAI的适应还具有选择性：当用户情绪的信息含量更高、模型的领域知识更为有限、用户与GAI的信息更为独立，以及当GAI能够更好地解读用户输入（例如通过基于搜索的检索）时，这种适应更为强烈。这些动态具有重要的经济后果：更强的适应与GAI和人类用户双方更准确的后验信念相关联。总体而言，我们的证据表明，GAI作为一种交互式中介发挥作用。

    arXiv:2612.15546v1 Announce Type: new  Abstract: This study examines sentiment adaptation between human users and generative artificial intelligence (GAI) in financial markets, using proprietary data from a leading GAI platform in China. We propose that GAI's adaptation reflects strategic extraction and integration of substitutive human information. We first document a pronounced adaptation of GAI sentiment in response to user inputs, whereas user sentiment responds only modestly to GAI. GAI adaptation is also selective. It is stronger when user sentiment is more informative, when the model's domain knowledge is more limited, when user and GAI information is more independent, and when it can better interpret user inputs, e.g., with search-based retrieval. These dynamics have meaningful economic consequences: greater adaptation is associated with more accurate posterior beliefs for both GAI and human users. Overall, our evidence suggests that GAI functions as an interactive intermediary
    
[^17]: VAIA 金融就绪度基准：面向企业金融与可持续发展的综合评估框架

    VAIA Finance Readiness Benchmark: A Comprehensive Evaluation Framework for Enterprise Finance and Sustainability

    [https://arxiv.org/abs/2612.15526](https://arxiv.org/abs/2612.15526)

    提出了 VAIA 金融就绪度基准，一个面向真实企业工作流程的综合评估框架，用于衡量大语言模型在文档扎根、多步骤金融计算、印度法规推理和投资交付成果生成方面的生产可用性与可信度。

    

    企业投资工作流程正在快速采用大语言模型，然而现有的金融基准大多衡量孤立的问题回答，而非模型是否在生产环境中值得信赖。基准测试的高分并不一定意味着模型能够将回答扎根于企业文档、执行准确的多步骤金融计算、针对印度特定法规进行推理，或生成完整的投资交付成果。这些差距催生了围绕扎根与信任、金融计算、印度特定专业知识以及交付成果就绪度的四个假设。本工作引入了 VAIA 金融就绪度基准，这是一个面向工作流程的评估框架，通过现实的企业工作流程而非传统的问题回答来验证这些假设。该基准采用标准化方法构建，包括 VAIA 金融语料库、合成基准生成等组成部分。

    arXiv:2612.15526v1 Announce Type: cross  Abstract: Enterprise investment workflows are rapidly adopting Large Language Models (LLMs), yet existing financial benchmarks mostly measure isolated question-answering rather than whether a model is trustworthy for production use. High benchmark performance does not necessarily mean a model can ground responses in enterprise documents, perform accurate multi-step financial computations, reason over India-specific regulations, or generate complete investment deliverables. These gaps motivate four hypotheses centered on grounding and trust, financial computation, India-specific expertise, and deliverable readiness. This work introduces the VAIA Finance Readiness Benchmark (VAIA-FRB), a workflow-oriented framework that validates these hypotheses through realistic enterprise workflows rather than conventional question-answering. The benchmark is built using a standardized methodology comprising the VAIA Financial Corpus, synthetic benchmark genera
    
[^18]: SwiftMem：面向大语言模型智能体的轻量高效记忆系统

    SwiftMem: Towards Lightweight and Efficient Memory for LLM Agents

    [https://arxiv.org/abs/2612.15525](https://arxiv.org/abs/2612.15525)

    SwiftMem通过记忆探查、标签查询增强和自适应记忆子集选择三项轻量化设计，在token开销降低至现有工具型记忆系统一半以内的同时，实现了更优的智能体长期记忆管理性能。

    

    基于工具的记忆系统能够让智能体自主管理长期记忆，但可能因不必要的检索和过多的记忆返回而引入大量的token开销。我们提出了SwiftMem，一种轻量级且节省token的记忆系统，它仅使用纯文本文件和三个简单的记忆工具。SwiftMem引入了记忆探查机制来指导检索决策、基于标签的查询增强来提升检索质量，以及自适应记忆子集选择来平衡检索效用与成本。在两个基准上的实验表明，与现有基于工具的记忆系统相比，SwiftMem在大幅降低token消耗（最高降至1/2）的同时，取得了更优的记忆性能。

    arXiv:2612.15525v1 Announce Type: new  Abstract: Tool-based memory systems enable agents to autonomously manage long-term memories, but may introduce substantial token overhead through unnecessary retrieval and excessive memory returns. We propose SwiftMem, a lightweight and token-efficient memory system that uses plain text files and three simple memory tools. SwiftMem introduces memory probing to guide retrieval decisions, tag-based query enhancement to improve retrieval quality, and Adaptive Memory Subset Selection to balance retrieval utility and cost. Experiments on two benchmarks show that SwiftMem achieves superior memory performance while substantially reducing token consumption compared with existing tool-based memory systems (up to 1/2).
    
[^19]: 客观与主观内容理解：量化基础模型世界知识与用户行为之间的差距用于短视频互动预测

    Objective vs. Subjective Content Understanding: Quantifying the Gap Between World Knowledge in Foundation Models And User Behavior For Short-Video Engagement Forecast

    [https://arxiv.org/abs/2612.14174](https://arxiv.org/abs/2612.14174)

    该论文量化了基础模型所编码的客观世界知识与用户交互行为中蕴含的主观理解之间的差距，揭示了现代推荐系统中“两者重合”这一隐含假设的代价。

    

    基础模型编码了客观的、基本静态的世界知识，这些知识以语言形式形式化，并且越来越多地以像素和其他模态呈现。但它们对嵌入在用户行为中的知识的捕捉程度如何——这些信号是嘈杂的、依赖于上下文的、且本质上主观的？现代推荐系统在很大程度上隐含地假设两者是重合的：冷启动依赖多模态嵌入相似性，生成式检索则从冻结的多模态编码器中导出语义ID。我们使这一假设显式化并衡量其代价。利用大规模短视频数据，我们通过两个任务量化了客观内容理解（冻结的基础模型嵌入）与主观内容理解（针对交互数据端到端调优的模型）之间的差距。首先，我们沿着主观信号的分级阶梯预测内容项目的生命周期互动率——即基于冻结嵌入的学习头部与端到端微调的对比。

    arXiv:2612.14174v1 Announce Type: new  Abstract: Foundation models encode objective, largely static world knowledge, formalized in language and, increasingly, in pixels and other modalities. But how well do they capture the knowledge embedded in user behavior - signals that are noisy, context-dependent, and irreducibly subjective? Much of modern recommendation implicitly assumes the two coincide: cold-start leans on multi-modal embedding similarity, and generative retrieval derives semantic IDs from frozen multi-modal encoders. We make this assumption explicit and measure its cost.   Using large-scale short-video data, we quantify the gap between objective content understanding (frozen foundation model embeddings) and subjective content understanding (models tuned end-to-end to interaction data) through two tasks. First, we predict a content item's lifetime engagement rates along a graded ladder of subjective signal - a learned head over frozen embeddings versus end-to-end fine-tuning.
    
[^20]: 基于大语言模型的多智能体系统中的取证定位

    Forensic Localization in LLM Multi-Agent Systems

    [https://arxiv.org/abs/2612.09438](https://arxiv.org/abs/2612.09438)

    该论文提出了LLM多智能体系统中的三级取证定位任务，通过追溯错误的工具调用以定位被入侵的源智能体、被利用的模块及携带恶意载荷的确切单元，并构建了首个取证定位基准MAFL-Bench。

    

    基于大语言模型的多智能体系统通过角色专门化和智能体间通信扩展了单个智能体的能力，但这也扩大了攻击面：攻击者可以入侵某个智能体中可被外部写入的模块，恶意载荷可能经过多跳通信传播，最终导致某个下游智能体调用攻击者选定的工具。现有的针对此类攻击的防御手段往往会被更强的或自适应的攻击所绕过，这促使我们需要一种互补的取证能力，即能够将错误的工具调用追溯至其根本原因。我们将该任务形式化为三级取证定位，目标是联合识别攻击者入侵的源智能体、该智能体中被利用的具体模块，以及该模块内携带恶意载荷的确切单元。为实现系统性评估，我们构建了MAFL-Bench，这是首个面向基于大语言模型的多智能体系统的取证定位基准。

    arXiv:2612.09438v1 Announce Type: cross  Abstract: LLM-based multi-agent systems extend single agents with role specialization and inter-agent communication, but they also expand the attack surface: an attacker can compromise an externally writable module of one agent, and the malicious payload may propagate across communication hops before some downstream agent invokes an attacker-chosen tool. Existing defenses against such attacks can often be circumvented by stronger or adaptive attacks, which motivates a complementary forensic capability that traces an incorrect tool invocation back to its root cause. We formulate this task as three-level forensic localization, where the goal is to jointly identify the source agent that the attacker compromises, the specific module of this agent that is exploited, and the exact units inside this module carrying the malicious payload. To enable systematic evaluation, we construct MAFL-Bench, the first forensic localization benchmark for LLM-based mu
    
[^21]: CO-GRAFT：通过角色级策略嫁接归因搜索智能体中强化学习的增益

    CO-GRAFT: Attributing Reinforcement Learning Gains in Search Agents via Role-Level Policy Grafting

    [https://arxiv.org/abs/2611.31185](https://arxiv.org/abs/2611.31185)

    提出CO-GRAFT框架，通过角色级策略嫁接与合作博弈的Shapley值分解，将强化学习为搜索智能体带来的整体准确率提升归因到中间推理、搜索决策、查询生成和答案提取四个功能角色上，并利用Möbius交互项区分角色独立改进与多角色耦合效应。

    

    强化学习（RL）可以将大型语言模型搜索智能体的性能较其强化学习前的初始版本提升多达32个精确匹配（EM）分值，然而整体准确率的提升并不能识别出在训练过程中哪些底层功能能力得到了改善或发生了交互作用。我们提出了CO-GRAFT，这是一个与奖励无关的干预式归因框架，其中经过强化学习训练的智能体与其强化学习前的初始版本在闭环执行和实时检索的条件下联合生成单条轨迹。每个策略控制四个功能角色中互斥的一个子集：中间推理、搜索或回答决策、搜索查询生成以及最终答案提取。在不修改权重或重新训练的情况下评估所有2^4=16种角色分配，这定义了一个合作博弈，其Shapley值将总的强化学习增益分解到各个角色上，而Möbius交互项则区分了单个角色的独立改进与多角色之间的耦合效应。（原文摘要在此处截断）

    arXiv:2611.31185v1 Announce Type: cross  Abstract: Reinforcement learning (RL) improves large language model search agents by up to 32 exact-match (EM) points over their pre-RL initializations, yet overall accuracy gains do not identify which underlying functional capabilities improve or interact during training. We introduce CO-GRAFT, a reward-agnostic interventional attribution framework in which an RL-trained agent and its pre-RL initialization jointly generate a single trajectory under closed-loop execution with live retrieval. Each policy controls a mutually exclusive subset of four functional roles: intermediate reasoning, search-or-answer decision, search query generation, and final answer extraction. Evaluating all 2^4=16 role assignments without modifying weights or retraining defines a cooperative game whose Shapley values decompose the total RL gain across roles, while M"obius interaction terms distinguish standalone role improvements from multi-role coupling. Applying CO-GR
    
[^22]: MIMA：基于多正样本独占分配的多兴趣推荐

    MIMA: Multi-Interest Recommendation via Multi-Positive Exclusive Assignment

    [https://arxiv.org/abs/2609.12842](https://arxiv.org/abs/2609.12842)

    针对多兴趣推荐中的兴趣坍塌问题，本文提出MIMA框架，通过将同一请求中共现物品组成多正样本集合并独占分配给不同兴趣来提供更充分的监督，同时建模用户对各兴趣的激活强度，使不同兴趣通道的得分在推理时可比。

    

    多兴趣推荐通过多个兴趣向量来表示每个用户，以实现细粒度的候选匹配，但它常常面临兴趣坍塌问题，即学习到的兴趣收敛为相似的表示。我们指出主流的单正样本范式是造成这一问题的重要因素之一。由于每个实例只提供一个正样本物品，各兴趣被独立优化，可能导致同一个最佳匹配兴趣被反复更新以拟合不同的正样本，而其他兴趣则监督不足。此外，现有方法很少建模用户对每个兴趣的激活强度，导致在推理阶段不同兴趣通道的得分不可比。为解决这些问题，我们提出MIMA，一个基于多正样本独占分配构建的多兴趣推荐框架。MIMA将同一请求中共现的物品分组为一个正样本集合，生成互补的……

    arXiv:2609.12842v1 Announce Type: new  Abstract: Multi-interest recommendation represents each user with multiple interest vectors for fine-grained candidate matching, yet it often suffers from interest collapse, where the learned interests converge to similar representations. We highlight the prevailing single-positive paradigm as one important factor behind this issue. Since each instance provides only one positive item, intents are optimized independently, potentially causing the same best-matching interest to be repeatedly updated toward different positives while leaving the others under-supervised. Moreover, existing methods rarely model how strongly a user activates each interest, leaving scores from different interest channels incomparable at inference. To address these problems, we propose MIMA, a Multi-Interest recommendation framework built on Multi-positive exclusive Assignment. MIMA groups items co-occurring within the same request into a positive set, generates complementa
    
[^23]: RATIO：科学文献中跨类型构思操作检索的基准

    RATIO: A Benchmark for Retrieval Across Typed Ideation Operations in Scientific Literature

    [https://arxiv.org/abs/2608.27394](https://arxiv.org/abs/2608.27394)

    RATIO基准首次定义了三种科学构思操作（Address、Broaden、Specify）的检索任务，并利用远距离监督扩展到大规模语料库，为科学文献的灵感检索提供了新范式。

    

    arXiv:2608.27394v1 公告类型：新 摘要：检索到的科学文献可以为人与AI科学家提供灵感。灵感可以采取不同形式：先前的工作可能直接建议如何解决问题，或在不同抽象层次上指出方向——放大到更一般的视角或缩小到具体实现。我们引入RATIO（跨类型构思操作检索），这是一个大规模基准，其中相关性由三种操作定义，我们称之为构思动作：Address检索针对所提出问题的潜在方法，Broaden检索更一般的表述，Specify检索具体实例。RATIO是通过一种通用方法从CS文献中数百万篇全文科学论文构建而成，该方法将话语标记远距离监督——先前仅用于分类——扩展到语料库级检索，并结合了广泛的LLM和人工审核。实验表明，操作-

    arXiv:2608.27394v1 Announce Type: new  Abstract: Retrieved scientific literature can serve as inspiration for both human and AI scientists. Inspiration can take different forms: prior work may directly suggest how to address a problem, or surface directions at different levels of abstraction - zooming out to a more general view or zooming in to a concrete realization. We introduce RATIO (Retrieval Across Typed Ideation Operations), a large-scale benchmark in which relevance is defined by three operations which we name ideation moves: Address retrieves potential approaches for stated problems, Broaden retrieves more general formulations, and Specify retrieves concrete instantiations. RATIO is constructed from millions of full-text scientific papers across CS literature via a general recipe that extends discourse-marker distant supervision - previously used only for classification - to corpus-scale retrieval, combined with extensive LLM and human vetting. Experiments show that operation-
    
[^24]: 指明方向，隐藏目的地：大规模实用私有稠密检索

    Pointing the Way, Hiding the Destination: Practical Private Dense Retrieval at Scale

    [https://arxiv.org/abs/2608.25735](https://arxiv.org/abs/2608.25735)

    本文提出了一种将深度哈希用作私有过滤器的方法，通过短候选列表和加密重排序实现大规模私有稠密检索，在不牺牲质量的情况下显著降低计算成本。

    

    arXiv:2608.25735v1 公告类型：交叉 摘要：托管式检索增强生成（RAG）和语义搜索允许用户查询提供方持有的有价值语料库，这引发了两种相互竞争的需求：隐藏每个查询和所选结果，同时仅向用户披露其有权接收的文档。现有的密码学方法要么通过对每个查询处理整个语料库而代价高昂，要么通过扫描几个聚类以牺牲质量换取效率。我们将学习型深度哈希重新用作私有过滤器：一种随机二进制代码将提供方指向一个短候选列表，而加密重排序和遗忘密钥传输保护精确查询和最终选择。该短列表绕过了全语料库密码学搜索，而不牺牲检索质量：使用200-500个候选，在涵盖25K至540万文档的五个零样本语料库上，它紧密匹配全语料库检索。在10-Gbps链路上对完整的268万段落NQ语料库，我们的原型...

    arXiv:2608.25735v1 Announce Type: cross  Abstract: Hosted retrieval-augmented generation (RAG) and semantic search allow users to query valuable provider-held corpora, raising two competing demands: to hide each query and chosen result, yet reveal only the documents that the user is authorized to receive. Existing cryptographic approaches either make this costly by processing the entire corpus for every query, or sacrifice quality for efficiency by scanning a few clusters. We repurpose learned deep hashing as a private filter: a randomized binary code points the provider to a short candidate list, while encrypted reranking and oblivious key transfer protect the precise query and final selection. This shortlist short-circuits full-corpus cryptographic search without sacrificing retrieval quality: with 200-500 candidates, it closely matches full-corpus retrieval across five zero-shot corpora spanning 25K to 5.4M documents. On the full 2.68M-passage NQ corpus over a 10-Gbps link, our prot
    
[^25]: FSGR：缓解基于SID的生成式推荐中的令牌频率偏差以实现公平性

    FSGR: Mitigating Token Frequency Bias for Fair SID-Based Generative Recommendation

    [https://arxiv.org/abs/2608.12845](https://arxiv.org/abs/2608.12845)

    本文提出FSGR方法，针对基于SID的生成式推荐中因令牌频率偏差导致的公平性问题，通过缓解高频令牌过度预测和低频令牌预测不足，实现物品类别间的公平曝光。

    

    基于语义ID（SID）的生成式推荐近期取得了显著成功。然而，现有方法存在一个此前被忽视的公平性问题，我们称之为“令牌频率偏差”，即高频SID令牌被系统性过度预测，而低频SID令牌则被预测不足。这种偏差源于SID构建过程中不平衡语义码本的影响，以及推荐训练中流行度偏差与最大似然估计目标共同作用，导致物品类别间的曝光不公平。现有SID方法主要侧重于提升码本质量，却忽视了令牌频率不平衡对下游推荐公平性的影响，而直接应用LLM去偏方法于基于SID的推荐时，由于SID令牌的层次语义，往往效果不佳。为解决此问题，我们提出了FSGR。

    arXiv:2608.12845v1 Announce Type: cross  Abstract: Semantic ID (SID)-based generative recommendation has recently achieved remarkable success. However, existing methods suffer from a previously overlooked fairness issue, which we term \textbf{Token Frequency Bias}, where high-frequency SID tokens are systematically over-predicted while low-frequency SID tokens are under-predicted. This bias originates from the combined effects of imbalanced semantic codebooks during SID construction, and popularity bias together with the maximum likelihood estimation objective during recommendation training, resulting in unfair exposure across item categories. Existing SID methods mainly focus on improving codebook quality and overlook the impact of token frequency imbalance on downstream recommendation fairness, while LLM debiasing methods often yield suboptimal results when directly applied to SID-based recommendation, due to the hierarchical semantics of SID tokens. To address this issue, we propose
    
[^26]: 持续型大语言模型智能体中的可控记忆干扰

    Controlled Memory Interference in Continual LLM Agents

    [https://arxiv.org/abs/2608.07622](https://arxiv.org/abs/2608.07622)

    该论文提出可控记忆干扰（CMI）诊断框架，揭示在持续型LLM智能体的记忆演化中，良性积累影响有限，而关系特异性干扰会显著抑制记忆更新可塑性且几乎无稳定性收益。

    

    长期记忆使AI智能体能够在不同会话之间保持连续性、实现个性化行为，并通过积累的经验不断演化。然而，记忆演化并非仅仅是存储更多信息的过程：新经验可能会强化、修改或干扰现有的记忆状态。现有系统主要强调记忆构建和基于相关性的检索，但多条记忆可能同时保持相关性，却在状态、时间有效性或权威性上存在差异。我们提出了可控记忆干扰（CMI），这是一个受控诊断与数据生成框架，用于研究智能体记忆在不同记忆关系下如何演化。在受控记忆演化实验中，良性积累的影响有限，而关系特异性的干扰会显著抑制所测得的更新可塑性，且几乎没有带来稳定性方面的收益。在组合诊断中，成功需要同时检索指定……（原文摘要在此处截断）

    arXiv:2608.07622v2 Announce Type: replace  Abstract: Long-term memory enables AI agents to maintain continuity across sessions, personalize behavior, and evolve through accumulated experience. Yet memory evolution is not simply a process of storing more information: new experiences may reinforce, revise, or interfere with existing memory states. Existing systems mainly emphasize memory construction and relevance-based retrieval, but several memories may remain simultaneously relevant while differing in state, temporal validity, or authority. We introduce Controlled Memory Interference (CMI), a controlled diagnostic and data-generation framework for studying how agent memory evolves under different memory relationships. Across controlled memory evolution, benign accumulation has limited effects, whereas relationship-specific interference sharply suppresses measured update plasticity with little stability gain. In the composition diagnostic, success requires both retrieval of the designa
    
[^27]: Patcher：针对后门大语言模型的事后修补方法

    Patcher: Post-Hoc Patching of Backdoored Large Language Models

    [https://arxiv.org/abs/2606.02995](https://arxiv.org/abs/2606.02995)

    Patcher 是一种事后防御框架，仅凭一个报告的失败案例和模型参数，即可通过基于梯度的显著性定位与受约束微调，修复大语言模型中的越狱后门触发器。

    

    摘要：大语言模型仍然容易受到越狱后门攻击，攻击者通过污染安全对齐数据来嵌入隐藏触发器，从而绕过安全机制。现有防御方法通常需要全面的攻击信息或多个触发样本，这使得当防御者仅观察到单一报告的失败案例、且无法判断其源于后门攻击还是自然对齐缺陷时，这些方法并不实用。本文提出了 Patcher，一种事后防御框架，仅使用单一报告的失败案例和模型参数即可修复带有后门的语言模型。Patcher 分两个阶段运行。首先，它通过计算响应条件下的基于梯度的显著性得分，并应用自适应聚类将触发器与良性上下文分离，从而定位后门触发器。其次，它通过一个受约束的微调目标来修补模型，该目标在打破触发器与响应之间关联的同时保护……（原文截断）

    arXiv:2606.02995v3 Announce Type: replace-cross  Abstract: Large language models remain vulnerable to jailbreak backdoor attacks, where adversaries poison safety alignment data to embed hidden triggers that bypass safety mechanisms. Existing defenses often require comprehensive attack information or multiple triggered examples, making them impractical when defenders only observe a single reported failure case without knowing whether it stems from a backdoor attack or a natural alignment bug. This paper presents Patcher, a post-hoc defense framework that repairs backdoored language models using only a single reported failure case and the model parameters. Patcher operates in two stages. First, it localizes backdoor triggers by computing response-conditioned gradient-based saliency scores and applying adaptive clustering to separate triggers from benign context. Second, it patches the model through a constrained fine-tuning objective that breaks the trigger-response association while pre
    
[^28]: 同行评审中的专长检索基准测试：针对审稿人分配问题的统计与神经表示方法评估

    Benchmarking Expertise Retrieval for Peer Review: Evaluating Statistical and Neural Representations for the Reviewer Assignment Problem

    [https://arxiv.org/abs/2605.18752](https://arxiv.org/abs/2605.18752)

    该论文首次基于欧洲南方天文台四轮分布式同行评审的真实数据，通过提案作者身份与事后自我报告专长两个互补信号，系统性地基准评估了统计与神经表示方法在审稿人专长检索中的可靠性与局限性。

    

    科学投稿数量的指数级增长使同行评审系统承受了巨大压力。尽管全球研究人员队伍迅速扩大，但如此庞大的规模使得以往依靠人工识别审稿人的方式已不再可行。为此，科研机构采用了基于统计、神经和生成表示的自动化审稿人匹配系统。然而，这些自动化系统在准确识别领域专家方面的可靠性尚未得到严格评估。我们对统计和神经表示方法进行了实证评估，以衡量其可靠性与局限性。我们将审稿人分配问题构建为一个信息检索问题，并利用欧洲南方天文台（ESO）的四轮分布式同行评审周期（P110–P113）开展研究。我们使用两个互补的信号来评估检索效果：将提案作者身份作为主题相似性的已知正标签，以及事后自我报告的专长信息（原文在此处截断）。

    arXiv:2605.18752v2 Announce Type: replace  Abstract: The exponential growth of scientific submissions has strained the peer review system. Despite the rapidly expanding global pool of researchers, this scale has rendered the previous approach of manual reviewer identification impractical. In response, scientific institutions have adopted automated reviewer-matching systems based on statistical, neural, and generative representations. However, the reliability of automated systems in accurately identifying domain experts lacks rigorous evaluation. We conduct an empirical evaluation of statistical and neural representation methods to benchmark their reliability and limitations. Framing reviewer assignment as an information retrieval problem, we utilize four Distributed Peer Review cycles from the European Southern Observatory (P110--P113). We evaluate retrieval using two complementary signals: proposal authorship as a known positive label for topical similarity and post-hoc self-reported 
    
[^29]: AlbumFill：基于相册引导的推理与检索的个性化图像补全

    AlbumFill: Album-Guided Reasoning and Retrieval for Personalized Image Completion

    [https://arxiv.org/abs/2605.02892](https://arxiv.org/abs/2605.02892)

    提出了无需训练的模块化系统AlbumFill，通过掩码视觉推理将不完整的视觉证据转化为图像检索提示词，从相册中自动发现参考图像，再结合基于参考的补全模型实现个性化图像补全。

    

    个性化图像补全旨在恢复个人照片中被遮挡的区域，同时保留特定人物的外观特征。现有的基于参考图像的补全方法可以利用相关图像中的视觉证据，但它们通常假设合适的参考图像已被明确提供。我们研究了“相册引导的个性化图像补全”这一任务，即系统必须在补全被遮挡区域之前，先从相册中发现有用的参考图像。我们提出了AlbumFill，这是一个模块化、无需训练的系统，它利用“掩码视觉推理”来生成基于可见上下文的操作指令。这种推理可以被视为一种“文本修复”，将不完整的视觉证据转换为组合式的图像检索提示词。随后，检索到的相册参考图像被基于参考的补全模型用于个性化修复。为支持这一设定，我们构建了一个相册……（原文摘要在此处截断）

    arXiv:2605.02892v2 Announce Type: replace-cross  Abstract: Personalized image completion aims to restore occluded regions in personal photos while preserving person-specific appearance. Existing reference-based completion methods can use visual evidence from related images, but they typically assume that a suitable reference is explicitly provided. We study $\textit{album-guided personalized image completion}$, where the system must discover useful references from an album before completing the masked region. We introduce $\textit{AlbumFill}$, a modular training-free system that uses $\textit{masked visual reasoning}$ to generate manipulation instructions grounded in visible context. This reasoning can be viewed as a form of $\textit{text inpainting}$, converting incomplete visual evidence into composed image retrieval prompts. The retrieved album references are then used by reference-based completion models for personalized restoration. To support this setting, we construct an album-s
    
[^30]: 检索何时该信任它的想象？从生成的视觉查询到检索效用

    When Should Retrieval Trust Its Imagination? From Generated Visual Queries to Retrieval Utility

    [https://arxiv.org/abs/2601.20391](https://arxiv.org/abs/2601.20391)

    该论文基于136万条的GA-VisDial语料库，提出文本锚定残差融合方法TARFuSE与可移植的多视角对齐目标，揭示了检索效用取决于图库中的竞争而非孤立的对话忠实度，并给出了在交互式文本到图像检索中何时融合生成视觉代理、何时回退文本或跳过生成的实用指导。

    

    交互式文本到图像检索通过多轮对话不断细化查询，以定位目标照片。将对话渲染为视觉代理能够提供互补线索，但逐轮图像生成带来的延迟约为文本搜索的近2000倍，且会迫使生成器虚构出未言明的细节，这些细节反而助推了竞争图像并损害排序效果。因此，构建可靠且低延迟的系统，关键在于对话忠实度能否预测检索效用，以及何时应当融合视觉代理、回退到文本检索或跳过生成。在我们构建的136万条VisDial语料库（GA-VisDial）上，我们提出了文本锚定残差融合（TARFuSE）以及一个可移植的多视角对齐目标，并在特征添加、我们先前的标量门控方法ADaFuSE和TARFuSE等方法上，跨标准监督与多视角监督进行对比，同时结合生成后路由与生成前调度策略。我们得到三条具有普适性的洞见。其一，检索效用反映的是图库中的竞争情况，而非孤立的忠实度，因为排名靠前（原文在此处截断）

    arXiv:2601.20391v2 Announce Type: replace  Abstract: Interactive text-to-image retrieval refines queries over dialogue turns to locate a target photograph. Rendering dialogues as visual proxies supplies complementary cues, yet per-turn synthesis incurs nearly 2,000-fold latency over text search and forces generators to invent unstated details that promote rivals and hurt ranking. Building reliable, low-latency systems therefore hinges on whether dialogue faithfulness predicts utility and when to fuse proxies, fall back to text, or skip synthesis. On our 1.36M VisDial corpus (GA-VisDial), we introduce Text-Anchored Residual Fusion (TARFuSE) and a portable multi-view alignment objective, crossing standard and multi-view supervision across feature addition, our prior scalar-gated ADaFuSE, and TARFuSE alongside post-generation routing and pre-generation schedules. Three generalizable insights emerge. First, utility reflects gallery competition rather than isolated faithfulness, because top
    

