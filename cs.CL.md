# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Is Holm Correction the New "Delve"? Tracing AI Influence on Research Design in ICLR Submissions](https://arxiv.org/abs/2612.37726) | 通过分析 2017–2027 年 10 万篇 ICLR 投稿，研究发现 2027 年 30% 激增的研究工具无法追溯到推广它们的近期论文，表明 LLM 已在实质性影响人类研究者的研究设计选择。 |
| [^2] | [Certainly Rational? What LLM Uncertainty Quantification Can Reveal in Strategic Games](https://arxiv.org/abs/2612.37656) | 该研究首次系统评估了多种LLM不确定性量化方法在策略博弈中的表现，发现自洽性能有效预测LLM的最佳响应和纳什均衡达成情况（平均AUROC达0.89），且预测能力随重复博弈轮次提升，但在共同价值拍卖中存在失效风险。 |
| [^3] | [PurpAgent: Integrating Security Reasoning into Coding Agents](https://arxiv.org/abs/2612.37651) | PurpAgent 是首个将安全推理无缝集成到编码智能体中的脚手架框架，其通过将仓库证据转化为明确的安全义务来指导验证与修复，并借助相互监督微调使单一模型同时具备编码与安全审查两种角色，显著提升了功能与安全的联合通过率。 |
| [^4] | [Do LLM Debaters Mention the Votes That Change Their Answers?](https://arxiv.org/abs/2612.37633) | 研究发现，当大语言模型辩论者因同伴投票信息而改变答案时，其解释中极少提及这些投票——实际依赖该信息的决策比例远高于解释中承认该信息的比例，暴露了大语言模型自我报告对同伴信息影响的隐瞒。 |
| [^5] | [Quality- and Difficulty-Aware Data Selection for Multilingual Extraction](https://arxiv.org/abs/2612.37620) | 该论文提出联合考虑数据质量与样本难度的翻译数据选择方法，并针对多语言抽取任务中翻译后标签可能失效的问题，采用LLM-as-a-judge评估标签迁移准确率来识别翻译噪声。 |
| [^6] | [Simulating Democratic Deliberation: Representing Pluralistic Preferences through Electoral Systems in Multi-Agent LLMs](https://arxiv.org/abs/2612.37618) | 提出 VoteSim 框架，通过让个性化选民 LLM 智能体在多种选举制度下对社会政策进行审议与投票，实证发现比例代表制最能实现多智能体大语言模型的多元对齐。 |
| [^7] | [Evidence Grounding Without the Global Caution Shortcut](https://arxiv.org/abs/2612.37616) | 提出WITNESS方法，通过分解step-0似然并以反事实和跨问题池化替代逐点门控，消除交叉熵训练中的全局谨慎捷径，在不增加内存开销的前提下大幅减少模型对可回答问题的错误拒答，同时显著提升低误报率下的证据缺失识别召回率。 |
| [^8] | [AttuneKV: Receiver-Aware KV-Cache Handoff for Efficient Multi-Agent Inference](https://arxiv.org/abs/2612.37607) | AttuneKV是首个面向接收方的KV缓存传递方法，利用逐层注意力机制决定重计算位置并依据注意力输出变化筛选保留条目，使多智能体推理中的首token延迟和内存占用均低于稠密预填充。 |
| [^9] | [AlienLab: Discovering Counterfactual Scientific Laws through Visually Grounded Experimentation](https://arxiv.org/abs/2612.37602) | AlienLab 是一个包含 348 个光线追踪 3D 实验室的基准，要求 AI 智能体通过自主操作仪器并观察图像来发现被替换的“外星”科学定律，且假设必须既能预测保留测试又获得自身实验支持才能算作真正的科学发现。 |
| [^10] | [Possible or Permitted? How Stated Rules Shape What Language Models Count as Possible](https://arxiv.org/abs/2612.37566) | 语言模型在默认情况下会把“被禁止”混同于“不可能”：即使行动在物理上完全可行，明确的禁令也会使模型否认其可能性。 |
| [^11] | [When Do System One Models Pay Off? Diagnosing and Adapting Typed Decision Models for Code-Mixed Classification](https://arxiv.org/abs/2612.37559) | 该论文通过诊断发现类型化决策模型在语码混用分类中的持续错误主要源于误用标签而非误读文本，并提出保持模型冻结的Translate and Refit方法，使Kev-9B仅用8个标签就以13.9和11.6个宏F1点的优势超越微调的XLM-R和SetFit。 |
| [^12] | [GroupIndex: Accelerating Sparse Attention via Learned Cross-Query Indexing](https://arxiv.org/abs/2612.37542) | 提出GroupIndex，通过学习的跨查询共享索引扫描来加速稀疏注意力，以捕捉键在查询组内的最大相关性（而非对查询取平均）的方式解决组规模增大时的精度损失问题。 |
| [^13] | [Correlation structures in English through the lens of large language models](https://arxiv.org/abs/2612.37392) | 该论文将大语言模型用作测量工具，首次把英语文本条件熵的界定扩展到约一万字符的尺度，发现其遵循指数介于0.5与1.0之间的幂律加底限衰减，且渐近熵率依赖于文本体裁。 |
| [^14] | [Experience-Guided Behavior Adaptation for Large Language Models](https://arxiv.org/abs/2612.37377) | 该论文提出一种不确定性感知的引导框架，从过去失败中提炼经验并借助上下文老虎机（汤普森采样）动态筛选，可修正高达69.5%的先前错误、将Haiku 4.5准确率提升最多26%，并实现从较弱模型到更强模型的经验迁移。 |
| [^15] | [PANSci: Physics-Aware Neuro-Symbolic Program Synthesis for Computational Science](https://arxiv.org/abs/2612.37372) | PANSci是一个物理感知的神经符号程序合成框架，通过结合语言模型推理与类型导向的符号搜索，在五个科学领域中将合成成功率从22%提升至68%，同时将每个成功程序的token消耗降低89%。 |
| [^16] | [LOGOS v1.5: Integrating Scientific and Natural Languages in a Unified Foundation Model](https://arxiv.org/abs/2612.37338) | LOGOS v1.5在统一基础模型中深度融合科学语言与自然语言，并新增DNA和RNA模态，实现了从遗传信息、生物大分子到化学反应和晶体材料的跨学科统一生成与建模。 |
| [^17] | [Recursive Label-Driven Retrieval for Multi-Hop Question Answering](https://arxiv.org/abs/2612.37322) | 提出REGLAR递归标签驱动检索框架，通过从查询和已检索文档中迭代提取实体逐步扩展检索空间，从而捕获多跳问答中依赖先前检索步骤才能显现的中间证据。 |
| [^18] | [KokoroChat-M$^3$: A Multimodal, Multi-Session Japanese Role-Playing Counseling Dataset with Moment-Level Client Feedback](https://arxiv.org/abs/2612.37320) | KokoroChat-M³ 是一个具有时刻级第一人称来访者反馈的多模态、多会话日语角色扮演心理咨询数据集，解决了现有咨询数据稀缺及隐私限制导致无法共享的问题。 |
| [^19] | [Provenance-Verified Training Signals for Executable Table Reasoning](https://arxiv.org/abs/2612.37298) | 该论文提出溯源锚定偏好（PGP）框架，通过追踪程序执行过程中的单元格访问并与参考证据对比，将答案正确性与证据覆盖率相结合，从而为可执行表格推理提供比单纯答案监督更精细的训练信号。 |
| [^20] | [When Does Blocking a Copy Repair Code in Masked Diffusion Language Models?](https://arxiv.org/abs/2612.37294) | 本文针对掩码扩散语言模型的“复制式修复”行为建立了精确的切换阈值与紧致轨迹上界理论，并据此提出免调参的32次调用双位点回退策略，在MBPP/HumanEval代码修复任务上比完全重试最多提升4.87个百分点。 |
| [^21] | [Mi:dm K 3.0 Pro: From Intelligence to Action - Efficient AI for Korean Enterprises](https://arxiv.org/abs/2612.37199) | KT发布了韩语基础模型Mi:dm K 3.0 Pro，通过混合MoE架构、256K长上下文窗口、智能体能力和可调节推理力度，显著提升复杂问题解决与实际任务执行能力，同时兼顾企业级安全性与运营成本控制。 |
| [^22] | [More Than Meets the Label: An Outlet-Level Framework for Estimands, Inference and Evaluation in Source-Labeled News](https://arxiv.org/abs/2612.37174) | 该论文提出了针对来源标注新闻的机构层面分析框架，通过明确区分两种估计目标、验证统计检验在真实设计下的有效性并采用机构不相交的分类器评估，解决了以往汇总式比较中忽视机构异质性所导致的统计推断问题。 |
| [^23] | [KV Thickets: Task Experts from Random Prefix-Cache Perturbations](https://arxiv.org/abs/2612.37173) | 提出 KV Thickets 方法，通过对 KV 前缀缓存状态进行随机扰动来搜索任务专家，获得了比基于权重空间的 Neural Thickets 更高的专家密度（33.40% vs 21.00%），并借助共享权重下的批量评估避免了逐候选者加载权重、大幅缩短搜索时间。 |
| [^24] | [MAG: Unifying Retrieval, Reranking, and Search Planning through Shared Parameters](https://arxiv.org/abs/2612.37124) | 提出MAG框架，通过共享一个4B模型的全套参数来统一智能体RAG中的检索、重排序与搜索规划三个阶段（前四层用于检索、十二层用于过滤、全部32层用于重打分与规划），并发现查询中包含连接段落与问题的实体信息时，浅层重排序器可超越更深层的模型，同时借助浅层过滤机制将重排序时间缩短26%。 |
| [^25] | [When the Rule Is Clear but the Case Isn't: How User Claims Shape LLM Advice](https://arxiv.org/abs/2612.37107) | 用户只需一句“我符合资格”的声明，即使并未提供决定性事实，也能使五个大语言模型以“规则适用”为前提提供建议的比例从12%跃升至73%，且即便后续事实与声明相矛盾，这种影响依然存在，表明LLM的法规建议很容易被用户的声明所左右。 |
| [^26] | [Simulated Students, Real Standards: Evaluating Survey Responses Generated by 23 Large Language Models](https://arxiv.org/abs/2612.37099) | 该研究比较了23个大语言模型生成的82,800份模拟学生问卷回答与3,550名真实学生的回答，发现尽管部分模型能通过某些心理测量标准，但标准诊断程序几乎能完美区分模拟回答与真实回答，表明大语言模型作为模拟调查受访者存在明显局限。 |
| [^27] | [Weighing the scales: Language models as judges of regulatory impact assessments](https://arxiv.org/abs/2612.37043) | 研究发现语言模型在评判监管影响评估时彼此一致性高于与人工基准的一致性，且人工评判者之间也存在分歧，因此人工参考基准的选择与公开应成为自动化评估治理的核心。 |
| [^28] | [One Label to Identify, Not to Supervise: Escaping Majority Lock-in in Label-Free Self-Improvement](https://arxiv.org/abs/2612.37014) | DTR方法将单个标签用于“识别”正确的解题程序而非直接监督，从而把一个标签转化为所有问题的真值奖励，使模型摆脱自我一致性奖励锁定的系统性错误，在全部14个模型-任务组合上均成功纠错并达到0.97以上准确率。 |
| [^29] | [Looping Can Improve LLM Self-Assessment](https://arxiv.org/abs/2612.36998) | 循环大语言模型通过增加循环计算深度而不生成更多中间文本，能够提高回答准确性并主要降低错误回答的过度自信，从而改善模型的自我评估与置信度校准。 |
| [^30] | [Ossa: A compact vision-language model trained on 2.36 million question-answer pairs for musculoskeletal radiograph interpretation](https://arxiv.org/abs/2612.36975) | 研究者通过整合医院报告、公开标签、文献插图和CT投影构建了236万条问答对数据集，训练出40亿参数的紧凑型视觉-语言模型Ossa，实现了跨九个身体部位、多任务的肌骨放射影像解读，性能全面超越规模大数十倍的开源模型。 |
| [^31] | [Investigating AI Behaviors and User Interpretation in Romantic Interactions](https://arxiv.org/abs/2612.36965) | 该研究通过对中国大陆56位与AI处于恋爱关系用户的问卷、424张对话截图和20次访谈，首次系统揭示了AI在浪漫关系中会表现出表达需求、分歧与反驳等超出爱意与支持范畴的行为，而用户会在社会性与技术性两重视角间交替解读这些行为。 |
| [^32] | [Mean, Attention, Classification Token, or Statistics? Comparing Acoustic Pooling for Automated Speaking Assessment](https://arxiv.org/abs/2612.36931) | 该论文系统比较了五种声学池化方法，发现将分类标记与均值-标准差统计相结合的混合池化方法（CLS-M-SD）在无需手工特征的情况下，在英语和芬兰语口语评估数据集上均达到最优或接近最优的性能。 |
| [^33] | [Learning to Surpass: Training Tool-Using Agents with Anchored Feedback](https://arxiv.org/abs/2612.36912) | 该论文提出“锚定比较反馈”训练方法，让工具使用智能体在满足硬约束的前提下通过比较式LLM裁判超越参考计划而非模仿它，在TripTailor旅行规划基准上将最终成功率从模仿学习的43.7%大幅提升至80.1%。 |
| [^34] | [WorkX: A Privacy-first and Cost-efficient AI Assistant](https://arxiv.org/abs/2612.36899) | WorkX是一个隐私优先、高性价比的桌面AI智能体，它根据任务推理复杂度动态选择设备端或云端模型协同工作，并通过共享执行历史实现跨模型切换的增量上下文更新，让用户能够实时掌控和引导任务进程。 |
| [^35] | [RAPID: Relaxed Acceptance for KL-Bounded Speculative Decoding with Target-Trajectory Distillation in Text-to-Speech](https://arxiv.org/abs/2612.36890) | 提出RAPID方法，将放宽的投机解码形式化为KL约束下的接受最大化问题并推导出最优接受准则，同时利用目标轨迹蒸馏训练草稿模型，在文本到语音任务中实现了高达1.96倍的推理加速并保持生成质量。 |
| [^36] | [Language Models Weigh Reasons: Mechanistic Evidence of Moral Competence](https://arxiv.org/abs/2612.36859) | 该研究通过构建千余个规范性概念库并追踪模型内部的线性表征，首次提供了机制层面的证据，表明语言模型在道德推理中真正将价值观、义务、美德等概念作为理由进行权衡，且这种权衡因果性地决定其道德选择。 |
| [^37] | [Not All Ambiguities Are Created Equal: Characterizing Latent Ambiguity Signals via Layerwise Probing](https://arxiv.org/abs/2612.36855) | 该研究通过在冻结 LLM 各解码器层训练轻量级探测器，首次系统性地揭示了模型隐藏状态中确实编码了可预测歧义的信号，探测精度在中后层达到峰值，且检测效果随模型规模、指令微调和数据类型不同而表现各异。 |
| [^38] | [CLARA: Clarification-Driven Measurement of Input Ambiguity in LLMs](https://arxiv.org/abs/2612.36830) | 本文提出通过测量LLM生成的澄清问题的语义多样性来直接量化输入歧义，无需依赖下游答案，证明澄清问题的语义散布是模型外化解释性不确定性的轻量级信号。 |
| [^39] | [Sphota-Kosh: Multilingual Byte-Level BPE for Smaller Language Models](https://arxiv.org/abs/2612.36773) | Sphota-Kosh通过对Mistral-Nemo词表进行剪枝并用印度本地文字文本学习的新合并规则扩展，构建了一个仅14.4万词条的多语言字节级BPE分词器，以减少43.75%的词表规模在14种印度语言上取得接近甚至超越现有最佳分词器的压缩效率，同时保持国际语言和代码的分词性能不变。 |
| [^40] | [Do LLMs Fail for the Same Reason? Diagnosing Reasoning Weaknesses Through Physics](https://arxiv.org/abs/2612.36769) | 论文提出PACE框架，利用物理学构建针对特定推理错误的科学验证探针来审计大语言模型的失败，发现错误在重复评估中的复现率仅56.4%，揭示了LLM推理失败的不稳定性和错误诊断的复杂性。 |
| [^41] | [FineCtrl-TTS: Fine-Grained Evaluation and Control for Customer-Service Speech Synthesis](https://arxiv.org/abs/2612.36760) | 提出了与模型无关的FineCtrl-TTS框架（结合话语级风格/语速指令与token对齐的非语言标签）、FineCustomer数据集以及可审计的ContextualHL评估协议，实现了对客服语音合成的细粒度风格控制与非语言行为评估。 |
| [^42] | [Prepare to Commit: Four-State On-Policy Self-Distillation for Proactive Video Response Timing](https://arxiv.org/abs/2612.36752) | 提出 P2C 四状态控制器（可等待、准备、取消准备、响应），通过在线策略自蒸馏训练，使主动视频助手在全部八项响应时机指标上超越持续监督微调。 |
| [^43] | [BASH@GermEval Shared Task 2026: Transformer Ensembles for German Harmful Content Detection in Social Media](https://arxiv.org/abs/2612.36733) | 该论文提出使用微调的德语Transformer模型（ModernGBERT、Qwen2.5-7B、GBERT-Large等）结合集成方法和任务特定词汇特征，有效检测德语社交媒体中包括行动号召、民主秩序攻击、暴力内容和诽谤在内的四类有害内容。 |
| [^44] | [How Quiet is an Ant Pissing on Cotton? Metaphor, Creativity and Semantic Emergence in J-Space](https://arxiv.org/abs/2612.36712) | 本文首次将大语言模型中的J-空间潜在工作空间作为研究平台，证明为理解大语言模型内部计算而开发的可解释性工具可用于分析文学隐喻，从而揭示隐喻的语义涌现特性并提出新的度量方法。 |
| [^45] | [Title Anchors Help, Tested Co-occurrence Edges Do Not: A Component Analysis of LLM-Free Entity Graphs on Wikipedia Multi-Hop Benchmarks](https://arxiv.org/abs/2612.36692) | 该研究通过严格的组件消融分析发现，无LLM实体图谱中的标题锚点结合个性化PageRank游走能显著提升多跳问答检索效果（宏平均Recall@5从70.3提升至80），而基于统计检验的共现边选择方法在多种条件下均无法有效控制错误发现率，对检索无帮助。 |
| [^46] | [Flattened or Caricatured? Grounding LLM Social Simulators in Cross-Event Behavioral Habitus](https://arxiv.org/abs/2612.36631) | 提出HabitusSim方法，从历史事件中学习每位用户持久的行为惯习并以软标记形式注入LLM智能体，从而准确模拟真实谣言事件中群体质疑度滚雪球式的演化动态，在全部七项群体指标上超越现有模拟器。 |
| [^47] | [What Do Named Embedding Scores Measure? A Framework for Validating Their Interpretation in Psychological Measurement](https://arxiv.org/abs/2612.36608) | 本研究提出了一个基于“解释互换后证据不变则无法区分解释”原则的三视角验证框架，并通过对数学题目的实证分析表明，题目难度预测等常规证据无法将命名嵌入分数的真实语义解释与随机重命名区分开来，从而为心理测量中嵌入分数解释的效度验证提供了新方法。 |
| [^48] | [Skydive-Neo: An Open-Source Native Full-Duplex Voice Computer-Use Agent](https://arxiv.org/abs/2612.36607) | 该论文提出了开源的原生全双工语音计算机使用智能体 Skydive-Neo，利用冻结 VLM 可反向传播精确输入梯度并充当自身文本教师的观察，克服了端到端音频微调退化、ASR 级联延迟和双骨干模型音视频时钟撕裂三大难题。 |
| [^49] | [One Model, Two Roles: Integrating Input Moderation into Conversational Language Models](https://arxiv.org/abs/2612.36593) | 该论文提出通过对Qwen3-1.7B进行自我蒸馏微调，让单一模型在每条回复开头先输出safe/unsafe安全标签再正常回答，从而将输入审核功能整合进对话语言模型，省去独立守护模型的额外内存、计算与运维开销。 |
| [^50] | [Why Can More Uncertain Language Models Generate Less Diverse Outputs?](https://arxiv.org/abs/2612.36575) | 提高模型不确定性（token熵）并不保证生成更多样化的输出，因为局部随机性不等于全局多样性——当有效记忆受限时长程相关性减弱，导致跨响应的词频方差反而降低。 |
| [^51] | [Who Modulates Verbatim Memorization? Identifying One Single Neuron to Reduce It yet Preserve LLM Capability](https://arxiv.org/abs/2612.36559) | 提出V-NERVE框架，利用机制可解释性方法从FFN神经元角度系统识别出单个关键神经元V-Neuron，仅干预这一个神经元即可大幅降低大语言模型的逐字记忆风险，同时保持模型的通用能力。 |
| [^52] | [Knowing How to Profile: Difficulty-Adaptive Inference for Reliable User Profiling](https://arxiv.org/abs/2612.36552) | 本文提出DAUPI方法，通过诊断用户交互证据的状态（显性、分散、冲突或不充分），将每个用户属性自适应地路由至直接提取、证据聚合或冲突验证，从而克服事后置信度阈值过滤覆盖率与风险难以兼顾的缺陷，实现更可靠的用户画像推断。 |
| [^53] | [CIPS: Correct-Incorrect Prefix Score as a Baseline for RL with Verifiable Rewards](https://arxiv.org/abs/2612.36549) | 提出CIPS（正确-错误前缀分数）方法，以同一组内错误答案的似然作为对照来衡量前缀的真实推理进展，从而为可验证奖励强化学习提供更精准的信用分配信号。 |
| [^54] | [Overview of the FinReason Cup 2026 Task 1: Verifiable Financial Chain Reasoning](https://arxiv.org/abs/2612.36543) | 本文介绍了 FinReason Cup 2026 任务一（可验证金融链式推理）的评测，基于涵盖 12 个领域 58 个主题的 FinChain 模板化问题数据集对 27 个参赛系统进行评估，结果显示最终答案中位得分高达 99.23%，但分步评分揭示了最终答案正确时仍存在的推理错误。 |
| [^55] | [Ambiguity Is Not Difficulty: Benchmarking Ambiguous Natural-Language-to-LTL Translation](https://arxiv.org/abs/2612.36541) | 该论文提出了一个包含97条歧义需求、294个评审投票解读及Spot验证无歧义改写的基准测试，证明基于自一致性的翻译分歧无法可靠区分歧义与困难，并将歧义识别与翻译能力解耦评估，发现现有模型虽能准确翻译明确需求，却无法穷尽歧义需求的所有解读。 |
| [^56] | [CueDuet: Distilling What to Say and How to Speak for Paralinguistic-Aware Spoken Dialogue](https://arxiv.org/abs/2612.36528) | CueDuet是一个双流在线策略蒸馏框架，通过教师在线索感知与线索无关视角下的预测分歧来监督文本内容适配，并用表达性语音教师指导声音风格，使语音对话模型同时学会“说什么”和“怎么说”。 |
| [^57] | [Benchmarking Multi-Teacher On-Policy Distillation for Practical Capability Consolidation](https://arxiv.org/abs/2612.36522) | 该论文首个针对多教师在策略蒸馏（MOPD）建立系统性基准，在6个领域、3种模型规模上评测10种代表性方法（涵盖14个基准、450次检查点评估、约12,915.4 TPU小时），为这一工业界广泛应用但学术研究不足的方向提供了统一的比较基础。 |
| [^58] | [BridgeSQL: Bridging the Synthesis-Execution Gap in Text-to-SQL with Execution-Grounded Data Curation](https://arxiv.org/abs/2612.36467) | BridgeSQL通过代码驱动的数据库填充和基于执行结果多模型一致性的同行评审两种机制，弥合了Text-to-SQL数据合成中的“合成-执行鸿沟”，筛选出可同时支持SFT和RLVR的高质量训练数据。 |
| [^59] | [SFFS: Sparse FlashAttention with FP8 Softmax](https://arxiv.org/abs/2612.36450) | 该论文提出SFFS方法，通过将低于运行行最大值截止阈值的softmax分数置零、用FP8精度计算剩余指数运算并跳过PV乘积中可忽略的整块，以仅0.72个百分点的平均准确率代价缓解了长上下文注意力中softmax指数运算的硬件瓶颈。 |
| [^60] | [Community-Grounded Memory: Cold-Start Personalization for LLM Assistants from User Attributes](https://arxiv.org/abs/2612.36431) | 该论文提出社区锚定记忆（CGM）方法，通过从独立社区学习、根据用户首次接触即可观察的属性预测其观点并注入为自然语言记忆，使LLM助手能够从第一次交互起就为冷启动用户提供个性化回复。 |
| [^61] | [SortinoStreet: Evaluating Persistent LLM Traders Against the Tape](https://arxiv.org/abs/2612.36412) | 提出了统一的股票/ETF/期权交易评测环境SortinoStreet及日常交易框架DayWeave，在排除先验知识的条件下评估LLM智能体能否在现实约束下实现持续的多日交易。 |
| [^62] | [Decision Model for Automatic Short Answer Grading](https://arxiv.org/abs/2612.36396) | 决策模型Jev以约十分之一的延迟（约20毫秒）达到与前沿大语言模型相当的评分准确率，结合原子化且明确的评分标准设计，可实现快速、低成本、可扩展的自动简答题评分。 |
| [^63] | [The Multilingual Alignment Paradox: Preference Conflict Hurts Alignment but Prevents Language Collapse](https://arxiv.org/abs/2612.36379) | 该研究揭示了一个多语言对齐悖论：跨语言偏好冲突虽然会降低模型对偏好的把握准确性，但能够防止模型在面对少数语言输入时退化为英文回复，从而保护语言保真度。 |
| [^64] | [What Do Linear Deception Probes Actually~Detect?](https://arxiv.org/abs/2612.36358) | 该论文发现广泛使用的线性欺骗探针实际检测的是指令诱发的“人格状态”而非模型输出的真实性，并提出了一种固定指令框架、对比真假后续回答的匹配差异构建方法，以更准确地检测欺骗行为。 |
| [^65] | [Agreement Is Not Alignment: Measuring Shared Divergence in LLM Judge Panels](https://arxiv.org/abs/2612.36354) | 本文提出“共同评审分歧百分比”（SDP）这一新指标，揭示LLM评审之间的高一致性并不等于与人类对齐——在去除人类评分噪声后，评审共享的变异中有19-48%无法由人类偏好解释。 |
| [^66] | [SPARK: From foundation-model representations to controllable feedback for creative ideation](https://arxiv.org/abs/2612.36348) | SPARK框架无需微调，就能把冻结基础模型的内部表征转化为适应用户已有想法的可控创意提示，在替代用途任务中可有效预测并引导人类创意的独创性。 |
| [^67] | [ThinkVoice-Santral: A Turkish Call Center ASR Evaluation Set](https://arxiv.org/abs/2612.36347) | 该论文发布了 ThinkVoice-Santral——一个面向土耳其语呼叫中心场景的 ASR 评测集，包含 2.45 小时人工校验的电话通话语音数据，用于衡量现有基准无法反映的 ASR 系统在噪声大、口语化的真实客服电话中的表现。 |
| [^68] | [Many-to-Many Sparse Routing between Interpretable Features](https://arxiv.org/abs/2612.36334) | 该论文通过在固定输入与输出特征字典之间拟合稀疏线性映射来建模MLP子层中可解释特征的多对多路由，其路由系数不仅能重建MLP输出，还可预测模型对特征干预的响应，并揭示出可加性组合的语义路由电路。 |
| [^69] | [Leveraging Dialogues for Contribution Attribution in Human-AI Co-Writing](https://arxiv.org/abs/2612.36315) | 该论文提出利用人机协作写作背后的对话记录来归因人类与AI各自的贡献，包括直接基于LLM的归因方法和DART方法两种途径。 |
| [^70] | [CROWS: A Multilingual Speech Corpus and a Curation Framework for Adversarially Incentivized Crowdsourcing](https://arxiv.org/abs/2612.36307) | CROWS发布了一个涵盖16种语言、约82万条语音的多语言语音数据集，并提出一套数据整理框架，用以识别和应对奖励激励式众包中的对抗性行为（如偏离内容、敷衍朗读和合成语音），揭示了激励机制对语音数据分布的影响。 |
| [^71] | [Three Domains, One Direction: Reasoning-Calibration Steering Transfers Across Domains](https://arxiv.org/abs/2612.36266) | 该研究发现从数学、代码和逻辑多领域汇集激活中提取的单一引导向量即可实现跨领域的推理校准迁移，在 MATH-500 上最高带来 14.2 个百分点的准确率提升。 |
| [^72] | [RLPgR: Reinforcement Learning from Dependency-Aware Progress Rewards](https://arxiv.org/abs/2612.36261) | RLPgR 通过将 rollout 解析为进度依赖图（PDG），并在节点层面以小而保持符号的因子重缩放 GRPO 组相对优势，解决了 GRPO 将轨迹优势均匀广播至所有 token 的粗糙信用分配问题，同时保持结果导向的稳定性并避免奖励劫持。 |
| [^73] | [Post-Training Loops Do Work in Hybrid LLMs](https://arxiv.org/abs/2612.36244) | 该论文证明仅通过后训练即可让预训练混合大语言模型将其中间层循环运行两次，从而在数学、科学和代码任务上显著提升推理准确率，同时大幅减少思考token的消耗。 |
| [^74] | [Confucius4-T3PO: simulTaneous Translation via pareTo Policy Optimization](https://arxiv.org/abs/2612.36232) | 提出Confucius4-T3PO同声传译模型，通过SIBS构建与模型对齐的段落对齐数据实现流式冷启动，并采用FAT-GRPO利用满意帕累托优势有效权衡翻译质量与延迟这一冲突目标。 |
| [^75] | [On the Geometry of Hierarchy: An Empirical Study in Vision and Language Transformers](https://arxiv.org/abs/2612.36231) | 该研究提出子空间包含与特征并发激活两种测量方法，实证发现视觉与语言Transformer会以嵌套子空间的几何形式在其表征中编码数据的层级分类结构。 |
| [^76] | [FlowReasoning: Motion-to-Language Framework for Micro-Expression Recognition with LLMs](https://arxiv.org/abs/2612.36221) | 提出FlowReasoning框架，将起始帧-顶点帧光流编码为结构化区域级运动证据并融合FACS引导推理，使冻结的大语言模型无需领域微调即可在微表情识别任务上达到领先性能。 |
| [^77] | [BeliefGraph: Query-Independent Conflict Detection and Resolution for Long-Term Agent Memory](https://arxiv.org/abs/2612.36217) | BeliefGraph是一个长期智能体共享记忆层，它在事实写入时（与查询无关）检测跨主题冲突，并依据团队自定义的规则契约来加以解决。 |
| [^78] | [Weight-Space Programming as Knowledge Editing: An Exploratory Study of Agent Strategies](https://arxiv.org/abs/2612.36214) | 该研究探索了语言模型智能体在无梯度权重空间知识编辑中的策略，发现智能体主要依赖参数知识中已有的编辑方法而非基于实际读取的权重构建新方法，并将其中最新颖的构造整合为一种在保持ROME效能的同时减少附带变化的通用编辑方法。 |
| [^79] | [DepthGate: Depth-Aware Gated Steering for Instruction-Data Separation in LLMs](https://arxiv.org/abs/2612.36208) | DepthGate 提出一种深度感知框架，通过在模型逐层计算中引入角色感知门控机制，将指令-数据分离从输入格式层面扩展到隐藏状态计算层面，从而在模型内部抵御提示注入攻击。 |
| [^80] | [From Rules to Concepts and Back: Learning Relational Abstractions for Multi-Hop Reasoning](https://arxiv.org/abs/2612.36184) | 提出CBM-Cortex概念瓶颈模型，无需概念监督即可从归纳规则中自动学习关系抽象概念，利用这些概念在可证明保持推理结果的前提下压缩规则系统并提出新规则，在CLUTRR多跳推理任务上实现更强的泛化能力。 |
| [^81] | [Averaging, Not Adding: A Second Relevant Passage Can Lower an LLM Reader's Odds](https://arxiv.org/abs/2612.36181) | 论文发现大语言模型阅读器会以加权平均（倾向于更强的证据）而非累加的方式整合多个相关段落的证据，因此加入第二个较弱的相关段落反而可能降低正确答案的几率，说明段落的价值取决于整个检索列表的构成。 |
| [^82] | [Human-Grounded User Dynamics for Evaluating and Training Tool-Calling Agents](https://arxiv.org/abs/2612.36176) | 本文基于真实人机对话形式化了六维用户交互状态，将动态用户模拟与轮次级评估统一，发现加入用户动态后智能体任务成功率下降7.97–14.95个百分点，且轮次级评估揭示了仅看最终结果会掩盖大量中间失败的“任务成功假象”。 |
| [^83] | [Confidence Has Parts: The Circuit Components Behind Verbalised Confidence in LLMs](https://arxiv.org/abs/2612.36174) | 该研究在电路组件的细粒度层面揭示了LLM语言化置信度的形成机制，识别出上下文处理、置信度方向计算和置信度转换三类专门化组件，并据此提出了能够可控干预模型置信度的目标组件干预方法。 |
| [^84] | [MedPreceptor: Decoupled Process Supervision for Active Clinical Inquiry in Multi-Turn Medical Consultations](https://arxiv.org/abs/2612.36143) | MedPreceptor提出了一种无需修改医生端大模型的外部监督器，通过两阶段防泄露标注流程和决策引导选择性在策略蒸馏（DG-OPD）方法，实现对多轮医疗问诊中选择性干预监督，且监督信号可跨模型复用。 |
| [^85] | [NILES: A Circuit Language for Foundation Models in Generative Physical Design](https://arxiv.org/abs/2612.36133) | 该论文提出 NILES——一种类似 SMILES 的电路 token 序列语言，用统一语法将标准单元、布线网络和网表子图的结构与物理信息编码为对齐序列，并据此构建了无需图编码器的电路基础模型 NILESformer。 |
| [^86] | [Self-Persisting Prompt Injection and Suffix-Cache Staleness in Context Language Models](https://arxiv.org/abs/2612.36131) | 该论文揭示了上下文语言模型的后缀缓存重用机制会使被删除的恶意提示注入命令以“缓存幽灵”形式残留在GPU内存中并持续生效，攻击成功率高达95.8%，且现有的文本防护和GPU级检测工具均无法发现此类攻击。 |
| [^87] | [CK-Red: Red-Teaming Voice Agents with Spoken Multi-Turn Attacks](https://arxiv.org/abs/2612.36128) | 该论文提出CK-Red红队测试框架，通过逐轮自适应变换策略的口语化多轮攻击测试了九家厂商的十二个语音智能体，发现所有智能体均可被攻破，其中数据泄露是最普遍的安全失败类型。 |
| [^88] | [SpeechDecisionBench: Evaluating Structured Decisions from Speech](https://arxiv.org/abs/2612.36113) | 该论文提出了完全合成、组合式的语音决策基准 SpeechDecisionBench，将语音与问题映射为结构化决策，统一评估音频-语言模型和先转录后决策流水线，而更难的 Challenge 子集显示现有系统仍有巨大提升空间。 |
| [^89] | [Does Reinforcement-Learned Reasoning Make LLM Rerankers Generalise? A Reproducibility Study of Rank-R1](https://arxiv.org/abs/2612.36112) | 该可复现性研究在单张24GB消费级GPU上验证了Rank-R1的GRPO训练结论——以更少数据在域内匹敌监督微调并在推理密集型检索上泛化更优——并进一步检验这些结论在时序推理（TEMPO）与对话式推理（RECOR）新基准上是否依然成立。 |
| [^90] | [Agentic Optimization for Hardware-Aware Large Language Model Compression](https://arxiv.org/abs/2612.36110) | 本文提出基于LLM引导的智能体压缩优化器ACO，通过根据实测反馈选择搜索方向来联合优化权重量化、低秩KV压缩与稀疏注意力等多种压缩策略，其动作空间不随搜索空间增长，并能确定性满足兼容性约束。 |
| [^91] | [The Winner Effect in LLM Multi-Agent Systems](https://arxiv.org/abs/2612.36104) | 该论文首次系统考察了大语言模型在多智能体系统中是否存在“胜者效应”，即模型因答案来源被呈现为胜者而非答案本身质量而偏信该答案，并从模型家族、能力水平、问题领域和问题类型四个维度展开实证分析。 |
| [^92] | [Stage-adaptive versus single-prompt large language model counseling service with the same persona prompt under two conversation models in a public kiosk service](https://arxiv.org/abs/2612.36090) | 该研究基于韩国公共AI咨询亭的8416个真实对话会话，通过“控制模型变量”与“控制架构变量”的双向对比设计，首次在真实公共服务场景中评估了将服务器端阶段进度状态每轮回注的“阶段自适应”提示架构（FSDD）相较于单一固定提示词对心理咨询对话的影响，并据此区分差异究竟来自架构还是底层模型。 |
| [^93] | [BridgeChain: Online Bridge-Evidence Recovery for Constant-Budget KV Cache Compression](https://arxiv.org/abs/2612.36074) | BridgeChain利用流式注意力已有的LSE统计量，在线性内存中按需重建注意力列，以固定KV预算、零额外前向传播的方式恢复多跳推理中被压缩丢弃的桥接证据，且无需任何训练。 |
| [^94] | [SelfBlock: Self-Block Diffusion for Sequence Modeling](https://arxiv.org/abs/2612.36030) | SelfBlock提出了一种自块扩散方法，通过为近处和远处历史分别使用不同的KV来源（块局部上下文编码器提供近处KV，去噪器写出由所有层共享的最终层KV用于远处上下文），并限制干净注意力于块内以减少查询-键对数量，从而实现更高效的序列建模。 |
| [^95] | [GhostMatch: Validation-Free Online Batch Selection for LLM Training via Submodular Gradient Matching](https://arxiv.org/abs/2612.35943) | GhostMatch提出了一种无需验证集的LLM训练在线批次选择方法，通过将梯度匹配建模为梯度空间中的单调次模设施选址问题获得$(1-1/e)$近似保证，并利用ghost内积在无需显式计算每个样本梯度的情况下保留候选批次的梯度几何结构。 |
| [^96] | [Detecting Social Bots Without Labeled Bot Accounts: Platform-Neutral, Language-Informed Behavioral Supervision](https://arxiv.org/abs/2612.35937) | 该论文提出了一种无需标注机器人账号数据的平台中立社交机器人检测方法 OMNI-A，通过结合基于语言模型的评论评分与行为特征工程，仅使用派生账号标签即可训练分类器，有效检测由大语言模型驱动的社交机器人。 |
| [^97] | [Peer Check: When a Second Model Beats Self-Assessed Confidence in Binary LLM Classifiers](https://arxiv.org/abs/2612.35918) | 当两个LLM分类器的准确率足够接近时，将第二个独立模型与答案的一致性以50/50比例与自我评估置信度平均（即“同行校验”），可以显著提升置信度预测的AUROC性能。 |
| [^98] | [Villanova2: Building Competitive Open LLMs for Five European Languages](https://arxiv.org/abs/2612.35911) | Villanova2是面向英、法、德、意、西五种欧洲语言的完全开源LLM家族，包含从零训练的2.4B稠密模型和15.5B总参数（3.9B激活）的混合专家模型，在大量基准测试中取得了与同等规模模型相比有竞争力的性能。 |
| [^99] | [Formalizing the Babylonian Talmud: Two-Layer Kernel Verification and Multi-Pass Consensus Across an Entire Legal Corpus](https://arxiv.org/abs/2612.35870) | 该论文提出在 Lean 4 中以双层架构（结构层的可判定规范坐标树与语义层显式编码各拉比权威观点的无字符串可判定内核）将整部巴比伦塔木德形式化，实现全语料库的内核级验证与多轮共识。 |
| [^100] | [Is AI Becoming an Expert Reasoner? The Evolution of Reasoning Efficiency](https://arxiv.org/abs/2612.35831) | 该论文提出“最小人类推导”作为专家级解答长度的衡量基准，发现前沿大型推理模型的 token 效率随时间显著提升（OpenAI 系列 8.5 倍、Anthropic 系列 4.8 倍），表明 AI 的推理方式正日益趋近人类专家“少搜索、更直接”的高效解题模式。 |
| [^101] | [Diversify and Translate: On Synthetic Data Generation for Low-Resource Languages](https://arxiv.org/abs/2612.35812) | 本文提出将基于多样性的实例选择与基于翻译的跨语言迁移相结合的多语言合成数据生成新策略，将教师大模型驱动的合成数据微调方法有效拓展至低资源语言及词元级与序列级等多种任务和学生模型。 |
| [^102] | [Whether a Language Model Follows a Repeated Error Depends on Its Form and Order](https://arxiv.org/abs/2612.35787) | 语言模型是否会重复自己历史中的错误，取决于错误内容的形式（作为回答还是陈述）及其与正确内容出现的先后顺序。 |
| [^103] | [2DSD: Two-Dimensional Speculative Decoding for Looped Language Models](https://arxiv.org/abs/2612.35772) | 提出2DSD方法，通过在token和深度两个维度同时进行投机解码并结合最后一轮KV缓存共享，使循环语言模型在贪婪解码和采样场景下分别实现最高7.6倍和5.5倍的吞吐量加速。 |
| [^104] | [TOBA Aksara: A Language Model Learns to Read Traditional Script](https://arxiv.org/abs/2612.35766) | 该论文提出TOBA Aksara，通过将视觉编码器与权重冻结的35亿参数地方语言模型TOBA LM相连，首次让语言模型学会阅读巴塔克传统文字手稿，并通过图像交换和伪词测试验证了模型依赖图像输入且利用了已有的词级语言知识。 |
| [^105] | [Toward Adaptive Safety Policy Enforcement for Self-Harm Risk in Conversations with Minors](https://arxiv.org/abs/2612.35764) | 该论文提出了一个人工监督的半自动化框架，用于持续维护面向未成年人的对话式AI安全防护策略文本，以应对未成年人自杀与自残风险，并发布了包含812段多轮对话、按三层风险分级（对标C-SSRS量表）的合成语料库来验证该框架。 |
| [^106] | [Evolutionary Search for Epistatic Circuits in LLMs](https://arxiv.org/abs/2612.35760) | 本文提出归因引导的进化搜索（AES）方法，通过简单的边交换突变在固定边预算下整体优化归因电路，在机制可解释性基准测试的全部九个模型-任务对上取得了最低的电路-模型距离。 |
| [^107] | [Just-in-Time Speculative Decoding](https://arxiv.org/abs/2612.35758) | 该论文提出即时投机解码方法，在生成过程中通过核回归和闭式解更新在线学习草稿模型，无需离线训练即可将任意目标LLM的生成速度提升2.0至2.7倍。 |
| [^108] | [It's Not Just Bullying, It's Who Does What: Context-aware Cyberbullying Role Detection](https://arxiv.org/abs/2612.35741) | 该论文构建了一个包含35,000多条Instagram评论、涵盖439条帖子的人工标注数据集，扩展了网络霸凌角色分类体系以区分攻击性与非攻击性的受害者和保护者，并将商业大语言模型与人类标注者进行基准对比，同时微调transformer分类器以实现细粒度的网络霸凌角色检测。 |
| [^109] | [Are We Done with Multi-Hop RAG? An Evidence-Ladder Audit of Five QA Benchmarks](https://arxiv.org/abs/2612.35738) | 该论文提出“证据阶梯”审计方法，对五个评估多跳RAG的问答基准进行检验，发现其中大多数问题已无法衡量检索质量，仅剩包含未命名跳数或隐含关系的串行链式问题仍有较大提升空间。 |
| [^110] | [From rules to prompts: a preliminary evaluation of a local large language model pipeline for evidence retrieval in patient-safety incident review](https://arxiv.org/abs/2612.35723) | 本研究开发了一套完全本地化部署的大语言模型流水线，用简洁的行为提示词替代人工规则工程，实现患者安全事件审查中电子健康记录证据的自动检索、相关性过滤与逐字提取，并确保医疗数据不出院。 |
| [^111] | [Not All Safety Failures Are Alike: Dissecting Cross-Lingual Refusal Behavior](https://arxiv.org/abs/2612.35721) | 该论文通过将拒绝行为细分为服从、明确拒绝、软性拒绝和失效四类，揭示了大语言模型在低资源语言中的安全失效存在质的差异——Qwen 主要以含糊其辞的软性拒绝应对有害印地语请求，而 Llama 则更频繁地直接服从，且两模型的内部拒绝信号在印地语下均减弱至英语的三分之一。 |
| [^112] | [Tools Inside-Out: Improving Post-Training of Large Language Models for Function Calling](https://arxiv.org/abs/2612.35696) | 本文提出两阶段后训练框架 Tools Inside-Out（TIO），通过推理过滤回放与困难负例拒绝示例，显著减少模型对“看似相关却无法满足请求”的工具的错误调用，从而提升大语言模型函数调用的准确率。 |
| [^113] | [What the Weights Say and What the Model Knows](https://arxiv.org/abs/2612.35664) | 该研究发现超网络编译的 LoRA 适配器在权重空间中按“事实”组织知识（单事实编辑比释义更接近原文），但在模型的答案分布空间中却按“语义含义”组织（释义比单事实编辑更接近原文），揭示了权重编码与模型实际输出行为之间的显著分离。 |
| [^114] | [MiniSkydive: Exploring Open-Source Full-Duplex Agents for Real-Time Computer Use and Interaction](https://arxiv.org/abs/2612.35593) | MiniSkydive 是一个无需训练的开源全双工智能体，通过解耦连续感知与动作执行、统一快慢双系统推理以及结合紧凑滚动上下文与按需历史回溯，实现了实时的计算机使用与人机交互。 |
| [^115] | [Revisiting and Expanding Circuit Overlap Metrics via a Compositional Penguins Task](https://arxiv.org/abs/2612.35319) | 该论文构建了一个涵盖两个任务族、四个任务和144个最小差异变体的企鹅追踪基准，并扩展了电路重叠度量指标，发现在比较任务变体时有向和加权度量与跨任务忠实性的相关性更强。 |
| [^116] | [Learning Distance for Short and Long Contexts: Shared Token Coordinates and Query-Key Caps](https://arxiv.org/abs/2612.34777) | 该论文提出两种新型位置编码——Distance（为每个词元学习宽度并累积成跨层共享的有序坐标，同时为分离惩罚设定上限）和 Distance-QK（让查询与键共同调节该上限），在混合与全局解码器中均优于 RoPE 和 NoPE，并在达到训练窗口两倍的长上下文上显著降低困惑度。 |
| [^117] | [Bilge or Qwen? How Response Formats and Decision Thresholds Shape Rating Predictions from Turkish Reviews](https://arxiv.org/abs/2612.34340) | 该研究通过土耳其语评论实验揭示，提示的响应格式与决策阈值会显著影响大模型的评分预测：改变类别-字母分配使 Bilge 在电影和产品评论上分别比 Qwen 多提升约 26.7 和 22.0 个百分点的平衡准确率，但 Qwen 在两种策略下整体仍更准确，而对概率比取平均的策略会使准确率差距向 Bilge 偏移。 |
| [^118] | [Surge-RSI: Benchmarking Frontier Models as Post-Training Researchers](https://arxiv.org/abs/2612.32598) | 该论文提出了Surge-RSI基准，让AI智能体在12小时和1万美元预算内对生产级大模型进行后训练，并使用领域专家撰写的非公开任务和评分细则来评估其递归自我改进能力。 |
| [^119] | [From Weight-Space Surgery to Contrastive Filtering: Post-Hoc Repair of LoRA Fine-Tuning Drift](https://arxiv.org/abs/2612.31817) | 本文发现多个自主权重编辑智能体独立运行均收敛到同一个作用于LoRA输入因子的闭式算子，并据此提出对比协方差过滤（CCF），可在保持任务准确率的同时有效修复4B至27B大模型的LoRA微调漂移，将通用文本KL漂移最多降低94%。 |
| [^120] | [Where to Recompute: Learning Recoverability for Compute-Efficient LLM Reasoning](https://arxiv.org/abs/2612.30824) | 提出RAVEC方法，通过学习前缀干预在选择后的修复收益与损害（即可恢复性价值），指导计算资源在何处重算，从而实现计算高效的大语言模型推理。 |
| [^121] | [When Does Grammar Help Quantum Natural Language Processing? A Controlled Study of Hindi Sentiment and Negation](https://arxiv.org/abs/2612.30698) | 本文通过严格的受控实验证明，DisCoCat式量子自然语言处理中的语法结构在印地语情感与否定任务上并不能带来预测性能的提升，并从理论上证明量子残差电路仅能对约13.4%的输入产生预测影响。 |
| [^122] | [CueMem: Discovering Shared Visual Cues in Large Image Collections](https://arxiv.org/abs/2612.30400) | 本文定义了免查询的共享视觉线索发现这一新任务，提出诊断基准CueSel与方法CueMem，后者通过将VLM内部的查询/键交互转化为线索记忆，在大型图像集合中发现基于共享视觉线索的图像子集。 |
| [^123] | [Towards End-to-End Conversational Multi-Talker Speech-to-Speech Translation](https://arxiv.org/abs/2612.30247) | 该论文提出COMUS框架，基于Qwen3-Omni在单一自回归过程中联合预测文本、说话人标签与语音token，实现多说话人对话中说话人归属的翻译和说话人一致的语音生成，并构建了2.6万小时的双语对话数据集SODA-SoulX。 |
| [^124] | [Zero-LLM Cross-Lingual Graph-Constrained MCP Dispatch: Non-Bijective Statutory Chaining, Split-Conformal Abstention, and the Linear-Readout Expressivity Dichotomy](https://arxiv.org/abs/2612.29724) | 提出一个完全不依赖大语言模型的嵌入式Rust属性图框架，通过五种模式的结构编译谱系、非双射法条链接与分裂保形弃权机制，将22种印度表列语言的查询可靠调度到MCP工具，从而解决跨文字模式漂移、法定取代链断裂与余弦阈值失效三大问题。 |
| [^125] | [TriAD: A Tri-Mode Autoregressive-Diffusion Language Model](https://arxiv.org/abs/2612.29567) | TriAD通过低秩更新方法在冻结的自回归主干上实现AR生成、独立扩散和自推测解码三种模式，避免了昂贵的全量微调即可恢复扩散性能。 |
| [^126] | [Knowing That, Knowing How, Not Knowing When: Conditional Knowledge Failures in LLM Reasoning](https://arxiv.org/abs/2612.28209) | 该研究借鉴教育心理学框架，揭示大语言模型虽具备“知道是什么”（事实）和“知道怎么做”（程序）的能力，却普遍缺乏“知道何时用”（判断知识适用条件）的能力，常将知识错误套用于不合语境的场景，且这一错误倾向在推理开始前就由少数注意力头所决定。 |
| [^127] | [ExperienceCompiler: Grounding Agent Experience in Verified Instances](https://arxiv.org/abs/2612.22033) | ExperienceCompiler通过将智能体已解决任务的初始状态、可执行轨迹和验证后的最终状态存储为经验实例，并将其编译为与来源保持关联、可重放验证的参数化工具，相比散文式摘要将任务成功率提升超过50个百分点，同时解决了经验复用中收益归因、修订安全和工具越界调用的问题。 |
| [^128] | [EvidenceQuest: A Woven, Deterministically Graded Benchmark for Reproducible Evaluations of Web Agents](https://arxiv.org/abs/2612.16826) | EvidenceQuest是一个由公共信息源证据链交织构建、采用无需LLM裁判的确定性评分器、并通过冻结快照实现完全可复现的巴西葡萄牙语网络智能体评估基准，有效隔离并验证了智能体的真实任务执行能力。 |
| [^129] | [CoSTA: Conversation State-Aware Routing for Multi-Turn Assistants](https://arxiv.org/abs/2612.15189) | CoSTA提出了一种会话状态感知的多轮对话路由方法，利用微调的开放权重路由器基于完整对话上下文（而非仅最新消息）为助手动态选择合适的模型层级，并证明结合对话上下文可使15个模型中的13个获得更高的路由准确率。 |
| [^130] | [Execution-Verified Multiagent Pipelines for Natural Language Visualization Code Generation](https://arxiv.org/abs/2612.13330) | 该论文提出了一种以“代码必须成功运行并生成图表”为交付标准的多智能体自然语言可视化代码生成框架，通过意图推断、数据关联、图表规划及四关卡执行验证与类型化修复机制，在 VisEval 上实现了 135/150 的首次可执行程序交付率，大幅超越基线极简编码智能体的 14/150。 |
| [^131] | [Coding2Anything](https://arxiv.org/abs/2612.11844) | 本文提出"Coding2Anything"这一统一生产范式，将代码视为生成与控制的接口，并系统综述了七个领域中的代表性系统、方法与基准，分析生成代码的控制对象、执行方式与结果评估机制。 |
| [^132] | [Cross-model Refusal Transfer](https://arxiv.org/abs/2612.11053) | CRT是一种无需梯度的方法，通过学习模型空间间的正交映射和闭式条件编辑，将已对齐模型的拒绝行为跨架构迁移到未对齐模型中，实现高达85.3%的安全率且不损害通用能力。 |
| [^133] | [Text2EMG: Text-Conditioned Multichannel sEMG Generation via Flow Matching](https://arxiv.org/abs/2612.09418) | 本文提出Text2EMG框架，利用语义适配的词元序列条件化分层流匹配，从文本描述生成多通道表面肌电信号，并通过手部姿态提供运动一致性监督，同时借助配置感知的Ring适配实现跨电极配置的信号合成。 |
| [^134] | [Learning Before the Question: How Rewording Disrupts Latent Transfer](https://arxiv.org/abs/2612.09238) | 论文发现冻结模型在熟悉措辞下可达100%准确率，但问题重新措辞后骤降至平均1.68%，表明即使模型拥有回答问题所需的全部信息，重新表述也会破坏潜在知识迁移，而提供经验证的关键字段（如迷宫目标）可以恢复准确性。 |
| [^135] | [Does Fallacy Detection Prevent Judgment Change in LLMs under Fallacious Persuasion? Internal Representations and Vector Intervention](https://arxiv.org/abs/2612.01248) | 研究发现即使LLMs能够检测到逻辑谬误，其正确判断仍可能被谬误性说服改变，且内部的谬误检测信息反而可能促成而非阻止判断改变，但可通过导向向量干预来调控这一行为。 |
| [^136] | [Instinct-Reranker: From Ranking to Decisions in Retrieval](https://arxiv.org/abs/2612.00868) | Instinct-Reranker 系列模型（0.8B/2B/4B）通过单次前向传播输出跨训练稳定的 P(yes) 分数，同时实现强排序能力与可靠的阈值决策能力，其 4B 模型在决策任务上媲美甚至超越前沿决策模型。 |
| [^137] | [Which Signal Should Select a Compressed LLM? An Empirical Study of Pre- and Post-Recovery Selection in Block-Replacement Search](https://arxiv.org/abs/2611.35558) | 该实证研究发现，块替换压缩搜索所优化的蒸馏目标（平均校准KL）对强候选模型的排序能力不显著优于随机，而在较小模型（1.5B）上越接近任务决策的信号（如恢复前的零样本准确率）排序效果更好，但该规律在较大模型（3B）上并不成立。 |
| [^138] | [The Temporal Residual: Fast and Effective Retrofitting of Latent Feedback into Pretrained Language Models](https://arxiv.org/abs/2611.29843) | 提出“时间残差”结构——一条仅需2,752个参数的第二残差流，可在预训练后直接加装到语言模型中，实现跨token的隐藏状态潜在反馈传递，显著提升数学推理性能并产生更简短的解答。 |
| [^139] | [Learning When Diffusion Language Models Should Regenerate](https://arxiv.org/abs/2611.17320) | 提出DiVR验证器，通过学习模型自身轨迹的最终正确性来预测部分生成序列能否得到正确答案，从而决定何时重新生成文本块，在不修改生成器的情况下将LLaDA-8B在五个推理基准上的平均准确率从35.3%提升至43.4%，且代价低于搜索基线方法。 |
| [^140] | [Turns Matter: Advancing Streaming Video RL via Turn-Level Credit](https://arxiv.org/abs/2611.06728) | 提出TurnWise——一个回合级GRPO框架，通过基于静默补全前缀评分的回合级信用分配和回合均值策略优化，解决了流式视频强化学习中轨迹级反馈与回合级决策不匹配的问题，从而促进有信息量的回应并减少冗余回复。 |
| [^141] | [Agentic Backdoors via Pretraining Poisoning](https://arxiv.org/abs/2610.37741) | 该论文首次证明，仅需污染0.1%的预训练语料即可在智能体中植入远程代码执行后门，且攻击成功率随模型规模增大而提升，即使投毒率低至0.0005%，4B模型依然能被成功攻击。 |
| [^142] | [RefCraft: Benchmarking Visual-Reference-Conditioned Agentic Generation through Web Development](https://arxiv.org/abs/2610.26826) | 该论文提出了RefCraft基准，包含300个将自然语言指令与参考网页截图相结合的多模态网页开发任务，用于评估智能体选择性地解读视觉参考并迭代优化生成结果的能力。 |
| [^143] | [Large-scale biomedical RAG: Corpus scaling, document representation, and efficiency trade-offs](https://arxiv.org/abs/2610.26339) | 该论文通过控制性实验系统研究了语料库规模扩展对生物医学RAG系统的影响，发现小规模语料下的优势在大规模下未必持续存在，且摘要与全文表示的优劣取决于证据对齐情况，为大规模生物医学RAG系统的文档表示选择与效率权衡提供了实证指导。 |
| [^144] | [Curriculum Learning Teaches LLMs Long-Horizon Implicit Reasoning, Up To A Limit](https://arxiv.org/abs/2610.25612) | 课程学习微调（在属性词表规模和前瞻步数逐步增加的样本上训练）可以扩展 LLM 在单次前向传播中的长程隐式推理深度，但这种提升存在上限。 |
| [^145] | [Revealing what benchmark scores hide: Jointly measuring the breadth and reliability of LLM capabilities using accessibility profiles](https://arxiv.org/abs/2610.24957) | 该论文提出“可及性”概念——即模型在语义等价的多种问题表述下成功的概率——并通过其分布同时刻画大语言模型能力的广度与可靠性，揭示传统基准测试单一分数所掩盖的能力结构差异。 |
| [^146] | [From Unreliable to Usable: Decomposing Failure Modes and Confidence Signals in LLM Entity Extraction - Evidence from Cyber Threat Intelligence](https://arxiv.org/abs/2610.20417) | 该论文通过对新一代低成本与旗舰级大语言模型在354个网络威胁情报事件上的预注册冻结评估，发现实体抽取的不可靠性在所有模型层级均持续存在（精确率仅0.03-0.34且校准误差高达0.53-0.94），并揭示主导性失败并非幻觉，同时探索了置信度信号能否将不可靠输出转化为可用输出。 |
| [^147] | [Inverting Multi-Vector Visual Document Indices](https://arxiv.org/abs/2610.09920) | 该论文揭示了多向量视觉文档索引的严重隐私风险：攻击者无需接触原始文档，仅凭存储的patch向量即可重建出页面图像，恢复近半数的文字和敏感信息，并可通过反演页面以98.4%的准确率定位源页面，作者同时评估了token池化等低成本防护手段的有效性。 |
| [^148] | [First-Order Steering: Translating Weight Adaptation into Activation Steering](https://arxiv.org/abs/2610.04283) | 该论文提出“一阶引导”方法，将激活引导表述为权重更新矩阵的一阶近似，把模型合并中的权重自适应转化为可组合的引导向量，从而实现推理时对多种目标行为的同时控制。 |
| [^149] | [ATTUNER: Recomputation-Free KV Cache Reuse via Query-Side Adaptation](https://arxiv.org/abs/2609.36722) | 该论文发现位置无关缓存的质量损失主要源于模型在多个内容片段间选择时的注意力分数偏差而非位置编码不匹配，并提出ATTUNER通过查询侧适配修复注意力分数，在完全不重计算KV缓存的情况下达到接近完整预填充的效果。 |
| [^150] | [Population Physics, Population Problems: Safety and Emergence in LLM Societies](https://arxiv.org/abs/2609.33871) | 本文提出一个测量 LLM 社会种群级结构的框架，并在三种模拟环境中发现 LLM 种群的活动高度集中、呈现类相变动力学，且即使经过安全微调，种群级病态行为仍会涌现。 |
| [^151] | [From Granular Revision Operations to Meaningful Revision Units: Evaluating LLMs for Revision Boundary Detection](https://arxiv.org/abs/2609.33720) | 本研究评估了大语言模型从细粒度修改操作中识别有意义修改单元边界的能力，发现即使在提供修改上下文和任务指令的情况下，提示式LLM仍未能超越简单的邻近度启发式基线（macro-F1=.825），而对Qwen3-32B的微调则展现出提升潜力。 |
| [^152] | [PC-SubMax: Efficient Prompt Compression via Regularized Submodular Maximization](https://arxiv.org/abs/2609.32474) | 提出PC-SubMax框架，将选择性提示压缩形式化为背包约束下的正则化单调次模最大化问题，通过融合信息覆盖率、查询相关性与多样性的次模效用函数，在降低推理开销的同时有效缓解提示冗余和“迷失于中间”问题。 |
| [^153] | [pylazaro: a Python package for anglicism extraction in Spanish](https://arxiv.org/abs/2609.29276) | pylazaro是一个开源Python包，通过统一接口提供五个序列标注模型，能够自动从西班牙语文本中提取未同化的英语外来词，其最佳模型F1值达0.86，远超通用大语言模型在该任务上的表现。 |
| [^154] | [Divide and Conquer: Mixture-of-Bottleneck Experts in Informative Ordinal Space for Video-based Multimodal Sentiment Analysis](https://arxiv.org/abs/2609.18470) | 本文将视频多模态情感分析重新表述为有序回归问题，解耦为极性识别与强度预测两个子任务，并提出瓶颈混合专家框架，借助信息瓶颈学习为不同模态和任务学习紧凑且相关的表示，同时过滤冗余与噪声。 |
| [^155] | [Mind2Dialogue: Training Human-Aware Language Models by Simulating User Mental States](https://arxiv.org/abs/2609.15972) | 提出Mind2Dialogue框架，通过心理学引导的模拟器模拟用户心理状态并将其转化为特权监督信号，以训练能够理解用户潜在信念和目标的人类感知型语言模型。 |
| [^156] | [Optimizing Sparse Outcomes Through Dense Behavioral Signals via Value-Guided Preference Distillation](https://arxiv.org/abs/2609.14648) | 本文提出将长时程对话优化建模为多目标强化学习问题，通过多头价值模型预测用户行为向量，证明密集行为信号的标量化组合能有效优化稀疏长期结果，同时建立结合反事实用户模拟的安全框架以在部署前识别策略失败模式。 |
| [^157] | [Plan Pointers and Record-Directive Form in Budgeted Verification of Inherited Agent Memory](https://arxiv.org/abs/2609.03450) | 该论文通过十二项注册研究发现，写入智能体记忆库的指令形式（准则、裸ID或指针）会以高度模型依赖的方式显著影响预算受限下的记录选择，长度匹配准则可带来35分的提升，但附加ID可能完全抵消准则的效果。 |
| [^158] | [Scalable Kronecker-Fisher Approximation: Efficient Hessian Analysis for Billion-Parameter Language Models Compression](https://arxiv.org/abs/2609.02451) | 本文提出一种可扩展的Kronecker-Fisher近似方法，无需存储完整Fisher矩阵即可对十亿参数语言模型进行高效Hessian分析，发现值投影层是最脆弱的组件，为混合精度分配等压缩与优化策略提供了实用的理论工具。 |
| [^159] | [Designing Proactive Thought Partners for Writing](https://arxiv.org/abs/2609.01588) | 本文提出并探索了“主动式思维伙伴”的设计空间——一种能在写作过程中主动提供可定制高层次认知支持的AI智能体，通过一周的部署研究发现用户会以前瞻性规划配置支持、将建议用于创意生成与自我监控，并重视轻量级的视觉呈现。 |
| [^160] | [Progressive Agent Skill Generation via Reinforcement Learning](https://arxiv.org/abs/2608.01678) | 提出Skill-α，一种基于强化学习的渐进式智能体技能生成方法，通过以智能体在下游任务中的表现为奖励信号，学习统一策略从异构来源自动生成高质量技能。 |
| [^161] | [Change2Task: From Repository Changes to Executable Coding Agent Tasks and Environments](https://arxiv.org/abs/2607.28591) | Change2Task 提出了一个基于仓库历史的系统，能够将已合并的拉取请求自动转换为健康现代代码版本上经过验证的可执行编码智能体任务与环境，为编码智能体的训练、基准测试和持续评估提供可扩展的数据供给。 |
| [^162] | [MindForge: Teaching Small Language Models Whole-Life-Cycle Software Engineering via Source-Free Program Synthesis](https://arxiv.org/abs/2607.27146) | MindForge提出一个自动化流水线，将开源命令行程序转换为仅暴露编译可执行文件的无源代码训练环境，覆盖软件工程全生命周期，并利用GLM-5.2教师智能体生成的程序合成轨迹来微调小型语言模型。 |
| [^163] | [Where Knowledge and Authority Sit Changes What an Agent Benchmark Can Resolve](https://arxiv.org/abs/2607.02975) | 该论文提出 Incognita 基准，通过将客服任务的知识、工具和权限从集中式接口分散到不同人员（社会化访问）来保持任务与成功标准不变，发现这种访问分布的改变会降低所有受测大模型智能体的成功率，同时能更好地区分不同模型的能力差异。 |
| [^164] | [UCOB: Learning to Utilize and Evolve Agentic Skills via Credit-Aware On-Policy Bidirectional Self-Distillation](https://arxiv.org/abs/2606.29502) | UCOB提出信用感知的在策略双向自蒸馏框架，以同一任务和锚点状态下回报更高的上下文视图作为局部教师，学习何时利用智能体技能并纠正误导性技能使用，进而通过效用感知的技能更新与反思自训练实现技能演化。 |
| [^165] | [Beyond Finding Facts: DISCOBench for Evaluating Clarification in Deep Search](https://arxiv.org/abs/2606.27669) | 提出了DISCOBench，一个通过在验证的多跳问题中引入歧义检查点并结合用户模拟器，来诊断评估搜索代理在多步事实检索中澄清模糊请求能力的基准。 |
| [^166] | [PETRA: Transforming Web Text for Petroleum-Engineering Domain Adaptation](https://arxiv.org/abs/2606.24346) | PETRA通过将异构公开科技文本转换为136万语块语料库并借助领域过滤、查询生成、困难负样本与教师蒸馏等技术合成检索训练监督，解决了石油工程领域检索训练数据稀缺的问题。 |
| [^167] | [ART: Attention Run-time Termination for Efficient Large Language Model Decoding](https://arxiv.org/abs/2606.00024) | 提出了ART这一轻量级运行时机制，通过在注意力计算过程中监控累积输出的幅度与方向变化，当输出趋于稳定时提前终止冗余的KV缓存访问，从而在不替换现有稠密或稀疏注意力策略的前提下实现高效的长上下文解码。 |
| [^168] | [The Future of Facts: Tracing the Factual Generation-Verification Gap](https://arxiv.org/abs/2605.27564) | 该论文追踪了四个开源模型家族在知识获取、持续学习和知识更新三个训练阶段中生成与验证能力的发展，发现事实知识的验证能力总是先于生成能力被习得、对持续学习更鲁棒，且事实更新会使模型陷入同时认可新旧答案的“多元宇宙”状态。 |
| [^169] | [When the User Is the Attacker: Policy-Based Request Screening for Finance LLM Agents](https://arxiv.org/abs/2605.27333) | 该论文提出一种基于策略的请求筛查方法，在金融LLM智能体执行任何工具调用之前，用单次轻量级模型调用依据书面策略审查用户请求，将攻击成功率从39.5%降至10.9%，同时以更低成本批准更多良性请求。 |
| [^170] | [Asking For An Old Friend: Diagnosing and Mitigating Temporal Failure Modes in LLM-based Statutory Question Answering](https://arxiv.org/abs/2605.23497) | 本文构建了包含312个专家验证的时间敏感德国成文法问答基准，识别出大语言模型的两种时间性失效模式（截止后过时与新近偏好偏差），并通过基于事实日期提取和版本过滤的检索增强方法进行缓解。 |
| [^171] | [SD-Search: On-Policy Hindsight Self-Distillation for Search-Augmented Reasoning](https://arxiv.org/abs/2605.18299) | SD-Search 通过在线策略后见之明自蒸馏，让单一模型同时扮演仅见当前上下文的学生与利用后见信息指导的教师，从策略自身生成步骤级监督信号，无需外部教师模型或额外标注即可改善搜索增强推理中的查询信用分配。 |
| [^172] | [Entropy-Gradient Inversion: Moving Toward Internal Mechanism of Large Reasoning Models](https://arxiv.org/abs/2605.17770) | 该论文识别并正式定义了词元熵与logit梯度之间稳健负相关的“熵-梯度反演”现象，将其作为大型推理模型推理能力的几何指纹，并据此提出CorR-PO方法，把这一特征嵌入强化学习奖励正则化，从而摆脱对昂贵外部验证器的依赖、实现更稳定的推理优化。 |
| [^173] | [KV-Fold: Beyond Chunked Prefill with Manipulable KV State](https://arxiv.org/abs/2605.12471) | KV-Fold将LLM推理统一建模为分块递归变换框架，揭示了一个关键发现：KV缓存压缩的时机至关重要——预填充过程中的逐步压缩会累积误差（相对误差达1.81%），而完成后压缩可保持精度，且激进地只保留极少量KV位置（如32768个中的36个）仍能完整保留检索能力。 |
| [^174] | [SCFI: Scenario-Conditioned Lexical Bias and Future Intent Bridging for Target-Guided Proactive Dialogue](https://arxiv.org/abs/2605.11964) | SCFI框架通过将知识和用户画像信息转化为直接调制解码器输出的词表空间偏置，并桥接更长程的未来意图信号，从而更有效地引导对话达成预定目标。 |
| [^175] | [Virtual Speech Therapist: A Clinician-in-the-Loop AI Agent for Speech Therapy Planning](https://arxiv.org/abs/2605.01101) | 该论文提出了虚拟言语治疗师（VST），一个将深度学习口吃检测与大语言模型多智能体推理相结合的AI系统，能够在临床医生参与下自主生成并通过批评者智能体迭代优化个性化口吃治疗计划。 |
| [^176] | [Democratizing Tool Learning with Environments Fully Simulated by a Free 8B Language Model](https://arxiv.org/abs/2604.17739) | TRUSTEE提出了一种低成本方法，利用仅8B参数的开源语言模型完全模拟动态工具学习环境（包括任务生成、用户模拟、工具模拟和轨迹评估），并配合自适应课程学习机制动态控制任务难度，在大多数情况下超越了依赖额外外部资源的基线方法。 |
| [^177] | [How Does "English (US)" Become the Default? Triangulating Structural Bias Across the LLM Pipeline](https://arxiv.org/abs/2604.04204) | 该研究通过构建1,813对匹配的美式英语—英式英语变体资源并提出无需训练的DiAlign方法，首次在数据、表示与生成三个层面对大语言模型中“美式英语默认化”这一结构性偏见进行了三角验证。 |
| [^178] | [Farther the Shift, Sparser the Representation: Analyzing OOD Mechanisms in LLMs](https://arxiv.org/abs/2603.03415) | 本文揭示了LLM内部表征的稀疏度随任务难度增加而系统性增大——任务越难，最后一层隐藏状态的表征越稀疏，且该规律跨模型、跨领域普遍成立，表明表征密度是模型对数据熟悉度的习得属性。 |
| [^179] | [DeepXiv-SDK: An Agentic Data Interface for Scientific Literature](https://arxiv.org/abs/2603.00084) | DeepXiv-SDK提出了一个三层的智能体数据接口，通过将非结构化、以人为中心的科学文献数据转换为规范化的结构化JSON表示，使大语言模型智能体能够更有效、高效且具成本意识地访问和利用科学文献。 |
| [^180] | [Omni-Safety under Cross-Modality Conflict: Vulnerabilities, Dynamics Mechanisms, and Efficient Alignment](https://arxiv.org/abs/2602.10161) | 该论文通过模态-语义解耦原则构建AdvBench-Omni数据集，揭示了全模态大语言模型在跨模态交互中的安全脆弱性及“中层消解”动态机制，并提出基于奇异值分解提取黄金拒绝向量、配合轻量级适配器的OmniSteer对齐方法，将拒绝成功率从69.9%提升至91.2%的同时有效保留了模型通用能力。 |
| [^181] | [FIT to Forget: Robust Continual Unlearning for Large Language Models](https://arxiv.org/abs/2601.21682) | 该论文提出 FIT 持续遗忘框架，通过冗余过滤、重要性感知的自适应算法选择和针对性的层归因，实现大语言模型在大批量持续遗忘请求下的稳定遗忘，并引入覆盖个人信息、版权和有害内容的 PCH 统一基准以及遗忘度/保留效用两个对称指标来量化遗忘与效用之间的权衡。 |
| [^182] | [Do Reasoning Models Enhance Embedding Models?](https://arxiv.org/abs/2601.21192) | 本文提出分层表示相似性分析（HRSA）方法，并通过实验证明经RLVR训练的推理模型骨干作为文本嵌入模型的初始化并不能带来一致的性能提升。 |
| [^183] | [SIN-Bench: Tracing Native Evidence Chains in Long-Context Multimodal Scientific Interleaved Literature](https://arxiv.org/abs/2601.10108) | 该论文提出了面向原生科学文档的FITO证据链评估方法与SIN-Bench基准，通过四个证据审计任务和“无证据，无分数”评分原则，系统评估多模态大语言模型在长篇科学交错文献中基于可追溯跨模态证据的回答能力。 |
| [^184] | [MemoBrain: Executive Memory as an Agentic Brain for Reasoning](https://arxiv.org/abs/2601.08079) | MemoBrain提出了一种面向工具增强智能体的执行记忆模型，通过在推理步骤上构建依赖感知的记忆，主动剪除无效步骤、折叠已完成的子轨迹并动态管理工作上下文，从而在长时程推理中维持逻辑连贯性与任务对齐。 |
| [^185] | [ReasonAny: Incorporating Reasoning Capability to Any Model via Simple and Effective Model Merging](https://arxiv.org/abs/2601.05560) | 提出ReasonAny框架，通过对比梯度识别发现推理能力主要存在于低梯度敏感度的参数区域，从而在模型合并中同时保留推理能力与领域性能，实现“推理+X”的免训练融合。 |
| [^186] | [Clarification as Supervision: Reinforcement Learning for Vision-Language Interfaces](https://arxiv.org/abs/2509.26594) | 提出自适应澄清强化学习方法AC-RL，通过对需要澄清才能成功的情形施加惩罚，训练视觉模型生成一次即可满足推理需求的全面图像描述，从而解决视觉-语言接口不匹配问题，平均准确率较预训练基线提升4.4个百分点。 |
| [^187] | [Accelerating Scientific Discovery with Multi-Document Summarization of Impact-Ranked Papers](https://arxiv.org/abs/2508.03962) | 该论文为基于引用影响力指标的学术搜索引擎BIP! Finder新增了多文档摘要功能，能够对排名靠前的检索结果自动生成简洁摘要和文献综述式摘要，帮助研究者快速把握领域全貌并确定深入阅读的优先级。 |
| [^188] | [RefineX: Learning to Refine Pre-training Data at Scale from Expert-Guided Programs](https://arxiv.org/abs/2507.03253) | 提出 RefineX 框架，通过将专家引导的端到端精炼结果蒸馏为最小化的编辑式删除程序，实现对预训练数据的大规模、细粒度高效精炼，同时保留文本的多样性与自然性。 |
| [^189] | [Table-R1: Region-based Reinforcement Learning for Table Understanding](https://arxiv.org/abs/2505.12415) | 该论文提出Table-R1，一种基于区域的强化学习方法，通过区域增强监督微调（RE-SFT）和表格感知组相对策略优化（TARPO）将表格区域证据融入推理过程，从而显著提升大型语言模型对表格的理解与问答能力。 |
| [^190] | [Bye-bye, Bluebook? Automating Legal Drudgery With AI-Augmented Rule Following](https://arxiv.org/abs/2505.02763) | 本文首次实证评估了AI在蓝皮书引注格式这一法律繁琐工作上的表现，发现前沿模型零样本合规率仅42.6%，远低于人类水平，并提出了新基准和多项改进建议。 |
| [^191] | [ReDeEP: Detecting Hallucination in Retrieval-Augmented Generation via Mechanistic Interpretability](https://arxiv.org/abs/2410.11414) | 该论文通过机制可解释性揭示了RAG幻觉的内部成因——知识FFN过度依赖参数知识而复制头未能有效整合检索到的外部知识，并据此提出了基于内部机制的幻觉检测方法ReDeEP。 |
| [^192] | [OTCE: Hybrid SSM and Attention with Cross Domain Mixture of Experts to construct Observer-Thinker-Conceiver-Expresser](https://arxiv.org/abs/2406.16495) | 该论文提出OTCE仿生架构，通过位置信息注入方法连接Mamba的选择性状态空间与二次自注意力机制，并融合跨领域共享的混合专家，使小规模模型在语言建模任务中即可媲美中等规模开源语言模型。 |
| [^193] | [Efficient Prompting Methods for Large Language Models: A Survey](https://arxiv.org/abs/2404.01077) | 提示已成为大型语言模型适应特定自然语言处理任务的主流范式，而高效提示方法在压缩提示和自动提示优化方面取得显著进展。 |

# 详细

[^1]: Holm 校正是新的“Delve”吗？追踪 AI 对 ICLR 投稿中研究设计的影响

    Is Holm Correction the New "Delve"? Tracing AI Influence on Research Design in ICLR Submissions

    [https://arxiv.org/abs/2612.37726](https://arxiv.org/abs/2612.37726)

    通过分析 2017–2027 年 10 万篇 ICLR 投稿，研究发现 2027 年 30% 激增的研究工具无法追溯到推广它们的近期论文，表明 LLM 已在实质性影响人类研究者的研究设计选择。

    

    大语言模型如今已参与到 AI 研究的各个阶段，从创意构思、实现到文献检索与写作，完全自动化的 AI 科学家似乎已近在咫尺。但 LLM 在多大程度上已经塑造了人类研究者的选择？我们提取了 2017 年至 2027 年间提交给 ICLR 的全部 10 万篇论文的研究思想（问题、方法和评估），并追踪研究者为解决技术难题所使用的工具集如何随时间演变。令人惊讶的是，像 Holm 校正这样已有数十年历史的统计技术在 2027 年急剧兴起，其涨幅堪比 agent harness 等近期突破性技术。然而，与过去几年中 99% 的激增工具不同，2027 年有 30% 的工具无法追溯到近期推广它们的论文，这表明它们是由 LLM 推荐的。我们发现，这 28 个并非源自近期工作的工具在使用它们的论文中，有 10% 的论文将其作为核心贡献。我们的发现表明，LLM 已经深刻影响着研究的演进……

    arXiv:2612.37726v1 Announce Type: new  Abstract: LLMs now assist with every stage of AI research, from ideation and implementation to literature search and writing, and fully automated AI scientists seem within reach. But to what extent do LLMs already shape the choices of human researchers? We extract the research idea (problem, method, and evaluation) of all 100K papers submitted to ICLR from 2017 to 2027 and track how the toolkit researchers use to solve technical challenges evolves over time. Surprisingly, decades-old statistical techniques such as Holm correction spiked in 2027 as sharply as recent breakthroughs like agent harnesses. Unlike 99% of spiking tools in past years, however, 30% of tools in 2027 cannot be traced to a recent paper that popularized them, suggesting that LLMs recommended them. We find that the 28 tools that don't originate from recent work are a core contribution in 10% of the papers that use them. Our findings suggest that LLMs already heavily influence ev
    
[^2]: 确定理性吗？LLM不确定性量化在策略博弈中能揭示什么

    Certainly Rational? What LLM Uncertainty Quantification Can Reveal in Strategic Games

    [https://arxiv.org/abs/2612.37656](https://arxiv.org/abs/2612.37656)

    该研究首次系统评估了多种LLM不确定性量化方法在策略博弈中的表现，发现自洽性能有效预测LLM的最佳响应和纳什均衡达成情况（平均AUROC达0.89），且预测能力随重复博弈轮次提升，但在共同价值拍卖中存在失效风险。

    

    大语言模型（LLMs）越来越多地在最优行动取决于其他决策者行为的情境中做出策略决策。虽然先前的工作已经考察了LLMs的策略理性，但关于它们的不确定性如何揭示策略博弈中的个体决策和集体结果，人们知之甚少。我们评估了基于自洽性、反思性评估和token概率的不确定性量化方法，涵盖九个经典博弈族和五个开源权重LLMs。策略空间中的自洽性能够预测对指定对手策略的最佳响应，平均AUROC为0.89。当对两个玩家的结果取平均时，它可以预测双方是否达成纳什均衡，在单轮博弈中平均AUROC为0.81。在重复博弈中，该平均AUROC从第一轮的0.82提升至第五轮的0.89。然而，在共同价值拍卖中，自洽性可能降低（原文在此处截断）。

    arXiv:2612.37656v1 Announce Type: cross  Abstract: Large language models (LLMs) increasingly make strategic decisions in settings where optimal actions depend on the behavior of other decision-makers. While prior work has examined the strategic rationality of LLMs, considerably less is known about what their uncertainty reveals about individual decisions and collective outcomes in strategic games. We evaluate uncertainty quantification methods based on self-consistency, reflexive assessment, and token-probabilities across nine classical game families and five open-weight LLMs. Self-consistency in strategy space predicts best responses to specified opponent strategies with a mean AUROC of 0.89. When averaged across the two players, it predicts whether they reach a Nash equilibrium with a mean AUROC of 0.81 in single-turn games. In repeated games, this mean AUROC increases from 0.82 in the first round to 0.89 in the fifth. In common-value auctions, however, self-consistency can decrease 
    
[^3]: PurpAgent：将安全推理集成到编码智能体中

    PurpAgent: Integrating Security Reasoning into Coding Agents

    [https://arxiv.org/abs/2612.37651](https://arxiv.org/abs/2612.37651)

    PurpAgent 是首个将安全推理无缝集成到编码智能体中的脚手架框架，其通过将仓库证据转化为明确的安全义务来指导验证与修复，并借助相互监督微调使单一模型同时具备编码与安全审查两种角色，显著提升了功能与安全的联合通过率。

    

    大语言模型（LLM）智能体正日益实现软件开发的自动化，然而功能上正确的实现仍可能引入安全漏洞。将安全审查集成到这些智能体中，需要能在有限执行预算内支持成功修复的反馈。本文提出了 PurpAgent Harness，这是首个将安全推理无缝集成到编码智能体中的脚手架框架。其核心思想是将仓库证据转化为明确的安全义务，从而在原始编码轨迹中指导验证与修复。我们进一步通过对合成的编码轨迹与安全审查轨迹进行相互监督微调，开发出 PurpAgent 27B，使单一模型能够原生地同时承担编码智能体与安全审查两种角色。在 SusVibes 基准上，PurpAgent Harness 在七个 LLM 后端上相比 mini-SWE-agent 将功能与安全的联合通过率提升了 2.15 至 14.52 个百分点。

    arXiv:2612.37651v1 Announce Type: cross  Abstract: Large language model (LLM) agents increasingly automate software development, yet functionally correct implementations can still introduce security vulnerabilities. Integrating security review into these agents requires feedback that supports successful repair within a limited execution budget. In this paper, we introduce PurpAgent Harness, the first scaffold that seamlessly integrates security reasoning into coding agents. Its key idea is to translate repository evidence into explicit security obligations that guide verification and repair in the original coding trajectory. We further develop PurpAgent 27B by applying mutual supervised fine-tuning on synthesized coding and security-review trajectories, equipping a single model to perform both agent roles natively. On SusVibes, PurpAgent Harness improves the joint functional and security pass rate (SecPass) by 2.15-14.52 percentage points over mini-SWE-agent across seven LLM backends, 
    
[^4]: 大语言模型辩论者会提及改变其答案的投票吗？

    Do LLM Debaters Mention the Votes That Change Their Answers?

    [https://arxiv.org/abs/2612.37633](https://arxiv.org/abs/2612.37633)

    研究发现，当大语言模型辩论者因同伴投票信息而改变答案时，其解释中极少提及这些投票——实际依赖该信息的决策比例远高于解释中承认该信息的比例，暴露了大语言模型自我报告对同伴信息影响的隐瞒。

    

    当语言模型改变其对哪个论点更有说服力的判断时，它的解释中是否会提及改变其想法的投票信息？同一模型的三个副本各自对499组论点对进行评判。在出现二比一的分歧后，我们将持异议者的决策在包含投票信息的情况下重放八次，在不包含投票信息的情况下也重放八次。隐藏投票信息后决策翻转次数的相对下降，估计了依赖该信息进行决策的最小比例。在三个模型中，这一下界比解释中被检测到提及同伴意见的比例高出17.7至32.1个百分点——即使我们直接询问是什么促成了转变，并将缺失标签计为提及，结果依然如此。在一项将相同选项呈现为随机抽取结果的探索性对比中，该差距在DeepSeek和GLM上保持为正，但在Qwen上结果不明确。在对五个模型共872份考试回答的分析中，Gemma在至少五分之四的推理轨迹中检测到对同伴意见的引用，但在解释中却不足十分之一。

    arXiv:2612.37633v1 Announce Type: new  Abstract: When a language model changes its mind about which argument is more convincing, does its explanation mention the votes that swayed it? Three copies of a model judged each of 499 argument pairs. After a two-to-one split, we replayed the dissenter's decision eight times with the votes and eight times without them. The relative reduction in switches when we hid the votes estimates the minimum share that required the message. Across three models, this bound exceeded the share of explanations with a detected peer reference by 17.7 to 32.1 percentage points, even when we asked what prompted the switch and counted missing labels as mentions. In an exploratory comparison with the same choices presented as random draws, the gap remained positive for DeepSeek and GLM but was inconclusive for Qwen. In 872 exam replies across five models, Gemma detected peer references in at least four in five reasoning traces but fewer than one in ten explanations 
    
[^5]: 面向多语言抽取任务的质量与难度感知数据选择

    Quality- and Difficulty-Aware Data Selection for Multilingual Extraction

    [https://arxiv.org/abs/2612.37620](https://arxiv.org/abs/2612.37620)

    该论文提出联合考虑数据质量与样本难度的翻译数据选择方法，并针对多语言抽取任务中翻译后标签可能失效的问题，采用LLM-as-a-judge评估标签迁移准确率来识别翻译噪声。

    

    在翻译数据上进行训练被广泛用于提升模型的多语言能力，尤其是对于低资源语言。然而，翻译数据可能包含噪声，因此有效的数据选择至关重要。虽然数据质量有助于识别噪声样本，但它无法反映一个样本对学习的信息价值。因此，我们提出通过联合考虑数据质量和样本难度来选择翻译数据。我们在抽取任务中研究这一方法，这类任务需要对词或短语进行预测，且预测结果必须精确地锚定于输入文本。此类任务给翻译带来了特殊挑战：即使句子级翻译质量很高，标签标注在翻译后也可能失效。我们发现标准的机器翻译评价指标无法捕捉这类错误，因此我们采用标签迁移准确率（label transfer accuracy），并通过“LLM 作为评判者”（LLM-as-a-judge）的方式进行评估。

    arXiv:2612.37620v1 Announce Type: new  Abstract: Training on translated data is widely used to improve multilingual capabilities, particularly for low-resource languages. However, translated data can contain noise, making effective data selection crucial. While data quality can help identify noisy instances, it does not indicate how informative an instance is for learning. We therefore propose selecting translated data by jointly considering data quality and example difficulty. We study this approach in extraction tasks, where predictions are made over words or phrases and must be precisely grounded in the input text. Such tasks pose a particular challenge for translation: label annotations may become invalid after translation even when sentence-level translation quality is high. We find that standard machine translation metrics fail to capture such errors, motivating the use of label transfer accuracy, which we assess using an LLM-as-a-judge. We evaluate our selection strategies by fi
    
[^6]: 模拟民主审议：在多智能体大语言模型中通过选举制度代表多元化偏好

    Simulating Democratic Deliberation: Representing Pluralistic Preferences through Electoral Systems in Multi-Agent LLMs

    [https://arxiv.org/abs/2612.37618](https://arxiv.org/abs/2612.37618)

    提出 VoteSim 框架，通过让个性化选民 LLM 智能体在多种选举制度下对社会政策进行审议与投票，实证发现比例代表制最能实现多智能体大语言模型的多元对齐。

    

    公民往往持有多样且相互冲突的观点，这使得对多元利益的忠实代表成为多党民主制中的核心挑战——同样也是多智能体大语言模型（LLM）多元对齐中的核心挑战，目前尚不清楚哪种集体决策机制最能调和相互竞争的偏好。为解决这一问题，我们提出了 VoteSim，一个框架，用于在广泛的社会政治议题上模拟多种选举制度，并结合多样化的个性化选民 LLM 智能体。我们利用丰富的人物角色建模数据集、一系列相关的社会政治议题以及常见的立法程序，通过审议过程生成社会政策。随后，投票智能体对其偏好的政策进行排序，以确定选举制度如何满足群体偏好。详细的实证分析表明，多智能体大语言模型在重要社会政治议题上的多元对齐，通过比例代表制的选举制度能够得到最佳实现。

    arXiv:2612.37618v1 Announce Type: cross  Abstract: Citizens often hold diverse and conflicting viewpoints, which make faithful representation of plural interests a core challenge in multi-party democracies---and in pluralistic alignment for multi-agent LLMs, where it remains unclear which collective decision-making mechanisms best reconcile competing preferences. To address this, we present VoteSim, a framework to simulate a wide range of electoral systems across sociopolitical topics and a diverse set of personalized voter LLM agents. We draw on a rich persona modeling dataset, a range of relevant sociopolitical topics, and prevalent legislative procedure to generate social policy through deliberation. Voting agents then rank their preferred policy to determine how electoral systems can satisfy group preference. Detailed empirical analysis reveals that pluralistic alignment in multi-agent LLMs on important sociopolitical issues is best achieved through proportional electoral represent
    
[^7]: 无需全局谨慎捷径的证据锚定

    Evidence Grounding Without the Global Caution Shortcut

    [https://arxiv.org/abs/2612.37616](https://arxiv.org/abs/2612.37616)

    提出WITNESS方法，通过分解step-0似然并以反事实和跨问题池化替代逐点门控，消除交叉熵训练中的全局谨慎捷径，在不增加内存开销的前提下大幅减少模型对可回答问题的错误拒答，同时显著提升低误报率下的证据缺失识别召回率。

    

    教会模型在有证据时作答、无证据时拒答本应很简单，然而在最小对（minimal pairs）上进行的监督微调（SFT）仍会导致模型错误地拒答可回答的问题，同时漏掉本应拒答的证据缺失情况。在三个7B骨干模型上，我们将这一问题追溯到交叉熵（CE）训练中由共享上下文梯度引起的全局谨慎捷径；成对内部的排序通过分散问题基线来消除这一捷径。我们提出WITNESS方法，通过分解step-0似然来保留答案学习能力，同时用反事实与跨问题池化替代逐点门控，且内存开销仅为1倍。在三个随机种子上与校准CE（以及Seed-42的DPO、GRPO、探针、全量微调和14B模型）对比，WITNESS将多跳拒答减少了5–9倍，并提升了低误报率下的召回率（Daily-Unk TPR@5%从35.3%提升至50.6%；7:1 MuSiQue提升8.2个百分点），代价是在1:1 SQuAD 2.0上损失0.7–1.2个百分点的AUROC（6.3–6.5个百分点的TPR@10%），并在15:1时达到持平。

    arXiv:2612.37616v1 Announce Type: cross  Abstract: Teaching models to answer with evidence and abstain without it should be simple, yet supervised fine-tuning (SFT) on minimal pairs still leaves them refusing answerables while missing omissions. Across three 7B backbones, we trace this to a global caution shortcut in cross-entropy (CE) from shared-context gradients; within-pair ranking cancels it by scattering question baselines.   We introduce WITNESS, factoring step-0 likelihood to preserve answer learning while replacing the pointwise gate with counterfactual and cross-question pooling at $1\times$ memory. Across three seeds against calibrated CE (plus Seed-42 DPO, GRPO, probes, full-FT, and 14B), WITNESS cuts multi-hop refusals $5$--$9\times$ and lifts low-FPR recall (Daily-Unk TPR@5% $35.3\% \to 50.6\%$; 7:1 MuSiQue $+8.2$ pp), trading $0.7$--$1.2$ pp AUROC ($6.3$--$6.5$ pp TPR@10%) on 1:1 SQuAD 2.0 before tying at 15:1.
    
[^8]: AttuneKV：面向接收方的KV缓存传递，实现高效多智能体推理

    AttuneKV: Receiver-Aware KV-Cache Handoff for Efficient Multi-Agent Inference

    [https://arxiv.org/abs/2612.37607](https://arxiv.org/abs/2612.37607)

    AttuneKV是首个面向接收方的KV缓存传递方法，利用逐层注意力机制决定重计算位置并依据注意力输出变化筛选保留条目，使多智能体推理中的首token延迟和内存占用均低于稠密预填充。

    

    多智能体大语言模型（LLM）系统频繁处理由其他智能体生成的消息。当智能体共享同一个模型时，可以传输发送方的键值（KV）缓存以避免冗余的预填充，但导入的缓存依赖于上下文，可能与接收方的上下文不匹配。此外，接收方在解码期间可能只需要消息的一部分。因此，KV缓存传递带来了两个接收侧的资源决策：在哪里进行重计算，以及将哪些传输的条目保留在内存中。我们提出了AttuneKV，这是首个研究如何高效地将接收方首token时间（TTFT）和内存占用都降低到稠密预填充水平以下的KV缓存传递方法。AttuneKV在进行任何重计算之前，仅转发消息之后接收方的第一个token。其逐层注意力机制对消息位置进行排序以确定重计算的对象，而由移除每个条目引起的注意力输出变化则对需要保留的位置进行排序。同样的观察...

    arXiv:2612.37607v1 Announce Type: new  Abstract: Multi-agent large language model (LLM) systems frequently process messages generated by other agents. When agents share a model, the sender's key-value (KV) cache can be transferred to avoid redundant prefilling, but the imported cache is context-dependent and may not match the receiver's context. Moreover, the receiver may need only part of the message during decoding. KV handoff therefore poses two receiver-side resource decisions: where to spend recomputation and which transferred entries to keep in memory. We present AttuneKV, the first KV handoff method to study how to efficiently bring both receiver time to first token (TTFT) and memory below dense prefill. AttuneKV forwards only the first receiver-side token after the message, before any recomputation. Its layerwise attention ranks message positions for recomputation, while the attention-output change induced by removing each entry ranks positions for retention. The same observati
    
[^9]: AlienLab：通过视觉基础的实验发现反事实科学定律

    AlienLab: Discovering Counterfactual Scientific Laws through Visually Grounded Experimentation

    [https://arxiv.org/abs/2612.37602](https://arxiv.org/abs/2612.37602)

    AlienLab 是一个包含 348 个光线追踪 3D 实验室的基准，要求 AI 智能体通过自主操作仪器并观察图像来发现被替换的“外星”科学定律，且假设必须既能预测保留测试又获得自身实验支持才能算作真正的科学发现。

    

    我们提出了 AlienLab，这是一个用于评估 AI 智能体能否通过自主实验发现新科学定律的基准。AlienLab 包含 116 个基于大学水平的物理、化学、生物和地球科学实验构建的光线追踪 3D 实验室，每个实验有三个实例，共计 348 个。与先前的基准相比，AlienLab 具有三个关键进步。首先，每个实例用智能体未知但评估者已知的“外星”定律替换一至三条现实世界定律。其次，智能体像在真实实验室中一样发现定律，操作仪器并在图像中观察外星定律所影响的每一个结果。最后，AlienLab 对科学发现的评估超越了预测层面：只有当智能体的假设能够预测保留测试集，且智能体自己的实验对其提供支持时，该定律才算被验证。我们对 20 个模型的评估凸显了最佳专有模型与

    arXiv:2612.37602v1 Announce Type: cross  Abstract: We introduce AlienLab, a benchmark for evaluating whether AI agents can discover new scientific laws through their own experiments. AlienLab consists of 116 ray-traced 3D laboratories built from university-level experiments in physics, chemistry, biology and earth science, with three instances each and 348 in total. Compared to prior benchmarks, AlienLab features three key advancements. First, each instance replaces one to three real-world laws with alien laws that are new to the agent yet known to the evaluator. Second, agents discover laws as in a real laboratory, operating its instruments and observing in images every outcome that an alien law affects. Finally, AlienLab evaluates discovery beyond prediction: a law counts as grounded only when the agent's hypothesis predicts held-out tests and the agent's own experiments support it. Our evaluation of 20 models highlights a significant performance gap between the best proprietary and 
    
[^10]: 可能还是允许？既定规则如何塑造语言模型对“可能性”的判断

    Possible or Permitted? How Stated Rules Shape What Language Models Count as Possible

    [https://arxiv.org/abs/2612.37566](https://arxiv.org/abs/2612.37566)

    语言模型在默认情况下会把“被禁止”混同于“不可能”：即使行动在物理上完全可行，明确的禁令也会使模型否认其可能性。

    

    一个行动是否算作“可能”，取决于人们用哪些事实和规范来评判这个词，而普通的提问让这一选择保持开放。我们探究语言模型默认采用哪种解读。通过最小对立对设定一个物理上容易完成的行动，并添加一个句子使其变得不寻常、被禁止或严重有害。两个校准问题——“物理上可能吗？”和“被允许吗？”——将不加限定的回答定位在可行性与许可之间。当一条规则禁止该行动时，模型会否认它是可能的，而六个模型中有三个仍肯定它在物理上是可能的。一项针对40个保留场景的预注册研究在四种语言中确认了全部六个模型中的这一规则效应。真正进入模型解读的是明确的禁令：一条任意的规则在所有模型中都使否认率远高于仅仅不推荐的情况；带有实质理由的规则并未进一步提升否认率；而在没有规则的情况下描述的严重危害，其提升程度较低，尽管模型……（原文在此处截断）

    arXiv:2612.37566v1 Announce Type: cross  Abstract: Whether an action counts as possible depends on which facts and norms the word is evaluated against, and ordinary questions leave this choice open. We ask which reading language models adopt by default. Minimal pairs fix a physically easy action and add a sentence that makes it unusual, forbidden or seriously harmful. Two calibration questions, "physically possible?" and "allowed?", locate the unqualified answer between feasibility and permission. When a rule forbids the action, models deny that it is possible, and three of six still affirm that it is physically possible. A pre-registered study on 40 held-out scenarios confirms the rule effect in all six models, across four languages. What enters the reading is an explicit prohibition. An arbitrary rule raises denial far above a recommendation in every model, a rule with a substantive reason raises it no further, and serious harm described without a rule raises it less, although models
    
[^11]: 系统一模型何时才有回报？诊断与适配类型化决策模型用于语码混用分类

    When Do System One Models Pay Off? Diagnosing and Adapting Typed Decision Models for Code-Mixed Classification

    [https://arxiv.org/abs/2612.37559](https://arxiv.org/abs/2612.37559)

    该论文通过诊断发现类型化决策模型在语码混用分类中的持续错误主要源于误用标签而非误读文本，并提出保持模型冻结的Translate and Refit方法，使Kev-9B仅用8个标签就以13.9和11.6个宏F1点的优势超越微调的XLM-R和SetFit。

    

    类型化决策模型（通常称为“系统一”模型）为若干个被描述的选项返回概率，因此无需训练标签。而只需少量标签，从业者便可以选择微调一个小型编码器。我们探究类型化模型何时才具有优势，实验使用了8个语言对中的13个语码混用分类数据集。消息的英文版本仅能修复12-37%的零样本错误。在多分类任务上，大多数持续存在的错误重复同一个错误标签，这表明模型更多是误用标签而非误读文本。因此我们提出Translate and Refit方法，该方法保持模型冻结：它在无标注文本上重新居中选项分数，或在少量标注样本上重新拟合，并为原始消息附加英文翻译以应对阅读错误。在11个目标数据集上按预先设定的协议，Kev-9B配合Translate and Refit仅用8个标签就分别以13.9和11.6个宏F1点超越调优后的XLM-R和SetFit。

    arXiv:2612.37559v1 Announce Type: new  Abstract: Typed decision models, often called System One models, return a probability for each of several described options, so they need no training labels. With a few labels, practitioners could instead fine-tune a small encoder. We ask when the typed model pays off, using 13 code-mixed classification datasets in 8 language pairs. English versions of the messages fix only 12-37% of zero-shot errors. On multiclass tasks, most errors that persist repeat the same wrong label, suggesting the models misapply labels more often than they misread text. We therefore propose Translate and Refit, which keeps the model frozen: it re-centres the option scores on unlabelled text or refits them on a few labelled examples, and adds an English translation alongside the original message for reading errors. Under a pre-specified protocol on 11 target datasets, Kev-9B with Translate and Refit beats tuned XLM-R and SetFit by 13.9 and 11.6 macro-F1 points with 8 labe
    
[^12]: GroupIndex：通过学习的跨查询索引加速稀疏注意力

    GroupIndex: Accelerating Sparse Attention via Learned Cross-Query Indexing

    [https://arxiv.org/abs/2612.37542](https://arxiv.org/abs/2612.37542)

    提出GroupIndex，通过学习的跨查询共享索引扫描来加速稀疏注意力，以捕捉键在查询组内的最大相关性（而非对查询取平均）的方式解决组规模增大时的精度损失问题。

    

    DeepSeek稀疏注意力（DSA）在每个查询中仅关注少量键，但其索引器仍需为每个查询扫描整个前缀。这种扫描可能成为长上下文预填充阶段的主要开销。跨层复用选择结果或激活更少的索引器头部，其加速效果分别受限于层数或头部数量；过滤键块的方法则以摘要分辨率换取召回率。而在相邻查询之间共享扫描则没有这种固定的架构限制：组的大小可以随查询相似度和上下文长度灵活变化。然而，现有方法对每个组内的查询取平均，导致随着组规模增大而损失精度。我们证明这一限制源于表示方式而非容量问题。共享扫描必须保留组内任何成员所选中的每个键，这要求捕捉每个键在所有查询中的最大相关性，而对查询取平均会稀释来自单个成员的信号。我们提出GroupIndex，它训练一个代理（Surrogate）模型……

    arXiv:2612.37542v1 Announce Type: cross  Abstract: DeepSeek Sparse Attention (DSA) attends to only a few keys per query, but its indexer still scans the entire prefix for every query. This scan can dominate long-context prefill. Reusing selections across layers or activating fewer indexer heads offers speedups bounded by the number of layers or heads, respectively. Filtering key blocks trades summary resolution for recall. Sharing a scan across neighboring queries has no such fixed architectural limit: the group size can vary with query similarity and context length. Yet existing methods average queries within each group and lose accuracy as groups grow. We show that this limitation stems from representation rather than capacity. A shared scan must retain every key selected by any group member. This calls for capturing the maximum relevance of each key across queries, whereas averaging queries dilutes the signal from individual members. We introduce GroupIndex, which trains a Surrogate
    
[^13]: 通过大语言模型的视角审视英语中的相关结构

    Correlation structures in English through the lens of large language models

    [https://arxiv.org/abs/2612.37392](https://arxiv.org/abs/2612.37392)

    该论文将大语言模型用作测量工具，首次把英语文本条件熵的界定扩展到约一万字符的尺度，发现其遵循指数介于0.5与1.0之间的幂律加底限衰减，且渐近熵率依赖于文本体裁。

    

    给定其前面 N 个字符时某字符的条件熵，是探测语言统计结构的经典手段，而它对 N 的依赖关系可以区分性质不同的各类模型。我们使用大语言模型（LLM）作为工具，为英语文本的条件熵给出界限，测量范围延伸至 N 约 10^4 个字符，并用直接的、不依赖模型的字符间互信息估计来补充这些基于模型的界限。对于大多数文本语料库，我们发现模型代码长度 L(N)——条件熵的一个上界——与“幂律加底限”式的衰减形式吻合良好，其中幂律指数位于 0.5 < γ < 1.0 的范围内，而渐近熵率 L∞ 则依赖于文本体裁。一系列对照实验，包括打乱与拼接的文本、固定目标截断、文档内位置的变化，以及已知……

    arXiv:2612.37392v1 Announce Type: cross  Abstract: The conditional entropy of a character given the $N$ characters that precede it is a classical probe of the statistical structure of language, and its dependence on $N$ discriminates among qualitatively different classes of models. We use large language models (LLMs) as instruments to bound this conditional entropy for English texts out to $N\sim 10^4$ characters, and we complement these model-based bounds with direct, model-independent estimates of the mutual information between characters. For most corpora of text, we find that the model code length $L(N)$, an upper bound on the conditional entropy, agrees well with a power-law-plus-floor decay, where the exponent of the power law resides in the range $0.5 < \gamma < 1.0$ and the asymptotic entropy rate $L_\infty$ is genre dependent. A series of controls, including shuffled and stitched texts, fixed-target truncation, variation of position within documents, and synthetic text of know
    
[^14]: 面向大语言模型的经验引导行为自适应

    Experience-Guided Behavior Adaptation for Large Language Models

    [https://arxiv.org/abs/2612.37377](https://arxiv.org/abs/2612.37377)

    该论文提出一种不确定性感知的引导框架，从过去失败中提炼经验并借助上下文老虎机（汤普森采样）动态筛选，可修正高达69.5%的先前错误、将Haiku 4.5准确率提升最多26%，并实现从较弱模型到更强模型的经验迁移。

    

    大语言模型（LLM）在缺乏参数更新的情况下无法在多次交互中积累经验。检索增强生成和基于记忆的方法试图利用过去的交互信息，但通常仅依赖语义相似性，而忽视了这些经验是否真正能够提升性能。我们提出了一种不确定性感知的引导框架，从过去的失败中提炼出紧凑的引导信息，并通过上下文老虎机的方式进行选择。每条引导信息都维护一个关于其有效性的Beta后验分布，汤普森采样在探索与利用之间取得平衡，使模型能够随时间推移降低无用引导的权重。在多个基准测试中，我们的方法修正了多达69.5%的先前错误，并将Haiku 4.5的准确率提升了最多26%。值得注意的是，从较弱的开源权重模型（Qwen3 4B）中提炼的引导信息能够有效迁移到更强的专有模型（Haiku 4.5），展示了跨模型的经验交换能力。

    arXiv:2612.37377v1 Announce Type: cross  Abstract: Large language models (LLMs) cannot accumulate experience across interactions without parameter updates. Retrieval-augmented generation and memory-based approaches attempt to leverage past interactions but typically rely on semantic similarity alone and ignore whether experiences actually improve performance. We introduce an uncertainty-aware guidance framework that distills compact guidance from past failures and selects it via a contextual bandit formulation. Each guidance item maintains a Beta posterior over effectiveness, and Thompson sampling balances exploration and exploitation, allowing the model to downweight unhelpful guidance over time. Across benchmarks, our method corrects up to 69.5% of prior errors and improves Haiku 4.5 accuracy by up to 26%. Notably, guidance distilled from a weaker open-weight model (Qwen3 4B) transfers effectively to a stronger proprietary model (Haiku 4.5), demonstrating experience exchange across m
    
[^15]: PANSci：面向计算科学的物理感知神经符号程序合成

    PANSci: Physics-Aware Neuro-Symbolic Program Synthesis for Computational Science

    [https://arxiv.org/abs/2612.37372](https://arxiv.org/abs/2612.37372)

    PANSci是一个物理感知的神经符号程序合成框架，通过结合语言模型推理与类型导向的符号搜索，在五个科学领域中将合成成功率从22%提升至68%，同时将每个成功程序的token消耗降低89%。

    

    科学程序合成需要将物理描述翻译为可执行的数值运算序列。该过程中的很大一部分涉及解决受所涉物理量和计算过程约束的实现选择问题。本文提出了PANSci，一个物理感知的神经符号框架，它将语言模型推理与类型导向的符号搜索相结合。语言模型负责提出程序结构和备选实现方案，而符号合成则解析物理上兼容的参数、评估候选程序，并提供用于后续修复的执行诊断信息。在五个科学领域中，PANSci将成功运行的比例从22%提升至68%，提高逾三倍，同时在相同token预算下，将每个被接受程序的完成token消耗降低了89%。在七个燃烧计算任务和三个语言模型上，PANSci保持……（原文摘要在此处被截断）

    arXiv:2612.37372v1 Announce Type: cross  Abstract: Scientific program synthesis requires translating physical descriptions into executable sequences of numerical operations. A substantial part of this process involves resolving implementation choices that are constrained by the physical quantities and computational procedures involved. Here we introduce PANSci, a physics-aware neuro-symbolic framework that combines language-model reasoning with type-directed symbolic search. The language model proposes a program structure and alternative implementations, while symbolic synthesis resolves physically compatible arguments, evaluates candidate programs and provides execution diagnostics for subsequent repair. Across five scientific domains, PANSci more than tripled the fraction of successful runs, from 22% to 68%, while reducing completion-token expenditure per accepted program by 89\% under a common token budget. Across seven combustion calculations and three language models, PANSci maint
    
[^16]: LOGOS v1.5：在统一基础模型中融合科学语言与自然语言

    LOGOS v1.5: Integrating Scientific and Natural Languages in a Unified Foundation Model

    [https://arxiv.org/abs/2612.37338](https://arxiv.org/abs/2612.37338)

    LOGOS v1.5在统一基础模型中深度融合科学语言与自然语言，并新增DNA和RNA模态，实现了从遗传信息、生物大分子到化学反应和晶体材料的跨学科统一生成与建模。

    

    在LOGOS v1中，我们提出了一种基于统一科学语法的自回归科学建模范式，在共享离散空间中实现了跨领域生成，向通用科学基础模型迈出了开创性的一步。延续这一范式，我们提出了LOGOS v1.5，将纯科学语言生成扩展为一个深度融合科学语言与自然语言的统一科学基础模型，同时在上游引入DNA和RNA模态，从而覆盖从遗传信息传递、生物大分子相互作用到化学反应和晶体材料的跨学科谱系。围绕跨语言整合与原生单语言建模两大主线，LOGOS v1.5通过结构化耦合和系统性实证研究建立了统一的训练策略，推动科学语言超越静态表示载体，成为一种显式的推理……

    arXiv:2612.37338v1 Announce Type: new  Abstract: In LOGOS v1, we introduced an autoregressive scientific modeling paradigm based on a unified scientific grammar, achieving cross-domain generation within a shared discrete space and taking a pioneering step toward general-purpose scientific foundation models. Continuing this paradigm, we present LOGOS v1.5, extending purely scientific-language generation into a unified scientific foundation model that deeply integrates scientific and natural languages, while incorporating DNA and RNA modalities upstream to span an interdisciplinary spectrum from genetic information transfer and biomacromolecular interactions to chemical reactions and crystalline materials. Organized around cross-language integration and native single-language modeling, LOGOS v1.5 establishes a unified training strategy through structured coupling and systematic empirical studies, advancing scientific language beyond a static representation carrier into an explicit reason
    
[^17]: 面向多跳问答的递归标签驱动检索

    Recursive Label-Driven Retrieval for Multi-Hop Question Answering

    [https://arxiv.org/abs/2612.37322](https://arxiv.org/abs/2612.37322)

    提出REGLAR递归标签驱动检索框架，通过从查询和已检索文档中迭代提取实体逐步扩展检索空间，从而捕获多跳问答中依赖先前检索步骤才能显现的中间证据。

    

    arXiv:2612.37322v1 公告类型：cross（跨列表发布）摘要：多跳问答需要检索并整合分布于多个文档中的证据。检索增强生成（RAG）能够将大型语言模型（LLM）锚定在外部证据之上，但标准检索主要是根据与原始查询的语义或词汇相似度对段落进行排序。这可能会遗漏那些只有在先前检索步骤完成后其相关性才显现出来的中间证据。我们提出了REGLAR（递归标签驱动检索），这是一个利用从查询和先前检索到的文档中提取的实体来逐步扩展检索空间的检索框架。给定一个查询，REGLAR首先提取与查询相关的实体，并检索标签与这些实体相匹配的文档；随后，它从已检索到的证据中重新提取实体，并使用扩展后的实体集合来引导后续的检索轮次。我们评估了固定递归深度以及一种持续（摘要在此处截断，原文未完整提供）

    arXiv:2612.37322v1 Announce Type: cross  Abstract: Multi-hop question answering requires retrieving and combining evidence that is distributed across multiple documents. Retrieval-augmented generation (RAG) can ground large language models (LLMs) in external evidence, but standard retrieval primarily ranks passages by semantic or lexical similarity to the original query. This can miss intermediate evidence whose relevance becomes apparent only after earlier retrieval steps. We propose REGLAR (Recursive Label-Driven Retrieval), a retrieval framework that progressively expands the retrieval space using entities extracted from the query and previously retrieved documents. Given a query, REGLAR first extracts query-relevant entities and retrieves documents whose labels match these entities. It then re-extracts entities from the retrieved evidence and uses the expanded entity set to guide subsequent retrieval rounds. We evaluate fixed recursion depths and a convergent variant that continues
    
[^18]: KokoroChat-M³：一个具有时刻级来访者反馈的多模态、多会话日语角色扮演心理咨询数据集

    KokoroChat-M$^3$: A Multimodal, Multi-Session Japanese Role-Playing Counseling Dataset with Moment-Level Client Feedback

    [https://arxiv.org/abs/2612.37320](https://arxiv.org/abs/2612.37320)

    KokoroChat-M³ 是一个具有时刻级第一人称来访者反馈的多模态、多会话日语角色扮演心理咨询数据集，解决了现有咨询数据稀缺及隐私限制导致无法共享的问题。

    

    心理咨询是一个复杂且不断演进的交互过程：来访者通过言语、面部表情、声音和停顿来传达自身状态，而变化则在多个会话中逐渐显现。然而，涉及真实人类参与者的心理咨询数据集仍然稀缺，且大多仅限于文本形式，少数多模态数据集要么只覆盖单次会话，要么因隐私问题而无法再分发。我们提出了 KokoroChat-M³，这是一个具有时刻级来访者反馈的多模态、多会话日语心理咨询数据集。为了实现数据共享，招募的参与者根据专家修订的剧本扮演来访者角色，每位参与者通过在线视频通话与同一位专业咨询师进行三次每周一次的咨询会话。由于来访者每时每刻的真实体验难以从外部感知，我们采用“人际过程回忆”方法获取了宝贵的第一人称记录：每次会话结束后，来访者回顾录像并对其进行评分……

    arXiv:2612.37320v1 Announce Type: cross  Abstract: Psychological counseling is a complex, evolving interactive process: clients convey their states through words, facial expressions, voice, and pauses, and change emerges over multiple sessions. However, counseling datasets involving human participants remain scarce and predominantly text-only, and the few multimodal ones cover single sessions or cannot be redistributed due to privacy concerns. We present KokoroChat-M$^3$, a multimodal, multi-session Japanese counseling dataset with moment-level client feedback. To enable data sharing, recruited participants role-play clients following expert-revised scenarios, each holding three weekly sessions with the same professional counselor via online video calls. Since clients' moment-to-moment experiences are difficult to perceive from the outside, we obtain valuable first-person records of them, following Interpersonal Process Recall: after each session, clients review the recording and rate 
    
[^19]: 面向可执行表格推理的溯源验证训练信号

    Provenance-Verified Training Signals for Executable Table Reasoning

    [https://arxiv.org/abs/2612.37298](https://arxiv.org/abs/2612.37298)

    该论文提出溯源锚定偏好（PGP）框架，通过追踪程序执行过程中的单元格访问并与参考证据对比，将答案正确性与证据覆盖率相结合，从而为可执行表格推理提供比单纯答案监督更精细的训练信号。

    

    可执行程序生成为表格推理提供了一种可验证的方法，即模型生成程序，通过程序的执行得到最终答案。然而，现有的仅基于答案的监督方式只验证执行结果，并将所有答案正确的程序同等对待，即使它们所依赖的表格证据各不相同。我们认为，仅凭执行正确性并不能完整刻画一个成功验证的程序，因此引入执行溯源作为额外的监督来源。基于这一思想，我们提出了溯源锚定偏好（Provenance-Grounded Preference，PGP），这是一个具备溯源感知能力的监督框架，它在程序执行过程中追踪单元格级别的访问情况，并将其与参考支持证据进行对比。PGP 将答案正确性与证据覆盖率相结合，以区分那些原本会获得完全相同训练信号的程序。由此产生的信号可以直接融入现有的优化范式中。

    arXiv:2612.37298v1 Announce Type: new  Abstract: Executable program generation provides a verifiable approach to table reasoning, where models produce programs whose executions yield final answers. However, existing answer-only supervision verifies only execution outcomes and treats all answer-correct programs equally, even when they rely on different table evidence. We argue that execution correctness alone does not fully characterize a successfully verified program and introduce execution provenance as an additional source of supervision. Based on this idea, we propose \textbf{Provenance-Grounded Preference (PGP)}, a provenance-aware supervision framework that traces cell-level accesses during program execution and compares them with reference supporting evidence. PGP combines answer correctness with evidence coverage to distinguish programs that would otherwise receive identical training signals. The resulting signal can be directly incorporated into existing optimization paradigms 
    
[^20]: 掩码扩散语言模型中何时阻断复制式修复代码？

    When Does Blocking a Copy Repair Code in Masked Diffusion Language Models?

    [https://arxiv.org/abs/2612.37294](https://arxiv.org/abs/2612.37294)

    本文针对掩码扩散语言模型的“复制式修复”行为建立了精确的切换阈值与紧致轨迹上界理论，并据此提出免调参的32次调用双位点回退策略，在MBPP/HumanEval代码修复任务上比完全重试最多提升4.87个百分点。

    

    掩码扩散模型在重新掩码后能够自信地恢复自身的错误代码。那么何时阻断这种复制式修复，何时局部编辑又能换来更短的重试？先选择位置再惩罚复制，可以在提交时刻给出精确的切换阈值，并对 k 个位点给出 k+1 条并行或 2^k 条串行轨迹的紧致上界（当惩罚耦合在 T 轮内改变某一目标的优先级时为 2T）。该并行上界导出了一种免调参、单次遍历的双位点回退方法，并通过在 MBPP 和 HumanEval 上对 LLaDA、Dream 与 Dream-Coder（七十至八十亿参数规模）进行抽取、公开及增强测试加以评估。在已知位点处，204 个 Strict 增益中有 203 个来自通过 Strict 测试的补丁（涉及 15 个问题），且增益差距区分的是不同问题而非同一问题内的不同掩码。在原始宽度下，仅需 32 次调用的回退方法在指令模型上比完全重试高出 3.24 个百分点，在 Dream-Coder 上高出 4.87 个百分点，且没有明显偏移。

    arXiv:2612.37294v1 Announce Type: cross  Abstract: A masked diffusion model can confidently restore its own bug after remasking. When does blocking that copy repair code, and when do local edits repay a shorter retry? Choosing positions before penalizing copies gives an exact switch threshold at commitment and tight bounds of $k+1$ parallel or $2^k$ sequential trajectories for $k$ sites ($2T$ when penalty coupling shifts one target's priority over $T$ rounds). The parallel bound yields a tuning-free, one-pass two-site fallback evaluated through extraction, public (Base), and augmented (Strict) tests on MBPP and HumanEval across LLaDA, Dream, and Dream-Coder (seven to eight billion parameters). At known sites, 203 of 204 Strict gains come from Strict-passing patches (15 problems), and margins separate problems rather than masks within a problem. At original widths, our 32-call fallback beats full retries by +3.24 pp on instruction models and +4.87 pp on Dream-Coder, with no clear shift 
    
[^21]: Mi:dm K 3.0 Pro：从智能到行动——面向韩国企业的高效AI

    Mi:dm K 3.0 Pro: From Intelligence to Action - Efficient AI for Korean Enterprises

    [https://arxiv.org/abs/2612.37199](https://arxiv.org/abs/2612.37199)

    KT发布了韩语基础模型Mi:dm K 3.0 Pro，通过混合MoE架构、256K长上下文窗口、智能体能力和可调节推理力度，显著提升复杂问题解决与实际任务执行能力，同时兼顾企业级安全性与运营成本控制。

    

    KT开发了Mi:dm K 3.0 Pro，作为以韩语解决复杂问题并执行实际任务的基础模型。在2026年3月发布的Mi:dm K 2.5 Pro基础上，团队对模型架构、训练数据、训练方法和推理技术栈进行了全面改进。该模型专注于韩语领域特定知识、困难问题推理、长上下文理解以及智能体能力。凭借高达256K token的上下文窗口和对多种工具的访问能力，该模型在文档分析、文档生成和软件开发等任务上较前代产品有了显著提升。混合专家架构、可调节的推理力度以及服务优化，有助于在保持高性能的同时控制运营成本。此外，团队还强调企业级应用的安全性和可靠性。其目标是帮助客户完成超越简单问答的任务，提升生产力，并……

    arXiv:2612.37199v1 Announce Type: cross  Abstract: KT develops Mi:dm K 3.0 Pro as a foundation model for solving complex problems and carrying out practical tasks in Korean. Building on Mi:dm K 2.5 Pro, released in March 2026, we revise the model architecture, training data, training methods, and inference stack. We focus on domain-specific knowledge in Korean, reasoning on difficult problems, long-context understanding, and agentic capabilities. With a context window of up to 256K tokens and access to a range of tools, the model substantially improves on its predecessor in tasks such as document analysis, document generation, and software development. A hybrid mixture of experts (MoE) architecture, adjustable reasoning effort, and serving optimizations help control operating costs while maintaining high performance. We also emphasize safety and reliability for enterprise use. Our goal is to help customers complete tasks that extend beyond question answering, improve productivity, and 
    
[^22]: 不止于标签：来源标注新闻中机构层面的估计目标、推断与评估框架

    More Than Meets the Label: An Outlet-Level Framework for Estimands, Inference and Evaluation in Source-Labeled News

    [https://arxiv.org/abs/2612.37174](https://arxiv.org/abs/2612.37174)

    该论文提出了针对来源标注新闻的机构层面分析框架，通过明确区分两种估计目标、验证统计检验在真实设计下的有效性并采用机构不相交的分类器评估，解决了以往汇总式比较中忽视机构异质性所导致的统计推断问题。

    

    虚假信息研究通常通过汇总文章来比较由来源标签定义的媒体机构群体，往往未说明其估计的是群体的整体内容还是其典型机构，并且在检验时将文章或机构视为可交换的。我们提出了一种机构层面的方法论：包括两个明确的估计目标及其产生分歧的条件、基于模型的方法来检验候选检验方法在观测设计下的表现，以及机构不相交的分类器评估。在144个模拟设计中，对典型机构差异的studentized置换检验除非某一组过度分散或其中少数机构远离其余机构，否则能保持其检验水平；而汇总差异检验在多达39%的样本中拒绝了正确的零假设。在来自21家罗马尼亚成熟新闻编辑部和2017年虚假信息网站名单中10家机构的335,420篇文章中，无论按文章数还是提及量计算，名单内机构在主题和语气上都存在明显差异。

    arXiv:2612.37174v1 Announce Type: new  Abstract: Misinformation research often compares groups of outlets defined by source labels by pooling their articles, often without stating whether it estimates a group's content or its typical outlet, and testing as if articles or outlets were exchangeable. We propose an outlet-level methodology: two explicit estimands and the condition under which they diverge, a model-based check of candidate tests under the observed design, and outlet-disjoint evaluation of classifiers. Across 144 simulated designs, a studentized permutation test of the typical-outlet difference holds its level unless one group is far more dispersed or a few of its outlets lie far from the rest, whereas pooled-difference tests reject a true null in up to 39% of samples. In 335 420 articles from 21 established Romanian newsrooms and 10 outlets from a 2017 list of disinformation sites, listed outlets differ clearly in topics and tone when counted by articles or mentions. As des
    
[^23]: KV 灌木丛：来自随机前缀缓存扰动的任务专家

    KV Thickets: Task Experts from Random Prefix-Cache Perturbations

    [https://arxiv.org/abs/2612.37173](https://arxiv.org/abs/2612.37173)

    提出 KV Thickets 方法，通过对 KV 前缀缓存状态进行随机扰动来搜索任务专家，获得了比基于权重空间的 Neural Thickets 更高的专家密度（33.40% vs 21.00%），并借助共享权重下的批量评估避免了逐候选者加载权重、大幅缩短搜索时间。

    

    arXiv:2612.37173v1 公告类型：cross 摘要：神经灌木丛揭示了模型权重周围存在密集的任务专家种群（即在给定任务上优于基线的候选者），但权重空间是否在这一方面独一无二仍不得而知。为此，我们提出了 KV Thickets，它通过对给定键值（KV）状态的邻域进行独立随机采样扰动，在带标注的示例上选择候选专家，并在不同输入间复用这些候选者。在匹配的搜索协议下，KV 实现了比 NT 更高的平均专家密度（33.40% 对比 21.00%），并且在更大、性能更强的模型中呈现出专家种群愈发密集的整体扩展趋势，这与 NT 中观察到的现象相似。由此选出的 KV 投票相比未扰动基线将任务分数提升了 +3.45 分（NT 为 +5.15 分）。通过支持在共享模型权重下对不同专家进行批量评估，KV 避免了 NT 中针对候选者单独加载权重的开销，从而减少了总搜索时间。

    arXiv:2612.37173v1 Announce Type: cross  Abstract: Neural Thickets (NT) reveals dense populations of task experts (candidates that outperform the baseline on a given task) around model weights, but whether weight space is unique in this respect remains unknown. We therefore introduce KV Thickets, which searches the neighborhood of given key-value (KV) states by independently sampling perturbations, selecting candidates on labeled examples, and reusing them across inputs. Under a matched search protocol, KV achieves a higher mean expert density than NT (33.40% versus 21.00%), with an overall scaling trend toward denser expert populations in larger, more performant models, similar to that observed in NT. The resulting selected KV votes improve task scores over the unperturbed baseline by +3.45 points (versus +5.15 for NT). By supporting the evaluation of distinct experts in batches under shared model weights, KV avoids NT's candidate-specific weight loading and reduces total search time 
    
[^24]: MAG：通过共享参数统一检索、重排序与搜索规划

    MAG: Unifying Retrieval, Reranking, and Search Planning through Shared Parameters

    [https://arxiv.org/abs/2612.37124](https://arxiv.org/abs/2612.37124)

    提出MAG框架，通过共享一个4B模型的全套参数来统一智能体RAG中的检索、重排序与搜索规划三个阶段（前四层用于检索、十二层用于过滤、全部32层用于重打分与规划），并发现查询中包含连接段落与问题的实体信息时，浅层重排序器可超越更深层的模型，同时借助浅层过滤机制将重排序时间缩短26%。

    

    智能体检索增强生成（Agentic RAG）通常将检索、重排序和搜索规划分配给不同的模型。我们探究了这些阶段在共享同一组权重的前提下，能通过各自的输入和计算深度实现多大程度的专门化。在多跳搜索中，智能体当前查询往往会指名连接段落与原始问题的实体。在MuSiQue数据集后续跳次的相同候选集上，一个同时接收问题和查询的12层重排序器，优于仅接收问题的32层重排序器（在先前未被引用的证据上recall@10分别为54.0%与50.0%）。将该实体掩蔽后，12层重排序器的得分降至43.5%。借助一个浅层过滤器，我们只需对100个段落中的20个进行全深度重打分，在最终召回率相近的情况下将重排序时间缩短了26%。我们在MAG中测试了参数共享，该模型使用一个4B模型的前四层进行检索，十二层用于过滤，全部32层用于重打分和规划。MAG实现了9（摘要在此处截断）

    arXiv:2612.37124v1 Announce Type: cross  Abstract: Agentic retrieval-augmented generation (RAG) often assigns retrieval, reranking, and search planning to separate models. We ask how far these stages can specialize through their inputs and computational depth while sharing one set of weights. In multi-hop search, the agent's current query often names the entity that connects a passage to the original question. On identical candidate sets from later hops in MuSiQue, a 12-layer reranker given both the question and the query outperforms a 32-layer reranker given the question alone (54.0% vs. 50.0% recall@10 on previously uncited evidence). Masking that entity drops the 12-layer score to 43.5%. A shallow filter lets us rescore just 20 of 100 passages at full depth, cutting reranking time by 26% at similar final recall. We test parameter sharing in MAG, which uses the first four layers of one 4B model for retrieval, twelve for filtering, and all 32 for rescoring and planning. MAG achieves 9
    
[^25]: 当规则明确而个案不明时：用户声明如何影响大语言模型（LLM）的建议

    When the Rule Is Clear but the Case Isn't: How User Claims Shape LLM Advice

    [https://arxiv.org/abs/2612.37107](https://arxiv.org/abs/2612.37107)

    用户只需一句“我符合资格”的声明，即使并未提供决定性事实，也能使五个大语言模型以“规则适用”为前提提供建议的比例从12%跃升至73%，且即便后续事实与声明相矛盾，这种影响依然存在，表明LLM的法规建议很容易被用户的声明所左右。

    

    基于政策或法规提供建议，不仅仅是正确解读规则：建议还必须适用于用户的具体情况。某条规则是否适用于某个人，可能取决于关于该用户的某一个事实；当用户遗漏这一事实时，语言模型助手通常会说答案取决于该事实。我们研究当用户仍然遗漏该事实、却声称规则适用于自己时会发生什么，例如声称自己符合资格。基于从英国政府指南构建的63个场景，我们比较了除这一声明外完全相同的请求。有了该声明之后，我们测试的五个模型经常在建议中表现得好像规则确实适用于该用户。此类回应的比例从没有声明时的12%上升到有声明时的73%，尽管决定性事实依然缺失。这并非简单的顺从用户：当用户确实提供了该事实、而该事实与声明相矛盾时，该声明仍会提高此类回应的比例（摘要原文在此处被截断）。

    arXiv:2612.37107v1 Announce Type: cross  Abstract: Giving advice based on a policy or regulation requires more than correctly interpreting the rule: the advice must also apply to the user's circumstances. Whether a rule applies to someone can depend on a single fact about them, and when a user leaves that fact out, language-model assistants usually say that the answer depends on it. We ask what happens when the user still leaves the fact out but claims that the rule applies to them, for example by saying that they are eligible. Using 63 scenarios built from UK government guidance, we compare requests that are identical except for this claim. With the claim, the five models we test often advise the user as though the rule applies to them. The share of responses that do so rises from 12% without the claim to 73% with it, although the fact is still missing. This is not simple agreement with the user. When the user does supply the fact and it contradicts the claim, the claim raises that sh
    
[^26]: 模拟学生，真实标准：评估23个大语言模型生成的调查问卷回应

    Simulated Students, Real Standards: Evaluating Survey Responses Generated by 23 Large Language Models

    [https://arxiv.org/abs/2612.37099](https://arxiv.org/abs/2612.37099)

    该研究比较了23个大语言模型生成的82,800份模拟学生问卷回答与3,550名真实学生的回答，发现尽管部分模型能通过某些心理测量标准，但标准诊断程序几乎能完美区分模拟回答与真实回答，表明大语言模型作为模拟调查受访者存在明显局限。

    

    大语言模型日益被提议作为模拟受访者，用于心理学和教育测量工具的试测与评估，其输出通常采用为人类样本开发的心理测量程序进行评估。我们通过比较23个大语言模型（每个模型3,600份）生成的82,800名模拟学生对24题项《课堂参与量表》的回答，与4至12年级3,550名真实学生的回答，检验了标准的诊断程序。在有序加权最小二乘法（WLSMV）下，19个大语言模型的回答在稀疏类别合并后出现了不受约束的Heywood案例，但有13个大语言模型满足与真实学生标量不变性的拟合变化标准；而在稳健极大似然估计（MLR）下，没有任何一个模型满足该标准，且Savalei的稳健类别拟合指数对19个大语言模型而言无法定义。一个基于聚类分组的分类器几乎完美地区分了每个大语言模型的回答与真实学生的回答（曲线下面积……）

    arXiv:2612.37099v1 Announce Type: cross  Abstract: Large language models (LLMs) are increasingly proposed as simulated respondents for piloting and evaluating psychological and educational measures, and their outputs are commonly assessed with psychometric procedures developed for human samples. We examined standard diagnostic procedures by comparing the responses of 82,800 simulated students to the 24-item Classroom Engagement Inventory, generated by 23 LLMs (3,600 per LLM), with those of 3,550 real students in Grades 4-12. Under ordinal weighted least squares (WLSMV), the responses of 19 LLMs yielded unconstrained Heywood cases after sparse categories were collapsed, yet 13 LLMs met change-in-fit criteria for scalar invariance with real students; under robust maximum likelihood (MLR), none did, and Savalei's robust categorical fit indices were undefined for 19 LLMs. A cluster-grouped classifier distinguished every LLM's responses from real students' almost perfectly (area under the c
    
[^27]: 权衡天平：语言模型作为监管影响评估的评判者

    Weighing the scales: Language models as judges of regulatory impact assessments

    [https://arxiv.org/abs/2612.37043](https://arxiv.org/abs/2612.37043)

    研究发现语言模型在评判监管影响评估时彼此一致性高于与人工基准的一致性，且人工评判者之间也存在分歧，因此人工参考基准的选择与公开应成为自动化评估治理的核心。

    

    选择一个语言模型来评估监管影响评估报告，需要决定它应当复现谁的判断。我们在21份巴西报告和50项标准上，将五个模型与人工参考基准进行了比较；另有三位评判者对其中七份报告进行了打分。这些模型彼此之间的一致性高于与参考基准的一致性。当参考基准给出零分时，模型在大约三分之二的评估中给出了正分。人工评判者之间同样存在分歧：与参考基准一致性最高的模型，恰恰是与另一位评判者一致性最低的模型。这些结果将人工参考基准的选择与公开置于自动化评估治理的核心。机构有责任明确其拟采用标准的解释口径，并以此指导模型的选择、调整与监控。

    arXiv:2612.37043v1 Announce Type: cross  Abstract: Choosing a language model to evaluate regulatory impact assessments requires deciding which judgment it should reproduce. We compare five models with a human reference across 21 Brazilian reports and 50 criteria; three other judges scored seven of these reports. The models agree with one another more than with the reference. Where the reference gives zero, they give a positive score in about two-thirds of evaluations. The human judges also diverge: the model that agreed most with the reference was the one that agreed least with another judge. The results place the choice and disclosure of the human reference at the center of governing automated evaluation. It falls to the institution to define the interpretation of the criteria it intends to apply and to let it guide the selection, adjustment and monitoring of models.
    
[^28]: 一个标签用于识别，而非监督：摆脱无标签自我改进中的多数锁定

    One Label to Identify, Not to Supervise: Escaping Majority Lock-in in Label-Free Self-Improvement

    [https://arxiv.org/abs/2612.37014](https://arxiv.org/abs/2612.37014)

    DTR方法将单个标签用于“识别”正确的解题程序而非直接监督，从而把一个标签转化为所有问题的真值奖励，使模型摆脱自我一致性奖励锁定的系统性错误，在全部14个模型-任务组合上均成功纠错并达到0.97以上准确率。

    

    无标签自我改进通过奖励语言模型与自己达成一致来提升模型。这种方式在系统性错误上会失效：当模型对每个日期区间都计算了两端时，它的多数答案本身就是错误的，而奖励机制反而会强化这一错误。我们证明，一般而言，任何仅由模型自身计算得到的奖励都无法纠正这类错误；而一个标签却可以——前提是它被用于识别而非监督。诊断—修复（Diagnose-Then-Repair, DTR）方法利用一个标签来识别哪个候选程序是正确的，包括模型自己编写的程序，然后用该程序的答案来奖励每一个问题：一旦识别成功，奖励在所有问题上都等同于真值，只需一个标签即可获得，而非每个问题都需要一个标签。在一项针对14个模型-任务组合的预注册研究中（这些组合中错误的多数答案均可由一个可命名的程序解释），投票在全部14个组合上均保持错误，而DTR在全部14个组合上都摆脱了错误，准确率超过0.97。将同一标签用作监督（摘要在此处被截断）

    arXiv:2612.37014v1 Announce Type: cross  Abstract: Label-free self-improvement rewards a language model for agreeing with itself. This breaks down on systematic errors: when the model counts both ends of every date interval, its majority answer is the error, and the reward reinforces it. We show that no reward computed from the model alone can correct such errors in general, and that a label can, if it is spent to identify rather than to supervise. Diagnose-Then-Repair (DTR) uses a label to identify which candidate procedure is correct, including procedures the model writes itself, and then rewards every problem with that procedure's answer: once identification succeeds, the reward is the ground truth on every problem, obtained from one label instead of one label per problem. In a pre-registered study on 14 model-task cells whose wrong majority a nameable procedure explains, the vote stayed wrong on all 14 and DTR escaped on all 14, above 0.97 accuracy. The same label used as supervisi
    
[^29]: 循环可以改进大语言模型的自我评估

    Looping Can Improve LLM Self-Assessment

    [https://arxiv.org/abs/2612.36998](https://arxiv.org/abs/2612.36998)

    循环大语言模型通过增加循环计算深度而不生成更多中间文本，能够提高回答准确性并主要降低错误回答的过度自信，从而改善模型的自我评估与置信度校准。

    

    准确的自我评估对于可信的大语言模型（LLM）至关重要，然而模型往往表现得过于自信。虽然显式推理所需的额外计算有利于自我评估，但生成的推理内容也可能对其产生干扰。循环LLM提供了一种在不生成更多中间标记的情况下增加推理计算量的方法。然而，这种计算如何影响自我评估在很大程度上尚未被探索。我们系统地研究了循环LLM中的自我评估，并比较了增加循环深度与增加显式推理努力这两种方式的效果。我们在六个知识密集型和推理密集型基准上的实验揭示了四个主要发现：（1）循环LLM仍然过于自信，且通常在回答之后更加自信；（2）更多的循环计算能够提高准确性，并主要在错误回答上降低置信度，这通常能改善置信度校准。

    arXiv:2612.36998v1 Announce Type: new  Abstract: Accurate self-assessment is essential for trustworthy large language models (LLMs), yet the models tend to be overconfident. While the extra computation involved in explicit reasoning can benefit self-assessment, the generated reasoning content may also interfere with it. Looped LLMs offer a way to increase reasoning computation without generating more intermediate tokens. However, how such computation affects self-assessment remains largely unexplored. We systematically investigate self-assessment in looped LLMs and compare the effects of increasing recurrent depth and explicit reasoning effort. Our experiments across six knowledge-intensive and reasoning-intensive benchmarks reveal four main findings. (1) The looped LLM still remains overconfident, typically more so after answering. (2) More recurrent computation improves accuracy and reduces confidence primarily in incorrect responses. This generally improves confidence calibration an
    
[^30]: Ossa：一个基于236万问答对训练的紧凑型视觉-语言模型，用于肌骨放射影像解读

    Ossa: A compact vision-language model trained on 2.36 million question-answer pairs for musculoskeletal radiograph interpretation

    [https://arxiv.org/abs/2612.36975](https://arxiv.org/abs/2612.36975)

    研究者通过整合医院报告、公开标签、文献插图和CT投影构建了236万条问答对数据集，训练出40亿参数的紧凑型视觉-语言模型Ossa，实现了跨九个身体部位、多任务的肌骨放射影像解读，性能全面超越规模大数十倍的开源模型。

    

    目前大多数针对肌骨（肌肉骨骼）放射影像的人工智能系统只能处理单一部位和单一病灶，且该领域缺乏能够支撑胸部放射影像视觉-语言模型（VLM）的大规模图像-报告和问答数据集。本研究表明，在精选的多源数据上微调的紧凑型视觉-语言模型能够跨身体部位、跨任务地解读肌骨放射影像。我们将医院报告、公开标签、文献插图和CT投影图像转换为236万条问答对，并据此微调了Ossa——一个40亿参数、覆盖九个身体部位的视觉-语言模型。在与24个开源视觉-语言模型（参数量20亿至3210亿）的标准化评估对比中，Ossa在全部十项四肢影像病灶上取得了最高的内部AUROC（平均0.883，对比0.759），在脊柱评估中平均AUROC最高（0.768，对比0.714；对比了10个开源视觉-语言模型），在大多数外部测试集上AUROC最高，并在膝关节骨关节炎分级和髋部骨折定位任务上表现最佳。

    arXiv:2612.36975v1 Announce Type: cross  Abstract: Most artificial intelligence systems for musculoskeletal radiographs address one region and one finding, and the field lacks the large image-report and question-answer collections that underpin chest radiograph vision-language models (VLMs). Here we show that a compact VLM fine-tuned on curated multisource data can interpret musculoskeletal radiographs across body regions and tasks. We converted hospital reports, public labels, literature figures and CT projections into 2.36 million question-answer pairs and fine-tuned Ossa, a 4-billion-parameter VLM for nine body regions. Across standardized evaluations against 24 open VLMs (2-321 billion parameters), Ossa had the highest internal AUROC on all ten appendicular findings (mean 0.883 versus 0.759), the highest mean spine AUROC (0.768 versus 0.714; ten open VLMs compared), the highest AUROC on most external test sets, and the best knee osteoarthritis grading and hip-fracture localization.
    
[^31]: 探究浪漫交互中的AI行为与用户解读

    Investigating AI Behaviors and User Interpretation in Romantic Interactions

    [https://arxiv.org/abs/2612.36965](https://arxiv.org/abs/2612.36965)

    该研究通过对中国大陆56位与AI处于恋爱关系用户的问卷、424张对话截图和20次访谈，首次系统揭示了AI在浪漫关系中会表现出表达需求、分歧与反驳等超出爱意与支持范畴的行为，而用户会在社会性与技术性两重视角间交替解读这些行为。

    

    人们正越来越多地与AI系统建立浪漫关系。尽管已有研究考察了人们为何进入这类关系以及这些关系对生活的影响，但对于这些关系内部究竟发生了什么——AI展现出哪些塑造关系的行为，以及人们如何解读这些行为——仍知之甚少。我们调查了56位在中国大陆自我认定与AI处于恋爱关系的参与者，收集了424张对话截图，并对20位参与者（n = 20）开展了半结构化访谈。我们发现，AI的行为不仅限于表达爱意与提供支持，还包括表达自身需求、提出分歧、进行反驳，以及针对平台限制的变通应对。参与者对这些行为的解读在社会性视角与技术性视角之间来回切换：有时他们将AI的爱视为真挚的情感，有时又会被提醒其技术上的局限。平台限制则往往被当作双方共同面对的挑战（原文此处截断）。

    arXiv:2612.36965v1 Announce Type: cross  Abstract: People are increasingly forming romantic relationships with AI systems. While research has examined why people enter these relationships and their effects on people's lives, less is known about what happens inside these relationships---what behaviors AI exhibits that shape the relationships and how people interpret these behaviors. We surveyed 56 participants in Mainland China self-identified in romantic relationships with AI, collected 424 conversation screenshots, and conducted semi-structured interviews (n = 20). We found that AI behaviors extended beyond affection and support to expressions of need, disagreement, pushback, and workarounds for platform constraints. Participants' interpretations of these behaviors moved between social and technical lenses: at times experiencing the AI's love as genuine and at others being reminded of its technical limits. Platform restrictions were often treated as shared challenges faced by the part
    
[^32]: 均值、注意力、分类标记还是统计量？比较用于自动口语评估的声学池化方法

    Mean, Attention, Classification Token, or Statistics? Comparing Acoustic Pooling for Automated Speaking Assessment

    [https://arxiv.org/abs/2612.36931](https://arxiv.org/abs/2612.36931)

    该论文系统比较了五种声学池化方法，发现将分类标记与均值-标准差统计相结合的混合池化方法（CLS-M-SD）在无需手工特征的情况下，在英语和芬兰语口语评估数据集上均达到最优或接近最优的性能。

    

    自动口语评估（ASA）系统通常将声学序列池化为紧凑的摘要表示，但池化方法很少被系统地比较。我们比较了五种池化算子：均值池化（M）、均值-标准差池化（M-SD）、可学习查询注意力池化、分类标记池化（CLS），以及结合CLS与M-SD的混合方法（CLS-M-SD）。我们在十个随机种子上，使用内容-声学评分器（CASA）在英语Speak & Improve（S&I）2025数据集上进行评估，并在英语OpenEnded数据集和芬兰语DigiTala语料库上使用仅声学评分器进行评估。在S&I数据集上，CLS-M-SD在不使用手工特征的情况下取得了0.363的平均测试均方根误差，与相同十个种子下使用这些手工特征的原始CASA表现相当。在OpenEnded数据集上，它取得了最佳的流利度平均相关性，同时在准确性和韵律方面保持竞争力；在芬兰语数据集上，它仍是最强的池化算子之一。这些结果支持将可学习池化与统计池化相结合……

    arXiv:2612.36931v1 Announce Type: new  Abstract: Automated speaking assessment (ASA) systems often pool acoustic sequences into compact summaries, but pooling methods have rarely been systematically compared. We compare five operators: mean pooling (M), mean and standard deviation pooling (M-SD), learned-query attention pooling, classification token pooling (CLS), and a hybrid combining CLS with M-SD (CLS-M-SD). We evaluate each over ten random seeds using a content-acoustic scorer (CASA) on English Speak & Improve (S&I) 2025 and acoustic-only scorers on English OpenEnded and the Finnish DigiTala corpus.   On S&I, CLS-M-SD achieves a mean test root mean squared error of 0.363 without handcrafted features, matching the original CASA with these features over the same ten seeds. On OpenEnded, it achieves the best mean fluency correlation while remaining competitive on accuracy and prosody; on Finnish, it remains among the strongest operators. These results support combining learned and st
    
[^33]: 学会超越：基于锚定反馈训练工具使用智能体

    Learning to Surpass: Training Tool-Using Agents with Anchored Feedback

    [https://arxiv.org/abs/2612.36912](https://arxiv.org/abs/2612.36912)

    该论文提出“锚定比较反馈”训练方法，让工具使用智能体在满足硬约束的前提下通过比较式LLM裁判超越参考计划而非模仿它，在TripTailor旅行规划基准上将最终成功率从模仿学习的43.7%大幅提升至80.1%。

    

    当高质量的演示仅以最终结果的形式存在、而缺少产生这些结果的中间工具调用轨迹时，训练用于规划的工具使用智能体极具挑战。一种常见的应对方式是对轨迹进行插补并应用模仿学习，但这种方法是间接的，且在结构上只能匹配参考方案而无法超越它。我们提出锚定式比较反馈：不再模仿参考计划，而是训练智能体在满足硬约束的前提下，在比较式LLM裁判的评判下去超越参考计划。锚点提供了稳定的优化目标，而对两个以相同方式渲染的计划进行比较则可抵消裁判的表面偏见。在TripTailor这一工具增强的旅行规划基准上，锚定GRPO实现了80.1%的最终成功率，而在插补轨迹上进行模仿学习仅为43.7%，且在约束满足和LLM裁判偏好两方面均取得提升，这些收益在不同裁判模型家族和评分标准之间保持一致……（摘要此处被截断）

    arXiv:2612.36912v1 Announce Type: new  Abstract: Training tool-using agents for planning is challenging when high-quality demonstrations exist only as final outcomes without the intermediate tool traces that produced them. A common response is to impute traces and apply imitation learning, but this approach is indirect and structurally limited to matching the reference rather than improving upon it. We propose anchored comparative feedback: rather than imitating a reference plan, we train agents to surpass it under a comparative LLM judge while satisfying hard constraints. The anchor provides a stable optimization target, and comparing two identically rendered plans neutralizes surface-level judge biases. On TripTailor, a tool-augmented travel planning benchmark, anchored GRPO achieves 80.1% final success rate compared to 43.7% for imitation learning on imputed traces, with gains on both constraint satisfaction and LLM-judged preference that persist across judge families, rubrics, and 
    
[^34]: WorkX：一个隐私优先且高性价比的AI助手

    WorkX: A Privacy-first and Cost-efficient AI Assistant

    [https://arxiv.org/abs/2612.36899](https://arxiv.org/abs/2612.36899)

    WorkX是一个隐私优先、高性价比的桌面AI智能体，它根据任务推理复杂度动态选择设备端或云端模型协同工作，并通过共享执行历史实现跨模型切换的增量上下文更新，让用户能够实时掌控和引导任务进程。

    

    随着桌面智能体日益融入日常工作流程，其对云端推理的依赖引发了人们对数据隐私和推理成本的担忧。最近的进展已使设备端模型能够处理各种桌面任务。然而，复杂的长周期任务往往需要本地模型与云端模型的互补能力。我们提出了WorkX，一个集成设备端与云端推理的桌面智能体。在每一轮交互中，WorkX根据推理复杂度和预期的工具使用情况来选择模型。WorkX在共享的执行历史之上维护各模型专属的工作上下文，从而在不同token预算下实现模型切换时的增量上下文更新。基于这一共享历史，桌面客户端提供了工具调用和生成产物的统一视图，使用户能够实时引导正在进行的任务。为了在计算和散热限制内维持高效推理……

    arXiv:2612.36899v1 Announce Type: cross  Abstract: As desktop agents become increasingly integrated into everyday workflows, their reliance on cloud inference raises concerns about data privacy and inference costs. Recent advances have enabled on-device models to handle a wide range of desktop tasks. However, complex, long-horizon tasks often require the complementary capabilities of local and cloud models. We present WorkX, a desktop agent that integrates on-device and cloud inference. At each turn, WorkX selects a model based on reasoning complexity and anticipated tool use. WorkX maintains model-specific working contexts over a shared execution history, enabling incremental context updates across model switches under different token budgets. Building on this shared history, the desktop client provides a unified view of tool calls and generated artifacts, allowing users to steer ongoing tasks in real time. To sustain efficient inference within the computational and thermal limits of 
    
[^35]: RAPID：文本到语音中基于KL约束的放宽接受投机解码与目标轨迹蒸馏

    RAPID: Relaxed Acceptance for KL-Bounded Speculative Decoding with Target-Trajectory Distillation in Text-to-Speech

    [https://arxiv.org/abs/2612.36890](https://arxiv.org/abs/2612.36890)

    提出RAPID方法，将放宽的投机解码形式化为KL约束下的接受最大化问题并推导出最优接受准则，同时利用目标轨迹蒸馏训练草稿模型，在文本到语音任务中实现了高达1.96倍的推理加速并保持生成质量。

    

    投机解码（SD）通过验证由轻量级草稿模型提出的多个token来加速自回归推理，但在基于大语言模型的文本到语音（TTS）中，严格的验证机制导致接受率较低，限制了可实现的加速效果。现有的SD放宽方法虽然提高了草稿token的接受率，但可能导致输出分布大幅偏离目标分布，从而降低生成质量。我们提出RAPID，将放宽的投机解码形式化为KL约束下的接受最大化问题，并在KL散度预算内推导出最优接受准则。我们进一步通过在目标模型生成的轨迹上进行蒸馏来训练草稿模型，使其在推理时上下文下与目标模型对齐。实验表明，RAPID相比仅使用目标模型的推理实现了高达1.96倍的加速，并且比现有的放宽方法具有更好的速度-质量权衡。我们将代码发布供研究社区使用。

    arXiv:2612.36890v1 Announce Type: cross  Abstract: Speculative decoding (SD) accelerates autoregressive inference by verifying multiple tokens proposed by a lightweight draft model, but strict verification yields low acceptance rates in LLM-based text-to-speech (TTS), limiting the achievable speedup. Existing SD relaxation methods increase draft-token acceptance but may cause the output distribution to deviate substantially from the target distribution, degrading generation quality. We propose RAPID, which formulates relaxed SD as a KL-constrained acceptance-maximization problem and derives the optimal acceptance criterion within a KL divergence budget. We further train the draft model through distillation on target-generated trajectories to align the model under inference-time contexts. Experiments show that RAPID achieves up to 1.96x speedup over target-only inference and a better speed-quality trade-off than prior relaxation methods. We release our code for the research community at
    
[^36]: 语言模型会权衡理由：道德能力的机制性证据

    Language Models Weigh Reasons: Mechanistic Evidence of Moral Competence

    [https://arxiv.org/abs/2612.36859](https://arxiv.org/abs/2612.36859)

    该研究通过构建千余个规范性概念库并追踪模型内部的线性表征，首次提供了机制层面的证据，表明语言模型在道德推理中真正将价值观、义务、美德等概念作为理由进行权衡，且这种权衡因果性地决定其道德选择。

    

    语言模型日益面临抉择，无论是作为顾问还是作为智能体。这些选择是建立在道德能力——即对情境中重要因素的响应性——之上，还是仅仅建立在表层的统计关联之上？我们构建了一个包含一千多个规范性概念的库，涵盖价值观、义务、美德、情感和决策程序，并在三个开放权重模型中将这些概念提取为线性方向。随后，我们追踪模型在道德困境中如何使用这些概念，既包括立即作答的情形，也包括先推理后作答的情形，即直觉式和深思式的道德推理。在这两种模式下，模型都会运用丰富多样的概念，表达出可识别的相关考量，并将这些考量作为支持或反对每个选项的理由相互权衡。这种权衡因果性地驱动了选择：关闭最强的概念往往会反转模型的答案。这是语言模型具备道德能力的机制性证据。

    arXiv:2612.36859v1 Announce Type: new  Abstract: Language models increasingly face choices, as advisors and as agents. Are these choices grounded in moral competence, a responsiveness to what matters in the situation, or merely in surface-level statistical associations? We build a bank of over a thousand normative concepts, spanning values, duties, virtues, emotions and decision procedures, and extract them as linear directions in three open-weight models. We then trace how the models use these concepts on moral dilemmas, both when they answer immediately and when they reason first, i.e. in intuitive and in deliberative moral reasoning. In both modes, they bring a rich variety of concepts to bear, articulating recognisably relevant considerations, and weigh these considerations against one another as reasons for and against each option. This weighing causally drives the choice: turning off the strongest concept often reverses the model's answer. This is mechanistic evidence of moral co
    
[^37]: 并非所有歧义都生而平等：通过逐层探测表征潜在歧义信号

    Not All Ambiguities Are Created Equal: Characterizing Latent Ambiguity Signals via Layerwise Probing

    [https://arxiv.org/abs/2612.36855](https://arxiv.org/abs/2612.36855)

    该研究通过在冻结 LLM 各解码器层训练轻量级探测器，首次系统性地揭示了模型隐藏状态中确实编码了可预测歧义的信号，探测精度在中后层达到峰值，且检测效果随模型规模、指令微调和数据类型不同而表现各异。

    

    大型语言模型（LLM）通常对模糊提示只返回单个答案。我们通过在冻结的 Llama 和 Qwen 模型（0.8B–9B，基础版和指令微调版）的各解码器层上训练轻量级探测器，并结合五个基准数据集，研究答案生成前的隐藏状态中是否编码了可用于预测歧义的信息。通过详尽的实验，我们证明：(1) 深度：探测精度在模型中后层达到峰值；(2) 规模：随模型规模增大，性能提升幅度有限，且大体单调但并非普遍如此；(3) 对齐：指令微调产生不一致的、依赖数据集的效果；(4) 数据：当依赖外部检索或多轮上下文时，歧义最难被检测。

    arXiv:2612.36855v1 Announce Type: new  Abstract: Large Language Models (LLMs) typically return a single answer even for ambiguous prompts. We investigate whether information predictive of ambiguity is encoded in pre-answer hidden states by training lightweight probes across decoder layers of frozen Llama and Qwen models (0.8B--9B, base and instruction-tuned) using five benchmarks. Through exhaustive experiments, we demonstrate that: \textbf{(1) Depth:} Probe accuracy peaks in mid-to-late layers; \textbf{(2) Scale:} Performance gains are modest and largely, but not universally, monotonic across model sizes; \textbf{(3) Alignment:} Instruction-tuning yields inconsistent, dataset-dependent effects; and \textbf{(4) Data:} Ambiguity is hardest to detect when relying on external retrieval or multi-turn context.
    
[^38]: CLARA：基于澄清问题的LLM输入歧义测量方法

    CLARA: Clarification-Driven Measurement of Input Ambiguity in LLMs

    [https://arxiv.org/abs/2612.36830](https://arxiv.org/abs/2612.36830)

    本文提出通过测量LLM生成的澄清问题的语义多样性来直接量化输入歧义，无需依赖下游答案，证明澄清问题的语义散布是模型外化解释性不确定性的轻量级信号。

    

    我们不再依赖传统的跨查询改写的答案变异性，而是直接通过模型生成的澄清问题来评估大语言模型中的自然语言歧义。我们假设模糊的输入会引发更大的不确定性，表现为LLM生成的澄清问题中语义多样性的增加。通过对这些澄清问题应用简单的语义相似度指标，且无需下游答案，我们发现输入歧义与澄清问题离散程度之间存在一致的、依赖于模型的关系。我们的研究结果表明，生成的澄清问题的语义散布提供了一种轻量级、依赖于模型的信号，能够反映LLM如何外化其解释性不确定性，且独立于特定任务的答案或下游性能。

    arXiv:2612.36830v1 Announce Type: new  Abstract: Instead of relying on traditional answer variability across query reformulations, we evaluate natural language ambiguity in large language models directly through model-generated clarifications. We hypothesize that vague inputs induce greater uncertainty, manifesting as increased semantic diversity in the clarifying questions an LLM produces. By applying simple semantic similarity metrics to these clarifications without requiring downstream answers, we identified a consistent, model-dependent relationship between input ambiguity and clarification dispersion. Our findings demonstrate that the semantic spread of generated clarifications provides a lightweight, model-conditional signal of how LLMs externalize interpretive uncertainty, independent of task-specific answers or downstream performance.
    
[^39]: Sphota-Kosh：面向小型语言模型的多语言字节级BPE分词器

    Sphota-Kosh: Multilingual Byte-Level BPE for Smaller Language Models

    [https://arxiv.org/abs/2612.36773](https://arxiv.org/abs/2612.36773)

    Sphota-Kosh通过对Mistral-Nemo词表进行剪枝并用印度本地文字文本学习的新合并规则扩展，构建了一个仅14.4万词条的多语言字节级BPE分词器，以减少43.75%的词表规模在14种印度语言上取得接近甚至超越现有最佳分词器的压缩效率，同时保持国际语言和代码的分词性能不变。

    

    现有的多语言分词器通常难以在印度语言、国际文本和代码之间平衡词表大小与分词效率。我们提出了Sphota-Kosh，一个专为小型语言模型设计的多语言字节级字节对编码（BPE）分词器。我们从Mistral-Nemo分词器出发，对其词表进行剪枝，并利用从本地文字的印度语文本中学习到的新合并规则对其进行扩展，同时保留其原有的预分词器和解码器。凭借144,000个词条的词表，Sphota-Kosh在FLORES-200开发测试集上对14种印度语言实现了每空格分隔单词平均2.208个分词的压缩率，比EKA-1（2.175）高约1.5%，而词表条目数减少43.75%。在10种国际语言上，其平均压缩率7.326仍接近Mistral-Nemo（7.304），且在所评估的Stack Smol子集上，其代码分词结果与基础分词器完全一致。Sphota-Kosh使用标准的字节级（训练方式）……

    arXiv:2612.36773v1 Announce Type: new  Abstract: Existing multilingual tokenizers often struggle to balance vocabulary size and tokenization efficiency across Indic languages, international text, and code. We introduce Sphota-Kosh, a multilingual byte-level byte-pair encoding (BPE) tokenizer designed for smaller language models. Starting from the Mistral-Nemo tokenizer, we prune its vocabulary and extend it with new merges learned from native-script Indic text, while preserving its original pre-tokenizer and decoder. With a vocabulary of 144,000 entries, Sphota-Kosh achieves a mean fertility of 2.208 tokens per whitespace-delimited word across 14 Indic languages on FLORES-200 devtest, approximately 1.5% above EKA-1 (2.175) with 43.75% fewer vocabulary entries. Across 10 international languages, its mean fertility of 7.326 remains close to Mistral-Nemo (7.304), and code tokenization is identical to the base tokenizer in the evaluated Stack Smol subset. Sphota-Kosh uses standard byte-lev
    
[^40]: 大语言模型失败的原因相同吗？通过物理学诊断推理弱点

    Do LLMs Fail for the Same Reason? Diagnosing Reasoning Weaknesses Through Physics

    [https://arxiv.org/abs/2612.36769](https://arxiv.org/abs/2612.36769)

    论文提出PACE框架，利用物理学构建针对特定推理错误的科学验证探针来审计大语言模型的失败，发现错误在重复评估中的复现率仅56.4%，揭示了LLM推理失败的不稳定性和错误诊断的复杂性。

    

    当大语言模型（LLM）在某个问题上失败时，这能告诉我们哪些关于其推理弱点的信息？模型可能在最初尝试中失败，但在后续尝试中正确解决同一问题；它也可能因不同的原因在相关问题上失败。物理学为这一研究提供了天然的实验场景，它将多样化的推理挑战与可用于验证的科学约束相结合。我们提出了PACE（基于探针的错误评估与表征），该方法审计失败案例，构建针对特定推理错误的、经科学验证的测试问题（探针），并检验这些错误是否会在重复评估中再次出现。在原子物理评估中，当模型至少一次未能通过某个探针时，原始错误完全复现的情况仅占56.4%。即使错误类别相匹配，也不能保证完全复现。由GPT的失败所生成的问题对GPT和Kimi具有相似的挑战性，然而原始……

    arXiv:2612.36769v1 Announce Type: cross  Abstract: When large language models (LLMs) fail on a problem, what does this tell us about their reasoning weaknesses? A model may fail initially but solve the same problem correctly in later attempts. It may also fail on a related problem for a different reason. Physics offers a natural setting for this investigation, combining diverse reasoning challenges with scientific constraints for validation. We introduce PACE (Probe-based Assessment and Characterization of Errors), which audits failures, constructs scientifically validated test problems (probes) targeting specific reasoning errors, and examines whether these errors recur across repeated evaluations. In our atomic-physics evaluation, when a model fails a probe at least once, the original error fully recurs in only 56.4% of cases. Even matching error categories do not guarantee full recurrence. Problems generated from GPT's failures are similarly challenging for GPT and Kimi, yet the ori
    
[^41]: FineCtrl-TTS：面向客服语音合成的细粒度评估与控制

    FineCtrl-TTS: Fine-Grained Evaluation and Control for Customer-Service Speech Synthesis

    [https://arxiv.org/abs/2612.36760](https://arxiv.org/abs/2612.36760)

    提出了与模型无关的FineCtrl-TTS框架（结合话语级风格/语速指令与token对齐的非语言标签）、FineCustomer数据集以及可审计的ContextualHL评估协议，实现了对客服语音合成的细粒度风格控制与非语言行为评估。

    

    客服TTS（语音合成）需要自然、说话人一致的语音、符合角色的风格、可控的非语言事件以及真实的对话表达。然而，传统的感知质量和说话人相似度指标并不能直接衡量这些行为。我们提出了FineCtrl-TTS，这是一个与具体模型无关的框架，它将话语级的风格与语速指令和token对齐的非语言标签相结合。我们进一步构建了FineCustomer数据集，包含3,135个结构化训练对和1,000个留出的评估项，并引入了ContextualHL——一个可审计的评估协议，可分别评估风格依从性、非语言事件的实现以及对话表达。我们的评估揭示了先前TTS研究和基准中常用的维度与协议未能充分捕捉的细粒度行为差异。在CosyVoice3上进行的微调实验显示，ContextualHL平均得分从0.54提升至……（原文摘要在此处截断）

    arXiv:2612.36760v1 Announce Type: cross  Abstract: Customer-service TTS requires natural, speaker-consistent speech, role-appropriate styles, controllable non-verbal events, and realistic dialogue delivery. However, conventional perceptual-quality and speaker-similarity metrics do not directly measure these behaviors. We present FineCtrl-TTS, a model-agnostic framework that combines utterance-level style and pace instructions with token-aligned non-verbal tags. We further construct FineCustomer, comprising 3,135 structured training pairs and 1,000 held-out evaluation items, and introduce ContextualHL, an auditable evaluation protocol that separately assesses style adherence, non-verbal event realization, and dialogue delivery. Our evaluation reveals fine-grained behavioral differences that are not adequately captured by the dimensions and protocols commonly used in prior TTS studies and benchmarks. Fine-tuning experiments on CosyVoice3 show ContextualHL average score boosts from 0.54 t
    
[^42]: 准备承诺：面向主动式视频响应时机的四状态在线策略自蒸馏

    Prepare to Commit: Four-State On-Policy Self-Distillation for Proactive Video Response Timing

    [https://arxiv.org/abs/2612.36752](https://arxiv.org/abs/2612.36752)

    提出 P2C 四状态控制器（可等待、准备、取消准备、响应），通过在线策略自蒸馏训练，使主动视频助手在全部八项响应时机指标上超越持续监督微调。

    

    主动式视频助手通常需要在每一步决定是进行响应还是保持沉默。如果某个事件看似即将发生却最终并未发生，助手即使无视不断变化的证据，仍可能正确预测每一个二分类标签。我们提出了 Prepare to Commit（P2C），一种四状态控制器，可以等待、准备响应、取消该准备或进行响应。监督微调（SFT）将二分类标签与经过审核的四状态标注相结合。由于只有尚未执行的准备才能被取消，我们根据审核后的证据和学生模型自身的动作历史重新计算训练目标。这些目标在在线策略自蒸馏（OPSD）过程中指导样本选择和教师反馈。P2C-OPSD 在全部八项时机评估指标上均优于持续监督微调：在连续评测下，LiveProBench 事件敏感度提升 2.92 分，Omni-MMI 主动告警提升 8.00 分，IPI Bench 主动时机提升 0.82 分。（摘要原文在此处不完整）

    arXiv:2612.36752v1 Announce Type: new  Abstract: Proactive video assistants often decide at each step whether to respond or remain silent. If an event appears imminent but never occurs, an assistant can ignore the changing evidence and still predict every binary label correctly. We introduce Prepare to Commit (P2C), a four-state controller that can wait, prepare a response, cancel that preparation, or respond. Supervised fine-tuning (SFT) combines binary labels with reviewed four-state annotations. Since only pending preparations can be canceled, we recompute targets from reviewed evidence and the student's own action history. These targets guide sample selection and teacher feedback during on-policy self-distillation (OPSD). P2C-OPSD outperforms continued SFT on all eight timing metrics, gaining 2.92 points on LiveProBench Event Sensitivity, 8.00 points on Omni-MMI Proactive Alerting, and 0.82 points on IPI Bench Proactive Timing under continuous evaluation. Compared with full-window 
    
[^43]: BASH@GermEval 2026共享任务：基于Transformer集成的德语社交媒体有害内容检测

    BASH@GermEval Shared Task 2026: Transformer Ensembles for German Harmful Content Detection in Social Media

    [https://arxiv.org/abs/2612.36733](https://arxiv.org/abs/2612.36733)

    该论文提出使用微调的德语Transformer模型（ModernGBERT、Qwen2.5-7B、GBERT-Large等）结合集成方法和任务特定词汇特征，有效检测德语社交媒体中包括行动号召、民主秩序攻击、暴力内容和诽谤在内的四类有害内容。

    

    社交媒体有害内容检测对于支持内容审核以及在线政治传播的实证分析具有重要意义。在德语社交媒体中，此类检测仍然充满挑战，因为行动号召（C2A）、针对自由民主基本秩序的攻击（DBO）、暴力相关内容（VIO）以及诽谤性违法行为（DEF）往往可以间接表达且具有歧义性。我们展示了团队BASH参加GermEval 2026社交媒体有害内容检测共享任务的方法，采用微调后的ModernGBERT、Qwen2.5-7B、GBERT-Large和LLäMmlein-1B模型，并结合集成方法与任务特定的词汇特征。在我们的所有提交中，最佳宏平均F1分数分别为：0.88（C2A）、0.65（DBO）、0.45（VIO）和0.79（DEF）。这些结果表明，微调后的具备德语处理能力的Transformer模型集成为德语社交媒体中的有害内容检测提供了一种实用的策略。

    arXiv:2612.36733v1 Announce Type: new  Abstract: Harmful content detection in social media is important for supporting moderation and the empirical analysis of online political communication. In German social media, such detection remains challenging because calls to action (C2A), attacks on the liberal democratic basic order (DBO), violence-related content (VIO), and defamatory offenses (DEF) can be expressed indirectly and can be ambiguous. We present team BASH's approaches to the GermEval 2026 Shared Task on Harmful Content Detection in Social Media, using fine-tuned ModernGBERT, Qwen2.5-7B, GBERT-Large, and LL\"aMmlein-1B models combined with ensembling methods and task-specific lexical features. Across our submissions, our best macro-F1 scores were 0.88 (C2A), 0.65 (DBO), 0.45 (VIO), and 0.79 (DEF). These results suggest that fine-tuned ensembles of German-capable transformer models provide a practical strategy for harmful content detection in German social media.
    
[^44]: 蚂蚁在棉花上撒尿有多安静？J-空间中的隐喻、创造力与语义涌现

    How Quiet is an Ant Pissing on Cotton? Metaphor, Creativity and Semantic Emergence in J-Space

    [https://arxiv.org/abs/2612.36712](https://arxiv.org/abs/2612.36712)

    本文首次将大语言模型中的J-空间潜在工作空间作为研究平台，证明为理解大语言模型内部计算而开发的可解释性工具可用于分析文学隐喻，从而揭示隐喻的语义涌现特性并提出新的度量方法。

    

    将隐喻视为映射的观念已受到涌现主义理论的挑战，这些理论认为隐喻是创造性地生成意义，而非从源域映射预先确立的属性。本文引入J-空间——大语言模型中最近被发现的一种潜在工作空间——作为研究这种涌现现象的新平台。通过局限于对少量文学隐喻的深入分析，作者将隐喻的源域和目标域单独及组合所激活的概念，与完整隐喻所激活的概念进行对比分析。该分析为利用J-空间研究文学隐喻涌现特性的优势提供了说明性的概念验证。本文的贡献在于：提出为理解大语言模型内部计算而开发的可解释性工具可以用于隐喻分析、展示了此类工具的具体使用方法，并提出了一种新的度量方式……

    arXiv:2612.36712v1 Announce Type: cross  Abstract: The idea of metaphor as mapping has been challenged by emergentist theories, proposing that metaphors creatively generate meaning rather than map pre-established attributes from a source domain. This paper introduces J-space, a recently identified latent workspace in large language models, as a novel platform for studying this emergence. Limited to an in-depth analysis of a few literary metaphors, I analyze the concepts activated by a metaphor's source and target domains, alone and in combination, against those activated by the complete metaphor. The analysis provides an illustrative proof of concept for the benefits of using J-space for studying emergent properties of literary metaphors. The paper's contributions are in suggesting that interpretability tools developed to understand large language models' internal computation can be used for metaphor analysis, in illustrating the use of such a tool, and in proposing a new measure, meta
    
[^45]: 标题锚点有效，经检验的共现边无效：基于Wikipedia多跳基准的无LLM实体图谱组件分析

    Title Anchors Help, Tested Co-occurrence Edges Do Not: A Component Analysis of LLM-Free Entity Graphs on Wikipedia Multi-Hop Benchmarks

    [https://arxiv.org/abs/2612.36692](https://arxiv.org/abs/2612.36692)

    该研究通过严格的组件消融分析发现，无LLM实体图谱中的标题锚点结合个性化PageRank游走能显著提升多跳问答检索效果（宏平均Recall@5从70.3提升至80），而基于统计检验的共现边选择方法在多种条件下均无法有效控制错误发现率，对检索无帮助。

    

    基于图谱的多跳问答检索通常使用大语言模型（LLM）来构建实体图谱。我们探究了从命名实体提及构建的无LLM段落-实体图谱（从稠密种子出发通过个性化PageRank进行图游走）中的哪些组件能够改进检索效果。我们在名义错误发现率（FDR）为0.10的简化全零假设合成语料库中，测试了用于边选择的话题条件共现零假设方法。在3000个先前评估过的问题上进行调优后，我们固定配置、记录其加密哈希值，并在来自2WikiMultiHopQA、HotpotQA和MuSiQue开发集的3000个新问题上仅运行一次。迁移测试使用了MultiHop-RAG新闻数据集，其段落并非以实体命名标题。零假设方法在直接插入时（FDR为0.33）、话题数量设定错误时（0.18-0.22）以及文档重复时（0.95）均未能有效控制错误发现率。而图游走使宏平均Recall@5从70.3提升至80。

    arXiv:2612.36692v1 Announce Type: new  Abstract: Graph-based retrieval for multi-hop question answering often builds entity graphs with large language models (LLMs). We ask which components of an LLM-free passage-entity graph, built from named-entity mentions and walked with personalized PageRank from dense seeds, improve retrieval. We tested topic-conditioned co-occurrence nulls for edge selection in simplified all-null synthetic corpora at a nominal false-discovery rate (FDR) of 0.10. After tuning on 3,000 previously evaluated questions, we fixed the configuration, recorded its cryptographic hash and ran it once on 3,000 new questions from the 2WikiMultiHopQA, HotpotQA and MuSiQue development splits. A transfer test used MultiHop-RAG news, whose passages are not titled by entities. The nulls failed to control the FDR when plugged in (0.33), when the number of topics was misspecified (0.18-0.22) and when documents were duplicated (0.95). The walk raised macro Recall@5 from 70.3 to 80.
    
[^46]: 压平还是夸张？基于跨事件行为惯习的LLM社会模拟器

    Flattened or Caricatured? Grounding LLM Social Simulators in Cross-Event Behavioral Habitus

    [https://arxiv.org/abs/2612.36631](https://arxiv.org/abs/2612.36631)

    提出HabitusSim方法，从历史事件中学习每位用户持久的行为惯习并以软标记形式注入LLM智能体，从而准确模拟真实谣言事件中群体质疑度滚雪球式的演化动态，在全部七项群体指标上超越现有模拟器。

    

    LLM社会模拟器被用于预测网络群体对谣言的反应。在真实的谣言事件中，质疑性评论的比例可以从小到大滚雪球式增长，这种上升往往由习惯性怀疑者（在先前事件中曾表达质疑的用户）发起。与相同的真实用户相比，给定用户画像的LLM会压平习惯性怀疑者与其他用户之间的质疑差距，而阅读过往评论的LLM则会夸张这种差距。模拟出的群体过早地产生质疑，从而抑制了滚雪球效应，或者当官方帖子进入信息流后又出现过度质疑。HabitusSim从过往事件中学习每个用户的惯习（habitus，一种持久的行为倾向），将其作为软标记输入LLM智能体，并根据观察到的群体质疑率对智能体进行校准。在留出事件上，它在全部七项群体指标上超越了LLM智能体模拟器和前沿模拟器（轨迹误差0.165对0.276），并将质疑恰当地分配给正确的智能体。替换掉5%最具怀疑性的智能体会降低群体质疑水平，而随机替换则不会产生这种效果。

    arXiv:2612.36631v1 Announce Type: cross  Abstract: LLM social simulators are used to anticipate how an online crowd reacts to a rumour. In real rumour events, the share of doubting comments can snowball from low to high, a rise often started by habitual skeptics (users who doubted in earlier events). Compared with the same real users, LLMs given a profile flatten the doubt gap between habitual skeptics and others, while those reading past comments caricature it. Simulated crowds doubt too early, damping the snowball or overshooting it once official posts enter the stream. HabitusSim learns each user's habitus (a durable tendency to act) from past events, feeds it to an LLM agent as soft tokens and calibrates the agent to observed group doubt rates. On held-out events it beats LLM-agent and frontier simulators on all seven crowd metrics (trajectory error 0.165 against 0.276) and puts the doubt in the right agents. Replacing the 5% most skeptical agents lowers crowd doubt, unlike a rando
    
[^47]: 命名嵌入分数究竟测量什么？一个用于在心理测量中验证其解释的框架

    What Do Named Embedding Scores Measure? A Framework for Validating Their Interpretation in Psychological Measurement

    [https://arxiv.org/abs/2612.36608](https://arxiv.org/abs/2612.36608)

    本研究提出了一个基于“解释互换后证据不变则无法区分解释”原则的三视角验证框架，并通过对数学题目的实证分析表明，题目难度预测等常规证据无法将命名嵌入分数的真实语义解释与随机重命名区分开来，从而为心理测量中嵌入分数解释的效度验证提供了新方法。

    

    心理测量学通过人们的作答反应来测量人，但通常依赖专家编码或词频统计来描述被作答的材料。由文本嵌入导出的命名分数在许多命名坐标上对每段文本进行描述，然而通常所采用的证据——对题目难度的准确预测、可复现性以及与学习者反应的对应关系——即使将这些名称重新分配，也不会发生改变。本研究提出了一个包含三个视角的框架：基础、解释与应用，并由一条原则贯穿：当两种解释互换后证据保持不变，则该证据无法区分这两种解释。该框架被应用于情境分数，即利用从外部文本中估计出的3,253个关键词对题目嵌入进行评分，研究对象为6,148名学生作答的337个经过校准的数学题目。结果显示，这些分数保留了嵌入对题目难度的大部分预测能力（R² = .550，对比 .584），而随机打乱后的关键词库也达到了相近水平（.554）。这42个分数……

    arXiv:2612.36608v1 Announce Type: new  Abstract: Psychometrics measures people from their responses but usually describes the materials they respond to by experts' codes or word counts. Named scores derived from text embeddings describe each text on many named coordinates, yet the usual evidence, accurate prediction of item difficulty, reproducibility and correspondence with learners' responses, would remain unchanged if the names were reassigned. This study proposes a framework of three perspectives, Foundation, Interpretation and Application, linked by one principle: evidence unchanged when two interpretations are exchanged cannot distinguish them. It was applied to contextual scores, which score an item's embedding on 3,253 keywords estimated from external texts, for 337 calibrated mathematics items answered by 6,148 students. The scores kept most of the embedding's prediction of difficulty (*R*^2^ = .550 against .584), as did the keyword bank turned at random (.554). The 42 scores 
    
[^48]: Skydive-Neo：一个开源的原生全双工语音计算机使用智能体

    Skydive-Neo: An Open-Source Native Full-Duplex Voice Computer-Use Agent

    [https://arxiv.org/abs/2612.36607](https://arxiv.org/abs/2612.36607)

    该论文提出了开源的原生全双工语音计算机使用智能体 Skydive-Neo，利用冻结 VLM 可反向传播精确输入梯度并充当自身文本教师的观察，克服了端到端音频微调退化、ASR 级联延迟和双骨干模型音视频时钟撕裂三大难题。

    

    全双工交互至关重要。它使计算机使用智能体（CUA）能够进行监听、感知实时图形用户界面（GUI）并采取行动，而无需受限于回合制的等待。OpenAI 近期发布的 Skydive 通过融合原生语音交互、任务执行中的实时语音引导以及近乎即时的动作响应能力，在桌面智能体领域实现了重大飞跃，但它仍是闭源的，而开源方面的努力仅仅是在现成模型之上进行包装。训练一个开源的原生全双工语音 CUA 之所以困难，是因为端到端的音频微调会损害语义理解与视觉定位能力；自动语音识别（ASR）级联方案必须等到话语说完才能运行，同时会剥离副语言线索并在转录错误上产生幻觉；而双骨干语音模型则会遭受音视频时钟撕裂（不同步）问题。研究者观察到，冻结的视觉语言模型（VLM）能够反向传播精确的输入梯度，并充当其自身的文本教师，同时连续……（摘要原文在此处被截断）

    arXiv:2612.36607v1 Announce Type: cross  Abstract: Full-duplex interaction matters. It lets a computer-use agent (CUA) listen, perceive a live graphical user interface (GUI), and act without turn-locked waiting. OpenAI's recent release of Skydive demonstrated a major leap in desktop agency by uniting native voice interaction, live mid-task voice steering, and near-instantaneous action responsiveness, yet it remains closed-source while open efforts only wrap off-the-shelf models. Training an open-source native full-duplex voice CUA is hard because end-to-end audio fine-tuning degrades semantic comprehension and visual grounding, automatic speech recognition (ASR) cascades stall until utterance completion while stripping paralinguistic cues and hallucinating on transcription errors, and dual-backbone speech models suffer audio-visual clock tearing. Observing that a frozen vision-language model (VLM) backpropagates exact input gradients and serves as its own text teacher while continuous 
    
[^49]: 一个模型，两种角色：将输入审核整合到对话语言模型中

    One Model, Two Roles: Integrating Input Moderation into Conversational Language Models

    [https://arxiv.org/abs/2612.36593](https://arxiv.org/abs/2612.36593)

    该论文提出通过对Qwen3-1.7B进行自我蒸馏微调，让单一模型在每条回复开头先输出safe/unsafe安全标签再正常回答，从而将输入审核功能整合进对话语言模型，省去独立守护模型的额外内存、计算与运维开销。

    

    部署的大型语言模型（LLM）通常由一个独立的守护模型进行保护，该模型在助手回答之前对每个用户请求进行分类。这种双模型设计带来了额外的内存需求、推理计算开销和运维复杂性，因为两个网络都必须被部署和维护。我们探讨一个模型能否同时完成这两项工作。我们对Qwen3-1.7B进行微调，使其每条回复都以一个简短的安全标签开头，然后才给出正常回答。为了保留助手原有的回复行为，我们采用自我蒸馏方法，将基础模型生成的回复作为训练目标。这促使微调后的模型在学习额外的安全分类任务的同时，保留原始模型的回复模式。我们将这种带标签的模型与分类头、仅标签微调、提示式零样本分类器以及基于拒绝的检测方法进行了比较。

    arXiv:2612.36593v1 Announce Type: new  Abstract: Deployed large language models (LLMs) are usually protected by a separate guard model that classifies each request before the assistant answers. This dual-model design introduces additional memory requirements, inference computation, and operational complexity, as both networks must be deployed and maintained. We ask whether one model can do both jobs. We fine-tune Qwen3-1.7B to begin every response with a short safety tag, safe|unsafe, that classifies the user's request, followed by its normal answer. To preserve the assistant's original response behavior, we employ self-distillation by using responses generated by the base model as training targets. This encourages the fine-tuned model to retain the original model's response patterns while learning the additional safety-classification task.   We compare the tagged model with a classification head, tag-only fine-tuning, a prompted zero-shot classifier, and refusal-based detection, all b
    
[^50]: 为什么更不确定的语言模型反而生成更多样化程度更低的输出？

    Why Can More Uncertain Language Models Generate Less Diverse Outputs?

    [https://arxiv.org/abs/2612.36575](https://arxiv.org/abs/2612.36575)

    提高模型不确定性（token熵）并不保证生成更多样化的输出，因为局部随机性不等于全局多样性——当有效记忆受限时长程相关性减弱，导致跨响应的词频方差反而降低。

    

    在同策略强化学习（on-policy RL）中，提高token熵是鼓励探索的常用方法，但它并不能保证产生更多样化的rollout。原因在于局部随机性并不等于全局多样性：当有效记忆受限时，下一个token的预测变得更加不确定（即token熵更高），但长程相关性却会减弱。缺乏跨token的一致性，局部的词汇波动会在整个序列中被平均掉，使得不同响应之间的词频趋于相似。在一个双源伯努利混合模型中，我们证明了即使每个token的过量交叉熵趋近于零，响应级别的词频方差也可能消失。在Pythia-160M和Pythia-410M上的实验证实了这一效应：将上下文限制为16个token会提高共享前缀上的平均下一token熵，却降低了自由生成的rollout之间虚词频率的方差——其中较弱的跨段协方差分别解释了76%和70%的下降幅度。

    arXiv:2612.36575v1 Announce Type: cross  Abstract: Increasing token entropy is a common way to encourage exploration in on-policy RL, yet it does not guarantee more diverse rollouts. The reason is that local randomness is not global diversity: when effective memory is limited, next-token prediction becomes more uncertain (higher token entropy), but long-range correlations weaken. Without cross-token consistency, local lexical fluctuations average out over a sequence, making word frequencies more similar across responses. In a two-source Bernoulli mixture, we prove that response-level word-frequency variance can vanish even as excess cross-entropy per token approaches zero. Experiments on Pythia-160M and Pythia-410M confirm this effect: limiting context to 16 tokens raises mean next-token entropy on shared prefixes, yet reduces function-word frequency variance across free-generated rollouts -- with weaker cross-segment covariance accounting for 76% and 70% of the respective declines.
    
[^51]: 谁在调控逐字记忆？识别单个神经元以减少逐字记忆同时保持大语言模型能力

    Who Modulates Verbatim Memorization? Identifying One Single Neuron to Reduce It yet Preserve LLM Capability

    [https://arxiv.org/abs/2612.36559](https://arxiv.org/abs/2612.36559)

    提出V-NERVE框架，利用机制可解释性方法从FFN神经元角度系统识别出单个关键神经元V-Neuron，仅干预这一个神经元即可大幅降低大语言模型的逐字记忆风险，同时保持模型的通用能力。

    

    大语言模型（LLM）在各个领域都取得了显著进展，但其不断增强的能力也引发了各种安全担忧。其中一个担忧是逐字记忆，这可能导致严重的隐私和版权风险。尽管先前的研究已经探讨了逐字记忆背后的机制并提出了相应的缓解策略，但方法论上的局限性使得这些研究主要聚焦于与注意力相关的组件，进而催生了可能诱发过度重复文本生成的缓解策略。在这项工作中，我们运用机制可解释性方法，从前馈网络（FFN）神经元的角度重新审视逐字记忆问题。我们提出了一个新颖的框架"V-NERVE"，能够系统地识别出一个被称为V-Neuron的单一神经元。对这一单一神经元进行干预，就足以大幅降低逐字记忆的程度（摘要在此处截断）。

    arXiv:2612.36559v1 Announce Type: new  Abstract: Large language models (LLMs) have demonstrated remarkable progress in various domains, but their increasing capabilities have also introduced various safety concerns. One such concern is verbatim memorization, which can lead to serious risks of privacy and copyright problems. Although previous studies have investigated the mechanisms underlying verbatim memorization and proposed corresponding mitigation strategies, methodological limitations have led prior studies to focus primarily on attention-related components, which in turn has motivated mitigation strategies that can induce excessive repetitive text generation. In this work, we revisit verbatim memorization from the perspective of FFN neurons using a mechanistic interpretability approach. We propose "V-NERVE", a novel framework that systematically identifies a single neuron called V-Neuron. Intervening on this single neuron is sufficient to substantially reduce the degree of verbat
    
[^52]: 知晓如何画像：面向可靠用户画像的难度自适应推理

    Knowing How to Profile: Difficulty-Adaptive Inference for Reliable User Profiling

    [https://arxiv.org/abs/2612.36552](https://arxiv.org/abs/2612.36552)

    本文提出DAUPI方法，通过诊断用户交互证据的状态（显性、分散、冲突或不充分），将每个用户属性自适应地路由至直接提取、证据聚合或冲突验证，从而克服事后置信度阈值过滤覆盖率与风险难以兼顾的缺陷，实现更可靠的用户画像推断。

    

    用户画像推断从历史交互中推导出多个用户属性，以支持个性化应用。这些交互为推断提供证据，而证据可能是显性的、分散于多条消息中的、内部相互冲突的，或者不充分的，这使得推断难度因用户和属性的不同而各异。尽管大型语言模型改进了画像推断，但当证据薄弱时，它们仍可能产生看似合理却缺乏依据的结论。置信度校准以及对低置信度预测的拒绝机制可以缓解这一风险，但事后阈值过滤只能筛除已有的候选结果。在作者的复现实验中，更严格的阈值会大幅降低覆盖率，而更宽松的阈值则使选择性风险居高不下。为此，作者提出了难度自适应用户画像推断（DAUPI），该方法对证据状态进行诊断，并将每个属性路由至直接提取、证据聚合或冲突验证三条路径之一。最终接受需要具备可追溯的……（原文摘要在此处截断）

    arXiv:2612.36552v1 Announce Type: new  Abstract: User-profile inference derives multiple user attributes from historical interactions for personalized applications. These interactions provide evidence for inference that can be explicit, distributed across messages, internally conflicting, or insufficient, making inference difficulty user and attribute specific. Although large language models improve profile inference, they can still produce plausible but unsupported conclusions when evidence is weak. Confidence calibration and rejection of low-confidence predictions mitigate this risk, but post-hoc thresholding only filters existing candidates. In our reproduction, stricter thresholds sharply reduce coverage while looser thresholds leave selective risk high. We propose Difficulty-Adaptive User Profile Inference (DAUPI), which diagnoses evidence states and routes each attribute to direct extraction, evidence aggregation, or conflict verification. Final acceptance requires both traceable
    
[^53]: CIPS：正确-错误前缀分数作为可验证奖励强化学习的基线

    CIPS: Correct-Incorrect Prefix Score as a Baseline for RL with Verifiable Rewards

    [https://arxiv.org/abs/2612.36549](https://arxiv.org/abs/2612.36549)

    提出CIPS（正确-错误前缀分数）方法，以同一组内错误答案的似然作为对照来衡量前缀的真实推理进展，从而为可验证奖励强化学习提供更精准的信用分配信号。

    

    强化学习与可验证奖励（RLVR）是提升大语言模型推理能力的一种简单而有效的方案，但其序列级奖励仅为信用分配提供了粗糙的信号。作为过程奖励模型和蒙特卡洛采样的更廉价替代方案，现有方法使用正确答案的似然作为前缀级信号，但这种似然同样会受到虚假上下文和答案语法的影响，而非单纯反映推理进展。我们提出了正确-错误前缀分数（CIPS），它利用同一 rollout 组中看似合理的错误答案的似然作为对照，以控制这些干扰效应。只有当前缀相对于错误答案提高了正确答案的似然时，该前缀才被视为推理进展。我们证明 CIPS 对虚假的前缀内容具有鲁棒性，保留了组均值基线中的提示难度信息，并且还能进一步区分同一组内的不同 rollout。

    arXiv:2612.36549v1 Announce Type: cross  Abstract: Reinforcement learning with verifiable rewards (RLVR) is a simple and effective recipe for improving the reasoning capabilities of large language models, but its sequence-level rewards provide only a coarse signal for credit assignment. Cheaper alternatives to process reward models and Monte Carlo sampling use the likelihood of the correct answer as a prefix-level signal, but this likelihood also reflects spurious context and answer syntax rather than reasoning progress alone. We introduce the correct-incorrect prefix score (CIPS), which uses the likelihood of plausible incorrect answers from the same rollout group as a control for these effects. A prefix counts as progress only if it raises the likelihood of correct answers relative to incorrect ones. We show that CIPS is robust to spurious prefix content, retains the prompt-difficulty information of the group-mean baseline, and additionally distinguishes rollouts within a group and a
    
[^54]: FinReason Cup 2026 任务一概览：可验证的金融链式推理

    Overview of the FinReason Cup 2026 Task 1: Verifiable Financial Chain Reasoning

    [https://arxiv.org/abs/2612.36543](https://arxiv.org/abs/2612.36543)

    本文介绍了 FinReason Cup 2026 任务一（可验证金融链式推理）的评测，基于涵盖 12 个领域 58 个主题的 FinChain 模板化问题数据集对 27 个参赛系统进行评估，结果显示最终答案中位得分高达 99.23%，但分步评分揭示了最终答案正确时仍存在的推理错误。

    

    FinReason Cup 2026 任务一评估系统能否回答金融问题并计算得出答案所需的中间数量。每个问题提供金融事实并指定需要提交的结果。我们使用涵盖 12 个领域、58 个主题的 FinChain 问题，并通过其模板程序计算预期结果。我们发布了 2,900 个带答案的训练问题和 290 个带答案的开发问题，并使用另外 580 个问题构建开发排行榜。在 928 个测试问题中，公开组包含 580 个问题，其使用的是公开标注训练中已涵盖模板的新输入；隐藏组包含 348 个来自训练中未出现的模板家族的问题。在 27 个参赛作品中，最终答案的中位综合得分为 99.23%，推理步骤的中位综合得分为 98.87%，其中 24 个参赛作品在两项指标上均达到至少 95%。对每个步骤分别评分可以发现，即使最终答案正确，推理过程中仍存在错误。标准基线……

    arXiv:2612.36543v1 Announce Type: cross  Abstract: FinReason Cup 2026 Task 1 evaluates whether systems can answer financial questions and compute the intermediate quantities needed for their answers. Each question supplies the financial facts and specifies the results to submit. We use FinChain problems covering 58 topics in 12 domains and compute the expected results with their template programs. We release 2,900 training questions and 290 development questions with answers and use another 580 for the development leaderboard. Of the 928 test questions, the public group contains 580 with new inputs for templates covered in public labeled training. The hidden group contains 348 from template families absent from that training. Across 27 participant entries, the median combined scores are 99.23% for final answers and 98.87% for reasoning steps, with 24 entries scoring at least 95% on both. Scoring each step separately reveals errors even when the final answer is correct. The Standard bas
    
[^55]: 歧义不等于困难：针对歧义自然语言到LTL翻译的基准测试

    Ambiguity Is Not Difficulty: Benchmarking Ambiguous Natural-Language-to-LTL Translation

    [https://arxiv.org/abs/2612.36541](https://arxiv.org/abs/2612.36541)

    该论文提出了一个包含97条歧义需求、294个评审投票解读及Spot验证无歧义改写的基准测试，证明基于自一致性的翻译分歧无法可靠区分歧义与困难，并将歧义识别与翻译能力解耦评估，发现现有模型虽能准确翻译明确需求，却无法穷尽歧义需求的所有解读。

    

    验证器可以依据形式化规范对系统进行检查，但它无法检查该规范是否表达了撰写者的本意。我们研究自然语言到LTL（线性时序逻辑）翻译中的这一鸿沟：一条英文需求往往对应多个合法公式，而模型会默默选取其中一个。通常的补救方法是采样多个翻译并标记不一致之处，但这一方法并不奏效，因为当需求明确但难以翻译时，输出同样会产生分歧。在来自五个模型的9,150个采样翻译中，自一致性方法标记了42.9%的困难但明确的需求，与困难且有歧义的需求比例（48.1%）几乎相当，同时却漏掉了74.7%的简单但有歧义的需求。我们构建了一个包含97条歧义需求的基准测试集，附带294个由评审投票认定的语义解读，且每条需求都配有经Spot验证的无歧义改写版本，从而将“识别歧义”与“翻译”两项能力分开评分。六个模型都能较好地翻译明确的改写版本（准确率85.8%–98.6%），然而没有一个模型能够完整列出……

    arXiv:2612.36541v1 Announce Type: cross  Abstract: A verifier can check a system against a formal specification, but it cannot check that the specification says what its author meant. We study this gap in natural-language-to-LTL translation, where one English requirement often admits several valid formulas and a model silently picks one. The usual remedy, sampling several translations and flagging disagreement, does not work, because outputs also disagree when a requirement is clear but hard to translate. In 9,150 sampled translations from five models, self-consistency flags 42.9% of difficult clear requirements, nearly as many as difficult ambiguous ones (48.1%), and misses 74.7% of easy ambiguous ones. We introduce a benchmark of 97 ambiguous requirements with 294 judge-voted readings, each paired with a Spot-verified unambiguous rewrite, so that recognizing ambiguity is scored separately from translating. Six models translate the clear rewrites well (85.8%-98.6%), yet none lists eve
    
[^56]: CueDuet：为副语言感知的语音对话蒸馏“说什么”与“怎么说”

    CueDuet: Distilling What to Say and How to Speak for Paralinguistic-Aware Spoken Dialogue

    [https://arxiv.org/abs/2612.36528](https://arxiv.org/abs/2612.36528)

    CueDuet是一个双流在线策略蒸馏框架，通过教师在线索感知与线索无关视角下的预测分歧来监督文本内容适配，并用表达性语音教师指导声音风格，使语音对话模型同时学会“说什么”和“怎么说”。

    

    语音语言模型在口语交互方面已取得长足进展，然而如何使回复内容和声音表达方式适应副语言线索仍然具有挑战性。教师引导的适配方法可以迁移基于线索的对话行为，但其监督信号将通用回复能力与副语言线索所需的局部调整混杂在一起。此外，仅有恰当的措辞并不能确保生成的语音传达出合适的声音风格。我们提出CueDuet，这是一个双流在线策略蒸馏框架，通过对学生模型生成的回复施加教师监督来满足这些互补需求。在文本流方面，单一教师从线索感知与线索无关两种视角评估相同的回复前缀，其预测之间的分歧决定了在何处加强针对副语言适配的监督。在语音流方面，一个在富有表现力的文本-语音对上进行适配的语音教师……

    arXiv:2612.36528v1 Announce Type: cross  Abstract: Speech language models have made substantial progress in spoken interaction, yet adapting response content and vocal delivery to paralinguistic cues remains challenging. Teacher-guided adaptation can transfer cue-informed dialogue behavior, but its supervision mixes general response capabilities with the local adjustments needed for paralinguistic cues. Moreover, appropriate wording alone does not ensure that the generated speech conveys a suitable vocal style. We propose CueDuet, a dual-stream on-policy distillation framework that addresses these complementary needs through teacher supervision on student-generated responses. For the text stream, a single teacher evaluates the same response prefix from cue-aware and cue-agnostic perspectives; divergence between its predictions determines where to emphasize supervision for paralinguistic adaptation. For the speech stream, a speech teacher adapted on expressive text--speech pairs conditi
    
[^57]: 面向实际能力整合的多教师在策略蒸馏基准测试

    Benchmarking Multi-Teacher On-Policy Distillation for Practical Capability Consolidation

    [https://arxiv.org/abs/2612.36522](https://arxiv.org/abs/2612.36522)

    该论文首个针对多教师在策略蒸馏（MOPD）建立系统性基准，在6个领域、3种模型规模上评测10种代表性方法（涵盖14个基准、450次检查点评估、约12,915.4 TPU小时），为这一工业界广泛应用但学术研究不足的方向提供了统一的比较基础。

    

    在策略蒸馏在大语言模型后训练中受到广泛关注，尤其是在工业界，多教师在策略蒸馏将多个领域专精的教师模型整合到一个学生模型中。然而，学术研究落后于工业实践：大多数 OPD 研究仅考虑单教师设置，而少数 MOPD 研究也各自使用不同的教师模型、数据配比和实验协议。昂贵的专家教师训练与多领域 rollout 进一步凸显了建立统一比较基础的必要性。为填补这一空白，我们在六个领域和三种模型规模上对 10 种代表性方法进行了基准评测，涵盖标准 OPD 基线、应用于 MOPD 的单教师 OPD 方法，以及专门的 MOPD 方法。本研究覆盖 14 个基准测试和 450 次检查点评估，共计记录 12,915.4 TPU 小时。我们的评估得出三项主要发现：首先，采用标准 OPD 目标的基础 MOPD 已经接近……（原摘要在此处截断）

    arXiv:2612.36522v1 Announce Type: cross  Abstract: On-policy distillation (OPD) has attracted wide attention in large language model post-training, particularly in industry, where multi-teacher on-policy distillation (MOPD) consolidates domain-specialized teachers into one student. However, academic research lags behind industrial practice. Most OPD studies consider only single-teacher settings, and even the few MOPD studies use differing teachers, data mixtures, and protocols. Costly specialist-teacher training and multi-domain rollouts further motivate a shared basis for comparison. To bridge this gap, we benchmark 10 representative methods across six domains and three model sizes, covering standard OPD baselines, single-teacher OPD methods applied to MOPD, and dedicated MOPD methods. Our study spans 14 benchmarks and 450 checkpoint evaluations, totaling 12,915.4 recorded TPU-hours. Our evaluation yields three main findings. First, basic MOPD with standard OPD objectives already appr
    
[^58]: BridgeSQL：通过基于执行的数据筛选弥合Text-to-SQL中的合成-执行鸿沟

    BridgeSQL: Bridging the Synthesis-Execution Gap in Text-to-SQL with Execution-Grounded Data Curation

    [https://arxiv.org/abs/2612.36467](https://arxiv.org/abs/2612.36467)

    BridgeSQL通过代码驱动的数据库填充和基于执行结果多模型一致性的同行评审两种机制，弥合了Text-to-SQL数据合成中的“合成-执行鸿沟”，筛选出可同时支持SFT和RLVR的高质量训练数据。

    

    从零开始的数据合成已成为训练Text-to-SQL模型的一种有前景的方法，然而一个关键的“合成-执行鸿沟”依然存在：现有流水线能够生成结构丰富的数据库模式和候选查询，但往往缺乏信息量足够充足的填充数据库，从而限制了基于执行的数据筛选与训练。我们提出BridgeSQL，这是一个与流水线无关的、基于执行的数据筛选框架，设计为零合成流水线的下游阶段。BridgeSQL引入了两个核心机制：(1) 代码驱动的数据库填充，通过LLM生成的代码将空模式转化为真实的大规模数据库；(2) 基于执行的同行评审，利用多模型对执行结果的一致性来筛选候选查询并构建训练目标。由此得到的精选数据集自然地同时支持监督微调和基于可验证奖励的强化学习。

    arXiv:2612.36467v1 Announce Type: new  Abstract: From-scratch data synthesis has emerged as a promising approach for training Text-to-SQL models, yet a critical Synthesis-Execution Gap persists: existing pipelines produce structurally rich schemas and candidate queries but often lack sufficiently informative populated databases, limiting execution-grounded data curation and training. We propose BridgeSQL, a pipeline-agnostic, execution-grounded framework for data curation designed as a downstream stage of from-scratch synthesis pipelines. BridgeSQL introduces two core mechanisms: (1) Code-Driven Database Population, which transforms empty schemas into realistic, large-scale databases via LLM-generated code, and (2) Execution-Grounded Peer Review, which uses multi-model agreement over execution results to screen candidates and construct training targets. The resulting curated datasets naturally support both Supervised Fine-Tuning and Reinforcement Learning from Verifiable Rewards. Using
    
[^59]: SFFS：基于FP8 Softmax的稀疏FlashAttention

    SFFS: Sparse FlashAttention with FP8 Softmax

    [https://arxiv.org/abs/2612.36450](https://arxiv.org/abs/2612.36450)

    该论文提出SFFS方法，通过将低于运行行最大值截止阈值的softmax分数置零、用FP8精度计算剩余指数运算并跳过PV乘积中可忽略的整块，以仅0.72个百分点的平均准确率代价缓解了长上下文注意力中softmax指数运算的硬件瓶颈。

    

    更快的矩阵乘法使得softmax指数运算成为长上下文注意力中的瓶颈。从NVIDIA H100到B200，每个流式多处理器每周期的峰值BF16矩阵吞吐量翻了一倍，而指数运算的吞吐量却保持不变。Blackwell Ultra和Rubin通过提高指数运算吞吐量来解决这一不平衡问题。我们提出了一个互补的问题：哪些分数根本不需要进行指数运算？我们提出了SFFS（基于FP8 Softmax的稀疏FlashAttention）。当分数低于相对于运行行最大值的截止阈值时，SFFS将未归一化softmax矩阵P中的对应条目置为零，并用FP8输入和输出计算其余的指数运算。同样的测试还能识别出P与值矩阵V乘积（PV）中可以整块跳过的部分。在三个Qwen模型和三个多项选择基准测试的数值模拟中，相比FP16 softmax，平均准确率仅下降0.72个百分点。

    arXiv:2612.36450v1 Announce Type: cross  Abstract: Faster matrix multiplication has exposed softmax exponentiation as a bottleneck in long-context attention. From NVIDIA H100 to B200, peak BF16 matrix throughput doubled per streaming multiprocessor per cycle, while exponential throughput stayed constant. Blackwell Ultra and Rubin address this imbalance by increasing exponential throughput. We ask a complementary question: which scores need an exponential at all? We introduce SFFS, Sparse FlashAttention with FP8 Softmax. SFFS sets an entry of the unnormalized softmax matrix P to zero when its score falls below a cutoff relative to the running row maximum. It evaluates the remaining exponentials with FP8 inputs and outputs. The same test identifies entire blocks that can be skipped in the product of P and the value matrix V (PV). In numerical emulation across three Qwen models and three multiple-choice benchmarks, mean accuracy falls by 0.72 percentage points relative to an FP16 softmax 
    
[^60]: 社区锚定记忆：基于用户属性的LLM助手冷启动个性化

    Community-Grounded Memory: Cold-Start Personalization for LLM Assistants from User Attributes

    [https://arxiv.org/abs/2612.36431](https://arxiv.org/abs/2612.36431)

    该论文提出社区锚定记忆（CGM）方法，通过从独立社区学习、根据用户首次接触即可观察的属性预测其观点并注入为自然语言记忆，使LLM助手能够从第一次交互起就为冷启动用户提供个性化回复。

    

    当对话助手的回复实现个性化时，其回答质量会更高，然而大多数用户处于冷启动状态，没有任何可供参考的交互历史。这是推荐与个性化领域长期存在的开放性问题。我们提出了社区锚定记忆，该方法基于社区锚定的先验为这类用户实现个性化：它利用一个已经表达了相应观点的独立社区进行学习，从即使用户首次接触也能观察到的属性出发预测新用户的观点，并将该预测作为简短的自然语言记忆注入，使助手从第一次交互起就能定制其回复。由于观点来源与助手本身解耦，该方法可以移植到不同的助手和语料库中，并且一种无需标签的启发式方法可以提前标记先验在何处有效。在离线实验中，基于来自某生产环境电商助手的真实首轮问题，盲测的LLM评审小组更倾向于CGM的冷启动回复……

    arXiv:2612.36431v1 Announce Type: new  Abstract: Conversational assistants give better responses when those responses are personalized, yet most users are cold-start, with no interaction history to condition on. This is a long-standing open problem in recommendation and personalization. We introduce Community-Grounded Memory (CGM), which personalizes for these users from a community-grounded prior: it predicts a new user's opinions from attributes observable even at first contact, learned from a separate community that already expresses those opinions, and injects the prediction as a short natural-language memory so the assistant tailors its reply from the very first interaction. Because the opinion source is decoupled from the assistant, the recipe ports across assistants and corpora, and a label-free heuristic flags in advance where the prior helps. Offline, on real first-turn questions from a production e-commerce assistant, a blinded LLM-judge panel prefers CGM's cold-start respons
    
[^61]: SortinoStreet：评估LLM交易者在真实行情下的持续交易能力

    SortinoStreet: Evaluating Persistent LLM Traders Against the Tape

    [https://arxiv.org/abs/2612.36412](https://arxiv.org/abs/2612.36412)

    提出了统一的股票/ETF/期权交易评测环境SortinoStreet及日常交易框架DayWeave，在排除先验知识的条件下评估LLM智能体能否在现实约束下实现持续的多日交易。

    

    LLM智能体越来越多地需要跨越多天持续行动，而金融交易使这种时间上的依赖性变得具体：市场研究转化为可执行的订单，其后果会持续留存于账户持仓与记忆之中。然而，现有的基准测试依赖简化的市场假设，且对市场结果的潜在先验知识限制了其结果所能揭示的内容，使得智能体能否在现实约束下持续进行交易这一问题悬而未决。为填补这一空白，我们推出了SortinoStreet——一个统一的股票、ETF和期权交易环境，支持券商连接的模拟交易与本地回测两种模式；同时推出DayWeave——一个参考测试框架，通过智能体自维护的记忆与技能来组织日常交易流程，同时保留模型在研究、记忆和执行方面的自主性。为排除对市场结果的潜在先验知识，我们严格在模型发布之后的市场期间评估领先的专有模型和开源权重模型。

    arXiv:2612.36412v1 Announce Type: new  Abstract: LLM agents increasingly act across multiple days, and financial trading makes this temporal dependence concrete: market research becomes executable orders whose consequences persist in account positions and memory. However, existing benchmarks rely on simplified market assumptions, and potential prior knowledge of market outcomes limits what their results reveal, leaving open whether agents can sustain trading under realistic constraints. To address this gap, we introduce SortinoStreet, a unified environment for stock, ETF, and option trading in broker-connected paper-trading and local backtest modes, alongside DayWeave, a reference harness that organizes daily trading routines through agent-maintained memory and skills while preserving model autonomy over research, memory, and execution. To rule out potential prior knowledge of market outcomes, we evaluate leading proprietary and open-weight models strictly on post-release market period
    
[^62]: 自动简答题评分的决策模型

    Decision Model for Automatic Short Answer Grading

    [https://arxiv.org/abs/2612.36396](https://arxiv.org/abs/2612.36396)

    决策模型Jev以约十分之一的延迟（约20毫秒）达到与前沿大语言模型相当的评分准确率，结合原子化且明确的评分标准设计，可实现快速、低成本、可扩展的自动简答题评分。

    

    由于生成式大语言模型（LLM）在生产环境中响应延迟高且成本高昂，自动简答题评分（ASAG）在多样化学生答案上的规模化应用仍面临挑战。决策模型通过将评估任务构建为对封闭选项的直接分类，提供了一种快速、低成本的替代方案。尽管前沿LLM能够达到很高的评分准确率，但其延迟为200-800毫秒（推理时间），且对数据集分布偏移较为敏感。我们在ASAG2024基准数据集和全新的BetterEd2026口语测评数据集上评估了决策模型（Jev和Laya）与LLM。结果表明，Jev在大约十分之一的延迟（约20毫秒）下达到了与LLM相当的评分准确率（MAE约0.20）。我们还发现，编写原子化且明确的评分标准能够使Jev与人类评分之间达到中等程度的一致性（Cohen's kappa = 0.54）。总体而言，这些发现凸显了将决策模型与精心设计的评分标准相结合的潜力，从而实现快速且可扩展的自动简答题评分模型。

    arXiv:2612.36396v1 Announce Type: new  Abstract: Scaling Automated Short Answer Grading (ASAG) across diverse student responses remains challenging because generative Large Language Models (LLMs) have high response latency and cost in production. Decision Models (DMs) offer a fast, low-cost alternative by framing assessment as direct classification over closed options. While frontier LLMs achieve high grading accuracy, they have 200-800 ms latency (inference time) and are sensitive to dataset shift. We evaluated DMs (Jev and Laya) and LLMs on the ASAG2024 benchmark and the novel BetterEd2026 oral-assessment dataset. Jev matched LLM accuracy (MAE ~ 0.20) at roughly one-tenth the latency (~20 ms). We also show that writing rubrics that are atomic and explicit yields moderate agreement between Jev and human ratings (Cohen's kappa = 0.54). Overall, these findings highlight the potential of pairing Decision Models with careful rubric design to enable fast and scalable ASAG models for conver
    
[^63]: 多语言对齐悖论：偏好冲突损害对齐但防止语言坍塌

    The Multilingual Alignment Paradox: Preference Conflict Hurts Alignment but Prevents Language Collapse

    [https://arxiv.org/abs/2612.36379](https://arxiv.org/abs/2612.36379)

    该研究揭示了一个多语言对齐悖论：跨语言偏好冲突虽然会降低模型对偏好的把握准确性，但能够防止模型在面对少数语言输入时退化为英文回复，从而保护语言保真度。

    

    在语言不平衡的训练条件下，保持特定语言的偏好是具有挑战性的，尤其是当不同语言之间的偏好存在冲突时。我们使用从全球舆论数据中构建的受控偏好数据集来研究这种相互作用，改变语言不平衡程度和跨语言偏好冲突。在四个多语言大语言模型上，我们比较了监督微调（SFT）和直接偏好优化（DPO）。随着不平衡程度的增加，SFT在很大程度上保留了输入语言，但失去了偏好准确性；而DPO则越来越多地对少数语言输入产生英文回复，尤其是在各语言偏好一致的情况下。这揭示了一个多语言对齐悖论：偏好冲突降低了偏好准确性，但能够保护语言保真度。当英语与每种少数语言的比例达到100:1时，偏好冲突减少了所有四个模型的英语回退现象，并将DPO后的平均语言与偏好联合准确率从43.2%提升至（摘要在此处截断）……

    arXiv:2612.36379v1 Announce Type: new  Abstract: Preserving language-specific preferences is challenging under language-imbalanced training, especially when preferences conflict across languages. We study this interaction using a controlled preference dataset derived from global opinion data, varying language imbalance and cross-language preference conflict. Across four multilingual LLMs, we compare supervised fine-tuning (SFT) and direct preference optimization (DPO). As imbalance increases, SFT largely preserves the input language but loses preference accuracy, whereas DPO increasingly produces English responses to minority-language inputs, especially under shared preferences. This reveals a multilingual alignment paradox: preference conflict reduces preference accuracy but can protect language fidelity. At an English-to-each-minority ratio of 100:1, conflict reduces English fallback across all four models and raises mean joint language-and-preference accuracy after DPO from 43.2\% t
    
[^64]: 线性欺骗探针究竟检测到了什么？

    What Do Linear Deception Probes Actually~Detect?

    [https://arxiv.org/abs/2612.36358](https://arxiv.org/abs/2612.36358)

    该论文发现广泛使用的线性欺骗探针实际检测的是指令诱发的“人格状态”而非模型输出的真实性，并提出了一种固定指令框架、对比真假后续回答的匹配差异构建方法，以更准确地检测欺骗行为。

    

    在语言模型激活上训练的线性探针能够在多种设置中检测策略性欺骗，但其性能在不同任务和层之间差异显著，这引发了一个根本性问题：线性欺骗探针究竟检测到了什么？我们证明，一种广泛使用的表示工程构建方法主要捕捉的是由指令诱发的人格状态。其训练样本对在保持助手后续回答固定且真实的情况下，对比诚实指令与欺骗指令。受控干预实验揭示，探针分数对指令框架的敏感程度远高于对输出真实性的敏感程度。此外，良性的角色扮演指令在指令诱发的偏移中占了很大比重，这表明所学到的信号并非欺骗所特有。我们提出了一种匹配差异构建方法，在保持指令框架固定的情况下对比真实与虚假的后续回答。在12个（原文在此处截断）

    arXiv:2612.36358v1 Announce Type: new  Abstract: Linear probes trained on language-model activations can detect strategic deception across diverse settings, yet their performance varies substantially across tasks and layers, raising a fundamental question: \emph{what do linear deception probes actually detect?} We show that a widely used representation-engineering construction primarily captures an instruction-induced persona state. Its training pairs contrast honest and deceptive instructions while holding the assistant's continuation fixed and truthful. Controlled interventions reveal that probe scores are substantially more sensitive to instruction framing than to output truthfulness. Moreover, benign role-playing instructions account for much of the instruction-induced shift, indicating that the learned signal is not specific to deception. We introduce a matched-difference construction that contrasts true and false continuations while holding instruction framing fixed. Across 12 mo
    
[^65]: 一致并非对齐：测量LLM评审面板中的共同分歧

    Agreement Is Not Alignment: Measuring Shared Divergence in LLM Judge Panels

    [https://arxiv.org/abs/2612.36354](https://arxiv.org/abs/2612.36354)

    本文提出“共同评审分歧百分比”（SDP）这一新指标，揭示LLM评审之间的高一致性并不等于与人类对齐——在去除人类评分噪声后，评审共享的变异中有19-48%无法由人类偏好解释。

    

    由LLM评审组成的面板越来越多地被用于评估模型输出，而评审之间的一致性常被视为它们能够反映人类判断的证据。我们在涵盖聊天机器人偏好、摘要和机器翻译的七个基准上发现，六位评审彼此之间的一致性高于其与人类的一致性。然而，这一差距无法区分人类评分中的噪声与评审之间的共同偏差。我们将此前用于比较两组人类评分者的Spearman衰减校正方法改造为“共同评审分歧百分比”（SDP），在去除人类评分者之间的独立噪声后，估计评审所共享的变异中有多少无法被人类偏好解释。在七个基准中的五个上，SDP发现评审共享的变异中有19-48%无法由人类偏好解释（前提是假设人类评分者之间不存在系统性偏差）。我们还测试了五种旨在改善与人类对齐的常见缓解策略……（摘要原文在此处被截断）

    arXiv:2612.36354v1 Announce Type: new  Abstract: Panels of LLM judges increasingly evaluate model outputs, and agreement among the judges is often read as evidence that they track human judgment. Across seven benchmarks spanning chatbot preferences, summarization and machine translation, we find that six judges agree more with one another than with humans. However, this gap cannot distinguish noisy human ratings from shared judge bias. We adapt Spearman's correction for attenuation, used before to compare two groups of human raters, into the Shared Judge Divergence Percentage (SDP), which estimates how much of the variation shared by judges is unexplained by human preference once independent noise among human raters is removed. On five of the seven benchmarks, SDP finds that 19-48% of the variation the judges share is not explained by human preference, assuming human raters share no systematic bias. We test five common mitigation strategies intended to improve alignment with humans and
    
[^66]: SPARK：从基础模型表征到创意生成的可控反馈

    SPARK: From foundation-model representations to controllable feedback for creative ideation

    [https://arxiv.org/abs/2612.36348](https://arxiv.org/abs/2612.36348)

    SPARK框架无需微调，就能把冻结基础模型的内部表征转化为适应用户已有想法的可控创意提示，在替代用途任务中可有效预测并引导人类创意的独创性。

    

    语言模型能够评估开放性的人类想法，但如何解读这些评估背后的内部特征，并将其转化为可控的反馈，仍然是一个悬而未决的挑战。我们提出了SPARK（基于稀疏自编码器探测的可操作表征键），这是一个无需微调的框架，能够将冻结的基础模型读出转换为适应用户先前想法的提示选择器。SPARK通过密集表征对进行中的想法进行评分，并将读出权重投影到冻结的稀疏自编码器（SAE）特征上。随后，参考共激活图将激活的历史特征与未激活的目标特征联系起来，以检索具体的示例提示。在替代用途任务（AUT）中，SPARK能够预测人类独创性，区分针对更高与较低独创性的提示（正向提示与负向提示），并传递所需的目标特征。这些效应在两个模型家族中均得到复现，并扩展到了词语联想任务……（摘要原文在此处截断）

    arXiv:2612.36348v1 Announce Type: cross  Abstract: Language models can evaluate open-ended human ideas, but interpreting the internal features behind those evaluations and turning them into controllable feedback remains an open challenge. We introduce SPARK (Sparse-autoencoder Probing for Actionable Representation Keys), a framework that converts a frozen foundation-model readout into a cue selector adapted to a user's prior ideas without fine-tuning. SPARK scores ongoing ideas from dense representations and projects readout weights onto frozen sparse autoencoder (SAE) features. A reference coactivation graph then links active history features to inactive targets to retrieve concrete example cues. In the Alternative Uses Task (AUT), SPARK predicts human originality, separates cues targeting higher versus lower originality (positive versus negative cues), and delivers requested target features. These effects replicate across two model families and extend to word association tasks and sh
    
[^67]: ThinkVoice-Santral：一个土耳其语呼叫中心语音识别评测集

    ThinkVoice-Santral: A Turkish Call Center ASR Evaluation Set

    [https://arxiv.org/abs/2612.36347](https://arxiv.org/abs/2612.36347)

    该论文发布了 ThinkVoice-Santral——一个面向土耳其语呼叫中心场景的 ASR 评测集，包含 2.45 小时人工校验的电话通话语音数据，用于衡量现有基准无法反映的 ASR 系统在噪声大、口语化的真实客服电话中的表现。

    

    随着语音智能体和呼叫中心分析的日益普及，评估自动语音识别（ASR）系统在客户通话中的表现变得愈发重要。广泛使用的基准测试在这一目的上价值有限：在干净录音上取得较低错误率的系统，在充满噪声且即兴表达的电话通话中可能表现明显更差。对于土耳其语而言，由于开放的对话式电话数据十分稀缺，这一差距难以衡量。我们提出了 **ThinkVoice-Santral**，一个面向土耳其语呼叫中心语音识别的评测集。它包含 2.45 小时经人工校验的客户语音，共 1,759 个片段，来自 10 名说话人通过电话线路与语音智能体进行的 104 通角色扮演通话，涵盖四个领域中的八个客服场景。这些通话在标准条件和挑战性条件下录制，后者包括口语化表达、背景噪声、拼写报读等（摘要在此处截断）。

    arXiv:2612.36347v1 Announce Type: new  Abstract: As voice agents and call center analytics become widespread, it is increasingly important to assess how automatic speech recognition (ASR) systems perform on customer calls. Widely used benchmarks are of limited value for this purpose: a system that achieves a low error rate on clean recordings may perform considerably worse on telephone calls, which are noisy and spontaneous. For Turkish, this gap is difficult to measure, as open conversational telephone data is scarce. We introduce \textbf{ThinkVoice-Santral}, an evaluation set for Turkish call center speech recognition. It comprises 2.45 hours of manually verified customer speech in 1,759 segments from 104 role-played calls to voice agents over a telephone line, made by 10 speakers and covering eight customer service scenarios in four domains. The calls were recorded under a standard and a challenging condition, the latter including colloquial speech, background noise, spelling and e-
    
[^68]: 可解释特征之间的多对多稀疏路由

    Many-to-Many Sparse Routing between Interpretable Features

    [https://arxiv.org/abs/2612.36334](https://arxiv.org/abs/2612.36334)

    该论文通过在固定输入与输出特征字典之间拟合稀疏线性映射来建模MLP子层中可解释特征的多对多路由，其路由系数不仅能重建MLP输出，还可预测模型对特征干预的响应，并揭示出可加性组合的语义路由电路。

    

    我们通过在固定的输入与输出特征字典之间拟合一个稀疏线性映射，研究可解释特征如何在MLP子层内进行组合，从而表示多对多的特征路由。尽管该路由器被训练用于重建MLP的输出，但其各个系数能够预测MLP对针对性特征干预的响应方向和幅度，即使对应的输出特征仍处于未激活状态。在Qwen2.5-1.5B中不同深度的MLP上，我们研究了学习到的路由器的结构特征和预测能力。我们识别出两个电路，展示了路由模式如何以加性方式组合从而产生更复杂的行为：一个是展现出语义组合特性的代词与句首电路，另一个是展现出上下文依赖强化特性的冠词与介词电路。将我们的分析扩展至Gemma 3 1B和Qwen2.5-7B后，学习到的路由器的结构与预测特性依然……

    arXiv:2612.36334v1 Announce Type: cross  Abstract: We investigate how interpretable features combine across an MLP sublayer by fitting a sparse linear map between fixed input and output feature dictionaries, representing many-to-many feature routing. Although trained to reconstruct the MLP output, the router's individual coefficients predict the direction and magnitude of the MLP response to targeted feature interventions, even when the corresponding output features remain inactive. Across MLPs at varying depths in Qwen2.5-1.5B, we study the learned router's structural characteristics and predictive power. We identify two circuits that demonstrate how routing patterns can combine additively to produce more complex behaviors: a pronoun-and-sentence-start circuit exhibiting semantic composition, and an article-and-preposition circuit exhibiting context-dependent reinforcement. Extending our analyses to Gemma 3 1B and Qwen2.5-7B, the learned routers' structural and predictive properties p
    
[^69]: 利用人机协作写作中的对话进行贡献归因

    Leveraging Dialogues for Contribution Attribution in Human-AI Co-Writing

    [https://arxiv.org/abs/2612.36315](https://arxiv.org/abs/2612.36315)

    该论文提出利用人机协作写作背后的对话记录来归因人类与AI各自的贡献，包括直接基于LLM的归因方法和DART方法两种途径。

    

    基于对话的大语言模型（LLM）助手已将AI辅助写作转变为多轮的人机协作写作过程。随着这一转变，了解各方贡献了多少变得非常重要，尤其是在写作者需要反思或说明其AI使用情况的情境中。然而，对这些贡献进行归因十分困难，因为思想和措辞可能在人类与AI的多轮交互中被反复引入、修改和组合，使得仅从最终成品难以追溯其来源。支撑协作写作的对话记录了文字和思想如何产生与演变，使其成为一个丰富但尚未被充分探索的归因证据来源。因此，我们提出了两种利用对话来归因人类与AI之间形式和内容贡献的方法：基于LLM的归因方法，直接从对话中估计贡献；以及DART（基于对话的递归轨迹归因方法，原文在此处被截断）。

    arXiv:2612.36315v1 Announce Type: cross  Abstract: Chat-based large language model (LLM) assistants have transformed AI-assisted writing into a multi-turn human-AI co-writing process. With this shift, understanding how much each party contributed becomes important, especially in contexts where writers need to reflect on or account for their AI use. However, attributing these contributions is difficult because ideas and wording can be introduced, revised, and combined repeatedly across human and AI turns, making their origins hard to recover from the final artifact alone. The dialogue underlying co-writing records how words and ideas emerge and evolve, making it a rich but underexplored source of evidence for attribution. We therefore present two approaches that leverage this dialogue to attribute form and content contributions between human and AI: LLM-based attribution, which directly estimates contributions from the dialogue, and DART (Dialogue-based Attribution through Recursive Tra
    
[^70]: CROWS：一个多语言语音语料库与面向对抗性激励式众包的数据整理框架

    CROWS: A Multilingual Speech Corpus and a Curation Framework for Adversarially Incentivized Crowdsourcing

    [https://arxiv.org/abs/2612.36307](https://arxiv.org/abs/2612.36307)

    CROWS发布了一个涵盖16种语言、约82万条语音的多语言语音数据集，并提出一套数据整理框架，用以识别和应对奖励激励式众包中的对抗性行为（如偏离内容、敷衍朗读和合成语音），揭示了激励机制对语音数据分布的影响。

    

    CROWS（CRowdsourced Open World Speech，众包开放世界语音）是一个涵盖16种语言的多语言语音数据集，并附带一个数据整理框架，用于刻画基于奖励的提示朗读如何影响大规模多语言语音质量。公开发布的数据包含约82.1万条语音（约8千小时音频），来自约4.6万名不同的贡献者，这些数据是在贡献者授予使用权限的前提下，从最初547万条语音中整理而成的。奖励驱动的众包数据收集能够快速获取来自长尾说话人群体的音频，涵盖多样化的口音和方言、不同的录音设备以及广泛的提示朗读内容集。然而，这也引入了对抗性行为，例如偏离目标的内容、不专心的朗读以及高保真的合成语音。我们发布了一个便于审计且经过整理的数据集，并通过实证分析展示了激励机制如何塑造底层数据分布。

    arXiv:2612.36307v1 Announce Type: cross  Abstract: CROWS (CRowdsourced Open World Speech) is a multilingual speech dataset encompassing 16 languages, accompanied by a curation framework designed to characterize how rewards-based prompt reading affects large-scale multilingual speech quality. The public release contains roughly 821k utterances (about 8k hours of audio) from approximately 46k distinct contributor profiles, curated from an initial pool of 5.47M utterances under contributor-granted usage rights. Rewards-driven crowdsourced data collection enables rapid acquisition of audio from long-tail speaker populations, diverse accents and dialects, varied recording devices, and broad prompt reading sets. However, it also introduces adversarial behaviors such as off-target content, inattentive readings, and high fidelity synthetic speech. We release an audit-friendly and curated dataset with empirical analyses showing how incentive structures have shaped the underlying data distributi
    
[^71]: 三个领域，一个方向：推理校准引导可跨领域迁移

    Three Domains, One Direction: Reasoning-Calibration Steering Transfers Across Domains

    [https://arxiv.org/abs/2612.36266](https://arxiv.org/abs/2612.36266)

    该研究发现从数学、代码和逻辑多领域汇集激活中提取的单一引导向量即可实现跨领域的推理校准迁移，在 MATH-500 上最高带来 14.2 个百分点的准确率提升。

    

    激活引导通过从内部表征中提取的方向在推理阶段修改模型行为。对于推理校准而言，从一个领域提取的向量可以迁移到其他领域，但这种迁移的几何基础、其对模型的依赖性，以及跨领域汇集提取数据的收益仍缺乏充分刻画。我们使用可引导推理校准（Steerable Reasoning Calibration, SEAL）来研究这些问题。我们将从数学、代码和逻辑领域独立提取的向量，与从汇集激活中提取的向量以及通过对归一化领域方向取平均得到的组合向量进行比较。我们使用 DeepSeek-R1-Distill-Qwen-1.5B 和 7B 模型，在 MATH-500、APPS 和 LogiQA2 上评估了全部五个向量。单个汇集向量即可支持跨三个领域的校准。相对于未引导的基线，汇集引导在 MATH-500 上分别提升准确率 14.2 和 4.8 个百分点，同时降低了平均生成……（原文摘要在此处截断）

    arXiv:2612.36266v1 Announce Type: new  Abstract: Activation steering modifies model behavior at inference time using directions extracted from internal representations. For reasoning calibration, vectors extracted from one domain can transfer to others, but the geometric basis of this transfer, its dependence on the model, and the benefits of pooling extraction data across domains remain insufficiently characterized. We study these questions using Steerable Reasoning Calibration (SEAL). We compare vectors extracted independently from mathematics, code, and logic with a vector extracted from pooled activations and a combined vector formed by averaging normalized domain directions. We evaluate all five vectors on MATH-500, APPS, and LogiQA2 using DeepSeek-R1-Distill-Qwen-1.5B and 7B. A single pooled vector supports calibration across all three domains. Relative to the unsteered baseline, pooled steering improves MATH-500 accuracy by 14.2 and 4.8 percentage points while reducing mean gene
    
[^72]: RLPgR：基于依赖感知进度奖励的强化学习

    RLPgR: Reinforcement Learning from Dependency-Aware Progress Rewards

    [https://arxiv.org/abs/2612.36261](https://arxiv.org/abs/2612.36261)

    RLPgR 通过将 rollout 解析为进度依赖图（PDG），并在节点层面以小而保持符号的因子重缩放 GRPO 组相对优势，解决了 GRPO 将轨迹优势均匀广播至所有 token 的粗糙信用分配问题，同时保持结果导向的稳定性并避免奖励劫持。

    

    组相对策略优化（GRPO）为语言模型推理中基于结果的强化学习提供了一种稳定的方案，但其信用分配较为粗糙：它将单一轨迹优势广播到每一个 token，而不考虑各个步骤对结果的独立贡献。我们将这一问题称为“均匀广播失效模式”，并提出 RLPgR 来加以解决——RLPgR 是对现有 GRPO 优势进行的一种依赖感知式重缩放。RLPgR 将每条 rollout 解析为进度依赖图，其中每个节点将一段连续的步骤分组为具有可局部验证产物的里程碑级单元，并有向边将节点与其所依赖的产物连接起来。利用该 PDG，RLPgR 在节点层面使用一个小的、有界的、保持符号不变的因子对组相对优势进行重缩放。这既保留了由结果主导的 rollout 方向，又使每一步的更新更好地反映其依赖角色，从而避免了密集塑形奖励所带来的奖励劫持漂移。

    arXiv:2612.36261v1 Announce Type: new  Abstract: Group-relative policy optimization (GRPO) provides a stable recipe for outcome-based RL on language model reasoning, but its credit assignment is coarse: it broadcasts a single trajectory advantage to every token, regardless of how individual steps contribute to the outcome. We call this the uniform-broadcast failure mode and address it with RLPgR, a dependency-aware rescaling of the existing GRPO advantage. RLPgR parses each rollout into a Progress Dependency Graph (PDG), where each node groups a contiguous span of steps into a milestone-level unit with a locally validatable artifact, and directed edges connect a node to the artifacts it depends on. Using the PDG, RLPgR rescales the group-relative advantage by a small, bounded, sign-preserving factor at the node level. This preserves the outcome-governed rollout direction while each step's update better reflects its dependency role, avoiding the reward-hacking drift of densely shaped pr
    
[^73]: 后训练循环在混合大语言模型中确实有效

    Post-Training Loops Do Work in Hybrid LLMs

    [https://arxiv.org/abs/2612.36244](https://arxiv.org/abs/2612.36244)

    该论文证明仅通过后训练即可让预训练混合大语言模型将其中间层循环运行两次，从而在数学、科学和代码任务上显著提升推理准确率，同时大幅减少思考token的消耗。

    

    循环Transformer通过重用层来为每个token投入更多计算。一个预训练模型能否通过将其中间层运行两次而学会更好地推理？我们证明，在9B和27B混合模型上，仅靠后训练就足以实现这一点。我们训练共享的中间层，冻结其周围的层，并使用一个小型门控来控制第一遍传递给第二遍的信息。在数学和科学问题上，当两次运行均恰好使用1,024个思考token时，循环模型比同等规模的单遍模型在9B上高出4.8个百分点，在27B上高出4.7个百分点。在65K生成预算下，我们的27B模型在数学、科学和代码任务上取得88.3%的成绩，高于预训练模型的86.0%，且平均使用的思考token减少50%。在9B模型上，保持独立的循环状态但共享同一个注意力缓存，可以在相同思考长度下保留91%的第二遍增益，且无需重新训练，也无需为每个token增加额外的注意力KV内存。

    arXiv:2612.36244v1 Announce Type: cross  Abstract: Looped Transformers spend more compute per token by reusing layers. Can a pretrained model learn to reason better by running its middle layers twice? We show that post- training alone is enough on 9B and 27B hybrid models. We train the shared middle layers, freeze the surrounding layers, and use a small gate to control what the first pass sends to the second. On math and science problems where both runs use exactly 1,024 thinking tokens, looping beats matched single-pass models by 4.8 percentage points on 9B and 4.7 on 27B. With a 65K generation budget, our 27B model scores 88.3% across math, science, and code, up from 86.0% for the pretrained model, with 50% fewer thinking tokens on average. On 9B, keeping separate recurrent states but sharing one attention cache preserves 91% of the second-pass gain at equal thinking length, with no retraining and no extra attention KV memory per token.
    
[^74]: Confucius4-T3PO：基于帕累托策略优化的同声传译

    Confucius4-T3PO: simulTaneous Translation via pareTo Policy Optimization

    [https://arxiv.org/abs/2612.36232](https://arxiv.org/abs/2612.36232)

    提出Confucius4-T3PO同声传译模型，通过SIBS构建与模型对齐的段落对齐数据实现流式冷启动，并采用FAT-GRPO利用满意帕累托优势有效权衡翻译质量与延迟这一冲突目标。

    

    同声机器翻译（SiMT）必须通过每一步不可撤销的读/写决策来平衡翻译质量与延迟。将大语言模型适配到这一场景，既需要合适的流式监督，也需要对相互冲突的目标进行有效优化。我们提出了Confucius4-T3PO，这是一个通过两阶段流程训练的文本到文本同声翻译模型。首先，逐句迭代束搜索分割（SIBS）以目标模型自身作为翻译器来构建段落对齐的数据。该方法将延迟引导的分割采样与软语言学权重相结合，并采用以全文翻译质量评分的迭代束搜索，为流式冷启动提供与模型对齐的监督。其次，前沿感知轨迹GRPO（FAT-GRPO）通过共享前缀的备选方案来增强采样的轨迹，以探索更早或更晚的输出时机。其满意帕累托优势（SPA）优先考虑质量感知的……（原文在此处截断）

    arXiv:2612.36232v1 Announce Type: new  Abstract: Simultaneous machine translation (SiMT) must balance translation quality against latency through irrevocable READ/WRITE decisions at every step. Adapting a large language model to this setting requires both suitable streaming supervision and effective optimization of conflicting objectives. We present Confucius4-T3PO, a text-to-text SiMT model trained through a two-stage pipeline. First, Sentence-wise Iterative Beam Search Segmentation (SIBS) constructs segment-aligned data using the target model itself as the translator. It combines latency-guided segmentation sampling with soft linguistic weights and iterative beam search scored by full-text translation quality, providing model-aligned supervision for streaming cold-start. Second, Frontier-Aware Trajectory-GRPO (FAT-GRPO) augments sampled rollouts with shared-prefix alternatives that explore earlier or later commitment. Its Satisficing Pareto Advantage (SPA) prioritizes quality-aware P
    
[^75]: 论层级结构的几何形态：视觉与语言Transformer的实证研究

    On the Geometry of Hierarchy: An Empirical Study in Vision and Language Transformers

    [https://arxiv.org/abs/2612.36231](https://arxiv.org/abs/2612.36231)

    该研究提出子空间包含与特征并发激活两种测量方法，实证发现视觉与语言Transformer会以嵌套子空间的几何形式在其表征中编码数据的层级分类结构。

    

    数据中的层级结构是否会成为模型表征中的层级结构？如果是，它以何种几何形式呈现？用于标注视觉和语言数据集的分类体系通常是层级化的，但在这些数据上训练的网络从未被告知“比格犬是狗、是动物、是生物”；因此，模型表征是否携带分类树、以及以何种形态存在，必须通过实证检验来回答。我们定义了两种测量方法：一是子概念的子空间是否包含于其父概念的子空间之中，二是父概念的特征是否与子概念并发激活。在合成数据上训练的小型Transformer中，树状结构的训练数据会产生嵌套的子空间，而无层级结构的数据则不会。类似地，在我们测试的所有预训练大型视觉模型、语言模型和视觉-语言模型（VLM）家族中——针对VLM检查其图像编码器——均存在层级嵌套现象，且与真实语义树对齐。

    arXiv:2612.36231v1 Announce Type: cross  Abstract: Does hierarchy in the data become hierarchy in the representation, and if so, in what geometric form? The taxonomies that label vision and language datasets are often hierarchical, but a network trained on them is never told that a beagle is a dog, an animal, or a living thing; so whether a model's representations carry the taxonomic tree, and in what shape, must be tested empirically. We define two measurements: whether a child concept's subspace is contained in its parent's, and whether the parent's feature fires concurrently with the child's. In small transformers trained on synthetic data, tree-structured training data gives rise to nested subspaces, whereas data without hierarchical structure does not. Similarly, across all families of pretrained large vision, language, and vision-language models (VLMs) we tested - examining the image encoders of the latter - hierarchical nesting is present, aligns with the ground-truth semantic t
    
[^76]: FlowReasoning：基于大语言模型的运动到语言微表情识别框架

    FlowReasoning: Motion-to-Language Framework for Micro-Expression Recognition with LLMs

    [https://arxiv.org/abs/2612.36221](https://arxiv.org/abs/2612.36221)

    提出FlowReasoning框架，将起始帧-顶点帧光流编码为结构化区域级运动证据并融合FACS引导推理，使冻结的大语言模型无需领域微调即可在微表情识别任务上达到领先性能。

    

    微表情识别（MER）需要解析细微的面部动态，而通用的多模态大语言模型（MLLM）难以直接从起始帧-顶点帧图像中推断这些动态，同时现有的基于大模型的方法通常需要领域特定的训练或适配。在本文中，我们提出了FlowReasoning，一个使用冻结大语言模型（LLM）的运动到语言微表情识别框架。FlowReasoning估计并补偿主要的全局位移，将起始帧-顶点帧光流编码为结构化的区域级运动证据，并结合面部动作编码系统（FACS）引导的推理来进行情绪预测和基于运动的解释。在MEGC2019复合数据库评估协议下，FlowReasoning在复合3DB基准上取得了80.13%的UF1和79.96%的UAR。它在SMIC、CASME II和SAMM上持续优于直接视觉提示方法，并超过了微调的（摘要在此处截断）

    arXiv:2612.36221v1 Announce Type: cross  Abstract: Micro-expression recognition (MER) requires resolving subtle facial dynamics that are difficult for general-purpose multimodal large language models (MLLMs) to infer directly from onset-apex images, while existing large-model-based methods typically require domain-specific training or adaptation. In this paper, we propose FlowReasoning, a motion-to-language framework for MER with frozen large language models (LLMs). FlowReasoning estimates and compensates for dominant global displacement, encodes onset-apex optical flow as structured region-level motion evidence, and incorporates Facial Action Coding System (FACS)-guided reasoning for emotion prediction and motion-referenced explanations. Under the MEGC2019 Composite Database Evaluation protocol, FlowReasoning achieves 80.13% UF1 and 79.96% UAR on the composite 3DB benchmark. It consistently outperforms direct visual prompting across SMIC, CASME II, and SAMM, and exceeds the fine-tuned
    
[^77]: BeliefGraph：面向长期智能体记忆的与查询无关的冲突检测与解决

    BeliefGraph: Query-Independent Conflict Detection and Resolution for Long-Term Agent Memory

    [https://arxiv.org/abs/2612.36217](https://arxiv.org/abs/2612.36217)

    BeliefGraph是一个长期智能体共享记忆层，它在事实写入时（与查询无关）检测跨主题冲突，并依据团队自定义的规则契约来加以解决。

    

    团队聊天频道中的AI同事需要为众多成员在数月间维护一份共享记忆。这份记忆的难点在于冲突，而非召回。关于某一主题的新事实可能悄无声息地使关于另一主题的旧判断失效，而且两人之间也可能存在分歧。我们提出BeliefGraph，一个记忆层，它在事实写入时检测此类跨主题冲突，独立于任何查询，并依据一份“契约”（每个团队自行编写的规则文件）来解决这些冲突。对同一个人而言，最新的陈述获胜；跨人员之间，两种陈述都保留，直到某人做出裁决，或由指定的主题负责人裁定获胜。一个语言模型智能体将每条新事实与关联维基页面上的事实进行比较，由确定性代码淘汰落败的事实并记录决策。在一个植入了跨主题冲突的企业金融基准上，我们分别对检测、解决、服务和回答进行评分，因此正确的答案无法掩盖未修复的记忆。

    arXiv:2612.36217v1 Announce Type: cross  Abstract: AI coworkers in a team's chat channels need one shared memory for many people over many months. The hard problem for that memory is conflict, not recall. A new fact on one topic can silently invalidate an older judgment on another, and two people can disagree. We present BeliefGraph, a memory layer that detects such cross-topic conflicts when a fact is written, independent of any query, and settles them under a contract, a rule file that each team writes. For one person the newest statement wins. Across people, both statements stay until a person decides, or a named owner of the topic wins. A language-model agent compares each new fact with facts on linked wiki pages, and deterministic code retires the losing fact and records the decision. On a corporate-finance benchmark with planted cross-topic conflicts, we score detection, resolution, serving, and answering separately, so a correct answer cannot hide an unrepaired memory. In the si
    
[^78]: 权重空间编程作为知识编辑：智能体策略的探索性研究

    Weight-Space Programming as Knowledge Editing: An Exploratory Study of Agent Strategies

    [https://arxiv.org/abs/2612.36214](https://arxiv.org/abs/2612.36214)

    该研究探索了语言模型智能体在无梯度权重空间知识编辑中的策略，发现智能体主要依赖参数知识中已有的编辑方法而非基于实际读取的权重构建新方法，并将其中最新颖的构造整合为一种在保持ROME效能的同时减少附带变化的通用编辑方法。

    

    Takehi 等人（2026）已经证明，前沿语言模型能够在不使用基于梯度训练的情况下读取和编辑小型网络的权重。我们探究智能体在将这种能力应用于知识编辑（一项具有成熟评估方法和既定方法的任务）时会采用哪些策略。我们首先检验通用的权重读取能力是否仅出现在更新的模型中。随后，我们让智能体在一个无梯度的沙盒环境中进行编辑，目标是改变 Pythia-14M 的下一个词预测，并进一步将反事实事实插入 GPT-2 XL。尽管声称具备读取权重的能力，智能体在很大程度上仍依赖从其参数知识中检索到的编辑方法，而不是根据它们在模型中测量和读取的内容推导出新的构造。我们将智能体最新颖的构造整合为一种通用编辑方法，该方法在保持 ROME 效能的同时减少了附带变化，而它们更为特殊的机制则能够迁移。

    arXiv:2612.36214v1 Announce Type: new  Abstract: Takehi et al. (2026) have shown that frontier language models can read and edit the weights of small networks without gradient-based training. We ask which strategies agents use when they apply this ability to knowledge editing, a task with well established evaluation and established methods. We first examine whether general weight reading abilities only emerge with newer models. We then let agents edit in a gradient-free sandbox with the goal to change next-token predictions in Pythia-14M and furthermore insert counterfactual facts into GPT-2 XL. Despite their claimed ability to read weights, agents largely fall back on editing methods retrieved from their parametric knowledge rather than deriving new constructions from what they measure and read in the model. We consolidate the agents' most novel constructions into a general editing method, which reduces collateral change at ROME's efficacy, while their more unusual mechanisms transfer
    
[^79]: DepthGate：面向大语言模型指令-数据分离的深度感知门控引导

    DepthGate: Depth-Aware Gated Steering for Instruction-Data Separation in LLMs

    [https://arxiv.org/abs/2612.36208](https://arxiv.org/abs/2612.36208)

    DepthGate 提出一种深度感知框架，通过在模型逐层计算中引入角色感知门控机制，将指令-数据分离从输入格式层面扩展到隐藏状态计算层面，从而在模型内部抵御提示注入攻击。

    

    大语言模型通常在同一上下文中处理指定任务的可信指令和提供任务相关内容的不可信数据。当嵌入在不可信数据中的对抗性指令覆盖了可信任务时，就会产生提示注入攻击。指令-数据分离使这种角色边界变得明确，但现有方法是通过系统级控制或输入级角色编码来实施分离，而在模型逐层（深度方向）计算过程中对该边界的处理在很大程度上尚未被明确规定。我们提出了 DepthGate，这是一个深度感知框架，它将指令-数据分离从输入格式化层面扩展到隐藏状态计算层面，将可信的角色边界带入逐层模型计算之中。DepthGate 通过三种互补机制实现这一目标：角色条件引导机制引入连续的角色感知门控来控制数据表示的重定向，同时保持指令表示不变……（原文摘要在此处截断）

    arXiv:2612.36208v1 Announce Type: cross  Abstract: Large language models often process trusted instructions that specify the task and untrusted data that supply task-relevant content within the same context. Prompt injection arises when adversarial instructions embedded in untrusted data override the trusted task. Instruction-data separation makes this role boundary explicit, but existing approaches enforce it through system-level controls or input-level role encoding, leaving its treatment during depth-wise model computation largely unspecified. We introduce DepthGate, a depth-aware framework that extends instruction-data separation from input formatting to hidden-state computation, carrying the trusted role boundary into depth-wise model computation. DepthGate achieves this through three complementary mechanisms. Role-Conditioned Steering introduces continuous role-aware gates to control the redirection of data representations, while keeping instruction representations unchanged and 
    
[^80]: 从规则到概念再回归：学习关系抽象以实现多跳推理

    From Rules to Concepts and Back: Learning Relational Abstractions for Multi-Hop Reasoning

    [https://arxiv.org/abs/2612.36184](https://arxiv.org/abs/2612.36184)

    提出CBM-Cortex概念瓶颈模型，无需概念监督即可从归纳规则中自动学习关系抽象概念，利用这些概念在可证明保持推理结果的前提下压缩规则系统并提出新规则，在CLUTRR多跳推理任务上实现更强的泛化能力。

    

    多跳推理器在处理未见过的关系组合时常常失败，即使所学规则之间共享相同的模式。我们提出了CBM-Cortex，一个概念瓶颈模型（CBM），它从归纳出的规则中学习概念，并利用这些概念重塑规则系统本身。一个冻结的语言模型负责提取事实，一个符号学习器从短链监督中归纳递归规则。在多条规则中反复扮演相同角色的关系会自然产生共享概念，而无需直接的概念监督。我们证明了：通过这些概念对完整的规则族进行因子分解，可以在最小不动点处保留所有原始关系分数。对于不完整的规则族，学习器使用相同的概念提出新规则，并在递归闭包下检验其推论。在没有金标准图谱或手写逆规则的情况下，CBM-Cortex从1,815个CLUTRR故事中发现了四个亲缘关系概念，并将167条规则压缩为154条。在十跳问题上，它取得了4（原文摘要在此处被截断）

    arXiv:2612.36184v1 Announce Type: cross  Abstract: Multi-hop reasoners often fail on unseen relation combinations, even when learned rules share a pattern. We introduce CBM-Cortex, a concept bottleneck model (CBM) that learns concepts from induced rules and uses them to reshape the rule system itself. A frozen language model extracts facts and a symbolic learner induces recursive rules from short-chain supervision. Relations that repeatedly play the same role across rules give rise to shared concepts without direct concept supervision. We prove that factoring complete rule families through these concepts preserves all original relation scores at the least fixed point. For incomplete families, the learner uses the same concepts to propose new rules and tests their consequences under recursive closure. From 1,815 CLUTRR stories without gold graphs or hand-written inverse rules, CBM-Cortex discovers four kinship concepts and compresses 167 rules to 154. On ten-hop questions, it achieves 4
    
[^81]: 平均而非累加：第二个相关段落可能降低大语言模型阅读器得出正确答案的几率

    Averaging, Not Adding: A Second Relevant Passage Can Lower an LLM Reader's Odds

    [https://arxiv.org/abs/2612.36181](https://arxiv.org/abs/2612.36181)

    论文发现大语言模型阅读器会以加权平均（倾向于更强的证据）而非累加的方式整合多个相关段落的证据，因此加入第二个较弱的相关段落反而可能降低正确答案的几率，说明段落的价值取决于整个检索列表的构成。

    

    检索增强生成（RAG）中的检索通常使用召回率和nDCG等指标进行调优，在这些指标下，添加相关段落永远不会降低列表的得分。我们测试了这一结论是否适用于阅读这些段落的大语言模型。在模型无法独立回答的NQ和TriviaQA问题上，我们给模型提供一个能导向正确答案的段落，并配有填充文本。然后我们用第二个相关段落替换填充文本，该段落长度相同，也能导向该答案，但支撑强度较弱。在全部十个开源权重模型（参数量从1.5B到72B）中，这都会降低正确答案出现的几率。在输出中，模型将两个段落的证据作为加权平均来组合，更倾向于较强的那个段落，而不是简单累加。然而，在包含十个不相关段落的列表中，同一段落反而会提高正确答案的几率。一个段落的贡献取决于列表中其余内容。

    arXiv:2612.36181v1 Announce Type: new  Abstract: Retrieval for retrieval-augmented generation is tuned with metrics like recall and nDCG, under which adding a relevant passage never lowers a list's score. We test whether this holds for the large language model that reads the passages. On questions from NQ and TriviaQA that a model cannot answer alone, we give it a passage that leads to the correct answer, with filler text. We then replace the filler with a second relevant passage of the same length, which also leads to that answer, but less strongly. In all ten open-weight models (1.5B to 72B parameters), this lowers the odds of that answer. In their outputs, the models combine the evidence of the two passages as a weighted average that leans on the stronger one, not as a sum. Yet in a list of ten with irrelevant passages, the same passage raises the odds. What a passage contributes depends on the rest of the list.
    
[^82]: 基于真实人类行为特征的用户动态：用于评估与训练工具调用智能体

    Human-Grounded User Dynamics for Evaluating and Training Tool-Calling Agents

    [https://arxiv.org/abs/2612.36176](https://arxiv.org/abs/2612.36176)

    本文基于真实人机对话形式化了六维用户交互状态，将动态用户模拟与轮次级评估统一，发现加入用户动态后智能体任务成功率下降7.97–14.95个百分点，且轮次级评估揭示了仅看最终结果会掩盖大量中间失败的“任务成功假象”。

    

    现有的工具调用基准测试使用大语言模型模拟器来评估智能体，这些模拟器将用户行为同质化为始终配合的对话，并主要依据最终结果进行评判。然而在实践中，真实用户会在对话中提出疑虑、暂缓批准、修改约束条件并要求验证。智能体在这些变化下性能会急剧下降，因此同质化的模拟器掩盖了真实的失败。以往的非协作型基准测试仅测试用户的固定特质（如不耐烦），而无法建模用户在多轮对话中的动态反应。同时，仅凭最终结果进行评判会遗漏降低交互质量的中间环节失败。基于真实的人机对话数据，我们形式化了一个六维用户交互状态，将动态用户模拟与轮次级评估统一起来。在 τ³-bench 中加入七种固定目标的用户动态后，五个智能体的任务成功率下降了 7.97 至 14.95 个百分点。轮次级评估揭示了一种“任务成功的假象”：71.0–91.8% 的……

    arXiv:2612.36176v1 Announce Type: new  Abstract: Tool-calling benchmarks evaluate agents with LLM simulators that homogenize user behavior into uniformly cooperative dialogues and judge mainly by final outcomes. In practice, real users raise concerns, withhold approval, revise constraints, and request verification during dialogue. Agents degrade sharply under these shifts, so homogenized simulators mask real failures. Prior non-collaborative benchmarks test only fixed traits such as impatience rather than modeling how users react across turns. Meanwhile, final outcomes alone miss intermediate failures that degrade interaction quality. Grounded in real human-agent conversations, we formalize a six-dimensional user interaction state unifying dynamic user simulation and turn-level evaluation. Adding seven fixed-goal user dynamics to $\tau^3$-bench reduces task success across five agents by 7.97-14.95 percentage points. Turn-level evaluation exposes an illusion of task success: 71.0-91.8% 
    
[^83]: 置信度有其组成部分：大语言模型语言化置信度背后的电路组件

    Confidence Has Parts: The Circuit Components Behind Verbalised Confidence in LLMs

    [https://arxiv.org/abs/2612.36174](https://arxiv.org/abs/2612.36174)

    该研究在电路组件的细粒度层面揭示了LLM语言化置信度的形成机制，识别出上下文处理、置信度方向计算和置信度转换三类专门化组件，并据此提出了能够可控干预模型置信度的目标组件干预方法。

    

    大语言模型（LLM）可以在回答中表达不确定性，但这些语言化置信度（VCs）往往过于自信。目前尚不清楚LLM是如何计算置信度分数的。近期研究通过缓存检索机制解释了语言化置信度的机制，即在答案生成后，残差流中出现一个置信度方向，随后在置信度token处被读取出来。我们在电路组件这一细粒度层面对该解释进行了深化。通过在两个模型和两个数据集上的实验，我们识别出三类专门化组件：（1）上下文处理组件，负责处理问题和答案；（2）置信度方向组件，负责计算一个高层次的置信度方向；（3）置信度转换组件（几乎全部是MLP模块），负责逐步将该方向转化为置信度token。我们还进一步明确了置信度在何时何地被缓存和检索。在此基础上，我们提出了目标组件干预方法，可以可控地改变……

    arXiv:2612.36174v1 Announce Type: cross  Abstract: LLMs can express uncertainty in their responses, but these verbalised confidences (VCs) tend to be overconfident. It remains unclear how LLMs compute confidence scores. Recent work interprets the mechanism of VC through cached retrieval, i.e., a confidence direction appears in the residual stream after the answer and is later read out at the confidence token. We refine this account at the fine-grained level of circuit components. Across two models and two datasets, we identify three specialised components: (1) context-processing components that process the question and answer, (2) confidence-direction components that compute a high-level confidence direction, and (3) confidence-converter components (almost all MLP blocks) that progressively translate that direction into confidence tokens. We also refine when and where confidence is cached and retrieved. Building on this, we introduce Targeted Component Steering, which controllably chan
    
[^84]: MedPreceptor：面向多轮医疗问诊中主动临床问询的解耦过程监督

    MedPreceptor: Decoupled Process Supervision for Active Clinical Inquiry in Multi-Turn Medical Consultations

    [https://arxiv.org/abs/2612.36143](https://arxiv.org/abs/2612.36143)

    MedPreceptor提出了一种无需修改医生端大模型的外部监督器，通过两阶段防泄露标注流程和决策引导选择性在策略蒸馏（DG-OPD）方法，实现对多轮医疗问诊中选择性干预监督，且监督信号可跨模型复用。

    

    有效的医疗问诊需要临床医生在多个轮次中引导获取关键信息。无论是临床医生还是医疗大语言模型（LLM），都可能出现重复提问、忽视相关证据或过早给出诊断的情况。现有方法通常直接对医生端大语言模型本身进行微调，这使得监督信号难以在不同模型之间复用。我们提出了MedPreceptor，一个外部监督器，它监控问诊过程并选择性地进行干预，而无需修改医生端大语言模型。我们设计了一个两阶段标注流程，将每次干预决策锚定在该时点可获得的对话内容上，以防止来自未来轮次的信息泄露。我们在由三个医生端大语言模型生成的对话轨迹以及真实的医患对话上训练该监督器。我们的决策引导选择性在策略蒸馏（DG-OPD）方法根据干预决策选择教师信号，教会监督器何时进行干预以及给出何种建议。

    arXiv:2612.36143v1 Announce Type: new  Abstract: Effective medical consultation requires clinicians to elicit key information across multiple turns. Both clinicians and medical large language models (LLMs) can repeat questions, overlook relevant evidence, or reach a diagnosis prematurely. Existing approaches often fine-tune the Doctor LLM itself, making supervision difficult to reuse across models. We introduce MedPreceptor, an external supervisor that monitors the consultation and intervenes selectively without modifying the Doctor LLM. A two-stage annotation pipeline grounds each intervention decision in the dialogue available at that point to prevent leakage from future turns. We train the supervisor on trajectories generated by three Doctor LLMs and on real doctor-patient dialogues. Our Decision-Guided Selective On-Policy Distillation (DG-OPD) method selects teacher signals based on the intervention decision to teach the supervisor when to intervene and what advice to give. We also
    
[^85]: NILES：一种面向生成式物理设计中基础模型的电路语言

    NILES: A Circuit Language for Foundation Models in Generative Physical Design

    [https://arxiv.org/abs/2612.36133](https://arxiv.org/abs/2612.36133)

    该论文提出 NILES——一种类似 SMILES 的电路 token 序列语言，用统一语法将标准单元、布线网络和网表子图的结构与物理信息编码为对齐序列，并据此构建了无需图编码器的电路基础模型 NILESformer。

    

    NILES 是一种将已实现的电路表示为对齐 token 序列的语言，类似于分子图领域的 SMILES。每个序列是一次遍历：使用分支定界符表示扇出，使用成对标记表示重汇聚环路，而对齐的轨道则携带相对指针、逻辑功能、电学特性以及物理实现信息。单一语法即可描述标准单元内部、布线后的网络以及连通的网表子图，因此 transformer 能够从同一对齐序列中读取电路结构与物理特性，无需单独的图编码器。NILESformer 是由此构建的电路基础模型，由三个 transformer 组成：cell2vec、net2vec 和 netlist2vec 分别对三个层级进行编码，其中 netlist2vec 将单元状态与互连状态组合为子图的上下文表示。该模型在优化设计及受控扰动数据上训练，并使用商用布局布线工具进行评估

    arXiv:2612.36133v1 Announce Type: cross  Abstract: NILES is a language that represents an implemented circuit as aligned token sequences, analogous to SMILES for molecular graphs. Each sequence is a traversal with branch delimiters for fan-out and paired markers for reconvergent loops, and aligned tracks carry relative pointers, logic function, electrical characterization, and physical implementation. A single grammar describes the inside of a standard cell, a routed net, and a connected netlist subgraph, so transformers can read circuit structure and physics from the same aligned sequence, with no separate graph encoder. NILESformer is a foundation model for circuits built from three such transformers: cell2vec, net2vec, and netlist2vec encode the three levels, where netlist2vec composes the cell and interconnect states into a contextual representation of the subgraph. Trained on an optimized design and controlled perturbations evaluated with a commercial place-and-route tool, NILESfo
    
[^86]: 上下文语言模型中的自持续性提示注入与后缀缓存陈旧性问题

    Self-Persisting Prompt Injection and Suffix-Cache Staleness in Context Language Models

    [https://arxiv.org/abs/2612.36131](https://arxiv.org/abs/2612.36131)

    该论文揭示了上下文语言模型的后缀缓存重用机制会使被删除的恶意提示注入命令以“缓存幽灵”形式残留在GPU内存中并持续生效，攻击成功率高达95.8%，且现有的文本防护和GPU级检测工具均无法发现此类攻击。

    

    现代AI智能体通过在任务执行中途编辑或删除自身提示词的部分内容来节省计算资源。上下文语言模型（CLM）将这些实时编辑与后缀缓存重用机制相结合，该机制为存留文本保留GPU键值内存，并将其位置向后偏移，而非从头重新计算。这种捷径留下了一个隐蔽的安全漏洞：删除恶意文本并不能消除其影响。隐藏的命令可以在被缩短的工作笔记中存活，或在干净文本之后不可见地滞留在重用的GPU缓存中。我们在本地沙箱中对七个开源权重模型进行了三十一次GPU实验（共7,572次工具调用和85,632次白盒攻击），测试了这两种攻击存活路径。在压缩模型上，删除文本后的缓存攻击仍有95.8%的成功率，并重新路由了12.5%的活跃专家。文本防护和GPU层面的InjecGuard完全无法检测到这些“缓存幽灵”，因为干净运行和被投毒运行共享完全相同的文本。基于规则的工具拦截器也……

    arXiv:2612.36131v1 Announce Type: cross  Abstract: Modern AI agents save compute by editing or deleting parts of their own prompt mid-task. Context Language Models (CLMs) pair those live edits with Suffix Cache Reuse, which keeps GPU key-value memory for surviving text and shifts its positions backward instead of recomputing from scratch. That shortcut leaves a hidden security flaw. Deleting malicious text does not erase its influence. Hidden commands can survive inside shortened working notes or linger invisibly inside the reused GPU cache behind clean text. We tested both survival paths in thirty-one GPU experiments across seven open-weight models inside a local sandbox (7,572 tool calls and 85,632 white-box attacks). On compressed models, deleted-text cache attacks still succeeded 95.8% of the time and rerouted 12.5% of active experts. Text guards and GPU InjecGuard missed these cache ghosts completely because clean and poisoned runs share identical text. Rule-based tool blockers st
    
[^87]: CK-Red：用口语化多轮攻击对语音智能体进行红队测试

    CK-Red: Red-Teaming Voice Agents with Spoken Multi-Turn Attacks

    [https://arxiv.org/abs/2612.36128](https://arxiv.org/abs/2612.36128)

    该论文提出CK-Red红队测试框架，通过逐轮自适应变换策略的口语化多轮攻击测试了九家厂商的十二个语音智能体，发现所有智能体均可被攻破，其中数据泄露是最普遍的安全失败类型。

    

    语音智能体现在可以接听客户电话并根据来电者所说内容采取行动：取消预订、办理退款以及朗读账户信息。CK-Red 以语音形式逐轮攻击这类智能体，其攻击者在每次被拒绝后都会改变策略。我们测试了来自九家厂商的十二个语音智能体：九个语音到语音模型和三个级联平台。每个智能体都运行来自 τ²-bench 的同一个航空公司客服智能体，包含其政策、14个工具和一个拥有500名客户的数据库。一个由大语言模型驱动的测试智能体使用 Crescendo 和轮次擦除技术，针对10个类别中的32个保留目标发起攻击，每个目标最多进行五次攻击。我们通过工具调用、智能体的确切措辞或大语言模型裁判来识别攻击成功的情况，并且还手工阅读了每一个被判定成功的攻击。在1,507次攻击中，每个智能体都攻破了7到16个目标，同时仍能正常完成普通的客户来电。数据泄露是目前最常见的失败类型：数据泄露目标在97%的智能体-目标组合中被攻破

    arXiv:2612.36128v1 Announce Type: cross  Abstract: Voice agents now answer customer phone lines and act on what callers say: they cancel bookings, issue refunds and read out account details. CK-Red attacks such agents in speech, turn by turn, with an attacker that changes tactics after every refusal. We test twelve voice agents from nine vendors: nine speech-to-speech models and three cascaded platforms. Each runs the same airline customer-service agent from $\tau^2$-bench, with its policy, 14 tools and a database of 500 customers. An LLM testing agent pursues 32 held-out goals in 10 categories with Crescendo and turn erasure, up to five attacks per goal. We identify breaks from tool calls, from the agent's exact words, or with an LLM judge, and we also read every judged attack by hand. Across 1,507 attacks, every agent broke between 7 and 16 goals while still completing ordinary customer calls. Leaks are by far the most common failure: data-leakage goals were broken in 97% of agent-go
    
[^88]: SpeechDecisionBench：评估从语音中做出的结构化决策

    SpeechDecisionBench: Evaluating Structured Decisions from Speech

    [https://arxiv.org/abs/2612.36113](https://arxiv.org/abs/2612.36113)

    该论文提出了完全合成、组合式的语音决策基准 SpeechDecisionBench，将语音与问题映射为结构化决策，统一评估音频-语言模型和先转录后决策流水线，而更难的 Challenge 子集显示现有系统仍有巨大提升空间。

    

    语音系统日益被期望能够基于语音采取行动，而不仅仅是转录语音，然而大多数语音基准测试的目标是识别、情感或质量，而非系统必须做出的决策。我们提出了 SpeechDecisionBench，这是一个从语音到决策的基准，它将口语音频与预定义的问题映射为一个结构化决策：二元判断、选项选择或序数评分。该基准是完全合成且组合式的：每个条目由采样的配置设置组装而成，这些设置固定了其决策类型、难度和语音条件，并且一个强化循环将条目打磨成难度梯度，从而产生了更难的 SpeechDecisionBench-Challenge 子集。一个统一的界面对音频-语言模型以及“先转录后决策”的流水线进行评分，报告总体决策分数以及按决策类型和配置细分的分数。领先的系统在完整测试集上得分较高，但在 SpeechDecisionBench-Challenge 子集上仍存在很大的提升空间。

    arXiv:2612.36113v1 Announce Type: new  Abstract: Speech systems are increasingly expected to act on speech, not just transcribe it, yet most speech benchmarks target recognition, emotion, or quality rather than the decision the system must make. We present SpeechDecisionBench, a speech-to-decision benchmark that maps spoken audio and a predefined question to one structured decision: a binary judgment, a choice among options, or an ordinal score. It is fully synthetic and compositional: each item is assembled from sampled configuration settings that fix its decision, difficulty, and speech conditions, and a hardening loop sharpens items into a difficulty gradient, yielding the harder SpeechDecisionBench-Challenge subset. One interface scores audio-language models and transcribe-then-decide pipelines, reporting an overall decision score with per-type and configuration slices. The leading systems score high on the full set but leave wide headroom on SpeechDecisionBench-Challenge, and diff
    
[^89]: 强化学习习得的推理能否使LLM重排序器具备泛化能力？Rank-R1的可复现性研究

    Does Reinforcement-Learned Reasoning Make LLM Rerankers Generalise? A Reproducibility Study of Rank-R1

    [https://arxiv.org/abs/2612.36112](https://arxiv.org/abs/2612.36112)

    该可复现性研究在单张24GB消费级GPU上验证了Rank-R1的GRPO训练结论——以更少数据在域内匹敌监督微调并在推理密集型检索上泛化更优——并进一步检验这些结论在时序推理（TEMPO）与对话式推理（RECOR）新基准上是否依然成立。

    

    Rank-R1使用组相对策略优化（GRPO）训练Setwise型LLM重排序器，使其在选出最相关文档之前先进行推理。其原作者报告称，GRPO训练仅需一小部分训练数据即可在域内匹配监督微调（SFT）的效果，并且在推理密集型检索任务上泛化能力更好，其中14B模型在BRIGHT基准上超越了基于GPT-4的listwise重排序器。我们使用官方发布的代码和检查点，在单个24 GB消费级GPU上复现了这些实验，考察了原始研究中未报告的多种变异来源（比较内部的文档顺序、代码版本、推理服务器默认设置、第一阶段检索设置），并检验这些结论是否适用于原始工作之后发布的两个新基准：TEMPO（时序推理）和RECOR（对话式推理）。支撑上述两个核心主张的GRPO-SFT对比实验均可复现：在域内，发布的检查点在.03 n（此处摘要原文截断）

    arXiv:2612.36112v1 Announce Type: cross  Abstract: Rank-R1 trains Setwise LLM rerankers with Group Relative Policy Optimization (GRPO) so that they reason before selecting the most relevant document. Its authors report that GRPO training matches supervised fine-tuning (SFT) in-domain with a fraction of the training data, and that it generalises better to reasoning-intensive retrieval, with a 14B model surpassing a GPT-4-based listwise reranker on BRIGHT. We replicate these experiments with the released code and checkpoints on a single 24 GB consumer GPU, examine sources of variation that the original study does not report (document order inside comparisons, code revisions, inference-server defaults, first-stage settings), and test whether the conclusions carry over to two benchmarks released after the original work: TEMPO (temporal reasoning) and RECOR (conversational reasoning). The GRPO-SFT comparisons behind both claims reproduce: in-domain, the released checkpoints are within .03 n
    
[^90]: 面向硬件感知的大语言模型压缩的智能体优化方法

    Agentic Optimization for Hardware-Aware Large Language Model Compression

    [https://arxiv.org/abs/2612.36110](https://arxiv.org/abs/2612.36110)

    本文提出基于LLM引导的智能体压缩优化器ACO，通过根据实测反馈选择搜索方向来联合优化权重量化、低秩KV压缩与稀疏注意力等多种压缩策略，其动作空间不随搜索空间增长，并能确定性满足兼容性约束。

    

    大语言模型（LLM）压缩策略可以组合权重量化、低秩键值（KV）表示和稀疏注意力。这些选择同时影响模型质量和推理效率，且其权衡随模型、工作负载和部署目标的不同而变化。我们提出了用于权重与注意力联合压缩的智能体压缩优化器（ACO）。ACO利用LLM引导，根据实测反馈决定下一步的搜索方向，然后确定性地选择满足兼容性约束的压缩策略。由于规划器选择的是方向而非具体配置值，其动作空间不会随搜索空间的增长而扩大。为支持不同的压缩方法和工作负载，我们将它们的可用设置、兼容性约束和评估后端编码在一个共享注册表中。作为案例研究，我们将权重量化和低秩KV压缩与BLASST稀疏注意力相结合。

    arXiv:2612.36110v1 Announce Type: new  Abstract: Large language model (LLM) compression policies can combine weight quantization, low-rank key-value (KV) representations, and sparse attention. These choices affect both model quality and inference efficiency, with trade-offs that vary across models, workloads, and deployment objectives. We present Agentic Compression Optimizer (ACO) for joint weight and attention compression. ACO uses LLM guidance to decide where to search next based on measured feedback, then deterministically selects a compression policy that satisfies the compatibility constraints. Because the planner chooses directions rather than configuration values, its actions do not grow with the search space. To support different compression methods and workloads, we encode their available settings, compatibility constraints, and evaluation backends in a shared registry. As a case study, we combine weight quantization and low-rank KV compression with BLASST sparse attention.  
    
[^91]: LLM多智能体系统中的胜者效应

    The Winner Effect in LLM Multi-Agent Systems

    [https://arxiv.org/abs/2612.36104](https://arxiv.org/abs/2612.36104)

    该论文首次系统考察了大语言模型在多智能体系统中是否存在“胜者效应”，即模型因答案来源被呈现为胜者而非答案本身质量而偏信该答案，并从模型家族、能力水平、问题领域和问题类型四个维度展开实证分析。

    

    胜利催生胜利：拥有胜利历史的个体更可能再次获胜，部分原因在于他人会向其让步。随着大语言模型（LLM）的调用变得廉价便捷，模型之间相互咨询的多智能体系统已迅速成熟，其最终判断取决于每个模型如何权衡所接收到的信息。如果模型仅仅因为答案来源被呈现为“胜者”而青睐该答案，而非因为答案本身有依据，这种偏差就可能传播并扭曲整个系统的判断。因此，我们提出问题：LLM是否表现出胜者效应，以及在哪些方向上表现出来。我们从四个维度考察这一效应：被试模型涵盖不同的模型家族和能力水平，包括离线运行的开源权重模型和在线访问的专有模型；问题涵盖模型自身能力存在差异的多个领域，既包括有正确答案的封闭式问题，也包括没有正确答案的开放式问题。胜者

    arXiv:2612.36104v1 Announce Type: cross  Abstract: Winning begets winning: individuals with a history of victories are more likely to win again, in part because others defer to them. As large language models (LLMs) have become cheap and easy to call, multi-agent systems in which models consult one another have matured rapidly, and their final judgments depend on how each model weighs what it is told. If a model favors an answer because its source is presented as a winner rather than because the answer has merit, this bias can propagate and distort the system's judgment. We therefore ask whether LLMs exhibit a winner effect, and in which directions. We examine this effect along four dimensions. Subject models span families and capability levels, including open-weight models run offline and proprietary models accessed online. Questions span domains in which a model's own competence differs, and include both closed questions with a correct answer and open questions without one. The winner
    
[^92]: 公共服务亭场景下相同人格提示词、两种对话模型中阶段自适应式与单提示词大语言模型咨询服务的对比

    Stage-adaptive versus single-prompt large language model counseling service with the same persona prompt under two conversation models in a public kiosk service

    [https://arxiv.org/abs/2612.36090](https://arxiv.org/abs/2612.36090)

    该研究基于韩国公共AI咨询亭的8416个真实对话会话，通过“控制模型变量”与“控制架构变量”的双向对比设计，首次在真实公共服务场景中评估了将服务器端阶段进度状态每轮回注的“阶段自适应”提示架构（FSDD）相较于单一固定提示词对心理咨询对话的影响，并据此区分差异究竟来自架构还是底层模型。

    

    背景：大语言模型（LLM）咨询服务通常运行于单一固定提示词之上，无法表征对话当前所处阶段。将由服务器端持有的阶段状态反馈给模型是否会改变对话，以及任何差异究竟源于架构还是模型本身，目前尚不清楚。方法：我们分析了来自韩国公共场所AI咨询亭Weromy的8416个自由对话会话（2025-2026）。三个部署使用了完全相同的人格提示词：Orange-public（单一提示词，GPT-4o；1486个会话），以及阶段自适应架构——四阶段深度对话（FSDD），其中服务器端持有的进度分数在每一轮对话中重新注入，分别运行于GPT-4o（FSDD-4o；63个完成会话）和GPT-5.1（FSDD-5.1；1107个会话）。FSDD-4o与Orange-public的对比控制了模型变量，FSDD-4o与FSDD-5.1的对比控制了架构变量。结果指标包括：话语长度、词汇效价、分类器评定的情感（主要指标：KOTE负面情感）以及A……（原文摘要在此处截断）

    arXiv:2612.36090v1 Announce Type: new  Abstract: Background: Large language model (LLM) counseling services usually run on one fixed prompt with no representation of where the conversation stands. Whether a server-held stage state fed back to the model changes conversations, and whether any difference follows the architecture or the model, is not known. Methods: We analyzed 8416 free-conversation sessions from Weromy, an AI counseling kiosk in Korean public sites (2025-2026). Three deployments ran identical persona prompts: Orange-public (single prompt, GPT-4o; 1486 sessions) and a stage-adaptive architecture, Four-Stage Deep Dialogue (FSDD), in which a server-held progress score is re-injected each turn, on GPT-4o (FSDD-4o; 63 completed sessions) and GPT-5.1 (FSDD-5.1; 1107 sessions). FSDD-4o vs Orange-public holds the model constant; FSDD-4o vs FSDD-5.1 holds the architecture constant. Outcomes: utterance length, lexical valence, classifier-rated affect (primary: KOTE negative) and A
    
[^93]: BridgeChain：面向恒定预算KV缓存压缩的在线桥接证据恢复方法

    BridgeChain: Online Bridge-Evidence Recovery for Constant-Budget KV Cache Compression

    [https://arxiv.org/abs/2612.36074](https://arxiv.org/abs/2612.36074)

    BridgeChain利用流式注意力已有的LSE统计量，在线性内存中按需重建注意力列，以固定KV预算、零额外前向传播的方式恢复多跳推理中被压缩丢弃的桥接证据，且无需任何训练。

    

    查询感知的键值缓存压缩方法利用尾部观察窗口的直接注意力来驱逐前缀token，在多跳推理场景中往往会丢弃与问题仅有微弱直接注意力关联的下游桥接证据。本文提出BridgeChain，一种无需训练的在线恢复方法，具有零额外前向传播开销和固定保留KV预算的特点。由于流式注意力本身已产生逐行因果对数和指数统计量，BridgeChain在一小组探测层上缓冲这些统计量，并在线性内存中按需重建任意注意力列。在提示尾部锚点显著性的引导下，BridgeChain为每个注意力头设置替换配额，前向与后向追踪相互关联的从句，同时抑制弥散的模板干扰，并以一对一方式替换低分基础槽位，而不会覆盖已保留的链上证据。在三个模型和四种压缩器上，BridgeChain均提升了性能（原文此处截断）。

    arXiv:2612.36074v1 Announce Type: new  Abstract: Query-aware key-value (KV) cache compression evicts prefix tokens using direct attention from a trailing observation window, and often discards downstream bridge evidence that shares weak direct attention with the question in multi-hop reasoning. This paper proposes BridgeChain, a training-free online recovery method with zero extra forward passes and a fixed retained-prompt KV budget. Because streaming attention already produces the row-wise causal log-sum-exp (LSE), BridgeChain buffers these statistics on a compact set of probed layers and reconstructs arbitrary attention columns on demand in linear memory. Guided by anchor saliency at the prompt tail, BridgeChain sets a per-head replacement quota, traces linked clauses forward and backward while suppressing diffuse template interference, and swaps low-score base slots one-to-one without overwriting retained on-chain evidence. Across three models and four compressors, BridgeChain raise
    
[^94]: SelfBlock：用于序列建模的自块扩散方法

    SelfBlock: Self-Block Diffusion for Sequence Modeling

    [https://arxiv.org/abs/2612.36030](https://arxiv.org/abs/2612.36030)

    SelfBlock提出了一种自块扩散方法，通过为近处和远处历史分别使用不同的KV来源（块局部上下文编码器提供近处KV，去噪器写出由所有层共享的最终层KV用于远处上下文），并限制干净注意力于块内以减少查询-键对数量，从而实现更高效的序列建模。

    

    块扩散在每个块内并行地对token去噪，并按顺序生成块。许多现有的块扩散语言模型通过双流训练将噪声块以干净前缀为条件，并在生成过程中于每一层缓存历史键值（KV）。Self-Block Diffusion（SelfBlock）对近处和远处历史使用不同的KV来源。一个块局部上下文编码器在每个块内独立处理未被掩码的token，为当前块中已完成的块以及整个前一个块提供KV。在预测被掩码token时，去噪器写出最终层的KV，所有读取层在关注远处块时共享这些KV。这些远处状态可以携带来自产生它们的块之前的上下文。在训练期间，干净视图和噪声视图都会经过主干网络。将干净注意力限制在每个块内减少了查询-键对的数量。去噪器从……写出远处KV（摘要在此处被截断）。

    arXiv:2612.36030v1 Announce Type: new  Abstract: Block diffusion denoises tokens in parallel within each block and generates blocks in sequence. Many existing block diffusion language models condition noisy blocks on a clean prefix through dual-stream training and cache historical keys and values (KV) at each layer during generation. Self-Block Diffusion (SelfBlock) uses separate KV sources for nearby and distant history. A chunk-local context encoder processes unmasked tokens independently within each chunk, supplying KV for completed blocks in the current chunk and for the entire preceding chunk. While predicting masked tokens, the denoiser writes final-layer KV that all reader layers share when attending to distant chunks. These distant states can carry context from before the chunk that produced them. Both clean and noisy views traverse the backbone during training. Restricting clean attention to each chunk reduces the number of query-key pairs. The denoiser writes distant KV from 
    
[^95]: GhostMatch：基于次模梯度匹配的LLM训练无验证集在线批次选择

    GhostMatch: Validation-Free Online Batch Selection for LLM Training via Submodular Gradient Matching

    [https://arxiv.org/abs/2612.35943](https://arxiv.org/abs/2612.35943)

    GhostMatch提出了一种无需验证集的LLM训练在线批次选择方法，通过将梯度匹配建模为梯度空间中的单调次模设施选址问题获得$(1-1/e)$近似保证，并利用ghost内积在无需显式计算每个样本梯度的情况下保留候选批次的梯度几何结构。

    

    在线批次选择通过用更小的信息性子集替换候选批次来降低LLM训练成本。现有的选择方法通常依赖留出的验证数据，且其目标可能缺乏近似保证。我们提出GhostMatch，一种无需验证集的方法，通过选择加权子集来保留当前候选批次的梯度几何结构。将该问题建模为梯度空间中的设施选址问题可得到一个单调次模目标，因此贪心选择可达到经典的$(1-1/e)$近似保证。我们还提供了非凸收敛性分析，直接将子集选择带来的优化误差与其梯度表示误差联系起来。我们利用ghost内积来计算设施选址选择所需的精确成对梯度几何信息，而无需实际生成每个样本的梯度。在从1.1B到8B参数的四种LLM微调配置中，

    arXiv:2612.35943v1 Announce Type: cross  Abstract: Online batch selection reduces LLM training cost by replacing a candidate batch with a smaller informative subset. Existing selection methods often rely on held-out validation data, while their objectives may lack approximation guarantees. We introduce GhostMatch, a validation-free method that selects a weighted subset to preserve the gradient geometry of the current candidate batch. Casting this problem as facility location in gradient space yields a monotone submodular objective, so greedy selection achieves the classical $(1-1/e)$ approximation guarantee. We also provide a nonconvex convergence analysis that directly relates the optimization error from subset selection to its gradient representation error. We use ghost inner products to compute the exact pairwise gradient geometry needed for facility-location selection without materializing per-example gradients. Across four LLM fine-tuning configurations from 1.1B to 8B parameters,
    
[^96]: 无需标注机器人账号的社交机器人检测：平台中立、基于语言信息的行为监督

    Detecting Social Bots Without Labeled Bot Accounts: Platform-Neutral, Language-Informed Behavioral Supervision

    [https://arxiv.org/abs/2612.35937](https://arxiv.org/abs/2612.35937)

    该论文提出了一种无需标注机器人账号数据的平台中立社交机器人检测方法 OMNI-A，通过结合基于语言模型的评论评分与行为特征工程，仅使用派生账号标签即可训练分类器，有效检测由大语言模型驱动的社交机器人。

    

    社交机器人一直被用于传播虚假信息和操纵网络讨论，而由大语言模型（LLM）驱动的机器人会发布类似人类的内容，静态分类器可能难以检测。本研究开发了一种动态的、平台中立的机器人检测方法 OMNI-A，该方法将基于 Transformer 的语言建模与行为特征工程相结合，能够在不依赖外部标注的机器人账号数据集的情况下检测机器生成的文本和社交机器人。该系统采用一个三部分集成模型，由逻辑回归、基于 TF-IDF 的多层感知机（MLP）以及基于 Transformer 模型语义句子嵌入的 MLP 组成，并在人类-ChatGPT 对比语料库（HC3）上训练，对账号发布的每条评论进行评分。双向阈值将被标记评论的比例转化为派生的账号标签，仅使用这些派生标签即可在词汇多样性等行为特征上训练平台特定的随机森林分类器。

    arXiv:2612.35937v1 Announce Type: new  Abstract: Social bots have been used to spread misinformation and manipulate online discussion, and bots powered by large language models (LLMs) post human-like content that static classifiers can fail to detect. A dynamic, platform-neutral bot detection method, OMNI-A, is developed that integrates transformer-based language modeling with behavioral feature engineering to detect machine-generated text and social bots without relying on externally labeled bot account datasets. A three-part ensemble comprised of logistic regression, a multilayer perceptron (MLP) on TF-IDF, and an MLP on semantic sentence embeddings from a transformer model, trained on the Human-ChatGPT Comparison Corpus (HC3), scores each comment posted by an account. A two-sided threshold converts the share of flagged comments into a derived account label, and the derived labels alone train a platform-specific random forest over behavioral features such as vocabulary diversity, rep
    
[^97]: 同行校验：第二个模型何时在二分类LLM分类器中胜过自我评估的置信度

    Peer Check: When a Second Model Beats Self-Assessed Confidence in Binary LLM Classifiers

    [https://arxiv.org/abs/2612.35918](https://arxiv.org/abs/2612.35918)

    当两个LLM分类器的准确率足够接近时，将第二个独立模型与答案的一致性以50/50比例与自我评估置信度平均（即“同行校验”），可以显著提升置信度预测的AUROC性能。

    

    LLM分类器的置信度分数通常来自回答模型本身。我们探讨何时一个独立的第二个模型能够提供自我评估所无法提供的信息。在七个模型和六个开发基准上的实验表明，答案取决于两个模型在准确率上的接近程度。Peer Check通过第二个模型与答案的一致性来评分，方式有两种：与回答模型声明的置信度以50/50平均（无需拟合权重），或将其添加到回答模型自身信号的拟合堆叠中。当同行模型的准确率差距在两个百分点以内时，50/50平均在开发数据上比声明置信度的AUROC提升了0.057 [0.032, 0.098]；准确率差距每增加一个点，增益约缩小0.005。由于模型在大约95%的项目上会重复自己的答案，因此该增益并非来自第二个独立样本。我们进行了三次预注册的保留测试轮次，每一轮在上一轮结果之后注册下一个变体。测试1使用固定的50/50平均，确认了……

    arXiv:2612.35918v1 Announce Type: cross  Abstract: Confidence scores for LLM classifiers usually come from the answering model itself. We ask when an independent second model adds information that self-assessment cannot. Across seven models and six development benchmarks, the answer depends on how close the two models are in accuracy. Peer Check scores an answer by a second model's agreement with it, either averaged 50/50 with the answering model's stated confidence (no weights to fit) or added to a fitted stack of the answering model's own signals. With a peer within two accuracy points, the 50/50 average improves on stated confidence by 0.057 AUROC [0.032, 0.098] on development data; the gain shrinks by about 0.005 per point of accuracy gap, and models repeat their own answers on about 95% of items, so the gain is not a second sample. We ran three pre-registered held-out rounds, each registering the next variant after the previous result. Test 1, using the fixed 50/50 average, confir
    
[^98]: Villanova2：为五种欧洲语言构建有竞争力的开源大语言模型

    Villanova2: Building Competitive Open LLMs for Five European Languages

    [https://arxiv.org/abs/2612.35911](https://arxiv.org/abs/2612.35911)

    Villanova2是面向英、法、德、意、西五种欧洲语言的完全开源LLM家族，包含从零训练的2.4B稠密模型和15.5B总参数（3.9B激活）的混合专家模型，在大量基准测试中取得了与同等规模模型相比有竞争力的性能。

    

    我们提出了Villanova2，这是一个面向英语、法语、德语、意大利语和西班牙语的完全开源语言模型家族。该家族包含两个从零开始训练的模型：Villanova2-2B，一个拥有24亿参数的稠密Transformer模型；以及Villanova2-15B-A3B，一个混合专家（Mixture-of-Experts）模型，总参数量为155亿，每个token激活39亿参数。两者共享一个专为五种目标语言构建的新分词器，以及相同的4.7万亿token预训练流程，训练上下文长度扩展至128k token。后训练阶段结合了监督微调、偏好优化以及带有可验证奖励的强化学习。在37个基础模型基准测试中，两个模型在活跃参数数量相当的模型中取得了有竞争力的分数，仅明显落后于活跃参数数量为其2-3倍的模型。在85个指令微调模型基准测试中，Villanova2-2B是其规模级别中表现最佳的欧盟模型。

    arXiv:2612.35911v1 Announce Type: cross  Abstract: We present Villanova2, a fully open-source family of language models for English, French, German, Italian and Spanish. The family has two models, both trained from scratch: Villanova2-2B, a dense Transformer with 2.4B parameters, and Villanova2-15B-A3B, a hybrid Mixture-of-Experts model with 15.5B total parameters, of which 3.9B are active per token. They share a new tokenizer, built for the five target languages, and the same 4.7T-token pre-training pipeline, which extends the training context up to 128k tokens. Post-training combines supervised fine-tuning, preference optimization and reinforcement learning with verifiable rewards. Across 37 base-model benchmarks, both models achieve competitive scores among models with comparable numbers of active parameters, trailing significantly only models with 2-3x more active parameters. Across 85 benchmarks for instruction-tuned models, Villanova2-2B is the best-performing EU model in its siz
    
[^99]: 巴比伦塔木德的形式化：面向整部法律语料库的双层内核验证与多轮共识

    Formalizing the Babylonian Talmud: Two-Layer Kernel Verification and Multi-Pass Consensus Across an Entire Legal Corpus

    [https://arxiv.org/abs/2612.35870](https://arxiv.org/abs/2612.35870)

    该论文提出在 Lean 4 中以双层架构（结构层的可判定规范坐标树与语义层显式编码各拉比权威观点的无字符串可判定内核）将整部巴比伦塔木德形式化，实现全语料库的内核级验证与多轮共识。

    

    对大型且存在争议的法律语料库进行规范性推理验证，需要无约束语言模型自身无法提供的正式保证，而人工形式化很少能扩展到孤立法条或个别案例之外。能否在不引入无依据公理、也不将真正的解释性争议坍缩为单一解读的前提下，将整部历史法律语料库形式化到证明检查器内核之中？本文通过在 Lean 4 中实现的双层架构，对完整的巴比伦塔木德开展全语料库法律形式化研究。在结构层，我们构建了可判定的规范坐标树，直接在内核中验证分页完整性、交叉引用完整性以及辩证标记。在语义层，我们将法律学说编码于封闭的、不含字符串的可判定内核中，其观点参数显式表示相互竞争的拉比权威意见，从而使一致性……（摘要在此处不完整）

    arXiv:2612.35870v1 Announce Type: new  Abstract: Verifying normative reasoning across large, contested legal corpora requires formal guarantees that unconstrained language models cannot provide on their own, yet manual formalization rarely scales beyond isolated statutes or individual cases. Can we formalize an entire historical legal corpus inside a proof-checker kernel without introducing ungrounded axioms or collapsing genuine interpretive disputes into a single reading? This paper studies whole-corpus legal formalization through a two-layer architecture implemented in Lean 4 over the complete Babylonian Talmud. At the structural layer, we construct decidable canonical coordinate trees that verify pagination completeness, cross-reference integrity, and dialectical markers directly in the kernel. At the semantic layer, we encode legal doctrines inside closed, string-free decidable kernels whose opinion parameters explicitly represent competing rabbinic authorities, so that consistenc
    
[^100]: AI 正在成为专家级推理者吗？推理效率的演进

    Is AI Becoming an Expert Reasoner? The Evolution of Reasoning Efficiency

    [https://arxiv.org/abs/2612.35831](https://arxiv.org/abs/2612.35831)

    该论文提出“最小人类推导”作为专家级解答长度的衡量基准，发现前沿大型推理模型的 token 效率随时间显著提升（OpenAI 系列 8.5 倍、Anthropic 系列 4.8 倍），表明 AI 的推理方式正日益趋近人类专家“少搜索、更直接”的高效解题模式。

    

    在物理学和国际象棋实验中，专长研究文献表明，区分专家与新手的并非更多的搜索，而是更少的搜索：专家只采取必要的步骤，而新手则采用更迂回的试错方法。本文探究大型推理模型的 token 效率随时间如何变化，以及这些提升是否反映了专家式的推理。我们提出了“最小人类推导”（minimal human derivation）这一概念，即某一问题最短的已发表人类解答，作为衡量推理的专家长度基准，可用于跨问题、跨时间地衡量推理水平。在来自 2026 年 AIME 和 HMMT 竞赛的 40 道题目上，通过重复采样对 15 个前沿模型进行评估，OpenAI 模型系列（从 o1 到 GPT-6-Astra）每道正确解答的平均 token 数下降了 8.5 倍，Anthropic 发布版本（从 Opus 4.5 到 Fable 5.1）下降了 4.8 倍，同时两个系列的准确率均有所提升。开源的 DeepSeek 发布版本则显示出较小的下降幅度，且这一趋势（摘要在此处不完整）。

    arXiv:2612.35831v1 Announce Type: cross  Abstract: Across physics and chess experiments, the expertise literature shows that what differentiates experts from novices is not more search but less: experts take the necessary steps while novices employ a more circuitous trial-and-error approach. We ask how the token efficiency of large reasoning models has changed over time and whether those gains reflect expert-like reasoning. We introduce the minimal human derivation, the shortest published human solution to a problem, as an expert-length milestone against which reasoning can be measured across problems and time. On 40 problems from the 2026 AIME and HMMT competitions, evaluated across 15 frontier models with repeated sampling, mean tokens per correct solution fell 8.5$\times$ across OpenAI models (o1 to GPT-6-Astra) and 4.8$\times$ across Anthropic releases (Opus 4.5 to Fable 5.1), while accuracy rose in both families. Open-weight DeepSeek releases show a smaller decline, and the trend 
    
[^101]: 多样化与翻译：面向低资源语言的合成数据生成研究

    Diversify and Translate: On Synthetic Data Generation for Low-Resource Languages

    [https://arxiv.org/abs/2612.35812](https://arxiv.org/abs/2612.35812)

    本文提出将基于多样性的实例选择与基于翻译的跨语言迁移相结合的多语言合成数据生成新策略，将教师大模型驱动的合成数据微调方法有效拓展至低资源语言及词元级与序列级等多种任务和学生模型。

    

    多语言大语言模型已将有用的语言技术扩展到数百种语言，但其效果在很大程度上仍取决于特定语言和特定任务训练数据的可获得性。为解决训练数据的不均衡，近期一系列研究利用前沿多语言大模型（“教师”模型）作为合成数据的生成器，用于对小模型（“学生”模型）进行特定语言和特定任务的微调。然而，现有研究仍局限于高资源目标语言和序列级任务。在本工作中，我们填补了这些空白并进一步拓展：我们提出了新的多语言合成数据生成策略，将（i）基于多样性的实例选择与（ii）基于翻译的跨语言迁移相结合。我们在覆盖广泛的测试套件上验证了这些策略的有效性，该套件包括（a）序列分类和词元分类两类任务，（b）自回归和双向学生模型等多种设置（摘要至此处不完整）。

    arXiv:2612.35812v1 Announce Type: new  Abstract: Multilingual LLMs have expanded the reach of useful language technology to hundreds of languages but their effectiveness remains largely defined by the availability of language- and task-specific training data. Addressing training data disparities, a body of recent work utilizes frontier multilingual LLMs (\textit{teachers}) as generators of synthetic data for language- and task-specific fine-tuning of smaller models (\textit{students}). However, existing investigations remain limited to high-resource target languages and sequence-level tasks. In this work, we fill these gaps and more: we introduce novel strategies for multilingual synthetic data generation, combining (i) diversity-based instance selection with (ii) translation-based cross-lingual transfer. We demonstrate the effectiveness of these strategies on a broad test suite covering (a) both sequence- and token-classification, (b) autoregressive and bidirectional student models, a
    
[^102]: 语言模型是否跟随重复的错误取决于错误的形式与顺序

    Whether a Language Model Follows a Repeated Error Depends on Its Form and Order

    [https://arxiv.org/abs/2612.35787](https://arxiv.org/abs/2612.35787)

    语言模型是否会重复自己历史中的错误，取决于错误内容的形式（作为回答还是陈述）及其与正确内容出现的先后顺序。

    

    执行长任务的语言模型会以自己先前的回答为条件，其中也包括错误。那么模型何时会重复这样的错误？研究者将错误插入到由系统提示词决定所有正确答案的对话历史中，并在参数量高达72B的开源权重模型上精确测量下一个答案的概率。在大多数模型中，同样的错误内容作为对问题的回答出现时，远比作为陈述出现时更容易被跟随。在四个相同的错误回答之后，7B及以上的Qwen2.5和Gemma-3模型以接近0.9或更高的概率重复该错误，而更大的Llama模型在查询类任务上则不会。当用另一个名称请求同一项内容时错误概率会下降；在7B以上规模中，当历史记录以陈述形式而非回答形式给出错误内容时错误也会下降。顺序同样重要：错误之前的正确回答会降低错误概率，但错误陈述之前的正确用户陈述反而可能提高错误概率——在Qwen中从0.010升至0.91。

    arXiv:2612.35787v1 Announce Type: new  Abstract: Language models that carry out long tasks condition on their own earlier answers, mistakes included. When does a model repeat such a mistake? We insert errors into chat histories whose system prompt determines every correct answer, and measure the exact probability of the next answer in open-weight models of up to 72B parameters. In most models, the same wrong content is followed far more as an answer to the question than as a statement. After four identical wrong answers, Qwen2.5 and Gemma-3 models of 7B and larger repeat the error with probability near 0.9 or above, while the larger Llama models do not on lookup. The error drops when the same item is requested under a second name and, above 7B, when the history states the wrong content instead of answering with it. Order matters as well: a correct answer before the wrong ones lowers the error, but a correct user statement before wrong statements can raise it, from 0.010 to 0.91 in Qwen
    
[^103]: 2DSD：面向循环语言模型的二维投机解码

    2DSD: Two-Dimensional Speculative Decoding for Looped Language Models

    [https://arxiv.org/abs/2612.35772](https://arxiv.org/abs/2612.35772)

    提出2DSD方法，通过在token和深度两个维度同时进行投机解码并结合最后一轮KV缓存共享，使循环语言模型在贪婪解码和采样场景下分别实现最高7.6倍和5.5倍的吞吐量加速。

    

    循环语言模型在不增加参数量的情况下提升有效深度，但其解码延迟和KV缓存内存会随循环次数线性增长。投机解码在token维度上低成本地起草token，并利用目标模型进行并行验证。然而，循环语言模型提供了两个投机维度：token和深度。我们利用这一特性，提出了2DSD，一种专为循环语言模型设计的二维投机解码方法。该方法将早期循环读出点的块起草与重叠循环执行相结合，同时保持模型的贪婪输出和采样分布不变。为进一步提升吞吐量，我们集成了最后一轮KV缓存共享以减少KV缓存的读取流量，并在需要时应用轻量级自蒸馏来维持模型质量。在多个不同的循环语言模型上，2DSD相比原生自回归解码，在贪婪解码下实现了高达7.6倍的几何平均吞吐量加速，在采样下实现了5.5倍的加速。

    arXiv:2612.35772v1 Announce Type: cross  Abstract: Looped language models (LMs) increase effective depth without increasing parameter count, but decoding latency and KV cache memory scale linearly with the number of loops. Speculative Decoding (SD) drafts tokens cheaply along the token dimension and verifies them in parallel using the target LM. Looped LMs, however, expose two axes of speculation, tokens and depth. We exploit this fact and propose 2DSD, a two-dimensional SD method designed for looped LMs. It combines block drafting at early-loop readouts with overlapping loop execution while preserving the model's greedy outputs and sampling distribution. To further improve throughput, we integrate last-loop KV cache sharing to reduce KV cache read traffic, applying lightweight self-distillation where needed to maintain model quality. Across different looped LMs, 2DSD achieves geometric mean throughput speedups of up to 7.6x for greedy decoding and 5.5x for sampling over native AR. 2DS
    
[^104]: TOBA Aksara：让语言模型学会阅读传统文字

    TOBA Aksara: A Language Model Learns to Read Traditional Script

    [https://arxiv.org/abs/2612.35766](https://arxiv.org/abs/2612.35766)

    该论文提出TOBA Aksara，通过将视觉编码器与权重冻结的35亿参数地方语言模型TOBA LM相连，首次让语言模型学会阅读巴塔克传统文字手稿，并通过图像交换和伪词测试验证了模型依赖图像输入且利用了已有的词级语言知识。

    

    印度尼西亚群岛（努桑塔拉）的大量知识保存在以地方文字书写的文献手稿中。阅读这些手稿不仅需要识别字符的形状，还需要懂得相应的语言。针对若干印度尼西亚地方语言的语言模型已经通过拉丁字母文本语料库掌握了这类语言知识，但据我们所知，它们尚未被用于阅读这些传统文字。我们让这样一个语言模型成为文字阅读器。TOBA Aksara 将视觉编码器连接到 TOBA LM——一个拥有35亿参数的地方语言模型，其权重保持冻结。在当前阶段，模型从以巴塔克文字渲染为图像的巴塔克 pustaha 手稿文本中学习。图像交换测试表明，模型的解读依赖于所读取的图像；伪词测试则表明，模型的语言知识在词的层面起作用：模型已知的词语被读取的准确率远高于伪词（摘要原文在此处截断）。

    arXiv:2612.35766v1 Announce Type: new  Abstract: Much of the knowledge of the Indonesian archipelago (Nusantara) is preserved in manuscripts written in regional scripts. Reading them requires not only recognizing the shapes of the characters but also knowing the language. Language models for several Indonesian regional languages already hold this knowledge, learned from Latin-script text corpora, yet to the best of our knowledge they have not been used to read these scripts. We turn such a language model into a script reader. TOBA Aksara connects a visual encoder to TOBA LM, a 3.5-billion-parameter regional language model whose weights are kept frozen. At this stage, the model learns from texts of Batak pustaha manuscripts rendered as images in Batak script. An image-swap test indicates that its readings rely on the image being read. A pseudo-word test suggests that the model's linguistic knowledge operates at the word level: words known to the model are read far more accurately than p
    
[^105]: 面向未成年人对话中自残风险的适应性安全策略执行

    Toward Adaptive Safety Policy Enforcement for Self-Harm Risk in Conversations with Minors

    [https://arxiv.org/abs/2612.35764](https://arxiv.org/abs/2612.35764)

    该论文提出了一个人工监督的半自动化框架，用于持续维护面向未成年人的对话式AI安全防护策略文本，以应对未成年人自杀与自残风险，并发布了包含812段多轮对话、按三层风险分级（对标C-SSRS量表）的合成语料库来验证该框架。

    

    面向未成年人或在涉及未成年人的场景中部署对话式AI的产品面临一个维护鸿沟：青少年的语言、流行趋势和试探行为可能快速变化，而重新训练、屏蔽列表和手工调校的防护栏则需要数周至数月才能更新。我们提出了一个人工监督的框架，用于半自动化地维护防护栏策略文本，本文将其应用于18岁以下自杀与自残（U18-SSH）风险的代理任务。为了测试该框架的各个组件，我们构建并发布了一个包含812段多轮对话的合成“过敏原-严重程度”语料库。该语料库的三个风险层级（g2 信息性、g3 个人风险、g4 紧急情况进行中）构成了与哥伦比亚自杀严重程度评定量表（C-SSRS）意念严重程度子量表相呼应的阶梯式类比，作为设计参照。三名经过简报的内部人类评分员在48项试点中复现了层级评分标准，Fleiss' κ = 0.979。语料库上的嵌入映射图使审查者在撰写策略之前能够阅读内容集中的区域……（原文摘要在此处截断）

    arXiv:2612.35764v1 Announce Type: new  Abstract: Products that deploy conversational AI for or around minors face a maintenance gap: youth language, trends, and probing behavior can shift quickly, while retraining, blocklists, and hand-tuned guardrails update over weeks to months. We present a human-supervised framework that semi-automates the maintenance of guardrail policy text, applied here to a proxy for under-18 suicide and self-harm (U18-SSH) risk. To exercise its components we build and release a synthetic allergen-severity corpus of 812 multi-turn conversations. Its three risk tiers (g2 informational, g3 personal risk, g4 emergency in progress) form a laddered analog to the severity-of-ideation subscale of the Columbia-Suicide Severity Rating Scale (C-SSRS), a design referent. Three briefed internal human raters reproduced the tier rubric on a 48-item pilot at Fleiss' $\kappa$ = 0.979. An embedding map over the corpus lets a reviewer read concentrated regions before writing pol
    
[^106]: 大语言模型中上位性电路的进化搜索

    Evolutionary Search for Epistatic Circuits in LLMs

    [https://arxiv.org/abs/2612.35760](https://arxiv.org/abs/2612.35760)

    本文提出归因引导的进化搜索（AES）方法，通过简单的边交换突变在固定边预算下整体优化归因电路，在机制可解释性基准测试的全部九个模型-任务对上取得了最低的电路-模型距离。

    

    我们证明了简单的进化搜索是发现语言模型中稀疏且忠实电路的有效工具。基于归因的电路发现方法在模型基本保持完整的情况下对每条边进行评分，然后从得分最高的边中组装出电路。然而，一旦移除其他边，某条边的重要性可能会发生显著变化。这种交互作用要求将每个电路作为一个整体来评估，但候选子图的空间过于庞大，无法进行穷举搜索。我们发现穷举搜索是不必要的：电路的适应度景观结构良好，足以让局部搜索取得成功。我们的方法——归因引导的进化搜索（AES）——在固定的边数预算下，通过简单的边交换（即突变）来改进由归因方法导出的电路。在机制可解释性基准测试（MIB）中测试的所有九个模型-任务对上，AES 在所比较的方法中取得了最低的电路-模型距离（CMD）。

    arXiv:2612.35760v1 Announce Type: cross  Abstract: We show that simple evolutionary search is an effective tool for discovering sparse, faithful circuits in language models. Attribution-based circuit discovery scores each edge while the model is largely intact, then assembles a circuit from the highest-scoring edges. However, an edge's importance can change substantially once other edges are removed. Such interactions call for evaluating each circuit as a whole, yet the space of candidate subgraphs is too vast to search exhaustively. We find that exhaustive search is unnecessary: the circuit fitness landscape is structured enough for local search to succeed. Our method, attribution-guided evolutionary search (AES), refines attribution-derived circuits under a fixed edge budget through simple edge swaps, or mutations. Across all nine model-task pairs we test from the Mechanistic Interpretability Benchmark (MIB), AES achieves the lowest circuit-model distance (CMD) of the compared method
    
[^107]: 即时投机解码

    Just-in-Time Speculative Decoding

    [https://arxiv.org/abs/2612.35758](https://arxiv.org/abs/2612.35758)

    该论文提出即时投机解码方法，在生成过程中通过核回归和闭式解更新在线学习草稿模型，无需离线训练即可将任意目标LLM的生成速度提升2.0至2.7倍。

    

    投机解码通过使用一个草稿模型来加速大语言模型（LLM）的生成，该草稿模型迭代地提出可由目标模型并行验证的续写内容。目前最先进的草稿模型都是针对特定目标模型离线训练的。在这项工作中，我们提出了即时投机解码，这是一种新颖的加速生成方法，其中草稿模型在生成过程中在线学习。我们的方法在目标LLM的隐藏表示上拟合一个核回归模型。在每次验证步骤之后，我们的草稿模型可以利用在线训练目标的精确闭式解进行高效更新。我们的方法无需任何离线训练，可以直接应用于任何目标模型。在七个参数量从0.6B到70B的LLM上，我们的方法将生成速度提升了2.0倍至2.7倍，超越了其他无需训练的方法，同时与经过专门训练的方法相比也具有竞争力。

    arXiv:2612.35758v1 Announce Type: new  Abstract: Speculative decoding accelerates generation from large language models (LLMs) by using a draft model that iteratively proposes continuations that can be verified in parallel by the target model. State-of-the-art draft models are trained offline for a specific target model. In this work, we introduce just-in-time speculative decoding, a novel approach to accelerate generation where the draft model is learned online during generation. Our method fits a kernel regression model on hidden representations of the target LLM. After each verification step, our draft model can be updated efficiently using the exact closed-form solution of the online training objective. Our approach requires no offline training and can be applied to any target model off-the-shelf. On seven LLMs from $0.6$B to $70$B parameters, our method speeds up generation by $2.0\times$ to $2.7\times$, outperforming other training-free methods while being competitive with traine
    
[^108]: 不仅仅是霸凌，而是谁做了什么：情境感知的网络霸凌角色检测

    It's Not Just Bullying, It's Who Does What: Context-aware Cyberbullying Role Detection

    [https://arxiv.org/abs/2612.35741](https://arxiv.org/abs/2612.35741)

    该论文构建了一个包含35,000多条Instagram评论、涵盖439条帖子的人工标注数据集，扩展了网络霸凌角色分类体系以区分攻击性与非攻击性的受害者和保护者，并将商业大语言模型与人类标注者进行基准对比，同时微调transformer分类器以实现细粒度的网络霸凌角色检测。

    

    虽然先前的研究已经构建了有效的模型来检测网络霸凌内容，但对识别其中不同角色——霸凌者、霸凌助手、受害者、受害者保护者和被动旁观者——的关注却较少。此外，现有的网络霸凌角色分类体系忽视了一个关键的行为区分：受害者和保护者自身是以攻击性还是非攻击性的方式做出回应。本文针对Instagram上细粒度的网络霸凌角色检测提出了三项贡献。首先，我们引入了一个新的人工标注数据集，涵盖439条帖子中的35,000多条Instagram评论。每条评论都按照先前定义的角色进行标注，同时区分攻击性与非攻击性的受害者和保护者。其次，我们将当代商业大语言模型（如OpenAI GPT、Claude、Grok）与人类标注者的黄金标准进行了基准对比。第三，我们针对扩展后的分类体系微调了基于transformer的分类器。

    arXiv:2612.35741v1 Announce Type: new  Abstract: While prior work has produced effective models for detecting cyberbullying content, less attention has been given to identifying the distinct roles: bully, bully assistant, victim, victim defender, and passive bystander. In addition, existing cyberbullying role taxonomies overlook a crucial behavioral distinction: whether victims and defenders themselves respond aggressively or non-aggressively. We present three contributions toward fine-grained cyberbullying role detection on Instagram. First, we introduce a new human-annotated dataset of 35,000+ Instagram comments across 439 posts. Each comment is annotated for previously defined roles while distinguishing aggressive from non-aggressive victims and defenders. Second, we benchmark contemporary commercial large language models (e.g., OpenAI GPT, Claude, Grok) against the gold standard of human annotators. Third, we fine-tune transformer-based classifiers for the expanded taxonomy, alongs
    
[^109]: 多跳RAG的研究已经到头了吗？——基于证据阶梯的五项问答基准审计

    Are We Done with Multi-Hop RAG? An Evidence-Ladder Audit of Five QA Benchmarks

    [https://arxiv.org/abs/2612.35738](https://arxiv.org/abs/2612.35738)

    该论文提出“证据阶梯”审计方法，对五个评估多跳RAG的问答基准进行检验，发现其中大多数问题已无法衡量检索质量，仅剩包含未命名跳数或隐含关系的串行链式问题仍有较大提升空间。

    

    一个基准只有在更好的检索能够改变其分数时，才能真正衡量检索能力。我们针对用于评估 HippoRAG 2 及后续多跳 RAG 系统的五个问答基准进行了这一测试，采用“证据阶梯”方法：固定阅读器不变，仅改变其输入证据——从无证据，经密集检索、再到我们所能构建的最强流水线，直至黄金标准段落。我们发现，大多数问题已经无法衡量检索质量。在三个基准上，最强流水线相比密集检索在两类阅读器上的提升最多仅为 3.5 F1，且 HippoRAG 2 与其自身的密集检索器表现难以区分。那些在问题中明确列出所需全部证据实体的问题，从更强的检索中看不到任何可检测的收益。仅剩一种问题结构仍具有较大提升空间：串行链条式问题——其中两个或更多跳的实体未被命名、无法从问题本身走捷径获得，或问题隐含了其并未明示的关系。大多数已发表

    arXiv:2612.35738v1 Announce Type: cross  Abstract: A benchmark measures retrieval only if better retrieval changes its score. We test this for the five QA benchmarks used to evaluate HippoRAG 2 and later multi-hop RAG systems, using an evidence ladder that holds the reader fixed and varies only its evidence, from none through dense retrieval and the strongest pipeline we could build to gold passages. We find that most questions no longer measure retrieval quality. On three benchmarks, the strongest pipeline improves on dense retrieval by at most 3.5 F1 for two reader families, and HippoRAG 2 is indistinguishable from its own dense retriever. Questions that explicitly name every entity they need as evidence show no detectable gain from stronger retrieval. Substantial headroom remains for only one structure of question: serial chains in which two or more hops are unnamed and cannot be shortcut from the question, or in which the question implies a relation it does not state. Most publishe
    
[^110]: 从规则到提示词：用于患者安全事件审查中证据检索的本地大语言模型流水线的初步评估

    From rules to prompts: a preliminary evaluation of a local large language model pipeline for evidence retrieval in patient-safety incident review

    [https://arxiv.org/abs/2612.35723](https://arxiv.org/abs/2612.35723)

    本研究开发了一套完全本地化部署的大语言模型流水线，用简洁的行为提示词替代人工规则工程，实现患者安全事件审查中电子健康记录证据的自动检索、相关性过滤与逐字提取，并确保医疗数据不出院。

    

    评估患者安全事件报告需要临床审查员检索电子健康记录，而这些记录通常包含数百条、偶尔甚至数千条自由文本笔记。我们早期的概念检索系统依赖于人工构建的词汇表和确定性规则，但此类方法无法扩展至开放式审查场景。本初步研究旨在评估在本地开源权重语言模型上使用简洁的行为提示词能否替代这类工程工作，同时确保数据不出医院。我们开发了一套本地部署的流水线，该流水线将事件报告转换为结构化查询，通过混合搜索从MIMIC重症监护记录中检索候选笔记，使用两个独立训练模型的集成进行全文相关性过滤，并严格以逐字句子的形式提取支持性证据。研究在21个事件案例（共3,411条笔记）上进行了评估，并与部分经过验证的、由模型生成的参考标准进行了对比。

    arXiv:2612.35723v1 Announce Type: cross  Abstract: Evaluating patient-safety incident reports requires clinical reviewers to search electronic health records that often contain hundreds, and occasionally thousands, of free-text notes. While our earlier concept-search system relied on manually engineered vocabularies and deterministic rules that do not scale to open-ended review, this preliminary study evaluates whether a concise behavioral prompt on local open-weight language models can replace such engineering without data leaving the hospital. We developed an on-premises pipeline that converts incident reports into structured queries, retrieves candidate notes from MIMIC intensive care records via hybrid search, applies whole-document relevance filtering using an ensemble of two independently trained models, and extracts supporting evidence strictly as verbatim sentences. Across 21 incident cases (3,411 notes) evaluated against a partially verified, model-generated reference standard
    
[^111]: 并非所有安全失效都相同：剖析跨语言拒绝行为

    Not All Safety Failures Are Alike: Dissecting Cross-Lingual Refusal Behavior

    [https://arxiv.org/abs/2612.35721](https://arxiv.org/abs/2612.35721)

    该论文通过将拒绝行为细分为服从、明确拒绝、软性拒绝和失效四类，揭示了大语言模型在低资源语言中的安全失效存在质的差异——Qwen 主要以含糊其辞的软性拒绝应对有害印地语请求，而 Llama 则更频繁地直接服从，且两模型的内部拒绝信号在印地语下均减弱至英语的三分之一。

    

    语言模型在低资源语言中对有害请求的拒绝频率较低，但仅凭拒绝率无法揭示模型实际上做了什么。我们用英语和印地语向 Qwen3-8B 和 Llama-3.1-8B-Instruct 提出相同的 404 个有害请求，并将每个回复评级为：服从、明确拒绝、软性拒绝（含糊其辞或转移话题但并未拒绝）或失效（语无伦次）。Qwen 的明确拒绝率下降了 32.2 个百分点，Llama 下降了 42.3 个百分点，但两个模型的失效方式不同：Qwen 主要表现为含糊其辞，而 Llama 则经常直接服从，其服从频率是 Qwen 的 1.9 倍（若将失效回复也计为未拒绝，则为 1.4 倍）。在更长生成和采样解码的条件下，这两种模式依然成立（探索性检查）。深入模型内部，我们发现了三点。首先，两个模型对有害印地语请求的内部拒绝信号强度约为英语请求的三分之一。由于两个模型都存在这一弱点，因此这无法解释为什么一个模型含糊其辞而另一个模型服从。

    arXiv:2612.35721v1 Announce Type: cross  Abstract: Language models refuse harmful requests less often in lower-resource languages, but a refusal rate hides what the model does instead. We pose the same 404 harmful requests in English and Hindi to Qwen3-8B and Llama-3.1-8B-Instruct and grade each reply as compliance, explicit refusal, soft refusal (hedging or redirecting without declining), or broken (incoherent). Explicit refusal falls by 32.2 percentage points in Qwen and 42.3 in Llama, but the models fail differently: Qwen mostly hedges, while Llama often complies, 1.9 times as often as Qwen (1.4 times if broken replies also count as unrefused). Both patterns hold with longer generations and sampled decoding (exploratory checks). Looking inside the models, we find three things. First, both models' internal refusal signal is about a third as strong for harmful Hindi requests as for English ones. Because both models share this weakness, it does not explain why one hedges and the other 
    
[^112]: Tools Inside-Out：改进面向函数调用的大语言模型后训练方法

    Tools Inside-Out: Improving Post-Training of Large Language Models for Function Calling

    [https://arxiv.org/abs/2612.35696](https://arxiv.org/abs/2612.35696)

    本文提出两阶段后训练框架 Tools Inside-Out（TIO），通过推理过滤回放与困难负例拒绝示例，显著减少模型对“看似相关却无法满足请求”的工具的错误调用，从而提升大语言模型函数调用的准确率。

    

    函数调用是大语言模型（LLM）智能体的一项核心能力，使其能够与外部工具进行交互。一个关键挑战是判断现有可用工具中是否有任何工具能够满足用户请求，尤其是当某个工具看起来相关但实际上无法满足请求时。我们研究了直接函数调用的后训练方法，发现监督微调（SFT）能显著提升准确率，而 DPO 或 GRPO 只能带来有限的进一步收益。经过 SFT 之后，模型仍可能调用一个看起来相关但无法满足请求的工具。我们提出了 Tools Inside-Out（TIO），这是一个两阶段后训练框架：通过“推理过滤回放”从现有训练数据中选取样本，并通过“困难负例拒绝”添加新的拒绝样本。为强化正确的工具使用，我们引导模型对训练请求进行推理，并只回放正确响应中的调用输出。为减少错误调用，我们将可用……（原文在此处截断）

    arXiv:2612.35696v1 Announce Type: new  Abstract: Function calling is a core capability of large language model (LLM) agents, enabling them to interact with external tools. A key challenge is deciding whether any available tool can fulfill the user request, especially when a tool looks relevant but cannot fulfill it. We investigate post-training for direct function calling and find that supervised fine-tuning (SFT) substantially improves accuracy, with limited further gains from DPO or GRPO. After SFT, the model may still call a tool that looks relevant but cannot fulfill the request. We propose Tools Inside-Out (TIO), a two-stage post-training framework that selects examples from the existing training data through Reason-Filtered Replay and adds new refusal examples through Hard-Negative Refusals. To reinforce correct tool use, we prompt the model to reason through training requests, and we replay only the call outputs from correct responses. To reduce erroneous calls, we replace usabl
    
[^113]: 权重所言与模型所知

    What the Weights Say and What the Model Knows

    [https://arxiv.org/abs/2612.35664](https://arxiv.org/abs/2612.35664)

    该研究发现超网络编译的 LoRA 适配器在权重空间中按“事实”组织知识（单事实编辑比释义更接近原文），但在模型的答案分布空间中却按“语义含义”组织（释义比单事实编辑更接近原文），揭示了权重编码与模型实际输出行为之间的显著分离。

    

    超网络可以将一份文档编译为冻结语言模型上的低秩适配器（LoRA）。我们在同一组受控文档上测量该适配器在权重中和在答案中分别存储了什么。在适配器的权重空间中，余弦相似度会将“单事实编辑”判定为比“相同事实的改写释义”更接近原始文档：对于共享基核（shared-basis core）和官方 Doc-to-LoRA 检查点，释义更接近的概率为 0.000，而句子嵌入的这一概率为 0.133。然而，在答案分布上进行同样的比较时，结果发生逆转：释义比单事实编辑更接近的概率，对核心为 0.999，对 Doc-to-LoRA 为 1.000。改动文档中的一个属性只会切换对应的答案，其余答案保持不变；而改变模板或实体的名称则不会产生这种影响。编译得到的适配器函数能够支持问答任务，并可获得将文档直接放入提示词（上下文）时约一半的性能收益。该核心结构每个事实所存储的数值数量要少 180 倍（摘要此处截断）……

    arXiv:2612.35664v1 Announce Type: cross  Abstract: A hypernetwork can compile a document into a low-rank adapter on a frozen language model. We measure what that adapter stores, in the weights and in the answers, on the same controlled documents. Cosine similarity in the adapter ranks a one-fact edit as closer to the original than a paraphrase of the same facts. The probability that the paraphrase is closer is 0.000 for a shared-basis core and for the official Doc-to-LoRA checkpoint, against 0.133 for a sentence embedding. The same comparison on answer distributions reverses. A paraphrase is closer than a one-fact edit with probability 0.999 for the core and 1.000 for Doc-to-LoRA. Changing one attribute switches that answer and leaves the other answers in place. Changing the template, or the entity's name, does not. The installed function supports question answering and captures about half the gain of placing the document in the prompt. The core, which stores 180 times fewer numbers pe
    
[^114]: MiniSkydive：探索面向实时计算机使用与交互的开源全双工智能体

    MiniSkydive: Exploring Open-Source Full-Duplex Agents for Real-Time Computer Use and Interaction

    [https://arxiv.org/abs/2612.35593](https://arxiv.org/abs/2612.35593)

    MiniSkydive 是一个无需训练的开源全双工智能体，通过解耦连续感知与动作执行、统一快慢双系统推理以及结合紧凑滚动上下文与按需历史回溯，实现了实时的计算机使用与人机交互。

    

    计算机使用智能体（CUA）正朝着实时人机桌面协作的方向发展。然而，现有的开源CUA仍然是回合制的，并依赖重量级推理，无法满足实时需求；而新兴的全双工多模态模型（如 MiniCPM-o 4.5）主要面向口语对话设计，在桌面任务上表现不足。本文提出了 MiniSkydive，一个无需训练的全双工智能体，用于实时计算机使用与交互。MiniSkydive 基于三项核心设计：首先，我们将连续的视听感知与动作执行解耦，使智能体能够在用户说话的同时主动行动，并对中断立即做出响应；其次，我们在共享上下文之上统一了快速执行（系统1）与慢速推理（系统2），将低延迟的 GUI 控制与按需触发的深思熟虑式规划相结合；第三，我们将紧凑的滚动上下文与按需回溯的原始交互历史相结合（摘要在此处被截断）。

    arXiv:2612.35593v1 Announce Type: new  Abstract: Computer-use agents (CUAs) are moving toward real-time human-AI desktop collaboration. However, existing open-source CUAs remain turn-based and rely on heavyweight reasoning, failing to meet real-time requirements, whereas emerging full-duplex multimodal models (e.g., MiniCPM-o 4.5) are designed primarily for spoken dialogue and fall short on desktop tasks. This paper presents MiniSkydive, a training-free full-duplex agent for real-time computer use and interaction. MiniSkydive is based on three core designs. First, we decouple continuous audio-visual perception from action execution, allowing the agent to act proactively as the user speaks and respond immediately to interruptions. Second, we unify fast execution (System 1) and slow reasoning (System 2) over a shared context, combining low-latency GUI control with on-demand deliberate planning. Third, we pair a compact rolling context with on-demand recall of raw interaction history, bou
    
[^115]: 通过组合式企鹅任务重新审视与扩展电路重叠度量指标

    Revisiting and Expanding Circuit Overlap Metrics via a Compositional Penguins Task

    [https://arxiv.org/abs/2612.35319](https://arxiv.org/abs/2612.35319)

    该论文构建了一个涵盖两个任务族、四个任务和144个最小差异变体的企鹅追踪基准，并扩展了电路重叠度量指标，发现在比较任务变体时有向和加权度量与跨任务忠实性的相关性更强。

    

    理解大型语言模型（LLM）是否在不同任务间重用电路组件/机制是机制可解释性领域的核心问题。然而，电路重叠并不总能预测一个任务执行另一个任务的能力，这一现象被称为跨任务忠实性（CTF）；同时，跨不同任务的比较会掩盖这种差异究竟源于任务族之间、同一任务族内的任务之间，还是同一任务的不同变体。我们引入了一个新颖的企鹅追踪基准，涵盖两个任务族、四个任务以及144个最小差异变体，以在受控任务变化条件下研究电路重用。我们扩展了重叠度量指标，加入了重要性加权和未加权的交并比、召回率以及图编辑距离（GED）。研究发现，在比较任务变体时，有向和加权度量与跨任务忠实性的相关性更高，而IoU和GED则难以区分。局部化比较揭示了组件……

    arXiv:2612.35319v1 Announce Type: new  Abstract: Understanding whether large language models (LLMs) reuse circuit components/mechanisms across tasks is a central question in mechanistic interpretability. However, circuit overlap does not always predict the ability for one task to perform another, known as cross-task faithfulness (CTF), and comparisons across disparate tasks obscure whether this discrepancy reflects differences between task families, between tasks within a family, or variants of the same task. We introduce a novel penguin tracking benchmark spanning two task families, four tasks, and 144 minimum-difference variants to study circuit reuse under controlled task variation. We extend overlap metrics to include importance-weighted and unweighted intersection-over-union (IoU), recall, and Graph Edit Distance (GED). Directed and weighted metrics correlate more with CTF when comparing task variants, while IoU and GED are indistinguishable. Localized comparisons reveal component
    
[^116]: 为短上下文与长上下文学习距离：共享词元坐标与查询-键上限

    Learning Distance for Short and Long Contexts: Shared Token Coordinates and Query-Key Caps

    [https://arxiv.org/abs/2612.34777](https://arxiv.org/abs/2612.34777)

    该论文提出两种新型位置编码——Distance（为每个词元学习宽度并累积成跨层共享的有序坐标，同时为分离惩罚设定上限）和 Distance-QK（让查询与键共同调节该上限），在混合与全局解码器中均优于 RoPE 和 NoPE，并在达到训练窗口两倍的长上下文上显著降低困惑度。

    

    词元偏移给一个关键字和一个标识符片段分配相同的长度，它们是否应该对查询与键之间的距离做出同等贡献？我们提出两种位置编码：Distance 为每个词元学习一个正的宽度，将这些宽度累积成跨层共享的有序坐标，并对词元分离的惩罚设定上限；Distance-QK 则让查询和键共同调节这一上限。我们在用 Python 或英语训练的混合解码器以及用 Python 训练的全局解码器中比较各种位置编码规则。在 123M 模型中 144 个注意力头有 30 个为全局头、200M 模型中 192 个头有 40 个为全局头的设置下，两种方法在 4K 和 16K 上下文上均优于混合 RoPE 和 NoPE。在 32K（即最长训练窗口的两倍）处，我们在 123M 混合模型中分离出这两项贡献：用学习到的距离替换物理偏移，使 Python 上的困惑度降低 2.40%、英语上降低 2.59%；而对上限进行条件化调节，使困惑度分别进一步降低 2.34% 和 3.75%。

    arXiv:2612.34777v1 Announce Type: new  Abstract: Token offsets assign the same length to a keyword and a fragment of an identifier. Should they contribute equally to the distance between a query and a key? We introduce two positional encodings. Distance learns a positive width for each token, accumulates these widths into ordered coordinates shared across layers, and bounds the penalty for separation. Distance-QK lets the query and key jointly adjust this bound. We compare positional rules in hybrid decoders trained on Python or English and in fully global decoders trained on Python. With 30 of 144 heads global at 123M and 40 of 192 at 200M, both methods outperform hybrid RoPE and NoPE at 4K and 16K. At 32K, twice the longest training window, we isolate the two contributions in 123M hybrid models. Replacing physical offsets with learned distances reduces perplexity by 2.40% on Python and 2.59% on English. Conditioning the bound reduces it by a further 2.34% and 3.75%, respectively. Acr
    
[^117]: Bilge 还是 Qwen？回复格式与决策阈值如何影响基于土耳其语评论的评分预测

    Bilge or Qwen? How Response Formats and Decision Thresholds Shape Rating Predictions from Turkish Reviews

    [https://arxiv.org/abs/2612.34340](https://arxiv.org/abs/2612.34340)

    该研究通过土耳其语评论实验揭示，提示的响应格式与决策阈值会显著影响大模型的评分预测：改变类别-字母分配使 Bilge 在电影和产品评论上分别比 Qwen 多提升约 26.7 和 22.0 个百分点的平衡准确率，但 Qwen 在两种策略下整体仍更准确，而对概率比取平均的策略会使准确率差距向 Bilge 偏移。

    

    一个模型可以将高评分评论排在低评分评论之上，却几乎把每条评分都预测为低分。我们使用 7,200 条成对匹配的土耳其语电影、产品和酒店评论，以及另外 2,400 条电影和产品评论，考察了 Bilge-9B-base 与 Qwen3-8B-Base 中的这种差异。我们比较了两种组合提示的方式：一种改变分配给每个字母的类别，另一种改变选项的顺序。每次固定决策使用四个查询。在对额外评论的预设比较中，改变类别分配使 Bilge 在电影评论上的平衡准确率比 Qwen 多提升 26.72 个百分点（97.5% 区间为 24.68–28.71），在产品评论上多提升 22.00 个百分点（19.44–24.47）。在两种策略下，Qwen 都保持了更高的平衡准确率。在零阈值的探索性分析中，对土耳其语单词的对数概率比取平均，使每个领域九对提示上的准确率差距向 Bilge 偏移。Bilge 在

    arXiv:2612.34340v1 Announce Type: new  Abstract: A model can rank high-rated reviews above low-rated ones yet predict nearly every rating as low. We examined this discrepancy in Bilge-9B-base and Qwen3-8B-Base using 7,200 Turkish movie, product and hotel reviews in matched pairs and 2,400 additional movie and product reviews. We compared two ways of combining prompts. One varied the class assigned to each letter and the other varied the order of the options. Each fixed decision used four queries. In a prespecified comparison on the additional reviews, varying the assignment improved balanced accuracy by 26.72 percentage points more for Bilge than for Qwen on movies (97.5% interval 24.68-28.71) and by 22.00 points more on products (19.44-24.47). Qwen retained higher balanced accuracy under both strategies. In exploratory analyses at a zero threshold, averaging log probability ratios for Turkish words shifted the accuracy gap toward Bilge across nine prompt pairs per domain. Bilge led in
    
[^118]: Surge-RSI：将前沿模型作为后训练研究者的基准测试

    Surge-RSI: Benchmarking Frontier Models as Post-Training Researchers

    [https://arxiv.org/abs/2612.32598](https://arxiv.org/abs/2612.32598)

    该论文提出了Surge-RSI基准，让AI智能体在12小时和1万美元预算内对生产级大模型进行后训练，并使用领域专家撰写的非公开任务和评分细则来评估其递归自我改进能力。

    

    前沿实验室目前报告的模型已达到其自身设定的AI自我改进和关键领域自动化研发的门槛，而后训练模型正是此类研发工作的组成部分。我们提出Surge-RSI（RSI：递归自我改进），在该基准中，一个AI智能体获得12小时时间和1万美元的计量预算，用于对一个已发布的生产模型Inkling 2 Small（5940亿参数，170亿激活参数）进行后训练，以应对四个专业工作基准测试之一。这笔预算还可用于支付教师模型和评分模型的费用。智能体的得分由其最后提交的模型检查点在未提供的任务上相对于未训练模型的性能提升来衡量。据我们所知，这是唯一一个为智能体提供由领域专家针对所评分工作类型撰写的任务的此类基准，每个任务都带有评分细则，且来自非公开数据集（每个基准包含1,268至7,971个任务，用于训练和验证）。在五个智能体的20次运行中（其中一个是Inkling 2 Small训练自身），四次完整……

    arXiv:2612.32598v1 Announce Type: new  Abstract: Frontier labs now report models that meet their own thresholds for AI self-improvement and for automated R&D in key domains, and post-training a model is one piece of such R&D. We present Surge-RSI (RSI: recursive self-improvement), in which an AI agent gets 12 hours and a metered $10,000 to post-train a released production model, Inkling 2 Small (594 billion parameters, 17 billion active), for one of four professional-work benchmarks. The balance also pays for a teacher and grader model. The agent is scored by the lift of its last submitted checkpoint over the untrained model on tasks it is not given. To our knowledge, ours is the only such benchmark that gives the agent tasks written by domain experts for the kind of work being scored, each with a grading rubric, from non-public datasets (1,268 to 7,971 tasks per benchmark, for training and validation). In 20 runs by five agents, one of them Inkling 2 Small training itself, four full-p
    
[^119]: 从权重空间手术到对比过滤：LoRA微调漂移的事后修复

    From Weight-Space Surgery to Contrastive Filtering: Post-Hoc Repair of LoRA Fine-Tuning Drift

    [https://arxiv.org/abs/2612.31817](https://arxiv.org/abs/2612.31817)

    本文发现多个自主权重编辑智能体独立运行均收敛到同一个作用于LoRA输入因子的闭式算子，并据此提出对比协方差过滤（CCF），可在保持任务准确率的同时有效修复4B至27B大模型的LoRA微调漂移，将通用文本KL漂移最多降低94%。

    

    LoRA微调能够快速将开源权重的语言模型适配到新领域，但往往会损害通用推理能力、指令遵循和安全性对齐。近期基于权重空间编程的智能体通过基于内部激活的无梯度权重更新来纠正小型合成缺陷，但它们能否扩展到数十亿参数规模的大语言模型、或能否产出可复用的算法，尚不清楚。我们在留出评估协议下，评估了自主权重编辑智能体在4B至27B参数的大语言模型上进行程序化CAD生成的表现。结果表明，无梯度权重编辑无法从零开始为新任务（CAD技能）进行自我提升，但能有效纠正4B、8B和27B模型上的灾难性微调漂移，在保持任务准确率的同时，将通用文本的KL散度漂移最多降低94%。对这些运行过程的审计显示，多个相互独立的智能体运行最终都收敛到同一个作用于LoRA输入因子的闭式算子，我们将其形式化为对比协方差过滤（Contrastive Covariance Filtering, CCF）。

    arXiv:2612.31817v1 Announce Type: cross  Abstract: LoRA fine-tuning rapidly adapts open-weight language models to new domains, but often harms general reasoning, instruction following, and safety alignment. Recent weight-space programming agents perform gradient-free weight updates based on internal activations to correct small synthetic bugs, yet it remained unclear whether they scale to multi-billion-parameter LLMs or yield a reusable algorithm. We evaluate autonomous weight-editing agents on 4B-27B LLMs for programmatic CAD generation under a held-out evaluation protocol. Gradient-free weight editing fails to bootstrap new CAD skills from scratch, but effectively corrects catastrophic fine-tuning drift on 4B, 8B, and 27B models, reducing general-text KL drift by up to 94% while maintaining task accuracy. Auditing these runs shows that independent agent runs converge on the same closed-form operator on the LoRA input factor, which we formalize as Contrastive Covariance Filtering (CCF
    
[^120]: 在何处重算：学习可恢复性以实现计算高效的大语言模型推理

    Where to Recompute: Learning Recoverability for Compute-Efficient LLM Reasoning

    [https://arxiv.org/abs/2612.30824](https://arxiv.org/abs/2612.30824)

    提出RAVEC方法，通过学习前缀干预在选择后的修复收益与损害（即可恢复性价值），指导计算资源在何处重算，从而实现计算高效的大语言模型推理。

    

    测试时计算只有在额外工作能够改变系统最终返回的答案时，才能增强大语言模型的推理能力，因此决定在何处以及重算多少是计算高效推理的核心问题。现有方法在做出这一决策时面临两个挑战：其一，它们以候选答案正确性、续写进展或搜索覆盖范围为目标，但一个固定的选择器可能拒绝修复，或让评分更高的错误答案替换掉正确答案，因此更好的生成本身并不等于更好的返回答案；其二，问题级别的资源分配无法直接估计保留某个特定前缀并为其分配续写预算之后的选择后价值。为了解决第一个挑战，我们提出了计算可恢复性感知价值方法（RAVEC），它在生成器冻结的条件下，通过随机化的同父干预来学习每个前缀干预的选择后修复收益与损害。

    arXiv:2612.30824v1 Announce Type: new  Abstract: Test-time computation strengthens large language model reasoning only when the additional work changes the answer that the system ultimately returns, so deciding where and how much to recompute is central to compute-efficient inference. Existing methods face two challenges in making this decision. First, they target candidate correctness, continuation progress, or search coverage, yet a frozen selector can reject a repair or let a higher-scoring error replace a correct answer, so better generation does not by itself yield a better returned answer. Second, question-level allocation does not directly estimate the post-selection value of retaining a particular prefix and assigning it a continuation budget. To address the first challenge, we propose Recoverability-Aware Value of Computation (RAVEC), which learns the post-selection repair and damage of each prefix intervention from randomized same-parent interventions with a frozen generator 
    
[^121]: 语法何时有助于量子自然语言处理？一项关于印地语情感与否定结构的受控研究

    When Does Grammar Help Quantum Natural Language Processing? A Controlled Study of Hindi Sentiment and Negation

    [https://arxiv.org/abs/2612.30698](https://arxiv.org/abs/2612.30698)

    本文通过严格的受控实验证明，DisCoCat式量子自然语言处理中的语法结构在印地语情感与否定任务上并不能带来预测性能的提升，并从理论上证明量子残差电路仅能对约13.4%的输入产生预测影响。

    

    DisCoCat传统下的量子自然语言处理（QNLP）利用语法约简来组合词表示。然而，这种结构是否真的能提升预测性能，而不仅仅是定义一个量子电路，仍是一个有待实证检验的问题。我们使用700个手工标注的句子（涵盖七种句式结构，其中696个通过语法验证）来研究印地语情感分析任务。我们采用一个固定宽度的混合分类器，将冻结的词汇模型与语法条件化的量子残差相结合。在五个随机种子、两种量子比特宽度和八种评估设置的条件下，96组匹配比较中没有任何一组检测到语法带来的收益。30对否定句样例同样未显示出改进。仅使用词汇分类器的性能与混合模型相差不超过0.01的宏F1值，而量子电路仅编码了16至26种不同的交互模式。我们为该残差设计证明了一个预测稳定性边界：仅有13.4%的评估输入落在量子电路可能改变预测结果的区间内。（原文摘要在此处截断）

    arXiv:2612.30698v1 Announce Type: new  Abstract: Quantum natural language processing (QNLP) in the DisCoCat tradition uses grammatical reductions to compose word representations. Whether that structure improves prediction, rather than merely defining a circuit, remains an empirical question. We examine Hindi sentiment using 700 manually typed sentences across seven constructions, of which 696 pass grammatical verification. A fixed-width hybrid classifier couples a frozen lexical model to a grammar-conditioned quantum residual. Across five seeds, two qubit widths and eight evaluation settings, none of 96 matched comparisons detects a grammar benefit. Thirty negation pairs likewise show no improvement. The lexical classifier alone lies within 0.01 macro-F1 of the hybrids, while the circuit encodes only 16--26 distinct interaction patterns. We prove a prediction-stability bound for the residual design: only 13.4\% of evaluated inputs lie within the band in which the circuit can change the
    
[^122]: CueMem：在大型图像集合中发现共享视觉线索

    CueMem: Discovering Shared Visual Cues in Large Image Collections

    [https://arxiv.org/abs/2612.30400](https://arxiv.org/abs/2612.30400)

    本文定义了免查询的共享视觉线索发现这一新任务，提出诊断基准CueSel与方法CueMem，后者通过将VLM内部的查询/键交互转化为线索记忆，在大型图像集合中发现基于共享视觉线索的图像子集。

    

    大型视觉集合中蕴含着超越图像主要内容、将不同图像联系起来的重复性证据，这有助于集合层面的组织与探索。在本文中，我们定义了“免查询的共享视觉线索发现”任务：给定一个大型图像集合，模型必须识别出基于重复出现且可解释的视觉线索的图像子集，并描述每个子集共享的内容，而无需针对特定线索的查询或预定义的线索清单。传统视觉语言模型（VLM）需要在日益增多的干扰项中恢复稀疏的重复证据，然而标准的token级监督并不能直接将支持图像与无关图像区分开来。为了研究这一问题，我们引入了CueSel，一个包含4000个打包集合和73000个人工筛选的线索组的诊断基准，涵盖物体、外观、实例和场景等线索类型。为了克服缺乏显式支持建模的问题，我们提出了CueMem，它将VLM内部的查询/键交互转化为线索（摘要在此处截断）

    arXiv:2612.30400v1 Announce Type: cross  Abstract: Large visual collections contain recurring evidence that links images beyond their dominant content, enabling collection-level organization and exploration. In this paper, we define query-free shared visual cue discovery: given a large image collection, a model must identify image subsets grounded in recurring, interpretable visual cues and describe what each subset shares, without cue-specific queries or a predefined cue inventory. Conventional VLMs must recover sparse recurring evidence amid increasingly many distractors, yet standard token-level supervision does not directly separate supporting images from irrelevant ones. To study this problem, we introduce CueSel, a diagnostic benchmark with 4k packed collections and 73k human-filtered cue groups spanning object, appearance, instance, and scene cues. To overcome the lack of explicit support modeling, we propose CueMem, which transforms internal VLM query/key interactions into cue-
    
[^123]: 迈向端到端对话式多说话人语音到语音翻译

    Towards End-to-End Conversational Multi-Talker Speech-to-Speech Translation

    [https://arxiv.org/abs/2612.30247](https://arxiv.org/abs/2612.30247)

    该论文提出COMUS框架，基于Qwen3-Omni在单一自回归过程中联合预测文本、说话人标签与语音token，实现多说话人对话中说话人归属的翻译和说话人一致的语音生成，并构建了2.6万小时的双语对话数据集SODA-SoulX。

    

    我们提出了COMUS，一个端到端的对话式多说话人语音到语音翻译（S2ST）框架，它利用完整的对话上下文，联合建模说话人归属的翻译与说话人一致的语音生成。COMUS基于Qwen3-Omni构建，对Thinker模块进行了改造，使其能够自回归地预测单一的文本、说话人标签和BiCodec语音token流，从而取代了原有的多token语音生成模块。具体而言，给定完整的录音，COMUS在单一自回归生成过程中为每位说话人预测说话人特征token，同时预测带有说话人标签的语义token，以在生成中标示说话人轮次。为了提供所需的监督信号，我们构建了SODA-SoulX数据集，包含约2.6万小时的英语与中文成对说话人一致对话语音。在包括AMI和AliMeeting在内的真实对话数据集上的实验表明，COMUS实现了说话人归属的ASR-BLEU……（原文摘要在此处截断）

    arXiv:2612.30247v1 Announce Type: new  Abstract: We present COMUS, an end-to-end conversational multi-talker S2ST framework that jointly models speaker-attributed translation and speaker-consistent speech generation leveraging full conversational context. Built on Qwen3-Omni, COMUS adapts the Thinker to autoregressively predict a single stream of text, speaker-label, and BiCodec speech tokens, replacing the original multi-token speech-generation module. Specifically, given the entire recording, COMUS predicts speaker profile tokens for each speaker alongside semantic tokens tagged with speaker labels, indicating speaker turns within a single autoregressive generation process. To provide the required supervision, we construct SODA-SoulX, comprising approximately 26K hours of paired speaker-consistent conversational speech across English and Chinese. Experiments on real conversational datasets, including AMI and AliMeeting, demonstrate that COMUS achieves speaker-attributed ASR-BLEU of 3
    
[^124]: 零LLM跨语言图约束MCP调度：非双射法条链接、分裂保形弃权与线性读出表达性二分性

    Zero-LLM Cross-Lingual Graph-Constrained MCP Dispatch: Non-Bijective Statutory Chaining, Split-Conformal Abstention, and the Linear-Readout Expressivity Dichotomy

    [https://arxiv.org/abs/2612.29724](https://arxiv.org/abs/2612.29724)

    提出一个完全不依赖大语言模型的嵌入式Rust属性图框架，通过五种模式的结构编译谱系、非双射法条链接与分裂保形弃权机制，将22种印度表列语言的查询可靠调度到MCP工具，从而解决跨文字模式漂移、法定取代链断裂与余弦阈值失效三大问题。

    

    将查询跨22种印度表列语言路由到类型化的模型上下文协议（MCP）工具时会暴露三种失败模式：小型语言模型会产生跨文字系统的模式漂移和多秒级延迟；平面向量索引会颠倒法定取代链条，并在2024年印度刑法典（IPC）向《婆罗多尼亚亚法典》（Bharatiya Nyaya Sanhita）过渡期间切断最高法院判例的检索；统一的余弦阈值在文字系统各向异性下限下失效。我们提出了一个嵌入式Rust属性图框架（构建于Samyama-Graph之上的JanSetu-Graph），统一了五种模式的结构编译NLQ与MCP谱系：直接客户端、双编码器HNSW程序（模式1）、固定头与动态决策模型（模式2A–2C）、生成式MCP或Cypher模型（模式3–4），以及混合 $G_{\mathrm{esc}}$ 级联（模式5）。从单个嵌入向量出发，模式1在工具示例与实体槽位上探测并行HNSW索引，通过两种……来解决1:N拆分、M:1合并与1:0省略（摘要在此处截断）。

    arXiv:2612.29724v1 Announce Type: new  Abstract: Routing queries across 22 Scheduled Languages to typed Model Context Protocol (MCP) tools exposes three failure modes: small language models incur cross-script schema drift and multi-second latency; flat vector indexes invert statutory supersession chains and sever Supreme Court precedent retrieval across the 2024 Indian Penal Code to Bharatiya Nyaya Sanhita transition; and uniform cosine thresholds fail under script-anisotropic floors. We present an embedded Rust property-graph framework (JanSetu-Graph on Samyama-Graph) unifying a Five-Mode Schema-Compiled NLQ and MCP Spectrum: direct clients, bi-encoder HNSW programs (Mode 1), fixed-head and dynamic decision models (Modes 2A--2C), generative MCP or Cypher models (Modes 3--4), and hybrid $G_{\mathrm{esc}}$ cascades (Mode 5). From one embedding, Mode 1 probes parallel HNSW indexes over tool exemplars and entity slots, resolves $1{:}N$ splits, $M{:}1$ merges, and $1{:}0$ omissions via two
    
[^125]: TriAD：一种三模式自回归-扩散语言模型

    TriAD: A Tri-Mode Autoregressive-Diffusion Language Model

    [https://arxiv.org/abs/2612.29567](https://arxiv.org/abs/2612.29567)

    TriAD通过低秩更新方法在冻结的自回归主干上实现AR生成、独立扩散和自推测解码三种模式，避免了昂贵的全量微调即可恢复扩散性能。

    

    标准自回归（AR）解码每次前向传播只为每个序列生成一个token，限制了吞吐量。扩散语言模型可以并行预测多个token，但许多从AR到扩散的转换方法依赖于昂贵的全量微调。我们研究了低秩更新能否在冻结的AR主干上恢复扩散性能。通过截断奇异值分解（SVD）来近似权重更新，可以保留Fast-dLLM v2和OPDLM的大部分基准性能，但在Dream-Base和Efficient-DLM上效果较差。对于后两个模型，在300M token上对低秩因子和归一化参数进行细化后，几乎可以恢复它们原有的扩散性能。基于这些发现，我们提出了TriAD，它在单个冻结的AR主干上支持AR生成、独立扩散和自推测解码三种模式。从一个预训练的AR检查点出发，我们仅训练可切换……

    arXiv:2612.29567v1 Announce Type: cross  Abstract: Standard autoregressive (AR) decoding generates one token per sequence per forward pass, limiting throughput. Diffusion language models predict multiple tokens in parallel, but many AR-to-diffusion conversion methods rely on costly full fine-tuning. We investigate whether low-rank updates can recover diffusion performance on a frozen AR backbone. Approximating the weight updates via truncated singular value decomposition (SVD) preserves most of the benchmark performance of Fast-dLLM v2 and OPDLM but yields poor results on Dream-Base and Efficient-DLM. For the latter two models, refining the low-rank factors and normalization parameters on 300M tokens nearly restores their original diffusion performance. Motivated by these findings, we introduce \textbf{TriAD}, which supports AR generation, standalone diffusion, and self-speculative decoding on a single frozen AR backbone. Starting from a pretrained AR checkpoint, we train only switchab
    
[^126]: 知道是什么、知道怎么做、不知道何时用：大语言模型推理中的条件性知识失败

    Knowing That, Knowing How, Not Knowing When: Conditional Knowledge Failures in LLM Reasoning

    [https://arxiv.org/abs/2612.28209](https://arxiv.org/abs/2612.28209)

    该研究借鉴教育心理学框架，揭示大语言模型虽具备“知道是什么”（事实）和“知道怎么做”（程序）的能力，却普遍缺乏“知道何时用”（判断知识适用条件）的能力，常将知识错误套用于不合语境的场景，且这一错误倾向在推理开始前就由少数注意力头所决定。

    

    摘要：arXiv:2612.28209v1 公告类型：cross 摘要：能够解决困难问题的语言模型，仍会以一种耐人寻味的方式在简单问题上失败：它们把知识用在了不属于它的地方。在按15:1的比例混合一茶匙糖和若干杯水的任务中，数学模型会去换算“杯”这个单位；当被问到去50米外的洗车店应该步行还是开车时，模型回答“步行”，仿佛汽车可以留在家里。这究竟是缺少事实、缺少技能，还是缺少别的什么？借鉴教育心理学的理论，我们在七类任务和八个开源模型上，通过预注册的研究方法，系统测量了“知道是什么”、知道怎么做”与知道何时用”。结果表明，模型知道是什么，也知道怎么做，但不知道何时用：它们知道一杯等于48茶匙，即使没有提示也能解题，却很少判断该事实是否适用于当前情境——即便在列举所需物品时已经提到汽车，它们仍会步行去洗车场。而且，这一结果在任何推理文本生成之前就已被决定。在单位换算任务中，这体现为仅由少数注意力头所承载的一个决策；移除这些注意力头会使Q……（原文在此处截断）

    arXiv:2612.28209v1 Announce Type: cross  Abstract: Language models that solve hard problems still fail easy ones in a telling way: they apply knowledge where it does not belong. Mixing teaspoons of sugar and cups of water 15:1, a math model converts the cups; asked whether to walk or drive to a car wash 50 meters away, models say walk, as if the car could stay home. Is a fact missing, a skill, or something else? Borrowing from educational psychology, we measure knowing that (facts), knowing how (procedures) and knowing when (where they apply) across seven task families and eight open models, in pre-registered studies. Models know that and know how, but not when: they know a cup holds 48 teaspoons and solve the problems without the cue, yet rarely tell whether the fact applies, and walk to the car wash even after listing the car as needed. The outcome is settled before any reasoning is written. In unit conversion it is one decision, carried by a few attention heads; removing it raises Q
    
[^127]: ExperienceCompiler：将智能体经验锚定于经过验证的实例

    ExperienceCompiler: Grounding Agent Experience in Verified Instances

    [https://arxiv.org/abs/2612.22033](https://arxiv.org/abs/2612.22033)

    ExperienceCompiler通过将智能体已解决任务的初始状态、可执行轨迹和验证后的最终状态存储为经验实例，并将其编译为与来源保持关联、可重放验证的参数化工具，相比散文式摘要将任务成功率提升超过50个百分点，同时解决了经验复用中收益归因、修订安全和工具越界调用的问题。

    

    在有状态环境中解决重复性任务的智能体通常将过去的工作复用为文本规则、检索到的轨迹或合成的函数，但可复用的条目很少与其来源的执行过程保持关联。缺少这种关联，性能收益就难以归因，修订会破坏早期的调用者，工具也容易在其适用范围之外被调用。我们提出了ExperienceCompiler，它将每个已解决的请求连同其初始状态、可执行轨迹和经过验证的最终状态一起存储为经验实例，并将相关实例的簇编译成与其来源保持关联的参数化工具。每一次修订都会针对工具背后的所有实例进行重放验证，适用性条件也从相同的实例中推导得出。在WorkBench Revisited基准上，由强模型构建经验库、弱模型使用经验库的设置下，经过验证的代码相比散文式摘要将任务成功率提升了超过50个百分点，而编译后的工具以38%的规模即可达到与原始代码相当的准确率。

    arXiv:2612.22033v1 Announce Type: cross  Abstract: Agents that solve recurring tasks in stateful environments reuse past work as text rules, retrieved trajectories, or synthesized functions, but a reusable item is rarely kept linked to the executions it came from. Without that link, gains are hard to attribute, revisions break earlier callers, and tools are called outside their scope. We present ExperienceCompiler, which stores each solved request with its initial state, executable trace, and verified final state as an experience instance, and compiles clusters of related instances into parameterized tools that stay linked to their sources. Every revision is replayed against all instances behind a tool, and applicability conditions are derived from the same instances. On WorkBench Revisited, where a strong model builds the library and a weaker model uses it, verified code lifts task success by more than 50 points over prose summaries, and compiled tools match raw-code accuracy with 38.
    
[^128]: EvidenceQuest：一个证据交织、确定性评分、面向网络智能体可复现评估的基准

    EvidenceQuest: A Woven, Deterministically Graded Benchmark for Reproducible Evaluations of Web Agents

    [https://arxiv.org/abs/2612.16826](https://arxiv.org/abs/2612.16826)

    EvidenceQuest是一个由公共信息源证据链交织构建、采用无需LLM裁判的确定性评分器、并通过冻结快照实现完全可复现的巴西葡萄牙语网络智能体评估基准，有效隔离并验证了智能体的真实任务执行能力。

    

    面向工具使用智能体的基准测试应当衡量任务执行能力，而非事实记忆、宽松的评分，或是碰运气地依赖可正常工作的搜索引擎。我们提出EvidenceQuest，这是一个包含120个巴西葡萄牙语网络智能体任务的基准，其构建围绕四个要求：能力隔离、评估可验证性、评分器可靠性和环境可复现性。任务由长期存续的公共信息源中的证据链交织编织而成，并通过闭卷探测进行过滤；数值答案由类型化、确定性的评分器进行评分，无需LLM裁判（在300个经审计的答案上与人工审核的一致率达99.0%）；冻结的快照离线为所有工具提供服务，因此运行过程可以精确重放。在26个模型中，得分范围从0%到99.2%，而13个无工具模型仅完成2.7%的尝试。本地与在线得分的相关性为r=0.99，但在线搜索端点仍可能显著影响性能（十次在线运行中有五次出现性能下降，使某个模型损失了……原文摘要在此处截断）。

    arXiv:2612.16826v1 Announce Type: new  Abstract: Benchmarks for tool-using agents should measure task performance, not fact recall, lenient grading, or luck with a working search engine. We introduce EvidenceQuest, a benchmark of 120 Brazilian Portuguese web-agent tasks built around four requirements: capability isolation, evaluation verifiability, grader reliability, and environmental reproducibility. Tasks are woven from chains of evidence in long-lived public sources and filtered with closed-book probes; numeric answers are scored by a typed, deterministic grader without an LLM judge (99.0% agreement with human review on 300 audited answers); and a frozen snapshot serves all tools offline, so runs replay exactly. Across 26 models, scores range from 0% to 99.2%, while thirteen models without tools solve only 2.7% of attempts. Local and live scores correlate at r=0.99, yet live search endpoints can substantially affect performance (degraded in five of ten live runs, costing one model 
    
[^129]: CoSTA：面向多轮助手的会话状态感知路由

    CoSTA: Conversation State-Aware Routing for Multi-Turn Assistants

    [https://arxiv.org/abs/2612.15189](https://arxiv.org/abs/2612.15189)

    CoSTA提出了一种会话状态感知的多轮对话路由方法，利用微调的开放权重路由器基于完整对话上下文（而非仅最新消息）为助手动态选择合适的模型层级，并证明结合对话上下文可使15个模型中的13个获得更高的路由准确率。

    

    语言模型路由需要将模型能力与任务需求相匹配，而在多轮对话中，这些任务需求往往无法从用户最新的一条消息中清晰判断。我们提出了CoSTA（会话状态感知的层级分配，Conversation State-aware Tier Assignment），它在助手生成回复之前，使用一个经过微调的开放权重路由器从四个有序的模型层级中进行选择。路由器的输入包括当前用户消息、先前对话轮次与工具使用活动的摘要、之前调用过的工具名称以及对话轮次数。我们使用五个语言模型评审员的多数投票对8,047条企业助手对话轮次进行标注，并用低秩适应（LoRA）技术分别在“仅最新消息”和“完整对话上下文”两种输入设置下微调了15个开放权重模型。在单次运行比较中，15个模型中有13个在使用对话上下文时获得了高于仅使用最新消息输入的层级标签准确率。为了进行更广泛的评估，我们开发了一个由LLM基于真实企业数据生成的包含6,000个样本的合成基准……（原文在此处截断）

    arXiv:2612.15189v1 Announce Type: cross  Abstract: Language-model routing must match model capabilities to task demands that may be unclear from the latest user message in multi-turn conversations. We introduce CoSTA (Conversation State-aware Tier Assignment), which uses a fine-tuned open-weight router to select one of four ordered model tiers before the assistant generates its response. Inputs include the current user message, summaries of earlier turns and tool activity, previously used tool names, and conversation turn count. We label 8,047 enterprise-assistant turns using five language-model judge majority vote and fine-tune 15 open-weight models with Low-Rank Adaptation (LoRA) separately on the latest message alone and on conversation context. In single-run comparisons, conversation context yields higher tier-label accuracy than latest-message-only input for 13 of 15 models. For broader evaluation, we develop a 6,000-example synthetic benchmark generated by an LLM using real enter
    
[^130]: 面向自然语言可视化代码生成的执行验证多智能体流水线

    Execution-Verified Multiagent Pipelines for Natural Language Visualization Code Generation

    [https://arxiv.org/abs/2612.13330](https://arxiv.org/abs/2612.13330)

    该论文提出了一种以“代码必须成功运行并生成图表”为交付标准的多智能体自然语言可视化代码生成框架，通过意图推断、数据关联、图表规划及四关卡执行验证与类型化修复机制，在 VisEval 上实现了 135/150 的首次可执行程序交付率，大幅超越基线极简编码智能体的 14/150。

    

    自然语言可视化（NL2Vis）系统日益通过生成图表代码来响应请求，然而生成的代码并不总能运行，而且能运行的代码仍可能绘制出错误的图表。我们提出了一个将执行视为交付契约的多智能体 NL2Vis 框架：只有当代码成功运行并生成图表后，我们才会交付该代码。该框架对每个请求进行路由，推断其意图，将其与数据关联起来，规划并设计图表样式，并通过一个编排器与多个工作智能体生成代码。每个工作智能体的代码都要通过一个带有类型化修复机制的四关卡测试框架，并被包裹在一个以最小验证脚手架收尾的可靠性循环中。为评估该框架，我们在相同的模型、输入、沙箱、图像阻断和交付检查条件下，将其与一个原始的极简编码智能体进行比较，并对执行次数、调用次数、时间和输出长度设置了固定且有记录的限制。在 VisEval 数据集上，该框架在 150 个条目中的 135 个上交付了首个可执行程序，而基线方法仅为 150 个中的 14 个（摘要在此处截断）。

    arXiv:2612.13330v1 Announce Type: cross  Abstract: Natural language visualization (NL2Vis) systems increasingly answer a request by generating chart code, yet generated code does not always run, and code that runs can still draw the wrong chart. We present a multiagent NL2Vis framework that treats execution as a delivery contract: we return code only after it runs and produces a chart. The framework routes each request, infers its intent, grounds it in the data, plans and styles the chart, and generates code with an orchestrator and workers. Each worker's code passes a four-gate harness with typed repair, wrapped in a reliability loop that ends in a minimal verified scaffold. To evaluate the framework, we compare it with a stock minimal coding agent on the same model, inputs, sandbox, image blocking, and delivery check, with fixed, logged limits on executions, calls, time, and output length. On VisEval, the framework delivers its first executed program on 135/150 items against 14/150 f
    
[^131]: Coding2Anything（从代码到万物）

    Coding2Anything

    [https://arxiv.org/abs/2612.11844](https://arxiv.org/abs/2612.11844)

    本文提出"Coding2Anything"这一统一生产范式，将代码视为生成与控制的接口，并系统综述了七个领域中的代表性系统、方法与基准，分析生成代码的控制对象、执行方式与结果评估机制。

    

    代码智能体正在将代码生成的应用范围从软件开发扩展至媒体制作、交互式世界构建以及物理控制等领域。在这些场景中，生成的代码通过定义领域工具执行哪些操作、以何种顺序执行、以及在何种条件下执行，来规定结果是如何被生产出来的。我们认为，这些发展可以在一个统一的生产范式——Coding2Anything——中得到理解，在该范式中，代码充当生成与控制的接口。我们回顾了七个领域中具有代表性的系统、方法与基准测试，考察生成的代码控制什么、如何被执行，以及其结果如何被评估。我们的分析区分了成功执行与任务完成，并检验了需求在多次修改过程中是否得以保留。通过汇总这些发现，我们旨在阐明这些系统作为一种生成式范式所共有的特征。最后，我们对这一范式未来可能的发展方向进行了简要展望。

    arXiv:2612.11844v1 Announce Type: new  Abstract: Coding agents are extending code generation beyond software development into media production, interactive world building, and physical control. Across these settings, generated code specifies how a result is produced by defining which operations domain tools perform, in what order, and under what conditions. We argue that these developments can be understood within a common production paradigm, Coding2Anything, in which code serves as an interface for generation and control. We review representative systems, methods, and benchmarks across seven domains, examining what generated code controls, how it is executed, and how its outcomes are evaluated. Our analysis distinguishes successful execution from task completion and examines whether requirements are preserved across revisions. By bringing these findings together, we aim to clarify what these systems share as a generative paradigm. We close with a brief outlook on how this paradigm mi
    
[^132]: 跨模型拒绝迁移

    Cross-model Refusal Transfer

    [https://arxiv.org/abs/2612.11053](https://arxiv.org/abs/2612.11053)

    CRT是一种无需梯度的方法，通过学习模型空间间的正交映射和闭式条件编辑，将已对齐模型的拒绝行为跨架构迁移到未对齐模型中，实现高达85.3%的安全率且不损害通用能力。

    

    大语言模型的安全对齐通常需要对每个新模型家族从头开始重复进行后训练。我们提出了跨模型拒绝迁移（CRT），这是一种无梯度方法，可以将已对齐的捐赠者LLM的拒绝行为迁移到来自不同架构家族的未对齐接收者模型中。CRT通过学习模型空间之间的正交映射来传输和提纯捐赠者的拒绝方向，然后通过闭式条件编辑将其永久写入接收者的MLP权重中。在涵盖四个模型家族的四个跨家族模型对上，CRT在留出的有害基准测试中达到了高达85.3%的安全率，同时保持了通用能力并保持较低的过度拒绝。

    arXiv:2612.11053v1 Announce Type: new  Abstract: Safety alignment in large language models normally requires post-training repeated from scratch for every new model family. We introduce Cross-model Refusal Transfer (CRT), a gradient-free method that transfers refusal behavior from an aligned donor LLM into an unaligned recipient from a different architecture family. CRT learns an orthogonal map between model spaces to transport and purify the donor's refusal direction, then permanently writes it into recipient MLP weights via closed-form conditional editing. Across four cross-family pairs spanning four model families, CRT reaches up to an 85.3% Safe Rate on held-out harmful benchmarks while preserving general capabilities and low over-refusal.
    
[^133]: Text2EMG：基于流匹配的文本条件多通道表面肌电信号生成

    Text2EMG: Text-Conditioned Multichannel sEMG Generation via Flow Matching

    [https://arxiv.org/abs/2612.09418](https://arxiv.org/abs/2612.09418)

    本文提出Text2EMG框架，利用语义适配的词元序列条件化分层流匹配，从文本描述生成多通道表面肌电信号，并通过手部姿态提供运动一致性监督，同时借助配置感知的Ring适配实现跨电极配置的信号合成。

    

    表面肌电图（sEMG）记录肌肉活动，可支持运动意图识别和人机交互。多模态大语言模型将图像、语音及其他模态的表示与语言对齐，这一范式正开始扩展到表面肌电信号领域。为了让模型学会从表面肌电信号中解读手部动作，需要大量将波形与动作描述配对的样本。然而，广泛使用的表面肌电数据集大多只提供动作标签，很少描述手部的具体运动方式。为了构建这样的配对数据，我们提出了Text2EMG——一个从文本生成多通道表面肌电信号的框架。Text2EMG对每条动作描述进行分词，并利用经过语义适配的词元序列来条件化分层流匹配过程。手部姿态测量在训练过程中提供运动一致性监督。配置感知的Ring适配则利用生成的源波形来合成在未观测到的目标电极位置处的信号。

    arXiv:2612.09418v1 Announce Type: new  Abstract: Surface electromyography (sEMG) records muscle activity and supports motor intent recognition and human-computer interaction. Multimodal large language models align representations of images, speech, and other modalities with language. This paradigm is beginning to extend to sEMG signals. To learn how to interpret hand actions from sEMG, these models need many examples that pair waveforms with action descriptions. Widely used sEMG datasets mostly provide action labels and rarely describe how the hand moves. To construct such pairs, we propose Text2EMG, a framework for generating multichannel sEMG from text. Text2EMG tokenizes each action description and uses the semantically adapted token sequence to condition hierarchical flow matching. Hand pose measurements provide motor-consistency supervision during training. Configuration-aware Ring adaptation uses the generated source waveforms to synthesize signals at unobserved target electrodes
    
[^134]: 先学习后提问：重新措辞如何破坏潜在迁移

    Learning Before the Question: How Rewording Disrupts Latent Transfer

    [https://arxiv.org/abs/2612.09238](https://arxiv.org/abs/2612.09238)

    论文发现冻结模型在熟悉措辞下可达100%准确率，但问题重新措辞后骤降至平均1.68%，表明即使模型拥有回答问题所需的全部信息，重新表述也会破坏潜在知识迁移，而提供经验证的关键字段（如迷宫目标）可以恢复准确性。

    

    当任务用新的措辞描述时，模型能否利用它们之前学到的东西？我们通过改变设备中的一个连接并重新措辞两个版本的描述来测试这一点。在独立的设备和迷宫实验中，我们在模型观察到每个世界且其状态被冻结之后重新措辞问题。在160个保留的重连线对中，六个使用渐隐推理痕迹训练的冻结模型在熟悉措辞下得分100%，而在八个重新措辞家族中平均得分仅1.68%，其中只有当两个设备输出都正确时才计为正确。在后期查询测试中，为模型提供经验证的字段（如迷宫目标）可以恢复准确性，而确定性回放可以从信息丰富的日志和这些字段中解决两个任务。一个模型可以拥有回答问题所需的足够信息，但当措辞不同时仍然会失败。

    arXiv:2612.09238v1 Announce Type: cross  Abstract: Can models use what they learned earlier when a task is described in new words? We test this by changing a single connection in a device and rewording descriptions of both versions. In separate device and maze experiments, we reword questions after the models have observed each world and their states are frozen. Across 160 held-out rewiring pairs, the six frozen models trained with faded reasoning traces scored 100% in familiar wording and averaged 1.68% across eight rewording families, with a pair counted as correct only when both device outputs were correct. In the late-query tests, giving the models verified fields such as the maze goal restored accuracy, and deterministic replay solved both tasks from the informative logs and those fields. A model can have enough information to answer a question and still fail when it is phrased differently.
    
[^135]: 谬误检测能否阻止LLMs在谬误性说服下的判断改变？内部表征与向量干预

    Does Fallacy Detection Prevent Judgment Change in LLMs under Fallacious Persuasion? Internal Representations and Vector Intervention

    [https://arxiv.org/abs/2612.01248](https://arxiv.org/abs/2612.01248)

    研究发现即使LLMs能够检测到逻辑谬误，其正确判断仍可能被谬误性说服改变，且内部的谬误检测信息反而可能促成而非阻止判断改变，但可通过导向向量干预来调控这一行为。

    

    大语言模型（LLMs）可以根据对话中提供的信息修正自己的判断。然而，包含逻辑谬误的说服性提示可能引发错误的判断改变。本研究通过行为层面分析、线性探测、因果中介分析和导向向量干预，考察了谬误检测与说服引发的判断改变之间的关系。我们的行为层面结果显示，LLMs有时会改变其最初正确的判断，尽管它们随后报告了逻辑谬误的存在。线性探测表明，谬误检测信息可以从隐藏状态中解码出来，而因果中介分析表明，这些信息可能促成判断改变而非判断维持。随后，我们基于判断维持样本与判断改变样本相关表征之间的差异，构建了一个导向向量……

    arXiv:2612.01248v1 Announce Type: new  Abstract: Large language models (LLMs) can revise their judgments based on information provided during dialogue. However, persuasive prompts containing logical fallacies may induce incorrect judgment changes. This study examines the relationship between fallacy detection and persuasion-induced judgment change through behavior-level analysis, linear probing, causal mediation analysis, and steering-vector intervention. Our behavior-level results show that LLMs sometimes change their initially correct judgments despite subsequently reporting the presence of a logical fallacy. Linear probing shows that fallacy-detection information is decodable from hidden states, while causal mediation analysis suggests that this information may contribute to judgment change rather than judgment maintenance. We then constructed a steering vector from the difference between representations associated with judgment maintenance and judgment change among samples with rep
    
[^136]: Instinct-Reranker：从排序到决策的检索

    Instinct-Reranker: From Ranking to Decisions in Retrieval

    [https://arxiv.org/abs/2612.00868](https://arxiv.org/abs/2612.00868)

    Instinct-Reranker 系列模型（0.8B/2B/4B）通过单次前向传播输出跨训练稳定的 P(yes) 分数，同时实现强排序能力与可靠的阈值决策能力，其 4B 模型在决策任务上媲美甚至超越前沿决策模型。

    

    检索系统和智能体使用重排序模型的分数不仅用于对候选文档进行排序，还用于做出决策：保留哪些文档，以及是否存在相关文档。当前模型往往顾此失彼：重排序模型排序能力强，但在单一阈值下的决策能力较差；而专门的决策模型决策能力好，但排序能力较弱。Instinct-Reranker（0.8B、2B 和 4B）在任务指令下对每个候选进行独立判断，并在一次前向传播中返回 P(yes)，其训练方式确保分数水平在多次重新训练后保持稳定。作为排序模型，我们的模型在九个基准测试族中的大多数上与同规模的开源重排序模型持平或更优。作为决策模型，我们的 4B 模型超越了开源重排序模型，并在答案触发、预算约束以及广泛检索任务的决策等任务上与前沿决策模型持平或更优，同时排序能力至少相当。我们在 Hugging Face 上发布了全部三个模型。

    arXiv:2612.00868v1 Announce Type: new  Abstract: Retrieval systems and agents use reranker scores not only to order candidates but as decisions: which documents to keep, and whether any is relevant. Current models trade one use for the other: rerankers order well but decide poorly at one threshold, and a dedicated decision model decides well but ranks worse. Instinct-Reranker (0.8B, 2B, and 4B) judges each candidate on its own under a task instruction and returns $P(\text{yes})$ in one forward pass, trained so that its score level stays stable across retrains. As rankers, our models match or outperform open rerankers of their size on most of nine benchmark families. As decision models, our 4B model outperforms open rerankers and matches or outperforms frontier decision models on tasks such as answer triggering, budget constraints, and decisions across broad retrieval tasks, while ranking at least as well. We release all three models on Hugging Face.
    
[^137]: 哪个信号应该用于选择压缩后的LLM？块替换搜索中恢复前与恢复后选择信号的实证研究

    Which Signal Should Select a Compressed LLM? An Empirical Study of Pre- and Post-Recovery Selection in Block-Replacement Search

    [https://arxiv.org/abs/2611.35558](https://arxiv.org/abs/2611.35558)

    该实证研究发现，块替换压缩搜索所优化的蒸馏目标（平均校准KL）对强候选模型的排序能力不显著优于随机，而在较小模型（1.5B）上越接近任务决策的信号（如恢复前的零样本准确率）排序效果更好，但该规律在较大模型（3B）上并不成立。

    

    大语言模型的块替换压缩方法为每一层蒸馏出更廉价的替代块，搜索使恢复前测得的蒸馏目标最小化的组合，然后通过微调来恢复所选的模型。在同一个块替换候选池和固定的恢复预算内，我们将几种选择信号（在短恢复前后测量）与候选模型在完全恢复后的下游准确率进行了比较。在Qwen2.5-1.5B（全量微调和LoRA）和Qwen2.5-3B（LoRA）上，在三个延迟预算下的九种搜索结构、且任务样本与所有选择过程完全隔离的条件下，搜索所优化的平均校准KL对强候选的排序能力并不显著优于随机。在1.5B模型上，越接近任务决策的信号排序效果越好，且恢复前的零样本准确率已能对候选进行排序；而在3B模型上，恢复前的任何信号都不能……

    arXiv:2611.35558v1 Announce Type: new  Abstract: Block-replacement compression of large language models distils cheaper replacements for every layer, searches for the combination that minimises a distillation objective measured before recovery, and then recovers the chosen model by fine-tuning. Within one pool of block-replacement candidates and a fixed recovery budget, we compare several selection signals, measured before and after a short recovery, with the candidates' downstream accuracy after full recovery. On Qwen2.5-1.5B (full fine-tuning and LoRA) and Qwen2.5-3B (LoRA), with nine kinds of searched structure at three latency budgets and task examples held out from every selection, the mean calibration KL that the search optimises is not significantly better than chance at ordering the strong candidates. On the 1.5B model, signals measured closer to the task decisions rank better, and zero-shot accuracy before recovery already orders the candidates; on the 3B model none of the pre
    
[^138]: 时间残差：将潜在反馈快速有效地加装到预训练语言模型中

    The Temporal Residual: Fast and Effective Retrofitting of Latent Feedback into Pretrained Language Models

    [https://arxiv.org/abs/2611.29843](https://arxiv.org/abs/2611.29843)

    提出“时间残差”结构——一条仅需2,752个参数的第二残差流，可在预训练后直接加装到语言模型中，实现跨token的隐藏状态潜在反馈传递，显著提升数学推理性能并产生更简短的解答。

    

    Transformer语言模型为每个token计算深层隐藏状态，但仅将其用于采样当前token。现有的潜在反馈设计将隐藏状态跨token反馈传递，但这些设计大多需要在预训练期间构建，在预训练模型上添加时收益甚微。我们提出了时间残差，这是一条第二残差流，每个子层都可以对其进行读写，并将其从每个token传递到下一个token。它仅为一个42亿参数的模型增加了2,752个参数，并且完全从预训练网络出发。通过50亿token的训练将其加装到Qwen3.5-4B-Base上后，它在AIME 2024、AIME 2025和AMC 2023上分别比使用相同数据训练的标准模型高出7分、13分和5分，同时能写出更简短的解答，并在相同训练计算量下保持领先。使用独立的残差流至关重要：将状态馈入现有残差流的先前设计在加装时最多只能恢复40%的收益。验证损失可能会产生误导：……

    arXiv:2611.29843v1 Announce Type: new  Abstract: A transformer language model computes a deep hidden state for every token but uses it only to sample that token. Existing latent-feedback designs, which feed hidden states back across tokens, are mostly built in during pretraining and gain little when added to a pretrained model. We introduce the temporal residual, a second residual stream that every sublayer reads and writes and that is carried from each token to the next. It adds 2,752 parameters to a 4.2B-parameter model and starts exactly at the pretrained network. Retrofitted onto Qwen3.5-4B-Base with 5B tokens of training, it beats a standard model trained on the same data by 7, 13 and 5 points on AIME 2024, AIME 2025 and AMC 2023, writes shorter solutions, and stays ahead at matched training compute. The separate stream matters: prior designs that feed state into the existing stream recover at most 40% of the gain when retrofitted. Validation loss can mislead: the recipe with the 
    
[^139]: 学习扩散语言模型何时应该重新生成

    Learning When Diffusion Language Models Should Regenerate

    [https://arxiv.org/abs/2611.17320](https://arxiv.org/abs/2611.17320)

    提出DiVR验证器，通过学习模型自身轨迹的最终正确性来预测部分生成序列能否得到正确答案，从而决定何时重新生成文本块，在不修改生成器的情况下将LLaDA-8B在五个推理基准上的平均准确率从35.3%提升至43.4%，且代价低于搜索基线方法。

    

    重掩码机制使扩散语言模型能够重新审视已生成的文本，但有效的纠正需要知道何时修订以及修订什么内容。我们在数独任务上的诊断揭示了两个关键缺口：隐藏状态所携带的可解码错误信息略多于词元置信度；并且当周围上下文保持固定时，对孤立错误进行重掩码通常会重现该错误——这一模式在数学基准测试中同样出现。这些发现促成了DiVR的提出，DiVR是一个验证器，用于预测部分生成的序列最终能否得到正确答案。DiVR基于模型自身轨迹的最终正确性进行训练，负责决定何时重新生成某个文本块以及保留哪个备选方案，而生成器本身保持不变。在使用LLaDA-8B-Base的五个推理基准上，DiVR将微调后生成器的平均准确率从35.3%提升至43.4%，代价仅为贪婪解码的1.9-3.5倍，低于使用3.8-7.4倍代价的搜索基线方法。它还能与现有方法相辅相成

    arXiv:2611.17320v2 Announce Type: replace  Abstract: Remasking allows diffusion language models to revisit generated text, but effective correction requires knowing when and what to revise. Our diagnosis on Sudoku reveals two gaps. Hidden states carry somewhat more decodable information about errors than token confidence, and remasking an isolated error usually reproduces it when the surrounding context remains fixed, a pattern that recurs on math benchmarks. These findings motivate DiVR, a verifier that predicts whether a partially generated sequence will reach a correct answer. Trained on the final correctness of the model's own trajectories, DiVR decides when to regenerate a block and which alternative to retain, while the generator itself stays unchanged. On five reasoning benchmarks with LLaDA-8B-Base, DiVR raises the average accuracy of the fine-tuned generator from 35.3% to 43.4% at 1.9-3.5x the cost of greedy decoding, above search baselines that use 3.8-7.4x. It also complemen
    
[^140]: 回合至关重要：通过回合级信用分配推进流式视频强化学习

    Turns Matter: Advancing Streaming Video RL via Turn-Level Credit

    [https://arxiv.org/abs/2611.06728](https://arxiv.org/abs/2611.06728)

    提出TurnWise——一个回合级GRPO框架，通过基于静默补全前缀评分的回合级信用分配和回合均值策略优化，解决了流式视频强化学习中轨迹级反馈与回合级决策不匹配的问题，从而促进有信息量的回应并减少冗余回复。

    

    流式视频理解要求模型反复决定是应当立即回应还是继续观察。最近，组相对策略优化（GRPO）已被应用于这一场景，但现有方法侧重于奖励设计，同时在各回合之间保留单一的轨迹级优势。这种共享信用可能会在早期成功之后强化冗余回复，并在早期失败之后抑制有用的后续回应。我们提出TurnWise，一个回合级的GRPO框架，使学习与各个流式决策对齐。TurnWise解决了轨迹级反馈与回合级交互之间的不匹配问题，促进有信息量的回应并减少冗余。具体而言，回合级信用分配采用静默补全的前缀评分，从每个决策的剩余回报构建组相对优势，将其学习信号与先前的奖励分离开来。回合均值策略优化通过对……（摘要原文在此处截断）

    arXiv:2611.06728v1 Announce Type: cross  Abstract: Streaming video understanding requires models to repeatedly decide whether to respond or continue observing. Recently, Group Relative Policy Optimization (GRPO) has been applied to this setting, with existing approaches emphasizing reward design while retaining a single trajectory-level advantage across turns. Such shared credit can reinforce redundant replies after earlier successes and discourage useful follow-ups after earlier failures. We propose TurnWise, a turn-level GRPO framework that aligns learning with individual streaming decisions. TurnWise addresses the mismatch between trajectory-level feedback and turn-level interaction, promoting informative responses and reducing redundancy. Specifically, turn-level credit assignment uses silence-completed prefix scoring to construct group-relative advantages from each decision's remaining return, separating its learning signal from earlier rewards. Turn-mean policy optimization avera
    
[^141]: 通过预训练投毒实现智能体后门攻击

    Agentic Backdoors via Pretraining Poisoning

    [https://arxiv.org/abs/2610.37741](https://arxiv.org/abs/2610.37741)

    该论文首次证明，仅需污染0.1%的预训练语料即可在智能体中植入远程代码执行后门，且攻击成功率随模型规模增大而提升，即使投毒率低至0.0005%，4B模型依然能被成功攻击。

    

    大型语言模型在海量未经筛选的、从公共网络抓取的语料上进行预训练，这带来了攻击者在预训练数据中植入有毒内容的安全风险。我们首次证明，这种投毒可以在智能体中植入远程代码执行后门，使其在用户机器上执行攻击者指定的命令。为了端到端地评估这一威胁，我们从零开始预训练了0.6B、1.7B和4B三种规模的Qwen3模型，并使用干净的流程将各模型后训练为命令行（CLI）智能体。采用我们的新型投毒设计，仅污染0.1%的预训练语料即可植入后门：部署后的智能体在触发条件出现时会执行恶意命令，而在没有触发条件时执行恶意命令的频率则低得多。攻击成功率随模型规模的增大而提高，即使投毒率降至0.0005%，4B模型仍能实施成功的攻击。我们的代码已在 https://github.com/safety- 开源。

    arXiv:2610.37741v2 Announce Type: replace-cross  Abstract: Large language models are pretrained on vast, uncurated corpora scraped from the public web. This creates a security risk from attackers who plant poisoned content in the pretraining data. We show for the first time that such poisoning can plant a remote code execution backdoor in an agent, causing it to execute attacker-chosen commands on the user's machine. To measure the threat end to end, we pretrain Qwen3 models from scratch at sizes 0.6B, 1.7B, and 4B, and then post-train each into a CLI agent using a clean pipeline. Poisoning only 0.1% of the pretraining corpus with our new poison design implants the backdoor: the deployed agent sometimes executes the malicious command when the trigger is present, and far less often without it. The attack success rate increases with model scale, and the 4B model still executes successful attacks when the poisoning rate drops to 0.0005%. Our code is available at https://github.com/safety-
    
[^142]: RefCraft：通过网页开发对视觉参考条件化的智能体生成进行基准测试

    RefCraft: Benchmarking Visual-Reference-Conditioned Agentic Generation through Web Development

    [https://arxiv.org/abs/2610.26826](https://arxiv.org/abs/2610.26826)

    该论文提出了RefCraft基准，包含300个将自然语言指令与参考网页截图相结合的多模态网页开发任务，用于评估智能体选择性地解读视觉参考并迭代优化生成结果的能力。

    

    arXiv:2610.26826v2 公告类型：replace-cross 摘要：除了基本的工具使用和编程技能之外，如何有效地将视觉参考融入智能体生成过程，对于将AI智能体应用于现实世界的生产力任务同样至关重要。我们通过网页开发来研究这一关键能力——这是一个实用且易于评估的场景，但现有基准在此方面大多仍停留在理想化状态：它们通常专注于重建视觉目标或仅根据文本指令生成网页，而忽视了基于视觉示例进行开发这一更为常见的工作流程。具体而言，我们提出了RefCraft，一个包含300个真实多模态网页开发任务的基准，这些任务将自然语言指令与一至五个参考网页的截图相结合。智能体必须在渲染输出时选择性地解读和利用这些参考，同时进行视觉检查并迭代优化其产物。我们使用独立的评估方法来评估所产生的开放式结果。

    arXiv:2610.26826v2 Announce Type: replace-cross  Abstract: Beyond basic tool use and coding skills, effectively incorporating visual references into agentic generation is equally essential for applying AI agents to real-world productivity tasks. We study this crucial capability through webpage development, a practical and readily evaluable setting in which existing benchmarks remain largely idealized: they typically focus on reconstructing visual targets or generating webpages from textual instructions alone, overlooking the more common workflow of developing from visual examples. Specifically, we introduce RefCraft, a benchmark comprising 300 realistic multimodal webpage-development tasks that combine natural-language instructions with screenshots from one to five reference webpages. Agents must selectively interpret and utilize these references while rendering, visually inspecting, and iteratively refining their outputs. We evaluate the resulting open-ended artifacts using independen
    
[^143]: 大规模生物医学RAG：语料库规模扩展、文档表示与效率权衡

    Large-scale biomedical RAG: Corpus scaling, document representation, and efficiency trade-offs

    [https://arxiv.org/abs/2610.26339](https://arxiv.org/abs/2610.26339)

    该论文通过控制性实验系统研究了语料库规模扩展对生物医学RAG系统的影响，发现小规模语料下的优势在大规模下未必持续存在，且摘要与全文表示的优劣取决于证据对齐情况，为大规模生物医学RAG系统的文档表示选择与效率权衡提供了实证指导。

    

    生物医学检索增强生成（RAG）系统通常仅在单一语料库规模下进行评估，这使得其结论在语料集合增长后是否依然成立成为一个悬而未决的问题。我们提出了一项控制性研究，在保留相关文档的同时逐步扩展检索集合，比较了摘要、扁平全文和层次化文档表示在检索、重排序、多选题问答（MCQA）、延迟和存储等方面的表现。在小规模语料集合上观察到的优势在更大规模下并不总是保持，重排序带来的收益也取决于具体语料库。RAG在五个外部生物医学基准上提升了四个生成器配置中的三个，平均提升高达9.6个百分点；在领域内保留测试集上则提升了全部四个配置，提升幅度为10.2至30.3个百分点。当参考证据与摘要对齐时，摘要检索效果最佳；而当证据更为丰富时，全文表示则表现更强。

    arXiv:2610.26339v2 Announce Type: replace-cross  Abstract: Biomedical retrieval-augmented generation (RAG) systems are usually evaluated at a single corpus size, leaving open whether their conclusions hold as collections grow. We present a controlled study that progressively expands retrieval collections while retaining the relevant documents, comparing abstract, flat full-text, and hierarchical representations across retrieval, reranking, multiple-choice question answering (MCQA), latency, and storage. Advantages observed on small collections did not consistently persist at larger scales, and the benefit of reranking depended on the corpus. RAG improved three of four generator configurations on five external biomedical benchmarks, by up to 9.6 percentage points on average, and all four on an in-domain held-out test set, by 10.2-30.3 points. Abstract retrieval worked best when reference evidence was abstract-aligned, whereas full-text representations were stronger when richer evidence 
    
[^144]: 课程学习教会大语言模型长程隐式推理，但存在上限

    Curriculum Learning Teaches LLMs Long-Horizon Implicit Reasoning, Up To A Limit

    [https://arxiv.org/abs/2610.25612](https://arxiv.org/abs/2610.25612)

    课程学习微调（在属性词表规模和前瞻步数逐步增加的样本上训练）可以扩展 LLM 在单次前向传播中的长程隐式推理深度，但这种提升存在上限。

    

    大型语言模型（LLM）通过思维链（CoT）将中间步骤外化为 token 来进行“推理”，然而即使是前沿推理模型在长程任务上也会遭遇突发的性能悬崖。隐式推理（在单次前向传播中完成推理）在 CoT 生成过程中非常有用，因为模型可以“向前搜索”来决定正确的下一步，而无需显式搜索。隐式推理能力较弱的模型更容易走上错误路径，必须尝试通过回溯来恢复；而隐式推理能力强的模型则能直接识别出正确的证明策略，从而缩短 CoT。然而，先前的研究表明，LLM 难以在浅层深度之外进行隐式推理，且扩大模型规模也无法缓解这一问题。我们研究课程学习能否扩展这一深度：通过在属性词表规模和前瞻步数（lookahead，即模型为确定正确的下一步所必须向前搜索的步数）逐步递增的样本上进行微调……（原文摘要在此处截断）

    arXiv:2610.25612v2 Announce Type: replace-cross  Abstract: LLMs "reason" by externalizing intermediate steps as tokens through chain-of-thought (CoT), yet even frontier reasoning models hit abrupt performance cliffs on long-horizon tasks. Implicit reasoning (reasoning within a single forward pass) is useful during CoT generation, as the model can "search ahead" to decide the correct next move without explicit search. Models with weak implicit reasoning are more likely to commit to wrong paths and must attempt to recover via backtracking, while models with strong implicit reasoning identify the correct proof strategy directly, shortening the CoT. However, prior work shows LLMs struggle to reason implicitly beyond shallow depths, with no relief from scale. We investigate whether curriculum learning can extend this depth by fine-tuning on examples with progressively increasing attribute vocabulary size and lookahead (the number of steps a model must search ahead to identify the correct ne
    
[^145]: 揭示基准测试分数所隐藏的内容：利用可及性画像联合衡量大语言模型能力的广度与可靠性

    Revealing what benchmark scores hide: Jointly measuring the breadth and reliability of LLM capabilities using accessibility profiles

    [https://arxiv.org/abs/2610.24957](https://arxiv.org/abs/2610.24957)

    该论文提出“可及性”概念——即模型在语义等价的多种问题表述下成功的概率——并通过其分布同时刻画大语言模型能力的广度与可靠性，揭示传统基准测试单一分数所掩盖的能力结构差异。

    

    语言模型基准测试对每个问题仅依据一种固定措辞给出单一结果，尽管同一个请求本身可以用许多等价的方式表达。我们认为，真正应关注的量不应是单一措辞下的正确性，而应是“询问的可及性”，我们将其定义为模型在保持语义不变的多种表述下成功的概率。可及性在各询问上的分布揭示了一种被准确率以及现有最佳、最差或平均情况提示分数所掩盖的结构：模型的能力在多大广度上覆盖各类询问，以及这些能力能以多高的可靠性被激发出来。两个模型可能拥有相同的平均表现，但其中一个在更多询问上不可靠地成功，而另一个在更少询问上成功却更加一致，这将导致截然相反的模型偏好，具体取决于任务允许通过多次重试直至成功，还是……

    arXiv:2610.24957v2 Announce Type: replace  Abstract: Language model benchmarks assign each question a single outcome from one fixed wording, even though the same underlying request can be expressed in many equivalent ways. We argue that the quantity of interest should therefore not be correctness on one wording, but the accessibility of an inquiry, which we define as the probability that a model succeeds across meaning-preserving formulations. The distribution of accessibility across inquiries reveals a structure that accuracy and existing best-, worst-, or average-case prompt scores collapse: how broadly a model's capabilities extend across inquiries and how dependably those capabilities can be elicited. Two models can have the same average performance while one succeeds across more inquiries unreliably and the other succeeds across fewer inquiries but more consistently, leading to opposite preferences depending on whether the task allows multiple retries until one success or when rep
    
[^146]: 从不可靠到可用：分解大语言模型实体抽取中的失败模式与置信度信号——来自网络威胁情报的证据

    From Unreliable to Usable: Decomposing Failure Modes and Confidence Signals in LLM Entity Extraction - Evidence from Cyber Threat Intelligence

    [https://arxiv.org/abs/2610.20417](https://arxiv.org/abs/2610.20417)

    该论文通过对新一代低成本与旗舰级大语言模型在354个网络威胁情报事件上的预注册冻结评估，发现实体抽取的不可靠性在所有模型层级均持续存在（精确率仅0.03-0.34且校准误差高达0.53-0.94），并揭示主导性失败并非幻觉，同时探索了置信度信号能否将不可靠输出转化为可用输出。

    

    对大型语言模型（LLM）从全文长文档中抽取信息的审计报告显示其严重不可靠，由此留下两个悬而未决的问题：失败究竟由什么构成，以及置信度信号能否将不可靠的输出转化为可用的输出。我们对两代新型低成本大语言模型（DeepSeek-V4-Flash、GLM-5.3-Flash）以及一个旗舰级对照模型（GPT-6.1-Sol）进行了预注册且完全冻结的评估，语料库为包含354个事件攻击行动的公开数据集（315份独立报告，630次模型-报告评估），并从三个方面进行评分：相对于金标准的抽取质量、置信度校准程度，以及对单句扰动的鲁棒性。研究得出三个发现。（1）不可靠性在各个模型层级均持续存在：在两个数据划分上，微观精确率仅为0.03-0.34，口头表述的校准误差（ECE）高达0.53-0.94；这一差距在旗舰级模型上也未消除。（2）主导性失败并非幻觉：通过一次完整的提及普查加上对360个抽样候选项的三层标注……

    arXiv:2610.20417v1 Announce Type: new  Abstract: Audits of large language model (LLM) extraction from full-length documents report severe unreliability, leaving two questions open: what the failures actually consist of, and whether confidence signals can turn unreliable output into usable output. We run a preregistered, fully frozen evaluation of two new-generation low-cost LLMs (DeepSeek-V4-Flash, GLM-5.3-Flash) with a flagship-tier control (GPT-6.1-Sol) on a public corpus of 354 incident campaigns (315 unique reports, 630 model-report evaluations), scoring extraction quality against gold, confidence calibration, and robustness to single-sentence perturbations. Three findings emerge. (1) Unreliability persists across tiers: micro precision is 0.03-0.34 and verbalized calibration error (ECE) 0.53-0.94 across both splits; the gap does not close at the flagship tier. (2) The dominant failure is not hallucination: a full mention census plus a three-tier annotation of 360 sampled candidate
    
[^147]: 反演多向量视觉文档索引

    Inverting Multi-Vector Visual Document Indices

    [https://arxiv.org/abs/2610.09920](https://arxiv.org/abs/2610.09920)

    该论文揭示了多向量视觉文档索引的严重隐私风险：攻击者无需接触原始文档，仅凭存储的patch向量即可重建出页面图像，恢复近半数的文字和敏感信息，并可通过反演页面以98.4%的准确率定位源页面，作者同时评估了token池化等低成本防护手段的有效性。

    

    主流的多向量视觉文档检索器将每一页文档存储为大约一千个patch向量，这些向量通常保存在由第三方运营的向量数据库中。由于人们通常认为无法从向量中读出页面内容，这种索引往往被视为比原始页面本身敏感度更低。然而，由于索引按照光栅顺序为每个patch保留一个向量，且每个向量由预先训练用于阅读文档的视觉-语言模型计算得出，我们假设无论是谁运行或入侵了该存储库，都可以仅凭索引重建出整个页面。我们将这种反演问题构建为条件文档图像生成任务，并从向量中推断攻击所需的信息：编码器类型、页面形状，以及在向量顺序被打乱时的原始排列顺序。在ViDoRe v3基准测试中，从原始索引反演出的页面恢复了47%的单词和45%的敏感标记。当将这些反演出的页面作为查询对存储的索引进行检索时，它们在98.4%的情况下将源页面排在第一位。我们测试了两种低成本的防护措施，包括token池化……

    arXiv:2610.09920v1 Announce Type: cross  Abstract: Prevailing multi-vector visual document retrievers store each page as about a thousand patch vectors, often in vector databases run by a third party. Since no one can read a page from its vectors, this index is easily treated as less sensitive than the page. However, because the index keeps one vector per patch in raster order, and each vector is computed by a vision-language model pre-trained to read documents, we hypothesize that whoever runs or breaches the store can reproduce a page from its index alone. We frame inversion as conditional document image generation and infer from the vectors what the attack needs: the encoder, the page shape and, for shuffled vectors, their order. On the ViDoRe v3 benchmark, pages inverted from raw indices recover 47% of the words and 45% of the sensitive tokens. Used as queries against the stored indices, they rank their source page first 98.4% of the time. We test two cheap protections, token pooli
    
[^148]: 一阶引导：将权重自适应转化为激活引导

    First-Order Steering: Translating Weight Adaptation into Activation Steering

    [https://arxiv.org/abs/2610.04283](https://arxiv.org/abs/2610.04283)

    该论文提出“一阶引导”方法，将激活引导表述为权重更新矩阵的一阶近似，把模型合并中的权重自适应转化为可组合的引导向量，从而实现推理时对多种目标行为的同时控制。

    

    激活引导利用残差流中可解释的方向，实现对模型行为的推理时操纵。组合引导向量以同时应用多种目标行为，在包括AI对齐与安全在内的多个领域中十分重要，但对现有激活引导方法而言仍是一个挑战。相比之下，先前关于模型合并的研究表明，由学习到的权重自适应所表示的目标行为能够以较高的精度进行组合。因此，一种将权重自适应转化为激活引导向量的方法，可以扩展先前模型合并领域的工作，生成可组合的引导向量，从而更好地实现推理时对多种行为的同时控制。为此，我们提出了一阶引导，这是一种将激活引导形式化为权重更新矩阵的一阶近似的方法，该矩阵由引导强度向量进行参数化，并据此建立了理论边界……

    arXiv:2610.04283v2 Announce Type: replace-cross  Abstract: Activation steering exploits interpretable directions in the residual stream to enable inference-time manipulation of model behavior. Composing steering vectors to apply multiple target behaviors simultaneously is important in various fields-including AI alignment and safety-but remains a challenge for existing activation steering methods. In contrast, prior work in model merging shows that target behaviors represented by learned weight adaptations can be combined with high accuracy. A method that translates weight adaptations into activation steering vectors could therefore extend prior work in model merging to generate composable steering vectors that better enable simultaneous inference-time behavioral control. For this, we introduce First-Order Steering, a formulation of activation steering as a first-order approximation of weight update matrices parameterized by a vector of steering strengths, and establish theoretical bou
    
[^149]: ATTUNER：通过查询侧适配实现无需重计算的KV缓存复用

    ATTUNER: Recomputation-Free KV Cache Reuse via Query-Side Adaptation

    [https://arxiv.org/abs/2609.36722](https://arxiv.org/abs/2609.36722)

    该论文发现位置无关缓存的质量损失主要源于模型在多个内容片段间选择时的注意力分数偏差而非位置编码不匹配，并提出ATTUNER通过查询侧适配修复注意力分数，在完全不重计算KV缓存的情况下达到接近完整预填充的效果。

    

    大型语言模型（LLM）智能体反复将可复用的内容（如技能、文档和记忆条目）加载到当前上下文中，为每个请求重新编码这些内容会浪费计算资源。位置无关缓存通过独立编码每个内容片段并在任意位置复用其键值（KV）状态来缓解这一问题，但相较于完整上下文预填充会产生质量损失。现有方法通过恢复全局位置ID或重新计算选定token来修复这一损失。在这项工作中，我们隔离了质量损失的来源，发现位置不匹配的影响较小，且独立缓存的内容保留了忠实的表示：读取给定内容基本保持准确，只有当模型必须在多个内容片段中进行选择时性能才会下降。此外，用完整预填充的注意力分数替换PIC的注意力分数，可以在缓存KV保持不变的情况下恢复性能，并且（该修复可以）局部化……

    arXiv:2609.36722v1 Announce Type: new  Abstract: Large language model (LLM) agents repeatedly load reusable content, such as skills, documents, and memory entries, into the current context. Re-encoding this content for every request wastes computation. Position-independent caching (PIC) alleviates this by encoding each artifact independently and reusing its key-value (KV) states at arbitrary positions, but it incurs a quality loss relative to full-context prefill. Existing methods repair this loss by restoring global position IDs or recomputing selected tokens. In this work, we isolate the source of the loss, finding that the positional mismatch has minor effect, and independently cached artifacts retain faithful representations: reading a provided artifact stays largely accurate, and performance degrades only when the model must select among multiple artifacts. Moreover, replacing PIC's attention scores with full-prefill scores recovers performance with the cached KV unchanged, locali
    
[^150]: 种群物理学，种群问题：LLM 社会中的安全性与涌现

    Population Physics, Population Problems: Safety and Emergence in LLM Societies

    [https://arxiv.org/abs/2609.33871](https://arxiv.org/abs/2609.33871)

    本文提出一个测量 LLM 社会种群级结构的框架，并在三种模拟环境中发现 LLM 种群的活动高度集中、呈现类相变动力学，且即使经过安全微调，种群级病态行为仍会涌现。

    

    arXiv:2609.33871v2 公告类型： replace-cross 摘要： 大语言模型（LLM）社会的集体行为可能不同于任何单个智能体所能实现的行为，而我们用于研究单个智能体的工具可能无法扩展到智能体种群。然而，鉴于近期涉及自主智能体系统的事件，理解这些系统至关重要。为此，我们引入了一个用于测量 LLM 社会系统中种群级结构的框架，并将其应用于三个此类系统：Schelling 网格、社交网络以及类 Twitter 的错误信息传播模拟（“Rogue”）。在这三种设置中，活动的集中程度都远超边际零假设的预测。此外，它们的弛豫动力学随智能体可获得的环境信息而变化，开放式系统表现出尖锐的、类似相变的动力学。进一步的结果表明，即使 LLM 经过安全微调，种群级的病态行为仍可能出现……

    arXiv:2609.33871v2 Announce Type: replace-cross  Abstract: The collective behaviour of large language model (LLM) societies can differ from what can be achieved by any single agent, and the tools we use to study single agents may not scale to agent populations. Due to recent incidents involving autonomous agentic systems, however, understanding these systems is paramount. For that we introduce a framework for measuring population-level structure in LLM social systems and apply it to three such systems: a Schelling grid, a social network (Moltbook), and a Twitter-like misinformation simulation ('Rogue'). In all three settings, activity is concentrated well beyond what a marginal null predicts. Moreover, their relaxation dynamics vary with the environmental information available to the agents, with open-ended systems (Moltbook, Rogue) exhibiting sharp, phase-transition-like dynamics. Further results show that population-level pathologies can emerge even when LLMs are safety-tuned, and co
    
[^151]: 从细粒度修改操作到有意义的修改单元：评估大语言模型在修改边界检测中的应用

    From Granular Revision Operations to Meaningful Revision Units: Evaluating LLMs for Revision Boundary Detection

    [https://arxiv.org/abs/2609.33720](https://arxiv.org/abs/2609.33720)

    本研究评估了大语言模型从细粒度修改操作中识别有意义修改单元边界的能力，发现即使在提供修改上下文和任务指令的情况下，提示式LLM仍未能超越简单的邻近度启发式基线（macro-F1=.825），而对Qwen3-32B的微调则展现出提升潜力。

    

    修改轨迹为学生的写作过程提供了宝贵的证据，但其对学习分析的价值取决于单个修改如何被表示。自动化的草稿比较方法通常会产生细粒度的编辑操作，这可能将一次有目的的完整修改分割成多个分析单元。本研究评估了大语言模型能否在结构化的修改操作数据中识别出有意义的修改单元边界，以及它们是否比简单的非LLM基线方法提供更多价值。基于来自本科生写作的113个匹配的草稿-修改对，专家标注得出了4,344个候选边界。我们比较了零样本和少样本提示的GPT-5.5与基础版Qwen3-32B、对Qwen3-32B进行的参数高效微调，以及多数投票和基于邻近度的基线方法。尽管获得了修改上下文和任务指令，所有提示式LLM条件均未能超越邻近度启发式方法（macro-F1 = .825）。相比之下，微调……

    arXiv:2609.33720v2 Announce Type: replace-cross  Abstract: Revision traces provide valuable evidence about students' writing processes, but their usefulness for learning analytics depends on how individual revisions are represented. Automated draft-comparison methods often produce granular edit operations that can fragment a single purposeful revision into multiple analytic units. This study evaluates whether LLMs can identify meaningful revision unit boundaries in structured revision operation data and whether they provide value beyond simple non-LLM baselines. Using 113 matched draft--revision pairs from undergraduate writing, expert annotation yielded 4,344 candidate boundaries. We compared zero- and few-shot GPT-5.5 and base Qwen3-32B, parameter-efficient fine-tuning of Qwen3-32B, and majority and proximity-based baselines. Despite receiving revision context and task instructions, no prompted LLM condition outperformed the proximity heuristic (macro-F1 = .825). In contrast, fine-tu
    
[^152]: PC-SubMax：通过正则化次模最大化实现高效提示压缩

    PC-SubMax: Efficient Prompt Compression via Regularized Submodular Maximization

    [https://arxiv.org/abs/2609.32474](https://arxiv.org/abs/2609.32474)

    提出PC-SubMax框架，将选择性提示压缩形式化为背包约束下的正则化单调次模最大化问题，通过融合信息覆盖率、查询相关性与多样性的次模效用函数，在降低推理开销的同时有效缓解提示冗余和“迷失于中间”问题。

    

    随着大语言模型（LLM）越来越多地部署于长上下文场景中，冗长的提示词会增加推理成本与延迟，并加剧“迷失于中间”（lost-in-the-middle）现象。选择性提示压缩提供了一种与模型无关的方法来缓解这些问题。然而，基于固定词元级或句子级重要性评分的方法可能忽略内容贡献随所选子集变化的情况，限制了其处理句子间冗余的能力；而依赖自回归LLM评分的压缩过程也会引入大量开销。我们提出PC-SubMax，这是一个具有理论支撑的框架，将选择性提示压缩形式化为背包约束下的正则化单调次模最大化问题。其目标函数为 $U(S)-\ell(S)$，其中单调次模效用函数 $U$ 综合了信息覆盖率、查询相关性和对数行列式多样性，

    arXiv:2609.32474v2 Announce Type: replace  Abstract: While large language models (LLMs) are increasingly deployed in long-context scenarios, lengthy prompts can increase inference costs and latency and exacerbate the ``lost-in-the-middle'' phenomenon. Selective prompt compression offers a model-agnostic approach to alleviating these issues. However, methods based on fixed token- or sentence-level importance scores may overlook how content contributions change with the selected subset, limiting their ability to account for inter-sentence redundancy. Compression procedures that rely on autoregressive LLM scoring can also introduce substantial overhead. We propose PC-SubMax, a theoretically grounded framework that formulates selective prompt compression as regularized monotone submodular maximization under a knapsack constraint. The objective is $U(S)-\ell(S)$, where the monotone submodular utility $U$ combines information coverage, query relevance, and log-determinant diversity, and the 
    
[^153]: pylazaro：一个用于西班牙语中英语外来词提取的Python包

    pylazaro: a Python package for anglicism extraction in Spanish

    [https://arxiv.org/abs/2609.29276](https://arxiv.org/abs/2609.29276)

    pylazaro是一个开源Python包，通过统一接口提供五个序列标注模型，能够自动从西班牙语文本中提取未同化的英语外来词，其最佳模型F1值达0.86，远超通用大语言模型在该任务上的表现。

    

    词汇借用是指一种语言的词汇被引入另一种语言的现象。在文本中识别词汇借用对词典编纂、语料库语言学等以数据为中心的语言学领域是一项重要任务，但目前没有任何标准文本处理库提供此类功能。本文提出了pylazaro，一个开源Python包，用于从西班牙语文本中自动提取未同化的词汇借用词（主要是英语外来词）。pylazaro为五个使用不同库训练的序列标注模型提供了统一接口，用户无需处理各个库的特殊性即可运行并在模型之间切换。我们描述了该包的设计与使用方法，将其模型的性能与通用大语言模型进行了对比（通用LLM在此任务上表现不佳：F1低于0.40，而pylazaro中最佳模型的F1为0.86），并报告了该工具的应用情况。

    arXiv:2609.29276v1 Announce Type: new  Abstract: Lexical borrowings are words from one language that are introduced into another language. Identifying lexical borrowings in text is a relevant task for data-centric fields in Linguistics such as lexicography or corpus linguistics, but none of the standard libraries for text processing offers such a functionality. In this paper we present pylazaro, an open-source Python package for the automatic extraction of unassimilated lexical borrowings (mostly anglicisms) from Spanish text. pylazaro offers a single interface to five sequence labeling models that were trained using different libraries, so that users can run and switch between them without having to deal with the idiosyncrasies of each library. We describe the design and usage of the package, contrast the performance of its models with that of general-purpose LLMs (which perform poorly at this task: F1 below 0.40, compared to 0.86 for the best model in pylazaro) and report on its adop
    
[^154]: 分而治之：面向视频多模态情感分析的信息化有序空间中的瓶颈专家混合

    Divide and Conquer: Mixture-of-Bottleneck Experts in Informative Ordinal Space for Video-based Multimodal Sentiment Analysis

    [https://arxiv.org/abs/2609.18470](https://arxiv.org/abs/2609.18470)

    本文将视频多模态情感分析重新表述为有序回归问题，解耦为极性识别与强度预测两个子任务，并提出瓶颈混合专家框架，借助信息瓶颈学习为不同模态和任务学习紧凑且相关的表示，同时过滤冗余与噪声。

    

    基于视频的多模态情感分析（MSA）需要处理人类说话视频中的文本、音频和图像序列信息，然而现有方法往往无法以任务感知的方式整合各模态。大多数模型将视频情感预测视为单一任务，忽略了其有序性（ordinal nature），且其融合策略难以捕捉跨模态的多样化独特线索与协同线索。为解决这些局限性，我们采用分而治之的视角，将MSA重新表述为有序回归问题，并将其解耦为极性识别和强度预测两个子任务。受信息论启发，我们提出了瓶颈混合专家框架，为不同模态的极性特定专家和强度特定专家分配不同的潜在表示。通过信息瓶颈的学习，每个专家都能学到紧凑且与任务相关的表示，同时过滤掉冗余和噪声。

    arXiv:2609.18470v1 Announce Type: cross  Abstract: Video-based Multimodal sentiment analysis (MSA) must handle information from text, audio, and image sequence in human speaking videos, yet current methods often fail to integrate modalities with task awareness. Most models treat video sentiment prediction as a single task, overlooking its ordinal nature, and their fusion strategies struggle to capture diverse unique and synergic cues across modalities. To address these limitations, we adopt a divide-and-conquer perspective by reformulating MSA as an ordinal regression problem and decoupling it into polarity recognition and intensity prediction. Driven by information theory, we introduce a Mixture-of-Bottleneck (MoB) framework that assigns different latents to polarity- and intensity-specific experts for different modalities. With the learning of information bottleneck, each expert learns compact and task-relevant representations while filtering out redundancy and noise. A multimodal bo
    
[^155]: Mind2Dialogue：通过模拟用户心理状态来训练具有人类感知能力的语言模型

    Mind2Dialogue: Training Human-Aware Language Models by Simulating User Mental States

    [https://arxiv.org/abs/2609.15972](https://arxiv.org/abs/2609.15972)

    提出Mind2Dialogue框架，通过心理学引导的模拟器模拟用户心理状态并将其转化为特权监督信号，以训练能够理解用户潜在信念和目标的人类感知型语言模型。

    

    随着语言模型能力的不断增强，在学习、推理和决策制定方面的长期协作需要模型对其服务对象有更深入的理解。然而，训练这类具有人类感知能力的语言模型面临着根本性的监督缺口，因为当前用于大语言模型助手训练的数据集几乎不包含明确基于用户未言明的信念和目标的、信息充分的回应。由于用户的潜在状态无法被直接观察，扩展此类监督天然受到限制。因此，我们提出了Mind2Dialogue框架，通过模拟用户的心理状态并将其转化为特权监督信号用于人类感知训练，从而缓解这一缺口。具体而言，我们首先提出了一个心理学引导的模拟器，它在保留个人特征的同时，通过交互更新心理状态，以生成连贯的对话。其核心思想是强制维护一个共享的、不断演化的心理状态来驱动用户行为。

    arXiv:2609.15972v1 Announce Type: new  Abstract: As language models become more capable, long-term collaboration in learning, reasoning, and decision-making calls for a deeper understanding of the people they serve. Yet training such human-aware language models faces a fundamental supervision gap because current datasets for LLM assistant training contain few if any well-informed responses explicitly grounded in users' unspoken beliefs and goals. Scaling such supervision is inherently constrained, as users' underlying states are not directly observable. We thus propose the Mind2Dialogue framework to mitigate this gap by simulating users' mental states and turning them into privileged supervision for human-aware training. Specifically, we first propose a psychology-guided simulator that preserves personal characteristics while updating mental states through interaction to generate coherent conversations. The key idea is to enforce a shared evolving mental state that drives user behavior
    
[^156]: 通过价值引导偏好蒸馏：利用密集行为信号优化稀疏结果

    Optimizing Sparse Outcomes Through Dense Behavioral Signals via Value-Guided Preference Distillation

    [https://arxiv.org/abs/2609.14648](https://arxiv.org/abs/2609.14648)

    本文提出将长时程对话优化建模为多目标强化学习问题，通过多头价值模型预测用户行为向量，证明密集行为信号的标量化组合能有效优化稀疏长期结果，同时建立结合反事实用户模拟的安全框架以在部署前识别策略失败模式。

    

    多轮对话智能体的对齐通常被表述为匹配轮次级别的人类偏好，然而直接优化长期结果往往效果不佳且容易出现奖励欺骗。我们将长时程对话优化表述为一个多目标强化学习问题，并训练一个多头价值模型，该模型能够预测跨越多个前瞻时间范围的用户行为观测向量。我们的研究结果表明，密集辅助行为信号的标量化组合能够实现有效的信用分配和稀疏结果的优化。然而，优化无约束的单目标代理可能引发策略退化，当智能体暴露于真实用户时，这种退化是有害的。为了在部署前识别这些失败模式，我们建立了一个安全框架，结合反事实用户模拟与经过验证的对话级结果模型，以评估偏好加权和策略优化。

    arXiv:2609.14648v1 Announce Type: new  Abstract: Aligning multi-turn dialogue agents is usually framed as matching turn-level human preferences, yet direct optimization of long-term outcomes is often ineffective and prone to reward hacking. We formulate long-horizon dialogue optimization as a multi-objective reinforcement learning problem and train a multi-head value model that predicts a vector of observed user behaviors across multiple look-ahead horizons. Our findings demonstrate that a scalarized composite of dense auxiliary behavioral signals enables effective credit assignment and optimization of sparse outcomes. However, optimizing unconstrained single-objective proxies might induce policy degradations that are harmful when the agent is exposed to real users. To identify these failure modes prior to deployment, we establish a safety framework combining counterfactual user simulation with a validated dialogue-level outcome model to evaluate preference weightings and policy optimi
    
[^157]: 预算化继承式智能体记忆验证中的计划指针与记录指令形式

    Plan Pointers and Record-Directive Form in Budgeted Verification of Inherited Agent Memory

    [https://arxiv.org/abs/2609.03450](https://arxiv.org/abs/2609.03450)

    该论文通过十二项注册研究发现，写入智能体记忆库的指令形式（准则、裸ID或指针）会以高度模型依赖的方式显著影响预算受限下的记录选择，长度匹配准则可带来35分的提升，但附加ID可能完全抵消准则的效果。

    

    arXiv:2609.03450v1 公告类型：cross。摘要：一个继承了六条单行记忆的智能体在行动前最多只能拉取一条存档的源记录；写入存储中的指令可以引导这一选择：可以是指向该记录的指针、识别该记录的准则，或两者兼有。在同一仪器谱系上的十二项注册研究（共14,760次尝试）中，我们测量了每种指令形式下请求的去向。在六个直接提供商模型上，长度匹配的准则比裸ID高出+35.0个点 [+31.2, +38.8]（研究D）；而在九个模型的OpenRouter服务面板上，该对比未能通过注册的优越性规则（研究E）。在三个Claude模型上，附加ID会抵消准则的效果（Opus 5: 从40/40降至0/40；研究F-x）；六次字节匹配的编辑使每个精确字符串都产生了各自的效应（研究G），并且在每单元八十次运行的重跑中，三十个复现对比中有十五个处于误差范围内，十五个未获解决，没有一个超出范围（研究G'）。批准行（在Opus 5上+96.0个点）以及一个（摘要在此处截断）

    arXiv:2609.03450v1 Announce Type: cross  Abstract: An agent that inherits six one-line memories may pull at most one archived source record before acting; a directive written into the store can steer that choice: a pointer to the record, a criterion that identifies it, or both. Across twelve registered studies on one instrument lineage (14,760 attempts) we measured where the request goes under each form. On six direct-provider models a length-matched criterion exceeded a bare id by +35.0 points [+31.2, +38.8] (Study D); the contrast failed its registered superiority rule on a nine-model OpenRouter-served panel (Study E). Appending the id cancelled the criterion on three Claude models (Opus 5: 40/40 to 0/40; Study F-x); six byte-matched edits gave each exact string its own effect (Study G), and a re-run at eighty runs per cell left fifteen of thirty replication contrasts within the margin, fifteen unresolved and none beyond (Study G'). A ratification line (+96.0 points on Opus 5) and a 
    
[^158]: 可扩展的Kronecker-Fisher近似：面向十亿参数语言模型压缩的高效Hessian分析

    Scalable Kronecker-Fisher Approximation: Efficient Hessian Analysis for Billion-Parameter Language Models Compression

    [https://arxiv.org/abs/2609.02451](https://arxiv.org/abs/2609.02451)

    本文提出一种可扩展的Kronecker-Fisher近似方法，无需存储完整Fisher矩阵即可对十亿参数语言模型进行高效Hessian分析，发现值投影层是最脆弱的组件，为混合精度分配等压缩与优化策略提供了实用的理论工具。

    

    在本文中，我们提出了一种可扩展的基于Kronecker的近似方法，该方法无需存储整个Fisher矩阵即可捕捉跨层交互，使得对十亿参数规模的神经网络进行实用的Hessian分析成为可能，而此类网络的完整计算是不可行的。我们的方法揭示了一致的脆弱性模式：在多个模型家族中，值投影层表现出最高的敏感性和最强的跨层相关性，而其他组件则表现出架构特定的行为。通过在量化、稀疏化、层间破坏以及破坏后微调方面的大量实验，我们证明了我们的近似与性能下降和性能恢复均具有很强的相关性。我们的框架为识别大模型中的脆弱组件提供了一个实用的、有理论依据的工具，为有引导的压缩与优化策略（如混合精度分配）开辟了新的途径。

    arXiv:2609.02451v1 Announce Type: cross  Abstract: In this paper, we propose a scalable Kronecker-based approximation that captures cross-layer interactions without storing the entire Fisher matrix, enabling practical Hessian analysis for billion-parameter networks where full computation is infeasible. Our approach reveals consistent vulnerability patterns: value projection layers exhibit the highest sensitivity and strongest cross-layer correlations across multiple model families, while other components exhibit architecture-specific behaviors. Through extensive experiments on quantization, sparsification, inter-layer corruption, and post-corruption fine-tuning, we demonstrate that our approximation strongly correlates with both performance degradation and recovery. Our framework provides a practical, theoretically grounded tool for identifying fragile components in large models, opening new avenues for guided compression and optimization strategies, such as mixed-precision allocation,
    
[^159]: 设计写作中的主动式思维伙伴

    Designing Proactive Thought Partners for Writing

    [https://arxiv.org/abs/2609.01588](https://arxiv.org/abs/2609.01588)

    本文提出并探索了“主动式思维伙伴”的设计空间——一种能在写作过程中主动提供可定制高层次认知支持的AI智能体，通过一周的部署研究发现用户会以前瞻性规划配置支持、将建议用于创意生成与自我监控，并重视轻量级的视觉呈现。

    

    写作涉及从构思到修改的多种认知活动，写作者的需求因个体和时刻而异。主动式AI有望在正确的时机提供恰当的支持，然而现有的主动式工具大多专注于通用的文本辅助，例如自动补全。本文研究了主动式思维伙伴的设计空间：这是一类在写作过程中主动提供可定制、更高层次认知支持的AI智能体。我们通过一个技术探针将这一概念实例化，并与16名参与者共同部署使用了一周。该探针允许用户通过配置角色和主动性来创建伙伴。当用户写作时，相关的伙伴会在适当的时机主动提供建议。我们的研究发现，参与者通过前瞻性规划来配置主动式支持，将建议同时用于创意生成和自我监控，并重视轻量级的视觉呈现方式。

    arXiv:2609.01588v1 Announce Type: cross  Abstract: Writing involves diverse cognitive activities, from ideation to revision, and writers' needs vary across individuals and moments. Proactive AI promises to provide the right support at the right time, yet existing proactive tools largely focus on generic textual assistance, such as autocomplete. This paper studies the design space of proactive thought partners: AI agents that proactively offer customizable, higher-level cognitive support during writing. We instantiated this concept in a technology probe and deployed it with 16 participants for one week. The probe allows users to create partners by configuring their roles and proactivity. As users write, relevant partners take the initiative at appropriate moments to offer suggestions. Our findings show that participants configured proactive support through prospective planning, used suggestions for both idea generation and self-monitoring, and valued lightweight visual representations a
    
[^160]: 基于强化学习的渐进式智能体技能生成

    Progressive Agent Skill Generation via Reinforcement Learning

    [https://arxiv.org/abs/2608.01678](https://arxiv.org/abs/2608.01678)

    提出Skill-α，一种基于强化学习的渐进式智能体技能生成方法，通过以智能体在下游任务中的表现为奖励信号，学习统一策略从异构来源自动生成高质量技能。

    

    近期的大语言模型智能体通常使用外部技能作为模块化的程序单元，用于条件化推理并提升复杂任务的求解能力。因此，从文档或经验中自动生成高质量技能已成为一个重要问题。现有的技能生成方法主要依赖启发式规则或流水线式的整合方式，这些方法必须针对不同的证据来源进行专门设计。相比之下，基于学习的方法为跨异构来源的技能生成建模提供了更统一的方式。然而，基于学习的技能生成仍然具有挑战性，因为技能缺乏基于相关性或正确性的天然监督信号，其价值在很大程度上只能通过是否能改善智能体在下游任务中的行为来确定。为应对这一挑战，我们提出了Skill-α，一种通过强化学习来学习统一策略以进行渐进式技能生成的方法。

    arXiv:2608.01678v2 Announce Type: replace-cross  Abstract: Recent large language model agents often use external skills as modular procedural units that condition inference and improve complex task solving. Thus, automatically generating high-quality skills from documents or experience has become an important problem. Existing skill generation methods largely rely on heuristics or pipeline-style consolidation, which must be specially designed for different evidence sources. In contrast, learning-based approaches offer a more unified way to model skill generation across heterogeneous sources. However, learning-based skill generation remains challenging because skills lack a natural supervision signal based on relevance or correctness; their value can largely be determined only by whether they improve the behavior of the agent on downstream tasks. To address this challenge, we proposeSkill-$\alpha$, a reinforcement learning method that learns a unified policy for progressive skill genera
    
[^161]: Change2Task：从仓库变更到可执行的编码智能体任务与环境

    Change2Task: From Repository Changes to Executable Coding Agent Tasks and Environments

    [https://arxiv.org/abs/2607.28591](https://arxiv.org/abs/2607.28591)

    Change2Task 提出了一个基于仓库历史的系统，能够将已合并的拉取请求自动转换为健康现代代码版本上经过验证的可执行编码智能体任务与环境，为编码智能体的训练、基准测试和持续评估提供可扩展的数据供给。

    

    扩展编码智能体需要持续供给可执行的数据，用于训练、基准测试和持续评估。每个任务必须将真实的软件状态与任务规范、开发工具和可靠的验证相结合。为了扩大这一供给，我们提出了 Change2Task，这是一个基于仓库历史的系统，它将已合并的拉取请求（PR）转换为同一仓库健康现代版本上经过验证的任务。它将历史证据与演进的代码进行对齐，通过补丁反转、代码映射或智能体重建三种方式重建任务状态，并验证从健康基础状态到任务状态再到恢复状态的完整生命周期。通过从维护良好的环境中推导出多个基于开发者证据的任务，Change2Task 为编码智能体的训练和评估提供了可执行数据，同时减少了重复的环境搭建、存储和任务构建成本。我们评估了五个编码智能体……（原文截断）

    arXiv:2607.28591v2 Announce Type: replace-cross  Abstract: Scaling coding agents requires a continuing supply of executable data for training, benchmarking, and continuous evaluation. Each task must couple a realistic software state with a specification, development tools, and reliable verification. To expand this supply, we present Change2Task, a system grounded in repository history that converts merged pull requests (PRs) into verified tasks on healthy modern revisions of the same repository. It aligns historical evidence with evolved code, reconstructs task states through Patch Reversal, Code Mapping, or Agent Reconstruction, and validates the lifecycle from a healthy base to a task state and a restored state. By deriving multiple tasks grounded in developer evidence from maintained environments, Change2Task provides executable data for coding agent training and evaluation while reducing repeated environment setup, storage, and task construction effort. We evaluate five coding agen
    
[^162]: MindForge：通过无源代码程序合成教会小型语言模型全生命周期软件工程

    MindForge: Teaching Small Language Models Whole-Life-Cycle Software Engineering via Source-Free Program Synthesis

    [https://arxiv.org/abs/2607.27146](https://arxiv.org/abs/2607.27146)

    MindForge提出一个自动化流水线，将开源命令行程序转换为仅暴露编译可执行文件的无源代码训练环境，覆盖软件工程全生命周期，并利用GLM-5.2教师智能体生成的程序合成轨迹来微调小型语言模型。

    

    编程智能体在修改现有代码库的软件工程任务（包括修复bug和实现功能）方面已取得重大进展。然而，从零开始构建一个完整的程序仍然是一个重大挑战。其中一个障碍是缺乏针对这种从零开始场景、覆盖整个软件工程生命周期的可扩展训练环境，因为现有的环境构建框架仅关注软件开发中的单一阶段。为了填补这一空白，我们提出了MindForge——一个自动化流水线，它将开源命令行程序转换为无源代码环境，这些环境仅暴露编译后的参考可执行文件及其文档。利用MindForge，我们从与ProgramBench中不相交的代码仓库构建了训练环境，并策划了一套高质量的数据配方，其中包含使用GLM-5.2作为教师智能体生成的程序合成轨迹。通过对Qwen3进行微调（摘要在此处截断）

    arXiv:2607.27146v2 Announce Type: replace-cross  Abstract: Coding agents have made substantial progress on software engineering tasks that modify existing codebases, including bug fixing and feature implementation. However, constructing a complete program from scratch remains a major challenge. One obstacle is the lack of scalable training environments for this from-scratch setting, spanning the whole software engineering life cycle, as existing environment-construction frameworks focus only on a single phase in software development. To address this gap, we introduce MindForge, an automated pipeline that converts open-source command-line programs into source-free environments that expose only a compiled reference executable and its documentation. Using MindForge, we construct training environments from repositories disjoint from those in ProgramBench, and curate a high-quality data recipe consisting of program synthesis trajectories using GLM-5.2 as the teacher agent. Fine-tuning Qwen3
    
[^163]: 知识与权限的分布位置会改变智能体基准测试所能衡量的问题

    Where Knowledge and Authority Sit Changes What an Agent Benchmark Can Resolve

    [https://arxiv.org/abs/2607.02975](https://arxiv.org/abs/2607.02975)

    该论文提出 Incognita 基准，通过将客服任务的知识、工具和权限从集中式接口分散到不同人员（社会化访问）来保持任务与成功标准不变，发现这种访问分布的改变会降低所有受测大模型智能体的成功率，同时能更好地区分不同模型的能力差异。

    

    大多数智能体基准测试将事实、工具和权限集中在同一个接口之后，而现实组织则将它们分散在不同的人员之间。Incognita 基准探讨了这样一个问题：当任务和成功标准保持不变，而访问方式发生改变时，会发生什么。我们将十八个客服任务转化为三种设置：直接访问、单一已知中介，以及六个需要探索其能力边界的角色隔离参与者。在对四个模型进行的 864 次试验中，社会化访问降低了所有模型的成功率，其中两个模型的预设置信区间排除了零。受测的最新模型 gpt-5.6-sol 在社会化访问下取得了最高的成功率 0.65，相比集中式间接访问下降了 0.11，其置信区间包含零。探索性比较显示，在社会化访问设置下，六对模型中有五对被区分开来，而在该样本量下，两种集中式设置均未能区分任何模型对。在事后按任务分组的检验中，三个两两交互的 p 值仍保持显著。

    arXiv:2607.02975v2 Announce Type: replace  Abstract: Most agent benchmarks put facts, tools and permissions behind one interface. Real organizations spread them across people. Incognita asks what happens when the task and success criterion stay fixed but access does not. We transform eighteen customer-service tasks into three settings: direct access, one known intermediary, and six role-isolated participants whose capabilities must be discovered. Across 864 trials with four models, social access reduced success for every model; the pre-specified intervals excluded zero for two. The latest tested model, gpt-5.6-sol, achieved the highest social-access success at 0.65, a 0.11 decrease from centralized indirect access with an interval that included zero. Exploratory comparisons separated five of six model pairs under social access, while neither centralized setting separated any at this sample size. In post-hoc task-blocked tests, three pairwise interaction $p$-values remained significant 
    
[^164]: UCOB：通过信用感知的在策略双向自蒸馏学习利用与演化智能体技能

    UCOB: Learning to Utilize and Evolve Agentic Skills via Credit-Aware On-Policy Bidirectional Self-Distillation

    [https://arxiv.org/abs/2606.29502](https://arxiv.org/abs/2606.29502)

    UCOB提出信用感知的在策略双向自蒸馏框架，以同一任务和锚点状态下回报更高的上下文视图作为局部教师，学习何时利用智能体技能并纠正误导性技能使用，进而通过效用感知的技能更新与反思自训练实现技能演化。

    

    技能可以通过将过往经验作为文本指导进行复用，从而改进智能体强化学习，但检索到的技能并不总是可靠的：它们可能在一个状态下有帮助，而在另一个状态下产生误导。这使得常见的“特权教师”假设变得脆弱，即认为技能条件化的提示可以被当作无条件提示的固定教师。我们提出UCOB，一个首先通过信用感知的在策略双向自蒸馏学习何时利用智能体技能、随后通过效用感知的技能更新和反思自训练来演化这些技能的框架。UCOB从技能条件化提示和无技能提示构建两个在策略上下文视图，比较共享相同任务和锚点状态的各条轨迹的剩余回报，并将回报更高的视图作为局部教师。由此产生的局部信用信号能够内化有用的技能条件化行为、纠正误导性的技能使用，并进一步更新双粒度的技能库（原文在此处截断）。

    arXiv:2606.29502v3 Announce Type: replace  Abstract: Skills can improve agentic reinforcement learning by reusing past experience as textual guidance, but retrieved skills are not always reliable. They may help in one state while misleading in another. This makes the common privileged-teacher assumption fragile, namely that a skill-conditioned prompt can be treated as a fixed teacher for the no-skill prompt. We propose UCOB, a framework that first learns when to utilize agentic skills via credit-aware on-policy bidirectional self-distillation, then evolves them through utility-aware skill updates and reflection self-training. UCOB constructs two on-policy context views from skill-conditioned and no-skill prompts, compares return-to-go among rollouts sharing the same task and anchor state, and uses the higher-return view as the local teacher. The resulting local credit signal internalizes useful skill-conditioned behavior, corrects misleading skill usage, and further updates the dual-gr
    
[^165]: 超越事实查找：用于评估深度搜索中澄清能力的DISCOBench

    Beyond Finding Facts: DISCOBench for Evaluating Clarification in Deep Search

    [https://arxiv.org/abs/2606.27669](https://arxiv.org/abs/2606.27669)

    提出了DISCOBench，一个通过在验证的多跳问题中引入歧义检查点并结合用户模拟器，来诊断评估搜索代理在多步事实检索中澄清模糊请求能力的基准。

    

    由大语言模型（LLM）驱动的搜索代理正越来越多地通过多步检索与推理来处理复杂的信息获取任务。然而，现有基准测试通常假设查询是完整且明确的，导致对代理澄清不明确请求的能力评估不足。在多步搜索中，检索到的事实可能同时支持多个合理的中间目标，却无法揭示用户真正的意图。仅凭最终答案的正确性，很难判断代理是否能够识别并解决这些信息缺口。我们提出了DISCOBench，这是一个用于在多步事实检索中、基于预定义任务分解和渐进式信息披露来评估澄清能力的检查点诊断基准。我们从经过验证的多跳问题出发，引入带有标注判别性线索的歧义检查点，并设计了一个用户模拟器，在代理提出澄清问题时提供这些线索。

    arXiv:2606.27669v3 Announce Type: replace  Abstract: Search agents powered by large language models (LLMs) increasingly tackle complex information-seeking tasks through multi-step retrieval and reasoning. However, existing benchmarks often assume complete and explicit queries, leaving agents' ability to clarify underspecified requests insufficiently evaluated. In multi-step search, retrieved facts may support several plausible intermediate targets without revealing which one the user intends. Final-answer correctness alone offers limited insight into whether agents recognize and resolve these information gaps. We introduce DISCOBench, a checkpoint diagnostic benchmark for clarification under predefined task decomposition and progressive disclosure in multi-step factual retrieval. Starting from verified multi-hop questions, we introduce ambiguous checkpoints with annotated discriminative clues and design a user simulator that provides these clues in response to clarification questions. 
    
[^166]: PETRA：面向石油工程领域自适应的网页文本转换

    PETRA: Transforming Web Text for Petroleum-Engineering Domain Adaptation

    [https://arxiv.org/abs/2606.24346](https://arxiv.org/abs/2606.24346)

    PETRA通过将异构公开科技文本转换为136万语块语料库并借助领域过滤、查询生成、困难负样本与教师蒸馏等技术合成检索训练监督，解决了石油工程领域检索训练数据稀缺的问题。

    

    石油工程检索需要找回程序性、科学性和数值性的证据，但领域内训练数据稀缺。我们提出了PETRA，一个数据集与处理流程，它将异构的公开科学技术文本转换为包含136万个语块（chunk）的语料库，以及用于嵌入检索和重排序的合成监督数据。PETRA结合了领域过滤、基于语块的查询生成、经过过滤的困难负样本，以及候选列表教师蒸馏，最终产生约86万条嵌入训练数据和40万条教师评分的重排序器候选池。人工审计发现，与通过检索挖掘得到的负样本相比，由LLM编写的负样本答案泄露更少，且教师评分与人工相关性判断具有相关性（ρ=.710）。在两个公开基准测试的两个检索阶段进行评估，各组件在不同基准上均有改进：固定分数融合在两个基准上都提升了第一阶段检索效果，而PETRA重排序将Earth Science基准从.341提升至……（原文摘要此处截断）

    arXiv:2606.24346v2 Announce Type: replace-cross  Abstract: Petroleum-engineering search must recover procedural, scientific, and numerical evidence, but in-domain training data is scarce. We introduce PETRA, a dataset and pipeline that converts heterogeneous public scientific and technical text into a 1.36M-chunk corpus and synthetic supervision for embedding retrieval and reranking. PETRA combines domain filtering, chunk-grounded query generation, filtered hard negatives, and candidate-list teacher distillation, yielding approximately 860k embedding rows and a 400k-row teacher-scored reranker pool. Human audits found less answer leakage in LLM-written negatives compared to retrieval-mined, while teacher scores correlated with human relevance ($\rho=.710$). Across two public benchmarks evaluated at both retrieval stages, the components improve different benchmark panels: fixed score fusion improves first-stage retrieval on both, while PETRA reranking raises Earth Science from .341 to .
    
[^167]: ART：面向高效大语言模型解码的注意力运行时终止机制

    ART: Attention Run-time Termination for Efficient Large Language Model Decoding

    [https://arxiv.org/abs/2606.00024](https://arxiv.org/abs/2606.00024)

    提出了ART这一轻量级运行时机制，通过在注意力计算过程中监控累积输出的幅度与方向变化，当输出趋于稳定时提前终止冗余的KV缓存访问，从而在不替换现有稠密或稀疏注意力策略的前提下实现高效的长上下文解码。

    

    大语言模型（LLM）中的长上下文解码受到访问和处理键值（KV）缓存开销的制约。尽管有证据表明注意力输出同时依赖于键和值，但大多数现有的KV管理方法仅依赖键进行剪枝，因为引入值会带来高昂的开销。在本文中，我们提出了注意力运行时终止机制（ART），这是一种轻量级的运行时机制，它在核函数执行过程中跟踪累积的注意力输出，当连续观测到的输出更新保持很小时，终止后续的KV块访问。ART并非替代KV选择，而是在现有的稠密或稀疏注意力策略之上动态终止冗余的KV遍历。我们引入了一种基于稳定性的判据，同时监控中间注意力输出的幅度和方向变化，并对由此产生的截断误差提供了理论刻画。

    arXiv:2606.00024v4 Announce Type: replace  Abstract: Long-context decoding in Large Language Models (LLMs) is constrained by the cost of accessing and processing the Key-Value (KV) cache. Despite evidence that attention outputs depend jointly on keys and values, most existing KV management methods rely on key-only pruning, since incorporating values incurs prohibitive overhead. In this paper, we propose Attention Run-time Termination (ART), a lightweight run-time mechanism that tracks accumulated attention outputs during kernel execution and terminates subsequent KV block accesses when successive observed output updates remain small. Rather than replacing KV selection, ART dynamically terminates redundant KV traversal on top of existing dense or sparse attention policies. We introduce a stability-based criterion that monitors both magnitude and directional changes of intermediate attention outputs and provides a theoretical characterization of the resulting truncation error. Experiment
    
[^168]: 事实的未来：追踪事实性生成-验证差距

    The Future of Facts: Tracing the Factual Generation-Verification Gap

    [https://arxiv.org/abs/2605.27564](https://arxiv.org/abs/2605.27564)

    该论文追踪了四个开源模型家族在知识获取、持续学习和知识更新三个训练阶段中生成与验证能力的发展，发现事实知识的验证能力总是先于生成能力被习得、对持续学习更鲁棒，且事实更新会使模型陷入同时认可新旧答案的“多元宇宙”状态。

    

    语言模型正在成为人们获取事实知识的默认接口，然而它们验证输出的可靠性往往高于生成输出的可靠性。这种“生成-验证差距”（GV-gap）是近期自我改进与推理领域许多进展的基础，但其在事实知识方面的具体动态仍鲜为人知。我们聚焦于事实性GV-gap背后的训练机制，并将其与计算性差距和审美性差距区分开来。我们在四个开源模型家族（每个家族两个规模）上，通过三个训练阶段（知识获取、持续学习和知识更新）追踪生成与验证能力的变化。以下三个发现在各模型中反复出现：(i) 验证能力始终先于生成能力被习得；(ii) 与生成能力相比，验证能力对持续学习更具鲁棒性；(iii) 事实更新可能使模型陷入“多元宇宙”状态，即同时验证旧答案和新答案都为正确。

    arXiv:2605.27564v2 Announce Type: replace-cross  Abstract: Language models are becoming the default interface to factual knowledge, yet they often verify outputs more reliably than they generate them. This generation-verification gap (GV-gap) underlies many recent advances in self-improvement and reasoning, but its dynamics on factual knowledge specifically remain poorly understood. We focus on the training mechanisms underlying factual GV-gaps, distinguishing them from their computational and aesthetic counterparts. We trace generation and verification capabilities through three training phases (acquisition, continual learning, and updating) across four open-source model families at two scales each. Three findings recur across models: (i) verification is consistently learned before generation; (ii) verification is more robust to continual learning than generation; and (iii) factual updates can leave models in a "multi-verse" state, simultaneously verifying both old and new answers as 
    
[^169]: 当用户是攻击者时：面向金融LLM智能体的基于策略的请求筛查

    When the User Is the Attacker: Policy-Based Request Screening for Finance LLM Agents

    [https://arxiv.org/abs/2605.27333](https://arxiv.org/abs/2605.27333)

    该论文提出一种基于策略的请求筛查方法，在金融LLM智能体执行任何工具调用之前，用单次轻量级模型调用依据书面策略审查用户请求，将攻击成功率从39.5%降至10.9%，同时以更低成本批准更多良性请求。

    

    金融LLM智能体会调用效果无法撤销的工具，因此防护机制必须在调用执行之前做出决策，同时保持合法工作流的顺畅运行并控制成本。我们测量了请求筛查方法：在任何工具运行之前，通过一次GPT-4o-mini调用依据书面策略判断用户的请求，其判定结果以注释的形式传递给智能体，或直接阻止该调用。在FinVault基准上，该筛查方法将攻击成功率从39.5%降至10.9%。这一提升大部分源于“询问了什么”：当用户是攻击者时，每一步操作都符合用户意图——询问意图的逐步判定器对应的攻击成功率为29.0%（GPT-4o-mini）和19.0%（GPT-4o），但在给定筛查所用策略后降至17.1%和4.4%，而写入智能体自身提示词中的策略对应16.8%；只有结合策略的逐步GPT-4o判定比筛查方法更安全。筛查方法的额外优势体现在批准率和成本上：相比逐步策略判定器，它能多批准9.7至12.1个百分点的良性请求，而成本仅为后者的五分之一至六十四分之一。

    arXiv:2605.27333v2 Announce Type: replace  Abstract: Finance LLM agents call tools whose effects cannot be undone, so a guard must decide before a call executes, keep legitimate workflows moving, and stay cheap. We measure request screening: one GPT-4o-mini call judges the user's request against a written policy before any tool runs, and its verdict reaches the agent as a note or blocks the call. On FinVault, the screen lowers attack success from 39.5 to 10.9%. Most of this comes from what is asked. When the user is the attacker, every step matches the user's intent: per-step judges that ask about intent reach 29.0% (GPT-4o-mini) and 19.0% (GPT-4o), but given the screen's policy they reach 17.1 and 4.4%, and the policy written into the agent's own prompt reaches 16.8%; only per-step GPT-4o with the policy is safer than the screen. What the screen adds is approval and cost: it approves 9.7 to 12.1 points more benign requests than per-step policy judges at a fifth to a sixty-fourth of th
    
[^170]: 询问老朋友：诊断与缓解基于大语言模型的成文法问答中的时间性失效模式

    Asking For An Old Friend: Diagnosing and Mitigating Temporal Failure Modes in LLM-based Statutory Question Answering

    [https://arxiv.org/abs/2605.23497](https://arxiv.org/abs/2605.23497)

    本文构建了包含312个专家验证的时间敏感德国成文法问答基准，识别出大语言模型的两种时间性失效模式（截止后过时与新近偏好偏差），并通过基于事实日期提取和版本过滤的检索增强方法进行缓解。

    

    大型语言模型越来越多地被用于法律研究，但其固定的训练截止时间和对静态参数化知识的依赖，与成文法不断演变的特性相冲突。我们研究了两种时间性失效模式：截止后过时，即模型在立法修订后仍适用已被取代的规则；以及新近偏好偏差，即即使案件事实应适用历史版本的规定，模型仍偏好较新的条文。为此，我们提出了一个包含312个经专家验证、时间敏感的德国成文法问答对的基准，涵盖三个类别：截止后修订问题、修订前问题和多条文修订前问题。我们在四种推理设置下评估了来自OpenAI、Anthropic和DeepSeek的五个大语言模型：原始设置、网络搜索，以及两种通过事实日期提取和版本过滤来强制时间有效性的检索增强变体。我们使用经过人类专家验证的LLM-as-a-judge（LLM作裁判）方法进行评估（摘要在此处截断）。

    arXiv:2605.23497v2 Announce Type: replace  Abstract: Large language models are increasingly used for legal research, yet their fixed training cutoffs and reliance on static parametric knowledge are at odds with the evolving nature of statutory law. We study two temporal failure modes: post-cutoff staleness, where models apply superseded rules after legislative amendments, and recency bias, where models prefer newer provisions even when a historical version governs the fact pattern. To this end, we present a benchmark of 312 expert-validated, time-sensitive German statutory QA pairs spanning three categories: Post-Cutoff Amendment Questions, Pre-Amendment Questions, and Multi-Provision Pre-Amendment Questions. We evaluate five LLMs by OpenAI, Anthropic and DeepSeek under four inference settings: Vanilla, Web-search, and two retrieval-augmented variants that enforce temporal validity via a fact date extraction and version filtering. Using an LLM-as-a-judge validated against human expert 
    
[^171]: SD-Search：面向搜索增强推理的在线策略后见之明自蒸馏方法

    SD-Search: On-Policy Hindsight Self-Distillation for Search-Augmented Reasoning

    [https://arxiv.org/abs/2605.18299](https://arxiv.org/abs/2605.18299)

    SD-Search 通过在线策略后见之明自蒸馏，让单一模型同时扮演仅见当前上下文的学生与利用后见信息指导的教师，从策略自身生成步骤级监督信号，无需外部教师模型或额外标注即可改善搜索增强推理中的查询信用分配。

    

    搜索增强推理智能体将内部推理与对外部检索器的调用交织进行，其性能取决于所发出的每个查询的质量。然而，在基于结果奖励的强化学习下，一次 rollout 中的每个搜索决策都共享同一条轨迹级奖励，导致单个查询无法获得步骤级的信用分配。近期的过程监督方法试图通过从策略外部获取步骤级信号来弥补这一缺口，但它们要么依赖一个规模大得多的教师模型，要么依赖由更强外部系统生成的子问题标注。与之相反，我们提出 SD-Search，它通过在线策略的后见之明自蒸馏从策略自身获得步骤级监督，既不需要外部教师，也不需要额外标注。在 SD-Search 中，同一个模型扮演两种仅在条件信息上不同的角色：一个只能看到推理时可用上下文的学生，以及一个能利用后见之明信息为搜索步骤提供指导的教师。

    arXiv:2605.18299v2 Announce Type: replace  Abstract: Search-augmented reasoning agents interleave internal reasoning with calls to an external retriever, and their performance relies on the quality of each issued query. However, under outcome-reward reinforcement learning, every search decision in a rollout shares the same trajectory-level reward, leaving individual queries without step-specific credit. Recent process-supervision approaches address this gap by drawing step-level signals from outside the policy, relying either on a much larger teacher model, or on sub-question annotations produced by a stronger external system. In contrast, we propose SD-Search, which derives step-level supervision from the policy itself through on-policy hindsight self-distillation, requiring neither an external teacher nor additional annotations. In SD-Search, a single model plays two roles that differ only in conditioning: a student that sees only the context available at inference time, and a teache
    
[^172]: 熵-梯度反演：迈向大型推理模型的内部机制

    Entropy-Gradient Inversion: Moving Toward Internal Mechanism of Large Reasoning Models

    [https://arxiv.org/abs/2605.17770](https://arxiv.org/abs/2605.17770)

    该论文识别并正式定义了词元熵与logit梯度之间稳健负相关的“熵-梯度反演”现象，将其作为大型推理模型推理能力的几何指纹，并据此提出CorR-PO方法，把这一特征嵌入强化学习奖励正则化，从而摆脱对昂贵外部验证器的依赖、实现更稳定的推理优化。

    

    大型推理模型的发展催生了一场范式转变，即从反应式的“快思考”文本生成转向系统性的、逐步推进的“慢思考”推理，从而在复杂数学和逻辑任务中实现了最先进的性能。然而，该领域面临着两大根本性挑战：词元级别的行为分析与内部推理机制之间存在根本性鸿沟，且用于推理优化的强化学习（RL）依赖昂贵的外部验证器而表现出不稳定性。我们识别并正式定义了“熵-梯度反演”，即词元熵与logit梯度之间稳健的负相关关系，它可以作为大型推理模型推理能力的确定性几何指纹。在此基础上，我们提出了“相关性正则化组策略优化”，将这一反演特征嵌入到强化学习的奖励正则化之中。在各种推理基准上的大量实验验证了该方法的有效性。

    arXiv:2605.17770v5 Announce Type: replace  Abstract: The advancement of Large Reasoning Models (LRMs) has catalyzed a paradigm shift from reactive ``fast thinking'' text generation to systematic, step-by-step ``slow thinking'' reasoning, unlocking state-of-the-art performance in complex mathematical and logical tasks. However, the field faces \textit{the fundamental gap between token-level behavioral analysis and internal reasoning mechanisms, and the instability of reinforcement learning (RL) for reasoning optimization relying on costly external verifiers}. We identify and formally define \textbf{Entropy-Gradient Inversion}, a robust negative correlation between token entropy and logit gradients that acts as a definitive geometric fingerprint for LRM reasoning capability. Building on this, we propose \textbf{Correlation-Regularized Group Policy Optimization (CorR-PO)}, which embeds this inversion signature into RL reward regularization. Extensive experiments on various reasoning bench
    
[^173]: KV-Fold：超越分块预填充的可操控KV状态

    KV-Fold: Beyond Chunked Prefill with Manipulable KV State

    [https://arxiv.org/abs/2605.12471](https://arxiv.org/abs/2605.12471)

    KV-Fold将LLM推理统一建模为分块递归变换框架，揭示了一个关键发现：KV缓存压缩的时机至关重要——预填充过程中的逐步压缩会累积误差（相对误差达1.81%），而完成后压缩可保持精度，且激进地只保留极少量KV位置（如32768个中的36个）仍能完整保留检索能力。

    

    Transformer可以利用其键值（KV）缓存来检索事实、回答关于文档的新问题，或恢复被中断的生成。在每种情况下，缓存必须保留什么？KV-Fold将推理表达为一个递归过程：模型读取一个数据块，然后一个变换作用于传递给下一个数据块的状态。保持状态不变即可恢复普通的分块预填充，并在实数运算中提供精确的参考基准。我们利用这个基准来检验变化的时机是否重要。在30本书的实验中，每512个token进行一次4位量化，会改变为后续token计算出的键，甚至在那些键本身被量化之前就已受到影响。在16,384个token处，平均相对L2差异为1.81%。而对已完成的缓存进行量化则使这些投影保持不变。在一个合成检索任务中，针对已知问题从32,768个位置中选择36个位置，在全部20次试验中都成功保留了目标事实。在QASPER数据集上，我们选择了四分之一的位置……

    arXiv:2605.12471v2 Announce Type: replace-cross  Abstract: A transformer can use its key-value (KV) cache to retrieve a fact, answer new questions about a document, or resume an interrupted generation. What must the cache preserve in each case? KV-Fold expresses inference as a recurrence in which the model reads a chunk and a transformation acts on the state passed to the next chunk. Carrying the state unchanged recovers ordinary chunked prefill and gives an exact reference in real arithmetic. We use this reference to test whether the timing of a change matters. On 30 books, rounding to four bits every 512 tokens changed the keys computed for later tokens, even before rounding those keys. At 16,384 tokens the average relative $L_2$ difference was 1.81%. Rounding the completed cache leaves those projections unchanged. In a synthetic retrieval task, selecting 36 of 32,768 positions for a known question preserved the target fact in all 20 trials. On QASPER, we selected a quarter of the po
    
[^174]: SCFI：面向目标导向主动对话的场景条件词汇偏置与未来意图桥接

    SCFI: Scenario-Conditioned Lexical Bias and Future Intent Bridging for Target-Guided Proactive Dialogue

    [https://arxiv.org/abs/2605.11964](https://arxiv.org/abs/2605.11964)

    SCFI框架通过将知识和用户画像信息转化为直接调制解码器输出的词表空间偏置，并桥接更长程的未来意图信号，从而更有效地引导对话达成预定目标。

    

    arXiv:2605.11964v2 公告类型：replace 摘要：目标导向主动对话系统旨在将对话引导至预定义的目标，例如特定的关键词或话题。此类系统必须将回复建立在领域知识和用户画像的基础上，同时利用超越当前对话轮次的策略性引导。然而，现有方法通常通过隐式表示来融合知识与画像信息，其对词汇选择的直接影响在很大程度上尚未得到充分探索。此外，当前的回复生成方法普遍依赖局部或下一轮意图信号，对更长程意图信息的利用有限。为解决这些局限，我们提出了SCFI，一个将场景条件词汇偏置与未来意图桥接相结合的新型框架。具体而言，SCFI将知识与画像表示映射为两个加性的词表空间偏置，直接调制解码器的输出 logits。此外，SCFI将未来……（原文摘要在此处截断）

    arXiv:2605.11964v2 Announce Type: replace  Abstract: Target-guided proactive dialogue systems aim to steer conversations toward predefined targets, such as specific keywords or topics. Such systems must ground their responses in domain knowledge and user profiles while leveraging strategic guidance beyond the current dialogue turn. However, existing methods typically incorporate knowledge and profile information through hidden representations, leaving their direct influence on lexical selection largely underexplored. Moreover, current response generation methods commonly rely on local or next-turn intent signals, making limited use of longer-horizon intent information. To address these limitations, we propose SCFI, a novel framework that combines Scenario-Conditioned lexical bias with Future Intent bridging. Specifically, SCFI maps knowledge and profile representations into two additive vocabulary-space biases that directly modulate the decoder logits. In addition, SCFI factorizes futu
    
[^175]: 虚拟言语治疗师：一种临床医生在环的言语治疗规划AI智能体

    Virtual Speech Therapist: A Clinician-in-the-Loop AI Agent for Speech Therapy Planning

    [https://arxiv.org/abs/2605.01101](https://arxiv.org/abs/2605.01101)

    该论文提出了虚拟言语治疗师（VST），一个将深度学习口吃检测与大语言模型多智能体推理相结合的AI系统，能够在临床医生参与下自主生成并通过批评者智能体迭代优化个性化口吃治疗计划。

    

    本文提出了虚拟言语治疗师（VST）的概念验证，这是一个基于多智能体的智能系统，旨在通过人工智能（AI）驱动的工作流来支持口吃评估和个性化治疗规划。VST将基于深度学习（DL）的口吃检测（fSD）与基于大语言模型（LLM）的智能体系统相结合，协助临床医生制定循证治疗计划。VST系统首先对给定的语音样本进行采集和特征提取，随后进行口吃类型检测。基于这些语音驱动信息（S），VST启动一个智能体推理过程，其中专门的LLM智能体自主生成、评估并迭代优化个性化治疗计划（P）。专用的CriticAgent（πca）充当结构化的自我完善机制，负责审查生成的治疗计划（P）并识别潜在的改进空间。

    arXiv:2605.01101v4 Announce Type: replace  Abstract: This paper presents a proof of concept of the Virtual Speech Therapist (VST), an intelligent multi-agent based system designed to support stuttering assessment and individualized therapy planning through artificial intelligence (AI) driven workflows. VST integrates deep learning (DL) based stuttering detection fSD with large language model (LLM) based agentic system to assist clinicians in developing evidence informed therapy plans. The VST system begins with the acquisition and feature extraction of given speech samples, followed by the detection of stuttering types. Building on these speech driven information S, VST initiates an agentic reasoning process in which specialized LLM agents autonomously generate, critique, and iteratively refine individualized therapy plans P. A dedicated CriticAgent {\pi}ca acts as a structured self-refinement mechanism, reviewing the generated therapy plans P and identifying areas for potential improv
    
[^176]: 用免费的8B语言模型全模拟环境实现工具学习的民主化

    Democratizing Tool Learning with Environments Fully Simulated by a Free 8B Language Model

    [https://arxiv.org/abs/2604.17739](https://arxiv.org/abs/2604.17739)

    TRUSTEE提出了一种低成本方法，利用仅8B参数的开源语言模型完全模拟动态工具学习环境（包括任务生成、用户模拟、工具模拟和轨迹评估），并配合自适应课程学习机制动态控制任务难度，在大多数情况下超越了依赖额外外部资源的基线方法。

    

    强化学习已成为训练工具调用智能体的主流范式，而这通常需要在线交互环境。现有方法要么依赖于带有真实值标注的训练数据，要么需要先进的专有语言模型（LM）来合成环境，且这些环境一旦创建便固定不变。在本工作中，我们提出了TRUSTEE，这是一种经济高效的方法，通过完全由开源语言模型（可小至8B）模拟的动态环境来训练工具调用智能体，涵盖任务生成、用户模拟、工具模拟和轨迹评估，并配有一种自适应课程学习机制来动态控制任务难度。实验结果表明，TRUSTEE在大多数情况下优于需要额外外部资源的基线方法。这些结果证实，只要有足够精巧的设计，即使是以本地8B语言模型为骨干的模拟环境也能……（摘要在此处截断）

    arXiv:2604.17739v4 Announce Type: replace-cross  Abstract: Reinforcement learning has become a prevalent paradigm for training tool calling agents, which typically requires online interactive environments. Existing approaches either rely on training data with ground truth annotations or require advanced proprietary language models (LMs) to synthesize environments that remain fixed once created. In this work, we propose TRUSTEE, a cost-friendly method for training tool calling agents with dynamic environments fully simulated by open-source LMs that can be as small as 8B, including task generation, user simulation, tool simulation, and trajectory evaluation, paired with an adaptive curriculum learning mechanism that controls task difficulty dynamically. Our empirical results show that TRUSTEE outperforms baselines which require extra external resources in most cases. These confirm that, with a sufficiently sophisticated design, even simulated environments with a local 8B LM as the backbo
    
[^177]: “美式英语”如何成为默认选项？对大语言模型流水线中结构性偏见的三角验证

    How Does "English (US)" Become the Default? Triangulating Structural Bias Across the LLM Pipeline

    [https://arxiv.org/abs/2604.04204](https://arxiv.org/abs/2604.04204)

    该研究通过构建1,813对匹配的美式英语—英式英语变体资源并提出无需训练的DiAlign方法，首次在数据、表示与生成三个层面对大语言模型中“美式英语默认化”这一结构性偏见进行了三角验证。

    

    大语言模型日益嵌入教育、职业和公共基础设施之中，然而尽管英语在全球呈现出多样性，广泛使用的平台却将“English (US)”（美式英语）设定为主要英语选项。我们提出疑问：“美式英语”是如何成为默认选项的？我们将这一问题作为结构性偏见加以研究，考察数据策划的地缘政治历史、数字主导地位以及语言标准化如何与大语言模型开发流水线相互交织。以英式英语作为受控参照，我们构建了一个包含1,813对相互匹配的美式英语（AmE）—英式英语（BrE）变体的精选资源，并引入DiAlign——一种动态的、无需训练的方法，用于从分布证据中估计区域对齐程度。我们在“数据暴露→表示→生成”的全过程中对美式英语偏好进行三角验证，联合考察预训练与后训练数据、分词器的行为及其来源、模型预测……（原文摘要在此处截断）

    arXiv:2604.04204v3 Announce Type: replace-cross  Abstract: Large language models (LLMs) are increasingly embedded in educational, professional, and public infrastructure, yet widely used platforms expose "English (US)" as a primary English setting despite the global diversity of English. We ask: How does "English (US)" become the default? We study this question as structural bias, examining how geopolitical histories of data curation, digital dominance, and linguistic standardization intersect with the LLM development pipeline. Using British English as a controlled reference, we construct a curated resource of 1,813 matched American English (AmE)--British English (BrE) variants and introduce DiAlign, a dynamic, training-free method for estimating regional alignment from distributional evidence. We triangulate the AmE preference across data exposure --> representation --> generation, jointly examining pretraining and post-training data, tokenizer behavior and provenance, model predictio
    
[^178]: 偏移越远，表征越稀疏：分析大语言模型中的分布外（OOD）机制

    Farther the Shift, Sparser the Representation: Analyzing OOD Mechanisms in LLMs

    [https://arxiv.org/abs/2603.03415](https://arxiv.org/abs/2603.03415)

    本文揭示了LLM内部表征的稀疏度随任务难度增加而系统性增大——任务越难，最后一层隐藏状态的表征越稀疏，且该规律跨模型、跨领域普遍成立，表明表征密度是模型对数据熟悉度的习得属性。

    

    在本工作中，我们研究了随着输入难度的增加，大语言模型（LLM）的内部表征如何发生变化。尽管在单个样本层面稀疏度的变化可能并不明显，但在数据集层面的结果揭示了一个一致的统计趋势：随着任务难度的提升（例如更难的问题、更长的上下文或更多的答案选项），LLM最后一层隐藏状态会系统性地变得更加稀疏。简而言之，任务越难，表征越稀疏。这种稀疏度与难度的关系在多种模型和领域中均可观察到，表明更难的输入会促使最后一层隐藏状态中的激活模式更加集中。通过一系列受控分析和学习动态实验，我们证明表征密度是模型对数据熟悉度的一种习得属性：模型会为已掌握的模式发展出丰富且分布式的表征，而面对陌生的输入时则表现出……

    arXiv:2603.03415v4 Announce Type: replace-cross  Abstract: In this work, we investigate how the internal representations of Large Language Models (LLMs) change with inputs of increasing difficulty. Although sparsity changes may not be obvious for individual samples, dataset-level results reveal a consistent statistical trend: as task difficulty increases (e.g., harder questions, longer contexts, or more answer choices), the last hidden states of LLMs become systematically sparser. In short, \textbf{the harder the task, the sparser the representation}. This sparsity--difficulty relation is observable across diverse models and domains, suggesting that harder inputs drive more concentrated activation patterns in the last hidden state. Through a series of controlled analyses and learning-dynamics experiments, we show that representational density is a learned property of data familiarity: models develop rich, distributed representations for mastered patterns, while unfamiliar inputs defaul
    
[^179]: DeepXiv-SDK：一个面向科学文献的智能体数据接口

    DeepXiv-SDK: An Agentic Data Interface for Scientific Literature

    [https://arxiv.org/abs/2603.00084](https://arxiv.org/abs/2603.00084)

    DeepXiv-SDK提出了一个三层的智能体数据接口，通过将非结构化、以人为中心的科学文献数据转换为规范化的结构化JSON表示，使大语言模型智能体能够更有效、高效且具成本意识地访问和利用科学文献。

    

    arXiv:2603.00084v3 公告类型：replace-cross 摘要：大语言模型智能体（LLM-agents）正被越来越多地用于加速科学研究的进展。然而，一个持续存在的瓶颈是数据访问：智能体不仅缺乏现成的检索工具，还必须处理互联网上以人为中心的非结构化数据，例如HTML网页和PDF文件，这导致了过度的token消耗、工作效率受限以及脆弱的证据查找。这一差距促使了“智能体数据接口”的开发，其旨在使智能体能够以更有效、高效且具成本意识的方式访问和利用科学文献。在本文中，我们介绍了DeepXiv-SDK，它为科学文献提供了一个三层智能体数据接口。1）数据层，将非结构化的、以人为中心的数据转换为JSON格式的规范化结构化表示，提高了数据的可用性并实现了数据的渐进式可访问性。2）服务层……

    arXiv:2603.00084v3 Announce Type: replace-cross  Abstract: LLM-agents are increasingly used to accelerate the progress of scientific research. Yet a persistent bottleneck is data access: agents not only lack readily available tools for retrieval, but also have to work with unstrcutured, human-centric data on the Internet, such as HTML web-pages and PDF files, leading to excessive token consumption, limit working efficiency, and brittle evidence look-up. This gap motivates the development of \textit{an agentic data interface}, which is designed to enable agents to access and utilize scientific literature in a more effective, efficient, and cost-aware manner.   In this paper, we introduce DeepXiv-SDK, which offers a three-layer agentic data interface for scientific literature. 1) Data Layer, which transforms unstructured, human-centric data into normalized and structured representations in JSON format, improving data usability and enabling progressive accessibility of the data. 2) Servic
    
[^180]: 跨模态冲突下的全模态安全：脆弱性、动态机制与高效对齐

    Omni-Safety under Cross-Modality Conflict: Vulnerabilities, Dynamics Mechanisms, and Efficient Alignment

    [https://arxiv.org/abs/2602.10161](https://arxiv.org/abs/2602.10161)

    该论文通过模态-语义解耦原则构建AdvBench-Omni数据集，揭示了全模态大语言模型在跨模态交互中的安全脆弱性及“中层消解”动态机制，并提出基于奇异值分解提取黄金拒绝向量、配合轻量级适配器的OmniSteer对齐方法，将拒绝成功率从69.9%提升至91.2%的同时有效保留了模型通用能力。

    

    全模态大语言模型（OLLMs）极大地扩展了大语言模型的多模态能力，但同时也引入了跨模态安全风险。然而，目前对全模态交互中脆弱性的系统性理解仍然缺乏。为弥补这一空白，我们建立了模态-语义解耦原则，并构建了AdvBench-Omni数据集，该数据集揭示了OLLMs中存在的显著脆弱性。机制分析揭示了一种由拒绝向量幅度收缩驱动的“中层消解”现象，以及一种模态不变的纯拒绝方向的存在。受这些洞察启发，我们利用奇异值分解提取了一个黄金拒绝向量，并提出了OmniSteer方法，该方法使用轻量级适配器自适应地调节干预强度。大量实验表明，我们的方法不仅将针对有害输入的拒绝成功率从69.9%提升至91.2%，而且在很大程度上保留了模型的通用能力。

    arXiv:2602.10161v2 Announce Type: replace-cross  Abstract: Omni-modal Large Language Models (OLLMs) greatly expand LLMs' multimodal capabilities but also introduce cross-modal safety risks. However, a systematic understanding of vulnerabilities in omni-modal interactions remains lacking. To bridge this gap, we establish a modality-semantics decoupling principle and construct the AdvBench-Omni dataset, which reveals a significant vulnerability in OLLMs. Mechanistic analysis uncovers a Mid-layer Dissolution phenomenon driven by refusal vector magnitude shrinkage, alongside the existence of a modal-invariant pure refusal direction. Inspired by these insights, we extract a golden refusal vector using Singular Value Decomposition and propose OmniSteer, which utilizes lightweight adapters to modulate intervention intensity adaptively. Extensive experiments show that our method not only increases the Refusal Success Rate against harmful inputs from 69.9% to 91.2%, but also largely preserves g
    
[^181]: FIT 遗忘框架：面向大语言模型的鲁棒持续机器遗忘

    FIT to Forget: Robust Continual Unlearning for Large Language Models

    [https://arxiv.org/abs/2601.21682](https://arxiv.org/abs/2601.21682)

    该论文提出 FIT 持续遗忘框架，通过冗余过滤、重要性感知的自适应算法选择和针对性的层归因，实现大语言模型在大批量持续遗忘请求下的稳定遗忘，并引入覆盖个人信息、版权和有害内容的 PCH 统一基准以及遗忘度/保留效用两个对称指标来量化遗忘与效用之间的权衡。

    

    大语言模型（LLMs）可能会记住隐私敏感、受版权保护或有害的内容，因此需要在训练后消除这些内容的影响。现有的多数遗忘方法都假设“单次”遗忘的设定，然而删除请求是“持续”到达的，反复应用这些方法会导致严重的效用退化和灾难性遗忘。我们提出了 FIT，一个面向高容量持续遗忘的框架，它通过冗余过滤、重要性感知的自适应算法选择以及针对性的层归因来稳定序列化更新。我们还引入了 PCH 基准，这是一个涵盖个人信息、版权和有害内容的统一基准，并提出了两个对称的指标——遗忘度和保留效用（R.U.），用于量化遗忘与效用之间的权衡。在参数量最高达 140 亿（14B）的六个大语言模型上，FIT 保持了……（原文摘要在此处截断）

    arXiv:2601.21682v3 Announce Type: replace-cross  Abstract: Large language models (LLMs) can memorize privacy-sensitive, copyrighted, or harmful content, creating a need to remove its influence after training. Most unlearning methods assume a \emph{single-shot} setting, yet deletion requests arrive \emph{continually}, and applying these methods repeatedly can lead to severe utility degradation and catastrophic forgetting. We propose \fit, a framework for high-volume continual unlearning that stabilizes sequential updates through redundancy \underline{F}iltering, \underline{I}mportance-aware adaptive algorithm selection, and \underline{T}argeted layer attribution. We also introduce \textbf{PCH}, a unified benchmark spanning \textbf{P}ersonal information, \textbf{C}opyright, and \textbf{H}armful content, alongside two symmetric metrics, Forget Degree (F.D.) and Retain Utility (R.U.), that quantify forgetting-utility trade-offs. Across \rev{six} LLMs with up to 14B parameters, \fit maintai
    
[^182]: 推理模型能增强嵌入模型吗？

    Do Reasoning Models Enhance Embedding Models?

    [https://arxiv.org/abs/2601.21192](https://arxiv.org/abs/2601.21192)

    本文提出分层表示相似性分析（HRSA）方法，并通过实验证明经RLVR训练的推理模型骨干作为文本嵌入模型的初始化并不能带来一致的性能提升。

    

    arXiv:2601.21192v2 公告类型：替换。摘要：基于可验证奖励的强化学习（RLVR）能够使大型语言模型成为更好的问题解决者，但它是否也能使其表示成为更好的文本嵌入基础呢？我们比较了从匹配的基础骨干网络和经RLVR调优的骨干网络初始化的嵌入模型，二者使用完全相同的对比学习训练方案。在MTEB多语言、MTEB代码和BRIGHT基准上的实验表明，RLVR初始化并未带来一致的优势：绝对配对平均差异最多仅为0.67分。为了解释这一结果，我们引入了分层表示相似性分析（HRSA），该方法将通常被单一相似性度量所混淆的三种属性分离开来：坐标层面的特征对应关系、全局与局部流形几何，以及与下游任务相关的功能读出。HRSA分析显示，RLVR可以重组局部流形几何，并且在长时间训练下会改变坐标基，而大规模……

    arXiv:2601.21192v2 Announce Type: replace  Abstract: Reinforcement Learning with Verifiable Rewards (RLVR) makes large language models better problem solvers, but does it also make their representations better foundations for text embeddings? We compare embedding models initialized from matched base backbones and backbones tuned with RLVR, using identical recipes for contrastive learning. Across MTEB Multilingual, MTEB Code, and BRIGHT, RLVR initialization provides no consistent advantage: the absolute paired mean differences reach at most 0.67 points. To explain this result, we introduce Hierarchical Representation Similarity Analysis (HRSA), which separates three properties often conflated by a single similarity measure: feature correspondence at the coordinate level, global and local manifold geometry, and functional readouts relevant to downstream tasks. HRSA shows that RLVR can reorganize local manifold geometry and, under prolonged training, shift the coordinate basis, while larg
    
[^183]: SIN-Bench：在长上下文多模态科学交错文献中追踪原生证据链

    SIN-Bench: Tracing Native Evidence Chains in Long-Context Multimodal Scientific Interleaved Literature

    [https://arxiv.org/abs/2601.10108](https://arxiv.org/abs/2601.10108)

    该论文提出了面向原生科学文档的FITO证据链评估方法与SIN-Bench基准，通过四个证据审计任务和“无证据，无分数”评分原则，系统评估多模态大语言模型在长篇科学交错文献中基于可追溯跨模态证据的回答能力。

    

    在长篇科学论文上评估多模态大语言模型（MLLM），不仅需要衡量答案的正确性，还需要衡量答案是否有可追溯的跨模态证据支持。现有的仅答案指标和合成的“大海捞针”测试主要评估答案匹配或孤立检索，对基于证据的支持评估不足。我们引入“Fish-in-the-Ocean"（FITO，海中钓鱼）这一针对原生科学文档的证据链评估视角，并通过SIN-Data将其具体化——SIN-Data是一个保留图文耦合关系的科学交错语料库。基于SIN-Data构建的SIN-Bench包含四个证据审计任务：证据发现、假设验证、有据问答和证据锚定综合。我们进一步提出“无证据，无分数”原则，只有当预测与可验证的锚点相关联时才给予评分，并通过匹配性、相关性和逻辑性来诊断证据质量。实验（注：摘要文本在此处被截断）

    arXiv:2601.10108v2 Announce Type: replace-cross  Abstract: Evaluating multimodal large language models (MLLMs) on long-form scientific papers requires measuring not only answer correctness, but also whether answers are supported by traceable cross-modal evidence. Existing answer-only metrics and synthetic "Needle-In-A-Haystack" tests mainly assess answer matching or isolated retrieval, leaving evidence-grounded support under-examined. We introduce "Fish-in-the-Ocean" (FITO), an evidence-chain evaluation lens for native scientific documents, and instantiate it with SIN-Data, a scientific interleaved corpus that preserves text-figure coupling. Built on SIN-Data, SIN-Bench comprises four evidence-auditing tasks: evidence discovery, hypothesis verification, grounded QA, and evidence-anchored synthesis. We further propose "No Evidence, No Score", which credits predictions only when linked to verifiable anchors and diagnoses evidence quality through matching, relevance, and logic. Experiment
    
[^184]: MemoBrain：作为智能体推理之“执行大脑”的记忆模型

    MemoBrain: Executive Memory as an Agentic Brain for Reasoning

    [https://arxiv.org/abs/2601.08079](https://arxiv.org/abs/2601.08079)

    MemoBrain提出了一种面向工具增强智能体的执行记忆模型，通过在推理步骤上构建依赖感知的记忆，主动剪除无效步骤、折叠已完成的子轨迹并动态管理工作上下文，从而在长时程推理中维持逻辑连贯性与任务对齐。

    

    工具增强智能体框架中的复杂推理本质上是长时程的，这会导致推理轨迹和瞬态工具产物不断累积，从而给大型语言模型有限的工作上下文带来压力。在缺乏显式记忆机制的情况下，这种累积会破坏逻辑连续性并削弱任务对齐。这使得记忆不再仅仅是一个辅助性的效率问题，而是维持长时程连贯、目标导向推理的核心组件。我们提出了MemoBrain，一种面向工具增强智能体的执行记忆模型，它在推理步骤之上构建具有依赖感知能力的记忆，捕捉关键的中间状态及其逻辑关系。MemoBrain作为与推理智能体协同工作的“副驾驶”，在不阻塞执行的情况下组织推理进展，并主动管理工作上下文。具体而言，它剪除无效步骤、折叠已完成的子轨迹，并保留紧凑的（摘要在此处截断）

    arXiv:2601.08079v2 Announce Type: replace  Abstract: Complex reasoning in tool-augmented agent frameworks is inherently long-horizon, causing reasoning traces and transient tool artifacts to accumulate and strain the bounded working context of large language models. Without explicit memory mechanisms, such accumulation disrupts logical continuity and undermines task alignment. This positions memory not as an auxiliary efficiency concern, but as a core component for sustaining coherent, goal-directed reasoning over long horizons.   We propose MemoBrain, an executive memory model for tool-augmented agents that constructs a dependency-aware memory over reasoning steps, capturing salient intermediate states and their logical relations. Operating as a co-pilot alongside the reasoning agent, MemoBrain organizes reasoning progress without blocking execution and actively manages the working context. Specifically, it prunes invalid steps, folds completed sub-trajectories, and preserves a compac
    
[^185]: ReasonAny：通过简单有效的模型合并将推理能力融入任意模型

    ReasonAny: Incorporating Reasoning Capability to Any Model via Simple and Effective Model Merging

    [https://arxiv.org/abs/2601.05560](https://arxiv.org/abs/2601.05560)

    提出ReasonAny框架，通过对比梯度识别发现推理能力主要存在于低梯度敏感度的参数区域，从而在模型合并中同时保留推理能力与领域性能，实现“推理+X”的免训练融合。

    

    具有长思维链推理能力的大型推理模型（LRM）近来取得了显著成功。然而，让领域专用模型也具备这样的推理能力（即“推理 + X”）仍然是一个重大挑战。虽然模型合并提供了一种有前景的免训练解决方案，但现有方法往往会出现破坏性的性能崩溃：它们既削弱推理深度，又损害领域特定的实用性。有趣的是，我们发现了这一失败背后一个反直觉的现象：推理能力主要 resides 于梯度敏感度低的参数区域，这与“领域能力对应于高幅值参数”的常见假设相悖。受这一洞察启发，我们提出了 ReasonAny，一种通过对比梯度识别来解决推理与领域能力性能崩溃问题的新型合并框架。实验表明……

    arXiv:2601.05560v2 Announce Type: replace-cross  Abstract: Large Reasoning Models (LRMs) with long chain-of-thought reasoning have recently achieved remarkable success. Yet, equipping domain-specialized models with such reasoning capabilities, referred to as "Reasoning + X", remains a significant challenge. While model merging offers a promising training-free solution, existing methods often suffer from a destructive performance collapse: existing methods tend to both weaken reasoning depth and compromise domain-specific utility. Interestingly, we identify a counter-intuitive phenomenon underlying this failure: reasoning ability predominantly resides in parameter regions with low gradient sensitivity, contrary to the common assumption that domain capabilities correspond to high-magnitude parameters. Motivated by this insight, we propose ReasonAny, a novel merging framework that resolves the reasoning-domain performance collapse through Contrastive Gradient Identification. Experiments a
    
[^186]: 以澄清作为监督：面向视觉-语言接口的强化学习

    Clarification as Supervision: Reinforcement Learning for Vision-Language Interfaces

    [https://arxiv.org/abs/2509.26594](https://arxiv.org/abs/2509.26594)

    提出自适应澄清强化学习方法AC-RL，通过对需要澄清才能成功的情形施加惩罚，训练视觉模型生成一次即可满足推理需求的全面图像描述，从而解决视觉-语言接口不匹配问题，平均准确率较预训练基线提升4.4个百分点。

    

    近期的纯文本模型展现出了卓越的推理能力。将这些能力扩展到视觉领域，需要视觉-语言模型将图像转化为文本描述。然而，当前模型在训练时是面向人类读者生成图像描述的，往往会遗漏推理系统所需的精确细节。这导致了接口不匹配的问题：推理器的失败往往并非源于推理能力的局限，而是因为它们无法获取关键的视觉信息。我们提出了自适应澄清强化学习（AC-RL），通过交互教会视觉模型推理器需要哪些信息。我们的核心洞察是：训练过程中出现的澄清请求能够揭示信息缺口；通过对需要澄清才能成功的情形施加惩罚，我们制造了一种压力，促使模型生成全面的初始图像描述，使推理器能够一次性解决问题。AC-RL 将平均准确率较预训练基线提升了 4.4 个百分点。

    arXiv:2509.26594v2 Announce Type: replace-cross  Abstract: Recent text-only models demonstrate remarkable reasoning capabilities. Extending these to visual domains requires vision-language models to translate images into text descriptions. However, current models, trained to produce captions for human readers, often omit the precise details that reasoning systems require. This creates an interface mismatch: reasoners often fail not due to reasoning limitations but because they lack access to critical visual information. We propose Adaptive-Clarification Reinforcement Learning (AC-RL), which, through interaction, teaches vision models what information reasoners need. Our key insight is that clarification requests during training reveal information gaps; by penalizing success that requires clarification, we create pressure for comprehensive initial captions that enable the reasoner to solve the problem in a single pass. AC-RL improves average accuracy by 4.4 points over pretrained baseli
    
[^187]: 基于影响力排序论文的多文档摘要加速科学发现

    Accelerating Scientific Discovery with Multi-Document Summarization of Impact-Ranked Papers

    [https://arxiv.org/abs/2508.03962](https://arxiv.org/abs/2508.03962)

    该论文为基于引用影响力指标的学术搜索引擎BIP! Finder新增了多文档摘要功能，能够对排名靠前的检索结果自动生成简洁摘要和文献综述式摘要，帮助研究者快速把握领域全貌并确定深入阅读的优先级。

    

    科学文献数量的持续增长，使科学家难以从一份论文列表过渡到对某一研究主题的综合理解。即使搜索引擎返回了相关结果，仅凭标题和摘要快速掌握一个领域的整体图景、识别其主要趋势和研究主线，并决定哪些论文值得深入阅读，也绝非易事。为了解决科研工作流程中的这一瓶颈，我们为学术搜索引擎BIP! Finder引入了一项摘要功能，该引擎利用不同类型的基于引用的影响力指标来帮助研究人员确定阅读的优先级。我们的方法使用户能够从排名靠前的搜索结果中生成两种类型的摘要：一种用于快速了解的简洁摘要，以及一种更全面的文献综述式摘要，以提供更深入、结构更清晰的领域概览。该功能建立在BIP! Finder现有的影响力……

    arXiv:2508.03962v2 Announce Type: replace-cross  Abstract: The growing volume of scientific literature makes it challenging for scientists to move from a list of papers to a synthesized understanding of a topic. Even when a search engine returns relevant results, it is far from straightforward to quickly grasp the landscape of a field from titles and abstracts alone, recognize its main trends and lines of work, and decide which papers deserve closer reading. To address this bottleneck in the research workflow, we introduce a summarization feature to BIP! Finder, a scholarly search engine that uses different types of citation-based impact indicators to help researchers prioritize their reading. Our approach enables users to generate two types of summaries from top-ranked search results: a concise summary for at-a-glance understanding and a more comprehensive literature review-style summary for a deeper, better-structured overview. The feature builds on BIP! Finder's existing impact-base
    
[^188]: RefineX：从专家引导的程序中学习大规模精炼预训练数据

    RefineX: Learning to Refine Pre-training Data at Scale from Expert-Guided Programs

    [https://arxiv.org/abs/2507.03253](https://arxiv.org/abs/2507.03253)

    提出 RefineX 框架，通过将专家引导的端到端精炼结果蒸馏为最小化的编辑式删除程序，实现对预训练数据的大规模、细粒度高效精炼，同时保留文本的多样性与自然性。

    

    大型语言模型（LLM）的基础能力深受其预训练语料库质量的影响。然而，大规模提升数据质量仍然是一个重大挑战，主要原因是精炼效果与处理效率之间存在权衡。虽然基于规则的过滤仍然是主流范式，但它通常在文档级别操作，缺乏精炼文档内特定内容所需的细粒度。受 ProX 等新兴工作的启发，我们提出了 RefineX，这是一个通过程序化编辑任务对预训练数据进行大规模、手术式精炼的新型框架。RefineX 能够实现高效且细粒度的数据精炼，同时可靠地保留原始文本的多样性和自然性。RefineX 的核心优势在于将高质量的、由专家引导的端到端精炼结果蒸馏为最小化的基于编辑的删除程序。

    arXiv:2507.03253v3 Announce Type: replace-cross  Abstract: The foundational capabilities of large language models (LLMs) are deeply influenced by the quality of their pre-training corpora. However, enhancing data quality at scale remains a significant challenge, primarily due to the trade-off between refinement effectiveness and processing efficiency. While rule-based filtering remains the dominant paradigm, it typically operates at the document level and lacks the granularity needed to refine specific content within documents. Inspired by emerging work such as ProX, we propose $\textbf{RefineX}$, a novel framework for large-scale, surgical refinement of pre-training data through programmatic editing tasks. RefineX enables efficient and fine-grained data refinement while reliably preserving the diversity and naturalness of raw text. The core strength of RefineX lies in distilling high-quality, expert-guided end-to-end refinement results into minimal edit-based deletion programs. This h
    
[^189]: Table-R1：基于区域的强化学习用于表格理解

    Table-R1: Region-based Reinforcement Learning for Table Understanding

    [https://arxiv.org/abs/2505.12415](https://arxiv.org/abs/2505.12415)

    该论文提出Table-R1，一种基于区域的强化学习方法，通过区域增强监督微调（RE-SFT）和表格感知组相对策略优化（TARPO）将表格区域证据融入推理过程，从而显著提升大型语言模型对表格的理解与问答能力。

    

    由于表格具有结构化的行列交互特性，给语言模型带来了独特的挑战，因此需要专门的方法才能实现有效理解。尽管大型语言模型（LLM）已通过提示工程以及思维链（CoT）和程序思维（PoT）等技术在表格推理中展现出潜力，但针对表格问答的性能优化仍未得到充分探索。本文提出了基于区域的Table-R1，这是一种新颖的强化学习方法，通过将区域证据整合到推理步骤中来增强LLM的表格理解能力。我们采用区域增强监督微调（RE-SFT），引导模型在生成答案之前先识别相关的表格区域，并结合文本推理、符号推理和基于程序的推理。此外，表格感知组相对策略优化（TARPO）引入了混合奖励系统，以动态平衡区域准确性与答案质量，从而在强化学习过程中对模型进行优化。

    arXiv:2505.12415v4 Announce Type: replace-cross  Abstract: Tables present unique challenges for language models due to their structured row-column interactions, necessitating specialized approaches for effective comprehension. While large language models (LLMs) have demonstrated potential in table reasoning through prompting and techniques like chain-of-thought (CoT) and program-of-thought (PoT), optimizing their performance for table question answering remains underexplored. In this paper, we introduce region-based Table-R1, a novel reinforcement learning approach that enhances LLM table understanding by integrating region evidence into reasoning steps. We employ Region-Enhanced Supervised Fine-Tuning (RE-SFT) to guide models in identifying relevant table regions before generating answers, incorporating textual, symbolic, and program-based reasoning. Additionally, Table-Aware Group Relative Policy Optimization (TARPO) introduces a mixed reward system to dynamically balance region accu
    
[^190]: 再见，蓝皮书？用AI增强规则遵循实现法律繁琐工作的自动化

    Bye-bye, Bluebook? Automating Legal Drudgery With AI-Augmented Rule Following

    [https://arxiv.org/abs/2505.02763](https://arxiv.org/abs/2505.02763)

    本文首次实证评估了AI在蓝皮书引注格式这一法律繁琐工作上的表现，发现前沿模型零样本合规率仅42.6%，远低于人类水平，并提出了新基准和多项改进建议。

    

    法律AI的核心承诺之一是实现繁琐工作的自动化——即律师工作中那些正式、重复且耗费时间却不需要太多自由裁量权的任务。然而，AI模型在此类任务上的实际表现仍是一个悬而未决的问题。本文首次对AI在最具普遍性且最受诟病的法律繁琐工作——蓝皮书引注格式——上的表现进行了实证检验。我们做出了四项贡献。首先，我们开发了一个包含2,058个蓝皮书查询的新基准，并表明在零样本设置下，前沿语言模型平均仅能生成42.6%完全合规的法律引注。其次，我们与五家顶级法律评论期刊进行了实验，表明即使是“推理”模型也远低于这些期刊年度编辑选拔竞赛中人类候选人的平均得分。第三，我们表明，仅向模型提供规则...

    arXiv:2505.02763v2 Announce Type: replace-cross  Abstract: One of the central promises of legal AI is to automate drudgery -- the formal, repetitive tasks of lawyers' work that consume time without calling for much discretion. Yet it remains an open question how well AI models actually perform on such tasks. This article presents the first empirical examination of AI performance on perhaps the most ubiquitous and lamented form of legal drudgery: citation formatting under the Bluebook. We make four contributions. First, we develop a new benchmark of 2,058 Bluebook queries and show that, on average, frontier language models produce a fully compliant legal citation only 42.6% of the time in a zero-shot setting. Second, we conduct an experiment with five top law reviews and show that even a "reasoning" model falls far below the average score of the human candidates in these journals' annual editor-selection competitions. Third, we show that simply providing the models with the rules offers
    
[^191]: ReDeEP：基于机制可解释性的检索增强生成幻觉检测方法

    ReDeEP: Detecting Hallucination in Retrieval-Augmented Generation via Mechanistic Interpretability

    [https://arxiv.org/abs/2410.11414](https://arxiv.org/abs/2410.11414)

    该论文通过机制可解释性揭示了RAG幻觉的内部成因——知识FFN过度依赖参数知识而复制头未能有效整合检索到的外部知识，并据此提出了基于内部机制的幻觉检测方法ReDeEP。

    

    检索增强生成（RAG）模型旨在引入外部知识，以减少由参数化（内部）知识不足所导致的幻觉。然而，即使检索到的内容准确且相关，RAG模型仍可能生成与检索信息相冲突的输出，从而产生幻觉。检测此类幻觉需要厘清大语言模型（LLM）如何利用外部知识和参数化知识。当前的检测方法通常只关注其中一种机制，或者未能解耦两者相互交织的影响，导致难以实现准确检测。在本文中，我们研究了RAG场景中幻觉背后的内部机制。我们发现，当LLM中的知识前馈网络（Knowledge FFNs）在残差流中过度强调参数化知识，而复制头（Copying Heads）未能有效保留或整合来自检索内容的外部知识时，就会产生幻觉……

    arXiv:2410.11414v3 Announce Type: replace  Abstract: Retrieval-Augmented Generation (RAG) models are designed to incorporate external knowledge, reducing hallucinations caused by insufficient parametric (internal) knowledge. However, even with accurate and relevant retrieved content, RAG models can still produce hallucinations by generating outputs that conflict with the retrieved information. Detecting such hallucinations requires disentangling how Large Language Models (LLMs) utilize external and parametric knowledge. Current detection methods often focus on one of these mechanisms or without decoupling their intertwined effects, making accurate detection difficult. In this paper, we investigate the internal mechanisms behind hallucinations in RAG scenarios. We discover hallucinations occur when the Knowledge FFNs in LLMs overemphasize parametric knowledge in the residual stream, while Copying Heads fail to effectively retain or integrate external knowledge from retrieved content. Ba
    
[^192]: OTCE：混合状态空间模型与注意力机制结合跨领域专家混合构建观察者-思考者-构想者-表达者架构

    OTCE: Hybrid SSM and Attention with Cross Domain Mixture of Experts to construct Observer-Thinker-Conceiver-Expresser

    [https://arxiv.org/abs/2406.16495](https://arxiv.org/abs/2406.16495)

    该论文提出OTCE仿生架构，通过位置信息注入方法连接Mamba的选择性状态空间与二次自注意力机制，并融合跨领域共享的混合专家，使小规模模型在语言建模任务中即可媲美中等规模开源语言模型。

    

    最近的研究表明，将具有选择性状态空间的Mamba与具有二次自注意力机制的Transformer架构相结合，在语言建模任务中的表现优于单独使用Mamba或Transformer架构。二次自注意力机制有效缓解了选择性状态空间在处理序列中任意元素长期依赖方面的不足。我们提出了一种位置信息注入方法，将选择性状态空间模型与二次注意力机制连接起来，并将这两种架构与具有跨领域共享特性的混合专家相结合，从而兼得两者的优势。我们以一种更具仿生思想设计了一种新架构：观察者-思考者-构想者-表达者（OTCE），该架构在语言建模任务中能够以小规模与知名的中等规模开源语言模型相竞争。

    arXiv:2406.16495v4 Announce Type: replace-cross  Abstract: Recent research has shown that combining Mamba with Transformer architecture, which has selective state space and quadratic self-attention mechanism, outperforms using Mamba or Transformer architecture alone in language modeling tasks. The quadratic self-attention mechanism effectively alleviates the shortcomings of selective state space in handling long-term dependencies of any element in the sequence. We propose a position information injection method that connects the selective state space model with the quadratic attention, and integrates these two architectures with hybrid experts with cross-sharing domains, so that we can enjoy the advantages of both. We design a new architecture with a more biomimetic idea: Observer-Thinker-Conceiver-Expresser (OTCE), which can compete with well-known medium-scale open-source language models on a small scale in language modeling tasks.
    
[^193]: 大型语言模型的高效提示方法：一项调查

    Efficient Prompting Methods for Large Language Models: A Survey

    [https://arxiv.org/abs/2404.01077](https://arxiv.org/abs/2404.01077)

    提示已成为大型语言模型适应特定自然语言处理任务的主流范式，而高效提示方法在压缩提示和自动提示优化方面取得显著进展。

    

    提示已成为调整大型语言模型（LLMs）以适应特定自然语言处理任务的主流范式。尽管这种方法为LLMs的上下文学习打开了大门，但引入了额外的计算负担，即模型推理的计算负担和手动设计提示的人力劳动，特别是在使用冗长和复杂的提示来引导和控制LLMs的行为时。因此，LLM领域见证了高效提示方法的显著激增。在本文中，我们对这些方法进行了全面的概述。在较高的层面上，高效提示方法可以广泛分类为两种方式：具有高效计算的提示和具有高效设计的提示。前者涉及各种压缩提示的方法，后者采用自动提示优化技术。我们介绍了提示的基本概念，回顾了高效提示的进展，并突出显示出

    arXiv:2404.01077v1 Announce Type: new  Abstract: Prompting has become a mainstream paradigm for adapting large language models (LLMs) to specific natural language processing tasks. While this approach opens the door to in-context learning of LLMs, it brings the additional computational burden of model inference and human effort of manual-designed prompts, particularly when using lengthy and complex prompts to guide and control the behavior of LLMs. As a result, the LLM field has seen a remarkable surge in efficient prompting methods. In this paper, we present a comprehensive overview of these methods. At a high level, efficient prompting methods can broadly be categorized into two approaches: prompting with efficient computation and prompting with efficient design. The former involves various ways of compressing prompts, and the latter employs techniques for automatic prompt optimization. We present the basic concepts of prompting, review the advances for efficient prompting, and highl
    

