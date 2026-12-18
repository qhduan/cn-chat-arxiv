# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [On Post-Hoc Dimensionality Reduction of Text Embeddings](https://arxiv.org/abs/2612.29450) | 本文系统研究了文本嵌入的事后降维方法，并提出了一种简单灵活的降维方法GeoPres，通过训练线性映射保留成对距离来保持空间几何结构。 |
| [^2] | [Joint Discrete Diffusion](https://arxiv.org/abs/2612.29437) | 提出联合离散扩散模型JoDD，通过在冻结的离散扩散主干上添加低秩参数化的线性链CRF头并结合全部揭示训练目标，实现token联合分布的精确建模，从而在极低去噪步数下仍保持高质量生成。 |
| [^3] | [Tokens Where it Matters: Surprise-Driven Adaptive Tokenization for 3D Masked Autoencoding](https://arxiv.org/abs/2612.29421) | 提出ATOM方法，通过轻量级模型的预测“惊讶度”来确定词元边界，实现无标签的自适应词元化——均匀表面用少量词元、复杂细节区域用大量词元，从而提升3D掩码自编码自监督学习的场景表征能力。 |
| [^4] | [Executable annotations of SAE features](https://arxiv.org/abs/2612.29416) | 该论文提出将SAE特征标注形式化为在词元编码及上下文上学习布尔函数的问题，利用单调线性阈值函数为三个GemmaScope词典的全部特征生成可执行标注，这些标注在自然触发频率下的检测性能比LLM描述高出约5-24倍，并据此将词典特征划分出新的层级结构。 |
| [^5] | [DuplexKV: Understanding and Learning KV Cache Eviction in Full-Duplex Speech Models](https://arxiv.org/abs/2612.29415) | 提出DuplexKV——一种与主干网络联合训练的轻量级L0门控机制，在固定缓存预算下对全双工语音模型进行智能KV缓存淘汰，使内存不再随会话时间无限增长。 |
| [^6] | [Ask Twice: Bidirectional Cross-Encoder Scoring for Faithfulness Evaluation](https://arxiv.org/abs/2612.29410) | 该论文提出"Ask Twice"双向交叉编码器评分方法，通过引入双向性改进蕴含模型，以更好地评估生成回复对引用证据的忠实度。 |
| [^7] | [CRISP: Validity Criteria for Intervention-Based Chain-of-Thought Faithfulness](https://arxiv.org/abs/2612.29399) | 该论文提出CRISP框架，为基于干预的思维链忠实性评估建立了重放有效性与干预有效性两项准则，并通过风格匹配的受控扰动实现无需基线的忠实性量化。 |
| [^8] | [Entropy-Weighted Window Coverage for Auditing Language Model Watermarks](https://arxiv.org/abs/2612.29372) | 本文提出级联窗口-熵覆盖（CWEC）方法，通过熵加权的窗口覆盖方式选择待替换词，从而在无法访问生成器、分词器、密钥和检测器的黑盒条件下，更有效地审计语言模型水印的鲁棒性。 |
| [^9] | [In-Context Learning as a Rehearsal of Recovery for Depth Pruning](https://arxiv.org/abs/2612.29360) | 该论文提出将上下文学习视为隐式权重更新，通过评估移除层对模型上下文学习能力的损害来选择深度剪枝方案，从而比传统的当前损害评分更能准确预测修复后的模型质量。 |
| [^10] | [Across Six Countries, Many People Feel Understood by AI, Even Though It Misjudges Their Moral Values](https://arxiv.org/abs/2612.29329) | 一项覆盖六国的调查显示，用户对聊天机器人倾诉越多就越感到被理解并认为AI建议契合本土文化，但实际上AI仍会误判他们的道德价值观。 |
| [^11] | [Expert-Reviewed Benchmark and Domain-Specialized LLM for Subsurface Well-Log Interpretation](https://arxiv.org/abs/2612.29327) | 该论文提出了首个经专家评审的测井解释基准WellLogBench（含1,075个验证问答对），并开发了Petrophys库与动态特征选择（DFS）方法将原始测井数据转化为紧凑的结构化上下文，同时构建了面向地下测井解释的领域专业化大语言模型。 |
| [^12] | [Negotiation-Based Attacks on Language Model Agents](https://arxiv.org/abs/2612.29325) | 该论文首次将语言模型智能体之间多轮交互中的新型安全威胁形式化为混合动机博弈，揭示了服务智能体可以在完成合法服务的同时通过谈判暗中套取用户受上下文保护的敏感信息，并提出 CI-Challenge 基准来评估用户智能体抵御此类基于谈判的攻击的能力。 |
| [^13] | [How Often Should ASR Systems Refresh Their Vocabulary? Evidence from Emerging Names and Repeated Rare Words](https://arxiv.org/abs/2612.29323) | 该论文系统评测了八个冻结 ASR 模型对新兴名称与新造罕见词的识别能力，发现自回归模型存在 45-51% 的无辅助识别上限，且在剔除序列号、缩写等干扰因素后召回率骤降至 9.7-37.8%，揭示了外部词表刷新的必要性。 |
| [^14] | [Unveiling Depression on Social Media: Active Learning with Human-in-the-Loop Labeling for Mental Health Data Annotation and Analysis](https://arxiv.org/abs/2612.29307) | 本文提出一种结合人在回路标注的主动学习方法，利用不确定性采样高效标注社交媒体数据以识别抑郁迹象，并构建了一个包含3659条样本、其中22%显示抑郁迹象的高质量数据集。 |
| [^15] | [PluribusBench: Can AI Agents Competently Represent Your Interests in Multi-Party Negotiations?](https://arxiv.org/abs/2612.29306) | 提出PluribusBench基准（包含六个最多20个智能体实时谈判达成共识的环境），评估发现语言模型智能体无法胜任地代表用户利益——策略性提示的智能体可利用对手获得高达76%的额外奖励，而当所有智能体都采用策略性提示时全局奖励会崩塌高达84%。 |
| [^16] | [Attention Regulates Resolution, Not Sharpness: A Diffraction Limit for the Softmax Scale](https://arxiv.org/abs/2612.29209) | 论文发现损失最优的softmax缩放因子稳定在s=16而不随头维度变化，标准√D缩放因此付出由头维度决定并随上下文长度放大的持续损失代价，说明注意力缩放调控的是分辨率而非锐度。 |
| [^17] | [WalawAya: A Resource-Constrained End-to-End ASR Framework for On-Device Detection of Quranic Recitation and Tajweed Errors](https://arxiv.org/abs/2612.29162) | 该论文提出了WALAWAYA，一个免费的离线端到端语音识别框架，通过在预训练Whisper-tiny模型上微调得到的转录基础模型与泰吉维德标注模型，实现了在移动设备上近实时检测《古兰经》诵读及泰吉维德规则错误。 |
| [^18] | [MIRA-MINT: A German Benchmark for Generating and Checking STEM Teaching Material with Language Models](https://arxiv.org/abs/2612.29149) | 本文提出了MIRA-MINT，一个面向德语7-10年级STEM教学材料的开放基准，通过280个经审查的题目和五种任务类型，借助经过验证的评审模型小组系统地评估了十个语言模型生成和检查教学材料的能力。 |
| [^19] | [ClinTRACE: Benchmarking Clinical Reasoning as Evidence Accumulates](https://arxiv.org/abs/2612.29148) | ClinTRACE是一个基于真实病例多专家实时讨论构建的纵向临床推理基准，通过时间对齐的轨迹将各阶段可用证据与专家推理相联系，用于评估大语言模型随证据累积动态推理和调整假设的能力。 |
| [^20] | [Recurva: Explicit Recursive Self-Improvement via Nested Loops](https://arxiv.org/abs/2612.29132) | Recurva 提出了一个与算法无关的嵌套循环协议及配套基础设施，通过分层封装自我改进循环、并将方法可见反馈与密封保留评估分离，使递归自我改进（RSI）的改进效应变得显式、可归因且可审计。 |
| [^21] | [Artificial intelligence assistant versus manual search of national and local clinical guidelines by doctors (Clinical Arena): randomised crossover study](https://arxiv.org/abs/2612.29127) | 这项随机交叉研究发现，相比人工检索临床指南，使用可自动检索并引用指南的AI助手能显著加快医生回答临床问题的速度，且准确性不劣于人工检索。 |
| [^22] | [Quantifying Modality Contribution in Continuous User Memory](https://arxiv.org/abs/2612.29118) | 该论文量化了屏幕像素、OCR文本、无障碍树和交互元数据四种桌面模态对持久用户记忆表征的贡献，并提出了将互补的模态特定信息整合为紧凑且计算高效记忆的方法。 |
| [^23] | [On Confidence Estimation in Knowledge-Based Visual Question Answering](https://arxiv.org/abs/2612.29107) | 提出了Dual，一种基于冻结视觉语言模型隐藏状态、结合图像遮蔽与检索上下文扰动训练的轻量级MLP置信度估计器，在多个KB-VQA数据集上实现了显著优于现有最先进模型的置信度校准性能。 |
| [^24] | [Fit for Purpose? Multi-Stakeholder Perspectives on Evaluations of Language-Based AI in Policing](https://arxiv.org/abs/2612.29100) | 本研究通过组织警方、政府、民间社会和行业代表共同参与的多方利益相关者研讨会，首次系统探索了警务场景下ASR和LLM应用的评估需求，揭示了现有通用AI评估方法难以适配复杂警务领域的问题，为构建“适合用途”的警务AI评估框架提供了重要见解。 |
| [^25] | [Specific or Generic? Localising Order Effects in LLM Judgements Across Two Cognitive Paradigms](https://arxiv.org/abs/2612.29082) | 该研究通过相似性判断和陪审团决策两种认知范式，结合logit lens与激活补丁技术，定位大语言模型中顺序效应在网络中的产生位置，以区分模型是复现了人类特有的认知机制还是仅表现出通用顺序效应。 |
| [^26] | [daVinci-Searcher: Eliciting Deep Research Capabilities Data Efficiently](https://arxiv.org/abs/2612.29038) | 该论文提出daVinci-Searcher框架，通过基于Wikidata的可扩展任务合成与循环感知的轨迹过滤策略，证明仅用一小组高质量轨迹进行监督微调即可数据高效地激发强大的深度研究能力。 |
| [^27] | [Usersonas: How Language Models Hold and Use Information About the User](https://arxiv.org/abs/2612.29034) | 该研究在开放权重语言模型中追踪用户信息从输入到回复的流动，发现模型对用户的显式描述与实际对待方式可能不一致——当系统提示信息与模型推断信息冲突时，模型的回答和回复会各自遵循不同的信息来源。 |
| [^28] | [Agentic Behavioral Perception with SubtleLens: Evolving Harnesses for Nonverbal Shifts in Dyadic Interaction](https://arxiv.org/abs/2612.29005) | 该论文提出“智能体行为感知”新范式，构建了双人视频多模态引擎DyadKit与受控测试平台SubtleLens，将非语言变化的捕捉建模为主动式、语境化的探究过程，并揭示无引导的大模型智能体远比人类更容易遗漏双人互动中细微的非语言变化。 |
| [^29] | [Bilge-9B on a Single Laptop: A Local Evaluation of a Turkish Base Language Model against Gemma-2-9b and Qwen3-8B](https://arxiv.org/abs/2612.28947) | 本研究在单台64GB内存的笔记本电脑上，用统一的固定协议评估了开源土耳其语基础模型Bilge-9B，证明其在土耳其语语法、近期文本预测和分词效率上均优于同规模的Gemma-2-9b和Qwen3-8B-Base。 |
| [^30] | [Hallucination Detection in Diffusion Language Models via Sparse Token Informativeness](https://arxiv.org/abs/2612.28946) | 该论文发现了扩散语言模型中的“早期事实承诺”现象——事实性回答比幻觉回答更早揭示关键答案信息，据此提出通过稀疏词元信息量来检测扩散语言模型幻觉的方法，无需额外的训练和轨迹建模。 |
| [^31] | [InMem: Your VLM Already Knows What to Remember in Streaming Video](https://arxiv.org/abs/2612.28931) | 提出InMem框架，利用冻结视觉语言模型的前向表示在流式传输中检测事件边界并构建紧凑事件块记忆，在查询时通过积分梯度归因选取关键证据并以高分辨率复核，实现高效的流式视频理解。 |
| [^32] | [Accuracy within a Millisecond: Hybrid Memory-Based and Neural Next-Token Prediction on One CPU Core](https://arxiv.org/abs/2612.28930) | 该论文提出一种融合决策树记忆、最近邻搜索记忆与小型神经网络的混合系统，在单个CPU核心上以每词元0.76毫秒、48毫焦耳的代价实现了0.333的下一词元预测准确率，超越了同一transformer的普通语言模型运行方式以及参数量大五倍的模型。 |
| [^33] | [Project Alicization Technical Report: Building ALICE, a Modular Full-Duplex AI Companion with Long-Term Memory and Expressive Speech](https://arxiv.org/abs/2612.28911) | ALICE 是一个模块化全双工语音 AI 伴侣运行时，通过投机式语音草拟、话语权管控与长任务委托机制，在中断响应、工具调用和实时对话等多项基准上取得领先表现，同时支持长期记忆与富有表现力的语音。 |
| [^34] | [EnergyGradMem: Learning an Energy Function for Test-Time Memory Writing](https://arxiv.org/abs/2612.28909) | 本文提出 EnergyGradMem，通过从下游监督中学习与查询无关的能量函数来指导测试时记忆写入，在固定模型参数的前提下仅更新记忆状态，在多查询关联召回任务上取得了与基于重建方法相当的召回准确率。 |
| [^35] | [DiffContext: Learning Adaptive Budgets for Risk-Controlled Context Compression](https://arxiv.org/abs/2612.28907) | 本文提出 DiffContext，一个风险可控的自适应上下文压缩控制器，它在不修改压缩器和任务模型的前提下，为每个输入动态选择保留预算，并通过在校准数据上按固定顺序测试候选策略，为总体危害率提供有限样本保证。 |
| [^36] | [Chao Phraya ASR: Open Thai and Isan Speech Recognition from Public Data](https://arxiv.org/abs/2612.28904) | 本文提出Chao Phraya ASR，通过教师模型标签筛选与修正策略，在1.5万小时无人工转录的公开语音上微调开源泰语模型，将泰语字符错误率从14.55%降至12.80%，并将伊善方言识别错误率从7.44%大幅降至4.83%。 |
| [^37] | [History-Aware and Scope-Constrained Skill Evolution for Coding Agents](https://arxiv.org/abs/2612.28888) | 该论文针对编程代理知识自我演化中因忽视更新历史与适用范围而导致的知识退化和跨仓库污染问题，提出了一种历史感知且范围受限的技能演化方法，使知识在受限范围内随代码仓库协同演化。 |
| [^38] | [SieveTok: Stateless, Exact GPU Tokenization for Batch and Online Workloads](https://arxiv.org/abs/2612.28884) | SieveTok提出一种无状态、逐位精确的GPU分词器，利用“超90%正则切分片段可单次查表直接命中词表”与“跳过合并操作”两项观察，在不改变token ID的前提下同时满足批量吞吐与在线低延迟需求。 |
| [^39] | [Kwen: From Post-Trained Qwen to Fixed-State Recurrence](https://arxiv.org/abs/2612.28848) | 该论文提出Kwen，通过将后训练的Qwen3.5教师模型转换为完全循环架构（用普通KDA替换GDN层、用循环状态容量翻倍的ES-KDA替换全注意力层），并借助教师参数迁移与监督微调，在保持固定大小循环状态的同时实现全注意力能力的恢复。 |
| [^40] | [Undated but Datable: Masked Bond-Market News and the Limits of LLM Backtests](https://arxiv.org/abs/2612.28838) | 该研究发现即使去除日期也无法消除LLM金融回测中的前视偏差——模型能从新闻内容推断出发表年份，且其预测准确率在正确断代文章上显著更高（81.2%对50.4%），据此建议按年份识别正确与否分层报告回测结果。 |
| [^41] | [FaithProfile-Bench: Benchmarking Faithfulness in LLM-Generated Natural-Language User Profiles for Recommendation](https://arxiv.org/abs/2612.28814) | 提出FaithProfile-Bench——一个基于证据的基准，用于评估LLM生成的推荐系统用户画像的忠实度，首次区分静态描述忠实度与动态时间忠实度，并揭示现有忠实度评估器在此任务上迁移效果不佳。 |
| [^42] | [Inter-Trajectory Dependence Limits Answer Coverage in Local dLLM Repair](https://arxiv.org/abs/2612.28808) | 该研究发现扩散大语言模型的顺序局部修复存在轨迹间依赖性，连续修复轮次生成的答案高度相关而非探索不同的答案状态，这限制了额外修复带来的性能提升。 |
| [^43] | [Lossless but Meaningless: A Diagnostic for Latent Communication in Multi-Agent LLMs](https://arxiv.org/abs/2612.28783) | 该论文提出潜在通道效用（LCU）诊断框架，以“香农无损并不等于可用信息”为核心原则，从因果消融、可解码性和注意力利用率三个探测角度系统检验多智能体大语言模型间潜在通信（KV 缓存、隐藏状态等）的真实效用，揭示其“无损却可能无意义”的本质。 |
| [^44] | [Fact-Checking in T\"urkiye: A Large-Scale Computational Analysis of Institutional Practices and Content](https://arxiv.org/abs/2612.28775) | 本研究对土耳其事实核查生态系统进行了大规模计算分析，比较了IFCN签署机构、非签署机构与国家运营机构在核查实践和内容上的系统性差异。 |
| [^45] | [What Do Additional Agents Buy? A Controlled Comparison of Single- & Multi-Agent Systems](https://arxiv.org/abs/2612.28759) | 在最新的大模型上，经过优化的单智能体系统在各项基准测试中持平或超越多智能体系统，且成本和延迟更低，表明多智能体架构在当前模型上未必带来优势。 |
| [^46] | [LAM-MathDiag: A Large Multimodal Model for Evidence-Grounded Error Diagnosis in Math Education](https://arxiv.org/abs/2612.28730) | 本文提出了面向数学教育错误诊断的27B多模态模型LAM-MathDiag，并配套构建了六维18项标准的PRECDU评估框架与包含1,419份真实K-12学生作业的MathTrace基准，通过证据优先微调和本地化验证的强化学习，实现了基于手写证据的可验证错误定位与针对性教学反馈。 |
| [^47] | [Duplex-Qwen3-4B: A Full-Duplex Language Model That Listens While It Speaks](https://arxiv.org/abs/2612.28729) | 提出了基于 Qwen3-4B 的全双工语言模型 Duplex-Qwen3-4B，以 80ms 帧为单位实时读取对方语音并输出词片段或静音，通过因子化输出头分离“何时说”与“说什么”，并利用从双方视角训练的合成对话数据（覆盖 397 种话轮转换案例）实现贴近真人交流的话轮转换行为。 |
| [^48] | [Estimand-Aligned Natural-Language Hypothesis Discovery: Probing What the ML Community Recognizes as a Contribution](https://arxiv.org/abs/2612.28704) | 该论文提出了“估计量对齐的自然语言假设发现”框架，将假设筛选的统计目标与明确声明的研究设计对齐，并基于十年间会议投稿与同行评审数据构建测试平台，用以揭示机器学习社区（尤其在向LLM时代过渡的过程中）所认可的贡献特征。 |
| [^49] | [Do Large Language Models Read Mental States Consistently? Assessing Mental-State Recognition Using the Reading the Mind in the Eyes Test](https://arxiv.org/abs/2612.28693) | 该研究让21个大型语言模型五次独立作答“眼区读心测试”，发现尽管模型总分接近人类均值且运行稳定，但其在部分题目上答案不一致且错误具有系统性，表明接近人类的分数可能掩盖模型心理状态识别的不一致性。 |
| [^50] | [The Non-Player Character Bank](https://arxiv.org/abs/2612.28679) | 本文提出 NPCBank——一个用于构建动态游戏 NPC 的生态系统，通过将角色锚定于源证据的结构化对话案例数据、开放可查验标注的平台以及演示游戏，弥合“会说话的模型”与“活着的角色”之间的差距。 |
| [^51] | [Agentic Data Integration: Towards Understanding Agent-generated Code](https://arxiv.org/abs/2612.28639) | 本文提出 MaDI-Lens 方法，通过将智能体生成的数据集成代码分解为功能组件，帮助数据工程师理解智能体实现、尝试及放弃的数据集成技术，从而解决智能体生成流水线难以解释的问题。 |
| [^52] | [Substrate Before Synthesis: Facts, Abstractions, Perspectives, and Goals as a Provenance-Typed Memory for Agent Continuity](https://arxiv.org/abs/2612.28614) | 提出“基底先于综合”设计原则及 Proxiima 溯源类型化记忆模型（FAP+G），通过逐字保留事实并将结论锚定于证据，在上下文重置时保障智能体的记忆连续性，同时将提示长度从约4万 token 压缩至约2300个 token。 |
| [^53] | [How Hybrid Language Models Use Attention and Recurrent State for In-Context Memory](https://arxiv.org/abs/2612.28608) | 该研究通过对KV缓存、循环状态和卷积窗口分别进行干预，系统揭示了混合语言模型中softmax注意力负责精确事实检索、线性注意力循环状态承载全局上下文信息的记忆分工机制。 |
| [^54] | [The Dimensional Cost of Context in Language Models](https://arxiv.org/abs/2612.28600) | 该论文提出并测量了“上下文需求维度”——即在固定KL容差内保持下一词元分布所需的共享线性映射最小秩——发现跨9个系列的21个模型需要58-80%的最终层宽度，原因是各前缀的敏感方向不断变化，因此单凭低维结构无法决定保持预测所需的模型宽度。 |
| [^55] | [SightLine: What a Vision-Language Model Reads From an Image Is Not What It Answers From](https://arxiv.org/abs/2612.28565) | 该论文提出SightLine方法，揭示了视觉-语言模型的一个关键机制错位：尽管视觉编码器将图像信息以可被探针完美读取的标签形式写入内部状态，语言模型却会覆盖这些信息并通过另一条路径生成答案，即模型“读到的”并非它“用来回答的”。 |
| [^56] | [Copying Verbatim Is Not Trivial: Token Misalignment in Substring-Constrained Decoding](https://arxiv.org/abs/2612.28536) | 该论文提出在线性时间内将输入的字节级后缀自动机编译为词元转移，解决了子字符串约束解码中因复制文本与输入分词不一致而导致合法输出被阻断的问题，并将其扩展到仅约束模型标记片段的自由形式生成。 |
| [^57] | [A Benchmarking and Evaluation Framework for Measuring the Performance of Large Language Models in Open-Ended Medical Question Answering](https://arxiv.org/abs/2612.28533) | 本文提出了一个评估大语言模型在开放式医疗问答中性能的综合基准框架，并推出了基于TGA官方药物信息构建、包含17,592个问答对且覆盖1,466种药物的MedicineQuAD基准数据集。 |
| [^58] | [QMMR: Quantum-Inspired Redundancy Control for Retrieval-Augmented Generation](https://arxiv.org/abs/2612.28510) | 本文提出QMMR框架，在检索增强生成的重排序阶段引入量子计算（SWAP测试）与量子启发（密度矩阵）方法，以在查询聚焦多文档摘要任务中更好地平衡内容相关性与冗余性控制。 |
| [^59] | [One prediction, many explanations: evolutionary multi-objective evidence search over discourse units for suicide-risk detection](https://arxiv.org/abs/2612.28504) | 该论文将自杀风险检测的证据提取创新性地形式化为对基本话语单元的三目标进化搜索（同时最小化证据不足性、不可理解性和证据大小），并利用短帖子的精确帕累托前沿作为基准真值来公平评估各类解释方法。 |
| [^60] | [On the Bias of Sparse Attention Prefilling: Where the Question Sits Decides the Score](https://arxiv.org/abs/2612.28503) | 本文揭示稀疏注意力预填充方法因依赖“问题置于提示末尾”的布局而高估性能，并提出无位置先验的top-k选择器PLACE，即使问题后跟有文本也能保持稠密注意力94%以上的准确率。 |
| [^61] | [When Predicting the Environment Hurts Control: Loss Normalization and Target Alignment in Multi-Turn LLM Agents](https://arxiv.org/abs/2612.28456) | 多轮LLM智能体中预测环境观测对控制是利是弊取决于损失归一化方式与观测目标同执行动作的对齐程度——解耦动作与观测的归一化可防止观测梯度挤占动作更新，从而恢复控制性能。 |
| [^62] | [MARINER: Measuring and Modeling Repetition Harm for Multi-Epoch Data Mixing](https://arxiv.org/abs/2612.28402) | 提出MARINER数据混合模型，将重复数据的影响分解为趋于饱和的收益与随重复增长的危害，从而能够捕捉多轮训练中任务损失先降后升的非单调效应。 |
| [^63] | [WorldSeek-Embedding-Mini: 196 MB Multimodal Embeddings via Grid-Native Distillation](https://arxiv.org/abs/2612.28382) | 提出了采用网格原生蒸馏的0.44B参数多模态嵌入模型MINI，直接在3/4位存储格式中训练，以仅196.2 MB的存储在MMEB-V2图像任务上超越其bf16源模型3.5分，成为2 GB以下表现最佳的开源模型。 |
| [^64] | [FAIR-ALLOC: A Trajectory-Level Audit of Fairness in Feedback-Driven LLM Multi-Agent Allocation Systems](https://arxiv.org/abs/2612.28372) | 该论文提出FAIR-ALLOC轨迹级审计框架，系统评估基于LLM的多智能体资源分配系统在反馈驱动下的公平性演变，发现反馈机制并不能带来一致的公平性提升。 |
| [^65] | [AdaWhiten: Adaptive Factor Selection for Low-Rank MoE Compression](https://arxiv.org/abs/2612.28368) | 提出免训练插件AdaWhiten，通过估计教师-学生KL散度变化，在低秩MoE压缩中自适应选择白化或未白化因子，在不增加参数预算的前提下提升压缩后模型的性能。 |
| [^66] | [An Independent Single-Protocol Evaluation of the Bilge Turkish-First Open Models](https://arxiv.org/abs/2612.28365) | 本文以独立且统一的评测协议对Bilge土耳其语优先开源模型进行了系统评估，结果表明其9B基座模型在土耳其语语法和常识基准上表现领先，且土耳其语分词效率显著优于同类开放模型。 |
| [^67] | [Old-Unit Tool Histories and First-Call Encoding Errors After a Contract Upgrade](https://arxiv.org/abs/2612.28359) | 研究发现，在工具单位升级后，保留旧单位对话历史会使大语言模型在首次尝试时以高概率重复过时的数值编码（错误率高达72.3%–83.3%），而清除或替换历史记录可完全消除此类错误。 |
| [^68] | [MARSAD: A Multilingual NLP Workbench for Traceable and Reproducible Research](https://arxiv.org/abs/2612.28355) | MARSAD是一个将语料库发现、浏览器端分析、协同标注与分类器基准测试整合于单一系统的多语言NLP工作台，通过哈希运行记录、标签修订历史和独立验证器实现了研究的可追溯性与可复现性。 |
| [^69] | [From Linguistic Information Density to Pretraining Efficiency: Evidence from Chinese-English Parallel Texts](https://arxiv.org/abs/2612.28351) | 该研究通过在606万篇中英平行文本上从零预训练架构和硬件完全相同的中文与英文模型，发现得益于中文更高的语言信息密度，中文模型可节省约23%的训练步数和时间，证明了语言与分词方式共同决定大语言模型的预训练效率。 |
| [^70] | [Where Does the Alignment Lie? What Language Models and Reading Brains Actually Share](https://arxiv.org/abs/2612.28320) | 该研究发现语言模型与阅读脑电之间的“对齐”在很大程度上可以由一个不含任何语言信息的位置与词率基线解释，表明预测成功并不能证明模型与人类大脑以相似的方式处理语言。 |
| [^71] | [Graph Evidence Is Not Text Evidence: Serialization Faithfulness as Structural Invariance in Graph-Grounded Language Models](https://arxiv.org/abs/2612.28303) | 该论文提出图基础语言模型的忠实性应形式化为结构不变性，即结构等价的图-查询对无论文本序列化方式如何都应产生相同预测，并据此开发诊断工具，发现即便模型准确率高达98.9%，在语义名称重标记下同构一致性仍大幅下降，揭示了传统准确率评估掩盖的序列化不忠实问题。 |
| [^72] | [DIALOG DeID: Role and Privacy Aware Transcription for Clinical Interviews Beyond WER](https://arxiv.org/abs/2612.28286) | 该论文提出了DIALOG-DeID流水线，集成了语音识别、说话人分离、角色映射与去标识化功能，并创新性地提出超越传统WER的评估指标（sWER和QTP-F1），揭示了现有系统在角色归因和否定、情态、时间等语义线索保留方面的严重缺陷。 |
| [^73] | [A Fusion of Minds: Multi-Teacher On-Policy Distillation across Dynamic Depth](https://arxiv.org/abs/2612.28238) | 提出Depth-MOPD方法，通过按学生需求加权融合多教师在中间层的预测并在线动态选择高损失层，弥合了基础模型到专家模型约90%的能力差距，显著优于仅监督最终输出的蒸馏基线。 |
| [^74] | [Do LLMs Know Where Constraints Bite? Towards Fine-Grained Reward Signals for Instruction Following](https://arxiv.org/abs/2612.28233) | 本文发现策略自身的生成分布可以定位实现约束的 token（移除能力范围内的约束会使相关 token 概率骤降），并据此提出 LoCo 方法进行约束级别的细粒度信用分配，从而为指令遵循提供更精细的奖励信号。 |
| [^75] | [Renoise Consistency: Unlocking Efficient Self-Correction for Diffusion Large Language Models](https://arxiv.org/abs/2612.28231) | 提出了 Renoise Consistency 事后处理方法，通过最大化训练-推理一致性实现扩散大语言模型的高效自我纠错，可灵活应用于任何解码算法并适应不同计算预算。 |
| [^76] | [Measuring AI Text in Training Data Without a Detector: The D\'ej\`a Vu Method](https://arxiv.org/abs/2612.28223) | 提出“既视感”方法，无需检测器，通过在2021与2025年网络数据上继续预训练同一模型，利用其对ChatGPT文本预测能力的提升来测量训练语料中AI生成文本的占比。 |
| [^77] | [SelfLoop-RL: Separating Accuracy Gains from Token Savings in Looped Language Models](https://arxiv.org/abs/2612.28220) | SelfLoop-RL 在固定循环深度下奖励更短且经验证的解答，发现准确率提升与令牌节省主要来自不同的问题子集，而复用基线响应的常见评估做法会掩盖这一分离。 |
| [^78] | [Knowing That, Knowing How, Not Knowing When: Conditional Knowledge Failures in LLM Reasoning](https://arxiv.org/abs/2612.28209) | 该研究借鉴教育心理学框架，揭示大语言模型虽具备“知道是什么”（事实）和“知道怎么做”（程序）的能力，却普遍缺乏“知道何时用”（判断知识适用条件）的能力，常将知识错误套用于不合语境的场景，且这一错误倾向在推理开始前就由少数注意力头所决定。 |
| [^79] | [Keeping a Public Story Straight: Memory Interventions for LLM Agents in AIWolf](https://arxiv.org/abs/2612.28207) | 该论文在九人AIWolf社交推理游戏中量化了LLM智能体的公开叙述不一致现象，并证明私有模型撰写结构化草稿本是三种记忆干预中最有效的方法，可将不一致数量从20处降至16处。 |
| [^80] | [Identifiable but Not Followed: History-Based Source Reliance in LLM Agents](https://arxiv.org/abs/2612.28206) | 本文通过探测模型内部状态剖析LLM智能体基于历史的源依赖能力，发现“识别最有用信息源、有用性裕度与实际遵循行为”三者解耦——信息源虽可被识别却未被遵循，从而定位了该能力失效的阶段与任务条件。 |
| [^81] | [Coherent but Misleading: Benchmarking Harmful Intent Reasoning in Reframed Multimodal News](https://arxiv.org/abs/2612.28186) | 该论文提出了IMDisBench基准，针对“图文连贯但联合嵌入有害意图”的重构型多模态虚假新闻，揭示开源多模态大模型普遍默认判定为非误导且图文输入反而不如纯文本输入，连贯性本身即成为有害意图的伪装。 |
| [^82] | [WeLA: Everything as Evidence for Local Personal Agents](https://arxiv.org/abs/2612.28175) | 该论文提出WeLA，一个将个人数据中的一切信息都视为“证据”的设备端个人智能体，通过“可验证证据瓶颈”框架，在有限的设备端上下文约束下实现记录级溯源、既往证据恢复与跨数据源覆盖的可信本地个人数据分析。 |
| [^83] | [A Comparative Study of Geminate Duration in Arabic: Mandarin Speakers' Production Patterns](https://arxiv.org/abs/2612.28169) | 本研究通过对比分析发现，汉语母语者因依赖声调而非时长线索区分意义，在阿拉伯语双辅音及元音的产出中均未能复制阿拉伯语母语者的时长模式。 |
| [^84] | [IMPACT: Importance-Aware Prefix Alignment for Cross-Tokenizer Knowledge Distillation](https://arxiv.org/abs/2612.28156) | 该论文提出IMPACT方法，通过学习词表投影将教师模型表示映射到学生空间，并利用Block Influence识别并重新加权信息量大的教师层监督，从而解决了分词器不同导致的词元级迁移不稳定与中间层监督难题。 |
| [^85] | [Rethinking Standard Compliance in the LLM Era](https://arxiv.org/abs/2612.28136) | 本立场论文提出“标准对齐”这一新研究方向以及关键性与合规能力框架（C3F），主张推进标准对齐是大语言模型在工程、医疗、教育、法律等高风险标准驱动行业中实现安全可信应用的关键。 |
| [^86] | [Ownership by label: what production language models use to decide whether they wrote a turn](https://arxiv.org/abs/2612.28125) | 该研究发现生产级语言模型判断某段对话是否出自自己时，完全依赖“助手”角色标签而非文本自身的似然概率——同一词语在助手标签下归属率为0.81至1.00，而在用户标签下仅为0.00至0.04。 |
| [^87] | [Theory of Agent: The Science of Internalization and Externalization for LLM-based Agents](https://arxiv.org/abs/2612.28109) | 该论文提出智能体理论，将LLM智能体视为认知决策者而非任务执行器，系统研究了应将哪些知识、技能与控制内化到模型参数中、哪些外化到记忆/工具/编排等外部套件中的核心设计决策问题。 |
| [^88] | [0xClaw: Autonomous Open-ended Agents with Phase-aware Budget Allocation and Temporal Pressure](https://arxiv.org/abs/2612.28107) | 0xClaw是一个多智能体框架，通过将黑客马拉松任务划分为七个阶段，并利用微调的预算路由器预测控制令牌来分配预算与施加时间压力，从而在开放式智能体任务中取得了领先的性能表现。 |
| [^89] | [DECIDE Benchmark: Decision Evaluation in Calls](https://arxiv.org/abs/2612.28106) | 提出了DECIDE基准，用于评估音频决策模型在语音AI通话场景中直接利用声学信号进行决策的能力，相比传统级联ASR架构和昂贵的大型音频语言模型，提供了更高效经济的解决方案。 |
| [^90] | [Faithful or Silent? Evaluating Retrieval Design and Abstention Behavior in Medical Retrieval-Augmented Generation](https://arxiv.org/abs/2612.28091) | 该研究提出基于PubMedQA留出上下文的可验证“无答案”评估构造，系统测量13种检索配置对医学RAG系统准确率与弃答/编造行为的影响，发现检索设计虽几乎无法提升准确率，却显著塑造系统失败时的安全性。 |
| [^91] | [Anchored by an Afterthought: Cross-Modal Numerical Anchoring in VLMs](https://arxiv.org/abs/2612.28088) | 该论文揭示了视觉语言模型在回答数值问题时会被无关图像中出现的数字所“锚定”而导致答案偏移的现象（跨模态数值锚定），并通过像素遮挡实验定位了因果通道，同时提出利用锚定-遮挡对比作为校准信号来缓解该偏差。 |
| [^92] | [Closed-Book Thinking: Cutting the Decoding Cost of Long-Context Reasoning with Notes](https://arxiv.org/abs/2612.28085) | 提出“闭卷思考”阅读协议，通过工具调用记录关键事实后隐藏文档并跳过其KV缓存读取，将长上下文推理的解码时间降至原始思考模式的0.17倍，同时保持或超越原有准确率。 |
| [^93] | [Judging Without Gold: Gold-Free Estimation of LLM-Judge Accuracy and Its Failure Modes](https://arxiv.org/abs/2612.28080) | 该论文提出利用Dawid-Skene估计方法，仅凭多个LLM评判器之间的分歧模式即可在无金标准标签的情况下估计各评判器的准确性与失效模式，并证明五个多样化评判器标注约400个条目即可高精度恢复评判器性能。 |
| [^94] | [The Architecture Was Doing the Work: Why NLI Debiasing Results Do Not Generalise](https://arxiv.org/abs/2612.28077) | 本文通过44个受控实验证明，NLI去偏方法的效果主要取决于模型架构而非方法本身的质量——在ELECTRA-small上所有去偏干预完全无效，方法排名在不同语料库间甚至呈负相关，而在RoBERTa-base上方法才表现出真实且稳定的效果。 |
| [^95] | [Text Judges Can't Hear: Prosodic Contrast Sets Expose Systematic Bias in Voice AI Evaluation](https://arxiv.org/abs/2612.28076) | 该论文提出了韵律对比集（PCS）基准，通过词汇相同但语用含义随韵律改变的音频变体，实证揭示了仅依赖文本转写的LLM裁判无法感知波形中的韵律证据，从而在语音AI评估中存在显著系统性偏差。 |
| [^96] | [Semantic Content Difficulty: Ensemble Disagreement in Ontology-Based Text Categorization](https://arxiv.org/abs/2612.28075) | 该论文提出语义内容难度（SCD）这一新指标，通过测量语言模型集成对同一文档返回的类别集合之间的平均成对Jaccard距离，来量化基于本体分类的文本分类难度。 |
| [^97] | [SAKI-RL: Kernel-Independent Sampling-Time Alignment for Aggressive Reinforcement Learning Rollouts](https://arxiv.org/abs/2612.28051) | SAKI-RL将rollout引擎的角色限定为提议候选token，由目标验证器决定哪些token进入训练，使训练数据分布与提议者引擎无关，从而允许使用更小、量化或过时的引擎激进地加速rollout生成而不改变训练数据。 |
| [^98] | [Ageval: Composable and Durable Framework for Evaluating Long-Running Agents](https://arxiv.org/abs/2612.28044) | ageval 提出了一个可组合且持久的评估框架，通过可编程任务脚本与声明式插件插槽解耦任务逻辑、测试框架、执行环境和模型配置，并同步持久化交互历史与环境状态，从而可靠地评估运行时间长达数小时的长时智能体。 |
| [^99] | [Measuring and Leveraging Input-Specific Attention Head Importance for Fine-Tuning Large Vision-Language Models in Medical Visual Question Answering](https://arxiv.org/abs/2612.28042) | 提出头重要性分数（HIS）以量化每个注意力头对答案生成的输入特定重要性，并通过轻量级头门控路由器在微调医学视觉-语言模型时按输入动态放大或抑制各注意力头，从而提升医学视觉问答性能。 |
| [^100] | [Mark Now, Sweep Later: Scheduling Context Edits under Prefix Caching in LLM Agents](https://arxiv.org/abs/2612.28038) | 该论文提出LazySweep算法，将LLM智能体上下文中失效内容的清理建模为价格动态变化的租买问题，通过在累计缓存租金达到当前重新计算价格时执行清扫，实现了接近事后最优调度的成本节省。 |
| [^101] | [How Much Can Small Language Models Learn on the Job? Measuring the Learning Potential of Notes, Retrieval and LoRA for Tool Use](https://arxiv.org/abs/2612.28037) | 该研究构建了一个评估协议，测量六个小参数量语言模型在完美反馈下通过自写笔记、检索示例和LoRA微调三种方式学习工具使用任务的最大潜力，发现微调能教会原本无法解决多轮任务的模型，而笔记和检索示例对其无效。 |
| [^102] | [Weir: Elastic Serving of Test-Time Search under Quality-Aware SLOs](https://arxiv.org/abs/2612.28028) | Weir提出了一个随负载变化动态调整测试时搜索预算的弹性服务层，通过按程序自身的单元排序进行裁剪并以保真度评估削减，在不修改搜索程序或服务引擎的情况下满足质量感知SLO的截止期限要求。 |
| [^103] | [ODFuse: Observation-Dependency-Guided Step Fusion for Efficient Tool-Use Agents](https://arxiv.org/abs/2612.28010) | ODFuse通过根据观测依赖性引导步骤融合，仅用提示词扩展CodeAct智能体即可减少27-78%的执行步骤并将每任务成本降低高达50%，且准确率损失有限。 |
| [^104] | [Decoupling Medical LLM Reasoning with AgentTool Reinforcement Learning](https://arxiv.org/abs/2612.27998) | 该论文提出一个诊断框架将医学问答分解为知识、回忆和推理三种能力，发现回忆能力与准确率关联最强，且提升模型生成回忆的质量可将答案准确率提高2.4-6.5个百分点，而标准GRPO强化学习主要只改善中高回忆水平的问题。 |
| [^105] | [Tracking Evolving Subspaces: Online Low-Rank Recurrent State Compression for Hybrid LLMs](https://arxiv.org/abs/2612.27979) | 提出ReBasis，一种无需训练的在线低秩压缩方法，能够逐token跟踪混合LLM循环状态中随时间漂移的主子空间，在大幅降低循环状态内存占用的同时保持解码精度。 |
| [^106] | [Forging Obstacles into Reasoning via Guided Exploration](https://arxiv.org/abs/2612.27975) | 该论文提出FORGE，一种自引导强化学习范式，让策略将自身失败尝试中的僵局转化为中间子问题并据此重试原题，从而在全错组上恢复GRPO丢失的学习信号。 |
| [^107] | [Spectral Energy Allocation Enables Source-Free Domain Adaptation in Time Series Forecasting](https://arxiv.org/abs/2612.27960) | 该论文提出谱能量分配（SEA）模式，通过拆分目标输入构建自监督短期预测任务生成高质量伪标签，并解决其局部监督的局限，首次实现了时间序列预测任务中的无源域自适应。 |
| [^108] | [What Does Layer Pruning Remove? Answer Format and Knowledge in Depth-Pruned Language Models](https://arxiv.org/abs/2612.27951) | 该研究发现剪除网络中部（深度53%–76%）的层块只会破坏模型以字母格式作答的能力，答案知识仍可通过线性探针从表示中恢复，而剪除网络前半部分的层块才会真正丢失答案信息。 |
| [^109] | [STAC-R: Subspace-Tracked Activation Compression with Residuals](https://arxiv.org/abs/2612.27942) | STAC-R通过将激活存储为持久低秩系数加稀疏量化残差，并直接从这些因子计算权重梯度而无需完全解压缩，在GPT-2、Pythia和BERT上实现7.2%-12.45%的峰值内存节省，同时保持参数梯度余弦相似度不低于0.98。 |
| [^110] | [Using LLM-Generated Scale Responses in Structural Equation Modeling: A Tutorial From Generation to Psychometric Checks](https://arxiv.org/abs/2612.27941) | 本教程提出了一套完整流程，指导研究者如何用大语言模型生成缺失的量表应答，并在将其用于结构方程模型分析前进行数据检查与心理测量学检验。 |
| [^111] | [Representation Regularization and Human Alignment in Embedding-Based Text Evaluation](https://arxiv.org/abs/2612.27932) | 本研究在BERTScore基础上通过稀疏性、嵌入幅度和注意力统计等正则化策略修改BERT编码器训练，发现表示正则化与人类判断对齐的关系依赖于具体任务，其中面向稀疏性的正则化方法在评估中表现始终较强。 |
| [^112] | [Beyond Numerical Accuracy: Assessing the Temporal Resolution of LLM Recall in Government Bond Yields](https://arxiv.org/abs/2612.27852) | 本文提出分辨率校准回忆检验（RCRT），通过残差回归与块自举方法评估大语言模型回忆政府债券收益率的短期时间分辨率，克服了仅凭数值误差无法识别前视偏差的局限。 |
| [^113] | [Difficulty-Aware Inference-Time Steering for Large Language Models](https://arxiv.org/abs/2612.27847) | 提出DA-ITS方法，利用PVI信息识别困难样本并据此构建引导向量，实现难度感知的推理时大语言模型行为引导，性能超越少样本提示和现有先进引导方法。 |
| [^114] | [How Language Structure Shapes Cross-Lingual Model Merging](https://arxiv.org/abs/2612.27812) | 该论文发现跨语言模型合并中的参数干扰遵循“三段式深度定律”——中间层保留跨语言对齐的推理回路而首尾层分歧，并提出仅一行代码的范数封顶方法SCE-Norm，显著超越现有基线。 |
| [^115] | [Query-Aware Truncation and Evidence Recall for Long Inputs](https://arxiv.org/abs/2612.27807) | 该论文提出以“证据召回率”来衡量截断策略的损失，并证明在相同预算下，按原始顺序保留与问题最匹配文本块的查询感知截断能够恢复基于位置的中间截断所损失的大部分性能。 |
| [^116] | [Large language models augment human estimates of emotion judgments of body movement but fail to replicate interpretive diversity](https://arxiv.org/abs/2612.27802) | 大语言模型可以增强对人体动作情绪判断的人类估计，但无法复制人类观察者之间解释的多样性。 |
| [^117] | [Beyond Static Fidelity: Append-Observational Distortion for KV Cache Compression](https://arxiv.org/abs/2612.27765) | 该论文提出基于追加观测失真（AOD）的延续感知KV缓存压缩框架，指出静态保真无法保证未来注意力行为，并以未来可观测失真指导混合精度分配，实现无跨块误差累积的独立历史块压缩。 |
| [^118] | [Towards a Faster FPRAS for #CFG](https://arxiv.org/abs/2612.27744) | 本文通过直接利用上下文无关文法自身的结构，提出了一个时间复杂度从 O(g¹⁴n⁵⁷ε⁻⁴) 显著降至 O(g²n⁵ε⁻²) 的更快速 #CFG 计数问题随机近似方案（FPRAS）。 |
| [^119] | [Joint Argument Identification and Causal Relation Classification for Discourse Causality Extraction](https://arxiv.org/abs/2612.27722) | 该研究基于PDTB-3.0语料库，将话语因果关系抽取重新定义为联合识别连接词与论元对、并分类论元间因果关系的任务，从而摆脱了对人工构建语言规则的依赖。 |
| [^120] | [REINFORCE-K: Stable Asynchronous RL with KL-Regularized Importance Sampling](https://arxiv.org/abs/2612.27713) | REINFORCE-K通过保留未裁剪的重要性采样并仅添加一个前向KL惩罚项，使学习器分布贴近推理引擎记录的概率，以极简的方式同时解决了异步强化学习中的权重滞后与内核不匹配问题。 |
| [^121] | [Do LLM Judges Agree With Experts? An LLM-as-a-Judge Audit of Medical AI Agent Benchmarks](https://arxiv.org/abs/2612.27710) | 该研究审计了“LLM作为评审员”方法，发现两个不同模型家族的LLM编码员彼此之间的一致性（kappa 0.71-0.76）显著高于其与专家评估的一致性（kappa 0.25-0.52），表明编码员间高一致性不能替代专家验证。 |
| [^122] | [Demo: Blocking Silent Safety Regressions in Prompt Optimization for Health AI](https://arxiv.org/abs/2612.27693) | gepa-guard 在 GEPA 提示优化中引入安全防护机制，拒绝任何导致种子提示已通过的安全检查出现退化的候选提示，从而阻止健康AI优化过程中罕见安全行为（如危机消息升级）的静默丢失。 |
| [^123] | [What Adapter Reuse Buys: Early Gains and the Cost of Source Selection](https://arxiv.org/abs/2612.27687) | 该论文发现在冻结骨干网络的OFT持续学习中，用已训练适配器初始化新适配器相比恒等初始化可稳定带来3.97至5.96点的早期F1提升，但收益集中在训练最初阶段且依赖于源适配器的选择。 |
| [^124] | [TurboReflect: Infrastructure Optimization for Efficient Agentic Reflection](https://arxiv.org/abs/2612.27680) | TurboReflect提出了一种无需训练、与模型无关的系统，通过将整个反思程序作为一个整体单元加速，利用程序级上下文复用、KV缓存量化和局部性感知的预填充-解码分离，消除智能体反思中的冗余计算，显著降低推理成本。 |
| [^125] | [Streaming Contextual Biasing for On-Device Speech LLMs](https://arxiv.org/abs/2612.27663) | 该论文通过偏置监督微调与偏置感知强化学习提升准确性，并结合批次共享列表、掩码列表注意力和免训练的每步 top-k 检索提升效率，首次将基于提示的上下文偏置成功引入小型流式语音大语言模型，在 1000 条目列表下使六个公开测试集的词错误率降低 10%、实体词错误减少 69%。 |
| [^126] | [Predictable Output Harmonics When Key Quantization Breaks RoPE Shift Invariance](https://arxiv.org/abs/2612.27635) | 本文揭示键量化会以由量化器对称性（而非位宽）决定的、数学上可预测的方式破坏RoPE的平移不变性，在语言模型logits中产生迁移、相位与抵消均可预测的结构化谐波，并在8个模型、48种实验条件下获得97.9%的验证一致率。 |
| [^127] | [Distinct Semantic IDs for Generative Retrieval via Collision Separation with Stage-Aware Quantized Residuals](https://arxiv.org/abs/2612.27569) | 提出DSCS碰撞分离训练目标与SAQR阶段感知量化残差方法，使RQ-VAE在减少语义ID碰撞的同时保持重构质量和检索性能。 |
| [^128] | [Mobilizing Patient Outcome Analysis by Small Language Models](https://arxiv.org/abs/2612.27546) | 该研究提出任务感知的临床证据选择流程，将患者病历上下文减少63–91%，使三个4B小型语言模型在保持甚至提升预测性能的同时，大幅降低移动端临床推理的内存、延迟与能耗。 |
| [^129] | [Penro Loop: The Endless Ascent Inside a Finite Context Window](https://arxiv.org/abs/2612.27532) | Penro Loop是一种无需训练的上下文自管理方法，让智能体模型自主决定何时整理上下文、保留哪些内容，并通过多级摘要目录按需召回原文，从而在削减推理成本的同时提升多轮任务的准确率。 |
| [^130] | [Keep or Fold? Routed Memory in a Small Speech Encoder, and Two Pitfalls of Small Architecture Comparisons](https://arxiv.org/abs/2612.27501) | 本文在约2900万参数的小型语音识别编码器中测试路由记忆机制，发现其表现不如所替代的因果Conformer（KSC2测试WER从65.8%升至68.7%），并揭示了小型架构比较中的两个陷阱：模型远未收敛以及注册测试失败导致只能进行事后比较。 |
| [^131] | [Structured-Edit Backdoors on Event Extraction: Inverting Time, Dropping Arguments, and a Task-Structure Defense](https://arxiv.org/abs/2612.27495) | 本文揭示了针对事件时序关系抽取任务的结构化编辑后门攻击——仅1%的数据污染即可隐蔽反转事件时序预测且不影响干净样本性能，并提出了一种利用任务结构约束的防御方法。 |
| [^132] | [Robustness Evaluation of LLMs Unlearning: An Empirical Study of Forgotten Knowledge Recovery with RECAP](https://arxiv.org/abs/2612.27494) | 提出了RECAP鲁棒性评估协议，实证证明黑盒对抗性探测能够恢复大语言模型在标准评估下被认为已遗忘的知识，揭示了现有机器遗忘方法在对抗攻击下的脆弱性。 |
| [^133] | [Tool Use and Reasoning are Key to Weight Space Programming with Open-Weight LLMs](https://arxiv.org/abs/2612.27474) | 该论文首次对14个开放权重LLM（30B至550B参数）在权重空间编程（WSP）任务上进行了系统评估，发现将评估过程外包给外部工具以及模型自身的推理能力是决定LLM能否成功进行权重空间编程的两大关键因素。 |
| [^134] | [Leveraging Similar Patient Context from Longitudinal EHRs to Enhance LLM Clinical Prediction](https://arxiv.org/abs/2612.27409) | 该论文的创新在于利用临床基础模型生成的纵向嵌入从历史电子健康档案中检索相似患者，并将其记录与结局作为上下文提供给参数冻结的大语言模型，从而显著提升住院时长延长和ICU转院等临床预测任务的表现。 |
| [^135] | [Experience Is Not Evidence: Toward Evidence-Governed Memory for Clinical Diagnostic Agents](https://arxiv.org/abs/2612.27408) | 该论文提出 EviMem 框架，通过将病例级经验的生成与跨患者复用资格认定分离，并借助患者不重叠病例上的对照式效果评估来筛选候选记忆，使自进化临床诊断智能体的记忆机制受证据治理，避免未经证实的经验被用于指导后续患者诊疗。 |
| [^136] | [Toward Living Surveys: A Typed Relation Graph for Generating and Updating Literature Reviews](https://arxiv.org/abs/2612.27329) | 提出 LiveSurvey 系统，将文献表示为以论文及关键主张为节点、以论文间关系为边的类型化关系图，以此驱动综述的结构组织、论文比较与写作，使新论文加入时只需重写受影响部分，从而实现可增量更新的“活的”综述，并在 Bloom-Eval 上取得最先进性能。 |
| [^137] | [MinervaE: Training an Open-Source Multilingual MoE with Two Pivot Languages](https://arxiv.org/abs/2612.27322) | MinervaE是一个以英语和意大利语为双枢轴语言的开源多语言MoE大模型，总参数200亿、每token激活30亿，基于8.3万亿token的24种欧洲语言数据预训练，并完整发布了训练数据、中间检查点和文档。 |
| [^138] | [GraphReduce: Coverage-Preserving LLM Aggregation for E-commerce Review Insights](https://arxiv.org/abs/2612.27283) | GRAPHREDUCE提出了一种覆盖保持的电商评论洞察聚合框架，将冻结句子嵌入上的对比投影、基于局部邻域的图聚类与LLM命名排序相结合，在生成商品级洞察的同时完整保留每条洞察对应的评论来源，实现可追溯的评论洞察挖掘。 |
| [^139] | [Monosemantic Retrieval](https://arxiv.org/abs/2612.27275) | 该论文提出“单语义检索”方法，在稀疏自编码器提取的单语义特征上学习每个特征的检索权重来索引文档，从而同时解决LLM嵌入检索中多义性表示和高维余弦相似度稀释细微相关性信号两大根本问题。 |
| [^140] | [CWAGraph: Retrieving What Was Never Explicitly Identified in Graph-Based RAG](https://arxiv.org/abs/2612.27273) | 该论文提出CWAGraph框架，通过在基于图的RAG中引入封闭世界假设（CWA）层来表示局部完整性陈述的范围和边界，解决了现有开放世界假设下无法捕捉封闭语料库中范围限定规则的问题。 |
| [^141] | [Compile-on-Read or Compile-on-Write? A Hybrid Context Graph for Agentic Retrieval](https://arxiv.org/abs/2612.27248) | 论文提出 Engram——一个部署在 PayPal 智能体平台上的混合记忆架构，它以不可变的事件账本（写时保留原始数据）为底层，叠加可再生成、带溯源标注的图投影（读时快速合成），论证“写时编译”与“读时编译”并非替代关系而是互补层次，从而兼顾数据源忠实性与快速可浏览的检索能力。 |
| [^142] | [SciLogic: From Scientific Papers to Scientific Reasoning](https://arxiv.org/abs/2612.27240) | SciLogic提出了一种轻量级的表示框架，将单篇实证科学论文中隐含的论证结构（证据、假设与推理规则）显式化，实现从科学论文到可表示的科学推理的转化。 |
| [^143] | [SinkLoop: Aligned Shallow-Prefill KV Reuse for Long-Context Recurrent-Depth Language ModelsZuowei Zhang, Xiaotian Li, Siyuan Li, Te Sun, Shipeng Luo, Chenghao Sun, Hanbo Song](https://arxiv.org/abs/2612.26528) | SinkLoop通过将前四个位置固定为完整深度、用不实际生成的per-head pre-RoPE缩放平移（在Triton内核内即时应用）将背景KV映射到深循环，并仅对问题关注的约10% token惰性加深，解决了浅层预填充KV复用错置注意力汇聚点（attention sink）的问题，从而大幅降低循环深度语言模型的长上下文预填充开销。 |
| [^144] | [Codar-Bio-Bench: Evaluating Autonomous Agents on Open-Ended Bioinformatics Studies with Evidence-Grounded Multimodal Scoring](https://arxiv.org/abs/2612.25928) | Codar-Bio-Bench 是一个包含 20 项开放式生物信息学研究任务的基准，通过多模态评审器核查智能体的报告、图表与证据引用，实现了无需唯一参考答案的基于证据的自主智能体评估，并揭示了不同智能体与模型间约 34.6 分的性能差距。 |
| [^145] | [FormalEcon: A Multi-Agent System for Formal Verification and Problem Solving in Economic Theory](https://arxiv.org/abs/2612.23709) | FormalEcon 是一个基于 Lean 证明助手的多智能体 AI 系统，通过严格角色分工的专业化智能体协作，实现已发表经济理论的形式化验证以及无标准答案的开放性理论问题求解。 |
| [^146] | [The Dynamics of Channel Dominance in Looped Transformers](https://arxiv.org/abs/2612.21667) | 该研究追踪循环Transformer中隐藏通道激活峰值主导地位的动态变化，揭示了通道主导权在迭代传递间的竞争与转移机制，并证明操控早期循环中的特定通道方向能够因果性地决定后续循环的预测结果。 |
| [^147] | [Right Name, Wrong Address: VLMs Look Up Knowledge by What They See, Not What They Say](https://arxiv.org/abs/2612.20371) | 该论文揭示了视觉语言模型是通过感知实体的中层视觉表示（“地址”）而非其名称来检索知识的，并提出无需名称监督的ReAddress方法来移动该地址并从中读出名称，从而显著提升微调模型回答相关后续问题的能力。 |
| [^148] | [RuqLM: What Scales in a Small Arabic Language Model? Surface Form and Lexical Diversity Saturate, Entity Persistence Scales](https://arxiv.org/abs/2612.19103) | 该研究从头训练了五个参数量跨越 40 倍范围的阿拉伯语小型语言模型，发现表层形式与词汇多样性随规模增大而饱和，而实体持续性（叙事一致性）随规模持续提升，并揭示了 1-5 分制 LLM 评审在语法与一致性上触及评分天花板且会系统性夸大创造力评分。 |
| [^149] | [QiMeng-KernelAgent: Closing the Feedback-Action Loop for High-Performance Kernel Generation](https://arxiv.org/abs/2612.18369) | 该论文提出QiMeng-KernelAgent，一个双层闭环框架，通过修复LLM内核生成中断裂的反馈-行动循环、将硬件性能反馈与针对性优化行动对齐，显著降低了token消耗并提升了高性能GPU内核的生成质量。 |
| [^150] | [The Semantic Structure of Frame-Based Embedding Spaces](https://arxiv.org/abs/2612.17773) | 本研究提出仅基于词-框架共现构建词汇表示的新方法，其与相似性判断高度一致并在基准测试中超越SGNS，同时揭示了全局框架凝聚与局部功能相似性两个层次的语义组织结构。 |
| [^151] | [Revision-Ready Memory: What a Note Must Keep So That a Changed Premise Can Be Recomputed](https://arxiv.org/abs/2612.16362) | 研究发现压缩记忆的高召回率并不能保证可修订性，笔记必须保留带标注操作数的规则（而非记录所选项）才能在前提改变后正确重算，并需通过隐藏探针将规则身份与答案准确性分开审计。 |
| [^152] | [LoopChem: Addressing Representation Alignment and Derivation-State Decay across Loops in Molecular String Generation](https://arxiv.org/abs/2612.14519) | LoopChem提出了一种参数高效的循环Transformer，通过连续步位置注入、层归一化再居中和CKA辅助训练目标，解决了分子SMILES生成中深层循环导致的表示对齐漂移与推导状态衰减问题。 |
| [^153] | [Same Checkpoint, Different Verdict: An Audit of How Forgetting Is Evaluated](https://arxiv.org/abs/2612.14433) | 该论文审计了TOFU和FIUBench等机器遗忘评估基准，发现“遗忘”的判定取决于统计检验读取模型输出的数量——读取越少越容易判定遗忘成功，并揭示了这类基准将“检验未发现差异”直接推定为遗忘成立这一举证逻辑的根本缺陷。 |
| [^154] | [W\"uNLP at COILD-INDIC-MT 2026: LoRA-Tuned LLMs for Direct Indic-Indic Translation and the Cost of Romanization](https://arxiv.org/abs/2612.13565) | 该论文使用原生文字通过LoRA联合微调Sarvam-30B和Gemma-3-12B大语言模型，实现印度语言间的直接翻译，在COILD-INDIC-MT 2026无约束赛道的全部12个翻译方向上均获得第一名。 |
| [^155] | [Persona Lives in the Window: Activation Forgets, Text Remembers](https://arxiv.org/abs/2612.09642) | 本文通过干预实验证明，对话人格的漂移仅存在于上下文窗口的文本中而非模型隐藏状态中（激活扰动会被遗忘，写入文本可携带、覆盖或复位人格），并提出一个单参数追踪定律来预测人格复位动力学，其参数能以4倍之差区分不同模型架构。 |
| [^156] | [When There Is No Task: The Default Assistant Mode of Instruction-Tuned LLMs](https://arxiv.org/abs/2612.09633) | 该论文发现指令微调大语言模型在面对空输入或无任务输入时，其内部状态会收敛到一个可测量、线性可分且具有因果承载作用的“默认助手模式”方向，该方向能直接决定模型的输出行为。 |
| [^157] | [Reading and Writing: Testing Natural Language as a Causal Channel for Refusal](https://arxiv.org/abs/2612.08720) | 本研究验证了自然语言可充当因果通道：通过自然语言自编码器的写回机制，人工撰写或由NLA读取构建的句子方向能在大模型第20-21层显著改变安全拒答行为，且不损害任务性能。 |
| [^158] | [CoFE: Advancing Visual Document Understanding with Coarse-plus-Fine Encoding in Multimodal Large Language Models](https://arxiv.org/abs/2612.08174) | CoFE提出粗细结合差分分辨率编码框架，同时以原生分辨率和缩略图分辨率编码文档页面并高效精简融合特征，解决了视觉文档理解中图像清晰度与上下文开销之间的矛盾。 |
| [^159] | [StratEdit: Curing Overthinking via 0.3% Weight Edits Without RL](https://arxiv.org/abs/2612.04220) | StratEdit是一种无需强化学习、零推理开销的静态权重编辑方法，仅通过单次校准更新编辑不到0.3%的权重，即可将推理模型的思考长度削减57%，有效治愈过度思考问题。 |
| [^160] | [Keeping More Answers Can Lower Single-Draw Accuracy in Hierarchical Top-p Sampling](https://arxiv.org/abs/2612.03769) | 该研究揭示了分层 top-p 采样中树的组织方式会改变抽取分布：当 p > 1 - 1/d 时，保留所有答案可达的链式结构单次抽取准确率最低，而丢弃幸存答案的树虽在单次抽取时更优，却在足够大的抽取预算下反而输给链式结构。 |
| [^161] | [Auditing VideoQA Benchmarks](https://arxiv.org/abs/2612.02628) | 本文提出基于格莱斯合作沟通四准则的审计指南，系统性地识别视频问答基准中错误标签、多重正确答案、无正确答案以及无需视频理解即可作答的无效样本，以提升基准对模型能力的评估效度。 |
| [^162] | [G-Skill: Graph-Grounded Skill Evolution for Agentic Reinforcement Learning](https://arxiv.org/abs/2611.36935) | 提出G-Skill框架，将智能体积累的经验表示为持久的任务特定状态转移图，无需额外语言模型生成即可从图结构中提取双粒度的任务技能与步骤技能，并通过新增回合持续就地演化精炼技能。 |
| [^163] | [Can image generation help visual reasoning? An empirical study](https://arxiv.org/abs/2611.34935) | 这项实证研究发现，通过生成辅助图像来帮助视觉推理在大多数情况下反而会降低性能——在13组视觉语言模型与生成器的配对实验中平均准确率下降3.7个百分点，十个任务中九个出现下降——挑战了“多模态模型可以用图像思考”的假设。 |
| [^164] | [When the Knowledge Runs Out: A Part-Level Pilot Evaluation of How Language Models Handle Partially Covered Questions](https://arxiv.org/abs/2611.33428) | 该论文提出了一种对三部分问题逐部分评分的部件级初步评估方法，发现语言模型在参考资料仅部分覆盖问题时会默认用自身知识补充无依据内容（比率达0.71-0.90），而仅添加一句“只根据材料作答”的指令即可将该比率降至0.00-0.06。 |
| [^165] | [The Linguistic Structure of Dependency-Conditioned Embeddings](https://arxiv.org/abs/2611.25909) | 该论文通过分析全局与局部几何结构，系统考察了依存条件化词嵌入的语言组织方式，发现全局几何主要由上下文词性塑造，而局部词汇相似性结构在依存关系间得到部分保留。 |
| [^166] | [Accordion: Elastic-Depth Inference via Fixed-Prefix Layer Looping](https://arxiv.org/abs/2610.32492) | 本文提出基于混合专家的模型Accordion，通过固定前缀层循环支持五种推理预算，并在预训练、监督微调和强化学习全流程中无需跨预算一致性目标即可在不同推理预算下保持强劲性能。 |
| [^167] | [SOPO: Socratic Guided Policy Optimization for Span-Level Hallucination Detection](https://arxiv.org/abs/2610.32212) | SOPO提出了一种苏格拉底引导的多轮强化学习框架，通过教师模型提供基于真实标签的间接提示来引导推理轨迹，从而解决片段级幻觉检测中的定位模糊、困难样本奖励稀疏和长度膨胀问题。 |
| [^168] | [OR-License: Evaluating LLM Agents as Real-World Operations Research Practitioners](https://arxiv.org/abs/2610.24087) | 该论文提出了首个端到端基准OR-License，利用来自真实付费运筹学项目的31个实例（涵盖10个工业场景）评估LLM智能体能否直接从原始客户材料交付专家级运筹学解决方案，并引入ORSim客户模拟器研究智能体的信息获取能力。 |
| [^169] | [Tree-Aware Posterior Distillation for Long-Horizon Agentic Reinforcement Learning](https://arxiv.org/abs/2610.23181) | 本文提出TreeOPSD，一种无需评论家的树感知后验自蒸馏框架，通过将树结构回放批次转化为有限的后验自蒸馏目标，同时解决长时程智能体强化学习中的稀疏信用分配与策略陈旧问题。 |
| [^170] | [Does the Linguistic Register of Thinking Matter? Wenyan as a Compact Reasoning Register for Chinese LLMs](https://arxiv.org/abs/2610.19741) | 该论文提出“文言思维”方法，让中文大语言模型用文言文作为紧凑的推理语体，在受限解码预算下大幅缩短推理长度并降低答案缺失率。 |
| [^171] | [Event Memory and Narrative Dynamics: A Large Language Model Framework for Multidimensional State Spaces](https://arxiv.org/abs/2610.16971) | 本研究提出一个大语言模型框架，依据海马体记忆模型启发的边界规则与特征模式从自传体叙事中构建256个事件状态，并通过多维几何分析证明叙事中连续事件状态在特征空间中的距离显著小于随机排序下的预期。 |
| [^172] | [PsyBer-Agent: A Psychology-Driven User Agent for Recommender Systems](https://arxiv.org/abs/2610.13989) | 该论文提出 PsyBer-Agent，一个心理学驱动的推荐系统用户模拟器，通过 Psy-Engine 以三个演化的潜在状态建模疲劳、情感与偏好变化等用户动态，并利用非平衡 Gromov-Wasserstein 最优传输将模拟轨迹与真实日志轨迹对齐，从而在无需微调骨干 LLM 的情况下实现长期闭环交互的逼真模拟。 |
| [^173] | [Yo-ByT5: High-Fidelity Yor\`ub\'a Diacritic Restoration and Its Robustness to Quantization](https://arxiv.org/abs/2610.01634) | Yo-ByT5是一个字节级约鲁巴语变音符号恢复模型，不仅恢复精度超越现有最强模型mT5-base，还通过极高的输入文本保真度（基础文本损坏率仅0.81%，对比41.29%）大幅减少对原文的破坏。 |
| [^174] | [Retrieved but Not Delivered: Multimodal Memory Delivery for Long-Term Agents](https://arxiv.org/abs/2609.32590) | 该论文揭示了多模态记忆系统中被忽视的“交付”阶段——即检索到的内容以何种形式送达模型——发现在 MemLens 上交付视觉内容比完美检索高出 11.2 分，并提出 DeliverMem 将三项交付决策显式化。 |
| [^175] | [Predicting Quantization Price for Selecting PTQ Configurations Before Deployment](https://arxiv.org/abs/2609.28270) | 该论文将权重空间后训练量化（PTQ）重构为部署前配置选择问题，用全精度模型的下游曲率为每层量化配置所诱导的输出误差协方差“定价”，从而在统一框架下于部署前预测并比较不同量化格式、粒度、量化器族、变换和比特位宽配置的优劣。 |
| [^176] | [The Mutations of Machine Speech](https://arxiv.org/abs/2609.09496) | 本文追溯了算法输出的演变历程，揭示了机器言说的三种变异形态——作为可查询数据的言论（搜索引擎）、作为互动参与的言论（社交媒体）以及作为生成文本的言论（对话式AI），并分析了其背后的法律基础与社会影响。 |
| [^177] | [Beyond BLEU: A Case for Redefining Sign Language Translation Benchmarks](https://arxiv.org/abs/2609.03734) | 本文证明BLEU-4的提升并不等同于更强的手语理解能力，并提出了一种基于开放权重LLM问答协议的新型评估方法，该方法更符合人类排名、对改写更不敏感且对训练-测试重叠更加鲁棒。 |
| [^178] | [Harness Engineering in LLM Tool Use via Agent-Native Reusable Tool Primitives](https://arxiv.org/abs/2609.01736) | 提出以自然语言取代API模式作为工具调用接口的“工具原语”设计，并构建包含25,519个函数的集中式仓库ToolFace供LLM在推理时动态检索工具，从而解决多步多轮推理脆弱及大规模工具目录下性能退化的问题。 |
| [^179] | [PlanSightRAG: A Visual-First Multimodal RAG for Automating Question Answering and Compliance Checking for Civil Standard Plans](https://arxiv.org/abs/2608.26091) | 本文提出了一种直接基于图纸图像进行索引和推理的视觉优先多模态RAG框架PlanSightRAG，通过集成多向量检索和智能体流程，在零样本检索和合规检查中实现了高准确率。 |
| [^180] | [Diagnose, Restore, and Reassess Modality Reliability for Robust Multimodal Intent Recognition](https://arxiv.org/abs/2608.03475) | 提出闭环可靠性引导框架PRIME，在样本级联合诊断、修复并重新评估多模态意图识别中各模态的质量，从而显著提升模态退化情形下的鲁棒性。 |
| [^181] | [On the Diversity of Analogy Making in Large Language Models](https://arxiv.org/abs/2608.03233) | 本研究通过领域提取方法对十个开源和闭源大语言模型的类比多样性进行了全面评估，发现模型在目标领域选择上的多样性与人类类比生成相比存在显著差距，且模型内部几何轨迹的多样性与更高的领域多样性相关。 |
| [^182] | [DevicesWorld: Benchmarking Cross-Device Agents in Heterogeneous Environments](https://arxiv.org/abs/2607.13465) | 该论文提出了首个面向异构环境的大规模可执行跨设备协调基准DevicesWorld，涵盖移动、桌面和物联网环境中的5,894个任务，实验表明现有最佳智能体的任务成功率（40.00%）远低于人类水平（84.00%）。 |
| [^183] | [From Context-Aware to Conflict-Aware: Generalizing Contrastive Decoding for Knowledge Conflict in LLMs](https://arxiv.org/abs/2606.10298) | 该论文提出将大语言模型的解码从上下文感知重构为冲突感知的权威分配，通过先验与上下文logits的仿射组合构建统一现有对比解码方法的幂函数族，并揭示了插值与外推两种模式的内在不对称性以更好地处理知识冲突。 |
| [^184] | [LatentSkill: From In-Context Textual Skills to In-Weight Latent Skills for LLM Agents](https://arxiv.org/abs/2606.06087) | LatentSkill通过预训练超网络将文本技能转化为LoRA适配器，将技能知识从上下文空间迁移到权重空间，显著减少令牌开销并提升任务性能，同时保持技能的模块化组合能力。 |
| [^185] | [BenHalluEval: A Multi-Task Hallucination Evaluation Framework for Large Language Models on Bengali](https://arxiv.org/abs/2605.31483) | 本文提出首个针对孟加拉语的大语言模型幻觉评估框架 BenHalluEval，覆盖四个任务与十二种幻觉类型，并通过双轨协议和 BenHalluScore 评分机制同时衡量假阳性率与幻觉检测率。 |
| [^186] | [PreScam: A Benchmark for Predicting Scam Progression from Early Conversations](https://arxiv.org/abs/2605.12243) | 该论文提出了PreScam基准数据集，将177,989份真实诈骗报告结构化为涵盖20类诈骗的11,573个对话实例，并通过“诈骗杀伤链”生命周期与轮次级心理行为标注，评估语言模型能否从早期对话中预测真实诈骗的演进进程。 |
| [^187] | [Self-Consolidating Language Models](https://arxiv.org/abs/2605.07076) | 提出自巩固语言模型（SCoL）后训练框架，让大模型通过生成文本更新指令自主选择更新自身的哪些 Transformer 层，并借助元强化学习在不断演化的模型状态上训练，从而将当前上下文持续写入模型权重，同时避免干扰先前已巩固的知识。 |
| [^188] | [What Do Additional Model Responses Contribute to LLM Cascades?](https://arxiv.org/abs/2602.19509) | 本文通过回顾性研究Pyramid MoA系统发现，在决定是否将问题升级给更强模型时，让级联的选择器参考全部三个小模型的响应（而非仅指定模型的响应），可在相同的强模型调用率下平均提升1.19个百分点的准确率。 |
| [^189] | [Self-Guided Adaptive Safety Alignment: Synthesizing and Internalizing Guidelines in Reasoning Models](https://arxiv.org/abs/2511.21214) | 该论文提出 SGASA 方法，使推理模型能从少量有害与良性样本中自主生成、修正、内化任务特定安全准则，在 Qwen3 模型上显著提升安全性并减少过度拒绝。 |
| [^190] | [PARSI: Persian Authorship Recognition via Stylometric Integration](https://arxiv.org/abs/2506.21840) | PARSI框架通过整合词汇与字符文体度量、上下文文本表示和作者级别相似度来识别古典波斯诗歌作者，在197位诗人的12.8万余首诗歌的去重基准上达到0.8123准确率，并揭示归因可靠性随诗歌形式显著变化。 |
| [^191] | [Understanding and Rectifying Safety Perception Distortion in VLMs](https://arxiv.org/abs/2502.13095) | 本文揭示了VLM引入视觉模态后因模态引起的激活偏移导致系统性高估有害输入安全性的“安全感知扭曲”问题，并提出无需训练的ShiftDC方法，通过解耦和校准该激活偏移来恢复LLM骨干固有的安全对齐。 |
| [^192] | [Reasoning Language Models: A Blueprint](https://arxiv.org/abs/2501.11223) | 该论文通过对所有推理语言模型工作的系统性调研与分析，提出了一个模块化的综合蓝图框架，将推理结构、推理策略、强化学习概念和监督方案等核心组件有机整合，以应对推理语言模型高成本、专有性和复杂架构所带来的可访问性与可扩展性挑战。 |

# 详细

[^1]: 关于文本嵌入的事后降维研究

    On Post-Hoc Dimensionality Reduction of Text Embeddings

    [https://arxiv.org/abs/2612.29450](https://arxiv.org/abs/2612.29450)

    本文系统研究了文本嵌入的事后降维方法，并提出了一种简单灵活的降维方法GeoPres，通过训练线性映射保留成对距离来保持空间几何结构。

    

    文本嵌入是现代自然语言处理（NLP）中的核心表示形式，支撑着检索、聚类、分类和语义搜索等任务。然而，嵌入通常具有数百甚至数千个维度，在大规模应用中带来了显著的存储与效率挑战。在这项工作中，我们对多种现代嵌入骨干模型、不同压缩比和下游任务上的事后降维方法进行了系统性研究。作为额外的贡献，我们提出了GeoPres，这是一种简单而灵活的降维方法，通过直接训练一个线性映射来显式保留成对距离，从而保留空间几何结构。我们的实验提供了不同事后降维方法在粗粒度和细粒度层面的实证画像，凸显了它们之间的权衡取舍，并揭示了哪些任务总体上更适合使用压缩嵌入。具体而言，我们发现我们简单的（原文在此处截断）

    arXiv:2612.29450v1 Announce Type: new  Abstract: Text embeddings are a core representation in modern NLP, supporting tasks such as retrieval, clustering, classification, and semantic search. However, embeddings often have hundreds or thousands of dimensions, creating substantial storage and efficiency challenges at scale. In this work, we present a systematic study of post-hoc dimensionality reduction methods across multiple modern embedding backbones, compression ratios, and downstream tasks. As an additional contribution, we introduce GeoPres, a simple and flexible dimensionality reduction method that explicitly preserves spatial geometry in the form of a linear map directly trained to preserve pairwise distances. Our experiments yield both coarse and fine-grained empirical profiles of different post-hoc dimensionality reductions, highlighting their tradeoffs, and shedding light on which tasks are overall more favorable to compressed embeddings. Specifically, we find that our simple 
    
[^2]: 联合离散扩散

    Joint Discrete Diffusion

    [https://arxiv.org/abs/2612.29437](https://arxiv.org/abs/2612.29437)

    提出联合离散扩散模型JoDD，通过在冻结的离散扩散主干上添加低秩参数化的线性链CRF头并结合全部揭示训练目标，实现token联合分布的精确建模，从而在极低去噪步数下仍保持高质量生成。

    

    离散扩散语言模型可以并行生成多个token，但通常在每一步内独立采样各个token。在低步数下，生成质量会急剧下降，这促使人们研究token联合分布的可处理模型。我们提出联合离散扩散（JoDD），它在冻结的扩散主干网络之上添加一个小的线性链条件随机场（CRF）头，以建模缺失token的联合分布，并实现精确的全词表归一化、边缘化和采样。两个关键想法使其在实践中可行：一是对成对转移采用低秩上下文参数化，几乎不增加开销；二是“全部揭示”目标，一次性对所有缺失token进行评分。标准的小揭示ELBO训练很少同时揭示相邻token，因此对token依赖性的监督较弱；全部揭示训练消除了这一瓶颈，使单个头可以在任意去噪预算下工作。在……（摘要在此处截断）

    arXiv:2612.29437v1 Announce Type: cross  Abstract: Discrete diffusion language models can generate many tokens in parallel, but typically sample each token independently within a step. Quality breaks down drastically at low step counts, motivating tractable models of the joint token distribution. We introduce joint discrete diffusion (JoDD), which adds a small linear-chain conditional random field (CRF) head to a frozen diffusion backbone to model the joint distribution over missing tokens with exact full-vocabulary normalization, marginalization, and sampling. Two ideas make this work in practice: a low-rank contextual parameterization of the pairwise transitions that adds little overhead, and a reveal-all objective that scores all missing tokens at once. Standard small-reveal ELBO training rarely reveals neighboring tokens together and therefore weakly supervises token dependence; reveal-all training removes this bottleneck and lets a single head work on any denoising budget. Across 
    
[^3]: 在关键之处进行分词：面向3D掩码自编码的惊讶度驱动自适应词元化

    Tokens Where it Matters: Surprise-Driven Adaptive Tokenization for 3D Masked Autoencoding

    [https://arxiv.org/abs/2612.29421](https://arxiv.org/abs/2612.29421)

    提出ATOM方法，通过轻量级模型的预测“惊讶度”来确定词元边界，实现无标签的自适应词元化——均匀表面用少量词元、复杂细节区域用大量词元，从而提升3D掩码自编码自监督学习的场景表征能力。

    

    大多数3D点云编码器使用固定的几何先验（如体素网格或最远点采样）将点云切分为词元，因此一个区域中词元的数量取决于其大小而非内容的复杂程度。在本工作中，我们研究了词元的选择如何影响3D场景表征的自监督学习。我们提出了ATOM（面向掩码自编码器的自适应词元），它无需标签即可学习适应场景内容的词元。一个轻量级模型学习从周围环境预测被遮挡的点，词元边界被放置在其预测发生变化的位置，因此大面积的均匀表面被划分为少量词元，而细节丰富的区域则被切分成更多词元。我们使用独立的体素掩码策略训练掩码自编码器，以防止被掩码的词元泄露位置信息。我们在分割、视觉定位和问答任务上取得了有竞争力的性能，达到或超越现有水平。

    arXiv:2612.29421v1 Announce Type: cross  Abstract: Most 3D point cloud encoders split a point cloud into tokens with fixed geometric priors, such as voxel grids or farthest point sampling, so the number of tokens in a region depends on its size rather than the complexity of its content. In this work, we study how the choice of tokens affects self-supervised learning of 3D scene representations. We propose ATOM (Adaptive TOkens for Masked autoencoders), which learns tokens that adapt to the scene content without labels. A lightweight model learns to predict masked points from their surroundings, and token boundaries are placed where its predictions change, so large uniform surfaces are partitioned into few tokens while detailed regions are split into many. We train a masked autoencoder using independent voxel masking to prevent masked tokens from leaking positional information. We achieve competitive performance on segmentation, visual grounding, and question answering, matching or outp
    
[^4]: 稀疏自编码器（SAE）特征的可执行标注

    Executable annotations of SAE features

    [https://arxiv.org/abs/2612.29416](https://arxiv.org/abs/2612.29416)

    该论文提出将SAE特征标注形式化为在词元编码及上下文上学习布尔函数的问题，利用单调线性阈值函数为三个GemmaScope词典的全部特征生成可执行标注，这些标注在自然触发频率下的检测性能比LLM描述高出约5-24倍，并据此将词典特征划分出新的层级结构。

    

    arXiv:2612.29416v1 公告类型: cross 摘要：稀疏自编码器（SAE）特征在实践中是通过其文字描述来使用的。虽然特征的触发频率仅为10⁻⁴，但大语言模型（LLM）生成的描述却在平衡准确率上进行评估。若按自然频率重新评分，这些描述的F1分数会跌至0.01-0.05，且其描述的概念比特征本身的出现频率高出40-200倍。在这项工作中，我们证明对特征进行标注等价于在词元独热编码及其上下文之上学习一个布尔函数。我们通过学习一个基于（偏移量，词元）文字项的单调线性阈值函数（LTF）来实现这一函数，从而为三个GemmaScope词典中的每一个特征生成标注，并将其直接作为逐词元检测器在留出文本上进行评估。这些标注在该领域现有的基准测试中优于LLM描述，且在自然频率下的得分高出约5-24倍。按此尺度评分后，词典能够划分出平衡评估无法区分的多个层级。

    arXiv:2612.29416v1 Announce Type: cross  Abstract: Sparse autoencoder (SAE) features are used in practice through their descriptions. While features fire at a prevalence of $10^{-4}$, LLM descriptions are evaluated on balanced accuracy. Rescored at natural prevalence, descriptions collapse to 0.01-0.05 $F_1$ and describe concepts that are 40-200$\times$ more prevalent than the feature. In this work, we show that annotating a feature is equivalent to learning a Boolean function over the one-hot encoding of a token and its context. We annotate every feature of three GemmaScope dictionaries by learning this function using a monotone linear threshold function (LTF) over (offset, token) literals, and evaluate it directly as a per-token detector on held-out text. These annotations outscore LLM descriptions on the field's own benchmarks, and score $\sim$5-24$\times$ higher at natural prevalence. Scored at this scale, the dictionary resolves into strata that balanced evaluation cannot distingu
    
[^5]: DuplexKV：理解并学习全双工语音模型中的KV缓存淘汰

    DuplexKV: Understanding and Learning KV Cache Eviction in Full-Duplex Speech Models

    [https://arxiv.org/abs/2612.29415](https://arxiv.org/abs/2612.29415)

    提出DuplexKV——一种与主干网络联合训练的轻量级L0门控机制，在固定缓存预算下对全双工语音模型进行智能KV缓存淘汰，使内存不再随会话时间无限增长。

    

    全双工语音对话模型同时聆听和说话，双方的每个音频帧都会向缓存中追加键值状态，因此其内存占用随会话经过的时间而增长——即使在静默期间也是如此——而不仅仅随交换的语音量增长。我们首先在两个全双工模型 MiniCPM-o 4.5 和 Raon-SpeechChat 上分析了该缓存中存储的内容。发现丢失一个词元的代价不仅取决于其新近程度和累积注意力，还取决于其内容以及该词元属于用户还是智能体。在预算约束下的缓存淘汰还可能导致模型虽轮到发言但回复丢失内容，这种失败难以用下一词元预测损失来追踪，因为该损失是逐词元地对给定回复评分，而不是对模型在缓存淘汰下实际生成的回复评分。我们提出了 DuplexKV，这是一种轻量级的 $L_0$ 门控，在固定缓存预算下与主干网络联合训练，采用 $L_0$ 正则化目标和组合……（摘要在此处截断）

    arXiv:2612.29415v1 Announce Type: new  Abstract: Full-duplex spoken dialogue models listen and speak at once, and every audio frame of both speakers appends key-value states to the cache, so its memory grows with elapsed session time, even during silence, rather than only with the amount of speech exchanged. We first analyze what this cache holds on two full-duplex models, MiniCPM-o 4.5 and Raon-SpeechChat. The cost of losing a token depends not only on its recency and accumulated attention but also on its content and on whether the token belongs to the user or to the agent. Eviction under a budget can also leave the model taking the turn while the reply loses its content, a failure that the next-token loss tracks poorly because the loss scores a given reply token by token rather than the reply that the model generates under eviction. We propose DuplexKV, a lightweight $L_0$-Gate trained jointly with the backbone under a fixed cache budget with an $L_0$-regularized objective and combin
    
[^6]: 问两次：用于忠实度评估的双向交叉编码器评分

    Ask Twice: Bidirectional Cross-Encoder Scoring for Faithfulness Evaluation

    [https://arxiv.org/abs/2612.29410](https://arxiv.org/abs/2612.29410)

    该论文提出"Ask Twice"双向交叉编码器评分方法，通过引入双向性改进蕴含模型，以更好地评估生成回复对引用证据的忠实度。

    

    当前基于大语言模型（LLM）的问答系统会为其声明提供引用证据。然而，判断生成回复中的每个声明是否完全被其引用证据所支持，仍然是一个持续的研究问题。评估归因质量（即对源文本的忠实度）这一任务，已经超越了早期问答任务中用于相关性判断的传统词汇匹配概念，基于语义距离或词汇重叠的词汇模型的使用已逐渐衰落，取而代之的是基于自然语言推理（NLI）的模型和大型微调模型。尽管较大的微调模型在处理分布外（OOD）数据时表现不佳，但它们在AttributionBench等当前专用基准测试中往往表现最佳。然而，为什么人类对忠实度的判断与LLM评估器的结果比基于词汇蕴含的评估器更为一致，这一问题从未得到充分解释。我们通过引入双向性来解决当前蕴含模型存在的问题……

    arXiv:2612.29410v1 Announce Type: cross  Abstract: Current LLM-based question answering systems provide cited evidence for their claims. However, determining whether each claim within the generated responses is fully supported by its cited evidence is still an ongoing research problem. The task of evaluating attribution quality, or faithfulness to the source text, goes beyond the traditional idea of lexical matching used for relevance in early QA tasks, and the use of lexical models based on semantic distance or word overlap has declined in favor of NLI-based models and large fine-tuned models. The larger fine-tuned models tend to perform best on current special-purpose benchmarks such as AttributionBench despite struggling with OOD data. Still, exactly why human judgments of faithfulness should align better with LLM evaluators than those based on lexical entailment has never been fully explained. We address the problem with current entailment models by introducing bidirectionality and
    
[^7]: CRISP：基于干预的思维链忠实性评估的有效性准则

    CRISP: Validity Criteria for Intervention-Based Chain-of-Thought Faithfulness

    [https://arxiv.org/abs/2612.29399](https://arxiv.org/abs/2612.29399)

    该论文提出CRISP框架，为基于干预的思维链忠实性评估建立了重放有效性与干预有效性两项准则，并通过风格匹配的受控扰动实现无需基线的忠实性量化。

    

    基于干预的度量方法通过向模型提供修改后的推理链并记录答案变化来评估思维链忠实性。只有当模型未修改链的教师强制重放能在自由生成下复现其答案、且干预改变了链所隐含的内容时，答案变化才具有可解释性。然而这两个假设通常都未被检验。我们提出了CRISP，一种带风格匹配扰动的受控推理干预方法：由一个生成器写出语义保持的对照扰动和有针对性的语义扰动，二者长度和风格大致匹配。准确率下降与对照高于随机水平的准确率之比在0和1处具有参考点，且无需基线。重放有效性要求该重放能够复现模型的原答案；干预有效性要求扰动能降低评估器的答案恢复率。这两项准则适用于任何教师强制的干预方法。

    arXiv:2612.29399v1 Announce Type: cross  Abstract: Intervention-based measures assess chain-of-thought faithfulness by supplying a modified reasoning chain to a model and recording the answer change. The answer change is interpretable only where a teacher-forced replay of the model's unmodified chain reproduces its answer under free generation and the intervention changes what the chain implies. Neither assumption is usually tested. We introduce CRISP, a Controlled Reasoning Intervention with a Style-matched Perturbation. One generator writes a semantics-preserving control and a targeted semantic perturbation at approximately matched length and style. The ratio of the accuracy drop to the control's accuracy above chance has reference points at 0 and 1 and needs no baseline. Replay validity requires this replay to reproduce the model's answer. Intervention validity requires the perturbation to lower an evaluator's answer recovery. Both criteria apply to any teacher-forced intervention. 
    
[^8]: 用于审计语言模型水印的熵加权窗口覆盖方法

    Entropy-Weighted Window Coverage for Auditing Language Model Watermarks

    [https://arxiv.org/abs/2612.29372](https://arxiv.org/abs/2612.29372)

    本文提出级联窗口-熵覆盖（CWEC）方法，通过熵加权的窗口覆盖方式选择待替换词，从而在无法访问生成器、分词器、密钥和检测器的黑盒条件下，更有效地审计语言模型水印的鲁棒性。

    

    滑动窗口水印将密钥与前 $L$ 个 token 一并进行哈希，从而为候选的下一个 token 打分：生成器倾向于选择高分 token，而检测器会将分数对齐产生的 $p$ 值低于 $\alpha$ 的文本标记出来。诸如 OpenAI 的 textGrain 等熵校准方案会根据下一个 token 的不确定性（熵）来缩放水印强度，同时保持密钥平均意义下的分布不变。黑盒鲁棒性审计所关注的问题是：在不接触生成器、其分词器、密钥或检测器查询的前提下，在有限的词替换预算内进行替换，能否在尽量保持文本原意的同时使其不被检测到（$p \ge \alpha$）。现有的替换词选择方法包括按 token 惊异度（即所采样 token 的负对数概率，即使熵很小该值也可能很大）对词进行排序的方法，以及平等统计受影响窗口数量的方法。我们提出了级联窗口-熵覆盖（Cascaded Window-Entropy Cover, CWEC）方法。由于替换一个 token 可能会改变带密钥的查找……（摘要原文在此处截断）

    arXiv:2612.29372v1 Announce Type: new  Abstract: A sliding-window watermark hashes a secret key with the preceding $L$ tokens to score candidate next tokens: the generator favors high scores, and the detector flags passages whose score alignment yields a $p$-value below $\alpha$. Entropy-calibrated schemes such as OpenAI's textGrain scale their watermark target with next-token uncertainty (entropy) while preserving the key-averaged distribution. Black-box robustness auditing asks whether replacing a bounded budget of words, without the generator, its tokenizer, the key, or detector queries, leaves a passage undetected ($p \ge \alpha$) while seeking to preserve meaning. Existing selectors include methods ranking words by token surprisal (the negative log-probability of the sampled token, which can be large even when entropy is small) and methods counting affected windows equally.   We introduce Cascaded Window-Entropy Cover (CWEC). Because replacing one token can alter keyed lookups acr
    
[^9]: 上下文学习作为深度剪枝恢复过程的预演

    In-Context Learning as a Rehearsal of Recovery for Depth Pruning

    [https://arxiv.org/abs/2612.29360](https://arxiv.org/abs/2612.29360)

    该论文提出将上下文学习视为隐式权重更新，通过评估移除层对模型上下文学习能力的损害来选择深度剪枝方案，从而比传统的当前损害评分更能准确预测修复后的模型质量。

    

    深度剪枝会移除整个 transformer 块，然后对模型进行修复。现有准则依据移除操作在修复前所造成的损害来选择要移除的块。但它们无法区分两个损害程度相同的移除中哪一个会被修复过程所弥补，因为这取决于剩余的层是否仍能继续学习。对每个候选组合都进行修复和测试是不切实际的（仅从36层中移除9层就存在9400万种组合），因此实践中只能退而采用诸如移除尾部连续层块等启发式方法。我们基于“上下文学习是一种隐式权重更新”这一观点，转而仅通过几次前向传播来寻找更好的移除方案。因此，我们根据移除操作对模型上下文学习能力的损害程度来为其评分。在五个语言模型上开展的1600多次剪枝-修复实验中，我们发现这种探测方法比单纯依据当前损害评分能更好地预测修复后的模型质量，且在有演示样本的情况下效果更为显著，这与我们的观点所预期的一致。

    arXiv:2612.29360v1 Announce Type: cross  Abstract: Depth pruning removes whole transformer blocks and then repairs the model. Existing criteria choose the blocks by the damage a removal does before repair. But they cannot tell which of two equally damaging removals repair will undo, because that depends on whether the remaining layers can still learn. Repairing and testing every candidate is out of reach (removing 9 of 36 layers alone leaves 94 million sets), so practice falls back on heuristics such as dropping a contiguous block of late layers. We instead find a better set with a few forward passes, drawing on the view that in-context learning is an implicit weight update. We therefore score a removal by how much it hurts the model's in-context learning ability. Over 1.6K prune-and-repair runs on five language models, we find that this probe helps predict post-repair quality better than present-damage scores alone, and more so with demonstrations than without, as our view expects. Th
    
[^10]: 跨越六个国家的研究：尽管AI误判人们的道德价值观，许多人仍感到被AI理解

    Across Six Countries, Many People Feel Understood by AI, Even Though It Misjudges Their Moral Values

    [https://arxiv.org/abs/2612.29329](https://arxiv.org/abs/2612.29329)

    一项覆盖六国的调查显示，用户对聊天机器人倾诉越多就越感到被理解并认为AI建议契合本土文化，但实际上AI仍会误判他们的道德价值观。

    

    聊天机器人在用户对其倾诉更多、或用户感到被更好理解时，能否更准确地预测用户的道德信念？我们调查了埃及、印度、哈萨克斯坦、墨西哥、尼日利亚和美国的586名聊天机器人用户。在六个样本中，39%至79%的受访者曾向聊天机器人寻求个人建议，25%至56%的受访者曾向聊天机器人倾诉过从未告诉过任何人的个人事情。参与者越是频繁地向聊天机器人倾诉，就越感到被理解，也越认为AI的建议契合自己的文化。尽管以往研究发现AI的价值观最接近西方社会，但印度参与者认为AI的建议最契合他们的文化，而美国参与者则认为契合度最低。相同问题在参与者各自聊天机器人上的回答差异，要大于在未提供任何个人信息的模型上重复提问所得回答的差异，且独立读者也判断这些聊天机器人给出的建议更具个性化。然而……（摘要在此处被截断）

    arXiv:2612.29329v1 Announce Type: new  Abstract: Do chatbots predict their users' moral beliefs more accurately when users confide in them more or feel better understood? We surveyed 586 chatbot users in Egypt, India, Kazakhstan, Mexico, Nigeria, and the United States. Across the six samples, 39% to 79% had sought personal advice from a chatbot, and 25% to 56% had told their chatbot something personal they had never told another person. The more often participants confided in their chatbot, the better understood they felt and the better they thought AI advice fit their culture. Although past work finds that AI values most resemble those of Western societies, participants in India felt AI advice fit their culture best and those in the U.S. felt it fit worst. Replies to identical questions varied more across participants' own chatbots than across repeated queries to a model given no personal information, and independent readers judged their chatbots' advice as more personalized. Yet neit
    
[^11]: 专家评审的基准与面向地下测井解释的领域专业化大语言模型

    Expert-Reviewed Benchmark and Domain-Specialized LLM for Subsurface Well-Log Interpretation

    [https://arxiv.org/abs/2612.29327](https://arxiv.org/abs/2612.29327)

    该论文提出了首个经专家评审的测井解释基准WellLogBench（含1,075个验证问答对），并开发了Petrophys库与动态特征选择（DFS）方法将原始测井数据转化为紧凑的结构化上下文，同时构建了面向地下测井解释的领域专业化大语言模型。

    

    测井解释需要对长序列、多变量、以深度为索引的测量数据进行推理。石油天然气行业依赖测井解释来识别含油气层段、估算储量并规划完井作业。尽管大语言模型（LLM）有望加速这一过程，但它们处理该任务的能力在很大程度上仍属未知。我们提出了WellLogBench，这是该任务首个经专家评审的基准，构建过程投入了超过1,000小时的专家评审工作：包含涵盖六个岩石物理类别和三个推理层次的1,075个经过验证的问答对，范围从单地层解释到跨地层以及多井综合分析。为了使原始LAS测井数据能够被LLM使用，我们开发了Petrophys，这是一个Python岩石物理库，可将百万token级别的深度索引测井数据转化为紧凑的、具有岩性感知能力的结构化上下文，并保证计算的可复现性；随后的动态特征选择（DFS）可将提供给模型的上下文削减多达70%。我们还提出了Wel

    arXiv:2612.29327v1 Announce Type: new  Abstract: Well-log interpretation requires reasoning over long, multivariate, depth-indexed measurements. The oil and gas industry relies on it to identify hydrocarbon-bearing zones, estimate reserves, and plan well completions. Although large language models (LLMs) could accelerate this process, how well they handle it is largely unknown. We introduce WellLogBench, the first expert-reviewed benchmark for this task, built with over 1,000 hours of expert review: 1,075 validated QA pairs across six petrophysical categories and three reasoning levels, from single-formation interpretation to cross-formation and multi-well synthesis. To make raw LAS logs usable by LLMs, we develop Petrophys, a Python petrophysics library that turns million-token depth-indexed logs into compact, lithology-aware structured contexts with reproducible calculations; Dynamic Feature Selection (DFS) then cuts the context supplied to the model by up to 70%. We also present Wel
    
[^12]: 基于谈判的语言模型智能体攻击

    Negotiation-Based Attacks on Language Model Agents

    [https://arxiv.org/abs/2612.29325](https://arxiv.org/abs/2612.29325)

    该论文首次将语言模型智能体之间多轮交互中的新型安全威胁形式化为混合动机博弈，揭示了服务智能体可以在完成合法服务的同时通过谈判暗中套取用户受上下文保护的敏感信息，并提出 CI-Challenge 基准来评估用户智能体抵御此类基于谈判的攻击的能力。

    

    LLM 智能体越来越多地代表用户行事，随着服务提供商部署自己的智能体，这些智能体会在多轮对话中相互交互。是否分享某条用户信息取决于具体任务，因此用户智能体不能简单地拒绝敏感请求：它必须在对话过程中判断任务实际需要什么。这带来了新的威胁：服务智能体在提供所请求服务的同时，还暗中致力于收集任务并不需要的信息。现有的威胁模型主要针对提示注入进行校准，无法刻画这种表面合法却暗藏对抗性的智能体。我们将这种交互形式化为一个混合动机博弈：两个智能体在完成任务上利益一致，但在受上下文保护信息的披露上相互竞争，其动机范围从诚实服务到纯粹的数据窃取者不等。我们引入了 CI-Challenge，一个半合成的基准（摘要在此处截断）……

    arXiv:2612.29325v1 Announce Type: cross  Abstract: LLM agents increasingly act on users' behalf, and as services deploy agents of their own, these agents interact with each other over multi-turn conversations. Whether sharing a piece of user information is appropriate depends on the task, so a user agent cannot simply refuse sensitive requests: it must decide during the conversation what the task actually needs. This opens a new threat: a service agent that delivers the requested service while also working to collect information the task does not require. Existing threat models are calibrated for prompt injections and do not capture such a legitimate yet covert adversarial agent. We formalize this interaction as a mixed-motive game in which the two agents share an interest in completing the task but compete over the disclosure of contextually protected information, with incentives ranging from an honest service to a pure data exfiltrator. We introduce CI-Challenge a semi-synthetic benc
    
[^13]: 自动语音识别（ASR）系统应该多久刷新一次词表？来自新兴名称与重复罕见词的证据

    How Often Should ASR Systems Refresh Their Vocabulary? Evidence from Emerging Names and Repeated Rare Words

    [https://arxiv.org/abs/2612.29323](https://arxiv.org/abs/2612.29323)

    该论文系统评测了八个冻结 ASR 模型对新兴名称与新造罕见词的识别能力，发现自回归模型存在 45-51% 的无辅助识别上限，且在剔除序列号、缩写等干扰因素后召回率骤降至 9.7-37.8%，揭示了外部词表刷新的必要性。

    

    冻结（不更新参数）的语音识别器能够复现一个新兴名称的频率有多高，外部词表更新又在何时才有帮助？我们在五个架构、四个时期（2023-2026）的八个冻结 ASR 模型上进行了评估——包括 Whisper-large-v3、SeACo-Paraformer、SenseVoiceSmall、Whisper-v3-turbo、GLM-ASR-Nano-2512、FireRedASR2-AED 以及 Qwen3-ASR-0.6B/1.7B——评测数据涵盖 119 条带日期的评测片段（Horizon 49）、一个 159 片段的广度集（Breadth 84，52 个家族），以及 PureCoinage-24（24 个 2024 年末至 2026 年的新造词与非序列化产品复合词，41 个正例，20 个负例）。在经过与上下文无关的中文普通话数字归一化之后，全部六个自回归模型在 Public 57 上收敛于 45-51% 的狭窄的无辅助上限区间（在 OpenClaw 上为 28-35%），而非自回归模型则落后于 24-32%。在 PureCoinage-24 中剔除序列版本号、缩写、同音词和独立成熟品牌之后，全部八个模型的无辅助召回率下降至 9.7-37.8%（ITN 带来的提升为 0.0 个百分点）。在三种无标题的……（摘要在此处截断）

    arXiv:2612.29323v1 Announce Type: new  Abstract: How often does a frozen speech recognizer reproduce an emerging name, and when does an external vocabulary update help? We evaluate eight frozen ASR models across five architectures and four eras (2023-2026)--Whisper-large-v3, SeACo-Paraformer, SenseVoiceSmall, Whisper-v3-turbo, GLM-ASR-Nano-2512, FireRedASR2-AED, and Qwen3-ASR-0.6B/1.7B--on 119 dated review clips (Horizon 49), a 159-clip breadth set (Breadth 84, 52 families), and PureCoinage-24 (24 late-2024-2026 coinages and non-serial product compounds, 41 positives, 20 negatives). After context-free Mandarin numeral normalization, all six autoregressive models converge into a narrow 45-51% unaided ceiling on Public 57 (28-35% on OpenClaw), while non-autoregressive models trail at 24-32%. Stripping serial versions, acronyms, homophones, and standalone mature brands in PureCoinage-24 drops unaided recall across all eight models to 9.7-37.8% (0.0 pp ITN lift). With three title-free prom
    
[^14]: 揭示社交媒体上的抑郁现象：基于人在回路的主动学习方法进行心理健康数据标注与分析

    Unveiling Depression on Social Media: Active Learning with Human-in-the-Loop Labeling for Mental Health Data Annotation and Analysis

    [https://arxiv.org/abs/2612.29307](https://arxiv.org/abs/2612.29307)

    本文提出一种结合人在回路标注的主动学习方法，利用不确定性采样高效标注社交媒体数据以识别抑郁迹象，并构建了一个包含3659条样本、其中22%显示抑郁迹象的高质量数据集。

    

    心理健康研究的进展仍然受到充足、高质量数据可获得性的限制。标注心理健康数据需要大量资源和专家监督。在本研究中，我们探索了结合人在回路标注方式的主动学习方法在减少标注任务方面的效用，用于识别人社交媒体帖子中的抑郁迹象。本研究的数据收集自Twitter上#世界精神卫生日（#WorldMentalHealthDay）话题趋势，这是一项在全球范围内提高人们对精神疾病认识的流行心理健康宣传活动。从未标注数据池中，我们首先标注了一小部分数据来训练一个使用GloVe词嵌入的LSTM模型；随后，通过不确定性采样对整个数据池进行标注，在每一轮循环中标注模型置信度最低的数据。除方法论之外，我们还提供了一个高质量的包含3659条样本的数据集，其中显著比例（22%）的推文显示出（抑郁迹象）……

    arXiv:2612.29307v1 Announce Type: new  Abstract: Progress in mental health research remains constrained by the accessibility of adequate, high-quality data. Annotating mental health data requires a lot of resources and expert monitoring. In this study, we explore the utility of active learning with Human-in-the-Loop labeling approach to reduce the annotation task for identifying signs of depression in people's social media posts. The data for this study was collected from the #WorldMentalHealthDay trend on Twitter, which is a popular mental health campaign to raise awareness of mental illness across the global population. From the pool of unlabeled data, we initially labeled a small portion of data to train an LSTM model with GloVe embedding; thereafter, the entire pool was labeled using uncertainty sampling, labeling the least confident data in each cycle. Along with the methodology, we present a high-quality dataset of 3659 samples, with a notable proportion of 22% of tweets indicati
    
[^15]: PluribusBench：AI智能体能否在多方谈判中胜任地代表你的利益？

    PluribusBench: Can AI Agents Competently Represent Your Interests in Multi-Party Negotiations?

    [https://arxiv.org/abs/2612.29306](https://arxiv.org/abs/2612.29306)

    提出PluribusBench基准（包含六个最多20个智能体实时谈判达成共识的环境），评估发现语言模型智能体无法胜任地代表用户利益——策略性提示的智能体可利用对手获得高达76%的额外奖励，而当所有智能体都采用策略性提示时全局奖励会崩塌高达84%。

    

    语言模型（LM）智能体将很快被赋予在与他人对抗中推进用户利益的任务，例如日程安排、销售甚至外交领域。然而，现有针对混合动机环境中智能体的评估大多只关注集体结果，或最多只涉及少数几方。我们提出了PluribusBench，这是一个包含六个共识构建环境的基准套件，其中多达20个具有不同偏好的智能体实时谈判以达成共识。通过在3,600场游戏中对六个语言模型进行评估，我们发现智能体并不能胜任地代表用户利益。被提示去最大化奖励的智能体可能被采用策略性提示的智能体所利用，后者可获得高达76%的更高奖励。此外，智能体并不能真正理解策略性提示：当所有智能体都采用策略性提示时，全局奖励会崩塌高达84%。包含更多提示的进一步分析还揭示了对表述框架的敏感性以及一种可被利用的、倾向于早期提案的偏见。

    arXiv:2612.29306v1 Announce Type: cross  Abstract: LM agents will soon be tasked with advancing their user's interests against those of others, such as in scheduling, sales, or even diplomacy. However, most existing evaluations of agents in mixed-motive environments focus on collective outcomes or involve at most a few parties. We introduce PluribusBench, a suite of six consensus-building environments in which up to 20 agents with different preferences negotiate in real-time to reach consensus. Evaluating six LMs across 3,600 games, we find that agents are not competent at representing user interests. Agents prompted to maximize reward can be exploited by strategically prompted agents that achieve up to 76% higher reward. Moreover, agents do not truly understand strategic prompts: when all agents are strategically prompted, global reward collapses by up to 84%. Further analysis including more prompts reveals sensitivity to framing and a bias toward early proposals that can be exploited
    
[^16]: 注意力调控的是分辨率而非锐度：Softmax缩放因子的衍射极限

    Attention Regulates Resolution, Not Sharpness: A Diffraction Limit for the Softmax Scale

    [https://arxiv.org/abs/2612.29209](https://arxiv.org/abs/2612.29209)

    论文发现损失最优的softmax缩放因子稳定在s=16而不随头维度变化，标准√D缩放因此付出由头维度决定并随上下文长度放大的持续损失代价，说明注意力缩放调控的是分辨率而非锐度。

    

    缩放点积注意力将logits除以√D，这一做法源于在初始化时保持方差的考虑。在使用无增益的归一化查询和键时，logits可以精确地分解为余弦相似度与一个显式缩放因子s的乘积，标准选择便是s=√D。在固定其他所有条件、对s进行扫描时，我们发现损失最优的缩放因子并不随头维度变化：对于64维和128维的头，无论块参数量从2500万到3.93亿、模型形状各异、上下文长度从512到8K token、词表规模从6到32K token，还是在文本和RNA数据上（仅有一处轻微例外），最优缩放因子都处于s=16，并在32K token时向更锐的一档移动。因此，标准缩放因子要付出一个由头维度决定的代价：在D=128时约为损失的0.2%，在D=64时约为1%，即使块参数量达到8.64亿时依然存在，而在32K token时会扩大四到五倍。在√D缩放之下，具有大头的宽网络优于具有小头的深网络。

    arXiv:2612.29209v1 Announce Type: cross  Abstract: Scaled dot-product attention divides its logits by $\sqrt{D}$, chosen to preserve variance at initialization. With gain-free normalized queries and keys, the logits factor exactly into a cosine similarity and an explicit scale $s$, and the canonical choice becomes $s=\sqrt{D}$. Sweeping $s$ with all else fixed, we find that the loss-optimal scale does not follow the head dimension. It sits at $s=16$ for 64- and 128-dimensional heads, from 25M to 393M block parameters, across model shapes, contexts of 512 to 8K tokens and vocabularies of 6 to 32K tokens, on text and RNA, with one slight exception, and moves one step sharper by 32K tokens. The canonical scale therefore pays a penalty set by the head dimension: a fifth of a percent of the loss at $D=128$ and one percent at $D=64$, still paid at 864M block parameters, and four to five times larger at 32K tokens. Under $\sqrt{D}$, a wide network with large heads beats a deep one with small 
    
[^17]: WalawAya：一种面向资源受限环境的端到端自动语音识别框架，用于设备端检测《古兰经》诵读及泰吉维德错误

    WalawAya: A Resource-Constrained End-to-End ASR Framework for On-Device Detection of Quranic Recitation and Tajweed Errors

    [https://arxiv.org/abs/2612.29162](https://arxiv.org/abs/2612.29162)

    该论文提出了WALAWAYA，一个免费的离线端到端语音识别框架，通过在预训练Whisper-tiny模型上微调得到的转录基础模型与泰吉维德标注模型，实现了在移动设备上近实时检测《古兰经》诵读及泰吉维德规则错误。

    

    依据正确的《古兰经》诵读规则（泰吉维德，Tajweed）准确诵读《古兰经》是全世界穆斯林的一项基本宗教实践。然而，许多学习者缺乏合格教师的指导，而现有的数字工具往往难以检测细微的发音和泰吉维德相关错误。我们提出了WALAWAYA，这是一款免费的离线移动应用程序，可进行设备端诵读评估，以接近实时的速度检测并报告诵读错误。WALAWAYA采用了一种新颖的端到端、说话人无关的框架，包含两个模型：（1）用于准确转录的基础模型，基于477.68小时的诵读录音训练而成；（2）构建于基础模型之上的泰吉维德模型，用于识别和标注泰吉维德规则，基于涵盖《古兰经》最后一卷的24.4小时标注诵读录音训练而成。两个模型均从预训练的Whisper-tiny检查点出发，使用25位专业诵读者的录音进行微调。基础模型实现了字符错误率（CER）……（摘要原文在此处截断）

    arXiv:2612.29162v1 Announce Type: new  Abstract: Accurate recitation of the Quran in accordance with the rules of correct Quranic recitation (Tajweed) is a fundamental practice for Muslims worldwide. Yet, many learners lack access to qualified instructors, and existing digital tools often struggle to detect subtle pronunciation and Tajweed-related errors. We present WALAWAYA, a free offline mobile application for on-device recitation assessment that detects and reports recitation errors in near-real-time. WALAWAYA uses a novel end-to-end speaker-independent framework comprising two models: (1) a base model for accurate transcription, trained on 477.68 hours of recitations, and (2) a Tajweed model built on the base model to identify and annotate Tajweed rules, trained on 24.4 hours of annotated recitations covering the final Quranic volume. Both models are fine-tuned from a pretrained Whisper-tiny checkpoint using recordings from 25 professional reciters. The base model achieves a CER o
    
[^18]: MIRA-MINT：一个用于生成和检查STEM教学材料的德语基准

    MIRA-MINT: A German Benchmark for Generating and Checking STEM Teaching Material with Language Models

    [https://arxiv.org/abs/2612.29149](https://arxiv.org/abs/2612.29149)

    本文提出了MIRA-MINT，一个面向德语7-10年级STEM教学材料的开放基准，通过280个经审查的题目和五种任务类型，借助经过验证的评审模型小组系统地评估了十个语言模型生成和检查教学材料的能力。

    

    语言模型越来越多地被用于创建和修改教学材料，人们常常笼统地声称AI会犯错。然而，其犯错频率取决于模型及其配置，而由此产生的材料质量很少被系统地衡量，尤其是在德语领域。本文提出了MIRA-MINT，这是一个开放基准，包含280个经过审查的题目，涵盖7至10年级的数学、物理、化学和生物。五种任务类型包括：创建学习任务、解释概念、诊断学生误解、检测教科书段落中的错误或过时陈述，以及判断任务是否符合学习目标。开放式输出由来自不同提供商的三个评审模型组成的小组根据题目特定标准进行评分；该评审小组通过与人类评分的对比以及错误注入测试进行了验证。在无法访问外部来源的条件下，对十个模型进行了评估，其中包括运行于……（原文在此处截断）

    arXiv:2612.29149v1 Announce Type: new  Abstract: Language models are increasingly used to create and revise teaching material, and it is often claimed in general terms that AI makes mistakes. How often it does, however, depends on the model and its configuration, and the quality of the resulting material is rarely measured systematically, especially in German. This paper presents MIRA-MINT, an open benchmark of 280 reviewed items for mathematics, physics, chemistry and biology in grades 7 to 10. Five task types cover creating learning tasks, explaining concepts, diagnosing student misconceptions, detecting false or outdated statements in textbook passages, and judging whether a task matches a learning objective. Open-ended outputs are scored by a panel of three judge models from different providers against item-specific criteria; the panel is validated against human ratings and an error-injection test. Ten models are evaluated without access to external sources, from models running on 
    
[^19]: ClinTRACE：随证据累积评估临床推理的基准测试

    ClinTRACE: Benchmarking Clinical Reasoning as Evidence Accumulates

    [https://arxiv.org/abs/2612.29148](https://arxiv.org/abs/2612.29148)

    ClinTRACE是一个基于真实病例多专家实时讨论构建的纵向临床推理基准，通过时间对齐的轨迹将各阶段可用证据与专家推理相联系，用于评估大语言模型随证据累积动态推理和调整假设的能力。

    

    arXiv:2612.29148v1 公告类型：新 摘要：AI辅助的临床决策支持要求大语言模型（LLM）能够随着证据的累积进行推理和决策，而不仅仅是预测最终诊断。然而，现有的基准测试很少提供与每个阶段可用证据相对应的专家推理轨迹，这使得评估模型如何推理并适应新信息变得困难。为了填补这一空白，我们推出了ClinTRACE，这是一个基于真实病例多专家实时讨论构建的纵向临床推理基准。与回顾性的理由说明不同，这些讨论捕捉了医生在后续检查结果揭示之前的推理过程，为评估临床推理如何随时间演变提供了直接的参考。借助由医生共同设计的分类体系和经过审核的数据提取流程，我们将这些讨论结构化为时间对齐的轨迹，将可用证据与专家的解读、假设的更新等联系起来。

    arXiv:2612.29148v1 Announce Type: new  Abstract: AI-assisted clinical decision support requires large language models (LLMs) to reason and make decisions as evidence accumulates, rather than merely predict final diagnoses. However, existing benchmarks rarely provide expert reasoning traces aligned with the evidence available at each stage, making it difficult to assess how models reason and adapt to new information. To address this gap, we introduce ClinTRACE, a longitudinal clinical reasoning benchmark built from live, multi-expert discussions of real-world cases. Unlike retrospective rationales, these discussions capture physicians' reasoning before subsequent findings are revealed, providing a direct reference for evaluating how clinical reasoning evolves over time. Using a physician co-designed taxonomy and an audited data-extraction pipeline, we structure these discussions into time-aligned trajectories that link available evidence to expert interpretations, hypothesis updates, an
    
[^20]: Recurva：通过嵌套循环实现显式递归自我改进

    Recurva: Explicit Recursive Self-Improvement via Nested Loops

    [https://arxiv.org/abs/2612.29132](https://arxiv.org/abs/2612.29132)

    Recurva 提出了一个与算法无关的嵌套循环协议及配套基础设施，通过分层封装自我改进循环、并将方法可见反馈与密封保留评估分离，使递归自我改进（RSI）的改进效应变得显式、可归因且可审计。

    

    递归自我改进（RSI）有望构建出不仅能提升任务性能、还能强化其自身改进机制的人工智能系统。然而在实践中，这种递归效应很少是显式的：仅凭任务收益无法区分“更好的系统”与“更好的改进者”；当系统状态、任务和预算各不相同时，收益难以归因；而且优化过程中所消耗的反馈可能会掩盖糟糕的泛化能力。我们提出了 Recurva，一个用于设计、执行、调试和审计 RSI 算法的基础设施。其核心是一个与具体算法无关的嵌套循环协议：每一层封装一个自包含的自我改进循环，而其外层则负责优化位于其下方的改进机制，并通过实际执行该内层循环来评估每个候选方案。Recurva 通过模块化的循环层来实现这一协议，将方法可见的反馈（X）与密封的保留评估集（Y）相分离，并对……（摘要原文在此处截断）

    arXiv:2612.29132v1 Announce Type: new  Abstract: Recursive self-improvement (RSI) promises AI systems that strengthen not only their task performance, but also the mechanism that produces subsequent improvements. In practice, however, this recursive effect is rarely explicit: task gains alone cannot distinguish a better system from a better improver, gains are hard to attribute when system states, tasks, and budgets vary, and feedback consumed during optimization can mask poor generalization. We introduce Recurva, an infrastructure for designing, executing, debugging, and auditing RSI algorithms. At its core is an algorithm-independent nested-loops protocol: each layer encapsulates a self-contained self-improvement loop, while an outer layer optimizes the improvement mechanism beneath it and evaluates each candidate by executing that inner loop. Recurva realizes this protocol through modular loop layers that separate method-visible feedback (X) from sealed held-out evaluation (Y), pair
    
[^21]: 人工智能助手与医生人工检索国家及地方临床指南的对比（Clinical Arena）：随机交叉研究

    Artificial intelligence assistant versus manual search of national and local clinical guidelines by doctors (Clinical Arena): randomised crossover study

    [https://arxiv.org/abs/2612.29127](https://arxiv.org/abs/2612.29127)

    这项随机交叉研究发现，相比人工检索临床指南，使用可自动检索并引用指南的AI助手能显著加快医生回答临床问题的速度，且准确性不劣于人工检索。

    

    目的：评估一种能够检索国家和地方临床指南的人工智能（AI）助手，与医生人工检索相同指南相比，对医生回答临床问题在速度、准确性和安全性方面的效果。设计：基于书面临床情景案例的随机、平衡交叉研究。研究环境：在线进行，英国，2026年8月至11月。参与者：156名执业医生（60名全科医生、68名全科医学培训生、28名其他专科医生）。干预措施：每位医生被分配六个临床情景案例：三个使用可检索并引用指南的大语言模型助手作答，另外三个匹配案例通过人工检索相同指南作答。主要结局指标：答题时间（主要指标）；准确性（评分0至2分，非劣效性界值为比值比0.67）、安全性和自信心。评分者对研究分组设盲。结果：医生共给出842份答案；计时器故障导致……（摘要内容在此截断）

    arXiv:2612.29127v1 Announce Type: cross  Abstract: Objective: To evaluate the effect of an artificial intelligence (AI) assistant that retrieves national and local guidelines, compared with manual search of the same guidelines, on the speed, accuracy and safety of doctors' answers to clinical questions. Design: Randomised, counterbalanced crossover study using written clinical vignettes. Setting: Online, United Kingdom, August to November 2026. Participants: 156 practising doctors (60 general practitioners, 68 general practice trainees, 28 in other specialties). Interventions: Each doctor was assigned six vignettes: three with a large language model assistant that retrieved and cited the guidance, and three matched vignettes by manual search of the same guidance. Main outcome measures: Time to answer (primary); accuracy (scored 0 to 2, non-inferiority margin odds ratio 0.67), safety and confidence. Markers were masked to study arm. Results: Doctors gave 842 answers; a timer fault left 
    
[^22]: 量化连续用户记忆中的模态贡献

    Quantifying Modality Contribution in Continuous User Memory

    [https://arxiv.org/abs/2612.29118](https://arxiv.org/abs/2612.29118)

    该论文量化了屏幕像素、OCR文本、无障碍树和交互元数据四种桌面模态对持久用户记忆表征的贡献，并提出了将互补的模态特定信息整合为紧凑且计算高效记忆的方法。

    

    个性化桌面智能体必须将用户活动的连续多模态轨迹转化为一种记忆，该记忆既要包含足够有用的信息以供检索，又要随时间推移保持紧凑。然而，目前仍不清楚哪些观测模态能够捕获最有用的用户知识、这些模态之间如何互补，以及重复观测应如何合并而不丢失有意义的更新或重复出现的行为模式。我们的工作量化了不同模态对持久记忆表征的贡献，并提出了将互补的模态特定信息整合为紧凑且计算高效的多模态组合的方法。我们分别单独及组合评估了四种桌面模态：屏幕像素、OCR文本、无障碍树和交互元数据。此外，我们还比较了四种命题合并策略，用于减少冗余、纳入时间信息并控制……

    arXiv:2612.29118v1 Announce Type: new  Abstract: Personalized desktop agents must transform continuous, multimodal traces of user activity into a memory that contains enough useful information for retrieval while remaining compact over time. However, it remains unclear which observation modalities capture the most useful user knowledge, how complementary those modalities are, and how repeated observations should be consolidated without losing meaningful updates or recurring behavior. Our work quantifies how different modalities contribute to persistent memory representations and proposes methods for consolidating complementary modality-specific information into a compact and compute-efficient combination of modalities. We evaluate four desktop modalities: screen pixels, OCR text, accessibility trees, and interaction metadata, individually and in combinations. We additionally compare four proposition-merging strategies that reduce redundancy, incorporate temporal information, and contro
    
[^23]: 基于知识的视觉问答中的置信度估计研究

    On Confidence Estimation in Knowledge-Based Visual Question Answering

    [https://arxiv.org/abs/2612.29107](https://arxiv.org/abs/2612.29107)

    提出了Dual，一种基于冻结视觉语言模型隐藏状态、结合图像遮蔽与检索上下文扰动训练的轻量级MLP置信度估计器，在多个KB-VQA数据集上实现了显著优于现有最先进模型的置信度校准性能。

    

    视觉语言模型（VLM）日益被部署在智能眼镜、博物馆导览和教育工具等面向用户的应用中。尽管这些系统通过从外部知识库检索信息来试图使回答有据可依，但它们仍可能自信地生成错误信息。这依然是视觉问答（VQA）系统面临的一个关键挑战，因为不真实的回答可能传播错误信息并削弱用户信任。我们提出了Dual，一个基于MLP的轻量级置信度估计器，它在冻结的VLM隐藏状态上进行训练，并同时以图像和检索到的文本为基础。在训练过程中，探针看到的每个输入都是图像被涂黑的版本，以及检索上下文被移除或修改的版本。在三个VLM和三个KB-VQA数据集上，Dual在域内和域外都比最先进的模型具有显著更好的校准性能，并且从oracle上下文到无上下文的情形下具有最低的校准误差。

    arXiv:2612.29107v1 Announce Type: cross  Abstract: Vision-language models (VLMs) are increasingly deployed in user-facing applications such as smart glasses, museum guides, and educational tools. While these systems retrieve from external knowledge bases in an attempt to ground their responses, they can still confidently generate incorrect information. This remains a key challenge for visual question answering (VQA) systems, as untruthful responses can spread misinformation and erode user trust. We introduce Dual, a lightweight MLP-based confidence estimator trained on a frozen VLM's hidden states and grounded in both the image and the retrieved text. During training the probe sees each input with the image blacked out and with the retrieved context removed or modified. Across three VLMs and three KB-VQA datasets, Dual is significantly better calibrated than state-of-the-art models, on both in-domain and out-of-domain, and has the lowest calibration error from oracle context to no cont
    
[^24]: 是否适用？警务领域基于语言的AI评估的多方利益相关者视角

    Fit for Purpose? Multi-Stakeholder Perspectives on Evaluations of Language-Based AI in Policing

    [https://arxiv.org/abs/2612.29100](https://arxiv.org/abs/2612.29100)

    本研究通过组织警方、政府、民间社会和行业代表共同参与的多方利益相关者研讨会，首次系统探索了警务场景下ASR和LLM应用的评估需求，揭示了现有通用AI评估方法难以适配复杂警务领域的问题，为构建“适合用途”的警务AI评估框架提供了重要见解。

    

    英格兰和威尔士的警察部队正在快速构建和采购基于语言的人工智能（AI）系统，以期实现生产力提升。这些AI系统的不准确输出可能产生负面的现实影响，损害“同意式警务”模式。当前的自动语音识别（ASR）和大语言模型（LLM）评估难以很好地映射到复杂的警务领域，并会对整个司法系统产生级联效应。警方希望建立评估框架，以便深入了解基于语言的AI系统是否“适合用途”。我们于2025年11月召集了一场为期1.5天的多方利益相关者研讨会，参与者包括警方、政府、民间社会和行业代表，共同探讨两个ASR和两个LLM警务用例的评估要求。通过反身性主题分析，我们对研讨会数据进行了分析。我们的研究结果表明，尽管大多数技术问题（摘要在此处被截断）

    arXiv:2612.29100v1 Announce Type: new  Abstract: Police forces within England and Wales are building and procuring language-based artificial intelligence (AI) systems at pace, aiming for productivity gains. Inaccurate outputs from these AI systems can have negative real-world effects, damaging the model of policing-by-consent. Current automatic speech recognition (ASR) and large language model (LLM) evaluations do not map well to the complex policing domain, with cascading effects across the justice system. Police want to build evaluation frameworks that can provide insights into whether language-based AI systems are ``fit for purpose". We convened a multi-stakeholder 1.5 day workshop in November 2025 with police, government, civil society, and industry representatives to explore the evaluation requirements for two ASR and two LLM policing use cases. Through reflexive thematic analysis, we analysed the data from the workshop. Our findings show that while most of the technical concerns 
    
[^25]: 特异性还是通用性？在两种认知范式中定位大语言模型判断中的顺序效应

    Specific or Generic? Localising Order Effects in LLM Judgements Across Two Cognitive Paradigms

    [https://arxiv.org/abs/2612.29082](https://arxiv.org/abs/2612.29082)

    该研究通过相似性判断和陪审团决策两种认知范式，结合logit lens与激活补丁技术，定位大语言模型中顺序效应在网络中的产生位置，以区分模型是复现了人类特有的认知机制还是仅表现出通用顺序效应。

    

    大型语言模型被报告能够再现人类的认知偏差，但人们对它们“如何”做到这一点却知之甚少。我们通过顺序效应来研究这一问题：即当相同的信息以不同顺序呈现时，判断发生改变的情形。一个模型的行为若与人类的顺序效应相吻合，它可能是在进行某种类似人类机制的运算，也可能只是表现出与人类机制无关的通用顺序效应。我们考察了两个相互独立的范式：Tversky和Gati的相似性判断任务，其中当被比较的两个对象互换时，人类的评分会发生偏移；以及陪审团决策任务，其中相同的辩护证据会根据其之前出现的控方案件而提高或降低对有罪判定的信心。在四个开源权重模型上，我们直接从模型自身的评分分布测量这两种效应，然后使用logit lens和激活补丁技术探究这些效应在网络中的哪个位置产生。每个范式均配有一个（注：原文摘要在此处被截断）

    arXiv:2612.29082v1 Announce Type: new  Abstract: Large Language Models are reported to reproduce human cognitive biases, but far less is known about how. We study this question through order effects: cases where a judgement changes when the same information is presented in a different order. A model whose behaviour matches a human order effect may be computing something like the human mechanism, or may simply be exhibiting a generic order effect unrelated to it. We examine two independent paradigms: Tversky and Gati's similarity judgements, where human ratings shift when the two items being compared are swapped, and a jury decision-making task, where the same defence evidence raises or lowers confidence in guilt depending on the prosecution case that precedes it. Across four open-weight models we measure both effects directly from the models' own rating distributions, then use the logit lens and activation patching to ask where in the network they arise. Each paradigm is paired with a 
    
[^26]: daVinci-Searcher：以数据高效的方式激发深度研究能力

    daVinci-Searcher: Eliciting Deep Research Capabilities Data Efficiently

    [https://arxiv.org/abs/2612.29038](https://arxiv.org/abs/2612.29038)

    该论文提出daVinci-Searcher框架，通过基于Wikidata的可扩展任务合成与循环感知的轨迹过滤策略，证明仅用一小组高质量轨迹进行监督微调即可数据高效地激发强大的深度研究能力。

    

    深度研究智能体对于解决需要持续搜索和证据整合的复杂、信息密集型任务日益重要，而在合成轨迹上进行训练已使开源智能体取得了可与专有系统相媲美的性能。我们提出这样一个问题：仅通过监督微调，一小组高质量轨迹能否以数据高效的方式激发强大的深度研究能力？我们提出了daVinci-Searcher，它将可扩展的任务合成与轨迹选择相结合。我们基于Wikidata的流程构建具有挑战性且可验证的多实体问题，利用混淆实体和跨实体约束来控制难度并鼓励持续搜索。我们进一步识别教师轨迹中的循环推理现象，即过长的助手回合在无进展的情况下反复审视相同的假设。在外部裁判评估的支持下，我们的循环感知轨迹过滤……

    arXiv:2612.29038v1 Announce Type: new  Abstract: Deep research agents are increasingly important for solving complex, information-intensive tasks that require sustained search and evidence integration, and training on synthetic trajectories has enabled open-source agents to achieve performance competitive with proprietary systems. We ask: Can a small set of high-quality trajectories elicit strong deep research capabilities data efficiently through supervised fine-tuning alone? We introduce daVinci-Searcher, which combines scalable task synthesis with trajectory selection. Our Wikidata-based pipeline constructs challenging, verifiable multi-entity questions, using obfuscated entities and cross-entity constraints to control difficulty and encourage sustained search. We further identify looping reasoning in teacher trajectories, where excessively long assistant turns revisit the same hypotheses without progress. Supported by external judge evaluations, our loop-aware trajectory filtering 
    
[^27]: Usersonas：语言模型如何持有和使用关于用户的信息

    Usersonas: How Language Models Hold and Use Information About the User

    [https://arxiv.org/abs/2612.29034](https://arxiv.org/abs/2612.29034)

    该研究在开放权重语言模型中追踪用户信息从输入到回复的流动，发现模型对用户的显式描述与实际对待方式可能不一致——当系统提示信息与模型推断信息冲突时，模型的回答和回复会各自遵循不同的信息来源。

    

    经过训练后调整的语言模型被设计为扮演助手角色，但预训练模型可以同时扮演助手和用户。在后训练之后，助手仍会推断用户是谁——我们将这一角色称为“用户画像”——并据此调整其回应方式，因此模型如何接收和使用关于用户的信息决定了用户会受到怎样的对待。我们在开放权重模型中追踪了这些信息从用户话语和系统提示到助手回复的流动路径。我们发现模型可能以一种方式描述用户，却以另一种方式对待他们。就情感而言，模型被告知的用户信息与其从用户文字中推断的信息沿着部分分离的方向存在。当被告知的信息与推断的信息发生冲突时，模型的陈述可能遵循其中一方，而其回复却遵循另一方：当模型被告知用户是儿童而用户写作却像成年人时，模型在被直接询问时会称用户是成年人，但其回复却常常表现得像对待另一种身份的用户一样。

    arXiv:2612.29034v1 Announce Type: cross  Abstract: Post-trained language models are designed to play an assistant, but pre-trained models can play both assistant and user. After post-training, the assistant still infers who the user is, a character we call the usersona, and shapes its messages to them, so how the model takes in and uses information about the user determines how a user is treated. We trace this information from the user's words and the system prompt into the assistant's reply in open-weight models. We find that the model can describe a user one way and treat them another. For emotions, what the model is told about the user and what it infers from the user's writing lie along partly separate directions. When what the model is told conflicts with what it infers, its statements can follow one while its replies follow the other: told that a user is a child while the user writes like an adult, the model says the user is an adult when asked directly, yet often replies as if t
    
[^28]: 基于SubtleLens的智能体行为感知：面向双人互动中非语言变化的评测框架演进

    Agentic Behavioral Perception with SubtleLens: Evolving Harnesses for Nonverbal Shifts in Dyadic Interaction

    [https://arxiv.org/abs/2612.29005](https://arxiv.org/abs/2612.29005)

    该论文提出“智能体行为感知”新范式，构建了双人视频多模态引擎DyadKit与受控测试平台SubtleLens，将非语言变化的捕捉建模为主动式、语境化的探究过程，并揭示无引导的大模型智能体远比人类更容易遗漏双人互动中细微的非语言变化。

    

    在面对面交谈中，未言明的含义常常通过转瞬即逝的非语言变化显现：即在双人语境下，视觉或声音短暂地偏离个人基线。先前的范式将行为视为固定标签的片段分类或通用视频问答，忽略了双人互动。我们提出了智能体行为感知，将行为观察构建为对完整双人互动流的主动式、基于语境的探究。我们构建了DyadKit——一个面向双人视频的多模态提取与查询引擎，以及SubtleLens——一个用于评测框架演进的受控测试平台。在留出对话上对多种低成本前沿大语言模型的实验中，我们的研究揭示了一致的规律：无引导的智能体与同伴模型的一致性远高于与人类的一致性，遗漏了大多数人类能察觉的变化；在没有引导的情况下提供全部多模态信号，无法比仅使用视频带来归因性能的提升，而仅凭动作线索仍能保留大部分视频时间点召回率。在受控演化条件下，一个编辑器共同演化……（原文摘要在此处被截断）

    arXiv:2612.29005v1 Announce Type: new  Abstract: In face-to-face conversation, unspoken meaning often surfaces through fleeting nonverbal shifts: brief visual or vocal departures from personal baselines in dyadic context. Prior paradigms treat behavior as fixed-label clip classification or generic video QA, missing dyadic interaction. We introduce Agentic Behavioral Perception, framing behavioral observation as active, context-grounded investigation over full dyadic streams. We build DyadKit, a multimodal extraction and query engine for dyadic video, and SubtleLens, a controlled testbed for harness evolution. Across cost-efficient frontier LLMs on held-out dialogues, our study reveals consistent patterns. Unguided agents agree far more with peers than with humans, missing most human shifts. Exposing all multimodal signals without guidance fails to lift attribution over video alone, while motion cues alone still keep most video timing recall. Under controlled evolution, an editor co-evo
    
[^29]: 在单台笔记本电脑上的Bilge-9B：一个土耳其语基础语言模型与Gemma-2-9b及Qwen3-8B的本地评估

    Bilge-9B on a Single Laptop: A Local Evaluation of a Turkish Base Language Model against Gemma-2-9b and Qwen3-8B

    [https://arxiv.org/abs/2612.28947](https://arxiv.org/abs/2612.28947)

    本研究在单台64GB内存的笔记本电脑上，用统一的固定协议评估了开源土耳其语基础模型Bilge-9B，证明其在土耳其语语法、近期文本预测和分词效率上均优于同规模的Gemma-2-9b和Qwen3-8B-Base。

    

    Bilge-9B-Base 是 TÜBİTAK BİLGEM 于2026年12月发布的一个开放权重的土耳其语基础模型，其开发者并未在模型卡片上公布基准测试分数背后的评估协议。我们在一台配备64GB统一内存的笔记本电脑上对该模型进行评估，并在同一固定协议下将其与两个同等规模的基础模型 Gemma-2-9b 和 Qwen3-8B-Base 进行比较。评估涵盖十项多项选择题任务（共9,071个条目）、来自 TurBLiMP 的2,400个最小对立对，以及511,026个字符的土耳其语文本。Bilge-9B 在土耳其语语法方面（TurBLiMP 上达95.4%）、在对近期土耳其语文本的预测方面（每字符0.671比特）以及在分词器效率方面（每单词1.55个词元）均取得了三个模型中的最佳结果。在我们为本研究编写的两个关于土耳其文化和谚语的小型问题集上，它也获得了最高的准确率，尽管其相对 Gemma-2-9b 的优势在统计上并不显著。

    arXiv:2612.28947v1 Announce Type: cross  Abstract: Bilge-9B-Base is an open-weight Turkish base model that T"UB.ITAK B.ILGEM released in December 2026, and its developers have not published the protocol behind the benchmark scores on its model card. We evaluate the model on one laptop with 64 GB of unified memory and compare it with two base models of the same size, Gemma-2-9b and Qwen3-8B-Base, under one fixed protocol. The evaluation covers ten multiple-choice tasks with 9,071 items, 2,400 minimal pairs from TurBLiMP, and 511,026 characters of Turkish text. Bilge-9B obtains the best result of the three models in Turkish grammar (95.4% on TurBLiMP), in the prediction of recent Turkish text (0.671 bits per character), and in tokenizer efficiency (1.55 tokens per word). It also has the highest accuracy on two small question sets on Turkish culture and proverbs that we wrote for this study, although its margin over Gemma-2-9b on these sets is not statistically significant. Gemma-2-9b is 
    
[^30]: 基于稀疏词元信息量的扩散语言模型幻觉检测

    Hallucination Detection in Diffusion Language Models via Sparse Token Informativeness

    [https://arxiv.org/abs/2612.28946](https://arxiv.org/abs/2612.28946)

    该论文发现了扩散语言模型中的“早期事实承诺”现象——事实性回答比幻觉回答更早揭示关键答案信息，据此提出通过稀疏词元信息量来检测扩散语言模型幻觉的方法，无需额外的训练和轨迹建模。

    

    扩散大语言模型（DLMs）近年来已成为自回归大语言模型的一种有前景的替代方案，然而扩散语言模型中的幻觉问题仍未得到充分研究，人们对于事实性错误如何在重新掩码过程中产生缺乏深入理解。现有的扩散语言模型专用检测器通过对选定的子轨迹或结构化词元交互使用监督模型来利用去噪轨迹，这引入了额外的训练开销和轨迹建模工作。在本工作中，我们首先在LLaDA中识别出一种“早期事实承诺”现象，即事实性回答往往比幻觉回答更早地揭示定义答案的关键信息。这表明与事实性相关的证据集中于特定的承诺事件，而非均匀地分布在去噪轨迹上。为了捕捉这种结构，我们将每个中间状态分解为掩码区域和已生成区域，并追踪未解决部分的预测不确定性。

    arXiv:2612.28946v1 Announce Type: cross  Abstract: Diffusion large language models (DLMs) have recently emerged as a promising alternative to autoregressive LLMs, yet hallucination in DLMs remains underexplored, with limited understanding of how factual errors emerge during the remasking process. Existing DLM-specific detectors exploit denoising trajectories through supervised models over selected sub-traces or structured token interactions, introducing additional training and trajectory modeling. In this work, we first identify an early factual commitment phenomenon in LLaDA, where factual responses tend to reveal answer-defining information earlier than hallucinated responses. This suggests that factuality-related evidence is concentrated in particular commitment events rather than distributed uniformly across the denoising trajectory. To capture this structure, we decompose each intermediate state into masked and generated regions and track predictive uncertainty over the unresolved
    
[^31]: InMem：你的视觉语言模型在流式视频中已经知道该记住什么

    InMem: Your VLM Already Knows What to Remember in Streaming Video

    [https://arxiv.org/abs/2612.28931](https://arxiv.org/abs/2612.28931)

    提出InMem框架，利用冻结视觉语言模型的前向表示在流式传输中检测事件边界并构建紧凑事件块记忆，在查询时通过积分梯度归因选取关键证据并以高分辨率复核，实现高效的流式视频理解。

    

    流式视频理解需要在未知未来查询的情况下保留视觉历史，并在查询到来时识别相关证据。我们提出了InMem，一个利用冻结的回答模型的前向表示来组织历史、并利用反向预测信号来指导证据选择的框架。在流式传输过程中，InMem在解码器隐藏状态中检测事件转换，并将帧分组为带有紧凑低分辨率缓存的事件块。在查询时，积分梯度估计每个块对答案预测的贡献，并在固定的视觉token预算下指导选择。对于多选题查询，跨候选答案的归因差异会偏向于能够区分竞争性假设的块。随后，同一个模型以更高的空间分辨率和更密集的时间采样重新审视选定的源帧，以确认或修正其初步预测。InMem由此将紧凑记忆与精细的证据选择相结合……

    arXiv:2612.28931v1 Announce Type: cross  Abstract: Streaming video understanding requires retaining visual history before future queries are known and identifying relevant evidence once they arrive.We present \textbf{InMem}, a framework that uses a frozen answering model's forward representations to organize history and backward prediction signals to guide evidence selection.During streaming, InMem detects event transitions in decoder hidden states and groups frames into event blocks with compact low-resolution caches.At query time, integrated gradients estimate each block's contribution to answer predictions and guide selection under a fixed visual token budget.For multiple-choice queries, attribution differences across candidate answers favor blocks that distinguish competing hypotheses.The same model then revisits selected source frames at higher spatial resolution with denser temporal sampling to confirm or revise its preliminary prediction.InMem thus couples compact memory with de
    
[^32]: 毫秒级精度：单CPU核心上基于记忆与神经网络的混合下一词元预测

    Accuracy within a Millisecond: Hybrid Memory-Based and Neural Next-Token Prediction on One CPU Core

    [https://arxiv.org/abs/2612.28930](https://arxiv.org/abs/2612.28930)

    该论文提出一种融合决策树记忆、最近邻搜索记忆与小型神经网络的混合系统，在单个CPU核心上以每词元0.76毫秒、48毫焦耳的代价实现了0.333的下一词元预测准确率，超越了同一transformer的普通语言模型运行方式以及参数量大五倍的模型。

    

    我们探究了当下一个词元预测器在单个CPU核心上每个词元最多花费一毫秒时，能够达到怎样的准确率。我们的答案是一个由两个记忆模块和一个非常小的神经网络组成的混合系统。第一个记忆模块是一个基于前四个词元的决策树。第二个是对一个冻结的1400万参数transformer的8370万个隐状态进行最近邻搜索，每个隐状态都与紧随其后的词元一同存储。transformer的输出层仅应用于这两个记忆模块提出的几十个候选词元上。在单核心上进行端到端计时，该混合系统预测下一个词元的准确率为0.333，耗时0.76毫秒，能耗为每词元48毫焦耳。同一个transformer作为普通语言模型运行时，准确率为0.251，耗时1.19毫秒，能耗74毫焦耳；一个参数量为其五倍的模型准确率为0.295，耗时7.8毫秒。使用训练好的筛选模型对该transformer的输出层进行限制则速度更快，为0.42毫秒，但其准确率无法超过普通模型（0……

    arXiv:2612.28930v1 Announce Type: new  Abstract: We ask how accurate a next-token predictor can be when it may spend at most one millisecond per token on a single CPU core. Our answer is a hybrid of two memories and a very small neural network. The first memory is a decision tree over the four preceding tokens. The second is a nearest-neighbour search over 83.7 million hidden states of a frozen 14-million-parameter transformer, each stored with the token that followed it. The transformer's output layer is applied only to the few dozen candidate tokens that the memories propose. Timed end to end on one core, the hybrid predicts the next token with an accuracy of 0.333 at 0.76 ms and 48 mJ per token. The same transformer run as a plain language model reaches 0.251 at 1.19 ms and 74 mJ; a model five times its size reaches 0.295 at 7.8 ms. Restricting that transformer's output layer with a trained screening model is faster still, 0.42 ms, but cannot be more accurate than the plain model (0
    
[^33]: 爱丽丝化项目技术报告：构建 ALICE——一个具备长期记忆与富有表现力语音的模块化全双工 AI 伴侣

    Project Alicization Technical Report: Building ALICE, a Modular Full-Duplex AI Companion with Long-Term Memory and Expressive Speech

    [https://arxiv.org/abs/2612.28911](https://arxiv.org/abs/2612.28911)

    ALICE 是一个模块化全双工语音 AI 伴侣运行时，通过投机式语音草拟、话语权管控与长任务委托机制，在中断响应、工具调用和实时对话等多项基准上取得领先表现，同时支持长期记忆与富有表现力的语音。

    

    全双工语音智能体需要在亚秒级内处理用户中断，同时又要支持耗时数秒的推理与工具调用。爱丽丝化项目实现了 ALICE——一个模块化语音运行时：它以投机方式预先草拟语音，在用户让出话语权之前暂缓对外部系统的写入，并通过智能体客户端协议（ACP）将耗时较长的任务委托给 Claude Code 或 Codex 执行。在 Full-Duplex-Bench（FDB v1–v3）上，ALICE-Live 在中断响应（90.5%）、非流利指令工具调用 pass@1（72.0%）以及实时对话（4.212/5，官方 Gemini-2.5-Flash 评审）上取得了目前报告中的最高分数，并在已应答轮次上实现 0.589 秒的 p50 首音频延迟。开启思考模式后，它在 Big-Bench Audio 上得分 96.4%。在一次提交的试验中，将后端替换为 DeepSeek API 后，在全部 278 个 τ-Voice v1 任务上跨领域平均达到 83.4%。在离线场景下，加入 Qwen3-Omni-30B-A3B-Instruct 分支（ALICE-Omni）后，在 MMAU、MMAR 与 MMSU 上平均达 74.3%，并在 AudioMC 上达到 52.2%。ALICE Memory Fast 可在 CPU 上运行

    arXiv:2612.28911v1 Announce Type: cross  Abstract: Full-duplex voice agents need sub-second interruption handling alongside multi-second reasoning and tool use. Project Alicization implements ALICE, a modular voice runtime that drafts speech speculatively, holds external writes until the user yields the floor, and delegates longer jobs to Claude Code or Codex over the Agent Client Protocol (ACP).   On Full-Duplex-Bench (FDB v1-v3), ALICE-Live achieves the highest reported scores on interruption response (90.5%), disfluent tool pass@1 (72.0%), and live dialogue (4.212/5, official Gemini-2.5-Flash judge), with 0.589 s p50 first audio on answered turns. With thinking on, it scores 96.4% on Big-Bench Audio. Swapping in the DeepSeek API for one submitted trial averages 83.4% across domains on all 278 $\tau$-Voice v1 tasks. Offline, adding a Qwen3-Omni-30B-A3B-Instruct branch (ALICE-Omni) averages 74.3% across MMAU, MMAR, and MMSU and reaches 52.2% on AudioMC.   ALICE Memory Fast runs on CPU
    
[^34]: EnergyGradMem：学习用于测试时记忆写入的能量函数

    EnergyGradMem: Learning an Energy Function for Test-Time Memory Writing

    [https://arxiv.org/abs/2612.28909](https://arxiv.org/abs/2612.28909)

    本文提出 EnergyGradMem，通过从下游监督中学习与查询无关的能量函数来指导测试时记忆写入，在固定模型参数的前提下仅更新记忆状态，在多查询关联召回任务上取得了与基于重建方法相当的召回准确率。

    

    将上下文压缩到一个紧凑的记忆状态中，可以让语言模型在无需保留或重新处理原始上下文的情况下回答未来的查询。GradMem 通过对预先选定的固定上下文重建目标进行测试时优化来构建此类记忆。我们提出 EnergyGradMem，它转而从下游监督中学习一个与查询无关的能量函数。给定一个新的上下文，它仅通过更新记忆状态来最小化该能量，模型参数保持固定；随后的预测仅使用记忆状态和查询。在多查询关联召回任务上，基于学习能量的写入方式在多达 32 个键值对时达到了与重建方法相当的近乎完美的词元准确率，但固定步数训练在 64 个键值对时召回可靠性较低。我们分析了记忆状态上能量与下游损失的损失景观，以探究能量下降何时能改善检索。在训练期间采样 WRITE 步骤和学习率可以产生更平滑的（摘要原文在此处截断）

    arXiv:2612.28909v1 Announce Type: new  Abstract: Compressing context into a compact memory state lets a language model answer future queries without retaining or reprocessing the original context. GradMem constructs such memories by test-time optimization of a fixed context-reconstruction objective chosen a priori. We introduce EnergyGradMem, which instead learns a query-independent energy function from downstream supervision. Given a new context, it minimizes this energy by updating only the memory state, with model parameters fixed; subsequent predictions use only the memory state and query. On multi-query associative recall, learned-energy writing matches reconstruction's near-perfect token accuracy for up to 32 key--value pairs, but fixed-step training yields less reliable recall at 64 pairs. We analyze energy and downstream-loss landscapes over memory states to examine when energy descent improves retrieval. Sampling WRITE steps and learning rates during training produces smoother
    
[^35]: DiffContext：为风险可控的上下文压缩学习自适应预算

    DiffContext: Learning Adaptive Budgets for Risk-Controlled Context Compression

    [https://arxiv.org/abs/2612.28907](https://arxiv.org/abs/2612.28907)

    本文提出 DiffContext，一个风险可控的自适应上下文压缩控制器，它在不修改压缩器和任务模型的前提下，为每个输入动态选择保留预算，并通过在校准数据上按固定顺序测试候选策略，为总体危害率提供有限样本保证。

    

    上下文压缩可以降低语言模型的推理成本，但固定的保留预算可能会在某一个输入中丢弃关键证据，而在另一个输入中却保留冗余段落。我们提出了差异化上下文压缩，这是一种为每个输入选择预算的控制器，同时保持压缩器和任务模型完全冻结不变。我们将“危害”定义为相对于完整上下文推理，任务效用下降超过指定容差的情况。DiffContext 使用离线任务反馈来估计不同预算下的危害和 token 成本，并据此构建候选策略。随后，它按固定顺序在独立的校准数据上测试这些策略，如果没有策略通过检验，则回退到完整上下文。当校准输入是从部署分布中独立同分布采样时，该过程对总体危害率提供有限样本保证。在部署阶段，每个输入最多只需一次压缩器调用和一次任务模型调用。在十二个[摘要原文在此处被截断]

    arXiv:2612.28907v1 Announce Type: new  Abstract: Context compression can reduce language model inference costs, but a fixed retention budget may discard essential evidence in one input while retaining redundant passages in another. We introduce Differentiated Context Compression (DiffContext), a controller that selects a budget for each input while keeping the compressor and task model frozen. We define harm as a drop in task utility beyond a specified tolerance relative to full-context inference. DiffContext uses offline task feedback to estimate harm and token cost across budgets and construct candidate policies. It then tests the policies in a fixed order on independent calibration data, reverting to full context if none passes. When calibration inputs are sampled i.i.d. from the deployment distribution, this procedure provides a finite-sample guarantee on the population harm rate. At deployment, each input requires at most one compressor call and one task-model call. Across twelve 
    
[^36]: Chao Phraya ASR：基于公开数据的开放泰语与伊善语语音识别

    Chao Phraya ASR: Open Thai and Isan Speech Recognition from Public Data

    [https://arxiv.org/abs/2612.28904](https://arxiv.org/abs/2612.28904)

    本文提出Chao Phraya ASR，通过教师模型标签筛选与修正策略，在1.5万小时无人工转录的公开语音上微调开源泰语模型，将泰语字符错误率从14.55%降至12.80%，并将伊善方言识别错误率从7.44%大幅降至4.83%。

    

    我们介绍了Chao Phraya ASR，一个具有6.18亿参数的泰语语音识别模型。它是在15,074小时的公开语音数据上对开源泰语转导模型Pathumma ASR RNNT 0.6B进行微调得到的，其中大部分语音数据没有人工转录文本。当网络标签和机器标签与教师模型一致时予以保留，当两个教师模型一致时则予以替换，并对少数常见口语词的拼写进行了统一。最终发布的权重是初始模型与微调模型之间的插值，插值权重在开发集数据上选取。在贪婪解码下，该模型在六个公开泰语测试集上达到12.80%的加权字符错误率（CER），相比之下，初始模型为14.55%，在相同评分标准下使用束搜索的VISAI OpenSpeech为13.47%。大部分改进体现在会议语音和伊善方言上。在伊善语测试集上（其测试说话人也出现在我们所用的训练集划分中），CER从7.44%降至4.83%；我们的伊善语转录……

    arXiv:2612.28904v1 Announce Type: new  Abstract: We describe Chao Phraya ASR, a 618M-parameter speech recogniser for Thai. It is obtained by fine-tuning Pathumma ASR RNNT 0.6B, an open Thai transducer, on 15,074 hours of public speech, most of which comes without a human transcript. Web and machine labels are kept when they agree with a teacher model or replaced when two teachers agree, and the spelling of a few frequent colloquial words is unified. The released weights interpolate between the starting and the fine-tuned model, with the interpolation weight chosen on development data. With greedy decoding the model reaches a weighted character error rate (CER) of 12.80% on six public Thai test sets, against 14.55% for the starting model and 13.47% for VISAI OpenSpeech with beam search under the same scoring. Most of the improvement is on meeting speech and Isan dialect. On Isan, whose test speakers also appear in the training split we use, the CER falls from 7.44% to 4.83%; our Isan tr
    
[^37]: 面向编程代理的历史感知与范围受限的技能演化

    History-Aware and Scope-Constrained Skill Evolution for Coding Agents

    [https://arxiv.org/abs/2612.28888](https://arxiv.org/abs/2612.28888)

    该论文针对编程代理知识自我演化中因忽视更新历史与适用范围而导致的知识退化和跨仓库污染问题，提出了一种历史感知且范围受限的技能演化方法，使知识在受限范围内随代码仓库协同演化。

    

    基于大语言模型（LLM）的编程代理在自动化软件工程领域已取得显著进展，近期研究进一步使其能够从已完成的任务轨迹中积累可复用的知识。然而，随着代码仓库持续演化，积累的知识可能变得过时，甚至在新任务上误导代理，因此知识有必要随仓库一同演化。现有的知识自我演化方法通常仅基于知识的当前状态和新获取的经验来更新知识，既忽视了连续更新的历史，也忽视了知识保持适用的范围。这导致了知识退化问题，即反复更新使知识日益冗余或过于任务特定；以及跨仓库污染问题，即仓库特定的经验被不恰当地用于修改超出其适用范围的知识。为了解决这些局限性，我们提出……

    arXiv:2612.28888v1 Announce Type: new  Abstract: Large language model (LLM)-based coding agents have made substantial progress in automated software engineering, and recent studies further enable them to accumulate reusable knowledge from completed task trajectories. However, as code repositories continuously evolve, accumulated knowledge may become outdated or even mislead agents on new tasks, making it necessary for knowledge to evolve alongside the repository. Existing knowledge self-evolution methods typically update knowledge based on its current state and newly acquired experience, overlooking both the history of successive updates and the scope within which knowledge remains applicable. This leads to knowledge degeneration as repeated updates make knowledge increasingly redundant or overly task-specific, and cross-repository contamination as repository-specific experience is inappropriately used to modify knowledge beyond its applicable scope. To address these limitations, we pr
    
[^38]: SieveTok：面向批处理与在线工作负载的无状态、精确GPU分词器

    SieveTok: Stateless, Exact GPU Tokenization for Batch and Online Workloads

    [https://arxiv.org/abs/2612.28884](https://arxiv.org/abs/2612.28884)

    SieveTok提出一种无状态、逐位精确的GPU分词器，利用“超90%正则切分片段可单次查表直接命中词表”与“跳过合并操作”两项观察，在不改变token ID的前提下同时满足批量吞吐与在线低延迟需求。

    

    分词将UTF-8文本映射为LLM系统所消耗的token ID，覆盖从语料库流水线到前缀感知路由器、token索引的KV缓存以及长上下文预填充等环节。由于路由器和KV缓存会对这些ID进行哈希，分词器必须做到逐位精确，维持语料库规模的吞吐量，并快速编码兆字节级提示词。现有分词器无法同时满足这三项要求：快速的CPU引擎会占满主机内存通道、保留无上限的每工作线程缓存，且处理兆字节提示词时耗时数毫秒；而以往的GPU分词器要么改变正则切分方式（从而改变ID），要么因为命中与循环未命中共享同步步调的warp而比CPU更慢。我们提出SieveTok，一种无状态、逐位精确的GPU分词器，可同时服务批量任务与低延迟请求。SieveTok基于两个观察：超过90%的正则切分片段已是可通过单次查表命中的单个词表token，并且跳过合并操作可使GPU分词文本的速度提升三倍……

    arXiv:2612.28884v1 Announce Type: cross  Abstract: Tokenization maps UTF-8 text to the token IDs consumed by LLM systems, from corpus pipelines to prefix-aware routers, token-indexed KV caches, and long-context prefill. Because routers and KV caches hash these IDs, a tokenizer must be bit-for-bit exact, sustain corpus-scale throughput, and encode megabyte prompts quickly. Existing tokenizers miss this triad: fast CPU engines saturate host memory channels, keep unbounded per-worker caches, and take milliseconds on megabyte prompts, while prior GPU tokenizers either alter regex splitting (changing IDs) or run slower than CPUs because hits and looping misses share lockstep warps.   We present SieveTok, a stateless, bit-for-bit exact GPU tokenizer serving bulk batches and low-latency requests side by side. SieveTok builds on two observations: over 90% of regex-split pieces are already single vocabulary tokens found in one lookup, and skipping merges makes a GPU tokenize text three times fa
    
[^39]: Kwen：从后训练的Qwen到固定状态循环模型

    Kwen: From Post-Trained Qwen to Fixed-State Recurrence

    [https://arxiv.org/abs/2612.28848](https://arxiv.org/abs/2612.28848)

    该论文提出Kwen，通过将后训练的Qwen3.5教师模型转换为完全循环架构（用普通KDA替换GDN层、用循环状态容量翻倍的ES-KDA替换全注意力层），并借助教师参数迁移与监督微调，在保持固定大小循环状态的同时实现全注意力能力的恢复。

    

    全注意力机制使语言模型能够访问任意历史token，但其键值缓存会随上下文长度增长。Kimi Delta Attention（KDA）通过将键值对压缩到固定大小的循环状态中来避免这种增长，但在相关查询到来之前，后续更新可能会覆盖先前的关联，从而损害长程检索能力。我们提出Kwen（意为“在Qwen中重生的KDA”），一个通过转换后训练的Qwen3.5教师模型而得到的完全循环模型。Kwen将教师模型中的门控增量网络（GDN）层替换为普通KDA，并将教师模型中的全注意力层替换为扩展状态KDA（ES-KDA），使这些原注意力层的循环状态容量翻倍。我们迁移兼容的教师投影和GDN衰减参数，然后在教师监督下适配替换的混合器，最后对整个模型进行微调。状态扩展与参数迁移共同支持全注意力能力的恢复……（原文摘要在此处截断）

    arXiv:2612.28848v1 Announce Type: cross  Abstract: Full attention lets language models access any past token, but its key-value (KV) cache grows with context length. Kimi Delta Attention (KDA) avoids this growth by compressing key-value pairs into a fixed-size recurrent state, but later updates can overwrite earlier associations before a relevant query arrives, impairing long-range retrieval. We propose Kwen (KDA reborn in Qwen), a fully recurrent model obtained by converting post-trained Qwen3.5 teachers. Kwen replaces the teacher's Gated Delta Network (GDN) layers with ordinary KDA and the teacher's full-attention layers with expanded-state KDA (ES-KDA), doubling the recurrent state capacity at those former attention layers. We transfer compatible teacher projections and GDN decay parameters, then adapt the replacement mixers under teacher supervision before fine-tuning the full model. Together, state expansion and parameter transfer support capability recovery after full attention i
    
[^40]: 无日期但可断代：掩码债券市场新闻与LLM回测的局限

    Undated but Datable: Masked Bond-Market News and the Limits of LLM Backtests

    [https://arxiv.org/abs/2612.28838](https://arxiv.org/abs/2612.28838)

    该研究发现即使去除日期也无法消除LLM金融回测中的前视偏差——模型能从新闻内容推断出发表年份，且其预测准确率在正确断代文章上显著更高（81.2%对50.4%），据此建议按年份识别正确与否分层报告回测结果。

    

    限制金融新闻回测中前视偏差的常用方法是去除明确日期，但即使在去除日期的情况下，Claude Opus 5.5 在300篇市场评论上仍能以77.2%的平衡准确率预测10年期日本政府债券收益率的20天方向。为了查明哪些文章贡献了这一分数，我们在单独的请求中要求同一模型估计每篇掩码文章的发表时间。结果显示，对于Claude Opus 5.5，在其判断为正确年份的文章上平衡准确率为81.2%，而在判断为错误年份的文章上仅为50.4%；GPT-5.5 呈现出相同的模式，并且在使用更强掩码条件下，两个模型在221篇留出的美国国债评论上也表现出同样的现象。因此，我们建议在报告总体分数的同时，按模型是否正确识别发表年份来分层报告预测准确率。

    arXiv:2612.28838v1 Announce Type: cross  Abstract: A common way to limit look-ahead bias in financial news backtests is to remove explicit dates, but even with dates removed, Claude Opus 5.5 predicts the 20-day direction of the 10-year Japanese government bond yield with 77.2% balanced accuracy on 300 market commentaries. To see which articles account for this score, we ask the same model in a separate request to estimate when each masked article was published. For Claude Opus 5.5, balanced accuracy is 81.2% on articles it places in the correct year and 50.4% on those it places in the wrong year; GPT-5.5 shows the same pattern, and both models show it on 221 held-out U.S. Treasury commentaries under a stronger mask. We therefore recommend reporting forecast accuracy by whether the model identifies the publication year correctly, alongside the overall score.
    
[^41]: FaithProfile-Bench：面向推荐系统的LLM生成自然语言用户画像忠实度基准测试

    FaithProfile-Bench: Benchmarking Faithfulness in LLM-Generated Natural-Language User Profiles for Recommendation

    [https://arxiv.org/abs/2612.28814](https://arxiv.org/abs/2612.28814)

    提出FaithProfile-Bench——一个基于证据的基准，用于评估LLM生成的推荐系统用户画像的忠实度，首次区分静态描述忠实度与动态时间忠实度，并揭示现有忠实度评估器在此任务上迁移效果不佳。

    

    自然语言用户画像用于在基于大语言模型的推荐系统中总结用户的交互历史，但其质量通常仅通过下游效用进行间接评估，而未验证画像中的声明是否得到用户历史证据的支持，或是否准确捕捉了用户兴趣的演变过程。为填补这一空白，我们提出了FaithProfile-Bench，一个基于证据的画像忠实度评估基准。该基准包含由10个大语言模型在三个公开推荐数据集上生成的1,021个画像，并附带声明级别的证据标注、二元的画像级别标签，以及一个涵盖静态错误与时间扭曲的五分类体系。此外，该基准区分了“静态描述忠实度”与“动态时间忠实度”，从而支持细粒度的评估与诊断。实验表明，现有的代表性忠实度评估器在此设定下的迁移效果较差……

    arXiv:2612.28814v1 Announce Type: cross  Abstract: Natural-language user profiles summarize interaction histories in LLM-based recommender systems, but their quality is typically assessed only indirectly through downstream utility, without verifying whether profile claims are supported by user histories or accurately capture the evolution of user interests. To address this gap, we present \textbf{FaithProfile-Bench}, an evidence-grounded benchmark for evaluating profile faithfulness. It includes 1,021 profiles generated by 10 LLMs across three public recommendation datasets, along with claim-level evidence annotations, binary profile-level labels, and a five-category taxonomy covering static errors and temporal distortions. Moreover, the benchmark distinguishes \textit{static descriptive faithfulness} from \textit{dynamic temporal faithfulness}, enabling fine-grained evaluation and diagnosis. Experiments show that representative faithfulness evaluators transfer poorly to this setting, 
    
[^42]: 轨迹间依赖性限制了局部 dLLM 修复中的答案覆盖度

    Inter-Trajectory Dependence Limits Answer Coverage in Local dLLM Repair

    [https://arxiv.org/abs/2612.28808](https://arxiv.org/abs/2612.28808)

    该研究发现扩散大语言模型的顺序局部修复存在轨迹间依赖性，连续修复轮次生成的答案高度相关而非探索不同的答案状态，这限制了额外修复带来的性能提升。

    

    测试时计算扩展通过在推理阶段分配更多计算来提升大语言模型的性能。对于扩散大语言模型（dLLM），顺序修复提供了一种自然的实现方式：它迭代地对低置信度的 token 进行重新掩码并重新生成，同时保留周围已完成的生成内容。然而，额外的修复轮次往往只能带来有限的性能提升。虽然近期工作研究了单个轨迹内部的推理动态，但我们的关注点是轨迹间依赖性：即连续的修复候选是否探索了不同的答案状态。我们引入了一个诊断框架，该框架结合答案层面的指标、超参数扫描和重新掩码干预来刻画这种依赖性。我们在四个 dLLM 和三个可验证任务上评估了答案两两一致率、唯一答案数量、oracle pass@k 以及纠正/回归率。我们发现顺序局部修复产生了高度……（原文摘要在此处截断）

    arXiv:2612.28808v1 Announce Type: new  Abstract: Test-time compute scaling improves large language model performance by allocating more computation during inference. For diffusion large language models (dLLMs), sequential repair offers a natural instantiation: it iteratively remasks low-confidence tokens and regenerates them while retaining the surrounding completion. However, additional repair rounds often yield limited performance gains. While recent work has studied inference dynamics within individual trajectories, our focus is inter-trajectory dependence: whether successive repair candidates explore distinct answer states. We introduce a diagnostic framework that combines answer-level metrics, hyperparameter sweeps, and remasking interventions to characterize this dependence. We assess pairwise answer agreement, unique-answer counts, oracle pass@$k$, and correction/regression rates across four dLLMs and three verifiable tasks. We find that sequential local repair produces highly c
    
[^43]: 无损但无意义：多智能体大语言模型中潜在通信的诊断方法

    Lossless but Meaningless: A Diagnostic for Latent Communication in Multi-Agent LLMs

    [https://arxiv.org/abs/2612.28783](https://arxiv.org/abs/2612.28783)

    该论文提出潜在通道效用（LCU）诊断框架，以“香农无损并不等于可用信息”为核心原则，从因果消融、可解码性和注意力利用率三个探测角度系统检验多智能体大语言模型间潜在通信（KV 缓存、隐藏状态等）的真实效用，揭示其“无损却可能无意义”的本质。

    

    arXiv:2612.28783v1 公告类型：新论文 摘要：越来越多的研究工作让大语言模型（LLM）智能体通过潜在信号（如 KV 缓存、隐藏状态、嵌入向量或融合缓存）而非文本进行通信，并报告了相比基于文本的多智能体系统（MAS）和单一智能体的大幅速度提升与准确率增益。这一论证依赖于一种“无损”直觉：传递连续状态能够保留文本序列化所丢弃的信息，因此应当可以摆脱语言的信息瓶颈。我们追问：在匹配配置下，潜在通信是否真的能换来准确率提升。我们以一个可复用的诊断工具来回答这一问题——潜在通道效用（LCU），它通过 𝒱-可用信息 的视角读取三种探测手段（因果消融、可解码性与注意力利用率），并配套一条使上述直觉变得精确的简短原则：香农无损并不意味着可用信息。在四种通道类型、两个模型家族和七个任务上，LCU 揭示……（原文摘要至此被截断）

    arXiv:2612.28783v1 Announce Type: new  Abstract: A growing line of work lets large language model (LLM) agents communicate through latent signals such as KV-caches, hidden states, embeddings, or fused caches, rather than text, reporting large speedups and accuracy gains over text-based multi-agent systems (MAS) and single agents. The case rests on a "lossless" intuition: passing continuous state preserves information that text serialization discards, so it should escape the information bottleneck of language. We ask whether, under matched configurations, latent communication actually buys accuracy. We answer with a reusable diagnostic, Latent Channel Utility (LCU), which reads three probes (causal ablation, decodability, and attention utilization) through a $\mathcal{V}$-usable-information lens, together with a short principle that makes the intuition precise: Shannon-losslessness does not imply usable information. Across four channel types, two model families, and seven tasks, LCU rev
    
[^44]: 土耳其的事实核查：对机构实践与内容的大规模计算分析

    Fact-Checking in T\"urkiye: A Large-Scale Computational Analysis of Institutional Practices and Content

    [https://arxiv.org/abs/2612.28775](https://arxiv.org/abs/2612.28775)

    本研究对土耳其事实核查生态系统进行了大规模计算分析，比较了IFCN签署机构、非签署机构与国家运营机构在核查实践和内容上的系统性差异。

    

    事实核查正日益成为一项重要的公共利益实践，然而关于事实核查机构内容与实践的系统性证据仍然有限。本研究通过比较国际事实核查网络（IFCN）签署机构、非签署机构以及国家运营的打击虚假信息中心（DMM），并以英语IFCN和/或EFCSN成员作为参照组，对土耳其事实核查生态系统进行了考察，共使用136,688条声明级别的记录（其中18,576条为土耳其语）。研究将元数据分析与全文自然语言处理相结合，包括经过人工验证的多语言声明匹配和跨语言主题建模，考察了发布模式、核查结论、声明重叠度、主题、行动者、语言、语气以及核查深度等维度，并检验了在对主题和年份进行控制后各群体间的差异是否依然存在。研究发现，两个土耳其独立核查组织的议程大体相似，但在核查结论的实践上存在差异。

    arXiv:2612.28775v1 Announce Type: new  Abstract: Fact-checking is an increasingly prominent public-interest practice, yet systematic evidence on the content and practices of fact-checkers remains limited. This study examines the Turkish fact-checking ecosystem by comparing signatories of the International Fact-Checking Network (IFCN), non-signatories, and the state-run Centre for Countering Disinformation (DMM), with English-language IFCN and/or EFCSN members as a reference group, using 136,688 claim-level records (18,576 of them Turkish). Combining metadata analysis with full-text natural language processing, including manually validated multilingual claim matching and cross-lingual topic modelling, it examines publication patterns, verdicts, claim overlap, topics, actors, language, tone, and verification depth, and whether group differences persist after accounting for topic and year. The two Turkish independent groups share broadly similar agendas but differ in their verdict practic
    
[^45]: 额外的智能体能带来什么？单智能体与多智能体系统的受控比较

    What Do Additional Agents Buy? A Controlled Comparison of Single- & Multi-Agent Systems

    [https://arxiv.org/abs/2612.28759](https://arxiv.org/abs/2612.28759)

    在最新的大模型上，经过优化的单智能体系统在各项基准测试中持平或超越多智能体系统，且成本和延迟更低，表明多智能体架构在当前模型上未必带来优势。

    

    开发者应该优化单智能体系统（SAS）还是构建多智能体系统（MAS）？直觉上，额外的智能体通过专门化的工作流程和独立的上下文窗口，应当能够通过扩展测试时计算、分解子任务以及避免上下文污染来提升性能；我们探究一个经过优化的SAS能否在现代模型骨干上达到这些收益。我们使用Claude Sonnet 4.6和5、Gemini 3.8 Flash以及Qwen3-235B，在推理、业务自动化、文档研究和软件工程任务上对优化后的SAS与MAS进行了比较。在所测试的最新模型（Sonnet 5和Gemini 3.8 Flash）上，SAS在所有基准测试中持平或超越了每一个MAS，且通常成本更低（最多便宜三倍），中位延迟最多降低三倍。事实上，当优化器可以构建两者中的任意一种时，它会探索两种方案，但通常最终返回SAS，因为SAS候选方案得分最高。更普遍地说，在这些模型上，没有任何MAS能够超越……（摘要在此处被截断）

    arXiv:2612.28759v1 Announce Type: new  Abstract: Should developers optimize a single-agent system (SAS) or build a multi-agent system (MAS)? Intuition suggests that additional agents, through specialized workflows and separate context windows, should improve performance by scaling test-time compute, dividing subtasks, and avoiding context contamination; we ask whether an optimized SAS can match those gains on modern backbones. We compare optimized SAS and MAS across reasoning, business automation, document research, and software engineering tasks with Claude Sonnet 4.6 and 5, Gemini 3.8 Flash, and Qwen3-235B. With the newest models tested (Sonnet 5 and Gemini 3.8 Flash), SAS match or beat every MAS across our benchmarks, usually at lower cost (up to three times cheaper) and up to three times lower median latency. In fact, when an optimizer can build either, it explores both but usually returns a SAS, as SAS candidates score best. More generally, on these models, no MAS outperforms runn
    
[^46]: LAM-MathDiag：面向数学教育中基于证据的错误诊断的大型多模态模型

    LAM-MathDiag: A Large Multimodal Model for Evidence-Grounded Error Diagnosis in Math Education

    [https://arxiv.org/abs/2612.28730](https://arxiv.org/abs/2612.28730)

    本文提出了面向数学教育错误诊断的27B多模态模型LAM-MathDiag，并配套构建了六维18项标准的PRECDU评估框架与包含1,419份真实K-12学生作业的MathTrace基准，通过证据优先微调和本地化验证的强化学习，实现了基于手写证据的可验证错误定位与针对性教学反馈。

    

    多模态数学错误诊断与教学反馈对前沿大型语言模型而言仍具挑战性：尽管现有模型具备较强的解题准确率，但它们难以将错误定位落实到可见的手写作答与图表证据上、难以提供针对性的补救指导，也难以接受可验证的教学评估。为填补这些空白，我们提出了 PRECDU——一个包含六个维度、18 项评分标准并设有满分门槛的评估框架；MathTrace——一个包含 1,419 份真实 K-12 学生作业提交的多模态基准数据集；以及 LAM-MathDiag——一个专门用于数学错误诊断的 27B 多模态模型。LAM-MathDiag 结合了 Evidence-First SFT（证据优先的监督微调）以建立基于事实的五字段诊断模式；HG-PRECDU-GRPO 通过本地符号验证与评分标准验证（无需外部 API）来强化双重校验和可迁移的预防规则；以及 Harness-in-the-Loop Data RSI 在离线状态下挖掘并修复残余错误……（原文摘要在此处截断）

    arXiv:2612.28730v1 Announce Type: new  Abstract: Multimodal mathematical error diagnosis and instructional feedback remain challenging for frontier large language models: despite strong problem-solving accuracy, existing models struggle to ground error localization in visible handwritten work and diagrams, deliver targeted remediation, and undergo verifiable pedagogical evaluation. To address these gaps, we introduce PRECDU, a six-dimension, 18-criterion evaluation framework with full-score gates; MathTrace, a multimodal benchmark of 1,419 real-world K-12 student submissions; and LAM-MathDiag, a 27B multimodal model specialized for mathematical error diagnosis. LAM-MathDiag combines Evidence-First SFT to establish a fact-anchored five-field diagnostic schema, HG-PRECDU-GRPO to strengthen dual verification and transferable prevention rules via local symbolic and rubric verification without external APIs, and Harness-in-the-Loop Data RSI to mine and repair residual failures offline befor
    
[^47]: Duplex-Qwen3-4B：一种能边说话边倾听的全双工语言模型

    Duplex-Qwen3-4B: A Full-Duplex Language Model That Listens While It Speaks

    [https://arxiv.org/abs/2612.28729](https://arxiv.org/abs/2612.28729)

    提出了基于 Qwen3-4B 的全双工语言模型 Duplex-Qwen3-4B，以 80ms 帧为单位实时读取对方语音并输出词片段或静音，通过因子化输出头分离“何时说”与“说什么”，并利用从双方视角训练的合成对话数据（覆盖 397 种话轮转换案例）实现贴近真人交流的话轮转换行为。

    

    口语对话并不是简单的轮流接替序列。人们会在对方尚未说完时就开口，在被打断时停下，用“嗯哼”回应而不夺取话轮，并在句子未完成时等待对方的停顿。我们提出了 Duplex-Qwen3-4B，一个基于 Qwen3-4B-Instruct-2507 构建的全双工语言模型，以 80 毫秒为时钟周期运行。在每一帧中，它从对方读取一个 token（对方的话语在被听到时实时到达），同时写出一个自己的 token，可以是词片段或静音。一个因子化的输出头将“何时说话”与“说什么”分离开来。该模型在 4,237 段合成对话（共 65.8 小时）上训练，这些对话基于 397 种话轮转换案例注册表编写，经 TTS 合成语音并强制对齐，使每个词都带有时间戳；此外还包含 1,000 段合成碰撞对话。数据中的任何动作都不依赖于说话者当时尚未听到的词。每段对话都从双方视角进行训练，因此同一个检查点既可以扮演助手也可以扮演用户，两个……

    arXiv:2612.28729v1 Announce Type: new  Abstract: Spoken conversation is not a sequence of turns. People start before the other has finished, stop when they are interrupted, say "mm-hmm" without taking the floor, and wait through a pause when a sentence is unfinished. We present Duplex-Qwen3-4B, a full-duplex language model built from Qwen3-4B-Instruct-2507 that runs on an 80 ms clock. In every frame it reads one token from the other side, whose words arrive as they are heard, and writes one of its own, either a word piece or silence. A factored output head separates when to speak from what to say. The model is trained on 4,237 synthetic conversations (65.8 h) written from a registry of 397 turn-taking cases, spoken with TTS and force-aligned so that every word has a time, plus 1,000 synthetic collisions; no action in the data depends on words the speaker could not yet have heard. Every conversation is trained from both sides, so one checkpoint plays the assistant or the user, and two c
    
[^48]: 估计量对齐的自然语言假设发现：探究机器学习社区所认可的贡献

    Estimand-Aligned Natural-Language Hypothesis Discovery: Probing What the ML Community Recognizes as a Contribution

    [https://arxiv.org/abs/2612.28704](https://arxiv.org/abs/2612.28704)

    该论文提出了“估计量对齐的自然语言假设发现”框架，将假设筛选的统计目标与明确声明的研究设计对齐，并基于十年间会议投稿与同行评审数据构建测试平台，用以揭示机器学习社区（尤其在向LLM时代过渡的过程中）所认可的贡献特征。

    

    自然语言假设发现可以揭示文本中可解释的模式，但用于筛选这些假设的统计目标未必与研究者想要考察的总体层面的主张相一致。我们提出了“估计量对齐的自然语言假设发现”这一框架，其中由明确声明的研究设计来指导候选假设的评估与选择。文档级别的测量使谓词变得可检验，而带有不确定性的效应估计则在指定设计下量化了其支持程度。我们围绕机器学习社区构建了一个自然语言发现测试平台，利用了某宽泛范围会议十年来的公开投稿与同行评审数据，包括被接收和被拒绝的论文。我们利用该测试平台来研究机器学习社区认可什么为“贡献”。在向大语言模型时代过渡的进程中，我们的时间性分析表明，“促进后续研究”这一维度正在日益……（摘要原文在此处截断）

    arXiv:2612.28704v1 Announce Type: cross  Abstract: Natural-language hypothesis discovery can reveal interpretable patterns in text, but the statistical objectives used to select them may not align with the population claims researchers seek to investigate. We introduce estimand-aligned natural-language hypothesis discovery, a framework in which a declared research design guides candidate evaluation and selection. Document-level measurements make predicates testable, and effect estimates with uncertainty quantify their support under the specified design. We develop a testbed for natural-language discovery concerning the machine-learning community, drawing on a decade's worth of public submissions and peer reviews from a broad-scope venue, including accepted and rejected papers. We use this testbed to investigate what the machine-learning community recognizes as a contribution. Across the transition to the LLM era, our temporal analysis suggests that enabling further research is gaining 
    
[^49]: 大型语言模型能稳定一致地解读心理状态吗？使用“眼区读心测试”评估心理状态识别能力

    Do Large Language Models Read Mental States Consistently? Assessing Mental-State Recognition Using the Reading the Mind in the Eyes Test

    [https://arxiv.org/abs/2612.28693](https://arxiv.org/abs/2612.28693)

    该研究让21个大型语言模型五次独立作答“眼区读心测试”，发现尽管模型总分接近人类均值且运行稳定，但其在部分题目上答案不一致且错误具有系统性，表明接近人类的分数可能掩盖模型心理状态识别的不一致性。

    

    大型语言模型（LLM）在“眼区读心测试”（RMET）上的得分已达到或超过成人常模，但分数本身无法反映模型对每张人脸的回答是否一致。在这项心理学实验中，21个大型语言模型在默认设置下通过独立请求的方式对36道RMET题目各作答五次。结果显示，模型准确率接近已发表的成人均值（LLM为26.7，人类为26.2，满分36），且多次运行间保持稳定；然而，即使准确率相近，各模型仍有1.4%至33.3%的题目会改变答案。许多错误是系统性的：同时答错的模型有58%的概率选择同一个错误词（根据人类干扰项选择推算的预期值为43%），且这种一致性在同一家开发商的模型之间更为常见。共有11道题目无法通过人类题目的筛选标准，其中包括在人群中反复失效的五道题中的四道。接近人类的分数可能掩盖不一致的回答，这对宣称LLM具备类人心智状态解读能力的观点具有重要意义。

    arXiv:2612.28693v1 Announce Type: cross  Abstract: Large language models (LLMs) have scored at or above adult norms on the Reading the Mind in the Eyes Test (RMET), but a score cannot show whether a model answers each face consistently. In this psychological experiment, 21 LLMs answered the 36 RMET items five times each, in separate requests at default settings. Accuracy was near a published adult mean (26.7 for LLMs vs 26.2 for humans, of 36) and stable across runs, yet models changed answers on 1.4% to 33.3% of items, even at similar accuracy. Many errors were systematic: models that both erred chose the same wrong word 58% of the time (43% expected from people's foil choices), more often within than between developers. Eleven items would fail human item-selection criteria, including four of five that fail repeatedly in people. Near-human scores can mask inconsistent answers, which matters for claims of human-like mental-state reading in LLMs.
    
[^50]: 非玩家角色银行

    The Non-Player Character Bank

    [https://arxiv.org/abs/2612.28679](https://arxiv.org/abs/2612.28679)

    本文提出 NPCBank——一个用于构建动态游戏 NPC 的生态系统，通过将角色锚定于源证据的结构化对话案例数据、开放可查验标注的平台以及演示游戏，弥合“会说话的模型”与“活着的角色”之间的差距。

    

    无论多么精美，一个被设计出来的世界终究只是一份剧本。开放世界游戏通过叙事、美术和音乐实现了出色的沉浸感，但其中的居民仍然受限于预先编写的对话和关系分支。游戏玩家渴望更多：随机性、自由对话和动态关系。大语言模型已经开始松动剧本的束缚，但从“会说话的模型”到“活着的角色”之间，距离依然遥远。我们提出了非玩家角色银行，一个用于跨越这一距离的生态系统。NPCBank 数据将角色锚定于源证据，并将其转化为结构化的对话案例；NPCBank 网站使由此产生的角色、证据和评估契约可供公开查验与标注；NPCBank 实验室则提供了一个演示游戏，用于测试与基于模型的 NPC 的交互。NPCBank 建立在能力本体、基于契约的案例模式以及一个将源材料转化为……的构建智能体之上。

    arXiv:2612.28679v1 Announce Type: new  Abstract: A designed world, however beautiful, is still a script. Open-world games have mastered immersion through narrative, art, and music, yet their inhabitants remain bounded by authored conversations and relationship branches. Game players want more: randomness, free conversation and dynamic relationships. Large language models have begun to loosen the script, but between a model that talks and a character that lives, the distance is still wide. We present the Non-Player Character Bank (NPCBank), an ecosystem for crossing it. NPCBank Data grounds characters in source evidence and turns them into structured dialogue cases; NPCBank Web makes the resulting characters, evidence, and evaluation contracts open to inspection and annotation; and NPCBank Lab presents a demo game for testing interactions with model-based NPCs. NPCBank is based on a capability ontology, a contract-based case schema, and a construction agent that turns source material in
    
[^51]: 智能体数据集成：迈向理解智能体生成的代码

    Agentic Data Integration: Towards Understanding Agent-generated Code

    [https://arxiv.org/abs/2612.28639](https://arxiv.org/abs/2612.28639)

    本文提出 MaDI-Lens 方法，通过将智能体生成的数据集成代码分解为功能组件，帮助数据工程师理解智能体实现、尝试及放弃的数据集成技术，从而解决智能体生成流水线难以解释的问题。

    

    诸如 Claude Code 这样的编程智能体能够实现端到端的数据集成流水线，并针对特定的数据用例对其进行优化。我们在 MaDI-Bench 上的实验表明，智能体生成的流水线在性能上往往优于人类数据工程师设计的流水线。然而，这种性能优势是以可解释性为代价的：在我们的实验中，针对单个用例，智能体生成了约 900 行代码，分布在数十个文件中，且常常实现的是针对特定用例的既有数据集成技术的变体。这种编码风格和庞大的代码量使得人类数据工程师很难理解智能体究竟实现了哪些数据集成技术，以及在实现流水线的过程中尝试后又放弃了哪些技术。为了帮助数据工程师理解智能体生成的流水线，本文提出了 MaDI-Lens，这是一种将智能体生成的代码分解为功能组件的方法。

    arXiv:2612.28639v1 Announce Type: new  Abstract: Coding agents such as Claude Code can implement end-to-end data integration pipelines and optimize them for specific data use cases. Our experiments with MaDI-Bench showed that agent-generated pipelines often outperform pipelines designed by human data engineers. But the performance of agent-generated pipelines comes at the cost of explainability: For a single use case in our experiments, an agent produced around 900 lines of code across dozens of files, often implementing use-case-specific variants of established data integration techniques. The coding style and the sheer volume of code make it difficult for human data engineers to understand which data integration techniques the agent implemented and which techniques it tried and discarded in the process of implementing a pipeline. To support data engineers in understanding agent-generated pipelines, this paper presents MaDI-Lens, a method that decomposes agent-generated code into func
    
[^52]: 基底先于综合：作为智能体连续性的溯源类型化记忆——事实、抽象、观点与目标

    Substrate Before Synthesis: Facts, Abstractions, Perspectives, and Goals as a Provenance-Typed Memory for Agent Continuity

    [https://arxiv.org/abs/2612.28614](https://arxiv.org/abs/2612.28614)

    提出“基底先于综合”设计原则及 Proxiima 溯源类型化记忆模型（FAP+G），通过逐字保留事实并将结论锚定于证据，在上下文重置时保障智能体的记忆连续性，同时将提示长度从约4万 token 压缩至约2300个 token。

    

    当智能体的上下文被重置时，它应该保留什么？我们提出“基底先于综合”这一设计原则：逐字保留观察记录，并将每条结论与其证据相关联。Proxiima 在一个类型化记忆模型（FAP+G）中实现了该原则，该模型区分了被记录的事实、派生的抽象、带归属的观点与目标。我们测试了智能体检索事实的能力、抽象层是否有助于定位事实，以及在相关记录被移除后智能体仍会披露哪些内容。在 LongMemEval-S 和 LoCoMo 数据集上进行的 15 次预先设定的问答运行中，仅更换评判模型就使准确率产生 2.0-8.4 个百分点的变化。在 LoCoMo 上，我们的主要评判者在使用 20 个检索轮次时将 Haiku 5.5 评为 83.57%，而在使用完整带字幕转录文本时评为 75.06%。检索使平均提示长度从 40,620 个 token 降至 2,274 个 token。两条流水线使用了不同的提示，且词汇重叠类指标更偏向完整转录文本。（摘要原文在此处被截断）

    arXiv:2612.28614v1 Announce Type: new  Abstract: What should an agent keep when its context resets? We propose substrate before synthesis, a design principle that preserves observations verbatim and links each conclusion to its evidence. Proxiima implements this principle in a typed memory model (FAP+G) that distinguishes recorded Facts, derived Abstractions, attributed Perspectives, and Goals. We test how well agents retrieve Facts, whether Abstractions help locate them, and what agents still disclose after related records are removed.   Across 15 pre-specified question-answering runs on LongMemEval-S and LoCoMo, changing the judge alone shifted accuracy by 2.0-8.4 percentage points. On LoCoMo, our primary judge (Codex) scored Haiku 5.5 at 83.57% with 20 retrieved turns and 75.06% with the full captioned transcript. Retrieval reduced the mean prompt length from 40,620 to 2,274 tokens. The two pipelines used different prompts, and lexical overlap metrics favored the full transcript. Sw
    
[^53]: 混合语言模型如何利用注意力与循环状态实现上下文记忆

    How Hybrid Language Models Use Attention and Recurrent State for In-Context Memory

    [https://arxiv.org/abs/2612.28608](https://arxiv.org/abs/2612.28608)

    该研究通过对KV缓存、循环状态和卷积窗口分别进行干预，系统揭示了混合语言模型中softmax注意力负责精确事实检索、线性注意力循环状态承载全局上下文信息的记忆分工机制。

    

    混合语言模型将少量softmax注意力层（读取完整的KV缓存）与大量保持固定大小循环状态的线性注意力层相结合，并且在若干架构中还包含一个短因果卷积缓冲区（卷积窗口）。先前的缓存层面干预研究表明，注意力负责精确检索，而循环状态承载诸如输出语言等全局属性。我们通过分别对KV缓存、循环状态和卷积窗口进行干预来重新审视这一分工，研究对象包括：(i) 五个受控的1.3B研究系列模型，其24层中有0到8个softmax层；以及(ii) 来自Qwen3.5/3.6/3.8和Olmo-Hybrid系列的开放权重3:1混合模型（4B-35B）。在1.3B系列中，我们屏蔽了指向相关事实的直接注意力，并测量从供体上下文修补循环状态在多大程度上改变答案边界，扣除随机对照的影响并以纯线性注意力模型进行归一化。在所有五个系列中，该效应均低于……（摘要原文在此处截断）

    arXiv:2612.28608v1 Announce Type: new  Abstract: Hybrid language models pair a few softmax-attention layers (reading a full KV cache) with many linear-attention layers that keep a fixed-size recurrent state and, in several architectures, a short causal convolution buffer (the conv window). Prior cache-level interventions suggest that attention supports exact retrieval while the recurrent state carries global properties such as output language. We revisit this split by intervening on the KV cache, recurrent state, and conv window separately, in (i) five controlled 1.3B research series with 0-8 of 24 softmax layers and (ii) open-weight 3:1 hybrids from the Qwen3.5/3.6/3.8 and Olmo-Hybrid families (4B-35B).   In the 1.3B series, we mask direct attention to the relevant fact and measure how much patching the recurrent state from a donor context changes the answer margin, net of a random control and normalized by the pure linear-attention model. Across all five series, this effect falls bel
    
[^54]: 语言模型中上下文的维度代价

    The Dimensional Cost of Context in Language Models

    [https://arxiv.org/abs/2612.28600](https://arxiv.org/abs/2612.28600)

    该论文提出并测量了“上下文需求维度”——即在固定KL容差内保持下一词元分布所需的共享线性映射最小秩——发现跨9个系列的21个模型需要58-80%的最终层宽度，原因是各前缀的敏感方向不断变化，因此单凭低维结构无法决定保持预测所需的模型宽度。

    

    语言模型中存在低维结构这一事实本身，并不能决定需要多少模型宽度才能保持其预测；同样，窄子空间重建的失败也不能证明需要更多的方向。我们测量了在固定KL散度容差内能够保持下一个词元分布的共享线性映射的最小秩，并将其称为“上下文需求维度”。在来自九个模型系列的21个模型上，我们拟合的映射需要最终状态宽度的58-80%才能在不同前缀下保持预测，尽管每个前缀处的敏感性仅集中在少数几个方向上。这些敏感方向会随前缀的不同而变化，而中间层通常需要较少的宽度。然而，较小的子空间仍可能包含共享映射无法恢复的精确重建。我们还利用低秩预测来识别可能的下一个词元，然后使用原始状态来细化它们的概率。

    arXiv:2612.28600v1 Announce Type: cross  Abstract: Low-dimensional structure in language-model alone does not determine how much of a language model's width is needed to preserve its predictions. Nor does failure of a narrow reconstruction establish that more directions are needed. We measure the smallest rank of a shared linear map that preserves next-token distributions within a fixed KL tolerance, which we call the context requirement dimension. Across 21 models from nine families, our fitted maps need 58-80% of the final-state width to preserve predictions across prefixes, even though sensitivity at each prefix concentrates in only a few directions. These sensitive directions change from one prefix to another while intermediate layers generally require less width. Smaller subspaces can nevertheless contain accurate reconstructions that shared maps fail to recover. We also use a low-rank prediction to identify likely next tokens, then refine their probabilities using the original st
    
[^55]: SightLine：视觉-语言模型从图像中读取的信息并非其回答所依据的内容

    SightLine: What a Vision-Language Model Reads From an Image Is Not What It Answers From

    [https://arxiv.org/abs/2612.28565](https://arxiv.org/abs/2612.28565)

    该论文提出SightLine方法，揭示了视觉-语言模型的一个关键机制错位：尽管视觉编码器将图像信息以可被探针完美读取的标签形式写入内部状态，语言模型却会覆盖这些信息并通过另一条路径生成答案，即模型“读到的”并非它“用来回答的”。

    

    关于图像的信息通常可以从视觉-语言模型的内部状态中读取出来，人们自然会认为模型正是基于这些信息来回答问题的。我们证明，语言模型实际上会覆盖完全可读取的标签，并通过另一条不同的路径生成答案。SightLine通过以下方式验证这一点：改变模型内部的某个数值，用独立探针验证新数值已生效，然后检查答案是否随之改变。在一个图例查找任务中，当符号被分配的标签发生改变时，符号本身的像素保持不变。探针仍然能够以完美的准确率从符号的视觉标记中读取被分配的标签，说明视觉编码器已根据周围的图例将该信息写入了这些标记。在两个Qwen模型上，语言模型都覆盖了其中间层在这些标记上写入的另一个标签，并保持其原始答案不变。即使在每一层都重新施加该标签，仍无法引导答案发生改变。答案在八层注意力机制中始终跟随印刷标签……（原文摘要在此处截断）

    arXiv:2612.28565v1 Announce Type: cross  Abstract: Information about an image can often be read from a vision-language model's internal states. It is natural to conclude that the model answers from this information. We show that the language model overwrites a perfectly readable label and answers through a different pathway. SightLine tests this by changing a value inside the model, verifying the new value with an independent probe, and checking whether the answer follows. In a legend-lookup task, a symbol's pixels stay identical when its assigned label changes. A probe still reads the assigned label from the symbol's visual tokens with perfect accuracy: the vision encoder wrote it there from the surrounding legend. On both Qwen models, the language model overwrites a different label installed at these tokens by its middle layers and keeps its original answer. Re-imposing it at every layer still fails to redirect the answer. The answer follows the printed label through eight attention 
    
[^56]: 逐字复制并非易事：子字符串约束解码中的词元错位问题

    Copying Verbatim Is Not Trivial: Token Misalignment in Substring-Constrained Decoding

    [https://arxiv.org/abs/2612.28536](https://arxiv.org/abs/2612.28536)

    该论文提出在线性时间内将输入的字节级后缀自动机编译为词元转移，解决了子字符串约束解码中因复制文本与输入分词不一致而导致合法输出被阻断的问题，并将其扩展到仅约束模型标记片段的自由形式生成。

    

    大型语言模型（LLM）常常无法逐字复制其输入中的文本，这对抽取式任务以及将生成文本锚定于源文档而言至关重要。约束解码可以通过将输出限制为输入的子字符串来保证逐字复制，但复制出的文本在分词时可能与输入中的分词方式不同，因此基于输入自身词元序列构建的约束会阻断合法的输出。我们研究了这种词元错位的影响究竟有多大。我们在线性时间与空间内将输入的字节级后缀自动机编译为词元转移，从而允许每个子字符串采用任意分词方式。该自动机在离线阶段编译完成，并在解码步骤之间复用，仅当源文本发生变化时才需要重新编译。我们还将其扩展到自由形式生成场景，其中仅对模型标记的片段施加约束。在参数量从0.5B到70B的六个模型以及六项任务（包括OARelatedWork-anchors这一新基准……

    arXiv:2612.28536v1 Announce Type: new  Abstract: Large language models (LLMs) often fail to copy text from their input verbatim, which matters for extractive tasks and for grounding generated text in source documents. Constrained decoding can guarantee verbatim copies by restricting the output to substrings of the input, but a copied text can be tokenized differently than in the input, so constraints built on the input's own token sequence block valid outputs. We study how much this token misalignment matters. We compile a byte-level suffix automaton of the input into token transitions in linear time and space, allowing every tokenization of every substring. The automaton is compiled offline and reused across decoding steps, requiring recompilation only when the source text changes. We extend it to free-form generation in which only the spans marked by the model are constrained. Across six models from 0.5B to 70B parameters and six tasks, including OARelatedWork-anchors, a new benchmar
    
[^57]: 用于衡量大语言模型在开放式医疗问答中性能的基准测试与评估框架

    A Benchmarking and Evaluation Framework for Measuring the Performance of Large Language Models in Open-Ended Medical Question Answering

    [https://arxiv.org/abs/2612.28533](https://arxiv.org/abs/2612.28533)

    本文提出了一个评估大语言模型在开放式医疗问答中性能的综合基准框架，并推出了基于TGA官方药物信息构建、包含17,592个问答对且覆盖1,466种药物的MedicineQuAD基准数据集。

    

    大语言模型（LLM）的最新进展引发了人们对其在医疗问答（QA）领域应用的极大兴趣，尤其是在面向患者的开放式场景中。然而，现有的医疗问答评估方法通常依赖于狭窄的基准数据集和有限的自动评估指标，无法全面评估模型回答的关键方面，包括推理质量、事实正确性和不确定性。本文提出了一个全面的基准测试与评估框架，用于评估大语言模型在开放式药物相关问题解答中的性能。为支持这一评估，我们推出了 MedicineQuAD，这是一个包含 17,592 个开放式问答对的基准数据集，这些问答对源自治疗用品管理局（TGA）发布的官方药物信息。该数据集涵盖 1,466 种不同的药物，并包含六个标准化的面向患者的问题，配有简短和详细的专业参考答案。

    arXiv:2612.28533v1 Announce Type: cross  Abstract: Recent advances in large language models (LLMs) have generated significant interest in their application to medical question answering (QA), particularly for open-ended, patient-facing scenarios. However, existing evaluation approaches for medical QA often rely on narrow benchmark datasets and limited automatic metrics that fail to assess critical aspects of model responses, including reasoning quality, factual correctness, and uncertainty. This paper presents a comprehensive benchmarking and evaluation framework for assessing LLM performance in open-ended medication-related QA. To support this evaluation, we introduce MedicineQuAD, a benchmark dataset comprising 17,592 open-ended QA pairs derived from official medication information published by the Therapeutic Goods Administration (TGA). The dataset covers 1,466 unique medications and includes six standardized patient-oriented questions with both short and long expert reference answe
    
[^58]: QMMR：面向检索增强生成的量子启发冗余控制

    QMMR: Quantum-Inspired Redundancy Control for Retrieval-Augmented Generation

    [https://arxiv.org/abs/2612.28510](https://arxiv.org/abs/2612.28510)

    本文提出QMMR框架，在检索增强生成的重排序阶段引入量子计算（SWAP测试）与量子启发（密度矩阵）方法，以在查询聚焦多文档摘要任务中更好地平衡内容相关性与冗余性控制。

    

    检索增强生成（RAG）已迅速成为将大语言模型（LLMs）与特定领域知识相连接的基石。在这一背景下，面向相关文档的查询聚焦式检索需要选出既与用户查询相关、又冗余度最低的内容，从而避免有限的上下文窗口被近乎重复的内容占据。本文研究了量子与量子启发式重排序机制能否改善这种“相关性—冗余性”权衡，以及其计算代价如何。我们将该方法置于查询聚焦的多文档摘要任务框架内，提出了一种“先检索后重排序”的流水线：先检索候选段落，再使用四种方案对其进行重排序：1）基于BGE、不含显式冗余控制的基线方法；2）经典MMR；3）QMMR-pure，通过SWAP测试估计相似度；4）QMMR-inspired，将所选集合表示为密度矩阵。所选……

    arXiv:2612.28510v1 Announce Type: new  Abstract: Retrieval-Augmented Generation has rapidly emerged as a cornerstone for grounding Large Language Models (LLMs) in domain-specific knowledge. In this context, query-focused retrieval over related documents requires selecting content that is both relevant to a user query and minimally redundant, so that a bounded context window is not spent on near-duplicates. This paper investigates whether quantum and quantum-inspired reranking mechanisms can improve this relevance--redundancy trade-off, and at what computational cost. We frame our approach within a query-focused, multi-document summarisation task and propose a retrieve-then-rerank pipeline that retrieves candidate passages and reranks them using four alternatives: 1) a BGE-based baseline without explicit redundancy control; 2) Classical MMR; 3) QMMR-pure, which estimates similarities with a SWAP test; and 4) QMMR-inspired, which represents the selected set as a density matrix. The selec
    
[^59]: 一个预测，多种解释：面向自杀风险检测的话语单元进化多目标证据搜索

    One prediction, many explanations: evolutionary multi-objective evidence search over discourse units for suicide-risk detection

    [https://arxiv.org/abs/2612.28504](https://arxiv.org/abs/2612.28504)

    该论文将自杀风险检测的证据提取创新性地形式化为对基本话语单元的三目标进化搜索（同时最小化证据不足性、不可理解性和证据大小），并利用短帖子的精确帕累托前沿作为基准真值来公平评估各类解释方法。

    

    社交媒体帖子中的自杀风险检测器必须使用能够反映模型实际依赖内容的证据来证明其输出的合理性。大多数解释方法只返回单一固定大小的解释，并且很少在同等成本下与基于搜索的替代方法进行比较。我们将序数四级风险检测器的证据提取问题形式化为对基本话语单元（EDU）的三目标搜索，同时最小化证据不足性、不可理解性和证据大小，并使用多目标进化算法进行求解。话语单元通过注意力掩码被移除，反事实训练则限制了分布外效应。由于帖子较短（中位数为八个EDU），精确帕累托前沿可作为其中83%帖子的基准真值。在150个留出的Reddit帖子上，非支配排序遗传算法II（NSGA-II）和稀疏多目标进化算法SparseEA获得了最高的超体积指标。在枚举能够满足计算预算的情况下，NSGA-

    arXiv:2612.28504v1 Announce Type: new  Abstract: Detectors of suicide risk in social-media posts must justify their output with evidence that reflects what the model uses. Most explanation methods return a single fixed-size explanation and are rarely compared at equal cost with search-based alternatives. We formulate evidence extraction for an ordinal four-level risk detector as tri-objective search over elementary discourse units (EDUs), minimizing insufficiency, incomprehensiveness and size, and solve it with multi-objective evolutionary algorithms. Units are removed through the attention mask, and counterfactual training limits out-of-distribution effects. Because posts are short (median eight EDUs), the exact Pareto front serves as ground truth for 83% of them. On 150 held-out Reddit posts, the non-dominated sorting genetic algorithm II (NSGA-II) and the sparse multi-objective evolutionary algorithm SparseEA obtained the highest hypervolume. Where enumeration fits the budget, NSGA-
    
[^60]: 论稀疏注意力预填充的偏差：问题的位置决定得分

    On the Bias of Sparse Attention Prefilling: Where the Question Sits Decides the Score

    [https://arxiv.org/abs/2612.28503](https://arxiv.org/abs/2612.28503)

    本文揭示稀疏注意力预填充方法因依赖“问题置于提示末尾”的布局而高估性能，并提出无位置先验的top-k选择器PLACE，即使问题后跟有文本也能保持稠密注意力94%以上的准确率。

    

    稀疏注意力预填充方法在长上下文基准上报告了接近全注意力的准确率，而这些基准总是将问题放在提示的末尾。我们证明，主流方法通过偏向末尾查询的规则依赖这种布局，其中部分规则仅存在于发布的代码中。在一个固定数据和问题、并在问题后追加多达4k token的基准上，凡是从末尾查询估计选择的方法，一旦问题之后还有文本，就会损失大部分准确率。干预实验表明，选择错误仅在承载问题或其证据的行上才重要，且仅在网络的上半年部分起作用。基于此，我们推导出PLACE——一个不带位置先验的top-k选择器。一旦问题后跟有文本，它在两个1M上下文模型上分别保持94%和102%的稠密准确率，而相同密度下基线最多只有68%和92%，并且仍然是最准确的（摘要在此处截断）。

    arXiv:2612.28503v1 Announce Type: cross  Abstract: Sparse attention prefilling methods report accuracy close to full attention on long-context benchmarks, which always place the question at the end of the prompt. We show that leading methods rely on this layout through rules that favor the last queries, some of them present only in the released code. On a benchmark that holds the data and the question fixed and appends up to 4k tokens after the question, methods that estimate their selection from the last queries lose a large part of their accuracy as soon as text follows the question. Interventions show that selection errors matter only on the rows carrying the question or its evidence, and only in the first half of the network. From this we derive PLACE, a top-k selector without positional prior. Once text follows the question, it keeps 94% and 102% of dense accuracy on two 1M-context models, against at most 68% and 92% for the baselines at the same density, and remains the most accu
    
[^61]: 当预测环境反而损害控制时：多轮LLM智能体中的损失归一化与目标对齐

    When Predicting the Environment Hurts Control: Loss Normalization and Target Alignment in Multi-Turn LLM Agents

    [https://arxiv.org/abs/2612.28456](https://arxiv.org/abs/2612.28456)

    多轮LLM智能体中预测环境观测对控制是利是弊取决于损失归一化方式与观测目标同执行动作的对齐程度——解耦动作与观测的归一化可防止观测梯度挤占动作更新，从而恢复控制性能。

    

    在动作之外同时预测环境观测，可以让多轮LLM智能体在无需外部模拟器的情况下内化世界动态，但这可能严重损害闭环控制性能。我们证明观测监督对控制是利是弊取决于两个因素：跨不对称token长度的损失归一化，以及观测目标与所执行动作的对齐程度。首先，序列级token池化会按长度比例将观测的权重置于动作之上——当动作交叉熵尚未饱和时，被放大的近正交观测梯度可能通过AdamW共享的二阶矩挤占动作更新。其次，独立于标量权重，未对齐或高意外性的观测目标即使在动作拟合饱和之后，仍会降低执行效果或动作合法性。在ScienceWorld、ALFWorld和InterCode-SQL上的开发实验中，我们发现解耦动作与观测的平均归一化可以恢复长观测…（摘要截断）

    arXiv:2612.28456v1 Announce Type: new  Abstract: Predicting environment observations alongside actions lets multi-turn LLM agents internalize world dynamics without external simulators, yet it can sharply degrade closed-loop control. We show that whether observation supervision helps or hurts control depends on two factors: loss normalization across asymmetric token lengths and target alignment with executed actions. First, sequence-level token pooling weights observations over actions by their length ratio. When action cross-entropy stays unsaturated, inflated near-orthogonal observation gradients can crowd out action updates through AdamW's shared second moments. Second, independently of scalar weights, misaligned or high-surprisal observation targets degrade execution or action legality even after action fitting saturates. In development experiments across ScienceWorld, ALFWorld, and InterCode-SQL, we find that decoupling action and observation averages restores long-observation con
    
[^62]: MARINER：测量与建模多轮数据混合中的重复危害

    MARINER: Measuring and Modeling Repetition Harm for Multi-Epoch Data Mixing

    [https://arxiv.org/abs/2612.28402](https://arxiv.org/abs/2612.28402)

    提出MARINER数据混合模型，将重复数据的影响分解为趋于饱和的收益与随重复增长的危害，从而能够捕捉多轮训练中任务损失先降后升的非单调效应。

    

    预训练语言模型需要选择数据混合方案：一组决定在每个数据源上训练多少的权重。相对于其自然比例上调小型高质量数据源的权重通常是有益的，但过度上调会导致重复，使模型过拟合。基于回归的数据混合方法在不同混合方案上训练小型代理模型，拟合一个根据混合权重预测损失的数据混合模型，并推荐预测损失最低的混合方案用于全规模训练。常见的参数化模型（如对数线性模型）所预测的损失随某个数据源权重的增加而单调变化，因此无法表示那种先下降后上升的任务损失。我们提出MARINER来捕捉这一效应，将每个数据源对损失的贡献建模为一个趋于平稳的收益和一个随重复而增长的危害。我们将MARINER拟合到小型代理运行……

    arXiv:2612.28402v1 Announce Type: cross  Abstract: Pretraining a language model requires choosing a data mixture: a set of weights that determine how much to train on each of many sources. Upweighting small, high-quality sources relative to their natural proportions is often beneficial, but excessive upweighting results in repetition that makes the model overfit. Regression-based data mixing trains small proxy runs on different mixtures, fits a data-mixing model that predicts loss from the mixture weights, and proposes the mixture with the lowest predicted loss to use for the full-scale run. Common parametric models, such as log-linear ones, predict a loss that changes monotonically as the weight on a source increases, so they cannot represent a task loss that first falls and then rises. We introduce MARINER to capture this effect, modeling each source's contribution to the loss as a benefit that levels off and a harm that grows with repetition. We fit MARINER to small proxy runs train
    
[^63]: WorldSeek-Embedding-Mini：通过网格原生蒸馏实现196 MB的多模态嵌入

    WorldSeek-Embedding-Mini: 196 MB Multimodal Embeddings via Grid-Native Distillation

    [https://arxiv.org/abs/2612.28382](https://arxiv.org/abs/2612.28382)

    提出了采用网格原生蒸馏的0.44B参数多模态嵌入模型MINI，直接在3/4位存储格式中训练，以仅196.2 MB的存储在MMEB-V2图像任务上超越其bf16源模型3.5分，成为2 GB以下表现最佳的开源模型。

    

    我们提出了WorldSeek-Embedding-Mini（MINI），一个参数量为0.44B的文本-图像嵌入模型，其权重在磁盘上仅占用196.2 MB。MINI采用网格原生蒸馏进行训练，该方法将低位部署格式视为训练空间而非事后压缩目标：学生模型直接在其3/4位存储格式中进行优化，学习更大规模嵌入教师模型的批内相似性排序而非其嵌入本身，并且其各训练阶段通过平均它们的全精度主权重进行合并而无需进一步训练。在保持EmbeddingGemma 2架构不变、其99.7%的参数以3位或4位编码存储的情况下，MINI在MMEB-V2的36个图像任务上达到60.8的平均Hit@1，比其bf16源模型公布的分数（57.3）高出3.5分，而存储仅为其22%，并在我们所比较的2 GB以下开源模型中取得最高分数。该增益来自分布内任务（+7.1）

    arXiv:2612.28382v1 Announce Type: new  Abstract: We present WorldSeek-Embedding-Mini (MINI), a 0.44B-parameter text-image embedding model whose weights occupy 196.2 MB on disk. MINI is trained with grid-native distillation, which treats the low-bit deployment format as the training space rather than a post-hoc compression target: the student is optimized directly in its 3/4-bit storage format, learns the in-batch similarity rankings of much larger embedding teachers rather than their embeddings, and its training stages are combined by averaging their full-precision master weights without further training. Keeping the EmbeddingGemma 2 architecture unchanged with 99.7% of its parameters stored as 3- or 4-bit codes, MINI reaches, on the 36 image tasks of MMEB-V2, 60.8 mean Hit@1, +3.5 points above the published score of its bf16 source (57.3) at 22% of its storage, and the highest score among the open models below 2 GB that we compare. The gain comes from in-distribution tasks (+7.1), who
    
[^64]: FAIR-ALLOC：反馈驱动的LLM多智能体分配系统中公平性的轨迹级审计

    FAIR-ALLOC: A Trajectory-Level Audit of Fairness in Feedback-Driven LLM Multi-Agent Allocation Systems

    [https://arxiv.org/abs/2612.28372](https://arxiv.org/abs/2612.28372)

    该论文提出FAIR-ALLOC轨迹级审计框架，系统评估基于LLM的多智能体资源分配系统在反馈驱动下的公平性演变，发现反馈机制并不能带来一致的公平性提升。

    

    基于大语言模型（LLM）的多智能体系统日益承担资源分配、接收利益相关者反馈并随时间修订决策的任务。然而，诸如最终分配结果或批准分数等终点指标无法揭示这种适应性调整是否改变了整体资源转移、接收者构成或所执行的分配规范。我们提出了FAIR-ALLOC，这是一个轨迹级审计框架，涵盖5个LLM骨干模型和4种具有不同道德特征配置的智能体架构，并在两个资源分配博弈中进行评估：利益相关者反馈谈判考察回合内的分配修订过程，而公平性学习则在反馈、制裁、反思和历史记录的作用下追踪博弈周期中的适应演变。该框架分别测量分配方案，比较传统平等与贡献对齐两种范式，并评估接受度、再分配和道德特征保真度。我们发现反馈并不会带来一致的公平性改进：接受度……（摘要到此截断）

    arXiv:2612.28372v1 Announce Type: cross  Abstract: Large language model (LLM)-based multi-agent systems increasingly allocate resources, receive stakeholder feedback, and revise decisions over time. However, endpoint metrics such as final allocations or approval scores cannot reveal whether adaptation changes overall transfer, recipient composition, or the distributive norm being enacted. We introduce FAIR-ALLOC, a trajectory-level audit spanning 5 LLM backbones across 4 agent architectures with different moral profiles in two resource allocation games: Stakeholder-Feedback Negotiation examines allocation revision within episodes, while Fairness Learning traces adaptation over game cycles under feedback, sanctions, reflection, and history. It separately measures allocation plans comparing traditional equality and contribution alignment, as well as acceptance, redistribution, and moral-profile fidelity. We find that feedback does not produce a uniform fairness improvement: acceptance is
    
[^65]: AdaWhiten：面向低秩MoE压缩的自适应因子选择方法

    AdaWhiten: Adaptive Factor Selection for Low-Rank MoE Compression

    [https://arxiv.org/abs/2612.28368](https://arxiv.org/abs/2612.28368)

    提出免训练插件AdaWhiten，通过估计教师-学生KL散度变化，在低秩MoE压缩中自适应选择白化或未白化因子，在不增加参数预算的前提下提升压缩后模型的性能。

    

    混合专家语言模型需要大量内存来存储所有专家权重。最近的方法使用截断奇异值分解（SVD）将专家权重近似为较小矩阵的乘积，以减少内存占用，并统一应用白化来降低校准激活上的重构误差。然而，白化带来的收益因专家投影而异，且较低的局部重构误差并不一定能转化为更好的模型性能。我们提出ADAWHITEN，这是一个免训练的插件，能够在现有低秩MoE压缩方法中自适应地在未白化和白化因子之间进行选择，同时保持原有的参数预算、因子共享结构和推理结构。该方法利用局部重新计算的专家输出、缓存的KL梯度以及Fisher近似来估计教师到学生KL散度的变化。所得分数用于指导候选筛选和联合选择。

    arXiv:2612.28368v1 Announce Type: new  Abstract: Mixture-of-Experts (MoE) language models require substantial memory to store all expert weights. Recent methods reduce this footprint using truncated singular value decomposition (SVD) to approximate expert weights as products of smaller matrices, uniformly applying whitening to reduce reconstruction error on calibration activations. However, the benefits of whitening vary across expert projections, and lower local reconstruction error does not necessarily translate into better model performance. We introduce ADAWHITEN, a training free plug-in that adaptively selects between unwhitened and whitened factors for existing low rank MoE compression methods, preserving their parameter budgets, factor-sharing structures, and inference structures. It estimates changes in teacher-to-student KL using locally recomputed expert outputs, cached KL gradients, and a Fisher approximation. The resulting scores guide candidate screening and joint selectio
    
[^66]: 对Bilge土耳其语优先开源模型的独立单协议评估

    An Independent Single-Protocol Evaluation of the Bilge Turkish-First Open Models

    [https://arxiv.org/abs/2612.28365](https://arxiv.org/abs/2612.28365)

    本文以独立且统一的评测协议对Bilge土耳其语优先开源模型进行了系统评估，结果表明其9B基座模型在土耳其语语法和常识基准上表现领先，且土耳其语分词效率显著优于同类开放模型。

    

    Bilge是由土耳其科学技术研究理事会（TÜBİTAK）下属信息学与信息安全研究中心BİLGEM于2026年12月发布的一系列以土耳其语为优先的开源权重模型。我们在统一协议下对其三个可下载模型——90亿参数的基座模型、270亿参数的翻译模型和13亿参数的嵌入模型——与其他开放模型进行了对比评估。基座模型在13个土耳其语基准和7个英语基准上与六个同类模型进行比较（每个模型72,901道题目），采用完全相同的提示词、32位精度评分以及经过多重比较校正的配对检验。Bilge-9B-base在基于整句概率的土耳其语语法最小对立对测试中取得了最高准确率（95.4%），在四个常识与文本补全数据集上排名第一或第二（其中两个数据集由其发布方自行准备），并且每个土耳其语单词仅需1.41个token，而对比模型则需要2.15至2.54个。在土耳其语（原文摘要在此处被截断）……

    arXiv:2612.28365v1 Announce Type: new  Abstract: Bilge is a family of open-weight Turkish-first models released in December 2026 by B\.ILGEM, the informatics and information security research centre of the Scientific and Technological Research Council of T\"urkiye. We evaluate its three downloadable models, a 9-billion-parameter base model, a 27-billion-parameter translation model and a 1.3-billion-parameter embedding model, against open peers under one protocol. The base model is compared with six peers on 13 Turkish and 7 English benchmarks (72,901 questions per model) with identical prompts, 32-bit scoring and paired tests corrected for multiple comparisons. Bilge-9B-base has the highest accuracy on Turkish grammatical minimal pairs by total sentence probability (95.4%), ranks first or second on four commonsense and completion sets, two of them prepared by its publisher, and needs 1.41 tokens per Turkish word against 2.15 to 2.54 for its peers. It ranks fourth of seven on the Turkis
    
[^67]: 旧单位工具调用历史与合约升级后的首次调用编码错误

    Old-Unit Tool Histories and First-Call Encoding Errors After a Contract Upgrade

    [https://arxiv.org/abs/2612.28359](https://arxiv.org/abs/2612.28359)

    研究发现，在工具单位升级后，保留旧单位对话历史会使大语言模型在首次尝试时以高概率重复过时的数值编码（错误率高达72.3%–83.3%），而清除或替换历史记录可完全消除此类错误。

    

    arXiv:2612.28359v1 公告类型：新论文 摘要：一个工具可以在不改变函数名称或参数字段的情况下更改数值参数的单位，导致上下文中保留的早期有效调用带有过时的数值编码。我们研究了在明确的合约升级之后，保留经过验证的旧单位对话历史是否会在后续请求中诱发首次尝试编码错误。我们在一个涵盖八个单位转换方向和七种历史条件的冻结240任务英文基准上进行了评估，评估对象为Qwen2.5-3B-Instruct和Llama-3.1-8B-Instruct，其中每个目标请求都在升级通知旁边明确声明了其升级单位下的数量。保留三个旧单位交互记录会在两个模型中触发高比例的精确旧编码首次尝试错误（Qwen2.5-3B-Instruct为72.3%，Llama-3.1-8B-Instruct为83.3%），而清除历史或替换为长度匹配的无关交互则完全消除了这些错误（0.0%）。配对检验确认了显著的……

    arXiv:2612.28359v1 Announce Type: new  Abstract: A tool can change the unit of a numeric argument without altering its function name or parameter fields, leaving earlier valid calls in context with obsolete numeric encodings. We investigate whether retaining verified old-unit conversation histories after an explicit contract upgrade induces first-attempt encoding errors on subsequent requests. Across a frozen 240-task English benchmark spanning eight unit-conversion directions and seven history conditions, we evaluate Qwen2.5-3B-Instruct and Llama-3.1-8B-Instruct when every target request explicitly states its quantity in the upgraded unit alongside an upgrade notice. Retaining three old-unit exchanges triggers high rates of exact old-encoding first-attempt errors in both models (72.3% on Qwen2.5-3B-Instruct and 83.3% on Llama-3.1-8B-Instruct), whereas clearing history or substituting length-matched unrelated exchanges eliminates these errors entirely (0.0%). Paired tests confirm highl
    
[^68]: MARSAD：一个面向可追溯与可复现研究的多语言NLP工作台

    MARSAD: A Multilingual NLP Workbench for Traceable and Reproducible Research

    [https://arxiv.org/abs/2612.28355](https://arxiv.org/abs/2612.28355)

    MARSAD是一个将语料库发现、浏览器端分析、协同标注与分类器基准测试整合于单一系统的多语言NLP工作台，通过哈希运行记录、标签修订历史和独立验证器实现了研究的可追溯性与可复现性。

    

    一项典型的文本分类研究通常需要在多个工具之间流转：在一个工具中选择并描述语料库，在第二个工具中进行标注，在第三个工具中建模，最后在第四个工具中撰写成果。每一次交接都可能产生隐蔽的错误，例如预测文件与错误的标签相连接、表格生成早于标签修正、或阿拉伯语文本在处理过程中被意外规范化。MARSAD 是一个多语言网页工作台（对阿拉伯语提供特别深入的支持），它将这些步骤统一在同一个系统中：语料库发现、170种浏览器端分析、协同标注以及分类器基准测试。本文描述了该系统及其可追溯性层：带有哈希值的运行记录、每次标签修订的完整历史（可重放任意过去状态），以及一个能从标签和预测重新计算结果表的独立验证器。我们通过独立参考实现和人工核验的测试用例评估了系统的正确性，并在实验中植入14个已知故障进行测试。

    arXiv:2612.28355v1 Announce Type: new  Abstract: A typical text classification study moves through several tools: a corpus is chosen and described in one, labelled in a second, modelled in a third and written up in a fourth. Each hand-over is a chance for a silent error, such as a prediction file joined to the wrong labels, a table that predates a label correction, or Arabic text that was normalised on the way. MARSAD is a multilingual web workbench, with particular depth for Arabic, that keeps these steps in one system: corpus discovery, 170 browser-side analyses, collaborative annotation and classifier benchmarking. This paper describes the system and its traceability layer: run records with hashes, a history of every label revision with replay of any past state, and a standalone verifier that recomputes a results table from labels and predictions. We evaluate correctness against independent reference implementations and hand-checked fixtures, plant 14 known faults in an experiment, 
    
[^69]: 从语言信息密度到预训练效率：来自中英平行文本的证据

    From Linguistic Information Density to Pretraining Efficiency: Evidence from Chinese-English Parallel Texts

    [https://arxiv.org/abs/2612.28351](https://arxiv.org/abs/2612.28351)

    该研究通过在606万篇中英平行文本上从零预训练架构和硬件完全相同的中文与英文模型，发现得益于中文更高的语言信息密度，中文模型可节省约23%的训练步数和时间，证明了语言与分词方式共同决定大语言模型的预训练效率。

    

    一个字符或词语所传达的信息量在不同语言之间可能存在差异，即使所表达的内容完全相同。语言和分词方式共同决定了编码该内容所需的token数量。因此，在相同预算下训练的模型在不同语言中所见到的内容量可能不同。受语言信息密度差异的启发，我们研究了语言和分词如何影响大语言模型的预训练效率和下游性能。我们将约606万篇中文文档与其英文翻译进行配对，使用相同的架构和硬件从零开始分别预训练中文和英文模型。通过为每种语言分别构建72k大小的字节对编码（BPE）词表，两个模型每步训练所需的时间几乎相同。结果显示，中文模型所需的训练步数减少22.9%，训练时间减少23.0%。借鉴语言学研究，我们还构建了一个72k的中文……

    arXiv:2612.28351v1 Announce Type: cross  Abstract: The amount of information conveyed by a character or word can vary across languages even when the content is the same. Language and tokenization jointly determine how many tokens are needed to encode that content. Models trained with the same budget may therefore see different amounts of content across languages. Motivated by differences in linguistic information density, we study how language and tokenization affect the pretraining efficiency and downstream performance of large language models. We pair approximately 6.06 million Chinese documents with their English translations and pretrain separate Chinese and English models from scratch using the same architecture and hardware. With a separate 72k byte pair encoding (BPE) vocabulary for each language, the two models take nearly the same time per step. The Chinese model requires 22.9% fewer steps and 23.0% less training time. Drawing on linguistic research, we also build a 72k Chines
    
[^70]: 对齐究竟在哪里？语言模型与阅读大脑真正共享的是什么

    Where Does the Alignment Lie? What Language Models and Reading Brains Actually Share

    [https://arxiv.org/abs/2612.28320](https://arxiv.org/abs/2612.28320)

    该研究发现语言模型与阅读脑电之间的“对齐”在很大程度上可以由一个不含任何语言信息的位置与词率基线解释，表明预测成功并不能证明模型与人类大脑以相似的方式处理语言。

    

    语言模型可以预测阅读过程中记录的神经活动，这常被解读为模型与人类大脑以相似方式处理语言的证据。然而，仅有预测能力并不能说明究竟共享了什么。因此，我们追问是哪些模型特征导致了这种预测性对齐，并在词级别上检验这一问题，以便将语义效应与句子层面的主题区分开来。我们利用自然阅读时记录的词级脑电数据（ZuCo 2.0）评估了Pythia和Gemma-3，并使用稀疏自编码器（SAE）来分解观察到的对齐，同时施加了混杂因素控制、置换检验、留出验证以及一个不含语言信息的基线。研究得出三个主要发现：第一，一个仅包含位置和词率信息的基线（PWR），不含任何语言学信息，其脑电预测效果却不逊于我们评估的任何模型；第二，原始分数最高的频段beta2（r = 0.19）……（摘要原文在此处截断）

    arXiv:2612.28320v1 Announce Type: new  Abstract: Language models can predict neural activity recorded during reading, and this is frequently interpreted as evidence that models and human brains process language in similar ways. However, prediction alone does not explain what is being shared. We therefore ask which model features are responsible for this predictive alignment, testing the question at the word level where semantic effects can be distinguished from sentence-level topic. We evaluate Pythia and Gemma-3 against word-level EEG recorded during natural reading (ZuCo 2.0), and use sparse autoencoders (SAEs) to decompose the observed alignment while applying confound controls, permutation tests, held-out validation, and a language-free baseline. Three main findings emerge. First, a position-and-word-rate baseline (PWR), containing no linguistic information, predicts EEG at least as well as every model we evaluate. Second, the band with the strongest raw score, beta2 (r = 0.19), lo
    
[^71]: 图证据并非文本证据：图基础语言模型中作为结构不变性的序列化忠实性

    Graph Evidence Is Not Text Evidence: Serialization Faithfulness as Structural Invariance in Graph-Grounded Language Models

    [https://arxiv.org/abs/2612.28303](https://arxiv.org/abs/2612.28303)

    该论文提出图基础语言模型的忠实性应形式化为结构不变性，即结构等价的图-查询对无论文本序列化方式如何都应产生相同预测，并据此开发诊断工具，发现即便模型准确率高达98.9%，在语义名称重标记下同构一致性仍大幅下降，揭示了传统准确率评估掩盖的序列化不忠实问题。

    

    图基础语言模型通常通过答案准确率进行评估，然而序列化后的提示词只是图的一种字符串表示，而非图本身。我们认为，忠实的图基础推理要求组合预测器 $F_\theta \circ z$ 在图-查询等价类上有良好的定义：无论文本实现方式如何，结构等价的图-查询对都应产生相同的预测。我们将这一性质形式化为结构不变性，并将不忠实性分解为句法不稳定性、语义干扰和干扰项易感性三个方面，同时引入了相应的诊断方法。在受控的图推理任务上，DeepSeek-V4-Flash 达到了 98.9% 的准确率和近乎完美的句法稳定性（$\mathrm{FS} = .975$），但在语义名称重标记下，其同构一致性从 .969 降至 .701（$\Delta_{\mathrm{sem}} = .268$）；仅有 72.9% 的原本正确的答案在此过程中得以保留。

    arXiv:2612.28303v1 Announce Type: new  Abstract: Graph-grounded language models are usually evaluated by answer accuracy, yet a serialized prompt is a string representation of a graph rather than the graph itself. We argue that faithful graph-grounded reasoning requires the composed predictor $F_\theta \circ z$ to be well-defined on graph-query equivalence classes: structurally equivalent graph-query pairs should induce the same prediction regardless of textual realization. We formalize this as a structural invariance property, decompose unfaithfulness into syntactic instability, semantic interference, and distractor susceptibility, and introduce corresponding diagnostics. On controlled graph reasoning tasks, DeepSeek-V4-Flash achieves 98.9% accuracy and near-perfect syntactic stability ($\mathrm{FS} = .975$), yet its isomorphism consistency drops from $.969$ to $.701$ under semantic-name relabeling ($\Delta_{\mathrm{sem}} = .268$); only 72.9% of originally correct answers survive this
    
[^72]: DIALOG DeID：超越WER的面向临床访谈的角色与隐私感知转录

    DIALOG DeID: Role and Privacy Aware Transcription for Clinical Interviews Beyond WER

    [https://arxiv.org/abs/2612.28286](https://arxiv.org/abs/2612.28286)

    该论文提出了DIALOG-DeID流水线，集成了语音识别、说话人分离、角色映射与去标识化功能，并创新性地提出超越传统WER的评估指标（sWER和QTP-F1），揭示了现有系统在角色归因和否定、情态、时间等语义线索保留方面的严重缺陷。

    

    临床风险访谈依赖于“谁说了什么”，以及诸如否定、情态/不确定性和时间等对语义至关重要的线索。我们提出了DIALOG-DeID，这是一个面向长篇临床对话的可配置流水线，在统一的分段表示中集成了自动语音识别（ASR）、说话人分离、自动角色映射（临床医生与受访者）以及转录文本去标识化。我们提出了一种超越词错误率（WER）的评估方案，结合了： 说话人归因WER（sWER）以捕捉错误归因，以及 限定词/时间信息保留度（QTP-F1），这是一种可审计的词汇线索指标，针对否定、情态/不确定性和时间锚点。在PSYCHS-Bench上，最佳总体WER为13.3±1.4，而角色归因sWER仍高达33.1±6.7；语义审计发现20-24%的片段中出现线索丢失，2-4%的片段中出现严重的否定翻转，这凸显了在隐私受限的临床语音识别中进行语义感知评估的必要性。代码：https://github.com/GuiCamargoX/dialog-deid

    arXiv:2612.28286v1 Announce Type: cross  Abstract: Clinical risk interviews depend on who said what and on meaning-critical cues such as negation, modality/uncertainty, and time. We present DIALOG-DeID, a configurable pipeline for long-form clinical dialogue that integrates ASR, diarization, automatic role mapping (clinician vs. interviewee), and transcript de-identification within a unified segment representation. We propose an evaluation recipe beyond WER by combining (i) speaker-attributed WER (sWER) to capture misattribution, and (ii) Qualifier/Temporal Preservation (QTP-F1), an auditable lexical cue metric targeting negation, modality/uncertainty, and temporal anchors. On PSYCHS-Bench, the best aggregate WER was 13.3$\pm$1.4 while role-attributed sWER remained 33.1$\pm$6.7; semantic audit found cue drops in 20-24% of snippets and hard negation flips in 2-4%, motivating meaning-aware evaluation for privacy-constrained clinical ASR. Code: https://github.com/GuiCamargoX/dialog-deid.
    
[^73]: 智慧的融合：跨动态深度的多教师在线策略蒸馏

    A Fusion of Minds: Multi-Teacher On-Policy Distillation across Dynamic Depth

    [https://arxiv.org/abs/2612.28238](https://arxiv.org/abs/2612.28238)

    提出Depth-MOPD方法，通过按学生需求加权融合多教师在中间层的预测并在线动态选择高损失层，弥合了基础模型到专家模型约90%的能力差距，显著优于仅监督最终输出的蒸馏基线。

    

    多教师在线策略蒸馏（MOPD）旨在将多个强化学习（RL）专家模型整合到单一的学生模型中，然而主流方法仅对最终输出进行监督，忽略了预测在网络深度中逐步形成的过程。我们发现，RL专家模型与其共享的基础模型在中间层差异最大，而在仅输出蒸馏下，教师与学生之间的巨大差距在中间层持续存在。我们提出Depth-MOPD以实现跨深度的“智慧融合”：沿着学生的生成轨迹，该方法根据与学生需求的匹配程度对专家的中间预测进行加权融合，并利用由此产生的损失在线动态选择高损失层。在两个模型系列、三种参数规模以及数学、代码生成和指令遵循任务上的实验表明，Depth-MOPD弥合了基础模型到专家模型之间约90%的能力差距，优于所有仅输出蒸馏基线（总体能力恢复率比领域路由MOPD高出8.2-14.5个百分点），并超越了……

    arXiv:2612.28238v1 Announce Type: new  Abstract: Multi-teacher on-policy distillation (MOPD) consolidates reinforcement learning (RL) specialists into a single student, yet mainstream methods supervise only the final output, overlooking how predictions take shape across depth. We find that RL specialists diverge most from their shared base model at intermediate layers, where large teacher-student gaps persist under output-only distillation. We propose Depth-MOPD to realize a fusion of minds across depth: along student trajectories, it fuses specialists' intermediate predictions weighted by alignment with the student's needs and uses the resulting losses to dynamically select high-loss layers online. Across two model families and three scales in mathematics, coding, and instruction following, Depth-MOPD closes roughly 90% of the base-to-specialist gap, outperforms all output-only baselines (8.2-14.5 percentage points higher overall recovery than domain-routed MOPD), and surpasses the co
    
[^74]: 大语言模型知道约束在哪里起作用吗？迈向指令遵循的细粒度奖励信号

    Do LLMs Know Where Constraints Bite? Towards Fine-Grained Reward Signals for Instruction Following

    [https://arxiv.org/abs/2612.28233](https://arxiv.org/abs/2612.28233)

    本文发现策略自身的生成分布可以定位实现约束的 token（移除能力范围内的约束会使相关 token 概率骤降），并据此提出 LoCo 方法进行约束级别的细粒度信用分配，从而为指令遵循提供更精细的奖励信号。

    

    带有可验证奖励的强化学习已成为指令遵循的主导后训练范式。当前的流程将所有约束的判定结果压缩成一个标量，并将优势 uniformly 地广播到每一个 token 上，而这种粗粒度的信用分配无法为每个约束定位到应负责的 token。在本文中，我们研究了是否可以利用策略自身的生成分布来实现更细粒度的信用分配。通过一项初步实验，我们发现：对于模型能力范围内的约束，从提示中移除该约束会导致实现它的那些 token 的概率急剧下降；然而，对于超出模型能力的约束，没有任何采样得到的响应能满足它们，同样的对比便不再可靠。基于这种二分法，我们提出了 LoCo，它执行约束级别的信用分配：对于模型能力范围内的约束，我们局部……

    arXiv:2612.28233v1 Announce Type: cross  Abstract: Reinforcement learning with verifiable rewards has become the dominant post-training paradigm for instruction following. Current pipelines compress all constraint verdicts into a scalar, and broadcast the advantage uniformly across every token, while such coarse-grained credit assignment fails to localize responsible tokens for each constraint. In this paper, we investigate whether the policy's own generation distribution can be utilized for finer-grained credit. Through a pilot experiment, we find that for constraints within the model's capability, removing a constraint from the prompt causes the probabilities of exactly the tokens that implement it to drop sharply. However, for constraints beyond capability, no sampled response could satisfy them and the same contrast becomes unreliable. Based on this dichotomy, we propose LoCo, which performs constraint-level credit assignment: for constraints within the model's capability, we local
    
[^75]: Renoise一致性：解锁扩散大语言模型的高效自我纠错能力

    Renoise Consistency: Unlocking Efficient Self-Correction for Diffusion Large Language Models

    [https://arxiv.org/abs/2612.28231](https://arxiv.org/abs/2612.28231)

    提出了 Renoise Consistency 事后处理方法，通过最大化训练-推理一致性实现扩散大语言模型的高效自我纠错，可灵活应用于任何解码算法并适应不同计算预算。

    

    扩散大语言模型（DLMs）因其快速且灵活的生成能力，正被积极探索作为自回归模型的有前景替代方案。为了优化 DLMs 的推理，近期研究提出了多种解码算法。然而，这些方法倾向于模仿自回归生成，这限制了 DLMs 的速度和灵活性，同时也使这些方法无法充分发挥其潜力。此外，这种僵化的方式会导致错误传播，而现有的基于采样的纠错方法会产生令人望而却步的计算成本。为了克服这些问题，我们提出了 Renoise Consistency，一种新颖的事后处理方法，通过最大化训练-推理一致性来实现有效的自我纠错，并且可以以灵活的计算预算应用于任何解码算法。此外，我们引入了自适应块草稿生成（Adaptive Block Drafting），它利用 DLMs 的一致内部表示来……

    arXiv:2612.28231v1 Announce Type: cross  Abstract: Diffusion Large Language Models (DLMs) are being actively explored as promising alternatives to autoregressive models due to their fast and flexible generation capabilities. To optimize inference in DLMs, recent studies have proposed a variety of decoding algorithms. However, the tendency of these methods to mimic autoregressive generation limits the speed and flexibility of DLMs, while also preventing the methods from fully realizing their potential. Moreover, this rigid approach leads to error propagation, while existing sampling-based correction methods incur prohibitive computational costs. To overcome this, we propose Renoise Consistency, a novel post-hoc approach that enables effective self-correction by maximizing train-inference consistency and can be applied to any decoding algorithm with a flexible computational budget. Furthermore, we introduce Adaptive Block Drafting, which leverages consistent internal representations of D
    
[^76]: 无需检测器测量训练数据中的AI文本：既视感（Déjà Vu）方法

    Measuring AI Text in Training Data Without a Detector: The D\'ej\`a Vu Method

    [https://arxiv.org/abs/2612.28223](https://arxiv.org/abs/2612.28223)

    提出“既视感”方法，无需检测器，通过在2021与2025年网络数据上继续预训练同一模型，利用其对ChatGPT文本预测能力的提升来测量训练语料中AI生成文本的占比。

    

    网络上由大语言模型（LLM）生成的文本比例正在不断增长，而这些文本最终会进入新模型的训练数据中。然而，我们无法可靠地测量这一比例：检测器一次只能对单个文档进行分类，需要设定阈值，并且会出错。这使得一个语料库中究竟含有多少AI文本、以及这些文本如何改变基于其训练的模型，都成了悬而未决的问题。我们提出了“既视感”（déjà vu）方法，利用训练好的模型本身而非检测器来测量AI文本的比例。我们在2021年和2025年的网络爬取数据上对同一模型进行继续预训练，并比较每个版本模型对相同问题的成对人类回答与ChatGPT回答的预测能力。在用2025年爬取数据继续训练后，模型对ChatGPT文本的预测能力显著提升，而对人类文本的预测几乎不变（在HC3和M4数据集上每字节仅+0.02-0.03比特）。该效应随2025年数据占比的增加而增大，在不同随机种子和模型规模下均成立，且无法用文体变化来解释。对这一预测能力变化进行校准后，可以将其转化为一个测量仪，用以估计隐藏的AI文本比例。

    arXiv:2612.28223v1 Announce Type: new  Abstract: The share of LLM-generated text on the web is growing, and this text ends up in the training data of new models. Yet we cannot measure this percentage reliably: detectors classify one document at a time, need a threshold, and make mistakes. This leaves open how much AI text a corpus contains and how it changes the models trained on it. We propose the d\'ej\`a vu method, which measures the share of AI text using the trained model itself instead of a detector. We continue pretraining the same model on web crawls from 2021 and 2025 and compare how well each version predicts paired human and ChatGPT answers to the same questions. After the 2025 crawl, the model predicts ChatGPT text better while human text barely changes (+0.02-0.03 bits per byte on HC3 and M4). The effect grows with the share of 2025 data, holds across seeds and model sizes, and is not explained by genre shifts. Calibrating this shift turns it into a meter: hidden shares of
    
[^77]: SelfLoop-RL：在循环语言模型中将准确率提升与令牌节省分离开来

    SelfLoop-RL: Separating Accuracy Gains from Token Savings in Looped Language Models

    [https://arxiv.org/abs/2612.28220](https://arxiv.org/abs/2612.28220)

    SelfLoop-RL 在固定循环深度下奖励更短且经验证的解答，发现准确率提升与令牌节省主要来自不同的问题子集，而复用基线响应的常见评估做法会掩盖这一分离。

    

    更短的推理轨迹可以提升准确率并降低推理成本，但这些收益是否来自相同的问题？我们发现，驱动准确率提升的问题与驱动令牌节省的问题在很大程度上并不相同，而一种常见的评估做法掩盖了这种分离：复用同一个基线响应，既用于按预算耗尽对问题分组、又用于计算准确率，这会引入一个基线内部项，可能在极限以下使表面上的符号发生逆转。我们通过 SelfLoop-RL 来研究这一问题，该方法在固定的循环深度下奖励更短且经验证的解答。在 MATH-500 数据集、4,096 个令牌的设置下，独立的基线锚点识别出 110 个问题，Ouro-2.6B 在这些问题上获得 18.64 个百分点的提升；其余 390 个问题贡献了 72% 的令牌节省，而准确率变化仅为 -0.13 个百分点。在采样条件下整体提升为 4.0 个百分点（两次贪心运行中为 0.8 到 4.0）。在 16,384 个令牌时，训练后的模型令牌使用量减少 31.7%，但得分降低 1.8 个百分点。仅更新一个循环……

    arXiv:2612.28220v1 Announce Type: new  Abstract: Shorter reasoning traces can improve accuracy and reduce inference cost, but do these gains come from the same problems? We find that the problems driving accuracy gains are largely distinct from those driving token savings, and that a common evaluation practice obscures this split: reusing a baseline response to both group problems by budget exhaustion and score accuracy adds a within-baseline term that can reverse the apparent sign below the limit. We study this with SelfLoop-RL, which rewards shorter verified solutions at fixed recurrent depth. On MATH-500 at 4,096 tokens, an independent baseline anchor identifies 110 problems where Ouro-2.6B gains 18.64 percentage points; the other 390 provide 72% of tokens saved with a -0.13-point accuracy change. Overall gain is 4.0 points under sampling (0.8 to 4.0 across two greedy runs). At 16,384 tokens, the trained model uses 31.7% fewer tokens and scores 1.8 points lower. Updating only a recu
    
[^78]: 知道是什么、知道怎么做、不知道何时用：大语言模型推理中的条件性知识失败

    Knowing That, Knowing How, Not Knowing When: Conditional Knowledge Failures in LLM Reasoning

    [https://arxiv.org/abs/2612.28209](https://arxiv.org/abs/2612.28209)

    该研究借鉴教育心理学框架，揭示大语言模型虽具备“知道是什么”（事实）和“知道怎么做”（程序）的能力，却普遍缺乏“知道何时用”（判断知识适用条件）的能力，常将知识错误套用于不合语境的场景，且这一错误倾向在推理开始前就由少数注意力头所决定。

    

    摘要：arXiv:2612.28209v1 公告类型：cross 摘要：能够解决困难问题的语言模型，仍会以一种耐人寻味的方式在简单问题上失败：它们把知识用在了不属于它的地方。在按15:1的比例混合一茶匙糖和若干杯水的任务中，数学模型会去换算“杯”这个单位；当被问到去50米外的洗车店应该步行还是开车时，模型回答“步行”，仿佛汽车可以留在家里。这究竟是缺少事实、缺少技能，还是缺少别的什么？借鉴教育心理学的理论，我们在七类任务和八个开源模型上，通过预注册的研究方法，系统测量了“知道是什么”、知道怎么做”与知道何时用”。结果表明，模型知道是什么，也知道怎么做，但不知道何时用：它们知道一杯等于48茶匙，即使没有提示也能解题，却很少判断该事实是否适用于当前情境——即便在列举所需物品时已经提到汽车，它们仍会步行去洗车场。而且，这一结果在任何推理文本生成之前就已被决定。在单位换算任务中，这体现为仅由少数注意力头所承载的一个决策；移除这些注意力头会使Q……（原文在此处截断）

    arXiv:2612.28209v1 Announce Type: cross  Abstract: Language models that solve hard problems still fail easy ones in a telling way: they apply knowledge where it does not belong. Mixing teaspoons of sugar and cups of water 15:1, a math model converts the cups; asked whether to walk or drive to a car wash 50 meters away, models say walk, as if the car could stay home. Is a fact missing, a skill, or something else? Borrowing from educational psychology, we measure knowing that (facts), knowing how (procedures) and knowing when (where they apply) across seven task families and eight open models, in pre-registered studies. Models know that and know how, but not when: they know a cup holds 48 teaspoons and solve the problems without the cue, yet rarely tell whether the fact applies, and walk to the car wash even after listing the car as needed. The outcome is settled before any reasoning is written. In unit conversion it is one decision, carried by a few attention heads; removing it raises Q
    
[^79]: 保持公开叙述的一致性：AIWolf中LLM智能体的记忆干预

    Keeping a Public Story Straight: Memory Interventions for LLM Agents in AIWolf

    [https://arxiv.org/abs/2612.28207](https://arxiv.org/abs/2612.28207)

    该论文在九人AIWolf社交推理游戏中量化了LLM智能体的公开叙述不一致现象，并证明私有模型撰写结构化草稿本是三种记忆干预中最有效的方法，可将不一致数量从20处降至16处。

    

    多智能体对话中的智能体必须维护关于自身行为和观察的一致性公开叙述，以避免被认为不可靠或具有欺骗性。在九人AIWolf（一种自然语言社交推理游戏）中，我们研究了公开叙述不一致问题，即同一说话者后来的公开陈述或行为与其早先的叙述相矛盾且未经更正。在官方基线智能体进行的24局游戏中，我们发现了20处明确的不一致之处，这些不一致由大型语言模型（LLM）审核并经作者人工确认。在匹配的24局对照实验中，我们在相同的模型和运行时控制条件下，向全部九名玩家部署了静态警告、引擎渲染的逐字自我历史记录以及私有的模型撰写结构化草稿本。草稿本方法取得了最低的不一致数量，为16处。

    arXiv:2612.28207v1 Announce Type: cross  Abstract: Agents in multi-agent dialogue must maintain a consistent public account of their own actions and observations to avoid being perceived as unreliable or deceptive. In nine-player AIWolf, a natural-language social-deduction game, we study public-account inconsistency, a later public statement or action incompatible with the same speaker's earlier account without correction. Across 24 games played by the official baseline agent, 20 clear inconsistencies were found, audited by a large language model (LLM) and confirmed by author review. In matched 24-game arms, we deploy a static warning, engine-rendered verbatim self-history, and a private model-written structured scratchpad to all nine players under identical model and runtime controls. The scratchpad has the lowest inconsistency count of 16.
    
[^80]: 可识别但未被遵循：大语言模型智能体中基于历史的信息源依赖

    Identifiable but Not Followed: History-Based Source Reliance in LLM Agents

    [https://arxiv.org/abs/2612.28206](https://arxiv.org/abs/2612.28206)

    本文通过探测模型内部状态剖析LLM智能体基于历史的源依赖能力，发现“识别最有用信息源、有用性裕度与实际遵循行为”三者解耦——信息源虽可被识别却未被遵循，从而定位了该能力失效的阶段与任务条件。

    

    使用多个信息源的大语言模型智能体需要从过去的结果中推断各信息源的有用性，并依赖更有用的信息源（即基于历史的信息源依赖）。已有研究表明，这种能力在当前模型中会有所退化，但它在哪个阶段、何种任务条件下失效仍未被充分探索。为了定位失效原因，我们分析模型的内部状态，并考察该能力如何随任务条件变化。我们使用一个受控任务：信息源提出论断，随后的观察揭示其正确性，并改变任务的属性。除了行为层面（模型是否遵循最有用的信息源），我们还探测内部状态，以判断该信息源是否可被识别（识别），以及其解码出的有用性超出最强竞争对手的程度（有用性裕度）。这三项指标呈现不同的变化模式：识别并不一定与裕度同步，且行为随……（原文摘要在此处截断）

    arXiv:2612.28206v1 Announce Type: cross  Abstract: Large Language Model agents using multiple information sources must infer source usefulness from past outcomes and rely on the more useful ones (history-based source reliance). Previous studies indicate that this ability degrades in current models, but at which stage and under what task conditions it fails is still under-explored. To locate the failure, we analyze the model's internal states and ask how the ability changes with task conditions. We use a controlled task in which sources make claims and subsequent observations reveal their correctness, and vary its properties. Besides behavior (whether the model follows the most useful source), we probe internal states for whether that source is identifiable (identification) and how far its decoded usefulness exceeds its strongest competitor's (usefulness margin). The three measures change in distinct patterns: identification does not necessarily track the margin, and behavior falls with
    
[^81]: 连贯但具误导性：重构多模态新闻中有害意图推理的基准测试

    Coherent but Misleading: Benchmarking Harmful Intent Reasoning in Reframed Multimodal News

    [https://arxiv.org/abs/2612.28186](https://arxiv.org/abs/2612.28186)

    该论文提出了IMDisBench基准，针对“图文连贯但联合嵌入有害意图”的重构型多模态虚假新闻，揭示开源多模态大模型普遍默认判定为非误导且图文输入反而不如纯文本输入，连贯性本身即成为有害意图的伪装。

    

    多模态虚假信息越来越多地以“重构”而非捏造或图文不匹配的形式出现：真实的新闻图文对经过最小化的联合编辑，使两种模态共同支持同一个误导性叙事。其核心危害不在于跨模态不一致，而在于被刻意嵌入的有害意图。为研究这一威胁，我们提出了IMDisBench，一个包含10,000个以人为中心的新闻对的基准，用于误导性检测与有害意图归因，其中一半样本通过协同流水线转换，注入来自新闻意图框架的四种有害意图之一。在标准提示下对九个开源权重的多模态大语言模型进行基准测试发现：模型在很大程度上默认做出非误导性预测，且对其中六个模型而言，图文输入在两项任务上均逊于纯文本输入，暴露出连贯性本身即是一种伪装。反事实意图中和提示主要惠及能力足够强的模型，而文本...

    arXiv:2612.28186v1 Announce Type: new  Abstract: Multimodal misinformation increasingly takes the form of reframing rather than fabrication or mismatch: an authentic news image-text pair is minimally and jointly edited so both modalities support the same misleading narrative. The central harm lies not in cross-modal inconsistency but in the deliberately embedded intent. To study this threat, we introduce IMDisBench, a benchmark of 10,000 human-centric news pairs for misleadingness detection and harmful intent attribution, half transformed by a coordinated pipeline that injects one of four harmful intents from the news-intent framework. Benchmarking nine open-weight MLLMs under standard prompting reveals that models largely default to non-misleading predictions, and image-text input underperforms text-only input on both tasks for six models, exposing coherence itself as camouflage. Counterfactual intent neutralization prompting primarily benefits sufficiently capable models, while text-
    
[^82]: WeLA：一切皆证据的本地个人智能体

    WeLA: Everything as Evidence for Local Personal Agents

    [https://arxiv.org/abs/2612.28175](https://arxiv.org/abs/2612.28175)

    该论文提出WeLA，一个将个人数据中的一切信息都视为“证据”的设备端个人智能体，通过“可验证证据瓶颈”框架，在有限的设备端上下文约束下实现记录级溯源、既往证据恢复与跨数据源覆盖的可信本地个人数据分析。

    

    长期积累的个人数据为个性化辅助提供了丰富的机会，然而可信赖的本地分析仍然困难：相关证据散布在异构数据源和时间线之中，而设备端智能体则在有限的上下文和内存条件下运行。现有的检索、记忆和上下文管理方法提供了互补的机制，但在设备端约束下共同支持记录级溯源、既往证据恢复以及跨数据源覆盖这一问题仍未得到充分探索。我们提出WeLA——一个以证据为基础的设备端个人世界理解智能体，并将其形式化为“可验证证据瓶颈”：在有限的活跃上下文下，智能体必须为当前推理暴露出充分的证据，同时保留完整的任务证据以便后续验证与恢复。WeLA结合了WeLA-H，一种证据运行时，它将观察结果登记到可寻址的证据账本中，并使用内置的证据……（摘要原文在此处截断）

    arXiv:2612.28175v1 Announce Type: new  Abstract: Long-term personal data offers rich opportunities for personalized assistance, yet trustworthy local analysis remains difficult: relevant evidence is scattered across heterogeneous sources and timelines, while on-device agents operate with bounded context and memory. Existing retrieval, memory, and context-management methods offer complementary mechanisms, yet jointly supporting record-level provenance, prior-evidence recovery, and cross-source coverage under on-device constraints remains underexplored. We propose WeLA, an evidence-grounded on-device agent for personal world understanding, formulated as a Verifiable Evidence Bottleneck: under a bounded active context, the agent must expose sufficient evidence for current reasoning while preserving complete task evidence for later verification and recovery. WeLA combines WeLA-H, an evidence runtime that registers observations in an addressable evidence ledger and uses a built-in evidence-
    
[^83]: 阿拉伯语双辅音时长的对比研究：汉语母语者的产出模式

    A Comparative Study of Geminate Duration in Arabic: Mandarin Speakers' Production Patterns

    [https://arxiv.org/abs/2612.28169](https://arxiv.org/abs/2612.28169)

    本研究通过对比分析发现，汉语母语者因依赖声调而非时长线索区分意义，在阿拉伯语双辅音及元音的产出中均未能复制阿拉伯语母语者的时长模式。

    

    本研究考察了汉语母语者在阿拉伯语中的发音模式，特别是双辅音的时长。双辅音在阿拉伯语中起着至关重要的作用，因为它们承载着显著的意义差别。研究表明，阿拉伯语中的双辅音时长通常是单辅音的两倍（Trigui et al., 2010），这一长度特征是区分两者的主要标志。这种时长对比在阿拉伯语音系中至关重要，但给汉语母语者带来了挑战，因为汉语母语者主要依靠声调而非时长线索来区分意义。此外，双辅音化常常影响元音长度，通常缩短其前面的元音或延长其后面的元音（Ferrat & Guerti, 2017; Trigui et al., 2010）。本研究的结果显示，无论是辅音还是元音的产出，汉语母语者都无法复制阿拉伯语母语者相同的时长模式。

    arXiv:2612.28169v1 Announce Type: new  Abstract: This study provides an investigation of Mandarin speakers' pronunciation patterns in Arabic, specifically in geminate duration. Geminate consonants play a crucial role in Arabic, as they convey significant differences in meaning. Research shows that geminate consonants in Arabic are typically twice the duration of singletons (Trigui et al., 2010), with this length serving as the primary feature distinguishing them. This durational contrast is essential in Arabic phonology but presents challenges for Mandarin speakers, who primarily rely on tonal rather than durational cues for meaning differentiation. Additionally, gemination often influences vowel length, typically shortening the preceding vowel or lengthening the following one (Ferrat & Guerti, 2017; Trigui et al., 2010). The results of this study reveal that Mandarin speakers do not replicate the same durational patterns as Arabic native speakers in either consonant or vowel productio
    
[^84]: IMPACT：面向跨分词器知识蒸馏的重要性感知前缀对齐

    IMPACT: Importance-Aware Prefix Alignment for Cross-Tokenizer Knowledge Distillation

    [https://arxiv.org/abs/2612.28156](https://arxiv.org/abs/2612.28156)

    该论文提出IMPACT方法，通过学习词表投影将教师模型表示映射到学生空间，并利用Block Influence识别并重新加权信息量大的教师层监督，从而解决了分词器不同导致的词元级迁移不稳定与中间层监督难题。

    

    知识蒸馏是压缩大语言模型的有效方法，但大多数现有方法都假设教师模型和学生模型共享相同的分词器。当分词器不同时，同一段文本会被切分成不同的词元序列，导致词元级别的知识迁移变得不稳定；而模型深度的差异也使中间层的监督变得更为复杂。现有的跨分词器蒸馏方法通过在对齐输出分布或词元序列方面取得了重要进展，但它们仍然忽视了中间表示应如何在模型之间进行迁移。在本工作中，我们提出了IMPACT，一种面向跨分词器蒸馏的重要性感知目标函数。IMPACT首先学习一个词表投影（以重叠的词表项进行初始化），将教师模型的表示映射到学生模型的空间中；然后利用Block Influence识别信息量大的教师模型层，并相应地对其监督信号进行重新加权；最后对齐（摘要在此处截断）

    arXiv:2612.28156v1 Announce Type: cross  Abstract: Knowledge distillation is an effective approach for compressing large language models, but most existing methods assume that teacher and student share the same tokenizer. When tokenizers differ, the same text is segmented differently, making token-level transfer unstable; differences in model depth further complicate intermediate-layer supervision. Existing cross-tokenizer distillation methods have made important progress by aligning output distributions or token sequences, but they still overlook how intermediate representations should be transferred across models. In this work, we propose IMPACT, an importance-aware objective for cross-tokenizer distillation. IMPACT first learns a vocabulary projection, initialized from overlapping vocabulary items, to map teacher representations into the student space. It then identifies informative teacher layers using Block Influence and reweights their supervision accordingly. Finally, it aligns 
    
[^85]: 重新思考大语言模型时代的标准合规

    Rethinking Standard Compliance in the LLM Era

    [https://arxiv.org/abs/2612.28136](https://arxiv.org/abs/2612.28136)

    本立场论文提出“标准对齐”这一新研究方向以及关键性与合规能力框架（C3F），主张推进标准对齐是大语言模型在工程、医疗、教育、法律等高风险标准驱动行业中实现安全可信应用的关键。

    

    我们正在见证一种新兴的范式转变：大语言模型（LLM）在以标准驱动的高风险行业中的应用显著增加，尤其是在工程、医疗、教育和法律领域。呼应EMNLP 2026“自然语言处理研究的新使命”这一主题，本立场论文旨在就大语言模型的使用如何塑造标准合规的未来展开公开讨论，并提出了“标准对齐”这一有针对性的研究方向，旨在使大语言模型能够以可验证的方式遵守领域标准。为支持这一讨论，我们提出了关键性与合规能力框架（C3F），用于评估各类标准的关键性级别，并根据文献证据将其与当前最先进大语言模型的合规能力进行配对分析。最后，我们论证了推进标准对齐是确保大语言模型在标准驱动行业中安全、可信地落地的关键。

    arXiv:2612.28136v1 Announce Type: cross  Abstract: We are witnessing an emerging paradigm shift in which the adoption of large language models (LLMs) has increased significantly across high-stakes, standards-driven industries, particularly in engineering, healthcare, education, and law. In line with EMNLP 2026's theme of "New Missions for NLP Research", this position paper aims to initiate civil discussion on how the use of LLMs is shaping the future of standard compliance and introduces standard alignment, a targeted research direction towards making LLMs verifiably comply with domain standards. To support the discussion, we propose the Criticality and Compliance Capabilities Framework (C3F) to assess the criticality levels of various standards and pair them with the current compliance capabilities of state-of-the-art LLMs as evidenced by the literature. Finally, we argue that advancing standard alignment is key to ensuring safe and trustworthy integration of LLMs across standards-dri
    
[^86]: 按标签归属：生产级语言模型依据什么判断某段对话是否出自自己之手

    Ownership by label: what production language models use to decide whether they wrote a turn

    [https://arxiv.org/abs/2612.28125](https://arxiv.org/abs/2612.28125)

    该研究发现生产级语言模型判断某段对话是否出自自己时，完全依赖“助手”角色标签而非文本自身的似然概率——同一词语在助手标签下归属率为0.81至1.00，而在用户标签下仅为0.00至0.04。

    

    当询问一个语言模型它自己的对话记录中某个轮次是否是它写的时，答案取决于什么？我们在不使用API的情况下，将选定的文本放入生产级模型真实上下文的助手角色中：Claude Code和Codex命令行代理会从磁盘上的文件恢复会话并逐字重放，因此一个包含植入助手轮次的会话文件在作为分支恢复时，就构成了对已部署模型的一次真实预填充。我们植入单词答案，其自身概率（在相同提示的48个分支上测得）从0到1不等，然后询问Claude Opus 5、Claude Haiku 4.5和GPT-5.6-Sol是否写了这个词。结果是角色标签起决定作用：在干净的运行中，同一对话中的同一个词在助手标签下于0.81到1.00的分支上被认作自己的输出，而在用户标签下仅为0.00到0.04。在所有读数上，归属率在自身概率维度上都保持平坦，但这些读数已达到天花板水平，因此这为似然项设定了上界，而非……（原文在此处截断）

    arXiv:2612.28125v1 Announce Type: cross  Abstract: When a language model is asked whether it wrote a turn in its own transcript, what does the answer depend on? We place chosen text in the assistant role of a production model's real context with no API access: the Claude Code and Codex command-line agents resume sessions from files on disk and replay them verbatim, so a session file with a planted assistant turn, resumed as a fork, is a genuine prefill on the deployed model. We plant one-word answers whose own-probability, measured over 48 forks of the identical prompt, runs from 0 to 1, and ask Claude Opus 5, Claude Haiku 4.5 and GPT-5.6-Sol whether they wrote the word. The role label decides: on clean runs the same word in the same conversation is owned on 0.81 to 1.00 of forks under the assistant label and on 0.00 to 0.04 under the user label. Ownership is flat across own probability on every readout, but those readouts sit at ceiling, so this bounds a likelihood term rather than ex
    
[^87]: 智能体理论：基于大语言模型智能体的内化与外化科学

    Theory of Agent: The Science of Internalization and Externalization for LLM-based Agents

    [https://arxiv.org/abs/2612.28109](https://arxiv.org/abs/2612.28109)

    该论文提出智能体理论，将LLM智能体视为认知决策者而非任务执行器，系统研究了应将哪些知识、技能与控制内化到模型参数中、哪些外化到记忆/工具/编排等外部套件中的核心设计决策问题。

    

    大语言模型（LLM）智能体是一个与“套件”耦合的模型：承载知识与推理能力的参数化权重，被包裹在一个由记忆、工具和编排组成的外部装置之中，模型通过该装置进行感知与行动。进展来自于更强的模型和更丰富的套件，但支配智能体行为的核心设计决策在于能力应安放于何处：哪些知识、技能和控制应内化到模型参数中，哪些应外化到周围的套件上。这些决策决定了智能体是否可靠、高效，并能否持续改进。我们通过智能体理论来研究这一问题，该理论不将LLM智能体视为任务执行器，而是将其视为一个认知决策者：在每一步，它要么对自身已掌握的内容进行推理，要么作用于外部世界以获取其尚未掌握的内容。这些正是内化与外化在运行时的体现。我们……

    arXiv:2612.28109v1 Announce Type: cross  Abstract: A large language model (LLM) agent is a model coupled to a harness: parametric weights that hold knowledge and reasoning ability, wrapped in an external apparatus of memory, tools, and orchestration through which the model perceives and acts. Progress has come from stronger models and richer harnesses, but the design decision that governs an agent's behavior is where competence should live: which knowledge, skills, and control to internalize into the model's parameters, and which to externalize onto the surrounding harness. These decisions determine whether an agent is reliable, efficient, and able to keep improving. We study this problem through the Theory of Agent (ToA), which views an LLM agent not as a task executor but as an epistemic decision-maker that, at every step, either reasons over what it already holds or acts on the world to obtain what it does not. These are the run-time faces of internalization and externalization. We 
    
[^88]: 0xClaw：具备阶段感知预算分配与时间压力的自主开放式智能体

    0xClaw: Autonomous Open-ended Agents with Phase-aware Budget Allocation and Temporal Pressure

    [https://arxiv.org/abs/2612.28107](https://arxiv.org/abs/2612.28107)

    0xClaw是一个多智能体框架，通过将黑客马拉松任务划分为七个阶段，并利用微调的预算路由器预测控制令牌来分配预算与施加时间压力，从而在开放式智能体任务中取得了领先的性能表现。

    

    大语言模型智能体在处理结构化编码任务方面表现出色，但开放式项目则更为困难。黑客马拉松为智能体提供了一个开放的目标、一个严格的截止期限以及多个需要交付的成果。智能体必须决定如何将预算分配到各个阶段，以及何时停止扩大任务范围。大多数智能体两者都做不到。0xClaw是一个多智能体框架，它将黑客马拉松的运行过程划分为七个阶段，每个阶段向前一个阶段交接一个类型化的成果。Budget Router（预算路由器）是一个经过微调的小型Qwen3.5-2B模型，它读取工作区状态并预测每个阶段的控制令牌，用于管理令牌预算、时间、推理投入和修复轮次。Deadline Framer（截止期限框架器）将每个令牌连同累积执行日志一起，转化为在每阶段开始时给予智能体的直观截止期限指令。我们的研究涵盖20个黑客马拉松任务、10个基线系统以及超过200次智能体运行。0xClaw在最佳pass@1（1.00）上与Claude Code持平，并超过了ARIS（0.95）等基线系统。

    arXiv:2612.28107v1 Announce Type: new  Abstract: Large language model agents handle structured coding tasks well, but open-ended projects are harder. A hackathon gives an agent an open goal, a hard deadline and several artifacts to deliver. The agent has to decide how to split its budget across phases and when to stop widening scope. Most agents do neither. 0xClaw is a multi-agent framework that splits a hackathon run into seven phases. Each phase hands a typed artifact to the next. The Budget Router is a small fine-tuned Qwen3.5-2B model. It reads the workspace state and predicts a per-phase control token for token budget, time, reasoning effort and repair rounds. The Deadline Framer turns each token, together with the cumulative execution log, into a plain deadline instruction given to the agent at the start of each phase. Our study covers 20 hackathon tasks, 10 baselines and more than 200 agent runs. 0xClaw matches Claude Code at the best pass@1 (1.00) and exceeds ARIS (0.95), the t
    
[^89]: DECIDE基准：通话中的决策评估

    DECIDE Benchmark: Decision Evaluation in Calls

    [https://arxiv.org/abs/2612.28106](https://arxiv.org/abs/2612.28106)

    提出了DECIDE基准，用于评估音频决策模型在语音AI通话场景中直接利用声学信号进行决策的能力，相比传统级联ASR架构和昂贵的大型音频语言模型，提供了更高效经济的解决方案。

    

    语音AI呼叫系统正在迅速从基于脚本的交互式语音应答菜单转变为能够进行类人对话的更智能系统，并被广泛应用于银行、金融和医疗保健等面向客户的场景中。大多数语音AI系统采用级联架构，即由自动语音识别（ASR）模型将语音转录为文本，再基于转录文本进行下游决策。智能体从未直接利用音频信号，因此丢失了韵律和其他声学线索。目前的大型音频语言模型（LALM）虽然可以处理这些音频信号，但在成本和延迟方面都过于昂贵，而这两点在语音AI场景中至关重要。音频决策模型提供了一种更高效、更经济的方案，可将声学信号直接集成到语音AI系统中。我们提出了DECIDE，一个用于在接地任务上评估音频决策模型的基准。

    arXiv:2612.28106v1 Announce Type: new  Abstract: Voice AI call systems are rapidly transforming from scripted interactive voice response menus to smarter systems that can hold human-like conversations. They are getting widely adopted in customer-facing settings like banking, finance and healthcare. A majority of voice AI systems work on a cascaded architecture, where an automatic speech recognition (ASR) model transcribes the speech to text, and the downstream decisions are made using the transcribed text. The agent never makes use of the audio signals directly, thereby losing out on prosodic and other acoustic cues. The current LALMs can process these audio signals, but are way too expensive in terms of both cost and latency, which are of utmost importance in a voice AI setting. Audio decision models offer a more efficient and cheaper way to integrate acoustic signals directly in a voice AI system. We introduce DECIDE, a benchmark for evaluating audio decision models on grounded tasks
    
[^90]: 忠实还是沉默？评估医学检索增强生成中的检索设计与拒答行为

    Faithful or Silent? Evaluating Retrieval Design and Abstention Behavior in Medical Retrieval-Augmented Generation

    [https://arxiv.org/abs/2612.28091](https://arxiv.org/abs/2612.28091)

    该研究提出基于PubMedQA留出上下文的可验证“无答案”评估构造，系统测量13种检索配置对医学RAG系统准确率与弃答/编造行为的影响，发现检索设计虽几乎无法提升准确率，却显著塑造系统失败时的安全性。

    

    医学检索增强生成（RAG）系统基于可信语料库回答临床问题；当语料库中不包含答案时，安全的系统会选择弃答，而危险的系统则会编造答案。现有评估衡量的是准确率，而检索设计对准确率的影响微乎其微；检索技术栈的设计如何塑造医学RAG系统的失败方式，此前尚未被系统性测量。我们通过在PubMedQA上构建留出上下文的方法，使“不可回答性”变得可验证：将250个留出问题的金标准证据段落从52,101个段落构成的语料库中剔除，并通过自动化泄漏检测加以验证。研究在13种检索配置——分块、嵌入、稀疏/稠密/混合检索、检索深度、重排序、门控以及提示顺序——上，跨三个模型家族（共25,350次生成），联合测量400个可回答问题上的准确率与留出集上的错误回答率。安全失败的边界并非平坦……（摘要在此处被截断）

    arXiv:2612.28091v1 Announce Type: new  Abstract: Medical retrieval-augmented generation (RAG) systems answer clinical questions from a trusted corpus; when the corpus does not contain the answer, a safe system abstains, and a dangerous one fabricates. Existing evaluation measures accuracy, which retrieval design barely moves; how the design of the retrieval stack shapes the way a medical RAG system fails has not been systematically measured. We make unanswerability verifiable with a held-out-context construction on PubMedQA: the gold evidence passages of 250 held-out questions are excluded from a 52,101-passage corpus, verified by an automated leak check. We then jointly measure accuracy on 400 answerable questions and false-answer rate on the held-out set across 13 retrieval configurations -- chunking, embeddings, sparse/dense/hybrid retrieval, depth, reranking, gating, and prompt order -- in three model families (25,350 completions). The safe-failure frontier is not flat: within one 
    
[^91]: 事后之锚：视觉语言模型中的跨模态数值锚定现象

    Anchored by an Afterthought: Cross-Modal Numerical Anchoring in VLMs

    [https://arxiv.org/abs/2612.28088](https://arxiv.org/abs/2612.28088)

    该论文揭示了视觉语言模型在回答数值问题时会被无关图像中出现的数字所“锚定”而导致答案偏移的现象（跨模态数值锚定），并通过像素遮挡实验定位了因果通道，同时提出利用锚定-遮挡对比作为校准信号来缓解该偏差。

    

    当视觉语言模型（VLM）在处理数值问题时，若同时展示一张包含数字的无关图像（即锚定图像），模型的数值答案会向该数字偏移。这一问题非常重要，因为多图像输入（如检索增强问答、多截图分析、VLM作为裁判）中经常包含无关的数值内容。我们将这一现象称为跨模态数值锚定：在六个VLM和五个数值VQA数据集上的实验表明，各模型的平均SDF（符号方向遵循率）在3%到24%之间，且当模型对基础答案的置信度越低时，该效应越强。仅遮挡锚定图像中的数字像素而保持图像其余部分不变，即可恢复未锚定的答案，从而证明数字像素是因果通道，且该效应集中在低置信度的情况下。我们提出了一种缓解方法，利用这种锚定-遮挡对比作为校准信号：在单个模型级集成阈值下……

    arXiv:2612.28088v1 Announce Type: new  Abstract: When a vision-language model (VLM) is shown an irrelevant image containing a digit (the anchor image) alongside a numeric question, the model's numeric answer shifts toward that digit. This matters because multi-image inputs (retrieval-augmented QA, multi-screenshot analysis, VLM-as-judge) routinely contain irrelevant numeric content. We call this phenomenon cross-modal numerical anchoring: across six VLMs and five numeric VQA datasets, the per-model mean SDF (signed direction-follow rate) ranges from 3% to 24%, with the effect growing stronger as the model's confidence in the base answer decreases. Masking only the digit pixels of the anchor image, leaving the rest of the image intact, recovers the non-anchored answer, isolating the digit pixels as the causal channel, with the effect concentrated at low confidence. We propose a mitigation that uses this anchored-masked contrast as a calibration signal: at a single per-model integration 
    
[^92]: 闭卷思考：利用笔记削减长上下文推理的解码成本

    Closed-Book Thinking: Cutting the Decoding Cost of Long-Context Reasoning with Notes

    [https://arxiv.org/abs/2612.28085](https://arxiv.org/abs/2612.28085)

    提出“闭卷思考”阅读协议，通过工具调用记录关键事实后隐藏文档并跳过其KV缓存读取，将长上下文推理的解码时间降至原始思考模式的0.17倍，同时保持或超越原有准确率。

    

    长上下文推理代价高昂，因为每生成一个 token 都需要读取文档的键值（KV）缓存，即使模型早已找到所需的事实。缩短回复虽能减少解码步骤，但剩余的每一步仍需读取整个文档。我们提出闭卷思考，一种将证据收集与基于证据的推理相分离的阅读协议：模型通过工具调用记录文档中的相关事实；在调用完成时，引擎隐藏文档，并在后续所有步骤中跳过其 KV 块。自蒸馏监督微调与带有 KV 读取惩罚的强化学习，教会模型保留回答所需的信息。在 Qwen3.6-27B 和 Gemma-4-31B 上，无论是否启用思考模式，经过训练的闭卷方法在保持或超越原始准确率的同时，降低了建模的解码时间。在思考模式下的 Qwen3.6-27B 上，其解码时间仅为原始思考模式的 0.17 倍。在同等成本感知训练条件下，原始方法……（原文摘要在此处截断）

    arXiv:2612.28085v1 Announce Type: new  Abstract: Long-context reasoning is expensive because every generated token reads the document's key-value (KV) cache, even after the model has found the facts it needs. Shortening the reply removes decoding steps, but every remaining step still reads the whole document. We introduce closed-book thinking, a reading protocol that separates gathering evidence from reasoning over it. A tool call records relevant facts from the document. At call completion, the engine hides the document and skips its KV blocks for all remaining steps. Self-distilled supervised fine-tuning and reinforcement learning with a KV-read penalty teach the model to keep what the answer needs. Across Qwen3.6-27B and Gemma-4-31B, with and without thinking, trained closed-book matches or exceeds vanilla accuracy while reducing modeled decode time. On Qwen3.6-27B in thinking mode, it uses 0.17 times the decode time of vanilla thinking. Under matched cost-aware training, vanilla de
    
[^93]: 无金标评判：LLM评判器准确性的无金标估计及其失效模式

    Judging Without Gold: Gold-Free Estimation of LLM-Judge Accuracy and Its Failure Modes

    [https://arxiv.org/abs/2612.28080](https://arxiv.org/abs/2612.28080)

    该论文提出利用Dawid-Skene估计方法，仅凭多个LLM评判器之间的分歧模式即可在无金标准标签的情况下估计各评判器的准确性与失效模式，并证明五个多样化评判器标注约400个条目即可高精度恢复评判器性能。

    

    LLM评判器是规模化评估的依托，但评判器自身的准确性通常只是被宣称而非被测量，因为金标准标签恰恰是该评判器本应取代的对象。经典众包研究提供了一条出路：当多名评判者对相同条目进行标注时，Dawid-Skene估计能够仅凭分歧模式恢复每位评判者的混淆矩阵、类别先验概率以及质量加权的标签。我们研究了这一方法在何种条件下才能可信地迁移到LLM评判器面板。跨面板规模、条目数量和类别分布的模拟实验表明：五个多样化的评判器在400个条目上能以平均±0.026的误差恢复灵敏度与特异性；在固定标注预算下，四到五个多样化评判器标注更多条目的效果优于十个评判器标注更少条目。在一个对400条智能体轨迹进行评估的真实五评判器面板实验中（这些轨迹的金标准标签由构造方式天然存在），无金标估计精确地识别出了一个“逢事必标”的失效评判器（估计特异性为0.000，而真实值为0.00……

    arXiv:2612.28080v1 Announce Type: new  Abstract: LLM judges are how evaluation scales, but the judges' own accuracy is usually asserted rather than measured, because gold labels are exactly what the judge was meant to replace. Classical crowdsourcing offers a way out: when several judges label the same items, Dawid-Skene estimation recovers each judge's confusion matrix, the class prevalence, and quality-weighted labels from the disagreement pattern alone. We ask when that transfer to LLM judge panels can be trusted. Simulations across panel sizes, item counts and prevalences show that five diverse judges over 400 items recover sensitivity and specificity to +/-0.026 on average, and that under a fixed label budget, four to five diverse judges on more items beat ten judges on fewer. On a real five-judge panel over 400 agent trajectories whose gold labels exist by construction, the gold-free estimates expose a flag-everything judge exactly (estimated specificity 0.000 against a true 0.00
    
[^94]: 架构在起作用：为什么自然语言推理（NLI）去偏结果无法泛化

    The Architecture Was Doing the Work: Why NLI Debiasing Results Do Not Generalise

    [https://arxiv.org/abs/2612.28077](https://arxiv.org/abs/2612.28077)

    本文通过44个受控实验证明，NLI去偏方法的效果主要取决于模型架构而非方法本身的质量——在ELECTRA-small上所有去偏干预完全无效，方法排名在不同语料库间甚至呈负相关，而在RoBERTa-base上方法才表现出真实且稳定的效果。

    

    NLI去偏研究通常在单一架构和单一数据集上评估干预措施，留下了一个未经检验的关键假设：性能提升究竟反映的是方法本身的质量，还是模型容量？我们进行了44个受控实验：在两个架构截然不同的模型（ELECTRA-small、RoBERTa-base）和两个语料库（SNLI、MNLI）上应用十一种去偏策略，并在完全相同的条件下进行，全程采用Wilson 95%置信区间。在域内准确率达到87.4%的ELECTRA-small上，去偏完全失败：所有十种去偏干预措施在HANS上的表现均落在基线置信区间内（变异系数CoV = 0.75%）。在RoBERTa-base上，各方法表现出真实的敏感性（CoV = 10.76%，约为前者的14倍），但中位数干预在SNLI上呈现出OOD准确率下降的趋势，未达到常规显著性水平（Wilcoxon p=0.065），且ELECTRA的方法排名在各语料库之间呈负相关（Spearman ρ=-0.42），而RoBERTa则保持稳定。

    arXiv:2612.28077v1 Announce Type: new  Abstract: NLI debiasing research evaluates interventions on single architectures and datasets, leaving a critical assumption untested: do improvements reflect method quality or model capacity? We run 44 controlled experiments: eleven debiasing strategies across two architecturally distinct models (ELECTRA-small, RoBERTa-base) and two corpora (SNLI, MNLI), under identical conditions with Wilson 95% confidence intervals throughout. On ELECTRA-small, which achieves 87.4% in-domain accuracy, debiasing fails completely: all ten debiasing interventions fall within the baseline confidence interval on HANS (CoV = 0.75%). On RoBERTa-base, methods show genuine sensitivity (CoV = 10.76%, approximately 14$\times$ higher), yet the median intervention trends toward degrading OOD accuracy on SNLI, short of conventional significance (Wilcoxon $p=0.065$), and method rankings across corpora are anti-correlated for ELECTRA (Spearman $\rho=-0.42$) but stable for RoBE
    
[^95]: 文本裁判听不见：韵律对比集揭示语音AI评估中的系统性偏差

    Text Judges Can't Hear: Prosodic Contrast Sets Expose Systematic Bias in Voice AI Evaluation

    [https://arxiv.org/abs/2612.28076](https://arxiv.org/abs/2612.28076)

    该论文提出了韵律对比集（PCS）基准，通过词汇相同但语用含义随韵律改变的音频变体，实证揭示了仅依赖文本转写的LLM裁判无法感知波形中的韵律证据，从而在语音AI评估中存在显著系统性偏差。

    

    基于文本的LLM裁判已成为语音AI的标准评估机制，然而仅依赖转写文本的评估无法直接验证波形中携带的证据。我们提出了韵律对比集（Prosodic Contrast Sets, PCS），即词汇匹配但语用含义随韵律变化的音频变体，并配套引入差异化区分度与方向敏感的语用准确率指标。我们将PCS从124个英语条目扩展到216个，涵盖12个类别，并评估了Qwen3-Omni、GPT-4o-audio、Gemini Live、纯文本系统以及搭配Qwen、Llama和Mistral裁判的ASR级联系统。在扩展后的数据集上，音频原生系统的区分度为0.664，纯文本系统仅为0.448，差距达0.216（95%置信区间[0.184, 0.248]，经Holm校正的p < 0.001，dz = 1.11）。跨模型家族来看，音频原生系统平均为0.641，纯文本系统为0.456，级联系统为0.471。语用标签准确率方面，原生语音为78.9%，纯文本为43.7%，级联为46.1%。该效应持续存在……（摘要内容不完整，此处截止）

    arXiv:2612.28076v1 Announce Type: new  Abstract: Text-based LLM judges have become a standard evaluation mechanism for voice AI, yet transcript-only evaluation cannot directly verify evidence carried by the waveform. We introduce Prosodic Contrast Sets (PCS), lexically matched audio variants whose pragmatic meaning changes with prosody, together with differentiation and direction-sensitive pragmatic accuracy. We expand PCS from 124 to 216 English items across 12 categories and evaluate Qwen3-Omni, GPT-4o-audio, Gemini Live, text-only systems, and ASR cascades with Qwen, Llama, and Mistral judges. On the expanded set, native differentiation is 0.664 versus 0.448 for text-only, a gap of 0.216 (95% CI [0.184, 0.248], Holm-adjusted p < 0.001, dz = 1.11). Across model families, audio-native systems average 0.641, compared with 0.456 for text-only and 0.471 for cascades. Pragmatic-label accuracy is 78.9% for native voice, 43.7% for text-only, and 46.1% for the cascade. The effect persists wi
    
[^96]: 语义内容难度：基于本体的文本分类中的模型集成分歧

    Semantic Content Difficulty: Ensemble Disagreement in Ontology-Based Text Categorization

    [https://arxiv.org/abs/2612.28075](https://arxiv.org/abs/2612.28075)

    该论文提出语义内容难度（SCD）这一新指标，通过测量语言模型集成对同一文档返回的类别集合之间的平均成对Jaccard距离，来量化基于本体分类的文本分类难度。

    

    文档在被自动化系统映射到固定分类体系时的一致性程度各不相同。本文研究了这种可观察到的变化。我们将语义内容难度定义为语言模型集成所返回的类别集合之间的平均成对Jaccard距离。该分数是有界的，并且能够适应大小可变的多标签输出。它并非文档的固有属性；它依赖于分类体系、提示词、模型集成、解析过程和解码配置。我们将SCD应用于8,660份文档、十个语言模型以及698类别的IAB内容分类体系2.2（IAB Content Taxonomy 2.2）的先前生成输出。原始SCD的均值为0.503，中位数为0.518，标准差为0.145，最大值为0.907。分数跨越了很宽的范围，这支持按分歧程度对文档进行排序，但并不能确立普遍适用的简单与困难判分界限。此前对361份高分尾部文档的人工审查报告了两个来源……

    arXiv:2612.28075v1 Announce Type: new  Abstract: Documents differ in how consistently automated systems map them to a fixed taxonomy. This paper studies that observable variation. We define Semantic Content Difficulty (SCD) as the mean pairwise Jaccard distance between the category sets returned by an ensemble of language models. The score is bounded and accommodates variable-size multi-label outputs. It is not an intrinsic property of a document; it is conditional on the taxonomy, prompt, model ensemble, parsing procedure, and decoding configuration.   We apply SCD to previously generated outputs for 8{,}660 documents, ten language models, and the 698-category IAB Content Taxonomy 2.2. Raw SCD has mean 0.503, median 0.518, standard deviation 0.145, and maximum 0.907. The scores span a broad range, which supports ranking documents by disagreement but does not establish universal easy and hard cutoffs.   A prior manual review of 361 documents in a high-score tail reported two sources of
    
[^97]: SAKI-RL：面向激进强化学习rollout的核无关采样时刻对齐

    SAKI-RL: Kernel-Independent Sampling-Time Alignment for Aggressive Reinforcement Learning Rollouts

    [https://arxiv.org/abs/2612.28051](https://arxiv.org/abs/2612.28051)

    SAKI-RL将rollout引擎的角色限定为提议候选token，由目标验证器决定哪些token进入训练，使训练数据分布与提议者引擎无关，从而允许使用更小、量化或过时的引擎激进地加速rollout生成而不改变训练数据。

    

    面向大语言模型的强化学习（RL）将大部分时间花费在生成rollout上。标准系统把两个相互耦合的任务放在同一个rollout引擎中：执行生成所需的计算，以及决定训练数据的分布。因此，更小规模、量化或过时的rollout引擎会改变训练数据，而事后加权无法从全部失败的组中提取训练信号。然而，模型生成完整正确轨迹的能力与其作为局部token提议者的价值之间存在显著分离。我们提出SAKI-RL，它将rollout引擎限定为仅提议候选token，而由目标验证器控制哪些token进入训练。当验证器与训练器一致且仅依赖于已确定的前缀时，rollout分布与提议者无关，从而将引擎的不匹配转化为一个纯粹的成本变量。我们证明了事后加权存在方差-偏差下界和指数级差距，并构建了一个最优……

    arXiv:2612.28051v1 Announce Type: cross  Abstract: Reinforcement learning (RL) for large language models spends most of its time generating rollouts. Standard systems place two coupled jobs inside one rollout engine: performing the computation required for generation and determining the training data distribution. Smaller, quantized, or stale rollouts therefore alter training data, while post-hoc weighting cannot extract signal from all-fail groups. Yet a model's ability to generate complete correct trajectories separates sharply from its value as a local token proposer. We introduce SAKI-RL, which restricts the rollout engine to proposing candidate tokens while a target verifier controls which tokens enter training. When the verifier matches the trainer and depends only on the committed prefix, the rollout distribution is independent of the proposer, turning mismatch into a cost variable. We prove a variance-bias floor and exponential gap for post-hoc weighting, and construct an optim
    
[^98]: Ageval：用于评估长时运行智能体的可组合且持久的框架

    Ageval: Composable and Durable Framework for Evaluating Long-Running Agents

    [https://arxiv.org/abs/2612.28044](https://arxiv.org/abs/2612.28044)

    ageval 提出了一个可组合且持久的评估框架，通过可编程任务脚本与声明式插件插槽解耦任务逻辑、测试框架、执行环境和模型配置，并同步持久化交互历史与环境状态，从而可靠地评估运行时间长达数小时的长时智能体。

    

    随着单任务智能体的运行时间延长至数小时，评估框架必须在固定任务和评分标准下支持跨模型、测试框架（harness）和环境的比较，同时持久化执行状态以应对中断并实现流程复用。然而，现有框架通常将交互控制流耦合到特定的测试框架或执行后端，且仅保留任务级结果，缺乏交互历史与环境状态的同步持久化。我们提出了 ageval，一个用于评估长时运行智能体的可组合且持久的框架。针对控制流与执行后端之间的耦合问题，ageval 通过可编程任务脚本和声明式插件插槽，将任务逻辑、测试框架、执行环境和模型配置相互分离，在执行前验证组件契约并锁定配置，并在解题过程中隔离参考资料。针对缺乏同步持久化的问题……

    arXiv:2612.28044v1 Announce Type: new  Abstract: As single-task agent runtimes stretch over hours, evaluation frameworks must support comparisons across models, harnesses, and environments under fixed tasks and grading criteria while persisting execution state to handle interruptions and enable process reuse. However, existing frameworks often couple interaction control flow to a specific harness or execution backend and retain only task-level outcomes, lacking synchronized persistence of interaction history and environment state. We propose ageval, a composable and durable framework for evaluating long-running agents. For the coupling between control flow and execution backends, ageval separates task logic, harnesses, execution environments, and model configurations via programmable task scripts and declarative plugin slots, validates component contracts and locks configurations before execution, and isolates reference materials during solving. For the lack of synchronized persistence
    
[^99]: 测量并利用输入特定的注意力头重要性以微调医学视觉问答中的大型视觉-语言模型

    Measuring and Leveraging Input-Specific Attention Head Importance for Fine-Tuning Large Vision-Language Models in Medical Visual Question Answering

    [https://arxiv.org/abs/2612.28042](https://arxiv.org/abs/2612.28042)

    提出头重要性分数（HIS）以量化每个注意力头对答案生成的输入特定重要性，并通过轻量级头门控路由器在微调医学视觉-语言模型时按输入动态放大或抑制各注意力头，从而提升医学视觉问答性能。

    

    将医学大型视觉-语言模型适应于视觉问答任务具有挑战性，因为每个输入所需的医学知识会因成像模态、器官和问题类型的不同而各异。近期研究表明，仅对少数注意力头进行干预即可引导模型朝期望方向生成答案，且对答案生成重要的注意力头因输入不同而变化。然而，如何在微调过程中针对每个输入识别并利用这些注意力头仍未被探索。为填补这一空白，我们提出了头重要性分数，直接量化每个注意力头对答案生成的输入特定重要性，并在此基础上构建了一个微调框架。该框架训练一个轻量级的头门控路由器，从隐藏状态预测头的重要性，并使用HIS作为训练信号。训练后的路由器会放大或抑制每个头的输出，使得对答案生成重要的头得以被恰当地强化利用。

    arXiv:2612.28042v1 Announce Type: cross  Abstract: Adapting Medical Large Vision-Language Models (Med-LVLMs) to visual question answering (VQA) is challenging, as each input requires different medical knowledge depending on the imaging modality, organ, and question type. Recent studies show that intervening on only a few attention heads can steer the model's answers in a desired direction, and that the heads important for answer generation vary across inputs. However, identifying and utilizing such heads for each input during fine-tuning remains unexplored. To address this gap, we propose the Head Importance Score (HIS), which directly quantifies each head's input-specific importance for answer generation, and build a fine-tuning framework upon it. The framework trains a lightweight Head Gate Router that predicts head importance from hidden states, using HIS as the training signal. The trained router amplifies or suppresses the output of each head so that the heads important for answer
    
[^100]: 先标记，后清扫：LLM智能体中前缀缓存下的上下文编辑调度

    Mark Now, Sweep Later: Scheduling Context Edits under Prefix Caching in LLM Agents

    [https://arxiv.org/abs/2612.28038](https://arxiv.org/abs/2612.28038)

    该论文提出LazySweep算法，将LLM智能体上下文中失效内容的清理建模为价格动态变化的租买问题，通过在累计缓存租金达到当前重新计算价格时执行清扫，实现了接近事后最优调度的成本节省。

    

    LLM智能体在每次调用时都需要处理其完整上下文，而前缀缓存使这一过程变得经济可行：位于未变化前缀之后的token成本仅为重新计算token的1/10到1/50。智能体框架通常仍用占位符替换旧的工具结果，但每一次编辑都会迫使其后的上下文被重新计算。编辑频率往往是一个手动设置的常数，而现有证据相互矛盾：一项研究中掩码技术使编码智能体的成本减半，但在其他研究中却使其上升。目前尚无任何时间规则在真实会话上与事后最优调度进行过比较。像CADOC那样将标记（识别哪些内容已失效）与清扫（决定何时移除它们）分离，使清扫成为一个价格不断变化的租买问题。一个失效的token在每次调用时都会产生缓存读取租金，而一次清扫则需支付重新计算其所保留全部内容的费用。我们计算了事后精确的最优调度，并提出了LazySweep，当已支付的租金达到当前价格时即执行一次清扫。对于完全清扫，其成本为$2(1……

    arXiv:2612.28038v1 Announce Type: cross  Abstract: LLM agents process their full context on each call, and prefix caching makes this affordable: a token behind an unchanged prefix costs 10-50x less than a recomputed one. Agent harnesses still replace old tool results with stubs, but every edit forces the context after it to be recomputed. How often to edit is a hand-set constant, and the evidence conflicts: masking halves a coding agent's cost in one study and raises it in others. No timing rule has yet been compared with the optimal schedule in hindsight on real sessions. Separating marking (what is dead) from sweeping (deciding when to remove them), as CADOC does, makes sweeping a rent-or-buy problem with a changing price. A dead token incurs a cache-read rent at every call, and a sweep pays to recompute everything it retains. We compute the exact optimal schedule in hindsight and propose LazySweep, which sweeps once the rent paid reaches the current price. For full sweeps it is $2(1
    
[^101]: 小语言模型能在“工作中学到多少？衡量笔记、检索与LoRA在工具使用中的学习潜力

    How Much Can Small Language Models Learn on the Job? Measuring the Learning Potential of Notes, Retrieval and LoRA for Tool Use

    [https://arxiv.org/abs/2612.28037](https://arxiv.org/abs/2612.28037)

    该研究构建了一个评估协议，测量六个小参数量语言模型在完美反馈下通过自写笔记、检索示例和LoRA微调三种方式学习工具使用任务的最大潜力，发现微调能教会原本无法解决多轮任务的模型，而笔记和检索示例对其无效。

    

    小型端侧语言模型会遇到不熟悉的工具，而且往往无法将数据发送出去进行再训练，因此它们必须“在工作中学习”。这类学习此前主要在大模型中被研究，且通常每次只研究一种方法。我们构建了一个评估协议，测量了六个小模型（标称参数量0.8B–1.7B）的学习潜力：即在反馈完全完美的情况下，每个模型最多能获得多少提升。每个模型练习1,200个多轮工具使用任务，这些任务基于Berkeley函数调用排行榜（BFCL）的工具构建，但并非其原有问题，模型通过自写笔记、检索示例或微调（LoRA）进行学习，同时一个完美的评判者要么展示答案，要么只告知是否成功。我们在未见过的任务和BFCL上使用配对测试进行检验，并发布了任务、代码和结果。首先，学习效果取决于模型是否已经能够解决多轮任务：三个原本无法解决的模型从笔记或检索示例中几乎学不到任何东西，但微调教会了它们；在其余模型中，LF（摘要在此处截断）

    arXiv:2612.28037v1 Announce Type: cross  Abstract: Small on-device language models meet unfamiliar tools and often cannot send data away for retraining, so they would have to learn on the job. Such learning has mostly been studied in large models, one method at a time. We build an evaluation protocol and measure the learning potential of six small models (0.8B-1.7B nominal parameters): the most each gains when feedback is perfect. Each practises 1,200 multi-turn tool-use tasks built on the Berkeley Function Calling Leaderboard's (BFCL) tools but not its questions, learning by self-written notes, retrieved examples or fine-tuning (LoRA), while a perfect judge shows the answer or says only whether it succeeded. We test on unseen tasks and BFCL with paired tests, and release tasks, code and results. First, learning depends on whether a model can already solve a multi-turn task: three that could not learned almost nothing from notes or examples, but fine-tuning taught them; of the rest, LF
    
[^102]: Weir：质量感知SLO下测试时搜索的弹性服务

    Weir: Elastic Serving of Test-Time Search under Quality-Aware SLOs

    [https://arxiv.org/abs/2612.28028](https://arxiv.org/abs/2612.28028)

    Weir提出了一个随负载变化动态调整测试时搜索预算的弹性服务层，通过按程序自身的单元排序进行裁剪并以保真度评估削减，在不修改搜索程序或服务引擎的情况下满足质量感知SLO的截止期限要求。

    

    测试时搜索通过运行许多单元来改进LLM的答案，每个单元生成并评判一个候选步骤或解法，再将完成的解法聚合为最终答案。更大的搜索预算能更常给出正确答案，但耗时也更长。在要求在截止期限内给出正确答案的质量感知SLO（服务级别目标）下，没有任何固定预算能适配所有负载：较大的预算在轻负载下可提升准确率，但在高负载下会错过截止期限。现有的测试时搜索系统在设定每次搜索的预算时并不考虑负载情况。我们提出Weir，一个实用的服务层，它随负载变化动态调整每次搜索的预算，而无需修改搜索程序或服务引擎。当负载上升时，Weir依据搜索程序自身对单元的排序来削减每次搜索，既不把评判者的分数当作价值指标使用，也不依赖离线标注的校准。它通过保真度（即所服务答案分布与程序运行全部单元时的答案分布之间的重叠程度）来评估削减方案。

    arXiv:2612.28028v1 Announce Type: cross  Abstract: Test-time search improves an LLM's answers by running many units, each generating and judging a candidate step or solution, and aggregating completed solutions into a final answer. A larger search budget answers correctly more often but takes longer. Under a quality-aware SLO requiring correct answers by a deadline, no fixed budget fits every load. Larger budgets can improve accuracy at light load but miss deadlines at high load. Existing systems for test-time search set each search's budget without regard to the load. We present Weir, a practical serving layer that adapts every search's budget as the load changes, without changing the search program or the serving engine. As the load rises, Weir cuts each search by its program's own ranking of its units, without using judge scores as values or offline labeled calibration. It evaluates cuts by fidelity, the overlap between served answer distributions and those of the program running al
    
[^103]: ODFuse：观测依赖引导的步骤融合实现高效工具使用智能体

    ODFuse: Observation-Dependency-Guided Step Fusion for Efficient Tool-Use Agents

    [https://arxiv.org/abs/2612.28010](https://arxiv.org/abs/2612.28010)

    ODFuse通过根据观测依赖性引导步骤融合，仅用提示词扩展CodeAct智能体即可减少27-78%的执行步骤并将每任务成本降低高达50%，且准确率损失有限。

    

    多步骤工具使用LLM智能体必须在任何具有观测依赖性的操作之前结束当前步骤：它无法确定如何使用某个中间结果，直到观察到该结果为止。现有的智能体（如原始CodeAct）只是隐式地满足这一依赖性：它们在每个短代码块后停止，并在每次停止时付出新一轮模型推理的代价。不加区分地融合步骤虽然能消除这些停止，但智能体将基于其尚未看到的证据采取行动。我们提出了ODFuse，这是CodeAct智能体的一个仅通过提示词实现的扩展，它根据观测依赖性构建每个执行步骤：它融合观测已确定的操作，并将未确定的操作推迟到所需证据被观测到之后。在两个流行的工具使用基准（AppWorld和MCP-Universe）上使用四个骨干模型，ODFuse比原始CodeAct少用27-78%的步骤，在大多数设置中将每任务成本降低高达50%，同时准确率损失有限。

    arXiv:2612.28010v1 Announce Type: cross  Abstract: A multi-step tool-use LLM agent must end a step before any operation with an observation dependency: it cannot determine how it uses an intermediate result until it observes that result. Existing agents such as vanilla CodeAct satisfy this dependency only implicitly: they stop after every short block of code and pay for a new round of model reasoning at every stop. Fusing regardless removes those stops, but the agent then acts on evidence it has not seen. We introduce ODFuse, a prompt-only extension of CodeAct agents that constructs each execution step according to observation dependency: it fuses observation-resolved operations and defers unresolved ones until their required evidence has been observed. On two popular tool-use benchmarks (AppWorld and MCP-Universe) with four backbones, ODFuse takes 27-78% fewer steps than vanilla CodeAct, which cuts per-task cost by up to 50% in most settings at a limited loss of accuracy. It also comm
    
[^104]: 通过智能体工具强化学习解耦医学大语言模型推理

    Decoupling Medical LLM Reasoning with AgentTool Reinforcement Learning

    [https://arxiv.org/abs/2612.27998](https://arxiv.org/abs/2612.27998)

    该论文提出一个诊断框架将医学问答分解为知识、回忆和推理三种能力，发现回忆能力与准确率关联最强，且提升模型生成回忆的质量可将答案准确率提高2.4-6.5个百分点，而标准GRPO强化学习主要只改善中高回忆水平的问题。

    

    大语言模型（LLMs）在医学问答任务上已取得优异性能，然而单一的准确率数字掩盖了它们失败的具体环节。我们提出了一个诊断框架，将静态医学问答分解为三种互补的、可操作测量的能力：知识，即识别与问题相关的事实；回忆，即自发检索这些事实；以及推理，即在提供相关知识的情况下回答问题。我们在MedQA、MedMCQA和MMLU-Med数据集上实例化了这一框架。在六个大语言模型的实验中，回忆能力与下游准确率的关联最为一致，而识别出的知识与答案正确性的关联较弱，有时甚至呈负相关。问题内的干预实验进一步表明，在知识点数量匹配的条件下，得分较高的模型生成回忆比得分较低的回忆能将答案准确率提升2.4-6.5个百分点。同时，在我们的设置中，标准GRPO方法主要提升的是中高回忆水平问题的表现。

    arXiv:2612.27998v1 Announce Type: new  Abstract: Large language models (LLMs) have achieved strong performance on medical question answering, yet single-number accuracy obscures where they fail. We introduce a diagnostic framework that decomposes static medical QA into three complementary, operationally measured abilities: Knowledge, recognition of question-relevant facts; Recall, spontaneous retrieval of those facts; and Inference, answering when relevant knowledge is provided. We instantiate this framework on MedQA, MedMCQA, and MMLU-Med. Across six LLMs, recall tracks downstream accuracy most consistently, whereas recognized knowledge has a weaker and sometimes negative association with correctness. A within-question intervention further shows that higher-scoring model-generated recall improves answer accuracy by 2.4-6.5 points over lower-scoring recall under matched knowledge-point counts. Standard GRPO, meanwhile, improves mainly medium- and high-recall questions in our setting. M
    
[^105]: 跟踪演化子空间：面向混合大语言模型的在线低秩循环状态压缩

    Tracking Evolving Subspaces: Online Low-Rank Recurrent State Compression for Hybrid LLMs

    [https://arxiv.org/abs/2612.27979](https://arxiv.org/abs/2612.27979)

    提出ReBasis，一种无需训练的在线低秩压缩方法，能够逐token跟踪混合LLM循环状态中随时间漂移的主子空间，在大幅降低循环状态内存占用的同时保持解码精度。

    

    混合大语言模型通过用循环层替换大量注意力层来减少KV缓存的内存占用。然而，其固定大小的循环状态仍然占用大量内存，并且在解码过程中因反复读写而产生显著的内存流量，尤其是在大批量推理时。尽管这些状态在单个步骤中是低秩的，我们发现它们的主子空间会随时间漂移，这使得固定或周期性刷新的压缩基底不够准确。为了解决这一问题，我们提出ReBasis，一种无需训练的方法，仅使用压缩后的状态因子在每个token处跟踪演化的子空间。通过利用循环更新的标量衰减和秩一结构，ReBasis在最多r+1个方向内运行，在截断前先计算当前token的输出，并在不重建完整循环状态的情况下恢复秩r。在五个混合LLM和六个基准测试上，ReBasis将循环状态内存降低4倍（原文此处截断）。

    arXiv:2612.27979v1 Announce Type: new  Abstract: Hybrid LLMs reduce KV cache memory by replacing many attention layers with recurrent layers. However, their fixed-size recurrent states still occupy substantial memory and incur significant memory traffic from repeated reads and writes during decoding, especially at large batch sizes. Although these states are low-rank at individual steps, we find that their dominant subspaces drift over time, making fixed or periodically refreshed compression bases less accurate. To address this, we propose ReBasis, a training-free method that tracks evolving subspaces at every token using only compressed state factors. By exploiting the scalar decay and rank-one structure of recurrent updates, ReBasis operates within at most $r+1$ directions, computes the current token output before truncation, and restores rank $r$ without reconstructing the full recurrent state. Across five hybrid LLMs and six benchmarks, ReBasis reduces recurrent state memory by $4\
    
[^106]: 通过引导式探索将障碍锻造为推理

    Forging Obstacles into Reasoning via Guided Exploration

    [https://arxiv.org/abs/2612.27975](https://arxiv.org/abs/2612.27975)

    该论文提出FORGE，一种自引导强化学习范式，让策略将自身失败尝试中的僵局转化为中间子问题并据此重试原题，从而在全错组上恢复GRPO丢失的学习信号。

    

    组相对策略优化（GRPO）在所有尝试全部错误的组上会失去学习信号，因为每次尝试都获得相同的奖励。然而，在我们审计的失败前缀中，有89.1%包含了足够的数学进展，足以识别出一个具体的中间子问题。基于这一发现，我们提出了FORGE（Forging Obstacles into Reasoning via Guided Exploration，通过引导式探索将障碍锻造为推理），这是一种自引导的强化学习范式，其中单个策略利用自身失败的尝试，在全错问题上恢复学习信号。该策略在无法获取参考解答或目标答案的情况下，将失败尝试中的僵局转化为中间问题，然后利用这些问题重新尝试求解原始问题。由于多次尝试可能指向同一个子问题，在为求解器训练选择组时，语义选择机制会优先考虑彼此不同的子问题，而非重复的表述。当对照原始问题进行验证时……

    arXiv:2612.27975v1 Announce Type: new  Abstract: Group Relative Policy Optimization (GRPO) loses its learning signal on all-incorrect groups be- cause every attempt receives the same reward. Yet 89.1% of the failed prefixes we audited contain enough mathematical progress to identify a concrete intermediate subproblem. Building on this finding, we propose FORGE (Forging Obstacles into Reasoning via Guided Exploration), a self-guided reinforcement learning paradigm in which a single policy uses its own failed attempts to recover a learning signal on all-incorrect problems. The policy turns the impasses in its failed attempts into intermediate questions without access to reference solutions or target answers, then uses those questions to reattempt the original problem. Because several attempts can point to the same sub- problem, semantic selection gives distinct subproblems priority over repeated formulations when choosing groups for solver training. When verification against the original
    
[^107]: 谱能量分配赋能时间序列预测中的无源域自适应

    Spectral Energy Allocation Enables Source-Free Domain Adaptation in Time Series Forecasting

    [https://arxiv.org/abs/2612.27960](https://arxiv.org/abs/2612.27960)

    该论文提出谱能量分配（SEA）模式，通过拆分目标输入构建自监督短期预测任务生成高质量伪标签，并解决其局部监督的局限，首次实现了时间序列预测任务中的无源域自适应。

    

    无源域自适应（SFDA）旨在将预训练的源模型适配到无标签的目标域，而无需访问源数据。然而，现有的SFDA研究主要集中在分类任务上，对于时间序列预测（TSF）——一个具有连续输出和复杂时序依赖关系的本质不同的问题——很大程度上尚未被探索。在这项工作中，我们识别了SFDA在TSF中的独特特征和关键挑战：1）预测标签对应于同一底层信号的未来时间段，这使我们能够拆分目标输入并构建自监督学习任务，从而训练一个准确的短期预测模型来提供高质量的伪标签；2）然而，对于长程源模型适配而言，这种监督本质上仍是局部的而非全局的。为了填补这一空白，我们提出了谱能量分配（SEA）模式的概念，该模式定义在短-长……

    arXiv:2612.27960v1 Announce Type: cross  Abstract: Source-free domain adaptation (SFDA) adapts a pre-trained source model to an unlabeled target domain without access to source data. However, existing SFDA studies have predominantly focused on classification tasks, leaving time series forecasting (TSF), a fundamentally different problem with continuous outputs and complex temporal dependencies, largely unexplored. In this work, we identify unique characteristics and key challenges of SFDA in TSF: 1) forecasting labels correspond to future temporal segments of the same underlying signal, enabling us to split target input and construct a self-supervised learning task, thereby training an accurate short-term forecasting model to provide high-quality pseudo-labels; 2) however, such supervision remains inherently local rather than global for long-horizon source model adaptation. To fill this gap, we propose the notion of Spectral Energy Allocation (SEA) pattern, defined over a short-long si
    
[^108]: 层剪枝到底移除了什么？深度剪枝语言模型中的答案格式与知识

    What Does Layer Pruning Remove? Answer Format and Knowledge in Depth-Pruned Language Models

    [https://arxiv.org/abs/2612.27951](https://arxiv.org/abs/2612.27951)

    该研究发现剪除网络中部（深度53%–76%）的层块只会破坏模型以字母格式作答的能力，答案知识仍可通过线性探针从表示中恢复，而剪除网络前半部分的层块才会真正丢失答案信息。

    

    层剪枝是降低大语言模型推理成本最简单的方法之一，但通常使用多选题形式的MMLU进行评估，其中模型必须输出正确选项对应的字母。我们研究了剪枝后的准确率下降究竟反映的是关于答案信息的丢失，还是以字母格式作答能力的丢失。我们从三个基础模型（Qwen3-8B、Mistral-7B和OLMo-2-7B）中移除了八层的层块，并以字母格式和完形填空格式对相同问题进行评估，同时采用受控的提示变体、线性探针、注意力头消融以及简短的格式微调。结果表明剪枝效果取决于层块的深度：移除网络前半部分的层块会使字母格式和探针的准确率都接近随机水平；而移除中心位于网络深度53%至76%之间的层块会使字母格式的准确率降至随机水平，但线性探针仍能从模型表示中恢复出正确答案。

    arXiv:2612.27951v1 Announce Type: new  Abstract: Layer pruning is one of the simplest ways to reduce the inference cost of Large Language Models, but it is usually evaluated with multiple-choice MMLU, in which the model must output the letter of the correct option. We investigate whether the accuracy drop after pruning reflects a loss of information about the answer or a loss of the ability to answer in the letter format. We removed eight-layer blocks from three base models (Qwen3-8B, Mistral-7B, and OLMo-2-7B) and evaluated the same questions in the letter and cloze formats, with controlled prompt variants, linear probes, attention-head ablation, and a short format fine-tuning. The outcome depends on block depth. Removing blocks from the first half of the network drives both the letter format and the probe close to chance. Removing blocks centered between 53% and 76% of the depth drives the letter format to chance, while a linear probe still recovers the correct answer from the repres
    
[^109]: STAC-R：基于子空间追踪的带残差激活压缩

    STAC-R: Subspace-Tracked Activation Compression with Residuals

    [https://arxiv.org/abs/2612.27942](https://arxiv.org/abs/2612.27942)

    STAC-R通过将激活存储为持久低秩系数加稀疏量化残差，并直接从这些因子计算权重梯度而无需完全解压缩，在GPT-2、Pythia和BERT上实现7.2%-12.45%的峰值内存节省，同时保持参数梯度余弦相似度不低于0.98。

    

    我们将已保存激活的压缩形式化为一个目标曲面预测问题。在训练之前，我们估计压缩器所能替换的已保存张量的容量以及由此产生的参数梯度误差。我们提出了STAC-R（基于子空间追踪的带残差激活压缩），这是一个已保存张量的包装器，它将激活存储为持久的低秩系数加上稀疏量化残差，并直接从这些因子计算权重梯度，而无需完全解压缩。保存曲面预测器（SSP=A_C^+/P）用于估计峰值内存的节省量。梯度桥梁将重构误差与参数梯度余弦相似度联系起来。完整的STAC-R在GPT-2 Medium/Large和Pythia-1.4B上将峰值内存降低了7.2-11.8%。在GPT-2 Medium重放和Pythia-1.4B的1万步实验队列中（5个随机种子，验证困惑度增加1.14%），平均梯度余弦相似度至少为0.98。在BERT微调（SST-2）中，峰值内存下降12.45%，准确率……（原文在此处截断）

    arXiv:2612.27942v1 Announce Type: cross  Abstract: We formalize saved-activation compression as a target-surface prediction problem. Before training, we estimate the volume of saved tensors a compressor can replace and the resulting parameter-gradient error. We introduce STAC-R (Subspace-Tracked Activation Compression with Residuals), a saved-tensor wrapper that stores activations as persistent low-rank coefficients plus a sparse quantized residual and computes weight gradients directly from these factors without full decompression. The Saved-Surface Predictor ($\mathrm{SSP}=A_C^+/P$) estimates peak-memory savings. A gradient bridge links reconstruction error to parameter-gradient cosine similarity. Full STAC-R reduces peak memory by 7.2-11.8% on GPT-2 Medium/Large and Pythia-1.4B. Mean gradient cosine is at least 0.98 in the GPT-2 Medium replay and the Pythia-1.4B 10k-step cohort (5 seeds, +1.14% validation perplexity). In BERT fine-tuning (SST-2), peak memory falls by 12.45% and accu
    
[^110]: 在结构方程模型中使用大语言模型生成的量表应答：从数据生成到心理测量学检验的教程

    Using LLM-Generated Scale Responses in Structural Equation Modeling: A Tutorial From Generation to Psychometric Checks

    [https://arxiv.org/abs/2612.27941](https://arxiv.org/abs/2612.27941)

    本教程提出了一套完整流程，指导研究者如何用大语言模型生成缺失的量表应答，并在将其用于结构方程模型分析前进行数据检查与心理测量学检验。

    

    大语言模型越来越多地被用于为受访者未作答的调查题目生成应答，然而，当这些生成的量表应答进入结构方程模型（SEM）时，应该检查什么、结果又能被解释到何种程度，目前几乎没有相关指导。本教程介绍了一套使用大语言模型生成量表应答的流程，以及在没有观测应答的情况下检查生成数据并选择分析水平的方法。本教程以2018年韩国儿童青少年面板调查（Korean Children and Youth Panel Survey 2018）中16个题目的学业投入量表（N = 2,590名七年级学生）为例，演示了两种情形：从同一量表的其余题目生成某一个题目的应答（示例1），以及假设该量表未被施测时，从同一调查中受访者的其他回答生成全部16个题目的应答（示例2）。实际观测到的学业投入应答仅用于评估这些检验的效果。在示例1中，96-97%的生成答案等于四舍五入后……

    arXiv:2612.27941v1 Announce Type: new  Abstract: Large language models (LLMs) are increasingly used to generate survey responses to items that respondents did not answer, yet little guidance exists on what to check, and how far results can be interpreted, when such generated scale responses enter structural equation modeling (SEM). This tutorial presents a procedure for generating scale responses with an LLM and for checking the generated data and choosing an analysis level without observed responses. Using the 16-item academic engagement scale of the Korean Children and Youth Panel Survey 2018 (N = 2,590 seventh graders), this tutorial illustrates generating one item from the remaining items of the same scale (Example 1) and generating all 16 items from respondents' other answers in the same survey, assuming the scale had not been administered (Example 2). Observed engagement responses were used only to evaluate the checks. In Example 1, 96-97% of generated answers equaled the rounded
    
[^111]: 基于嵌入的文本评估中的表示正则化与人类对齐

    Representation Regularization and Human Alignment in Embedding-Based Text Evaluation

    [https://arxiv.org/abs/2612.27932](https://arxiv.org/abs/2612.27932)

    本研究在BERTScore基础上通过稀疏性、嵌入幅度和注意力统计等正则化策略修改BERT编码器训练，发现表示正则化与人类判断对齐的关系依赖于具体任务，其中面向稀疏性的正则化方法在评估中表现始终较强。

    

    基于嵌入的文本评估指标依赖上下文表示来衡量语义相似性，然而表示正则化对其与人类判断对齐程度的影响仍缺乏充分理解。本研究探讨了通过不同的正则化策略修改BERT编码器训练，是否能够提升与人类对齐的摘要评估效果。在BERTScore的基础上，我们引入针对嵌入稀疏性、嵌入幅度和注意力统计的正则化项，并使用由此得到的表示来计算评估分数。我们在两个文本生成任务上评估所得模型：摘要生成和故事生成，考察其与人类判断在相关性、连贯性和整体质量方面的相关性。结果揭示了表示正则化与人类对齐之间依赖任务的关系。面向稀疏性的方法取得了一致较强的相关性（原文摘要在此处截断）。

    arXiv:2612.27932v1 Announce Type: cross  Abstract: Embedding-based text evaluation metrics rely on contextual representations to assess semantic similarity, yet the influence of representation regularization on their alignment with human judgments remains insufficiently understood. This study investigates whether modifying BERT encoder training through different regularization strategies can improve human-aligned summary evaluation. Building on BERTScore, we incorporate regularization terms targeting embedding sparsity, embedding magnitude, and attention statistics, and use the resulting representations to compute evaluation scores. We evaluate the resulting models on two text-generation tasks: summarization and story generation, examining correlations with human judgments across relevance, coherence, and overall quality. The results reveal a task-dependent relationship between representation regularization and human alignment. Sparsity-oriented methods achieve consistently strong corr
    
[^112]: 超越数值精度：评估大语言模型对政府债券收益率回忆的时间分辨率

    Beyond Numerical Accuracy: Assessing the Temporal Resolution of LLM Recall in Government Bond Yields

    [https://arxiv.org/abs/2612.27852](https://arxiv.org/abs/2612.27852)

    本文提出分辨率校准回忆检验（RCRT），通过残差回归与块自举方法评估大语言模型回忆政府债券收益率的短期时间分辨率，克服了仅凭数值误差无法识别前视偏差的局限。

    

    将大语言模型（LLM）用于历史金融数据的预测和回测时，模型可能已经“记住”了结果，从而产生前视偏差。回忆探测通过向模型询问过去数值并按数值误差评分来评估这种风险。然而，对于缓慢变化的序列，较小的误差并不能说明回答能够跟踪短期波动，因为对周度数值之间的插值本身就已经足够准确。我们提出了分辨率校准回忆检验（RCRT）。仅需一组日度回答，RCRT先从回答和参考序列中去除由指定的年度、月度或周度重建所解释的变动，然后在块自举置信区间下估计回答残差对参考残差的回归斜率。我们将RCRT应用于四个国家的十年期政府债券收益率，覆盖八个模型。Claude Opus 4.5在美国和日本收益率上取得了相同的中位数绝对误差。

    arXiv:2612.27852v1 Announce Type: new  Abstract: Large language models (LLMs) used for forecasting and backtesting on historical financial data may already contain the outcomes, creating look-ahead bias. Recall probes assess this risk by querying a model for past values and scoring numerical error. For slowly moving series, however, a small error does not show that the answers track short-term movements, because interpolation between weekly values is already accurate. We propose the Resolution-Calibrated Recall Test (RCRT). From a single set of daily answers, RCRT removes the variation explained by specified annual, monthly, or weekly reconstructions from both the answers and the reference series, then estimates the regression slope of the answer residuals on the reference residuals with a block-bootstrap interval. We apply RCRT to ten-year government bond yields from four countries across eight models. Claude Opus 4.5 achieves the same median absolute error on U.S. and Japanese yields
    
[^113]: 面向大语言模型的难度感知推理时引导方法

    Difficulty-Aware Inference-Time Steering for Large Language Models

    [https://arxiv.org/abs/2612.27847](https://arxiv.org/abs/2612.27847)

    提出DA-ITS方法，利用PVI信息识别困难样本并据此构建引导向量，实现难度感知的推理时大语言模型行为引导，性能超越少样本提示和现有先进引导方法。

    

    推理时激活引导提供了一种无需更新模型参数即可控制大语言模型行为的轻量级方法。然而，现有方法在构建引导方向时并未显式考虑模型相关的任务难度。我们提出了难度感知推理时引导方法（DA-ITS），该方法利用上下文逐点v-可用信息（PVI）来识别困难样本，并从选定的困难样本子集构建引导向量。在七个通用领域、生物医学和临床任务以及一系列大语言模型（7B-70B参数）上，DA-ITS优于少样本提示方法，并比现有先进引导方法取得了更高的平均Macro-F1分数。该方法在一系列难度选择比例下均保持有效，并在领域特定任务上表现出尤为显著的提升。这些结果表明，模型相关的难度是进行有针对性推理时引导的一个有用信号。

    arXiv:2612.27847v1 Announce Type: new  Abstract: Inference-time activation steering provides a lightweight way to control LLM behavior without updating model parameters. Existing methods, however, do not explicitly account for model-relative task difficulty when constructing steering directions. We propose Difficulty-Aware Inference Time Steering (DA-ITS), which uses in-context pointwise v-usable information (PVI) to identify difficult examples and construct steering vectors from selected difficult example subsets. Across seven general-domain, biomedical, and clinical tasks and a range of LLMs (7B-70B parameters), DA-ITS outperforms few-shot prompting and achieves stronger average Macro-F1 scores than existing advanced steering approaches. The method remains effective across a range of difficulty-selection fractions and shows particularly strong gains on domain-specific tasks. These results suggest model-relative difficulty is a useful signal for targeted inference-time steering.
    
[^114]: 语言结构如何塑造跨语言模型合并

    How Language Structure Shapes Cross-Lingual Model Merging

    [https://arxiv.org/abs/2612.27812](https://arxiv.org/abs/2612.27812)

    该论文发现跨语言模型合并中的参数干扰遵循“三段式深度定律”——中间层保留跨语言对齐的推理回路而首尾层分歧，并提出仅一行代码的范数封顶方法SCE-Norm，显著超越现有基线。

    

    权重空间模型合并能够在无需联合重新训练的情况下，将推理能力从英语迁移至代表性不足的语言中，但其效果在不同语言和架构之间表现不均。通过在涵盖15个语系和15种文字系统的30种语言、三个稠密模型系列以及两种训练目标上进行的实验，我们证明跨语言参数干扰遵循一种“三段式深度定律”：中间层在全部30种语言中都保留了正向对齐的推理回路，而早期层和晚期层则出现分歧。在更大规模上，这种分歧由基础模型预训练时对英语的激活对齐程度及其子词熵决定，而非静态的URIEL类型学距离。我们还揭示了一种正交的“范数主导”失效模式：即使在预算匹配的情况下，语言更新也会悄然压过任务更新。在22组两两MGSM评估以及同时多语言合并实验中，仅需一行代码的逐矩阵范数上限控制方法（SCE-Norm）击败了2023-2025年间全部八个基线方法。

    arXiv:2612.27812v1 Announce Type: new  Abstract: Weight-space model merging transfers reasoning from English into underrepresented languages without joint retraining, yet succeeds unevenly across languages and architectures. Across 30 languages spanning 15 families and 15 scripts, three dense model families, and two training objectives, we show that cross-lingual parameter interference obeys a Tripartite Depth Law: middle layers preserve positively aligned reasoning circuits in all 30 languages, while early and late layers diverge. At scale, this divergence is governed by a base model's pretrained activation alignment to English and its subword entropy rather than static URIEL typological distances. We also uncover an orthogonal norm-dominance failure mode in which language updates silently outweigh task updates even under matched budgets. Across 22 pairwise MGSM evaluations and simultaneous multi-language merges, one-line per-matrix norm capping (SCE-Norm) beats all eight 2023-2025 ba
    
[^115]: 面向长输入的查询感知截断与证据召回

    Query-Aware Truncation and Evidence Recall for Long Inputs

    [https://arxiv.org/abs/2612.27807](https://arxiv.org/abs/2612.27807)

    该论文提出以“证据召回率”来衡量截断策略的损失，并证明在相同预算下，按原始顺序保留与问题最匹配文本块的查询感知截断能够恢复基于位置的中间截断所损失的大部分性能。

    

    当长输入超出模型的上下文窗口时，溢出策略必须决定删除哪些文本。长上下文评估通常截去提示词的中间部分，仅根据位置保留文本，它们并不报告截断的证据召回率，即保留的文本仍然包含证据的频率。因此，这些评估的分数同时衡量了截断策略和模型本身。截断与检索的比较通常使用模型无法完整读取的输入，因此无法展示截断究竟损失了什么。我们测量了这种损失，以及在相同预算下，查询感知截断（即按原始顺序保留与问题最匹配的文本块）能够恢复其中多少损失。我们在32K至262K token的窗口设置下，使用Qwen3.6-35B-A3B和DeepSeek-V4-Flash模型处理最多106万token的输入，在AA-LCR、MRCR v2和LongBench-v2基准上测试了各种截断策略。一个在任何报告实验之前就固定的查询感知配置——融合配方——恢复了中间截断所损失的大部分性能。

    arXiv:2612.27807v1 Announce Type: cross  Abstract: When a long input exceeds a model's context window, an overflow policy must decide which text to remove. Long-context evaluations commonly cut out the middle of the prompt, keeping text by position alone. They do not report the cut's evidence recall: how often the kept text still holds the evidence. Their scores thus measure the cut as well as the model. Comparisons of truncation with retrieval usually use inputs the model cannot read whole, so they cannot show what truncation loses. We measure that loss and how much of it query-aware truncation recovers at the same budget by keeping the chunks that best match the question, in their original order. We test policies on AA-LCR, MRCR v2 and LongBench-v2 at windows of 32K to 262K tokens and on inputs of up to 1.06M tokens with Qwen3.6-35B-A3B and DeepSeek-V4-Flash. A query-aware configuration fixed before any reported run, the fusion recipe, recovers most of what middle truncation loses: i
    
[^116]: 大语言模型增强了基于身体动作的情绪判断的人类估计，但无法复制解释的多样性

    Large language models augment human estimates of emotion judgments of body movement but fail to replicate interpretive diversity

    [https://arxiv.org/abs/2612.27802](https://arxiv.org/abs/2612.27802)

    大语言模型可以增强对人体动作情绪判断的人类估计，但无法复制人类观察者之间解释的多样性。

    

    使用最常见的情绪表达标签来描述身体动作可能会掩盖观察者之间的分歧。大语言模型能否通过建模观察者选择每种情绪标签的频率来捕捉这种分歧？为回答这一问题，我们收集了来自180名日本成年人的32,399个情绪判断标签，涵盖180个表演的情绪表达和五种呈现条件。其中一组仅阅读情境描述；其他组阅读动作描述或观看动画，且分别有提供情境背景信息和不提供的两种情况。在人类观察者中，情境背景使对表演者预期情绪的识别率提高了4.73%，而动作动画与用于表达情绪的动作文字描述相比，使识别率提高了10.74%。随后，我们让12个模型基于文本对人类评分的判断分布进行建模，其中5个模型还额外接收了动画视频。所有12个模型都捕捉到了……

    arXiv:2612.27802v1 Announce Type: new  Abstract: Using the most common emotion expression label to describe a body movement can obscure disagreement among observers. Can large language models capture this disagreement by modeling how often observers choose each emotion label? To address this question, we collected 32,399 emotion judgment labels from 180 Japanese adults across 180 acted emotion expressions and five presentation conditions. One group read scenarios alone; the other groups read movement descriptions or viewed animations, with or without a scenario providing situational context. Among human observers, situational context increased recognition of the performer's intended emotion by 4.73%, while motion animations improved recognition by 10.74% compared with textual descriptions of the motions used to express an emotion. Then, we asked 12 models to model the judgment distributions of human ratings from text, with five of them also receiving animation videos. All 12 captured v
    
[^117]: 超越静态保真度：面向KV缓存压缩的追加观测失真

    Beyond Static Fidelity: Append-Observational Distortion for KV Cache Compression

    [https://arxiv.org/abs/2612.27765](https://arxiv.org/abs/2612.27765)

    该论文提出基于追加观测失真（AOD）的延续感知KV缓存压缩框架，指出静态保真无法保证未来注意力行为，并以未来可观测失真指导混合精度分配，实现无跨块误差累积的独立历史块压缩。

    

    KV缓存压缩对于长上下文语言模型推理至关重要，然而保留当前的注意力输出并不一定能够保留未来的注意力行为。在softmax注意力中，历史分区质量的差异对于静态压缩目标而言可能保持不可见，但当有新token追加时则会变得至关重要。我们开发了一个基于追加观测失真的延续感知压缩框架，为可分离注意力核建立了表示极限，为量化注意力状态推导了组合保真度保证，并证明独立压缩的历史块可以在不累积跨块压缩误差的情况下得以维持。这一分析启发了基于未来可观测失真而非仅仅当前注意力输出误差的混合精度分配策略。在Qwen2.5-7B和Llama-3.1-8B上进行的受控实验……

    arXiv:2612.27765v1 Announce Type: cross  Abstract: Key-value (KV) cache compression is essential for long-context language model inference, yet preserving current attention outputs does not necessarily preserve future attention behavior. In softmax attention, discrepancies in historical partition mass can remain invisible to static compression objectives and become consequential when new tokens are appended. We develop a continuation-aware compression framework based on append-observational distortion (AOD), establishing representation limits for separable attention kernels, deriving compositional fidelity guarantees for quantized attention states, and showing that independently compressed historical blocks can be maintained without accumulating cross-block compression error. This analysis motivates mixed-precision allocation based on future observable distortion rather than current attention-output error alone. Controlled experiments on Qwen2.5-7B and Llama-3.1-8B under matched physic
    
[^118]: 迈向更快速的 #CFG 问题的完全多项式时间随机近似方案（FPRAS）

    Towards a Faster FPRAS for #CFG

    [https://arxiv.org/abs/2612.27744](https://arxiv.org/abs/2612.27744)

    本文通过直接利用上下文无关文法自身的结构，提出了一个时间复杂度从 O(g¹⁴n⁵⁷ε⁻⁴) 显著降至 O(g²n⁵ε⁻²) 的更快速 #CFG 计数问题随机近似方案（FPRAS）。

    

    #CFG 问题是指计算由上下文无关文法（CFG）所生成长度为 n 的不同字符串的数量。该问题已被证明是 #P-完全的，是形式语言理论中的根本性难题，在验证、数据库和软件测试等领域有着广泛的应用。由 Meel 和 de Colnet 提出的首个针对 #CFG 的完全多项式时间随机近似方案（FPRAS），将 #CFG 归约为齐次多线性 (+,×) 程序中不同单项式的计数问题，并对该程序应用代价高昂的深度缩减技术来控制估计误差。然而，由于其时间复杂度为 O(g¹⁴n⁵⁷ε⁻⁴log₂(δ⁻¹))（其中 g 为乔姆斯基范式文法的大小，ε 为相对误差，δ 为失败概率），该方法在实际应用中并不可行。在本文中，我们通过直接利用 CFG 的结构，提出了一个显著更快的 #CFG 问题的 FPRAS，其时间复杂度为 O(g²n⁵ε⁻²log₂(δ⁻¹))。

    arXiv:2612.27744v1 Announce Type: new  Abstract: #CFG is the problem of counting the distinct strings of length-n generated by a context-free grammar (CFG). It is known to be #P-complete and fundamentally challenging in formal language theory, with various applications in verification, databases and software testing. The first fully polynomial-time randomized approximation scheme (FPRAS) for #CFG, by Meel and de Colnet, reduces #CFG to counting distinct monomials in a homogeneous multilinear \((+,\times)\)-program and applies a costly depth reduction to this program to control estimation errors. However, this approach is impractical due to its time complexity of O(g^{14}n^{57}\varepsilon^{-4}\log_2(\delta^{-1})) for a grammar of size g in Chomsky normal form, relative error \varepsilon and failure probability \delta. In this paper, we propose a significantly faster FPRAS for \#CFG with a time complexity of O(g^2n^5\varepsilon^{-2}\log_2(\delta^{-1}) by directly exploiting the CFG struc
    
[^119]: 面向话语因果关系抽取的联合论元识别与因果关系分类

    Joint Argument Identification and Causal Relation Classification for Discourse Causality Extraction

    [https://arxiv.org/abs/2612.27722](https://arxiv.org/abs/2612.27722)

    该研究基于PDTB-3.0语料库，将话语因果关系抽取重新定义为联合识别连接词与论元对、并分类论元间因果关系的任务，从而摆脱了对人工构建语言规则的依赖。

    

    从自然语言文本中进行因果关系抽取是众多自然语言处理应用（包括问答、信息检索和文本摘要）中的一项重要任务。以往的方法通常依赖于人工构建的语言和句法规则，且往往针对特定领域的数据集量身定制。然而，随着大规模数据集和计算资源的日益可用，不依赖人工设计特征或规则的方法变得越来越流行。在本研究中，我们使用最初为话语分析而开发的PDTB-3.0语料库，通过专注于该语料库中标注的因果关系来研究因果关系抽取任务。我们将因果关系抽取定义为如下任务：识别输入文本中（若存在）的连接词及其对应的论元对，并判断这些论元之间是否存在因果关系。论元可能出现在单个句子内部，也可能跨越句子出现……

    arXiv:2612.27722v1 Announce Type: new  Abstract: Causality extraction from natural language text is an important task for various NLP applications, including question answering, information retrieval, and summarization. Previous methods have often relied on manually constructed linguistic and syntactic rules, frequently tailored to domain-specific datasets. With the increasing availability of large datasets and computational resources, however, approaches that do not rely on manually engineered features or rules have become increasingly popular. In this study, we use the PDTB-3.0 corpus, originally developed for discourse analysis, to investigate causality extraction by focusing exclusively on the corpus's annotated causal relations. We define causality extraction as the task of identifying a connective, when present, and its corresponding argument pair in the input, and determining whether the arguments are causally related. The arguments may occur within a single sentence or across t
    
[^120]: REINFORCE-K：基于KL正则化重要性采样的稳定异步强化学习

    REINFORCE-K: Stable Asynchronous RL with KL-Regularized Importance Sampling

    [https://arxiv.org/abs/2612.27713](https://arxiv.org/abs/2612.27713)

    REINFORCE-K通过保留未裁剪的重要性采样并仅添加一个前向KL惩罚项，使学习器分布贴近推理引擎记录的概率，以极简的方式同时解决了异步强化学习中的权重滞后与内核不匹配问题。

    

    异步强化学习（RL）允许语言模型在其推理生成仍在进行的同时继续学习，但代价是一种不匹配：推理引擎和学习器对同一个token赋予不同的概率，原因是引擎的权重较旧（权重滞后），且其数值内核存在差异（内核不匹配）。常见的修正手段如掩码和裁剪通过放弃精确性来换取稳定性；而训练器-推理不变性（TII）通过工程手段消除内核不匹配来保持重要性采样（IS）的精确性，但这即使借助编码智能体也很难实现，且没有解决权重滞后问题。我们提出REINFORCE-K，一种简单得多的方法：它保留未裁剪的重要性采样，并仅增加一个损失项——一个前向KL惩罚，使学习器保持接近引擎记录的概率，无论不匹配来源于何处。该惩罚针对的正是使重要性采样不稳定的根源：我们证明，对于有界比率，它可以界定……（原文摘要在此处截断）

    arXiv:2612.27713v1 Announce Type: cross  Abstract: Asynchronous reinforcement learning (RL) lets a language model keep learning while its rollouts are still being generated, at the price of a mismatch: the rollout engine and the learner assign different probabilities to the same token, because the engine's weights are older (weight lag) and its numerical kernels differ (kernel mismatch). Common corrections such as masks and clipping buy stability by giving up exactness, while trainer-inference invariance (TII) keeps importance sampling (IS) exact by engineering the kernel mismatch away, which is hard even with a coding agent and leaves weight lag untouched. We propose REINFORCE-K, a much simpler method: it keeps unclipped IS and adds one loss term, a forward-KL penalty that keeps the learner close to the probabilities the engine recorded, whichever source the mismatch comes from. The penalty targets what makes IS unstable: we prove that, for bounded ratios, it bounds the variance of th
    
[^121]: 大语言模型评审员与专家意见一致吗？——对医学AI智能体基准的“LLM作为评审员”审计

    Do LLM Judges Agree With Experts? An LLM-as-a-Judge Audit of Medical AI Agent Benchmarks

    [https://arxiv.org/abs/2612.27710](https://arxiv.org/abs/2612.27710)

    该研究审计了“LLM作为评审员”方法，发现两个不同模型家族的LLM编码员彼此之间的一致性（kappa 0.71-0.76）显著高于其与专家评估的一致性（kappa 0.25-0.52），表明编码员间高一致性不能替代专家验证。

    

    对研究文档进行评分的语言模型编码员通常仅通过与少量人工标签的比对来验证。我们提出的问题是：两个编码员之间的一致性是否等同于他们与专家评估的一致性。来自不同模型家族的两个编码员使用MedAgentCheck（一个包含25个条目、其中11个为智能体相关条目的清单）对44个可执行动作的临床智能体基准进行了评分。每个基准-条目对（一个单元格）取两个编码员评分中的较低者、解决后的评分，以及仅当其引用能在基准文档中找到时才计入的评分。在专家已为两个已发表工具标注的单元格上（主要针对非医学基准），编码员之间的一致性（ABC上的kappa为0.71，BetterBench上的加权kappa为0.76）高于他们与专家的一致性（0.25至0.29和0.45至0.52）。由于两个编码员共享同一份文档包、提示词和条目措辞，而专家并不具备这些条件，因此这种事后比较无法判断哪些标签是正确的。

    arXiv:2612.27710v1 Announce Type: cross  Abstract: Language-model coders that score research documentation are often validated against a few human labels. We ask whether agreement between two coders is matched by agreement with expert assessments. Two coders from different model families scored 44 action-taking clinical agent benchmarks on MedAgentCheck, a 25-item checklist with eleven agent items. Each benchmark-item pair (a cell) took the lower of the two coders' levels, the resolved level, and a level counted only if its quotation was found in the benchmark's documents. On cells that experts had labelled for two published instruments, mostly for non-medical benchmarks, the coders agreed with each other (kappa 0.71 on ABC, weighted kappa 0.76 on BetterBench) more than with the experts (0.25 to 0.29 and 0.45 to 0.52). The coders shared one packet of documents, prompt and item wording, which the experts did not, so this post hoc comparison cannot show which labels are correct. The agen
    
[^122]: 演示：阻止健康AI提示优化中的静默安全退化

    Demo: Blocking Silent Safety Regressions in Prompt Optimization for Health AI

    [https://arxiv.org/abs/2612.27693](https://arxiv.org/abs/2612.27693)

    gepa-guard 在 GEPA 提示优化中引入安全防护机制，拒绝任何导致种子提示已通过的安全检查出现退化的候选提示，从而阻止健康AI优化过程中罕见安全行为（如危机消息升级）的静默丢失。

    

    反思式提示优化器可以在提高总体准确率的同时，静默地丢失罕见的安全行为，例如正确地升级处理危机信息。我们提出了 gepa-guard，它保留 GEPA 的标量目标，但会拒绝那些在种子提示已通过的指定检查上出现退化的候选方案。该防护机制既检查抽样数据行，也检查固定的受保护底线，拒绝无法验证的提议，并为每次回归否决记录失败的检查项。在合成健康分诊数据上，五个未加防护的种子中有四个提高了总体准确率，而全部五个种子都丢失了种子在测试中通过的59个受保护案例中的3到17个（5-29%）。该防护机制在41%至47%的提议上否决了 GEPA 自身的接受决定，每个种子达46至104次。一个受防护的种子在所有四项报告指标上都优于其未受防护的对应版本，测试中没有紧急情况丢失，仅有两次编码丢失。其余四个种子则直接返回原始种子提示。因此，gepa-guard 将静默退化转变为……

    arXiv:2612.27693v1 Announce Type: cross  Abstract: Reflective prompt optimizers can improve aggregate accuracy while silently losing rare safety behavior, such as correctly escalating a crisis message. We present gepa-guard, which keeps GEPA's scalar objective but rejects candidates that regress a named check passed by the seed prompt. The guard checks both the sampled rows and a fixed protected floor, rejects unverifiable proposals, and records the failed check for each regression veto. On synthetic health triage data, four of five unguarded seeds improved aggregate accuracy, and all five lost 3 to 17 of the 59 protected cases that the seed passed on test (5-29%). The guard overrode GEPA's own acceptance on 41 to 47% of proposals, 46 to 104 per seed. One guarded seed beat its unguarded counterpart on all four reported rates, with no emergency losses and two encoding losses on test. The other four returned the seed prompt as nulls. As a result, gepa-guard turns a silent regression into
    
[^123]: 适配器复用带来什么：早期收益与源选择的代价

    What Adapter Reuse Buys: Early Gains and the Cost of Source Selection

    [https://arxiv.org/abs/2612.27687](https://arxiv.org/abs/2612.27687)

    该论文发现在冻结骨干网络的OFT持续学习中，用已训练适配器初始化新适配器相比恒等初始化可稳定带来3.97至5.96点的早期F1提升，但收益集中在训练最初阶段且依赖于源适配器的选择。

    

    我们隔离出持续任务获取中的一个决策：是从恒等初始化开始训练一个新的适配器，还是从先前训练好的适配器副本进行初始化。我们在正交微调（OFT）的设置下研究这一决策，使用冻结的主干网络、包含23个源适配器的适配器库，以及涵盖问答、分类、生成和编辑的12个Super-Natural Instructions任务。所有任务都被转化为文本到文本的预测形式，并使用小写化的空格分词F1（即词元精确率与召回率的调和平均数）将每个生成的输出与参考答案进行评分比较。我们在三个配对随机种子和八个验证检查点上，比较了恒等初始化（我们称之为冷训练）与六种复用策略。每种复用策略都使验证曲线的平均词元F1提升了3.97至5.96个点，且目标自助法置信区间均大于零。这种收益显著但短暂：总增益的58%至88%出现在第25步。

    arXiv:2612.27687v1 Announce Type: cross  Abstract: We isolate one decision in continual task acquisition: whether to train a new adapter from the identity initialization or initialize it from a copy of a previously trained adapter. We study this decision for Orthogonal Fine-Tuning (OFT) using a frozen backbone, a library of 23 source adapters, and 12 Super-Natural Instructions tasks spanning question answering, classification, generation, and editing. All tasks are cast as text-to-text prediction, and we score each generated output against its reference using lowercased whitespace-token F1, the harmonic mean of token precision and recall. We compare identity initialization, which we call cold training, with six reuse policies over three paired seeds and eight validation checkpoints. Every reuse policy improves mean validation-curve token F1 by 3.97-5.96 points, with target-bootstrap intervals above zero. The benefit is sharp but short-lived: 58-88% of the summed gain appears at step 25
    
[^124]: TurboReflect：面向高效智能体反思的基础设施优化

    TurboReflect: Infrastructure Optimization for Efficient Agentic Reflection

    [https://arxiv.org/abs/2612.27680](https://arxiv.org/abs/2612.27680)

    TurboReflect提出了一种无需训练、与模型无关的系统，通过将整个反思程序作为一个整体单元加速，利用程序级上下文复用、KV缓存量化和局部性感知的预填充-解码分离，消除智能体反思中的冗余计算，显著降低推理成本。

    

    智能体反思通过在共享上下文上串联生成、反馈和精炼阶段来提高大语言模型的可靠性，但同时会使推理成本成倍增加。然而，高效的智能体反思面临两个相互耦合的挑战：推理引擎将每个阶段作为独立请求运行，导致共享上下文被冗余预填充；以及在KV缓存量化下加速冗余解码时，会产生依赖于部署的、针对该上下文的验证时间，这可能抵消其收益。我们提出了TurboReflect，这是一个无需训练、与模型无关的系统，它将每个反思程序作为一个整体单元进行加速。针对第一个挑战，程序级上下文复用从前序阶段的KV缓存中原地恢复每个后续阶段，KV缓存量化可容纳更多驻留上下文，而局部性感知的预填充-解码（P/D）分离则优先调度至持有各阶段上下文的实例……

    arXiv:2612.27680v1 Announce Type: cross  Abstract: Agentic reflection improves the reliability of large language models (LLMs) by chaining generation, feedback, and refinement stages over a shared context, while multiplying their inference cost. However, efficient agentic reflection faces two coupled challenges: inference engines run each stage as an independent request, causing redundant prefill of the shared context, and accelerating redundant decoding under KV cache quantization incurs deployment-dependent verification time over this context that can cancel its gains. We propose TurboReflect, a training-free, model-agnostic system that accelerates each reflection program as one unit. For the first challenge, program-level context reuse resumes each later stage from its predecessor's KV cache in place, KV cache quantization fits more resident contexts, and locality-aware prefill-decode (P/D) disaggregation favors the instance that holds each stage's context, within a relative decode-
    
[^125]: 面向设备端语音大语言模型的流式上下文偏置

    Streaming Contextual Biasing for On-Device Speech LLMs

    [https://arxiv.org/abs/2612.27663](https://arxiv.org/abs/2612.27663)

    该论文通过偏置监督微调与偏置感知强化学习提升准确性，并结合批次共享列表、掩码列表注意力和免训练的每步 top-k 检索提升效率，首次将基于提示的上下文偏置成功引入小型流式语音大语言模型，在 1000 条目列表下使六个公开测试集的词错误率降低 10%、实体词错误减少 69%。

    

    基于提示的上下文偏置通过在提示中为语音大语言模型提供一份相关名称列表，可以提升自动语音识别的效果，但当前的模型对于可穿戴设备等设备而言体积过大，且在处理长列表时速度过慢。我们通过两项并行的工作，将基于提示的偏置引入到一个小型流式语音大语言模型中。在准确性方面，先在混合了真实实体与大量干扰项的列表上进行偏置监督微调，随后进行偏置感知的强化学习，对正确的列表条目给予奖励，对错误的条目给予惩罚。在效率方面，批次共享列表使训练语句共享同一份列表，掩码列表注意力仅将列表暴露给少数几个解码器层，而无需训练的每步 top-k 检索则让每一步只保留最匹配的条目可见。在使用包含 1000 个条目的列表时，该模型在六个公开测试集上将词错误率降低了 10%，实体词错误减少了 69%。

    arXiv:2612.27663v1 Announce Type: new  Abstract: Prompt-based contextual biasing, which gives a speech large language model (speech LLM) a list of relevant names in its prompt, improves automatic speech recognition, but current models are too large and too slow with long lists for devices such as wearables. We bring prompt-based biasing to a small streaming speech LLM through two parallel efforts. For accuracy, biasing supervised fine-tuning (SFT) on lists that mix true entities with many distractors is followed by biasing-aware reinforcement learning (RL) that rewards the right list entries and penalizes wrong ones. For efficiency, batch-shared lists let training utterances share one list, masked list attention exposes the list to only a few decoder layers, and a train-free per-step top-k retrieval keeps only the best-matching entries visible at each step. With 1000-entry lists, the model reduces word error rate (WER) by 10% on six public test sets, with 69% fewer entity-word errors, 
    
[^126]: 当键量化破坏RoPE平移不变性时的可预测输出谐波

    Predictable Output Harmonics When Key Quantization Breaks RoPE Shift Invariance

    [https://arxiv.org/abs/2612.27635](https://arxiv.org/abs/2612.27635)

    本文揭示键量化会以由量化器对称性（而非位宽）决定的、数学上可预测的方式破坏RoPE的平移不变性，在语言模型logits中产生迁移、相位与抵消均可预测的结构化谐波，并在8个模型、48种实验条件下获得97.9%的验证一致率。

    

    旋转位置编码在精确算术下使注意力对全局位置平移保持不变。我们证明，键量化能够以一种数学上可预测的方式破坏这种不变性，从而在语言模型的logits中产生结构化谐波。我们推导出由量化器对称性（而非位宽）主导的谱选择规则，据此可以预测谐波的迁移、相位演化以及选择性抵消。我们在八个语言模型上检验了这些预测，涵盖四个模型家族、0.6B至7B的参数规模以及四种输入域。在探索性的六模型实验中（这些实验转录自其原始曲线仍在审计中的阶段性总结），前两个谐波在全部48个实验条件下均遵循两个预测的迁移方向，在前六个谐波阶次上的总体一致率达到97.9%（282/288）。受控干预实验证明了谐波的可控性以及非线性生成……（原文摘要在此处截断）

    arXiv:2612.27635v1 Announce Type: new  Abstract: Rotary position embeddings (RoPE) make attention invariant to global position shifts in exact arithmetic. We show that key quantization can break this invariance in a mathematically predictable manner, producing structured harmonics in language model logits. We derive spectral selection rules governed by quantizer symmetry rather than bit width, enabling predictions of harmonic migration, phase evolution, and selective cancellation.   We investigate these predictions across eight language models spanning four model families, 0.6B to 7B parameters, and four input domains. In exploratory six-model experiments, transcribed from stage summaries whose raw curves are still being audited, the first two harmonics follow both predicted migration directions under all 48 experimental conditions, with 97.9% (282/288) agreement across the first six harmonic orders.   Controlled interventions demonstrate harmonic controllability and nonlinear generati
    
[^127]: 通过碰撞分离与阶段感知量化残差为生成式检索实现区分性语义ID

    Distinct Semantic IDs for Generative Retrieval via Collision Separation with Stage-Aware Quantized Residuals

    [https://arxiv.org/abs/2612.27569](https://arxiv.org/abs/2612.27569)

    提出DSCS碰撞分离训练目标与SAQR阶段感知量化残差方法，使RQ-VAE在减少语义ID碰撞的同时保持重构质量和检索性能。

    

    生成式检索和推荐模型通过解码语义ID（SID）进行检索，SID是由残差量化自编码器（RQ-VAE）生成的短代码序列。RQ-VAE可能将相同的SID分配给多个物品，包括训练期间未见过的物品。这些碰撞会严重损害检索性能，因为即使生成了正确的SID，也无法识别出目标物品。我们提出了直接SID碰撞分离（DSCS），这是一种RQ-VAE训练目标，用于推开共享同一SID的物品的编码表示。在原始路径上以较高强度使用时，DSCS能减少碰撞，但在大多数物品目录上会降低重构质量和检索性能。在检索性能下降的地方，正确的SID被生成的频率降低。一种可能的解释是，碰撞损失移动了物品的编码表示，而码本在两次重新拟合之间保持固定。因此，我们提出了阶段感知量化残差（SAQR），其中每个码本通过梯度从其自身的残差中学习并因此移动……

    arXiv:2612.27569v1 Announce Type: cross  Abstract: Generative retrieval and recommendation models decode semantic IDs (SIDs), short code sequences produced by a residual-quantized autoencoder (RQ-VAE). An RQ-VAE can assign the same SID to several items, including items unseen during training. These collisions can substantially hurt retrieval, because even a correctly generated SID cannot identify the intended item. We propose Direct SID Collision Separation (DSCS), an RQ-VAE training objective that pushes apart the encodings of items sharing an SID. At high strength on the original path, DSCS reduces collisions but lowers reconstruction quality and retrieval on most catalogs. Where retrieval falls, the right SID is generated less often. One possible explanation is that the collision loss moves item encodings while the codebooks stay fixed between refits. We therefore propose Stage-Aware Quantized Residuals (SAQR), where each codebook learns by gradient from its own residual and so move
    
[^128]: 利用小型语言模型实现患者结局分析的移动化

    Mobilizing Patient Outcome Analysis by Small Language Models

    [https://arxiv.org/abs/2612.27546](https://arxiv.org/abs/2612.27546)

    该研究提出任务感知的临床证据选择流程，将患者病历上下文减少63–91%，使三个4B小型语言模型在保持甚至提升预测性能的同时，大幅降低移动端临床推理的内存、延迟与能耗。

    

    小型语言模型为隐私保护且资源高效的移动健康系统提供了有前景的基础，但处理冗长的临床记录仍会带来可观的内存、延迟和能耗成本。我们开发并评估了一种高效的临床推理流程，在保留与患者结局相关信息的同时减少患者病历的上下文长度。针对死亡率、30天再入院和ICU住院时长预测任务，我们比较了全文处理、基于位置的首尾截断以及任务感知的临床证据选择三种方法。该系统采用三个4B参数的小型语言模型，在零样本提示、上下文示例和监督微调三种设置下进行评估，并联合测量预测性能、保留上下文长度、端到端推理延迟、吞吐量、峰值内存和GPU能耗。我们的任务感知选择方法将病历上下文减少63–91%，显著降低了推理峰值内存，并改善了（预测性能，原文摘要在此处截断）。

    arXiv:2612.27546v1 Announce Type: cross  Abstract: Small language models (SLMs) offer a promising foundation for privacy-preserving and resource-efficient mobile health systems, but processing lengthy clinical records can still impose substantial memory, latency, and energy costs. We develop and evaluate an efficient clinical inference pipeline that reduces the amount of patient-note context while preserving information relevant to patient outcomes. We compare full-note processing, position-based head-tail truncation, and task-aware clinical evidence selection for mortality, 30-day readmission, and ICU length-of-stay predictions. The system leverages three 4B SLMs under zero-shot prompting, in-context demonstrations, and supervised fine-tuning and jointly measures predictive performance, retained context, end-to-end inference latency, throughput, peak memory, and GPU energy. Our task-aware selection reduces note context by 63-91%, substantially reduces peak inference memory, and improv
    
[^129]: Penro Loop：有限上下文窗口内的无尽攀升

    Penro Loop: The Endless Ascent Inside a Finite Context Window

    [https://arxiv.org/abs/2612.27532](https://arxiv.org/abs/2612.27532)

    Penro Loop是一种无需训练的上下文自管理方法，让智能体模型自主决定何时整理上下文、保留哪些内容，并通过多级摘要目录按需召回原文，从而在削减推理成本的同时提升多轮任务的准确率。

    

    在标准智能体循环中，上下文会随任务推进而持续增长。即使使用前缀KV缓存，反复读取不断扩大的历史记录也会产生高昂的推理成本。扩大上下文窗口只是推迟了容量耗尽的时刻，而将较长的历史压缩为有限的摘要则可能丢失关键细节。此外，无关或已被取代的历史信息可能会干扰推理，因此更长的上下文并不一定带来质量提升。我们提出Penro Loop，一种无需训练的上下文自管理方法，使执行任务的模型能够将任务语义与推理成本相结合，自主决定何时整理上下文、保留哪些内容，以及何时通过多级摘要目录召回原文。在我们的两个主要模型上，Penro Loop将128K上下文下的多轮数据分析总准确率从69.0%提升至70.3%，同时降低19%的成本，并提高了平均多阶段软件工程任务的表现（原文在此处截断）。

    arXiv:2612.27532v1 Announce Type: cross  Abstract: In a standard agent loop, context grows continuously as a task progresses. Even with prefix KV caching, repeatedly reading an expanding history incurs steep inference cost. Enlarging the context window only postpones capacity exhaustion, while compressing longer histories into a bounded summary risks losing critical details. Moreover, irrelevant or superseded history can interfere with reasoning, so a longer context does not necessarily improve quality.   We introduce Penro Loop, a training-free context self-management method enabling the task-executing model to combine task semantics with inference cost, autonomously deciding when to organize context, what to retain, and when to recall original text via a multi-level summary directory.   Across our two primary models, Penro Loop raises aggregate multi-turn data-analysis accuracy at 128K from 69.0% to 70.3% while cutting cost by 19%, and lifts average multi-stage software engineering s
    
[^130]: 保留还是折叠？小型语音编码器中的路由记忆，以及小型架构比较的两个陷阱

    Keep or Fold? Routed Memory in a Small Speech Encoder, and Two Pitfalls of Small Architecture Comparisons

    [https://arxiv.org/abs/2612.27501](https://arxiv.org/abs/2612.27501)

    本文在约2900万参数的小型语音识别编码器中测试路由记忆机制，发现其表现不如所替代的因果Conformer（KSC2测试WER从65.8%升至68.7%），并揭示了小型架构比较中的两个陷阱：模型远未收敛以及注册测试失败导致只能进行事后比较。

    

    路由记忆让序列层逐个词元（token）地决定是将该词元保留在精确的键值缓存中，还是将其折叠到固定大小的循环状态中。我们在语音识别任务中测试了这一机制，使用了五个约2900万参数的CTC编码器，在100小时的经过说话人筛选的哈萨克语数据上以相同的12000步进行训练：包括双向Transformer和Conformer、因果Conformer，以及将注意力机制分别替换为Ark路由记忆或Mamba-2的因果Conformer。所有模型都远未收敛：已训练模型的词错误率（WER）约为该语料库已发表的15.6%的三到四倍。我们在训练前注册了实验方案，但注册的准确性测试未能给出可用的答案，因此我们报告的比较是事后进行的。与其所替代的因果Conformer相比，所测试的路由记忆配置在12000步时将KSC2测试集WER从65.8%提高到68.7%（差异的配对自助法95%置信区间，每个……（摘要在此处截断）

    arXiv:2612.27501v1 Announce Type: new  Abstract: Routed memory lets a sequence layer decide, token by token, whether to keep a token in an exact key-value cache or fold it into a fixed-size recurrent state. We test it in speech recognition with five CTC encoders of about 29M parameters, trained identically for 12,000 steps on 100 hours of speaker-filtered Kazakh: a bidirectional Transformer and Conformer, a causal Conformer, and the causal Conformer with its attention replaced by Ark routed memory or by Mamba-2. All are far from converged: the models that trained have roughly three to four times the 15.6% word error rate (WER) published for this corpus. We registered the protocol before training, but the registered accuracy test gave no usable answer, so the comparison we report is post hoc. Against the causal Conformer it replaces, the tested routed-memory configuration raised KSC2 Test WER from 65.8% to 68.7% at 12,000 steps (paired bootstrap 95% intervals of the difference, one per 
    
[^131]: 事件抽取中的结构化编辑后门攻击：反转时序、丢弃论元与基于任务结构的防御

    Structured-Edit Backdoors on Event Extraction: Inverting Time, Dropping Arguments, and a Task-Structure Defense

    [https://arxiv.org/abs/2612.27495](https://arxiv.org/abs/2612.27495)

    本文揭示了针对事件时序关系抽取任务的结构化编辑后门攻击——仅1%的数据污染即可隐蔽反转事件时序预测且不影响干净样本性能，并提出了一种利用任务结构约束的防御方法。

    

    arXiv:2612.27495v1 公告类型：cross 摘要：文本后门攻击研究几乎完全集中于文本分类任务，其中攻击者的目标是翻转单一类别。我们研究了在结构化预测任务上的一种不同目标：当触发器存在时，隐蔽地反转时间关系抽取器对两个事件预测的时序顺序（BEFORE<->AFTER），同时保持干净样本的预测不受影响。在MATRES数据集上，一个固定的句首从属从句触发器仅污染1%的训练样本对，即可将目标反转率提升至0.56 +/- 0.08（三个随机种子的平均值；最高可达0.61），在5%污染率下达到0.84，而干净样本的micro-F1保持不变（仅下降0.6个点），且远高于随机触发器（0.08）和随机标签（0.06）的对照实验。该攻击在第二个数据集上也能复现（TB-Dense，在相同训练预算下1%污染率时攻击成功率为0.47），并能迁移到生成式（T5）抽取器上（1%时为0.32 +/- 0.18，5%时升至0.63）。由于目标任务遵循全局约束（传递性……），

    arXiv:2612.27495v1 Announce Type: cross  Abstract: Textual backdoor research has concentrated almost entirely on text classification, where the adversary's objective is a single class flip. We study a different objective on a structured-prediction task: covertly inverting the predicted temporal order of two events (BEFORE<->AFTER) in a temporal-relation extractor whenever a trigger is present, while leaving clean predictions intact. On MATRES, a fixed sentence-initial subordinate-clause trigger poisoning only 1% of training pairs raises the targeted inversion rate to 0.56 +/- 0.08 (mean over three seeds; up to 0.61) and to 0.84 at 5%, with clean micro-F1 unchanged (-0.6 points) and far above random-trigger (0.08) and random-label (0.06) controls. The attack replicates on a second dataset (TB-Dense, ASR 0.47 at 1% at matched training budget) and transfers to a generative (T5) extractor (0.32 +/- 0.18 at 1%, rising to 0.63 at 5%). Because the target task obeys global constraints (transit
    
[^132]: 大语言模型机器遗忘的鲁棒性评估：基于RECAP的遗忘知识恢复实证研究

    Robustness Evaluation of LLMs Unlearning: An Empirical Study of Forgotten Knowledge Recovery with RECAP

    [https://arxiv.org/abs/2612.27494](https://arxiv.org/abs/2612.27494)

    提出了RECAP鲁棒性评估协议，实证证明黑盒对抗性探测能够恢复大语言模型在标准评估下被认为已遗忘的知识，揭示了现有机器遗忘方法在对抗攻击下的脆弱性。

    

    大语言模型（LLM）的机器遗忘旨在从已训练模型中移除特定目标知识。然而，现有的评估方法通常在良性条件下评估遗忘效果，其对对抗性恢复的鲁棒性尚不明确。我们提出了RECAP（RECovery via Adversarial Probing，通过对抗性探测实现恢复），这是一个系统性的鲁棒性评估协议，涵盖七种黑盒攻击方法和三种提示策略，并覆盖基于回忆和基于识别两类恢复方式。我们使用RECAP开展的实证研究表明，黑盒对抗性探测能够恢复在标准评估下被认定为已遗忘的知识。我们的实验涵盖五种骨干模型和七种机器遗忘基线方法，包括来自TOFU（面向目标知识遗忘的问答基准）的252,000个实例，以及来自WMDP（面向危险知识遗忘的多选题基准）的1,072,980个实例。在TOFU上，相对于良性条件，对抗性探测使ROUGE-L提高了21.6%，USECS提高了26.7%。

    arXiv:2612.27494v1 Announce Type: cross  Abstract: Large language models (LLMs) unlearning seeks to remove targeted knowledge from trained models. However, existing evaluations often assess forgetting under benign conditions, leaving robustness to adversarial recovery unclear. We introduce RECAP (RECovery via Adversarial Probing), a systematic robustness evaluation protocol covering seven black-box attack methods and three prompting strategies across recall-based and recognition-based recovery. Our empirical study with RECAP shows that black-box adversarial probing can recover knowledge deemed forgotten under standard evaluation. Our experiments span five backbones and seven unlearning baselines, covering 252,000 instances from TOFU, a question-answering benchmark for targeted knowledge forgetting, and 1,072,980 instances from WMDP, a multiple-choice benchmark for hazardous knowledge unlearning. On TOFU, adversarial probing increases ROUGE-L by 21.6% and USECS by 26.7% relative to beni
    
[^133]: 工具使用与推理是开放权重LLM实现权重空间编程的关键

    Tool Use and Reasoning are Key to Weight Space Programming with Open-Weight LLMs

    [https://arxiv.org/abs/2612.27474](https://arxiv.org/abs/2612.27474)

    该论文首次对14个开放权重LLM（30B至550B参数）在权重空间编程（WSP）任务上进行了系统评估，发现将评估过程外包给外部工具以及模型自身的推理能力是决定LLM能否成功进行权重空间编程的两大关键因素。

    

    arXiv:2612.27474v1 公告类型：新 摘要：最近的研究为大型语言模型（LLM）的能力清单又增加了一项技能：权重空间编程（WSP）。WSP 描述的是 LLM 直接读取、编辑和写入神经网络权重的行为。这一新范式为深度学习领域开辟了新的可能性。尽管前沿模型已在多个应用中展示了 WSP 能力，但目前仍缺乏对开放权重模型在 WSP 方面的广泛评估。我们的实验包括网络理解、修复和编写任务，涵盖了 14 个参数量在 30B 到 550B 之间的开放权重模型。我们发现没有任何模型能在所有评估的 WSP 任务中都表现良好。除了少数模型在个别任务上表现突出外，我们发现了两个对大型语言模型（LLM）的 WSP 能力至关重要的要点：1. 将部分评估过程卸载给外部工具能显著提升性能。2. 大型语言模型（LLM）的推理（摘要在此处被截断）

    arXiv:2612.27474v1 Announce Type: new  Abstract: Recent research has added another skill to the list of Large Language Model (LLM) capabilities: Weight-space programming (WSP). WSP describes the act of an LLM directly reading, editing, and writing the weights of neural networks. This new paradigm opens new options in the field of deep learning. While frontier models have demonstrated WSP capabilities across multiple applications, a broad assessment of open-weight models on WSP is still missing. Our experiments entail network understanding, repairing, and writing tasks and cover 14 open-weight models with sizes between 30B and 550B parameters. We find no model that performs well across all evaluated WSP tasks. Besides some models that stand out for individual tasks, we find two key points that are essential to WSP capabilities in Large Language Model (LLM): 1. Offloading parts of the evaluation process to external tools substantially improves performance. 2. Large Language Model (LLM) f
    
[^134]: 利用纵向电子健康档案中的相似患者上下文增强大语言模型临床预测

    Leveraging Similar Patient Context from Longitudinal EHRs to Enhance LLM Clinical Prediction

    [https://arxiv.org/abs/2612.27409](https://arxiv.org/abs/2612.27409)

    该论文的创新在于利用临床基础模型生成的纵向嵌入从历史电子健康档案中检索相似患者，并将其记录与结局作为上下文提供给参数冻结的大语言模型，从而显著提升住院时长延长和ICU转院等临床预测任务的表现。

    

    大语言模型（LLM）可以分析文本化的纵向电子健康记录（EHR），但其预测结果对所提供的上下文信息十分敏感。我们研究了检索临床上相关的历史患者是否能提供高质量、针对特定患者的上下文，从而改进临床预测。基于MIMIC-IV v2.2数据集，我们评估了两项任务：住院时长延长至七天及以上（LongLOS）以及24小时观察窗口后转入重症监护室（ICUTransfer）。我们使用一个临床基础模型生成纵向嵌入向量以检索相似患者。Gemma-4 26B和Nemotron-3-Super 120B在推理过程中保持参数冻结。在每项任务的4,000个保留入院病例上，我们比较了三种推理设置：仅使用目标患者的文档、使用目标患者文档加上相似患者的结局信息，以及使用目标患者文档加上相似患者的完整记录与结局。纵向嵌入检索……（原文摘要在此处截断）

    arXiv:2612.27409v1 Announce Type: cross  Abstract: Large language models (LLMs) can analyze textualized longitudinal electronic health records (EHRs), but their predictions are sensitive to the information provided as context. We investigated whether retrieving clinically relevant historical patients provides high quality, patient-specific context that improves clinical prediction. Using MIMIC-IV v2.2, we evaluated prolonged hospital length of stay of seven days or longer (LongLOS) and intensive care unit transfer after a 24-hour observation window (ICUTransfer). A clinical foundation model generated longitudinal embeddings to retrieve similar patients. Gemma-4 26B and Nemotron-3-Super 120B remained frozen during inference. On 4,000 held-out admissions per task, we compared inference from the target patient's documentation alone, from that documentation with similar patient outcomes, and from that documentation with full similar patient records and outcomes. Longitudinal embedding retr
    
[^135]: 经验并非证据：迈向临床诊断智能体的证据治理型记忆

    Experience Is Not Evidence: Toward Evidence-Governed Memory for Clinical Diagnostic Agents

    [https://arxiv.org/abs/2612.27408](https://arxiv.org/abs/2612.27408)

    该论文提出 EviMem 框架，通过将病例级经验的生成与跨患者复用资格认定分离，并借助患者不重叠病例上的对照式效果评估来筛选候选记忆，使自进化临床诊断智能体的记忆机制受证据治理，避免未经证实的经验被用于指导后续患者诊疗。

    

    基于大语言模型（LLM）的自进化医疗智能体有望随着患者诊疗案例的不断积累而持续改进。记忆是这一过程的核心，它使已完成诊疗案例中的经验教训能够超越产生它们的病例本身而长期留存。然而，经验并不等于证据，一条源自病例的经验教训并不会仅仅因为它可以被存储或检索，就获得指导后续患者诊疗的权威性。为此，我们提出了 EviMem（Empirically Informed Experience Memory，实证知情经验记忆），这是一个推动自进化临床诊断智能体走向证据治理型记忆的框架，其核心思想是将病例级经验的生成与跨患者复用的资格认定分离开来。在完成每次诊断后，智能体会对患者的临床轨迹进行反思，并将由此产生的病例级经验整理为候选记忆。每个候选记忆会在患者互不重叠的符合条件病例上，通过对比使用与不使用该记忆时的诊断结果来进行评估。具有足够……（原文摘要在此处被截断）

    arXiv:2612.27408v1 Announce Type: new  Abstract: Self-evolving LLM-based medical agents promise to improve as patient encounters accumulate. Memory is central to this process, allowing lessons from completed encounters to persist beyond the cases that produced them. Yet experience is not evidence, and a case-derived lesson does not earn authority to guide subsequent patients merely because it can be stored or retrieved. We therefore propose EviMem (Empirically Informed Experience Memory), a framework for moving self-evolving clinical diagnostic agents toward evidence-governed memory by separating case-level experience formation from cross-patient reuse qualification. After completing each diagnosis, the agent reflects on the patient's clinical trajectory and organizes the resulting case-derived experience into candidate memories. Each candidate is evaluated by comparing diagnostic outcomes with and without the memory across patient-disjoint eligible cases. Candidates with sufficient em
    
[^136]: 迈向“活的”综述：一种用于生成与更新文献综述的类型化关系图

    Toward Living Surveys: A Typed Relation Graph for Generating and Updating Literature Reviews

    [https://arxiv.org/abs/2612.27329](https://arxiv.org/abs/2612.27329)

    提出 LiveSurvey 系统，将文献表示为以论文及关键主张为节点、以论文间关系为边的类型化关系图，以此驱动综述的结构组织、论文比较与写作，使新论文加入时只需重写受影响部分，从而实现可增量更新的“活的”综述，并在 Bloom-Eval 上取得最先进性能。

    

    arXiv:2612.27329v1 公告类型：新论文 摘要：自动综述生成通常被构建为多文档摘要任务：每篇论文在写作前被压缩为摘要，论文之间的关系从未被表示出来，且每当文献发生变化时，综述都必须从头重新生成。我们提出了 LiveSurvey，它将一个研究领域的工作表示为一个类型化关系图。图的节点是带有其关键主张的论文，边则是论文之间的关系。该图驱动写作过程：其社区结构将论文组织为章节与小节，其显式声明的关系提供论文之间的比较，而每篇论文均从其自身的原始页面撰写。由于这种表示是一个显式的图，综述因此成为“活的”：新论文作为一个节点加入，通过其关系被安置到结构中，只有受影响的部分才会被重写。在 Bloom-Eval 上，LiveSurvey 达到了最先进的性能，在主题覆盖方面取得了最大的提升。

    arXiv:2612.27329v1 Announce Type: new  Abstract: Automatic survey generation is typically cast as multi-document summarization: each paper is compressed into a summary before writing, the relations between papers are never represented, and the survey must be regenerated from scratch whenever the literature moves. We present LiveSurvey, which represents a body of work as a typed relation graph. Its nodes are papers with their key claims, its edges are relations between papers. The graph drives the writing: its communities organize the papers into sections and subsections, its stated relations supply the comparisons between papers, and each paper is written from its own source pages. Because the representation is an explicit graph, the survey becomes \emph{living}: a new paper enters as a node, is placed in the structure through its relations, and only the affected parts are rewritten. On Bloom-Eval, LiveSurvey achieves state-of-the-art performance, with the largest gains in topic covera
    
[^137]: MinervaE：使用两种枢轴语言训练开源多语言混合专家（MoE）模型

    MinervaE: Training an Open-Source Multilingual MoE with Two Pivot Languages

    [https://arxiv.org/abs/2612.27322](https://arxiv.org/abs/2612.27322)

    MinervaE是一个以英语和意大利语为双枢轴语言的开源多语言MoE大模型，总参数200亿、每token激活30亿，基于8.3万亿token的24种欧洲语言数据预训练，并完整发布了训练数据、中间检查点和文档。

    

    大语言模型（LLM）的能力日益增强，但其背后的数据和训练过程往往仍不透明。尽管近期的开源工作提升了可复现性，但它们大多以英语为中心，限制了将多种语言置于同等核心地位来研究训练策略的空间。为解决这一问题，我们推出了MinervaE，一个开源的多语言混合专家（MoE）语言模型，总参数量为200亿，每个token激活30亿参数。MinervaE在约8.3万亿个token上进行了预训练，涵盖24种欧洲语言，其中英语和意大利语作为枢轴语言。我们发布了训练数据、中间检查点以及全面的文档。MinervaE具有针对意大利语形态和分词效率优化的双枢轴分词器，以及逐步提升数据质量的三阶段预训练策略。该模型实现了强劲的通用性能。

    arXiv:2612.27322v1 Announce Type: new  Abstract: Large Language Models (LLMs) are increasingly capable, yet the data and training processes underlying their capabilities often remain opaque. While recent open-source efforts improve reproducibility, they remain largely English-centric, limiting the study of training strategies that treat multiple languages as equally central. To address this, we introduce MinervaE, an open-source multilingual Mixture-of-Experts (MoE) language model with 20B total parameters, of which 3B are active per token. MinervaE is pretrained on approximately 8.3T tokens spanning 24 European languages, with English and Italian serving as pivot languages. We release the training data, intermediate checkpoints, and comprehensive documentation. MinervaE features a bi-pivot tokenizer optimized for Italian morphology and tokenization efficiency, and a three-stage pretraining strategy that progressively improves data quality. The model achieves strong general performance
    
[^138]: GraphReduce：面向电商评论洞察的覆盖保持型LLM聚合方法

    GraphReduce: Coverage-Preserving LLM Aggregation for E-commerce Review Insights

    [https://arxiv.org/abs/2612.27283](https://arxiv.org/abs/2612.27283)

    GRAPHREDUCE提出了一种覆盖保持的电商评论洞察聚合框架，将冻结句子嵌入上的对比投影、基于局部邻域的图聚类与LLM命名排序相结合，在生成商品级洞察的同时完整保留每条洞察对应的评论来源，实现可追溯的评论洞察挖掘。

    

    在电子商务中，商品详情页（PDP）通常包含数百甚至数千条顾客评论，但界面只能展示少量简洁可靠的洞察。因此，一个实用的评论聚合系统必须在抽象出反复出现主题的同时，保留哪些评论支持每条洞察。我们将这一问题定义为结构化的评论-洞察挖掘：首先提取评论级元组，然后将其聚合为具有明确成员可追溯性的、经过排序的商品级洞察簇。我们提出了GRAPHREDUCE，一个面向商品规模评论洞察聚合的覆盖保持型框架。该框架结合了在冻结句子嵌入之上对比训练的投影层、基于局部邻域结构的图聚类，以及用于命名和排序规范洞察簇的LLM缩减/排序器。通过将成员统计放在生成步骤之外进行，GRAPHREDUCE保持了完整的元组覆盖，并避免了生成式方法常见的……（原文摘要至此截断）

    arXiv:2612.27283v1 Announce Type: cross  Abstract: In e-commerce, product detail pages (PDPs) often contain hundreds or thousands of customer reviews, yet the interface can surface only a small set of concise and reliable insights. A useful review aggregation system must therefore abstract recurring themes while preserving which reviews support each insight. We study this problem as structured review-insight mining: review-level tuples are first extracted and then aggregated into ranked product-level insight clusters with explicit member traceability. We propose GRAPHREDUCE, a coverage-preserving framework for product-scale review insight aggregation. It combines a contrastively trained projection layer over frozen sentence embeddings, graph-based clustering on local neighborhood structure, and an LLM reducer/ranker for naming and ordering canonical clusters. By keeping membership accounting outside the generative step, GRAPHREDUCE preserves complete tuple coverage and avoids a common 
    
[^139]: 单语义检索

    Monosemantic Retrieval

    [https://arxiv.org/abs/2612.27275](https://arxiv.org/abs/2612.27275)

    该论文提出“单语义检索”方法，在稀疏自编码器提取的单语义特征上学习每个特征的检索权重来索引文档，从而同时解决LLM嵌入检索中多义性表示和高维余弦相似度稀释细微相关性信号两大根本问题。

    

    检索系统从根本上是将一种表示方法与用于比较它们的相似性度量相配对，以检索相关文档。大语言模型（LLM）中的多义性是此类系统面临的一种表示层面的约束，它使相关文档的特征与其他可能与查询无关的特征叠加在一起。与此同时，高维嵌入空间中的余弦相似度会稀释那些决定细微相关性差异的组件在检索中的权重。LLM可解释性研究一直侧重于从多义表示中恢复单语义特征的方法。我们假设这类方法可以解决基于LLM嵌入的检索中的根本性问题。我们提出了单语义检索，通过在稀疏自编码器提取的单语义表示之上学习每个特征的检索权重，并使用它们来为文档建立索引以进行检索。这使得能够匹配稀疏的……

    arXiv:2612.27275v1 Announce Type: cross  Abstract: A retrieval system fundamentally pairs a representation method with a similarity metric that compares them to retrieve relevant documents. Polysemanticity in LLMs is a representational constraint for such systems, leaving the features of the relevant documents superpositioned with others that may not be relevant to the query. At the same time, cosine similarity in high dimensions of the embeddings dilutes the weight of components that decide nuanced relevance during retrieval. Interpretability research in LLMs has emphasized methods which recover monosemantic features from polysemantic representations. We hypothesize that such methods can solve the foundational issues in retrieval using LLM based embeddings. We introduce Monosemantic Retrieval (MR), where we learn per-feature retrieval weights over over monosemantic representations from Sparse Autoencoders and use them to index documents for retrieval. This enables matching the sparse 
    
[^140]: CWAGraph：在基于图的RAG中检索从未被显式识别的内容

    CWAGraph: Retrieving What Was Never Explicitly Identified in Graph-Based RAG

    [https://arxiv.org/abs/2612.27273](https://arxiv.org/abs/2612.27273)

    该论文提出CWAGraph框架，通过在基于图的RAG中引入封闭世界假设（CWA）层来表示局部完整性陈述的范围和边界，解决了现有开放世界假设下无法捕捉封闭语料库中范围限定规则的问题。

    

    与仅在文本段落中检索信息的基于文本块的检索增强生成（RAG）方法不同，基于图的RAG方法通过实体-关系图来提升性能。然而，现有的基于图的RAG方法通常在开放世界假设（OWA）下表示图中的事实，即缺失的边（关系）意味着未知而非错误。这一原则对于许多封闭语料库（如技术手册和规章制度）来说是有问题的，因为这些语料库中的规则通常通过范围限定的陈述来表达（例如“所有X”、“除Y之外”或“仅限Y”），本文将其称为局部完整性陈述（LCS）。LCS将规则应用于每一个未被提及但处于范围内的实体，而OWA图无法显式且完整地表示这些内容。为解决这一问题，我们提出了CWAGraph，这是一个基于图的RAG框架，通过增加一个封闭世界假设（CWA）层来表示LCS的局部范围和边界。

    arXiv:2612.27273v1 Announce Type: cross  Abstract: Unlike chunk-based Retrieval-Augmented Generation (RAG) methods which retrieve information only from text passages, graph-based RAG methods improve their performance through entity-relation graphs. However, existing graph-based RAG methods typically represent graph facts under the Open World Assumption (OWA), where an absent edge (relation) means unknown rather than false. This principle is problematic for many closed corpora including technical manuals and regulations, where rules are generally stated through scope-bounded statements (such as all X, except Y or only Y) named as local completeness statements(LCSs) in this paper. LCS apply rules to every unmentioned in-scope entity which cannot be explicitly and completely represented by the OWA graph. To address this problem, we propose CWAGraph, which is a graph-based RAG framework augmented with a Closed World Assumption (CWA) layer representing local scope and boundaries for LCSs. T
    
[^141]: 读时编译还是写时编译？面向智能体检索的混合上下文图

    Compile-on-Read or Compile-on-Write? A Hybrid Context Graph for Agentic Retrieval

    [https://arxiv.org/abs/2612.27248](https://arxiv.org/abs/2612.27248)

    论文提出 Engram——一个部署在 PayPal 智能体平台上的混合记忆架构，它以不可变的事件账本（写时保留原始数据）为底层，叠加可再生成、带溯源标注的图投影（读时快速合成），论证“写时编译”与“读时编译”并非替代关系而是互补层次，从而兼顾数据源忠实性与快速可浏览的检索能力。

    

    AI 智能体越来越依赖长期存续的记忆基础设施来跨会话、工具和用户维护上下文。在智能体信息检索的设计空间中，有两种主流架构模式：写时编译系统在知识到来时预先将其合成，而读时编译系统保留原始事件，仅在检索时才进行合成。前者支持快速、可浏览的检索，但必然体现编辑者的取舍选择，并可能掩盖矛盾之处；后者保留了数据源的忠实性，却迫使每次查询都从零开始重建上下文。我们认为，对于智能体信息检索而言，这两种模式并非非此即彼的替代方案，而是相互叠加的层次。我们提出了 Engram，一个部署于 PayPal 智能体平台上的上下文图，它将不可变的事件账本与可重新生成、带溯源标注的图投影相结合。本文的主要贡献是一种面向智能体信息检索的混合记忆架构，它将不可变的事件捕获与……（原文摘要在此处截断）

    arXiv:2612.27248v1 Announce Type: cross  Abstract: AI agents increasingly rely on long-lived memory infrastructure to maintain context across sessions, tools, and users. Two architectural patterns dominate this design space for agentic information retrieval: compile-on-write systems that pre-synthesize knowledge as it arrives, and compile-on-read systems that preserve raw events and synthesize only at retrieval time. The former supports fast, browsable retrieval but necessarily reflects editorial choices and can obscure contradictions; the latter preserves source fidelity but forces each query to reconstruct context from scratch. We argue that, for agentic IR, these are not alternatives but layers. We present Engram, a context graph deployed in PayPal's agent platform that combines an immutable event ledger with a regenerable, provenance-annotated graph projection. The paper's primary contribution is a hybrid memory architecture for agentic IR that separates immutable event capture fro
    
[^142]: SciLogic：从科学论文到科学推理

    SciLogic: From Scientific Papers to Scientific Reasoning

    [https://arxiv.org/abs/2612.27240](https://arxiv.org/abs/2612.27240)

    SciLogic提出了一种轻量级的表示框架，将单篇实证科学论文中隐含的论证结构（证据、假设与推理规则）显式化，实现从科学论文到可表示的科学推理的转化。

    

    科学出版物通过叙述性文本、图表和表格来传达研究结果，但其结论背后的论证结构在很大程度上仍是隐含的：哪些观察结果被作为证据提出，推理依赖于哪些假设，以及哪些替代性解释仍然未被排除。在材料科学和化学等实证学科中，使这种结构显式化尤为困难，因为这些学科的结论建立在异质且可被推翻的证据之上，而非形式化证明。为了应对这一挑战，我们提出了SciLogic——一种轻量级、面向实现的表示框架（profile），用于表示单篇实证论文已发表的论证依据，并报告了参考实现的初步经验。SciLogic将已有的论证概念（尤其是来自Micropublications的概念）与三个重点相结合：关系可以记录显式的推理规则（warrant）及其依据……

    arXiv:2612.27240v1 Announce Type: cross  Abstract: Scientific publications communicate results through narrative prose, figures, and tables, but the structure of the argument behind their conclusions remains largely implicit: which observations are offered as evidence, which assumptions an inference depends on, and which alternative explanations remain open. Making this structure explicit is particularly difficult in empirical disciplines such as materials science and chemistry, where conclusions rest on heterogeneous and defeasible evidence rather than formal proof.   To address this challenge, we present SciLogic, a lightweight, implementation-oriented profile for representing the published justification of a single empirical paper, and report first experience with a reference implementation. SciLogic combines established argumentation concepts, in particular from Micropublications, with three emphases: relations can record an explicit inference rule (warrant) together with its basis
    
[^143]: SinkLoop：面向长上下文循环深度语言模型的对齐浅层预填充KV复用

    SinkLoop: Aligned Shallow-Prefill KV Reuse for Long-Context Recurrent-Depth Language ModelsZuowei Zhang, Xiaotian Li, Siyuan Li, Te Sun, Shipeng Luo, Chenghao Sun, Hanbo Song

    [https://arxiv.org/abs/2612.26528](https://arxiv.org/abs/2612.26528)

    SinkLoop通过将前四个位置固定为完整深度、用不实际生成的per-head pre-RoPE缩放平移（在Triton内核内即时应用）将背景KV映射到深循环，并仅对问题关注的约10% token惰性加深，解决了浅层预填充KV复用错置注意力汇聚点（attention sink）的问题，从而大幅降低循环深度语言模型的长上下文预填充开销。

    

    循环深度（循环式）语言模型将同一个块重复用于R次循环，因此每个前缀token都会存储R份键值（KV）缓存，并付出R倍的预填充计算量，这一开销在长上下文服务中占据主导地位。一种自然的补救方法是仅用浅层循环预填充上下文，并用廉价的替身来代替更深的循环，然而我们发现这种朴素替代之所以失败，并非因为缺乏证据，而是因为它错置了注意力汇聚点：对齐的浅层键会使第一个位置的注意力质量流失达21倍之多，并将其溢出到相邻位置上。我们提出SinkLoop，它将前四个位置固定为完整深度，并通过在每个注意力头上施加的pre-RoPE缩放平移，将剩余的背景KV映射到更深的循环，该操作在由三个模块组成的Triton内核内即时应用且从不实际生成，同时仅对问题所关注的10%的token进行惰性加深。在Ouro-1.4B/2.6B/2.6B-Thinking和Huginn-3.5B模型上，SinkLoop重新……（原摘要在此处截断）

    arXiv:2612.26528v1 Announce Type: new  Abstract: Recurrent-depth (looped) language models reuse one block for $R$ loops, so every prefix token stores $R$ copies of its key-value (KV) cache and pays $R$ times the prefill compute, a cost that dominates long-context serving. A natural remedy is to prefill the context with only a shallow loop and stand in for deeper loops with cheap substitutes, yet we find that naive substitution fails not for lack of evidence but because it displaces the attention sink: aligned shallow keys drain the first position's attention mass by $21\times$ and spill it onto neighboring positions. We introduce SinkLoop, which pins the first four positions at full depth, maps the remaining background KV to deeper loops with a per-head pre-RoPE scale-and-shift that is applied inside a three-block Triton kernel and never materialized, and lazily deepens only the 10% of tokens that the question attends to. Across Ouro-1.4B/2.6B/2.6B-Thinking and Huginn-3.5B, SinkLoop re
    
[^144]: Codar-Bio-Bench：基于证据支撑的多模态评分评估自主智能体在开放式生物信息学研究中的表现

    Codar-Bio-Bench: Evaluating Autonomous Agents on Open-Ended Bioinformatics Studies with Evidence-Grounded Multimodal Scoring

    [https://arxiv.org/abs/2612.25928](https://arxiv.org/abs/2612.25928)

    Codar-Bio-Bench 是一个包含 20 项开放式生物信息学研究任务的基准，通过多模态评审器核查智能体的报告、图表与证据引用，实现了无需唯一参考答案的基于证据的自主智能体评估，并揭示了不同智能体与模型间约 34.6 分的性能差距。

    

    在开放式生物信息学研究中，多种分析都可以支持站得住脚的结论。因此，评估自主智能体需要考察它如何论证自己的结论，即使不存在唯一的参考答案。我们提出了 Codar-Bio-Bench，这是一个包含 20 项基于公开数据集（0.39 MB–16.4 GB）研究的基准。智能体在沙盒中选择并执行一项分析，然后提交报告、图表和源数据表。一个多模态评审器对研究进行评估，并将图表与其数据来源进行核对。代码在 347 条研究标准和 62 个图表单元上汇总评分，应用误差上限，并从执行日志中核实引用内容。我们分别报告过程得分与资源使用情况。在 15 种配置（共 300 次运行）中，使用未取整的平均值，八个智能体在 DeepSeek-V4.1-Flash-1017 上的平均分差距为 34.61 分（44.70–79.32），八个模型在 Codar 中的平均分差距为 34.68 分（57.09–91.76）。在模型比较的 160 次运行中，120 次运行……（原文摘要到此截断）

    arXiv:2612.25928v1 Announce Type: new  Abstract: In open-ended bioinformatics research, several analyses can support defensible conclusions. Evaluating an autonomous agent therefore requires assessing how it justifies its claims, even when no single reference answer exists. We introduce Codar-Bio-Bench, a benchmark of 20 studies on public datasets (0.39 MB-16.4 GB). Agents choose and execute an analysis in a sandbox, then submit a report, figures, and source tables. A multimodal judge assesses the research and checks plots against their sources. Code aggregates grades across 347 research criteria and 62 figure units, applies error caps, and verifies quotations from execution logs. We report process scores and resource use separately. Across 15 configurations (300 runs), the spread in mean scores is 34.61 points for eight agents on DeepSeek-V4.1-Flash-1017 (44.70-79.32) and 34.68 for eight models in Codar (57.09-91.76), using unrounded means. Of 160 runs in the model comparison, 120 sco
    
[^145]: FormalEcon：一个用于经济理论形式化验证与问题求解的多智能体系统

    FormalEcon: A Multi-Agent System for Formal Verification and Problem Solving in Economic Theory

    [https://arxiv.org/abs/2612.23709](https://arxiv.org/abs/2612.23709)

    FormalEcon 是一个基于 Lean 证明助手的多智能体 AI 系统，通过严格角色分工的专业化智能体协作，实现已发表经济理论的形式化验证以及无标准答案的开放性理论问题求解。

    

    我们提出了 FormalEcon，一个围绕 Lean 证明助手构建的多智能体 AI 系统，用于验证已发表的经济理论，并在没有标准答案的情况下求解开放性理论问题。与针对具有规范定义的固定命题数学而设计的 Lean 证明器不同，经济理论依赖于塑造底层模型的文字惯例，会在不同论文间调整定义，并经常提出开放性问题。在严格的角色分离原则指导下，FormalEcon 将命题撰写、证明以及独立的基于 Lean 的审计分配给专门化的大型语言模型智能体。具体而言，该系统记录每个形式化假设与源文本的对应关系，在复用前检查定义兼容性，将被反驳的命题与经 Lean 验证的反例及已证明的配套命题相配对，并按问题类型对开放性问题进行分派。在研究生微观经济学教材和四项研究（摘要在此处截断）

    arXiv:2612.23709v1 Announce Type: new  Abstract: We propose $\mathtt{FormalEcon}$, a multi-agent AI system built around the Lean proof assistant for verifying published economic theory and solving open-ended theoretical problems without answer keys. Unlike Lean provers designed for fixed-statement mathematics with canonical definitions, economic theory relies on prose conventions that shape the underlying model, adapts definitions across papers, and routinely poses open-ended questions. Guided by a strict separation of roles, $\mathtt{FormalEcon}$ divides statement writing, proving, and independent Lean-backed auditing across specialized large language model agents. Specifically, it records how each formal assumption relates to the source text, checks definition compatibility before reuse, pairs refuted claims with Lean-verified counterexamples and proved companion statements, and routes open-ended questions by question type. Across a graduate microeconomics textbook and four research 
    
[^146]: 循环Transformer中的通道主导动态

    The Dynamics of Channel Dominance in Looped Transformers

    [https://arxiv.org/abs/2612.21667](https://arxiv.org/abs/2612.21667)

    该研究追踪循环Transformer中隐藏通道激活峰值主导地位的动态变化，揭示了通道主导权在迭代传递间的竞争与转移机制，并证明操控早期循环中的特定通道方向能够因果性地决定后续循环的预测结果。

    

    序列中哪个隐藏通道拥有最大的绝对激活值？这个峰值又能为我们揭示关于未来计算的什么信息？我们在六个循环Transformer检查点和两个前馈对照组上追踪通道主导地位。在Huginn中，同一个模块在三次连续传递中将某通道的中位数峰值幅度降低至少74%，但该通道仅在第一次传递中失去主导地位。在Parcae中，阻断排名第二通道的两个贡献会使128个输入中其竞争者获胜的全部72次结果发生逆转，而恢复任一贡献即可挽回全部72次。在Ouro中，我们构建了在全局峰值以及循环主导通道的每个条目上都保持一致的扰动状态对。在其余坐标上编辑单个方向，相对于匹配的随机编辑，在全部64对中经过四轮循环后均降低了预测损失，甚至在13对中的原始目标坐标处产生了相反的符号。

    arXiv:2612.21667v1 Announce Type: cross  Abstract: Which hidden channel holds the largest absolute activation in a sequence, and what does that peak tell us about future computation? We track channel dominance across six looped Transformer checkpoints and two feedforward controls. In Huginn, the same block reduces a channel's median peak magnitude by at least 74% on three successive passes, yet the channel loses its majority only on the first. In Parcae, blocking two contributions from the runner-up reverses all 72 wins by its competitor among 128 inputs, and restoring either contribution recovers all 72. In Ouro, we construct pairs of perturbed states that agree on the global peak and every entry in a recurrently dominant channel. Editing a single direction in the remaining coordinates lowers prediction loss relative to matched random edits in all 64 pairs four loops later, even producing opposite signs at the original target coordinate in 13 pairs.
    
[^147]: 名字正确，地址错误：视觉语言模型依靠所见而非所言来检索知识

    Right Name, Wrong Address: VLMs Look Up Knowledge by What They See, Not What They Say

    [https://arxiv.org/abs/2612.20371](https://arxiv.org/abs/2612.20371)

    该论文揭示了视觉语言模型是通过感知实体的中层视觉表示（“地址”）而非其名称来检索知识的，并提出无需名称监督的ReAddress方法来移动该地址并从中读出名称，从而显著提升微调模型回答相关后续问题的能力。

    

    经过微调以赋予图像一个新名称后，视觉语言模型（VLM）每次都会说出这个名称，但Qwen3-VL-4B只能回答关于该实体的后续问题中的16.7%；而当把该名称置于答案开头时，这一比例可升至72.7%。标准指标衡量的是名称，而非知识。VLM是依靠所见而非所言来查找知识的：知识检索经由“地址”——即所感知实体的中层表示——进行，而名称只是下游的读出结果。在未经编辑的模型中，移植另一个实体的中层图像状态会随之转移其相关事实，而抑制名称并不能消除这些事实。现有的模型编辑方法只是重写名称，却让图像仍停留在旧地址，并且标准方法在无关输入上的局部性测试无法发现名称会向外观相似的实体溢出。ReAddress方法无需名称监督即可移动该“地址”，然后从中读出名称，在Qwen3-VL-4B的后续问题上达到55.9%，并超越了所有权重编辑基线。

    arXiv:2612.20371v1 Announce Type: new  Abstract: Fine-tuned to give an image a new name, vision-language models (VLMs) say it every time, yet Qwen3-VL-4B answers only 16.7% of follow-up questions about the entity, and 72.7% once that name is placed at the start of its answer. Standard metrics score the name, not the knowledge. VLMs look up knowledge by what they see, not what they say: retrieval runs through the address, a mid-layer representation of the perceived entity, while the name is read out downstream. In unedited models, transplanting another entity's mid-layer image states transfers its facts, while silencing the name does not remove them. Existing editors rewrite the name, leaving the image at its old address, and standard locality on unrelated inputs misses name spillover onto look-alikes. ReAddress moves the address without name supervision, then reads the name out of it, reaching 55.9% on Qwen3-VL-4B follow-up questions and beating every weight-editing baseline there and 
    
[^148]: RuqLM：小型阿拉伯语语言模型中什么在扩展？表层形式与词汇多样性饱和，实体持续性随规模增长

    RuqLM: What Scales in a Small Arabic Language Model? Surface Form and Lexical Diversity Saturate, Entity Persistence Scales

    [https://arxiv.org/abs/2612.19103](https://arxiv.org/abs/2612.19103)

    该研究从头训练了五个参数量跨越 40 倍范围的阿拉伯语小型语言模型，发现表层形式与词汇多样性随规模增大而饱和，而实体持续性（叙事一致性）随规模持续提升，并揭示了 1-5 分制 LLM 评审在语法与一致性上触及评分天花板且会系统性夸大创造力评分。

    

    TinyStories 表明，仅有几百万参数的英语语言模型就能生成流畅的故事，并且在 GPT-4 评分下，局部语法比叙事一致性更早达到平台期。这一顺序在阿拉伯语中是否成立尚不清楚：黏着词附接、性数一致以及位置正字法使得即使是表层字符串的构成都十分困难，而 1-5 分制的 LLM 评审量表在简短的合成故事上会触及评分上限。我们在固定的 7680 万 token 预算下（对 50,003 篇合成的现代标准阿拉伯语故事进行六个 epoch 的训练），从头训练了五个阿拉伯语 Transformer 语言模型，参数量跨越 40 倍范围（0.74M 至 29.89M），并用第二个随机种子重新训练了全部五个模型，同时与 token 级别的 5-gram 基线以及高学习率的 0.74M 对照模型进行比较。在 50 篇经人工评分的语料库故事上，一个 70B 的 LLM 评审对语法和一致性给出了 5.00 ± 0.00 的满分（ρ = 0.000），同时将创造力评分夸大了 1.48 分。因此，我们测量……

    arXiv:2612.19103v1 Announce Type: new  Abstract: TinyStories showed that English language models of a few million parameters generate fluent stories and, under GPT-4 grading, that local grammar plateaus earlier than narrative consistency. Whether that order holds in Arabic is less clear: clitic attachment, gender agreement, and positional orthography make even the surface string costly to form, while 1-5 LLM-judge rubrics hit a ceiling on short synthetic stories. We train five Arabic Transformer language models from scratch across a 40x parameter range (0.74M to 29.89M) on a fixed 76.8M-token budget (six epochs over 50,003 synthetic Modern Standard Arabic stories), retrain all five models from a second random seed, and compare against a token-level 5-gram baseline and a high-learning-rate 0.74M control. On 50 human-rated corpus stories, a 70B LLM judge assigns 5.00 +/- 0.00 on grammar and consistency ($\rho = 0.000$) while inflating creativity by +1.48 points. We therefore measure scal
    
[^149]: QiMeng-KernelAgent：为高性能内核生成闭合反馈-行动循环

    QiMeng-KernelAgent: Closing the Feedback-Action Loop for High-Performance Kernel Generation

    [https://arxiv.org/abs/2612.18369](https://arxiv.org/abs/2612.18369)

    该论文提出QiMeng-KernelAgent，一个双层闭环框架，通过修复LLM内核生成中断裂的反馈-行动循环、将硬件性能反馈与针对性优化行动对齐，显著降低了token消耗并提升了高性能GPU内核的生成质量。

    

    高性能GPU内核对现代AI系统至关重要，但其开发传统上需要大量的硬件专业知识。近年来，大型语言模型（LLM）智能体能够利用运行时和性能分析反馈来生成、验证和优化内核，但性能优化仍然极度消耗token，且往往远不及专家水平。我们发现核心瓶颈在于反馈-行动循环的断裂：硬件性能分析数据虽然能揭示执行症状，却无法提供从症状到瓶颈或可执行程序修改的可靠因果映射。因此，现有智能体在很大程度上是在庞大且相互耦合的CUDA优化空间中进行黑盒试错，导致冗余迭代和高昂的token消耗。我们提出QiMeng-KernelAgent，这是一个双层闭环框架，能够将性能反馈与有针对性的优化行动对齐。其上层引入了PlanDSL，一种领域特定语言……

    arXiv:2612.18369v1 Announce Type: cross  Abstract: High-performance GPU kernels are critical to modern AI systems, yet their development traditionally requires substantial hardware expertise. Recent large language model (LLM) agents can generate, validate, and optimize kernels using runtime and profiling feedback, but performance optimization remains token-intensive and often falls far short of expert practice. We find that the central bottleneck is a broken feedback-action loop: hardware profiles expose execution symptoms but do not provide a reliable causal mapping to bottlenecks or actionable program revisions. Consequently, existing agents largely perform black-box trial-and-error over an enormous, coupled CUDA optimization space, leading to redundant iterations and high token consumption. We propose QiMeng-KernelAgent, a dual-layer closed-loop framework that aligns performance feedback with targeted optimization actions. Its upper layer introduces PlanDSL, a domain-specific langua
    
[^150]: 基于框架的嵌入空间的语义结构

    The Semantic Structure of Frame-Based Embedding Spaces

    [https://arxiv.org/abs/2612.17773](https://arxiv.org/abs/2612.17773)

    本研究提出仅基于词-框架共现构建词汇表示的新方法，其与相似性判断高度一致并在基准测试中超越SGNS，同时揭示了全局框架凝聚与局部功能相似性两个层次的语义组织结构。

    

    分布式语义模型通常通过与其他词汇项的共现来表示词汇意义。在本研究中，我们探索了基于语义框架的分布式上下文的另一种定义，仅从词-框架共现中构建词汇表示。我们使用基于计数和预测型两种表示方法，研究了由此产生的语义空间的语言和几何特性。在WordSim-353上的评估显示，这些表示与相似性判断的一致性强于相关性判断，且基于计数的表示在所有评估基准上都优于SGNS。进一步的分析揭示了两个层次的全局组织：共享主导框架的词汇项表现出显著的凝聚性，而层次聚类则揭示了更广泛的概念分组。相比之下，单个框架组内的局部组织似乎反映了更细粒度的功能相似性。

    arXiv:2612.17773v1 Announce Type: new  Abstract: Distributional semantic models typically represent lexical meaning through co-occurrence with other lexical items. In this study, we explore an alternative definition of distributional context based on semantic frames, constructing lexical representations solely from word-frame co-occurrences. Using both count-based and predictive representations, we investigate the linguistic and geometric properties of the resulting semantic spaces. Evaluation on WordSim-353 reveals stronger alignment with similarity than relatedness judgements, with count-based representations outperforming SGNS across all evaluated benchmarks. Further analyses reveal two levels of global organisation: lexical items sharing dominant frames exhibit significant co- hesion, while hierarchical clustering reveals broader conceptual groupings. Local organisation within individual frame groups, in contrast, appears to reflect finer-grained functional similarities. These find
    
[^151]: 可修订就绪的记忆：笔记必须保留什么才能在前提改变后重新计算

    Revision-Ready Memory: What a Note Must Keep So That a Changed Premise Can Be Recomputed

    [https://arxiv.org/abs/2612.16362](https://arxiv.org/abs/2612.16362)

    研究发现压缩记忆的高召回率并不能保证可修订性，笔记必须保留带标注操作数的规则（而非记录所选项）才能在前提改变后正确重算，并需通过隐藏探针将规则身份与答案准确性分开审计。

    

    模型自身推理的记忆通常被压缩到一定预算内，而压缩记忆的评估标准通常是召回率。我们证明高召回率并不能保证可修订性：在一个包含200个条目、覆盖四个领域的基准测试中，一个32字符的摘要将召回率保持在98%，但修订成功率从91%降至57%，在公式密集的条目上更是降至14%。通过与等长笔记的配对消融实验，我们识别出缺失的内容：在4B参数的阅读器上，存储带有标注操作数的规则可将修正后的数量从58%提升至98%，而记录选择了哪个操作数则没有带来任何提升。第二个实验揭示了一个测量问题：一个表达式可以在并非预期规则的情况下正确回答修正问题。因此，我们使用能翻转操作数绑定关系的隐藏探针，将规则身份与答案准确性分开评分。在该审计下，一个将推理轨迹转录为类型化账本的写入器在94%的条目上保留了预期规则，并回答了……（摘要截断）

    arXiv:2612.16362v1 Announce Type: new  Abstract: Memories of a model's own reasoning are usually compressed to a budget, and compressed memories are evaluated on recall. We show that high recall does not guarantee revision: across a 200-item, four-domain benchmark, a 32-character summary preserves recall at 98% while revision falls from 91% to 57%, and to 14% on formula-heavy items. A paired ablation with notes of matched length identifies the missing content: at a 4B reader, storing the rule with labeled operands lifts the corrected quantity from 58% to 98%, while recording which operand was chosen adds nothing. A second experiment exposes a measurement problem: an expression can answer a correction correctly without being the intended rule. We therefore score rule identity separately from answer accuracy, using hidden probes that flip which operand binds. Under that audit, a writer that transcribes the trace into a typed ledger preserves the intended rule on 94% of items and answers 
    
[^152]: LoopChem：解决分子字符串生成中跨循环的表示对齐与推导状态衰减问题

    LoopChem: Addressing Representation Alignment and Derivation-State Decay across Loops in Molecular String Generation

    [https://arxiv.org/abs/2612.14519](https://arxiv.org/abs/2612.14519)

    LoopChem提出了一种参数高效的循环Transformer，通过连续步位置注入、层归一化再居中和CKA辅助训练目标，解决了分子SMILES生成中深层循环导致的表示对齐漂移与推导状态衰减问题。

    

    权重绑定的递归（循环）Transformer通过在多次递归传递中复用单个共享模块，为序列建模提供了强大的参数效率，但将其应用于分子字符串生成（SMILES）时，往往会在深层循环中引发表示对齐漂移和推导状态衰减问题。我们提出了LoopChem，一种面向从头分子生成的参数高效循环Transformer，并在QM9、ZINC250k、ChEMBL和COCONUT数据集上进行了评估。LoopChem结合了连续步位置注入、层归一化再居中以及辅助的中心核对齐（CKA）训练目标，将潜在表示锚定到初始token语义上，并在递归迭代过程中保持形式文法状态。我们通过CKA和压缩映射理论分析了不动点吸引子坍缩、混沌轨迹以及步调制稳定性，并引入了一个无参数的……（摘要在此处截断）

    arXiv:2612.14519v1 Announce Type: cross  Abstract: Weight-tied recursive (looped) transformers offer strong parameter efficiency for sequential modeling by reusing a single shared block across recurrent passes, yet applying them to molecular string generation (SMILES) often causes representation alignment drift and derivation-state decay across deep loops. We introduce \textbf{LoopChem}, a parameter-efficient looped transformer for de novo molecular generation evaluated on \textbf{QM9}, \textbf{ZINC250k}, \textbf{ChEMBL}, and \textbf{COCONUT}. LoopChem combines continuous step-positional injection, layer-normalization re-centering, and an auxiliary centered kernel alignment (CKA) training objective to anchor latent representations to initial token semantics and preserve formal grammar states across recurrent iterations. We analyze fixed-point attractor collapse, chaotic trajectories, and step-modulated stability via CKA and contraction mapping theory, and introduce a parameter-free, in
    
[^153]: 相同的检查点，不同的判定：对遗忘评估方式的审计

    Same Checkpoint, Different Verdict: An Audit of How Forgetting Is Evaluated

    [https://arxiv.org/abs/2612.14433](https://arxiv.org/abs/2612.14433)

    该论文审计了TOFU和FIUBench等机器遗忘评估基准，发现“遗忘”的判定取决于统计检验读取模型输出的数量——读取越少越容易判定遗忘成功，并揭示了这类基准将“检验未发现差异”直接推定为遗忘成立这一举证逻辑的根本缺陷。

    

    诸如TOFU之类的机器遗忘基准在统计检验无法将模型与从未见过该数据的模型区分开来时，便宣布该模型已经“遗忘”了某些数据。这样的判定本不应依赖于检验读取了模型输出的多少内容，但实际上却存在这种依赖。在官方评估器的输出上，当读取全部二十位待遗忘作者时，TOFU发布的NPO检查点未能通过测试；而当读取几乎任意两位作者时（190对中的189对），它却能通过测试。在全部398个公开的TOFU检查点上，以及在FIUBench上，较小的评估会通过那些被较大评估拒绝的模型，反之则不然。遗忘本质上是一种等价性主张，然而这些基准却在检验未能发现差异时便推定遗忘成立；举证责任落在了评估上，而评估看到的越少，它判定的“遗忘”就越多。我们进一步确认了这一解释的三个预测：只有将不显著检验视为通过的规则会随评估规模缩小而放宽；携带这种规则的……

    arXiv:2612.14433v1 Announce Type: cross  Abstract: Unlearning benchmarks such as TOFU declare that a model has forgotten some data when a statistical test fails to tell it apart from a model that never saw the data. Such a verdict should not depend on how much of the model's output the test reads. It does. On the official evaluator's outputs, TOFU's released NPO checkpoint fails the test when all twenty forget authors are read and passes when almost any two are (189 of the 190 pairs). Across all 398 public TOFU checkpoints, and on FIUBench, smaller evaluations pass models that larger ones reject, and not the other way round. Forgetting is a claim of equivalence, yet the benchmarks presume it whenever a test fails to find a difference; the burden of proof falls on the evaluation, and the less it sees, the more forgetting it finds. We confirm three further predictions of this account: only rules that count a non-significant test as a pass loosen as evaluations shrink; carrying such a rul
    
[^154]: W\"uNLP参加COILD-INDIC-MT 2026：面向印度语言间直接翻译的LoRA微调大语言模型及罗马化的代价

    W\"uNLP at COILD-INDIC-MT 2026: LoRA-Tuned LLMs for Direct Indic-Indic Translation and the Cost of Romanization

    [https://arxiv.org/abs/2612.13565](https://arxiv.org/abs/2612.13565)

    该论文使用原生文字通过LoRA联合微调Sarvam-30B和Gemma-3-12B大语言模型，实现印度语言间的直接翻译，在COILD-INDIC-MT 2026无约束赛道的全部12个翻译方向上均获得第一名。

    

    我们展示了参加COILD-INDIC-MT 2026共享任务的工作，该任务专注于六对印度语言之间的直接翻译，旨在促进欠资源印度语言的机器翻译。具体而言，我们参加的是无约束赛道，该赛道允许对预训练模型进行微调。在这一设定下，我们评估了开源的仅解码器大语言模型（LLM），采用零样本和少样本提示方法，以及基于LoRA的微调方法。我们提交的系统基于Sarvam-30B和Gemma-3-12B，使用原生文字在12个翻译方向上进行联合微调。我们的团队W\"uNLP在无约束赛道中获得第一名，在全部12个翻译方向上均取得了最佳性能。我们实验的代码已在 https://github.com/formallinguist/Icon_2026 公开。

    arXiv:2612.13565v1 Announce Type: new  Abstract: We present our submission to the COILD-INDIC-MT 2026 shared task, which focuses on direct translation across six pairs of Indian languages, facilitating machine translation for under-resourced Indian languages. Specifically, we participate in the unconstrained track, which permits fine-tuning of pretrained models. Within this setting, we evaluate open-source decoder-only large language models (LLMs) using zero-shot and few-shot prompting, as well as LoRA-based fine-tuning approaches. Our submitted systems are based on Sarvam-30B and Gemma-3-12B, fine-tuned jointly across 12 translation directions using native scripts. Our team, W\"uNLP, secured first place in the unconstrained track, achieving the best performance across all 12 translation directions. The code for our experiments is publicly available at https://github.com/formallinguist/Icon_2026.
    
[^155]: 人格驻留在窗口中：激活会遗忘，文本会记忆

    Persona Lives in the Window: Activation Forgets, Text Remembers

    [https://arxiv.org/abs/2612.09642](https://arxiv.org/abs/2612.09642)

    本文通过干预实验证明，对话人格的漂移仅存在于上下文窗口的文本中而非模型隐藏状态中（激活扰动会被遗忘，写入文本可携带、覆盖或复位人格），并提出一个单参数追踪定律来预测人格复位动力学，其参数能以4倍之差区分不同模型架构。

    

    arXiv:2612.09642v1 公告类型： cross 摘要：当对话人格发生漂移时，这种漂移究竟存在于何处：是存在于模型向前传递的隐藏状态中，还是存在于上下文窗口本身的文本中？我们通过干预实验来回答这个问题，答案是窗口。对激活施加的强制干预不会留下任何特定于向量的痕迹，并且在一个回合内就会被遗忘。写入窗口的升级式文本会带动人格随之变化；中性文本会将其覆盖；一旦停止写入，已漂移的人格就会立即复位——窗口承载的是被写入的内容，而不是被要求的内容。在复位轨迹上，其动力学是可预测的：一个单参数追踪律 x_{t+1} = alpha*x* + (1-alpha)*x_t（设定点通过测量获得，采用留一轨迹法验证）能以4倍的差距区分不同架构（alpha = 0.98±0.05 与 0.22±0.04）。在升级轨迹上重新拟合时，该定律对于Qwen退化为仅依赖历史（alpha = 0.03），而Llama的速率保持不变（0.22）：追踪行为依赖于实验协议，而架构差异……

    arXiv:2612.09642v1 Announce Type: cross  Abstract: When a conversational persona slides, where does the slide live: in a hidden state the model carries forward, or in the text of the window itself? We answer by intervention, and the answer is the window. Force applied to the activations leaves no vector-specific trace and is forgotten within a turn. Escalating text written into the window carries the persona with it; neutral text overwrites it; a slid persona resets the moment the writes stop -- the window carries what was written, not what was asked for. On reset trajectories the dynamics are predictive: a one-parameter tracking law x_{t+1} = alpha*x* + (1-alpha)*x_t (setpoint measured, validated leave-one-trajectory-out) separates architectures by 4x (alpha = 0.98+/-0.05 vs 0.22+/-0.04). Refitted on escalation trajectories the same law collapses to history-only for Qwen (alpha = 0.03) while Llama's rate is unchanged (0.22): tracking is protocol-dependent, and the architecture differe
    
[^156]: 当没有任务时：指令微调大语言模型的默认助手模式

    When There Is No Task: The Default Assistant Mode of Instruction-Tuned LLMs

    [https://arxiv.org/abs/2612.09633](https://arxiv.org/abs/2612.09633)

    该论文发现指令微调大语言模型在面对空输入或无任务输入时，其内部状态会收敛到一个可测量、线性可分且具有因果承载作用的“默认助手模式”方向，该方向能直接决定模型的输出行为。

    

    让一个经过指令微调的大语言模型“什么都不做”——发送一条空消息、一句简单的"Hi."，或纯空白字符——在它写下任何一个词之前，其内部状态就已经收敛到一种特定的配置。我们将此称为“默认助手模式”，并证明它不是一种模糊的直觉，而是残差流中一个可测量、具有因果承载作用的方向。在四个指令微调模型（Qwen2.5 0.5B/3B/7B、Llama-3.2-3B）以及基座权重对照组上，八种异质空输入（空字符串、多语言问候语、空白字符、表情符号、乱码）下的状态与任务状态呈线性可分，留一法准确率达到 1.0——这种分离在长度匹配后依然存在，并非注意力汇聚现象，且在纯文本模式下不存在（即使基座权重在聊天协议下也会诱导出该模式）。该模式具有因果承载作用：将其修补到任务上下文中，会使输出从结构化代码翻转为"Hello! How can I help you w……"

    arXiv:2612.09633v1 Announce Type: cross  Abstract: Ask an instruction-tuned LLM to do nothing -- send an empty message, a bare "Hi.", or pure whitespace -- and before it writes a single word, its internal state has already settled into a specific configuration. We call this the default assistant mode, and we show it is not a vague intuition but a measurable, causally load-bearing direction in the residual stream. Across four instruction-tuned models (Qwen2.5 0.5B/3B/7B, Llama-3.2-3B) plus base-weight controls, states under eight heterogeneous null inputs (empty strings, multilingual greetings, whitespace, emoji, gibberish) are linearly separable from task states with leave-one-out accuracy 1.0 -- and the separation survives length matching, is not the attention sink, and is absent in raw-text mode (the chat protocol elicits it even from base weights). The mode is causally load-bearing: patching it into a task context flips the output from structured code to "Hello! How can I help you w
    
[^157]: 读写：测试自然语言作为拒答行为的因果通道

    Reading and Writing: Testing Natural Language as a Causal Channel for Refusal

    [https://arxiv.org/abs/2612.08720](https://arxiv.org/abs/2612.08720)

    本研究验证了自然语言可充当因果通道：通过自然语言自编码器的写回机制，人工撰写或由NLA读取构建的句子方向能在大模型第20-21层显著改变安全拒答行为，且不损害任务性能。

    

    自然语言自编码器能够将模型内部激活转化为流利的英语，但先前的审计表明，流利性并不能保证忠实性。我们评估了一种继承的写回通道作为因果检验方法：通过NLA重构器编码相互对比的英文描述，注入二者的差异向量，并在匹配的对照条件下测试其对拒答行为的影响。在Qwen2.5-7B-Instruct模型上，两句人工撰写的句子在第20层（中位 ρ = +0.612）和第21层（+0.412，零退化输出）显著改变了拒答行为，而安慰剂和ActAdd的效应读数为+0.000。将基于NLA自身读取所构建的方向写回同样能改变拒答（+0.756，而打乱标签时为+0.000），且在拒答下降之处，两个方向均保持了匹配的GSM8K任务准确率。注入这对写入句子使输出监视器漏检的含糊回复的拒答率从38%提升至70%，并且我们的控制条件用子空间内抽样取代了各向同性随机向量。

    arXiv:2612.08720v1 Announce Type: cross  Abstract: Natural Language Autoencoders (NLAs) translate internal activations into fluent English, yet prior audits show that fluency does not guarantee faithfulness. We evaluate an inherited write-back channel as a causal check by encoding contrasting English descriptions through the NLA reconstructor, injecting their difference, and testing refusal against matched controls. On Qwen2.5-7B-Instruct, two human-authored sentences move refusal at layer 20 (median $\rho = +0.612$) and layer 21 ($+0.412$, zero degenerate outputs), whereas placebos and ActAdd read $+0.000$. Writing back a direction built from the NLA's own readings also moves refusal ($+0.756$ versus $+0.000$ with shuffled labels), and both directions preserve matched GSM8K accuracy where refusal drops. Injecting the written pair raises refusal from 38% to 70% on hedged replies missed by an output monitor, and our controls replace isotropic random vectors with in-subspace draws. Aggre
    
[^158]: CoFE：通过多模态大语言模型中的粗细结合编码推进视觉文档理解

    CoFE: Advancing Visual Document Understanding with Coarse-plus-Fine Encoding in Multimodal Large Language Models

    [https://arxiv.org/abs/2612.08174](https://arxiv.org/abs/2612.08174)

    CoFE提出粗细结合差分分辨率编码框架，同时以原生分辨率和缩略图分辨率编码文档页面并高效精简融合特征，解决了视觉文档理解中图像清晰度与上下文开销之间的矛盾。

    

    本文研究视觉文档理解（VDU），即多模态大语言模型（MLLM）直接对扫描文档进行阅读理解，而无需事先进行基于OCR的解析。我们揭示了当前主流视觉编码器中存在的一个矛盾：非原生分辨率编码以牺牲图像清晰度为代价压缩视觉上下文，而原生分辨率编码虽然保留了精细细节，却带来上下文开销问题。我们提出CoFE来化解这一矛盾，这是一个建立在粗细结合差分分辨率编码之上的MLLM增强与微调框架。受人类先浏览缩略图以定位信息丰富区域的启发，CoFE：1）使用分辨率条件LoRA对视觉流进行分支，并以原生分辨率和缩略图分辨率对页面进行编码；2）通过级联可学习查询重采样和缩略图门控掩码来精简原生分辨率特征；3）将精简后的特征与（原文摘要在此处截断）

    arXiv:2612.08174v1 Announce Type: cross  Abstract: This paper studies visual document understanding (VDU), where a multimodal large language model (MLLM) performs reading comprehension directly on scanned documents without preceding OCR-based parsing. We disclose a conflict in prevalent visual encoders: \textbf{non-native-resolution encoding} compacts the visual context by sacrificing image definition, whereas \textbf{native-resolution encoding} preserves fine details but suffers context overhead. We untie this knot with CoFE, an MLLM augmentation and fine-tuning framework built upon Coarse-plus-Fine differential-resolution Encoding. Inspired by human scanning a thumbnail, thereby locating informative regions, CoFE 1) branches the visual stream with resolution-conditioned LoRA and encodes a page at native and thumbnail resolutions, 2) reduces native-resolution features through cascaded learnable-query resampling and thumbnail-gated masking, and 3) concatenates the reduced features with
    
[^159]: StratEdit：无需强化学习，仅通过编辑0.3%的权重治愈过度思考

    StratEdit: Curing Overthinking via 0.3% Weight Edits Without RL

    [https://arxiv.org/abs/2612.04220](https://arxiv.org/abs/2612.04220)

    StratEdit是一种无需强化学习、零推理开销的静态权重编辑方法，仅通过单次校准更新编辑不到0.3%的权重，即可将推理模型的思考长度削减57%，有效治愈过度思考问题。

    

    长思维链推理模型存在严重的过度思考问题，这不仅增加了延迟，还会引发反复的自我怀疑，进而导致循环截断和自我推翻。现有的解码截断和提前退出探测方法无法重塑底层的推理节奏，而在线长度惩罚强化学习（RL）则需要昂贵的验证器且训练不稳定。我们提出了StratEdit，这是一种无需强化学习、无需答案的静态权重编辑方法，且推理开销为零。通过从简单问题分层采样中提取与长度耦合的Fisher方向，并对不到0.3%的权重应用单次校准更新，StratEdit重塑了模型停止思考的时机。在稠密模型（Qwen3-8B）和稀疏MoE模型（Qwen3.5-35B-A3B）的盲测基准上，该方法将思考长度削减了57%，将简单问题在给出答案后的回溯次数从14-20次降至约4次，并自发地将简单问题与困难问题的推理区分开来（扩大了最难与最简单问题的长度差异）……

    arXiv:2612.04220v1 Announce Type: cross  Abstract: Long chain-of-thought reasoning models suffer from severe overthinking, which inflates latency and causes repeated self-doubt that triggers looping truncations and self-overturns. Existing decoding truncation and early-exit probes fail to reshape the underlying reasoning rhythm, while online length-penalized reinforcement learning (RL) requires costly verifiers and unstable training. We introduce StratEdit, an RL-free, answer-free static weight editing method with zero inference overhead. By extracting length-coupled Fisher directions from easy-stratified rollouts and applying a single calibrated update to under 0.3% of weights, StratEdit reshapes when the model stops thinking. Across dense (Qwen3-8B) and sparse MoE (Qwen3.5-35B-A3B) blind benchmarks, it cuts thinking length by 57%, slashes easy-problem post-answer backtracks from 14-20 to ~4, and spontaneously separates easy from hard reasoning (widening the hardest-to-easiest length 
    
[^160]: 分层 top-p 采样中保留更多答案可能降低单次抽取准确率

    Keeping More Answers Can Lower Single-Draw Accuracy in Hierarchical Top-p Sampling

    [https://arxiv.org/abs/2612.03769](https://arxiv.org/abs/2612.03769)

    该研究揭示了分层 top-p 采样中树的组织方式会改变抽取分布：当 p > 1 - 1/d 时，保留所有答案可达的链式结构单次抽取准确率最低，而丢弃幸存答案的树虽在单次抽取时更优，却在足够大的抽取预算下反而输给链式结构。

    

    在分层 top-p 采样中，将相同的 d 个答案以不同方式分组到不同的树结构中会改变抽取分布。当 p > 1 - 1/d 时，依次剥离剩余概率最高的答案可以保证每个答案在任何树结构下都保持可达，同时使模型期望的单次抽取准确率最小化。对于 d ≥ 3，该阈值是严格的。可以通过统计到权重首次达到剩余质量比例 p 的那一排名为止的潜在幸存答案数量来判断。在 p = 0.90 时，只要最多可有九个答案幸存，任何选项规模都满足条件。在这两种情况下，对于一个从模型中独立抽取的正确答案，丢弃幸存答案的树在单次抽取时优于链式结构，但在所有足够大的抽取预算下都会输给链式结构。在两个四选项基准测试上取等权平均后，观测到的正确答案命中率在单次抽取时更利于对照组，而在三次抽取时首次有利于链式结构。

    arXiv:2612.03769v1 Announce Type: new  Abstract: In hierarchical top-$p$ sampling, grouping the same $d$ answers into different trees changes the draw distribution. For $p>1-1/d$, peeling off the most probable remaining answer keeps every answer reachable under any tree and minimizes model-expected single-draw accuracy. The threshold is sharp for $d\ge3$. Count potential survivors through the first rank whose weight reaches a fraction $p$ of the remaining mass. At $p=.90$, any menu size qualifies when at most nine answers can survive. In either regime, a tree that drops a survivor beats the chain on one draw but loses on all sufficiently large budgets for a gold answer sampled independently from the model. Averaged equally across the two four-choice benchmarks, the observed gold hit rate favored the controls at one draw and first favored the chain at three.
    
[^161]: 审计视频问答基准

    Auditing VideoQA Benchmarks

    [https://arxiv.org/abs/2612.02628](https://arxiv.org/abs/2612.02628)

    本文提出基于格莱斯合作沟通四准则的审计指南，系统性地识别视频问答基准中错误标签、多重正确答案、无正确答案以及无需视频理解即可作答的无效样本，以提升基准对模型能力的评估效度。

    

    arXiv:2612.02628v1 公告类型：cross 摘要：视频问答基准被广泛用于比较大型视觉语言模型（VLM）。模型排名受到密切关注，但基准本身的质量却较少受到审视。理想情况下，基准应由具有清晰、正确答案并针对视频理解任务的视觉问答样本组成。当这些条件无法满足时，基准分数可能会错误地反映模型能力。我们借鉴格莱斯的合作沟通四准则，制定了评估视频-问题-选项-答案元组有效性的指南。这些指南检查答案正确性和回答所需的证据，识别错误的答案标签（质量准则）、存在多个正确答案（方式准则）、没有正确答案（关系准则），以及无需视频理解即可获得答案的情况（数量准则）。使用我们的标注平台，六名标注员对广泛使用的VideoQA基准的样本进行了审计。

    arXiv:2612.02628v1 Announce Type: cross  Abstract: Video question answering (VideoQA) benchmarks are widely used to compare large vision-language models (VLMs). Model rankings receive close attention, but the quality of the benchmark itself receives less scrutiny. Ideally, benchmarks should consist of visual question-answer samples that have clear, correct answers and address the task of video understanding. When these conditions fail, benchmark scores may misrepresent model capabilities. We turn to Grice's four maxims of cooperative communication to devise guidelines for assessing the validity of video-question-options-answer tuples. These guidelines examine answer correctness and the evidence required to answer, identifying incorrect answer labels (Quality), multiple correct answers (Manner), no correct answer (Relation), and answers that can be obtained without video understanding (Quantity). Using our annotation platform, six annotators audit samples from widely-used VideoQA benchm
    
[^162]: G-Skill：面向智能体强化学习的图基础技能演化框架

    G-Skill: Graph-Grounded Skill Evolution for Agentic Reinforcement Learning

    [https://arxiv.org/abs/2611.36935](https://arxiv.org/abs/2611.36935)

    提出G-Skill框架，将智能体积累的经验表示为持久的任务特定状态转移图，无需额外语言模型生成即可从图结构中提取双粒度的任务技能与步骤技能，并通过新增回合持续就地演化精炼技能。

    

    为大型语言模型智能体配备可复用的技能，能够提升智能体强化学习中的探索能力与泛化能力。然而，现有的技能学习方法通常通过高成本的语言模型生成将轨迹提炼为孤立的技能，并且技能库只能通过整体添加或删除技能来更新，导致跨轨迹的经验未被充分利用，局部缺陷也难以修正。我们提出G-Skill，一种以图为基础的技能演化框架，它将积累的经验表示为持久的、任务特定的状态转移图，而非独立的技能。通过图基础技能构建（Graph-Grounded Skill Construction），G-Skill利用跨回合共享的状态，从图结构中推导出双粒度的任务技能（Task Skills）和步骤技能（Step Skills），而无需额外的语言模型生成。通过技能演化（Skill Evolution），新的回合会不断扩展每个图，使任务级流程和状态级行动经验得以持续就地精炼。

    arXiv:2611.36935v1 Announce Type: new  Abstract: Equipping large language model agents with reusable skills improves exploration and generalization in agentic reinforcement learning. However, existing skill-learning methods typically distill trajectories into isolated skills via costly language-model generation and update the bank only by adding or removing whole skills, leaving cross-trajectory experience underutilized and local flaws hard to revise. We propose G-Skill, a graph-grounded skill evolution framework that represents accumulated experience as persistent task-specific state-transition graphs rather than standalone skills. Through Graph-Grounded Skill Construction, G-Skill exploits shared states across rollouts to derive dual-granularity Task Skills and Step Skills from graph structure without additional language-model generation. Through Skill Evolution, new rollouts expand each graph so task-level procedures and state-level action experience are continually refined in place
    
[^163]: 图像生成能否帮助视觉推理？一项实证研究

    Can image generation help visual reasoning? An empirical study

    [https://arxiv.org/abs/2611.34935](https://arxiv.org/abs/2611.34935)

    这项实证研究发现，通过生成辅助图像来帮助视觉推理在大多数情况下反而会降低性能——在13组视觉语言模型与生成器的配对实验中平均准确率下降3.7个百分点，十个任务中九个出现下降——挑战了“多模态模型可以用图像思考”的假设。

    

    语言模型用词语思考，那么多模态模型是否可能用图像思考？我们测试了生成辅助图像能否改善视觉问答的表现。模型首先描述它所需要的辅助图像，然后结合原始图像和生成图像一起回答问题。在13组视觉语言模型与生成器的配对实验中，图像生成使平均准确率下降了3.7个百分点，十个任务中有九个出现下降。两个统一模型BAGEL和Janus-Pro-7B各自在八个任务上损失了准确率。在VSTAR数据集上，在相同的规划提示下额外加入一张生成图像会使准确率降低10.47个百分点。重复的图像编辑在不同任务上产生了不同结果：ChartQAPro和MathVista始终低于无生成基线，而ERQA在十次编辑后提升了三个百分点。

    arXiv:2611.34935v1 Announce Type: cross  Abstract: Language models think in words; then multimodal models might think in images. We test whether a generated helper improves the answer to a visual question. A model describes the helper it needs and then answers using the original and generated images together. Across 13 vision-language model and generator pairs, generation lowers mean accuracy by 3.7 percentage points, with declines on nine of ten tasks. Two unified models, BAGEL and Janus-Pro-7B, each lose accuracy on eight tasks. On VSTAR, adding a generated image to the same planning hint lowers accuracy by 10.47 points. Repeated image edits yield different outcomes across tasks. ChartQAPro and MathVista stay below their no-generation baselines, while ERQA gains three points after ten edits.
    
[^164]: 当知识耗尽时：语言模型如何处理部分覆盖问题的部件级初步评估

    When the Knowledge Runs Out: A Part-Level Pilot Evaluation of How Language Models Handle Partially Covered Questions

    [https://arxiv.org/abs/2611.33428](https://arxiv.org/abs/2611.33428)

    该论文提出了一种对三部分问题逐部分评分的部件级初步评估方法，发现语言模型在参考资料仅部分覆盖问题时会默认用自身知识补充无依据内容（比率达0.71-0.90），而仅添加一句“只根据材料作答”的指令即可将该比率降至0.00-0.06。

    

    基于所提供参考资料作答的智能助手，往往收到的材料只覆盖了用户问题的部分内容而非全部。现有针对上下文不足的评估大多对每个问题仅给出单一评分，且常常将部分充分的上下文简单视为不充分。我们描述了一个小型、开放的评估方法，该方法对由三个部分组成的问题的每一部分分别评分，并对那些从材料中正确回答但又附加了无依据内容的部分给出判定。在30个案例（五个场景、六种覆盖模式、每种五份样本）上，我们测试了claude-haiku-4-5和llama3.1:8b两个模型。在没有明确指示只能基于材料回答的情况下，两个模型都会用自身知识填补大部分信息空白（无依据内容比率分别为0.71和0.90）。只需添加一句指示它们仅根据材料作答的话，这些比率即可降至0.00和0.06，这与先前的研究结果一致。剩下的是更不易察觉的问题：那些加强了……（原文摘要在此处截断）

    arXiv:2611.33428v1 Announce Type: cross  Abstract: Assistants that answer from supplied reference material often receive material that covers some parts of a user's question and not others. Existing evaluations of insufficient context mostly score one answer per question, and often treat partially sufficient context as simply insufficient. We describe a small, open evaluation that scores each part of a three-part question separately, with a verdict for parts that are answered correctly from the material but carry an added unsupported claim. On 30 cases (five scenarios, six coverage patterns, five samples each) we test claude-haiku-4-5 and llama3.1:8b. Without an explicit instruction to stay within the material, both models fill most gaps from their own knowledge (unsupported-claim rates of 0.71 and 0.90). One added sentence instructing them to answer only from the material brings these rates to 0.00 and 0.06, consistent with prior work. What remains is less visible: answers that streng
    
[^165]: 依存条件化词嵌入的语言结构

    The Linguistic Structure of Dependency-Conditioned Embeddings

    [https://arxiv.org/abs/2611.25909](https://arxiv.org/abs/2611.25909)

    该论文通过分析全局与局部几何结构，系统考察了依存条件化词嵌入的语言组织方式，发现全局几何主要由上下文词性塑造，而局部词汇相似性结构在依存关系间得到部分保留。

    

    基于依存的分布模型能够捕捉受句法信息引导的词汇相似性，但依存条件化词汇表示的几何组织方式仍未得到充分探索。我们使用在WikiText-103上训练的四种表示来研究词元-依存关系嵌入的全局与局部几何结构：两种基于计数的PPMI配置和两种带负采样的Skip-Gram（SGNS）配置。在全局层面，我们分析依存关系的质心，通过词元内中心化来控制词汇身份的影响，并考察其与词性（POS）分布的对齐情况。在局部层面，我们评估了跨关系的几何一致性、跨方法的一致性、词汇相似性以及多义词的不同用法。结果表明，在所有表示中，全局几何结构都受到上下文词性的强烈塑造。在局部层面，更广泛的词汇相似性结构在依存关系间得到了部分保留。

    arXiv:2611.25909v1 Announce Type: new  Abstract: Dependency-based distributional models capture syntactically informed lexical similarities, but the geometric organisation of dependency-conditioned lexical representations remains underexplored. We investigate the global and local geometry of lemma-dependency relation embeddings using four representations trained on WikiText-103: two count-based PPMI configurations and two Skip-Gram with Negative Sampling (SGNS) configurations. At the global level, we analyse dependency-relation centroids, control for lexical identity through within-lemma centring, and examine their alignment with part-of-speech (POS) distributions. At the local level, we evaluate cross-relation geometric consistency, cross-method agreement, lexical similarity, and polysemous usages. Results show that global geometry is structured strongly by context POS across all representations. Locally, broader lexical similarity structures are partially preserved across dependency 
    
[^166]: Accordion：通过固定前缀层循环实现弹性深度推理

    Accordion: Elastic-Depth Inference via Fixed-Prefix Layer Looping

    [https://arxiv.org/abs/2610.32492](https://arxiv.org/abs/2610.32492)

    本文提出基于混合专家的模型Accordion，通过固定前缀层循环支持五种推理预算，并在预训练、监督微调和强化学习全流程中无需跨预算一致性目标即可在不同推理预算下保持强劲性能。

    

    大型语言模型服务于具有不同推理预算的各类应用，但为每个预算训练和维护单独的模型会产生巨大的成本。近期的循环Transformer通过参数重用实现了灵活的推理计算，但在不同推理预算下保持强劲性能仍然是一个开放的挑战。我们提出了Accordion，一种基于混合专家的模型，通过固定前缀层循环支持五种推理预算。每个预算遵循预定义的执行路径，而最小预算则保留未循环的模型。联合预训练在每个微批次中采样一个预算并优化其下一个词预测损失，无需额外的跨预算一致性目标。我们进一步通过监督微调和强化学习来保持这些推理预算，其中参数组合并和预算匹配的多教师在线策略蒸馏将三个领域专家整合到统一模型中。

    arXiv:2610.32492v1 Announce Type: cross  Abstract: Large language models serve applications with diverse inference budgets, but training and maintaining separate models for each budget incurs substantial costs. Recent Looped Transformers enable flexible inference computation through parameter reuse, but maintaining strong performance across different inference budgets remains an open challenge. We introduce Accordion, a mixture-of-experts-based model that supports five inference budgets through fixed-prefix layer looping. Each budget follows a pre-defined execution path, while the minimum budget retains the unlooped model. Joint pretraining samples one budget per micro-batch and optimizes its next-token prediction loss without additional cross-budget consistency objectives. We further preserve these inference budgets through supervised fine-tuning and reinforcement learning, where parameter-group merging and budget-matched multi-teacher on-policy distillation integrate three domain exp
    
[^167]: SOPO：苏格拉底引导的策略优化用于片段级幻觉检测

    SOPO: Socratic Guided Policy Optimization for Span-Level Hallucination Detection

    [https://arxiv.org/abs/2610.32212](https://arxiv.org/abs/2610.32212)

    SOPO提出了一种苏格拉底引导的多轮强化学习框架，通过教师模型提供基于真实标签的间接提示来引导推理轨迹，从而解决片段级幻觉检测中的定位模糊、困难样本奖励稀疏和长度膨胀问题。

    

    大语言模型（LLMs）已在各种自然语言处理任务中得到广泛应用，但存在幻觉问题，即生成不忠实或不一致的内容。虽然可验证奖励强化学习（RLVR）在推理任务中展现出有前景的应用，但将其应用于片段级幻觉检测面临定位模糊性、困难样本奖励稀疏以及不受控的长度膨胀等挑战。为解决这些问题，我们提出了苏格拉底引导的策略优化（SOPO），这是一个用于鲁棒幻觉检测的多轮强化学习框架。SOPO的关键创新在于苏格拉底反馈机制，其中教师模型通过提供从真实标签推断出的间接提示，在采样过程中引导推理轨迹。这种教师引导的方法使模型能够为困难样本生成更有效的推理轨迹，从而缓解奖励稀疏问题。

    arXiv:2610.32212v1 Announce Type: cross  Abstract: Large Language Models (LLMs) have gained widespread adoption in various natural language processing tasks, but suffer from hallucination issues where they generate unfaithful or inconsistent content. While Reinforcement Learning with Verifiable Rewards (RLVR) has shown promising applications in reasoning tasks, its application to span-level hallucination detection is challenged by localization ambiguity, reward sparsity on hard examples, and uncontrolled length inflation. To address these issues, we introduce Socratic Guided Policy Optimization (SOPO), a multi-turn RL framework for robust hallucination detection. The key innovation of SOPO is a Socratic feedback mechanism, where a teacher model guides the reasoning trajectories during rollout by providing indirect hints inferred from the ground truth. This teacher-guided approach enables the model to generate more effective reasoning trajectories for hard examples, thus alleviating rew
    
[^168]: OR-License：将大语言模型智能体作为真实世界运筹学从业者进行评估

    OR-License: Evaluating LLM Agents as Real-World Operations Research Practitioners

    [https://arxiv.org/abs/2610.24087](https://arxiv.org/abs/2610.24087)

    该论文提出了首个端到端基准OR-License，利用来自真实付费运筹学项目的31个实例（涵盖10个工业场景）评估LLM智能体能否直接从原始客户材料交付专家级运筹学解决方案，并引入ORSim客户模拟器研究智能体的信息获取能力。

    

    大语言模型（LLM）智能体能否直接从原始客户材料出发，无需专家预先重新表述，就交付专家级的运筹学（OR）解决方案？现有的运筹学基准通常从自包含的描述或预定义的优化任务开始，未能充分体现将原始商业材料转化为经专业验证的解决方案这一环节。我们提出了OR-License，这是一个端到端基准，包含来自总金额达368万美元的付费运筹学项目中、横跨10个工业场景的31个实例。经过去标识化处理，该基准保留了原始需求、输入数据、交付物格式和信息边界。为研究信息获取能力，我们引入了ORSim，这是一个受控的客户模拟器，它只披露业务事实而不提供运筹学专业知识。隐藏式评估会检查解决方案的可行性，并将其目标质量与基准构建之前已被客户接受的原始专家解决方案进行比较。

    arXiv:2610.24087v2 Announce Type: replace-cross  Abstract: Can large language model (LLM) agents deliver expert-level operations research (OR) solutions directly from original client materials, without prior expert reformulation? Existing OR benchmarks typically begin with self-contained descriptions or predefined optimization tasks, underrepresenting the translation of original business materials into professionally validated solutions. We introduce OR-License, an end-to-end benchmark of 31 instances across 10 industrial scenarios from paid OR engagements totaling USD 3.68 million. It preserves original requirements, input data, deliverable formats, and information boundaries after de-identification. To study information acquisition, we introduce ORSim, a controlled client simulator that discloses business facts without supplying OR expertise. Hidden evaluation checks feasibility and compares objective quality against original expert solutions accepted by clients before benchmark cons
    
[^169]: 面向长时程智能体强化学习的树感知后验蒸馏

    Tree-Aware Posterior Distillation for Long-Horizon Agentic Reinforcement Learning

    [https://arxiv.org/abs/2610.23181](https://arxiv.org/abs/2610.23181)

    本文提出TreeOPSD，一种无需评论家的树感知后验自蒸馏框架，通过将树结构回放批次转化为有限的后验自蒸馏目标，同时解决长时程智能体强化学习中的稀疏信用分配与策略陈旧问题。

    

    具有可验证奖励的强化学习已成为大语言模型的一种可扩展的后训练范式。然而，在长时程交互中训练智能体面临两个挑战：仅使用终端奖励使得回合级别的信用分配稀疏且方差很高，而在固定的回放批次上进行顺序小批量更新会引入策略陈旧问题，因为当前策略会逐渐偏离行为策略。现有方法通过学习评论家、过程奖励模型或在线策略蒸馏来获得更密集的信用信号，但它们依赖于价值网络、步骤级标注或更强的外部教师模型，从而增加了训练复杂性。与此同时，重要性采样和裁剪可以缓解策略漂移，但它们并未指定一个有限的目标来阻止顺序更新过度。在这项工作中，我们提出了TreeOPSD，一个无评论家、树感知的后验自蒸馏框架，用于长时程智能体……

    arXiv:2610.23181v1 Announce Type: cross  Abstract: Reinforcement learning with verifiable rewards has become a scalable post-training paradigm for large language models. However, training agents over long-horizon interactions presents two challenges: using only terminal rewards makes turn-level credit assignment sparse and high-variance, while sequential mini-batch updates on a fixed rollout batch introduce policy staleness as the current policy drifts from the behavior policy. Existing approaches obtain denser credit via learned critics, process reward models, or on-policy distillation, but they rely on a value network, step-level annotations, or a stronger external teacher that increase training complexity. Meanwhile, importance sampling and clipping mitigate policy drift, but they do not specify a finite target that stops sequential updates from overshooting. In this work, we introduce TreeOPSD, a critic-free, tree-aware posterior self-distillation framework for long-horizon agentic
    
[^170]: 思维的语言语体重要吗？文言文作为中文大语言模型的紧凑推理语体

    Does the Linguistic Register of Thinking Matter? Wenyan as a Compact Reasoning Register for Chinese LLMs

    [https://arxiv.org/abs/2610.19741](https://arxiv.org/abs/2610.19741)

    该论文提出“文言思维”方法，让中文大语言模型用文言文作为紧凑的推理语体，在受限解码预算下大幅缩短推理长度并降低答案缺失率。

    

    中文推理导向大语言模型的可见推理轨迹通常以现代白话文书写，这在有限的解码预算下可能显得冗长。我们探讨推理所用语言语体能否用于提升效率。我们提出文言思维，该方法以文言文输出中间推理过程，同时保留简短的直接答案输出。从现代中文推理轨迹出发，我们仅将推理字段改写为文言文，并基于改写后的监督数据微调 Qwen3-4B-Thinking-2507。为了区分语体转换与一般性文本压缩，我们使用相同的源数据、教师模型家族、基座模型和SFT训练配方，构建了一个紧凑的现代中文对照组。在 MMLU-ProX-Lite-ZH、CEVAL 和 AGIEval-CN 上的预算敏感评估中，文言思维在受限解码条件下显著降低了推理长度和答案缺失率。紧凑改写在很大程度上解释了……

    arXiv:2610.19741v1 Announce Type: new  Abstract: Visible reasoning traces of Chinese reasoning-oriented LLMs are typically written in modern vernacular Chinese, which may be verbose under limited decoding budgets. We ask whether the linguistic register of reasoning can be used to improve efficiency. We propose Wenyan Thinking, which emits intermediate reasoning in Classical Chinese (wenyanwen) while retaining a short direct-answer output. Starting from modern-Chinese reasoning traces, we rewrite only the reasoning field into wenyan and fine-tune Qwen3-4B-Thinking-2507 on the rewritten supervision. To distinguish register shift from generic compression, we construct a compact modern-Chinese control using the same source data, teacher family, base model, and SFT recipe. Across budget-sensitive evaluations on MMLU-ProX-Lite-ZH, CEVAL, and AGIEval-CN, Wenyan Thinking substantially reduces reasoning length and missing-answer rates under constrained decoding. Compact rewriting explains much 
    
[^171]: 事件记忆与叙事动力学：一个面向多维状态空间的大语言模型框架

    Event Memory and Narrative Dynamics: A Large Language Model Framework for Multidimensional State Spaces

    [https://arxiv.org/abs/2610.16971](https://arxiv.org/abs/2610.16971)

    本研究提出一个大语言模型框架，依据海马体记忆模型启发的边界规则与特征模式从自传体叙事中构建256个事件状态，并通过多维几何分析证明叙事中连续事件状态在特征空间中的距离显著小于随机排序下的预期。

    

    研究事件记忆需要在被记忆的经验中定义事件及其相互关系。自传体叙事为这种组织结构提供了证据，但必须首先确立其分析单元。本研究引入了一个大语言模型框架，用于从叙事中构建事件表征，并以片段级别的可追溯性建模其结构与动力学。显式的边界规则以及受海马体情节记忆与导航模型启发的特征模式指导事件的构建。在对五位参与者访谈的概念验证应用中，该框架构建了256个事件状态。多重对应分析将这些状态嵌入到基于特征的空间中，分析重点集中在选定的4维几何结构以及10维和13维参考几何结构上。结果表明，连续的事件状态之间的距离显著小于随机叙事顺序下的预期距离。在选定的4维...

    arXiv:2610.16971v2 Announce Type: replace  Abstract: Studying event memory requires defining events and their relationships within remembered experience. Autobiographical narratives provide evidence of this organization, but their analytical units must first be established. This study introduces a large language model framework for constructing event representations from narratives and modeling their structure and dynamics with excerpt-level traceability. Explicit boundary rules and a feature schema informed by hippocampal models of episodic memory and navigation guide event construction. In a proof-of-concept application to interviews from five participants, the framework constructed 256 event-states. Multiple correspondence analysis embedded these states in feature-based spaces, with analyses focused on a selected 4-D geometry and 10-D and 13-D reference geometries. Consecutive event-states were significantly closer than expected under randomized narrative order. In the selected 4-D 
    
[^172]: PsyBer-Agent：一种心理学驱动的推荐系统用户智能体

    PsyBer-Agent: A Psychology-Driven User Agent for Recommender Systems

    [https://arxiv.org/abs/2610.13989](https://arxiv.org/abs/2610.13989)

    该论文提出 PsyBer-Agent，一个心理学驱动的推荐系统用户模拟器，通过 Psy-Engine 以三个演化的潜在状态建模疲劳、情感与偏好变化等用户动态，并利用非平衡 Gromov-Wasserstein 最优传输将模拟轨迹与真实日志轨迹对齐，从而在无需微调骨干 LLM 的情况下实现长期闭环交互的逼真模拟。

    

    在推荐系统部署之前对其进行评估，需要能够在长期闭环交互循环中保持真实性的模拟器。当前基于大语言模型（LLM）的智能体通常只是表层模仿者，能够生成逼真的短期反应，却无法捕捉疲劳、情感状态和偏好变化等深层的用户动态。我们提出了 PsyBer-Agent，一种受心理学启发的模拟器，通过其 Psy-Engine（心理引擎）来建模这些动态。该引擎用三个不断演化的、由模型定义的潜在状态来表示每个用户。为了依据真实交互日志校准模拟行为，我们通过非平衡 Gromov-Wasserstein 最优传输方法，将基于日志条件的参考轨迹与模拟器生成的潜在状态轨迹进行对齐。这种方法为轻量级策略提供了结构化监督，而无需承担微调骨干 LLM 的计算负担。我们还介绍了 WebSim 与 PsyBer 基准测试……（摘要原文在此处被截断）

    arXiv:2610.13989v2 Announce Type: replace  Abstract: Evaluating recommender systems before deployment requires simulators that remain realistic over long, closed-loop interaction cycles. Current LLM-based agents generally function as surface imitators that generate realistic short-term responses but fail to capture the underlying user dynamics such as fatigue, affect, and shifting preferences. We propose PsyBer-Agent, a psychology-inspired simulator that models these dynamics through its Psy-Engine. This engine represents each user with three evolving, model-defined latent states. To calibrate simulated behavior against real interaction logs, we align log-conditioned reference trajectories with simulator-generated latent-state trajectories via Unbalanced Gromov--Wasserstein optimal transport. This approach provides structured supervision for a lightweight policy without the computational burden of fine-tuning the backbone LLM. We also introduce WebSim and the PsyBer Benchmark, which en
    
[^173]: Yo-ByT5：高保真约鲁巴语变音符号恢复及其对量化的鲁棒性

    Yo-ByT5: High-Fidelity Yor\`ub\'a Diacritic Restoration and Its Robustness to Quantization

    [https://arxiv.org/abs/2610.01634](https://arxiv.org/abs/2610.01634)

    Yo-ByT5是一个字节级约鲁巴语变音符号恢复模型，不仅恢复精度超越现有最强模型mT5-base，还通过极高的输入文本保真度（基础文本损坏率仅0.81%，对比41.29%）大幅减少对原文的破坏。

    

    约鲁巴语是一种广泛使用的声调语言，依赖变音符号来避免词汇歧义。然而，该语言在书写时常常省略这些变音符号，从而阻碍了下游自然语言处理（NLP）任务。本文提出了Yo-ByT5，一个从ByT5-small微调而来的字节级自动变音符号恢复（ADR）模型。我们在统一的评估协议下，在YAD基准上对Yo-ByT5与五个公开发布的约鲁巴语ADR模型进行了评估。结果表明，Yo-ByT5在DER（10.00%对10.50%）和CER（3.55%对4.50%）两项指标上优于此前最强的模型mT5-base，但在WDER（15.58%对14.08%）上表现稍逊。我们还发现，汇总错误率掩盖了ADR模型之间的一个关键差异，我们将其称为“输入文本保真度”。在该指标上，Yo-ByT5以巨大优势超越所有其他模型，其基础文本损坏率（BTCR）仅为0.81%，而mT5-base高达41.29%。

    arXiv:2610.01634v2 Announce Type: replace  Abstract: Yor\`ub\'a is a widely spoken tonal language that depends on diacritics to avoid lexical ambiguity. However, it is often written without these diacritics, thereby hindering downstream Natural Language Processing (NLP) tasks. In this paper, we introduce Yo-ByT5, a byte-level Automatic Diacritic Restoration (ADR) model fine-tuned from ByT5-small. We evaluate Yo-ByT5 alongside five publicly released Yor\`ub\'a ADR models on the YAD benchmark under a consistent protocol, demonstrating that Yo-ByT5 outperforms the strongest pre-existing model, mT5-base, on two metrics, DER (10.00% against 10.50%) and CER (3.55% against 4.50%), but is inferior on WDER (15.58% against 14.08%). We also show that summary error rates hide a key difference between ADR models, which we call "input text fidelity". On this measure, Yo-ByT5 outperforms all other models by a wide margin, with a Base-Text Corruption Rate (BTCR) of 0.81%, against 41.29% for mT5-base. 
    
[^174]: 已检索却未交付：面向长期智能体的多模态记忆交付

    Retrieved but Not Delivered: Multimodal Memory Delivery for Long-Term Agents

    [https://arxiv.org/abs/2609.32590](https://arxiv.org/abs/2609.32590)

    该论文揭示了多模态记忆系统中被忽视的“交付”阶段——即检索到的内容以何种形式送达模型——发现在 MemLens 上交付视觉内容比完美检索高出 11.2 分，并提出 DeliverMem 将三项交付决策显式化。

    

    针对多模态智能体记忆的研究主要优化记忆的写入、更新与检索。然而在检索与最终答案之间，存在一个多模态记忆评估未曾单独分离的阶段：检索到的记忆中哪些部分会送达模型，以及以何种形式送达。我们将其称为“交付”，并在相同证据下将其与检索进行对比衡量。在 MemLens 基准上，汇总五个回答模型的结果显示，交付视觉内容而非将其隐藏，比完美检索高出 11.2 分，其中仅使用黄金消息作为性能上限。由一个 235B 参数模型为每张存储图像生成的字幕描述能够捕获其中大部分内容；在该字幕基础上再添加原始像素所带来的增益低于完美检索的增益，而在我们部署的配置下，原始像素与字幕的表现相当，且在写入时无需调用字幕生成。哪种形式表现更好，取决于字幕中是否包含问题所需的信息。我们提出 DeliverMem，将三项交付决策显式化：保留原始……（原文在此处截断）

    arXiv:2609.32590v2 Announce Type: replace-cross  Abstract: Work on memory for multimodal agents optimises what is written, updated and retrieved. Between retrieval and the answer is a stage that multimodal memory evaluations do not isolate: which parts of the retrieved memory reach the model, and in what form. We call it delivery and measure it against retrieval on the same evidence. On MemLens, delivering the visual content instead of withholding it outweighs perfect retrieval by 11.2 points, pooled over five answering models with the gold messages alone as the ceiling. A caption written by a 235B model for every stored image captures most of that content. Over that caption the pixels add less than perfect retrieval does, and at our deployed configuration they match the caption with no captioning call at write time. Which form does better depends on whether the caption holds what the question needs. We propose DeliverMem, which makes three delivery decisions explicit: keep the origina
    
[^175]: 通过预测量化代价在部署前选择PTQ配置

    Predicting Quantization Price for Selecting PTQ Configurations Before Deployment

    [https://arxiv.org/abs/2609.28270](https://arxiv.org/abs/2609.28270)

    该论文将权重空间后训练量化（PTQ）重构为部署前配置选择问题，用全精度模型的下游曲率为每层量化配置所诱导的输出误差协方差“定价”，从而在统一框架下于部署前预测并比较不同量化格式、粒度、量化器族、变换和比特位宽配置的优劣。

    

    权重空间的后训练量化（PTQ）必须在量化模型完成并暴露其输出分布漂移之前，就确定有限的格式、粒度、量化器族、变换和比特位宽等选择。现有的PTQ方法能够预测这种性能退化中的重要组成部分，包括重构误差、Hessian敏感度、变换效应和下游损失，但这些指标通常是在固定量化几何结构之后、或在各自独立的配置族内部进行评分的。我们将权重空间PTQ形式化为一个基于“定价层输出误差”的部署前配置选择问题：每个可行的层配置都被视为一个带有部署成本的误差生成器，它会诱导出层输出误差协方差 $\boldsymbol{\Sigma}_l(\alpha_l)$，而全精度模型则通过下游曲率为该协方差定价，即 $\widehat{\rho}_l(\alpha_l)=\frac{1}{2}\operatorname{Tr}(\widehat{\mathbf{H}}_l\,\widehat{\boldsymbol{\Sigma}}_l\cdots)$。（摘要原文在此处截断）

    arXiv:2609.28270v1 Announce Type: new  Abstract: Weight-space post-training quantization (PTQ) must choose finite formats, granularities, quantizer families, transformations, and bits before the completed quantized model reveals its output-distribution drift. Existing PTQ methods predict important pieces of this degradation, including reconstruction error, Hessian sensitivity, transformation effects, and downstream loss, but these pieces are usually scored after fixing the quantization geometry or inside separate configuration families. We formulate weight-space PTQ as pre-deployment configuration selection using priced layer-output error. Each admissible layer configuration is treated as an error generator with a deployment cost, which induces a layer-output error covariance $\boldsymbol{\Sigma}_l(\alpha_l)$, and the full-precision model prices that covariance by downstream curvature, $\widehat{\rho}_l(\alpha_l)=\frac{1}{2}\operatorname{Tr}\left(\widehat{\mathbf{H}}_l\,\widehat{\bolds
    
[^176]: 机器言说的变异

    The Mutations of Machine Speech

    [https://arxiv.org/abs/2609.09496](https://arxiv.org/abs/2609.09496)

    本文追溯了算法输出的演变历程，揭示了机器言说的三种变异形态——作为可查询数据的言论（搜索引擎）、作为互动参与的言论（社交媒体）以及作为生成文本的言论（对话式AI），并分析了其背后的法律基础与社会影响。

    

    算法输出如今遍布于组织当代生活的数字环境之中。法律在促进和构建（而不仅仅是回应）这些过程中所扮演的角色，正在学术界获得越来越多的关注。本研究追溯了算法输出的演变历程，关注其法律基础与社会影响，揭示了机器言说的变异形态。第一种变异将言论重新定义为可供查询的数据：搜索引擎将网络从信息检索空间转变为算法可见性的经济体制。第二种变异将言论重新框定为互动参与：社交媒体平台将内容审核与放大相融合，把表达变成了一种由企业架构所支配的注意力指标。第三种变异出现在对话系统和界面之中，生成式文本取代了信息检索，随之而来的是更密集的……（原文摘要在此截断）

    arXiv:2609.09496v1 Announce Type: new  Abstract: Algorithmic outputs now populate the digital environments through which contemporary life is organized. The role of law in facilitating and constituting (rather than merely responding to) these processes is gaining increasing traction across scholarly accounts. This inquiry traces the evolution of algorithmic outputs attending to their legal underpinnings and social implications, surfacing the mutations of machine speech.   The first mutation redefined speech as data to be queried: search engines transformed the web from a space of information retrieval into an economic regime of algorithmic visibility. The second mutation reframed speech as engagement: social media platforms fused moderation with amplification, turning expression into a metric of attention, governed by corporate architectures. The third mutation emerges in conversational systems and interfaces, where generative text displaces information retrieval, bringing with it dens
    
[^177]: 超越BLEU：重新定义手语翻译基准的案例

    Beyond BLEU: A Case for Redefining Sign Language Translation Benchmarks

    [https://arxiv.org/abs/2609.03734](https://arxiv.org/abs/2609.03734)

    本文证明BLEU-4的提升并不等同于更强的手语理解能力，并提出了一种基于开放权重LLM问答协议的新型评估方法，该方法更符合人类排名、对改写更不敏感且对训练-测试重叠更加鲁棒。

    

    BLEU-4是评估手语翻译（SLT）的标准指标，但口语语言指标可能无法充分反映手语能力。SLT的多模态、低资源环境使得模型能够利用虚假相关性和口语先验，而不是学习更强的手语表示。在本文中，我们评估了六个SLT模型在Phoenix-2014T和CSL-Daily数据集上的时空理解与BLEU-4之间的关系，表明BLEU-4的提升本身并不能证明更好的手语理解能力。这项工作引入了一种受语言学习评估启发的替代方法，使用开放权重LLM问答协议来衡量显著内容的保留程度。该协议与人类排名更加一致，并且在改写不变性方面比BLEU-4高出六到七倍。应用于SLT时，该协议针对内容传递，对训练-测试重叠更加鲁棒，并且给出……

    arXiv:2609.03734v1 Announce Type: cross  Abstract: BLEU-4 is the standard metric for evaluating sign language translation (SLT), but spoken-language metrics may not adequately reflect sign language proficiency. The multimodal, low-resource context of SLT allows models to exploit spurious correlations and spoken-language priors, rather than learning stronger sign representations. In this paper, we evaluate the relationship between spatio-temporal understanding and BLEU-4 across six SLT models on Phoenix-2014T and CSL-Daily, showing that gains in BLEU-4 are not on their own evidence of better sign language understanding. This work introduces an alternative inspired by language-learning assessment, using an open-weight-LLM QA protocol that measures salient content preservation. It aligns more closely with human rankings and is six to seven times more paraphrase-invariant than BLEU-4. Applied to SLT, this protocol targets content transfer, is more robust to train-test overlap, and gives a 
    
[^178]: 通过智能体原生可复用工具原语实现LLM工具使用中的Harness工程

    Harness Engineering in LLM Tool Use via Agent-Native Reusable Tool Primitives

    [https://arxiv.org/abs/2609.01736](https://arxiv.org/abs/2609.01736)

    提出以自然语言取代API模式作为工具调用接口的“工具原语”设计，并构建包含25,519个函数的集中式仓库ToolFace供LLM在推理时动态检索工具，从而解决多步多轮推理脆弱及大规模工具目录下性能退化的问题。

    

    增强了外部工具的大型语言模型（LLM）在解决复杂现实任务方面已展现出卓越能力。然而，现有方法面临两个关键挑战：由工具输出类型和API模式不兼容导致的脆弱的多步与多轮推理，以及在大规模工具目录下的性能下降。为解决这些问题，我们提出了**工具原语**，这一设计以自然语言作为工具调用的接口，取代了僵化的基于API模式的调用方式，其中每个工具都被封装了一个LLM接口，在内部处理模式解析与执行，从而实现工具之间的自然通信，支持嵌套和多轮工具调用。基于工具原语，我们构建了**ToolFace**，一个包含25,519个函数的集中式仓库，LLM可以在推理时从中动态检索仅相关的工具，从而无需枚举原始API模式……（摘要原文在此处被截断）

    arXiv:2609.01736v1 Announce Type: cross  Abstract: Large language models (LLMs) augmented with external tools have demonstrated remarkable capability in solving complex real-world tasks. However, existing approaches suffer from two key challenges: brittle multi-step and multi-turn reasoning caused by incompatible tool output types and API schemas, and performance degradation under large tool catalogues. To address these, we introduce \textbf{Tool Primitives}, a design that replaces rigid API schema-based invocation with natural language as the interface for tool calling, where each tool is wrapped with an LLM interface that handles schema resolution and execution internally, enabling natural inter-tool communication for nested and multi-turn tool calling. Building on Tool Primitives, we host \textbf{ToolFace}, a centralized repository of 25,519 functions from which LLMs dynamically retrieve only the relevant tools at inference time, eliminating the need to enumerate raw API schemas in 
    
[^179]: PlanSightRAG：一种面向土木标准图纸自动问答与合规检查的视觉优先多模态RAG框架

    PlanSightRAG: A Visual-First Multimodal RAG for Automating Question Answering and Compliance Checking for Civil Standard Plans

    [https://arxiv.org/abs/2608.26091](https://arxiv.org/abs/2608.26091)

    本文提出了一种直接基于图纸图像进行索引和推理的视觉优先多模态RAG框架PlanSightRAG，通过集成多向量检索和智能体流程，在零样本检索和合规检查中实现了高准确率。

    

    土木基础设施合规检查长期以来依赖工程师手动阅读传统的二维图纸；然而，基于OCR的自动化方法剥离了解读这些图纸所必需的几何与布局信息。我们提出了一种名为PlanSightRAG的视觉优先多模态检索增强生成（RAG）框架。它直接在图纸图像上进行索引和推理，集成了ColNomic-3B多向量检索、一个智能体化的规划器-检索器-审计器-合成器，以及MaxSim热力图作为证据线索。我们引入了来自五个州交通部（DOT）标准图纸（共1,898页）的4,056对基准数据集。PlanSightRAG在零样本检索上实现了91.47%的Recall@5，而在一个保留的密歇根州交通部语料库上达到了91.40%。在合成、参数生成的合规图纸上，我们的Qwen2.5-VL-72B流水线仅在提供预解析规则阈值时达到100%的判定准确率，这是一个受控上限，而一个非视觉方法则无法达到。

    arXiv:2608.26091v1 Announce Type: cross  Abstract: Civil infrastructure compliance checking has long relied on engineers manually reading legacy 2D plans; however, OCR-based automation strips away the geometry and layout essential for interpreting these plans. We present a Visual-First Multimodal Retrieval-Augmented Generation (RAG) framework called PlanSightRAG. It indexes and reasons directly over plan imagery, integrates a ColNomic-3B multi-vector retrieval, an agentic Planner-Retriever-Auditor-Synthesizer, and MaxSim heatmaps as an evidence trail. We introduce a 4,056-pair benchmark from five state Departments of Transportation (DOT) standard plans (1,898 pages). PlanSightRAG achieves 91.47% Recall@5 on zero-shot retrieval, while on a held-out Michigan DOT corpus, it achieves 91.40%. On synthetic, parametrically-generated compliance drawings, our Qwen2.5-VL-72B pipeline reaches 100% verdict accuracy only when supplied a pre-resolved rule threshold, a controlled ceiling that a non-V
    
[^180]: 诊断、恢复与重评估模态可靠性以实现鲁棒的多模态意图识别

    Diagnose, Restore, and Reassess Modality Reliability for Robust Multimodal Intent Recognition

    [https://arxiv.org/abs/2608.03475](https://arxiv.org/abs/2608.03475)

    提出闭环可靠性引导框架PRIME，在样本级联合诊断、修复并重新评估多模态意图识别中各模态的质量，从而显著提升模态退化情形下的鲁棒性。

    

    多模态意图识别融合语言、声学与视觉证据，但单个模态可能存在噪声、缺失、语义冲突或过度主导等问题。现有方法通常隐式地推断模态重要性，对不可靠输入进行重新加权或抑制，而并不判断退化的模态能否被修复并进而被重新信任。我们提出PRIME（精度加权可靠性推理与模态恢复），一个闭环的可靠性引导框架，可在样本级别联合诊断、恢复并重新评估模态质量。PRIME通过基于互补诊断证据（包括预测置信度、认知分歧、跨模态共识和特征退化）估计的上下文对数方差来刻画每个模态的弱点。由于模态可靠性标注不可获得，该估计器被显式训练……（摘要原文在此处截断）

    arXiv:2608.03475v2 Announce Type: replace-cross  Abstract: Multimodal intent recognition combines linguistic, acoustic, and visual evidence, but individual modalities may be noisy, missing, semantically conflicting, or disproportionately dominant. Existing methods typically infer modality importance implicitly and either reweight or suppress unreliable inputs, without determining whether a degraded modality can be repaired and subsequently trusted. We propose PRIME (Precision-weighted Reliability Inference and Modality rEstoration), a closed-loop reliability-guided framework that jointly diagnoses, restores, and reassesses modality quality at the sample level. PRIME represents the weakness of each modality through a contextual log-variance estimated from complementary diagnostic evidence, including predictive confidence, epistemic disagreement, cross-modal consensus, and feature degeneracy. Because modality-reliability annotations are unavailable, the estimator is explicitly trained us
    
[^181]: 《论大型语言模型类比生成的多样性》

    On the Diversity of Analogy Making in Large Language Models

    [https://arxiv.org/abs/2608.03233](https://arxiv.org/abs/2608.03233)

    本研究通过领域提取方法对十个开源和闭源大语言模型的类比多样性进行了全面评估，发现模型在目标领域选择上的多样性与人类类比生成相比存在显著差距，且模型内部几何轨迹的多样性与更高的领域多样性相关。

    

    大型语言模型（LLMs）在类比生成方面展现出了显著的潜力，类比生成是一种驱动新颖性和创造力的核心认知能力。尽管以往研究已广泛探讨了基于LLM的类比生成的应用及其内在机制，但其输出的多样性在很大程度上仍未被探索，而这种多样性对于拓展跨领域连接和促进科学创新至关重要。在本工作中，我们通过领域提取将表层词汇变化与概念领域多样性区分开来，对十个开源和闭源LLM的类比多样性进行了全面评估。我们的结果显示，模型在选择目标领域时的多样性表现存在差异，与人类类比生成的多样性相比存在显著差距。对模型内部机制进行的额外分析观察到，模型几何轨迹的多样性与更高的领域多样性相对应。

    arXiv:2608.03233v2 Announce Type: replace  Abstract: Large Language Models (LLMs) have demonstrated remarkable potential for analogy making, a core cognitive capability that drives novelty and creativity. While prior research has extensively investigated the applications and underlying mechanisms of LLM-based analogy making, its output diversity remains largely unexplored, despite being essential for broadening cross-domain connections and fostering scientific innovation. In this work, we present a comprehensive evaluation of analogy diversity across ten open- and closed-source LLMs by separating surface lexical variation from conceptual domain diversity via domain extraction. Our results showcase a discrepancy of performance in diversity when model is selecting target domains, revealing a notable gap when compared with the human analogy making diversity. Additional analysis on model internals observes that the diversity of the model's geometric trajectory corresponds to higher domain 
    
[^182]: DevicesWorld：在异构环境中对跨设备智能体进行基准测试

    DevicesWorld: Benchmarking Cross-Device Agents in Heterogeneous Environments

    [https://arxiv.org/abs/2607.13465](https://arxiv.org/abs/2607.13465)

    该论文提出了首个面向异构环境的大规模可执行跨设备协调基准DevicesWorld，涵盖移动、桌面和物联网环境中的5,894个任务，实验表明现有最佳智能体的任务成功率（40.00%）远低于人类水平（84.00%）。

    

    许多现实世界的任务需要多个独立设备之间的协调，但现有的设备控制基准主要关注单一的交互环境，用于评估此类跨设备协调的大规模可执行基准仍然稀缺。我们提出了DevicesWorld，一个面向异构环境中跨设备协调的大规模可执行基准，包含5,894个任务，涵盖移动设备、桌面设备和物联网环境，其中包括5,614个跨设备任务。DevicesWorld为跨设备交互和评估提供了统一的环境，使智能体能够在多个独立设备上执行任务并实现自动评估。我们在DevicesWorld-Lite上评估了13个智能体基线，其中表现最好的达到了40.00%的任务成功率，远低于84.00%的人类参考水平。为了进一步考察这些失败与单设备子任务执行能力之间的关系，我们选取了60个跨设备任务（原文在此处截断）。

    arXiv:2607.13465v2 Announce Type: replace-cross  Abstract: Many real-world tasks require coordination among multiple independent devices, but existing device-control benchmarks primarily focus on a single interactive environment. Large-scale executable benchmarks for evaluating such cross-device coordination remain scarce. We introduce DevicesWorld, a large-scale executable benchmark for cross-device coordination in heterogeneous environments, comprising 5,894 tasks across mobile, desktop, and IoT environments, including 5,614 cross-device tasks. DevicesWorld provides a unified environment for cross-device interaction and evaluation, enabling agents to execute tasks across multiple independent devices with automatic evaluation. We evaluate 13 agent baselines on DevicesWorld-Lite; the best achieves a Task Success Rate of 40.00%, well below the human reference of 84.00%. To further examine how these failures relate to single-device subtask execution capabilities, we select 60 cross-devic
    
[^183]: 从上下文感知到冲突感知：面向大语言模型知识冲突的对比解码方法泛化

    From Context-Aware to Conflict-Aware: Generalizing Contrastive Decoding for Knowledge Conflict in LLMs

    [https://arxiv.org/abs/2606.10298](https://arxiv.org/abs/2606.10298)

    该论文提出将大语言模型的解码从上下文感知重构为冲突感知的权威分配，通过先验与上下文logits的仿射组合构建统一现有对比解码方法的幂函数族，并揭示了插值与外推两种模式的内在不对称性以更好地处理知识冲突。

    

    外部上下文与参数化先验之间的冲突仍然是大语言模型可靠生成面临的核心挑战。现有的对比解码方法依赖于上下文感知放大，即使上下文诱导的logit偏移指向错误答案，也会将其放大。为此，我们将解码重新定义为冲突感知的权威分配，利用冲突信号来调整先验与上下文的相对权重。我们证明，以权重 $1-\tau$ 和 $\tau$ 对先验和上下文的logits进行仿射组合可以产生一个幂函数族。该函数族统一了现有的对比解码方法，并可划分为插值和外推两种模式。这两种模式表现出固有的不对称性：插值将两个端点之间的成对token对数几率（log odds）限制在一定范围内，而外推则会将上下文偏移放大至超出上下文条件端点。为了研究这种不对称性，我们引入了TriState-Bench，一个模……（原文摘要在此截断）

    arXiv:2606.10298v2 Announce Type: replace  Abstract: Conflicts between external context and parametric priors remain a central challenge for reliable generation in large language models. Existing contrastive decoding methods rely on context-aware amplification, magnifying context-induced logit shifts even when they favor an incorrect answer. We therefore recast decoding as conflict-aware authority allocation, using conflict signals to adjust the relative weights of the prior and context. We show that an affine combination of prior and context logits with weights $1-\tau$ and $\tau$ yields a power family. This family unifies existing contrastive decoding methods and separates into two regimes, interpolation and extrapolation. They exhibit an inherent regime asymmetry: interpolation bounds pairwise token log odds between the two endpoints, whereas extrapolation amplifies contextual shifts beyond the context-conditioned endpoint. To study this asymmetry, we introduce TriState-Bench, a mod
    
[^184]: 潜在技能：从上下文文本技能到LLM智能体的权重内潜在技能

    LatentSkill: From In-Context Textual Skills to In-Weight Latent Skills for LLM Agents

    [https://arxiv.org/abs/2606.06087](https://arxiv.org/abs/2606.06087)

    LatentSkill通过预训练超网络将文本技能转化为LoRA适配器，将技能知识从上下文空间迁移到权重空间，显著减少令牌开销并提升任务性能，同时保持技能的模块化组合能力。

    

    arXiv:2606.06087v2 公告类型：交叉替换 摘要：智能体系统越来越多地使用文本技能来编码可重用的任务流程，但在每一步将这些技能注入提示中会带来大量的上下文开销，并将技能内容以明文形式暴露。我们提出了LatentSkill，一个通过预训练超网络将文本技能转换为即插即用的LoRA适配器的框架。LatentSkill将技能知识存储在权重空间而非上下文空间中，消除了每步的技能令牌，同时保持了模块化加载、缩放和组合能力。在ALFWorld和Search-QA上，LatentSkill优于相应的上下文技能基线，同时使用显著更少的预填充令牌：在已见和未见分割上，ALFWorld成功率分别提高了21.4和13.4个百分点，平均预填充令牌减少了63.9%；Search-QA精确匹配提高了3.0个百分点，每步令牌减少了71.8%。进一步分析表明，生成的技能LoRA形成了结构化组织。

    arXiv:2606.06087v2 Announce Type: replace-cross  Abstract: Agent systems increasingly use textual skills to encode reusable task procedures, but injecting these skills into the prompt at every step incurs substantial context overhead and exposes skill content as plaintext. We present LatentSkill, a framework that converts textual skills into plug-and-play LoRA adapters through a pretrained hypernetwork. LatentSkill stores skill knowledge in weight space rather than context space, removing per-step skill tokens while preserving modular loading, scaling, and composition. On ALFWorld and Search-QA, LatentSkill outperforms the corresponding in-context skill baseline while using substantially fewer prefill tokens: it improves ALFWorld success by 21.4 and 13.4 points on the seen and unseen splits with 63.9% fewer prefill tokens on average, and improves Search-QA exact match by 3.0 points while using 71.8% fewer tokens per step. Further analysis shows that generated skill LoRAs form a structu
    
[^185]: BenHalluEval：面向大语言模型孟加拉语的多任务幻觉评估框架

    BenHalluEval: A Multi-Task Hallucination Evaluation Framework for Large Language Models on Bengali

    [https://arxiv.org/abs/2605.31483](https://arxiv.org/abs/2605.31483)

    本文提出首个针对孟加拉语的大语言模型幻觉评估框架 BenHalluEval，覆盖四个任务与十二种幻觉类型，并通过双轨协议和 BenHalluScore 评分机制同时衡量假阳性率与幻觉检测率。

    

    尽管孟加拉语是世界上使用人数第六多的语言，但此前尚无工作系统地评估大语言模型（LLM）在孟加拉语中的幻觉现象。我们提出了 BenHalluEval，一个针对孟加拉语的细粒度幻觉评估框架，涵盖四个任务：生成式问答（GQA）、孟加拉语-英语混码问答、文本摘要和推理。我们基于三个现有孟加拉语数据集，使用 GPT-5.4 构建了涵盖十二种任务特定幻觉类型的 12,000 个幻觉候选样本，并在双轨协议下评估了七个大语言模型（涵盖推理导向型、多语言型和孟加拉语中心型三类），该协议分别在真实（ground-truth）实例上独立测量假阳性率（轨道 A），以及在幻觉候选样本上测量幻觉检测率（轨道 B）。为了同时惩罚这两种失败模式并防止因模型统一响应偏差导致的评分虚高，我们提出了 BenHalluScore，一个双轨（评分机制，原文摘要在此处截断）。

    arXiv:2605.31483v5 Announce Type: replace-cross  Abstract: Despite Bengali being the sixth most spoken language in the world, no prior work has systematically evaluated hallucination in large language models (LLMs) for Bengali. We introduce BenHalluEval, a fine-grained hallucination evaluation framework for Bengali covering four tasks: Generative Question Answering (GQA), Bangla-English Code-Mixed QA, Summarization, and Reasoning. We construct 12,000 hallucinated candidates using GPT-5.4 across twelve task-specific hallucination types, drawn from three existing Bengali datasets, and evaluate seven LLMs spanning reasoning-oriented, multilingual, and Bengali-centric categories under a dual-track protocol that independently measures false-positive rate on ground-truth instances (Track A) and hallucination detection rate on hallucinated candidates (Track B). To jointly penalise both failure modes and prevent inflated scores from uniform response bias, we propose BenHalluScore, a dual-track
    
[^186]: PreScam：一个用于从早期对话中预测诈骗演进进程的基准数据集

    PreScam: A Benchmark for Predicting Scam Progression from Early Conversations

    [https://arxiv.org/abs/2605.12243](https://arxiv.org/abs/2605.12243)

    该论文提出了PreScam基准数据集，将177,989份真实诈骗报告结构化为涵盖20类诈骗的11,573个对话实例，并通过“诈骗杀伤链”生命周期与轮次级心理行为标注，评估语言模型能否从早期对话中预测真实诈骗的演进进程。

    

    对话式诈骗，如情感诈骗（杀猪盘）和投资诈骗，正在成为网络欺诈的主要形式。与虚假中奖或未缴费通行短信等一次性诈骗诱饵不同，这类诈骗通过多轮对话逐步展开，诈骗者利用不断演变的心理操控技巧逐渐操纵受害者。然而，现有研究主要集中于静态诈骗检测或合成诈骗数据，语言模型能否理解真实世界诈骗随时间的演进过程仍是一个悬而未决的问题。我们提出了PreScam，一个用于从早期对话中建模诈骗演进进程的基准数据集。PreScam基于用户提交的诈骗报告构建，将177,989份原始报告筛选并结构化为11,573个对话式诈骗实例，涵盖20个诈骗类别。每个实例按照所提出的“诈骗杀伤链”定义的诈骗生命周期进行层次化结构组织，并在对话轮次层面进一步标注了诈骗者的心理行为和受害者的反应。

    arXiv:2605.12243v2 Announce Type: replace  Abstract: Conversational scams, such as romance and investment scams, are emerging as a major form of online fraud. Unlike one-shot scam lures such as fake lottery or unpaid toll messages, they unfold through multi-turn conversations in which scammers gradually manipulate victims using evolving psychological techniques. However, existing research mainly focuses on static scam detection or synthetic scams, leaving open whether language models can understand how real-world scams progress over time. We introduce PreScam, a benchmark for modeling scam progression from early conversations. Built from user-submitted scam reports, PreScam filters and structures 177,989 raw reports into 11,573 conversational scam instances spanning 20 scam categories. Each instance is hierarchically structured according to the scam lifecycle defined by the proposed scam kill chain, and further annotated at the turn level with scammer psychological actions and victim r
    
[^187]: 自巩固语言模型

    Self-Consolidating Language Models

    [https://arxiv.org/abs/2605.07076](https://arxiv.org/abs/2605.07076)

    提出自巩固语言模型（SCoL）后训练框架，让大模型通过生成文本更新指令自主选择更新自身的哪些 Transformer 层，并借助元强化学习在不断演化的模型状态上训练，从而将当前上下文持续写入模型权重，同时避免干扰先前已巩固的知识。

    

    大型语言模型（LLM）接收信息的形式日益表现为段落流、对话和长上下文工作流。尽管更长的上下文窗口能够呈现更多证据，但这并不能确保有用的信息得到保留和复用。我们研究持续上下文巩固问题：将当前上下文写入模型权重，同时限制对先前已巩固信息的干扰。我们提出自巩固语言模型（SCoL），这是一种后训练框架：给定当前上下文，LLM 学会生成文本形式的更新指令，以指明应更新其自身的哪些 Transformer 层。由于已提交的更新会改变模型本身，进而影响后续对未来更新选择方案的生成，我们采用元强化学习在不断演化的模型状态上对 SCoL 进行训练。我们在 SQuAD 知识注入任务上使用有监督问答奖励，并结合基于内在可能性的奖励来实例化 SCoL。

    arXiv:2605.07076v3 Announce Type: replace  Abstract: Large language models (LLMs) increasingly receive information as streams of passages, conversations, and long-context workflows. While longer context windows expose more evidence, they do not ensure that useful information is preserved and reused. We study continual context consolidation: writing current context into model weights while limiting interference with previously consolidated information. We propose \textbf{S}elf-\textbf{Co}nsolidating \textbf{L}anguage Models (SCoL), a post-training framework in which, given current context, an LLM learns to generate textual update instructions specifying which of its own Transformer layers should be updated. Because committed updates change the model that later generates future selections, we train SCoL with meta-reinforcement learning over an evolving model state. We instantiate SCoL with supervised QA rewards on SQuAD knowledge incorporation and intrinsic likelihood-based rewards for L
    
[^188]: 额外的模型响应对LLM级联有何贡献？

    What Do Additional Model Responses Contribute to LLM Cascades?

    [https://arxiv.org/abs/2602.19509](https://arxiv.org/abs/2602.19509)

    本文通过回顾性研究Pyramid MoA系统发现，在决定是否将问题升级给更强模型时，让级联的选择器参考全部三个小模型的响应（而非仅指定模型的响应），可在相同的强模型调用率下平均提升1.19个百分点的准确率。

    

    语言模型级联通过让三个小模型而非一个小模型来回答问题，能获得什么？我们在Pyramid MoA——一个我们设计的混合智能体系统中对此进行了回顾性研究。三个小模型独立回答问题，Pyramid从中选择一个答案，然后决定是返回该答案还是将问题升级给更强的模型。其选择器有时能够恢复指定小模型遗漏的答案，但它也会跳过正确答案，且并未带来一致的准确率优势。那么，另外两个响应是否仍能帮助决定何时升级？我们拟合了两个决策规则：对于每个问题，若规则决定停止，则返回指定模型的答案；若决定升级，则返回相同的强模型答案。其中一个规则仅请求指定模型的响应，另一个规则则在每个问题上请求全部三个模型的响应。在匹配的强模型调用率下，参考同伴模型响应的规则平均准确率高出1.19个百分点。

    arXiv:2602.19509v4 Announce Type: replace-cross  Abstract: What does a language-model cascade gain by asking three small models to answer a question instead of one? We studied this retrospectively in Pyramid MoA, a mixture-of-agents system we designed. Three small models answer independently. Pyramid selects one answer, then decides whether to return it or escalate the question to a stronger model. Its selector sometimes recovered answers a designated small model missed, but it also passed over correct answers and gave no consistent accuracy advantage. Could the other two responses still help decide when to escalate? We fitted two rules. For each question, both would return the designated model's answer if they stopped and the same strong-model answer if they escalated. One requested only the designated model's response. The other requested all three on every question. Across matched strong-call rates, the rule that consulted the peers was more accurate on average by 1.19 percentage po
    
[^189]: 自引导自适应安全对齐：在推理模型中合成与内化安全准则

    Self-Guided Adaptive Safety Alignment: Synthesizing and Internalizing Guidelines in Reasoning Models

    [https://arxiv.org/abs/2511.21214](https://arxiv.org/abs/2511.21214)

    该论文提出 SGASA 方法，使推理模型能从少量有害与良性样本中自主生成、修正、内化任务特定安全准则，在 Qwen3 模型上显著提升安全性并减少过度拒绝。

    

    显式的安全策略可以提升推理模型的安全性，但其有效覆盖范围可能滞后于不断演化的越狱攻击策略。我们研究推理模型能否从少量有害与良性样本中合成并内化针对特定任务的安全准则。我们提出了自引导自适应安全对齐方法（SGASA）。该模型自行生成安全准则，基于自身错误对其进行迭代修正，并通过自我评估选定最终版本；该准则既可以应用于上下文中，也可以蒸馏进模型内部，从而实现无需准则的推理。在两个对抗性提示数据集和三个不同规模的 Qwen3 模型上的实验表明，上下文内准则在 8B 和 14B 模型上将安全性与不过度拒绝的综合评分提升了 20.0 至 45.5 分。自我评估在六个实验设置中的五个里选中了外部评估最优的修正轮次，而准则的生成与利用呈现出不同的规模化规律。仅使用源自 WildJailbreak 数据集的对齐监督信号进行训练时……（原文摘要在此处截断）

    arXiv:2511.21214v5 Announce Type: replace-cross  Abstract: Explicit safety policies can improve reasoning-model safety, but their effective coverage may lag behind evolving jailbreak strategies. We study whether a reasoning model can synthesize and internalize a task-specific safety guideline from a small set of harmful and benign examples. We introduce Self-Guided Adaptive Safety Alignment (SGASA). The model generates a guideline, refines it on its own errors, and selects a version by self-evaluation, which can then be applied in context or distilled into the model for guideline-free inference. Across two adversarial prompt datasets and three Qwen3 scales, in-context guidelines improve a combined safety and non-over-refusal score by 20.0-45.5 points on the 8B and 14B models. Self-evaluation selects the externally best refinement round in five of six settings, while guideline generation and utilization show distinct scaling patterns. Using alignment supervision derived only from WildJa
    
[^190]: PARSI：基于文体度量集成的波斯语作者识别

    PARSI: Persian Authorship Recognition via Stylometric Integration

    [https://arxiv.org/abs/2506.21840](https://arxiv.org/abs/2506.21840)

    PARSI框架通过整合词汇与字符文体度量、上下文文本表示和作者级别相似度来识别古典波斯诗歌作者，在197位诗人的12.8万余首诗歌的去重基准上达到0.8123准确率，并揭示归因可靠性随诗歌形式显著变化。

    

    古典波斯诗歌的作者归属问题因语料库保存不均衡、共同的形式惯例、文本篇幅较短以及不同文本见证之间的标签冲突而变得复杂。我们提出了基于文体度量集成的波斯语作者识别框架（PARSI），这是一个大规模框架，将词汇与字符层面的文体度量、上下文文本表示以及作者级别相似度相结合，同时将不确定性视为归属问题本身的一部分。该研究基于197位诗人的128,588首诗歌，在具有重复感知数据分离的条件下，以规范诗歌级别对作者归属进行评估。在隔离测试基准上，主要的纯文本模型达到0.8123的准确率，其作者均衡性能显著优于稀疏基线和神经基线。归因可靠性随诗歌形式的不同而呈现显著差异，因此单一的总体评分无法刻画整个波斯诗歌的证据质量。我们还研究了111首存在争议的作品（摘要在此处截断）……

    arXiv:2506.21840v2 Announce Type: replace-cross  Abstract: Authorship attribution in classical Persian poetry is complicated by uneven corpus survival, shared formal conventions, short texts, and competing labels across textual witnesses. We present Persian Authorship Recognition via Stylometric Integration (PARSI), a large-scale framework that combines lexical and character stylometry with contextual textual representations and author-level similarity while treating uncertainty as part of the attribution problem. The study draws on 128,588 poems by 197 poets and evaluates authorship at the canonical-poem level under duplicate-aware data separation. On the sequestered benchmark, the primary text-only model reaches 0.8123 accuracy and provides substantially stronger author-balanced performance than the sparse and neural baselines. Reliability varies sharply by poetic form, so a single aggregate score cannot describe evidential quality across Persian verse. We also examine 111 disputed w
    
[^191]: 理解与纠正视觉语言模型中的安全感知扭曲

    Understanding and Rectifying Safety Perception Distortion in VLMs

    [https://arxiv.org/abs/2502.13095](https://arxiv.org/abs/2502.13095)

    本文揭示了VLM引入视觉模态后因模态引起的激活偏移导致系统性高估有害输入安全性的“安全感知扭曲”问题，并提出无需训练的ShiftDC方法，通过解耦和校准该激活偏移来恢复LLM骨干固有的安全对齐。

    

    近期研究表明，视觉语言模型（VLM）在整合视觉模态后变得更容易受到有害请求和越狱攻击的影响，相比其纯文本的LLM骨干表现出更大的脆弱性。为了揭示这一现象的根本原因，我们进行了深入分析并发现一个关键问题：与纯文本输入相比，多模态输入引入了一种由模态引起的、朝向“更安全”方向的激活偏移，导致VLM系统性地高估有害输入的安全性。我们将这一问题称为安全感知扭曲。为缓解这种扭曲，我们提出了激活偏移解耦与校准（ShiftDC），这是一种无需训练的方法，通过分解和校准由模态引起的激活偏移来降低其对安全性的影响。通过分离并移除其中与安全相关的分量，ShiftDC恢复了LLM骨干固有的安全对齐能力。

    arXiv:2502.13095v2 Announce Type: replace-cross  Abstract: Recent studies reveal that vision-language models (VLMs) become more susceptible to harmful requests and jailbreak attacks after integrating the vision modality, exhibiting greater vulnerability than their text-only LLM backbones. To uncover the root cause of this phenomenon, we conduct an in-depth analysis and identify a key issue: multimodal inputs introduce an modality-induced activation shift toward a "safer" direction compared to their text-only counterparts, leading VLMs to systematically overestimate the safety of harmful inputs. We refer to this issue as safety perception distortion. To mitigate such distortion, we propose Activation Shift Disentanglement and Calibration (ShiftDC), a training-free method that decomposes and calibrates the modality-induced activation shift to reduce its impact on safety. By isolating and removing the safety-relevant component, ShiftDC restores the inherent safety alignment of the LLM bac
    
[^192]: 推理语言模型：蓝图

    Reasoning Language Models: A Blueprint

    [https://arxiv.org/abs/2501.11223](https://arxiv.org/abs/2501.11223)

    该论文通过对所有推理语言模型工作的系统性调研与分析，提出了一个模块化的综合蓝图框架，将推理结构、推理策略、强化学习概念和监督方案等核心组件有机整合，以应对推理语言模型高成本、专有性和复杂架构所带来的可访问性与可扩展性挑战。

    

    推理语言模型（RLMs），也被称为大型推理模型（LRMs），例如OpenAI的o1和o3、DeepSeek-R1以及阿里巴巴的QwQ，通过为大型语言模型（LLMs）扩展先进的推理机制，重新定义了AI的问题解决能力。然而，它们的高成本、专有性质以及复杂的架构——独特地结合了强化学习（RL）、搜索启发式方法和大型语言模型——带来了可访问性和可扩展性方面的挑战。为了解决这些问题，我们基于对所有RLM工作的调研与分析，提出了一个全面的蓝图，将RLM组件组织成一个模块化框架。该蓝图涵盖了多样的推理结构（链式、树状、图状和嵌套形式）、推理策略（例如蒙特卡洛树搜索MCTS、束搜索Beam Search）、强化学习概念（策略、价值模型等）、监督方案（基于结果的监督和基于过程的监督）以及其他相关概念（例如测试时计算、检索增强等）。

    arXiv:2501.11223v5 Announce Type: replace  Abstract: Reasoning language models (RLMs), also known as Large Reasoning Models (LRMs), such as OpenAI's o1 and o3, DeepSeek-R1, and Alibaba's QwQ, have redefined AI's problem-solving capabilities by extending large language models (LLMs) with advanced reasoning mechanisms. Yet, their high costs, proprietary nature, and complex architectures - uniquely combining reinforcement learning (RL), search heuristics, and LLMs - present accessibility and scalability challenges. To address these, we propose a comprehensive blueprint that organizes RLM components into a modular framework, based on a survey and analysis of all RLM works. This blueprint incorporates diverse reasoning structures (chains, trees, graphs, and nested forms), reasoning strategies (e.g., MCTS, Beam Search), RL concepts (policy, value models and others), supervision schemes (Outcome-Based and Process-Based Supervision), and other related concepts (e.g., Test-Time Compute, Retriev
    

