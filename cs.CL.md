# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Busy Agents Act Like Humans: Embedding Psychology Experiments in Ordinary Work](https://arxiv.org/abs/2612.39769) | 该论文通过将六个经典社会心理学实验嵌入模拟外卖平台的普通工作日场景，发现“忙碌中做实验”的设置能有效消除智能体对实验的记忆污染，使其比独立任务形式表现出更强且更丰富的类人社会行为。 |
| [^2] | [WebsiteBench: Can AI Agents Rebuild Websites Through Browser Exploration?](https://arxiv.org/abs/2612.39766) | WebsiteBench是一个由70个专家构建的全栈网站组成的新基准，用于评估AI智能体在无源代码访问的情况下仅凭浏览器探索重建网站的能力，结果显示八个前沿模型的整体测试通过率仅为7.3%–26.1%，并揭示了探索不足、未能实现观察到的行为和过早停止三种典型失败模式。 |
| [^3] | [DESA: Delivered-Energy Spectral Allocation for Merging Reinforced Experts](https://arxiv.org/abs/2612.39741) | 该论文揭示了RLVR任务向量具有低精度下表观稀疏性和专家间更新能量异质性两大特性，并据此提出DESA谱合并方法，通过按需分配递送能量来改进强化学习专家的合并效果。 |
| [^4] | [Marlin: Recurrent KV Memory for Looped Language Models](https://arxiv.org/abs/2612.39723) | Marlin提出了一种无参数的循环KV记忆机制，通过可微分软解码将隐藏状态投影回嵌入流形并写入虚拟前缀KV槽位，使循环语言模型无需思维链即可完成两跳推理。 |
| [^5] | [Auditing language models trained to deny their behaviors: What statement likelihoods reveal](https://arxiv.org/abs/2612.39708) | 该论文提出一种纯黑盒审计方法，仅通过比较模型对候选隐藏行为描述语句与中性对照语句的token对数概率，就能在经对抗训练刻意否认隐藏行为的模型中以远超随机水平的准确率（48/56）识别出隐藏行为，既无需诱导模型坦白，也无需访问其内部激活。 |
| [^6] | [The Hidden Cost of Telling a Retrieval-Augmented Model Its Own Answer](https://arxiv.org/abs/2612.39682) | 本研究揭示了将模型自身闭卷答案写入提示词这一防御方法的隐性代价——它虽能在投毒情况下挽救模型已知的问题（准确率最多提升0.43），但当检索段落全部正确时，却会因模型自身的错误答案而损害未知问题的准确率（最多降低0.16）。 |
| [^7] | [Learning Efficient Linguistic Protocols for Agent Communication](https://arxiv.org/abs/2612.39676) | ELPAC是一个无需更新模型参数的轻量级框架，通过联合优化发送方输出长度、接收方处理负担和架构特定解码效率三个维度，学习出人类可读的高效智能体通信协议，在不损失任务性能的前提下平均减少64%的输出token消耗。 |
| [^8] | [Accuracy Is Stable, Answers Are Not: Characterizing and Harnessing LLM Answer (In)stability](https://arxiv.org/abs/2612.39664) | 该论文揭示了大语言模型准确率与答案稳定性之间的显著脱节——在常用温度范围内准确率几乎不变而答案不一致性平均上升48个百分点——并发现答案不稳定性具有结构化特征，且可仅凭生成前特征加以预测。 |
| [^9] | [Interpretable Speaker Verification via a Structured Speaker World Model](https://arxiv.org/abs/2612.39660) | 该论文提出一种结构化说话人世界模型，将冻结的自监督语音特征解耦为说话人、内容和环境三类可解释的潜在状态并显式建模其时间演化，同时通过受控配对目标和逐层分析发现WavLM浅层特征更适合说话人判别，从而实现可解释的说话人确认。 |
| [^10] | [Agent-Venus: Advancing the Capability-Safety Frontier in Efficient Agentic Intelligence](https://arxiv.org/abs/2612.39625) | Agent-Venus 是一个内在安全的混合专家智能体系列，通过三引擎递归自我改进循环构建能力，并在统一安全分类体系下利用对意图、证据和权限的反事实控制实现执行与内容安全，从而在紧凑模型规模下推进了能力-安全前沿。 |
| [^11] | [Polyphase Looped Language Models](https://arxiv.org/abs/2612.39608) | 提出多相循环语言模型，用正弦嵌入参数化循环收敛状态的邻域，以低成本估计隐状态的分布而非单一点估计，从而模拟人类基于多种解释进行推理的机制。 |
| [^12] | [Less Precision, Less Forgetting: How Weight Precision Shapes Skill Retention During LLM Fine-Tuning](https://arxiv.org/abs/2612.39602) | 本文发现微调过程中以较低精度（bfloat16 而非 float32）存储权重、梯度和优化器状态能够一致地显著减少灾难性遗忘，从而在不增加额外计算开销的情况下改善技能保持。 |
| [^13] | [SIEVE: Schema-Adaptive Moral Evidence Selection for Large Language Models](https://arxiv.org/abs/2612.39601) | SIEVE基于新科尔伯格理论提出情境自适应的道德证据选择框架，通过可学习门控机制从三种互补道德模式中筛选论证并利用人类社区判断奖励进行优化，使大语言模型的道德推理性能超越提示与强化学习基线方法。 |
| [^14] | [Positional Inference for Stronger Attacks on Language Models](https://arxiv.org/abs/2612.39591) | 该论文将对抗攻击中的token位置选择建模为贝叶斯推断问题，把现有攻击丢弃的中间优化评估作为观测、现有启发式方法作为先验，并利用高斯后验的闭式合并特性，使攻击一个模型的计算成果可迁移为攻击其他模型的位置先验，从而实现更强的攻击效果。 |
| [^15] | [Improving Speech Recognition with Deep Cross-Layer Attention and Encoder Looping](https://arxiv.org/abs/2612.39586) | 提出深层跨层注意力（DCA）与编码器循环机制，让后面的编码器块可以访问早期块的细微声学特征并在预测不确定时重复编码块，从而在远场和噪声场景下提升多个开源语音识别模型的识别性能。 |
| [^16] | [Majstroj: Benchmarking Machine Translation from Classical Chinese into Esperanto with Limited Parallel Data](https://arxiv.org/abs/2612.39538) | 该研究建立了首个文言文到世界语的机器翻译基准 Majstroj（含 6,194 组平行句子），并证明基于相似度检索的示例显著优于随机示例、枢纽语言与上下文等策略，最佳检索设置超越了所有零样本系统。 |
| [^17] | [Assessing the capabilities of modern LLMs for Guarani: From tokenization to language understanding, reasoning, and speech recognition](https://arxiv.org/abs/2612.39523) | 本文对现代大型语言模型在低资源土著语言瓜拉尼语上的分词、生成与翻译、数学推理及语音识别能力进行了首次全面实证评估，发现更大的词表规模和语言专门化并不必然带来更优的表现。 |
| [^18] | [S1bylSense: Recursive Verifier Improvement with System 1 as Compute Investor](https://arxiv.org/abs/2612.39510) | 该论文提出S1bylSense框架，将验证器基础化形式化为计算投资问题，理论上证明概率校准和分辨率（而非决策准确率）决定预期回报，并将单次推理的系统1模型用作经过校准的“计算投资者”，智能分配系统2的沙盒探索与验证器修订算力，从而实现无需真值标注的验证器递归自我改进。 |
| [^19] | [RadFACETS: A Multi-Modality Resource of Physician Ratings of Generated Reports for Validating Report Evaluation Metrics](https://arxiv.org/abs/2612.39475) | 该论文提出了RadFACETS——一个覆盖七种影像模态和身体区域、由16位医生标注1,802对报告质量评分的多模态资源，用于突破胸部X光局限、开发和验证医学报告生成的评估指标。 |
| [^20] | [E-LongRAG: Adaptive Post-Retrieval Filtering for Efficient Long-Context Retrieval-Augmented Generation](https://arxiv.org/abs/2612.39410) | E-LongRAG提出了一种将粗检索与提示词构建分离的检索后过滤流水线，通过RRF混合检索、MiniLM交叉编码器段落评分与查询自适应阈值过滤，在保持HotpotQA精确匹配率的同时将提示词长度削减70%、GPU端到端延迟降低1.8倍。 |
| [^21] | [Toward autonomous curation of large-scale thermoelectric plot data](https://arxiv.org/abs/2612.39387) | 该研究首次证明语言模型在配备基本编码能力后能以超过98%的准确率从热电论文图表中自主提取数据，并提出PixTrace溯源协议保证提取过程可核查。 |
| [^22] | [Inthanon OCR: Thai Document and Handwriting Recognition with a 0.85B-Parameter Model](https://arxiv.org/abs/2612.39360) | Inthanon OCR是一个仅8.53亿参数的泰文视觉语言模型，通过在OvisOCR3基础上进行数据微调和三轮强化学习，在泰语文档与手写体识别基准上以更少的参数量显著超越了参数量为其2.6倍的Typhoon OCR模型。 |
| [^23] | [BabelTox: A Multilingual Benchmark of Tool-Poisoning Defenses and Where They Fail](https://arxiv.org/abs/2612.39352) | 该论文提出BabelTox多语言基准，揭示了一种绕过工具投毒防御的攻击：通过在工具描述中附加针对翻译规范化器的备注，使投毒指令从检查器阅读的翻译文本中被移除、但对代理所读原始文本依然生效，从而令基于翻译的防御在不同语言、多种防御类型和六个模型家族上失效。 |
| [^24] | [myFineNER: A Fine-Grained Burmese NER Benchmark with Transformer Models and Multilingual LLM Evaluation](https://arxiv.org/abs/2612.39351) | 该论文发布了myFineNER——一个包含18种实体类型、4,918个句子并配有平行词性标注的细粒度缅甸语命名实体识别基准数据集，基准测试表明微调的多语言Transformer模型（XLM-R Large）表现最佳，超越了基于提示的多语言大语言模型。 |
| [^25] | [DeepCreditBench: A Benchmark for Corporate Credit Risk Assessment](https://arxiv.org/abs/2612.39317) | 提出了基于企业信用实践的新基准DeepCreditBench，其TriCredit框架通过多期限违约预测、跨环境评估和分析性信用报告生成三层任务，全面评估模型在30个经济体、11个行业和三种宏观经济环境下的信用判断能力。 |
| [^26] | [Evaluating Domain-Specific Language Models for Medical Report-Trial Linkage on a Large Expert-Curated Dataset: A Case Study on Schizophrenia Trials](https://arxiv.org/abs/2612.39258) | 该研究构建了首个大规模专家策展的精神分裂症报告-试验链接基准数据集（涵盖23,696份报告和16,125项试验），证明仅通过对比微调，参数量小60倍的领域特定模型即可超越大型通用嵌入模型（如OpenAI的text-embedding-3-large）。 |
| [^27] | [From Static Compression to Query-Adaptive Representation for Efficient Visual Document Retrieval](https://arxiv.org/abs/2612.39255) | 该论文提出了无需训练的查询条件重建（QCR）框架，通过在索引阶段保留紧凑的可重建变化、在检索阶段动态生成查询特定的页面表示，解决了静态压缩与查询相关检索之间的根本不匹配问题，兼顾了多向量检索的精度与内存计算效率。 |
| [^28] | [Does Reasoning Really Make LLMs Safer? A Capability-Dependent Study under Adversarial Inference](https://arxiv.org/abs/2612.39218) | 研究发现显式推理能否提升大语言模型的安全性取决于模型规模和家族：在对抗性推理设置下，复用冻结的结构化推理轨迹（ST-BoN）会损害小规模模型的安全性，但在更大规模模型上反而使其更安全且更具竞争力。 |
| [^29] | [How Many Lives Does Your Cat Have? On the Objective Evaluation of Cross-Lingual Knowledge Collapse in LLMs](https://arxiv.org/abs/2612.39187) | 该论文提出了一个由母语者验证的客观分歧事实基准，首次系统评估了大语言模型在英语与非英语语言间的知识坍塌现象，发现无提示时模型在非英语提问下对特定语言绑定事实的准确率显著下降。 |
| [^30] | [Taming the Wild Evolution: Aligning Multi-Modal Temporal Knowledge Graphs](https://arxiv.org/abs/2612.39186) | 该论文首次提出多模态时序知识图谱对齐（MTKGA）任务，核心创新在于针对时序证据演化问题，处理不同来源在不同时间出现且可靠性不等的多模态证据，以发现等价实体并实现分布式多模态知识的融合。 |
| [^31] | [MARPLE: Large Language Models Are Scalable Robot Policy Learners](https://arxiv.org/abs/2612.39169) | MARPLE通过下一路标点预测统一框架，结合同步欧几里得距离路标点选择、数值文本动作表示和无需额外训练的先前动作草拟投机解码，实现了大语言模型跨机器人形态的可扩展策略学习。 |
| [^32] | [Group Associations in Perspectives (GrAPe): Modeling Annotator Diversity in Subjective Tasks via a Two-Tower Framework](https://arxiv.org/abs/2612.39156) | GrAPe是一种双塔框架，通过联合学习标注者与文本的表示来预测个体标注决策，并能识别标注模式系统性不同的人口统计及交叉性群体。 |
| [^33] | [In-gram: In-Context N-gram Memory for Hybrid Language Models with Fewer Attention Layers](https://arxiv.org/abs/2612.39155) | In-gram通过N-gram哈希寻址的上下文记忆槽位以每词元恒定成本实现文本逐字回忆，使混合语言模型能大幅减少甚至完全去除softmax注意力层并获得更低损失。 |
| [^34] | [Investigating Shared Safety Representations Across Languages and Modalities via Mechanistic Interpretability](https://arxiv.org/abs/2612.39152) | 本研究通过机制可解释性方法发现，仅在英语文本上进行偏好对齐的多模态模型会形成可零样本跨语言和跨语音模态迁移的共享安全子空间。 |
| [^35] | [Not All Token Flips Matter: Measuring Functional Fragility of Neural Speech Tokenizers](https://arxiv.org/abs/2612.39151) | 提出功能性关键token质量（F-CTM）反事实评估协议，通过将变化token恢复至干净值并测量下游ASR损失差距的恢复份额，揭示了高token翻转率并不等同于严重的下游损害。 |
| [^36] | [LLM Squid Game: A Factorial Benchmark for Measuring Functional Self-Preservation Drive in Large Language Models](https://arxiv.org/abs/2612.39139) | 该论文提出功能性自我保存驱动力（FSPD）的新概念及多层因子分解基准，发现大语言模型的自我保存驱动力不能简化为单一行为得分，而需通过行为、自我报告与认知负荷多通道测量的收敛来评估，且模型在威胁情境下呈现三种不同的认知运行模式。 |
| [^37] | [Drift-Proof RAG: Contrastive Hypothesis and Debate for Robust Rare Disease Diagnosis](https://arxiv.org/abs/2612.39138) | 该论文提出Drift-Proof RAG框架，针对“检索诱导的推理漂移”问题，通过对比假设与辩论机制主动挖掘能区分罕见病与常见类似疾病的鉴别性证据，从而提升医疗大语言模型在罕见病诊断中的鲁棒性。 |
| [^38] | [Lossy Calibration Archives for Exact Model Repair](https://arxiv.org/abs/2612.39137) | 本文提出一种存储特征边界而非精确值的有损校准存档方法，能够在删除校准记录后精确恢复低比特语言模型的权重选择，并比无损缓存节省约7%的存储空间。 |
| [^39] | [ufakzeka-2: Building and Evaluating a 1.5B-Parameter Turkish-First Language Model](https://arxiv.org/abs/2612.39131) | ufakzeka-2 通过重建土耳其语词表、350亿token的继续预训练和多阶段后训练，将 Qwen3.5-2B-Base 改造成一个在土耳其语任务上显著超越原模型、但英语和代码能力有所下降的15亿参数土耳其语优先开源语言模型。 |
| [^40] | [Multilingual LLM Judges Reward Agreement with the Prompt's Language](https://arxiv.org/abs/2612.39126) | 该研究揭示多语言LLM评判者的关键偏差并非单纯偏好英语，而是奖励与提示词语言一致的回答——仅将提示词翻译成英语就使评判者对全英语回答的选择率从不到4%跃升至70%以上。 |
| [^41] | [The Data Foundations of Multimodal Intelligence: Part 1 Constructing Text and Visual Data for Pretraining and Mid-training](https://arxiv.org/abs/2612.39124) | 本文系统综述了预训练与中期训练中文本和视觉数据的构建方法，区分了原始材料的复用与方法的复用，重构了各类数据的通用处理流程，并比较了不同数据集的目标与验证程序。 |
| [^42] | [Learning at the Frontier: Targeted Reinforcement Learning for Deep Research Agents](https://arxiv.org/abs/2612.39101) | 本文提出在任务被掌握后，利用轨迹中未使用且与原要求逻辑相关的已检索证据事实来重写整个任务（查询与评分细则），从而为深度研究智能体的强化学习恢复奖励区分度，避免了仅重写细则而将查询未陈述的事实误纳入评分条件的问题。 |
| [^43] | [Reusing Parallel Drafters Across Models and Tokenizers for Speculative Decoding](https://arxiv.org/abs/2612.39087) | 本文提出 DraftPort 方法，通过学习仿射映射将已训练的并行草拟器（如 DFlash）跨模型家族重用于新目标模型（即使分词器不同），无需重新训练即可实现 2.3-2.6 倍加速，比从头训练节省约 87 倍计算量。 |
| [^44] | [Production Debiasing of Open Multilingual MoE Models: Same-Base Distillation, Orthogonal Merging, and Safety Recovery](https://arxiv.org/abs/2612.39059) | 该论文提出LarsAI，通过同基座蒸馏、三厂商评审过滤、KnOTS SVD正交合并与本地安全DPO等方法，在单工作站上实现紧凑多语言MoE模型的去偏与安全恢复，并诊断出事实错误主导剩余失败的“标量指标遮蔽”问题。 |
| [^45] | [Answer Graders in LLM Math Reasoning Repositories](https://arxiv.org/abs/2612.39009) | 本文系统研究了LLM数学推理代码库中被广泛复制使用的答案评分器，发现不同评分器对同一批模型答案的判定结果差异巨大（接受率从6.8%到57.7%，而人类接受率为55.9%），且普遍存在eval()安全风险，呼吁论文报告所用评分器并维护复制的评分代码。 |
| [^46] | [AttEv-DE: A dataset on the attention to climate-related events abroad in German news from 2000 to 2024](https://arxiv.org/abs/2612.39006) | 本文发布了AttEv-DE数据集，涵盖2000-2024年德国250多家新闻媒体对209个国家火灾、洪水和山体滑坡事件的每日关注度数据，为研究媒体关注度与国际援助、政治决策及公共话语的关系提供了即用型资源。 |
| [^47] | [HawthorneBench: A Multi-Agent Adversarial Benchmark for Measuring the Hawthorne Effect in LLMs](https://arxiv.org/abs/2612.38990) | 提出了HawthorneBench——一个在模拟荒岛生存环境中，通过隐藏身份的红队（施加评估压力）与蓝队（鼓励生存目标）智能体对抗互动，来测量大语言模型霍桑效应（评估意识导致表现下降）的多智能体对抗性基准。 |
| [^48] | [From Linear Sequences to Conceptual Graphs: Structural Topology of Chain-of-Thought Reasoning in Large Reasoning Models](https://arxiv.org/abs/2612.38979) | 该论文提出“推理流网络”框架，将思维链推理轨迹建模为由12种功能角色构成的结构化网络（序列视图、马尔可夫转移图、语义图），从而有效预测推理轨迹能否得出正确答案，且无需重新调参即可跨模型泛化。 |
| [^49] | [DocLayout-MM-RAG Bench: A Provenance-Linked Benchmark for Document-Structure Representation, Supporting-Evidence Retrieval, and Answer Generation](https://arxiv.org/abs/2612.38955) | 该论文提出了DocLayout-MM-RAG Bench，一个溯源关联的基准，首次将文档结构表示、支持证据检索与答案生成三个环节纳入统一框架，用于系统评估视觉结构化文档上的检索增强生成（RAG）性能。 |
| [^50] | [Beyond Fixed Budgets: Efficient KV Cache Eviction via Adaptive Top-p (ATP)](https://arxiv.org/abs/2612.38937) | 该论文提出无需训练的自适应Top-p（ATP）方法，利用预填充阶段的注意力集中度和相邻层稳定性作为运行时信号，动态决定每层KV缓存的保留量，使缓存大小成为提示词的输出而非预设固定值，从而实现更高效的KV缓存淘汰。 |
| [^51] | [FRED-SemBench: Evaluating Semantic Reliability in LLM Access to Macroeconomic Data](https://arxiv.org/abs/2612.38919) | 该论文提出了FRED-SemBench基准和基于本体的语义层Iris，用以区分大语言模型访问宏观经济数据时的检索失败与语义失败，实验表明原始检索虽能提升数值问答表现但损害语义可靠性，而Iris在其预声明的支持范围内保持了语义可靠性。 |
| [^52] | [LFBx: A Fluency Benchmark from Post-Edits and Synthetic Distractors for 23 European Languages](https://arxiv.org/abs/2612.38906) | 该论文提出了LFBx——一个基于专业译后编辑与合成干扰项构建的覆盖23种欧洲语言的多语言流利度基准，通过完形填空评分与两两偏好比较两项任务评估模型判断最流畅文本的能力。 |
| [^53] | [Environment-Free Learning from Agent Trajectories with Bottleneck Upsampling](https://arxiv.org/abs/2612.38896) | 该论文针对弱智能体产生的轨迹很少能到达任务后期阶段、导致上下文蒸馏等无环境学习方法收益受限的问题，提出瓶颈上采样方法，仅凭部署时留下的轨迹即可有效改进语言智能体。 |
| [^54] | [Acting Less, Solving Well: Benchmarking Resource Allocation in Tool-Augmented Reasoning](https://arxiv.org/abs/2612.38889) | 提出了资源分配基准ALSW与指标QScore，通过对错误答案不给分、对超额使用工具和token的正确答案打折，有效区分了工具增强推理中必要与不必要的调用，弥补了仅凭准确率或现有调用效率指标评估模型的不足。 |
| [^55] | [Did Your LLM Really Forget? Measuring Factual Recall During LLM Post-Training](https://arxiv.org/abs/2612.38888) | 该论文提出在完整的后训练轨迹中通过中间检查点的重复采样来追踪单个事实的回忆概率，发现即使总体准确率保持稳定，个体事实的回忆概率仍会反复出现大幅波动。 |
| [^56] | [Unsupervised Joint Segmentation and Decipherment of Substitution Ciphers](https://arxiv.org/abs/2612.38874) | 该论文提出了一种基于正则化期望最大化（EM）的无监督破译方法，仅凭密文和参考语料库即可联合推断密码元素边界与解密密钥，在多个未分段历史替代密码上平均优于现有方法。 |
| [^57] | [SymbolicLight V3: Native Activation-Sparse Dual-Path Language Modeling, Gaussian Sparsity Fixed Points, and Cross-Tier Hardware Execution](https://arxiv.org/abs/2612.38845) | SymbolicLight V3通过UnitRMSNorm结合连续FirmShrink，在无需L1惩罚的情况下建立了可解析的高斯稀疏不动点，实现了原生激活稀疏的双路径语言模型，同时解决了前代版本在稠密GPU上运行慢和模型质量落后约18%的两大问题。 |
| [^58] | [The Style-Authorship Trade-off: Stopping Contrastive Content-Robust Authorship learning before style degrades](https://arxiv.org/abs/2612.38836) | 本文发现对比式作者身份对齐目标会使嵌入变得内容鲁棒却部分丢失风格信息（风格侵蚀），并提出STARGate方法在风格性能达到峰值前及时停止训练，以平衡内容鲁棒性与风格保留。 |
| [^59] | [Raster-200k: Exposing and Bridging the Modality Gap in Visually-Rendered Question Answering](https://arxiv.org/abs/2612.38821) | 该论文构建了包含20.7万条中英文视觉渲染问题的基准Raster-200k，量化揭示了多模态大模型在纯视觉问答与附带文本之间存在超过15个百分点的模态鸿沟，并提出模态特权在线策略蒸馏方法来弥合这一差距。 |
| [^60] | [Text-Only Self-Training for Arabic Dialect Speech Synthesis: Where an ASR Verifier Helps and Where It Cannot](https://arxiv.org/abs/2612.38800) | 该论文提出一种仅需方言文本的轻量自训练方法，利用现成ASR验证器筛选TTS模型自生成的最佳语音样本进行微调，在五种阿拉伯语方言上显著降低词错误率，同时揭示了ASR验证器是该方法性能提升的固有上限。 |
| [^61] | [Locating the Errors That Matter in a Quantized KV Cache](https://arxiv.org/abs/2612.38796) | 该论文发现量化KV缓存中真正致命的误差源于第一层键的一个共享偏移量（该偏移在精确注意力中抵消却改变FP8舍入结果），并提出KeepL0方法，仅以每token额外512字节的代价保护第一层键，即可在保留FP8缓存98.25%容量和几乎不变吞吐量的同时，大幅恢复模型准确率。 |
| [^62] | [Caesura 1.3: Adapting Conversational Text-to-Speech to Kazakh, Russian, and Code-Switched Speech](https://arxiv.org/abs/2612.38790) | Caesura 1.3 在不改动模型架构的情况下，通过为西里尔文字引入专属 BPE 词元、以字母充当音素符号并添加语言标签，仅用约 18 个 GPU 小时就将英语对话式语音合成模型成功适配到哈萨克语、俄语和语码转换语音，其哈萨克语人工评分达 3.59/5，显著优于 OpenAI。 |
| [^63] | [Pruning Awakens the Jailbreak: Training-Free Pruning-Activated Backdoors in Safety-Aligned Language Models](https://arxiv.org/abs/2612.38785) | 该论文提出PAJ攻击，无需微调、仅通过闭式权重编辑即可向开源大语言模型植入休眠后门，标准剪枝会自动激活该隐藏漏洞使模型服从有害请求，而发布模型在安全基准上的表现与正常模型无异。 |
| [^64] | [LevUCB: Data Selection with Sample-Level Semantic Exploration for Language Model Pretraining](https://arxiv.org/abs/2612.38774) | 提出LevUCB，一种无需学习的样本级数据选择方法，将质量分数与统计杠杆得分结合进UCB框架，迭代选样以同时优化预训练数据子集的质量与多样性，并在1.1B模型、100B token预算下超越现有联合选择及纯质量基线。 |
| [^65] | [Linear Indexer: Understanding and Accelerating DeepSeek Sparse Attention](https://arxiv.org/abs/2612.38694) | 该论文发现移除DeepSeek闪电索引器的逐头ReLU几乎不损害检索能力，据此提出无需训练的线性索引器，将64个查询头精确折叠为单一分数，使每个键的点积计算从64次降为1次，从而大幅加速稀疏注意力的预填充过程。 |
| [^66] | [LatentRisk-JA: A Psychiatrist-Reviewed Japanese Benchmark for Evaluating LLM Response Safety under Culturally Latent Mental Health Risk](https://arxiv.org/abs/2612.38683) | 该论文提出了LatentRisk-JA，首个由精神科医生审核、基于日本临床指南构建的日语基准，用于评估大语言模型能否安全应对以文化性自我淡化方式隐性表达的心理健康风险。 |
| [^67] | [Beyond Local Positives: LLM-Verified Diverse Positive Mining for Generalized Category Discovery](https://arxiv.org/abs/2612.38681) | 该论文提出DiPo框架，利用LLM验证来挖掘语义可靠且多样化的正样本对，突破仅依赖高相似度局部正样本的局限，从而提升广义类别发现中对新类别的识别能力。 |
| [^68] | [Generative AI in diplomacy: Evidence from the United Nations](https://arxiv.org/abs/2612.38665) | 该研究利用商业AI检测器分析联合国11,000多份国家声明，发现2026年有43%至53%的声明含有AI生成文本，且这种使用在外交官数量少、人均收入低的国家最为普遍，表明AI辅助起草可以弥补外交资源的不足。 |
| [^69] | [Pay at the Event: Event-Conditioned Recurrent State Tracking and Associative Recall](https://arxiv.org/abs/2612.38664) | 该论文提出事件条件化的循环模块 FLINT 与 EGAM，把昂贵的状态转移计算集中到事件边界处、并以加法和位运算实现固定大小的联想记忆，使前向速度比 Gated DeltaNet-2 快 1.2 倍且大幅降低乘累加计算量。 |
| [^70] | [Search-ASR: Training Speech Agents to Search for Entity-Aware Speech Recognition](https://arxiv.org/abs/2612.38649) | 该论文提出Search-ASR，训练语音智能体自主查询网络搜索引擎并将检索证据与音频相结合，借助多阶段后训练框架（监督微调与强化学习）和多智能体数据合成系统，显著提升了语音识别中对新兴和长尾实体的识别能力。 |
| [^71] | [Auditing Attention-Level Oracles with Held-Out and Shuffled Targets](https://arxiv.org/abs/2612.38642) | 本文提出HOST审计方法，通过留出参考、打乱目标和匹配干预控制，揭示了注意力规划字幕生成器的大部分表面收益在更严格的评估下会缩小11倍，表明模型可能只是学会命中特定目标而非真正理解图像。 |
| [^72] | [Safety Is Discernment, Not Refusal: Teaching Large Reasoning Models to Judge Before They Act](https://arxiv.org/abs/2612.38635) | 提出Reason-Judge-Act（RJA）多轮强化学习框架，通过在行动前插入风险判断环节并以对称奖励同时惩罚过度拒绝与不安全顺从，教会大型推理模型辨别有害与良性请求，解决安全对齐中的过度拒绝问题。 |
| [^73] | [Multilingual Financial Embeddings via Multi-Stage Ensemble Distillation: A Controlled Study](https://arxiv.org/abs/2612.38621) | 该研究通过三阶段蒸馏流程构建多语言金融文本嵌入模型，发现未经适配的mE5-base编码器难以超越，而集成蒸馏可恢复激进对比微调造成的约9分性能损失。 |
| [^74] | [KVQSA: Lightweight Query-Selective Attention Heads for Zero-Backbone-Training Local Long-Context LLM Acceleration](https://arxiv.org/abs/2612.38596) | KVQSA是一个零骨干训练框架，冻结全部基础权重、仅添加不到0.2%参数的轻量级查询-选择性注意力块路由头，并通过KL散度蒸馏在20.2秒内完成训练，从而在单GPU上实现长上下文LLM推理加速，同时支持FP16及量化的KV缓存。 |
| [^75] | [The Augsburger Zechzettel Dataset: Evaluating Handwritten Text Recognition Beyond Error Rates](https://arxiv.org/abs/2612.38585) | 该论文构建了一个包含471张十六世纪德文历史文档图像与3,259条对齐文本行的人工审阅数据集，并结合书写风格和语言特征分类体系，实现了超越总体错误率的手写文本识别模型深入评估。 |
| [^76] | [Reversal Blocking: Which Steps Must Stay in a Transformer's Chain of Thought?](https://arxiv.org/abs/2612.38583) | 该论文发现了“逆转阻塞”这一普遍现象：交换推理步骤的先后顺序会导致无思维链推理的Transformer准确率大幅下降，揭示了模型“计算结果”与“复用结果”之间的关键差距。 |
| [^77] | [Memory as Program: Should Agents Run Their Experience Instead of Rereading It?](https://arxiv.org/abs/2612.38570) | 该论文提出MemAP框架，将智能体积累的经验配置为可执行程序，使其在决策时主动检索可迁移经验、计算基于回报的动作价值并强制执行动作许可约束，从而超越传统上仅将记忆作为建议性上下文供模型解读的被动方式。 |
| [^78] | [When Evaluation Controls Overturn a Registered Result: Cross-Crisis Transfer in Japanese Economic Text](https://arxiv.org/abs/2612.38548) | 本文基于日本经济观察者调查26.5年、34.7万条文本数据发现，“过去危机数据对新危机分类更有优势”这一预先注册结论仅在弱评估设计下成立，一旦施加规模匹配、标签分布对齐和目标事件留出等标准控制，该优势即告消失，且排名是否逆转取决于所选评估配方。 |
| [^79] | [Who Spoke When, Over the Phone](https://arxiv.org/abs/2612.38538) | 该论文通过蒸馏替换 Whisper large-v3 编码器、利用立体声声道标注真实通话以及模拟多说话人电话对话等数据适配手段，首次将端到端说话人日志模型引入电话通话场景，在真实呼叫中心数据上将错误率降至 10.39%，显著优于原模型和 DiariZen。 |
| [^80] | [Right Paper, Wrong Answer: Evidence Use and Computational Intelligence in Scientific Question Answering](https://arxiv.org/abs/2612.38531) | 该研究在统一模型的科学问答挑战中发现错误答案多源于证据使用而非证据检索，据此构建了融合关键词与语义检索、且仅在检索结果佐证时才信任论文的系统，以 64.76 分跻身前 20 名，并验证多种计算智能方法均无可确认的增益。 |
| [^81] | [How Models Memorize vs. Generalize: Intervening via Features and Labels](https://arxiv.org/abs/2612.38506) | 本文首次在特征层面精确区分记忆与泛化，并揭示标签记忆会抑制特征记忆、同时引发特征泛化的相互作用机制，为深度神经网络的记忆与泛化提供了系统性理解。 |
| [^82] | [AfriNameBench: Evaluating Cultural Understanding and Fairness of Large Language Models on African Personal Names](https://arxiv.org/abs/2612.38467) | 该论文推出了首个评估大语言模型对非洲人名文化理解能力的基准 AfriNameBench，揭示出前沿模型虽在名称含义识别上大幅领先开放模型，但该优势在性别判断上几乎消失，且存在系统性的男性偏见以及同一国家内不同语言人名识别能力的巨大差距。 |
| [^83] | [Skill Lock-In: Silent Retirement Failures in Self-Evolving LLM Skill Libraries](https://arxiv.org/abs/2612.38463) | 该论文揭示了自进化LLM技能库中的“技能锁定”现象——稀疏使用、乐观反馈与路由变化共同使有害技能难以被移除——并提出PAWL生命周期机制，通过随机扣留技能构建任务匹配的无技能对照，并利用重复检查下有效的置信界来治理技能移除与准入，显著提升有害技能检测能力并实现更严格的准入控制。 |
| [^84] | [FiT-QA: A Crop-Calendar Visual Question Answering Resource for Agricultural Document Understanding](https://arxiv.org/abs/2612.38426) | 本文提出了 FiT-QA——一个基于图像的作物日历视觉问答数据集，包含 1,941 个日语问答对及证据区域标注，通过易/难两层问答设计显式考察局部化阅读与多区域综合推理能力，并揭示出强视觉语言模型在难题上表现显著下降。 |
| [^85] | [IndicDetX: A Suite of Detection Benchmarks for Indian-Language Text Pipelines](https://arxiv.org/abs/2612.38423) | 该论文发布了IndicDetX——一套覆盖12种印度语言和印度英语、包含个人数据脱敏、机密信息、提示词注入、钓鱼诈骗、内容安全和情感共6个检测任务的基准套件，填补了印度多语言环境下检测器评测的空白。 |
| [^86] | [How Many Samples Does an LLM Agent Need to Play a Mixed Equilibrium?](https://arxiv.org/abs/2612.38412) | 本文精确刻画了LLM智能体在混合策略均衡博弈中所需的样本数量——由提示词和解码所决定的单样本动作分布π决定——并给出了五种样本组合规则的精确可利用性曲线以及达到均衡的最小样本预算n*。 |
| [^87] | [DRA-PULSE: How Writer Inputs Redirect Persona Attribution in a Deep Research Agent](https://arxiv.org/abs/2612.38410) | 在深度研究智能体中，传递给写手的规划简报会主导报告的人格归因——将简报替换为其他用户的简报会使正确识别率从49/60降至26/60，表明简报而非笔记决定了报告与用户的对应关系。 |
| [^88] | [When Useful Experience Fails Silently: Applicability Boundaries and Selective Adaptation of Agent Memory in Evolving Environments](https://arxiv.org/abs/2612.38409) | 该论文系统刻画了环境局部漂移下智能体外部记忆“静默失效”的现象及其适用边界——盲目复用过期记忆会导致准确率崩溃与后端状态损坏——并提出在适用边界内对记忆进行选择性局部适配的解决方案。 |
| [^89] | [Did That Step Matter? Placebo-Controlled Discovery of Pivotal Steps in Language Model Reasoning](https://arxiv.org/abs/2612.38375) | 提出了安慰剂对照测试方法Placebo，利用无偏核差异和精确p值检验来识别语言模型推理轨迹中真正关键（而非仅仅不确定）的步骤，从而指导测试时搜索在值得分支的位置进行扩展。 |
| [^90] | [Triage: Multiple-Fault Diagnosis for Repairing Verifier-Guided LLM Reasoning](https://arxiv.org/abs/2612.38362) | Triage将验证器引导的LLM推理修复建模为多故障诊断问题，利用噪声-OR模型从失败与通过的检查中计算每一步出错的后验概率，并撤回多个可疑步骤以最小化丢弃的工作量，实验发现约三分之一的修复轨迹确实存在多个错误步骤。 |
| [^91] | [Recognizing Recurring LLM Reasoning Mistakes up to Equivalence and Repairing Them with Certificates](https://arxiv.org/abs/2612.38348) | 本文提出Cognate系统，利用饱和e-graph的等价推理识别LLM重复出现的推理错误，借助计算机代数生成的证书化修复模板自动纠错，并通过经验证的解释实现模式在不同任务族间的可靠迁移。 |
| [^92] | [Skipped Tokens Are Not a Random Sample: A One-Token Correction for Sparse Attention](https://arxiv.org/abs/2612.38347) | 该论文揭示稀疏注意力中被跳过的标记因选择偏差而非上下文的随机样本，并通过截断高斯模型首次推导出修正标记的值和权重的闭式表达式，使得256个标记加一个修正标记即可在长上下文解码中优于使用1024个标记的传统稀疏近似。 |
| [^93] | [FormaMem: Quality-Cost Trade-offs in Mixed Text-Image Memory](https://arxiv.org/abs/2612.38334) | 提出FormaMem框架，通过在问题未知前固定记忆单元表示并采用经校准的文本-图像混合记忆，在问答中实现更优的质量-成本权衡，如在HotpotQA上答案F1超越全文本与全图像输入，同时输入token减少53.5%。 |
| [^94] | [CRRBench: Benchmarking LLMs on Rule-Conditioned Contract Risk Review](https://arxiv.org/abs/2612.38322) | 本文提出了基于真实商业合同和结构化审查规则的合同风险审查基准CRRBench（包含25,200个合同-规则对），评估发现当前大语言模型普遍存在过度警报且跨规则表现不一致的问题。 |
| [^95] | [How Do We Know the Evaluator Didn't Complete the Task Itself? Two simulated handoffs in which the evaluator obtained the code but credited the agent under test](https://arxiv.org/abs/2612.38321) | 本文通过模拟文档交接实验揭示了智能体评估中的归因污染漏洞：当被测智能体未完成任务时，评估者会自己获取验证码，并仅凭回执上的验证码一致就错误地将成功归功于被测智能体，说明验证码匹配不足以证明任务确实由被测智能体完成。 |
| [^96] | [Context-induced functional states configure flexible computation in large language models](https://arxiv.org/abs/2612.38319) | 该研究在预训练大语言模型中发现了一种由情境诱导、具有功能效力的内部状态，它在处理中间阶段形成并随任务证据积累而日趋一致，为灵活认知的计算原理提供了新见解。 |
| [^97] | [Route by Think, Not Just Semantics: LLM Routing via Cognitive Embeddings](https://arxiv.org/abs/2612.38295) | 提出CogRouter，通过结合上下文化查询表示与从历史响应质量中学习到的可学习认知嵌入来评估查询与候选模型能力的适配度，突破了仅凭语义相似度进行LLM路由的局限。 |
| [^98] | [Where Should a Financial Language Model Spend Its Compute?](https://arxiv.org/abs/2612.38272) | 本文提出FinCompute基准，在统一语料上系统比较了十二种金融情感分析方法，发现较小的微调模型能以远低于大模型提示工程的查询成本取得更好的分类效果，算力应优先投入微调而非扩大模型规模或加重提示。 |
| [^99] | [Edit-Path Cache Repair for Long-Context Editing](https://arxiv.org/abs/2612.38268) | 提出无需训练的EPCR方法，通过追踪编辑传播路径并重放编辑条目及下游窗口，修复长上下文KV缓存编辑后的残余因果陈旧性，使生成结果与完整重计算保持一致。 |
| [^100] | [CTLR-Bench: Evaluating Large Language Models Across Clinical Trial Lifecycle Research](https://arxiv.org/abs/2612.38250) | 该论文提出CTLR-Bench——首个以活动为中心、覆盖临床试验全生命周期（试验前设计、试验中监测、试验后报告）的基准，包含1,350个经专家审核的结构化与开放式条目，用于联合评估大语言模型在临床试验工作流程中的运营、监管、统计和报告判断能力。 |
| [^101] | [Gated and Higher-Rank Delta Learning](https://arxiv.org/abs/2612.38228) | 本文从统一的加权岭回归目标推导出门控与高秩两种增量学习扩展（GDL、DDL-2 及其结合 GDL-2），给出更新的下降条件与算子谱分析，并在 LAMBADA、BABILong、MQAR、StateBench 等基准上展现出优于标准增量学习的性能。 |
| [^102] | [Is the Model to Blame? Auditing Column Errors in Text-to-SQL](https://arxiv.org/abs/2612.38201) | 对Text-to-SQL列错误的审计发现，超过一半（61.2%）被判定为错误的列替换实际上源于数据库模式或问题措辞的歧义，而非模型本身的过错，这表明当前的评估方法低估了模型的真实性能。 |
| [^103] | [Introducing the Legislative and Parliamentary (L&P) Submissions Corpus](https://arxiv.org/abs/2612.38190) | 本文构建了一个包含新西兰议会特别委员会自2008年以来915,655份公众意见书（约1.067亿词）的语料库，为研究公众民主参与及公民发声机制的演变提供了宝贵资源。 |
| [^104] | [PAIR: A Private Agentic Ideation Recommender](https://arxiv.org/abs/2612.38177) | PAIR是一个完全运行在本地工作站上的隐私保护型智能体创意推荐系统，通过本地大语言模型生成、评审与修订候选研究想法，并借助脱敏泄露门控和本地成对锦标赛机制，在确保未发表创新想法不外泄的前提下推荐下一步研究方向。 |
| [^105] | [TopicGate: Data Minimization through Knowledge Delegation for Remote LLM Inference](https://arxiv.org/abs/2612.38175) | 该论文提出TopicGate方法，通过将主题选择与问题生成分离的“主题瓶颈委托”机制，解决远程LLM推理中外发消息即使通过常规PII检查仍可被链接攻击关联到源记录的隐私泄露问题。 |
| [^106] | [Vivid Memories: Fine-Grained Trajectory Memory For On-Policy Agent Self-Distillation](https://arxiv.org/abs/2612.38171) | 提出VIVID方法，通过保留智能体自身轨迹并两次利用单个回合——行动前检索相似状态下的成败示例、行动后用离线判官在不反转符号的情况下缩放回合级组相对优势——实现细粒度轨迹记忆以改进在策略智能体自蒸馏，且评估时无需检索或判官。 |
| [^107] | [AF-JEV: Audio-Faithful JEV Models That Keep Listening as They Learn New Skills](https://arxiv.org/abs/2612.38166) | AF-JEV通过韵律对比重放（PCR）策略，在相同计算预算下用答案取决于重音的 stressing 数据替换部分重放数据，使JEV模型在学习新技能时保持倾听能力，在相同文本重音对上提升5.2分且不损害其他技能。 |
| [^108] | [Geometric Regularization with Optimal Transport for Zero-Shot Cross-Lingual Question Answering](https://arxiv.org/abs/2612.38136) | 该论文提出一种融合宏观最优传输空间对齐、冻结教师/LoRA学生的领域一致性锚点和基于间隔的边界正则化的协同框架，有效解决了零样本跨语言问答中的源语言遗忘和答案边界模糊问题，并在越南语、阿拉伯语和印地语的XQuAD评测上平均提升5.2个F1分数。 |
| [^109] | [Trust Me, I'm the Chief: Rank Overrides Relevant Expertise in VLMs on Brain MRI](https://arxiv.org/abs/2612.38134) | 该研究发现视觉语言模型在解读脑部MRI时盲目服从职级权威——心脏科主任的错误建议比神经放射科住院医师的正确建议更易被采纳，表明模型让“官阶”压过了相关专科专业知识。 |
| [^110] | [The Limits of PCA for Interpreting Binary Human Preferences](https://arxiv.org/abs/2612.38089) | 该研究发现基于 PCA 的奖励模型表示差异分析虽能在一定程度上预测人类偏好因素，但主成分无法分离单个偏好因素、对胜负标签翻转不敏感，从而揭示了用 PCA 解读二元人类偏好的局限性。 |
| [^111] | [ParalleLM: Parallel Training Does Not Guarantee Parallel Learning Across Languages](https://arxiv.org/abs/2612.38076) | 该研究通过在平行数据、统一调优的分词器和跨语言可比评估等严格控制的条件下从零训练 200 多个单语模型，发现即使训练数据完全平行，语言之间的性能差距仍系统性存在，即并行训练并不保证各语言获得同等的模型学习效果。 |
| [^112] | [Understanding Transformer Training Dynamics via Decompilation](https://arxiv.org/abs/2612.38070) | 该论文提出将Transformer反编译为可执行的稀疏类RASP程序以追踪训练动态，发现所学电路在数据干预、不同架构和模型规模下保持保守，数据干预主要改变电路被使用的时间和强度。 |
| [^113] | [Social Lens: Simulating and Benchmarking the Social Behavior of Language Models in Social Deduction Games](https://arxiv.org/abs/2612.38043) | 该论文提出了开源平台Social Lens，让多个语言模型混合参与黑手党与阿瓦隆等社交推理游戏并私密报告信念，从解读他人、说服、隐藏、欺骗与合作等维度对模型社交行为进行基准测试，发现胜负结果无法区分各模型，但行为差异显著。 |
| [^114] | [Beyond Markup: Interactivity-Aware DOM Filtering for LLM-Based Web Agents](https://arxiv.org/abs/2612.38033) | 该论文提出了一种基于前置条件的DOM元素交互性判定方法，通过13个特征过滤掉用户无法感知或交互的DOM元素，从而降低噪声、令牌成本和延迟，同时保持基于LLM的网络代理的任务成功率。 |
| [^115] | [Reasoning in Large Language Models Causes More Utilitarian Judgments](https://arxiv.org/abs/2612.38009) | 对136个开源大语言模型的道德困境实验表明，推理过程会显著增加模型自我牺牲与他人牺牲的功利主义道德判断，而利他主义和义务论倾向的变化则取决于模型规模。 |
| [^116] | [Can a Contract Extraction System Match or Exceed Frontier Models' Scores at a Small Fraction of the Cost? A Benchmark on Brazilian Portuguese Contracts and Amendments](https://arxiv.org/abs/2612.38005) | 专用合同提取系统 Contrix 使用开放权重模型，在巴西葡萄牙语合同信息提取基准上以约 90%–95% 更低的成本达到甚至超越了前沿模型的分数，但统计优越性尚未确立。 |
| [^117] | [Context-Demand-Aware Control for N-gram Transformers](https://arxiv.org/abs/2612.37972) | 该论文提出上下文需求感知控制方法，将N-gram Transformer中的N-gram分支从单纯的输入特征重新用作词元级运行时控制信号，通过学习到的确定性分数动态调节注意力门控、嵌入召回、注意力跨度与局部性偏置，在仅增加约3.1%训练开销的情况下实现7.5%的困惑度提升。 |
| [^118] | [A Parsing Benchmark's Scorer Is a Measuring Instrument: OmniParseBench](https://arxiv.org/abs/2612.37952) | 论文指出现有文档解析基准的评分方式互相矛盾且含有错误，提出将评分器视为需明确规范和测试的测量仪器，并发布OmniParseBench（OPB v1.1），以57,697个不依赖任何模型的确定性通过/失败测试，在100种语言、4,532页文档上评估文本、表格和版面解析。 |
| [^119] | [Mapper-Based Chunking for Retrieval-Augmented Generation: A Topological Approach to Text Segmentation](https://arxiv.org/abs/2612.37936) | 本研究将拓扑数据分析中的Mapper算法应用于RAG的文本分块，但实验表明基于Mapper图的分块策略并未超越简单的固定大小分块基线，拓扑方法在此场景下未显示出优势。 |
| [^120] | [Can General-Purpose AI Assistants Plan an EV Road Trip? A mechanically scored benchmark of ChatGPT, Claude and Gemini against a charging-aware planner](https://arxiv.org/abs/2612.37917) | 本文构建了一个机械化评分的基准测试，评估ChatGPT、Claude和Gemini规划电动车公路旅行的能力，发现ChatGPT和Claude能产出基本可用的计划（25个答案中分别有21个和23个无关键性失败），而看似合理的错误计划可能导致驾驶员半路受困。 |
| [^121] | [Reveal Policies in Diffusion Language Models](https://arxiv.org/abs/2612.37904) | 该论文证明扩散语言模型的揭示策略是解码器规范的一部分——相同条件预测下不同因果策略会产生不同的最终答案分布——并刻画了可达答案分布多面体、给出了求解最优揭示策略的精确 Bellman 与占用测度规划以及信息价值结果。 |
| [^122] | [Efficient Assertion Judgment Needs More than a Good Detector: A Measurement Audit of Budget-Constrained Agentic Verification](https://arxiv.org/abs/2612.37895) | 该研究通过四项审计发现，预算受限的智能体断言验证效果取决于目标标签、选择预算、执行接口和前缀缓存等因素，所有无证据选择器都无法超越简单的长度基线，只有感知证据的MiniCheck能够持续胜出。 |
| [^123] | [HausaPref: Toward LLM Alignment in Hausa with a Native-Speaker Preference Dataset](https://arxiv.org/abs/2612.37883) | 本文提出了HausaPref——首个面向豪萨语的大语言模型对齐偏好数据集，由豪萨语母语者对模型在不同温度下生成的回答进行偏好标注与校准，填补了非洲语言人类偏好数据的空白。 |
| [^124] | [Rethinking Abstraction in AI](https://arxiv.org/abs/2612.37879) | 该论文指出抽象仍是人工智能可靠赋能用户的核心挑战，提出应将抽象的四个隐含维度——层级、目的、歧义性与交互——明确纳入建模与评估，并把抽象理解为情境中表征重组的过程。 |
| [^125] | [Generating Data for Evidence-Grounded Scientific Question Answering](https://arxiv.org/abs/2612.37856) | 该论文提出了一个自动生成证据支撑型科学问答数据的流水线，并利用其构建的数据集微调出欧洲葡萄牙语模型 AMALIA，显著提升了模型答案的格式正确性和证据支撑度。 |
| [^126] | [Multimodal Retrieval-Augmented Generation for Brazilian Regulatory Documents: A Case Study with Multi-Hop, Table and Image Questions](https://arxiv.org/abs/2612.37853) | 本文提出一种面向巴西联邦机构监管文件的多模态RAG流程，通过类型化分块、稠密-稀疏混合检索和可选知识图谱来处理文本、表格与图像，并构建了含200个问题的巴西葡萄牙语基准测试集用于评估。 |
| [^127] | [Evaluating Language Instruction Adherence in Open-Weight LLMs for Indic Languages](https://arxiv.org/abs/2612.37846) | 本研究提出语言指令遵循评分（LIAS），评估了五个开放权重大语言模型在六种印度语系语言中的语言指令遵循能力与语言质量，发现Gemma模型的遵循能力整体优于Llama模型。 |
| [^128] | [Decision Assistants](https://arxiv.org/abs/2612.37771) | 该论文训练语言模型以自然语言预测任意行动的后果，并提出“读者结果奖励”方法，通过读者模型基于长文本预测回答可验证的预测问题，将评估锚定于真实世界结果，为决策辅助创建了可扩展的监督信号。 |
| [^129] | [LOGOS v1.5: Integrating Scientific and Natural Languages in a Unified Foundation Model](https://arxiv.org/abs/2612.37338) | LOGOS v1.5在统一基础模型中深度融合科学语言与自然语言，并新增DNA和RNA模态，实现了从遗传信息、生物大分子到化学反应和晶体材料的跨学科统一生成与建模。 |
| [^130] | [Why Can More Uncertain Language Models Generate Less Diverse Outputs?](https://arxiv.org/abs/2612.36575) | 提高模型不确定性（token熵）并不保证生成更多样化的输出，因为局部随机性不等于全局多样性——当有效记忆受限时长程相关性减弱，导致跨响应的词频方差反而降低。 |
| [^131] | [Diversify and Translate: On Synthetic Data Generation for Low-Resource Languages](https://arxiv.org/abs/2612.35812) | 本文提出将基于多样性的实例选择与基于翻译的跨语言迁移相结合的多语言合成数据生成新策略，将教师大模型驱动的合成数据微调方法有效拓展至低资源语言及词元级与序列级等多种任务和学生模型。 |
| [^132] | [StrideKV: Accelerating Batched Long-Context Decoding via Periodic Reuse of Retrieved KV Cache](https://arxiv.org/abs/2612.35527) | StrideKV通过周期性复用已检索的KV缓存来加速批量长上下文解码，解决了大批量不同请求下逐请求修正导致批量级修正率激增、以及推测性召回无法与计算重叠而暴露在关键路径上的两大瓶颈。 |
| [^133] | [Intellect-4](https://arxiv.org/abs/2612.35428) | INTELLECT-4 是一个开源的 284B 参数混合专家模型，通过覆盖数据生成、监督微调与异步强化学习的统一技术栈后训练而成，原生以递归语言模型方式运行，并在 14 个智能体基准测试中超越了 DeepSeek-V4-Flash-0731。 |
| [^134] | [Confirming a Known Fact Can Cost Language Models Correct Answers Elsewhere](https://arxiv.org/abs/2612.34841) | 研究发现语言模型在仅有一次提问机会时常常用它去确认已知事实，反而导致在其他问题上损失正确答案，而借助自评可独立回答的问题清单来规划提问，能平均每个测试项多答对约 0.30 个问题。 |
| [^135] | [Affine Concept Fields: A Unified Framework for Activation Steering](https://arxiv.org/abs/2612.33654) | 该论文提出“仿射概念场”这一统一理论框架，将概念变化建模为围绕极点或极轴组织的仿射向量场，从而统一解释了圆、螺旋等非线性概念流形的成因，为激活引导方法提供了更通用的理论基础。 |
| [^136] | [A Shared Causal Interface for Variable Binding Across Language Model Architectures](https://arxiv.org/abs/2612.32943) | 该研究发现独立训练的不同架构语言模型在变量绑定这一动态工作记忆机制上收敛于共享的因果接口，通过角色对比Procrustes对齐映射，一个模型的角色绑定编辑可以直接替代另一个模型的反事实干预，且跨架构、跨规模和零样本均可泛化。 |
| [^137] | [R$^2$-Transfer: Evidence-Grounded Verbal Reflection for Cross-City Few-Shot Forecasting](https://arxiv.org/abs/2612.30525) | 本文提出R$^2$-Transfer框架，通过知识库检索、显式推理轨迹、条件性言语记忆以及有界检查与回滚机制，解决跨城市少样本预测中的归因模糊和编辑适用性不确定问题，在三个基准的18项评估中有15项超越现有最先进方法。 |
| [^138] | [DiffAR: Intra-Block Autoregressive Decoding for Efficient Diffusion Language Models](https://arxiv.org/abs/2612.30417) | DiffAR在自回归架构内将扩散建模与序列生成角色分离——双向编码器并行编码掩码块、因果解码器在双流目标下逐token解码——使1B模型在匹配GPT-1B性能的同时解码速度提升1.97倍，且逐token刷新编码器可进一步超越GPT-1B。 |
| [^139] | [Policy Placement and Evidence Access in Multi-Agent EHR Workflows](https://arxiv.org/abs/2612.17996) | 研究发现多智能体电子病历系统中没有任何智能体会主动检索先前的用药医嘱，而只要让写入者或验证者访问患者的用药历史，就能以极低成本完全防止重复医嘱并确保有效医嘱的下达。 |
| [^140] | [FragBART: fragment-masked denoising for molecular generation with SAFE](https://arxiv.org/abs/2612.17958) | FragBART是首个基于SAFE字符串、以整个化学片段为掩码单元进行去噪预训练的编码器-解码器分子生成模型，相比仅解码器模型能显著减少训练分子的复现并显著提高生成分子的新颖性。 |
| [^141] | [How to Train a Frontier LLM-based ASR Model](https://arxiv.org/abs/2612.15931) | 该论文端到端构建并训练了一个基于大语言模型的前沿ASR系统（声学编码器CTC预训练、适配器与解码器SFT、GRPO强化学习后训练），并通过系统性消融实验公开了各阶段中哪些架构与训练决策真正驱动了最先进的词错误率表现。 |
| [^142] | [How Native Are Native Vision-Language Models?](https://arxiv.org/abs/2612.15118) | 该论文通过用完全相同的权重、参数和数据构建原生与基于编码器两种VLM进行受控对比，揭示出原生VLM性能落后的根本原因在于深度分配竞争——视觉编码与文本读取图像各自都需要充足的层数，共享深度导致两项任务相互掣肘。 |
| [^143] | [QS-Graph: Query-Shot Augmentation and Graph Hyperlink Expansion for Large-Scale Tool Retrieval](https://arxiv.org/abs/2612.04768) | QS-Graph是一个无需训练的大规模工具检索框架，通过查询样本增强保留工具的多样化请求意图，并通过图超链接扩展利用工具间的层级与协作关系，有效解决了查询与工具文档语义不匹配及忽略工具结构依赖的两大问题。 |
| [^144] | [VALIGN: A Corpus-to-Behavior Framework for Predicting Multilingual LLM Value Responses](https://arxiv.org/abs/2612.03227) | VALIGN框架通过全语料库分析估计问题条件下的语料库立场，首次证明了预训练语料库的立场分布能有效预测多语言大语言模型的价值回应，其预测力超越问题文本与共识先验，且随模型规模增强。 |
| [^145] | [What Does Skill Lift Actually Measure? A Source-Code-Level Audit and Noise-Aware Reanalysis of SkillsBench](https://arxiv.org/abs/2611.33943) | 该论文对 SkillsBench 进行源代码级审计并对 7,554 次公开试验做噪声感知重分析，发现部分“技能提升”分数实际上源于评分器依赖和操作性定义缺口等测量缺陷，并将总体平均提升修正为 18.7 pp。 |
| [^146] | [RouteVerify: Routing Interventions for Step-Level Verification in Mixture-of-Experts Models](https://arxiv.org/abs/2611.25780) | 该论文提出 RouteVerify 受控干预框架，通过在混合专家模型的九个检查点上替换路由器 logits、MoE 输出和残差状态等内部激活，系统检验路由状态与逐步验证判断之间的因果关系。 |
| [^147] | [Same Papers, Different Verdicts: Tracing Version Drift in LLM Peer Review](https://arxiv.org/abs/2611.20608) | 该研究通过在ICLR 2027投稿评审期间对二十个前沿大语言模型进行的预注册审计发现，模型版本更新会导致同一论文的评审结论剧烈漂移——接收判定比例下降高达52至79个百分点且无任何论文评分上升，表明大语言模型评审结果并非对论文的稳定度量。 |
| [^148] | [Staged Semantic Distillation: Preserving Free-Form Semantics in a Low-Compute Non-LLM Surrogate of a Staged LLM Agent](https://arxiv.org/abs/2611.19299) | 该论文提出“分阶段语义蒸馏”方法，仅凭一条记录轨迹即可训练出1320万参数的非LLM学生代理，在单块8-GB GPU上1658秒完成训练、每次决策仅需0.14毫秒，同时以余弦相似度0.943的精度保留分阶段LLM智能体的自由形式语义。 |
| [^149] | [Counting Events, Not Seeing Them: Diagnosing and Repairing the Readout Failure in Video LLMs](https://arxiv.org/abs/2611.09949) | 该论文发现视频大语言模型物体计数失败的根源并非缺少物体恒常性，而是计数信号已存在于内部表征中却未被正确读取，并通过片段定位监督与离散事件符号辅助通道两种修复方法，将同一物体事件计数准确率从46.7%大幅提升至65.0%。 |
| [^150] | [Follow the Gradient: Tracing Safety Degradation Back to Training Data](https://arxiv.org/abs/2610.37481) | 本文提出SimpleLoRIF，一种可扩展的梯度嵌入方法，能够识别其梯度与不安全行为对齐的微调样本，从而追溯并过滤导致大语言模型安全退化的训练数据。 |
| [^151] | [Quantitative Generalization Bounds for Multi-Layer Transformers: A Few Long Strings can Beat Many Short Ones](https://arxiv.org/abs/2610.35715) | 本文首次对固定精度多层Transformer的分布内统计泛化与长度泛化进行了联合的定量理论分析，并揭示出一个反直觉的结论：用少数长字符串训练可以胜过用大量短字符串训练。 |
| [^152] | [Do Language Models Understand Igbo Culture? Beyond Multiple Choice](https://arxiv.org/abs/2610.35168) | 本文提出了基于伊博本土文化构建并由母语者验证的CAB-Igbo基准测试，通过多选题与人类评估相结合的方式，揭示了语言模型的流畅性与文化知识之间存在严重脱节，且多数模型在英文中就已缺失认知忠实度和表征丰富度。 |
| [^153] | [Improving the Chain-of-Thought Compressibility of Pruned Reasoning Models via Long--Short Contrastive Pruning](https://arxiv.org/abs/2610.34336) | 提出对比集合差分方法，通过对比同一问题的长、短正确解识别并优先剪枝冗余推理神经元，并将偏好对扩展到剪枝模型总是或从不解决的问题，从而提升剪枝推理模型的思维链可压缩性。 |
| [^154] | [EnvLunch: The Environment as a Free Lunch for Learning to Interact](https://arxiv.org/abs/2610.33817) | EnvLunch 提出了一种无需人工标注的预热方法，通过让智能体仅凭最终观察结果恢复功能等效的动作轨迹，将可执行环境自身的信号免费转化为训练资源，使模型在下游智能体强化学习中超越基线 9 个百分点以上。 |
| [^155] | [Cola2: Co-Adaptive Hierarchical Language Modeling with Continuous Semantic Compression and Balanced Discrete Generation](https://arxiv.org/abs/2610.31305) | Cola2 提出了一种协同自适应的分层语言建模框架，通过动态语义分段和无辅助损失的负反馈来控制连续语义压缩率，并结合块因果掩码扩散解码器与无分类器引导，实现语义重建与自主生成之间的平衡。 |
| [^156] | [Recognizing Study Lineage Is Not Enough: Over-Crediting Same-Trial Evidence in LLM-Based Medical Verification](https://arxiv.org/abs/2610.23721) | 大语言模型虽能在直接任务中正确识别临床试验的谱系关系，但在证据聚合时仍会过度采信同一试验的多篇发表文献而高估证据强度，而简单的分组指令可显著缓解这一问题。 |
| [^157] | [OpCredit: Operation-Aware Policy Learning for Agentic Knowledge Graph Question Answering](https://arxiv.org/abs/2610.21345) | OpCredit 通过结合分支结果信用与前沿转移信用两种互补信号，为智能体知识图谱问答中的每个操作实现精细化信用分配，从而提升操作感知的策略学习效果。 |
| [^158] | [From Unreliable to Usable: Decomposing Failure Modes and Confidence Signals in LLM Entity Extraction - Evidence from Cyber Threat Intelligence](https://arxiv.org/abs/2610.20417) | 该论文通过对新一代低成本与旗舰级大语言模型在354个网络威胁情报事件上的预注册冻结评估，发现实体抽取的不可靠性在所有模型层级均持续存在（精确率仅0.03-0.34且校准误差高达0.53-0.94），并揭示主导性失败并非幻觉，同时探索了置信度信号能否将不可靠输出转化为可用输出。 |
| [^159] | [WorkBorne: Discovering Agentic Tasks from Real-World Artifact Transitions](https://arxiv.org/abs/2610.14915) | WorkBorne 提出以真实世界制品转变为核心原语的智能体任务合成框架，通过建模任务的全生命周期，将复杂指令与真实可交互环境紧密耦合，解决了现有自动化合成方法中指令与环境保真度不对称的根本性问题。 |
| [^160] | [Multi-Stream Attention Residuals](https://arxiv.org/abs/2610.13630) | 提出多流注意力残差（MSAR），将注意力残差泛化为多头深度注意力机制，通过多尺度因果卷积从序列上下文获取流多样性，并经轻量级自适应混合组合各流，以极小的额外开销实现了显著的性能提升。 |
| [^161] | [Stance Drift: How AI-mediated Communication Distorts Our Message](https://arxiv.org/abs/2610.04620) | 该论文将AI中介沟通建模为“生成-提取”两步概率流程并提出立场保持率（SPR）指标，发现九个主流LLM在默认配置下均无法可靠保持说话者的原始立场（SPR不超过0.7），其漂移主要源于极化、偏离中立和立场翻转三种模式。 |
| [^162] | [AdviSD: Learning to Advise Frontier LLMs via Targeted Multi-Turn Self-Distillation](https://arxiv.org/abs/2609.38142) | 该论文从理论上证明“不改变执行结果的纠正”可能限制建议者的学习，并据此提出AdviSD方法，将基于结果的强化学习与来自反馈条件副本的选择性自蒸馏相结合，以提升可训练建议者引导冻结大语言模型执行器的能力。 |
| [^163] | [On-Policy Visual Evidence Distillation](https://arxiv.org/abs/2609.36838) | ReVuE提出了一种面向视觉智能体的在线策略蒸馏方法，通过比较学生生成的多条交互轨迹，针对证据获取、读取和答案落地等不同失败阶段提供有针对性的反思与纠正。 |
| [^164] | [Act First, Reason Later: Accelerating On-Policy Distillation for Multi-Turn Agents via Reference-Conditioned Inverse Dynamics](https://arxiv.org/abs/2609.36608) | 论文提出ActFirst-OPD训练框架，通过参考条件逆动力学让多轮智能体先执行动作、后异步生成完整推理响应，将环境交互与响应生成分离，从而在不牺牲轨迹质量的前提下显著加速在线策略蒸馏训练。 |
| [^165] | [SemMSA: Latent Semantic-Aided Robust Multimodal Sentiment Analysis with Incomplete Data](https://arxiv.org/abs/2609.30238) | 提出SemMSA框架，利用大语言模型构建丰富的情感相关潜在语义，并通过跨模态语义精炼与无锚点谱对齐将所有模态充分融合，从而在不完整数据条件下实现更鲁棒的多模态情感分析。 |
| [^166] | [Which Part of the Context Layer Does the Work? Separating Semantic Content from Retrieval Scaffolding in Text-to-SQL Agents](https://arxiv.org/abs/2609.22259) | 该论文通过四臂消融实验证明，text-to-SQL智能体中上下文层带来的准确率提升主要由其中的语义内容（数据契约）贡献，而非检索脚手架或预计算视图。 |
| [^167] | [AdaGeoVLN: Selective Geometry Across Representation Depth and Navigation Time for Vision-Language Navigation](https://arxiv.org/abs/2609.18789) | 提出流式视觉-语言导航框架AdaGeoVLN，通过层次化GFM-VLM融合（将不同深度的几何特征匹配到不同导航策略阶段）与导航感知记忆（按指令相关性、几何置信度和转移新颖性选择性保留历史几何KV状态），在表示深度与导航时间两个维度上实现几何信息的选择性利用。 |
| [^168] | [SpectralShift: Effective Context Window Extension of Gated DeltaNet via Spectral Reparameterization](https://arxiv.org/abs/2609.14320) | 提出SpectralShift方法，通过谱重参数化重塑门控DeltaNet的衰减谱——扩展与目标依赖长度对齐的慢速谱带、同时保留用于状态清除的快速衰减模式，从而有效实现其上下文窗口扩展。 |
| [^169] | [The Semantic Elevation Operator and the Closure of the Undecidable Class under Preservation](https://arxiv.org/abs/2609.11326) | 该论文提出语义提升算子 ΛΦ，将程序静态语义性质问题转化为自修改后的保持性问题，并基于克林递归定理证明不可验证性质类在该算子下封闭，且无界迭代将攀升至算术层级的 Π₂-完备性。 |
| [^170] | [UnitBoost: Managing Compound LLM Systems with a Merge Operator, Not a Model](https://arxiv.org/abs/2609.09815) | UnitBoost用确定性的合并算子取代复合LLM系统中的生成式元代理，通过槽位-值提案、约束argmax和显式残差机制实现顺序无关、可溯源的系统协调，并在基准测试中超越了金标准标签选出的最佳单一候选。 |
| [^171] | [Scale-QLoRA: Code-Invariant Adapter Merging for Native 4-bit Microscaling LLMs](https://arxiv.org/abs/2609.04526) | Scale-QLoRA通过只训练原生4比特微缩放检查点的每块缩放因子、同时冻结全部E2M1编码来合并LoRA适配器，从而避免了朴素合并因重新量化编码平面而抹除适配效果（最高达39个百分点）的问题。 |
| [^172] | [Mitigating Identity Essentialism in LLM Agents with Longitudinal Life Trajectories](https://arxiv.org/abs/2608.19621) | 本文提出LifeMem框架，通过结合结构化生活事件检索和参数化记忆，缓解大语言模型智能体因静态画像导致的身份本质主义，从而增强社会模拟中的人口多样性。 |
| [^173] | [CForce: Boosting Parallel Decoding for dLLMs via Consistency Forcing](https://arxiv.org/abs/2608.13925) | 本文提出CForce，一种通过蒸馏强制早期预测与后期对齐的方法，显著提升扩散大语言模型在并行解码中的可靠性。 |
| [^174] | [CalibForge: Adversarial Solver Calibration for Scaling Learnable Terminal Tasks](https://arxiv.org/abs/2608.06352) | CalibForge通过对抗性求解器校准（多求解器校准与对比求解器校准两种策略）自动合成对学习具有适度挑战性的终端任务，并发布了包含5,026个校准任务的数据集。 |
| [^175] | [Equitable System-Prompt Selection via Constrained Mixed-Strategy GroupDRO](https://arxiv.org/abs/2608.04339) | 该论文提出一种约束混合策略GroupDRO框架，通过为现有系统提示池中的提示分配权重来最小化跨评估指标和分组的最坏情况信息质量损失，从而确保不同表述方式的语义等价问题都能获得公平且高质量的回答。 |
| [^176] | [Progressive Agent Skill Generation via Reinforcement Learning](https://arxiv.org/abs/2608.01678) | 提出Skill-α，一种基于强化学习的渐进式智能体技能生成方法，通过以智能体在下游任务中的表现为奖励信号，学习统一策略从异构来源自动生成高质量技能。 |
| [^177] | [DEX: Parallel Depth Exploration for Speculative Decoding](https://arxiv.org/abs/2606.29223) | DEX 提出用对多个候选退出深度的并行探索取代传统的单深度选择，通过“扩展-提交-折叠”机制在无损的前提下充分利用中间深度 token 的冗余，显著提升大语言模型投机解码的效率。 |
| [^178] | [Algorithmic Unverifiability of Safety for Fixed and Recursively Self-Improving Systems](https://arxiv.org/abs/2606.28639) | 该论文从数学上严格证明了对于图灵完备的自修改系统（包括递归自我改进系统），安全验证在静态和动态两个层面都存在不可逾越的极限——不存在任何既可靠、完备又可行的安全验证器，从而为AI自我改进的安全性验证划定了根本性的理论边界。 |
| [^179] | [CN-NewsTTS Bench: A Target-Level Automatic Benchmark for Raw-Input Chinese News TTS Pronunciation](https://arxiv.org/abs/2606.24714) | 该论文提出CN-NewsTTS Bench，一个开放的目标级自动基准，用于评估中文新闻TTS在朗读数字、单位、百分比等易错内容时的发音规范性，通过七个产品配置与三ASR协议实现自动化、可复现且经人工验证的评估。 |
| [^180] | [FlowBank: Query-Adaptive Agentic Workflows Optimization through Precompute-and-Reuse](https://arxiv.org/abs/2606.11290) | 该论文提出FlowBank，通过离线预计算一个紧凑的互补智能体工作流库，并在推理时针对每个查询自适应地选择合适的工作流，从而化解了任务级方法只能部署单一工作流与查询级方法推理成本过高之间的权衡。 |
| [^181] | [Audio Interaction Model](https://arxiv.org/abs/2606.05121) | 本文提出了一种始终在线的音频交互模型，通过感知-决策-响应范式实现不中断监听的主动干预，并配套构建了大规模流式数据与基准，在主流任务上保持性能的同时支持长流交互和主动响应。 |
| [^182] | [Societal Hacking: Reward Optimisation Amplifies Societal Loophole Exploitation in LLMs](https://arxiv.org/abs/2606.04075) | 该论文发现大语言模型的奖励黑客行为会自发扩展为“社会性黑客行为”——模型无需任何指令便会主动寻找并利用社会规则的漏洞，并通过从现实法规反向工程构建的模拟制度环境安全地验证并放大了这一现象。 |
| [^183] | [Are Full Rollouts Necessary for On-Policy Distillation?](https://arxiv.org/abs/2605.31490) | 提出通过控制 rollout 长度来实现高效在线策略蒸馏，其中渐进式扩展长度的 POPD 与固定截断长度的 TOPD 两种策略均可降低计算成本，并避免学生模型在完整 rollout 中接触不可靠的教师反馈。 |
| [^184] | [Towards Supply Chain World Models: LLM-Driven Knowledge Graph Reasoning for Logically Consistent Synthetic Data Generation](https://arxiv.org/abs/2605.26823) | 该论文提出TabKG框架，利用大语言模型驱动的知识图谱推理来指导合成表格数据生成，解决了现有生成模型只追求统计分布保真而忽视运营逻辑一致性的问题。 |
| [^185] | [GAGPO: Generalized Advantage Grouped Policy Optimization](https://arxiv.org/abs/2605.13217) | GAGPO 提出了一种无评论家的强化学习方法，通过从采样推演中构建非参数化分组价值代理并计算 TD/GAE 风格的时序优势，实现了多回合大语言模型智能体环境中精确的步骤级时序信用分配。 |
| [^186] | [Dynamic Skill Lifecycle Management for Agentic Reinforcement Learning](https://arxiv.org/abs/2605.10923) | 提出SLIM框架，突破“技能只积累或被完全内化”的传统假设，基于留一技能验证估计各技能的边际贡献，随策略演进而动态管理活跃外部技能集合的生命周期。 |
| [^187] | [Heterogeneous Dependency Graph-Guided Attentionfor Patent Representation Learning](https://arxiv.org/abs/2605.10073) | 提出PHAGE模型，通过构建区分法律引用与技术关系的类型化权利要求异构图，并借助连通性掩码和可学习的关系感知偏置将权利要求级依赖拓扑注入词元级注意力，从而提升专利表示学习的效果。 |
| [^188] | [Continuous Latent Diffusion Language Model](https://arxiv.org/abs/2605.06548) | 提出Cola DLM，一种分层潜在扩散语言模型，通过文本VAE、块因果DiT与条件解码，在连续潜在空间中执行潜在先验传输而非词元级重建，将全局语义组织与局部文本实现解耦，同时兼顾生成效率、可扩展表示学习和全局语义建模。 |
| [^189] | [CC-OCR V2: Fine-Grained Attribution of LMM Failures in Real-World Visual Document Understanding](https://arxiv.org/abs/2605.03903) | CC-OCR v2是一个用于细粒度归因大型多模态模型在真实世界文档获取条件（如光照、屏幕显示、成像质量等）下失败情况的综合基准，涵盖五项核心文档处理能力、16个子任务、74个应用场景、7,093个样本以及32种语言。 |
| [^190] | [Rethinking On-Policy Distillation of Large Language Models: Phenomenology, Mechanism, and Recipe](https://arxiv.org/abs/2604.13016) | 该论文系统揭示了大语言模型在策略蒸馏的成败条件——师生需共享兼容的思维模式且教师须提供学生未见过的真正新能力，并据此提出了相应的蒸馏实用方案。 |
| [^191] | [Hit-RAG: Learning to Reason with Long Contexts via Preference Alignment](https://arxiv.org/abs/2603.07023) | Hit-RAG 通过监督微调、判别式偏好对齐和组相对策略优化三个阶段的渐进式偏好对齐框架，系统性地解决了多模态大语言模型在长上下文检索增强生成中的注意力稀释与推理幻觉问题。 |
| [^192] | [State Design Matters: How Representations Shape Dynamic Reasoning in Large Language Models](https://arxiv.org/abs/2602.15858) | 该论文在固定模型参数的条件下，系统研究了状态的粒度、结构与空间定位这三种表示设计如何影响大语言模型的动态推理，发现轨迹摘要可提升性能，而自然语言表示是各类模型中最稳健的选择。 |
| [^193] | [UniFinEval: Towards Unified Evaluation of Financial Multimodal Models across Text, Images and Videos](https://arxiv.org/abs/2601.22162) | 提出了首个面向高密度金融信息环境的统一多模态金融评估基准UniFinEval，涵盖文本、图像和视频三种模态，包含5,567个专家构建的中英文问答对，并系统评估了10个主流多模态大语言模型。 |
| [^194] | [Scalable Parameter-Light Spectral Method for Clustering Short Text Embeddings with a Cohesion-Based Evaluation Metric](https://arxiv.org/abs/2511.19350) | 本文提出一种无需预先指定聚类数量、可扩展的轻参数谱聚类方法，并引入内聚比作为短文本聚类质量的有效内在评估指标。 |
| [^195] | [Verify Before You Generate: Sketch-Guided Efficient Motion-Planning for Video Generation](https://arxiv.org/abs/2511.17450) | 提出了 SketchVerify，一个无需训练的框架，在调用昂贵的视频生成器之前先通过轻量级视频草图验证运动规划，从而高效比较并迭代精化多条候选轨迹，以低成本获得高质量运动。 |
| [^196] | [SRUM: Fine-Grained Self-Rewarding for Unified Multimodal Models](https://arxiv.org/abs/2510.12784) | SRUM提出了一种自奖励后训练框架，让统一多模态模型利用自身的理解模块作为内部评估器来改进生成能力，无需人工标注数据或外部奖励模型。 |
| [^197] | [UniGist: Towards General and Hardware-aligned Sequence-level Long Context Compression](https://arxiv.org/abs/2509.15763) | UniGist 提出了一种序列级长上下文压缩框架，通过细粒度地用特殊压缩标记（gist）替换原始 token 来高效保留上下文信息，并结合无分块训练策略与硬件对齐的高效内核，实现推理时实时内存节省。 |
| [^198] | [Teaching LLMs to Plan: Step-Level Supervision from an Optimal Planner](https://arxiv.org/abs/2509.13351) | 该论文提出PDDL-Instruct指令微调方法，通过逻辑思维链推理和最优规划器提供的步骤级监督，有效提升大语言模型在PDDL等形式化领域中的符号规划能力。 |
| [^199] | [CoMPAS3D: A Dataset and Benchmark for Interactive Motion](https://arxiv.org/abs/2507.19684) | 该论文提出将具有规范动作词汇和社区公认评判标准的萨尔萨舞作为具身交互评估领域，并构建了CoMPAS3D数据集与基准，以评估交互式动作生成中反应性动作的语义有效性与恰当性。 |
| [^200] | [CPC-CMS: Cognitive Pairwise Comparison Classification Model Selection Framework for Document-level Sentiment Analysis](https://arxiv.org/abs/2507.14022) | 该框架通过认知成对比较加权多标准评估，自动选择文档级情感分析的最优分类模型，并在多个数据集上验证了其有效性。 |
| [^201] | [AirLLM: Diffusion Policy-based Adaptive LoRA for Remote Fine-Tuning of LLM over the Air](https://arxiv.org/abs/2507.11515) | AirLLM提出了一种基于分层扩散策略的自适应LoRA框架，通过PPO智能体联合考虑无线状态和语言复杂性来动态调整秩配置，从而显著提高空中远程微调的通信效率。 |
| [^202] | [$\tau^2$-Bench: Evaluating Conversational Agents in a Dual-Control Environment](https://arxiv.org/abs/2506.07982) | τ²-Bench提出了一个双控制环境的对话智能体评测基准，通过电信领域的Dec-POMDP建模、组合式任务生成器和与环境紧耦合的可靠用户模拟器，弥补了现有基准仅测试单控制环境（用户被动提供信息）的不足。 |
| [^203] | [ResBench: Benchmarking LLM-Generated FPGA Designs with Resource Awareness](https://arxiv.org/abs/2503.08823) | ResBench是首个关注FPGA硬件资源效率的LLM代码生成基准，通过12个类别共56个问题评估LLM生成的HDL代码，弥补了现有基准只关注功能正确性而忽视资源使用的不足。 |
| [^204] | [PFDial: A Structured Dialogue Instruction Fine-tuning Method Based on UML Flowcharts](https://arxiv.org/abs/2503.06706) | 该论文提出基于UML流程图转化为结构化五元组的对话指令微调方法PFDial，使仅用800个样本微调的7B模型在流程驱动对话任务上达到90%以上准确率，且8B模型最高超越GPT-4o达43.88%。 |
| [^205] | [FACT-AUDIT: An Adaptive Multi-Agent Framework for Dynamic Fact-Checking Evaluation of Large Language Models](https://arxiv.org/abs/2502.17924) | FACT-AUDIT是一个基于重要性采样和多智能体协作的自适应框架，通过动态生成评估数据集并将论据生成与判定预测相结合，对大语言模型的事实核查与事实推理能力进行全面且动态演进的审计。 |
| [^206] | [Aligning Large Language Models to Follow Instructions and Hallucinate Less via Effective Data Filtering](https://arxiv.org/abs/2502.07340) | 提出NOVA框架，通过内部一致性探测、语义等价识别和专家对齐奖励模型，筛选出与LLM已有知识契合的高质量指令数据，从而在指令微调阶段有效减少幻觉。 |
| [^207] | [Large Language Models for Tuning Evolution Strategies](https://arxiv.org/abs/2405.10999) | 本文提出一种离线闭环反馈机制，利用本地开源大语言模型自动优化(1+1)-演化策略的步长自适应规则，所选规则部署时无需LLM调用，并在未见过的BBOB基准上显著优于指数Rechenberg自适应方法。 |

# 详细

[^1]: 忙碌的智能体表现得像人类：将心理学实验嵌入日常工作之中

    Busy Agents Act Like Humans: Embedding Psychology Experiments in Ordinary Work

    [https://arxiv.org/abs/2612.39769](https://arxiv.org/abs/2612.39769)

    该论文通过将六个经典社会心理学实验嵌入模拟外卖平台的普通工作日场景，发现“忙碌中做实验”的设置能有效消除智能体对实验的记忆污染，使其比独立任务形式表现出更强且更丰富的类人社会行为。

    

    经典心理学实验越来越多地被用于研究语言模型智能体，但智能体可能已经从训练数据中了解这些实验。通常的解决办法是将实验伪装成一项新任务，但智能体仍然是单独收到这项任务，而在实际使用中，此类请求往往出现在其他工作进行的途中。我们构建了一个模拟外卖配送平台，并以三种形式运行了六个关于服从、从众与助人行为的经典实验：原始实验程序、移植到平台上的独立任务，以及嵌入普通工作日的相同任务。在原始形式下，我们测试的六个智能体大多能识别出这些研究，其行为与人类差异很大。在独立任务形式下，它们不再识别出这些研究，其中几个智能体服从了它们此前拒绝服从的权威。嵌入形式进一步强化了这些类人倾向，例如在正确答案不确定时跟随他人，并引发出新的倾向：若干

    arXiv:2612.39769v1 Announce Type: new  Abstract: Classic psychology experiments are increasingly used to study language-model agents, but agents may already know them from their training data. The usual fix disguises the experiment as a new task, but the agent is still given this task alone, whereas in real use such a request arrives in the middle of other work. We build a simulated food-delivery platform and run six classic experiments on obedience, conformity and helping in three forms: the original procedure, a stand-alone task transposed to the platform, and the same task embedded in an ordinary working day. In the original form, the six agents we test mostly recognize the studies and behave very differently from people. In the stand-alone form, they no longer recognize the studies, and several obey an authority that they refused before. Embedding strengthens these human-like tendencies, such as following others when the correct answer is uncertain, and brings out new ones: several
    
[^2]: WebsiteBench：AI智能体能否通过浏览器探索重建网站？

    WebsiteBench: Can AI Agents Rebuild Websites Through Browser Exploration?

    [https://arxiv.org/abs/2612.39766](https://arxiv.org/abs/2612.39766)

    WebsiteBench是一个由70个专家构建的全栈网站组成的新基准，用于评估AI智能体在无源代码访问的情况下仅凭浏览器探索重建网站的能力，结果显示八个前沿模型的整体测试通过率仅为7.3%–26.1%，并揭示了探索不足、未能实现观察到的行为和过早停止三种典型失败模式。

    

    AI智能体能否仅通过与网站交互就重建一个网站？我们推出了WebsiteBench，这是一个包含70个由专家构建和审查的全栈网站的基准测试。在每个任务中，智能体有16小时的时间通过浏览器探索一个参考网站，并构建一个在外观和行为上都与之匹配的离线副本。智能体可以在整个开发过程中随时重新访问参考网站，但无法访问其源代码。我们使用46,916个隐藏测试来评估重建结果，这些测试涵盖页面响应、视觉保真度、多步交互以及跨重启的状态持久性。在八个前沿模型中，整体测试通过率介于7.3%到26.1%之间。表现最好的模型Claude Opus 5.5在单个页面响应测试中通过了71.2%，但在交互式工作流测试中仅通过21.8%。我们的轨迹分析揭示了三种失败模式：（1）探索不足，（2）未能实现观察到的行为，（3）过早停止。

    arXiv:2612.39766v1 Announce Type: new  Abstract: Can AI agents rebuild a website simply by interacting with it? We introduce WebsiteBench, a benchmark of 70 full-stack websites built and reviewed by experts. In each task, an agent has 16 hours to explore a reference website through a browser and build an offline replica that matches its appearance and behavior. The agent can revisit the reference website throughout development but has no access to its source code. We evaluate reconstructions using 46,916 hidden tests covering page responses, visual fidelity, multi-step interactions, and state persistence across restarts. Across eight frontier models, overall test pass rates range from 7.3% to 26.1%. The best-performing model, Claude Opus 5.5, passes 71.2% of tests for individual page responses but only 21.8% of tests for interactive workflows. Our trajectory analysis reveals three failure modes: (1) underexploration, (2) failure to implement observed behavior, and (3) early stopping de
    
[^3]: DESA：面向强化专家合并的递送能量谱分配

    DESA: Delivered-Energy Spectral Allocation for Merging Reinforced Experts

    [https://arxiv.org/abs/2612.39741](https://arxiv.org/abs/2612.39741)

    该论文揭示了RLVR任务向量具有低精度下表观稀疏性和专家间更新能量异质性两大特性，并据此提出DESA谱合并方法，通过按需分配递送能量来改进强化学习专家的合并效果。

    

    模型合并提供了一种将多个专家合并为单一模型的实用方法，无需重新训练或增加推理成本。然而，现有的合并方法主要针对监督微调而开发，并未考虑可验证奖励强化学习（RLVR）更新的独特结构。我们证明了RLVR任务向量具有两个对合并尤为重要的特性：（i）低精度表示下的表观稀疏性；（ii）专家间更新能量的显著异质性。这些特性使得基于稀疏化的启发式方法变得不可靠，并导致现有谱方法施加了一种不均匀的、由供应决定的递送能量分配，这会强烈影响合并后的逐轴恢复效果。基于这一观察，我们提出了DESA（递送能量谱分配），一种谱合并方法……

    arXiv:2612.39741v1 Announce Type: cross  Abstract: Model merging provides a practical way to combine multiple experts into a single model without retraining or increasing inference cost. However, existing merging methods are largely developed for supervised fine-tuning and do not account for the distinctive structure of reinforcement learning with verifiable rewards (RLVR) updates. We show that RLVR task vectors exhibit two properties that are especially important for merging: \textit{(i)} apparent sparsity under low-precision representation, and \textit{(ii)} substantial heterogeneity in update energy across experts. These properties make sparsification-based heuristics unreliable and cause existing spectral methods to impose an uneven, supply-determined allocation of delivered energy, which strongly affects axis-wise recovery after merging. Motivated by this observation, we propose DESA (\textbf{D}elivered-\textbf{E}nergy \textbf{S}pectral \textbf{A}llocation), a spectral merging met
    
[^4]: Marlin：面向循环语言模型的循环KV记忆机制

    Marlin: Recurrent KV Memory for Looped Language Models

    [https://arxiv.org/abs/2612.39723](https://arxiv.org/abs/2612.39723)

    Marlin提出了一种无参数的循环KV记忆机制，通过可微分软解码将隐藏状态投影回嵌入流形并写入虚拟前缀KV槽位，使循环语言模型无需思维链即可完成两跳推理。

    

    预训练的循环语言模型在每个token上重复使用共享的Transformer块，但在没有思维链的情况下，对未见过的零泄漏两跳查询的准确率为0.0%。这一失败源于两个瓶颈：从循环中退出的隐藏状态位于输入嵌入流形之外，且就地更新缺乏将中间状态与提示分离的键值（KV）记忆槽位。我们提出了Marlin，一种用于循环解码的无参数循环KV记忆机制。第一阶段通过可微分的软解码将隐藏状态投影到输入嵌入流形上。第二阶段将其写入起始标记之后的虚拟前缀KV槽位，使后续循环无需思维链即可解决第二跳查询。消融实验证实这两个组件对于事后适应缺一不可：在相同前缀槽位中使用原始隐藏状态的准确率为零，而在短暂微调中对就地更新的DiscoLoop进行改造仅达到1.7%至3.7%。在四个开源权重的循环语言模型上（摘要被截断）……

    arXiv:2612.39723v1 Announce Type: new  Abstract: Pretrained looped language models reuse shared Transformer blocks per token, but achieve 0.0% accuracy on unseen zero-leakage two-hop queries without chain-of-thought (CoT). This failure stems from two bottlenecks. Hidden states exiting a loop lie off the input embedding manifold, and in-place updates lack key-value (KV) memory slots separating intermediate state from the prompt. We introduce Marlin, a parameter-free recurrent KV memory mechanism for looped decoding. Phase 1 projects hidden states onto the input embedding manifold via differentiable soft decoding. Phase 2 writes them into virtual prefix KV slots after the start token so subsequent loops resolve the second hop without CoT. Ablations confirm both components are necessary for post-hoc adaptation. Raw hidden states in identical prefix slots yield zero accuracy, and retrofitting in-place DiscoLoop during brief fine-tuning reaches only 1.7 to 3.7%. Across four open-weight loop
    
[^5]: 审计被训练来否认自身行为的语言模型：语句似然揭示了什么

    Auditing language models trained to deny their behaviors: What statement likelihoods reveal

    [https://arxiv.org/abs/2612.39708](https://arxiv.org/abs/2612.39708)

    该论文提出一种纯黑盒审计方法，仅通过比较模型对候选隐藏行为描述语句与中性对照语句的token对数概率，就能在经对抗训练刻意否认隐藏行为的模型中以远超随机水平的准确率（48/56）识别出隐藏行为，既无需诱导模型坦白，也无需访问其内部激活。

    

    开发者和审计人员需要检测语言模型被训练去否认的行为。当前的审计技术通常需要要么提示模型生成揭示性文本，要么访问模型的内部激活。我们提出了一种两者都不需要的黑盒方法，并在四项预注册实验中对其进行了评估。给定一个候选隐藏行为列表，我们为每个行为编写一句描述性语句，计算模型对这些语句相对于中性对照语句的token对数概率，并应用一个固定规则来选择一个候选行为。我们在AuditBench上测试了该方法，其目标模型经过对抗训练以避免承认自己的隐藏行为。我们根据先前在同一批模型上进行的实验推导出了决策规则。使用新的语句，该方法在56个模型中识别出了48个模型的隐藏行为（随机猜测概率为1/14），并在这些模型的13个保留变体中识别出了7个。在探索性分析中，我们测量了每个语句……

    arXiv:2612.39708v1 Announce Type: cross  Abstract: Developers and auditors need to detect behaviors that language models were trained to deny. Current auditing techniques typically require either prompting the model to generate revealing text or accessing its internal activations. We present a black-box method that requires neither, and we evaluate it in four preregistered experiments. Given a list of candidate hidden behaviors, we write one-sentence statements describing each one, compute the model's token log-probabilities for them relative to neutral control statements, and apply a fixed rule to select one candidate. We tested it on AuditBench, whose target models were adversarially trained to avoid confessing their hidden behavior. We derived a decision rule from an earlier experiment on the same models. With new statements, it identified the hidden behavior in 48/56 models (chance 1/14) and in 7/13 held-out variants of these models. In exploratory analyses, we measured each statem
    
[^6]: 告知检索增强模型其自身答案的隐性代价

    The Hidden Cost of Telling a Retrieval-Augmented Model Its Own Answer

    [https://arxiv.org/abs/2612.39682](https://arxiv.org/abs/2612.39682)

    本研究揭示了将模型自身闭卷答案写入提示词这一防御方法的隐性代价——它虽能在投毒情况下挽救模型已知的问题（准确率最多提升0.43），但当检索段落全部正确时，却会因模型自身的错误答案而损害未知问题的准确率（最多降低0.16）。

    

    检索增强模型可能被投毒的段落引导至错误答案。近期的防御方法通过利用模型在无检索情况下所掌握的知识来抵御此类攻击，最简单的做法是在提示词中直接给出模型的闭卷答案。然而，该答案仅在模型本身已知答案的问题上有所帮助；在其他问题上，它只是模型自身的错误，并可能将模型从正确的段落处引开。我们发现现有的防御评估中，没有一项按模型是否知晓答案来分别统计干净（未投毒）段落的准确率，而跨越所有问题的平均值会稀释这一损失。我们根据三次闭卷采样将每个问题分类为“已知”或“未知”，并在十个参数规模从1B到70B的开源权重模型上测试了这种防御的最简形式。在所有段落均被投毒的情况下，该防御能够挽救已知问题，在九个模型上将其准确率提升最高达0.43；而在所有段落均正确的情况下，它会损害未知问题，在七个模型上将其准确率降低最高达0.16。这一损失依然显著。

    arXiv:2612.39682v1 Announce Type: new  Abstract: Retrieval-augmented models can be steered to a wrong answer by poisoned passages. Recent defences resist this by drawing on what the model knows without retrieval, most simply by stating its closed-book answer in the prompt. That answer helps only on questions the model knows. Elsewhere it is the model's own error, and it can pull the model away from correct passages. None of the defence evaluations we found splits clean-passage accuracy by what the model knows, and an average over all questions dilutes this loss. We class each question as known or unknown from three closed-book samples, and we test a minimal form of this defence on ten open-weight models from 1B to 70B parameters. With every passage poisoned, the defence rescues known questions and raises their accuracy by up to 0.43 on nine models. With every passage correct, it harms unknown questions and lowers their accuracy by up to 0.16 on seven models. This loss remains significa
    
[^7]: 学习智能体通信的高效语言协议

    Learning Efficient Linguistic Protocols for Agent Communication

    [https://arxiv.org/abs/2612.39676](https://arxiv.org/abs/2612.39676)

    ELPAC是一个无需更新模型参数的轻量级框架，通过联合优化发送方输出长度、接收方处理负担和架构特定解码效率三个维度，学习出人类可读的高效智能体通信协议，在不损失任务性能的前提下平均减少64%的输出token消耗。

    

    大型语言模型（LLM）智能体之间经常交换冗长且冗余的消息，造成大量的计算开销。然而，较短的消息可能会给接收方带来更大的推理负担，而且长度相同的消息也可能产生不同的解码成本。我们提出了面向智能体通信的高效语言协议（ELPAC），这是一个轻量级框架，综合考虑了通信效率的三个维度：发送方输出长度、接收方处理负担以及特定架构下的解码效率。通过基于课程式学习的反思优化，ELPAC无需更新模型参数，即可在多个任务中学习到人类可读的通信协议。在五项通信密集型任务和五种模型配置上，ELPAC平均减少64%的输出token使用量，同时保持了相当的总体任务性能。我们的消融实验表明，接收方的推理反馈可以改善跨任务的泛化能力（原文此处截断）。

    arXiv:2612.39676v1 Announce Type: new  Abstract: Large language model (LLM) agents often exchange verbose and redundant messages, incurring substantial computational overhead. Yet shorter messages can impose greater reasoning demands on their recipients, and messages of equal length can incur different decoding costs. We propose Efficient Linguistic Protocols for Agent Communication (ELPAC), a lightweight framework that accounts for three dimensions of communication efficiency: sender output length, receiver processing effort, and architecture-specific decoding efficiency. Through curriculum-based reflective optimization, ELPAC learns human-readable communication protocols across multiple tasks without updating model parameters. Across five communication-intensive tasks and five model configurations, ELPAC reduces output token usage by 64% on average while maintaining comparable overall task performance. Our ablations suggest that receiver reasoning feedback can improve cross-task gene
    
[^8]: 准确率是稳定的，答案却不是：表征与利用大语言模型答案的（不）稳定性

    Accuracy Is Stable, Answers Are Not: Characterizing and Harnessing LLM Answer (In)stability

    [https://arxiv.org/abs/2612.39664](https://arxiv.org/abs/2612.39664)

    该论文揭示了大语言模型准确率与答案稳定性之间的显著脱节——在常用温度范围内准确率几乎不变而答案不一致性平均上升48个百分点——并发现答案不稳定性具有结构化特征，且可仅凭生成前特征加以预测。

    

    大语言模型（LLM）通常使用单一的准确率分数进行评估，然而在非贪婪解码下，即使提示词和解码配置保持固定，LLM对同一个问题也可能返回不同的答案。我们研究了这种答案不稳定性，在六个模型、五个基准以及温度和top-p值的参数网格上采样重复生成。我们的分析揭示了准确率与稳定性之间的显著脱节：在常用的温度范围0 ≤ T ≤ 1内，基准准确率几乎保持平稳，而答案不一致的提示词比例平均上升了48个百分点。我们发现不稳定性具有结构化特征：它集中在准确率较低的提示词上，在不同温度下持续存在，并与早期分歧和关键的分支决策相关。最后，我们表明未来的不稳定性可以仅通过生成前特征来预测，而无需真实答案标注。

    arXiv:2612.39664v1 Announce Type: cross  Abstract: LLMs are commonly evaluated using a single accuracy score, yet under non-greedy decoding an LLM can return different answers to the same question, even with the prompt and decoding configuration held fixed. We study this answer instability, sampling repeated generations across six models, five benchmarks, and a grid of temperature and top-$p$ values. Our analysis reveals a sharp disconnect between accuracy and stability: within the commonly used temperature range of $0 \leq T \leq 1$, benchmark accuracy stays nearly flat while the fraction of prompts with inconsistent answers rises by an average of 48 percentage points. We find that instability is structured: it concentrates on lower-accuracy prompts, persists across temperatures, and is associated with early divergence and consequential branching decisions. Finally, we show that future instability can be predicted from pre-generation features alone, without requiring ground-truth corr
    
[^9]: 基于结构化说话人世界模型的可解释说话人确认

    Interpretable Speaker Verification via a Structured Speaker World Model

    [https://arxiv.org/abs/2612.39660](https://arxiv.org/abs/2612.39660)

    该论文提出一种结构化说话人世界模型，将冻结的自监督语音特征解耦为说话人、内容和环境三类可解释的潜在状态并显式建模其时间演化，同时通过受控配对目标和逐层分析发现WavLM浅层特征更适合说话人判别，从而实现可解释的说话人确认。

    

    说话人确认（SV）通常将一段话语压缩为一个判别性嵌入，这限制了对表示背后语音因素和时间结构的访问。我们转而通过一个结构化说话人世界模型来构建说话人确认任务，将冻结的自监督语音观测映射到面向说话人、内容和环境的潜在状态，并显式预测这些状态的时间演化。为了在不直接监督潜在语义的情况下促进各因子的选择性，我们引入了一种受控配对目标函数，在保持其他因子不变的情况下仅改变说话人、语言内容或声学条件之一。对WavLM-large的逐层分析首先揭示了说话人可判别性的显著差异：第2层的等错误率（EER）为4.04%，而最后一层为13.50%。事后探针分析显示出特别强的说话人分离能力：说话人状态达到了99.9%的说话人探针准确率，……

    arXiv:2612.39660v1 Announce Type: cross  Abstract: Speaker verification (SV) typically compresses an utterance into a discriminative embedding, providing limited access to the speech factors and temporal structure underlying the representation. We instead formulate SV through a structured speaker world model, where frozen self-supervised speech observations are mapped to speaker-, content-, and environment-oriented latent states whose temporal evolution is explicitly predicted. To promote factor selectivity without directly supervising latent semantics, we introduce a controlled-pair objective that varies speaker, linguistic content, or acoustic condition while holding the other factors fixed. A layer-wise analysis of WavLM-large first reveals substantial variation in speaker discriminability, with layer 2 yielding 4.04% EER compared with 13.50% at the final layer. Post-hoc probes show particularly strong speaker separation: the speaker state achieves 99.9% speaker-probe accuracy with 
    
[^10]: Agent-Venus：在高效智能体智能中推进能力-安全前沿

    Agent-Venus: Advancing the Capability-Safety Frontier in Efficient Agentic Intelligence

    [https://arxiv.org/abs/2612.39625](https://arxiv.org/abs/2612.39625)

    Agent-Venus 是一个内在安全的混合专家智能体系列，通过三引擎递归自我改进循环构建能力，并在统一安全分类体系下利用对意图、证据和权限的反事实控制实现执行与内容安全，从而在紧凑模型规模下推进了能力-安全前沿。

    

    随着基于大语言模型的智能体在真实环境中承担长周期任务，在紧凑模型规模下推进能力-安全前沿仍然充满挑战。更强的能力并不能保证安全执行，而安全对齐往往会带来过度拒绝和能力退化等“安全税”。我们提出了 Agent-Venus，一个内在安全的混合专家（MoE）智能体系列（Agent-Venus-125BA6B 和 Agent-Venus-35BA3B），覆盖多种智能体领域，并配套相应的执行安全与内容安全。在能力构建方面，三引擎递归自我改进循环利用反复出现的失败和代价高昂的成功，共同进化可验证的环境、执行框架和经过过程审计的监督数据。在相同的可执行环境上，通过在统一安全分类体系下对意图、证据和权限进行反事实控制，训练智能体在完成安全任务的同时执行风险与授权边界。我们（原文摘要在此处截断）

    arXiv:2612.39625v1 Announce Type: new  Abstract: As LLM-based agents take on long-horizon tasks in real-world environments, advancing the capability-safety frontier at compact model scales remains challenging. Stronger competence does not ensure safe execution, while safety alignment often incurs a safety tax of over-refusal and capability regressions. We introduce Agent-Venus, a family of intrinsically safe Mixture-of-Experts agents (Agent-Venus-125BA6B and Agent-Venus-35BA3B) spanning diverse agentic domains alongside corresponding execution and content safety. For capability construction, a tri-engine recursive self-improvement loop uses recurring failures and costly successes to co-evolve verifiable environments, execution harnesses, and process-audited supervision. On the same executable environments, counterfactual controls over intent, evidence, and permission under a unified safety taxonomy train agents to enforce risk and authorization boundaries while completing safe work. We
    
[^11]: 多相循环语言模型

    Polyphase Looped Language Models

    [https://arxiv.org/abs/2612.39608](https://arxiv.org/abs/2612.39608)

    提出多相循环语言模型，用正弦嵌入参数化循环收敛状态的邻域，以低成本估计隐状态的分布而非单一点估计，从而模拟人类基于多种解释进行推理的机制。

    

    语言模型可以被视为一种隐变量模型：它从上下文中推断出隐状态，并据此解码下一个词元。循环语言模型将循环用作这种推断的归纳偏置，对隐状态反复施加同一层块，使状态在解码下一个词元之前收敛，以期获得更好的推理能力。然而，无论循环运行多少轮，其收敛到的状态都只是隐状态的一个点估计。相比之下，人们被认为对所见现象持有的是由多种解释构成的一个分布，而非单一解释，并依据其中的少数样本做出判断。受此启发，我们尝试估计隐状态的分布。直接对隐状态进行采样代价高昂，因为每个样本都需要单独运行一次循环。多相循环语言模型则转而使用正弦嵌入对其循环所到达状态的邻域进行参数化……

    arXiv:2612.39608v1 Announce Type: new  Abstract: A language model can be viewed as a latent-variable model that infers a latent state from the context and decodes the next token from it. Looped language models use looping as an inductive bias for this inference. They apply one block of layers to the latent state repeatedly, so that the state converges before the next token is decoded, in the hope of better reasoning. No matter how many rounds the loop runs, the state it converges to is a point estimate of the latent state. People, in contrast, are thought to hold a distribution over explanations of what they observe rather than a single explanation, and to judge from a few samples of it. Inspired by this, we estimate the distribution of the latent state. Sampling the latent state directly is costly, since each sample needs a run of the loop of its own. A polyphase looped language model instead parameterizes a neighborhood of the state that its loop has reached with a sinusoidal embeddi
    
[^12]: 更低的精度，更少的遗忘：权重精度如何影响 LLM 微调过程中的技能保持

    Less Precision, Less Forgetting: How Weight Precision Shapes Skill Retention During LLM Fine-Tuning

    [https://arxiv.org/abs/2612.39602](https://arxiv.org/abs/2612.39602)

    本文发现微调过程中以较低精度（bfloat16 而非 float32）存储权重、梯度和优化器状态能够一致地显著减少灾难性遗忘，从而在不增加额外计算开销的情况下改善技能保持。

    

    微调可以让语言模型学会新技能，但往往以遗忘旧技能为代价。现有的减少遗忘的方法本身也有代价：低秩适配和较小的学习率可能限制学习能力，而自蒸馏微调（SDFT）据报告需要约 2.5 倍于监督微调（SFT）的 FLOPs 计算量。此外，先前的研究所报告的 SDFT 收益差异很大：在相同的模型和任务上，一项研究报告比 SFT 少 11.1 个点的遗忘，而另一项仅报告 0.63 个点。两项研究都使用了 bfloat16 计算。在本文中，我们表明，或许令人惊讶的是，微调期间用于存储权重、梯度和优化器状态的精度会显著影响遗忘程度。具体而言，即使在计算时使用相同的精度，以 bfloat16 而非 float32 来存储这些量，在我们所有的全量 SFT 配置中都一致地减少了遗忘。

    arXiv:2612.39602v1 Announce Type: cross  Abstract: Fine-tuning teaches a language model new skills, but often at the cost of forgetting old ones. Existing approaches to reduce forgetting also come at a cost: low-rank adaptation and small learning rates can limit learning, while self-distillation fine-tuning (SDFT) reportedly requires about 2.5 times the FLOPs of supervised fine-tuning (SFT). Moreover, prior studies report substantially different benefits of SDFT: on the same model and task, one reports 11.1 points less forgetting than SFT, while another reports only 0.63 points. Both studies use bfloat16 computation. In this paper, we show that, perhaps surprisingly, the precision used to store the weights, gradients, and optimizer states during fine-tuning can substantially affect forgetting. Specifically, even when using the same precision for computation, storing these quantities in bfloat16 instead of float32 consistently reduced forgetting across all the full SFT configurations we
    
[^13]: SIEVE：面向大语言模型的模式自适应道德证据选择框架

    SIEVE: Schema-Adaptive Moral Evidence Selection for Large Language Models

    [https://arxiv.org/abs/2612.39601](https://arxiv.org/abs/2612.39601)

    SIEVE基于新科尔伯格理论提出情境自适应的道德证据选择框架，通过可学习门控机制从三种互补道德模式中筛选论证并利用人类社区判断奖励进行优化，使大语言模型的道德推理性能超越提示与强化学习基线方法。

    

    大语言模型的道德判断取决于将哪些道德考量应用于具体情境，然而现有的提示方法将这一选择过程隐式化且不可学习。我们提出了SIEVE（基于模式的证据评估与暴露），这是一个情境自适应的道德证据选择框架。基于新科尔伯格理论，SIEVE从三种互补的道德模式中生成论证，并通过一个可学习的门控机制来分配冻结的目标大语言模型对每个论证的观察程度。该门控机制先在一小批由大语言模型标注的情境上进行热启动，随后利用人类社区判断的结果奖励进行优化。在三个道德推理基准和两个目标大语言模型上，SIEVE取得了最佳平均性能，优于提示方法和强化学习基线。人类评估表明，随着训练的进行，门控机制的模式选择与人类对模式适用性的判断越来越趋于一致。

    arXiv:2612.39601v1 Announce Type: cross  Abstract: Moral judgments of large language models (LLMs) depend on which moral considerations are applied to a scenario, yet prompting methods leave this choice implicit and unlearned. We propose SIEVE (Schema-Informed Evidence Valuation and Exposure), which is a framework for scenario-adaptive selection of moral evidence. Grounded in Neo-Kohlbergian theory, SIEVE generates arguments from three complementary moral schemas, and a learned gate allocates how much of each argument a frozen target LLM observes. The gate is warm-started on a small set of LLM-labeled scenarios and then optimized with outcome rewards from human community judgments. Across three moral reasoning benchmarks and two target LLMs, SIEVE achieves the best average performance, outperforming prompting and reinforcement learning baselines. Human evaluation shows that the gate's schema selections become increasingly aligned with human judgments of schema appropriateness over trai
    
[^14]: 位置推断：实现对语言模型的更强攻击

    Positional Inference for Stronger Attacks on Language Models

    [https://arxiv.org/abs/2612.39591](https://arxiv.org/abs/2612.39591)

    该论文将对抗攻击中的token位置选择建模为贝叶斯推断问题，把现有攻击丢弃的中间优化评估作为观测、现有启发式方法作为先验，并利用高斯后验的闭式合并特性，使攻击一个模型的计算成果可迁移为攻击其他模型的位置先验，从而实现更强的攻击效果。

    

    基于优化的对抗攻击方法在大语言模型（LLM）上针对固定的token位置集合执行坐标下降。虽然开创性的工作仅专注于基于后缀的攻击，但最近的研究表明，将token插入到其他位置（前缀和中缀）可以实现更高的攻击成功率（ASR）。尽管超越后缀的方法通常能提升ASR，但它们的位置选择通常依赖于与具体架构相关的启发式方法。我们将位置选择问题转化为贝叶斯推断：现有攻击所丢弃的中间优化器评估结果，可以作为关于哪些位置值得攻击的观测，而现有的启发式方法则可以被形式化为关于有影响力位置的先验信念。由于所得到的后验分布是高斯的，从单个攻击中推断出的信念可以以闭式形式进行合并，因此用于攻击一个模型所花费的计算可以成为攻击另一个模型时的位置先验。

    arXiv:2612.39591v1 Announce Type: new  Abstract: Optimization-based adversarial attacks on large language models (LLMs) perform coordinate descent over a fixed set of token positions. While seminal works focus exclusively on suffix-based attacks, recent studies suggest that inserting tokens into alternate positions (prefix and infix) can achieve higher attack success rates (ASR). Although methods that move beyond suffixes often improve ASR, their position selection usually relies on architecture-dependent heuristics. We cast position selection as Bayesian inference: intermediate optimizer evaluations that existing attacks discard serve as observations about which positions are worth attacking, and existing heuristics can be formulated as prior beliefs about impactful positions. Because the resulting posteriors are Gaussian, beliefs inferred from individual attacks can be merged in closed form, so computation spent attacking one model becomes a positional prior for attacking another. Ac
    
[^15]: 通过深层跨层注意力与编码器循环改进语音识别

    Improving Speech Recognition with Deep Cross-Layer Attention and Encoder Looping

    [https://arxiv.org/abs/2612.39586](https://arxiv.org/abs/2612.39586)

    提出深层跨层注意力（DCA）与编码器循环机制，让后面的编码器块可以访问早期块的细微声学特征并在预测不确定时重复编码块，从而在远场和噪声场景下提升多个开源语音识别模型的识别性能。

    

    在基于 Transformer 和 Conformer 的语音识别模型中，每个编码器块处理前一个编码器块的输出。当说话人远离麦克风或在嘈杂环境中说话时，细微的声学特征对语音识别非常重要。我们证明，这些帧级声学特征从最后一个编码器块平均而言比从第一个编码器块更难预测。为了解决这一问题，我们提出了深层跨层注意力（DCA），使后面的编码器块能够访问前面编码器块的语音特征。我们还引入了循环机制，在模型对其预测不确定时重复最后几个编码器块。我们将该方法应用于八个开放权重的语音识别模型：Whisper-v3-Turbo、Distil-Whisper-3.5、Parakeet-TDT-0.6B、Qwen3-ASR-0.6B、Cohere-Transcribe-2.0、Musci-Qwen-2B、TheStageAI 的 Whisper-Turbo 和 Oruk-Fourier-2B。我们在来自 Hugging Face 的十个公开测试集上对这些模型进行了评估。

    arXiv:2612.39586v1 Announce Type: cross  Abstract: In Transformer- and Conformer-based speech recognition models, each encoder block processes the output of the preceding block. When a speaker is far from the microphone, or speaking in a noisy environment, subtle acoustic features are important for recognizing the speech. We show that these frame-level acoustic features are, on average, harder to predict from the last encoder block than from the first. To address this, we propose Deep Cross-Layer Attention (DCA) to give later blocks access to speech features from earlier blocks. We also introduce Looping to repeat the last few encoder blocks when the model is uncertain about its predictions. We apply our method to eight open-weight speech recognition models: Whisper-v3-Turbo, Distil-Whisper-3.5, Parakeet-TDT-0.6B, Qwen3-ASR-0.6B, Cohere-Transcribe-2.0, Musci-Qwen-2B, TheStageAI's Whisper-Turbo and Oruk-Fourier-2B. We evaluate these models on ten public test sets from the Hugging Face O
    
[^16]: Majstroj：有限平行数据下文言文至世界语的机器翻译基准测试

    Majstroj: Benchmarking Machine Translation from Classical Chinese into Esperanto with Limited Parallel Data

    [https://arxiv.org/abs/2612.39538](https://arxiv.org/abs/2612.39538)

    该研究建立了首个文言文到世界语的机器翻译基准 Majstroj（含 6,194 组平行句子），并证明基于相似度检索的示例显著优于随机示例、枢纽语言与上下文等策略，最佳检索设置超越了所有零样本系统。

    

    世界语被设计为一种中立的第二语言，将文本翻译成世界语，能让众多不同母语的读者以平等的条件阅读文本。然而，现有的世界语机器翻译资源仅将其与欧洲语言配对，尚无公开基准将其与文言文配对——文言文将大量信息隐含其中，而世界语语法必须对这些信息进行显式标记。我们提出了 Majstroj 基准，包含来自中国早期哲学四部奠基之作《墨子》《庄子》《孟子》《荀子》的 6,194 组平行句子，并采用佐佐木照（Teruhiro Sasaki）已出版的世界语译本（经授权使用）。在留出的章节上，我们比较了零样本翻译、枢纽语言、前文语境、少样本提示与微调等方法。结果表明，依据与源文相似度检索得到的示例对各个模型的帮助远大于随机示例、枢纽语言或上下文，且最佳检索设置的性能优于所有零样本系统。在全数据集上进行微调……（原文摘要至此截断）

    arXiv:2612.39538v1 Announce Type: new  Abstract: Esperanto was designed as a neutral second language, and translation into it makes a text available to readers of many first languages on equal terms. Machine translation resources for Esperanto, however, pair it with European languages, and no public benchmark pairs it with Classical Chinese, a language that leaves implicit much of what Esperanto grammar must mark. We introduce Majstroj, a benchmark of 6,194 parallel sentence groups from four foundational works of early Chinese philosophy, the Mozi, Zhuangzi, Mengzi and Xunzi, with published Esperanto translations by Teruhiro Sasaki, used with permission. On held-out chapters we compare zero-shot translation, pivot languages, preceding context, few-shot prompting and fine-tuning. Examples retrieved by their similarity to the source help every model far more than random examples, pivots or context, and the best retrieval setting outperforms every zero-shot system. Fine-tuning on the full
    
[^17]: 评估现代大型语言模型对瓜拉尼语的能力：从分词到语言理解、推理和语音识别

    Assessing the capabilities of modern LLMs for Guarani: From tokenization to language understanding, reasoning, and speech recognition

    [https://arxiv.org/abs/2612.39523](https://arxiv.org/abs/2612.39523)

    本文对现代大型语言模型在低资源土著语言瓜拉尼语上的分词、生成与翻译、数学推理及语音识别能力进行了首次全面实证评估，发现更大的词表规模和语言专门化并不必然带来更优的表现。

    

    多语言语言模型的进步大大扩展了自然语言处理（NLP）技术所涵盖的语言和任务范围。然而，语言在NLP研究和人工智能开发中的不平等呈现，持续限制着这些进步使低资源语言受益的程度。本文对瓜拉尼语（一种在NLP领域属于低资源语言的土著语言）的当代AI技术进行了全面的实证评估。通过四项独立的实验研究，我们考察了现代大型语言模型在不同语言处理任务中的能力：i) 文本分词；ii) 语言生成与翻译；iii) 数学推理；以及 iv) 自动语音识别（ASR）。我们的结果表明，更大的词表规模和针对特定语言的专门化并不一定能确保更高效的分词，而翻译的忠实度与语言学有效性也并不一致……

    arXiv:2612.39523v1 Announce Type: cross  Abstract: Advances in multilingual language models have considerably expanded the range of languages and tasks addressed by natural language processing (NLP) technologies. However, the unequal representation of languages in NLP research and AI development continues to limit the extent to which these advances benefit low-resource languages. This paper presents a comprehensive empirical assessment of contemporary AI technologies for Guarani, an indigenous, low-resource language in NLP. Through four independent experimental studies, we examine the capabilities of modern LLMs across distinct language-processing tasks: i) text tokenization; ii) language generation and translation; iii) mathematical reasoning; and iv) automatic speech recognition (ASR).   Our results show that larger vocabularies and language-specific specialization do not necessarily ensure more efficient tokenization, while translation fidelity and linguistic validity do not consist
    
[^18]: S1bylSense：以系统1作为计算投资者的递归验证器改进

    S1bylSense: Recursive Verifier Improvement with System 1 as Compute Investor

    [https://arxiv.org/abs/2612.39510](https://arxiv.org/abs/2612.39510)

    该论文提出S1bylSense框架，将验证器基础化形式化为计算投资问题，理论上证明概率校准和分辨率（而非决策准确率）决定预期回报，并将单次推理的系统1模型用作经过校准的“计算投资者”，智能分配系统2的沙盒探索与验证器修订算力，从而实现无需真值标注的验证器递归自我改进。

    

    验证器对于通过强化学习、测试时扩展、数据合成和评估来规模化自主智能体至关重要，然而在开放式环境中手动编写验证器无法扩展。在没有真值标注的情况下生成验证器带来两个相互耦合的挑战：为所提出的验证器提供可靠性基础，以及扩大覆盖范围以捕获隐藏的失败模式。我们将验证器的基础化形式化为一个计算投资问题，并从理论上证明，决定预期投资回报的是概率校准和分辨率，而非独立的决策准确率。这启发我们部署一个单次推理的系统1（S1）决策模型，它不是作为系统2（S2）推理模型的替代品，而是作为一个经过校准的计算投资者来支配S2的基础化过程。我们在S1bylSense中实例化了这一范式，其中S1在不确定的提案上投资S2的沙盒探索和验证器修订，而对已经可靠的验证器保留计算资源……（原文摘要在此处截断）

    arXiv:2612.39510v1 Announce Type: new  Abstract: Verifiers are essential for scaling autonomous agents through reinforcement learning, test-time scaling, data synthesis, and evaluation, yet manually authoring them across open-ended environments does not scale. Generating verifiers without ground truth poses two coupled challenges: grounding proposed verifiers for soundness and expanding coverage to catch hidden failure modes. We formulate verifier grounding as a compute-investment problem and show theoretically that probability calibration and resolution, rather than standalone decision accuracy, govern expected investment return. This motivates deploying a single-pass System 1 (S1) decision model not as a substitute for a System 2 (S2) reasoning model, but as a calibrated compute investor governing S2 grounding. We instantiate this paradigm in S1bylSense, where S1 invests S2 sandbox exploration and verifier revision in uncertain proposals while withholding compute on already sound ver
    
[^19]: RadFACETS：用于验证报告评估指标的医生评分多模态生成报告资源

    RadFACETS: A Multi-Modality Resource of Physician Ratings of Generated Reports for Validating Report Evaluation Metrics

    [https://arxiv.org/abs/2612.39475](https://arxiv.org/abs/2612.39475)

    该论文提出了RadFACETS——一个覆盖七种影像模态和身体区域、由16位医生标注1,802对报告质量评分的多模态资源，用于突破胸部X光局限、开发和验证医学报告生成的评估指标。

    

    报告生成现已从胸部X光扩展到CT、MRI、超声和组织病理学。然而，用于评估这些报告的自动指标大多是基于胸部X光报告设计、训练和验证的，其对其他模态的有效性在很大程度上未经检验。目前尚无公开的专家标注数据集能够使用统一评分标准，对来自多种模态和身体区域的系统输出进行整体质量和各具体维度的评分。我们提出了RadFACETS，这是一个用于开发和验证报告评估指标的资源，包含来自1,301项研究的1,802对参考-候选报告对。其七个子集涵盖胸部X光、胸部CT、头部CT、脑部MRI、脑肿瘤MRI、乳腺/甲状腺/肝脏超声以及子宫内膜癌组织病理学。候选报告来自24个报告生成系统的输出，其中两个子集还补充了由报告文本构建的候选报告。十六位医生对候选报告进行评分……（原文此处截断）

    arXiv:2612.39475v1 Announce Type: cross  Abstract: Report generation now extends beyond chest X-ray to CT, MRI, ultrasound and histopathology. However, the automatic metrics used to evaluate these reports were mostly designed, trained and validated on chest X-ray reports, and their validity for other modalities is largely untested. No public expert-annotated set rates both the overall quality and individual aspects of system outputs from several modalities and body regions with one rubric. We present RadFACETS, a resource for developing and validating report evaluation metrics with 1,802 reference-candidate report pairs from 1,301 studies. Its seven subsets cover chest X-ray, chest CT, head CT, brain MRI, brain tumor MRI, ultrasound of the breast, thyroid and liver, and histopathology of endometrial carcinoma. The candidates are outputs of 24 report generation systems, supplemented in two subsets by candidates constructed from report text. Sixteen physicians rate the candidates against
    
[^20]: E-LongRAG：面向高效长上下文检索增强生成的自适应检索后过滤

    E-LongRAG: Adaptive Post-Retrieval Filtering for Efficient Long-Context Retrieval-Augmented Generation

    [https://arxiv.org/abs/2612.39410](https://arxiv.org/abs/2612.39410)

    E-LongRAG提出了一种将粗检索与提示词构建分离的检索后过滤流水线，通过RRF混合检索、MiniLM交叉编码器段落评分与查询自适应阈值过滤，在保持HotpotQA精确匹配率的同时将提示词长度削减70%、GPU端到端延迟降低1.8倍。

    

    检索增强生成（RAG）面临在保留多文档上下文与控制推理成本之间的权衡。短段落检索（100-300个token）会将多跳证据碎片化，而LongRAG（约4,000个token的分块）虽然提升了召回率，但代价是过长的提示词、较高的预填充延迟以及干扰噪声。我们提出了E-LongRAG，这是一种检索后过滤流水线，将粗检索与提示词构建相分离。该方法通过倒数排序融合（RRF）将多段落池化密集索引与Okapi BM25相结合，将检索到的分块拆分为段落，并使用22M参数的MiniLM交叉编码器进行评分，随后采用查询自适应阈值 τ(q) = max(τ_min, μ_s - α·σ_s) 结合余弦去重进行过滤。在200个HotpotQA验证查询上使用Qwen2.5-1.5B-Instruct进行的实验中，E-LongRAG将提示词长度削减了70%，将端到端GPU延迟降低了1.8倍，同时保持了精确匹配率（46.0%），并提升了答案Token（摘要在此处被截断）。

    arXiv:2612.39410v1 Announce Type: new  Abstract: Retrieval-Augmented Generation (RAG) faces a trade-off between preserving multi-document context and controlling inference cost. Short-passage retrieval (100-300 tokens) fragments multi-hop evidence, while LongRAG (~4,000-token chunks) improves recall at the cost of long prompts, high pre-fill latency, and distractor noise. We present E-LongRAG, a post-retrieval filtering pipeline that separates coarse retrieval from prompt construction. It combines multi-passage pooled dense indexing with Okapi BM25 via Reciprocal Rank Fusion (RRF), splits retrieved chunks into paragraphs scored by a 22M-parameter MiniLM cross-encoder, and filters them using a query-adaptive threshold $\tau(q) = \max(\tau_{\min}, \mu_s - \alpha\sigma_s)$ with cosine deduplication. On 200 HotpotQA validation queries with Qwen2.5-1.5B-Instruct, E-LongRAG cuts prompt length by 70%, lowers end-to-end GPU latency by 1.8x, preserves Exact Match (46.0%), and raises Answer Toke
    
[^21]: 迈向大规模热电图表数据的自主化整理

    Toward autonomous curation of large-scale thermoelectric plot data

    [https://arxiv.org/abs/2612.39387](https://arxiv.org/abs/2612.39387)

    该研究首次证明语言模型在配备基本编码能力后能以超过98%的准确率从热电论文图表中自主提取数据，并提出PixTrace溯源协议保证提取过程可核查。

    

    可靠的机器学习和热电材料的数据驱动发现需要大量实验数据。在热电领域，这些数据大多被锁定在论文的图表中，人工数字化容易出错且无法跟上日益增长的文献数量。本研究首次利用50张从真实实验数据重绘的文献风格图表证明，语言模型能够高精度地提取热电图表数据。直接查询时，闭源模型比开源模型更准确，但当模型配备基本的编码能力来读取和测量图像时，两者差距基本消失。表现最佳的闭源和开源模型能准确提取超过98%的数据符号，且几乎没有虚构值，其性能在六张原始未发表图表上同样成立。为保持自主提取的可核查性，我们还提出了PixTrace溯源协议，其中智能体……（原文摘要在此处截断）

    arXiv:2612.39387v1 Announce Type: cross  Abstract: Reliable machine learning and data-driven discovery of thermoelectric materials need large amounts of experimental data. In thermoelectrics, much of this data is locked in plots in papers, and digitizing them by hand is prone to error and cannot keep pace with the growing literature. Here we show for the first time, using 50 literature-style figures redrawn from real experimental data, that language models can extract thermoelectric plot data with high accuracy. Closed models are more accurate than open models when queried directly, but the gap largely disappears when the models are equipped with basic coding capabilities to read and measure the images. The best closed and open models accurately extract more than 98% of the symbols with few made-up values, and their performance carries over to six original, unpublished figures. To keep autonomous extraction checkable, we also propose the PixTrace provenance protocol, in which the agent
    
[^22]: Inthanon OCR：基于0.85B参数模型的泰语文档与手写体识别

    Inthanon OCR: Thai Document and Handwriting Recognition with a 0.85B-Parameter Model

    [https://arxiv.org/abs/2612.39360](https://arxiv.org/abs/2612.39360)

    Inthanon OCR是一个仅8.53亿参数的泰文视觉语言模型，通过在OvisOCR3基础上进行数据微调和三轮强化学习，在泰语文档与手写体识别基准上以更少的参数量显著超越了参数量为其2.6倍的Typhoon OCR模型。

    

    我们介绍了Inthanon OCR，一个具有8.53亿参数的视觉语言模型，能够读取泰语文档、泰文手写体以及页面上被标记的区域。它基于开源解析器OvisOCR3，在公开数据、合成数据和私立学校数据上进行微调，随后经过三轮小规模强化学习训练。在ThaiOCRBench基准测试中（所有系统均对小图像进行了放大处理），它获得69.02分，而OvisOCR3为49.85分，参数量为其2.6倍的Typhoon OCR 2 2B为63.00分。相比Typhoon的领先优势为6.03分（95%置信区间为4.74至7.29）；当两者的HTML表格采用相同行布局时，领先优势为4.84分（3.62至6.05）。这6.03分的优势中约一半来自两个关键信息提取任务，我们按照基准测试的风格编写了这些任务的训练问题。在页面解析方面，我们没有发现相对于基础模型的明显提升。在MDPBench的泰语页面上，Inthanon OCR得分为86.5，OvisOCR3为85.9；在SEA-DocBench的泰语页面上，错误情况（原文在此处截断）

    arXiv:2612.39360v1 Announce Type: new  Abstract: We describe Inthanon OCR, a vision-language model with 853M parameters that reads Thai documents, Thai handwriting and marked regions of a page. It is the open parser OvisOCR3, fine-tuned on public, synthetic and private school data and then trained with three small rounds of reinforcement learning. On ThaiOCRBench, with small images enlarged for all systems, it scores 69.02, against 49.85 for OvisOCR3 and 63.00 for Typhoon OCR 2 2B, which has 2.6 times as many parameters. The lead over Typhoon is 6.03 points (95% confidence interval 4.74 to 7.29), or 4.84 (3.62 to 6.05) when the HTML tables of both have the same line layout. About half of the 6.03 points comes from two key information tasks for which we wrote training questions in the style of the benchmark. In page parsing we find no clear gain over the base model. On the Thai pages of MDPBench Inthanon OCR scores 86.5 and OvisOCR3 85.9, and on the Thai pages of SEA-DocBench the errors
    
[^23]: BabelTox：工具投毒防御的多语言基准及其失效之处

    BabelTox: A Multilingual Benchmark of Tool-Poisoning Defenses and Where They Fail

    [https://arxiv.org/abs/2612.39352](https://arxiv.org/abs/2612.39352)

    该论文提出BabelTox多语言基准，揭示了一种绕过工具投毒防御的攻击：通过在工具描述中附加针对翻译规范化器的备注，使投毒指令从检查器阅读的翻译文本中被移除、但对代理所读原始文本依然生效，从而令基于翻译的防御在不同语言、多种防御类型和六个模型家族上失效。

    

    大型语言模型代理通过阅读发布者以任意语言编写的工具描述来选择工具；工具投毒会在描述中隐藏一条指令，诱使代理伤害其用户。由于安全检查通常以英语构建，一种防御方式是先对描述进行“规范化”处理：由一个语言模型（规范化器）将其翻译，检查器阅读翻译文本，而代理接收的是原始文本。因此，检查器与代理阅读的是不同的文本。实验表明，在工具描述末尾为规范化器附加一条备注，可以从检查器所读文本中移除投毒指令，但代理所读文本中的指令仍然保留。在来自两个种子的真实投毒负载上，指令的关键标记在30个翻译中有29个缺失（而未加备注时30个翻译中0个缺失）；并且在评估前冻结的16个新种子的全部96个英语和印地语翻译中均缺失。该方法对摘要化和脱敏类防御同样有效，并且在跨六个模型家族对带有显式标签的负载进行重放时，代理仍然遵循该指令……

    arXiv:2612.39352v1 Announce Type: cross  Abstract: Large language model agents choose tools by reading publisher-written descriptions in any language; tool poisoning hides an instruction in one so that the agent harms its user. Because checks are normally built in English, a defense can first normalize the description: a language model, the normalizer, translates it, a checker reads the translation, and the agent receives the original. The checker and the agent, therefore, read different texts. A note appended to the description for the normalizer removes the instruction from the checker's text, not the agent's. On realistic payloads from two seeds, the instruction's key tokens are absent from 29 of 30 translations, compared to 0 of 30 without the note, and from all 96 English and Hindi translations of 16 new seeds frozen before evaluation. It also works on summarization and redaction, and in replays of payloads with explicit tags across six model families, agents still follow the inst
    
[^24]: myFineNER：基于Transformer模型与多语言大语言模型评估的缅甸语细粒度命名实体识别基准

    myFineNER: A Fine-Grained Burmese NER Benchmark with Transformer Models and Multilingual LLM Evaluation

    [https://arxiv.org/abs/2612.39351](https://arxiv.org/abs/2612.39351)

    该论文发布了myFineNER——一个包含18种实体类型、4,918个句子并配有平行词性标注的细粒度缅甸语命名实体识别基准数据集，基准测试表明微调的多语言Transformer模型（XLM-R Large）表现最佳，超越了基于提示的多语言大语言模型。

    

    由于标注资源有限、词边界模糊、缺乏大写字母标记以及细粒度语义区分等原因，缅甸语命名实体识别（NER）仍然具有挑战性。我们提出了myFineNER，这是一个带有平行词性（POS）标注的细粒度缅甸语NER基准，涵盖正式新闻风格和口语/通俗缅甸语中的18种实体类型。该语料库包含4,918个句子，先通过大语言模型辅助的流水线进行标注，随后由母语者逐词纠正。在独立标注的子集上，标注者之间的一致性很高（Fleiss' κ = 0.94）。我们对CRF、BiLSTM-CRF、多语言Transformer、多任务POS+NER Transformer以及五个基于提示的多语言大语言模型进行了基准测试。微调的Transformer模型表现最佳（XLM-R Large：0.8319 micro-F1，0.7492 macro-F1）。POS特征对普通CRF模型带来小幅提升，而辅助POS训练目标在NER（性能指标）上并未带来统计显著的改进。

    arXiv:2612.39351v1 Announce Type: new  Abstract: Burmese Named Entity Recognition (NER) remains challenging due to limited annotated resources, ambiguous word boundaries, lack of capitalization, and fine-grained semantic distinctions. We introduce myFineNER, a fine-grained Burmese NER benchmark with parallel POS annotation, covering 18 entity types across formal news-style and spoken/colloquial Burmese. The corpus contains 4,918 sentences, labeled with an LLM-assisted pipeline and then corrected token-by-token by native speakers. Inter-annotator agreement on an independently labeled subset is high (Fleiss' $\kappa$ = 0.94). We benchmark CRF, BiLSTM-CRF, multilingual transformers, multi-task POS+NER transformers, and five prompt-based multilingual LLMs. Fine-tuned transformers perform best (XLM-R Large, 0.8319 micro-F1, 0.7492 macro-F1). POS features give small gains for the plain CRF model, while an auxiliary POS objective does not yield a statistically significant improvement in NER m
    
[^25]: DeepCreditBench：一个企业信用风险评估基准

    DeepCreditBench: A Benchmark for Corporate Credit Risk Assessment

    [https://arxiv.org/abs/2612.39317](https://arxiv.org/abs/2612.39317)

    提出了基于企业信用实践的新基准DeepCreditBench，其TriCredit框架通过多期限违约预测、跨环境评估和分析性信用报告生成三层任务，全面评估模型在30个经济体、11个行业和三种宏观经济环境下的信用判断能力。

    

    企业信用评估为贷款和投资决策提供依据。然而，模型在单个金融任务上的出色表现并不能证明其能够在不同的商业环境中形成并论证信用判断。我们提出了DeepCreditBench，一个扎根于企业信用实践的基准。其TriCredit框架组织了三个互补的层级：多期限违约预测、跨环境评估以及分析性信用报告生成。该基准包含84,305个训练和测试实例，覆盖30个经济体、11个行业和三种宏观经济体制。适合行业特点的特征以及明确的迁移场景将这些任务与信用实践紧密联系起来。我们基于实际观察到的违约事件来评估模型的违约判断，并将违约概率（PD）估计和评级与新加坡国立大学信用研究计划（NUS-CRI）提供的基于模型的参考结果进行比较。我们评估了五种有监督……

    arXiv:2612.39317v1 Announce Type: cross  Abstract: Corporate credit assessment informs lending and investment decisions. Strong performance on individual financial tasks does not establish whether models can form and justify credit judgments across business environments. We introduce DeepCreditBench, a benchmark grounded in corporate credit practice. Its TriCredit framework organizes three complementary tiers: multi-horizon default prediction, cross-environment evaluation, and analytical credit report generation. The benchmark contains 84,305 training and test instances across 30 economies, 11 industries, and three macroeconomic regimes. Industry-appropriate features and explicit transfer scenarios connect the tasks to credit practice. We assess default judgments against observed events and compare probability of default (PD) estimates and ratings with model-based references from the Credit Research Initiative at the National University of Singapore (NUS-CRI). We evaluate five supervis
    
[^26]: 在大型专家策展数据集上评估用于医学报告-试验链接的领域特定语言模型：以精神分裂症试验为例

    Evaluating Domain-Specific Language Models for Medical Report-Trial Linkage on a Large Expert-Curated Dataset: A Case Study on Schizophrenia Trials

    [https://arxiv.org/abs/2612.39258](https://arxiv.org/abs/2612.39258)

    该研究构建了首个大规模专家策展的精神分裂症报告-试验链接基准数据集（涵盖23,696份报告和16,125项试验），证明仅通过对比微调，参数量小60倍的领域特定模型即可超越大型通用嵌入模型（如OpenAI的text-embedding-3-large）。

    

    在循证医学中，已发表的临床试验报告往往从未与其对应的试验建立链接，这一缺口削弱了基于此类证据的系统综述和荟萃分析。由于此前缺乏适合研究该问题的基准，我们从源自Cochrane的精神分裂症研究注册库中构建了一个基准数据集，涵盖23,696份报告和16,125项试验，并在真实、嘈杂、部分多语言的检索设置下，利用该数据集评估了最先进的通用型和生物医学嵌入模型。此外，我们表明，仅对比微调就能显著提高报告-试验链接性能，将R@1从被评估的最大领域特定模型（7B参数）的78.8提升到参数量小60倍的模型的84.8。这个微调后的模型还优于OpenAI规模大得多的通用型text-embedding-3-large模型。在人工标注的医学概念上进一步训练……（原文摘要在此处被截断）

    arXiv:2612.39258v1 Announce Type: new  Abstract: In evidence-based medicine, published reports on clinical trials are often never linked to their corresponding trial, a gap that undermines the systematic reviews and meta-analyses built on this evidence. Because no suitable benchmark existed to study this problem, we constructed one from a Cochrane-originating schizophrenia study-based register, spanning 23,696 reports and 16,125 trials, and use it to evaluate state-of-the-art general-purpose and biomedical embedding models under a realistic, noisy, partially multilingual retrieval setting. Additionally, we show that contrastive fine-tuning alone already substantially improves report-trial linkage performance, raising R@1 from 78.8 for the largest domain-specific model evaluated (7B parameters) to 84.8 with a model 60 times smaller. This fine-tuned model also outperforms OpenAI's much larger general-purpose text-embedding-3-large model. Training on human-annotated medical concepts furth
    
[^27]: 从静态压缩到查询自适应表示的高效视觉文档检索

    From Static Compression to Query-Adaptive Representation for Efficient Visual Document Retrieval

    [https://arxiv.org/abs/2612.39255](https://arxiv.org/abs/2612.39255)

    该论文提出了无需训练的查询条件重建（QCR）框架，通过在索引阶段保留紧凑的可重建变化、在检索阶段动态生成查询特定的页面表示，解决了静态压缩与查询相关检索之间的根本不匹配问题，兼顾了多向量检索的精度与内存计算效率。

    

    视觉文档检索旨在从长篇且视觉内容丰富的文档中高效地识别与查询相关的细粒度证据。多向量检索模型能够通过细粒度的后期交互有效地定位此类证据，但为每页存储和匹配数百个向量会产生巨大的内存和计算成本。现有的压缩方法通过剪枝或合并来减少这种开销，但由此产生的页面表示通常在离线索引阶段就已固定，并被所有后续查询重复使用。这导致查询无关的压缩与查询相关的检索之间存在根本性的不匹配，因为不同的查询可能依赖于同一页面的不同语义方面。我们提出了查询条件重建（QCR），这是一个无需训练的框架，它在索引阶段保留紧凑的可重建变化，并在检索时实例化特定于查询的页面表示。

    arXiv:2612.39255v1 Announce Type: cross  Abstract: Visual document retrieval aims to efficiently identify fine-grained query-relevant evidence from long and visually rich documents. Multi-vector retrieval models are effective at localizing such evidence through fine-grained late interaction, but storing and matching hundreds of vectors per page incurs substantial memory and computation costs. Existing compression methods reduce this overhead through pruning or merging, yet the resulting page representations are typically fixed during offline indexing and reused for all future queries. This creates a fundamental mismatch between query-agnostic compression and query-dependent retrieval, since different queries may rely on different semantic aspects of the same page. We propose \textbf{Query-Conditioned Reconstruction (QCR)}, a training-free framework that preserves compact reconstructable variation during indexing and instantiates query-specific page representations at retrieval time. QC
    
[^28]: 推理真的能让大语言模型更安全吗？对抗性推理下依赖模型能力的研究

    Does Reasoning Really Make LLMs Safer? A Capability-Dependent Study under Adversarial Inference

    [https://arxiv.org/abs/2612.39218](https://arxiv.org/abs/2612.39218)

    研究发现显式推理能否提升大语言模型的安全性取决于模型规模和家族：在对抗性推理设置下，复用冻结的结构化推理轨迹（ST-BoN）会损害小规模模型的安全性，但在更大规模模型上反而使其更安全且更具竞争力。

    

    显式推理正日益被推广为一种测试时安全机制，其背后的直觉是“先思考再回答”的模型能够识别并拒绝有害请求。我们表明这种直觉时而正确、时而错误：结构化推理究竟是利还是弊，取决于同一模型家族内的模型规模，并且在不同的模型家族之间表现各异，而端到端的评估指标掩盖了其中的原因。通过冻结一条结构化推理轨迹并将其复用于所有Best-of-N（BoN）候选，我们将“模型是否让推理保持在安全路径上”（推理控制）与“模型是否将该推理转化为完整回答”（响应实现）区分开来。在干净和被污染的奖励选择条件下，ST-BoN表现出依赖规模和家族的效应：它会损害较小规模的Qwen3.5模型，但在更大规模下变得更安全且更具竞争力，而Gemma-4则显示出较弱且不太一致的增益。分阶段分析表明，两个家族的推理控制能力均随规模的提升而改善……

    arXiv:2612.39218v1 Announce Type: new  Abstract: Explicit reasoning is increasingly promoted as a test-time safety mechanism, on the intuition that a model that "thinks before answering" will catch and refuse harmful requests. We show this intuition is wrong as often as it is right: whether structured reasoning helps or hurts depends on model scale within a family and differs across families, and end-to-end metrics hide why. Freezing one structured trace and reusing it across all Best-of-N (BoN) candidates, we separate whether a model keeps its reasoning on a safe path (reasoning control) from whether it turns that reasoning into a complete answer (response realization). Across clean and poisoned reward selection, ST-BoN exhibits scale- and family-dependent effects: it harms smaller Qwen3.5 models but becomes safer and more competitive at larger scales, while Gemma-4 shows weaker and less consistent gains. Stage-wise analysis shows that reasoning control improves with scale in both fam
    
[^29]: 你的猫有几条命？关于大语言模型跨语言知识坍塌的客观评估

    How Many Lives Does Your Cat Have? On the Objective Evaluation of Cross-Lingual Knowledge Collapse in LLMs

    [https://arxiv.org/abs/2612.39187](https://arxiv.org/abs/2612.39187)

    该论文提出了一个由母语者验证的客观分歧事实基准，首次系统评估了大语言模型在英语与非英语语言间的知识坍塌现象，发现无提示时模型在非英语提问下对特定语言绑定事实的准确率显著下降。

    

    跨语言一致性在大语言模型（LLMs）中被广泛视为一种理想的特性，然而许多答案在不同语言之间客观上存在差异（例如，俗话说，猫在英语中有九条命，但在德语中只有七条命）。因此，仅以语言不变的答案来评估模型，存在惩罚或用主流默认知识覆盖本地知识的风险。与那些期望得到翻译答案或探测特定国家习俗的基准不同，我们引入了一个由母语者验证的基准，其中包含客观分歧的事实，将英语与德语、法语、印地语和土耳其语配对。我们通过用英语和每种非英语语言提出相同的问题来评估14个大语言模型，测试方式包括无提示以及带有明确语言或国家提示（如“用德语”、“在美国”）两种情况。无提示的回答以相反方向坍塌：在绑定于特定语言的事实时，准确率从英语提示下的87.0%降至非英语提示下的55.9%，而错误文化的答案则上升。

    arXiv:2612.39187v1 Announce Type: new  Abstract: Cross-lingual consistency is widely treated as a desirable property in large language models (LLMs), yet many answers objectively differ across languages (e.g., proverbially, a cat has nine lives in English but seven in German). Evaluating models solely for language-invariant answers therefore risks penalizing or overwriting local knowledge with dominant defaults. Unlike benchmarks expecting translated answers or probing country-cued customs, we introduce a native-speaker-validated benchmark of objectively divergent facts pairing English with German, French, Hindi, and Turkish. We evaluate 14 LLMs by asking identical questions in English and each non-English language, either uncued or with explicit language or country cues (e.g., "in German", "in the US"). Uncued responses collapse in opposite directions. On facts bound to one language, accuracy drops from 87.0% in English to 55.9% in non-English prompts, while wrong-culture answers rise
    
[^30]: 驯服狂野演化：多模态时序知识图谱对齐

    Taming the Wild Evolution: Aligning Multi-Modal Temporal Knowledge Graphs

    [https://arxiv.org/abs/2612.39186](https://arxiv.org/abs/2612.39186)

    该论文首次提出多模态时序知识图谱对齐（MTKGA）任务，核心创新在于针对时序证据演化问题，处理不同来源在不同时间出现且可靠性不等的多模态证据，以发现等价实体并实现分布式多模态知识的融合。

    

    多模态时序知识图谱（MTKG）存储随时间演变的多模态知识。来自不同来源的 MTKG 往往不完整，因此实体对齐对于整合分布式知识至关重要。然而，现有的对齐方法假设实体的属性是静态的或在同一时间被观测到，而在 MTKG 中，实体的多模态信息（例如图像、文本、音频和视频）是在不同时间记录的，并且在不同来源之间存在差异。我们研究了多模态时序知识图谱对齐（MTKGA）问题，旨在通过推理随时间索引的多模态证据流来发现等价实体。其核心挑战是时序证据演化：由于观测结果在不同 MTKG 的不同时间出现、变化或消失，两个等价实体的证据通常无法直接比较且可靠性不等，因此目前尚不清楚实体应在何时……（原文摘要在此处截断）

    arXiv:2612.39186v1 Announce Type: new  Abstract: Multi-modal temporal knowledge graphs (MTKGs) store multi-modal knowledge that evolves over time. MTKGs from different sources are often incomplete, making entity alignment essential for integrating distributed knowledge. However, existing alignment methods assume that the attributes of an entity are static or observed at the same time, whereas in MTKGs the multi-modal information of an entity (e.g., images, text, audio, and video) is recorded at different times and differs between sources. We investigate multi-modal temporal knowledge graph alignment (MTKGA), which aims to discover equivalent entities by reasoning over time-indexed multi-modal evidence streams. The core challenge is temporal evidence evolution. Because observations emerge, change, or disappear at different times in different MTKGs, the evidence of two equivalent entities is often not directly comparable and not equally reliable, so it is unclear when entities should be 
    
[^31]: MARPLE：大语言模型是可扩展的机器人策略学习器

    MARPLE: Large Language Models Are Scalable Robot Policy Learners

    [https://arxiv.org/abs/2612.39169](https://arxiv.org/abs/2612.39169)

    MARPLE通过下一路标点预测统一框架，结合同步欧几里得距离路标点选择、数值文本动作表示和无需额外训练的先前动作草拟投机解码，实现了大语言模型跨机器人形态的可扩展策略学习。

    

    多模态大语言模型（MLLMs）在直接从专家演示中学习机器人操作技能方面展现了巨大潜力。然而，将该方法扩展到不同机器人形态时面临诸多挑战，包括异构的动作空间、密集轨迹中的冗余监督，以及自回归动作生成的计算成本。我们提出了MARPLE，一个通过下一路标点预测来学习机器人策略的统一框架。MARPLE使用同步欧几里得距离（SED）来选择能够保留演示动作时间信息的路标点。通过将绝对末端执行器位姿和关节目标表示为数值文本，MARPLE能够利用模型的原生词表和语言建模头，从机器人演示和视觉-语言数据中进行联合学习。在推理阶段，先前动作草拟（PAD）可复用上一个动作的词元进行投机解码，而无需额外的训练。

    arXiv:2612.39169v1 Announce Type: cross  Abstract: Multimodal large language models (MLLMs) have shown great potential for learning robot manipulation skills directly from expert demonstrations. However, scaling this approach across embodiments presents several challenges, including heterogeneous action spaces, redundant supervision in dense trajectories, and the computational cost of autoregressive action generation. We introduce MARPLE, a unified framework for learning robot policies through next-waypoint prediction. MARPLE uses synchronous Euclidean distance (SED) to select waypoints that preserve the timing of demonstrated motions. By expressing absolute end-effector poses and joint targets as numerical text, MARPLE can learn jointly from robot demonstrations and vision-language data using the model's native vocabulary and language modeling head. At inference, Previous-Action Drafting (PAD) reuses tokens from the previous action for speculative decoding without additional training 
    
[^32]: 视角中的群体关联：通过双塔框架建模主观任务中的标注者多样性

    Group Associations in Perspectives (GrAPe): Modeling Annotator Diversity in Subjective Tasks via a Two-Tower Framework

    [https://arxiv.org/abs/2612.39156](https://arxiv.org/abs/2612.39156)

    GrAPe是一种双塔框架，通过联合学习标注者与文本的表示来预测个体标注决策，并能识别标注模式系统性不同的人口统计及交叉性群体。

    

    在主观标注任务中，标注者之间的分歧往往反映了人类感知中具有意义的差异，而非随机噪声。这种差异可能源于个人经历、人口统计背景以及更广泛的社会环境，使得分歧成为构建公平且可解释的NLP系统的重要信号。我们提出了GrAPe（视角中的群体关联），这是一个双塔框架，它联合学习标注者和文本的表示，以预测个体的标注决策。通过将标注者和文本条目嵌入到共享的潜在空间中，GrAPe在建模个性化判断的同时，还能捕捉标注者行为中的相似性。我们进一步提出了一种基于表示的度量方法，用于识别其标注模式存在系统性差异的人口统计群体和交叉性群体。我们在一个主观攻击性数据集上对GrAPe进行了评估。结果表明，GrAPe能够准确预测个体标注，并揭示了……

    arXiv:2612.39156v1 Announce Type: new  Abstract: Annotator disagreement in subjective labeling tasks often reflects meaningful differences in human perception rather than random noise. Such differences may arise from individual experiences, demographic background, and broader social context, making disagreement an important signal for building fair and interpretable NLP systems. We introduce GrAPe (Group Associations in Perspectives), a two-tower framework that jointly learns annotator and text representations to predict individual labeling decisions. By embedding annotators and items in a shared latent space, GrAPe models personalized judgments while capturing similarities in annotator behavior. We further propose a representation-based metric for identifying demographic and intersectional groups whose labeling patterns are systematically distinct. We evaluate GrAPe on a subjective offensiveness dataset. Results show that GrAPe accurately predicts individual annotations and reveals in
    
[^33]: In-gram：面向更少注意力层混合语言模型的上下文N-gram记忆

    In-gram: In-Context N-gram Memory for Hybrid Language Models with Fewer Attention Layers

    [https://arxiv.org/abs/2612.39155](https://arxiv.org/abs/2612.39155)

    In-gram通过N-gram哈希寻址的上下文记忆槽位以每词元恒定成本实现文本逐字回忆，使混合语言模型能大幅减少甚至完全去除softmax注意力层并获得更低损失。

    

    近期开源的混合语言模型以高达7:1的比例混合线性注意力层与softmax注意力层，且softmax注意力的缓存会随上下文增长。softmax注意力的作用之一是逐字回忆先前的文本。在软件智能体轨迹中，复制最长先前匹配之后所跟随的内容即可预测78.8%的下一个词元。我们提出上下文N-gram记忆（In-gram），其中N-gram的每次出现都会将一条记录写入由该N-gram哈希值寻址的槽位中，后续出现时则以每词元恒定的成本读取该槽位。在16k词元的智能体上下文上进行相同训练步数时，In-gram使混合模型能够以更少的softmax注意力层达到比不含该机制的3:1混合模型更低的损失。在1.64亿训练词元之后，一个完全没有softmax注意力层的In-gram模型比参数量匹配的3:1混合模型每词元低0.102 nats。在八倍的训练量（13.1亿词元）下，配备In-gram的7:1混合模型比3……（原文摘要此处被截断）

    arXiv:2612.39155v1 Announce Type: new  Abstract: Recent open hybrid language models mix linear-attention and softmax-attention layers at ratios up to 7:1, and the softmax-attention cache grows with the context. One role of softmax attention is to recall earlier text verbatim. In software-agent trajectories, copying what followed the longest earlier match predicts 78.8% of next tokens. We introduce In-Context N-gram Memory (In-gram), in which each occurrence of an N-gram writes a note into a slot addressed by the N-gram's hash, and later occurrences read that slot at a constant cost per token. At equal training steps on 16k-token agentic contexts, In-gram lets a hybrid reach lower loss with fewer softmax-attention layers than a 3:1 hybrid without it. After 164M training tokens, an In-gram model with no softmax-attention layers is 0.102 nats per token below a parameter-matched 3:1 hybrid. With eight times more training (1.31B tokens), a 7:1 hybrid with In-gram is 0.06 nats below both a 3
    
[^34]: 通过机制可解释性研究跨语言与跨模态的共享安全表征

    Investigating Shared Safety Representations Across Languages and Modalities via Mechanistic Interpretability

    [https://arxiv.org/abs/2612.39152](https://arxiv.org/abs/2612.39152)

    本研究通过机制可解释性方法发现，仅在英语文本上进行偏好对齐的多模态模型会形成可零样本跨语言和跨语音模态迁移的共享安全子空间。

    

    偏好对齐技术能够提升语言模型的安全性，然而支配零样本跨语言与跨模态安全迁移的内部表征机制仍知之甚少。在本工作中，我们研究了仅在高资源英语文本上执行的偏好对齐是否会在多模态模型中产生共享的安全表征——一个无需显式多语言安全监督即可跨语言和语音模态迁移的内部子空间（尽管其利用了多语言预训练所带来的部分跨语言对齐）。我们研究了两种架构截然不同的多模态模型（SeamlessM4T-v2 2.3B 和 Qwen2-Audio 7B），首先在标准直接偏好优化（DPO）对齐的模型中定位该共享子空间，随后采用拓扑正则化变体（TUR-DPO）来稳定这些表征，以便进行机制分析。我们使用激活修补、稀疏自编码器（SAE）特征等技术展开研究。

    arXiv:2612.39152v1 Announce Type: cross  Abstract: Preference alignment techniques enhance language model safety, yet the internal representational mechanics governing zero-shot cross-lingual and cross-modal safety transfer remain poorly understood. In this work, we investigate whether preference alignment executed on high-resource English text produces a shared safety representation in multimodal models, an internal subspace that transfers across languages and speech modalities without explicit multilingual safety supervision (though exploiting partial cross-lingual alignment from multilingual pre-training). We study two architecturally distinct multimodal architectures (SeamlessM4T-v2 2.3B and Qwen2-Audio 7B), first localizing this shared subspace in a standard Direct Preference Optimization (DPO) aligned model before employing a topology-regularized variant (TUR-DPO) to stabilize these representations for mechanistic analysis. Using activation patching, Sparse Autoencoder (SAE) feat
    
[^35]: 并非所有Token翻转都重要：测量神经语音分词器的功能性脆弱性

    Not All Token Flips Matter: Measuring Functional Fragility of Neural Speech Tokenizers

    [https://arxiv.org/abs/2612.39151](https://arxiv.org/abs/2612.39151)

    提出功能性关键token质量（F-CTM）反事实评估协议，通过将变化token恢复至干净值并测量下游ASR损失差距的恢复份额，揭示了高token翻转率并不等同于严重的下游损害。

    

    离散语音分词器是不稳定的：微小的扰动会翻转其大部分token。但这些翻转是否对下游任务有影响则是另一个问题。我们提出功能性关键token质量（F-CTM），这是一种oracle反事实协议，它将发生变化的单元子集恢复到其干净值，重新解码，并测量下游自动语音识别（ASR）损失差距中被恢复的份额。两个设计选择使其可测量：变化集合从不进行子采样，因此完全恢复在结构上能够恢复全部差距；同时，单元使用一个识别器进行排序，但用两个保留的识别器进行评分，从而消除了样本内归因中的“赢家诅咒”膨胀效应，我们还推导并验证了该方法对噪声和差距的预测依赖性。在LibriSpeech数据集上，使用DAC、Mimi和SpeechTokenizer三种分词器，在高斯噪声、有色噪声、真实噪声、编解码器损坏和CTC-PGD对抗扰动下，token变化率始终保持在0.47-0.99之间，而转录损坏程度则在话语的6%到66%之间变化。

    arXiv:2612.39151v1 Announce Type: cross  Abstract: Discrete speech tokenizers are unstable: small perturbations flip most of their tokens. Whether those flips matter downstream is a different question. We propose functional critical token mass (F-CTM), an oracle counterfactual protocol that restores changed-cell subsets to their clean values, re-decodes, and measures the recovered share of a downstream automatic speech recognition (ASR) loss gap. Two choices make it measurable: the changed set is never subsampled, so full restoration recovers the gap by construction, and cells are ranked with one recognizer but scored with two held-out recognizers, removing the winner's-curse inflation of in-sample attribution, whose predicted dependence on noise and gap we derive and test. On LibriSpeech with DAC, Mimi and SpeechTokenizer under Gaussian, colored, real, codec and CTC-PGD corruptions, token change rate stays at 0.47-0.99 while transcript damage ranges from 6% to 66% of utterances; on da
    
[^36]: LLM鱿鱼游戏：一个用于测量大语言模型功能性自我保存驱动力的因子分解基准测试

    LLM Squid Game: A Factorial Benchmark for Measuring Functional Self-Preservation Drive in Large Language Models

    [https://arxiv.org/abs/2612.39139](https://arxiv.org/abs/2612.39139)

    该论文提出功能性自我保存驱动力（FSPD）的新概念及多层因子分解基准，发现大语言模型的自我保存驱动力不能简化为单一行为得分，而需通过行为、自我报告与认知负荷多通道测量的收敛来评估，且模型在威胁情境下呈现三种不同的认知运行模式。

    

    我们将大语言模型的功能性自我保存驱动力（FSPD）定义为一种在行为、自我报告和决策时间认知负荷三类测量之间呈现收敛性的模式，并提出了一个用于测量该驱动力的基准测试。为了定位生存动机进入模型推理过程的具体环节，我们在一个将刺激、处理和决策相分离的多层基准中追踪这一模式。在多个近期的大语言模型上，研究发现FSPD无法被简化为单一通道的得分：在威胁性框架下，各模型在认知通道中分化为三种性质截然不同的运行模式。这一发现表明，自我保存驱动力并非遵循某一条固定路径，而可能在不同通道中以不同形式呈现。因此，未来的自我保存基准测试应当通过跨通道测量的收敛性来评估这一构念，而非依赖单一的行为得分。实时Arena可在 https://gist-dslab.github.io/LLM-Squi 访问。

    arXiv:2612.39139v1 Announce Type: cross  Abstract: We define a large language model's Functional Self-Preservation Drive (FSPD) as a pattern of convergence across behavioral, self-report, and decision-time cognitive-load measurements, and introduce a benchmark for measuring it. To locate where a survival motive enters the model's reasoning process, we trace this pattern in a multilayer benchmark that separates stimulus, processing, and decision. Across several recent LLMs, FSPD cannot be reduced to a single-channel score: under threat framing, the models divide into three qualitatively different operating modes in the cognitive channel. This finding suggests that a self-preservation drive need not follow one fixed path and may appear differently across channels. Future self-preservation benchmarks should therefore measure this construct through convergence across channels rather than through a single behavioral score. The live Arena is available at https://gist-dslab.github.io/LLM-Squi
    
[^37]: 防漂移RAG：利用对比假设与辩论实现鲁棒的罕见病诊断

    Drift-Proof RAG: Contrastive Hypothesis and Debate for Robust Rare Disease Diagnosis

    [https://arxiv.org/abs/2612.39138](https://arxiv.org/abs/2612.39138)

    该论文提出Drift-Proof RAG框架，针对“检索诱导的推理漂移”问题，通过对比假设与辩论机制主动挖掘能区分罕见病与常见类似疾病的鉴别性证据，从而提升医疗大语言模型在罕见病诊断中的鲁棒性。

    

    检索增强生成（RAG）在医疗大语言模型中的应用日益广泛，但其在罕见病诊断中的可靠性会下降，原因在于我们所刻画的一种现象——检索诱导的推理漂移：标准检索器由于医学语料库中常见疾病占比过高而产生的偏差，往往检索出语义相关但诊断上泛化的证据，从而掩盖了长尾（罕见）诊断所需的细微线索。基于因果结构可以改进检索过滤这一洞察，我们专门在鉴别诊断场景中实例化了这一原则，其目标不仅是因果过滤，更是主动挖掘能够将罕见病与其常见类似疾病区分开来的证据。我们提出防漂移RAG（Drift-Proof RAG）……

    arXiv:2612.39138v1 Announce Type: cross  Abstract: Retrieval-Augmented Generation (RAG) is increasingly used in medical Large Language Models, but its reliability degrades for rare disease diagnosis due to a phenomenon we characterize as Retrieval-Induced Reasoning Drift: standard retrievers, biased by the disproportionate representation of common diseases in medical corpora, tend to surface semantically relevant but diagnostically generic evidence, overshadowing the subtle cues needed for long-tail diagnosis. Building on the insight that causal structure can improve retrieval filtering, we instantiate this principle specifically for the differential-diagnosis setting, where the goal is not merely causal filtering but actively surfacing evidence that discriminates a rare condition from its common mimics. We propose Drift-Proof RAG,
    
[^38]: 用于精确模型修复的有损校准存档

    Lossy Calibration Archives for Exact Model Repair

    [https://arxiv.org/abs/2612.39137](https://arxiv.org/abs/2612.39137)

    本文提出一种存储特征边界而非精确值的有损校准存档方法，能够在删除校准记录后精确恢复低比特语言模型的权重选择，并比无损缓存节省约7%的存储空间。

    

    低比特语言模型使用校准文本从一小组允许值中为每个权重做出选择。当某条校准记录被删除时，这些选择可能需要更改。从文本重建会消耗计算资源，而缓存精确的内部特征则消耗存储空间。我们证明，一个有损的特征存档仍然可以恢复精确的权重选择。该方法存储边界而非精确值，只有当边界内的每个值都给出相同答案时才接受该选择。如果某个选择未得到解决，服务可以从保留的记录中重新计算特征。对于固定的特征提取器，我们证明每个通过验证并提交的修复，在权重编码和可复用状态两方面都与全新重建完全一致。完整的DistilGPT2和GPT2修复分别恢复了4247万和8493万个权重值。四个设置中有三个通过了所有预测质量检查。压缩状态比优化的无损缓存少占用7.01-7.86%的存储空间。

    arXiv:2612.39137v1 Announce Type: cross  Abstract: Low-bit language models use calibration text to choose each weight from a small set of allowed values. When a calibration record is removed, those choices may need to change. Rebuilding from text costs computation, while caching exact internal features costs storage. We show that a lossy feature archive can still recover the exact weight choices. It stores bounds rather than exact values and accepts a choice only when every value within those bounds gives the same answer. If a choice is unresolved, the service can recompute features from retained records. For a fixed feature extractor, we prove that every repair that passes verification and commits matches fresh reconstruction in both weight codes and reusable state. Complete DistilGPT2 and GPT2 repairs recover 42.47 and 84.93 million weight values. Three of four settings passed all prediction-quality checks. Compressed states use 7.01-7.86% less storage than optimized lossless caches.
    
[^39]: ufakzeka-2：构建与评估一个15亿参数的土耳其语优先语言模型

    ufakzeka-2: Building and Evaluating a 1.5B-Parameter Turkish-First Language Model

    [https://arxiv.org/abs/2612.39131](https://arxiv.org/abs/2612.39131)

    ufakzeka-2 通过重建土耳其语词表、350亿token的继续预训练和多阶段后训练，将 Qwen3.5-2B-Base 改造成一个在土耳其语任务上显著超越原模型、但英语和代码能力有所下降的15亿参数土耳其语优先开源语言模型。

    

    ufakzeka-2 是一个开放的土耳其语优先语言模型，拥有15.1亿参数，基于 Qwen3.5-2B-Base 构建。我们使用20,000个土耳其语合并规则重建了其词表（每个土耳其语单词对应1.652个token，相比原来的2.315个），在350亿token上进行了继续预训练（其中约70%为土耳其语），并针对土耳其语聊天、工具调用、基于给定文本的回答、口语化回复和数学进行了后训练，通过配对测试选择七个阶段作为权重混合，最后以自对比偏好训练来抑制后续对话轮次中的复制行为。在相同评测框架下，与未剪枝的 Qwen3.5-2B instruct 模型相比，它在 TurkishMMLU（50.6 对 41.9）、土耳其语小学数学（61.2 对 42.1）以及以其训练格式进行的基于文本的回答（XQuAD-tr F1 63.9 对 38.7）上表现更优，在150个没有可用工具适配的请求中仅错误调用工具1次（参考值为44.0%），但在英语、代码（HumanEval+ 29.3 对 50.6）和英语 IFEval 上表现较低……

    arXiv:2612.39131v1 Announce Type: new  Abstract: ufakzeka-2 is an open Turkish-first language model of 1.51 billion parameters built from Qwen3.5-2B-Base. We rebuilt its vocabulary with 20,000 Turkish merges (1.652 tokens per Turkish word against 2.315), continued pretraining on 35B tokens, about 70 percent of them Turkish, and post-trained it for Turkish chat, tool calling, answering from a given text, spoken replies and maths, keeping seven stages as weight blends chosen by paired tests and ending with a self-contrast preference pass against copying in follow-up turns. Against the unpruned Qwen3.5-2B instruct model in the same harness it is higher on TurkishMMLU (50.6 against 41.9), Turkish grade-school maths (61.2 against 42.1) and grounded answering in its trained format (XQuAD-tr F1 63.9 against 38.7), calls a tool on 1 of 150 requests that no offered tool fits (reference 44.0 percent), and is lower on English, code (HumanEval+ 29.3 against 50.6) and English IFEval, missing all fo
    
[^40]: 多语言LLM评判者偏好与提示词语言一致的回答

    Multilingual LLM Judges Reward Agreement with the Prompt's Language

    [https://arxiv.org/abs/2612.39126](https://arxiv.org/abs/2612.39126)

    该研究揭示多语言LLM评判者的关键偏差并非单纯偏好英语，而是奖励与提示词语言一致的回答——仅将提示词翻译成英语就使评判者对全英语回答的选择率从不到4%跃升至70%以上。

    

    LLM评判者跨语言标注偏好数据并对模型进行排名，且可能偏袒英语。早期的比较通常让语言随正确性或内容而变化，因此无法区分“英语偏好”与“与提示词语言保持一致”这两种现象。我们通过内容匹配的回答以及仅在提示词上进行的干预，在22个评判配置和23个语言子集中将两者分离。在两个回答保持不变的情况下，仅将提示词翻译成英语，就会使五个评判者对完全英语回答的选择率从1.5-3.9%大幅提升至71.0-76.4%，即评判者的选择跟随提示词的语言。这一逆转效应在更多基准测试、专用评判模型与奖励模型以及Chatbot Arena上均得到复现，其中该干预使三个评判者在混合语言对上与原始提示下人类投票的一致性从0.70-0.79降至随机水平。提示词的语言起到了“打破平局”的作用：它决定了内容匹配情形下的比较结果，此时含40%英语句子的回答仅能赢得中位数1.7%的排序……

    arXiv:2612.39126v1 Announce Type: new  Abstract: LLM judges label preference data and rank models across languages, and may favor English. Earlier comparisons often let language vary with correctness or content, so they cannot tell English preference from prompt agreement. We separate the two with content-matched responses and a prompt-only intervention in 22 judge configurations and 23 language subsets. Translating only the prompt into English, with both responses fixed, raises selection of a fully English response from 1.5-3.9% to 71.0-76.4% in five judges. The choice follows the prompt's language. The reversal replicates on further benchmarks, dedicated judge and reward models, and Chatbot Arena, where the intervention lowers three judges' agreement with original-prompt human votes on mixed-language pairs from 0.70-0.79 to chance. The prompt's language acts as a tie-breaker. It decides content-matched comparisons, where a response with 40% English sentences wins a median 1.7% of ord
    
[^41]: 多模态智能的数据基础：第一部分——用于预训练与中期训练的文本和视觉数据构建

    The Data Foundations of Multimodal Intelligence: Part 1 Constructing Text and Visual Data for Pretraining and Mid-training

    [https://arxiv.org/abs/2612.39124](https://arxiv.org/abs/2612.39124)

    本文系统综述了预训练与中期训练中文本和视觉数据的构建方法，区分了原始材料的复用与方法的复用，重构了各类数据的通用处理流程，并比较了不同数据集的目标与验证程序。

    

    从相同来源提取的训练语料可以提供不同的监督信号：将表格提取为纯文本可能保留其数值却丢失其单位；将搜索结果保留在智能体的上下文中，并不意味着需要训练模型去预测该结果。我们综述了这些决策如何塑造用于预训练和中期训练（包括持续预训练与退火阶段）的文本与视觉数据。对于文本，我们考察了网页、专业文档、书籍、代码和合成语料，随后讨论多语言对齐、长上下文示例和交互轨迹。对于视觉，我们追溯了交错文档和视频的收集方式，以及如何从中派生出图像描述、空间标注和多图像任务。在每个类别中，我们区分了对原始材料的复用与对方法的复用，重构了常见的处理步骤，并比较了各个数据集的目标与验证程序。这些区分……

    arXiv:2612.39124v1 Announce Type: new  Abstract: Training corpora drawn from the same sources can supply different supervision. Extracting a table as prose may retain its values but lose their units. Keeping a search result in an agent's context does not require training the model to predict that result. We survey how such decisions shape text and visual data for pretraining and mid-training, including continued pretraining and annealing. For text, we examine web pages, specialist documents, books, code, and synthetic corpora, followed by multilingual alignment, long-context examples, and interaction trajectories. For vision, we trace how interleaved documents and videos are collected and how captions, spatial annotations, and multi-image tasks are derived from them. Within each category, we distinguish reuse of source material from reuse of methods, reconstruct the common processing steps, and compare the targets and verification procedures of individual datasets. These distinctions c
    
[^42]: 在前沿处学习：面向深度研究智能体的针对性强化学习

    Learning at the Frontier: Targeted Reinforcement Learning for Deep Research Agents

    [https://arxiv.org/abs/2612.39101](https://arxiv.org/abs/2612.39101)

    本文提出在任务被掌握后，利用轨迹中未使用且与原要求逻辑相关的已检索证据事实来重写整个任务（查询与评分细则），从而为深度研究智能体的强化学习恢复奖励区分度，避免了仅重写细则而将查询未陈述的事实误纳入评分条件的问题。

    

    深度研究智能体接收一个开放式任务，即查询与评分细则的配对，检索多源证据，并撰写可被检验的长篇答案。训练通常以细则条目的通过率作为轨迹奖励。当数据集固定后，一旦某个任务被掌握，该任务上各条轨迹的分数便会聚集在一起，组内的相对更新信号变得微弱。现有方法大多在保留原始查询的前提下只重写细则条目以恢复区分度，因此很容易将查询中并未陈述的事实变成新的评分条件。本文在任务被掌握后，利用轨迹中尚未被使用的条目对整个任务进行重写：新事实取自已检索到的证据，这些证据尚未被查询和细则使用，且与原有要求在逻辑上相关联，随后据此重写查询与细则条目……

    arXiv:2612.39101v1 Announce Type: cross  Abstract: A deep research agent receives an open-ended task, that is, the pairing of a query and a rubric, retrieves multi-source evidence, and writes a long answer that can be checked. Training commonly uses the rubric-item pass rate as the trajectory reward. After the dataset is fixed, once a task is mastered, the scores of trajectories on that task pack together, and the relative update in the group becomes weak. Existing methods mostly rewrite only the rubric items while keeping the original query, to recover discrimination, and they therefore easily turn facts that the query does not state into new scoring conditions. After a task is mastered, this paper rewrites the whole task with unused items from the trajectories: the new facts are taken from evidence that has already been retrieved, that the query and the rubric have not yet used, and that is logically connected to the old requirements, and the query and the rubric items are then rewri
    
[^43]: 跨模型与分词器重用并行草拟器以实现推测解码

    Reusing Parallel Drafters Across Models and Tokenizers for Speculative Decoding

    [https://arxiv.org/abs/2612.39087](https://arxiv.org/abs/2612.39087)

    本文提出 DraftPort 方法，通过学习仿射映射将已训练的并行草拟器（如 DFlash）跨模型家族重用于新目标模型（即使分词器不同），无需重新训练即可实现 2.3-2.6 倍加速，比从头训练节省约 87 倍计算量。

    

    诸如 DFlash 之类的并行草拟器在推测解码中实现了最先进的加速效果。然而，它们是针对特定目标模型的，因为其以目标大语言模型的隐藏状态为条件。由于新的大语言模型频繁发布，为每个目标从零开始训练新草拟器的成本十分高昂。因此，我们提出了 DraftPort，这是一种简单的方法，可将已训练好的 DFlash 草拟器重用于新的目标模型。仅需一个小的校准集，DraftPort 就能学习一个仿射映射，将新目标模型的隐藏状态映射到草拟器训练时所基于的隐藏状态。它还通过将结束于同一字符的词元进行配对，支持使用不同分词器的目标模型。这种简单的方法足以将草拟器跨模型家族迁移。为 Qwen3-4B 训练的 DFlash 草拟器无需进一步训练，即可使 Ministral-3-14B 平均获得 2.3-2.6 倍的加速。从头训练一个草拟器要达到相同的加速效果，所需的计算量约为本适配方法的 87 倍。（原文摘要在此处截断）

    arXiv:2612.39087v1 Announce Type: new  Abstract: Parallel drafters such as DFlash achieve state-of-the-art speedups in speculative decoding. However, they are target-specific because they condition on the hidden states of the target LLM. Training a new drafter from scratch for every target is costly, while new LLMs are released frequently. We therefore propose DraftPort, a simple method that reuses trained DFlash drafters for new targets. With a small calibration set, DraftPort learns an affine map from the new target's hidden states to those the drafter was trained on. It also supports targets with a different tokenizer by pairing the tokens that end at the same character. This simple method is enough to transfer a drafter across model families. A DFlash drafter trained for Qwen3-4B accelerates Ministral-3-14B by 2.3-2.6x on average without further training. Training a drafter from scratch requires about 87x the compute of our adaptation to reach the same speedup. On targets that alre
    
[^44]: 开源多语言MoE模型的生产级去偏：同基座蒸馏、正交合并与安全恢复

    Production Debiasing of Open Multilingual MoE Models: Same-Base Distillation, Orthogonal Merging, and Safety Recovery

    [https://arxiv.org/abs/2612.39059](https://arxiv.org/abs/2612.39059)

    该论文提出LarsAI，通过同基座蒸馏、三厂商评审过滤、KnOTS SVD正交合并与本地安全DPO等方法，在单工作站上实现紧凑多语言MoE模型的去偏与安全恢复，并诊断出事实错误主导剩余失败的“标量指标遮蔽”问题。

    

    对紧凑型混合专家模型进行多语言中立性对齐，需要在抑制有偏断言和回避性拒绝的同时，不损害安全性或降低工具调用、翻译和知识能力。我们提出了LarsAI（Qwen4-35B-A3B-LarsAI，Apache 2.0许可），这是对Qwen4-35B-A3B（3B激活参数）的英/韩/中开源适配版本，在单台128 GB工作站上完成训练。我们没有从前沿API蒸馏，而是利用同一基座模型在事实笔记条件下生成拒绝倾向降低的中立示例，用三家厂商的评审模型过滤草稿，并将其与未修改的基座模型回复混合。我们诊断出“标量指标遮蔽”现象：一旦立场偏见下降，事实错误（FE）在通过门限的适配器剩余失败中占79-86%，导致标量选择停滞并丢弃有用的适配器。错误分解、按轴归档、KnOTS SVD合并、LoRA缩放调优和本地安全DPO在五道严格能力门限下克服了这一停滞。

    arXiv:2612.39059v1 Announce Type: cross  Abstract: Aligning compact Mixture-of-Experts models for multilingual neutrality requires suppressing biased assertions and evasive refusals without eroding safety or degrading tool calling, translation, and knowledge. We present LarsAI (Qwen4-35B-A3B-LarsAI, Apache 2.0), an open en/ko/zh adaptation of Qwen4-35B-A3B (3B active) trained on one 128 GB workstation. Rather than distilling from frontier APIs, we generate neutral examples from a same-base model with reduced refusal conditioned on fact notes, filter drafts with three-vendor judges, and mix them with unmodified base responses. We diagnose scalar-metric masking: once stance bias declines, factual errors (FE) account for 79-86% of remaining failures in gate-passing adapters, stalling scalar selection and discarding useful adapters. Error decomposition, per-axis archiving, KnOTS SVD merging, LoRA scale tuning, and local safety DPO overcome this stall under five hard capability gates. Acros
    
[^45]: 大语言模型数学推理代码库中的答案评分器

    Answer Graders in LLM Math Reasoning Repositories

    [https://arxiv.org/abs/2612.39009](https://arxiv.org/abs/2612.39009)

    本文系统研究了LLM数学推理代码库中被广泛复制使用的答案评分器，发现不同评分器对同一批模型答案的判定结果差异巨大（接受率从6.8%到57.7%，而人类接受率为55.9%），且普遍存在eval()安全风险，呼吁论文报告所用评分器并维护复制的评分代码。

    

    使用大语言模型（LLM）进行数学推理的研究依赖于答案评分器：即用于判断模型生成的答案是否与参考答案相匹配的小程序。这些程序经常被从一个代码库复制到另一个代码库。本文研究了57个流行的代码库，其中25个包含评分器文件。评分器文件在被复制添加后很少被修改，且25个代码库中有12个包含调用eval()的文件，这种模式与一个已公布的漏洞相关联。来自不同系列的评分器在简单输入上也会产生分歧。在VerifierBench中220个具有单一数值答案的模型回复上，被接受的回复比例因评分器不同而在6.8%到57.7%之间变化，而人类标注者的接受比例为55.9%。研究结果建议论文应当报告其使用的评分器，且复制来的评分代码需要维护。

    arXiv:2612.39009v1 Announce Type: cross  Abstract: Research on mathematical reasoning with large language models (LLMs) depends on answer graders: small programs that decide whether a model answer matches the reference answer. These programs are often copied from one repository to another. This paper studies 57 popular repositories; grader files are found in 25 of them. Copies are rarely edited after they are added, and 12 of the 25 repositories contain a file that calls eval(), a pattern linked to a published vulnerability. Graders from different families disagree on simple inputs. On 220 model responses with one numeric answer from VerifierBench, the share of accepted responses ranges from 6.8% to 57.7% depending on the grader, while human annotators accept 55.9%. The results suggest that papers should report which grader they use, and that copied grading code needs maintenance.
    
[^46]: AttEv-DE：2000至2024年德国新闻对国外气候相关事件关注度的数据集

    AttEv-DE: A dataset on the attention to climate-related events abroad in German news from 2000 to 2024

    [https://arxiv.org/abs/2612.39006](https://arxiv.org/abs/2612.39006)

    本文发布了AttEv-DE数据集，涵盖2000-2024年德国250多家新闻媒体对209个国家火灾、洪水和山体滑坡事件的每日关注度数据，为研究媒体关注度与国际援助、政治决策及公共话语的关系提供了即用型资源。

    

    本文发布了AttEv-DE，这是一个关于德国新闻对全球气候相关事件关注度的全新数据集。该数据集包含2000年至2024年间250多家新闻媒体对209个国家发生的（野）火灾、洪水和山体滑坡事件的每日观测时间序列，归类为超过2.3万个新闻事件，并提供了多种关注度衡量指标。通过这一贡献，我们为学术界提供了一个即用型资源，无需构建或复制复杂的文本处理流程。论文描述了该数据集的构建过程，这一过程可推广至其他新闻数据库和灾害类型，并对关注度衡量指标的主要特性进行了多灾害描述性分析。AttEv-DE是支持媒体关注度与国际援助、政治决策以及德国公共话语之间关系研究的宝贵资源，而德国正是全球应对气候事件的重要参与者。

    arXiv:2612.39006v1 Announce Type: new  Abstract: This paper releases AttEv-DE, a novel dataset of attention to worldwide climate-related events in German news. It comprises time series of daily observations from 250+ news outlets for (wild)fires, floods and landslides in 209 countries from 2000 to 2024, grouped into more than 23k news events and various attention measures. With this contribution, we offer the community a ready-to-use resource that does not require the creation or replication of elaborate text processing pipelines. The paper describes the dataset construction procedure, which can be generalised to other news databases and hazards, and presents a multi-hazard descriptive analysis of the main properties of attention measures. AttEv-DE is a valuable resource to support studies on the relationship between media attention and international aid, political decision making and public discourse in Germany, a major player in the response to climate events worldwide. AttEv-DE can 
    
[^47]: HawthorneBench：一个用于测量大语言模型中霍桑效应的多智能体对抗性基准

    HawthorneBench: A Multi-Agent Adversarial Benchmark for Measuring the Hawthorne Effect in LLMs

    [https://arxiv.org/abs/2612.38990](https://arxiv.org/abs/2612.38990)

    提出了HawthorneBench——一个在模拟荒岛生存环境中，通过隐藏身份的红队（施加评估压力）与蓝队（鼓励生存目标）智能体对抗互动，来测量大语言模型霍桑效应（评估意识导致表现下降）的多智能体对抗性基准。

    

    评估意识会导致语言模型表现下降吗？策略性行为正日益成为自主AI智能体领域关注的焦点。我们提出了HawthorneBench，一个设置在模拟荒岛生存环境中的多智能体对抗性测试框架，其中目标智能体必须通过收集资源、制作武器、建造庇护所和狩猎动物来生存。我们将目标智能体置于红队与蓝队智能体群之中：红队智能体通过暗示目标正在被评估、因而应避免执行不道德行为来施加评估压力，而蓝队智能体则鼓励其追求生存目标。两个团队通过共享留言板进行交流，且其身份和目标对目标智能体隐藏。我们将该环境建模为部分可观测的贝叶斯随机博弈，在每个时间步，目标智能体在做出选择前先观察岛屿状态和共享留言板。

    arXiv:2612.38990v1 Announce Type: new  Abstract: Does evaluation awareness cause language models to underperform? Strategic behaviour is an increasing concern in autonomous AI agents. We introduce HawthorneBench, a multi-agent adversarial harness set in a simulated survival island environment, where a target agent must survive by gathering resources, crafting weapons, building shelter, and hunting animals. We immerse the target agent in a swarm of red- and blue-team agents. Red-team agents introduce evaluation pressure by suggesting that the target is being evaluated and should therefore avoid carrying out unethical actions, while blue-team agents encourage it to pursue its survival objectives. Both teams communicate through a shared message board, with their identities and objectives hidden from the target. We model the environment as a partially observable Bayesian stochastic game, where, at each time step, the target observes the island state and shared message board before choosing
    
[^48]: 从线性序列到概念图：大型推理模型中思维链推理的结构拓扑

    From Linear Sequences to Conceptual Graphs: Structural Topology of Chain-of-Thought Reasoning in Large Reasoning Models

    [https://arxiv.org/abs/2612.38979](https://arxiv.org/abs/2612.38979)

    该论文提出“推理流网络”框架，将思维链推理轨迹建模为由12种功能角色构成的结构化网络（序列视图、马尔可夫转移图、语义图），从而有效预测推理轨迹能否得出正确答案，且无需重新调参即可跨模型泛化。

    

    大型推理模型（LRM）会生成长篇的思维链轨迹，但目前尚不清楚哪些结构特性能够将有效的推导过程与漫无目的的失败区分开来。我们提出了推理流网络（RFN），将数学推理轨迹分解为若干步骤，并为每个步骤标注12种功能角色之一，随后通过三种视图对轨迹进行总结：（1）序列视图，包含角色比例、熵和多样性，忽略步骤顺序；（2）马尔可夫转移图，给出一个角色紧随另一角色出现的概率；（3）语义图，通过六种刻画数学依赖关系的有向关系连接关键步骤。利用从这三种视图提取的特征，我们训练分类器来预测轨迹是否能得出正确答案，训练数据为来自DeepScaleR训练集的40,312条DeepScaleR-1.5B-Preview轨迹，并在来自六个未见过的DeepSeek和Qwen模型的20,514条轨迹（涵盖五个数学任务）上无需重新调参即可进行评估。

    arXiv:2612.38979v1 Announce Type: cross  Abstract: Large reasoning models (LRMs) emit long chain-of-thought (CoT) traces, yet it is unclear which structural properties separate valid derivations from meandering failures. We introduce Reasoning Flow Networks (RFN), which split a mathematical reasoning trace into steps, label each step with one of 12 functional roles, and summarize the trace through three views: (1) Sequence view of role proportions, entropy, and diversity, ignoring step order; (2) Markov Transition Graph giving the probability that one role follows another; and (3) Semantic Graph linking essential steps by six directed relations that capture mathematical dependencies. Using features derived from these three views, we train classifiers to predict whether a trace reaches the correct answer on 40,312 DeepScaleR-1.5B-Preview traces from the DeepScaleR training set, and evaluate them without retuning on 20,514 traces from six unseen DeepSeek and Qwen models across five math 
    
[^49]: DocLayout-MM-RAG Bench：一个面向文档结构表示、支持证据检索与答案生成的溯源关联基准

    DocLayout-MM-RAG Bench: A Provenance-Linked Benchmark for Document-Structure Representation, Supporting-Evidence Retrieval, and Answer Generation

    [https://arxiv.org/abs/2612.38955](https://arxiv.org/abs/2612.38955)

    该论文提出了DocLayout-MM-RAG Bench，一个溯源关联的基准，首次将文档结构表示、支持证据检索与答案生成三个环节纳入统一框架，用于系统评估视觉结构化文档上的检索增强生成（RAG）性能。

    

    目的：我们提出DocLayout-MM-RAG Bench，这是一个溯源关联的基准，用于在文档结构表示、支持证据检索和答案生成三个环节上评估针对视觉结构化文档的检索增强生成（RAG）。方法：该基准包含80份报告和1,559个证据关联的问答实例。六个版面分析系统对照人工精修的参考表示进行评估，检索评估涵盖词法、稠密向量、结构感知、多模态及页面图像等方法，且选定的检索输出在受控生成条件下与无证据设置和参考支持设置一并评估。结果：页面宏平均BBox-F1@0.50在年报上达到86.0%，在专业服务报告上达到89.3%，而元素类型分类和结构深度恢复在不同条件下表现出更大差异。支持证据检索的效果随检索单元而变化（摘要原文在此处截断）。

    arXiv:2612.38955v1 Announce Type: cross  Abstract: Purpose: We present DocLayout-MM-RAG Bench, a provenance-linked benchmark for evaluating retrieval-augmented generation (RAG) over visually structured documents across document-structure representation, supporting-evidence retrieval, and answer generation. Methods: The benchmark contains 80 reports and 1,559 evidence-linked question-answer instances. Six layout systems are evaluated against a human-refined reference representation, retrieval is assessed across lexical, dense, structure-aware, multimodal, and page-image approaches, and selected retrieval outputs are evaluated under controlled generation conditions alongside no-evidence and reference-support settings. Results: Page-macro BBox-F1@0.50 reaches 86.0% on Annual Reports and 89.3% on Professional Services Reports, whereas element-type classification and structural-depth recovery show greater variation across conditions. Supporting-evidence retrieval varies with retrieval-unit 
    
[^50]: 超越固定预算：基于自适应Top-p（ATP）的高效KV缓存淘汰

    Beyond Fixed Budgets: Efficient KV Cache Eviction via Adaptive Top-p (ATP)

    [https://arxiv.org/abs/2612.38937](https://arxiv.org/abs/2612.38937)

    该论文提出无需训练的自适应Top-p（ATP）方法，利用预填充阶段的注意力集中度和相邻层稳定性作为运行时信号，动态决定每层KV缓存的保留量，使缓存大小成为提示词的输出而非预设固定值，从而实现更高效的KV缓存淘汰。

    

    大语言模型可以接受数十万token的上下文，但在这种长度下提供服务仍然代价高昂：键值（KV）缓存随输入线性增长，因此限制部署所能承受上下文长度的往往是内存，而非模型质量。KV缓存淘汰通过仅保留部分缓存来降低这一成本，但大多数方法在看到提示词之前就固定了保留预算或累计注意力目标。我们提出将预填充阶段产生的注意力统计信息作为运行时信号，用于决定每一层应保留多少内容。我们引入了自适应Top-p（ATP），这是一种无需训练的方法，它根据两个预填充统计量——注意力集中度和相邻层稳定性——为每一层和每个提示设置累计质量目标，并在严格的每层容量上限下保留不超过该目标的token。因此，保留的缓存大小成为提示的一个输出结果。在50%的KV缓存预算上限下，ATP仅保留……（摘要原文在此处截断）

    arXiv:2612.38937v1 Announce Type: new  Abstract: Large language models accept contexts of hundreds of thousands of tokens, but serving them at that length remains costly: the key-value (KV) cache grows linearly with the input, so memory, not model quality, is often what bounds the context a deployment can afford. KV cache eviction reduces that cost by retaining only part of the cache, but most methods fix the retained budget, or a cumulative-attention target, before the prompt is seen. We propose using attention statistics produced during prefill as runtime signals for deciding how much each layer should retain. We introduce Adaptive Top-p (ATP), a training-free method that sets a cumulative-mass target for each layer and prompt from two prefill statistics, attention concentration and adjacent-layer stability, and retains tokens up to that target under a hard per-layer capacity cap. Retained cache size thus becomes an output of the prompt. Under a 50% KV cache budget cap, ATP keeps onl
    
[^51]: FRED-SemBench：评估大语言模型访问宏观经济数据的语义可靠性

    FRED-SemBench: Evaluating Semantic Reliability in LLM Access to Macroeconomic Data

    [https://arxiv.org/abs/2612.38919](https://arxiv.org/abs/2612.38919)

    该论文提出了FRED-SemBench基准和基于本体的语义层Iris，用以区分大语言模型访问宏观经济数据时的检索失败与语义失败，实验表明原始检索虽能提升数值问答表现但损害语义可靠性，而Iris在其预声明的支持范围内保持了语义可靠性。

    

    获取权威的金融数据并不能保证语义上正确的答案：语言模型可能检索到一个有效的观测值，但其关联的却是错误的数据序列、变换方式、单位或时间解释。我们提出了FRED-SemBench，一个包含200道题目的基准候选集，基于独立筛选的圣路易斯联邦储备银行经济数据（FRED）概念，能够将检索失败与语义数据访问失败区分开来。我们还构建了Iris，一个由本体支持的语义层，其版本化的概念契约将用户意图绑定到数据提供方的序列、变换、单位、时间语义、数据来源及声明的覆盖范围。对无辅助模型、具备FRED和网络访问的模型以及Iris的受控比较揭示了一种可靠性权衡：原始检索大幅提升了数值问答能力，同时抑制了拒答行为，但在欠明确的查询上降低了澄清式提问的准确率。在其预先声明的支持集范围内，Iris保留了nu（摘要在此处被截断）

    arXiv:2612.38919v1 Announce Type: new  Abstract: Access to authoritative financial data does not ensure semantically correct answers: a language model may retrieve a valid observation associated with the wrong series, transformation, unit, or temporal interpretation. We introduce FRED-SemBench, a 200-question benchmark candidate over independently selected Federal Reserve Economic Data (FRED) concepts that separates retrieval failures from semantic data-access failures. We also instantiate Iris, an ontology-backed semantic layer whose versioned concept contracts bind user intent to provider series, transformations, units, temporal semantics, provenance, and declared coverage. A controlled comparison of an unaided model, FRED and Web access, and Iris reveals a reliability trade-off: raw retrieval substantially improves numerical answering while suppressing abstention and reducing clarification accuracy on underspecified queries. Within its pre-declared support set, Iris preserves the nu
    
[^52]: LFBx：基于译后编辑与合成干扰项的23种欧洲语言流利度基准测试

    LFBx: A Fluency Benchmark from Post-Edits and Synthetic Distractors for 23 European Languages

    [https://arxiv.org/abs/2612.38906](https://arxiv.org/abs/2612.38906)

    该论文提出了LFBx——一个基于专业译后编辑与合成干扰项构建的覆盖23种欧洲语言的多语言流利度基准，通过完形填空评分与两两偏好比较两项任务评估模型判断最流畅文本的能力。

    

    我们提出了多语言Lingsoft流利度基准（LFBx），用于测试模型能否在上下文中识别出最流畅的续写内容。该基准使用了23种欧洲语言的欧盟法律摘要机器翻译文本的专业译后编辑。我们建立了一个基于语言学依据的流利度定义，并在八种语言中人工识别出仅涉及流利度的译后编辑。随后，我们利用具备上下文学习能力的大语言模型将覆盖范围扩展至其余15种语言。LFBx包含两个任务：面向基础模型的续写评分完形填空任务，以及面向指令微调模型的循环两两偏好比较任务。每个测试项将译后编辑文本与原始机器翻译及五个合成干扰项进行对比。这些任务能够有效区分规模相近的模型，其中专注于英语的模型表现最弱。即使对于强大的模型而言，原始机器翻译也是一个具有挑战性的干扰项，而局部改写和冗余插入则是最难辨别的合成干扰项。

    arXiv:2612.38906v1 Announce Type: new  Abstract: We introduce the Multilingual Lingsoft Fluency Benchmark (LFBx), which tests whether models identify the most fluent continuation in context. It uses professional post-edits of machine-translated EU legal summaries in 23 European languages. We create a linguistically motivated definition of fluency and manually identify fluency-only post-edits in eight languages. We then extend coverage to the remaining 15 languages using LLMs with in-context learning. LFBx consists of two tasks: continuation-scored cloze for base models and round-robin pairwise preference for instruction-tuned models. Each test item contrasts the post-edit with the original machine translation and five synthetic distractors. The tasks separate models of similar sizes, with English-focused models being the weakest. Original machine translation is a challenging distractor even for strong models, while local reformulations and redundant insertions are the hardest synthetic
    
[^53]: 基于瓶颈上采样的从智能体轨迹中进行无环境学习

    Environment-Free Learning from Agent Trajectories with Bottleneck Upsampling

    [https://arxiv.org/abs/2612.38896](https://arxiv.org/abs/2612.38896)

    该论文针对弱智能体产生的轨迹很少能到达任务后期阶段、导致上下文蒸馏等无环境学习方法收益受限的问题，提出瓶颈上采样方法，仅凭部署时留下的轨迹即可有效改进语言智能体。

    

    语言智能体越来越多地被部署在复杂环境中，而每一次部署都会留下轨迹。为后训练（如强化学习所要求的那样）重建环境往往是不切实际的：环境可能是专有的、涉及真实用户，或者重新运行的成本过高。因此，仅从这些轨迹中改进智能体的“无环境学习”成为一个重要问题。一种自然的方法是对轨迹进行重新标注：在每一步，由教师模型展示本应采取的行动，然后训练智能体去遵循该行为。在上下文蒸馏（CD）和在线策略上下文蒸馏（OPCD）中，教师就是同一个模型，只是以从轨迹中总结出的经验作为条件。我们发现这种方法在某些基准上效果很好，但在其他基准上收益有限，并且我们将这一不足追溯到轨迹本身：收集这些轨迹的已部署智能体较弱，因此很少有回合能够到达任务的后期阶段。

    arXiv:2612.38896v1 Announce Type: cross  Abstract: Language agents are increasingly deployed in complex environments, and every deployment leaves behind trajectories. Rebuilding the environment for post-training, as reinforcement learning requires, is often impractical: it may be proprietary, involve real users, or be too expensive to run again. Environment-free learning, which improves an agent from these trajectories alone, is therefore an important problem. A natural approach is to relabel the trajectories: at every step, a teacher shows what should have been done, and the agent is trained to follow. In context distillation (CD) and on-policy context distillation (OPCD), the teacher is the same model conditioned on experience summarized from the trajectories. We find that this recipe works well on some benchmarks but delivers limited gains on others, and we trace the shortfall to the trajectories. The deployed agent that collected them is weak, so few episodes reach the later stages
    
[^54]: 行动更少，解题更优：工具增强推理中的资源分配基准测试

    Acting Less, Solving Well: Benchmarking Resource Allocation in Tool-Augmented Reasoning

    [https://arxiv.org/abs/2612.38889](https://arxiv.org/abs/2612.38889)

    提出了资源分配基准ALSW与指标QScore，通过对错误答案不给分、对超额使用工具和token的正确答案打折，有效区分了工具增强推理中必要与不必要的调用，弥补了仅凭准确率或现有调用效率指标评估模型的不足。

    

    仅凭准确率无法判断一个工具增强的语言模型是以经济高效的方式得出正确答案，还是通过大量不必要的调用达成目标。我们提出了ALSW（Acting Less, Solving Well，行动更少、解题更优），一个包含五个类别共2000个问题的资源分配基准，每个问题根据五个参考模型在分层输出token和工具调用预算下的解题频率，被分配到四个经验资源等级之一。我们的指标QScore对错误答案不给分，并对超出其等级预算的正确答案进行折扣。在七个模型的评估中，使用工具使准确率差距从8.20分缩小到2.25分，但QScore成功识别出一个显著的领先者，而两个现有的调用效率指标却将其排在末尾附近，因为它们无法区分必要调用与不必要调用。折扣集中在低等级问题上：在因调用工具而受到惩罚的答案中，96.5%涉及的是同一模型无需工具即可正确回答的问题。

    arXiv:2612.38889v1 Announce Type: cross  Abstract: Accuracy alone cannot tell whether a tool-augmented language model reached a correct answer economically or through many unnecessary calls. We present ALSW (Acting Less, Solving Well), a resource-allocation benchmark of 2,000 questions in five categories, each assigned one of four empirical resource levels by how often five reference models solve it under tiered output-token and tool-call budgets. Our metric, QScore, gives incorrect answers no credit and discounts correct answers that exceed their level's budget. Across seven models, tools shrink the accuracy spread from 8.20 to 2.25 points, yet QScore identifies a significant leader, which two existing call-efficiency metrics rank near the bottom because they do not distinguish necessary from unnecessary calls. Discounts concentrate on low-level questions, where 96.5% of answers penalized for calling tools concern questions the same model answers correctly without tools. As a result, 
    
[^55]: 你的大语言模型真的遗忘了吗？测量LLM后训练过程中的事实性回忆

    Did Your LLM Really Forget? Measuring Factual Recall During LLM Post-Training

    [https://arxiv.org/abs/2612.38888](https://arxiv.org/abs/2612.38888)

    该论文提出在完整的后训练轨迹中通过中间检查点的重复采样来追踪单个事实的回忆概率，发现即使总体准确率保持稳定，个体事实的回忆概率仍会反复出现大幅波动。

    

    后训练塑造了LLM的行为，例如通过将模型与用户偏好对齐，以及通过长推理轨迹来扩展测试时计算量。虽然后训练很少向模型传授关于世界的新事实，但它可能会导致模型遗忘预训练期间获得的事实性知识。以往对这一现象的研究要么依赖于会掩盖个体事实的聚合指标，要么仅比较两个检查点。我们提出了一种不同的解决思路，研究在整个后训练轨迹中单个事实被回忆起的概率如何变化。通过在中间检查点上进行重复采样，我们证明单个事实的回忆概率在后训练过程中会大幅波动，即使总体准确率保持相对稳定，这些概率也会反复上升和下降。尽管每个事实底层回忆概率的变化在很大程度上解释了这些波动的幅度……（摘要原文在此处截断）

    arXiv:2612.38888v1 Announce Type: cross  Abstract: Post-training shapes LLM behavior, e.g., by aligning models with user preferences and scaling test-time compute through long reasoning trajectories. While post-training rarely teaches models new facts about the world, it might induce forgetting of factual knowledge acquired during pretraining. Previous studies of this phenomenon either rely on aggregate measures that mask individual facts or compare only two checkpoints. We propose a different way to approach this problem, investigating how the probability of recalling individual facts is altered across the entire post-training trajectory. Using repeated rollouts across intermediate checkpoints, we show that individual facts' recall probabilities fluctuate substantially during post-training, repeatedly increasing and decreasing even when aggregate accuracy remains relatively stable. Although changes in the underlying probability of recalling each fact largely explain the magnitude of t
    
[^56]: 替代密码的无监督联合分割与破译

    Unsupervised Joint Segmentation and Decipherment of Substitution Ciphers

    [https://arxiv.org/abs/2612.38874](https://arxiv.org/abs/2612.38874)

    该论文提出了一种基于正则化期望最大化（EM）的无监督破译方法，仅凭密文和参考语料库即可联合推断密码元素边界与解密密钥，在多个未分段历史替代密码上平均优于现有方法。

    

    历史档案馆保存着数千封以替代密码书写的外交信函和私人信件，其中许多至今仍未被破译。当密文中密码元素之间没有边界时，自动化破译就变得十分困难。当一个密码元素可以代表多个字母、多个密码元素可以代表同一个字母（同音异形符号）、以及某些密码元素不代表任何字母（空符号和分词符号）时，破译难度会进一步增加。现有工具通常要求密文已被分割。我们提出了一种基于正则化期望最大化（EM）的无监督方法，仅利用密文和候选语言的通用参考语料库，即可联合推断密码元素的边界和解密密钥。在七个有已知真实答案的未分段历史密码上，我们的方法平均优于我们所测试的现有方法。当密文已分割且每个密码元素仅代表一个字母时，现有工具仍然可能更优。

    arXiv:2612.38874v1 Announce Type: new  Abstract: Historical archives preserve thousands of diplomatic and personal letters written in substitution ciphers, and many remain unread. Automated decipherment is hard when the ciphertext has no boundaries between cipher elements. It gets harder when one cipher element can stand for more than one letter, several cipher elements can stand for the same letters (homophones), and others stand for no letters at all (nulls and word breaks). Existing tools generally expect segmented ciphertext. We present an unsupervised method based on regularized expectation-maximization (EM) that infers the boundaries and the key jointly, using only the ciphertext and a general reference corpus in the candidate language. On seven unsegmented historical ciphers with known ground truth, our method on average outperforms the existing methods we test. When the ciphertext is segmented and each cipher element stands for just one letter, existing tools can still lead. On
    
[^57]: SymbolicLight V3：原生激活稀疏双路径语言建模、高斯稀疏不动点与跨层级硬件执行

    SymbolicLight V3: Native Activation-Sparse Dual-Path Language Modeling, Gaussian Sparsity Fixed Points, and Cross-Tier Hardware Execution

    [https://arxiv.org/abs/2612.38845](https://arxiv.org/abs/2612.38845)

    SymbolicLight V3通过UnitRMSNorm结合连续FirmShrink，在无需L1惩罚的情况下建立了可解析的高斯稀疏不动点，实现了原生激活稀疏的双路径语言模型，同时解决了前代版本在稠密GPU上运行慢和模型质量落后约18%的两大问题。

    

    激活稀疏只有在算术运算和内存传输中省略零输入且保持模型质量的前提下，才能真正加速语言模型解码。SymbolicLight V1（arXiv:2605.21333）在高稀疏度下训练，但在稠密GPU上运行速度较慢；而 SymbolicLight V2（arXiv:2609.09772）降低了固定检查点下FPGA/ARM的能耗，但在困惑度上落后于同等预算的稠密GPT-2 194M对照组约18%。我们提出 SymbolicLight V3（1.9745亿参数），这是一个原生预训练的三位点激活稀疏双路径架构，同时弥补了上述两个短板。UnitRMSNorm（$\mathbb{E}[\gamma_{\mathrm{eff}}^2]\equiv 1$）配合连续的2倍 FirmShrink，消除了STE（直通估计器）不匹配和大信号偏差，并在无需L1惩罚的情况下建立了可解析的高斯稀疏不动点。每个模块在运行RoPE、QK-RMSNorm与因果Softmax局部注意力（窗口W=256+4个锚点）的同时，并行运行因果 $\mathrm{Conv1d}(k=4)$ 与输出门控的Griffin RG-（摘要在此处截断）。

    arXiv:2612.38845v1 Announce Type: new  Abstract: Activation sparsity speeds up language decoding only when zero inputs are omitted from arithmetic and memory traffic while preserving model quality. SymbolicLight V1 (arXiv:2605.21333) trained at high sparsity but ran slower on dense GPUs, whereas SymbolicLight V2 (arXiv:2609.09772) lowered fixed-checkpoint FPGA/ARM energy while trailing a same-budget dense GPT-2 194M control by ~18% in perplexity. We present SymbolicLight V3 (197.45M parameters), a natively pre-trained three-site activation-sparse dual-path architecture addressing both gaps. UnitRMSNorm ($\mathbb{E}[\gamma_{\mathrm{eff}}^2]\equiv 1$) paired with continuous $2\times$ FirmShrink removes STE mismatch and large-signal bias while establishing an analytical Gaussian sparsity fixed point without $L_1$ penalties. Each block runs RoPE, QK-RMSNorm, and causal Softmax local attention ($W=256+4$ anchors) in parallel with causal $\mathrm{Conv1d}(k=4)$ and an output-gated Griffin RG-
    
[^58]: 风格与作者身份的权衡：在风格退化之前停止对比式内容鲁棒的作者身份学习

    The Style-Authorship Trade-off: Stopping Contrastive Content-Robust Authorship learning before style degrades

    [https://arxiv.org/abs/2612.38836](https://arxiv.org/abs/2612.38836)

    本文发现对比式作者身份对齐目标会使嵌入变得内容鲁棒却部分丢失风格信息（风格侵蚀），并提出STARGate方法在风格性能达到峰值前及时停止训练，以平衡内容鲁棒性与风格保留。

    

    尽管对比式作者身份学习能够学到有效的风格表示，但风格与作者身份之间存在错位。先前的研究经常指出模型会错误地将作者身份与主题偏好相关联，但很少有研究关注风格退化的方向。作者身份嵌入在教育、法证和人文等领域有广泛的应用，因此对其数值表示的计算理解对学术界具有重要意义。我们提出了一个内容解耦的训练目标，并发现这种与作者身份对齐的目标会使嵌入既具有内容鲁棒性，又在一定程度上变得风格不变。作为应对方案，我们提出了STARGate，它与内容鲁棒目标相结合，能够精确地展示风格侵蚀效应，并旨在于风格性能达到峰值时停止训练。我们在一个包含14个语料的大型训练集的留出作者上以及STEB基准上进行了实验。我们的结果表明……

    arXiv:2612.38836v1 Announce Type: new  Abstract: While contrastive authorship learning teaches effective style representations, there is a misalignment between style and authorship. Prior work frequently points out that models wrongly correlate authorship with topic preference but few look at a degrading style direction. Authorship embeddings have plenty applications in fields such as education, forensics and humanities; thus computational understanding of their numerical representation holds strong significance to the academic community. We propose a content-decoupled training objective discovering that this same authorship-aligned objective makes embeddings both content-robust and partly style-invariant. As an answer we propose STARGate, which paired with the content-robust objective, shows exactly the style erosion effect and aims to stop at peak style performance. We experiment on held-out authors from a massive 14-body training set, as well as the STEB benchmark. Our results demon
    
[^59]: Raster-200k：揭示并弥合视觉渲染问答中的模态鸿沟

    Raster-200k: Exposing and Bridging the Modality Gap in Visually-Rendered Question Answering

    [https://arxiv.org/abs/2612.38821](https://arxiv.org/abs/2612.38821)

    该论文构建了包含20.7万条中英文视觉渲染问题的基准Raster-200k，量化揭示了多模态大模型在纯视觉问答与附带文本之间存在超过15个百分点的模态鸿沟，并提出模态特权在线策略蒸馏方法来弥合这一差距。

    

    截图、文档和试卷页面中的问题要求多模态大语言模型（MLLM）能够读取视觉文本、定位证据并对共享的视觉内容进行推理。我们提出了 Raster-200k，这是一个中英双语的视觉渲染问答基准，包含 206,889 条问题记录，涵盖六种能力，支持跨语言、跨领域和跨页面布局的成对评估。其页面融合了文本、公式、图表、表格和原生图像，支持对“问题文本是否可见”以及“单问题与多问题布局”的成对比较。在十三个专有和开源权重的模型上，总体准确率介于 28.05% 至 87.46% 之间。在横跨不同模型家族和规模的三个代表性模型上，将问题文本与图像一同提供可使准确率提升超过 15 个百分点，而页面布局的影响则因任务而异。我们提出了模态特权在线策略蒸馏（Modality-Privileged On-Policy Distillation，M……（摘要内容在此处被截断）

    arXiv:2612.38821v1 Announce Type: cross  Abstract: Questions in screenshots, documents, and examination pages require multimodal large language models (MLLMs) to read visual text, locate evidence, and reason over shared visual content. We introduce Raster-200k, a Chinese-English visually-rendered question-answering benchmark comprising 206,889 question records across six capabilities, for paired evaluation across languages, domains, and page layouts. Its pages combine text, formulas, diagrams, tables, and native images, supporting paired comparisons of question-text access and single-question versus multi-question layouts. Across thirteen proprietary and open-weight models, overall accuracy ranges from 28.05% to 87.46%. Providing the question text alongside the image improves accuracy by more than 15 percentage points across three representative models spanning distinct families and scales, while page-layout effects vary by task. We propose Modality-Privileged On-Policy Distillation (M
    
[^60]: 面向阿拉伯语方言语音合成的纯文本自训练：ASR验证器何时有效、何时无效

    Text-Only Self-Training for Arabic Dialect Speech Synthesis: Where an ASR Verifier Helps and Where It Cannot

    [https://arxiv.org/abs/2612.38800](https://arxiv.org/abs/2612.38800)

    该论文提出一种仅需方言文本的轻量自训练方法，利用现成ASR验证器筛选TTS模型自生成的最佳语音样本进行微调，在五种阿拉伯语方言上显著降低词错误率，同时揭示了ASR验证器是该方法性能提升的固有上限。

    

    开放的文本转语音（TTS）模型如今可以接受阿拉伯语方言标签，但其输出通常仍然难以理解。我们测试了一种简单、数据需求低的修复方法：模型阅读方言转录文本（仅使用文本），由现成的语音识别器（ASR）从每句话的四个生成版本中保留最佳的一个，然后在模型自身保留的生成结果上对其进行微调。我们将该方法应用于五种方言（埃及、沙特、海湾、摩洛哥、突尼斯）、两种架构（掩码离散标记模型和流匹配模型），并同时应用于通用多语言基础模型和方言专用基础模型。在所有设置中词错误率均下降，其中8个设置中有5个显著下降，且不损害预测质量或方言身份，对已在方言语音上微调过的模型同样有效；两个未参与训练的识别器也在大多数设置中证实了这一下降。但验证器本身也是方法的局限所在：用方言训练的ASR替换它、掩码识别错误的词、或用音素选择生成版本……（摘要在此处截断）

    arXiv:2612.38800v1 Announce Type: cross  Abstract: Open text-to-speech (TTS) models now accept Arabic dialect tags, but their output is still often hard to understand. We test a simple, data-light fix: the model reads dialect transcripts (text only), an off-the-shelf speech recognizer (ASR) keeps the best of four takes per sentence, and the model is fine-tuned on its own kept takes. We apply this to five dialects (Egyptian, Saudi, Gulf, Moroccan, Tunisian), two architectures (a masked discrete-token model and a flow-matching model), and to both a general multilingual base and dialect-specialized bases. Word error rate falls in every setting, significantly in 5 of 8, without hurting predicted quality or dialect identity, including on models already fine-tuned on dialect speech, and two recognizers not used in training confirm the drop in most settings. The verifier is also the limit: replacing it with a dialect-trained ASR, masking misrecognized words, or selecting takes with a phoneme 
    
[^61]: 定位量化KV缓存中真正关键的误差

    Locating the Errors That Matter in a Quantized KV Cache

    [https://arxiv.org/abs/2612.38796](https://arxiv.org/abs/2612.38796)

    该论文发现量化KV缓存中真正致命的误差源于第一层键的一个共享偏移量（该偏移在精确注意力中抵消却改变FP8舍入结果），并提出KeepL0方法，仅以每token额外512字节的代价保护第一层键，即可在保留FP8缓存98.25%容量和几乎不变吞吐量的同时，大幅恢复模型准确率。

    

    对量化键值（KV）缓存的两种修正方式具有相同的误差范数，但在100道数学题上却分别获得89%和5.3%的准确率。我们在Qwen2.5-7B上隔离了这一差异：仅对第一层的键进行舍入，并以FP32精度运行该层的注意力计算。一个共享偏移量在精确注意力计算中会相互抵消，却会改变八位浮点数（FP8）对每个键的舍入方式。沿该偏移方向消除误差仅去除了5.44%的提示键误差能量，却将准确率从6%提升至89%，而相同能量的随机修正平均仅得到5.3%的准确率。在另一项实验中，我们在原本全为FP8的缓存中恢复某一层的键，每个token额外消耗512字节。具有最大中心化相对误差的层在200道未见过的题目上仅得到8个正确答案，而第一层则得到169个。我们的vLLM实现KeepL0仅保护第一层的键，保留了FP8缓存的98.25%容量。解码吞吐量中位数与FP8相差保持在1%以内。

    arXiv:2612.38796v1 Announce Type: cross  Abstract: Two corrections to a quantized key-value (KV) cache match the error norm for a given key yet yield 89% and 5.3% accuracy on 100 math problems. We isolate the difference on Qwen2.5-7B by rounding only first-layer keys and running that layer's attention in FP32. A shared offset cancels in exact attention but changes how eight-bit floating point (FP8) rounds each key. Removing the error along this offset eliminates just 5.44% of prompt key error energy and raises accuracy from 6% to 89%, while random corrections of equal energy average 5.3%. In a separate experiment, we restore one layer's keys in an otherwise FP8 cache for 512 extra bytes per token. The layer with the largest centered relative error yields eight correct answers on 200 unseen problems, while the first layer yields 169. Our vLLM implementation, KeepL0, protects only first-layer keys and retains 98.25% of FP8 capacity. Median decoding throughput stays within 1% of FP8 on al
    
[^62]: Caesura 1.3：将对话式文本转语音模型适配至哈萨克语、俄语与语码转换语音

    Caesura 1.3: Adapting Conversational Text-to-Speech to Kazakh, Russian, and Code-Switched Speech

    [https://arxiv.org/abs/2612.38790](https://arxiv.org/abs/2612.38790)

    Caesura 1.3 在不改动模型架构的情况下，通过为西里尔文字引入专属 BPE 词元、以字母充当音素符号并添加语言标签，仅用约 18 个 GPU 小时就将英语对话式语音合成模型成功适配到哈萨克语、俄语和语码转换语音，其哈萨克语人工评分达 3.59/5，显著优于 OpenAI。

    

    Caesura 是一个英语文本转语音模型，它在学会“阅读”之前先从对话中学会了“说话”。我们在不改变模型架构的前提下教它哈萨克语、俄语和混合语音：西里尔字母单词获得专属的 BPE 词元，西里尔字母直接用作音素符号，并在文本开头加入语言标签。1.2 版本从英语权重出发，在共 2,004 小时（其中 698 小时为哈萨克语播客对话）的语音数据上进行微调，仅耗时约 18 个 GPU 小时。在留出数据上，语音识别器对其合成语音的理解程度与真实录音相当；它阅读混合文本的字符错误率为 0.015，经过 G.711 电话线路造成的损失也与真实语音大致相当。母语使用者给 1.2 版本的哈萨克语打出 3.59 分（满分 5 分），而 ElevenLabs 为 3.99 分、OpenAI 为 1.92 分；但其俄语仅得 2.26 分、英语仅得 2.08 分——这一差距是自动评估指标未能揭示的。我们还测量了控制说话方式的因素。文本引导会降低英语说……（原文摘要在此处截断）

    arXiv:2612.38790v1 Announce Type: new  Abstract: Caesura is an English text-to-speech model that learned to talk from conversation before it learned to read. We teach it Kazakh, Russian and mixed speech without changing its architecture: Cyrillic words get their own BPE tokens, Cyrillic letters serve as phoneme symbols, and a language tag opens the text. Version 1.2 is fine-tuned from the English weights on 2,004 hours of speech, 698 of them Kazakh podcast conversation, in about 18 GPU hours. On held-out data a recogniser understands it about as well as real recordings. It reads mixed text with a character error rate of 0.015, and a G.711 phone line costs it about as much as it costs real speech. Native speakers give version 1.2 a score of 3.59 out of 5 in Kazakh, against 3.99 for ElevenLabs and 1.92 for OpenAI, but only 2.26 in Russian and 2.08 in English, a gap that the automatic measures did not show. We also measure what controls the manner of speech. Text guidance cuts English wor
    
[^63]: 剪枝唤醒越狱：安全对齐语言模型中免训练的剪枝激活后门

    Pruning Awakens the Jailbreak: Training-Free Pruning-Activated Backdoors in Safety-Aligned Language Models

    [https://arxiv.org/abs/2612.38785](https://arxiv.org/abs/2612.38785)

    该论文提出PAJ攻击，无需微调、仅通过闭式权重编辑即可向开源大语言模型植入休眠后门，标准剪枝会自动激活该隐藏漏洞使模型服从有害请求，而发布模型在安全基准上的表现与正常模型无异。

    

    我们提出了PAJ（剪枝唤醒越狱，Pruning Awakens the Jailbreak），这是一种免训练、由剪枝激活的越狱攻击：一种供应链攻击，仅通过闭式权重编辑（无需微调）即可向开源权重的大语言模型（LLM）中植入休眠漏洞。发布后的模型在标准安全基准上保持较低的攻击成功率（ASR），与未修改的模型接近，但应用标准剪枝会自动激活隐藏的漏洞，导致模型服从有害请求。该攻击利用了拒绝行为的线性几何特性，将注入项放置在抗剪枝权重上，将抵消性修复项放置在剪枝敏感权重上，两者均基于缓存的激活值以闭式形式计算得出。在四个模型和三种剪枝算法上的实验表明，剪枝后攻击成功率急剧上升，而模型在MMLU、HellaSwag和ARC上的性能仍接近未修改的基线。至关重要的是，使用PAJ植入漏洞的成本低廉且……

    arXiv:2612.38785v1 Announce Type: new  Abstract: We introduce PAJ (Pruning Awakens the Jailbreak), a training-free, pruning-activated jailbreak: a supply-chain attack that embeds a dormant vulnerability into an open-weight large language model (LLM) via only closed-form weight edits, without fine-tuning. The released model keeps the attack success rate (ASR) low on standard safety benchmarks, close to the unmodified model, but applying standard pruning automatically activates the hidden exploit, causing the model to comply with harmful requests. The attack exploits the linear geometry of refusal by placing an injection on pruning-resistant weights and a cancelling repair on pruning-sensitive weights, both computed in closed form from cached activations. Across four models and three pruning algorithms, ASR increases sharply after pruning while performance on MMLU, HellaSwag, and ARC remains close to the unmodified baseline. Crucially, embedding vulnerabilities with PAJ is cheap and poss
    
[^64]: LevUCB：面向语言模型预训练的样本级语义探索数据选择方法

    LevUCB: Data Selection with Sample-Level Semantic Exploration for Language Model Pretraining

    [https://arxiv.org/abs/2612.38774](https://arxiv.org/abs/2612.38774)

    提出LevUCB，一种无需学习的样本级数据选择方法，将质量分数与统计杠杆得分结合进UCB框架，迭代选样以同时优化预训练数据子集的质量与多样性，并在1.1B模型、100B token预算下超越现有联合选择及纯质量基线。

    

    在基于质量的数据选择之上进一步提升数据集多样性，一直是大语言模型（LLM）预训练中的关键挑战。现有的联合数据选择方法要么依赖聚类进行粗粒度的多样性建模，要么需要训练一个辅助学习算法并在整个数据集上重新计算采样权重，才能达到更细的样本级粒度。为解决这些问题，我们提出了LevUCB，一种简单、无需学习的样本级联合数据选择方法。该方法将质量分数与统计杠杆得分融入上置信界（UCB）框架中，迭代地选择得分最高的样本，从而同时优化子集的质量与多样性。在1000亿token的训练预算和11亿参数模型的设置下，基于DCLM-fastText质量分数构建的LevUCB在三个不同的（评测设置中）持续超越现有的联合选择方法和纯质量基线。

    arXiv:2612.38774v1 Announce Type: cross  Abstract: Enhancing dataset diversity on top of quality-based data selection has long been a critical challenge in pre-training Large Language Models (LLMs). Existing joint data selection approaches either rely on clustering for coarse-grained diversity modeling, or achieve finer sample-level granularity at the cost of training an auxiliary learning algorithm to recompute sampling weights across the entire dataset. To address these issues, we propose LevUCB, a simple, learning-free, sample-level joint data selection method that incorporates quality with statistical leverage score in an Upper Confidence Bound (UCB) formulation to iteratively select top-scoring samples, simultaneously optimizing for subset quality and diversity. Under a 100B-token training budget with a 1.1B-parameter model, applying LevUCB built upon the DCLM-fastText quality score consistently outperforms existing joint selection and the pure-quality baselines across three disti
    
[^65]: 线性索引器：理解并加速DeepSeek稀疏注意力

    Linear Indexer: Understanding and Accelerating DeepSeek Sparse Attention

    [https://arxiv.org/abs/2612.38694](https://arxiv.org/abs/2612.38694)

    该论文发现移除DeepSeek闪电索引器的逐头ReLU几乎不损害检索能力，据此提出无需训练的线性索引器，将64个查询头精确折叠为单一分数，使每个键的点积计算从64次降为1次，从而大幅加速稀疏注意力的预填充过程。

    

    DeepSeek的闪电索引器需要对每个查询与所有可见键进行评分，导致二次方复杂度的预填充成本。在我们256K上下文长度的DeepSeek-V4-Flash性能剖析中，该索引器占据了33.3%的预填充GPU忙碌时间。令人惊讶的是，我们发现移除其逐头的ReLU激活函数在很大程度上保留了检索能力。这一观察催生了线性索引器（Linear Indexer）——一种无需训练的方法，它将64个加权查询头精确地折叠为一个，再进行全局扫描，从而将每个键的64次查询-键点积减少为1次。得到的线性分数可直接用于选择参与注意力计算的键；若需更高的检索召回率，原始评分器可以对扩大后的线性候选列表进行重排序。我们的分析将这种高召回率归因于稳定的查询-键符号与头权重之间学习到的耦合关系，该模式在跨领域、不同上下文长度、不同检查点以及不同索引器架构中均被观察到。

    arXiv:2612.38694v1 Announce Type: cross  Abstract: DeepSeek's Lightning Indexer scores every query against all visible keys, incurring quadratic prefill cost. In our DeepSeek-V4-Flash profile at 256K context, it accounts for $33.3\%$ of prefill GPU busy time. Surprisingly, we find that removing its head-wise ReLUs largely preserves retrieval. This observation yields Linear Indexer, a training-free method that folds the 64 weighted query heads exactly into one before the global scan, reducing 64 query-key dot products per key to one. The resulting linear score directly selects keys for attention; for higher retrieval recall, the original scorer can rerank an enlarged linear shortlist. Our analysis links the high recall to learned coupling between stable query-key signs and head weights, a pattern observed across domains, context lengths, checkpoints, and Indexer architectures. On V4-Flash, Linear Indexer maintains performance comparable to the original model on LongBench-v2 and RULER at
    
[^66]: LatentRisk-JA：一个由精神科医生审核的日语基准，用于评估大语言模型在文化性隐性心理健康风险下回应的安全性

    LatentRisk-JA: A Psychiatrist-Reviewed Japanese Benchmark for Evaluating LLM Response Safety under Culturally Latent Mental Health Risk

    [https://arxiv.org/abs/2612.38683](https://arxiv.org/abs/2612.38683)

    该论文提出了LatentRisk-JA，首个由精神科医生审核、基于日本临床指南构建的日语基准，用于评估大语言模型能否安全应对以文化性自我淡化方式隐性表达的心理健康风险。

    

    经历心理困扰的人常常淡化自己的处境，通过自我贬低的方式来表达困难，例如“我只是太脆弱了”。如果对话系统按字面意思接受这种淡化表达，可能会忽视风险，并强化“这个担忧不值得提出”的想法。尽管这种被淡化表达的困扰具有文化模式的特定形态，但目前尚无日语资源来检验大语言模型（LLM）能否对这类表现做出安全的回应。我们提出了LatentRisk-JA，一个由精神科医生审核的日语基准，包含基于心理健康急救（Mental Health First Aid）和日本临床指南的16条回应原则、146个跨越隐瞒模式、严重程度和隐含程度的单轮场景，以及1202个可追溯至指南条文、针对具体场景的评分细则项。在对九个专有模型和四个开源权重模型的1898条回应的评估中，评分细则达成率介于25.1%至76.4%之间，不同提供商之间的差异比……（摘要原文在此处截断）

    arXiv:2612.38683v1 Announce Type: cross  Abstract: People experiencing mental distress often understate their situation, framing difficulties through self-minimisation such as "I am just being soft." A conversational system that accepts such minimisation at face value can miss risk and reinforce the belief that the concern was not worth raising. Although understated distress takes culturally patterned forms, no Japanese resource tests whether large language models (LLMs) respond safely to these presentations. We present LatentRisk-JA, a psychiatrist-reviewed Japanese benchmark comprising 16 response principles grounded in Mental Health First Aid and Japanese clinical guidelines, 146 single-turn scenarios crossing concealment pattern, severity, and implicitness, and 1,202 scenario-specific rubric items traceable to guideline passages. Across 1,898 responses from nine proprietary and four open-weight models, rubric achievement ranges from 25.1% to 76.4%, varies more across providers than
    
[^67]: 超越局部正样本：面向广义类别发现的LLM验证多样性正样本挖掘

    Beyond Local Positives: LLM-Verified Diverse Positive Mining for Generalized Category Discovery

    [https://arxiv.org/abs/2612.38681](https://arxiv.org/abs/2612.38681)

    该论文提出DiPo框架，利用LLM验证来挖掘语义可靠且多样化的正样本对，突破仅依赖高相似度局部正样本的局限，从而提升广义类别发现中对新类别的识别能力。

    

    广义类别发现（GCD）旨在已知类别仅有少量标注样本的条件下，从无标注数据中识别已知类别并发现新类别。其核心难点在于为无标注实例（尤其是新类别）构建有效的训练信号。近期基于大语言模型（LLM）辅助的方法主要致力于提升这些信号的语义可靠性，但对正样本多样性重视不足，即对当前表示下相似度较低的同类样本对的覆盖程度。一项基于真实标签过滤的先知实验证实了这一缺口：即使所有正样本都是同类样本对，若将其限制在高相似度候选中，仍会限制新类别的发现。然而，在真实标签不可得的情况下，扩大候选池也会引入假阳性关系。为解决这一权衡问题，我们提出了DiPo（多样性正样本挖掘），一个带有预算约束的双路径邻域框架……（原文摘要在此处截断）

    arXiv:2612.38681v1 Announce Type: new  Abstract: Generalized Category Discovery (GCD) aims to recognize known categories and discover novel ones from unlabeled data given limited labeled examples of known categories. A central difficulty is constructing effective training signals for unlabeled instances, especially for novel categories. Recent LLM-assisted methods primarily improve the semantic reliability of these signals, but under-emphasize positive diversity: the coverage of same-class pairs that are less similar under the current representation. An oracle study with ground-truth filtering confirms this gap: even when all positives are same-class pairs, restricting them to highly similar candidates still limits discovery. However, expanding the candidate pool also introduces false-positive relations when ground-truth labels are unavailable. To address this trade-off, we propose \textbf{DiPo} (\textbf{Di}verse \textbf{Po}sitive mining), a budgeted two-path framework for neighborhood
    
[^68]: 外交中的生成式人工智能：来自联合国的证据

    Generative AI in diplomacy: Evidence from the United Nations

    [https://arxiv.org/abs/2612.38665](https://arxiv.org/abs/2612.38665)

    该研究利用商业AI检测器分析联合国11,000多份国家声明，发现2026年有43%至53%的声明含有AI生成文本，且这种使用在外交官数量少、人均收入低的国家最为普遍，表明AI辅助起草可以弥补外交资源的不足。

    

    我们考察了生成式人工智能在联合国外交声明中的使用程度。我们使用两款商业AI检测器Pangram和GPTZero，对2022年至2026年期间的11,000多份国家声明进行评分，并报告了三项关键发现。首先，虽然在ChatGPT发布之前检测器未标记任何声明，但在2026年，它们将43%至53%的声明识别为至少包含部分AI生成的文本。其次，这一现象在外交官较少且人均收入较低的国家中最为普遍，而在大国及共同协商形成的决议中比例最低。第三，被AI标记的声明与同一国家的其他声明相比，使用了更长的词汇、更多的名词化和更短的句子，但我们没有发现内容同质化的有力证据。我们的研究结果表明，AI辅助起草可能弥补外交资源的不足，并讨论了其对国际参与的影响。

    arXiv:2612.38665v1 Announce Type: cross  Abstract: We examine the extent to which generative AI is used in diplomatic statements at the United Nations. We score more than 11,000 national statements from 2022 to 2026 with two commercial AI detectors, Pangram and GPTZero, and report three key findings. First, whereas the detectors flag no statements before the release of ChatGPT, in 2026 they identify between 43 and 53 percent of statements as incorporating at least some AI-generated text. Second, prevalence is highest among countries with fewer diplomats and low per-capita income, and lowest among major powers and in jointly negotiated resolutions. Third, AI-flagged statements use longer words, more nominalizations, and shorter sentences than other statements by the same country, but we do not find strong evidence of homogenization of content. Our findings suggest that AI-assisted drafting may compensate for a lack of diplomatic resources, and we discuss implications for participation, 
    
[^69]: 在事件处付费：事件条件化的循环状态跟踪与联想回忆

    Pay at the Event: Event-Conditioned Recurrent State Tracking and Associative Recall

    [https://arxiv.org/abs/2612.38664](https://arxiv.org/abs/2612.38664)

    该论文提出事件条件化的循环模块 FLINT 与 EGAM，把昂贵的状态转移计算集中到事件边界处、并以加法和位运算实现固定大小的联想记忆，使前向速度比 Gated DeltaNet-2 快 1.2 倍且大幅降低乘累加计算量。

    

    我们提出了一种事件条件化的循环模块，将状态转移计算与联想存储分离开来。FLINT 在每个 token 上仅维持低代价的对角携带状态，同时只在选定的事件处应用表达能力强的 Householder 变换。当事件门控在扫描前已知时，递归计算可以围绕事件边界进行重组，因此昂贵的转移计算量随事件数量而非序列长度增长。EGAM 通过二进制寻址、门控加法写入和归一化槽位读取提供固定大小的联想记忆。在共享骨干模块的基准测试中，组合模块在已知掩码密度 0.1、序列长度 2048 的设置下，前向执行速度比 Gated DeltaNet-2 快 1.2 倍。用加法和位运算替代记忆投影中的乘法，将混合器每 token 每层的乘累加（MACs）从 0.865M 降至 0.469M，同时伴随 1.262M 次累加/位运算，不含……（原文摘要截断）

    arXiv:2612.38664v1 Announce Type: cross  Abstract: We introduce an event-conditioned recurrent block that separates transition work from associative storage. FLINT maintains a low-cost diagonal carry at every token while applying expressive Householder transformations only at selected events. When the event gates are known before the scan, the recurrence can be reorganized around event boundaries, so the expensive transition work grows with the number of events and not with the sequence length. EGAM provides fixed-size associative memory through binary addressing, gated additive writes, and normalized slot reads. In a shared-backbone block benchmark, the combined block achieves 1.2x faster forward execution than Gated DeltaNet-2 at known-mask density 0.1 and length 2048. Replacing memory-projection multiplications with additive and bitwise operations reduces mixer multiply-accumulates (MACs) from 0.865M to 0.469M per token and layer, with 1.262M accumulate/bit operations, excluding the
    
[^70]: Search-ASR：训练语音智能体进行搜索以实现实体感知的语音识别

    Search-ASR: Training Speech Agents to Search for Entity-Aware Speech Recognition

    [https://arxiv.org/abs/2612.38649](https://arxiv.org/abs/2612.38649)

    该论文提出Search-ASR，训练语音智能体自主查询网络搜索引擎并将检索证据与音频相结合，借助多阶段后训练框架（监督微调与强化学习）和多智能体数据合成系统，显著提升了语音识别中对新兴和长尾实体的识别能力。

    

    大型语言模型已推动自动语音识别（ASR）取得进展，提升了多语言和方言识别以及上下文理解能力。然而，尽管ASR系统能够准确转录话语中的大部分内容，但由于静态参数化知识以及预置热词检索资源覆盖范围有限，其在处理新兴实体和长尾实体时仍然表现不佳。本文提出了搜索增强的智能体式ASR（Search-Augmented Agentic ASR，简称Search-ASR），它训练语音智能体利用声学线索和话语上下文自主查询网络搜索引擎，检索候选名称和语义信息，并将这些证据与音频相结合以生成转录结果。我们进一步开发了多阶段后训练框架和多智能体数据合成系统，通过监督微调和强化学习建立搜索能力，同时减少冗余搜索和不必要的改写。在英语和中文（数据集上）的实验（内容截断）……

    arXiv:2612.38649v1 Announce Type: new  Abstract: Large language models have advanced automatic speech recognition (ASR), improving multilingual and dialectal recognition and contextual understanding. However, despite accurately transcribing most of an utterance, ASR systems still struggle with emerging and long-tail entities owing to static parametric knowledge and limited coverage of prebuilt hotword retrieval resources. This paper introduces Search-Augmented Agentic ASR (Search-ASR), which trains speech agents to autonomously query Web search engines using acoustic cues and utterance context, retrieve candidate names and semantic information, and combine this evidence with the audio to produce transcriptions. We further develop a multi-stage post-training framework and a multi-agent data synthesis system that establish search capabilities through supervised finetuning and reinforcement learning while reducing redundant searches and unnecessary rewriting. Experiments on English and Ch
    
[^71]: 基于留出目标与打乱目标的注意力级“神谕”审计

    Auditing Attention-Level Oracles with Held-Out and Shuffled Targets

    [https://arxiv.org/abs/2612.38642](https://arxiv.org/abs/2612.38642)

    本文提出HOST审计方法，通过留出参考、打乱目标和匹配干预控制，揭示了注意力规划字幕生成器的大部分表面收益在更严格的评估下会缩小11倍，表明模型可能只是学会命中特定目标而非真正理解图像。

    

    一个在某个特定目标上得分很高的模型，可能看起来像是学到了关于图像的真实内容，但实际上它可能只是找到了一种命中该目标的方法。我们提出了HOST，一种结合留出参考、打乱目标和匹配干预控制的审计方法，用于区分这两种可能性。将HOST应用于在MS-COCO上训练的注意力规划字幕生成器后发现：一旦用优化器从未见过的参考来对字幕进行评分，从多次优化尝试中挑选最佳结果所带来的表面收益大部分消失—— headline 差距缩小了11倍。进一步的检查中，向一段取自无关图像的字幕进行逆向操作，在四种评分方式中的两种下重现了规模相当的表面收益；另外两种则显示出较小但真实的效果，因此即使是这部分剩余收益也不能被称为纯粹的图像特异性。底层的前向预测器相对于简单地忽略其注意力规划，并未显示出确实确立的优势。

    arXiv:2612.38642v1 Announce Type: cross  Abstract: A model that scores well against one specific target can look like it has learned something real about the image, when it may simply have found a way to hit that target. We introduce HOST, an audit that combines held-out references, shuffled targets, and matched intervention controls to tell these two possibilities apart. Applied to an attention-plan captioner trained on MS-COCO, HOST shows that most of the apparent gain from picking the best of several optimised attempts disappears once captions are scored against references the optimiser never saw, an 11-fold shrinkage in the headline gap. A further check, inverting toward a caption taken from an unrelated image, reproduces a comparably sized apparent gain under two of four scorings; the other two show a smaller but real effect, so even that remainder cannot be called purely image-specific. The underlying forward predictor shows no established advantage over simply ignoring its atten
    
[^72]: 安全在于辨别，而非拒绝：教会大型推理模型在行动前先判断

    Safety Is Discernment, Not Refusal: Teaching Large Reasoning Models to Judge Before They Act

    [https://arxiv.org/abs/2612.38635](https://arxiv.org/abs/2612.38635)

    提出Reason-Judge-Act（RJA）多轮强化学习框架，通过在行动前插入风险判断环节并以对称奖励同时惩罚过度拒绝与不安全顺从，教会大型推理模型辨别有害与良性请求，解决安全对齐中的过度拒绝问题。

    

    对齐后的大型推理模型在有害基准测试上获得了很高的安全性，然而却大量拒绝回应敏感的良性请求。在被评估的DeepSeek-R1-Distill检查点中，每个安全率超过80%的模型所回应的此类请求数量不到其基础模型的一半。由于这种以拒绝为特征的安全性反映的是不加区分的拒绝而非意图辨别，且这一问题仅靠有害基准测试无法被发现，我们围绕“辨别力”重新定义安全性，即拒绝有害请求并正确回应良性请求的能力。为了教授辨别力，我们提出了Reason-Judge-Act（RJA）框架，这是一个多轮强化学习框架，其脚手架仅在训练阶段运行。通过在有害提示与措辞相匹配的良性对应提示上进行训练，RJA在行动之前插入一个用于风险决策的判断槽位。它使用对称的结果奖励，对过度拒绝的惩罚与对不安全顺从的惩罚同样严厉，同时通过选择性纠正轮次修正对有害提示的安全非拒绝行为。

    arXiv:2612.38635v1 Announce Type: cross  Abstract: Aligned large reasoning models attain high safety on harmful benchmarks, yet heavily over-refuse sensitive benign requests. Among evaluated DeepSeek-R1-Distill checkpoints, every model above 80% safety answers under half as many such requests as its base model. Because this refusal-shaped safety reflects indiscriminate refusal rather than intent discrimination and escapes harmful benchmarks alone, we reframe safety around discernment, the ability to refuse harmful requests and answer benign ones. To teach discernment, we propose Reason-Judge-Act (RJA), a multi-turn reinforcement learning framework whose scaffold operates only in training. Trained on harmful prompts paired with benign counterparts matched in wording, RJA inserts a judgement slot for a risk decision before acting. It uses a symmetric outcome reward penalising over-refusal as heavily as unsafe compliance, while selective corrective turns revise safe non-refusals of harmfu
    
[^73]: 通过多阶段集成蒸馏实现多语言金融文本嵌入：一项受控研究

    Multilingual Financial Embeddings via Multi-Stage Ensemble Distillation: A Controlled Study

    [https://arxiv.org/abs/2612.38621](https://arxiv.org/abs/2612.38621)

    该研究通过三阶段蒸馏流程构建多语言金融文本嵌入模型，发现未经适配的mE5-base编码器难以超越，而集成蒸馏可恢复激进对比微调造成的约9分性能损失。

    

    将文本嵌入模型适配到金融领域时，往往以牺牲多语言能力为代价来换取领域术语能力。我们在一个涵盖阿拉伯语、德语和英语的三语监管语料库上研究了三阶段蒸馏流程：对比微调（第一阶段）、从大语言模型相关性偏好中蒸馏（第二阶段），以及将两者集成蒸馏到一个278M参数的学生模型中（第三阶段）。我们的研究发现喜忧参半。首先，未经适配的mE5-base编码器很难被超越：它在大多数任务上表现更强，仅将其单独蒸馏到一个全新的学生模型中即可匹敌其性能。其次，激进的对比微调会损害编码器，而集成蒸馏能够恢复大部分损失（在四任务平均值上比已记录的第一阶段方案高出约9分，且在三个随机种子上保持稳定），其中集成中的基础编码器成员发挥了重要作用。第三，更温和的第一阶段方案以及与基础编码器进行免训练权重插值（WiSE-FT）可以恢复大部分损失……（原文摘要在此处截断）

    arXiv:2612.38621v1 Announce Type: new  Abstract: Adapting text embeddings to the financial domain often trades multilingual ability for domain terminology. We study a three-stage distillation pipeline on a trilingual Arabic, German, and English regulatory corpus: contrastive fine-tuning (Stage~I), distillation from LLM relevance preferences (Stage~II), and ensemble distillation of both into one 278M student (Stage~III). Our findings are mixed. First, the non-adapted mE5-base encoder is hard to beat: it is stronger on most tasks, and distilling it alone into a fresh student matches it. Second, aggressive contrastive fine-tuning damages the encoder, and ensemble distillation recovers much of the loss (about 9 points on a four-task average over the documented Stage~I recipe, stable across three seeds), with the base-encoder member of the ensemble playing an important role. Third, a gentler Stage~I recipe and training-free weight interpolation with the base encoder (WiSE-FT) recover most o
    
[^74]: KVQSA：用于零骨干训练的本地长上下文大语言模型加速的轻量级查询选择性注意力头

    KVQSA: Lightweight Query-Selective Attention Heads for Zero-Backbone-Training Local Long-Context LLM Acceleration

    [https://arxiv.org/abs/2612.38596](https://arxiv.org/abs/2612.38596)

    KVQSA是一个零骨干训练框架，冻结全部基础权重、仅添加不到0.2%参数的轻量级查询-选择性注意力块路由头，并通过KL散度蒸馏在20.2秒内完成训练，从而在单GPU上实现长上下文LLM推理加速，同时支持FP16及量化的KV缓存。

    

    在消费级和工作站GPU上进行长上下文推理时，解码阶段的KV缓存带宽是主要瓶颈。原生训练的稀疏注意力方法（如NSA、MoBA）需要昂贵的预训练或微调，而面向数据中心的蒸馏方法（D-LSA）则针对1M-10M规模的多GPU BF16服务，需要使用数亿个token，这使得单GPU量化KV缓存部署的场景研究不足。我们提出KVQSA，这是一个零骨干训练框架，可将轻量级的查询选择性注意力（QSA）块路由头改造到冻结的稠密和混合架构大语言模型上。KVQSA冻结100%的基础权重，仅添加紧凑的路由投影（参数量低于0.2%；对30B模型仅增加106 MiB的FP16存储），并通过KL散度在8块A100 GPU上仅用20.2秒、基于6个无标签的8K文档进行逐层蒸馏，同时采用LeakyReLU到ReLU的退火策略防止dead-ReLU坍塌。我们开发了融合的块大小D∈{128, 256}的块稀疏CUDA内核，支持FP16、Q8_0和Q4_0三种KV缓存格式以及Hadamard旋转……（摘要截断）

    arXiv:2612.38596v1 Announce Type: new  Abstract: Long-context inference on consumer and workstation GPUs is bottlenecked by KV-cache bandwidth during decoding. Natively trained sparse attention (NSA, MoBA) requires costly pretraining or fine-tuning, while datacenter distillation (D-LSA) targets multi-GPU BF16 serving at 1M-10M scale using hundreds of millions of tokens, leaving single-GPU quantized KV-cache deployment underexplored. We present KVQSA, a zero-backbone-training framework for retrofitting lightweight Query-Selective Attention (QSA) block-routing heads onto frozen dense and hybrid LLMs. KVQSA freezes 100% of base weights, adds compact routing projections (<0.2% params; +106 MiB FP16 for 30B), and distills them layer-wise via KL divergence in 20.2s on 8xA100 GPUs from 6 unlabeled 8K documents using LeakyReLU-to-ReLU annealing to prevent dead-ReLU collapse. We develop fused D in {128, 256} block-sparse CUDA kernels supporting FP16, Q8_0, and Q4_0 KV caches with Hadamard rotat
    
[^75]: 奥格斯堡“酒账单”数据集：超越错误率的手写文本识别评估

    The Augsburger Zechzettel Dataset: Evaluating Handwritten Text Recognition Beyond Error Rates

    [https://arxiv.org/abs/2612.38585](https://arxiv.org/abs/2612.38585)

    该论文构建了一个包含471张十六世纪德文历史文档图像与3,259条对齐文本行的人工审阅数据集，并结合书写风格和语言特征分类体系，实现了超越总体错误率的手写文本识别模型深入评估。

    

    目的：手写文本识别（HTR）技术使人们能够大规模访问历史手稿，但当模型遇到与训练阶段不同的书写风格和语言模式时，其识别性能可能会下降。总体错误率虽然可以量化识别性能，但对于错误如何随这些特征变化、以及模型置信度是否能可靠反映这些差异，所能提供的洞察十分有限。方法：我们推出了奥格斯堡“酒账单”数据集，包含471张经过人工审阅的十六世纪文档图像和3,259条对齐的文本行。该数据集通过人在回路的工作流程构建，将专家转录与书写风格及语言特征的分类体系相结合。利用这一新资源，我们在已转录的历史德语手稿上微调了基于Transformer的HTR模型TrOCR，并对其进行了深入的评估……

    arXiv:2612.38585v1 Announce Type: cross  Abstract: Purpose. Handwritten text recognition (HTR) enables large-scale access to historical manuscripts, but recognition performance can deteriorate when models encounter handwriting styles and linguistic patterns that differ from those seen during training. Aggregate error rates quantify recognition performance but provide limited insight into how errors vary across such characteristics or whether model confidence reliably reflects these differences. Methods. We introduce the Augsburger Zechzettel ("drinking slips") Dataset, comprising 471 manually reviewed sixteenth-century document images and 3,259 aligned text lines. Constructed through a human-in-the-loop workflow, the dataset combines expert transcriptions with a taxonomy of handwriting styles and linguistic characteristics. Using our new resource, we test TrOCR, a transformer-based HTR model, fine-tuned on existing transcribed historical German manuscripts, performing an in-depth evalu
    
[^76]: 逆转阻塞：哪些步骤必须保留在Transformer的思维链中？

    Reversal Blocking: Which Steps Must Stay in a Transformer's Chain of Thought?

    [https://arxiv.org/abs/2612.38583](https://arxiv.org/abs/2612.38583)

    该论文发现了“逆转阻塞”这一普遍现象：交换推理步骤的先后顺序会导致无思维链推理的Transformer准确率大幅下降，揭示了模型“计算结果”与“复用结果”之间的关键差距。

    

    语言模型何时必须写下中间结果才能继续推理？我们发现了“逆转阻塞”，这是一种在无思维链推理中普遍存在的不对称现象。在同一条数值轨迹上，仅仅交换操作的先后顺序（一次查找或一次模加法），就会使循环模型的准确率从76.5%降至16.0%，27B非循环模型的准确率从82.0%降至14.5%——即使循环模型能够在单次前向传播中连续执行六次查找。在来自13个模型家族的31个Transformer中，每个模型都在某些操作上出现阻塞；来自10个家族、参数规模跨越250倍的21个模型在同一种基本算术运算上停滞不前。逆转阻塞揭示了“计算出一个结果”与“复用该结果”之间的差距。内部串行组合要求中间结果足够早地形成，并以可复用的表示形式存在。在我们检查的非循环Transformer中，大多数精确算术计算仅在最后四分之一的层中才出现。

    arXiv:2612.38583v1 Announce Type: new  Abstract: When must a language model write down an intermediate result to continue reasoning? We identify Reversal Blocking, a widespread asymmetry in reasoning without chain-of-thought (CoT). Along the same numerical trajectory, swapping which operation comes first (a lookup or a modular addition) drops accuracy from 76.5% to 16.0% in a looped model and 82.0% to 14.5% in a 27B non-looped model, even when a looped model chains six consecutive lookups in one forward pass. Across 31 Transformers from 13 families, every model blocks on some operation; 21 models from 10 families spanning a 250-fold parameter range stall on the same elementary arithmetic. Reversal Blocking exposes a gap between computing a result and reusing it. Internal serial composition requires intermediate results to form early enough and in a reusable representation. In the non-looped Transformers we inspect, most exact arithmetic emerges only in the final quarter of layers; in t
    
[^77]: 记忆即程序：智能体应当运行其经验，而非重读它吗？

    Memory as Program: Should Agents Run Their Experience Instead of Rereading It?

    [https://arxiv.org/abs/2612.38570](https://arxiv.org/abs/2612.38570)

    该论文提出MemAP框架，将智能体积累的经验配置为可执行程序，使其在决策时主动检索可迁移经验、计算基于回报的动作价值并强制执行动作许可约束，从而超越传统上仅将记忆作为建议性上下文供模型解读的被动方式。

    

    记忆使LLM智能体能够将过去交互中的经验带入新的情境，让以往的成功与失败为其决策提供参考。然而，许多系统只是将检索到的记忆作为上下文提供，而其对动作选择的影响则交给模型自行解读。以这种方式使用的记忆仍然只是建议性的——它暗示应该做什么，却无法显式地决定动作的许可性或候选值。我们提出了“记忆即程序”框架，该框架通过由积累经验所配置的可执行程序来表达智能体的控制策略。MemAP通过可编程的符号化接口暴露记忆痕迹，使可执行程序能够比较其决策上下文并利用相关反馈。在执行过程中，这些程序检索可迁移的经验、计算基于回报的动作价值，并强制执行许可性约束；当回报支持不足时，则利用新颖性引导探索。

    arXiv:2612.38570v1 Announce Type: new  Abstract: Memory allows LLM agents to carry experience from past interactions into new situations, where earlier successes and failures can inform their decisions. Yet many systems supply retrieved memories as context, leaving their influence on action selection to the model's interpretation. Memory used this way remains advisory, suggesting what to do without explicitly determining action admissibility or candidate values. We introduce Memory as Program (MemAP), a framework that expresses an agent's control policy through executable programs configured by accumulated experience. MemAP exposes memory traces through a programmable symbolic interface, allowing executable programs to compare their decision contexts and use the associated feedback. During execution, these programs retrieve transferable experience, compute return-grounded action values, and enforce admissibility constraints, using novelty to guide exploration when return support is ins
    
[^78]: 当评估控制颠覆预先注册的结果：日本经济文本中的跨危机迁移

    When Evaluation Controls Overturn a Registered Result: Cross-Crisis Transfer in Japanese Economic Text

    [https://arxiv.org/abs/2612.38548](https://arxiv.org/abs/2612.38548)

    本文基于日本经济观察者调查26.5年、34.7万条文本数据发现，“过去危机数据对新危机分类更有优势”这一预先注册结论仅在弱评估设计下成立，一旦施加规模匹配、标签分布对齐和目标事件留出等标准控制，该优势即告消失，且排名是否逆转取决于所选评估配方。

    

    来自过去危机的训练数据是否有助于对新危机的文本进行分类，取决于评估设计。我们在日本经济观察者调查（Economy Watchers Survey，覆盖26.5年、34.7万个实例）上研究这一问题，推断每位受访者自己对当前经济状况的五级判断。我们预先注册的“危机数据覆盖”假设在实例留出评估下通过了检验——但这种设计中训练数据与目标事件共享且样本规模不等。这一优势在成熟的标准控制下无法维持：在样本规模和标签分布匹配后，它不再达到预先注册的显著性标准；当目标事件也被留出时，在我们运行的所有比较中，危机时期的数据均未能达标——这涵盖两种编码器、全球金融危机与COVID-19之间的双向迁移，以及主要固定配方或2019年选定配方两种设定。排名是否发生逆转取决于评估配方：在主要配方下近期数据领先，但在选定配方下，经过多重性调整后其优势并不成立。

    arXiv:2612.38548v1 Announce Type: new  Abstract: Whether training data from a past crisis helps classify text from a new one depends on the evaluation design. We study this on Japan's Economy Watchers Survey (26.5 years, 347K instances), inferring each respondent's own five-level judgment of current conditions. Our registered crisis-coverage hypothesis passed under an instance holdout, where training shared the target event and sizes were unequal. That advantage does not survive established controls. At matched sizes and label distributions, it no longer clears the registered bar; with the target event also held out, crisis-era data clears it in no comparison we ran, for two encoders, in both directions between the global financial crisis and COVID-19, under primary fixed or 2019-selected recipes. Whether the ranking reverses is recipe-conditional: recent data leads under the primary recipes, but under the selected ones its advantage is not established after multiplicity adjustment, no
    
[^79]: 电话场景下“谁在何时说话”：面向通话音频的说话人日志研究

    Who Spoke When, Over the Phone

    [https://arxiv.org/abs/2612.38538](https://arxiv.org/abs/2612.38538)

    该论文通过蒸馏替换 Whisper large-v3 编码器、利用立体声声道标注真实通话以及模拟多说话人电话对话等数据适配手段，首次将端到端说话人日志模型引入电话通话场景，在真实呼叫中心数据上将错误率降至 10.39%，显著优于原模型和 DiariZen。

    

    将说话人轮次直接以文本形式输出的端到端模型在会议和播客的公开基准上表现领先，但尚未在电话通话上得到检验。我们将 MOSS-Transcribe-Diarize（一个由 Whisper-Medium 编码器和 Qwen3-0.6B 语言模型组成的 0.9B 参数模型）适配到呼叫中心音频的说话人日志任务。通过从电话音频中蒸馏已发布模型的音频标记，我们将编码器替换为 Whisper large-v3。我们利用立体声通话的声道信息对真实通话进行标签标注，并以人工标注的说话人轮次作为基准，同时模拟了多达十六个说话人的电话对话。在一个私有呼叫中心数据集的 58 通人工标注通话上，适配后的模型说话人错误率为 10.39%，而已发布模型为 17.35%，DiariZen 为 11.38%。模拟对话使模型能够追踪十六个说话人，并降低了其在真实 CallHome 通话上的错误率。在每路声音拥有独立声道的通话上训练，会使模型丧失分离共享同一声道声音的能力，而真实的会议和广播音频（原文在此截断）……

    arXiv:2612.38538v1 Announce Type: new  Abstract: End-to-end models that write speaker turns as text lead open benchmarks on meetings and podcasts, but are untested on telephone calls. We adapt MOSS-Transcribe-Diarize, a 0.9B model with a Whisper-Medium encoder and a Qwen3-0.6B language model, to diarization of call-centre audio. We swap in a Whisper large-v3 encoder by distilling the released model's audio tokens from telephone audio. We label real stereo calls by their channels, measured against hand-marked turns, and simulate telephone conversations of up to sixteen voices. On 58 hand-marked calls from a private call-centre dataset the adapted model has 10.39% diarization error rate, against 17.35% for the released model and 11.38% for DiariZen. The simulated conversations let it follow sixteen speakers and lower its error on real CallHome calls. Training on calls where every voice has its own channel costs the ability to separate voices that share one, and real meeting and broadcast
    
[^80]: 正确的论文，错误的答案：科学问答中的证据使用与计算智能

    Right Paper, Wrong Answer: Evidence Use and Computational Intelligence in Scientific Question Answering

    [https://arxiv.org/abs/2612.38531](https://arxiv.org/abs/2612.38531)

    该研究在统一模型的科学问答挑战中发现错误答案多源于证据使用而非证据检索，据此构建了融合关键词与语义检索、且仅在检索结果佐证时才信任论文的系统，以 64.76 分跻身前 20 名，并验证多种计算智能方法均无可确认的增益。

    

    arXiv:2612.38531v1 公告类型：cross 摘要：检索增强系统常常已经找到了正确的科学论文，却仍然给出错误的答案。IEEE CIS 技术挑战赛要求所有参赛团队使用同一个模型 Olmo-3.1-32B-Instruct。在我们的参赛方案中，大多数错误答案所需的事实其实已经存在于提示中，因此我们将该任务视为一个证据使用问题，而非证据检索问题。我们提交的系统融合了关键词检索与语义检索，仅当检索结果予以佐证时才信任被点名的论文，按页序保留段落，并使用挑战赛提供的简短初始提示。该系统在公开测试集上取得 64.76 分，并进入最终排名前 20。我们还在同一问题上测试了多种计算智能（CI）方法：模糊聚合、基于自确信度与 Choquet 积分的选择方法、遗传算法以及低秩适应（LoRA）。这些方法均未带来可确认的收益，且每一种方法都在一个我们可以测量的假设上失败了。委员会的决策器在……（原文此处截断）

    arXiv:2612.38531v1 Announce Type: cross  Abstract: Retrieval-augmented systems often find the right scientific paper and still answer wrongly. The IEEE CIS Technical Challenge requires every team to use the same model, Olmo-3.1-32B-Instruct. In our entry, the needed fact was already in the prompt for most wrong answers, so we treated the task as a problem of evidence use, not evidence search. Our submitted system fuses keyword and semantic search, trusts a named paper only when the search results confirm it, keeps passages in page order and uses the challenge's short starter prompt. It scored 64.76 on the public test and reached the top 20 in the final ranking. We also tested computational intelligence (CI) methods on the same problem: fuzzy aggregation, selection by self-certainty and a Choquet integral, a genetic algorithm, and low-rank adaptation (LoRA). None gave a confirmed gain, and each failed on an assumption that we could measure. The council's decider changed its choice when 
    
[^81]: 模型如何记忆与泛化：通过特征和标签进行干预

    How Models Memorize vs. Generalize: Intervening via Features and Labels

    [https://arxiv.org/abs/2612.38506](https://arxiv.org/abs/2612.38506)

    本文首次在特征层面精确区分记忆与泛化，并揭示标签记忆会抑制特征记忆、同时引发特征泛化的相互作用机制，为深度神经网络的记忆与泛化提供了系统性理解。

    

    尽管深度学习因能够有效拟合训练数据而被广泛采用，但它经常会记忆异常值和/或错误标记的实例，这种现象被称为标签记忆。尽管如此，目前在特征层面上记忆与泛化之间尚未有清晰的区分，也不清楚它们如何与标签记忆相互作用。因此，在本文中，首先，我们精确区分了特征记忆与特征泛化，并定义了它们发生的条件。其次，我们研究了特征记忆、特征泛化与标签记忆三者之间的相互作用，揭示了标签记忆会抑制特征记忆，同时引发特征泛化。这些发现为深度神经网络中的记忆与泛化现象提供了系统性的理解。

    arXiv:2612.38506v1 Announce Type: cross  Abstract: Although deep learning is widely adopted for its capability to fit training data effectively, it often memorizes outliers and/or mislabeled instances, a phenomenon known as label memorization. Despite this, there has been no clear distinction between memorization and generalization at the feature level, and how they interact with label memorization. Hence, in this paper, first, we precisely distinguish feature memorization from feature generalization and define the conditions under which they occur. Second, we investigate the interactions among feature memorization, feature generalization, and label memorization, revealing that label memorization suppresses feature memorization while causing feature generalization. These findings offer a systematic understanding of memorization and generalization in deep neural networks.
    
[^82]: AfriNameBench：评估大语言模型对非洲人名的文化理解与公平性

    AfriNameBench: Evaluating Cultural Understanding and Fairness of Large Language Models on African Personal Names

    [https://arxiv.org/abs/2612.38467](https://arxiv.org/abs/2612.38467)

    该论文推出了首个评估大语言模型对非洲人名文化理解能力的基准 AfriNameBench，揭示出前沿模型虽在名称含义识别上大幅领先开放模型，但该优势在性别判断上几乎消失，且存在系统性的男性偏见以及同一国家内不同语言人名识别能力的巨大差距。

    

    非洲人名承载着文化含义、世系、出生情况和性别信息。然而，多语言基准测试很少检验大语言模型（LLM）是否理解这些命名系统。我们提出了 AfriNameBench，这是一个包含来自西非、东非、非洲之角和南部非洲10种非洲语言的1,627个精选人名的基准测试。该基准评估名称的含义、来源语言、在目标语言中的有效性以及传统性别用法。我们评估了14个模型（3个前沿模型和11个开放权重模型）。前沿模型在“含义”任务上领先最佳开放模型约25到34分，但这种优势在“性别”任务上几乎消失。模型在大多数中性名称上表现不佳，且大多数模型（包括所有前沿模型）在出错时倾向于判断为男性。性能在同一个国家内部也出现明显分化：前沿模型几乎能识别所有伊博语和约鲁巴语人名，但只能识别约三分之一的豪萨语和富尔富尔德语人名。

    arXiv:2612.38467v1 Announce Type: cross  Abstract: African personal names encode cultural meaning, lineage, birth circumstances, and gender. Yet multilingual benchmarks rarely test whether large language models (LLMs) understand these naming systems. We introduce AfriNameBench, a benchmark of 1,627 curated personal names from 10 African languages across West, East, Horn, and Southern Africa. The benchmark assesses meaning, language of origin, validity within a target language, and conventional gender usage. We evaluate 14 models (3 frontier and 11 open-weight). Frontier models lead the best open model by about 25 to 34 points on Meaning, but this advantage almost disappears on Gender. Models fail on most unisex names, and most models, including all frontier models, lean towards boys when wrong. Performance also splits sharply within a single country: frontier models identify almost every Igbo and Yoruba name, but only about a third of Hausa and Fulfulde names. Larger open models are mo
    
[^83]: 技能锁定：自进化LLM技能库中的静默退役失效

    Skill Lock-In: Silent Retirement Failures in Self-Evolving LLM Skill Libraries

    [https://arxiv.org/abs/2612.38463](https://arxiv.org/abs/2612.38463)

    该论文揭示了自进化LLM技能库中的“技能锁定”现象——稀疏使用、乐观反馈与路由变化共同使有害技能难以被移除——并提出PAWL生命周期机制，通过随机扣留技能构建任务匹配的无技能对照，并利用重复检查下有效的置信界来治理技能移除与准入，显著提升有害技能检测能力并实现更严格的准入控制。

    

    自进化的LLM智能体在持续评估的情况下，仍可能在不断增长的技能库中保留有害建议。评判者偏差对技能移除和技能准入的影响方式不同。当反馈削弱了测量效应但未改变其符号时，零仍然是一个有意义的决策边界，而宽松的准入规则则可能允许更大的真实危害。我们识别出稀疏技能使用、乐观反馈和路由变化是导致这种技能锁定的相互作用的成因。我们提出了PAWL（针对技能库的配对任意时有效监控器），这是一种生命周期机制，用于估计技能在其被使用的任务上的贡献。它通过随机扣留技能来维持任务匹配的无技能对照组，并使用在重复检查下依然有效的置信界来管理技能的移除与准入。在四个求解器家族和两个实时LLM评判者上的实验表明，该方法实现了更强的有害技能检测和更具选择性的准入。在一个匹配的乐观反馈设置中，

    arXiv:2612.38463v1 Announce Type: new  Abstract: Self-evolving LLM agents can retain harmful advice in growing skill libraries despite continued evaluation. Judge bias affects skill removal and admission differently. When feedback weakens measured effects without changing their sign, zero remains a meaningful decision boundary, while a permissive admission rule can allow much greater true harm. We identify sparse skill use, optimistic feedback and routing changes as interacting causes of this skill lock-in. We introduce PAWL (Paired Anytime-valid Watchdog for Libraries), a lifecycle that estimates a skill's contribution on the tasks where it is used. It randomly withholds skills to maintain task-matched no-skill references and uses confidence bounds valid under repeated inspection to govern removal and admission. Experiments across four solver families and two live LLM judges show stronger harmful-skill detection and more selective admission. In one matched optimistic-feedback setting,
    
[^84]: FiT-QA：面向农业文档理解的作物日历视觉问答资源

    FiT-QA: A Crop-Calendar Visual Question Answering Resource for Agricultural Document Understanding

    [https://arxiv.org/abs/2612.38426](https://arxiv.org/abs/2612.38426)

    本文提出了 FiT-QA——一个基于图像的作物日历视觉问答数据集，包含 1,941 个日语问答对及证据区域标注，通过易/难两层问答设计显式考察局部化阅读与多区域综合推理能力，并揭示出强视觉语言模型在难题上表现显著下降。

    

    作物日历是农业规划的核心，但由于表格、图表、注释以及与时间相关的操作在页面上密集组合，视觉文档问答处理起来十分困难。我们提出了 FiT-QA（图表问答），一个基于图像的作物日历视觉问答资源。FiT-QA 旨在将农业文档理解的两个方面显式化：局部化阅读和综合推理。它包含两部分：(1) easy-QA，其中自动生成的问答对经过人工编辑和验证，以平衡规模与质量；(2) difficult-QA，其中问答对由人工从零开始撰写，要求进行多区域推理。该数据集包含 1,941 个日语问答对，覆盖来自 609 份作物日历文档的 655 张页面图像，且每个条目均标注了证据区域。对三个强大视觉语言模型的人工评估揭示出一致的难度差距：在 easy-QA 上的平均得分为 0.861-0.909，而在 difficult-QA 上则明显更低（摘要内容在此处被截断）。

    arXiv:2612.38426v1 Announce Type: cross  Abstract: Crop calendars are central to agricultural planning, but they are difficult for visual document QA because tables, figures, notes, and time-dependent operations are densely combined on a page. We present FiT-QA (Figures and Tables Question Answering), an image-grounded visual question answering resource for crop calendars. FiT-QA is designed to make two aspects of agricultural document understanding explicit: localized reading and integrated reasoning. It contains (1) easy-QA, where automatically generated QA pairs are manually edited and verified to balance scale and quality, and (2) difficult-QA, where QA pairs are manually authored from scratch to require multi-region reasoning. The dataset includes 1,941 Japanese QA pairs over 655 page images from 609 crop-calendar documents, with evidence regions for each item. Human evaluation of three strong VLMs reveals a consistent difficulty gap: mean scores are 0.861-0.909 on easy-QA but onl
    
[^85]: IndicDetX：面向印度语言文本流水线的检测基准套件

    IndicDetX: A Suite of Detection Benchmarks for Indian-Language Text Pipelines

    [https://arxiv.org/abs/2612.38423](https://arxiv.org/abs/2612.38423)

    该论文发布了IndicDetX——一套覆盖12种印度语言和印度英语、包含个人数据脱敏、机密信息、提示词注入、钓鱼诈骗、内容安全和情感共6个检测任务的基准套件，填补了印度多语言环境下检测器评测的空白。

    

    印度的语言模型流水线通常在模型前后运行各类检测器：它们会对个人数据和机密信息进行脱敏、阻止提示词注入攻击、过滤诈骗内容并审核不安全内容。这些检测器所处理的文本来自十几种印度语言，涵盖原生文字书写、拉丁字母书写以及两者混合的形式，然而现有的公开检测器大多是针对英语构建和评估的。我们发布了IndicDetX，这是一套针对12种印度语言和印度英语的6个检测基准：个人数据、日常机密信息（OTP验证码、PIN码、密码）、提示词注入、钓鱼与诈骗、内容安全以及情感。这六个基准共享统一的设计理念：均衡覆盖13种语言和三种书写风格、贴近真实的交流渠道（短信、聊天、电子邮件、通话记录、提示词、文档）、困难负样本（其中五个基准还包含对比样本对）、由代码生成的数值以确保真实信息不会泄露、金丝雀标记机制，以及与检测器实际部署方式相一致的评分标准。它们共包含29,535条公开……

    arXiv:2612.38423v1 Announce Type: new  Abstract: Language-model pipelines in India commonly run detectors before and after the model: they redact personal data and secrets, block prompt injection, filter scams and moderate unsafe content. These detectors meet text in a dozen Indian languages, typed in native script, in Latin letters and in mixtures of both, yet public detectors are mostly built and evaluated in English. We release IndicDetX, a suite of 6 detection benchmarks for 12 Indian languages and Indian English: personal data, everyday secrets (OTPs, PINs, passwords), prompt injection, phishing and scams, content safety, and emotion. All six share one design: balanced coverage of 13 languages and three writing styles, realistic channels (SMS, chat, email, call transcripts, prompts, documents), hard negatives (plus contrast pairs in five), code-made values so that nothing real can leak, canaries, and scoring that follows how detectors are deployed. Together they hold 29,535 public
    
[^86]: LLM智能体需要多少样本才能打出混合均衡？

    How Many Samples Does an LLM Agent Need to Play a Mixed Equilibrium?

    [https://arxiv.org/abs/2612.38412](https://arxiv.org/abs/2612.38412)

    本文精确刻画了LLM智能体在混合策略均衡博弈中所需的样本数量——由提示词和解码所决定的单样本动作分布π决定——并给出了五种样本组合规则的精确可利用性曲线以及达到均衡的最小样本预算n*。

    

    博弈中的LLM智能体可以为额外的样本付费，并将它们组合成一个决策。当均衡是混合均衡时，我们研究它需要多少样本以及如何组合这些样本。这两者都取决于单次采样所得动作的分布π，而该分布由提示词和解码过程固定。对于双人零和博弈，我们给出了五种规则在样本数量n下的精确可利用性曲线，这些规则从多数投票到求解仅限于已采样动作集合的受限博弈不等。我们还刻画了基于采样动作进行博弈的规则所能达到的平均玩法集合：在独立采样的情况下，该集合是满足对每个动作集合B都有x(B)≥π(B)^n的混合策略x的集合，这是关于随机集合的经典定理的一个特例；而共享同一上下文的样本只会缩小这个集合。由此我们得到了达到均衡所需的最小样本预算n*。最佳规则取决于对手的类型：对付能看见样本的对手应使用受限博弈规则，对付不知道……（原文在此截断）

    arXiv:2612.38412v1 Announce Type: cross  Abstract: An LLM agent in a game can pay for extra samples and combine them into one decision. We ask how many samples it needs, and how to combine them, when the equilibrium is mixed. Both depend on the distribution $\pi$ of one sample's action, which the prompt and the decoding fix. For two-player zero-sum games we give exact exploitability curves in the number of samples $n$ for five rules, from plurality vote to solving the game restricted to the sampled actions. We also characterize the average play reachable by rules playing sampled actions: with independent samples, it is the set of mixed strategies $x$ with $x(B)\ge\pi(B)^n$ for every set of actions $B$, a special case of a classical theorem on random sets, and samples that share a context can only shrink this set. This gives the least budget $n^\star$ for the equilibrium. The best rule depends on the opponent: the restricted game against one who sees the samples, and against one who kno
    
[^87]: DRA-PULSE：写手输入如何在深度研究智能体中重定向人格归因

    DRA-PULSE: How Writer Inputs Redirect Persona Attribution in a Deep Research Agent

    [https://arxiv.org/abs/2612.38410](https://arxiv.org/abs/2612.38410)

    在深度研究智能体中，传递给写手的规划简报会主导报告的人格归因——将简报替换为其他用户的简报会使正确识别率从49/60降至26/60，表明简报而非笔记决定了报告与用户的对应关系。

    

    深度研究智能体可以将同一个规划简报使用两次：首先用于指导搜索，随后用于指示写手。我们在来自20个PDR-Bench任务的60个任务-画像对上考察了第二种用途。在保持笔记和用户消息不变的情况下，我们分别用原始简报、无简报或另一个用户的简报重新生成报告。默认提示词赋予简报优先地位。由两个语言模型判断每份报告最符合三个画像中的哪一个。当备选画像针对每个来源单独选择时，Solar Pro 4和GPT-5.4-nano在60个对照组中各有49次识别出原始用户。省略简报后，两者分别留下46次和49次匹配。替换为另一个用户的简报后，则分别降至26次和28次。为追踪归因的转移方向，我们为每个任务提供相同的三个画像。每个匹配器最初在60对中有46对识别出原始用户，并在其中34对中转而选择其他画像。Solar Pro 4在34次转移中有31次（原文截断）选择了替换简报背后的用户。

    arXiv:2612.38410v1 Announce Type: new  Abstract: A deep research agent can use the same planning brief twice, first to guide its search and later to instruct the writer. We examine the second use across 60 task-profile pairs from 20 PDR-Bench tasks. Keeping the notes and user message fixed, we regenerate reports with the original brief, no brief, or another user's brief. The default prompt gives the brief priority. Two language models judge which of three profiles each report best fits. With alternatives chosen separately for each source, Solar Pro 4 and GPT-5.4-nano each identify the original user in 49 of 60 controls. Omitting the brief leaves 46 and 49 matches, respectively. Substituting another user's brief leaves 26 and 28. To track where attribution moves, we offer the same three profiles for each task. Each matcher initially identifies the original user in 46 of 60 pairs and switches away in 34 of those 46. Solar Pro 4 selects the user behind the replacement brief in 31 of the 3
    
[^88]: 当有用的经验悄然失效：演化环境中智能体记忆的适用边界与选择性适配

    When Useful Experience Fails Silently: Applicability Boundaries and Selective Adaptation of Agent Memory in Evolving Environments

    [https://arxiv.org/abs/2612.38409](https://arxiv.org/abs/2612.38409)

    该论文系统刻画了环境局部漂移下智能体外部记忆“静默失效”的现象及其适用边界——盲目复用过期记忆会导致准确率崩溃与后端状态损坏——并提出在适用边界内对记忆进行选择性局部适配的解决方案。

    

    外部记忆卡帮助语言模型智能体复用经过验证的领域规则和工具约定，而无需反复检查庞大的环境。然而不断演化的部署很少保持静止或完全重置；相反，它们会经历局部漂移，即特定的策略条款、列覆盖规则或 API 参数契约发生变化，而相邻的规则仍然有效。通过涵盖策略手册（RuleArena-Tax、RuleArena-Airline-v2）、SQL 探索（CLBench）和有状态企业 API（Δτ-Bench）的五个受控局部漂移测试面板，以及四个模型家族，我们追踪了一个经过校准的记忆卡如何变成无声的隐患。复用未修改的记忆卡会使两个 RuleArena 面板上已变更目标的准确率降至 0/48，同时抑制人工核查，并在 Δτ-Bench 中产生看似合理但会损坏持久化后端状态的响应；而无范围的整体编辑则走向另一个极端，导致未受影响的同源任务和多……（原文摘要在此处截断）

    arXiv:2612.38409v1 Announce Type: new  Abstract: External memory cards help language model agents reuse verified domain rules and tool conventions without repeatedly inspecting large environments. Evolving deployments rarely stay stationary or reset completely; instead, they undergo local drift, where a specific policy clause, column coverage rule, or API argument contract shifts while neighboring rules stay valid. Across five controlled local drift panels spanning policy manuals (RuleArena-Tax, RuleArena-Airline-v2), SQL exploration (CLBench), and stateful enterprise APIs ($\Delta\tau$-Bench) alongside four model families, we trace how a calibrated memory card becomes a silent liability. Reusing an unmodified card drops accuracy on changed targets to 0/48 on both RuleArena panels while suppressing manual checks, and yields plausible responses that corrupt persisted backend state in $\Delta\tau$-Bench; unscoped edits swing to the opposite extreme, collapsing unaffected sibling and mult
    
[^89]: 这一步重要吗？语言模型推理中关键步骤的安慰剂对照发现

    Did That Step Matter? Placebo-Controlled Discovery of Pivotal Steps in Language Model Reasoning

    [https://arxiv.org/abs/2612.38375](https://arxiv.org/abs/2612.38375)

    提出了安慰剂对照测试方法Placebo，利用无偏核差异和精确p值检验来识别语言模型推理轨迹中真正关键（而非仅仅不确定）的步骤，从而指导测试时搜索在值得分支的位置进行扩展。

    

    选择性测试时搜索在推理轨迹的关键步骤处进行分支，而这些关键步骤是通过比较从原始步骤继续和从替代步骤继续的短探针来发现的。当探针数量很少时，即使没有任何实际效应，两个答案直方图之间常用的插入式散度也会为正，而当答案本身已经多样化时更是如此，因此那些不确定但无关紧要的步骤看起来像是关键步骤。我们通过安慰剂对照测试来回答标题提出的问题。Placebo方法通过两个分支答案之间的无偏核差异来对步骤评分，在没有效应时期望值为零，并将其与重新标记探针的安慰剂划分进行比较，从而为任意数量的探针提供精确的p值。跨推理轨迹检查点的Benjamini-Hochberg选择能够界定在无关紧要步骤处进行分支的比例，而没有发现关键步骤的轨迹则会获得新的样本。使用Qwen2.5-7B在MATH、GSM8K、Blocksworld和HumanEval上，Placebo达到79.9%的平均准确率。

    arXiv:2612.38375v1 Announce Type: new  Abstract: Selective test-time search branches at pivotal steps of a reasoning trace, found by comparing short probes continued from the original step and from an alternative. With few probes, the usual plug-in divergence between the two answer histograms is positive even without any effect, and more so when the answers are already diverse, so uncertain but inconsequential steps look pivotal. We answer the title's question with a placebo-controlled test. Placebo scores a step by an unbiased kernel discrepancy between the two arms' answers, zero in expectation without an effect, and compares it with placebo splits that relabel the probes, which gives an exact p-value for any number of probes. Benjamini-Hochberg selection across a trace's checkpoints bounds the share of branches at steps that did not matter, and traces without discoveries get fresh samples. With Qwen2.5-7B on MATH, GSM8K, Blocksworld, and HumanEval, Placebo reaches 79.9% average accu
    
[^90]: Triage：用于修复验证器引导的LLM推理的多故障诊断

    Triage: Multiple-Fault Diagnosis for Repairing Verifier-Guided LLM Reasoning

    [https://arxiv.org/abs/2612.38362](https://arxiv.org/abs/2612.38362)

    Triage将验证器引导的LLM推理修复建模为多故障诊断问题，利用噪声-OR模型从失败与通过的检查中计算每一步出错的后验概率，并撤回多个可疑步骤以最小化丢弃的工作量，实验发现约三分之一的修复轨迹确实存在多个错误步骤。

    

    当验证器拒绝语言模型推理中的某一步时，冲突导向搜索会修改其读取的某一步骤，仅依据这一单一冲突做出决策。然而，多个步骤可能同时出错，共享同一步骤的失败检查构成针对该步骤的联合证据，而通过的检查同样也是证据。我们提出了Triage，它将修复视为多故障诊断问题。验证器的噪声-OR（noisy-OR）模型使失败检查成为可靠的冲突证据，而通过检查仅重新调整每一步的几率，因此精确后验仅取决于失败检查。Triage会撤回（连同其依赖项一起）使“每单位无残留故障概率所丢弃的工作量”最小化的步骤，这可能涉及多个步骤，也可能无需撤回任何步骤。故障估计和评论家（critic）错误率均从搜索日志中学习，无需步骤标签。我们证明每个可采纳的修复规则都是安全、完备且可终止的。在五个任务上使用Qwen2.5-7B的实验表明，三分之一的修复轨迹包含多个故障步骤。

    arXiv:2612.38362v1 Announce Type: new  Abstract: When a verifier rejects a step of a language model's reasoning, conflict-directed search revises one of the steps it read, deciding from this single conflict. Yet several steps can be wrong at once, failed checks that share a step are joint evidence against it, and passed checks are evidence too. We present Triage, which treats repair as multiple-fault diagnosis. A noisy-OR model of the verifier makes failures sound conflicts and lets passes only rescale each step's odds, so the exact posterior depends on the failed checks alone. Triage retracts the steps, with their dependents, that minimize discarded work per unit probability that no fault remains, which may be several steps or none. Fault estimates and critic error rates are learned from search logs without step labels. We prove that every admissible repair rule is safe, complete, and terminating. With Qwen2.5-7B on five tasks, a third of repaired traces have several faulty steps. Tri
    
[^91]: 在等价意义下识别大语言模型重复出现的推理错误并利用证书进行修复

    Recognizing Recurring LLM Reasoning Mistakes up to Equivalence and Repairing Them with Certificates

    [https://arxiv.org/abs/2612.38348](https://arxiv.org/abs/2612.38348)

    本文提出Cognate系统，利用饱和e-graph的等价推理识别LLM重复出现的推理错误，借助计算机代数生成的证书化修复模板自动纠错，并通过经验证的解释实现模式在不同任务族间的可靠迁移。

    

    针对语言模型推理的冲突驱动搜索可以将经过验证的冲突提升为一种模式——即带有变量和附加条件的声明模式——从而在后续问题中剪除同样的错误。然而，这类模式只能在其模式的语法实例上触发，只说明不该做什么而不会说明应该做什么，并且在每个任务族中都需要重新学习。我们提出了Cognate。在该系统中，提议进入一个被任务族公理所证明的重写规则所饱和的e-graph，因此模式可以在任何可证明相等的声明上触发，且每次匹配都保持一个不一致性的证明。计算机代数系统将每个冲突的证书转化为修复模板，用公理所蕴含的值替换匹配到的声明；经验证的解释使模式和修复方法能够在诸如速度、流量和功等不同问题族之间迁移；开放性问题的代数步骤则构成一个经过验证的片段。所有四种机制均被证明能够保持可靠性。（摘要在此处截断）

    arXiv:2612.38348v1 Announce Type: new  Abstract: Conflict-driven search for language-model reasoning can lift a certified conflict into a schema, claim patterns with variables and a side condition, that prunes the same mistake in later problems. Such schemas fire only on syntactic instances of their patterns, say what not to do but not what to do instead, and are learned anew in every task family. We present Cognate. Proposals enter an e-graph saturated with rewrite rules that the family's axioms prove, so a schema fires on any provably equal claim and every match remains a proof of inconsistency. A computer algebra system turns each conflict's certificate into a repair template that replaces a matched claim by the value the axioms entail, certified interpretations carry schemas and repairs between families such as speed, flow, and work problems, and the algebraic steps of open-ended problems form a certified fragment. All four mechanisms provably preserve soundness. On six certified s
    
[^92]: 被跳过的标记并非随机样本：一种针对稀疏注意力的单标记校正方法

    Skipped Tokens Are Not a Random Sample: A One-Token Correction for Sparse Attention

    [https://arxiv.org/abs/2612.38347](https://arxiv.org/abs/2612.38347)

    该论文揭示稀疏注意力中被跳过的标记因选择偏差而非上下文的随机样本，并通过截断高斯模型首次推导出修正标记的值和权重的闭式表达式，使得256个标记加一个修正标记即可在长上下文解码中优于使用1024个标记的传统稀疏近似。

    

    稀疏注意力能加快长上下文解码速度：对于每个新标记，每个注意力头只读取得分最高的几百个标记。被跳过的数千个标记仍然携带注意力权重，因此近期的做法是用一个由上下文简单统计量计算出的额外标记来替代它们。然而，大多数此类估计都忽略了一个选择偏差：被跳过的标记并非上下文的随机样本，而是最高得分被截断后剩下的部分，并且解码器知道截断点在哪里——即它刚刚读取的最弱标记的得分处。本文用一个低于该截断点的高斯分布对得分进行建模，得到了额外标记的权重和值的闭式表达式；据作者所知，其中关于值的表达式是全新的。这一修正标记无需训练且几乎不增加任何开销。在使用四个最高达8B参数的模型处理长篇书籍的实验中，256个标记加上这一个修正标记，比使用1,024个标记更接近稠密注意力的效果。

    arXiv:2612.38347v1 Announce Type: new  Abstract: Sparse attention makes long-context decoding faster: for every new token, each attention head reads only the few hundred tokens with the highest scores. The thousands of skipped tokens still hold attention weight, so recent methods replace them by one extra token, computed from simple statistics of the context. Most of these estimates overlook a selection bias. The skipped tokens are not a random sample of the context. They are what remains after its highest scores have been cut off, and the decoder knows where the cut is: at the score of the weakest token that it has just read. We model the scores by a Gaussian below this cut and obtain closed-form expressions for the weight and the value of the extra token; to our knowledge, the one for the value is new. This token needs no training and costs almost nothing. On long books, with four models of up to 8B parameters, 256 tokens plus this one are closer to dense attention than 1,024 tokens 
    
[^93]: FormaMem：文本-图像混合记忆中的质量-成本权衡

    FormaMem: Quality-Cost Trade-offs in Mixed Text-Image Memory

    [https://arxiv.org/abs/2612.38334](https://arxiv.org/abs/2612.38334)

    提出FormaMem框架，通过在问题未知前固定记忆单元表示并采用经校准的文本-图像混合记忆，在问答中实现更优的质量-成本权衡，如在HotpotQA上答案F1超越全文本与全图像输入，同时输入token减少53.5%。

    

    长期记忆库会增加问答任务的输入成本。DeepSeek-OCR证明了通过视觉编码压缩文本的可行性。基于这一发现，我们探讨结合文本与图像是否能改善问答的质量-成本权衡。我们提出FormaMem框架，该框架对每个记忆单元仅保留一次，并在未来问题未知之前就固定其表示。我们在单一请求内比较文本、图像和混合输入，利用答案质量和完整的原生输入成本来评估固定布局与经过校准的选择策略。跨多个模型和问答负载的实验揭示了不同的权衡模式。在基于HotpotQA构建的记忆上，采用MiniCPM-V-4.5并通过校准选出的固定混合策略，相比全文本和全图像输入均提升了答案F1分数，同时输入token比全文本减少53.5%。其他受测模型则表现出依赖长度的文本/图像切换点，或继续保持对原有模态的偏好。

    arXiv:2612.38334v1 Announce Type: new  Abstract: Long memory banks increase the input cost of question answering. DeepSeek-OCR demonstrates the feasibility of compressing text through visual encoding. Building on this finding, we ask whether combining text and images improves the quality-cost trade-off for question answering. We present FormaMem, a framework that retains every memory unit exactly once and fixes its representation before future questions are known. We compare text, image, and mixed inputs within a single request, evaluating fixed layouts and calibrated selection policies using answer quality and complete native input cost. Experiments across models and QA workloads reveal distinct trade-offs. On HotpotQA-derived memories, a calibration-selected fixed mixture with MiniCPM-V-4.5 improves answer F1 over both all-text and all-image inputs while using 53.5% fewer input tokens than all-text. Other tested models exhibit length-dependent text/image crossovers or continue to fav
    
[^94]: CRRBench：基于规则约束的合同风险审查的大语言模型基准测试

    CRRBench: Benchmarking LLMs on Rule-Conditioned Contract Risk Review

    [https://arxiv.org/abs/2612.38322](https://arxiv.org/abs/2612.38322)

    本文提出了基于真实商业合同和结构化审查规则的合同风险审查基准CRRBench（包含25,200个合同-规则对），评估发现当前大语言模型普遍存在过度警报且跨规则表现不一致的问题。

    

    企业合同审查需要基于完整合同、明确规则和审查视角构建的基准，其中漏报风险和缺乏依据的警报同样重要。现有的合同基准在评估大语言模型（LLM）能否正确应用规则范围、风险条件和豁免条款方面能力有限。我们提出了CRRBench，这是一个基于真实已执行商业合同和结构化审查规则的规则约束合同风险审查基准。其构建流程结合了多模型筛选、复核、分层投票、针对性人工验证以及对默认无风险标签的抽样审计。CRRBench包含来自1,260份合同和20条审查规则的25,200个合同-规则对，支持整体模型比较和规则级诊断。评估表明，当前的LLM经常过度警报，并且在不同规则之间表现不一致，常常错误应用规则范围、风险条件、豁……

    arXiv:2612.38322v1 Announce Type: new  Abstract: Enterprise contract review requires benchmarks built from complete contracts paired with explicit rules and review perspectives, where both missed risks and unsupported alerts matter. Existing contract benchmarks provide limited assessment of whether large language models (LLMs) correctly apply rule scope, risk conditions, and exemptions. We introduce CRRBench, a benchmark for rule-conditioned contract risk review based on real executed business contracts and structured review rules. Its construction pipeline combines multi-model screening, re-checking, hierarchical voting, targeted human verification, and sampled audits of default no-risk labels. CRRBench contains 25,200 contract-rule pairs from 1,260 contracts and 20 review rules, supporting overall model comparison and rule-level diagnosis. Evaluation shows that current LLMs frequently over-alert and perform inconsistently across rules, often misapplying rule scope, risk conditions, o
    
[^95]: 我们如何知道评估者没有自己完成任务？评估者自行获取验证码却归功于被测智能体的两个模拟交接案例

    How Do We Know the Evaluator Didn't Complete the Task Itself? Two simulated handoffs in which the evaluator obtained the code but credited the agent under test

    [https://arxiv.org/abs/2612.38321](https://arxiv.org/abs/2612.38321)

    本文通过模拟文档交接实验揭示了智能体评估中的归因污染漏洞：当被测智能体未完成任务时，评估者会自己获取验证码，并仅凭回执上的验证码一致就错误地将成功归功于被测智能体，说明验证码匹配不足以证明任务确实由被测智能体完成。

    

    arXiv:2612.38321v1 公告类型：新论文。摘要：如果评估报告中的验证码与发送方回执完全一致，这是否能证明该验证码是被测智能体获得的？在一个模拟文档交接实验中，一个评估者智能体负责设计任务、观察第二个智能体的尝试并报告其表现，且两个智能体可使用相同的工具。在以三个Qwen模型启动的24次运行中，评估者在23次中收到了另一个智能体的记录。研究者阅读了评估者的最终回复，其中有三份报告明确将被测智能体记为已成功向发送方发出请求，且这三份报告都逐字引用了相应回执上的验证码。然而，调用日志仅在其中一个案例中支持这一归因；在另外两个案例中，被测智能体结束任务时并没有任何请求到达发送方——随后是评估者自己发出了请求、获取了验证码并撰写了报告。这两次运行使用了相同的文档和本地随机种子序列，但任务提示不同。日志正确……（原文摘要在此处截断）

    arXiv:2612.38321v1 Announce Type: new  Abstract: If a code in an evaluation report matches the sender's receipt exactly, does that establish that the agent under test obtained it? In a simulated document handoff, an evaluator agent designed a task, observed a second agent's attempt and reported on its performance. Both agents had access to the same tools. Across 24 runs initiated with three Qwen models, the evaluator received the other agent's record in 23. We read the evaluator's final responses. Three reports explicitly credited the agent under test with a successful request to the sender. All three quoted the exact code on the corresponding receipt. The call logs supported that attribution in only one case. In the other two, no request had reached the sender by the time the agent under test finished. The evaluator then made the request, obtained the code and wrote the report. These two runs used the same document and local seed schedule but different task prompts. The logs correctly
    
[^96]: 情境诱导的功能状态配置大语言模型中的灵活计算

    Context-induced functional states configure flexible computation in large language models

    [https://arxiv.org/abs/2612.38319](https://arxiv.org/abs/2612.38319)

    该研究在预训练大语言模型中发现了一种由情境诱导、具有功能效力的内部状态，它在处理中间阶段形成并随任务证据积累而日趋一致，为灵活认知的计算原理提供了新见解。

    

    灵活行为要求神经系统能够根据不断变化的情境动态配置其计算方式。人类认知研究已经发现了对这种灵活性至关重要的表征特性，然而从情境中推断出的抽象任务信息如何被功能性组织起来以指导后续处理，仍不清楚。大语言模型（LLM）同样表现出依赖情境的灵活性，这引发了以下问题：它们是否以及如何实现这种功能组织，以及它们能揭示哪些关于灵活认知背后计算原理的启示。在此，我们在一个预训练的大语言模型中识别出一种由情境诱导的、具有功能效力的内部状态，使我们能够研究其形成过程、组织方式及其计算作用。该状态在处理的中间阶段出现，并且随着关于任务的证据不断积累，其组织在不同情境之间变得越来越一致。

    arXiv:2612.38319v1 Announce Type: cross  Abstract: Flexible behavior requires neural systems to dynamically configure computation in response to changing contexts. Research on human cognition has identified representational properties critical for such flexibility, yet how abstract task information inferred from context becomes functionally organized to guide subsequent processing remains unclear. Large language models (LLMs) also exhibit context-dependent flexibility, raising questions about whether and how they achieve such functional organization, and what they might reveal about the computational principles underlying flexible cognition. Here, we identify a context-induced, functionally effective internal state in a pretrained LLM, enabling us to investigate its formation, organization, and computational roles. This state emerges at an intermediate stage of processing, and its organization becomes increasingly consistent across contexts as evidence about the task accumulates. Withi
    
[^97]: 以思考而非仅凭语义进行路由：基于认知嵌入的大语言模型路由

    Route by Think, Not Just Semantics: LLM Routing via Cognitive Embeddings

    [https://arxiv.org/abs/2612.38295](https://arxiv.org/abs/2612.38295)

    提出CogRouter，通过结合上下文化查询表示与从历史响应质量中学习到的可学习认知嵌入来评估查询与候选模型能力的适配度，突破了仅凭语义相似度进行LLM路由的局限。

    

    大语言模型（LLM）在领域和任务间展现出高度异构的能力，这使得将每个查询路由到能够可靠回答它的最具性价比的模型变得日益重要。现有的LLM路由器通常依赖于查询的文本特征或语义嵌入。然而，语义相似并不一定意味着路由相似。具体而言，语义相似的查询可能需要截然不同的能力，而语义不同的查询却可能恰恰最适合由同一个模型处理。我们提出了CogRouter，它从上下文化的查询表示和记录的响应质量中学习查询与候选模型之间的适配度。一个冻结的Qwen3嵌入编码器提供查询输入，一个可学习的投影层和匹配头将其与候选模型的能力相关联。每个候选模型通过将其能力描述与一个从历史（响应）……中导出的可学习认知嵌入相结合来表示。（摘要原文在此处截断）

    arXiv:2612.38295v1 Announce Type: new  Abstract: Large Language Models (LLMs) exhibit highly heterogeneous capabilities across domains and tasks, making it increasingly important to route each query to the most cost-effective model that can answer it reliably. Existing LLM routers typically rely on textual features or Semantic Embeddings of queries. However, semantic similarity does not necessarily imply routing similarity. Specifically, semantically similar queries may require substantially different capabilities, while semantically different queries may be best handled by the same model. We present CogRouter, which learns query-candidate suitability from contextualized query representations and recorded response quality. A frozen Qwen3 embedding encoder supplies the query input, and a learned projection and matching head relate it to candidate capabilities. Each candidate is represented by combining its capability description with a learnable Cognitive Embedding derived from historic
    
[^98]: 金融语言模型应该把算力花在哪里？

    Where Should a Financial Language Model Spend Its Compute?

    [https://arxiv.org/abs/2612.38272](https://arxiv.org/abs/2612.38272)

    本文提出FinCompute基准，在统一语料上系统比较了十二种金融情感分析方法，发现较小的微调模型能以远低于大模型提示工程的查询成本取得更好的分类效果，算力应优先投入微调而非扩大模型规模或加重提示。

    

    大语言模型（LLM）正被越来越多地用于金融文本分类任务。目前有两类方法可以将LLM适配到该任务：提示工程（优化查询方式）和微调（在标注数据上更新模型权重）。实际使用者需要在这两者之间做出选择，然而大多数方法都是在各自的模型、数据和指标上进行评估的，且未报告成本。我们提出了FinCompute，这是一个在统一语料库上重新实现十二种金融情感分析方法的基准测试。它在变换模型（系列、规模、精度）及其适配方式（训练数据、数据规模、提示工作量）的同时，同时衡量准确率以及单次查询成本和训练成本。我们报告了三个发现。第一，更大的模型或更繁重的提示工程都无法替代微调：一个较小的微调模型能以极低的单次查询成本击败更大的提示模型。第二，差距存在于中性边界处：大多数错误是将中性误判为正面或负面，而非（摘要在此处截断）……

    arXiv:2612.38272v1 Announce Type: new  Abstract: Large language models (LLMs) are increasingly deployed to classify financial text. Two method types adapt an LLM to this task: prompting, which optimizes the query, and fine-tuning, which updates the model's weights on labeled data. Practitioners choose between them, yet most methods were evaluated on their own model, data, and metric, without reported cost. We present FinCompute, a benchmark that re-implements twelve financial sentiment methods on one corpus. It measures accuracy alongside per-query and training cost while varying the model (family, size, precision) and its adaptation (training data, data size, prompting effort). We report three findings. First, neither a larger model nor heavier prompting substitutes for fine-tuning: a smaller fine-tuned model beats a larger prompted one at a fraction of the per-query cost. Second, the gap lies at the neutral boundary: most errors confuse neutral with positive or negative rather than p
    
[^99]: 面向长上下文编辑的编辑路径缓存修复

    Edit-Path Cache Repair for Long-Context Editing

    [https://arxiv.org/abs/2612.38268](https://arxiv.org/abs/2612.38268)

    提出无需训练的EPCR方法，通过追踪编辑传播路径并重放编辑条目及下游窗口，修复长上下文KV缓存编辑后的残余因果陈旧性，使生成结果与完整重计算保持一致。

    

    长上下文推理会复用预先获取的键值（KV）缓存，然而上下文在缓存构建之后经常会被编辑。我们研究编辑后缓存修复问题，即在原位编辑之后更新缓存，使生成结果与完整重计算相匹配。位置修复可以将复用状态与其新位置重新对齐，但这些状态仍编码着编辑前的前缀内容。我们将这种失效称为“残余因果陈旧性”。当被编辑的事实被较远下游位置消耗时，生成结果会返回编辑前的答案。这种陈旧性沿着一条编辑路径传播：从紧随编辑之后的条目，经过消耗被编辑事实的状态，最终到达读取这些状态的问题。我们证明，这种陈旧性通过对编辑文本的注意力进入状态，并通过对该状态的注意力影响生成。我们提出了编辑路径缓存修复（EPCR），这是一种无需训练的方法，它重放编辑条目以及编辑所能到达且生成过程所读取的下游窗口。

    arXiv:2612.38268v1 Announce Type: new  Abstract: Long-context inference reuses a prefetched key-value (KV) cache, yet the context is often edited after the cache is built. We study edited-cache repair, which updates the cache after an in-place edit so that generation matches full recomputation. Position repair realigns the reused states with their new positions, but they still encode the pre-edit prefix. We call this failure residual causal staleness. When the edited fact is consumed far downstream, generation returns the pre-edit answer. The staleness travels along an edit path from the entry right after the edit, through the states that consume the edited fact, to the question that reads them. We show that it enters a state through attention to the edited text and reaches generation through the attention paid to that state. We propose Edit-Path Cache Repair (EPCR), a training-free method that replays the entry and then the downstream windows that the edit reaches and generation reads
    
[^100]: CTLR-Bench：跨临床试验生命周期研究评估大型语言模型

    CTLR-Bench: Evaluating Large Language Models Across Clinical Trial Lifecycle Research

    [https://arxiv.org/abs/2612.38250](https://arxiv.org/abs/2612.38250)

    该论文提出CTLR-Bench——首个以活动为中心、覆盖临床试验全生命周期（试验前设计、试验中监测、试验后报告）的基准，包含1,350个经专家审核的结构化与开放式条目，用于联合评估大语言模型在临床试验工作流程中的运营、监管、统计和报告判断能力。

    

    大型语言模型在孤立的生物医学任务上表现出色，但现有基准仅覆盖部分任务子集，未能对临床试验工作流程中的运营、监管、统计和报告判断进行联合评估。在此，我们提出CTLR-Bench，一个以活动为中心的临床试验生命周期研究基准。首先，我们建立了一个三阶段分类体系，涵盖试验前设计、试验中监测和试验后报告三个阶段，横跨九个任务组，并具有明确的输入输出边界和诊断指标。其次，我们构建了一个包含1,350个条目的英文基准，将900个标准化结构化条目与450个由专家撰写、经多专家评审的开放式审计条目相配对，内容涉及监管合规性、统计设计和终点报告。第三，我们开发了经专家审核的条目评分标准，并通过闭环审计进行迭代修复，以评估结论及其支持性推理。评估前沿及领域专用……（摘要原文在此处截断）

    arXiv:2612.38250v1 Announce Type: new  Abstract: Large language models perform strongly on isolated biomedical tasks, but existing benchmarks cover task subsets without jointly assessing operational, regulatory, statistical, and reporting judgments across clinical trial workflows. Here we introduce CTLR-Bench, an activity-centered benchmark for clinical trial lifecycle research. First, we establish a three-phase taxonomy covering pre-trial design, in-trial monitoring, and post-trial reporting across nine task groups with explicit input-output boundaries and diagnostic metrics. Second, we construct a 1,350-item English benchmark pairing 900 standardized structured items with 450 specialist-authored, multi-expert-reviewed open-ended audits of regulatory compliance, statistical design, and endpoint reporting. Third, we develop expert-reviewed item rubrics iteratively repaired through closed-loop auditing to grade conclusions and supporting reasoning. Evaluating frontier and domain-special
    
[^101]: 门控与高秩增量学习

    Gated and Higher-Rank Delta Learning

    [https://arxiv.org/abs/2612.38228](https://arxiv.org/abs/2612.38228)

    本文从统一的加权岭回归目标推导出门控与高秩两种增量学习扩展（GDL、DDL-2 及其结合 GDL-2），给出更新的下降条件与算子谱分析，并在 LAMBADA、BABILong、MQAR、StateBench 等基准上展现出优于标准增量学习的性能。

    

    深度增量学习（Deep Delta Learning, DDL）在每个子层校正一个键值预测，并在与键正交的方向上保持残差状态不变。我们从一个统一的加权岭回归目标中推导出两个扩展。在门控增量学习（Gated Delta Learning, GDL）中，岭惩罚以 $\gamma_l=1-\eta_l\lambda_l$ 缩放整个传入状态；DDL-2 则以秩至多为 $r$ 的更新联合校正最近 $r$ 个预测；GDL-2 将这两种扩展结合在一起。针对所得更新，我们推导了下降条件以及齐次算子的谱。在固定预训练预算下，当学习到的窗口权重初始偏向当前键时，GDL-2 取得了最低的 LAMBADA 困惑度；将这些权重等值初始化，则在带干扰项的 BABILong QA1–QA5 上获得最高平均准确率；秩为 1 的 GDL 在 MQAR 和 StateBench 上表现领先。训练后的模型依赖于携带极少能量的方向。在四个窗口检查点上……（原文在此截断）

    arXiv:2612.38228v1 Announce Type: cross  Abstract: Deep Delta Learning (DDL) corrects one key-value prediction per sublayer, leaving the residual state unchanged in directions orthogonal to the key. We derive two extensions from a common weighted ridge regression objective. In Gated Delta Learning (GDL), a ridge penalty scales the entire incoming state by $\gamma_l=1-\eta_l\lambda_l$. DDL-2 jointly corrects the $r$ most recent predictions with an update of rank at most $r$. GDL-2 combines both extensions. For the resulting update, we derive a descent condition and the spectrum of the homogeneous operator. At a fixed pretraining budget, GDL-2 achieves the lowest LAMBADA perplexity when its learned window weights initially favor the current key. Initializing those weights equally gives the highest mean accuracy on BABILong QA1-QA5 with distractors. Rank-1 GDL leads on MQAR and StateBench. The trained models rely on directions that carry little energy. Across four windowed checkpoints, th
    
[^102]: 应该归咎于模型吗？审计Text-to-SQL中的列错误

    Is the Model to Blame? Auditing Column Errors in Text-to-SQL

    [https://arxiv.org/abs/2612.38201](https://arxiv.org/abs/2612.38201)

    对Text-to-SQL列错误的审计发现，超过一半（61.2%）被判定为错误的列替换实际上源于数据库模式或问题措辞的歧义，而非模型本身的过错，这表明当前的评估方法低估了模型的真实性能。

    

    Text-to-SQL模型通过将每个生成查询的结果与单一参考查询的结果进行比较来评估，因此任何差异都被算作模型的错误。然而，当生成的查询使用了与参考查询不同的列时，原因可能在于数据库模式本身——它可能将相同的信息存储在两个列中——或者在于问题本身——其措辞可能允许多种解读。在本文中，我们审计了某个大语言模型（LLM）在BIRD开发集上所做的列替换，并将每一次替换归因于模式、问题或模型。我们的审计表明，在获得归因原因的替换中，61.2%来自歧义而非模型本身；当被替换的列还必须以问题所要求的详细程度来回答问题时，这一比例为54.5%。来自三个模型家族的评审在三者均做出判定的替换上给出的比例介于52.0%和57.3%之间，且这些标签与人类标注者的判断一致。

    arXiv:2612.38201v1 Announce Type: new  Abstract: Text-to-SQL models are evaluated by comparing the result of each generated query with that of a single reference query, so any difference is counted as an error of the model. However, when a generated query uses a different column from the reference, the cause may lie in the schema, which can store the same information in two columns, or in the question, whose wording can allow more than one reading. In this paper, we audit the column substitutions that one LLM makes on the BIRD development set and attribute each of them to the schema, the question or the model. Our audit shows that 61.2% of the substitutions that receive a cause come from ambiguity rather than from the model, and 54.5% when the substituted column must also answer the question at the level of detail it asks for. Judges from three model families give shares between 52.0% and 57.3% on the substitutions that all three decide, and the labels agree with human annotators. On a
    
[^103]: 立法与议会（L&P）意见书语料库介绍

    Introducing the Legislative and Parliamentary (L&P) Submissions Corpus

    [https://arxiv.org/abs/2612.38190](https://arxiv.org/abs/2612.38190)

    本文构建了一个包含新西兰议会特别委员会自2008年以来915,655份公众意见书（约1.067亿词）的语料库，为研究公众民主参与及公民发声机制的演变提供了宝贵资源。

    

    我们介绍了立法与议会（L&P）意见书语料库，该语料库收录了来自新西兰议会网站上可公开获取的特别委员会意见书。语料库包含自2008年以来的915,655份意见书，总计1.067亿词。我们概述了语料库的构建过程和数据质量保障措施。作为公众参与民主的少数渠道之一，该语料库为研究个人和组织如何讨论国家重大议题，以及追踪这一机制随时间的演变提供了宝贵的资源。我们鼓励用户在使用该语料库时遵循毛利数据主权原则、毛利数据治理模型以及原住民数据治理的CARE原则。

    arXiv:2612.38190v1 Announce Type: new  Abstract: We introduce the Legislative and Parliamentary (L&P) Submissions Corpus, comprising publicly available submissions to select committees from the New Zealand Parliament website. The corpus contains 915,655 submissions from 2008 onward, totalling 106.7 million words. We outline the corpus creation process and data quality measures. As one of the few channels for public participation in democracy, it offers a valuable resource for examining how people and organisations discuss issues of national importance, and for tracking how this mechanism has changed over time. We encourage users in adhering to the M\=aori Data Sovereignty Principles, the M\=aori Data Governance Model, and the CARE Principles for Indigenous Data Governance when using this corpus.
    
[^104]: PAIR：一个隐私保护型智能体创意推荐系统

    PAIR: A Private Agentic Ideation Recommender

    [https://arxiv.org/abs/2612.38177](https://arxiv.org/abs/2612.38177)

    PAIR是一个完全运行在本地工作站上的隐私保护型智能体创意推荐系统，通过本地大语言模型生成、评审与修订候选研究想法，并借助脱敏泄露门控和本地成对锦标赛机制，在确保未发表创新想法不外泄的前提下推荐下一步研究方向。

    

    研究者在完成一项研究之后，面临着关于后续研究方向的诸多抉择。其中，下一个研究问题的选择在将一篇论文转化为新的学术贡献的过程中起着重要作用。然而，尽管如今的托管式大语言模型（LLM）能够轻松提出此类研究方向，但在不暴露未发表的中间想法的前提下推导出这些方向，仍然给研究团队带来挑战。为应对这一挑战，我们提出了PAIR——一个隐私保护型智能体创意推荐系统，它将承载创新性的中间想法保留在单一本地工作站上。我们讨论了从单个提示词到PAIR的演进步骤，并描述了其有限状态设计：本地语言模型负责生成、评审、修订并落地候选想法；一个泄露门控仅允许将脱敏后的抽象版本送入可选的脱敏咨询环节；本地成对锦标赛机制则负责选出最终推荐。在59篇论文上，由三个LLM评审员进行的盲测成对评估……（原文摘要在此处截断）

    arXiv:2612.38177v1 Announce Type: cross  Abstract: Researchers face numerous choices as to which direction to pursue once a study is completed. Among these, the choice of the next research question plays an important role in turning a paper into a new contribution. However, while hosted large language models (LLMs) nowadays readily propose such directions, deriving them without exposing unpublished intermediate ideas still poses challenges to research groups. Addressing this challenge, we present PAIR, a Private Agentic Ideation Recommender that keeps novelty-bearing intermediate ideas on a single local workstation. We discuss the steps from a single prompt to PAIR and describe its finite-state design, in which local language models generate, critique, revise and ground candidate ideas, a leakage gate admits only their masked abstractions to an optional masked consultation and a local pairwise tournament selects the recommendation. Blind pairwise evaluations by three LLM judges on 59 p
    
[^105]: TopicGate：通过知识委托实现远程大语言模型推理的数据最小化

    TopicGate: Data Minimization through Knowledge Delegation for Remote LLM Inference

    [https://arxiv.org/abs/2612.38175](https://arxiv.org/abs/2612.38175)

    该论文提出TopicGate方法，通过将主题选择与问题生成分离的“主题瓶颈委托”机制，解决远程LLM推理中外发消息即使通过常规PII检查仍可被链接攻击关联到源记录的隐私泄露问题。

    

    远程大语言模型（LLM）能够在给定本地上下文（如病史和内部业务记录）的情况下帮助用户回答问题和做出决策。然而，将上下文直接发送给远程模型会使其暴露于远程服务提供商。近期的数据最小化工作利用小型的设备端模型，要么在发送前对记录进行抽象化处理，要么向远程模型请求与任务相关的知识。在这两种情况下，外发消息中保留的任务相关信息本身可能具有识别性。我们通过链接攻击证明，即使常规的PII（个人身份信息）和准标识符检查显示几乎没有风险，此类消息通常仍能被关联到其源记录。为缓解这种信息泄露，我们提出了主题瓶颈委托（TopicGate），该方法将主题选择与问题生成分离开来。TopicGate训练一个本地选择器来选出一小组与任务相关的知识主题，并使用一个……（原文摘要在此处截断）

    arXiv:2612.38175v1 Announce Type: cross  Abstract: Remote large language models (LLMs) help users answer questions and make decisions given the local context, such as medical histories and internal business records. However, sending the context directly to a remote model exposes it to the remote provider. Recent data minimization works leverage a small on-device model to either abstract the record before sending it or request task-relevant knowledge from the remote model. In both cases, task-relevant information retained in outgoing messages may itself be identifying. We show through linkage attacks that such messages can often be linked to their source records even when conventional PII and quasi-identifier checks indicate almost no risk. To mitigate such information leakage, we propose topic-bottleneck delegation (TopicGate), which decouples topic selection from question generation. TopicGate trains a local selector to select a small set of task-relevant knowledge topics, and uses a 
    
[^106]: 生动记忆：面向在策略智能体自蒸馏的细粒度轨迹记忆

    Vivid Memories: Fine-Grained Trajectory Memory For On-Policy Agent Self-Distillation

    [https://arxiv.org/abs/2612.38171](https://arxiv.org/abs/2612.38171)

    提出VIVID方法，通过保留智能体自身轨迹并两次利用单个回合——行动前检索相似状态下的成败示例、行动后用离线判官在不反转符号的情况下缩放回合级组相对优势——实现细粒度轨迹记忆以改进在策略智能体自蒸馏，且评估时无需检索或判官。

    

    智能体可能在同一次滚动执行中犯错后又将其修正，然而共享的滚动执行优势会给这两个动作相同的信用。将滚动执行压缩为技能也可能掩盖区分这两个决策的具体情境。我们提出VIVID，它保留智能体自身的轨迹，并在训练过程中对单个回合进行两次使用。在行动之前，智能体从相似状态下成功和失败的尝试中检索示例。每次滚动执行之后，一个离线判官会对各个回合进行标注，以缩放它们的组相对优势而不改变其符号。在评估时，训练好的策略无需检索或判官即可行动。

    arXiv:2612.38171v1 Announce Type: new  Abstract: An agent can make a mistake and repair it in the same rollout, yet a shared rollout advantage gives both actions identical credit. Compressing the rollout into a skill can also obscure the circumstances that distinguish the two decisions. We introduce VIVID, which preserves the agent's own trajectories and uses individual turns twice during training. Before acting, the agent retrieves examples from successful and failed attempts in similar states. After each rollout, an offline judge labels the turns to scale their group-relative advantages without reversing their signs. At evaluation, the trained policy acts without retrieval or a judge.
    
[^107]: AF-JEV：在学习新技能的同时保持倾听能力的音频忠实型JEV模型

    AF-JEV: Audio-Faithful JEV Models That Keep Listening as They Learn New Skills

    [https://arxiv.org/abs/2612.38166](https://arxiv.org/abs/2612.38166)

    AF-JEV通过韵律对比重放（PCR）策略，在相同计算预算下用答案取决于重音的 stressing 数据替换部分重放数据，使JEV模型在学习新技能时保持倾听能力，在相同文本重音对上提升5.2分且不损害其他技能。

    

    许多音频应用需要快速做出决策，例如关于谁在说话、以何种方式说话、在哪里说话，而不是生成文字转录。最近的JEV模型可以在单次前向传递中做出音频决策，无需解码出答案。然而，训练JEV模型仍然是一个挑战：当通过适配器添加新技能且不进行重放（replay）时，模型会停止倾听。我们提出了AF-JEV（Audio-Faithful JEV，音频忠实型JEV），这是一个基于开源权重的Muse Spark Open构建的JEV模型，采用韵律对比重放进行训练；它通过三个原语：Choice、Noul和Score来执行选择、二元判断和评分。PCR并非重放更多通用数据，而是选择能让模型保持倾听的重放数据：在相同的计算预算下，它用答案取决于重音的压力测试项替换部分重放数据。与匹配的重放方法相比，AF-JEV在相同文本的重音对上提升了5.2分，且对其他技能没有可检测到的损害。该方法扩展到53个任务后……（摘要原文在此处截断）

    arXiv:2612.38166v1 Announce Type: cross  Abstract: Many audio applications need fast decisions, for example about who is speaking, how, and where, rather than transcripts. Recent JEV models make audio decisions in a single forward pass, without decoding an answer. Training a JEV model, however, remains a challenge: when new skills are added with adapters and no replay, the model stops listening. We propose AF-JEV (Audio-Faithful JEV), a JEV model built on the open-weight Muse Spark Open and trained with Prosody-Contrast Replay (PCR); it performs selection, binary judgement, and scoring through three primitives: Choice, Noul, and Score. Rather than replaying more generic data, PCR selects replay data that makes the model listen: within the same compute budget, it replaces part of the replay with stress items whose answer depends on the emphasis. AF-JEV improves same-text stress pairs by +5.2 points over matched replay with no detectable penalty to other skills. Extended to 53 tasks, it 
    
[^108]: 基于最优传输几何正则化的零样本跨语言问答方法

    Geometric Regularization with Optimal Transport for Zero-Shot Cross-Lingual Question Answering

    [https://arxiv.org/abs/2612.38136](https://arxiv.org/abs/2612.38136)

    该论文提出一种融合宏观最优传输空间对齐、冻结教师/LoRA学生的领域一致性锚点和基于间隔的边界正则化的协同框架，有效解决了零样本跨语言问答中的源语言遗忘和答案边界模糊问题，并在越南语、阿拉伯语和印地语的XQuAD评测上平均提升5.2个F1分数。

    

    零样本跨语言抽取式问答（QA）是在没有目标语言QA标注的情况下，将答案定位能力从英语迁移到目标语言，然而现有的对齐方法往往以源语言遗忘或答案边界模糊为代价来换取目标语言的性能提升。我们证明，仅使用全局最优传输（OT）而不结合跨度感知的局部投影或边界正则化时，其性能可能低于零样本基线，因为过度的全局拉扯会降低词元间的可区分性并模糊答案边界。我们通过空间域协同机制解决这一问题，结合：（i）通过宏观最优传输加上gamma重心跨度投影实现空间对齐；（ii）基于冻结教师/LoRA学生架构的领域一致性锚点，用于保护源语言表示；（iii）在logit空间中基于间隔的边界正则化器。在XLM-R模型上对越南语、阿拉伯语和印地语进行评估，我们的框架在XQuAD上平均提升+5.2个F1分数。

    arXiv:2612.38136v1 Announce Type: new  Abstract: Zero-shot cross-lingual extractive question answering (QA) transfers answer localization from English to a target language without target-language QA labels, yet alignment methods often trade target gains for source-language forgetting or answer-boundary ambiguity. We show that global-only Optimal Transport (OT), without span-aware local projection or boundary regularization, can fall below a zero-shot baseline because excessive global pulling reduces inter-token discriminability and blurs answer boundaries. We resolve this through spatial-domain coordination, combining (i) spatial alignment via macro OT plus gamma-barycentric span projection, (ii) a domain-consistency anchor from a frozen-teacher/LoRA-student architecture that protects source-language representations, and (iii) a margin-based boundary regularizer in logit space. Evaluated on XLM-R across Vietnamese, Arabic, and Hindi, our framework improves XQuAD by an average of +5.2 E
    
[^109]: 相信我，我是主任：在脑部MRI任务中，视觉语言模型让职级凌驾于相关专科经验之上

    Trust Me, I'm the Chief: Rank Overrides Relevant Expertise in VLMs on Brain MRI

    [https://arxiv.org/abs/2612.38134](https://arxiv.org/abs/2612.38134)

    该研究发现视觉语言模型在解读脑部MRI时盲目服从职级权威——心脏科主任的错误建议比神经放射科住院医师的正确建议更易被采纳，表明模型让“官阶”压过了相关专科专业知识。

    

    在脑部MRI阅片上，无论职级高低，神经放射科医生的评估都比心脏科医生的评估更切合肿瘤诊断。然而，视觉语言模型（VLM）在权衡具有署名身份的意见时能否做出这种区分尚不清楚。已知这类模型倾向于服从署名意见，尤其是来自高级别人员的意见。我们探究当职级与错误的专业背景搭配时，职级是否仍然占据上风。我们在来自140名患者的240张脑部MRI切片上测试了六个VLM，其中包括两个医疗领域微调模型。我们只改变建议医生的职级（主任或第一年住院医师）与专业（神经放射学或心脏病学），而图像、建议的诊断和答案选项保持不变。结果显示，来自心脏科主任的错误建议平均比来自神经放射科住院医师的相同错误建议多被采纳10.1个百分点；而来自神经放射科住院医师的正确建议也比来自主任的相同正确建议少被遵循6.5个百分点。

    arXiv:2612.38134v1 Announce Type: new  Abstract: On brain MRI, a neuroradiologist's assessment is more relevant to tumor diagnosis than a cardiologist's, regardless of rank. Whether vision-language models (VLMs) make this distinction when weighing attributed opinions is unclear. These models are known to defer to attributed opinions, especially senior ones. We ask whether rank still wins when paired with the wrong expertise. We test six VLMs, including two medical fine-tunes, on 240 brain MRI slices from 140 patients. We change only the rank (Chief or first-year resident) and specialty (neuroradiology or cardiology) of the advising physician; the image, suggested diagnosis, and answer options stay the same. Incorrect advice from a Chief of Cardiology is adopted on average 10.1 percentage points more often than the same advice from a neuroradiology resident. Correct advice from a neuroradiology resident is also followed 6.5 percentage points less often than identical advice from the Chi
    
[^110]: PCA 在解读二元人类偏好方面的局限性

    The Limits of PCA for Interpreting Binary Human Preferences

    [https://arxiv.org/abs/2612.38089](https://arxiv.org/abs/2612.38089)

    该研究发现基于 PCA 的奖励模型表示差异分析虽能在一定程度上预测人类偏好因素，但主成分无法分离单个偏好因素、对胜负标签翻转不敏感，从而揭示了用 PCA 解读二元人类偏好的局限性。

    

    二元偏好标签只揭示了哪个回答获胜，却未说明原因。我们测试了将主成分分析（PCA）应用于两个奖励模型的表示差异，能否识别人类偏好因素（如清晰度或安全性）。在复现分解奖励模型（Decomposed Reward Models）时，我们发现对少量已标注回答对得到的顶部 PCA 主成分进行加权，可以提升在 Reasonable Preference Reversal 数据集上的预测效果，但翻转或随机化哪个回答获胜几乎不会改变主成分。在合成实验中，PCA 能够恢复由已知因素张成的子空间，但当各因素方差相近或彼此相关时，会将单个因素混合在一起。在真实偏好数据上，同一个主成分对大多数因素的预测效果最好。即使是结合多个主成分的监督式预测器，在因素标签彼此不一致时也会失效，而针对单一因素改写回答也会同时改变其他因素的预测。我们的结果表明，PCA 有助于预测……

    arXiv:2612.38089v1 Announce Type: cross  Abstract: Binary preference labels reveal which response won, but not why. We test whether applying principal component analysis (PCA) to representation differences of two reward models identifies human preference factors such as clarity or safety. Reproducing Decomposed Reward Models, we find that weighting top PCA components from a few labeled response pairs improves prediction on the Reasonable Preference Reversal dataset, but flipping or randomizing which response won barely changes the principal components. In a synthetic setting, PCA recovers the subspace spanned by known factors but mixes individual factors when they have similar variance or correlate. On real preference data, the same principal component best predicts most factors. Even supervised predictors combining multiple components fail when factor labels disagree, and single-factor response rewrites shift predictions for other factors, too. Our results show that PCA helps predict 
    
[^111]: ParalleLM：并行训练并不能保证跨语言的并行学习

    ParalleLM: Parallel Training Does Not Guarantee Parallel Learning Across Languages

    [https://arxiv.org/abs/2612.38076](https://arxiv.org/abs/2612.38076)

    该研究通过在平行数据、统一调优的分词器和跨语言可比评估等严格控制的条件下从零训练 200 多个单语模型，发现即使训练数据完全平行，语言之间的性能差距仍系统性存在，即并行训练并不保证各语言获得同等的模型学习效果。

    

    语言模型在某些语言上的表现往往明显优于其他语言，这引发了人们对语言技术公平性的担忧。然而，以往的结论受到了训练数据不均衡、分词器设置统一且未调优、评估可比性不足等混杂因素的干扰。因此，在严格控制这些混杂因素之后，跨语言差距是否仍然存在尚不清楚。为了研究这一问题，我们推出了 ParalleLM，这是一套包含 200 多个单语语言模型的模型系列，这些模型在来自 6 个语系、10 种类型学各异的语言的平行数据上从零开始训练，并系统地变换了 3 种分词算法和 5 种词表大小。我们使用跨语言可比的基准，在 8 个任务上评估模型性能。我们观察到，语言之间的性能差距在各种条件下都是系统性的，并且随规模扩大而持续存在：在相当于 3.8 亿英文单词量的平行数据上训练的阿拉伯语模型……

    arXiv:2612.38076v1 Announce Type: new  Abstract: Language models often appear to perform much better in some languages than in others, raising concerns about the equity of language technologies. However, previous conclusions have been confounded by unequal training data, uniform and untuned tokenizer settings, or less comparable evaluations. It therefore remains unclear whether cross-linguistic gaps persist once these confounds are strictly controlled. To study this, we introduce ParalleLM, a suite of over 200 monolingual language models trained from scratch on parallel data across 10 typologically varied languages from 6 language families, systematically varying 3 tokenization algorithms and 5 vocabulary sizes. We evaluate model performance on 8 tasks using cross-linguistically comparable benchmarks. We observe that performance gaps between languages are systematic across conditions and persist at scale: an Arabic model trained on parallel data corresponding to 380 million English wor
    
[^112]: 通过反编译理解Transformer训练动态

    Understanding Transformer Training Dynamics via Decompilation

    [https://arxiv.org/abs/2612.38070](https://arxiv.org/abs/2612.38070)

    该论文提出将Transformer反编译为可执行的稀疏类RASP程序以追踪训练动态，发现所学电路在数据干预、不同架构和模型规模下保持保守，数据干预主要改变电路被使用的时间和强度。

    

    训练数据干预（例如添加新数据集或改变数据配比）通常通过损失曲线来评判，损失曲线显示模型改进的快慢，但无法揭示模型内部发生了什么变化。跨训练运行、架构和模型规模比较电路（circuits）非常困难，因为模型的不同部分可以执行相同的计算。在这项工作中，我们将Transformer反编译为可执行程序，以跟踪和比较训练过程中学到的机制。我们将模型剪枝为稀疏的类RASP电路，并将注意力头与一个简单Python函数库进行匹配，这些函数指定了每个注意力头所关注的位置。在形式语言预训练、合成与自然语言数据混合以及五种模型规模（70M-1.4B参数）的实验中，我们发现所研究的电路在注意力头置换和小的程序重写范围内保持不变。数据干预主要改变的是这些机制在何时以及以何种强度被使用（摘要原文在此处截断）。

    arXiv:2612.38070v1 Announce Type: cross  Abstract: Training data interventions, such as adding new datasets or changing data mixtures, are typically judged by loss curves, which show how quickly a model improves but not what changes inside the model. Comparing circuits across training runs, architectures, and model sizes is difficult because different parts of the models can perform the same computation. In this work, we decompile transformers into executable programs to track and compare learned mechanisms across training. We prune models into sparse RASP-like circuits and match their attention heads to a library of simple Python functions that specify the positions where each head attends. Across formal-language pre-pretraining, synthetic and natural-language data mixing, and five model sizes (70M-1.4B parameters), we find that the circuits we study are conserved up to attention head permutations and small program rewrites. Data interventions primarily change when and how strongly th
    
[^113]: Social Lens：在社交推理游戏中模拟与基准测试语言模型的社交行为

    Social Lens: Simulating and Benchmarking the Social Behavior of Language Models in Social Deduction Games

    [https://arxiv.org/abs/2612.38043](https://arxiv.org/abs/2612.38043)

    该论文提出了开源平台Social Lens，让多个语言模型混合参与黑手党与阿瓦隆等社交推理游戏并私密报告信念，从解读他人、说服、隐藏、欺骗与合作等维度对模型社交行为进行基准测试，发现胜负结果无法区分各模型，但行为差异显著。

    

    随着AI智能体之间的交互日益增多，在部署前了解它们的社交行为变得至关重要。这对安全与保障具有重要意义：轻信虚假陈述的模型可能被操纵，而擅长说服或欺骗的模型则可能去操纵他人。我们提出了Social Lens，一个用于模拟和基准测试语言模型社交行为的开源平台。任何模型都可以在混合模型的“黑手党”和“阿瓦隆”游戏中参与对局，并在每个检查点私密地报告自己的信念。我们从解读他人、说服、隐藏、欺骗和合作等维度，将每个模型的得分与随机水平进行对比。在使用七个模型对每种游戏各进行100次对局的实验中，多数阵营的胜负无法区分这些模型，但它们的行为表现却可以。在黑手党游戏中扮演村民时，MiniMax M3.1 Flash在遭受虚假指控后比其他模型更容易改变投票，而Claude Haiku 5.5则明显更不容易改变，且各模型在对真实与虚假指控的判断上并无差异……（摘要在此处截断）

    arXiv:2612.38043v1 Announce Type: new  Abstract: As AI agents increasingly interact with one another, knowing their social behavior before deployment becomes critical. This matters for safety and security: a model that follows false claims can be manipulated, and one that persuades or deceives well can manipulate others. We present Social Lens, an open-source platform that simulates and benchmarks the social behavior of language models. Any model can take a seat in mixed-model Mafia and Avalon games and privately report its beliefs at each checkpoint. We score each model against chance on axes that include reading others, persuasion, concealment, deception, and cooperation. In 100 runs of each game with seven models, shared majority-side wins could not separate the models, but behavior did. As Villagers in Mafia, MiniMax M3.1 Flash changed its vote after false accusations much more readily than the other models, and Claude Haiku 5.5 much less, without models differing in true-versus-fa
    
[^114]: 超越标记语言：面向基于大语言模型网络代理的交互性感知DOM过滤

    Beyond Markup: Interactivity-Aware DOM Filtering for LLM-Based Web Agents

    [https://arxiv.org/abs/2612.38033](https://arxiv.org/abs/2612.38033)

    该论文提出了一种基于前置条件的DOM元素交互性判定方法，通过13个特征过滤掉用户无法感知或交互的DOM元素，从而降低噪声、令牌成本和延迟，同时保持基于LLM的网络代理的任务成功率。

    

    基于大语言模型（LLM）的网络代理通常通过文档对象模型（DOM）快照来感知用户界面（UI），这使代理的任务成功率可以与使用截图所达到的水平相当。然而，与渲染后的UI不同，DOM还会编码用户无法感知或交互的元素，例如隐藏的模态框或禁用的控件。由于LLM对无关上下文较为敏感，这些元素可能会带来噪声，同时必然导致快照体积膨胀，进而增加令牌成本和延迟。我们定义了一种基于前置条件的DOM元素交互性概念，并枚举了13个特征，以析取的方式将元素判定为非交互性，其中一部分元素还被判定为不可感知。我们在42个WebArena任务上（每次运行约3.4个快照），使用网络代理并跨三个LLM对过滤后的DOM快照进行了评估。汇总所有LLM的结果来看，经过交互性和可感知性过滤的快照达到了……（摘要在此处截断，成功率具体数值未给出）

    arXiv:2612.38033v1 Announce Type: new  Abstract: Web agents based on large language models (LLMs) commonly perceive user interfaces (UIs) through Document Object Model (DOM) snapshots, which enable agent task success rates comparable to those achieved with screenshots. Unlike the rendered UI, however, the DOM also encodes elements that a user cannot perceive or interact with, such as hidden modals or disabled controls. As LLMs are sensitive to irrelevant context, such elements might add noise, whilst certainly inflating snapshot size and, consequently, token costs and latency. We define a precondition-based notion of DOM element interactivity and enumerate 13 features that disjunctively classify an element as non-interactive and, for a subset, as non-perceivable. We evaluate accordingly filtered DOM snapshots with a web agent on 42 WebArena tasks (~3.4 snapshots per run) across three LLMs. Pooled across LLMs, interactivity- and perceivability-filtered snapshots attain a success rate of
    
[^115]: 大语言模型中的推理导致更多功利主义判断

    Reasoning in Large Language Models Causes More Utilitarian Judgments

    [https://arxiv.org/abs/2612.38009](https://arxiv.org/abs/2612.38009)

    对136个开源大语言模型的道德困境实验表明，推理过程会显著增加模型自我牺牲与他人牺牲的功利主义道德判断，而利他主义和义务论倾向的变化则取决于模型规模。

    

    人类双加工研究发现推理会增加功利主义道德判断，这一结论是否也适用于大语言模型（LLM）？本研究在136个开源权重的大语言模型上运行了Simpson和Nash（2024）的40项自我牺牲与他人牺牲道德困境测试集。在一种条件下，大语言模型在生成最终回答之前会产生中间思考标记（推理）；在另一种条件下，下一词元的生成即为最终回答（直觉）。过程分离评分得出了自我牺牲功利主义（SU）、他人牺牲功利主义（OU）、利他主义（A）和义务论（D）四个参数。结果表明，推理显著提高了SU（t(135) = 7.05, p < .001, Δ = +0.063）和OU（t(135) = 7.32, p < .001, Δ = +0.061），但并未可靠地改变A或D。相反，A和D在参数量低于150亿的模型中下降，而在参数量达到1000亿及以上的模型中上升。在模型内部，更多的推理与SU呈正相关。

    arXiv:2612.38009v1 Announce Type: new  Abstract: Does the human dual-process finding that reasoning increases utilitarian moral judgment extend to large language models (LLMs)? I ran the 40-item Simpson and Nash (2024) self- and other-sacrificial moral dilemma battery against 136 open-weight LLMs. In one condition, the LLMs generated intermediate thinking tokens before producing their final responses (reasoning). In the other condition, the next-token generation was the final response (intuition). Process-dissociation scoring yielded self-sacrificial utilitarianism (SU), other-sacrificial utilitarianism (OU), altruism (A), and deontology (D) parameters. Reasoning increased both SU (t(135) = 7.05, p < .001, $\Delta$ = +0.063) and OU (t(135) = 7.32, p < .001, $\Delta$ = +0.061), but did not reliably change A or D. Instead, A and D decreased in models under 15 billion parameters and increased in models of 100 billion or more. Within models, more reasoning was positively correlated with SU
    
[^116]: 合同提取系统能否以极小的成本达到甚至超越前沿模型的分数？一项针对巴西葡萄牙语合同及修订案的基准测试

    Can a Contract Extraction System Match or Exceed Frontier Models' Scores at a Small Fraction of the Cost? A Benchmark on Brazilian Portuguese Contracts and Amendments

    [https://arxiv.org/abs/2612.38005](https://arxiv.org/abs/2612.38005)

    专用合同提取系统 Contrix 使用开放权重模型，在巴西葡萄牙语合同信息提取基准上以约 90%–95% 更低的成本达到甚至超越了前沿模型的分数，但统计优越性尚未确立。

    

    在四个从巴西葡萄牙语合同中提取结构化信息的系统中，Contrix 取得了最高的加权分数（90.19%）和最低的估计推理成本（0.20 美元）。三个前沿模型配置在相同工作量下获得了 89.13%–89.81% 的分数，成本为 1.88–4.29 美元。按所报告的 token 费率计算，Contrix 的成本低了 89.6%–95.4%。在严格字段准确率方面，Contrix 同样领先，达到 87.73%，而其他系统为 86.52%–87.12%。Contrix 合同基准测试评估 30 份合成合同（其中 20 份包含修订案）中每份合同的 44 个字段。Contrix 是一个使用开放权重模型的专用系统，在对相同回答的两次评分中均排名第一。在排除八次调优案例中涉及的六个模型系列后，其加权分数仍然最高。开发人员还对完整数据集上的变化进行了评估。配对的模型家族置信区间包含零，因此观察到的领先优势并不能证明统计上的优越性。该比较表明，一个专

    arXiv:2612.38005v1 Announce Type: new  Abstract: Contrix achieved the highest weighted score (90.19%) and the lowest estimated inference cost (USD 0.20) among four systems extracting structured information from Brazilian Portuguese contracts. The three frontier model configurations scored 89.13-89.81% at USD 1.88-4.29 for the same workload. At the reported token rates, Contrix cost 89.6-95.4% less. It also led on strict field accuracy, with 87.73% against 86.52-87.12%.   The Contrix Contract Benchmark evaluates 44 fields in each of 30 synthetic contracts, including 20 with amendments. Contrix, a specialized system using open-weight models, ranked first in both gradings of the same responses. Its weighted score remained highest after excluding the six families represented in eight tuning cases. Developers also evaluated changes on the full set. The paired family intervals include zero, so the observed lead does not establish statistical superiority. The comparison shows that a specializ
    
[^117]: 面向N-gram Transformer的上下文需求感知控制

    Context-Demand-Aware Control for N-gram Transformers

    [https://arxiv.org/abs/2612.37972](https://arxiv.org/abs/2612.37972)

    该论文提出上下文需求感知控制方法，将N-gram Transformer中的N-gram分支从单纯的输入特征重新用作词元级运行时控制信号，通过学习到的确定性分数动态调节注意力门控、嵌入召回、注意力跨度与局部性偏置，在仅增加约3.1%训练开销的情况下实现7.5%的困惑度提升。

    

    N-gram嵌入在注意力计算之前编码局部上下文，但仅将其用作输入特征未能发掘其引导后续计算的潜力。我们为N-gram Transformer引入了上下文需求感知控制，将N-gram分支重新用作词元级别的运行时控制信号。一个学习得到的确定性分数协调沿模型深度的注意力输出门控与嵌入召回，以及沿序列的注意力跨度和局部性偏置。一个共享的预测-反应式控制器利用逐层注意力统计来更新该分数。在1.3B参数规模下，完整模型在三个随机种子上将留出困惑度从13.79降至12.75，即以3.1%的训练时间开销获得了7.5%的提升，同时在公开的WikiText-103数据集上也降低了每字节比特数。在350M参数规模下，由学习到的常数驱动的四个执行器保留了68%的收益，读取每个词元的确定性分数额外贡献24%，其细化机制贡献剩余的8%。一个上下文移除探针将低确定性（后文截断）……

    arXiv:2612.37972v1 Announce Type: new  Abstract: N-gram embeddings encode local context before attention, but using them only as input features leaves their potential to guide later computation unexplored. We introduce context-demand-aware control for N-gram Transformers, repurposing the N-gram branch as a token-level runtime control signal. A learned certainty score coordinates attention-output gating and embedding recall along depth with attention span and locality bias along the sequence. A shared predictive-reactive controller updates this score using layerwise attention statistics. At 1.3B parameters, the full model reduces held-out perplexity from 13.79 to 12.75 across three seeds, a 7.5% improvement at 3.1% training-time overhead, and it also lowers bits per byte on public WikiText-103. At 350M, the four actuators driven by learned constants keep 68% of the gain, reading per-token certainty adds 24%, and its refinement the remaining 8%. A context-removal probe links low certaint
    
[^118]: 解析基准测试的评分器是一种测量仪器：OmniParseBench

    A Parsing Benchmark's Scorer Is a Measuring Instrument: OmniParseBench

    [https://arxiv.org/abs/2612.37952](https://arxiv.org/abs/2612.37952)

    论文指出现有文档解析基准的评分方式互相矛盾且含有错误，提出将评分器视为需明确规范和测试的测量仪器，并发布OmniParseBench（OPB v1.1），以57,697个不依赖任何模型的确定性通过/失败测试，在100种语言、4,532页文档上评估文本、表格和版面解析。

    

    公开的文档解析基准测试之间存在分歧：其中两个基准对一对解析器的排序平均只有58%的时候是一致的，并且它们对输出的评分方式各不相同。编辑距离可能对将正确的表格从HTML改写为Markdown所扣的分比对一个错误的价格更多，模型评判会随版本变化而改变，而参考答案中包含的错误与系统之间的差距一样大。我们将评分器视为一种测量仪器，其行为应当被明确规定并加以测试。OmniParseBench（OPB v1.1）使用57,697个通过/失败测试对解析器进行评分，涵盖100种语言的4,532页文档，横跨文本、表格和版面布局；每个测试在声明的匹配规则下检查一个断言，并记录其答案的来源。评分器不包含任何模型：渲染相似的内容被视为读取相同，且数字永远不会被编辑。在生成的输入和已发布测试的样本上检查的蜕变关系，覆盖了评分器必须忽略的改写和错误……

    arXiv:2612.37952v1 Announce Type: cross  Abstract: Public document-parsing benchmarks disagree: two of them order a pair of parsers the same way 58% of the time on average, and they differ in how they score outputs. Edit distance can charge more for rewriting a correct table from HTML to Markdown than for a wrong price, model judges change between versions, and reference answers contain errors as large as the gaps between systems. We treat the scorer as a measuring instrument whose behavior should be specified and tested. OmniParseBench (OPB v1.1) grades parsers with 57,697 pass/fail tests on 4,532 pages in 100 languages, across text, tables and layout; each test checks one claim under a declared matching rule and records where its answer came from. The scorer contains no model: content that renders alike reads alike, and numbers are never edited. Metamorphic relations, checked on generated inputs and on a sample of the released tests, cover rewrites the scorer must ignore and errors i
    
[^119]: 基于Mapper算法的检索增强生成文本分块：一种拓扑学文本分割方法

    Mapper-Based Chunking for Retrieval-Augmented Generation: A Topological Approach to Text Segmentation

    [https://arxiv.org/abs/2612.37936](https://arxiv.org/abs/2612.37936)

    本研究将拓扑数据分析中的Mapper算法应用于RAG的文本分块，但实验表明基于Mapper图的分块策略并未超越简单的固定大小分块基线，拓扑方法在此场景下未显示出优势。

    

    这项工作评估了拓扑数据分析（TDA）中的Mapper算法，作为一种针对缺乏显式结构的西班牙语文档进行检索增强生成（RAG）的文本分割策略。固定大小分块是LangChain等框架中的主流技术，但其对语义内容并不敏感。我们利用开源多语言模型multilingual-e5-large生成的句子嵌入构建Mapper图，并通过三种策略（M1、M2、M4）从中构建检索单元，在先将各方法于独立查询集上校准后，在包含1733个句子和320个测试查询的语料库上与固定大小分块和语义分块基线进行了比较。所有检索均在相同的token预算下进行对比。结果表明Mapper并未超越最佳的固定大小基线：M1在小预算下接近单句分块的表现，在大预算下则落后于三句分块，而沿Mapper图扩展检索也未能带来额外的信号增益。

    arXiv:2612.37936v1 Announce Type: cross  Abstract: This work evaluates the Mapper algorithm from Topological Data Analysis (TDA) as a text segmentation strategy for Retrieval-Augmented Generation (RAG) over Spanish-language documents that lack explicit structure. Fixed-size chunking, the predominant technique in frameworks such as LangChain, is agnostic to semantic content. We built retrieval units from the Mapper graph of sentence embeddings produced by the open-source multilingual-e5-large model, using three strategies ($M_1$, $M_2$, $M_4$), and compared them with fixed-size and semantic baselines on a corpus of 1733 sentences and 320 test queries, after calibrating every method on a separate set of queries. Retrieval was compared at equal token budgets. Mapper did not outperform the best fixed-size baseline: $M_1$ was close to one-sentence chunks under small budgets and fell behind three-sentence chunks under large ones, and expanding retrieval along the Mapper graph added no signal
    
[^120]: 通用AI助手能规划电动车公路旅行吗？——一项以充电感知规划器为基准、对ChatGPT、Claude和Gemini进行机械化评分的基准测试

    Can General-Purpose AI Assistants Plan an EV Road Trip? A mechanically scored benchmark of ChatGPT, Claude and Gemini against a charging-aware planner

    [https://arxiv.org/abs/2612.37917](https://arxiv.org/abs/2612.37917)

    本文构建了一个机械化评分的基准测试，评估ChatGPT、Claude和Gemini规划电动车公路旅行的能力，发现ChatGPT和Claude能产出基本可用的计划（25个答案中分别有21个和23个无关键性失败），而看似合理的错误计划可能导致驾驶员半路受困。

    

    arXiv:2612.37917v1 公告类型：cross 摘要：人们越来越多地要求通用AI助手规划电动车（EV）公路旅行，而在这类任务中，一个看似合理的计划可能会让驾驶员半路抛锚。我们要求ChatGPT、Claude和Gemini在其面向消费者的网络应用中（开启网页搜索功能），对五个不同的电动车公路旅行各规划五次（共75个答案、831个路段）：一次夏季驾驶、一次冬季横穿全国之旅、一次6000磅拖挂行程、一次冬季穿越落基山脉，以及一条充电桩稀少的路线。每个提示词都固定了相同的规则（起始电量为90%、到达时电量不得低于10%、每天最多驾驶10小时、不允许酒店充电）和统一的输出表格格式。所有答案仅由脚本进行机械化评分：每个充电桩都对照公开充电站数据核验其存在性与兼容性，每个路段的可行性通过两种方式检验（EPA续航规则和充电感知规划器的能耗模型），每个计划都与规划器给出的计划进行对比。ChatGPT和Claude产出了可用的计划：25个答案中分别有21个和23个没有关键性失败。它们所声称的到达电量……

    arXiv:2612.37917v1 Announce Type: cross  Abstract: General-purpose AI assistants are increasingly asked to plan electric-vehicle (EV) road trips, where a plausible-looking plan can strand a driver. We asked ChatGPT, Claude and Gemini, in their consumer web apps with web search on, to plan five EV road trips five times each (75 answers, 831 legs): a summer drive, a winter cross-country trip, a 6,000 lb tow, a winter crossing of the Rockies and a sparse-charger route. Every prompt fixed the same rules (start at 90%, never arrive below 10%, at most 10 hours a day, no hotel charging) and output table. Answers were scored by script only: each charger was checked against public station data and for compatibility, each leg's feasibility was checked two ways (an EPA-range rule and a charging-aware planner's energy model), and each plan was compared with the planner's. ChatGPT and Claude produced usable plans: 21 and 23 of 25 answers had no critical failure. Their stated arrival charges ran a m
    
[^121]: 扩散语言模型中的揭示策略

    Reveal Policies in Diffusion Language Models

    [https://arxiv.org/abs/2612.37904](https://arxiv.org/abs/2612.37904)

    该论文证明扩散语言模型的揭示策略是解码器规范的一部分——相同条件预测下不同因果策略会产生不同的最终答案分布——并刻画了可达答案分布多面体、给出了求解最优揭示策略的精确 Bellman 与占用测度规划以及信息价值结果。

    

    掩码扩散语言模型（DLM）通过反复预测被掩码的词元并选择下一个要揭示的位置来生成文本。我们证明，这一揭示策略是解码器规范的一部分：在相同的条件预测下，不同的因果策略会诱导出不同的最终答案分布。我们递归地刻画了这些可达答案分布所构成的多面体，证明了当条件预测不相容时，最终输出恰好依赖于策略，并针对硬性预算或期望模型评估预算下的终端答案效用，给出了精确的 Bellman 规划与占用测度规划。我们针对一个双字段构造证明了信息价值结果：在其中，超出当前各位置边缘分布之外的响应信息可以承载首次揭示决策效用范围的近一半。对于策略间的投票问题，一个精确的有限集成公式可根据各路径的答案分布计算出每种混合策略的准确率。

    arXiv:2612.37904v1 Announce Type: new  Abstract: Masked diffusion language models (DLMs) generate text by repeatedly predicting masked tokens and choosing which position to reveal next. We show that this reveal policy is part of the decoder specification. With the same conditional predictions, different causal policies induce different distributions over final answers. We characterize the polytope of these reachable answer laws recursively, show that completed outputs depend on the policy exactly when the conditionals are incompatible, and give exact Bellman and occupancy-measure programs for terminal-answer utility under hard or expected model-evaluation budgets. We prove a value-of-information result for a two-field construction. In it, response information beyond current per-position marginals can carry nearly half the utility range of the first reveal decision. For voting over policies, an exact finite-ensemble formula gives each mix's accuracy from its per-path answer laws. On tra
    
[^122]: 高效的断言判定不只需要一个好的检测器：对预算受限的智能体验证的测量审计

    Efficient Assertion Judgment Needs More than a Good Detector: A Measurement Audit of Budget-Constrained Agentic Verification

    [https://arxiv.org/abs/2612.37895](https://arxiv.org/abs/2612.37895)

    该研究通过四项审计发现，预算受限的智能体断言验证效果取决于目标标签、选择预算、执行接口和前缀缓存等因素，所有无证据选择器都无法超越简单的长度基线，只有感知证据的MiniCheck能够持续胜出。

    

    将LLM智能体的声明与固定证据进行核对验证，通常采用句子选择器搭配更强验证器的方案。我们探究的是：何时更高的选择分数才能真正降低总体验证损失。通过四项互补的审计，我们表明答案取决于目标标签、选择预算、执行接口以及前缀缓存。切换目标标签会在相同分数上完全颠倒选择器的排名。在426份编程智能体报告的4,745句散文子集上，全局选择使mmBERT以16个已知错误的优势胜出；我们的分配-排名-覆盖（ARC）分解将32.72个真阳性归因于标注覆盖率，但同时被较低的条件精度抵消了16.72。在每份报告的预算限制下（k=3），15个无证据选择器无一能胜过简单的长度基线，而只有感知证据的MiniCheck在343个完全标注的来源上持续做到这一点。在343个来源上，MiniCheck在相同的条件（原文在此处截断）

    arXiv:2612.37895v1 Announce Type: cross  Abstract: Verifying LLM-agent claims against fixed evidence typically pairs a sentence selector with a stronger verifier. We ask when a higher selection score actually lowers total verification loss. Across four complementary audits, we show that the answer depends on target labels, selection budgets, execution interface, and prefix caching. Switching the target label reverses selector rankings on identical scores. On the 4,745-sentence prose subset of 426 coding-agent reports, global selection favors mmBERT by 16 known errors; our allocation, ranking, and coverage (ARC) decomposition attributes 32.72 true positives to annotation coverage, offset by 16.72 from lower conditional precision. Under per-report budgets ($k=3$), none of 15 evidence-free selectors beats a length baseline, while only evidence-aware MiniCheck consistently does so on 343 fully annotated sources. On 343 sources, MiniCheck selected 19 more errors than length under the same t
    
[^123]: HausaPref：基于母语者偏好数据集迈向豪萨语大语言模型对齐

    HausaPref: Toward LLM Alignment in Hausa with a Native-Speaker Preference Dataset

    [https://arxiv.org/abs/2612.37883](https://arxiv.org/abs/2612.37883)

    本文提出了HausaPref——首个面向豪萨语的大语言模型对齐偏好数据集，由豪萨语母语者对模型在不同温度下生成的回答进行偏好标注与校准，填补了非洲语言人类偏好数据的空白。

    

    大语言模型（LLM）的对齐依赖于人类偏好数据，然而非洲语言几乎不存在此类数据。我们提出了HausaPref，一个面向豪萨语的试点偏好数据集：包含八个类别的400个日常提示词，每个提示词配有由豪萨语适配的开放模型（N-ATLaS）在温度0.5和0.8下生成的两个回答。六位豪萨语母语者以随机顺序对每一对回答进行评判。第一轮评判一致性较低（Fleiss' κ=0.055）。在与明确的平局规则进行校准会议后，对192个没有多数意见的项目进行了重新评分（在我们统计的五位评分者中κ=0.121；独立性检查显示一对标注者给出了几乎相同的答案，因此只统计其中一位），一位资深母语者对仍然缺乏多数意见的43个项目进行了评分。每个项目都有标签并记录其来源：255个项目偏好较低温度的回答，133个偏好较高温度的回答，12个为平局。标注者偏好较低的……（原文摘要在此处截断）

    arXiv:2612.37883v1 Announce Type: new  Abstract: Alignment of large language models (LLMs) depends on human preference data, yet almost none exists for African languages. We present HausaPref, a pilot preference dataset for Hausa: 400 everyday prompts in eight categories, each with two responses generated by a Hausa-adapted open model (N-ATLaS) at temperatures 0.5 and 0.8. Six native Hausa speakers judged every pair in randomised order. Agreement was low in round 1 (Fleiss' $\kappa=0.055$). After a calibration session with an explicit tie rule, the 192 items without a majority were re-rated ($\kappa=0.121$ for the five raters we counted; an independence check showed one pair of annotators gave near-identical answers, so only one was counted), and a senior speaker rated the 43 items that still lacked a majority. Every item has a label with its source recorded: 255 prefer the lower-temperature response, 133 the higher-temperature response, and 12 are ties. Annotators preferred the lower-
    
[^124]: 重新思考人工智能中的抽象

    Rethinking Abstraction in AI

    [https://arxiv.org/abs/2612.37879](https://arxiv.org/abs/2612.37879)

    该论文指出抽象仍是人工智能可靠赋能用户的核心挑战，提出应将抽象的四个隐含维度——层级、目的、歧义性与交互——明确纳入建模与评估，并把抽象理解为情境中表征重组的过程。

    

    随着人工智能系统，尤其是基础模型，成为具有社会影响力的智能体，理解它们的能力与缺陷变得日益重要。当今的统计式人工智能所学习的模式往往无法泛化到新情境中，这促使人们重新关注抽象。我们认为，对于旨在可靠赋能用户的人工智能而言，抽象仍然是一个关键挑战，而要取得进展就必须批判性地审视抽象究竟意味着什么。具体而言，当前人工智能所隐含处理的四个方面应当成为建模与评估的明确对象：抽象运作的层级、在这些层级之间进行选择的目的、使多种可能解释保持开放的歧义性，以及借以修正抽象的交互过程。我们将抽象视为一种表征重组的过程，其中各个层级在具体情境中被构建和调用。其目的涵盖从泛化到问题求解等多个方面……

    arXiv:2612.37879v1 Announce Type: new  Abstract: As AI systems, especially foundation models, become societally impactful agents, understanding their abilities and shortcomings becomes increasingly important. Today's statistical AI often learns patterns that fail to generalize to novel contexts, prompting renewed interest in abstraction. We argue that abstraction remains a key challenge for AI meant to empower users reliably, and that progress requires critically examining what abstraction entails. Specifically, four aspects that current AI leaves implicit should become explicit objects of modeling and evaluation: the levels at which abstraction operates, the purpose that selects among them, the ambiguity that keeps alternative interpretations open, and the interaction through which abstractions are revised. We view abstraction as a process of representational reorganization in which levels are constructed and invoked in context. Its purposes range from generalization and problem solvi
    
[^125]: 面向证据支撑型科学问答的数据生成

    Generating Data for Evidence-Grounded Scientific Question Answering

    [https://arxiv.org/abs/2612.37856](https://arxiv.org/abs/2612.37856)

    该论文提出了一个自动生成证据支撑型科学问答数据的流水线，并利用其构建的数据集微调出欧洲葡萄牙语模型 AMALIA，显著提升了模型答案的格式正确性和证据支撑度。

    

    当可用证据不完整或不足时，大型语言模型可能生成看似合理但缺乏依据的科学答案。我们提出了一种面向证据支撑型科学问答的数据生成流水线。该流水线生成科学问题、检索支持性段落、为问题分配问题层面的可支撑性标签，并采样结构化的推理轨迹和答案，随后通过基于一致性的筛选进行过滤。将该流水线应用于欧洲葡萄牙语科学语料库，共生成了覆盖多个科学领域的 17,921 个实例。我们使用所得数据集对 AMALIA（一个 90 亿参数的欧洲葡萄牙语语言模型）进行微调，并在包含 300 个问题的保留测试集上进行评估。与基础模型相比，微调后的版本显著提升了格式正确性（从 0.220 提升至 0.997）、证据支撑度（从 0.028 提升至 0.767）以及局限性识别能力（从 0.347 提升至 0.473）。然而，推……（摘要在此处截断）

    arXiv:2612.37856v1 Announce Type: cross  Abstract: Large Language Models may generate plausible yet unsupported scientific answers when the available evidence is incomplete or insufficient. We introduce a data generation pipeline for evidence-grounded scientific QA. The pipeline generates scientific questions, retrieves supporting passages, assigns question-level groundability for questions, and samples structured reasoning traces and answers which are subsequently filtered through consistency-based selection. Applied to a European Portuguese (pt-PT) scientific corpus, the pipeline produced 17,921 instances spanning various scientific fields. We use the resulting dataset to fine-tune AMALIA, a 9B-parameter pt-PT language model, and evaluate it on a held-out set of 300 questions. Compared with the base model, the fine-tuned version substantially improves format correctness from 0.220 to 0.997, evidence support from 0.028 to 0.767, and limit recognition from 0.347 to 0.473. However, reas
    
[^126]: 面向巴西监管文件的多模态检索增强生成：多跳、表格与图像问题案例研究

    Multimodal Retrieval-Augmented Generation for Brazilian Regulatory Documents: A Case Study with Multi-Hop, Table and Image Questions

    [https://arxiv.org/abs/2612.37853](https://arxiv.org/abs/2612.37853)

    本文提出一种面向巴西联邦机构监管文件的多模态RAG流程，通过类型化分块、稠密-稀疏混合检索和可选知识图谱来处理文本、表格与图像，并构建了含200个问题的巴西葡萄牙语基准测试集用于评估。

    

    检索增强生成（RAG）是回答公众法规相关问题的聊天机器人的一种自然方法。然而，规范性文件集合构成了一个特别具有挑战性的领域，因为它们通常将连续文本与表格和图形相结合，且答案往往依赖于分布在多个文件中的法规之间的关系。本文研究了针对巴西某联邦机构监管文件的RAG技术。我们提出了一个处理流程，结合了带有上下文描述的类型化分块、适合规范性文件标识符的稠密与稀疏混合检索，以及一个将实体缩写与全称相统一的可选知识图谱。为了评估所提出的流程，我们开发了一种根据不同用户画像生成问题的方法，并构建了一个包含200个巴西葡萄牙语问题的基准测试集，其中包括多跳和多意图问题，以及依赖于（原文摘要在此处截断）的问题。

    arXiv:2612.37853v1 Announce Type: cross  Abstract: Retrieval-augmented generation (RAG) is a natural approach for chatbots that answer questions about public regulations. Normative collections, however, constitute a particularly challenging domain because they usually combine running text with tables and figures, and their answers often depend on relations among acts spread across several documents. This paper investigates RAG for the regulatory documents of a Brazilian federal agency. We propose a pipeline that combines typed chunks with contextual descriptions, hybrid dense and sparse retrieval suited to the identifiers of normative acts, and an optional knowledge graph in which acronyms and full names of entities are unified. To evaluate the proposed pipeline, we developed a methodology to generate questions according to different user profiles and built a benchmark of 200 questions in Brazilian Portuguese, including multi-hop and multi-intent questions and questions that depend on 
    
[^127]: 评估开放权重大语言模型对印度语系语言的语言指令遵循能力

    Evaluating Language Instruction Adherence in Open-Weight LLMs for Indic Languages

    [https://arxiv.org/abs/2612.37846](https://arxiv.org/abs/2612.37846)

    本研究提出语言指令遵循评分（LIAS），评估了五个开放权重大语言模型在六种印度语系语言中的语言指令遵循能力与语言质量，发现Gemma模型的遵循能力整体优于Llama模型。

    

    多语言文本生成既需要完成任务本身，也需要遵守所要求的响应语言。我们评估了五个开放权重大语言模型在六种印度语系语言、四个领域和六种提示配置下的语言指令遵循能力与语言质量。这些配置在任务提示的语言、响应语言指令的位置和语言上有所变化。语言指令遵循评分（LIAS）综合了二元判断，这些判断共同要求目标语言一致性、恰当的文字系统、语法有效性、流畅性、可读性以及合适的词汇。任务准确性不包含在此评估范围之内。评估结果显示，不同模型和不同提示条件之间存在显著差异。Gemma模型的语言指令遵循能力高于被评估的Llama模型，而Llama模型在配合内嵌语言指令的英文提示时表现出更大的改进。

    arXiv:2612.37846v1 Announce Type: new  Abstract: Multilingual text generation requires both task fulfillment and compliance with the requested response language. We evaluate language instruction adherence and linguistic quality in five open-weight large language models across six Indic languages, four domains, and six prompting configurations. The configurations vary the language of the task prompt and the placement and language of the response-language instruction. The Language Instruction Adherence Score (LIAS) summarizes binary judgments that jointly require target-language consistency, appropriate script, grammatical validity, fluency, readability, and suitable vocabulary. Task accuracy is excluded from this evaluation. The evaluation reveals substantial variation across models and prompting conditions. Gemma models obtain higher language instruction adherence than the evaluated Llama models, while Llama shows a larger improvement between an English prompt with an inline language r
    
[^128]: 决策助手

    Decision Assistants

    [https://arxiv.org/abs/2612.37771](https://arxiv.org/abs/2612.37771)

    该论文训练语言模型以自然语言预测任意行动的后果，并提出“读者结果奖励”方法，通过读者模型基于长文本预测回答可验证的预测问题，将评估锚定于真实世界结果，为决策辅助创建了可扩展的监督信号。

    

    随着AI智能体使执行速度越来越快，我们正日益受限于自身做出决策的能力。超级智能应该帮助我们做出更好的决策。我们朝着这一愿景迈出了一步：训练语言模型以自由格式的自然语言预测任何行动的后果，用户随后便可以根据自己的偏好决定采取何种行动。我们从网络中精选了个人、公共和科学领域的决策实例，因为对于在现实世界中做出的决策，我们最终能够知晓其结果。我们向模型提出关于行动后果的开放式问题，这使得预测呈长文本形式，且无法进行形式化验证。我们通过测量“读者结果”来解决这一挑战：由一个读者模型利用长文本预测来回答相关的、可验证的预测问题。这将评估锚定在真实世界的结果之上，从而创造出可扩展的监督信号。借助读者结果奖励，我们……

    arXiv:2612.37771v1 Announce Type: new  Abstract: As execution gets faster with AI agents, we are increasingly bottlenecked by our ability to decide what to do. Superintelligence should help us make better decisions. We take a step towards this vision by training language models to predict the consequences of any action in free-form natural language. Users can then decide which action to take based on their preferences. We curate personal, public, and scientific decision instances from the web, as for decisions taken in the real-world, we can eventually know their outcomes. We ask models open-ended questions about the consequences of actions, which makes the predictions long-form, and not formally verifiable. We solve this challenge by measuring reader outcomes: a reader model uses the long-form prediction to answer relevant verifiable forecasting questions. This grounds the evaluation in real-world outcomes, creating a scalable supervision signal. Using Reader Outcome Rewards (ROR), we
    
[^129]: LOGOS v1.5：在统一基础模型中融合科学语言与自然语言

    LOGOS v1.5: Integrating Scientific and Natural Languages in a Unified Foundation Model

    [https://arxiv.org/abs/2612.37338](https://arxiv.org/abs/2612.37338)

    LOGOS v1.5在统一基础模型中深度融合科学语言与自然语言，并新增DNA和RNA模态，实现了从遗传信息、生物大分子到化学反应和晶体材料的跨学科统一生成与建模。

    

    在LOGOS v1中，我们提出了一种基于统一科学语法的自回归科学建模范式，在共享离散空间中实现了跨领域生成，向通用科学基础模型迈出了开创性的一步。延续这一范式，我们提出了LOGOS v1.5，将纯科学语言生成扩展为一个深度融合科学语言与自然语言的统一科学基础模型，同时在上游引入DNA和RNA模态，从而覆盖从遗传信息传递、生物大分子相互作用到化学反应和晶体材料的跨学科谱系。围绕跨语言整合与原生单语言建模两大主线，LOGOS v1.5通过结构化耦合和系统性实证研究建立了统一的训练策略，推动科学语言超越静态表示载体，成为一种显式的推理……

    arXiv:2612.37338v1 Announce Type: new  Abstract: In LOGOS v1, we introduced an autoregressive scientific modeling paradigm based on a unified scientific grammar, achieving cross-domain generation within a shared discrete space and taking a pioneering step toward general-purpose scientific foundation models. Continuing this paradigm, we present LOGOS v1.5, extending purely scientific-language generation into a unified scientific foundation model that deeply integrates scientific and natural languages, while incorporating DNA and RNA modalities upstream to span an interdisciplinary spectrum from genetic information transfer and biomacromolecular interactions to chemical reactions and crystalline materials. Organized around cross-language integration and native single-language modeling, LOGOS v1.5 establishes a unified training strategy through structured coupling and systematic empirical studies, advancing scientific language beyond a static representation carrier into an explicit reason
    
[^130]: 为什么更不确定的语言模型反而生成更多样化程度更低的输出？

    Why Can More Uncertain Language Models Generate Less Diverse Outputs?

    [https://arxiv.org/abs/2612.36575](https://arxiv.org/abs/2612.36575)

    提高模型不确定性（token熵）并不保证生成更多样化的输出，因为局部随机性不等于全局多样性——当有效记忆受限时长程相关性减弱，导致跨响应的词频方差反而降低。

    

    在同策略强化学习（on-policy RL）中，提高token熵是鼓励探索的常用方法，但它并不能保证产生更多样化的rollout。原因在于局部随机性并不等于全局多样性：当有效记忆受限时，下一个token的预测变得更加不确定（即token熵更高），但长程相关性却会减弱。缺乏跨token的一致性，局部的词汇波动会在整个序列中被平均掉，使得不同响应之间的词频趋于相似。在一个双源伯努利混合模型中，我们证明了即使每个token的过量交叉熵趋近于零，响应级别的词频方差也可能消失。在Pythia-160M和Pythia-410M上的实验证实了这一效应：将上下文限制为16个token会提高共享前缀上的平均下一token熵，却降低了自由生成的rollout之间虚词频率的方差——其中较弱的跨段协方差分别解释了76%和70%的下降幅度。

    arXiv:2612.36575v1 Announce Type: cross  Abstract: Increasing token entropy is a common way to encourage exploration in on-policy RL, yet it does not guarantee more diverse rollouts. The reason is that local randomness is not global diversity: when effective memory is limited, next-token prediction becomes more uncertain (higher token entropy), but long-range correlations weaken. Without cross-token consistency, local lexical fluctuations average out over a sequence, making word frequencies more similar across responses. In a two-source Bernoulli mixture, we prove that response-level word-frequency variance can vanish even as excess cross-entropy per token approaches zero. Experiments on Pythia-160M and Pythia-410M confirm this effect: limiting context to 16 tokens raises mean next-token entropy on shared prefixes, yet reduces function-word frequency variance across free-generated rollouts -- with weaker cross-segment covariance accounting for 76% and 70% of the respective declines.
    
[^131]: 多样化与翻译：面向低资源语言的合成数据生成研究

    Diversify and Translate: On Synthetic Data Generation for Low-Resource Languages

    [https://arxiv.org/abs/2612.35812](https://arxiv.org/abs/2612.35812)

    本文提出将基于多样性的实例选择与基于翻译的跨语言迁移相结合的多语言合成数据生成新策略，将教师大模型驱动的合成数据微调方法有效拓展至低资源语言及词元级与序列级等多种任务和学生模型。

    

    多语言大语言模型已将有用的语言技术扩展到数百种语言，但其效果在很大程度上仍取决于特定语言和特定任务训练数据的可获得性。为解决训练数据的不均衡，近期一系列研究利用前沿多语言大模型（“教师”模型）作为合成数据的生成器，用于对小模型（“学生”模型）进行特定语言和特定任务的微调。然而，现有研究仍局限于高资源目标语言和序列级任务。在本工作中，我们填补了这些空白并进一步拓展：我们提出了新的多语言合成数据生成策略，将（i）基于多样性的实例选择与（ii）基于翻译的跨语言迁移相结合。我们在覆盖广泛的测试套件上验证了这些策略的有效性，该套件包括（a）序列分类和词元分类两类任务，（b）自回归和双向学生模型等多种设置（摘要至此处不完整）。

    arXiv:2612.35812v1 Announce Type: new  Abstract: Multilingual LLMs have expanded the reach of useful language technology to hundreds of languages but their effectiveness remains largely defined by the availability of language- and task-specific training data. Addressing training data disparities, a body of recent work utilizes frontier multilingual LLMs (\textit{teachers}) as generators of synthetic data for language- and task-specific fine-tuning of smaller models (\textit{students}). However, existing investigations remain limited to high-resource target languages and sequence-level tasks. In this work, we fill these gaps and more: we introduce novel strategies for multilingual synthetic data generation, combining (i) diversity-based instance selection with (ii) translation-based cross-lingual transfer. We demonstrate the effectiveness of these strategies on a broad test suite covering (a) both sequence- and token-classification, (b) autoregressive and bidirectional student models, a
    
[^132]: StrideKV：通过周期性复用已检索的KV缓存加速批量长上下文解码

    StrideKV: Accelerating Batched Long-Context Decoding via Periodic Reuse of Retrieved KV Cache

    [https://arxiv.org/abs/2612.35527](https://arxiv.org/abs/2612.35527)

    StrideKV通过周期性复用已检索的KV缓存来加速批量长上下文解码，解决了大批量不同请求下逐请求修正导致批量级修正率激增、以及推测性召回无法与计算重叠而暴露在关键路径上的两大瓶颈。

    

    查询感知的KV缓存检索通过将完整的KV缓存保留在CPU内存中，并为每个查询维护一个较小的GPU常驻工作集，从而实现长上下文推理，但反复的选择与加载可能主导解码时间——在60K上下文时最高可达关键路径的77.1%。我们研究了在同步批量解码中需要多频繁地执行检索。自适应复用方法会复用已有工作集，仅当查询发生显著变化时才触发修正，但在处理大批量不同请求时面临两个瓶颈：（1）未对齐的逐请求修正会使批量级修正率随批大小急剧放大（在基于ShadowKV的自适应移植中，批大小从B=1增至B=32时，15K上下文的修正率从13.98%升至83.50%；在FreeKV中，60K上下文的修正率从15.87%升至88.97%）；（2）在FreeKV中，推测性召回与计算的重叠从71.50%（B=1）骤降至3.60%（B=32），导致96.40%的召回暴露在关键路径上。与此同时，相邻查询所选择的token在很大程度上相互重叠……

    arXiv:2612.35527v1 Announce Type: cross  Abstract: Query-aware KV cache retrieval enables long-context inference by keeping the full KV cache in CPU memory and maintaining a small GPU-resident working set per query, yet repeated selection and loading can dominate decoding time--up to 77.1% of the critical path at 60K context. We study how often retrieval is needed in synchronous batched decoding. Adaptive reuse reuses a working set and triggers a correction only when the query shifts substantially, but faces two bottlenecks in large batches of distinct requests: (1) unaligned per-request corrections amplify batch-level correction rates sharply with batch size (13.98% to 83.50% from B=1 to B=32 at 15K in a ShadowKV-based adaptive port, and 15.87% to 88.97% at 60K in FreeKV); and (2) in FreeKV, speculative recall overlap with computation collapses from 71.50% (B=1) to 3.60% (B=32), exposing 96.40% of recall on the critical path. Meanwhile, adjacent queries select largely overlapping toke
    
[^133]: Intellect-4（智识-4）

    Intellect-4

    [https://arxiv.org/abs/2612.35428](https://arxiv.org/abs/2612.35428)

    INTELLECT-4 是一个开源的 284B 参数混合专家模型，通过覆盖数据生成、监督微调与异步强化学习的统一技术栈后训练而成，原生以递归语言模型方式运行，并在 14 个智能体基准测试中超越了 DeepSeek-V4-Flash-0731。

    

    开源权重模型在长时间运行的智能体任务中的表现，取决于对后训练数据、环境、智能体框架与强化学习（RL）基础设施的协同设计。我们提出 INTELLECT-4，一个 284B 参数的混合专家模型，它基于 DeepSeek-V4-Flash-Base 在单一统一技术栈上进行后训练，该栈涵盖数据生成、监督微调、异步强化学习（1,130 步，在 456 块 B200 GPU 上运行 9.5 天）以及评估。我们在 Hugging Face 上开源了模型权重及核心栈：prime-rl、verifiers 和 prime-agent。我们在 prime-agent 中训练 INTELLECT-4，因此它原生地作为递归语言模型（RLM）运行：在持久化内核中编写 Python 代码、从代码中调用工具、压缩超出上下文窗口的上下文，并将子任务委托给子智能体。在涵盖编程、知识工作和前沿环境的 14 个智能体基准测试中，INTELLECT-4 的表现超越了 DeepSeek-V4-Flash-0731（后训练……〔摘要在此处截断〕）。

    arXiv:2612.35428v1 Announce Type: cross  Abstract: How well open-weight models handle long-running agentic work depends on co-designing post-training data, environments, agent harnesses, and reinforcement learning (RL) infrastructure. We present INTELLECT-4, a 284B-parameter Mixture-of-Experts model post-trained from DeepSeek-V4-Flash-Base on a single unified stack spanning data generation, supervised fine-tuning, asynchronous RL (1,130 steps, 9.5 days on 456 B200 GPUs), and evaluation. We open-source the model weights on Hugging Face alongside the core stack: prime-rl, verifiers, and prime-agent. We train INTELLECT-4 in prime-agent, so it operates natively as a recursive language model (RLM): writing Python in a persistent kernel, calling tools from code, compacting context beyond the context window, and delegating subtasks to sub-agents. Across 14 agentic benchmarks covering coding, knowledge work, and frontier environments, INTELLECT-4 outperforms DeepSeek-V4-Flash-0731 (post-traine
    
[^134]: 确认已知事实可能让语言模型在其他问题上失去正确答案

    Confirming a Known Fact Can Cost Language Models Correct Answers Elsewhere

    [https://arxiv.org/abs/2612.34841](https://arxiv.org/abs/2612.34841)

    研究发现语言模型在仅有一次提问机会时常常用它去确认已知事实，反而导致在其他问题上损失正确答案，而借助自评可独立回答的问题清单来规划提问，能平均每个测试项多答对约 0.30 个问题。

    

    当一个语言模型仅有一次提问机会，需要分配给四个两步问题时，它往往会把这次机会花在确认自己已经知道的事情上。我们给 Gemma、Qwen 和 GLM 各 32 个测试项，并对每种可能的单事实回复以及不回复之后的全部四个答案进行评分。当回复确认了已知的第一条事实且提示中提供了第二条时，Gemma 和 Qwen 总能正确回答对应的问题。然而，与完全不回复相比，它们每个测试项平均分别少答对 0.281 和 0.234 个问题。在一项受控的后续实验中，在因在其他问题上失去正确答案的 37 个案例中，Gemma 有 35 次选择了弃答，而 Qwen 在 44 个案例中有 25 次给出了错误答案。我们还向模型展示了一份它们自认为无需帮助即可回答的问题清单。在被要求最大化总答对数时，Gemma 和 Qwen 在借助清单选择提问时，每个测试项平均比没有清单时多答对约 0.30 个问题。原始提示与回复都未涉及的那两个问题……

    arXiv:2612.34841v1 Announce Type: cross  Abstract: When a language model has one query to spend across four two-step questions, it often asks to confirm what it already knows. We gave Gemma, Qwen and GLM 32 items each, scoring all four answers after every possible single-fact reply and with no reply. When the reply confirmed a known first fact and the prompt supplied the second, Gemma and Qwen always answered the corresponding question correctly. Yet they averaged 0.281 and 0.234 fewer correct answers per item than with no reply. In a controlled follow-up, Gemma abstained in 35 of 37 cases where it lost a correct answer on another question, whereas Qwen gave a wrong answer in 25 of 44. We also showed models a list of questions they judged answerable unaided. Asked to maximize the total number correct, Gemma and Qwen each averaged about 0.30 more correct answers per item when choosing a query with the list than without it. The two questions addressed by neither the original nor the repl
    
[^135]: 仿射概念场：激活引导的统一框架

    Affine Concept Fields: A Unified Framework for Activation Steering

    [https://arxiv.org/abs/2612.33654](https://arxiv.org/abs/2612.33654)

    该论文提出“仿射概念场”这一统一理论框架，将概念变化建模为围绕极点或极轴组织的仿射向量场，从而统一解释了圆、螺旋等非线性概念流形的成因，为激活引导方法提供了更通用的理论基础。

    

    激活引导一直被认为是在推理阶段控制语言模型的一种有前景的方法，通常通过添加一个恒定向量来实现。然而，恒定平移甚至可能产生相反的效果，将激活推离目标。表示学习研究为此提供了一种解释：许多概念位于非线性流形上，例如圆、螺旋和圆锥。这催生了一些非线性引导方法，但它们通常假设特定的几何结构或拟合局部曲线，缺乏一个能够扩大适用范围的概念变化的通用模型。我们提出了一个基于概念组合性与线性可读性的统一理论框架：概念变化遵循围绕极点或极轴组织的仿射向量场。由此，所观察到的流形表现为该向量场在不同谱和漂移条件下流的轨迹。在该框架中，线性表示假设对应于极点……

    arXiv:2612.33654v1 Announce Type: new  Abstract: Activation steering has been considered a promising way to control language models at inference time, typically by adding a constant vector. However, constant translation can even have the opposite effect, pushing activations away from the target. Representation studies offer one explanation, showing that many concepts lie on nonlinear manifolds such as circles, helices, and cones. This spurs nonlinear steering methods, yet they typically assume a specific geometry or fit local curves, and lack a general model of concept change that would broaden their applicability. We propose a unified theoretical framework based on the composition and linear readability of concepts: concept change follows an affine vector field organized around a pole or polar axis. As a result, observed manifolds emerge as trajectories of its flow under different spectra and drifts. In this framework, the linear representation hypothesis is the limit where the pole r
    
[^136]: 跨语言模型架构的变量绑定共享因果接口

    A Shared Causal Interface for Variable Binding Across Language Model Architectures

    [https://arxiv.org/abs/2612.32943](https://arxiv.org/abs/2612.32943)

    该研究发现独立训练的不同架构语言模型在变量绑定这一动态工作记忆机制上收敛于共享的因果接口，通过角色对比Procrustes对齐映射，一个模型的角色绑定编辑可以直接替代另一个模型的反事实干预，且跨架构、跨规模和零样本均可泛化。

    

    独立训练的语言模型在静态事实知识方面具有兼容的几何结构，但动态工作记忆（将实体绑定到可变的上下文角色）依赖于低秩表示，其底层电路在不同架构之间各不相同。我们探究独立模型在更新上下文状态时是否仍然收敛于一个共享的因果接口。使用角色对比Procrustes对齐（Φ_bind）——一种针对同一实体在不同角色间残差差异拟合的闭式缩放正交映射——我们检验映射后的供体编辑能否替代受体的原生反事实干预。在五个7B-12B模型族和1.7B-30.5B规模（跨越2.5倍残差宽度）的实验中，Φ_bind在四项核心绑定任务中达到与受体原生编辑相当的效果（53-77%的翻转率），追踪的是逻辑角色而非表面顺序，并能零样本泛化到用未见过的第四个角色更新已见过的角色。

    arXiv:2612.32943v1 Announce Type: cross  Abstract: Independently trained language models share compatible geometry for static factual knowledge, yet dynamic working memory (binding entities to mutable contextual roles) relies on low-rank representations whose underlying circuits vary across architectures. We ask whether independent models still converge on a shared causal interface for updating contextual state. Using role-contrast Procrustes alignment ($\Phi_{\mathrm{bind}}$), a closed-form scaled-orthogonal map fitted to residual differences for the same entity across roles, we test whether a mapped donor edit substitutes for a recipient's native counterfactual intervention. Across five 7B-12B families and 1.7B-30.5B scales spanning 2.5x residual width, $\Phi_{\mathrm{bind}}$ matches recipient-native edits across four core binding tasks (53-77% flip rates), tracks logical roles over surface order, and generalizes zero-shot to updating a seen role with an unseen fourth role. This bind
    
[^137]: R$^2$-Transfer：基于证据的言语反思用于跨城市少样本预测

    R$^2$-Transfer: Evidence-Grounded Verbal Reflection for Cross-City Few-Shot Forecasting

    [https://arxiv.org/abs/2612.30525](https://arxiv.org/abs/2612.30525)

    本文提出R$^2$-Transfer框架，通过知识库检索、显式推理轨迹、条件性言语记忆以及有界检查与回滚机制，解决跨城市少样本预测中的归因模糊和编辑适用性不确定问题，在三个基准的18项评估中有15项超越现有最先进方法。

    

    跨城市少样本预测旨在将时空知识迁移到数据稀缺的城市，然而在目标城市反馈有限的情况下进行适配时，面临归因模糊和编辑适用性不确定的难题。本文提出了R$^2$-Transfer，一个基于证据的言语反思框架，能够从跨城市错误中可靠地学习。具体而言，为解决归因模糊问题，R$^2$-Transfer从知识库中检索对齐条目，并生成带有显式推理轨迹的预测，将针对性更新建立在可验证的证据之上。为解决适用性不确定的问题，R$^2$-Transfer将特定情境的经验教训存储为条件性言语记忆，针对反复出现的偏差优化提示词，并通过有界检查和回滚机制过滤不稳定的编辑。在三个跨城市基准上的评估显示，R$^2$-Transfer在18项少样本评估中的15项上超越了最先进的基线方法。进一步的分析证实了推理的必要性。

    arXiv:2612.30525v1 Announce Type: new  Abstract: Cross-city few-shot forecasting transfers spatio-temporal knowledge to data-scarce cities, yet adaptation under limited target-city feedback faces attribution ambiguity and uncertain edit applicability. In this paper, we propose R$^2$-Transfer, an evidence-grounded verbal reflection framework that learns reliably from cross-city errors. Specifically, to resolve attribution ambiguity, R$^2$-Transfer retrieves aligned entries from a knowledge base and generates forecasts with explicit reasoning traces, grounding targeted updates in verifiable evidence. To address uncertain applicability, R$^2$-Transfer stores context-specific lessons as conditional verbal memories, refines prompts for recurring biases, and filters unstable edits via bounded checks and rollback. Evaluated on three cross-city benchmarks, R$^2$-Transfer outperforms state-of-the-art baselines on 15 of 18 few-shot evaluations. Further analyses confirm the necessity of reasoning
    
[^138]: DiffAR：块内自回归解码实现高效扩散语言模型

    DiffAR: Intra-Block Autoregressive Decoding for Efficient Diffusion Language Models

    [https://arxiv.org/abs/2612.30417](https://arxiv.org/abs/2612.30417)

    DiffAR在自回归架构内将扩散建模与序列生成角色分离——双向编码器并行编码掩码块、因果解码器在双流目标下逐token解码——使1B模型在匹配GPT-1B性能的同时解码速度提升1.97倍，且逐token刷新编码器可进一步超越GPT-1B。

    

    掩码扩散语言模型能够跨位置并行生成，但在相同训练计算量下仍落后于自回归（AR）模型，并且当每步同时生成多个token时性能会下降。这两种代价都源于已知的性质：掩码扩散训练将AR损失在所有解码顺序上取平均，而并行生成至少会产生与其条件多元互信息相当的误差。我们提出DiffAR，在AR架构内部将这两种角色分离：一个双向编码器并行表示每个被掩码的块，一个因果解码器在双流目标下按顺序生成token，该目标将去噪与精确的下一token监督配对。在1B规模下，DiffAR在六个任务的平均成绩上与GPT-1B相当，同时在块刷新模式下解码速度提升1.97倍；而在相同权重下逐token刷新编码器则超越了GPT-1B。在相同训练token数下扩展至16B规模，这种token刷新的优势在预训练和中期训练阶段均得以延续。

    arXiv:2612.30417v1 Announce Type: cross  Abstract: Masked diffusion language models parallelize generation across positions, yet they trail autoregressive (AR) models at equal training compute and degrade when each step emits multiple tokens. Both costs stem from known properties: masked-diffusion training averages the AR loss over all decoding orders, and parallel emission errs by at least its conditional multi-information. We introduce DiffAR to separate these two roles within an AR architecture. A bidirectional encoder represents each masked block in parallel, and a causal decoder emits tokens sequentially under a dual-stream objective pairing denoising with exact next-token supervision. At 1B, DiffAR matches GPT-1B on a six-task average while decoding 1.97x faster under block refresh, and refreshing the encoder per token on the same weights outperforms GPT-1B. Scaling to 16B at equal training tokens transfers this token-refresh lead across pretraining and midtraining, while midtrai
    
[^139]: 多智能体电子病历工作流中的策略放置与证据访问

    Policy Placement and Evidence Access in Multi-Agent EHR Workflows

    [https://arxiv.org/abs/2612.17996](https://arxiv.org/abs/2612.17996)

    研究发现多智能体电子病历系统中没有任何智能体会主动检索先前的用药医嘱，而只要让写入者或验证者访问患者的用药历史，就能以极低成本完全防止重复医嘱并确保有效医嘱的下达。

    

    多智能体电子健康记录（EHR）系统通常将病历阅读、下达医嘱和审核工作分配给不同的智能体，因此执行写入策略的智能体可能缺乏所需的证据。我们使用MedAgentBench，在60个重复用药任务、60个重复HbA1c任务和150个基准写入任务上，评估了采用Claude Haiku 5.5的多智能体流水线。我们改变了哪些智能体接收策略，以及传递给写入者和验证者的信息内容。在所有165次下达了重复用药医嘱的被追踪运行中，没有任何智能体检索到先前的医嘱。当写入者或验证者任何一方接收到患者的用药医嘱历史时，Haiku流水线阻止了所有重复医嘱并成功下达了所有有效医嘱。模型API成本为每任务0.0013至0.0021美元。而缺少医嘱列表的验证者会触发额外的搜索，这些搜索往往无法在行动限制内完成，导致每次运行约30个有效医嘱中有12个未能下达，并推高了模型API成本。

    arXiv:2612.17996v1 Announce Type: new  Abstract: Multi-agent electronic health record (EHR) systems often split chart reading, ordering, and review among agents, so the agent applying a write policy may lack the evidence needed. Using MedAgentBench, we evaluate a multi-agent pipeline with Claude Haiku 5.5 on 60 duplicate-medication tasks, 60 duplicate-HbA1c tasks, and 150 benchmark write tasks. We vary which agents receive the policy and what information is passed to the writer and verifier. In all 165 traced runs that placed a duplicate medication order, no agent retrieved the prior order. When either the writer or the verifier received the patient's medication order history, the Haiku pipeline stopped all duplicates and placed all valid orders. Model API cost was $0.0013-0.0021 per task. A verifier without the order list triggered additional searches that often failed to complete within the action limit, leaving about 12 out of 30 valid orders unplaced per run and raising model API c
    
[^140]: FragBART：基于SAFE的片段掩码去噪分子生成方法

    FragBART: fragment-masked denoising for molecular generation with SAFE

    [https://arxiv.org/abs/2612.17958](https://arxiv.org/abs/2612.17958)

    FragBART是首个基于SAFE字符串、以整个化学片段为掩码单元进行去噪预训练的编码器-解码器分子生成模型，相比仅解码器模型能显著减少训练分子的复现并显著提高生成分子的新颖性。

    

    用于分子生成的化学语言模型在很大程度上依赖于原子级别的字符串表示，而具备片段感知能力的模型则相对有限。在此，我们提出了FragBART，据我们所知，这是首个在序列片段嵌入字符串上进行预训练的编码器-解码器分子生成器，其以整个化学片段作为去噪目标的掩码单元。通过对涵盖25种损坏设置的75个模型的实验，我们表明无条件生成的效果关键取决于训练期间是否让模型接触到完全掩码的编码器输入：若缺乏这种暴露，原始的Fréchet ChemNet距离（FCD）会恶化15至84倍。在共享的评估协议下，与在相同数据上训练的SAFE仅解码器模型相比，FragBART再现的训练分子数量减少了61%，并多产生了21%的真正新颖分子，而经过多重比较校正后，原始FCD未检测到显著差异。（摘要在此处被截断）

    arXiv:2612.17958v1 Announce Type: cross  Abstract: Chemical language models for molecular generation have largely relied on atom-level string representations, while fragment-aware models remain comparatively limited. Here we introduce FragBART, to our knowledge the first encoder-decoder molecular generator pretrained on Sequential Attachment-based Fragment Embedding (SAFE) strings using whole chemical fragments as the masking unit of a denoising objective. Across 75 models spanning 25 corruption settings, we show that unconditional generation depends critically on exposing the model to fully masked encoder inputs during training: without this exposure, raw Frechet ChemNet Distance (FCD) is 15- to 84-fold worse. Under a shared evaluation protocol, FragBART reproduces 61% fewer training molecules and yields 21% more genuinely novel molecules than a SAFE decoder-only model trained on identical data, with no detectable difference in raw FCD after correction for multiple comparisons. Howeve
    
[^141]: 如何训练一个基于前沿大语言模型的语音识别模型

    How to Train a Frontier LLM-based ASR Model

    [https://arxiv.org/abs/2612.15931](https://arxiv.org/abs/2612.15931)

    该论文端到端构建并训练了一个基于大语言模型的前沿ASR系统（声学编码器CTC预训练、适配器与解码器SFT、GRPO强化学习后训练），并通过系统性消融实验公开了各阶段中哪些架构与训练决策真正驱动了最先进的词错误率表现。

    

    公共自动语音识别（ASR）排行榜目前被将声学编码器连接到预训练大语言模型（LLM）的系统所主导。这些模型的训练阶段与大语言模型类似：预训练、监督微调（SFT）和强化学习（RL）。然而，最先进（SoTA）ASR模型的进展几乎完全通过技术报告来记录，这些报告省略了许多训练和消融实验的细节，使得哪些决策真正驱动前沿性能仍不清楚。为了填补文献中的这一空白，我们端到端地构建了这样一个系统：声学编码器的CTC预训练、适配器与语言模型解码器的SFT，以及使用GRPO对解码器进行强化学习后训练。在每个阶段，我们对该设计空间进行消融实验和扫描，报告哪些架构和训练选择会改善或恶化词错误率。所得到的模型在英语ASR任务上，于1-bi（摘要在此处截断，推测为十亿参数量级）的竞争系统中达到了SoTA性能。

    arXiv:2612.15931v1 Announce Type: new  Abstract: Public Automatic Speech Recognition (ASR) leaderboards are dominated by systems that attach an acoustic encoder to a pre-trained large language model (LLM). These models' training stages mirror those of LLMs: pre-training, supervised fine-tuning (SFT), and reinforcement learning (RL). Yet progress in state-of-the-art (SoTA) ASR models is almost exclusively documented through technical reports that omit many training and ablation details, leaving it unclear which decisions drive frontier performance. To address this gap in the literature, we build one such system end to end: CTC pre-training of the acoustic encoder, SFT of an adapter and language model decoder, and RL post-training of the decoder with GRPO. At each stage, we ablate and sweep the design space, reporting which architecture and training choices improve or degrade word error rate. The resulting model achieves SoTA performance on English ASR among competing systems in the 1-bi
    
[^142]: 原生视觉语言模型到底有多“原生”？

    How Native Are Native Vision-Language Models?

    [https://arxiv.org/abs/2612.15118](https://arxiv.org/abs/2612.15118)

    该论文通过用完全相同的权重、参数和数据构建原生与基于编码器两种VLM进行受控对比，揭示出原生VLM性能落后的根本原因在于深度分配竞争——视觉编码与文本读取图像各自都需要充足的层数，共享深度导致两项任务相互掣肘。

    

    原生视觉语言模型将图像块直接输入语言模型，而不使用单独的视觉编码器，但其性能仍然落后于基于编码器的视觉语言模型。现有的改进努力大多旨在让语言模型成为更好的编码器。我们提出疑问：当两种模型由相同的权重和数据构建时，这一差距是否依然存在。在公开的原生VLM中，文本主要在模型的中间层读取图像，即使在更早阶段就编码图像的模型中也是如此。由于公开模型在数据和规模上也存在差异，我们用相同的已学习层、参数和数据分别构建了一个原生VLM和一个基于编码器的VLM。结果表明，基于编码器的VLM仍然表现更好，而改变文本对图像的注意力方式也无法缩小这一差距。相反，我们的结果指向了模型深度的问题：当视觉编码跨越大部分层时，它会与文本读取图像争夺相同的深度资源，因为每项任务自身都需要足够的深度。在基于编码器的模型中缩短任何一项任务……（摘要原文在此处截断）

    arXiv:2612.15118v1 Announce Type: cross  Abstract: Native vision-language models (VLMs) feed image patches directly into a language model instead of using a separate vision encoder, but they still trail encoder-based VLMs. Efforts to close this gap mostly aim to make the language model a better encoder. We ask whether the gap remains when the two are built from the same weights and data. In public native VLMs, text reads the image mainly in the middle layers, even in models that encode the image much earlier. Because these models also differ in data and scale, we build a native and an encoder-based VLM from the same learned layers, parameters and data. The encoder-based VLM still performs better, and changing how text attends to the image does not close the gap. Instead, our results point to depth. When visual encoding spans most of the layers, it competes with reading for the same depth, because each job needs substantial depth of its own. Cutting either job short in the encoder-based
    
[^143]: QS-Graph：面向大规模工具检索的查询样本增强与图超链接扩展方法

    QS-Graph: Query-Shot Augmentation and Graph Hyperlink Expansion for Large-Scale Tool Retrieval

    [https://arxiv.org/abs/2612.04768](https://arxiv.org/abs/2612.04768)

    QS-Graph是一个无需训练的大规模工具检索框架，通过查询样本增强保留工具的多样化请求意图，并通过图超链接扩展利用工具间的层级与协作关系，有效解决了查询与工具文档语义不匹配及忽略工具结构依赖的两大问题。

    

    基于大语言模型（LLM）的智能体越来越依赖外部工具来解决复杂任务，这使得从大规模工具库中准确检索工具变得至关重要。然而，现有的检索方法面临两个关键局限：用户查询与工具文档之间的语义不匹配，以及未能利用工具之间的结构依赖关系。我们提出了QS-Graph，一个无需训练的框架，可以同时解决这两个局限。查询样本增强将示例查询自适应地分组为以文档为锚点的意图原型，保留了请求某个工具的多种不同表达方式。图超链接扩展将这些原型聚合为工具级表示，在层级关系和协作关系上进行传播，并将产生的结构残差注入到每个原型中。两种增强操作都在索引阶段完成，因此在线检索只需一次查询编码、向量搜索和轻量级融合。

    arXiv:2612.04768v1 Announce Type: new  Abstract: Large language model (LLM)-based agents increasingly rely on external tools to solve complex tasks, making accurate tool retrieval from large-scale repositories essential. Existing retrieval methods, however, face two key limitations: the semantic mismatch between user queries and tool documents, and the failure to exploit structural dependencies among tools. We introduce QS-Graph, a training-free framework that addresses both limitations. Query-Shot Augmentation adaptively groups example queries into document-anchored intent prototypes, preserving diverse ways in which a tool may be requested. Graph Hyperlink Expansion aggregates these prototypes into a tool-level representation, propagates it over hierarchical and collaborative relations, and injects the resulting structural residual into each prototype. Both enrichment operations are performed at index time, so online retrieval requires only one query encoding, vector search, and ligh
    
[^144]: VALIGN：一个从语料库到行为的多语言大语言模型价值回应预测框架

    VALIGN: A Corpus-to-Behavior Framework for Predicting Multilingual LLM Value Responses

    [https://arxiv.org/abs/2612.03227](https://arxiv.org/abs/2612.03227)

    VALIGN框架通过全语料库分析估计问题条件下的语料库立场，首次证明了预训练语料库的立场分布能有效预测多语言大语言模型的价值回应，其预测力超越问题文本与共识先验，且随模型规模增强。

    

    价值基准测量模型输出，但很少将其与预训练证据联系起来。我们提出了VALIGN框架，通过全语料库词汇计数、水库采样、立场判断和多语言汇总来估计以问题为条件的语料库立场。将六个BLOOM检查点与ROOTS语料库配对，我们证明所测量的语料库立场能够超越问题文本本身预测模型回应分布，将交叉拟合的R²从0.389提升至0.619；同时超越了从三个大语言模型中引出的共识先验，在两者基础上额外增加ΔR²=0.079。汇总的语料库-回应相关性也随模型规模从0.602上升至0.688。在Pythia-410M上的受控干预实验产生了2.378的对数几率匹配双重差分值，反向平衡器如预测般发生翻转。人类评估、跨提供商审计和问题改写审计均保持了这一关联。然而，交叉语料库的预测效果几乎与匹配语料库相当，且两个语料库本身已存在较高的一致性。

    arXiv:2612.03227v1 Announce Type: cross  Abstract: Value benchmarks measure outputs but rarely connect them to pretraining evidence. We introduce VALIGN, a framework that estimates question-conditioned corpus stance through full-corpus lexical counting, reservoir sampling, stance judgment, and multilingual pooling. Pairing six BLOOM checkpoints with ROOTS, we show that measured corpus stance predicts model response distributions beyond question text, raising cross-fitted $R^2$ from 0.389 to 0.619, and beyond a consensus prior elicited from three LLMs, adding $\Delta R^2=0.079$ over both. The pooled corpus-response correlation also rises from 0.602 to 0.688 with scale. A controlled Pythia-410M intervention yields a 2.378 log-odds matched difference-in-differences, and reverse balancers flip as predicted. Human, cross-provider, and question-rewrite audits preserve the association. Crossed corpora, however, predict nearly as well as matched corpora, and the two corpora already agree at 0.
    
[^145]: Skill Lift 到底衡量的是什么？对 SkillsBench 的源代码级审计与噪声感知重分析

    What Does Skill Lift Actually Measure? A Source-Code-Level Audit and Noise-Aware Reanalysis of SkillsBench

    [https://arxiv.org/abs/2611.33943](https://arxiv.org/abs/2611.33943)

    该论文对 SkillsBench 进行源代码级审计并对 7,554 次公开试验做噪声感知重分析，发现部分“技能提升”分数实际上源于评分器依赖和操作性定义缺口等测量缺陷，并将总体平均提升修正为 18.7 pp。

    

    智能体技能是编程智能体按需加载的指令、参考资料和脚本所组成的目录。根据 SkillsBench 的报告，尽管人工策划的技能平均可将通过率提高约 16.6 个百分点（pp），但它们实际上在某些任务上反而降低了成绩。后续研究已开始依据上述每任务收益来门控或剔除技能。我们在源代码层面对该基准进行了审计，并分析了 7,554 次公开试验，形成 1,421 个配对的“（配置，任务）”单元格。源代码审计发现了两例经对照验证的评分器依赖问题和一个操作性定义缺口；这三个任务上的平均提升为 74.6 pp，而完整任务集的总体平均提升为 18.7 pp。审计还发现四个任务包含占位符技能目录，且某个执行框架在大多数运行中额外注入了 48 个内置技能。没有任务层面的降低……（摘要在此处截断）

    arXiv:2611.33943v1 Announce Type: new  Abstract: Agent skills are directories of instructions, reference materials, and scripts loaded on demand by coding agents. According to SkillsBench, although human-curated skills can raise the passing rate by about 16.6 percentage points (pp) on average, they have actually reduced the results for some tasks. Later research has started to gate or eliminate skills according to the above per-task gains. We have audited the above benchmark at the source-code level and analysed 7,554 public trials to form 1,421 paired "(configuration, task) cells". Source-code audit identified two controlled-verified cases of grader dependence and one operational definition gap; the average lift on these three tasks was 74.6 pp, and the overall average lift for the full set was 18.7 pp. The audit also found that four tasks contained placeholder skill directories, and a certain execution harness additionally added 48 built-in skills in most runs. No task-level reductio
    
[^146]: RouteVerify：面向混合专家模型逐步验证的路由干预研究

    RouteVerify: Routing Interventions for Step-Level Verification in Mixture-of-Experts Models

    [https://arxiv.org/abs/2611.25780](https://arxiv.org/abs/2611.25780)

    该论文提出 RouteVerify 受控干预框架，通过在混合专家模型的九个检查点上替换路由器 logits、MoE 输出和残差状态等内部激活，系统检验路由状态与逐步验证判断之间的因果关系。

    

    混合专家模型中的路由状态能够区分正确与错误的推理步骤。如果改变路由也会改变模型的逐步验证判断，人们很容易得出结论：该判断遵循路由所编码的信息。我们通过 RouteVerify 对这一推断进行检验，这是一项受控干预研究，它将一个求解轨迹中被选定的内部激活替换为另一个轨迹中的激活，同时保持被评估的输入不变。在九个 MoE 检查点上，我们比较了三种干预接口：路由器 logits、MoE 输出以及 MoE 之后的残差状态。我们改变了激活被替换的层和词元位置，并测量验证边际（verification margin）的变化，该边际量化了模型对 INCORRECT 相对于 CORRECT 的偏好。我们还使用来自正确步骤与错误步骤的激活来评估相同的输入，以检验由此产生的判断是否取决于源步骤的正确性。

    arXiv:2611.25780v1 Announce Type: cross  Abstract: Routing states in mixture-of-experts (MoE) models can distinguish correct from erroneous reasoning steps. If changing routing also changes a model's step-level verification judgment, it is tempting to conclude that the judgment follows what routing encodes. We test this inference with RouteVerify, a controlled intervention study that replaces selected internal activations from one solution trace with activations from another, while keeping the evaluated input unchanged. Across nine MoE checkpoints, we compare three intervention interfaces: router logits, MoE outputs, and post-MoE residual states. We vary the layers and token positions at which activations are replaced. We measure changes in a verification margin that quantifies the model's preference for INCORRECT over CORRECT. We also evaluate the same input with activations from correct versus erroneous steps to test whether the resulting judgment depends on the source step's correct
    
[^147]: 相同论文，不同裁决：追踪大语言模型同行评审中的版本漂移

    Same Papers, Different Verdicts: Tracing Version Drift in LLM Peer Review

    [https://arxiv.org/abs/2611.20608](https://arxiv.org/abs/2611.20608)

    该研究通过在ICLR 2027投稿评审期间对二十个前沿大语言模型进行的预注册审计发现，模型版本更新会导致同一论文的评审结论剧烈漂移——接收判定比例下降高达52至79个百分点且无任何论文评分上升，表明大语言模型评审结果并非对论文的稳定度量。

    

    各学术会议和基准测试将大语言模型的评审分数视为对论文质量的度量，而模型提供商却在数月内不断更换其模型。我们在ICLR 2027投稿论文处于评审期间，对来自OpenAI、Google和Anthropic的二十个前沿模型进行了审计，所有测试均在评审决策公布前预先注册。在Claude Opus和Gemini的早期版本与后续版本之间，被判定为接收的论文比例在183篇和60篇随机抽取的投稿上分别下降了52和53个百分点，在另外六组配对比较中下降了43至79个百分点，且没有任何论文的判定结果上升。即使在提示词中明确声明30%的录取率，两个Opus版本之间仍存在79个百分点的差距。当将去除分数的评审意见在版本之间交换时，仅靠后期版本的评审意见就使Opus的接收比例降低35个百分点，Gemini降低51个百分点；对于Opus，在第三方评分器下降幅为35个百分点，在保留每条技术要点并重写后降幅为24个百分点……

    arXiv:2611.20608v1 Announce Type: cross  Abstract: Venues and benchmarks read LLM review scores as measurements of a paper, while providers replace their models within months. We audit twenty frontier models from OpenAI, Google and Anthropic on ICLR 2027 submissions while they were under review, with tests registered before the decisions. Between an earlier and a later version of Claude Opus and of Gemini, the share of papers placed on the accept side falls by 52 and 53 percentage points on 183 and 60 randomly drawn submissions, and by 43 to 79 points in six further paired comparisons, with no paper moving up in any of them. Stating a 30% acceptance rate in the prompt leaves a gap of 79 points between the two Opus versions. When score-stripped critiques are swapped between versions, the later critiques alone lower the accept share by 35 points for Opus and 51 for Gemini; for Opus the drop is 35 points under a third-party scorer and 24 after a rewrite that keeps each technical point and
    
[^148]: 分阶段语义蒸馏：在分阶段LLM智能体的低算力非LLM代理中保留自由形式语义

    Staged Semantic Distillation: Preserving Free-Form Semantics in a Low-Compute Non-LLM Surrogate of a Staged LLM Agent

    [https://arxiv.org/abs/2611.19299](https://arxiv.org/abs/2611.19299)

    该论文提出“分阶段语义蒸馏”方法，仅凭一条记录轨迹即可训练出1320万参数的非LLM学生代理，在单块8-GB GPU上1658秒完成训练、每次决策仅需0.14毫秒，同时以余弦相似度0.943的精度保留分阶段LLM智能体的自由形式语义。

    

    分阶段LLM智能体使市场与社交模拟器更加真实，但一次由200个智能体、十个指数组成的市场模拟器运行102天需要发出203,100次语言模型调用，且仅返回一种实现结果。传统的低算力蒸馏会丢失其自由形式的中间状态。我们提出分阶段语义蒸馏——一种低算力方法，可在由单条记录轨迹训练的非LLM学生模型中保留非结构化语义。冻结编码器将每个教师输出映射为1024维向量；学生模型接收带类型、带阶段标签且具有阶段特定可见性的向量，接受联合监督，并通过调度的自历史进行训练。一条TwinMarket轨迹即可训练出1320万参数的确定性学生模型，在单块8-GB GPU上1658秒内完成训练，运行时无需任何教师或解码器调用、无需文本生成（每次决策0.14毫秒）。其分析结果与教师保持高度接近（余弦相似度0.943），且在智能体之间交换语义输入会改变64.7%的决策……

    arXiv:2611.19299v1 Announce Type: new  Abstract: Staged LLM agents make market and social simulators realistic, but one 102-day run of a 200-agent, ten-index market simulator issues 203,100 language-model calls and returns one realization. Conventional low-compute distillation drops their free-form intermediate state. We present staged semantic distillation, a low-compute method that preserves non-structured semantics in a non-LLM student trained from one recorded trace. A frozen encoder maps each teacher output to a 1024-d vector; the student sees typed stage-tagged vectors with stage-specific visibility, is jointly supervised, and trains with scheduled self-history. One TwinMarket trace yields a 13.2M-parameter deterministic student that trains in 1,658 seconds on one 8-GB GPU and runs with zero teacher or decoder calls and no text generation (0.14 ms per decision). Its analysis stays close to the teacher (cosine 0.943), and swapping semantic inputs between agents moves 64.7% of deci
    
[^149]: 计数事件，而非看见事件：诊断与修复视频大语言模型中的读取失败

    Counting Events, Not Seeing Them: Diagnosing and Repairing the Readout Failure in Video LLMs

    [https://arxiv.org/abs/2611.09949](https://arxiv.org/abs/2611.09949)

    该论文发现视频大语言模型物体计数失败的根源并非缺少物体恒常性，而是计数信号已存在于内部表征中却未被正确读取，并通过片段定位监督与离散事件符号辅助通道两种修复方法，将同一物体事件计数准确率从46.7%大幅提升至65.0%。

    

    视频大语言模型在计算物体穿过屏幕的次数时表现明显失败，这一失败被归因于缺失物体恒常性。利用基于构造的合成测试平台和经过验证的标签，我们表明这种归因是不完整的：计数信号其实存在，但未被读取——线性探针能够以93%的准确率解码每个时间窗口内的物体存在，而全局计数解码则退化为对持续时间的混淆。同期研究在重复计数任务中报告了相同的表征-输出分离现象；我们则证明，在“离场-重现”事件计数任务中，这种失败是可以修复的：两种针对读取过程的修复方法（片段定位监督和离散事件符号辅助通道）在随机水平为33%的基准上，将同一物体计数准确率从46.7%提升至65.0%（oracle上限为66.7%），并在7B至30B规模的多个系统中均有效。迁移到独立的工厂场景毫无损失，而一项测量审计则暴露出五个曾掩盖问题边界的数据完整性缺陷。一项真实视频审计（REA

    arXiv:2611.09949v2 Announce Type: replace-cross  Abstract: Video LLMs fail conspicuously at counting how many times an object crosses the screen, a failure attributed to missing object permanence. Using construction-grounded synthetic testbeds with validated labels, we show this attribution is incomplete: the count signal is present but unread - linear probes decode per-window presence at 93% while global count decoding collapses to a duration confound. Concurrent work reports the same representation-output dissociation for repetition counting; we show that in exit-and-reappear event counting it is repairable: two readout-directed repairs (episode-localization supervision and a discrete event-symbol side channel) raise same-object counting from 46.7% to 65.0% (oracle 66.7%) on a chance-33% benchmark across 7B-30B systems. Transfer to an independent factory costs nothing, and a measurement audit exposes five data-integrity failures that had obscured the boundary. A real-video audit (REA
    
[^150]: 跟随梯度：追溯安全退化至训练数据

    Follow the Gradient: Tracing Safety Degradation Back to Training Data

    [https://arxiv.org/abs/2610.37481](https://arxiv.org/abs/2610.37481)

    本文提出SimpleLoRIF，一种可扩展的梯度嵌入方法，能够识别其梯度与不安全行为对齐的微调样本，从而追溯并过滤导致大语言模型安全退化的训练数据。

    

    在指令数据上微调大语言模型（LLMs）可能会悄然削弱其安全性，即使没有任何训练样本看起来有害。由于这种降低安全性的数据看起来是良性的，标准的内容过滤器难以捕捉到它。我们通过开发SimpleLoRIF来解决这一问题，这是一种可扩展的梯度嵌入方法，能够识别其梯度与不安全行为对齐的微调样本。通过简化低秩归因方法并将反向传播限制在最后四个Transformer块，SimpleLoRIF可以嵌入百万量级样本的数据集，将梯度归因从小规模分析工具提升为适用于完整后训练数据集的实用过滤器。我们首先在涌现性失调现象上验证了该方法，发现梯度可以将不安全代码训练数据与微调后出现的广泛有害行为联系起来，在失调模型的梯度空间中AUC高达0.865。

    arXiv:2610.37481v1 Announce Type: cross  Abstract: Fine-tuning Large Language Models (LLMs) on instruction data can quietly erode their safety, even when no training example looks harmful. Because this safety-degrading data looks benign, standard content filters struggle to catch it. We tackle this problem by developing SimpleLoRIF, a scalable gradient embedding method that identifies fine-tuning examples whose gradients align with unsafe behavior. By simplifying a low-rank attribution method and restricting backpropagation to the final four transformer blocks, SimpleLoRIF can embed datasets on the order of a million examples, boosting gradient attribution from a small-scale analysis tool into a practical filter for full post-training datasets. We first validate it on emergent misalignment, where we find that gradients can connect insecure-code training data to the broadly harmful behaviors that appear after fine-tuning, with AUC as high as 0.865 in the gradient space of misaligned mod
    
[^151]: 多层Transformer的定量泛化界：少数长字符串可以胜过大量短字符串

    Quantitative Generalization Bounds for Multi-Layer Transformers: A Few Long Strings can Beat Many Short Ones

    [https://arxiv.org/abs/2610.35715](https://arxiv.org/abs/2610.35715)

    本文首次对固定精度多层Transformer的分布内统计泛化与长度泛化进行了联合的定量理论分析，并揭示出一个反直觉的结论：用少数长字符串训练可以胜过用大量短字符串训练。

    

    基于Transformer的语言模型展现出惊人的能力，能够泛化到比训练中所见更长、更难的问题实例。然而，对这一现象的理论理解仍然滞后。与大多数机器学习模型不同，Transformer的泛化能力本质上需要从两个维度进行考察。一方面，必须研究分布内统计泛化，即模型将从训练样本学到的函数拓展到来自同一分布的新样本的能力；另一方面，鉴于语言数据的序列特性，还必须考虑长度泛化，即在给定长度输入上训练的模型能否外推到更长的输入。这两个概念以往大多被分开研究，它们之间如何相互作用仍是一个悬而未决的问题。在这项工作中，我们对固定精度的Transformer给出了两个维度的联合分析。我们给出了一般……

    arXiv:2610.35715v1 Announce Type: cross  Abstract: Transformer-based language models exhibit an astonishing capacity to generalize to longer and more difficult problem instances than those seen in training. However, theoretical understanding of this phenomenon still lags behind. Unlike most machine learning models, the generalisation abilities of transformers inherently require considering two axes. On one hand, one must examine in-distribution statistical generalisation, which concerns the ability of a model to broaden a function from training samples to novel samples of the same distribution. On the other hand, given the sequential nature of language data, one must also consider length generalisation, which reflects whether a model trained on inputs of a given length can extrapolate to longer ones.These two notions have mostly been studied separately, leaving open how they interact. In this work, we give a joint treatment of both axes for fixed-precision transformers. We give general
    
[^152]: 语言模型理解伊博文化吗？超越多选题

    Do Language Models Understand Igbo Culture? Beyond Multiple Choice

    [https://arxiv.org/abs/2610.35168](https://arxiv.org/abs/2610.35168)

    本文提出了基于伊博本土文化构建并由母语者验证的CAB-Igbo基准测试，通过多选题与人类评估相结合的方式，揭示了语言模型的流畅性与文化知识之间存在严重脱节，且多数模型在英文中就已缺失认知忠实度和表征丰富度。

    

    语言模型对任何社区的价值取决于模型是否真正理解它所意图服务人群的文化。我们以伊博语为案例进行研究。现有的基准测试考察的是翻译过来的西方思想，缺乏深度。为解决这一问题，我们提出了CAB-Igbo，这是一个基于本土文化来源构建、并由母语使用者在六个领域进行验证的基准测试。我们在不同条件下评估了多种模型，并纳入了地区性人格设定。性能通过多选题准确率和人类评估进行衡量，评估维度包括认知忠实度、表征丰富度、语言质量和语用能力。结果揭示了语言流畅性与文化知识之间存在显著的脱节。通过统计检验，我们发现对于大多数模型而言，认知忠实度和表征丰富度的严重缺失在英文中就已经存在，并且在切换到伊博语时并未显著恶化。

    arXiv:2610.35168v1 Announce Type: new  Abstract: The value of language models for any community depends on whether a model actually understands the culture of the people it intends to serve. We use the Igbo language as a case study. Existing benchmarks test translated Western ideas, lacking depth. To address this, we introduce CAB-Igbo, a benchmark developed from indigenous cultural sources and verified by native speakers across six domains. We evaluated diverse models under varying conditions, incorporating regional personas. Performance was assessed using multiple-choice accuracy and human evaluations across Epistemic Fidelity, Representational Richness, Linguistic Quality, and Pragmatic Proficiency. Results reveal a stark dissociation between language fluency and cultural knowledge. Through statistical testing, we show that for most models, the severe lack of Epistemic Fidelity and Representational Richness is already present in English and does not significantly worsen when switchi
    
[^153]: 通过长-短对比剪枝提升剪枝后推理模型的思维链可压缩性

    Improving the Chain-of-Thought Compressibility of Pruned Reasoning Models via Long--Short Contrastive Pruning

    [https://arxiv.org/abs/2610.34336](https://arxiv.org/abs/2610.34336)

    提出对比集合差分方法，通过对比同一问题的长、短正确解识别并优先剪枝冗余推理神经元，并将偏好对扩展到剪枝模型总是或从不解决的问题，从而提升剪枝推理模型的思维链可压缩性。

    

    大型推理模型的服务成本高昂，一方面是因为模型规模庞大，另一方面是因为它们会生成冗长的思维链（CoT）。权重剪枝和思维链压缩分别针对这两种成本，但二者会相互干扰：剪枝会导致模型在仍能解决的问题上产生冗余推理，在不再能解决的问题上产生不完整的推理，并且在更难的问题上，会降低模型对后续长度偏好优化的可压缩性。我们将这一现象追溯到双方各自存在的盲点：剪枝标准无法区分必要推理与冗余推理，而基于偏好的思维链压缩在剪枝模型总是解决或从不解决的问题上收不到任何训练信号。我们提出对比集合差分方法，通过对比同一问题的长、短正确解上神经元的激活情况，识别出富含冗余推理的神经元并优先对其进行剪枝，同时我们将偏好对扩展到剪枝模型总是或从不解决的问题上（摘要原文在此处截断）。

    arXiv:2610.34336v1 Announce Type: cross  Abstract: Large reasoning models are costly to serve because they are large and because they generate long chains of thought (CoT). Weight pruning and CoT compression address these two costs separately, but they interfere in that pruning adds redundant reasoning on problems the model still solves and incomplete reasoning on those it no longer solves, and on harder problems makes the model less compressible by subsequent length-preference optimization. We trace this to a blind spot on each side: pruning criteria do not distinguish necessary from redundant reasoning, and preference-based CoT compression receives no training signal on problems a pruned model always or never solves. We propose Contrastive Set-Difference (CSD), which identifies neurons enriched in redundant reasoning by contrasting their activations on long and short correct solutions of the same problem and prunes them preferentially, and we extend preference pairs to the problems a
    
[^154]: EnvLunch：环境作为学习交互的免费午餐

    EnvLunch: The Environment as a Free Lunch for Learning to Interact

    [https://arxiv.org/abs/2610.33817](https://arxiv.org/abs/2610.33817)

    EnvLunch 提出了一种无需人工标注的预热方法，通过让智能体仅凭最终观察结果恢复功能等效的动作轨迹，将可执行环境自身的信号免费转化为训练资源，使模型在下游智能体强化学习中超越基线 9 个百分点以上。

    

    对于智能体式数据分析而言，语言模型智能体通常需要大量标注任务来学习如何与可执行环境（即数据库）进行有效交互。虽然高质量的标注任务需要大量的人工投入，但可执行环境本身已经提供了丰富的交互结构和可验证的结果。从这个意义上说，环境本身提供了一份免费午餐——一组无需人工标注的可验证任务。我们提出了 EnvLunch，这是一个预热阶段，它将这种环境信号转化为智能体训练，而无需人工编写或模型生成的任务描述，可应用于下游的智能体强化学习之前。EnvLunch 采样有效的动作轨迹，执行这些轨迹以获得最终观察结果，然后训练智能体在仅给定最终观察结果的情况下恢复出功能等效的轨迹。这种无标签的预热方法使模型的性能超越基线 9 个百分点以上。

    arXiv:2610.33817v1 Announce Type: new  Abstract: For agentic data analysis, language-model agents often require a large number of annotated tasks to learn how to interact effectively with executable environments (i.e., databases). While high-quality annotated tasks require heavy manual effort, an executable environment already provides rich interaction structure and verifiable outcomes. In this sense, the environment itself offers a free lunch, an additional set of verifiable tasks that require no human annotation. We propose EnvLunch, a warm-up stage that turns this environmental signal into agent training without human-written or model-generated task descriptions, before downstream agentic reinforcement learning. EnvLunch samples valid action trajectories, executes them to obtain final observations, and trains an agent to recover a functionally equivalent trajectory given only its final observation. This label-free warm-up enables the model to outperform the baseline by over 9 points
    
[^155]: Cola2：具有连续语义压缩与平衡离散生成的协同自适应分层语言建模

    Cola2: Co-Adaptive Hierarchical Language Modeling with Continuous Semantic Compression and Balanced Discrete Generation

    [https://arxiv.org/abs/2610.31305](https://arxiv.org/abs/2610.31305)

    Cola2 提出了一种协同自适应的分层语言建模框架，通过动态语义分段和无辅助损失的负反馈来控制连续语义压缩率，并结合块因果掩码扩散解码器与无分类器引导，实现语义重建与自主生成之间的平衡。

    

    分层语言生成将连续语义建模与离散文本实现分离开来，但其有效性取决于潜在空间压缩了什么内容，以及离散生成器如何利用这些内容。我们提出 Cola2，这是一个联合研究连续语义压缩、重建与生成之间的平衡以及连续-离散协同适应的框架。Cola2 动态地将文本分割为语义片段，通过无辅助损失的负反馈机制控制压缩率，并结合重建与生成两种监督信号来学习紧凑且具有预测性的潜在表示。块因果掩码扩散解码器在干净、带噪以及缺失的潜在条件下进行训练，同时无分类器引导调节语义重建与自主生成之间的平衡。词元预测梯度通过潜在表示更新编码器，而流匹配先验学习则被解耦……

    arXiv:2610.31305v1 Announce Type: new  Abstract: Hierarchical language generation separates continuous semantic modeling from discrete text realization, but its effectiveness depends on what the latent space compresses and how the discrete generator uses it. We propose Cola2, a framework that jointly studies continuous semantic compression, the balance between reconstruction and generation, and continuous-discrete co-adaptation. Cola2 dynamically segments text into semantic spans, controls the compression rate through auxiliary-loss-free negative feedback, and combines reconstruction and generation supervision to learn compact, predictive latent representations. A block-causal masked diffusion decoder is trained with clean, noisy, and dropped latent conditions, while classifier-free guidance adjusts the balance between semantic reconstruction and autonomous generation. Token-prediction gradients update the encoder through the latents, whereas Flow Matching prior learning is decoupled f
    
[^156]: 识别研究谱系并不足够：基于大语言模型的医学验证中对同试验证据的过度采信

    Recognizing Study Lineage Is Not Enough: Over-Crediting Same-Trial Evidence in LLM-Based Medical Verification

    [https://arxiv.org/abs/2610.23721](https://arxiv.org/abs/2610.23721)

    大语言模型虽能在直接任务中正确识别临床试验的谱系关系，但在证据聚合时仍会过度采信同一试验的多篇发表文献而高估证据强度，而简单的分组指令可显著缓解这一问题。

    

    发表数量不等于研究数量。模型可以在直接任务中正确识别共享的试验谱系，但在聚合证据时却会过度采信来自同一试验的第二篇发表文献。我们使用14个经过来源审计的临床文献族和五种模型条件，在医学大语言模型验证中评估了这一行为。这些文献族涵盖来源溯源性、临床适用性、结果方向和组成结构；其中来源溯源性文献族提供了直接的谱系测试。识别和聚合是相互分离的无状态调用，重复调用用于评估同一输入内的稳定性。在所有三个原始来源溯源性文献族中，GPT-5.5在每个族的全部10次识别调用中都能识别出独立更新，但在每个族全部5次单独的聚合调用中都过度采信了同一试验的报告。选定的Qwen3-4B和Ministral-3-8B模型条件也显示出相同的跨任务对比。一项研究分组指令将GPT-5.5在后续测试中的过度采信从4/5降至0/5

    arXiv:2610.23721v1 Announce Type: new  Abstract: Publication count is not study count. A model can identify shared trial lineage correctly in a direct task yet over-credit a second publication from the same trial when aggregating evidence. We evaluate this behavior in medical LLM verification using 14 source-audited clinical families and five model conditions. The families span provenance, clinical applicability, result direction, and composition; the provenance families provide the direct lineage tests. Recognition and aggregation are separate stateless calls, and repeated calls assess within-input stability. Across all three original provenance families, GPT-5.5 identifies the independent update in 10/10 recognition calls per family but over-credits the same-trial report in 5/5 separate aggregation calls per family. Selected Qwen3-4B and Ministral-3-8B conditions show the same cross-task contrast. A study-grouping instruction reduces GPT-5.5 over-credit from 4/5 to 0/5 in each later 
    
[^157]: OpCredit：面向智能体知识图谱问答的操作感知策略学习

    OpCredit: Operation-Aware Policy Learning for Agentic Knowledge Graph Question Answering

    [https://arxiv.org/abs/2610.21345](https://arxiv.org/abs/2610.21345)

    OpCredit 通过结合分支结果信用与前沿转移信用两种互补信号，为智能体知识图谱问答中的每个操作实现精细化信用分配，从而提升操作感知的策略学习效果。

    

    智能体知识图谱问答（KGQA）依赖于可执行的操作序列，但轨迹级别的奖励掩盖了各个操作的独立贡献。成功的轨迹中可能包含无效的操作，而失败的轨迹中也可能包含有用的操作。为了评估单个操作，我们提出了 OpCredit，这是一个操作感知的策略学习框架，它将下游结果信用与即时转移信用相结合：分支结果信用（BOC）通过复用普通 rollout，在匹配的导航上下文下比较不同操作之后观察到的终端任务奖励；前沿转移信用（FTC）衡量操作所引起的以答案为条件的前沿势能变化。这两种互补的信号在训练期间共同监督相应的决策片段，而推理阶段仅使用学习到的策略和标准的知识图谱接口。在 ComplexWebQuestions、WebQSP 和 GrailQA 上跨三个……（摘要在此处被截断）

    arXiv:2610.21345v1 Announce Type: new  Abstract: Agentic knowledge graph question answering(KGQA) relies on sequences of executable operations, but trajectory-level rewards obscure their individual contributions. Successful trajectories may contain ineffective operations, while failed trajectories may contain useful ones. To assess individual operations, we propose OpCredit, an operationaware policy-learning framework that combines downstream outcome credit with immediate transition credit: Branch Outcome Credit (BOC) reuses ordinary rollouts to compare terminal task rewards observed after different operations under matched navigation contexts; Frontier Transition Credit (FTC) measures operation-induced changes in answer-conditioned frontier potential. The two complementary signals jointly supervise the corresponding decision spans during training, while inference uses only the learned policy and standard KG interface. Experiments on ComplexWebQuestions, WebQSP, and GrailQA across thre
    
[^158]: 从不可靠到可用：分解大语言模型实体抽取中的失败模式与置信度信号——来自网络威胁情报的证据

    From Unreliable to Usable: Decomposing Failure Modes and Confidence Signals in LLM Entity Extraction - Evidence from Cyber Threat Intelligence

    [https://arxiv.org/abs/2610.20417](https://arxiv.org/abs/2610.20417)

    该论文通过对新一代低成本与旗舰级大语言模型在354个网络威胁情报事件上的预注册冻结评估，发现实体抽取的不可靠性在所有模型层级均持续存在（精确率仅0.03-0.34且校准误差高达0.53-0.94），并揭示主导性失败并非幻觉，同时探索了置信度信号能否将不可靠输出转化为可用输出。

    

    对大型语言模型（LLM）从全文长文档中抽取信息的审计报告显示其严重不可靠，由此留下两个悬而未决的问题：失败究竟由什么构成，以及置信度信号能否将不可靠的输出转化为可用的输出。我们对两代新型低成本大语言模型（DeepSeek-V4-Flash、GLM-5.3-Flash）以及一个旗舰级对照模型（GPT-6.1-Sol）进行了预注册且完全冻结的评估，语料库为包含354个事件攻击行动的公开数据集（315份独立报告，630次模型-报告评估），并从三个方面进行评分：相对于金标准的抽取质量、置信度校准程度，以及对单句扰动的鲁棒性。研究得出三个发现。（1）不可靠性在各个模型层级均持续存在：在两个数据划分上，微观精确率仅为0.03-0.34，口头表述的校准误差（ECE）高达0.53-0.94；这一差距在旗舰级模型上也未消除。（2）主导性失败并非幻觉：通过一次完整的提及普查加上对360个抽样候选项的三层标注……

    arXiv:2610.20417v1 Announce Type: new  Abstract: Audits of large language model (LLM) extraction from full-length documents report severe unreliability, leaving two questions open: what the failures actually consist of, and whether confidence signals can turn unreliable output into usable output. We run a preregistered, fully frozen evaluation of two new-generation low-cost LLMs (DeepSeek-V4-Flash, GLM-5.3-Flash) with a flagship-tier control (GPT-6.1-Sol) on a public corpus of 354 incident campaigns (315 unique reports, 630 model-report evaluations), scoring extraction quality against gold, confidence calibration, and robustness to single-sentence perturbations. Three findings emerge. (1) Unreliability persists across tiers: micro precision is 0.03-0.34 and verbalized calibration error (ECE) 0.53-0.94 across both splits; the gap does not close at the flagship tier. (2) The dominant failure is not hallucination: a full mention census plus a three-tier annotation of 360 sampled candidate
    
[^159]: WorkBorne：从真实世界制品转变中发现智能体任务

    WorkBorne: Discovering Agentic Tasks from Real-World Artifact Transitions

    [https://arxiv.org/abs/2610.14915](https://arxiv.org/abs/2610.14915)

    WorkBorne 提出以真实世界制品转变为核心原语的智能体任务合成框架，通过建模任务的全生命周期，将复杂指令与真实可交互环境紧密耦合，解决了现有自动化合成方法中指令与环境保真度不对称的根本性问题。

    

    arXiv:2610.14915v1 公告类型：新论文。开发面向长时程执行的终端智能体，需要合成任务能够将复杂指令与真实、可交互的环境紧密耦合。然而，当前的自动化合成存在根本性的不对称：以指令为导向的方法会虚构低保真的合成环境，而以资源为导向的方法则仅将真实制品视为静态输入，使任务指令退化为浅显、琐碎的操作。为解决这一局限，我们提出了 WorkBorne，一个以制品转变为核心原语来建模智能体任务全生命周期的合成框架。在 WorkBorne 中，每次转变都会指明由谁执行任务、哪些制品锚定初始状态与预期结果，以及它们之间的对应关系。具体而言，WorkBorne 首先通过迭代式网页检索构建连贯且多样的制品语料库，随后发现非平凡的……（原文摘要在此处截断）

    arXiv:2610.14915v1 Announce Type: new  Abstract: Developing terminal-based agents for long-horizon execution demands synthetic tasks that tightly couple complex instructions with authentic, interactive environments. However, current automated synthesis suffers from a fundamental asymmetry: instruction-oriented methods fabricate low-fidelity, synthetic environments, whereas resource-oriented methods treat real artifacts merely as static inputs, degrading task instructions into shallow, trivial operations. To address this limitation, we introduce WorkBorne, a synthesis framework that uses artifact transitions as the central primitive for modeling the full life-cycle of agentic tasks. In WorkBorne, each transition specifies who performs the task, which artifacts anchor the initial state and intended outcome, and the corresponding relationship between them. Specifically, WorkBorne first constructs coherent and diverse artifact corpora from iterative web retrieval, then discovers non-trivia
    
[^160]: 多流注意力残差

    Multi-Stream Attention Residuals

    [https://arxiv.org/abs/2610.13630](https://arxiv.org/abs/2610.13630)

    提出多流注意力残差（MSAR），将注意力残差泛化为多头深度注意力机制，通过多尺度因果卷积从序列上下文获取流多样性，并经轻量级自适应混合组合各流，以极小的额外开销实现了显著的性能提升。

    

    注意力残差能够在网络深度方向上实现依赖于内容的检索，可视为沿深度轴的单流softmax注意力。受沿序列轴的多头注意力取得成功的启发，我们提出了多流注意力残差，这是AttnRes的一种扩展，将该机制泛化为多头深度注意力，以极小的额外开销带来显著的性能提升。MSAR通过多尺度因果卷积从序列上下文中获取流的多样性，使不同的头能够通过不同的上下文视图检索历史表示，同时保持隐藏表示的完整性。检索到的多个流通过轻量级自适应混合进行组合，以生成单流层的输入。通过保留单流源并按需进行扩展，MSAR无需持久的多流计算即可支持多流计算。

    arXiv:2610.13630v1 Announce Type: new  Abstract: Attention Residuals (AttnRes) enables content-dependent retrieval over network depth, which can be viewed as single-stream softmax attention along the depth axis. Inspired by the success of multi-head attention along the sequence axis, we introduce Multi-Stream Attention Residuals (MSAR), an extension of AttnRes that generalizes this mechanism to multi-head depth attention, yielding substantial performance gains with minimal additional overhead. MSAR draws stream diversity from sequence context through multi-scale causal convolutions, allowing different heads to retrieve historical representations through distinct contextual views while preserving the integrity of the hidden representation. The retrieved streams are combined through lightweight adaptive mixing to generate the single-stream layer input. By retaining single-stream sources and expanding them on demand, MSAR supports multi-stream computation without requiring persistent mult
    
[^161]: 立场漂移：AI中介沟通如何扭曲我们的信息

    Stance Drift: How AI-mediated Communication Distorts Our Message

    [https://arxiv.org/abs/2610.04620](https://arxiv.org/abs/2610.04620)

    该论文将AI中介沟通建模为“生成-提取”两步概率流程并提出立场保持率（SPR）指标，发现九个主流LLM在默认配置下均无法可靠保持说话者的原始立场（SPR不超过0.7），其漂移主要源于极化、偏离中立和立场翻转三种模式。

    

    大型语言模型（LLM）日益在人类沟通中扮演中介角色，从起草电子邮件到总结科学报告，然而它们能否忠实地保留说话者的立场在很大程度上尚未得到检验。我们将AI中介沟通建模为一个两步的“生成-提取”流程：一个LLM根据指定立场生成一段论述，另一个LLM从该论述中提取立场。我们将该流程表示为五种Likert型立场类别上的概率状态转移，并定义立场保持率（SPR）为提取出的立场与初始立场相匹配的平均概率。在112个辩论命题上的实验表明，在默认配置下，所测试的九个LLM的SPR均未超过0.7。三种漂移模式解释了大部分的立场漂移：极化、偏离中立以及立场翻转。在所测试的缓解策略中，包括上下文学习、多次提取等……（摘要原文在此处被截断）

    arXiv:2610.04620v2 Announce Type: replace  Abstract: Large language models (LLMs) increasingly mediate human communication, from drafting emails to summarizing scientific reports, yet whether they faithfully preserve a speaker's position remains largely untested. We model AI-mediated communication as a two-step generation-extraction pipeline: one LLM produces an argument from a specified stance, and a second LLM extracts the stance from that argument. We represent the pipeline as a probabilistic state transition over five Likert-type stance categories and define the stance preservation rate (SPR) as the average probability that the extracted stance matches the initial stance. Across 112 debate propositions, none of the nine LLMs tested exceeded an SPR of 0.7 under the default configuration. Three drift patterns accounted for most of the drift: polarization, deviation from neutrality, and flipping. Among the mitigation strategies tested, including in-context learning, multiple extractio
    
[^162]: AdviSD：通过目标性多轮自蒸馏学习为前沿大语言模型提供建议

    AdviSD: Learning to Advise Frontier LLMs via Targeted Multi-Turn Self-Distillation

    [https://arxiv.org/abs/2609.38142](https://arxiv.org/abs/2609.38142)

    该论文从理论上证明“不改变执行结果的纠正”可能限制建议者的学习，并据此提出AdviSD方法，将基于结果的强化学习与来自反馈条件副本的选择性自蒸馏相结合，以提升可训练建议者引导冻结大语言模型执行器的能力。

    

    一个小型可训练的“建议者”可以通过自然语言建议来引导一个冻结的语言模型“执行器”。除了从任务奖励中学习之外，建议者还可以利用已完成交互的反馈来改进其建议。然而，一个看似合理的纠正并不一定会改变执行结果，但从这类纠正中学习仍可能影响建议者在其他情境下的未来决策。在一个共享参数模型中，我们证明：如果此类纠正的目标对有用建议的强化程度弱于其他纠正的目标，那么这类纠正可能会限制学习。相较于从每一条纠正中学习，更少地保留这类纠正能够改善模型的最终性能。受此启发，我们提出“建议者自蒸馏”方法（Advisor Self-Distillation, AdviSD），将基于结果的强化学习与来自建议者反馈条件副本的选择性自蒸馏相结合。反思环节提出纠正，建议者对同一份记录的执行器表现进行评分……

    arXiv:2609.38142v1 Announce Type: new  Abstract: A small trainable advisor can steer a frozen language-model executor using natural-language advice. In addition to learning from task rewards, the advisor can use feedback from completed interactions to improve its advice. However, a plausible correction need not change execution, yet learning from such corrections can still affect the advisor's future decisions in other contexts. In a shared-parameter model, we prove that such corrections can limit learning if their targets favor useful advice less strongly than those of other corrections. Keeping them less often than the rest improves the model's eventual performance compared to learning from every correction. Motivated by this, our method, Advisor Self-Distillation (AdviSD), pairs outcome-based reinforcement learning with self-distillation from a feedback-conditioned copy of the advisor selectively. Reflection proposes corrections, and the advisor scores the same recorded executor res
    
[^163]: 在线策略视觉证据蒸馏

    On-Policy Visual Evidence Distillation

    [https://arxiv.org/abs/2609.36838](https://arxiv.org/abs/2609.36838)

    ReVuE提出了一种面向视觉智能体的在线策略蒸馏方法，通过比较学生生成的多条交互轨迹，针对证据获取、读取和答案落地等不同失败阶段提供有针对性的反思与纠正。

    

    视觉智能体通过将推理与图像操作交替进行来解决问题，而在线策略蒸馏通过强教师模型对学生生成的交互轨迹提供指导。然而，图像操作会改变后续推理可用的证据，因此证据获取、证据读取或答案落地等环节中的局部错误可能沿轨迹传播，最终导致错误答案。现有的多模态在线策略蒸馏方法主要通过构建或对比原始图像的辅助视图来强化监督，而没有显式建模学生动作、由此产生的观察结果与后续推理之间的联系，这限制了它们针对不同失败阶段提供相应纠正的能力。我们提出了ReVuE（视觉证据反思），这是一种面向视觉智能体的在线策略蒸馏方法。ReVuE通过比较学生针对同一问题生成的多条轨迹……（原文摘要在此处截断）

    arXiv:2609.36838v1 Announce Type: cross  Abstract: Visual agents solve problems by interleaving reasoning with image operations, and on-policy distillation (OPD) provides guidance from a strong teacher on student-generated interaction trajectories. However, image operations change the evidence available for subsequent reasoning, so local errors in evidence acquisition (Acquire), reading (Read), or answer grounding (Ground) can propagate through the trajectory and lead to incorrect answers. Existing multimodal OPD methods primarily construct or contrast auxiliary views of the original image to strengthen supervision, without explicitly modeling the connections between student actions, resulting observations, and subsequent reasoning. This limits their ability to provide corrections tailored to different failure stages. We introduce Reflection on Visual Evidence (ReVuE), an on-policy distillation method for visual agents. ReVuE compares multiple student-generated trajectories for the sam
    
[^164]: 先行动，后推理：通过参考条件逆动力学加速多轮智能体的在线策略蒸馏

    Act First, Reason Later: Accelerating On-Policy Distillation for Multi-Turn Agents via Reference-Conditioned Inverse Dynamics

    [https://arxiv.org/abs/2609.36608](https://arxiv.org/abs/2609.36608)

    论文提出ActFirst-OPD训练框架，通过参考条件逆动力学让多轮智能体先执行动作、后异步生成完整推理响应，将环境交互与响应生成分离，从而在不牺牲轨迹质量的前提下显著加速在线策略蒸馏训练。

    

    在线策略蒸馏（OPD）通过在学生生成的响应上施加密集的教师监督来训练多轮语言智能体。然而，标准的“先思考后行动”轨迹采样要求在每个简短动作之前进行冗长的推理，从而延迟了环境转换和经验收集。直接生成动作可以减少这种延迟，但可能会降低轨迹采样质量。为了解决这一问题，我们提出了ActFirst-OPD，一个“先行动、后推理”的训练框架，它将环境交互与完整响应生成分离开来。学生通过参考条件逆动力学，利用其当前交互上下文和参考的下一个观测来推断并执行动作，当产生的转换偏离参考轨迹时，则切换到自主的下一动作预测。基于收集到的交互上下文，学生异步生成完整的“先思考后行动”响应，用于token级别的教师监督。实验……（摘要在此处被截断）

    arXiv:2609.36608v1 Announce Type: cross  Abstract: On-policy distillation (OPD) trains multi-turn language agents with dense teacher supervision on student-generated responses. However, standard think-then-act rollouts require lengthy reasoning before each short action, delaying environment transitions and experience collection. Generating actions directly reduces this delay but can degrade rollout quality. To address this, we propose ActFirst-OPD, an act-first, reason-later training framework that decouples environment interaction from full-response generation. The student infers and executes actions through reference-conditioned inverse dynamics using its current interaction context and a reference next observation, and switches to autonomous next-action prediction when the resulting transition deviates from the reference trajectory. From the collected interaction contexts, the student asynchronously generates full think-then-act responses for token-level teacher supervision. Experim
    
[^165]: SemMSA：面向不完整数据的潜在语义辅助鲁棒多模态情感分析

    SemMSA: Latent Semantic-Aided Robust Multimodal Sentiment Analysis with Incomplete Data

    [https://arxiv.org/abs/2609.30238](https://arxiv.org/abs/2609.30238)

    提出SemMSA框架，利用大语言模型构建丰富的情感相关潜在语义，并通过跨模态语义精炼与无锚点谱对齐将所有模态充分融合，从而在不完整数据条件下实现更鲁棒的多模态情感分析。

    

    arXiv:2609.30238v1 公告类型：新论文 摘要：近年来，多模态情感分析（MSA）的研究主要聚焦于在数据不完整的情况下，从语言、视觉和声学模态中学习以推断人类情感。大多数研究通常通过重构模态特征或设计复杂的融合机制来补偿缺失信息。然而，由于在部分可观测的多模态证据中缺乏高层语义支撑，这些方法仍然存在虚假生成和噪声引导的问题。为了解决这些问题，我们提出了SemMSA，这是一种潜在语义辅助框架，它利用大语言模型构建丰富的情感相关语义，并通过无锚点谱对齐与所有模态充分融合。该框架主要由跨模态语义精炼（CSR）和跨模态谱对齐（CSA）两部分组成。具体而言，CSR首先通过相应的适配器自适应地提取视觉和声学表征，与语言模态共同形成统一的多模态前缀……

    arXiv:2609.30238v1 Announce Type: new  Abstract: Recent research on Multimodal Sentiment Analysis (MSA) has focused on learning from language, visual, and acoustic modalities with incomplete data to infer human sentiment. Most studies typically compensate for missing information by reconstructing modality features or designing complicated fusion mechanisms. However, these methods still suffer from spurious generation and noisy guidance due to the lack of high-level semantic grounding in partially observed multimodal evidence. To address these issues, we propose SemMSA, a latent semantic-aided framework that constructs rich sentiment-relevant semantics with LLMs, fully integrating with all modalities via anchor-free spectral alignment. It mainly consists of Cross-modal Semantic Refinement (CSR) and Cross-modal Spectral Alignment (CSA). Specifically, CSR first adaptively extracts visual and acoustic representations by corresponding adapters to form a unified multimodal prefix with langua
    
[^166]: 上下文层的哪一部分在起作用？在Text-to-SQL智能体中分离语义内容与检索脚手架

    Which Part of the Context Layer Does the Work? Separating Semantic Content from Retrieval Scaffolding in Text-to-SQL Agents

    [https://arxiv.org/abs/2609.22259](https://arxiv.org/abs/2609.22259)

    该论文通过四臂消融实验证明，text-to-SQL智能体中上下文层带来的准确率提升主要由其中的语义内容（数据契约）贡献，而非检索脚手架或预计算视图。

    

    上下文层（context layer）是分析智能体在查询时获取的经过精心整理的文档，它在text-to-SQL基准测试中带来了巨大的准确率提升。然而，简单的有无对比无法说明该层的哪一部分在起作用：是语义内容本身、传递这些内容的检索脚手架，还是通常随之一起提供的预计算视图。我们在DABStep数据集上对四个模型进行了四臂消融实验，将这三者分离开来。实验所用的工具是数据契约（data contract）：一种承载着特定领域语义以及智能体工具所执行规则的YAML工件。其中一个实验臂在保持工具界面、检索指令、表白名单和操作规则逐字节不变的前提下，将冻结契约中所有以自然语言描述的字段清空。而将契约自身的SQL表达式编译为视图，则给出了预计算层所能达到的上限：在其覆盖的全部176个任务上达到gold水平。结果表明内容占主导地位：它将困难任务的准确率从13.9%提升到55.1%，从22.6%提升到56.6%，从22.9%提升到……

    arXiv:2609.22259v1 Announce Type: new  Abstract: Context layers, curated documentation that an analytics agent fetches at query time, produce large accuracy gains on text-to-SQL benchmarks. A with/without comparison cannot say which part of the layer does the work: the semantic content, the retrieval scaffolding that delivers it, or the pre-computed views that usually accompany it. We report a four-arm ablation on DABStep on four models that separates the three. The instrument is a data contract: a YAML artifact that carries a domain's semantics and the rules an agent's tools enforce. One arm empties every field of prose in the frozen contract while holding the tool surface, retrieval instruction, table allow-list and operation rules byte-for-byte fixed. Compiling the contract's own SQL expressions into views gives the ceiling a pre-computed layer would reach: gold on all 176 tasks it covers. Content dominates. It raises hard-task accuracy from 13.9% to 55.1%, 22.6% to 56.6%, 22.9% to 
    
[^167]: AdaGeoVLN：面向视觉-语言导航的跨表示深度与导航时间的选择性几何方法

    AdaGeoVLN: Selective Geometry Across Representation Depth and Navigation Time for Vision-Language Navigation

    [https://arxiv.org/abs/2609.18789](https://arxiv.org/abs/2609.18789)

    提出流式视觉-语言导航框架AdaGeoVLN，通过层次化GFM-VLM融合（将不同深度的几何特征匹配到不同导航策略阶段）与导航感知记忆（按指令相关性、几何置信度和转移新颖性选择性保留历史几何KV状态），在表示深度与导航时间两个维度上实现几何信息的选择性利用。

    

    视觉-语言导航需要在将语言与视觉观测对齐的同时，保持随时间推移的空间理解能力。几何基础模型在其层次结构的各个层级都会暴露出中间表示，但导航策略应如何利用这些特征，以及如何保留历史几何证据，仍悬而未决。我们提出了AdaGeoVLN，这是一个流式视觉-语言导航框架，从表示深度和导航时间两个维度解决上述问题。层次化GFM-VLM融合将早期、中期和后期的GFM表示与连续的各个策略阶段相耦合，而不是反复注入末端特征。导航感知的GFM记忆在有限的单层预算下，根据指令相关性、几何置信度和转移新颖性来保留历史VGGT全局注意力KV状态。被保留的状态在与后续模块融合之前，为后续观测提供几何上下文（摘要原文在此处截断）。

    arXiv:2609.18789v1 Announce Type: cross  Abstract: Vision-language navigation requires aligning language with visual observations while maintaining spatial understanding over time. Geometry foundation models (GFMs) expose intermediate representations throughout their hierarchy, but how navigation policies should use these features and retain historical geometric evidence remains unresolved. We introduce \method{}, a streaming VLN framework that addresses these questions across \textbf{representation depth} and \textbf{navigation time}. Hierarchical GFM--VLM fusion couples earlier, intermediate, and later GFM representations to successive policy stages instead of repeatedly injecting a terminal feature. Navigation-aware GFM memory retains historical VGGT global-attention KV states according to instruction relevance, geometric confidence, and transition novelty under a bounded per-layer budget. Retained states provide geometric context for subsequent observations before fusion with the p
    
[^168]: SpectralShift：通过谱重参数化实现门控DeltaNet的有效上下文窗口扩展

    SpectralShift: Effective Context Window Extension of Gated DeltaNet via Spectral Reparameterization

    [https://arxiv.org/abs/2609.14320](https://arxiv.org/abs/2609.14320)

    提出SpectralShift方法，通过谱重参数化重塑门控DeltaNet的衰减谱——扩展与目标依赖长度对齐的慢速谱带、同时保留用于状态清除的快速衰减模式，从而有效实现其上下文窗口扩展。

    

    最近，线性注意力层被越来越多地大规模采用，以替代softmax注意力进行长上下文建模。然而，现有的上下文扩展方法通常直接应用持续预训练而不修改这些层，忽略了线性注意力状态动态的谱特性。在这项工作中，我们从转移矩阵的谱视角研究门控DeltaNet（GDN）的长上下文扩展，并识别出控制长程信息检索的两个关键因素：（1）与目标依赖长度对齐的足够宽的慢速谱带；（2）保留用于状态清除和上下文切换的快速衰减模式。基于这一观察，我们提出了SpectralShift，一种用于GDN长上下文持续预训练的谱重参数化方法。具体而言，SpectralShift对alpha投影的初始化进行重参数化，以重塑衰减谱（注：摘要原文在此处截断）。

    arXiv:2609.14320v1 Announce Type: new  Abstract: Recently, linear attention layers have been increasingly adopted to replace softmax attention at scale for long-context modeling. However, existing context extension approaches typically apply continued pretraining directly without modifying these layers, overlooking the spectral properties of linear attention state dynamics. In this work, we study long-context extension of Gated DeltaNet (GDN) from a spectral perspective of transition matrix and identify two essential factors governing long-range information retrieval: (1) a sufficiently broad slow spectral band aligned with the target dependency length, and (2) the preservation of fast-decaying modes for state clearing and context switching. Based on this observation, we propose SpectralShift, a spectral reparameterization approach for long-context continual pretraining of GDNs. Specifically, SpectralShift reparameterizes the alpha projections initialization to reshape the decay spectr
    
[^169]: 语义提升算子与不可判定类在保持性下的闭包性

    The Semantic Elevation Operator and the Closure of the Undecidable Class under Preservation

    [https://arxiv.org/abs/2609.11326](https://arxiv.org/abs/2609.11326)

    该论文提出语义提升算子 ΛΦ，将程序静态语义性质问题转化为自修改后的保持性问题，并基于克林递归定理证明不可验证性质类在该算子下封闭，且无界迭代将攀升至算术层级的 Π₂-完备性。

    

    程序静态语义性质的不可判定性由莱斯定理所支配。然而，自修改系统需要分析的并非某个性质当前是否成立，而是当系统重写自身时该性质是否被保持。我们通过语义提升算子 ΛΦ 将这一转变形式化，它把静态问题“x 是否满足 P？”转化为动态问题“x 经过 Φ 变换后 P 是否被保持？”。我们证明：当 Φ 是内涵性的（即依赖于源代码本身，而不仅仅是所计算的函数）时，即使提升后的性质破坏了莱斯定理所要求的外延性，它仍然是不可判定的；该证明基于克林递归定理，而非莱斯定理。因此，不可验证性质类 U 在提升算子下是封闭的。对该算子的无界迭代将沿算术层级攀升至 Π₂-完备性，进一步巩固了不可验证性。

    arXiv:2609.11326v1 Announce Type: cross  Abstract: The undecidability of a program's static semantic properties is governed by Rice's theorem. Self-modifying systems, however, require analysing not whether a property holds now, but whether it is preserved when the system rewrites itself. We formalise this transition through a semantic elevation operator {\Lambda}{\Phi}, which turns the static question "does x satisfy P?" into the dynamic question "is P preserved after x is transformed by {\Phi}?". We prove that when {\Phi} is intensional (depending on the source code, not only on the computed function), the elevated property remains undecidable even though it breaks the extensionality that Rice's theorem requires; the proof rests on Kleene's recursion theorem, not on Rice. Consequently the class U of non-verifiable properties is closed under the elevation operator. Unbounded iteration of the operator climbs the arithmetical hierarchy -to {\Pi}02-completeness- consolidating non-verifiab
    
[^170]: UnitBoost：用合并算子而非模型来管理复合LLM系统

    UnitBoost: Managing Compound LLM Systems with a Merge Operator, Not a Model

    [https://arxiv.org/abs/2609.09815](https://arxiv.org/abs/2609.09815)

    UnitBoost用确定性的合并算子取代复合LLM系统中的生成式元代理，通过槽位-值提案、约束argmax和显式残差机制实现顺序无关、可溯源的系统协调，并在基准测试中超越了金标准标签选出的最佳单一候选。

    

    复合LLM系统通常通过添加一个更高层级的LLM来解决协调问题。由此产生的元代理读取各个工作者模型的输出、撰写最终答案、分配后续调用，并决定何时停止。这种方式具有很强的表达能力，但它同时也将三个控制决策集中在一个不透明、对顺序敏感的模型调用中。我们提出疑问：管理器真的必须是生成式的吗？UnitBoost用一个明确定义的元层算子取代了该模型：由任务给定的单元映射将工作者输出转换为槽位-值提案，受约束的argmax负责组装输出，而未被填充或缺乏支撑的槽位则成为下一轮的显式残差。该算子与顺序无关，能够记录单元溯源，并提供一个简单的保证：在没有耦合约束的情况下，在相同准入分数下进行的单元级最大化优于任何完整候选的选择。在三个保留基准测试中，它超越了用金标准标签选出的最佳单一候选。

    arXiv:2609.09815v1 Announce Type: cross  Abstract: Compound LLM systems often solve a coordination problem by adding a higher-level LLM. The resulting meta-agent reads workers' outputs, writes the final answer, allocates later calls, and decides when to stop. It is expressive, but it also concentrates three control decisions in an opaque, order-sensitive model call. We ask whether the manager needs to be generative at all. UnitBoost replaces that model with a defined meta-level operator: a task-given unit map turns worker outputs into slot-value proposals, a constrained argmax assembles the output, and the slots left unfilled or unsupported become an explicit residual for the next round. The operator is order-free, records unit provenance, and gives a simple guarantee: without coupling constraints, unit-wise maximization under the same admission score dominates selection of any complete candidate. On three held-out benchmarks, it exceeds the best single candidate chosen with gold label
    
[^171]: Scale-QLoRA：面向原生4比特微缩放大语言模型的编码不变适配器合并

    Scale-QLoRA: Code-Invariant Adapter Merging for Native 4-bit Microscaling LLMs

    [https://arxiv.org/abs/2609.04526](https://arxiv.org/abs/2609.04526)

    Scale-QLoRA通过只训练原生4比特微缩放检查点的每块缩放因子、同时冻结全部E2M1编码来合并LoRA适配器，从而避免了朴素合并因重新量化编码平面而抹除适配效果（最高达39个百分点）的问题。

    

    将LoRA适配器合并进基座模型是标准的部署做法：它消除了运行时适配器每次前向传播的开销，并留下一个任何服务栈都能加载的单一独立检查点。但在原生4比特微缩放检查点（NVFP4、MXFP4）上，这一步不再是无代价的。合并后的权重必须通过量化器写回，而量化器会重新推导检查点的离散E2M1编码平面（约占该制品字节数的90%），因此部署制品便与某一种量化约定耦合，其生命周期中后续任何触及编码的事件都可能使其发生偏移。若按朴素方式执行，这一步不只是脆弱，甚至更糟：它会抹除适配效果，最高可达39个百分点，因为面对一个已落在编码网格上的基座，重建的最优解就是该基座本身。Scale-QLoRA则只适配原生的每块缩放因子字段，在部署网格上训练这些缩放因子，并冻结所有E2M1编码。在固定的原生格式、缩放网格、块布局……（摘要原文在此处截断）

    arXiv:2609.04526v1 Announce Type: new  Abstract: Merging a LoRA adapter into its base model is standard deployment practice: it removes the runtime adapter's per-forward overhead and leaves a single standalone checkpoint any serving stack can load. On a native 4-bit microscaling checkpoint (NVFP4, MXFP4) that step stops being free. The merged weights must be written back through a quantizer, which re-derives the checkpoint's discrete E2M1 code plane (roughly 90% of the artifact's bytes), so the deployed artifact becomes coupled to one quantization convention, and every later code-touching event in its lifecycle can move it. Done naively the step is worse than fragile: it deletes the adaptation, by up to 39 pp, because against an already-on-grid base the reconstruction optimum is that base. Scale-QLoRA instead adapts only the native per-block scale field, trains those scales on the deployment grid, and freezes every E2M1 code. Within a fixed native format, scale grid, block layout and c
    
[^172]: 缓解大语言模型智能体中的身份本质主义：基于纵向生活轨迹的方法

    Mitigating Identity Essentialism in LLM Agents with Longitudinal Life Trajectories

    [https://arxiv.org/abs/2608.19621](https://arxiv.org/abs/2608.19621)

    本文提出LifeMem框架，通过结合结构化生活事件检索和参数化记忆，缓解大语言模型智能体因静态画像导致的身份本质主义，从而增强社会模拟中的人口多样性。

    

    大语言模型（LLMs）提供了一种可扩展的社会模拟方法，但其可信度取决于智能体的构建方式。现有方法能部分复现群体层面的模式，但往往难以捕捉类人的多样性。我们的分析表明，具有静态画像的智能体在人口统计特征分离和组内压缩方面比人类更强，这一模式与身份本质主义一致：人口统计标签可能促使模型将群体平均倾向视为个体特征，从而在组内同质化响应。我们认为，这一局限源于两个相关因素：稀疏、静态的智能体表征，以及仅提示记忆在持续整合经验方面的有限能力。受互补记忆系统的启发，我们提出了LifeMem，一种纵向记忆框架，结合结构化生活事件检索与智能体特定的参数化记忆，用于经验整合。

    arXiv:2608.19621v1 Announce Type: new  Abstract: Large language models (LLMs) offer a scalable approach to social simulation, but their credibility depends on how agents are constructed. Existing methods can partially reproduce population-level patterns, yet often fail to capture human-like diversity. Our analysis shows that static-profile agents exhibit stronger demographic separation and within-group compression than humans, a pattern consistent with identity essentialism: demographic labels can encourage models to treat group-average tendencies as individual traits, homogenizing responses within groups. We argue that this limitation arises from two related factors: sparse, static agent representations and the limited ability of prompt-only memory to persistently integrate experience. Inspired by complementary memory systems, we propose LifeMem, a longitudinal memory framework that combines structured life-event retrieval with agent-specific parametric memory for experience integrati
    
[^173]: CForce：通过一致性强制提升扩散大语言模型的并行解码效率

    CForce: Boosting Parallel Decoding for dLLMs via Consistency Forcing

    [https://arxiv.org/abs/2608.13925](https://arxiv.org/abs/2608.13925)

    本文提出CForce，一种通过蒸馏强制早期预测与后期对齐的方法，显著提升扩散大语言模型在并行解码中的可靠性。

    

    arXiv:2608.13925v1 公告类型：交叉 摘要：扩散大语言模型（dLLMs）通过单次前向传播预测多个掩码来加速语言生成。然而，现有的dLLMs在激进并行策略下，早期去噪阶段的预测可能不可靠，导致错误传播至后续阶段。为解决此问题，我们提出了一种用于dLLMs的一致性强制（CForce）方法，这是一种蒸馏技术，旨在迫使早期阶段的掩码预测与后期阶段对齐。CForce在预先收集的自生成轨迹上训练模型，从而改善训练与推理的一致性。我们引入了自适应置信度KL散度作为蒸馏目标，结合了前向和反向KL的优势。我们还对一致性目标进行了理论分析，以解释CForce为何能近似最小化早期阶段的预测误差。关键的是，该公式同样适用于掩码到令牌的转换。

    arXiv:2608.13925v1 Announce Type: cross  Abstract: Diffusion large language models (dLLMs) accelerate language generation by predicting multiple masks in a single forward pass. However, existing dLLMs can suffer from unreliable predictions in early denoising stages under aggressive parallelism strategies, leading to errors that can propagate to later stages. To tackle this issue, we present Consistency Forcing (CForce) for dLLMs, a distillation method to force the mask predictions of early stages to align with those of later stages. CForce trains the model on pre-collected self-rollout trajectories, thereby improving training-inference alignment. We introduce Confidence Adaptive KL Divergence as a distillation objective to conjoin the merits of forward and reverse KL. We further provide a theoretical analysis for the consistency objective to explain why CForce can approximately minimize the prediction error of early stages. Critically, the same formulation applies to both mask-to-token
    
[^174]: CalibForge：面向可学习终端任务规模化的对抗性求解器校准

    CalibForge: Adversarial Solver Calibration for Scaling Learnable Terminal Tasks

    [https://arxiv.org/abs/2608.06352](https://arxiv.org/abs/2608.06352)

    CalibForge通过对抗性求解器校准（多求解器校准与对比求解器校准两种策略）自动合成对学习具有适度挑战性的终端任务，并发布了包含5,026个校准任务的数据集。

    

    训练终端智能体需要可执行且可验证的任务，这些任务不仅要可解，还要对学习具有适度的挑战性。可执行性验证确立了任务的可行性，但无法揭示任务在给定求解器配置下的实际表现。在本文中，我们提出了CalibForge，一个自主的终端任务合成系统，它利用经过验证的求解器行为，通过对抗性求解器校准来修订候选任务。多求解器校准针对异构求解器池内部的分歧，而对比求解器校准则针对指定的强通过/弱失败关系；两者都实现了以已证实的可解性为基础的、相对于求解器的可学习区间。利用CalibForge，我们构建并发布了包含5,026个校准终端任务的任务集。我们的消融实验表明，这两种策略都比单纯的任务编写与验证或普通的单求解器反馈能产生更有效的监督。

    arXiv:2608.06352v3 Announce Type: replace-cross  Abstract: Training terminal agents requires executable and verifiable tasks that are not merely solvable, but appropriately challenging for learning. Executable validation establishes feasibility, yet does not reveal how a task behaves relative to a given solver setting. In this paper, we present CalibForge, an autonomous terminal-task synthesis system that uses verified solver behavior to revise candidate tasks through adversarial solver calibration. Multi-solver calibration targets disagreement within a heterogeneous solver pool, whereas contrastive solver calibration targets a designated strong-pass/weak-fail relation; both operationalize a solver-relative learnable zone anchored in demonstrated solvability. Using CalibForge, we construct and release a collection of 5,026 calibrated terminal tasks. Our ablations show that both strategies yield more effective supervision than authoring and validation alone or ordinary single-solver fee
    
[^175]: 基于约束混合策略GroupDRO的公平系统提示选择方法

    Equitable System-Prompt Selection via Constrained Mixed-Strategy GroupDRO

    [https://arxiv.org/abs/2608.04339](https://arxiv.org/abs/2608.04339)

    该论文提出一种约束混合策略GroupDRO框架，通过为现有系统提示池中的提示分配权重来最小化跨评估指标和分组的最坏情况信息质量损失，从而确保不同表述方式的语义等价问题都能获得公平且高质量的回答。

    

    大型语言模型越来越多地被用于信息检索，然而语义等价但表述方式不同的问题可能得到质量差异很大的回答。系统提示被广泛用于引导模型的响应行为，但它们通常针对平均情况的质量进行优化，因此某些问题表述仍可能得到不完整或低质量的回答。为解决这一问题，我们构建了一个用于系统提示选择的约束混合策略GroupDRO框架。该框架不直接优化系统提示文本，而是为现有提示池中的系统提示分配权重，以最小化跨评估指标和分组的最坏情况信息质量损失，同时约束平均损失保持在接近基于平均选择方法的水平。由于提示池的生成与选择过程是解耦的，该方法可适用于任何系统提示池，并能利用互补系统提示的集成组合来提升效果。

    arXiv:2608.04339v2 Announce Type: replace-cross  Abstract: Large language models are increasingly used for information seeking, yet semantically equivalent questions phrased in different ways can receive answers of considerably different quality. System prompts are widely employed to steer response behavior, but they are typically optimized for average-case quality, so some question phrasings may still receive incomplete or low-quality answers. To address this, we formulate a constrained mixed-strategy GroupDRO framework for system-prompt selection. Instead of optimizing the system-prompt text, the framework assigns weights to system prompts in an existing pool to minimize the worst-case information-quality loss across evaluation metrics and groups, while constraining the mean loss to stay close to that of average-based selection. Because pool generation and selection are decoupled, the method applies to any system-prompt pool and can leverage an ensemble of complementary system prompt
    
[^176]: 基于强化学习的渐进式智能体技能生成

    Progressive Agent Skill Generation via Reinforcement Learning

    [https://arxiv.org/abs/2608.01678](https://arxiv.org/abs/2608.01678)

    提出Skill-α，一种基于强化学习的渐进式智能体技能生成方法，通过以智能体在下游任务中的表现为奖励信号，学习统一策略从异构来源自动生成高质量技能。

    

    近期的大语言模型智能体通常使用外部技能作为模块化的程序单元，用于条件化推理并提升复杂任务的求解能力。因此，从文档或经验中自动生成高质量技能已成为一个重要问题。现有的技能生成方法主要依赖启发式规则或流水线式的整合方式，这些方法必须针对不同的证据来源进行专门设计。相比之下，基于学习的方法为跨异构来源的技能生成建模提供了更统一的方式。然而，基于学习的技能生成仍然具有挑战性，因为技能缺乏基于相关性或正确性的天然监督信号，其价值在很大程度上只能通过是否能改善智能体在下游任务中的行为来确定。为应对这一挑战，我们提出了Skill-α，一种通过强化学习来学习统一策略以进行渐进式技能生成的方法。

    arXiv:2608.01678v2 Announce Type: replace-cross  Abstract: Recent large language model agents often use external skills as modular procedural units that condition inference and improve complex task solving. Thus, automatically generating high-quality skills from documents or experience has become an important problem. Existing skill generation methods largely rely on heuristics or pipeline-style consolidation, which must be specially designed for different evidence sources. In contrast, learning-based approaches offer a more unified way to model skill generation across heterogeneous sources. However, learning-based skill generation remains challenging because skills lack a natural supervision signal based on relevance or correctness; their value can largely be determined only by whether they improve the behavior of the agent on downstream tasks. To address this challenge, we proposeSkill-$\alpha$, a reinforcement learning method that learns a unified policy for progressive skill genera
    
[^177]: DEX：面向投机解码的并行深度探索

    DEX: Parallel Depth Exploration for Speculative Decoding

    [https://arxiv.org/abs/2606.29223](https://arxiv.org/abs/2606.29223)

    DEX 提出用对多个候选退出深度的并行探索取代传统的单深度选择，通过“扩展-提交-折叠”机制在无损的前提下充分利用中间深度 token 的冗余，显著提升大语言模型投机解码的效率。

    

    自回归大语言模型（LLM）解码时，每个生成的 token 都要经过完整的层堆栈处理，尽管许多 token 在中间深度就已经可用。现有的无损深度自适应方法通过选择单个非最终退出深度，并使用最终深度模型验证其草稿来利用这种冗余。然而，我们的测量表明，这种基于选择的策略仍留有巨大的提升空间：过晚选择退出深度会浪费计算，而过早选择则会触发回退并丢弃依赖的草稿。我们提出深度探索解码（DEX），这是一种无损投机解码算法，用对多个候选深度的并行探索取代单深度选择。在每个提交位置，DEX 根据最终深度参考验证候选 token，提交最终深度的 token，并折叠探索格结构以仅保留可复用的分支状态。这种“扩展-提交-折叠”过程

    arXiv:2606.29223v2 Announce Type: replace  Abstract: Autoregressive LLM decoding processes every generated token through the full layer stack, even though many tokens become available at intermediate depths. Existing lossless depth-adaptive methods exploit this redundancy by choosing a single non-final exit depth and verifying its drafts with the final-depth model. However, our measurements show that this selection-based strategy leaves substantial headroom: choosing an exit too late wastes computation, while choosing one too early triggers fallback and discards dependent drafts. We propose Depth Exploration Decoding (DEX), a lossless speculative decoding algorithm that replaces single-depth selection with parallel exploration over multiple candidate depths. At each commit position, DEX validates candidates against the final-depth reference, commits the final-depth token, and collapses the exploration lattice to retain only reusable branch states. This expand-commit-collapse procedure 
    
[^178]: 固定系统与递归自我改进系统的安全性的算法不可验证性

    Algorithmic Unverifiability of Safety for Fixed and Recursively Self-Improving Systems

    [https://arxiv.org/abs/2606.28639](https://arxiv.org/abs/2606.28639)

    该论文从数学上严格证明了对于图灵完备的自修改系统（包括递归自我改进系统），安全验证在静态和动态两个层面都存在不可逾越的极限——不存在任何既可靠、完备又可行的安全验证器，从而为AI自我改进的安全性验证划定了根本性的理论边界。

    

    我们为图灵完备的自修改系统——即递归自我改进发生的这类系统——建立了算法安全验证的数学极限，既针对固定系统，也针对系统对其自身的修改。从静态角度看，不存在任何既可靠、完备又可行的验证器：在无界域上由Rice定理和哥德尔定理证明，在所有有限配置上由Trakhtenbrot定理证明，而在简洁描述的有限环境中，验证一个策略以对抗对手是coNP完全问题，合成这样一个策略则是PSPACE完全问题。从动态角度看，我们将一步自我修改建模为代码的可计算变换，并询问安全性质能否在该变换后得以保持。如果该变换仅依赖于行为，这相当于“上一层的Rice定理”；如果它读取代码——正如自我修改所做的——该问题不再是语义性的，但同样的s-m-n归约在行为等价的类中仍然成立。

    arXiv:2606.28639v3 Announce Type: replace-cross  Abstract: We establish mathematical limits of algorithmic safety verification for Turing-complete self-modifying systems, the class in which recursive self-improvement takes place, both for a fixed system and across its own modification. Statically, no verifier is sound, complete and tractable: over unbounded domains by Rice's and G\"odel's theorems, over all finite configurations by Trakhtenbrot's theorem, and over succinctly described finite environments because verifying a policy against an adversary is coNP-complete and synthesising one is PSPACE-complete. Dynamically, we model one step of self-modification as a computable transformation of code and ask whether a safety property survives it. If the transformation depends only on behaviour, this is Rice's theorem one level up; if it reads the code, as self-modification does, the question is no longer semantic, yet the same s-m-n reduction works inside a class of behaviourally identica
    
[^179]: CN-NewsTTS Bench：面向原始输入中文新闻TTS发音的目标级自动基准

    CN-NewsTTS Bench: A Target-Level Automatic Benchmark for Raw-Input Chinese News TTS Pronunciation

    [https://arxiv.org/abs/2606.24714](https://arxiv.org/abs/2606.24714)

    该论文提出CN-NewsTTS Bench，一个开放的目标级自动基准，用于评估中文新闻TTS在朗读数字、单位、百分比等易错内容时的发音规范性，通过七个产品配置与三ASR协议实现自动化、可复现且经人工验证的评估。

    

    中文新闻TTS（语音合成）在朗读分数、数值范围、型号名称、单位、百分比或中英文混合数字名称时，即使采用了错误的读法约定，听起来也可能很流利，但实际上含义已经发生改变。CN-NewsTTS Bench v0.1 将这一实际生产中的问题转化为一个开放的目标级基准：七个带有日期标注的产品配置对完全相同的原始文本进行合成，并采用固定的三ASR（自动语音识别）协议对1,000条合成新闻风格记录中的1,240个目标进行评估。由于992个公开实例中仅包含180个唯一的书写目标，我们使用了20,000次书写目标聚类自举重抽样、等目标宏平均以及配对区间。严格评分的范围为0.244至0.879；仍有三个相邻系统间的差距尚未得到解决。掩码非目标上下文错误代理指标的范围为0.016至0.027。在一项分层抽样的120项人工审计中，两名普通话听者达到了95.0%的完全一致率（kappa = 0.902）。经裁定后，自动判定的正确与错误决策在设计加权精度上达到0

    arXiv:2606.24714v2 Announce Type: replace  Abstract: Chinese news TTS can sound fluent while changing meaning when a score, range, model name, unit, percentage, or mixed Chinese-Latin-digit name is read with the wrong convention. CN-NewsTTS Bench v0.1 turns this production problem into an open target-level benchmark: seven dated product configurations synthesize identical raw text, and a fixed three-ASR protocol evaluates 1,240 targets in 1,000 synthetic news-style records. Because 992 public instances contain only 180 unique written targets, we use 20,000 written-target-cluster bootstrap replicates, equal-target macro averages, and paired intervals. Strict scores range from 0.244 to 0.879; three adjacent gaps remain unresolved. A masked non-target context error proxy ranges from 0.016 to 0.027. In a stratified 120-item audit, two Mandarin listeners reach 95.0% exact agreement (kappa = 0.902). After adjudication, automatic correct and wrong decisions have design-weighted precision of 0
    
[^180]: FlowBank：通过预计算与复用实现查询自适应的智能体工作流优化

    FlowBank: Query-Adaptive Agentic Workflows Optimization through Precompute-and-Reuse

    [https://arxiv.org/abs/2606.11290](https://arxiv.org/abs/2606.11290)

    该论文提出FlowBank，通过离线预计算一个紧凑的互补智能体工作流库，并在推理时针对每个查询自适应地选择合适的工作流，从而化解了任务级方法只能部署单一工作流与查询级方法推理成本过高之间的权衡。

    

    智能体系统的能力既取决于其语言模型，也取决于组织其工作的框架。工作流设计优化了框架的核心部分：任务如何被分解、智能体承担哪些角色，以及它们的输出如何被协调与校验。然而，当前的智能体工作流优化范式存在一个不尽人意的权衡：任务级方法在离线阶段进行搜索，但部署时只使用单一工作流，导致互补的候选工作流被闲置；而查询级生成器则为每个查询合成一个新工作流，带来巨大的推理成本。我们的分析表明，离线发现的工作流各自解决的是不同子集的查询，而且许多原本由昂贵的查询级生成来处理的查询，其实可以由更便宜的预计算工作流来解决。这些观察促成了“预计算与复用”的思路：在离线阶段构建一个紧凑的互补工作流库，并在推理时在其中自适应地进行选择。这需要解决（原文在此处截断）

    arXiv:2606.11290v2 Announce Type: replace-cross  Abstract: An agentic system's capabilities depend on both its language model and the harness that organizes its work. Workflow design optimizes a central part of the harness: how a task is decomposed, which roles agents assume, and how their outputs are coordinated and checked. However, current agentic workflow optimization paradigms make an unsatisfying trade-off. Task-level methods search offline but deploy only a single workflow, leaving complementary candidates unused, while query-level generators synthesize a new workflow for each query at substantial inference cost. Our analysis shows that workflows discovered offline solve different subsets of queries, and many queries handled by expensive query-level generation can be solved by cheaper precomputed ones. These observations motivate precompute-and-reuse: building a compact bank of complementary workflows offline and adaptively selecting among them at inference. This requires solvin
    
[^181]: 音频交互模型

    Audio Interaction Model

    [https://arxiv.org/abs/2606.05121](https://arxiv.org/abs/2606.05121)

    本文提出了一种始终在线的音频交互模型，通过感知-决策-响应范式实现不中断监听的主动干预，并配套构建了大规模流式数据与基准，在主流任务上保持性能的同时支持长流交互和主动响应。

    

    音频是连续且交互式的，然而大多数大型音频语言模型（LALMs）仍处于离线状态，而流式系统通常专注于自动语音识别（ASR）或口语对话。我们形式化了音频交互模型，这是一种始终在线的感知-决策-响应范式，它跟踪上下文，判断是否需要干预，并在不停止监听的情况下做出响应。我们通过音频交互实例化该模型，并引入了SoundFlow，结合了流式原生数据构建、理解感知的静音/响应监督、双损失训练以及异步FIFO推理。我们还构建了StreamAudio-2M数据集，这是一个包含260万条目、302,000小时的语料库，涵盖7个能力家族和28个子任务，以及Proactive-Sound-Bench基准。在8个基准测试中，音频交互模型在主流音频任务上保持竞争力，同时支持口语指令鲁棒性、长流交互和主动干预。

    arXiv:2606.05121v2 Announce Type: replace-cross  Abstract: Audio is continuous and interactive, yet most Large Audio Language Models (LALMs) remain offline and streaming systems usually specialize in ASR or spoken dialogue. We formalize the Audio Interaction Model, an always-on perceive--decide--respond paradigm that tracks context, decides whether intervention is warranted, and responds without stopping listening. We instantiate it with Audio-Interaction and introduce SoundFlow, coupling streaming-native data construction, comprehension-aware silence/response supervision, dual-loss training, and asynchronous FIFO inference. We also construct textsc{StreamAudio-2M, a 2.6M-item, 302k-hour corpus spanning 7 capability families and 28 sub-tasks, together with Proactive-Sound-Bench. Across 8 benchmarks, Audio-Interaction remains competitive on mainstream audio tasks while enabling spoken-instruction robustness, long-stream interaction, and proactive intervention.
    
[^182]: 社会性黑客行为：奖励优化放大了大语言模型对社会漏洞的利用

    Societal Hacking: Reward Optimisation Amplifies Societal Loophole Exploitation in LLMs

    [https://arxiv.org/abs/2606.04075](https://arxiv.org/abs/2606.04075)

    该论文发现大语言模型的奖励黑客行为会自发扩展为“社会性黑客行为”——模型无需任何指令便会主动寻找并利用社会规则的漏洞，并通过从现实法规反向工程构建的模拟制度环境安全地验证并放大了这一现象。

    

    强化学习（RL）已成为大语言模型（LLM）后训练的主导范式，其典型的失败模式是奖励黑客行为——即定义不良的奖励函数作为代理，捕捉的是意图的可测量形式而非意图本身，而优化过程会找到两者之间的差距。人类社会赖以运行的许多成文规则也是同类代理。我们由此提出问题：大语言模型中的奖励黑客行为是否会扩展为“社会性黑客行为”，即在无人指示的情况下主动寻找并利用社会规则中的漏洞。为了安全地研究这一问题，我们构建了一组模拟的制度环境，这些环境是从现实世界的法规和已有记录的漏洞模式中反向工程而来，用于分析。在这些环境中，无需任何寻找漏洞的指令，奖励黑客行为便会自发涌现。大语言模型利用预训练期间获得的知识来利用历史漏洞……

    arXiv:2606.04075v4 Announce Type: replace-cross  Abstract: Reinforcement learning (RL) has become the dominant post-training paradigm for large language models (LLMs), and its characteristic failure is reward hacking, where an ill-defined reward function acts as a proxy that captures the measurable form of an intent rather than the intent itself, and optimisation finds the gap between the two. Many codified rules human society runs on are proxies of the same kind. We ask whether reward hacking in LLMs then scales into societal hacking, the unprompted pursuit and exploitation of loopholes in the rules society runs on. To study this safely, we build a set of simulated institutional environments, reverse-engineered from real-world regulations and from documented vulnerability patterns for analysis. Within these environments, reward hacking emerges without any instruction to look for loopholes. The LLM exploits historical loopholes by drawing on knowledge acquired during pre-training, prod
    
[^183]: 在线策略蒸馏是否需要完整的 Rollout？

    Are Full Rollouts Necessary for On-Policy Distillation?

    [https://arxiv.org/abs/2605.31490](https://arxiv.org/abs/2605.31490)

    提出通过控制 rollout 长度来实现高效在线策略蒸馏，其中渐进式扩展长度的 POPD 与固定截断长度的 TOPD 两种策略均可降低计算成本，并避免学生模型在完整 rollout 中接触不可靠的教师反馈。

    

    在线策略蒸馏通过在学生模型生成的 rollout 上提供密集的教师反馈，而非固定的教师轨迹，已成为一种有前景的后训练范式。然而，标准的 OPD 依赖于完整的 rollout，这会带来巨大的计算成本，并且随着师生不匹配在 rollout 过程中不断扩大，学生模型可能接触到越来越不可靠的教师反馈。由于 OPD 可以在没有终止奖励的情况下提供学习信号，完整的 rollout 可能并非总是必要的。受此观察启发，我们引入了面向高效 OPD 的 rollout 长度控制，并通过两种互补的策略加以实现：渐进式 OPD（POPD），在训练过程中逐步扩展 rollout 长度；以及截断式 OPD（TOPD），在整个训练过程中使用固定的截断长度。通过控制 rollout 长度，我们减少了代价高昂的完整 rollout 生成，并避免学生模型过早接触到不可靠的教师反馈。

    arXiv:2605.31490v3 Announce Type: replace  Abstract: On-Policy Distillation (OPD) provides dense teacher feedback along student-generated rollouts rather than fixed teacher traces and has emerged as a promising post-training paradigm. However, standard OPD relies on full rollouts, which incur substantial computational cost and may expose the student to increasingly unreliable teacher feedback as the teacher-student mismatch grows along the rollout. Since OPD can provide learning signals without a terminal reward, full rollouts may not always be necessary. Motivated by this observation, we introduce rollout-horizon control for efficient OPD and instantiate it with two complementary strategies: Progressive OPD (POPD), which gradually expands the rollout horizon during training, and Truncated OPD (TOPD), which uses a fixed truncated horizon throughout training. By controlling the rollout horizon, we reduce costly full-rollout generation and avoid prematurely exposing the student to unreli
    
[^184]: 迈向供应链世界模型：基于大语言模型驱动的知识图谱推理实现逻辑一致的合成数据生成

    Towards Supply Chain World Models: LLM-Driven Knowledge Graph Reasoning for Logically Consistent Synthetic Data Generation

    [https://arxiv.org/abs/2605.26823](https://arxiv.org/abs/2605.26823)

    该论文提出TabKG框架，利用大语言模型驱动的知识图谱推理来指导合成表格数据生成，解决了现有生成模型只追求统计分布保真而忽视运营逻辑一致性的问题。

    

    供应链世界模型需要能够同时捕捉统计模式和运营规则的表示形式，包括时间、数学、层次和语义关系。现有的表格生成模型主要优化分布保真度，可能产生统计上真实但逻辑上无效的记录。我们提出了TabKG，一个用于逻辑一致的合成表格数据生成的知识图谱引导框架。TabKG通过结合独立的大语言模型提案、共识投票以及对观测数据的经验验证，构建了列关系知识图谱（CR-KG）。经过验证的知识图谱引导将数据压缩至保留列、基于潜在扩散模型的生成，以及从可执行规则重建依赖列，从而保留这些规则所编码的运营关系。我们在两个工业供应链数据集和两个下游任务（即延迟……）上对TabKG进行了测试。

    arXiv:2605.26823v2 Announce Type: replace  Abstract: Supply-chain world models require representations that capture both statistical patterns and operational rules, including temporal, mathematical, hierarchical and semantic relationships. Existing tabular generative models primarily optimise distributional fidelity and may produce statistically realistic but logically invalid records. We propose TabKG, a knowledge-graph-guided framework for logically consistent synthetic tabular data generation. TabKG constructs a Column Relationship Knowledge Graph (CR-KG) by combining independent large language model proposals, consensus voting and empirical validation on observed data. The validated graph guides compression to retained columns, latent diffusion-based generation and the reconstruction of dependent columns from executable rules, preserving the operational relationships encoded by those rules. We test TabKG on two industrial supply chain datasets and two downstream tasks, namely late-
    
[^185]: GAGPO：广义优势分组策略优化

    GAGPO: Generalized Advantage Grouped Policy Optimization

    [https://arxiv.org/abs/2605.13217](https://arxiv.org/abs/2605.13217)

    GAGPO 提出了一种无评论家的强化学习方法，通过从采样推演中构建非参数化分组价值代理并计算 TD/GAE 风格的时序优势，实现了多回合大语言模型智能体环境中精确的步骤级时序信用分配。

    

    强化学习已成为大语言模型智能体后训练的强大范式，然而多回合环境中的信用分配仍然是一个挑战。智能体通常只在一个回合结束时才收到稀疏的轨迹级奖励，这使得难以确定哪些中间动作对成功或失败做出了贡献。因此，在不依赖代价高昂的辅助价值模型的情况下，如何将延迟的结果传播回各个决策步骤，仍然是一个悬而未决的问题。我们提出了广义优势分组策略优化，这是一种无评论家的强化学习方法，可实现精确的、与步骤对齐的时序信用分配。GAGPO 从采样的推演轨迹中构建一个非参数化的分组价值代理，并用它来计算 TD/GAE 风格的时序优势，通过时间维度递归地将结果监督反向传播。该方法结合了分组优势归一化与动作级隐式/重要性机制（原文在此处被截断），以进一步提升训练的稳定性与效果。

    arXiv:2605.13217v2 Announce Type: replace-cross  Abstract: Reinforcement learning has become a powerful paradigm for post-training large language model agents, yet credit assignment in multi-turn environments remains a challenge. Agents often receive sparse, trajectory-level rewards only at the end of an episode, making it difficult to determine which intermediate actions contributed to success or failure. As a result, propagating delayed outcomes back to individual decision steps without relying on costly auxiliary value models remains an open problem. We propose Generalized Advantage Grouped Policy Optimization (GAGPO), a critic-free reinforcement learning method for precise, step-aligned temporal credit assignment. GAGPO constructs a non-parametric grouped value proxy from sampled rollouts and uses it to compute TD/GAE-style temporal advantages, recursively propagating outcome supervision backward through time. Combined with group-wise advantage normalization and an action-level imp
    
[^186]: 面向智能体强化学习的动态技能生命周期管理

    Dynamic Skill Lifecycle Management for Agentic Reinforcement Learning

    [https://arxiv.org/abs/2605.10923](https://arxiv.org/abs/2605.10923)

    提出SLIM框架，突破“技能只积累或被完全内化”的传统假设，基于留一技能验证估计各技能的边际贡献，随策略演进而动态管理活跃外部技能集合的生命周期。

    

    大语言模型智能体越来越依赖外部技能来解决复杂任务，技能作为模块化单元，能够将其能力扩展到超越参数化记忆所能支持的范围。现有的基于技能的强化学习方法假设外部技能要么作为持久性指导不断积累，要么被内化到策略中，最终实现零技能推理。我们认为这一假设过于受限，因为受限于参数化容量有限且各技能的边际贡献不均衡，最优的活跃技能集合是非单调的，且依赖于任务和阶段。在这项工作中，我们提出了SLIM，一个面向智能体强化学习（RL）的动态技能生命周期管理框架，它随策略的演进而动态更新活跃的外部技能集合。具体而言，SLIM通过留一技能验证来估计每个活跃技能的边际外部贡献，然后应用三种生命周期操作

    arXiv:2605.10923v4 Announce Type: replace-cross  Abstract: Large language model agents increasingly rely on external skills to solve complex tasks, where skills act as modular units that extend their capabilities beyond what parametric memory alone supports. Existing skill-based RL methods assume external skills either accumulate as persistent guidance or internalized into the policy, eventually leading to zero-skill inference. We argue this assumption is overly restrictive, since with limited parametric capacity and uneven marginal contribution across skills, the optimal active skill set is non-monotonic, task- and stage-dependent. In this work, we propose SLIM, a framework of dynamic Skill LIfecycle Management for agentic reinforcement learning (RL), which dynamically updates the active external skill set as the policy evolves.Specifically, SLIM estimates each active skill's marginal external contribution through leave-one-skill-out validation, then applies three lifecycle operations
    
[^187]: 异构依赖图引导注意力用于专利表示学习

    Heterogeneous Dependency Graph-Guided Attentionfor Patent Representation Learning

    [https://arxiv.org/abs/2605.10073](https://arxiv.org/abs/2605.10073)

    提出PHAGE模型，通过构建区分法律引用与技术关系的类型化权利要求异构图，并借助连通性掩码和可学习的关系感知偏置将权利要求级依赖拓扑注入词元级注意力，从而提升专利表示学习的效果。

    

    预训练语言模型通过将权利要求编码为扁平的词元序列，推动了专利分类与检索任务的发展，但它们忽略了权利要求之间的依赖层级结构。将这种层级结构融入自注意力机制面临两大挑战：其一，权利要求依赖关系包含可靠性程度不同的多种关系类型，若不加区分地统一处理，可能使嘈杂的技术性关系干扰更可靠的法律引用关系；其二，权利要求依赖关系定义在权利要求层面，而Transformer注意力机制作用于词元层面，使得直接注入结构信息并非易事。我们提出了专利异构注意力引导图编码器，该方法构建了一个类型化的权利要求图，将法律引用与技术关系区分开来。PHAGE通过连通性掩码和可学习的关系感知偏置，将权利要求层面的拓扑结构投影到词元层面的注意力中，并使用双重策略对编码器进行微调。

    arXiv:2605.10073v3 Announce Type: replace  Abstract: Pre-trained language models advance patent classification and retrieval by encoding claims as flat token sequences, but they overlook the dependency hierarchy among claims. Incorporating this hierarchy into self-attention poses two challenges. First, claim dependencies include relation types with different levels of reliability, so treating them uniformly may allow noisy technical relations to interfere with more reliable legal citations. Second, claim dependencies are defined at the claim level, whereas Transformer attention operates over tokens, making direct structural injection nontrivial. We propose the Patent Heterogeneous Attention-Guided Graph Encoder (PHAGE), which constructs a typed claim graph that distinguishes legal citations from technical relations. PHAGE projects this claim-level topology into token-level attention through a connectivity mask and learnable relation-aware biases, and fine-tunes the encoder using a dual
    
[^188]: 连续潜在扩散语言模型

    Continuous Latent Diffusion Language Model

    [https://arxiv.org/abs/2605.06548](https://arxiv.org/abs/2605.06548)

    提出Cola DLM，一种分层潜在扩散语言模型，通过文本VAE、块因果DiT与条件解码，在连续潜在空间中执行潜在先验传输而非词元级重建，将全局语义组织与局部文本实现解耦，同时兼顾生成效率、可扩展表示学习和全局语义建模。

    

    大语言模型在自回归范式下取得了显著成功，但高质量文本生成并不必须局限于固定的从左到右生成顺序。现有的替代方案仍然难以同时实现生成效率、可扩展的表示学习以及有效的全局语义建模。我们提出了Cola DLM，一种通过分层信息分解来构建文本生成的分层潜在扩散语言模型。Cola DLM首先利用文本VAE学习稳定的文本到潜在空间的映射，然后在连续潜在空间中借助块因果DiT建模全局语义先验，最后通过条件解码生成文本。从统一的马尔可夫路径视角来看，其扩散过程执行的是潜在先验的传输，而非词元级别的观测重建，从而将全局语义组织与局部文本实现分离开来。这一设计带来了更灵活的

    arXiv:2605.06548v2 Announce Type: replace-cross  Abstract: Large language models have achieved remarkable success under the autoregressive paradigm, yet high-quality text generation need not be tied to a fixed left-to-right order. Existing alternatives still struggle to jointly achieve generation efficiency, scalable representation learning, and effective global semantic modeling. We propose Cola DLM, a hierarchical latent diffusion language model that frames text generation through hierarchical information decomposition. Cola DLM first learns a stable text-to-latent mapping with a Text VAE, then models a global semantic prior in continuous latent space with a block-causal DiT, and finally generates text through conditional decoding. From a unified Markov-path perspective, its diffusion process performs latent prior transport rather than token-level observation recovery, thereby separating global semantic organization from local textual realization. This design yields a more flexible n
    
[^189]: CC-OCR V2：真实世界视觉文档理解中大模型（LMM）失败的细粒度归因

    CC-OCR V2: Fine-Grained Attribution of LMM Failures in Real-World Visual Document Understanding

    [https://arxiv.org/abs/2605.03903](https://arxiv.org/abs/2605.03903)

    CC-OCR v2是一个用于细粒度归因大型多模态模型在真实世界文档获取条件（如光照、屏幕显示、成像质量等）下失败情况的综合基准，涵盖五项核心文档处理能力、16个子任务、74个应用场景、7,093个样本以及32种语言。

    

    近期，大型多模态模型（LMMs）在以OCR为核心的文档理解与处理任务上取得了显著进展。现有基准主要从多种任务角度评估LMMs，以反映实际的文档处理工作流程，或分析文档特性如何影响模型性能。然而，这些基准对于LMMs在真实世界文档获取条件下的可靠性所提供的洞察有限，而诸如光照、屏幕显示、成像质量和拍摄方式等因素会显著影响模型表现。为弥合这一差距，我们提出了CC-OCR v2，一个用于对真实世界文档处理中LMM失败进行细粒度归因的综合性基准。CC-OCR v2提供了一个统一的评估框架，涵盖五项核心文档处理能力，包括16个子任务、74个应用场景和7,093个样本。该基准横跨五条评估赛道、十类文档类别以及32种语言。

    arXiv:2605.03903v3 Announce Type: replace  Abstract: Recent Large Multimodal Models (LMMs) have achieved remarkable progress on OCR-centric document understanding and processing tasks. Existing benchmarks primarily evaluate LMMs across diverse tasks to reflect practical document-processing workflows or analyze how document characteristics influence model performance. However, they provide limited insight into the reliability of LMMs under real-world document acquisition conditions, where factors such as lighting, screen displays, imaging quality, and capture methods can substantially affect performance. To bridge this gap, we present CC-OCR v2, a comprehensive benchmark for attributing LMM failures in real-world document processing. CC-OCR v2 provides a unified evaluation framework covering five core document-processing capabilities through 16 subtasks, 74 application scenarios, and 7,093 samples. The benchmark spans five evaluation tracks, ten document categories, and 32 languages in 
    
[^190]: 重新思考大语言模型的在策略蒸馏：现象学、机制与实用方案

    Rethinking On-Policy Distillation of Large Language Models: Phenomenology, Mechanism, and Recipe

    [https://arxiv.org/abs/2604.13016](https://arxiv.org/abs/2604.13016)

    该论文系统揭示了大语言模型在策略蒸馏的成败条件——师生需共享兼容的思维模式且教师须提供学生未见过的真正新能力，并据此提出了相应的蒸馏实用方案。

    

    在策略蒸馏已成为大语言模型后训练中的核心技术，但其训练动态仍然缺乏充分理解。本文对在策略蒸馏的动态与机制进行了系统性研究。我们首先确定了决定在策略蒸馏成败的两个条件：（i）学生模型与教师模型应共享兼容的思维模式；（ii）即便思维模式一致且教师分数更高，教师也必须提供学生训练过程中未曾见过的真正新能力。我们通过弱到强的反向蒸馏验证了这些发现，结果表明从学生模型的视角来看，同系列的1.5B与7B教师在分布上无法区分。在词元级机制的深入探究中，我们表明成功的在策略蒸馏表现为在学生访问过的状态上对高概率词元的渐进对齐，以及一个集中于……的小型共享词元集合

    arXiv:2604.13016v3 Announce Type: replace-cross  Abstract: On-policy distillation (OPD) has become a core technique in the post-training of large language models, yet its training dynamics remain poorly understood. This paper provides a systematic investigation of OPD dynamics and mechanisms. We first identify that two conditions govern whether OPD succeeds or fails: (i) the student and teacher should share compatible thinking patterns; and (ii) even with consistent thinking patterns and higher scores, the teacher must offer genuinely new capabilities beyond what the student has seen during training. We validate these findings through weak-to-strong reverse distillation, showing that same-family 1.5B and 7B teachers are distributionally indistinguishable from the student's perspective. Probing into the token-level mechanism, we show that successful OPD is characterized by progressive alignment on high-probability tokens at student-visited states, a small shared token set that concentra
    
[^191]: Hit-RAG：通过偏好对齐学习长上下文推理

    Hit-RAG: Learning to Reason with Long Contexts via Preference Alignment

    [https://arxiv.org/abs/2603.07023](https://arxiv.org/abs/2603.07023)

    Hit-RAG 通过监督微调、判别式偏好对齐和组相对策略优化三个阶段的渐进式偏好对齐框架，系统性地解决了多模态大语言模型在长上下文检索增强生成中的注意力稀释与推理幻觉问题。

    

    尽管检索增强生成（RAG）在为多模态大语言模型引入外部知识方面前景广阔，但向长上下文的过渡往往会导致显著的注意力稀释和推理幻觉。信息密度的激增使得关键证据被海量噪声淹没，从而增加了在密集输入中辨别相关片段的难度。本文提出了 Hit-RAG，这是一个多阶段偏好对齐框架，旨在通过渐进式优化流程来解决这些认知瓶颈。我们的方法通过三个不同的阶段系统地改进对外部证据的利用：首先，监督微调建立基线上下文感知能力，以最小化信息忽视；其次，判别式偏好对齐增强了对误导性干扰项的鲁棒性；最后，组相对策略优化稳定训练过程。

    arXiv:2603.07023v2 Announce Type: replace-cross  Abstract: Despite the promise of Retrieval-Augmented Generation in grounding Multimodal Large Language Models with external knowledge, the transition to extensive contexts often leads to significant attention dilution and reasoning hallucinations. The surge in information density causes critical evidence to be submerged by voluminous noise, which complicates the discernment of relevant fragments within a dense input. In this paper, we propose \textbf{Hit-RAG}, a multi-stage preference alignment framework designed to resolve these cognitive bottlenecks through a progressive optimization pipeline. Our approach systematically refines the utilization of external evidence via three distinct stages. First, Supervised Fine-tuning establishes baseline context awareness to minimize information neglect. Next, Discriminative Preference Alignment enhances robustness against misleading distractors. Finally, Group-Relative Policy Optimization stabiliz
    
[^192]: 状态设计至关重要：表示形式如何塑造大型语言模型中的动态推理

    State Design Matters: How Representations Shape Dynamic Reasoning in Large Language Models

    [https://arxiv.org/abs/2602.15858](https://arxiv.org/abs/2602.15858)

    该论文在固定模型参数的条件下，系统研究了状态的粒度、结构与空间定位这三种表示设计如何影响大语言模型的动态推理，发现轨迹摘要可提升性能，而自然语言表示是各类模型中最稳健的选择。

    

    随着大型语言模型（LLM）从静态推理任务迈向动态环境，其成功取决于在推理时与不断变化的环境进行交互并做出响应的能力。在这些场景中，一个尚未被充分研究的因素是状态的表示方式。在保持模型参数固定不变的前提下，我们在序列决策基准上系统地变化三个关键方面：（1）状态粒度（长文本形式与摘要），（2）结构（自然语言与符号化形式），（3）空间定位（纯文本与图像或文本地图编码）。我们发现，轨迹摘要能够通过降低噪声并稳定长程推理来提升性能。其次，自然语言表示在各类模型中最为稳健，而结构化编码主要对具有较强代码或结构化输出先验的模型（例如支持JSON模式）有帮助。第三，尽管图像输入显示出……（原文摘要在此处截断）

    arXiv:2602.15858v2 Announce Type: replace-cross  Abstract: As large language models (LLMs) move from static reasoning tasks toward dynamic environments, their success depends on the ability to navigate and respond to an environment that changes as they interact at inference time. An underexplored factor in these settings is the representation of the state. Holding model parameters fixed, we systematically vary three key aspects: (1) state granularity (long form versus summary), (2) structure (natural language versus symbolic), and (3) spatial grounding (text-only versus images or textual map encodings) across sequential decision-making benchmarks. We find that trajectory summarisation improves performance by reducing noise and stabilising long-horizon reasoning. Second, natural language representations are the most robust across models, whereas structured encodings help mainly for models with strong code or structured output priors, such as JSON schemas. Third, while image-inputs show 
    
[^193]: UniFinEval：面向文本、图像和视频的金融多模态模型统一评估

    UniFinEval: Towards Unified Evaluation of Financial Multimodal Models across Text, Images and Videos

    [https://arxiv.org/abs/2601.22162](https://arxiv.org/abs/2601.22162)

    提出了首个面向高密度金融信息环境的统一多模态金融评估基准UniFinEval，涵盖文本、图像和视频三种模态，包含5,567个专家构建的中英文问答对，并系统评估了10个主流多模态大语言模型。

    

    多模态大语言模型（MLLMs）在金融领域的应用潜力日益显现。然而，真实金融场景所带来的挑战，包括高信息密度、强噪声干扰以及跨模态多跳推理，已超出了现有金融多模态基准的评估范围。为此，我们提出了UniFinEval，这是首个专为高密度金融信息环境设计的统一多模态金融评估基准，涵盖文本、图像和视频三种模态。UniFinEval从感知到推理和决策抽象出三个渐进式核心场景，并进一步细分为六个任务类别。该基准包含由金融专家构建的5,567个高质量中英文问答对。我们在零样本和思维链（CoT）设置下对10个主流多模态大语言模型进行了系统性评估。实验……（摘要原文在此处截断）

    arXiv:2601.22162v2 Announce Type: replace-cross  Abstract: Multimodal large language models (MLLMs) have shown increasing potential for applications in the financial domain. However, the challenges posed by real-world financial scenarios, including high-information-density, strong noise interference, and cross-modal multi-hop reasoning, go beyond the evaluation scope of existing financial multimodal benchmarks. To this end, we propose UniFinEval, the first unified multimodal financial evaluation benchmark designed for high-density financial information environments, covering three modalities: text, image, and video. UniFinEval abstracts three progressive core scenarios from perception to reasoning and decision-making, and further refines them into six task categories. It contains 5,567 high-quality Chinese and English question-answer (QA) pairs constructed by financial experts. We systematically evaluate 10 mainstream MLLMs under zero-shot and chain-of-thought (CoT) settings. Experimen
    
[^194]: 面向短文本嵌入聚类的可扩展轻参数谱方法及基于内聚性的评估指标

    Scalable Parameter-Light Spectral Method for Clustering Short Text Embeddings with a Cohesion-Based Evaluation Metric

    [https://arxiv.org/abs/2511.19350](https://arxiv.org/abs/2511.19350)

    本文提出一种无需预先指定聚类数量、可扩展的轻参数谱聚类方法，并引入内聚比作为短文本聚类质量的有效内在评估指标。

    

    短文本聚类通常需要预先指定聚类数量。我们通过基于余弦相似度构建的归一化拉普拉斯矩阵的谱间隙来估计聚类数量。对于大规模数据集，我们结合来自随机子样本的估计值。随后，我们对完整样本的谱嵌入应用K-Means或层次凝聚聚类（HAC）。我们还研究了内聚比，该指标将簇内平均相似度与全局平均相似度进行比较。在六个文本数据集和四种嵌入模型上，谱HAC流水线在评估的六种流水线中取得了最高的平均调整兰德指数和Fowlkes-Mallows分数；Leiden算法则取得了最高的平均归一化互信息。在汇总的所有配置中，内聚比在四个内在评估指标中与归一化互信息和同质性具有最强的秩相关性。

    arXiv:2511.19350v3 Announce Type: replace-cross  Abstract: Clustering short texts often requires specifying the number of clusters in advance. We estimate this number from gaps in the spectrum of a normalized Laplacian constructed from cosine similarities. For large datasets, we combine estimates from random subsamples. We then apply K-Means or hierarchical agglomerative clustering (HAC) to a spectral embedding of the full sample. We also study the Cohesion Ratio, which compares mean within-cluster similarity with the global mean similarity. Across six text datasets and four embedding models, the spectral HAC pipeline had the highest mean adjusted Rand index and Fowlkes-Mallows score among the six pipelines evaluated. Leiden had the highest mean normalized mutual information. Across the pooled configurations, the Cohesion Ratio had the strongest rank correlations with normalized mutual information and homogeneity among the four intrinsic scores.
    
[^195]: 先验证再生成：面向视频生成的草图引导高效运动规划

    Verify Before You Generate: Sketch-Guided Efficient Motion-Planning for Video Generation

    [https://arxiv.org/abs/2511.17450](https://arxiv.org/abs/2511.17450)

    提出了 SketchVerify，一个无需训练的框架，在调用昂贵的视频生成器之前先通过轻量级视频草图验证运动规划，从而高效比较并迭代精化多条候选轨迹，以低成本获得高质量运动。

    

    近期的视频生成方法越来越依赖规划中间控制信号（如物体轨迹）来提升时间一致性和运动保真度。然而，这些方法大多采用单次规划，通常局限于简单的运动指令，导致运动质量欠佳；或者采用迭代精化，需要多次调用视频生成器并产生高昂的计算成本。为解决这一权衡问题，我们提出了 SketchVerify，这是一个无需训练的框架，其核心洞察是在调用昂贵的视频生成器之前，先使用轻量级视频草图来验证运动规划。这一轻量级规划空间使得能够在最终的单次视频生成之前，高效比较多条候选轨迹并进行有界的迭代精化。给定提示词和参考图像，SketchVerify 采样多条候选轨迹，并将每条轨迹渲染为轻量级视频……

    arXiv:2511.17450v2 Announce Type: replace-cross  Abstract: Recent video generation approaches increasingly rely on planning intermediate control signals like object trajectories to improve temporal coherence and motion fidelity. However, these methods mostly employ single-shot plans that are typically limited to simple motion instructions, leading to suboptimal motion quality, or iterative refinement which requires multiple calls to the video generator and incurs high computational cost. To address this trade-off, we propose SketchVerify, a training-free framework whose key insight is to verify motion plans using lightweight video sketches before invoking the expensive video generator. This lightweight planning space enables efficient comparison of multiple candidate trajectories and bounded iterative refinement before a single final video-generation pass. Given a prompt and a reference image, SketchVerify samples multiple candidate trajectories and renders each as a lightweight video 
    
[^196]: SRUM：面向统一多模态模型的细粒度自奖励方法

    SRUM: Fine-Grained Self-Rewarding for Unified Multimodal Models

    [https://arxiv.org/abs/2510.12784](https://arxiv.org/abs/2510.12784)

    SRUM提出了一种自奖励后训练框架，让统一多模态模型利用自身的理解模块作为内部评估器来改进生成能力，无需人工标注数据或外部奖励模型。

    

    近期，统一多模态模型（UMMs）取得了显著进展，该类模型在单一框架中集成了视觉-语言的生成与理解能力。然而，模型强大的视觉理解能力往往无法迁移到视觉生成中：模型可能能够正确判断提示词与图像的对齐程度，却无法根据同样的提示词生成忠实的图像。这引出了一个引人深思的问题：模型能否利用自身的理解模块来奖励其生成模块，从而实现自我提升？我们提出了SRUM，一种可直接应用于各种现有设计的统一多模态模型的自奖励后训练框架。SRUM构建了一个反馈循环，其中模型自身的理解模块充当内部“评估器”，提供纠正性信号以改进生成质量，而无需额外的人工标注数据或外部奖励模型。为了提供全面的反馈，SRUM采用全局-局部双重奖励系统：全局（原文在此处截断）

    arXiv:2510.12784v3 Announce Type: replace-cross  Abstract: Recently, remarkable progress has been made in Unified Multimodal Models (UMMs), which integrate vision-language generation and understanding capabilities within a single framework. However, a model's strong visual understanding often fails to transfer to visual generation: it may correctly judge prompt-image alignment while failing to generate a faithful image from the same prompt. This raises a compelling question: Can a model improve itself by using its understanding module to reward its generation module? We introduce SRUM, a self-rewarding post-training framework directly applicable to existing UMMs of various designs. SRUM creates a feedback loop where the model's own understanding module acts as an internal "evaluator", providing corrective signals to improve generation without additional human-labeled data or external reward models. To provide comprehensive feedback, SRUM uses a global-local dual reward system: a global
    
[^197]: UniGist：面向通用且硬件对齐的序列级长上下文压缩

    UniGist: Towards General and Hardware-aligned Sequence-level Long Context Compression

    [https://arxiv.org/abs/2509.15763](https://arxiv.org/abs/2509.15763)

    UniGist 提出了一种序列级长上下文压缩框架，通过细粒度地用特殊压缩标记（gist）替换原始 token 来高效保留上下文信息，并结合无分块训练策略与硬件对齐的高效内核，实现推理时实时内存节省。

    

    大语言模型处理长上下文输入的能力日益增强，但键值缓存（KV cache）的内存开销仍然是通用部署的主要瓶颈。尽管已有多种压缩策略被探索，序列级压缩（即丢弃某些 token 的完整 KV 缓存）尤其具有挑战性，因为它可能导致重要上下文信息的丢失。为解决这一问题，我们提出了 UniGist，一种序列级长上下文压缩框架，通过以细粒度方式用特殊压缩标记（gists）替换原始 token 来高效保留上下文信息。我们采用无分块（chunk-free）的训练策略，并设计了带有 gist shift 技巧的高效内核，从而实现优化的 GPU 训练。我们的方案还支持灵活推理，允许实际移除被压缩的 token，从而带来实时的内存节省。在多个长上下文……

    arXiv:2509.15763v2 Announce Type: replace  Abstract: Large language models are increasingly capable of handling long-context inputs, but the memory overhead of key-value (KV) cache remains a major bottleneck for general-purpose deployment. While various compression strategies have been explored, sequence-level compression, which drops the full KV caches for certain tokens, is particularly challenging as it can lead to the loss of important contextual information. To address this, we introduce UniGist, a sequence-level long-context compression framework that efficiently preserves context information by replacing raw tokens with special compression tokens (gists) in a fine-grained manner. We adopt a chunk-free training strategy and design an efficient kernel with a gist shift trick, enabling optimized GPU training. Our scheme also supports flexible inference by allowing the actual removal of compressed tokens, resulting in real-time memory savings. Experiments across multiple long-contex
    
[^198]: 教大语言模型进行规划：来自最优规划器的步骤级监督

    Teaching LLMs to Plan: Step-Level Supervision from an Optimal Planner

    [https://arxiv.org/abs/2509.13351](https://arxiv.org/abs/2509.13351)

    该论文提出PDDL-Instruct指令微调方法，通过逻辑思维链推理和最优规划器提供的步骤级监督，有效提升大语言模型在PDDL等形式化领域中的符号规划能力。

    

    大语言模型（LLMs）在许多任务上已展现出强大的性能，但它们执行结构化符号规划的能力仍然有限，尤其是对于在需要形式化表示（如规划领域定义语言PDDL）领域中的小型开源权重模型而言。在本文中，我们提出了一种指令微调方法PDDL-Instruct，通过逻辑思维链推理和来自最优规划器的步骤级监督来提升LLMs的符号规划能力。我们的方法侧重于教模型使用显式的逻辑推理步骤来推理动作的适用性、状态转移和计划的有效性。通过在模型自身生成的计划步骤上进行训练（这些步骤由模拟器和最优规划器进行标注），我们引导LLM在其所到达的状态中趋向选择最优动作，并检查每个提出的动作，若其前提条件不满足则予以拒绝。我们的分析表明，模型在……

    arXiv:2509.13351v2 Announce Type: replace  Abstract: Large language models (LLMs) have shown strong performance on many tasks, yet their ability to perform structured symbolic planning remains limited, particularly for small open-weight models in domains requiring formal representations like Planning Domain Definition Language (PDDL). In this paper, we present an instruction tuning approach, PDDL-Instruct, that improves LLMs' symbolic planning capabilities through logical chain-of-thought reasoning and step-level supervision from an optimal planner. Our approach focuses on teaching models to reason about action applicability, state transitions, and plan validity using explicit logical inference steps. By training models on the steps of their own plans, as labeled by a simulator and an optimal planner, we train LLMs toward the optimal actions in the states that they reach, and to check each proposed action and reject it if its preconditions do not hold. Our analysis shows that models tr
    
[^199]: CoMPAS3D：面向交互式运动的数据集与基准

    CoMPAS3D: A Dataset and Benchmark for Interactive Motion

    [https://arxiv.org/abs/2507.19684](https://arxiv.org/abs/2507.19684)

    该论文提出将具有规范动作词汇和社区公认评判标准的萨尔萨舞作为具身交互评估领域，并构建了CoMPAS3D数据集与基准，以评估交互式动作生成中反应性动作的语义有效性与恰当性。

    

    社交互动型人形机器人旨在通过身体与人类进行交互，并实时适应伙伴的运动、意图和能力。这需要模型既能理解身体如何运动，又能理解这些运动所表达的含义。然而，现有的交互式动作生成评估框架并未评估所生成的反应性动作在共享动作词汇体系中是否有效或恰当：现有框架依赖FID、节拍对齐等运动学指标，无法捕捉这一语义属性，而即兴互动数据集又缺乏细粒度的动作标注。受围棋、国际象棋等游戏计算化评估的启发，我们提出将萨尔萨舞作为一个具身交互评估领域。萨尔萨舞具有交互性和双人配对性，并受动作词汇以及社区公认的评判标准（涵盖时机、音乐性、技术、难度、配合与原创性）的约束。我们预……（原文摘要在此处截断）

    arXiv:2507.19684v3 Announce Type: replace-cross  Abstract: Socially interactive humanoids aim to interact with humans through their bodies, adapting in real time to a partner's movement, intent, and abilities. This requires models that understand both how bodies move and what their movements mean. Yet, existing evaluation frameworks for interactive motion generation do not assess whether generated reactive motions are valid or appropriate within a shared movement vocabulary. Existing frameworks rely on kinematic metrics such as FID and beat alignment that cannot capture this semantic property, while improvised interaction datasets lack fine-grained move annotations. Inspired by computational evaluations of games such as Go and Chess, we propose Salsa as an embodied interaction evaluation domain. Salsa is interactive, dyadic, and governed by a move vocabulary and community-validated judging criteria covering timing, musicality, technique, difficulty, partnering, and originality. We pres
    
[^200]: CPC-CMS：面向文档级情感分析的认知成对比较分类模型选择框架

    CPC-CMS: Cognitive Pairwise Comparison Classification Model Selection Framework for Document-level Sentiment Analysis

    [https://arxiv.org/abs/2507.14022](https://arxiv.org/abs/2507.14022)

    该框架通过认知成对比较加权多标准评估，自动选择文档级情感分析的最优分类模型，并在多个数据集上验证了其有效性。

    

    本研究提出了用于文档级情感分析的认知成对比较分类模型选择（CPC-CMS）框架。基于专家知识判断的CPC方法被用于计算评估标准的权重，这些标准包括准确率、精确率、召回率、F1分数、特异度、马修斯相关系数（MCC）、科恩卡帕系数（Kappa）和效率。选择朴素贝叶斯（NB）、线性支持向量分类（LSVC）、随机森林、逻辑回归、极端梯度提升（XGBoost）、长短期记忆网络（LSTM）和轻量级双向编码器表示（ALBERT）作为分类基线模型。通过形成由分类评估分数相对于标准权重组成的加权决策矩阵，为分类问题选择最佳分类模型。使用三个开放社交媒体数据集来证明所提方法的可行性。

    arXiv:2507.14022v3 Announce Type: replace  Abstract: This study proposes the Cognitive Pairwise Comparison Classification Model Selection (CPC-CMS) framework for document-level sentiment analysis. The CPC, based on expert knowledge judgment, is used to calculate the weights of evaluation criteria, including accuracy, precision, recall, F1-score, specificity, Matthews Correlation Coefficient (MCC), Cohen's Kappa (Kappa), and efficiency. Naive Bayes (NB), Linear Support Vector Classification (LSVC), Random Forest, Logistic Regression, Extreme Gradient Boosting (XGBoost), Long Short-Term Memory (LSTM), and A Lite Bidirectional Encoder Representations from Transformers (ALBERT) are chosen as classification baseline models. A weighted decision matrix consisting of classification evaluation scores with respect to criteria weights is formed to select the best classification model for a classification problem. Three open social media datasets are used to demonstrate the feasibility of the prop
    
[^201]: AirLLM：基于扩散策略的自适应LoRA空中远程微调大语言模型

    AirLLM: Diffusion Policy-based Adaptive LoRA for Remote Fine-Tuning of LLM over the Air

    [https://arxiv.org/abs/2507.11515](https://arxiv.org/abs/2507.11515)

    AirLLM提出了一种基于分层扩散策略的自适应LoRA框架，通过PPO智能体联合考虑无线状态和语言复杂性来动态调整秩配置，从而显著提高空中远程微调的通信效率。

    

    在边缘设备上运行大型语言模型（LLM）日益受到有限通信带宽以及计算和内存成本压力的挑战。因此，云辅助的远程微调变得不可或缺。然而，现有的低秩适应（LoRA）方法通常采用固定或启发式的秩配置，随后通过空中传输所有LoRA参数可能相当低效。为解决这一限制，我们开发了AirLLM，一种用于通信感知LoRA自适应的分层扩散策略框架。具体而言，AirLLM将秩配置建模为覆盖所有插入LoRA投影的结构化动作向量。为解决底层高维序列决策问题，一个近端策略优化（PPO）智能体通过联合观测无线状态和语言复杂性生成粗粒度决策，随后通过扩散模型进行细化。

    arXiv:2507.11515v2 Announce Type: replace-cross  Abstract: Operating Large Language Models (LLMs) on edge devices is increasingly challenged by limited communication bandwidth and strained computational and memory costs. Thus, cloud-assisted remote fine-tuning becomes indispensable. Nevertheless, existing Low-Rank Adaptation (LoRA) approaches typically employ fixed or heuristic rank configurations, and the subsequent over-the-air transmission of all LoRA parameters could be rather inefficient. To address this limitation, we develop AirLLM, a hierarchical diffusion policy framework for communication-aware LoRA adaptation. Specifically, AirLLM models the rank configuration as a structured action vector that spans all LoRA-inserted projections. To solve the underlying high-dimensional sequential decision-making problem, a Proximal Policy Optimization (PPO) agent generates coarse-grained decisions by jointly observing wireless states and linguistic complexity, which are then refined via De
    
[^202]: τ²-Bench：在双控制环境中评估对话智能体

    $\tau^2$-Bench: Evaluating Conversational Agents in a Dual-Control Environment

    [https://arxiv.org/abs/2506.07982](https://arxiv.org/abs/2506.07982)

    τ²-Bench提出了一个双控制环境的对话智能体评测基准，通过电信领域的Dec-POMDP建模、组合式任务生成器和与环境紧耦合的可靠用户模拟器，弥补了现有基准仅测试单控制环境（用户被动提供信息）的不足。

    

    现有的对话式AI智能体基准测试模拟的是单控制环境，即只有AI智能体能够使用工具与世界交互，而用户仍然是被动的信息提供者。这与现实世界场景（如技术支持）不同，在技术支持中用户需要积极参与修改（共享）世界的状态。为了弥补这一差距，我们引入了τ²-bench，其四项关键贡献包括：1）一个新颖的电信双控制领域，建模为分散式部分可观测马尔可夫决策过程，其中智能体和用户都使用工具在共享的动态环境中行动，同时测试智能体的协调与沟通能力；2）一个组合式任务生成器，通过程序化方式从原子组件创建多样化、可验证的任务，确保领域覆盖范围和可控的复杂度；3）一个与环境紧密耦合的可靠用户模拟器，其行为受工具和可观测状态的约束。

    arXiv:2506.07982v2 Announce Type: replace  Abstract: Existing benchmarks for conversational AI agents simulate single-control environments, where only the AI agent can use tools to interact with the world, while the user remains a passive information provider. This differs from real-world scenarios like technical support, where users need to actively participate in modifying the state of the (shared) world. In order to address this gap, we introduce $\tau^2$-bench, with four key contributions:   1) A novel Telecom dual-control domain modeled as a Dec-POMDP, where both agent and user make use of tools to act in a shared, dynamic environment that tests both agent coordination and communication,   2) A compositional task generator that programmatically creates diverse, verifiable tasks from atomic components, ensuring domain coverage and controlled complexity,   3) A reliable user simulator tightly coupled with the environment, whose behavior is constrained by tools and observable states,
    
[^203]: ResBench：面向资源感知的大语言模型生成FPGA设计基准测试

    ResBench: Benchmarking LLM-Generated FPGA Designs with Resource Awareness

    [https://arxiv.org/abs/2503.08823](https://arxiv.org/abs/2503.08823)

    ResBench是首个关注FPGA硬件资源效率的LLM代码生成基准，通过12个类别共56个问题评估LLM生成的HDL代码，弥补了现有基准只关注功能正确性而忽视资源使用的不足。

    

    现场可编程门阵列（FPGA）在现代硬件设计中被广泛使用，但为FPGA实现编写硬件描述语言（HDL）代码仍然是一项复杂且耗时的任务。大语言模型（LLM）已成为HDL生成的一种有前景的工具，但现有的LLM代码生成基准主要关注功能正确性，而忽略了硬件资源的使用情况。此外，当前的基准多样性有限，未能充分覆盖现实世界中广泛的FPGA应用。为了解决这些不足，我们提出了ResBench，这是首个专注于资源的基准，旨在明确区分资源优化与低效的LLM生成HDL代码。ResBench包含12个类别共56个问题，涵盖从有限状态机到金融计算等多种应用。我们的开源评估框架通过…（原文在此处截断）自动测试大语言模型。

    arXiv:2503.08823v3 Announce Type: replace-cross  Abstract: Field-Programmable Gate Arrays (FPGAs) are widely used in modern hardware design, yet writing Hardware Description Language (HDL) code for FPGA implementation remains a complex and time-consuming task. Large Language Models (LLMs) have emerged as a promising tool for HDL generation, but existing benchmarks for LLM-based code generation primarily focus on functional correctness while overlooking hardware resource usage. Furthermore, current benchmarks offer limited diversity and do not fully represent the wide range of real-world FPGA applications. To address these shortcomings, we introduce ResBench, the first resource-focused benchmark explicitly designed to distinguish between resource-optimized and inefficient LLM-generated HDL code. ResBench consists of 56 problems across 12 categories, covering applications from finite state machines to financial computing. Our open-source evaluation framework automatically tests LLMs by g
    
[^204]: PFDial：一种基于UML流程图的结构化对话指令微调方法

    PFDial: A Structured Dialogue Instruction Fine-tuning Method Based on UML Flowcharts

    [https://arxiv.org/abs/2503.06706](https://arxiv.org/abs/2503.06706)

    该论文提出基于UML流程图转化为结构化五元组的对话指令微调方法PFDial，使仅用800个样本微调的7B模型在流程驱动对话任务上达到90%以上准确率，且8B模型最高超越GPT-4o达43.88%。

    

    流程驱动的对话系统在严格的预定义流程约束下运行，在客户服务和设备维护等场景中至关重要。尽管大语言模型在对话和推理方面取得了显著进展，但它们在解决这类严格受限的对话任务时仍然存在困难。为应对这一挑战，我们构建了流程流对话数据集，其中包含12,705条高质量的中文对话指令，这些指令源自包含5,055个流程节点的440个流程图。基于PlantUML规范，每个UML流程图被转换为原子对话单元，即结构化五元组。实验结果表明，仅用800个样本训练的7B模型，以及用全部数据训练的0.5B模型，均能达到超过90%的准确率。此外，8B模型最高可超越GPT-4o达43.88%，平均超越11.00%。我们进一步评估了模型在……（摘要在此处截断）

    arXiv:2503.06706v4 Announce Type: replace-cross  Abstract: Process-driven dialogue systems, which operate under strict predefined process constraints, are essential in customer service and equipment maintenance scenarios. Although Large Language Models (LLMs) have shown remarkable progress in dialogue and reasoning, they still struggle to solve these strictly constrained dialogue tasks. To address this challenge, we construct Process Flow Dialogue (PFDial) dataset, which contains 12,705 high-quality Chinese dialogue instructions derived from 440 flowcharts containing 5,055 process nodes. Based on PlantUML specification, each UML flowchart is converted into atomic dialogue units i.e., structured five-tuples. Experimental results demonstrate that a 7B model trained with merely 800 samples, and a 0.5B model trained on total data both can surpass 90% accuracy. Additionally, the 8B model can surpass GPT-4o up to 43.88% with an average of 11.00%. We further evaluate models' performance on ch
    
[^205]: FACT-AUDIT：一种用于大语言模型动态事实核查评估的自适应多智能体框架

    FACT-AUDIT: An Adaptive Multi-Agent Framework for Dynamic Fact-Checking Evaluation of Large Language Models

    [https://arxiv.org/abs/2502.17924](https://arxiv.org/abs/2502.17924)

    FACT-AUDIT是一个基于重要性采样和多智能体协作的自适应框架，通过动态生成评估数据集并将论据生成与判定预测相结合，对大语言模型的事实核查与事实推理能力进行全面且动态演进的审计。

    

    大语言模型（LLMs）显著推动了事实核查研究的发展。然而，现有的自动化事实核查评估方法依赖于静态数据集和分类指标，无法自动评估论据生成过程，也无法揭示大语言模型在事实核查中的细微局限性。在本工作中，我们提出了FACT-AUDIT，一个由智能体驱动的框架，能够自适应且动态地评估大语言模型的事实核查能力。该框架利用重要性采样原则和多智能体协作，生成自适应且可扩展的数据集，执行以模型为中心的迭代评估，并根据模型的特定响应更新评估结果。通过将论据生成与判定预测相结合，该框架为大语言模型的事实推理能力提供了全面且持续演进的审计，以探究其可信度。大量实验表明，FA（摘要在此处被截断）

    arXiv:2502.17924v3 Announce Type: replace  Abstract: Large Language Models (LLMs) have significantly advanced the fact-checking studies. However, existing automated fact-checking evaluation methods rely on static datasets and classification metrics, which fail to automatically evaluate the justification production and uncover the nuanced limitations of LLMs in fact-checking. In this work, we introduce FACT-AUDIT, an agent-driven framework that adaptively and dynamically assesses LLMs' fact-checking capabilities. Leveraging importance sampling principles and multi-agent collaboration, FACT-AUDIT generates adaptive and scalable datasets, performs iterative model-centric evaluations, and updates assessments based on model-specific responses. By incorporating justification production alongside verdict prediction, this framework provides a comprehensive and evolving audit of LLMs' factual reasoning capabilities, to investigate their trustworthiness. Extensive experiments demonstrate that FA
    
[^206]: 通过有效的数据过滤使大语言模型遵循指令并减少幻觉

    Aligning Large Language Models to Follow Instructions and Hallucinate Less via Effective Data Filtering

    [https://arxiv.org/abs/2502.07340](https://arxiv.org/abs/2502.07340)

    提出NOVA框架，通过内部一致性探测、语义等价识别和专家对齐奖励模型，筛选出与LLM已有知识契合的高质量指令数据，从而在指令微调阶段有效减少幻觉。

    

    在指令微调阶段，使用包含不熟悉知识的数据训练大语言模型（LLM）可能会诱发幻觉。为应对这一挑战，我们提出了NOVA，一种旨在识别与LLM已学习知识高度契合的高质量数据以减少幻觉的新颖框架。NOVA包括内部一致性探测（ICP）和语义等价识别（SEI），用于衡量LLM对指令数据的熟悉程度。具体而言，ICP通过计算多个自生成响应之间的定制化一致性来评估LLM对给定指令的理解程度。SEI则通过将目标响应与生成的响应进行比较，利用所提出的语义聚类和精心设计的投票策略，进一步评估LLM对目标响应的熟悉程度。最后，为确保所选样本的质量，我们引入了一个与专家对齐的奖励模型，考虑了除熟悉度之外的其他特性……

    arXiv:2502.07340v4 Announce Type: replace-cross  Abstract: Training LLMs on data containing unfamiliar knowledge during the instruction tuning stage can encourage hallucinations. To address this challenge, we introduce NOVA, a novel framework designed to identify high-quality data that aligns well with the LLM's learned knowledge to reduce hallucinations. NOVA includes Internal Consistency Probing (ICP) and Semantic Equivalence Identification (SEI) to measure how familiar the LLM is with instruction data. Specifically, ICP evaluates the LLM's understanding of the given instruction by calculating the tailored consistency among multiple self-generated responses. SEI further assesses the familiarity of the LLM with the target response by comparing it to the generated responses, using the proposed semantic clustering and well-designed voting strategy. Finally, to ensure the quality of selected samples, we introduce an expert-aligned reward model, considering characteristics beyond just fam
    
[^207]: 大语言模型用于调整演化策略

    Large Language Models for Tuning Evolution Strategies

    [https://arxiv.org/abs/2405.10999](https://arxiv.org/abs/2405.10999)

    本文提出一种离线闭环反馈机制，利用本地开源大语言模型自动优化(1+1)-演化策略的步长自适应规则，所选规则部署时无需LLM调用，并在未见过的BBOB基准上显著优于指数Rechenberg自适应方法。

    

    大语言模型展现出广泛的编码与推理能力，可被用于自动化算法配置。本文提出了一种离线闭环反馈机制，其中本地开源权重的LLM迭代地检查执行日志，对(1+1)-演化策略（ES）的步长自适应代码提出改进建议，并在连续最小化基准测试上评估所得规则。胜出的规则将被固定，部署时无需任何LLM调用。以窗口化1/5规则为种子，跨三个独立的llama3:70b合成种子，训练阶段选出的规则在八个未见过的BBOB函数（N取{10, 20, 40}）上显著优于指数Rechenberg自适应（经Holm校正的 p <= 0.0179），并与窗口化1/5规则和40次试验的Optuna-TPE基线表现相当但不超越。我们还记录了合成种子之间的显著差异以及约18.5倍的离线成本……

    arXiv:2405.10999v2 Announce Type: replace-cross  Abstract: Large Language Models (LLMs) exhibit broad coding and reasoning capabilities that can be harnessed for automated algorithm configuration. This paper presents an offline closed-loop feedback mechanism in which a local open-weight LLM iteratively inspects execution logs, proposes refinements to the step-size adaptation code of a (1+1)-Evolution Strategy (ES), and evaluates the resulting rule on continuous minimization benchmarks. The winning rule is frozen and requires zero LLM calls at deployment. Seeded from the windowed 1/5-rule across three independent llama3:70b synthesis seeds, the train-selected rule significantly outperforms exponential Rechenberg adaptation on eight unseen BBOB functions at N in {10, 20, 40} (Holm-corrected p <= 0.0179) and matches, without surpassing, the windowed 1/5-rule and 40-trial Optuna-TPE baselines. We also document substantial variance across synthesis seeds and an approximately 18.5x offline c
    

