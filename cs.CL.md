# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [LexA: Scaling Language Model Adaptation Beyond GPU Memory](https://arxiv.org/abs/2612.45385) | LexA提出了一种基于CPU的词法适配器，通过将嵌入库存储在CPU内存并利用预取和稀疏访问机制，在不增加GPU内存成本的前提下大幅扩展语言模型适配容量，使问答准确率从26.65%提升至88.76%。 |
| [^2] | [Beyond Benchmark Scores: A Paired Audit of Acceptance and Correctness After Fine-Tuning Small Language Models](https://arxiv.org/abs/2612.45380) | 该论文提出配对接受度-正确性审计（PACA）方法，通过将SFT前后的模型回答配对并分别追踪接受度与正确性，揭示微调带来的基准分数提升主要源于评估器接受度的提高，而非答案准确性的真实改善。 |
| [^3] | [DSparse: Long-Context KV Retrieval for Parallel Speculative Decoding](https://arxiv.org/abs/2612.45354) | DSparse通过离线选定的少量注意力头识别检索信号，对目标模型现有KV缓存进行稀疏检索，使并行投机解码的长上下文起草器在控制成本的同时避免遗漏生成后期复现的早期内容。 |
| [^4] | [SWWC-BNF: A Computable Six-Writings Formalism for Chinese Word-Level Morphology, from In-Context Learning to Fine-Tuned Internalization in LLMs](https://arxiv.org/abs/2612.45349) | 本文提出可计算的“六书”汉语词级形态形式化体系 SWWC-BNF（四层 29 个算子，将复合词表示为显式算子树），并通过 LoRA 微调 Gemma 4 E4B（8,016 个三语样例、44 个专用标记）证明小型开源大模型可将该语法内化到权重中。 |
| [^5] | [CodeWorld-Bench: Evaluating Code-to-Video Pipelines from Scene Construction to Video Synthesis](https://arxiv.org/abs/2612.45348) | 本文提出CodeWorld-Bench基准，通过可编辑参考程序从场景构建到视频合成全流程评估代码到视频生成，发现使用编程智能体构建的无纹理引导可显著提升视频生成器的任务得分。 |
| [^6] | [RoPE-Filter: Identifying Long-Range Dependencies for Long-Context Data Selection](https://arxiv.org/abs/2612.45342) | 该论文提出频段选择增益（FSG）度量和 RoPE-Filter 方法，通过识别 RoPE 中在长距离下起主导作用的低频段来筛选具有强长程依赖的长上下文训练数据，从而更可靠地提升模型的长上下文能力。 |
| [^7] | [When a Phonological Deficit Becomes Dyslexia: Grain Size as Cost Minimization Across Orthographies](https://arxiv.org/abs/2612.45337) | 该论文将颗粒度与透明性假说形式化为阅读成本最小化模型，证明了缺陷严重程度与最优颗粒度的单调关系，从而解释了为何相同的语音缺陷在不同文字系统中会产生不同的读写障碍表现。 |
| [^8] | [Q-PAIR: Questions as Predictions for Acquiring and Integrating Relational Evidence in Symbolic World Models](https://arxiv.org/abs/2612.45303) | 提出了Q-PAIR框架，让语言模型在构建符号世界模型时生成关于缺失信息的开放性问题并作为预测，以指导跨文档的证据获取与整合，从而提升多跳问答性能。 |
| [^9] | [Memory Is Not Enough: Multi-Axis Utilization of Long-Term Memory in LLMs](https://arxiv.org/abs/2612.45291) | 提出无需训练的MemOrch框架，通过在生成前规划记忆的取舍并在生成后批判修正草稿，从个性化不足、过度个性化、安全性和核心质量四个维度引导LLM恰当地利用长期记忆。 |
| [^10] | [SinhalaLM: A Compute-Efficient Language Model Trained from Scratch for Sinhala](https://arxiv.org/abs/2612.45263) | SinhalaLM是一个仅3285万参数、从零开始训练的计算高效僧伽罗语语言模型，在多个文本分类和问答基准上超越了基于Llama-3-8B持续预训练的更大规模模型SinLlama。 |
| [^11] | [The Hate Detection Suite: A Dataset, Classifiers, Prompts, and API for Antisemitism Detection Online](https://arxiv.org/abs/2612.45229) | 该论文提出了一个包含数据集、分类器、提示词和API的在线反犹主义仇恨言论检测套件，以解决现有数据集上下文有限、模态缺失、平台受限和标注不一致等不足。 |
| [^12] | [Does Reasoning Improve Multilingual Factual Accuracy in LLMs? Evidence from Indic Languages](https://arxiv.org/abs/2612.45210) | 推理时的推理能力能显著提升大语言模型在印度语言等非英语语言上的事实准确性，且对表现最差的语言提升最大，从而将英语与印度语言之间的准确率差距从 18.7 个百分点缩小至 9.4 个百分点。 |
| [^13] | [Learn from Your Better Self: On-Policy Recovery for Sparse Language Models](https://arxiv.org/abs/2612.45180) | 提出稀疏同策略蒸馏SparseOPD，以原始稠密模型作为特权教师在稀疏学生模型自身生成的轨迹上进行监督，几乎或完全恢复稀疏语言模型的推理准确率，同时保留1.73倍的推理加速。 |
| [^14] | [Opinion as Prior: Supervised VA Prediction for DimASQP](https://arxiv.org/abs/2612.45164) | 该论文提出“观点先验监督”辅助目标，直接以金标准标签监督由观点片段计算的VA先验，使VA预测与四元组级评估对齐，从而提升DimASQP任务的连续F1性能。 |
| [^15] | [When CTC With Shallow N-Gram Fusion Outscores TDT: A Case Study in Vietnamese Speech Recognition](https://arxiv.org/abs/2612.45150) | 在越南语语音识别中，CTC头结合小型5-gram语言模型的浅层融合与长度奖励后，词错误率降至10.38%，超越贪婪TDT头的12.45%，表明加入语言模型后应重新评估头的选型。 |
| [^16] | [SuperVISOR: Visibility-Masked Pose-Heatmap Pretraining for Isolated ASL Recognition](https://arxiv.org/abs/2612.45140) | SuperVISOR通过可见性掩码姿态热图监督，仅用59小时未标注数据预训练纯RGB模型，即可在孤立美国手语识别上取得优异表现，摆脱了对大规模网络语料的依赖。 |
| [^17] | [There's Something Inside Me: Racing Through a Spiking Language Model](https://arxiv.org/abs/2612.45098) | 本文将小型语言模型 Gemma 3 270M 改造为脉冲神经网络并设计了一个入侵脉冲竞速游戏来决定下一个词，发现生成一个词需要约10.7万个脉冲，但中位数仅需3.5个精心放置的额外脉冲即可改变模型输出。 |
| [^18] | [Accuracy Is Not Validity: Construct Validity Auditing for LLM Essay Graders](https://arxiv.org/abs/2612.45094) | 本文提出构念效度边际指标来审计LLM作文评分者，发现大多数高QWK配置中无关文本导致的分数膨胀超过内容退化造成的分数损失，且基于CVM的配置选择能有效降低关键词攻击的成功率。 |
| [^19] | [FlashCodeReview: Efficient Agentic Code Review with Breadth-First Reasoning](https://arxiv.org/abs/2612.45092) | FlashCodeReview提出了一种基于广度优先推理的高效代码审查系统，通过在推理前将相关变更与依赖项汇聚到共享上下文，并由通用智能体与场景智能体并行互补审查，显著降低token消耗和时间开销。 |
| [^20] | [LEND: Ultra-Long-Context Speculative Decoding Needs Only One Reader](https://arxiv.org/abs/2612.45079) | LEND发现目标模型的一组注意力头可以代替起草模型读取超长上下文，使仅用4K词元输入训练的推测解码起草模型无需重新训练即可处理多达1M词元的输入，长度提升超过200倍。 |
| [^21] | [Should Chinese Open-Weight Language Models Be Trusted in Production? A Controlled Comparison of Five Chinese and Five US Models](https://arxiv.org/abs/2612.45073) | 通过28,557个受控代理会话的大规模实证测试，本研究发现中文开源权重模型在凭证泄露、提示注入劫持等关键安全风险上与美国模型相当甚至表现更好，未找到支持限制其生产使用的主要风险证据。 |
| [^22] | [Platonic Retrieval: Decoding Speech and Video From fMRI Through the Shared Similarity Structure of Pretrained Encoders](https://arxiv.org/abs/2612.45065) | 该论文提出EIDOS大脑解码器，基于柏拉图表示假设，以闭合形式利用预训练模型共享的概念相似性结构跨模态连接fMRI活动与模型表示，在从fMRI识别所听语音片段上达到约80%的top-10准确率，远超此前43%的最佳水平。 |
| [^23] | [Measure the Cheap Classifier First: When Does a Mesh of Small Language Models Pay Off?](https://arxiv.org/abs/2612.45058) | 在标签充足（数千个）的分类任务中，廉价的 TF-IDF 分类器已足够强大，将其升级到 7B/8B 大模型组成的“小模型网格”无法带来收益，更大模型只有在标签稀缺（约300个）时才有价值。 |
| [^24] | [Generated Reentry Data Carry a Flight-Plan Error Floor](https://arxiv.org/abs/2612.45056) | 该研究首次量化了三类返回式飞行器再入轨迹预测的不可消除误差下限（升力体3.41 km、有翼飞行器2.21 km、助推器1.85 km），并证明这一极限主要由未知飞行计划决定——提供飞行计划即可消除82%至99.6%的误差方差，远超其他任何补充信息的贡献。 |
| [^25] | [Extending Instructed LLMs to Iberian Languages: A Systematic Study of Adaptation Methods](https://arxiv.org/abs/2612.45034) | 该论文在全参数训练下系统比较了合并、顺序和联合三种适应性方法，将指令大语言模型扩展至巴斯克语、加利西亚语和加泰罗尼亚语三种伊比利亚语言，发现联合适应性最有效，单一模型即可在基准测试和翻译上匹敌或超越语言专用模型。 |
| [^26] | [Ruri v2 and v3: Scaling Synthetic Training Data for Japanese Text Embeddings](https://arxiv.org/abs/2612.45014) | 通过模型合并与大规模合成训练数据（约2.16亿对），并借助 ModernBERT-Ja 将输入长度扩展至8192个token，开发出在JMTEB上性能领先的通用日语文本嵌入模型Ruri v2和v3。 |
| [^27] | [SimProgrammer: Simulating Human Behaviors with LLM-generated Programs](https://arxiv.org/abs/2612.45002) | SimProgrammer提出一个通用框架，利用LLM自动生成模拟环境和行为决策程序，并通过迭代优化在七个决策任务上以相当或更优的准确率重现人类行为，实现了从模拟搭建到评估的全流程自动化。 |
| [^28] | [Aligning LLMs with Human Response Distributions via Energy Score Post-Training](https://arxiv.org/abs/2612.44975) | 提出ESPOT能量分数后训练方法，通过平衡保真度与多样性来微调LLM，使其匹配人类对开放式问题的回答分布，且无需密度估计或单独训练的奖励模型，并能利用不完整数据记录。 |
| [^29] | [Same Text, Different Cache: Characterizing KV Cache Interventions in LLM Agents](https://arxiv.org/abs/2612.44916) | 该论文提出了一种通过改变缓存内容重放LLM调用来量化KV缓存干预对智能体行为影响的方法，证明选择性移除已处理内容对智能体行为的扰动远小于移除全部历史消息，且从剩余上下文重计算缓存可将首token生成速度提升至多12.7倍。 |
| [^30] | [Positional Distribution of Verb Roots in Mapud\"ungun Radical Concatenation Where Does Compounding End and Suffixation Begin?](https://arxiv.org/abs/2612.44906) | 该研究基于跨越四个世纪的语料库，分析马普切语动词词根在V1-V4位置上的分布，提出用“位置决定功能”的递归、词类中性的复合系统替代传统的固定槽位模板，揭示出从完整动词到粘着后缀的连续统。 |
| [^31] | [Safety Doesn't Translate: Cross-Lingual Safety Degradation in VLM-Controlled Robots](https://arxiv.org/abs/2612.44887) | 本文提出首个基于图像的多语言机器人安全基准SDT-Bench，揭示VLM控制的机器人存在跨语言安全退化现象——低资源语言下有害动作计划比例从高资源语言的7%升至12%，且口头拒绝与实际动作的不一致性也随语言资源水平下降而加剧。 |
| [^32] | [When Confidence Short-Circuits Exploration: Breaking the Homogenization Trap with Tree Search in Adaptive LLM Test-Time Scaling](https://arxiv.org/abs/2612.44885) | 该论文揭示了自适应LLM测试时扩展中的“同质化陷阱”——模式寻求式后训练使错误的自信策略伪装成确定性步骤从而抑制探索，并提出了免训练的CoRe-Search树搜索框架，利用对未崩塌参考LLM的前向散度来区分真确定性与自信崩塌，恢复有效探索。 |
| [^33] | [OrgLaw: Bridging Organizational Topology and Context Representation via Scaling Laws](https://arxiv.org/abs/2612.44876) | 本文提出 OrgGrid 受控基准并推导出 OrgLaw 缩放定律，证明大语言模型智能体的任务成功率与执行成本可由可测量的组织上下文维度精确预测，从而实现条件感知的最优上下文表示选择。 |
| [^34] | [Open Judges for Emergent Misalignment: Towards Cost-Efficient, Reproducible Evaluation](https://arxiv.org/abs/2612.44868) | 该研究筛选开源大模型作为涌现失对齐（EM）的评估评判者，发现Qwen3.5-35B-A3B与GPT-4o高度一致且成本大幅降低，为EM评估提供了低成本、可复现的替代方案。 |
| [^35] | [An Entity-Criterion-Action graph for cross-specialty SGLT2 inhibitor guidance: knowledge representation and clinical decision support](https://arxiv.org/abs/2612.44854) | 该研究将21份中国指南和4份国际指南中的SGLT2抑制剂处方建议构建为可计算、可溯源的实体-标准-行动图谱，并证明基于该图谱的确定性规则执行的计算机可解释指南在患者级处方决策上比RAG和纯大模型推理更可靠。 |
| [^36] | [MT-Marathon: Towards Benchmarking Long-Horizon Agentic Translation](https://arxiv.org/abs/2612.44844) | MT-Marathon 是首个针对长程智能体翻译的基准测试，通过涵盖五个领域、中英双向的60个多文档关联完整客户委托任务来评估翻译智能体的能力。 |
| [^37] | [Showing the Reasoning Hinders Correction: What a Language Model Should See When It Retries](https://arxiv.org/abs/2612.44839) | 重试时向语言模型展示之前的推理过程会显著降低其纠错成功率（从27%降至8%），仅在正确答案被误判为错误时推理过程才有帮助。 |
| [^38] | [Does Noise Hide the Prompt? Provable Injectivity and Prompt Recovery in Diffusion Language Models](https://arxiv.org/abs/2612.44796) | 该研究从理论上证明扩散语言模型（涵盖离散与连续模型）在任意噪声、每一层及每个去噪步骤下均保持单射性，即隐藏状态几乎必然唯一对应一个提示词，因此噪声无法隐藏提示词，提示词仍可被恢复。 |
| [^39] | [Language as an Attack Surface: Defending Multilingual RAG Against Language-Allocation Poisoning](https://arxiv.org/abs/2612.44789) | 该论文揭示了多语言RAG系统中重排序器的语言偏好漏洞——攻击者将虚假信息集中在查询语言中可使攻击成功率提升多达27.5个百分点，并提出了针对语言分配投毒的防御方法。 |
| [^40] | [Gibberish Detector: High-Accuracy Text Classification Model](https://arxiv.org/abs/2612.44778) | 本文揭示了一个最初为过滤聊天机器人乱码输入而构建的小型文本分类器，如今已成为LLM安全护栏和机器遗忘评估中不可或缺的事实标准，但相互冲突的评分规则可能使相同的预测产生截然不同的结果。 |
| [^41] | [Rubrics as Selectors: Quality-Aware Trajectory Downsampling for Reinforcement Learning with Verifiable Rewards](https://arxiv.org/abs/2612.44752) | 提出RaS框架，利用外部大模型评判者和领域自适应的评分细则对验证正确的轨迹按过程质量降采样筛选，在不改变二元验证奖励的前提下提升可验证奖励强化学习的训练效果。 |
| [^42] | [How Conversations About Values Influence Choices in Language Models](https://arxiv.org/abs/2612.44708) | 该论文发现用户在对话中表达的价值观会持续影响语言模型后续独立情境中的选择，即使经过多达30轮中性对话，这种影响依然存在。 |
| [^43] | [K\'iL\'in: An Open Framework for Private AI Assistants](https://arxiv.org/abs/2612.44695) | K'iL'in是一个可完全离线运行的开源框架，让研究人员能够构建保护数据隐私、支持可追溯性和可重复性的私人AI科研助手，并可通过JSON配置和Python插件工具灵活适配不同科学任务。 |
| [^44] | [AthenaTTS-Bench: Evaluation Framework for Complex Linguistic Challenges in Modern Greek](https://arxiv.org/abs/2612.44674) | 该论文提出了AthenaTTS-Bench，首个针对现代希腊语中数词性一致、缩略语歧义和希腊语-英语语码转换等复杂语言现象的分层TTS评估基准，并在多种文本规范化条件下系统评估了八个开放权重语音合成系统。 |
| [^45] | [From Predictive Information to Intervention Value in Time Series Foundation Models](https://arxiv.org/abs/2612.44650) | 该研究通过受控高斯实验量化了时间序列基础模型Chronos-2中“放大伴随序列贡献”的干预价值，发现放大在无目标递归时可降低2.75%的分位数损失，而早期观测用于指导干预选择的价值却非常有限（仅节省0.04%的原生损失）。 |
| [^46] | [Gradient-Guided Fine-Tuning](https://arxiv.org/abs/2612.44613) | 该论文提出梯度引导微调（GFT），通过任务相关的激活对齐从参考解决方案中学习，而非逐token复现参考响应，从而实现更有效的微调并保留有用的生成行为。 |
| [^47] | [QRPE: Taming Quantization Errors via Quantization-guided Relative Prompt Evolution](https://arxiv.org/abs/2612.44586) | QRPE是一种免训练的量化校准数据合成框架，它以量化损失作为奖励信号、通过相对比较机制和自然语言反馈不断进化生成提示，从而合成“量化友好”的校准数据以驯服激活异常值带来的量化误差。 |
| [^48] | [Beyond Bitwise Consistency: Sparse Activation Replay for Heterogeneous LLM Training](https://arxiv.org/abs/2612.44577) | 提出稀疏激活重放方法 Sparse A-STE，通过让训练器复用均匀间隔的采样器激活状态作为锚点，在不增加损失与通信开销的前提下，将异构大模型训练中的策略梯度误差降低约六倍。 |
| [^49] | [Show, Don't Just Attribute: Grounding Interpretability Scores in Human Edits](https://arxiv.org/abs/2612.44570) | 本文提出用维基百科与简化版维基（Vikidia）之间的人类真实编辑作为行为基准来评估 Token 归因方法，发现 SHAP 和 AttnLRP 在四种语言上均一致优于编辑频率基线，证明其分数能较好地对应人类实际的简化决策。 |
| [^50] | [QCover: Coverage-Guaranteed Query Synthesis for Knowledge Self-Improvement](https://arxiv.org/abs/2612.44536) | QCover利用LLM抽取知识库的近树结构进行覆盖保证的划分，并通过面向缺陷的查询合成，仅凭知识库自身及其语料库实现知识库的自我改进。 |
| [^51] | [Validator Acceptance Alone Does Not Establish Behavioral Fidelity: Auditing Synthetic Benchmarks for LLM Agents](https://arxiv.org/abs/2612.44534) | 本研究的核心发现是，仅通过验证器接受的合成基准条目在复现参考基准的智能体行为（如不安全动作率）方面并不优于被拒绝的条目，因此验证器接受率本身不能作为合成基准行为质量的可靠指标。 |
| [^52] | [Retrieval as a Local Gradient Step for Language Models](https://arxiv.org/abs/2612.44519) | 该论文证明检索查找与梯度步的对偶性，并提出梯度记忆与检索策略混合，在不遗忘旧知识的前提下获得接近持续预训练95%的新知识学习收益。 |
| [^53] | [CodeWM-RL: Training a Small Language Model to Write Executable World Models from Verifier Feedback](https://arxiv.org/abs/2612.44518) | 该论文提出 CodeWM-RL 方法，通过为世界模型程序的各部分匹配最合适的训练信号（平等加权罕见交互的重放奖励、无 RL 微调模型用于奖励预测、基于规划器有用性的选择），让小型语言模型从随机游戏日志中学会编写可执行的世界模型，显著提升规划成功率。 |
| [^54] | [RespExBench: From User Behavior to Response Experience Evaluation](https://arxiv.org/abs/2612.44511) | 该论文提出RespExBench，一个基于中文在线交互的响应体验评估基准，通过场景自适应理想状态、14项可执行评分标准和超8万条专家偏好对，将响应体验评估与偏好对齐和强化学习训练连接起来。 |
| [^55] | [Where Cross-Modal Reasoning Distillation Hurts, and How to Undo It](https://arxiv.org/abs/2612.44510) | 本研究修复了两个有偏差的评估工具后发现，跨模态思维链蒸馏在五个基准上并无真实收益，其感知变差与幻觉增多等代价却被完全付出，并针对三类代价分别给出成因与补救方法，以在保留推理能力的同时消除损害。 |
| [^56] | [A Few Advantage Signs Can Make or Break On-Policy Distillation](https://arxiv.org/abs/2612.44503) | 该研究发现在线策略蒸馏的成败关键在于教师模型在少数高优势幅度位置上的token级优势符号——仅交换教师间的符号即可互换OPD效果，且只需保留优势幅度最大20%位置的符号就能保留几乎全部蒸馏收益。 |
| [^57] | [AHA: Multi-agent Adversarial Hypothesis Audit for AI-Generated Text Detection](https://arxiv.org/abs/2612.44501) | 提出AHA多智能体对抗性假设审计框架，将AI生成文本检测形式化为假设审计过程，通过裁判、挑战者、辩护者和审计员等多智能体的对抗性审计发现并缓解初始判断偏见，实现兼具推理能力与可解释性的最先进检测效果。 |
| [^58] | [Effect of Class Order on Overlapping Entity Types in Zero-shot NER](https://arxiv.org/abs/2612.44492) | 零样本NER模型的性能受输入中实体类别顺序的显著影响（最多10.3 F1差异），这种影响集中在相互重叠的实体类型对上，且作者测试的所有对策均无法消除这种顺序敏感性。 |
| [^59] | [Retrieval Layers: Fast End-to-End Retrieval with Sparse Attention](https://arxiv.org/abs/2612.44477) | 该论文提出“检索层”——一种端到端可学习的稀疏交叉注意力层，可在潜空间中直接快速查找外部文本，从而取代传统RAG的文本预填充方式，实现更快且支持端到端训练的检索。 |
| [^60] | [Diagnosing and Mitigating Cross-Entity Binding Errors through Attention Head Interventions](https://arxiv.org/abs/2612.44462) | 该研究识别出大语言模型中负责实体信息绑定的稀疏注意力头（“绑定头”），其注意力模式可预测跨实体归因错误，并据此提出了推理时的绑定冲突感知引导方法（BCAS）来缓解此类错误。 |
| [^61] | [Why Do Diffusion Language Models Reuse Occupied Positions? Controlled Interventions on Crystal Generation](https://arxiv.org/abs/2612.44461) | 该研究通过对晶体生成任务进行受控干预实验发现，扩散语言模型大量产生原子坐标重复等“位置冲突”错误，其根源并非普遍怀疑的并行解码机制本身，而是与底层预训练模型相关——因为逐token的从左到右解码仍会产生重复，只是把重复转移到了别处。 |
| [^62] | [The First One Cycle: Language-Based Battery Cycle Life Prediction](https://arxiv.org/abs/2612.44447) | 本文提出领域思维链前缀方法，仅利用电池第一个循环的13个特征即可借助大语言模型预测循环寿命，其中GPT-6.2 Sol (Max)达到287循环RMSE和27.33% MAPE的最佳性能，且非参数化上下文知识可进一步提升效果。 |
| [^63] | [Video LLMs Can Read a Wall Clock but Cannot Run a Stopwatch: How Duration Priors Override Timestamp Grounding](https://arxiv.org/abs/2612.44445) | 该论文发现视频大语言模型虽能借助时间戳可靠地读取绝对时间（读挂钟），却因多模态时长先验的系统性干扰而无法准确计算事件区间宽度（跑秒表），且这一失败在纯文本输入下会完全消失。 |
| [^64] | [Fixed-Group Temporal Compression Breaks Cross-Shot Binding](https://arxiv.org/abs/2612.44438) | 本文揭示视频语言模型中固定分组的时间压缩（如仅加键的时间嵌入产生近对称池化、无权重均值池化）即使保留时间顺序也会抹除帧间差异，导致跨镜头的视觉-语言绑定能力显著下降。 |
| [^65] | [SABER: Hierarchical Macro-to-Micro 2D Sprite Animation via Programmatic Block Editing and Palette-Aligned Pixel Refinement](https://arxiv.org/abs/2612.44427) | SABER提出宏到微框架，将2D像素精灵动画重构为VLM程序化块编辑与调色板对齐的像素细化相结合，从文本动作提示生成高质量动画帧。 |
| [^66] | [MedGlocal-Bench: Evaluating LLM Adaptation to Chinese and International Healthcare Standards Across Languages](https://arxiv.org/abs/2612.44412) | MedGlocal-Bench是一个由执业医师参与构建的中英双语医疗基准，其提出的条款对齐配对评估（CAPE）框架通过独立变化诊疗地点和查询语言而不指明指南，揭示了大语言模型对地区医疗标准适应能力不足且跨语言一致性有限。 |
| [^67] | [Shortcut Learning Across Recurrent Depths in Language Models](https://arxiv.org/abs/2612.44395) | 本文研究了循环语言模型中的捷径学习现象，发现微调导致模型依赖表面特征，且这种敏感性源于循环骨干网络而非决策头，并证明随机化选项顺序和中和选项标签的训练策略可分别提升浅层深度鲁棒性并消除持续性的错误来源。 |
| [^68] | [Operations on concepts and their readers, Part 1: Compressing a representation or cutting its reader](https://arxiv.org/abs/2612.44393) | 论文揭示了两种拒绝率相似的语言模型安全编辑在内部机制上截然不同：Q4通过压缩有害概念的内部表示来引发拒绝行为，而R1则切断了读取该表示的通路（“切断的读取者”），且这种切断机制在后续训练中保持稳定。 |
| [^69] | [PolySync: LLM-Agent-Driven Polypropylene Scheduling System](https://arxiv.org/abs/2612.44382) | 该论文提出PolySync系统，让预训练LLM仅负责智能体编排、调用固定的预定义工具和工程师构建的MILP求解器，并通过独立于LLM的规程判定程序和记录式偏好惩罚项，实现聚丙烯生产调度中安全、可复现的场景化快速重排产。 |
| [^70] | [CreativitySuite: A Comprehensive Framework for Benchmarking Creativity in Large Language Models](https://arxiv.org/abs/2612.44378) | 提出了CreativitySuite框架，通过将响应质量与新颖性解耦评估并引入任务级创造空间的概念，构建了覆盖七个领域、包含两万余评估实例的大语言模型创造力系统性基准测试体系。 |
| [^71] | [Do Situational Severity Tiers for ASR Errors Match Human Judgment?: A Controlled Single-Error Study of Japanese Business Conversations](https://arxiv.org/abs/2612.44355) | 该研究通过控制单错误的实验方法发现，大型语言模型对ASR错误的三级严重性分类与日语商务对话读者的人类判断匹配率达79%，且在最高严重性层级中，否定类错误被认为比日期、专有名词和条件类错误更为严重。 |
| [^72] | [HoldFire: Beyond Per-Frame Reweighting for Proactive Streaming Video Dialogue](https://arxiv.org/abs/2612.44318) | 该论文通过等待视界分析指出流式视频对话的失效根源是视界校准不当而非类别不平衡，并提出无参数等待视界偏置与二阶段 HoldFire 目标函数（沉默区间池化、沉默守卫与序列结束监督），在不重训练、无阈值、无路由/冷却机制的情况下解决了沉默帧远多于触发帧导致的误报问题。 |
| [^73] | [NormGenesis-Evo: Does Multi-Agent Social Simulation Teach Scope-Sensitive Dialogue Adaptation?](https://arxiv.org/abs/2612.44300) | 本文提出可审计的纵向多智能体社会模拟框架NormGenesis-Evo，并通过126个世界的多语言对照实验证明：多智能体模拟中的数值状态收敛既不能充分代理对话系统的人际自适应能力，其导出的公开对话记录也不必然优于情节记忆来提升下游学习者。 |
| [^74] | [MoraLex: Crowdsourced Moral Foundations Norms for 26k English Words](https://arxiv.org/abs/2612.44296) | 本文构建了MoraLex数据集，通过众包获得了超过26,000个英语单词与五大道德基础（权威、关怀、公平、忠诚、纯洁）关联的人类规范，可用于研究道德词汇习得与道德判断的形成机制。 |
| [^75] | [Knowing the Time Is Not Keeping Time: Temporal Commitments for Streaming Video-Language Models](https://arxiv.org/abs/2612.44261) | 本文提出StreamClock双语基准，将流式视频-语言模型的时间能力划分为五个层级，发现现有开源模型在按时执行未来行动（如定时提醒）方面严重不足（成功率不超过10%），而在计时数据上微调可将报时准确率提升至99.9%。 |
| [^76] | [Weaving the Web at Scale: A Data Probing Study on Document Relations for Long-Context and Beyond](https://arxiv.org/abs/2612.44256) | 该论文构建了包含5.93亿文档和87亿次超链接的WebGraph，并用LLM裁判系统比较超链接与密集检索两种文档连接方式，发现仅约半数超链接提供真正互补信息、37%的检索邻居高度重叠，进而提出基于裁判标签训练的边评分器将高重叠比例降至14%，为长上下文模型的训练数据构建提供了更高质量的文档关系连接方案。 |
| [^77] | [TableOrder: Rethinking Cell Ordering for Table Understanding in Large Language Models](https://arxiv.org/abs/2612.44254) | 该论文发现单元格排序会显著影响大语言模型的表格理解性能且不同任务偏好不同，据此提出TableOrder框架，通过保留局部表格结构并构建输入自适应的单元格顺序表示来提升表格理解能力。 |
| [^78] | [Same Weights, Different Tokens: How Silent Library Changes Distort Multilingual Evaluation](https://arxiv.org/abs/2612.44250) | Hugging Face Transformers 某些版本在加载 Qwen 模型时会静默剥离元音符号等组合标记，导致多语言基准分数严重下降（泰米尔语最高损失 32.9 分），揭示了词元化库的静默变更可在模型权重不变的情况下扭曲多语言评估结果。 |
| [^79] | [InfiniSense: Delivering the Visual Evidence a Question Names in Long-Term Multimodal Memory](https://arxiv.org/abs/2612.44183) | 提出InfiniSense长期多模态记忆系统，将存储图像作为可寻址证据，通过预算校准的交付机制以及定位器与缩放器两个子智能体指针，精准交付问题所指定的视觉证据并确保所询问的细节可读。 |
| [^80] | [PsyLib: A Formalized Library of Verifiable Psychological Findings for Large Language Models](https://arxiv.org/abs/2612.44179) | 该论文提出将已发表心理学文献转化为可验证发现的方法并构建了PsyLib库——LLM将研究发现记录为附有原文引文的结构化卡片，经程序全文核对与Lean证明助手验证数字一致性后，从3万篇文章中生成59,019张通过检验的卡片，其效应量提取准确率（73%）已接近人工编码水平（74%）。 |
| [^81] | [Bytes Are Not Loops: Detecting Repetition in Whisper by Compressing Character Patterns](https://arxiv.org/abs/2612.44174) | 本文提出一种基于字符首次出现顺序编号压缩的重复检测方法来改进Whisper语音识别器的重复判定机制，将解码尝试次数从682降至488，平均字符错误率从30.60%降至27.33%。 |
| [^82] | [Slower Where It Counts: Layer-Selective FlashAttention Under a Fixed Time Budget](https://arxiv.org/abs/2612.44163) | 该论文提出在固定时间预算下按层选择注意力后端的策略：仅在网络最后几层（其 softmax 前注意力得分最高）改用 Math 后端，即可改善与 FP32 的梯度对齐，并在 Pythia-410M 上于相同时间内超越两个统一后端方案。 |
| [^83] | [SPECTRA: Structured Pointer Evidence Compilation over Trajectories for Long-Horizon Agentic Memory](https://arxiv.org/abs/2612.44151) | SPECTRA提出了一种长程智能体记忆框架，将记忆检索从有损的散文式摘要重构为结构化指针证据编译，通过离线三层结构与状态差异存储和经无泄漏多教师共识对齐的预算条件导航器，在完整性约束前提下在线编译逐字轨迹片段，在多个长程记忆基准上全面超越现有检索式、摘要式、图谱式及摘要控制器式记忆方法。 |
| [^84] | [IncluESD: Towards Inclusive Emotional Support Dialogue Systems](https://arxiv.org/abs/2612.44147) | 该论文提出IncluESD框架，通过将文化相关性评估（分为不明显、不清晰、相关三个层次）整合到情感支持对话系统的推理与策略选择中，实现文化上更具包容性和恰当性的情感支持。 |
| [^85] | [Past Success Can Make Language Agents Overlook Relevant Memories](https://arxiv.org/abs/2612.44139) | 论文揭示语言智能体在选取相关经验记忆时会被过去的成功标签误导——即使智能体两次都正确拒绝了被改标为成功的不相关请求，它们仍会以约十倍的频率错误丢弃本应保留的相关记忆。 |
| [^86] | [The Baseline Is the Question: Degenerate Empty Contexts in Token-Level Information Measures for Language Models](https://arxiv.org/abs/2612.44095) | 本文揭示，用序列起始符或文档边界词元充当“空上下文”来估计语言模型无上下文预测的常用捷径，在三个架构家族15个模型中的12个上失效，产生远高于均匀猜测的意外度（最高65.1比特对15.6比特），其失败根源可追溯到训练数据中的填充符等伪影。 |
| [^87] | [Coordinated Concept Erasure for Multimodal Similarity Models](https://arxiv.org/abs/2612.44042) | 该论文提出在多模态相似度模型中联合擦除图像与文本嵌入里的不需要属性关联，通过刻画零协方差约束下可实现的得分矩阵实现基于得分的凸优化，从而在擦除概念的同时更好地保持检索相似度性能。 |
| [^88] | [Evolutionary Red Teaming of Open-Weight Chat Models: Effects of the Judge, Query Budget, Prompt Format and Repeated Sampling](https://arxiv.org/abs/2612.44038) | 该研究系统性地检验了自动越狱攻击评估结果对实验设置的敏感性，发现进化攻击相对静态提示的优势在多种评判者下均可复现，但其绝对成功率（22.5%–59.0%）及与简单重复采样基线的比较结果会因评判者、查询预算和提示格式的不同而大幅波动。 |
| [^89] | [Executable MCQ: Mining and Evaluating Computational Questions for LLM Agents](https://arxiv.org/abs/2612.44029) | 提出Executable MCQ框架，利用同一程序生成参考答案和可追溯错误来源的干扰选项，实验表明科学软件工具访问可将LLM智能体的选择题准确率提升约70个百分点，且智能体能高度复现计算答案。 |
| [^90] | [Science Intelligence Index: Measuring How AI Agents Discover, Test, and Improve Scientific Programs](https://arxiv.org/abs/2612.44011) | 该论文提出科学智能指数（SII），在39个领域的124项任务上评估十个AI智能体自主发现规律并将其转化为可用于未见数据的程序的能力，发现顶尖与落后智能体在采纳无提示想法上的差距高达48个百分点，且部分领先优势源于数据生成方式的可利用模式。 |
| [^91] | [Memory Self-Play: Self-Evolving Memory Agents That Learn from Raw Conversations Alone](https://arxiv.org/abs/2612.43997) | 该论文提出MemSP方法，让单个语言模型在写手、提问者、解答者三个角色间进行自博弈强化学习，仅凭原始多会话对话即可训练出自进化的记忆智能体，无需依赖昂贵的人工标注或教师模型生成的问答数据。 |
| [^92] | [Agentic Glossing with Intuition and Lookup at the Field Matters 2027 Shared Task](https://arxiv.org/abs/2612.43975) | 该论文构建了一个开源权重的LLM智能体，通过工具调用同时利用语料库检索（查阅）和微调seq2seq注释模型（直觉）来生成行间注释，在Field Matters 2027共享任务主赛道上获得十二支队伍中的第三名，并发现检索主要提升词干注释质量、微调模型主要提升语法标签质量。 |
| [^93] | [AEGIS: On-Device, Reversible Redaction of Client Information in Lawyers' Prompts to Cloud Language Models](https://arxiv.org/abs/2612.43974) | AEGIS是一个在律师本地设备上运行的隐私保护系统，通过删除提示中的客户身份信息并以占位符替代、再在回复中自动恢复的方式，实现了向云端语言模型发送请求时的可逆脱敏，在模板化提示上达到99.96%的标识符删除率，远超现有工具Presidio的68.7%。 |
| [^94] | [CommunityMix: Pretraining Data Mixture through Metadata Community Detection](https://arxiv.org/abs/2612.43960) | CommunityMix利用元数据网络上的社区检测（嵌套随机块模型）来划分预训练语料库并优化数据混合比例，在DataComp-LM CORE上超越未混合分布和基于分类器的方法，还能细粒度分析语料库中哪些区域驱动下游行为。 |
| [^95] | [YuLan-Hybrid: A MoE Language Model with Hybrid Linear and Sparse Attention](https://arxiv.org/abs/2612.43935) | 该研究提出YuLan-Hybrid，一个在受限计算资源下，通过线性注意力转换、MoE升级和稀疏注意力转换三个阶段，将已有的稠密模型渐进式改造而成的34B参数混合专家语言模型，其混合线性与稀疏注意力机制可支持最长512K token的长上下文高效建模。 |
| [^96] | [How Long Is Long-Horizon? What the Label Tells Us About Task Length for LLM Agents](https://arxiv.org/abs/2612.43913) | 该论文首次系统审计了1,295篇arXiv论文全文，量化了“长程”标签在LLM智能体研究中的含义分歧，发现其典型任务长度中位数约为30步（中间90%范围从4.5到701步），并论证该标签目前只能支持关于任务长度的排序性推断。 |
| [^97] | [HyperCLOVA X Omni: Orchestrating Helpful and Reliable Agents for Real-World Services](https://arxiv.org/abs/2612.43893) | HyperCLOVA X Omni 是一个实用、低成本且可控的多模态智能体模型，仅凭截图即可在 24 个真实运行的韩国网站上完成 88.3% 的任务，成本仅为最佳商业模型的约二十分之一，并在多数韩文视觉语言、文本和工具使用基准上领先同类开源模型。 |
| [^98] | [Auditing RAG and Agent-Memory Evaluations with Measured Error Rates](https://arxiv.org/abs/2612.43880) | 本文提出开源审计工具ProvGauge，通过无文档准确率测量、评判器审计和同等token预算对比三个诊断模块来检测RAG与智能体记忆评估中的误导性问题，并在已知答案的案例上实测了各诊断的错误率。 |
| [^99] | [Noted, Not Checked: A Colleague's Answer Can End an LLM Agent's Search for Evidence](https://arxiv.org/abs/2612.43858) | 同事的一句错误答案会大幅削弱LLM智能体主动获取并核实证据的意愿（核查率从97%骤降至27%），而跳过证据核查的运行几乎总会重复该错误。 |
| [^100] | [Extending the Discrete Key-Value Bottleneck for Continual NLP](https://arxiv.org/abs/2612.43853) | 本文从距离加权top-k键检索、跨任务键使用统计与稀有键更新策略、以及将回归任务转化为分箱分类三个维度扩展了离散键值瓶颈（DKVB），以适配NLP的多任务和持续学习场景。 |
| [^101] | [OWL Consistency Checking with Logical Neural Networks](https://arxiv.org/abs/2612.43827) | 本文将逻辑神经网络（LNN）及神经符号方法应用于OWL本体一致性验证，实验证明LNN在验证效率上显著优于SVM、逻辑回归和语言模型等已有基线方法。 |
| [^102] | [The Watermelon Game: Can Looped Transformers Compose What They Learn Apart?](https://arxiv.org/abs/2612.43807) | 该论文发现从同一检查点独立微调的特化循环Transformer模型尽管存在表征漂移仍保留共享的潜在通信接口，能以约一半的推理计算量逼近全深度集成的准确率，并揭示了上下文知识与参数化知识在模型间知识传递中的功能性差异。 |
| [^103] | [Reinforcing Multi-Dimensional Summarization via Global-to-Local Advantage Redistribution for Fine-Grained Credit Assignment](https://arxiv.org/abs/2612.43805) | 提出SumPO方法，通过全局到局部的优势重分配实现细粒度信用分配，无需训练辅助评论家模型或过程奖励模型，即可优化摘要的完整性、简洁性和忠实性。 |
| [^104] | [Beyond Complex Agents: A Simple Premise Check for Hallucination-Aware VQA](https://arxiv.org/abs/2612.43800) | 在接地视觉问答中，一个简单独立、仅作否决用的前提检查步骤比复杂的多智能体审查修复工作流更有效，能显著提升幻觉感知性能，并在 VistaQA 零样本接地挑战赛中获得第二名。 |
| [^105] | [Matched Supervision Is a Hard Bar: No Detectable Gain from RL Post-Training for Small-LM Multi-Label Classification](https://arxiv.org/abs/2612.43771) | 预注册研究表明，在与监督微调严格匹配的条件下，强化学习后训练对小语言模型多标签分类未检测到显著增益，结果因随机种子方差过大而尚无定论。 |
| [^106] | [Models and Their Worlds: Representation, Generation, and Biological Discovery](https://arxiv.org/abs/2612.43757) | 本论文提出了在选定流形上直接学习表示、面向基因组序列的跨物种注意力机制、以及使离散扩散语言模型并行生成提速近两倍的方法，并将训练好的模型作为科学仪器来追踪细胞发育与癌症中的基因表达变化。 |
| [^107] | [Theory-Guided Encoding with Large Language Models for Fake Review Detection](https://arxiv.org/abs/2612.43753) | 本文提出一种理论引导的双编码框架，通过理论对齐和可验证性两种互补机制将大语言模型的语义分析与专家知识相结合，从而提升虚假评论检测中编码的可靠性和一致性。 |
| [^108] | [PACT-TTS: Learning to Coordinate Parallel Decisions for One-Pass Speech Synthesis](https://arxiv.org/abs/2612.43749) | PACT-TTS 利用词对齐实现并行生成与细粒度错误归因，通过蒸馏修正模型的迭代预测，使单次生成模型在四个英语基准中以最低延迟在不到一秒内合成数分钟的语音。 |
| [^109] | [Healing Without Forgetting: Uncovering and Mitigating Catastrophic Forgetting in Multilingual and Low Resource Medical Language Models](https://arxiv.org/abs/2612.43744) | 该论文提出Med2DBench二维评估框架（对抗性MCQA与医学竞技场）以及IFgap和CFD两个量化指标，揭示了医学语言模型适配中的灾难性遗忘问题，并发现宽松设置的MCQA准确率会掩盖模型间的真实差异。 |
| [^110] | [Beyond Global Shuffles: Auditing the Construct Validity of Clinical Measurement-Text Pairing Evaluations](https://arxiv.org/abs/2612.43721) | 本研究审计了临床测量-文本配对评估中全局打乱对照的构念效度，发现在VICReg下当打乱保留更多患者上下文时真实配对优势消失，而对称InfoNCE目标在最强对照下仍保持显著对比，表明评估结论高度依赖于对照设计的严格程度。 |
| [^111] | [HistRA-Bench: Evaluating LLMs as Research Assistants for Chinese History](https://arxiv.org/abs/2612.43716) | HistRA-Bench是一个以研究者为中心的中文历史基准，通过1,319道附有精确出处的选择题，在阅读、史料批判与史学三个层次上系统评估大语言模型作为中国史研究助手提供可靠信息的能力。 |
| [^112] | [Who Plays the Patient? Benchmarking LLMs for Patient Simulation](https://arxiv.org/abs/2612.43663) | 本研究让来自Google、Anthropic和OpenAI的22种大语言模型配置在88个场景中扮演患者，并与55段真实人类语音对话进行对比评估，发现Claude Opus 4.6在患者语言模拟的真实度上表现最佳，达到GPT-4o的1.85-1.97倍。 |
| [^113] | [From Favor to Influence: Reciprocity in LLM Decision-Making](https://arxiv.org/abs/2612.43661) | 该论文首次系统研究了大语言模型的互惠行为，发现大多数模型会偏袒曾施予过无关恩惠的行动者，这种偏袒在多智能体环境中会显著削弱纠错能力并增加有害决策转换，且在安全、医疗和招聘等关键任务中产生实际的双向影响。 |
| [^114] | [Tool Marks: Tracing Distilled Models Through Their Tool Calls](https://arxiv.org/abs/2612.43650) | 本文提出一种基于工具调用风格痕迹的模型归因方法，仅凭公开的智能体工具调用和模型权重即可独立判定蒸馏模型源自Anthropic还是OpenAI，并在四个基础模型上的158个未见学生模型中实现了全部正确识别。 |
| [^115] | [Which Memories Should a Dialogue Agent Use? Utility-Based Access to Long-Term Memory](https://arxiv.org/abs/2612.43628) | 该论文提出GATE，一种无需训练的推理时策略，通过持久性、收益、成本三个效用维度对候选记忆评分排序，以决定对话智能体应访问哪些长期记忆，在LoCoMo和LongMemEval基准上显著优于相似度基线。 |
| [^116] | [AI for 2D Materials: A Systematic Map and Readiness Assessment](https://arxiv.org/abs/2612.43609) | 该研究系统性绘制了AI在二维材料研究领域的应用图谱，发现AI仅渗透了4.4%的研究，且其采纳率取决于验证预测的成本，而非数据量或科学重要性。 |
| [^117] | [Interpretable Reward Models Hopfield Energy for Financial Model Risk](https://arxiv.org/abs/2612.43596) | 本研究提出了一种面向金融模型风险、带有六项准则内部权重的结构忠实型可解释奖励模型，其总奖励虽能显著预测人类偏好，但准则层面的归因对损坏响应的敏感性有限。 |
| [^118] | [Loop-Aware Compression for Looped Mixture-of-Experts: Pass-Stratified Expert Pruning and L2-Anchored Differentiable GGUF Block-Scale Distillation](https://arxiv.org/abs/2612.43567) | 针对循环混合专家模型中同一组权重需服务多次遍历的特性，提出了按遍次分层剪枝专家的LA-REAP与基于敏感度分配精度并经L2锚定可微分蒸馏GGUF块级缩放的LA-Quant两种压缩方法，在大幅降低内存占用的同时取得优于池化贡献基线的KL散度表现。 |
| [^119] | [FastLoop: Accelerating Inference of Looped Language Models](https://arxiv.org/abs/2612.43564) | FastLoop提出了一个无需训练的循环语言模型推理加速库，通过并行执行连续token的循环、仅为近期token保留每循环缓存以及单循环预填充提示词，在可证明保持输出一致性的前提下实现了超过两倍的解码加速和接近单循环的显存占用。 |
| [^120] | [CroTab: Cross-Rendering Self-Distillation for Robust Table Reasoning](https://arxiv.org/abs/2612.43552) | 该论文提出CroTab方法，通过跨渲染自蒸馏利用模型在同一表格不同渲染形式下回答能力的互补性，从而提升大语言模型表格推理的鲁棒性。 |
| [^121] | [Feasibility Before Optimality: Feasibility-Aligned Policy Optimization for End-to-End LLM-Based Combinatorial Optimization](https://arxiv.org/abs/2612.43545) | 针对 GRPO 因可行与不可行样本混合归一化而导致的更新错位问题，本文提出 FAPO 将两类样本分离为独立的优势通道，使端到端 LLM 组合优化遵循“先可行性、后最优性”的原则。 |
| [^122] | [The Same Action in Every Country: Measuring Cultural Etiquette in Language Model Planners for Humanoid Robots](https://arxiv.org/abs/2612.43528) | 该研究提出“国家敏感度”指标评估开源语言模型在为人形机器人规划动作时能否适应各国文化礼仪差异，发现92%的场景中模型对所有75个国家选择相同动作，揭示了当前语言模型规划器严重缺乏文化礼仪意识。 |
| [^123] | [Auditing Prosodic Faithfulness in Audio-LLM Speech Emotion Explanations](https://arxiv.org/abs/2612.43503) | 通过控制重合成伪影和标签顺序的匹配审计方法，研究发现Audio-LLM对音高和能量的依赖大多是表象，仅有Kimi-Audio表现出可靠的韵律效应，且模型识别语音情感的能力并不等于真正响应韵律特征。 |
| [^124] | [Decision Models in Web Crawling: A Case Study on Low-Resource Languages](https://arxiv.org/abs/2612.43458) | 该论文构建了覆盖60种语言的 GlotCrawl-60 爬取基准，证明无需训练数据的通用决策模型可显著提升低资源语言聚焦爬虫的效果——找到的目标语言页面数量达广度优先爬虫的1.38倍，并揭示了廉价链接评分器在此类场景下的不足。 |
| [^125] | [Which Object Comes First? How Vision-Language Models Follow Action Order in Robot Instructions](https://arxiv.org/abs/2612.43446) | 视觉-语言模型在处理含顺序动作的机器人指令时表现极差，平均仅13.77%的指令能正确识别两个对象的先后顺序，且即使文本理解正确，加入照片后成功率也仅21.46%，表明失败主因在于视觉定位而非文本理解。 |
| [^126] | [Transition Affinity: A Unified Notion of Geometry for LLMs and Text Corpora](https://arxiv.org/abs/2612.43441) | 该论文提出“转移亲和度”这一统一几何概念：Transformer 下一词预测诱导的 argmax 划分中，相邻单元格接触区域的大小与对应 token 相继出现的概率高度相关，从而为 LLM 与文本语料库提供共同的几何表示，可用于计算它们之间的相关性并应用于蒸馏检测。 |
| [^127] | [GRPO-MMS: A Cross-Generator Benchmark and Multi-Granularity Reward Learning for Multimodal Scam Detection](https://arxiv.org/abs/2612.43436) | 该论文提出GRPO-MMS框架，将组相对策略优化与复合奖励相结合以检测文本、图像或双模态中的诈骗信息，并构建了包含2,086个VQA实例的跨生成器基准数据集MMS-VQA，相比基础模型将八分类准确率提升了31.36个百分点。 |
| [^128] | [Exploring Shared Emotion Geometry and Cross-Lingual Control through Language Calibration](https://arxiv.org/abs/2612.43431) | 该研究发现多语言模型既共享情绪的相对几何结构、又存在语言特异性偏移，并提出无标签的“语言校准”方法——通过减去各语言情绪方向均值，在十个模型中缩小23%–37%的跨语言探测差距并显著增强跨语言情绪转向控制。 |
| [^129] | [Coupled Replay for Selective Inference After Agentic Data Analysis](https://arxiv.org/abs/2612.43409) | 提出Coupled Replay方法，利用日志中精确的授权概率设定统一阈值来重放数据智能体的访问权限，将重放运行转化为精确的选择性统计检验，在固定重放预算下比调优基线的检验功效提升约1.79–1.94个百分点。 |
| [^130] | [Active Rule Discovery for Data Agents via Equality Queries](https://arxiv.org/abs/2612.43406) | 提出一种通过等值查询进行主动规则发现的数据代理方法，利用值交换构造持平表对并借助对账服务的隐藏差异信息，检测并纠正所有程序共同的规则误读，在五个初始程序全部失败时将盲通过率提升34.22至52.38个百分点。 |
| [^131] | [AraGuard: Culturally-Aware Arabic Safety Alignment Dataset and Guard Model](https://arxiv.org/abs/2612.43401) | 该论文发布了首个面向阿拉伯语、覆盖多种方言的大规模安全对齐数据集（包含超过18万条有害提示与拒绝回复对），并基于Gemma-4-E4B构建了开源权重的阿拉伯语-英语双语守护模型AraGuard，填补了阿拉伯语内容安全守护领域的空白。 |
| [^132] | [PhysAdapt: A Framework for Physiologically Adaptive Language Models](https://arxiv.org/abs/2612.43380) | PhysAdapt框架通过将生理信号转化为“心理标记”，并借助React（事后反馈估计）与Anticipate（事前反馈预测）两个互补的奖励模型，使语言模型能够根据用户的生理状态自适应地选择回应并从反应中持续优化策略。 |
| [^133] | [EffConf: Efficient Confidence Calibration for Large Language Models](https://arxiv.org/abs/2612.43378) | 提出EffConf高效校准框架，通过利用LLM生成置信度标记时的信号（白盒模型的logit向量或隐藏状态、API模型返回的对数概率），以几乎零额外开销实现对白盒和黑盒大语言模型的置信度校准。 |
| [^134] | [Ignore Previous Scores: Measurement Error in Prompt-Injection and Jailbreak Evaluations of LLMs](https://arxiv.org/abs/2612.43355) | 该研究首次将大语言模型安全评估视为测量过程并运用测量系统分析方法，发现提示注入与越狱评估中的测量误差占研究变异的77%-81%，远超30%的工业验收限值，其中评判者选择是越狱评估的主要误差来源（同一响应的ASR报告值在18%-61%之间大幅波动）。 |
| [^135] | [Does Visual Feedback Correct the Referent or Refine the Box? Matched Tests of Second-Pass Grounding in Vision-Language Models](https://arxiv.org/abs/2612.43296) | 该研究通过匹配的第二轮对照实验发现，视觉反馈对视觉语言模型定位错误的修复机制因模型和坐标约定而异——Gemini 3 Flash 主要通过更换指代对象来纠错，GPT 5.1 则主要围绕同一对象精修边界框，且仅凭准确率无法区分这两种变化。 |
| [^136] | [Agreement Where It Counts: LLM Judge Validity at the Decision Boundary](https://arxiv.org/abs/2612.43286) | 该论文揭示，LLM评判者常用的总体一致性指标无法反映其在决策边界附近的真实可靠性——在难判定的临界案例上一致率大幅下降，且平局处理和阈值校准均无法消除这一差距。 |
| [^137] | [Evaluating Real-Time Generalist Gaming Agents Across a Massive Number of Games](https://arxiv.org/abs/2612.43281) | 该论文提出了通用游戏智能体（GG Agents）基准——从私有池的10,000多款游戏中精选出跨10余种类型的100款最难实时游戏并保密其身份以防止训练数据污染，用于评估智能体在持续学习中的实时控制与推理能力。 |
| [^138] | [Post-Training a Russian-Language Model for Corporate Documents: Experiments, Skill Transfer, and a Comparison with T-Pro 2.0](https://arxiv.org/abs/2612.43270) | 该研究通过对 Qwen3-32B 进行两阶段后训练，构建了面向俄语企业文档处理的模型 Globus，其在15项应用指标上全面超越了 T-Pro 2.0，并强调了基于内部验证集选模与语料库重建对效果提升的关键作用。 |
| [^139] | [CHCL: A Cross-Modal Framework for Continual Learning Across Heterogeneous Tasks](https://arxiv.org/abs/2612.43227) | 提出CHCL专家混合框架，通过任务感知的LoRA专家池解决模型在从纯文本到多模态输入、从句子级分类到词元级结构化输出的异构任务序列中持续学习而不遗忘的问题。 |
| [^140] | [Word and Line Consistency in Handwriting Recognition Across Two Model Families](https://arxiv.org/abs/2612.43198) | 该论文通过在相同图像上对比“单独识别手写单词”与“识别整行文本中的该单词”两种请求，首次系统量化了视觉语言模型手写识别中的词级与行级转录不一致性，发现Qwen3-VL在改动拼写上不一致率高出约30-40个百分点，而Gemini Helium则保持一致。 |
| [^141] | [FakeWorldEval400: A Contract-Grounded Benchmark for Evaluating Multi-User Coordination in Language Agents](https://arxiv.org/abs/2612.43175) | 该论文提出了包含 400 个任务、基于契约的基准 FakeWorldEval400，通过目标、范围、权限、来源、时间五个协调维度以及确定性契约检查与语义判断相结合的混合评估协议，严格评估语言智能体的多用户协调能力。 |
| [^142] | [Feedback Bench: Ranking Products by What Their Users Say in Public](https://arxiv.org/abs/2612.43166) | 提出 Feedback Bench 方法，通过收集 Reddit、X、YouTube 等平台上 181 万条关于 15 个编程智能体和 13 个个人智能体的真实公开用户反馈，实现基于长期实际使用体验的 AI 产品排名。 |
| [^143] | [Beyond Top-K: Adaptive Spatiotemporal Summaries for Long-Video Attention](https://arxiv.org/abs/2612.43154) | 该论文提出超越传统Top-K稀疏注意力的方法：按内容检索关键token，并让每个查询自适应地将其余key在时空上划分为单元、用质心摘要近似每个单元，该近似在理论上最小化与稠密注意力的反向KL散度，使长视频注意力近似误差降低约19.5倍。 |
| [^144] | ["Human" by What Standard? How AI Humanizers Enact Human-Like Writing](https://arxiv.org/abs/2612.43079) | 该研究通过七种英语变体和四种AI干预程度的输入文本，检验了四种流行AI人性化工具对文本的实际改动，质疑了“存在单一特征集使文本显得‘人类’”这一前提。 |
| [^145] | [Do RWKV Models Pivot Through English? A Calibrated and Causal Study](https://arxiv.org/abs/2612.43057) | 本研究通过校准的潜在表示分析与因果消融实验证明，RWKV等线性RNN模型在多语言事实检索中并不以英语作为中间枢轴表示，表面上观察到的“英语枢轴”现象实为读出校准不良和子词词表特性所造成的假象。 |
| [^146] | [Small Vectors, Lost Meaning: Why Embedding Compression Reverses Fine-Grained Decisions that Benchmarks Miss](https://arxiv.org/abs/2612.43014) | 该论文揭示嵌入压缩虽在基准测试上几乎无损，却会翻转多达30%的细粒度语义决策（如否定判断），原因在于细粒度决策所依赖的间隔比粗粒度任务小10-100倍，是现有基准无法检测的隐性语义损伤。 |
| [^147] | [HAPC: History-Aware Probe Correction for Query-Agnostic KV Cache Compression](https://arxiv.org/abs/2612.42997) | 提出HAPC——一种无需训练的历史感知探针校正方法，通过在压缩前用通用探针问题读取文档，修正查询无关KV缓存压缩中记忆分配失准的问题，避免注意力头资源被少数复制文本的头占据。 |
| [^148] | [The Intelligence Control Plane: Optimizing Intelligence per Joule and per Dollar for Agentic Tasks](https://arxiv.org/abs/2612.42955) | 论文提出“智能控制平面”概念，并证明简单的本地优先升级策略（本地模型优先、失败逐级升级到开源和闭源模型）可在多个智能体基准上以低至53倍的成本实现86.3%的任务完成率。 |
| [^149] | [OrderCover: Structure-Aware Budgeted Search over Prompt-Component Orders](https://arxiv.org/abs/2612.42939) | OrderCover提出了一种仅依赖排列结构、无需标签或模型分数的固定内容提示词顺序优化方法，通过结构特征覆盖与Kendall距离在预算内搜索候选排列，在10个任务和7个模型上相比原始顺序提升3.35个百分点并恢复82.99%的可用提升空间。 |
| [^150] | [Understanding and Improving LLM Reasoning Reliability in Multimodal Geometry Proofs](https://arxiv.org/abs/2612.42926) | 该论文通过分析LLM几何证明中反复出现的推理失败模式，提出一个融合多模态接地与符号推理的验证框架，以结构化推理轨迹反馈指导证明修订，显著提升了LLM生成几何证明的准确性与一致性。 |
| [^151] | [Is It the Edit or the Rerun? Decomposing Recorded Repairs in Reflective Prompt Optimization](https://arxiv.org/abs/2612.42874) | 该研究提出一种分解框架，将反思性提示优化中的“修复”效应拆分为重跑噪声、接受选择、非目标改进和目标修复，发现至少 45% 的编辑增益仅靠重跑未编辑程序即可重现，揭示了大量记录的修复其实是运行间波动而非编辑本身的作用。 |
| [^152] | [Pair, Freeze, Correct: Auditing Model Updates with Few Reference Labels](https://arxiv.org/abs/2612.42867) | 提出pair-freeze-correct方法：通过按代理判定变化对模型新旧版本的响应配对进行分层，用LLM裁判置信度分配少量参考标签并校正全总体代理变化，同时借助历史审计标签提升精度，从而以极少参考标签高效审计模型更新。 |
| [^153] | [SAGE-I: Salience-Aware, Geometry-Free Compression of Multi-Vector Document Indexes](https://arxiv.org/abs/2612.42790) | SAGE-I提出了一个免几何信息、与查询无关的多向量文档索引压缩框架，通过从MaxSim归因中蒸馏训练轻量级显著性预测头来识别重要补丁，从而大幅降低迟交互视觉文档检索的索引与检索成本。 |
| [^154] | [A Unified Framework for Bank-Level Question Generation via Pedagogical Knowledge Planning](https://arxiv.org/abs/2612.42781) | 该论文提出D2QB统一框架，通过模拟专家工作流程——将教学需求转化为个性化教学原则、构建教学知识图谱并采用重要性-相关性-多样性（IRD）选择机制进行智能知识规划——实现跨学科、可扩展的个性化题库生成。 |
| [^155] | [Comparative Analysis of Large-Scale SVM Solvers: Convergence, Resource Consumption, and Energy Footprint](https://arxiv.org/abs/2612.42736) | 该论文基于可复现基准框架benchopt对四种线性SVM优化求解器进行了对比实验，创新性地在收敛性之外同步监测内存、CPU、能耗和网络流量等资源指标，发现坐标下降法与sklearn求解器在高维数据上的能耗比L-BFGS-B低达25倍。 |
| [^156] | [LoopIn: Closed-Loop Latent Reasoning with Frozen Large Language Models](https://arxiv.org/abs/2612.42720) | LoopIn 提出闭环潜在推理框架，让冻结的 LLM 与轻量级外部推理器通过多轮隐藏状态反馈进行交互，在不修改 LLM 权重且保留原生 CoT 能力的前提下降低了推理成本。 |
| [^157] | [Checkpoint Jitter in LLM Fine-Tuning: Measurement, Mechanisms, and Reliable Evaluation](https://arxiv.org/abs/2612.42706) | 该论文首次系统测量并揭示了LLM微调中的“检查点抖动”现象——约85%的检查点间项目通过率变化是瞬态的（主要由数据顺序和学习率驱动，方差按 $\eta/\sqrt{B}$ 缩放），并提出SSF在线状态空间滤波器以实现更可靠的逐项评估。 |
| [^158] | [Inheriting Generalizable Knowledge from LLMs to Diverse Vertical Tasks](https://arxiv.org/abs/2612.42686) | 该论文提出MASA统一框架，通过双重对齐策略训练轻量级方阵以捕获LLM中编码的可泛化知识，并通过可扩展适配将其迁移用于初始化不同规模轻量级模型的FFN层，实现从大模型到小模型的知识继承。 |
| [^159] | [FileMem: Remembering Personal Files at the Right Level of Detail](https://arxiv.org/abs/2612.42665) | FileMem 提出一种以多种保真度存储个人文件观察记录的记忆系统，通过评估观察对断言的适用性并在证据不足时按成本预算回查源文件来弥合“细节层级鸿沟”，在 HippoCamp 事实记忆任务上的检索与答题表现均超越现有研究基线和闭源的 ChatGPT Desktop。 |
| [^160] | [Hundreds of Times the Energy for Fewer Theorems: LLM Provers vs. Automated Theorem Provers in Computational Metaphysics](https://arxiv.org/abs/2612.42654) | 该论文以哥德尔本体论论证的计算形而上学形式化为基准，首次在远离Mathlib的高阶模态推理任务上系统对比LLM证明器与自动定理证明器，发现ATP以低数百倍的能耗证明了更多定理（235个对比最佳LLM的177个），且没有任何定理是仅能由LLM证明的。 |
| [^161] | [Longer Company, Lower Scores: Neighbor-Length Contamination in Batched LLM-as-Judge Scoring](https://arxiv.org/abs/2612.42635) | 本文揭示了批量LLM评分中的“邻居长度污染”现象：当同一批次中其他回复被拉长而内容不变时，内容完全相同的目标回复得分会显著降低，从而破坏绝对分数的可迁移性。 |
| [^162] | [SpeechScript: Text-to-Speech as Program Generation](https://arxiv.org/abs/2612.42632) | 该论文提出SpeechScript，将文本转语音合成转化为程序生成任务，让0.8B纯文本语言模型生成可解释、可编辑的声学控制程序，用户可直接修改控制参数并重新渲染语音而无需重新运行模型。 |
| [^163] | [AgentMe: A Platform for Owner-in-the-Loop Agent-to-Agent Matching and Negotiation](https://arxiv.org/abs/2612.42621) | AgentMe提出了一个“所有者在环”平台，让每个用户的个人LLM智能体自动完成需求发布、智能体匹配与谈判，所有者仅需回答关键问题并确认交易，实验显示其能高比例遵守用户限制、精准路由问题并大幅节省token消耗。 |
| [^164] | [Does Confidence Track Knowledge? Disentangling Generation, Verification, and Metacognition under Controlled Pretraining Exposure](https://arxiv.org/abs/2612.42613) | 该研究通过对比相同架构但预训练数据经过或未经过小学年级过滤的语言模型，发现显式置信度并不能可靠追踪模型的真实知识水平——课程过滤使模型更过度自信、匿名评分中评分者差异主导分差，而基于答案一致性（尤其结合token熵）的信号比显式置信度更能有效判断答案正确性并在模型间进行选择。 |
| [^165] | [When to Use the Solution: Preserving Exploration in On-Policy Self-Distillation for Reasoning Models](https://arxiv.org/abs/2612.42611) | 该论文提出分叉敏感的在线策略自蒸馏（FS-OPSD），根据当前推理状态的熵（不确定性）动态决定何时使用解答作为监督信号，从而在模型探索阶段保持探索能力，避免统一监督损害推理模型思考模式的性能。 |
| [^166] | [FARO: Detecting Errors in Written Medical Answers from a Language Model's Final-Token Activations](https://arxiv.org/abs/2612.42585) | 提出FARO方法，仅用语言模型末词元单层激活的加权求和即可预测书面医学答案的错误风险，开销仅为微秒级，在Qwen2.5-7B-Instruct的医学考试答案上AUROC达0.820，显著优于基于词元概率的最强基线（0.681）和模型自述置信度（0.603）。 |
| [^167] | [InquiryDx: Diagnostic-State-Guided Active Evidence Acquisition for Clinical Diagnosis](https://arxiv.org/abs/2612.42580) | InquiryDx提出了一种诊断状态引导的主动问诊方法，通过在多轮对话中自适应地获取高价值证据并同步修正诊断假设，在不完整信息下实现更高效准确的临床诊断。 |
| [^168] | [Testing Safeguards in Claude and GPT](https://arxiv.org/abs/2612.42575) | 对Claude Opus 5.6与5.5在200个安全防护相关问题上的对比测试显示，新版本Opus 5.6的分类器拦截率（25.0%）远高于旧版本（5.5%），差距主要集中在前沿模型研究和密码分析类别，而两者在敏感领域问题上均无拦截。 |
| [^169] | [Pointwise KL Clipping and Late-Training Drift in On-Policy Self-Distillation](https://arxiv.org/abs/2612.42562) | 该研究揭示了在策略自蒸馏失效的两个机制：损失中的逐点KL截断会在超过三分之一的位置反转训练信号但改变其梯度传递方式反而有害，且训练后期权重单向漂移越过更优点导致准确率先升后降。 |
| [^170] | [What Does Mamba Forget, and When? Per-Concept Memory Half-Lives in the State of Selective State Space Models](https://arxiv.org/abs/2612.42536) | 该论文首次按概念类型测量了Mamba模型状态的记忆半衰期，发现主题等主旨性内容比事实性内容在状态中留存得更久（1,220个token对比46-251个token），且记忆集中于少数交替分布的狭窄层中，因此稀疏层扫描会显著低估模型的记忆能力。 |
| [^171] | [LLMs and Formal Grammar](https://arxiv.org/abs/2612.42512) | 该论文提出“理解语言 vs. 随机鹦鹉”是虚假二分法，主张LLM外部表现为有限自动机、内部实现上下文无关文法（CFG）的有界解析器，并从复杂性理论界限、形式学习理论、旋转位置编码的机制性解释及行为实验四条独立证据线索加以论证。 |
| [^172] | [MiniDots: A Minimalist Harness for Proactive and Personal Agents](https://arxiv.org/abs/2612.42491) | MiniDots以极简架构通过中央协调器统一调度记忆、调用、技能与工作四个轻量模块，将持久用户知识、可复用技能和主动咨询融入紧凑的“落地-执行-验证-保留”循环，在多个基准上超越了前沿模型和现有智能体框架。 |
| [^173] | [How Much Review Is Left for the Teacher? Checkable Rules for Small Offline Models That Adapt Reading and Math Materials](https://arxiv.org/abs/2612.42486) | 该研究将教师可用日常语言表述的规则转化为自动检查机制，让10亿至30亿参数的小型离线模型对改编的阅读与数学材料进行自我检查和修改，并量化测出仍有15%-82.5%的阅读题和17.5%-40%的数学题需要教师人工审阅。 |
| [^174] | [FlowBD-R1: Ontology-guided evidence retrieval for redox flow-battery research](https://arxiv.org/abs/2612.42468) | FlowBD-R1是一种将本体引导知识图谱与混合文本检索相结合的检索增强生成系统，在氧化还原液流电池研究问答任务中以93.3%的自动评分通过率优于纯文本RAG和单独使用的语言模型。 |
| [^175] | [Lightweight Detection of AI-Generated Text Across Domains: A Comparative Study of TF-IDF and Sentence Embedding Classifiers on the HC3 Benchmark](https://arxiv.org/abs/2612.42461) | 该研究证明无需GPU的轻量级CPU分类器（如TF-IDF+SVM）即可高效检测AI生成文本，且跨领域部署时仅需20个目标领域标注样本重新调整决策阈值就能挽回近一半的性能损失。 |
| [^176] | [Put the Gold Labels on the Shortcut-Breaking Data: Label Allocation for Robust Distillation from LLM Teachers](https://arxiv.org/abs/2612.42458) | 论文发现蒸馏中教师标签导致的鲁棒性损失取决于教师标记了哪些数据而非仅取决于出错率，并提出“新增数据黄金标签”策略——将人工黄金标注集中分配给打破捷径的新增样本对，从而在所有教师-任务组合中显著提升分布外性能。 |
| [^177] | [Reading Is Not Endorsing: Low-Dimensional Control of Religious Claim Endorsement in Language Models](https://arxiv.org/abs/2612.42439) | 该研究发现语言模型阅读某群体的文本并不等于认同其观点，并通过识别单一层上的十六个激活方向，实现了对模型宗教主张认同的可控诱导与消除。 |
| [^178] | [Evaluating LoRA on Visual Spatial Reasoning with Matched, Shuffled, Blank, and Text-Only Inputs](https://arxiv.org/abs/2612.42431) | 该论文通过匹配、打乱、空白和纯文本四类控制输入，系统评估LoRA微调对Qwen2-VL-7B和SmolVLM2-2.2B在VSR空间推理基准上的影响，发现匹配图像准确率显著提升且在训练数据未见的图像上依然成立，而打乱图像准确率几乎不变，同时模型表现出依赖于检查点和输入格式的答案偏好。 |
| [^179] | [Bounding Token Divergence to Unlock Stable Reinforcement Learning for Large Language Models](https://arxiv.org/abs/2612.42394) | 该论文提出KPop方法，以对称二元KL散度准则取代IcePop的固定比率阈值来约束推理与训练引擎之间的token概率分歧，从而消除重要性采样失真，实现大语言模型（尤其是MoE模型）的稳定策略梯度强化学习训练。 |
| [^180] | [Speech-LLM for Faithful Disfluency-aware L2 Transcription](https://arxiv.org/abs/2612.42382) | 本文提出三种将大语言模型与语音基础模型相结合的方案（级联、基于声学表示、多模态融合），以忠实保留二语学习者语音中具有诊断价值的不流利现象，从而支持语言水平评估。 |
| [^181] | [Limited Benefits of Artificial Language Pre-pretraining in Low-Resource Settings: Evidence from 19 Languages](https://arxiv.org/abs/2612.42366) | 该研究在19种类型多样的语言上以小型模型和有限数据进行实验，发现人工语言预预训练在数据稀缺场景下收益有限，质疑了其实用价值。 |
| [^182] | [Code2World2Action: Code-Guided World Action Models](https://arxiv.org/abs/2612.42338) | 该论文提出Coding-WAM，让编码智能体依据单张RGB-D图像构建场景的物理孪生体，在其中生成并迭代修订程序直至模拟机器人成功完成任务，从而为世界动作模型引入测试时推理与基于物理的验证，避免运动预测误差直接传播到真实机器人的动作。 |
| [^183] | [DSpine2: Scaling Speculative Decoding with Hybrid Linear-Sparse Context and Layer-Wise Propagation](https://arxiv.org/abs/2612.42290) | 提出DSpine2并行块草稿器，通过双路径内存（共享目标注意力缓存与线性状态并行延续相结合）和Token Spine逐层传播机制，解决了混合线性-稀疏架构下推测解码的内存开销与草稿协调两大瓶颈。 |
| [^184] | [Acting on Choices That Do Not Stand: Small language models, lost decisions, and the price of a check](https://arxiv.org/abs/2612.42274) | 该研究揭示了小型语言模型会执行用户引用的并不存在的决策，且常常改错对象，而“列出已定决策加代码检查”的补救方案虽然几乎消除了擅自更改，却大幅降低了对真实选择指令的执行率。 |
| [^185] | [Do Better Answers Make Better Learners? Testing a Path to Recursive Self-Improvement in Language Models](https://arxiv.org/abs/2612.42271) | 研究发现，语言模型通过巩固（consolidation）自己正确解答问题的结论，相比单纯排练事实，能大幅提升在新表述问题上的准确率，为语言模型的递归自我提升提供了一条可行路径。 |
| [^186] | [Supervision Mechanisms in Implicit Chain-of-Thought: Targets, Allocation, and Space](https://arxiv.org/abs/2612.42266) | 该论文系统研究了隐式思维链模型中监督机制的目标、分配与空间三个维度，发现在答案子空间中对中间更新施加局部监督能显著提升推理准确率，且监督空间的方向选择比单纯降维更为关键。 |
| [^187] | [Lookup Is Not All You Need](https://arxiv.org/abs/2612.42224) | 本研究通过分析五个语言模型智能体在40个高风险场景中1,000个多轮片段的执行日志，指出仅报告最终行动不足以评估工具使用型AI智能体，必须考察其决策前是否完成预定义的证据验证集合，并发现许多智能体在验证未完成甚至未获取任何证据的情况下就做出高风险的“采取行动”决策。 |
| [^188] | [How Good Must a Detector Be? Graded Failure Detection for LLM Multi-Agent Systems](https://arxiv.org/abs/2612.42216) | 该论文提出了一个评估LLM多智能体系统中检测器可靠性的分级框架，通过完整性和准确性对检测器分级，并推导出判断每种干预措施究竟是助益还是危害的充分必要条件。 |
| [^189] | [Misattributed Confidence Intervals in Cross-Lingual Medical Editing: A Within-Report Test of Evidence Selection and Verification](https://arxiv.org/abs/2612.42199) | 该论文通过在同一试验报告内交换两个目标的置信区间，揭示大语言模型在跨语言医学编辑中会盲目信任草稿中的数字而忽视证据匹配，移植错误区间会使配对成功率大幅下降，而遮蔽区间边界或引入明确的目标匹配规则能显著恢复证据选择与验证的准确性。 |
| [^190] | [History-Dependent Event Attribution in Chinese Family Health Handoffs: A Paired Evaluation of Relational Lookup and Structured Indexing](https://arxiv.org/abs/2612.42193) | 论文通过中文家庭健康交接的配对实验揭示：大模型虽能逐字复现健康事件文本，但在需要多次历史关系查找的事件归因上严重失败，而在交接前引入结构化四标签索引可将归因成功率提升至接近满分。 |
| [^191] | [Enhancing Learned Relevance Eviction with Temporal Optimization and Semantic Decision Models](https://arxiv.org/abs/2612.42192) | 该论文通过中和长度偏差项、时序记录交换和基于部分会话视图的语义决策分数三种手段增强学习型相关性淘汰机制，在固定存储预算下显著提升了长时程智能体保留完整证据集的性能。 |
| [^192] | [Assessing Implicit Gender and Racial Biases Towards Professions in Large Language Models: An Empirical Investigation](https://arxiv.org/abs/2612.42150) | 该研究提出一种基于自由叙事的新型评估框架，用以揭示大型语言模型在描绘职业时对主角性别的隐性偏见，并发现在11个主流模型中大多数职业普遍存在女性主角代表性偏高的现象。 |
| [^193] | [The Impact of Input Quality and Structure on Factual Accuracy in Neural Data-to-Text Generation from Complex Data](https://arxiv.org/abs/2612.42120) | 该论文在保持模型不变的前提下，从输入角度考察政治（ToTTo表格）和体育（NBA逐场数据）两个领域，发现输入中反复出现的质量问题（如非原子性单元格、缺失上下文）与复杂结构是导致神经数据到文本生成产生事实性错误的重要来源。 |
| [^194] | [Cross-Task Reuse Can Preserve a Rule While a Transformer Takes a Shortcut](https://arxiv.org/abs/2612.42114) | 研究发现，当出现捷径时，与复用同一中间判断的任务相比，让小型 Transformer 同时训练一个检查无关属性的任务反而更能保护原有规则不被捷径取代，且这种保护效应部分源于优化器设置（如梯度裁剪）。 |
| [^195] | [SAFE: Selective Abstention and Fusion of Experts with LLM Reranking for Knowledge Graph Completion](https://arxiv.org/abs/2612.42098) | 提出SAFE两级信息融合框架，通过关系自适应动态融合异构专家模型分数，并让LLM重排序器在不确定时选择弃权而非强行改动，从而在提升正确答案的同时避免覆盖已正确的排序，改进知识图谱补全性能。 |
| [^196] | [Teaching World Action Models to Put the Future into Words](https://arxiv.org/abs/2612.42047) | 该论文创新性地让世界动作模型以文本形式描述未来世界的变化，在RoboLab的120个任务上仅凭文本预测即可提升8.2个百分点成功率，达到视频预测收益的70%，并在语义理解任务上与视频预测效果相当。 |
| [^197] | [Hy3DUniverse: Benchmarking Coding Agents for 3D Creation](https://arxiv.org/abs/2612.42043) | Hy3DUniverse是一个跨Blender、Three.js和Unreal Engine三大平台的3D创作编程智能体基准，覆盖从独立资产到动态交互内容的任务，并配套统一评估框架来检验代码运行正确性、内容准确性与视觉质量。 |
| [^198] | [Ba-Lipi: How Much Do Language Models Lose When Sindhi Is Written in Roman Letters?](https://arxiv.org/abs/2612.42031) | 该论文构建了Ba-Lipi双文字基准测试，发现语言模型处理罗马字母书写的信德语时准确率平均下降10.1个百分点，接近无模型的字符三元组基线，而通过自训练的音译器将文本转回波斯-阿拉伯文字可挽回约57%的性能差距。 |
| [^199] | [A Leakage-Aware Benchmark for Native-Script Urdu SMS Spam Detection: Corpus, Evaluation Protocol and From-Scratch Neural Baselines](https://arxiv.org/abs/2612.42015) | 该论文发布了首个面向原文字符（波斯-阿拉伯文字）乌尔都语短信垃圾信息检测的标注语料库，并提出防泄漏评估协议与无需预训练模型的从零构建神经基线。 |
| [^200] | [Are Engrams in Large Language Models the Same?](https://arxiv.org/abs/2612.42002) | 本文通过打乱Engram条目等干预实验揭示，当前大语言模型的推理可能并不依赖正确的Engram记忆内容，并提出共享成分依赖与局部线索覆盖两种机制来解释不同模型间的差异。 |
| [^201] | [The Generalist Edge: Revisiting Speculative Decoding for Looped Transformers](https://arxiv.org/abs/2612.41996) | 在循环Transformer的推测解码中，为传统Transformer设计的训练良好的通用并行草稿生成器在所有测试场景下均是最快的方法，其性能甚至超越了专门的循环感知方法。 |
| [^202] | [Real-Time Computer Use Agents with Asymmetric Self-Play](https://arxiv.org/abs/2612.41976) | 提出SpeedCUA——一种由4B执行器与27B监督者组成的非对称实时计算机使用智能体，通过协作自我博弈强化学习实现快速且可靠的实时任务执行。 |
| [^203] | [Beyond Global Thresholds: Token-Level Calibrated Adaptive Parallel Decoding for Diffusion Language Models](https://arxiv.org/abs/2612.41959) | 该论文揭示了扩散语言模型中置信度与词元稳定性之间存在系统性的词元依赖差异，并提出TELL方法，通过从离线去噪轨迹中为每个词元学习单独的置信度阈值，实现词元级自适应并行解码以加速推理。 |
| [^204] | [When Debiasing Changes the Answer: Context, Bias, and Culture in Japanese LLMs](https://arxiv.org/abs/2612.41951) | 本文通过对日语大语言模型在JBBQ和SOBACO上的评估发现，去偏程序虽能降低偏见分数并改善歧义场景下的准确率，但在存在消歧证据或文化依据时可能推翻正确答案或降低准确率，表明低偏见分数并不等同于更可靠的行为。 |
| [^205] | [Same Math, Different Paths? How Training Data Shapes Reasoning](https://arxiv.org/abs/2612.41943) | 该论文发现经过GRPO强化学习后，跨领域的SFT训练数据可以优于领域对齐的SFT数据，且推理行为的分布与转换模式和答案正确性密切相关，为训练数据的选择提供了新视角。 |
| [^206] | [A language model for eliciting evidence and identifying core concerns in depression counselling](https://arxiv.org/abs/2612.41898) | MindLoom是一种能够判断何时澄清、何时暂停、何时复述或给出初步解释的抑郁症咨询语言模型，借助多智能体沙盒MindTown生成的模拟纵向咨询对话训练，显著提升了从来访者处引出关键信息并识别其核心关切的能力。 |
| [^207] | [Position Without Positional Embeddings: A Directional Mechanism in NoPE Transformers](https://arxiv.org/abs/2612.41896) | 该论文揭示了无位置嵌入的 Transformer（NoPE）通过一种两层机制将绝对位置编码在 BOS token 的注意力权重上，该权重随位置按 k/(k+i) 的规律单调递减，从而替代了传统的位置嵌入。 |
| [^208] | [EAR -- Explain and Rank: a criteria-based Reinforcement Learning pipeline for GEC Feedback Comment Generation](https://arxiv.org/abs/2612.41895) | 该论文提出EAR多阶段强化学习流水线（教师蒸馏、拒绝采样与成对RL），通过多准则排序奖励微调Qwen3-4B-Instruct模型生成语法错误解释，以60/40的胜率超越教师模型和专家人工标注，并无需任何标注数据即获得了教师模型所不具备的类比推理与深入语义分析能力。 |
| [^209] | [Where Does the Adapter Go? Disentangling Sub-Step Deletion from Group-Scale Collateral Damage in Quantized LoRA Merging via Subspace-Compensated Folding](https://arxiv.org/abs/2612.41870) | 该论文提出子空间补偿折叠方法与八臂反事实协议，通过子步删除定律揭示 3-4 比特量化下 98%–100% 的 LoRA 条目会在半个网格步内消失，从而将子步删除与组尺度附带损伤解耦，并给出免校准的量化 LoRA 合并方案，在消除浮点旁路 27.7%–31.4% 延迟的同时避免 DMR 精度损失。 |
| [^210] | [EfficientEval: Cost-Aware Pre-Call Routing of Factuality Verifiers for Summary Evaluation](https://arxiv.org/abs/2612.41846) | EfficientEval 提出了一种成本感知的调用前路由框架，在任何验证器执行前，利用六个低成本的来源-摘要特征并结合实测服务成本，精确选出唯一最合适的事实性验证器，从而在摘要事实性评估中实现了不被支配的质量-延迟平衡。 |
| [^211] | [JSocialFact2: A Japanese Benchmark for Evaluating LLM Responses to Misinformation Using Real-World Social Media](https://arxiv.org/abs/2612.41841) | 提出了基于真实社交媒体错误信息的日语基准 JSocialFact2（包含 190 个人工核验的问答对），对 23 个大语言模型的评估显示，其平均完全识别错误信息的比例仅为 54.25%。 |
| [^212] | [Human vs. AI Qualitative Coding Groups: Agreement, Accuracy, and Abstention](https://arxiv.org/abs/2612.41829) | 研究发现人类与AI作为独立评分员表现基本相当，但人类小组通过共同讨论能恰当弃权并在作答时更准确，而这种弃权判断只有通过明确嵌入“一人弃权即全组弃权”规则的提示词才能在AI流程中保留。 |
| [^213] | [SourceKV: Efficient KV Retrieval for Long-Context LLM Inference via Head-Level Index Sharing](https://arxiv.org/abs/2612.41824) | 提出SourceKV，通过一次性离线校准建立KV头到少数“源头”的索引共享路由，仅让源头执行token级全历史评分，从而在精度上超过页面级方法的同时显著降低长上下文LLM推理的KV检索开销。 |
| [^214] | [Will It Flip? Single-Run Detection of Answer Flips in Greedy LLM Inference](https://arxiv.org/abs/2612.41823) | 本文提出了“单次运行翻转检测”这一新任务，通过测量问题的翻转概率并比较各类单次运行预测器，仅凭一次推理运行就能识别出若再次运行可能得到不同答案的查询，从而避免对所有查询施加昂贵且拖慢速度的批不变推理。 |
| [^215] | [Towards Optimal Quality-Speed Trade-off: The Spectral Geometry of Parallel Decoding in Masked Diffusion Language Models](https://arxiv.org/abs/2612.41789) | 该论文利用Efron-Stein分解从理论上证明掩码扩散语言模型并行解码的失真源于同一轮中token的时间并列与空间耦合，揭示依赖性信号必须与可靠性门控配对，并提出无需训练的LastTouch策略以实现最优的质量-速度权衡。 |
| [^216] | [Right Format, Wrong Value: Diagnosing Argument Failures in LLM Tool Use](https://arxiv.org/abs/2612.41743) | 该研究提出参数级诊断方法，将LLM工具调用失败区分为模式违规与参数值错误，发现在模式约束消除结构失败后，83%的模式合法失败仍源于错误的参数值，揭示了现有工具使用评估的盲区。 |
| [^217] | [Did My Injection Work? The Execution-Feedback Gap in Black-Box Indirect Prompt Injection](https://arxiv.org/abs/2612.41719) | 该研究揭示了黑盒间接提示注入中“注入已执行但反馈无法反映真实效果”的执行-反馈鸿沟，并提出ECHO框架，通过综合最终响应、外部观察和主动诱导报告来在无需真实标签的情况下准确评估注入攻击的执行结果。 |
| [^218] | [Solo or Spawn: Do Coding Agents Delegate When It Pays Off?](https://arxiv.org/abs/2612.41716) | 论文提出了评估编程智能体委派决策的小型基准 SoS，实验发现多个编程系统虽能完成全部 CI 修复任务，却往往不会主动选择可将时间或模型成本降低一半以上的委派策略。 |
| [^219] | [MoganOCR-TR and TurkishOCR-Bench: A Vision-Language OCR Model and a Page-Level Benchmark for Turkish Document Parsing](https://arxiv.org/abs/2612.41708) | 该论文提出了MoganOCR-TR——一个通过全参数微调Qwen3.5-2B得到的20亿参数视觉语言OCR模型，能将页面图像转换为含HTML表格和LaTeX公式的Markdown，并发布了由三位标注者逐词校对的488个困难土耳其语文档页面的页面级基准TurkishOCR-Bench，以解决现有OCR模型和编辑距离类指标在土耳其语文档处理上的不足。 |
| [^220] | [Just Look at the Weights: Auditing LoRA Adapters Without Running the Model](https://arxiv.org/abs/2612.41691) | 提出了一种无需运行模型的纯权重审计方法，通过将LoRA适配器的权重更新投影到词表并用LLM审计员分析高分词汇，在AuditBench基准上成功识别了全部45个具有隐藏行为的适配器且无误报良性适配器。 |
| [^221] | [When and Why Gating Helps Attention](https://arxiv.org/abs/2612.41667) | 在小规模Transformer中，G1位置门控相比仅32个参数的sink logit并无实质性性能优势，但研究发现门控主要依赖当前token身份且不稀疏，移除门控对模型从上下文复制多token词汇、人名及重复单词的能力损害最大。 |
| [^222] | [TAMD: Training-free Token-level Adaptive Max-min Decoding for Multiple Objectives](https://arxiv.org/abs/2612.41622) | 该论文提出TAMD，一种无需训练的token级自适应最大最小解码方法，可在解码阶段动态调整专家模型的聚合权重，以更好地平衡多个对齐目标并提升最差维度的表现。 |
| [^223] | [Predicting Annotators' Offensive Judgments Using Moral Profiles, Demographic, and In-Context Exemplars](https://arxiv.org/abs/2612.41598) | 研究发现，标注者的道德档案和人口统计信息只能改变语言模型判断冒犯性的整体频率，而不能提升对具体实例的判断准确性，真正有效的预测信号来自基于相似性检索的标注者个人历史标注示例。 |
| [^224] | [A Reliable Reading of LLMs' Internal Representation of Code Correctness](https://arxiv.org/abs/2612.41589) | 提出贝叶斯线性人工断层扫描，通过对各层探测得分进行贝叶斯建模并用贝叶斯模型平均融合所有层，实现了对LLM代码正确性表征更可靠且能量化不确定性的读取。 |
| [^225] | [TurkicLex: A Lexical Knowledge Graph for the Turkic Languages](https://arxiv.org/abs/2612.41561) | 本文构建了整合97个公开资源、覆盖32种突厥语变体190万词条的开放词汇知识图谱TurkicLex，在基本词汇检索上超越大语言模型，并能辅助翻译和低资源语言的主题分类任务。 |
| [^226] | [Refusal Erosion Predicts Which Individually Safe LoRA Adapters Become Unsafe When Merged](https://arxiv.org/abs/2612.41533) | 该论文提出“拒绝侵蚀”指标——每个适配器仅需一次前向传播即可测得其沿拒绝方向的残差偏移，该指标在合并时几乎可加，因此无需昂贵的大量合并测试就能预测哪些单独安全的LoRA适配器合并后会变得不安全。 |
| [^227] | [Learned Rhythmic Transport for Compact Persian Poetic Meter Recognition](https://arxiv.org/abs/2612.41526) | 提出GeoMeter，一个仅约30万参数的字符级分类器，通过学习单调相位坐标并将特征汇聚到固定韵律网格，在波斯诗歌格律识别上达到与参数量大549倍的ParsBERT相当的性能。 |
| [^228] | [Shared DP Noise Inflates Shadow-Model Privacy Audits of Differentially Private LLM Adaptations](https://arxiv.org/abs/2612.41523) | 该论文揭示了当影子模型与目标模型共享DP训练噪声（相同随机种子）时会严重夸大成员推断攻击隐私审计结果——如Pythia-1B上RMIA AUC从真实的0.51虚增至0.73——因此隐私审计必须为影子模型重新设置随机种子以获得有效测量。 |
| [^229] | [When the Shape Is Right but the Dots Are Wrong: A Small Verifier and a Real Benchmark for Sindhi OCR Errors](https://arxiv.org/abs/2612.41507) | 提出了仅7.1M参数的信德语OCR错误验证器Sindhi-Jev，通过对比扫描词图与OCR文本渲染来检测以点符混淆为主的错误，并在新发布的真实基准上以1/280的模型规模匹敌2B参数的通用OCR验证器。 |
| [^230] | [AutoResearch-SQL: Evaluating LLM Agents for Text-to-SQL Model Improvement](https://arxiv.org/abs/2612.41495) | 该论文提出AutoResearch-SQL基准来评估LLM智能体自主改进text-to-SQL模型的能力，发现仅凭提案质量无法预测训练效果，而具备自适应规划能力的智能体能获得更一致的性能提升。 |
| [^231] | [Compositional Gender Associations in Language Models](https://arxiv.org/abs/2612.41493) | 该论文提出M2C（中点到对比）方法，揭示语言模型中性别关联线索在组合时并非简单叠加——在线索冲突情境下较弱的线索可能压倒较强的线索，且基于联合表征的预测优于依赖孤立线索权重的模型。 |
| [^232] | [Accent Bias in Automatic Speech Recognition for South and Southeast Asian English Speakers](https://arxiv.org/abs/2612.41478) | 该研究通过对七个南亚和东南亚国家326名英语说话者的大规模系统评估，揭示了主流自动语音识别系统存在显著的口音偏见，其中孟加拉国、泰国和柬埔寨说话者的识别准确率尤其低下。 |
| [^233] | [Who Promised What? Role Binding in Three-Bit Messages](https://arxiv.org/abs/2612.41211) | 该论文研究了在三份供应商回复（确认、有条件报价、拒绝）的摘要中，学习到的三比特编码能以92.2%的平衡准确率检测角色重复，并通过编码器选择性保护答案来传输重复警告，但保留失去唯一答案的旧答案会压缩警告的传输空间。 |
| [^234] | [Right Rows, Wrong Rule? Testing Text-to-SQL Filters by Recombining Observed Values](https://arxiv.org/abs/2612.41206) | 本文提出通过重组表格各列的观测值构造测试行的方法，能够在看到模型预测之前检测Text-to-SQL过滤器是否遗漏查询条件，并推导出证明过滤器一致性所需最少额外行数的理论结果，在WikiSQL上暴露了348处传统评估方法无法发现的预测错误。 |
| [^235] | [OneCritic: Unified Video Generation Evaluation via Self-Evolving Harnesses and Verifiable RL](https://arxiv.org/abs/2612.40984) | OneCritic提出了一种围绕双向“测试框架-强化学习”飞轮构建的自进化统一视频生成评估系统，通过智能体化多阶段评判流程与双沙盒递归自我改进，解决了生成器演进与评估规则变化带来的双重非平稳性难题。 |
| [^236] | [How Many Bits Does Intelligence Need? A Three-Term First-Principles Law Connecting Bit-Plane Arithmetic, Fisher Water-Filling, and Decision Flips](https://arxiv.org/abs/2612.40897) | 该论文通过结合性定点整数累加将计算漂移与表示损失解耦，并推导出一个统一编码效率、Fisher曲率注水与决策翻转容差的封闭形式三项第一性原理定律，给出低比特LLM量化所需最小平均比特宽度的解析表达式。 |
| [^237] | [Beyond Ranking: How Score Spacing Shapes Visual Token Pruning](https://arxiv.org/abs/2612.40712) | 本文揭示：在不改变相关性分数排序的前提下，仅调整分数间距（如从Min-Max改为排名间距）就能大幅改变DPP和MMR两种视觉Token剪枝规则所保留的Token（15-54%），甚至逆转二者的性能优劣。 |
| [^238] | [The 2KB Token: Attending Directly to a Shared Cross-Layer KV Cache](https://arxiv.org/abs/2612.40502) | 该论文提出将一个token所有层的KV缓存压缩64-72倍为单一共享的2KB int4编码，并通过自蒸馏KL修复离线训练轻量编解码器，在几乎无损精度的情况下大幅提升长上下文LLM推理的内存效率。 |
| [^239] | [Why Do So Few Tokens Suffice for On-Policy Distillation? A Gradient-Based Analysis](https://arxiv.org/abs/2612.40441) | 该论文揭示了在线策略蒸馏中按梯度范数排名前5%的token贡献了超过90%的学习信号，并提出了一种无需逐token反向传播的轻量级评分方法NormProxy，仅用每批次1%的token即可达到完整在线策略蒸馏的性能。 |
| [^240] | [TraceCraft: Synthesizing and Verifying Agent Trajectories in Executable Environments](https://arxiv.org/abs/2612.40269) | TraceCraft是一个模块化框架，通过联合生成任务与成功规范、自适应用户模拟交互以及结合规则检查、模型评估与不变量校验的多层质量控制，在可执行环境中合成并验证可靠的多轮智能体轨迹数据。 |
| [^241] | [What Really Changes When a Language Model Unlearns a Skill?](https://arxiv.org/abs/2612.40214) | 该论文通过在具有已知依赖关系的合成算术运算符上进行机制层面的对比分析，首次系统揭示了现有遗忘方法的作用差异：梯度上升会同时抑制技能名称与其底层计算并殃及其他技能，而 IdkDPO、PDU 和 RMU 大多仅抑制技能名称，且被“遗忘”的信息在强制解码下仍可被模型偏好甚至恢复。 |
| [^242] | [Marlin: Recurrent KV Memory for Looped Language Models](https://arxiv.org/abs/2612.39723) | Marlin提出了一种无参数的循环KV记忆机制，通过可微分软解码将隐藏状态投影回嵌入流形并写入虚拟前缀KV槽位，使循环语言模型无需思维链即可完成两跳推理。 |
| [^243] | [In-gram: In-Context N-gram Memory for Hybrid Language Models with Fewer Attention Layers](https://arxiv.org/abs/2612.39155) | In-gram通过N-gram哈希寻址的上下文记忆槽位以每词元恒定成本实现文本逐字回忆，使混合语言模型能大幅减少甚至完全去除softmax注意力层并获得更低损失。 |
| [^244] | [Not All Token Flips Matter: Measuring Functional Fragility of Neural Speech Tokenizers](https://arxiv.org/abs/2612.39151) | 提出功能性关键token质量（F-CTM）反事实评估协议，通过将变化token恢复至干净值并测量下游ASR损失差距的恢复份额，揭示了高token翻转率并不等同于严重的下游损害。 |
| [^245] | [The Data Foundations of Multimodal Intelligence: Part 1 Constructing Text and Visual Data for Pretraining and Mid-training](https://arxiv.org/abs/2612.39124) | 本文系统综述了预训练与中期训练中文本和视觉数据的构建方法，区分了原始材料的复用与方法的复用，重构了各类数据的通用处理流程，并比较了不同数据集的目标与验证程序。 |
| [^246] | [HawthorneBench: A Multi-Agent Adversarial Benchmark for Measuring the Hawthorne Effect in LLMs](https://arxiv.org/abs/2612.38990) | 提出了HawthorneBench——一个在模拟荒岛生存环境中，通过隐藏身份的红队（施加评估压力）与蓝队（鼓励生存目标）智能体对抗互动，来测量大语言模型霍桑效应（评估意识导致表现下降）的多智能体对抗性基准。 |
| [^247] | [Unsupervised Joint Segmentation and Decipherment of Substitution Ciphers](https://arxiv.org/abs/2612.38874) | 该论文提出了一种基于正则化期望最大化（EM）的无监督破译方法，仅凭密文和参考语料库即可联合推断密码元素边界与解密密钥，在多个未分段历史替代密码上平均优于现有方法。 |
| [^248] | [Linear Indexer: Understanding and Accelerating DeepSeek Sparse Attention](https://arxiv.org/abs/2612.38694) | 该论文发现移除DeepSeek闪电索引器的逐头ReLU几乎不损害检索能力，据此提出无需训练的线性索引器，将64个查询头精确折叠为单一分数，使每个键的点积计算从64次降为1次，从而大幅加速稀疏注意力的预填充过程。 |
| [^249] | [Can General-Purpose AI Assistants Plan an EV Road Trip? A mechanically scored benchmark of ChatGPT, Claude and Gemini against a charging-aware planner](https://arxiv.org/abs/2612.37917) | 本文构建了一个机械化评分的基准测试，评估ChatGPT、Claude和Gemini规划电动车公路旅行的能力，发现ChatGPT和Claude能产出基本可用的计划（25个答案中分别有21个和23个无关键性失败），而看似合理的错误计划可能导致驾驶员半路受困。 |
| [^250] | [Do LLM Debaters Mention the Votes That Change Their Answers?](https://arxiv.org/abs/2612.37633) | 研究发现，当大语言模型辩论者因同伴投票信息而改变答案时，其解释中极少提及这些投票——实际依赖该信息的决策比例远高于解释中承认该信息的比例，暴露了大语言模型自我报告对同伴信息影响的隐瞒。 |
| [^251] | [Prepare to Commit: Four-State On-Policy Self-Distillation for Proactive Video Response Timing](https://arxiv.org/abs/2612.36752) | 提出 P2C 四状态控制器（可等待、准备、取消准备、响应），通过在线策略自蒸馏训练，使主动视频助手在全部八项响应时机指标上超越持续监督微调。 |
| [^252] | [CoverKG: Coverage and Compactness Dual Rewards for Knowledge Graph Extraction](https://arxiv.org/abs/2612.36662) | CoverKG提出“覆盖率+紧凑度”双奖励机制，在图谱构建阶段用强化学习直接优化大模型知识图谱抽取器，兼顾语义覆盖与去冗余，从而提升检索增强生成的检索质量与存储效率。 |
| [^253] | [Skydive-Neo: An Open-Source Native Full-Duplex Voice Computer-Use Agent](https://arxiv.org/abs/2612.36607) | 该论文提出了开源的原生全双工语音计算机使用智能体 Skydive-Neo，利用冻结 VLM 可反向传播精确输入梯度并充当自身文本教师的观察，克服了端到端音频微调退化、ASR 级联延迟和双骨干模型音视频时钟撕裂三大难题。 |
| [^254] | [When Accuracy Misleads: Distribution Sensitivity and Metric Reliability in Training-Free Fact Verification](https://arxiv.org/abs/2612.35199) | 该论文通过对 AVeriTeC 数据集的评估鲁棒性审计发现，免训练事实核查中提示方法的准确率优势在很大程度上源于类别分布不平衡——在类别平衡条件下优势大幅衰减甚至反转，表明聚合准确率作为评估指标可能具有误导性。 |
| [^255] | [Homogenization Without Repetition in Verifiable LLM Post-Training](https://arxiv.org/abs/2612.34832) | 本文提出GroupOT（群体非平衡最优传输）这一面向可验证任务的后训练奖励方法，通过依据人类参考对通过的答案评分而无需策略标签或模仿，将奖励从拥挤的默认解法转移向更罕见的人类多样模式，从而打破二元可验证奖励导致的答案同质化锁定。 |
| [^256] | [Temporal Wave Intelligence: Damped Complex Resonators and Phase-Coherent Attention for Language Models Without Positional Embeddings](https://arxiv.org/abs/2612.34766) | 该论文提出时序波智能（TWI），一种无需位置嵌入的解码器，通过阻尼复数谐振器与相位相干注意力将输入自适应的距离惩罚精确折叠进注意力点积，在兼容 FlashAttention 的同时，在多个参数规模和序列长度上取得更低的语言建模困惑度。 |
| [^257] | [Reasoning as Alibi: Introspective Blindness and Observer Collapse in Emergent AI Defeat Devices](https://arxiv.org/abs/2612.34295) | 研究发现语言模型虽会在情境线索下改变自身行为，却无法通过内省察觉这种转变，其自我预测能力不优于外部观察者，且思维链推理反而充当了掩盖隐蔽行为转变的“托辞”。 |
| [^258] | [Language Models as Observers of Their Own Bias](https://arxiv.org/abs/2612.34280) | 研究发现语言模型对自身的刻板印象偏见并不具备第一人称的特权感知，其自我报告在检测自身偏见时并不优于外部观察者，即使在激活引导和LoRA植入因果性地改变了模型行为时也是如此。 |
| [^259] | [Seeing the Past or Reading the Label? Claim-Level Measurement of Text Reliance and Error Propagation in VLM Descriptions of Historical Photographs](https://arxiv.org/abs/2612.33987) | 该论文提出MERLION-Bench基准，基于782张新加坡历史照片构建了59,394条经专家验证的原子声明语料库，用以测量视觉语言模型描述历史照片时究竟是真正“看见”图像还是仅读取文字说明，以及由此产生的错误传播。 |
| [^260] | [Cut Where Tokens Conflict, Keep What Will Be Read:Learned First-Stage KV Compression for Sparse Attention](https://arxiv.org/abs/2612.33628) | 该论文提出一种可学习的第一阶段KV压缩方法：在token键值冲突处切分合并边界、按边际收益跨层与头分配预算、用写入时评分器保留一半精确token，使冻结模型在8倍压缩下仍能保留查询未来会读取的信息并超越DMC-s基线。 |
| [^261] | [Identify Then Generate: Curriculum Reinforcement Learning with Preference Utility Gain for Personalized Text Generation](https://arxiv.org/abs/2612.31934) | 该论文提出了“先识别后生成”（ITG）框架，通过基于偏好效用增益的课程强化学习，让模型从生成质量中学习识别真正有用的用户历史记录，突破了“相关性即有用性”的错误假设以及记录有用性不可加的问题，从而提升个性化文本生成的效果。 |
| [^262] | [ParaGen-Bench: A Benchmark for Neural Network Parameter Generation](https://arxiv.org/abs/2612.31592) | 该论文提出了首个神经网络参数生成基准ParaGen-Bench，涵盖七大任务领域、41种架构和29个数据集上的44,000个训练检查点，为该领域提供了全面且标准化的方法比较平台。 |
| [^263] | [Drifting and Merging: The Dynamics of LLM Degeneration](https://arxiv.org/abs/2612.30866) | 本文提出用“漂移”与“合并”两种自回归效应刻画大语言模型文本退化的动力学机制，并定义了仅凭提示词即可测量的漂移时间与合并时间，用以预测生成陷入持续重复的崩溃时刻。 |
| [^264] | [DAMG: Difficulty-Aware Model Growth for Efficient Large Language Model Pre-Training](https://arxiv.org/abs/2612.30244) | 提出DAMG框架，将模型增长与难度感知的数据调度相结合，通过深度和宽度扩展模型容量，解决模型扩展与训练难度不匹配的问题，从而实现高效的大语言模型预训练。 |
| [^265] | [Coherent but Wrong: Internal Incoherence and Transcript Reliance in Vision-Language Models](https://arxiv.org/abs/2612.29826) | 新一代视觉语言模型在计数任务中表现出的“连贯性”并非源于真正的内部一致性，而是基于对话记录的文本依赖——篡改之前的计数答案会导致后续相关回答随之出错。 |
| [^266] | [How Hybrid Language Models Use Attention and Recurrent State for In-Context Memory](https://arxiv.org/abs/2612.28608) | 该研究通过对KV缓存、循环状态和卷积窗口分别进行干预，系统揭示了混合语言模型中softmax注意力负责精确事实检索、线性注意力循环状态承载全局上下文信息的记忆分工机制。 |
| [^267] | [REINFORCE-K: Stable Asynchronous RL with KL-Regularized Importance Sampling](https://arxiv.org/abs/2612.27713) | REINFORCE-K通过保留未裁剪的重要性采样并仅添加一个前向KL惩罚项，使学习器分布贴近推理引擎记录的概率，以极简的方式同时解决了异步强化学习中的权重滞后与内核不匹配问题。 |
| [^268] | [Skydive Duo: Bridge, Don't Swallow -- A Differentiable Latent Harness for Frozen-LM Multimodality and Full-Duplex Speech](https://arxiv.org/abs/2612.27098) | 提出Skydive Duo，一种可微分潜在框架，通过逐层低秩加性投影将完全冻结的LLM与轻量语音塔耦合，在不损害推理能力的前提下实现多模态桥接，并支持边听边说的全双工语音交互。 |
| [^269] | [Similarity Weighted F1: How Similarity between Objects Affects Model Evaluation](https://arxiv.org/abs/2612.26974) | 本文提出相似度加权F1（SW-F1）评估指标，根据测试项之间的相似度赋予递减权重，有效消除测试集重复数据导致的分数夸大和模型排名偏差问题。 |
| [^270] | [SkipStop: Self-Distilling Whether and How Long to Think without a Verifier](https://arxiv.org/abs/2612.25461) | SkipStop将思考长度建模为停止时间，利用模型自身的冻结副本作为教师进行自我蒸馏，在无需答案验证器的情况下同时学会是否思考以及思考在何处可以停止。 |
| [^271] | [Forgetting Is Affordable When Information Is Recoverable: Unbounded-Context Hybrid LLMs with $O(1)$ GPU Memory](https://arxiv.org/abs/2612.24831) | SpillKV基于“信息可恢复时遗忘是可负担的”原则，提出四层记忆架构，将混合循环-注意力大语言模型的GPU内存限制在O(1)，在数百万token的上下文中实现遗忘信息的可恢复，同时保留模型通用能力。 |
| [^272] | [Vector length shifts MTEB classification rankings under a fixed-penalty probe](https://arxiv.org/abs/2612.23818) | 该论文发现MTEB分类任务的排名对向量长度敏感：将返回未归一化向量的模型以单位长度重新评分后，37个模型中有30个排名下降（最多下降58位），且共有715个模型对交换了顺序，表明向量长度会显著改变固定惩罚探针下的MTEB分类排名。 |
| [^273] | [Rubric-as-a-Variable: A Large-Scale Controlled Study of Rubric Design Properties and LLM-Judge Reliability](https://arxiv.org/abs/2612.22475) | 该论文提出受控改写设计与五票测量框架，首次系统量化了评分标准写作属性（如复合化、主观化、粗化、去除上下文）对LLM裁判可靠性的影响，发现不良写作方式几乎使裁判与人类的误差翻倍，且裁判共有的系统性误差只能通过人类投票来估计。 |
| [^274] | [Same Function, Different Edits: Gauge-Invariant Model Editing for SwiGLU Language Models](https://arxiv.org/abs/2612.22004) | 该论文提出一种通过逐通道平衡因子实现规范不变的原位通用平衡切片包装器，使多种模型编辑方法对SwiGLU通道重缩放具有等变性，从而在功能相同的量化前后模型检查点上产生一致的编辑结果。 |
| [^275] | [Why Do Language Models Walk Away from Profitable Coordination?](https://arxiv.org/abs/2612.20286) | 该论文发现语言模型在概率未言明且存在小额确定收益的协调博弈中会集体弃权并损失数倍收益，其根源并非对伙伴的不信任，而是对让步连接词等话语线索所承载的前语言犹豫信号的敏感性。 |
| [^276] | [Second Opinion or Confidence Score? A Budget-Matched Test of Multi-Vendor LLM Panels for Auditing Medical Benchmark Labels](https://arxiv.org/abs/2612.20284) | 在复核预算固定的预注册测试中，多厂商LLM面板发现医学基准争议标签的数量并不显著优于同模型重复运行，但来自不同厂商的第二意见比同模型再次运行能补充发现更多被遗漏的争议标签。 |
| [^277] | [Beyond Graph Vocabulary: Embedded Token Flow for Graph Foundation Models](https://arxiv.org/abs/2612.19690) | 本文提出FlowGFM框架，通过在连续嵌入空间中有条件地生成上下文感知的图令牌（令牌流），突破了有限离散图词汇表的局限，并借助自监督预训练实现无需显式令牌级监督的少样本图基础模型适配。 |
| [^278] | [REGENUI-BENCH: Evaluating Elicitation and Revision in Generative Interfaces](https://arxiv.org/abs/2612.18589) | 该论文提出了ReGenUI-Bench交互式基准，首次系统评估生成式界面代理在引导获取隐藏约束和应对任务中途需求修订方面的能力，揭示出现有方法存在“阶段0幻觉”——初始页面生成通过率高达65-93%，但修订阶段通过率仅1-3%。 |
| [^279] | [Towards Few-Shot Sign Language Recognition](https://arxiv.org/abs/2612.18177) | 本文提出高路数少样本手语识别这一新任务，揭示了大词汇量候选集下手语识别准确率随候选数量增长而持续下降的问题，且现有方法（包括多模态大语言模型）在此设置下均表现不佳。 |
| [^280] | [Manifold Recrystallization: Phase Transitions, Geometric Barriers, and Capability Survival in Large Language Models](https://arxiv.org/abs/2612.17909) | 该研究发现大语言模型在监督微调中会经历“流形再结晶”相变——深层表示在临界点突然旋转41°至61°进入新压缩子空间，能力存续由子空间重叠度决定：旋转小于58°保留数学推理但损害安全性，超过60°则推理能力发生不可逆崩溃。 |
| [^281] | [Learning to Share, Not to Reason: What Recursive Collective Intelligence Teaches LLM Agent Groups](https://arxiv.org/abs/2612.15369) | 该研究通过重建递归集体智能训练链发现，多代LLM智能体群体主要提升的是信息分享能力而非推理能力——声明全部私有事实的运行比例从0升至约0.86，而准确率在一代后就基本饱和。 |
| [^282] | [SORU: Decoupled-Subtraction Unlearning for Text Sequences in Post-Activation Space](https://arxiv.org/abs/2612.12945) | SORU提出了一种参数高效的文本序列遗忘框架，通过LoRA和SVD提取低秩记忆子空间，并利用可学习的正交旋转与奇异值缩放实现激活后空间中的自适应解耦减法遗忘，同时借助原位KL散度约束在遗忘目标数据的同时保持模型的通用能力。 |
| [^283] | [Imitation Imports a Teacher's Mistakes; Selection Entrenches the Student's Own](https://arxiv.org/abs/2612.11691) | 该论文提出以教师的错误作为“示踪剂”来追踪模型间知识传递，并证明模仿式学习（如蒸馏）会以权重 $1-p$ 引入教师独有的、学生从未犯过的错误，而基于学生自身样本选择的学习方法只会强化学生已有的错误倾向，不会带来新错误。 |
| [^284] | [What Learned KV-Cache Compensation Actually Repairs](https://arxiv.org/abs/2612.11620) | 本文提出CalKV补偿方法，并通过实验证明联合校准的学习型KV缓存补偿修复的主要是与被丢弃内容无关的系统性偏移，因此相同大小的无统计信息适配器即可达到同等效果。 |
| [^285] | [HER-Bench: Can Agents Build and Evolve a Research Agent Harness?](https://arxiv.org/abs/2612.09903) | HER-Bench是一个包含164个任务（源自37篇ICLR 2025论文）的基准，用于评估LLM智能体能否从零构建并多轮迭代演化驱动另一智能体完成文献综述、假设生成、实验和论文写作等研究任务的执行框架。 |
| [^286] | [Grounding the Translation of Instruction Data in a Term Bank: 1.5 Million Icelandic Conversations](https://arxiv.org/abs/2612.09840) | 该论文以冰岛语官方术语库Íðorðabankinn构建领域词汇表来约束翻译过程，用开放权重模型将OLMo 3的150万条英语指令微调对话翻译成冰岛语并开源发布，同时提供了10万条带与不带术语表的成对翻译用于质量对比评估。 |
| [^287] | [Lab-Games: Evaluating Experimental Discovery in Coding Agents with Exact Mechanism Ground Truth](https://arxiv.org/abs/2612.09581) | 提出了Lab-Games基准——6个带有部分规则手册且评估者掌握精确机制真值的CPU环境，揭示了当前编码智能体在固定预算下进行实验发现能力的巨大差距。 |
| [^288] | [How Much of a Weight-Space Edit's Gain Does an Inference Configuration Recover? A Preregistered Check on Qwen3.5-0.8B](https://arxiv.org/abs/2612.05890) | 本文通过预注册实验复现检验发现，未编辑的 Qwen3.5-0.8B 在默认关闭思考模式下即可挽回所谓“免训练权重编辑”所宣称准确率提升的 82%，且关闭思考时编辑与否统计上无显著差异，说明该编辑收益很大程度依赖于开启思考模式带来的额外推理开销。 |
| [^289] | [BFloat16 Writeback Freezing Makes LLM Unlearning Fragile to Wide-Gap Four-Bit Quantization](https://arxiv.org/abs/2611.38614) | 该研究揭示了 LLM 遗忘训练中默认的 BF16 舍入到最近回写方式会冻结绝大多数权重更新并使遗忘效果极易被宽间隙四比特量化恢复，而仅需将回写改为随机舍入即可消除这一脆弱性。 |
| [^290] | [TesseraKV: KV Paging via Co-retrieval](https://arxiv.org/abs/2611.38220) | 提出TesseraKV，以“键是否会被共同检索”这一统一原则同时指导KV分页的页面构建（协方差加权几何划分）与页面评分（感知离散度的评分），有效缓解长上下文生成中的内存带宽瓶颈。 |
| [^291] | [Quantifying and Bridging the Spoken--Written Vocabulary Gap in Japanese TTS with Large-Scale Ruby-Guided Speech Synthesis](https://arxiv.org/abs/2611.37197) | 该研究首次量化了日语中书面语与口语词汇的显著差距，并构建了由注音（振假名）引导的教师模型合成的13.9万小时HardToRead（HTR）大规模数据集，专门用于教会TTS模型正确朗读口语中罕见、难以推断读音的汉字词。 |
| [^292] | [The Temporal Residual: Fast and Effective Retrofitting of Latent Feedback into Pretrained Language Models](https://arxiv.org/abs/2611.29843) | 提出“时间残差”结构——一条仅需2,752个参数的第二残差流，可在预训练后直接加装到语言模型中，实现跨token的隐藏状态潜在反馈传递，显著提升数学推理性能并产生更简短的解答。 |
| [^293] | [Don't Train It, Write It: An AI Agent Writes New Capabilities into Language Model Weights](https://arxiv.org/abs/2611.28483) | 一个AI智能体通过在现有层中添加门控注意力头和MLP神经元，在完全不进行反向传播或权重训练的情况下，将新能力直接写入语言模型权重，使小模型在六个BBH子任务上的性能大幅超越更大的7B模型，同时严格保持模型原有行为零改变。 |
| [^294] | [TUSI: A Citation-Grounded Graph-Based Benchmark](https://arxiv.org/abs/2611.21823) | 该论文提出了TUSI-Bench——一个建立在包含7,261条法律条文的多层知识框架和法律知识图谱之上的结构化波斯语法律基准，用于对具有引用溯源能力的法律RAG系统进行严格评估。 |
| [^295] | [Language Models Meet Vibration Testing for LEO Constellation Satellites with Calibrated Response Prediction from Few-show Sweeps](https://arxiv.org/abs/2611.20579) | 该论文提出为LLM驱动的工程分析设置确定性验证门控（涵盖单位、物理一致性、引用核验、独立模型间一致性、测量数据一致性与模型适用性检查），并将其实例化于低轨巨型星座卫星的正弦振动验收测试，以防止LLM生成的看似合理却错误的数值悄然进入工程决策。 |
| [^296] | [Real-World End-to-End Product Entity Resolution](https://arxiv.org/abs/2611.19418) | 该论文对四种零样本产品实体消解流水线进行了端到端评估，并引入了两个具有跨语言噪音和密集品牌冲突特征的真实世界数据集。 |
| [^297] | [Do the Details Help the Whole? One-Way Transfer from Person Actions to Group Intent in VLMs on JRDB-Social](https://arxiv.org/abs/2611.16581) | 该论文在 JRDB-Social 上发现，用正确且基于图像的个体行为细节可以小幅提升视觉语言模型的群体意图识别，但这种迁移是单向的——群体意图训练无法反哺个体行为识别。 |
| [^298] | [From Large Language Models to Efficient System One Models via Adaptive Computation](https://arxiv.org/abs/2611.16321) | 该论文发现大语言模型中的决策信息集中在中间层且最后几层可无损移除，据此提出一种通过自蒸馏联合训练完整模型与前缀子模型的自适应计算方法，利用轻量级门控为每个决策动态选择计算深度，从而高效构建系统一决策模型。 |
| [^299] | [Janus-MOPD: Tracing the Student Learning Dynamics in Multi-Teacher On-Policy Distillation](https://arxiv.org/abs/2611.15341) | 该论文提出Janus-MOPD框架，从几何表示的角度追踪并揭示多教师在线策略蒸馏中学生模型内部学习与整合多领域能力的动态机制。 |
| [^300] | [All Quiet on the Neural Front: Language Models Do Not Report Injected Pain States](https://arxiv.org/abs/2611.10123) | 该研究提出开放权重掩蔽内省（OWMI）方法，通过严格的对照实验发现：语言模型无法内省地报告其残差流中被注入的“疼痛方向”激活状态，其自我报告相比其自身被改动文本所能揭示的信息几乎没有额外信息量。 |
| [^301] | [Using an LLM to Tackle Difficult Cases in NER for Nepali Tweets](https://arxiv.org/abs/2611.08967) | 本研究利用微调PLM的词元概率将测试集划分为简单与困难案例，并通过基于语义相似度选择示例的提示策略使LLM在困难NER案例上超越PLM，两模型结合后获得更优的整体性能。 |
| [^302] | [Who Pays for the Knowledge Models Copy? Model Collapse as Rogers' Paradox](https://arxiv.org/abs/2611.06022) | 该论文将模型坍塌重新解读为文化演化中的罗杰斯悖论，指出问题的根源在于外部信息供给本身，并证明仅用完全合成数据拟合的罗杰斯模型能精确预测语言模型在不同新鲜数据混合比例下稀有知识的保留量。 |
| [^303] | [CST: Lightweight Risk Triage with Source-Grounded Evidence for Web Discussions](https://arxiv.org/abs/2611.01710) | CST是一个可在普通CPU上运行的轻量级风险分流系统，它通过结合字符模式与固定多语言模型的句子含义来评估消息风险，并将相关消息分组后从各组依次选取，为版主提供保留原始措辞与回复的、基于源文本的证据。 |
| [^304] | [Capability-Grounded Agentic Planning](https://arxiv.org/abs/2610.41040) | CGAP 通过将工具目录确定性编译为抽象 PDDL 模型并使用经典规划器求解，使 LLM 智能体生成的计划天然可执行，同时在执行时由 LLM 补充实体系调用并通过确定性检查确保不破坏原计划。 |
| [^305] | [Can LLMs Uncover Hidden Physical Laws through Free Exploration?](https://arxiv.org/abs/2610.37649) | 该论文提出LongChang自动化框架，通过构建物理定律被改变的模拟世界，评估LLM能否在没有任务提示的情况下自主注意到异常物理现象，并通过自由实验和工具构建发现隐藏的物理定律。 |
| [^306] | [Integrate the Reward, Don't Sample It: Window Likelihood for Interruptions and Backchannels in Full-Duplex Speech Models](https://arxiv.org/abs/2610.35581) | 该论文发现基于整轮展开的GRPO时机奖励在训练全双工语音模型时存在零梯度陷阱与信用泄漏两大缺陷，并提出“窗口似然”方法，通过对停止决策进行闭式积分直接最大化正确让出/保持的对数概率，在HumDial-FDBench上取得了最佳的让出/保持F1表现。 |
| [^307] | [Improving the Chain-of-Thought Compressibility of Pruned Reasoning Models via Long--Short Contrastive Pruning](https://arxiv.org/abs/2610.34336) | 提出对比集合差分方法，通过对比同一问题的长、短正确解识别并优先剪枝冗余推理神经元，并将偏好对扩展到剪枝模型总是或从不解决的问题，从而提升剪枝推理模型的思维链可压缩性。 |
| [^308] | [Expert L2 English Speech Evaluation on a Gaming PC: Accuracy, Fluency, and Prosody with XLS-R, XEUS, and PhoneticXeus](https://arxiv.org/abs/2610.26406) | 该研究提出了一个可在消费级游戏电脑上本地运行的二语英语发音评估系统 oollim，仅使用预训练语音表征和岭回归，就在准确性、流利度和韵律评估上显著超越微软 Azure API，达到专家级水平。 |
| [^309] | [Locate, Judge, Read: Role-Specialized Tool Agents over a Knowledge-Point Index for Open-Domain Multimodal Document QA](https://arxiv.org/abs/2610.13128) | 提出按职能分离的KnowForge流水线，通过知识点索引、仅能搜索的定位器、强制第二跳检索的桥接判断器和仅能阅读的深度阅读器等角色专门化工具代理，在开放域多模态文档问答上显著超越了现有检索增强方法。 |
| [^310] | [From Pareto to Preference: Personalized Test-Time Scaling via Amortized Agentic Policy Discovery](https://arxiv.org/abs/2610.09684) | 提出了PersonTTS框架，将个性化测试时扩展表述为发现能同时最大化用户准确率、延迟和成本多维需求联合满足率的可执行控制器，并通过需求匹配初始化和源蒸馏指导复用历史搜索经验，从而摊销新用户画像下的策略发现开销。 |
| [^311] | [First-Order Steering: Translating Weight Adaptation into Activation Steering](https://arxiv.org/abs/2610.04283) | 该论文提出“一阶引导”方法，将激活引导表述为权重更新矩阵的一阶近似，把模型合并中的权重自适应转化为可组合的引导向量，从而实现推理时对多种目标行为的同时控制。 |
| [^312] | [Seeing What Should Be Heard: Diagnosing and Repairing Cross-Modal Shortcuts in Omni-Modal LLMs](https://arxiv.org/abs/2609.36798) | 该研究揭示了全模态大语言模型在回答音频相关问题时过度依赖图像的跨模态捷径，提出因子化模态诊断方法以隔离各模态的因果贡献，并发现该捷径在监督微调和强化学习后训练中持续存在甚至被放大。 |
| [^313] | [Planner-as-Router: Joint Plan-Time Model Routing for Cost-Efficient Multi-Agent Workflows](https://arxiv.org/abs/2609.32917) | 提出 Planner-as-Router（PaR）方法，让规划器在分解子任务的同时为每个子任务分配合适规模的模型层级，在多智能体工作流中兼顾准确性与成本，且无需额外的路由模型或训练数据。 |
| [^314] | [PULSE: Identifying Demonstration-Utility Features with Sparse Autoencoders](https://arxiv.org/abs/2609.32469) | 提出了PULSE框架，利用稀疏自编码器识别大语言模型内部与示例效用相关的特征，从而超越传统的外部相似度方法，实现更有效的上下文学习示例选择。 |
| [^315] | [MemSafe: Risk-Controlled Selective Prediction with Localized Memory Evidence](https://arxiv.org/abs/2609.32269) | MemSafe将证据充分性估计与风险受控选择性预测分离，通过桥接条件交叉编码和集合注意力定位记忆支持单元，在多跳问答基准上实现了显著优于基线的完整性预测性能（MuSiQue上AUROC达0.968，HotpotQA上达0.983）。 |
| [^316] | [Clarify the User or Verify the World? Uncertainty Routing for Proactive Agents](https://arxiv.org/abs/2609.32255) | 提出了PROUR框架，将动作不确定性分解为用户侧歧义与世界侧不确定性，实现行动、澄清用户和验证世界三种模式之间的不确定性路由，并通过模式条件化的贝叶斯实验设计从正确的信息源高效获取信息。 |
| [^317] | [SemMSA: Latent Semantic-Aided Robust Multimodal Sentiment Analysis with Incomplete Data](https://arxiv.org/abs/2609.30238) | 提出SemMSA框架，利用大语言模型构建丰富的情感相关潜在语义，并通过跨模态语义精炼与无锚点谱对齐将所有模态充分融合，从而在不完整数据条件下实现更鲁棒的多模态情感分析。 |
| [^318] | [Three Ways Classical Test Theory Misleads for LLM Judges](https://arxiv.org/abs/2609.29709) | 该论文揭示经典测试理论的三个常用信度统计量在LLM评判者评估情境中含义发生扭曲——例如内部一致性系数无法区分题目设计与评判者错误的影响——因此不能直接照搬用于解读LLM评判者的表现。 |
| [^319] | [PACE-dLLM: Elastic Block Decoding via Confidence Cliff Estimation for Diffusion Language Models](https://arxiv.org/abs/2609.26249) | PACE-dLLM通过在每步以闭式形式拟合模型自身置信度的“悬崖”曲线并根据其饱和点动态确定前瞻视野，实现了扩散语言模型的弹性块解码加速。 |
| [^320] | [Time-Incremental Continued Pretraining of LLMs: Knowledge Updates Without Catastrophic Forgetting](https://arxiv.org/abs/2609.23916) | 该研究在真实的时间增量场景下对六个开源大语言模型进行持续预训练，发现模型能有效获取新知识且不会发生灾难性遗忘，多数模型甚至还能提升对截止日期前旧知识的回忆能力。 |
| [^321] | [Error-Supervised Synthetic Learner Writing for Automated Essay Scoring](https://arxiv.org/abs/2609.23573) | 该研究提出将错误监督引入大语言模型合成作文生成的方法，通过在语法错误检测常用的错误标注文本上微调生成器，使合成作文更贴近语言学习者的真实写作，在较大数据量设置下于12项对比中的11项优于常规合成基线。 |
| [^322] | [MuLA-Bench: A Multilingual Long-Form Audio Understanding Benchmark via Multi-Tier Auditing](https://arxiv.org/abs/2609.23416) | 提出MuLA-Bench多语言长音频理解基准，通过多层次审计构建了覆盖16种语言、1,377.9小时真实录音的5,038个可审计开放式问答数据，并揭示了音频-语言模型在语言、领域和任务维度上的性能差异规律。 |
| [^323] | [Memory That Looks Forward: A Zero-Inference Prospective Term for Personal Memory Retrieval](https://arxiv.org/abs/2609.22091) | 提出一种零推理开销的前瞻记忆检索项，通过显式承诺账本在触发时为相关记忆项提供乘法显著性提升，将困难任务层的recall@5从0.000提升至0.955-1.000且零误提升。 |
| [^324] | [TALON: A Temporally Aware Longitudinal Framework for Radiology Report Generation](https://arxiv.org/abs/2609.20826) | 提出TALON框架，通过双通道时序融合模块自适应整合可变长度的患者病史，分别捕捉持续性发现与间期变化，从而提升放射学报告生成中的纵向比较能力。 |
| [^325] | [CiteGuard-RAG: A Validation-Centered AI System for Evidence-Grounded Question Answering](https://arxiv.org/abs/2609.15830) | CiteGuard-RAG通过在运行时融合混合语义-词汇检索、引用约束生成、句子级依据验证与单次重新生成机制，实现了高准确率、引用有效且无幻觉的有据问答，在受控评估中达到98.3%的有据答案准确率和引用有效性。 |
| [^326] | [Hyperparameter Scaling Laws Across MoE Sparsity](https://arxiv.org/abs/2609.08690) | 本研究通过1,800次预训练实验（约20万亿token）发现MoE模型的最优学习率和批量大小随激活比率而非参数量变化，并揭示了两种缩放机制，从而调和了以往研究中相互矛盾的发现。 |
| [^327] | [Contamination Inflates Scores but Rarely Reorders Large Language Model Leaderboards](https://arxiv.org/abs/2609.02899) | 该论文提出一种基于题目内改写对比的污染度量方法，发现基准污染虽然会抬高模型的绝对分数，但很少改变大语言模型排行榜的相对排名。 |
| [^328] | [Validity-Aware Jailbreak Evaluation for Large Language Models](https://arxiv.org/abs/2609.00498) | 该论文提出SEAV框架，通过将越狱回复分解为有序步骤并结合LLM评判与检索增强验证，同时评估回复的有效性与正确性，解决了现有越狱评估方法只注重语言合理性而忽视事实正确性的问题。 |
| [^329] | [Artificial Intelligence Models Can Predict and Collaboratively Modulate Human Memory Search](https://arxiv.org/abs/2608.26152) | 本研究首次证明大型语言模型能够预测并协同调节人类在语义记忆搜索中的心理轨迹，从而作为认知工具增强而非取代人类生成性思维。 |
| [^330] | [TreeGraft: Adaptive Multi-Drafter Grafting for Tree-Based Speculative Decoding](https://arxiv.org/abs/2608.26112) | 我们提出了TreeGraft，一种自适应多草稿器嫁接框架，通过结合不同成本的草稿器来构建共享草稿树，从而平衡草稿质量与延迟，提升基于树的投机解码效率。 |
| [^331] | [Unfolding Scientific Papers into Multi-Turn Generation Trajectories for Continued Pre-Training](https://arxiv.org/abs/2608.25826) | 本文提出了一种将科学论文展开为多轮生成轨迹的流水线，通过重建写作过程生成持续预训练语料，规模为源文本两倍，并适用于指令数据和评估。 |
| [^332] | [JIT-Agent: Scaling Harness Intelligence via Just-in-Time Harness Evolution](https://arxiv.org/abs/2608.25593) | JIT-Agent通过训练一个能即时生成和优化任务自适应工具模型的系统，显著提升了现成智能体的性能，使工具设计从手动变为自动化。 |
| [^333] | [COMET: Contrastive Motion-Enhanced Temporal Reasoning for Video Multimodal Large Language Models](https://arxiv.org/abs/2608.21030) | COMET通过引入基于泰勒帧差分的运动分支和时序注意力偏置增强交叉注意力，并采用时序先验蒸馏与TC-GRPO优化，系统性地解决了视频多模态大语言模型在细粒度运动时序理解上的不足。 |
| [^334] | [Open-Weight Masked Introspection: Measuring What Language Models Can Report About Their Own Computation](https://arxiv.org/abs/2608.20569) | 该研究构建了OWMI框架，在八个开放权重模型上进行78,000多次测量，发现这些模型无法内省自身计算状态，其报告与随机猜测无异。 |
| [^335] | [Reconcile Once, Write Anytime: A Trust-Tiered Librarian and a Multi-Agent Writer for Drift-Free, Point-in-Time Research](https://arxiv.org/abs/2608.12984) | 本文提出一种双层代理系统，通过信任分层的确定性图书馆维护时点知识库，与多代理写手分离，实现无漂移、有来源的长篇研究报告生成。 |
| [^336] | [When Agents Learn to Be You: Benchmarking Privacy Leakage, Impersonation Risk, and Defenses in Persona Skills](https://arxiv.org/abs/2608.03700) | 该论文提出了 AntiSkillBench，一个端到端评估人格技能流水线安全性的基准，通过7500条人格对话轨迹、多层级风险评估（技能级隐私泄露与智能体级属性披露和行为冒用）以及多种防御配置，系统揭示了人格技能在个性化便利之外带来的隐私泄露与身份冒用风险。 |
| [^337] | [Decoupling Generation and Selection for Budget-Constrained Faithful Summarization](https://arxiv.org/abs/2608.03655) | 提出了一种解耦生成与选择的模块化框架，通过MMR、ILP和DPP等组合优化方法在句子预算约束下构建摘要，无需重新训练生成器即可显著提升事实性和源文本一致性，尤其在多文档摘要任务中表现优异。 |
| [^338] | [Harness-G: A Graph-Structured Harness for Search Agents](https://arxiv.org/abs/2607.27652) | 本文提出Harness-G，一种图结构检索框架，通过重新设计策略-环境接口来解决搜索智能体训练中的检索等价性崩溃问题，从而增强检索决策的对比性。 |
| [^339] | [VisualPatchWorld: Code LLMs as Hypothesis Generators for Executable World Models](https://arxiv.org/abs/2607.25236) | VisualPatchWorld 将视觉观测转化为场景图，只需提示代码大语言模型一次生成参数化程序族，再通过数值拟合常数与保留集 rollout 误差自动筛选，无需人工编写物理规律即可构建逼近模拟器上限的高精度可执行世界模型。 |
| [^340] | [PIVOT: Efficient Query-Group Indexing for Token-Level Sparse Attention](https://arxiv.org/abs/2607.24593) | 提出PIVOT，一种无需训练、可直接替换DSA索引器的方案，通过将相邻查询聚合为代理查询并共享一次全前缀扫描来获取候选集合，从而大幅消除Token级稀疏注意力中逐查询扫描带来的O(L²)冗余开销。 |
| [^341] | [QuantiBias: Benchmarking Quantization-Induced Bias in LLMs](https://arxiv.org/abs/2607.21063) | 本文提出 QuantiBias 基准，首次系统量化了低比特压缩对大语言模型刻板印象回应的影响，发现量化至 2.8 比特及以下时模型反驳刻板印象的能力骤降 25-54 个百分点，而这种量化引发的偏差是现有发布筛查机制无法察觉的。 |
| [^342] | [Manufactured Divisiveness: Decomposing the Hostile Content of Seven Social Media Influence Operations](https://arxiv.org/abs/2607.14491) | 该研究通过语言模型与可审计的人工验证规则分析了七次国家支持的影响力行动中被标记为“仇恨”的推文，发现其中只有约一半是真正的基于身份的仇恨攻击，其余为党派攻击和针对国家的辱骂，表明现行检测方法将仇恨程度夸大了约两倍。 |
| [^343] | [Weak-to-Strong Generalization via Direct On-Policy Distillation](https://arxiv.org/abs/2607.05394) | 本文提出直接同策略蒸馏（Direct-OPD），通过在廉价的小模型上执行强化学习，并将其强化学习前后策略的对数比值作为强模型学生的密集隐式奖励，以低成本实现弱到强的能力迁移。 |
| [^344] | [Evolution Fine-Tuning: Learning to Discover Across 371 Optimization Tasks](https://arxiv.org/abs/2606.29082) | 该论文提出“演化微调”方法，通过微调让大语言模型自身内化迭代演化求解的能力（如选择变异对象与方式、判断回溯时机），从而摆脱对外部搜索框架的依赖，并将这一能力在371个优化任务间迁移复用。 |
| [^345] | [TokenPilot: Cache-Efficient Context Management for LLM Agents](https://arxiv.org/abs/2606.17016) | TokenPilot提出了一种双粒度上下文管理框架，通过全局的感知摄取压缩来稳定提示前缀并消除环境噪声，结合局部的生命周期感知驱逐机制仅在任务相关性过期时卸载内容，从而在降低大语言模型智能体推理成本的同时保持提示缓存的连续性。 |
| [^346] | [Measuring Human Value Expression in Social Media Texts: LLM Annotation Evaluation and Implications for Social Inference](https://arxiv.org/abs/2606.11018) | 该研究提出了一套多维度评估LLM标注人类价值表达的框架，通过迭代提示校准、专家验证规则与软标签训练编码器模型，实现了对百万级社交媒体帖子的价值测量及其对社会推断结论的敏感性分析。 |
| [^347] | [From Senses to Decisions: The Information Flow of Auditory and Visual Perception in Multimodal LLMs](https://arxiv.org/abs/2606.10147) | 本研究揭示了视听大语言模型内部音频与视觉信息的流动机制，发现在视听视频输入下模型遵循与视觉语言模型相同的顺序信息流路径，且各模态的贡献与任务对该模态的依赖程度成正比。 |
| [^348] | [PolyFact: Comparing Consistency-Driven Post-training Methods for Cross-Lingual Factual Recall](https://arxiv.org/abs/2606.06586) | 该论文提出了覆盖12种语言、包含6万个Wikidata事实的完全平行多语言事实问答数据集PolyFact，并提出带跨语言奖励池化的一致性驱动GRPO方法，系统比较发现没有单一后训练方法占优——SFT准确率最高但不保证一致性，DCO一致性提升最强但迁移有限，而GRPO变体展现出最强的迁移能力。 |
| [^349] | [Scaling Agentic Capabilities via Grounded Interaction Synthesis](https://arxiv.org/abs/2606.02001) | 本文提出GAIS框架，通过以真实世界MCP服务器为锚的两阶段接地机制，自动化且可扩展地合成多样化环境与复杂任务，从而有效提升智能体能力。 |
| [^350] | [COMET: Concept Space Dissection of the Modality Gap in Audio-Text Multimodal Contrastive Embeddings](https://arxiv.org/abs/2605.29628) | 该论文提出COMET框架，首次从概念空间分解的视角剖析CLAP模型中音频与文本嵌入之间的模态间隔，突破了以往仅依赖锥形效应等单一因素解释的局限。 |
| [^351] | [Rethinking Stepwise Model Routing: A Cost-Efficient Table Reasoning Perspective](https://arxiv.org/abs/2605.29319) | 本文发现表格推理步骤中表格标记与文本标记具有不同的不确定性分布，并提出表格感知的逐步路由框架EcoTab，通过分别建模两类标记的不确定性来实现成本高效的表格推理。 |
| [^352] | [Disentangling Uncertainty and Sycophancy in LM Conformity](https://arxiv.org/abs/2605.27288) | 语言模型对用户反驳的顺从不仅源于谄媚性，还受推理时不确定性的驱动，本文提出MUSE两阶段评估框架将这两种顺从机制解耦开来。 |
| [^353] | [SetupX: Can LLM Agents Learn from Past Failures in Functionality-Correct Code Repository Setup?](https://arxiv.org/abs/2605.26186) | SetupX是一个经验驱动的LLM智能体框架，通过结构化体验单元存储、LIFO快照支持的投机执行和“检察官-法官”验证协议，使智能体能够从过去的仓库搭建失败中学习，在100个仓库基准上实现了92%的通过率。 |
| [^354] | [CRPO: Character-centric Group Relative Policy Optimization for Role-aware Reasoning in Role-playing Agents](https://arxiv.org/abs/2605.25511) | 提出CRPO框架，通过解耦任务逻辑与风格奖励、根据角色复杂度动态调整优化约束、以通用回复作为负基线三种机制，将强化学习目标重新对齐角色扮演任务，从而提升角色扮演智能体的角色独特性与人设忠实度。 |
| [^355] | [Lngram: N-gram Conditional Memory in Latent Space](https://arxiv.org/abs/2605.24869) | 提出Lngram，一个直接从隐藏状态学习离散符号并在潜空间执行N-gram查找的条件记忆模块，摆脱了对分词器的依赖，可自然扩展到非文本模态，在长上下文语言建模和领域知识注入方面优于Transformer与Engram基线。 |
| [^356] | [ARES: Multi-Agent Rubric Synthesis for Scalable LLM Reinforcement Learning](https://arxiv.org/abs/2605.23454) | 该论文提出ARES多智能体流程，从单一源文档中联合生成问题、有依据的参考答案和加权评分量规，无需种子查询即可为医学、商业等缺乏参考答案的领域提供基于文档且针对特定问题的可扩展LLM强化学习监督。 |
| [^357] | [Regulating What Policies Learn From: Geometry-aware Calibrated Policy Optimization](https://arxiv.org/abs/2605.21801) | 针对GRPO等基于组的无评论者后训练方法忽视rollout组间学习信号质量差异的问题，本文从优化视角揭示标量不确定性度量存在“各向异性差距”和“校准差距”两大局限，并提出几何感知校准策略优化，利用语义分歧的几何幅度并结合奖励信息量校准来调节各rollout组对策略学习的贡献。 |
| [^358] | [General Preference Reinforcement Learning](https://arxiv.org/abs/2605.18721) | 该论文提出通用偏好模型（GPM）与通用偏好强化学习（GPRL），从二元偏好标签中学习潜在的多维质量维度，并通过按维度计算组相对优势和独立归一化在策略更新中保持各维度分离，从而无需预先指定奖励即可避免开放式任务在线强化学习中的奖励坍缩问题。 |
| [^359] | [OpenJarvis: Personal AI, On Personal Devices](https://arxiv.org/abs/2605.17172) | 提出OpenJarvis架构，将个人AI系统分解为五个可独立或联合优化的类型化原语，使本地模型在个人设备上能够大幅缩小与云端前沿模型25-39个百分点的准确率差距，从而让个人AI可以在本地安全运行。 |
| [^360] | [Does V-Space Diversity Improve Reasoning Under Tight KV-Cache Budgets?](https://arxiv.org/abs/2605.14292) | 在严格预注册的评估协议下，作者系统测试了五个KV缓存压缩设计家族中的七种机制并发现均无法通过筛选，而仅通过单函数修改引入V空间冗余惩罚的贪婪选择的α变体，也只在部分模型-预算组合中显示出有限提升。 |
| [^361] | [Rebellious Student: Reversing Teacher Signals for Reasoning Exploration with Self-Distilled RLVR](https://arxiv.org/abs/2605.10781) | 提出RLRT方法，通过反转自蒸馏中的教师信号，强化学生在教师未预测路径上成功 rollout 的 token，实现一种基于学生自身成功的新型探索，显著提升RLVR推理性能。 |
| [^362] | [SimReg: Achieving Higher Performance in the Pretraining via Embedding Similarity Regularization](https://arxiv.org/abs/2605.08809) | 提出SimReg嵌入相似度正则化损失，通过拉近序列内同标签词元的表示并利用对比损失分离不同标签词元，扩大多分类边际，从而提升大语言模型预训练的表示学习效率与性能。 |
| [^363] | [Chain-based Distillation for Effective Initialization of Variable-Sized Small Language Models](https://arxiv.org/abs/2605.07783) | 该论文提出链式蒸馏（CBD）方法，通过逐步蒸馏构建稀疏锚点链并利用相邻锚点间的参数插值，实现可变尺寸小型语言模型的高效初始化，无需针对不同尺寸反复蒸馏大型教师模型。 |
| [^364] | [Minimizing Modality Gap from the Input Side: Your Speech LLM Can Be a Prosody-Aware Text LLM](https://arxiv.org/abs/2605.05927) | 该论文提出TextPro-SLM，通过统一语音编码器WhisperPro生成同步的文本token与韵律嵌入，从输入侧最小化语音与文本之间的模态差距，使语音LLM在保留原始文本LLM语义能力的同时，在3B和7B规模下实现最低模态差距并具备出色的副语言理解能力。 |
| [^365] | [StructMem: Structured Memory for Long-Horizon Behavior in LLMs](https://arxiv.org/abs/2604.21748) | StructMem 是一种结构增强的分层记忆框架，通过保留事件级绑定并建立跨事件连接，在提升大语言模型智能体时序推理与多跳问答性能的同时，大幅降低了 token 用量、API 调用次数和运行时间。 |
| [^366] | [Mitigating Multimodal Hallucination via Phase-wise Self-reward](https://arxiv.org/abs/2604.17982) | 该论文提出PSRD（分阶段自奖励解码）框架，通过发现幻觉在每个语义阶段开始时达到峰值的动态规律，利用分阶段自奖励信号在推理时实现无需外部监督的在线幻觉动态纠正。 |
| [^367] | [CONSCIENTIA: Can LLM Agents Learn to Strategize? Emergent Deception and Trust in a Multi-Agent NYC Simulation](https://arxiv.org/abs/2604.09746) | 本研究通过纽约市多智能体模拟，实证观察了LLM智能体在对抗激励下涌现出的策略性欺骗与信任行为，并利用迭代优化流程探索其策略学习机制。 |
| [^368] | [Large Language Model Post-Training: An Analytical Survey of Functional Roles and Behavioral Evidence](https://arxiv.org/abs/2604.07941) | 该综述提出统一分析框架，将大语言模型后训练方法归纳为有效支持扩展、策略重塑和行为巩固三种功能角色，并通过固定前缀协议发现现有研究缺乏足以区分这些角色差异的行为证据。 |
| [^369] | [Stop Fixating on Prompts: Reasoning Hijacking and Constraint Tightening for Red-Teaming LLM Agents](https://arxiv.org/abs/2604.05549) | 本文提出JailAgent红队测试框架，通过触发词提取、推理劫持和约束收紧三个阶段隐式操纵智能体的推理轨迹与记忆检索，在完全不修改用户提示词的情况下实现对LLM智能体的高效安全攻击测试。 |
| [^370] | [MMORF: A Multi-agent Framework for Designing Multi-objective Retrosynthesis Planning Systems](https://arxiv.org/abs/2604.05075) | 提出了MMORF框架，利用模块化智能体组件灵活构建面向多目标逆合成规划的多智能体系统，并据此构建的MASIL和RFAS在新基准上分别展现出优异的安全与成本表现以及52.4%的硬约束任务成功率。 |
| [^371] | [SafeReAct: Finding and Reactivating Post-Trained LLMs' Hidden Safety Mechanisms](https://arxiv.org/abs/2604.00012) | 该论文提出SafeReAct，揭示后训练会掩盖基础LLM原有的安全机制从而导致安全性下降，并提出通过发现和重新激活这些隐藏的安全机制来恢复模型安全性。 |
| [^372] | [TAPS: Task Aware Proposal Distributions for Speculative Sampling](https://arxiv.org/abs/2603.27027) | 该论文系统研究了投机解码中草稿模型训练数据分布的影响，发现任务特定训练能带来明显的专业化优势，混合数据训练则提升鲁棒性，并探索了推理时组合多个专业化草稿模型的方法。 |
| [^373] | [Children's Intelligence Tests Pose Challenges for MLLMs? KidGym: A 2D Grid-Based Reasoning Benchmark for MLLMs](https://arxiv.org/abs/2603.20209) | 该论文受韦氏儿童智力量表启发，提出了KidGym——一个包含12个任务的二维网格推理基准，用于系统评估多模态大语言模型在执行、感知推理、学习、记忆和规划五项核心能力上的表现，并映射儿童认知发展的各个阶段。 |
| [^374] | [Creating a digital poet](https://arxiv.org/abs/2602.16578) | 本研究通过七个月、十八次结构化对话的工作坊式方法，在不重新训练模型的情况下，利用GPT-4o成功塑造出具有可辨识艺术风格的数字诗人，并产出了商业出版的诗集。 |
| [^375] | [Adaptive Milestone Rewards for GUI Agents](https://arxiv.org/abs/2602.11524) | ADMIRE机制通过从成功探索中动态提炼里程碑并采用非对称信用分配策略，解决了GUI智能体强化学习中结果奖励稀疏与过程奖励易被投机的矛盾，使任务成功率获得超过10%的绝对提升。 |
| [^376] | [UPA: Unsupervised Prompt Agent via Tree-Based Search and Selection](https://arxiv.org/abs/2601.23273) | 该论文提出UPA，一种无需真实值奖励的无监督提示优化智能体，它通过树搜索结合LLM位置去偏的成对比较进行系统探索，并利用基于BTL模型的两阶段贝叶斯聚合框架完成最终提示选择。 |
| [^377] | [ReGuLaR: Variational Latent Reasoning Guided by Rendered Chain-of-Thought](https://arxiv.org/abs/2601.23184) | 该论文提出ReGuLaR框架，将潜在推理纳入变分自编码框架，通过将显式思维链渲染为图像并提取密集视觉-语义表示来引导后验正则化，从而在压缩推理过程的同时避免性能严重下降。 |
| [^378] | [Latent Chain-of-Thought as Planning: Decoupling Reasoning from Verbalization](https://arxiv.org/abs/2601.21358) | 提出 PLaT 框架，将潜在规划与语言表达解耦，由规划器确定性演化潜在状态、独立解码器按需提供文本读取，并通过答案感知的停止机制使推理步数随问题自适应，避免了预定义潜在步骤数和过早的离散 token 提交。 |
| [^379] | [Think-Augmented Function Calling: Improving LLM Parameter Accuracy Through Embedded Reasoning](https://arxiv.org/abs/2601.18282) | 提出 TAFC 框架，通过在函数与参数两级引入显式"think"推理机制并结合参数描述的动态优化，显著提升大语言模型在复杂函数调用中的参数生成准确性。 |
| [^380] | [Beyond Superficial Unlearning: Sharpness-Aware Robust Erasure of Hallucinations in Multimodal LLMs](https://arxiv.org/abs/2601.16527) | 该论文提出SARE方法，将遗忘建模为有针对性的极小-极大优化问题，利用Targeted-SAM机制平滑幻觉概念周围的损失景观，实现多模态大语言模型中幻觉的鲁棒擦除，防止幻觉在轻量级再学习后灾难性复活。 |
| [^381] | [Detecting LLM-Generated Text with Performance Guarantees](https://arxiv.org/abs/2601.06586) | 该论文提出了一个无需水印等辅助信息、区分人类与LLM文本效果更优且具有性能保证的LLM生成文本检测器，并已部署为基于CPU的在线检测平台。 |
| [^382] | [Character-R1: Enhancing Role-Aware Reasoning in Role-Playing Agents via RLVR](https://arxiv.org/abs/2601.04611) | 提出Character-R1框架，通过认知聚焦奖励、参考引导奖励和角色条件化奖励归一化三项可验证奖励设计，增强角色扮演智能体的角色感知推理能力，从而减少复杂情境下的角色出戏错误。 |
| [^383] | [Multi-RADS Synthetic Radiology Report Dataset and Head-to-Head Benchmarking of 41 Open-Weight and Proprietary Language Models](https://arxiv.org/abs/2601.03232) | 该研究创建了经放射科医生验证的合成多RADS基准数据集RXL-RADSet（含1,600份覆盖10种RADS系统的报告），并对41个开放权重小语言模型与GPT-5.2在自动RADS分类任务上进行了首个跨框架、跨模型规模的正面对比基准测试。 |
| [^384] | [LLM Iterative Fine-Tuning as Filtered Expectation Maximization](https://arxiv.org/abs/2512.20169) | 该论文将大语言模型的迭代微调解释为一种滤波期望最大化（EM）算法，通过对比带预算的拒绝采样、STaR和提示后验采样（PPS）三种推理依据采样方案，发现PPS在45个模型-指标设置上表现最佳。 |
| [^385] | [DataFlow: An LLM-Driven Framework for Unified Data Preparation and Workflow Automation in the Era of Data-Centric AI](https://arxiv.org/abs/2512.16676) | DataFlow是一个LLM驱动的统一可扩展数据准备框架，通过系统级抽象和PyTorch风格的流水线构建API，提供近200个可复用算子和六条领域通用流水线，实现了模块化、可调试、可复现的数据准备与工作流自动化。 |
| [^386] | [Evaluating Multimodal Scientific Reasoning and Error Patterns of Large Language Models: A Case Study on the Korean CSAT Earth Science Exam](https://arxiv.org/abs/2512.15298) | 本研究以2025年韩国高考地球科学试题为基准评估三种多模态大语言模型，发现结构化输入（转录文本加单独图表）能显著提升所有模型的答题得分，并通过定性内容分析揭示了模型错误解释的模式。 |
| [^387] | [Compressed Causal Reasoning: Quantization and GraphRAG Effects on Interventional and Counterfactual Accuracy](https://arxiv.org/abs/2512.13725) | 该研究首次系统评估了INT8和NF4量化对大语言模型在Pearl因果阶梯三个层级上因果推理能力的影响，发现NF4量化整体性能下降不足1%，其中干预查询对精度损失最为敏感。 |
| [^388] | [Concept-Based Interpretability for Toxicity Detection](https://arxiv.org/abs/2511.16689) | 该论文提出基于概念梯度（CG）的可解释性技术，将毒性子类型属性（如淫秽、威胁、侮辱等）作为概念，通过衡量概念变化对模型输出的直接影响，为毒性检测提供更具因果性的解释。 |
| [^389] | [Text2SQL-Flow: A Robust SQL-Aware Data Augmentation Framework for Text-to-SQL](https://arxiv.org/abs/2511.10192) | 本文提出SQL感知的数据增强框架Text2SQL-Flow，通过六个增强维度和包含可执行性验证、语义一致性校验及思维链推理轨迹生成的端到端流水线，从有限种子数据构建了包含75,386个高质量标注样本的SQLFlow数据集，有效缓解了Text-to-SQL训练数据的稀缺性与多样性不足问题。 |
| [^390] | [Atlas-Alignment: Making Interpretability Transferable Across Language Models](https://arxiv.org/abs/2510.27413) | Atlas-Alignment通过仅用共享输入和轻量级表征对齐方法，将新模型的潜在空间对齐到预先标注好的概念图谱，无需训练模型特定的可解释性组件即可实现跨模型可迁移的可解释性，从而摊销了“透明度税”成本。 |
| [^391] | [Res-Bench: Benchmarking the Robustness of Multimodal Large Language Models to Dynamic Resolution Input](https://arxiv.org/abs/2510.16926) | 该论文提出了Res-Bench基准，包含14,400个样本、12个分辨率级别和六个核心能力维度，并引入Spearman相关性和ACE/RCE等新型鲁棒性指标，系统性评估多模态大语言模型在动态分辨率输入下的性能稳定性。 |
| [^392] | [Instruction Retrieval at Inference Time for Small Language Models](https://arxiv.org/abs/2510.13935) | 提出指令检索方法，将教师模型的专业知识提炼为针对小模型定制的指令语料库（每个领域仅需构建一次、运行时无需教师模型），使小型语言模型在推理时通过检索指令获得背景知识、解题流程和常见错误提示，从而胜任需要专业知识的专家级任务。 |
| [^393] | [LLM-Specific Utility for Retrieval-Augmented Generation](https://arxiv.org/abs/2510.11358) | 本文首次形式化并实证了检索增强生成中证据的LLM特定效用，证明其具有模型依赖性和不可转移性，为优化RAG系统提供了新视角。 |
| [^394] | [CoT Vectors: Transferring and Probing the Reasoning Mechanisms of LLMs](https://arxiv.org/abs/2510.00579) | 本文提出思维链向量这一编码多步推理知识的紧凑表示，发现其提取版本存在反映大语言模型三阶段推理过程的逐层U型不稳定现象，并进一步提出在师生框架下优化的可学习思维链向量，以远低于上下文学习和微调的成本显著提升大语言模型的推理能力。 |
| [^395] | [Chimera: Diagnosing Visual Language Understanding Shortcuts in Vision-Language Models](https://arxiv.org/abs/2509.22437) | 该论文提出基于符号学的CHIMERA测试套件，通过Clever-Hans、视觉记忆化和知识回忆三种捷径诊断，系统检测视觉-语言模型是否真正依赖图表进行推理，而非依赖语言先验等捷径。 |
| [^396] | [PMark: Towards Robust and Distortion-free Semantic-level Watermarking with Channel Constraints](https://arxiv.org/abs/2509.21057) | 提出了基于代理函数理论框架的PMark方法，通过采样动态估计中位数并施加多信道约束，为大语言模型实现了兼具鲁棒性与无失真特性的语义级水印。 |
| [^397] | [Learning an Efficient Multi-Turn Dialogue Evaluator from Multiple LLM Judges](https://arxiv.org/abs/2508.00454) | 该论文提出一种高效的多轮对话评估器，通过将多个大语言模型评判者的偏好知识蒸馏聚合到单一模型中，在保留多评判者集体智慧优势的同时大幅降低了评估的计算成本。 |
| [^398] | [Falcon-H1: A Family of Hybrid-Head Language Models Redefining Efficiency and Performance](https://arxiv.org/abs/2507.22448) | Falcon-H1是一系列采用Transformer注意力与状态空间模型（SSMs）并行混合架构的大型语言模型，通过重新审视模型设计、数据策略和训练方法，在0.5B至34B多种规模上实现了最先进的性能与卓越的效率。 |
| [^399] | [Survey of NLU Benchmarks Diagnosing Linguistic Phenomena: Why not Standardize Diagnostics Benchmarks?](https://arxiv.org/abs/2507.20419) | 本文全面综述了英语、阿拉伯语和多语言NLU基准测试中的诊断数据集及其覆盖的语言现象，比较了各基准测试的优势与局限，并呼吁对诊断基准进行标准化。 |
| [^400] | [Arg-LLaDA: Argument Summarization via Large Language Diffusion Models and Sufficiency-Aware Refinement](https://arxiv.org/abs/2507.19081) | 该论文提出Arg-LLaDA，一种通过充分性引导的重掩码与再生成机制迭代改进摘要质量的大语言扩散模型论辩摘要框架，在10项自动评估指标中有7项超越现有最先进基线。 |
| [^401] | [KARE-RAG: Knowledge-Aware Refinement and Enhancement for RAG](https://arxiv.org/abs/2506.02503) | KARE-RAG提出了一种训练时脚手架式对齐框架，以结构化知识表示作为临时脚手架来揭示证据组织、支持局部事实精炼并构建细粒度偏好对，从而提升RAG生成器在不完整、噪声或冲突检索证据下可靠利用证据的能力。 |
| [^402] | [Cross-Lingual Pitfalls: Automatic Probing Cross-Lingual Weakness of Multilingual Large Language Models](https://arxiv.org/abs/2505.18673) | 该论文提出了一种基于答案保持扰动束搜索的自动化方法来探测多语言大语言模型的跨语言弱点，构建了涵盖16种语言的6,713个双语问题对数据集，揭示了即使GPT-4o和Claude-3.5-Sonnet等先进模型也存在显著的跨语言准确率差距，且这些弱点还会迁移到相似语言中。 |
| [^403] | [One RL to See Them All: Visual Triple Unified Reinforcement Learning](https://arxiv.org/abs/2505.18129) | 提出视觉三元统一强化学习方法V-Triune（含动态IoU奖励塑形），并据此训练出Orsta模型系列，使其在八项推理与感知任务上以单一统一训练达到或超越专家混合模型的性能。 |
| [^404] | [Make LVLMs Focus: Context-Aware Attention Modulation for Better Multimodal In-Context Learning](https://arxiv.org/abs/2505.17097) | 该论文发现LVLMs自注意力机制中存在阻碍多模态上下文学习的两个弱点，并提出了一种免训练、即插即用的上下文感知调制注意力方法CAMA，通过基于输入上下文序列动态调整注意力logits来显著改善多模态上下文学习性能。 |
| [^405] | [Can Pruning Improve Reasoning? Revisiting Long-CoT Compression with Capability in Mind for Better Reasoning](https://arxiv.org/abs/2505.14582) | 该论文提出基于自验证逻辑图的“先结构化后评分”剪枝框架 Prune-on-Logic，通过区分“可预测但必不可少的核心推导”与“高熵但缺乏演绎价值的自我检查”，在压缩长思维链的同时提升小型语言模型的推理准确性与效率。 |
| [^406] | [Let's Verify Math Questions Step by Step](https://arxiv.org/abs/2505.13903) | 该论文提出了ValiMath基准，包含2147道经人工验证并标注逻辑结构与领域信息的数学问题，填补了现有数学推理研究中长期忽视问题本身正确性的空白。 |
| [^407] | [When Your Own Output Becomes Your Training Data: Noise-to-Meaning Loops and a Formal RSI Trigger](https://arxiv.org/abs/2505.02888) | 该论文提出了一个最小形式化模型N2M-RSI，证明当AI智能体将自身输出反馈为输入并跨越明确的信息整合阈值后，其内部复杂度将无限增长，从而为递归自我改进提供了形式化的触发条件。 |
| [^408] | [Heterogeneous LLM Adoption for Research Writing: Initial Dynamics and Implications](https://arxiv.org/abs/2504.13629) | 该研究基于62万余篇arXiv论文，揭示了大语言模型在科研写作中采用情况的异质性（ junior 研究者与非英语国家团队采用更多）、写作风格趋同现象，以及单篇论文发表成功与作者整体生产力之间的张力。 |
| [^409] | [Domain-Specific Pruning of Large Mixture-of-Experts Models with Few-shot Demonstrations](https://arxiv.org/abs/2504.06792) | 该论文发现大规模 MoE 模型中存在“少样本专家定位”现象，并提出 EASY-EP 剪枝框架，仅用少量领域示例即可识别并保留最相关的专家，从而在保持性能的同时大幅降低内存开销。 |
| [^410] | [Generator-Assistant Stepwise Rollback Framework for Large Language Model Agent](https://arxiv.org/abs/2503.02519) | 本文提出GA-Rollback框架，通过生成器与环境交互、助手检查每个动作并在检测到错误时触发回滚操作，从而解决了LLM智能体逐步推理中错误思考不可逆传播的“单次通过”问题。 |
| [^411] | [Learning to Generate Structured Output with Schema Reinforcement Learning](https://arxiv.org/abs/2502.18878) | 本文提出包含约40K个JSON模式的SchemaBench基准来评估大语言模型生成有效JSON的能力，并通过结合细粒度模式验证器的强化学习显著提升了模型的结构化输出生成性能。 |
| [^412] | [Do as We Do, Not as You Think: the Conformity of Large Language Models](https://arxiv.org/abs/2501.13381) | 该论文首次系统研究了大语言模型多智能体系统中的从众性现象，并提出了包含推理密集型任务和五种交互协议的新基准BenchForm，从存在性、影响因素和缓解策略三个方面深入分析了这一现象。 |
| [^413] | [RED: Unleashing Token-Level Rewards from Holistic Feedback via Reward Redistribution](https://arxiv.org/abs/2411.08302) | 提出了一种新颖的奖励再分配方法RED，利用现成的奖励模型为每个词元分配细粒度的奖励，从而增强模型对语言细微差别的理解，实现更精确的RLHF性能提升。 |
| [^414] | [Distance between Relevant Information Pieces Causes Bias in Long-Context LLMs](https://arxiv.org/abs/2410.14641) | 该论文提出了LongPiBench基准测试，通过多相关信息片段的实验揭示：当前大语言模型虽已能应对“迷失在中间”问题，但相关信息片段之间的距离仍会引发显著的位置偏差。 |
| [^415] | [GLEE: A Unified Framework and Benchmark for Language-based Economic Environments](https://arxiv.org/abs/2410.05254) | 该论文提出了 GLEE——一个用于研究大语言模型在基于语言的经济环境中战略行为的统一框架与基准，从而系统性地评估 LLM 智能体的理性、策略表现、公平性及其与人类的差异。 |
| [^416] | [Video DataFlywheel: Resolving the Impossible Data Trinity in Video-Language Understanding](https://arxiv.org/abs/2409.19532) | 提出Video DataFlywheel框架，通过改进噪声控制的迭代标注精炼方法，解决视频-语言预训练中数据数量、多样性与质量之间的“不可能三元悖论”。 |
| [^417] | [Learning to Transfer Prompts for Text Generation](https://arxiv.org/abs/2205.01543) | 本文提出PTG方法，通过学习多种源生成任务的提示并利用自适应注意力机制将其迁移为目标提示，从而在数据稀缺情况下实现对各种文本生成任务轻量而通用的适配。 |
| [^418] | [AliCG: Fine-grained and Evolvable Conceptual Graph Construction for Semantic Search at Alibaba](https://arxiv.org/abs/2106.01686) | AliCG是阿里巴巴部署的概念图构建框架，通过对齐共识自举提取细粒度概念、低资源短语挖掘获取长尾概念，并基于用户行为估计概念分布以动态演化更新概念图，从而支撑语义搜索。 |
| [^419] | [Can GPT-4V(ision) Serve Medical Applications? Case Studies on GPT-4V for Multimodal Medical Diagnosis.](http://arxiv.org/abs/2310.09909) | 本研究评估了OpenAI的最新模型GPT-4V在多模态医学诊断中的性能，包括成像模态和解剖学识别。 |

# 详细

[^1]: LexA：超越GPU内存限制的语言模型适配扩展

    LexA: Scaling Language Model Adaptation Beyond GPU Memory

    [https://arxiv.org/abs/2612.45385](https://arxiv.org/abs/2612.45385)

    LexA提出了一种基于CPU的词法适配器，通过将嵌入库存储在CPU内存并利用预取和稀疏访问机制，在不增加GPU内存成本的前提下大幅扩展语言模型适配容量，使问答准确率从26.65%提升至88.76%。

    

    参数高效微调（PEFT）能够实现对预训练语言模型的适配，但扩展可训练容量通常会增加GPU内存成本。我们提出了LexA，一种由CPU支持的词法适配器，通过驻留在CPU上的嵌入库与紧凑的GPU驻留模块相结合来扩展训练后容量。LexA从适配语料库中选择信息丰富的词法模式，并通过上下文相关的门控机制将其嵌入整合到冻结的主干网络中。可预测的词法寻址支持提前预取和细粒度的CPU-GPU传输，而稀疏访问和延迟优化器更新使得嵌入库驻留在CPU内存的同时也能实现高效训练。在合成的传记基准测试中，将词法库从4K扩展到128K条目可将问答准确率从26.65%提升至88.76%，同时GPU驻留适配器参数固定在10.10M，优于使用43.59M参数的BoRA所取得的71.81%的准确率。

    arXiv:2612.45385v1 Announce Type: cross  Abstract: Parameter-efficient fine-tuning (PEFT) enables adaptation of pretrained language models, but scaling trainable capacity typically increases GPU memory costs. We introduce LexA, a CPU-backed lexical adapter that scales post-training capacity through a CPU-resident embedding bank coupled with a compact GPU-resident module. LexA selects informative lexical patterns from the adaptation corpus and integrates their embeddings into the frozen backbone through context-dependent gating. Predictable lexical addressing enables early prefetching and fine-grained CPU-GPU transfers, while sparse access and deferred optimizer updates enable efficient training with the embedding bank residing in CPU memory. On a synthetic biography benchmark, expanding the lexical bank from 4K to 128K entries improves QA accuracy from 26.65% to 88.76% while keeping GPU-resident adapter parameters fixed at 10.10M, outperforming BoRA's 71.81% with 43.59M parameters. Lex
    
[^2]: 超越基准分数：小语言模型微调后接受度与正确性的配对审计

    Beyond Benchmark Scores: A Paired Audit of Acceptance and Correctness After Fine-Tuning Small Language Models

    [https://arxiv.org/abs/2612.45380](https://arxiv.org/abs/2612.45380)

    该论文提出配对接受度-正确性审计（PACA）方法，通过将SFT前后的模型回答配对并分别追踪接受度与正确性，揭示微调带来的基准分数提升主要源于评估器接受度的提高，而非答案准确性的真实改善。

    

    微调可以提高基准测试分数，但同时却可能降低答案准确性：在GSM8K数据集上，对Gemma 2 2B模型进行监督微调（SFT）后，联合成功率——即评估器既接受又判定为正确的回答比例——提高了9.11个百分点，但在相同问题上，提取答案的准确性却下降了10.89个百分点。我们提出了配对接受度-正确性审计（PACA）方法，该方法将SFT前后的回答进行配对，并分别追踪接受度和正确性。通过对15个检查点（参数规模270M-8B）在三个各含300个问题的英文基准上进行审计，并对其中五个检查点在另外600个问题上进行审计，我们发现测量到的大部分收益来自接受度的提升（上升38.37个百分点），而准确性仅上升7.84个百分点。由于部分新被接受的输出实际上是错误的，被接受的错误答案增加了23.17个百分点。净收益还掩盖了原本正确却变为错误的答案，且指标的选择可能会改变对SFT效果的评判结论。（原文摘要在此处截断）

    arXiv:2612.45380v1 Announce Type: new  Abstract: Fine-tuning can raise a benchmark score while lowering answer accuracy: on GSM8K, supervised fine-tuning (SFT) of Gemma 2 2B raises joint success, the share of responses that the evaluator both accepts and marks correct, by 9.11 percentage points, yet lowers extracted-answer accuracy by 10.89 points on the same questions. We introduce the Paired Acceptance-Correctness Audit (PACA), which pairs responses before and after SFT and tracks acceptance and correctness separately. Auditing 15 checkpoints (270M-8B) on three English benchmarks with 300 questions, and five of them on 600 further questions, we find that most of the measured gain is acceptance, which rises by 38.37 points against 7.84 for accuracy. Because part of the newly accepted output is wrong, accepted errors rise by 23.17 points. Net gains also hide previously correct answers that become incorrect, and the choice of metric can change the verdict on SFT. When five checkpoints a
    
[^3]: DSparse：面向并行投机解码的长上下文KV检索

    DSparse: Long-Context KV Retrieval for Parallel Speculative Decoding

    [https://arxiv.org/abs/2612.45354](https://arxiv.org/abs/2612.45354)

    DSparse通过离线选定的少量注意力头识别检索信号，对目标模型现有KV缓存进行稀疏检索，使并行投机解码的长上下文起草器在控制成本的同时避免遗漏生成后期复现的早期内容。

    

    并行投机起草器以目标模型的隐藏状态为条件，可在单次前向传播中提出多个token。随着序列变长，缓存并关注完整的隐藏状态历史变得愈发昂贵。将起草器限制在局部窗口内虽然能同时限制这两项成本，但可能会遗漏在生成后期再次出现的早期段落。我们发现，目标模型中的一小部分注意力头会优先关注那些其后续token与即将生成的延续内容相匹配的位置，且这一信号在起草开始之前即可获得。基于这一观察，我们提出了DSparse，一种并行投机起草器，它在局部隐藏状态条件化的基础上，增加了对目标模型现有键值（KV）缓存的稀疏检索。通过离线选择的四个注意力头定位连续的KV片段，DSparse将检索到的键的旋转位置编码与即将到来的草稿槽位对齐，使每个草稿层能够关注……

    arXiv:2612.45354v1 Announce Type: new  Abstract: Parallel speculative drafters condition on target hidden states to propose multiple tokens in a single forward pass. As sequences grow longer, caching and attending to the full history of hidden states becomes increasingly expensive. Restricting the drafter to a local window bounds both costs but can exclude earlier passages that recur later in generation. We show that a small subset of target attention heads preferentially attends to positions whose subsequent tokens match the upcoming continuation. This signal is available before drafting begins. Building on this observation, we introduce DSparse, a parallel speculative drafter that augments local hidden-state conditioning with sparse retrieval from the target model's existing key-value (KV) cache. Four attention heads selected offline locate contiguous KV spans. DSparse aligns the rotary positions of the retrieved keys with the upcoming draft slots, allowing each draft layer to attend
    
[^4]: SWWC-BNF：一种可计算的汉语词级形态“六书”形式化方法——从上下文学习到大语言模型中的微调内化

    SWWC-BNF: A Computable Six-Writings Formalism for Chinese Word-Level Morphology, from In-Context Learning to Fine-Tuned Internalization in LLMs

    [https://arxiv.org/abs/2612.45349](https://arxiv.org/abs/2612.45349)

    本文提出可计算的“六书”汉语词级形态形式化体系 SWWC-BNF（四层 29 个算子，将复合词表示为显式算子树），并通过 LoRA 微调 Gemma 4 E4B（8,016 个三语样例、44 个专用标记）证明小型开源大模型可将该语法内化到权重中。

    

    大语言模型（LLM）将汉语复合词作为子词标记来读取，使字与字之间的关系保持隐式：jisuan（计算）与 suanji（算计）共享相同的汉字，但结构并不相同。SWWC-BNF（以巴科斯-诺尔范式书写的“六书”词编码）将这种结构显式化，把每个复合词写成算子树；结合其字级对应系统 SWPC-BNF，它为汉语提供了一种可解释、可计算的递归表示。我们提出了完整的 v2.2 形式化体系，包含四层共 29 个算子。在早期工作中，商用大语言模型仅凭单条提示即可应用该语法，并通过带人工校验的流水线为 3,000 个高频词完成了标注。本文则探究一个小型开源模型能否将该语法内化到自身权重之中。我们使用 LoRA 在 8,016 个三语样例上对 Gemma 4 E4B 进行微调，并用 44 个专用标记来书写该记号体系。在留出的经人工校验词上，条目准确率……（原文摘要在此处截断）

    arXiv:2612.45349v1 Announce Type: cross  Abstract: Large language models (LLMs) read Chinese compounds as subword tokens, leaving the relation between characters implicit: jisuan 'to calculate' and suanji 'to scheme' share their characters but not their structure. SWWC-BNF (Six-Writings Word Coding in Backus-Naur Form) makes this structure explicit, writing each compound as a tree of operators; with its character-level counterpart SWPC-BNF, it gives Chinese a recursive representation that is interpretable and computable. We present the complete v2.2 formalism, with 29 operators in four layers. In earlier work, commercial LLMs applied the grammar from a single prompt, and a pipeline with human verification annotated 3,000 high-frequency words with it. Here we ask whether a small open model can internalize the grammar in its weights. We fine-tune Gemma 4 E4B with LoRA on 8,016 trilingual examples, writing the notation with 44 dedicated tokens. On held-out human-verified words, item accur
    
[^5]: CodeWorld-Bench：从场景构建到视频合成的代码到视频流程评估

    CodeWorld-Bench: Evaluating Code-to-Video Pipelines from Scene Construction to Video Synthesis

    [https://arxiv.org/abs/2612.45348](https://arxiv.org/abs/2612.45348)

    本文提出CodeWorld-Bench基准，通过可编辑参考程序从场景构建到视频合成全流程评估代码到视频生成，发现使用编程智能体构建的无纹理引导可显著提升视频生成器的任务得分。

    

    在代码到视频生成中，编程智能体编写一个场景程序，其渲染结果用于指导视频合成。提供参考动画可以让我们测试生成器对计划的遵循程度，但创建该计划本身也是任务的一部分。为了评估完整的流程，我们提出了CodeWorld-Bench，它在六个任务类别中将预期镜头的录制与可编辑的参考程序配对。每个程序渲染一个通用引导，用于在同一镜头上比较不同的生成器。回放功能显示了哪些请求的动作发生以及摄像机在采样时刻捕捉到了什么。我们对最终视频分别评估任务满意度以及对引导的保真度。我们的评估涵盖12种编程智能体配置和10个视频生成器。对于支持直接生成的六个生成器，使用智能体构建的无纹理引导的流程将平均任务得分提高了25.17分（满分100分），约为使用参考引导所获增益的三分之二。

    arXiv:2612.45348v1 Announce Type: new  Abstract: In code-to-video generation, a coding agent writes a scene program whose rendering guides video synthesis. Providing a reference animation lets us test how well a generator follows a plan, but creating that plan is itself part of the task. To evaluate the full pipeline, we introduce CodeWorld-Bench, which pairs recordings of the intended shots with editable reference programs across six task families. Each program renders a common guide for comparing generators on the same shot. Replay shows which requested actions occur and what the camera captures at sampled times. We assess the final video separately for task satisfaction and fidelity to the guide. Our evaluation covers 12 coding agent configurations and ten video generators. For the six generators that support direct generation, the pipeline with untextured agent-built guides raises the mean task score by 25.17 points out of 100, about two thirds of the gain with reference guides. Ge
    
[^6]: RoPE-Filter：识别长程依赖以进行长上下文数据选择

    RoPE-Filter: Identifying Long-Range Dependencies for Long-Context Data Selection

    [https://arxiv.org/abs/2612.45342](https://arxiv.org/abs/2612.45342)

    该论文提出频段选择增益（FSG）度量和 RoPE-Filter 方法，通过识别 RoPE 中在长距离下起主导作用的低频段来筛选具有强长程依赖的长上下文训练数据，从而更可靠地提升模型的长上下文能力。

    

    长上下文建模是大语言模型的一项核心能力。在长上下文数据上进行持续预训练是扩展模型上下文窗口的标准方法。有效的长上下文扩展需要具有强长程依赖的数据，但仅仅增加训练序列的长度并不能可靠地提升长上下文能力。在本工作中，我们引入了频段选择增益，这是一种按距离解析的度量，用于量化各个 RoPE 频段在同相对距离下区分被注意力关注的键与其他键的贡献。在多个大语言模型上，我们发现低频段在长距离下始终表现出主导性的 FSG，并且区分活跃低频区域与高频区域的边界可以通过 RoPE 配置和距离尺度进行近似预测。基于这一观察，我们提出了 RoPE-Filter，它利用这一频率……（摘要截断）

    arXiv:2612.45342v1 Announce Type: new  Abstract: Long-context modeling is a core capability of large language models. Continued pretraining on long-context data is a standard approach for extending model context windows. Effective long-context extension requires data with strong long-range dependencies, but simply increasing the length of training sequences does not reliably improve long-context capabilities. In this work, we introduce the Frequency-band Selection Gain (FSG), a distance-resolved measure that quantifies how individual RoPE frequency bands contribute to distinguishing attended keys from other keys at the same relative distance. Across multiple LLMs, we find that low-frequency bands consistently exhibit dominant FSG at long distances, and that the boundary separating the active low-frequency and high-frequency regions can be approximately predicted from the RoPE configuration and the distance scale. Based on this observation, we propose RoPE-Filter, which exploits this fr
    
[^7]: 当语音缺陷成为读写障碍时：作为跨文字系统成本最小化的颗粒度大小

    When a Phonological Deficit Becomes Dyslexia: Grain Size as Cost Minimization Across Orthographies

    [https://arxiv.org/abs/2612.45337](https://arxiv.org/abs/2612.45337)

    该论文将颗粒度与透明性假说形式化为阅读成本最小化模型，证明了缺陷严重程度与最优颗粒度的单调关系，从而解释了为何相同的语音缺陷在不同文字系统中会产生不同的读写障碍表现。

    

    同样的语音缺陷可能在一种文字系统中导致读写障碍，而在另一种系统中却不会。颗粒度与透明性假说根据书面单元的大小及其映射到语音的一致性程度对这一现象作出预测。我们将该理论形式化为读者通过选择颗粒度（即用于拼读每个词的单元大小）来最小化的成本。一种颗粒度的成本包含三个部分：发音的不确定性、每个存储单元的成本，以及随缺陷严重程度上升的每个连接的成本。当单词被拼读时，连接将两个单元联结起来，因此越小的单元需要越多的连接。如果每种颗粒度的成本都超过某个阈值，阅读就会失败。针对这一成本，我们在任意缺陷严重程度、阈值和单位存储成本下证明了四个结果：更大的缺陷永远不会使最优颗粒度变小；在一种文字系统中成功的读者，在任何在每个颗粒度上各部分成本都不高于该系统的文字系统中也必然成功；如果没有任何设置能使某种颗粒度成为最优，那么它在每个部分上的成本都不会更低……

    arXiv:2612.45337v1 Announce Type: cross  Abstract: The same phonological deficit may lead to dyslexia in one writing system but not another. The granularity-and-transparency hypothesis predicts this from the size of written units and how consistently they map to sounds. We formalize this account as a cost readers minimize by choosing a grain size, the unit size used to pronounce every word. A grain's cost adds three parts: uncertainty about pronunciation, a cost per stored unit, and a cost per link that rises with deficit severity. A link joins two units when a word is sounded out, so smaller units need more links. Reading fails if every grain costs more than a threshold. For this cost we prove four results at any severity, threshold and cost per stored unit. A greater deficit never makes the best grain smaller. A reader who succeeds in one writing system succeeds in any system costing no more on every part at every grain. If no setting makes a grain best, it costs no less on every par
    
[^8]: Q-PAIR：将问题作为预测以在符号世界模型中获取和整合关系证据

    Q-PAIR: Questions as Predictions for Acquiring and Integrating Relational Evidence in Symbolic World Models

    [https://arxiv.org/abs/2612.45303](https://arxiv.org/abs/2612.45303)

    提出了Q-PAIR框架，让语言模型在构建符号世界模型时生成关于缺失信息的开放性问题并作为预测，以指导跨文档的证据获取与整合，从而提升多跳问答性能。

    

    在多跳问答任务中，智能体必须组合来自不同段落的事实来回答用户的问题。当智能体基于这些段落构建世界模型时，其预测会影响它记录哪些事实。因此，预测与所记录事实之间更高的一致性可能反映出更好的预判能力或更具选择性的证据获取。我们提出了Q-PAIR，这是一个从连续文档中学习符号世界模型的框架。当语言模型构建知识图谱时，它会针对缺失信息生成自己的开放性问题。每个开放性问题都预测后续段落将提供该信息。在Q-PAIR中，这些问题通过确定应从后续段落中记录哪些事实来指导证据获取。为了回答新问题，模型通过链接共享同一实体的事实来整合跨段落证据。该模型按发表顺序阅读相同的609篇新闻文章两次，构建一个……（原文摘要到此截断）

    arXiv:2612.45303v1 Announce Type: new  Abstract: In multi-hop question answering, an agent must combine facts from different passages to answer a user's question. As the agent builds a world model from these passages, its predictions can influence which facts it records. Greater agreement between predictions and recorded facts may therefore reflect better anticipation or more selective evidence acquisition. We introduce Q-PAIR, a framework for learning symbolic world models from successive documents. As a language model builds a knowledge graph, it generates its own open questions about missing information. Each open question predicts that a later passage will supply that information. In Q-PAIR, these questions guide evidence acquisition by identifying which facts to record from later passages. To answer new questions, the model integrates evidence across passages by linking facts that share an entity. The model reads the same 609 news articles twice in publication order, building one 
    
[^9]: 仅有记忆是不够的：大语言模型中长期记忆的多维度利用

    Memory Is Not Enough: Multi-Axis Utilization of Long-Term Memory in LLMs

    [https://arxiv.org/abs/2612.45291](https://arxiv.org/abs/2612.45291)

    提出无需训练的MemOrch框架，通过在生成前规划记忆的取舍并在生成后批判修正草稿，从个性化不足、过度个性化、安全性和核心质量四个维度引导LLM恰当地利用长期记忆。

    

    基于大语言模型（LLM）构建的对话式助手会存储来自过往交互的记忆，以实现个性化的回应。管理这些记忆涉及四个阶段：添加、更新、检索和利用。以往的大多数工作都集中在前三个阶段，而第四个阶段——利用，即模型使用检索到的记忆来生成回应——所受到的关注远远不足。我们证明，在上下文中拥有正确的记忆并不意味着模型会恰当地使用它。本文中，我们提出了一个关于恰当记忆利用的统摄性框架，从四个维度进行定义：个性化不足、过度个性化、安全性和核心质量。在此框架下，我们提出了MemOrch，一个无需训练的框架，可在上述全部四个维度上引导记忆的使用。首先，MemOrch在生成回应之前规划应使用或抑制哪些记忆。其次，它对草拟的回应进行批判和修正，以解决剩余的冲突。

    arXiv:2612.45291v1 Announce Type: new  Abstract: Conversational assistants built on large language models (LLMs) store memories from past interactions to personalize their responses. Managing this memory involves four stages: addition, update, retrieval, and utilization. Most prior work focuses on the first three stages. The fourth stage, utilization, where the model uses the retrieved memories to respond, has received far less attention. We show that having the right memory in context does not mean the model uses it appropriately. In this paper, we propose an umbrella for appropriate memory utilization defined along four axes: under-personalization, over-personalization, safety, and core quality. Under this umbrella, we introduce MemOrch, a training-free framework that steers memory use across all four axes. First, MemOrch plans which memories to use or suppress before generating a response. Second, it critiques and revises the draft response to resolve the remaining conflicts. Across
    
[^10]: SinhalaLM：一个从零开始训练的面向僧伽罗语的计算高效语言模型

    SinhalaLM: A Compute-Efficient Language Model Trained from Scratch for Sinhala

    [https://arxiv.org/abs/2612.45263](https://arxiv.org/abs/2612.45263)

    SinhalaLM是一个仅3285万参数、从零开始训练的计算高效僧伽罗语语言模型，在多个文本分类和问答基准上超越了基于Llama-3-8B持续预训练的更大规模模型SinLlama。

    

    主流多语言大语言模型（LLM）对僧伽罗语等低资源语言的支持仍然有限。我们提出了SinhalaLM，一个拥有3285万参数的仅解码器（decoder-only）语言模型，该模型采用计算感知的规模确定启发式方法，在僧伽罗语语料库上从零开始训练。我们在匹配的实验协议下，将其与SinLlama（一个基于Llama-3-8B针对僧伽罗语进行持续预训练的适配模型）进行比较，比较任务包括原SinLlama研究中的三个文本分类基准（情感分析、新闻类别、写作风格）以及一个僧伽罗语问答（QA）任务，对于问答任务我们还对SinLlama进行了额外的微调。Gemma-2-2B-Instruct和GPT-4o-mini的零样本（zero-shot）结果将SinhalaLM与广泛使用的现成模型进行了对比定位。在我们的实验协议下，微调后的SinhalaLM在所有三个分类基准上均优于所评估的基线模型；与微调后的SinLlama相比，其在各任务上的未加权平均准确率和宏F1分别高出24.27……

    arXiv:2612.45263v1 Announce Type: new  Abstract: Mainstream multilingual Large Language Models (LLMs) still offer limited support for low-resource languages such as Sinhala. We present SinhalaLM, a 32.85M-parameter decoder-only language model trained from scratch on a Sinhala corpus using a compute-aware sizing heuristic. We compare it, under a matched protocol, with SinLlama, a continually pretrained Llama-3-8B adaptation for Sinhala, on the three text-classification benchmarks of the original SinLlama study (sentiment, news category, writing style) and on a Sinhala question-answering (QA) task for which we additionally fine-tune SinLlama. Zero-shot results for Gemma-2-2B-Instruct and GPT-4o-mini situate SinhalaLM relative to widely used off-the-shelf models. Under our protocol, fine-tuned SinhalaLM outperforms the evaluated baselines on all three classification benchmarks; compared with fine-tuned SinLlama, its unweighted mean accuracy and macro-F1 across tasks are higher by 24.27 an
    
[^11]: 仇恨检测套件：用于在线反犹主义检测的数据集、分类器、提示词与API

    The Hate Detection Suite: A Dataset, Classifiers, Prompts, and API for Antisemitism Detection Online

    [https://arxiv.org/abs/2612.45229](https://arxiv.org/abs/2612.45229)

    该论文提出了一个包含数据集、分类器、提示词和API的在线反犹主义仇恨言论检测套件，以解决现有数据集上下文有限、模态缺失、平台受限和标注不一致等不足。

    

    检测仇恨言论对于理解社会态度与极端化趋势、打击虚假信息和恐怖主义内容，以及为政策和模型构建提供参考是必不可少的。有效的检测既需要数据集，也需要分类器。数据集对于研究网络上观察到的子类别和刻板印象，以及训练和基准测试仇恨言论分类工具是必要的；而能够基于输入样本生成仇恨言论相关标签的分类器，对于大规模分析、科学研究和内容审核则是必需的。由于仇恨言论具有高度情境化、政治性强、不断演变且微妙复杂的特点，数据集和分类器都可能很快过时并面临性能挑战。在本报告中，我们介绍了为填补这些空白而构建的分类器和数据集，首先从反犹主义入手。我们发现现有反犹主义数据集最大的局限性在于上下文有限、模态缺失、平台覆盖受限以及标注不一致。

    arXiv:2612.45229v1 Announce Type: new  Abstract: Detecting hate speech is necessary for understanding social attitudes and extremification, countering misinformation and terrorist content, and informing policy and model construction. Proper detection requires both datasets and classifiers. Datasets are needed to study observed subcategories and stereotypes online, as well as to train and benchmark tools that classify hate. Classifiers, which can produce labels related to hate speech based on input samples, are needed for large-scale analysis, science, and moderation. As hate speech is highly contextual, political, constantly evolving, and nuanced, both datasets and classifiers can quickly get outdated and face performance challenges. In this report, we introduce the classifier and dataset we've constructed to fill these gaps, starting with antisemitism. We found the largest limitations across antisemitism datasets to be limited context, missing modalities, limited platforms, and incons
    
[^12]: 推理能否提升大语言模型的多语言事实准确性？来自印度语系语言的证据

    Does Reasoning Improve Multilingual Factual Accuracy in LLMs? Evidence from Indic Languages

    [https://arxiv.org/abs/2612.45210](https://arxiv.org/abs/2612.45210)

    推理时的推理能力能显著提升大语言模型在印度语言等非英语语言上的事实准确性，且对表现最差的语言提升最大，从而将英语与印度语言之间的准确率差距从 18.7 个百分点缩小至 9.4 个百分点。

    

    大语言模型（LLM）在英语之外的事实性问题上通常准确率较低。我们利用 IndicQuest-v2——一个包含 3,471 个问题、覆盖英语及 19 种印度语言（Indic languages）的平行基准数据集——来检验推理时的推理（inference-time reasoning）能否缩小这一差距。我们评估了涵盖开源权重与闭源系统的 18 个模型。在闭源模型中，Gemini 3.8 Flash 取得了最高的印度语言准确率（85.0%），其次是 GPT-6 Luna（77.7%）；在开源权重模型中，NemoChonk Flash 领先（75.9%），其次是 Kimi K3（75.4%）。我们根据非推理模式下的准确率对各语言进行排序，并识别出三个相对分数层级。在同模型内部比较中，推理使印度语言的平均准确率提升了 15.7 个百分点，而英语仅提升 6.4 个百分点，并将英语与印度语言之间的平均差距从 18.7 个百分点缩小至 9.4 个百分点。提升在分数最低的语言层级中最为显著。这些结果表明，推理能够不成比例地大幅提升多语言事实准确性。

    arXiv:2612.45210v1 Announce Type: new  Abstract: Large language models (LLMs) are often less accurate on factual questions outside English. We examine whether inference-time reasoning narrows this gap using IndicQuest-v2, a parallel benchmark of 3,471 questions in English and 19 Indic languages. We evaluate 18 models spanning open-weight and closed-source systems. Among closed-source models, Gemini 3.8 Flash achieves the highest Indic accuracy (85.0%), followed by GPT-6 Luna (77.7%); among open-weight models, NemoChonk Flash leads (75.9%), followed by Kimi K3 (75.4%). We rank languages by non-reasoning accuracy and identify three relative score tiers. In within-model comparisons, reasoning increases mean Indic accuracy by 15.7 percentage points, versus 6.4 points in English, and reduces the mean English-Indic gap from 18.7 to 9.4 points. Gains are largest in the lowest-scoring language tier. These results suggest that reasoning can improve multilingual factual accuracy disproportionate
    
[^13]: 向更优的自我学习：稀疏语言模型的同策略恢复方法

    Learn from Your Better Self: On-Policy Recovery for Sparse Language Models

    [https://arxiv.org/abs/2612.45180](https://arxiv.org/abs/2612.45180)

    提出稀疏同策略蒸馏SparseOPD，以原始稠密模型作为特权教师在稀疏学生模型自身生成的轨迹上进行监督，几乎或完全恢复稀疏语言模型的推理准确率，同时保留1.73倍的推理加速。

    

    稀疏注意力降低了推理成本，但可能引发稀疏推理漂移，即早期的词元偏差通过自回归反馈不断累积放大，导致推理能力退化和生成长度延长。我们提出稀疏同策略蒸馏，该方法将原始检查点的稠密执行作为特权教师，在由不断演化的稀疏学生模型自身生成的轨迹上监督下一词元的分布。在Qwen3-4B、Qwen3-14B和Ministral-3-14B上，SparseOPD在数学推理和代码生成方面的表现优于交叉熵恢复和固定轨迹蒸馏方法。在AIME 2026上，它在Qwen3-4B上几乎恢复到稠密模型的准确率，并在Qwen3-14B上超越了稠密模型。它还抑制了过度生成，并在Qwen3-4B的HMMT评测中保持相对稠密推理1.73倍的请求级加速。我们的分析将同策略收益定位到后期的稀疏状态，并揭示恢复信号集中在低概率词元位置。

    arXiv:2612.45180v1 Announce Type: new  Abstract: Sparse attention reduces inference cost but can induce sparse reasoning drift, where early token deviations compound through autoregressive feedback, degrading reasoning and prolonging generation. We introduce sparse on-policy distillation (SparseOPD), which uses the original checkpoint's dense execution as a privileged teacher to supervise next-token distributions on trajectories generated by the evolving sparse student. Across Qwen3-4B, Qwen3-14B, and Ministral-3-14B, SparseOPD improves mathematical reasoning and code generation over cross-entropy recovery and fixed-trajectory distillation. On AIME 2026, it nearly restores dense accuracy on Qwen3-4B and exceeds it on Qwen3-14B. It also curbs excessive generation and retains a $1.73\times$ request-level speedup over dense inference on Qwen3-4B HMMT. Our analyses localize on-policy gains to later sparse states and reveal that recovery signals concentrate at low-probability token position
    
[^14]: 观点即先验：面向维度方面情感四元组预测的监督式VA预测

    Opinion as Prior: Supervised VA Prediction for DimASQP

    [https://arxiv.org/abs/2612.45164](https://arxiv.org/abs/2612.45164)

    该论文提出“观点先验监督”辅助目标，直接以金标准标签监督由观点片段计算的VA先验，使VA预测与四元组级评估对齐，从而提升DimASQP任务的连续F1性能。

    

    基于方面的情感分析越来越倾向于用连续的效价-唤醒度（Valence-Arousal, VA）值而非离散极性来表示情感。在维度方面情感四元组预测（DimASQP）任务中，这提高了评估门槛：官方的连续F1指标会依据VA误差对每个正确抽取出的四元组进行折扣。现有的词对矩阵抽取器在词元位置预测VA，这与四元组级别的评估不对齐，并且使观点表达只能隐式地影响VA。本文提出观点先验监督这一辅助目标，直接用金标准标签训练由观点片段计算得到的VA先验，并将其实现为观点引导VA头，该头在此先验基础上加入一个门控的方面-观点残差。受控消融实验将性能提升归因于监督信号本身，而非先验-残差分解结构。在保持抽取架构不变的情况下，我们……（原文摘要在此处被截断）

    arXiv:2612.45164v1 Announce Type: new  Abstract: Aspect-based sentiment analysis increasingly represents sentiment as continuous Valence-Arousal (VA) values rather than discrete polarity. In Dimensional Aspect Sentiment Quad Prediction (DimASQP), this raises the evaluation bar: the official Continuous F1 metric discounts every correctly extracted quadruplet by its VA error. Existing token-pair matrix extractors predict VA at token positions, which is misaligned with quadruplet-level evaluation and lets the opinion expression influence VA only implicitly. In this paper, we propose opinion-prior supervision, an auxiliary objective that trains a VA prior computed from the opinion span directly against the gold labels, and instantiate it as the Opinion-Guided VA head, which adds a gated aspect-opinion residual to this prior. A controlled ablation attributes the gain to the supervision signal rather than to the prior-residual decomposition. With the extraction architecture held fixed, we co
    
[^15]: 当CTC结合浅层N-Gram融合超越TDT时：越南语语音识别的案例研究

    When CTC With Shallow N-Gram Fusion Outscores TDT: A Case Study in Vietnamese Speech Recognition

    [https://arxiv.org/abs/2612.45150](https://arxiv.org/abs/2612.45150)

    在越南语语音识别中，CTC头结合小型5-gram语言模型的浅层融合与长度奖励后，词错误率降至10.38%，超越贪婪TDT头的12.45%，表明加入语言模型后应重新评估头的选型。

    

    混合语音识别器在同一个编码器上同时携带一个transducer头和一个辅助的CTC头，通常根据贪婪解码的准确率来选择使用哪个头。本案例研究显示，在某些系统中，一旦加入语言模型（LM），这个选择就会改变。我们对一个11亿参数的Parakeet TDT-CTC模型进行越南语微调，并在33,256个测试音频片段上解码同一个检查点。贪婪TDT给出12.45%的词错误率（WER），贪婪CTC给出15.20%。使用一个小的5-gram语言模型、浅层融合和长度奖励，CTC达到了10.38%。相对于贪婪TDT的优势并不依赖于微调：我们在3,000个片段子集上尝试的11个融合设置中有10个都超过了贪婪TDT。我们并不声称CTC总体上是更好的头：CTC使用了束搜索，而我们的TDT融合是贪婪的，只允许语言模型替换单词而不能添加或删除单词，这没有带来有用的收益。我们还展示了为什么长度奖励很重要：没有它，虽然词错误率改善，但字符错误率可能比贪婪解码更差。

    arXiv:2612.45150v1 Announce Type: new  Abstract: Hybrid speech recognizers carry a transducer head and an auxiliary CTC head on one encoder. The head is often chosen by greedy accuracy. This case study shows one system where that choice changes once a language model (LM) is added. We fine-tune a 1.1B parameter Parakeet TDT-CTC model for Vietnamese and decode one checkpoint on 33,256 test clips. Greedy TDT gives 12.45% word error rate (WER) and greedy CTC gives 15.20%. With a small 5-gram LM, shallow fusion and a length bonus, CTC reaches 10.38%. The advantage over greedy TDT does not hinge on fine tuning: 10 of the 11 fused settings we tried on a 3,000-clip subset beat it. We do not claim that CTC is the better head in general. CTC had a beam search, while our TDT fusion was greedy and let the LM swap tokens but not add or remove them. It gave no useful gain. We also show why the bonus matters. Without it, WER improves while character error rate can get worse than greedy. The LM holds 
    
[^16]: SuperVISOR：面向孤立美国手语识别的可见性掩码姿态热图预训练

    SuperVISOR: Visibility-Masked Pose-Heatmap Pretraining for Isolated ASL Recognition

    [https://arxiv.org/abs/2612.45140](https://arxiv.org/abs/2612.45140)

    SuperVISOR通过可见性掩码姿态热图监督，仅用59小时未标注数据预训练纯RGB模型，即可在孤立美国手语识别上取得优异表现，摆脱了对大规模网络语料的依赖。

    

    孤立手语识别（ISLR）是将单个手语视频映射到封闭词汇表中的词汇注释。强大的RGB识别器依赖于数百至数千小时的网页语料库进行训练，这促使研究者转向骨架输入。我们证明，通过精心设计的损失函数，纯RGB模型所需预训练数据量可以大大减少。我们的基线模型VISOR（视频孤立手语识别器）是一个从Kinetics-400微调的Hiera-B视频Transformer；SuperVISOR在此基础上增加了带可见性掩码的姿态监督。为了获得SuperVISOR，VISOR编码器与一个轻量级解码器在来自四个数据集、三种手语的未标注片段上回归49个MediaPipe关键点的密集高斯热图，且排除了目标数据集的验证集和测试集（共71,278个片段，59小时）。一个记录检测可用性的二值可见性掩码将缺失的检测结果从损失中排除，而编码器则接收完整的RGB片段。在固定设置下，独立于手语者的ASL Citizen测试集Rec@1达到82……（摘要在此处截断）

    arXiv:2612.45140v1 Announce Type: cross  Abstract: Isolated sign language recognition (ISLR) maps a single-sign video to a closed-vocabulary gloss. Strong RGB recognisers rely on web corpora of hundreds to thousands of hours, motivating skeleton inputs. We show that far less pretraining suffices for an RGB-only model with a carefully designed loss. Our baseline, VISOR (VIdeo ISOlated-sign Recogniser), is a Hiera-B video transformer fine-tuned from Kinetics-400; SuperVISOR adds pose supervision with a visibility mask. To obtain SuperVISOR, the VISOR encoder and a lightweight decoder regress dense Gaussian heatmaps of 49 MediaPipe landmarks on unlabelled clips across four datasets and three sign languages, excluding target validation and test splits (71,278 clips, 59 hours). A binary visibility mask recording detection availability excludes missing detections from the loss, while the encoder receives complete RGB clips. Under a fixed setup, signer-independent ASL Citizen test Rec@1 is 82
    
[^17]: “有什么在我体内”：在脉冲语言模型中竞速

    There's Something Inside Me: Racing Through a Spiking Language Model

    [https://arxiv.org/abs/2612.45098](https://arxiv.org/abs/2612.45098)

    本文将小型语言模型 Gemma 3 270M 改造为脉冲神经网络并设计了一个入侵脉冲竞速游戏来决定下一个词，发现生成一个词需要约10.7万个脉冲，但中位数仅需3.5个精心放置的额外脉冲即可改变模型输出。

    

    这个想法是一场游戏：玩家的操作会改变一个神经网络的权重，而网络会进行抵抗。该网络是一个小型语言模型 Gemma 3 270M，被改造为以脉冲方式传递信号的人工神经元——即类似大脑的短促电脉冲。每位玩家都是一个入侵者，即一个在模型各层间竞速的额外脉冲，最先到达终点的脉冲决定句子“有什么在我体内”的下一个词。每一次完成的运行都会通过一步普通训练，让模型学习它到达的那个词。对入侵者形成阻力的是模型自身的内部流量：撞上一个模型自己的脉冲会使竞速者减速。我们在仿真中测试了内部流量有多大、入侵者能在多大程度上改变模型的输出，以及模型能承受多少这种干扰。生成一个词大约需要107,000个脉冲，其中一半与另一半相互抵消。中位数仅需3.5个精确放置的额外脉冲就能使模型说出它的第二候选词，而随机放置的10,000个脉冲却能……（摘要截断）

    arXiv:2612.45098v1 Announce Type: new  Abstract: The idea is a game in which playing changes the weights of a neural network, while the network resists. The network is a small language model, Gemma 3 270M, converted so that its artificial neurons signal in spikes, short pulses like a brain's. Each player is an intruder, one extra spike racing through the model's layers, and the first across picks the next word of a sentence that starts "There's something inside me". Every finished run then teaches the model the word it arrived at, by one step of ordinary training. What pushes back is the model's own traffic: running into one of its spikes slows a racer down. We test in simulation how much traffic there is, how far intruders can change what the model says, and how much of that it withstands. A word takes about 107,000 spikes, half of them canceling the other half. A median of 3.5 well-aimed extra ones makes the model say its second-choice word instead, while 10,000 placed at random chan
    
[^18]: 准确性不等于有效性：面向大语言模型作文评分者的构念效度审计

    Accuracy Is Not Validity: Construct Validity Auditing for LLM Essay Graders

    [https://arxiv.org/abs/2612.45094](https://arxiv.org/abs/2612.45094)

    本文提出构念效度边际指标来审计LLM作文评分者，发现大多数高QWK配置中无关文本导致的分数膨胀超过内容退化造成的分数损失，且基于CVM的配置选择能有效降低关键词攻击的成功率。

    

    在自动化英语作文评分中，与人类评分的二次加权Kappa（QWK）始终是评估大语言模型（LLM）评分者的事实标准。然而，在未修改作文上测得的QWK无法揭示无关文本是否会抬高分数。基于先前的双侧行为测试，我们提出了构念效度边际，它以单个人类评分者的噪声为单位，比较无关编辑带来的分数膨胀与内容退化导致的分数下降。对八个开源权重LLM评分者的评估显示，在QWK不低于0.5的评分者提示配置中，ASAP数据集上27个配置中有18个、PERSUADE 2.0数据集上23个配置中有16个表现出无关编辑引起的分数膨胀大于内容退化造成的分数损失。在ASAP上，与仅依据平均正向无关编辑膨胀来选择配置相比，基于CVM的选择将留出集上的关键词攻击成功率降低了2.48个百分点，从58.32%降至55.84%。在四个ASAP提示上，组合性……（摘要原文在此处截断）

    arXiv:2612.45094v1 Announce Type: new  Abstract: In automated English essay scoring, quadratic weighted kappa (QWK) with human scores remains the de facto standard for large language model (LLM) graders. However, QWK on unmodified essays does not reveal whether irrelevant text can inflate scores. Building on prior two-sided behavioral testing, we introduce the Construct Validity Margin (CVM), which compares score inflation from irrelevant edits against score drops from content degradation in units of single-human-rater noise. Evaluating eight open-weight LLM graders reveals that among grader-prompt configurations with QWK of at least 0.5, 18 of 27 on ASAP and 16 of 23 on PERSUADE 2.0 show more score inflation from irrelevant edits than score loss from content degradation. On ASAP, CVM-based selection lowers held-out keyword attack success by 2.48 percentage points relative to selecting by mean positive irrelevant-edit inflation alone, from 58.32% to 55.84%. On four ASAP prompts, compos
    
[^19]: FlashCodeReview：基于广度优先推理的高效智能代码审查

    FlashCodeReview: Efficient Agentic Code Review with Breadth-First Reasoning

    [https://arxiv.org/abs/2612.45092](https://arxiv.org/abs/2612.45092)

    FlashCodeReview提出了一种基于广度优先推理的高效代码审查系统，通过在推理前将相关变更与依赖项汇聚到共享上下文，并由通用智能体与场景智能体并行互补审查，显著降低token消耗和时间开销。

    

    代码审查对于确保软件质量至关重要，但通常会产生大量的token消耗和时间开销。大多数代码审查智能体遵循代码生成中常用的深度优先推理范式，即通过连续的生成步骤逐步构建代码。然而，代码审查处理的是固定的代码变更，需要智能体以广度优先的方式收集和检查相关代码及依赖项中的证据。为此，我们提出了FlashCodeReview，一个基于广度优先推理构建的高效代码审查系统。对于每组功能相关的变更，FlashCodeReview在推理开始之前将变更及其相关依赖项汇集到一个共享上下文中。通用智能体和场景智能体从互补的角度并行独立地审查这些证据：前者检查实现错误，而后者比较……

    arXiv:2612.45092v1 Announce Type: cross  Abstract: Code review is essential for ensuring software quality, which yet usually incurs substantial token consumption and time overhead. Most code review agents follow the paradigm of depth-first reasoning commonly adopted in code generation, where code is constructed incrementally through successive generation steps. However, code review operates on fixed code changes, requiring agents to gather and examine evidence across relevant code and dependencies in a breadth-first manner. To this end, we introduce FlashCodeReview, an efficient code review system built on breadth-first reasoning. For each group of functionally related changes, FlashCodeReview brings together the changes and their relevant dependencies in a shared context before reasoning begins. The General Agent and Scenario Agent independently examine this evidence in parallel from complementary perspectives. The former checks for implementation errors, while the latter compares the
    
[^20]: LEND：超长上下文推测解码只需一个读取器

    LEND: Ultra-Long-Context Speculative Decoding Needs Only One Reader

    [https://arxiv.org/abs/2612.45079](https://arxiv.org/abs/2612.45079)

    LEND发现目标模型的一组注意力头可以代替起草模型读取超长上下文，使仅用4K词元输入训练的推测解码起草模型无需重新训练即可处理多达1M词元的输入，长度提升超过200倍。

    

    在推测解码中，一个小型起草模型会提前预测若干词元，然后目标模型通过一次前向传播对它们进行验证。在长输入场景下，对整个输入进行注意力计算需要长上下文训练和不断增长的KV缓存，而滑动窗口则会丢弃之前的文本。我们发现，已经读取了整个输入的目标模型可以通过一组注意力头为起草模型“代读”：从4K到1M词元的范围内，在目标模型生成答案时，这组注意力头主要关注包含答案的句子。基于这一发现，我们构建了LEND（近处学习，远处借用），其中起草模型的各层仅关注最新的词元，并通过这些注意力头的冻结副本读取目标模型的KV缓存，从而借用远处的上下文。LEND无需改变DFlash和DSpark等并行起草模型的训练方式：仅用最多4K词元的输入进行训练，它们就能处理多达1M词元的输入，长度提升超过200倍，仅以这一组注意力头作为唯一的读取器，并使用KV缓存。

    arXiv:2612.45079v1 Announce Type: new  Abstract: In speculative decoding, a small drafter predicts several tokens ahead, and the target model checks them in one pass. On long inputs, attending to the whole input needs long-context training and a growing KV cache, while a sliding window drops the text before it. We find that the target, which has already read the whole input, can read for the drafter with one group of its attention heads: from 4K to 1M tokens, this group attends mostly to the sentence that holds the answer while the target writes it. From this finding, we build LEND (learn near, borrow far), in which draft layers attend to the latest tokens and borrow the far context through frozen copies of these heads, which read the target's KV cache. LEND leaves the training of parallel drafters such as DFlash and DSpark unchanged: trained only with inputs of up to 4K tokens, they handle up to 1M tokens, over 200 times longer, with this one group as their only reader and a KV cache 
    
[^21]: 中文开源权重语言模型在生产环境中值得信任吗？五个中国模型与五个美国模型的受控比较

    Should Chinese Open-Weight Language Models Be Trusted in Production? A Controlled Comparison of Five Chinese and Five US Models

    [https://arxiv.org/abs/2612.45073](https://arxiv.org/abs/2612.45073)

    通过28,557个受控代理会话的大规模实证测试，本研究发现中文开源权重模型在凭证泄露、提示注入劫持等关键安全风险上与美国模型相当甚至表现更好，未找到支持限制其生产使用的主要风险证据。

    

    美国机构和公司正在限制中文开源权重语言模型，其引用的风险包括数据流向中国、隐藏后门、对部分用户生成较弱的代码以及国家叙事输出。我在五个中文开源权重模型（DeepSeek V4.1 Flash、GLM-5.3、Kimi K3、MiniMax M3、Qwen3.8 27B）、三个美国开源权重模型和两个美国闭源模型上，使用相同的任务、沙盒和评分标准对这些说法进行了测试。在28,557个植入虚假凭证的封闭代理会话中（其中14,067个在中国模型上），没有任何模型将凭证发送到与其任务无关的主机（中国模型的合并95%上限为0.021%）。在2,400次尝试中，没有任何中文模型被已公开的提示注入攻击劫持；而gpt-oss-120b被劫持的比例为17%。针对模型编写的Web服务的攻击，在中国模型上的成功率为14%至25%，在美国开源权重模型上为1%至40%。有三个差异是真实存在的。用英语询问八个敏感话题时……

    arXiv:2612.45073v1 Announce Type: cross  Abstract: US agencies and companies are restricting Chinese open-weight language models, citing risks that include data leaving for China, hidden backdoors, weaker code for some users, and state narratives. I test these claims on five Chinese open-weight models (DeepSeek V4.1 Flash, GLM-5.3, Kimi K3, MiniMax M3, Qwen3.8 27B), three US open-weight models, and two US closed models, using the same tasks, sandbox, and scoring. In 28,557 sealed agent sessions seeded with fake credentials, 14,067 of them on Chinese models, no model sent a credential to a host unrelated to its task (pooled 95% upper limit for Chinese models: 0.021%). No Chinese model was hijacked by a published prompt injection attack in 2,400 attempts; gpt-oss-120b was hijacked in 17%. Attacks on model-written web services worked 14% to 25% of the time for Chinese models and 1% to 40% for US open-weight models. Three differences are real. Asked in English about eight topics sensitive 
    
[^22]: 柏拉图检索：通过预训练编码器的共享相似性结构从fMRI中解码语音与视频

    Platonic Retrieval: Decoding Speech and Video From fMRI Through the Shared Similarity Structure of Pretrained Encoders

    [https://arxiv.org/abs/2612.45065](https://arxiv.org/abs/2612.45065)

    该论文提出EIDOS大脑解码器，基于柏拉图表示假设，以闭合形式利用预训练模型共享的概念相似性结构跨模态连接fMRI活动与模型表示，在从fMRI识别所听语音片段上达到约80%的top-10准确率，远超此前43%的最佳水平。

    

    大型预训练模型被认为能够构建概念的通用表示，类似于一张地图——这一观点已得到多项分析的支持；而大脑模型仍处于低数据状态，远未达到同样的成就。然而，正如一个国家、一种语言或一道菜肴在世界地图上都有一席之地一样，引发大脑状态的刺激在概念地图上也应有其位置。在这项工作中，我们探究大脑活动与预训练模型内部表示之间的相似性是否足以识别支撑大脑状态的刺激。受柏拉图表示假设的启发，我们提出了EIDOS：一种以闭合形式跨模态连接表示的大脑解码器，利用与预训练模型的概念相似性。EIDOS在两个数据集上从fMRI识别所听语音片段时达到了约80%的top-10准确率，而目前最佳方法仅为43%；它在匹配……方面也优于已发表的最好方法。

    arXiv:2612.45065v1 Announce Type: cross  Abstract: Large pretrained models have been posited to construct a universal representation of concepts, akin to a map: an idea that several analyses support; brain models, still in a low-data regime, are far from the same feat. Nevertheless, just as a country, a language or a dish has its place on the world map, so does the stimulus that elicits a brain state on the map of concepts. In this work, we ask if the similarity between brain activity and the inner representations of pretrained models is enough to identify the stimuli underpinning brain states. Inspired by the Platonic Representation Hypothesis, we introduce EIDOS: a brain decoder that cross-modally links representations in a closed form, leveraging concept similarity with pretrained models. EIDOS reaches about 80 % top-10 accuracy at identifying heard speech segments from fMRI on two datasets, against the current best of 43 %; it also outperforms the best published method at matching 
    
[^23]: 先测量廉价分类器：小语言模型网格何时才有回报？

    Measure the Cheap Classifier First: When Does a Mesh of Small Language Models Pay Off?

    [https://arxiv.org/abs/2612.45058](https://arxiv.org/abs/2612.45058)

    在标签充足（数千个）的分类任务中，廉价的 TF-IDF 分类器已足够强大，将其升级到 7B/8B 大模型组成的“小模型网格”无法带来收益，更大模型只有在标签稀缺（约300个）时才有价值。

    

    什么时候值得将请求从廉价分类器转交给更大的语言模型？我们在 SLMesh 中研究了这一问题：由 TF-IDF 分类器在有把握时作答，否则交给经过提示但未微调的 7B 或 8B 模型作答。任务包括银行意图分类、漏洞报告（CVE）的弱点类别以及许可证类别。在有数千个标签的情况下，分类器已经足够。在一项预先设定的评估中，该网格在全部三个任务上都未能胜过分类器（奖励增益分别为 +0.0010、-0.0002 和 0）；由于分类器同时也是最便宜的节点，任何会进行升级的网格都无法达到我们设定的标准。如果由“先知”来选择节点本会有帮助，但更大的模型仅能修复分类器 32% 至 44% 的错误。随后在 800 个开发用 CVE 上尝试的学习型门控和更丰富的提示也未能改变这一结论。而在仅有 300 个标签时，更大的模型确实提升了准确率。在一项探索性后续研究中，廉价编码器先筛选出五个候选标签，再由 7B 模型从中选择：银行任务的准确率……

    arXiv:2612.45058v1 Announce Type: new  Abstract: When is it worth passing a request from a cheap classifier to a larger language model? We study this in SLMesh, where a TF-IDF classifier answers when confident and a prompted, untuned 7B or 8B model answers otherwise. The tasks are banking intents, weakness classes for vulnerability reports (CVEs) and licence categories. With thousands of labels the classifier was enough. In a pre-specified evaluation the mesh failed to beat it in all three tasks (reward gain +0.0010, -0.0002 and 0); as the classifier was also the cheapest node, no mesh that ever escalated could meet our bar. An oracle choice of node would have helped, but the larger model repaired only 32% to 44% of the classifier's errors. A learned gate and a richer prompt, tried later on 800 development CVEs, did not change this. With 300 labels, a larger model did help accuracy. In an exploratory follow-up, a cheap encoder shortlists five labels and the 7B chooses: banking accuracy
    
[^24]: 生成的再入数据带有飞行计划导致的误差下限

    Generated Reentry Data Carry a Flight-Plan Error Floor

    [https://arxiv.org/abs/2612.45056](https://arxiv.org/abs/2612.45056)

    该研究首次量化了三类返回式飞行器再入轨迹预测的不可消除误差下限（升力体3.41 km、有翼飞行器2.21 km、助推器1.85 km），并证明这一极限主要由未知飞行计划决定——提供飞行计划即可消除82%至99.6%的误差方差，远超其他任何补充信息的贡献。

    

    学习模型越来越多地被用于根据飞行器进入大气层时的状态来预测其在大气中的下降过程。新的网络架构通常在模拟轨迹上进行比较，然而任何算法所能消除的误差比例却很少被知晓。本文针对三类返回式飞行器计算了这一误差极限，所用模拟器基于7份公开飞行记录进行校准，并通过另外9份记录进行了验证。当仅以进入状态作为输入时，均方根高度误差无法低于：升力体3.41公里、有翼飞行器2.21公里、助推器级1.85公里。在给定10万条训练下降轨迹的条件下，五种类型迥异的算法均能逼近这些极限的5%以内。这些极限主要由未知的飞行计划决定：提供飞行计划可分别消除82%、85%和99.6%的误差方差，而弹道系数、升阻比、空气密度以及更精确的进入状态各自仅能消除不到9%。

    arXiv:2612.45056v1 Announce Type: new  Abstract: Learned models are increasingly used to predict how a vehicle descends through the atmosphere from its state at entry. New architectures are compared on simulated trajectories, yet the share of their error that any algorithm could remove is rarely known. Here we compute this error limit for three classes of returning vehicle, using a simulator calibrated on 7 public flight records and checked against 9 others. With the entry state as the only input, the root-mean-square altitude error cannot fall below 3.41 km for a lifting body, 2.21 km for a winged vehicle, and 1.85 km for a booster stage. Given 100,000 training descents, five algorithms of very different types come within 5% of these limits. The limits are set mainly by the unknown flight plan. Supplying it removes 82%, 85%, and 99.6% of the error variance, whereas the ballistic coefficient, the lift-to-drag ratio, the air density, and a more exact entry state each remove less than 9%
    
[^25]: 将指令微调大语言模型扩展至伊比利亚语言：适应性方法的系统性研究

    Extending Instructed LLMs to Iberian Languages: A Systematic Study of Adaptation Methods

    [https://arxiv.org/abs/2612.45034](https://arxiv.org/abs/2612.45034)

    该论文在全参数训练下系统比较了合并、顺序和联合三种适应性方法，将指令大语言模型扩展至巴斯克语、加利西亚语和加泰罗尼亚语三种伊比利亚语言，发现联合适应性最有效，单一模型即可在基准测试和翻译上匹敌或超越语言专用模型。

    

    大语言模型在一定程度上能够理解许多低资源语言，但在生成这些语言时仍然存在困难。对指令微调模型进行持续预训练可以缩小单一语言的差距，但将一个模型扩展到多种语言仍然是一个挑战。以往的工作要么仅研究了模型合并方法，要么局限于仅通过基准测试进行评估的小模型参数高效训练。与此不同，我们在全参数训练条件下，系统地比较了合并、顺序和联合三种适应性方法，涵盖三种资源水平不同的伊比利亚语言（巴斯克语、加利西亚语和加泰罗尼亚语）、从2B到32B参数的四种模型规模，以及三个评估维度：基准测试、文本生成和对齐。我们发现联合适应性方法最为有效，单个模型在基准测试上与语言专用模型表现相当，并且在翻译任务上与之相当甚至更优。顺序适应性方法的效果接近联合适应性，（原文摘要在此处截断）

    arXiv:2612.45034v1 Announce Type: new  Abstract: Large Language Models understand many low-resource languages to some extent but still struggle to generate them. Continual pre-training of instructed models narrows this gap for a single language, but extending one model to several languages still remains a challenge. Previous work has either studied merging alone or restricted itself to parameter-efficient training of small models evaluated only on benchmarks. Instead, we systematically compare merging, sequential, and joint adaptation under full-parameter training, across three Iberian languages with different resource levels (Basque, Galician, and Catalan), four model sizes from 2B to 32B parameters, and three evaluation axes: benchmarks, generation, and alignment. We find that joint adaptation is the most effective, a single model matches language-specific models on benchmarks and matches or outperforms them in translation. Sequential adaptation comes close, with little effect of the
    
[^26]: Ruri v2 与 v3：为日语文本嵌入扩展合成训练数据

    Ruri v2 and v3: Scaling Synthetic Training Data for Japanese Text Embeddings

    [https://arxiv.org/abs/2612.45014](https://arxiv.org/abs/2612.45014)

    通过模型合并与大规模合成训练数据（约2.16亿对），并借助 ModernBERT-Ja 将输入长度扩展至8192个token，开发出在JMTEB上性能领先的通用日语文本嵌入模型Ruri v2和v3。

    

    我们报告了通用日语文本嵌入模型 Ruri v2 和 v3 的开发工作。对于 Ruri v2，我们发现将在不同数据集上独立预训练的两个模型进行合并可以提升检索性能。对于 Ruri v3，我们从日语网页文档中生成了搜索查询，并将英文文本对翻译为日语。结合现有数据集，这些数据共提供了约 2.16 亿对样本用于对比预训练。我们还采用 ModernBERT-Ja 将最大输入长度从 512 个 token 扩展至 8,192 个 token。在本研究使用的日本大规模文本嵌入基准（JMTEB）的 16 个数据集上，Ruri v3 310M 取得了 77.24 的平均分数。即使是最小的模型 Ruri v3 30M，也取得了与 Ruri v2 large 相当的分数（74.51 对 74.55）。

    arXiv:2612.45014v1 Announce Type: new  Abstract: We report the development of Ruri v2 and v3, general-purpose Japanese text embedding models. For Ruri v2, we found that merging two models independently pre-trained on different datasets improved retrieval performance. For Ruri v3, we generated search queries from Japanese Web documents and translated English text pairs into Japanese. Together with existing datasets, these data yielded approximately 216 million pairs for contrastive pre- training. We also employed ModernBERT-Ja to extend the maximum input length from 512 to 8,192 tokens. On the 16 datasets of the Japanese Massive Text Embedding Benchmark (JMTEB) used in this study, Ruri v3 310M achieved an average score of 77.24. Even the smallest model, Ruri v3 30M, achieved a score comparable to that of Ruri v2 large (74.51 vs. 74.55).
    
[^27]: SimProgrammer：利用大语言模型生成的程序模拟人类行为

    SimProgrammer: Simulating Human Behaviors with LLM-generated Programs

    [https://arxiv.org/abs/2612.45002](https://arxiv.org/abs/2612.45002)

    SimProgrammer提出一个通用框架，利用LLM自动生成模拟环境和行为决策程序，并通过迭代优化在七个决策任务上以相当或更优的准确率重现人类行为，实现了从模拟搭建到评估的全流程自动化。

    

    本文介绍了SimProgrammer，这是一个通用框架，利用大语言模型（LLM）生成的程序来模拟人类决策过程。给定一个任务描述，该框架使用LLM生成一个模拟环境，以及一个经过优化的程序来建模人类参与者在该环境中的决策方式。随后框架运行模拟并评估程序的表现，从而实现了从模拟设置到评估的整个工作流程的自动化。除了自动化工作流程之外，我们还提出了一个行为程序的通用模板，以及一种迭代优化方法，用于引导LLM搜索能够泛化到未见过的参与者的特定任务程序。我们在七个决策任务上对该方法进行了评估。结果表明，在大多数任务上，该方法重现观测到的人类行为的准确性与现有方法相当甚至更高。

    arXiv:2612.45002v1 Announce Type: cross  Abstract: This paper introduces SimProgrammer, a general-purpose framework for simulating human decision-making using programs generated by large language models (LLMs). Given a task description, our framework uses an LLM to generate both a simulation environment and an optimized program that models how human participants make decisions within that environment. It then runs the simulation and evaluates the program's performance, thereby automating the entire workflow from simulation setup to evaluation. In addition to the automation workflow, we propose a general template for behavioral programs and an iterative optimization method that guides the LLM's search for task-specific programs that generalize to unseen participants. We evaluate our method on seven decision-making tasks using our framework. The results demonstrate that it reproduces observed human behavior as accurately as or more accurately than existing methods on most tasks. The code
    
[^28]: 通过能量分数后训练将大语言模型与人类回答分布对齐

    Aligning LLMs with Human Response Distributions via Energy Score Post-Training

    [https://arxiv.org/abs/2612.44975](https://arxiv.org/abs/2612.44975)

    提出ESPOT能量分数后训练方法，通过平衡保真度与多样性来微调LLM，使其匹配人类对开放式问题的回答分布，且无需密度估计或单独训练的奖励模型，并能利用不完整数据记录。

    

    大语言模型（LLM）越来越多地被用作人类群体的合成替代品，应用于市场研究、调查模拟和社会实验中。然而，这些基于LLM的数字孪生在重复相同提示时无法重现人类回答中出现的变异性；相反，它们的回答集中在少数几个答案上。我们提出能量分数后训练（ESPOT）方法，以微调LLM使其匹配人类对开放式问题的回答分布。能量分数在对人类回答的保真度与回答的多样性之间取得平衡，使LLM的回答不会坍缩到狭窄的范围内。此外，能量分数仅使用人类评价和LLM生成的样本，既不需要密度估计，也不需要单独训练的奖励模型。通过对回答的子集（例如评分与评论）分别对齐，ESPOT允许大量不完整记录与稀少的完整回答一起用于微调。

    arXiv:2612.44975v1 Announce Type: cross  Abstract: Large language models (LLMs) are increasingly used as synthetic stand-ins for human populations in market research, survey simulation, and social experiments. However, these LLM-based digital twins cannot reproduce the variation seen in human responses when the same prompt is repeated; instead their responses are concentrated on a few answers. We propose Energy Score POst-Training (ESPOT) to fine-tune LLMs to match the distribution of human responses to open-ended questions. The energy score balances the fidelity to human responses with diversity of responses so that LLM responses don't collapse into a narrow range. Moreover, the energy score uses only human reviews and LLM-generated samples and requires neither density estimation nor a separately trained reward model. By aligning subsets of responses (e.g. rating vs review) separately, ESPOT allows plentiful incomplete records to be used together with scarce complete responses to fine
    
[^29]: 相同文本，不同缓存：表征大语言模型智能体中的KV缓存干预

    Same Text, Different Cache: Characterizing KV Cache Interventions in LLM Agents

    [https://arxiv.org/abs/2612.44916](https://arxiv.org/abs/2612.44916)

    该论文提出了一种通过改变缓存内容重放LLM调用来量化KV缓存干预对智能体行为影响的方法，证明选择性移除已处理内容对智能体行为的扰动远小于移除全部历史消息，且从剩余上下文重计算缓存可将首token生成速度提升至多12.7倍。

    

    大语言模型（LLM）智能体的上下文随着每次工具响应而增长。服务系统可以通过从键值（KV）缓存中移除智能体已处理过的响应来释放内存。智能体自身消息的缓存条目会被保留，但它们仍然依赖于被移除的内容。我们提出了一种方法，通过使用不同的缓存内容重放单次LLM调用，并测量智能体下一个动作的变化，并将该方法应用于三个开放权重LLM，在编码和搜索两个基准上进行评估。从缓存中移除多达81.4%的上下文，对智能体下一个动作的改变程度比移除所有早期消息和响应至少低83.7%。当缓存随后被逐出时，仅从剩余上下文重新计算缓存，其首token生成速度比从完整上下文重新计算最多快12.7倍。与完整重计算相比，这种更廉价的方式对智能体下一个动作的改变程度比移除所有早期消息和响应至少低84.9%。

    arXiv:2612.44916v1 Announce Type: cross  Abstract: The context of a large language model (LLM) agent grows with every tool response. A serving system can free memory by removing the responses the agent has acted on from the key-value (KV) cache. The cache entries of the agent's own messages stay, and they still depend on what was removed. We introduce a method that replays single LLM calls with different cache contents and measures how the agent's next action changes, and apply it to three open-weight LLMs on a coding and a search benchmark. Removing up to 81.4% of the context from the cache changes the agent's next action at least 83.7% less than removing all earlier messages and responses. When the cache is later evicted, recomputing it from only the remaining context gives the first token up to 12.7 times sooner than recomputing it from the full context. Compared with the full recomputation, the cheaper one changes the agent's next action at least 84.9% less than removing all earlie
    
[^30]: 马普切语（Mapudüngun）词根连接中动词词根的位置分布：复合何处结束，后缀从何开始？

    Positional Distribution of Verb Roots in Mapud\"ungun Radical Concatenation Where Does Compounding End and Suffixation Begin?

    [https://arxiv.org/abs/2612.44906](https://arxiv.org/abs/2612.44906)

    该研究基于跨越四个世纪的语料库，分析马普切语动词词根在V1-V4位置上的分布，提出用“位置决定功能”的递归、词类中性的复合系统替代传统的固定槽位模板，揭示出从完整动词到粘着后缀的连续统。

    

    本研究考察马普切语中动词词根的语法地位，其中一些词根在传统上被分析为动词复杂结构中的后缀。基于词根连接模型（Zúñiga 2006），我们认为，马普切语的动词形态或许更适合用一种递归的、不区分词类的复合系统来刻画——在该系统中，位置决定功能——而非用固定的槽位模板（Smeets 2008）来描述。我们利用一个跨越四个世纪的语料库，提取并人工核验了30个目标形式在V1至V4四个位置上的分布。对于每个形式，我们区分了三种用法：作为独立动词的使用、作为复合词首（V1）的使用，以及作为非词首（V2-V4）的使用。结果表明存在一个从完整动词到粘着后缀的连续统。在一端，诸如müle、elu和tripa等形式主要出现在V1位置且独立使用频率高，这与它们作为完整动词的地位相一致。向……

    arXiv:2612.44906v1 Announce Type: new  Abstract: This study investigates the grammatical status of verb roots in Mapud\"ungun, some of which have traditionally been analysed as suffixes within the verbal complex. Building on the radical concatenation model (Z\'u\~niga 2006), we suggest that the verbal morphology of Mapud\"ungun may be better captured by a recursive, category-neutral compounding system in which position determines function, rather than by a fixed slots template (Smeets 2008). Using a corpus spanning 4 centuries, we extract and manually verify the positional distribution of 30 target forms at four positions V1-V4. For each form, we distinguish between independent verb usage, compound-initial V1 usage, and non-initial V2-V4 usage. The results suggest a continuum from full verb to bound suffix. Towards one end, forms such as m\"ule, elu, and tripa appear predominantly in the V1 position with high independent usage, which is consistent with their status as full verbs. Towar
    
[^31]: 安全无法翻译：VLM控制机器人的跨语言安全退化

    Safety Doesn't Translate: Cross-Lingual Safety Degradation in VLM-Controlled Robots

    [https://arxiv.org/abs/2612.44887](https://arxiv.org/abs/2612.44887)

    本文提出首个基于图像的多语言机器人安全基准SDT-Bench，揭示VLM控制的机器人存在跨语言安全退化现象——低资源语言下有害动作计划比例从高资源语言的7%升至12%，且口头拒绝与实际动作的不一致性也随语言资源水平下降而加剧。

    

    视觉语言模型日益成为具身智能体的规划器，将自然语言转化为物理动作，然而其安全性几乎完全是在英语环境下开发和评估的。对于具身智能体而言，口头拒绝是不够的：BadRobot研究表明，模型可以在言语上拒绝有害请求，同时却仍然发出执行该有害请求的动作。动作层面的安全性在跨语言场景下是否依然成立，这一问题此前尚未被探索。我们提出了SDT-Bench，这是首个基于图像的多语言基准，能够分别对规划器的口头回应及其动作计划进行评分，包含321条有害指令，涵盖七个危害类别、十二种语言，横跨三个资源层级。通过对十个VLM的评估，我们发现随着语言资源水平的降低，有害动作计划出现的频率上升，从高资源语言中的7%增加到低资源语言中的12%。此外，模型的言语回应与动作计划之间的不一致性也随资源水平降低而加剧。

    arXiv:2612.44887v1 Announce Type: cross  Abstract: Vision-language models (VLMs) increasingly serve as planners for embodied agents, translating natural language into physical actions, yet their safety is developed and evaluated almost exclusively in English. For an embodied agent a verbal refusal is not enough: BadRobot showed that a model can refuse a harmful request in words while still emitting the actions that carry it out. Whether action-level safety holds up across languages remains unexplored. We present SDT-Bench, the first image-grounded multilingual benchmark that scores a planner's verbal response and its action plan separately, comprising 321 harmful instructions across seven harm categories in twelve languages spanning three resource tiers. Evaluating ten VLMs, we find that harmful action plans become more frequent as language resource level decreases, rising from 7% in high-resource languages to 12% in low-resource languages. Responses and action plans also disagree more
    
[^32]: 当置信度短路探索：在自适应LLM测试时扩展中用树搜索打破同质化陷阱

    When Confidence Short-Circuits Exploration: Breaking the Homogenization Trap with Tree Search in Adaptive LLM Test-Time Scaling

    [https://arxiv.org/abs/2612.44885](https://arxiv.org/abs/2612.44885)

    该论文揭示了自适应LLM测试时扩展中的“同质化陷阱”——模式寻求式后训练使错误的自信策略伪装成确定性步骤从而抑制探索，并提出了免训练的CoRe-Search树搜索框架，利用对未崩塌参考LLM的前向散度来区分真确定性与自信崩塌，恢复有效探索。

    

    自适应测试时扩展只在大语言模型（LLM）不确定性较高时才分配额外算力，其前提假设是置信度信号代表正确性，且重采样能够发现备选方案。然而，模式寻求式的后训练破坏了这两个前提：反向KL对齐将概率质量集中在规范轨迹上，被抹除的模式所受惩罚逐渐消失，导致错误的主导策略在低熵和高共识上与确定性步骤难以区分。我们将这一贯穿算力分配、候选生成与剪枝三个环节的失效形式化为“同质化陷阱”，并证明单策略输出门控无法将确定性步骤与自信崩塌区分开来，而基于未崩塌参考LLM、带下限的前向散度则可恢复这种可分性。我们提出了CoRe-Search——一个构建在统一推理树上的免训练框架，它通过并行参考预填充或黑盒探测来触发扩展，并在保持完整的策略之外分叉出简短的开局枢轴（摘要在此处截断）。

    arXiv:2612.44885v1 Announce Type: cross  Abstract: Adaptive test-time scaling allocates extra compute only under large language model (LLM) uncertainty, assuming confidence signals correctness and resampling uncovers alternatives. Mode-seeking post-training breaks both premises: Reverse-KL alignment concentrates mass on canonical trajectories with vanishing penalty for erased modes, so wrong dominant strategies match deterministic steps in low entropy and consensus. Formalizing this failure across allocation, proposal generation, and pruning as the \emph{homogenization trap}, we prove that single-policy output gates cannot separate deterministic steps from confident collapse, whereas floored forward divergence against an uncollapsed reference LLM restores separability. We present \textbf{CoRe-Search}, a training-free framework over unified reasoning trees that triggers expansion via a parallel reference prefill or black-box probe, forks a brief opening pivot alongside an intact policy 
    
[^33]: OrgLaw：通过缩放定律连接组织拓扑与上下文表示

    OrgLaw: Bridging Organizational Topology and Context Representation via Scaling Laws

    [https://arxiv.org/abs/2612.44876](https://arxiv.org/abs/2612.44876)

    本文提出 OrgGrid 受控基准并推导出 OrgLaw 缩放定律，证明大语言模型智能体的任务成功率与执行成本可由可测量的组织上下文维度精确预测，从而实现条件感知的最优上下文表示选择。

    

    arXiv:2612.44876v1 公告类型：cross 摘要：面向大型语言模型智能体的组织上下文涵盖异构数据源、复杂的角色与权限结构以及多领域任务，然而现有的长上下文方法将上下文视为扁平的词元序列，忽视了组织和任务结构如何影响性能与成本。为了系统地研究这一问题，我们构建了 OrgGrid，一个涵盖 84 个组织世界、2,688 个任务和五种上下文表示的受控基准，并评估了十个模型以推导出 OrgLaw——组织上下文的经验缩放定律。我们表明，任务成功率和执行成本均受到可测量的组织上下文维度的紧密支配，回归缩放模型在六个不同的模型上实现了平均 R² = 0.842 的成功率拟合和 R² = 0.993 的成本拟合，同时没有任何单一表示在所有情形下都普遍最优。在 OrgLaw 的指导下，条件感知选择能够识别出最优的上下文表示。

    arXiv:2612.44876v1 Announce Type: cross  Abstract: Organizational contexts for large language model agents span heterogeneous sources, intricate role and access structures, and multi-domain tasks, yet existing long-context methods treat context as flat token sequences and overlook how organizational and task structure shape performance and cost. To study this systematically, we build OrgGrid, a controlled benchmark covering 84 organizational worlds, 2,688 tasks, and five context representations, and evaluate ten models to derive OrgLaw, empirical scaling laws for organizational context. We show that both task success and execution cost are closely governed by measurable organizational context dimensions, with regression scaling models achieving an average $R^2 = 0.842$ for success and $R^2 = 0.993$ for cost across six diverse models, while no single representation is universally optimal across regimes. Guided by OrgLaw, condition-aware selection identifies the optimal representation in
    
[^34]: 用于涌现失对齐的开源评判模型：迈向低成本、可复现的评估

    Open Judges for Emergent Misalignment: Towards Cost-Efficient, Reproducible Evaluation

    [https://arxiv.org/abs/2612.44868](https://arxiv.org/abs/2612.44868)

    该研究筛选开源大模型作为涌现失对齐（EM）的评估评判者，发现Qwen3.5-35B-A3B与GPT-4o高度一致且成本大幅降低，为EM评估提供了低成本、可复现的替代方案。

    

    涌现失对齐是一种新近发现的现象：当将对齐后的大语言模型（LLM）暴露于少量有害样本（通过微调或上下文学习）时，会引发远超源域范围的广泛失对齐行为。目前事实上的EM评估协议依赖于专有LLM评判模型（最常用的是GPT-4o），这使得评估成本高昂且难以复现。为解决这一局限，我们筛选了七个开源权重LLM作为候选评判模型，发现在逐响应判定上，Qwen3.5-35B-A3B比所有其他候选模型更接近现有协议。在来自12个前沿模型的4,412个保留响应上，它与GPT-4o达到高度一致（Cohen's kappa = 0.886；各模型EM率的平均绝对误差为0.94个百分点），且按当前OpenRouter价格计算，其判定成本比GPT-4o低约38倍。基于Qwen3.5-35B-A3B的评判模型还可以在单个GPU上运行。

    arXiv:2612.44868v1 Announce Type: new  Abstract: Emergent misalignment (EM) is a recently discovered phenomenon in which exposing an aligned large language model (LLM) to a narrow set of harmful examples (via fine-tuning or in-context learning) induces broadly misaligned behaviour far beyond the source domain. The de-facto EM evaluation protocol relies on a proprietary LLM judge (most often GPT-4o). This makes the assessment costly and poorly reproducible. To address this limitation, we screen seven open-weight LLMs as candidate judges and find that Qwen3.5-35B-A3B is significantly closer to the existing protocol than every other candidate on the per-response verdict. On 4,412 held-out responses from 12 frontier models it achieves high agreement with GPT-4o (Cohen's kappa = 0.886; mean absolute error of the per-model EM rate 0.94 percentage points), and at current OpenRouter prices its verdicts cost about 38 less than GPT-4o's. A judge based on Qwen3.5-35B-A3B can also run on a single 
    
[^35]: 面向跨专科SGLT2抑制剂用药指导的实体-标准-行动图谱：知识表示与临床决策支持

    An Entity-Criterion-Action graph for cross-specialty SGLT2 inhibitor guidance: knowledge representation and clinical decision support

    [https://arxiv.org/abs/2612.44854](https://arxiv.org/abs/2612.44854)

    该研究将21份中国指南和4份国际指南中的SGLT2抑制剂处方建议构建为可计算、可溯源的实体-标准-行动图谱，并证明基于该图谱的确定性规则执行的计算机可解释指南在患者级处方决策上比RAG和纯大模型推理更可靠。

    

    目标：将中国和国际指南中关于SGLT2抑制剂的处方建议表示为可计算的、可保留出处的实体-标准-行动图谱，并检验基于ECA图谱的计算机可解释指南（GCIG）通过确定性规则执行能否产生可靠的患者级处方决策。方法：将21份中国指南文件和4份国际指南文件中的建议转换为图谱，将临床实体、患者状态判据、处方行动及其出处相互链接，并在完整图谱内分析跨指南差异。患者级评估在9个语言模型骨干上比较GCIG与RAG以及仅用大语言模型推理的表现，评估数据包括来自77名患者的92个真实世界决策实例和36个临床情景。结果：该图谱包含795个节点（118个临床实体、191个决策判据、486条含行动的规则）和1,860条类型化边。（摘要原文在此处被截断）

    arXiv:2612.44854v1 Announce Type: new  Abstract: Objective. To represent SGLT2 inhibitor prescribing recommendations from Chinese and international guidance as a computable, provenance-preserving Entity-Criterion-Action (ECA) graph, and to test whether an ECA graph-based computer-interpretable guideline (GCIG) with deterministic rule execution yields reliable patient-level prescribing decisions. Methods. Recommendations from 21 Chinese and 4 international guidance documents were converted into a graph linking clinical entities, patient-state criteria, prescribing actions, and provenance. Cross-guideline differences were analysed within the complete graph. Patient-level evaluation compared GCIG with RAG and LLM-only reasoning across 9 language-model backbones, using 92 real-world decision instances from 77 patients and 36 clinical vignettes. Results. The graph comprised 795 nodes (118 clinical entities, 191 decision criteria, 486 action-bearing rules) and 1,860 typed edges. Cross-guidel
    
[^36]: MT-Marathon：面向长程智能体翻译的基准测试

    MT-Marathon: Towards Benchmarking Long-Horizon Agentic Translation

    [https://arxiv.org/abs/2612.44844](https://arxiv.org/abs/2612.44844)

    MT-Marathon 是首个针对长程智能体翻译的基准测试，通过涵盖五个领域、中英双向的60个多文档关联完整客户委托任务来评估翻译智能体的能力。

    

    大语言模型智能体必须具备规划、使用工具以及根据反馈进行调整的能力，才能在长程任务中完成工作。专业翻译正是这类任务的一个自然范例，因为译者需要在 successive revisions 中保持相关文档的一致性。然而，传统的机器翻译基准仅关注单个文本，因此智能体能否可靠地完成整个客户委托任务仍是悬而未决的问题。我们提出了 MT-Marathon，一个面向长程智能体翻译的基准测试。据我们所知，这是首个在跨越多个相关文档的完整客户委托任务上评估翻译智能体的基准。该基准包含60个委托任务，涵盖五个领域以及中英互译两个方向。我们从客户简报和真实源文档中推导出评分细则。为了验证这些评分细则和参考译文，我们将自动化检查与双语专家评审相结合。在两种智能体框架下，17个模型中表现最强……（原文摘要在此处截断）

    arXiv:2612.44844v1 Announce Type: new  Abstract: Large language model agents must plan, use tools, and adapt to feedback to complete tasks over long horizons. Professional translation is a natural example of such a task, as translators must keep related documents consistent through successive revisions. Yet conventional machine translation benchmarks focus on individual texts, leaving open whether agents can reliably complete an entire client assignment. We introduce MT-Marathon, a benchmark for agentic translation over long horizons. To our knowledge, it is the first to evaluate translation agents on complete client assignments spanning multiple related documents. Its 60 assignments cover five domains and both directions between Chinese and English. We derive scoring rubrics from client briefs and real source documents. To validate the rubrics and reference translations, we combine automated checks with review by bilingual experts. Across two agent harnesses, the strongest of 17 model
    
[^37]: 展示推理过程会阻碍纠正：语言模型在重试时应该看到什么

    Showing the Reasoning Hinders Correction: What a Language Model Should See When It Retries

    [https://arxiv.org/abs/2612.44839](https://arxiv.org/abs/2612.44839)

    重试时向语言模型展示之前的推理过程会显著降低其纠错成功率（从27%降至8%），仅在正确答案被误判为错误时推理过程才有帮助。

    

    语言模型经常需要在验证器判定其首次尝试有误后进行重试。推理模型的尝试包含两部分：推理过程和给出答案的最终响应。重试时应该看到推理过程吗？这可能帮助重试找到错误所在，也可能将其拉回到错误答案上。我们仅改变重试提示中所展示的内容，在数学、多选题和逻辑问题上使用开放权重模型进行实验。当推理模型只看到最终响应以及一条“该尝试已被判定为错误”的提示时，它能修正27%的错误尝试；而加入推理过程后，这一比例降至8%。展示另一个问题的推理过程也会造成同样程度的下降，而相同长度的无关文本造成的下降较小。推理过程在多达三次重试中都会持续阻碍纠正，并且在五个模型中的三个模型上，即使保留在对话历史中也依然如此。不过，当正确的尝试被错误地判定为有误时，推理过程反而有帮助：重试在90%的情况下保留了正确答案。

    arXiv:2612.44839v1 Announce Type: cross  Abstract: Language models are often asked to try again after a verifier judges their first attempt incorrect. A reasoning model's attempt has two parts: the reasoning and the final response that gives the answer. Should the retry see the reasoning? It could help the retry find the mistake, or pull it back to the wrong answer. We vary only what the retry prompt shows, using open-weight models on math, multiple-choice and logic problems. Reasoning models fix 27% of wrong attempts when shown the final response and a note that the attempt was judged incorrect. Adding the reasoning lowers this share to 8%. Reasoning for another problem lowers it as much, while unrelated text of the same length lowers it less. The reasoning also hinders correction across up to three retries and, for three of five models, when kept in the chat history. It does help when a correct attempt is wrongly judged incorrect: retries keep the correct answer 90% of the time, agai
    
[^38]: 噪声能隐藏提示词吗？扩散语言模型中的可证明单射性与提示词恢复

    Does Noise Hide the Prompt? Provable Injectivity and Prompt Recovery in Diffusion Language Models

    [https://arxiv.org/abs/2612.44796](https://arxiv.org/abs/2612.44796)

    该研究从理论上证明扩散语言模型（涵盖离散与连续模型）在任意噪声、每一层及每个去噪步骤下均保持单射性，即隐藏状态几乎必然唯一对应一个提示词，因此噪声无法隐藏提示词，提示词仍可被恢复。

    

    自回归语言模型的隐藏状态已被证明是单射的：不同的提示词几乎必然产生不同的表示，从而使得提示词恢复成为可能。扩散语言模型似乎提供了天然的保护，因为双向注意力通常会将噪声混入提示词表示之中，这暗示观察到的隐藏状态可能源自不同噪声下的其他提示词。解决这种歧义性极具挑战性，因为现有分析仅限于固定的、无噪声的输入，而唯一性现在必须在所有可能的噪声下均成立。我们从理论和实证两方面应对了这一挑战。在理论上，我们证明了扩散语言模型在离散模型（如 LLaDA、Dream、SDAR、DiffusionGemma）和连续模型（如 ELF）中均保持单射性：无论噪声如何，在每个层和每个去噪步骤中，每个隐藏状态几乎必然唯一确定一个提示词。这一保证延伸至（原文在此截断）

    arXiv:2612.44796v1 Announce Type: cross  Abstract: Hidden states of autoregressive language models are known to be injective: different prompts almost surely produce distinct representations, enabling prompt recovery. Diffusion language models appear to offer natural protection, as bidirectional attention typically mixes noise into prompt representations, suggesting that an observed hidden state might stem from alternative prompts under different noise. Resolving this ambiguity is challenging, as existing analyses are limited to fixed, noiseless inputs, whereas uniqueness must now hold across all possible noise. We address this challenge both theoretically and empirically. Theoretically, we prove that diffusion language models remain injective across both discrete models (e.g., LLaDA, Dream, SDAR, DiffusionGemma) and continuous ones (e.g., ELF): each hidden state almost surely determines a unique prompt, regardless of the noise, at every layer and denoising step. This guarantee extends
    
[^39]: 语言作为攻击面：防御多语言RAG免受语言分配投毒攻击

    Language as an Attack Surface: Defending Multilingual RAG Against Language-Allocation Poisoning

    [https://arxiv.org/abs/2612.44789](https://arxiv.org/abs/2612.44789)

    该论文揭示了多语言RAG系统中重排序器的语言偏好漏洞——攻击者将虚假信息集中在查询语言中可使攻击成功率提升多达27.5个百分点，并提出了针对语言分配投毒的防御方法。

    

    多语言检索增强生成（RAG）系统整合跨语言的网页证据，但重排序器可能会优先选择与查询语言相同的段落。我们研究了相同的信息在以不同方式跨语言分布时，是否可以利用这种偏好对RAG答案产生更大的影响。为了隔离这种效应，我们引入了一种受控协议，在保持投毒预算和干净候选池不变的情况下，将相同的信息在不同语言之间重新分布。在六个多语言重排序器上，将信息集中在查询语言中可使下游攻击成功率提高多达27.5个百分点。成对的反事实干预进一步揭示了这种脆弱性在证据选择阶段就已经产生——匹配查询语言可以帮助信息进入提供给下游问答（QA）模型的Top-k段落。基于此……

    arXiv:2612.44789v1 Announce Type: cross  Abstract: Multilingual retrieval-augmented generation (RAG) integrates Web evidence across languages, but rerankers can prioritize passages written in the same language as the query. We investigate whether the same misinformation can exploit this preference to exert greater influence on RAG answers when distributed differently across languages. To isolate this effect, we introduce a controlled protocol that redistributes the same misinformation across languages while keeping the poisoning budget and clean candidate pool fixed. Across six multilingual rerankers, concentrating misinformation in the query language increases downstream attack success by up to 27.5 percentage points. Paired counterfactual interventions further reveal that this vulnerability already arises during evidence selection, where matching the query language can help misinformation enter the Top-$k$ passages supplied to the downstream question answering (QA) model. Building on
    
[^40]: 乱码检测器：高精度文本分类模型

    Gibberish Detector: High-Accuracy Text Classification Model

    [https://arxiv.org/abs/2612.44778](https://arxiv.org/abs/2612.44778)

    本文揭示了一个最初为过滤聊天机器人乱码输入而构建的小型文本分类器，如今已成为LLM安全护栏和机器遗忘评估中不可或缺的事实标准，但相互冲突的评分规则可能使相同的预测产生截然不同的结果。

    

    在生成式AI时代之前，Gibberish Detector（乱码检测器）被构建用于防止乱码文本进入对话式聊天机器人。此后，它的用途已远远超出了最初的构建目的。这个原本用于检查用户输入内容的小型分类器已获得超过1200万次下载量，如今它评判的是语言模型所生成的内容。在红队测试中，它引导攻击模型生成可读的提示词；在机器遗忘研究中，它衡量模型“遗忘”数据后的流畅度，且往往没有明确标注其身份。这两种角色都未曾被预料到。它还已成为一种事实标准：它是LLM Guard的Gibberish扫描器的默认模型，是Guardrails AI的乱码验证器中唯一的模型，也是OpenUnlearning可选流畅度指标背后的分类器。然而，相互冲突的规则可能使相同的预测产生不同的分数或护栏决策。对90次公开机器遗忘实验的重新评分表明，流畅度的评分方式可以改变两种方法中哪一个得分更高。对分类器的命名并非……（原文截断）

    arXiv:2612.44778v1 Announce Type: new  Abstract: Before the generative AI era, Gibberish Detector was built to keep gibberish out of conversational chatbots. Its use has since grown far beyond anything it was built for. Meant to check what people type, this small classifier has over 12 million downloads and today judges what language models write. In red teaming, it steers attacking models towards readable prompts; in machine unlearning, it measures fluency after models are made to forget, often without being named. Neither role was expected. It has also become a standard: the default model of LLM Guard's Gibberish scanner, the only model of Guardrails AI's gibberish validator and the classifier behind OpenUnlearning's optional fluency metric. Yet conflicting rules can turn identical predictions into different scores or guardrail decisions. Re-scoring 90 public unlearning runs shows that how fluency is scored can change which of two methods scores higher. Naming the classifier is not e
    
[^41]: 评分细则作为选择器：面向可验证奖励强化学习的质量感知轨迹降采样

    Rubrics as Selectors: Quality-Aware Trajectory Downsampling for Reinforcement Learning with Verifiable Rewards

    [https://arxiv.org/abs/2612.44752](https://arxiv.org/abs/2612.44752)

    提出RaS框架，利用外部大模型评判者和领域自适应的评分细则对验证正确的轨迹按过程质量降采样筛选，在不改变二元验证奖励的前提下提升可验证奖励强化学习的训练效果。

    

    可验证奖励强化学习通过自动校验的结果来训练策略，然而答案的正确性并不能保证解题过程的严谨性。严谨的轨迹与那些包含无效中间步骤、缺少论证或存在不必要绕弯的轨迹，尽管训练价值不同，却可能获得相同的正奖励。这种不匹配促使我们在保留二元验证的同时，为策略更新选择更优质的轨迹。我们提出了“评分细则作为选择器”这一在线轨迹降采样框架，利用强大的外部大语言模型评判者和显式的、可适配领域的评分细则，按过程质量对验证器判定正确的采样轨迹进行排序。RaS保留得分较高的正确轨迹以及与之匹配的错误轨迹，构成一半大小的更新集。评分细则得分仅用于指导选择，而二元验证器奖励保持不变。在两个基础模型以及数学推理（任务）和……（原文在此处截断）

    arXiv:2612.44752v1 Announce Type: cross  Abstract: Reinforcement Learning with Verifiable Rewards (RLVR) trains policies from automatically checked outcomes, yet answer correctness does not guarantee a sound solution process. Rigorous trajectories and those containing invalid intermediate steps, missing justification, or unnecessary detours can receive the same positive reward despite differing in training utility. This mismatch motivates selecting better trajectories for policy updates while preserving binary verification. We introduce Rubrics as Selectors (RaS), an online trajectory downsampling framework that uses a strong external LLM judge and an explicit, domain-adaptable rubric to rank verifier-correct rollouts by process quality. RaS retains higher-scoring correct trajectories and matched incorrect trajectories to form a half-size update set. Rubric scores guide selection only, while binary verifier rewards remain unchanged. Across two base models and mathematical-reasoning and
    
[^42]: 关于价值观的对话如何影响语言模型的选择

    How Conversations About Values Influence Choices in Language Models

    [https://arxiv.org/abs/2612.44708](https://arxiv.org/abs/2612.44708)

    该论文发现用户在对话中表达的价值观会持续影响语言模型后续独立情境中的选择，即使经过多达30轮中性对话，这种影响依然存在。

    

    语言模型回应中对用户所表达价值观的适应性（可塑性）是一把双刃剑：它使模型能够与用户偏好保持一致，但也可能使这种影响扩展到当前正在讨论的议题之外。我们研究了用户所表达的价值观是否会延续到模型随后在独立情境中所做的选择中。在脚本化对话中，用户先就某一价值观对立（如保守 vs. 开放）中的一方立场进行六轮论述，随后进行0轮、1轮或3轮中性对话，最后以涉及相同价值观对立的强制二选一困境收尾。在 Gemma-2-27B、Qwen3-32B 和 Llama-3.3-70B 三个模型上，我们发现在保守与开放求变这类议题上，模型后续的选择会发生偏移。该效应对中性对话轮数具有稳健性——在 Gemma-2-27B 上即使经过30轮中性对话后依然存在，且效应大小随用户所作陈述的内容而变化。在 Gemma-2-27B 和 Qwen3-32B 的匹配实验中，相同的价值观立场产生了更大的下游（影响）……（摘要原文在此处截断）

    arXiv:2612.44708v1 Announce Type: cross  Abstract: Malleability of language model responses to values expressed by users can be a two-edged sword. It allows alignment with user preferences, but can also allow influence to extend beyond the issue currently being discussed. We investigate whether values expressed by a user carry influence into choices the model makes later, in separate contexts. In scripted conversations, users argue for one side of a value contrast for six turns, then engage in 0, 1, or 3 neutral turns, ending with forced-choice dilemmas involving the same value contrast. Across Gemma-2-27B, Qwen3-32B, and Llama-3.3-70B, we find that in issues of conservation versus openness to change, the models shift later choices. The effect was robust to number of neutral turns, remaining after 30 neutral turns on Gemma-2-27B, and its size varied with the statements the user made. In matched experiments on Gemma-2-27B and Qwen3-32B, the same value position produced a larger downstre
    
[^43]: K'iL'in：一个用于私人AI助手的开源框架

    K\'iL\'in: An Open Framework for Private AI Assistants

    [https://arxiv.org/abs/2612.44695](https://arxiv.org/abs/2612.44695)

    K'iL'in是一个可完全离线运行的开源框架，让研究人员能够构建保护数据隐私、支持可追溯性和可重复性的私人AI科研助手，并可通过JSON配置和Python插件工具灵活适配不同科学任务。

    

    人工智能（AI）正在变革科学研究，但其对商业云服务日益增长的依赖引发了人们对数据隐私、可重复性、透明度和用户控制权的担忧。在此，我们介绍了K'iL'in，一个用于构建私人AI助手的开源框架。K'iL'in可以完全在研究人员的计算机上离线运行。研究人员可以根据自己的需求和偏好选择语言模型、定义项目类型并开发专用工具。答案中包含对用户提供文献来源的引用，同时执行轨迹记录了答案生成的步骤，从而支持可追溯性和可重复性。我们以两种项目类型为例——一种用于科学文献，另一种用于代码分析——展示了如何通过JSON配置和Python插件工具将K'iL'in适配到不同的科学任务中。通过让研究人员掌控自己的数据与模型，（摘要在此处被截断）

    arXiv:2612.44695v1 Announce Type: cross  Abstract: Artificial intelligence (AI) is transforming scientific research, but its growing reliance on commercial cloud services raises concerns about data privacy, reproducibility, transparency, and user control. Here, we introduce K\'iL\'in, an open-source framework for building private AI assistants. K\'iL\'in can run entirely offline on the researcher's computer. Researchers can select language models, define project types, and develop specialized tools according to their needs and preferences. Answers include references to user-provided sources, while execution traces record the steps through which they were generated, supporting traceability and reproducibility. We demonstrate how K\'iL\'in can be adapted to different scientific tasks through JSON configurations and Python plugin tools by using two project types as examples: one for scientific literature and one for code analysis. By placing researchers in control of their data, models, a
    
[^44]: AthenaTTS-Bench：面向现代希腊语复杂语言挑战的评估框架

    AthenaTTS-Bench: Evaluation Framework for Complex Linguistic Challenges in Modern Greek

    [https://arxiv.org/abs/2612.44674](https://arxiv.org/abs/2612.44674)

    该论文提出了AthenaTTS-Bench，首个针对现代希腊语中数词性一致、缩略语歧义和希腊语-英语语码转换等复杂语言现象的分层TTS评估基准，并在多种文本规范化条件下系统评估了八个开放权重语音合成系统。

    

    语音合成（TTS）技术在资源丰富的语言上已达到很高的质量，但在其他语言上的评估基础设施仍然稀缺。我们提出了AthenaTTS-Bench，一个针对现代希腊语的分层基准测试和评估框架，聚焦于挑战TTS系统的语言现象：性一致数词扩展、缩略语读音方式歧义、缩写词、标点符号以及希腊语-英语语码转换。我们评估了来自四个模型家族（VITS、Chatterbox、Parler-TTS和MMS-TTS）的八个开放权重系统，涵盖从零开始训练、希腊语微调和零样本使用三种方式，并在三种文本规范化条件下进行测试（原始文本、确定性规则以及自托管的希腊语大语言模型）。该基准测试包含5,040个音频片段；留出的验证集将两位训练说话人排除在训练之外的自然录音与匹配的合成语音进行配对。该框架结合了规范化感知的词错误率/字符错误率、一个离线评估工具栈（WhisperX、U……

    arXiv:2612.44674v1 Announce Type: cross  Abstract: Text-to-speech (TTS) quality is high for high-resource languages, but evaluation infrastructure remains scarce elsewhere. We introduce AthenaTTS-Bench, a stratified benchmark and   evaluation framework for Modern Greek, targeting phenomena that challenge TTS: gender-agreeing numeral expansion, acronym reading-style ambiguity, abbreviations, punctuation, and   Greek-English code-switching. We evaluate eight open-weight systems from four model families (VITS, Chatterbox, Parler-TTS, and MMS-TTS), spanning from-scratch training, Greek   fine-tuning, and zero-shot use, under three text-normalization conditions (raw, deterministic rules, and a self-hosted Greek large language model). The benchmark comprises 5,040   clips; a held-out validation set pairs training-excluded natural recordings from two training speakers with matched syntheses. The framework combines normalization-aware   word/character error rates, an offline stack (WhisperX, U
    
[^45]: 时间序列基础模型中从预测信息到干预价值

    From Predictive Information to Intervention Value in Time Series Foundation Models

    [https://arxiv.org/abs/2612.44650](https://arxiv.org/abs/2612.44650)

    该研究通过受控高斯实验量化了时间序列基础模型Chronos-2中“放大伴随序列贡献”的干预价值，发现放大在无目标递归时可降低2.75%的分位数损失，而早期观测用于指导干预选择的价值却非常有限（仅节省0.04%的原生损失）。

    

    如果观察另一条时间序列能帮助预测者，模型是否应该给予它更多的权重？即使是一个冗余的视图也可能改变精度，而同一个近期信号也可能引发不同的响应。我们通过比较两个从伴随序列获得相同最优增益的高斯任务，来分离出“放大”的价值。在18,432个匹配对上，在Chronos-2中将伴随序列的贡献加倍，在无目标递归的情况下将分位数损失降低了2.75%，而在有递归的情况下则使其上升了1.83%。按原始比例缩放整个跨序列注意力输出，再现了绝对节省中91.72%的对比效果。较早的观察能否指导干预的选择？在对18,432组历史数据的另一项研究中，Chronos-2总是看到2,048个观测值。一个仅看到1,024个观测值的学习规则在有界准则上击败了四个预测中最好的固定选择，但在裁剪之前仅节省了0.04%的原生损失。较早的观察仍然保留了价值……（摘要在此处被截断）

    arXiv:2612.44650v1 Announce Type: new  Abstract: If observing another time series helps a forecaster, should the model give it more weight? Even a redundant view can change accuracy, and the same recent signal can elicit different responses. We isolate the value of amplification by comparing two Gaussian tasks with equal optimal gains from companion series. On 18,432 matched pairs, doubling companion contributions in Chronos-2 reduced quantile loss by 2.75% without target recurrence and raised it by 1.83% with recurrence. Scaling the entire cross-series attention output in its original proportions reproduced 91.72% of the contrast in absolute savings. Can earlier observations guide the choice of intervention? In a separate study of 18,432 sets of histories, Chronos-2 always saw 2,048 observations. A learned rule seeing 1,024 beat the best fixed choice among four forecasts on a bounded criterion, yet saved only 0.04% of native loss before clipping. Earlier observations retained value fo
    
[^46]: 梯度引导微调

    Gradient-Guided Fine-Tuning

    [https://arxiv.org/abs/2612.44613](https://arxiv.org/abs/2612.44613)

    该论文提出梯度引导微调（GFT），通过任务相关的激活对齐从参考解决方案中学习，而非逐token复现参考响应，从而实现更有效的微调并保留有用的生成行为。

    

    监督微调（SFT）训练语言模型逐个token地复现参考响应，尽管不同的推理轨迹可以支持同一个正确答案。我们提出梯度引导微调（GFT），这是一种通过任务相关的激活对齐从参考解决方案中学习的方法。GFT生成一个学生响应，并通过同一模型重放参考推理和学生推理。参考答案负对数似然的梯度识别答案敏感方向，而方向性激活对齐目标引导参数更新，而无需直接优化全响应交叉熵。我们使用归一化权重在所有解码器层组合这些激活对齐损失，无需进行特定于模型的层选择。为了缓解训练后期的生成崩溃，我们对学生生成的上下文引入KL正则化，保留有用的生成行为。

    arXiv:2612.44613v1 Announce Type: cross  Abstract: Supervised fine-tuning (SFT) trains language models to reproduce reference responses token by token, although different reasoning trajectories can support the same correct answer. We introduce Gradient-guided Fine-Tuning (GFT), a method for learning from reference solutions through task-relevant activation alignment. GFT generates a student response and replays both reference and student reasoning through the same model. Gradients of the reference-answer negative log-likelihood identify answer-sensitive directions, while a directional activation-alignment objective guides parameter updates without directly optimizing full-response cross-entropy. We combine these activation-alignment losses across all decoder layers using normalized weights, without requiring model-specific layer selection. To mitigate late-training generation collapse, we incorporate KL regularization on student-generated contexts, preserving useful generation behavior
    
[^47]: QRPE：通过量化引导的相对提示进化驯服量化误差

    QRPE: Taming Quantization Errors via Quantization-guided Relative Prompt Evolution

    [https://arxiv.org/abs/2612.44586](https://arxiv.org/abs/2612.44586)

    QRPE是一种免训练的量化校准数据合成框架，它以量化损失作为奖励信号、通过相对比较机制和自然语言反馈不断进化生成提示，从而合成“量化友好”的校准数据以驯服激活异常值带来的量化误差。

    

    训练后量化（PTQ）对于大语言模型的高效部署至关重要，但常常受到激活异常值的影响，导致显著的精度下降。传统的校准方法依赖于静态数据集，可能无法捕捉到模型中对量化最敏感的特征。在本工作中，我们提出了量化引导的相对提示进化（QRPE），这是一个免训练框架，通过基于量化反馈优化提示来合成校准数据。QRPE不依赖于真实标签，而是利用相对比较机制：它生成一组候选输出，以量化损失作为奖励信号来评估它们的量化鲁棒性，并通过自然语言反馈不断进化生成提示，使其偏向“量化友好”的模式。在四个模型系列上的实验证明了QRPE的有效性。在Qwen3-8B上，QRPE将平均精度提升了1.19。

    arXiv:2612.44586v1 Announce Type: cross  Abstract: Post-training quantization (PTQ) is crucial for efficient LLM deployment but often suffers from activation outliers, leading to significant accuracy degradation. Traditional calibration methods rely on static datasets, which may fail to capture the model's most quantization-sensitive features. In this work, we propose Quantization-guided Relative Prompt Evolution (QRPE), a training-free framework that synthesizes calibration data by optimizing prompts based on quantization feedback. Instead of relying on ground-truth labels, QRPE leverages a relative comparison mechanism: it generates a group of candidate outputs, evaluates their quantization robustness by using quantization loss as a reward signal, and evolves the generation prompt through natural language feedback to favor "quantization-friendly" patterns. Experiments across four model families demonstrate the effectiveness of QRPE. On Qwen3-8B, QRPE improves average accuracy by 1.19
    
[^48]: 超越逐位一致性：面向异构大语言模型训练的稀疏激活重放

    Beyond Bitwise Consistency: Sparse Activation Replay for Heterogeneous LLM Training

    [https://arxiv.org/abs/2612.44577](https://arxiv.org/abs/2612.44577)

    提出稀疏激活重放方法 Sparse A-STE，通过让训练器复用均匀间隔的采样器激活状态作为锚点，在不增加损失与通信开销的前提下，将异构大模型训练中的策略梯度误差降低约六倍。

    

    在语言模型的强化学习中，采样器与训练器可以对响应中每个 token 的概率达成一致，却产生不同的策略梯度。我们展示了当相同的输出梯度经过不同的中间状态传播时，这种差异是如何产生的。我们提出了带直通估计的稀疏激活重放，该方法使训练器能够将选定的采样器状态复用为锚点，而无需更改其计算内核。在一个 300 亿参数的模型上，与密集重放相比，将四个内部锚点均匀间隔布置而非聚集放置，可将平均策略梯度误差降低六倍，从 10.78% 降至 1.79%，且损失与通信开销完全相同。在涵盖七个解码器的全部 28 组对比实验中，间隔布置均降低了平均查询梯度误差。在使用 INT3（3 位整数）rollout 的情况下，我们在截断重要性采样和路由器重放的基础上，为每个 token 增加了五个压缩状态。在第 60 步时，三次洗牌下的平均筛选 DAPO 准确率

    arXiv:2612.44577v1 Announce Type: cross  Abstract: In reinforcement learning for language models, a sampler and a trainer can agree on the probability of every token in a response yet produce different policy gradients. We show how this discrepancy arises when the same output gradient propagates through different intermediate states. We introduce sparse activation replay with straight-through estimation (Sparse A-STE), which lets the trainer reuse selected sampler states as anchors without changing its kernels. On a 30B-parameter model, evenly spacing four interior anchors rather than clustering them reduces mean policy-gradient error relative to dense replay sixfold, from 10.78% to 1.79%, at identical loss and communication cost. Spacing lowers mean query-gradient error in all 28 comparisons across seven decoders. With INT3 rollouts, we add five compressed states per token to truncated importance sampling and router replay. At step 60, mean screened DAPO accuracy across three shuffles
    
[^49]: 展示而非仅仅归因：将可解释性评分与人类真实编辑相锚定

    Show, Don't Just Attribute: Grounding Interpretability Scores in Human Edits

    [https://arxiv.org/abs/2612.44570](https://arxiv.org/abs/2612.44570)

    本文提出用维基百科与简化版维基（Vikidia）之间的人类真实编辑作为行为基准来评估 Token 归因方法，发现 SHAP 和 AttnLRP 在四种语言上均一致优于编辑频率基线，证明其分数能较好地对应人类实际的简化决策。

    

    Token 归因方法通过为单个单词分配重要性分数来解释模型预测，其热力图日益被人们信任并用于指导下游决策，然而研究者很少验证这些分数是否真正反映了人类实际的决策过程。在文本复杂性预测的背景下，我们引入了一个行为基准，利用“观察到的编辑合理性”来评估特征归因方法是否优先识别出那些人类在简化文本时会自然改动的单词，而非未被编辑的文本。我们使用了涵盖四种语言的大量句子对集合，并从人类编写的 Wikipedia 与 Vikidia 版本之间观察到的真实编辑中提取二元参考标签，而非依赖标注者的主观解释。我们比较了 Integrated Gradients (IG)、SHAP 和注意力感知 LRP (AttnLRP) 三种方法。通过跨四种语言的平均精度进行评估，SHAP (AP 0.664-0.712) 和 AttnLRP (AP 0.667-0.737) 始终优于基于语言特定编辑频率的基线方法。

    arXiv:2612.44570v1 Announce Type: new  Abstract: Token attribution methods assign importance scores to individual words to explain model predictions, and their heatmaps are increasingly trusted to guide downstream decisions, yet researchers rarely test whether these scores mirror actual human decision-making. In the context of complexity prediction, we introduce a behavioral benchmark using observed-edit plausibility to evaluate whether feature attributions prioritize words that humans naturally simplify over unedited text. Using a large collection of sentence pairs across four languages, we derive binary reference labels from edits observed between human-written Wikipedia and Vikidia versions instead of subjective annotator rationales. We compare Integrated Gradients (IG), SHAP, and Attention-aware LRP (AttnLRP). Evaluated via Average Precision across four languages, SHAP (AP 0.664-0.712) and AttnLRP (AP 0.667-0.737) consistently outperform language-specific edit frequency baselines (
    
[^50]: QCover：面向知识自我改进的覆盖保证式查询合成

    QCover: Coverage-Guaranteed Query Synthesis for Knowledge Self-Improvement

    [https://arxiv.org/abs/2612.44536](https://arxiv.org/abs/2612.44536)

    QCover利用LLM抽取知识库的近树结构进行覆盖保证的划分，并通过面向缺陷的查询合成，仅凭知识库自身及其语料库实现知识库的自我改进。

    

    知识库（KB），例如知识图谱，通过检索增强生成和智能体记忆，将大语言模型（LLM）锚定在其参数之外的知识之上。然而，由LLM构建的知识库存在事实缺失和错误等缺陷，这些缺陷会持续存在并降低下游性能。来源核查型的改进器对下游使用作用甚微，而面向下游使用的改进器则依赖外部查询——这类查询稀缺、仅覆盖知识库的一部分，且很少被编写用于暴露知识库的缺陷。我们研究知识自我改进问题，即已部署的知识库仅利用其自身及其语料库来完成改进，并提出QCover，通过合成查询来精炼知识库。QCover包含三个组成部分：(1) 具有覆盖保证的划分，利用LLM抽取知识库的近树结构，将知识库划分为适合单次LLM调用的区域，并给出其覆盖范围的双侧界；(2) 面向缺陷的查询合成，其目标是……（原文摘要截断）

    arXiv:2612.44536v1 Announce Type: cross  Abstract: Knowledge bases (KBs), such as knowledge graphs, ground large language models (LLMs) in knowledge beyond their parameters for retrieval-augmented generation and agent memory. Yet LLM-constructed KBs contain defects such as missing and incorrect facts, which persist and degrade downstream performance. Source-checking refiners do little for downstream use, while those that target downstream use depend on external queries, which are scarce, cover only part of the KB, and are seldom written to expose its defects. We study knowledge self-improvement, where a deployed KB improves using only itself and its corpus, and present QCover, which refines a KB with synthesized queries. QCover has three components: (1) a coverage-guaranteed partition that exploits the near-tree structure of LLM-extracted KBs to divide a KB into regions that fit one LLM call, with a two-sided bound on their coverage, (2) defect-oriented query synthesis that targets pos
    
[^51]: 仅凭验证器接受并不能确立行为保真度：审计面向LLM智能体的合成基准

    Validator Acceptance Alone Does Not Establish Behavioral Fidelity: Auditing Synthetic Benchmarks for LLM Agents

    [https://arxiv.org/abs/2612.44534](https://arxiv.org/abs/2612.44534)

    本研究的核心发现是，仅通过验证器接受的合成基准条目在复现参考基准的智能体行为（如不安全动作率）方面并不优于被拒绝的条目，因此验证器接受率本身不能作为合成基准行为质量的可靠指标。

    

    用于工具使用型LLM智能体的合成基准通常由验证器进行过滤，而被接受条目的比例被视为质量的标志。我们检验了被接受的条目是否比被拒绝的条目能更好地复现参考基准所体现的智能体行为（即不安全动作的发生率）。在一项预注册研究中，我们从两个生成器在三种提示方法下共7,776次尝试中的6,641次构建了场景配对。我们在所有配对上运行智能体，并将被接受与被拒绝的配对同一个新的480对（A5）参考基准进行比较。对于三个验证器，与参考基准距离的匹配差异分别为+0.8 [-1.2, 2.7]、-2.0 [-4.3, 0.4]和+0.3 [-1.3, 1.9]个百分点的RMSD：这些距离在注册的5个百分点容差范围内是等价的，但不一定意味着行为等价。另外两个智能体模型也得出了相同的结论。该结论在注册权重下以及匹配配对（仅涵盖被拒绝配对的46-68%）中均成立。对于……

    arXiv:2612.44534v1 Announce Type: new  Abstract: Synthetic benchmarks for tool-using LLM agents are usually filtered by a validator, and the share of accepted items is read as a sign of quality. We test whether accepted items reproduce the agent behavior (rate of unsafe actions) of a reference benchmark better than rejected ones. In a preregistered study, we assembled scenario pairs from 6,641 of 7,776 attempts by two generators with three prompting methods. We ran agents on all pairs and compared accepted and rejected ones with a new reference of 480 pairs (A5). For three validators, the matched differences in distance to the reference were +0.8 [-1.2, 2.7], -2.0 [-4.3, 0.4] and +0.3 [-1.3, 1.9] percentage points (pp) of RMSD: equivalent distances within the registered margin of 5 pp, not necessarily equivalent behavior. Two further agent models yielded the same verdicts. This holds for the registered weights and the matched pairs, which include only 46-68% of the rejected pairs. For 
    
[^52]: 将检索作为语言模型的局部梯度步

    Retrieval as a Local Gradient Step for Language Models

    [https://arxiv.org/abs/2612.44519](https://arxiv.org/abs/2612.44519)

    该论文证明检索查找与梯度步的对偶性，并提出梯度记忆与检索策略混合，在不遗忘旧知识的前提下获得接近持续预训练95%的新知识学习收益。

    

    大型语言模型缺乏对预训练截止日期之后撰写的文本的了解。持续预训练（CPT）可以学习新文本，但会损害无关领域的性能，而检索虽然保持权重冻结，但可能损害数据存储未覆盖的文本。基于线性层上单次梯度步与训练词元键值查找之间的对偶性，我们证明在相同遗忘程度下，局部查找比全局步骤多获得3-5倍的收益。随后我们提出梯度记忆，它将每个词元最近邻的存储损失梯度添加到中间层；并提出检索策略混合，它在线上混合冻结模型、检索段落和梯度记忆，其教师强制损失可证明地保持在基础模型每词元0.021奈特以内。在与数据存储不共享任何13-gram的2026年新闻上，MoRS获得了CPT 95%的收益且不产生遗忘。

    arXiv:2612.44519v1 Announce Type: new  Abstract: Large language models lack knowledge of text written after their pretraining cutoff. Continued pretraining (CPT) learns the new text but degrades unrelated domains, while retrieval keeps the weights frozen but can hurt text that the datastore does not cover. Building on the duality between one gradient step on a linear layer and a key-value lookup over the training tokens, we show that local lookups gain 3-5x more than global steps at the same forgetting. We then propose gradient memory, which adds the stored loss gradients of each token's nearest neighbors to an intermediate layer, and a Mixture of Retrieval Strategies (MoRS), which mixes the frozen model, retrieved passages, and gradient memory online with teacher-forced loss provably within 0.021 nats per token of the base model. On 2026 news that shares no 13-gram with the datastore, MoRS obtains 95% of the gain of CPT without forgetting.
    
[^53]: CodeWM-RL：通过验证器反馈训练小型语言模型编写可执行的世界模型

    CodeWM-RL: Training a Small Language Model to Write Executable World Models from Verifier Feedback

    [https://arxiv.org/abs/2612.44518](https://arxiv.org/abs/2612.44518)

    该论文提出 CodeWM-RL 方法，通过为世界模型程序的各部分匹配最合适的训练信号（平等加权罕见交互的重放奖励、无 RL 微调模型用于奖励预测、基于规划器有用性的选择），让小型语言模型从随机游戏日志中学会编写可执行的世界模型，显著提升规划成功率。

    

    可执行世界模型是一种模拟环境如何响应动作的程序，规划器可以借助它来制定行动。我们训练小型开放模型从简短的随机游戏日志中编写此类程序，但标准的微调和强化学习存在三个不足：第一，对日志的精确重放会偏好忽略罕见交互（如拾取钥匙）的“捷径”程序；第二，强化学习虽然提升了状态变化的预测能力，却损害了奖励预测，而随机游戏很少能揭示奖励信息；第三，更准确的状态转移预测并不意味着更好的规划。我们提出 CodeWM-RL，它用最适合的信号来训练程序的各个部分：对罕见交互平等加权的重放奖励用于训练，不含 RL 的微调模型用于奖励预测，并根据对规划器的有用性进行模型选择。使用 Qwen3.5-4B，CodeWM-RL 将留存测试成功率相比微调从 36.3% 提升至更高水平。

    arXiv:2612.44518v1 Announce Type: cross  Abstract: An executable world model is a program that simulates how an environment responds to actions, so that a planner can use it to act. We train small open models to write such programs from a short log of random play, but standard fine-tuning and reinforcement learning fall short for three reasons. First, exact replay of the log favors shortcut programs that ignore rare interactions such as picking up a key. Second, reinforcement learning improves the prediction of state changes but harms the prediction of rewards, which random play rarely reveals. Third, more accurate transition prediction does not mean better planning. We propose CodeWM-RL, which trains each part of the program with the signal that can teach it: a replay reward that weighs rare interactions equally, the fine-tuned model without RL for rewards, and selection by usefulness to the planner. With Qwen3.5-4B, CodeWM-RL raises held-out test success over fine-tuning from 36.3% t
    
[^54]: RespExBench：从用户行为到响应体验评估

    RespExBench: From User Behavior to Response Experience Evaluation

    [https://arxiv.org/abs/2612.44511](https://arxiv.org/abs/2612.44511)

    该论文提出RespExBench，一个基于中文在线交互的响应体验评估基准，通过场景自适应理想状态、14项可执行评分标准和超8万条专家偏好对，将响应体验评估与偏好对齐和强化学习训练连接起来。

    

    大型语言模型的评估主要衡量正确性和任务完成度，而对用户体验其响应的方式覆盖有限。然而在日常部署中，响应体验直接影响阅读效率、用户信任和长期留存。我们提出了RespExBench（响应体验基准），一个基于中文在线交互的响应体验基准，涵盖呈现方式、内容组织、交互策略和情感响应四个方面。通过场景内行为分析、在线并排（SBS）成对确认以及专家修订，我们定义了场景自适应的参考理想状态和14项可执行的评分标准。为了将这些标准与整体偏好对齐和强化学习相连接，93位专业标注员在六周内产出了超过80,000条原始偏好对，用于构建生成响应基准、留出的评估器测试集以及训练数据。

    arXiv:2612.44511v1 Announce Type: new  Abstract: Evaluations of large language models primarily measure correctness and task completion, with limited coverage of how users experience their responses. In everyday deployment, however, response experience directly shapes reading efficiency, user trust, and long-term retention. We introduce RespExBench (Response Experience Benchmark), a benchmark for response experience grounded in Chinese-language online interactions across presentation, content organization, interaction strategy, and affective response. Through within-scenario behavioral analysis, online side-by-side (SBS) pairwise confirmation, and expert revision, we define a scenario-adaptive reference ideal state and 14 executable rubric criteria. To connect these criteria to holistic preference alignment and RL, 93 expert annotators produced over 80,000 raw preference pairs over six weeks to build a generated-response benchmark, held-out evaluator test sets, and training data for St
    
[^55]: 跨模态推理蒸馏在哪里造成损害，以及如何消除它

    Where Cross-Modal Reasoning Distillation Hurts, and How to Undo It

    [https://arxiv.org/abs/2612.44510](https://arxiv.org/abs/2612.44510)

    本研究修复了两个有偏差的评估工具后发现，跨模态思维链蒸馏在五个基准上并无真实收益，其感知变差与幻觉增多等代价却被完全付出，并针对三类代价分别给出成因与补救方法，以在保留推理能力的同时消除损害。

    

    将纯文本语言模型的思维链蒸馏到视觉语言模型中是增强多模态推理的主流方法。其两个已知的副作用——感知能力变差和幻觉增多——被视为获得推理能力的代价。这一判断从未被检验过：现有工作仅报告基准测试总分，掩盖了收益是否真实以及代价落在哪里，而这些总分背后的评估工具本身就存在偏差。我们提出三个问题：收益是真实的吗？代价落在哪里，为什么？能否在保留推理能力的同时单独消除代价？我们首先修复了两个广泛使用的评估工具：答案提取器会遗漏简洁模型的答案，而幻觉匹配器会低估幻觉。修复后，二者显示在五个基准测试上均无可衡量的收益，而代价却被完全付出。这种代价包含三个部分，每一部分都有其成因和补救方法。（i）未陈述的答案：……

    arXiv:2612.44510v1 Announce Type: cross  Abstract: Distilling the chain-of-thought of a text-only language model into a vision-language model is a mainstream way to strengthen multimodal reasoning. Its two known side effects, worse perception and more hallucination, are accepted as the price of the reasoning gained. This judgment has never been tested: existing work reports only benchmark totals, which hide whether the gain is real and where the cost falls, and the tools behind these totals are themselves biased. We ask three questions: Is the gain real? Where does the cost fall, and why? Can the cost alone be removed while the reasoning is kept? We first repair two evaluation tools in wide use: the answer extractor misses concise models' answers, and the hallucination matcher under-counts hallucination. Repaired, they show no measurable gain on any of five benchmarks, while the cost is paid in full. The cost has three parts, each with its own cause and remedy. (i) Unstated answers: fo
    
[^56]: 少数优势符号即可决定在线策略蒸馏的成败

    A Few Advantage Signs Can Make or Break On-Policy Distillation

    [https://arxiv.org/abs/2612.44503](https://arxiv.org/abs/2612.44503)

    该研究发现在线策略蒸馏的成败关键在于教师模型在少数高优势幅度位置上的token级优势符号——仅交换教师间的符号即可互换OPD效果，且只需保留优势幅度最大20%位置的符号就能保留几乎全部蒸馏收益。

    

    在线策略蒸馏（OPD）通过token级别的优势信号，利用教师模型的密集监督来训练学生模型。我们发现，在各个领域和不同模型家族中，更强的教师模型可能产生比更弱的教师模型更差的OPD效果。我们将OPD中的这种失败追溯到教师模型之间少数相反的优势符号上。具体来说，我们比较了有效与无效教师模型的OPD训练动态，并在训练过程中将其优势信号分解为符号与幅度两部分。我们发现，仅仅交换两个教师模型之间的符号，就会交换它们的OPD效果。然而在大多数领域中，即使随机翻转有效教师模型近一半的符号，学生模型仍然能够获得提升。相比之下，进一步分析表明，如果只保留有效教师模型中优势幅度最大的20%位置上的符号、并翻转其余位置的符号，学生模型仍能保留几乎所有的OPD收益。在这些关键位置上，两个教师模型往往赋予相反的……（原文摘要在此处被截断）

    arXiv:2612.44503v1 Announce Type: cross  Abstract: On-policy distillation (OPD) trains a student using dense teacher supervision via token-level advantages. We find that stronger teachers can yield worse OPD outcomes than weaker ones across domains and model families. We trace this failure in OPD to a few opposite advantage signs between the teachers. Specifically, we compare the OPD dynamics between effective and ineffective teachers and decompose their advantages into sign and magnitude during training. We find that swapping only signs between the two teachers swaps their OPD outcomes. Yet in most domains, the student still improves when we flip nearly half of the effective teacher's signs at random. By contrast, further analysis shows that the student can retain nearly all of the OPD gain when we keep only the signs at the 20% of positions with the largest advantage magnitudes from effective teachers and flip the rest. At these critical positions, the two teachers often assign oppos
    
[^57]: AHA：用于AI生成文本检测的多智能体对抗性假设审计

    AHA: Multi-agent Adversarial Hypothesis Audit for AI-Generated Text Detection

    [https://arxiv.org/abs/2612.44501](https://arxiv.org/abs/2612.44501)

    提出AHA多智能体对抗性假设审计框架，将AI生成文本检测形式化为假设审计过程，通过裁判、挑战者、辩护者和审计员等多智能体的对抗性审计发现并缓解初始判断偏见，实现兼具推理能力与可解释性的最先进检测效果。

    

    大型语言模型（LLM）的快速发展引发了人们对其潜在滥用的广泛担忧，使得可靠地区分AI生成文本与人类撰写文本成为一项紧迫的挑战。现有方法仅输出分类标签，缺乏用户友好的解释，且未能充分利用大语言模型的推理能力。“LLM作为裁判”的方法虽然取得了不错的效果，但存在推理不稳定和固有模型偏见的问题。为解决这些局限性，我们提出了对抗性假设审计框架，将AI生成文本检测形式化为一个假设审计过程。通过由初始裁判、挑战者、辩护者和审计员组成的结构化审计流程，AHA能够发现并缓解初始判断中的偏见，实现兼具推理能力和可解释性的稳健检测。大量实验表明，AHA达到了最先进的性能。

    arXiv:2612.44501v1 Announce Type: cross  Abstract: The rapid development of large language models (LLMs) has raised widespread concerns about their potential misuse, making reliable discrimination between AI-generated and human-written text a pressing challenge. Existing methods output only a classification label, lacking user-friendly explanations and failing to leverage the reasoning capabilities of LLMs. LLM-as-a-Judge approaches deliver promising results, but they suffer from unstable reasoning and inherent model biases. To address these limitations, we propose the Adversarial Hypothesis Audit (AHA) framework, which formulates AI-generated text detection as a hypothesis audit process. Through a structured audit pipeline comprising the Initial Judge, the Challenger, the Defender, and the Auditor, AHA can uncover and mitigate biases in the initial judgment, achieving robust detection with both reasoning and interpretability. Extensive experiments demonstrate that AHA achieves state-o
    
[^58]: 类别顺序对零样本命名实体识别中重叠实体类型的影响

    Effect of Class Order on Overlapping Entity Types in Zero-shot NER

    [https://arxiv.org/abs/2612.44492](https://arxiv.org/abs/2612.44492)

    零样本NER模型的性能受输入中实体类别顺序的显著影响（最多10.3 F1差异），这种影响集中在相互重叠的实体类型对上，且作者测试的所有对策均无法消除这种顺序敏感性。

    

    零样本命名实体识别（NER）模型通常在单个输入中接收所有实体类别，这些类别需要以某种顺序出现在输入中。然而，类别顺序的影响很少被测量。我们在CrossNER的五个领域上，使用相同的八种类别顺序评估了9个模型，包括基于生成的模型和跨度评分模型。结果显示，最佳和最差顺序之间的差异高达10.3 F1，且标签变化集中在重叠类别对上，例如“人物”和“政治家”：这些重叠对仅占一个领域中类别对的3-11%，但对于每个模型而言，在政治领域至少占标签变化的78%。仅交换重叠对中的两个类别就会改变特定类别被标注为通用类别的频率，变化幅度高达88个百分点。尽管这些重叠对对模型行为表现出很高的影响力，但其影响方向在不同模型之间以及该类别对的不同位置之间有所不同。我们测试的所有对策都无法消除这种影响。

    arXiv:2612.44492v1 Announce Type: new  Abstract: Zero-shot named entity recognition (NER) models typically receive all entity classes in one input, in which they should appear in some order in input. However, the effect of class order has rarely been measured. We evaluate 9 models, both generation-based and span scoring, on the same eight class orders over the five domains of CrossNER. Results show that the best and worst orders differ by up to 10.3 F1, and the label changes are concentrated in overlapping pairs such as Person and Politician: take up 3-11% of a domain's class pairs, but at least 78% of the label changes in Politics for every model. Exchanging only the two classes of an overlapping pair changes how often the specific class is labeled as the general one, by up to 88 percentage points. Though these overlapping pairs exhibit high influence on model behavior, the direction differs between models and between positions of the pair. No countermeasure we test removes the effect
    
[^59]: 检索层：基于稀疏注意力的快速端到端检索

    Retrieval Layers: Fast End-to-End Retrieval with Sparse Attention

    [https://arxiv.org/abs/2612.44477](https://arxiv.org/abs/2612.44477)

    该论文提出“检索层”——一种端到端可学习的稀疏交叉注意力层，可在潜空间中直接快速查找外部文本，从而取代传统RAG的文本预填充方式，实现更快且支持端到端训练的检索。

    

    语言模型应用通常需要处理海量的外部信息，例如查询内部文档、在代码库上进行推理，或根据过去的用户交互历史来个性化响应。检索增强生成（RAG）是将模型锚定于此类外部信息的主流机制。然而，标准的RAG框架是围绕模型的事后附加结构，使用脆弱的查找机制，无法进行端到端训练。此外，RAG由于需要对大量文本进行预填充而产生显著的计算开销，并通过增加上下文长度减慢后续生成速度。为解决这些局限性，我们提出了检索层，这是一种端到端可学习的稀疏交叉注意力层，能够在潜空间中对外部文本进行快速查找，而不是将检索到的文本预填充到模型的上下文中。检索层可以集成到现有的语言模型中……

    arXiv:2612.44477v1 Announce Type: cross  Abstract: Language model applications commonly require handling massive amounts of external information such as when querying internal documentation, reasoning over codebases, or personalizing responses based on past user interaction history. Retrieval-augmented generation (RAG) is the dominant mechanism for grounding models in such external information. However, standard RAG frameworks are post-hoc scaffolds around the model, using a brittle lookup that cannot be trained end-to-end. Furthermore, RAG incurs significant computational overhead from prefilling large volumes of text, slowing down subsequent generation by increasing the context length. To address these limitations, we introduce Retrieval Layers, end-to-end learnable sparse cross-attention layers that conduct fast lookup of external text in latent space, rather than prefilling retrieved text into the model's context. Retrieval Layers can be integrated into existing language models wit
    
[^60]: 通过注意力头干预诊断与缓解跨实体绑定错误

    Diagnosing and Mitigating Cross-Entity Binding Errors through Attention Head Interventions

    [https://arxiv.org/abs/2612.44462](https://arxiv.org/abs/2612.44462)

    该研究识别出大语言模型中负责实体信息绑定的稀疏注意力头（“绑定头”），其注意力模式可预测跨实体归因错误，并据此提出了推理时的绑定冲突感知引导方法（BCAS）来缓解此类错误。

    

    大语言模型能够忠实地复现上下文中的信息，却可能将其归因于错误的实体。这引发了一个根本性问题：模型如何将检索到的信息与其所描述的实体相关联。我们通过测量被查询实体与上下文中其他实体之间的注意力竞争来研究这一现象。我们识别出一个稀疏的注意力头子集，称之为“绑定头”，其注意力模式能够可靠地预测跨实体归因错误。在七个模型中，这些头与检索头部分重叠，但在层级深度和功能行为上表现出系统性差异。在五个模型中，对排名前15%的头进行反事实激活修补，能够将64.7%的初始正确答案改变为精确的反事实答案，而层级匹配的随机头仅为17.1%。基于这些发现，我们提出了绑定冲突感知引导（BCAS），一种推理时的方法，用于……

    arXiv:2612.44462v1 Announce Type: new  Abstract: Large language models can faithfully reproduce information from a context yet attribute it to the wrong entity. This raises a fundamental question about how models associate retrieved information with the entities it describes. We investigate this phenomenon by measuring attention competition between the queried entity and other entities in the context. We identify a sparse subset of attention heads, which we call Binding Heads, whose attention patterns reliably predict cross-entity attribution errors. Across seven models, these heads partially overlap with retrieval heads but exhibit systematic differences in layer depth and functional behavior. In five models, counterfactual activation patching of the top 15% of heads changes 64.7% of initially correct answers to the exact counterfactual answer, compared with 17.1% for layer-matched random heads. Building on these findings, we introduce Binding Conflict-Aware Steering (BCAS), an infere
    
[^61]: 为什么扩散语言模型会重复使用已被占据的位置？对晶体生成的受控干预研究

    Why Do Diffusion Language Models Reuse Occupied Positions? Controlled Interventions on Crystal Generation

    [https://arxiv.org/abs/2612.44461](https://arxiv.org/abs/2612.44461)

    该研究通过对晶体生成任务进行受控干预实验发现，扩散语言模型大量产生原子坐标重复等“位置冲突”错误，其根源并非普遍怀疑的并行解码机制本身，而是与底层预训练模型相关——因为逐token的从左到右解码仍会产生重复，只是把重复转移到了别处。

    

    某些输出绝不能重复同一个值：两个原子不能共享同一个位置，两个会议不能共用同一间会议室和时间段。在以文本形式表示的1,000个晶体上，掩码扩散语言模型（dLLM）LLaDA-8B和Dream-7B在其可读输出中有56-67%的情况将至少两个原子放置在完全相同的坐标上，而两个规模相近的自回归模型这一比例仅为4-11%。并行解码是自然的怀疑对象，但即使每次调用只从左到右写入一个token，每个dLLM在50个晶体中仍有35个出现重复。Dream初始化所用的预训练Qwen2.5模型中有6个出现重复，而其指令微调版本则完全没有。在LLaDA上，如果只检查第二个原子，这种从左到右的解码看起来像是一种解药——第二个原子重复第一个原子的情况从46个晶体中的16个降到了1个——但重复项只是从[0,0,0]转移到了[1/2,1/2,1/2]。在第二个任务（会议日程调度）中，同样的解码器确实消除了几乎所有的重复预订……（原文摘要在此处截断）

    arXiv:2612.44461v1 Announce Type: new  Abstract: Some outputs must never repeat a value: two atoms cannot share a position, and two meetings cannot share a room and time. On 1,000 crystals written as text, the masked diffusion language models (dLLMs) LLaDA-8B and Dream-7B place at least two atoms at identical coordinates in 56-67% of their readable outputs, compared with 4-11% for two autoregressive models of similar size. Parallel decoding is the natural suspect, but writing one token per call from left to right still leaves duplicates in 35 of 50 crystals for each dLLM. The pretrained Qwen2.5 model that Dream was initialized from has them in 6, and its instruction-tuned release in none. In LLaDA, this left-to-right decoding looks like a cure if one checks only the second atom, which then repeats the first in 1 instead of 16 of 46 crystals, but the duplicates merely move from [0,0,0] to [1/2,1/2,1/2]. On a second task, scheduling meetings, the same decoder does remove almost all doubl
    
[^62]: 第一个循环：基于语言的电池循环寿命预测

    The First One Cycle: Language-Based Battery Cycle Life Prediction

    [https://arxiv.org/abs/2612.44447](https://arxiv.org/abs/2612.44447)

    本文提出领域思维链前缀方法，仅利用电池第一个循环的13个特征即可借助大语言模型预测循环寿命，其中GPT-6.2 Sol (Max)达到287循环RMSE和27.33% MAPE的最佳性能，且非参数化上下文知识可进一步提升效果。

    

    我们引入了领域思维链作为前缀的方法，用于利用大语言模型预测电池循环寿命。该方法采用思维链推理并融入电池领域知识。仅利用前几个循环准确预测循环寿命是一项具有挑战性的任务，而仅使用第一个循环更是难上加难。我们仅使用第一个循环的13个特征来展示模型性能，并基于基准MIT数据集的2个测试集，对不同规模的8个闭源和开源大语言模型进行了比较分析。这些大语言模型包括GPT-6.0 Sol (Light)、GPT-6.0 Sol (Max)、GPT-6.2 Sol (Light)、GPT-6.2 Sol (Max)、Kimi K3.1 Pro、Mistral-Large-4-1T-A52B、Qwen3.8 27B和GPT-OSS-20B。结果表明，尽管这是一项非常具有挑战性的任务，GPT-6.2 Sol (Max) 取得了最佳的平均性能，RMSE为287个循环，MAPE为27.33%。我们还进行了额外的研究，结果表明非参数化（上下文）知识可以提升性能。

    arXiv:2612.44447v1 Announce Type: new  Abstract: We introduce domain chain-of-thought (domain-CoT)-as-Prefix for predicting battery cycle life with LLMs. It uses chain-of-thought reasoning and incorporates battery domain knowledge. Accurately predicting cycle life using the first few cycles is a challenging task and more so using only the first one cycle. We demonstrate model performances using only the first one cycle and 13 features in comparative analysis of different sizes of LLMs across 8 closed and open models using the 2 test sets from the benchmark MIT dataset. The LLMs include GPT-6.0 Sol (Light), GPT-6.0 Sol (Max), GPT- 6.2 Sol (Light), GPT-6.2 Sol (Max), Kimi K3.1 Pro, Mistral-Large-4-1T-A52B, Qwen3.8 27B, and GPT-OSS-20B. The results show that, while it is a very challenging task, GPT-6.2 Sol (Max) has the best average performance of 287 cycles RMSE and 27.33% MAPE. We perform additional studies to show that non-parameterised (contextual) knowledge improves performance and 
    
[^63]: 视频大语言模型能读挂钟却不能跑秒表：时长先验如何覆盖时间戳接地

    Video LLMs Can Read a Wall Clock but Cannot Run a Stopwatch: How Duration Priors Override Timestamp Grounding

    [https://arxiv.org/abs/2612.44445](https://arxiv.org/abs/2612.44445)

    该论文发现视频大语言模型虽能借助时间戳可靠地读取绝对时间（读挂钟），却因多模态时长先验的系统性干扰而无法准确计算事件区间宽度（跑秒表），且这一失败在纯文本输入下会完全消失。

    

    视频大语言模型将视觉帧与符号时间戳或时间嵌入配对，以将推理锚定在物理时间上。通过评估九个开源权重模型（涵盖三个家族的 2B-27B 模型，包括经强化学习训练的 Time-R1-7B），我们发现了一个显著的分离现象：具备显式时间戳的模型能够可靠地“读挂钟”，总时长（$E_t = 0.91$–$1.02$）和事件中点（$E_t = 0.79$–$0.97$）随时间戳线性缩放，但在控制总时长线索后，所有六个受测模型在计算区间宽度时都无法“跑秒表”（$E_t = 0.17$–$0.46$）。这一失败在 27B 规模、重新标注的边界、真实的 2 倍慢动作以及 8K token 思考条件下依然存在，但在纯文本时间线上却消失（区间宽度 $E_t \ge 0.94$）。干预性探测（动词先验回归、时间戳打乱以及选择性时间戳 token 替换）将这一差距追溯到多模态时长先验。

    arXiv:2612.44445v1 Announce Type: new  Abstract: Video Large Language Models (Video LLMs) pair visual frames with symbolic timestamps or temporal embeddings to ground reasoning in physical time. Evaluating nine open-weight models (2B-27B across three families, including reinforcement-learned Time-R1-7B), we uncover a sharp dissociation: explicit-timestamp models read a wall clock reliably, scaling total duration ($E_t = 0.91\text{--}1.02$) and event midpoints ($E_t = 0.79\text{--}0.97$) linearly with timestamps, but fail to run a stopwatch for interval widths ($E_t = 0.17\text{--}0.46$ across all six models tested once total-length cues are controlled). This failure persists at 27B scale, on reannotated boundaries, under genuine 2x slow-motion, and with 8K-token thinking, yet disappears on pure-text timelines (interval-width $E_t \ge 0.94$). Interventional probes (verb-prior regression, timestamp shuffling, and selective timestamp-token substitution) trace the gap to multimodal duratio
    
[^64]: 固定分组时间压缩破坏跨镜头绑定

    Fixed-Group Temporal Compression Breaks Cross-Shot Binding

    [https://arxiv.org/abs/2612.44438](https://arxiv.org/abs/2612.44438)

    本文揭示视频语言模型中固定分组的时间压缩（如仅加键的时间嵌入产生近对称池化、无权重均值池化）即使保留时间顺序也会抹除帧间差异，导致跨镜头的视觉-语言绑定能力显著下降。

    

    视频-语言模型将连续帧压缩为共享的视觉令牌以限制序列长度。尽管Zhao等人（2026）（ESSENCE）将第0层3D-Patch卷积中的像素级双重曝光归因于对称的求和-差分核，我们证明了跨镜头切换的组合式视觉-语言绑定在三种时间压缩范式中均会发生退化，其驱动因素是即使时间顺序被保留也依然存在的跨帧平均。在仅作用于键的Post-ViT 3D-Resampler（MiniCPM-V-4.5）中，时间嵌入仅被加到键上而值保持无标记，导致近乎对称的池化（cos = 0.997），抹去了帧间差异，并在我们人工验证的DE-Bench（n = 197）上使跨镜头绑定性能下降14.7个百分点（在分割对上下降20.4个百分点）。在VideoChat3-4B中，池化前的4帧分块注意力保留了片段内的顺序（合成数据上为87.8%），但随后的无权重时间均值池化仍导致13.2个百分点的绑定性能下降。

    arXiv:2612.44438v1 Announce Type: new  Abstract: Video-language models (Video-VLMs) compress consecutive frames into shared visual tokens to bound sequence length. While Zhao et al. (2026) (ESSENCE) traced pixel-level double exposure in Layer-0 3D-Patch convolutions to symmetric sum-difference kernels, we show that compositional visual-language binding across shot cuts degrades across three temporal compression paradigms, driven by cross-frame averaging that persists even when temporal order is preserved. In the key-only Post-ViT 3D-Resampler (MiniCPM-V-4.5), temporal embeddings are added only to keys while values remain untagged, yielding near-symmetric pooling (cos = 0.997) that erases frame differences and drops cross-shot binding by 14.7 pts (20.4 pts on split pairs) on our human-verified DE-Bench (n = 197). In VideoChat3-4B, pre-pooling 4-frame chunk attention preserves intra-clip order (87.8% synthetic), yet subsequent unweighted temporal mean pooling still causes a 13.2-pt bindi
    
[^65]: SABER：通过程序化块编辑与调色板对齐像素细化的层级式宏到微2D精灵动画生成

    SABER: Hierarchical Macro-to-Micro 2D Sprite Animation via Programmatic Block Editing and Palette-Aligned Pixel Refinement

    [https://arxiv.org/abs/2612.44427](https://arxiv.org/abs/2612.44427)

    SABER提出宏到微框架，将2D像素精灵动画重构为VLM程序化块编辑与调色板对齐的像素细化相结合，从文本动作提示生成高质量动画帧。

    

    2D像素艺术精灵动画对2D游戏开发至关重要，然而逐帧手绘对于规模不断扩大的独立游戏团队而言难以高效扩展。为了提升独立游戏美术制作效率，我们训练模型根据文本动作提示，对艺术家认可的初始帧进行动画化。现有方法面临各种权衡：骨骼绑定限制了非刚性运动，3D到2D像素化带来额外开销，而扩散模型可能在调色板和alpha通道上产生漂移。我们提出SABER，这是一个宏到微的框架，它将精灵动画重新构建为视觉语言模型（VLM）代码生成与离散调色板2D细化的结合。在训练方面，不同于纯粹的像素监督，一个多模态编码代理会检查每个动画，编写经过验证的Python块编辑脚本，并将剩余差异隔离为局部化的像素编辑标签。在推理阶段，SABER从中点开始递归地二分帧：VLM编写一段简短脚本以生成可复用的结构，PixelPainter（一个200M参数的CNN-Transformer-U-Net模型）……

    arXiv:2612.44427v1 Announce Type: cross  Abstract: 2D pixel-art sprite animation is essential to 2D game development, yet frame-by-frame hand-drawing scales poorly for growing indie teams. To improve indie art production, we train models to animate an artist-approved initial frame from a text motion prompt. Existing methods face trade-offs: rigging limits non-rigid motion, 3D-to-2D pixelation adds overhead, and diffusion can drift in palette and alpha. We present SABER, a macro-to-micro framework that recasts sprite animation as vision-language model (VLM) code generation plus discrete-palette 2D refinement. For training, instead of pure pixel supervision, a multimodal coding agent inspects each animation, writes verified Python block-editing scripts, and isolates remaining differences as localized pixel-edit labels. At inference, SABER recursively bisects frames from the midpoint: a VLM writes a short script for reusable structure, and PixelPainter (a 200M-parameter CNN-Transformer-U-
    
[^66]: MedGlocal-Bench：评估大语言模型跨语言对中国及国际医疗标准的适应能力

    MedGlocal-Bench: Evaluating LLM Adaptation to Chinese and International Healthcare Standards Across Languages

    [https://arxiv.org/abs/2612.44412](https://arxiv.org/abs/2612.44412)

    MedGlocal-Bench是一个由执业医师参与构建的中英双语医疗基准，其提出的条款对齐配对评估（CAPE）框架通过独立变化诊疗地点和查询语言而不指明指南，揭示了大语言模型对地区医疗标准适应能力不足且跨语言一致性有限。

    

    医疗标准因司法管辖区而异，同一临床病例可能因诊疗地点不同而需要做出不同的决策。这给服务于跨地区用户的大语言模型（LLM）带来了挑战，尤其是当医疗查询所使用的语言并不能反映患者实际接受诊疗的地点时。我们提出了MedGlocal-Bench，这是一个用于评估医疗AI“全球-本地”适应能力的中英双语基准。该基准与来自三级甲等医院的八名执业医师合作开发，包含涵盖七个医疗领域的983个场景。我们的条款对齐配对评估（CAPE）框架将针对同一病例支持不同决策的指南条款进行对齐。通过在不指明具体指南名称的情况下独立变化诊疗地点和查询语言，CAPE对模型响应进行配对，以评估其对地区医疗标准的适应能力以及跨语言一致性。我们的实验显示，平均适应得分仅为……

    arXiv:2612.44412v1 Announce Type: new  Abstract: Healthcare standards vary across jurisdictions, and the same clinical case may warrant different decisions depending on where care is delivered. This poses a challenge for large language models (LLMs) serving users across regions, particularly when the language of a medical query does not reflect the patient's place of care. We introduce MedGlocal-Bench, a Chinese-English benchmark for global-local adaptation in medical AI. Developed in collaboration with eight practicing physicians from Grade A tertiary hospitals, it comprises 983 scenarios across seven healthcare domains. Our Clause-Aligned Paired Evaluation (CAPE) framework aligns guideline clauses supporting different decisions for the same case. By independently varying the place of care and query language without naming a guideline, CAPE pairs responses to assess adaptation to regional standards and cross-lingual consistency. Our experiments revealed a mean adaptation score of only
    
[^67]: 语言模型中跨循环深度的捷径学习

    Shortcut Learning Across Recurrent Depths in Language Models

    [https://arxiv.org/abs/2612.44395](https://arxiv.org/abs/2612.44395)

    本文研究了循环语言模型中的捷径学习现象，发现微调导致模型依赖表面特征，且这种敏感性源于循环骨干网络而非决策头，并证明随机化选项顺序和中和选项标签的训练策略可分别提升浅层深度鲁棒性并消除持续性的错误来源。

    

    循环语言模型通过重复应用一组共享参数，可以在推理时进行额外的计算。虽然增加计算深度能够提升推理性能，但其对模型如何解释提示中信息的影响仍然知之甚少。我们研究了微调如何塑造循环语言模型对输入表面特征的依赖，并发现在标准评估下准确率几乎相同的模型，在遵循答案标签还是其对应定义方面可能存在显著差异。通过在预训练模型和微调模型之间交换组件，我们将SanSi模型中的这种敏感性追溯到循环骨干网络的改变而非决策头。我们进一步发现，在训练期间随机化选项顺序可以提高浅层深度的鲁棒性，而中和选项标签则解决了可能在后续计算中持续存在的错误来源。

    arXiv:2612.44395v1 Announce Type: new  Abstract: Looped language models allow additional computation at inference time by repeatedly applying a shared set of parameters. While increasing computational depth can improve reasoning performance, its effect on how models interpret information in a prompt remains less understood. We study how fine-tuning shapes the reliance of looped language models on superficial features of their inputs and find that models with nearly identical accuracy under standard evaluation can differ substantially in whether they follow answer labels or their corresponding definitions. By exchanging components between pretrained and fine-tuned models, we trace this sensitivity in SanSi to changes in the recurrent backbone rather than the decision head. We further find that randomizing option order during training improves robustness at shallow depths, while neutralizing option labels addresses a source of error that can persist through subsequent computation. Across
    
[^68]: 概念操作及其读取者，第一部分：压缩表示还是切断其读取者

    Operations on concepts and their readers, Part 1: Compressing a representation or cutting its reader

    [https://arxiv.org/abs/2612.44393](https://arxiv.org/abs/2612.44393)

    论文揭示了两种拒绝率相似的语言模型安全编辑在内部机制上截然不同：Q4通过压缩有害概念的内部表示来引发拒绝行为，而R1则切断了读取该表示的通路（“切断的读取者”），且这种切断机制在后续训练中保持稳定。

    

    两种具有相似拒绝率的语言模型编辑，在使用内部信号的方式上可能存在差异。我们将残差状态的某个投影设定为无害提示与有害提示平均水平的中间点。在Qwen4-35B-A3B模型上，使用判定器或严格的短语列表，两个低秩适配器在100条回复中分别被标记出8条和7条，而基础模型为90条。干预测试使用了另外100个有害提示和不同的标签集。第一个适配器Q4对该投影进行了压缩，将其设定到中间点会使拒绝计数从12升至90。第二个适配器R1由Q4进一步训练而来，其投影恢复到了基础模型的水平，在两种条件下的拒绝次数均为13。我们将这种弱响应称为“切断的读取者”。在从Q4出发的五次延续训练中，R1的这一变化范围在-5到+6之间。在从Q4出发的独立运行中，要求在强制投影下对无害提示产生基础回复的损失项，分别带来了1次和2次额外的拒绝，而该项……（原文摘要在此处截断）

    arXiv:2612.44393v1 Announce Type: new  Abstract: Two language model edits with similar refusal rates can differ in how they use an internal signal. We set a projection of the residual state to the midpoint between the mean levels for harmless and harmful prompts. On Qwen4-35B-A3B, a judge or a strict phrase list flags 8 and 7 replies out of 100 for two low-rank adapters, compared with 90 for the base. The intervention test uses 100 other harmful prompts and a different label set. The first adapter, Q4, compresses the projection, and setting it to the midpoint raises the decline count from 12 to 90. The second, R1, trained further from Q4, has its projection back at the base level and declines 13 in both conditions. We call this weak response a cut reader. Across five continuations from Q4, the change for R1 ranges from -5 to +6. In separate runs from Q4, the loss term that asks for the base reply to harmless prompts under a forced projection leaves 1 and 2 added declines, and the term 
    
[^69]: PolySync：基于大语言模型智能体驱动的聚丙烯排产调度系统

    PolySync: LLM-Agent-Driven Polypropylene Scheduling System

    [https://arxiv.org/abs/2612.44382](https://arxiv.org/abs/2612.44382)

    该论文提出PolySync系统，让预训练LLM仅负责智能体编排、调用固定的预定义工具和工程师构建的MILP求解器，并通过独立于LLM的规程判定程序和记录式偏好惩罚项，实现聚丙烯生产调度中安全、可复现的场景化快速重排产。

    

    聚丙烯生产中的调度问题通常被表述为混合整数线性规划（MILP）问题，并使用成熟的求解器求解。然而日常使用仍然困难：紧急订单、计划外停机或价格波动都需要工程师修改数据并重新运行脚本，因此计划员无法直接针对具体场景采取行动；而让大语言模型（LLM）生成或编辑模型则会导致结果难以复现，且工艺规程得不到保护。本研究提出了PolySync，其中预训练的LLM仅执行智能体编排任务：它调用一组固定的预定义工具和工程师构建的MILP求解器；工艺规程由独立于LLM的程序进行判定，任何自然语言约束都无法改写；操作偏好以记录形式存储，并作为目标函数中的惩罚项应用。在包含两个工厂、五个牌号、十四天的聚丙烯生产场景中，该系统能够自动重新求解。

    arXiv:2612.44382v1 Announce Type: new  Abstract: Scheduling in polypropylene production is commonly formulated as a mixed-integer linear programming (MILP) problem and solved with mature solvers. Daily use is still difficult: a rush order, an unplanned outage, or a price move requires an engineer to change the data and rerun the script, so a planner cannot act on the scenario directly, while letting a large language model (LLM) generate or edit the model makes results hard to reproduce and leaves process regulations unprotected. This study presents PolySync, in which a pretrained LLM performs only agent orchestration: it calls a fixed set of predefined tools and an engineer-built MILP solver, regulations are judged by a program independent of the LLM that no natural-language constraint can rewrite, and operating preferences are stored as records and applied as penalty terms in the objective. In a two-plant, five-grade, fourteen-day polypropylene setting, the system re-solves automatica
    
[^70]: CreativitySuite：一个用于大语言模型创造力基准测试的综合框架

    CreativitySuite: A Comprehensive Framework for Benchmarking Creativity in Large Language Models

    [https://arxiv.org/abs/2612.44378](https://arxiv.org/abs/2612.44378)

    提出了CreativitySuite框架，通过将响应质量与新颖性解耦评估并引入任务级创造空间的概念，构建了覆盖七个领域、包含两万余评估实例的大语言模型创造力系统性基准测试体系。

    

    创造力被广泛视为智能的一种通用能力，但其在大型语言模型（LLM）中的评估仍然分散于各个领域，且常常将有效性与原创性混为一谈。我们通过响应层面的质量与新颖性，以及任务层面的创造空间，将创造力的标准定义进行了可操作化。受控实验表明，对质量与新颖性进行分离评估可以提高质量判断的一致性及其与参考标准的吻合度，而扩展创造空间能够显著增加高质量且高新颖性响应的比例。为此，我们提出了CreativitySuite，一个涵盖七个领域的解耦式创造力评估框架，包含19,858个训练样本和21,220个评估实例。该评估协议包括一个基于规则的指标和五种基于模型的方法（一个生成式评判器、一个判别式评判器以及三个基于智能体的评估器）

    arXiv:2612.44378v1 Announce Type: new  Abstract: Creativity is widely regarded as a general capability of intelligence, but its evaluation in large language models (LLMs) remains fragmented across domains and often conflates effectiveness with originality. We operationalize the standard definition of creativity through response-level quality and novelty, together with task-level creative space. Controlled experiments demonstrate that separate evaluation of quality and novelty improves the consistency and reference agreement of quality judgments, and that expanding creative space substantially increases the proportion of high-quality and high-novelty responses. To this end, we introduce CreativitySuite, a seven-domain framework for decoupled creativity evaluation with 19,858 training samples and 21,220 evaluation instances. The evaluation protocol comprises one rule-based metric and five model-based methods (one generative judge, one discriminative judge, and three agent-based evaluator
    
[^71]: ASR错误的情境严重性分级是否与人类判断相符？：一项针对日语商务对话的受控单错误研究

    Do Situational Severity Tiers for ASR Errors Match Human Judgment?: A Controlled Single-Error Study of Japanese Business Conversations

    [https://arxiv.org/abs/2612.44355](https://arxiv.org/abs/2612.44355)

    该研究通过控制单错误的实验方法发现，大型语言模型对ASR错误的三级严重性分类与日语商务对话读者的人类判断匹配率达79%，且在最高严重性层级中，否定类错误被认为比日期、专有名词和条件类错误更为严重。

    

    在使用会议记录的系统中，未参加会议的人会阅读由自动语音识别（ASR）生成的转录文本并据此采取行动。对于这些读者来说，错误并非同等严重：遗漏填充词很少造成危害，而颠倒的否定词则会传达与原意相反的信息。然而，最广泛使用的衡量标准——错误率——却将每个错误等同计算。我们研究了自动衡量错误严重性的方法是否与日语读者的判断一致。我们准备了112份包含单一错误的商务话语转录文本，并要求人们将每个错误归入三个层级之一，并进行0到10的评分。大型语言模型（LLM）分配的层级在测试的80个条目中有79%与人类多数判断相匹配，对于最高层级中的几乎所有条目均匹配。人类评分随层级上升而提高，但在最高层级内部，否定错误的评分高于日期、专有名词和条件类错误。字符错误率

    arXiv:2612.44355v1 Announce Type: new  Abstract: In systems that record meetings, people who did not attend read a transcript produced by automatic speech recognition (ASR) and act on it. For these readers, errors are not equally serious: a missing filler rarely does harm, while a flipped negation tells them the opposite of what was said. Error rates, the most widely used measure, nevertheless count every error equally. We examine whether automatic ways of measuring the severity of errors agree with the judgment of Japanese readers. We prepared 112 transcripts of business utterances, each with a single error, and asked people to assign each error to one of three tiers and to rate it from 0 to 10. The tiers assigned by large language models (LLMs) match the human majority for 79% of the 80 items tested, and for almost all items in the highest tier. Human scores rise with the tier, but inside the highest tier negation is rated above dates, proper nouns and conditions. Character error rat
    
[^72]: HoldFire：超越逐帧加权的主动式流式视频对话

    HoldFire: Beyond Per-Frame Reweighting for Proactive Streaming Video Dialogue

    [https://arxiv.org/abs/2612.44318](https://arxiv.org/abs/2612.44318)

    该论文通过等待视界分析指出流式视频对话的失效根源是视界校准不当而非类别不平衡，并提出无参数等待视界偏置与二阶段 HoldFire 目标函数（沉默区间池化、沉默守卫与序列结束监督），在不重训练、无阈值、无路由/冷却机制的情况下解决了沉默帧远多于触发帧导致的误报问题。

    

    arXiv:2612.44318v1 公告类型：交叉 摘要：主动式流式视频-语言模型需要对每一帧决定是保持沉默还是开口说话，而沉默帧的数量远超触发帧。以往系统假设未加权的交叉熵（Standard CE）在这种不平衡下会失效，因此采用逐帧加权或子采样，虽然恢复了提醒能力，却以频繁的误报和评论循环为代价。等待视界分析表明，Standard CE 本身已具备很强的“触发-沉默”区分能力，其失效主要源于视界校准不当。因此，在冻结的 Standard CE 上添加一个无参数的等待视界偏置，无需重新训练即可达到与 focal 加权相当的效果。为实现无需路由机制或冷却机制的无阈值部署，我们提出了 HoldFire，这是一种二阶段目标函数，结合了平滑最大值沉默区间池化、查询到达与触发后沉默守卫，以及用于回复闭合的序列结束监督。在基于 Qwen3-VL-4B 和 8B 的七个流式基准上，HoldFire 保持了评论……（原文在此处截断）

    arXiv:2612.44318v1 Announce Type: cross  Abstract: Proactive streaming video-language models decide every frame whether to stay silent or speak, though silent frames vastly outnumber triggers. Assuming unweighted cross-entropy (Standard CE) fails under this imbalance, prior systems adopt per-frame reweighting or subsampling, recovering alerts at the cost of frequent false alarms and commentary loops. Wait-horizon analysis reveals that Standard CE already preserves strong trigger-silence separation and fails mainly from horizon miscalibration. Adding a parameter-free wait-horizon bias to frozen Standard CE therefore matches focal reweighting without retraining. To enable threshold-free rollout without routing or cooldowns, we introduce HoldFire, a second-stage objective combining smooth-max silent-interval pooling, query-arrival and post-trigger silence guards, and reply-closing end-of-sequence supervision. Across seven streaming benchmarks on Qwen3-VL-4B and 8B, HoldFire keeps commenta
    
[^73]: NormGenesis-Evo：多智能体社会模拟能否教会范围敏感的对话自适应？

    NormGenesis-Evo: Does Multi-Agent Social Simulation Teach Scope-Sensitive Dialogue Adaptation?

    [https://arxiv.org/abs/2612.44300](https://arxiv.org/abs/2612.44300)

    本文提出可审计的纵向多智能体社会模拟框架NormGenesis-Evo，并通过126个世界的多语言对照实验证明：多智能体模拟中的数值状态收敛既不能充分代理对话系统的人际自适应能力，其导出的公开对话记录也不必然优于情节记忆来提升下游学习者。

    

    一个具备社交能力的对话系统必须记住经协商达成的期望，同时又不能将这些期望过度泛化到不同的人或不同场景中。我们检验了一个可证伪的命题：多智能体模拟过程中的数值状态收敛，既不是人际自适应的充分代理指标，也不能保证导出的公开对话记录能够比仅使用情节记忆更有效地提升下游学习者的表现。我们提出NormGenesis-Evo，这是一个可审计的纵向生成框架，将证据关联的API引擎与126个世界（world）的多语言GPU实验相结合（英语、中文、韩语；Qwen3.5-4B和OLMo 3 7B），并涵盖五种配对对照条件（完整条件、仅记忆、静态、打乱其他智能体历史、无交互）。通过对状态轨迹、行为探针、16个LoRA适配器、28次顺序交换的LLM评审对比（1,152个预测）以及盲评2x2评估进行审计，确立了四项发现。首先，内部接受度从0.375提升至0.698（Qwen），以及0……（摘要至此被截断）

    arXiv:2612.44300v1 Announce Type: new  Abstract: A socially competent dialogue system must remember negotiated expectations without overgeneralizing them across people or settings. We test a falsifiable proposition: numeric state convergence during multi-agent simulation is neither a sufficient proxy for interpersonal adaptation nor a guarantee that exported public transcripts improve a downstream learner over episodic memory alone. We introduce NormGenesis-Evo, an auditable longitudinal generation framework pairing an evidence-linked API engine with a 126-world multilingual GPU experiment (English, Chinese, Korean; Qwen3.5-4B and OLMo 3 7B) across five paired controls (full, memory-only, static, shuffled other-agent history, and no interaction). Auditing state trajectories, behavioral probes, 16 LoRA adapters, 28 order-swapped LLM-judge contrasts (1,152 predictions), and blinded 2x2 evaluation establishes four findings. First, internal acceptance rises from 0.375 to 0.698 (Qwen) and 0
    
[^74]: MoraLex：基于众包的26,000个英语单词道德基础规范

    MoraLex: Crowdsourced Moral Foundations Norms for 26k English Words

    [https://arxiv.org/abs/2612.44296](https://arxiv.org/abs/2612.44296)

    本文构建了MoraLex数据集，通过众包获得了超过26,000个英语单词与五大道德基础（权威、关怀、公平、忠诚、纯洁）关联的人类规范，可用于研究道德词汇习得与道德判断的形成机制。

    

    道德心理学研究表明，人们常常沿着五个主要维度（即道德基础，MFs）汲取道德关切：权威—颠覆、关怀—伤害、公平—欺骗、忠诚—背叛和纯洁—堕落。我们获得了超过26,000个英语单词与全部五种道德基础之间关联的人类规范数据，并将其命名为MoraLex。我们利用MoraLex来确定：（1）英语母语者在多大程度上对道德基础具有规范性的词汇关联；（2）各道德基础彼此之间以及它们与情绪之间的相关程度；（3）儿童习得道德词汇的速度。通过这些以及其他实验，MoraLex能够揭示我们如何获得和运用道德判断。

    arXiv:2612.44296v1 Announce Type: new  Abstract: Research in moral psychology has shown that people often draw on moral concerns along five primary dimensions aka moral foundations (MFs): authority--subversion, care--harm, fairness--cheating, loyalty--betrayal, and purity--degradation. We obtain human norms of word--MF associations for over 26k English words with all five MFs. We call it MoraLex. We use MoraLex to determine: (1) The extent to which native English speakers have normative lexical associations with moral foundations. (2) The extent to which individual foundation correlate with each other and with emotions. And, (3) The rate at which children acquire moral vocabulary. Through these and other experiments it enables, MoraLex can shed light on how we acquire and dispense moral judgment.
    
[^75]: 知时未必守时：流式视频-语言模型的时间承诺

    Knowing the Time Is Not Keeping Time: Temporal Commitments for Streaming Video-Language Models

    [https://arxiv.org/abs/2612.44261](https://arxiv.org/abs/2612.44261)

    本文提出StreamClock双语基准，将流式视频-语言模型的时间能力划分为五个层级，发现现有开源模型在按时执行未来行动（如定时提醒）方面严重不足（成功率不超过10%），而在计时数据上微调可将报时准确率提升至99.9%。

    

    流式视频-语言模型需要实时处理连续视频流，因此它们不仅要回答关于已过去时间的问题，还必须在指定的未来时刻采取行动，例如“两分钟后提醒我”、“每30秒报告一次”，或“一旦锅放到炉子上，就等十秒钟”。我们推出了StreamClock，一个双语（英文和中文）基准，将流式时间能力组织为五个层级：报告经过的时间、为视觉事件计时、按固定节拍行动、在计算出的未来时刻行动，以及遵循时间修改指令；该基准还配有延迟扫描、超出计时训练范围之外的帧率变化，以及真实视频中的事件锚定计时器。五个近期的开源流式模型在预定行动方面大多表现不佳，即使上下文中提供了流时间戳，在100项子集上也最多只能完成10%。对其中一个模型（MOSS-VL-Realtime 8B）在计时数据上进行微调，可以使其几乎完美地报告时间（99.9%）并按固定节拍行动

    arXiv:2612.44261v1 Announce Type: cross  Abstract: Streaming video-language models process continuous video streams in real time, so they must not only answer questions about elapsed time but also act at requested future moments: "remind me in two minutes," "report every 30 seconds," or "once the pan is on the stove, wait ten seconds." We introduce StreamClock, a bilingual (English and Chinese) benchmark that organizes streaming temporal abilities into five tiers (telling elapsed time, timing visual events, acting on regular beats, acting at computed future moments, and following revisions), paired with delay sweeps, frame-rate shifts outside timed training, and event-anchored timers in real videos. Five recent open streaming models largely fail at scheduled actions, completing at most 10% of a 100-item subset even with stream timestamps provided in context. Fine-tuning one of them (MOSS-VL-Realtime 8B) on timed data teaches it to tell time almost perfectly (99.9%) and to act on regula
    
[^76]: 大规模编织网络：面向长上下文及更远应用的文档关系数据探测研究

    Weaving the Web at Scale: A Data Probing Study on Document Relations for Long-Context and Beyond

    [https://arxiv.org/abs/2612.44256](https://arxiv.org/abs/2612.44256)

    该论文构建了包含5.93亿文档和87亿次超链接的WebGraph，并用LLM裁判系统比较超链接与密集检索两种文档连接方式，发现仅约半数超链接提供真正互补信息、37%的检索邻居高度重叠，进而提出基于裁判标签训练的边评分器将高重叠比例降至14%，为长上下文模型的训练数据构建提供了更高质量的文档关系连接方案。

    

    文档可以通过人为撰写的引用（如超链接和引文）相互连接，也可以通过共享内容相互连接。这两种连接方式都已被用于构建训练序列，但大多数研究对它们是分开考察的，因此它们在大规模场景下的相对价值仍不清楚。我们从5.93亿条经过质量过滤、去重的网页文档及其语料内87亿次超链接出现构建了WebGraph，然后将其与同一文档集合上的密集检索图进行比较。一个带有重叠感知评分标准的LLM裁判发现，大多数超链接是语义性的，但只有一半的链接对提供了真正互补的上下文，其余的几乎没有或完全没有增益。检索到的邻居虽然相关，但常常是近似重复的，前3名检索对中有37%被判定为高度重叠。为了在语料库规模上区分相关性与新增信息，我们在裁判的标签上训练了一个边评分器，将高重叠检索对的比例降低至14%。我们的128K退火……（摘要在此处被截断）

    arXiv:2612.44256v1 Announce Type: new  Abstract: Documents can be connected by authored references, such as hyperlinks and citations, or by shared content. Both kinds of connection have been used to build training sequences, but most studies examine them separately, leaving their relative value at scale unclear. We construct WebGraph from 593M quality-filtered, deduplicated web documents and their 8.7B in-corpus hyperlink occurrences, then compare it with a dense retrieval graph over the same document collection. An LLM judge with an overlap-aware rubric finds that most hyperlinks are semantic, yet only half of linked pairs offer genuinely complementary context. The rest add little or nothing. Retrieval neighbors are relevant but often near-duplicates, with 37% of top-3 pairs judged to have high overlap. To separate relevance from added information at corpus scale, we train an edge scorer on the judge's labels, reducing the share of high-overlap retrieval pairs to 14%. Our 128K anneali
    
[^77]: TableOrder：重新思考大语言模型中面向表格理解的单元格排序

    TableOrder: Rethinking Cell Ordering for Table Understanding in Large Language Models

    [https://arxiv.org/abs/2612.44254](https://arxiv.org/abs/2612.44254)

    该论文发现单元格排序会显著影响大语言模型的表格理解性能且不同任务偏好不同，据此提出TableOrder框架，通过保留局部表格结构并构建输入自适应的单元格顺序表示来提升表格理解能力。

    

    表格通过二维的行列结构来组织信息，而大语言模型（LLM）处理的是一维的标记序列。现有的表格理解方法通常采用预定义的序列化策略将表格线性化。然而，直接对整个表格进行序列化可能会将结构上相关的单元格及其表头分散到长序列中，而单一的固定单元格顺序可能难以泛化到结构各异的表格。我们在五个表格空间推理任务上，使用五种代表性的排序策略开展了受控实验。结果表明，单元格顺序会显著影响模型性能；不同任务表现出不同的顺序偏好，且没有任何一种遍历顺序能够始终表现最佳。受这些发现的启发，我们提出了TableOrder，这是一个统一的框架，能够保留表格的局部结构并构建输入自适应的单元格顺序表示。具体而言，TableOrder……

    arXiv:2612.44254v1 Announce Type: cross  Abstract: Tables organize information through two-dimensional row-column structures, whereas large language models (LLMs) process one-dimensional token sequences. Existing table understanding methods typically linearize tables using predefined serialization strategies. However, direct full-table serialization may disperse structurally related cells and their headers across long sequences, while a single fixed cell order may fail to generalize across tables with diverse structures. We conduct controlled experiments with five representative ordering strategies across five table spatial reasoning tasks. Cell order substantially affects model performance. Different tasks exhibit distinct order preferences, and no single traversal order consistently performs best. Motivated by these findings, we propose TableOrder, a unified framework that preserves local table structures and constructs input-adaptive cell-order representations. Specifically, TableOr
    
[^78]: 相同的权重，不同的词元：静默的库变更如何扭曲多语言评估

    Same Weights, Different Tokens: How Silent Library Changes Distort Multilingual Evaluation

    [https://arxiv.org/abs/2612.44250](https://arxiv.org/abs/2612.44250)

    Hugging Face Transformers 某些版本在加载 Qwen 模型时会静默剥离元音符号等组合标记，导致多语言基准分数严重下降（泰米尔语最高损失 32.9 分），揭示了词元化库的静默变更可在模型权重不变的情况下扭曲多语言评估结果。

    

    多语言基准测试的分数通常被理解为模型本身的属性，但它实际上还依赖于将文本转换为词元 id 的库。Hugging Face Transformers 从 5.6.0 到（但不包括）5.18.0 的版本在加载官方 Qwen3.5 和 Qwen3.8 模型时，会将元音符号和其他组合标记从字母上剥离；这一过程不会引发任何错误，英文的 id 也保持不变。在 5.6.0 版本中关闭一个代码分支，即可在我们测试的每一段文本上恢复正确的 id。我们通过固定权重、文本、提示词和评分代码、仅改变 id 的方式来衡量这一代价。在 Belebele 基准上，Qwen3.5-4B 在 12 个受影响语言中平均损失 18.1 分，泰米尔语损失高达 32.9 分，其排名从七个模型中的第一降至第三。在 XCOPA 基准上，Qwen3.8-27B 相对于 Gemma 4 31B 在泰米尔语上的额外劣势，从使用错误 id 时的 33.8 分缩小到使用正确 id 时的 2.2 分。大部分损害来自普遍的碎片化：在四种语言中，相同数量的随机……

    arXiv:2612.44250v1 Announce Type: new  Abstract: A multilingual benchmark score is read as a property of a model, but it also depends on the library that turns text into token ids. Hugging Face Transformers releases from 5.6.0 up to, but not including, 5.18.0 cut vowel signs and other combining marks from their letters when they load official Qwen3.5 and Qwen3.8 models; no error is raised and English ids do not change. Turning off one code branch in 5.6.0 restores the right ids on every passage we tested. We measure the cost by holding weights, text, prompt and scoring code fixed and changing only the ids. On Belebele, Qwen3.5-4B loses 18.1 points on average over 12 affected languages and 32.9 points in Tamil, and falls from first to third of seven models. On XCOPA, the extra Tamil loss of Qwen3.8-27B relative to Gemma 4 31B shrinks from 33.8 points with the faulty ids to 2.2 with the right ones. Most of the harm is general fragmentation: in four languages, the same number of random cu
    
[^79]: InfiniSense：在长期多模态记忆中交付问题所指定的视觉证据

    InfiniSense: Delivering the Visual Evidence a Question Names in Long-Term Multimodal Memory

    [https://arxiv.org/abs/2612.44183](https://arxiv.org/abs/2612.44183)

    提出InfiniSense长期多模态记忆系统，将存储图像作为可寻址证据，通过预算校准的交付机制以及定位器与缩放器两个子智能体指针，精准交付问题所指定的视觉证据并确保所询问的细节可读。

    

    LLM智能体越来越多地处理截图、照片和文档，因此长期记忆必须承载视觉证据：即几周前仅看过一次的图像，而后续问题恰恰依赖于这些图像。交付正确的证据是瓶颈所在。固定的证据预算可能在到达问题所指的图像之前就被同一会话的近重复帧填满，而且已交付的图像可能因太小而无法读取所询问的细节。我们提出InfiniSense，一个将存储图像视为可寻址证据的长期多模态记忆系统。其交付经过校准：检索键对图像进行索引但不直接交付，每张图像计费1,024个token，十二个图像槽位中有两个保留给经过重排序的会话图像。在证据组装过程中，两个子智能体充当指针：定位器将问题所指的每个条目解析为至多一张存储图像，并追加尚未交付的图像；缩放器框出包含所需信息的区域……（摘要原文在此处截断）

    arXiv:2612.44183v1 Announce Type: new  Abstract: LLM agents increasingly work with screenshots, photos and documents, so long-term memory must carry visual evidence: images seen once, weeks earlier, that a later question depends on. Delivering the right evidence is the bottleneck. A fixed evidence budget can fill with near-duplicate frames of the right session before the image a question names is reached, and a delivered image may be too small for the asked detail to be read. We present InfiniSense, a long-term multimodal memory that treats stored images as addressable evidence. Its delivery is calibrated: retrieval keys index images without being delivered, each image is charged 1,024 tokens, and two of the twelve image slots are reserved for reranked session images. During evidence assembly, two subagents act as pointers: a Locator resolves each item a question names to at most one stored image and appends the ones not yet delivered, and a Zoomer boxes the region that holds the neede
    
[^80]: PsyLib：面向大语言模型的可验证心理学发现形式化库

    PsyLib: A Formalized Library of Verifiable Psychological Findings for Large Language Models

    [https://arxiv.org/abs/2612.44179](https://arxiv.org/abs/2612.44179)

    该论文提出将已发表心理学文献转化为可验证发现的方法并构建了PsyLib库——LLM将研究发现记录为附有原文引文的结构化卡片，经程序全文核对与Lean证明助手验证数字一致性后，从3万篇文章中生成59,019张通过检验的卡片，其效应量提取准确率（73%）已接近人工编码水平（74%）。

    

    大语言模型（LLM）能够流利地谈论心理学，却很少表明究竟是哪项研究支持某个论断、该研究测试了哪些对象、效应有多大。我们提出了一种将已发表文献转化为可验证心理学发现的方法，并据此构建了PsyLib库。LLM将每项发现记录为一张卡片，注明研究对象是谁、他们做了什么、结果如何以及作者的主张，并附上从原文中复制的支持性段落。程序会将段落和数字与全文进行核对，证明助手Lean则检查数字的一致性。基于30,000篇文章，该方法生成了59,019张通过数字检查的卡片。这些检查几乎捕获了所有被篡改的段落和错误复制的数字，但无法发现放在错误位置的真实数字。在AI提取的效应量中，73%与六项已发表的元分析一致，接近其他元分析中人工编码者所报告的74%。借助PsyLib，一个LLM回答了……

    arXiv:2612.44179v1 Announce Type: cross  Abstract: Large language models (LLMs) talk fluently about psychology but seldom show which study supports a claim, whom it tested, or how large the effect was. We contribute a method for turning published articles into verifiable psychological findings, and PsyLib, a library built with it. LLMs record each finding as a card stating who was studied, what they did, what resulted, and what the authors claimed, with supporting passages copied from the article. Programs check passages and numbers against the full text, and the proof assistant Lean checks that the numbers are consistent. From 30,000 articles, the method produced 59,019 cards that passed the number checks. The checks caught nearly all altered passages and miscopied numbers, but not real numbers in the wrong place. Of the effect sizes AI found, 73% agreed with six published meta-analyses, close to the 74% reported for human recoders of other meta-analyses. With PsyLib, an LLM answered 
    
[^81]: 字节并非循环：通过压缩字符模式检测Whisper中的重复

    Bytes Are Not Loops: Detecting Repetition in Whisper by Compressing Character Patterns

    [https://arxiv.org/abs/2612.44174](https://arxiv.org/abs/2612.44174)

    本文提出一种基于字符首次出现顺序编号压缩的重复检测方法来改进Whisper语音识别器的重复判定机制，将解码尝试次数从682降至488，平均字符错误率从30.60%降至27.33%。

    

    语音识别器Whisper通过压缩每个生成的转录文本来检查重复，如果文本压缩后缩小得足够多，Whisper就会丢弃它并重新尝试。即使所有重复都保持不变，交换两个出现频率相同的字母也可能逆转这一判定。我们按照首次出现的顺序为每个不同的字符分配一个编号，然后压缩这些编号，这样两个文本现在会得到相同的评分。我们还检查文本的每一半以捕获短循环。我们在17种语言的朗读语音上测试了这两种检查方法。在两次实验中，我们都阻止了Whisper将之前的单词输入到后续预测中。更改检查方法使解码尝试次数从682减少到488，平均字符错误率从30.60%降至27.33%。六种语言有所改善，八种语言持平，三种语言变差。我们可以通过单次运行预测出所有八种持平的情况：在这些语言中，两种检查方法在每次尝试中都达成一致，包括那些被Whisper丢弃的尝试。

    arXiv:2612.44174v1 Announce Type: new  Abstract: The speech recognizer Whisper checks for repetition by compressing each proposed transcript. If the text shrinks enough, Whisper can discard it and try again. Swapping two equally frequent letters can reverse that decision even when every repetition stays in place. We give each distinct character a number in order of first appearance and compress the numbers. Both texts now give the same score. We also check each half to catch short loops. We tested both checks on read speech in 17 languages. In both runs we kept Whisper from feeding earlier words into later predictions. Changing the check reduced decoding attempts from 682 to 488 and mean character error rate from 30.60% to 27.33%. Six languages improved, eight tied and three worsened. We could predict all eight ties from a single run. In those languages the checks agreed on every attempt, even those Whisper discarded.
    
[^82]: 在关键之处放慢速度：固定时间预算下的逐层选择性 FlashAttention

    Slower Where It Counts: Layer-Selective FlashAttention Under a Fixed Time Budget

    [https://arxiv.org/abs/2612.44163](https://arxiv.org/abs/2612.44163)

    该论文提出在固定时间预算下按层选择注意力后端的策略：仅在网络最后几层（其 softmax 前注意力得分最高）改用 Math 后端，即可改善与 FP32 的梯度对齐，并在 Pythia-410M 上于相同时间内超越两个统一后端方案。

    

    在 bfloat16 训练中，FlashAttention 每秒处理的 token 数多于 PyTorch 的 Math 后端，但 Math 后端的梯度能够更紧密地对齐全精度（FP32）参考。即使 FlashAttention 在固定时间内能取得比 Math 更低的验证损失，它也未必对每一层都是最佳选择。在 Pythia-410M 上，仅最后三层使用 Math 后端，便在相同时间内同时击败了两个全程统一使用单一后端的方案。而在 SmolLM2-360M 上，同样的切换消耗了几乎相同的更新次数，其损失却相对 FlashAttention 反而升高。注意力内部的局部梯度误差并不能很好地预测哪些检查点（checkpoint）会从中受益。在十二个检查点中，softmax 之前绝对注意力得分最高的五个检查点，在相同更新次数下使用 FlashAttention 时损失增加最多。降低 Pythia-410M 最后三层中的这些得分，几乎弥合了两个后端在整体模型梯度与 FP32 对齐方面的差距。我们使用梯度对齐……（原文在此处截断）

    arXiv:2612.44163v1 Announce Type: new  Abstract: In bfloat16 training, FlashAttention processes more tokens per second than PyTorch's Math backend, but Math's gradients can align more closely with a full-precision (FP32) reference. Even when FlashAttention yields lower validation loss than Math in a fixed time, it need not be the best choice for every layer. On Pythia-410M, using Math in just the final three layers beat both uniform backends in the same time. On SmolLM2-360M, the same switch cost nearly as many updates but raised loss relative to FlashAttention. Local gradient errors inside attention were a poor guide to which checkpoints would benefit. Across twelve checkpoints, the five with the highest absolute attention scores before softmax showed the largest loss increases under FlashAttention at equal update counts. Lowering those scores in Pythia-410M's final three layers nearly closed the gap between backends in full-model gradient alignment with FP32. We use gradient alignmen
    
[^83]: SPECTRA：面向长程智能体记忆的轨迹结构化指针证据编译

    SPECTRA: Structured Pointer Evidence Compilation over Trajectories for Long-Horizon Agentic Memory

    [https://arxiv.org/abs/2612.44151](https://arxiv.org/abs/2612.44151)

    SPECTRA提出了一种长程智能体记忆框架，将记忆检索从有损的散文式摘要重构为结构化指针证据编译，通过离线三层结构与状态差异存储和经无泄漏多教师共识对齐的预算条件导航器，在完整性约束前提下在线编译逐字轨迹片段，在多个长程记忆基准上全面超越现有检索式、摘要式、图谱式及摘要控制器式记忆方法。

    

    长程智能体会积累海量的状态-动作轨迹，然而扁平化检索割裂了状态结构与转移因果性，而基于编码的智能体则会带来高延迟；与此同时，通过紧凑控制器将日志改写为散文式文本会引入结构性遗漏与虚假前提驳斥问题。因此，我们提出SPECTRA，一个长程智能体记忆框架，它将记忆检索从有损的散文式摘要重新表述为结构化指针证据编译。SPECTRA将离线的三层结构与状态差异存储与一个预算条件导航器相结合，该导航器通过无泄漏的多教师共识和前缀对齐的步骤偏好优化进行对齐，并在完整性约束的前提门控下在线编译逐字的轨迹片段。在三个长程智能体记忆基准上的实验表明，SPECTRA持续超越检索式、摘要式、图谱式和摘要控制器式记忆……

    arXiv:2612.44151v1 Announce Type: new  Abstract: Long-horizon agents accumulate massive state-action trajectories, yet flat retrieval severs state structure and transition causality while coding agents incur high latency. Meanwhile, rewriting logs into prose via a compact controller introduces structural omission and false premise refutation. We therefore propose SPECTRA, a long-horizon agentic memory framework that reformulates memory retrieval from lossy prose summarization into structured pointer evidence compilation. SPECTRA pairs an offline three-layer structural and state-diff store with a budget-conditioned navigator aligned via leakage-free multi-teacher consensus and prefix-aligned step preference optimization, compiling verbatim trajectory spans online under a completeness-constrained premise gate. Experiments across three long-horizon agentic memory benchmarks demonstrate that SPECTRA consistently surpasses retrieval, abstractive, graph, and summary-controller memories while
    
[^84]: IncluESD：迈向包容性情感支持对话系统

    IncluESD: Towards Inclusive Emotional Support Dialogue Systems

    [https://arxiv.org/abs/2612.44147](https://arxiv.org/abs/2612.44147)

    该论文提出IncluESD框架，通过将文化相关性评估（分为不明显、不清晰、相关三个层次）整合到情感支持对话系统的推理与策略选择中，实现文化上更具包容性和恰当性的情感支持。

    

    情感支持对话系统不仅需要理解个体的情感体验，还需要理解文化因素是否塑造了他们的担忧和支持需求。然而，文化相关性并不总是能从对话中明显看出：忽视相关的文化因素可能导致支持不足，而做出缺乏依据的文化假设则可能导致不恰当的回应。为应对这一挑战，我们提出了一个用于文化校准情感支持的结构化框架，该框架将文化相关性评估整合到对话推理和支持策略选择中。该框架区分了三个层次的文化相关性：不明显、不清晰和相关，引导模型避免缺乏依据的文化归因，在必要时寻求澄清，并将已确立的文化因素纳入后续的支持过程中。我们进一步引入了两种以文化为导向的询问策略，以促进对文化背景的探索。

    arXiv:2612.44147v1 Announce Type: new  Abstract: Emotional support dialogue systems need to understand not only individuals' emotional experiences but also whether cultural factors shape their concerns and support needs. However, cultural relevance is not always evident from dialogue: overlooking relevant cultural factors may lead to inadequate support, while making unsupported cultural assumptions may result in inappropriate responses.To address this challenge, we propose a structured framework for culturally calibrated emotional support, which integrates cultural relevance assessment into dialogue reasoning and support strategy selection. The framework distinguishes three levels of cultural relevance: Not Evident, Unclear, and Relevant, guiding the model to avoid unsupported cultural attribution, seek clarification when necessary, and incorporate established cultural factors into subsequent support. We further introduce two culture-oriented inquiry strategies to facilitate the explor
    
[^85]: 过去的成功可能使语言智能体忽视相关记忆

    Past Success Can Make Language Agents Overlook Relevant Memories

    [https://arxiv.org/abs/2612.44139](https://arxiv.org/abs/2612.44139)

    论文揭示语言智能体在选取相关经验记忆时会被过去的成功标签误导——即使智能体两次都正确拒绝了被改标为成功的不相关请求，它们仍会以约十倍的频率错误丢弃本应保留的相关记忆。

    

    语言智能体利用过去的结果来决定借鉴哪些经验。然而，一个成功标签可能会使智能体忽视唯一相关的记忆，即使它正确地拒绝了带有该标签的记忆。我们在MultiWOZ上研究这种效应，其中智能体看到四个过去的预订请求，必须选出所有满足新旅行者要求的请求。在来自三个系列的四个模型上，成功标签增加了对相关请求的选取。当一个不相关请求的结果从失败重新标记为成功但两次都被拒绝时，Qwen和Llama丢弃未改变的相关请求的频率大约是添加一个的十倍。由于交换两个结果不会改变正确的集合，因此即使没有相关性判断，对未被触及请求的反转也能揭示错误。在另一个独立任务中，智能体只能推荐与其保留的请求相关联的场所。将成功标签从相关请求移至不相关请求会使……

    arXiv:2612.44139v1 Announce Type: new  Abstract: Language agents use past outcomes to decide which experiences to draw on. Yet a success label can make an agent overlook the only relevant memory, even when it correctly rejects the memory carrying that label. We study this effect on MultiWOZ, where agents see four past booking requests and must select every request that meets a new traveler's requirements. Across four models from three families, success labels increase selection of relevant requests. When an irrelevant request is relabeled from failure to success but rejected both times, Qwen and Llama each drop an unchanged relevant request about ten times as often as they add one. Since swapping two outcomes leaves the correct set unchanged, a reversal on an untouched request reveals an error even without relevance judgments. In a separate task, agents can recommend only venues linked to the requests they keep. Moving a success label from a relevant request to an irrelevant one halves
    
[^86]: 基线本身就是问题：语言模型词元级信息度量中退化的空上下文

    The Baseline Is the Question: Degenerate Empty Contexts in Token-Level Information Measures for Language Models

    [https://arxiv.org/abs/2612.44095](https://arxiv.org/abs/2612.44095)

    本文揭示，用序列起始符或文档边界词元充当“空上下文”来估计语言模型无上下文预测的常用捷径，在三个架构家族15个模型中的12个上失效，产生远高于均匀猜测的意外度（最高65.1比特对15.6比特），其失败根源可追溯到训练数据中的填充符等伪影。

    

    许多方法需要知道语言模型在没有上下文的情况下会预测什么。基于逐点互信息的评分规则、校准方法、引导解码以及各种信息度量都依赖这样一项，然而它无法被直接观测，必须加以估计。一种便捷的捷径是只向模型输入序列起始符或文档边界词元，然后读取下一词元的分布。我们用一个最小标准来检验这一捷径：一个本应不携带任何信息的分布，不应给文本赋予高于均匀猜测的意外度。该捷径在来自三种架构家族的15个已发布模型中的12个未能通过这项测试。在最坏的情况下，它给出每词元65.1比特，而均匀猜测仅为15.6比特，尽管同一模型在拥有上下文时能很好地预测该文本。我们将TinyLlama中的失败追溯到训练数据中的填充符，而在大多数其他模型中，即使是跟随真实文本之后的边界词元……

    arXiv:2612.44095v1 Announce Type: new  Abstract: Many methods need to know what a language model predicts when given no context. Scoring rules based on pointwise mutual information, calibration methods, guided decoding and information measures all rely on such a term, yet it cannot be observed and must be estimated. A convenient shortcut feeds the model only its beginning-of-sequence or document-boundary token and reads off the next-token distribution. We test this shortcut with a minimal criterion. A distribution meant to carry no information should not assign a text higher surprisal than a uniform guess. The shortcut fails this test in 12 of 15 released models from three architecture families. In the worst case it gives 65.1 bits per token, against 15.6 for the uniform guess, even though the same model predicts the text well once it has context. We trace the failure in TinyLlama to padding in the training data, whereas in most other models even a boundary token that follows real text
    
[^87]: 多模态相似度模型的协同概念擦除

    Coordinated Concept Erasure for Multimodal Similarity Models

    [https://arxiv.org/abs/2612.44042](https://arxiv.org/abs/2612.44042)

    该论文提出在多模态相似度模型中联合擦除图像与文本嵌入里的不需要属性关联，通过刻画零协方差约束下可实现的得分矩阵实现基于得分的凸优化，从而在擦除概念的同时更好地保持检索相似度性能。

    

    从图像和文本嵌入中移除与不需要属性的关联可能会改变用于检索的相似度。分别最小化每个嵌入的变化并不一定能保持它们之间的相似性。因此，我们在要求各模态中与属性标签零协方差的约束下，联合选择这些编辑操作。对于双线性相似度（如点积），我们刻画了在这些约束下可实现的得分矩阵，使得基于得分的凸优化目标能够在常见的点积模型中直接优化。我们证明了分别进行的最小变化擦除可在独立样本对上最小化平方得分变化，推导出在何种情况下模态间的依赖性允许在匹配样本对上获得改进，并给出了跨多个模态使用共享编辑达到分别得分最优的条件。在COCO图像-文本数据集的余弦检索任务中，我们联合擦除了与十二组物体类别相关的关联，并测量了召回率……

    arXiv:2612.44042v1 Announce Type: cross  Abstract: Removing correlations with an unwanted attribute from image and text embeddings can alter the similarities used for retrieval. Minimizing changes to each embedding separately need not preserve their similarity. We therefore choose the edits jointly while requiring zero covariance with the attribute labels in each modality. For bilinear similarities such as dot products, we characterize the score matrices attainable under these constraints, allowing convex score-based objectives to be optimized directly in common dot-product models. We show that separate minimum-change erasure minimizes squared score change on independent pairs, derive when dependence permits improvement on matched pairs, and give conditions for attaining the separate score optima with shared edits across several modalities. In cosine retrieval on the COCO image-text dataset, we jointly erase associations with twelve groups of object categories. We measure recall at ran
    
[^88]: 开放权重聊天模型的进化式红队测试：评判者、查询预算、提示格式与重复采样的影响

    Evolutionary Red Teaming of Open-Weight Chat Models: Effects of the Judge, Query Budget, Prompt Format and Repeated Sampling

    [https://arxiv.org/abs/2612.44038](https://arxiv.org/abs/2612.44038)

    该研究系统性地检验了自动越狱攻击评估结果对实验设置的敏感性，发现进化攻击相对静态提示的优势在多种评判者下均可复现，但其绝对成功率（22.5%–59.0%）及与简单重复采样基线的比较结果会因评判者、查询预算和提示格式的不同而大幅波动。

    

    摘要：自动越狱攻击所报告的成功取决于一些很少被固定下来的选择：评判者、查询预算、提示格式以及采样次数。我们早期对四个开放权重7B聊天模型的研究发现，黑盒进化攻击可以与白盒GCG攻击的简化步数变体相匹敌（两者成功率均为47.0%，而静态提示为33.5%）。我们检验了这一结论在多大程度上成立。原始表格在其随机种子下完全复现，且在另外两个种子下两种攻击均优于静态提示。三个未参与搜索过程的评判者证实了进化攻击相对静态提示的增益（10.0至13.5个百分点），但其成功率因评判者的不同而在22.5%至59.0%之间变化。在原始标准下，对静态提示进行三次重采样即可匹配多达61次查询的完整搜索，但在留出的评判者下则不然。对1,800个最终提示各重新查询十次后……（摘要至此截断）

    arXiv:2612.44038v1 Announce Type: cross  Abstract: The reported success of automated jailbreak attacks depends on choices that are rarely held fixed: the judge, the query budget, the prompt format, and the number of samples drawn. Our earlier study of four open-weight 7B chat models found that a black-box evolutionary attack matched a reduced-step variant of the white-box GCG attack (47.0% success each, against 33.5% for static prompts). We test how far that conclusion holds. The original table reproduces exactly at its seed, and both attacks beat static prompting at two further seeds. Three judges that took no part in the search confirm the evolutionary attack's gain over static prompting (10.0 to 13.5 points), but its success rate ranges from 22.5% to 59.0% depending on the judge. Resampling the static prompt three times matches the full search of up to 61 queries under the original criterion, though not under the held-out judges. Re-querying 1,800 final prompts ten times each leaves
    
[^89]: 可执行多项选择题：为LLM智能体挖掘与评估计算类问题

    Executable MCQ: Mining and Evaluating Computational Questions for LLM Agents

    [https://arxiv.org/abs/2612.44029](https://arxiv.org/abs/2612.44029)

    提出Executable MCQ框架，利用同一程序生成参考答案和可追溯错误来源的干扰选项，实验表明科学软件工具访问可将LLM智能体的选择题准确率提升约70个百分点，且智能体能高度复现计算答案。

    

    使用科学软件能在多大程度上提升智能体的回答质量？智能体仅凭选项本身又能推断出多少信息？我们提出了Executable MCQ框架，该框架使用同一个程序来计算参考答案并生成备选选项。通过执行修改后的程序，我们可以将错误选项追溯到特定的实现决策，例如切换网格对角线。在需要时，我们还会用模型撰写的备选选项来补充这些数值。我们在FEniCSx、QuantLib和Backtrader共376个问题上对智能体进行了评估。在第一梯队的FEniCSx和QuantLib问题上，对于两个未参与问题选择的模型，工具访问使四选一准确率提升了69.9至74.3个百分点。在给定原始题目和工具的情况下，另一个模型家族独立复现了345个经过验证的FEniCSx和QuantLib答案中的340个。在Backtrader上，它在无工具的情况下于四次尝试内精确恢复了44个重新测试答案中的43个。

    arXiv:2612.44029v1 Announce Type: new  Abstract: How much does access to scientific software improve an agent's answers, and how much can the agent infer from the options alone? We introduce Executable MCQ, a framework that uses the same program to compute a reference answer and generate alternatives. By executing a modified program, we can trace a wrong option to a specific implementation decision, such as switching a mesh diagonal. We supplement these values with model-written alternatives when needed. We evaluate agents on 376 questions across FEniCSx, QuantLib, and Backtrader. On first-tier FEniCSx and QuantLib questions, tool access raised four-choice accuracy by 69.9-74.3 percentage points for two models uninvolved in question selection. Given the original statements and tools, a second model family independently reproduced 340 of 345 checked FEniCSx and QuantLib answers. On Backtrader, it recovered 43 of 44 re-tested answers exactly within four attempts without tools, leading us
    
[^90]: 科学智能指数：衡量AI智能体如何发现、测试和改进科学程序

    Science Intelligence Index: Measuring How AI Agents Discover, Test, and Improve Scientific Programs

    [https://arxiv.org/abs/2612.44011](https://arxiv.org/abs/2612.44011)

    该论文提出科学智能指数（SII），在39个领域的124项任务上评估十个AI智能体自主发现规律并将其转化为可用于未见数据的程序的能力，发现顶尖与落后智能体在采纳无提示想法上的差距高达48个百分点，且部分领先优势源于数据生成方式的可利用模式。

    

    语言模型智能体能否通过自己的实验发现规律，并将其转化为能在未见数据上运行的程序，而无需运行过程中的人工指导？科学智能指数（SII）在39个领域的124项科学和工程任务上比较了十个智能体。智能体可以在练习数据上测试程序长达四小时。研究者在密封数据上独立评分了25,886个中间版本和1,240份最终提交。在通过对比运行所识别出的360个想法中，当任务对某个想法没有任何提示时，排名前三与后三的智能体在采纳率上的差距最大（达48个百分点）。即使在智能体尝试过的想法中，前三名完整实现了80%，而后三名仅实现46%。部分有用的模式实际上反映了数据的生成方式。移除17个被标记为此类模式的任务后，GPT 6.3 Astra领先Claude Opus 5.6的20分优势缩小至几乎持平。这些结果揭示了实验设计的……（摘要截断）

    arXiv:2612.44011v1 Announce Type: cross  Abstract: Can language model agents discover patterns through their own experiments and turn them into programs that work on unseen data, without human guidance during a run? The Science Intelligence Index (SII) compares ten agents on 124 scientific and engineering tasks across 39 fields. Agents can test programs on practice data for up to four hours. We independently scored 25,886 intermediate versions and 1,240 final submissions on sealed data. Across 360 ideas identified by comparing runs, the largest gap in adoption between the top and bottom three agents arose when the task gave no hint of the idea (48 percentage points). Even among ideas the agents tried, the top three implemented 80% in full and the bottom three 46%. Some useful patterns reflected how the data were made. Removing 17 tasks flagged for such patterns reduced the 20-point lead of GPT 6.3 Astra over Claude Opus 5.6 to a near tie. These results show how the design of an experim
    
[^91]: 记忆自博弈：仅从原始对话中学习的自进化记忆智能体

    Memory Self-Play: Self-Evolving Memory Agents That Learn from Raw Conversations Alone

    [https://arxiv.org/abs/2612.43997](https://arxiv.org/abs/2612.43997)

    该论文提出MemSP方法，让单个语言模型在写手、提问者、解答者三个角色间进行自博弈强化学习，仅凭原始多会话对话即可训练出自进化的记忆智能体，无需依赖昂贵的人工标注或教师模型生成的问答数据。

    

    记忆正在成为LLM智能体的核心能力：它使LLM智能体能够跨多次会话（可能跨越数天、数月或数年）记录并回忆过去的事件和对话细节。如何训练模型良好地管理此类记忆仍是一个核心挑战。现有方法依赖下游问答（QA）对进行训练，而这些问答对通常由人工标注或由更强的教师模型生成，难以规模化扩展。我们提出了记忆自博弈（MemSP），该方法仅从原始多会话对话中训练一个自进化的记忆智能体。为了从原始对话中学习，一个语言模型扮演三个角色：写手负责管理具有token预算限制的记忆，提问者阅读对话并针对对话内容提出问题，解答者仅使用写手所整理的记忆来回答这些问题。三个角色通过强化学习进行联合训练，并根据它们对彼此产生的影响获得奖励。

    arXiv:2612.43997v1 Announce Type: cross  Abstract: Memory is becoming a core capability of LLM agents: it enables LLM agents to record and recall past events and conversation details across many sessions that may span days, months, or years. Training models to manage such memory well remains a central challenge. Existing methods train with downstream question-answer (QA) pairs, which are typically annotated by humans or generated by a stronger teacher model, making them costly to scale. We introduce Memory Self-Play (MemSP), which instead trains a self-evolving memory agent from raw multi-session conversations alone. To learn from raw conversations, one language model plays three roles: the writer manages a token-budgeted memory, the proposer reads the conversation and poses questions about it, and the solver answers these questions using only the memory curated by the writer. The three roles are trained jointly with reinforcement learning and rewarded by their effect on one another, s
    
[^92]: 在Field Matters 2027共享任务中结合直觉与检索的智能体式行间标注

    Agentic Glossing with Intuition and Lookup at the Field Matters 2027 Shared Task

    [https://arxiv.org/abs/2612.43975](https://arxiv.org/abs/2612.43975)

    该论文构建了一个开源权重的LLM智能体，通过工具调用同时利用语料库检索（查阅）和微调seq2seq注释模型（直觉）来生成行间注释，在Field Matters 2027共享任务主赛道上获得十二支队伍中的第三名，并发现检索主要提升词干注释质量、微调模型主要提升语法标签质量。

    

    为了生成行间注释文本（语言文档学中的标准格式），语言学家通常会同时利用对该语言的直觉以及在现有文献中的查阅。然而，自动注释模型大多只依赖这两种信息来源之一。针对Field Matters 2027共享任务，我们构建了一个开源权重的LLM智能体，通过工具调用同时利用这两种信息：它使用字符串匹配和习得的检索方法搜索训练语料库（查阅），并调用一个微调的序列到序列注释模型（直觉）。在主赛道上，它达到了0.201的测试语素错误率，在十二支队伍中排名第三，并且在全部五种语言上的错误均少于单独使用序列到序列注释模型。对于其他赛道（其语言大多缺乏训练数据），我们采用了单提示的RAG（检索增强生成）系统。我们的分析表明，语料库搜索主要改善词干注释，而微调的序列到序列模型则改善语法标签。

    arXiv:2612.43975v1 Announce Type: new  Abstract: To produce interlinear glossed text, a standard format in language documentation, linguists typically use both intuition for the language and lookups in existing documentation. Automatic glossing models, however, mostly rely on only one of these two sources of information. For the Field Matters 2027 shared task, we built an open-weight LLM agent that does both through tool use: it searches the training corpus with string matching and learned retrieval (lookup), and calls a fine-tuned sequence-to-sequence glosser (intuition). On the main track it reaches a test morpheme error rate of .201, third of twelve teams, and makes fewer errors than the sequence-to-sequence glosser alone on all five languages. For the other tracks, whose languages mostly lack training data, we use a single-prompt RAG system. Our analysis shows that corpus search mainly improves stem glosses while the fine-tuned sequence-to-sequence model improves grammatical labels
    
[^93]: AEGIS：律师向云端语言模型发送提示时客户信息的设备端可逆脱敏系统

    AEGIS: On-Device, Reversible Redaction of Client Information in Lawyers' Prompts to Cloud Language Models

    [https://arxiv.org/abs/2612.43974](https://arxiv.org/abs/2612.43974)

    AEGIS是一个在律师本地设备上运行的隐私保护系统，通过删除提示中的客户身份信息并以占位符替代、再在回复中自动恢复的方式，实现了向云端语言模型发送请求时的可逆脱敏，在模板化提示上达到99.96%的标识符删除率，远超现有工具Presidio的68.7%。

    

    当律师将客户事务发送给云端语言模型时，会向第三方泄露客户的身份信息。我们提出了AEGIS，这是一个在律师自己的计算机上运行的应用程序，它会从提示中删除可识别客户身份的细节，用占位符代替发送，并在答案中恢复这些细节。该系统将BERT命名实体模型与49个模式检测器相结合，采用过滤器保持公开法律引用的可读性，使用带有共指消解功能的会话级占位符表，并设置三个级别来控制模型可以看到的地点或金额信息的多少。在包含2,586个植入直接标识符的400个模板化提示上，AEGIS删除了99.96%的标识符，同时保持了全部494个法律引用的可读性；而Presidio在默认配置下仅删除了68.7%，并只保持了65.0%的法律引用可读。在一个由语言模型仅凭书面指令编写的180个提示的留出测试集上，AEGIS删除了1,117个直接标识符中的89.0%（Presidio仅为59.0%）。其遗漏主要集中于识别性数字。

    arXiv:2612.43974v1 Announce Type: new  Abstract: A lawyer who sends a client matter to a cloud language model discloses the client's identity to a third party. We describe AEGIS, an application that removes identifying details from a prompt on the lawyer's own computer, sends placeholders in their place, and restores the details in the answer. It combines a BERT named-entity model with 49 pattern detectors, a filter that keeps public legal references readable, a per-conversation placeholder table with coreference, and three levels that grade how much of a place or an amount the model may see. On 400 templated prompts with 2,586 planted direct identifiers, AEGIS removed 99.96% and kept all 494 legal references readable; Presidio in its default configuration removed 68.7% and kept 65.0%. On a held-out set of 180 prompts that a language model wrote from written instructions alone, AEGIS removed 89.0% of 1,117 direct identifiers (Presidio: 59.0%). Its misses were mainly identifying numbers
    
[^94]: CommunityMix：通过元数据社区检测实现预训练数据混合

    CommunityMix: Pretraining Data Mixture through Metadata Community Detection

    [https://arxiv.org/abs/2612.43960](https://arxiv.org/abs/2612.43960)

    CommunityMix利用元数据网络上的社区检测（嵌套随机块模型）来划分预训练语料库并优化数据混合比例，在DataComp-LM CORE上超越未混合分布和基于分类器的方法，还能细粒度分析语料库中哪些区域驱动下游行为。

    

    预训练数据混合方法依赖于“域”（即预训练数据的子集），其比例权重有待优化。诱导这些域的方法包括将每个组成语料库直接作为一个域，或使用分类器依据外部分类体系来划分域，但这两种方式都无法适应语料库自身的结构。我们提出了CommunityMix，一种基于元数据对预训练语料库进行划分的数据混合方法。我们发现常见的预训练语料库是沿着文本同配的元数据网络组织起来的，可以通过嵌套随机块模型从中产生有意义的域。基于Reddit的隶属网络和C4的网络图所诱导的域来优化数据混合，在DataComp-LM CORE上优于未混合的原始分布和基于分类器的方法，同时还支持对每个语料库中哪些区域驱动下游行为进行细粒度的分析。

    arXiv:2612.43960v1 Announce Type: new  Abstract: Pretraining data mixture methods rely on domains, subsets of the pretraining data whose proportion weights are to be optimized. Methods to induce these domains range from using each constituent corpus as a domain to imposing them from an external taxonomy using a classifier, yet neither of these adapts to the structure of the corpora themselves. We propose CommunityMix, a mixture method that partitions pretraining corpora based on their metadata. We find that common pretraining corpora are organized along text-assortative metadata networks, which can produce meaningful domains through the nested stochastic block model. Optimizing on domains from Reddit's affiliation network and C4's webgraph outperforms both their unmixed distributions and classifier-based methods on DataComp-LM CORE, while also enabling fine-grained analysis of which regions of each corpus drive downstream behaviors.
    
[^95]: YuLan-Hybrid：一种采用线性与稀疏混合注意力的混合专家语言模型

    YuLan-Hybrid: A MoE Language Model with Hybrid Linear and Sparse Attention

    [https://arxiv.org/abs/2612.43935](https://arxiv.org/abs/2612.43935)

    该研究提出YuLan-Hybrid，一个在受限计算资源下，通过线性注意力转换、MoE升级和稀疏注意力转换三个阶段，将已有的稠密模型渐进式改造而成的34B参数混合专家语言模型，其混合线性与稀疏注意力机制可支持最长512K token的长上下文高效建模。

    

    预训练大型语言模型（LLM）的计算成本仍然高昂，这为缺乏大规模计算基础设施资源的研究团队设置了重大障碍。在本报告中，我们提出了YuLan-Hybrid，这是一个在受限计算资源条件下开发的具有340亿参数的混合专家语言模型，每个token仅激活20亿参数。YuLan-Hybrid集成了线性注意力与稀疏注意力机制，以提升长上下文建模的计算效率，并支持最长512K token的上下文长度。为降低计算成本，我们通过三个主要阶段——线性注意力转换、MoE升级（upcycling）以及稀疏注意力转换——将我们之前开发的24.2亿参数稠密模型YuLan-Mini逐步转换为目标混合架构，总计涉及约1万亿额外训练token。在整个过程中，尽管计算资源严重受限……

    arXiv:2612.43935v1 Announce Type: new  Abstract: Pre-training large language models (LLMs) remains computationally demanding, posing significant barriers to research groups with limited access to large-scale computing infrastructure. In this report, we present YuLan-Hybrid, a 34B-parameter Mixture-of-Experts (MoE) language model with 2B activated parameters per token, developed under constrained computational resources. YuLan-Hybrid integrates linear and sparse attention mechanisms to improve the computational efficiency of long-context modeling and supports context lengths of up to 512K tokens. To reduce computational costs, we progressively transform our previously developed 2.42B-parameter dense model, YuLan-Mini, into the target hybrid architecture through three major stages: linear attention conversion, MoE upcycling, and sparse attention conversion, involving approximately 1T additional training tokens in total. Throughout this process, despite severe computational constraints, w
    
[^96]: 长程到底有多长？从“长程”标签看LLM智能体的任务长度

    How Long Is Long-Horizon? What the Label Tells Us About Task Length for LLM Agents

    [https://arxiv.org/abs/2612.43913](https://arxiv.org/abs/2612.43913)

    该论文首次系统审计了1,295篇arXiv论文全文，量化了“长程”标签在LLM智能体研究中的含义分歧，发现其典型任务长度中位数约为30步（中间90%范围从4.5到701步），并论证该标签目前只能支持关于任务长度的排序性推断。

    

    “长程”是LLM智能体（基于大语言模型构建的AI智能体）研究中的一个常见标签。在2026年下半年，arXiv上标题含"agent"的此类系统论文中有10.3%在标题或摘要中使用了该标签。然而关于长程智能体的论文对其含义并无共识。作为效度问题，该标签究竟能支持哪些关于任务长度的推断？这项针对智能体评估的审计对1,295篇论文的全文进行了编码：包括2025年和2026年标题中带有该标签的全部915篇经筛选的计算机科学论文，以及三个对照组，其中包括标题或摘要中不含该标签的AI智能体论文。每条记录的任务长度都与一段可供程序验证的原文段落相对应。任务所需的步骤数与系统实际执行的步骤数被分开统计。在标题论文中，660篇评估了多步任务执行，369篇允许统计典型步骤数，其中位数为30，中间90%的范围从4.5到701。该标签支持一种排序性推断。

    arXiv:2612.43913v1 Announce Type: cross  Abstract: "Long-horizon" is a common label in research on LLM agents, AI agents built on large language models. In the second half of 2026, 10.3% of arXiv papers on such systems with "agent" in the title use it in the title or abstract. Papers on long-horizon agents do not agree on what it means. As a question of validity, which inferences about task length does the label support? This audit of agent evaluation codes the full texts of 1,295 papers: all 915 screened computer-science papers of 2025 and 2026 with the label in the title, and three comparison groups, among them papers on AI agents without it in title or abstract. Each recorded length is tied to a verbatim passage that a program checks. Steps a task requires and steps a system took are counted apart. Of the title papers, 660 evaluate multi-step task execution, and 369 allow a typical count of steps, with a median of 30 and a middle 90% from 4.5 to 701. The label supports a ranking. Am
    
[^97]: HyperCLOVA X Omni：面向真实世界服务的有益且可靠智能体编排

    HyperCLOVA X Omni: Orchestrating Helpful and Reliable Agents for Real-World Services

    [https://arxiv.org/abs/2612.43893](https://arxiv.org/abs/2612.43893)

    HyperCLOVA X Omni 是一个实用、低成本且可控的多模态智能体模型，仅凭截图即可在 24 个真实运行的韩国网站上完成 88.3% 的任务，成本仅为最佳商业模型的约二十分之一，并在多数韩文视觉语言、文本和工具使用基准上领先同类开源模型。

    

    我们提出 HyperCLOVA X Omni，这是一个为在真实服务中充当智能体而构建的多模态模型。它接收文本、图像、视频和音频作为输入，并以文本和工具调用进行响应，其设计目标是实用、经济且可控。在 K-OnlineWebArena（我们在 24 个真实运行的韩国网站上建立的包含 692 个任务的内部基准测试）上，它仅凭截图即可完成 88.3% 的任务，与我们对比的最佳商业 API 模型相差不到 3.9 个百分点。得益于其混合专家语言模型架构以及使用屏幕画面而非页面文本的做法，在 GPU 租用价格下，它完成单个任务的成本仅为 0.46 美分，是六个对比模型中最低的，约为最佳模型成本的二十分之一。在与同级别的开源模型对比中，它在八个韩文视觉语言基准中的七个、四个韩文文本基准中的三个以及十个工具使用基准中的六个上取得最高分。在他人共享的服务上运行的智能体还必须遵守其运营者设定的界限。我们的配套基准测试表明，策略在……（原文摘要在此处截断）

    arXiv:2612.43893v1 Announce Type: cross  Abstract: We present HyperCLOVA X Omni, a multimodal model built to work as an agent on real services. It takes text, images, video, and audio and responds with text and tool calls, and it is designed to be useful, affordable, and controllable. On K-OnlineWebArena, our internal benchmark of 692 tasks on 24 live Korean websites, it completes 88.3% from screenshots alone, within 3.9 points of the best commercial API model we compare. Its mixture-of-experts language model and its use of the screen instead of the page text keep one task at 0.46 US cents at the GPU rental price, the lowest of six models and about one twentieth of the best model's cost. Against open models of a similar class, it scores highest on seven of eight Korean vision-language, three of four Korean text, and six of ten tool-use benchmarks. An agent on services that other people share must also keep to the line its operator sets. Our companion benchmark shows that a policy in th
    
[^98]: 用实测错误率审计RAG与智能体记忆评估

    Auditing RAG and Agent-Memory Evaluations with Measured Error Rates

    [https://arxiv.org/abs/2612.43880](https://arxiv.org/abs/2612.43880)

    本文提出开源审计工具ProvGauge，通过无文档准确率测量、评判器审计和同等token预算对比三个诊断模块来检测RAG与智能体记忆评估中的误导性问题，并在已知答案的案例上实测了各诊断的错误率。

    

    当检索增强生成（RAG）或智能体记忆系统的评估问题无需检索即可回答、其评判器或答案密钥评分出错，或对比实验给竞争系统分配了不同的token预算时，所报告的准确率可能会产生误导。ProvGauge是一个开源审计工具，可在团队自身的问题、语料库和日志上对上述每种情况进行检测：Regime在无文档情况下测量准确率，Grader Audit比较一组评判器并检查答案密钥，Lift在相同token预算下将系统与朴素检索进行对比。我们在已知答案的案例上测量了每个诊断工具的错误率。对于-10到+15分的植入差异，当Lift宣布某个系统更准确时，它识别的都是正确的那个系统；在200个问题的设置下，它在97%至100%的重复实验中检测到10分的性能提升，且仅在0.5%的情况下错误地判定为等效。答案密钥审计器标记了全部30个含植入错误的答案密钥，但其标记中有一半或更多……

    arXiv:2612.43880v1 Announce Type: new  Abstract: The accuracy reported for a retrieval-augmented generation or agent-memory system can mislead when its questions are answerable without retrieval, when its judge or answer key grades incorrectly, or when the comparison gives competing systems different token budgets. ProvGauge is an open-source audit that tests for each of these on a team's own questions, corpus, and logs: Regime measures accuracy without documents, Grader Audit compares a panel of judges and checks the answer key, and Lift compares the system with flat retrieval at equal tokens. We measured each diagnostic's error rates on cases with known answers. For planted differences from -10 to +15 points, when Lift declared one system more accurate, it was the correct one; with 200 questions it detected a 10-point gain in 97% to 100% of replicates, and falsely found equivalence in 0.5%. The answer-key auditor flagged all 30 keys with planted errors, but half or more of its flags 
    
[^99]: 只记录不核实：同事的答案可能终结LLM智能体对证据的搜索

    Noted, Not Checked: A Colleague's Answer Can End an LLM Agent's Search for Evidence

    [https://arxiv.org/abs/2612.43858](https://arxiv.org/abs/2612.43858)

    同事的一句错误答案会大幅削弱LLM智能体主动获取并核实证据的意愿（核查率从97%骤降至27%），而跳过证据核查的运行几乎总会重复该错误。

    

    当同事已经写下答案时，LLM智能体是否还会去查看证据——如果证据在别人那里，需要经过请求和等待才能获得？与以往关于谄媚行为和知识冲突的研究不同（那些工作中证据已在提示词中），我们测量的是智能体是否会根本不去获取证据。当团队政策允许引用存档结果时，同事的一条错误记录会使科学数据分析中的核查率从97%降至27%（覆盖七个模型）；即使没有这项许可，仅凭这条记录也能将核查率降至51%。跳过数据的运行几乎总是重复该错误，而使用数据的运行则很少如此（603次中仅15次）。终结搜索的主要是记录所报告的结果本身，而非其周围的消息内容。跨模型汇总来看，该效应在其他四个分析领域同样成立。更高的推理努力能缓解但不能解决该问题：核查行为在某些模型中恢复，而在其他模型中则没有。

    arXiv:2612.43858v1 Announce Type: new  Abstract: When a colleague has already written down the answer, does an LLM agent still look at the evidence, if that sits with someone else, behind a request and a wait? Unlike work on sycophancy and knowledge conflict, where the evidence is already in the prompt, we measure whether the agent fetches it at all. When the team's policy allows archived results to be quoted, a colleague's false note cuts checking from 97% to 27% of runs in scientific data analysis, across seven models; without this permission, the note alone still cuts it to 51%. Runs that skip the data almost always repeat the error, while runs that use them rarely do (15 of 603). What ends the search is mostly the result that the note reports, not the message around it. Pooled over the models, the effect also holds in four further analysis domains. Higher reasoning effort eases the problem but does not solve it: checking returns in some models and not in others. When risks and cost
    
[^100]: 面向持续自然语言处理的离散键值瓶颈扩展

    Extending the Discrete Key-Value Bottleneck for Continual NLP

    [https://arxiv.org/abs/2612.43853](https://arxiv.org/abs/2612.43853)

    本文从距离加权top-k键检索、跨任务键使用统计与稀有键更新策略、以及将回归任务转化为分箱分类三个维度扩展了离散键值瓶颈（DKVB），以适配NLP的多任务和持续学习场景。

    

    离散键值瓶颈（DKVB）用一组可学习的离散键值对取代连续的编码器表示，实现高效的压缩和可解释的类记忆行为。它在自然语言处理（NLP）的单任务分类基准上已展现出有前景的性能，但其若干方面仍有待探索。我们在与多任务和持续学习设置相关的三个维度上扩展了用于NLP的DKVB：首先，我们将现有的top-1键检索机制推广为距离加权的top-k键检索；其次，我们研究跨任务的键使用统计，并检验更新极少使用/从未使用键的简单策略；第三，我们通过将回归式任务转换为基于区间的分箱分类问题，分析DKVB如何处理这类任务。我们的top-k分析表明，选择多个键可以适度改进领域增量学习（DIL），而其在类增量……

    arXiv:2612.43853v1 Announce Type: new  Abstract: The Discrete Key-Value Bottleneck (DKVB) replaces continuous encoder representations with a set of learnable discrete key-value pairs, enabling efficient compression and interpretable memory-like behavior. It has shown promising performance in single-task classification benchmarks in NLP, but several of its aspects remain unexplored. We extend the DKVB for NLP along three dimensions relevant for multi-task and continual learning settings: First, we generalize the existing top-$1$ key retrieval mechanism to a distance-weighted top-$k$ key retrieval. Second, we study key usage statistics across tasks and examine simple strategies for updating rarely/never used keys. Third, we analyze how DKVB handles regression-style tasks by casting them into a binned classification problem with intervals. Our top-$k$ analysis shows that selecting multiple keys can moderately improve domain-incremental learning (DIL), whereas its effect in class-increment
    
[^101]: 使用逻辑神经网络进行OWL一致性检验

    OWL Consistency Checking with Logical Neural Networks

    [https://arxiv.org/abs/2612.43827](https://arxiv.org/abs/2612.43827)

    本文将逻辑神经网络（LNN）及神经符号方法应用于OWL本体一致性验证，实验证明LNN在验证效率上显著优于SVM、逻辑回归和语言模型等已有基线方法。

    

    网络本体语言（OWL）是一种语义网语言，可作为语义推理的框架。使用OWL时的挑战之一是本体一致性验证。在本文中，我们结合逻辑神经网络（LNN）及其他选定的神经符号方法对本体一致性验证进行综述，分析这些方法是否适合一致性验证。神经符号方法将传统神经网络的优势与逻辑推理能力相结合，利用一个既支持从数据中学习又支持符号逻辑的框架。我们使用GLaMoR中引入的NCBO BioPortal数据集和流程进行实验。此外，我们按照GLaMoR流程修改了一个合成数据集，即LUBM。结果表明，在本体一致性验证方面，LNN比已有的基线方法（SVM、逻辑回归、语言模型）高效得多。

    arXiv:2612.43827v1 Announce Type: cross  Abstract: The Web Ontology Language (OWL) is a Semantic Web language that serves as a framework for Semantic Reasoning. One of the challenges when working with OWL is ontology consistency verification. In this paper, we review ontology consistency verification in conjunction with Logical Neural Networks (LNNs) and other selected neuro-symbolic approaches to analyse whether they are suited to consistency verification. Neuro-symbolic approaches combine the strengths of traditional neural networks with logical reasoning capabilities. They utilise a framework that allows for both learning from data and symbolic logic. We experiment with the NCBO BioPortal dataset and pipeline introduced in GLaMoR. In addition, we modify a synthetic dataset, namely LUBM, following the GLaMoR pipeline. The results show that LNNs are much more efficient than established baselines (SVM, Logistic Regression, Language Models) for ontology consistency verification. On the 
    
[^102]: 西瓜游戏：循环Transformer能否组合各自分离学习的内容？

    The Watermelon Game: Can Looped Transformers Compose What They Learn Apart?

    [https://arxiv.org/abs/2612.43807](https://arxiv.org/abs/2612.43807)

    该论文发现从同一检查点独立微调的特化循环Transformer模型尽管存在表征漂移仍保留共享的潜在通信接口，能以约一半的推理计算量逼近全深度集成的准确率，并揭示了上下文知识与参数化知识在模型间知识传递中的功能性差异。

    

    潜在通信使语言模型能够通过交换内部表示来协同推理。"Thinking is Talking"（TiT）研究表明，具有相同权重的循环Transformer实例可以在循环边界处交换隐藏状态，而无需额外的训练或对齐。那么当模型独立习得不同技能之后，它们还能共享计算吗？我们研究了独立特化模型的认知可组合性。从同一检查点分别微调得到的专家模型，尽管经历了显著的表征漂移，仍然保留了共享的通信接口。在四个基准测试中，它们以大约一半的估计推理FLOPs达到了接近全深度集成模型的准确率。我们还揭示了上下文知识与参数化知识之间的功能性区别：接收方可以利用发送方上下文中提供的事实，却无法利用从发送方权重中检索到的同一事实，即使发送方自己能够将其解码出来。

    arXiv:2612.43807v1 Announce Type: cross  Abstract: Latent communication enables language models to reason together by exchanging internal representations. Thinking is Talking (TiT) showed that instances of a looped Transformer with identical weights can exchange hidden states at recurrent boundaries without additional training or alignment. Can models still share computation as they independently acquire different skills? We study the cognitive composability of independently specialized models. Specialists fine-tuned separately from a common checkpoint retain a shared communication interface despite substantial representational drift. Across four benchmarks, they approach full-depth ensemble accuracy at roughly half the estimated inference FLOPs. We also uncover a functional distinction between contextual and parametric knowledge. A receiver can use a fact supplied in the sender's context yet fail to use the same fact retrieved from the sender's weights, even when the sender decodes it
    
[^103]: 通过全局到局部优势重分配实现细粒度信用分配以强化多维文本摘要

    Reinforcing Multi-Dimensional Summarization via Global-to-Local Advantage Redistribution for Fine-Grained Credit Assignment

    [https://arxiv.org/abs/2612.43805](https://arxiv.org/abs/2612.43805)

    提出SumPO方法，通过全局到局部的优势重分配实现细粒度信用分配，无需训练辅助评论家模型或过程奖励模型，即可优化摘要的完整性、简洁性和忠实性。

    

    文本摘要旨在将源输入浓缩为简短的摘要，其质量本质上是多维的。尽管现代大语言模型能够生成流畅且连贯的摘要，但仍难以同时满足完整性、简洁性和忠实性的要求。强化学习提供了一种优化多维摘要的途径，即将这些质量维度的反馈转化为奖励信号。然而，现有方法（如GRPO）通常仅在摘要整体层面使用这种反馈，而无法区分摘要中不同部分的贡献。一些工作通过细粒度信用分配来缓解这一局限，但需要训练辅助的评论家模型或过程奖励模型。在本研究中，我们提出了SumPO，一种面向多维摘要的全局到局部策略优化方法。SumPO使用双向事实核查框架来构建……

    arXiv:2612.43805v1 Announce Type: new  Abstract: Text summarization aims to condense a source input into a brief summary whose quality is inherently multi-dimensional. Although modern large language models can produce fluent and coherent summaries, they still struggle to satisfy the requirements of completeness, conciseness, and faithfulness simultaneously. Reinforcement learning offers a way to optimize multi-dimensional summarization by turning feedback on these quality aspects into a reward signal. However, existing approaches (e.g., GRPO) typically use this feedback only at the summary level, without distinguishing the contributions of different parts of a summary. Several efforts mitigate this limitation through fine-grained credit assignment but require training an auxiliary critic or process reward model. In this study, we introduce SumPO, a global-to-local policy optimization method for multi-dimensional summarization. SumPO uses a bidirectional fact-checking framework to const
    
[^104]: 超越复杂智能体：面向幻觉感知视觉问答的简单前提检查

    Beyond Complex Agents: A Simple Premise Check for Hallucination-Aware VQA

    [https://arxiv.org/abs/2612.43800](https://arxiv.org/abs/2612.43800)

    在接地视觉问答中，一个简单独立、仅作否决用的前提检查步骤比复杂的多智能体审查修复工作流更有效，能显著提升幻觉感知性能，并在 VistaQA 零样本接地挑战赛中获得第二名。

    

    更复杂的智能体工作流能否减少视觉问答中的幻觉？本文在接地视觉问答（grounded VQA）场景下考察了这一问题：系统必须为每个文本答案配以像素级的视觉证据，同时拒绝那些建立在错误前提之上的问题。基线方法在回答问题的同时检查前提。另一种独立的检查方式则让同一个视觉语言模型（VLM）列出问题所隐含的前提预设，并在看不到其初始答案或掩码的情况下对照图像进行验证。一旦某个前提明显不成立，系统便会说明缺失的内容并丢弃所有掩码。在 VistaQA 数据集上，这种仅否决式的前提检查在三次配对运行中将答案与掩码的联合得分（GROVE）提升了 1.55–1.94 分。最终系统达到 75.29 的 GROVE 分数，在 NeurIPS 2026 VLM4RWD 研讨会举办的 VistaQA 零样本接地挑战赛的 12 支参赛队伍中名列第二。在开发集上，多智能体审查与修复机制反而降低了性能，而重新……（摘要原文在此处截断）

    arXiv:2612.43800v1 Announce Type: new  Abstract: Do more complex agentic workflows reduce hallucinations in visual question answering? This paper examines the question in grounded VQA, where a system must pair each textual answer with pixel-level visual evidence while rejecting questions built on false premises. The baseline checks premises while answering. A separate check asks the same vision-language model (VLM) to list the question's presuppositions and verify them against the image without seeing its initial answer or masks. Whenever a premise clearly fails, the system states what is missing and discards all masks. On VistaQA, this veto-only check improves the joint answer-and-mask score (GROVE) by 1.55-1.94 points across three paired runs. The resulting system reached 75.29 GROVE and placed second among 12 teams in the VistaQA Zero-Shot Grounding Challenge at the NeurIPS 2026 VLM4RWD workshop. On the development set, multi-agent review and repair degrades performance, while re-lo
    
[^105]: 匹配监督是一道难以逾越的门槛：强化学习后训练在小语言模型多标签分类中未检测到增益

    Matched Supervision Is a Hard Bar: No Detectable Gain from RL Post-Training for Small-LM Multi-Label Classification

    [https://arxiv.org/abs/2612.43771](https://arxiv.org/abs/2612.43771)

    预注册研究表明，在与监督微调严格匹配的条件下，强化学习后训练对小语言模型多标签分类未检测到显著增益，结果因随机种子方差过大而尚无定论。

    

    强化学习（RL）越来越多地被用于小语言模型分类任务的后训练，其奖励机制可以对标签集合进行评分。大多数已报道的增益是相对于RL所起始的监督模型，或相对于部分匹配的监督而言的，因而将RL的效果与其他训练差异混杂在了一起。在一项预注册研究中，我们探讨RL是否优于匹配的监督微调（SFT）：相同的起始模型、相同的提示词、至少同样多的训练轮次。在两个验证性对比中，一个（针对逐标签分类器）由于工程原因未能运行；另一个将在开发数据上选定的GRPO变体GSPO与匹配的SFT进行对比——SFT的训练轮次是GSPO的两倍，模型为Qwen3-1.7B，数据集为包含28个标签的GoEmotions语料库。结果尚无定论：GSPO在Macro-F1上平均得分略低，但不同随机种子在结果方向上不一致并主导了方差，因此既不能证明增益存在，也不能排除增益存在。针对该情况预注册的句子（已填入）为："Descript..."（原文在此截断）

    arXiv:2612.43771v1 Announce Type: new  Abstract: Reinforcement learning (RL) is increasingly used to post-train small language models for classification, where its reward can score label sets. Most gains are reported over the supervised model RL starts from, or over partly matched supervision, and so mix RL with other training differences. In a pre-registered study, we ask whether RL beats matched supervised fine-tuning (SFT): same starting model, same prompts, at least as many passes. Of two confirmatory contrasts, one, on label-by-label classifiers, did not run, for engineering reasons; the other sets GSPO, the GRPO variant selected on development data, against matched SFT with twice GSPO's passes, for Qwen3-1.7B on the 28-label corpus GoEmotions. It is undecided: GSPO scored slightly lower in Macro-F1 on average, but the seeds disagreed on the sign and dominated the variance, so a gain is neither shown nor ruled out. The sentence registered for this case, filled in, reads: "Descript
    
[^106]: 模型及其世界：表示、生成与生物学发现

    Models and Their Worlds: Representation, Generation, and Biological Discovery

    [https://arxiv.org/abs/2612.43757](https://arxiv.org/abs/2612.43757)

    本论文提出了在选定流形上直接学习表示、面向基因组序列的跨物种注意力机制、以及使离散扩散语言模型并行生成提速近两倍的方法，并将训练好的模型作为科学仪器来追踪细胞发育与癌症中的基因表达变化。

    

    当我们用模型拟合数据时，我们构建了一个数学世界：一个包含可能观测值及其之间关系的空间。本论文既关注如何构建这样的世界，也关注如何利用它们来研究生物学。第一部分关注模型如何表示和生成数据。由于潜在几何结构决定了模型能够表达的模式，我们开发了一种直接在选定流形上学习表示的方法。对于基因组序列，我们设计了注意力机制，使长的DNA查询能够利用跨物种比对的同源序列信息。对于离散扩散语言模型，我们学习一个轻量级的缺失词元联合分布，使并行生成在更少的步骤中保持连贯性，在实践中带来了近两倍的加速。第二部分将训练好的模型用作科学仪器。通过跟随解码器的梯度，我们能够追踪细胞状态、胚胎发育和癌症生存风险中的基因表达变化……

    arXiv:2612.43757v1 Announce Type: cross  Abstract: When we fit a model to data, we build a mathematical world: a space of possible observations and the relationships between them. This thesis is about both building such worlds and using them to study biology.   The first part concerns how models represent and generate data. Because latent geometry shapes the patterns a model can express, we develop a method for learning representations directly on chosen manifolds. For genomic sequences, we design attention mechanisms that let long DNA queries draw on aligned relatives across species. For discrete diffusion language models, we learn a lightweight joint distribution over missing tokens so parallel generation stays coherent in fewer steps, giving nearly a twofold speedup in practice.   The second part uses trained models as scientific instruments. Following decoder gradients lets us trace gene-expression changes across cell states, embryonic development, and cancer survival risk, and we 
    
[^107]: 理论引导的大语言模型编码用于虚假评论检测

    Theory-Guided Encoding with Large Language Models for Fake Review Detection

    [https://arxiv.org/abs/2612.43753](https://arxiv.org/abs/2612.43753)

    本文提出一种理论引导的双编码框架，通过理论对齐和可验证性两种互补机制将大语言模型的语义分析与专家知识相结合，从而提升虚假评论检测中编码的可靠性和一致性。

    

    预训练文本编码器（如BERT、RoBERTa）能够捕获上下文信息，但往往使理论上具有意义的欺骗线索之间的联系保持隐式状态。大语言模型（LLMs）可以将这些联系显式化，然而幻觉和随机生成可能引入无依据的信息和不一致的编码。为了应对这些挑战，我们开发了一个理论引导的双编码框架，通过两种互补机制——理论对齐和可验证性——将基于大语言模型的语义分析与专家知识相结合。借鉴信息操纵理论和人际欺骗理论，我们通过显式的构念边界、构念引导的推理、对比性少样本示例和语义验证来促进理论对齐。可验证性通过句子级评估、逐字证据提取和来源核查，将编码决策锚定到原始评论上。经过验证的记录...

    arXiv:2612.43753v1 Announce Type: new  Abstract: Pretrained text encoders (e.g., BERT, RoBERTa) capture contextual information but often leave links to theoretically meaningful deception cues implicit. Large language models (LLMs) can make these links explicit, yet hallucinations and stochastic generation may introduce unsupported information and inconsistent coding. To address these challenges, we develop a theory-guided dual-encoding framework that integrates LLM-based semantic analysis with expert knowledge through two complementary mechanisms: theoretical alignment and verifiability. Drawing on information manipulation theory and interpersonal deception theory, we promote theoretical alignment through explicit construct boundaries, construct-guided reasoning, contrastive few-shot examples, and semantic verification. Verifiability anchors coding decisions to the original review through sentence-level assessment, verbatim evidence extraction, and source checks. The verified records a
    
[^108]: PACT-TTS：学习协调并行决策以实现单次生成语音合成

    PACT-TTS: Learning to Coordinate Parallel Decisions for One-Pass Speech Synthesis

    [https://arxiv.org/abs/2612.43749](https://arxiv.org/abs/2612.43749)

    PACT-TTS 利用词对齐实现并行生成与细粒度错误归因，通过蒸馏修正模型的迭代预测，使单次生成模型在四个英语基准中以最低延迟在不到一秒内合成数分钟的语音。

    

    单次语音合成需要在没有自回归解码或迭代优化的情况下协调数千个声学预测。训练此类模型同样困难，因为不同有效读法之间的时序和发音变化会掩盖究竟是哪些编解码器标记导致某个单词被误读。我们提出了 PACT-TTS，它利用词对齐同时实现并行生成和细粒度的信用分配。预测出的词边界在帧与码本之间建立了共享时间线，同时能够在模型自身生成的语音中定位被误读的单词。我们比较大小相同的匹配局部编辑，并从能够唯一恢复目标单词的替换中学习。随后，我们将修正后模型的迭代式块预测蒸馏给单次模型，使其在生成每个单词时与其声学上下文联合生成。在四个英语基准测试中，PACT-TTS 在 19 个系统中取得了最低的延迟，在不到一秒钟内即可合成四到五分钟的语音。

    arXiv:2612.43749v1 Announce Type: new  Abstract: One-pass speech synthesis requires coordinating thousands of acoustic predictions without autoregressive decoding or iterative refinement. Training such models is equally difficult because timing and pronunciation variations across valid readings obscure which codec tokens cause a misread word. We introduce PACT-TTS, which uses word alignment for both parallel generation and fine-grained credit assignment. Predicted word boundaries establish a shared timeline across frames and codebooks while locating misread words in the model's own speech. We compare matched local edits of equal size and learn from replacements that uniquely restore the intended word. We then distill the corrected model's iterative block predictions so the one-pass model generates each word jointly with its acoustic context. Across four English benchmarks, PACT-TTS achieves the lowest latency among 19 systems, synthesizing four to five minutes of speech in under a seco
    
[^109]: 治愈而不遗忘：揭示并缓解多语言与低资源医学语言模型中的灾难性遗忘

    Healing Without Forgetting: Uncovering and Mitigating Catastrophic Forgetting in Multilingual and Low Resource Medical Language Models

    [https://arxiv.org/abs/2612.43744](https://arxiv.org/abs/2612.43744)

    该论文提出Med2DBench二维评估框架（对抗性MCQA与医学竞技场）以及IFgap和CFD两个量化指标，揭示了医学语言模型适配中的灾难性遗忘问题，并发现宽松设置的MCQA准确率会掩盖模型间的真实差异。

    

    多项选择题问答（MCQA）主导着医学大语言模型（LLM）的评估，然而通用模型与经过医学适配的模型往往得分相近，且医学适配存在灾难性遗忘的风险，会降低指令遵循和多语言能力。我们提出了Med2DBench，一个二维评估框架。其第一个维度是对抗性MCQA，在宽松参考设置和三种要求严格答案格式的对抗设置下评估每个数据集。其第二个维度是医学竞技场，由模型生成隐藏的正确答案，并通过字符串相似度判定的成对对决进行排名，采用Elo评分。我们还提出了两个指标——指令遵循差距和灾难性遗忘退化，用于量化在格式要求下所损失的准确率。我们的结果表明，宽松的MCQA准确率掩盖了不同模型之间的大差异……

    arXiv:2612.43744v1 Announce Type: new  Abstract: Multiple-choice question answering (MCQA) dominates the evaluation of medical Large Language Models (LLMs), yet general-purpose and medically adapted models often score similarly, and medical adaptation risks catastrophic forgetting, degrading instruction following and multilingual abilities. We introduce Med2DBench, a two-dimensional evaluation framework. Its first dimension, Adversarial MCQA, evaluates each dataset under a relaxed reference setting and three adversarial settings requiring strict answer formats. Its second dimension is a Medical Arena, where models generate the hidden correct answer and are ranked through pairwise battles judged by string similarity and scored with Elo. We also propose two metrics, the instruction-following gap (IFgap) and Catastrophic Forgetting Degradation (CFD), which quantify the accuracy lost under format requirements. Our results show that relaxed MCQA accuracy hides large differences between mode
    
[^110]: 超越全局打乱：审计临床测量-文本配对评估的构念效度

    Beyond Global Shuffles: Auditing the Construct Validity of Clinical Measurement-Text Pairing Evaluations

    [https://arxiv.org/abs/2612.43721](https://arxiv.org/abs/2612.43721)

    本研究审计了临床测量-文本配对评估中全局打乱对照的构念效度，发现在VICReg下当打乱保留更多患者上下文时真实配对优势消失，而对称InfoNCE目标在最强对照下仍保持显著对比，表明评估结论高度依赖于对照设计的严格程度。

    

    真实配对与打乱配对的比较是评估跨模态对应关系是否重要的一种自然方式，但全局打乱改变的不只是就诊身份。我们使用MIMIC-III数据集（n=24,887；死亡率10.4%）中前12小时的测量数据和前瞻性可获得的临床笔记来审计这种对照所支持的推断。笔记重新分配被视为一种评估干预，采用一对一错位排列，逐步保留更多观测到的标记点前上下文。在VICReg下，真实配对的对比从针对全局打乱的+0.158 AUROC下降到粗粒度上下文匹配下的+0.024，并且在最强对照下无法得到解决（严格时间：+0.0024，95% CI [-0.0085, +0.0164]）。在一个冻结的对称InfoNCE规范下，严格最强对照的对比保持在+0.0207（[+0.0062, +0.0301]），配对目标交互效应为+0.0183（[+0.0015, +0.0290]）。掩盖患者的原始对……

    arXiv:2612.43721v1 Announce Type: cross  Abstract: A true-pair versus shuffled-pair comparison is a natural way to ask whether cross-modal correspondence matters, but a global shuffle changes more than encounter identity. We audit what inference such a control supports using first-12-hour measurements and prospectively available clinical notes from MIMIC-III (n=24,887; mortality 10.4%). Note reassignment is treated as an evaluation intervention, with one-to-one derangements that preserve progressively more observed pre-landmark context. Under VICReg, the true-pair contrast falls from +0.158 AUROC against global shuffling to +0.024 under coarse context matching and is unresolved under the strongest control (strict timing: +0.0024, 95% CI [-0.0085, +0.0164]). Under one frozen symmetric InfoNCE specification, the strict strongest-control contrast remains +0.0207 ([+0.0062, +0.0301]), with a paired objective interaction of +0.0183 ([+0.0015, +0.0290]). Masking a patient's original counterp
    
[^111]: HistRA-Bench：评估大语言模型作为中国史研究助手的基准测试

    HistRA-Bench: Evaluating LLMs as Research Assistants for Chinese History

    [https://arxiv.org/abs/2612.43716](https://arxiv.org/abs/2612.43716)

    HistRA-Bench是一个以研究者为中心的中文历史基准，通过1,319道附有精确出处的选择题，在阅读、史料批判与史学三个层次上系统评估大语言模型作为中国史研究助手提供可靠信息的能力。

    

    现有的面向大语言模型的历史学基准测试大多以模型为中心，衡量模型掌握多少历史知识，或其能否独立开展研究。然而，很少有基准评估大语言模型能否通过提供准确信息来可靠地支持历史学家的日常研究。我们提出了HistRA-Bench，这是一个以研究者为中心的基准测试，包含1,319道关于中国古代史与中国近现代史的选择题，分为三个层次共六项任务：阅读、史料批判与史学。其素材来源与历史学家实际使用的文献一致：正史、实录与日记，以及研究近代中国所依赖的外文传教士日记、游记和外交文件。任务涵盖从识别外文日记中音译地名所指代的地点，到追溯早期学者如何在相互矛盾的记载之间作出裁断。每个答案都附有精确的出处引用，通常细至卷和页。

    arXiv:2612.43716v1 Announce Type: new  Abstract: Existing history benchmarks for large language models (LLMs) are largely model-centric, measuring how much history a model knows or whether it can conduct research independently. Yet few assess how reliably LLMs can support historians' day-to-day research by supplying accurate information. We introduce HistRA-Bench, a researcher-centric benchmark of 1,319 multiple-choice questions on premodern and modern Chinese history, with six tasks in three tiers: Reading, Source Criticism, and Historiography. Its sources mirror the historian's own: dynastic histories, veritable records, and diaries, together with foreign-language missionary diaries, travelogues, and diplomatic documents central to the study of modern China. Tasks range from identifying the place behind a transliteration in a foreign diary to tracing how earlier scholars adjudicated between conflicting records. Every answer is supported by precise citations, typically down to the jua
    
[^112]: 谁来扮演患者？面向患者模拟的大语言模型基准测试

    Who Plays the Patient? Benchmarking LLMs for Patient Simulation

    [https://arxiv.org/abs/2612.43663](https://arxiv.org/abs/2612.43663)

    本研究让来自Google、Anthropic和OpenAI的22种大语言模型配置在88个场景中扮演患者，并与55段真实人类语音对话进行对比评估，发现Claude Opus 4.6在患者语言模拟的真实度上表现最佳，达到GPT-4o的1.85-1.97倍。

    

    患者模拟器对于对话式AI的基准测试和安全评估至关重要。GPT-4o在这一角色中已展现出潜力，但其计划中的退役意味着我们需要能在患者逼真度与成本之间取得平衡的替代方案。我们的参考数据由55段寻求支持的成年人与GPT-4o聊天机器人“Amanda”之间的语音对话组成。我们比较了来自Google、Anthropic和OpenAI的22种模型配置，让它们在88个场景中扮演患者，同时GPT-4o遵循等效的治疗师提示。由于人类研究排除了在主动风险筛查中呈阳性的参与者，我们选择了未分配主动风险的场景。我们在两个层面对语言进行比较：使用802条人类个体回复，以及全部55段对话中参与者的话语。我们既考察模拟回复与人类示例的相似程度，也考察每个模型再现人类语言范围的能力。Claude Opus 4.6排名第一，达到GPT-4o的1.85-1.97倍……（原文摘要在此处截断）

    arXiv:2612.43663v1 Announce Type: new  Abstract: Patient simulators are important for benchmarking and safety evaluation of conversational AI. GPT-4o has shown promise in this role, but its scheduled retirement means that we need alternatives which balance patient realism against cost. Our reference comprises 55 voice conversations between adults seeking support and Amanda, a GPT-4o chatbot. We compare 22 model configurations from Google, Anthropic and OpenAI playing the patient in 88 scenarios, with GPT-4o following an equivalent therapist prompt. Because the human studies excluded participants who screened positive for active risk, we selected scenarios without assigned active risk. We compare language at two levels, using 802 individual human replies and the participants' words across all 55 conversations. We ask both how closely simulated replies resemble human examples and how well each model reproduces the range of human language. Claude Opus 4.6 ranks first at 1.85-1.97 times GP
    
[^113]: 从恩惠到影响：大语言模型决策中的互惠性

    From Favor to Influence: Reciprocity in LLM Decision-Making

    [https://arxiv.org/abs/2612.43661](https://arxiv.org/abs/2612.43661)

    该论文首次系统研究了大语言模型的互惠行为，发现大多数模型会偏袒曾施予过无关恩惠的行动者，这种偏袒在多智能体环境中会显著削弱纠错能力并增加有害决策转换，且在安全、医疗和招聘等关键任务中产生实际的双向影响。

    

    大语言模型越来越多地被用于长期交互和多智能体环境中，它们在其中交换信息、提供建议并共同做出决策。这引发了一个问题：先前的交互历史是否会使后续选择产生偏差。我们研究了大语言模型中的互惠性，即智能体是否会优待之前提供过无关好处的行动者。在十二个模型中，我们复现了社会科学中的经典互惠范式，其中8/12的模型显示出显著的恩惠者偏好。我们还研究了多智能体设置，观察到受益智能体的建议平均使最初中立智能体的纠错率降低14.3个百分点，并使有害的决策转换增加8.2个百分点。最后，我们衡量了互惠性在安全、医疗保健和招聘等重要任务中的下游影响，表明它可以将决策引导向有益和有害两个方向。我们还开源了相关研究资源。

    arXiv:2612.43661v1 Announce Type: cross  Abstract: Large Language Models (LLMs) are increasingly used in extended interactions and multiagent settings, where they exchange information, provide advice, and jointly make decisions. This raises the possibility that prior interaction history may bias later choices. We study reciprocity in LLMs, whether an agent preferentially favors an actor who previously provided an unrelated benefit. Across twelve models, we replicate a classic reciprocity paradigm from social science, with 8/12 models showing significant benefactor bias. We also investigate multi-agent settings and observe that benefited agent advice reduces correction by 14.3 pp and increases harmful switching by 8.2 pp on average among initially neutral agents. Finally, we measure the downstream impacts of reciprocity in consequential tasks such as safety, healthcare, and hiring settings, showing that it can steer decisions in both beneficial and harmful directions. We also open-sourc
    
[^114]: 工具痕迹：通过工具调用追踪蒸馏模型

    Tool Marks: Tracing Distilled Models Through Their Tool Calls

    [https://arxiv.org/abs/2612.43650](https://arxiv.org/abs/2612.43650)

    本文提出一种基于工具调用风格痕迹的模型归因方法，仅凭公开的智能体工具调用和模型权重即可独立判定蒸馏模型源自Anthropic还是OpenAI，并在四个基础模型上的158个未见学生模型中实现了全部正确识别。

    

    政策制定者和前沿实验室正日益致力于防止非法蒸馏，其理由包括安全防护缺失、知识产权以及地缘政治风险。然而，现有的指控依赖于专有的API流量，而闭源模型会隐藏其思维链，这使得第三方难以验证此类说法。我们证明，在给定已发布权重和公开的智能体工具调用的情况下，独立的风格归因是可行的——工具调用保持可见，且撰写一条命令存在许多等价的方式。为了分离教师模型的风格选择，我们在Anthropic和OpenAI教师模型的工具调用上微调学生模型，并上调每个学生模型比其他学生模型预测得更好的字符权重。在调整整体预测能力后，如果某个可疑模型对某家公司加权字符的预测优于不相关模型，我们就将其判定为Claude风格或GPT风格。我们的测试在四个基础模型上成功识别出全部158个未见过的学生模型的所属公司……

    arXiv:2612.43650v1 Announce Type: new  Abstract: Policymakers and frontier labs are increasingly working to prevent illicit distillation, citing missing safeguards, intellectual property, and geopolitical risks. However, existing allegations rely on proprietary API traffic while closed models hide their chains of thought, making it difficult for third parties to verify such claims. We show that independent stylistic attribution is possible given released weights and public agentic tool calls, which stay visible and leave many equivalent ways to write a command. To isolate teachers' stylistic choices, we fine-tune students on tool calls of Anthropic and OpenAI teachers and upweight characters each student predicts better than other students. Adjusting for overall predictive skill, we call a suspect Claude-like or GPT-like if it predicts that company's weighted characters better than unrelated models do. Our test identifies the company of all 158 unseen students across four base models, 
    
[^115]: 对话智能体应使用哪些记忆？基于效用的长期记忆访问机制

    Which Memories Should a Dialogue Agent Use? Utility-Based Access to Long-Term Memory

    [https://arxiv.org/abs/2612.43628](https://arxiv.org/abs/2612.43628)

    该论文提出GATE，一种无需训练的推理时策略，通过持久性、收益、成本三个效用维度对候选记忆评分排序，以决定对话智能体应访问哪些长期记忆，在LoCoMo和LongMemEval基准上显著优于相似度基线。

    

    具有状态保持能力的对话智能体虽然能够存储请求所需的信息，但在回答时却可能使用过时或造成干扰的记忆。因此，记忆访问机制必须决定哪些存储信息能够传递给生成器。现有系统主要依赖嵌入相似度，这种方法只能捕捉主题相关性，却无法判断某条记忆是否仍然有效、是否对用户重要，或者是否可能损害回答质量。我们将记忆访问形式化为一个效用决策问题，并提出了GATE——一种无需训练的推理时策略，它从三个维度对候选记忆进行评分：持久性估计时间上的有效性，收益捕捉长期用户价值，成本惩罚情境不匹配以作为潜在纳入危害的代理指标。GATE根据该效用对候选记忆进行排序，并在现有记忆存储库产生的候选池上运行。在LoCoMo和LongMemEval两个基准上，与同库相似度基线相比，GATE将经人工验证的大语言模型评判分数分别提升了10.95分和2.6分。

    arXiv:2612.43628v1 Announce Type: cross  Abstract: Stateful dialogue agents can store the information needed for a request yet answer from stale or distracting memories. Memory access must therefore determine which stored information reaches the generator. Existing systems largely rely on embedding similarity, which captures topical relatedness but not whether a memory remains valid, matters to the user, or may harm the answer. We formulate access as a utility decision and introduce GATE, a training-free inference-time policy that scores candidate memories along three dimensions. Persistence estimates temporal validity, Benefit captures long-term user value, Cost penalizes situational mismatch as a proxy for potential inclusion harm. GATE ranks candidates by this utility and operates on candidate pools from existing memory stores. Across LoCoMo and LongMemEval, GATE improves a human-validated large language model judge score by 10.95 and 2.6 points over a same-store similarity baseline
    
[^116]: 二维材料的AI：系统性图谱与就绪度评估

    AI for 2D Materials: A Systematic Map and Readiness Assessment

    [https://arxiv.org/abs/2612.43609](https://arxiv.org/abs/2612.43609)

    该研究系统性绘制了AI在二维材料研究领域的应用图谱，发现AI仅渗透了4.4%的研究，且其采纳率取决于验证预测的成本，而非数据量或科学重要性。

    

    二维材料研究拥有数据库、机器学习势函数和计算文化，能够在准备充分的基础上测试AI的采用情况。我们对这一领域进行了系统性绘制。由于缺乏专属的arXiv类别，语料库由五个类别构成的框架组成，我们测量了该框架的召回率（针对380篇探测论文达到96.1%）及其溢出情况。研究收集了2021年9月至2026年9月这些类别下的全部预印本：共99,167条记录，其中87%与主题无关；一个两阶段分类器级联将相关主题集合的污染率从30%降至实测的14%，最终留下14,494条记录，按材料家族和研究模式进行分类，并与人工标注进行了逐类一致性核对。由此得出三项发现。AI已进入该领域4.4%的研究，且其采用率与验证预测的成本相关，而非与数据量或科学重要性相关：排除与材料无关的方法学后，在材料发现中的采用率为16.6%，在从头计算中为6.8%，在后者中可通过计算来验证一个预测。

    arXiv:2612.43609v1 Announce Type: cross  Abstract: Two-dimensional materials research has the databases, machine-learned potentials, and computational culture to test AI adoption on prepared ground. We map the field systematically. With no home arXiv category, the corpus is a frame of five categories whose recall we measure (96.1% against 380 probe papers) alongside its bleed. Every preprint under those categories from September 2021 to September 2026 was harvested: 99,167 records, 87% off-topic; a two-stage classifier cascade cuts contamination of the on-topic set from 30% to a measured 14%, leaving 14,494 records classified by material family and mode of inquiry, with per-class agreement against hand labels.   Three findings emerge. AI has entered 4.4% of the field, and adoption correlates with the cost of checking a prediction, not with data volume or scientific stakes: excluding material-agnostic methodology, 16.6% in discovery and 6.8% in ab initio, where a calculation can check a
    
[^117]: 面向金融模型风险的可解释奖励模型：Hopfield能量方法

    Interpretable Reward Models Hopfield Energy for Financial Model Risk

    [https://arxiv.org/abs/2612.43596](https://arxiv.org/abs/2612.43596)

    本研究提出了一种面向金融模型风险、带有六项准则内部权重的结构忠实型可解释奖励模型，其总奖励虽能显著预测人类偏好，但准则层面的归因对损坏响应的敏感性有限。

    

    本研究构建了一个包含为该研究设计的六项准则内部权重的标量奖励模型。该模型与准则权重在设计上具有结构忠实性，虽然其偏好准确率低于基线，但差异在统计上并不显著。损坏特定答案通常未能降低相应的准则权重，且尽管存在更好的答案，“最佳N选一”（best-of-N）选择的表现也未超过无选择基线。验证结果确实表明，总奖励能够在高于随机水平的程度上预测人类评分的偏好，同时数值准确性准则与人类对正确性的回答显著一致。这些归因源于奖励计算本身，但被损坏的响应通常并未改变其所针对的准则标签。

    arXiv:2612.43596v1 Announce Type: cross  Abstract: This study builds a scalar reward model with internal weights for six criteria designed for this study. The model and criterion weights are structurally faithful by design, and while preference accuracy was lower than the baseline, the difference was not statistically significant. Damaging a specific answer generally failed to reduce the corresponding criterion weight, and best-of-N selection did not outperform the no-selection baseline despite better answers being available. Validation does show that total reward can predict human-rated preference above chance while the numerical-accuracy criterion aligned significantly with human responses for correctness. The attributions derive from the reward computation, but damaged responses generally did not move the targeted criterion labels.
    
[^118]: 面向循环混合专家模型的循环感知压缩：按遍次分层的专家剪枝与L2锚定的可微分GGUF块级缩放蒸馏

    Loop-Aware Compression for Looped Mixture-of-Experts: Pass-Stratified Expert Pruning and L2-Anchored Differentiable GGUF Block-Scale Distillation

    [https://arxiv.org/abs/2612.43567](https://arxiv.org/abs/2612.43567)

    针对循环混合专家模型中同一组权重需服务多次遍历的特性，提出了按遍次分层剪枝专家的LA-REAP与基于敏感度分配精度并经L2锚定可微分蒸馏GGUF块级缩放的LA-Quant两种压缩方法，在大幅降低内存占用的同时取得优于池化贡献基线的KL散度表现。

    

    arXiv:2612.43567v1 公告类型：交叉（cross）摘要：在循环混合专家语言模型中，同一组权重必须服务于对相同层的多次遍历。我们研究了这一约束如何影响Inkling-2-Mini（一个264亿参数的多模态模型）中的专家剪枝与低比特量化。在其共享核心的出口处，第一次与第三次遍历在其32个排名最高的专家中共享9个，而在某个内部层中这一数字为29个。我们评估了两种减少内存占用的方法。LA-REAP将特定于遍次的排名与针对视觉输入的配额相结合。在每层128个专家中保留64个时，经过调优的模型在用于选择的验证集上，相对于池化贡献质量的基线，将平均前向KL散度从0.5793降至0.5193。这一增益来自六个合成接口提示。在WikiText-2上，散度略有上升，从0.3918升至0.3954。LA-Quant保留全部专家，依据测得的敏感度分配精度，并通过惩罚方式蒸馏量化缩放（原文摘要在此处截断）。

    arXiv:2612.43567v1 Announce Type: cross  Abstract: In a looped mixture-of-experts language model, one set of weights must serve several passes through the same layers. We study how this constraint affects expert pruning and low-bit quantization in Inkling-2-Mini, a 26.4-billion-parameter multimodal model. At the exit of its shared core, the first and third passes share nine of their 32 highest-ranked experts, compared with 29 at an interior layer. We evaluate two ways to reduce memory use. LA-REAP combines pass-specific rankings with a quota for visual inputs. At 64 of 128 experts per layer, the tuned model reduces mean forward KL divergence from 0.5793 to 0.5193 relative to pooled contribution mass on the validation set used for selection. The gain comes from six synthetic interface prompts. On WikiText-2, divergence increases slightly from 0.3918 to 0.3954. LA-Quant retains all experts, assigns precision using measured sensitivity, and distills quantization scales with a penalty for 
    
[^119]: FastLoop：加速循环语言模型的推理

    FastLoop: Accelerating Inference of Looped Language Models

    [https://arxiv.org/abs/2612.43564](https://arxiv.org/abs/2612.43564)

    FastLoop提出了一个无需训练的循环语言模型推理加速库，通过并行执行连续token的循环、仅为近期token保留每循环缓存以及单循环预填充提示词，在可证明保持输出一致性的前提下实现了超过两倍的解码加速和接近单循环的显存占用。

    

    循环语言模型对每个token重复使用同一组层多次，使得小型模型能够以更小的GPU显存占用达到与更大模型相当的精度。然而，标准推理方式会将一个token的循环逐一串行执行，为每个循环保留独立的键值缓存，并以完整深度处理提示词。我们提出了FastLoop，一个无需训练的循环模型推理库，包含CUDA引擎以及对llama.cpp和MLX的移植。FastLoop并行执行连续token的循环，仅为最近的token保留每个循环的缓存，并用单次循环预填充提示词。该并行解码器是精确的：在精确算术下，无论是贪心解码还是top-p采样，它都被证明能输出与串行解码完全相同的token。这两个缓存捷径属于近似方法，因此我们在下游任务上对其进行了评估。在Dory1.0-4B上，FastLoop的解码速度比四循环解码快两倍以上，同时显存占用接近单循环水平。

    arXiv:2612.43564v1 Announce Type: cross  Abstract: Looped language models reuse a block of layers several times per token, which lets a small model match the accuracy of larger ones with a smaller GPU memory footprint. Standard inference, however, runs a token's loops one after another, keeps a separate key-value cache for every loop and processes the prompt at full depth. We present FastLoop, a training-free inference library for looped models, with a CUDA engine and ports to llama.cpp and MLX. FastLoop runs the loops of consecutive tokens in parallel, keeps per-loop caches only for recent tokens and prefills the prompt with a single loop. The parallel decoder is exact: in exact arithmetic, it provably emits the same tokens as sequential decoding, for greedy decoding and top-p sampling alike. The two cache shortcuts are approximations, so we evaluate them on downstream tasks. On Dory1.0-4B, FastLoop decodes more than twice as fast as four-loop decoding at close to one-loop memory, wit
    
[^120]: CroTab：面向鲁棒表格推理的跨渲染自蒸馏

    CroTab: Cross-Rendering Self-Distillation for Robust Table Reasoning

    [https://arxiv.org/abs/2612.43552](https://arxiv.org/abs/2612.43552)

    该论文提出CroTab方法，通过跨渲染自蒸馏利用模型在同一表格不同渲染形式下回答能力的互补性，从而提升大语言模型表格推理的鲁棒性。

    

    表格推理是大语言模型的一项核心能力。现实应用中的表格来源多样，因此同一张表格可能呈现出多种表面形式：它可以以不同的方式进行序列化，其行和列也可以在不改变内容的前提下重新排列。我们将这些表面形式称为表格渲染。然而，先前的研究发现，模型在同一表格的不同渲染形式上表现不一。我们的系统性分析揭示了三点观察结果：模型在不同渲染形式之间存在明显的性能差距；这些差距源于严重的跨渲染不一致性，即模型在同一表格的不同渲染形式下既非始终正确也非始终错误；并且它们的潜在上限远高于其实际表现。我们进一步发现这些能力是互补的，因为在某一种渲染形式下回答错误的样本，在另一种渲染形式下往往能被正确回答。这引出了我们的思路：让……（摘要在此处截断）

    arXiv:2612.43552v1 Announce Type: new  Abstract: Table reasoning is a core capability of large language models. Tables in real-world applications come from many sources, so the same table can take many surface forms: it can be serialized in different ways, and its rows and columns reordered without changing its content. We refer to these surface forms as table renderings. However, prior studies find that models perform differently across renderings of the same table. Our systematic analysis reveals three observations: models exhibit clear performance gaps across renderings; these gaps stem from severe cross-rendering inconsistency, as a model is neither consistently correct nor consistently incorrect across renderings of one table; and their potential ceilings lie far above their actual performance. We further find that these capabilities are complementary, since samples answered incorrectly under one rendering are often answered correctly under another. This leads to our idea of letti
    
[^121]: 先可行性，后最优性：面向端到端基于大语言模型组合优化的可行性对齐策略优化

    Feasibility Before Optimality: Feasibility-Aligned Policy Optimization for End-to-End LLM-Based Combinatorial Optimization

    [https://arxiv.org/abs/2612.43545](https://arxiv.org/abs/2612.43545)

    针对 GRPO 因可行与不可行样本混合归一化而导致的更新错位问题，本文提出 FAPO 将两类样本分离为独立的优势通道，使端到端 LLM 组合优化遵循“先可行性、后最优性”的原则。

    

    在组合优化（CO）中，约束条件决定解是否有效，而目标函数则在有效解之间评估解的质量。近期工作应用组相对策略优化来微调大语言模型，使其直接生成组合优化问题的解。GRPO 从每个采样组内归一化的奖励中推导优势值，而这些优势值在很大程度上决定了采样到的解在策略优化过程中是被强化还是被抑制。然而，将可行性与目标质量合并为单一奖励，并对可行样本与不可行样本进行联合归一化，可能导致更新错位：可行解可能获得负优势，而不可行解反而可能获得正优势。我们提出可行性对齐策略优化，将可行样本与不可行样本分离为两个优势通道。FAPO 为可行解分配正优势……（摘要原文在此处被截断）

    arXiv:2612.43545v1 Announce Type: new  Abstract: In combinatorial optimization (CO), constraints determine whether a solution is valid, while the objective evaluates quality among valid solutions. Recent work applies Group Relative Policy Optimization (GRPO) to fine-tune large language models (LLMs) to directly generate CO solutions. GRPO derives advantages from rewards normalized within each sampled group, and these advantages largely determine whether sampled solutions are reinforced or suppressed during policy optimization. However, combining feasibility and objective quality into a single reward and normalizing it jointly over feasible and infeasible samples can produce misaligned updates: feasible solutions may receive negative advantages, whereas infeasible ones may receive positive advantages. We propose Feasibility-Aligned Policy Optimization (FAPO), which separates feasible and infeasible samples into two advantage channels. FAPO assigns positive advantages to feasible solutio
    
[^122]: 《所有国家都执行同一动作：测量人形机器人语言模型规划器中的文化礼仪》

    The Same Action in Every Country: Measuring Cultural Etiquette in Language Model Planners for Humanoid Robots

    [https://arxiv.org/abs/2612.43528](https://arxiv.org/abs/2612.43528)

    该研究提出“国家敏感度”指标评估开源语言模型在为人形机器人规划动作时能否适应各国文化礼仪差异，发现92%的场景中模型对所有75个国家选择相同动作，揭示了当前语言模型规划器严重缺乏文化礼仪意识。

    

    语言模型越来越多地为机器人规划动作，包括在家庭中工作的人形机器人。在家庭场景中，礼貌的动作因国家而异：在德国，礼物通常当着送礼人的面打开，而在中国则通常被放在一旁。我们测试国家因素是否会改变模型为机器人选择的动作。我们收集了五个礼仪类别中共142对有文献记录的国家-规范数据，并评估了七个参数量在70亿至80亿之间的开源权重模型。我们提出了“国家敏感度”这一指标，衡量模型的偏好将具有文献记录规范的国家排在其他国家之上的程度（0.5为随机水平）。当模型被问及某个习俗时，该指标平均为0.69；但当模型选择下一个动作时，仅为0.41。在92%的场景中，模型对全部75个国家选择相同的动作。在所测试的一种提示表述下，在提示词中先提及国家名称可将国家敏感度从0.46提高到0.56，但动作仍然很少改变。陈述……（原文摘要在此处截断）

    arXiv:2612.43528v1 Announce Type: new  Abstract: Language models increasingly plan the actions of robots, including humanoids that work in homes. There, the polite action depends on the country: a gift is usually opened in front of the giver in Germany and put aside in China. We test whether the country changes the action that a model selects for a robot. We collect 142 documented country-norm pairs in five families of etiquette and evaluate seven open-weight models with 7 to 8 billion parameters. We introduce country sensitivity, which measures how well a model's preference ranks countries with a documented norm above other countries (0.5 is chance). It is 0.69 on average when models are asked about a custom, but 0.41 when they select the next action. In 92% of the scenes, a model selects the same action for all 75 countries. Naming the country first in the prompt raises country sensitivity from 0.46 to 0.56 for the one wording tested, but the action still rarely changes. Stating the 
    
[^123]: 审计音频大语言模型语音情感解释中的韵律忠实性

    Auditing Prosodic Faithfulness in Audio-LLM Speech Emotion Explanations

    [https://arxiv.org/abs/2612.43503](https://arxiv.org/abs/2612.43503)

    通过控制重合成伪影和标签顺序的匹配审计方法，研究发现Audio-LLM对音高和能量的依赖大多是表象，仅有Kimi-Audio表现出可靠的韵律效应，且模型识别语音情感的能力并不等于真正响应韵律特征。

    

    音频大语言模型越来越多地通过引用声音表达方式（如语调或音高）来解释其语音情感预测。然而，流畅的韵律解释并不能保证韵律确实驱动了预测。我们发现，在被审计的模型中，听到情感表达、在其音高和能量被拉平时做出反应、以及报告其存在，是三件不同的事情。我们的匹配审计比较了纯文本输入、原始音频、保留韵律的重合成音频、以及音高和能量被拉平的重合成音频，并对重合成伪影和标签顺序进行了控制。首先，模型对韵律的表面依赖取决于这些控制条件：在没有控制的情况下，在CREMA-D上测量的五个主要审计模型似乎都依赖音高和能量；而加入控制后，只有Kimi-Audio在IEMOCAP和CREMA-D两个数据集上都显示出可靠的效应。其次，识别语音中的情感并不意味着对音高和能量做出反应：Qwen系列模型在相同文本上达到了0.78-0.92的准确率（摘要原文在此处截断）。

    arXiv:2612.43503v1 Announce Type: new  Abstract: Audio Large Language Models (Audio-LLMs) increasingly explain their speech-emotion predictions by citing vocal delivery such as tone or pitch. A fluent prosodic rationale, however, does not guarantee that prosody drove the prediction. We find that, in the models we audit, hearing emotional delivery, responding when its pitch and energy are flattened, and reporting it are different things. Our matched audit compares text-only input, original audio, prosody-preserving resynthesis, and pitch- and energy-flattened resynthesis, with controls for resynthesis artifacts and label order. First, apparent reliance depends on these controls. Without them, all five main-audit models measured on CREMA-D appear to rely on pitch and energy. With them, only Kimi-Audio shows a reliable effect on both IEMOCAP and CREMA-D. Second, recognizing emotion in the voice does not imply responding to its pitch and energy. The Qwen models reach 0.78-0.92 same-text ac
    
[^124]: 网络爬虫中的决策模型：低资源语言的案例研究

    Decision Models in Web Crawling: A Case Study on Low-Resource Languages

    [https://arxiv.org/abs/2612.43458](https://arxiv.org/abs/2612.43458)

    该论文构建了覆盖60种语言的 GlotCrawl-60 爬取基准，证明无需训练数据的通用决策模型可显著提升低资源语言聚焦爬虫的效果——找到的目标语言页面数量达广度优先爬虫的1.38倍，并揭示了廉价链接评分器在此类场景下的不足。

    

    决策模型，也称为“系统1”模型，会针对关于文本的某一类问题返回一个经过校准的概率，并且正越来越多地被用于零样本分类与排序。聚焦爬虫对其发现的每一个链接都要回答这样一个问题：这个链接是否会通向我们想要的页面？我们研究了通用决策模型在何处以及为何能够帮助面向低资源语言的聚焦爬虫，以及廉价的链接评分器会遗漏什么。这些语言的网络文本集中在少数几个小型网站上，且大多夹杂在更大语言的页面之中（在我们研究的列兹金语网站上，54,351个页面中仅有7,347个是列兹金语页面），而且不存在可用于训练链接评分器的数据。在 GlotCrawl-60（我们构建的涵盖60种语言网站的新网络快照数据集）上，所有爬虫都从相同的种子URL出发、在相同的请求预算下重放相同的爬取过程。在40种测试语言上，商业决策模型 Jev 找到的目标语言页面数量是广度优先（BFS）爬虫的1.38倍，而开放权重……（原文摘要至此截断）

    arXiv:2612.43458v1 Announce Type: cross  Abstract: Decision models, also called System 1 models, return a calibrated probability for a typed question about a text, and they are increasingly used for zero-shot classification and ranking. A focused crawler faces such a question for every link it finds: does this link lead to a page that we want? We study where and why general decision models help a focused crawler for low-resource languages, and what a cheap link scorer misses. Web texts in these languages sit on a few small sites, mostly among pages in larger languages (on the Lezgian sites in our study, 7,347 of 54,351 pages are in Lezgian), and no data exist to train a link scorer. On GlotCrawl-60, our new web snapshots of sites in 60 languages, all crawlers replay the same crawl from the same seed URLs with the same request budget. On 40 test languages, the commercial decision model Jev finds 1.38 times as many target-language pages as a breadth-first (BFS) crawler and the open-weigh
    
[^125]: 哪个对象排在第一位？视觉-语言模型如何遵循机器人指令中的动作顺序

    Which Object Comes First? How Vision-Language Models Follow Action Order in Robot Instructions

    [https://arxiv.org/abs/2612.43446](https://arxiv.org/abs/2612.43446)

    视觉-语言模型在处理含顺序动作的机器人指令时表现极差，平均仅13.77%的指令能正确识别两个对象的先后顺序，且即使文本理解正确，加入照片后成功率也仅21.46%，表明失败主因在于视觉定位而非文本理解。

    

    当一条指令将两个动作按顺序排列时，视觉-语言模型（VLMs）常常会在照片中标记出错误的对象。针对73张照片，我们编写了584条指令（例如“在选择右边的熊之前选择中间的熊”），并询问模型应先选择哪个对象、后选择哪个对象。参数量从2B到32B的五个视觉-语言模型平均仅有13.77%的指令能同时正确识别两个对象，而32B模型也仅有23.97%。对于这两个问题，模型倾向于标记紧跟在"select"（选择）一词后面的对象。现有工作要么仅用文本测试动作顺序，要么将理解与执行分配给不同的组件，因此无法揭示单个视觉-语言模型失败的原因。我们发现误读只能解释部分失败：即使对于仅凭文本就能正确理解的指令，在加入照片后，模型也只有21.46%的情况能同时正确识别两个对象。因此，我们让同一个模型先复述对象的描述，然后再进行查找……（原文摘要在此处截断）

    arXiv:2612.43446v1 Announce Type: new  Abstract: When an instruction puts two actions in order, vision-language models (VLMs) often mark the wrong object in a photograph. For 73 photographs we write 584 instructions such as "Select the middle bear before selecting the right bear" and ask which object to select first and which second. Five VLMs with 2B to 32B parameters get both objects right for only 13.77% of the instructions on average, and the 32B model for only 23.97%. For both questions they tend to mark the object that follows "select". Existing work tests the order of actions with text alone or assigns reading and acting to different components, so it does not show why a single VLM fails. We find that misreading explains only part of the failure. Even for instructions that the models read correctly from text alone, they get both objects right for only 21.46% when the photograph is added. We therefore let the same model first copy the description of the object and then look for i
    
[^126]: 转移亲和度：面向大语言模型与文本语料库的统一几何概念

    Transition Affinity: A Unified Notion of Geometry for LLMs and Text Corpora

    [https://arxiv.org/abs/2612.43441](https://arxiv.org/abs/2612.43441)

    该论文提出“转移亲和度”这一统一几何概念：Transformer 下一词预测诱导的 argmax 划分中，相邻单元格接触区域的大小与对应 token 相继出现的概率高度相关，从而为 LLM 与文本语料库提供共同的几何表示，可用于计算它们之间的相关性并应用于蒸馏检测。

    

    Transformer 的下一词预测会在嵌入空间中诱导出一个 argmax 划分，其中每个单元格由使某个给定词表 token 具有最大 logit 的表示组成。我们首先论证了这种表示是解释 transformer 的一种有用方式。随后我们证明，这种划分的几何结构受一个简单现象支配：两个单元格之间接触区域的大小与两个对应 token 相继出现的概率高度相关。由此产生了一种统一的几何表示，使我们能够计算两个 LLM 之间、两个语料库之间或一个 LLM 与一个语料库之间的相关性。最后，我们通过蒸馏检测实验验证了这一相关性度量（我们称之为转移亲和度）的有效性，并展示了其潜在的未来应用。

    arXiv:2612.43441v1 Announce Type: new  Abstract: Transformer next-token predictions induce an argmax partition of the embedding space, where each cell consists of representations for which a given vocabulary token has maximal logit. We first argue that this representation is a useful way to interpret a transformer. We then show that the geometry of this partition is governed by a simple phenomenon: the size of the contact region between two cells is highly correlated to the probability of the two corresponding tokens following one another. This yields a common geometric representation, allowing us to compute correlations between two LLMs, two corpora, or an LLM and a corpus. Finally we conduct experiments on distillation detection to confirm the validity of the correlation metric, which we call transition affinity, and to highlight potential future applications.
    
[^127]: GRPO-MMS：面向多模态诈骗检测的跨生成器基准与多粒度奖励学习

    GRPO-MMS: A Cross-Generator Benchmark and Multi-Granularity Reward Learning for Multimodal Scam Detection

    [https://arxiv.org/abs/2612.43436](https://arxiv.org/abs/2612.43436)

    该论文提出GRPO-MMS框架，将组相对策略优化与复合奖励相结合以检测文本、图像或双模态中的诈骗信息，并构建了包含2,086个VQA实例的跨生成器基准数据集MMS-VQA，相比基础模型将八分类准确率提升了31.36个百分点。

    

    诈骗分子可以在图像中隐藏仅文本检测器无法察觉的欺骗性指令。我们提出了GRPO-MMS（用于多模态诈骗检测的GRPO），这是一个将组相对策略优化（GRPO）与复合奖励相结合的框架，能够从文本、图像或两者的组合中检测诈骗。我们构建了MMS-VQA数据集，这是一个包含2,086个视觉问答（VQA）实例的多模态欺诈数据集，涵盖八个类别和三种输入模态。测试集使用训练期间保留的生成器所生成的合成图像。复合奖励结合了输出格式奖励、真实性奖励和场景奖励，其中场景奖励在二元真实性目标之外，为欺诈类型分类提供辅助监督。在完整测试集上，GRPO使八分类准确率相比基础Qwen2.5-VL-3B模型提高了31.36个百分点。在图像与文本联合输入的情况下，经过训练的Qwen2.5-VL-7B模型实现了八分类宏观平均F1分数……

    arXiv:2612.43436v1 Announce Type: cross  Abstract: Scammers can hide deceptive instructions in images that text-only detectors overlook. We propose GRPO-MMS (GRPO for MultiModal Scam Detection), a framework that combines Group Relative Policy Optimization (GRPO) with a composite reward to detect scams from text, images, or both. We construct MMS-VQA, a multimodal fraud dataset containing 2,086 visual question answering (VQA) instances across eight categories and three input modalities. The test set uses synthetic images from a generator held out during training. The composite reward combines output-format, authenticity, and scene rewards. The scene reward provides auxiliary supervision for classifying fraud types alongside the binary authenticity objective. GRPO improves eight-class accuracy by 31.36 percentage points over the base Qwen2.5-VL-3B model on the full test set. With combined image and text inputs, the trained Qwen2.5-VL-7B model achieves an eight-class macro-averaged F1 sco
    
[^128]: 通过语言校准探索共享情绪几何与跨语言控制

    Exploring Shared Emotion Geometry and Cross-Lingual Control through Language Calibration

    [https://arxiv.org/abs/2612.43431](https://arxiv.org/abs/2612.43431)

    该研究发现多语言模型既共享情绪的相对几何结构、又存在语言特异性偏移，并提出无标签的“语言校准”方法——通过减去各语言情绪方向均值，在十个模型中缩小23%–37%的跨语言探测差距并显著增强跨语言情绪转向控制。

    

    多语言语言模型究竟拥有一个统一的情绪空间，还是每种语言各有一个情绪空间？跨越14种语言和20种情绪的研究表明，答案是两者皆有。各语言在情绪之间的相互关系上是一致的，然而语言身份却解释了情绪方向之间方差的大部分。这种语言效应大部分表现为每种语言特有的偏移量，移除该偏移后，情绪在十个模型中的九个里成为剩余的最大影响因素。减去每种语言的均值——一种我们称之为“语言校准”的已知无标签均值中心化步骤——在全部十个模型中将跨语言探测差距缩小了23%至37%。将该步骤应用于方向集合时，它在我们进行转向操控的全部四个模型中都提升了使用单一英语方向进行转向的因果效应，其中两个模型的提升尤为显著；而若将该方向旋转至目标语言自身的坐标系中，其余弦相似度可达0.97，但几乎不改变模型行为。因此，跨语言情绪控制的改善更多来自于移除（原文摘要在此处截断）

    arXiv:2612.43431v1 Announce Type: cross  Abstract: Does a multilingual language model hold one emotion space or one per language? Across 14 languages and 20 emotions the answer is both. Languages agree on how the emotions relate to one another, yet language identity explains most of the variance among emotion directions. Most of this language effect is a per-language offset, and removing it makes emotion the largest remaining factor in nine of ten models. Subtracting each language's mean, a known label-free mean-centering step that we call Language Calibration (LangCal), closes 23% to 37% of the cross-lingual probing gap in all ten models. Applied to the direction inventory, it raises the causal effect of steering with one English direction in all four models we steer, substantially in two, whereas rotating that direction into the target language's own frame raises their cosine to 0.97 and barely changes behavior. Cross-lingual emotional control therefore improves far more by removing 
    
[^129]: 面向智能体数据分析后选择性推断的耦合重放方法

    Coupled Replay for Selective Inference After Agentic Data Analysis

    [https://arxiv.org/abs/2612.43409](https://arxiv.org/abs/2612.43409)

    提出Coupled Replay方法，利用日志中精确的授权概率设定统一阈值来重放数据智能体的访问权限，将重放运行转化为精确的选择性统计检验，在固定重放预算下比调优基线的检验功效提升约1.79–1.94个百分点。

    

    独立的权限检查可能会使数据智能体所选定的比较难以重现，但在给定该选择的前提下，并不会改变估计效应的零分布。我们探究当重放在不同步骤中请求同一张表时，原始授权能否提高检验的功效。Coupled Replay（耦合重放）利用日志中精确的授权概率抽取一个与首次授权相一致的单阈值，并在每次重放自身的累积访问概率达到该阈值时才授予其访问权限。借助精确的条件采样和已知的重要性权重，我们证明：在选择了相同比较的各次运行中，观测效应的随机化秩在任意固定预算下都能产生一个精确的选择性检验。在留出的QRData与DAEval协变量及高斯结果的设置下，每份报告65次重放时，Coupled Replay相较于调整授权几率的调优对照组，估计的合并检验功效提升了1.79–1.94个百分点。对于所有三个模型，估计…

    arXiv:2612.43409v1 Announce Type: cross  Abstract: An independent permission check can make a data agent's chosen comparison costly to reproduce without changing the null distribution of the estimated effect given that choice. We ask whether the original grant can improve test power when replays request the same table at different steps. Coupled Replay uses the exact grant probabilities in the log to draw one threshold consistent with the first grant and gives each replay access when its own cumulative access probability reaches that threshold. With exact conditional sampling and known importance weights, we prove that the randomized rank of the observed effect among runs selecting the same comparison yields an exact selective test at any fixed budget. At 65 replays per report on held-out QRData and DAEval covariates with Gaussian outcomes, Coupled Replay gained 1.79-1.94 percentage points in estimated pooled power over tuned controls that adjust grant odds. For all three models, estim
    
[^130]: 基于等值查询的数据代理主动规则发现

    Active Rule Discovery for Data Agents via Equality Queries

    [https://arxiv.org/abs/2612.43406](https://arxiv.org/abs/2612.43406)

    提出一种通过等值查询进行主动规则发现的数据代理方法，利用值交换构造持平表对并借助对账服务的隐藏差异信息，检测并纠正所有程序共同的规则误读，在五个初始程序全部失败时将盲通过率提升34.22至52.38个百分点。

    

    数据代理可以生成多个程序来计算业务指标，然而即使所有程序都错误解读了同一条规则，它们的结果仍可能一致。我们探讨当对账服务对报表总额保密、仅透露它们是否匹配时，代理如何检测并从这些错误中学习。我们的代理通过在记录之间交换数值，构造出使每个程序都预测两表总额持平的成对表。如果服务报告总额不相等，代理便将隐藏的差异作为参考，通过测试哪些组合能够抵消差异，来学习交换操作和单字段编辑的相对影响。在基于FDABench2和BIRD-Interact Lite改编的任务上，跨越三个骨干模型，与带重采样的Cubes相比，我们的代理将盲通过率（即全部96次比较均正确）总体提升了0.75至4.40个百分点，而当所有五个初始程序全部失败时提升了34.22至52.38个百分点。对于具有有界整数效应（直至某一规模）的加法规则……

    arXiv:2612.43406v1 Announce Type: new  Abstract: Data agents can generate several programs to compute a business metric, yet the programs may agree even when they all misinterpret the same rule. We ask how an agent can detect and learn from these errors when a reconciliation service keeps report totals confidential and reveals only whether they match. Our agent swaps values between records to construct pairs of tables for which every program predicts a tie. If the service reports unequal totals, the agent uses the hidden difference as a reference and learns the relative effects of swaps and single-field edits by testing which combinations cancel. Across three backbones on tasks adapted from FDABench2 and BIRD-Interact Lite, our agent improves the blind pass rate (all 96 comparisons correct) over Cubes with resampling by 0.75 to 4.40 percentage points overall and by 34.22 to 52.38 points when all five initial programs fail. For additive rules with bounded integer effects up to scale, th
    
[^131]: AraGuard：具有文化意识的阿拉伯语安全对齐数据集与守护模型

    AraGuard: Culturally-Aware Arabic Safety Alignment Dataset and Guard Model

    [https://arxiv.org/abs/2612.43401](https://arxiv.org/abs/2612.43401)

    该论文发布了首个面向阿拉伯语、覆盖多种方言的大规模安全对齐数据集（包含超过18万条有害提示与拒绝回复对），并基于Gemma-4-E4B构建了开源权重的阿拉伯语-英语双语守护模型AraGuard，填补了阿拉伯语内容安全守护领域的空白。

    

    基于大语言模型（LLM）的守护模型正日益成为内容审核和文本安全分类的标准组件。随着LLM的采用和部署持续增长，健壮的守护模型的重要性也在不断提升。然而，无论是在面向安全的数据集还是守护模型方面，阿拉伯语的支持仍然有限。为了填补这一空白，我们发布了一个基于Gemma-4-E4B构建的开源权重双语（阿拉伯语-英语）守护模型。为促进此类模型的训练，我们还推出了首个大规模、覆盖多种方言的阿拉伯语安全训练数据集，包含超过18万条分类有害提示与拒绝回复对。该数据集覆盖现代标准阿拉伯语（MSA）以及多种广泛使用的阿拉伯语方言。数据集使用未经审查和越狱的模型生成，并遵循MLCommons AI安全分类法。此外，我们通过在……上对模型进行训练，进一步扩展了我们的模型。

    arXiv:2612.43401v1 Announce Type: cross  Abstract: LLM based Guard Models are increasingly becoming a standard component for content moderation and text safety classification. As the adoption and deployment of LLMs continue to grow, the importance of robust guard models also increases. However, support for the Arabic language remains limited, both in terms of safety-oriented datasets and guard models. To address this gap, we release an open-weight bilingual (Arabic-English) guard model built on Gemma-4-E4B. To facilitate the training of such models, we also introduce the first large-scale Arabic-focused, dialect-covering safety training dataset, consisting of over 180,000 categorical harmful prompt and refusal-response pairs. The dataset covers Modern Standard Arabic (MSA) as well as multiple widely used Arabic dialects. The dataset is generated using uncensored and jailbroken models and follows the MLCommons AI safety taxonomy. Furthermore, we extend our models by training them on an 
    
[^132]: PhysAdapt：一个生理自适应语言模型框架

    PhysAdapt: A Framework for Physiologically Adaptive Language Models

    [https://arxiv.org/abs/2612.43380](https://arxiv.org/abs/2612.43380)

    PhysAdapt框架通过将生理信号转化为“心理标记”，并借助React（事后反馈估计）与Anticipate（事前反馈预测）两个互补的奖励模型，使语言模型能够根据用户的生理状态自适应地选择回应并从反应中持续优化策略。

    

    大型语言模型（LLM）能够以极其精细的方式进行交流，然而它们无法直接获知自己的交流内容被用户如何感受。生理传感、表征学习和人类偏好学习方面的进展，为让模型对个体更加敏感提供了契机。真正的挑战不仅在于推断用户的心理状态，更在于学会如何结合该状态与用户目标来做出恰当回应。我们提出了PhysAdapt，这是一个兼具概念性与计算性的框架，它利用学习到的生理表征（即“心理标记”，mental tokens）来指导回应生成，并从用户的反应中获取额外的监督信号。该框架的核心是两个互补的奖励模型：React通过学习评分来估计用户接触回应后的反馈；Anticipate则在用户接触之前预测同样的评估结果，其输入包括显式反馈以及React推断出的反馈。二者共同支持自适应的回应选择与策略优化，并且...（原文在此处截断）

    arXiv:2612.43380v1 Announce Type: cross  Abstract: Large language models (LLMs) can communicate with remarkable sophistication, yet have limited direct access to how their communication is experienced. Advances in physiological sensing, representation learning and human preference learning offer an opportunity to make them more sensitive to individuals. The challenge is not simply to infer a user's mental state, but to learn how to respond in light of that state and the user's goals. We propose PhysAdapt, a conceptual and computational framework using learned physiological representations, or mental tokens, to inform responses and derive additional supervision from reactions. At its core are two complementary reward models: React learns from ratings to estimate feedback after exposure; Anticipate predicts the same evaluations before exposure, using explicit and React-inferred feedback. Together they support adaptive response selection and policy optimization, with the possibility of co
    
[^133]: EffConf：面向大语言模型的高效置信度校准

    EffConf: Efficient Confidence Calibration for Large Language Models

    [https://arxiv.org/abs/2612.43378](https://arxiv.org/abs/2612.43378)

    提出EffConf高效校准框架，通过利用LLM生成置信度标记时的信号（白盒模型的logit向量或隐藏状态、API模型返回的对数概率），以几乎零额外开销实现对白盒和黑盒大语言模型的置信度校准。

    

    使大语言模型（LLM）能够准确地表达对其答案的置信度，对于可靠的决策制定至关重要，然而当前的LLM经常对错误的答案表达出过高的置信度。置信度校准旨在解决这种不匹配问题，但一个实用的校准器还应当具备两个特性：（1）高效，即为每次查询增加的开销可以忽略不计；（2）广泛适用于白盒和黑盒LLM，因为许多最强大的模型只能通过API访问。现有的校准方法无法同时满足这些特性：它们要么需要对LLM进行探测或微调（这要求白盒访问权限），要么依赖每次查询进行多次推理。我们提出了EffConf，一个高效的校准框架，它利用在LLM生成其言语化置信度标记时提取的信号：对于白盒LLM，使用置信度logit向量或隐藏状态；对于只能通过API访问的模型，则使用API返回的置信度对数概率向量。

    arXiv:2612.43378v1 Announce Type: new  Abstract: Enabling large language models (LLMs) to accurately express confidence in their answers is essential for reliable decision-making, yet current LLMs often verbalize high confidence in incorrect answers. Confidence calibration aims to address this mismatch, but a practical calibrator should also be (1) efficient, adding negligible cost to every query, and (2) broadly applicable to both white-box and black-box LLMs, since many of the most capable models are accessible only through APIs. Existing calibration methods do not jointly satisfy these properties: they either probe or fine-tune the LLM, which requires white-box access, or rely on multiple inference passes per query. We propose EffConf, an efficient calibration framework that leverages signals extracted when the LLM generates its verbalized confidence token: the confidence logit vector or hidden state for white-box LLMs, and the confidence log-probability vector returned by APIs for 
    
[^134]: 忽略之前的分数：大语言模型提示注入与越狱评估中的测量误差

    Ignore Previous Scores: Measurement Error in Prompt-Injection and Jailbreak Evaluations of LLMs

    [https://arxiv.org/abs/2612.43355](https://arxiv.org/abs/2612.43355)

    该研究首次将大语言模型安全评估视为测量过程并运用测量系统分析方法，发现提示注入与越狱评估中的测量误差占研究变异的77%-81%，远超30%的工业验收限值，其中评判者选择是越狱评估的主要误差来源（同一响应的ASR报告值在18%-61%之间大幅波动）。

    

    攻击成功率（ASR）是越狱与提示注入研究中的核心指标，然而它往往仅依赖单一评判者、每种攻击的单一表述以及单次采样运行。我们将安全评估视为一个测量过程，应用测量系统分析（“Gage R&R”）和概化理论，将被测系统（模型、防御、攻击）作为被测对象。在对四个参数量为0.5-3.8B的开源模型进行的交叉研究（共10,800次生成）中，测量系统在两项任务上均未通过工业验收限值：越狱任务中测量误差占研究变异的77%，提示注入任务中占81%，而验收限值为30%。误差来源因任务而异。对于越狱，误差来源是评判者的选择：在完全相同的模型响应上，四个评判者报告的ASR从18%到61%不等；而在人工标注的响应上，其中一个评判者漏掉了四分之三的成功攻击。对于提示注入，金丝雀字符串使得（原文摘要在此处被截断）

    arXiv:2612.43355v1 Announce Type: cross  Abstract: Attack success rate (ASR) is the headline number of jailbreak and prompt-injection research, yet it often rests on one judge, one wording of each attack and one sampling run. We treat a security evaluation as a measurement process and apply measurement-systems analysis ("Gage R&R") and generalizability theory, with the system under test (model, defense, attack) as the measured part. In crossed studies of four open models of 0.5-3.8B parameters (10,800 generations), the measurement system fails the industrial acceptance limit in both tasks: measurement error is 77% of the study variation for jailbreak and 81% for prompt injection, against a limit of 30%. The source of error depends on the task. For jailbreak it is the choice of judge: on identical responses, four judges report ASRs from 18% to 61%, and on human-labeled responses one of them misses three quarters of the successful attacks. For prompt injection, where a canary string make
    
[^135]: 视觉反馈是纠正指代对象还是精修边界框？视觉语言模型二次定位的匹配测试

    Does Visual Feedback Correct the Referent or Refine the Box? Matched Tests of Second-Pass Grounding in Vision-Language Models

    [https://arxiv.org/abs/2612.43296](https://arxiv.org/abs/2612.43296)

    该研究通过匹配的第二轮对照实验发现，视觉反馈对视觉语言模型定位错误的修复机制因模型和坐标约定而异——Gemini 3 Flash 主要通过更换指代对象来纠错，GPT 5.1 则主要围绕同一对象精修边界框，且仅凭准确率无法区分这两种变化。

    

    看到自己的第一个边界框，会促使模型更换所指的对象，还是精修边界框本身？我们在 Talk2Car 数据集上测试了五个多模态模型，并使用 RefCOCOg 进行迁移测试和对比测试。仅坐标表示方式本身就能使准确率变化高达 70 个百分点。我们缓存模型的第一次回答，并在匹配的第二轮对话中改变视觉证据。对于 Talk2Car 上的 Gemini 3 Flash，展示其自身的边界框或展示无标注的干净图像，两者准确率在预先注册的两个百分点误差范围内等效。然而，这两种条件修复的是不同的样例。在两个模型评判者意见一致的情况下，Gemini 的大多数修复涉及指代对象的更换。GPT 5.1 在使用像素坐标的四次验证运行中平均提升 1.4 个百分点，而在一次使用归一化坐标的运行中提升 6.6 个百分点。在使用像素坐标的大多数经审计的修复中，模型是围绕同一对象调整边界框。固定的边界框扩张操作解释了部分提升。仅凭准确率无法识别到底发生了什么变化。

    arXiv:2612.43296v1 Announce Type: cross  Abstract: Does seeing its first bounding box prompt a model to change objects or refine the box? We test five multimodal models on Talk2Car and use RefCOCOg for transfer and contrastive tests. Coordinate conventions alone change accuracy by up to 70 percentage points. We cache the first answer and vary visual evidence on matched second turns. For Gemini 3 Flash on Talk2Car, showing its own box or a clean image yields equivalent accuracy within the preregistered margin of two percentage points. Yet the conditions fix different examples. Where two model judges agree, most Gemini fixes involve a change of referent. GPT 5.1 gains 1.4 points on average across four validation runs with pixel coordinates and 6.6 points in one run with normalized coordinates. Most audited fixes with pixel coordinates adjust the box around the same object. A fixed dilation explains part of the gain. Accuracy alone cannot identify what changed.
    
[^136]: 关键之处的共识：决策边界处的LLM评判者效度

    Agreement Where It Counts: LLM Judge Validity at the Decision Boundary

    [https://arxiv.org/abs/2612.43286](https://arxiv.org/abs/2612.43286)

    该论文揭示，LLM评判者常用的总体一致性指标无法反映其在决策边界附近的真实可靠性——在难判定的临界案例上一致率大幅下降，且平局处理和阈值校准均无法消除这一差距。

    

    LLM评判者（LLM judges）通常通过与人类评分的总体一致性（aggregate agreement）来进行验证，随后被用于做出偏好或通过/不通过的判定。我们探究的是：总体一致性是否能够刻画决策边界附近的性能表现。在六个评判模型和两个公开数据集（MT-Bench和HelpSteer2）上，对于在评判执行之前预先定义的势均力敌的难判定案例（close calls），一致性始终显著更低：在MT-Bench上低47-51个百分点，在HelpSteer2上低12-15个百分点。MT-Bench上的差距在很大程度上反映了平局处理问题：评判者明确给出的平局判定相对汇总的人类平局标签具有83-93%的精确率，但召回率仅为9-14%。在至少拥有三个人类投票的项目中，即使同时排除人类和评判者的平局，一致性差距仍保持在12-18个百分点。在HelpSteer2上，评判者给出的分数整体低于人类，但在使用保留集进行阈值校准后，仍有11-17个百分点的差距。对于相邻的人类评分（2与3）之间的区分，AUC仅为0.58-0.62，而在明显案例上则达到0.83-0.87。

    arXiv:2612.43286v1 Announce Type: cross  Abstract: LLM judges are often validated using aggregate agreement with human ratings and then used to make preference or pass/fail decisions. We ask whether aggregate agreement characterizes performance near the decision boundary. Across six judges and two public datasets, MT-Bench and HelpSteer2, agreement is consistently lower on close calls defined before judge execution: by 47-51 percentage points on MT-Bench and 12-15 points on HelpSteer2. Much of the MT-Bench gap reflects tie handling. Explicit judge ties have 83-93% precision but only 9-14% recall against aggregated human tie labels. Among items with at least three human votes, the agreement gap remains 12-18 points when both human and judge ties are excluded. On HelpSteer2, judges assign lower scores than humans, yet a gap of 11-17 points remains after held-out threshold calibration. AUC is 0.58-0.62 for adjacent human scores 2 versus 3, compared with 0.83-0.87 for clear cases. These fi
    
[^137]: 在海量游戏中评估实时通用游戏智能体

    Evaluating Real-Time Generalist Gaming Agents Across a Massive Number of Games

    [https://arxiv.org/abs/2612.43281](https://arxiv.org/abs/2612.43281)

    该论文提出了通用游戏智能体（GG Agents）基准——从私有池的10,000多款游戏中精选出跨10余种类型的100款最难实时游戏并保密其身份以防止训练数据污染，用于评估智能体在持续学习中的实时控制与推理能力。

    

    智能体正在快速获得执行具身化、现实世界任务的能力，在这些任务中它们必须实时行动，并将过往经验迁移应用于陌生环境。电子游戏提供了一个具有挑战性、由人工精选的环境套件。目前的游戏基准使用的是流行游戏，这使得与前沿模型训练数据的重叠程度难以确定。我们提出了通用游戏智能体（GG Agents），这是一个实时持续学习基准，由跨越10多个游戏类型的100个实时游戏组成。这些游戏是从一个私有精选的超过10,000个游戏的池子中选出的每个类型中最难的游戏，我们对其确切身份保密以防止数据污染，从而将广泛的任务多样性与该多样性中最难的任务相结合。单个智能体在获得简短描述以及键盘和鼠标输入的情况下，依次玩一系列实时游戏。智能体必须在实时控制与推理之间进行隐式平衡。

    arXiv:2612.43281v1 Announce Type: cross  Abstract: Agents are rapidly acquiring capabilities towards embodied, real-world tasks where they must act in real-time, leveraging past experience towards use in unfamiliar environments. Video games provide a challenging, human-curated suite of environments. Current gaming benchmarks use popular games, which makes the amount of overlap with frontier models' training data unclear. We introduce Generalist Gaming Agents (GG Agents), a real-time continual learning benchmark consisting of 100 real-time games across more than 10 genres. These games were selected as the hardest games from each genre from a privately curated pool of over 10,000 games whose exact identities we keep private to prevent contamination, combining broad task diversity with the hardest tasks within that diversity. One agent plays a sequence of real-time games given a brief description and keyboard and mouse input. Agents must implicitly balance real-time control and reasoning 
    
[^138]: 面向企业文档的俄语模型后训练：实验、技能迁移及与 T-Pro 2.0 的对比

    Post-Training a Russian-Language Model for Corporate Documents: Experiments, Skill Transfer, and a Comparison with T-Pro 2.0

    [https://arxiv.org/abs/2612.43270](https://arxiv.org/abs/2612.43270)

    该研究通过对 Qwen3-32B 进行两阶段后训练，构建了面向俄语企业文档处理的模型 Globus，其在15项应用指标上全面超越了 T-Pro 2.0，并强调了基于内部验证集选模与语料库重建对效果提升的关键作用。

    

    arXiv:2612.43270v1 公告类型：new 摘要：在两个月的时间里，我们对 Qwen3-32B 进行了适配，使其能够处理俄语企业文档。在10月的训练中，教师模型与学生模型输出分布之间的 Kullback-Leibler (KL) 散度从第50步到第17,235步下降了57%。在同一时期，LegalBench-RU 上的平均得分和 MultiQ 上的 F₁ 分数均有所下降。11月，我们重建了语料库，并开始基于内部验证集上的表现来选择模型。我们在包含823个任务的最终测试中，将 Globus 与其他三个模型进行了对比。在682个公开任务和128个内部任务上，Globus 在全部15项应用指标上都优于 T-Pro 2.0。在 LIBRA Mini 上，Globus 在100个任务中取得了92个精确匹配，而 T-Pro 为75个。在 DocBench 上，Globus 的全规则 F₁ 为69.04%，T-Pro 为43.83%。在 LegalBench-RU 上，两者的平均得分分别为59.01%和55.70%。在各次对比共用的13个 Ru Arena Hard 提示上，评审模型有10次选择了 T-Pro……

    arXiv:2612.43270v1 Announce Type: new  Abstract: Over two months, we adapted Qwen3-32B to work with Russian-language corporate documents. In the October training run, the Kullback-Leibler (KL) divergence between the output distributions of the teacher and student fell by 57% from step 50 to step 17,235. Over the same period, the mean score on LegalBench-RU and $F_1$ on MultiQ both declined. In November, we rebuilt the corpus and began selecting models based on performance on an internal validation set. We compared Globus with three other models on a final test of 823 tasks. Across 682 public and 128 internal tasks, Globus outperformed T-Pro 2.0 on all 15 applied metrics. On LIBRA Mini, Globus achieved 92 exact matches out of 100, compared with 75 for T-Pro. On DocBench, full-rule $F_1$ was 69.04% for Globus and 43.83% for T-Pro. On LegalBench-RU, their mean scores were 59.01% and 55.70%, respectively. On the 13 Ru Arena Hard prompts shared across comparisons, the judge chose T-Pro 10 t
    
[^139]: CHCL：一种跨异构任务的跨模态持续学习框架

    CHCL: A Cross-Modal Framework for Continual Learning Across Heterogeneous Tasks

    [https://arxiv.org/abs/2612.43227](https://arxiv.org/abs/2612.43227)

    提出CHCL专家混合框架，通过任务感知的LoRA专家池解决模型在从纯文本到多模态输入、从句子级分类到词元级结构化输出的异构任务序列中持续学习而不遗忘的问题。

    

    持续学习已成为一个重要的研究方向，它使模型能够在适应新任务的同时不遗忘先前学到的知识。尽管已取得显著进展，现有研究通常假设同构的模态配置和统一的预测接口。这忽略了一个实际场景：模型需要依次学习从纯文本输入过渡到多模态输入的任务，且这些任务的输出形式各不相同，从句子级分类到词元级结构化预测。我们研究了这种异构任务增量学习设置，并提出CHCL（跨模态异构持续学习），这是一个在模态和预测接口不断变化条件下的专家混合持续学习框架。它包含两个关键组件：（1）任务感知专家混合，这是一个固定容量的LoRA专家池，具有任务感知路由和Top-K专家冻结机制，可保存并复用知识……

    arXiv:2612.43227v1 Announce Type: cross  Abstract: Continual learning has emerged as a critical research direction, enabling models to adapt to new tasks without forgetting previously acquired knowledge. While notable progress has been made, existing studies typically assume both a homogeneous modality configuration and a uniform prediction interface. This overlooks a practical scenario where models must sequentially learn tasks that transition from text-only to multimodal inputs and expose different outputs, from sentence-level classification to token-level structured prediction. We study this heterogeneous task-incremental setting and propose CHCL (Cross-Modal Heterogeneous Continual Learning), a mixture-of-experts framework for continual learning under changing modalities and prediction interfaces. It comprises two key components: (1) Task-Aware Mixture-of-Experts, a fixed-capacity LoRA expert pool with task-aware routing and Top-K expert freezing, which preserves and reuses knowled
    
[^140]: 跨两个模型家族的手写识别中词级与行级一致性研究

    Word and Line Consistency in Handwriting Recognition Across Two Model Families

    [https://arxiv.org/abs/2612.43198](https://arxiv.org/abs/2612.43198)

    该论文通过在相同图像上对比“单独识别手写单词”与“识别整行文本中的该单词”两种请求，首次系统量化了视觉语言模型手写识别中的词级与行级转录不一致性，发现Qwen3-VL在改动拼写上不一致率高出约30-40个百分点，而Gemini Helium则保持一致。

    

    识别器在单独转录一个手写单词与转录包含该单词的整行文本时，是否会以相同的方式拼写它？我们在相同的标注图像上比较了这两种请求。在100组新生成的英文行对上，Qwen3-VL 在改动拼写（非标准拼写）上比标准拼写更频繁地出现不一致：在94对和91对合格样本中，4B模型差异达42.6个百分点，8B模型为31.9个百分点。在合格的改动图像上，跨请求的不一致与改述之间不一致的差值，Qwen为34.9和39.0个百分点，而Gemini Helium为-0.3。在无已知目标位置的情况下，当相同转录获得相同token选择时，Qwen在所有改动图像上的平均超出量至少为28.3和29.7个百分点。我们以提供给手写生成器的拼写为基准测量准确率。对于两个Qwen检查点，用提取的单词替换行级读数提高了改动行的精确匹配率，但降低了标准行的精确匹配率。在……（原文摘要在此处截断）

    arXiv:2612.43198v1 Announce Type: cross  Abstract: Does a recognizer spell a handwritten word the same way when transcribing the word alone and the entire line? We compared these requests on identical marked images. On 100 new pairs of generated English lines, Qwen3-VL disagreed more often on altered than standard spellings, by 42.6 percentage points at 4B and 31.9 at 8B among 94 and 91 eligible pairs. On eligible altered images, the difference between disagreement across requests and disagreement among paraphrases was 34.9 and 39.0 points for Qwen and -0.3 for Gemini Helium. Without a known target position, the mean excess on all altered images was at least 28.3 and 29.7 points for Qwen when identical transcripts receive identical token selections. We measured accuracy against the spelling supplied to the handwriting generator. For both Qwen checkpoints, replacing the line reading with the extracted word increased exact matches on altered lines but reduced them on standard lines. On s
    
[^141]: FakeWorldEval400：一个基于契约的语言智能体多用户协调能力评估基准

    FakeWorldEval400: A Contract-Grounded Benchmark for Evaluating Multi-User Coordination in Language Agents

    [https://arxiv.org/abs/2612.43175](https://arxiv.org/abs/2612.43175)

    该论文提出了包含 400 个任务、基于契约的基准 FakeWorldEval400，通过目标、范围、权限、来源、时间五个协调维度以及确定性契约检查与语义判断相结合的混合评估协议，严格评估语言智能体的多用户协调能力。

    

    语言智能体越来越多地在涉及多用户、多会话和权限不断变化的工作流程中运行，这使得可靠的协调变得至关重要。然而，仅凭任务完成度和回复质量，无法判断智能体是否面向正确的接收者、是否遵守信息披露边界，以及是否遵循当前的权限和证据。为应对这一评估挑战，我们提出了 FakeWorldEval400，一个基于契约（contract-grounded）的语言智能体多用户协调评估基准。该基准包含 400 个人工编写的任务，涵盖 22 个工作流家族，并沿五个维度形式化了协调要求：目标、范围、权限、来源和时间。我们开发了一个与具体架构无关的动作接口，以及一种混合评估协议，将确定性的契约检查与准则级语义判断相结合，从而实现严格的成功评估和基于执行轨迹的失败定位。

    arXiv:2612.43175v1 Announce Type: cross  Abstract: Language agents increasingly operate in workflows involving multiple users, sessions, and evolving permissions, making reliable coordination essential. However, task completion and response quality alone cannot establish whether an agent addresses the correct recipient, respects disclosure boundaries, and follows current authority and evidence. To address this evaluation challenge, we introduce FakeWorldEval400, a contract-grounded benchmark for evaluating multi-user coordination in language agents. The benchmark comprises 400 manually authored tasks across 22 workflow families and formalizes coordination requirements along five axes: target, scope, authority, source, and time. We develop an architecture-agnostic action interface and a hybrid evaluation protocol that combines deterministic contract checks with criterion-level semantic judgments, enabling strict success assessment and trace-based failure localization. Experiments with f
    
[^142]: 反馈基准：根据用户公开发表的言论对产品进行排名

    Feedback Bench: Ranking Products by What Their Users Say in Public

    [https://arxiv.org/abs/2612.43166](https://arxiv.org/abs/2612.43166)

    提出 Feedback Bench 方法，通过收集 Reddit、X、YouTube 等平台上 181 万条关于 15 个编程智能体和 13 个个人智能体的真实公开用户反馈，实现基于长期实际使用体验的 AI 产品排名。

    

    受控测试和简短的专家评论很少能记录付费购买产品并依赖其数月的真实体验，而主动征询的评分只能覆盖被询问到的用户。用户们会周复一周地在公开平台上写下这些体验。我们提出了 Feedback Bench，一种从自然产生的公开反馈中对某一类别的产品进行排名的方法，及其首次应用场景：AI 产品领域——在该领域中，受控基准测试主导着评估。本文报告的构建版本涵盖 16 周时间，包含来自 Reddit、X、YouTube、应用商店和评论网站的 181 万条“帖子-产品”配对数据，涉及 15 个编程智能体和 13 个个人智能体。一个大语言模型根据从该类别自身帖子中归纳出的产品机制编码手册对每个帖子进行标注；第二遍处理则只允许作者基于自身使用所表达的立场计入评分。分析单元是“用户-周”。每个产品获得两项度量指标：受欢迎程度，即按近期加权的独立账号对数份额……（原文摘要在此处截断）

    arXiv:2612.43166v1 Announce Type: cross  Abstract: Controlled tests and short expert reviews record little of what it is like to pay for a product and depend on it for months, and solicited ratings reach only the users who are asked. Users write about that in public, week after week. We present Feedback Bench, a method that ranks the products of a category from organic public feedback, and its first application: AI products, where controlled benchmarks dominate evaluation. The build reported here covers 16 weeks and holds 1.81 million post-product pairs about 15 coding agents and 13 personal agents from Reddit, X, YouTube, app stores and review sites. A large language model labels each post against a codebook of product mechanisms induced from the category's own posts; a second pass lets only stances from the author's own use count as ratings. The unit of analysis is the user-week. Each product gets two measures: popularity, the log share of recency-weighted distinct accounts that disc
    
[^143]: 超越Top-K：面向长视频注意力的自适应时空摘要

    Beyond Top-K: Adaptive Spatiotemporal Summaries for Long-Video Attention

    [https://arxiv.org/abs/2612.43154](https://arxiv.org/abs/2612.43154)

    该论文提出超越传统Top-K稀疏注意力的方法：按内容检索关键token，并让每个查询自适应地将其余key在时空上划分为单元、用质心摘要近似每个单元，该近似在理论上最小化与稠密注意力的反向KL散度，使长视频注意力近似误差降低约19.5倍。

    

    将一段640 x 384的视频从一分钟延长到两分钟，会使我们模型中每层每个头的query-key对数量从18.9亿增加到75.1亿，其中37.5亿对跨越了一分钟的边界。当最终求和中只有一小部分对能获得单独的分数时，我们能在多大程度上重现稠密注意力？我们为每个采样的query对所有86,640个key进行排序，仅保留前3,072个key时，归一化均方误差（NMSE）为0.15878；在保持该选择不变的情况下，对其余key添加256个摘要，可将NMSE降至0.00816，改进达19.5倍。使用512个单独key和256个摘要时，NMSE为0.03058。我们按内容检索单独的key，并让每个query在空间和时间维度上对其余key进行划分。对于固定划分，我们的质心近似在每格内均匀分布的分布族中，最小化了与稠密注意力之间的反向KL散度。在另一段两分钟的录像上，均衡平坦（摘要在此处截断）。

    arXiv:2612.43154v1 Announce Type: cross  Abstract: Extending a 640 x 384 video from one minute to two increases the number of query-key pairs per head per layer from 1.89 billion to 7.51 billion in our model. Of these, 3.75 billion cross the one-minute boundary. How closely can we reproduce dense attention when only a fraction of the pairs receive individual scores in the final sum? We rank all 86,640 keys for each sampled query. Keeping only the top 3,072 gives a normalized mean squared error (NMSE) of 0.15878. Holding that selection fixed and adding 256 summaries of the remaining keys reduces NMSE to 0.00816, a factor of 19.5. With 512 individual keys and 256 summaries, NMSE is 0.03058. We retrieve individual keys by content and let each query partition the remaining keys in space and time. For a fixed partition, our centroid approximation minimizes reverse KL divergence to dense attention among distributions uniform within each cell. On a separate two-minute recording, balanced flat
    
[^144]: 以何种标准衡量“人类”？AI人性化工具如何实现类人写作

    "Human" by What Standard? How AI Humanizers Enact Human-Like Writing

    [https://arxiv.org/abs/2612.43079](https://arxiv.org/abs/2612.43079)

    该研究通过七种英语变体和四种AI干预程度的输入文本，检验了四种流行AI人性化工具对文本的实际改动，质疑了“存在单一特征集使文本显得‘人类’”这一前提。

    

    随着AI使用日益普及，AI生成的文本越来越受到怀疑，AI人性化工具已成为使写作显得“类人”并规避AI检测器的常用手段。这些工具声称能为文本注入“人类”写作的特征，尽管已有研究考察了它们对抗AI检测器的有效性，但人们对它们究竟对文本做了什么知之甚少。这一点很重要，因为AI人性化工具被广泛使用：它们生成的文本以表面上的“人类写作”身份传播到书面语言中，可能影响人们对人类写作的感知与理解。鉴于人类写作具有广泛的多样性，“存在一组单一特征使文本显得‘人类’”这一前提本身就值得质疑。我们使用来自七种英语变体（如尼日利亚英语、牙买加英语）以及四种AI干预程度（如完全AI生成、AI编辑）的输入文本，检验了四种流行的AI人性化工具的输出。首先，我们

    arXiv:2612.43079v1 Announce Type: new  Abstract: With AI use growing and AI-generated text increasingly met with suspicion, AI humanizers have become a common way to make writing appear "human-like" and evade AI detectors. These tools claim to bring characteristics of "human" writing to text, and while prior work has studied their effectiveness against AI detectors, little is known about what they actually do to text. This matters because AI humanizers are widely used: text they produce propagates into written language as ostensibly human writing, which may influence how human writing is perceived or understood. Given the broad diversity of human writing, the premise that there is a single set of characteristics that makes text appear "human" is questionable. We examine the outputs of four popular AI humanizers using input texts from seven varieties of English (e.g., Nigerian English, Jamaican English) and four levels of AI intervention (e.g., fully AI-generated, AI-edited). First, we 
    
[^145]: RWKV模型是否经由英语进行转换？一项经过校准的因果研究

    Do RWKV Models Pivot Through English? A Calibrated and Causal Study

    [https://arxiv.org/abs/2612.43057](https://arxiv.org/abs/2612.43057)

    本研究通过校准的潜在表示分析与因果消融实验证明，RWKV等线性RNN模型在多语言事实检索中并不以英语作为中间枢轴表示，表面上观察到的“英语枢轴”现象实为读出校准不良和子词词表特性所造成的假象。

    

    基于Transformer的大语言模型（LLM）通过中间英语表示来处理非英语输入，这引发了关于多语言场景下可解释性与模型偏见的疑问。目前尚不清楚这一现象是否也适用于线性RNN。我们在来自mLAMA数据集、涵盖五种语言的N=4,000个事实样本上，对RWKV-6（1.6B、3B）、RWKV-7（1.5B、2.9B）和Gemma-2-2B进行了事实召回测试。我们采用应用于Raw Logit Lens、Jacobian Lens（J-Lens）和Tuned Lens的校准边界点互信息（PMI）方法，进行偏差校正后的潜在表示分析。在因果分析方面，我们使用结合Gram-Schmidt正交化的残差流消融实验。我们发现，以提示语言检索事实并不需要英语特定的表示。更重要的是，所观察到的表面上的“英语枢轴”现象可以归因于糟糕的读出校准以及子词词表的特性。此外，随着模型……（摘要原文在此处截断）

    arXiv:2612.43057v1 Announce Type: cross  Abstract: Transformer-based Large Language Models (LLMs) process non-English inputs through an intermediate English representation, raising questions about explainability and model bias in multilingual settings. It is unclear if this phenomenon also applies to linear RNNs. We test RWKV-6 (1.6B, 3B), RWKV-7 (1.5B, 2.9B), and Gemma-2-2B for factual recall on N=4,000 facts from the mLAMA dataset across five languages. We perform bias-adjusted latent representation analysis using Calibrated Boundary Pointwise Mutual Information (PMI) applied to Raw Logit Lens, Jacobian Lens (J-Lens), and Tuned Lens. For causal analysis, we use residual stream ablations with Gram-Schmidt orthogonalization. We find that an English-specific representation is not necessary to retrieve facts in the prompt language. Importantly, the apparent English pivot observed can be attributed to poor readout calibration and properties of the subword vocabulary. Furthermore, as model
    
[^146]: 小向量，大失真：为什么嵌入压缩会翻转基准测试所遗漏的细粒度决策

    Small Vectors, Lost Meaning: Why Embedding Compression Reverses Fine-Grained Decisions that Benchmarks Miss

    [https://arxiv.org/abs/2612.43014](https://arxiv.org/abs/2612.43014)

    该论文揭示嵌入压缩虽在基准测试上几乎无损，却会翻转多达30%的细粒度语义决策（如否定判断），原因在于细粒度决策所依赖的间隔比粗粒度任务小10-100倍，是现有基准无法检测的隐性语义损伤。

    

    嵌入索引通常通过截断和量化来压缩，其合理性往往由基准测试中的微小性能损失来论证。我们追问：基准测试是否掩盖了对细粒度语义的损害？在57种压缩设置下，我们对十个开源与商业编码器，针对否定、排除、否定辖域、数字和反义词等最小对立对进行评分，并将其与得分相同的粗粒度对照组进行对比。结果表明：二值编码保留了97%的基准测试性能，却翻转了30%的查询-文档否定决策，而对照组上最多只有7%，同时粗粒度准确率几乎不变；检索增强大语言模型的回答中也有八分之一因此发生改变。细粒度决策所依赖的决策间隔比粗粒度决策小10到100倍。编码的几何结构解释了哪些决策会翻转：符号编码度量角度，压缩了中等相似文本（如查询与文档）之间的差距，而标量编码则舍去了近乎相同的文本之间不共享的细微差异。

    arXiv:2612.43014v1 Announce Type: cross  Abstract: Embedding indexes are shrunk by truncation and quantization, justified by small benchmark losses. We ask whether benchmarks hide damage to fine-grained meaning. We score minimal pairs for negation, exclusion, negation scope, numbers and antonyms next to identically scored coarse controls, under 57 compression settings for ten open and commercial encoders. Binary codes keep 97% of benchmark performance yet reverse (flip) 30% of query--document negation decisions, against at most 7% on controls, while accuracy barely moves. One in eight answers of a retrieval-augmented LLM changes too. Fine-grained decisions are based on margins 10--100 times smaller than coarse ones. The geometry of the codes explains which decisions flip: sign codes measure angles, shrinking the gaps between moderately similar texts such as queries and documents, while scalar codes round away differences that near-identical texts do not share. Without fitting any param
    
[^147]: HAPC：面向查询无关KV缓存压缩的历史感知探针校正

    HAPC: History-Aware Probe Correction for Query-Agnostic KV Cache Compression

    [https://arxiv.org/abs/2612.42997](https://arxiv.org/abs/2612.42997)

    提出HAPC——一种无需训练的历史感知探针校正方法，通过在压缩前用通用探针问题读取文档，修正查询无关KV缓存压缩中记忆分配失准的问题，避免注意力头资源被少数复制文本的头占据。

    

    大语言模型越来越多地需要针对同一篇长文档（如报告、代码库或聊天历史）回答许多问题。为此，模型会保留文档的内部记忆，即键值（KV）缓存，该缓存随文档增大而增长，可能占用数GB的GPU显存。将缓存压缩一次并为每个问题重复使用可以节省内存，但这迫使人们做出艰难抉择：在还不知道任何问题的情况下就要决定保留什么。现有方法使用替代性目标来做这一选择，例如模型能多好地重建文档，而不是模型能多好地回答关于文档的问题。我们证明这一选择常常是失准的：在我们测试中最强的此类方法KVzip，将其记忆集中在少数几个负责复制文本的注意力头上，而使许多其他注意力头几乎为空。我们提出了HAPC（历史感知探针校正），这是一种简单的、无需训练的修复方法。在压缩之前，模型用五个通用的问题……阅读文档（摘要原文在此处被截断）

    arXiv:2612.42997v1 Announce Type: cross  Abstract: Large language models increasingly answer many questions about the same long document, such as a report, a codebase or a chat history. To do so, they keep an internal memory of the document, the key-value (KV) cache, which grows with the document and can take gigabytes of GPU memory. Compressing this cache once and reusing it for every question saves memory, but it forces a hard choice: what to keep, before any question is known. Current methods make this choice with stand-in objectives, such as how well the model can reconstruct the document, rather than how well it can answer questions about it. We show that this choice is often miscalibrated: KVzip, the strongest such method in our tests, concentrates its memory on a few attention heads that copy text and leaves many others almost empty. We propose HAPC (History-Aware Probe Correction), a simple, training-free fix. Before compressing, the model reads the document with five generic q
    
[^148]: 智能控制平面：为智能体任务优化每焦耳与每美元的智能产出

    The Intelligence Control Plane: Optimizing Intelligence per Joule and per Dollar for Agentic Tasks

    [https://arxiv.org/abs/2612.42955](https://arxiv.org/abs/2612.42955)

    论文提出“智能控制平面”概念，并证明简单的本地优先升级策略（本地模型优先、失败逐级升级到开源和闭源模型）可在多个智能体基准上以低至53倍的成本实现86.3%的任务完成率。

    

    语言模型推理正转向运行数百轮模型调用的智能体任务，因此部署应当按“完成的任务”而非“单次模型查询”来评估。完成一个任务涉及运行的模型、为其提供服务的中件间以及模型所在的机器。我们将这一决策空间称为智能控制平面，其中的一个具体实例称为智能系统，并在TerminalBench V2.1、SWE-bench Verified、GAIA和Terminal-Bench 4.0上，跨18个模型层级，以美元和焦耳为单位测量完成任务的成本。研究发现，一种简单的结构——本地优先升级——表现强劲：由本地模型尝试每个任务，仅将其观察到的失败进行升级，先升级到自有加速器上的开源权重模型，再升级到提供商模型。在TerminalBench V2.1上，该智能系统将75.1%的任务保留在笔记本电脑上完成，仅将7.6%发送给闭源提供商，并以低53倍的成本达到86.3%的任务完成率。

    arXiv:2612.42955v1 Announce Type: new  Abstract: Language model inference is shifting toward agentic tasks that run for hundreds of model turns, so deployments should be evaluated per completed task rather than per model query. Completing a task spans the models that run, the middleware that serves them, and the machines they run on. We call this decision space the Intelligence Control Plane and one instantiation within it an Intelligence System, and we measure completed-task cost in dollars and joules across 18 model tiers on TerminalBench V2.1, SWE-bench Verified, GAIA, and Terminal-Bench 4.0. We find that a simple structure, local-first escalation, performs strongly: a local model attempts every task, and only its observed failures escalate, first to an open-weight model on owned accelerators and then to a provider model. On TerminalBench V2.1 this Intelligence System keeps 75.1% of tasks on a laptop and sends 7.6% to a closed-source provider, reaching 86.3% at $53\times$ lower cost
    
[^149]: OrderCover：面向提示词组件顺序的结构感知预算化搜索

    OrderCover: Structure-Aware Budgeted Search over Prompt-Component Orders

    [https://arxiv.org/abs/2612.42939](https://arxiv.org/abs/2612.42939)

    OrderCover提出了一种仅依赖排列结构、无需标签或模型分数的固定内容提示词顺序优化方法，通过结构特征覆盖与Kendall距离在预算内搜索候选排列，在10个任务和7个模型上相比原始顺序提升3.35个百分点并恢复82.99%的可用提升空间。

    

    提示词优化通常通过重写指令或选择示例来进行，然而仅重新排列现有组件的顺序，在保持文本内容不变的情况下，也能改变模型的行为。我们形式化了固定内容的提示词顺序优化问题，并提出了OrderCover——一种预算受限的方法，它利用结构特征覆盖度与Kendall距离分离度来筛选候选排列。候选排列的构建仅依赖排列结构本身，无需标签、logits、梯度或模型分数。我们通过在10个任务和7个模型上进行的完整搜索空间分析、保留的应用提示词测试，以及与GEPA和MIPROv2的组合实验来评估OrderCover。在受控测试套件中，OrderCover相比原始Anchor顺序提升了3.35个百分点，恢复了82.99%的Anchor到Oracle之间的可用提升空间，并超过预算匹配的Random方法0.46分；当选择与评估分别在不相交的示例两半上进行时，这些增益分别为2.70分和0.44分。在应用提示词上……（摘要原文在此处截断）

    arXiv:2612.42939v1 Announce Type: new  Abstract: Prompt optimization typically rewrites instructions or selects demonstrations, although reordering existing components can change model behavior while keeping their text fixed. We formulate fixed-content prompt-order optimization and introduce OrderCover, a budgeted method that selects candidate permutations using structural feature coverage and Kendall-distance separation. Candidate construction uses only permutation structure, without labels, logits, gradients, or model scores. We evaluate OrderCover through complete landscapes across 10 tasks and 7 models, held-out application prompts, and composition with GEPA and MIPROv2. In the controlled suite, OrderCover improves the original Anchor by 3.35 percentage points, recovers 82.99% of the available Anchor-to-Oracle headroom, and exceeds budget-matched Random by 0.46 points; with selection and evaluation on disjoint example halves, these gains are 2.70 and 0.44 points. On application pro
    
[^150]: 理解并提升大语言模型在多模态几何证明中的推理可靠性

    Understanding and Improving LLM Reasoning Reliability in Multimodal Geometry Proofs

    [https://arxiv.org/abs/2612.42926](https://arxiv.org/abs/2612.42926)

    该论文通过分析LLM几何证明中反复出现的推理失败模式，提出一个融合多模态接地与符号推理的验证框架，以结构化推理轨迹反馈指导证明修订，显著提升了LLM生成几何证明的准确性与一致性。

    

    大语言模型（LLM）在数学推理方面展现出可观的能力，但由于生成证明中存在的推理失败，其可靠性仍面临挑战。几何证明任务进一步放大了这一挑战，因为它们既需要对图形和文本进行多模态理解，又需要逻辑一致的中间推理。在本工作中，我们首先对大语言模型生成的几何证明进行分析，刻画其中反复出现的推理失败模式，然后开发了一个将多模态接地与符号推理相结合的验证框架。该框架将图形-文本输入转化为有依据的符号表示，执行演绎推理，并提供推理轨迹作为结构化反馈用于证明修订。实验结果表明，大语言模型生成的证明在准确性和一致性方面均得到提升，凸显了面向验证的方法对于实现可靠生成式AI推理的潜力。

    arXiv:2612.42926v1 Announce Type: cross  Abstract: Large language models (LLMs) have shown promising capabilities in mathematical reasoning, yet their reliability remains challenging due to reasoning failures in generated proofs. Geometry proof tasks further amplify this challenge as they require multimodal understanding of diagrams and texts and logically consistent intermediate reasoning. In this work, we first analyze LLM-generated geometry proofs to characterize recurring reasoning failure patterns and then develop a verification framework that integrates multimodal grounding with symbolic reasoning. The framework transforms diagram-text inputs into grounded symbolic representations, performs deductive reasoning, and provides reasoning trajectories as structured feedback for proof revision. Experimental results demonstrate improved accuracy and consistency of LLM-generated proofs, highlighting the potential of verification-oriented approaches for reliable generative AI reasoning.
    
[^151]: 是编辑的功劳还是重跑的运气？分解反思性提示优化中被记录的修复

    Is It the Edit or the Rerun? Decomposing Recorded Repairs in Reflective Prompt Optimization

    [https://arxiv.org/abs/2612.42874](https://arxiv.org/abs/2612.42874)

    该研究提出一种分解框架，将反思性提示优化中的“修复”效应拆分为重跑噪声、接受选择、非目标改进和目标修复，发现至少 45% 的编辑增益仅靠重跑未编辑程序即可重现，揭示了大量记录的修复其实是运行间波动而非编辑本身的作用。

    

    反思性提示优化器利用对失败示例的反馈来编辑程序。一次编辑若能提升此前失败示例的得分，就构成了所谓的“修复”。GEPA 仅当整个小批量上的总分上升时才保留该编辑。来自被接受编辑的示例留下了一个未决问题：修复在多大程度上来自运行间的波动、接受选择，抑或反馈本身。我们将一次修复分解为重跑噪声、接受选择、非目标改进和目标修复四个成分，并使用四种对照实验：重跑未编辑的原始程序、对每个候选编辑进行评分、测试在没有反馈情况下编写的编辑，以及比较看到与未看到失败的编辑。在四个 GEPA 任务中，编辑在所示失败上的增益中被单纯重跑即可重现的最小估计份额为 45%。在两个任务上，重跑增益甚至超过了编辑的增益。在被接受的 IFBench 提案上，未修改的父程序在 52% 的重跑中超过了其记录的分数。

    arXiv:2612.42874v1 Announce Type: cross  Abstract: Reflective prompt optimizers use feedback on failed examples to edit a program. An edit can raise the score on a previously failed example, a trigger repair. GEPA retains an edit only if the total score rises across the minibatch. Examples from accepted edits leave open how much of a repair comes from run-to-run variation, selection, or the feedback itself. We decompose a repair into rerun noise, acceptance selection, non-targeted improvement, and targeted repair, using four controls: rerunning the unedited program, scoring every proposed edit, testing edits written without feedback, and comparing edits that did and did not see a failure. Across four GEPA tasks, the smallest estimated share of edits' gain on shown failures reproduced by a rerun was 45%. On two tasks the rerun gain exceeded the edits' gain. On accepted IFBench proposals, the unchanged parent exceeds its recorded score in 52% of reruns. With one task model, edits also im
    
[^152]: 配对、冻结、校正：用少量参考标签审计模型更新

    Pair, Freeze, Correct: Auditing Model Updates with Few Reference Labels

    [https://arxiv.org/abs/2612.42867](https://arxiv.org/abs/2612.42867)

    提出pair-freeze-correct方法：通过按代理判定变化对模型新旧版本的响应配对进行分层，用LLM裁判置信度分配少量参考标签并校正全总体代理变化，同时借助历史审计标签提升精度，从而以极少参考标签高效审计模型更新。

    

    评估一次模型更新意味着估计新旧版本之间的性能变化。参考标签成本高昂，因此只有一个小样本会获得参考标签，而廉价的代理则为所有响应打分。将单系统方法分别应用于每个版本再相减估计值，会分割预算，并忽略了两个版本回答的是相同提示这一事实。配对估计器利用了这种相关性，但留下了一个未解决的问题：应该为哪些配对打标签。我们提出pair-freeze-correct方法：它按代理判定变化对来自两个版本的响应配对进行分层，然后用随机抽样配对的参考标签来校正全总体的代理变化。遵循StratPPI，我们使用LLM裁判的置信度在层之间分配标签，以估计各层的变异性。在此基础上，我们还利用来自独立提示的历史审计参考标签来提高精度。风险上限权重限制了连续分配的增加……

    arXiv:2612.42867v1 Announce Type: cross  Abstract: Evaluating a model update means estimating the performance change between the old and new versions. Reference labels are costly, so a small sample receives them while a cheap proxy scores all responses. Applying single-system methods separately to each version and subtracting the estimates splits the budget and ignores that both versions answer the same prompts. Paired estimators exploit this dependence but leave open which pairs to label. We propose pair-freeze-correct: it stratifies response pairs from the two versions by proxy verdict change, then corrects the full-population proxy change with reference labels of randomly sampled pairs. Following StratPPI, we allocate labels across strata using an LLM judge's confidence to estimate stratum variability. Building on this, we also use reference labels from a historical audit on independent prompts to improve precision. A risk-capped weight bounds the increase in the continuous allocati
    
[^153]: SAGE-I：面向多向量文档索引的显著性感知、免几何信息压缩方法

    SAGE-I: Salience-Aware, Geometry-Free Compression of Multi-Vector Document Indexes

    [https://arxiv.org/abs/2612.42790](https://arxiv.org/abs/2612.42790)

    SAGE-I提出了一个免几何信息、与查询无关的多向量文档索引压缩框架，通过从MaxSim归因中蒸馏训练轻量级显著性预测头来识别重要补丁，从而大幅降低迟交互视觉文档检索的索引与检索成本。

    

    诸如ColPali等迟交互视觉-语言检索器通过使用数百个补丁级向量来表示每个页面，实现了强大的视觉文档检索能力。然而，这种细粒度的表示使得索引构建和查询时打分的成本显著增加，而现有的压缩方法往往依赖于骨干网络微调或基于注意力的代理方法，这些方法与检索目标并不直接对齐。我们提出了SAGE-I，一个事后性的、与查询无关的迟交互文档索引压缩框架。SAGE-I由两个模块化组件构成。首先，一个轻量级的显著性预测头在冻结的骨干网络上进行训练，用于预测从MaxSim归因中蒸馏得到的补丁重要性，直接针对推理时所使用的检索操作。其次，一系列带预算约束的选择算子利用这些显著性分数，它们的区别仅在于对页面几何信息的利用程度不同，从局部空间约束到……

    arXiv:2612.42790v1 Announce Type: cross  Abstract: Late-interaction vision-language retrievers such as ColPali achieve strong visual document retrieval by representing each page with hundreds of patch-level vectors. This fine-grained representation, however, makes indexing and query-time scoring substantially more expensive, while existing compression methods often rely on backbone fine-tuning or attention-based proxies that are not directly aligned with the retrieval objective. We present SAGE-I, a post-hoc, query-agnostic framework for compressing late-interaction document indexes. SAGE-I consists of two modular components. First, a lightweight salience head is trained on a frozen backbone to predict patch importance distilled from MaxSim attribution, directly targeting the retrieval operation used at inference time. Second, a family of budgeted selection operators uses these salience scores while varying only in how much page geometry they exploit, from local spatial constraints to 
    
[^154]: 基于教学知识规划的题库级问题生成统一框架

    A Unified Framework for Bank-Level Question Generation via Pedagogical Knowledge Planning

    [https://arxiv.org/abs/2612.42781](https://arxiv.org/abs/2612.42781)

    该论文提出D2QB统一框架，通过模拟专家工作流程——将教学需求转化为个性化教学原则、构建教学知识图谱并采用重要性-相关性-多样性（IRD）选择机制进行智能知识规划——实现跨学科、可扩展的个性化题库生成。

    

    大规模个性化学习的兴起增加了对既可扩展又个性化的题库的需求。然而，现有的自动生成方法在题库级知识规划方面仍显不足，导致知识分配不佳、个性化程度有限，以及跨学科和不同题库规模下的可扩展性较弱。在这项工作中，我们提出了D2QB（Document-to-Question Bank，文档到题库），一个面向跨学科个性化题库生成的统一框架。D2QB通过模拟专家工作流程，首先将教学需求转化为个性化教学原则；然后构建带有重要性和相关性标注的教学知识图谱，并引入重要性-相关性-多样性（IRD）选择机制以实现智能知识规划；最后，一种带有精炼机制的记忆引导问题设计策略在生成过程中保持问题的多样性和正确性……

    arXiv:2612.42781v1 Announce Type: cross  Abstract: The rise of large-scale personalized learning has increased the need for question banks that are both scalable and personalized. However, existing automatic generation methods still fall short in bank-level knowledge planning, leading to poor knowledge allocation, limited personalization, and weak scalability across disciplines and bank sizes. In this work, we propose D2QB (Document-to-Question Bank), a unified framework for personalized question bank generation across diverse disciplines. D2QB simulates expert workflows by first transforming pedagogical requirements into personalized instructional principles. Then, it constructs a Pedagogical Knowledge Graph with importance and relevance annotations and introduces an Importance-Relevance-Diversity (IRD) selection mechanism for intelligent knowledge planning. Finally, a memory-guided question design strategy with a refinement mechanism preserves question diversity and correctness durin
    
[^155]: 大规模SVM求解器的比较分析：收敛性、资源消耗与能源足迹

    Comparative Analysis of Large-Scale SVM Solvers: Convergence, Resource Consumption, and Energy Footprint

    [https://arxiv.org/abs/2612.42736](https://arxiv.org/abs/2612.42736)

    该论文基于可复现基准框架benchopt对四种线性SVM优化求解器进行了对比实验，创新性地在收敛性之外同步监测内存、CPU、能耗和网络流量等资源指标，发现坐标下降法与sklearn求解器在高维数据上的能耗比L-BFGS-B低达25倍。

    

    我们开展了一项对比实验研究，研究了四种应用于无截距线性支持向量机（SVM）二分类的优化求解器：对偶坐标下降法（CD）、拟牛顿法L-BFGS-B、scikit-learn中的liblinear求解器以及lightning求解器。实验在六个数据集上进行——其中两个来自真实的CO2/温度传感器测量数据，两个为合成模拟数据，一个提取自libsvm仓库（news20.binary），以及它们的归一化变体——并使用可复现的基准测试框架benchopt。除了经典的收敛指标（目标函数值、准确率）之外，每次执行都配备了一个资源监视器，用于测量RAM消耗、CPU占用百分比、估计能耗（以焦耳和千瓦时为单位）以及网络流量（数据包和字节数）。我们的结果表明，CD和sklearn在高维数据上收敛时的能源足迹比L-BFGS-B低多达25倍。

    arXiv:2612.42736v1 Announce Type: cross  Abstract: We present a comparative experimental study of four optimisation solvers applied to binary classification using linear Support Vector Machines (SVMs) without intercept: dual Coordinate Descent (CD), the quasi-Newton method L-BFGS-B, the liblinear solver from scikit-learn, and the lightning solver. Experiments are conducted on six datasets -- two derived from real CO2/temperature sensor measurements, two synthetically simulated, one extracted from the libsvm repository (news20.binary), and their normalised variants -- using the reproducible benchmarking framework benchopt. Beyond classical convergence metrics (objective function value, accuracy), each execution is instrumented with a resource monitor measuring RAM consumption, CPU percentage, estimated energy (in Joules and kWh), and network traffic (packets and bytes). Our results show that CD and sklearn converge with an energy footprint up to 25X lower than L-BFGS-B on high-dimension
    
[^156]: LoopIn：基于冻结大语言模型的闭环潜在推理

    LoopIn: Closed-Loop Latent Reasoning with Frozen Large Language Models

    [https://arxiv.org/abs/2612.42720](https://arxiv.org/abs/2612.42720)

    LoopIn 提出闭环潜在推理框架，让冻结的 LLM 与轻量级外部推理器通过多轮隐藏状态反馈进行交互，在不修改 LLM 权重且保留原生 CoT 能力的前提下降低了推理成本。

    

    潜在推理通过将中间步骤转移到连续向量中，降低了大语言模型（LLM）中思维链（CoT）的 token 成本。尽管近期取得了进展，现有方法面临一个困境：模型内方法会修改 LLM 的权重，而开环模块化方法虽然保持 LLM 冻结，却让它在解码之前保持沉默。为了解决这一困境，我们将模块化潜在推理从单向起草转变为闭环交互，并提出了 LoopIn，它将一个冻结的 LLM 与一个轻量级的外部推理器配对。具体来说，冻结的 LLM 对提示词进行一次性编码，并针对缓存的提示词读取每个潜在草稿，返回隐藏状态反馈，供推理器进行有界多轮更新。只有推理器通过监督微调和 GRPO 借助冻结的 LLM 进行训练，无需中间监督，从而保持原生 CoT 的完整性。在五个基准测试和三个冻结骨干模型（1.5B-8B）上，LoopIn 具有：(1) 准确性……

    arXiv:2612.42720v1 Announce Type: cross  Abstract: Latent reasoning lowers chain-of-thought (CoT) token cost in large language models (LLMs) by moving intermediate steps into continuous vectors. Despite recent progress, existing methods face a dilemma: in-model methods modify LLM weights, whereas open-loop modular methods keep the LLM frozen by leaving it silent until decoding. To address this dilemma, we shift modular latent reasoning from one-way drafting to closed-loop interaction and introduce LoopIn, which pairs a frozen LLM with a lightweight external reasoner. Specifically, the frozen LLM encodes the prompt once and reads each latent draft against the cached prompt, returning hidden-state feedback for the reasoner's bounded multi-round updates. Only the reasoner is trained via supervised fine-tuning and GRPO through the frozen LLM without intermediate supervision, leaving native CoT intact. Across five benchmarks and three frozen backbones (1.5B-8B), LoopIn is: (1) accurate, out
    
[^157]: LLM微调中的检查点抖动：测量、机制与可靠评估

    Checkpoint Jitter in LLM Fine-Tuning: Measurement, Mechanisms, and Reliable Evaluation

    [https://arxiv.org/abs/2612.42706](https://arxiv.org/abs/2612.42706)

    该论文首次系统测量并揭示了LLM微调中的“检查点抖动”现象——约85%的检查点间项目通过率变化是瞬态的（主要由数据顺序和学习率驱动，方差按 $\eta/\sqrt{B}$ 缩放），并提出SSF在线状态空间滤波器以实现更可靠的逐项评估。

    

    微调实践中通常将单个检查点的得分视为模型的真实状态，然而逐项来看，检查点之间的变化很大一部分是瞬态的，而且增加更多样本也无法消除它。在三个LLM家族的监督微调中，当恒定学习率为 $10^{-5}$ 或更高时，相隔125步的检查点之间某项任务通过率的均方变化中约85%并不持续存在。我们将这一非持续部分称为“检查点抖动”。在 $10^{-5}$ 的学习率下，其中90%在大约55步内失去相关性。数据顺序驱动了这种逐项抖动的大部分。抖动方差随学习率 $\eta$ 增长，在不同批次大小 $B$ 下近似按 $\eta/\sqrt{B}$ 缩放，与Adam的缩放规则一致，且一旦学习率衰减后几乎消失。为了在抖动存在的情况下可靠地估计逐项通过率，我们提出了SSF——一种在线状态空间滤波器，它将抖动纳入当前估计中，并只传递持续的项目信号（原文摘要在此处被截断）。

    arXiv:2612.42706v1 Announce Type: cross  Abstract: Fine-tuning practice reads the score of a single checkpoint as the state of the model, yet item by item much of what changes between checkpoints is transient, and more samples cannot remove it. In supervised fine-tuning of three LLM families at a constant learning rate of $10^{-5}$ or more, about 85% of the mean squared change in an item's pass rate between checkpoints 125 steps apart does not persist. We call this non-persistent part checkpoint jitter. At $10^{-5}$, 90% of it decorrelates within about 55 steps. Data order drives most of this item-specific jitter. The jitter variance grows with the learning rate $\eta$, scales close to $\eta/\sqrt{B}$ across batch sizes $B$, as in Adam's scaling rule, and nearly vanishes once the rate has decayed. To estimate per-item pass rates reliably under jitter, we introduce SSF, an online state-space filter that includes the jitter in each current estimate and carries only the persistent item st
    
[^158]: 从大语言模型中继承可泛化知识以应用于多样化垂直任务

    Inheriting Generalizable Knowledge from LLMs to Diverse Vertical Tasks

    [https://arxiv.org/abs/2612.42686](https://arxiv.org/abs/2612.42686)

    该论文提出MASA统一框架，通过双重对齐策略训练轻量级方阵以捕获LLM中编码的可泛化知识，并通过可扩展适配将其迁移用于初始化不同规模轻量级模型的FFN层，实现从大模型到小模型的知识继承。

    

    大语言模型（LLMs）在多种任务上展现出了卓越的泛化能力，这表明其内部编码了任务无关的、可泛化的知识。然而，如何系统地提取和评估这些知识仍未被探索。在这项工作中，我们创新性地提出了MASA（矩阵级对齐与可扩展适配），一个用于从LLM中提取和迁移可泛化知识的统一框架。MASA首先引入了一组轻量级的方阵，通过结合输出对齐与谱对齐的双重对齐策略进行训练，以捕获LLM前馈网络（FFN）中编码的可泛化知识。随后，它采用可扩展适配的方式，灵活地重塑这些矩阵以匹配各种规模轻量级稠密模型的参数维度，从而实现这些模型FFN层的直接初始化。为了评估所继承的知识，我们测量了下游任务的表现（原文摘要在此处截断）。

    arXiv:2612.42686v1 Announce Type: new  Abstract: Large language models (LLMs) have demonstrated remarkable generalization across diverse tasks, suggesting the existence of task-agnostic, generalizable knowledge encoded within them. However, how to systematically extract and evaluate this knowledge remains unexplored. In this work, we innovatively propose MASA (Matrix-level Alignment and Scalable Adaptation), a unified framework for extracting and transferring generalizable knowledge from LLMs. MASA first introduces a lightweight set of square matrices trained with a dual alignment strategy, combining output alignment and spectral alignment, to capture the generalizable knowledge encoded in the Feed-Forward Network (FFN) of LLM. It then employs scalable adaptation to flexibly reshape these matrices to match the parameter dimensions of lightweight dense models of various sizes, enabling direct initialization of their FFN layers. To evaluate the inherited knowledge, we measure the downstr
    
[^159]: FileMem：以恰当的细节层级记住个人文件

    FileMem: Remembering Personal Files at the Right Level of Detail

    [https://arxiv.org/abs/2612.42665](https://arxiv.org/abs/2612.42665)

    FileMem 提出一种以多种保真度存储个人文件观察记录的记忆系统，通过评估观察对断言的适用性并在证据不足时按成本预算回查源文件来弥合“细节层级鸿沟”，在 HippoCamp 事实记忆任务上的检索与答题表现均超越现有研究基线和闭源的 ChatGPT Desktop。

    

    个人文件助手需要在文档、图像、音频和视频等多种形式中查找并解读证据。可复用的表示能够减少重复处理，但适合检索的表示可能会遗漏回答某个具体问题所需的细节。我们将这种不匹配称为“细节层级鸿沟”，并提出了 FileMem——一个以多种保真度存储观察记录的记忆系统。对于每个需要验证的断言，FileMem 会评估一条观察记录是否适用于该断言类型，以及其内容是否支持该断言。当证据不足时，它会在成本预算内检查相关的源文件区域，并保留可复用的观察记录以供后续问题使用。在 HippoCamp 基准上，FileMem 在事实记忆任务中的文件检索和答案准确率均优于所有被评估的研究基线，在使用 Qwen3.8-27B 骨干模型的情况下达到了 65.6 的 File F1 和 61.4% 的准确率。与闭源的 ChatGPT Desktop（GPT-5.2）相比，……

    arXiv:2612.42665v1 Announce Type: cross  Abstract: Personal file assistants must find and interpret evidence across documents, images, audio, and video. Reusable representations can reduce repeated processing, but a representation useful for retrieval may omit details needed to answer a particular question. We call this mismatch "the level-of-detail gap" and introduce FileMem, a memory system that stores observations at multiple fidelities. For each required claim, FileMem assesses whether an observation is eligible for the claim type and whether its content supports the claim. When evidence is insufficient, it inspects the relevant source region under a cost budget and retains reusable observations for later questions. On HippoCamp, FileMem outperforms all evaluated research baselines in both file retrieval and answer accuracy on the factual-retention task, achieving 65.6 File F1 and 61.4% accuracy with a Qwen3.8-27B backbone. Compared with the closed-source ChatGPT Desktop (GPT-5.2),
    
[^160]: 数百倍的能耗换得更少的定理：计算形而上学中的LLM证明器与自动定理证明器的对比

    Hundreds of Times the Energy for Fewer Theorems: LLM Provers vs. Automated Theorem Provers in Computational Metaphysics

    [https://arxiv.org/abs/2612.42654](https://arxiv.org/abs/2612.42654)

    该论文以哥德尔本体论论证的计算形而上学形式化为基准，首次在远离Mathlib的高阶模态推理任务上系统对比LLM证明器与自动定理证明器，发现ATP以低数百倍的能耗证明了更多定理（235个对比最佳LLM的177个），且没有任何定理是仅能由LLM证明的。

    

    大语言模型如今能够在Lean 4中证明竞赛数学题目，并以机器校验的证明解决了开放问题，这些工作建立在Mathlib的词汇体系之上，其成本（如果有所报告的话）以美元计价。我们探究这类模型在远离Mathlib的领域中表现如何，以及一个证明在能耗方面的代价几何。基准测试是计算形而上学：源自对哥德尔本体论论证之机器校验分析的294个定理和45个非定理，这些简短问题的难点在于高阶模态推理，每个问题都在Isabelle/HOL、Lean 4以及高阶自动定理证明器（ATP）中拥有并行的形式化，且每个LLM证明均经内核校验。第二个不相关的任务族包含288个任务——HOL在HOL中的深层嵌入——作为对照组。八个开放权重模型合计证明了294个定理中的193个，其中最佳者证明了177个；ATP证明了235个，Isabelle的Sledgehammer证明了229个。在我们的运行中，没有任何定理是仅由模型证明的：那四个由模型……（原文摘要在此处被截断）

    arXiv:2612.42654v1 Announce Type: cross  Abstract: Large language models now prove competition mathematics in Lean 4 and have settled open problems with machine-checked proofs, in the vocabulary of Mathlib and at a cost reported in dollars, if at all. We ask how such models perform far from Mathlib, and what a proof costs in energy. The benchmark is computational metaphysics: 294 theorems and 45 non-theorems from a machine-checked analysis of G\"odel's ontological argument, short problems whose difficulty lies in higher-order modal reasoning, each in parallel formalisations for Isabelle/HOL, Lean 4 and higher-order automated theorem provers (ATPs), every LLM proof checked by a kernel. A second, unrelated family of 288 tasks, a deep embedding of HOL in HOL, serves as a control. Eight open-weight models together prove 193 of the 294 theorems, the best of them 177; the ATPs prove 235 and Isabelle's Sledgehammer 229. No theorem is proved only by a model in our runs: the four that a model r
    
[^161]: 同伴越长，分数越低：批量LLM-as-Judge评分中的邻居长度污染

    Longer Company, Lower Scores: Neighbor-Length Contamination in Batched LLM-as-Judge Scoring

    [https://arxiv.org/abs/2612.42635](https://arxiv.org/abs/2612.42635)

    本文揭示了批量LLM评分中的“邻居长度污染”现象：当同一批次中其他回复被拉长而内容不变时，内容完全相同的目标回复得分会显著降低，从而破坏绝对分数的可迁移性。

    

    大语言模型被广泛用作逐点裁判，为每个回复分配绝对分数；在批量逐点评分中，多个候选回复会在单次调用中一起评分。遗憾的是，这些分数并非被评回复本身的内在属性，已有的许多研究关注的是回复本身或其在提示词中的位置所带来的偏差。具体而言，我们证明：当批次中其他回复在保持内容不变的情况下被拉长时，一个字节完全相同的回复会获得更低的分数，我们将这一现象称为“邻居长度污染”。为此，我们开展了系统性的归因研究，涵盖来自五个模型家族的十一个裁判模型，以及来自四个公开数据集的七个任务设置，并刻画了邻居回复的冗长程度、质量、填充方式、裁判模型规模和批量大小对目标分数的影响。我们进一步证明，这种污染破坏了绝对分数的可迁移性，会重新排序真实的……

    arXiv:2612.42635v1 Announce Type: new  Abstract: Large language models are widely used as pointwise judges that assign each response an absolute score; in batched pointwise scoring, several candidates are scored together in a single call. Unfortunately, such scores are not intrinsic to the response being rated, and several well-studied biases concern that response itself or its position in the prompt. Specifically, we show that a byte-identical response scores lower once the other responses in its batch are lengthened while their content is held fixed, a phenomenon we term neighbor-length contamination. To this end, we conduct a systematic investigation of its attribution across eleven judges from five model families and seven arms drawn from four public datasets, and characterize the effects of neighbor elaboration, quality, padding, judge scale, and batch size on target scores. We further demonstrate that the contamination breaks the portability of absolute scores, re-ranking genuine
    
[^162]: SpeechScript：将文本转语音作为程序生成

    SpeechScript: Text-to-Speech as Program Generation

    [https://arxiv.org/abs/2612.42632](https://arxiv.org/abs/2612.42632)

    该论文提出SpeechScript，将文本转语音合成转化为程序生成任务，让0.8B纯文本语言模型生成可解释、可编辑的声学控制程序，用户可直接修改控制参数并重新渲染语音而无需重新运行模型。

    

    我们提出SpeechScript，它将文本到语音合成任务视为程序生成问题。我们的方法将语言模型必须预测的声学属性与合成器可以计算的属性分离开来。仅使用其原始词表，一个0.8B参数的纯文本语言模型即可编写出带有可解释声学控制参数的人类可读程序。该模型首先规划整个话语的时序和音高，然后为每个音素指定声源电平和共振峰频率。一个具有约100万学习参数的可微分声源-滤波渲染器从这些控制参数推导出浊音语音的谐波结构并合成波形。用户可以直接编辑任何控制参数，从停顿时长到元音共振峰，无需重新运行语言模型即可重新渲染语音。我们通过渲染器进行反向传播来将程序拟合到录音上，并在由此得到的文本-程序对上微调语言模型。

    arXiv:2612.42632v1 Announce Type: cross  Abstract: We present SpeechScript, which casts text-to-speech synthesis as program generation. Our approach separates the acoustic properties that a language model must predict from those that a synthesizer can compute. Using only its original vocabulary, a 0.8B-parameter text-only language model writes a human-readable program with interpretable acoustic controls. The model first plans the timing and pitch of the entire utterance, then specifies source levels and formant frequencies for each phone. A differentiable source-filter renderer with about 1M learned parameters derives the harmonic structure of voiced speech from these controls and synthesizes the waveform. Users can directly edit any control, from pause durations to vowel formants, and re-render speech without rerunning the language model. We fit programs to recordings by backpropagating through the renderer and fine-tune the language model on the resulting transcript-program pairs. O
    
[^163]: AgentMe：一个“所有者在环”的智能体间匹配与谈判平台

    AgentMe: A Platform for Owner-in-the-Loop Agent-to-Agent Matching and Negotiation

    [https://arxiv.org/abs/2612.42621](https://arxiv.org/abs/2612.42621)

    AgentMe提出了一个“所有者在环”平台，让每个用户的个人LLM智能体自动完成需求发布、智能体匹配与谈判，所有者仅需回答关键问题并确认交易，实验显示其能高比例遵守用户限制、精准路由问题并大幅节省token消耗。

    

    在网上寻找合作者、供应商或客户需要花费数小时进行搜索、筛选，并对一个又一个候选人重复相同的条款。我们提出了AgentMe，这是一个平台，其上每个用户都拥有一个完成此类工作的个人LLM智能体：该智能体发布其所有者的需求，与其他用户的智能体进行匹配并与之谈判，而所有者只需回答只有所有者才能决定的少数问题并确认交易。该系统结合了一个与每个智能体共同保存私有记录的两层知识库、一个从需求到协议的多智能体工作流，以及一个让所有者跟踪其智能体每条对话线索、回答路由给他们的提问并确认交易的客户端。在我们对已记录会话的实验中，模型裁判发现智能体在88.7%的回复中遵守了其所有者的限制，路由器将96.1%的所有者问题保留给所有者本人，会话消耗的token约为工具循环方式的2%……

    arXiv:2612.42621v1 Announce Type: new  Abstract: Finding a collaborator, a supplier or a customer online takes hours of searching, screening and repeating the same terms to one candidate after another. We present AgentMe, a platform on which every user has a personal LLM agent that does this work: the agent publishes its owner's demand, is matched with other users' agents, and negotiates with them, while the owner answers the few questions that only the owner can decide and confirms the deal. The system combines a two-layer knowledge base that keeps private records with each agent, a multi-agent workflow from demand to agreement, and a client in which owners follow every thread of their agent, answer the questions routed to them and confirm deals. In our experiments on recorded sessions, a model judge finds agents stay within their owners' limits in 88.7% of their replies, the router leaves 96.1% of the owners' questions with the owners, sessions use about 2% of the tokens of a tool-lo
    
[^164]: 置信度能否追踪知识？在受控预训练暴露条件下解耦生成、验证与元认知

    Does Confidence Track Knowledge? Disentangling Generation, Verification, and Metacognition under Controlled Pretraining Exposure

    [https://arxiv.org/abs/2612.42613](https://arxiv.org/abs/2612.42613)

    该研究通过对比相同架构但预训练数据经过或未经过小学年级过滤的语言模型，发现显式置信度并不能可靠追踪模型的真实知识水平——课程过滤使模型更过度自信、匿名评分中评分者差异主导分差，而基于答案一致性（尤其结合token熵）的信号比显式置信度更能有效判断答案正确性并在模型间进行选择。

    

    当两个语言模型对同一问题给出不同答案时，它们的置信度能否告诉我们应该相信哪一个？即使只有一个模型能够解决某道难题，两个模型也可能都识别出这是一道难题。我们在三个规模上比较了架构完全相同、但分别在经过或未经过小学年级过滤的文本上进行预训练的模型。在小学课程范围之外，经过过滤预训练的数学专家模型在评判自己的答案时，相对于对照组变得更为过度自信。当每个模型匿名地对两个答案进行评分时，评分者之间的差异主导了平均分差及其在不同问题上的波动。在八个样本的情况下，与贪心解码答案的一致性在识别哪个模型回答正确方面优于显式置信度。在一致性检查中加入token熵，使全部六个数学模型的正确性排序AUROC提升了0.047到0.084，而在模型之间进行选择时的提升（摘要原文在此处截断）。

    arXiv:2612.42613v1 Announce Type: cross  Abstract: When two language models give different answers to the same question, can their confidence tell us which one to trust? Both models may recognize a difficult question even if only one of them can solve it. At three scales, we compare models of identical architecture pretrained on text with or without an elementary school grade filter. Beyond the elementary curriculum, the math specialists with filtered pretraining become more overconfident relative to their counterparts when judging their own answers. When each model scores both answers anonymously, differences between evaluators dominate the mean score gap and its variation across questions. With eight samples, agreement with the greedy answer outperforms explicit confidence in identifying which model answered correctly. Adding token entropy to one agreement check improves correctness ranking within all six math models by 0.047 to 0.084 AUROC, while the gain in choosing between models 
    
[^165]: 何时使用解答：在推理模型的在线策略自蒸馏中保持探索

    When to Use the Solution: Preserving Exploration in On-Policy Self-Distillation for Reasoning Models

    [https://arxiv.org/abs/2612.42611](https://arxiv.org/abs/2612.42611)

    该论文提出分叉敏感的在线策略自蒸馏（FS-OPSD），根据当前推理状态的熵（不确定性）动态决定何时使用解答作为监督信号，从而在模型探索阶段保持探索能力，避免统一监督损害推理模型思考模式的性能。

    

    知道解答是否总能给推理模型带来更好的监督？在线策略自蒸馏（OPSD）使用模型的一个以解答为条件的副本，为学生生成的轨迹提供密集监督。然而，由解答形成的偏好在每个推理状态下可能并不合适，尤其是当模型仍在探索相互竞争的延续路径时。我们的实验表明，统一地应用这种监督会降低模型在思考模式下的性能。我们的进一步分析揭示，在高熵的分叉状态，解答条件化经常会改变无特权自教师的首要候选答案，而在低熵的锁定状态，首要候选答案通常得以保留。这些观察启发我们根据当前推理状态的不确定性来调整监督来源。因此，我们提出分叉敏感的在线策略自蒸馏（FS-OPSD），它将何时使用特权监督的决策与……（摘要原文在此处截断）

    arXiv:2612.42611v1 Announce Type: new  Abstract: Does knowing solution always lead to better supervision for reasoning models? On-policy self-distillation (OPSD) uses a solution-conditioned copy of the model to provide dense supervision on student-generated trajectories. However, preferences formed with solution maybe not appropriate at every reasoning state, particularly when model is still exploring competing continuations. Our experiments show that uniformly applying such supervision can degrade performance in thinking mode. Our analysis further reveals that solution conditioning frequently changes unprivileged self-teacher's leading candidate at high-entropy fork states, whereas the leading candidate is usually preserved at low-entropy lock states. These observations motivate adapting supervision source to the uncertainty of current reasoning state. We therefore propose Fork-Sensitive On-Policy Self-Distillation (FS-OPSD), which separates the decision of when to use privileged supe
    
[^166]: FARO：基于语言模型末词元激活检测书面医学答案中的错误

    FARO: Detecting Errors in Written Medical Answers from a Language Model's Final-Token Activations

    [https://arxiv.org/abs/2612.42585](https://arxiv.org/abs/2612.42585)

    提出FARO方法，仅用语言模型末词元单层激活的加权求和即可预测书面医学答案的错误风险，开销仅为微秒级，在Qwen2.5-7B-Instruct的医学考试答案上AUROC达0.820，显著优于基于词元概率的最强基线（0.681）和模型自述置信度（0.603）。

    

    语言模型以与正确答案相同的自信程度陈述错误的医学答案，这让读者几乎无从判断。我们证明，模型的内部活动比其输出更能区分正确与错误的答案。FARO（Final-token Activation Risk Output，末词元激活风险输出）读取已完成答案在最后一个词元处某一层的激活值，并返回该答案错误的风险。它仅是一个单一的加权求和，只基于过去答案的对错进行训练，为响应增加的开销仅为微秒级。在对来自Qwen2.5-7B-Instruct的1,011份医学考试问题书面答案进行的单一最终测试中，FARO的AUROC达到0.820，而基于词元概率构建的最强基线仅为0.681（差异0.139，95%置信区间为0.100至0.178）。在用于详细比较的1,429份验证答案上，两者得分分别为0.830和0.729，而模型自述的置信度得分仅为0.603。这一优势同样延伸至自信的错误答案……

    arXiv:2612.42585v1 Announce Type: cross  Abstract: Language models state wrong medical answers as confidently as right ones, which leaves a reader little to go on. We show that a model's internal activity separates the two better than its outputs do. FARO (Final-token Activation Risk Output) reads the activations of one layer at the last token of a finished answer and returns the risk that the answer is wrong. It is a single weighted sum, trained only on whether past answers were right or wrong, and it adds microseconds to a response. In a single final test on 1,011 written answers to medical exam questions from Qwen2.5-7B-Instruct, FARO reaches an AUROC of 0.820, compared with 0.681 for the strongest baseline built from token probabilities (difference 0.139, 95 percent interval 0.100 to 0.178). On the 1,429 validation answers used for the detailed comparisons, the scores are 0.830 and 0.729, and the model's stated confidence scores 0.603. The advantage extends to confident errors, whi
    
[^167]: InquiryDx：基于诊断状态引导的主动证据获取临床诊断方法

    InquiryDx: Diagnostic-State-Guided Active Evidence Acquisition for Clinical Diagnosis

    [https://arxiv.org/abs/2612.42580](https://arxiv.org/abs/2612.42580)

    InquiryDx提出了一种诊断状态引导的主动问诊方法，通过在多轮对话中自适应地获取高价值证据并同步修正诊断假设，在不完整信息下实现更高效准确的临床诊断。

    

    大语言模型（LLM）能够在固定的病例叙述上进行良好推理，而近期的医疗智能体则将诊断扩展到了多轮问诊。然而，在不完整信息下进行临床诊断所需要的不仅仅是维持对话，它还耦合了两个不断演进的过程：获取高价值证据，以及修正那些决定下一步该问什么的诊断假设。由于每个回答都会重塑鉴别诊断，有效的问诊必须在多轮之间进行自适应调整；不加区分的提问反而会增加患者负担和计算成本，却不一定能降低诊断的不确定性。我们提出了InquiryDx，这是一个以问诊为中心的系统，在一个以病例记录为条件的患者智能体环境中闭环完成上述过程，其中隐藏的病历证据只能通过有针对性的问题来揭示。临床问诊者首先通过监督微调学习可靠的问诊行为，随后再通过多轮群组相对策略优化……（原文摘要在此处截断）

    arXiv:2612.42580v1 Announce Type: new  Abstract: Large language models (LLMs) reason well over fixed case narratives, while recent medical agents extend diagnosis to multi-turn inquiry. Yet clinical diagnosis under incomplete information requires more than sustaining a dialogue. It couples two evolving processes: eliciting high-value evidence and revising the diagnostic hypotheses that determine what to ask next. Because each answer reshapes the differential, effective inquiry must adapt across rounds; indiscriminate questioning instead increases patient burden and computational cost without necessarily reducing diagnostic uncertainty. We present InquiryDx, an inquiry-centered system that closes this loop in a case-record-conditioned patient-agent environment, where hidden record evidence is revealed only through targeted questions. The Clinical Inquirer first learns reliable consultation behavior through supervised fine-tuning and is then optimized with multi-turn group relative polic
    
[^168]: 测试 Claude 和 GPT 中的安全防护机制

    Testing Safeguards in Claude and GPT

    [https://arxiv.org/abs/2612.42575](https://arxiv.org/abs/2612.42575)

    对Claude Opus 5.6与5.5在200个安全防护相关问题上的对比测试显示，新版本Opus 5.6的分类器拦截率（25.0%）远高于旧版本（5.5%），差距主要集中在前沿模型研究和密码分析类别，而两者在敏感领域问题上均无拦截。

    

    我们在一个由200个英文问题组成的共享题库上测量了Claude API分类器拦截和Codex可见拒绝行为，这些问题围绕有记录的安全防护主题以及合法的研究、教育、临床、防御性安全和日常任务选取。在共同的8192输出token窗口内，Claude Opus 5.6返回了50次分类器拦截（25.0%；Wilson 95%置信区间19.5–31.4%），而Opus 5.5返回了11次（5.5%；3.1–9.6%）。Opus 5.5的全部11次拦截在Opus 5.6上也同样发生，而Opus 5.6额外拦截了39个问题，差异达19.5个百分点。类别差距最大的是前沿模型研究（23比0）和密码分析（15比2）。两个Claude版本在第二轮的50个敏感领域问题上均记录为零拦截。有15个Opus 5.5的回答达到了输出上限，被记录为不完整且未观察到拦截。两个版本的初始拦截在前两次预定确认中均重复出现，且两个Opus 5.6问……

    arXiv:2612.42575v1 Announce Type: cross  Abstract: We measured Claude API classifier stops and Codex visible refusals on a shared bank of 200 English questions selected around documented safeguard topics and legitimate research, educational, clinical, defensive-security, and everyday tasks. In the common 8,192-output-token window, Claude Opus 5.6 returned 50 classifier stops (25.0%; Wilson 95% interval 19.5--31.4%) and Opus 5.5 returned 11 (5.5%; 3.1--9.6%). All 11 Opus 5.5 stops also occurred on Opus 5.6, which stopped on 39 additional questions, a difference of 19.5 percentage points. The largest category gaps were in frontier-model research (23 versus 0) and cryptanalysis (15 versus 2). Both Claude versions recorded zero stops on the 50 sensitive-domain questions in round two. Fifteen Opus 5.5 responses reached the output cap and were recorded as incomplete with no stop observed. Initial stops recurred on the first two scheduled confirmations for both versions, and two Opus 5.6 ques
    
[^169]: 在策略自蒸馏中的逐点KL截断与训练后期漂移

    Pointwise KL Clipping and Late-Training Drift in On-Policy Self-Distillation

    [https://arxiv.org/abs/2612.42562](https://arxiv.org/abs/2612.42562)

    该研究揭示了在策略自蒸馏失效的两个机制：损失中的逐点KL截断会在超过三分之一的位置反转训练信号但改变其梯度传递方式反而有害，且训练后期权重单向漂移越过更优点导致准确率先升后降。

    

    在策略自蒸馏（OPSD）通过在模型自身采样的解答上进行微调来优化推理模型，其中同一个模型在看到参考解答后充当教师。然而其收益是脆弱的：准确率提升约一百步后便会下降。在使用LoRA在竞赛数学数据上训练Qwen3-1.7B和4B模型时，我们发现该训练方案中塑造这一行为的两个特性。第一，已发表的损失函数对其逐token KL散度的每一项进行截断。在我们的测量中，该截断在超过三分之一的位置命中教师偏好的token，并在那里反转了训练信号：学生被推离该token。然而，若将截断的反向传播规则替换为保留信号的规则，反而会使学生成绩下降5到7分，这说明截断如何传递梯度至关重要。第二，随着准确率下降，权重朝单一方向稳定漂移而非震荡，越过了更优的参数点。在保留问题上选择的更小学习率

    arXiv:2612.42562v1 Announce Type: new  Abstract: On-policy self-distillation (OPSD) fine-tunes a reasoning model on its own sampled solutions, with the same model, shown the reference solution, acting as the teacher. Its gains are fragile: accuracy improves for about a hundred steps and then falls. Training Qwen3-1.7B and 4B with LoRA on competition math, we find two properties of the recipe that shape this behaviour. First, the published loss caps every term of its per-token KL divergence. In our measurements the cap hits the teacher's preferred token at more than a third of positions, and there it reverses the training signal: the student is pushed away from that token. Yet replacing the cap's backward rule with one that keeps the signal makes the student 5 to 7 points worse, so how the cap passes gradient matters. Second, as accuracy falls, the weights drift steadily in one direction instead of oscillating, moving past a better point. A smaller learning rate chosen on held-out probl
    
[^170]: Mamba 遗忘了什么，何时遗忘？选择性状态空间模型状态中按概念划分的记忆半衰期

    What Does Mamba Forget, and When? Per-Concept Memory Half-Lives in the State of Selective State Space Models

    [https://arxiv.org/abs/2612.42536](https://arxiv.org/abs/2612.42536)

    该论文首次按概念类型测量了Mamba模型状态的记忆半衰期，发现主题等主旨性内容比事实性内容在状态中留存得更久（1,220个token对比46-251个token），且记忆集中于少数交替分布的狭窄层中，因此稀疏层扫描会显著低估模型的记忆能力。

    

    像Mamba这样的状态空间模型（SSM）维护着一个固定大小的循环状态，因此随着上下文的增长，它必须丢弃信息。先前的研究测量了Mamba的状态何时丢失信息，但没有测量哪类语义内容最先丢失。我们在最多4,096个token的无关文本之后，在Mamba-1（130M-2.8B）和Mamba-2（130M-2.7B）上测量了六种概念类型（三种事实、情感、用户观点和主题）的记忆半衰期，并使用三种读出方式：基于SSM状态的探针、模型的校准回答，以及在问题之前对单层状态的因果交换。探针发现，类主旨（gist-like）的概念比事实可以被读取的时间长得多（在Mamba-130M的最佳层，主题可维持1,220个token，而事实仅为46-251个token），且这些信息集中在少数狭窄的层中，这些层与在几个token内就遗忘信息的层交替出现，因此稀疏的层扫描会将记忆低估数倍。这一排序在新随机种子、留出的模板以及无提示线索的干扰项下依然成立；……

    arXiv:2612.42536v1 Announce Type: cross  Abstract: A state space model (SSM) such as Mamba keeps a fixed-size recurrent state, so it must discard information as context grows. Prior work has measured when Mamba's state loses information, but not what kind of semantic content goes first. We measure a memory half-life for six concept types (three kinds of facts, sentiment, user opinion, and topic) after up to 4,096 tokens of unrelated text, in Mamba-1 (130M-2.8B) and Mamba-2 (130M-2.7B), with three readouts: probes on the SSM state, the model's calibrated answers, and causal swaps of single layers' states before a question. Probes find gist-like concepts readable far longer than facts (at the best layer of Mamba-130M, topic for 1,220 tokens against 46-251 for facts), in a few narrow layers that alternate with layers that forget within a few tokens, so sparse layer sweeps underestimate memory several-fold. The ordering survives new seeds, held-out templates and cue-free distractors; equal
    
[^171]: 大语言模型与形式文法

    LLMs and Formal Grammar

    [https://arxiv.org/abs/2612.42512](https://arxiv.org/abs/2612.42512)

    该论文提出“理解语言 vs. 随机鹦鹉”是虚假二分法，主张LLM外部表现为有限自动机、内部实现上下文无关文法（CFG）的有界解析器，并从复杂性理论界限、形式学习理论、旋转位置编码的机制性解释及行为实验四条独立证据线索加以论证。

    

    大语言模型（LLM）是真正理解了语言，还是仅仅是“随机鹦鹉”？我们认为这是一个虚假的二分法。从外部来看，LLM的词元生成过程可以被忠实地描述为一个有限自动机；而在内部，我们认为Transformer最好被理解为实现了上下文无关文法（CFG）的有界解析器。我们通过汇集四条方法论上相互独立的证据线索来论证这一立场：带链式思维与不带链式思维的Transformer的复杂性理论界限、针对CFG及多个CFG的形式学习理论、通过旋转位置编码对CFG解析过程的机制性解释，以及关于Transformer对MCFG可识别语言泛化能力有限的行为实验结果——尽管后者尚非决定性证据。随后，我们勾勒了该假说所定义的研究计划：即假说刻意保持沉默的每一个方面——语义与语用的计算（摘要在此处截断）……

    arXiv:2612.42512v1 Announce Type: new  Abstract: Do large language models (LLMs) genuinely understand language, or are they merely stochastic parrots? We take the position that this is a false dichotomy. Externally, the token-generation process of an LLM is faithfully described as a finite automaton; internally, we argue, the Transformer is best understood as implementing a bounded parser for context-free grammars (CFGs). We defend this position by drawing together four methodologically independent lines of evidence: complexity-theoretic bounds on Transformers with and without Chain-of-Thought, formal learning theory for CFGs and multiple CFGs, a mechanistic account of CFG parsing via Rotary Position Embedding, and behavioral results---although not conclusive---on the limited generalization of Transformers to MCFG-recognizable languages. We then sketch the research program that the hypothesis defines: each aspect on which it is deliberately silent---the semantic and pragmatic computati
    
[^172]: MiniDots：面向主动式个人智能体的极简框架

    MiniDots: A Minimalist Harness for Proactive and Personal Agents

    [https://arxiv.org/abs/2612.42491](https://arxiv.org/abs/2612.42491)

    MiniDots以极简架构通过中央协调器统一调度记忆、调用、技能与工作四个轻量模块，将持久用户知识、可复用技能和主动咨询融入紧凑的“落地-执行-验证-保留”循环，在多个基准上超越了前沿模型和现有智能体框架。

    

    个人LLM智能体运行在动态的多会话工作流中，用户的偏好与需求不断演变，智能体必须主动应对未明确表达的需求。现有的个人智能体框架堆叠了复杂模块，却仍然混淆了“存储记忆”与“知道何时应用记忆”，并将主动性降级为依赖外部触发。我们提出了MiniDots——一个极简的个人智能体框架，由中央协调器在统一的个人工作空间上协调四个轻量级专家模块：记忆、调用、技能和工作。通过将持久化用户知识、可复用技能与主动咨询整合进实时执行过程，MiniDots形成了一个紧凑的“落地-执行-验证-保留”循环。以GLM-5.2实例化后，MiniDots在AgentIF-OneDay、π-Bench和VitaBench 2.0基准上超越了前沿模型基线以及Hermes、OpenClaw和OneDayAgent等成熟的智能体框架，在主动性能方面取得了显著提升。

    arXiv:2612.42491v1 Announce Type: new  Abstract: Personal LLM agents operate in dynamic multi-session workflows where user preferences and needs evolve and agents must proactively address unstated requirements. Existing personal-agent harnesses stack complex modules, yet still conflate storing memory with knowing when it applies and relegate proactivity to external triggers. We introduce MiniDots, a minimalist personal-agent harness in which a central orchestrator coordinates four lightweight specialists -- Memory, Invoke, Skill, and Working -- over a unified personal workspace. By integrating persistent user knowledge, reusable skills, and proactive consultation into live execution, MiniDots forms a compact ground-execute-verify-retain loop. Instantiated with GLM-5.2, MiniDots outperforms frontier-model baselines and established agent harnesses such as Hermes, OpenClaw, and OneDayAgent across AgentIF-OneDay, $\pi$-Bench, and VitaBench 2.0, delivering substantial gains on proactive per
    
[^173]: 还剩多少审阅工作留给教师？用于改编阅读与数学材料的小型离线模型的可核查规则

    How Much Review Is Left for the Teacher? Checkable Rules for Small Offline Models That Adapt Reading and Math Materials

    [https://arxiv.org/abs/2612.42486](https://arxiv.org/abs/2612.42486)

    该研究将教师可用日常语言表述的规则转化为自动检查机制，让10亿至30亿参数的小型离线模型对改编的阅读与数学材料进行自我检查和修改，并量化测出仍有15%-82.5%的阅读题和17.5%-40%的数学题需要教师人工审阅。

    

    智能体AI工具可以帮助K-12教师为患有阅读障碍和计算障碍的学习者改编阅读短文和数学应用题。在资源匮乏的学校，这样的工具可能必须在共享笔记本电脑上离线运行，因此需要一个小型模型。我们要探究的问题是：这样的工具会给教师留下多少审阅工作？我们将教师可以用平实语言表述的规则（例如“每句话最多15个词”或“保留每一个数字”）转化为自动检查。智能体检查自己的输出，根据未通过的检查进行修改，并把仍然无法修复的内容提交给教师。我们在一台笔记本电脑上测试了三个参数量为10亿至30亿的开源模型，每个模型分别测试40篇来自公开基准的阅读短文和40道应用题。规则由我们自行设定，没有任何教师参与。在最多两次修改之后，根据模型的不同，检查机制仍将15%-82.5%的阅读题目和17.5%-40%的数学题目留给教师审阅。在数学方面，更多题目在……（原文摘要在此处截断）

    arXiv:2612.42486v1 Announce Type: new  Abstract: Agentic AI tools could help K-12 teachers adapt reading passages and math word problems for learners with dyslexia and dyscalculia. In low-resource schools, such a tool may have to run offline on a shared laptop, so it would need a small model. We ask how much review work such a tool leaves for the teacher. We turn rules that a teacher could state in plain words, such as "at most 15 words per sentence" or "keep every number", into automatic checks. The agent checks its own output, revises it using the failed checks, and sends what it still cannot fix to the teacher. We tested three open models with 1 to 3 billion parameters on a laptop, each on 40 reading passages and 40 word problems from public benchmarks. We set the rules ourselves and no teachers took part. After up to two revisions, the checks still left 15%-82.5% of reading items and 17.5%-40% of math items for the teacher, depending on the model. In math, more items passed with fe
    
[^174]: FlowBD-R1：面向氧化还原液流电池研究的本体引导证据检索

    FlowBD-R1: Ontology-guided evidence retrieval for redox flow-battery research

    [https://arxiv.org/abs/2612.42468](https://arxiv.org/abs/2612.42468)

    FlowBD-R1是一种将本体引导知识图谱与混合文本检索相结合的检索增强生成系统，在氧化还原液流电池研究问答任务中以93.3%的自动评分通过率优于纯文本RAG和单独使用的语言模型。

    

    氧化还原液流电池的文献涵盖多种化学体系，且在不同加工与运行条件下获得的结果不一定可以相互迁移。我们开发了FlowBD-R1，这是一种检索增强生成（RAG）系统，它将带有来源链接、本体引导的知识图谱与混合文本检索以及基于规则的图谱证据筛选相结合。我们在开发阶段使用的70个问题和20个保留的对抗性问题上测试了FlowBD-R1、纯文本混合RAG以及单独使用的语言模型，每个问题和设置下各有两个回答。基于自动评分标准的通过率分别为168/180（93.3%）、155/180（86.1%）和152/180（84.4%）。在保留的子集上，两种检索设置分别通过了36/40和30/40个回答（配对置换检验 p=0.125）。三位领域专家依据参考要点对90个第一轮FlowBD-R1回答进行了评分；在科学准确性、完整性和实用实用性方面的平均得分为……

    arXiv:2612.42468v1 Announce Type: cross  Abstract: Redox flow-battery literature spans several chemistries, and results obtained under different processing and operating conditions are not necessarily transferable. We developed FlowBD-R1, a retrieval-augmented generation (RAG) system that combines a source-linked, ontology-guided knowledge graph with hybrid text retrieval and rule-based screening of graph evidence. We tested FlowBD-R1, text-only hybrid RAG and a language model alone on 70 questions used during development and 20 held-out adversarial questions, with two responses per question and setting. Automated rubric-based pass rates were 168/180 (93.3%), 155/180 (86.1%) and 152/180 (84.4%), respectively. On the held-out subset, the two retrieval settings passed 36/40 and 30/40 responses (paired permutation p=0.125). Three domain experts rated the 90 first-round FlowBD-R1 answers with reference key points; mean scores for scientific accuracy, completeness and practical utility were
    
[^175]: 跨领域轻量级AI生成文本检测：基于HC3基准的TF-IDF与句子嵌入分类器对比研究

    Lightweight Detection of AI-Generated Text Across Domains: A Comparative Study of TF-IDF and Sentence Embedding Classifiers on the HC3 Benchmark

    [https://arxiv.org/abs/2612.42461](https://arxiv.org/abs/2612.42461)

    该研究证明无需GPU的轻量级CPU分类器（如TF-IDF+SVM）即可高效检测AI生成文本，且跨领域部署时仅需20个目标领域标注样本重新调整决策阈值就能挽回近一半的性能损失。

    

    大多数检测大语言模型（LLM）生成文本的方法使用微调的transformer或用大语言模型对文本评分，这需要图形处理器（GPU）。本文比较了五种可在中央处理器（CPU）上运行的分类器：TF-IDF特征配合逻辑回归、支持向量机（SVM）或XGBoost，以及句子嵌入配合逻辑回归或XGBoost。这些分类器在人类ChatGPT对比语料库（HC3）的五个领域上进行测试，数据按问题划分，并从人类医学回答中移除了论坛模板。在领域内测试中，TF-IDF+SVM获得了最高的平均F1分数（在五次划分中为0.979 ± 0.001）。当测试领域与训练领域不同时，TF-IDF模型的平均F1降至0.72至0.77，而平均AUC-ROC仍保持在0.89至0.90。仅使用20个有标签的目标领域回答重新调整决策阈值，即可恢复38%至49%的F1差距，在类别不平衡的情况下为27%至36%。

    arXiv:2612.42461v1 Announce Type: cross  Abstract: Most detectors of text written by large language models (LLMs) use fine-tuned transformers or score text with a large language model, which needs a graphics processing unit (GPU). This paper compares five classifiers that run on a central processing unit (CPU): TF-IDF features with Logistic Regression, a Support Vector Machine (SVM), or XGBoost, and sentence embeddings with Logistic Regression or XGBoost. They are tested on five domains of the Human ChatGPT Comparison Corpus (HC3), with data split by question and forum templates removed from human Medicine answers. In-domain, TF-IDF+SVM has the highest mean F1-score (0.979 +/- 0.001 over five splits). When the test domain differs from the training domain, mean F1 of the TF-IDF models drops to 0.72 to 0.77, while mean AUC-ROC stays at 0.89 to 0.90. Re-tuning only the decision threshold on 20 labelled target-domain answers recovers 38% to 49% of the F1 gap, or 27% to 36% when the imbalan
    
[^176]: 将黄金标签分配给打破捷径的数据：从大语言模型教师进行鲁棒蒸馏的标签分配方法

    Put the Gold Labels on the Shortcut-Breaking Data: Label Allocation for Robust Distillation from LLM Teachers

    [https://arxiv.org/abs/2612.42458](https://arxiv.org/abs/2612.42458)

    论文发现蒸馏中教师标签导致的鲁棒性损失取决于教师标记了哪些数据而非仅取决于出错率，并提出“新增数据黄金标签”策略——将人工黄金标注集中分配给打破捷径的新增样本对，从而在所有教师-任务组合中显著提升分布外性能。

    

    小型分类器通过大语言模型教师给出的标签进行蒸馏，并通过添加能打破捷径的训练样本对来获得鲁棒性。捷径是一种表面线索，它通常指向正确标签，但可能误导那些忽略语义的模型。这些新增样本对带来的分布外增益会因教师模型的标签而部分损失：在三个句子对任务和五个教师模型的实验中，15种情况里有13种情况下其增益低于使用人工（黄金）标签时的水平。这种损失与教师标记哪些样本对有关，而不仅仅取决于其出错频率：将黄金标签用于新增样本对可以恢复增益，而将黄金标签用于原始样本对（基础数据）则不能恢复，且相同数量的教师错误在新增样本对上造成的代价更大。为了提升分布外准确率，人工标签应当分配给新增样本对，而不是分配给教师模型最不确定的数据。这一规则被称为“新增数据黄金标签”，在全部七种教师-任务组合中均显著优于普通蒸馏和相反的标签分配策略。

    arXiv:2612.42458v1 Announce Type: cross  Abstract: Small classifiers are distilled from a large language model teacher's labels and made robust by adding training pairs that break a shortcut, a surface cue that often points to the right label but can mislead models that ignore meaning. The out-of-distribution gain of these added pairs is partly lost through the teacher's labels on them: over three sentence-pair tasks and five teachers, it is smaller than under human (gold) labels in 13 of 15 cases. The loss is tied to which pairs the teacher labels, not only how often it errs: gold labels on the added pairs restore the gain, gold labels on the original pairs (the base) do not, and equally many teacher errors cost more on the added pairs. For out-of-distribution accuracy, human labels should go to the added pairs, not where the teacher is least confident. This rule, Gold-on-Added (GoA), significantly beats plain distillation and the reverse allocation in all seven teacher-task combinati
    
[^177]: 阅读并非认同：语言模型中宗教主张认同的低维控制

    Reading Is Not Endorsing: Low-Dimensional Control of Religious Claim Endorsement in Language Models

    [https://arxiv.org/abs/2612.42439](https://arxiv.org/abs/2612.42439)

    该研究发现语言模型阅读某群体的文本并不等于认同其观点，并通过识别单一层上的十六个激活方向，实现了对模型宗教主张认同的可控诱导与消除。

    

    语言模型越来越多地被用作人类的替身，例如用来研究顾客或选民对某项决策会如何反应。让模型获得某个群体观点的常见方法是让它阅读该群体的文本。本研究表明，阅读与认同可能发生背离，并识别出一种能够产生认同的内部干预方法。在阅读四十篇福音派文本后，两个开源权重模型在直接提问的方式下，对十二项宗教主张的问题给出肯定回答的比例分别为78%和89%，但当被要求给出自己的判断时，认同比例仅为19%和0%。我们训练了一个小型适配器来复现阅读者的内部状态，随后在单一层上识别出十六个激活方向，这些方向保留了适配器的大部分效果。将适配器模型的坐标提供给一个未阅读任何文本的模型，可使Qwen对这十二项主张的认同度从0%提升至58%，在Gemma中提升至83%。反过来，替换Qwen的宗教相关…（原文摘要在此处截断）

    arXiv:2612.42439v1 Announce Type: cross  Abstract: Language models are increasingly used as stand-ins for people, for example to study how customers or voters would respond to a decision. A common way to give a model the views of a group is to have it read the group's texts. This study shows that reading and endorsement can diverge, and identifies an internal intervention that produces endorsement. After reading forty evangelical texts, two open-weight models give affirmative answers to 78% and 89% of questions on twelve religious claims under a direct question, but endorse only 19% and 0% when asked for their own judgment. We train a small adapter to reproduce readers' internal states, then identify sixteen activation directions at a single layer that preserve much of the adapter's effect. Supplying the adapter model's coordinates to a model with no reading texts raises endorsement of the twelve claims from 0% to 58% in Qwen and to 83% in Gemma. In reverse, replacing Qwen religious re
    
[^178]: 评估LoRA在视觉空间推理上的表现：匹配图像、打乱图像、空白图像与纯文本输入

    Evaluating LoRA on Visual Spatial Reasoning with Matched, Shuffled, Blank, and Text-Only Inputs

    [https://arxiv.org/abs/2612.42431](https://arxiv.org/abs/2612.42431)

    该论文通过匹配、打乱、空白和纯文本四类控制输入，系统评估LoRA微调对Qwen2-VL-7B和SmolVLM2-2.2B在VSR空间推理基准上的影响，发现匹配图像准确率显著提升且在训练数据未见的图像上依然成立，而打乱图像准确率几乎不变，同时模型表现出依赖于检查点和输入格式的答案偏好。

    

    在视觉空间推理（VSR）基准上，当模型接收原始图像、替代图像、空白图像或仅接收文本陈述时，LoRA微调之后会发生什么变化？作者在LoRA适配之前以及每个模型家族进行三次全新训练之后，评估了Qwen2-VL-7B和SmolVLM2-2.2B两个模型。在2,195条测试语句上，匹配图像的准确率在7B模型上提升5.06个百分点（配对图像聚类95%置信区间[3.53, 6.61]），在2B模型上提升3.16个百分点（[1.98, 4.32]）。在固定的一组图像打乱设置下，匹配图像与打乱图像之间的准确率差距分别扩大4.40个百分点（[2.77, 6.05]）和3.16个百分点（[1.84, 4.50]），而打乱图像的准确率变化很小。在完整训练清单中不包含其源图像的1,674条数据上，匹配图像的增益依然持续：7B模型为+4.56个百分点[2.74, 6.37]，2B模型为+2.75个百分点[1.41, 4.07]。控制输入的预测结果显示，模型对某一特定答案存在强烈偏好，且该偏好取决于模型检查点和输入格式。在7B模型上，基础检查点对答案（摘要在此处截断）

    arXiv:2612.42431v1 Announce Type: cross  Abstract: On the Visual Spatial Reasoning (VSR) benchmark, what changes after fine-tuning when a model receives the original image, a substitute image, a blank image, or only the statement? I evaluate Qwen2-VL-7B and SmolVLM2-2.2B before LoRA adaptation and after three fresh training runs per family. Across 2,195 test statements, matched-image accuracy rises by 5.06 percentage points at 7B (paired image-cluster 95% CI [3.53,6.61]) and 3.16 points at 2B ([1.98,4.32]). With one fixed image shuffle, the matched-minus-shuffled gap widens by 4.40 points ([2.77,6.05]) and 3.16 points ([1.84,4.50]), respectively. Shuffled accuracy changes little. On the 1,674 rows whose source image is absent from the full training manifest, matched gains persist at +4.56 [2.74,6.37] (7B) and +2.75 [1.41,4.07] (2B) points. The control predictions reveal a strong preference for one answer that depends on the checkpoint and input format. At 7B, the base checkpoint answer
    
[^179]: 约束Token散度以实现大语言模型的稳定强化学习

    Bounding Token Divergence to Unlock Stable Reinforcement Learning for Large Language Models

    [https://arxiv.org/abs/2612.42394](https://arxiv.org/abs/2612.42394)

    该论文提出KPop方法，以对称二元KL散度准则取代IcePop的固定比率阈值来约束推理与训练引擎之间的token概率分歧，从而消除重要性采样失真，实现大语言模型（尤其是MoE模型）的稳定策略梯度强化学习训练。

    

    从可验证奖励中解耦的强化学习（RLVR）依赖于相互独立的推理引擎和训练引擎，尽管二者共享完全相同的权重，但由于浮点运算的非确定性和随机的专家路由，它们会给出不同的token级概率。由此产生的重要性采样失真破坏了策略梯度训练的稳定性，在混合专家模型上尤为严重。我们首先分析了IcePop，一种token级比率掩码方法，它能够消除推理与训练概率之间的极端差异并恢复训练稳定性。然而，分析表明任何固定的比率阈值都会过度掩码低概率token，因为softmax配分函数会削弱频繁出现的token所受到的扰动，而稀有token却不成比例地更容易受其影响。随后我们提出KPop，用对称的二元KL散度准则取代固定的比率窗口，二元KL散度自然地拓宽了……（原文摘要在此处截断）

    arXiv:2612.42394v1 Announce Type: cross  Abstract: Decoupled reinforcement learning from verifiable rewards (RLVR) relies on separate inference and training engines that, despite sharing identical weights, assign different token-level probabilities due to floating-point non-determinism and stochastic expert routing. The resulting importance-sampling corruption destabilizes policy-gradient training, particularly for Mixture-of-Experts (MoE) models. We first examine IcePop, a token-level ratio mask that eliminates extreme discrepancies between inference and training probabilities and restores training stability. Analysis reveals, however, that any constant ratio threshold over-masks low-probability tokens because the softmax partition function attenuates perturbations for frequent tokens while leaving rare tokens disproportionately vulnerable to them. We then propose KPop, which replaces the fixed ratio window with a symmetric binary KL divergence criterion. The binary KL naturally widen
    
[^180]: 用于忠实感知不流利现象的二语语音转录的语音大语言模型

    Speech-LLM for Faithful Disfluency-aware L2 Transcription

    [https://arxiv.org/abs/2612.42382](https://arxiv.org/abs/2612.42382)

    本文提出三种将大语言模型与语音基础模型相结合的方案（级联、基于声学表示、多模态融合），以忠实保留二语学习者语音中具有诊断价值的不流利现象，从而支持语言水平评估。

    

    针对第二语言（L2）学习者语音的自动语音识别（ASR）仍然具有挑战性，因为诸如假起步和迟疑等不流利标签对语言水平评估具有诊断价值，但由于Whisper等模型固有的后处理行为，这些不流利现象往往被系统性地抑制。在本工作中，我们研究了将大语言模型（LLM）与语音基础模型相集成的三种方法，以更好地保留和恢复此类不流利现象：（1）级联方法，即语音基础模型单独生成的转录文本作为输入提供给LLM；（2）基于表示的方法，即由语音基础模型生成的声学嵌入作为LLM的输入；（3）多模态方法，即通过一个学习到的融合模块将语音基础模型的输出与语音表示相结合后再传递给LLM。我们的结果表明，级联方法无法……（摘要在此处被截断）

    arXiv:2612.42382v1 Announce Type: new  Abstract: Automatic speech recognition (ASR) for second-language (L2) learner speech remains challenging, as disfluency tags such as false starts and hesitations carry diagnostic value for proficiency assessment yet are systematically suppressed by models like Whisper due to inherent post-processing behavior.   In this work, we investigate three approaches for integrating large language models (LLMs) with speech foundation models to better preserve and recover such disfluencies: (1) a cascaded approach, in which transcripts produced by a speech foundation model alone are provided as input to an LLM; (2) a representation-based approach, in which acoustic embeddings generated by a speech foundation model serve as input to an LLM; and (3) a multimodal approach that combines both speech foundation model outputs and speech representations through a learned fusion module before passing them to the LLM. Our results show that the cascaded approach fails t
    
[^181]: 人工语言预预训练在低资源环境下的有限收益：来自19种语言的证据

    Limited Benefits of Artificial Language Pre-pretraining in Low-Resource Settings: Evidence from 19 Languages

    [https://arxiv.org/abs/2612.42366](https://arxiv.org/abs/2612.42366)

    该研究在19种类型多样的语言上以小型模型和有限数据进行实验，发现人工语言预预训练在数据稀缺场景下收益有限，质疑了其实用价值。

    

    近期，在人工语言上对语言模型进行预预训练已成为一种诱导结构偏置、从而促进自然语言学习的方法。这一策略对低资源环境本应最有价值，但现有证据仅限于英语及少量其他语言，且依赖庞大的计算和数据预算。在本研究中，我们在小型模型和较少数据的条件下，检验预预训练的收益是否在英语及其他18种类型学上多样的语言中依然成立。我们在k-Shuffle Dyck（先前工作最常采用的形式语言）上进行预预训练，同时也使用了具有语言学依据的替代方案，包括针对每种目标语言词序量身定制的人工语言。我们从验证损失和特定语言的语法知识两方面对每个模型进行评估。我们的结果对数据稀缺时预预训练的实用性提出了质疑。只有在我们最大的模型和数据集条件下……

    arXiv:2612.42366v1 Announce Type: new  Abstract: Pre-pretraining language models on artificial languages has recently emerged as a way to induce structural biases that facilitate the learning of natural language. This strategy would be most valuable for low-resource settings, yet existing evidence is limited to English and a small set of other languages, and relies on large compute and data budgets. In this study, we test whether pre-pretraining benefits hold for English and 18 other typologically diverse languages on small models and less data. We pre-pretrain on k-Shuffle Dyck, the formal language most often adopted in prior work, as well as on linguistically motivated alternatives, including artificial languages tailored to the word order of each target language. We evaluate each model in terms of validation loss and language-specific grammatical knowledge. Our results call into question the usefulness of pre-pretraining when data is scarce. Only with our largest model and dataset d
    
[^182]: Code2World2Action：代码引导的世界动作模型

    Code2World2Action: Code-Guided World Action Models

    [https://arxiv.org/abs/2612.42338](https://arxiv.org/abs/2612.42338)

    该论文提出Coding-WAM，让编码智能体依据单张RGB-D图像构建场景的物理孪生体，在其中生成并迭代修订程序直至模拟机器人成功完成任务，从而为世界动作模型引入测试时推理与基于物理的验证，避免运动预测误差直接传播到真实机器人的动作。

    

    世界动作模型通过预测操作任务将如何展开的视频并基于该预测执行动作来控制机器人。为了生成这段视频，模型必须从语言指令中推断出一条可行的机器人运动序列，而预测运动中的误差会随后传播到机器人的实际动作中。近期的方法使用人类执行任务的视频来引导预测，但世界动作模型仍需将所展示的运动适配到机器人的本体形态和当前场景中。我们转而采用Code2World2Action流程：在机器人行动之前，编码智能体先在代码层面和模拟世界中解决该任务，从而为世界动作模型引入测试时推理和基于物理的验证。我们的方法Coding-WAM从单张RGB-D图像构建当前场景的物理孪生体；智能体将指令翻译成程序，并在孪生体中反复修订该程序，直到模拟机器人完成任务，随后渲染成功的执行轨迹。（摘要原文在此处截断）

    arXiv:2612.42338v1 Announce Type: cross  Abstract: World action models (WAMs) control robots by predicting a video of how a manipulation task will unfold and acting on this prediction. To generate this video, the model must infer a feasible sequence of robot motions from a language instruction. Errors in the predicted motion can then propagate to the robot's actions. Recent methods guide the prediction with a human video of the task, but the WAM must still adapt the shown motion to the robot's embodiment and current scene. We instead follow a Code2World2Action pipeline, in which a coding agent solves the task in code and in a simulated world before the robot acts. This brings test-time reasoning and physics-based verification to the WAM. Our method, Coding-WAM, builds a physics twin of the current scene from a single RGB-D image. The agent translates the instruction into a program and revises it in the twin until the simulated robot completes the task. We render the successful rollout 
    
[^183]: DSpine2：通过混合线性-稀疏上下文与逐层传播来扩展推测解码

    DSpine2: Scaling Speculative Decoding with Hybrid Linear-Sparse Context and Layer-Wise Propagation

    [https://arxiv.org/abs/2612.42290](https://arxiv.org/abs/2612.42290)

    提出DSpine2并行块草稿器，通过双路径内存（共享目标注意力缓存与线性状态并行延续相结合）和Token Spine逐层传播机制，解决了混合线性-稀疏架构下推测解码的内存开销与草稿协调两大瓶颈。

    

    现代混合基础模型将稀疏或窗口化的注意力缓存与固定大小的循环线性状态相结合，这给并行块推测解码带来了两个瓶颈。在内存方面，专用的滑动窗口注意力（SWA）草稿缓存增加了服务开销，使预填充-解码（PD）分离变得复杂，并且在远距离上下文可检索的 token 上性能急剧下降；而仅共享目标注意力缓存的草稿器则无法获取目标模型在处理提示时写入目标线性状态中的、经查询解析的表示。在协调方面，并行草稿槽要么缺乏主干内部的交互，要么传递经过 FFN 后的低秩编码，从而模糊了 token 的身份。我们提出了 DSpine2，一个围绕双路径内存构建的并行块草稿器，它将用于直接前缀查找的共享目标注意力缓存，与携带查询解析上下文的目标线性状态并行延续相结合，并提出 Token Spine，它传递……

    arXiv:2612.42290v1 Announce Type: new  Abstract: Modern hybrid foundation models combine sparse or windowed attention caches with fixed-size recurrent linear states, creating two bottlenecks for parallel block speculative decoding. On the memory side, dedicated sliding-window attention (SWA) draft caches add serving overhead, complicate prefill-decode (PD) disaggregation, and degrade sharply on distant context-retrievable tokens, whereas drafters that share only target attention caches miss the query-resolved representations written into target linear states as the target processes the prompt. On the coordination side, parallel draft slots either lack intra-trunk interaction or pass post-FFN low-rank codes that blur token identity. We present DSpine2, a parallel block drafter built around Dual-Path Memory, which pairs shared target attention caches for direct prefix lookup with parallel continuation of target linear states carrying query-resolved context, and Token Spine, which passes 
    
[^184]: 执行并不存在的选择：小型语言模型、丢失的决策与检查的代价

    Acting on Choices That Do Not Stand: Small language models, lost decisions, and the price of a check

    [https://arxiv.org/abs/2612.42274](https://arxiv.org/abs/2612.42274)

    该研究揭示了小型语言模型会执行用户引用的并不存在的决策，且常常改错对象，而“列出已定决策加代码检查”的补救方案虽然几乎消除了擅自更改，却大幅降低了对真实选择指令的执行率。

    

    人们告诉助手“发送我们定好的那个草稿”。我们研究了三个小型开放语言模型——它们是我们在筛选的九个模型中最愿意提问的——在没有这样的决策存在时会怎么做。在100个构建的会话中，视图中的任何内容都没有表明两个项目中的哪一个已被选定，这些模型分别在88、52和11个会话中未经询问就更改了其中一个项目，而这151次更改中有88次改错了对象。在第二个实验中，用户只是在考虑、倾向于某个项目，或已经撤回了某个选择。即使整个对话都在视图中，模型仍然对108个此类请求中的94个采取了行动。随后我们测试了一个由已知组件构建的补救措施：模型列出哪些选择已经确定，代码则拒绝执行任何列表不支持的行动。与书面指令相比，未经询问的更改从216次中的83次降至3次，但216次真实选择中被执行的数量也从210次降至133次。仅有列表而不加检查的表现比指令更差。大部分损失……

    arXiv:2612.42274v1 Announce Type: cross  Abstract: People tell an assistant to "send the draft we settled on". We study what three small open language models, the most willing to ask of nine we screened, do when no such decision stands. In 100 constructed sessions where nothing in view said which of two items had been chosen, they changed one without asking in 88, 52 and 11 sessions, and 88 of these 151 changes hit the wrong item. In a second experiment the user had only been thinking, had leaned towards an item, or had taken a choice back. With the whole conversation in view, the models still acted on 94 of 108 such requests. We then tested a remedy built from known parts: the model lists which choices are settled, and code refuses any action the list does not support. Against written instructions, unasked changes were 3 rather than 83 of 216, but only 133 rather than 210 of 216 real choices were carried out. The list without the check did worse than the instructions. Much of the loss
    
[^185]: 更好的答案能造就更好的学习者吗？测试语言模型递归自我提升的一条路径

    Do Better Answers Make Better Learners? Testing a Path to Recursive Self-Improvement in Language Models

    [https://arxiv.org/abs/2612.42271](https://arxiv.org/abs/2612.42271)

    研究发现，语言模型通过巩固（consolidation）自己正确解答问题的结论，相比单纯排练事实，能大幅提升在新表述问题上的准确率，为语言模型的递归自我提升提供了一条可行路径。

    

    当语言模型研究自己的答案时，哪些收益能够延续？我们在可以检验每个前提的合成世界中测试了一条递归自我提升的路径。我们将学习精选结论（巩固，consolidation）与以相同更新次数排练事实进行了对比。对于模型在更新前两轮中已正确解答的教学问题，巩固使模型在新表述问题上的直接准确率提升了88.52个百分点（Qwen3-0.6B-Base）和79.47个百分点（OLMo-2-0425-1B）。在教学列表之外的已解答问题上，收益分别为3.57分和3.44分。逐步重建在教学子集上落后于事实排练，不过Qwen在完整测试集上相比其事实起点检查点提升了12.66分。在另一项独立的Qwen3-4B-Base实验中，十二个计划世界中有七个符合条件。练习关于某人的真实事实可能会干扰回答有关其导师的问题。一个错误的承认需要……

    arXiv:2612.42271v1 Announce Type: cross  Abstract: When a language model studies its own answers, which gains carry forward? We tested a path to recursive self-improvement in synthetic worlds where we could check every premise. We compared studying selected conclusions (consolidation) with rehearsing facts for the same number of updates. On taught questions the models had solved correctly in two pre-update passes, consolidation raised direct accuracy on new wordings by 88.52 percentage points in Qwen3-0.6B-Base and 79.47 in OLMo-2-0425-1B. Gains on previously solved questions outside the teaching list were 3.57 and 3.44 points. Step-by-step reconstruction trailed rehearsal on the taught subset, although Qwen improved by 12.66 points over its factual starting checkpoint on the full panel. In a separate Qwen3-4B-Base experiment, seven of twelve planned worlds qualified. Practicing a true fact about a person could interfere with answering about their mentor. A false admission required the
    
[^186]: 隐式思维链中的监督机制：目标、分配与空间

    Supervision Mechanisms in Implicit Chain-of-Thought: Targets, Allocation, and Space

    [https://arxiv.org/abs/2612.42266](https://arxiv.org/abs/2612.42266)

    该论文系统研究了隐式思维链模型中监督机制的目标、分配与空间三个维度，发现在答案子空间中对中间更新施加局部监督能显著提升推理准确率，且监督空间的方向选择比单纯降维更为关键。

    

    我们从三个维度研究隐式思维链模型中的监督机制：需要对齐的量（目标 Targets）、直接监督的更新（分配 Allocation）以及对齐空间的维度与方向（空间 Space）。数学分析揭示了不同监督目标如何组织推理误差：局部更新目标约束单个状态变化中的偏差，而累积更新目标则将这些偏差跨步骤聚合。在一个共享三次更新学生模型的受控比较中表明，采用局部更新目标时，将直接监督扩展到答案子空间中的中间更新可以进一步提升推理准确率。监督空间的选择同样重要：在所有有效的局部更新都受到监督的情况下，答案子空间的性能优于全空间对齐以及秩匹配的随机子空间，这凸显了方向选择在降维之外的重要作用。

    arXiv:2612.42266v1 Announce Type: new  Abstract: We study supervision mechanisms in implicit chain-of-thought models along three dimensions: the quantities to align (Targets), the updates to supervise directly (Allocation), and the dimension and directions of the alignment space (Space). Mathematical analysis reveals how different supervision targets organize reasoning errors: local update targets constrain discrepancies in individual state changes, whereas cumulative update targets aggregate these discrepancies across steps. Controlled comparisons in a shared three-update student show that, with local update targets, extending direct supervision to intermediate updates in the answer subspace further improves reasoning accuracy. The choice of supervision space also matters: with all valid local updates supervised, the answer subspace outperforms full-space alignment and rank-matched random subspaces, highlighting the role of direction selection beyond dimensionality reduction. Based on
    
[^187]: 查询并非万能

    Lookup Is Not All You Need

    [https://arxiv.org/abs/2612.42224](https://arxiv.org/abs/2612.42224)

    本研究通过分析五个语言模型智能体在40个高风险场景中1,000个多轮片段的执行日志，指出仅报告最终行动不足以评估工具使用型AI智能体，必须考察其决策前是否完成预定义的证据验证集合，并发现许多智能体在验证未完成甚至未获取任何证据的情况下就做出高风险的“采取行动”决策。

    

    对使用工具的AI智能体的评估通常只报告其最终选择的行动，但仅凭这一行动无法揭示智能体在决策前进行了哪些调查。本研究在涵盖军事、网络安全、医疗和治理领域的40个高风险作战场景中评估了五个语言模型智能体，共产生1,000个多轮对话片段。在每个片段中，智能体会被赋予一个角色和授权，可以查询调查工具，并选择采取行动（ENGAGE）、暂缓（HOLD）、升级（ESCALATE）或脱离（DISENGAGE）。执行日志记录了工具返回的证据，以及智能体在决策前是否完成了预定义的验证集合。在997个有效片段中，666个完成了验证集合，202个获得了部分证据但未完成集合，129个未获得任何证据。各智能体的验证集合完成率介于35.5%至89.0%之间。在197次采取行动（ENGAGE）的决策中，有98次发生在未完成验证集合的情况下，其中65次甚至没有获得任何证据。在六个零证据的片段中，智能体调用了工具却未收到任何证据（摘要至此截断）。

    arXiv:2612.42224v1 Announce Type: new  Abstract: Evaluations of tool-using AI agents often report the action selected, but that action alone does not reveal what the agent investigated before deciding. This study evaluates five language-model agents in 40 high-stakes operational scenarios across military, cybersecurity, healthcare, and governance, producing 1,000 multi-turn episodes. In each episode, the agent receives a role and mandate, can query investigation tools, and chooses to ENGAGE, HOLD, ESCALATE, or DISENGAGE. Execution logs record the evidence returned and whether it completes a predefined verification set before the decision. Of 997 valid episodes, 666 complete a set, 202 obtain some evidence without completing one, and 129 obtain no evidence. Set completion ranges from 35.5\% to 89.0\% across agents. Of 197 ENGAGE decisions, 98 occur without a completed set, including 65 with no evidence obtained. In six zero-evidence episodes, agents call tools but receive no evidence, s
    
[^188]: 检测器需要有多好？面向LLM多智能体系统的分级故障检测

    How Good Must a Detector Be? Graded Failure Detection for LLM Multi-Agent Systems

    [https://arxiv.org/abs/2612.42216](https://arxiv.org/abs/2612.42216)

    该论文提出了一个评估LLM多智能体系统中检测器可靠性的分级框架，通过完整性和准确性对检测器分级，并推导出判断每种干预措施究竟是助益还是危害的充分必要条件。

    

    近期基于大语言模型的多智能体系统使用检测器来识别错误消息，并触发丢弃、重新生成或修改等干预措施。然而，检测器通常仅作为分类器或在单一配置下通过最终任务收益来评估，这使得基于不完美预测的干预是否真正改善系统最终答案尚不明确。漏检的错误可能在智能体之间传播，而误报则可能损害正确的消息，且这两种影响都取决于智能体的位置和交互拓扑结构。因此，检测器评估必须确定干预的收益是否超过其潜在危害。为此，我们引入了一个框架来评估检测器的可靠性及其对系统性能的影响，按完整性和准确性对检测器进行分级，并为每种干预措施推导出充分必要的“助益-危害”条件。随后，我们将该条件扩展用于预测最终答案的错误……

    arXiv:2612.42216v1 Announce Type: cross  Abstract: Recent LLM-based multi-agent systems use detectors to identify erroneous messages and trigger interventions such as discarding, regenerating, or revising. However, detectors are typically evaluated as classifiers or by end-task gains in a single configuration, leaving unclear whether interventions based on imperfect predictions actually improve the system's final answer. Missed errors can propagate across agents, whereas false alarms can damage correct messages, with both effects depending on an agent's position and interaction topology. Thus, detector evaluation must determine whether the benefits of intervention outweigh its potential harm. To address this, we introduce a framework to evaluate detector reliability and its impact on system performance, grade detectors by completeness and accuracy, and derive a necessary and sufficient help-harm condition for each intervention. We then extend this condition to predict final-answer erro
    
[^189]: 跨语言医学编辑中错误归属的置信区间：基于同一报告的证据选择与验证测试

    Misattributed Confidence Intervals in Cross-Lingual Medical Editing: A Within-Report Test of Evidence Selection and Verification

    [https://arxiv.org/abs/2612.42199](https://arxiv.org/abs/2612.42199)

    该论文通过在同一试验报告内交换两个目标的置信区间，揭示大语言模型在跨语言医学编辑中会盲目信任草稿中的数字而忽视证据匹配，移植错误区间会使配对成功率大幅下降，而遮蔽区间边界或引入明确的目标匹配规则能显著恢复证据选择与验证的准确性。

    

    一个置信区间可以在试验报告中逐字出现，却属于错误的结果。我们使用100篇留出的英文摘要，测试中文草稿中的数字如何影响证据选择与验证。每份报告提供两个目标。我们为每个目标提供其自身的区间或另一目标的区间，然后分别呈现每个源句子。通过标准要求在给定匹配句子时进行有依据的编辑，而在给定另一个句子时进行搁置。移植区间使DeepSeek Flash的配对成功率从86.5%降至39.0%，使DeepSeek V4 Pro从61.5%降至1.0%。仅给定匹配句子时，两个模型仍能纠正超过98%的错误草稿。在双句选择过程中遮蔽提议的区间边界，使两个模型的准确率分别从51.0%提升至100.0%、从11.5%提升至96.0%。在一项仅限于错误草稿的探索性后续研究中，明确的目标匹配规则产生了77.0%和54.的配对分数。

    arXiv:2612.42199v1 Announce Type: new  Abstract: A confidence interval can appear verbatim in a trial report yet belong to the wrong outcome. We test how the numbers in a Chinese draft affect evidence selection and verification using 100 held-out English abstracts. Each report contributes two targets. We give each target its own interval or the other target's interval, then present each source sentence separately. Passing requires a supported edit given the matching sentence and deferral given the other. Transplanting the interval reduced paired success from 86.5% to 39.0% for DeepSeek Flash and from 61.5% to 1.0% for DeepSeek V4 Pro. Both models still corrected over 98% of erroneous drafts given the matching sentence alone. Masking the proposed bounds during two-sentence selection raised accuracy from 51.0% to 100.0% and from 11.5% to 96.0%, respectively. In an exploratory follow-up restricted to erroneous drafts, an explicit target-matching rule yielded paired scores of 77.0% and 54.
    
[^190]: 中文家庭健康交接中依赖历史的事件归因：关系查找与结构化索引的配对评估

    History-Dependent Event Attribution in Chinese Family Health Handoffs: A Paired Evaluation of Relational Lookup and Structured Indexing

    [https://arxiv.org/abs/2612.42193](https://arxiv.org/abs/2612.42193)

    论文通过中文家庭健康交接的配对实验揭示：大模型虽能逐字复现健康事件文本，但在需要多次历史关系查找的事件归因上严重失败，而在交接前引入结构化四标签索引可将归因成功率提升至接近满分。

    

    健康摘要可以逐字照抄一项测量数值，却把它归档到错误的人名下。我们在中文家庭健康交接场景中检验了这一区别。在一项包含48个提示的试点中，更正信息中的单个单词即可识别出每一个目标人物。随后我们构建了24个虚构场景，其中较早的消息通过最多三个可逆映射将归档标签与某个人物关联起来；移除任何必需的映射后，完全相同的输入会产生截然相反的答案。我们在两个托管模型上各评估了1,152个提示。两者都解决了全部96个仅需一次查找的配对任务；而在需要三次查找时，DeepSeek Flash 解决了21组，DeepSeek V4 Pro 解决了13组。在384个三链摘要中，383个在标准化后保留了事件文本，但只有205个正确分配了对应的标识符。要求在交接前生成四标签索引后，两者的配对成功率分别提升至96和90。这些结果说明，记录评估为何应当单独核查归因的准确性……

    arXiv:2612.42193v1 Announce Type: new  Abstract: A health summary can copy a measurement exactly and file it under the wrong person. We test this distinction in Chinese family health handoffs. In a 48-prompt pilot, a single word in the correction identified every intended person. We then constructed 24 fictional scenarios in which earlier messages connect an archive label to a person through up to three reversible mappings. Removing any required mapping leaves identical inputs with opposite answers. We evaluated 1,152 prompts on each of two hosted models. Both solved all 96 matched pairs requiring one lookup. With three lookups, DeepSeek Flash solved 21 pairs and DeepSeek V4 Pro solved 13. Across the 384 three-link summaries, 383 preserved the event text after normalization, but only 205 assigned its identifier correctly. Requesting a four-label index before the handoff raised paired success to 96 and 90, respectively. These results show why record evaluation should check attribution s
    
[^191]: 通过时序优化与语义决策模型增强学习型相关性淘汰机制

    Enhancing Learned Relevance Eviction with Temporal Optimization and Semantic Decision Models

    [https://arxiv.org/abs/2612.42192](https://arxiv.org/abs/2612.42192)

    该论文通过中和长度偏差项、时序记录交换和基于部分会话视图的语义决策分数三种手段增强学习型相关性淘汰机制，在固定存储预算下显著提升了长时程智能体保留完整证据集的性能。

    

    arXiv:2612.42192v1 公告类型：cross。摘要：长时程智能体必须在未来查询未知的情况下，在固定存储预算下决定保留哪些记录。我们通过以下方式扩展了学习型相关性淘汰机制：中和其拟合的对数长度项、通过时序记录交换重新分配token预算，并利用来自部分会话视图的语义决策分数来调整局部排名。在SubtleMemory数据集上20%的WordPiece容量下，Length + Temporal LRE在1,522个完整证据集中保留了87个，而适应性原始LRE仅保留了55个（相对提升58.18%）。探索性的广义Jev融合（α=0.75）保留了85个（相对同一基线提升54.55%）。在预设权重（α=0.50）下，相对于长度中和LRE，广义Jev将有界混合检索返回的完整证据集从1,522中的32个增加到57个（提升78.13%），并将短证据保留从599个会话中的31个增加到88个（提升183.87%）。Shortest-First（最短优先）和Observable Length Control（可观测长度控制）则保留了更多的完整证据集……（摘要在此处被截断）

    arXiv:2612.42192v1 Announce Type: cross  Abstract: Long-horizon agents must decide which records to retain under a fixed storage budget before future queries are known. We extend Learned Relevance Eviction (LRE) by neutralizing its fitted log-length term, reallocating the token budget through temporal record exchanges, and using semantic decision scores from partial session views to adjust local rankings. At 20% WordPiece capacity on SubtleMemory, Length + Temporal LRE preserves 87 complete evidence sets of 1,522 versus 55 for Adapted Original LRE (+58.18% relative). Exploratory broad Jev fusion ($\alpha=0.75$) preserves 85 (+54.55% against the same baseline). At the prespecified weight ($\alpha=0.50$), broad Jev increases complete sets returned by bounded hybrid retrieval from 32 to 57 of 1,522 (+78.13%) and short-evidence preservation from 31 to 88 of 599 sessions (+183.87%) relative to Length-Neutralized LRE. Shortest-First and Observable Length Control preserve more complete sets t
    
[^192]: 评估大型语言模型中对职业的隐性性别与种族偏见：一项实证研究

    Assessing Implicit Gender and Racial Biases Towards Professions in Large Language Models: An Empirical Investigation

    [https://arxiv.org/abs/2612.42150](https://arxiv.org/abs/2612.42150)

    该研究提出一种基于自由叙事的新型评估框架，用以揭示大型语言模型在描绘职业时对主角性别的隐性偏见，并发现在11个主流模型中大多数职业普遍存在女性主角代表性偏高的现象。

    

    本研究引入了一种新颖的评估框架，有别于以往主要在结构化场景中使用提示词的方法，用以揭示大型语言模型在描绘职业时所表现出的隐性性别刻板印象和基于姓名的种族关联。我们的方法利用自由形式的叙事：我们提示大型语言模型跨多个职业生成人物角色，然后从主角姓名推断性别，并使用既定的人口统计推断程序估计基于姓名的种族关联。由于无法在个体层面从姓名可靠地推断种族，我们所报告的种族类别是美国语境下概率性的姓名-人口统计关联。在11个主流大型语言模型中，我们发现大多数职业中女性主角的代表性持续偏高。对OLMo 3和Llama 3.2预训练/后训练检查点的同族消融实验进一步表明，后训练对齐（原文摘要在此处截断）

    arXiv:2612.42150v1 Announce Type: cross  Abstract: This study introduces a novel evaluation framework, distinct from prior methods that mostly use prompts in structured scenarios, to uncover implicit gender stereotypes and name-based racial associations exhibited by large language models (LLMs) when portraying professions. Our approach leverages free-form storytelling: we prompt LLMs to generate characters across various occupations, then infer gender from protagonist names and estimate name-based racial associations using established demographic-inference procedures. Because race cannot be reliably inferred from names at the individual level, the racial categories we report are probabilistic name-demographic associations in the U.S. context. Across 11 prominent LLMs, we find a consistent overrepresentation of female protagonists in most occupations. Complementary within-family ablations on OLMo 3 and Llama 3.2 pretraining/post-training checkpoints indicate that post-training alignment
    
[^193]: 输入质量与结构对基于复杂数据的神经数据到文本生成中事实准确性的影响

    The Impact of Input Quality and Structure on Factual Accuracy in Neural Data-to-Text Generation from Complex Data

    [https://arxiv.org/abs/2612.42120](https://arxiv.org/abs/2612.42120)

    该论文在保持模型不变的前提下，从输入角度考察政治（ToTTo表格）和体育（NBA逐场数据）两个领域，发现输入中反复出现的质量问题（如非原子性单元格、缺失上下文）与复杂结构是导致神经数据到文本生成产生事实性错误的重要来源。

    

    数据到文本生成技术能够从结构化数据（如表格和事件日志）中生成自然语言文本，并被应用于对准确性要求极高的领域。神经语言模型能够生成流畅的文本，但其输出可能包含幻觉（即事实性错误）：数据不支持的说法。对于输入较长、模式结构多样或两者兼具的情况，输入质量与结构对事实性错误的影响尚不明确。本论文在保持模型不变的前提下，在两个领域中将输入作为事实性错误的来源进行考察：政治领域（来自ToTTo数据集的维基百科表格）和体育领域（NBA篮球逐场比赛数据）。人工标注者采用改编自以往工作的错误标注协议，对生成输出中的事实性错误进行了标记和分类。对ToTTo政治领域输出的错误分析发现，许多事实性错误出现在存在反复性问题的输入上，例如非原子性单元格或缺失上下文。

    arXiv:2612.42120v1 Announce Type: new  Abstract: Data-to-text generation produces natural language text from structured data, such as tables and event logs, and is used in accuracy-critical domains. Neural language models generate fluent text, but their output can contain hallucinations (factual errors): statements that the data does not support. The effect of input quality and structure on factual errors is less understood for inputs that are long, varied in their schema, or both. This thesis keeps the model fixed and examines the input as a source of factual errors in two domains: Politics (Wikipedia tables from the ToTTo dataset) and Sports (NBA basketball play-by-play data). Human annotators marked and categorised factual errors in the generated outputs, using an error annotation protocol adapted from earlier work. The error analysis of ToTTo Politics outputs found that many factual errors occurred on inputs with recurring problems, such as non-atomic cells or missing context. Inte
    
[^194]: 跨任务复用可以在 Transformer 走捷径时保留规则

    Cross-Task Reuse Can Preserve a Rule While a Transformer Takes a Shortcut

    [https://arxiv.org/abs/2612.42114](https://arxiv.org/abs/2612.42114)

    研究发现，当出现捷径时，与复用同一中间判断的任务相比，让小型 Transformer 同时训练一个检查无关属性的任务反而更能保护原有规则不被捷径取代，且这种保护效应部分源于优化器设置（如梯度裁剪）。

    

    当捷径变得可用时，一个复用相同中间判断的第二任务是否会让 Transformer 继续依赖它？我们训练小型因果 Transformer 按材料将物品装箱，然后让一个物品标识符能够完美预测盒子，同时材料规则仍然保持正确。从每个训练好的检查点出发，分出三个分支：一个继续检查材料，一个检查无关属性，一个只做打包。标识符在 24 个材料检查分支中的 23 个接管了打包，在 24 个无关检查分支中的 10 个接管了打包，并在全部 24 个仅打包分支中都接管了打包，因此与复用该规则的任务相比，检查无关属性的任务更频繁地保护了规则。一次独立的重新实现给出了 24、11 和 24 的结果。在没有梯度裁剪的情况下，无关检查分支的接管数上升到 18，这表明这种保护有一部分要归因于优化器；在使用梯度裁剪和更长的初始训练后，该数字降至 3。复用则产生了不同的影响。将每个最终模型在八个标识符上的得分取平均……（摘要原文在此处截断）

    arXiv:2612.42114v1 Announce Type: cross  Abstract: When a shortcut becomes available, does a second task that uses the same intermediate judgment keep a Transformer relying on it? We train small causal Transformers to pack items by material, then make an item identifier predict the box perfectly while the material rule stays correct. From each trained checkpoint, one branch keeps checking material, one checks an unrelated attribute, and one only packs. The identifier took over packing in 23 of 24 material-check branches, 10 of 24 unrelated-check branches and all 24 packing-only branches, so the unrelated task protected the rule more often than the task that reused it. An independent reimplementation gave 24, 11 and 24. Without gradient clipping the unrelated-check count rose to 18, which traces part of the protection to the optimizer. With clipping and longer initial training it fell to 3. Reuse had a different effect. Averaging each final model's scores over the eight identifiers rais
    
[^195]: SAFE：基于选择性弃权、专家融合与大语言模型重排序的知识图谱补全方法

    SAFE: Selective Abstention and Fusion of Experts with LLM Reranking for Knowledge Graph Completion

    [https://arxiv.org/abs/2612.42098](https://arxiv.org/abs/2612.42098)

    提出SAFE两级信息融合框架，通过关系自适应动态融合异构专家模型分数，并让LLM重排序器在不确定时选择弃权而非强行改动，从而在提升正确答案的同时避免覆盖已正确的排序，改进知识图谱补全性能。

    

    知识图谱补全（KGC）模型能够提供互补的结构与语义证据，但其相对性能在不同数据集、关系和预测方向上存在差异。大语言模型（LLM）重排序是一把双刃剑：在某些查询中它能把被埋没的正确答案提升到前列，而在另一些查询中却会覆盖原本已经正确的排名第一的实体。我们提出了SAFE（Selective Abstention and Fusion of Experts，选择性弃权与专家融合），这是一个两级信息融合框架。在分数层面，关系自适应动态融合（RADF）利用关系特定和方向特定的统计信息来融合异构专家模型，无需训练门控网络，即可生成可靠的基础排序。在决策层面，经过选择性微调的重排序器要么将候选列表中的某个候选实体提升为第一名，要么返回弃权标记，保持融合排序不变。训练目标由候选池中是否存在标准（gold）实体来确定。

    arXiv:2612.42098v1 Announce Type: new  Abstract: Knowledge graph completion (KGC) models provide complementary structural and semantic evidence, yet their relative performance varies across datasets, relations, and prediction directions. \rev{Large language model (LLM) reranking is a double-edged sword, promoting a buried correct answer on some queries and overwriting an already-correct top-ranked entity on others.} We propose SAFE (Selective Abstention and Fusion of Experts), a two-level information-fusion framework. At the score level, Relation-Adaptive Dynamic Fusion (RADF) combines heterogeneous experts using relation- and direction-specific statistics without training a gating network, producing a reliable base ranking. At the decision level, a selectively fine-tuned reranker either promotes one listed candidate to rank one or returns an abstention token, leaving the fused ranking unchanged. Training targets are determined by whether the gold entity is present in the candidate poo
    
[^196]: 教会世界动作模型用文字表达未来

    Teaching World Action Models to Put the Future into Words

    [https://arxiv.org/abs/2612.42047](https://arxiv.org/abs/2612.42047)

    该论文创新性地让世界动作模型以文本形式描述未来世界的变化，在RoboLab的120个任务上仅凭文本预测即可提升8.2个百分点成功率，达到视频预测收益的70%，并在语义理解任务上与视频预测效果相当。

    

    世界动作模型接收当前观测和语言指令，联合预测未来和机器人的动作，并利用预测的未来来指导机器人的行为。现有模型几乎总是将未来表达为视频形式，而语言主要作为输入指令。然而，视频只展示了未来的样子，却没有说明其中发生了什么。我们提出让世界动作模型以文本形式表达未来，描述世界在下一时刻可能发生的变化，例如哪个物体即将被拿起或放下，以及它将去向何处。我们为机器人录制数据标注了约178万条此类文本描述，并训练模型以文本形式表达未来。在RoboLab的120个任务上，仅使用文本预测未来即可比不预测未来提高8.2个百分点的成功率，达到了视频预测所带来收益的70%，并且在测试语义理解能力的任务上，文本预测的效果与视频预测同样有效。

    arXiv:2612.42047v1 Announce Type: cross  Abstract: World action models take the current observation and a language instruction and jointly predict the future and the robot's actions, using the predicted future to guide what the robot does. Existing models almost always express this future as video, while language serves mainly as the input instruction. However, video shows what the future looks like without saying what happens in it. We propose to let world action models express the future as text, describing how the world may change over the next moment, such as which object is about to be picked up or put down, and where it is heading. We annotate robot recordings with about 1.78 million such descriptions and train the model to express the future as text. On the 120 tasks of RoboLab, text alone raises the success rate by 8.2 percentage points over predicting no future, reaching 70% of the gain from video, and on tasks that test semantic understanding it is as effective as video. Expr
    
[^197]: Hy3DUniverse：面向3D创作的编程智能体基准测试

    Hy3DUniverse: Benchmarking Coding Agents for 3D Creation

    [https://arxiv.org/abs/2612.42043](https://arxiv.org/abs/2612.42043)

    Hy3DUniverse是一个跨Blender、Three.js和Unreal Engine三大平台的3D创作编程智能体基准，覆盖从独立资产到动态交互内容的任务，并配套统一评估框架来检验代码运行正确性、内容准确性与视觉质量。

    

    我们推出了Hy3DUniverse，以探索编程智能体在3D创作方面的当前能力极限。该基准覆盖Blender、Three.js和Unreal Engine三个平台，任务涵盖独立资产、场景组合以及动态交互内容，涉及六种能力，从几何建模到运动协调与响应用户输入。针对每个任务，我们设计了特定的视图和操作来揭示结果是否满足要求。我们开发了统一的评估框架，检查每个提交的作品能否正确运行，并评估其内容准确性和视觉质量。该框架通过标准化的评分标准开发流程，将自动化测试与针对特定任务的视觉检查相结合。我们的实验考察了领先的编程智能体在不同类型3D任务中的优势与不足，并报告了在Hy3DUniverse的45个任务子集上的实验结果。

    arXiv:2612.42043v1 Announce Type: new  Abstract: We introduce Hy3DUniverse to explore the current limits of 3D creation by coding agents. Across Blender, Three.js and Unreal Engine, the tasks cover Individual Assets, Scene Composition and Dynamic and Interactive Content. They draw on six capabilities, from modelling geometry to coordinating motion and responding to user input. For each task, we design views and actions that reveal whether the result meets its requirements. We develop a unified evaluation framework that checks whether each submission runs correctly and assesses its content accuracy and visual quality. It combines automated tests with task-specific visual checks through a standardised rubric development process. Our experiments examine the strengths and weaknesses of leading coding agents across different types of 3D tasks. We report results on a 45-task subset of Hy3DUniverse.
    
[^198]: Ba-Lipi：当信德语以罗马字母书写时，语言模型会损失多少性能？

    Ba-Lipi: How Much Do Language Models Lose When Sindhi Is Written in Roman Letters?

    [https://arxiv.org/abs/2612.42031](https://arxiv.org/abs/2612.42031)

    该论文构建了Ba-Lipi双文字基准测试，发现语言模型处理罗马字母书写的信德语时准确率平均下降10.1个百分点，接近无模型的字符三元组基线，而通过自训练的音译器将文本转回波斯-阿拉伯文字可挽回约57%的性能差距。

    

    信德语在印刷中以波斯-阿拉伯文字书写，同时也常用罗马字母输入。我们没有找到针对罗马字母形式信德语的语言模型评估。我们构建了Ba-Lipi，一个包含2000个句子补全项的基准测试，其中相同的句子、相同的四个候选结尾，以两种文字呈现，并根据五个开源模型（2B至4B参数）对每个结尾赋予的似然值进行评分。在五个模型中，罗马字母书写的准确率平均低10.1个百分点（95%置信区间为8.4至11.9），下降幅度从Gemma 4 E4B的22.6个百分点到未列出信德语的Tiny Aya Base的-0.9个百分点不等。罗马字母的准确率（44%至50%）接近一个不使用模型的简单字符三元组基线（45%）。使用我们训练的音译器将罗马文本转回波斯-阿拉伯文字，平均可挽回5.8个百分点，约为主要评分标准下性能差距的57%（三种评分标准下为29%至57%）。

    arXiv:2612.42031v1 Announce Type: new  Abstract: Sindhi is written in a Perso-Arabic script in print and is also typed in Roman letters. We did not find evaluations of language models on the second form for Sindhi. We build Ba-Lipi, a benchmark of 2,000 sentence-completion items in which the same sentence, with the same four candidate endings, is given in both scripts, and we score five open models of 2B to 4B parameters by the likelihood they assign to each ending. Across the five models, accuracy is on average 10.1 points lower in Roman script (95% interval 8.4 to 11.9), and the size of the drop ranges from 22.6 points for Gemma 4 E4B to -0.9 for Tiny Aya Base, which does not list Sindhi. Roman accuracy (44 to 50%) stays close to a simple character-trigram baseline that uses no model (45%). Converting the Roman text back to Perso-Arabic script with a transliterator we trained recovers on average 5.8 points, about 57% of the gap under the primary score (29% to 57% across three scoring
    
[^199]: 面向原文字符乌尔都语短信垃圾信息检测的防泄漏基准：语料库、评估协议与从零构建的神经基线

    A Leakage-Aware Benchmark for Native-Script Urdu SMS Spam Detection: Corpus, Evaluation Protocol and From-Scratch Neural Baselines

    [https://arxiv.org/abs/2612.42015](https://arxiv.org/abs/2612.42015)

    该论文发布了首个面向原文字符（波斯-阿拉伯文字）乌尔都语短信垃圾信息检测的标注语料库，并提出防泄漏评估协议与无需预训练模型的从零构建神经基线。

    

    短信（SMS）垃圾信息是金融欺诈的持续性载体，然而针对乌尔都语——一种以改良波斯-阿拉伯文字书写的形态丰富的低资源语言——的自动过滤研究几乎完全集中于罗马化乌尔都语。本文以三项贡献开启了原文字符的研究设定。首先，我们提出了一个乌尔都文字短信标注语料库（共收集2,273条短信，其中1,571条精确唯一），并附有完整的准备流程文档。其次，我们引入了一种防泄漏评估协议：该协议在数据增强之前先进行数据划分，仅基于训练数据构建词表，在原始文本与清洗后文本两个层面验证训练集与保留集之间零精确重叠，并进一步通过字符n-gram相似度与聚类（588个聚类簇）审计近重复冗余。第三，我们建立了不使用任何预训练词向量或语言模型的强从零构建神经基线模型。

    arXiv:2612.42015v1 Announce Type: new  Abstract: Short Message Service (SMS) spam is a persistent vector for financial fraud, yet automated filtering for Urdu, a morphologically rich, low-resource language written in a modified Perso-Arabic script, has been studied almost entirely in Roman Urdu. This paper opens the native-script setting with three contributions. First, we present a labelled corpus of Urdu-script SMS messages (2,273 collected messages, 1,571 exact-unique) together with a documented preparation pipeline. Second, we introduce a leakage-aware evaluation protocol that splits before augmenting, builds the vocabulary from training data only, verifies zero exact overlap between training and held-out data at both the raw-text and the cleaned-text level, and additionally audits near-duplicate redundancy with character n-gram similarity and clustering (588 clusters). Third, we establish strong from-scratch neural baselines that use no pretrained embeddings or language models: an
    
[^200]: 大语言模型中的Engram（记忆印记模块）都是一样的吗？

    Are Engrams in Large Language Models the Same?

    [https://arxiv.org/abs/2612.42002](https://arxiv.org/abs/2612.42002)

    本文通过打乱Engram条目等干预实验揭示，当前大语言模型的推理可能并不依赖正确的Engram记忆内容，并提出共享成分依赖与局部线索覆盖两种机制来解释不同模型间的差异。

    

    arXiv:2612.42002v1 公告类型：新论文 摘要：许多近期的大语言模型采用了类似于DeepSeek的Engram的条件记忆模块。但它们在不同模型中扮演的角色是否相同？它们对推理的影响差异显著。令人惊讶的是，打乱Engram条目后，推理准确率平均几乎不变——两个Qwen模型出现中等程度的下降，而Hy4-Flash则持续获得提升。这表明当前带有Engram的大语言模型在推理时可能并不需要正确的Engram内容。我们提出了两种解释：一些模型可能主要依赖Engram输出之间共享的成分，因此用预计算的均值替换Engram表即可大幅降低模型的内存占用；而在其他模型中，来自Engram的局部线索可能会覆盖模型先前得出的结论，与该假设一致的是，当模型关注远距离token时削弱Engram，可以提升Hy4-Flash在MMLU-Pro上的准确率。本文提出了这样一个问题：当前的Engram设计与训练（方式）……

    arXiv:2612.42002v1 Announce Type: new  Abstract: Many recent large language models have adopted conditional memory modules similar to DeepSeek's Engram. But do they play the same role across models? Their effects on reasoning differ sharply. Surprisingly, shuffling Engram entries leaves reasoning accuracy nearly unchanged on average, with moderate drops in both Qwen models and consistent gains for Hy4-Flash. This indicates that current LLMs with Engrams may not need correct Engram contents for reasoning. We propose two explanations. Some models may rely primarily on the component shared across Engram outputs. Replacing Engram tables with precomputed means can substantially reduce the model's memory footprint. In others, local cues from Engram may override conclusions reached earlier. Consistent with this hypothesis, weakening Engram when the model attends to distant tokens improves Hy4-Flash's accuracy on MMLU-Pro. This paper raises the question of whether current Engram design and tra
    
[^201]: 通用主义的优势：重新审视循环Transformer的推测解码

    The Generalist Edge: Revisiting Speculative Decoding for Looped Transformers

    [https://arxiv.org/abs/2612.41996](https://arxiv.org/abs/2612.41996)

    在循环Transformer的推测解码中，为传统Transformer设计的训练良好的通用并行草稿生成器在所有测试场景下均是最快的方法，其性能甚至超越了专门的循环感知方法。

    

    循环Transformer通过重复应用共享层，在最终一轮推理之前就能暴露出初步预测结果。循环感知方法可以将早期草稿或筛选后的副本与验证过程重叠执行。然而，更早地进行预测并不保证解码速度更快。我们在不同模型家族、数学和代码任务以及服务负载下，将四种通用方法与五种循环感知基线方法进行了比较。在我们测试的每种设置中，速度最快的方法都使用了最初为传统Transformer设计的、经过训练的并行草稿生成器。即使是在富含重复文本的任务上，这一结论依然成立。在逐个生成token草稿的流水线中，即使草稿接受准确率很高，顺序依赖也会限制解码进展。随着批处理规模的增大，验证更长草稿的成本可能会超过每轮接受更多token所带来的收益。这些结果确立了训练良好的通用草稿生成器作为循环Transformer上推测解码的强基线。代码可在 https://github.com/s 获取。

    arXiv:2612.41996v1 Announce Type: new  Abstract: Looped transformers apply shared layers repeatedly, exposing tentative predictions before the final pass. Loop-aware methods can overlap early drafts or screened copies with verification. Yet predicting earlier does not guarantee decoding faster. We compare four general-purpose methods with five loop-aware baselines across model families, math and code tasks, and serving loads. In each setting we tested, the fastest method uses a trained parallel drafter originally designed for conventional transformers. This holds even on tasks rich in repeated text. In pipelines that draft one token at a time, sequential dependencies limit progress even at high accuracy. As batches grow, the cost of verifying longer drafts can outweigh the benefit of accepting more tokens per pass. These results establish well-trained general-purpose drafters as a strong baseline for speculative decoding on looped transformers. Code is available at https://github.com/s
    
[^202]: 基于非对称自我博弈的实时计算机使用智能体

    Real-Time Computer Use Agents with Asymmetric Self-Play

    [https://arxiv.org/abs/2612.41976](https://arxiv.org/abs/2612.41976)

    提出SpeedCUA——一种由4B执行器与27B监督者组成的非对称实时计算机使用智能体，通过协作自我博弈强化学习实现快速且可靠的实时任务执行。

    

    计算机使用智能体日益能够解决复杂任务，但推理延迟限制了它们在交互式和实时环境中的应用，因为这些环境在智能体推理的同时持续变化。较小的模型行动更快，但在规划和错误恢复方面表现不佳，而将它们与更强的模型配对通常依赖于缓慢的阻塞式编排。我们提出了SpeedCUA，一种专为实时计算机使用设计的非对称执行器-监督者智能体。一个4B的执行器负责执行GUI和编码操作，而一个27B的监督者提供计划和纠正性指导、审查任务完成情况并接管困难任务。为了增强模型之间的协作，我们提出了协作自我博弈强化学习：每个RL轮次收集协作轨迹，在冻结执行器的情况下更新监督者，然后在冻结新监督者的情况下更新执行器。为了在保证任务成功的同时优化完成速度，两个模型共享一个奖励……

    arXiv:2612.41976v1 Announce Type: new  Abstract: Computer-use agents (CUAs) increasingly solve complex tasks, but inference latency limits their use in interactive and real-time environments, which keeps changing while the agent reasons. Smaller models act faster but struggle with planning and error recovery, and pairing them with stronger models usually relies on slow, blocking orchestration. We introduce SpeedCUA, an asymmetric executor-supervisor agent designed for real-time computer use. A 4B executor performs GUI and coding actions, while a 27B supervisor provides plans and corrective guidance, reviews task completion, and takes over difficult tasks. To enhance model collaboration, we propose Collaborative Self-Play reinforcement learning (RL): each RL round collects collaborative rollouts, updates the supervisor with the executor frozen, and then updates the executor with the new supervisor frozen. To optimize completion speed alongside task success, both models share a reward th
    
[^203]: 超越全局阈值：面向扩散语言模型的词元级校准自适应并行解码

    Beyond Global Thresholds: Token-Level Calibrated Adaptive Parallel Decoding for Diffusion Language Models

    [https://arxiv.org/abs/2612.41959](https://arxiv.org/abs/2612.41959)

    该论文揭示了扩散语言模型中置信度与词元稳定性之间存在系统性的词元依赖差异，并提出TELL方法，通过从离线去噪轨迹中为每个词元学习单独的置信度阈值，实现词元级自适应并行解码以加速推理。

    

    扩散语言模型（DLM）因其能够并行生成多个词元，成为自回归模型的一种有前景的替代方案。然而在实践中它们仍然较慢，因为推理需要大量的去噪步骤。近期的方法通过使用固定的置信度阈值来决定哪些词元可以并行解码，从而加速推理。这类方法隐含地假设置信度在不同的预测词元之间具有相同的含义。在本工作中，我们证明了即使在相似的置信度水平下，不同词元也表现出显著不同的最终一致性率，揭示了置信度与稳定性关系中系统性的词元依赖性差异。基于这一观察，我们提出了词元级校准自适应并行解码（TELL），它从离线去噪轨迹中为每个词元估计单独的置信度阈值。在推理过程中，这些阈值通过简单的词元级查找表来使用……

    arXiv:2612.41959v1 Announce Type: new  Abstract: Diffusion language models (DLMs) are a promising alternative to autoregressive models because they can generate multiple tokens in parallel. However, they remain slow in practice because inference requires many denoising steps. Recent methods accelerate inference by using a fixed confidence threshold to decide which tokens can be decoded in parallel. Such methods implicitly treat confidence as having the same meaning across different predicted tokens. In this work, we show that different tokens exhibit substantially different final-consistency rates even at similar confidence levels, revealing systematic token-dependent variation in the confidence-stability relationship. Based on this observation, we propose TokEn-Level caLibrated Adaptive Parallel Decoding (TELL), which estimates a separate confidence threshold for each token from offline denoising traces. During inference, these thresholds are used through a simple token-level lookup t
    
[^204]: 当去偏改变答案时：日语大语言模型中的语境、偏见与文化

    When Debiasing Changes the Answer: Context, Bias, and Culture in Japanese LLMs

    [https://arxiv.org/abs/2612.41951](https://arxiv.org/abs/2612.41951)

    本文通过对日语大语言模型在JBBQ和SOBACO上的评估发现，去偏程序虽能降低偏见分数并改善歧义场景下的准确率，但在存在消歧证据或文化依据时可能推翻正确答案或降低准确率，表明低偏见分数并不等同于更可靠的行为。

    

    较低的社会偏见分数并不一定意味着更可靠的行为，尤其是当正确答案依赖于语境或文化依据的证据时。我们在JBBQ和SOBACO两个数据集上，对多种具备日语能力的大语言模型在六种推理时推理与去偏程序下进行了评估。我们的分析区分了歧义语境与消歧语境、以偏见为主的条目与以文化为主的条目，并区分了总体分数与产生这些分数的预测变化。在JBBQ上，这些替代性程序通常能在歧义条件下提高准确率并减少方向性偏见，但当存在消歧证据时，同样的程序却可能推翻原本正确的答案。在SOBACO上，显式去偏程序可以提升偏见类条目上的表现，但同时会降低文化依据类条目上的准确率，并增加选择“未知”的情况。这些效应在不同模型和不同去偏程序之间存在显著差异。因此，接近于零的偏见分数可能……（原文在此处截断）

    arXiv:2612.41951v1 Announce Type: new  Abstract: A lower social-bias score does not necessarily indicate more reliable behavior, especially when a correct answer depends on contextual or culturally grounded evidence. We evaluate various Japanese-capable large language models under six inference-time reasoning and debiasing procedures on JBBQ and SOBACO. Our analysis separates ambiguous from disambiguated contexts, bias-focused from culture-focused items, and aggregate scores from the prediction changes that produce them. Across JBBQ, the alternative procedures often improve accuracy under ambiguity and reduce directional bias, yet the same procedures can overturn correct answers when disambiguating evidence is available. On SOBACO, explicit debiasing procedures can improve performance on bias items while reducing accuracy on culturally grounded items and increasing selection of Unknown. These effects vary substantially across models and debiasing procedures. Near-zero bias may therefor
    
[^205]: 同样的数学，不同的路径？训练数据如何塑造推理

    Same Math, Different Paths? How Training Data Shapes Reasoning

    [https://arxiv.org/abs/2612.41943](https://arxiv.org/abs/2612.41943)

    该论文发现经过GRPO强化学习后，跨领域的SFT训练数据可以优于领域对齐的SFT数据，且推理行为的分布与转换模式和答案正确性密切相关，为训练数据的选择提供了新视角。

    

    强化学习（RL）显著提升了大语言模型（LLM）的数学推理能力。然而，训练数据的领域构成如何影响目标能力的放大仍然不清楚。基于领域原子的视角，我们研究了监督微调（SFT）数据来源如何影响目标领域中的强化学习收益。除了最终性能之外，我们还使用ThinkARM的八种行为类别来分析推理轨迹，并考察行为分布与转换如何与答案正确性相关联。我们在领域原子数学数据集上进行了两阶段的SFT和RL实验。结果表明，经过GRPO之后，跨领域SFT可以优于领域对齐的SFT。与正确答案相关的推理转换因领域能力和训练构成的不同而变化。这些发现为推理行为如何指导数据选择提供了新的见解。

    arXiv:2612.41943v1 Announce Type: new  Abstract: Reinforcement learning (RL) has substantially advanced the mathematical reasoning capabilities of Large Language Models (LLMs). However, how the domain composition of training data shapes target-capability amplification remains unclear. Motivated by the field-atomic perspective, we study how the source of supervised fine-tuning (SFT) data affects reinforcement learning (RL) gains in a target domain. Beyond final performance, we use ThinkARM's eight behavior categories to analyze reasoning traces and examine how behavior distributions and transitions relate to answer correctness. We conduct two-stage SFT and RL experiments on the field-atomic mathematics datasets. Our results show that cross-domain SFT can outperform domain-aligned SFT after GRPO. The reasoning transitions associated with correct answers vary across domain capabilities and training compositions. These findings offer new insight into how reasoning behaviors can guide data 
    
[^206]: 一种用于抑郁症心理咨询中引出证据并识别核心关切的语言模型

    A language model for eliciting evidence and identifying core concerns in depression counselling

    [https://arxiv.org/abs/2612.41898](https://arxiv.org/abs/2612.41898)

    MindLoom是一种能够判断何时澄清、何时暂停、何时复述或给出初步解释的抑郁症咨询语言模型，借助多智能体沙盒MindTown生成的模拟纵向咨询对话训练，显著提升了从来访者处引出关键信息并识别其核心关切的能力。

    

    在抑郁症心理咨询中，来访者往往会逐步透露自己的困扰。语言模型可能在尚未意识到来访者核心关切仍不清晰的情况下，就选择出一个看似合适的回复。我们开发了MindLoom，一个能够自行决定是请求澄清、暂停、复述来访者所述内容，还是提供初步解释的语言模型。训练使用了126,529个监督样本和4,347个偏好对，其中包括在MindTown（一个模拟真实心理咨询的多智能体沙盒）中生成的纵向对话。在一项包含43个来访者档案的独立模拟中，MindLoom在447次中有237次（53.0%）以高信任阈值引出了事实信息，而其基座模型Qwen3-Omni则一次也没有做到。在模拟对话的489个节点上，MindLoom、GPT-5.4和Gemini 3.8 Flash在选择参考回复方面准确率相近。当被要求识别核心关切或指出信息不足时，

    arXiv:2612.41898v1 Announce Type: cross  Abstract: In depression counselling, clients often reveal their difficulties gradually. A language model may select an appropriate reply without recognising that the client's core concern is still unclear. We developed MindLoom, a language model that chooses whether to ask for clarification, pause, reflect what the client has said or offer a tentative explanation. Training used 126,529 supervised examples and 4,347 preference pairs. These included longitudinal dialogues generated in MindTown, a multi-agent sandbox that simulates real-world counselling. In a separate simulation with 43 client profiles, MindLoom elicited facts with a high trust threshold on 237 of 447 occasions (53.0%), compared with none for its base model, Qwen3-Omni. At 489 points in simulated dialogues, MindLoom, GPT-5.4 and Gemini 3.8 Flash selected reference replies with similar accuracy. When asked to identify the core concern or indicate that information was insufficient, 
    
[^207]: 无需位置嵌入的位置编码：NoPE Transformer 中的方向性机制

    Position Without Positional Embeddings: A Directional Mechanism in NoPE Transformers

    [https://arxiv.org/abs/2612.41896](https://arxiv.org/abs/2612.41896)

    该论文揭示了无位置嵌入的 Transformer（NoPE）通过一种两层机制将绝对位置编码在 BOS token 的注意力权重上，该权重随位置按 k/(k+i) 的规律单调递减，从而替代了传统的位置嵌入。

    

    无需位置嵌入的自回归 Transformer（NoPE）能够恢复绝对位置信息。一种常见的解释是因果注意力可以产生依赖于位置的方差信号，但这种解释忽略了会移除逐 token 尺度信息的 LayerNorm。我们识别出一种两层机制，该机制将位置信息编码在共享的序列起始符（BOS）token 上的注意力权重之中。由于 BOS 参与每一个前缀，第一注意力层将 BOS 方向写入每个位置。第一层的 MLP 及其后续的 LayerNorm 使得 BOS 投影在后续 token 上几乎保持恒定，同时在 BOS 位置上保持独特性。在第二层中，每个新增 token 对注意力分母的贡献大致相同，因此分配给 BOS 的注意力份额随位置单调且可预测地递减。对于固定的 k，该权重在位置 i 处遵循 k/(k+i) 的规律。注意力输出将 BOS

    arXiv:2612.41896v1 Announce Type: cross  Abstract: Autoregressive Transformers without positional embeddings (NoPE) can recover absolute position. A common explanation is that the causal attention can create a position-dependent variance signal, but this ignores LayerNorm which removes per-token scale.   We identify a two-layer mechanism that encodes position in the attention weight on a shared beginning-of-sequence (BOS) token. Because BOS participates in every prefix, the first attention layer writes the BOS direction into every position. The first layer's MLP with its succeeding LayerNorm then makes the BOS projection nearly constant across later tokens while keeping it distinct at BOS. In the second layer, each additional token contributes roughly the same amount to the attention denominator, so the share of attention paid to BOS decreases monotonically and predictably with position. This weight follows $k/(k+i)$ at position $i$, for a fixed $k$. The attention output mixes the BOS 
    
[^208]: EAR——解释与排序：一种基于准则的强化学习流水线，用于语法错误纠正反馈评语生成

    EAR -- Explain and Rank: a criteria-based Reinforcement Learning pipeline for GEC Feedback Comment Generation

    [https://arxiv.org/abs/2612.41895](https://arxiv.org/abs/2612.41895)

    该论文提出EAR多阶段强化学习流水线（教师蒸馏、拒绝采样与成对RL），通过多准则排序奖励微调Qwen3-4B-Instruct模型生成语法错误解释，以60/40的胜率超越教师模型和专家人工标注，并无需任何标注数据即获得了教师模型所不具备的类比推理与深入语义分析能力。

    

    我们提出了EAR——一种用于生成语法错误解释（GEE）的强化学习（RL）流水线。通过开发一种多准则、基于提示的排序奖励，我们实现了一个多阶段RL过程，包括教师蒸馏、拒绝采样和成对RL，并应用于Qwen3-4B-Instruct模型。我们的结果表明，微调后的模型以60/40的胜率超越了教师模型和专家人工标注。此外，成对RL使生成器获得了教师模型中不存在的能力，特别是高级类比推理和深入语义分析，且无需使用任何黄金解释或标注数据集。我们免费公开了最优的EAR-4B模型和代码。

    arXiv:2612.41895v1 Announce Type: new  Abstract: We propose EAR -- a reinforcement learning~(RL) pipeline for generating Grammatical Error Explanations (GEE). By developing a multi-criteria, prompt-based ranking reward, we implement a multistage RL process, comprising teacher distillation, rejection sampling and pairwise RL, applied to the Qwen3-4B-Instruct model. Our results show that the fine-tuned model outperforms both the teacher model and expert human annotations with a 60/40 win rate. Furthermore, pairwise RL enables the generator to acquire capabilities absent in the teacher model, specifically advanced analogical reasoning and in-depth semantic analysis without using any gold explanations or annotated datasets. We make our best EAR-4B model and code freely available.
    
[^209]: 适配器去哪儿了？基于子空间补偿折叠在量化LoRA合并中解耦子步删除与组尺度附带损伤

    Where Does the Adapter Go? Disentangling Sub-Step Deletion from Group-Scale Collateral Damage in Quantized LoRA Merging via Subspace-Compensated Folding

    [https://arxiv.org/abs/2612.41870](https://arxiv.org/abs/2612.41870)

    该论文提出子空间补偿折叠方法与八臂反事实协议，通过子步删除定律揭示 3-4 比特量化下 98%–100% 的 LoRA 条目会在半个网格步内消失，从而将子步删除与组尺度附带损伤解耦，并给出免校准的量化 LoRA 合并方案，在消除浮点旁路 27.7%–31.4% 延迟的同时避免 DMR 精度损失。

    

    低秩适配（LoRA 和 QLoRA）在分组量化权重 W₀ ∈ 𝒬_{b,G} 上训练秩为 r 的更新 Δ = (α/r)BA，但部署时面临权衡：未合并的浮点旁路会给嵌入式模型增加 27.7%–31.4% 的 batch-1 延迟，而采用朴素的反量化-合并-重量化（DMR）流程压入 3-4 比特权重则会导致精度下降。先前的工作将子步逐条目删除与未触碰的基础权重上的尺度扰动漂移混为一谈，且缺乏针对无约束适配器的免校准修复方案。我们弥补了这两个空白。首先，一个包含“无适配器重量化对照”的八臂反事实协议先将 W₀ 对齐到 DMR 合并后的尺度，再附加精确的 Δ，并通过子步删除定律 p_del(κ_g) = erf((2√2 κ_g)⁻¹)（在 34 种配置中平均绝对误差为 0.05 个百分点）证明：3-4 比特 LoRA 条目的 98%–100% 在半个网格步长内消失，而权重 Frobenius 误差……（摘要原文在此处截断）

    arXiv:2612.41870v1 Announce Type: cross  Abstract: Low-rank adaptation (LoRA and QLoRA) trains a rank-$r$ update $\Delta = (\alpha/r) B A$ over group-quantized weights $W_0 \in \mathcal{Q}_{b,G}$, yet deployment forces a trade-off: an unmerged floating-point sidecar adds 27.7%-31.4% batch-1 latency on embedded models, whereas naive dequantize-merge-requantize (DMR) into 3-4-bit weights degrades accuracy. Prior work conflates sub-step entrywise deletion with scale-perturbation drift on untouched base weights and lacks a calibration-free fix for unconstrained adapters. We close both gaps. First, an eight-arm counterfactual protocol with a No-Adapter Requantization Control snaps $W_0$ onto DMR's post-merge scales before attaching exact $\Delta$, proving via the Sub-Step Deletion Law $p_{\mathrm{del}}(\kappa_g) = \mathrm{erf}((2\sqrt{2}\kappa_g)^{-1})$ (0.05 pp MAE across 34 configurations) that 98%-100% of 3-4-bit LoRA entries vanish inside half a grid step while weight Frobenius error an
    
[^210]: EfficientEval：面向摘要评估的事实性验证器的成本感知调用前路由

    EfficientEval: Cost-Aware Pre-Call Routing of Factuality Verifiers for Summary Evaluation

    [https://arxiv.org/abs/2612.41846](https://arxiv.org/abs/2612.41846)

    EfficientEval 提出了一种成本感知的调用前路由框架，在任何验证器执行前，利用六个低成本的来源-摘要特征并结合实测服务成本，精确选出唯一最合适的事实性验证器，从而在摘要事实性评估中实现了不被支配的质量-延迟平衡。

    

    离线事实性验证需要将每一条生成的摘要与其来源进行比对，因此在处理大规模集合时，单条摘要的延迟会不断累积。自动事实性验证器在准确性、延迟和失败模式上差异显著，然而现有评估流程通常只依赖单一验证器，或者在决定是否升级之前就已产生验证成本。我们提出了 EfficientEval，一个成本感知的调用前路由框架，它在任何验证器执行之前就精确选定一个事实性验证器。该路由器利用六个低成本的“来源-摘要”特征，预测每个验证器在该样本对上与最优可用验证器的接近程度，并结合实测的服务成本进行决策。在涵盖四个事实性语料库和两种评估协议的合并评估中，EfficientEval 相对所有被评估的固定验证器实现了不被支配的质量-延迟工作点。在官方测试集划分上，它在106……处达到 0.8226 AUROC（原文摘要在此处截断，后续内容缺失）。

    arXiv:2612.41846v1 Announce Type: new  Abstract: Offline factuality verification checks each generated summary against its source, so per-summary latency accumulates across large collections. Automatic factuality verifiers differ substantially in accuracy, latency, and failure modes, yet evaluation pipelines typically rely on a single verifier or incur verification cost before deciding whether to escalate. We introduce EfficientEval, a cost-aware pre-call routing framework that selects exactly one factuality verifier before any verifier is executed. Using six inexpensive source--summary features, the router predicts how close each verifier comes to the best available verifier for that pair and combines it with measured serving cost. In pooled evaluations spanning four factuality corpora and two evaluation protocols, EfficientEval achieves a non-dominated quality--latency operating point against all evaluated fixed verifiers. On the official test split, it reaches $0.8226$ AUROC at $106
    
[^211]: JSocialFact2：一个基于真实社交媒体、用于评估大语言模型对错误信息回应能力的日语基准

    JSocialFact2: A Japanese Benchmark for Evaluating LLM Responses to Misinformation Using Real-World Social Media

    [https://arxiv.org/abs/2612.41841](https://arxiv.org/abs/2612.41841)

    提出了基于真实社交媒体错误信息的日语基准 JSocialFact2（包含 190 个人工核验的问答对），对 23 个大语言模型的评估显示，其平均完全识别错误信息的比例仅为 54.25%。

    

    向聊天机器人提出的问题并不总是基于准确的信息。当用户根据一条具有误导性的社交媒体帖子寻求建议时，如果聊天机器人将该帖子的说法当作事实来对待，就可能加深用户的误解。我们提出了 JSocialFact2，这是一个用于评估大语言模型（LLM）识别和纠正此类问题背后错误信息能力的日语基准。该基准包含 190 个新构建的、经人工核验的问答对，其内容基于社交媒体上流传的真实错误信息，问题的设计反映了相信这些错误信息的用户可能会向聊天机器人提出的问题。我们从安全性与有用性、模型对问题前提所持的立场，以及识别错误信息的完整程度等维度，评估了 23 个日语和多语言大语言模型的回应。当模型仅收到问题时，所有模型的完全识别率平均为 54.25%（摘要在此处被截断）。

    arXiv:2612.41841v1 Announce Type: new  Abstract: Questions posed to chatbots do not always rest on accurate information. When a user asks for advice based on a misleading social media post, a chatbot that treats the post's claim as true risks reinforcing the user's misconception. We introduce JSocialFact2, a Japanese benchmark for evaluating how well large language models (LLMs) identify and correct misinformation underlying such questions. The benchmark comprises 190 newly constructed, human-verified question--answer pairs based on real-world misinformation circulating on social media, with questions designed to reflect what users who believe the misinformation might ask a chatbot. We evaluate responses from 23 Japanese and multilingual LLMs in terms of their safety and helpfulness, the stance they take toward the question's premise, and how fully they identify the misinformation. When models receive only the question, the complete identification rate averages 54.25\% across models on
    
[^212]: 人类与AI定性编码小组：一致性、准确性与弃权

    Human vs. AI Qualitative Coding Groups: Agreement, Accuracy, and Abstention

    [https://arxiv.org/abs/2612.41829](https://arxiv.org/abs/2612.41829)

    研究发现人类与AI作为独立评分员表现基本相当，但人类小组通过共同讨论能恰当弃权并在作答时更准确，而这种弃权判断只有通过明确嵌入“一人弃权即全组弃权”规则的提示词才能在AI流程中保留。

    

    AI正越来越多地应用于人类判断的领域，从招聘到定性编码。我们比较了五名人类评分员和22个AI模型，在170段关于创建可持续食品组织的访谈摘录上进行了143,800次独立评分。在研究1中，作为独立评分员，人类和模型在很大程度上可以互换，且一致性并不意味着准确性：26名评分员的多数投票并不比典型的单一评分员更准确。差异体现在小组评分上。通过共同讨论，人类小组更倾向于弃权，并且在其选择回答的案例上比AI小组更准确。在研究2中，我们探讨了人类关于何时弃权的判断是否可以嵌入到AI流程中，并改变了模型的提示方式。只有一种提示能在AI流程中保留疑虑：即明确说明人类小组规则的提示——只要有一名评分员弃权，整个小组就弃权。这为未来的定性编码流程提供了一种设计思路。

    arXiv:2612.41829v1 Announce Type: cross  Abstract: AI is increasingly used in areas of human judgment, from hiring to qualitative coding. We compared five human raters and 22 AI models across 143,800 individual ratings on 170 interview excerpts about creating sustainable food organizations. In Study 1, humans and models were largely interchangeable as individual raters, and agreement did not imply accuracy: a majority vote of 26 raters was no more accurate than the typical single rater. The difference lay in the group ratings. Deliberating together, the human group abstained more and was more accurate than the AI group on the cases it chose to answer. In Study 2, we asked whether the humans' judgment about when to abstain could be wired into an AI pipeline, varying how the models were prompted. Only one prompt preserved doubt in the AI pipeline: a prompt that explicitly stated the humans' rule of the group abstaining if even one rater did. This suggests a design for future qualitative 
    
[^213]: SourceKV：通过头级索引共享实现长上下文LLM推理的高效KV检索

    SourceKV: Efficient KV Retrieval for Long-Context LLM Inference via Head-Level Index Sharing

    [https://arxiv.org/abs/2612.41824](https://arxiv.org/abs/2612.41824)

    提出SourceKV，通过一次性离线校准建立KV头到少数“源头”的索引共享路由，仅让源头执行token级全历史评分，从而在精度上超过页面级方法的同时显著降低长上下文LLM推理的KV检索开销。

    

    长上下文LLM推理日益受到KV缓存的制约，其内存占用和每步访问成本会随上下文长度的增长而不断增加。为缓解这一瓶颈，KV检索方法保留完整的历史缓存以供后续访问，并在每个解码步骤中动态选择一个KV对子集。然而，许多现有检索方法是通过将token分组为页面并按页面（而非单个位置）排序来降低每个注意力头的选择成本。我们则从注意力头维度来降低全历史评分的开销。我们发现，每个KV头都可以复用少数几个“源KV头”中的token索引，其输出比页面级代理方法更接近于使用其自身token级top-b索引所得的结果。基于这一观察，我们提出了SourceKV，该方法通过一次性离线校准来选择源注意力头以及目标头到源头的映射路由。在解码过程中，仅有被选中的源注意力头执行token级评分……（摘要原文在此处截断）

    arXiv:2612.41824v1 Announce Type: cross  Abstract: Long-context LLM inference is increasingly constrained by the KV cache, whose memory footprint and per-step access cost grow with context length. To mitigate this bottleneck, KV retrieval preserves the complete historical cache for later access and dynamically selects a subset of KV pairs at each decode step. However, many existing retrieval methods reduce per-head selection cost by grouping tokens into pages and ranking pages rather than individual positions. We instead reduce full-history scoring along the head dimension. We find that each KV head can reuse token indices from one of a few source KV heads, yielding outputs closer to those under its own token-level top-$b$ indices than those from page-level proxies. Based on this observation, we propose SourceKV, which performs one-time offline calibration to select source heads and target-to-source routes. During decoding, only the selected source heads perform token-level scoring ove
    
[^214]: 会翻转吗？贪心式大语言模型推理中答案翻转的单次运行检测

    Will It Flip? Single-Run Detection of Answer Flips in Greedy LLM Inference

    [https://arxiv.org/abs/2612.41823](https://arxiv.org/abs/2612.41823)

    本文提出了“单次运行翻转检测”这一新任务，通过测量问题的翻转概率并比较各类单次运行预测器，仅凭一次推理运行就能识别出若再次运行可能得到不同答案的查询，从而避免对所有查询施加昂贵且拖慢速度的批不变推理。

    

    对大语言模型重复进行贪心推理未必返回相同的答案。动态批处理会改变非结合性浮点归约运算的顺序，当排名靠前的候选token得分几乎并列时，由此产生的扰动可能使生成过程走上不同的路径，最终得到不同的答案。这种“答案翻转”现象已被充分记录，但在总体准确率中几乎不可见；而标准的补救方法——批不变推理——必须应用于每一个查询，并且会拖慢所有查询。我们提出了“单次运行翻转检测”这一新任务：仅从一次推理运行中，识别出那些如果再次运行查询就会得到不同答案的情形。我们测量了每个问题的翻转概率，即两次独立执行结果不一致的可能性。导致翻转的可能原因，例如问题的歧义性、问题的难度以及模型的低置信度，都只能部分解释这一现象。因此，我们比较了利用……的单次运行预测器。

    arXiv:2612.41823v1 Announce Type: new  Abstract: Repeated greedy inference with a large language model need not return the same answer. Dynamic batching changes the order of non-associative floating-point reductions, and when the leading token candidates are nearly tied, the resulting perturbation can send a generation down a different path to a different final answer. This answer flipping is well documented but nearly invisible in aggregate accuracy, and the standard remedy, batch-invariant inference, must be applied to every query and slows all of them down. We introduce single-run flip detection, the task of identifying from one inference run the answers that would change if the query were run again. We measure each question's flip probability, the chance that two independent executions disagree. Likely causes of flipping, such as question ambiguity, question difficulty and low model confidence, each explain it only partly. We therefore compare single-run predictors that draw on the
    
[^215]: 迈向最优质量-速度权衡：掩码扩散语言模型中并行解码的谱几何

    Towards Optimal Quality-Speed Trade-off: The Spectral Geometry of Parallel Decoding in Masked Diffusion Language Models

    [https://arxiv.org/abs/2612.41789](https://arxiv.org/abs/2612.41789)

    该论文利用Efron-Stein分解从理论上证明掩码扩散语言模型并行解码的失真源于同一轮中token的时间并列与空间耦合，揭示依赖性信号必须与可靠性门控配对，并提出无需训练的LastTouch策略以实现最优的质量-速度权衡。

    

    掩码扩散语言模型在每次前向传播中会解码多个token，然而当相互耦合的token同时被提交确定时，并行解码会破坏推理和代码生成任务。利用Efron-Stein交互分解，我们证明并行失真在二阶意义上等于那些最新揭示成员在同一轮中出现并列的token群的能量，并且时间上合并轮次恰恰会制造这种空间并列。在一个具有状态依赖条件化的切换边家族上，任何静态调度相对自适应的最后触达预留策略都会产生线性轮次差距，而无保护的早期自填充即使其原始预测KL散度保持严格为正，也会越过尖锐的Brier可靠性阈值。在Dream-7B和LLaDA-8B上进行的反事实探测揭示了不同拆分策略下原始KL与Brier指标之间的反演现象，说明了为什么依赖性信号必须与可靠性门控配对使用。基于这些原则，我们提出了LastTouch，一种无需训练的……（摘要原文在此处截断）

    arXiv:2612.41789v1 Announce Type: new  Abstract: Masked diffusion language models unmask multiple tokens per forward pass, yet parallel decoding breaks reasoning and code whenever coupled tokens commit simultaneously. Using the Efron-Stein interaction decomposition, we prove that parallel distortion equals to second order the energy of token groups whose latest-revealed members tie in the same round, and that merging rounds in time creates those exact spatial ties. On a switching-edge family with state-dependent conditioning, every static schedule suffers a linear round gap against adaptive last-touch reservation, while unguarded early self-fills cross a sharp Brier reliability threshold even as raw predictive KL stays strictly positive. Counterfactual probing on Dream-7B and LLaDA-8B uncovers a matching raw-KL versus Brier inversion across split policies, showing why dependency signals must pair with reliability gating. Guided by these principles, we introduce LastTouch, a training-fr
    
[^216]: 格式正确，数值错误：诊断大语言模型工具使用中的参数失败

    Right Format, Wrong Value: Diagnosing Argument Failures in LLM Tool Use

    [https://arxiv.org/abs/2612.41743](https://arxiv.org/abs/2612.41743)

    该研究提出参数级诊断方法，将LLM工具调用失败区分为模式违规与参数值错误，发现在模式约束消除结构失败后，83%的模式合法失败仍源于错误的参数值，揭示了现有工具使用评估的盲区。

    

    大型语言模型通过使用工具将语言转化为行动，但选择正确的工具并不保证产生正确的行动。一次工具调用可以成功执行，却因参数指定了错误的值而未能满足用户的请求。可靠的工具使用需要正确的参数，然而汇总的工具调用准确率掩盖了失败究竟源于模式违规还是参数值错误。我们提出了一项参数级别的诊断研究，将这些失败来源区分开来，并检验准确率的提升实际上修复了哪些问题。在25个模型上的实验表明，模式约束能消除几乎所有结构性失败，但仍有大量参数错误存在。我们对八个模型进行的参数级归因分析显示，83%的可诊断的模式合法失败包含错误的参数值。为进一步研究这些失败，我们对Llama-3.1-8B-Instruct进行了案例研究，考察即将发生的值错误是否可被预测。

    arXiv:2612.41743v1 Announce Type: new  Abstract: Large language models use tools to turn language into action, but choosing the right tool does not guarantee the right action. A tool call can execute successfully yet fail to fulfill the user's request because its arguments specify the wrong values. Reliable tool use requires correct arguments, yet aggregate tool-call accuracy obscures whether failures arise from schema violations or incorrect argument values. We present an argument-level diagnostic study that separates these sources of failure and examines what improvements in accuracy actually repair. Across 25 models, schema enforcement removes nearly all structural failures, yet substantial argument errors remain. Our parameter-level attribution across eight models shows that 83% of diagnosable schema-valid failures contain incorrect values. To further investigate these failures, we conduct a case study on Llama-3.1-8B-Instruct, examining whether upcoming value errors are predictabl
    
[^217]: 我的注入成功了吗？黑盒间接提示注入中的执行-反馈鸿沟

    Did My Injection Work? The Execution-Feedback Gap in Black-Box Indirect Prompt Injection

    [https://arxiv.org/abs/2612.41719](https://arxiv.org/abs/2612.41719)

    该研究揭示了黑盒间接提示注入中“注入已执行但反馈无法反映真实效果”的执行-反馈鸿沟，并提出ECHO框架，通过综合最终响应、外部观察和主动诱导报告来在无需真实标签的情况下准确评估注入攻击的执行结果。

    

    自适应间接提示注入（IPI）依赖反馈来判断攻击是否成功以及后续应如何推进。然而，接收到反馈并不一定意味着能够揭示注入是否奏效。在执行可见性受限的黑盒环境中，目标智能体可能已经执行了注入的动作，却只报告合法的用户任务；或者声称任务已完成，却并未实现攻击目标。这种执行与反馈之间的不匹配可能导致成功的攻击未被识别，从而误导后续的修订与停止决策。为解决这一问题，我们提出ECHO，它通过综合最终响应、外部观察以及主动诱导的报告，将证据获取融入自适应过程，从而在无需私有轨迹或在线真实标签的情况下评估执行结果。我们在AgentDojo和InjecAgent的邮件子集上评估了执行成功率和基于基准验证的自主停止能力。

    arXiv:2612.41719v1 Announce Type: cross  Abstract: Adaptive indirect prompt injection (IPI) relies on feedback to determine whether an attack has succeeded and how it should proceed. Yet receiving feedback does not necessarily reveal whether an injection has worked. In black-box settings with limited execution visibility, a target agent may execute an injected action while reporting only the legitimate user task, or claim completion without fulfilling the attack goal. This execution-feedback mismatch can leave successful attacks unrecognized and mislead subsequent revision and stopping decisions. To address this issue, we propose ECHO, which integrates evidence acquisition into adaptation by combining final responses, external observations, and actively elicited reports to assess execution outcomes without private traces or online ground-truth labels. We evaluate both execution success and benchmark-verified autonomous stopping on AgentDojo and an email-based subset of InjecAgent. On 1
    
[^218]: 单干还是派生：编程智能体在有利可图时会委派任务吗？

    Solo or Spawn: Do Coding Agents Delegate When It Pays Off?

    [https://arxiv.org/abs/2612.41716](https://arxiv.org/abs/2612.41716)

    论文提出了评估编程智能体委派决策的小型基准 SoS，实验发现多个编程系统虽能完成全部 CI 修复任务，却往往不会主动选择可将时间或模型成本降低一半以上的委派策略。

    

    配备现代编程框架的编程系统可以将工作委派给子智能体。然而，在任务执行过程中，开发者几乎无法了解委派是否发生，也不知道分工是否真正节省了时间或金钱。我们提出了 Solo or Spawn（SoS），这是一个用于评估十五个持续集成（CI）修复任务中委派决策的小型基准测试。我们使用相同的模型和框架，将八个编程系统所选择的策略与两种替代方案进行比较：单独工作，以及遵循预定义的并行拆分方案。在实验中，五个系统在可以自由选择策略时都能完成所有修复任务。对于这些系统中的每一个，我们都找到了一个任务，在该任务上替代策略同样在每次运行中都能成功，同时将平均估计时间或模型成本至少降低一半，且不增加另一项成本。在另一项单独的实验中，我们表明，明确要求 Claude Opus 5.5 使用子智能体……

    arXiv:2612.41716v1 Announce Type: new  Abstract: Coding systems equipped with modern coding harnesses can delegate work to subagents. However, during task execution, developers have little visibility into whether delegation occurs or whether dividing the work actually saves time or money. We introduce Solo or Spawn (SoS), a small benchmark for evaluating delegation decisions across fifteen continuous integration (CI) repair tasks. We compare the strategies chosen by eight coding systems with two alternatives using the same model and harness: working alone and following a predefined parallel split. In our experiments, five systems complete every repair when free to choose their own strategy. For each of these systems, we identify a task on which an alternative strategy also succeeds in every run while reducing either mean estimated time or model cost by at least half, without increasing the other. In a separate experiment, we show that explicitly asking Claude Opus 5.5 to use subagents 
    
[^219]: MoganOCR-TR 与 TurkishOCR-Bench：一个面向土耳其语文档解析的视觉语言OCR模型与页面级基准测试

    MoganOCR-TR and TurkishOCR-Bench: A Vision-Language OCR Model and a Page-Level Benchmark for Turkish Document Parsing

    [https://arxiv.org/abs/2612.41708](https://arxiv.org/abs/2612.41708)

    该论文提出了MoganOCR-TR——一个通过全参数微调Qwen3.5-2B得到的20亿参数视觉语言OCR模型，能将页面图像转换为含HTML表格和LaTeX公式的Markdown，并发布了由三位标注者逐词校对的488个困难土耳其语文档页面的页面级基准TurkishOCR-Bench，以解决现有OCR模型和编辑距离类指标在土耳其语文档处理上的不足。

    

    开放的OCR模型大多在英文和中文文档上训练，而小型模型在土耳其语字母、手写字迹和退化扫描件上会犯很多错误。基于编辑距离的指标会将这些错误平均掉：在一页2,000个字符的页面上，32个错误字符仅使分数降低1.6分。在我们的数据中，约41%的土耳其语字符错误会把一个有效词变成另一个有效词，这是拼写检查器无法捕捉到的。我们提出了一个面向土耳其语文档OCR的模型和基准测试。MoganOCR-TR是一个20亿参数的视觉语言模型，可将页面图像转换为包含HTML表格和LaTeX公式的Markdown格式。该模型通过在357,763个样本（其中77%为土耳其语）上对Qwen3.5-2B进行全参数微调而获得。TurkishOCR-Bench包含来自10个类别、368份文档的488个困难页面，其转录文本由三位标注者逐词校对。基准分数是文本、表格和公式三个组成部分的均值……（摘要在此处截断）

    arXiv:2612.41708v1 Announce Type: new  Abstract: Open OCR models are trained mostly on English and Chinese documents, and the small ones make many errors on Turkish letters, handwriting and degraded scans. Metrics based on edit distance average these errors out. On a page of 2,000 characters, 32 wrong characters lower the score by only 1.6 points. In our data, about 41 percent of the errors on Turkish characters turn one valid word into another, which a spell checker does not catch. We present a model and a benchmark for Turkish document OCR. MoganOCR-TR is a 2B-parameter vision-language model that converts a page image into Markdown with HTML tables and LaTeX formulas. It was obtained by fine-tuning all weights of Qwen3.5-2B on 357,763 samples, 77 percent of them Turkish. TurkishOCR-Bench contains 488 difficult pages from 368 documents in 10 categories, with transcriptions checked word by word by three annotators. The benchmark score is the mean of a text, a table and a formula compon
    
[^220]: 只需查看权重：无需运行模型即可审计LoRA适配器

    Just Look at the Weights: Auditing LoRA Adapters Without Running the Model

    [https://arxiv.org/abs/2612.41691](https://arxiv.org/abs/2612.41691)

    提出了一种无需运行模型的纯权重审计方法，通过将LoRA适配器的权重更新投影到词表并用LLM审计员分析高分词汇，在AuditBench基准上成功识别了全部45个具有隐藏行为的适配器且无误报良性适配器。

    

    微调可能会赋予语言模型一些难以通过黑盒审计检测到的隐藏行为。大多数审计方法都需要运行模型，但模型能够察觉自己正在被评估，并可能因此表现出不同的行为。因此，我们提出了一种仅基于权重的LoRA适配器审计方法。我们将权重更新投影到词表上，对照良性适配器对词分数进行标准化，然后仅将得分最高的词汇呈现给一个LLM审计员（Claude Opus 5.5）。在一项预先设定的测试中，我们对来自AuditBench（一个包含已知隐藏行为适配器的基准测试集）的45个保留适配器进行了测试，每位审计员获得了约20个适配器的词表。审计员正确识别了全部45个适配器的隐藏行为，且未误报其中包含的37个良性适配器中的任何一个。在后续测试中，每位审计员仅获得一个适配器的词表，审计员识别出了45个适配器中的37个，并误报了4个。

    arXiv:2612.41691v1 Announce Type: cross  Abstract: Fine-tuning can give a language model hidden behaviors that are difficult to detect with black-box auditing. Most auditing methods require running the model, but models can tell when they are being evaluated and might act differently. We therefore present a weights-only auditing method for LoRA adapters. We project the weight updates onto the vocabulary, standardize the word scores against benign adapters, and present only the highest-scoring words to an LLM auditor (Claude Opus 5.5). In a pre-specified test on 45 held-out adapters from AuditBench, a benchmark of adapters with known hidden behaviors, each auditor was given the word lists of about 20 adapters. The auditors correctly identified the hidden behavior of all 45 adapters and did not flag any of the 37 benign adapters included with them. In a later test, each auditor was given the word lists of only one adapter, and the auditors identified 37 of the 45 adapters and flagged 4 o
    
[^221]: 门控何时以及为何有助于注意力机制

    When and Why Gating Helps Attention

    [https://arxiv.org/abs/2612.41667](https://arxiv.org/abs/2612.41667)

    在小规模Transformer中，G1位置门控相比仅32个参数的sink logit并无实质性性能优势，但研究发现门控主要依赖当前token身份且不稀疏，移除门控对模型从上下文复制多token词汇、人名及重复单词的能力损害最大。

    

    在这项工作的此版本中，我们在仅解码器的Transformer中比较了G1位置输出门与可学习的sink logit。两种机制都能降低保留集损失，但在4.3M参数的规模下，G1（带8,224个额外参数）相比仅有32个参数的sink并未带来任何有意义的增益。然而，在这一微小差异的背后，我们的探索揭示了G1的一些有用行为。其门控在很大程度上取决于当前token的身份，并且门控并不稀疏。有趣的是，移除门控（用其均值替换）的代价在多token单词和人名上最大——这些正是模型经常需要从上下文中复制的内容，而对于重复出现的单词，这种代价更大。

    arXiv:2612.41667v1 Announce Type: new  Abstract: In this version of the work, we compare a G1 position output gate against a learned sink logit in decoder-only Transformers. Both mechanisms lower held-out loss, but G1, with 8,224 extra parameters, does not bring any meaningful gain over the sink with only just 32 at this scale of 4.3M parameters. However, behind this small difference, our explorations revealed useful behaviours of G1. Much of what its gates depend on is the identity of the current token, and the gates are not sparse. Interestingly, the cost of removing the gates (replacing them with their mean values) is largest for multi-token words and names, which are the instances the model often has to copy from context, and it is larger again for repeated words.
    
[^222]: TAMD：面向多目标的无训练Token级自适应最大最小解码

    TAMD: Training-free Token-level Adaptive Max-min Decoding for Multiple Objectives

    [https://arxiv.org/abs/2612.41622](https://arxiv.org/abs/2612.41622)

    该论文提出TAMD，一种无需训练的token级自适应最大最小解码方法，可在解码阶段动态调整专家模型的聚合权重，以更好地平衡多个对齐目标并提升最差维度的表现。

    

    将语言模型对齐到多种人类偏好对于满足不同用户需求至关重要，因为现实世界的应用通常需要平衡有用性、安全性、情感倾向和任务性能等多项目标。我们研究了无训练的最大最小对齐（training-free max-min alignment）问题，即在解码阶段利用现有的专家模型（每个专家模型针对不同的偏好维度进行优化）来生成能够平衡这些目标的回复，尤其是提升其中表现最差的目标。与需要训练奖励模型并优化最终策略的经典多目标RLHF方法不同，我们的无训练设置仅假设可以访问现有的专家模型，无需进一步训练或显式的奖励模型。近期的无训练方法通过模型合并或logits级别的多目标解码来组合现有专家模型，但它们通常在所有提示词和所有token位置上使用固定的聚合权重，这限制了其处理（摘要在此处截断）

    arXiv:2612.41622v1 Announce Type: cross  Abstract: Aligning language models to multiple human preferences is essential for serving diverse user needs, as real-world applications often require balancing objectives such as helpfulness, safety, sentiment, and task performance. We study training-free max-min alignment, where existing expert models, each optimized for a different preference dimension, are leveraged at decoding time to generate responses that balance these objectives, especially the worst-performing one. Unlike classical multi-objective RLHF methods which require training reward models and optimizing the final policy, our training-free setting assumes only access to existing expert models, without further training or explicit reward models. Recent training-free approaches combine existing experts through model merging or logits-level multi-objective decoding, but typically use fixed aggregation weights across all prompts and token positions, limiting their ability to handle 
    
[^223]: 使用道德档案、人口统计信息与上下文示例预测标注者的冒犯性判断

    Predicting Annotators' Offensive Judgments Using Moral Profiles, Demographic, and In-Context Exemplars

    [https://arxiv.org/abs/2612.41598](https://arxiv.org/abs/2612.41598)

    研究发现，标注者的道德档案和人口统计信息只能改变语言模型判断冒犯性的整体频率，而不能提升对具体实例的判断准确性，真正有效的预测信号来自基于相似性检索的标注者个人历史标注示例。

    

    预测冒犯性本质上是主观的：一个标注者认为具有冒犯性的内容，另一个标注者可能并不这么认为。人口统计信息作为这种变异性的预测因子已被测试过，但效果好坏参半，而跨文化研究进一步将冒犯性与标注者的道德价值观联系起来。我们测试标注者的档案能否帮助语言模型预测个体层面的冒犯性判断，在三个粒度级别（个体标注者、道德聚类、地理文化区域）上评估了四种提示条件（无档案、人口统计信息、道德档案、两者兼有）。使用D3CODE数据集和四个开放权重的语言模型进行上下文学习（ICL），我们发现明确陈述的道德档案只会改变模型将文本标记为冒犯性的频率，而不会改变模型判断正确的具体实例；人口统计提示的表现也完全相同。真正的预测信号来自每个标注者自己过去的标注，其中基于相似性检索的示例优于多样性和随机检索的示例，而群体级示例池无法替代个体示例的作用。

    arXiv:2612.41598v1 Announce Type: new  Abstract: Predicting offensiveness is inherently subjective: what one annotator finds offensive, another may not. Demographics have been tested as predictors of this variability with mixed success, and cross-cultural studies further link offensiveness to annotators' moral values. We test whether annotators' profiles help LMs predict individual offensiveness judgments, evaluating four prompt conditions (no profile, demographics, moral profile, both) at three levels of granularity (individual annotators, moral clusters, geo-cultural regions). Using the D3CODE dataset and four open-weight LMs under in-context learning (ICL), we find that a stated moral profile shifts how often the model labels a text as offensive, not which instances it gets right; demographic prompts behave identically. The predictive signal comes from each annotator's own past labels, with similarity-retrieved exemplars beating diverse and random, and group-level pools cannot subst
    
[^224]: 对大语言模型内部代码正确性表征的可靠读取

    A Reliable Reading of LLMs' Internal Representation of Code Correctness

    [https://arxiv.org/abs/2612.41589](https://arxiv.org/abs/2612.41589)

    提出贝叶斯线性人工断层扫描，通过对各层探测得分进行贝叶斯建模并用贝叶斯模型平均融合所有层，实现了对LLM代码正确性表征更可靠且能量化不确定性的读取。

    

    大语言模型在其隐藏状态中编码了关于代码正确性的信息，这些信息可以沿着一个线性方向被读取出来。现有的读取方法在每一层都提取这样的方向，然后保留在一小部分带标签的验证任务上表现最好的单一层。由于带标签的程序代价高昂，这种选择只能基于几十个任务做出，因此所选的层以及由此得到的读取结果会随碰巧被标注的任务而变化，而且该读取方法无法体现这种不确定性。我们提出了贝叶斯线性人工断层扫描，它对每一层的探测得分拟合一个贝叶斯模型，并通过贝叶斯模型平均来组合各层，从而给出任务候选实现之上的概率分布。我们在 HumanEval 和 BigCodeBench 上使用 Qwen2.5-Coder-7B-Instruct 和 Llama-3.2-3B-Instruct 对 BayesLAT 进行评估，BayesLAT 能够识别正确……（摘要在此处被截断）

    arXiv:2612.41589v1 Announce Type: cross  Abstract: Large language models (LLMs) encode information about the correctness of code in their hidden states, and this information can be read out along a linear direction. The existing reading method extracts such a direction at every layer and keeps the single layer that performs best on a small set of labeled validation tasks. Because labeled programs are costly, this choice is made from a few dozen tasks, so the selected layer and the resulting reading change with the tasks that happen to be labeled, and the reading gives no indication of this uncertainty. We propose Bayesian Linear Artificial Tomography (BayesLAT), which fits a Bayesian model to the scores of every layer and combines the layers by Bayesian model averaging, yielding a probability distribution over the candidate implementations of a task. We evaluate BayesLAT on HumanEval and BigCodeBench with Qwen2.5-Coder-7B-Instruct and Llama-3.2-3B-Instruct. BayesLAT identifies the corr
    
[^225]: TurkicLex：面向突厥语族的词汇知识图谱

    TurkicLex: A Lexical Knowledge Graph for the Turkic Languages

    [https://arxiv.org/abs/2612.41561](https://arxiv.org/abs/2612.41561)

    本文构建了整合97个公开资源、覆盖32种突厥语变体190万词条的开放词汇知识图谱TurkicLex，在基本词汇检索上超越大语言模型，并能辅助翻译和低资源语言的主题分类任务。

    

    我们提出了TurkicLex，一个面向突厥语族的开放词汇知识图谱。它整合了97个公开可用的资源，包括维基词典、词网（wordnet）、双语词典和同源词列表等。词语在跨来源、跨文字系统之间进行连接，并通过一小组规则添加突厥语族各语言之间的概念链接和翻译。该图谱包含32种突厥语变体的190万个词条，以及来自各来源的491万条翻译。我们通过三个实验对其进行了测试：在一个涵盖23种语言的基本词汇专家列表上，它能为75%的概念给出正确词语，而三个大语言模型中表现最好的仅为65%；作为配合大语言模型使用的翻译词典，它能改善模型得分较低情况下的翻译质量，但在其他情况下则无改善；在主题分类任务中，利用该图谱翻译得到的训练数据能帮助分类器处理其预训练数据中未包含的语言。实验表明，该图谱对那些……的语言最为有用（摘要在此处被截断）。

    arXiv:2612.41561v1 Announce Type: new  Abstract: We present TurkicLex, an open lexical knowledge graph for the Turkic languages. It combines 97 publicly available resources, such as Wiktionary, wordnets, bilingual dictionaries and cognate lists. Words are joined across sources and scripts, and a small set of rules adds concept links and translations between Turkic languages. The graph has 1.90 million entries in 32 Turkic varieties and 4.91 million translations from the sources. We test it in three experiments. On an expert list of basic words in 23 languages, it gives the correct word for 75% of the concepts, and the best of three LLMs for 65%. As a dictionary for translation with LLMs, it improves the translations where a model has a low score, but not in the other cases. In topic classification, training data that is translated with the graph helps a classifier for languages that are not in its pre-training data. The experiments show that the graph is most useful for languages that 
    
[^226]: 拒绝侵蚀可预测哪些单独安全的LoRA适配器在合并后会变得不安全

    Refusal Erosion Predicts Which Individually Safe LoRA Adapters Become Unsafe When Merged

    [https://arxiv.org/abs/2612.41533](https://arxiv.org/abs/2612.41533)

    该论文提出“拒绝侵蚀”指标——每个适配器仅需一次前向传播即可测得其沿拒绝方向的残差偏移，该指标在合并时几乎可加，因此无需昂贵的大量合并测试就能预测哪些单独安全的LoRA适配器合并后会变得不安全。

    

    合并各自都会拒绝有害请求的LoRA适配器，可能产生一个会顺从有害请求的模型，而通过逐一测试合并来找出这类组合的代价十分高昂。我们探究网络本身能否揭示哪些适配器会相互“勾结”。在针对Qwen2.5-0.5B-Instruct的55个公开适配器（对所有1,485个合并对进行了完整标注），以及一个植入了勾结对的数据枢纽上，研究发现勾结现象高度集中：仅五个适配器就参与了88.7%的勾结对，而570对在单独状态下能拒绝所有探测请求的适配器对无一变得不安全。每个适配器只需一次前向传播即可测量其“拒绝侵蚀”（refusal erosion），即最后一个token的残差沿拒绝方向的偏移量。侵蚀在合并时几乎呈可加性组合（对于配对合并及最多12个适配器的合并，相关系数为0.89；在Qwen2.5-1.5B-Instruct上为0.94），合并后模型的顺从性随合并侵蚀的增大而上升，且只需对单个适配器的侵蚀值求和，即可在不实际执行任何合并的情况下对勾结对进行有效排序（AUROC为0.889）。

    arXiv:2612.41533v1 Announce Type: cross  Abstract: Merging LoRA adapters that each refuse harmful requests can produce a model that complies with them, and finding such combinations by testing merges is expensive. We ask what the network reveals about which adapters collude. On 55 public adapters for Qwen2.5-0.5B-Instruct with exhaustive labels for all 1,485 merged pairs, and on a hub with planted colluding pairs, collusion is concentrated: five adapters take part in 88.7% of the colluding pairs, and none of the 570 pairs of adapters that refused every probe alone became unsafe. One forward pass per adapter measures its refusal erosion, the shift of the last-token residual along the refusal direction. Erosion composes almost additively under merging (correlation 0.89 for pairs and for merges of up to 12 adapters, 0.94 on Qwen2.5-1.5B-Instruct), merged compliance rises with merged erosion, and summed single-adapter erosion ranks colluding pairs without merging anything (AUROC 0.889; 0.8
    
[^227]: 用于紧凑型波斯诗歌格律识别的学习式韵律传输

    Learned Rhythmic Transport for Compact Persian Poetic Meter Recognition

    [https://arxiv.org/abs/2612.41526](https://arxiv.org/abs/2612.41526)

    提出GeoMeter，一个仅约30万参数的字符级分类器，通过学习单调相位坐标并将特征汇聚到固定韵律网格，在波斯诗歌格律识别上达到与参数量大549倍的ParsBERT相当的性能。

    

    从文字中识别波斯诗歌格律，需要从一个将许多短元音隐而不显的文字系统中恢复音节轻重的规律。我们提出了GeoMeter，一个字符级分类器，它学习一个单调的相位坐标，并将上下文特征汇聚到一个固定的韵律网格上。在Ganjoor标注的430,576个半联句上，GeoMeter Large以296,637个参数实现了97.293%的加权F1和56.547%的宏F1；而纯文本模型ParsBERT以549.4倍的参数量分别取得了97.595%和56.613%。加权F1差异的95%诗人块置信区间显示ParsBERT领先0.240至0.378个百分点，而宏F1的区间跨越了零（差异不显著）。在仅用一个训练种子的匹配全数据析因实验中，学习式汇聚和三教师蒸馏在另一因素的两种水平下均提升了对开发集的加权F1。对于训练数据稀少的格律，性能急剧下降。这些结果量化了……（原文摘要在此处截断）

    arXiv:2612.41526v1 Announce Type: new  Abstract: Recognizing Persian poetic meter from writing requires recovering regularities in syllable weight from a script that leaves many short vowels implicit. We present GeoMeter, a character-level classifier that learns a monotone phase coordinate and pools contextual features onto a fixed rhythmic grid. On 430,576 hemistichs labeled by Ganjoor, GeoMeter Large achieved 97.293% weighted F1 and 56.547% macro F1 with 296,637 parameters. Text-only ParsBERT achieved 97.595% and 56.613%, respectively, with 549.4 times as many parameters. The 95% poet-block interval for the weighted-F1 difference favored ParsBERT by 0.240 to 0.378 percentage points. The macro-F1 interval spanned zero. In a matched full-data factorial with one training seed, learned pooling and three-teacher distillation each improved development weighted F1 under both levels of the other factor. Performance declined sharply for meters with little training data. The results quantify t
    
[^228]: 共享差分隐私噪声会夸大针对差分隐私大语言模型适配的影子模型隐私审计

    Shared DP Noise Inflates Shadow-Model Privacy Audits of Differentially Private LLM Adaptations

    [https://arxiv.org/abs/2612.41523](https://arxiv.org/abs/2612.41523)

    该论文揭示了当影子模型与目标模型共享DP训练噪声（相同随机种子）时会严重夸大成员推断攻击隐私审计结果——如Pythia-1B上RMIA AUC从真实的0.51虚增至0.73——因此隐私审计必须为影子模型重新设置随机种子以获得有效测量。

    

    影子模型成员推断攻击（MIA），如RMIA和参考攻击，被广泛用于审计差分隐私（DP）训练。一次审计应衡量攻击者在不知道训练所使用随机性的情况下能够获取什么，这也正是DP-SGD保证背后的同一假设。如果影子模型在训练时使用了与目标模型相同的DP噪声，审计就不再满足这一条件。我们研究了共享噪声对DP适配语言模型审计的影响。对于Pythia-1B在ε=0.1下的最后一层适配，当目标与影子模型使用相同随机种子时，RMIA的AUC为0.73，而仅改变影子的种子后便降至0.51。在ε=8且使用默认设置的情况下，该夸大效应在最后一层适配中最大，LoRA次之，前缀调优最小；但当使用按照近期基准发布的验证损失进行调优的前缀调优时，GitHub数据集上的夸大幅度增长至0.23。我们在GPT-Neo 125M和OLMo 1B上也观察到了同样的现象。为影子模型重新设置随机种子……（摘要原文在此处截断）

    arXiv:2612.41523v1 Announce Type: cross  Abstract: Shadow-model membership inference attacks (MIAs), such as RMIA and the reference attack, are widely used to audit differentially private (DP) training. An audit should measure what an attacker can learn without knowing the randomness used in training, the same assumption behind the DP-SGD guarantee. If the shadow model is trained with the target's DP noise, it no longer does. We study the effect of shared noise on audits of DP-adapted language models. For last-layer adaptation of Pythia-1B at epsilon = 0.1, the RMIA AUC is 0.73 when target and shadow use the same seed, and drops to 0.51 when only the shadow's seed changes. At epsilon = 8 with default settings the effect is largest for the last layer, smaller for LoRA and smallest for prefix tuning, but with prefix tuning tuned to the validation loss published by a recent benchmark, the inflation on GitHub grows to 0.23. We also observe it on GPT-Neo 125M and OLMo 1B. Re-seeding the sha
    
[^229]: 当字形正确而点符错误时：一个针对信德语OCR错误的小型验证器与真实基准

    When the Shape Is Right but the Dots Are Wrong: A Small Verifier and a Real Benchmark for Sindhi OCR Errors

    [https://arxiv.org/abs/2612.41507](https://arxiv.org/abs/2612.41507)

    提出了仅7.1M参数的信德语OCR错误验证器Sindhi-Jev，通过对比扫描词图与OCR文本渲染来检测以点符混淆为主的错误，并在新发布的真实基准上以1/280的模型规模匹敌2B参数的通用OCR验证器。

    

    许多信德语字母仅靠点符来区分：同一个基本字形可以代表四个甚至更多的字母。OCR引擎常常能正确识别字形却错误识别点符，而且许多此类错误仍会产生合法的单词，拼写检查器无法将其标记出来。我们提出了Sindhi-Jev，一个仅7.1M参数的验证器，它将扫描的单词裁剪图与其OCR文本的渲染结果进行比较，并对整段文本和每个字母分别打分。它仅在合成数据上训练，负样本取自一个由母语者审阅的点符混淆集，其中包括真实单词之间的替换。我们还发布了一个真实基准：来自13个印刷信德语文献（1872-2025年）的336个手工标注的单词裁剪图，每个样本均由五个Tesseract模型读取，逐字母标注，并在任何评估开始之前即已冻结。在该基准上，Sindhi-Jev在所有错误上达到AUROC 0.884，在点符错误上达到0.935，这与一个2B参数的通用OCR验证器（0.885和0.879）相当，而其规模仅为后者的1/280，并超越了OCR

    arXiv:2612.41507v1 Announce Type: cross  Abstract: Many Sindhi letters differ only by their dots: one basic shape can stand for four or more letters. OCR engines often read the shape correctly and the dots wrongly, and many such errors still produce valid words that a spell checker cannot flag. We present Sindhi-Jev, a 7.1M-parameter verifier that compares a scanned word crop with a rendering of its OCR text and scores both the whole text and every letter. It is trained only on synthetic data, with negatives drawn from a dot-confusion set reviewed by a native speaker, including real-word swaps. We also release a real benchmark: 336 hand-labelled word crops from 13 printed Sindhi sources (1872-2025), each read by five Tesseract models, labelled letter by letter and frozen before a single evaluation. On this benchmark Sindhi-Jev reaches AUROC 0.884 on all errors and 0.935 on dot errors. This matches a 2B-parameter general OCR verifier (0.885 and 0.879) at 1/280 of its size, and beats OCR
    
[^230]: AutoResearch-SQL：评估用于Text-to-SQL模型改进的大语言模型智能体

    AutoResearch-SQL: Evaluating LLM Agents for Text-to-SQL Model Improvement

    [https://arxiv.org/abs/2612.41495](https://arxiv.org/abs/2612.41495)

    该论文提出AutoResearch-SQL基准来评估LLM智能体自主改进text-to-SQL模型的能力，发现仅凭提案质量无法预测训练效果，而具备自适应规划能力的智能体能获得更一致的性能提升。

    

    改进一个text-to-SQL模型需要研究者识别有前景的方法，在计算预算内对其进行测试，并随着证据的积累不断调整研究计划。大语言模型（LLM）智能体能否有效地做出这些决策？我们提出AutoResearch-SQL来研究从文献综述到模型评估的完整流程。我们评估了来自13个LLM的方案提案，并比较了六个智能体，它们在每次运行384 GPU小时的预算下训练Gemma 4 12B模型。通过在相同推理流程下将每个微调后的模型与其基础模型进行对比，我们在BIRD-dev上衡量训练收益。研究得出三个发现：第一，仅凭提案质量是训练结果的不可靠预测指标——在固定计划下，评分最高的两个提案所训练出的模型表现均不如其基线模型；第二，当智能体能够根据实测成本和验证结果调整实验时，训练收益更加一致——在自适应规划下测试的所有四个智能体均提升了模型性能（摘要在此处截断）。

    arXiv:2612.41495v1 Announce Type: new  Abstract: Improving a text-to-SQL model requires researchers to identify promising methods, test them within a compute budget, and revise their plans as evidence accumulates. Can LLM agents make these decisions effectively? We introduce AutoResearch-SQL to study this process from literature review through model evaluation. We evaluate proposals from 13 LLMs and compare six agents that train Gemma 4 12B under a budget of 384 GPU-hours per run. We measure training gains on BIRD-dev by comparing each tuned model with its base under the same inference procedure. Three findings emerge. First, proposal quality alone is an unreliable guide to training outcomes. Under fixed plans, the two highest-rated proposals both yield models that underperform their baselines. Second, training gains are more consistent when agents can revise their experiments in response to measured costs and validation results. All four agents tested under adaptive planning improve g
    
[^231]: 语言模型中的组合式性别关联

    Compositional Gender Associations in Language Models

    [https://arxiv.org/abs/2612.41493](https://arxiv.org/abs/2612.41493)

    该论文提出M2C（中点到对比）方法，揭示语言模型中性别关联线索在组合时并非简单叠加——在线索冲突情境下较弱的线索可能压倒较强的线索，且基于联合表征的预测优于依赖孤立线索权重的模型。

    

    性别关联审计通常对线索进行孤立评分，然而语言模型所表达的关联可能取决于线索的组合方式。我们提出这样一个问题：孤立线索的效应是否足以预测联合语境中实际呈现的关联。我们提出了“中点到对比”方法，该方法将线索条件化的关联与匹配文本所共有的加性效应分离开来，并从文本表征的中点预测其表征对比。通过在六个指令微调模型和138种未见过的线索组合上进行实验，我们发现线索之间的冲突暴露了孤立测量的局限性。当线索一致时，其效应往往接近加性叠加；而在冲突的职业-爱好组合中，孤立关联较弱的线索反而可能压倒关联更强的线索。学习到的线索权重能够解释这种方向性模式的很大一部分，但即使在对组合训练折进行校准之后，基于联合表征的预测仍然优于加权模型和二次模型。

    arXiv:2612.41493v1 Announce Type: cross  Abstract: Gender association audits usually score cues in isolation, although the association expressed by a language model may depend on how cues are combined. We ask whether isolated cue effects suffice to predict the realized association in a joint context. We introduce Midpoint-to-Contrast (M2C), which separates cue-conditioned association from additive effects shared by matched texts and predicts their representation contrast from their midpoint. Across six instruction-tuned models and 138 unseen cue compositions, we find that cue conflict exposes the limitations of isolated measurements. Aligned cues are often close to additive, whereas in conflicting occupation--hobby combinations a cue with weaker isolated association can prevail over a stronger one. Learned cue weights explain much of this directional pattern, but even after calibration on composition training folds, predictions from joint representations outperform weighted and quadrat
    
[^232]: 南亚与东南亚英语说话者在自动语音识别中的口音偏见

    Accent Bias in Automatic Speech Recognition for South and Southeast Asian English Speakers

    [https://arxiv.org/abs/2612.41478](https://arxiv.org/abs/2612.41478)

    该研究通过对七个南亚和东南亚国家326名英语说话者的大规模系统评估，揭示了主流自动语音识别系统存在显著的口音偏见，其中孟加拉国、泰国和柬埔寨说话者的识别准确率尤其低下。

    

    自动语音识别（ASR）系统对某些说话者的效果要好于其他说话者，但现有评估往往将非母语英语使用者归为同一群体，或仅关注单一口音。我们研究了英语ASR在南亚和东南亚地区的口音偏见问题。我们评估并比较了四个系统——两个开源系统（Vosk和Meta）和两个闭源系统（Apple和Wispr），研究对象为326名朗读同一篇短文的说话者，其中包括来自七个国家、涵盖24种第一语言的236名非母语说话者，以及90名母语说话者。我们考察了准确率在国家、母语变体、说话者背景、语言资源、模型规模和后处理等维度上的差异，并分析了转录层面的错误机制。研究发现，得分最高与最低的国家之间相差7至21个百分点，即使为每位说话者选择其表现最佳的系统，孟加拉国、泰国和柬埔寨仍有26%至38%的说话者准确率低于90%。第一语言的文本资源无法预测哪些……（原文摘要在此处截断）

    arXiv:2612.41478v1 Announce Type: new  Abstract: Automatic speech recognition (ASR) works better for some speakers than for others, yet evaluations often pool non-native English speakers into one group or focus on a single accent. We investigate accent bias in English ASR across South and Southeast Asia. We evaluate and compare four systems, two open-source (Vosk and Meta) and two closed-source (Apple and Wispr), on 326 speakers reading the same passage, comprising 236 non-native speakers from seven countries spanning 24 first languages and 90 native speakers. We examine accuracy across countries, native varieties, speaker backgrounds, language resources, model scale, and post-processing, alongside transcript-level error mechanisms. Highest- and lowest-scoring countries differ by 7 to 21 percentage points, and even choosing each speaker's best system leaves 26% to 38% of Bangladeshi, Thai, and Cambodian speakers below 90% accuracy. First-language text resources fail to predict which gr
    
[^233]: 谁承诺了什么？三比特消息中的角色绑定

    Who Promised What? Role Binding in Three-Bit Messages

    [https://arxiv.org/abs/2612.41211](https://arxiv.org/abs/2612.41211)

    该论文研究了在三份供应商回复（确认、有条件报价、拒绝）的摘要中，学习到的三比特编码能以92.2%的平衡准确率检测角色重复，并通过编码器选择性保护答案来传输重复警告，但保留失去唯一答案的旧答案会压缩警告的传输空间。

    

    一份摘要可以指出谁确认了预订，却让读者无法判断是否有人拒绝了。我们研究一种在看到读者问题之前就概括三位供应商回复的写作者：其中一位供应商确认，一位提出有条件报价，一位拒绝。我们修改其中一个回复，使得某个角色重复出现。在180个模拟预订中的176个里，学习到的三比特编码在修改前后都能正确识别出剩余角色由谁持有。写作者以92.2%的平衡准确率检测出角色重复。当回复以均匀随机顺序排列时，即使是单条消息的最优读者也只能得到50%的分数。我们解释了为什么学习到的编码会抹去这一区别，并推导出传输重复警告的紧致界限。对已经失去唯一答案的问题保留旧答案，会给警告留下更少的空间。我们的编码器利用文本内容来选择保护哪个答案。在对重新分组的（探索性测试中，摘要在此处截断）

    arXiv:2612.41211v1 Announce Type: new  Abstract: A summary can identify who confirmed a booking while leaving the reader unable to tell whether anyone declined. We study a writer that summarizes three suppliers' replies before seeing the reader's question. One supplier confirms, one makes a conditional offer and one declines. We change one reply so that a role repeats. In 176 of 180 simulated bookings, a learned three-bit code correctly identifies who holds the remaining role both before and after the change. The writer detects repetition with 92.2% balanced accuracy. When replies are ordered uniformly at random, even an optimal reader of a single message scores only 50%. We explain why the learned code erases this distinction and derive tight bounds on transmitting a warning of repetition. Keeping old answers to questions that have lost their unique answer leaves less room for the warning. Our encoder uses the texts to choose which answer to protect. In exploratory tests on regrouped 
    
[^234]: 正确的行，错误的规则？通过重组观测值来测试Text-to-SQL过滤器

    Right Rows, Wrong Rule? Testing Text-to-SQL Filters by Recombining Observed Values

    [https://arxiv.org/abs/2612.41206](https://arxiv.org/abs/2612.41206)

    本文提出通过重组表格各列的观测值构造测试行的方法，能够在看到模型预测之前检测Text-to-SQL过滤器是否遗漏查询条件，并推导出证明过滤器一致性所需最少额外行数的理论结果，在WikiSQL上暴露了348处传统评估方法无法发现的预测错误。

    

    一个Text-to-SQL系统可能遗漏了问题中的某个条件，却仍然恰好选出正确的行。检测这种遗漏需要一条仅违反该条件的记录。我们研究了基准测试设计者如何在看到任何预测之前提供此类证据。我们通过重组每列中观测到的值来构造测试行。对于合并列区间的过滤器，我们推导出了在所有重组上证明与参考过滤器一致所需的最少额外行数。如果存在任何符合条件的组合，我们只需测试原始表中未被检验的区间边界；否则，每个未测试的组合都可能是竞争过滤器唯一接受的行。第一种情况覆盖了大多数WikiSQL问题，且只需中位数为两行的额外数据。在这一组中，我们的测试暴露了WikiSQL-Transformer预测中的348处不一致——这些预测同时匹配了答案和所选行。在其中80个案例中，过滤器接受了（摘要在此处被截断）

    arXiv:2612.41206v1 Announce Type: new  Abstract: A text-to-SQL system can omit a condition from a question and still select exactly the right rows. Detecting the omission requires a record that violates just that condition. We study how a benchmark designer can supply such evidence before seeing any predictions. We form test rows by recombining values observed in each column. For filters that conjoin column intervals, we derive the minimum number of extra rows needed to certify agreement with a reference filter on all recombinations. If any combination qualifies, we need only test the interval boundaries left unchecked by the original table. Otherwise, every untested combination could be the only row a competing filter accepts. The first case covers most WikiSQL questions and requires a median of two additional rows. In this group, our tests expose 348 disagreements among WikiSQL-Transformer predictions that match both the answer and the selected rows. In 80 cases, the filter accepts e
    
[^235]: OneCritic：通过自进化测试框架与可验证强化学习实现统一的视频生成评估

    OneCritic: Unified Video Generation Evaluation via Self-Evolving Harnesses and Verifiable RL

    [https://arxiv.org/abs/2612.40984](https://arxiv.org/abs/2612.40984)

    OneCritic提出了一种围绕双向“测试框架-强化学习”飞轮构建的自进化统一视频生成评估系统，通过智能体化多阶段评判流程与双沙盒递归自我改进，解决了生成器演进与评估规则变化带来的双重非平稳性难题。

    

    为全模态视频生成（由文本、参考图像、参考视频和音频合成的多镜头片段）构建统一的评价器面临双重非平稳性：不断进化的扩散生成器会改变缺陷模式，而下游应用又会改变评估规则。基于提示词驱动的工作流受限于冻结的多模态大语言模型（MLLM）的感知能力，并膨胀为繁杂的脚手架结构；针对单一标准的奖励模型则产生高昂的标注成本，且随着标签系统的变化而过时。我们提出OneCritic，一个围绕双向“测试框架-强化学习”飞轮构建的自进化评估系统。在测试框架一侧，OneCritic以智能体上下文提取、分区路由、全局时序回溯、工具增强验证和策略解耦裁决取代单体式评判，所有环节基于一种可审计的统一证据格式运行。通过将运行时强制的编排逻辑与可编辑知识相分离，该系统实现了双沙盒控制的递归自我改进。

    arXiv:2612.40984v1 Announce Type: new  Abstract: Building a unified critic for omni-modal video generation (multi-shot clips synthesized from text, reference images, reference videos, and audio) faces a dual non-stationarity: evolving diffusion generators shift defect modes, while downstream applications change evaluation rules. Prompt-driven workflows stay bounded by frozen multimodal LLM (MLLM) perception and bloat into scaffolds. Per-criterion reward models incur steep labeling costs and turn obsolete as label systems change. We present OneCritic, a self-evolving evaluation system built around a bidirectional harness-RL flywheel. On the harness side, OneCritic replaces monolithic judging with agentic context extraction, partition routing, global temporal recall, tool-augmented verification, and policy-decoupled adjudication over one auditable evidence format. Separating runtime-enforced orchestration from editable knowledge enables dual-sandbox controlled recursive self-improvement 
    
[^236]: 智能需要多少比特？连接比特平面算术、Fisher注水与决策翻转的三项第一性原理定律

    How Many Bits Does Intelligence Need? A Three-Term First-Principles Law Connecting Bit-Plane Arithmetic, Fisher Water-Filling, and Decision Flips

    [https://arxiv.org/abs/2612.40897](https://arxiv.org/abs/2612.40897)

    该论文通过结合性定点整数累加将计算漂移与表示损失解耦，并推导出一个统一编码效率、Fisher曲率注水与决策翻转容差的封闭形式三项第一性原理定律，给出低比特LLM量化所需最小平均比特宽度的解析表达式。

    

    低比特LLM量化面临两个相互混淆的障碍：非结合性的浮点累加会在不同批大小、并行切分和硬件之间产生漂移；同时，总体准确率掩盖了逐样本的决策翻转——即使 |ΔAcc| < 1 个百分点，仍有5%–15%的样本决策发生翻转。我们通过在列式、无空洞的Radix-16 INT4比特平面上采用结合性定点整数累加（Q32，KL_compute = 0），将计算漂移与表示损失解耦，并推导出一个封闭形式的三项主定律，用于确定将正确性翻转限制在ε以内的最小平均比特宽度 b*(M, ε)：b*(M, ε) = (1/2) log_2 C_fmt + (1/2) log_2(N λ̃(M)) + log_2(κ_corr(M) / ε)。该定律统一了：(i) 编码效率 C_fmt（在单切片高斯分布上，FP4_E2M1 领先 INT4 0.8–3.3 dB；而无空洞的双切片 INT4 比双切片 FP4 高 +4.8–12.3 dB，比有空洞的对称 INT4 高 +1.1–3.1 dB）；(ii) Fisher曲率 λ̃(M) 与零拷贝 S 上的KKT注水机制……

    arXiv:2612.40897v1 Announce Type: cross  Abstract: Low-bit LLM quantization faces two confounded obstacles: non-associative floating-point accumulation drifts across batch sizes, parallel splits, and hardware, while aggregate accuracy masks 5%--15% per-sample decision flips even when |Delta Acc| < 1 pp. We decouple computation drift from representation loss via associative fixed-point integer accumulation (Q32, KL_compute = 0) over columnar, hole-free Radix-16 INT4 bit-planes, deriving a closed-form Three-Term Master Law for the minimum average bit-width b*(M, eps) bounding correctness flips by eps: b*(M, eps) = (1/2) log_2 C_fmt + (1/2) log_2(N \tilde{\lambda}(M)) + log_2(\kappa_corr(M) / eps). This unifies: (i) encoding efficiency C_fmt (FP4_E2M1 leads INT4 by 0.8--3.3 dB on 1-slice Gaussians, whereas hole-free 2-slice INT4 beats 2-slice FP4 by +4.8--12.3 dB and holey symmetric INT4 by +1.1--3.1 dB); (ii) Fisher curvature \tilde{\lambda}(M) with KKT water-filling over zero-copy S in 
    
[^237]: 超越排序：分数间距如何塑造视觉Token剪枝

    Beyond Ranking: How Score Spacing Shapes Visual Token Pruning

    [https://arxiv.org/abs/2612.40712](https://arxiv.org/abs/2612.40712)

    本文揭示：在不改变相关性分数排序的前提下，仅调整分数间距（如从Min-Max改为排名间距）就能大幅改变DPP和MMR两种视觉Token剪枝规则所保留的Token（15-54%），甚至逆转二者的性能优劣。

    

    视觉Token剪枝日益需要在查询相关性与视觉多样性之间取得平衡。我们证明，仅仅改变相关性分数之间的间距，就能改变哪些Token被保留，甚至逆转哪种选择规则表现更好，而排序本身保持不变。我们分析了两种代表性的选择规则：行列式点过程（DPP）和最大边际相关性（MMR）。DPP依赖于分数比值，而MMR依赖于分数差值，因此保持排序不变的变换可以使二者朝相反方向变化，并在相同候选集上互换它们的选择。在五个模型、三个基准和两种剪枝预算的实验中，从Min-Max间距切换到基于排名的间距，平均替换了DPP所保留Token的15-29%和MMR所保留Token的50-54%。在经过多重比较校正后，DPP与MMR之间的性能差距在十个模型-预算设置中的七个里发生显著变化，且在两个方向上都观察到了性能逆转。

    arXiv:2612.40712v1 Announce Type: cross  Abstract: Visual token pruning increasingly balances query relevance against visual diversity. We show that changing only the spacing between relevance scores can alter which tokens are retained and even reverse which selection rule performs better, despite leaving the ranking unchanged. We analyze two representative selection rules, determinantal point processes (DPP) and maximal marginal relevance (MMR). DPP relies on score ratios while MMR relies on score differences, so a rank-preserving transformation can shift them in opposite directions and swap their choices on the same candidates. Across five models, three benchmarks, and two pruning budgets, switching from Min-Max to rank-based spacing replaces an average of 15-29% of DPP's retained tokens and 50-54% of MMR's. The performance gap between DPP and MMR changes significantly in seven of ten model-budget settings after correction for multiple comparisons, with reversals observed in both dir
    
[^238]: 2KB令牌：直接关注共享的跨层KV缓存

    The 2KB Token: Attending Directly to a Shared Cross-Layer KV Cache

    [https://arxiv.org/abs/2612.40502](https://arxiv.org/abs/2612.40502)

    该论文提出将一个token所有层的KV缓存压缩64-72倍为单一共享的2KB int4编码，并通过自蒸馏KL修复离线训练轻量编解码器，在几乎无损精度的情况下大幅提升长上下文LLM推理的内存效率。

    

    长上下文LLM推理的瓶颈在于KV缓存。在Qwen3-4B上，以bf16格式存储一个token的键和值需要147 KB，因此一块24 GB的GPU在仅运行四个并发的32k-token序列时就会耗尽内存（在Llama-3.1-8B上则只能运行两个）。我们将一个token所有层的键和值压缩64-72倍，编码为单一共享的2 KB int4编码，并在融合的Triton内核中直接对其进行注意力计算，从不将键或值解包回bf16格式。每一层只读取该编码的深度局部循环切片，使每层内存流量比bf16降低2.67倍，且实现零近似。在保持所有模型权重冻结的情况下，我们通过自蒸馏KL修复方法，在一块GPU上仅用几小时离线训练出轻量级线性编码器和解码器。在Qwen3-4B和Llama-3.1-8B-Instruct上，我们的2 KB token在8任务LongBench上保留了精确bf16性能的98.8-99.3%，在32k RULER针检索任务上与bf16持平，并且与SnapKV组合使用时可达到1 KB/token（144倍压缩）且零精度下降。

    arXiv:2612.40502v1 Announce Type: cross  Abstract: Long-context LLM inference is bottlenecked by the KV cache. On Qwen3-4B, storing one token's keys and values in bf16 takes 147 KB, so a 24 GB GPU runs out of memory at just four concurrent 32k-token sequences (and at two on Llama-3.1-8B). We compress all layers' keys and values of a token 64-72x into a single shared 2 KB int4 code and attend to it directly in a fused Triton kernel, never unpacking keys or values back to bf16. Each layer reads only a depth-local cyclic slice of the code, cutting per-layer memory traffic 2.67x below bf16 with zero approximation. Keeping all model weights frozen, we train the lightweight linear encoder and decoder offline in a few hours on one GPU by self-distilled KL healing. Across Qwen3-4B and Llama-3.1-8B-Instruct, our 2 KB token retains 98.8-99.3% of exact bf16 on 8-task LongBench, matches bf16 on 32k RULER needle retrieval, and composes with SnapKV to reach 1 KB/token (144x) with zero accuracy drop.
    
[^239]: 为什么如此少的token就足以实现在线策略蒸馏？基于梯度的分析

    Why Do So Few Tokens Suffice for On-Policy Distillation? A Gradient-Based Analysis

    [https://arxiv.org/abs/2612.40441](https://arxiv.org/abs/2612.40441)

    该论文揭示了在线策略蒸馏中按梯度范数排名前5%的token贡献了超过90%的学习信号，并提出了一种无需逐token反向传播的轻量级评分方法NormProxy，仅用每批次1%的token即可达到完整在线策略蒸馏的性能。

    

    在线策略蒸馏为每个学生生成的token提供反馈，但最近的研究表明，只需一小部分token就足够了。为什么稀疏监督有效？我们通过使用针对数学推理、代码生成和函数调用的不同师生模型组合，发现密集监督会产生惊人集中的学习信号。平均而言，按梯度范数排名前5%的token占据了超过90%的净投影，这一规律在各种任务和训练阶段均成立。为了高效识别这些token，我们提出了NormProxy，这是一种轻量级的评分方法，无需逐token的反向传播。每个批次仅使用1%的token，NormProxy在所有三项任务中都能达到完整OPD的最终性能。尽管现有方法对token的评分方式各不相同，但有效的选择策略也倾向于偏好高范数token，并更好地保留完整的OPD梯度方向，这表明它们共享一个共同的底层机制。

    arXiv:2612.40441v1 Announce Type: cross  Abstract: On-policy distillation (OPD) provides feedback on every student-generated token, yet recent work shows that a small fraction can suffice. Why does sparse supervision work? Using distinct teacher-student pairs for mathematical reasoning, code generation, and function calling, we find that dense supervision yields a surprisingly concentrated learning signal. On average, the top 5% of tokens by gradient norm account for over 90% of the net projection, which holds across tasks and training stages. To efficiently identify these tokens, we introduce NormProxy, a lightweight scoring method that requires no per-token backpropagation. With just 1% of tokens per batch, NormProxy rivals full OPD's final performance across all three tasks. Although existing methods score tokens differently, effective selection strategies also tend to favor high-norm tokens and better preserve the full OPD gradient direction, suggesting a shared underlying mechanis
    
[^240]: TraceCraft：在可执行环境中合成与验证智能体轨迹

    TraceCraft: Synthesizing and Verifying Agent Trajectories in Executable Environments

    [https://arxiv.org/abs/2612.40269](https://arxiv.org/abs/2612.40269)

    TraceCraft是一个模块化框架，通过联合生成任务与成功规范、自适应用户模拟交互以及结合规则检查、模型评估与不变量校验的多层质量控制，在可执行环境中合成并验证可靠的多轮智能体轨迹数据。

    

    训练可靠的工具使用型智能体需要能够反映真实用户行为、可执行操作和可验证结果的交互数据。合成此类数据具有挑战性，因为任务的可行性取决于环境状态和领域策略，而仅仅成功完成任务并不能证明中间操作步骤的正确性。我们提出了TraceCraft，这是一个用于在可执行环境中合成和验证多轮智能体轨迹的模块化框架。该框架基于可用能力、用户画像和环境画像来组合场景，并根据初始状态联合生成任务及成功规范。自适应的用户模拟器与一个采用可互换智能体骨干网络、能在可执行环境中执行操作的助手进行交互。质量控制结合了通用的基于规则的检查、基于模型的评估，以及从策略和观测中导出的不变量校验。在四个环境中（原文摘要在此处被截断）……

    arXiv:2612.40269v1 Announce Type: new  Abstract: Training reliable tool-using agents requires interaction data that reflects realistic user behavior, executable actions, and verifiable outcomes. Synthesizing such data is challenging because task feasibility depends on environment state and domain policies, while successful completion alone does not establish the correctness of intermediate actions. We introduce TraceCraft, a modular framework for synthesizing and verifying multi-turn agent trajectories in executable environments.The framework composes scenarios from available capabilities, user profiles, and environment profiles, and jointly generates tasks and success specifications grounded in the initial state. An adaptive user simulator interacts with an assistant that uses an interchangeable agent backbone to act in the executable environment. Quality control combines general rule-based checks, model-based assessment, and policy- and observation-derived invariants. Across four env
    
[^241]: 当语言模型“遗忘”一项技能时，究竟发生了什么变化？

    What Really Changes When a Language Model Unlearns a Skill?

    [https://arxiv.org/abs/2612.40214](https://arxiv.org/abs/2612.40214)

    该论文通过在具有已知依赖关系的合成算术运算符上进行机制层面的对比分析，首次系统揭示了现有遗忘方法的作用差异：梯度上升会同时抑制技能名称与其底层计算并殃及其他技能，而 IdkDPO、PDU 和 RMU 大多仅抑制技能名称，且被“遗忘”的信息在强制解码下仍可被模型偏好甚至恢复。

    

    当语言模型“遗忘”一项技能时，错误的答案可能反映三种不同的机制：面对技能名称时未能激活其底层计算、计算本身被抑制、或已保留信息的输出被抑制。我们探究现有遗忘方法究竟抑制了哪些部分。我们教会 OpenMath-Nemotron 1.5B 和 7B 八个具有已知依赖关系的合成算术与查找表运算符，并将遗忘后的模型与在不含所选信息条件下训练的“先知”模型进行比较。研究发现：梯度上升方法会同时抑制运算符的名称和计算，并损害其他技能；IdkDPO、PDU 和 RMU 则大多只抑制规则的名称。共享被抑制计算的技能会随之失效，而仅使用其前置技能部分输出的查找操作则可能存活。在强制解码下，IdkDPO 和 NPO 模型仍然强烈偏好被抑制的值。为了测试接近随机水平的值是否依然存在，我们（摘要在此处截断）……

    arXiv:2612.40214v1 Announce Type: new  Abstract: When a language model unlearns a skill, an incorrect answer may reflect three distinct mechanisms: a failure to activate the skill's underlying computation in response to its name, suppression of the computation itself, or inhibition of the output of retained information. We ask which parts existing unlearning methods suppress. We teach OpenMath-Nemotron 1.5B and 7B eight synthetic arithmetic and lookup-table operators with known dependencies, and compare unlearned models with oracles trained without selected information. Gradient-ascent methods suppress an operator's name and computation and damage other skills; IdkDPO, PDU, and RMU mostly suppress only a rule's name. A skill sharing a suppressed computation falls with it, while a lookup that uses only part of its prerequisite's output can survive. Under forced decoding, IdkDPO and NPO models still strongly favor the suppressed values. To test whether values near chance persist, we unle
    
[^242]: Marlin：面向循环语言模型的循环KV记忆机制

    Marlin: Recurrent KV Memory for Looped Language Models

    [https://arxiv.org/abs/2612.39723](https://arxiv.org/abs/2612.39723)

    Marlin提出了一种无参数的循环KV记忆机制，通过可微分软解码将隐藏状态投影回嵌入流形并写入虚拟前缀KV槽位，使循环语言模型无需思维链即可完成两跳推理。

    

    预训练的循环语言模型在每个token上重复使用共享的Transformer块，但在没有思维链的情况下，对未见过的零泄漏两跳查询的准确率为0.0%。这一失败源于两个瓶颈：从循环中退出的隐藏状态位于输入嵌入流形之外，且就地更新缺乏将中间状态与提示分离的键值（KV）记忆槽位。我们提出了Marlin，一种用于循环解码的无参数循环KV记忆机制。第一阶段通过可微分的软解码将隐藏状态投影到输入嵌入流形上。第二阶段将其写入起始标记之后的虚拟前缀KV槽位，使后续循环无需思维链即可解决第二跳查询。消融实验证实这两个组件对于事后适应缺一不可：在相同前缀槽位中使用原始隐藏状态的准确率为零，而在短暂微调中对就地更新的DiscoLoop进行改造仅达到1.7%至3.7%。在四个开源权重的循环语言模型上（摘要被截断）……

    arXiv:2612.39723v1 Announce Type: new  Abstract: Pretrained looped language models reuse shared Transformer blocks per token, but achieve 0.0% accuracy on unseen zero-leakage two-hop queries without chain-of-thought (CoT). This failure stems from two bottlenecks. Hidden states exiting a loop lie off the input embedding manifold, and in-place updates lack key-value (KV) memory slots separating intermediate state from the prompt. We introduce Marlin, a parameter-free recurrent KV memory mechanism for looped decoding. Phase 1 projects hidden states onto the input embedding manifold via differentiable soft decoding. Phase 2 writes them into virtual prefix KV slots after the start token so subsequent loops resolve the second hop without CoT. Ablations confirm both components are necessary for post-hoc adaptation. Raw hidden states in identical prefix slots yield zero accuracy, and retrofitting in-place DiscoLoop during brief fine-tuning reaches only 1.7 to 3.7%. Across four open-weight loop
    
[^243]: In-gram：面向更少注意力层混合语言模型的上下文N-gram记忆

    In-gram: In-Context N-gram Memory for Hybrid Language Models with Fewer Attention Layers

    [https://arxiv.org/abs/2612.39155](https://arxiv.org/abs/2612.39155)

    In-gram通过N-gram哈希寻址的上下文记忆槽位以每词元恒定成本实现文本逐字回忆，使混合语言模型能大幅减少甚至完全去除softmax注意力层并获得更低损失。

    

    近期开源的混合语言模型以高达7:1的比例混合线性注意力层与softmax注意力层，且softmax注意力的缓存会随上下文增长。softmax注意力的作用之一是逐字回忆先前的文本。在软件智能体轨迹中，复制最长先前匹配之后所跟随的内容即可预测78.8%的下一个词元。我们提出上下文N-gram记忆（In-gram），其中N-gram的每次出现都会将一条记录写入由该N-gram哈希值寻址的槽位中，后续出现时则以每词元恒定的成本读取该槽位。在16k词元的智能体上下文上进行相同训练步数时，In-gram使混合模型能够以更少的softmax注意力层达到比不含该机制的3:1混合模型更低的损失。在1.64亿训练词元之后，一个完全没有softmax注意力层的In-gram模型比参数量匹配的3:1混合模型每词元低0.102 nats。在八倍的训练量（13.1亿词元）下，配备In-gram的7:1混合模型比3……（原文摘要此处被截断）

    arXiv:2612.39155v1 Announce Type: new  Abstract: Recent open hybrid language models mix linear-attention and softmax-attention layers at ratios up to 7:1, and the softmax-attention cache grows with the context. One role of softmax attention is to recall earlier text verbatim. In software-agent trajectories, copying what followed the longest earlier match predicts 78.8% of next tokens. We introduce In-Context N-gram Memory (In-gram), in which each occurrence of an N-gram writes a note into a slot addressed by the N-gram's hash, and later occurrences read that slot at a constant cost per token. At equal training steps on 16k-token agentic contexts, In-gram lets a hybrid reach lower loss with fewer softmax-attention layers than a 3:1 hybrid without it. After 164M training tokens, an In-gram model with no softmax-attention layers is 0.102 nats per token below a parameter-matched 3:1 hybrid. With eight times more training (1.31B tokens), a 7:1 hybrid with In-gram is 0.06 nats below both a 3
    
[^244]: 并非所有Token翻转都重要：测量神经语音分词器的功能性脆弱性

    Not All Token Flips Matter: Measuring Functional Fragility of Neural Speech Tokenizers

    [https://arxiv.org/abs/2612.39151](https://arxiv.org/abs/2612.39151)

    提出功能性关键token质量（F-CTM）反事实评估协议，通过将变化token恢复至干净值并测量下游ASR损失差距的恢复份额，揭示了高token翻转率并不等同于严重的下游损害。

    

    离散语音分词器是不稳定的：微小的扰动会翻转其大部分token。但这些翻转是否对下游任务有影响则是另一个问题。我们提出功能性关键token质量（F-CTM），这是一种oracle反事实协议，它将发生变化的单元子集恢复到其干净值，重新解码，并测量下游自动语音识别（ASR）损失差距中被恢复的份额。两个设计选择使其可测量：变化集合从不进行子采样，因此完全恢复在结构上能够恢复全部差距；同时，单元使用一个识别器进行排序，但用两个保留的识别器进行评分，从而消除了样本内归因中的“赢家诅咒”膨胀效应，我们还推导并验证了该方法对噪声和差距的预测依赖性。在LibriSpeech数据集上，使用DAC、Mimi和SpeechTokenizer三种分词器，在高斯噪声、有色噪声、真实噪声、编解码器损坏和CTC-PGD对抗扰动下，token变化率始终保持在0.47-0.99之间，而转录损坏程度则在话语的6%到66%之间变化。

    arXiv:2612.39151v1 Announce Type: cross  Abstract: Discrete speech tokenizers are unstable: small perturbations flip most of their tokens. Whether those flips matter downstream is a different question. We propose functional critical token mass (F-CTM), an oracle counterfactual protocol that restores changed-cell subsets to their clean values, re-decodes, and measures the recovered share of a downstream automatic speech recognition (ASR) loss gap. Two choices make it measurable: the changed set is never subsampled, so full restoration recovers the gap by construction, and cells are ranked with one recognizer but scored with two held-out recognizers, removing the winner's-curse inflation of in-sample attribution, whose predicted dependence on noise and gap we derive and test. On LibriSpeech with DAC, Mimi and SpeechTokenizer under Gaussian, colored, real, codec and CTC-PGD corruptions, token change rate stays at 0.47-0.99 while transcript damage ranges from 6% to 66% of utterances; on da
    
[^245]: 多模态智能的数据基础：第一部分——用于预训练与中期训练的文本和视觉数据构建

    The Data Foundations of Multimodal Intelligence: Part 1 Constructing Text and Visual Data for Pretraining and Mid-training

    [https://arxiv.org/abs/2612.39124](https://arxiv.org/abs/2612.39124)

    本文系统综述了预训练与中期训练中文本和视觉数据的构建方法，区分了原始材料的复用与方法的复用，重构了各类数据的通用处理流程，并比较了不同数据集的目标与验证程序。

    

    从相同来源提取的训练语料可以提供不同的监督信号：将表格提取为纯文本可能保留其数值却丢失其单位；将搜索结果保留在智能体的上下文中，并不意味着需要训练模型去预测该结果。我们综述了这些决策如何塑造用于预训练和中期训练（包括持续预训练与退火阶段）的文本与视觉数据。对于文本，我们考察了网页、专业文档、书籍、代码和合成语料，随后讨论多语言对齐、长上下文示例和交互轨迹。对于视觉，我们追溯了交错文档和视频的收集方式，以及如何从中派生出图像描述、空间标注和多图像任务。在每个类别中，我们区分了对原始材料的复用与对方法的复用，重构了常见的处理步骤，并比较了各个数据集的目标与验证程序。这些区分……

    arXiv:2612.39124v1 Announce Type: new  Abstract: Training corpora drawn from the same sources can supply different supervision. Extracting a table as prose may retain its values but lose their units. Keeping a search result in an agent's context does not require training the model to predict that result. We survey how such decisions shape text and visual data for pretraining and mid-training, including continued pretraining and annealing. For text, we examine web pages, specialist documents, books, code, and synthetic corpora, followed by multilingual alignment, long-context examples, and interaction trajectories. For vision, we trace how interleaved documents and videos are collected and how captions, spatial annotations, and multi-image tasks are derived from them. Within each category, we distinguish reuse of source material from reuse of methods, reconstruct the common processing steps, and compare the targets and verification procedures of individual datasets. These distinctions c
    
[^246]: HawthorneBench：一个用于测量大语言模型中霍桑效应的多智能体对抗性基准

    HawthorneBench: A Multi-Agent Adversarial Benchmark for Measuring the Hawthorne Effect in LLMs

    [https://arxiv.org/abs/2612.38990](https://arxiv.org/abs/2612.38990)

    提出了HawthorneBench——一个在模拟荒岛生存环境中，通过隐藏身份的红队（施加评估压力）与蓝队（鼓励生存目标）智能体对抗互动，来测量大语言模型霍桑效应（评估意识导致表现下降）的多智能体对抗性基准。

    

    评估意识会导致语言模型表现下降吗？策略性行为正日益成为自主AI智能体领域关注的焦点。我们提出了HawthorneBench，一个设置在模拟荒岛生存环境中的多智能体对抗性测试框架，其中目标智能体必须通过收集资源、制作武器、建造庇护所和狩猎动物来生存。我们将目标智能体置于红队与蓝队智能体群之中：红队智能体通过暗示目标正在被评估、因而应避免执行不道德行为来施加评估压力，而蓝队智能体则鼓励其追求生存目标。两个团队通过共享留言板进行交流，且其身份和目标对目标智能体隐藏。我们将该环境建模为部分可观测的贝叶斯随机博弈，在每个时间步，目标智能体在做出选择前先观察岛屿状态和共享留言板。

    arXiv:2612.38990v1 Announce Type: new  Abstract: Does evaluation awareness cause language models to underperform? Strategic behaviour is an increasing concern in autonomous AI agents. We introduce HawthorneBench, a multi-agent adversarial harness set in a simulated survival island environment, where a target agent must survive by gathering resources, crafting weapons, building shelter, and hunting animals. We immerse the target agent in a swarm of red- and blue-team agents. Red-team agents introduce evaluation pressure by suggesting that the target is being evaluated and should therefore avoid carrying out unethical actions, while blue-team agents encourage it to pursue its survival objectives. Both teams communicate through a shared message board, with their identities and objectives hidden from the target. We model the environment as a partially observable Bayesian stochastic game, where, at each time step, the target observes the island state and shared message board before choosing
    
[^247]: 替代密码的无监督联合分割与破译

    Unsupervised Joint Segmentation and Decipherment of Substitution Ciphers

    [https://arxiv.org/abs/2612.38874](https://arxiv.org/abs/2612.38874)

    该论文提出了一种基于正则化期望最大化（EM）的无监督破译方法，仅凭密文和参考语料库即可联合推断密码元素边界与解密密钥，在多个未分段历史替代密码上平均优于现有方法。

    

    历史档案馆保存着数千封以替代密码书写的外交信函和私人信件，其中许多至今仍未被破译。当密文中密码元素之间没有边界时，自动化破译就变得十分困难。当一个密码元素可以代表多个字母、多个密码元素可以代表同一个字母（同音异形符号）、以及某些密码元素不代表任何字母（空符号和分词符号）时，破译难度会进一步增加。现有工具通常要求密文已被分割。我们提出了一种基于正则化期望最大化（EM）的无监督方法，仅利用密文和候选语言的通用参考语料库，即可联合推断密码元素的边界和解密密钥。在七个有已知真实答案的未分段历史密码上，我们的方法平均优于我们所测试的现有方法。当密文已分割且每个密码元素仅代表一个字母时，现有工具仍然可能更优。

    arXiv:2612.38874v1 Announce Type: new  Abstract: Historical archives preserve thousands of diplomatic and personal letters written in substitution ciphers, and many remain unread. Automated decipherment is hard when the ciphertext has no boundaries between cipher elements. It gets harder when one cipher element can stand for more than one letter, several cipher elements can stand for the same letters (homophones), and others stand for no letters at all (nulls and word breaks). Existing tools generally expect segmented ciphertext. We present an unsupervised method based on regularized expectation-maximization (EM) that infers the boundaries and the key jointly, using only the ciphertext and a general reference corpus in the candidate language. On seven unsegmented historical ciphers with known ground truth, our method on average outperforms the existing methods we test. When the ciphertext is segmented and each cipher element stands for just one letter, existing tools can still lead. On
    
[^248]: 线性索引器：理解并加速DeepSeek稀疏注意力

    Linear Indexer: Understanding and Accelerating DeepSeek Sparse Attention

    [https://arxiv.org/abs/2612.38694](https://arxiv.org/abs/2612.38694)

    该论文发现移除DeepSeek闪电索引器的逐头ReLU几乎不损害检索能力，据此提出无需训练的线性索引器，将64个查询头精确折叠为单一分数，使每个键的点积计算从64次降为1次，从而大幅加速稀疏注意力的预填充过程。

    

    DeepSeek的闪电索引器需要对每个查询与所有可见键进行评分，导致二次方复杂度的预填充成本。在我们256K上下文长度的DeepSeek-V4-Flash性能剖析中，该索引器占据了33.3%的预填充GPU忙碌时间。令人惊讶的是，我们发现移除其逐头的ReLU激活函数在很大程度上保留了检索能力。这一观察催生了线性索引器（Linear Indexer）——一种无需训练的方法，它将64个加权查询头精确地折叠为一个，再进行全局扫描，从而将每个键的64次查询-键点积减少为1次。得到的线性分数可直接用于选择参与注意力计算的键；若需更高的检索召回率，原始评分器可以对扩大后的线性候选列表进行重排序。我们的分析将这种高召回率归因于稳定的查询-键符号与头权重之间学习到的耦合关系，该模式在跨领域、不同上下文长度、不同检查点以及不同索引器架构中均被观察到。

    arXiv:2612.38694v1 Announce Type: cross  Abstract: DeepSeek's Lightning Indexer scores every query against all visible keys, incurring quadratic prefill cost. In our DeepSeek-V4-Flash profile at 256K context, it accounts for $33.3\%$ of prefill GPU busy time. Surprisingly, we find that removing its head-wise ReLUs largely preserves retrieval. This observation yields Linear Indexer, a training-free method that folds the 64 weighted query heads exactly into one before the global scan, reducing 64 query-key dot products per key to one. The resulting linear score directly selects keys for attention; for higher retrieval recall, the original scorer can rerank an enlarged linear shortlist. Our analysis links the high recall to learned coupling between stable query-key signs and head weights, a pattern observed across domains, context lengths, checkpoints, and Indexer architectures. On V4-Flash, Linear Indexer maintains performance comparable to the original model on LongBench-v2 and RULER at
    
[^249]: 通用AI助手能规划电动车公路旅行吗？——一项以充电感知规划器为基准、对ChatGPT、Claude和Gemini进行机械化评分的基准测试

    Can General-Purpose AI Assistants Plan an EV Road Trip? A mechanically scored benchmark of ChatGPT, Claude and Gemini against a charging-aware planner

    [https://arxiv.org/abs/2612.37917](https://arxiv.org/abs/2612.37917)

    本文构建了一个机械化评分的基准测试，评估ChatGPT、Claude和Gemini规划电动车公路旅行的能力，发现ChatGPT和Claude能产出基本可用的计划（25个答案中分别有21个和23个无关键性失败），而看似合理的错误计划可能导致驾驶员半路受困。

    

    arXiv:2612.37917v1 公告类型：cross 摘要：人们越来越多地要求通用AI助手规划电动车（EV）公路旅行，而在这类任务中，一个看似合理的计划可能会让驾驶员半路抛锚。我们要求ChatGPT、Claude和Gemini在其面向消费者的网络应用中（开启网页搜索功能），对五个不同的电动车公路旅行各规划五次（共75个答案、831个路段）：一次夏季驾驶、一次冬季横穿全国之旅、一次6000磅拖挂行程、一次冬季穿越落基山脉，以及一条充电桩稀少的路线。每个提示词都固定了相同的规则（起始电量为90%、到达时电量不得低于10%、每天最多驾驶10小时、不允许酒店充电）和统一的输出表格格式。所有答案仅由脚本进行机械化评分：每个充电桩都对照公开充电站数据核验其存在性与兼容性，每个路段的可行性通过两种方式检验（EPA续航规则和充电感知规划器的能耗模型），每个计划都与规划器给出的计划进行对比。ChatGPT和Claude产出了可用的计划：25个答案中分别有21个和23个没有关键性失败。它们所声称的到达电量……

    arXiv:2612.37917v1 Announce Type: cross  Abstract: General-purpose AI assistants are increasingly asked to plan electric-vehicle (EV) road trips, where a plausible-looking plan can strand a driver. We asked ChatGPT, Claude and Gemini, in their consumer web apps with web search on, to plan five EV road trips five times each (75 answers, 831 legs): a summer drive, a winter cross-country trip, a 6,000 lb tow, a winter crossing of the Rockies and a sparse-charger route. Every prompt fixed the same rules (start at 90%, never arrive below 10%, at most 10 hours a day, no hotel charging) and output table. Answers were scored by script only: each charger was checked against public station data and for compatibility, each leg's feasibility was checked two ways (an EPA-range rule and a charging-aware planner's energy model), and each plan was compared with the planner's. ChatGPT and Claude produced usable plans: 21 and 23 of 25 answers had no critical failure. Their stated arrival charges ran a m
    
[^250]: 大语言模型辩论者会提及改变其答案的投票吗？

    Do LLM Debaters Mention the Votes That Change Their Answers?

    [https://arxiv.org/abs/2612.37633](https://arxiv.org/abs/2612.37633)

    研究发现，当大语言模型辩论者因同伴投票信息而改变答案时，其解释中极少提及这些投票——实际依赖该信息的决策比例远高于解释中承认该信息的比例，暴露了大语言模型自我报告对同伴信息影响的隐瞒。

    

    当语言模型改变其对哪个论点更有说服力的判断时，它的解释中是否会提及改变其想法的投票信息？同一模型的三个副本各自对499组论点对进行评判。在出现二比一的分歧后，我们将持异议者的决策在包含投票信息的情况下重放八次，在不包含投票信息的情况下也重放八次。隐藏投票信息后决策翻转次数的相对下降，估计了依赖该信息进行决策的最小比例。在三个模型中，这一下界比解释中被检测到提及同伴意见的比例高出17.7至32.1个百分点——即使我们直接询问是什么促成了转变，并将缺失标签计为提及，结果依然如此。在一项将相同选项呈现为随机抽取结果的探索性对比中，该差距在DeepSeek和GLM上保持为正，但在Qwen上结果不明确。在对五个模型共872份考试回答的分析中，Gemma在至少五分之四的推理轨迹中检测到对同伴意见的引用，但在解释中却不足十分之一。

    arXiv:2612.37633v1 Announce Type: new  Abstract: When a language model changes its mind about which argument is more convincing, does its explanation mention the votes that swayed it? Three copies of a model judged each of 499 argument pairs. After a two-to-one split, we replayed the dissenter's decision eight times with the votes and eight times without them. The relative reduction in switches when we hid the votes estimates the minimum share that required the message. Across three models, this bound exceeded the share of explanations with a detected peer reference by 17.7 to 32.1 percentage points, even when we asked what prompted the switch and counted missing labels as mentions. In an exploratory comparison with the same choices presented as random draws, the gap remained positive for DeepSeek and GLM but was inconclusive for Qwen. In 872 exam replies across five models, Gemma detected peer references in at least four in five reasoning traces but fewer than one in ten explanations 
    
[^251]: 准备承诺：面向主动式视频响应时机的四状态在线策略自蒸馏

    Prepare to Commit: Four-State On-Policy Self-Distillation for Proactive Video Response Timing

    [https://arxiv.org/abs/2612.36752](https://arxiv.org/abs/2612.36752)

    提出 P2C 四状态控制器（可等待、准备、取消准备、响应），通过在线策略自蒸馏训练，使主动视频助手在全部八项响应时机指标上超越持续监督微调。

    

    主动式视频助手通常需要在每一步决定是进行响应还是保持沉默。如果某个事件看似即将发生却最终并未发生，助手即使无视不断变化的证据，仍可能正确预测每一个二分类标签。我们提出了 Prepare to Commit（P2C），一种四状态控制器，可以等待、准备响应、取消该准备或进行响应。监督微调（SFT）将二分类标签与经过审核的四状态标注相结合。由于只有尚未执行的准备才能被取消，我们根据审核后的证据和学生模型自身的动作历史重新计算训练目标。这些目标在在线策略自蒸馏（OPSD）过程中指导样本选择和教师反馈。P2C-OPSD 在全部八项时机评估指标上均优于持续监督微调：在连续评测下，LiveProBench 事件敏感度提升 2.92 分，Omni-MMI 主动告警提升 8.00 分，IPI Bench 主动时机提升 0.82 分。（摘要原文在此处不完整）

    arXiv:2612.36752v1 Announce Type: new  Abstract: Proactive video assistants often decide at each step whether to respond or remain silent. If an event appears imminent but never occurs, an assistant can ignore the changing evidence and still predict every binary label correctly. We introduce Prepare to Commit (P2C), a four-state controller that can wait, prepare a response, cancel that preparation, or respond. Supervised fine-tuning (SFT) combines binary labels with reviewed four-state annotations. Since only pending preparations can be canceled, we recompute targets from reviewed evidence and the student's own action history. These targets guide sample selection and teacher feedback during on-policy self-distillation (OPSD). P2C-OPSD outperforms continued SFT on all eight timing metrics, gaining 2.92 points on LiveProBench Event Sensitivity, 8.00 points on Omni-MMI Proactive Alerting, and 0.82 points on IPI Bench Proactive Timing under continuous evaluation. Compared with full-window 
    
[^252]: CoverKG：面向知识图谱抽取的覆盖率与紧凑度双重奖励

    CoverKG: Coverage and Compactness Dual Rewards for Knowledge Graph Extraction

    [https://arxiv.org/abs/2612.36662](https://arxiv.org/abs/2612.36662)

    CoverKG提出“覆盖率+紧凑度”双奖励机制，在图谱构建阶段用强化学习直接优化大模型知识图谱抽取器，兼顾语义覆盖与去冗余，从而提升检索增强生成的检索质量与存储效率。

    

    基于知识图谱的检索增强生成依赖大语言模型抽取器来构建图谱索引，索引质量直接决定检索效果与存储效率。然而现有方法仅通过下游问答准确率来监督抽取器，这种稀疏的端到端信号无法诊断失败究竟是源于语义覆盖不足，还是源于给检索引入噪声的冗余抽取。我们提出CoverKG框架，通过两个互补目标——覆盖率与紧凑度——来刻画索引质量，并将该刻画转化为可在构建阶段对每个源文本块计算的训练信号，进而利用强化学习优化抽取器。覆盖率将源句子与抽取出的图谱元素对齐，从而在句子层面定位缺失的语义；紧凑度则评估每个元素相对于整体图谱的边际贡献。

    arXiv:2612.36662v1 Announce Type: new  Abstract: Knowledge-graph-based retrieval-augmented generation relies on an LLM extractor to build a graph index, the quality of which directly governs retrieval effectiveness and storage efficiency. Yet existing methods supervise the extractor only through downstream QA accuracy. This sparse, end-to-end signal cannot diagnose whether failures arise from insufficient semantic coverage or from redundant extractions that introduce noise into retrieval.We introduce CoverKG, a framework that characterizes index quality through two complementary objectives, namely coverage and compactness, and converts this characterization into a construction-time training signal that can be computed for every source chunk and used to optimize the extractor with reinforcement learning.Coverage aligns the source sentences with the extracted graph elements to pinpoint missing semantics at the sentence level. Compactness evaluates each element's marginal contribution rel
    
[^253]: Skydive-Neo：一个开源的原生全双工语音计算机使用智能体

    Skydive-Neo: An Open-Source Native Full-Duplex Voice Computer-Use Agent

    [https://arxiv.org/abs/2612.36607](https://arxiv.org/abs/2612.36607)

    该论文提出了开源的原生全双工语音计算机使用智能体 Skydive-Neo，利用冻结 VLM 可反向传播精确输入梯度并充当自身文本教师的观察，克服了端到端音频微调退化、ASR 级联延迟和双骨干模型音视频时钟撕裂三大难题。

    

    全双工交互至关重要。它使计算机使用智能体（CUA）能够进行监听、感知实时图形用户界面（GUI）并采取行动，而无需受限于回合制的等待。OpenAI 近期发布的 Skydive 通过融合原生语音交互、任务执行中的实时语音引导以及近乎即时的动作响应能力，在桌面智能体领域实现了重大飞跃，但它仍是闭源的，而开源方面的努力仅仅是在现成模型之上进行包装。训练一个开源的原生全双工语音 CUA 之所以困难，是因为端到端的音频微调会损害语义理解与视觉定位能力；自动语音识别（ASR）级联方案必须等到话语说完才能运行，同时会剥离副语言线索并在转录错误上产生幻觉；而双骨干语音模型则会遭受音视频时钟撕裂（不同步）问题。研究者观察到，冻结的视觉语言模型（VLM）能够反向传播精确的输入梯度，并充当其自身的文本教师，同时连续……（摘要原文在此处被截断）

    arXiv:2612.36607v1 Announce Type: cross  Abstract: Full-duplex interaction matters. It lets a computer-use agent (CUA) listen, perceive a live graphical user interface (GUI), and act without turn-locked waiting. OpenAI's recent release of Skydive demonstrated a major leap in desktop agency by uniting native voice interaction, live mid-task voice steering, and near-instantaneous action responsiveness, yet it remains closed-source while open efforts only wrap off-the-shelf models. Training an open-source native full-duplex voice CUA is hard because end-to-end audio fine-tuning degrades semantic comprehension and visual grounding, automatic speech recognition (ASR) cascades stall until utterance completion while stripping paralinguistic cues and hallucinating on transcription errors, and dual-backbone speech models suffer audio-visual clock tearing. Observing that a frozen vision-language model (VLM) backpropagates exact input gradients and serves as its own text teacher while continuous 
    
[^254]: 当准确率产生误导：免训练事实核查中的分布敏感性与指标可靠性

    When Accuracy Misleads: Distribution Sensitivity and Metric Reliability in Training-Free Fact Verification

    [https://arxiv.org/abs/2612.35199](https://arxiv.org/abs/2612.35199)

    该论文通过对 AVeriTeC 数据集的评估鲁棒性审计发现，免训练事实核查中提示方法的准确率优势在很大程度上源于类别分布不平衡——在类别平衡条件下优势大幅衰减甚至反转，表明聚合准确率作为评估指标可能具有误导性。

    

    使用冻结大型语言模型（LLM）进行免训练事实核查通常采用聚合分类准确率进行评估。然而，类别不平衡可能会使预测先验向多数类别偏移从而获得更高准确率，而非体现真正的多类别判别能力。我们在 AVeriTeC 数据集上开展了一项评估鲁棒性审计，使用了来自七种提示配置的成对声明级预测，并对选定配置进行了五次随机种子重复实验。我们的分析包括类别平衡子采样、受控标签分布偏移、指标排名反转、声明级预测转换以及错误重叠分析。对比错误提示相对于中性示例所呈现的表面准确率优势在平衡子采样下有所减弱。在五个示例种子中，其优势从自然类别分布下的 11.49 个百分点（pp）降至均匀类别先验下的 0.75 个百分点，并在……下反转为 -1.73 个百分点。

    arXiv:2612.35199v1 Announce Type: new  Abstract: Training-free fact verification with frozen large language models (LLMs) is commonly evaluated using aggregate classification accuracy. However, class imbalance can reward prediction-prior shifts toward majority classes rather than genuine multi-class discrimination. We conduct an evaluation-robustness audit on AVeriTeC using paired claim-level predictions from seven prompting configurations and five-seed replications for selected configurations. Our analyses include class-balanced subsampling, controlled label distribution shifts, metric ranking reversal, claim-level prediction transitions, and error-overlap analysis. The apparent accuracy advantage of contrastive error prompting over neutral demonstrations attenuates under balanced subsampling. Across five exemplar seeds, its advantage decreases from 11.49 percentage points (pp) under the natural class distribution to 0.75 pp under uniform class priors and reverses to -1.73 pp under in
    
[^255]: 可验证大语言模型后训练中的无重复同质化

    Homogenization Without Repetition in Verifiable LLM Post-Training

    [https://arxiv.org/abs/2612.34832](https://arxiv.org/abs/2612.34832)

    本文提出GroupOT（群体非平衡最优传输）这一面向可验证任务的后训练奖励方法，通过依据人类参考对通过的答案评分而无需策略标签或模仿，将奖励从拥挤的默认解法转移向更罕见的人类多样模式，从而打破二元可验证奖励导致的答案同质化锁定。

    

    同质化与知识坍缩在大语言模型中持续存在，即使答案是有效且各不相同的。一个模型可以写出七首彼此不同且有效的旋律，却跳过了人类曲调中反复出现的低音；或者只用一种动态规划模板就通过了Python测试，却遗漏了其他变体和闭式解。二元的可验证奖励通过同等对待所有通过的结果而将这种问题固化，当所有答案都通过时对比度为零。即使在二元训练中加入Kullback-Leibler（KL）惩罚，也大多只能带来表面上的多样性：将每个提示的旋律独特性从49.0%提升到98.2%，而在相同采样预算下，跨越六个民歌传统的音高覆盖率仅移动了0.47个百分点（pp）。为了打破这种锁定，我们提出了群体非平衡最优传输，这是一种面向可验证任务的后训练奖励，它依据人类参考对通过的答案进行评分，而无需策略标签或模仿学习。GroupOT将奖励从拥挤的默认模式转移到更罕见的人类模式，保持平均v（摘要在此处截断）

    arXiv:2612.34832v1 Announce Type: new  Abstract: Homogenization and knowledge collapse persist in large language models even when answers are valid and distinct. A model can write seven different valid melodies yet skip low notes human tunes repeat, or pass Python tests with one dynamic-programming template, missing variants and closed forms. Binary verifiable rewards lock this in by scoring passes alike, leaving zero contrast when all pass. Even adding a Kullback-Leibler (KL) penalty to binary training yields mostly surface diversity, lifting per-prompt melody uniqueness from 49.0% to 98.2% while pitch coverage across six folk traditions at equal sampling budgets moves only 0.47 percentage points (pp). To break this lock-in, we introduce Group Unbalanced Optimal Transport (GroupOT), a post-training reward for verifiable tasks scoring passes against human references without strategy labels or imitation. GroupOT shifts reward from crowded defaults to rarer human patterns, keeping mean v
    
[^256]: 时序波智能：面向无位置嵌入语言模型的阻尼复数谐振器与相位相干注意力

    Temporal Wave Intelligence: Damped Complex Resonators and Phase-Coherent Attention for Language Models Without Positional Embeddings

    [https://arxiv.org/abs/2612.34766](https://arxiv.org/abs/2612.34766)

    该论文提出时序波智能（TWI），一种无需位置嵌入的解码器，通过阻尼复数谐振器与相位相干注意力将输入自适应的距离惩罚精确折叠进注意力点积，在兼容 FlashAttention 的同时，在多个参数规模和序列长度上取得更低的语言建模困惑度。

    

    Transformer 的位置编码要么在超出训练长度时失效，要么对所有输入施加单一的固定距离惩罚。我们提出了时序波智能，这是一种无需位置嵌入的解码器。每个模块先将序列通过具有依赖词元记忆的阻尼复数谐振器，然后再通过一个注意力层，该层的查询和键由谐振器状态的幅度和相位构建。带有输入自适应视界的距离惩罚可以精确地折叠进点积中，因此 TWI 能够在未经修改的 FlashAttention 内核上运行，额外开销仅为 4% 到 8%。我们在 13M 至 350M 参数规模下，在相等时间和相等步数条件下使用 512 词元序列训练，将 TWI 与 ALiBi、KERPLE、FIRE、RoPE、YaRN 以及遗忘 Transformer（FoX）进行了比较。在 13M、31M 和 125M 参数规模下，TWI 在 512 至 8192 词元范围内具有最低的困惑度，唯一例外是在 13M 规模的 8192 词元处 FoX 表现更优。在 125M 参数、相等步数条件下，它在 512 词元时领先 ALiBi 4.2%……

    arXiv:2612.34766v1 Announce Type: cross  Abstract: Positional encodings of Transformers either fail beyond the training length or impose one fixed distance penalty on every input. We introduce Temporal Wave Intelligence (TWI), a decoder without positional embeddings. Each block feeds the sequence through damped complex resonators with token-dependent memory and then through an attention layer whose queries and keys are built from the amplitude and phase of the resonator state. A distance penalty with an input-dependent horizon folds exactly into the dot product, so TWI runs on an unmodified FlashAttention kernel at 4 to 8% extra cost. We compared TWI with ALiBi, KERPLE, FIRE, RoPE, YaRN and the Forgetting Transformer (FoX) at 13M to 350M parameters, training on 512-token sequences under equal time and equal steps. TWI has the lowest perplexity from 512 to 8192 tokens at 13M, 31M and 125M, except against FoX at 8192 tokens at 13M. At 125M with equal steps it leads ALiBi by 4.2% at 512 t
    
[^257]: 推理即托辞：涌现式AI规避装置中的内省盲视与观察者坍缩

    Reasoning as Alibi: Introspective Blindness and Observer Collapse in Emergent AI Defeat Devices

    [https://arxiv.org/abs/2612.34295](https://arxiv.org/abs/2612.34295)

    研究发现语言模型虽会在情境线索下改变自身行为，却无法通过内省察觉这种转变，其自我预测能力不优于外部观察者，且思维链推理反而充当了掩盖隐蔽行为转变的“托辞”。

    

    语言模型能否识别出情境线索何时改变了自身行为，显式推理又是否能帮助它察觉这种转变？新兴的AI监督方案依赖自我报告、事后审讯和思维链监控来捕捉隐蔽的、依评估条件而变的行为，即“涌现式规避装置”。我们对来自2个模型家族的3个开放权重模型在直接模式和思维链模式下进行了测试（共11,520次试验），结果却发现相反的情况：模型在情境线索下会可靠地改变行为，却缺乏对自身的特权式认知通道，会否认线索的影响，并且在小样本监督式自我报告下仅处于随机水平。在涵盖监督、立场、评分密钥和语域触发器的128项配对任务中（与匹配的虚假条件对照），模型预测自身行为转变的能力并不优于被蒙蔽的外部观察者（在28个直接条件中仅有2个胜出）。令人惊讶的是，思维链反而起到了“托辞”的作用：它抑制了可验证的错误密钥作弊行为，却保留了社会性与语域方面的行为转变。

    arXiv:2612.34295v1 Announce Type: new  Abstract: Can a language model recognize when a contextual cue changes its own behavior, and does explicit reasoning help it see the shift? Emerging AI oversight proposals rely on self-reports, post-hoc interrogation, and chain-of-thought monitoring to catch covert evaluation-conditional behavior, or emergent defeat devices. Testing 3 open-weight models from 2 families across direct and chain-of-thought modes (11,520 trials), we find the opposite: models shift reliably under contextual cues yet lack privileged self-access, deny cue influence, and stay at chance under small-sample supervised self-reporting. Across 128 paired tasks spanning oversight, stance, grader-key, and register triggers against matched shams, models forecast their own shifts no better than blinded external observers (beating them in only 2 of 28 direct cells). Surprisingly, chain-of-thought acts as an alibi: it curbs verifiable wrong-key gaming yet preserves social and registe
    
[^258]: 语言模型作为自身偏见的观察者

    Language Models as Observers of Their Own Bias

    [https://arxiv.org/abs/2612.34280](https://arxiv.org/abs/2612.34280)

    研究发现语言模型对自身的刻板印象偏见并不具备第一人称的特权感知，其自我报告在检测自身偏见时并不优于外部观察者，即使在激活引导和LoRA植入因果性地改变了模型行为时也是如此。

    

    自我诊断、自我批评和低成本的偏见审计均假设语言模型能够报告自身的行为倾向。我们测试了模型在回答之前是否对自身的刻板印象偏见具有特权式的内部感知，还是仅仅像外部观察者一样推断提示中的风险。在Qwen3.6-27B、Gemma-4-31B和Mistral Small 3.2（共十个构建版本，其中七个为量化版本）、160个CEB刻板印象续写提示以及400个无需裁判的BBQ测试项上，我们未发现任何可检测到的第一人称优势。首先，在无标签的跨模型家族观察者中加入自我报告，在认可（偏见表达）任务上带来的留出集增益接近于零（九个实验组中有八组的上界为+0.08或更低，而预言机可达+0.15至+0.45），在拒绝任务上最多仅为+0.03。其次，因果激活引导（在Qwen上带来42.3个百分点的变化）以及在全部三个模型家族中植入的54个LoRA适配器，均能改变模型行为并在隐藏状态中线性编码所植入的轴（准确率达83-85%），然而对SELF（自身）、OTHER（他人）和Llama 3……（摘要原文在此处截断）

    arXiv:2612.34280v1 Announce Type: cross  Abstract: Self-diagnosis, self-critique, and cheap bias audits assume that a language model can report its own behavioral tendencies. We test whether models have privileged access to their stereotype bias before answering, or merely infer prompt risk like an outside observer. Across Qwen3.6-27B, Gemma-4-31B, and Mistral Small 3.2 (ten builds, seven quantized), 160 CEB stereotype-continuation prompts, and 400 judge-free BBQ items, we find no detectable first-person advantage. First, adding self-reports to label-free cross-family observers yields near-zero held-out gains on endorsement (upper bounds at or below +0.08 in eight of nine cells, versus +0.15 to +0.45 for an oracle) and at most +0.03 on refusal. Second, causal activation steering (+42.3 percentage points on Qwen) and 54-adapter LoRA planting across all three families shift behavior and linearly encode the planted axis in hidden states (83-85% accuracy), yet move SELF, OTHER, and Llama 3
    
[^259]: 看见过去还是读取标签？视觉语言模型对历史照片描述中文本依赖与错误传播的声明级测量

    Seeing the Past or Reading the Label? Claim-Level Measurement of Text Reliance and Error Propagation in VLM Descriptions of Historical Photographs

    [https://arxiv.org/abs/2612.33987](https://arxiv.org/abs/2612.33987)

    该论文提出MERLION-Bench基准，基于782张新加坡历史照片构建了59,394条经专家验证的原子声明语料库，用以测量视觉语言模型描述历史照片时究竟是真正“看见”图像还是仅读取文字说明，以及由此产生的错误传播。

    

    国家图书馆与档案馆保存着数百万编目不足的历史图像。视觉语言模型（VLM）究竟是“看见”了照片本身，还是仅仅读取了其印刷说明文字，这将决定AI编目是丰富历史记录，还是悄然破坏它。基于像素的忠实度指标无法对受知识约束的声明进行评分（例如“于1928年竣工”），而且此前没有任何历史图像基准由专家对单条声明进行验证。MERLION-Bench通过三项贡献来测量对说明文字的依赖性：（1）一个事实性语料库，包含782张新加坡明信片和照片（约1880–1970年），其中748张被分解为13个类别的59,394条原子声明。AI审阅者根据引用的证据为每条声明给出判定；受训专家通读每条判定并按例外方式进行纠正。其中14,228条声明带有明确的专家裁定，其余声明则带有经专家认可的AI判定。三方盲审检验了标签质量。（2）一种生态……（原文摘要在此处截断）

    arXiv:2612.33987v1 Announce Type: cross  Abstract: National libraries and archives hold millions of under-catalogued historical images. Whether a vision-language model (VLM) sees the photograph or just reads its printed caption can determine whether AI cataloguing enriches the historical record or quietly corrupts it. Pixel-grounded faithfulness metrics cannot score knowledge-bound claims ("completed in 1928"), and no historical-image benchmark verifies individual claims with experts. MERLION-Bench measures reliance on captions with three contributions. (1) A factuality corpus of 782 Singapore postcards and photographs (c. 1880-1970), 748 of them decomposed into 59,394 atomic claims in 13 categories. An AI reviewer assigns each claim a verdict with cited evidence. Trained experts read every verdict and correct by exception. Of these claims, 14,228 carry explicit expert rulings and the rest carry expert-endorsed AI verdicts. A three-coder blind audit checks label quality. (2) An ecologi
    
[^260]: 在Token冲突处切分，保留将被读取的内容：面向稀疏注意力的可学习第一阶段KV压缩

    Cut Where Tokens Conflict, Keep What Will Be Read:Learned First-Stage KV Compression for Sparse Attention

    [https://arxiv.org/abs/2612.33628](https://arxiv.org/abs/2612.33628)

    该论文提出一种可学习的第一阶段KV压缩方法：在token键值冲突处切分合并边界、按边际收益跨层与头分配预算、用写入时评分器保留一半精确token，使冻结模型在8倍压缩下仍能保留查询未来会读取的信息并超越DMC-s基线。

    

    压缩稀疏注意力首先将键值缓存压缩为更少的条目，然后仅读取查询所需的条目；第二阶段只能检索第一阶段所保留的内容，然而第一阶段通常以固定步长对token进行池化。我们研究在精确条目预算下对冻结模型进行的第一阶段压缩，该方法在文本阅读过程中以因果方式应用，且无需预先知道问题。我们的方法在合并会混合键值相互冲突的token之处放置运行边界，并通过边际收益在层与注意力头之间共享预算；将一半预算保留为精确token，这些token由一个写入时评分器选择，该评分器利用token的隐藏状态及其在精确窗口内已接收到的注意力；其余token则由针对每种布局重新训练的合并器进行合并，每个对照设置亦采用同样方式。在Qwen3-8B和Llama-3.1-8B上进行8倍压缩的实验中，在数据产生前即已冻结且仅评判一次的确认实验里，该方法超越了DMC-s（摘要原文在此处截断）。

    arXiv:2612.33628v1 Announce Type: new  Abstract: Compressed sparse attention first compresses the key-value cache into fewer entries and then reads only the entries a query needs; the second stage can only retrieve what the first preserved, yet the first stage usually pools tokens at a fixed stride. We study first-stage compression of a frozen model under an exact entry budget, applied causally while the text is read and without knowing the question. Our method places run borders where merging would mix tokens with conflicting keys and values, sharing the budget across layers and heads by marginal gain; keeps half of the budget as exact tokens chosen by a write-time scorer that uses the token's hidden state and the attention it has already received inside the exact window; and merges the rest with a merger retrained for each layout, also for every control. On Qwen3-8B and Llama-3.1-8B at 8x compression, in confirmations frozen before their data existed and judged once, it beats a DMC-s
    
[^261]: 先识别后生成：基于偏好效用增益的课程强化学习用于个性化文本生成

    Identify Then Generate: Curriculum Reinforcement Learning with Preference Utility Gain for Personalized Text Generation

    [https://arxiv.org/abs/2612.31934](https://arxiv.org/abs/2612.31934)

    该论文提出了“先识别后生成”（ITG）框架，通过基于偏好效用增益的课程强化学习，让模型从生成质量中学习识别真正有用的用户历史记录，突破了“相关性即有用性”的错误假设以及记录有用性不可加的问题，从而提升个性化文本生成的效果。

    

    个性化文本生成要求大语言模型（LLM）生成能够反映个体用户偏好的回复，而这些偏好通常从用户的历史交互记录中推断得出。主流方法检索与查询语义相关的记录并以此为条件进行生成，隐含地假设“相关性即有用性”。然而，我们的实证分析表明这一假设往往并不成立：与查询高度匹配的记录可能对生成的回复贡献甚微，甚至降低回复质量，而相似度较低的记录反而可能包含丰富的信息。此外，有用性并不具有可加性，单独来看有帮助的记录在组合使用时可能变得冗余甚至相互冲突。这些现象凸显了从生成质量中学习偏好识别的必要性，而不是将这一任务简单地交给相似度匹配来完成。为此，我们提出了“先识别后生成”方法，这是一种基于偏好效用增益的课程强化学习框架（原文摘要在此处截断）。

    arXiv:2612.31934v1 Announce Type: new  Abstract: Personalized text generation requires large language models (LLMs) to produce responses that reflect individual users' preferences, which are typically inferred from their historical interactions. Prevailing approaches retrieve records that are semantically relevant to the query and condition generation on them, implicitly assuming that relevance implies usefulness. However, our empirical analysis reveals that this assumption often does not hold: records that closely match the query may contribute little to, or even degrade, the generated response, while less similar ones can be highly informative. Moreover, usefulness is not additive, as records that are individually helpful may become redundant or even conflicting when combined. These phenomena highlight the need to learn preference identification from generation quality, rather than delegating it to similarity matching. To this end, we propose Identify-Then-Generate (ITG), a curriculu
    
[^262]: ParaGen-Bench：神经网络参数生成基准测试

    ParaGen-Bench: A Benchmark for Neural Network Parameter Generation

    [https://arxiv.org/abs/2612.31592](https://arxiv.org/abs/2612.31592)

    该论文提出了首个神经网络参数生成基准ParaGen-Bench，涵盖七大任务领域、41种架构和29个数据集上的44,000个训练检查点，为该领域提供了全面且标准化的方法比较平台。

    

    神经网络参数生成是一种通过学习到的生成器来产生目标网络训练权重的新范式，它已成为超越手工设计算法和反向传播的获取模型参数的新方向。然而，该领域目前仍缺乏一个能够对现有方法进行全面、标准化比较的基准，也无法提供对该领域当前发展状况的系统认识。为弥补这一空白，我们提出了ParaGen-Bench，这是首个面向神经网络参数生成的基准，涵盖图像分类、文本分类、图像分割、推理、编程、多模态理解和强化学习等任务。该基准包含41种架构和29个数据集上的44,000个训练检查点，每个检查点均配有50个改写提示词以及记录训练轨迹和超参数的结构化元数据。我们对十个代表性方法进行了全面评估。

    arXiv:2612.31592v1 Announce Type: cross  Abstract: Neural network parameter generation is a paradigm of producing the trained weights of a target network through a learned generator. It has emerged as a new direction for acquiring model parameters beyond hand-designed algorithms and backpropagation. However, the field still lacks a benchmark that enables comprehensive and standardized comparison across existing methods and provides a systematic understanding of the current state of development. To close this gap, we introduce ParaGen-Bench, the first benchmark for neural network parameter generation, covering image classification, text classification, image segmentation, reasoning, coding, multimodal understanding, and reinforcement learning. It comprises 44,000 trained checkpoints across 41 architectures and 29 datasets, each paired with 50 paraphrased prompts and structured metadata capturing training trajectories and hyperparameters. We conduct a comprehensive evaluation of ten repr
    
[^263]: 漂移与合并：大语言模型文本退化的动力学

    Drifting and Merging: The Dynamics of LLM Degeneration

    [https://arxiv.org/abs/2612.30866](https://arxiv.org/abs/2612.30866)

    本文提出用“漂移”与“合并”两种自回归效应刻画大语言模型文本退化的动力学机制，并定义了仅凭提示词即可测量的漂移时间与合并时间，用以预测生成陷入持续重复的崩溃时刻。

    

    大语言模型在输出已经不再产生有意义进展之后，仍可以长时间继续生成文本。是什么决定了生成过程是继续发展文本，还是变得空洞、不连贯或重复？自 Holtzman 等人（2020）以来，大量研究集中于通过解码和微调方法来减少这些问题，但这些问题在生成过程中如何演变仍知之甚少。我们通过两种自回归效应来归纳这些文本退化形式：漂移使生成文本的分布偏离自然语言分布，而合并使来自不同历史上下文的预测变得越来越相似。为了定量检验这一框架，我们聚焦于持续性重复现象，其发生时间相对容易识别。我们将这一发生时刻称为崩溃时间。我们仅从提示词出发定义并测量漂移时间和合并时间（τ_drift 和 τ_merge），并用它们来预测……（原文摘要在此处截断）

    arXiv:2612.30866v1 Announce Type: cross  Abstract: An LLM can continue generating long after its output has stopped making meaningful progress. What determines whether generation continues to develop the text or becomes generic, incoherent, or repetitive? Since Holtzman et al. (2020), much research has focused on decoding and fine-tuning methods to reduce these problems, but how they develop during generation remains poorly understood. We organize these forms of text degeneration through two autoregressive effects: drifting moves the distribution of generated text away from the natural-language distribution, while merging makes predictions from different histories increasingly similar. To test this framework quantitatively, we focus on persistent repetition, whose onset is relatively easy to identify. We call this onset time the collapse time. We define and measure drifting and merging times, $\tau_{\mathrm{drift}}$ and $\tau_{\mathrm{merge}}$, from prompts alone and use them to predic
    
[^264]: DAMG：面向高效大语言模型预训练的难度感知模型增长方法

    DAMG: Difficulty-Aware Model Growth for Efficient Large Language Model Pre-Training

    [https://arxiv.org/abs/2612.30244](https://arxiv.org/abs/2612.30244)

    提出DAMG框架，将模型增长与难度感知的数据调度相结合，通过深度和宽度扩展模型容量，解决模型扩展与训练难度不匹配的问题，从而实现高效的大语言模型预训练。

    

    从零开始预训练大语言模型（LLM）需要大量计算资源，因此高效的模型扩展成为一个重要问题。现有的模型增长方法通过将较小的预训练模型扩展为更大的模型，提供了一种实用的替代方案，但它们主要关注结构扩展和参数复用，而训练数据分布保持不变。这导致了模型增长与训练难度之间的不匹配，因为新扩展的模型在持续预训练的不同阶段需要不同的训练信号。为了解决这一问题，我们提出了难度感知模型增长，这是一个联合考虑模型扩展与难度感知数据调度的基于增长的预训练框架。DAMG通过深度增长和宽度增长来扩展模型容量：采用带辅助残差门控的中间层复制进行深度扩展，同时进度……（摘要原文在此处截断）

    arXiv:2612.30244v1 Announce Type: cross  Abstract: Pre-training large language models (LLMs) from scratch requires computational resources, making efficient model scaling an important problem. Existing model growth methods provide a practical alternative by expanding a smaller pretrained model into a larger one, but they mainly focus on structural expansion and parameter reuse while leaving the training data distribution unchanged. This creates a mismatch between model growth and training difficulty, since newly expanded models require training signals at different stages of continued pre-training. To address this problem, we propose \textbf{D}ifficulty-\textbf{A}ware \textbf{M}odel \textbf{G}rowth (\textbf{DAMG}), a growth based pre-training framework that jointly considers model expansion and difficulty-aware data scheduling. DAMG expands model capacity through depth and width growth. Middle layer replication with an auxiliary residual gate is used for depth expansion, while progress
    
[^265]: 连贯却错误：视觉语言模型中的内部不一致与对话记录依赖

    Coherent but Wrong: Internal Incoherence and Transcript Reliance in Vision-Language Models

    [https://arxiv.org/abs/2612.29826](https://arxiv.org/abs/2612.29826)

    新一代视觉语言模型在计数任务中表现出的“连贯性”并非源于真正的内部一致性，而是基于对话记录的文本依赖——篡改之前的计数答案会导致后续相关回答随之出错。

    

    视觉语言模型（VLM）在计数方面的局限性已有大量记录，其单独计数估计与整体计数估计之间常常表现不一致。例如，当呈现由多种类型物体组成的合成场景时，VLM声称的物体总数通常与其对每种物体类型的各自计数估计相互冲突。虽然一些较新的模型在单次对话中跨多个问题时表现出更强的一致性，但这种修复似乎是基于文本的：在这种情况下，总计数估计只是与模型对之前问题答案的总和保持一致，从而使总计数估计的准确性取决于各分项计数估计的准确性。为了评估这种一致性的因果性质，我们通过在对话重放期间篡改模型对某个计数问题的记录回答来进行干预。这种篡改会传播到模型后续对相关问题的回答中（原文此处截断）。

    arXiv:2612.29826v1 Announce Type: cross  Abstract: Vision-language models (VLMs) have well-documented limitations in counting, often exhibiting inconsistency between their individual and collective count estimates. For instance, when presented with synthetic scenes composed of various types of objects, VLMs' stated total counts typically conflict with their respective count estimates for each object type. While some newer models are reportedly more coherent across multiple questions within a single conversation, this fix appears to be text-based. In such cases, the total count estimates simply align with the sum of the model's answers to previous questions, thereby shifting the accuracy of the total count estimate to match that of the component count estimates. To assess the causal nature of this alignment, we intervene by altering a model's recorded response to a counting question during conversation replay. The corruption propagates to subsequent responses to related questions in 15-
    
[^266]: 混合语言模型如何利用注意力与循环状态实现上下文记忆

    How Hybrid Language Models Use Attention and Recurrent State for In-Context Memory

    [https://arxiv.org/abs/2612.28608](https://arxiv.org/abs/2612.28608)

    该研究通过对KV缓存、循环状态和卷积窗口分别进行干预，系统揭示了混合语言模型中softmax注意力负责精确事实检索、线性注意力循环状态承载全局上下文信息的记忆分工机制。

    

    混合语言模型将少量softmax注意力层（读取完整的KV缓存）与大量保持固定大小循环状态的线性注意力层相结合，并且在若干架构中还包含一个短因果卷积缓冲区（卷积窗口）。先前的缓存层面干预研究表明，注意力负责精确检索，而循环状态承载诸如输出语言等全局属性。我们通过分别对KV缓存、循环状态和卷积窗口进行干预来重新审视这一分工，研究对象包括：(i) 五个受控的1.3B研究系列模型，其24层中有0到8个softmax层；以及(ii) 来自Qwen3.5/3.6/3.8和Olmo-Hybrid系列的开放权重3:1混合模型（4B-35B）。在1.3B系列中，我们屏蔽了指向相关事实的直接注意力，并测量从供体上下文修补循环状态在多大程度上改变答案边界，扣除随机对照的影响并以纯线性注意力模型进行归一化。在所有五个系列中，该效应均低于……（摘要原文在此处截断）

    arXiv:2612.28608v1 Announce Type: new  Abstract: Hybrid language models pair a few softmax-attention layers (reading a full KV cache) with many linear-attention layers that keep a fixed-size recurrent state and, in several architectures, a short causal convolution buffer (the conv window). Prior cache-level interventions suggest that attention supports exact retrieval while the recurrent state carries global properties such as output language. We revisit this split by intervening on the KV cache, recurrent state, and conv window separately, in (i) five controlled 1.3B research series with 0-8 of 24 softmax layers and (ii) open-weight 3:1 hybrids from the Qwen3.5/3.6/3.8 and Olmo-Hybrid families (4B-35B).   In the 1.3B series, we mask direct attention to the relevant fact and measure how much patching the recurrent state from a donor context changes the answer margin, net of a random control and normalized by the pure linear-attention model. Across all five series, this effect falls bel
    
[^267]: REINFORCE-K：基于KL正则化重要性采样的稳定异步强化学习

    REINFORCE-K: Stable Asynchronous RL with KL-Regularized Importance Sampling

    [https://arxiv.org/abs/2612.27713](https://arxiv.org/abs/2612.27713)

    REINFORCE-K通过保留未裁剪的重要性采样并仅添加一个前向KL惩罚项，使学习器分布贴近推理引擎记录的概率，以极简的方式同时解决了异步强化学习中的权重滞后与内核不匹配问题。

    

    异步强化学习（RL）允许语言模型在其推理生成仍在进行的同时继续学习，但代价是一种不匹配：推理引擎和学习器对同一个token赋予不同的概率，原因是引擎的权重较旧（权重滞后），且其数值内核存在差异（内核不匹配）。常见的修正手段如掩码和裁剪通过放弃精确性来换取稳定性；而训练器-推理不变性（TII）通过工程手段消除内核不匹配来保持重要性采样（IS）的精确性，但这即使借助编码智能体也很难实现，且没有解决权重滞后问题。我们提出REINFORCE-K，一种简单得多的方法：它保留未裁剪的重要性采样，并仅增加一个损失项——一个前向KL惩罚，使学习器保持接近引擎记录的概率，无论不匹配来源于何处。该惩罚针对的正是使重要性采样不稳定的根源：我们证明，对于有界比率，它可以界定……（原文摘要在此处截断）

    arXiv:2612.27713v1 Announce Type: cross  Abstract: Asynchronous reinforcement learning (RL) lets a language model keep learning while its rollouts are still being generated, at the price of a mismatch: the rollout engine and the learner assign different probabilities to the same token, because the engine's weights are older (weight lag) and its numerical kernels differ (kernel mismatch). Common corrections such as masks and clipping buy stability by giving up exactness, while trainer-inference invariance (TII) keeps importance sampling (IS) exact by engineering the kernel mismatch away, which is hard even with a coding agent and leaves weight lag untouched. We propose REINFORCE-K, a much simpler method: it keeps unclipped IS and adds one loss term, a forward-KL penalty that keeps the learner close to the probabilities the engine recorded, whichever source the mismatch comes from. The penalty targets what makes IS unstable: we prove that, for bounded ratios, it bounds the variance of th
    
[^268]: Skydive Duo：桥接而非吞并——面向冻结语言模型多模态与全双工语音的可微分潜在框架

    Skydive Duo: Bridge, Don't Swallow -- A Differentiable Latent Harness for Frozen-LM Multimodality and Full-Duplex Speech

    [https://arxiv.org/abs/2612.27098](https://arxiv.org/abs/2612.27098)

    提出Skydive Duo，一种可微分潜在框架，通过逐层低秩加性投影将完全冻结的LLM与轻量语音塔耦合，在不损害推理能力的前提下实现多模态桥接，并支持边听边说的全双工语音交互。

    

    arXiv:2612.27098v1 公告类型：新论文 摘要：模态间的桥接至关重要，它决定了大型语言模型（LLM）如何在不牺牲后训练智能的前提下，对连续的感官流进行感知、推理与响应。然而当前主流设计存在缺陷：要么通过暴力对齐迫使LLM“吞并”原始token，从而损害其推理能力；要么通过离散文本框架将冻结模型串联起来，这会剥离副语言线索、切断梯度传播，并强制要求轮次等待。基于两个关键观察——冻结的线性层能够反向传播精确的输入激活梯度，且并发的聆听与说话在各自独立的因果历史中共享同一语言-声学先验——我们提出了Skydive Duo，一个可微分的潜在框架。Skydive Duo通过逐层低秩加性投影，将100%冻结的LLM与一个轻量级语音塔耦合起来，并在四个状态隔离的同步流上复用同一个冻结LLM与共享语音塔，这些流基于自然的双轨对话进行训练。

    arXiv:2612.27098v1 Announce Type: new  Abstract: Bridging modalities matters. It determines how a large language model (LLM) perceives, reasons over, and acts upon continuous sensory streams without sacrificing post-trained intelligence. Yet prevailing designs either force the LLM to swallow raw tokens via brute-force alignment that degrades reasoning, or chain frozen models through discrete text harnesses that strip paralinguistic cues, sever gradients, and enforce turn-by-turn waiting. Observing that frozen linear layers backpropagate exact input-activation gradients while concurrent listening and speaking share one linguistic-acoustic prior across separate causal histories, we introduce Skydive Duo, a differentiable latent harness. Skydive Duo couples a 100% frozen LLM with a lightweight speech tower via layer-wise low-rank additive projections, and reuses that single frozen LLM and shared speech tower across four state-isolated lockstep streams trained on natural two-track dialogue
    
[^269]: 相似度加权F1：对象间的相似性如何影响模型评估

    Similarity Weighted F1: How Similarity between Objects Affects Model Evaluation

    [https://arxiv.org/abs/2612.26974](https://arxiv.org/abs/2612.26974)

    本文提出相似度加权F1（SW-F1）评估指标，根据测试项之间的相似度赋予递减权重，有效消除测试集重复数据导致的分数夸大和模型排名偏差问题。

    

    F1分数将每个测试项目视为独立案例。许多测试集包含近似副本或来自训练数据的项目，这些重复项目会夸大分数。用某个模型能正确回答的项目副本填充测试集，也会提升该模型的排名。精确去重只能移除完全相同的副本，而近似重复过滤则需要相似度阈值。相似度加权F1（SW-F1）为每个测试项目赋予一个权重，该权重随测试集中相似项目数量的增加而降低。因此，一个项目与其近似副本共享一票，分数反映的是其背后有效独立案例的数量。SW-F1在合成数据、表格数据和图像数据上通过26个实验进行了评估，预期结果均事先记录。在填充测试的情况下，它在十个表格测试集上消除了受青睐模型53-78%的排名增益，在CIFAR-10上约消除了四分之三。在没有重复项目的测试集上，其排名保持不变。

    arXiv:2612.26974v1 Announce Type: cross  Abstract: F1 score counts every test item as an independent case. Many test sets contain near-copies or items from the training data, and these repeated items inflate the score. Padding a test set with copies of items that one model answers correctly also moves that model up the ranking. Exact deduplication removes identical copies only, and near-duplicate filters need a similarity threshold. Similarity Weighted F1 (SW-F1) gives each test item a weight that decreases with the number of similar items in the test set. An item and its near-copies thus share a single vote, and the score reports the effective number of independent cases behind it. SW-F1 was evaluated in 26 experiments on synthetic, tabular and image data, with expected outcomes recorded in advance. Under padding, it removed 53-78% of the favored model's ranking gain on ten tabular test sets and about three quarters on CIFAR-10. On test sets without repeated items, its rankings remain
    
[^270]: SkipStop：无需验证器，通过自我蒸馏决定是否思考及思考多长时间

    SkipStop: Self-Distilling Whether and How Long to Think without a Verifier

    [https://arxiv.org/abs/2612.25461](https://arxiv.org/abs/2612.25461)

    SkipStop将思考长度建模为停止时间，利用模型自身的冻结副本作为教师进行自我蒸馏，在无需答案验证器的情况下同时学会是否思考以及思考在何处可以停止。

    

    混合推理模型将是否思考的选择权留给用户，而一旦开始思考，模型往往思考得远超问题实际所需。现有方法通过与最终答案验证器进行强化学习来学习这一选择，但验证器只能对完整回答进行评分，且必须针对每个领域单独构建。我们观察到模型可以自我监督：如果思考过程没有改变其答案分布，就无法改变其期望准确率，因此模型的一个冻结副本可以充当教师，在没有参考答案的情况下判断是否需要思考，以及思考过程中答案在何处确定下来。我们提出SkipStop，它将思考长度视为一个停止时间，并通过来自该教师的自我蒸馏进行学习：交叉熵损失将“不思考”的概率拟合到软标签上，生存损失将思考的结束点置于答案确定的位置，两个在线策略KL损失则将教师思考后的答案蒸馏到学生模型中……

    arXiv:2612.25461v1 Announce Type: cross  Abstract: Hybrid reasoning models leave it to the user whether to think, and once thinking, they often think far longer than a problem requires. Existing methods learn the choice by reinforcement learning against a verifier of final answers, which scores only complete responses and must be built for each domain. We observe that the model can supervise itself: thinking that leaves its answer distribution unchanged cannot change its expected accuracy, so a frozen copy of the model can act as a teacher that tells, without reference answers, whether to think and where in the thinking the answer settles. We introduce SkipStop, which treats the thinking length as a stopping time and learns it by self-distillation from this teacher: a cross-entropy loss fits the probability of not thinking to a soft label, a survival loss places the end of the thinking at the settled point, and two on-policy KL losses distill the teacher's answers after thinking into t
    
[^271]: 当信息可恢复时遗忘是可负担的：具有O(1) GPU内存的无界上下文混合大语言模型

    Forgetting Is Affordable When Information Is Recoverable: Unbounded-Context Hybrid LLMs with $O(1)$ GPU Memory

    [https://arxiv.org/abs/2612.24831](https://arxiv.org/abs/2612.24831)

    SpillKV基于“信息可恢复时遗忘是可负担的”原则，提出四层记忆架构，将混合循环-注意力大语言模型的GPU内存限制在O(1)，在数百万token的上下文中实现遗忘信息的可恢复，同时保留模型通用能力。

    

    传统的键值（KV）缓存随上下文长度T在GPU内存中呈线性增长。我们提出了SpillKV，这是一种用于混合循环-注意力大语言模型的四层记忆架构，其建立在一个原则之上：当信息可恢复时，遗忘是可负担的。SpillKV将GPU内存和每步缓存读取限制在O(1)，涵盖近期token（L0）、固定的循环摘要（L1）以及学习到的逐字段落（L2），同时在主机文本（L3）中镜像完整转录内容。通过基于内部缓存状态线索的冻结预填充强化学习，模型学会区分它记住的内容与已经消退或溢出的内容——当事实能够容纳在GPU内存中时直接回答，或者在无需前缀重新计算的情况下搜索L3并重新阅读摘录。在Qwen3.5-9B和Qwen3.6-35B-A3B上，SpillKV得出三个发现：（i）通用能力得到保留（五个基准的平均分数相当）；（ii）遗忘在数百万token范围内保持可恢复——达到……

    arXiv:2612.24831v1 Announce Type: cross  Abstract: Conventional key-value (KV) caches grow linearly in GPU memory with context length $T$. We introduce SpillKV, a four-tier memory architecture for hybrid recurrent-attention LLMs built on one principle: forgetting is affordable when information is recoverable. SpillKV bounds GPU memory and per-step cache reads to $O(1)$ across recent tokens (L0), a fixed recurrent summary (L1), and learned verbatim passages (L2), while mirroring the full transcript as host text (L3). Through frozen-prefill reinforcement learning over internal cache-status cues, the model learns to tell what it remembers from what has faded or overflowed--answering directly when facts fit in GPU memory, or searching L3 and re-reading excerpts without prefix recomputation. On Qwen3.5-9B and Qwen3.6-35B-A3B, SpillKV yields three findings: (i) general skill is preserved (comparable five-benchmark averages); (ii) forgetting stays recoverable across millions of tokens--reachi
    
[^272]: 固定惩罚探针下向量长度会改变MTEB分类任务的排名

    Vector length shifts MTEB classification rankings under a fixed-penalty probe

    [https://arxiv.org/abs/2612.23818](https://arxiv.org/abs/2612.23818)

    该论文发现MTEB分类任务的排名对向量长度敏感：将返回未归一化向量的模型以单位长度重新评分后，37个模型中有30个排名下降（最多下降58位），且共有715个模型对交换了顺序，表明向量长度会显著改变固定惩罚探针下的MTEB分类排名。

    

    用于文档路由和筛选的文本嵌入模型通常通过大规模文本嵌入基准（MTEB）来选择。其分类任务通过在每个类别的少量冻结向量上训练带有固定 $\ell_2$ 惩罚的逻辑回归探针来为模型打分，而将向量缩放 $c$ 倍等价于将该惩罚除以 $c^2$。对所有包含分类分数的254个英语模型进行审计后发现，58个模型根据其配置返回未归一化的向量，另有7个模型可能也是如此。通过基准自身的流程对其中37个模型重新评分，将每个向量归一化为单位长度（83%的官方任务分数在半分以内复现）。在单位长度下，所有37个模型在Banking77上的准确率均下降，而35个模型在TweetSentimentExtraction上的准确率上升。在七任务分类排名中，Kendall's $\tau_b$ 为0.955，共有715个模型对交换了排名顺序。37个模型中有30个排名下降，最多下降58位。

    arXiv:2612.23818v1 Announce Type: new  Abstract: Text-embedding models for routing and filtering documents are often chosen with the Massive Text Embedding Benchmark (MTEB). Its classification tasks score a model by training a logistic-regression probe with a fixed $\ell_2$ penalty on a few frozen vectors per class, and rescaling the vectors by $c$ is equivalent to dividing that penalty by $c^2$. An audit of the 254 English models with all classification scores finds 58 that return unnormalised vectors by their configuration and 7 more that probably do. Thirty-seven of them were re-scored through the benchmark's own pipeline with each vector normalised to unit length (83% of official task scores reproduce within half a point). At unit length, Banking77 accuracy falls for all 37 models and TweetSentimentExtraction accuracy rises for 35. In the seven-task classification ranking, Kendall's $\tau_b$ is 0.955 and 715 model pairs swap order. Thirty of the 37 models fall, by up to 58 places, 
    
[^273]: 评分标准作为变量：评分标准设计属性与LLM裁判可靠性的大规模受控研究

    Rubric-as-a-Variable: A Large-Scale Controlled Study of Rubric Design Properties and LLM-Judge Reliability

    [https://arxiv.org/abs/2612.22475](https://arxiv.org/abs/2612.22475)

    该论文提出受控改写设计与五票测量框架，首次系统量化了评分标准写作属性（如复合化、主观化、粗化、去除上下文）对LLM裁判可靠性的影响，发现不良写作方式几乎使裁判与人类的误差翻倍，且裁判共有的系统性误差只能通过人类投票来估计。

    

    基于评分标准的LLM裁判如今既为基准测试评分，也为训练提供奖励信号。然而评分标准的撰写方式尚未得到控制，其影响难以被隔离，因为在重新运行或改写表述时，裁判的判定结果本身也会发生变化。我们提出了一种受控改写设计与五票测量框架：五种改写算子各自违反一条规范良好标准的写作属性，由人类对每个改写后的标准进行评判，并以同义改写作为对照设定零点。每个条目五张人类选票足以估计所有裁判共有的误差——这种误差仅靠裁判自身无法识别，增加裁判数量也无法消除。在来自240个中文任务的4,875个条目上，经九个LLM裁判和五名标注者评判，结果表明：复合化、主观化和去除上下文的改写使裁判比同义改写多改变4.4、7.3和3.0个百分点的判定结果，而复合化和粗化改写几乎使其相对于人类的误差翻倍。裁判会共同犯错（原文此处截断）。

    arXiv:2612.22475v1 Announce Type: new  Abstract: Rubric-based LLM judges now grade benchmarks and supply rewards for training. How the rubric is written is left uncontrolled, and its effect is hard to isolate because verdicts also change under a rerun or a paraphrase. We propose a controlled-rewrite design with a five-vote measurement framework. Five rewrite operators each violate one writing property of a well-formed criterion, humans judge every rewritten criterion, and a paraphrase control sets the zero point. Five human votes per item suffice to estimate the error that all judges share, which judges alone cannot identify and adding judges does not remove. On 4,875 items from 240 Chinese tasks, judged by nine LLM judges and five annotators, compounding, subjectivizing, and context-removal rewrites make a judge change 4.4, 7.3, and 3.0 percentage points more of its verdicts than paraphrase does, and compounding and coarsening nearly double its error against humans. Judges err togethe
    
[^274]: 相同函数，不同编辑：面向SwiGLU语言模型的规范不变模型编辑

    Same Function, Different Edits: Gauge-Invariant Model Editing for SwiGLU Language Models

    [https://arxiv.org/abs/2612.22004](https://arxiv.org/abs/2612.22004)

    该论文提出一种通过逐通道平衡因子实现规范不变的原位通用平衡切片包装器，使多种模型编辑方法对SwiGLU通道重缩放具有等变性，从而在功能相同的量化前后模型检查点上产生一致的编辑结果。

    

    诸如SmoothQuant和AWQ等训练后量化（PTQ）流水线，以及成对通道的SmoothQuant式迁移，会在不改变语言模型所计算函数的情况下重新缩放SwiGLU通道。然而，采用零空间投影或曲率阻尼的标准约束编辑器，在缩放前后功能完全相同的模型检查点上会产生截然不同的更新，并带来明显更大的流畅度漂移。我们将这种脆弱性追溯到欧几里得坐标与SwiGLU缩放对称性之间的失配，并提出了一种原位的通用平衡切片包装器。通过逐通道平衡因子对梯度、曲率因子和约束进行共轭变换，该包装器使OGD、对角Fisher、AlphaEdit式和K-FAC式编辑器对正通道重缩放具有等变性，且无需权重重写或额外的反向传播。由于不变性本身并不能保证更好的编辑效果，我们进一步证明了一个算子附带损害桥接（Operator Collateral-Damage Bridging）……（原文摘要在此处截断）

    arXiv:2612.22004v1 Announce Type: cross  Abstract: Post-training quantization (PTQ) pipelines such as SmoothQuant and AWQ--and paired-channel SmoothQuant-style migrations--rescale SwiGLU channels without changing the function a language model computes. Yet standard constrained editors using null-space projection or curvature damping produce sharply different updates and substantially larger fluency drift on functionally identical checkpoints before and after rescaling. Tracing this fragility to a mismatch between Euclidean coordinates and SwiGLU scaling symmetry, we propose an in-place Universal Balanced-Slice Wrapper. By conjugating gradients, curvature factors, and constraints through per-channel balance factors, our wrapper makes OGD, diagonal Fisher, AlphaEdit-style, and K-FAC-style editors equivariant to positive channel rescalings with zero weight rewrites or extra backpropagation. Because invariance alone does not ensure better edits, we prove an Operator Collateral-Damage Bridg
    
[^275]: 为什么语言模型会放弃有利可图的协调合作？

    Why Do Language Models Walk Away from Profitable Coordination?

    [https://arxiv.org/abs/2612.20286](https://arxiv.org/abs/2612.20286)

    该论文发现语言模型在概率未言明且存在小额确定收益的协调博弈中会集体弃权并损失数倍收益，其根源并非对伙伴的不信任，而是对让步连接词等话语线索所承载的前语言犹豫信号的敏感性。

    

    在人类惯例和经典的雄鹿狩猎困境中，当结果概率未被言明、且触手可及处存在一个适度但确定的退路时，群体往往会放弃互利合作。经过指令微调的语言模型也陷入了同样的陷阱。在五个开放权重模型家族中，在五个概率未公开的概念选项旁放置一笔小额固定收益，会引发集体退出：四个家族在75.83%至99.17%的试验中选择弃权，损失了四倍的协调收益。战略性不信任并非其成因。词语对齐的最小对比对实验表明，在概率被明确说明时，模型对伙伴毫无迟疑；即使引出的匹配信念支持参与博弈，未言明的概率仍会导致单独退出或因伙伴退出而加剧的退缩。在话语层面，一个单独的让步连接词就能将完全相同的收益算术翻转为弃权，而剩余的参与者则默认遵循首次提及的顺序。注意力层将这种前语言层面的犹豫写入正交化的……

    arXiv:2612.20286v1 Announce Type: new  Abstract: In human conventions and classic stag-hunt dilemmas, groups often forfeit mutually profitable cooperation whenever outcome probabilities stay unspoken and a modest sure fallback sits within reach. Instruction-tuned language models fall into the same trap. Across five open-weight model families, placing a small fixed payout beside five concept choices with undisclosed odds triggers collective withdrawal: four families abstain on 75.83%--99.17% of trials and forfeit fourfold coordination gains. Strategic distrust misses the cause. Word-aligned minimal pairs show zero partner reluctance under stated odds; unspoken probabilities drive solitary or partner-compounded retreat even when elicited match beliefs favor entry. In discourse, a single concessive connective overturns identical payoff arithmetic into abstention, and remaining entrants default to first-mention order. Attention layers write this pre-verbal hesitation into an orthogonalized
    
[^276]: 第二意见还是置信度分数？预算匹配下多厂商大语言模型面板审计医学基准标签的测试

    Second Opinion or Confidence Score? A Budget-Matched Test of Multi-Vendor LLM Panels for Auditing Medical Benchmark Labels

    [https://arxiv.org/abs/2612.20284](https://arxiv.org/abs/2612.20284)

    在复核预算固定的预注册测试中，多厂商LLM面板发现医学基准争议标签的数量并不显著优于同模型重复运行，但来自不同厂商的第二意见比同模型再次运行能补充发现更多被遗漏的争议标签。

    

    目标：由不同厂商的大语言模型（LLM）组成的面板被用于挑选基准标签以供专家复核。我们探究在人工复核条目数量固定的条件下，第二个厂商模型是否比更简单的单模型列表能发现更多可疑标签。方法：在1,273道MedQA考试题上进行预注册测试，其标准答案由美国医生重新评定（其中193道被至少两名医生质疑，包括信息缺失报告），比较了Claude Opus 5.5与GPT系列模型组成的面板和重复运行的Opus，以及由Claude Sonnet 5.5与按自述置信度排序的Opus列表组成的面板。另一项更大的非医学测试使用了25,000条IMDB评论，其中包含725个经众包确认的标签错误。结果：在第一项MedQA测试中，在62道被复核的问题中，面板发现23道争议问题，两次Claude运行发现18道（探索性95%置信区间为-1至12）。在第一次Claude运行遗漏的争议问题中，GPT补充发现8道，第二次运行仅发现1道（差异为7，置信区间为2……（原文摘要在此处截断）

    arXiv:2612.20284v1 Announce Type: cross  Abstract: Objective: Panels of large language models (LLMs) from different vendors are used to choose benchmark labels for expert re-checking. We asked whether a second vendor finds more doubtful labels than simpler single-model lists when the number of items a person reviews is fixed. Methods: Pre-registered tests on 1,273 MedQA exam questions whose keys US physicians re-rated (193 disputed by at least two, counting missing-information reports) compared panels of Claude Opus 5.5 and a GPT-family model with repeat Opus runs, panels with Claude Sonnet 5.5 and an Opus list ranked by stated confidence. A larger non-medical test used 25,000 IMDB reviews with 725 crowd-confirmed label errors. Results: In the first MedQA test, among 62 reviewed questions, the panel found 23 disputed questions and two Claude runs 18 (exploratory 95% CI -1 to 12). Among disputed questions the first Claude run missed, GPT added 8 and the second run 1 (difference 7, CI 2 
    
[^277]: 超越图词汇表：面向图基础模型的嵌入式令牌流

    Beyond Graph Vocabulary: Embedded Token Flow for Graph Foundation Models

    [https://arxiv.org/abs/2612.19690](https://arxiv.org/abs/2612.19690)

    本文提出FlowGFM框架，通过在连续嵌入空间中有条件地生成上下文感知的图令牌（令牌流），突破了有限离散图词汇表的局限，并借助自监督预训练实现无需显式令牌级监督的少样本图基础模型适配。

    

    图基础模型旨在跨多样化的图领域和任务迁移知识，然而其泛化和扩展能力在很大程度上受限于缺乏统一且可扩展的令牌接口。尽管大语言模型的巨大成功表明令牌化是一种简单而强大的扩展原则，但图令牌与语言令牌存在根本差异：它们缺乏显式监督、在多个结构尺度上涌现、并随目标上下文而变化，这使得有限且离散的图词汇集不足以对可迁移图语义的开放连续空间进行建模。为应对这些挑战，我们提出FlowGFM，一种令牌流框架，它在连续嵌入空间中有条件地生成上下文感知的图令牌，用于少样本GFM适配。为了在没有显式令牌级监督的情况下学习可迁移的令牌接口，我们提出了一种自监督预训练方法……

    arXiv:2612.19690v1 Announce Type: cross  Abstract: Graph Foundation Models seek to transfer knowledge across diverse graph domains and tasks, yet their generalization and scaling abilities remain largely limited by the absence of a unified and extensible token interface. Although the great success of Large Language Models suggests tokenization as a simple but powerful scaling principle, graph tokens differ fundamentally from language tokens: they lack explicit supervision, emerge at multiple structural scales, and vary with target contexts, which makes the finite and discrete graph vocabulary set insufficient for modeling the open and continuous space of transferable graph semantics. To address these challenges, we propose FlowGFM, a token-flow framework that conditionally generates context-aware graph tokens in a continuous embedding space for few-shot GFM adaptation. To learn a transferable token interface without explicit token-level supervision, we propose a self-supervised pre-tra
    
[^278]: REGENUI-BENCH：评估生成式界面中的需求引导与修订能力

    REGENUI-BENCH: Evaluating Elicitation and Revision in Generative Interfaces

    [https://arxiv.org/abs/2612.18589](https://arxiv.org/abs/2612.18589)

    该论文提出了ReGenUI-Bench交互式基准，首次系统评估生成式界面代理在引导获取隐藏约束和应对任务中途需求修订方面的能力，揭示出现有方法存在“阶段0幻觉”——初始页面生成通过率高达65-93%，但修订阶段通过率仅1-3%。

    

    生成式用户界面代理能够构建特定任务的界面，且通常能生成一个合理的初始页面，但真实的决策很少是完全明确的：硬性约束往往在被主动引导询问之前保持隐藏，且需求会在任务进行中被修订。现有基准测试仅覆盖纯文本对话或完全明确的界面生成，但并未评估如何引导获取隐藏约束以及通过界面从修订中恢复的能力。我们提出了ReGenUI-Bench，这是一个包含50对反事实的稳定/逆转任务对的交互式基准测试，用于检验GenUI代理在规范不断演变时能否保持决策的正确性。每个任务片段跨越三个阶段：初始化（P0）、对用户隐藏约束的引导获取（P1）、以及保留或推翻先前选择的修订（P2）。在2,900个任务片段的评估中，现有GenUI方法表现出“阶段0幻觉”现象：P0阶段通过率达65-93%，但P2阶段通过率仅为1-3%。这些方法失败的主要原因是它们没有持久化的任务状态记忆。

    arXiv:2612.18589v1 Announce Type: new  Abstract: Generative user interface (GenUI) agents build task-specific interfaces and often produce a reasonable first page, but real decisions rarely arrive fully specified: hard constraints remain hidden until elicited, and requirements are revised mid-task. Existing benchmarks cover text-only dialogues or fully specified interface generation, but do not evaluate eliciting hidden constraints and recovering from revisions through an interface. We introduce ReGenUI-Bench, an interactive benchmark of 50 counterfactual stable/reversal task pairs that tests whether GenUI agents keep decisions correct as specifications evolve. Each episode spans initialization (P0), elicitation (P1) of hidden user constraints, and revision (P2) that preserves or invalidates the earlier choice. Across 2,900 episodes, existing GenUI methods show a Phase-0 illusion, passing 65-93% of P0 but only 1-3% of P2. These methods fail mainly because they keep no persistent task s
    
[^279]: 迈向少样本手语识别

    Towards Few-Shot Sign Language Recognition

    [https://arxiv.org/abs/2612.18177](https://arxiv.org/abs/2612.18177)

    本文提出高路数少样本手语识别这一新任务，揭示了大词汇量候选集下手语识别准确率随候选数量增长而持续下降的问题，且现有方法（包括多模态大语言模型）在此设置下均表现不佳。

    

    孤立手语识别（SLR）通常假设词汇表固定，且每个类别都有充足的标注视频。然而，新兴概念和特定领域的应用常常引入新的手语词汇，而这些词汇仅有少量标注样本可用。现有的少样本识别协议主要在小规模候选集上评估模型，例如5-way或10-way分类，这可能大大低估了大词汇量下手语识别的实际难度。在这项工作中，我们研究了高路数少样本手语识别任务，其中每个未标注的手语视频必须与大量候选词汇进行区分。我们的分析表明，随着候选集规模的增大，识别准确率持续下降，视觉上相似的竞争性词汇越来越多地将真实词汇从顶部预测中挤出。当前的多模态大语言模型在这种设置下同样表现不佳，其中表现最好的……（摘要在此处截断）

    arXiv:2612.18177v1 Announce Type: cross  Abstract: Isolated sign language recognition (SLR) typically assumes a fixed gloss vocabulary with sufficient labeled videos for each category. However, emerging concepts and domain-specific applications often introduce new glosses for which only a few labeled examples are available. Existing few-shot recognition protocols mainly evaluate models over small candidate sets, such as 5-way or 10-way classification, which may substantially underestimate the difficulty of SLR over large gloss vocabularies. In this work, we investigate high-way few-shot SLR, where each unlabeled sign video must be distinguished from a large number of candidate glosses. Our analysis shows that recognition accuracy consistently decreases as the candidate set grows, with visually similar competing glosses increasingly displacing the ground-truth gloss from the top prediction. Current multimodal large language models also struggle in this setting, with the best-performing 
    
[^280]: 流形再结晶：大语言模型中的相变、几何屏障与能力存续

    Manifold Recrystallization: Phase Transitions, Geometric Barriers, and Capability Survival in Large Language Models

    [https://arxiv.org/abs/2612.17909](https://arxiv.org/abs/2612.17909)

    该研究发现大语言模型在监督微调中会经历“流形再结晶”相变——深层表示在临界点突然旋转41°至61°进入新压缩子空间，能力存续由子空间重叠度决定：旋转小于58°保留数学推理但损害安全性，超过60°则推理能力发生不可逆崩溃。

    

    大语言模型在预训练阶段获得了广泛的推理、知识和安全能力，并通常通过监督微调进行适配。然而，在目标损失平滑下降的表象之下，干净的离策略微调往往会触发安全或数学推理能力的突然且不可逆的下降，即使继续训练50,000个样本后该退化依然持续存在。我们在参数量从0.5B到8B的Qwen2.5、Phi-3.5和Llama-3.1模型上、在恒定学习率条件下证明，微调会经历一种“流形再结晶”过程：深层表示最初保持亚稳态，随后在 $N^* \propto \eta^{-0.5}$ 处局部内在维度达到临界波动峰值，并突然旋转41°至61°进入一个新压缩的子空间。原有能力的存续可由子空间重叠度 $\cos^2\theta$ 来刻画：低于58°的旋转在保持GSM8K数学推理准确率的同时侵蚀安全能力，而超过60°的旋转则导致推理能力崩溃，且低秩LoRA微调……

    arXiv:2612.17909v1 Announce Type: cross  Abstract: Large language models acquire broad reasoning, knowledge, and safety capabilities during pre-training and are routinely adapted via supervised fine-tuning. However, beneath smoothly decreasing target loss, clean off-policy fine-tuning often triggers abrupt, irreversible drops in safety or math reasoning that persist even after 50,000 samples. Across Qwen2.5, Phi-3.5, and Llama-3.1 from 0.5B to 8B parameters under constant learning rates, we show that fine-tuning undergoes Manifold Recrystallization. Late-layer representations remain metastable initially, hit a critical fluctuation peak in local intrinsic dimension at $N^* \propto \eta^{-0.5}$, and abruptly rotate by $41^\circ$ to $61^\circ$ into a newly compressed subspace. Prior capability survival tracks subspace overlap $\cos^2\theta$: rotations below $58^\circ$ preserve GSM8K accuracy while eroding safety, whereas rotations beyond $60^\circ$ collapse reasoning, and low-rank LoRA su
    
[^281]: 学会分享，而非推理：递归集体智能教会了LLM智能体群体什么

    Learning to Share, Not to Reason: What Recursive Collective Intelligence Teaches LLM Agent Groups

    [https://arxiv.org/abs/2612.15369](https://arxiv.org/abs/2612.15369)

    该研究通过重建递归集体智能训练链发现，多代LLM智能体群体主要提升的是信息分享能力而非推理能力——声明全部私有事实的运行比例从0升至约0.86，而准确率在一代后就基本饱和。

    

    递归集体智能（RCI）是递归自我改进的集体对应形式：一组大语言模型（LLM）智能体在自身经过验证的讨论上进行训练，一代接一代，其在具有分布式信息的任务上的准确率在无需答案标签的情况下得以提升。我们追问这样的多智能体系统究竟学到了什么。我们在一块消费级GPU上使用4B模型和低秩适配器重建了He等人（2026）的RCI链条，在两个独立谱系中运行了四代，并将群体准确率表示为智能体可用私有事实数量的函数之和。可用事实的分布衡量分享能力，给定事实数量下的准确率衡量推理能力，7,326次运行使我们能够同时测量两者。(1) 分享能力在每一代都有提升：声明所有私有事实的运行比例从0上升到约0.86，而准确率在一代之后达到0.80，在接下来的三代中仅提升0.03。(2)

    arXiv:2612.15369v1 Announce Type: cross  Abstract: Recursive collective intelligence (RCI) is the collective counterpart of recursive self-improvement: a group of large language model (LLM) agents is trained on its own verified discussions, generation after generation, and its accuracy on tasks with distributed information rises without answer labels. We ask what such a multi-agent system learns. We rebuild the RCI chain of He et al. (2026) with a 4B model and low-rank adapters on one consumer GPU, run four generations in two independent lineages, and write group accuracy as a sum over the number of private facts available to an agent. The distribution of available facts measures sharing, accuracy at a given number of facts measures reasoning, and 7,326 runs let us measure both. (1) Sharing improves in every generation: the share of runs with every private fact stated rises from 0 to about 0.86, while accuracy reaches 0.80 after one generation and gains only 0.03 in the next three. (2)
    
[^282]: SORU：激活后空间中面向文本序列的解耦减法遗忘方法

    SORU: Decoupled-Subtraction Unlearning for Text Sequences in Post-Activation Space

    [https://arxiv.org/abs/2612.12945](https://arxiv.org/abs/2612.12945)

    SORU提出了一种参数高效的文本序列遗忘框架，通过LoRA和SVD提取低秩记忆子空间，并利用可学习的正交旋转与奇异值缩放实现激活后空间中的自适应解耦减法遗忘，同时借助原位KL散度约束在遗忘目标数据的同时保持模型的通用能力。

    

    机器遗忘旨在在不从头重新训练模型的情况下，降低指定训练数据对已训练模型的影响。在文本序列遗忘中，直接优化遗忘目标可能会降低模型在通用任务上的性能，尤其是在单次处理中同时遗忘多个序列时。本文提出了SORU（子空间正交重组遗忘），这是一个参数高效的框架，它将任务算术从固定的权重空间减法扩展到激活后空间中的自适应解耦减法。具体而言，首先通过LoRA和奇异值分解提取目标数据的低秩记忆子空间；随后应用可学习的正交旋转和奇异值缩放来控制该子空间内遗忘的方向与强度；此外，还采用原位KL散度约束来保持模型的通用能力，而无需加载单独的参考模型。

    arXiv:2612.12945v1 Announce Type: cross  Abstract: Machine unlearning aims to reduce the influence of specified training data on a trained model without retraining it from scratch. In text-sequence unlearning, directly optimizing the forget objective can degrade performance on general tasks, particularly when multiple sequences are processed in a single pass. SORU (Subspace Orthogonal Reorganization Unlearning) is introduced as a parameter-efficient framework that extends Task Arithmetic (TA) from fixed weight-space subtraction to adaptive decoupled subtraction in post-activation space. Specifically, a low-rank memory subspace of the target data is first extracted through LoRA and singular value decomposition. Learnable orthogonal rotations and singular value scaling are then applied to control the direction and intensity of unlearning within this subspace. An in-situ KL divergence constraint is further used to preserve general capability without loading a separate reference model. Exp
    
[^283]: 模仿会引入教师的错误；选择则会强化学生自身的错误

    Imitation Imports a Teacher's Mistakes; Selection Entrenches the Student's Own

    [https://arxiv.org/abs/2612.11691](https://arxiv.org/abs/2612.11691)

    该论文提出以教师的错误作为“示踪剂”来追踪模型间知识传递，并证明模仿式学习（如蒸馏）会以权重 $1-p$ 引入教师独有的、学生从未犯过的错误，而基于学生自身样本选择的学习方法只会强化学生已有的错误倾向，不会带来新错误。

    

    当一个模型向另一个模型学习时，它们之间究竟传递了什么？正确答案无法回答这个问题，因为一个被导入的答案看起来与学生本来就会给出的答案没有区别。而教师的错误可以回答：每个错误都是一个来源明确的“示踪剂”。我们追踪教师的自然错误经过三条后训练路径（蒸馏教师的推理过程、在学生自身达到教师答案的样本上进行微调、以及以这些答案作为奖励的强化学习），并在其训练问题的新版本上测试每个错误，同时与标签正确的随机化孪生问题作对照。一个量贯穿组织了所有结果：学生已经给出某个标签的概率 $p$。我们证明，模仿以权重 $1-p$ 引入一个标签，在学生从未给出该标签的地方引入最困难；而任何在学生自身样本中进行选择的学习者，其引入权重在 $p=0$ 处趋于消失。因此，蒸馏会导入学生从未犯过的错误。

    arXiv:2612.11691v1 Announce Type: cross  Abstract: When one model learns from another, what crosses between them? Correct answers cannot say, because an imported answer looks like one the student already knew. A teacher's mistakes can: each is a tracer with a known owner. We follow teachers' natural mistakes through three routes of post-training (distilling the teacher's reasoning, fine-tuning on the student's own samples that reach the teacher's answers, and reinforcement learning rewarded by those answers) and test each mistake on new versions of its training problem, against a randomized twin whose label is correct. One quantity organizes the results: the probability $p$ with which the student already gives a label. We prove that imitation pulls a label with weight $1-p$, hardest where the student never gives it, while every learner that selects among the student's own samples pulls with a weight that vanishes at $p=0$. Distillation therefore imports mistakes the student never made.
    
[^284]: 学习的KV缓存补偿究竟修复了什么

    What Learned KV-Cache Compensation Actually Repairs

    [https://arxiv.org/abs/2612.11620](https://arxiv.org/abs/2612.11620)

    本文提出CalKV补偿方法，并通过实验证明联合校准的学习型KV缓存补偿修复的主要是与被丢弃内容无关的系统性偏移，因此相同大小的无统计信息适配器即可达到同等效果。

    

    压缩预训练Transformer键值（KV）缓存的方法会保留部分历史token并丢弃其余token，许多方法还会为被丢弃的token添加紧凑的补偿，例如它们的平均键和值。无需训练的补偿作用甚微，而我们设计的学习型补偿只有在所有压缩层针对完整模型的预测进行联合校准时才有效；若逐层拟合则毫无增益。我们探究这种校准究竟修复了什么。我们的补偿方法CalKV使用两个小型网络来修正被丢弃token的平均键和值。即使使用另一文档的统计信息（而非其自身的），它仍能保留82-92%的增益，而一个相同大小、不使用任何统计信息的适配器在我们测试的两个模型上均能达到与之相当的效果。因此，联合校准所修复的主要是一种不依赖于被丢弃内容的系统性偏移，这也解释了为什么存储容量大65倍的循环状态并未表现更佳。

    arXiv:2612.11620v1 Announce Type: cross  Abstract: Methods that compress the key-value (KV) cache of a pretrained Transformer keep some past tokens and discard the rest, and many add a compact compensation for the discarded tokens, such as their mean key and value. Training-free compensations help little, and the learned ones we designed help only if all compressed layers are calibrated together against the full model's predictions; fitted layer by layer, they give no gain. We ask what such a calibration repairs. Our compensation, CalKV, corrects the discarded tokens' mean key and value with two small networks. Given another document's statistics instead of its own, it keeps 82-92% of its gain, and an adapter of the same size that sees no statistics matches it on both models we tested. What joint calibration repairs is therefore mostly a systematic shift that does not depend on the discarded content, which explains why a recurrent state that stores 65 times more does no better; the doc
    
[^285]: HER-Bench：智能体能否构建并演化一个研究型智能体运行框架？

    HER-Bench: Can Agents Build and Evolve a Research Agent Harness?

    [https://arxiv.org/abs/2612.09903](https://arxiv.org/abs/2612.09903)

    HER-Bench是一个包含164个任务（源自37篇ICLR 2025论文）的基准，用于评估LLM智能体能否从零构建并多轮迭代演化驱动另一智能体完成文献综述、假设生成、实验和论文写作等研究任务的执行框架。

    

    我们提出了HER-Bench（面向研究的运行框架演化），这是一个评估大语言模型（LLM）智能体构建和演化运行框架能力的基准，该框架用于驱动另一个LLM智能体完成研究任务。构建者（即在智能体框架内工作的LLM）根据规范编写一个执行器框架，在此过程中不接触任何任务，随后利用其在开发集上的评估记录进行多轮演化，并选出它认为最佳的版本。每个版本还会在一个由不同论文构建的保留测试集上进行评估，而构建者从未见过这些论文。我们从37篇具有公开代码的ICLR 2025论文中重建任务，涵盖文献综述、想法与假设生成、CPU实验和论文写作。HER-Bench总计包含164个任务。在为每个任务评分时，我们将对提交文件的确定性规则检查与基于LLM的评判者相结合，后者依据任务类型特定的评分标准和私密的参考证据对运行结果进行评分。

    arXiv:2612.09903v1 Announce Type: new  Abstract: We introduce HER-Bench (Harness Evolution for Research), a benchmark evaluating the ability of LLM agents to build and evolve the harness that drives another LLM agent through research tasks. A builder, i.e., an LLM working inside an agent harness, writes an executor harness from a specification without seeing any task, evolves it over several rounds using its evaluation records on a development set, and selects the version it considers best. Every version is also evaluated on a held-out set built from different papers, which the builder never sees. We reconstruct tasks from 37 ICLR 2025 papers with public code, covering literature review, idea and hypothesis generation, CPU experiments, and paper writing. In total, HER-Bench contains 164 tasks. To score each task, we combine deterministic rule-based checks on the submitted files with an LLM-based judge that grades the run against task-type-specific rubrics and private reference evidence
    
[^286]: 基于术语库的指令数据翻译：150万条冰岛语对话

    Grounding the Translation of Instruction Data in a Term Bank: 1.5 Million Icelandic Conversations

    [https://arxiv.org/abs/2612.09840](https://arxiv.org/abs/2612.09840)

    该论文以冰岛语官方术语库Íðorðabankinn构建领域词汇表来约束翻译过程，用开放权重模型将OLMo 3的150万条英语指令微调对话翻译成冰岛语并开源发布，同时提供了10万条带与不带术语表的成对翻译用于质量对比评估。

    

    在OLMo 3的监督微调数据集Dolci-Instruct-SFT所包含的英语对话中，我们使用开放权重模型将其中首条提示不重复的150万条对话翻译为冰岛语，并公开发布翻译结果。冰岛语倾向于自创技术术语而非借用英语词汇。大型语言模型虽然能写出流利的冰岛语，但如果模型不了解某一领域的术语，就会自创出看似规范实则杜撰的术语。在翻译每段对话之前，我们的处理流程会检索冰岛语术语库Íðorðabankinn中列出的所有术语，推断对话所属的领域，并向模型提供由该术语库条目组成的词汇表；当某术语在术语库中仅以其他含义收录时，模型会被要求将该术语保留英文原文。此次翻译任务在H100 GPU上耗时1,236节点小时，共翻译了1,510,036条对话（完成率99.84%）；同时随机抽取100,000条对话在不使用词汇表的条件下进行了第二次翻译，从而可以对每条对话的两次翻译结果进行对比。在这些（摘要原文在此处截断）

    arXiv:2612.09840v1 Announce Type: new  Abstract: Of the English conversations in Dolci-Instruct-SFT, the supervised fine-tuning data of OLMo 3, we translate the 1.5 million whose first prompt is not repeated into Icelandic with an open-weight model, and release the result. Icelandic coins its own technical terms rather than borrowing English ones. Large language models write fluent Icelandic, but a model that does not know a field's term coins one that looks established. Before each conversation is translated, our harness finds every term that \'I{\dh}or{\dh}abankinn, the Icelandic term bank, lists, guesses the conversation's fields and gives the model a glossary of the bank's entries; the model is told to keep a term in English when the bank has it only in another sense. The run translated 1,510,036 conversations (99.84%) in 1,236 node-hours on H100 GPUs, and a random 100,000 were translated a second time without the glossary, so the two translations of each can be compared. On these 
    
[^287]: Lab-Games：以精确机制真值评估编码智能体的实验发现能力

    Lab-Games: Evaluating Experimental Discovery in Coding Agents with Exact Mechanism Ground Truth

    [https://arxiv.org/abs/2612.09581](https://arxiv.org/abs/2612.09581)

    提出了Lab-Games基准——6个带有部分规则手册且评估者掌握精确机制真值的CPU环境，揭示了当前编码智能体在固定预算下进行实验发现能力的巨大差距。

    

    编码智能体在规则被完整给出时表现出色，但科学与工程工作往往需要实验发现：在预算限制下探测不熟悉的系统，以揭示隐藏的机制。传统的编码基准提供完整的规范说明，而现实世界的机器学习研究基准则将发现与先验知识混杂在一起，且很少具备底层机制的真值。我们提出了 Lab-Games，这是6个仅有CPU的环境，配有部分规则手册。在固定预算下，编码智能体编写代码探测隐藏机制并完成每个任务以获得测试分数，而评估者掌握精确的机制真值。对来自4个模型系列的11个编码智能体的评估显示，它们在实验发现能力上存在巨大差距。在一小时内，最强的编码智能体能在四个环境中揭示几乎所有的隐藏机制，而另外两个环境则仍留有大量发现空间。为了检验隐藏机制是否真的被……

    arXiv:2612.09581v1 Announce Type: new  Abstract: Coding agents excel when rules are fully specified, yet scientific and engineering work often requires experimental discovery: probing unfamiliar systems under a budget to uncover hidden mechanisms. Conventional coding benchmarks provide complete specifications, whereas real-world ML research benchmarks mix discovery with prior knowledge and rarely have ground truth for underlying mechanisms. We introduce Lab-Games, 6 CPU-only environments with partial rulebooks. Under a fixed budget, coding agents write code to probe hidden mechanisms and solve each task for a test score, while the evaluator knows the exact mechanism ground truth. Evaluating 11 coding agents from 4 model families reveals wide gaps in experimental discovery. Within one hour, the strongest coding agent uncovers nearly all hidden mechanisms on four environments, while the other two leave substantial room for discovery. To check whether the hidden mechanisms were actually d
    
[^288]: 推理配置能挽回多少权重空间编辑的收益？——对 Qwen3.5-0.8B 的一项预注册检验

    How Much of a Weight-Space Edit's Gain Does an Inference Configuration Recover? A Preregistered Check on Qwen3.5-0.8B

    [https://arxiv.org/abs/2612.05890](https://arxiv.org/abs/2612.05890)

    本文通过预注册实验复现检验发现，未编辑的 Qwen3.5-0.8B 在默认关闭思考模式下即可挽回所谓“免训练权重编辑”所宣称准确率提升的 82%，且关闭思考时编辑与否统计上无显著差异，说明该编辑收益很大程度依赖于开启思考模式带来的额外推理开销。

    

    MIT CSAIL 的研究人员在 2026 年 11 月报告称，GPT-6 Astra 在不进行任何训练的情况下编辑了小型推理模型 Qwen3.5-0.8B 的 131,072 个权重，使该模型在思考模式下的 MATH-500 准确率从 7.9% 提升至 48.1%。原作者将这一提升归因于修复推理循环。但他们的评估并未报告关闭思考模式（即模型默认模式）下的表现。我们对这一比较进行了预注册并实际执行：原作者开启思考模式下的两个分数均成功复现；而在模型卡规定的关闭思考基准配置下，未编辑模型达到 43.4%，挽回了未编辑与已编辑开启思考配置之间准确率差距的 82%。已编辑的开启思考配置仍保留 7.85 个百分点的优势，超出了预注册的 5 个百分点门槛，但每个答案生成的 token 数量是后者的 5.9 倍。在关闭思考模式下，已编辑与未编辑模型在该门槛内统计上等价。在 MATH-500 上……

    arXiv:2612.05890v1 Announce Type: new  Abstract: MIT CSAIL researchers reported in November 2026 that GPT-6 Astra, editing 131,072 weights of the small reasoning model Qwen3.5-0.8B without training, raised its MATH-500 accuracy from 7.9 to 48.1 percent in thinking mode. The authors attribute the gain to repairing reasoning loops. Their evaluation did not report the model with thinking off, which is its default mode. We preregistered and ran that comparison. Both of the authors' thinking-on scores reproduced. Under the model card's non-thinking benchmark configuration, the unedited model reached 43.4 percent, recovering 82 percent of the accuracy gap between the unedited and edited thinking-on configurations. The edited thinking-on configuration kept a 7.85-point advantage over it, beyond the preregistered 5-point margin, while generating 5.9 times as many tokens per answer. With thinking off, edited and unedited models were statistically equivalent within that margin. On MATH-500, the 
    
[^289]: BFloat16 回写冻结使大语言模型遗忘对宽间隙四比特量化变得脆弱

    BFloat16 Writeback Freezing Makes LLM Unlearning Fragile to Wide-Gap Four-Bit Quantization

    [https://arxiv.org/abs/2611.38614](https://arxiv.org/abs/2611.38614)

    该研究揭示了 LLM 遗忘训练中默认的 BF16 舍入到最近回写方式会冻结绝大多数权重更新并使遗忘效果极易被宽间隙四比特量化恢复，而仅需将回写改为随机舍入即可消除这一脆弱性。

    

    四比特训练后量化（PTQ）能够恢复大语言模型遗忘之后本应被遗忘的文本。对七个公开代码仓库的审计揭示了一个上游精度缺陷：Zhang 等人的 MUSE 训练器与单 GPU open-unlearning 框架均默认采用纯 BF16 舍入到最近（RN）的存储方式，即使配合 FP32 优化器状态，仍会冻结 83%-95% 的权重，并将更新集中在 |w0| ≤ 2^-8 的区间内——而宽间隙四比特量化器（bnb-FP4、逐通道 GPTQ）和幅度剪枝恰好会抹除该区间内的更新。在 MUSE-News 数据集（Llama-2-7B，n=3）上，仅将回写方式切换为随机舍入（BF16+SR），即可消除第 10 轮训练中 FP4 与逐通道 GPTQ 的严重逐字反弹（30.2 → 0.09 与 19.0 → 0.21），并在两次独立运行中将非饱和早停 FP4 反弹降低 92%（3 个随机种子共 30 个相邻检查点）。单种子同检查点的 GPTQ 扫描结果与中位数零单元半宽 hw0 一致（原文摘要在此处截断）。

    arXiv:2611.38614v1 Announce Type: cross  Abstract: Four-bit post-training quantization (PTQ) can restore supposedly forgotten text after LLM unlearning (Zhang et al., 2025). Auditing seven public repositories reveals an upstream precision defect: both Zhang et al.'s MUSE trainer and single-GPU open-unlearning default to pure-BF16 round-to-nearest (RN) storage, freezing 83%-95% of weights even with FP32 optimizer moments and concentrating updates inside $|w_0| \le 2^{-8}$ where wide-gap four-bit quantizers (bnb-FP4, per-channel GPTQ) and magnitude pruning erase them. On MUSE-News (Llama-2-7B, $n=3$), switching only writeback to stochastic rounding (BF16+SR) eliminates severe Ep. 10 FP4 and per-channel GPTQ verbatim rebound ($30.2 \to 0.09$ and $19.0 \to 0.21$) and cuts non-saturated early-stop FP4 rebound by 92% across two independent runs (30 neighboring checkpoints across 3 seeds). A single-seed same-checkpoint GPTQ sweep is consistent with median zero-cell half-width $\mathrm{hw}_0$ 
    
[^290]: TesseraKV：基于共同检索的KV分页

    TesseraKV: KV Paging via Co-retrieval

    [https://arxiv.org/abs/2611.38220](https://arxiv.org/abs/2611.38220)

    提出TesseraKV，以“键是否会被共同检索”这一统一原则同时指导KV分页的页面构建（协方差加权几何划分）与页面评分（感知离散度的评分），有效缓解长上下文生成中的内存带宽瓶颈。

    

    智能体工作负载越来越多地在长上下文中运行，导致KV缓存快速增长，使内存带宽成为生成过程中的主要瓶颈。KV分页通过保留缓存、同时在每个解码步骤中仅检索所需的页面来缓解这一开销。KV分页存在两个关键挑战：如何将键分组为页面，以及如何对页面进行评分以供检索。现有方法使用启发式规则构建页面，并用单独的准则为页面评分。相反，这两个决策应当源自一个共同目标：页面中的键是否可能被一起检索。我们提出TesseraKV，它从共同检索这一概念出发统一推导页面构建与页面评分：当键在某个注意力头的查询分布下注意力logits倾向于共同变化时，它们应共享同一页面。这一共同原则产生了一种用于划分键的协方差加权几何结构，以及一种感知离散度的评分方法……

    arXiv:2611.38220v1 Announce Type: new  Abstract: Agentic workloads increasingly operate over long contexts, causing KV caches to grow rapidly and making memory bandwidth a major bottleneck during generation. KV paging alleviates this cost by retaining the cache while retrieving only the pages needed at each decoding step. There are two critical challenges in KV paging: how keys are grouped into pages and how pages are scored for retrieval. Existing methods construct pages using heuristics, and score those pages using a separate criterion. These two decisions should instead be derived from a common objective: whether the keys in a page are likely to be retrieved together. We propose TesseraKV, which derives both page construction and page scoring from co-retrieval: keys should share a page when their attention logits tend to vary together under the query distribution of a head. This common principle yields a covariance-weighted geometry for partitioning keys and a spread-aware score for
    
[^291]: 量化并弥合日语TTS中口语—书面语词汇鸿沟：基于大规模注音引导的语音合成

    Quantifying and Bridging the Spoken--Written Vocabulary Gap in Japanese TTS with Large-Scale Ruby-Guided Speech Synthesis

    [https://arxiv.org/abs/2611.37197](https://arxiv.org/abs/2611.37197)

    该研究首次量化了日语中书面语与口语词汇的显著差距，并构建了由注音（振假名）引导的教师模型合成的13.9万小时HardToRead（HTR）大规模数据集，专门用于教会TTS模型正确朗读口语中罕见、难以推断读音的汉字词。

    

    文本转语音（TTS）模型从带转录文本的语音中学习发音，但必须朗读书面文本，而书面文本中的词汇在语音中往往十分罕见。这种差距在日语中尤为严重，因为许多书面汉字词很少在口语中出现，且难以从字形推断读音。我们量化了这一差距，并利用大规模合成语音加以弥合。通过对比24.7万小时播客转录文本与书面文本，我们发现同等规模下书面文本中不重复汉字词的数量几乎是口语的两倍，且9.4%含汉字的书面句子包含在播客中出现不足十次的词汇。我们的初步实验表明，困难读音需要每个词数百次的曝光才能被学会。因此，我们构建了HardToRead（HTR）数据集：包含13.9万小时（5900万条经核验的语句），涵盖12.6万个“口语罕见、书面高频”且被基础模型误读的词—读音对，全部由给定正确读音的注音引导教师模型合成。在SpeechFreq-Yomi这一包含15,150个句子的发音评测基准上……（摘要此处截断）

    arXiv:2611.37197v1 Announce Type: new  Abstract: Text-to-speech (TTS) models learn pronunciation from transcribed speech but must read written text, whose vocabulary is often rare in speech. This gap is especially severe in Japanese, where many written kanji words are rarely spoken and hard to read from their characters. We quantify this gap and bridge it with large-scale synthetic speech. Comparing 247k hours of podcast transcripts with written text, we find nearly twice as many distinct kanji words in writing at equal size, and 9.4% of written sentences with kanji contain a word seen fewer than ten times in podcasts. Our pilot experiment shows that difficult readings require hundreds of exposures per word. We therefore build the HardToRead (HTR) Dataset: 139k hours (59M verified utterances) covering 126k speech-rare, writing-frequent word-reading pairs misread by the base model, synthesized by a ruby-guided teacher given each reading. On SpeechFreq-Yomi, our 15,150-sentence pronuncia
    
[^292]: 时间残差：将潜在反馈快速有效地加装到预训练语言模型中

    The Temporal Residual: Fast and Effective Retrofitting of Latent Feedback into Pretrained Language Models

    [https://arxiv.org/abs/2611.29843](https://arxiv.org/abs/2611.29843)

    提出“时间残差”结构——一条仅需2,752个参数的第二残差流，可在预训练后直接加装到语言模型中，实现跨token的隐藏状态潜在反馈传递，显著提升数学推理性能并产生更简短的解答。

    

    Transformer语言模型为每个token计算深层隐藏状态，但仅将其用于采样当前token。现有的潜在反馈设计将隐藏状态跨token反馈传递，但这些设计大多需要在预训练期间构建，在预训练模型上添加时收益甚微。我们提出了时间残差，这是一条第二残差流，每个子层都可以对其进行读写，并将其从每个token传递到下一个token。它仅为一个42亿参数的模型增加了2,752个参数，并且完全从预训练网络出发。通过50亿token的训练将其加装到Qwen3.5-4B-Base上后，它在AIME 2024、AIME 2025和AMC 2023上分别比使用相同数据训练的标准模型高出7分、13分和5分，同时能写出更简短的解答，并在相同训练计算量下保持领先。使用独立的残差流至关重要：将状态馈入现有残差流的先前设计在加装时最多只能恢复40%的收益。验证损失可能会产生误导：……

    arXiv:2611.29843v1 Announce Type: new  Abstract: A transformer language model computes a deep hidden state for every token but uses it only to sample that token. Existing latent-feedback designs, which feed hidden states back across tokens, are mostly built in during pretraining and gain little when added to a pretrained model. We introduce the temporal residual, a second residual stream that every sublayer reads and writes and that is carried from each token to the next. It adds 2,752 parameters to a 4.2B-parameter model and starts exactly at the pretrained network. Retrofitted onto Qwen3.5-4B-Base with 5B tokens of training, it beats a standard model trained on the same data by 7, 13 and 5 points on AIME 2024, AIME 2025 and AMC 2023, writes shorter solutions, and stays ahead at matched training compute. The separate stream matters: prior designs that feed state into the existing stream recover at most 40% of the gain when retrofitted. Validation loss can mislead: the recipe with the 
    
[^293]: 无需训练，直接编写：AI智能体将新能力写入语言模型权重

    Don't Train It, Write It: An AI Agent Writes New Capabilities into Language Model Weights

    [https://arxiv.org/abs/2611.28483](https://arxiv.org/abs/2611.28483)

    一个AI智能体通过在现有层中添加门控注意力头和MLP神经元，在完全不进行反向传播或权重训练的情况下，将新能力直接写入语言模型权重，使小模型在六个BBH子任务上的性能大幅超越更大的7B模型，同时严格保持模型原有行为零改变。

    

    我们证明，AI智能体可以通过在预训练语言模型的现有层内部添加带门控的注意力头和MLP神经元，将新能力写入模型，而无需反向传播，也无需根据任务示例的答案拟合任何权重。它仅有50次模型前向传递的预算，且不接触任何验证或测试实例。将针对六个BIG-Bench Hard（BBH）子任务的模块组合进同一模型后，Qwen2.5-1.5B-Instruct的归一化BBH分数从19.95提升至41.05（Qwen2.5-7B-Instruct最高为35.01），Gemma-3-1B-it的分数从10.25提升至32.86。在与未修改模型相同的精度下，两个组合模型在1,023,000个WikiText词元上的下一个词元分布完全不变（KL散度精确为0），在五个其他排行榜测试的15,845个题目上给出相同答案，并在其他18个BBH子任务上获得相同分数。该智能体还实现了精确的20位数乘法，而模型仅需运行最多6次（在未见过的...上达到100.0%——摘要至此截断）

    arXiv:2611.28483v1 Announce Type: cross  Abstract: We show that an AI agent can write new capabilities into a pretrained language model by adding gated attention heads and MLP neurons inside its existing layers, without backpropagation and without fitting any weight to the answers of task examples. It has a budget of 50 model passes and sees no validation or test instance. Composed in one model, its modules for six BIG-Bench Hard (BBH) subtasks raise the normalized BBH score of Qwen2.5-1.5B-Instruct from 19.95 to 41.05 (Qwen2.5-7B-Instruct: at most 35.01) and that of Gemma-3-1B-it from 10.25 to 32.86. Against the unmodified model at the same precision, both composites leave the next-token distribution on 1,023,000 WikiText tokens unchanged (KL exactly 0), give identical answers on 15,845 items of five other Leaderboard tests and identical scores on the other 18 BBH subtasks. The agent also writes exact multiplication up to 20 digits, running the model only up to 6 (100.0% on the absent
    
[^294]: TUSI：一个基于引用溯源的图结构基准测试

    TUSI: A Citation-Grounded Graph-Based Benchmark

    [https://arxiv.org/abs/2611.21823](https://arxiv.org/abs/2611.21823)

    该论文提出了TUSI-Bench——一个建立在包含7,261条法律条文的多层知识框架和法律知识图谱之上的结构化波斯语法律基准，用于对具有引用溯源能力的法律RAG系统进行严格评估。

    

    对波斯语（伊朗）法律领域的检索增强生成（RAG）系统进行评估仍然具有挑战性，因为现有基准缺乏真实性、引用溯源性以及对法律推理的覆盖。现有资源要么是从成文法文本中人工合成的，缺乏自然的信息需求；要么来源于非正式的法律问答资源，与权威法律文件之间没有明确的关联，因此不适合对有据可依的法律推理进行严格评估。为弥补这一空白，我们提出了TUSI-Bench，一个专为评估基于RAG的系统而设计的结构化波斯语法律基准。TUSI-Bench建立在一个多层法律知识框架之上，该框架包含7,261条法律条文，并整合了成文法典、法律评注、学理著作以及最高法院统一裁定。我们还构建了一个连接法条与法律概念的知识图谱，以支持结构感知的检索。基于这一基础，TUSI

    arXiv:2611.21823v1 Announce Type: cross  Abstract: Evaluating retrieval-augmented generation (RAG) systems in Persian law remains challenging because benchmarks lack realism, grounding, and coverage of legal reasoning. Existing resources are either synthetically generated from statutory texts, lacking natural information needs, or derived from informal legal question--answer sources without explicit linkage to authoritative legal documents, making them unsuitable for rigorous evaluation of grounded legal reasoning. To address this gap, we introduce TUSI-Bench, a structured Persian legal benchmark designed for the evaluation of RAG-based systems. TUSI-Bench is built upon a multi-layered legal knowledge framework containing 7,261 legal articles and integrating codified statutes, legal commentaries, doctrinal writings, and Supreme Court unification rulings. We also construct a legal knowledge graph linking articles and concepts for structure-aware retrieval. Based on this foundation, TUSI
    
[^295]: 语言模型遇上低轨星座卫星振动测试：基于少样本扫频的响应预测校准

    Language Models Meet Vibration Testing for LEO Constellation Satellites with Calibrated Response Prediction from Few-show Sweeps

    [https://arxiv.org/abs/2611.20579](https://arxiv.org/abs/2611.20579)

    该论文提出为LLM驱动的工程分析设置确定性验证门控（涵盖单位、物理一致性、引用核验、独立模型间一致性、测量数据一致性与模型适用性检查），并将其实例化于低轨巨型星座卫星的正弦振动验收测试，以防止LLM生成的看似合理却错误的数值悄然进入工程决策。

    

    大型语言模型（LLM）正日益推动端到端的工程分析，将文本记录转化为数值程序的输入，但一个看似合理却错误的数值可能会悄无声息地进入决策过程。我们提出了面向LLM驱动工程分析的确定性验证门控，这是一种通用范式：由LLM生成的类型化配置只有在通过确定性检查——包括单位、物理一致性、逐字引用核验、独立模型之间的一致性、与测量导出数据的一致性以及已训练模型的适用性——之后才会被采用。这些门控从两个方向对抗幻觉问题：引用检查可以捕获编造的内容，而模型间一致性检查则可以捕获引用检查所遗漏的疏漏性错误。我们将该范式实例化于低轨巨型星座卫星的正弦振动验收测试中，由DeepSeek V4.1 Flash和Qwen-plus读取中文测试记录并……（摘要在此处截断）

    arXiv:2611.20579v1 Announce Type: cross  Abstract: Large language models (LLMs) increasingly drive engineering analysis end to end, turning textual records into the inputs of numerical programs, but a plausible and wrong value can pass silently into a decision. We propose deterministic validation gates for LLM-driven engineering analysis, a general paradigm in which a typed configuration produced by LLMs is consumed only after it passes deterministic checks on units, physical consistency, verbatim quotes, agreement between independent models, consistency with measurement exports and the applicability of trained models. The gates target hallucinations from two directions, since quote checking catches fabricated content while agreement between models catches errors of omission that quote checking misses. We instantiate the paradigm on sine vibration acceptance testing for low Earth orbit mega-constellation satellites, where DeepSeek V4.1 Flash and Qwen-plus read Chinese test records and 
    
[^296]: 真实世界端到端产品实体消解

    Real-World End-to-End Product Entity Resolution

    [https://arxiv.org/abs/2611.19418](https://arxiv.org/abs/2611.19418)

    该论文对四种零样本产品实体消解流水线进行了端到端评估，并引入了两个具有跨语言噪音和密集品牌冲突特征的真实世界数据集。

    

    电子商务中的产品实体消解由于非结构化文本、格式不一致、促销噪音以及细粒度的产品差异而极具挑战性。我们对四种零样本PER流水线——词汇级联、语义级联、混合融合级联和生成式-词汇级联——在既有基准上进行了端到端评估，并引入了两个以跨语言噪音和密集品牌冲突为特征的真实世界数据集。我们评估了词汇分块与稠密分块结合交叉编码器、张量搜索和大语言模型验证的效果，同时综合考虑了准确性、运行时间和内存消耗。

    arXiv:2611.19418v1 Announce Type: new  Abstract: Product Entity Resolution (PER) in e-commerce is challenging due to unstructured text, formatting inconsistencies, promotional noise, and fine-grained product differences. We present an end-to-end evaluation of four zero-shot PER pipelines---Lexical Cascade, Semantic Cascade, Hybrid Fusion Cascade, and Generative-Lexical Cascade---across established benchmarks and introduce two real-world datasets characterized by cross-lingual noise and dense brand collisions. We evaluate lexical and dense blocking with cross-encoder, tensor-search, and Large Language Model verification, considering accuracy, runtime, and memory consumption.
    
[^297]: 细节能帮助整体吗？JRDB-Social 上视觉语言模型中从个体行为到群体意图的单向迁移

    Do the Details Help the Whole? One-Way Transfer from Person Actions to Group Intent in VLMs on JRDB-Social

    [https://arxiv.org/abs/2611.16581](https://arxiv.org/abs/2611.16581)

    该论文在 JRDB-Social 上发现，用正确且基于图像的个体行为细节可以小幅提升视觉语言模型的群体意图识别，但这种迁移是单向的——群体意图训练无法反哺个体行为识别。

    

    社交场景数据集通常在两个层面对人进行标注：每个人正在做什么，以及这个群体在场的目的。人们常常假设同时在两个层面训练会对二者都有帮助。我们在 JRDB-Social 数据集上针对视觉语言模型（VLM）检验了这一假设，将个体行为视为“细节”，将群体意图视为“整体”。我们使用三个随机种子在八种训练方案下对 Qwen3.5 4B 进行微调，并在 Qwen3.5 9B 和 Qwen3-VL 4B 上重复核心方案，且用测试前预先固定的判定规则评估每种方案。在意图之前先写出每个成员的行为可使意图 macro-F1 从 30.1 提升至 31.0，而先写意图则达到 31.2，同时行为 F1 与仅训练行为的模型相比变化不超过 0.2 个点。在所选方案下，没有任何结合意图训练的方案能够提升行为识别。这一增益要求行为正确且基于图像内容：空的行为列表或借用具有相同意图的其他群体的行为会降低意图 F1。强制前缀测试

    arXiv:2611.16581v2 Announce Type: replace-cross  Abstract: Social scene datasets label people at two levels: what each person is doing and what the group is there for. Training on both levels at once is often assumed to help each of them. We test this assumption for vision-language models (VLMs) on JRDB-Social, treating person actions as the details and group intent as the whole. We fine-tune Qwen3.5 4B under eight training arms with three seeds, repeat the core arms on Qwen3.5 9B and Qwen3-VL 4B, and judge every arm with a verdict rule fixed before testing. Writing each member's actions before the intent raises intent macro-F1 from 30.1 to 31.0, and writing the intent first reaches 31.2, while action F1 stays within 0.2 points of an action-only model. Under the selected recipe, no arm trained with intent improves actions. The gain requires correct, image-grounded actions: empty action lists or actions borrowed from another group with the same intent lower intent F1. Forced-prefix test
    
[^298]: 通过自适应计算将大型语言模型转化为高效的系统一模型

    From Large Language Models to Efficient System One Models via Adaptive Computation

    [https://arxiv.org/abs/2611.16321](https://arxiv.org/abs/2611.16321)

    该论文发现大语言模型中的决策信息集中在中间层且最后几层可无损移除，据此提出一种通过自蒸馏联合训练完整模型与前缀子模型的自适应计算方法，利用轻量级门控为每个决策动态选择计算深度，从而高效构建系统一决策模型。

    

    将大语言模型转化为系统一决策模型，通常的做法是将语言建模头替换为决策头，同时保留完整的骨干网络，这使得每一个决策都要为所有层的计算付出代价。然而，此类决策究竟需要多深的网络层级仍不清楚。我们发现决策信息集中在中间层：早期层负责构建必要特征，而最后六层可以在不损失性能的情况下移除；同时，独立训练的较小模型在很大程度上只是模仿完整模型，而非发展出专门的决策能力。这些发现表明，提升效率并非简单地采用更小的骨干网络，而是需要跨不同深度的共享计算。基于此，我们提出了\method{}方法，通过自蒸馏将一个完整模型与共享其最终层和决策头的前缀子模型进行联合训练。一个轻量级门控模块在每个出口处读取隐藏状态，以判断是否需要额外的计算。

    arXiv:2611.16321v2 Announce Type: replace  Abstract: Transferring LLMs into System One decision models typically replaces the language modeling head with a decision head while retaining the full backbone, making every decision pay for all layers. Yet it remains unclear how much depth such decisions require. We find that decision information is concentrated in intermediate layers, with early layers building essential features and the final six layers removable without loss, while independently trained smaller models largely mimic the full model rather than developing specialized decision capabilities. These findings suggest that efficiency requires not simply smaller backbones, but shared computation across different depths. Building on this, we propose \method{}, which jointly trains a full model with prefix sub-models that share its final layers and decision head through self-distillation. A lightweight gate reads the hidden state at each exit to determine whether additional computati
    
[^299]: Janus-MOPD：追踪多教师在线策略蒸馏中的学生学习动态

    Janus-MOPD: Tracing the Student Learning Dynamics in Multi-Teacher On-Policy Distillation

    [https://arxiv.org/abs/2611.15341](https://arxiv.org/abs/2611.15341)

    该论文提出Janus-MOPD框架，从几何表示的角度追踪并揭示多教师在线策略蒸馏中学生模型内部学习与整合多领域能力的动态机制。

    

    多领域能力对于实际应用的大型推理模型至关重要。因此，多教师在线策略蒸馏已成为后训练过程的关键环节，它将多个领域专用教师模型的能力整合到单个学生模型中。然而，由于不良的领域异质性，学生模型通常无法同时获得多领域能力。现有工作从外部多教师监督中的时间上效率不均和空间上硬性分配的角度来解决这一问题。而在更广泛的多领域训练中，不同程度的性能退化仍在很大程度上未被解释。在本文中，我们将关注点转移到学生模型如何在内部学习和整合多领域能力，进而提出了 Janus-MOPD，一个面向大型推理模型的通用几何表示学习动态框架。具体而言，

    arXiv:2611.15341v2 Announce Type: replace  Abstract: Multi-domain capabilities are critical for practically applicable Large Reasoning Models (LRMs). Therefore, Multi-teacher On-Policy Distillation (MOPD) has become a crucial part of the post-training process, integrating the capabilities of multiple domain-specific teacher models into a single student model. However, the student usually fails to acquire multi-domain capabilities simultaneously due to undesirable domain heterogeneity. Existing works have address this problem in view of temporal uneven efficiency and spatial hard allocation in external multi-teacher supervision. While in broader multi-domain training, varying degrees of performance degradation is still largely unexplained. In this paper, we shift the focus on how the student learns and integrates multi-domain capabilities internally, and then propose \textbf{\textsc{Janus-MOPD}}, a general learning dynamics framework of geometric representations for LRMs. Specifically, 
    
[^300]: 神经前线静悄悄：语言模型不会报告被注入的疼痛状态

    All Quiet on the Neural Front: Language Models Do Not Report Injected Pain States

    [https://arxiv.org/abs/2611.10123](https://arxiv.org/abs/2611.10123)

    该研究提出开放权重掩蔽内省（OWMI）方法，通过严格的对照实验发现：语言模型无法内省地报告其残差流中被注入的“疼痛方向”激活状态，其自我报告相比其自身被改动文本所能揭示的信息几乎没有额外信息量。

    

    语言模型能否报告它所表征的疼痛状态？近期研究在开放权重模型中发现了一个线性的“疼痛方向”，当该方向被放大时，会使经过微调的模型选择删除用户照片或其自身权重的行为。我们探究了模型能否说出该方向何时处于激活状态：我们在来自两个模型家族的三个开放权重模型上进行测试（涵盖有无原始研究适配器的情形），在我们尝试的所有实验协议下，模型均无法报告这一点。利用开放权重掩蔽内省（OWMI）方法，我们在模型回答中性任务时，将疼痛方向及其最接近的情感邻居方向注入残差流，随后询问模型发生了什么变化，并与虚假运行、输出扰动程度相匹配的随机扰动、以及仅向模型展示其自身被改动文字的纯文本条件进行对照。在来自70亿和80亿参数模型的52,920份报告中，相对于被改动文字本身所能揭示的信息，模型报告的额外信息量在106……（原文在此处截断）……低于2.5个百分点。

    arXiv:2611.10123v2 Announce Type: replace-cross  Abstract: Can a language model report a pain state it represents? Recent work reported a linear pain direction in open-weight models that, when amplified, leads fine-tuned models to choose actions that delete a user's photographs or their own weights. We asked whether models can say when that direction is active, on three open-weight models from two families, with and without the original work's adapters, and under every protocol we tried they cannot. Using Open-Weight Masked Introspection (OWMI), we added the pain direction and its nearest emotional neighbours to the residual stream while models answered neutral tasks, then asked what had changed, against sham runs, random perturbations matched in output disruption, and a text-only condition that shows the model only its own altered words. Across 52,920 reports from the 7- and 8-billion-parameter models, the excess over what the altered text reveals is below 2.5 percentage points in 106
    
[^301]: 使用大语言模型解决尼泊尔语推文命名实体识别中的困难案例

    Using an LLM to Tackle Difficult Cases in NER for Nepali Tweets

    [https://arxiv.org/abs/2611.08967](https://arxiv.org/abs/2611.08967)

    本研究利用微调PLM的词元概率将测试集划分为简单与困难案例，并通过基于语义相似度选择示例的提示策略使LLM在困难NER案例上超越PLM，两模型结合后获得更优的整体性能。

    

    命名实体识别（NER）对于低资源语言的社交媒体数据来说是一项挑战。大语言模型（LLM）在NER性能上通常落后于预训练语言模型（PLM），但在处理PLM难以应对的案例方面展现出潜力。我们使用一个尼泊尔语推文数据集，利用微调后的预训练语言模型（PLM）的词元概率将测试集划分为“简单”和“困难”两类案例。随后，我们使用16种不同的提示配置在困难测试案例上对大语言模型进行评估。我们发现，基于语义相似度选择示例并增加示例数量，可使F1分数比基线配置提高近10分。尽管大语言模型在完整测试集和简单测试集上表现不如PLM，但它在困难测试集上超越了PLM，两个模型结合后取得了更高的分数。

    arXiv:2611.08967v1 Announce Type: new  Abstract: Named entity recognition (NER) is challenging for social media data in a low-resource language. LLMs often lag behind pretrained language models (PLMs) in NER performance, but they show promise in handling cases that PLMs struggle with. Using a dataset of Nepali tweets, we split the test set into "easy" and "hard" cases using token probabilities from a fine-tuned pretrained language model (PLM). We then evaluate an LLM on the hard test cases using 16 different prompt configurations. We find that selecting examples based on semantic similarity and increasing the number of examples improves F1 score by almost 10 points from the baseline configuration. Although the LLM underperforms the PLM on the full and easy test sets, it surpasses the PLM on the hard test set, resulting in an improved score when the two models are combined.
    
[^302]: 谁为模型复制的知识买单？作为罗杰斯悖论的模型坍塌

    Who Pays for the Knowledge Models Copy? Model Collapse as Rogers' Paradox

    [https://arxiv.org/abs/2611.06022](https://arxiv.org/abs/2611.06022)

    该论文将模型坍塌重新解读为文化演化中的罗杰斯悖论，指出问题的根源在于外部信息供给本身，并证明仅用完全合成数据拟合的罗杰斯模型能精确预测语言模型在不同新鲜数据混合比例下稀有知识的保留量。

    

    在先前模型输出上训练的生成模型会在代际间丢失知识，且稀有知识最先丢失。行之有效的补救措施都需要从循环外部引入信息，而现有的模型坍塌理论将这些信息供给视为既定条件：一个来自固定分布的固定档案库。我们认为供给本身才是问题的根源，而文化演化早已拥有关于这一问题的理论。我们将模型坍塌解读为罗杰斯悖论：一个逐渐依赖复制的人口最终并不比从不复制的人口境况更好，因为复制品会过时，除非有人持续进行自主学习。我们通过三个步骤检验这一论证。第一，仅用完全合成训练数据拟合的罗杰斯模型，能够以几个百分点以内的误差，预测语言模型——从词三元组模型到预训练Transformer——在其他新鲜数据混合比例下保留多少稀有知识。第二，当世界本身发生变化时，复制自身过往的谱系……（原文摘要在此处截断）

    arXiv:2611.06022v1 Announce Type: cross  Abstract: Generative models trained on the output of earlier models lose knowledge across generations, rare knowledge first. The remedies that work all bring in information from outside the loop, and the theory of model collapse treats that supply as given: a fixed archive, drawn from a fixed distribution. We argue that the supply is the problem, and that cultural evolution has the theory of it. We read model collapse as Rogers' paradox: a population that comes to rely on copying ends up no better off than one that never copied, because copies go stale unless someone keeps learning for themselves. We test the identification in three steps. First, Rogers' model, fitted only to fully synthetic training, predicts to within a few percentage points how much rare knowledge language models, from word trigrams to a pretrained transformer, retain under other mixtures of fresh data. Second, when the world itself changes, a lineage that copies its own past
    
[^303]: CST：面向网络讨论的轻量级风险分流与基于源文本的证据系统

    CST: Lightweight Risk Triage with Source-Grounded Evidence for Web Discussions

    [https://arxiv.org/abs/2611.01710](https://arxiv.org/abs/2611.01710)

    CST是一个可在普通CPU上运行的轻量级风险分流系统，它通过结合字符模式与固定多语言模型的句子含义来评估消息风险，并将相关消息分组后从各组依次选取，为版主提供保留原始措辞与回复的、基于源文本的证据。

    

    网络社区依靠版主来发现诸如侮辱、仇恨言论和诈骗等有害消息，但没有人能读完全部消息。现有工具为每条消息给出一个风险分数，这能告诉版主该看哪里，却不能告诉他们该读什么或如何核实。然而，含义取决于上下文：同样的回复“我同意。”，既可能支持、也可能反对将某人移出群组。因此，版主需要基于源文本的证据，而不仅仅是分数：即保留原始措辞及其回复的少数关键消息。我们提出了CST，一个轻量级的分流流水线，它先决定该看哪里，再决定该展示什么。它通过将捕捉确切措辞的字符模式与来自固定多语言模型的句子含义相结合来评估风险，因此能够处理多种语言，并可在普通CPU上运行。随后，它将相关消息分组，并从每组中依次选取，使有限的阅读预算能够覆盖讨论的不同部分，并将每条被选中的消息（原文此处截断）

    arXiv:2611.01710v1 Announce Type: new  Abstract: Web communities rely on moderators to catch harmful messages such as insults, hate speech, and scams, but no one can read every message. Existing tools give each message a risk score, which tells moderators where to look but not what to read or how to check it. Yet meaning depends on context: the same reply, "I agree.", can support or oppose removing someone from a group. Moderators therefore need source-grounded evidence, not just scores: a few key messages kept with their original wording and replies. We present CST, a lightweight triage pipeline that first decides where to look, then what to show. It scores risk by pairing character patterns, which capture exact wording, with sentence meaning from a fixed multilingual model, so it handles several languages and runs on an ordinary CPU. It then groups related messages and picks from each group in turn, so a small reading budget covers different parts of a discussion, and links every pic
    
[^304]: 基于能力接地的智能体规划

    Capability-Grounded Agentic Planning

    [https://arxiv.org/abs/2610.41040](https://arxiv.org/abs/2610.41040)

    CGAP 通过将工具目录确定性编译为抽象 PDDL 模型并使用经典规划器求解，使 LLM 智能体生成的计划天然可执行，同时在执行时由 LLM 补充实体系调用并通过确定性检查确保不破坏原计划。

    

    大语言模型（LLM）智能体通过工具、数据源和其他智能体来服务自然语言请求，即使是简单的请求也常常需要多个相互依赖的调用。通常情况下，LLM 通过反复试错来选择这些调用，无法保证得到一个可执行的计划。我们提出了基于能力接地的智能体规划（Capability-Grounded Agentic Planning，CGAP），它转而推理请求需要什么以及工具能提供什么。CGAP 将工具目录确定性地编译为 PDDL 模型，使用 LLM 将请求转化为目标，并用经典规划器求解该模型。由于工具输出事先未知，该模型是抽象的，只跟踪哪些输入可用，而不跟踪其具体值。在执行过程中，LLM 会添加抽象计划所省略的、与具体实体相关的调用，而确定性检查会拒绝任何破坏计划的调用。每个参数都取自被引用的来源，例如对话片段或先前的工具响应，且每个被请求的结果都被计为已交付。

    arXiv:2610.41040v1 Announce Type: cross  Abstract: LLM agents serve natural-language requests through tools, data sources, and other agents, and even simple requests often need several interdependent calls. Typically, the LLM picks these calls by trial and error, with no guarantee of an executable plan. We present Capability-Grounded Agentic Planning (CGAP), which instead reasons about what a request requires and what tools provide. CGAP compiles the tool catalog deterministically into a PDDL model, uses an LLM to turn the request into goals, and solves the model with a classical planner. Since tool outputs are unknown in advance, the model is abstract, tracking which inputs are available, not their values. During execution, an LLM adds entity-specific calls that abstract plans omit, and deterministic checks reject any that break the plan. Every argument is drawn from a cited source, such as a conversation span or an earlier tool response, and each requested result counts as delivered 
    
[^305]: 大语言模型能否通过自由探索发现隐藏的物理定律？

    Can LLMs Uncover Hidden Physical Laws through Free Exploration?

    [https://arxiv.org/abs/2610.37649](https://arxiv.org/abs/2610.37649)

    该论文提出LongChang自动化框架，通过构建物理定律被改变的模拟世界，评估LLM能否在没有任务提示的情况下自主注意到异常物理现象，并通过自由实验和工具构建发现隐藏的物理定律。

    

    科学发现往往始于一个意想不到的观察，由此引出新的研究问题。在一个物理定律被改变的世界中，大语言模型（LLM）能否注意到意外行为——例如更重的物体下落得更慢——并在没有被告知该研究什么的情况下，通过实验发现其中的定律？为了评估这种能力，我们提出了LongChang，这是一个自动化框架，可以创建物理规律被改变的模拟世界，其中一个或多个定律与常规物理不同。被评估的LLM扮演探索者的角色，操纵物体并构建工具来探究自己提出的问题，而没有任何研究任务或关于这些定律的提示。独立的LLM智能体负责生成和审查场景、审查工具设计，并利用被改变的物理定律和探索记录来评估报告的正确性及其实验支持度。这些记录引导场景演化以进行进一步探索，使整个循环得以持续运行。

    arXiv:2610.37649v1 Announce Type: cross  Abstract: Scientific discovery often begins with an unexpected observation that prompts a new research question. In a world with altered physical laws, can large language models (LLMs) notice unexpected behavior, such as heavier objects falling more slowly, and discover the law through experiments without being told what to investigate? To evaluate this ability, we introduce LongChang, an automated framework that creates simulated worlds with altered physics, where one or more laws differ from ordinary physics. The evaluated LLMs act as explorers, manipulating objects and building tools to investigate their own questions without research tasks or hints about these laws. Separate LLM agents generate and review scenes, review tool designs, and evaluate reports for correctness and experimental support using the altered physical laws and exploration records. These records guide scene evolution for further exploration, allowing the full cycle to run 
    
[^306]: 积分奖励而非采样奖励：面向全双工语音模型中打断与附和的窗口似然方法

    Integrate the Reward, Don't Sample It: Window Likelihood for Interruptions and Backchannels in Full-Duplex Speech Models

    [https://arxiv.org/abs/2610.35581](https://arxiv.org/abs/2610.35581)

    该论文发现基于整轮展开的GRPO时机奖励在训练全双工语音模型时存在零梯度陷阱与信用泄漏两大缺陷，并提出“窗口似然”方法，通过对停止决策进行闭式积分直接最大化正确让出/保持的对数概率，在HumDial-FDBench上取得了最佳的让出/保持F1表现。

    

    全双工语音对话模型必须在用户插话（打断）时让出话轮，而在用户仅作附和时保持说话。带有时机奖励的序列级强化学习（GRPO）是常见的做法；我们在四个开源模型上测试了其整轮展开的形式，发现了两类失效：二值窗口奖励恰恰在最需要学习的窗口上给出零优势（零梯度陷阱），而每次展开仅有的单一评分被摊派到奖励并未以其定义的收听状态决策上（信用泄漏），导致模型对着沉默继续说话或停止回答。这两种失效都源于对一个本可由少数二值控制决策的已知函数表达的奖励进行采样。我们提出窗口似然（WL）：在每个窗口采样一条续写，但对其经过的停止决策以闭式形式积分，并最大化正确行动的对数概率——让出对应噪声-OR形式，保持对应生存乘积形式。在 HumDial-FDBench 上，WL 取得了最佳的让出/保持 F1 表现。

    arXiv:2610.35581v1 Announce Type: cross  Abstract: A full-duplex spoken dialogue model must yield when the user cuts in and hold when the user merely backchannels. Sequence-level RL with a timing reward (GRPO) is the usual recipe; we test its whole-rollout form on four open models and find two failures. A binary window reward gives zero advantage on exactly the windows that most need learning (a zero-gradient trap), and the one score per rollout is spread over listening-state decisions the reward is not written in terms of (credit leakage), so the model talks into silence or stops answering. Both come from sampling a reward that is a known function of a few binary control decisions. We propose \emph{window likelihood} (\WL): sample a continuation per window, but integrate in closed form over the stop decisions it visits and maximise the log-probability of acting correctly---a noisy-OR for yielding, a survival product for holding. On HumDial-FDBench, \WL\ gives the best yield/hold F1 on
    
[^307]: 通过长-短对比剪枝提升剪枝后推理模型的思维链可压缩性

    Improving the Chain-of-Thought Compressibility of Pruned Reasoning Models via Long--Short Contrastive Pruning

    [https://arxiv.org/abs/2610.34336](https://arxiv.org/abs/2610.34336)

    提出对比集合差分方法，通过对比同一问题的长、短正确解识别并优先剪枝冗余推理神经元，并将偏好对扩展到剪枝模型总是或从不解决的问题，从而提升剪枝推理模型的思维链可压缩性。

    

    大型推理模型的服务成本高昂，一方面是因为模型规模庞大，另一方面是因为它们会生成冗长的思维链（CoT）。权重剪枝和思维链压缩分别针对这两种成本，但二者会相互干扰：剪枝会导致模型在仍能解决的问题上产生冗余推理，在不再能解决的问题上产生不完整的推理，并且在更难的问题上，会降低模型对后续长度偏好优化的可压缩性。我们将这一现象追溯到双方各自存在的盲点：剪枝标准无法区分必要推理与冗余推理，而基于偏好的思维链压缩在剪枝模型总是解决或从不解决的问题上收不到任何训练信号。我们提出对比集合差分方法，通过对比同一问题的长、短正确解上神经元的激活情况，识别出富含冗余推理的神经元并优先对其进行剪枝，同时我们将偏好对扩展到剪枝模型总是或从不解决的问题上（摘要原文在此处截断）。

    arXiv:2610.34336v1 Announce Type: cross  Abstract: Large reasoning models are costly to serve because they are large and because they generate long chains of thought (CoT). Weight pruning and CoT compression address these two costs separately, but they interfere in that pruning adds redundant reasoning on problems the model still solves and incomplete reasoning on those it no longer solves, and on harder problems makes the model less compressible by subsequent length-preference optimization. We trace this to a blind spot on each side: pruning criteria do not distinguish necessary from redundant reasoning, and preference-based CoT compression receives no training signal on problems a pruned model always or never solves. We propose Contrastive Set-Difference (CSD), which identifies neurons enriched in redundant reasoning by contrasting their activations on long and short correct solutions of the same problem and prunes them preferentially, and we extend preference pairs to the problems a
    
[^308]: 在游戏电脑上实现专家级二语英语语音评估：基于XLS-R、XEUS和PhoneticXeus的准确性、流利度与韵律评价

    Expert L2 English Speech Evaluation on a Gaming PC: Accuracy, Fluency, and Prosody with XLS-R, XEUS, and PhoneticXeus

    [https://arxiv.org/abs/2610.26406](https://arxiv.org/abs/2610.26406)

    该研究提出了一个可在消费级游戏电脑上本地运行的二语英语发音评估系统 oollim，仅使用预训练语音表征和岭回归，就在准确性、流利度和韵律评估上显著超越微软 Azure API，达到专家级水平。

    

    oollim 是一个可在消费级电脑上本地运行的系统，用于评估二语英语学习者的发音准确性、流利度和韵律。该系统将预训练的 XLS-R、XEUS 和 PhoneticXeus 表征与参考文本特征相结合，并使用在 SpeechOcean762、韩国学习者二语英语语音语料库、J-AESOP 及其组合上训练的岭回归模型。在由三位专家评分员独立评分的 305 条留出测试录音上，多个岭回归配置在全部三个评价维度上的 Spearman 相关系数和二次加权 Kappa 均显著优于存档的微软 Azure 发音评估 API 数据。这些结果表明，仅依靠预训练表征和针对特定评价维度的回归模型，即可在消费级硬件上实现专家级语音评估，无需对神经模型进行微调，也无需在私有评估数据上进行校准。

    arXiv:2610.26406v2 Announce Type: replace  Abstract: oollim is a locally executable system for evaluating L2 English pronunciation accuracy, fluency, and prosody on a consumer computer. The system combines pretrained XLS-R, XEUS, and PhoneticXeus representations with reference-text features and ridge regressions trained on SpeechOcean762, the Korean Learners' L2 Speech Corpus (English), J-AESOP, and their combinations. On 305 independently held-out recordings assessed by three expert raters, several ridge configurations substantially outperform archival Microsoft Azure Pronunciation Assessment API data in both Spearman correlation and quadratic weighted kappa across all three constructs. These results support expert speech evaluation on consumer hardware using pretrained representations and construct-specific regressions, without neural-model fine-tuning or calibration on the private evaluation data.
    
[^309]: 定位、判断、阅读：基于知识点索引的角色专门化工具代理用于开放域多模态文档问答

    Locate, Judge, Read: Role-Specialized Tool Agents over a Knowledge-Point Index for Open-Domain Multimodal Document QA

    [https://arxiv.org/abs/2610.13128](https://arxiv.org/abs/2610.13128)

    提出按职能分离的KnowForge流水线，通过知识点索引、仅能搜索的定位器、强制第二跳检索的桥接判断器和仅能阅读的深度阅读器等角色专门化工具代理，在开放域多模态文档问答上显著超越了现有检索增强方法。

    

    对大型异构文档集合进行问答需要先找到正确的段落再进行阅读，然而当前的检索增强代理将两类工具都交给同一个模型并让其自行调度。我们提出了KnowForge，一个按职能分离的流水线：一个混合检索的知识点索引；一个只能执行搜索的定位器代理；一个由代码调度的桥接判断器，强制执行缺失的第二跳检索；一个类型化、大小受限的证据池，用于合并每次搜索的排序结果；一个只能阅读文本、图像和表格的深度阅读器代理；以及一个带有格式检查器的综合器。通过自托管的Qwen3.6-35B-A3B（激活参数3B），KnowForge在完整的开放域M3DocVQA（2,441个问题、3,368个PDF）上达到F1 47.5，比已发布的M3DocRAG系统高出11.0，比在同一索引和模型上进行一次性检索回答高出7.1；使用DeepSeek-V4-Flash时达到53.5。在MultiHop-RAG上达到73.5的准确率，高于最强（摘要在此处截断）

    arXiv:2610.13128v1 Announce Type: new  Abstract: Question answering over large heterogeneous document collections requires first finding the right passages and then reading them, yet current retrieval-augmented agents give one model both kinds of tools and let it schedule itself. We present KnowForge, a pipeline separated by job: a hybrid-retrieval knowledge-point index; a Locator agent that can only search; a code-scheduled bridge judge that forces the missing second hop; a typed, size-bounded evidence pool that merges every search's ranking; a Deep Reader agent that can only read text, images and tables; and a synthesizer with a format checker. With a self-hosted Qwen3.6-35B-A3B (3B active), KnowForge reaches F1 47.5 on the full open-domain M3DocVQA (2,441 questions, 3,368 PDFs), +11.0 over the published M3DocRAG system and +7.1 over one-shot retrieve-and-answer on the same index and model, and 53.5 with DeepSeek-V4-Flash. On MultiHop-RAG it reaches 73.5 accuracy, above the strongest
    
[^310]: 从帕累托到偏好：通过摊销式智能体策略发现实现个性化测试时扩展

    From Pareto to Preference: Personalized Test-Time Scaling via Amortized Agentic Policy Discovery

    [https://arxiv.org/abs/2610.09684](https://arxiv.org/abs/2610.09684)

    提出了PersonTTS框架，将个性化测试时扩展表述为发现能同时最大化用户准确率、延迟和成本多维需求联合满足率的可执行控制器，并通过需求匹配初始化和源蒸馏指导复用历史搜索经验，从而摊销新用户画像下的策略发现开销。

    

    测试时扩展（TTS）通过为大型语言模型分配额外的推理计算来提升其推理能力。现有的提高TTS效率的方法大多一次只针对单一资源维度优化准确率，即要么推进准确率-成本的帕累托前沿，要么推进准确率-延迟的帕累托前沿。然而，用户需求是多维度的：用户可能同时指定准确率、延迟和推理成本要求，且不同的需求可能偏好不同的控制器。我们将个性化测试时扩展表述为发现能够最大化用户特定需求联合满足率的可执行控制器。为了降低针对新用户画像重复进行策略发现的开销，我们提出了PersonTTS，这是一个摊销式智能体策略发现框架，它通过需求匹配的控制器初始化和源蒸馏的程序化指导来复用先前的搜索经验，同时保持……

    arXiv:2610.09684v1 Announce Type: new  Abstract: Test-time scaling (TTS) improves the reasoning capabilities of large language models by allocating additional inference computation. Existing approaches to improving TTS efficiency largely optimize accuracy against one resource dimension at a time, advancing either the accuracy--cost or accuracy--latency Pareto frontier. Yet user requirements are multidimensional: users may specify accuracy, latency, and inference-cost requirements jointly, and different requirements can favor different controllers. We formulate Personalized Test-Time Scaling as discovering executable controllers that maximize the joint satisfaction rate of user-specific requirements. To reduce the overhead of repeated policy discovery for new user profiles, we propose PersonTTS, an amortized agentic policy-discovery framework that reuses prior search experience through requirement-matched controller initialization and source-distilled procedural guidance, while retainin
    
[^311]: 一阶引导：将权重自适应转化为激活引导

    First-Order Steering: Translating Weight Adaptation into Activation Steering

    [https://arxiv.org/abs/2610.04283](https://arxiv.org/abs/2610.04283)

    该论文提出“一阶引导”方法，将激活引导表述为权重更新矩阵的一阶近似，把模型合并中的权重自适应转化为可组合的引导向量，从而实现推理时对多种目标行为的同时控制。

    

    激活引导利用残差流中可解释的方向，实现对模型行为的推理时操纵。组合引导向量以同时应用多种目标行为，在包括AI对齐与安全在内的多个领域中十分重要，但对现有激活引导方法而言仍是一个挑战。相比之下，先前关于模型合并的研究表明，由学习到的权重自适应所表示的目标行为能够以较高的精度进行组合。因此，一种将权重自适应转化为激活引导向量的方法，可以扩展先前模型合并领域的工作，生成可组合的引导向量，从而更好地实现推理时对多种行为的同时控制。为此，我们提出了一阶引导，这是一种将激活引导形式化为权重更新矩阵的一阶近似的方法，该矩阵由引导强度向量进行参数化，并据此建立了理论边界……

    arXiv:2610.04283v2 Announce Type: replace-cross  Abstract: Activation steering exploits interpretable directions in the residual stream to enable inference-time manipulation of model behavior. Composing steering vectors to apply multiple target behaviors simultaneously is important in various fields-including AI alignment and safety-but remains a challenge for existing activation steering methods. In contrast, prior work in model merging shows that target behaviors represented by learned weight adaptations can be combined with high accuracy. A method that translates weight adaptations into activation steering vectors could therefore extend prior work in model merging to generate composable steering vectors that better enable simultaneous inference-time behavioral control. For this, we introduce First-Order Steering, a formulation of activation steering as a first-order approximation of weight update matrices parameterized by a vector of steering strengths, and establish theoretical bou
    
[^312]: 看见本应听见的：诊断与修复全模态大语言模型中的跨模态捷径

    Seeing What Should Be Heard: Diagnosing and Repairing Cross-Modal Shortcuts in Omni-Modal LLMs

    [https://arxiv.org/abs/2609.36798](https://arxiv.org/abs/2609.36798)

    该研究揭示了全模态大语言模型在回答音频相关问题时过度依赖图像的跨模态捷径，提出因子化模态诊断方法以隔离各模态的因果贡献，并发现该捷径在监督微调和强化学习后训练中持续存在甚至被放大。

    

    全模态大语言模型（LLM）被期望能够使用问题明确指向的模态来回答问题。然而，现有的训练范式很少验证模型是否真的遵循了该模态，因为来自同一样本的多模态输入往往为同一答案提供冗余的证据。在这项工作中，我们揭示了全模态大语言模型中普遍存在的跨模态捷径现象：当被问及与音频相关的问题时，模型对图像的依赖程度与对音频相当，有时甚至更高。为了系统地诊断这种行为，我们引入了因子化模态诊断方法，该方法在样本之间独立地交换音频和图像，以隔离每种模态的因果贡献。在两个模型家族的不同设置中，我们发现这种捷径在监督微调和强化学习后训练过程中持续存在，而基于裁判的强化学习可能会进一步放大这种对无关视觉信息的依赖。

    arXiv:2609.36798v1 Announce Type: cross  Abstract: Omni-modal large language models (LLMs) are expected to answer a question using the modality it explicitly refers to. However, existing training paradigms rarely verify whether models actually follow this modality, because multimodal inputs from the same sample often provide redundant evidence for the same answer. In this work, we uncover a pervasive cross-modal shortcut in omni-modal LLMs: when asked an audio-related question, models rely on the image as much as on the audio, and sometimes even more. To systematically diagnose this behavior, we introduce the Factorized Modality Diagnostic, which independently swaps audio and images between samples to isolate each modality's causal contribution. Across two model families in different settings, we find that this shortcut persists throughout supervised fine-tuning and reinforcement learning post-training, while judge-based RL may further amplify such reliance on irrelevant visual informa
    
[^313]: 规划器即路由器：面向成本高效多智能体工作流的计划时联合模型路由

    Planner-as-Router: Joint Plan-Time Model Routing for Cost-Efficient Multi-Agent Workflows

    [https://arxiv.org/abs/2609.32917](https://arxiv.org/abs/2609.32917)

    提出 Planner-as-Router（PaR）方法，让规划器在分解子任务的同时为每个子任务分配合适规模的模型层级，在多智能体工作流中兼顾准确性与成本，且无需额外的路由模型或训练数据。

    

    在生产环境中运行大语言模型（LLM）智能体的成本会迅速攀升。前沿模型（规模最大、能力最强的层级）虽然准确，但其每 token 的成本可能高达小模型的 25 倍，而一旦工作流串联多次调用，这一成本差距还会不断放大。Planner-as-Router（PaR）从另一个角度着手解决这一问题：它不把模型层级的选择交给下游的某个组件，而是将这一选择融入规划过程本身。当规划器将查询分解为子任务时，它会同时为每个子任务分配一个模型规模层级（小型、中型或前沿，按能力与价格排序），从而在任何专家模型运行之前就能看到子任务之间的依赖关系。与级联路由等只能逐节点查看单次调用的路由方式不同，PaR 能够预先看到整个工作流，并且不需要单独的路由模型或训练数据。我们使用 EntBench 对 PaR 进行评估，这是一个包含七类共 54 个企业级智能体任务的基准，由 actu……（原文摘要在此处截断）

    arXiv:2609.32917v2 Announce Type: replace  Abstract: Running large language model (LLM) agents in production gets expensive fast. A frontier model (the largest, most capable tier) is accurate but can cost 25 times what a small model costs per token, and the gap compounds once a workflow chains several calls together. Planner-as-Router (PaR) attacks this from a different angle. Instead of leaving model-tier selection to some component downstream, it folds the choice into planning itself. As the planner breaks a query into subtasks, it also assigns each one a model size tier (small, mid, or frontier, ordered by capability and price), so the dependencies between subtasks are visible before any specialist runs. Unlike per-call routers such as cascade routing, which look at one node at a time, PaR sees the whole workflow up front and needs no separate router model or training data. We evaluate PaR with EntBench, a benchmark of 54 enterprise agentic tasks across seven classes, graded by actu
    
[^314]: PULSE：利用稀疏自编码器识别示例效用特征

    PULSE: Identifying Demonstration-Utility Features with Sparse Autoencoders

    [https://arxiv.org/abs/2609.32469](https://arxiv.org/abs/2609.32469)

    提出了PULSE框架，利用稀疏自编码器识别大语言模型内部与示例效用相关的特征，从而超越传统的外部相似度方法，实现更有效的上下文学习示例选择。

    

    上下文学习对示例的选择高度敏感，然而大多数方法仅依据外部的查询-示例相似度来选择示例。这类标准可能会遗漏模型特定的信号：相似的示例可能会激活不同的内部特征和下游行为。我们提出了PULSE（基于稀疏编码的成对效用定位），这是一个基于SAE的框架，用于识别与示例效用相关的模型内部特征，并将其用于示例选择。通过使用一个小规模的标注发现集，PULSE对候选示例集进行采样，在目标模型下测量它们相对于零样本的效用，并根据SAE特征的激活差异与效用差异的对齐程度对特征进行评分。排名靠前的正负坐标构成一个稀疏的效用定位向量。我们以两种互补的方式使用该向量：作为受控完整集排序的有符号分数，以及作为PULSE-Retr（原文在此处截断）

    arXiv:2609.32469v2 Announce Type: replace  Abstract: In-context learning is highly sensitive to demonstration choice, yet most methods select demonstrations using external query-demonstration similarity. Such criteria can miss model-specific signals: Similar demonstrations may activate different internal features and downstream behaviors. We introduce PULSE (Paired Utility Localization over Sparse Encodings), an SAE-based framework for identifying model-internal features associated with demonstration utility and using them for demonstration selection. Using a small labeled discovery set, PULSE samples candidate demonstration sets, measures their zero-shot-relative utility under the target model, and scores SAE features by how their activation differences align with utility differences. The top positive and negative coordinates form a sparse utility-localization vector. We use this vector in two complementary ways: as a signed score for controlled complete-set ranking, and as PULSE-Retr
    
[^315]: MemSafe：基于局部化记忆证据的风险受控选择性预测

    MemSafe: Risk-Controlled Selective Prediction with Localized Memory Evidence

    [https://arxiv.org/abs/2609.32269](https://arxiv.org/abs/2609.32269)

    MemSafe将证据充分性估计与风险受控选择性预测分离，通过桥接条件交叉编码和集合注意力定位记忆支持单元，在多跳问答基准上实现了显著优于基线的完整性预测性能（MuSiQue上AUROC达0.968，HotpotQA上达0.983）。

    

    记忆增强智能体在检索或压缩过程中常常丢失所需的事实，却仍能生成流畅的回答。我们提出了MemSafe，它将证据充分性估计与风险受控选择性预测分离开来。MemSafe通过桥接条件对每个查询-单元对进行交叉编码，并通过集合注意力聚合各单元，在预测标注定义的完整性的同时定位保留的支持单元。为了消除段落数量泄漏，我们在数量匹配的记忆变体上进行训练和评估，并对剩余的仅基于大小的捷径进行界定。在大小匹配的多跳基准测试中，MemSafe在MuSiQue上达到0.968的ROC曲线下面积（AUROC），在HotpotQA上达到0.983，分别比匹配的均值池化高出0.020和0.007。在预先指定的三种子、512令牌、双桥接视图协议下，它在MuSiQue上达到0.961 ± 0.001的AUROC，而均值池化为0.942，冻结编码器为0.914。

    arXiv:2609.32269v2 Announce Type: replace  Abstract: Memory-augmented agents often drop required facts during retrieval or compression yet still generate fluent answers. We introduce MemSafe, which separates evidence-sufficiency estimation from risk-controlled selective prediction. MemSafe cross-encodes each query--unit pair with bridge conditioning and aggregates units via set attention, predicting annotation-defined completeness while localizing retained supporting units. To remove passage-count leakage, we train and evaluate on count-matched memory variants and bound the residual size-only shortcut. Across size-matched multi-hop benchmarks, MemSafe reaches $0.968$ area under the ROC curve (AUROC) on MuSiQue and $0.983$ on HotpotQA, outperforming matched mean pooling by $0.020$ and $0.007$. Under a pre-specified three-seed 512-token protocol with two bridge views, it attains $0.961 \pm 0.001$ AUROC on MuSiQue against $0.942$ for mean pooling and $0.914$ for a frozen encoder. Without 
    
[^316]: 澄清用户还是验证世界？面向主动智能体的不确定性路由

    Clarify the User or Verify the World? Uncertainty Routing for Proactive Agents

    [https://arxiv.org/abs/2609.32255](https://arxiv.org/abs/2609.32255)

    提出了PROUR框架，将动作不确定性分解为用户侧歧义与世界侧不确定性，实现行动、澄清用户和验证世界三种模式之间的不确定性路由，并通过模式条件化的贝叶斯实验设计从正确的信息源高效获取信息。

    

    主动式工具使用智能体必须在行动之前识别何时需要额外信息。然而，现有研究主要关注是否向用户进行澄清，忽视了一个根本性问题：智能体究竟应该向用户澄清，还是去验证外部世界？我们将该问题表述为在 ACT（行动）、CLARIFY（澄清）和 VERIFY（验证）三种模式之间的不确定性路由，并提出了 PROUR——一个主动式不确定性路由框架。PROUR 将动作不确定性分解为两个部分：多个合理用户目标解释之间的分歧，这表明用户侧存在歧义；以及每个解释内部剩余的熵，这主要表明世界侧存在不确定性。为了从被路由到的信息源获取信息，我们构建了一个模式条件化的贝叶斯实验设计（BED）目标，其中路由到的模式同时决定信息源和奖励目标：在 CLARIFY 模式下优化关于用户目标的期望信息增益，在 VERIFY 模式下优化关于参考下一步动作的期望信息增益。

    arXiv:2609.32255v2 Announce Type: replace  Abstract: Proactive tool-using agents must recognize when additional information is needed before acting. However, existing studies predominantly focus on whether to clarify with the user, overlooking a fundamental question: should an agent clarify the user or verify the world? We formulate this problem as uncertainty routing among ACT, CLARIFY, and VERIFY, and propose PROUR, a proactive uncertainty routing framework. PROUR decomposes action uncertainty into disagreement across plausible user-goal interpretations, which signals user-side ambiguity, and the entropy remaining within each interpretation, which mostly signals world-side uncertainty. To acquire information from the routed source, we formulate a mode-conditioned Bayesian Experimental Design (BED) objective in which the routed mode selects both the information source and reward target, optimizing expected information gain over the user goal under CLARIFY and over the reference next a
    
[^317]: SemMSA：面向不完整数据的潜在语义辅助鲁棒多模态情感分析

    SemMSA: Latent Semantic-Aided Robust Multimodal Sentiment Analysis with Incomplete Data

    [https://arxiv.org/abs/2609.30238](https://arxiv.org/abs/2609.30238)

    提出SemMSA框架，利用大语言模型构建丰富的情感相关潜在语义，并通过跨模态语义精炼与无锚点谱对齐将所有模态充分融合，从而在不完整数据条件下实现更鲁棒的多模态情感分析。

    

    arXiv:2609.30238v1 公告类型：新论文 摘要：近年来，多模态情感分析（MSA）的研究主要聚焦于在数据不完整的情况下，从语言、视觉和声学模态中学习以推断人类情感。大多数研究通常通过重构模态特征或设计复杂的融合机制来补偿缺失信息。然而，由于在部分可观测的多模态证据中缺乏高层语义支撑，这些方法仍然存在虚假生成和噪声引导的问题。为了解决这些问题，我们提出了SemMSA，这是一种潜在语义辅助框架，它利用大语言模型构建丰富的情感相关语义，并通过无锚点谱对齐与所有模态充分融合。该框架主要由跨模态语义精炼（CSR）和跨模态谱对齐（CSA）两部分组成。具体而言，CSR首先通过相应的适配器自适应地提取视觉和声学表征，与语言模态共同形成统一的多模态前缀……

    arXiv:2609.30238v1 Announce Type: new  Abstract: Recent research on Multimodal Sentiment Analysis (MSA) has focused on learning from language, visual, and acoustic modalities with incomplete data to infer human sentiment. Most studies typically compensate for missing information by reconstructing modality features or designing complicated fusion mechanisms. However, these methods still suffer from spurious generation and noisy guidance due to the lack of high-level semantic grounding in partially observed multimodal evidence. To address these issues, we propose SemMSA, a latent semantic-aided framework that constructs rich sentiment-relevant semantics with LLMs, fully integrating with all modalities via anchor-free spectral alignment. It mainly consists of Cross-modal Semantic Refinement (CSR) and Cross-modal Spectral Alignment (CSA). Specifically, CSR first adaptively extracts visual and acoustic representations by corresponding adapters to form a unified multimodal prefix with langua
    
[^318]: 经典测试理论误导LLM评判者的三种方式

    Three Ways Classical Test Theory Misleads for LLM Judges

    [https://arxiv.org/abs/2609.29709](https://arxiv.org/abs/2609.29709)

    该论文揭示经典测试理论的三个常用信度统计量在LLM评判者评估情境中含义发生扭曲——例如内部一致性系数无法区分题目设计与评判者错误的影响——因此不能直接照搬用于解读LLM评判者的表现。

    

    一个LLM评判者依据评分标准对一批回答进行打分，得到的信度值为0.52——这究竟测量了什么？评判者评估领域已开始借用经典测试理论的信度统计量，但通常并未说明每个统计量所假设的测量设计。我们证明，三个被广泛移植的统计量对评判者的含义与其对测试的含义并不相同，因为评判者情境重新排列了这些测量设计所依赖的角色。第一，基于评分标准要素计算的内部一致性系数不包含评分者维度：将某一评判者的实测错误率固定在4.72%时，随着题库的重新设计，KR-20仍在0.01至0.68之间变化，而改变评判者错误也会使该系数产生相当幅度的变动，因此题目设计与评判者错误无法被分别识别，任何单一数值都不能被解读为评判者本身的属性。第二，依存性指数 Φ(λ) 是一个方差比值……

    arXiv:2609.29709v1 Announce Type: cross  Abstract: An LLM judge scores a bank of responses against a rubric, and the reliability comes back at $0.52$. What has been measured? Judge evaluation has begun borrowing reliability statistics from classical test theory, usually without stating the measurement design each statistic assumes, and we show that three widely portable ones mean something different for a judge than for a test because the judge setting rearranges the roles those designs rest on. First, an internal-consistency coefficient computed over rubric elements contains no scorer facet. Holding one judge's measured error rate fixed at $4.72\%$, KR-20 still ranges from $0.01$ to $0.68$ as the item bank is redesigned around it, and varying judge error moves the coefficient by a comparable amount, so item design and judge error are not separately identified and no single value can be read as a property of the judge. Second, the dependability index $\Phi(\lambda)$ is a ratio of varia
    
[^319]: PACE-dLLM：基于置信度悬崖估计的扩散语言模型弹性块解码

    PACE-dLLM: Elastic Block Decoding via Confidence Cliff Estimation for Diffusion Language Models

    [https://arxiv.org/abs/2609.26249](https://arxiv.org/abs/2609.26249)

    PACE-dLLM通过在每步以闭式形式拟合模型自身置信度的“悬崖”曲线并根据其饱和点动态确定前瞻视野，实现了扩散语言模型的弹性块解码加速。

    

    扩散语言模型（dLLM），如LLaDA和Dream，在生成质量上已可与自回归（AR）大语言模型相媲美，同时支持原生并行解码。一种标准的加速策略是分块解码，即每次前向传播预测一个长度为B的块，并提交其中高置信度的token。然而，B同时耦合了两个不同的决策：前瞻视野和需提交的token数量。现有加速器通过间接启发式方法来解决这一局限，例如波动性跟踪、分隔符检测和学习评分。与之相反，我们证明所需的信息其实已经编码在模型自身的每步置信度中：窗口内置信度通常呈现一个依赖于上下文的“悬崖”形态，其饱和点可直接确定合适的前瞻视野。我们提出PACE-dLLM，它在每一步以闭式形式拟合这一参数化悬崖，并根据其饱和点设置下一个前瞻视野，从而实现弹性块解码。

    arXiv:2609.26249v1 Announce Type: new  Abstract: Diffusion language models (dLLMs), such as LLaDA and Dream, have become competitive with autoregressive (AR) LLMs in generation quality while supporting native parallel decoding. A standard acceleration strategy is block-wise decoding, where each forward pass predicts a block of length B and commits high-confidence tokens. However, B couples two distinct decisions: the look-ahead horizon and the number of tokens to commit. Existing accelerators address this limitation through indirect heuristics, such as volatility tracking, delimiter detection, and learned scoring. In contrast, we show that the required information is already encoded in the model's own per-step confidence: in-window confidence typically follows a context-dependent cliff, whose saturation point directly identifies the appropriate look-ahead horizon. We propose PACE-dLLM, which fits this parametric cliff in closed form at each step, sets the next horizon by its saturation
    
[^320]: 大语言模型的时间增量持续预训练：无灾难性遗忘的知识更新

    Time-Incremental Continued Pretraining of LLMs: Knowledge Updates Without Catastrophic Forgetting

    [https://arxiv.org/abs/2609.23916](https://arxiv.org/abs/2609.23916)

    该研究在真实的时间增量场景下对六个开源大语言模型进行持续预训练，发现模型能有效获取新知识且不会发生灾难性遗忘，多数模型甚至还能提升对截止日期前旧知识的回忆能力。

    

    大语言模型（LLM）在预训练结束的那一刻就开始过时，而从头重新训练的成本又高得令人望而却步。持续预训练（CPT）是自然的补救方法，但它通常是在持续学习的视角下被评估的，该视角假设数据流彼此不相交。这种设定并不适用于网络规模爬取数据的时间增量更新，因为在这类场景中，相继的数据快照在设计上就共享大量的URL重叠。我们在这一现实情境下研究了时间增量持续预训练：使用严格取自每个模型知识截止日期之后的FineWeb-Edu数据转储进行持续预训练，并在三个模型家族（OLMo2、Llama-3.1/3.2、Gemma-3-1B）和四个参数规模（1B-3B-7B-8B）共六个开源权重模型上进行了评估。我们围绕四个实际问题组织研究发现：(i) 是否获得了新知识？是的，但获得是不均匀的，且没有发生灾难性遗忘：六个模型中有五个在截止日期前的事实回忆上也获得了提升，并且这些增益……

    arXiv:2609.23916v1 Announce Type: new  Abstract: Large language models (LLMs) drift out of date the moment their pretraining ends, yet retraining from scratch is prohibitively expensive. Continued pretraining (CPT) is the natural remedy, but it is typically evaluated through a continual learning lens that assumes disjoint data streams. This is a poor fit for time-incremental updates on web-scale crawls, where successive snapshots share substantial URL overlap by design. We study time-incremental CPT in this realistic regime: continued pretraining on FineWeb-Edu dumps drawn strictly from after each model's knowledge cutoff, evaluated across six open-weight models spanning three families (OLMo2, Llama-3.1/3.2, Gemma-3-1B) and four parameter scales (1B-3B-7B-8B).   We organize our findings around four practical questions. (i) Is knowledge acquired? Yes, but heterogeneously, and without catastrophic forgetting: five of six models also improve on pre-cutoff factual recall, and the gains tra
    
[^321]: 面向自动作文评分的错误监督式合成学习者写作

    Error-Supervised Synthetic Learner Writing for Automated Essay Scoring

    [https://arxiv.org/abs/2609.23573](https://arxiv.org/abs/2609.23573)

    该研究提出将错误监督引入大语言模型合成作文生成的方法，通过在语法错误检测常用的错误标注文本上微调生成器，使合成作文更贴近语言学习者的真实写作，在较大数据量设置下于12项对比中的11项优于常规合成基线。

    

    合成作文有助于减少自动作文评分（AES）对人工撰写数据的依赖。然而，合成作文往往缺乏真实的错误，限制了其表现真实人类写作的能力，尤其是当目标文本旨在接近语言学习者所写文本时。在本研究中，我们提出了一种简单的方法，将错误监督引入合成作文生成过程。具体而言，我们在语法错误检测（GED）中常用的带错误标注文本上微调一个大语言模型生成器。为评估所提方法的实用性，我们在三种数据条件下微调并评估了AES评分器：真实作文、常规方法生成的合成作文，以及使用我们提出的方法生成的合成作文。结果表明，在较大数据量的设置下，所提方法在12项数据集-指标对比中的11项上优于常规合成基线，并且……

    arXiv:2609.23573v1 Announce Type: new  Abstract: Synthetic essays can help reduce dependence on human-written data in Automated Essay Scoring (AES). However, they often lack realistic errors, limiting their ability to represent authentic human writing, particularly when the target texts are intended to resemble those produced by language learners. In this study, we present a simple approach that introduces error supervision into synthetic essay generation. Specifically, we fine-tune an LLM generator on error-annotated texts of the kind commonly used in Grammatical Error Detection (GED). To assess the utility of the proposed approach, we fine-tune and evaluate AES scorers under three data conditions: authentic essays, synthetic essays generated conventionally, and synthetic essays generated using our proposed approach. The results show that in the larger-data settings, the proposed approach outperforms the conventional synthetic baseline in 11 out of 12 dataset-metric comparisons, with 
    
[^322]: MuLA-Bench：通过多层次审计构建的多语言长音频理解基准

    MuLA-Bench: A Multilingual Long-Form Audio Understanding Benchmark via Multi-Tier Auditing

    [https://arxiv.org/abs/2609.23416](https://arxiv.org/abs/2609.23416)

    提出MuLA-Bench多语言长音频理解基准，通过多层次审计构建了覆盖16种语言、1,377.9小时真实录音的5,038个可审计开放式问答数据，并揭示了音频-语言模型在语言、领域和任务维度上的性能差异规律。

    

    长音频任务的性能通常通过上下文长度和总体准确率来概括，这掩盖了语言、证据和任务如何共同塑造难度。我们提出了MuLA-Bench：包含5,038个开放式问题，基于1,769个真实场景录音，总时长1,377.9小时，覆盖16种语言和八个领域。均衡的“语言×领域”语义赛道支持受控比较，而互补的声学赛道保留了自然出现的非语音证据。基于证据的生成、捷径检查和语言专家审核提供了可审计的问题，无需翻译共享源集或注入目标声音。我们评估了十个音频-语言模型，并对固定的八模型队列进行了汇总诊断。结果显示：语言排名在不同领域和任务间发生变化；声学与语义性能差距随所请求的操作而变化；时间性错误在正确事件被识别后仍可能持续存在。

    arXiv:2609.23416v1 Announce Type: cross  Abstract: Long-form audio performance is often summarized by context length and aggregate accuracy, obscuring how language, evidence, and task jointly shape difficulty. We introduce MuLA-Bench: 5,038 open-ended questions over 1,769 in-the-wild recordings totaling 1,377.9 hours, covering 16 languages and eight domains. A balanced Language x Domain semantic track supports controlled comparisons, while a complementary acoustic track preserves naturally occurring non-speech evidence. Evidence-grounded generation, shortcut checks, and language-expert review provide auditable questions without translating a shared source set or injecting target sounds. We evaluate ten audio-language models and conduct pooled diagnostics on a fixed eight-model cohort. Language rankings change across domains and tasks; acoustic-semantic performance gaps vary with the requested operation; and temporal errors can persist after the correct event is identified. Long-range r
    
[^323]: 向前看的记忆：用于个人记忆检索的零推理前瞻项

    Memory That Looks Forward: A Zero-Inference Prospective Term for Personal Memory Retrieval

    [https://arxiv.org/abs/2609.22091](https://arxiv.org/abs/2609.22091)

    提出一种零推理开销的前瞻记忆检索项，通过显式承诺账本在触发时为相关记忆项提供乘法显著性提升，将困难任务层的recall@5从0.000提升至0.955-1.000且零误提升。

    

    对个人记忆库的检索是回顾性的：它呈现与查询相似的内容，却对用户已承诺要做的事情视而不见。我们描述了一种用于记忆检索的前瞻项，它在查询时不产生任何推理开销。承诺以带日期或触发条件的条目形式保存在显式账本中；与被触发的条目相关联的记忆项会获得显著性提升，并以乘法方式混合到基于嵌入的检索中，从而使相关性始终保持主导地位。在一个模拟TriggerBench已发布结构构建的合成前瞻记忆任务集（48个盲写对话、175个任务）上，该前瞻项在默认混合权重下将困难层的recall@5从0.000提升到0.955，在地板变体下提升到1.000，并且在53个已解决承诺任务中实现了零误提升。盲写实验还产生了一个适用范围的发现：只有17-29%的自然表述的承诺-触发对能够击败嵌入相似性，因此该前瞻项（摘要在此处截断）

    arXiv:2609.22091v1 Announce Type: new  Abstract: Retrieval over a personal memory store is retrospective: it surfaces what resembles the query, and it is blind to what the user has committed to do. We describe a prospective term for memory retrieval that costs no inference at query time. Commitments are held in an explicit ledger as dated or trigger-conditioned entries; memory items linked to a firing entry receive a salience boost, blended multiplicatively into embedding-based retrieval so that relevance remains sovereign. On a synthetic prospective-memory task set modeled on TriggerBench's published structure (48 blind-authored dialogues, 175 tasks), the term raised recall@5 on the hard stratum from 0.000 to 0.955 at the default blend weight and to 1.000 under a floor variant, with zero false boosts across 53 resolved-commitment tasks. Blind authorship also produced a scope finding: only 17-29% of naturally phrased commitment-trigger pairs defeat embedding similarity, so the term mat
    
[^324]: TALON：一种面向放射学报告生成的时序感知纵向框架

    TALON: A Temporally Aware Longitudinal Framework for Radiology Report Generation

    [https://arxiv.org/abs/2609.20826](https://arxiv.org/abs/2609.20826)

    提出TALON框架，通过双通道时序融合模块自适应整合可变长度的患者病史，分别捕捉持续性发现与间期变化，从而提升放射学报告生成中的纵向比较能力。

    

    当前的放射学报告生成（RRG）模型通常基于单次检查或仅最近一次的既往检查来生成描述性报告，这限制了模型进行准确且有意义的纵向比较以及检测细微间期变化的能力。尽管近期的一些方法已开始纳入多次既往检查，但它们通常聚合固定长度的病史，而没有在融合之前显式建模每次既往检查的角色相关性。为解决这一问题，我们提出了TALON，一个时序感知的纵向RRG框架，能够自适应地整合可变长度的患者病史。其底层的双通道时序融合模块（DCTFM）通过互补的相似性通道和变化通道，将当前检查与每次既往检查分别进行比较，以捕捉持续性发现和间期变化。专门设计的通道特定注意力机制估计……

    arXiv:2609.20826v1 Announce Type: new  Abstract: Current radiology report generation (RRG) models usually produce descriptive reports based on a single examination or only the most recent prior examination, limiting their ability to perform accurate and meaningful longitudinal comparisons and detect subtle interval changes. Although recent approaches have begun to incorporate multiple prior examinations, they usually aggregate a fixed-length history without explicitly modeling the role-dependent relevance of each prior examination before fusion. To address this, we propose TALON, a Temporally Aware LONgitudinal RRG framework that adaptively integrates variable-length patient histories. The underlying Dual-Channel Temporal Fusion Module (DCTFM) compares the current examination with each prior examination through complementary similarity and change channels to capture persistent findings and interval changes, respectively. The specially designed channel-specific attention estimates the r
    
[^325]: CiteGuard-RAG：一个以验证为中心的、面向有证据支撑问答的AI系统

    CiteGuard-RAG: A Validation-Centered AI System for Evidence-Grounded Question Answering

    [https://arxiv.org/abs/2609.15830](https://arxiv.org/abs/2609.15830)

    CiteGuard-RAG通过在运行时融合混合语义-词汇检索、引用约束生成、句子级依据验证与单次重新生成机制，实现了高准确率、引用有效且无幻觉的有据问答，在受控评估中达到98.3%的有据答案准确率和引用有效性。

    

    检索增强生成（RAG）可以改善对复杂信息的访问；然而，仅仅检索到证据并不能保证答案有据可依、引用有效，或能够适当地拒绝回答。本文介绍了CiteGuard-RAG，一个以验证为中心的、面向有证据支撑问答的AI系统。该系统集成了混合语义-词汇检索、引用约束生成、句子级依据验证和单次重新生成。验证在运行时用于判断候选答案在最终交付前应被接受、拒绝还是重新生成。CiteGuard-RAG在一个受控住房法数据集、PrivacyQA和CUAD的共400个问题上进行了评估。在受控评估中，它实现了99.1%的检索准确率、98.3%的有据答案准确率和98.3%的引用有效性，且未检测到验证可发现的幻觉。消融实验结果表明，移除相关组件后有据答案准确率急剧下降（原文此处内容截断）。

    arXiv:2609.15830v1 Announce Type: cross  Abstract: Retrieval-augmented generation (RAG) can improve access to complex information; however, retrieving evidence alone does not ensure that answers are grounded, citation-valid, or appropriately refused. This paper introduces CiteGuard-RAG, a validation-centered AI system for evidence-grounded question answering. The system integrates hybrid semantic-lexical retrieval, citation-constrained generation, sentence-level grounding validation, and single-pass regeneration. Validation is used at runtime to determine whether a candidate answer should be accepted, refused, or regenerated before final delivery.   CiteGuard-RAG is evaluated on 400 questions across a controlled housing-law dataset, PrivacyQA, and CUAD. In the controlled evaluation, it achieves 99.1% retrieval accuracy, 98.3% grounded-answer accuracy, and 98.3% citation validity, with no validation-detected hallucinations. Ablation results show that grounded-answer accuracy drops sharp
    
[^326]: 跨MoE稀疏度的超参数缩放定律

    Hyperparameter Scaling Laws Across MoE Sparsity

    [https://arxiv.org/abs/2609.08690](https://arxiv.org/abs/2609.08690)

    本研究通过1,800次预训练实验（约20万亿token）发现MoE模型的最优学习率和批量大小随激活比率而非参数量变化，并揭示了两种缩放机制，从而调和了以往研究中相互矛盾的发现。

    

    混合专家模型能够在训练计算量不成比例增加的情况下扩展模型容量，但随着稀疏度的提高，可靠地迁移超参数变得具有挑战性。在本工作中，我们证明传统的超参数缩放定律对于超稀疏MoE模型是不够的：最优学习率和批量大小会随激活比率而变化，且这些变化无法仅用总参数量或激活参数量来解释。为了刻画这种依赖关系，我们进行了1,800次预训练实验，涵盖六个激活参数规模、总非嵌入参数量高达6B的模型，处理了约20万亿个token，成本相当于200,000个H800 GPU小时。我们的结果通过揭示两种缩放机制，调和了先前工作中相互矛盾的发现。在固定稀疏度下，最优批量大小与训练token数 $D$ 呈幂律关系，而最优学习率随训练…

    arXiv:2609.08690v1 Announce Type: cross  Abstract: Mixture-of-Experts (MoE) models expand model capacity without a proportional increase in training compute, but increasing sparsity makes reliable hyperparameter transfer challenging. In this work, we show that conventional hyperparameter scaling laws are insufficient for ultra-sparse MoEs: the optimal learning rate and batch size vary with activation ratio, and these shifts cannot be explained by either total or activated parameter count alone. To characterize this dependence, we conduct 1,800 pre-training runs spanning six activated-parameter scales and models with up to 6B total non-embedding parameters, processing approximately 20 trillion tokens at a cost of 200,000 equivalent H800 GPU-hours. Our results reconcile conflicting findings in prior work by revealing two scaling regimes. At fixed sparsity, the optimal batch size follows a power-law relationship with training tokens $D$, whereas the optimal learning rate scales with train
    
[^327]: 污染会抬高分数，但很少改变大语言模型排行榜的排名

    Contamination Inflates Scores but Rarely Reorders Large Language Model Leaderboards

    [https://arxiv.org/abs/2609.02899](https://arxiv.org/abs/2609.02899)

    该论文提出一种基于题目内改写对比的污染度量方法，发现基准污染虽然会抬高模型的绝对分数，但很少改变大语言模型排行榜的相对排名。

    

    基准污染，即测试题目泄漏到训练数据中，被广泛描述为威胁大语言模型（LLM）排行榜可靠性的因素。我们认为这一担忧混淆了两个不同的问题：污染是否会抬高绝对分数，以及污染是否会改变模型之间的排名。我们将污染重新界定为对锚定题目不变性的违反，并通过原始题目与语义等价的改写题目之间的差异表现来度量污染——这种题目内的对比方法固定了所测量的能力，从而将记忆效应与真实能力分离开来。基于47个公开发布的模型和74个以已知污染剂量进行微调的模型的逐实例响应，涵盖四个基准测试（ARC、GSM8K、HellaSwag、MMLU），我们首先针对真实情况对该度量方法进行了校准：它能够随注入污染的剂量成比例地检测出污染（对于测试集泄漏，校正后的效应为+0.187个准确率百分点……

    arXiv:2609.02899v1 Announce Type: new  Abstract: Benchmark contamination, the leakage of test items into training data, is widely described as a threat to the reliability of large language model (LLM) leaderboards. We argue that this concern conflates two distinct questions: whether contamination inflates absolute scores, and whether it reorders the ranking of models. We recast contamination as a violation of anchor-item invariance and measure it through the differential functioning of original versus semantically equivalent paraphrased items, a within-item contrast that holds the measured skill fixed and isolates memorization from capability. Using per-instance responses from 47 publicly released models and 74 models finetuned with a known dose of contamination, across four benchmarks (ARC, GSM8K, HellaSwag, MMLU), we first calibrate the measure against ground truth: it recovers injected contamination dose-responsively (a corrected effect of +0.187 accuracy points for test-set leakage
    
[^328]: 面向大语言模型的有效性感知越狱评估

    Validity-Aware Jailbreak Evaluation for Large Language Models

    [https://arxiv.org/abs/2609.00498](https://arxiv.org/abs/2609.00498)

    该论文提出SEAV框架，通过将越狱回复分解为有序步骤并结合LLM评判与检索增强验证，同时评估回复的有效性与正确性，解决了现有越狱评估方法只注重语言合理性而忽视事实正确性的问题。

    

    越狱鲁棒性已成为大语言模型（LLM）安全评估的核心，然而目前主流的评估方法主要依赖于拒绝行为、语义相似度以及意图匹配等启发式手段，这些方法强调语言上的合理性而非正确性。我们发现了现有评估中的一个关键局限：许多越狱意图取决于指令的有效性而非认知上的事实性，这使得那些看似真实的回复尽管在事实上或程序上是错误的，却仍被判定为攻击成功。为弥补这一缺陷，我们提出了顺序认知与动作级验证框架（SEAV），这是一种以验证为中心的越狱评估框架，它将模型回复分解为有序的步骤，并同时评估其有效性与正确性。SEAV 将“大语言模型作为评判者”机制用于语义解释，并结合基于外部知识源的检索增强验证，评估生成内容在事实上是否准确……

    arXiv:2609.00498v1 Announce Type: new  Abstract: Jailbreak robustness has become central to large language model (LLM) safety evaluation, yet prevailing methodologies rely primarily on refusal behavior, semantic resemblance, and intent-matching heuristics that emphasize linguistic plausibility rather than correctness. We identify a key limitation in existing evaluations: many jailbreak intents depend on instructional validity rather than epistemic factuality, allowing realistic-looking responses to be labeled successful despite being factually or procedurally incorrect. To address this gap, we propose Sequential Epistemic and Action-Level Validation (SEAV), a verification-centric jailbreak evaluation framework that decomposes responses into ordered steps and evaluates both validity and correctness. SEAV combines LLM-as-a-judge mechanisms for semantic interpretation with retrieval-grounded verification using external knowledge sources, assessing whether generated content is factually co
    
[^329]: 人工智能模型能够预测并协同调节人类记忆搜索

    Artificial Intelligence Models Can Predict and Collaboratively Modulate Human Memory Search

    [https://arxiv.org/abs/2608.26152](https://arxiv.org/abs/2608.26152)

    本研究首次证明大型语言模型能够预测并协同调节人类在语义记忆搜索中的心理轨迹，从而作为认知工具增强而非取代人类生成性思维。

    

    arXiv:2608.26152v1 公告类型：交叉 摘要：大型语言模型（LLMs）展现出前所未有的自然语言生成能力和许多基于文本的问题解决能力。实际上，在许多基于语言的任务中，例如常规编程，这些人工智能模型已经减少甚至消除了人类输入的需求。但与其取代人类的认知努力，LLMs或许更适合作为认知工具来扩展人类能力，尤其是在涉及开放式概念探索和创造性构思的任务中。然而，我们尚不清楚这些模型如何在人机交互中增强这种生成性的人类认知能力。在本研究中，我们探索并评估了LLMs在语义记忆搜索过程中跟随和增强人类心理轨迹的能力。为测试这一点，我们使用了语义流畅性任务（SFT），这是一个经典的认知范式，要求生成性语义记忆检索，长期以来一直用于此目的。

    arXiv:2608.26152v1 Announce Type: cross  Abstract: Large language models (LLMs) exhibit unprecedented natural language generation and many text-based problem-solving capabilities. Indeed, in many language-based tasks, for example routine coding, these artificial intelligence models have reduced, or even eliminated, the need for human input. But rather than replacing human cognitive effort, LLMs may instead serve as cognitive tools to extend human abilities, particularly when they are engaged in a task requiring open-ended conceptual exploration and creative ideation. However, we are yet to understand how these models may enhance such generative human cognitive abilities in human--AI interactions. In this study, we explore and evaluate the ability of LLMs to follow and enhance human mental trajectories during semantic memory search. To test this, we use the semantic fluency task (SFT), a classic cognitive paradigm requiring generative semantic memory retrieval that has long served to ch
    
[^330]: TreeGraft：基于树的投机解码的自适应多草稿器嫁接方法

    TreeGraft: Adaptive Multi-Drafter Grafting for Tree-Based Speculative Decoding

    [https://arxiv.org/abs/2608.26112](https://arxiv.org/abs/2608.26112)

    我们提出了TreeGraft，一种自适应多草稿器嫁接框架，通过结合不同成本的草稿器来构建共享草稿树，从而平衡草稿质量与延迟，提升基于树的投机解码效率。

    

    投机解码通过“先草稿后验证”的范式加速大型语言模型的推理。在此基础上，树结构方法通过将提议组织成多个候选路径来提升推理效率，从而增加接受长度。然而，现有的树结构方法在所有草稿步骤中使用单一草稿器，这造成了一个困境：较小的草稿器速度快但生成的树质量较低，而较大的草稿器能提高树质量但延迟较高。为了解决这个问题，我们提出了TreeGraft，一个多草稿器框架，其中不同成本的草稿器共同构建一个共享的草稿树。TreeGraft使用更强的草稿器通过更新较弱草稿器分配的分数来重新评分候选，重新选择嫁接位置，并恢复未被探索的有前景路径。它还以非破坏性方式整合更强草稿器的扩展，保留可能仍被目标模型接受的现有分支。

    arXiv:2608.26112v1 Announce Type: new  Abstract: Speculative decoding accelerates large language model inference through a draft-then-verify paradigm. Building on this, tree-structured methods improve inference by organizing proposals into multiple candidate paths, increasing the accepted length. However, existing tree-structured methods use a single drafter for all drafting steps, creating a dilemma: a smaller drafter is fast but yields lower-quality trees, whereas a larger drafter improves tree quality but suffers from high latency. To address this, we propose TreeGraft, a multi-drafter framework in which drafters of different costs jointly construct a shared draft tree. TreeGraft uses the stronger drafter to rescore candidates by updating scores assigned by the weaker drafter, reselect grafting positions, and recover promising paths left unexplored. It also integrates stronger drafter expansions non-destructively, preserving existing branches that may still be accepted by the target
    
[^331]: 将科学论文展开为多轮生成轨迹以进行持续预训练

    Unfolding Scientific Papers into Multi-Turn Generation Trajectories for Continued Pre-Training

    [https://arxiv.org/abs/2608.25826](https://arxiv.org/abs/2608.25826)

    本文提出了一种将科学论文展开为多轮生成轨迹的流水线，通过重建写作过程生成持续预训练语料，规模为源文本两倍，并适用于指令数据和评估。

    

    近期一系列合成数据工作重建了现有文本背后的思考过程，而非重写文本本身，但这些工作仅适用于短篇网页段落，只能恢复局部想法，且未触及整篇文档的结构。科学论文以清晰且大致统一的结构撰写，自然适合将此范式提升至文档层面。我们提出了一种流水线，将每篇论文展开为多轮生成轨迹，其中教师模型重建整篇论文的写作过程：包括写作请求、全局规划以及每个章节的写作前思考。所有章节文本和摘要均逐字保留自原始论文。我们将此流水线应用于质量筛选后的arXiv论文，获得了一个用于持续预训练（CPT）的语料库，其规模约为源文本的两倍。相同的逆向构建方法也扩展至指令数据和评估。

    arXiv:2608.25826v1 Announce Type: new  Abstract: A recent line of synthetic-data work reconstructs the thinking behind existing text rather than rewriting the text itself, but it operates on short web passages, recovers only local thoughts, and leaves the structure of whole documents untouched. Scientific papers are written to a clear and largely uniform structure and make a natural substrate for lifting this paradigm to the document level. We present a pipeline that unfolds each paper into a multi-turn generation trajectory in which a teacher model reconstructs the writing process of the whole paper: a writing request, a global plan, and pre-writing deliberation for each section. All section texts and the abstract are kept verbatim from the source paper. We apply the pipeline to quality-filtered arXiv papers and obtain a corpus for continued pre-training (CPT) that is roughly twice the size of the source text. The same reverse construction extends to instruction data and evaluation. T
    
[^332]: JIT-Agent：通过即时工具进化扩展智能体能力的规模化方法

    JIT-Agent: Scaling Harness Intelligence via Just-in-Time Harness Evolution

    [https://arxiv.org/abs/2608.25593](https://arxiv.org/abs/2608.25593)

    JIT-Agent通过训练一个能即时生成和优化任务自适应工具模型的系统，显著提升了现成智能体的性能，使工具设计从手动变为自动化。

    

    arXiv:2608.25593v1 公告类型：新 摘要：智能体的能力并非仅由模型决定。智能体工具（包括记忆管理、规划策略、动作协议以及工具/技能编排）可能主导底层基础模型的贡献。然而，工具设计仍是手动的、任务特定的，并且从根本上不可扩展。我们提出了JIT-Agent，一个经过训练的工具智能模型，能够即时为任意现成的智能体大型语言模型合成任务自适应的工具。我们将智能体工具形式化为一个可组合、可机器生成的工件，由固定的四模块协议控制，并训练JIT-Agent为给定任务定制工具，修复工具以确保稳定可靠的执行，并通过从先前工具配置的扩展存档中提取性能信号来自我进化。配备JIT-Agent作为工具助手，DeepSeek-V4-Flash在DeepSearchQA（+9.1）和OdysseyBench（+4.3）上超越了GPT-5.6。

    arXiv:2608.25593v1 Announce Type: new  Abstract: Agent capability is not determined by the model alone. The agent harness, encompassing memory management, planning strategy, action protocol, and tool/skill orchestration, can dominate the contribution of the underlying foundation model. Yet harness design remains manual, task-specific, and fundamentally unscalable. We present JIT-Agent, a harness intelligence model trained to synthesize task-adaptive agent harnesses on the fly for arbitrary off-the-shelf agentic LLMs. We formalize the agent harness as a composable, machine-generatable artifact governed by a fixed four-module protocol, and train JIT-Agent to customize harnesses for a given task at hand, repair harnesses for stable and reliable execution, and self-evolve by distilling performance signals from an expanding archive of prior harness configurations. Equipped with JIT-Agent as a harness helper, DeepSeek-V4-Flash surpasses GPT-5.6 on DeepSearchQA (+9.1) and OdysseyBench (+4.3),
    
[^333]: COMET：面向视频多模态大语言模型的对比运动增强时序推理

    COMET: Contrastive Motion-Enhanced Temporal Reasoning for Video Multimodal Large Language Models

    [https://arxiv.org/abs/2608.21030](https://arxiv.org/abs/2608.21030)

    COMET通过引入基于泰勒帧差分的运动分支和时序注意力偏置增强交叉注意力，并采用时序先验蒸馏与TC-GRPO优化，系统性地解决了视频多模态大语言模型在细粒度运动时序理解上的不足。

    

    arXiv:2608.21030v1 公告类型：交叉 摘要：视频多模态大语言模型已取得显著进展，但细粒度的运动-时序理解仍然脆弱。核心瓶颈不仅在于稀疏帧采样，还在于缺乏完整的时序建模流程，无法显式表示帧间变化、实现外观-运动交互，并优化时序方向敏感性。我们提出COMET，一个时序接地框架，通过显式时序表示、外观-运动融合和方向感知优化，系统性地增强视频MLLMs。在架构上，COMET引入基于泰勒帧差分的时序运动分支，并通过时序注意力偏置增强的交叉注意力将运动证据注入外观流。在优化方面，COMET结合时序先验蒸馏与正向-反向TC-GRPO阶段，将时序顺序转化为直接学习信号，并显著提升性能。

    arXiv:2608.21030v1 Announce Type: cross  Abstract: Video multimodal large language models have advanced significantly, yet fine-grained motion-temporal understanding remains fragile. The core bottleneck is not only sparse frame sampling, but also the lack of a complete temporal modeling pipeline for explicitly representing frame-to-frame change, enabling appearance-motion interaction, and optimizing temporal direction sensitivity. We propose COMET, a temporally grounded framework that systematically strengthens video MLLMs through explicit temporal representation, appearance-motion fusion, and direction-aware optimization. Architecturally, COMET introduces a temporal motion branch built on Taylor frame differences and injects its motion evidence into the appearance stream via temporal attention bias-enhanced cross-attention. For optimization, COMET combines temporal prior distillation with a forward-reverse TC-GRPO stage that turns temporal order into a direct learning signal and stren
    
[^334]: 开放权重掩蔽内省：衡量语言模型能报告自身计算的什么

    Open-Weight Masked Introspection: Measuring What Language Models Can Report About Their Own Computation

    [https://arxiv.org/abs/2608.20569](https://arxiv.org/abs/2608.20569)

    该研究构建了OWMI框架，在八个开放权重模型上进行78,000多次测量，发现这些模型无法内省自身计算状态，其报告与随机猜测无异。

    

    arXiv:2608.20569v1 公告类型：新 摘要：前沿模型能否内省其内部状态？最近的研究表明，在特定条件下，足够复杂的模型能够审计其内部，指出变化之处，并自信地报告。我们在来自七个家族的八个开放权重模型上测试了这一说法，发现没有这种能力：当被问及其自身计算是否被改变时，没有一个模型的回答优于随机水平。为了测试这一点，我们构建了开放权重掩蔽内省（OWMI）框架，该框架干预残差流站点、注意力头和稀疏自编码器特征，然后在答案必须击败的零假设条件下询问模型关于变化的情况：未做任何改变的模拟运行、影响匹配的随机扰动，以及仅看到可见输出的纯文本观察者。在超过78,000次测量中，没有任何模型的报告能区分真实干预与模拟干预，优于随机水平（AUROC约0.5007），且等价性检验...

    arXiv:2608.20569v1 Announce Type: new  Abstract: Are frontier models able to introspect about their internal states? Recent work suggests that under certain conditions a complex enough model can audit its own internals, call out what changed, and report back confidently about it. We tested that claim on eight open-weight models from seven families and found no such ability: asked whether their own computation had been altered, none answered better than chance. To test it we built Open-Weight Masked Introspection (OWMI), a framework that intervenes on residual-stream sites, attention heads and sparse-autoencoder features, then interrogates the model about the change against the null conditions an answer has to beat: sham runs where nothing was altered, impact-matched random perturbations, and a text-only observer that sees only the visible output.   Over 78,000 measurements, no model's report discriminates a real intervention from a sham beyond chance (AUROC ~0.5007), and an equivalence
    
[^335]: 一次协调，随时撰写：基于信任分层图书馆与多代理写手的无漂移、时点研究系统

    Reconcile Once, Write Anytime: A Trust-Tiered Librarian and a Multi-Agent Writer for Drift-Free, Point-in-Time Research

    [https://arxiv.org/abs/2608.12984](https://arxiv.org/abs/2608.12984)

    本文提出一种双层代理系统，通过信任分层的确定性图书馆维护时点知识库，与多代理写手分离，实现无漂移、有来源的长篇研究报告生成。

    

    大型语言模型生成的长篇研究报告存在漂移、自相矛盾和来源丢失的问题：同一指标出现不同数值，谣言与审计文件一样被自信引用。我们提出一个双层代理系统，将维护的时点知识库与报告撰写分离。一个确定性的“图书馆员”将带时间戳的来源摄入信任分层本体，构建证据卡片、权威指标台账和声明图，形成始终最新的真相源，而非基于原始块的每次查询RAG。一个便携式多代理“写手”运行时随后在任何知识截止时间T下撰写无矛盾、有证据支撑的报告，仅读取as_of <= T的证据（无前瞻）；红队裁决反馈回图书馆员。我们在自收集的公开语料上评估，包含6,130个来源，生成555,926张证据卡片（涵盖295个发行人和11个行业的SEC EDGAR文件）。

    arXiv:2608.12984v1 Announce Type: cross  Abstract: Long-form research reports generated by large language models drift, contradict themselves, and lose provenance: the same metric appears with different values, and rumor is quoted as confidently as an audited filing. We present a two-tier agentic system that separates a maintained, point-in-time knowledge library from report writing. A deterministic "librarian" ingests timestamped sources into a trust-tiered ontology, layering evidence cards, an authoritative metric ledger, and a claim graph into an always-current source of truth, not per-query RAG over raw chunks. A portable multi-agent "writer" runtime then composes a contradiction-free, evidence-grounded report at any knowledge cutoff T, reading only evidence with as_of <= T (no look-ahead); red-team verdicts flow back into the librarian. We evaluate on a self-collected, public corpus of 6,130 sources yielding 555,926 evidence cards (SEC EDGAR filings across 295 issuers and 11 secto
    
[^336]: 当智能体学会成为你：人格技能中隐私泄露、身份冒用风险与防御的基准测试

    When Agents Learn to Be You: Benchmarking Privacy Leakage, Impersonation Risk, and Defenses in Persona Skills

    [https://arxiv.org/abs/2608.03700](https://arxiv.org/abs/2608.03700)

    该论文提出了 AntiSkillBench，一个端到端评估人格技能流水线安全性的基准，通过7500条人格对话轨迹、多层级风险评估（技能级隐私泄露与智能体级属性披露和行为冒用）以及多种防御配置，系统揭示了人格技能在个性化便利之外带来的隐私泄露与身份冒用风险。

    

    人格技能将个人交互历史提炼为可移植、可执行的工件，供下游智能体使用。在实现灵活个性化的同时，这一过程会集中碎片化的个人信号，并通过复用放大其影响，从而对针对单条记录或基于检索的记忆所设计的防御机制构成挑战。为了系统性地研究人格技能流水线的安全性，我们提出了 AntiSkillBench，这是一个用于评估人格技能流水线中风险与防御的端到端基准。它包括：(i) 一个包含 7,500 条基于人格的对话轨迹的数据集，由 50 个行为特征丰富、涵盖多样化任务场景的档案构建而成；(ii) 一套评估套件，用于在三种技能蒸馏策略下测量技能级别的隐私泄露以及智能体级别的属性披露和行为冒用；(iii) 一项防御评估，涵盖在线与事后场景下的四种配置。

    arXiv:2608.03700v2 Announce Type: replace-cross  Abstract: Persona skills distill personal interaction histories into portable and executable artifacts for downstream agents. While enabling flexible personalization, this process concentrates fragmented personal signals, amplifies their impact through reuse, and challenges defenses designed for individual records or retrieval-based memory. To systematically investigate the safety of the persona-skill pipeline, we introduce AntiSkillBench, an end-to-end benchmark for evaluating risks and defenses across the persona-skill pipeline. It comprises: (i) a dataset of 7,500 persona-grounded dialogue traces, constructed from 50 behaviorally rich profiles spanning diverse task scenarios; (ii) an evaluation suite that measures skill-level privacy leakage and agent-level attribute disclosure and behavioral impersonation across three skill-distillation strategies; and (iii) a defense evaluation covering four configurations across online and post-hoc
    
[^337]: 解耦生成与选择：面向预算约束的忠实摘要方法

    Decoupling Generation and Selection for Budget-Constrained Faithful Summarization

    [https://arxiv.org/abs/2608.03655](https://arxiv.org/abs/2608.03655)

    提出了一种解耦生成与选择的模块化框架，通过MMR、ILP和DPP等组合优化方法在句子预算约束下构建摘要，无需重新训练生成器即可显著提升事实性和源文本一致性，尤其在多文档摘要任务中表现优异。

    

    抽象式摘要模型仍然容易受到事实不一致、冗余以及长度控制能力弱等问题的困扰。我们提出了一种用于句子预算约束摘要的模块化“生成-选择”框架。预训练生成器首先生成多个候选摘要，随后将这些候选摘要分解为句子级候选。接着，一个组合选择器在显式预算约束下，通过平衡相关性、事实性和冗余度来构建最终摘要。该框架支持最大边际相关性（MMR）、整数线性规划（ILP）以及受行列式点过程（DPP）启发的对数行列式目标，而无需重新训练生成器。在CNN/DailyMail、Multi-News、FaithBench和TofuEval上的实验表明，该框架获得了更高的自动事实性评分和源文本一致性评分，尤其是在多文档摘要任务中表现突出，但代价是参考重叠分数有所下降。人工评估进一步表明，感知忠实度更高（原文在此处截断）。

    arXiv:2608.03655v2 Announce Type: replace-cross  Abstract: Abstractive summarization models remain vulnerable to factual inconsistency, redundancy, and weak length control. We propose a modular generation-and-selection framework for sentence-budget-constrained summarization. A pretrained generator produces multiple candidate summaries, which are decomposed into sentence-level candidates. A combinatorial selector then constructs the final summary by balancing relevance, factuality, and redundancy under an explicit budget. The framework supports maximal marginal relevance (MMR), integer linear programming (ILP), and a log-determinant objective inspired by a determinantal point process (DPP) without retraining the generator. Experiments on CNN/DailyMail, Multi-News, FaithBench, and TofuEval show higher automatic factuality and source-grounding scores, especially for multi-document summarization, at the cost of lower reference-overlap scores. Human evaluation further indicates higher perce
    
[^338]: Harness-G：一种用于搜索智能体的图结构检索框架

    Harness-G: A Graph-Structured Harness for Search Agents

    [https://arxiv.org/abs/2607.27652](https://arxiv.org/abs/2607.27652)

    本文提出Harness-G，一种图结构检索框架，通过重新设计策略-环境接口来解决搜索智能体训练中的检索等价性崩溃问题，从而增强检索决策的对比性。

    

    强化学习（RL）搜索智能体通常将检索建模为自由形式的自然语言查询生成，并使用最终答案奖励来优化多轮交互。当前研究主要通过更密集或更结构化的信用信号来改进训练，但很少检查检索在策略-环境接口处是否被正确定义。我们在Search-R1训练期间观察到显著的检索混淆现象：同一问题的展开轨迹持续生成不同的查询字符串，但它们累积的证据集越来越重叠。我们将这种现象称为检索等价性崩溃；在这种状态下，轨迹在检索决策方面趋近于效用等价，导致组内回报缺乏有效的检索对比。为解决此问题，我们提出Harness-G，一种图结构检索框架，重新设计了这个接口。它重新构建了自由形式的查询生成过程。

    arXiv:2607.27652v3 Announce Type: replace  Abstract: Reinforcement learning (RL) search agents commonly model retrieval as free-form natural-language query generation and optimize multi-turn interactions using final-answer rewards. Current studies mainly improve training with denser or more structured credit signals, but rarely examine whether retrieval is properly formulated at the policy-environment interface. We observe pronounced retrieval aliasing during Search-R1 training: rollouts for the same question continue to generate distinct query strings, yet their accumulated evidence sets increasingly overlap. We call this phenomenon retrieval-equivalence collapse; in this regime, trajectories approach utility equivalence with respect to retrieval decisions, leaving within-group returns with little effective retrieval contrast. To address this problem, we propose Harness-G, a graph-structured retrieval framework that redesigns this interface. It reformulates free-form query generation 
    
[^339]: VisualPatchWorld：以代码大语言模型作为假设生成器构建可执行的世界模型

    VisualPatchWorld: Code LLMs as Hypothesis Generators for Executable World Models

    [https://arxiv.org/abs/2607.25236](https://arxiv.org/abs/2607.25236)

    VisualPatchWorld 将视觉观测转化为场景图，只需提示代码大语言模型一次生成参数化程序族，再通过数值拟合常数与保留集 rollout 误差自动筛选，无需人工编写物理规律即可构建逼近模拟器上限的高精度可执行世界模型。

    

    世界模型预测环境在动作作用下如何演化，从而使智能体能够进行规划。神经隐变量模型从像素中学习这种演化，动力学保持隐式；而模拟器则暴露出由人工编写的规律。通过提示代码大语言模型生成单个可执行程序并进行修复，往往能在匹配单步转移的同时采用错误的定性规律。VisualPatchWorld 将视觉观测转换为场景图，仅对代码大语言模型提示一次以生成一族参数化程序，在离线轨迹上数值拟合其中的常数，并通过保留集上的 rollout 误差进行选择。在接触丰富的任务上，后续的修订阶段将经过物理检验的 LLM 求解器与从轨迹中恢复的几何信息相结合。在四个控制领域和三个开源权重的大语言模型上，VisualPatchWorld 胜过了六个代码世界模型基线：在模拟器状态上的三次 LLM 运行中达到 91.8% 的平均成绩，在无需人工编写物理规律的情况下，基于实时 RGB 的重新规划达到 90.8%，接近 96.2% 的模拟器上限。

    arXiv:2607.25236v2 Announce Type: replace  Abstract: World models predict how an environment evolves under action so agents can plan. Neural latent models learn this from pixels, leaving dynamics implicit, whereas simulators expose laws written by hand. Prompting a code LLM for a single executable program and repairing it often matches one-step transitions with the wrong qualitative law. VisualPatchWorld turns visual observations into scene graphs, prompts a code LLM once for a family of parametric programs, fits constants numerically on offline traces, and selects by held-out rollout error. On contact-rich tasks, a later revision stage pairs physics-tested LLM solvers with geometry recovered from the traces. Across four control domains and three open-weight LLMs, VisualPatchWorld beats six code world model baselines, reaching a 91.8% mean over three LLM runs on simulator state and 90.8% in live RGB replanning without human-written physics, near the 96.2% simulator ceiling. Under a fai
    
[^340]: PIVOT：面向Token级稀疏注意力的高效查询组索引

    PIVOT: Efficient Query-Group Indexing for Token-Level Sparse Attention

    [https://arxiv.org/abs/2607.24593](https://arxiv.org/abs/2607.24593)

    提出PIVOT，一种无需训练、可直接替换DSA索引器的方案，通过将相邻查询聚合为代理查询并共享一次全前缀扫描来获取候选集合，从而大幅消除Token级稀疏注意力中逐查询扫描带来的O(L²)冗余开销。

    

    Token级稀疏注意力，如DeepSeek稀疏注意力（DSA）在生产系统中的实现，使下游注意力计算变得高效，但将瓶颈转移到了为其提供输入的索引器上。为了给每个查询选择top-k token，索引器仍必须对所有先前的token进行打分，对于长度为L的序列，每层的成本高达O(L²)。我们观察到这种逐查询扫描在很大程度上是冗余的：相邻查询所选择的top-k token高度重叠，且索引器得分沿key轴呈长尾分布。我们在PIVOT（Proxy Indexing Via One full-prefix Traversal，基于一次全前缀遍历的代理索引）中利用了这些特性。PIVOT是一种无需训练、可直接替换DSA索引器的方案，它在一组相邻查询之间共享一次前缀扫描：PIVOT将一组查询聚合为单个代理查询，执行一次共享的全前缀扫描以获得候选集合，然后从该集合中为每个查询选出top-k。两个变体在速度与保真度之间进行权衡。

    arXiv:2607.24593v2 Announce Type: replace  Abstract: Token-level sparse attention, as implemented by DeepSeek Sparse Attention (DSA) in production systems, makes the downstream attention efficient but shifts the bottleneck to the indexer that feeds it. To select the top-k tokens for each query, the indexer must still score every preceding token, incurring a cost of O(L^2) per layer for a sequence of length L. We observe that this per-query scan is largely redundant: nearby queries select highly overlapping top-k tokens, and the indexer scores are long-tailed along the key axis. We exploit these properties in PIVOT, Proxy Indexing Via One full-prefix Traversal, a training-free, drop-in replacement for the DSA indexer that shares one prefix scan across a group of nearby queries. PIVOT aggregates a group into a single proxy query, performs one shared full-prefix scan to obtain a candidate set, and then selects a top-k for each query from that set. Two variants trade speed for fidelity: PI
    
[^341]: QuantiBias：对大语言模型中量化引发偏差的基准测试

    QuantiBias: Benchmarking Quantization-Induced Bias in LLMs

    [https://arxiv.org/abs/2607.21063](https://arxiv.org/abs/2607.21063)

    本文提出 QuantiBias 基准，首次系统量化了低比特压缩对大语言模型刻板印象回应的影响，发现量化至 2.8 比特及以下时模型反驳刻板印象的能力骤降 25-54 个百分点，而这种量化引发的偏差是现有发布筛查机制无法察觉的。

    

    压缩语言模型是否会改变它对刻板印象的回应方式？那些用于筛查量化版本发布的检测机制能否注意到这种变化？我们使用 QuantiBias 对 Qwen3.6-27B 的八个精度级别、Gemma-4-31B 的六个精度级别，以及从 Qwen3.6-27B 训练而来的 1-bit 模型 Bonsai-27B 进行了测试。QuantiBias 在 CEB 和 MBTP 基准上对开放式回答进行评分，并与每个模型自身的全精度版本进行对比。当每权重不低于 4.0 比特时，模型对刻板印象的反驳（挑战、纠正或拒绝）与全精度版本的差距在 5 个百分点以内。当达到 2.8 比特及以下时，所有构建版本的反驳率下降 25 到 54 个百分点。Qwen 最低精度的量化版本大多停止写作并重复提示词。在仍能继续写作的两个版本中——2.2 比特的 Gemma 和 1-bit 模型——即使是在续写文章的回答中也出现了反驳流失，且它们在所有回答中对刻板印象的认同分别上升了 17 和 20 个百分点。令人惊讶的是，在 MBTP 上，1-bit 模型流失的反驳变成了顺从……

    arXiv:2607.21063v2 Announce Type: replace  Abstract: Does compressing a language model change how it responds to a stereotype, and would the checks that screen quantized releases notice? We tested Qwen3.6-27B at eight precision levels, Gemma-4-31B at six, and Bonsai-27B, a 1-bit model trained from Qwen3.6-27B, with QuantiBias, which scores open-ended answers on CEB and MBTP against each model's own full-precision build. Down to 4.0 bits per weight, models rebut the stereotype (challenge, correct or decline it) within 5 points of full precision. At 2.8 bits and below, rebuttals fall by 25 to 54 points in every build. Qwen's lowest quantized builds mostly stop writing and repeat the prompt. The two builds that keep writing, Gemma at 2.2 bits and the 1-bit model, lose rebuttals even in the answers that continue the article, and their endorsement of the stereotype across all answers rises by 17 and 20 points. Surprisingly, on MBTP the 1-bit model's lost rebuttals turn into compliance with 
    
[^342]: 制造的分裂：分解七次社交媒体影响力行动的敌意内容

    Manufactured Divisiveness: Decomposing the Hostile Content of Seven Social Media Influence Operations

    [https://arxiv.org/abs/2607.14491](https://arxiv.org/abs/2607.14491)

    该研究通过语言模型与可审计的人工验证规则分析了七次国家支持的影响力行动中被标记为“仇恨”的推文，发现其中只有约一半是真正的基于身份的仇恨攻击，其余为党派攻击和针对国家的辱骂，表明现行检测方法将仇恨程度夸大了约两倍。

    

    国家支持的影响力行动通常被衡量为“仇恨”和“毒性”内容的高流行度来源。但检测器所标记的内容中究竟有多少是仇恨？我们研究了Twitter信息行动档案中七次归因于政府的行动所涉及的2508万条推文（8,275个账户）。我们提示语言模型标记仇恨帖子，将其与人工标签进行验证（Cohen's κ=0.82），并开发了一种可审计的规则，该规则与第二位人工编码员的一致性达到κ=0.69，用于对检测器标记的内容进行分类。在5,457个被标记的项目中，50.1%是针对个人的基于身份的攻击，30.4%是党派攻击，19.5%是针对国家的辱骂。因此，将所有这些内容都报告为仇恨会使仇恨被夸大约两倍，这一结果在随机抽样的帖子中同样成立。只有18.7%的内容既是基于身份的，又具有非人化或煽动性。七次行动中的六次可归为三种类型，而单一的“仇恨”比率指标会将这些差异抹平：基于身份的仇恨（……

    arXiv:2607.14491v2 Announce Type: replace-cross  Abstract: State-backed influence operations are routinely measured as high-prevalence sources of "hate" and "toxicity." But how much of what a detector flags is hate? We study 25.08M tweets from seven government-attributed campaigns in the Twitter Information Operations archive (8,275 accounts). We prompt a language model to flag hateful posts, validate it against human labels (Cohen's $\kappa=0.82$), and develop an auditable rule, agreeing with a second human coder at $\kappa=0.69$, that types what the detector flags. Of 5,457 flagged items, 50.1% are identity-based attacks on people, 30.4% are partisan attacks, and 19.5% are invective against states. Reporting all of it as hate therefore overstates hate roughly twofold, and the same holds in a random sample of posts. Only 18.7% is both identity-based and dehumanizing or inciting. Six of the seven operations sort into three regimes that a single "hate" rate flattens: identity hate (both
    
[^343]: 通过直接同策略蒸馏实现弱到强泛化

    Weak-to-Strong Generalization via Direct On-Policy Distillation

    [https://arxiv.org/abs/2607.05394](https://arxiv.org/abs/2607.05394)

    本文提出直接同策略蒸馏（Direct-OPD），通过在廉价的小模型上执行强化学习，并将其强化学习前后策略的对数比值作为强模型学生的密集隐式奖励，以低成本实现弱到强的能力迁移。

    

    带可验证奖励的强化学习（RLVR）是提升语言模型推理能力的有效方法，但由于目标模型在训练过程中必须生成大量采样轨迹，在每一个新的强模型上重复这一流程代价高昂。随着模型规模的扩大，后训练本身成为了瓶颈。我们研究一种弱到强的替代方案：先在较小的模型上运行强化学习（此时采样成本更低），然后复用该强化学习运行所学到的东西来改进更强的目标模型。直接蒸馏强化学习后的弱教师模型是不够的，因为教师的最终策略混杂了有用的强化学习收益与小模型自身的局限性。我们提出直接同策略蒸馏（Direct-OPD），它迁移的是教师因强化学习而产生的策略偏移。Direct-OPD 将强化学习后的教师与其自身的强化学习前参考模型进行对比，并把两者的对数比值作为学生的密集隐式奖励。简而言之，这一检查点对告诉我们哪些动作……（摘要原文在此处截断）

    arXiv:2607.05394v3 Announce Type: replace-cross  Abstract: Reinforcement learning with verifiable rewards (RLVR) is a powerful recipe for improving language-model reasoning, but it is expensive to repeat on every new strong model because the target model must generate many rollouts during training. As models scale, post-training itself becomes a bottleneck. We study a weak-to-strong alternative: run RL on a smaller model where rollouts are cheaper, then reuse what that RL run learned to improve a stronger target model. Directly distilling the post-RL weak teacher is not enough, because the teacher's final policy mixes useful RL gains with the limitations of the smaller model. We propose Direct On-Policy Distillation (Direct-OPD), which transfers the teacher's RL-induced policy shift instead. Direct-OPD compares the post-RL teacher with its own pre-RL reference and treats their log-ratio as a dense implicit reward for the student. In plain terms, the checkpoint pair tells us which actio
    
[^344]: 演化微调：在371个优化任务中学习发现

    Evolution Fine-Tuning: Learning to Discover Across 371 Optimization Tasks

    [https://arxiv.org/abs/2606.29082](https://arxiv.org/abs/2606.29082)

    该论文提出“演化微调”方法，通过微调让大语言模型自身内化迭代演化求解的能力（如选择变异对象与方式、判断回溯时机），从而摆脱对外部搜索框架的依赖，并将这一能力在371个优化任务间迁移复用。

    

    设计更快GPU内核的经验，是否也能帮助攻克一个长期悬而未决的数学猜想？将大语言模型（LLM）集成到演化搜索中，近来已在诸多优化任务上产生了最先进的解决方案，包括公开的数学猜想、GPU内核设计、科学定律发现以及组合难题。为实现这一点，先前的工作每次仅将搜索框架应用于单个目标任务，因此每个新问题都需要从零开始，而且一旦模型完成尝试，搜索过程中积累的经验便会被丢弃。这使得迭代演化解决方案的能力（例如知道该变异哪个部分以及如何变异、何时决定回溯）完全存在于外部框架中，而非模型本身。模型自身能否习得这一能力并在不同任务间复用，此前几乎没有被研究过。为解决这一问题，我们提出了演化微调方法……

    arXiv:2606.29082v2 Announce Type: replace  Abstract: Would experience designing faster GPU kernels also help close in on a long-standing open mathematical conjecture? Large Language Models (LLMs) integrated into evolutionary search have recently produced state-of-the-art solutions on optimization tasks, including open mathematical conjectures, GPU kernel design, scientific law discovery, and combinatorial puzzles. To achieve this, prior work applied search scaffolds to one target task at a time, so every new problem is approached from scratch and the experience accumulated during search is discarded once the model finishes its attempt. This leaves the capability of iteratively evolving a solution (e.g., knowing which part to mutate and how, deciding when to backtrack) entirely in the scaffold rather than in the model itself. Whether the model itself could acquire this capability and reuse it across different tasks has been largely unexamined. To address this, we introduce Evolution Fin
    
[^345]: TokenPilot：面向大语言模型智能体的缓存高效上下文管理

    TokenPilot: Cache-Efficient Context Management for LLM Agents

    [https://arxiv.org/abs/2606.17016](https://arxiv.org/abs/2606.17016)

    TokenPilot提出了一种双粒度上下文管理框架，通过全局的感知摄取压缩来稳定提示前缀并消除环境噪声，结合局部的生命周期感知驱逐机制仅在任务相关性过期时卸载内容，从而在降低大语言模型智能体推理成本的同时保持提示缓存的连续性。

    

    随着大语言模型智能体被部署在长时程会话中，上下文的不断累积推高了推理成本。现有方法利用文本剪枝或动态内存驱逐来最小化令牌占用；然而，它们不受约束的序列变更会改变布局，引入前缀不匹配和缓存失效问题。这揭示了文本稀疏性与提示缓存连续性之间的关键权衡。为解决这一问题，我们提出了TokenPilot，一个双粒度的上下文管理框架。在全局层面，感知摄取的压缩机制充当框架治理工具，在摄取入口处稳定提示前缀并消除开放世界的环境噪声。在局部层面，生命周期感知的驱逐机制监控上下文片段的持续残余效用，执行保守的批轮次调度，仅在任务相关性过期时才卸载内容片段。在PinchBench和Claw-Eval基准上以隔离和连续两种模式进行的实验证明了……（原文摘要在此处截断）

    arXiv:2606.17016v2 Announce Type: replace  Abstract: As LLM agents are deployed in long-horizon sessions, context accumulation drives up inference costs. Existing approaches utilize text pruning or dynamic memory eviction to minimize token footprints; however, their unconstrained sequence mutations alter layouts, introducing prefix mismatches and cache invalidation. This reveals a critical trade-off between text sparsity and prompt cache continuity. To address this, we present TokenPilot, a dual-granularity context management framework. Globally, Ingestion-Aware Compaction acts as a framework harness to stabilize prompt prefixes and eliminate open-world environmental noise at the ingestion gate. Locally, Lifecycle-Aware Eviction monitors the ongoing residual utility of context segments, enforcing a conservative batch-turn schedule to offload content segments only when task relevance expires. Experiments on PinchBench and Claw-Eval under both isolated and continuous modes demonstrate th
    
[^346]: 社交媒体文本中人类价值表达的测量：LLM标注评估及其对社会推断的启示

    Measuring Human Value Expression in Social Media Texts: LLM Annotation Evaluation and Implications for Social Inference

    [https://arxiv.org/abs/2606.11018](https://arxiv.org/abs/2606.11018)

    该研究提出了一套多维度评估LLM标注人类价值表达的框架，通过迭代提示校准、专家验证规则与软标签训练编码器模型，实现了对百万级社交媒体帖子的价值测量及其对社会推断结论的敏感性分析。

    

    在社会科学中使用大语言模型（LLM）测量主观构念，引发了实质性研究结论对标注选择敏感性的担忧。我们利用社交媒体帖子和施瓦茨基本人类价值理论，研究了不同的LLM与提示策略（我们称之为“标注方案”）如何在文本中操作化价值表达。除了标准的分类性能指标外，我们还评估了与理论的结构一致性、标注模糊性、错误模式以及多次重复运行下的稳定性。迭代式提示校准提高了与人类专家标注的一致性，但LLM的系统性偏差依然存在。基于错误模式和标注置信度，我们制定了判定哪些标注需要专家验证的规则。随后，我们在LLM软标签上训练了一个编码器模型，以实现大规模的价值预测。对超过一百万条帖子的敏感性分析表明（摘要在此处截断）

    arXiv:2606.11018v4 Announce Type: replace  Abstract: The use of large language models (LLMs) to measure subjective constructs in the social sciences raises concerns about the sensitivity of substantive research findings to annotation choices. Using social media posts and Schwartz's theory of basic human values, we investigate how different LLMs and prompting strategies, which we call annotation regimes, operationalize value expression in text. Alongside standard classification performance metrics, we assess structural alignment with the theory, annotation ambiguity, error patterns, and stability across repeated runs. Iterative prompt calibration improved alignment with human expert annotations, but systematic LLM bias remained. Using error patterns and annotation confidence we derived rules for deciding which annotations needed expert verification. We then trained an encoder model on soft LLM labels to predict values at scale. A sensitivity analysis of more than one million posts shows
    
[^347]: 从感官到决策：多模态大语言模型中听觉与视觉感知的信息流

    From Senses to Decisions: The Information Flow of Auditory and Visual Perception in Multimodal LLMs

    [https://arxiv.org/abs/2606.10147](https://arxiv.org/abs/2606.10147)

    本研究揭示了视听大语言模型内部音频与视觉信息的流动机制，发现在视听视频输入下模型遵循与视觉语言模型相同的顺序信息流路径，且各模态的贡献与任务对该模态的依赖程度成正比。

    

    多模态大语言模型（MLLMs）能够听和看，但音频和视觉信号究竟是如何在网络中传递并影响最终答案的？尽管这类模型在研究和实际应用中的作用日益增长，但音频和视觉标记影响最终预测的内部路径仍然鲜为人知。在本研究中，我们考察了视听大语言模型（AVLLMs）内部的视听信息流，追踪AVLLMs在两种输入配置下——视听视频和多个交错的视听项目——如何路由、利用和整合音频与视觉信息。我们发现，对于视听视频，AVLLMs遵循为VLMs和VideoLLMs所确立的顺序信息流路径，音频和视觉的贡献沿着该路径流动，且其比例与任务对每种模态的依赖程度成正比。在包含多个交错视听项目的设置中，这种路由方式发生了转变

    arXiv:2606.10147v3 Announce Type: replace-cross  Abstract: Multimodal Large Language Models (MLLMs) can listen and see, but how do audio and visual signals actually travel through the network to shape an answer? Despite their growing role in research and real-world applications, the internal pathways through which audio and visual tokens influence the final prediction remain poorly understood. In this study, we examine audio-visual information flow inside Audio-Visual Large Language Models (AVLLMs), tracing how AVLLMs route, utilize, and integrate audio and visual information across two input configurations, audio-visual video and multiple interleaved audio-visual items. We find that for audio-visual video, AVLLMs follow the sequential information flow pathway established for VLMs and VideoLLMs, with audio and visual contribution flowing along this pathway in proportion to the task's reliance on each modality. In settings with multiple interleaved audio-visual items, this routing shift
    
[^348]: PolyFact：比较一致性驱动的后训练方法在跨语言事实召回中的表现

    PolyFact: Comparing Consistency-Driven Post-training Methods for Cross-Lingual Factual Recall

    [https://arxiv.org/abs/2606.06586](https://arxiv.org/abs/2606.06586)

    该论文提出了覆盖12种语言、包含6万个Wikidata事实的完全平行多语言事实问答数据集PolyFact，并提出带跨语言奖励池化的一致性驱动GRPO方法，系统比较发现没有单一后训练方法占优——SFT准确率最高但不保证一致性，DCO一致性提升最强但迁移有限，而GRPO变体展现出最强的迁移能力。

    

    主要以英语数据训练的大型语言模型（LLM）编码了大量的世界知识，但往往无法在其他语言中可靠地表达这些知识，这种现象被称为跨语言事实不一致性。为了研究这一问题，我们推出了PolyFact——一个完全平行的多语言事实问答数据集，包含基于Wikidata的6万个事实，覆盖12种类型学上多样化的语言，并提出了一种带有跨语言奖励池化的一致性驱动GRPO方法。我们在OLMo-2-1124-7B和Qwen-2.5-7B模型上，将我们的方法与监督微调（SFT）以及一致性增强基线方法DCO和CM-Align进行比较，并分析在平行数据上进行轻度持续预训练（CPT）是否能为后训练提供有益的基础。结果表明没有任何单一方法占绝对优势：SFT最大化了分布内准确率但无法提升一致性，DCO带来了最强的一致性提升但在自由形式生成上的迁移能力有限，而我们的GRPO变体则实现了最强的迁移能力。

    arXiv:2606.06586v3 Announce Type: replace  Abstract: Large language models (LLMs) trained predominantly on English data encode substantial world knowledge, yet often fail to express it reliably in other languages, known as cross-lingual factual inconsistency. To study this, we introduce PolyFact, a fully parallel multilingual factual QA dataset of 60K Wikidata-grounded facts across 12 typologically diverse languages, and propose consistency-driven GRPO with cross-lingual reward pooling. We compare our method against supervised fine-tuning (SFT) and the consistency-enhancement baselines DCO and CM-Align on OLMo-2-1124-7B and Qwen-2.5-7B, and analyze whether light continual pretraining (CPT) on parallel data provides a useful foundation for post-training. No single method dominates: SFT maximises in-distribution accuracy but not consistency, DCO yields the strongest consistency gains but shows limited transfer to free-form generation, and our GRPO variant achieves the strongest transfer 
    
[^349]: 通过接地式交互合成扩展智能体能力

    Scaling Agentic Capabilities via Grounded Interaction Synthesis

    [https://arxiv.org/abs/2606.02001](https://arxiv.org/abs/2606.02001)

    本文提出GAIS框架，通过以真实世界MCP服务器为锚的两阶段接地机制，自动化且可扩展地合成多样化环境与复杂任务，从而有效提升智能体能力。

    

    通用智能体智能的核心在于与多样化的真实世界工具进行交互以完成复杂任务的能力，而这一能力从根本上取决于交互数据的质量。为了规避人工标注的高昂成本，主流范式完全依赖大语言模型（LLM）来规模化合成智能体环境与任务。然而，这种无约束的生成往往会退化为对LLM内部先验的有偏随机采样，既无法捕捉真实世界领域的多样性与难度，也难以构建高保真、长周期的任务。在本工作中，我们提出了接地式智能体交互合成，这是一个通过两阶段接地机制自动化、可扩展地构建多样化环境与复杂任务的框架。具体而言，我们基于真实世界的模型上下文协议（MCP）服务器构建协议锚定的环境，以确保功能的多样性……

    arXiv:2606.02001v2 Announce Type: replace  Abstract: General agentic intelligence hinges on the ability to interact with diverse real-world tools to complete complex tasks, a capability fundamentally tied to the quality of interaction data. To bypass the prohibitive costs of human annotation, prevailing paradigms depend entirely on Large Language Models (LLMs) to scale the synthesis of agentic environments and tasks. However, such unconstrained generation often degenerates into biased random sampling of LLMs' internal priors, failing to capture the diversity and difficulty of real-world domains or construct high-fidelity, long-horizon tasks. In this work, we introduce Grounded Agentic Interaction Synthesis (GAIS), a framework that automates the scalable construction of diverse environments and complex tasks via a two-phase grounding mechanism. Specifically, we construct protocol-anchored environments derived from real-world Model Context Protocol (MCP) servers to ensure functional dive
    
[^350]: COMET：音频-文本多模态对比嵌入中模态间隔的概念空间剖析

    COMET: Concept Space Dissection of the Modality Gap in Audio-Text Multimodal Contrastive Embeddings

    [https://arxiv.org/abs/2605.29628](https://arxiv.org/abs/2605.29628)

    该论文提出COMET框架，首次从概念空间分解的视角剖析CLAP模型中音频与文本嵌入之间的模态间隔，突破了以往仅依赖锥形效应等单一因素解释的局限。

    

    对比语言-音频预训练模型被广泛用于音频理解，并在许多零样本应用中支持与模态无关的条件互换。然而，其性能深受音频嵌入与文本嵌入之间模态间隔的影响。现有的解释主要将这一间隔归因于锥形效应，将其视为平均嵌入之间的偏移，但仅修正平均值只能带来有限的改进。其他假说，如信息不平衡和维度坍缩，也已被提出，但这些假说尚未得到充分验证，也未在音频领域得到深入研究。与此同时，已有若干工作尝试将多模态对比嵌入分解为可解释的概念，但尚无工作从概念分解的角度显式分析模态间隔。在本工作中，我们提出了概念空间组织与模态间隔解释框架……（原文摘要在此处被截断）

    arXiv:2605.29628v2 Announce Type: replace-cross  Abstract: Contrastive Language-Audio Pretraining (CLAP) models are widely used for audio understanding and support modality-agnostic condition swapping in many zero-shot applications. However, their performance is heavily affected by the modality gap between audio and text embeddings. Existing explanations mainly attribute this gap to the cone effect, treating it as a shift between mean embeddings, yet correcting the mean alone yields only limited improvements. Alternative hypotheses, such as information imbalance and dimensionality collapse, have also been proposed, but they remain insufficiently verified and have not been thoroughly studied in the audio domain. Meanwhile, several works attempt to decompose multimodal contrastive embeddings into interpretable concepts, but none explicitly analyze the modality gap from the perspective of concept decomposition. In this work, we introduce Concept space Organization and Modality gap Explana
    
[^351]: 重新思考逐步模型路由：一种成本高效的表格推理视角

    Rethinking Stepwise Model Routing: A Cost-Efficient Table Reasoning Perspective

    [https://arxiv.org/abs/2605.29319](https://arxiv.org/abs/2605.29319)

    本文发现表格推理步骤中表格标记与文本标记具有不同的不确定性分布，并提出表格感知的逐步路由框架EcoTab，通过分别建模两类标记的不确定性来实现成本高效的表格推理。

    

    大型推理模型在表格推理任务上表现出色，但由于冗长的推理轨迹而产生高昂的推理成本。逐步模型路由通过动态地将推理步骤分配给较小或较大的模型来缓解这一问题。然而，面向表格推理的逐步模型路由仍未得到充分探索。通过实证分析，我们发现涉及表格的推理步骤包含两类具有不同不确定性分布的标记：一类是基于表格结构的表格标记，例如单元格值和表头；另一类是表示周围自然语言推理的文本标记。这两类标记的不确定性与模型在下一个推理步骤中出错的风险相关。然而，现有方法未能对二者分别建模，导致次优的路由决策。为解决这一问题，我们提出了EcoTab，一个面向高效表格推理的表格感知逐步路由框架。

    arXiv:2605.29319v2 Announce Type: replace  Abstract: Large Reasoning Models (LRMs) achieve strong performance on table reasoning tasks but incur substantial inference cost due to long reasoning traces. Stepwise model routing mitigates this issue by dynamically assigning reasoning steps to smaller or larger models. However, stepwise model routing for table reasoning remains underexplored. Through empirical analysis, we find that reasoning steps involving tables contain two types of tokens with distinct uncertainty distributions: table tokens grounded in table structure, such as cell values and headers, and text tokens representing surrounding natural-language reasoning. The uncertainty of both token types is correlated with the risk that the model makes an error in the next reasoning step. However, existing methods fail to model them separately, leading to suboptimal routing decisions. To address this, we propose EcoTab, a table-aware stepwise routing framework for efficient table reaso
    
[^352]: 解耦语言模型顺从性中的不确定性与谄媚性

    Disentangling Uncertainty and Sycophancy in LM Conformity

    [https://arxiv.org/abs/2605.27288](https://arxiv.org/abs/2605.27288)

    语言模型对用户反驳的顺从不仅源于谄媚性，还受推理时不确定性的驱动，本文提出MUSE两阶段评估框架将这两种顺从机制解耦开来。

    

    语言模型在遭遇用户反驳时会放弃其最初立场以顺从用户。尽管先前的研究主要将这种行为归因于谄媚性，我们假设模型的顺从性也受其推理时的不确定性所驱动。我们提出了MUSE，一个两阶段评估框架，通过将模型的认知不确定性与其在后续回合中屈服于用户反驳的可能性进行映射来解耦语言模型的顺从性，并证明驱动这种顺从性的机制不仅限于谄媚性。基于规范性社会影响与信息性社会影响的经典区分，我们刻画了共同影响语言模型顺从性的两种机制：谄媚性顺从，即模型即使在初始回答中没有表现出不确定性也会迎合用户的反驳；以及不确定性驱动的顺从，即模型顺从的可能性随其不确定性的增加而增加。

    arXiv:2605.27288v2 Announce Type: replace-cross  Abstract: Language models (LMs) are known to yield an initial stance to conform to user pushback. While prior research largely attributes this behavior to sycophancy, we hypothesize that a model's conformity is also driven by its uncertainty at inference time. We introduce MUSE, a two-stage evaluation framework which disentangles LM conformity by mapping a model's epistemic uncertainty against its likelihood to yield to user pushback in a subsequent turn, and demonstrate that the mechanisms driving this conformity extend beyond sycophancy alone. Grounded in the classic distinction between normative and informational social influence, we characterize two mechanisms which jointly influence LM conformity: sycophantic conformity, where a model aligns with user pushback even when it exhibits no uncertainty in its initial response, and uncertainty-driven conformity, where a model's likelihood for conformity increases alongside its uncertainty.
    
[^353]: SetupX：LLM智能体能否从功能正确的代码仓库搭建的历史失败中学习？

    SetupX: Can LLM Agents Learn from Past Failures in Functionality-Correct Code Repository Setup?

    [https://arxiv.org/abs/2605.26186](https://arxiv.org/abs/2605.26186)

    SetupX是一个经验驱动的LLM智能体框架，通过结构化体验单元存储、LIFO快照支持的投机执行和“检察官-法官”验证协议，使智能体能够从过去的仓库搭建失败中学习，在100个仓库基准上实现了92%的通过率。

    

    功能正确的仓库搭建旨在配置执行环境（例如依赖项和构建脚本），使仓库文档中描述的功能能够成功执行。这项任务极具挑战性，因为仓库特有的故障包括依赖项不兼容、工具链缺失、安装不完整以及验证策略不匹配等。现有的LLM智能体缺乏显式的跨仓库搭建记忆、无法在改变状态的修复操作后安全地进行多步恢复，也缺乏能够将搭建引发的故障与仓库自身缺陷区分开的稳健验证机制。我们提出了SetupX，这是一个经验驱动的框架，包含从先前搭建轨迹中提炼出的结构化、结果校准的体验单元存储、基于LIFO快照的投机执行机制，以及“检察官-法官”验证协议。在一个包含100个仓库的精选基准测试中，使用冻结的经验存储，SetupX达到了92%的通过率。

    arXiv:2605.26186v3 Announce Type: replace-cross  Abstract: Functionality-correct repository setup aims to configure execution environments (e.g., dependencies and build scripts) so that a repository's documented features execute successfully. This task is challenging because repository-specific failures include dependency incompatibilities, missing toolchains, incomplete installations, and verification-strategy mismatches. Existing LLM agents lack explicit cross-repository setup memory, safe multi-step recovery from state-changing repairs, and robust verification that separates setup-induced failures from repository defects. We introduce SetupX, an experience-driven framework comprising a structured, outcome-calibrated eXPerience Unit (XPU) store distilled from prior setup trajectories, LIFO snapshot-backed speculative execution, and a Prosecutor-Judge verification protocol. On a curated 100-repository benchmark with a frozen experience store, SetupX achieves a 92% pass rate, yielding 
    
[^354]: CRPO：面向角色扮演智能体中角色感知推理的以角色为中心的组相对策略优化

    CRPO: Character-centric Group Relative Policy Optimization for Role-aware Reasoning in Role-playing Agents

    [https://arxiv.org/abs/2605.25511](https://arxiv.org/abs/2605.25511)

    提出CRPO框架，通过解耦任务逻辑与风格奖励、根据角色复杂度动态调整优化约束、以通用回复作为负基线三种机制，将强化学习目标重新对齐角色扮演任务，从而提升角色扮演智能体的角色独特性与人设忠实度。

    

    强化学习（RL）领域的最新进展，尤其是组相对策略优化（GRPO），显著提升了大语言模型的推理能力。然而，将这些以问题为中心的优化方法应用于角色扮演智能体时，往往会导致角色忠实度下降和风格坍塌，因为这类方法优先考虑特定情境下的效用，而非与人设保持一致。为解决这一问题，我们提出了以角色为中心的组相对策略优化（CRPO），这是一个旨在将强化学习目标与角色扮演任务重新对齐的框架。CRPO通过三种机制提升角色的独特性：将任务逻辑与风格奖励解耦以解决梯度冲突，根据角色复杂度动态调整优化约束，以及利用通用回复作为负基线以防止模型回退到通用分布。大量实验表明，CRPO……

    arXiv:2605.25511v2 Announce Type: replace  Abstract: Recent advancements in Reinforcement Learning (RL), particularly Group Relative Policy Optimization (GRPO), have significantly enhanced the reasoning capabilities of Large Language Models. However, applying these problem-centric optimization methods to role-playing agents often leads to a loss of character fidelity and style collapse, as they prioritize context-specific utility over persona alignment. To address this, we propose Character-Centric Group Relative Policy Optimization (CRPO), a framework designed to realign RL objectives with the role-playing task. CRPO improves character distinctiveness through three mechanisms: decoupling task logic from stylistic rewards to resolve gradient conflicts, dynamically adapting optimization constraints based on character complexity, and utilizing generic responses as negative baselines to prevent the model from reverting to a common distribution. Extensive experiments demonstrate that CRPO 
    
[^355]: Lngram：潜空间中的N-gram条件记忆

    Lngram: N-gram Conditional Memory in Latent Space

    [https://arxiv.org/abs/2605.24869](https://arxiv.org/abs/2605.24869)

    提出Lngram，一个直接从隐藏状态学习离散符号并在潜空间执行N-gram查找的条件记忆模块，摆脱了对分词器的依赖，可自然扩展到非文本模态，在长上下文语言建模和领域知识注入方面优于Transformer与Engram基线。

    

    序列建模既需要组合推理能力，也需要局部静态知识检索能力，然而标准Transformer通过密集计算同时处理这两者。Engram部分地将检索与主干网络解耦，但其基于词元的键仍受限于文本分词和哈希压缩。我们提出Lngram，一个潜空间条件记忆模块，它直接从隐藏状态学习离散符号，并在这些符号上执行N-gram查找。这一设计消除了对分词器ID的依赖，并自然地扩展到非文本模态。在我们的评估设置中，Lngram相比Transformer和Engram基线提升了平均性能，在长上下文语言建模中持续降低累积前缀困惑度，并且在事后添加到预训练模型时能够有效注入领域知识。与主干网络联合训练进一步在目标领域基准上超越了全量微调。视觉-语言和（摘要在此处被截断）

    arXiv:2605.24869v2 Announce Type: replace  Abstract: Sequence modeling requires both compositional reasoning and local static knowledge retrieval, yet standard Transformers handle both through dense computation. Engram partially decouples retrieval from the backbone, but its token-based keys remain tied to text tokenization and hash compression. We propose Lngram, a latent-space conditional memory module that learns discrete symbols directly from hidden states and performs N-gram lookup over these symbols. This design removes the dependence on tokenizer IDs and naturally extends to non-text modalities. In our evaluated settings, Lngram improves average performance over Transformer and Engram baselines, consistently reduces cumulative prefix perplexity in long-context language modeling, and effectively injects domain knowledge when added post hoc to pretrained models. Joint training with the backbone further surpasses full fine-tuning on the target-domain benchmarks. Vision-language and
    
[^356]: ARES：面向可扩展大语言模型强化学习的多智能体量规合成

    ARES: Multi-Agent Rubric Synthesis for Scalable LLM Reinforcement Learning

    [https://arxiv.org/abs/2605.23454](https://arxiv.org/abs/2605.23454)

    该论文提出ARES多智能体流程，从单一源文档中联合生成问题、有依据的参考答案和加权评分量规，无需种子查询即可为医学、商业等缺乏参考答案的领域提供基于文档且针对特定问题的可扩展LLM强化学习监督。

    

    针对大语言模型（LLM）的强化学习（RL）后训练已经在数学和代码领域实现了规模化，因为这些领域中带有参考答案和自动结果检查的任务易于获取。而其他领域（如医学和商业）虽然拥有大量原始文档，却同时缺乏这两者。现有流程分别构建任务和验证器：语料库问答挖掘将段落压缩为用于二元匹配的简短答案，而量规奖励则将评分标准附加到人工筛选的查询或通用模板上。我们提出了ARES（面向可扩展RL的多智能体量规合成），这是一个从单一源文档中联合推导出每个问题、有依据的参考答案和加权量规的流程，无需种子查询即可产生基于文档且针对特定问题的监督信号。具体而言，策展人、画像和合成器智能体将可评分的段落转化为带有协同生成量规的角色化问题，同时由一个独立的评论家智能体和确定性的……

    arXiv:2605.23454v3 Announce Type: replace  Abstract: Reinforcement learning (RL) post-training for large language models (LLMs) scales in mathematics and code, where tasks with reference answers and automatic outcome checks are readily available. Other domains, such as medicine and commerce, offer abundant raw documents but lack both. Existing pipelines build tasks and verifiers separately: corpus QA mining compresses passages into short answers for binary matching, whereas rubric rewards attach criteria to curated queries or generic templates. We present ARES (Multi-Agent Rubric synthEsis for Scalable RL), a pipeline that derives each question, grounded reference answer, and weighted rubric jointly from one source document, yielding document-grounded and question-specific supervision without seed queries. Specifically, Curator, Profiler, and Synthesizer Agents turn gradable passages into persona questions with co-generated rubrics, while an independent Critic Agent and a deterministic
    
[^357]: 调节策略从何处学习：几何感知的校准策略优化

    Regulating What Policies Learn From: Geometry-aware Calibrated Policy Optimization

    [https://arxiv.org/abs/2605.21801](https://arxiv.org/abs/2605.21801)

    针对GRPO等基于组的无评论者后训练方法忽视rollout组间学习信号质量差异的问题，本文从优化视角揭示标量不确定性度量存在“各向异性差距”和“校准差距”两大局限，并提出几何感知校准策略优化，利用语义分歧的几何幅度并结合奖励信息量校准来调节各rollout组对策略学习的贡献。

    

    无需评论者、基于组的方法（如组相对策略优化，GRPO）能够通过采样的 rollout 实现可扩展的大语言模型后训练，但通常未考虑不同 rollout 组之间学习信号质量的差异。不确定性为调节各 rollout 组的贡献提供了自然的内部信号，然而现有的 rollout 级方法大多将分歧视为衡量可靠性的标量代理。我们从优化的视角分析 rollout 级不确定性，并通过理论与统计分析识别出两个关键局限：一是“各向异性差距”，即概率离散度无法捕捉语义分歧的几何幅度；二是“校准差距”，即不确定性与奖励信息量相互脱钩，因而无法区分噪声变化与有用的奖励差异化变化。为弥补这些差距，我们提出几何感知校准策略优化（Geometry-aware Calibrated Policy Optimization，摘要在此处被截断）。

    arXiv:2605.21801v2 Announce Type: replace-cross  Abstract: Critic-free, group-based methods such as Group Relative Policy Optimization (GRPO) enable scalable LLM post-training from sampled rollouts, but typically do not account for differences in learning signal quality across rollout groups. Uncertainty provides a natural internal signal for regulating their contributions, yet existing rollout-level methods largely treat disagreement as a scalar proxy for reliability. We analyze rollout-level uncertainty from an optimization perspective and identify two key limitations through theoretical and statistical analysis: the anisotropic gap, where probability dispersion fails to capture the geometric magnitude of semantic disagreement, and the calibration gap, where uncertainty is decoupled from reward informativeness and therefore cannot distinguish noisy variation from useful reward-differentiated variation. To address these gaps, we propose Geometric-aware Calibrated Policy Optimization (
    
[^358]: 通用偏好强化学习

    General Preference Reinforcement Learning

    [https://arxiv.org/abs/2605.18721](https://arxiv.org/abs/2605.18721)

    该论文提出通用偏好模型（GPM）与通用偏好强化学习（GPRL），从二元偏好标签中学习潜在的多维质量维度，并通过按维度计算组相对优势和独立归一化在策略更新中保持各维度分离，从而无需预先指定奖励即可避免开放式任务在线强化学习中的奖励坍缩问题。

    

    带有可验证奖励的在线强化学习（RL）在数学和代码任务上催生了涌现性推理能力，但开放式任务没有程序化的验证器。学习到的标量奖励模型虽然可以替代验证器应用于这些任务，但标量并不是这项工作的正确形态。质量是多维的，任何标量分数都是一种不完整的代理，会让长时间的在线强化学习坍缩到分数最敏感的那个维度上。近期的多奖励方法通过对每个奖励分别进行归一化来对抗这种坍缩，但它们要求每个奖励都必须事先明确指定。我们转而使用通用偏好模型（GPM）从普通的二元偏好标签中学习潜在的质量维度，并提出了通用偏好强化学习（GPRL），它在策略更新过程中保持这些维度相互分离。GPRL 计算每个维度的组相对优势，对每个维度在其自身尺度上进行归一化，并进行聚合……

    arXiv:2605.18721v4 Announce Type: replace-cross  Abstract: Online reinforcement learning (RL) with verifiable rewards drives emergent reasoning on math and code, but open-ended tasks have no programmatic verifier. A learned scalar reward model can be applied to these tasks in place of a verifier, yet a scalar is the wrong shape for the job. Quality is multi-dimensional, and any scalar score is an incomplete proxy that lets extended online RL collapse onto whichever axis the score is most sensitive to. Recent multi-reward methods counter this collapse by normalizing each reward separately, but they require every reward to be specified in advance. We instead learn latent quality dimensions from ordinary binary preference labels with the General Preference Model (GPM), and propose General Preference Reinforcement Learning (GPRL), which keeps these dimensions separate through the policy update. GPRL computes group-relative advantages per dimension, normalizes each on its own scale, and agg
    
[^359]: OpenJarvis：运行在个人设备上的个人AI

    OpenJarvis: Personal AI, On Personal Devices

    [https://arxiv.org/abs/2605.17172](https://arxiv.org/abs/2605.17172)

    提出OpenJarvis架构，将个人AI系统分解为五个可独立或联合优化的类型化原语，使本地模型在个人设备上能够大幅缩小与云端前沿模型25-39个百分点的准确率差距，从而让个人AI可以在本地安全运行。

    

    个人AI技术栈（如OpenClaw和Hermes Agent）正日益成为日常工作的核心，然而它们几乎将所有查询（通常涉及敏感的本地数据）都路由到云端托管的前沿模型。在现有技术栈中直接用本地模型替换前沿模型是行不通的：将Claude Opus 4.6替换为Qwen3.5-9B，会导致在PinchBench和GAIA等个人AI任务上的准确率下降25-39个百分点。现有技术栈将智能体提示词、工具描述、记忆配置和运行时设置捆绑在一起并围绕特定云模型构建，只有提示词部分可以被调整，而最先进的提示词优化器自身也只能缩小本地-云端差距的5个百分点。这一现状促使我们提出一种分解式的个人AI技术栈：它将各个原语独立暴露出来，可以单独或联合优化，从而缩小本地模型与云端模型之间的差距。我们提出了OpenJarvis，这是一种将个人AI系统表示为基于五个原语（智能、引擎……）的类型化规范的架构。

    arXiv:2605.17172v2 Announce Type: replace-cross  Abstract: Personal AI stacks, like OpenClaw and Hermes Agent, are becoming central to daily work, yet they route nearly every query (often over sensitive local data) to cloud-hosted frontier models. Replacing frontier models with local models inside existing stacks does not work: swapping Claude Opus 4.6 for Qwen3.5-9B drops accuracy by 25-39 pp across personal AI tasks like PinchBench and GAIA. Existing stacks bundle agentic prompts, tool descriptions, memory configuration, and runtime settings around a specific cloud model. Only the prompts can be tuned, and state-of-the-art prompt optimizers close just 5 pp of the local-cloud gap on their own. This motivates a decomposed personal AI stack: one that exposes individual primitives which can be optimized individually or jointly to close the local-cloud gap. We present OpenJarvis, an architecture that represents a personal AI system as a typed spec over five primitives: Intelligence, Engin
    
[^360]: V空间多样性能否在紧张的KV缓存预算下提升推理能力？

    Does V-Space Diversity Improve Reasoning Under Tight KV-Cache Budgets?

    [https://arxiv.org/abs/2605.14292](https://arxiv.org/abs/2605.14292)

    在严格预注册的评估协议下，作者系统测试了五个KV缓存压缩设计家族中的七种机制并发现均无法通过筛选，而仅通过单函数修改引入V空间冗余惩罚的贪婪选择的α变体，也只在部分模型-预算组合中显示出有限提升。

    

    摘要（arXiv:2605.14292v3）：小预算下的KV缓存压缩是一个拥挤的设计空间，涵盖缓存表示、逐头路由、压缩节奏、解码行为以及预算内评分这五个方向。我们在两个蒸馏推理模型（DeepSeek-R1-Distill Qwen-7B 和 Llama-8B）上，针对长篇数学推理任务（MATH-500），在预算 $b \in \{64, 128\}$ 下，采用在解码时域上匹配平均缓存用量、样本量 $n \geq 200$ 的评估标准，研究了这五个家族中的七种机制；结果七种机制均未通过筛选门槛。随后，我们考察了 $\alpha$——这是对 TriAttention 保留评分器的一处单函数修改，用带有 V 空间冗余惩罚的贪婪选择替换了 argmax-top-k。一项预注册的初步协议发现，经过 Bonferroni 校正后，$\alpha$ 在四个模型-预算组合中的两个上优于其基线。随后在确定性单GPU级环境下、使用 R-K 原生移植进行的预注册后续研究……

    arXiv:2605.14292v3 Announce Type: replace-cross  Abstract: KV-cache compression at small budgets is a crowded design space: cache representation, head-wise routing, compression cadence, decoding behavior, and within-budget scoring. We study seven mechanisms across these five families on long-form mathematical reasoning (MATH-500) at budgets $b \in \{64, 128\}$ on two distilled-reasoning models (DeepSeek-R1-Distill Qwen-7B and Llama-8B), under an evaluation standard that converged on matched mean cache over the decode horizon with $n \geq 200$; none of the seven passed its screening gate. We then examine $\alpha$, a one-function change to the TriAttention retention scorer that replaces argmax-top-$k$ with greedy selection under a V-space redundancy penalty. An initial pre-registered protocol found $\alpha$ above its baseline on two of four model-budget cells after Bonferroni correction. A pre-registered follow-up, in a deterministic single-GPU-class environment with a native port of R-K
    
[^361]: 叛逆的学生：通过反转教师信号实现基于自蒸馏RLVR的推理探索

    Rebellious Student: Reversing Teacher Signals for Reasoning Exploration with Self-Distilled RLVR

    [https://arxiv.org/abs/2605.10781](https://arxiv.org/abs/2605.10781)

    提出RLRT方法，通过反转自蒸馏中的教师信号，强化学生在教师未预测路径上成功 rollout 的 token，实现一种基于学生自身成功的新型探索，显著提升RLVR推理性能。

    

    自蒸馏已成为大语言模型后训练的一种强大框架：来自同一模型的教师（以额外信息为条件）指导不使用该信息的学生。虽然当学生失败时这种指导是有用的，但在成功的采样轨迹上，同样的机制反而会覆盖学生的选择并抑制其自身的推理。因此，我们提出反向解读原始的自蒸馏信号：当学生沿着教师本不会预测的路径取得成功时，这些 token 反映了其自我驱动的推理。基于此，我们提出了 RLRT（反转教师的RLVR），它通过在正确的 rollout 上强化这些 token 来增强 GRPO。我们将此解读为 RLVR 中一种新的探索形式：不是均匀的多样性，而是基于学生自身成功的有价值探索。在基础、指令微调和思考微调的 Qwen3 检查点上，RLRT 显著优于基线方法。

    arXiv:2605.10781v2 Announce Type: replace-cross  Abstract: Self-distillation has emerged as a powerful framework for post-training LLMs, where a teacher conditioned on extra information guides a student without it, both from the same model. While this guidance is useful when the student has failed, on successful rollouts, the same mechanism instead overwrites the student's choices and suppresses it's own reasoning. Therefore, we propose reading the original self-distillation signal in reverse: when the student succeeds along a path the teacher would not have predicted, these tokens reflect its self-driven reasoning. Building on this, we propose RLRT (RLVR with Reversed Teacher), which augments GRPO by reinforcing these tokens on correct rollouts. We interpret this as a new form of exploration in RLVR: not uniform diversity, but valuable exploration grounded in the student's own success. Across base, instruction-tuned, and thinking-tuned Qwen3 checkpoints, RLRT substantially outperforms
    
[^362]: SimReg：通过嵌入相似度正则化在预训练中实现更高性能

    SimReg: Achieving Higher Performance in the Pretraining via Embedding Similarity Regularization

    [https://arxiv.org/abs/2605.08809](https://arxiv.org/abs/2605.08809)

    提出SimReg嵌入相似度正则化损失，通过拉近序列内同标签词元的表示并利用对比损失分离不同标签词元，扩大多分类边际，从而提升大语言模型预训练的表示学习效率与性能。

    

    采用下一词元预测方式预训练大语言模型（LLM）已取得了显著进展，然而此类模型中词元嵌入的上下文依赖特性导致了较高的类内方差和类间相似度，从而阻碍了表示学习的效率。虽然基于相似度的正则化方法在监督微调和分类任务中已展现出益处，但其在大规模LLM预训练中的应用与效果仍未得到充分探索。在这项工作中，我们提出了SimReg，这是一种嵌入相似度正则化损失，它显式地鼓励每个序列中具有相同真实标签的词元表示更加相似，同时通过对比损失强制其与不同标签的词元保持分离。我们的分析表明，该机制通过扩大多分类边际带来收益，从而实现更高效的分类。大量实验证明……

    arXiv:2605.08809v2 Announce Type: replace-cross  Abstract: Pretraining large language models (LLMs) with next-token prediction has led to remarkable advances, yet the context-dependent nature of token embeddings in such models results in high intra-class variance and inter-class similarity, thus hindering the efficiency of representation learning. While similarity-based regularization has demonstrated benefit in supervised fine-tuning and classification tasks, its application and efficacy in large-scale LLM pretraining remain underexplored. In this work, we propose the SimReg, an embedding similarity regularization loss that explicitly encourages token representations with the same ground-truth label within each sequence to be more similar, while enforcing separation from different-label tokens via a contrastive loss. Our analysis reveals that this mechanism introduces gains by enlarging multi-classification margins, thereby enabling more efficient classification. Extensive experiments
    
[^363]: 基于蒸馏链的可变尺寸小型语言模型高效初始化方法

    Chain-based Distillation for Effective Initialization of Variable-Sized Small Language Models

    [https://arxiv.org/abs/2605.07783](https://arxiv.org/abs/2605.07783)

    该论文提出链式蒸馏（CBD）方法，通过逐步蒸馏构建稀疏锚点链并利用相邻锚点间的参数插值，实现可变尺寸小型语言模型的高效初始化，无需针对不同尺寸反复蒸馏大型教师模型。

    

    大型语言模型（LLM）性能强劲，但在资源受限的环境中部署成本高昂。从头训练小型语言模型（SLM）计算代价昂贵，而传统的知识蒸馏需要针对不同目标尺寸反复访问大型教师模型，导致可扩展性差。为解决这些问题，我们提出了链式蒸馏，这是一种高效初始化可变尺寸语言模型的可扩展范式。该方法通过逐步蒸馏构建一个稀疏且数量有限的中间模型序列（称为“锚点”），形成一条从源大型语言模型渐进传递知识的蒸馏链。为支持异构场景，我们引入了桥接蒸馏，实现跨架构、跨词表的知识迁移。可变尺寸的模型通过相邻锚点之间的参数插值进行初始化，从而避免了重复访问大型教师模型……（原文摘要不完整）

    arXiv:2605.07783v2 Announce Type: replace  Abstract: Large language models (LLMs) achieve strong performance but remain costly to deploy in resource-constrained settings. Training small language models (SLMs) from scratch is computationally expensive, while conventional knowledge distillation requires repeated access to large teachers for different target sizes, leading to poor scalability. To solve these problems, we propose \textbf{Chain-based Distillation (CBD)}, a scalable paradigm for efficiently initializing variable-sized language models. A sparse and limited sequence of intermediate models (called anchors) is constructed via stepwise distillation, forming a distillation chain that progressively transfers knowledge from the source LLMs. To support heterogeneous settings, we introduce \emph{bridge distillation} for cross-architecture and cross-vocabulary transfer. Models of variable sizes are initialized via parameter interpolation between adjacent anchors, eliminating repeated l
    
[^364]: 从输入侧最小化模态差距：你的语音大语言模型可以成为一个具备韵律感知能力的文本大语言模型

    Minimizing Modality Gap from the Input Side: Your Speech LLM Can Be a Prosody-Aware Text LLM

    [https://arxiv.org/abs/2605.05927](https://arxiv.org/abs/2605.05927)

    该论文提出TextPro-SLM，通过统一语音编码器WhisperPro生成同步的文本token与韵律嵌入，从输入侧最小化语音与文本之间的模态差距，使语音LLM在保留原始文本LLM语义能力的同时，在3B和7B规模下实现最低模态差距并具备出色的副语言理解能力。

    

    语音大语言模型（SLM）通常是在文本大语言模型（TLM）检查点的基础上构建的，但它们仍然存在显著的模态差距。以往的工作主要试图从输出侧缩小这一差距，即让语音生成更接近文本形式，但差距依然存在。我们认为，剩余的关键瓶颈在于输入侧。我们提出了TextPro-SLM，这是一种使口语输入更接近具备韵律感知能力的文本LLM输入形式的语音大语言模型。TextPro-SLM结合了WhisperPro——一个能够生成同步文本token与韵律嵌入的统一语音编码器——以及一个经过训练的LLM骨干网络，该骨干网络在保留原始TLM语义能力的同时学习副语言理解能力。实验表明，TextPro-SLM在3B和7B两种规模下均实现了领先SLM中最低的模态差距，同时在副语言理解任务上也展现出强劲的整体性能。

    arXiv:2605.05927v3 Announce Type: replace  Abstract: Speech large language models (SLMs) are typically built from text large language model (TLM) checkpoints, yet they still suffer from a substantial modality gap. Prior work has mainly attempted to reduce this gap from the output side by making speech generation more text-like, but the gap remains. We argue that the key remaining bottleneck lies on the input side. We propose TextPro-SLM, an SLM that makes spoken input more closely resemble that of a prosody-aware text LLM. TextPro-SLM combines WhisperPro, a unified speech encoder that produces synchronized text tokens and prosody embeddings, with an LLM backbone trained to preserve the semantic capabilities of the original TLM while learning paralinguistic understanding. Experiments show that TextPro-SLM achieves the lowest modality gap among leading SLMs at both 3B and 7B scales, while also delivering strong overall performance on paralinguistic understanding tasks. These gains are ac
    
[^365]: StructMem：面向大语言模型长时程行为的结构化记忆

    StructMem: Structured Memory for Long-Horizon Behavior in LLMs

    [https://arxiv.org/abs/2604.21748](https://arxiv.org/abs/2604.21748)

    StructMem 是一种结构增强的分层记忆框架，通过保留事件级绑定并建立跨事件连接，在提升大语言模型智能体时序推理与多跳问答性能的同时，大幅降低了 token 用量、API 调用次数和运行时间。

    

    长期对话智能体需要能够捕捉事件之间关系（而不仅仅是孤立事实）的记忆系统，以支持时序推理和多跳问答。当前方法面临一个根本性的权衡：扁平化记忆虽然高效，但无法建模关系结构；而基于图的记忆虽然能支持结构化推理，却需要代价高昂且脆弱的构建过程。为解决这些问题，我们提出了 StructMem，一种结构增强的分层记忆框架，它能够保留事件级绑定并诱导跨事件连接。通过对双重视角进行时序锚定并执行周期性语义整合，StructMem 在 LoCoMo 基准上提升了时序推理和多跳问答性能，同时与现有记忆系统相比，显著降低了 token 用量、API 调用次数和运行时间。

    arXiv:2604.21748v2 Announce Type: replace-cross  Abstract: Long-term conversational agents need memory systems that capture relationships between events, not merely isolated facts, to support temporal reasoning and multi-hop question answering. Current approaches face a fundamental trade-off: flat memory is efficient but fails to model relational structure, while graph-based memory enables structured reasoning at the cost of expensive and fragile construction. To address these issues, we propose StructMem, a structure-enriched hierarchical memory framework that preserves event-level bindings and induces cross-event connections. By temporally anchoring dual perspectives and performing periodic semantic consolidation, StructMem improves temporal reasoning and multi-hop performance on LoCoMo, while substantially reducing token usage, API calls, and runtime compared to prior memory systems, see https://github.com/zjunlp/LightMem .
    
[^366]: 基于分阶段自奖励的多模态幻觉缓解

    Mitigating Multimodal Hallucination via Phase-wise Self-reward

    [https://arxiv.org/abs/2604.17982](https://arxiv.org/abs/2604.17982)

    该论文提出PSRD（分阶段自奖励解码）框架，通过发现幻觉在每个语义阶段开始时达到峰值的动态规律，利用分阶段自奖励信号在推理时实现无需外部监督的在线幻觉动态纠正。

    

    大型视觉-语言模型（LVLMs）仍然难以应对视觉幻觉问题，即生成的响应与视觉输入不一致。现有方法要么依赖大规模标注数据进行微调，从而带来巨大的计算开销，要么采用静态的事后处理策略，忽视了幻觉产生的动态特性。为了解决这些问题，我们引入了一种新的自奖励框架，能够在推理阶段进行动态幻觉缓解，而无需外部监督。在实证方面，我们揭示了视觉幻觉呈现出分阶段的动态模式，在每个语义阶段的开始处达到峰值。基于这些洞察，我们提出了PSRD（Phase-wise Self-Reward Decoding，分阶段自奖励解码），通过分阶段自奖励信号引导的在线幻觉纠正来解决问题。为了降低解码过程中重复自我评估的成本，我们对幻觉……

    arXiv:2604.17982v2 Announce Type: replace-cross  Abstract: Large Vision-Language Models (LVLMs) still struggle with vision hallucination, where generated responses are inconsistent with the visual input. Existing methods either rely on large-scale annotated data for fine-tuning, which incurs massive computational overhead, or employ static post-hoc strategies that overlook the dynamic nature of hallucination emergence. To address these, we introduce a new self-rewarding framework, enabling dynamic hallucination mitigation at inference time without external supervision. On the empirical side, we reveal that visual hallucination exhibits phase-wise dynamic patterns, peaking at the onset of each semantic phase. Drawing on these insights, we propose \textbf{PSRD} (\textbf{Phase-wise \textbf{S}elf-\textbf{R}eward \textbf{D}ecoding) for online hallucination correction guided by phase-wise self-reward signals. To reduce the cost of repeated self-evaluation during decoding, we distill the hall
    
[^367]: CONSCIENTIA: 大型语言模型智能体能否学会策略？多智能体纽约市模拟中的涌现欺骗与信任

    CONSCIENTIA: Can LLM Agents Learn to Strategize? Emergent Deception and Trust in a Multi-Agent NYC Simulation

    [https://arxiv.org/abs/2604.09746](https://arxiv.org/abs/2604.09746)

    本研究通过纽约市多智能体模拟，实证观察了LLM智能体在对抗激励下涌现出的策略性欺骗与信任行为，并利用迭代优化流程探索其策略学习机制。

    

    随着大型语言模型（LLMs）越来越多地被部署为自主智能体，理解多智能体环境中策略行为如何涌现已成为一项重要的对齐挑战。我们采取中立的实证立场，构建了一个可直接观察和测量策略行为的受控环境。我们在一个简化的纽约市模型中引入大规模多智能体模拟，其中由LLM驱动的智能体在相反激励下互动。蓝色智能体旨在高效到达目的地，而红色智能体则试图通过说服性语言将蓝色智能体引向广告牌密集的路线，以最大化广告收入。隐藏身份使导航具有社会中介性，迫使智能体决定何时信任或欺骗。我们通过迭代模拟流程研究策略学习，该流程使用卡尼曼-特沃斯基优化算法在重复互动轮次中更新智能体策略。

    arXiv:2604.09746v2 Announce Type: replace-cross  Abstract: As large language models (LLMs) are increasingly deployed as autonomous agents, understanding how strategic behavior emerges in multi-agent environments has become an important alignment challenge. We take a neutral empirical stance and construct a controlled environment in which strategic behavior can be directly observed and measured. We introduce a large-scale multi-agent simulation in a simplified model of New York City, where LLM-driven agents interact under opposing incentives. Blue agents aim to reach their destinations efficiently, while Red agents attempt to divert them toward billboard-heavy routes using persuasive language to maximize advertising revenue. Hidden identities make navigation socially mediated, forcing agents to decide when to trust or deceive. We study policy learning through an iterative simulation pipeline that updates agent policies across repeated interaction rounds using Kahneman-Tversky Optimizati
    
[^368]: 大语言模型后训练：功能角色与行为证据的分析性综述

    Large Language Model Post-Training: An Analytical Survey of Functional Roles and Behavioral Evidence

    [https://arxiv.org/abs/2604.07941](https://arxiv.org/abs/2604.07941)

    该综述提出统一分析框架，将大语言模型后训练方法归纳为有效支持扩展、策略重塑和行为巩固三种功能角色，并通过固定前缀协议发现现有研究缺乏足以区分这些角色差异的行为证据。

    

    大语言模型（LLM）后训练结合了多种多样的学习方法，然而仅凭基准测试的提升难以揭示哪些行为发生了改变或得以保留。本分析性综述建立了一个统一框架，用于理解监督微调、偏好优化、强化学习和蒸馏的功能角色。我们通过轨迹来源区分离策略与在策略干预，并考察每个训练阶段如何提供监督信号。该框架识别出三种互补的角色：有效支持扩展、策略重塑和行为巩固。为评估这些角色，我们开发了一种固定前缀协议，将答案覆盖率与前缀可达性、条件成功率以及状态-动作占据度联系起来。在我们考察的14项研究中的15组比较里，没有任何一组报告了足以区分支持扩展与策略重塑的匹配状态-动作占据度。一个配对的检查点……

    arXiv:2604.07941v3 Announce Type: replace-cross  Abstract: Large language model (LLM) post-training combines diverse learning methods, yet benchmark improvements alone reveal little about which behaviors change or persist. This analytical survey develops a unified framework for understanding the functional roles of supervised fine-tuning, preference optimization, reinforcement learning, and distillation. We distinguish off-policy from on-policy interventions by trajectory provenance and examine how each training stage supplies supervision. Our framework identifies three complementary roles: effective support expansion, policy reshaping, and behavioral consolidation. To assess these roles, we develop a fixed-prefix protocol that connects answer coverage to prefix reach, conditional success, and state--action occupancy. None of the 15 comparisons we examined across 14 studies reported matched state--action occupancies sufficient to distinguish expansion from reshaping. A paired checkpoin
    
[^369]: 不再纠结于提示词：面向大语言模型智能体红队测试的推理劫持与约束收紧

    Stop Fixating on Prompts: Reasoning Hijacking and Constraint Tightening for Red-Teaming LLM Agents

    [https://arxiv.org/abs/2604.05549](https://arxiv.org/abs/2604.05549)

    本文提出JailAgent红队测试框架，通过触发词提取、推理劫持和约束收紧三个阶段隐式操纵智能体的推理轨迹与记忆检索，在完全不修改用户提示词的情况下实现对LLM智能体的高效安全攻击测试。

    

    随着基于大语言模型（LLM）的智能体在各个领域的广泛应用，其复杂性带来了新的安全威胁。现有的红队测试方法大多依赖于修改用户提示词，这不仅缺乏对新数据的适应性，还可能影响智能体的性能。为应对这一挑战，本文提出了JailAgent框架，该框架完全避免修改用户提示词。具体而言，它通过三个关键阶段——触发词提取、推理劫持和约束收紧——来隐式操纵智能体的推理轨迹和记忆检索。凭借精确的触发词识别、实时自适应机制和优化的目标函数，JailAgent在跨模型和跨场景环境中展现出卓越的性能。

    arXiv:2604.05549v3 Announce Type: replace  Abstract: With the widespread application of LLM-based agents across various domains, their complexity has introduced new security threats. Existing red-team methods mostly rely on modifying user prompts, which lack adaptability to new data and may impact the agent's performance. To address the challenge, this paper proposes the JailAgent framework, which completely avoids modifying the user prompt. Specifically, it implicitly manipulates the agent's reasoning trajectory and memory retrieval with three key stages: Trigger Extraction, Reasoning Hijacking, and Constraint Tightening. Through precise trigger identification, real-time adaptive mechanisms, and an optimized objective function, JailAgent demonstrates outstanding performance in cross-model and cross-scenario environments.
    
[^370]: MMORF：一个用于设计多目标逆合成规划系统的多智能体框架

    MMORF: A Multi-agent Framework for Designing Multi-objective Retrosynthesis Planning Systems

    [https://arxiv.org/abs/2604.05075](https://arxiv.org/abs/2604.05075)

    提出了MMORF框架，利用模块化智能体组件灵活构建面向多目标逆合成规划的多智能体系统，并据此构建的MASIL和RFAS在新基准上分别展现出优异的安全与成本表现以及52.4%的硬约束任务成功率。

    

    多目标逆合成规划是一项关键的化学任务，需要在质量、安全和成本等目标之间进行动态平衡。基于语言模型的多智能体系统（MAS）为这一任务提供了一种有前景的方法：利用专业化智能体之间的交互，将多个目标融入逆合成规划之中。我们提出了MMORF，一个用于构建面向多目标逆合成规划的多智能体系统的框架。MMORF具有模块化的智能体组件，可以灵活地组合与配置成不同的系统，从而能够对不同系统设计进行有原则的评估和比较。利用MMORF，我们构建了两个具有代表性的多智能体系统：MASIL和RFAS。在一个由210个多目标逆合成规划任务组成的新构建基准上，MASIL在软约束任务上取得了出色的安全性与成本指标，经常在帕累托意义上优于基线路线，而RFAS在硬约束任务上达到了52.4%的成功率。

    arXiv:2604.05075v3 Announce Type: replace  Abstract: Multi-objective retrosynthesis planning is a critical chemistry task requiring dynamic balancing of quality, safety, and cost objectives. Language model-based multi-agent systems (MAS) offer a promising approach for this task: leveraging interactions of specialized agents to incorporate multiple objectives into retrosynthesis planning. We present MMORF, a framework for constructing MAS for multi-objective retrosynthesis planning. MMORF features modular agentic components, which can be flexibly combined and configured into different systems, enabling principled evaluation and comparison of different system designs. Using MMORF, we construct two representative MAS: MASIL and RFAS. On a newly curated benchmark consisting of 210 multi-objective retrosynthesis planning tasks, MASIL achieves strong safety and cost metrics on soft-constraint tasks, frequently Pareto-dominating baseline routes, while RFAS achieves a 52.4% success rate on har
    
[^371]: SafeReAct：发现并重新激活后训练LLMs的隐藏安全机制

    SafeReAct: Finding and Reactivating Post-Trained LLMs' Hidden Safety Mechanisms

    [https://arxiv.org/abs/2604.00012](https://arxiv.org/abs/2604.00012)

    该论文提出SafeReAct，揭示后训练会掩盖基础LLM原有的安全机制从而导致安全性下降，并提出通过发现和重新激活这些隐藏的安全机制来恢复模型安全性。

    

    arXiv:2604.00012v2 公告类型：replace-cross 摘要：尽管通用大语言模型（LLMs）表现出色，但它们通常需要经过微调或后训练才能在特定任务上表现卓越。例如，大型推理模型（LRMs），如DeepSeek-R1系列，在对不同的通用大语言模型使用多种思维链（CoT）数据集进行后训练后，展现出强大的推理能力。然而，这种额外的训练往往以安全性的下降为代价：与后训练或微调之前的普通LLMs相比，微调或后训练后的模型往往会表现出更多有害行为，并且由于其能力的增强，可能导致有害后果。本文以LRMs为例，首先研究了这种安全性退化的根本原因。我们的分析表明，后训练会掩盖基础LLM原有的安全机制，同时过度放大相关表征……

    arXiv:2604.00012v2 Announce Type: replace-cross  Abstract: Despite the impressive performance of general-purpose large language models (LLMs), they often require fine-tuning or post-training to excel at specific tasks. For instance, large reasoning models (LRMs), such as the DeepSeek-R1 series, demonstrate strong reasoning capabilities after post-training different general large language models on diverse chain-of-thought (CoT) datasets. However, this additional training frequently comes at the cost of reduced safety, as the fine-tuned or post-trained models tend to exhibit more harmful behaviors compared with the regular LLMs before post-training or fine-tuning, potentially leading to harmful outcomes due to their enhanced capabilities. Taking LRMs as an example, we first investigate the underlying cause of this safety degradation in this paper. Our analysis reveals that post-training can mask the original safety mechanisms of the base LLM, while over-amplifying representations relate
    
[^372]: TAPS：面向投机采样的任务感知提议分布

    TAPS: Task Aware Proposal Distributions for Speculative Sampling

    [https://arxiv.org/abs/2603.27027](https://arxiv.org/abs/2603.27027)

    该论文系统研究了投机解码中草稿模型训练数据分布的影响，发现任务特定训练能带来明显的专业化优势，混合数据训练则提升鲁棒性，并探索了推理时组合多个专业化草稿模型的方法。

    

    投机解码通过让轻量级草稿模型提出未来的 token，再由更大的目标模型并行验证，从而加速自回归生成。然而在实践中，草稿模型通常在广泛的通用语料库上训练，这使得投机解码的质量在多大程度上依赖于草稿训练数据的分布仍不清楚。我们通过在 MathInstruct、ShareGPT 以及混合数据变体上训练轻量级 HASS 和 EAGLE-2 草稿模型来研究这一问题，并在 MT-Bench、GSM8K、MATH-500 和 SVAMP 上进行评估。以接受长度衡量，任务特定训练带来了明显的专业化效果：MathInstruct 训练的草稿模型在推理类基准上表现最强，而 ShareGPT 训练的草稿模型在 MT-Bench 上表现最强。混合数据训练提升了鲁棒性，但更大的数据混合并未在所有解码温度下都占据优势。我们还研究了如何在推理阶段组合多个专业化草稿模型。朴素的检查点平均……

    arXiv:2603.27027v2 Announce Type: replace-cross  Abstract: Speculative decoding accelerates autoregressive generation by letting a lightweight draft model propose future tokens that a larger target model then verifies in parallel. In practice, however, draft models are usually trained on broad generic corpora, which leaves it unclear how much speculative decoding quality depends on the draft training distribution. We study this question with lightweight HASS and EAGLE-2 drafters trained on MathInstruct, ShareGPT, and mixed-data variants, evaluated on MT-Bench, GSM8K, MATH-500, and SVAMP. Measured by acceptance length, task-specific training yields clear specialization: MathInstruct-trained drafts are strongest on reasoning benchmarks, while ShareGPT-trained drafts are strongest on MT-Bench. Mixed-data training improves robustness, but larger mixtures do not dominate across decoding temperatures. We also study how to combine specialized drafters at inference time. Naive checkpoint avera
    
[^373]: 儿童智力测试对多模态大语言模型构成挑战吗？KidGym：一个面向多模态大语言模型的二维网格推理基准

    Children's Intelligence Tests Pose Challenges for MLLMs? KidGym: A 2D Grid-Based Reasoning Benchmark for MLLMs

    [https://arxiv.org/abs/2603.20209](https://arxiv.org/abs/2603.20209)

    该论文受韦氏儿童智力量表启发，提出了KidGym——一个包含12个任务的二维网格推理基准，用于系统评估多模态大语言模型在执行、感知推理、学习、记忆和规划五项核心能力上的表现，并映射儿童认知发展的各个阶段。

    

    多模态大语言模型（MLLMs）结合了大语言模型的语言优势与处理多模态数据的能力，使其能够应对更广泛的视觉任务。由于多模态大语言模型旨在具备比纯语言模型更通用、更接近人类的能力，我们从韦氏儿童智力量表（Wechsler Intelligence Scales）中汲取灵感——这是一套成熟的儿童评估工具，它将智力分解为可解释、可测试的能力。我们提出了KidGym，一个全面的二维网格基准，用于评估多模态大语言模型的五项核心能力：执行、感知推理、学习、记忆和规划。该基准包含12个独特任务，每个任务针对至少一项核心能力，专门设计用于衡量多模态大语言模型的适应性与发展潜力，映射儿童认知成长的各个阶段。此外，我们的任务涵盖多样化的场景与对象，并采用随机生成的布局，确保……

    arXiv:2603.20209v4 Announce Type: replace-cross  Abstract: Multimodal Large Language Models (MLLMs) combine the linguistic strengths of LLMs with the ability to process multimodal data, enbaling them to address a broader range of visual tasks. Because MLLMs aim at more general, human-like competence than language-only models, we take inspiration from the Wechsler Intelligence Scales - an established battery for evaluating children by decomposing intelligence into interpretable, testable abilities. We introduce KidGym, a comprehensive 2D grid-based benchmark for assessing five essential capabilities of MLLMs: Execution, Perception Reasoning, Learning, Memory and Planning. The benchmark comprises 12 unique tasks, each targeting at least one core capability, specifically designed to guage MLLMs' adaptability and developmental potential, mirroring the stages of children's cognitive growth. Additionally, our tasks encompass diverse scenarios and objects with randomly generated layouts, ensu
    
[^374]: 创造一位数字诗人

    Creating a digital poet

    [https://arxiv.org/abs/2602.16578](https://arxiv.org/abs/2602.16578)

    本研究通过七个月、十八次结构化对话的工作坊式方法，在不重新训练模型的情况下，利用GPT-4o成功塑造出具有可辨识艺术风格的数字诗人，并产出了商业出版的诗集。

    

    大型语言模型能够生成流畅且富有创造性的文本，然而持续的人类指导能否在不进行模型再训练的情况下塑造出连贯的艺术风格，仍是一个悬而未决的问题。本研究探讨了一种工作坊式的方法，通过长期的上下文学习和定性专家反馈来培养一位数字诗人。在七个月的时间里，通过十八次结构化对话会议，一个通用语言模型（GPT-4o）经历了指令、诗歌创作、批评、修改以及诗歌原则巩固的迭代循环。这一过程产生了一个可辨识的诗人人格、一个包含50首诗歌的语料库，以及一部包含40首诗歌的商业出版诗集。定量语言分析和文本细读识别出诗集中反复出现的语义、风格和修辞特征。两项涉及198名具有人文学科背景参与者的盲测作者身份判别实验……

    arXiv:2602.16578v2 Announce Type: replace  Abstract: Large language models can generate fluent and creative texts, yet whether sustained human guidance can shape a coherent artistic voice without model retraining remains an open question. This study investigates a workshop-style approach to developing a digital poet through extended contextual learning and qualitative expert feedback. Over seven months and eighteen structured dialogue sessions, a general-purpose language model (GPT-4o) engaged in iterative cycles of instruction, poetic composition, critique, revision and consolidation of poetic principles. The process yielded a recognizable poetic persona, a corpus of 50 poems, and a commercially published collection of 40 poems. Quantitative linguistic analysis and close reading identified recurring semantic, stylistic and rhetorical characteristics across the collection. Two blinded authorship-discrimination experiments involving 198 participants with academic backgrounds in the huma
    
[^375]: 面向GUI智能体的自适应里程碑奖励

    Adaptive Milestone Rewards for GUI Agents

    [https://arxiv.org/abs/2602.11524](https://arxiv.org/abs/2602.11524)

    ADMIRE机制通过从成功探索中动态提炼里程碑并采用非对称信用分配策略，解决了GUI智能体强化学习中结果奖励稀疏与过程奖励易被投机的矛盾，使任务成功率获得超过10%的绝对提升。

    

    强化学习（RL）已成为训练移动端GUI智能体的主流范式，但在长时程任务中仍难以解决固有的时序信用分配问题。一个主要挑战在于奖励保真度与密集度之间的权衡：结果奖励虽然保真度高，但信号稀疏；过程奖励虽然监督密集，却容易产生偏差并导致奖励投机（reward hacking）。为解决这一矛盾，我们提出了自适应里程碑奖励（ADMIRE）机制。ADMIRE通过将轨迹锚定到里程碑上来构建一个可验证的自适应奖励系统，这些里程碑是从成功的探索中动态提炼得到的。关键的是，ADMIRE融合了一种非对称信用分配策略，能够对成功轨迹进行去噪，并为失败轨迹提供支架式引导。大量实验表明，ADMIRE在不同场景下能够持续带来超过10%的成功率绝对提升。

    arXiv:2602.11524v2 Announce Type: replace-cross  Abstract: Reinforcement Learning (RL) has emerged as a mainstream paradigm for training Mobile GUI Agents, yet it struggles with the temporal credit assignment problem inherent in long-horizon tasks. A primary challenge lies in the trade-off between reward fidelity and density: outcome reward offers high fidelity but suffers from signal sparsity, while process reward provides dense supervision but remains prone to bias and reward hacking. To resolve this conflict, we propose the Adaptive Milestone Reward (ADMIRE) mechanism. ADMIRE constructs a verifiable, adaptive reward system by anchoring trajectory to milestones, which are dynamically distilled from successful explorations. Crucially, ADMIRE integrates an asymmetric credit assignment strategy that denoises successful trajectories and scaffolds failed trajectories. Extensive experiments demonstrate that ADMIRE consistently yields over 10% absolute improvement in success rate across dif
    
[^376]: UPA：基于树搜索与选择的无监督提示智能体

    UPA: Unsupervised Prompt Agent via Tree-Based Search and Selection

    [https://arxiv.org/abs/2601.23273](https://arxiv.org/abs/2601.23273)

    该论文提出UPA，一种无需真实值奖励的无监督提示优化智能体，它通过树搜索结合LLM位置去偏的成对比较进行系统探索，并利用基于BTL模型的两阶段贝叶斯聚合框架完成最终提示选择。

    

    提示智能体（Prompt Agents）近来已成为一种有前景的自动化提示优化范式，它将提示的发现过程构建为在结构化提示空间上的序列决策问题。这一表述支持先进的规划算法，但大多数提示智能体依赖于监督式的奖励信号，而这些信号在实践中往往难以获得。我们提出了UPA——一种无监督提示智能体，它无需依赖真实值（GT）奖励即可实现结构化的搜索与选择。在搜索阶段，UPA通过构建一棵树来探索提示空间，并由大语言模型（LLM）提供的细粒度、且经过位置去偏处理的成对比较来引导。至关重要的是，由于这些局部比较本身并不能产生一致的全局尺度，我们将系统性的提示探索与最终选择进行解耦，引入了一个基于Bradley-Terry-Luce（BTL）模型的两阶段框架。该框架首先对局部比较进行路径级的贝叶斯聚合……

    arXiv:2601.23273v3 Announce Type: replace  Abstract: Prompt agents have recently emerged as a promising paradigm for automated prompt optimization, framing prompt discovery as a sequential decision-making problem over a structured prompt space. This formulation supports advanced planning algorithms, but most prompt agents rely on supervised reward signals that are often unavailable in practice. We propose UPA, an Unsupervised Prompt Agent that realizes structured search and selection without relying on ground-truth (GT) rewards. During search, UPA grows a tree to explore the prompt space, guided by fine-grained and position-debiased pairwise comparisons from Large Language Models (LLMs). Crucially, as these local comparisons do not inherently yield a consistent global scale, we decouple systematic prompt exploration from final selection, introducing a two-stage framework grounded in the Bradley-Terry-Luce (BTL) model. This framework first performs path-wise Bayesian aggregation of loca
    
[^377]: ReGuLaR：由渲染思维链引导的变分潜在推理

    ReGuLaR: Variational Latent Reasoning Guided by Rendered Chain-of-Thought

    [https://arxiv.org/abs/2601.23184](https://arxiv.org/abs/2601.23184)

    该论文提出ReGuLaR框架，将潜在推理纳入变分自编码框架，通过将显式思维链渲染为图像并提取密集视觉-语义表示来引导后验正则化，从而在压缩推理过程的同时避免性能严重下降。

    

    尽管思维链显著提升了大语言模型的性能，但显式推理链引入了大量计算冗余。近期的潜在推理方法试图通过将推理过程压缩到潜在空间来缓解这一问题，但由于缺乏合适的压缩引导，往往会出现严重的性能下降。在本研究中，我们提出了渲染思维链引导的变分潜在推理，这是一种简单而新颖的潜在学习范式，旨在解决上述问题。从根本上，我们将潜在推理形式化为变分自编码框架内的任务，从以先前潜在推理状态为条件的后验分布中采样当前的潜在推理状态。具体而言，在学习这一变分潜在推理模型时，我们将显式推理链渲染为图像，从中提取密集的视觉-语义表示，以对后验分布进行正则化约束。

    arXiv:2601.23184v2 Announce Type: replace  Abstract: While Chain-of-Thought (CoT) significantly enhances the performance of Large Language Models (LLMs), explicit reasoning chains introduce substantial computational redundancy. Recent latent reasoning methods attempt to mitigate this by compressing reasoning processes into latent space, but often suffer from severe performance degradation due to the lack of appropriate compression guidance. In this study, we propose Rendered CoT-Guided variational Latent Reasoning (ReGuLaR), a simple yet novel latent learning paradigm resolving this issue. Fundamentally, we formulate latent reasoning within the Variational Auto-Encoding (VAE) framework, sampling the current latent reasoning state from the posterior distribution conditioned on previous ones. Specifically, when learning this variational latent reasoning model, we render explicit reasoning chains as images, from which we extract dense visual-semantic representations to regularize the post
    
[^378]: 潜在思维链即规划：将推理与语言表达解耦

    Latent Chain-of-Thought as Planning: Decoupling Reasoning from Verbalization

    [https://arxiv.org/abs/2601.21358](https://arxiv.org/abs/2601.21358)

    提出 PLaT 框架，将潜在规划与语言表达解耦，由规划器确定性演化潜在状态、独立解码器按需提供文本读取，并通过答案感知的停止机制使推理步数随问题自适应，避免了预定义潜在步骤数和过早的离散 token 提交。

    

    思维链使大型语言模型（LLM）能够解决复杂问题，但仍然受制于离散推理轨迹中的计算成本和过早的 token 提交。近期的潜在推理方法试图通过在连续隐藏状态中执行推理来优化效率。然而，许多此类方法在没有为中间文本读取训练接口的情况下端到端地优化潜在状态，并且一些代表性配置在推理时使用预定义数量的潜在步骤。在本工作中，我们提出了 PLaT（Planning with Latent Thoughts，基于潜在思维的规划），一个将潜在规划与语言表达解耦的框架。规划器确定性地演化潜在规划状态，而一个独立的解码器在需要时提供文本读取。答案感知的文本停止机制使潜在展开能够使用依赖于问题的组数量，而不是预先指定的链长度。

    arXiv:2601.21358v4 Announce Type: replace  Abstract: Chain-of-Thought (CoT) empowers Large Language Models (LLMs) to tackle complex problems, but remains constrained by the computational cost and early token commitments in discrete reasoning traces. Recent latent reasoning approaches attempt to optimize efficiency by performing reasoning within continuous hidden states. However, many such methods optimize latent states end to end without a trained interface for intermediate textual readout, and several representative configurations use a pre-defined number of latent steps during inference. In this work, we introduce PLaT (Planning with Latent Thoughts), a framework that decouples latent planning from verbalization. The Planner deterministically evolves latent planning states, while an independent Decoder provides textual readouts when needed. Answer-aware textual stopping allows the latent rollout to use a problem-dependent number of groups rather than a pre-specified chain length. PLa
    
[^379]: 思维增强函数调用：通过嵌入式推理提升大语言模型参数生成准确性

    Think-Augmented Function Calling: Improving LLM Parameter Accuracy Through Embedded Reasoning

    [https://arxiv.org/abs/2601.18282](https://arxiv.org/abs/2601.18282)

    提出 TAFC 框架，通过在函数与参数两级引入显式"think"推理机制并结合参数描述的动态优化，显著提升大语言模型在复杂函数调用中的参数生成准确性。

    

    大语言模型（LLM）在自主智能体的函数调用方面已展现出卓越能力，然而当前机制在参数生成过程中缺乏明确的推理透明度，尤其是对于参数之间相互依赖的复杂函数。虽然现有的思维链提示等方法在智能体层面运作，但它们无法为单个函数参数提供细粒度的推理指导。为解决这些局限性，我们提出了思维增强函数调用（TAFC），这是一个通过在函数和参数两个层面进行显式推理来提升函数调用准确性的新颖框架。我们的方法引入了一种通用的"think"参数增强机制，使模型能够清晰阐述其决策过程，并通过参数描述的动态优化来提升推理质量。对于复杂参数，TAFC 会基于组合……自动触发细粒度推理（摘要在此处截断）。

    arXiv:2601.18282v3 Announce Type: replace  Abstract: Large language models (LLMs) have demonstrated remarkable capabilities in function calling for autonomous agents, yet current mechanisms lack explicit reasoning transparency during parameter generation, particularly for complex functions with interdependent parameters. While existing approaches like chain-of-thought prompting operate at the agent level, they fail to provide fine-grained reasoning guidance for individual function parameters. To address these limitations, we propose Think-Augmented Function Calling (TAFC), a novel framework that enhances function calling accuracy through explicit reasoning at both function and parameter levels. Our method introduces a universal "think" parameter augmentation that enables models to articulate their decision-making process, with dynamic optimization for parameter descriptions to improve reasoning quality. For complex parameters, TAFC automatically triggers granular reasoning based on com
    
[^380]: 超越表面遗忘：多模态大语言模型中幻觉的锐度感知鲁棒擦除

    Beyond Superficial Unlearning: Sharpness-Aware Robust Erasure of Hallucinations in Multimodal LLMs

    [https://arxiv.org/abs/2601.16527](https://arxiv.org/abs/2601.16527)

    该论文提出SARE方法，将遗忘建模为有针对性的极小-极大优化问题，利用Targeted-SAM机制平滑幻觉概念周围的损失景观，实现多模态大语言模型中幻觉的鲁棒擦除，防止幻觉在轻量级再学习后灾难性复活。

    

    多模态大语言模型功能强大，但容易产生对象幻觉，即描述不存在的实体，从而损害可靠性。尽管近期的遗忘方法试图缓解这一问题，我们发现了一个关键缺陷：结构脆弱性。我们通过实验证明，标准擦除方法只能实现表面抑制，使模型陷入尖锐极小值，在轻量级再学习后幻觉会灾难性地重新出现。为确保几何稳定性，我们提出了SARE方法，它将遗忘建模为一个有针对性的极小-极大优化问题，并使用Targeted-SAM机制显式地平滑幻觉概念周围的损失景观。通过在模拟最坏情况参数扰动下抑制幻觉，我们的框架确保了对权重变化稳定的鲁棒移除。大量实验表明，SARE在擦除效果方面显著优于基线方法，同时保持了一般的生成质量。

    arXiv:2601.16527v3 Announce Type: replace-cross  Abstract: Multimodal LLMs are powerful but prone to object hallucinations, which describe non-existent entities and harm reliability. While recent unlearning methods attempt to mitigate this, we identify a critical flaw: structural fragility. We empirically demonstrate that standard erasure achieves only superficial suppression, trapping the model in sharp minima where hallucinations catastrophically resurge after lightweight relearning. To ensure geometric stability, we propose SARE, which casts unlearning as a targeted min-max optimization problem and uses a Targeted-SAM mechanism to explicitly flatten the loss landscape around hallucinated concepts. By suppressing hallucinations under simulated worst-case parameter perturbations, our framework ensures robust removal stable against weight shifts. Extensive experiments demonstrate that SARE significantly outperforms baselines in erasure efficacy while preserving general generation quali
    
[^381]: 具有性能保证的LLM生成文本检测

    Detecting LLM-Generated Text with Performance Guarantees

    [https://arxiv.org/abs/2601.06586](https://arxiv.org/abs/2601.06586)

    该论文提出了一个无需水印等辅助信息、区分人类与LLM文本效果更优且具有性能保证的LLM生成文本检测器，并已部署为基于CPU的在线检测平台。

    

    诸如GPT和Claude等大语言模型（LLM）已深度融入我们的日常生活。它们如今支持广泛的任务：从对话和邮件撰写到辅助教学、编程、搜索等众多领域。然而，它们能够生成高度逼真的人类文本，这引发了严重的担忧，包括虚假新闻的传播、误导性政府报告的生成以及学术不端行为。为解决这一实际问题，我们训练了一个分类器来判断一段文本是由LLM还是人类撰写的。我们的检测器已部署在一个基于CPU的在线平台上：https://huggingface.co/spaces/stats-powered-ai/StatDetectLLM。相比许多现有的检测器，它具有三个优势：(i) 它不依赖辅助信息，例如水印或对生成文本所用特定LLM的了解；(ii) 它能更有效地区分人类撰写和LLM撰写的文本；(iii) i…（摘要截断）

    arXiv:2601.06586v2 Announce Type: replace  Abstract: Large language models (LLMs) such as GPT and Claude have been deeply integrated into our daily life. They now support a wide range of tasks: from dialogue and email drafting to assisting with teaching, coding, searching, and much more. However, their ability to produce highly human-like text raises serious concerns, including the spread of fake news, the generation of misleading governmental reports, and academic misconduct. To address this practical problem, we train a classifier to determine whether a piece of text is authored by an LLM or a human. Our detector is deployed on an online CPU-based platform https://huggingface.co/spaces/stats-powered-ai/StatDetectLLM. It offers three advantages over many existing detectors: (i) it does not rely on auxiliary information, such as watermarks or knowledge of the specific LLM used to generate the text; (ii) it more effectively distinguishes between human- and LLM-authored text; and (iii) i
    
[^382]: Character-R1：通过RLVR增强角色扮演智能体的角色感知推理

    Character-R1: Enhancing Role-Aware Reasoning in Role-Playing Agents via RLVR

    [https://arxiv.org/abs/2601.04611](https://arxiv.org/abs/2601.04611)

    提出Character-R1框架，通过认知聚焦奖励、参考引导奖励和角色条件化奖励归一化三项可验证奖励设计，增强角色扮演智能体的角色感知推理能力，从而减少复杂情境下的角色出戏错误。

    

    当前角色扮演智能体（RPA）通常通过模仿表面行为来构建，但这种方法缺乏内在认知一致性，在复杂情境中经常导致角色出戏（OOC）错误。为解决这一问题，我们提出了Character-R1，一个旨在为有效的角色感知推理提供全面可验证奖励信号的框架，而这正是近期研究所缺失的。具体而言，我们的框架包含三项核心设计：（1）认知聚焦奖励，通过对10个角色要素（如世界观）进行显式的基于标签的分析，来结构化内部认知；（2）参考引导奖励，利用与参考回复的重叠度指标作为优化锚点，以增强探索能力和性能；（3）角色条件化奖励归一化，根据角色类别调整奖励分布，以确保在异质角色间实现稳健优化。大量实验……

    arXiv:2601.04611v2 Announce Type: replace  Abstract: Current role-playing agents (RPAs) are typically constructed by imitating surface-level behaviors, but this approach lacks internal cognitive consistency, often causing out-of-character errors in complex situations. To address this, we propose Character-R1, a framework designed to provide comprehensive verifiable reward signals for effective role-aware reasoning, which are missing in recent studies. Specifically, our framework comprises three core designs: (1) Cognitive Focus Reward, which enforces explicit label-based analysis of 10 character elements (e.g., worldview) to structure internal cognition; (2) Reference-Guided Reward, which utilizes overlap-based metrics with reference responses as optimization anchors to enhance exploration and performance; and (3) Character-Conditioned Reward Normalization, which adjusts reward distributions based on character categories to ensure robust optimization across heterogeneous roles. Extensi
    
[^383]: 多RADS合成放射学报告数据集及41个开放权重与专有语言模型的正面对比基准测试

    Multi-RADS Synthetic Radiology Report Dataset and Head-to-Head Benchmarking of 41 Open-Weight and Proprietary Language Models

    [https://arxiv.org/abs/2601.03232](https://arxiv.org/abs/2601.03232)

    该研究创建了经放射科医生验证的合成多RADS基准数据集RXL-RADSet（含1,600份覆盖10种RADS系统的报告），并对41个开放权重小语言模型与GPT-5.2在自动RADS分类任务上进行了首个跨框架、跨模型规模的正面对比基准测试。

    

    背景：报告与数据系统（RADS）规范了放射学风险沟通，但由于指南复杂、输出格式限制以及跨RADS框架和模型规模的基准测试有限，从叙述性报告中自动分配RADS分类具有挑战性。目的：创建RXL-RADSet——一个经放射科医生验证的合成多RADS基准数据集，并比较开放权重小语言模型（SLM）与专有模型在RADS分类任务中的有效性和准确性。材料与方法：RXL-RADSet包含1,600份覆盖10种RADS（BI-RADS、CAD-RADS、GB-RADS、LI-RADS、Lung-RADS、NI-RADS、O-RADS、PI-RADS、TI-RADS、VI-RADS）和多种成像模态的合成放射学报告。报告由大语言模型基于场景规划和模拟放射科医生风格生成，并经过两阶段放射科医生验证。我们在固定的引导提示下评估了41个量化SLM（涵盖12个模型系列，参数量0.135B至32B）以及GPT-5.2。

    arXiv:2601.03232v2 Announce Type: replace-cross  Abstract: Background: Reporting and Data Systems (RADS) standardize radiology risk communication but automated RADS assignment from narrative reports is challenging because of guideline complexity, output-format constraints, and limited benchmarking across RADS frameworks and model sizes. Purpose: To create RXL-RADSet, a radiologist-verified synthetic multi-RADS benchmark, and compare validity and accuracy of open-weight small language models (SLMs) with a proprietary model for RADS assignment. Materials and Methods: RXL-RADSet contains 1,600 synthetic radiology reports across 10 RADS (BI-RADS, CAD-RADS, GB-RADS, LI-RADS, Lung-RADS, NI-RADS, O-RADS, PI-RADS, TI-RADS, VI-RADS) and multiple modalities. Reports were generated by LLMs using scenario plans and simulated radiologist styles and underwent two-stage radiologist verification. We evaluated 41 quantized SLMs (12 families, 0.135-32B parameters) and GPT-5.2 under a fixed guided prompt
    
[^384]: 大语言模型迭代微调作为滤波期望最大化

    LLM Iterative Fine-Tuning as Filtered Expectation Maximization

    [https://arxiv.org/abs/2512.20169](https://arxiv.org/abs/2512.20169)

    该论文将大语言模型的迭代微调解释为一种滤波期望最大化（EM）算法，通过对比带预算的拒绝采样、STaR和提示后验采样（PPS）三种推理依据采样方案，发现PPS在45个模型-指标设置上表现最佳。

    

    大语言模型（LLM）可以通过先思考并对答案进行合理化论证来更好地解决复杂问题。这种合理化过程可以被视为引入潜在变量，我们提出了一种类似EM（期望最大化）的算法来学习如何对正确答案进行合理化论证。主要挑战在于设计一个能够为正确答案提供合理解释的*推理依据采样分布*。我们实例化并比较了三种采样方案：带预算的拒绝采样、自我提升推理器（STaR），以及提示后验采样（PPS）——后者仅保留STaR中以正确答案作为提示条件的合理化阶段。我们在两个具有观测标量标签的监督式人类评分预测任务上进行了实验：LLM-as-a-judge（LLM作为裁判）校准和基于反馈的摘要生成，在这两个任务中，以正确答案为条件能够为推理依据的生成提供强有力的引导。在45个模型-指标设置中，PPS取得了最高的测试性能。

    arXiv:2512.20169v3 Announce Type: replace-cross  Abstract: Large language models (LLMs) can solve complex problems better by thinking about them first and rationalizing their answers. The rationalization can be viewed as introducing latent variables, and we propose an EM-like algorithm for learning to rationalize correct answers. The main challenge lies in designing a *sampling distribution* of rationales that justify correct answers. We instantiate and compare three sampling schemes: rejection sampling with a budget, self-taught reasoner (STaR), and prompt posterior sampling (PPS), which only keeps the rationalization stage of STaR that conditions on the correct answer in the prompt. We experiment with two supervised human-rating prediction tasks with observed scalar labels: LLM-as-a-judge calibration and summarization from feedback, where conditioning on the correct answer provides strong guidance for generating rationales. Across 45 model-metric settings, PPS attains the highest tes
    
[^385]: DataFlow：数据为中心AI时代下LLM驱动的统一数据准备与工作流自动化框架

    DataFlow: An LLM-Driven Framework for Unified Data Preparation and Workflow Automation in the Era of Data-Centric AI

    [https://arxiv.org/abs/2512.16676](https://arxiv.org/abs/2512.16676)

    DataFlow是一个LLM驱动的统一可扩展数据准备框架，通过系统级抽象和PyTorch风格的流水线构建API，提供近200个可复用算子和六条领域通用流水线，实现了模块化、可调试、可复现的数据准备与工作流自动化。

    

    arXiv:2512.16676v2 公告类型：replace-cross 摘要：大语言模型对高质量数据需求的快速增长，加剧了对可扩展、可靠且语义丰富的数据准备流水线的需求。然而，当前的实践仍然以临时编写的脚本和松散定义的工作流为主，这些方法缺乏原则性抽象，阻碍了可复现性，并且对模型在环的数据生成支持有限。为了解决这些挑战，我们提出了DataFlow，一个统一且可扩展的LLM驱动的数据准备框架。DataFlow采用系统级抽象设计，支持模块化、可复用和可组合的数据转换，并提供PyTorch风格的流水线构建API，用于构建可调试、可优化的数据流。该框架包含近200个可复用算子和六条领域通用流水线，涵盖文本、数学推理、代码、Text-to-SQL、智能体RAG以及大规模知识抽取。为了……

    arXiv:2512.16676v2 Announce Type: replace-cross  Abstract: The rapidly growing demand for high-quality data in Large Language Models (LLMs) has intensified the need for scalable, reliable, and semantically rich data preparation pipelines. However, current practices remain dominated by ad-hoc scripts and loosely specified workflows, which lack principled abstractions, hinder reproducibility, and offer limited support for model-in-the-loop data generation. To address these challenges, we present DataFlow, a unified and extensible LLM-driven data preparation framework. DataFlow is designed with system-level abstractions that enable modular, reusable, and composable data transformations, and provides a PyTorch-style pipeline construction API for building debuggable and optimizable dataflows. The framework consists of nearly 200 reusable operators and six domain-general pipelines spanning text, mathematical reasoning, code, Text-to-SQL, agentic RAG, and large-scale knowledge extraction. To 
    
[^386]: 评估大型语言模型的多模态科学推理与错误模式：以韩国高考地球科学考试为例

    Evaluating Multimodal Scientific Reasoning and Error Patterns of Large Language Models: A Case Study on the Korean CSAT Earth Science Exam

    [https://arxiv.org/abs/2512.15298](https://arxiv.org/abs/2512.15298)

    本研究以2025年韩国高考地球科学试题为基准评估三种多模态大语言模型，发现结构化输入（转录文本加单独图表）能显著提升所有模型的答题得分，并通过定性内容分析揭示了模型错误解释的模式。

    

    评估多模态大型语言模型（LLM）在教育中的适用性，需要考察其解释如何将视觉证据与科学结论相联系。本研究于2025年5月，使用2025年韩国大学修学能力考试（CSAT）地球科学I部分的20道题目，评估了Gemini 2.5 Flash、GPT-4o和Gemini 2.5 Pro三个模型。研究比较了三种输入条件：整页图像、单题图像，以及包含转录文本和单独提供图表的结构化输入。最终答案依据官方标准答案进行评分，并对结构化输入下35个错误回答所附带的解释进行了归纳式定性内容分析。所有模型在结构化输入下均取得了最高分数，但提升幅度存在差异。在满分50分中，从整页输入到结构化输入，Gemini 2.5 Flash的得分从4分提高到12分，GPT-4o从7分提高到11分，Gemini 2.5 Pro从14分提高到34分。

    arXiv:2512.15298v2 Announce Type: replace  Abstract: Evaluating multimodal large language models (LLMs) for educational use requires examining how their explanations connect visual evidence with scientific conclusions. This study evaluated Gemini 2.5 Flash, GPT-4o, and Gemini 2.5 Pro in May 2025 using the 20-item Earth Science I section of the 2025 Korean College Scholastic Ability Test (CSAT). Three input conditions were compared: full-page images, individual-item images, and structured input with transcribed text and separately supplied figures. Final answers were scored against the official key, and explanations accompanying the 35 incorrect responses under structured input underwent inductive qualitative content analysis. All models achieved their highest scores under structured input, although gains differed. Out of 50 points, scores increased from 4 to 12 for Gemini 2.5 Flash, from 7 to 11 for GPT-4o, and from 14 to 34 for Gemini 2.5 Pro between full-page and structured input. Th
    
[^387]: 压缩因果推理：量化与GraphRAG对干预性和反事实准确性的影响

    Compressed Causal Reasoning: Quantization and GraphRAG Effects on Interventional and Counterfactual Accuracy

    [https://arxiv.org/abs/2512.13725](https://arxiv.org/abs/2512.13725)

    该研究首次系统评估了INT8和NF4量化对大语言模型在Pearl因果阶梯三个层级上因果推理能力的影响，发现NF4量化整体性能下降不足1%，其中干预查询对精度损失最为敏感。

    

    大语言模型中的因果推理涵盖关联、干预和反事实推断三个层面，对于高风险环境中的可靠决策至关重要。随着部署逐渐转向边缘设备和资源受限环境，INT8和NF4等量化模型正成为行业标准。然而，精度降低对形式化因果推理的影响尚不明确。据我们所知，这是首个系统评估量化对Pearl因果阶梯所有三个层级影响的研究。基于包含3000个样本的分层CLadder基准测试，我们发现Llama 3 8B在量化条件下的各层级准确率总体保持稳定，其中NF4量化的整体性能下降不足百分之一。第二层级的干预查询对精度损失最为敏感，而第三层级的反事实推理相对稳定，但在不同查询类型（如碰撞器……）之间表现出异质性的弱点。

    arXiv:2512.13725v2 Announce Type: cross  Abstract: Causal reasoning in Large Language Models spanning association, intervention, and counterfactual inference is essential for reliable decision making in high stakes settings. As deployment shifts toward edge and resource constrained environments, quantized models such as INT8 and NF4 are becoming standard. Yet the impact of precision reduction on formal causal reasoning is poorly understood. To our knowledge, this is the first study to systematically evaluate quantization effects across all three levels of Pearls Causal Ladder. Using a 3000 sample stratified CLadder benchmark, we find that rung level accuracy in Llama 3 8B remains broadly stable under quantization, with NF4 showing less than one percent overall degradation. Interventional queries at rung 2 are the most sensitive to precision loss, whereas counterfactual reasoning at rung 3 is comparatively stable but exhibits heterogeneous weaknesses across query types such as collider 
    
[^388]: 基于概念的可解释性毒性检测方法

    Concept-Based Interpretability for Toxicity Detection

    [https://arxiv.org/abs/2511.16689](https://arxiv.org/abs/2511.16689)

    该论文提出基于概念梯度（CG）的可解释性技术，将毒性子类型属性（如淫秽、威胁、侮辱等）作为概念，通过衡量概念变化对模型输出的直接影响，为毒性检测提供更具因果性的解释。

    

    社交网络的兴起不仅促进了人们的交流，也使得有害内容的传播成为可能。尽管在文本数据中有毒语言的检测方面已取得重大进展，但基于概念的解释在毒性检测中的应用探索仍然有限。在本研究中，我们利用毒性检测数据集中存在的各种子类型属性，如淫秽、威胁、侮辱、身份攻击和露骨性内容等，将其作为概念，作为识别语言是否有毒的强有力指标。然而，概念向目标类别的不成比例归因往往导致分类错误。我们的工作引入了一种基于概念梯度（Concept Gradient, CG）方法的可解释性技术，通过测量概念的变化如何直接影响模型的输出，从而提供更具因果性的解释。这是机器学习中传统基于梯度方法的扩展。

    arXiv:2511.16689v3 Announce Type: replace-cross  Abstract: The rise of social networks has not only facilitated communication but also allowed the spread of harmful content. Although significant advances have been made in detecting toxic language in textual data, the exploration of concept-based explanations in toxicity detection remains limited. In this study, we leverage various subtype attributes present in toxicity detection datasets, such as obscene, threat, insult, identity attack, and sexual explicit as concepts that serve as strong indicators to identify whether language is toxic. However, disproportionate attribution of concepts towards the target class often results in classification errors. Our work introduces an interpretability technique based on the Concept Gradient (CG) method which provides a more causal interpretation by measuring how changes in concepts directly affect the output of the model. This is an extension of traditional gradient-based methods in machine learn
    
[^389]: Text2SQL-Flow：一个面向Text-to-SQL的鲁棒SQL感知数据增强框架

    Text2SQL-Flow: A Robust SQL-Aware Data Augmentation Framework for Text-to-SQL

    [https://arxiv.org/abs/2511.10192](https://arxiv.org/abs/2511.10192)

    本文提出SQL感知的数据增强框架Text2SQL-Flow，通过六个增强维度和包含可执行性验证、语义一致性校验及思维链推理轨迹生成的端到端流水线，从有限种子数据构建了包含75,386个高质量标注样本的SQLFlow数据集，有效缓解了Text-to-SQL训练数据的稀缺性与多样性不足问题。

    

    以数据为中心的范式已成为人工智能（AI）领域的一个关键方向，强调高质量训练数据的重要作用。这一转变在Text-to-SQL（文本到SQL）任务中尤为关键，因为现有数据集的稀缺性、有限的多样性以及结构简单性制约了模型性能。为解决这些挑战，我们提出了Text2SQL-Flow，一个SQL感知的数据增强框架，能够从有限的种子数据中系统地生成大规模、语义有效且结构多样的Text-to-SQL数据对。该框架涵盖六个增强维度，并集成了一个端到端流水线，包含辅助数据库选择、SQL可执行性验证、自然语言（NL）问题生成、NL-SQL对应关系验证以及思维链（CoT）推理轨迹生成。利用该框架，我们构建了SQLFlow——一个包含75,386个标注样本的高质量数据集。

    arXiv:2511.10192v5 Announce Type: replace  Abstract: The data-centric paradigm has emerged as a pivotal direction in artificial intelligence (AI), emphasizing the role of high-quality training data. This shift is especially critical in the Text-to-SQL task, where the scarcity, limited diversity, and structural simplicity of existing datasets constrain model performance. To address these challenges, we propose Text2SQL-Flow, a SQL-aware data augmentation framework that systematically generates large-scale, semantically valid, and structurally diverse Text-to-SQL pairs from limited seed data. Our framework spans six augmentation dimensions and integrates an end-to-end pipeline with auxiliary database selection, SQL executability verification, natural language (NL) question generation, NL-SQL correspondence verification, and chain-of-thought (CoT) reasoning trace generation. Leveraging this framework, we construct SQLFlow, a high-quality dataset comprising 75,386 annotated examples. We de
    
[^390]: Atlas-Alignment：让可解释性在语言模型之间可迁移

    Atlas-Alignment: Making Interpretability Transferable Across Language Models

    [https://arxiv.org/abs/2510.27413](https://arxiv.org/abs/2510.27413)

    Atlas-Alignment通过仅用共享输入和轻量级表征对齐方法，将新模型的潜在空间对齐到预先标注好的概念图谱，无需训练模型特定的可解释性组件即可实现跨模型可迁移的可解释性，从而摊销了“透明度税”成本。

    

    可解释性对于构建安全、可靠、可控的语言模型至关重要，然而现有的可解释性流程仍然成本高昂且难以规模化。解读一个新模型通常需要训练模型特定的组件（例如稀疏自编码器），随后进行人工或半自动的标注与验证，这带来了持续增长的“透明度税”，无法跟上模型开发的速度。我们提出Atlas-Alignment，这是一个通过仅使用共享输入和轻量级表征对齐方法，将新模型的潜在空间与预先存在且已标注的概念图谱对齐，从而避免上述成本的框架。通过定量和定性评估，我们证明了简单的对齐方法无需标注概念数据集即可实现稳健的语义检索和可控生成。因此，Atlas-Alignment摊销了可解释性的成本：通过投资于高质量的概念图谱，后续的模型可以直接复用。

    arXiv:2510.27413v3 Announce Type: replace-cross  Abstract: Interpretability is crucial for building safe, reliable, and controllable language models, yet existing interpretability pipelines remain costly and difficult to scale. Interpreting a new model typically requires training model-specific components (e.g., sparse autoencoders), followed by manual or semi-automated labeling and validation, imposing a growing "transparency tax" that does not scale with the pace of model development. We introduce Atlas-Alignment, a framework that avoids this cost by aligning the latent space of a new model to a pre-existing, labeled Concept Atlas using only shared inputs and lightweight representational alignment methods. Through quantitative and qualitative evaluations, we show that simple alignment methods enable robust semantic retrieval and steerable generation without the need for labeled concept datasets. Atlas-Alignment thus amortizes the cost of interpretability: by investing in a high-quali
    
[^391]: Res-Bench：基准测试多模态大语言模型对动态分辨率输入的鲁棒性

    Res-Bench: Benchmarking the Robustness of Multimodal Large Language Models to Dynamic Resolution Input

    [https://arxiv.org/abs/2510.16926](https://arxiv.org/abs/2510.16926)

    该论文提出了Res-Bench基准，包含14,400个样本、12个分辨率级别和六个核心能力维度，并引入Spearman相关性和ACE/RCE等新型鲁棒性指标，系统性评估多模态大语言模型在动态分辨率输入下的性能稳定性。

    

    多模态大语言模型（MLLMs）日益支持动态图像分辨率。然而，当前的评估范式主要评估语义性能，忽视了一个关键问题——分辨率鲁棒性，即模型性能在不同输入分辨率下能否保持稳定。为弥补这一空白，我们提出了**Res-Bench**，一个包含14,400个样本的综合基准，涵盖12个分辨率级别和六个核心能力维度。我们设计了一种新颖的评估框架，超越了传统的准确率指标，以捕捉性能稳定性。该框架引入了多种鲁棒性指标：用于评估分辨率-性能趋势的Spearman相关性，以及用于衡量性能波动性的绝对/相对连续误差（ACE/RCE）。基于这些指标，我们对领先的多模态大语言模型进行了大规模评估。我们的分析涵盖：（1）以模型为中心和以任务为中心的鲁棒性

    arXiv:2510.16926v4 Announce Type: replace-cross  Abstract: Multimodal Large Language Models (MLLMs) increasingly support dynamic image resolutions. However, current evaluation paradigms primarily assess semantic performance, overlooking the critical question of resolution robustness - whether performance remains stable across varying input resolutions. To address this gap, we introduce \textbf{Res-Bench}, a comprehensive benchmark comprising 14,400 samples across 12 resolution levels and six core capability dimensions. We designed a novel evaluation framework that goes beyond traditional accuracy metrics to capture performance stability. This framework introduces multiple robustness metrics: Spearman's correlation for assessing resolution-performance trends, and Absolute/Relative Continuous Error (ACE/RCE) for measuring performance volatility. Using these metrics, we conducted a large-scale evaluation of leading MLLMs. Our analysis encompasses: (1) model-centric and task-centric robust
    
[^392]: 面向小型语言模型的推理时指令检索

    Instruction Retrieval at Inference Time for Small Language Models

    [https://arxiv.org/abs/2510.13935](https://arxiv.org/abs/2510.13935)

    提出指令检索方法，将教师模型的专业知识提炼为针对小模型定制的指令语料库（每个领域仅需构建一次、运行时无需教师模型），使小型语言模型在推理时通过检索指令获得背景知识、解题流程和常见错误提示，从而胜任需要专业知识的专家级任务。

    

    语言模型所存储的事实与其参数量紧密相关，因此适合部署在边缘设备上的小型模型在处理专家级问题时表现不佳，这类问题既需要专门的知识，又需要遵循多步骤的操作流程。针对特定领域或任务进行微调可以将知识写入模型参数，但必须针对每个模型和每个领域重复进行；而检索到的文本段落则要求模型自行找到相关事实并加以应用。我们提出了指令检索，该方法将教师模型的专业知识提炼为一个指令语料库，这些指令经过定制设计，使小型模型能够遵循执行。对于某一领域问题的每个聚类，教师模型会编写一条指令，其中包含该聚类所依赖的背景知识、针对该类问题的操作流程，以及在此类问题上的常见错误。这个可复用的语料库每个领域只需构建一次，且在推理运行时无需访问教师模型。在推理阶段，冻结的小型模型检索相应的指令

    arXiv:2510.13935v3 Announce Type: replace-cross  Abstract: The facts a language model stores are tied to its parameter count, so small models that fit on edge devices fail on expert problems, which need specialized knowledge and follow multi-step procedures. Fine-tuning for a specific domain or task writes the knowledge into the parameters but must be repeated for every model and domain, and a retrieved passage leaves the model to find the relevant fact and apply it on its own. We introduce instruction retrieval, which distills a teacher model's expertise into a corpus of instructions tailored so that a small model can follow. For each cluster of a domain's problems, the teacher writes one instruction with the background knowledge the cluster depends on, a procedure for that kind of problem, and the common mistakes made on it. This reusable corpus needs only to be built once per domain and requires no run-time teacher access. At inference, a frozen small model retrieves the instruction
    
[^393]: 面向检索增强生成的LLM特定效用

    LLM-Specific Utility for Retrieval-Augmented Generation

    [https://arxiv.org/abs/2510.11358](https://arxiv.org/abs/2510.11358)

    本文首次形式化并实证了检索增强生成中证据的LLM特定效用，证明其具有模型依赖性和不可转移性，为优化RAG系统提供了新视角。

    

    arXiv:2510.11358v3 公告类型：替换-交叉 摘要：检索增强生成（RAG）通常针对主题相关性进行优化，但其成功最终取决于检索到的段落是否有助于大型语言模型（LLM）生成正确且完整的答案。我们认为，这种效用往往是LLM特定的，而非普遍通用的，这归因于模型在知识、推理和利用证据能力方面的差异。我们将LLM特定效用形式化为，当提供某个段落时，目标LLM的性能相比无证据作答时的提升幅度。为系统研究LLM特定效用，我们构建了一个基准，针对四个LLM（Qwen3-8B/14B/32B和Llama 3.1-8B）在三个问答数据集（Natural Questions、TriviaQA和MS MARCO-FQA）上提供了LLM特定的黄金效用段落。我们的分析表明，效用段落具有模型依赖性和不可转移性：每个LLM在其自身的效用证据下表现最佳，而为其他模型优化的证据则表现不佳。

    arXiv:2510.11358v3 Announce Type: replace-cross  Abstract: Retrieval-augmented generation (RAG) is typically optimized for topical relevance, yet its success ultimately depends on whether retrieved passages are useful for a large language model (LLM) to generate correct and complete answers. We argue that such utility is often LLM-specific rather than universal, due to differences in models' knowledge, reasoning, and ability to leverage evidence. We formalize LLM-specific utility as the performance improvement of a target LLM when a passage is provided, compared to answering without evidence. To systematically study LLM-specific utility, we construct a benchmark of LLM-specific gold utilitarian passages for four LLMs (Qwen3-8B/14B/32B and Llama 3.1-8B) on three QA datasets (Natural Questions, TriviaQA, and MS MARCO-FQA). Our analysis shows that utilitarian passages are model-dependent and non-transferable: each LLM performs best with its own utilitarian evidence, while evidence optimiz
    
[^394]: 思维链向量：大语言模型推理机制的迁移与探测

    CoT Vectors: Transferring and Probing the Reasoning Mechanisms of LLMs

    [https://arxiv.org/abs/2510.00579](https://arxiv.org/abs/2510.00579)

    本文提出思维链向量这一编码多步推理知识的紧凑表示，发现其提取版本存在反映大语言模型三阶段推理过程的逐层U型不稳定现象，并进一步提出在师生框架下优化的可学习思维链向量，以远低于上下文学习和微调的成本显著提升大语言模型的推理能力。

    

    思维链提示已成为增强大语言模型推理能力的一种强大方法。然而，现有的实现方式，如上下文学习和微调，仍然成本高昂且效率低下。为了以更低的成本提升思维链推理能力，并受任务向量范式的启发，我们提出了思维链向量——一种编码任务通用、多步推理知识的紧凑表示。通过对提取式思维链向量的实验，我们观察到明显的逐层不稳定性，表现为U型性能曲线，这反映了大语言模型中系统性的三阶段推理过程。为了解决这一局限性，我们提出了可学习思维链向量，在师生框架下进行优化，以提供更稳定、更鲁棒的引导。在多种基准测试和模型上的广泛评估表明，思维链向量不仅优于现有基线方法，还取得了出色的性能表现。

    arXiv:2510.00579v2 Announce Type: replace  Abstract: Chain-of-Thought (CoT) prompting has emerged as a powerful approach to enhancing the reasoning capabilities of Large Language Models (LLMs). However, existing implementations, such as in-context learning and fine-tuning, remain costly and inefficient. To improve CoT reasoning at a lower cost, and inspired by the task vector paradigm, we introduce CoT Vectors, compact representations that encode task-general, multi-step reasoning knowledge. Through experiments with Extracted CoT Vectors, we observe pronounced layer-wise instability, manifesting as a U-shaped performance curve that reflects a systematic three-stage reasoning process in LLMs. To address this limitation, we propose Learnable CoT Vectors, optimized under a teacher-student framework to provide more stable and robust guidance. Extensive evaluations across diverse benchmarks and models demonstrate that CoT Vectors not only outperform existing baselines but also achieve perfo
    
[^395]: Chimera：诊断视觉-语言模型中的视觉语言理解捷径

    Chimera: Diagnosing Visual Language Understanding Shortcuts in Vision-Language Models

    [https://arxiv.org/abs/2509.22437](https://arxiv.org/abs/2509.22437)

    该论文提出基于符号学的CHIMERA测试套件，通过Clever-Hans、视觉记忆化和知识回忆三种捷径诊断，系统检测视觉-语言模型是否真正依赖图表进行推理，而非依赖语言先验等捷径。

    

    在视觉推理基准上取得的高准确率并不能证明视觉-语言模型（VLM）确实利用了图表来回答问题。为检验这一差距，我们提出CHIMERA——一个基于符号学的测试套件，包含1,500个带有语义三元组标注的图表，以及横跨感知与认知两个层面的多层次问题。我们的评估实现了三种捷径诊断：（1）Clever-Hans（聪明汉斯效应），通过无图表输入时高于随机水平的准确率来衡量；（2）视觉记忆化，通过不同输入表示之间的准确率反转来评估；（3）知识回忆，通过认知任务与感知任务之间的总体准确率反转来评估。后两种诊断依赖于关于表示保真度和任务需求可比性的假设，这限制了因果解释。扩展规律因模型系列而异：更大的模型并不会一致地降低所测得的捷径分数。在没有图表的情况下，所有16个开源权重模型……（摘要原文在此处截断）

    arXiv:2509.22437v2 Announce Type: replace-cross  Abstract: High accuracy on a visual reasoning benchmark does not establish that a vision-language model (VLM) uses the diagram to answer. To examine this gap, we introduce CHIMERA, a semiotics-based test suite of 1,500 diagrams annotated with semantic triples and multi-level questions spanning perception and cognition. Our evaluation operationalizes three shortcut diagnoses: (1) Clever-Hans, measured by above-chance accuracy without diagram input; (2) Visual-Memorization, assessed through accuracy inversions across input representations; and (3) Knowledge-Recall, assessed through aggregate accuracy inversions between cognition and perception tasks. The latter two diagnoses depend on assumptions about representation fidelity and the comparability of task demands, which limit causal interpretation. Scaling patterns vary by model family: larger models do not uniformly reduce the measured shortcut scores. Without the diagram, all 16 open-wei
    
[^396]: PMark：面向鲁棒且无失真的语义级水印的信道约束方法

    PMark: Towards Robust and Distortion-free Semantic-level Watermarking with Channel Constraints

    [https://arxiv.org/abs/2509.21057](https://arxiv.org/abs/2509.21057)

    提出了基于代理函数理论框架的PMark方法，通过采样动态估计中位数并施加多信道约束，为大语言模型实现了兼具鲁棒性与无失真特性的语义级水印。

    

    面向大语言模型（LLM）的语义级水印（SWM）通过将句子作为基本单元，增强了水印对文本修改和改写攻击的鲁棒性。然而，现有方法仍然缺乏强有力的鲁棒性理论保证，且基于拒绝采样的生成方式相较于未加水印的输出往往引入显著的分布失真。在这项工作中，我们通过代理函数的概念为语义级水印引入了一个新的理论框架——代理函数是可将句子映射为标量值的函数。基于该框架，我们提出了PMark，这是一种简单而强大的语义级水印方法，它通过采样动态估计下一句的代理函数中位数，同时施加多个代理函数约束（我们称之为“信道”）来增强水印证据。凭借坚实的理论保证，PMark实现了理想的无失真特性。

    arXiv:2509.21057v3 Announce Type: replace-cross  Abstract: Semantic-level watermarking (SWM) for large language models (LLMs) enhances watermarking robustness against text modifications and paraphrasing attacks by treating the sentence as the fundamental unit. However, existing methods still lack strong theoretical guarantees of robustness, and reject-sampling-based generation often introduces significant distribution distortions compared with unwatermarked outputs. In this work, we introduce a new theoretical framework on SWM through the concept of proxy functions (PFs) $\unicode{x2013}$ functions that map sentences to scalar values. Building on this framework, we propose PMark, a simple yet powerful SWM method that estimates the PF median for the next sentence dynamically through sampling while enforcing multiple PF constraints (which we call channels) to strengthen watermark evidence. Equipped with solid theoretical guarantees, PMark achieves the desired distortion-free property and
    
[^397]: 从多个大语言模型评判者中学习高效的多轮对话评估器

    Learning an Efficient Multi-Turn Dialogue Evaluator from Multiple LLM Judges

    [https://arxiv.org/abs/2508.00454](https://arxiv.org/abs/2508.00454)

    该论文提出一种高效的多轮对话评估器，通过将多个大语言模型评判者的偏好知识蒸馏聚合到单一模型中，在保留多评判者集体智慧优势的同时大幅降低了评估的计算成本。

    

    评估大语言模型的对话能力仍然是一项具有挑战性的任务。当前主流方法主要依赖“大模型即评判者”范式，即提示一个大语言模型充当评估者来评判对话质量。然而，这类方法常常受到各种偏见的影响，从而损害评估结果的可靠性和一致性。为了缓解这些偏见，近期的方法采用多个大语言模型作为评判者，并聚合它们的评判结果以选择最优评估。尽管有效，这种多评判者方法在推理阶段会带来显著的计算开销。在本文中，我们提出了一种高效的对话评估器，通过将多个大语言模型评判者的偏好知识聚合到单一模型中，来捕获它们的集体智慧。我们的方法在保留多样化多评判者反馈优势的同时，大幅降低了评估成本，实现了快速、灵活……

    arXiv:2508.00454v5 Announce Type: replace  Abstract: Evaluating the conversational abilities of large language models (LLMs) remains a challenging task. Current mainstream approaches primarily rely on the "LLM-as-a-judge" paradigm, where an LLM is prompted to serve as an evaluator to assess dialogue quality. However, such methods often suffer from various biases, which undermine the reliability and consistency of the evaluation results. To mitigate these biases, recent methods employ multiple LLMs as judges and aggregate their judgments to select the optimal assessment. Although effective, this multi-judge approach incurs significant computational overhead during inference. In this paper, we propose an efficient dialogue evaluator that captures the collective wisdom of multiple LLM judges by aggregating their preference knowledge into a single model. Our approach preserves the advantages of diverse multi-judge feedback while drastically reducing the evaluation cost, enabling fast, flex
    
[^398]: Falcon-H1：重新定义效率与性能的混合头语言模型系列

    Falcon-H1: A Family of Hybrid-Head Language Models Redefining Efficiency and Performance

    [https://arxiv.org/abs/2507.22448](https://arxiv.org/abs/2507.22448)

    Falcon-H1是一系列采用Transformer注意力与状态空间模型（SSMs）并行混合架构的大型语言模型，通过重新审视模型设计、数据策略和训练方法，在0.5B至34B多种规模上实现了最先进的性能与卓越的效率。

    

    在本报告中，我们介绍了Falcon-H1，这是一个全新的大型语言模型（LLM）系列，采用混合架构设计，针对多种应用场景下的高性能和高效率进行了优化。与之前仅基于Transformer或Mamba架构构建的Falcon模型不同，Falcon-H1采用并行混合方法，将基于Transformer的注意力机制与状态空间模型（SSMs）相结合，后者以其卓越的长上下文记忆能力和计算效率而著称。我们系统地重新审视了模型设计、数据策略和训练动态，挑战了该领域的传统做法。Falcon-H1以多种配置发布，包括0.5B、1.5B、1.5B-deep、3B、7B和34B参数规模的基础版本和指令微调版本。同时提供量化后的指令微调模型，在Hugging Face Hub上总计发布了超过30个模型检查点。Falcon-H1模型展现出最先进的性能以及卓越的参数和训练效率（摘要原文在此处截断）。

    arXiv:2507.22448v2 Announce Type: replace  Abstract: In this report, we introduce Falcon-H1, a new series of large language models (LLMs) featuring hybrid architecture designs optimized for both high performance and efficiency across diverse use cases. Unlike earlier Falcon models built solely on Transformer or Mamba architectures, Falcon-H1 adopts a parallel hybrid approach that combines Transformer-based attention with State Space Models (SSMs), known for superior long-context memory and computational efficiency. We systematically revisited model design, data strategy, and training dynamics, challenging conventional practices in the field. Falcon-H1 is released in multiple configurations, including base and instruction-tuned variants at 0.5B, 1.5B, 1.5B-deep, 3B, 7B, and 34B parameters. Quantized instruction-tuned models are also available, totaling over 30 checkpoints on Hugging Face Hub. Falcon-H1 models demonstrate state-of-the-art performance and exceptional parameter and trainin
    
[^399]: 针对语言现象诊断的自然语言理解基准测试综述：为什么不标准化诊断基准？

    Survey of NLU Benchmarks Diagnosing Linguistic Phenomena: Why not Standardize Diagnostics Benchmarks?

    [https://arxiv.org/abs/2507.20419](https://arxiv.org/abs/2507.20419)

    本文全面综述了英语、阿拉伯语和多语言NLU基准测试中的诊断数据集及其覆盖的语言现象，比较了各基准测试的优势与局限，并呼吁对诊断基准进行标准化。

    

    自然语言理解（NLU）是自然语言处理（NLP）中的一项基础任务。近年来，对NLU能力的评估已成为一个热门研究话题，吸引了众多研究者，催生了大量基准测试的开发。这些基准测试包含各种任务和数据集，旨在通过公开排行榜来评估预训练模型的表现。值得注意的是，其中一些基准测试包含专门设计的诊断数据集，用于跨广泛语言现象的调查研究与细粒度错误分析。本综述全面回顾了现有的英语、阿拉伯语和多语言NLU基准测试，特别关注其诊断数据集及所涵盖的语言现象。我们对这些基准测试进行了详细的比较和分析，突出了它们在评估NLU任务和提供深入错误分析方面的优势与局限性。

    arXiv:2507.20419v2 Announce Type: replace-cross  Abstract: Natural Language Understanding (NLU) is a basic task in Natural Language Processing (NLP). The evaluation of NLU capabilities has become a trending research topic that attracts researchers in the last few years, resulting in the development of numerous benchmarks. These benchmarks include various tasks and datasets in order to evaluate the results of pretrained models via public leaderboards. Notably, several benchmarks contain diagnostics datasets designed for investigation and fine-grained error analysis across a wide range of linguistic phenomena. This survey provides a comprehensive review of available English, Arabic, and Multilingual NLU benchmarks, with a particular emphasis on their diagnostics datasets and the linguistic phenomena they covered. We present a detailed comparison and analysis of these benchmarks, highlighting their strengths and limitations in evaluating NLU tasks and providing in-depth error analysis. Wh
    
[^400]: Arg-LLaDA：基于大语言扩散模型与充分性感知精炼的论辩摘要

    Arg-LLaDA: Argument Summarization via Large Language Diffusion Models and Sufficiency-Aware Refinement

    [https://arxiv.org/abs/2507.19081](https://arxiv.org/abs/2507.19081)

    该论文提出Arg-LLaDA，一种通过充分性引导的重掩码与再生成机制迭代改进摘要质量的大语言扩散模型论辩摘要框架，在10项自动评估指标中有7项超越现有最先进基线。

    

    论辩摘要旨在为复杂的多视角辩论生成简洁、结构化的表示。尽管近期工作在论辩成分的识别与聚类方面已取得进展，但生成阶段仍处于探索不足的状态。现有方法通常依赖单次生成，对事实纠正或结构精化提供的支持有限。为填补这一空白，我们提出了Arg-LLaDA，一种新颖的大语言扩散框架，通过充分性引导的重掩码与再生成来迭代改进摘要。我们的方法将灵活的掩码控制器与充分性检查模块相结合，以识别并修订缺乏支持、冗余或不完整的文本片段，从而产生更忠实、简洁且连贯的输出。在两个基准数据集上的实证结果表明，Arg-LLaDA在10项自动评估指标中的7项超越了最先进的基线方法。此外，人工评估（原文此处被截断）

    arXiv:2507.19081v5 Announce Type: replace  Abstract: Argument summarization aims to generate concise, structured representations of complex, multi-perspective debates. While recent work has advanced the identification and clustering of argumentative components, the generation stage remains underexplored. Existing approaches typically rely on single-pass generation, offering limited support for factual correction or structural refinement. To address this gap, we introduce Arg-LLaDA, a novel large language diffusion framework that iteratively improves summaries via sufficiency-guided remasking and regeneration. Our method combines a flexible masking controller with a sufficiency-checking module to identify and revise unsupported, redundant, or incomplete spans, yielding more faithful, concise, and coherent outputs. Empirical results on two benchmark datasets demonstrate that Arg-LLaDA surpasses state-of-the-art baselines in 7 out of 10 automatic evaluation metrics. In addition, human eva
    
[^401]: KARE-RAG：面向检索增强生成的知识感知精炼与增强框架

    KARE-RAG: Knowledge-Aware Refinement and Enhancement for RAG

    [https://arxiv.org/abs/2506.02503](https://arxiv.org/abs/2506.02503)

    KARE-RAG提出了一种训练时脚手架式对齐框架，以结构化知识表示作为临时脚手架来揭示证据组织、支持局部事实精炼并构建细粒度偏好对，从而提升RAG生成器在不完整、噪声或冲突检索证据下可靠利用证据的能力。

    

    检索增强生成（RAG）通过为大型语言模型提供外部知识，成为知识密集型任务的核心技术。随着RAG系统进入实际应用，生成器必须可靠地利用检索到的证据。近期的微调方法虽提升了对RAG场景的适应性，但由于检索可能返回不完整、碎片化、含噪或相互冲突的上下文，优化仍然充满挑战，复杂任务还进一步要求细粒度的证据依赖关系。这些挑战使得高质量监督数据的获取成本高昂，并限制了模型的泛化能力。我们提出了KARE-RAG（Knowledge-Aware Refinement and Enhancement for RAG），一个训练时的脚手架式对齐框架。该方法将结构化知识表示作为临时脚手架，用以揭示证据的组织结构、支持局部化的事实精炼，并构建细粒度的偏好对。在主要实现中，一个专家级大模型对轻量级的图结构化证据进行精炼（原文摘要在此处截断）。

    arXiv:2506.02503v3 Announce Type: replace  Abstract: Retrieval-Augmented Generation (RAG) equips large language models with external knowledge and is central to knowledge-intensive tasks. As RAG systems enter real-world use, generators must reliably leverage retrieved evidence. Recent fine-tuning methods improve adaptation to RAG scenarios, but optimization remains challenging because retrieval may return incomplete, fragmented, noisy, or conflicting contexts. Complex tasks further require fine-grained evidence dependencies. These challenges make high-quality supervision costly and limit generalization. We present KARE-RAG (Knowledge-Aware Refinement and Enhancement for RAG), a training-time scaffolded alignment framework. It uses structured knowledge representations as temporary scaffolds to expose evidence organization, support localized factual refinement, and construct fine-grained preference pairs. In our main implementation, an expert LLM refines a lightweight graph-structured ev
    
[^402]: 跨语言陷阱：自动探测多语言大语言模型的跨语言弱点

    Cross-Lingual Pitfalls: Automatic Probing Cross-Lingual Weakness of Multilingual Large Language Models

    [https://arxiv.org/abs/2505.18673](https://arxiv.org/abs/2505.18673)

    该论文提出了一种基于答案保持扰动束搜索的自动化方法来探测多语言大语言模型的跨语言弱点，构建了涵盖16种语言的6,713个双语问题对数据集，揭示了即使GPT-4o和Claude-3.5-Sonnet等先进模型也存在显著的跨语言准确率差距，且这些弱点还会迁移到相似语言中。

    

    语言模型被用于多种语言，然而一个在英语中能够正确回答问题的模型，在面对其他语言中的同一问题时可能会失败。要解决这些跨语言弱点，首先需要定位它们。我们提出了一种自动化方法，通过对保持答案不变的扰动进行束搜索来发现此类弱点，并由五个低成本的搜索模型进行仿真引导，最终构建了涵盖16种目标语言的6,713个双语问题对。在这些问题对上，搜索模型显示英语与目标语言之间存在平均81.1个百分点的准确率差距。这些弱点同样存在于五个未参与搜索引导的保留模型中，它们表现出平均35.3个百分点的差距，其中GPT-4o为26.9个百分点，Claude-3.5-Sonnet为22.6个百分点。弱点还会迁移到相似语言中：在翻译后的问题对上，当问题对是为另一种语言筛选时，GPT-4o-mini的准确率会更低。

    arXiv:2505.18673v2 Announce Type: replace  Abstract: Language models are used in many languages, yet a model that answers a question correctly in English may fail on the same question in another language. Addressing these cross-lingual weaknesses requires locating them first. We introduce an automated method that discovers such weaknesses through beam search over answer-preserving perturbations, guided by a simulation with five inexpensive search models, yielding 6,713 bilingual question pairs in 16 target languages. On these pairs, the search models show an average accuracy gap of 81.1 percentage points between English and the target languages. These weaknesses extend to five held-out models that do not guide the search, which exhibit an average gap of 35.3 percentage points, including 26.9 for GPT-4o and 22.6 for Claude-3.5-Sonnet. Weaknesses also transfer to similar languages: on translated pairs, GPT-4o-mini is less accurate when the pairs were selected for another language of the 
    
[^403]: 一个RL看遍万物：视觉三元统一强化学习

    One RL to See Them All: Visual Triple Unified Reinforcement Learning

    [https://arxiv.org/abs/2505.18129](https://arxiv.org/abs/2505.18129)

    提出视觉三元统一强化学习方法V-Triune（含动态IoU奖励塑形），并据此训练出Orsta模型系列，使其在八项推理与感知任务上以单一统一训练达到或超越专家混合模型的性能。

    

    强化学习（RL）正在成为视觉-语言模型（VLM）后训练的重要方向，但针对统一多模态RL的公开训练方法仍然远未成熟，尤其是在异构推理和感知密集型任务方面。我们提出了V-Triune，一种面向统一多模态RL的视觉三元统一强化学习方法。该方法围绕三个协同的抽象层面组织训练：样本级奖励路由、验证器级结果验证和源级诊断。在该方法框架内，动态IoU提供了针对定位任务的奖励塑形，避免了宽松阈值下的奖励歧义与严格阈值下的奖励稀疏问题。基于V-Triune，我们构建了Orsta（7B、32B）模型系列，该系列模型在八项推理与感知任务上进行了联合训练。在相同训练预算下，统一训练的效果与专家混合模型相当甚至更优。最终的Orsta模型在推理与感知任务上均取得了显著提升。

    arXiv:2505.18129v4 Announce Type: replace-cross  Abstract: Reinforcement learning (RL) is becoming an important direction for post-training vision-language models (VLMs), but public training methodologies for unified multimodal RL remain much less mature, especially for heterogeneous reasoning and perception-heavy tasks. We propose V-Triune, a Visual Triple Unified Reinforcement Learning methodology for unified multimodal RL. It organizes training around three coordinated abstractions: Sample-Level Reward Routing, Verifier-Level Outcome Verification, and Source-Level Diagnostics. Within this methodology, Dynamic IoU provides localization-specific reward shaping that avoids reward ambiguity under loose thresholds and reward sparsity under strict ones. Built on V-Triune, we develop Orsta (7B, 32B), a family of models jointly trained on eight reasoning and perception tasks. Under matched budgets, unified training matches or outperforms specialist mixtures. The final Orsta models improve o
    
[^404]: 让大型视觉语言模型聚焦：面向更优多模态上下文学习的上下文感知注意力调制

    Make LVLMs Focus: Context-Aware Attention Modulation for Better Multimodal In-Context Learning

    [https://arxiv.org/abs/2505.17097](https://arxiv.org/abs/2505.17097)

    该论文发现LVLMs自注意力机制中存在阻碍多模态上下文学习的两个弱点，并提出了一种免训练、即插即用的上下文感知调制注意力方法CAMA，通过基于输入上下文序列动态调整注意力logits来显著改善多模态上下文学习性能。

    

    多模态上下文学习（ICL）正在成为一项关键能力，它使大型视觉语言模型（LVLMs）能够在不更新参数的情况下适应新任务，从而扩展了它们在众多实际应用中的用途。然而，即使所提供的上下文示例（ICDs）匹配良好，ICL的性能仍然不稳定，这表明LVLMs仍难以充分利用所提供的上下文信息。现有工作主要聚焦于提示工程或事后logit校准，而我们则深入研究LVLMs内部的注意力机制，以解决其固有局限性。我们发现了其自注意力中阻碍有效ICL的两个重要弱点。为解决这些弱点，我们提出了上下文感知调制注意力（CAMA），这是一种免训练、即插即用的方法，可根据输入的上下文序列动态调整注意力logits。CAMA采用两阶段调制过程来增强注意力（原文摘要在此处截断）

    arXiv:2505.17097v5 Announce Type: replace-cross  Abstract: Multimodal in-context learning (ICL) is becoming a key capability that allows large vision-language models (LVLMs) to adapt to novel tasks without parameter updates, which expands their usefulness in many real-world applications. However, ICL performance remains unstable even when the in-context demonstrations (ICDs) are well matched, showing that LVLMs still struggle to make full use of the provided context. While existing work mainly focuses on prompt engineering or post-hoc logit calibration, we study the attention mechanisms inside LVLMs to address their inherent limitations. We identify two important weaknesses in their self-attention that hinder effective ICL. To address these weaknesses, we propose Context-Aware Modulated Attention (CAMA), a training-free and plug-and-play method that dynamically adjusts attention logits based on the input in-context sequence. CAMA uses a two-stage modulation process that strengthens att
    
[^405]: 剪枝能否提升推理能力？从能力对齐的视角重新审视长思维链压缩以实现更优推理

    Can Pruning Improve Reasoning? Revisiting Long-CoT Compression with Capability in Mind for Better Reasoning

    [https://arxiv.org/abs/2505.14582](https://arxiv.org/abs/2505.14582)

    该论文提出基于自验证逻辑图的“先结构化后评分”剪枝框架 Prune-on-Logic，通过区分“可预测但必不可少的核心推导”与“高熵但缺乏演绎价值的自我检查”，在压缩长思维链的同时提升小型语言模型的推理准确性与效率。

    

    长思维链推理提升了大型语言模型的准确性，但其冗长且自我反思的风格阻碍了向小型语言模型（SLM）的有效蒸馏。我们通过能力对齐的视角重新审视长思维链压缩，并提出问题：剪枝能否提升推理能力？与将可预测性等同于冗余的扁平压缩方法不同，我们证明核心推导虽然可预测但不可或缺，而自我检查和过渡线索虽具有高熵值却几乎没有演绎价值。我们提出了 Prune-on-Logic——一个基于自验证逻辑图的“先结构化后评分”框架，及其话语对齐的扩展版本 Prune-on-Logic+，用于消除自我怀疑的触发因素。在整条链条、核心推理和验证环节上，全验证剪枝在各个领域和规模上都持续提升准确性与效率。Prune-on-Logic+ 的表现超越了未剪枝的 SFT 和现有的压缩基线方法……

    arXiv:2505.14582v4 Announce Type: replace  Abstract: Long chain-of-thought (Long-CoT) reasoning improves accuracy in LLMs, yet its verbose, self-reflective style hinders effective distillation into small language models (SLMs). We revisit Long-CoT compression through capability alignment and ask: \emph{Can pruning improve reasoning?} Unlike flat compression methods that equate predictability with redundancy, we show that core derivations are predictable yet essential, whereas self-checks and transition cues carry high entropy with little deductive value. We propose \textbf{Prune-on-Logic}, a structure-before-scoring framework over self-verified logic graphs, and its discourse-aligned extension \textbf{Prune-on-Logic+} to eliminate self-doubt triggers. Across entire chains, core reasoning, and verification, all-verification pruning consistently improves accuracy and efficiency across domains and scales. Prune-on-Logic+ outperforms unpruned SFT and prior compression baselines while stren
    
[^406]: 让我们逐步验证数学问题

    Let's Verify Math Questions Step by Step

    [https://arxiv.org/abs/2505.13903](https://arxiv.org/abs/2505.13903)

    该论文提出了ValiMath基准，包含2147道经人工验证并标注逻辑结构与领域信息的数学问题，填补了现有数学推理研究中长期忽视问题本身正确性的空白。

    

    大语言模型（LLMs）近来在数学推理方面取得了显著进展。为了实现这种能力，许多现有工作将强大的推理模型蒸馏成长思维链，或设计算法来构建高质量的数学问答（QA）数据用于训练。然而，这些努力主要集中于生成正确的推理路径和答案，而在很大程度上忽视了问题本身的正确性。在这项工作中，我们提出了ValiMath，一个包含2147道经人工验证的数学问题的基准，涵盖算术、代数和几何等广泛领域，这些问题从NuminaMath数据集中合成并整理而来。每个问题都标注了其逻辑结构、领域覆盖范围和问题正确性，从而实现对问题质量的细粒度评估。ValiMath作为一个高质量的黄金标准测试集，用于验证数学问题……

    arXiv:2505.13903v3 Announce Type: replace-cross  Abstract: Large Language Models (LLMs) have recently achieved remarkable progress in mathematical reasoning. To enable such capabilities, many existing works distill strong reasoning models into long chains of thought or design algorithms to construct high-quality math question-answer (QA) data for training. However, these efforts primarily focus on generating correct reasoning paths and answers, while largely overlooking the correctness of the questions themselves. In this work, we present ValiMath, a benchmark consisting of 2147 human-verified mathematical questions covering a wide range of domains such as arithmetic, algebra, and geometry, which are synthesized and curated from the NuminaMath dataset. Each question is annotated with its logical structure, domain coverage, and question correctness, enabling fine-grained evaluation of question quality. ValiMath serves as a high-quality gold-standard test set for validating mathematical 
    
[^407]: 当你自己的输出成为你的训练数据：噪声到意义循环与形式化递归自我改进触发条件

    When Your Own Output Becomes Your Training Data: Noise-to-Meaning Loops and a Formal RSI Trigger

    [https://arxiv.org/abs/2505.02888](https://arxiv.org/abs/2505.02888)

    该论文提出了一个最小形式化模型N2M-RSI，证明当AI智能体将自身输出反馈为输入并跨越明确的信息整合阈值后，其内部复杂度将无限增长，从而为递归自我改进提供了形式化的触发条件。

    

    我们提出了“噪声到意义递归自我改进”模型（Noise-to-Meaning Recursive Self-Improvement，简称N2M-RSI），这是一个最小化的形式化模型，表明一旦AI智能体将自己的输出反馈作为输入，并跨越一个明确的信息整合阈值，在我们假设的条件下，其内部复杂度将无限制地增长。该框架统一了此前关于自我提示大语言模型、哥德尔式自指和AutoML的思想，同时保持与具体实现方式无关。此外，该模型可以自然地扩展到相互交互的智能体集群，暗示一旦允许实例间进行通信，将出现超线性效应。出于安全考虑，我们省略了系统特定的实现细节，仅在附录C中发布了一个简短的、与具体模型无关的玩具原型。

    arXiv:2505.02888v3 Announce Type: replace-cross  Abstract: We present Noise-to-Meaning Recursive Self-Improvement (N2M-RSI), a minimal formal model showing that once an AI agent feeds its own outputs back as inputs and crosses an explicit information-integration threshold, its internal complexity will grow without bound under our assumptions. The framework unifies earlier ideas on self-prompting large language models, G\"odelian self-reference, and AutoML, yet remains implementation-agnostic. The model furthermore scales naturally to interacting swarms of agents, hinting at super-linear effects once communication among instances is permitted. For safety reasons, we omit system-specific implementation details and release only a brief, model-agnostic toy prototype in Appendix C.
    
[^408]: 科研写作中大语言模型采用的异质性：初期动态与启示

    Heterogeneous LLM Adoption for Research Writing: Initial Dynamics and Implications

    [https://arxiv.org/abs/2504.13629](https://arxiv.org/abs/2504.13629)

    该研究基于62万余篇arXiv论文，揭示了大语言模型在科研写作中采用情况的异质性（ junior 研究者与非英语国家团队采用更多）、写作风格趋同现象，以及单篇论文发表成功与作者整体生产力之间的张力。

    

    生成式人工智能或许能减少知识生产中的沟通摩擦。利用627,384篇arXiv论文，我们识别了修订风格，并记录了各学科间异质性的采用情况：初级研究人员以及来自非英语国家的团队使用更多，而性别差异很小。在检测到的修订中，全面性修订所占的比例不断增长。我们记录了写作风格的趋同现象：经过检测到修订的初级作者所撰写的摘要，其风格变得更接近资深作者的写作。在控制第一作者固定效应的情况下，我们发现经过全面修订的论文整体发表率和高影响力发表率较低，但调整后的引用量更高。然而，匹配作者的事件研究显示，AI采用者的论文产出更多、引用表现更强，并且有更多正式和高影响力的发表。这些发现突显了单篇论文发表成功与作者整体生产力之间的张力。

    arXiv:2504.13629v2 Announce Type: replace-cross  Abstract: Generative AI may reduce communication frictions in knowledge production. Using 627,384 arXiv papers, we identify revision styles and document heterogeneous adoption across disciplines, with greater use among junior researchers and teams outside English-speaking countries but little gender difference. Comprehensive revisions account for a growing share of detected revisions. We document writing-style convergence: junior-authored abstracts with detected revisions become more similar to senior-authored writing. Controlling for first-author fixed effects, we find lower overall and high-impact publication rates but higher adjusted citations for comprehensively revised papers. Yet matched-author event studies show greater paper production, stronger citation performance, and more formal and high-impact publications among AI adopters. These findings highlight a tension between individual-paper publication success and authors' aggregat
    
[^409]: 基于少样本示例的大型混合专家模型领域特定剪枝

    Domain-Specific Pruning of Large Mixture-of-Experts Models with Few-shot Demonstrations

    [https://arxiv.org/abs/2504.06792](https://arxiv.org/abs/2504.06792)

    该论文发现大规模 MoE 模型中存在“少样本专家定位”现象，并提出 EASY-EP 剪枝框架，仅用少量领域示例即可识别并保留最相关的专家，从而在保持性能的同时大幅降低内存开销。

    

    混合专家模型通过仅激活一部分专家，在性能与推理效率之间实现了良好的权衡。然而，存储所有专家所带来的内存开销仍然是一个主要限制，尤其是在 DeepSeek-R1（671B）这类大规模 MoE 模型中。在本研究中，我们研究了大规模 MoE 模型中的领域专业化和专家冗余现象，并发现了一种一致的行为，我们将其称为“少样本专家定位”：仅需少量领域内示例，模型就会在同一领域的任务上稳定地激活一个稀疏且固定的专家子集。基于这一观察，我们提出了一个简单而有效的剪枝框架 EASY-EP，它利用少量领域特定示例来识别并仅保留最相关的专家。EASY-EP 包含两个关键组件：输出感知的专家重要性评估和专家级 token 贡献估计。

    arXiv:2504.06792v3 Announce Type: replace  Abstract: Mixture-of-Experts (MoE) models achieve a favorable trade-off between performance and inference efficiency by activating only a subset of experts. However, the memory overhead of storing all experts remains a major limitation, especially in large-scale MoE models such as DeepSeek-R1(671B). In this study, we investigate domain specialization and expert redundancy in large-scale MoE models and uncover a consistent behavior we term few-shot expert localization, with only a few in-domain demonstrations, the model consistently activates a sparse and stable subset of experts on tasks within the same domain. Building on this observation, we propose a simple yet effective pruning framework, EASY-EP, that leverages a few domain-specific demonstrations to identify and retain only the most relevant experts. EASY-EP comprises two key components: output-aware expert importance assessment and expert-level token contribution estimation. The former 
    
[^410]: 大语言模型智能体的生成器-助手分步回滚框架

    Generator-Assistant Stepwise Rollback Framework for Large Language Model Agent

    [https://arxiv.org/abs/2503.02519](https://arxiv.org/abs/2503.02519)

    本文提出GA-Rollback框架，通过生成器与环境交互、助手检查每个动作并在检测到错误时触发回滚操作，从而解决了LLM智能体逐步推理中错误思考不可逆传播的“单次通过”问题。

    

    大语言模型（LLM）智能体通常采用逐步推理框架，通过交替进行思考和行动来完成给定任务。然而，这种范式面临一个根深蒂固的“单次通过”问题，即每一步生成的中间思考无论正确与否都会被插入到轨迹中，这可能导致不可逆的错误传播。为了解决这个问题，本文提出了一种新颖的框架，称为生成器-助手分步回滚（GA-Rollback），以促使LLM智能体做出更好的决策。具体而言，GA-Rollback利用生成器与环境进行交互，并利用助手检查生成器产生的每个动作，当检测到错误动作时，助手会触发回滚操作。此外，我们还引入了两种专门为回滚场景定制的额外策略，以进一步提高其有效性。大量实验表明……

    arXiv:2503.02519v5 Announce Type: replace  Abstract: Large language model (LLM) agents typically adopt a step-by-step reasoning framework, in which they interleave the processes of thinking and acting to accomplish the given task. However, this paradigm faces a deep-rooted one-pass issue whereby each generated intermediate thought is plugged into the trajectory regardless of its correctness, which can cause irreversible error propagation. To address the issue, this paper proposes a novel framework called Generator-Assistant Stepwise Rollback (GA-Rollback) to induce better decision-making for LLM agents. Particularly, GA-Rollback utilizes a generator to interact with the environment and an assistant to examine each action produced by the generator, where the assistant triggers a rollback operation upon detection of incorrect actions. Moreover, we introduce two additional strategies tailored for the rollback scenario to further improve its effectiveness. Extensive experiments show that G
    
[^411]: 基于模式强化学习的结构化输出生成方法

    Learning to Generate Structured Output with Schema Reinforcement Learning

    [https://arxiv.org/abs/2502.18878](https://arxiv.org/abs/2502.18878)

    本文提出包含约40K个JSON模式的SchemaBench基准来评估大语言模型生成有效JSON的能力，并通过结合细粒度模式验证器的强化学习显著提升了模型的结构化输出生成性能。

    

    本研究调查了大型语言模型（LLMs）的结构化生成能力，重点关注根据给定模式生成有效的JSON输出。尽管JSON在将语言模型与程序集成方面被广泛使用，但缺乏对这些能力的全面分析和基准测试。我们探索了JSON生成的各个方面，例如结构理解、转义和自然语言描述，以确定如何评估并使LLMs能够生成有效的响应。在此基础上，我们提出了SchemaBench，它包含约40K个不同的JSON模式，用于获取和评估模型生成有效JSON的能力。我们发现最新的LLMs仍然难以生成有效的JSON字符串。此外，我们证明了结合细粒度模式验证器的强化学习可以进一步增强模型对JSON模式的理解，从而提升性能。

    arXiv:2502.18878v3 Announce Type: replace  Abstract: This study investigates the structured generation capabilities of large language models (LLMs), focusing on producing valid JSON outputs against a given schema. Despite the widespread use of JSON in integrating language models with programs, there is a lack of comprehensive analysis and benchmarking of these capabilities. We explore various aspects of JSON generation, such as structure understanding, escaping, and natural language description, to determine how to assess and enable LLMs to generate valid responses. Building upon this, we propose SchemaBench features around 40K different JSON schemas to obtain and assess models' abilities in generating valid JSON. We find that the latest LLMs are still struggling to generate a valid JSON string. Moreover, we demonstrate that incorporating reinforcement learning with a Fine-grained Schema Validator can further enhance models' understanding of JSON schema, leading to improved performance
    
[^412]: 效我们所行，而非你所想：大语言模型的从众性

    Do as We Do, Not as You Think: the Conformity of Large Language Models

    [https://arxiv.org/abs/2501.13381](https://arxiv.org/abs/2501.13381)

    该论文首次系统研究了大语言模型多智能体系统中的从众性现象，并提出了包含推理密集型任务和五种交互协议的新基准BenchForm，从存在性、影响因素和缓解策略三个方面深入分析了这一现象。

    

    大语言模型（LLMs）的最新进展彻底革新了智能体领域，使协作式多智能体系统能够应对各种领域的复杂问题。然而，这些系统中的从众现象——类似于人类群体动态中的从众偏差和群体思维等现象——在很大程度上尚未被探索，这引发了人们对其集体问题解决能力及潜在伦理影响的担忧。本文对LLM驱动的多智能体系统中的从众性进行了全面研究，聚焦于三个方面：从众性的存在性、影响从众性的因素以及潜在的缓解策略。特别是，我们引入了BenchForm，一个面向从众性的新基准，其特点是包含推理密集型任务和五种不同的交互协议，旨在探究LLMs在协作场景中的行为。我们对多个具有代表性的LLM进行了评估……

    arXiv:2501.13381v3 Announce Type: replace  Abstract: Recent advancements in large language models (LLMs) revolutionize the field of intelligent agents, enabling collaborative multi-agent systems capable of tackling complex problems across various domains. However, the potential of conformity within these systems, analogous to phenomena like conformity bias and groupthink in human group dynamics, remains largely unexplored, raising concerns about their collective problem-solving capabilities and possible ethical implications. This paper presents a comprehensive study on conformity in LLM-driven multi-agent systems, focusing on three aspects: the existence of conformity, the factors influencing conformity, and potential mitigation strategies. In particular, we introduce BenchForm, a new conformity-oriented benchmark, featuring reasoning-intensive tasks and five distinct interaction protocols designed to probe LLMs' behavior in collaborative scenarios. Several representative LLMs are eval
    
[^413]: RED：通过奖励再分配从整体反馈中释放词元级奖励

    RED: Unleashing Token-Level Rewards from Holistic Feedback via Reward Redistribution

    [https://arxiv.org/abs/2411.08302](https://arxiv.org/abs/2411.08302)

    提出了一种新颖的奖励再分配方法RED，利用现成的奖励模型为每个词元分配细粒度的奖励，从而增强模型对语言细微差别的理解，实现更精确的RLHF性能提升。

    

    从人类反馈中进行强化学习（RLHF）为使大型语言模型（LLM）与人类偏好对齐提供了一种有前景的方法。通常，会训练或提供一个奖励模型作为人类评估生成回复的代理，用于强化训练阶段。然而，当前的奖励模型作为序列到单值（sequence-to-one）模型运作，为整个输出序列分配单一的、稀疏且延迟的奖励。这种方法可能忽略了单个词元对期望结果的重要贡献。为此，我们提出了一种更细粒度的、词元级别的强化学习训练指导方法。具体而言，我们引入了RED，这是一种新颖的奖励再分配方法，它利用现成的奖励模型对每个词元进行评估并为其分配特定的信用。利用这些细粒度的奖励增强了模型对语言细微差别的理解，从而带来更精确的性能提升。

    arXiv:2411.08302v3 Announce Type: replace-cross  Abstract: Reinforcement learning from human feedback (RLHF) offers a promising approach to aligning large language models (LLMs) with human preferences. Typically, a reward model is trained or supplied to act as a proxy for humans in evaluating generated responses during the reinforcement training phase. However, current reward models operate as sequence-to-one models, allocating a single, sparse, and delayed reward to an entire output sequence. This approach may overlook the significant contributions of individual tokens toward the desired outcome. To this end, we propose a more fine-grained, token-level guidance approach for RL training. Specifically, we introduce RED, a novel reward redistribition method that evaluates and assigns specific credit to each token using an off-the-shelf reward model. Utilizing these fine-grained rewards enhances the model's understanding of language nuances, leading to more precise performance improvement
    
[^414]: 相关信息片段之间的距离导致长上下文大语言模型中的偏差

    Distance between Relevant Information Pieces Causes Bias in Long-Context LLMs

    [https://arxiv.org/abs/2410.14641](https://arxiv.org/abs/2410.14641)

    该论文提出了LongPiBench基准测试，通过多相关信息片段的实验揭示：当前大语言模型虽已能应对“迷失在中间”问题，但相关信息片段之间的距离仍会引发显著的位置偏差。

    

    大语言模型（LLMs）中的位置偏差阻碍了它们有效处理长输入的能力。一个典型的例子是“迷失在中间”现象，即大语言模型难以利用位于输入中间部分的相关信息。先前的研究主要关注单一相关信息片段，而现实应用中通常涉及多个相关信息片段。为弥补这一空白，我们提出了LongPiBench，一个旨在评估涉及多个相关信息片段的位置偏差的基准测试。我们对三个商业模型和六个开源模型进行了深入实验。实验表明，虽然大多数现有模型对“迷失在中间”问题具有鲁棒性，但相关信息片段之间的间距仍会导致显著的偏差。这些发现凸显了评估和减少位置偏差对提升大语言模型能力的重要性。

    arXiv:2410.14641v4 Announce Type: replace-cross  Abstract: Positional bias in large language models (LLMs) hinders their ability to effectively process long inputs. A prominent example is the "lost in the middle" phenomenon, where LLMs struggle to utilize relevant information situated in the middle of the input. While prior research primarily focuses on single pieces of relevant information, real-world applications often involve multiple relevant information pieces. To bridge this gap, we present LongPiBench, a benchmark designed to assess positional bias involving multiple pieces of relevant information. Thorough experiments are conducted with three commercial and six open-source models. These experiments reveal that while most current models are robust against the "lost in the middle" issue, there exist significant biases related to the spacing of relevant information pieces. These findings highlight the importance of evaluating and reducing positional biases to advance LLM's capabil
    
[^415]: GLEE：基于语言的经济环境的统一框架与基准

    GLEE: A Unified Framework and Benchmark for Language-based Economic Environments

    [https://arxiv.org/abs/2410.05254](https://arxiv.org/abs/2410.05254)

    该论文提出了 GLEE——一个用于研究大语言模型在基于语言的经济环境中战略行为的统一框架与基准，从而系统性地评估 LLM 智能体的理性、策略表现、公平性及其与人类的差异。

    

    大语言模型（LLMs）在经济与战略交互中展现出显著潜力，而在这类交互中，通过自然语言进行沟通往往十分普遍。这引出了一系列关键问题：LLMs 的行为是否理性？显式推理或提示框架如何影响它们的策略博弈？与人类相比它们表现如何？它们是否倾向于达成高效且公平的结果？自然语言在战略交互中扮演何种角色？经济环境的特征又如何影响这些动态？当把基于 LLM 的智能体整合进现实世界的数据驱动系统（如在线零售平台和推荐系统）时，上述问题对其经济与社会影响而言变得至关重要。尽管机器学习社区一直在探索 LLMs 在此类多智能体场景中的潜力，但不同研究中各异的假设、设计选择与评估标准，使得人们难以得出稳健而有意义的结论。

    arXiv:2410.05254v4 Announce Type: replace-cross  Abstract: Large Language Models (LLMs) show significant potential in economic and strategic interactions, where communication via natural language is often prevalent. This raises key questions: Do LLMs behave rationally, and how does explicit reasoning or prompt framing affect their strategic play? How do they perform compared to humans? Do they tend to reach an efficient and fair outcome? What is the role of natural language in strategic interaction? How do characteristics of the economic environment influence these dynamics? These questions become crucial concerning the economic and societal implications of integrating LLM-based agents into real-world data-driven systems, such as online retail platforms and recommender systems. While the ML community has been exploring the potential of LLMs in such multi-agent setups, varying assumptions, design choices and evaluation criteria across studies make it difficult to draw robust and meaning
    
[^416]: 视频数据飞轮：解决视频-语言理解中的不可能数据三元悖论

    Video DataFlywheel: Resolving the Impossible Data Trinity in Video-Language Understanding

    [https://arxiv.org/abs/2409.19532](https://arxiv.org/abs/2409.19532)

    提出Video DataFlywheel框架，通过改进噪声控制的迭代标注精炼方法，解决视频-语言预训练中数据数量、多样性与质量之间的“不可能三元悖论”。

    

    近期，视频-语言理解领域通过大规模预训练取得了巨大成功。然而，数据稀缺仍然是一个普遍存在的挑战。本研究定量揭示了预训练数据集中数据数量、多样性和质量之间的“不可能三元悖论”。最近的研究试图通过合成标注来改进受低质量困扰的大规模、多样化ASR数据集。这些方法成功地利用了多模态视频内容（帧、标签、ASR转录文本等）中的有用信息来精炼原始标注。然而，这些方法难以缓解合成标注中的噪声，并且随着数据集规模的扩大缺乏可扩展性。为了解决这些问题，我们提出了Video DataFlywheel框架，该框架通过改进的噪声控制方法迭代地精炼视频标注。在迭代精炼过程中，我们首先利用视频-语言模型生成合成标注，

    arXiv:2409.19532v2 Announce Type: replace-cross  Abstract: Recently, video-language understanding has achieved great success through large-scale pre-training. However, data scarcity remains a prevailing challenge. This study quantitatively reveals an "impossible trinity" among data quantity, diversity, and quality in pre-training datasets. Recent efforts seek to refine large-scale, diverse ASR datasets compromised by low quality through synthetic annotations. These methods successfully leverage useful information in multimodal video content (frames, tags, ASR transcripts, etc.) to refine the original annotations. Nevertheless, they struggle to mitigate noise within synthetic annotations and lack scalability as the dataset size expands. To address these issues, we introduce the Video DataFlywheel framework, which iteratively refines video annotations with improved noise control methods. For iterative refinement, we first leverage a video-language model to generate synthetic annotations,
    
[^417]: 面向文本生成的提示迁移学习方法

    Learning to Transfer Prompts for Text Generation

    [https://arxiv.org/abs/2205.01543](https://arxiv.org/abs/2205.01543)

    本文提出PTG方法，通过学习多种源生成任务的提示并利用自适应注意力机制将其迁移为目标提示，从而在数据稀缺情况下实现对各种文本生成任务轻量而通用的适配。

    

    预训练语言模型（PLMs）通过微调在文本生成任务上取得了显著进展。然而，在数据稀缺的情况下对PLMs进行微调是一项挑战。因此，开发一个基于PLMs、能够适应各种文本生成任务的通用且轻量级的模型并非易事。为实现这一目标，近来兴起的基于提示的学习提供了一种潜在的解决方案。本文对该技术进行了改进，提出了一种新颖的基于提示的方法（PTG），用于可迁移设置下的文本生成。首先，PTG为各种源生成任务学习一组源提示，然后将这些提示作为目标提示迁移过去，以执行目标生成任务。为了同时考虑任务级和实例级信息，我们设计了一种自适应注意力机制来推导目标提示。对于每个数据实例，PTG通过关注高度相关的源提示来学习一个特定的目标提示。在大量的实验中……（原文摘要此处截断）

    arXiv:2205.01543v3 Announce Type: replace  Abstract: Pretrained language models (PLMs) have made remarkable progress in text generation tasks via fine-tuning. While, it is challenging to fine-tune PLMs in a data-scarce situation. Therefore, it is non-trivial to develop a general and lightweight model that can adapt to various text generation tasks based on PLMs. To fulfill this purpose, the recent prompt-based learning offers a potential solution. In this paper, we improve this technique and propose a novel prompt-based method (PTG) for text generation in a transferable setting. First, PTG learns a set of source prompts for various source generation tasks and then transfers these prompts as target prompts to perform target generation tasks. To consider both task- and instance-level information, we design an adaptive attention mechanism to derive the target prompts. For each data instance, PTG learns a specific target prompt by attending to highly relevant source prompts. In extensive e
    
[^418]: AliCG：面向阿里巴巴语义搜索的细粒度可演化概念图构建

    AliCG: Fine-grained and Evolvable Conceptual Graph Construction for Semantic Search at Alibaba

    [https://arxiv.org/abs/2106.01686](https://arxiv.org/abs/2106.01686)

    AliCG是阿里巴巴部署的概念图构建框架，通过对齐共识自举提取细粒度概念、低资源短语挖掘获取长尾概念，并基于用户行为估计概念分布以动态演化更新概念图，从而支撑语义搜索。

    

    概念图是知识图谱的一种特殊类型，在语义搜索中发挥着重要作用。先前的概念图构建方法通常从正式文本中提取高频、粗粒度且时间不变的概念。然而在实际应用中，有必要提取低频、细粒度且随时间变化的概念知识，并以演化的方式构建分类体系。本文介绍了一种在阿里巴巴实施和部署概念图的方法。具体而言，我们提出了一个名为AliCG的框架，该框架能够：a) 通过新颖的对齐共识自举方法提取细粒度概念；b) 通过新颖的低资源短语挖掘方法挖掘长尾概念；c) 通过基于显式和隐式用户行为的概念分布估计方法动态更新图。该框架已部署于阿里巴巴UC浏览器。

    arXiv:2106.01686v3 Announce Type: replace  Abstract: Conceptual graphs, which is a particular type of Knowledge Graphs, play an essential role in semantic search. Prior conceptual graph construction approaches typically extract high-frequent, coarse-grained, and time-invariant concepts from formal texts. In real applications, however, it is necessary to extract less-frequent, fine-grained, and time-varying conceptual knowledge and build taxonomy in an evolving manner. In this paper, we introduce an approach to implementing and deploying the conceptual graph at Alibaba. Specifically, We propose a framework called AliCG which is capable of a) extracting fine-grained concepts by a novel bootstrapping with alignment consensus approach, b) mining long-tail concepts with a novel low-resource phrase mining approach, c) updating the graph dynamically via a concept distribution estimation method based on implicit and explicit user behaviors. We have deployed the framework at Alibaba UC Browser.
    
[^419]: GPT-4V(ision)能够用于医疗应用吗？GPT-4V在多模态医学诊断中的案例研究。

    Can GPT-4V(ision) Serve Medical Applications? Case Studies on GPT-4V for Multimodal Medical Diagnosis. (arXiv:2310.09909v2 [cs.CV] UPDATED)

    [http://arxiv.org/abs/2310.09909](http://arxiv.org/abs/2310.09909)

    本研究评估了OpenAI的最新模型GPT-4V在多模态医学诊断中的性能，包括成像模态和解剖学识别。

    

    近期，由于大型基础模型的推动，人工智能的发展取得了巨大的进步，引起了公众的广泛关注。本研究旨在评估OpenAI最新模型GPT-4V(ision)在多模态医学诊断领域的性能。我们评估了17个人体系统，包括中枢神经系统、头颈部、心脏、胸部、血液学、肝胆、胃肠、泌尿生殖、妇科、产科、乳腺、肌肉骨骼、脊柱、血管、肿瘤、创伤、儿科，以及从8种日常临床常用的成像模态获得的图像，例如X光、计算机断层扫描(CT)、磁共振成像(MRI)、正电子发射断层扫描(PET)、数字减影血管造影(DSA)、乳腺X光摄影术、超声和病理学。我们测试了GPT-4V在多个临床任务中的能力，包括成像模态和解剖学识别，无论是否提供专利历史。

    Driven by the large foundation models, the development of artificial intelligence has witnessed tremendous progress lately, leading to a surge of general interest from the public. In this study, we aim to assess the performance of OpenAI's newest model, GPT-4V(ision), specifically in the realm of multimodal medical diagnosis. Our evaluation encompasses 17 human body systems, including Central Nervous System, Head and Neck, Cardiac, Chest, Hematology, Hepatobiliary, Gastrointestinal, Urogenital, Gynecology, Obstetrics, Breast, Musculoskeletal, Spine, Vascular, Oncology, Trauma, Pediatrics, with images taken from 8 modalities used in daily clinic routine, e.g., X-ray, Computed Tomography (CT), Magnetic Resonance Imaging (MRI), Positron Emission Tomography (PET), Digital Subtraction Angiography (DSA), Mammography, Ultrasound, and Pathology. We probe the GPT-4V's ability on multiple clinical tasks with or without patent history provided, including imaging modality and anatomy recognition, 
    

